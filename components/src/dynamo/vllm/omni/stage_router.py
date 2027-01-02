# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage router for disaggregated omni pipelines."""

import json
import logging
import uuid
from typing import Any, AsyncGenerator, Dict, List

from vllm_omni.distributed.omni_connectors import (
    SharedMemoryConnector,
    initialize_orchestrator_connectors,
)

from dynamo import prometheus_names
from dynamo.common.model_taints import register_model_taint_route
from dynamo.common.protocols.image_protocol import NvCreateImageRequest
from dynamo.common.storage import get_fs
from dynamo.common.utils.output_modalities import (
    RequestType,
    get_output_modalities,
    parse_request_type,
)
from dynamo.llm import ModelInput, WorkerType, register_model
from dynamo.llm.exceptions import InvalidArgument
from dynamo.runtime import Context, DistributedRuntime
from dynamo.vllm.main import setup_metrics_collection
from dynamo.vllm.omni.args import OmniConfig
from dynamo.vllm.omni.connectors import register_dynamoomni_nixl_connector
from dynamo.vllm.omni.output_formatter import (
    OutputFormatter,
    _normalize_image_output_options,
)
from dynamo.vllm.omni.request_validation import (
    json_schema_stage_index,
    output_modalities_for_request,
)
from dynamo.vllm.omni.stage_worker import (
    _connector_key,
    _ensure_stage_connectors,
    _is_stopped,
    _resolve_model_type,
    _restore_completion_output_attrs,
    _run_stage,
    _unlink_shm,
    _uses_nixl_connector,
)
from dynamo.vllm.omni.types import StageOutput
from dynamo.vllm.omni.utils import (
    ensure_awaited,
    is_empty_payload,
    resolve_stage_configs,
    shm_deserialize,
    unwrap_connector_payload,
)

logger = logging.getLogger(__name__)


async def _collect_stage(
    client: Any, stage_request: dict, context: Context | None, output: dict
) -> bool:
    if _is_stopped(context):
        return False
    async for chunk in await client.round_robin(stage_request, context=context):
        data = chunk.data()
        if isinstance(data, (str, bytes)):
            data = json.loads(data)
        output.update(data)
    return True


class OmniStageRouter:
    """Pure message broker for multi-stage omni pipelines."""

    def __init__(
        self,
        config: OmniConfig,
        stage_configs_path: str,
    ) -> None:
        self.config = config
        self.connectors: dict[tuple[str, str], Any] = {}
        resolved_path, self.stage_configs = resolve_stage_configs(
            config.model,
            trust_remote_code=bool(
                getattr(
                    getattr(config, "engine_args", None), "trust_remote_code", False
                )
            ),
            deploy_config_path=stage_configs_path,
        )
        self.stage_clients: Dict[str, Any] = {}

        # Initialize connectors so the router can fetch final-stage output
        # via connector.get() instead of SHM -- enabling multi-node deployments.
        connector_configs_path = _ensure_stage_connectors(
            resolved_path,
            self.stage_configs,
        )
        # Only register NixlConnector if it's actually used in stage configs
        if _uses_nixl_connector(connector_configs_path, self.stage_configs):
            try:
                register_dynamoomni_nixl_connector()
            except Exception as e:
                logger.error("Router: failed to register NixlConnector: %s", e)
                raise

        try:
            _, self.connectors = initialize_orchestrator_connectors(
                connector_configs_path
            )  # type: ignore[arg-type]
        except FileNotFoundError:
            logger.warning(
                "Router: connector config %s not found; continuing without connectors",
                connector_configs_path,
            )
            self.connectors = {}
        logger.info("Router: initialized %d connector(s)", len(self.connectors))

        media_fs = (
            get_fs(config.media_output_fs_url) if config.media_output_fs_url else None
        )
        self._formatter = OutputFormatter(
            model_name=config.served_model_name or config.model,
            media_fs=media_fs,
            media_http_url=config.media_output_http_url,
            default_fps=config.default_video_fps,
            image_png_compression_level=config.image_png_compression_level,
        )

    def set_stage_client(self, model_stage: str, client: Any) -> None:
        self.stage_clients[model_stage] = client
        logger.info("Registered stage client: %s", model_stage)

    async def generate(
        self,
        request: dict,
        context: Context | None,
    ) -> AsyncGenerator[dict, None]:
        """Run the request through each stage and format the final output."""
        if _is_stopped(context):
            return
        json_schema_stage_index(
            request,
            self.stage_configs,
            staged=True,
            output_modalities=self.config.output_modalities,
        )
        request_id = str(uuid.uuid4())
        parsed_request, request_type = parse_request_type(
            request,
            output_modalities_for_request(request, self.config.output_modalities),
        )
        image_output_format = None
        if request_type == RequestType.IMAGE_GENERATION:
            if not isinstance(parsed_request, NvCreateImageRequest):
                raise InvalidArgument("Invalid image-generation request")
            if parsed_request.input_reference:
                raise InvalidArgument(
                    "Image edits are not supported by the Omni stage router"
                )
            try:
                image_output_format = _normalize_image_output_options(
                    parsed_request.output_format,
                    parsed_request.response_format,
                    quality=parsed_request.quality,
                    background=parsed_request.background,
                )
            except ValueError as exc:
                raise InvalidArgument(str(exc)) from exc

        stage_outputs: List[StageOutput] = []
        for stage_idx, stage_cfg in enumerate(self.stage_configs):
            model_stage = getattr(
                stage_cfg.engine_args, "model_stage", f"stage{stage_idx}"
            )
            client = self.stage_clients.get(model_stage)
            if client is None:
                yield {
                    "error": f"No client for stage '{model_stage}'",
                    "finished": True,
                }
                return

            if stage_idx == 0:
                # The producer and every consumer must use the same unique SHM key.
                stage_request = {**request, "request_id": request_id}
            else:
                stage_request = stage_outputs[-1].to_next_stage_request(request_id)

            logger.info(
                "Router: stage %d request keys=%s",
                stage_idx,
                list(stage_request.keys()),
            )
            # Keep received handles even if disconnect wins the race with EOF.
            raw_stage_output: dict = {}
            output = None
            try:
                completed = await _run_stage(
                    _collect_stage(client, stage_request, context, raw_stage_output),
                    context,
                )
                if not completed or _is_stopped(context):
                    return
                output = StageOutput.model_validate(raw_stage_output)
            finally:
                if output is None or not raw_stage_output:
                    self._discard_stage_output(request_id, stage_idx, raw_stage_output)
            stage_outputs.append(output)

            if stage_outputs[-1].error:
                yield {"error": stage_outputs[-1].error, "finished": True}
                return

        final = stage_outputs[-1]
        connectors = getattr(self, "connectors", {})
        # Accept either connector-based output (multi-node) or SHM (single-node legacy).
        # Connector path: final stage wrote via connector.put(to_stage="router") and
        # returned stage_connector_refs[last_stage_id] = metadata.
        final_stage_id = self.stage_configs[-1].stage_id
        has_connector_output = (
            final.stage_connector_refs is not None
            and str(final_stage_id) in final.stage_connector_refs
            and connectors.get(_connector_key(final_stage_id, "router")) is not None
        )
        if not has_connector_output and not final.shm_meta:
            error_msg = (
                "No output from final stage (no connector ref and no SHM)"
                if connectors
                else "No SHM output from final stage"
            )
            yield {"error": error_msg, "finished": True}
            return

        # Build formatting context from the original request
        nvext = request.get("nvext") or {}
        fmt_ctx: Dict[str, Any] = {}
        if nvext.get("fps") is not None:
            fmt_ctx["fps"] = nvext["fps"]
        if nvext.get("speed") is not None:
            fmt_ctx["speed"] = nvext["speed"]
        if nvext.get("num_inference_steps") is not None:
            fmt_ctx["num_inference_steps"] = nvext["num_inference_steps"]
        # If the request type is AUDIO_GENERATION,
        # we need to normalize the data_source and response_format to
        # align with other modalities.
        response_format = (
            request.get("data_source")
            if request_type == RequestType.AUDIO_GENERATION
            else request.get("response_format")
        )
        output_format = (
            request.get("response_format")
            if request_type == RequestType.AUDIO_GENERATION
            else (
                image_output_format
                if request_type == RequestType.IMAGE_GENERATION
                else request.get("output_format")
            )
        )
        if response_format is not None:
            fmt_ctx["response_format"] = response_format
        if output_format is not None:
            fmt_ctx["output_format"] = output_format

        if _is_stopped(context):
            self._discard_stage_output(request_id, stage_idx, raw_stage_output)
            return
        async for chunk in self._format_output(
            final,
            request_id,
            request_type,
            fmt_ctx,
            final_stage_id=self.stage_configs[-1].stage_id,
            context=context,
        ):
            if _is_stopped(context):
                return
            yield chunk

    def _discard_stage_output(
        self, request_id: str, stage_idx: int, output: dict
    ) -> None:
        shm_meta = output.get("shm_meta")
        if isinstance(shm_meta, dict) and shm_meta.get("name") == request_id:
            _unlink_shm(request_id)
            return

        # With no reply, the worker may have stopped before get() or the
        # transport may have dropped its output after put(). Both use our ID.
        stage_id = self.stage_configs[stage_idx].stage_id
        if not output and stage_idx:
            source = self.stage_configs[stage_idx - 1].stage_id
            incoming = self.connectors.get(_connector_key(source, stage_id))
            if isinstance(incoming, SharedMemoryConnector) and incoming.cleanup(
                request_id
            ):
                return

        target = (
            self.stage_configs[stage_idx + 1].stage_id
            if stage_idx + 1 < len(self.stage_configs)
            else "router"
        )
        outgoing = self.connectors.get(_connector_key(stage_id, target))
        if isinstance(outgoing, SharedMemoryConnector):
            outgoing.cleanup(request_id)
        elif not output and target == "router" and outgoing is None:
            _unlink_shm(request_id)

    async def _format_output(
        self,
        stage_output: StageOutput,
        request_id: str,
        request_type: RequestType,
        ctx: dict,
        final_stage_id: int = 0,
        context: Context | None = None,
    ) -> AsyncGenerator[dict, None]:
        """Read OmniRequestOutput from connector (multi-node) or SHM (single-node) and format."""
        # --- Connector path (multi-node: router and final stage on different machines) ---
        router_connector = getattr(self, "connectors", {}).get(
            _connector_key(final_stage_id, "router")
        )
        meta_k = (
            stage_output.stage_connector_refs.get(str(final_stage_id))
            if stage_output.stage_connector_refs
            else None
        )
        if router_connector is not None and meta_k is not None:
            try:
                get_result = await ensure_awaited(
                    router_connector.get(
                        str(final_stage_id),
                        "router",
                        request_id,
                        metadata=meta_k,
                    )
                )
                payload_data = unwrap_connector_payload(get_result)
                if is_empty_payload(payload_data):
                    raise RuntimeError("empty payload returned by connector.get()")

                if isinstance(payload_data, dict) and "engine_inputs" in payload_data:
                    result = payload_data["engine_inputs"]
                    _restore_completion_output_attrs(
                        result,
                        payload_data.get("_dynamo_completion_output_attrs"),
                    )
                else:
                    result = payload_data
                logger.debug(
                    "Router: fetched final output via connector for %s", request_id
                )
            except Exception as e:
                logger.error("Router: connector.get() failed for %s: %s", request_id, e)
                yield {
                    "error": f"Router connector.get() failed: {e}",
                    "finished": True,
                }
                return
        else:
            # --- SHM fallback (single-node: router and final stage on same machine) ---
            shm_meta = stage_output.shm_meta
            if not shm_meta:
                logger.warning("Router: no shm_meta in stage output")
                return
            result = shm_deserialize(shm_meta)
        if _is_stopped(context):
            return
        chunk = await self._formatter.format(
            result, request_id, request_type=request_type, **ctx
        )
        if chunk:
            yield chunk
        else:
            final_output_type = getattr(result, "final_output_type", "unknown")
            logger.warning(
                "Router: formatter returned None, final_output_type=%s",
                final_output_type,
            )
            yield {
                "error": f"Formatter returned no output for type '{final_output_type}'",
                "finished": True,
            }


async def init_omni_stage_router(
    runtime: DistributedRuntime,
    config: OmniConfig,
    shutdown_endpoints: list,
) -> None:
    """Initialize OmniStageRouter as a Dynamo backend endpoint."""
    generate_endpoint = runtime.endpoint(
        f"{config.namespace}.{config.component}.{config.endpoint or 'generate'}"
    )
    shutdown_endpoints[:] = [generate_endpoint]

    router = OmniStageRouter(config, config.stage_configs_path)  # type: ignore[arg-type]

    setup_metrics_collection(config, generate_endpoint, logger)

    # Discover stage endpoints
    for stage_cfg in router.stage_configs:
        model_stage = getattr(
            stage_cfg.engine_args, "model_stage", f"stage{stage_cfg.stage_id}"
        )
        client = await runtime.endpoint(
            f"{config.namespace}.{model_stage}.generate"
        ).client()
        await client.wait_for_instances()
        router.set_stage_client(model_stage, client)

    final_cfg = router.stage_configs[-1]
    final_output_type = getattr(final_cfg, "final_output_type", "image")
    model_type = get_output_modalities(config.output_modalities, config.model)
    if model_type is None:
        model_type = _resolve_model_type(final_output_type)

    await register_model(
        ModelInput.Text,
        model_type,
        generate_endpoint,
        config.model,
        config.served_model_name,
        # OmniStageRouter is the user-visible front for an internal
        # multi-stage pipeline; the per-stage workers are private. From
        # the frontend's topology view, the router serves end-to-end as
        # Aggregated with no peer dependencies.
        worker_type=WorkerType.Aggregated,
        needs=[],
        # Stage 0 does not load input_reference into the image prompt.
        user_data={"image_edits": {"schema_version": 1, "max_input_images": 0}},
    )
    register_model_taint_route(runtime, generate_endpoint)
    logger.info("OmniStageRouter registered at '%s'", generate_endpoint)

    try:
        await generate_endpoint.serve_endpoint(
            router.generate,
            graceful_shutdown=True,
            metrics_labels=[
                (
                    prometheus_names.labels.MODEL,
                    config.served_model_name or config.model,
                ),
                (
                    prometheus_names.labels.MODEL_NAME,
                    config.served_model_name or config.model,
                ),
            ],
        )
    except Exception as e:
        logger.error("OmniStageRouter endpoint failed: %s", e)
        raise
