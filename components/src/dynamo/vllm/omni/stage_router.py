# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage router for disaggregated omni pipelines."""

import json
import logging
import uuid
from contextlib import aclosing
from typing import Any, AsyncGenerator, Dict, List

from vllm_omni.distributed.omni_connectors import initialize_orchestrator_connectors

from dynamo import prometheus_names
from dynamo.common.model_taints import register_model_taint_route
from dynamo.common.protocols.image_protocol import NvCreateImageRequest
from dynamo.common.storage import get_fs
from dynamo.common.utils.cmaf_video import is_cmaf_request
from dynamo.common.utils.output_modalities import (
    RequestType,
    get_output_modalities,
    parse_request_type,
)
from dynamo.llm import ModelInput, WorkerType, register_model
from dynamo.llm.exceptions import InvalidArgument
from dynamo.runtime import DistributedRuntime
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
    _resolve_model_type,
    _restore_completion_output_attrs,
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


def _cmaf_failure(request_id: str) -> str:
    """What a client is told when its CMAF stream fails.

    The frontend forwards this text to the client, so it names the request and
    nothing else: the cause, which can quote a path or ffmpeg's stderr, goes to
    the log under the same request id.
    """
    return f"CMAF video stream failed (request {request_id})"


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
            _, self.connectors = initialize_orchestrator_connectors(connector_configs_path)  # type: ignore[arg-type]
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
        context,  # noqa: ARG002 — context unused; router generates its own request_id
    ) -> AsyncGenerator[dict, None]:
        """Run the request through each stage and format the final output."""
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

        # Set by the frontend's CMAF route only: nothing a client sends can
        # select CMAF output on another route.
        cmaf = request_type == RequestType.VIDEO_GENERATION and is_cmaf_request(
            request.get("extra_args")
        )
        if cmaf:
            # The stream is encoded in this process. If it cannot be, say so
            # before the stages generate a clip nobody can be sent.
            try:
                self._formatter.check_cmaf_ready()
            except RuntimeError as e:
                logger.error(
                    "Router: CMAF request %s refused before generation: %s",
                    request_id,
                    e,
                )
                yield self._formatter.cmaf_error(request_id, _cmaf_failure(request_id))
                return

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
                # This is a workaround for now to pass in the raw request to stage 0. StageRequest validates it but ignores any unknown keys, so it gets passed through.
                stage_request = {"request_id": request_id, **request}
            else:
                stage_request = stage_outputs[-1].to_next_stage_request(request_id)

            raw_stage_output = {}
            logger.info(
                "Router: stage %d request keys=%s",
                stage_idx,
                list(stage_request.keys()),
            )
            # For now, it is just one chunk output from the stage. Keeping the loop style in mind if in future we decide to stream multiple chunks from the stage.
            async for chunk in await client.round_robin(stage_request):
                data = chunk.data()
                if isinstance(data, (str, bytes)):
                    data = json.loads(data)
                raw_stage_output.update(data)
            stage_outputs.append(StageOutput.model_validate(raw_stage_output))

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

        if cmaf:
            async for chunk in self._stream_cmaf(
                final,
                request_id,
                fmt_ctx,
                final_stage_id=self.stage_configs[-1].stage_id,
                context=context,
            ):
                yield chunk
            return

        async for chunk in self._format_output(
            final,
            request_id,
            request_type,
            fmt_ctx,
            final_stage_id=self.stage_configs[-1].stage_id,
        ):
            yield chunk

    async def _format_output(
        self,
        stage_output: StageOutput,
        request_id: str,
        request_type: RequestType,
        ctx: dict,
        final_stage_id: int = 0,
    ) -> AsyncGenerator[dict, None]:
        """Read OmniRequestOutput from connector (multi-node) or SHM (single-node) and format."""
        try:
            result = await self._fetch_final_output(
                stage_output, request_id, final_stage_id
            )
        except RuntimeError as e:
            yield {"error": str(e), "finished": True}
            return
        if result is None:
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

    async def _stream_cmaf(
        self,
        stage_output: StageOutput,
        request_id: str,
        ctx: dict,
        final_stage_id: int = 0,
        context: Any = None,
    ) -> AsyncGenerator[dict, None]:
        """Stream the final stage's clip to the frontend as CMAF frames.

        The whole clip arrives from the final stage in one piece, so encoding
        and chunking happen on this side of the stage boundary. A failure, at
        any point, becomes a terminal failed response: a bare end of stream
        would be indistinguishable from success. See DEP 0017.
        """
        try:
            result = await self._fetch_final_output(
                stage_output, request_id, final_stage_id
            )
            if result is None:
                raise RuntimeError("Final stage produced no output")
            cmaf_ctx = {"fps": ctx["fps"]} if "fps" in ctx else {}
            if context is not None:
                # The stages are done; the encode session watches the request.
                cmaf_ctx["cancelled"] = context.async_killed_or_stopped
            async with aclosing(
                self._formatter.stream_cmaf(result, request_id, **cmaf_ctx)
            ) as frames:
                async for frame in frames:
                    yield frame
        except Exception as e:
            # The exception text can carry ffmpeg's stderr or connector detail,
            # and the frontend forwards this response's error to the client. The
            # detail stays in the log, under the request id the client is given.
            logger.error("Router: CMAF stream failed for %s: %s", request_id, e)
            yield self._formatter.cmaf_error(request_id, _cmaf_failure(request_id))

    async def _fetch_final_output(
        self,
        stage_output: StageOutput,
        request_id: str,
        final_stage_id: int = 0,
    ) -> Any:
        """Read the final stage's output from the connector (multi-node) or SHM (single-node).

        Returns:
            Any: The stage output, or ``None`` when the stage output references
                no payload at all.

        Raises:
            RuntimeError: If the connector cannot deliver the payload.
        """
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
                raise RuntimeError(f"Router connector.get() failed: {e}") from e
        else:
            # --- SHM fallback (single-node: router and final stage on same machine) ---
            shm_meta = stage_output.shm_meta
            if not shm_meta:
                logger.warning("Router: no shm_meta in stage output")
                return None
            result = shm_deserialize(shm_meta)
        return result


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
