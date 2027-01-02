# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-stage omni worker for disaggregated pipelines."""

import asyncio
import atexit
import contextlib
import importlib
import inspect
import logging
import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass, replace
from enum import Enum
from functools import partial
from multiprocessing.shared_memory import SharedMemory
from typing import Any, AsyncGenerator, Callable, Coroutine, Iterator, TypeVar

import torch
import yaml
from vllm.exceptions import VLLMClientError, VLLMValidationError
from vllm_omni.config import register_pipeline
from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.distributed.omni_connectors import initialize_orchestrator_connectors
from vllm_omni.engine.orchestrator import build_engine_core_request_from_tokens
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.async_omni_base import ABORT_TIMEOUT_S
from vllm_omni.entrypoints.stage_utils import serialize_obj, shm_write_bytes
from vllm_omni.inputs.data import OmniTokensPrompt

from dynamo import prometheus_names
from dynamo.llm import ModelType
from dynamo.runtime import Context, DistributedRuntime
from dynamo.vllm.errors import vllm_client_error_to_public_error
from dynamo.vllm.health_check import VllmOmniHealthCheckPayload
from dynamo.vllm.main import setup_metrics_collection
from dynamo.vllm.omni.args import OmniConfig
from dynamo.vllm.omni.connectors import register_dynamoomni_nixl_connector
from dynamo.vllm.omni.request_validation import (
    apply_json_schema_response_format,
    json_schema_stage_index,
)
from dynamo.vllm.omni.types import StageEngine, StageRequest, _int_keyed
from dynamo.vllm.omni.utils import (
    _build_sampling_params,
    ensure_awaited,
    is_empty_payload,
    parse_omni_request,
    resolve_stage_configs,
    unwrap_connector_payload,
)

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


def _is_stopped(context: Context | None) -> bool:
    return context is not None and (context.is_stopped() or context.is_killed())


def _unlink_shm(name: str) -> None:
    """Discard a final output without copying or decoding the payload."""
    # The other end of a cancelled stream may have already unlinked it.
    with contextlib.suppress(FileNotFoundError):
        with contextlib.closing(SharedMemory(name=name)) as segment:
            segment.unlink()


async def _cleanup_unpublished_output(
    connector: Any, request_id: str, from_stage: str, to_stage: str
) -> None:
    # Transfer engines such as Mooncake key producer buffers by stage pair.
    # Check the cleanup API only on disconnect, without importing optional engines.
    cleanup = connector.cleanup
    if {"from_stage", "to_stage"} <= inspect.signature(cleanup).parameters.keys():
        result = cleanup(request_id, from_stage=from_stage, to_stage=to_stage)
    else:
        result = cleanup(request_id)
    await ensure_awaited(result)


async def _finish_cleanup(cleanup: asyncio.Future[Any]) -> None:
    """Let a pending abort finish even if the caller drops the stream."""
    try:
        await asyncio.shield(cleanup)
    except asyncio.CancelledError:
        await asyncio.gather(cleanup, return_exceptions=True)
        raise


async def _run_stage(
    work: Coroutine[Any, Any, _T],
    context: Context | None,
    *,
    abort: Callable[[], Coroutine[Any, Any, None]] | None = None,
) -> _T | None:
    """Race the whole stage against disconnect, even before its first chunk."""
    if context is None:
        return await work

    stopped = asyncio.ensure_future(context.async_killed_or_stopped())
    task = asyncio.create_task(work)
    try:
        await asyncio.wait((task, stopped), return_when=asyncio.FIRST_COMPLETED)
        if stopped.done():
            stopped.result()
            return None
        return task.result()
    finally:
        stopped.cancel()
        try:
            # Engines with an explicit abort need the reader to stay open.
            if not task.done() and abort is not None:
                await abort()
        finally:
            cancelling = task.cancel()
            drain = asyncio.gather(task, stopped, return_exceptions=True)
            if cancelling:
                await _finish_cleanup(drain)
            else:
                await drain


@dataclass
class _Proxy:
    """Satisfies stage_list[i].engine_outputs for processor functions.

    Processor functions (e.g. ar2diffusion) access stage_list[i].engine_outputs
    as a list of OmniRequestOutput objects.
    """

    engine_outputs: Any = None


class OmniStageWorker:
    """Single-stage worker: fetches inputs → runs processor → runs engine → writes output.

    For stage 0: gets engine_inputs directly from request.
    For stage N > 0: fetches previous stage outputs from connectors via stage_connector_refs,
    runs the pre-processor (e.g. thinker2talker) to produce this stage's engine inputs,
    then runs the engine.

    Non-final stages write output to a connector and yield stage_connector_refs for the router.
    Final stages write to SHM and yield shm_meta for the router to format.
    """

    def __init__(
        self,
        engine: StageEngine,
        stage_config: Any,
        connectors: dict,
        stage_id: int,
        output_modalities: list | None = None,
        default_video_fps: int = 16,
    ) -> None:
        self.engine = engine
        self.stage_id = stage_id
        self.connectors = connectors  # {(from_stage, to_stage): vllm_omni connector}
        self._output_modalities = output_modalities or []
        self._default_video_fps = default_video_fps
        self.stage_config = stage_config

        func_path = getattr(stage_config, "custom_process_input_func", None)
        self._processor = _load_processor(func_path)
        self._engine_input_source: list[int] = getattr(
            stage_config, "engine_input_source", []
        )
        self._requires_mm: bool = getattr(
            stage_config, "requires_multimodal_data", False
        )

    async def generate(
        self, request: dict, context: Context
    ) -> AsyncGenerator[dict, None]:
        if _is_stopped(context):
            return

        schema_stage = json_schema_stage_index(
            request,
            [self.stage_config],
            staged=True,
            output_modalities=self._output_modalities,
        )
        req = StageRequest.model_validate(request)
        request_id = req.request_id or context.id()
        original_prompt = req.original_prompt
        # JSON sends dict keys as strings; normalize to int for stage_connector_refs.
        stage_connector_refs = _int_keyed(req.stage_connector_refs)

        # --- Resolve engine inputs ---
        sampling_params_list_override: dict | None = None
        if stage_connector_refs:
            # Stage N > 0: fetch previous stage outputs from connectors, run pre-processor.
            sampling_params_list_override = req.sampling_params_list
            try:
                stage_list = await ensure_awaited(
                    self._fetch_stage_inputs(stage_connector_refs, request_id)
                )
            except RuntimeError as e:
                if not _is_stopped(context):
                    yield {"error": str(e), "finished": True}
                return

            if _is_stopped(context):
                return
            if len(stage_list) != len(
                self._engine_input_source or stage_connector_refs
            ):
                logger.warning(
                    "Stage %d: expected %d stage inputs, got %d",
                    self.stage_id,
                    len(self._engine_input_source or stage_connector_refs),
                    len(stage_list),
                )

            if self._processor is not None:
                prompt = self._process_stage_inputs(stage_list, original_prompt)
                if isinstance(prompt, list) and len(prompt) == 1:
                    prompt = prompt[0]
            else:
                # No processor: check if the upstream output has the
                # structure needed to build an OmniEngineCoreRequest
                # (e.g. code2wav receiving token_ids from talker).
                # Otherwise fall back to passing the raw data directly.
                upstream = stage_list[-1].engine_outputs[0]
                if hasattr(upstream, "outputs") and upstream.outputs:
                    try:
                        prompt = self._build_engine_core_request_from_upstream(
                            stage_list, request_id, sampling_params_list_override
                        )
                    except VLLMValidationError as e:
                        raise vllm_client_error_to_public_error(e) from e
                    except RuntimeError as e:
                        yield {"error": str(e), "finished": True}
                        return
                else:
                    prompt = upstream
        elif req.request_id is not None or schema_stage is not None:
            # Stage 0 via router: raw request forwarded with request_id — parse it.
            parsed = await parse_omni_request(
                request,
                self._output_modalities,
                self._default_video_fps,
                tokenizer_getter=self.engine.get_tokenizer,
                stage_config=self.stage_config,
            )
            if _is_stopped(context):
                return
            prompt = parsed["engine_inputs"]
            original_prompt = parsed["original_prompt"]
            sampling_params_list_override = parsed["sampling_params_list"]
        else:
            # Direct frontend → stage (single-stage, no router).
            prompt = request

        logger.debug(
            "Stage %d: engine.generate for %s — prompt type=%s",
            self.stage_id,
            request_id,
            type(prompt).__name__,
        )

        try:
            sp = _build_sampling_params(
                self.stage_config, sampling_params_list_override
            )
            if schema_stage is not None:
                sp = [apply_json_schema_response_format(request, sp[0] if sp else None)]
        except VLLMClientError as e:
            raise vllm_client_error_to_public_error(e) from e

        last_result = None

        async def generate_stage() -> bool:
            nonlocal last_result
            if _is_stopped(context):
                return False
            async for chunk in self.engine.generate(
                prompt, request_id=request_id, sampling_params_list=sp
            ):
                last_result = chunk
            return True

        try:
            completed = await _run_stage(
                generate_stage(),
                context,
                abort=partial(self._abort_generation, request_id),
            )
        except VLLMClientError as e:
            raise vllm_client_error_to_public_error(e) from e
        except Exception as e:
            if schema_stage is not None:
                raise
            logger.error(
                "Stage %d engine error for %s: %s",
                self.stage_id,
                request_id,
                e,
                exc_info=True,
            )
            if not _is_stopped(context):
                yield {"error": str(e), "finished": True}
            return

        if not completed or _is_stopped(context):
            return
        _ensure_cumulative_token_ids(last_result)

        # --- Write output ---
        # Check for a downstream connector first, regardless of final_output.
        # In vllm-omni's native mode, multiple stages can set final_output=True
        # (meaning "produces user-visible output"). In Dynamo's disaggregated
        # mode the actual pipeline topology — connector edges from the YAML —
        # determines whether output should go to a connector or to SHM.
        from_s, to_s = _connector_key(self.stage_id, self.stage_id + 1)
        connector = self.connectors.get((from_s, to_s))
        if connector is not None:
            try:
                put_result = await ensure_awaited(
                    connector.put(  # type: ignore[arg-type]
                        from_s,
                        to_s,
                        request_id,
                        _prepare_connector_payload(
                            last_result,
                            from_stage=self.stage_id,
                            to_stage=self.stage_id + 1,
                        ),
                    )
                )
                ok, _, metadata = put_result
            except Exception as e:
                logger.error(
                    "Stage %d: connector.put() raised %s: %s",
                    self.stage_id,
                    type(e).__name__,
                    e,
                    exc_info=True,
                )
                if not _is_stopped(context):
                    yield {"error": f"connector.put() raised: {e}", "finished": True}
                return
            if _is_stopped(context):
                if ok:
                    await _cleanup_unpublished_output(
                        connector, request_id, from_s, to_s
                    )
                return
            if not ok:
                yield {"error": "connector.put() failed", "finished": True}
                return
            out: dict = {
                "original_prompt": original_prompt,
                "stage_connector_refs": {
                    **{str(k): v for k, v in stage_connector_refs.items()},
                    str(self.stage_id): metadata,
                },
                "finished": True,
            }
            if sampling_params_list_override is not None:
                out["sampling_params_list"] = sampling_params_list_override
            yield out
            return

        # Final stage -> router: check for a YAML-configured connector for the
        # (stage_id -> "router") edge before falling back to SHM.  A connector
        # here enables multi-node deployments where the router and final stage
        # worker reside on different machines (SHM requires same host).
        router_connector = self.connectors.get(_connector_key(self.stage_id, "router"))
        if router_connector is not None:
            try:
                rput_result = await ensure_awaited(
                    router_connector.put(  # type: ignore[arg-type]
                        from_s,
                        "router",
                        request_id,
                        _prepare_connector_payload(
                            last_result,
                            from_stage=self.stage_id,
                            to_stage="router",
                        ),
                    )
                )
                ok, _, metadata = rput_result
            except Exception as e:
                logger.error(
                    "Stage %d: router connector.put() raised %s: %s",
                    self.stage_id,
                    type(e).__name__,
                    e,
                    exc_info=True,
                )
                if not _is_stopped(context):
                    yield {
                        "error": f"router connector.put() raised: {e}",
                        "finished": True,
                    }
                return
            if _is_stopped(context):
                if ok:
                    await _cleanup_unpublished_output(
                        router_connector, request_id, from_s, "router"
                    )
                return
            if not ok:
                yield {"error": "router connector.put() failed", "finished": True}
                return
            yield {
                "stage_connector_refs": {str(self.stage_id): metadata},
                "finished": True,
            }
            return

        # SHM fallback -- only works when router and final stage are on the same node.
        shm_meta = shm_write_bytes(serialize_obj(last_result), name=request_id)
        if _is_stopped(context):
            _unlink_shm(shm_meta["name"])
            return
        yield {"shm_meta": shm_meta, "finished": True}

    async def _abort_generation(self, request_id: str) -> None:
        # AsyncOmni.generate() already performs a bounded abort on cancellation.
        # An explicit abort here can spend a second timeout on the same request.
        if isinstance(self.engine, AsyncOmni) or not hasattr(self.engine, "abort"):
            return

        abort = self.engine.abort(request_id)
        try:
            await _finish_cleanup(
                asyncio.create_task(asyncio.wait_for(abort, ABORT_TIMEOUT_S))
            )
        except (TimeoutError, RuntimeError):
            logger.warning(
                "Stage %d failed to abort %s", self.stage_id, request_id, exc_info=True
            )

    def _build_engine_core_request_from_upstream(
        self,
        stage_list: list[_Proxy],
        request_id: str,
        sampling_params_list_override: dict | None,
    ):
        """Build an OmniEngineCoreRequest from the upstream stage output.

        Used for stages without a custom processor (e.g. code2wav).  Mirrors
        what the native orchestrator does via ``build_engine_core_request_from_tokens``
        and ``_forward_to_next_stage``.  Building an ``EngineCoreRequest``
        bypasses ``InputProcessor.process_inputs()`` which would fail for
        non-autoregressive stages (``worker_type: generation``) with
        "This model does not support generation".

        Raises RuntimeError on unexpected upstream output structure.
        """
        try:
            # engine_outputs[0]: first (and only) RequestOutput — Dynamo
            # processes one request at a time per stage.
            # outputs[0]: first CompletionOutput (n=1 sampling).
            # Matches native orchestrator's process_engine_inputs pattern.
            upstream = stage_list[-1].engine_outputs[0]
            token_ids = upstream.outputs[0].token_ids
        except (IndexError, AttributeError) as e:
            raise RuntimeError(
                f"Stage {self.stage_id}: cannot extract token_ids from "
                f"upstream output: {e}"
            ) from e

        tokens_prompt = OmniTokensPrompt(prompt_token_ids=list(token_ids))
        sp_list = _build_sampling_params(
            self.stage_config, sampling_params_list_override
        )
        params = sp_list[0] if sp_list else None
        prompt = build_engine_core_request_from_tokens(
            request_id=request_id,
            prompt=tokens_prompt,
            params=params,
        )
        # StagePool.submit_initial() registers the request on admission.
        prompt.external_req_id = prompt.request_id
        return prompt

    def _process_stage_inputs(self, stage_list: list[_Proxy], original_prompt: Any):
        """Call vLLM-Omni stage processors using the v0.20 transition API."""
        if self._processor is None:
            raise RuntimeError(f"Stage {self.stage_id}: no processor configured")

        signature = inspect.signature(self._processor)
        positional_params = [
            parameter
            for parameter in signature.parameters.values()
            if parameter.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
        ]
        parameter_names = [parameter.name for parameter in positional_params]

        if parameter_names[:2] == ["stage_list", "engine_input_source"]:
            logger.debug(
                "Stage %d: processor dispatch branch=stage_list parameters=%s",
                self.stage_id,
                parameter_names,
            )
            return self._processor(
                stage_list,
                self._engine_input_source,
                [original_prompt],
                self._requires_mm,
            )

        source_outputs = [
            output
            for stage_input in stage_list
            for output in (stage_input.engine_outputs or [])
        ]
        if _accepts_source_outputs_processor(parameter_names):
            logger.debug(
                "Stage %d: processor dispatch branch=source_outputs parameters=%s",
                self.stage_id,
                parameter_names,
            )
            if len(parameter_names) >= 4:
                return self._processor(
                    source_outputs,
                    original_prompt,
                    self._requires_mm,
                    None,
                )
            return self._processor(
                source_outputs,
                original_prompt,
                self._requires_mm,
            )

        raise TypeError(
            f"Stage {self.stage_id}: unsupported processor signature for "
            f"{self._processor!r}; expected stage-list parameters "
            "('stage_list', 'engine_input_source', ...) or source-output "
            "parameters ('source_outputs', 'original_prompt', ...), got "
            f"{parameter_names}"
        )

    def _fetch_stage_inputs(
        self, stage_connector_refs: dict[int, Any], request_id: str
    ) -> list[_Proxy]:
        """Backward-compatible synchronous wrapper for unit tests/callers.

        Runtime pipeline code should use ``_fetch_stage_inputs_async``.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self._fetch_stage_inputs_async(stage_connector_refs, request_id)
            )
        return self._fetch_stage_inputs_async(stage_connector_refs, request_id)  # type: ignore[return-value]

    async def _fetch_stage_inputs_async(
        self, stage_connector_refs: dict[int, Any], request_id: str
    ) -> list[_Proxy]:
        """Fetch previous stage outputs from connectors for the processor/engine.

        Fetches only the stages listed in engine_input_source (or all refs if empty).
        Returns _Proxy objects in engine_input_source order.
        Raises RuntimeError on any failure so the caller can propagate it as an error chunk.
        """
        sources = self._engine_input_source or sorted(stage_connector_refs.keys())
        stage_list = []
        for stage_k in sources:
            if (meta_k := stage_connector_refs.get(stage_k)) is None:
                raise RuntimeError(
                    f"Stage {self.stage_id}: no connector ref for source stage {stage_k}"
                )
            if (
                connector := self.connectors.get(_connector_key(stage_k, self.stage_id))
            ) is None:
                raise RuntimeError(
                    f"Stage {self.stage_id}: no connector for edge ({stage_k}→{self.stage_id})"
                )
            try:
                get_result = await ensure_awaited(
                    connector.get(
                        str(stage_k),
                        str(self.stage_id),
                        request_id,
                        metadata=meta_k,
                    )
                )
            except Exception as e:
                raise RuntimeError(
                    f"Stage {self.stage_id}: connector.get() failed: {e}"
                ) from e
            payload_data = unwrap_connector_payload(get_result)
            if is_empty_payload(payload_data):
                raise RuntimeError(
                    f"Stage {self.stage_id}: empty payload from connector ({stage_k}→{self.stage_id})"
                )
            if isinstance(payload_data, dict) and "engine_inputs" in payload_data:
                engine_inputs = payload_data["engine_inputs"]
                _restore_completion_output_attrs(
                    engine_inputs,
                    payload_data.get("_dynamo_completion_output_attrs"),
                )
            else:
                engine_inputs = payload_data
            _ensure_cumulative_token_ids(engine_inputs)
            stage_list.append(_Proxy(engine_outputs=[engine_inputs]))
        return stage_list


async def init_omni_stage(
    runtime: DistributedRuntime,
    config: OmniConfig,
    shutdown_endpoints: list,
    shutdown_event: asyncio.Event | None = None,
) -> None:
    """Initialize a single omni stage worker.

    Mirrors init_omni() setup pattern exactly to avoid routing/handler issues.
    """
    if config.stage_id is None:
        raise ValueError("--stage-id is required for stage worker initialization")
    stage_id: int = config.stage_id

    trust_remote_code: bool = bool(
        getattr(getattr(config, "engine_args", None), "trust_remote_code", False)
    )

    resolved_path, stage_configs = resolve_stage_configs(
        config.model,
        trust_remote_code=trust_remote_code,
        deploy_config_path=config.stage_configs_path,
    )
    connector_configs_path = _ensure_stage_connectors(
        resolved_path,
        stage_configs,
    )
    # Only register NixlConnector if it's actually used in stage configs
    if _uses_nixl_connector(connector_configs_path, stage_configs):
        try:
            register_dynamoomni_nixl_connector()
        except Exception as e:
            logger.error("Stage %d: failed to register NixlConnector: %s", stage_id, e)
            raise

    if stage_id >= len(stage_configs):
        raise ValueError(
            f"--stage-id {stage_id} out of range (YAML has {len(stage_configs)} stages)"
        )
    my_config = stage_configs[stage_id]
    stage_type: str = getattr(my_config, "stage_type", "llm")

    # Stage worker registers at {ns}.{model_stage}.generate — NOT {ns}.backend.generate.
    # Router registers at {ns}.backend.generate and discovers workers by model_stage.
    model_stage = getattr(my_config.engine_args, "model_stage", f"stage{stage_id}")
    generate_endpoint = runtime.endpoint(f"{config.namespace}.{model_stage}.generate")
    shutdown_endpoints[:] = [generate_endpoint]

    engine = _create_engine(
        config.model,
        my_config,
        stage_type,
        stage_id,
        trust_remote_code,
        config.stage_configs_path,
    )
    logger.info("Stage %d: engine created (type=%s)", stage_id, stage_type)

    # Connectors for inter-stage output transfer — type determined by YAML config
    # (SharedMemoryConnector, MooncakeConnector, etc.)
    _, connectors = initialize_orchestrator_connectors(connector_configs_path)  # type: ignore[arg-type]

    worker = OmniStageWorker(
        engine=engine,
        stage_config=my_config,
        connectors=connectors,
        output_modalities=config.output_modalities,
        default_video_fps=config.default_video_fps,
        stage_id=stage_id,
    )

    setup_metrics_collection(config, generate_endpoint, logger)

    if config.engine_args.data_parallel_rank:
        logger.info(
            "Stage %d: non-leader DP rank %d; waiting for shutdown",
            stage_id,
            config.engine_args.data_parallel_rank,
        )
        if shutdown_event is not None:
            await shutdown_event.wait()
        return

    logger.info(
        "Stage %d: serving internal stage endpoint '%s' (not registering model)",
        stage_id,
        generate_endpoint,
    )
    health_check_payload = (
        await VllmOmniHealthCheckPayload.create(engine)  # type: ignore[arg-type]
    ).to_dict()

    try:
        await generate_endpoint.serve_endpoint(
            worker.generate,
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
            health_check_payload=health_check_payload,
        )
    except Exception as e:
        logger.error("Stage %d: endpoint failed: %s", stage_id, e)
        raise


def _connector_key(from_stage: int | str, to_stage: int | str) -> tuple[str, str]:
    """Build the connector dict key used by initialize_orchestrator_connectors."""
    return (str(from_stage), str(to_stage))


def _uses_nixl_connector(
    stage_configs_path: str | None, stage_configs: list[Any]
) -> bool:
    """Check if any stage connector uses NixlConnector."""
    if stage_configs_path is None:
        return False
    try:
        with open(stage_configs_path) as f:
            raw = f.read()
    except OSError:
        return False

    try:
        deploy_config = yaml.safe_load(raw) or {}
    except Exception as exc:
        logger.error(
            "_uses_nixl_connector: failed to parse %s: %s", stage_configs_path, exc
        )
        raise

    if not isinstance(deploy_config, dict):
        raise ValueError(
            f"_uses_nixl_connector: {stage_configs_path} did not yield a mapping "
            f"(got {type(deploy_config).__name__})"
        )

    # Check both root-level connectors and runtime.connectors (YAML structure varies)
    connectors_list = []

    # Root-level connectors (synthesized by _ensure_stage_connectors)
    if isinstance(deploy_config.get("connectors"), dict):
        connectors_list.append(deploy_config["connectors"])

    # Runtime.connectors (user-defined in stage config YAML)
    runtime = deploy_config.get("runtime")
    if isinstance(runtime, dict) and isinstance(runtime.get("connectors"), dict):
        connectors_list.append(runtime["connectors"])

    for stage in deploy_config.get("stages", []):
        if isinstance(stage, dict):
            for key in ("input_connectors", "output_connectors"):
                if isinstance(stage.get(key), dict):
                    connectors_list.append(stage[key])

    for connectors in connectors_list:
        for connector_config in connectors.values():
            if not isinstance(connector_config, dict):
                continue
            connector_type = connector_config.get("name", "")
            if connector_type in ("NixlConnector", "DynamoOmniNixlConnector"):
                return True

    return False


def _load_processor(func_path: str | None) -> Any:
    """Load a processor function from a dotted module path, or return None."""
    if not func_path:
        return None
    module_path, func_name = func_path.rsplit(".", 1)
    return getattr(importlib.import_module(module_path), func_name)


def _ensure_stage_connectors(
    stage_configs_path: str | None, stage_configs: list[Any]
) -> str | None:
    """Add default SHM connector edges for stage configs that omit them."""
    if stage_configs_path is None:
        return None
    try:
        with open(stage_configs_path) as f:
            deploy_config = yaml.safe_load(f) or {}
    except OSError:
        logger.warning(
            "Could not read stage config %s; using it without connector synthesis",
            stage_configs_path,
        )
        return stage_configs_path

    if not isinstance(deploy_config, dict):
        return stage_configs_path

    stages = deploy_config.get("stages")
    if not isinstance(stages, list):
        return stage_configs_path

    stages_by_id = {
        int(stage.get("stage_id", idx)): stage
        for idx, stage in enumerate(stages)
        if isinstance(stage, dict)
    }
    connector_name = "connector_of_shared_memory"
    changed = False

    sections = [deploy_config, deploy_config.get("runtime", {})]
    sections.extend(
        {"connectors": stage.get(key, {})}
        for stage in stages
        if isinstance(stage, dict)
        for key in ("input_connectors", "output_connectors")
    )
    for section in sections:
        if not isinstance(section, dict):
            continue
        definitions = section.get("connectors", {})
        if not isinstance(definitions, dict):
            continue
        for connector in definitions.values():
            if isinstance(connector, dict) and connector.get("name") == "NixlConnector":
                connector["name"] = "DynamoOmniNixlConnector"
                changed = True

    for stage_config in stage_configs:
        to_stage = int(getattr(stage_config, "stage_id", -1))
        if to_stage < 0:
            continue
        stage = stages_by_id.get(to_stage)
        if stage is None:
            continue
        input_connectors = stage.setdefault("input_connectors", {})
        if not isinstance(input_connectors, dict):
            continue
        for from_stage in getattr(stage_config, "engine_input_source", []) or []:
            connector_key = f"from_stage_{int(from_stage)}"
            if connector_key not in input_connectors:
                input_connectors[connector_key] = connector_name
                changed = True

    if not changed:
        return stage_configs_path

    connectors = deploy_config.setdefault("connectors", {})
    if not isinstance(connectors, dict):
        raise ValueError(
            f"'connectors' in {stage_configs_path} must be a mapping to "
            f"synthesize {connector_name}; got {type(connectors).__name__}"
        )
    connectors.setdefault(
        connector_name,
        {
            "name": "SharedMemoryConnector",
            "extra": {},
        },
    )

    tmp_dir = tempfile.mkdtemp(prefix=f"dynamo_omni_stage_{os.getpid()}_")
    tmp_path = os.path.join(tmp_dir, "stage_config.yaml")
    with open(tmp_path, "w") as tmp:
        yaml.safe_dump(deploy_config, tmp, sort_keys=False)

    atexit.register(_cleanup_temp_stage_config, tmp_dir)
    logger.info(
        "Prepared stage connectors in %s from %s",
        tmp_path,
        stage_configs_path,
    )
    return tmp_path


def _cleanup_temp_stage_config(path: str) -> None:
    try:
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.unlink(path)
    except OSError:
        pass


def _prepare_connector_payload(
    engine_inputs: Any,
    from_stage: int | None = None,
    to_stage: int | str | None = None,
) -> Any:
    """Build connector payload for inter-stage transfer.

    Connector payloads are regular Python objects. Connectors that advertise
    raw-data support (including NIXL) can serialize/deserialize these payloads
    directly
    """
    _ = (from_stage, to_stage)
    # Preserve completion-only fields that some serializers may drop.
    _promote_request_multimodal_output(engine_inputs)
    output_attrs = _collect_completion_output_attrs(engine_inputs)
    if len(output_attrs) == 0:
        return engine_inputs
    return {
        "engine_inputs": engine_inputs,
        "_dynamo_completion_output_attrs": output_attrs,
    }


def _collect_completion_output_attrs(engine_inputs: Any) -> list[dict[str, Any]]:
    output_attrs: list[dict[str, Any]] = []
    for output in _iter_completion_outputs(engine_inputs):
        attrs: dict[str, Any] = {}
        cumulative_token_ids = getattr(output, "cumulative_token_ids", None)
        if cumulative_token_ids is not None:
            attrs["cumulative_token_ids"] = list(cumulative_token_ids)
        multimodal_output = getattr(output, "multimodal_output", None)
        if multimodal_output is not None and not is_empty_payload(multimodal_output):
            attrs["multimodal_output"] = multimodal_output
        output_attrs.append(attrs)
    return output_attrs


def _promote_request_multimodal_output(engine_inputs: Any) -> None:
    """Expose request-level multimodal payloads on the sole completion output."""
    request_multimodal_output = getattr(engine_inputs, "multimodal_output", None)
    if request_multimodal_output is None or is_empty_payload(request_multimodal_output):
        return

    outputs = _iter_completion_outputs(engine_inputs)
    if len(outputs) != 1:
        return

    completion = outputs[0]
    completion_mm = getattr(completion, "multimodal_output", None)
    if completion_mm is None or is_empty_payload(completion_mm):
        completion.multimodal_output = request_multimodal_output


def _restore_completion_output_attrs(
    engine_inputs: Any, output_attrs: Any | None
) -> None:
    if not isinstance(output_attrs, list):
        return
    for output, attrs in zip(
        _iter_completion_outputs(engine_inputs), output_attrs, strict=False
    ):
        if not isinstance(attrs, dict):
            continue
        if "cumulative_token_ids" in attrs:
            output.cumulative_token_ids = list(attrs["cumulative_token_ids"])
        if "multimodal_output" in attrs:
            output.multimodal_output = attrs["multimodal_output"]


def _ensure_cumulative_token_ids(engine_inputs: Any) -> None:
    """Bridge vLLM 0.20 CompletionOutput into vLLM-Omni stage processors."""
    for output in _iter_completion_outputs(engine_inputs):
        if not hasattr(output, "cumulative_token_ids") and hasattr(output, "token_ids"):
            output.cumulative_token_ids = list(output.token_ids)


def _iter_completion_outputs(engine_inputs: Any):
    outputs = getattr(engine_inputs, "outputs", None)
    if outputs is None:
        request_output = getattr(engine_inputs, "request_output", None)
        outputs = getattr(request_output, "outputs", None)
    if outputs is None:
        return []
    if isinstance(outputs, (list, tuple)):
        return list(outputs)
    if isinstance(outputs, torch.Tensor):
        return []
    try:
        return list(outputs)
    except TypeError:
        return []


def _accepts_source_outputs_processor(parameter_names: list[str]) -> bool:
    if len(parameter_names) < 3:
        return False
    return (
        parameter_names[0] == "source_outputs"
        and (parameter_names[1] in {"original_prompt", "prompt"})
        and (parameter_names[2] in {"requires_mm", "requires_multimodal_data"})
    )


@contextlib.contextmanager
def _register_single_stage_pipeline(
    model: str,
    stage_id: int,
    trust_remote_code: bool,
    deploy_config_path: str | None,
) -> Iterator[str]:
    """Register a one-stage pipeline for this worker, yielding its lookup key.

    The entry is removed once the caller has built its engine: vLLM-Omni reads
    the registry only while resolving the deploy config, and the built engine
    keeps working without it. Leaving it registered would grow the process-wide
    OMNI_PIPELINES dict on every call.
    """
    pipeline = StageConfigFactory.get_pipeline_config(
        model=model,
        trust_remote_code=trust_remote_code,
        deploy_config_path=deploy_config_path,
    )
    if pipeline is None:
        raise ValueError(
            f"vLLM-Omni resolved no pipeline for model {model!r}; cannot build a "
            f"single-stage engine for stage_id {stage_id}"
        )
    source_stage = pipeline.get_stage(stage_id)
    if source_stage is None:
        available = [stage.stage_id for stage in pipeline.stages]
        raise ValueError(
            f"stage_id {stage_id} is not defined by the pipeline for {model!r} "
            f"(pipeline declares stage ids {available})"
        )

    single_stage = replace(
        source_stage,
        stage_id=0,
        input_sources=(),
        final_output=True,
        custom_process_input_func=None,
        sync_process_input_func=None,
    )
    pipeline_key = f"dynamo_stage{stage_id}_{uuid.uuid4().hex}"
    register_pipeline(
        replace(
            pipeline,
            model_type=pipeline_key,
            stages=(single_stage,),
            default_deploy_config_name=None,
        ),
        model_type=pipeline_key,
    )
    try:
        yield pipeline_key
    finally:
        OMNI_PIPELINES.pop(pipeline_key, None)


def _create_engine(
    model: str,
    stage_config: Any,
    stage_type: str,
    stage_id: int,
    trust_remote_code: bool,
    deploy_config_path: str | None,
) -> StageEngine:
    """Create AsyncOmni for a single stage of a disaggregated pipeline."""
    stage_arg = _stage_config_to_dict(stage_config, stage_type)
    _normalize_single_stage_runtime_devices(stage_arg)

    stage_entry: dict[str, Any] = {
        "stage_id": 0,
        "num_replicas": 1,
        "engine_args": stage_arg["engine_args"],
    }
    runtime = stage_arg.get("runtime") or {}
    for runtime_key in ("devices", "env"):
        value = runtime.get(runtime_key)
        if value is not None:
            stage_entry[runtime_key] = value
    if "default_sampling_params" in stage_arg:
        stage_entry["default_sampling_params"] = stage_arg["default_sampling_params"]

    with _register_single_stage_pipeline(
        model, stage_id, trust_remote_code, deploy_config_path
    ) as pipeline_key:
        deploy_config = {
            "pipeline": pipeline_key,
            "async_chunk": False,
            "stages": [stage_entry],
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
            yaml.dump(deploy_config, tmp)
            tmp_path = tmp.name

        try:
            return AsyncOmni(
                model=model,
                deploy_config=tmp_path,
                trust_remote_code=trust_remote_code,
            )
        finally:
            os.unlink(tmp_path)


def _stage_config_to_dict(stage_config: Any, stage_type: str) -> dict:
    """Convert a parsed stage config to a single-stage YAML dict."""
    from omegaconf import OmegaConf  # type: ignore[import-not-found]

    def _to_plain(obj: Any) -> Any:
        if OmegaConf.is_config(obj):
            obj = OmegaConf.to_container(obj, resolve=True)
        if isinstance(obj, Enum):
            return obj.value
        if hasattr(obj, "__dict__"):
            obj = dict(vars(obj))
        if isinstance(obj, dict):
            return {key: _to_plain(value) for key, value in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_to_plain(value) for value in obj]
        return obj

    engine_args = _to_plain(stage_config.engine_args)
    execution_type = getattr(stage_config, "execution_type", None)
    if execution_type is not None:
        from vllm_omni.config.omni_config import _STAGE_ENGINE_FIELDS_BY_EXECUTION_TYPE

        deploy_fields = _STAGE_ENGINE_FIELDS_BY_EXECUTION_TYPE[execution_type]
        engine_args = {
            key: value for key, value in engine_args.items() if key in deploy_fields
        }

    result: dict = {
        "stage_id": 0,
        "stage_type": stage_type,
        "engine_args": engine_args,
        "final_output": True,
        "final_output_type": getattr(stage_config, "final_output_type", "text"),
    }

    for key in ("default_sampling_params", "is_comprehension"):
        val = getattr(stage_config, key, None)
        if val is not None:
            result[key] = _to_plain(val)

    engine_input_source = getattr(stage_config, "engine_input_source", None)
    if engine_input_source is not None:
        result["engine_input_source"] = _to_plain(engine_input_source)

    runtime = getattr(stage_config, "runtime", None)
    if runtime is not None:
        rt = _to_plain(runtime)
        rt.setdefault("devices", "0")
        result["runtime"] = rt

    return result


def _normalize_single_stage_runtime_devices(stage_arg: dict) -> None:
    """Map stage-local device visibility to vLLM-Omni logical device IDs."""
    runtime = stage_arg.get("runtime")
    if not isinstance(runtime, dict):
        return

    devices = runtime.get("devices")
    visible_devices = _get_visible_devices()
    if devices in (None, "cpu") or not visible_devices:
        return

    requested_devices = _parse_runtime_devices(devices)
    if requested_devices != visible_devices:
        return

    # Dynamo starts each stage worker with the process visibility already
    # narrowed to that stage's devices. vLLM-Omni then interprets runtime.devices
    # as logical indexes inside that visible set.
    runtime["devices"] = ",".join(str(i) for i in range(len(requested_devices)))


def _get_visible_devices() -> list[str]:
    for env_var in (
        "CUDA_VISIBLE_DEVICES",
        "ASCEND_RT_VISIBLE_DEVICES",
        "ZE_AFFINITY_MASK",
    ):
        if devices := os.environ.get(env_var):
            return _parse_runtime_devices(devices)
    return []


def _parse_runtime_devices(devices: Any) -> list[str]:
    if isinstance(devices, int):
        return [str(devices)]
    if isinstance(devices, str):
        return [device.strip() for device in devices.split(",") if device.strip()]
    if isinstance(devices, (list, tuple)):
        return [str(device).strip() for device in devices if str(device).strip()]
    return []


def _resolve_model_type(final_output_type: str) -> ModelType:
    return {
        "image": ModelType.Images,
        "video": ModelType.Videos,
    }.get(final_output_type, ModelType.Chat)
