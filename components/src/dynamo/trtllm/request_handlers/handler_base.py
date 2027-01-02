# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import contextvars
import dataclasses
import functools
import inspect
import logging
import os
import re
import threading
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Optional, Protocol, Union

import numpy as np
import torch
from tensorrt_llm.executor import request as trtllm_request
from tensorrt_llm.executor.request import DEFAULT_REQUEST_PRIORITY
from tensorrt_llm.executor.result import GenerationResult
from tensorrt_llm.executor.utils import RequestError
from tensorrt_llm.llmapi import DisaggregatedParams as LlmDisaggregatedParams
from tensorrt_llm.llmapi.llm import SamplingParams
from tensorrt_llm.llmapi.llm_args import WaitingQueuePolicy

try:
    from tensorrt_llm.llmapi.llm import PreprocessedInputs
except ImportError:  # older TRT-LLM
    PreprocessedInputs = None
from tensorrt_llm.sampling_params import GuidedDecodingParams
from tensorrt_llm.scheduling_params import SchedulingParams

try:
    from tensorrt_llm.executor.executor import GenerationExecutor
except ImportError:  # TensorRT-LLM executor internals vary by version.
    GenerationExecutor = None

try:
    from tensorrt_llm.executor.rpc.rpc_common import RPCError, RPCTimeout
except ImportError:  # Older TensorRT-LLM builds may omit these RPC types.
    RPCError = RPCTimeout = None

from dynamo._core import Client, Context
from dynamo.common.backend import logprobs as _shared_logprobs
from dynamo.common.backend.agent_context import session_id_from_request
from dynamo.common.backend.engine import is_generation_stage
from dynamo.common.constants import DisaggregationMode as CommonDisaggregationMode
from dynamo.common.multimodal.cache_uuid import reject_unsupported_multimodal_uuids
from dynamo.common.output_token_limit import cap_output_tokens
from dynamo.common.utils import nvtx_utils as _nvtx
from dynamo.common.utils.structural_tag import serialize_structural_tag
from dynamo.common.utils.token_ids import token_ids_to_list
from dynamo.health_check import HEALTH_CHECK_KEY
from dynamo.llm.exceptions import EngineShutdown, HttpError, InvalidArgument
from dynamo.logits_processing.examples import HelloWorldLogitsProcessor
from dynamo.nixl_connect import Connector
from dynamo.runtime import DistributedRuntime
from dynamo.runtime.logging import configure_dynamo_logging
from dynamo.trtllm.constants import DisaggregationMode
from dynamo.trtllm.conversation_affinity import (
    CONVERSATION_PARAMS_AVAILABLE,
    conversation_params_for,
    engine_conversation_affinity_enabled,
)
from dynamo.trtllm.engine import STATIC_PROFILE_SCHEDULE_ENV, TensorRTLLMEngine
from dynamo.trtllm.engine_monitor import exit_worker_on_fatal_error
from dynamo.trtllm.errors import (
    guided_decoding_error_to_invalid_argument,
    reports_engine_death,
)
from dynamo.trtllm.health_check import HEALTH_CHECK_CACHE_SALT
from dynamo.trtllm.logits_processing.adapter import create_trtllm_adapters
from dynamo.trtllm.metrics import AdditionalMetricsCollector
from dynamo.trtllm.multimodal_processor import MultimodalRequestProcessor
from dynamo.trtllm.publisher import Publisher
from dynamo.trtllm.request_handlers.base_generative_handler import BaseGenerativeHandler
from dynamo.trtllm.utils.disagg_utils import (
    TRTLLM_HAS_ORIG_ELAPSED_S,
    DisaggregatedParams,
    DisaggregatedParamsCodec,
    get_compatible_global_disagg_request_id,
)
from dynamo.trtllm.utils.request_utils import (
    apply_stop_conditions_to_sampling_params,
    normalize_top_k_for_trtllm,
    orig_elapsed_s,
    request_cache_salt,
    request_trtllm_priority,
)

if TYPE_CHECKING:
    # tensorrt_llm may use a different version that doesn't have MetricsCollector,
    # so guard this import inside TYPE_CHECKING to avoid runtime import errors.
    from tensorrt_llm.metrics import MetricsCollector

configure_dynamo_logging()

logger = logging.getLogger(__name__)
_decode_token_cap_warned = False

BYPASS_REMOTE_PREFILL_ANNOTATION = "x-bypass-remote-prefill"
_PROFILE_PARAMETERS = frozenset(
    {
        "output_dir",
        "num_steps",
        "start_step",
        "activities",
        "with_stack",
        "record_shapes",
        "profile_memory",
        "profile_prefix",
    }
)
_PROFILE_ACTIVITIES = frozenset({"CPU", "GPU", "CUDA", "MEM", "CUDA_PROFILER"})
_MAX_PROFILE_TRACE_BASENAME_BYTES = 240
_PROFILE_TRACE_BASENAME_TEMPLATE = (
    "{prefix}-trtllm-trace-0000000000-00000000-rank-2147483647.json"
)


class _ProfileUnavailable(RuntimeError):
    """The worker cannot safely run the requested profiling control."""


class _ProfileConflict(RuntimeError):
    """The requested profiling control conflicts with current worker state."""


def _is_ipc_proxy_executor(executor) -> bool:
    return getattr(executor, "request_queue", None) is not None


def _uses_proto_admin_channel(executor) -> bool:
    return getattr(executor, "_proto_admin_client", None) is not None


def _resolve_static_profile_schedule(engine) -> bool:
    engine_flag = getattr(engine, "static_profile_schedule_configured", None)
    if isinstance(engine_flag, bool):
        return engine_flag
    return bool(os.environ.get(STATIC_PROFILE_SCHEDULE_ENV))


def _check_profile_executor_support(
    llm, method_name: str, *, static_profile_schedule: bool
) -> None:
    if static_profile_schedule:
        raise _ProfileConflict(
            f"Runtime profiling controls are disabled when {STATIC_PROFILE_SCHEDULE_ENV} "
            "is set; static and runtime profiling schedules are mutually exclusive."
        )
    executor = getattr(llm, "_executor", None)
    if (
        executor is not None
        and GenerationExecutor is not None
        and isinstance(executor, GenerationExecutor)
        and getattr(type(executor), method_name, None)
        is getattr(GenerationExecutor, method_name, None)
    ):
        raise _ProfileUnavailable(
            f"Runtime profiling is not supported on {type(executor).__name__} "
            "in the installed TensorRT-LLM version"
        )
    if executor is not None and _is_ipc_proxy_executor(executor):
        if (
            getattr(executor, "_profile_control_executor", None) is None
            or getattr(executor, "_frontend_id", 0) != 0
        ):
            raise _ProfileUnavailable(
                "Runtime profiling is unavailable on this attached TensorRT-LLM IPC proxy."
            )
        if (
            not _uses_proto_admin_channel(executor)
            and getattr(executor, "_request_sender", None) is None
        ):
            raise _ProfileUnavailable(
                "Runtime profiling on the TensorRT-LLM IPC proxy requires a single-owner "
                "request sender. Launch the worker with TRTLLM_PROXY_BATCH_REQUESTS=1 "
                "or use an RPC orchestrator."
            )


def _backend_confirms_stop_completion() -> bool:
    # Older builds do not expose this marker for all-rank flush confirmation.
    return hasattr(trtllm_request, "PROFILE_STOP_TIMEOUT")


def _backend_supports_bounded_captures() -> bool:
    # Builds with PROFILE_STOP_TIMEOUT retire stale num_steps stop markers on
    # early stop and guard pending-start claims against deferred stop echoes.
    return _backend_confirms_stop_completion()


def _backend_confirms_start_ack(llm) -> bool:
    executor = getattr(llm, "_executor", None)
    if not _is_ipc_proxy_executor(executor) or _uses_proto_admin_channel(executor):
        return True
    # Older IPC proxy builds log a warning and return normally on start ack timeout.
    return hasattr(trtllm_request, "PROFILE_START_TIMEOUT")


def _profile_error(http_status: int, message: str) -> tuple[int, dict]:
    return http_status, {"status": "error", "message": message}


def _unsupported_profile_parameters(names) -> tuple[int, dict]:
    return _profile_error(
        400, f"Unsupported profiling parameter(s): {', '.join(sorted(map(str, names)))}"
    )


def _profile_backend_error(exc: Exception, *, stopping: bool) -> tuple[int, dict]:
    # The RPC proxy may wrap the worker's exception.
    error = exc
    if RPCError is not None and isinstance(exc, RPCError) and exc.cause is not None:
        error = exc.cause
    message = str(error)
    timeout_message = getattr(
        trtllm_request,
        "PROFILE_STOP_TIMEOUT" if stopping else "PROFILE_START_TIMEOUT",
        None,
    )
    if (
        isinstance(error, TimeoutError)
        or (RPCTimeout is not None and isinstance(error, RPCTimeout))
        or (
            isinstance(error, RuntimeError)
            and isinstance(timeout_message, str)
            and bool(timeout_message)
            and message.startswith(timeout_message)
        )
    ):
        return _profile_error(504, message)
    if isinstance(error, NotImplementedError):
        return _profile_error(503, message)
    if not stopping:
        if isinstance(error, RuntimeError) and message.startswith(
            ("Profiling is already in progress", "Profiling already in progress")
        ):
            return _profile_error(409, message)
        if isinstance(error, ValueError):
            return _profile_error(400, message)
    return _profile_error(500, message)


def _validate_profile_parameters(kwargs: dict) -> None:
    output_dir = kwargs.get("output_dir")
    if output_dir is not None and (
        not isinstance(output_dir, str) or not output_dir or "\0" in output_dir
    ):
        raise ValueError("output_dir must be a non-empty string without NUL")

    num_steps = kwargs.get("num_steps")
    if num_steps is not None and (
        not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 1
    ):
        raise ValueError("num_steps must be an integer greater than or equal to 1")

    start_step = kwargs.get("start_step", 0)
    if (
        not isinstance(start_step, int)
        or isinstance(start_step, bool)
        or start_step < 0
    ):
        raise ValueError("start_step must be a non-negative integer")

    activities = kwargs.get("activities")
    if activities is not None and (
        not isinstance(activities, list)
        or not activities
        or any(
            not isinstance(activity, str) or activity.upper() not in _PROFILE_ACTIVITIES
            for activity in activities
        )
    ):
        raise ValueError(
            "activities must be a non-empty list of CPU, GPU, CUDA, MEM, or "
            "CUDA_PROFILER strings"
        )

    for name in ("with_stack", "record_shapes", "profile_memory"):
        if name in kwargs and not isinstance(kwargs[name], bool):
            raise ValueError(f"{name} must be a boolean")

    prefix = kwargs.get("profile_prefix")
    if prefix is not None:
        backend_validator = getattr(trtllm_request, "validate_profile_prefix", None)
        if callable(backend_validator):
            backend_validator(prefix)
        elif (
            not isinstance(prefix, str)
            or not prefix
            or any(fragment in prefix for fragment in ("/", "\\", "..", "\0"))
        ):
            raise ValueError(
                "profile_prefix must be a non-empty string without '/', '\\', '..', or NUL"
            )
        elif (
            len(_PROFILE_TRACE_BASENAME_TEMPLATE.format(prefix=prefix).encode("utf-8"))
            > _MAX_PROFILE_TRACE_BASENAME_BYTES
        ):
            raise ValueError(
                f"profile_prefix must keep the trace basename within "
                f"{_MAX_PROFILE_TRACE_BASENAME_BYTES} UTF-8 bytes"
            )


@functools.lru_cache(maxsize=1)
def _trtllm_accepts_token_id_arrays() -> bool:
    # Only from NVIDIA/TensorRT-LLM#19658 does GenerationRequest keep an array prompt
    # as its int32 wire buffer; earlier releases rebuild a list and assert Python ints.
    try:
        from tensorrt_llm.executor.request import GenerationRequest

        probe = GenerationRequest(
            prompt_token_ids=np.zeros(1, dtype=np.int32),
            sampling_params=SamplingParams(max_tokens=1),
        )
    except Exception:
        return False
    return probe.__dict__.get("_prompt_token_ids_i32") is not None


class TRTLLMEnginePauseController:
    """Adapts TRT-LLM sleep/wake to the standard pause controller interface.

    Two memory domains: KV cache via TRT-LLM collective_rpc, weights via GMS.
    """

    def __init__(self, engine: TensorRTLLMEngine):
        self._engine = engine
        self._is_paused = False
        self._pending_resume_tags: set[str] = set()

    @property
    def is_paused(self) -> bool:
        return self._is_paused

    @property
    def needs_resume_recovery(self) -> bool:
        return bool(self._pending_resume_tags)

    async def pause(self, tags: list[str] | None = None) -> bool:
        if self._is_paused or self._pending_resume_tags:
            return False
        tags = tags or ["kv_cache", "weights"]
        if "kv_cache" in tags:
            self._pending_resume_tags.add("kv_cache")
            self._collective_rpc("sleep", ["kv_cache"])
        if "weights" in tags:
            self._pending_resume_tags.add("weights")
            self._release_gms_weights()
        self._is_paused = True
        return True

    async def resume(self, tags: list[str] | None = None) -> bool:
        if not self._is_paused and not self._pending_resume_tags:
            return False
        requested_tags = set(tags or ["kv_cache", "weights"])
        # During recovery, restore the domains that may actually be asleep
        # instead of trusting a narrower resume request.
        resume_tags = self._pending_resume_tags or requested_tags
        if "weights" in resume_tags:
            self._restore_gms_weights()
            self._pending_resume_tags.discard("weights")
        if "kv_cache" in resume_tags:
            self._collective_rpc("wakeup", ["kv_cache"])
            self._pending_resume_tags.discard("kv_cache")
        return True

    def mark_resumed(self) -> None:
        self._is_paused = False
        self._pending_resume_tags.clear()

    def _collective_rpc(self, method: str, rpc_tags: list[str]) -> None:
        """Call TRT-LLM collective_rpc for KV cache sleep/wake."""
        rpc = getattr(self._engine.llm, "_collective_rpc", None)
        if rpc is None:
            logger.warning(
                "TRT-LLM does not expose _collective_rpc; skipping %s", method
            )
            return

        rpc(method, args=(rpc_tags,), kwargs={}, non_block=False)

    @staticmethod
    def _release_gms_weights() -> None:
        """Release GMS-managed weight memory."""
        try:
            from gpu_memory_service.client.torch.allocator import (
                get_gms_client_memory_manager,
            )
        except ImportError:
            return
        manager = get_gms_client_memory_manager("weights")
        if manager is None:
            return
        manager.unmap_all_vas()
        manager.abort()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    @staticmethod
    def _restore_gms_weights() -> None:
        """Restore GMS-managed weight memory."""
        try:
            from gpu_memory_service.client.torch.allocator import (
                get_gms_client_memory_manager,
            )
            from gpu_memory_service.integrations.trtllm.model_loader import (
                get_gms_lock_mode,
            )
        except ImportError:
            return
        manager = get_gms_client_memory_manager("weights")
        if manager is None or not manager.is_unmapped:
            return
        manager.connect(get_gms_lock_mode())
        manager.remap_all_vas()


class _Abortable(Protocol):
    """Structural type for objects that support abort(). Satisfied by both
    GenerationResult and _DeferredAbort."""

    @property
    def finished(self) -> bool:
        ...

    def abort(self) -> None:
        ...


def _abort_unless_finished(generation_result: _Abortable, request_id: str) -> None:
    """The frontend stops streams it considers complete and the worker sees that
    as a kill, so an unconditional abort() sends an executor cancel for a
    request TRT-LLM already finished."""
    if generation_result.finished:
        logging.debug(f"Skip abort of finished Request ID: {request_id}")
        return
    generation_result.abort()
    logging.debug(f"Aborted Request ID: {request_id}")


class _DeferredAbort:
    """Wraps GenerationResult.abort() to defer until first token in disagg decode.

    When abort() is called before the first generation result, spawns a
    background asyncio.Task that reads from GenerationResult.aqueue (TRT-LLM's
    internal asyncio.Queue, decoupled from Dynamo RPC transport) until the
    first result arrives, then calls the real abort().
    """

    def __init__(self, generation_result: GenerationResult):
        self._generation_result = generation_result
        self._first_token_received = False

    def signal_first_token(self) -> None:
        """Called by generate_locally() when first generation result is yielded."""
        self._first_token_received = True

    @property
    def finished(self) -> bool:
        return self._generation_result.finished

    def abort(self) -> None:
        """Abort immediately if first token received, otherwise defer."""
        if self._first_token_received:
            self._generation_result.abort()
            logging.debug("Deferred abort: immediate path, engine abort fired")
        else:
            logging.debug(
                "Deferred abort: first token not received, spawning background task"
            )
            asyncio.create_task(self._wait_and_abort())

    async def _wait_and_abort(self) -> None:
        """Background task: read from GenerationResult until first token, then abort."""
        try:
            async for _ in self._generation_result:
                break  # First result = KV transfer complete
        except Exception:
            pass
        if self._generation_result.finished:
            logging.debug("Deferred abort: deferred path, request already finished")
            return
        self._generation_result.abort()
        logging.debug("Deferred abort: deferred path, engine abort fired")


@dataclass
class RequestHandlerConfig:
    """
    Configuration for the request handler
    """

    engine: TensorRTLLMEngine
    default_sampling_params: SamplingParams
    publisher: Optional[Publisher]
    disaggregation_mode: DisaggregationMode
    encode_client: Optional[Client] = None
    multimodal_processor: Optional[
        MultimodalRequestProcessor
    ] = None  # for multimodal support
    connector: Optional[Connector] = None
    runtime: Optional[
        DistributedRuntime
    ] = None  # DistributedRuntime reference for graceful shutdown
    metrics_collector: Optional["MetricsCollector"] = None
    kv_block_size: int = 32
    shutdown_event: Optional[asyncio.Event] = None
    generate_endpoint: Optional[Any] = None
    encoder_cache_capacity_gb: float = 0  # Encoder cache capacity in GB
    additional_metrics: Optional["AdditionalMetricsCollector"] = None
    max_seq_len: Optional[int] = None
    max_output_tokens: Optional[int] = None
    disagg_machine_id: int = 0  # 10-bit machine_id for snowflake disagg_request_id
    # Force conversation-affinity ADP routing regardless of engine config detection.
    conversation_affinity: bool = False
    # Select whether the engine or Dynamo owns initial DP-rank placement in affinity mode.
    conversation_affinity_dp_rank_source: str = "engine"
    first_token_source: Optional[Any] = None


class HandlerBase(BaseGenerativeHandler):
    """
    Base class for LLM request handlers (text generation, multimodal LLM).

    This class is dedicated to LLM-based generation using TensorRT-LLM engine.
    For diffusion-based handlers (video, image), see VideoGenerationHandler
    and ImageGenerationHandler which inherit directly from BaseGenerativeHandler.

    Inherits from BaseGenerativeHandler to ensure a consistent interface
    across all generative handlers (LLM, video, image).
    """

    max_output_tokens: Optional[int] = None

    def __init__(self, config: RequestHandlerConfig):
        self.engine = config.engine
        self.default_sampling_params = config.default_sampling_params
        self.max_output_tokens = config.max_output_tokens
        self.publisher = config.publisher
        self.metrics_collector = config.metrics_collector
        self.disaggregation_mode = config.disaggregation_mode
        # Engine-owned conversation-affinity ADP routing gate; resolved lazily on first
        # request (engine may not be initialized at handler construction). See
        # conversation_affinity.py. None = not yet resolved.
        self._conversation_affinity: Optional[bool] = None
        # Manual override (--conversation-affinity / DYN_ENGINE_CONV_AFFINITY) to force
        # engine-side assignment of conversation-affinity regardless of engine detection.
        self._engine_conversation_affinity_override: bool = config.conversation_affinity
        self._conversation_affinity_dp_rank_source: str = (
            config.conversation_affinity_dp_rank_source
        )
        # Whether the engine's waiting queue orders by request priority
        # (scheduler_config.waiting_queue_policy); resolved lazily like the gate above.
        self._engine_orders_by_priority: Optional[bool] = None
        self.encode_client = config.encode_client
        self.multimodal_processor = config.multimodal_processor
        self.first_generation = True
        self.connector = config.connector
        # Store runtime reference for graceful shutdown
        self.runtime = config.runtime
        self.kv_block_size: int = config.kv_block_size
        self.shutdown_event = config.shutdown_event
        self.generate_endpoint = config.generate_endpoint
        self.additional_metrics = config.additional_metrics
        self.max_seq_len = config.max_seq_len
        self.disagg_machine_id = config.disagg_machine_id
        self.first_token_source = config.first_token_source
        # Sleep/wake state
        self._pause_lock = asyncio.Lock()
        self._inflight_lock = asyncio.Lock()
        self._inflight_requests = 0
        self._no_inflight_requests = asyncio.Event()
        self._no_inflight_requests.set()
        self._pause_controller = TRTLLMEnginePauseController(config.engine)
        self._reject_new_requests = False
        self._engine_death_shutdown: Optional[asyncio.Task] = None
        # Runtime profiling control state
        self._init_profile_control_state()

    def check_error(self, result: dict) -> bool:
        """
        Check if there is an error in the result.
        """
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            return result["finish_reason"] == "error"
        else:
            return (
                result["finish_reason"] == "stop" or result["finish_reason"] == "error"
            )

    # ------------------------------------------------------------------
    # In-flight request tracking (used by sleep/wake)
    # ------------------------------------------------------------------

    async def _set_reject_new_requests(self, reject: bool) -> None:
        async with self._inflight_lock:
            self._reject_new_requests = reject

    async def _mark_request_started(self) -> bool:
        async with self._inflight_lock:
            if self._reject_new_requests:
                return False
            self._inflight_requests += 1
            self._no_inflight_requests.clear()
            return True

    async def _mark_request_finished(self) -> None:
        async with self._inflight_lock:
            if self._inflight_requests == 0:
                return
            self._inflight_requests -= 1
            if self._inflight_requests == 0:
                self._no_inflight_requests.set()

    async def _wait_for_inflight_requests(self, timeout_s: float) -> None:
        try:
            await asyncio.wait_for(self._no_inflight_requests.wait(), timeout_s)
        except asyncio.TimeoutError as exc:
            async with self._inflight_lock:
                inflight = self._inflight_requests
            raise RuntimeError(
                f"Timed out waiting for {inflight} in-flight request(s) to finish"
            ) from exc

    @staticmethod
    def _controller_needs_resume_recovery(
        controller: TRTLLMEnginePauseController,
    ) -> bool:
        needs_recovery = getattr(controller, "needs_resume_recovery", False)
        return needs_recovery if isinstance(needs_recovery, bool) else False

    # ------------------------------------------------------------------
    # Sleep / wake public API (delegates to TRTLLMEnginePauseController)
    # ------------------------------------------------------------------

    async def release_memory_occupation(self, body: dict) -> dict:
        """Release GPU memory: unregister endpoint, drain requests, pause engine."""
        body = body or {}
        tags = body.get("tags")

        async with self._pause_lock:
            if self._pause_controller.is_paused:
                return {"status": "ok", "message": "Memory already released"}
            if self._controller_needs_resume_recovery(self._pause_controller):
                # A prior release rolled back into a half-paused state; pause()
                # would no-op and falsely report success. Force a resume first.
                return {
                    "status": "error",
                    "message": "resume_memory_occupation required before retrying release",
                }

            try:
                await self._set_reject_new_requests(True)

                if self.generate_endpoint is not None:
                    await self.generate_endpoint.unregister_endpoint_instance()

                timeout_s = float(body.get("timeout_s", 30.0))
                await self._wait_for_inflight_requests(timeout_s)
                await self._pause_controller.pause(tags)

                return {"status": "ok", "message": "Memory released"}
            except Exception as exc:
                logger.error("release_memory_occupation failed: %s", exc)
                # Rollback: TRT-LLM has no pause_generation(), so we
                # manually unregistered the endpoint and set reject flag
                # above. Restore both on failure. If pause partially
                # succeeded, resume the completed domains first.
                if self._controller_needs_resume_recovery(self._pause_controller):
                    try:
                        await self._pause_controller.resume(tags)
                        self._pause_controller.mark_resumed()
                    except Exception as resume_exc:
                        logger.error(
                            "release_memory_occupation rollback resume failed: %s",
                            resume_exc,
                        )
                        return {
                            "status": "error",
                            "message": (f"{exc}; rollback resume failed: {resume_exc}"),
                        }
                if self.generate_endpoint is not None:
                    await self.generate_endpoint.register_endpoint_instance()
                await self._set_reject_new_requests(False)
                return {"status": "error", "message": str(exc)}

    async def resume_memory_occupation(self, body: dict) -> dict:
        """Restore GPU memory: resume engine, re-register endpoint."""
        body = body or {}
        tags = body.get("tags")

        async with self._pause_lock:
            needs_recovery = self._controller_needs_resume_recovery(
                self._pause_controller
            )
            if not self._pause_controller.is_paused and not needs_recovery:
                return {"status": "ok", "message": "Memory already resumed"}

            try:
                await self._pause_controller.resume(tags)

                if self.generate_endpoint is not None:
                    await self.generate_endpoint.register_endpoint_instance()

                await self._set_reject_new_requests(False)
                self._pause_controller.mark_resumed()
                return {"status": "ok", "message": "Memory resumed"}
            except Exception as exc:
                logger.error("resume_memory_occupation failed: %s", exc)
                return {"status": "error", "message": str(exc)}

    def _init_profile_control_state(self) -> None:
        self._profile_control_state_lock = threading.Lock()
        self._profile_control_in_flight = False
        self._profile_unbounded_active = False
        self._static_profile_schedule_configured = _resolve_static_profile_schedule(
            self.engine
        )

    def _has_static_profile_schedule(self) -> bool:
        engine_flag = getattr(self.engine, "static_profile_schedule_configured", None)
        if isinstance(engine_flag, bool):
            return engine_flag
        return self._static_profile_schedule_configured

    async def _run_profile_control(self, fn):
        """Run a synchronous profiling control call off the event loop.

        Rejects overlapping control calls on the same worker with 409 and keeps
        the in-flight guard active until the synchronous backend call finishes,
        even if the HTTP caller disconnects, the outer executor cancels a queued
        future before execution, or outer thread-pool submission fails after
        queuing the work item.
        """
        with self._profile_control_state_lock:
            if self._profile_control_in_flight:
                raise _ProfileConflict(
                    "Another profiling control operation is already in progress"
                )
            self._profile_control_in_flight = True

        call_state = {"status": "queued"}

        def _abort_if_queued() -> None:
            with self._profile_control_state_lock:
                if call_state["status"] == "queued":
                    call_state["status"] = "aborted"
                    self._profile_control_in_flight = False

        def _run_and_release():
            with self._profile_control_state_lock:
                if call_state["status"] != "queued":
                    return None
                call_state["status"] = "running"
            try:
                return fn()
            finally:
                with self._profile_control_state_lock:
                    call_state["status"] = "done"
                    self._profile_control_in_flight = False

        loop = asyncio.get_running_loop()
        ctx = contextvars.copy_context()
        try:
            fut = loop.run_in_executor(None, ctx.run, _run_and_release)
        except BaseException:
            _abort_if_queued()
            raise

        # Release the guard if the executor cancels/fails a still-queued future,
        # and avoid "Future exception was never retrieved" on caller disconnect.
        def _on_future_done(done_fut: asyncio.Future) -> None:
            if not done_fut.cancelled():
                done_fut.exception()
            _abort_if_queued()

        fut.add_done_callback(_on_future_done)
        return await asyncio.shield(fut)

    def _profile_method(self, name: str):
        engine = self.engine
        if engine is None:
            raise _ProfileUnavailable("Engine not initialized")
        try:
            llm = engine.llm
        except RuntimeError as exc:
            if str(exc) == "Engine not initialized":
                raise _ProfileUnavailable("Engine not initialized") from exc
            raise
        if llm is None:
            raise _ProfileUnavailable("Engine not initialized")
        method = getattr(llm, name, None)
        if not callable(method):
            raise _ProfileUnavailable(
                f"{name} is unavailable in the installed TensorRT-LLM version"
            )
        _check_profile_executor_support(
            llm,
            name,
            static_profile_schedule=self._has_static_profile_schedule(),
        )
        return llm, method

    async def start_profile(self, body: Any) -> dict:
        """Start runtime profiling with the supplied TensorRT-LLM options."""
        _, result = await self._start_profile(body)
        return result

    async def _start_profile(self, body: Any) -> tuple[int, dict]:
        kwargs = {} if body is None else body
        if not isinstance(kwargs, dict):
            return _profile_error(400, "Expected a JSON object")

        unknown = kwargs.keys() - _PROFILE_PARAMETERS
        if unknown:
            return _unsupported_profile_parameters(unknown)

        # Validation errors inside the executor can terminate the IPC worker.
        try:
            _validate_profile_parameters(kwargs)
        except ValueError as exc:
            return _profile_error(400, str(exc))

        try:
            llm, start_fn = self._profile_method("start_profile")

            try:
                parameters = inspect.signature(start_fn).parameters
            except (TypeError, ValueError):
                parameters = None
            accepted = {
                name
                for name, param in (parameters or {}).items()
                if param.kind
                in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
            }
            if "profile_memory" not in accepted and any(
                activity.upper() == "MEM"
                for activity in (kwargs.get("activities") or ())
            ):
                return _profile_error(
                    400,
                    "Unsupported profiling activity in the installed "
                    "TensorRT-LLM version: MEM",
                )

            if parameters is not None and not any(
                param.kind is inspect.Parameter.VAR_KEYWORD
                for param in parameters.values()
            ):
                unsupported = kwargs.keys() - accepted
                if unsupported:
                    return _profile_error(
                        400,
                        "Unsupported profiling parameter(s) in the installed "
                        f"TensorRT-LLM version: {', '.join(sorted(unsupported))}",
                    )

            bounded = kwargs.get("num_steps") is not None
            confirms_start_ack = _backend_confirms_start_ack(llm)
            supports_bounded = _backend_supports_bounded_captures()

            if bounded and not supports_bounded:
                return _profile_error(
                    400,
                    "Bounded num_steps profiling is not supported in the installed "
                    "TensorRT-LLM version; omit num_steps and call stop_profile "
                    "manually.",
                )

            def _do_start() -> None:
                if not supports_bounded and self._profile_unbounded_active:
                    raise _ProfileConflict(
                        "Profiling is already in progress; call stop_profile first "
                        "before starting a new window."
                    )
                start_fn(**kwargs)
                self._profile_unbounded_active = not supports_bounded

            # The synchronous profiler can block on executor acknowledgments.
            await self._run_profile_control(_do_start)
            message = (
                "Profiling started"
                if confirms_start_ack
                else "Profiling start requested"
            )
            return 200, {"status": "ok", "message": message}
        except _ProfileUnavailable as exc:
            return _profile_error(503, str(exc))
        except _ProfileConflict as exc:
            return _profile_error(409, str(exc))
        except Exception as exc:
            logger.error("Failed to start profiling: %s", exc)
            return _profile_backend_error(exc, stopping=False)

    async def stop_profile(self, body: Any) -> dict:
        """Request a profiling stop and report the backend's flush guarantee."""
        _, result = await self._stop_profile(body)
        return result

    async def _stop_profile(self, body: Any) -> tuple[int, dict]:
        if body is not None and not isinstance(body, dict):
            return _profile_error(400, "Expected a JSON object")
        if body:
            return _unsupported_profile_parameters(body)

        try:
            _, stop_fn = self._profile_method("stop_profile")

            def _do_stop() -> None:
                stop_fn()
                self._profile_unbounded_active = False

            await self._run_profile_control(_do_stop)
        except _ProfileUnavailable as exc:
            return _profile_error(503, str(exc))
        except _ProfileConflict as exc:
            return _profile_error(409, str(exc))
        except Exception as exc:
            logger.error("Failed to stop profiling: %s", exc)
            return _profile_backend_error(exc, stopping=True)

        message = (
            "Profiling stopped"
            if _backend_confirms_stop_completion()
            else "Profiling stop requested"
        )
        return 200, {"status": "ok", "message": message}

    @staticmethod
    def _extract_logprobs(
        output, num_output_tokens_so_far: int
    ) -> tuple[list[float] | None, list[list[dict]] | None]:
        return _shared_logprobs.extract_from_completion_output(
            output,
            num_output_tokens_so_far,
            fallback_to_first_on_missing=True,
            include_bytes=False,
        )

    async def _handle_cancellation(
        self,
        generation_result: _Abortable,
        context: Context,
    ):
        """
        Background task to trigger cancellation if request is cancelled or shutdown
        event is set.

        In disaggregated decode mode, generation_result may be a _DeferredAbort
        wrapper that defers abort() until the first token is received (KV
        transfer complete).

        Raise EngineShutdown if shutdown event is triggered.
        """
        cancellation_triggers: list[asyncio.Future[Any]] = []
        try:
            cancellation_triggers = [
                context.async_killed_or_stopped(),  # Request cancellation
            ]
            # Shutdown cancellation
            shutdown_task = None
            if self.shutdown_event is not None:
                shutdown_task = asyncio.create_task(self.shutdown_event.wait())
                cancellation_triggers.append(shutdown_task)

            # Wait for cancellation to be triggered
            done, pending = await asyncio.wait(
                cancellation_triggers,
                return_when=asyncio.FIRST_COMPLETED,
            )

            _abort_unless_finished(generation_result, context.id())

            # Clean up any remaining background task
            for task in pending:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

            # Raise EngineShutdown if cancellation is due to shutdown event triggered
            if shutdown_task in done:
                raise EngineShutdown("Engine was shut down during generation.")

        except asyncio.CancelledError:
            # Task was cancelled, which is expected when generation completes normally
            pass
        finally:
            to_drain = []
            for task in cancellation_triggers:
                if not task.done():
                    task.cancel()
                    to_drain.append(task)
            if to_drain:
                await asyncio.gather(*to_drain, return_exceptions=True)

    @asynccontextmanager
    async def _cancellation_monitor(
        self,
        generation_result: _Abortable,
        context: Context,
    ) -> AsyncGenerator[asyncio.Task, None]:
        """
        Monitor for cancellation triggers and cancel by calling
        generation_result.abort().

        In disaggregated decode mode, generation_result may be a _DeferredAbort
        wrapper that defers abort() until the first token.

        Raise EngineShutdown if shutdown event is triggered.

        Yields:
            asyncio.Task: The cancellation monitoring task
        """
        monitor_task = asyncio.create_task(
            self._handle_cancellation(generation_result, context)
        )

        try:
            yield monitor_task
        finally:
            if not monitor_task.done():
                # Cancellation not triggered - clean up the background monitoring task
                monitor_task.cancel()
                try:
                    await monitor_task
                except asyncio.CancelledError:
                    pass
            else:
                # Cancellation triggered - propagate any exceptions
                monitor_task.result()

    def _decode_disaggregated_params_from_prefill(
        self, prefill_result: dict
    ) -> tuple[Any, dict]:
        """
        Extract and decode disaggregated params from prefill_result.

        Args:
            prefill_result: Result from prefill worker containing encoded disaggregated params

        Returns:
            Tuple of (disaggregated_params, epd_metadata) where:
            - disaggregated_params: Decoded LlmDisaggregatedParams object
            - epd_metadata: Dictionary containing EPD-specific metadata (_epd_processed_prompt, etc.)
        """
        params_dict = prefill_result["disaggregated_params"]

        # Remove worker_id if present (added by prefill worker, not needed for decode)
        params_dict.pop("worker_id", None)

        # Deserialize first_gen_log_probs from transport format back to
        # TRT-LLM's internal {token_id: Logprob} dict format.
        DisaggregatedParamsCodec.deserialize_first_gen_log_probs(params_dict)

        # Extract EPD metadata that was packed by prefill worker
        epd_metadata = {}
        if "_epd_metadata" in params_dict:
            epd_metadata = params_dict.pop("_epd_metadata")
            logging.debug(
                f"DECODE: Extracted _epd_metadata with {len(epd_metadata)} fields"
            )

        # Decode the disaggregated params
        disaggregated_params = DisaggregatedParamsCodec.decode(
            DisaggregatedParams(**params_dict)
        )
        # Set to generation_only mode for decode phase
        disaggregated_params.request_type = "generation_only"

        # In generation-only mode, multimodal embeddings are already processed and in KV cache
        # Remove multimodal_embedding_handles to avoid TRT-LLM validation error
        # NOTE: `hasattr` is used because multimodal_embedding_handles may not be present
        # on DisaggregatedParams in all EPD flows (e.g., text-only requests or certain stages).
        if (
            hasattr(disaggregated_params, "multimodal_embedding_handles")
            and disaggregated_params.multimodal_embedding_handles
        ):
            disaggregated_params.multimodal_embedding_handles = None

        logging.debug("DECODE: Set request_type to generation_only")

        return disaggregated_params, epd_metadata

    def _encode_and_pack_disaggregated_params(
        self,
        output: GenerationResult,
        disaggregated_params: Any,
        request: dict,
        res: Any,
        processed_input: Any = None,
    ) -> Optional[dict]:
        """
        Encode and pack disaggregated params for PREFILL mode response.

        Handles:
        - Choosing between output and input disaggregated params
        - Preserving multimodal_embedding_handles in EPD flow
        - Encoding params for transmission
        - Packing prefill metadata for DECODE optimization

        Args:
            output: GenerationResult from the engine
            disaggregated_params: Input disaggregated params
            request: Original request dict
            res: RequestOutput object with prompt and prompt_token_ids attributes
            processed_input: The processed input dict from process_openai_request (contains correct prompt)

        Returns:
            Dictionary with encoded disaggregated params, or None if encoding failed
        """
        # In EPD flow, output.disaggregated_params might be None, use the input params
        params_to_encode = (
            output.disaggregated_params
            if output.disaggregated_params is not None
            else disaggregated_params
        )

        # In EPD flow, manually preserve multimodal_embedding_handles from input
        # because TRT-LLM engine may not propagate them through prefill
        if params_to_encode is not None and disaggregated_params is not None:
            input_handles = getattr(
                disaggregated_params,
                "multimodal_embedding_handles",
                None,
            )
            output_handles = getattr(
                params_to_encode, "multimodal_embedding_handles", None
            )

            if input_handles is not None and output_handles is None:
                params_to_encode.multimodal_embedding_handles = input_handles
                # Also preserve hashes if they exist
                input_hashes = getattr(disaggregated_params, "multimodal_hashes", None)
                if input_hashes is not None:
                    params_to_encode.multimodal_hashes = input_hashes

        encoded_params = DisaggregatedParamsCodec.encode(params_to_encode)

        if encoded_params is None:
            logging.error("PREFILL: encoded_params is None - decode worker will fail!")
            return None

        logging.debug("PREFILL: Successfully encoded disaggregated params")
        params_dict = asdict(encoded_params)

        # Serialize first_gen_log_probs for the Rust transport layer.
        DisaggregatedParamsCodec.serialize_first_gen_log_probs(params_dict)

        # Text-only decode requests already carry the original token_ids.
        # Prompt metadata is only needed to avoid reprocessing multimodal input.
        if not self._request_has_multimodal(request) and not any(
            key in request for key in ("_epd_processed_prompt", "_epd_prompt_token_ids")
        ):
            return params_dict

        # Pack prefill metadata for DECODE worker optimization
        # The frontend only forwards disaggregated_params from prefill response
        # Note: max_tokens is already handled by Rust frontend's PrefillRouter
        prefill_metadata = {}

        # Pack prompt info for DECODE to skip re-processing
        # Per TRT-LLM team: DECODE never needs to reload images - KV cache has the context
        # Use processed_input['prompt'] (from process_openai_request) which is the actual
        # multimodal prompt used by TRT-LLM, not res.prompt which might be raw
        if (
            processed_input
            and isinstance(processed_input, dict)
            and processed_input.get("prompt")
        ):
            prefill_metadata["_prefill_prompt"] = processed_input["prompt"]
        elif res.prompt:
            prefill_metadata["_prefill_prompt"] = res.prompt
        if res.prompt_token_ids:
            prefill_metadata["_prefill_prompt_token_ids"] = list(res.prompt_token_ids)

        # EPD-specific: use encoder's prompt if available
        if "_epd_processed_prompt" in request and res.prompt:
            prefill_metadata["_epd_processed_prompt"] = res.prompt
        if "_epd_prompt_token_ids" in request and res.prompt_token_ids:
            prefill_metadata["_epd_prompt_token_ids"] = list(res.prompt_token_ids)

        # Add metadata to the disaggregated_params dict
        if prefill_metadata:
            params_dict["_epd_metadata"] = prefill_metadata

        return params_dict

    def _setup_disaggregated_params_for_mode(
        self,
        request: dict,
        ep_disaggregated_params: Optional[Any],
    ) -> tuple[Any, Any, dict]:
        """
        Setup disaggregated_params based on disaggregation mode.

        For PREFILL mode:
        - Uses ep_disaggregated_params from encode worker if available
        - Otherwise creates new LlmDisaggregatedParams with request_type="context_only"

        For DECODE mode:
        - Decodes disaggregated_params from prefill_result
        - Extracts EPD metadata for prompt optimization

        For PREFILL_AND_DECODE (aggregated) mode:
        - Uses ep_disaggregated_params from encode worker if available
          (passes multimodal_embedding_handles to TRT-LLM and sets
          request_type="context_and_generation" for full prefill + decode)

        Args:
            request: Request dictionary (may contain prefill_result)
            ep_disaggregated_params: Optional params from encode worker (EPD flow)

        Returns:
            Tuple of (disaggregated_params, ep_disaggregated_params, epd_metadata)
        """
        disaggregated_params = None
        epd_metadata: dict[str, Any] = {}

        use_request_disagg_params = request.get(HEALTH_CHECK_KEY) or (
            self.disaggregation_mode == DisaggregationMode.DECODE
            and BYPASS_REMOTE_PREFILL_ANNOTATION in (request.get("annotations") or [])
        )

        if (
            use_request_disagg_params
            and ep_disaggregated_params is not None
            and BYPASS_REMOTE_PREFILL_ANNOTATION in (request.get("annotations") or [])
        ):
            disaggregated_params = DisaggregatedParamsCodec.decode(
                ep_disaggregated_params
            )
            disaggregated_params.request_type = "context_and_generation"
            return disaggregated_params, ep_disaggregated_params, {}

        # Canary probes and text-only conditional-disagg bypasses run a full
        # context+generation request on a disagg-mode worker, so they use
        # the pre-built params and skip the normal prefill-result handoff.
        if use_request_disagg_params and request.get("disaggregated_params"):
            return (
                LlmDisaggregatedParams(**request["disaggregated_params"]),
                ep_disaggregated_params,
                {},
            )

        # PREFILL mode: setup context_only params
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            if ep_disaggregated_params:
                ep_disaggregated_params.request_type = "context_only"
                disaggregated_params = ep_disaggregated_params
            else:
                disaggregated_params = LlmDisaggregatedParams(
                    request_type="context_only",
                    disagg_request_id=get_compatible_global_disagg_request_id(
                        self.disagg_machine_id
                    ),
                )

            # Ensure disagg_request_id is set even when using
            # ep_disaggregated_params, so the PYTHON transceiver can track
            # requests across prefill/decode workers.
            if disaggregated_params.disagg_request_id is None:
                disaggregated_params.disagg_request_id = (
                    get_compatible_global_disagg_request_id(self.disagg_machine_id)
                )

        # AGGREGATED (prefill_and_decode) mode with encoder disaggregation:
        # Pass the encode worker's DisaggregatedParams (containing
        # multimodal_embedding_handles) directly so TRT-LLM can import
        # the vision embeddings.  Use "context_and_generation" so the
        # engine runs a full prefill + decode cycle.
        elif (
            self.disaggregation_mode == DisaggregationMode.AGGREGATED
            and ep_disaggregated_params is not None
        ):
            disaggregated_params = DisaggregatedParamsCodec.decode(
                ep_disaggregated_params
            )
            disaggregated_params.request_type = "context_and_generation"

        # DECODE mode: decode params from prefill_result
        prefill_result = request.get("prefill_result")
        if prefill_result and "disaggregated_params" in prefill_result:
            (
                disaggregated_params,
                epd_metadata,
            ) = self._decode_disaggregated_params_from_prefill(prefill_result)
            # TRT-LLM's generation admission orders this request by its arrival at
            # the frontend rather than at this worker.
            elapsed_s = orig_elapsed_s(request)
            if elapsed_s is not None and TRTLLM_HAS_ORIG_ELAPSED_S:
                disaggregated_params.orig_elapsed_s = elapsed_s
            # For full EPD flow, make decoded params available to multimodal processor
            ep_disaggregated_params = disaggregated_params

        return disaggregated_params, ep_disaggregated_params, epd_metadata

    async def _prepare_input_for_generation(
        self,
        request: dict,
        embeddings: Optional[Union[torch.Tensor, dict]],
        ep_disaggregated_params: Optional[Any],
        epd_metadata: dict,
    ) -> Any:
        """
        Prepare input for TRT-LLM generation (handles multimodal/text flows).

        Three paths:
        1. DECODE with prefill metadata: Use cached prompt, skip image re-processing
        2. Multimodal: Process via multimodal_processor
        3. Text-only: Use token_ids from request

        Args:
            request: Request dictionary
            embeddings: Optional embeddings tensor/dict from encode worker
            ep_disaggregated_params: Optional params from encode worker (EPD flow)
            epd_metadata: Metadata from prefill worker (DECODE optimization)

        Returns:
            Processed input for TRT-LLM (dict with prompt/token_ids, or raw token_ids)
        """
        # DECODE mode: Use prefill metadata to skip re-processing multimodal content
        # Per TRT-LLM team: DECODE never needs to reload images - KV cache has the context
        has_prefill_metadata = epd_metadata and (
            epd_metadata.get("_prefill_prompt")
            or epd_metadata.get("_epd_processed_prompt")
        )

        if (
            self.disaggregation_mode == DisaggregationMode.DECODE
            and has_prefill_metadata
        ):
            # Use prompt/token_ids from PREFILL, skip image re-processing
            prefill_prompt = epd_metadata.get("_prefill_prompt") or epd_metadata.get(
                "_epd_processed_prompt"
            )
            prefill_token_ids = epd_metadata.get(
                "_prefill_prompt_token_ids"
            ) or epd_metadata.get("_epd_prompt_token_ids")

            # Build input without multimodal data (already in KV cache)
            # Use the SAME multimodal key that PREFILL used:
            # - EPD/Embeddings flow: PREFILL used multi_modal_embeddings
            # - Simple P→D (image URL): PREFILL used multi_modal_data
            is_epd_flow = epd_metadata.get("_epd_processed_prompt") is not None

            processed_input = {
                "prompt": prefill_prompt,
                "prompt_token_ids": prefill_token_ids,
            }
            if is_epd_flow:
                processed_input["multi_modal_embeddings"] = None
            else:
                processed_input["multi_modal_data"] = None
            return processed_input

        if self.multimodal_processor is None and self._request_has_multimodal(request):
            # InvalidArgument, not RuntimeError: no worker in the pool can
            # serve this request. RuntimeError maps to Backend(Unknown) and so
            # to a sanitized 500 that reads as a server fault; this maps to
            # Backend(InvalidArgument), which the frontend answers 4xx.
            #
            # That 4xx reaches a non-streaming client. A streaming client still
            # sees 200 then an SSE error frame unless the operator sets
            # DYN_HTTP_PRE_COMMIT_ERROR_PEEK_MS, which is unset by default.
            raise InvalidArgument(
                "Multimodal input received but worker started without --modality multimodal. "
                "Restart the worker with --modality multimodal or remove image_url content."
            )

        # PREFILL/ENCODE/AGGREGATED: Process multimodal content if available
        if self.multimodal_processor:
            mm_result = await self.multimodal_processor.process_openai_request(
                request, embeddings, ep_disaggregated_params
            )
            if mm_result:
                return mm_result

            # If multimodal processing returned None but request has multimodal data,
            # this is an error (not a text-only request). Raise instead of falling back.
            if request.get("multi_modal_data"):
                raise RuntimeError(
                    "Failed to process multimodal request. Check server logs for details. "
                    "Common issues: missing allowed_local_media_path configuration, "
                    "file not found, or file outside allowed directory."
                )

        # Fallback: text-only flow (no multimodal processor or no multimodal data)
        return request.get("token_ids")

    def _request_has_multimodal(self, request: dict) -> bool:
        if request.get("multi_modal_data"):
            return True

        extra_args = request.get("extra_args") or {}
        messages = extra_args.get("messages") or request.get("messages") or []
        for message in messages:
            content = message.get("content", [])
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        return True
        return False

    @staticmethod
    def _normalize_request_format(request: dict) -> None:
        """
        Convert OpenAI request format to TRT-LLM internal format.

        Moves fields from OpenAI locations to where TRT-LLM expects them:
        - max_tokens: top-level → stop_conditions.max_tokens
        - min_tokens: top-level → stop_conditions.min_tokens
        - ignore_eos: top-level → stop_conditions.ignore_eos
        - temperature: top-level → sampling_options.temperature

        Note: The Rust frontend's PrefillRouter handles the *value* of max_tokens
        (sets to 1 for prefill, restores original for decode). This method only
        moves fields to the correct location.

        Args:
            request: Request dictionary to normalize (modified in place)
        """
        # Ensure stop_conditions exists
        if "stop_conditions" not in request:
            request["stop_conditions"] = {}
        for field in ("max_tokens", "min_tokens", "ignore_eos"):
            if field in request:
                value = request.pop(field)
                request["stop_conditions"].setdefault(field, value)

        # Ensure sampling_options exists
        if "sampling_options" not in request:
            request["sampling_options"] = {}
        if "temperature" in request:
            temperature = request.pop("temperature")
            request["sampling_options"].setdefault("temperature", temperature)

    async def _initiate_shutdown(self, error: Exception):
        """Shut down and exit the worker after a fatal error.

        Engine teardown is bounded and runs off the event loop; see
        exit_worker_on_fatal_error().
        """
        logging.warning(f"Initiating graceful shutdown due to: {error}")
        await asyncio.to_thread(exit_worker_on_fatal_error, self.engine, self.runtime)

    def _end_request_on_engine_death(
        self, request_id: str, error: Exception
    ) -> EngineShutdown:
        """Start the worker exit and return the error that ends this request.

        EngineShutdown lets the frontend migrate the request. The exit runs in
        the background because it ends in os._exit(), which would stop the
        error from reaching the client.
        """
        logging.error(
            "Request %s: engine failed (%s): %s",
            request_id,
            type(error).__name__,
            error,
        )
        if self._engine_death_shutdown is None:
            self._engine_death_shutdown = asyncio.create_task(
                self._initiate_shutdown(error)
            )
        return EngineShutdown(f"Engine failed during generation: {error}")

    async def generate_locally(
        self,
        request: dict,
        context: Context,
        embeddings: Optional[Union[torch.Tensor, dict]] = None,
        ep_disaggregated_params: Optional[DisaggregatedParams] = None,
    ) -> AsyncGenerator[dict, None]:
        """Track in-flight count, reject during sleep, then delegate to implementation."""
        routing = request.get("routing") or {}
        if self.first_token_source is not None:
            self.first_token_source.bind(context, routing.get("dp_rank"))
        started = await self._mark_request_started()
        if not started:
            yield {
                "finish_reason": {
                    "error": "Worker is temporarily rejecting new requests"
                },
                "token_ids": [],
            }
            return
        # prefill / decode / aggregated all run through here, so one pair of
        # request-scoped NVTX ranges covers every role. Built inside the try so a
        # failure cannot skip _mark_request_finished(); arguments only when enabled.
        nvtx_stages: Any = _nvtx.NO_STAGES
        try:
            if _nvtx.REQUEST_ENABLED:
                nvtx_stages = _nvtx.handler_stages(
                    self.disaggregation_mode.name.lower(), context.id()
                )
            async for chunk in self._generate_locally_impl(
                request,
                context,
                embeddings,
                ep_disaggregated_params,
                nvtx_stages=nvtx_stages,
            ):
                yield chunk
        finally:
            nvtx_stages.close()
            await self._mark_request_finished()

    async def _generate_locally_impl(
        self,
        request: dict,
        context: Context,
        embeddings: Optional[Union[torch.Tensor, dict]] = None,
        ep_disaggregated_params: Optional[DisaggregatedParams] = None,
        nvtx_stages: Any = _nvtx.NO_STAGES,
    ) -> AsyncGenerator[dict, None]:
        """
        Generate responses based on the disaggregation mode in the request.

        Args:
            request: The request dictionary containing generation parameters
            context: Context object for cancellation handling
            embeddings: Optional tensor or dict containing embeddings for multimodal processing
            ep_disaggregated_params: Optional DisaggregatedParams from encode worker (full EPD flow)
        """
        global _decode_token_cap_warned

        reject_unsupported_multimodal_uuids(request.get("multi_modal_uuids"))

        # With DYN_TOKEN_IDS_AS_BYTES the ingress hands token ids over as a packed
        # little-endian int32 buffer instead of a Python list. Keep it as an int32
        # array when TRT-LLM can take one, otherwise decode it to the list it expects.
        request_token_ids = request.get("token_ids")
        if isinstance(request_token_ids, (bytes, bytearray, memoryview)):
            if _trtllm_accepts_token_id_arrays():
                request_token_ids = np.frombuffer(request_token_ids, dtype="<i4")
            else:
                request_token_ids = token_ids_to_list(request_token_ids)
            request["token_ids"] = request_token_ids
        logging.debug(
            "Request summary: token_ids=%s keys=%s has_embeddings=%s has_ep_disaggregated_params=%s",
            len(request_token_ids) if isinstance(request_token_ids, list) else None,
            len(request),
            embeddings is not None,
            ep_disaggregated_params is not None,
        )

        # Additional metrics: request type detection
        metrics_collector = self.additional_metrics

        if metrics_collector:
            try:
                # Detect request types for metrics
                sampling_options = request.get("sampling_options", {})
                guided = sampling_options.get("guided_decoding")
                if guided and isinstance(guided, dict):
                    has_structured_guidance = any(
                        guided.get(k) is not None
                        for k in (
                            "json",
                            "regex",
                            "grammar",
                            "json_object",
                            "structural_tag",
                        )
                    ) or bool(guided.get("choice"))
                    if has_structured_guidance:
                        metrics_collector.record_request_type_structured_output()
                if (
                    request.get("multi_modal_data")
                    or embeddings is not None
                    or request.get("_epd_processed_prompt") is not None
                ):
                    metrics_collector.record_request_type_image()
            except Exception as e:
                logging.warning("Additional metrics (request type): %s", e)

        # Normalize OpenAI format to TRT-LLM internal format
        self._normalize_request_format(request)
        bypass_remote_prefill = (
            self.disaggregation_mode == DisaggregationMode.DECODE
            and BYPASS_REMOTE_PREFILL_ANNOTATION in (request.get("annotations") or [])
        )
        if bypass_remote_prefill:
            request_id = request.get("id") or request.get("request_id", "unknown-id")
            logging.debug(
                "DECODE: conditional-disagg bypass annotation present; "
                "running request %s as AGG (prefill+decode on this worker).",
                request_id,
            )
            request["disaggregated_params"] = {"request_type": "context_and_generation"}

        # Setup disaggregated params based on PREFILL/DECODE mode
        (
            disaggregated_params,
            ep_disaggregated_params,
            epd_metadata,
        ) = self._setup_disaggregated_params_for_mode(request, ep_disaggregated_params)

        # Prepare input for generation (handles multimodal/text flows)
        processed_input = await self._prepare_input_for_generation(
            request, embeddings, ep_disaggregated_params, epd_metadata
        )

        # Check if there is an error in the publisher error queue
        publishers_error = (
            self.publisher.check_error_queue() if self.publisher else None
        )
        if publishers_error:
            raise publishers_error

        # For PREFILL mode, set max_tokens=1 (we only need to process context)
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            request["stop_conditions"]["max_tokens"] = 1
            # disaggregated_params is already set above (lines 460-468)
            # Don't overwrite it here as it may contain multimodal_embedding_handles from encoder

        if (
            self.disaggregation_mode == DisaggregationMode.DECODE
            and disaggregated_params is None
            and not bypass_remote_prefill
        ):
            logging.error("DECODE: disaggregated_params is None but required!")
            logging.error(f"DECODE: Request keys: {list(request.keys())}")
            raise ValueError("Disaggregated params are required for decode mode")

        # TensorRT-LLM streams cumulative token_ids per output. For n>1 those
        # outputs are interleaved by choice index, so maintain one cursor per
        # choice and emit only the new slice for each Dynamo chunk.
        output_tokens_per_choice: dict[int, int] = {}
        prompt_logprobs_payload = None
        first_output_seen = False

        sampling_params = self._override_sampling_params(
            self.default_sampling_params, request
        )

        # Additional sampling params in output options
        output_options = request.get("output_options", {})
        if output_options:
            logprobs_value = output_options.get("logprobs")

            # Handle logprobs
            if logprobs_value is not None:
                if hasattr(sampling_params, "logprobs"):
                    setattr(
                        sampling_params, "logprobs", max(1, int(logprobs_value))
                    )  # If top_logprobs = 0, still want to see chosen token logprob

            # Handle prompt_logprobs
            prompt_logprobs_value = output_options.get("prompt_logprobs")
            if prompt_logprobs_value is not None:
                if hasattr(sampling_params, "prompt_logprobs"):
                    setattr(
                        sampling_params, "prompt_logprobs", int(prompt_logprobs_value)
                    )

        expanded_prompt_len = (
            processed_input.pop("expanded_prompt_len", None)
            if isinstance(processed_input, dict)
            else None
        )

        max_tokens = request["stop_conditions"]["max_tokens"]
        if max_tokens is not None:
            sampling_params.max_tokens = max_tokens
        else:
            has_images = self._request_has_images(processed_input)
            prompt_token_ids = (
                processed_input.get("prompt_token_ids")
                if isinstance(processed_input, dict)
                else None
            )
            default_max_tokens = self._default_max_tokens(
                self.max_seq_len,
                prompt_token_ids
                if prompt_token_ids is not None
                else request.get("token_ids", []),
                has_images,
                expanded_prompt_len,
            )
            if default_max_tokens is not None:
                sampling_params.max_tokens = default_max_tokens

        # PREFILL forces max_tokens=1 above but must still apply the rest of
        # the stop conditions (native TRT-LLM context_only overrides only
        # max_tokens). Without this, TRT-LLM could stop on EOS at that single
        # forced token and skip the KV handoff to decode entirely.
        if (
            is_generation_stage(CommonDisaggregationMode[self.disaggregation_mode.name])
            or self.disaggregation_mode == DisaggregationMode.PREFILL
        ):
            apply_stop_conditions_to_sampling_params(
                sampling_params,
                request["stop_conditions"],
                no_stop_trim=(output_options or {}).get("no_stop_trim", False),
            )

        sampling_params.max_tokens = cap_output_tokens(
            sampling_params.max_tokens,
            self.max_output_tokens,
            sampling_params.min_tokens
            if self.disaggregation_mode != DisaggregationMode.PREFILL
            else None,
        )

        # TensorRT-LLM 1.4.0rc2 imports the prefill token without checking max_tokens.
        # Cap decode output and drain the rest so KV frees normally; drop once fixed.
        is_generation_only = (
            disaggregated_params is not None
            and disaggregated_params.request_type == "generation_only"
        )
        output_token_cap = sampling_params.max_tokens if is_generation_only else None

        # TODO: Instead of True, we should use streaming from the request.
        # However, currently dynamo run does not send streaming in the request.
        streaming = (
            False if self.disaggregation_mode == DisaggregationMode.PREFILL else True
        )

        request_id = request.get("id") or request.get("request_id", "unknown-id")

        # Optional test-only logits processing (enable with DYN_ENABLE_TEST_LOGITS_PROCESSOR=1)
        if os.getenv("DYN_ENABLE_TEST_LOGITS_PROCESSOR") == "1":
            processors = [HelloWorldLogitsProcessor(self.engine.llm.tokenizer)]
            adapters = create_trtllm_adapters(processors)
            sampling_params.logits_processor = adapters

        prefill_result = request.get("prefill_result")
        prefill_prompt_tokens_details = (
            prefill_result.get("prompt_tokens_details") if prefill_result else None
        )
        num_input_tokens = len(request.get("token_ids", []))
        prompt_tokens_details = (
            dict(prefill_prompt_tokens_details)
            if prefill_prompt_tokens_details
            else None
        )
        early_usage_attached = False

        # Build trace headers for distributed tracing
        trace_headers = context.trace_headers()

        # Resolve the engine conversation-affinity gate once (lazily; the engine is
        # initialized by first request).
        if self._conversation_affinity is None:
            if (
                self._engine_conversation_affinity_override
                and not CONVERSATION_PARAMS_AVAILABLE
            ):
                raise RuntimeError(
                    "--conversation-affinity / DYN_ENGINE_CONV_AFFINITY is set but "
                    "the installed TensorRT-LLM build has no ConversationParams API (requires a "
                    "release newer than 1.3.0rc20)."
                )
            self._conversation_affinity = (
                self._engine_conversation_affinity_override
                or engine_conversation_affinity_enabled(self.engine.llm)
            )
            if self._conversation_affinity and not CONVERSATION_PARAMS_AVAILABLE:
                raise RuntimeError(
                    "attention_dp_config.kv_cache_routing_conversation_affinity is enabled but "
                    "the installed TensorRT-LLM build has no ConversationParams API (requires a "
                    "release newer than 1.3.0rc20)."
                )
        conv_affinity = self._conversation_affinity
        if self._engine_orders_by_priority is None:
            # Engine args without a scheduler config run the default FCFS queue.
            scheduler_config = getattr(self.engine.llm.args, "scheduler_config", None)
            self._engine_orders_by_priority = (
                getattr(scheduler_config, "waiting_queue_policy", None)
                == WaitingQueuePolicy.PRIORITY
            )

        # Extract dp_rank from request's routing hints for attention DP routing
        routing = request.get("routing", {})
        dp_rank = routing.get("dp_rank") if routing else None
        conversation_params = None
        scheduling_params = None
        if conv_affinity:
            conversation_params = conversation_params_for(
                session_id_from_request(request)
            )
            if (
                self._conversation_affinity_dp_rank_source == "dynamo"
                and conversation_params is not None
                and dp_rank is not None
            ):
                # TensorRT-LLM#16815 records this explicit first-turn placement as the
                # conversation binding. On later turns, the recorded binding takes
                # precedence if Dynamo supplies a different rank.
                scheduling_params = SchedulingParams(
                    attention_dp_rank=dp_rank,
                    attention_dp_relax=False,
                )
                logging.debug(
                    "Using dynamo router dp_rank=%s for initial conversation-affinity "
                    "placement",
                    dp_rank,
                )
        elif dp_rank is not None:
            scheduling_params = SchedulingParams(
                attention_dp_rank=dp_rank,
                attention_dp_relax=False,  # Strict routing - use the rank dynamo router selected
            )
            logging.debug(
                f"Using dynamo router dp_rank={dp_rank} for TRTLLM attention DP scheduling"
            )

        priority = request_trtllm_priority(
            request, DEFAULT_REQUEST_PRIORITY, self._engine_orders_by_priority
        )
        cache_salt = request_cache_salt(request)
        if cache_salt is None and request.get(HEALTH_CHECK_KEY):
            # Keep the canary out of the unsalted namespace that TRT-LLM's
            # attention-DP dummy requests match against.
            cache_salt = HEALTH_CHECK_CACHE_SALT

        try:
            # NEW: Updated engine call to include multimodal data
            # Only pass conversation_params in affinity mode — older TRT-LLM builds'
            # generate_async does not accept the keyword.
            conv_kwargs = (
                {"conversation_params": conversation_params} if conv_affinity else {}
            )
            if (
                isinstance(processed_input, np.ndarray)
                and PreprocessedInputs is not None
            ):
                processed_input = PreprocessedInputs(prompt_token_ids=processed_input)
            generate_kwargs = {
                "inputs": processed_input,  # Use the correctly extracted inputs
                "sampling_params": sampling_params,
                "disaggregated_params": disaggregated_params,
                "streaming": streaming,
                "trace_headers": trace_headers,
                "scheduling_params": scheduling_params,
                **conv_kwargs,
                "priority": priority,
                "cache_salt": cache_salt,
            }
            generate_async = self.engine.llm.generate_async
            nvtx_stages.end_prepare()
            try:
                generation_result = generate_async(**generate_kwargs)
            except RequestError as e:
                if (
                    self._engine_death_shutdown is not None
                    or reports_engine_death(e)
                    or self.engine.get_health_check_fatal_error() is not None
                ):
                    raise self._end_request_on_engine_death(context.id(), e) from e
                # The engine owns request validation, including its token budget.
                # Surface pre-submission rejections as 400 without copying its rules.
                raise InvalidArgument(str(e)) from e
            except (ValueError, TypeError, NotImplementedError) as e:
                if (
                    self._engine_death_shutdown is not None
                    or reports_engine_death(e)
                    or self.engine.get_health_check_fatal_error() is not None
                ):
                    raise self._end_request_on_engine_death(context.id(), e) from e
                # TRT-LLM performs request validation and preprocessing synchronously in
                # `generate_async()`, before executor submission. A TypeError can also mean
                # Dynamo called an incompatible TRT-LLM API, so only treat it as request-local
                # when the call itself matches a meaningful runtime signature. The same
                # exception types during result iteration can indicate an executor bug and should
                # continue through the fatal path below.
                if isinstance(e, TypeError) and not _call_signature_accepts_kwargs(
                    generate_async, generate_kwargs
                ):
                    raise
                error_msg = str(e)
                logging.warning(
                    "Request %s rejected during request validation (%s): %s",
                    request_id,
                    type(e).__name__,
                    error_msg,
                )
                # Surface as HTTP 400 while keeping arbitrary Python exception
                # text private to server logs (unlike InvalidArgument, HttpError
                # diagnostics are not echoed to clients unless allowlisted).
                raise HttpError(400, error_msg) from e

            # Log the Dynamo-to-engine request-ID mapping exactly once per
            # request, immediately after submission. This is the only place the
            # Dynamo request UUID, the TRT-LLM executor client ID, and (in
            # disaggregated mode) the cross-phase disagg_request_id coexist, and
            # none of them is persisted together anywhere else. The line makes
            # every engine-side per-request record (e.g. a perf-metrics JSONL
            # keyed by the executor client ID, or requestStats keyed by the
            # disagg ID) joinable to Dynamo traces, spans, and logs offline.
            # Notes for consumers: the client ID is a per-worker-process
            # counter, so join it only within this worker's own log; logging
            # before the response iteration starts means cancelled requests
            # still leave their mapping behind.
            # context.id() is the canonical request UUID (the payload's id field
            # is not guaranteed on every path), and this handler already treats
            # it as authoritative elsewhere.
            logging.info(
                "Engine ID map: request_id=%s trtllm_client_id=%s disagg_request_id=%s",
                context.id(),
                getattr(generation_result, "request_id", None),
                disaggregated_params.disagg_request_id
                if disaggregated_params
                else None,
            )

            # Opened after submission because the executor client id is only
            # known now; it is the engine-side id for this request.
            _client_id = getattr(generation_result, "request_id", None)
            nvtx_stages.start_first_output(
                str(_client_id) if _client_id is not None else None
            )

            # In disagg decode mode with remote prefill, wrap abort() to defer
            # until the first token is received (KV transfer complete).
            abort_guard = (
                _DeferredAbort(generation_result)
                if self.disaggregation_mode == DisaggregationMode.DECODE
                and disaggregated_params is not None
                and not bypass_remote_prefill
                else None
            )

            # Monitor for cancellation triggers and cancel by calling abort()
            async with self._cancellation_monitor(
                abort_guard or generation_result, context
            ):
                async for res in generation_result:
                    if nvtx_stages.first_output_pending:
                        nvtx_stages.first_output()
                    # Signal first token to deferred abort guard
                    if abort_guard is not None:
                        abort_guard.signal_first_token()

                    # TRTLLM engine needs to start generating tokens first before stats
                    # can be retrieved.
                    if self.first_generation and self.publisher:
                        self.publisher.start()
                        self.first_generation = False

                    # If we are not done generating, but there are no outputs, return an error
                    if not res.outputs and not res.finished:
                        yield {"finish_reason": "error", "token_ids": []}
                        break

                    for output in res.outputs:
                        output_idx = getattr(output, "index", 0) or 0
                        tokens_so_far = output_tokens_per_choice.get(output_idx, 0)
                        token_ids = output.token_ids
                        finish_reason = output.finish_reason
                        stop_reason = output.stop_reason
                        logprobs_output = output
                        if (
                            output_token_cap is not None
                            and len(token_ids) > output_token_cap
                        ):
                            if not _decode_token_cap_warned:
                                _decode_token_cap_warned = True
                                logger.warning(
                                    "Clamping TensorRT-LLM decode output for request %s: "
                                    "%s tokens exceed max_tokens=%s; "
                                    "check whether the engine still needs this workaround",
                                    context.id(),
                                    len(token_ids),
                                    output_token_cap,
                                )
                            token_ids = token_ids[:output_token_cap]
                            logprobs_output = SimpleNamespace(
                                token_ids=token_ids, logprobs=output.logprobs
                            )
                            # Keep the terminal chunk aligned with engine completion.
                            if finish_reason:
                                finish_reason = "length"
                                stop_reason = None
                        next_total_toks = len(token_ids)

                        # The engine returns all tokens generated so far for
                        # this choice. Calculate only the new tokens generated
                        # in this iteration to create the delta.
                        out = {
                            "token_ids": token_ids[tokens_so_far:],
                            "index": output_idx,
                        }
                        if (
                            self.first_token_source is not None
                            and out["token_ids"]
                            and not first_output_seen
                        ):
                            first_output_seen = True
                            context.notify_first_token()

                        # Extract logprobs from the output. Logprobs are
                        # aligned with the cumulative token list, so use the
                        # same per-choice cursor as token_ids.
                        log_probs, top_logprobs = self._extract_logprobs(
                            logprobs_output, tokens_so_far
                        )
                        if log_probs:
                            out["log_probs"] = log_probs
                        if top_logprobs:
                            out["top_logprobs"] = top_logprobs

                        if prompt_logprobs_payload is None:
                            prompt_logprobs_payload = _shared_logprobs.extract_prompt_logprobs_from_completion_output(
                                output
                            )

                        if finish_reason:
                            out["finish_reason"] = finish_reason
                        if stop_reason:
                            out["stop_reason"] = stop_reason
                        if self.disaggregation_mode == DisaggregationMode.PREFILL:
                            # Return the disaggregated params only when
                            # operating in prefill mode.
                            params_dict = self._encode_and_pack_disaggregated_params(
                                output,
                                disaggregated_params,
                                request,
                                res,
                                processed_input,
                            )
                            if params_dict is not None:
                                out["disaggregated_params"] = params_dict

                        if isinstance(processed_input, dict):
                            # Multimodal placeholders expand in the engine.
                            num_input_tokens = max(
                                num_input_tokens, len(res.prompt_token_ids or [])
                            )

                        # Publish prompt details once they are safe to show.
                        # The Rust frontend may stop_generating() before the
                        # finishing chunk, which used to drop the only
                        # completion_usage (#15386). Generation-only waits for
                        # KV reuse metrics so transferred prompt KV is not
                        # reported as local cache reuse.
                        if prompt_tokens_details is None:
                            is_generation_only = (
                                getattr(disaggregated_params, "request_type", None)
                                == "generation_only"
                            )
                            prompt_tokens_details = _early_prompt_tokens_details(
                                res, num_input_tokens, is_generation_only
                            )

                        is_finished_chunk = bool(
                            out.get("finish_reason") or res.finished
                        )

                        if is_finished_chunk:
                            if not out.get("finish_reason"):
                                out["finish_reason"] = "unknown"
                                logging.warning(
                                    "Request finished with no finish reason set - "
                                    "this indicates a possible bug"
                                )

                            if prompt_logprobs_payload is not None:
                                out.setdefault("engine_data", {})[
                                    "prompt_logprobs"
                                ] = prompt_logprobs_payload

                            total_completion_tokens = sum(
                                len(o.token_ids)
                                if output_token_cap is None
                                else min(len(o.token_ids), output_token_cap)
                                for o in res.outputs
                            )

                            if prefill_prompt_tokens_details:
                                # A decode with a prefill result: its prefill
                                # attempt already reported cache reuse.
                                prompt_tokens_details = prefill_prompt_tokens_details
                            else:
                                prompt_tokens_details = _prompt_tokens_details(
                                    res, num_input_tokens, is_generation_only
                                )
                                engine_reported = prompt_tokens_details.pop(
                                    "_engine_reported", None
                                )
                                if engine_reported is not None:
                                    out.setdefault("engine_data", {})[
                                        "cached_tokens_engine_reported"
                                    ] = engine_reported
                                # A generation-only request counts its transferred
                                # prompt KV as cached, and a multimodal count
                                # includes expanded image tokens the unexpanded
                                # prompt length omits, so only text context
                                # attempts report.
                                if not is_generation_only and not isinstance(
                                    processed_input, dict
                                ):
                                    kv_cache_hit = _kv_cache_hit_engine_data(
                                        res, num_input_tokens
                                    )
                                    if kv_cache_hit:
                                        out.setdefault("engine_data", {})[
                                            "kv_cache_hit"
                                        ] = kv_cache_hit

                            out["completion_usage"] = {
                                "prompt_tokens": int(num_input_tokens),
                                "completion_tokens": int(total_completion_tokens),
                                "total_tokens": int(
                                    num_input_tokens + total_completion_tokens
                                ),
                                "prompt_tokens_details": prompt_tokens_details,
                            }
                        elif (
                            not early_usage_attached
                            and prompt_tokens_details is not None
                        ):
                            # Sparse early usage matches the other backends.
                            # Count tokens already yielded plus this delta so
                            # later choices in this response are not included
                            # before they are yielded.
                            total_completion_tokens = _streamed_completion_tokens(
                                output_tokens_per_choice, len(out["token_ids"])
                            )
                            out["completion_usage"] = {
                                "prompt_tokens": int(num_input_tokens),
                                "completion_tokens": int(total_completion_tokens),
                                "total_tokens": int(
                                    num_input_tokens + total_completion_tokens
                                ),
                                "prompt_tokens_details": prompt_tokens_details,
                            }
                            early_usage_attached = True

                        # Yield the chunk to the client and update the token
                        # count for this output choice.
                        #
                        # Stays a yield under push egress: this hop is
                        # pure-Python generator delegation on one thread. Only
                        # the outermost hop into Rust pushes.
                        yield out
                        output_tokens_per_choice[output_idx] = next_total_toks

                    # Record additional metrics on request finish once per iteration.
                    if res.finished and metrics_collector:
                        output = next(
                            (
                                output
                                for output in res.outputs
                                if getattr(output, "finish_reason", None)
                            ),
                            None,
                        )
                        if output is not None:
                            try:
                                if output.request_perf_metrics is not None:
                                    tm = output.request_perf_metrics.timing_metrics
                                    if tm is not None:
                                        # record_kv_transfer_perf() only returns True on
                                        # the decode worker (the receiver), which observes
                                        # non-zero kv_cache_transfer_{start,end} in timing
                                        # metrics. Count the success counter on the same
                                        # signal so it stays in lock-step with the sibling
                                        # histograms' _count for the same transfer event.
                                        if metrics_collector.record_kv_transfer_perf(
                                            tm
                                        ):
                                            metrics_collector.record_kv_transfer_success()
                            except Exception as e:
                                logging.warning(
                                    "Additional metrics (request finish): %s", e
                                )

                    if (
                        res.finished
                        and self.metrics_collector
                        and hasattr(res, "metrics_dict")
                    ):
                        try:
                            if hasattr(
                                self.metrics_collector,
                                "log_request_metrics_dict",
                            ):
                                self.metrics_collector.log_request_metrics_dict(
                                    res.metrics_dict
                                )
                            else:
                                self.metrics_collector.log_metrics_dict(
                                    res.metrics_dict
                                )
                        except Exception as e:
                            logging.warning(f"Failed to log TensorRT-LLM metrics: {e}")

        # 1. Client cancellation - don't shutdown
        except asyncio.CancelledError:
            logging.debug(f"Request {request_id}: Client cancelled")
            # _cancellation_monitor already called abort_request
            try:
                if metrics_collector:
                    metrics_collector.record_request_abort()
            except Exception as e:
                logging.debug("Additional metrics (request abort): %s", e)
            return  # Just stop, no error response

        # 2. Per-request errors - send to client, don't shutdown, unless the
        #    engine itself died: then end the request so it can migrate
        except RequestError as e:
            if (
                self._engine_death_shutdown is not None
                or reports_engine_death(e)
                or self.engine.get_health_check_fatal_error() is not None
            ):
                raise self._end_request_on_engine_death(context.id(), e) from e
            error_msg = str(e)
            logging.warning("Request %s error: %s", request_id, error_msg)
            if not output_tokens_per_choice:
                client_error = guided_decoding_error_to_invalid_argument(error_msg)
                if client_error is not None:
                    raise client_error from e
            yield {
                "finish_reason": {"error": error_msg},
                "token_ids": [],
            }

        # 3. Typed errors - let the Rust bridge preserve their error codes
        except (EngineShutdown, HttpError, InvalidArgument):
            raise

        # 4. ALL OTHER ERRORS - graceful shutdown
        except Exception as e:
            if (
                self._engine_death_shutdown is not None
                or reports_engine_death(e)
                or self.engine.get_health_check_fatal_error() is not None
            ):
                raise self._end_request_on_engine_death(context.id(), e) from e
            error_type = type(e).__name__
            error_msg = str(e)
            logging.error(
                f"Fatal {error_type} in request {request_id}: {error_msg}",
                exc_info=True,
            )

            # Try to send error to client before shutdown
            try:
                yield {
                    "finish_reason": {"error": error_msg},
                    "token_ids": [],
                }
            except Exception:
                pass  # Best effort

            # Initiate graceful shutdown
            await self._initiate_shutdown(e)

    @staticmethod
    def _request_has_images(processed_input) -> bool:
        """Whether the processed input carries image content, as opposed to a
        text-only request served by a multimodal worker.

        This distinction drives max_tokens sizing: only image requests have
        unexpanded placeholders in token_ids, so only they need the expanded
        length; text requests use len(token_ids) directly.
        """
        return bool(
            isinstance(processed_input, dict)
            and (
                processed_input.get("multi_modal_data")
                or processed_input.get("multi_modal_embeddings")
            )
        )

    @staticmethod
    def _default_max_tokens(
        max_seq_len: Optional[int],
        token_ids: list,
        has_images: bool,
        expanded_prompt_len: Optional[int],
    ) -> Optional[int]:
        """Default for an omitted max_tokens: fill the model's remaining context.

        For image requests, token_ids hold unexpanded placeholders, so sizing uses
        expanded_prompt_len (placeholders replaced by their per-image token counts);
        when that is unavailable, returns None to defer to the engine default rather
        than overestimate. Text requests (including text-only requests to a
        multimodal worker) use len(token_ids) directly. Returns None when no default
        applies.
        """
        if max_seq_len is None:
            return None
        if has_images:
            if expanded_prompt_len is None:
                return None
            return max(1, max_seq_len - expanded_prompt_len)
        return max(1, max_seq_len - len(token_ids))

    @staticmethod
    def _override_sampling_params(sampling_params, request: dict) -> SamplingParams:
        overrides = {
            key: value
            for key, value in request["sampling_options"].items()
            if value is not None
        }
        if "watermarking" in overrides and not hasattr(sampling_params, "watermarking"):
            raise InvalidArgument(
                "This version of TensorRT-LLM does not support request-level watermarking"
            )
        # TRT-LLM's SamplingParams has no logit_bias field, so reject a
        # non-empty bias instead of generating without it.
        if overrides.pop("logit_bias", None):
            raise InvalidArgument(
                "logit_bias is not supported by the TensorRT-LLM backend"
            )
        if "top_k" in overrides:
            overrides["top_k"] = normalize_top_k_for_trtllm(overrides["top_k"])

        # Convert guided_decoding dict (from Rust serialization) to GuidedDecodingParams.
        # Explicit field mapping avoids breakage if either side adds fields the other
        # doesn't know about (e.g. Rust's "backend"/"choice" vs TRT-LLM's fields).
        guided_decoding = overrides.pop("guided_decoding", None)
        if guided_decoding is not None and isinstance(guided_decoding, dict):
            # TRT-LLM's GuidedDecodingParams doesn't have a "choice" field.
            # Convert choice list to a regex pattern: (choice1|choice2|...)
            # This matches the approach used by vLLM's outlines backend.
            regex = guided_decoding.get("regex")
            choice = guided_decoding.get("choice")
            if choice and not regex:
                valid_choices = [c for c in choice if c is not None]
                if valid_choices:
                    regex = "(" + "|".join(re.escape(c) for c in valid_choices) + ")"

            overrides["guided_decoding"] = GuidedDecodingParams(
                json=guided_decoding.get("json"),
                regex=regex,
                grammar=guided_decoding.get("grammar"),
                json_object=guided_decoding.get("json_object", False),
                structural_tag=serialize_structural_tag(
                    guided_decoding.get("structural_tag")
                ),
            )

        n = overrides.get("n")
        if (
            isinstance(n, int)
            and not isinstance(n, bool)
            and n > 1
            and hasattr(sampling_params, "best_of")
        ):
            # Dynamo does not expose best_of here, but TRT-LLM validates that
            # its internal best_of is at least n when cloning SamplingParams.
            # Keep that private field in lockstep so OpenAI n>1 requests do
            # not fail before generation starts.
            best_of = getattr(sampling_params, "best_of", None)
            if best_of is None or best_of < n:
                overrides["best_of"] = n

        # NOTE: using `dataclasses.replace` has several benefits over a `setattr` based approach:
        # 1. it catches unsupported fields / attributes.
        # 2. it executes the class's `__post_init__`, which may contain helpful validation logic.
        return dataclasses.replace(sampling_params, **overrides)


def _kv_cache_hit_engine_data(res, num_input_tokens: int) -> dict:
    """Build the final-chunk cache-reuse report read by the KV router."""
    cached_tokens = getattr(res, "cached_tokens", None)
    if cached_tokens is None:
        return {}
    return {"prompt_tokens": num_input_tokens, "reused_tokens": int(cached_tokens)}


def _prompt_tokens_details(res, num_input_tokens: int, generation_only: bool) -> dict:
    engine_reported = int(res.cached_tokens or 0)
    details: dict = {"cached_tokens": min(num_input_tokens, engine_reported)}
    if not generation_only:
        # On context paths the engine value is the KV manager's prepopulated
        # prompt length, already reduced over every attention window.
        return details
    # A generation-only request receives its prompt KV by transfer, and the
    # engine reports that whole sequence as cached. Only the prefix this worker
    # reused from its own cache is a hit. num_reused_blocks / num_missed_blocks
    # are summed over attention windows, so use their ratio (the engine's own
    # per-request hit-rate definition) rather than a block-size multiple.
    km = None
    for output in getattr(res, "outputs", None) or ():
        pm = getattr(output, "request_perf_metrics", None)
        km = getattr(pm, "kv_cache_metrics", None) if pm is not None else None
        if km is not None:
            break
    reused = getattr(km, "num_reused_blocks", None)
    missed = getattr(km, "num_missed_blocks", None)
    if reused is None or missed is None:
        return details
    total = int(reused) + int(missed)
    from_kv = int(reused) * num_input_tokens // total if total else 0
    # The last prompt token is never reused: it must be computed to produce logits.
    details["cached_tokens"] = min(max(num_input_tokens - 1, 0), from_kv)
    details["_engine_reported"] = engine_reported
    return details


def _early_prompt_tokens_details(
    res, num_input_tokens: int, generation_only: bool
) -> Optional[dict]:
    """Prompt details that are safe to attach before the finishing chunk.

    Returns None for a generation-only response until KV reuse block counters
    have rewritten cached_tokens. `_prompt_tokens_details` records that rewrite
    by setting `_engine_reported`. Without it, cached_tokens is the transferred
    prompt length, not local reuse, and an early stop would keep the wrong value.
    """
    details = _prompt_tokens_details(res, num_input_tokens, generation_only)
    reuse_metrics_applied = "_engine_reported" in details
    details.pop("_engine_reported", None)
    if generation_only and not reuse_metrics_applied:
        return None
    return details


def _streamed_completion_tokens(
    yielded_tokens_per_choice: dict[int, int], current_delta: int
) -> int:
    """Tokens already sent to the client, including this chunk's delta.

    yielded_tokens_per_choice holds each choice's cumulative length and is
    updated after the chunk is yielded, so it does not include current_delta.
    """
    return sum(yielded_tokens_per_choice.values()) + current_delta


def _call_signature_accepts_kwargs(callable_obj: Any, kwargs: dict[str, Any]) -> bool:
    """Return whether a meaningfully inspectable callable accepts `kwargs`."""
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return False

    if all(
        parameter.kind
        in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for parameter in signature.parameters.values()
    ):
        return False

    try:
        signature.bind(**kwargs)
    except TypeError:
        return False
    return True
