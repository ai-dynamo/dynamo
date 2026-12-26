# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import enum
import logging
import os
import time
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from typing import Any, Optional

from tensorrt_llm import LLM, MultimodalEncoder
from tensorrt_llm.llmapi.llm import BaseLLM
from transformers import PretrainedConfig

from dynamo.trtllm.constants import DisaggregationMode
from dynamo.trtllm.engine_monitor import TrtllmEngineMonitor

logger = logging.getLogger(__name__)

# Model architectures without standalone encoder support in TRT-LLM
# (missing @register_vision_encoder). These handle vision encoding
# inside the main model (prefill/decode) instead.
_UNSUPPORTED_STANDALONE_ENCODER_ARCHS = {"Llama4ForConditionalGeneration"}
STATIC_PROFILE_SCHEDULE_ENV = "TLLM_PROFILE_START_STOP"


def _controller_has_static_profile_schedule(llm: Any) -> Optional[bool]:
    executor = getattr(llm, "_executor", None)
    engine = getattr(executor, "engine", None)
    controller = getattr(engine, "_profile_controller", None)
    if controller is None:
        controller = getattr(engine, "_profiler", None)
    if controller is None:
        return None
    env_starts = getattr(controller, "_env_start_iters", None)
    env_stops = getattr(controller, "_env_stop_iters", None)
    if isinstance(env_starts, (set, frozenset)) or isinstance(
        env_stops, (set, frozenset)
    ):
        return bool(env_starts) or bool(env_stops)
    starts = getattr(controller, "profile_start_iters", None)
    stops = getattr(controller, "profile_stop_iters", None)
    if isinstance(starts, (set, frozenset)) or isinstance(stops, (set, frozenset)):
        return bool(starts) or bool(stops)
    return None


def _resolve_initialized_static_profile_schedule(
    llm: Any = None,
    env_overrides: Any = None,
) -> bool:
    if (
        isinstance(env_overrides, Mapping)
        and STATIC_PROFILE_SCHEDULE_ENV in env_overrides
    ):
        override_value = env_overrides[STATIC_PROFILE_SCHEDULE_ENV]
        env_configured = (
            bool(str(override_value)) if override_value is not None else False
        )
    else:
        env_configured = bool(os.environ.get(STATIC_PROFILE_SCHEDULE_ENV))
    return env_configured or bool(_controller_has_static_profile_schedule(llm))


class Backend(str, enum.Enum):
    """Supported TensorRT-LLM backend types."""

    PYTORCH = "pytorch"


class TensorRTLLMEngine:
    def __init__(
        self,
        engine_args: dict[str, Any],
        disaggregation_mode: Optional[DisaggregationMode] = None,
    ) -> None:
        self._llm: Optional[LLM] = None
        self._health_monitor: Optional[TrtllmEngineMonitor] = None
        self._static_profile_schedule_configured: Optional[bool] = None
        self.disaggregation_mode = (
            disaggregation_mode
            if disaggregation_mode is not None
            else DisaggregationMode.AGGREGATED
        )
        # NOTE: `engine_args` may be reused by callers (e.g., for logging or other workers).
        # Copy it so that our internal `pop()` doesn't leak side effects.
        engine_args = dict(engine_args)
        backend = engine_args.pop("backend", Backend.PYTORCH)
        if backend == Backend.PYTORCH:
            self._llm_cls = LLM
        else:
            raise ValueError(
                f"Unsupported {backend=}. Available backends: {[b.value for b in Backend]}."
            )

        self.engine_args = engine_args

    @property
    def encoder_available(self) -> bool:
        """Whether the multimodal encoder LLM is initialized."""
        return self._llm is not None

    @property
    def static_profile_schedule_configured(self) -> Optional[bool]:
        """Whether TLLM_PROFILE_START_STOP was set when the engine initialized."""
        return self._static_profile_schedule_configured

    async def initialize(self) -> None:
        if not self._llm:
            if self.disaggregation_mode == DisaggregationMode.ENCODE:
                # Initialize the multimodal encoder for full EPD
                # Prefill/decode workers initialize the standard TRT-LLM `LLM` from `engine_args`
                # (model, backend settings, kv cache config, etc.). ENCODE workers instead use
                # TRT-LLM's `MultimodalEncoder`, which has a different constructor surface.
                # Keep an explicit allowlist so LLM-only arguments are not forwarded.
                model = self.engine_args.get("model")

                # Skip MultimodalEncoder for architectures that handle vision
                # encoding inside the main model (e.g. Llama4).
                if self._is_unsupported_encoder_arch(model):  # type: ignore[arg-type]
                    return

                max_batch_size = self.engine_args.get("max_batch_size", 1)
                logging.info(
                    f"Initializing multimodal encoder with max_batch_size: {max_batch_size}"
                )
                encoder_kwargs: dict[str, Any] = {
                    "model": model,
                    "max_batch_size": max_batch_size,
                }
                for arg_name in (
                    "trust_remote_code",
                    "tensor_parallel_size",
                    "model_kwargs",
                ):
                    if arg_name in self.engine_args:
                        encoder_kwargs[arg_name] = self.engine_args[arg_name]

                # MultimodalEncoder and LLM both inherit from BaseLLM in TRT-LLM,
                # so storing either in self._llm is valid.
                self._llm = MultimodalEncoder(**encoder_kwargs)
                self._static_profile_schedule_configured = (
                    _resolve_initialized_static_profile_schedule(self._llm)
                )
            else:
                # Prefill/decode workers: initialize standard TRT-LLM `LLM` with full engine_args
                # (model path, backend settings, KV cache config, disaggregation settings, etc.)
                self._llm = self._llm_cls(**self.engine_args)
                # Snapshot after construction so TRT-LLM's env_overrides and cached
                # in-process ProfileController state are both reflected.
                self._static_profile_schedule_configured = (
                    _resolve_initialized_static_profile_schedule(
                        self._llm,
                        self.engine_args.get("env_overrides"),
                    )
                )

    async def cleanup(self) -> None:
        await self.stop_health_monitor()
        self.shutdown()

    def shutdown(self) -> None:
        if self._llm:
            try:
                self._llm.shutdown()
            except Exception as e:
                logging.error(f"Error during shutdown: {e}")
            finally:
                self._llm = None
                self._static_profile_schedule_configured = None

    @property
    def llm(self) -> BaseLLM:
        if not self._llm:
            raise RuntimeError("Engine not initialized")
        return self._llm

    def supports_health_check(self) -> bool:
        return self._get_health_check_fn() is not None

    def check_health(self) -> bool:
        if self._llm is None:
            return False
        check_health = self._get_health_check_fn()
        if check_health is None:
            return True
        return bool(check_health())

    def get_health_check_fatal_error(self) -> Optional[BaseException]:
        if self._llm is None:
            return None
        executor = getattr(self._llm, "_executor", None)
        fatal_error = getattr(executor, "_fatal_error", None)
        if fatal_error is not None:
            return fatal_error
        # The single-process executor keeps a dead event loop's error on its engine.
        return getattr(getattr(executor, "engine", None), "_event_loop_error", None)

    def start_health_monitor(
        self, runtime: Optional[Any] = None, shutdown_event: Optional[Any] = None
    ) -> Optional[TrtllmEngineMonitor]:
        if self._health_monitor is None:
            self._health_monitor = TrtllmEngineMonitor(
                self, runtime=runtime, shutdown_event=shutdown_event
            )
        return self._health_monitor

    async def stop_health_monitor(self) -> None:
        if self._health_monitor is None:
            return
        await self._health_monitor.stop()
        self._health_monitor = None

    def _get_health_check_fn(self):
        if self._llm is None:
            return None
        check_health = getattr(self._llm, "_check_health", None)
        if callable(check_health):
            return check_health
        executor = getattr(self._llm, "_executor", None)
        check_health = getattr(executor, "check_health", None)
        if callable(check_health):
            return check_health
        return None

    def get_attention_dp_size(self) -> int:
        """Return attention_dp_size (tensor_parallel_size if attention DP enabled, else 1).
        When attention DP is enabled, each attention DP rank becomes a separate routing target.
        """
        if not self._llm:
            return 1
        enable_attention_dp = getattr(self.llm.args, "enable_attention_dp", False)
        tensor_parallel_size = getattr(self.llm.args, "tensor_parallel_size", 1)
        return tensor_parallel_size if enable_attention_dp else 1

    def get_kv_cache_capacity(self) -> dict[str, int]:
        """Return the initialized engine's primary GPU KV-cache capacity."""
        try:
            get_capacity = self.llm.get_kv_cache_capacity
        except AttributeError:
            return {}
        return get_capacity()

    @staticmethod
    def _is_unsupported_encoder_arch(model_path: str) -> bool:
        """Return True if *model_path*'s architecture is not supported by
        TRT-LLM's standalone MultimodalEncoder."""
        try:
            config, _ = PretrainedConfig.get_config_dict(model_path)
            archs = config.get("architectures") or []
            return any(a in _UNSUPPORTED_STANDALONE_ENCODER_ARCHS for a in archs)
        except Exception:
            return False


@asynccontextmanager
async def get_llm_engine(
    engine_args: dict[str, Any],
    disaggregation_mode: Optional[DisaggregationMode] = None,
    component_gauges: Any = None,
) -> AsyncGenerator[TensorRTLLMEngine, None]:
    """Get TensorRT-LLM engine instance with load time tracking.

    Args:
        engine_args: Engine configuration arguments.
        disaggregation_mode: Optional disaggregation mode configuration.
        component_gauges: Optional LLMBackendGauges instance for recording load time.
    """
    # Time engine initialization
    start_time = time.time()

    engine = TensorRTLLMEngine(engine_args, disaggregation_mode)
    try:
        await engine.initialize()
        load_time = time.time() - start_time
        logger.debug(f"TensorRT-LLM engine initialized in {load_time:.2f}s")

        # Record model load time immediately after measurement
        if component_gauges:
            component_gauges.set_model_load_time(load_time)

        yield engine
    except Exception as e:
        logging.error(f"Error in engine context: {e}")
        raise
    finally:
        await engine.cleanup()
