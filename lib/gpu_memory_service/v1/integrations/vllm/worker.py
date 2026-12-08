# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ownership-based GMS V1 worker for vLLM's normal model loader.

Dynamo selects this worker when ``DYN_GMS_USE_V1=true``.
"""

from __future__ import annotations

import logging
from contextlib import AbstractContextManager

from gpu_memory_service.v1.integrations.vllm.backend import BACKEND_NAME
from vllm.v1.worker.gpu_worker import Worker


def route_gms_logs_to_vllm() -> None:
    """Give GMS's loggers vLLM's handlers in a process that configured no root.

    vLLM's rank processes configure only the ``vllm`` logger, so GMS's INFO
    lines would be dropped and its warnings printed without level or time.
    """
    gms = logging.getLogger("gpu_memory_service")
    if logging.getLogger().handlers or gms.handlers:
        return
    vllm = logging.getLogger("vllm")
    for handler in vllm.handlers:
        gms.addHandler(handler)
    gms.setLevel(vllm.level)
    gms.propagate = False


class GMSV1Worker(Worker):
    """Route vLLM allocator scopes to the selected GMS V1 backend."""

    def _get_sleep_mode_backend(self):
        # vLLM 0.30 uses a property; retained 0.29 images still use the method.
        if hasattr(Worker, "sleep_mode_backend"):
            return self.sleep_mode_backend
        return super()._get_sleep_mode_backend()

    def init_device(self) -> None:
        route_gms_logs_to_vllm()
        model_config = self.vllm_config.model_config
        if not model_config.enable_sleep_mode:
            raise RuntimeError("GMS V1 requires vLLM sleep mode")
        model_config.sleep_mode_backend = BACKEND_NAME

        super().init_device()
        self._get_sleep_mode_backend()

    def extensible_kv_cache_unsupported_reason(self) -> str | None:
        # vLLM maps an extensible KV cache itself, outside the GMS KV region.
        return "GMS allocates the KV cache"

    def _maybe_get_memory_pool_context(self, tag: str) -> AbstractContextManager[None]:
        backend = self._get_sleep_mode_backend()
        if tag == "weights":
            return backend.capture_weights(self.model_runner.get_model)
        if tag == "kv_cache":
            return backend.capture_kv_cache()
        return super()._maybe_get_memory_pool_context(tag)
