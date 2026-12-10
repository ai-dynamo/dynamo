# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ownership-based GMS V1 worker for vLLM's normal model loader.

Dynamo selects this worker when ``DYN_GMS_USE_V1=true``.
"""

from __future__ import annotations

import logging
from contextlib import AbstractContextManager

from gpu_memory_service.v1.client.memory_manager import DEFAULT_SLAB_SIZE
from gpu_memory_service.v1.integrations.vllm.backend import BACKEND_NAME
from vllm.v1.worker.gpu_worker import Worker


class GMSV1Worker(Worker):
    """Route vLLM allocator scopes to the selected GMS V1 backend."""

    # Set while vLLM's startup memory snapshot may predate the GMS write lock.
    _startup_snapshot_stale = False

    def _get_sleep_mode_backend(self):
        # vLLM 0.30 uses a property; retained 0.29 images still use the method.
        if hasattr(Worker, "sleep_mode_backend"):
            backend = self.sleep_mode_backend
        else:
            backend = super()._get_sleep_mode_backend()
        if self._startup_snapshot_stale and hasattr(self, "init_snapshot"):
            self._startup_snapshot_stale = False
            self._remeasure_startup_snapshot()
        return backend

    def _remeasure_startup_snapshot(self) -> None:
        """Measure vLLM's startup memory again once GMS holds the weights.

        vLLM snapshots device memory in init_device before this worker's backend
        exists. Building the backend takes the weights' write lock, and the
        server then releases weights a previous engine left committed. Without a
        new measurement vLLM counts them as used at startup, in its
        free-memory check and in its KV-cache sizing.
        """
        snapshot = self.init_snapshot
        free_before = snapshot.free_memory
        snapshot.measure()
        released = snapshot.free_memory - free_before
        logging.getLogger(__name__).log(
            logging.WARNING if released >= DEFAULT_SLAB_SIZE else logging.INFO,
            "GMS V1 re-measured vLLM's startup memory after taking the weights "
            "lock: free_before=%d free_after=%d",
            free_before,
            snapshot.free_memory,
        )

    def init_device(self) -> None:
        model_config = self.vllm_config.model_config
        if not model_config.enable_sleep_mode:
            raise RuntimeError("GMS V1 requires vLLM sleep mode")
        model_config.sleep_mode_backend = BACKEND_NAME

        self._startup_snapshot_stale = True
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
