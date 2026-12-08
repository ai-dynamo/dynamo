# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ownership-based GMS V1 worker for vLLM's normal model loader.

Dynamo selects this worker when ``DYN_GMS_USE_V1=true``.
"""

from __future__ import annotations

from contextlib import AbstractContextManager

from gpu_memory_service.v1.integrations.vllm.backend import BACKEND_NAME
from vllm.v1.worker.gpu_worker import Worker


class GMSV1Worker(Worker):
    """Route vLLM allocator scopes to the selected GMS V1 backend."""

    def _get_sleep_mode_backend(self):
        # vLLM 0.30 uses a property; retained 0.29 images still use the method.
        if hasattr(Worker, "sleep_mode_backend"):
            return self.sleep_mode_backend
        return super()._get_sleep_mode_backend()

    def init_device(self) -> None:
        model_config = self.vllm_config.model_config
        if not model_config.enable_sleep_mode:
            raise RuntimeError("GMS V1 requires vLLM sleep mode")
        model_config.sleep_mode_backend = BACKEND_NAME

        super().init_device()
        # reload_weights restores only the target model, so with a speculative
        # draft a resume that finds no peer fails instead of reloading.
        if self.vllm_config.speculative_config is None:
            self._get_sleep_mode_backend().enable_reload_without_peer()

    def wake_up(self, tags: list[str] | None = None) -> None:
        """Resume, reloading the weights from the model files if no peer had them."""
        super().wake_up(tags)
        backend = self._get_sleep_mode_backend()
        if backend.weights_pending:
            self.reload_weights()
            backend.commit_reloaded_weights()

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
