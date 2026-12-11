# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import threading
import weakref
from typing import Any

from vllm.config.lora import LoRAConfig
from vllm.lora.peft_helper import PEFTHelper
from vllm.lora.request import LoRARequest

from dynamo.common.lora.manager import LoRAInfo
from dynamo.llm.exceptions import InvalidArgument

# vLLM's add_lora rejections of an adapter that does not fit the served model.
# The engine-core RPC re-raises utility failures as a bare Exception, so only
# the message identifies them. Slot exhaustion is deliberately absent. Keep
# aligned with INCOMPATIBLE_LORA_MESSAGES in lib/backends/vllm/src/lora.rs.
_INCOMPATIBLE_LORA_MESSAGES = (
    "expected target modules in",
    "is greater than max_lora_rank",
    "LoRA rank `r` must be a positive integer",
    "vLLM does not yet support DoRA",
    "vLLM does not support LoRA bias",
    "Adapter bias is not supported",
    "Missing required configuration fields",
    "doesn't contain tensors",
)


def is_incompatible_lora_error(exc: BaseException) -> bool:
    """Whether vLLM rejected an adapter that cannot be served by this model."""
    message = str(exc)
    return any(needle in message for needle in _INCOMPATIBLE_LORA_MESSAGES)


def add_lora_failure(
    lora_name: str, exc: BaseException, *, incompatible: bool | None = None
) -> dict[str, Any]:
    """Build the load_lora error reply, marking adapter rejections as 422."""
    failure: dict[str, Any] = {
        "status": "error",
        "message": f"Failed to add LoRA '{lora_name}': {exc}",
        "lora_name": lora_name,
    }
    if incompatible is None:
        incompatible = is_incompatible_lora_error(exc)
    if incompatible:
        failure["status_code"] = 422
    return failure


def validate_lora_config(lora_path: str, lora_config: LoRAConfig | None) -> None:
    """Run vLLM's adapter config checks without loading weights into the engine.

    Raises ValueError for an adapter vLLM would reject. Target modules are
    only checked by the engine, which knows the model's layers.
    """
    peft_helper = PEFTHelper.from_local_dir(lora_path, None)
    if lora_config is not None:
        peft_helper.validate_legal(lora_config)


class LoRAState:
    """Shared LoRA tracking and lock management for vLLM handlers."""

    def __init__(self):
        # name -> LoRAInfo(id, path)
        self.loaded_loras: dict[str, LoRAInfo] = {}
        # Per-LoRA lock to serialize concurrent load/unload operations.
        # Weak values ensure lock entries are reclaimed once no coroutine keeps
        # a strong reference to that lock (held, queued, or local variable).
        self.lora_load_locks: weakref.WeakValueDictionary[
            str, asyncio.Lock
        ] = weakref.WeakValueDictionary()
        self.lora_load_locks_guard = threading.Lock()
        self.active_requests: dict[str, int] = {}
        self.request_drained: dict[str, asyncio.Event] = {}
        # Drain events of running requests whose adapter path was replaced in place.
        self.stale_path_drained: dict[str, asyncio.Event] = {}

    def resolve_request(
        self,
        model_name: str | None,
        *,
        base_model_names: tuple[str | None, ...] = (),
        lora_enabled: bool = False,
    ) -> LoRARequest | None:
        """Resolve a model name to a loaded LoRA request.

        Returns None for missing model name, base-model aliases, and uncommitted
        placeholder reservations (id=-1). Raises InvalidArgument for unknown
        non-base names when LoRA is enabled.
        """
        if not model_name or model_name in base_model_names:
            return None

        if lora := self.loaded_loras.get(model_name):
            # Skip placeholder reservations (id=-1) that are not yet committed.
            # These are transient entries inserted during load_lora but not yet
            # the real LoRA; returning them would create invalid LoRARequests.
            if lora.id == -1:
                if lora_enabled:
                    # Treat as loading/unknown during the reservation window
                    raise InvalidArgument(
                        f"unknown model or LoRA adapter: '{model_name}'"
                    )
                return None

            return LoRARequest(
                lora_name=model_name,
                lora_int_id=lora.id,
                lora_path=lora.path,
            )

        if lora_enabled:
            raise InvalidArgument(f"unknown model or LoRA adapter: '{model_name}'")

        return None

    def get_lock(self, lora_name: str) -> asyncio.Lock:
        """Get/create per-LoRA lock without eagerly allocating locks.

        Lock objects are shared per adapter name while in active use, then
        automatically reclaimed when no task still references them. This bounds
        memory for long-lived workers that churn through many distinct adapter
        names, while preserving per-name serialization for concurrent operations.
        """
        with self.lora_load_locks_guard:
            lock = self.lora_load_locks.get(lora_name)
            if lock is None:
                lock = asyncio.Lock()
                self.lora_load_locks[lora_name] = lock
            return lock

    def begin_request(self, lora_name: str) -> None:
        """Track a request; every call must be paired with ``end_request``."""
        count = self.active_requests.get(lora_name, 0)
        if count == 0:
            self.request_drained[lora_name] = asyncio.Event()
        self.active_requests[lora_name] = count + 1

    def end_request(self, lora_name: str) -> None:
        """Release one request previously tracked by ``begin_request``."""
        count = self.active_requests[lora_name]
        if count > 1:
            self.active_requests[lora_name] = count - 1
            return
        del self.active_requests[lora_name]
        self.request_drained.pop(lora_name).set()

    def mark_stale_path_requests(self, lora_name: str) -> None:
        """Mark the adapter's running requests as carrying a path replaced in place."""
        drained = self.request_drained.get(lora_name)
        if drained is not None:
            self.stale_path_drained[lora_name] = drained

    def has_stale_path_requests(self) -> bool:
        """Return whether a request carrying a path replaced in place is still running."""
        self.stale_path_drained = {
            name: drained
            for name, drained in self.stale_path_drained.items()
            if not drained.is_set()
        }
        return bool(self.stale_path_drained)

    async def wait_until_idle(self, lora_name: str) -> None:
        """Wait until all tracked requests for an adapter have ended."""
        drained = self.request_drained.get(lora_name)
        if drained is not None:
            await drained.wait()

    def list_lora_ids(self) -> dict[str, int]:
        """Return map of loaded LoRA names to integer IDs.

        Excludes placeholder entries (id=-1) that are reserved during load but not yet committed.
        """
        return {
            name: lora.id
            for name, lora in self.loaded_loras.items()
            if lora.id != -1  # Skip uncommitted placeholder reservations
        }
