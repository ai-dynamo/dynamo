# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Process-local Torch MemPool ownership for a GMS V1 client."""

from __future__ import annotations

import gc
import logging
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic
from typing import TYPE_CHECKING

import torch
from gpu_memory_service.client.torch.extensions import _allocator_ext
from gpu_memory_service.common import utils as common_utils
from gpu_memory_service.common.locks import GrantedLockType, RequestedLockType
from gpu_memory_service.common.vmm import get_vmm
from gpu_memory_service.v1 import refill
from gpu_memory_service.v1.client.memory_manager import GMSClientMemoryManager
from gpu_memory_service.v1.client.parameter_storage import (
    copy_non_parameter_tensors_to_default_allocator,
    parameter_spans,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

logger = logging.getLogger(__name__)
_WEIGHTS = "weights"
_KV_CACHE = "kv_cache"
_SERVER_START_TIMEOUT_S = 120.0
_allocator_owner_lock = threading.Lock()
_allocator_owner: object | None = None
_allocator_initializing: object | None = None


def _reserve_allocator(owner: object) -> None:
    global _allocator_initializing
    with _allocator_owner_lock:
        if _allocator_owner is not None or _allocator_initializing is not None:
            raise RuntimeError(
                "GMS V1 supports exactly one Torch MemPool client per process"
            )
        _allocator_initializing = owner


def _claim_allocator(owner: object, malloc: object, free: object) -> None:
    global _allocator_initializing, _allocator_owner
    with _allocator_owner_lock:
        if _allocator_initializing is not owner:
            raise RuntimeError("GMS V1 allocator initialization was not reserved")
        _allocator_ext.init_module(malloc, free)
        _allocator_owner = owner
        _allocator_initializing = None


def _release_allocator_reservation(owner: object) -> None:
    global _allocator_initializing
    with _allocator_owner_lock:
        if _allocator_initializing is owner:
            _allocator_initializing = None


class TorchMempoolMemoryClient:
    """Own GMS weight and KV domains behind Torch MemPool contexts.

    Lifecycle operations are serialized by the inference engine. Only the
    allocator callbacks may execute concurrently.

    Attributes:
        reload_without_peer: When a resume finds no peer serving the weights,
            leave them mapped and uncommitted for the engine to reload and
            pass to ``commit_reloaded_weights``, instead of failing. Set by an
            engine that reloads them.
    """

    reload_without_peer = False

    def __init__(self) -> None:
        self._state = "RUNNING"
        self._weights_state = "OPEN"
        weights: GMSClientMemoryManager | None = None
        kv_cache: GMSClientMemoryManager | None = None
        self._server: refill.OwnedServer | None = None
        _reserve_allocator(self)
        try:
            self._device = torch.cuda.current_device()
            # With a refill key the rank owns its server, so a weight-free
            # suspend can stop it.
            self._refill = refill.RefillConfig.from_environment()
            self._donor: refill.Donor | None = None
            self._weight_spans: dict[int, tuple[int, str]] = {}
            self._weight_sums: dict[int, int] = {}
            if self._refill is not None:
                self._server = refill.OwnedServer(self._device)
                self._server.start(_SERVER_START_TIMEOUT_S)
                self._donor = refill.Donor(self._device, self._refill)
            vmm = get_vmm()
            weights = GMSClientMemoryManager(_WEIGHTS, vmm, self._device)
            kv_cache = GMSClientMemoryManager(_KV_CACHE, vmm, self._device)
            self._weights = weights
            self._kv_cache = kv_cache
            self._active_domain: ContextVar[str | None] = ContextVar(
                "gms_v1_active_domain",
                default=None,
            )
            self._allocator_failure: Exception | None = None
            self._allocator_failure_lock = threading.Lock()
            self._unmanaged_pool = None
            self._weights.connect(RequestedLockType.RW)
            self._kv_cache.connect(RequestedLockType.RW)
            self._pluggable_allocator = torch.cuda.CUDAPluggableAllocator(
                _allocator_ext.__file__,
                "my_malloc",
                "my_free",
            )
            with torch.cuda.device(self._device):
                self._weights_pool = torch.cuda.MemPool(
                    allocator=self._pluggable_allocator.allocator()
                )
                self._kv_cache_pool = torch.cuda.MemPool(
                    allocator=self._pluggable_allocator.allocator()
                )
            # The native shim retains these callback pointers for process life.
            self._malloc_callback = self._malloc
            self._free_callback = self._free
            _claim_allocator(self, self._malloc_callback, self._free_callback)
        except BaseException:
            self._disconnect_managers_after_failure(kv_cache, weights)
            if self._server is not None:
                self._server.stop()
            _release_allocator_reservation(self)
            raise

    @contextmanager
    def weight_region(self) -> Iterator[None]:
        """Route one of possibly many model loads into the weight domain."""
        self._require_running()
        self._require_weights_open()
        try:
            with self._use_pool(_WEIGHTS, self._weights_pool):
                yield
            self._raise_if_allocator_failed()
        except BaseException:
            self._fail()
            raise

    @contextmanager
    def kv_cache_region(self) -> Iterator[None]:
        """Route a KV allocation region into the reusable KV domain."""
        self._require_running()
        try:
            with self._use_pool(_KV_CACHE, self._kv_cache_pool):
                yield
            self._raise_if_allocator_failed()
        except BaseException:
            self._fail()
            raise

    @contextmanager
    def unmanaged_region(self) -> Iterator[None]:
        """Route temporary allocations through an ordinary Torch MemPool."""
        self._require_running()
        if self._unmanaged_pool is None:
            with torch.cuda.device(self._device):
                self._unmanaged_pool = torch.cuda.MemPool()
        with (
            torch.cuda.device(self._device),
            torch.cuda.use_mem_pool(self._unmanaged_pool, device=self._device),
        ):
            yield

    def publish_weights(self, models: Iterable[torch.nn.Module]) -> None:
        """Commit all model Parameters captured by preceding weight regions."""
        if self._weights_state == "PUBLISHED":
            return
        self._require_weights_open()
        self._weights_state = "PUBLISHING"
        try:
            models = tuple(models)
            if not models:
                raise RuntimeError("GMS V1 did not observe any loaded models")
            if any(model is None for model in models):
                raise TypeError("GMS V1 model must not be None")
            copy_non_parameter_tensors_to_default_allocator(
                models,
                self._weights.mappings,
            )
            torch.cuda.synchronize(self._device)
            self._destroy_weights_pool()
            self._raise_if_allocator_failed()
            if self._refill is not None:
                self._weight_spans = parameter_spans(models, self._weights.mappings)
            self._weights.commit()
        except BaseException:
            self._fail()
            raise
        self._weights_state = "PUBLISHED"
        if self._donor is not None:
            self._donor.start()
        logger.info(
            "GMS weights committed device=%d models=%d allocations=%d",
            self._device,
            len(models),
            len(self._weights.mappings),
        )

    def suspend(self) -> None:
        """Unmap all client-owned GPU memory."""
        if self._state != "RUNNING":
            raise RuntimeError(f"cannot suspend GMS V1 from {self._state}")
        if self._weights_state != "PUBLISHED":
            raise RuntimeError(
                f"cannot suspend GMS V1 with weights in {self._weights_state}"
            )

        try:
            gc.collect()
            self._raise_if_allocator_failed()
            torch.cuda.empty_cache()
            self._raise_if_allocator_failed()
            if self._refill is not None:
                self._donor.stop()
                self._weight_sums = refill.region_checksums(
                    self._weight_spans, self._device
                )
                # Keep the checksum's temporaries out of the checkpoint.
                torch.cuda.empty_cache()
                self._raise_if_allocator_failed()
            self._weights.unmap_all_vas()
            self._weights.disconnect()
            self._kv_cache.unmap_all_vas()
            self._kv_cache.disconnect()
            if self._server is not None:
                self._server.stop()
            self._state = "SUSPENDED"
        except Exception:  # noqa: BLE001
            common_utils.fail(
                "GMS V1 suspend failed; terminating the worker process",
                exc_info=True,
            )

    @property
    def weights_pending(self) -> bool:
        """Whether a resume found no peer and left the weights to reload."""
        return self._weights_state == "PENDING"

    def resume(self) -> None:
        """Reconnect and remap all client-owned GPU memory."""
        if self._state != "SUSPENDED":
            raise RuntimeError(f"cannot resume GMS V1 from {self._state}")

        try:
            self._state = "RESUMING"
            wake_t0 = monotonic()
            if self._server is not None:
                self._server.start(_SERVER_START_TIMEOUT_S)
            self._kv_cache.connect(RequestedLockType.RW)
            self._kv_cache.reallocate_all_handles()
            self._kv_cache.remap_all_vas()
            if self._refill is None:
                self._weights.connect(RequestedLockType.RO)
                self._weights.remap_all_vas()
            elif self._refill_weights():
                self._donor.start()
            else:
                self._weights_state = "PENDING"
            self._state = "RUNNING"
            logger.info(
                "GMS V1 wake complete device=%d total_elapsed=%.3fs",
                self._device,
                monotonic() - wake_t0,
            )
        except Exception:  # noqa: BLE001
            common_utils.fail(
                "GMS V1 resume failed; terminating the worker process",
                exc_info=True,
            )

    def commit_reloaded_weights(self) -> None:
        """Verify and commit weights reloaded after a resume found no peer.

        Raises:
            RuntimeError: No resume left the weights pending.
        """
        if not self.weights_pending:
            raise RuntimeError(
                f"cannot commit reloaded GMS V1 weights from {self._weights_state}"
            )
        try:
            self._commit_refilled_weights()
            self._donor.start()
        except Exception:  # noqa: BLE001
            common_utils.fail(
                "GMS V1 weight reload failed; terminating the worker process",
                exc_info=True,
            )
        self._weights_state = "PUBLISHED"

    def _refill_weights(self) -> bool:
        """Map the weights, filling a fresh server's from a peer first.

        Commits only after every allocation is filled and every live region
        matches its pre-suspend checksum, so no reader maps a partial fill.

        Returns:
            False when no peer served the weights and they await a reload.
        """
        self._weights.connect(RequestedLockType.RW_OR_RO)
        if self._weights.lock_type is GrantedLockType.RO:
            self._weights.remap_all_vas()
            return True
        self._weights.reallocate_all_handles()
        self._weights.remap_all_vas()
        try:
            refill.fill_from_peer(self._weights.mappings, self._device, self._refill)
        except refill.NoPeerError:
            if not self.reload_without_peer:
                raise
            logger.warning(
                "GMS V1 found no peer for device=%d; the engine reloads its weights",
                self._device,
            )
            return False
        self._commit_refilled_weights()
        return True

    def _commit_refilled_weights(self) -> None:
        refill.verify_regions(
            self._weight_spans,
            self._weight_sums,
            refill.region_checksums(self._weight_spans, self._device),
        )
        self._weights.commit()

    @contextmanager
    def _use_pool(self, domain: str, pool: object) -> Iterator[None]:
        token = self._active_domain.set(domain)
        try:
            with (
                torch.cuda.device(self._device),
                torch.cuda.use_mem_pool(pool, device=self._device),
            ):
                yield
        finally:
            self._active_domain.reset(token)

    def _destroy_weights_pool(self) -> None:
        gc.collect()
        weights_pool = self._weights_pool
        self._weights_pool = None
        del weights_pool
        gc.collect()

    def _require_weights_open(self) -> None:
        if self._weights_state != "OPEN":
            raise RuntimeError(
                f"cannot capture or publish GMS V1 weights from {self._weights_state}"
            )

    def _require_running(self) -> None:
        if self._state != "RUNNING":
            raise RuntimeError(f"cannot allocate with GMS V1 from {self._state}")

    def _fail(self) -> None:
        if self._state == "FAILED" and self._weights_state == "FAILED":
            return
        self._state = "FAILED"
        self._weights_state = "FAILED"
        self._disconnect_managers_after_failure(self._kv_cache, self._weights)

    def _malloc(self, size: int, device: int, _stream: int) -> int:
        try:
            if device != self._device:
                raise RuntimeError(
                    f"allocator callback device {device} != {self._device}"
                )
            domain = self._active_domain.get()
            if domain == _WEIGHTS:
                return self._weights.create_mapping(size)
            if domain == _KV_CACHE:
                return self._kv_cache.create_mapping(size)
            raise RuntimeError("GMS allocator callback has no active domain")
        except Exception as exc:
            self._record_allocator_failure(exc)
            raise

    def _free(self, va: int, size: int, device: int, _stream: int) -> None:
        try:
            if device != self._device:
                raise RuntimeError(
                    f"allocator callback device {device} != {self._device}"
                )
            if self._weights.owns(va):
                self._weights.destroy_mapping(va, size)
                return
            if self._kv_cache.owns(va):
                self._kv_cache.destroy_mapping(va, size)
                return
            raise RuntimeError(f"GMS allocator does not own VA 0x{va:x}")
        except Exception as exc:  # noqa: BLE001
            self._record_allocator_failure(exc)

    def _record_allocator_failure(self, failure: Exception) -> None:
        with self._allocator_failure_lock:
            if self._allocator_failure is None:
                self._allocator_failure = failure

    def _raise_if_allocator_failed(self) -> None:
        with self._allocator_failure_lock:
            failure = self._allocator_failure
        if failure is not None:
            raise RuntimeError("allocator callback failed") from failure

    @staticmethod
    def _disconnect_managers_after_failure(
        *managers: GMSClientMemoryManager | None,
    ) -> None:
        for manager in managers:
            if manager is None:
                continue
            try:
                manager.disconnect()
            except BaseException:
                logger.exception(
                    "GMS V1 disconnect failed while preserving an earlier error"
                )
