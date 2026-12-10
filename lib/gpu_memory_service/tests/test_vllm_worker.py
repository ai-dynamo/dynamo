# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from _deps import HAS_GMS, HAS_TORCH

if not HAS_GMS:
    pytest.skip("gpu_memory_service is required", allow_module_level=True)
if not HAS_TORCH:
    pytest.skip("torch is required", allow_module_level=True)
pytest.importorskip("vllm")

from gpu_memory_service.common.locks import GrantedLockType  # noqa: E402
from gpu_memory_service.integrations.vllm import patches as gms_patches  # noqa: E402
from gpu_memory_service.integrations.vllm import worker as gms_worker  # noqa: E402
from gpu_memory_service.v1.integrations.vllm import (  # noqa: E402
    backend as gms_v1_backend,
)
from gpu_memory_service.v1.integrations.vllm import (  # noqa: E402
    worker as gms_v1_worker,
)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
]


def test_init_device_forwards_ro_connect_timeout(monkeypatch, tmp_path):
    manager_factory = Mock()
    monkeypatch.setattr(
        gms_worker, "get_or_create_gms_client_memory_manager", manager_factory
    )
    monkeypatch.setattr(gms_worker, "_get_dp_adjusted_local_rank", lambda *_: 0)
    monkeypatch.setattr(
        gms_worker, "get_vmm_device_type", lambda: SimpleNamespace(value="cuda")
    )
    monkeypatch.setattr(
        gms_worker, "get_socket_path", lambda *_: str(tmp_path / "weights.sock")
    )
    monkeypatch.setattr(
        "vllm.platforms.current_platform",
        SimpleNamespace(set_device=lambda _: None),
    )
    monkeypatch.setattr(gms_worker._BaseWorker, "init_device", lambda _: None)

    worker = gms_worker.GMSWorker.__new__(gms_worker.GMSWorker)
    worker.local_rank = 0
    worker.parallel_config = None
    worker.vllm_config = SimpleNamespace(
        load_config=SimpleNamespace(
            model_loader_extra_config={
                "gms_read_only": True,
                "gms_ro_connect_timeout_ms": 4200,
            }
        )
    )

    worker.init_device()

    assert manager_factory.call_args.kwargs["timeout_ms"] == 4200


def test_v1_worker_uses_upstream_sleep_backend_accessor(monkeypatch):
    monkeypatch.setattr(gms_v1_worker.Worker, "init_device", lambda _: None)
    backend = Mock()
    worker = gms_v1_worker.GMSV1Worker.__new__(gms_v1_worker.GMSV1Worker)
    worker._sleep_mode_backend = backend
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enable_sleep_mode=True)
    )
    worker.model_runner = SimpleNamespace(get_model=Mock())

    worker.init_device()

    assert (
        worker.vllm_config.model_config.sleep_mode_backend == gms_v1_worker.BACKEND_NAME
    )
    assert (
        worker._maybe_get_memory_pool_context("weights")
        is backend.capture_weights.return_value
    )
    backend.capture_weights.assert_called_once_with(worker.model_runner.get_model)
    assert (
        worker._maybe_get_memory_pool_context("kv_cache")
        is backend.capture_kv_cache.return_value
    )


@pytest.mark.skipif(
    not hasattr(gms_v1_worker.Worker, "disable_extensible_kv_cache"),
    reason="this vLLM has no deferred free-memory check",
)
def test_v1_worker_measures_startup_memory_after_taking_the_weights_lock(
    monkeypatch,
):
    import torch
    from vllm.device_allocator.sleep_mode_backend import SleepModeBackendFactory
    from vllm.utils import mem_utils

    gib = 2**30
    total = 268 * gib
    # A previous engine's committed weights are still on the GPU.
    gpu = SimpleNamespace(free=61 * gib)
    monkeypatch.setattr(
        mem_utils, "device_memory_info", lambda _device: (gpu.free, total)
    )
    monkeypatch.setattr(torch.accelerator, "memory_stats", lambda _device: {})
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda _device: 0)
    # The V0 worker module imported above patches MemorySnapshot.measure for
    # the whole process; as a writer it adds nothing.
    monkeypatch.setattr(
        gms_patches,
        "get_gms_client_memory_manager",
        lambda _tag: SimpleNamespace(granted_lock_type=GrantedLockType.RW),
    )

    def take_write_lock(_model_config):
        # The server clears the previous epoch when it admits this writer.
        gpu.free = 263 * gib
        return Mock()

    def vllm_init_device(worker):
        # vLLM's order: the startup snapshot, then the first pool context.
        worker.init_snapshot = mem_utils.MemorySnapshot(device="cuda:0")
        worker._maybe_get_memory_pool_context("runtime")

    monkeypatch.setattr(SleepModeBackendFactory, "create_backend", take_write_lock)
    monkeypatch.setattr(gms_v1_worker.Worker, "init_device", vllm_init_device)
    monkeypatch.setattr(gms_v1_worker.Worker, "_maybe_get_memory_pool_context", Mock())
    worker = gms_v1_worker.GMSV1Worker.__new__(gms_v1_worker.GMSV1Worker)
    worker._sleep_mode_backend = None
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enable_sleep_mode=True)
    )
    worker.cache_config = SimpleNamespace(
        enable_extensible_kv_cache=True, resolved_gpu_memory_utilization=0.95
    )
    worker._external_weight_charges = SimpleNamespace(fallback_bytes=0, current_bytes=0)

    # A handler on the worker's own logger sees the record whether or not an
    # ancestor logger propagates.
    records = []
    handler = logging.Handler(level=logging.INFO)
    handler.emit = records.append
    worker_logger = logging.getLogger(gms_v1_worker.__name__)
    level = worker_logger.level
    worker_logger.addHandler(handler)
    worker_logger.setLevel(logging.INFO)
    try:
        worker.init_device()
    finally:
        worker_logger.setLevel(level)
        worker_logger.removeHandler(handler)
    # vLLM runs its free-memory check here, against the startup snapshot.
    worker.disable_extensible_kv_cache()

    assert worker.init_snapshot.free_memory == 263 * gib
    assert worker.requested_memory <= worker.init_snapshot.free_memory
    assert [(record.levelname, record.getMessage()) for record in records] == [
        (
            "WARNING",
            "GMS V1 re-measured vLLM's startup memory after taking the weights "
            f"lock: free_before={61 * gib} free_after={263 * gib}",
        )
    ]


def test_v1_backend_accepts_level_1_suspend():
    backend = gms_v1_backend.GMSV1SleepModeBackend.__new__(
        gms_v1_backend.GMSV1SleepModeBackend
    )
    backend._client = Mock()

    # vLLM 0.34 passes the storage a weight update rewrites: none at level 1.
    backend.suspend(set())

    backend._client.suspend.assert_called_once_with()
    with pytest.raises(ValueError):
        backend.suspend({0})
