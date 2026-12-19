# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from _deps import HAS_GMS, HAS_TORCH

if not HAS_GMS:
    pytest.skip("gpu_memory_service is required", allow_module_level=True)
if not HAS_TORCH:
    pytest.skip("torch is required", allow_module_level=True)
pytest.importorskip("vllm.engine.arg_utils")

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


@pytest.fixture
def start_worker(monkeypatch, tmp_path):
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

    def start(extra_config=None, *, grant=gms_worker.GrantedLockType.RO):
        manager_factory.return_value.granted_lock_type = grant
        worker = gms_worker.GMSWorker.__new__(gms_worker.GMSWorker)
        worker.local_rank = 0
        worker.parallel_config = None
        worker.vllm_config = SimpleNamespace(
            load_config=SimpleNamespace(model_loader_extra_config=extra_config or {})
        )
        worker.init_device()
        return manager_factory

    return start


def test_init_device_forwards_ro_connect_timeout(start_worker):
    manager_factory = start_worker(
        {"gms_read_only": True, "gms_ro_connect_timeout_ms": 4200}
    )

    assert manager_factory.call_args.kwargs["timeout_ms"] == 4200


def test_graph_archive_requires_granted_read_only_weights(start_worker):
    start_worker({"gms_graph_archive": True})
    with pytest.raises(RuntimeError, match="read-only weight attach"):
        start_worker({"gms_graph_archive": True}, grant=gms_worker.GrantedLockType.RW)


def test_scratch_kv_reports_budget_to_graph_persistence(monkeypatch):
    """The custom GMS profiler must map graph memory before the first replay."""
    worker = gms_worker.GMSWorker.__new__(gms_worker.GMSWorker)
    worker.gms_graph_archive = True
    worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=None)
    worker.model_runner = Mock()
    worker.model_runner.profile_cudagraph_memory.return_value = 0
    worker.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=None)
    )
    worker.requested_memory = 64 << 30
    device = Mock()
    device.max_memory_allocated.return_value = 1 << 30
    monkeypatch.setattr(gms_worker, "torch_device", lambda: device)
    monkeypatch.setattr(gms_worker, "get_imported_weights_bytes", lambda: 1 << 30)
    monkeypatch.setattr(gms_worker, "has_pending_gms_write", lambda: False)
    monkeypatch.setattr(gms_worker, "is_scratch_kv_enabled", lambda: True)
    persistence = Mock()
    persistence.record_kv_budget.return_value = 16 << 30
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.worker.gpu.cudagraph_persistence",
        SimpleNamespace(get_cuda_graph_persistence=lambda: persistence),
    )
    restored = worker._determine_available_memory_before_gms_publish()
    persistence.record_kv_budget.assert_called_once_with(
        worker.available_kv_cache_memory_bytes
    )
    assert restored == 16 << 30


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
