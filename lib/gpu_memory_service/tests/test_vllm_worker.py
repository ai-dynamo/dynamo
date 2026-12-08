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


@pytest.fixture
def bare_gms_logger(monkeypatch):
    """Clear the GMS logger's handlers, restoring them afterwards."""
    gms = logging.getLogger("gpu_memory_service")
    monkeypatch.setattr(gms, "handlers", [])
    monkeypatch.setattr(gms, "propagate", True)
    monkeypatch.setattr(gms, "level", logging.NOTSET)
    return gms


def test_gms_logs_go_through_vllm_handlers_in_a_rank_process(
    bare_gms_logger, monkeypatch
):
    # pytest's own log capture adds root handlers for the test call.
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    handler = logging.NullHandler()
    monkeypatch.setattr(logging.getLogger("vllm"), "handlers", [handler])
    monkeypatch.setattr(logging.getLogger("vllm"), "level", logging.INFO)
    gms_v1_worker.route_gms_logs_to_vllm()
    assert bare_gms_logger.handlers == [handler]
    assert bare_gms_logger.level == logging.INFO
    assert bare_gms_logger.propagate is False


def test_gms_logs_keep_a_configured_root(bare_gms_logger, monkeypatch):
    monkeypatch.setattr(logging.getLogger(), "handlers", [logging.NullHandler()])
    gms_v1_worker.route_gms_logs_to_vllm()
    assert bare_gms_logger.handlers == []
    assert bare_gms_logger.propagate is True


def test_init_device_routes_gms_logs_first(monkeypatch):
    route = Mock()
    monkeypatch.setattr(gms_v1_worker, "route_gms_logs_to_vllm", route)
    worker = object.__new__(gms_v1_worker.GMSV1Worker)
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enable_sleep_mode=False)
    )
    with pytest.raises(RuntimeError, match="sleep mode"):
        worker.init_device()
    route.assert_called_once_with()
