# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
from contextlib import contextmanager
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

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


@pytest.fixture
def v1_worker(monkeypatch):
    monkeypatch.setattr(gms_v1_worker.Worker, "init_device", lambda _: None)
    worker = gms_v1_worker.GMSV1Worker.__new__(gms_v1_worker.GMSV1Worker)
    worker._sleep_mode_backend = Mock()
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enable_sleep_mode=True)
    )
    worker.model_runner = SimpleNamespace(get_model=Mock())
    return worker


def test_v1_worker_uses_upstream_sleep_backend_accessor(v1_worker):
    worker = v1_worker
    backend = worker._sleep_mode_backend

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


@contextmanager
def _rank_logging():
    # Isolate the rank from pytest's root handlers and the legacy worker's
    # import-time logging setup.
    root = logging.RootLogger(logging.WARNING)
    with (
        patch.object(logging, "root", root),
        patch.object(logging.Logger, "manager", logging.Manager(root)),
    ):
        yield logging.getLogger("vllm"), logging.getLogger("gpu_memory_service")


def test_v1_worker_routes_rank_logs_once(v1_worker, monkeypatch, capsys):
    monkeypatch.delenv("DYN_GMS_VLLM_LOG_LEVEL", raising=False)
    with _rank_logging() as (vllm, gms):
        output = StringIO()
        handler = logging.StreamHandler(output)
        handler.setFormatter(logging.Formatter("[TP1] %(levelname)s %(message)s"))
        vllm.addHandler(handler)
        vllm.setLevel(logging.INFO)
        client = logging.getLogger("gpu_memory_service.v1.client.mempool")

        v1_worker.init_device()
        client.info("weights committed")
        v1_worker.init_device()
        client.warning("resume failed")

        assert output.getvalue().splitlines() == [
            "[TP1] INFO weights committed",
            "[TP1] WARNING resume failed",
        ]
        assert capsys.readouterr().err == ""
        assert gms.handlers == [handler]
        assert not gms.propagate


@pytest.mark.parametrize(
    "configured", [(), ("root", "vllm"), ("gpu_memory_service", "vllm")]
)
def test_v1_worker_preserves_logging(v1_worker, configured):
    with _rank_logging() as (_, gms):
        for name in configured:
            logging.getLogger(name).addHandler(logging.NullHandler())
        handlers = gms.handlers.copy()

        v1_worker.init_device()

        assert gms.handlers == handlers
        assert gms.level == logging.NOTSET
        assert gms.propagate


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
