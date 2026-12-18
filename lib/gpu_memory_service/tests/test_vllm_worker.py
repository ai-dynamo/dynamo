# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from _deps import HAS_GMS, HAS_TORCH

if not HAS_GMS:
    pytest.skip("gpu_memory_service is required", allow_module_level=True)
if not HAS_TORCH:
    pytest.skip("torch is required", allow_module_level=True)
# A bare "vllm" import can resolve to dynamo.vllm when components/src/dynamo is on
# sys.path, so guard on the module this file imports.
pytest.importorskip("vllm.v1.worker.gpu.spec_decode.speculator_config")

from gpu_memory_service.integrations.vllm import worker as gms_worker  # noqa: E402
from gpu_memory_service.integrations.vllm.model_loader import (  # noqa: E402
    check_gms_supported,
)
from gpu_memory_service.v1.integrations.vllm import (  # noqa: E402
    backend as gms_v1_backend,
)
from gpu_memory_service.v1.integrations.vllm import (  # noqa: E402
    worker as gms_v1_worker,
)
from vllm.config import SpeculativeConfig  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.speculator_config import (  # noqa: E402
    SpeculatorConfig,
    register_speculative_method,
)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
]


def _patch_init_device(monkeypatch, tmp_path):
    """Stub out the device and GMS calls of `GMSWorker.init_device`."""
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
    set_device = Mock()
    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(set_device=set_device)
    )
    monkeypatch.setattr(gms_worker._BaseWorker, "init_device", lambda _: None)
    return manager_factory, set_device


def _gms_worker(enable_eplb=False):
    worker = gms_worker.GMSWorker.__new__(gms_worker.GMSWorker)
    worker.local_rank = 0
    worker.parallel_config = None
    worker.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_eplb=enable_eplb),
        speculative_config=None,
        load_config=SimpleNamespace(
            model_loader_extra_config={
                "gms_read_only": True,
                "gms_ro_connect_timeout_ms": 4200,
            }
        ),
    )
    return worker


def test_init_device_forwards_ro_connect_timeout(monkeypatch, tmp_path):
    manager_factory, _ = _patch_init_device(monkeypatch, tmp_path)

    _gms_worker().init_device()

    assert manager_factory.call_args.kwargs["timeout_ms"] == 4200


def test_init_device_refuses_unsupported_config_before_connecting(
    monkeypatch, tmp_path
):
    # A read-only connect waits for a published layout, so the refusal must
    # come before it, not only in the loader.
    manager_factory, set_device = _patch_init_device(monkeypatch, tmp_path)

    with pytest.raises(RuntimeError, match="EPLB"):
        _gms_worker(enable_eplb=True).init_device()

    manager_factory.assert_not_called()
    set_device.assert_not_called()


class _DraftFreeSpeculatorConfig(SpeculatorConfig):
    """A custom speculator based on no built-in one, loading no draft model."""

    speculator_class = "gms_tests.DraftFreeSpeculator"


@pytest.mark.parametrize("method", ["gms_test_draft_free", "ngram", "suffix"])
def test_draft_free_speculation_set_up_by_vllm_is_supported(method):
    # vLLM's own setup of the speculative config, on a stand-in target model:
    # a draft-free custom speculator gets method=None and custom_method set.
    register_speculative_method("gms_test_draft_free", _DraftFreeSpeculatorConfig)
    speculative = SpeculativeConfig(
        method=method,
        num_speculative_tokens=2,
        target_model_config=SimpleNamespace(
            verify_with_parallel_config=lambda *_args, **_kwargs: None
        ),
        target_parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )

    check_gms_supported(
        SimpleNamespace(
            parallel_config=SimpleNamespace(enable_eplb=False),
            speculative_config=speculative,
        )
    )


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
