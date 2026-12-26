# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline, network-free coverage of Dynamo replay against the pinned AISimulate release."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys

import pytest

from dynamo.runtime import DistributedRuntime

from .replay_utils import _canonical_report

pytestmark = [
    pytest.mark.aiconfigurator,
    pytest.mark.gpu_0,
    pytest.mark.integration,
    pytest.mark.mocker,
    pytest.mark.pre_merge,
]

AIS_MODEL = "Qwen/Qwen3-32B"
AIS_SYSTEM = "h200_sxm"
AIS_BACKEND_VERSION = "current"


@pytest.fixture(autouse=True)
def _offline_ais(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")


def _engine_args(worker_type: str | None = None):
    from dynamo.mocker.config import normalize_mocker_config

    return normalize_mocker_config(
        {
            "engine": {
                "backend": "vllm",
                "worker_type": worker_type or "aggregated",
                "block_size": 64,
                "max_num_batched_tokens": 4096,
                "max_num_seqs": 128,
                "timing_model": {
                    "type": "external",
                    "provider": "ais",
                    "config": {
                        "model": AIS_MODEL,
                        "system": AIS_SYSTEM,
                        "backend": "vllm",
                        "backend_version": AIS_BACKEND_VERSION,
                        "worker_type": worker_type or "aggregated",
                    },
                },
            }
        }
    )


@pytest.mark.timeout(60)
def test_ais_perf_config_does_not_require_component_distribution(monkeypatch, tmp_path):
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path))
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys

class RuntimeOnly:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "dynamo.common" or fullname.startswith("dynamo.common."):
            raise ModuleNotFoundError(fullname)

sys.meta_path.insert(0, RuntimeOnly())
from dynamo.llm import AisPerfConfig

config = AisPerfConfig(config={
    "model": "test-model", "system": "test-system", "backend": "vllm",
    "worker_type": "prefill", "systems_paths": ["default"],
})
assert config.to_dict()["systems_paths"] == ["default"]
""",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_real_ais_memory_estimates_gpu_blocks() -> None:
    from aisim_core.sdk.memory import estimate_num_gpu_blocks

    blocks = estimate_num_gpu_blocks(
        model_path=AIS_MODEL,
        system=AIS_SYSTEM,
        backend="vllm",
        backend_version=AIS_BACKEND_VERSION,
        tp_size=1,
        scheduler_block_size=64,
        max_num_tokens=4096,
        max_batch_size=128,
        memory_fraction_kind="of_total",
        memory_fraction_value=0.9,
    )
    assert blocks > 0


def test_default_ais_capacity_uses_queryable_version() -> None:
    args = _engine_args()
    assert args["engine"]["num_gpu_blocks"] > 0
    assert args["engine"]["timing_model"]["config"]["backend_version"] == "current"


def test_aggregated_replay_uses_native_ais_engine() -> None:
    from aisim_core.sdk.engine import compile_engine

    from dynamo.replay import run_synthetic_trace_replay

    assert callable(compile_engine)
    report = run_synthetic_trace_replay(
        128,
        8,
        2,
        extra_engine_args=_engine_args(),
        replay_concurrency=1,
        replay_mode="offline",
    )
    report = report.summary
    assert report["num_requests"] == 2
    assert report["mean_ttft_ms"] > 0.0
    assert report["mean_tpot_ms"] > 0.0


def test_repeated_replays_return_equal_results() -> None:
    from dynamo.replay import run_synthetic_trace_replay

    def replay(tensor_parallel: int) -> dict:
        args = _engine_args()
        args["tensor_parallel_size"] = tensor_parallel
        args["engine"]["timing_model"]["config"]["tp"] = tensor_parallel
        return _canonical_report(
            run_synthetic_trace_replay(
                128,
                8,
                2,
                extra_engine_args=args,
                replay_concurrency=1,
                replay_mode="offline",
            )
        )

    first = replay(1)
    # A replay with another model in between must not change what the first config returns.
    assert replay(2)["mean_tpot_ms"] != first["mean_tpot_ms"]
    assert replay(1) == first


def test_disaggregated_replay_uses_native_ais_engine() -> None:
    from dynamo.replay import run_synthetic_trace_replay

    report = run_synthetic_trace_replay(
        128,
        8,
        2,
        prefill_engine_args=_engine_args("prefill"),
        decode_engine_args=_engine_args("decode"),
        num_prefill_workers=1,
        num_decode_workers=1,
        replay_concurrency=1,
        replay_mode="offline",
    )
    report = report.summary
    assert report["num_requests"] == 2
    assert report["mean_ttft_ms"] > 0.0
    assert report["mean_tpot_ms"] > 0.0


@pytest.mark.parametrize(
    "input_kind,policy",
    [("mapping", "off"), ("json", "balanced"), ("external_json", None)],
)
@pytest.mark.parametrize(
    "roots", [["default"], ["default", "custom"], ["custom", "default"]]
)
def test_canonical_python_presets_survive_mocker_round_trip_and_replay(
    input_kind, policy, roots, tmp_path
) -> None:
    from aisim_core.sdk import ForwardPassPerfModelConfig

    from dynamo._core import AisPerfConfig, run_mocker_synthetic_trace_replay
    from dynamo.mocker.config import normalize_mocker_config

    # Load packaged model metadata/performance tables only, without model weights.
    payload = {
        "model": AIS_MODEL,
        "system": AIS_SYSTEM,
        "backend": "vllm",
        "worker_type": "aggregated",
        "estimation_mode": "op_level",
        "transfer_policy": policy,
        "systems_paths": [
            str(tmp_path) if root == "custom" else root for root in roots
        ],
    }
    expected = ForwardPassPerfModelConfig(**{**payload, "systems_paths": []}).to_dict(
        resolve_systems_paths=False
    )
    expected["systems_paths"] = payload["systems_paths"]
    assert AisPerfConfig(payload).to_dict() == expected
    expected_launch = ForwardPassPerfModelConfig(**payload).to_dict()
    expected_launch["systems_paths"] = list(expected_launch["systems_paths"])
    raw = {
        "engine": {
            "num_gpu_blocks": 1000,
            "timing_model": {
                "type": "external",
                "provider": "aic" if input_kind == "external_json" else "ais",
                "config": payload,
            },
        }
    }
    args = normalize_mocker_config(raw if input_kind == "mapping" else json.dumps(raw))
    assert args["engine"]["timing_model"]["config"] == expected_launch
    args["engine"]["num_gpu_blocks"] = 1001
    restored = normalize_mocker_config(json.dumps(args))
    assert restored["engine"]["timing_model"]["config"] == expected_launch
    assert restored["engine"]["num_gpu_blocks"] == 1001
    report = run_mocker_synthetic_trace_replay(
        128, 2, 1, extra_engine_args=restored, replay_concurrency=1
    ).summary
    assert report["num_requests"] == 1
    assert report["mean_ttft_ms"] > 0
    assert report["mean_tpot_ms"] > 0


@pytest.mark.parametrize("normalize_first", [False, True])
def test_explicit_default_replay_ignores_environment_override(
    monkeypatch, tmp_path, normalize_first
) -> None:
    from aisim_core.sdk import ForwardPassPerfModelConfig

    from dynamo._core import run_mocker_synthetic_trace_replay
    from dynamo.mocker.config import normalize_mocker_config

    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    payload = {
        "model": AIS_MODEL,
        "system": AIS_SYSTEM,
        "backend": "vllm",
        "backend_version": AIS_BACKEND_VERSION,
        "worker_type": "aggregated",
        "estimation_mode": "op_level",
        "systems_paths": ["default"],
    }
    expected_roots = ForwardPassPerfModelConfig(**payload).to_dict()["systems_paths"]
    raw = {
        "engine": {
            "num_gpu_blocks": 1000,
            "timing_model": {"type": "external", "provider": "ais", "config": payload},
        }
    }
    baseline = run_mocker_synthetic_trace_replay(
        128, 2, 1, extra_engine_args=raw, replay_concurrency=1
    ).summary
    empty_root = tmp_path / "empty-environment-root"
    empty_root.mkdir()
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(empty_root))
    normalized = normalize_mocker_config(raw)
    assert normalized["engine"]["timing_model"]["config"]["systems_paths"] == list(
        expected_roots
    )
    report = run_mocker_synthetic_trace_replay(
        128,
        2,
        1,
        extra_engine_args=normalized if normalize_first else raw,
        replay_concurrency=1,
    ).summary
    assert report["num_requests"] == 1
    assert report["mean_ttft_ms"] == baseline["mean_ttft_ms"]
    assert report["mean_tpot_ms"] == baseline["mean_tpot_ms"]
    assert report["mean_tpot_ms"] > 0


@pytest.fixture
def mixed_root_replay(monkeypatch):
    from aisim_core.data.default_systems import default_systems_path
    from aisim_core.sdk import perf_database

    for name in (
        "AICONFIGURATOR_SYSTEMS_PATH",
        "AISIM_DATASET",
        "AISIM_DATA_LOCAL",
        "AISIM_DATA_CATEGORIES",
        "AISIM_DATA_CONFIGURATION",
        "AISIM_OP_LATENCY_DATASET",
        "AISIM_OP_LATENCY_LOCAL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    valid_local_root = default_systems_path()
    previous = perf_database.explicit_systems_paths()
    try:
        perf_database.restore_systems_paths(None)
        payload = {
            "model": AIS_MODEL,
            "system": AIS_SYSTEM,
            "backend": "vllm",
            "backend_version": AIS_BACKEND_VERSION,
            "worker_type": "aggregated",
            "estimation_mode": "op_level",
            "fallback_policy": "deny",
            "systems_paths": ["default", valid_local_root],
        }
        raw = {
            "engine": {
                "num_gpu_blocks": 1000,
                "timing_model": {
                    "type": "external",
                    "provider": "ais",
                    "config": payload,
                },
            }
        }
        yield raw, valid_local_root
    finally:
        perf_database.restore_systems_paths(previous)


@pytest.mark.timeout(30)
def test_native_replay_loads_full_pin_before_default(
    mixed_root_replay, monkeypatch, tmp_path
) -> None:
    from aisim_core.data.default_systems import op_latency_pin
    from aisim_core.data.ensure import MissingDataError
    from aisim_core.data.fetch import Cache

    from dynamo._core import run_mocker_synthetic_trace_replay
    from dynamo.mocker.config import normalize_mocker_config

    raw, local_root = mixed_root_replay
    # Use the dataset behind the warm default, not the composed systems directory.
    dataset = Cache().commit_root(*op_latency_pin())
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(tmp_path / "missing"))
    with pytest.raises(MissingDataError):
        normalize_mocker_config(raw)

    monkeypatch.setenv("AISIM_DATA_LOCAL", str(dataset))
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "empty-cache"))
    normalized = normalize_mocker_config(raw)
    config = normalized["engine"]["timing_model"]["config"]
    (selected,) = config["systems_paths"]
    assert selected not in ("default", local_root)
    assert config["backend_version"] not in (None, AIS_BACKEND_VERSION)
    report = run_mocker_synthetic_trace_replay(
        128, 2, 1, extra_engine_args=raw, replay_concurrency=1
    ).summary
    assert report["num_requests"] == 1
    assert report["mean_tpot_ms"] > 0


@pytest.mark.timeout(30)
def test_native_replay_verifies_pinned_dataset_once(
    mixed_root_replay, monkeypatch
) -> None:
    from aisim_core.data import ensure
    from aisim_core.data.default_systems import op_latency_pin
    from aisim_core.data.fetch import Cache

    from dynamo._core import run_mocker_synthetic_trace_replay
    from dynamo.mocker.config import normalize_mocker_config

    raw, _ = mixed_root_replay
    # Leave capacity to automatic estimation so all three consumers run.
    del raw["engine"]["num_gpu_blocks"]
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(Cache().commit_root(*op_latency_pin())))
    calls = []
    original = ensure.ensure_data

    def counting_ensure_data(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(ensure, "ensure_data", counting_ensure_data)

    normalize_mocker_config(raw)
    assert len(calls) == 1
    calls.clear()
    report = run_mocker_synthetic_trace_replay(
        128, 2, 1, extra_engine_args=raw, replay_concurrency=1
    ).summary
    assert report["num_requests"] == 1
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("pin_env", "pin_value"),
    [
        ("AISIM_DATA_LOCAL", "missing"),
        (
            "AISIM_DATASET",
            "ai-dynamo/aisim-data@03b404cad4ff213c7474aaa78838c178cf1bbe4a",
        ),
        ("AISIM_OP_LATENCY_LOCAL", "missing"),
        (
            "AISIM_OP_LATENCY_DATASET",
            "ai-dynamo/aisim-data@03b404cad4ff213c7474aaa78838c178cf1bbe4a",
        ),
    ],
)
def test_explicit_dataset_pin_fails_native_replay_instead_of_falling_back(
    mixed_root_replay, monkeypatch, tmp_path, pin_env, pin_value
) -> None:
    from aisim_core.data.ensure import MissingDataError

    from dynamo._core import (
        AisPerfConfig,
        KvRouterConfig,
        run_mocker_synthetic_trace_replay,
    )
    from dynamo.mocker.config import normalize_mocker_config

    raw, valid_local_root = mixed_root_replay
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "empty-cache"))
    router_kwargs = {
        "router_mode": "kv_router",
        "router_config": KvRouterConfig(router_prefill_load_model="ais"),
        "ais_perf_config": AisPerfConfig(raw["engine"]["timing_model"]["config"]),
    }

    normalized = normalize_mocker_config(raw)
    assert normalized["engine"]["timing_model"]["config"]["systems_paths"] == [
        valid_local_root
    ]
    report = run_mocker_synthetic_trace_replay(
        128, 2, 1, extra_engine_args=raw, replay_concurrency=1, **router_kwargs
    ).summary
    assert report["num_requests"] == 1
    assert report["mean_tpot_ms"] > 0

    value = str(tmp_path / "missing-dataset") if pin_value == "missing" else pin_value
    monkeypatch.setenv(pin_env, value)

    with pytest.raises(MissingDataError):
        normalize_mocker_config(raw)
    with pytest.raises(MissingDataError):
        run_mocker_synthetic_trace_replay(
            128, 2, 1, extra_engine_args=raw, replay_concurrency=1
        )
    # Use the non-AIS default engine so only the router can raise the pin error.
    with pytest.raises(MissingDataError):
        run_mocker_synthetic_trace_replay(
            128, 2, 1, replay_concurrency=1, **router_kwargs
        )


@pytest.mark.asyncio
@pytest.mark.forked
@pytest.mark.timeout(30)
@pytest.mark.parametrize("num_gpu_blocks", [None, 1000])
async def test_live_mocker_file_normalizes_canonical_python_presets(
    tmp_path, num_gpu_blocks
) -> None:
    from dynamo._core import EngineType, EntrypointArgs, make_engine
    from dynamo.mocker.config import normalize_mocker_config

    payload = {
        "engine": {
            "timing_model": {
                "type": "external",
                "provider": "ais",
                "config": {
                    "model": AIS_MODEL,
                    "system": AIS_SYSTEM,
                    "backend": "vllm",
                    "worker_type": "aggregated",
                    "estimation_mode": "op_level",
                    "transfer_policy": "balanced",
                    "systems_paths": ["default"],
                },
            }
        }
    }
    if num_gpu_blocks is not None:
        payload["engine"]["num_gpu_blocks"] = num_gpu_blocks
    path = tmp_path / "mocker.json"
    path.write_text(json.dumps(payload))
    parsed = normalize_mocker_config(path.read_text())
    assert parsed["engine"]["num_gpu_blocks"] > 0
    if num_gpu_blocks is not None:
        assert parsed["engine"]["num_gpu_blocks"] == num_gpu_blocks
    runtime = DistributedRuntime(
        asyncio.get_running_loop(), "mem", "tcp", event_plane="zmq"
    )
    try:
        engine = await make_engine(
            runtime,
            EntrypointArgs(
                engine_type=EngineType.Mocker,
                model_name="ais-file-config-test",
                extra_engine_args=str(path),
            ),
        )
        assert engine is not None
    finally:
        runtime.shutdown()
