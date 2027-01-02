# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import pickle
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

try:
    from dynamo.llm import KvRouterConfig
    from dynamo.mocker.config import normalize_mocker_config
except ImportError:
    pytest.skip("dynamo mocker bindings not available", allow_module_level=True)
from dynamo.profiler.utils import replay_optimize
from dynamo.profiler.utils.replay_optimize import (
    DenseAggReplayState,
    DenseReplayState,
    EngineSpec,
    HardwareSpec,
    ReplayObjective,
    ReplayOptimizeSpec,
    RouterSpec,
    SLASpec,
    WorkloadSpec,
    compare_agg_and_disagg_with_replay,
    optimize_dense_agg_with_replay,
    optimize_dense_disagg_with_replay,
)
from dynamo.profiler.utils.replay_optimize.example import _engine_args
from dynamo.replay import ReplayReport

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.parallel,
]

_AIS_MODEL = "Qwen/Qwen3-32B"
_AIS_SYSTEM = "h200_sxm"


def _base_prefill_args() -> dict[str, Any]:
    return {
        "engine": {
            "num_gpu_blocks": 128,
            "block_size": 64,
            "max_num_seqs": 16,
            "max_num_batched_tokens": 4096,
            "enable_prefix_caching": True,
            "enable_chunked_prefill": False,
            "worker_type": "prefill",
            "backend": "vllm",
        }
    }


def _base_decode_args() -> dict[str, Any]:
    return {
        "engine": {
            "num_gpu_blocks": 192,
            "block_size": 64,
            "max_num_seqs": 32,
            "max_num_batched_tokens": 4096,
            "enable_prefix_caching": True,
            "enable_chunked_prefill": False,
            "worker_type": "decode",
            "backend": "vllm",
        }
    }


def _base_agg_args() -> dict[str, Any]:
    return {
        "engine": {
            "num_gpu_blocks": 160,
            "block_size": 64,
            "max_num_seqs": 24,
            "max_num_batched_tokens": 4096,
            "enable_prefix_caching": True,
            "enable_chunked_prefill": False,
            "worker_type": "aggregated",
            "backend": "vllm",
        }
    }


def _write_trace(tmp_path: Path) -> Path:
    trace_path = tmp_path / "optimizer_trace.jsonl"
    records = [
        {
            "timestamp": 1000.0,
            "input_length": 32,
            "output_length": 8,
            "hash_ids": [1, 2, 3, 4],
        },
        {
            "timestamp": 1001.0,
            "input_length": 48,
            "output_length": 6,
            "hash_ids": [1, 2, 3, 5],
        },
    ]
    trace_path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )
    return trace_path


def _synthetic_workload(
    *,
    isl: int = 64,
    osl: int = 32,
    request_count: int = 8,
    concurrency: float = 4,
    **extras: Any,
) -> WorkloadSpec:
    return WorkloadSpec(
        isl=isl,
        osl=osl,
        requestCount=request_count,
        concurrency=concurrency,
        **extras,
    )


def _trace_workload(trace_file: Path, speedup: float = 100.0) -> WorkloadSpec:
    return WorkloadSpec(traceFile=str(trace_file), arrivalSpeedupRatio=speedup)


def _applied_compute_agentic_trace_workload(
    trace_file: Path,
    *,
    concurrency: int = 8,
    shared_prefix_ratio: float = 0.5,
    num_prefix_groups: int = 1,
) -> WorkloadSpec:
    return WorkloadSpec(
        traceFile=str(trace_file),
        traceFormat="applied_compute_agentic",
        traceReplayConcurrency=concurrency,
        traceSharedPrefixRatio=shared_prefix_ratio,
        traceNumPrefixGroups=num_prefix_groups,
    )


def _sla(**bounds: float) -> SLASpec:
    """Build an SLASpec from keyword bounds.

    Accepts the legacy `mean_e2e_latency_ms`, `mean_ttft_ms`, `mean_tpot_ms`,
    etc. names for test readability; maps to camelCase DGDR field names.
    """
    translate = {
        "mean_ttft_ms": "ttft",
        "mean_tpot_ms": "itl",
        "mean_e2e_latency_ms": "e2eLatency",
        "p95_ttft_ms": "p95Ttft",
        "p95_tpot_ms": "p95Itl",
        "p95_e2e_latency_ms": "p95E2eLatency",
    }
    return SLASpec(**{translate.get(k, k): v for k, v in bounds.items()})


def test_applied_compute_agentic_trace_workload_requires_trace_replay_concurrency(
    tmp_path,
) -> None:
    trace_path = _write_trace(tmp_path)
    with pytest.raises(ValueError, match="traceReplayConcurrency"):
        WorkloadSpec(
            traceFile=str(trace_path),
            traceFormat="applied_compute_agentic",
        )


def test_applied_compute_agentic_trace_workload_rejects_shared_prefix_ratio_without_groups(
    tmp_path,
) -> None:
    trace_path = _write_trace(tmp_path)
    with pytest.raises(ValueError, match="traceNumPrefixGroups"):
        WorkloadSpec(
            traceFile=str(trace_path),
            traceFormat="applied_compute_agentic",
            traceReplayConcurrency=8,
            traceSharedPrefixRatio=0.5,
            traceNumPrefixGroups=0,
        )


def test_run_replay_for_state_passes_applied_compute_agentic_trace_knobs(
    tmp_path, monkeypatch
) -> None:
    trace_path = _write_trace(tmp_path)
    workload = _applied_compute_agentic_trace_workload(trace_path, concurrency=9)
    captured: dict[str, Any] = {}

    def fake_run_trace_replay(trace_file, **kwargs):
        captured["trace_file"] = trace_file
        captured["kwargs"] = kwargs
        return ReplayReport(
            summary={"output_throughput_tok_s": 1.0},
            per_request=None,
            coverage={},
            planner=None,
        )

    monkeypatch.setattr(
        "dynamo.profiler.utils.replay_optimize.evaluate.run_trace_replay",
        fake_run_trace_replay,
    )

    replay_optimize.evaluate._run_replay_for_state(
        state=DenseReplayState(1, 1, 1, 1, 0.5),
        workload=workload,
        prefill_engine_args=normalize_mocker_config(json.dumps(_base_prefill_args())),
        decode_engine_args=normalize_mocker_config(json.dumps(_base_decode_args())),
        router_config=KvRouterConfig(),
    )

    assert Path(captured["trace_file"]) == trace_path
    assert captured["kwargs"]["replay_concurrency"] == 9
    assert captured["kwargs"]["trace_format"] == "applied_compute_agentic"
    assert captured["kwargs"]["trace_shared_prefix_ratio"] == 0.5
    assert captured["kwargs"]["trace_num_prefix_groups"] == 1
    assert captured["kwargs"]["capture_per_request"] is False
    assert captured["kwargs"]["capture_planner_details"] is False


def test_run_replay_for_state_uses_request_rate_as_poisson_open_loop(
    monkeypatch,
) -> None:
    workload = WorkloadSpec(
        isl=64,
        osl=8,
        requestCount=10,
        requestRate=6.5,
        arrivalSeed=17,
    )
    captured: dict[str, Any] = {}

    def fake_run_synthetic_trace_replay(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return ReplayReport(
            summary={"output_throughput_tok_s": 1.0},
            per_request=None,
            coverage={},
            planner=None,
        )

    monkeypatch.setattr(
        "dynamo.profiler.utils.replay_optimize.evaluate.run_synthetic_trace_replay",
        fake_run_synthetic_trace_replay,
    )

    replay_optimize.evaluate._run_replay_for_state(
        state=DenseReplayState(1, 1, 1, 1, 0.5),
        workload=workload,
        prefill_engine_args=normalize_mocker_config(json.dumps(_base_prefill_args())),
        decode_engine_args=normalize_mocker_config(json.dumps(_base_decode_args())),
        router_config=KvRouterConfig(),
    )

    assert captured["kwargs"]["replay_concurrency"] is None
    assert captured["kwargs"]["request_rate"] == 6.5
    assert captured["kwargs"]["arrival_interval_ms"] is None
    assert captured["kwargs"]["arrival_seed"] == 17
    assert captured["kwargs"]["capture_per_request"] is False
    assert captured["kwargs"]["capture_planner_details"] is False


def _disagg_spec(
    *,
    workload: WorkloadSpec | None = None,
    total_gpus: int = 4,
    sla: SLASpec | None = None,
    objective: ReplayObjective = ReplayObjective.THROUGHPUT,
    router_mode: str = "kv_router",
    overlap_credits: list[float] | None = None,
    prefill_load_scales: list[float] | None = None,
    base_router_config: dict[str, Any] | None = None,
    max_parallel_evals: int = 1,
) -> ReplayOptimizeSpec:
    return ReplayOptimizeSpec(
        engine=EngineSpec(
            model=_AIS_MODEL,
            backend="vllm",
            basePrefillEngineArgs=_base_prefill_args(),
            baseDecodeEngineArgs=_base_decode_args(),
        ),
        hardware=HardwareSpec(gpuSku=_AIS_SYSTEM, totalGpus=total_gpus),
        workload=workload if workload is not None else _synthetic_workload(),
        sla=sla if sla is not None else SLASpec(),
        router=RouterSpec(
            mode=router_mode,
            overlapCredits=overlap_credits,
            prefillLoadScales=prefill_load_scales,
            baseRouterConfig=base_router_config,
        ),
        objective=objective,
        maxParallelEvals=max_parallel_evals,
    )


def _agg_spec(
    *,
    workload: WorkloadSpec | None = None,
    total_gpus: int = 4,
    sla: SLASpec | None = None,
    router_mode: str = "kv_router",
    overlap_credits: list[float] | None = None,
    prefill_load_scales: list[float] | None = None,
    base_router_config: dict[str, Any] | None = None,
    max_parallel_evals: int = 1,
) -> ReplayOptimizeSpec:
    return ReplayOptimizeSpec(
        engine=EngineSpec(
            model=_AIS_MODEL,
            backend="vllm",
            baseEngineArgs=_base_agg_args(),
        ),
        hardware=HardwareSpec(gpuSku=_AIS_SYSTEM, totalGpus=total_gpus),
        workload=workload if workload is not None else _synthetic_workload(),
        sla=sla if sla is not None else SLASpec(),
        router=RouterSpec(
            mode=router_mode,
            overlapCredits=overlap_credits,
            prefillLoadScales=prefill_load_scales,
            baseRouterConfig=base_router_config,
        ),
        maxParallelEvals=max_parallel_evals,
    )


# ---- internal-helper tests (unchanged from Phase 1 interface) ----


def test_enumerate_dense_tp_candidates_filters_to_tp_only(monkeypatch) -> None:
    common = SimpleNamespace(BackendName=SimpleNamespace(vllm="vllm"))
    task = SimpleNamespace(
        build_disagg_parallel_lists=lambda **_: (
            {
                "num_gpu_per_worker": [1, 2, 4],
                "tp_list": [1, 2, 4],
                "pp_list": [1],
                "dp_list": [1],
                "moe_tp_list": [1],
                "moe_ep_list": [1],
            },
            {
                "num_gpu_per_worker": [1, 2, 4],
                "tp_list": [1, 2, 4],
                "pp_list": [1],
                "dp_list": [1],
                "moe_tp_list": [1],
                "moe_ep_list": [1],
            },
        )
    )
    utils = SimpleNamespace(
        enumerate_parallel_config=lambda **_: [
            [1, 1, 1, 1, 1, 1],
            [2, 1, 1, 1, 1, 1],
            [2, 2, 1, 1, 1, 1],
            [4, 1, 2, 1, 1, 1],
            [4, 1, 1, 1, 1, 1],
            [8, 1, 1, 1, 1, 2],
        ]
    )
    monkeypatch.setattr(
        replay_optimize.aic,
        "_load_aisimulate_modules",
        lambda: (common, task, utils),
    )

    prefill_tps, decode_tps = replay_optimize._enumerate_dense_tp_candidates(
        "vllm", "h200_sxm"
    )

    assert prefill_tps == [1, 2, 4]
    assert decode_tps == [1, 2, 4]


def test_iter_tp_states_with_equal_workers_respects_gpu_budget() -> None:
    states = replay_optimize._iter_tp_states_with_equal_workers(
        prefill_tps=[1, 2, 4, 8],
        decode_tps=[1, 2, 4, 8],
        router_mode="round_robin",
        overlap_score_credit=1.0,
        prefill_load_scale=1.0,
        max_total_gpus=8,
    )

    states_by_tp = {
        (state.prefill_tp, state.decode_tp): (
            state.prefill_workers,
            state.decode_workers,
        )
        for state in states
    }

    assert (8, 8) not in states_by_tp
    assert states_by_tp[(1, 1)] == (4, 4)
    assert states_by_tp[(2, 1)] == (2, 2)
    assert states_by_tp[(4, 4)] == (1, 1)
    assert all(state.total_gpus_used <= 8 for state in states)


def test_iter_agg_tp_states_with_max_workers_respects_gpu_budget() -> None:
    states = replay_optimize._iter_agg_tp_states_with_max_workers(
        tps=[1, 2, 4, 8],
        router_mode="round_robin",
        overlap_score_credit=0.0,
        prefill_load_scale=1.0,
        max_total_gpus=8,
    )

    states_by_tp = {state.tp: state.workers for state in states}

    assert states_by_tp == {1: 8, 2: 4, 4: 2, 8: 1}
    assert all(state.total_gpus_used <= 8 for state in states)
    assert set(state.router_mode for state in states) == {"round_robin"}


def test_iter_agg_worker_states_collapses_round_robin_overlap() -> None:
    states = replay_optimize._iter_agg_worker_states(
        tp=2,
        router_mode="round_robin",
        overlap_score_credit=0.0,
        prefill_load_scale=1.0,
        max_total_gpus=8,
    )

    assert [(state.tp, state.workers) for state in states] == [
        (2, 1),
        (2, 2),
        (2, 3),
        (2, 4),
    ]
    assert set(state.router_mode for state in states) == {"round_robin"}
    assert set(state.overlap_score_credit for state in states) == {0.0}


@pytest.mark.parametrize("worker_type", ["aggregated", "prefill", "decode"])
def test_example_engine_args_build_candidates(worker_type) -> None:
    base_args = _engine_args(worker_type)
    base_args["engine"]["num_gpu_blocks"] = 128
    config = replay_optimize._build_candidate_engine_args(
        base_args=base_args,
        tp_size=1,
        worker_type=worker_type,
        backend="vllm",
        system=_AIS_SYSTEM,
        model=_AIS_MODEL,
    )
    assert config["engine"]["worker_type"] == worker_type
    assert config["engine"]["block_size"] == 512
    assert config["engine"]["enable_prefix_caching"] is True


def test_candidate_engine_args_do_not_synthesize_base_only_fields(monkeypatch) -> None:
    captured_payloads: list[dict[str, Any]] = []

    def capture(config):
        captured_payloads.append(config)
        return config

    monkeypatch.setattr(replay_optimize.engine_args, "normalize_mocker_config", capture)

    replay_optimize._build_candidate_engine_args(
        base_args={"engine": {"block_size": 64}},
        tp_size=4,
        worker_type="prefill",
        backend="vllm",
        system=_AIS_SYSTEM,
        model=_AIS_MODEL,
    )

    assert "num_gpu_blocks" not in captured_payloads[0]["engine"]
    assert "enable_prefix_caching" not in captured_payloads[0]["engine"]
    assert captured_payloads[0]["engine"]["timing_model"]["config"]["tp"] == 4

    replay_optimize._build_candidate_engine_args(
        base_args={
            "engine": {
                "block_size": 64,
                "enable_prefix_caching": False,
                "timing_model": {
                    "type": "external",
                    "provider": "ais",
                    "config": {
                        "estimation_mode": "op_level",
                        "database_mode": "SOL",
                        "estimator_config": {"correction": {"enabled": False}},
                    },
                },
            }
        },
        tp_size=4,
        worker_type="prefill",
        backend="vllm",
        system=_AIS_SYSTEM,
        model=_AIS_MODEL,
    )

    assert captured_payloads[1]["engine"]["enable_prefix_caching"] is False
    config = captured_payloads[1]["engine"]["timing_model"]["config"]
    assert config["worker_type"] == "prefill"
    assert config["estimation_mode"] == "op_level"
    assert config["database_mode"] == "SOL"
    assert config["estimator_config"] == {"correction": {"enabled": False}}


def test_replay_optimize_spec_pickles_without_rust_bound_args() -> None:
    restored = pickle.loads(pickle.dumps(_disagg_spec()))

    assert restored.engine.basePrefillEngineArgs == _base_prefill_args()
    assert restored.engine.baseDecodeEngineArgs == _base_decode_args()


def test_replay_optimize_spec_rejects_non_serializable_config_objects() -> None:
    with pytest.raises(ValueError):
        EngineSpec(
            model=_AIS_MODEL,
            backend="vllm",
            baseEngineArgs=object(),
        )

    with pytest.raises(ValueError):
        RouterSpec(baseRouterConfig=KvRouterConfig())


# ---- public-API tests (reshaped to ReplayOptimizeSpec) ----


def test_optimizer_finds_coordinate_optimum_and_reuses_cache(monkeypatch) -> None:
    call_counter: Counter = Counter()
    target_state = replay_optimize.DenseReplayState(
        2,
        4,
        2,
        1,
        1.0,
        prefill_load_scale=2.0,
    )

    def fake_run(**kwargs):
        state = kwargs["state"]
        call_counter[state] += 1
        desired_score = (
            1000.0
            - 100.0 * abs(state.prefill_tp - target_state.prefill_tp)
            - 100.0 * abs(state.decode_tp - target_state.decode_tp)
            - 50.0 * abs(state.prefill_workers - target_state.prefill_workers)
            - 50.0 * abs(state.decode_workers - target_state.decode_workers)
            - 10.0 * abs(state.overlap_score_credit - target_state.overlap_score_credit)
            - 10.0 * abs(state.prefill_load_scale - target_state.prefill_load_scale)
        )
        return {
            "output_throughput_tok_s": desired_score,
            "mean_ttft_ms": 100.0,
            "p95_ttft_ms": 120.0,
            "mean_tpot_ms": 10.0,
            "p95_tpot_ms": 12.0,
            "mean_e2e_latency_ms": 200.0,
            "p95_e2e_latency_ms": 220.0,
        }

    monkeypatch.setattr(
        replay_optimize.aic,
        "_enumerate_dense_tp_candidates",
        lambda backend, system: ([1, 2, 4], [1, 2, 4]),
    )
    monkeypatch.setattr(replay_optimize.evaluate, "_run_replay_for_state", fake_run)

    result = optimize_dense_disagg_with_replay(
        _disagg_spec(
            total_gpus=8,
            sla=_sla(mean_e2e_latency_ms=500.0),
            overlap_credits=[0.0, 0.5, 1.0],
            prefill_load_scales=[0.0, 0.25, 0.5, 1.0, 2.0, 4.0],
        )
    )

    assert result.best_feasible is not None
    assert result.best_feasible["prefill_tp"] == 2
    assert result.best_feasible["decode_tp"] == 4
    assert result.best_feasible["prefill_workers"] == 2
    assert result.best_feasible["decode_workers"] == 1
    assert result.best_feasible["overlap_score_credit"] == 1.0
    assert result.best_feasible["prefill_load_scale"] == 2.0
    assert sum(call_counter.values()) == len(call_counter)
    assert len(call_counter) == len(result.evaluated_df)


def test_agg_optimizer_finds_coordinate_optimum_and_reuses_cache(monkeypatch) -> None:
    call_counter: Counter = Counter()
    target_state = DenseAggReplayState(
        2,
        3,
        "kv_router",
        1.0,
        prefill_load_scale=2.0,
    )

    def fake_run(**kwargs):
        state = kwargs["state"]
        call_counter[state] += 1
        desired_score = (
            1000.0
            - 100.0 * abs(state.tp - target_state.tp)
            - 50.0 * abs(state.workers - target_state.workers)
            - 100.0 * (state.router_mode != target_state.router_mode)
            - 10.0 * abs(state.overlap_score_credit - target_state.overlap_score_credit)
            - 10.0 * abs(state.prefill_load_scale - target_state.prefill_load_scale)
        )
        return {
            "output_throughput_tok_s": desired_score,
            "mean_ttft_ms": 100.0,
            "p95_ttft_ms": 120.0,
            "mean_tpot_ms": 10.0,
            "p95_tpot_ms": 12.0,
            "mean_e2e_latency_ms": 200.0,
            "p95_e2e_latency_ms": 220.0,
        }

    monkeypatch.setattr(
        replay_optimize.aic,
        "_enumerate_dense_tp_candidates",
        lambda backend, system: ([1, 2, 4], [1, 2, 4]),
    )
    monkeypatch.setattr(replay_optimize.evaluate, "_run_agg_replay_for_state", fake_run)

    result = optimize_dense_agg_with_replay(
        _agg_spec(
            total_gpus=8,
            sla=_sla(mean_e2e_latency_ms=500.0),
            router_mode="both",
            overlap_credits=[0.0, 0.5, 1.0],
            prefill_load_scales=[0.0, 0.25, 0.5, 1.0, 2.0, 4.0],
        )
    )

    assert result.best_feasible is not None
    assert result.best_feasible["tp"] == 2
    assert result.best_feasible["workers"] == 3
    assert result.best_feasible["router_mode"] == "kv_router"
    assert result.best_feasible["overlap_score_credit"] == 1.0
    assert result.best_feasible["prefill_load_scale"] == 2.0
    assert sum(call_counter.values()) == len(call_counter)
    assert len(call_counter) == len(result.evaluated_df)


def test_optimizer_uses_violation_penalty_when_no_state_is_feasible(
    monkeypatch,
) -> None:
    target_state = replay_optimize.DenseReplayState(1, 2, 2, 2, 1.0)

    def fake_run(**kwargs):
        state = kwargs["state"]
        latency = (
            60.0
            + 10.0 * abs(state.prefill_tp - target_state.prefill_tp)
            + 10.0 * abs(state.decode_tp - target_state.decode_tp)
            + 5.0 * abs(state.prefill_workers - target_state.prefill_workers)
            + 5.0 * abs(state.decode_workers - target_state.decode_workers)
            + abs(state.overlap_score_credit - target_state.overlap_score_credit)
        )
        return {
            "output_throughput_tok_s": 1000.0,
            "mean_ttft_ms": latency,
            "p95_ttft_ms": latency,
            "mean_tpot_ms": 10.0,
            "p95_tpot_ms": 10.0,
            "mean_e2e_latency_ms": latency,
            "p95_e2e_latency_ms": latency,
        }

    monkeypatch.setattr(
        replay_optimize.aic,
        "_enumerate_dense_tp_candidates",
        lambda backend, system: ([1, 2], [1, 2]),
    )
    monkeypatch.setattr(replay_optimize.evaluate, "_run_replay_for_state", fake_run)

    result = optimize_dense_disagg_with_replay(
        _disagg_spec(
            total_gpus=6,
            sla=_sla(mean_e2e_latency_ms=50.0),
            overlap_credits=[0.0, 1.0],
        )
    )

    assert result.best_feasible is None
    assert result.best_infeasible is not None
    assert result.best_infeasible["prefill_tp"] == 1
    assert result.best_infeasible["decode_tp"] == 2
    assert result.best_infeasible["prefill_workers"] == 2
    assert result.best_infeasible["decode_workers"] == 2
    assert result.best_infeasible["overlap_score_credit"] == 1.0


def test_agg_optimizer_uses_violation_penalty_when_no_state_is_feasible(
    monkeypatch,
) -> None:
    target_state = DenseAggReplayState(2, 3, "kv_router", 1.0)

    def fake_run(**kwargs):
        state = kwargs["state"]
        latency = (
            60.0
            + 10.0 * abs(state.tp - target_state.tp)
            + 5.0 * abs(state.workers - target_state.workers)
            + 3.0 * (state.router_mode != target_state.router_mode)
            + abs(state.overlap_score_credit - target_state.overlap_score_credit)
        )
        return {
            "output_throughput_tok_s": 1000.0,
            "mean_ttft_ms": latency,
            "p95_ttft_ms": latency,
            "mean_tpot_ms": 10.0,
            "p95_tpot_ms": 10.0,
            "mean_e2e_latency_ms": latency,
            "p95_e2e_latency_ms": latency,
        }

    monkeypatch.setattr(
        replay_optimize.aic,
        "_enumerate_dense_tp_candidates",
        lambda backend, system: ([1, 2], [1, 2]),
    )
    monkeypatch.setattr(replay_optimize.evaluate, "_run_agg_replay_for_state", fake_run)

    result = optimize_dense_agg_with_replay(
        _agg_spec(
            total_gpus=8,
            sla=_sla(mean_e2e_latency_ms=50.0),
            router_mode="both",
            overlap_credits=[0.0, 1.0],
        )
    )

    assert result.best_feasible is None
    assert result.best_infeasible is not None
    assert result.best_infeasible["tp"] == 2
    assert result.best_infeasible["workers"] == 3
    assert result.best_infeasible["router_mode"] == "kv_router"
    assert result.best_infeasible["overlap_score_credit"] == 1.0


def test_optimizer_supports_round_robin_router_mode(monkeypatch) -> None:
    seen_router_modes: list[str] = []
    seen_credits: list[float] = []
    seen_prefill_scales: list[float] = []

    def fake_run(**kwargs):
        state = kwargs["state"]
        seen_router_modes.append(state.router_mode)
        seen_credits.append(state.overlap_score_credit)
        seen_prefill_scales.append(state.prefill_load_scale)
        return {
            "output_throughput_tok_s": 1000.0,
            "mean_ttft_ms": 100.0,
            "p95_ttft_ms": 120.0,
            "mean_tpot_ms": 10.0,
            "p95_tpot_ms": 12.0,
            "mean_e2e_latency_ms": 200.0,
            "p95_e2e_latency_ms": 220.0,
        }

    monkeypatch.setattr(
        replay_optimize.aic,
        "_enumerate_dense_tp_candidates",
        lambda backend, system: ([1, 2], [1, 2]),
    )
    monkeypatch.setattr(replay_optimize.evaluate, "_run_replay_for_state", fake_run)

    result = optimize_dense_disagg_with_replay(
        _disagg_spec(
            total_gpus=4,
            sla=_sla(mean_e2e_latency_ms=500.0),
            router_mode="round_robin",
            overlap_credits=[0.0, 0.5, 1.0],
            prefill_load_scales=[1.0, 2.0, 4.0],
        )
    )

    assert result.best_feasible is not None
    assert set(seen_router_modes) == {"round_robin"}
    # Guardrail #5: round_robin auto-collapses router tuning to a single no-op state.
    assert set(seen_credits) == {0.0}
    assert set(seen_prefill_scales) == {1.0}


@pytest.mark.parametrize("topology", ["aggregated", "disaggregated"])
def test_optimizer_starts_with_requested_kv_router_mode(
    monkeypatch, topology: str
) -> None:
    seen_router_modes: list[str] = []
    seen_credits: list[float] = []
    seen_prefill_scales: list[float] = []

    def fake_run(**kwargs):
        state = kwargs["state"]
        seen_router_modes.append(state.router_mode)
        seen_credits.append(state.overlap_score_credit)
        seen_prefill_scales.append(state.prefill_load_scale)
        return {
            "output_throughput_tok_s": 1000.0,
            "mean_ttft_ms": 100.0,
            "p95_ttft_ms": 120.0,
            "mean_tpot_ms": 10.0,
            "p95_tpot_ms": 12.0,
            "mean_e2e_latency_ms": 200.0,
            "p95_e2e_latency_ms": 220.0,
        }

    monkeypatch.setattr(
        replay_optimize.aic,
        "_enumerate_dense_tp_candidates",
        lambda backend, system: ([1, 2], [1, 2]),
    )
    if topology == "aggregated":
        monkeypatch.setattr(
            replay_optimize.evaluate, "_run_agg_replay_for_state", fake_run
        )
        optimize_dense_agg_with_replay(
            _agg_spec(overlap_credits=[0.5], prefill_load_scales=[2.0])
        )
    else:
        monkeypatch.setattr(replay_optimize.evaluate, "_run_replay_for_state", fake_run)
        optimize_dense_disagg_with_replay(
            _disagg_spec(overlap_credits=[0.5], prefill_load_scales=[2.0])
        )

    assert set(seen_router_modes) == {"kv_router"}
    assert set(seen_credits) == {0.5}
    assert set(seen_prefill_scales) == {2.0}


def test_agg_optimizer_rejects_single_worker_kv_state_before_replay(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        replay_optimize.aic,
        "_enumerate_dense_tp_candidates",
        lambda backend, system: ([4], [4]),
    )
    monkeypatch.setattr(
        replay_optimize.evaluate,
        "_run_agg_replay_for_state",
        lambda **kwargs: pytest.fail("unsupported state reached replay"),
    )

    with pytest.raises(ValueError, match="no TP candidates fit"):
        optimize_dense_agg_with_replay(_agg_spec(total_gpus=4))


def test_disagg_optimizer_supports_latency_objective(monkeypatch) -> None:
    def fake_run(**kwargs):
        state = kwargs["state"]
        if state.prefill_tp == 1 and state.decode_tp == 1:
            return {
                "output_throughput_tok_s": 1200.0,
                "mean_ttft_ms": 140.0,
                "p95_ttft_ms": 160.0,
                "mean_tpot_ms": 10.0,
                "p95_tpot_ms": 12.0,
                "mean_e2e_latency_ms": 300.0,
                "p95_e2e_latency_ms": 320.0,
            }
        return {
            "output_throughput_tok_s": 1000.0,
            "mean_ttft_ms": 100.0,
            "p95_ttft_ms": 120.0,
            "mean_tpot_ms": 10.0,
            "p95_tpot_ms": 12.0,
            "mean_e2e_latency_ms": 200.0,
            "p95_e2e_latency_ms": 220.0,
        }

    monkeypatch.setattr(
        replay_optimize.aic,
        "_enumerate_dense_tp_candidates",
        lambda backend, system: ([1, 2], [1, 2]),
    )
    monkeypatch.setattr(replay_optimize.evaluate, "_run_replay_for_state", fake_run)

    result = optimize_dense_disagg_with_replay(
        _disagg_spec(
            total_gpus=4,
            sla=_sla(mean_e2e_latency_ms=500.0),
            objective=ReplayObjective.MEAN_E2E_LATENCY,
            overlap_credits=[0.0],
        )
    )

    assert result.best_feasible is not None
    assert (
        result.best_feasible["prefill_tp"],
        result.best_feasible["decode_tp"],
    ) in {(1, 2), (2, 1), (2, 2)}
    assert result.best_feasible["score"] == -200.0
    assert result.best_feasible["objective"] == "mean_e2e_latency"


def test_disagg_optimizer_rejects_invalid_objective() -> None:
    # Invalid objective strings raise at spec construction (Pydantic validates
    # the enum field) and at direct ReplayObjective construction.
    with pytest.raises(ValueError, match="not a valid ReplayObjective"):
        ReplayObjective("bad_objective")
    with pytest.raises(ValueError):
        ReplayOptimizeSpec(
            engine=EngineSpec(
                model=_AIS_MODEL,
                backend="vllm",
                basePrefillEngineArgs=_base_prefill_args(),
                baseDecodeEngineArgs=_base_decode_args(),
            ),
            hardware=HardwareSpec(gpuSku=_AIS_SYSTEM, totalGpus=4),
            workload=_synthetic_workload(),
            objective="bad_objective",
        )


def test_router_spec_accepts_amplified_and_rejects_invalid_overlap_credits() -> None:
    spec = _agg_spec(overlap_credits=[0.0, 1.1])

    assert spec.router.effectiveOverlapCredits == (0.0, 1.1)
    for invalid in [-0.1, float("nan"), float("inf")]:
        with pytest.raises(ValueError, match="finite, non-negative"):
            _disagg_spec(overlap_credits=[invalid, 1.0])


def test_router_spec_rejects_invalid_prefill_load_scales() -> None:
    with pytest.raises(ValueError, match="prefillLoadScales must not be empty"):
        _agg_spec(prefill_load_scales=[])

    with pytest.raises(ValueError, match="prefillLoadScales must be non-negative"):
        _disagg_spec(prefill_load_scales=[-0.1, 1.0])


def test_disagg_optimizer_supports_router_mode_search(monkeypatch) -> None:
    seen_router_modes: list[str] = []
    seen_credits: list[float] = []
    seen_prefill_scales: list[float] = []

    def fake_run(**kwargs):
        state = kwargs["state"]
        seen_router_modes.append(state.router_mode)
        seen_credits.append(state.overlap_score_credit)
        seen_prefill_scales.append(state.prefill_load_scale)
        return {
            "output_throughput_tok_s": 1000.0 * state.total_gpus_used,
            "mean_ttft_ms": 100.0,
            "p95_ttft_ms": 120.0,
            "mean_tpot_ms": 10.0,
            "p95_tpot_ms": 12.0,
            "mean_e2e_latency_ms": 200.0,
            "p95_e2e_latency_ms": 220.0,
        }

    monkeypatch.setattr(
        replay_optimize.aic,
        "_enumerate_dense_tp_candidates",
        lambda backend, system: ([1, 2], [1, 2]),
    )
    monkeypatch.setattr(replay_optimize.evaluate, "_run_replay_for_state", fake_run)

    result = optimize_dense_disagg_with_replay(
        _disagg_spec(
            total_gpus=4,
            sla=_sla(mean_e2e_latency_ms=500.0),
            router_mode="both",
            overlap_credits=[0.0, 0.5, 1.0],
            prefill_load_scales=[1.0, 2.0, 4.0],
        )
    )

    assert result.best_feasible is not None
    assert "round_robin" in seen_router_modes
    assert "kv_router" in seen_router_modes
    assert 0.0 in seen_credits
    assert 0.5 in seen_credits
    assert 1.0 in seen_credits
    assert 1.0 in seen_prefill_scales
    assert 2.0 in seen_prefill_scales
    assert 4.0 in seen_prefill_scales


def test_agg_optimizer_supports_router_mode_search(monkeypatch) -> None:
    seen_router_modes: list[str] = []
    seen_credits: list[float] = []
    seen_prefill_scales: list[float] = []

    def fake_run(**kwargs):
        state = kwargs["state"]
        seen_router_modes.append(state.router_mode)
        seen_credits.append(state.overlap_score_credit)
        seen_prefill_scales.append(state.prefill_load_scale)
        return {
            "output_throughput_tok_s": 1000.0 * state.workers,
            "mean_ttft_ms": 100.0,
            "p95_ttft_ms": 120.0,
            "mean_tpot_ms": 10.0,
            "p95_tpot_ms": 12.0,
            "mean_e2e_latency_ms": 200.0,
            "p95_e2e_latency_ms": 220.0,
        }

    monkeypatch.setattr(
        replay_optimize.aic,
        "_enumerate_dense_tp_candidates",
        lambda backend, system: ([1, 2], [1, 2]),
    )
    monkeypatch.setattr(replay_optimize.evaluate, "_run_agg_replay_for_state", fake_run)

    result = optimize_dense_agg_with_replay(
        _agg_spec(
            total_gpus=4,
            sla=_sla(mean_e2e_latency_ms=500.0),
            router_mode="both",
            overlap_credits=[0.0, 0.5, 1.0],
            prefill_load_scales=[1.0, 2.0, 4.0],
        )
    )

    assert result.best_feasible is not None
    assert "round_robin" in seen_router_modes
    assert "kv_router" in seen_router_modes
    assert 0.0 in seen_credits
    assert 0.5 in seen_credits
    assert 1.0 in seen_credits
    assert 1.0 in seen_prefill_scales
    assert 2.0 in seen_prefill_scales
    assert 4.0 in seen_prefill_scales


def test_compare_agg_and_disagg_with_replay_picks_expected_mode(monkeypatch) -> None:
    agg_result = replay_optimize.DenseReplayOptimizationResult(
        best_feasible={
            "tp": 2,
            "workers": 3,
            "router_mode": "kv_router",
            "overlap_score_credit": 1.0,
            "total_gpus_used": 6,
            "output_throughput_tok_s": 3000.0,
            "score": 500.0,
            "feasible": True,
            "violation_penalty": 0.0,
            "mean_e2e_latency_ms": 100.0,
        },
        best_infeasible=None,
        evaluated_df=pd.DataFrame(),
        feasible_df=pd.DataFrame(),
    )
    disagg_result = replay_optimize.DenseReplayOptimizationResult(
        best_feasible={
            "prefill_tp": 1,
            "decode_tp": 1,
            "prefill_workers": 2,
            "decode_workers": 2,
            "overlap_score_credit": 0.0,
            "total_gpus_used": 4,
            "output_throughput_tok_s": 1200.0,
            "score": 300.0,
            "feasible": True,
            "violation_penalty": 0.0,
            "mean_e2e_latency_ms": 150.0,
        },
        best_infeasible=None,
        evaluated_df=pd.DataFrame(),
        feasible_df=pd.DataFrame(),
    )

    monkeypatch.setattr(
        replay_optimize.bench,
        "optimize_dense_agg_with_replay",
        lambda *_, **__: agg_result,
    )
    monkeypatch.setattr(
        replay_optimize.bench,
        "optimize_dense_disagg_with_replay",
        lambda *_, **__: disagg_result,
    )

    # Build a spec that populates both agg and disagg engine args so the
    # comparison function accepts it (though the patched optimize_* bypass
    # the actual engine-args assertions).
    spec = ReplayOptimizeSpec(
        engine=EngineSpec(
            model=_AIS_MODEL,
            backend="vllm",
            baseEngineArgs=_base_agg_args(),
            basePrefillEngineArgs=_base_prefill_args(),
            baseDecodeEngineArgs=_base_decode_args(),
        ),
        hardware=HardwareSpec(gpuSku=_AIS_SYSTEM, totalGpus=8),
        workload=_synthetic_workload(),
        sla=_sla(mean_e2e_latency_ms=500.0),
    )

    comparison = compare_agg_and_disagg_with_replay(spec)

    assert comparison["chosen_mode"] == "agg"
    assert comparison["chosen_best"] == agg_result.best_feasible


def test_evaluate_state_prefers_normalized_metrics_over_report_payload() -> None:
    state = replay_optimize.DenseReplayState(
        prefill_tp=1,
        decode_tp=1,
        prefill_workers=1,
        decode_workers=1,
        overlap_score_credit=0.0,
        router_mode="round_robin",
    )
    cache: dict[replay_optimize.DenseReplayState, dict[str, Any]] = {}

    spec = ReplayOptimizeSpec(
        engine=EngineSpec(
            model="meta-llama/Llama-3.1-8B-Instruct",
            backend="vllm",
            basePrefillEngineArgs=_base_prefill_args(),
            baseDecodeEngineArgs=_base_decode_args(),
        ),
        hardware=HardwareSpec(gpuSku="h100_sxm", totalGpus=4),
        workload=_synthetic_workload(isl=128, request_count=16),
        sla=_sla(mean_e2e_latency_ms=1000.0),
    )

    with patch(
        "dynamo.profiler.utils.replay_optimize.evaluate._run_replay_for_state",
        return_value={
            "output_throughput_tok_s": "11.0",
            "score": -1.0,
            "feasible": False,
            "violation_penalty": 7.0,
            "mean_e2e_latency_ms": 100.0,
        },
    ):
        record = replay_optimize.evaluate._evaluate_state(
            state=state,
            spec=spec,
            cache=cache,
        )

    assert record["output_throughput_tok_s"] == 11.0
    assert record["score"] == 11.0
    assert record["feasible"] is True
    assert record["violation_penalty"] == 0.0


def test_evaluate_agg_state_prefers_normalized_metrics_over_report_payload() -> None:
    state = DenseAggReplayState(
        tp=2,
        workers=2,
        router_mode="round_robin",
        overlap_score_credit=0.0,
    )
    cache: dict[DenseAggReplayState, dict[str, Any]] = {}

    spec = ReplayOptimizeSpec(
        engine=EngineSpec(
            model="meta-llama/Llama-3.1-8B-Instruct",
            backend="vllm",
            baseEngineArgs=_base_agg_args(),
        ),
        hardware=HardwareSpec(gpuSku="h100_sxm", totalGpus=4),
        workload=_synthetic_workload(isl=128, request_count=16),
        sla=_sla(mean_e2e_latency_ms=1000.0),
    )

    with patch(
        "dynamo.profiler.utils.replay_optimize.evaluate._run_agg_replay_for_state",
        return_value={
            "output_throughput_tok_s": "24.0",
            "score": -1.0,
            "feasible": False,
            "violation_penalty": 9.0,
            "mean_e2e_latency_ms": 200.0,
        },
    ):
        record = replay_optimize.evaluate._evaluate_agg_state(
            state=state,
            spec=spec,
            cache=cache,
        )

    assert record["output_throughput_tok_s"] == 24.0
    assert record["score"] == 24.0
    assert record["feasible"] is True
    assert record["violation_penalty"] == 0.0


def _policy_config_path(router_config: KvRouterConfig) -> str | None:
    return json.loads(router_config.to_json())["router_policy_config"]


@pytest.mark.parametrize(
    "base_router_config",
    [None, {}, {"router_policy_config": None}],
    ids=["no-base-config", "absent-key", "null-path"],
)
def test_build_router_config_pins_linear_policy_without_a_policy_path(
    base_router_config,
) -> None:
    router_config = replay_optimize._build_router_config(base_router_config, 0.5, 2.0)

    assert _policy_config_path(router_config) == str(
        Path(replay_optimize.engine_args.__file__).with_name("linear.yaml")
    )
    assert router_config.overlap_score_credit == 0.5
    assert router_config.prefill_load_scale == 2.0


def test_build_router_config_pins_linear_policy_after_a_to_json_round_trip() -> None:
    base_router_config = json.loads(KvRouterConfig().to_json())
    assert base_router_config["router_policy_config"] is None

    router_config = replay_optimize._build_router_config(base_router_config, 0.5, 2.0)

    assert _policy_config_path(router_config) == str(
        Path(replay_optimize.engine_args.__file__).with_name("linear.yaml")
    )


def _policy_file(tmp_path, text: str) -> dict[str, Any]:
    path = tmp_path / "policy.yaml"
    path.write_text(text)
    return {"router_policy_config": str(path)}


def test_build_router_config_keeps_an_explicit_policy_path(tmp_path) -> None:
    base_router_config = _policy_file(
        tmp_path, "worker_selection:\n  aggregated: dynamo-linear-cost-fn\n"
    )

    router_config = replay_optimize._build_router_config(base_router_config, 0.5, 2.0)

    assert (
        _policy_config_path(router_config) == base_router_config["router_policy_config"]
    )
    assert router_config.overlap_score_credit == 0.5
    assert router_config.prefill_load_scale == 2.0


def _fail_if_replayed(**kwargs):
    raise AssertionError("the sweep ran a replay")


@pytest.mark.parametrize(
    ("optimize", "spec", "policy", "untuned_role"),
    [
        (
            optimize_dense_agg_with_replay,
            _agg_spec,
            "worker_selection:\n  aggregated: default\n",
            "aggregated",
        ),
        (
            optimize_dense_agg_with_replay,
            _agg_spec,
            "worker_selection:\n  decode: dynamo-linear-cost-fn\n",
            "aggregated",
        ),
        (
            optimize_dense_disagg_with_replay,
            _disagg_spec,
            "worker_selection:\n  prefill: dynamo-linear-cost-fn\n",
            "decode",
        ),
    ],
    ids=["agg-names-default", "agg-role-omitted", "disagg-decode-omitted"],
)
def test_router_sweep_rejects_a_role_whose_default_policy_ignores_the_weights(
    tmp_path, monkeypatch, optimize, spec, policy, untuned_role
) -> None:
    monkeypatch.setattr(
        replay_optimize.evaluate, "_run_agg_replay_for_state", _fail_if_replayed
    )
    monkeypatch.setattr(
        replay_optimize.evaluate, "_run_replay_for_state", _fail_if_replayed
    )

    with pytest.raises(
        ValueError,
        match=f"the {untuned_role} role runs the default worker-selection policy",
    ):
        optimize(spec(base_router_config=_policy_file(tmp_path, policy)))


@pytest.mark.parametrize(
    ("policy", "worker_types"),
    [
        (None, ("aggregated",)),
        (None, ("prefill", "decode")),
        ("worker_selection:\n  aggregated: dynamo-linear-cost-fn\n", ("aggregated",)),
        # An explicitly named policy is the caller's choice, even one without the weights.
        ("worker_selection:\n  aggregated: dynamo-two-tier-cost-fn\n", ("aggregated",)),
    ],
    ids=["pinned-agg", "pinned-disagg", "names-linear", "names-two-tier"],
)
def test_router_sweep_accepts_roles_that_name_a_policy(
    tmp_path, policy, worker_types
) -> None:
    base_router_config = None if policy is None else _policy_file(tmp_path, policy)

    replay_optimize.engine_args._require_router_weights_apply(
        base_router_config, worker_types
    )


def test_round_robin_sweep_skips_the_router_weight_check(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        replay_optimize.aic, "_enumerate_dense_tp_candidates", lambda *args: ([], [])
    )

    # Round robin sweeps no router weights, so the sweep gets to the next guardrail.
    with pytest.raises(ValueError, match="no dense TP candidates"):
        optimize_dense_agg_with_replay(
            _agg_spec(
                router_mode="round_robin",
                base_router_config=_policy_file(
                    tmp_path, "worker_selection:\n  aggregated: default\n"
                ),
            )
        )


def test_kv_router_config_validates_amplified_overlap_credit() -> None:
    config = KvRouterConfig(overlap_score_credit=1.1)

    assert config.overlap_score_credit == 1.1
    config.overlap_score_credit = 1.5
    assert config.overlap_score_credit == 1.5
    assert config.with_overrides(overlap_score_credit=2.0).overlap_score_credit == 2.0

    for invalid in [-1.0, float("nan"), float("inf")]:
        with pytest.raises(ValueError, match="finite, non-negative"):
            KvRouterConfig(overlap_score_credit=invalid)

        with pytest.raises(ValueError, match="finite, non-negative"):
            config.overlap_score_credit = invalid

        with pytest.raises(ValueError, match="finite, non-negative"):
            config.with_overrides(overlap_score_credit=invalid)


def test_kv_router_config_preserves_positional_overlap_weight_alias() -> None:
    config = KvRouterConfig(2.0)

    assert config.overlap_score_credit == 1.0
    assert config.prefill_load_scale == 2.0
    assert config.overlap_score_weight == 2.0


def test_kv_router_config_positional_zero_preserves_no_overlap_behavior() -> None:
    config = KvRouterConfig(0.0)

    assert config.overlap_score_credit == 0.0
    assert config.prefill_load_scale == 0.0
    assert config.overlap_score_weight == 0.0


def test_kv_router_config_deprecated_weight_overrides_canonical_constructor_args() -> (
    None
):
    config = KvRouterConfig(
        2.0,
        overlap_score_credit=0.5,
        prefill_load_scale=3.0,
    )

    assert config.overlap_score_credit == 0.5
    assert config.prefill_load_scale == 2.0
    assert config.overlap_score_weight == 2.0


def test_kv_router_config_deprecated_zero_overrides_canonical_constructor_args() -> (
    None
):
    config = KvRouterConfig(
        0.0,
        overlap_score_credit=0.5,
        prefill_load_scale=3.0,
    )

    assert config.overlap_score_credit == 0.0
    assert config.prefill_load_scale == 0.0
    assert config.overlap_score_weight == 0.0


def test_kv_router_config_with_overrides_preserves_positional_weight_alias() -> None:
    config = KvRouterConfig(overlap_score_credit=0.5, prefill_load_scale=1.0)

    updated = config.with_overrides(2.0)

    assert updated.overlap_score_credit == 0.5
    assert updated.prefill_load_scale == 2.0
    assert updated.overlap_score_weight == 2.0


def test_kv_router_config_with_overrides_deprecated_weight_wins() -> None:
    config = KvRouterConfig(overlap_score_credit=1.0, prefill_load_scale=1.0)

    updated = config.with_overrides(
        2.0,
        overlap_score_credit=0.5,
        prefill_load_scale=3.0,
    )

    assert updated.overlap_score_credit == 0.5
    assert updated.prefill_load_scale == 2.0
    assert updated.overlap_score_weight == 2.0


def test_kv_router_config_with_overrides_zero_preserves_no_overlap_behavior() -> None:
    config = KvRouterConfig(overlap_score_credit=1.0, prefill_load_scale=1.0)

    updated = config.with_overrides(0.0)

    assert updated.overlap_score_credit == 0.0
    assert updated.prefill_load_scale == 0.0
    assert updated.overlap_score_weight == 0.0


def test_kv_router_config_with_overrides_deprecated_zero_wins() -> None:
    config = KvRouterConfig(overlap_score_credit=1.0, prefill_load_scale=1.0)

    updated = config.with_overrides(
        0.0,
        overlap_score_credit=0.5,
        prefill_load_scale=3.0,
    )

    assert updated.overlap_score_credit == 0.0
    assert updated.prefill_load_scale == 0.0
    assert updated.overlap_score_weight == 0.0


# The four smoke tests below run the default sweep of six prefill load scales:
# 15 replays each. Every replay builds a new AIS perf model, which parses the
# op-level perf tables again. With AISim 0.15 that takes about 1.3 s per replay
# (652k rows: vLLM 0.30.0 and its fallback sources 0.25.0 and 0.24.0). Lower the
# limit to 30 s again once replays in one process share the model.
@pytest.mark.timeout(65)  # ~21 s average, 3x buffer
def test_agg_optimizer_synthetic_replay_smoke(monkeypatch) -> None:
    pytest.importorskip("aisim_core.sdk.engine")
    monkeypatch.setattr(
        replay_optimize.aic,
        "_enumerate_dense_tp_candidates",
        lambda backend, system: ([1, 2], [1, 2]),
    )

    result = optimize_dense_agg_with_replay(
        _agg_spec(
            workload=_synthetic_workload(isl=128, request_count=8),
            total_gpus=4,
            sla=_sla(
                mean_ttft_ms=100000.0,
                mean_tpot_ms=100000.0,
                mean_e2e_latency_ms=100000.0,
            ),
            router_mode="both",
            overlap_credits=[0.0, 1.0],
        )
    )

    assert not result.evaluated_df.empty
    assert result.best_feasible is not None


@pytest.mark.timeout(65)  # ~21 s average, 3x buffer
def test_agg_optimizer_timed_trace_smoke(tmp_path, monkeypatch) -> None:
    pytest.importorskip("aisim_core.sdk.engine")
    monkeypatch.setattr(
        replay_optimize.aic,
        "_enumerate_dense_tp_candidates",
        lambda backend, system: ([1, 2], [1, 2]),
    )

    result = optimize_dense_agg_with_replay(
        _agg_spec(
            workload=_trace_workload(_write_trace(tmp_path)),
            total_gpus=4,
            sla=_sla(
                mean_ttft_ms=100000.0,
                mean_tpot_ms=100000.0,
                mean_e2e_latency_ms=100000.0,
            ),
            router_mode="both",
            overlap_credits=[0.0, 1.0],
        )
    )

    assert not result.evaluated_df.empty
    assert result.best_feasible is not None


@pytest.mark.timeout(65)  # ~21 s average, 3x buffer
def test_optimizer_synthetic_replay_smoke(tmp_path, monkeypatch) -> None:
    pytest.importorskip("aisim_core.sdk.engine")
    monkeypatch.setattr(
        replay_optimize.aic,
        "_enumerate_dense_tp_candidates",
        lambda backend, system: ([1, 2], [1, 2]),
    )

    result = optimize_dense_disagg_with_replay(
        _disagg_spec(
            workload=_synthetic_workload(isl=128, request_count=8),
            total_gpus=4,
            sla=_sla(
                mean_ttft_ms=100000.0,
                mean_tpot_ms=100000.0,
                mean_e2e_latency_ms=100000.0,
            ),
            overlap_credits=[0.0, 1.0],
        )
    )

    assert not result.evaluated_df.empty
    assert result.best_feasible is not None


@pytest.mark.timeout(65)  # ~21 s average, 3x buffer
def test_optimizer_timed_trace_smoke(tmp_path, monkeypatch) -> None:
    pytest.importorskip("aisim_core.sdk.engine")
    monkeypatch.setattr(
        replay_optimize.aic,
        "_enumerate_dense_tp_candidates",
        lambda backend, system: ([1, 2], [1, 2]),
    )

    result = optimize_dense_disagg_with_replay(
        _disagg_spec(
            workload=_trace_workload(_write_trace(tmp_path)),
            total_gpus=4,
            sla=_sla(
                mean_ttft_ms=100000.0,
                mean_tpot_ms=100000.0,
                mean_e2e_latency_ms=100000.0,
            ),
            overlap_credits=[0.0, 1.0],
        )
    )

    assert not result.evaluated_df.empty
