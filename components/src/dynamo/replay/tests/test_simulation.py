# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402
# Optional-dependency preflight must run before the simulation imports.

"""Tests for the transitional Dynamo Sweeper replay runner."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

pytest.importorskip(
    "aisim.sweeper",
    reason="AI Simulate is an optional Dynamo simulation dependency",
)

from aisim.runner import materialize_engine_launch_config
from aisim.sweeper.provider import AdapterReplaySpec, RuntimeHookSpec
from aisim.sweeper.replay import (
    BackendDeploymentSpec,
    ReplayOutputRequirements,
    ReplaySpec,
)

from dynamo.llm import AisPerfConfig
from dynamo.mocker.config import performance_config
from dynamo.replay import (
    PlannerReplayDetails,
    ReplayReport,
    ReplayTelemetryDetails,
    TelemetryOptions,
)
from dynamo.replay import api as replay_api
from dynamo.replay import run_trace_replay, simulation
from tests.utils.ais_perf_model import AGGREGATED_ENTRY, IDENTITY

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.planner,
]


class _FakeRouterConfig:
    @classmethod
    def from_json(cls, payload: str):
        return json.loads(payload)


def _launch_config(payload):
    deployment = BackendDeploymentSpec(
        deployment_mode="agg",
        backend=payload.get("engine_type", "vllm"),
        backend_version=payload.get("aic_backend_version", ""),
        agg_engine_args=payload,
        num_workers=1,
    )
    return simulation.DynamoReplayRunner._engine_args(deployment, "aggregated")


def _report(summary: dict, *, total_ticks: int | None = None) -> ReplayReport:
    planner = (
        None if total_ticks is None else PlannerReplayDetails(total_ticks=total_ticks)
    )
    return ReplayReport(
        summary=summary,
        per_request=None,
        coverage={},
        planner=planner,
    )


def _detailed_report(summary: dict) -> ReplayReport:
    return ReplayReport(
        summary=summary,
        per_request=[{"request_id": "request-1", "ttft_ms": 4.0}],
        coverage={"captured_request_count": 1},
        planner=None,
    )


def _agg_deployment() -> BackendDeploymentSpec:
    return BackendDeploymentSpec(
        deployment_mode="agg",
        backend="vllm",
        backend_version="0.11.0",
        agg_engine_args={
            "engine_type": "vllm",
            "max_num_seqs": 256,
            "timing_model": {"type": "polynomial"},
        },
        num_workers=3,
        performance_model_metadata={
            "aggregated": {"config": {"model_path": "target-model"}}
        },
    )


def _disagg_deployment() -> BackendDeploymentSpec:
    return BackendDeploymentSpec(
        deployment_mode="disagg",
        backend="vllm",
        backend_version="0.11.0",
        prefill_engine_args={
            "worker_type": "prefill",
            "timing_model": {"type": "polynomial"},
        },
        decode_engine_args={
            "worker_type": "decode",
            "timing_model": {"type": "polynomial"},
        },
        num_prefill_workers=1,
        num_decode_workers=2,
    )


@pytest.mark.parametrize(
    ("deployment", "workers"),
    [
        (_agg_deployment(), {"num_workers": 3}),
        (_disagg_deployment(), {"num_prefill_workers": 1, "num_decode_workers": 2}),
    ],
    ids=["agg", "disagg"],
)
def test_trace_runner_preserves_current_replay_arguments(
    monkeypatch, deployment, workers
) -> None:
    seen = {}

    def fake_run_trace_replay(**kwargs):
        seen.update(kwargs)
        return _report(
            {
                "output_throughput_tok_s": 42.0,
                "goodput_output_throughput_tok_s": 40.0,
            },
            total_ticks=7,
        )

    monkeypatch.setattr(simulation, "KvRouterConfig", _FakeRouterConfig)
    monkeypatch.setattr(simulation, "run_trace_replay", fake_run_trace_replay)
    spec = ReplaySpec(
        backend_deployment=deployment,
        workload={
            "trace_path": "tiny.jsonl",
            "trace_format": "dynamo",
            "arrival_speedup_ratio": 2.0,
            "replay_concurrency": 8,
        },
        goal={
            "target": "goodput",
            "sla": {"ttft_ms": 100.0, "itl_ms": 20.0, "e2e_ms": None},
        },
        adapters={
            "dynamo.planner": AdapterReplaySpec(
                runtime_hooks=(
                    RuntimeHookSpec(
                        provider="dynamo.planner",
                        kind="scaling_policy",
                        api_version=1,
                        config={"planner_config": {"mode": "agg"}},
                    ),
                )
            ),
            "dynamo.router": AdapterReplaySpec(
                runtime_hooks=(
                    RuntimeHookSpec(
                        provider="dynamo.router",
                        kind="placement_policy",
                        api_version=1,
                        config={
                            "router_mode": "kv_router",
                            "router_config": {
                                "overlap_score_credit": 0.5,
                                "prefill_load_scale": 1.0,
                                "router_temperature": 0.0,
                            },
                        },
                    ),
                )
            ),
        },
    )

    report = simulation.DynamoReplayRunnerFactory().create(2).run(spec)

    assert seen["trace_files"] == "tiny.jsonl"
    assert seen["trace_format"] == "dynamo"
    assert {name: seen[name] for name in workers} == workers
    assert seen["_deterministic"] is True
    assert seen["router_mode"] == "kv_router"
    assert seen["planner_config"] == {"mode": "agg"}
    assert seen["arrival_speedup_ratio"] == 2.0
    assert seen["replay_concurrency"] == 8
    assert seen["trace_block_size"] is None
    assert seen["benchmark_granularity"] == 8
    assert seen["capture_per_request"] is False
    assert seen["capture_planner_details"] is False
    assert seen["sla_ttft_ms"] == 100.0
    assert seen["sla_itl_ms"] == 20.0
    assert seen["sla_e2e_ms"] is None
    assert report.metrics["planner_total_ticks"] == 7.0
    assert report.metadata["planner_total_ticks"] == 7


def test_planner_hook_warmup_reaches_the_inner_planner(monkeypatch) -> None:
    # A live retune sweep's candidate warms its load predictor with the
    # history rows its planner hook carries.
    seen = {}

    def fake_run_trace_replay(**kwargs):
        seen.update(kwargs)
        return _report({"goodput_output_throughput_tok_s": 40.0}, total_ticks=1)

    monkeypatch.setattr(simulation, "run_trace_replay", fake_run_trace_replay)
    rows = [[180.0, 12.0, 100.0, 20.0, None, None], [180.0, 9.0, 90.0, 25.0, 0.5, None]]
    spec = ReplaySpec(
        backend_deployment=_agg_deployment(),
        workload={"trace_path": "window.jsonl.gz", "trace_format": "dynamo"},
        goal={"target": "goodput", "sla": {"ttft_ms": 100.0, "itl_ms": 20.0}},
        adapters={
            "dynamo.planner": AdapterReplaySpec(
                runtime_hooks=(
                    RuntimeHookSpec(
                        provider="dynamo.planner",
                        kind="scaling_policy",
                        api_version=1,
                        config={
                            "planner_config": {"mode": "agg"},
                            "warmup_observations": rows,
                        },
                    ),
                )
            )
        },
    )

    simulation.DynamoReplayRunnerFactory().create(0).run(spec)

    warmup = seen["_planner_warmup_observations"]
    assert [(obs.duration_s, obs.num_req, obs.kv_hit_rate) for obs in warmup] == [
        (180.0, 12.0, None),
        (180.0, 9.0, 0.5),
    ]


def test_trace_paths_only_workload_routes_to_trace_replay(monkeypatch) -> None:
    seen = {}

    def fake_run_trace_replay(**kwargs):
        seen.update(kwargs)
        return _report({"completed_requests": 2})

    monkeypatch.setattr(simulation, "run_trace_replay", fake_run_trace_replay)
    spec = ReplaySpec(
        backend_deployment=_agg_deployment(),
        workload={
            "trace_paths": ["first.jsonl", "second.jsonl"],
            "trace_format": "dynamo",
            "arrival_speedup_ratio": 2.0,
            "agentic_lanes": 4,
        },
        goal={"target": "throughput"},
    )

    report = simulation.DynamoReplayRunnerFactory().create(0).run(spec)

    assert seen["trace_files"] == ["first.jsonl", "second.jsonl"]
    assert seen["arrival_speedup_ratio"] == 2.0
    assert seen["agentic_lanes"] == 4
    assert report.metrics["completed_requests"] == 2.0


@pytest.mark.parametrize(
    ("nested_timestamp_basis", "resolved_timestamp_basis"),
    [
        (None, "relative"),
        ("auto", "relative"),
        ("absolute", "absolute"),
        ("relative", "relative"),
        (None, "not_applicable"),
    ],
)
def test_weka_runner_delegates_without_inventing_a_source_block_size(
    monkeypatch,
    nested_timestamp_basis,
    resolved_timestamp_basis,
) -> None:
    seen = {}

    def fake_native_replay(_trace_files, **kwargs):
        seen.update(kwargs)
        return _report(
            {
                "completed_requests": 2,
                "agentic_graph": {
                    "source_models": ["source-a", "source-b"],
                },
                "weka_nested_timestamp_basis": resolved_timestamp_basis,
            }
        )

    monkeypatch.setattr(replay_api, "_run_mocker_trace_replay", fake_native_replay)
    spec = ReplaySpec(
        backend_deployment=_agg_deployment(),
        workload={
            "trace_path": "published-weka",
            "trace_format": "weka",
            "agentic_lanes": 1,
            "weka_nested_timestamp_basis": nested_timestamp_basis,
        },
        goal={"target": "throughput"},
    )

    report = simulation.DynamoReplayRunnerFactory().create(0).run(spec)

    assert seen["trace_block_size"] is None
    assert seen["agentic_lanes"] == 1
    assert seen["execution_model"] == "target-model"
    assert seen["weka_nested_timestamp_basis"] == nested_timestamp_basis
    assert report.metadata == {
        "agentic_qualification": "functional_only",
        "agentic_input_format": "weka",
        "agentic_lanes": 1,
        "weka_nested_timestamp_basis": resolved_timestamp_basis,
        "agentic_graph": {
            "source_models": ["source-a", "source-b"],
        },
        "agentic_model_projection": {
            "policy": "project_to_configured_target",
            "source_models": ["source-a", "source-b"],
            "target_model": "target-model",
        },
    }
    assert "native_report" not in report.metadata


@pytest.mark.parametrize(
    ("metadata_config", "engine_args"),
    [
        pytest.param({"model_path": " target-model "}, {}, id="metadata-model-path"),
        pytest.param({"model": " target-model "}, {}, id="metadata-canonical-model"),
        pytest.param({}, {"aic_model_path": " target-model "}, id="engine-aic-path"),
        pytest.param(
            {},
            {"ais_perf_config": {"model": " target-model "}},
            id="engine-ais-perf-config",
        ),
        pytest.param(
            {},
            {
                "timing_model": {
                    "type": "external",
                    "provider": "aic",
                    "config": {"model": " target-model "},
                }
            },
            id="engine-timing-model",
        ),
        pytest.param(
            {},
            {
                "rank": {
                    "timing_model": {
                        "type": "external",
                        "provider": "aic",
                        "config": {"model": " target-model "},
                    }
                }
            },
            id="nested-rank-timing-model",
        ),
    ],
)
def test_weka_runner_resolves_each_execution_target_model_source(
    metadata_config, engine_args
) -> None:
    deployment = BackendDeploymentSpec(
        deployment_mode="agg",
        backend="vllm",
        backend_version="0.11.0",
        agg_engine_args={"engine_type": "vllm", **engine_args},
        num_workers=1,
        performance_model_metadata={"aggregated": {"config": metadata_config}},
    )
    spec = ReplaySpec(
        backend_deployment=deployment,
        workload={"trace_path": "published-weka", "trace_format": "weka"},
        goal={"target": "throughput"},
    )

    assert simulation.DynamoReplayRunner._execution_target_model(spec) == (
        "target-model"
    )


def test_weka_runner_requires_a_configured_execution_target_model() -> None:
    deployment = BackendDeploymentSpec(
        deployment_mode="agg",
        backend="vllm",
        backend_version="0.11.0",
        agg_engine_args={
            "engine_type": "vllm",
            "max_num_seqs": 256,
            "timing_model": {"type": "polynomial"},
        },
        num_workers=3,
    )
    spec = ReplaySpec(
        backend_deployment=deployment,
        workload={"trace_path": "published-weka", "trace_format": "weka"},
        goal={"target": "throughput"},
    )

    with pytest.raises(
        ValueError,
        match="agentic execution requires a configured target model",
    ):
        simulation.DynamoReplayRunnerFactory().create(0).run(spec)


def test_dynamo_runner_defers_target_model_validation_until_trace_load(
    monkeypatch,
) -> None:
    seen = {}

    def fake_run_trace_replay(**kwargs):
        seen.update(kwargs)
        return _report({"completed_requests": 1})

    deployment = BackendDeploymentSpec(
        deployment_mode="agg",
        backend="vllm",
        backend_version="0.11.0",
        agg_engine_args={
            "engine_type": "vllm",
            "max_num_seqs": 256,
            "timing_model": {"type": "polynomial"},
        },
        num_workers=1,
    )
    monkeypatch.setattr(simulation, "run_trace_replay", fake_run_trace_replay)
    spec = ReplaySpec(
        backend_deployment=deployment,
        workload={"trace_path": "standard.jsonl", "trace_format": "dynamo"},
        goal={"target": "throughput"},
    )

    simulation.DynamoReplayRunnerFactory().create(0).run(spec)

    assert seen["execution_model"] is None


def test_runner_forwards_and_retains_requested_telemetry(monkeypatch) -> None:
    seen = {}
    sample = {"sample_ordinal": 0, "kind": "baseline", "sampled_at_ms": 0.0}

    def fake_run_trace_replay(**kwargs):
        seen.update(kwargs)
        return ReplayReport(
            summary={"completed_requests": 1},
            per_request=None,
            coverage={},
            planner=None,
            telemetry=ReplayTelemetryDetails(
                sample_interval_ms=2_500.0,
                samples=[sample],
            ),
        )

    monkeypatch.setattr(simulation, "run_trace_replay", fake_run_trace_replay)
    spec = ReplaySpec(
        backend_deployment=_agg_deployment(),
        workload={"trace_path": "tiny.jsonl", "trace_format": "dynamo"},
        goal={"target": "throughput"},
    )

    report = (
        simulation.DynamoReplayRunnerFactory()
        .create(2)
        .run(
            spec,
            output_requirements=ReplayOutputRequirements(
                capture_telemetry=True,
                telemetry_sample_interval_ms=2_500.0,
            ),
        )
    )

    assert seen["telemetry_options"] == TelemetryOptions(sample_interval_ms=2_500.0)
    assert "native_report" not in report.metadata
    assert report.metadata["telemetry"] == {
        "sample_interval_ms": 2_500.0,
        "samples": [sample],
    }


def test_trace_replay_rejects_boolean_agentic_lanes() -> None:
    with pytest.raises(TypeError, match="agentic_lanes must be an integer"):
        run_trace_replay("unused.jsonl", agentic_lanes=True)


def test_runner_captures_per_request_output_when_requested(monkeypatch) -> None:
    seen = {}

    def fake_run_trace_replay(**kwargs):
        seen.update(kwargs)
        return _detailed_report({"completed_requests": 1})

    monkeypatch.setattr(simulation, "run_trace_replay", fake_run_trace_replay)
    spec = ReplaySpec(
        backend_deployment=_agg_deployment(),
        workload={"trace_path": "tiny.jsonl", "trace_format": "dynamo"},
        goal={"target": "throughput"},
    )

    report = (
        simulation.DynamoReplayRunnerFactory()
        .create(0)
        .run(
            spec,
            output_requirements=ReplayOutputRequirements(
                include_raw_report=True,
                capture_per_request=True,
            ),
        )
    )

    assert seen["capture_per_request"] is True
    assert report.metadata["native_report"]["per_request"] == [
        {"request_id": "request-1", "ttft_ms": 4.0}
    ]


@pytest.fixture
def synthetic_kwargs(monkeypatch) -> dict:
    """Capture the keyword arguments the runner passes to synthetic replay."""
    seen: dict = {}

    def fake_run_synthetic_trace_replay(**kwargs):
        seen.update(kwargs)
        return _report({"output_throughput_tok_s": 99.0})

    monkeypatch.setattr(
        simulation,
        "run_synthetic_trace_replay",
        fake_run_synthetic_trace_replay,
    )
    return seen


def test_synthetic_disagg_preserves_request_count_and_load(synthetic_kwargs) -> None:
    deployment = BackendDeploymentSpec(
        deployment_mode="disagg",
        backend="sglang",
        backend_version="0.5.6",
        prefill_engine_args={
            "worker_type": "prefill",
            "timing_model": {"type": "polynomial"},
        },
        decode_engine_args={
            "worker_type": "decode",
            "timing_model": {"type": "polynomial"},
        },
        num_prefill_workers=2,
        num_decode_workers=4,
    )
    spec = ReplaySpec(
        backend_deployment=deployment,
        workload={
            "trace_path": None,
            "isl": 512,
            "osl": 128,
            "num_request_ratio": 10.0,
            "concurrency": None,
            "request_rate": None,
            "turns_per_session": 2,
            "shared_prefix_ratio": 0.5,
            "num_prefix_groups": 4,
            "inter_turn_delay_ms": 12.0,
        },
        goal={"target": "throughput"},
        concurrency=32,
    )

    report = simulation.DynamoReplayRunnerFactory().create(0).run(spec)

    assert synthetic_kwargs["input_tokens"] == 512
    assert synthetic_kwargs["output_tokens"] == 128
    assert synthetic_kwargs["request_count"] == 320
    assert synthetic_kwargs["replay_concurrency"] == 32
    # Replay requires exactly one load controller. Closed-loop mode uses only
    # replay_concurrency; an arrival interval would make the request ambiguous.
    assert synthetic_kwargs["arrival_interval_ms"] is None
    assert synthetic_kwargs["num_prefill_workers"] == 2
    assert synthetic_kwargs["num_decode_workers"] == 4
    assert synthetic_kwargs["capture_per_request"] is False
    assert synthetic_kwargs["capture_planner_details"] is False
    assert report.metrics == {
        "output_throughput_tok_s": 99.0,
        "power_w": None,
        "power_coverage": None,
    }


def test_synthetic_request_rate_preserves_open_loop_load(synthetic_kwargs) -> None:
    spec = ReplaySpec(
        backend_deployment=_agg_deployment(),
        workload={
            "trace_path": None,
            "isl": 512,
            "osl": 128,
            "num_request_ratio": 10.0,
            "concurrency": None,
            "request_rate": 20.0,
        },
        goal={"target": "throughput"},
    )

    report = simulation.DynamoReplayRunnerFactory().create(0).run(spec)

    assert synthetic_kwargs["request_count"] == 200
    assert synthetic_kwargs["replay_concurrency"] is None
    assert synthetic_kwargs["arrival_interval_ms"] == 50.0
    assert report.metrics == {
        "output_throughput_tok_s": 99.0,
        "power_w": None,
        "power_coverage": None,
    }


@pytest.mark.parametrize(
    ("source_type", "turns_per_session", "accumulate_session_deltas"),
    [("synthetic-session", 3, True), ("synthetic", 1, False), (None, 3, False)],
)
def test_synthetic_sessions_carry_earlier_turns(
    synthetic_kwargs,
    source_type: str | None,
    turns_per_session: int,
    accumulate_session_deltas: bool,
) -> None:
    workload = {
        "isl": 64,
        "osl": 8,
        "request_count": 2,
        "request_rate": 2.0,
        "turns_per_session": turns_per_session,
    }
    if source_type is not None:
        workload["source_type"] = source_type
    spec = ReplaySpec(
        backend_deployment=_agg_deployment(),
        workload=workload,
        goal={"target": "throughput"},
    )

    simulation.DynamoReplayRunnerFactory().create(0).run(spec)

    assert synthetic_kwargs["accumulate_session_deltas"] is accumulate_session_deltas


@pytest.mark.parametrize("request_rate", [0.0, -1.0])
def test_synthetic_request_rate_must_be_positive(request_rate: float) -> None:
    spec = ReplaySpec(
        backend_deployment=_agg_deployment(),
        workload={
            "trace_path": None,
            "isl": 512,
            "osl": 128,
            "num_request_ratio": 10.0,
            "concurrency": None,
            "request_rate": request_rate,
        },
        goal={"target": "throughput"},
    )

    with pytest.raises(ValueError, match="positive request_rate"):
        simulation.DynamoReplayRunnerFactory().create(0).run(spec)


def test_direct_predict_resolves_kv_capacity_fraction(monkeypatch) -> None:
    class CapacityArgs:
        num_gpu_blocks = 100
        block_size = 16
        dp_size = 1

    monkeypatch.setattr(
        simulation.DynamoReplayRunner,
        "_engine_args",
        staticmethod(
            lambda _deployment, _role: {
                "engine": {"num_gpu_blocks": 100, "block_size": 16},
                "dp_size": 1,
            }
        ),
    )
    spec = ReplaySpec(
        backend_deployment=_agg_deployment(),
        workload={
            "isl": 100,
            "osl": 20,
            "kv_load_ratio": 0.5,
            "num_request_ratio": 10.0,
        },
        goal={"target": "throughput"},
    )

    runner = simulation.DynamoReplayRunnerFactory().create(0)
    assert runner._effective_in_flight_cap(spec) == 21
    assert runner._synthetic_kwargs(spec)["request_count"] == 210


def test_fixed_timing_keeps_aic_identity_out_of_runtime_args(monkeypatch) -> None:
    engine_args = _launch_config(
        {
            "engine_type": "vllm",
            "aic_backend": "vllm",
            "aic_backend_version": "0.11.0",
            "aic_system": "h200_sxm",
            "aic_model_path": "example/model",
            "aic_attention_dp_size": 2,
            "aic_pp_size": 1,
            "num_gpu_blocks": 4096,
            "timing_model": {
                "type": "fixed",
                "prefill_ms": 1.0,
                "decode_ms": 1.0,
            },
        }
    )

    lowered = engine_args
    assert "aic_backend" not in lowered["engine"]
    assert "aic_backend_version" not in lowered["engine"]
    assert "aic_system" not in lowered
    assert "aic_model_path" not in lowered
    assert "aic_attention_dp_size" not in lowered
    assert lowered["dp_size"] == 2
    assert "aic_pp_size" not in lowered


def test_factory_supports_native_trtllm_disagg() -> None:
    capabilities = simulation.DynamoReplayRunnerFactory().capabilities()

    assert capabilities.supports_backend_topology("trtllm", "agg")
    assert capabilities.supports_backend_topology("trtllm", "disagg")
    assert capabilities.supports_disaggregated_attention_dp


@pytest.mark.parametrize(
    "control",
    ["kvcache_quant_mode", "gemm_quant_mode", "fmha_quant_mode"],
)
def test_factory_accepts_and_preserves_supported_quant_modes(control) -> None:
    deployment = replace(
        _agg_deployment(),
        agg_engine_args={
            "engine_type": "vllm",
            "num_gpu_blocks": 1024,
            "timing_model": {
                "type": "external",
                "provider": "aic",
                "config": {
                    **IDENTITY,
                    "worker_type": "aggregated",
                    control: "bfloat16",
                },
            },
        },
    )
    spec = ReplaySpec(
        backend_deployment=deployment,
        workload={"isl": 100, "osl": 20},
        goal={"target": "throughput"},
    )
    capabilities = simulation.DynamoReplayRunnerFactory().capabilities()
    capabilities.require_compatible(spec)

    engine_config = performance_config(
        simulation.DynamoReplayRunner._engine_args(deployment, "aggregated")
    )
    assert engine_config is not None
    assert engine_config[control] == "bfloat16"


def test_factory_rejects_unproven_engine_model_controls() -> None:
    deployment = replace(
        _agg_deployment(),
        agg_engine_args={
            "engine_type": "vllm",
            "timing_model": {
                "type": "external",
                "provider": "aic",
                "config": {"moe_quant_mode": "fp8"},
            },
        },
    )
    spec = ReplaySpec(
        backend_deployment=deployment,
        workload={"isl": 100, "osl": 20},
        goal={"target": "throughput"},
    )

    with pytest.raises(ValueError, match="engine model controls"):
        simulation.DynamoReplayRunnerFactory().capabilities().require_compatible(spec)


def test_factory_follows_engine_capabilities_with_adapter_constraints(
    monkeypatch,
) -> None:
    native = replace(
        simulation.EngineReplayRunnerFactory().capabilities(),
        supported_backend_topologies=(
            ("vllm", "agg"),
            ("trtllm", "disagg"),
            ("vllm", "afd"),
            ("future_backend", "agg"),
        ),
        supports_disaggregated_attention_dp=False,
    )
    monkeypatch.setattr(
        simulation.EngineReplayRunnerFactory, "capabilities", lambda self: native
    )

    capabilities = simulation.DynamoReplayRunnerFactory().capabilities()

    assert capabilities.supports_backend_topology("trtllm", "disagg")
    assert not capabilities.supports_backend_topology("sglang", "agg")
    assert not capabilities.supports_backend_topology("vllm", "afd")
    assert not capabilities.supports_backend_topology("future_backend", "agg")
    assert not capabilities.supports_disaggregated_attention_dp
    for provider, kind in (
        ("dynamo.router", "placement_policy"),
        ("dynamo.planner", "scaling_policy"),
    ):
        assert capabilities.supports_hook(
            RuntimeHookSpec(provider=provider, kind=kind, api_version=1, config={})
        )


def test_factory_owns_replay_spec_abi_version(monkeypatch) -> None:
    seen = {}

    class SentinelCapabilities:
        def __init__(
            self,
            replay_spec_api_version=999,
            supported_backend_topologies=(),
            supported_hooks=(),
            supports_disaggregated_attention_dp=False,
            **_kwargs,
        ):
            seen["version"] = replay_spec_api_version
            seen[
                "supports_disaggregated_attention_dp"
            ] = supports_disaggregated_attention_dp
            self.replay_spec_api_version = replay_spec_api_version
            self.supported_backend_topologies = supported_backend_topologies
            self.supported_hooks = supported_hooks

    monkeypatch.setattr(simulation, "RunnerCapabilities", SentinelCapabilities)

    simulation.DynamoReplayRunnerFactory().capabilities()

    assert simulation._REPLAY_SPEC_API_VERSION == 1
    assert seen["version"] == 1
    assert seen["supports_disaggregated_attention_dp"] is True


@pytest.mark.parametrize("supported", [False, True])
def test_agentic_capabilities_follow_engine_support_in_offline_mode(
    monkeypatch, supported
):
    native = replace(
        simulation.EngineReplayRunnerFactory().capabilities(),
        supports_agentic_host_offload=supported,
        supports_agentic_snapshots=supported,
        supports_agentic_warmup=supported,
        supports_agentic_live_warmup=supported,
        supports_agentic_profile=supported,
        supports_state_cache=supported,
        supports_weka_client=supported,
        supports_weka_chat_template=supported,
    )
    monkeypatch.setattr(
        simulation.EngineReplayRunnerFactory, "capabilities", lambda self: native
    )
    capabilities = simulation.DynamoReplayRunnerFactory().capabilities()
    assert capabilities.supported_execution_modes == ("offline",)
    assert capabilities.supports_agentic_host_offload is supported
    assert capabilities.supports_agentic_snapshots is supported
    assert capabilities.supports_agentic_warmup is supported
    assert capabilities.supports_agentic_live_warmup is supported
    assert capabilities.supports_agentic_profile is supported
    assert capabilities.supports_state_cache is supported
    assert capabilities.supports_weka_client is supported
    assert capabilities.supports_weka_chat_template is supported
    # Dynamo's composed runtime retains its pre-existing HBM speculation support.
    assert capabilities.supports_agentic_speculative_decoding


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("alias", ["aic_nextn", "nextn", "speculation"])
def test_agentic_speculation_capability_does_not_bypass_g2_scope(nested, alias):
    rank = {
        "engine_type": "vllm",
        "native_host_offload": {"num_host_blocks": 8},
        alias: {"nextn": 2} if alias == "speculation" else 2,
    }
    deployment = replace(
        _agg_deployment(),
        num_workers=1,
        agg_engine_args={"rank": rank} if nested else rank,
    )
    spec = ReplaySpec(
        backend_deployment=deployment,
        workload={"trace_format": "weka", "agentic_lanes": 1},
        goal={"target": "throughput"},
    )
    capabilities = simulation.DynamoReplayRunnerFactory().capabilities()
    # A depth written as aic_nextn or nextn is refused with host offload by a
    # general check, before the agentic G2 check that refuses the other form.
    # Each pattern is the start of the AISim message from its own check, so a
    # refusal from the other check fails the test.
    refusal = (
        "^agentic host offload requires canonical mtp speculation"
        " or speculative decoding disabled"
        if alias == "speculation"
        else "^native_host_offload with speculative decoding"
        " requires canonical mtp speculation"
    )
    with pytest.raises(ValueError, match=refusal):
        capabilities.require_compatible(spec)
    rank.pop("native_host_offload")
    capabilities.require_compatible(spec)


@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    "speculation", [{"aic_nextn": 2}, {"decode_speedup_ratio": 2.0}]
)
def test_hbm_agentic_speculation_runs_through_native_replay(tmp_path, speculation):
    trace = tmp_path / "hbm-agentic.jsonl"
    trace.write_text(
        json.dumps(
            {
                "id": "hbm-play",
                "models": ["target-model"],
                "block_size": 4,
                "hash_id_scope": "local",
                "requests": [
                    {
                        "t": 0,
                        "type": "s",
                        "model": "target-model",
                        "in": 4,
                        "out": 7,
                        "hash_ids": [1],
                        "api_time": 0.1,
                    }
                ],
            }
        )
        + "\n"
    )
    base_args = {
        "engine_type": "vllm",
        "block_size": 4,
        "num_gpu_blocks": 8,
        "max_num_batched_tokens": 16,
        "max_num_seqs": 1,
        "timing_model": {"type": "fixed", "prefill_ms": 2, "decode_ms": 8},
    }
    spec = ReplaySpec(
        backend_deployment=replace(
            _agg_deployment(), num_workers=1, agg_engine_args=base_args
        ),
        workload={
            "source_type": "trace",
            "load_type": "trace_timestamps",
            "trace_format": "weka",
            "trace_path": str(trace),
            "trace_block_size": 4,
            "agentic_lanes": 1,
        },
        goal={"target": "throughput"},
    )
    runner = simulation.DynamoReplayRunnerFactory().create(0)
    baseline = runner.run(spec)
    accelerated = runner.run(
        replace(
            spec,
            backend_deployment=replace(
                spec.backend_deployment, agg_engine_args={**base_args, **speculation}
            ),
        )
    )
    assert baseline.metrics["completed_requests"] == 1
    assert accelerated.metrics["completed_requests"] == 1
    assert accelerated.metrics["total_output_tokens"] == 7
    assert accelerated.metrics["duration_ms"] < baseline.metrics["duration_ms"]


def _write_weka_trace(path, block_size):
    """Three short plays; the first spawns a subagent that its next turn joins."""

    def request(t, hashes, out=2):
        return {
            "t": t,
            "type": "s",
            "model": "source-model",
            "in": block_size * len(hashes),
            "out": out,
            "api_time": 0.5,
            "hash_ids": hashes,
        }

    subagent = {
        "t": 3.0,
        "type": "subagent",
        "agent_id": "worker",
        "subagent_type": "Explore",
        "duration_ms": 2000,
        "status": "completed",
        "requests": [request(3.5, [10, 11]), request(4.5, [10, 11, 12])],
    }
    plays = {
        "alpha": [request(0.0, [1, 2]), request(2.0, [1, 2, 3]), subagent],
        "beta": [request(0.0, [20, 21, 22], 3), request(1.5, [20, 21, 22, 23], 3)],
        "gamma": [request(0.0, [30]), request(0.8, [30, 31])],
    }
    path.write_text(
        "".join(
            json.dumps(
                {
                    "id": play,
                    "block_size": block_size,
                    "hash_id_scope": "local",
                    "requests": requests,
                }
            )
            + "\n"
            for play, requests in plays.items()
        )
    )


@pytest.mark.timeout(30)
def test_agentic_replay_matches_the_engine_stack(tmp_path):
    """An AgentX workload on a state-cache engine replays behind the KV router as on
    the engine stack.

    The engine stack has no router hook. With one worker, the KV router must leave
    every per-request record unchanged apart from its own overlap scores.
    """

    block_size = 64
    trace = tmp_path / "agentic.jsonl"
    _write_weka_trace(trace, block_size)
    engine_args = {
        "engine_type": "vllm",
        "block_size": block_size,
        "num_gpu_blocks": 64,
        "kv_cache_bytes_per_token": 128,
        "prefix_match_unit": block_size,
        "state_cache": {"bytes_per_request": 196608},
        "max_num_batched_tokens": 512,
        "max_num_seqs": 8,
        "timing_model": {"type": "fixed", "prefill_ms": 2, "decode_ms": 8},
    }
    spec = ReplaySpec(
        backend_deployment=replace(
            _agg_deployment(), num_workers=1, agg_engine_args=engine_args
        ),
        workload={
            "source_type": "trace",
            "load_type": "trace_timestamps",
            "trace_format": "weka",
            "trace_path": str(trace),
            "weka_client": "agentx",
            "weka_chat_template": {
                "request_tokens": 5,
                "user_tokens": 7,
                "assistant_tokens": 6,
                "tail_tokens": 2,
                "append_tail_tokens": 1,
            },
            "agentic_lanes": 8,
            "agentic_snapshot": {"seed": 42},
            "agentic_warmup": True,
            "agentic_warmup_policy": "live_trajectory_v1",
            # At 1 s the global cap makes the primer idle cap bind; a different
            # tree cap catches reading the wrong field.
            "agentic_profile": {
                "duration_seconds": 20.0,
                "tree_idle_cap_seconds": 5.0,
                "global_idle_cap_seconds": 1.0,
            },
        },
        goal={"target": "throughput"},
    )
    routed = replace(
        spec,
        adapters={
            "dynamo.router": AdapterReplaySpec(
                runtime_hooks=(
                    RuntimeHookSpec(
                        provider="dynamo.router",
                        kind="placement_policy",
                        api_version=1,
                        # prefix_match_unit does not export KV events, so the
                        # router keeps its approximate index, as in production.
                        config={
                            "router_mode": "kv_router",
                            "router_config": {"use_kv_events": False},
                        },
                    ),
                )
            )
        },
    )
    requirements = ReplayOutputRequirements(capture_per_request=True)
    dynamo = (
        simulation.DynamoReplayRunnerFactory()
        .create(0)
        .run(routed, output_requirements=requirements)
    )
    engine = (
        simulation.EngineReplayRunnerFactory()
        .create(0)
        .run(spec, output_requirements=requirements)
    )

    # Only the router's own scores differ: the engine stack routes without
    # scoring, so it reports no overlap.
    router_scores = {
        "reported_overlap_tokens",
        "selected_overlap_blocks",
        "best_available_overlap_blocks",
        "overlap_regret_blocks",
    }

    def without_router_scores(records):
        return [
            {
                **record,
                "routing_history": [
                    {k: v for k, v in hop.items() if k not in router_scores}
                    for hop in record["routing_history"]
                ],
            }
            for record in records
        ]

    records = dynamo.metadata["native_report"]["per_request"]
    assert without_router_scores(records) == without_router_scores(
        engine.metadata["native_report"]["per_request"]
    )
    assert len(records) > 100
    # The router matched shared prefixes. Without the KV router (the hook not
    # reaching native replay) the score is null and this fails.
    assert any(
        (hop["selected_overlap_blocks"] or 0) > 0
        for record in records
        for hop in record["routing_history"]
    )
    assert dynamo.metadata["agentic_phases"] == engine.metadata["agentic_phases"]
    assert dynamo.metadata["agentic_phases"]["warmup_policy"] == "live_trajectory_v1"
    # Wall-clock rates differ between the runs.
    shared = dynamo.metrics.keys() & engine.metrics.keys()
    shared -= {
        "wall_time_ms",
        "processed_tokens_per_s",
        "processed_output_tokens_per_s",
    }
    assert {k: dynamo.metrics[k] for k in shared} == {
        k: engine.metrics[k] for k in shared
    }


def test_goodput_goal_fails_closed_when_replay_omits_metric(monkeypatch) -> None:
    monkeypatch.setattr(
        simulation,
        "run_trace_replay",
        lambda **kwargs: _report({"output_throughput_tok_s": 42.0}),
    )
    spec = ReplaySpec(
        backend_deployment=_agg_deployment(),
        workload={"trace_path": "tiny.jsonl"},
        goal={
            "target": "goodput_per_gpu",
            "sla": {"ttft_ms": 100.0, "itl_ms": 20.0},
        },
    )

    with pytest.raises(RuntimeError, match="did not emit goodput"):
        simulation.DynamoReplayRunnerFactory().create(0).run(spec)


def test_planner_bootstrap_preserves_each_canonical_role_identity(tmp_path):
    from dynamo.replay.planner import _ais_session_kwargs

    for name in ("custom-p", "custom-d"):
        (tmp_path / name).mkdir()
    prefill = {
        "model": "model-p",
        "system": "gpu-p",
        "backend": "vllm",
        "worker_type": "prefill",
        "systems_paths": [str(tmp_path / "custom-p")],
        "estimator_config": {"correction": {"enabled": False}},
    }
    decode = {
        "model": "model-d",
        "system": "gpu-d",
        "backend": "sglang",
        "worker_type": "decode",
        "systems_paths": [str(tmp_path / "custom-d")],
    }
    for config in (prefill, decode):
        args = {
            "engine": {
                "timing_model": {
                    "type": "external",
                    "provider": "ais",
                    "config": config,
                }
            }
        }
        assert _ais_session_kwargs(None, args) == {"config": config}
        fallback = _ais_session_kwargs(
            config, {"engine": {"worker_type": config["worker_type"]}}
        )["config"]
        for field in ("model", "system", "backend", "worker_type", "systems_paths"):
            assert fallback[field] == config[field]
        if "estimator_config" in config:
            assert fallback["estimator_config"]["correction"]["enabled"] is False


def test_public_prediction_bootstrap_prefers_canonical_worker_policy():
    from pathlib import Path

    import yaml
    from aisim.compiler import prediction_to_replay_spec
    from aisim.config.cli import CorePredictionConfig

    from dynamo.replay.planner import _ais_session_kwargs

    path = (
        Path(__file__).parent
        / "e2e/configs/unified_cli/predict/dynamo/08-synthetic-throughput-planner.yaml"
    )
    raw = yaml.safe_load(path.read_text())
    raw.pop("planner")
    raw["engine"].update(estimation_mode="op_level", database_mode="SOL")
    raw["engine"]["workers"]["aggregated"]["timing"] = {"type": "default"}
    deployment = prediction_to_replay_spec(
        CorePredictionConfig.model_validate(raw)
    ).backend_deployment
    args = simulation.DynamoReplayRunner._engine_args(deployment, "aggregated")
    metadata = deployment.performance_model_metadata["aggregated"]["config"]
    assert "model" in metadata
    config = _ais_session_kwargs(metadata, args)["config"]
    assert config == args["engine"]["timing_model"].get("config")
    assert config["database_mode"] == "SOL"
    assert config["estimation_mode"] == "op_level"
    assert config["systems_paths"]


@pytest.mark.parametrize(
    "timing",
    [
        {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
        {"type": "polynomial"},
    ],
)
def test_custom_timing_uses_shared_capacity_resolution(monkeypatch, timing):
    import aisim.capacity

    calls = []

    def capacity_lookup(**kwargs):
        calls.append(kwargs)
        return 4096

    monkeypatch.setattr(aisim.capacity, "estimate_num_gpu_blocks", capacity_lookup)
    args = _launch_config(
        {
            "engine_type": "vllm",
            "aic_backend": "vllm",
            "aic_model_path": "/unused/model",
            "aic_system": "unused-gpu",
            "aic_tp_size": 2,
            "aic_attention_dp_size": 2,
            "timing_model": timing,
        }
    )
    assert args["engine"]["num_gpu_blocks"] == 4096
    assert len(calls) == 1
    assert args["dp_size"] == 2
    assert args["tensor_parallel_size"] == 2
    assert args["engine"]["timing_model"].get("config") is None


@pytest.mark.parametrize(
    "timing",
    [
        {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
        {"type": "polynomial"},
    ],
)
def test_compiled_custom_timing_consumes_capacity_only_fields(timing):
    from pathlib import Path

    import yaml
    from aisim.compiler import prediction_to_replay_spec
    from aisim.config.cli import CorePredictionConfig

    path = (
        Path(__file__).parent
        / "e2e/configs/unified_cli/predict/dynamo/07-synthetic-ais-router.yaml"
    )
    raw = yaml.safe_load(path.read_text())
    raw.pop("router")
    raw["engine"]["backend_version"] = "current"
    worker = raw["engine"]["workers"]["aggregated"]
    worker["timing"] = timing
    worker["kv_cache"]["capacity"] = {
        "type": "default",
        "cuda_graph_reserved_bytes": 4096,
    }
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))
    payload = spec.backend_deployment.agg_engine_args
    assert payload["cuda_graph_reserved_bytes"] == 4096
    assert payload["num_gpu_blocks"] > 0
    args = simulation.DynamoReplayRunner._engine_args(
        spec.backend_deployment, "aggregated"
    )
    assert args["engine"]["num_gpu_blocks"] == payload["num_gpu_blocks"]
    assert args["engine"]["timing_model"].get("config") is None
    report = simulation.DynamoReplayRunnerFactory().create(0).run(spec)
    assert report.metrics["completed_requests"] == raw["traffic"]["stop"]["requests"]


@pytest.mark.parametrize("nested", [False, True])
def test_shared_g2_launch_config_preserves_layout_and_link_controls(nested):
    host = {
        "scope": "cluster_shared",
        "num_host_blocks": 12,
        "d2h_bandwidth_gbps": 7.0,
        "h2d_bandwidth_gbps": 5.0,
        "latency_to_first_byte_ms": 0.3,
        "shared_d2h_bandwidth_gbps": 9.0,
        "shared_h2d_bandwidth_gbps": 11.0,
    }
    raw = {
        "engine_type": "vllm",
        "aic_model_path": "original-model",
        "block_size": 4,
        "num_gpu_blocks": 3,
        "tensor_parallel_size": 2,
        "kv_cache_bytes_per_token": 250_000,
        "timing_model": {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
        "native_host_offload": host,
    }
    materialized = materialize_engine_launch_config("vllm", "", {}, raw, "aggregated")
    if nested:
        raw = {
            "dp_size": materialized["dp_size"],
            "tensor_parallel_size": materialized["tensor_parallel_size"],
            "rank": materialized["engine"],
        }
    config = _launch_config(raw)
    engine = config["engine"]
    assert (
        engine["native_host_offload"] == materialized["engine"]["native_host_offload"]
    )
    assert engine["native_host_offload"].items() >= host.items()
    assert config["tensor_parallel_size"] == 2
    assert engine["kv_cache_bytes_per_token"] == 250_000
    assert "rank" not in config


@pytest.mark.parametrize(
    "rank, message",
    [
        ({"backend": "vllm", "engine_type": "sglang"}, "unknown field `engine_type`"),
        (
            {"kv_transfer_bytes_per_token": 16, "kv_bytes_per_token": 32},
            "duplicate field `kv_transfer_bytes_per_token`",
        ),
    ],
)
def test_nested_engine_arguments_reject_conflicting_aliases(rank, message):
    with pytest.raises(ValueError, match=message):
        _launch_config(
            {
                "rank": {
                    "num_gpu_blocks": 3,
                    "timing_model": {
                        "type": "fixed",
                        "prefill_ms": 1.0,
                        "decode_ms": 1.0,
                    },
                    **rank,
                }
            }
        )


@pytest.mark.parametrize("configured_block_size", [None, 128])
def test_shared_g2_layout_matches_canonical_engine_geometry(configured_block_size):
    payload = {
        "engine_type": "vllm",
        "num_gpu_blocks": 3,
        "kv_cache_bytes_per_token": 1024,
        "kv_bytes_per_token": 4096,
        "native_host_offload": {"scope": "cluster_shared", "num_host_blocks": 8},
        "timing_model": {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
    }
    if configured_block_size is not None:
        payload["block_size"] = configured_block_size
    engine = _launch_config(payload)["engine"]
    layout = json.loads(engine["native_host_offload"]["kv_layout_id"])

    assert (
        engine["block_size"]
        == layout["block_size"]
        == (64 if configured_block_size is None else configured_block_size)
    )
    # Physical G2 storage and P/D transfer sizes remain independent.
    assert engine["kv_cache_bytes_per_token"] == layout["bytes_per_token"] == 1024
    assert engine["kv_transfer_bytes_per_token"] == 4096


@pytest.mark.parametrize(
    "geometry, message",
    [
        ({}, "requires kv_cache_bytes_per_token"),
        ({"kv_cache_bytes_per_token": None}, "requires kv_cache_bytes_per_token"),
        ({"kv_cache_bytes_per_token": 0}, "kv_cache_bytes_per_token must be positive"),
        ({"kv_cache_bytes_per_token": -1}, "expected usize"),
        ({"kv_cache_bytes_per_token": True}, "expected usize"),
    ],
)
def test_shared_g2_launch_requires_resolved_physical_cache_geometry(geometry, message):
    # The CLI resolves model geometry first. Canonical replay inputs must supply
    # physical G2 bytes explicitly, independently of optional handoff bytes.
    with pytest.raises(ValueError, match=message):
        _launch_config(
            {
                "num_gpu_blocks": 3,
                "kv_bytes_per_token": 4096,
                "native_host_offload": {
                    "scope": "cluster_shared",
                    "num_host_blocks": 8,
                },
                "timing_model": {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
                **geometry,
            }
        )


@pytest.mark.parametrize("backend", ["sglang", "trtllm"])
def test_shared_g2_launch_rejects_unsupported_backend(backend):
    with pytest.raises(
        ValueError, match="native_host_offload is supported only for backend=vllm"
    ):
        _launch_config(
            {
                "engine_type": backend,
                "num_gpu_blocks": 3,
                "kv_cache_bytes_per_token": 1024,
                "native_host_offload": {
                    "scope": "cluster_shared",
                    "num_host_blocks": 8,
                },
                "timing_model": {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
            }
        )


@pytest.fixture
def native_calls(monkeypatch) -> list[dict]:
    """The keyword arguments of each native replay call; the stand-in raises."""
    calls: list[dict] = []

    def record(*_args, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("recorded")

    monkeypatch.setattr(replay_api, "_run_mocker_trace_replay", record)
    return calls


def _replay_with_router_hook(deployment, **hook_config) -> ReplaySpec:
    config = {
        "router_mode": "kv_router",
        "router_config": {"router_prefill_load_model": "ais"},
        **hook_config,
    }
    hook = RuntimeHookSpec(
        provider="dynamo.router", kind="placement_policy", api_version=1, config=config
    )
    return ReplaySpec(
        backend_deployment=deployment,
        workload={"trace_path": "tiny.jsonl", "trace_format": "dynamo"},
        goal={"target": "throughput"},
        adapters={"dynamo.router": AdapterReplaySpec(runtime_hooks=(hook,))},
    )


def _with_ais_perf_model(deployment, role: str) -> BackendDeploymentSpec:
    """Return ``deployment`` with an AIS perf model on the engine of ``role``."""
    name = "agg_engine_args" if role == "aggregated" else f"{role}_engine_args"
    engine_args = {
        **getattr(deployment, name),
        # Given so that the launch config needs no model lookup.
        "num_gpu_blocks": 1024,
        "timing_model": {
            "type": "external",
            "provider": "ais",
            "config": {**IDENTITY, "worker_type": role},
        },
    }
    return replace(deployment, **{name: engine_args})


# The engine whose perf model the router reads, in each deployment mode.
_ROUTED_ENGINES = pytest.mark.parametrize(
    ("deployment", "role"),
    [(_agg_deployment(), "aggregated"), (_disagg_deployment(), "prefill")],
    ids=["agg", "disagg"],
)


def test_router_hook_mapping_reaches_native_trace_call(native_calls) -> None:
    replay = _replay_with_router_hook(
        _agg_deployment(), ais_perf_config=AGGREGATED_ENTRY
    )

    with pytest.raises(RuntimeError, match="recorded"):
        simulation.DynamoReplayRunnerFactory().create(0).run(replay)

    (call,) = native_calls
    assert (
        call["ais_perf_config"].to_dict()
        == AisPerfConfig(config=AGGREGATED_ENTRY).to_dict()
    )


@_ROUTED_ENGINES
def test_use_engine_marker_fills_router_config_from_engine(
    deployment, role, native_calls
) -> None:
    deployment = _with_ais_perf_model(deployment, role)
    replay = _replay_with_router_hook(
        deployment, ais_perf_config=None, ais_perf_config_from_engine=True
    )

    with pytest.raises(RuntimeError, match="recorded"):
        simulation.DynamoReplayRunnerFactory().create(0).run(replay)

    (call,) = native_calls
    router_config = call["ais_perf_config"].to_dict()
    # What the deployment writes for the engine of that role.
    written = {**IDENTITY, "worker_type": role}
    assert {key: router_config[key] for key in written} == written
    # The rest is the engine's config too.
    engine_config = performance_config(
        simulation.DynamoReplayRunner._engine_args(deployment, role)
    )
    assert router_config == AisPerfConfig(config=engine_config).to_dict()


@_ROUTED_ENGINES
def test_use_engine_marker_without_engine_perf_model_error(
    deployment, role, native_calls
) -> None:
    replay = _replay_with_router_hook(deployment, ais_perf_config_from_engine=True)

    with pytest.raises(
        ValueError,
        match=r"^router\.ais_perf_model: \{use: engine\} needs an AIS perf model on "
        f"the {role} engine; it has none$",
    ):
        simulation.DynamoReplayRunnerFactory().create(0).run(replay)

    assert native_calls == []


@pytest.mark.parametrize(
    ("hook_config", "error", "message"),
    [
        ({"ais_perf_config_from_engine": False}, TypeError, "must be true or absent"),
        ({"ais_perf_config_from_engine": 1}, TypeError, "must be true or absent"),
        (
            {"ais_perf_config": AGGREGATED_ENTRY, "ais_perf_config_from_engine": True},
            ValueError,
            "has both ais_perf_config and ais_perf_config_from_engine",
        ),
    ],
    ids=["false", "one", "with mapping"],
)
def test_use_engine_marker_must_be_true_and_without_mapping(
    hook_config, error, message, native_calls
) -> None:
    replay = _replay_with_router_hook(_agg_deployment(), **hook_config)

    with pytest.raises(error, match=message):
        simulation.DynamoReplayRunnerFactory().create(0).run(replay)

    assert native_calls == []


def _canonical_mtp_host_offload_spec():
    from pathlib import Path

    from aisim.compiler import prediction_to_replay_spec
    from aisim.config.cli import CorePredictionConfig

    model_dir = str(
        Path(__file__).parent / "e2e/configs/unified_cli/fixtures/tiny-model"
    )
    cfg = CorePredictionConfig.model_validate(
        {
            "traffic": {
                "source": {
                    "type": "synthetic",
                    "input_tokens": 128,
                    "output_tokens": 16,
                },
                "load": {"type": "concurrency", "concurrency": 2},
                "stop": {"requests": 4},
            },
            "engine": {
                "mode": "disaggregated",
                "model": model_dir,
                "hardware": "h200_sxm",
                "backend": "vllm",
                "speculation": {
                    "kind": "mtp",
                    "params": {"depth": 3},
                    "expected_accepted_tokens": 2.0,
                },
                "context_length": 2048,
                "workers": {
                    "prefill": {
                        "parallelism": {
                            "replicas": 1,
                            "tensor": 1,
                            "pipeline": 1,
                            "attention_data": 1,
                            "moe_tensor": 1,
                            "moe_expert": 1,
                        },
                        "scheduler": {"max_batched_tokens": 8192, "max_sequences": 32},
                        "kv_cache": {
                            "block_size": 64,
                            "prefix_caching": True,
                            "bytes_per_token": 4096,
                            "capacity": {"type": "fixed", "blocks": 128},
                            "host_offload": {
                                "scope": "cluster_shared",
                                "num_host_blocks": 64,
                                "shared_d2h_bandwidth_gbps": 50.0,
                                "shared_h2d_bandwidth_gbps": 50.0,
                            },
                        },
                        "timing": {"type": "default"},
                    },
                    "decode": {
                        "parallelism": {
                            "replicas": 1,
                            "tensor": 1,
                            "pipeline": 1,
                            "attention_data": 1,
                            "moe_tensor": 1,
                            "moe_expert": 1,
                        },
                        "scheduler": {"max_batched_tokens": 8192, "max_sequences": 32},
                        "kv_cache": {
                            "block_size": 64,
                            "prefix_caching": True,
                            "bytes_per_token": 4096,
                            "capacity": {"type": "fixed", "blocks": 128},
                        },
                        "timing": {"type": "default"},
                    },
                },
            },
        }
    )
    return prediction_to_replay_spec(cfg)


def test_canonical_mtp_speculation_and_host_offload_are_supported() -> None:
    engine_caps = simulation.EngineReplayRunnerFactory().capabilities()
    dynamo_caps = simulation.DynamoReplayRunnerFactory().capabilities()
    assert (
        dynamo_caps.supports_generic_speculation
        is engine_caps.supports_generic_speculation
    )
    assert (
        dynamo_caps.supports_mtp_expected_acceptance
        is engine_caps.supports_mtp_expected_acceptance
    )
    assert (
        dynamo_caps.supports_mtp_host_offload is engine_caps.supports_mtp_host_offload
    )

    spec = _canonical_mtp_host_offload_spec()
    dynamo_caps.require_compatible(spec)

    prefill_args = simulation.DynamoReplayRunner._engine_args(
        spec.backend_deployment, "prefill"
    )
    decode_args = simulation.DynamoReplayRunner._engine_args(
        spec.backend_deployment, "decode"
    )
    assert prefill_args["engine"]["aic_nextn"] == 3
    assert prefill_args["engine"]["native_host_offload"]["scope"] == "cluster_shared"
    assert prefill_args["engine"]["timing_model"]["config"]["speculation"] == {
        "kind": "mtp",
        "params": {"depth": 3},
    }
    assert decode_args["engine"]["aic_nextn"] == 3
    assert decode_args["engine"]["timing_model"]["config"]["speculation"] == {
        "kind": "mtp",
        "params": {"depth": 3},
    }


def test_dynamo_replay_runs_canonical_mtp_with_host_offload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The mocker validates each rank's canonical MTP timing identity, which
    # resolves the depth through the AISimulate Python registry.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    spec = _canonical_mtp_host_offload_spec()
    report = simulation.DynamoReplayRunnerFactory().create(0).run(spec)
    assert report.metrics["completed_requests"] == 4.0
