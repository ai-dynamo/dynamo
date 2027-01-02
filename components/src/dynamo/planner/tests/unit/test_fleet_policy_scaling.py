# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``mpc_scaling`` and ``agent_scaling``: the whole-fleet scaling policies as
planner options, from the config to the builtin plugin's proposal."""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from aisim_core.sdk import ForwardPassPerfModelConfig
from pydantic import ValidationError

from dynamo.common.forward_pass_metrics import (
    ForwardPassMetrics,
    ScheduledRequestMetrics,
)
from dynamo.common.forward_pass_metrics import encode as encode_fpm
from dynamo.planner.config.decision_endpoint import decision_endpoint_origin
from dynamo.planner.config.fleet_bounds import (
    MAX_POLICY_FLEETS,
    feasible_decodes,
    feasible_fleet_count,
)
from dynamo.planner.config.planner_config import (
    AIS_PERF_MODEL_FROM_ENGINE,
    PlannerConfig,
)
from dynamo.planner.control_api import _MinimumEndpointValidationError
from dynamo.planner.core import agent_scaling, mpc_scaling
from dynamo.planner.core.agent_scaling import AgentAutoscaler, feasible_fleets
from dynamo.planner.core.base import NativePlannerBase
from dynamo.planner.core.frontend_feedback import FrontendFeedback
from dynamo.planner.core.live_signals import LiveSignals
from dynamo.planner.core.outcome_feedback import resident_workers
from dynamo.planner.core.types import (
    EngineCapabilities,
    PlannerEffects,
    ScalingDecision,
    ScheduledTick,
    TickInput,
    TrafficObservation,
    WorkerCapabilities,
    WorkerCounts,
)
from dynamo.planner.environment.state import DeploymentState
from dynamo.planner.errors import DeploymentValidationError
from dynamo.planner.offline.replay_adapter import ReplayPlannerAdapter
from dynamo.planner.offline.replay_signals import ReplaySignalFeeder
from dynamo.planner.plugins.builtins import policy_engines
from dynamo.planner.plugins.clock import VirtualClock
from dynamo.planner.plugins.orchestrator.engine_adapter import OrchestratorEngineAdapter
from dynamo.planner.plugins.transport.errors import PluginTimeoutError
from dynamo.planner.plugins.transport.in_process import InProcessTransport
from dynamo.planner.plugins.types import (
    ComponentTarget,
    ConstrainStageResponse,
    FpmData,
    ObservationData,
    OverrideResult,
    OverrideType,
    PipelineContext,
    ProposeStageRequest,
    TrafficMetrics,
    WorkerState,
)
from dynamo.planner.reconfiguration import candidate_config

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

MODEL = "decision-model"
ENDPOINT = "http://localhost"
# The tests here feed the policies replay telemetry; the frontend series
# are covered at the end of the file.
AGENT = {
    "enabled": True,
    "feedback": "telemetry",
    "base_url": ENDPOINT,
    "model": MODEL,
}
MPC = {"enabled": True, "feedback": "telemetry"}
FRONTEND_AGENT = {"enabled": True, "base_url": ENDPOINT, "model": MODEL}
PERF_MODEL = {"model": "Qwen/Qwen3-0.6B", "system": "h200_sxm", "backend": "vllm"}


def config(**settings):
    values = {
        "mode": "agg",
        "optimization_target": "sla",
        "ttft_ms": 100.0,
        "itl_ms": 20.0,
        "max_gpu_budget": 32,
        "served_model_name": "test",
        **settings,
    }
    return PlannerConfig(**values)


def capabilities(disagg=False):
    engine = EngineCapabilities(
        num_gpu=8, max_num_batched_tokens=8192, max_num_seqs=256, max_kv_tokens=400_000
    )
    return WorkerCapabilities(
        decode=engine, prefill=EngineCapabilities(num_gpu=4) if disagg else None
    )


def sample(
    at=0, *, p=0, d=1, starting_d=0, completed=0, good=0, gpu_seconds=0, pairs=()
):
    """One telemetry sample with completion feedback; ``p=0`` is aggregated."""
    return {
        "kind": "baseline" if at == 0 else "periodic",
        "sampled_at_ms": at * 1000,
        "interval_start_ms": max(0, at - 5) * 1000,
        "active_prefill_ids": list(range(p)),
        "starting_prefill_ids": [],
        "draining_prefill_ids": [],
        "active_decode_ids": list(range(d)),
        "starting_decode_ids": list(range(d, d + starting_d)),
        "draining_decode_ids": [],
        "traffic": {
            "avg_ttft_ms": 80.0,
            "ttft_count": len(pairs),
            "avg_itl_ms": 12.0,
            "itl_count": len(pairs),
        },
        "completion_feedback": {
            "schema_version": 1,
            "sla": {"ttft_ms": 100.0, "itl_ms": 20.0, "e2e_ms": None},
            "terminal_requests": completed,
            "completed_requests": completed,
            "good_requests": good,
            "good_requests_strict_itl": good,
            "gpu_seconds": gpu_seconds,
            "latency_samples": list(pairs),
            "latency_population": len(pairs),
        },
    }


def tick_input(at, *, workers=1, prefill=None, requests=50.0):
    return TickInput(
        now_s=at,
        traffic=TrafficObservation(duration_s=5.0, num_req=requests, isl=512, osl=128),
        worker_counts=WorkerCounts(
            ready_num_decode=workers,
            expected_num_decode=workers,
            ready_num_prefill=prefill,
            expected_num_prefill=prefill,
        ),
    )


def answering(choice=None, *, confidence=1.0, requests=None):
    """A decision endpoint that picks ``choice``, or the largest fleet."""

    def respond(request):
        payload = json.loads(request.content)
        if requests is not None:
            requests.append(payload)
        options = payload["questions"]["fleet"]["criteria"]
        picked = choice or max(options, key=lambda k: options[k]["decode_workers"])
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "answers": {
                    "fleet": {
                        "type": "choice",
                        "choice": picked,
                        "confidence": confidence,
                        "probabilities": {k: float(k == picked) for k in options},
                    }
                },
            },
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(respond), base_url=ENDPOINT)


@pytest.fixture
def agent_client(monkeypatch):
    """Make the agent policy talk to a stand-in endpoint; returns its requests."""
    requests = []
    monkeypatch.setattr(
        agent_scaling,
        "decision_http_client",
        lambda **_: answering(requests=requests),
    )
    return requests


@pytest.fixture
def stub_perf_model(monkeypatch, fake_engine_factory):
    """Take the estimator runtime out: a role's perf model config is the
    written one with the SDK's defaults, no native engine model is built, and
    the MPC plans with the roofline capacity model."""
    built = []
    fake_engine_factory.next_model = SimpleNamespace(
        diagnostics=lambda: {"source": "aic", "readiness": "ready"}
    )

    def role_config(role, written):
        return asdict(ForwardPassPerfModelConfig(**{**written, "worker_type": role}))

    def capacity_model(**kwargs):
        built.append(kwargs)
        return mpc_scaling.RooflineCapacityModel(
            max_kv_tokens=kwargs["max_kv_tokens"],
            max_num_seqs=kwargs["max_num_seqs"],
            max_batched_tokens=kwargs["max_batched_tokens"],
        )

    # Every module that resolves a role's config reads it through this name.
    for module in (
        "dynamo.planner.config.planner_config",
        "dynamo.planner.core.perf_model.ais_adapter",
        "dynamo.planner.plugins.builtins.policy_engines",
    ):
        monkeypatch.setattr(f"{module}.ais_perf_model_role_config", role_config)
    monkeypatch.setattr(policy_engines, "AISCapacityModel", capacity_model)
    return built


# ---- configuration ------------------------------------------------------- #


def test_the_policies_are_off_by_default_and_leave_a_saved_config_as_it_was():
    planner = config()

    assert planner.fleet_policy() is None
    assert planner.enable_throughput_scaling
    assert not {"mpc_scaling", "agent_scaling"} & planner.model_dump().keys()


def test_a_fleet_policy_runs_in_place_of_the_load_and_throughput_loops():
    planner = config(agent_scaling=AGENT)

    assert planner.fleet_policy() == "agent_scaling"
    assert planner.scaling_enabled()
    assert not planner.enable_load_scaling and not planner.enable_throughput_scaling


@pytest.mark.parametrize(
    "settings,message",
    [
        ({"enable_load_scaling": True}, "enable_load_scaling must be false"),
        ({"enable_throughput_scaling": True}, "enable_throughput_scaling must be"),
        ({"optimization_target": "throughput"}, "optimization_target='sla'"),
        ({"mode": "decode"}, "requires mode 'agg' or 'disagg'"),
        ({"max_gpu_budget": -1}, "requires max_gpu_budget"),
        (
            {
                "agent_scaling": {**AGENT, "adjustment_interval_seconds": 7},
                "scheduling": {"scale_interval_seconds": 5},
            },
            "multiple",
        ),
        ({"agent_scaling": {"enabled": True}}, "requires base_url and model"),
        ({"agent_scaling": {**AGENT, "base_url": ENDPOINT + "/v1"}}, "origin"),
        (
            {"agent_scaling": {**AGENT, "base_url": "http://host", "api_key_env": "K"}},
            "https",
        ),
        ({"agent_scaling": {**AGENT, "max_replicas": 2}, "min_endpoint": 3}, "minimum"),
        ({"mpc_scaling": {"enabled": True}}, "cannot both be enabled"),
        ({"agent_scaling": {**AGENT, "model": " "}}, "requires base_url and model"),
        ({"agent_scaling": {**AGENT, "timeout_seconds": float("inf")}}, "finite"),
        ({"agent_scaling": {**AGENT, "cold_start_seconds": float("inf")}}, "finite"),
        # The plugin call that makes the decision is cut off after 5 s.
        ({"agent_scaling": {**AGENT, "timeout_seconds": 5.0}}, "must be shorter"),
        # A tick far longer than the policy's interval never runs it.
        ({"scheduling": {"scale_interval_seconds": 1e12}}, "multiple"),
        (
            {
                "agent_scaling": {
                    **FRONTEND_AGENT,
                    "short_output_itl": "fail",
                }
            },
            "needs feedback 'telemetry'",
        ),
        (
            {
                "agent_scaling": FRONTEND_AGENT,
                "burst_scaling": {"signals": {"lag_scrapes": 2}},
            },
            "lag_scrapes must be 1",
        ),
        (
            {
                "mode": "disagg",
                "max_gpu_budget": -1,
                "agent_scaling": None,
                "ais_perf_model": PERF_MODEL,
                "mpc_scaling": {**MPC, "max_replicas": 1000},
            },
            "lower it or set max_gpu_budget",
        ),
    ],
)
def test_a_fleet_policy_refuses_a_config_it_cannot_run_under(
    settings, message, stub_perf_model
):
    values = {"agent_scaling": AGENT, **settings}
    with pytest.raises(ValidationError, match=message):
        config(**{name: value for name, value in values.items() if value is not None})


def test_the_fleet_limit_counts_the_minimum_endpoints(stub_perf_model):
    unbudgeted = {
        "mode": "disagg",
        "max_gpu_budget": -1,
        "ais_perf_model": PERF_MODEL,
        "mpc_scaling": {**MPC, "max_replicas": 317},
    }

    # 317 x 317 fleets from minimums of one, 316 x 316 from minimums of two.
    with pytest.raises(ValidationError, match="lower it or set max_gpu_budget"):
        config(**unbudgeted)
    assert config(**unbudgeted, min_endpoint=2).mpc_scaling.max_replicas == 317


def test_a_quoted_enabled_sets_the_tick_as_an_unquoted_one_does():
    quoted = config(
        agent_scaling={**AGENT, "enabled": "true", "adjustment_interval_seconds": 7}
    )

    assert quoted.agent_scaling.enabled is True
    assert quoted.scheduling.scale_interval_seconds == 7.0


@pytest.mark.parametrize(
    "settings,scale_interval",
    [
        ({}, 15.0),
        # The intervals of the loops that are off do not enter.
        ({"load_adjustment_interval_seconds": 10}, 15.0),
        ({"throughput_adjustment_interval_seconds": 7}, 15.0),
        ({"scheduling": {"scale_interval_seconds": 5}}, 5.0),
    ],
)
def test_the_pipeline_ticks_at_the_policys_interval(settings, scale_interval):
    planner = config(agent_scaling=AGENT, **settings)

    assert planner.scheduling.scale_interval_seconds == scale_interval


def test_mpc_scaling_needs_the_performance_model_of_the_engines():
    with pytest.raises(ValidationError, match="mpc_scaling requires ais_perf_model"):
        config(mpc_scaling={"enabled": True})


def test_mpc_scaling_validates_before_a_replay_adds_the_engines_model():
    written = {
        "mode": "agg",
        "optimization_target": "sla",
        "mpc_scaling": {"enabled": True},
    }

    planner = PlannerConfig.model_validate(
        written, context={AIS_PERF_MODEL_FROM_ENGINE: True}
    )

    assert planner.fleet_policy() == "mpc_scaling"
    assert planner.ais_perf_model is None
    # Every other rule of the policy still applies.
    with pytest.raises(ValidationError, match="optimization_target='sla'"):
        PlannerConfig.model_validate(
            {**written, "optimization_target": "throughput"},
            context={AIS_PERF_MODEL_FROM_ENGINE: True},
        )


# ---- the builtin plugins --------------------------------------------------- #


def test_the_engine_registers_the_policy_as_its_only_builtin(agent_client):
    engine = OrchestratorEngineAdapter(
        config(agent_scaling=AGENT), capabilities(), clock=VirtualClock()
    )

    plugins = engine._orchestrator._registry.all_plugins()
    assert [p.plugin_id for p in plugins] == ["builtin_agent_propose"]
    assert plugins[0].execution_interval_seconds == 15.0
    # No load loop runs beside it, and its ticks are decision ticks.
    first = engine.initial_tick(0.0)
    assert first.at_s == 15.0 and first.run_fleet_policy
    assert not first.run_load_scaling and not first.run_throughput_scaling
    callback, interval_s = engine.completion_feedback_request()
    assert callable(callback) and interval_s == 5.0


def test_an_engine_without_a_fleet_policy_asks_for_no_completion_feedback():
    engine = OrchestratorEngineAdapter(config(), capabilities(), clock=VirtualClock())

    assert engine.completion_feedback_request() is None


async def run_ticks(engine, steps, *, feedback=True, workers=1, prefill=None):
    """Tick ``engine`` at its scale interval, with telemetry every 5 s before
    each tick; returns the decode target and the diagnostics of every tick."""
    request = engine.completion_feedback_request()
    decisions, diagnostics, sampled = {}, [], 0
    tick = engine.initial_tick(0.0)
    for _ in range(steps):
        at = tick.at_s
        while feedback and sampled <= at:
            request[0](sample(sampled, p=prefill or 0, d=workers))
            sampled += 5
        effects = await engine.tick(
            tick, tick_input(at, workers=workers, prefill=prefill)
        )
        if effects.scale_to is not None:
            decisions[at] = effects.scale_to.num_decode
        diagnostics.append(effects.diagnostics)
        tick = effects.next_tick
    await engine.shutdown()
    return decisions, diagnostics


async def test_the_agent_policy_scales_the_fleet_the_model_chooses(agent_client):
    engine = OrchestratorEngineAdapter(
        config(agent_scaling=AGENT), capabilities(), clock=VirtualClock()
    )

    decisions, _ = await run_ticks(engine, 1)

    assert decisions == {15.0: 2}
    (request,) = agent_client
    state = request["state"]
    assert state["policy_contract"] == agent_scaling.POLICY_CONTRACT
    assert state["context"]["gpu_budget"] == 32
    assert state["context"]["engines"]["aggregate"]["gpus_per_worker"] == 8
    assert set(request["questions"]["fleet"]["criteria"]) == {"p=0,d=1", "p=0,d=2"}


async def test_a_policy_without_completion_feedback_proposes_no_fleet(agent_client):
    engine = OrchestratorEngineAdapter(
        config(agent_scaling=AGENT), capabilities(), clock=VirtualClock()
    )

    decisions, diagnostics = await run_ticks(engine, 3, feedback=False)

    assert decisions == {} and agent_client == []
    assert all(
        "agent_scale_no_feedback" in tick.short_circuit_reason for tick in diagnostics
    )


async def test_a_failed_decision_holds_the_fleet_and_is_recorded_with_the_tick(
    monkeypatch,
):
    calls = []

    def refuse(request):
        calls.append(request)
        return httpx.Response(503)

    monkeypatch.setattr(
        agent_scaling,
        "decision_http_client",
        lambda **_: httpx.AsyncClient(
            transport=httpx.MockTransport(refuse), base_url=ENDPOINT
        ),
    )
    engine = OrchestratorEngineAdapter(
        config(agent_scaling=AGENT), capabilities(), clock=VirtualClock()
    )

    decisions, diagnostics = await run_ticks(engine, 3)

    assert decisions == {}
    # One call per interval: the failure does not bring the next one forward.
    assert len(calls) == 3
    for tick in diagnostics:
        assert tick.execute_action == "skip_short_circuit"
        assert "agent_scale_failed" in tick.short_circuit_reason


def test_telemetry_sampled_more_often_is_joined_into_the_policys_interval(
    agent_client,
):
    # A replay that captures telemetry every second hands the policy those
    # samples: it still reads one per 5 s.
    engine = OrchestratorEngineAdapter(
        config(agent_scaling=AGENT), capabilities(), clock=VirtualClock()
    )
    callback, _ = engine.completion_feedback_request()
    feedback = engine._builtins["agent_propose"]._policy()._policy.feedback
    callback(sample(0))
    for second in range(1, 6):
        callback(
            {
                **sample(
                    second, completed=2 * second, good=second, pairs=[(90.0, 12.0)]
                ),
                "interval_start_ms": (second - 1) * 1000,
            }
        )
        assert (feedback.latest["sampled_at_ms"] == 5000) is (second == 5)

    interval = feedback.latest_interval
    assert (interval.start_s, interval.end_s) == (0.0, 5.0)
    assert (interval.completed, interval.good) == (10, 5)
    assert len(feedback.latest["completion_feedback"]["latency_samples"]) == 5


def test_joined_latency_pairs_count_for_the_requests_they_stand_for(agent_client):
    engine = OrchestratorEngineAdapter(
        config(agent_scaling=AGENT), capabilities(), clock=VirtualClock()
    )
    callback, _ = engine.completion_feedback_request()
    feedback = engine._builtins["agent_propose"]._policy()._policy.feedback
    callback(sample(0))
    fast, slow = (50.0, 12.0), (500.0, 12.0)
    # 6,400 fast requests in the first second, then 16 slow ones a second:
    # each second keeps at most 64 pairs.
    completed = 0
    for second in range(1, 6):
        requests, pair = (6400, fast) if second == 1 else (16, slow)
        completed += requests
        joined = sample(second, completed=completed, pairs=[pair] * min(64, requests))
        joined["interval_start_ms"] = (second - 1) * 1000
        joined["completion_feedback"]["latency_population"] = requests
        callback(joined)

    kept = feedback.latest["completion_feedback"]
    assert kept["latency_population"] == 6464
    assert len(kept["latency_samples"]) == 64
    # 99% of the requests were fast, not the half of the pairs that were.
    assert [tuple(pair) for pair in kept["latency_samples"]].count(fast) in (63, 64)


@pytest.mark.parametrize("first", ["fast", "slow"])
def test_joined_latency_pairs_do_not_follow_a_pattern_in_the_requests(
    agent_client, first
):
    engine = OrchestratorEngineAdapter(
        config(agent_scaling=AGENT), capabilities(), clock=VirtualClock()
    )
    callback, _ = engine.completion_feedback_request()
    feedback = engine._builtins["agent_propose"]._policy()._policy.feedback
    callback(sample(0))
    fast, slow = (20.0, 12.0), (200.0, 12.0)
    # 128 requests in 5 s, a fast and a slow one in turn. Every second keeps
    # the pairs of all its requests, so 64 are drawn from 128 of one weight.
    turn = (fast, slow) if first == "fast" else (slow, fast)
    requests = [turn[index % 2] for index in range(128)]
    for second in range(1, 6):
        ended = second * 128 // 5
        joined = sample(
            second, completed=ended, pairs=requests[(second - 1) * 128 // 5 : ended]
        )
        joined["interval_start_ms"] = (second - 1) * 1000
        callback(joined)

    kept = [
        tuple(pair)
        for pair in feedback.latest["completion_feedback"]["latency_samples"]
    ]
    assert len(kept) == 64
    # Half of the requests were fast, whichever came first. A draw of every
    # other request keeps the fast ones alone, or none of them.
    assert 20 <= kept.count(fast) <= 44


def test_telemetry_sampled_less_often_is_refused(agent_client):
    engine = OrchestratorEngineAdapter(
        config(agent_scaling=AGENT), capabilities(), clock=VirtualClock()
    )
    callback, _ = engine.completion_feedback_request()
    callback(sample(0))

    with pytest.raises(ValueError, match="add up to 10 s"):
        callback({**sample(10), "interval_start_ms": 0})


async def test_an_unexpected_error_in_a_policy_is_a_failed_plugin_call(
    agent_client, monkeypatch
):
    engine = OrchestratorEngineAdapter(
        config(agent_scaling=AGENT), capabilities(), clock=VirtualClock()
    )

    async def defect(*_):
        raise KeyError("a defect, not a decision that failed")

    monkeypatch.setattr(agent_scaling.AgentAutoscaler, "tick", defect)

    _, diagnostics = await run_ticks(engine, 1)

    # Not a rejected proposal: the pipeline counts a failed call.
    assert diagnostics[0].short_circuit_reason == ""


async def test_a_runtime_change_of_the_budget_rebuilds_the_policy(agent_client):
    planner = config(agent_scaling=AGENT, max_gpu_budget=16)
    engine = OrchestratorEngineAdapter(planner, capabilities(), clock=VirtualClock())
    callback, _ = engine.completion_feedback_request()
    plugin = engine._builtins["agent_propose"]
    tick = engine.initial_tick(0.0)
    for at in (0, 5, 10, 15):
        callback(sample(at, d=2))
    effects = await engine.tick(tick, tick_input(15.0, workers=2))
    first = plugin._policy()
    # 16 GPUs hold two 8-GPU workers: a third is not among the options.
    assert "p=0,d=3" not in agent_client[-1]["questions"]["fleet"]["criteria"]

    planner.max_gpu_budget = 32
    for at in (20, 25, 30):
        callback(sample(at, d=2))
    effects = await engine.tick(effects.next_tick, tick_input(30.0, workers=2))
    await engine.shutdown()

    assert plugin._policy() is not first
    assert effects.scale_to.num_decode == 3
    assert "p=0,d=3" in agent_client[-1]["questions"]["fleet"]["criteria"]


async def test_a_runtime_change_of_the_sla_rebuilds_the_policy_and_its_scorer(
    agent_client,
):
    planner = config(agent_scaling=FRONTEND_AGENT)
    engine = OrchestratorEngineAdapter(planner, capabilities(), clock=VirtualClock())
    plugin = engine._builtins["agent_propose"]
    series = frontend_series(90)
    engine.attach_live_signals(series)

    async def ticks(tick, steps):
        for _ in range(steps):
            series.advance(tick.at_s)
            effects = await engine.tick(tick, tick_input(tick.at_s))
            tick = effects.next_tick
        return effects

    decided = await ticks(engine.initial_tick(0.0), 2)
    first, scorer = plugin._policy(), plugin._frontend_feedback
    assert agent_client[-1]["state"]["context"]["slo"]["ttft_ms"] == 100.0

    planner.ttft_ms = 200.0
    restarted = await ticks(decided.next_tick, 1)
    # The new scorer reads the scrapes that begin from now on.
    assert "agent_scale_no_feedback" in restarted.diagnostics.short_circuit_reason
    await ticks(restarted.next_tick, 1)
    await engine.shutdown()

    assert plugin._policy() is not first
    assert plugin._frontend_feedback is not scorer
    assert plugin._frontend_feedback._ttft_ms == 200.0
    assert agent_client[-1]["state"]["context"]["slo"]["ttft_ms"] == 200.0


async def test_a_policys_shutdown_error_is_raised_after_the_plugins_shut_down(
    agent_client, monkeypatch
):
    engine = OrchestratorEngineAdapter(
        config(agent_scaling=AGENT), capabilities(), clock=VirtualClock()
    )
    stopped = []

    async def failing_shutdown(_):
        raise OSError("endpoint client did not close")

    async def orchestrator_shutdown():
        stopped.append("plugins")

    monkeypatch.setattr(
        policy_engines.BuiltinAgentPropose, "shutdown", failing_shutdown
    )
    monkeypatch.setattr(engine._orchestrator, "shutdown", orchestrator_shutdown)

    with pytest.raises(OSError, match="did not close"):
        await engine.shutdown()
    assert stopped == ["plugins"]


async def test_the_mpc_policy_plans_with_the_deployments_limits(stub_perf_model):
    planner = config(
        ais_perf_model=PERF_MODEL,
        min_endpoint=2,
        mpc_scaling={**MPC, "max_replicas": 6, "cold_start_seconds": 10.0},
    )
    engine = OrchestratorEngineAdapter(planner, capabilities(), clock=VirtualClock())

    await run_ticks(engine, 2, workers=2)

    (built,) = stub_perf_model
    assert built["config"]["worker_type"] == "aggregated"
    assert built["max_kv_tokens"] == 400_000 and built["max_batched_tokens"] == 8192
    controller = engine._builtins["mpc_propose"]._policy()
    assert isinstance(controller, mpc_scaling.MPCAutoscaler)
    # Two to four workers: the endpoint minimum, and what 32 GPUs afford of
    # 8-GPU workers below the replica bound.
    assert [d for _, d in controller._fleet_targets] == [2, 3, 4]
    assert controller._cold_start_s == 10.0 and controller._slo_ttft == 100.0


async def test_the_mpc_policy_adds_workers_for_a_load_one_worker_cannot_serve(
    stub_perf_model,
):
    planner = config(ais_perf_model=PERF_MODEL, mpc_scaling=MPC)
    engine = OrchestratorEngineAdapter(planner, capabilities(), clock=VirtualClock())
    callback, _ = engine.completion_feedback_request()
    tick = engine.initial_tick(0.0)
    callback(sample(tick.at_s))
    # 12 requests a second: more than the 7 one worker of this model serves.
    effects = await engine.tick(tick, tick_input(tick.at_s, requests=60.0))
    await engine.shutdown()

    assert effects.scale_to is not None and effects.scale_to.num_decode > 1
    assert effects.diagnostics.execute_action == "apply"


async def test_the_mpc_policy_runs_a_disaggregated_fleet(stub_perf_model):
    planner = config(mode="disagg", ais_perf_model=PERF_MODEL, mpc_scaling=MPC)
    engine = OrchestratorEngineAdapter(
        planner, capabilities(disagg=True), clock=VirtualClock()
    )

    _, diagnostics = await run_ticks(engine, 3, prefill=1)

    assert all(tick.short_circuit_reason == "" for tick in diagnostics)
    (built,) = stub_perf_model
    assert built["config"]["worker_type"] == "prefill"
    assert built["decode_config"]["worker_type"] == "decode"
    controller = engine._builtins["mpc_propose"]._policy()
    # One 4-GPU prefill worker and one 8-GPU decode worker fit 32 GPUs twice.
    assert (2, 3) in controller._fleet_targets
    assert (2, 4) not in controller._fleet_targets


@pytest.fixture
def slow_search(stub_perf_model):
    """An MPC plugin whose search blocks its thread until ``finish`` is set."""
    planner = config(ais_perf_model=PERF_MODEL, mpc_scaling=MPC)
    plugin = policy_engines.BuiltinMpcPropose(planner, capabilities(), VirtualClock())
    plugin.on_completion_feedback(sample(0))
    searching, finish = threading.Event(), threading.Event()
    booked = []

    async def search(tick, _tick_input):
        searching.set()
        finish.wait(timeout=10)
        effects = PlannerEffects(scale_to=ScalingDecision(num_decode=3))
        return effects, booked.append

    plugin._policy().decide = search
    request = ProposeStageRequest(context=PipelineContext())
    return SimpleNamespace(
        plugin=plugin,
        request=request,
        searching=searching,
        finish=finish,
        booked=booked,
    )


async def _until(event):
    while not event.is_set():
        await asyncio.sleep(0.001)


@pytest.mark.timeout(30)
async def test_the_mpc_search_leaves_the_event_loop_to_other_tasks(slow_search):
    call = asyncio.create_task(slow_search.plugin.Propose(slow_search.request))
    # The loop runs this test while the search is at work.
    await asyncio.wait_for(_until(slow_search.searching), timeout=5)
    assert not call.done()

    slow_search.finish.set()
    response = await call
    await slow_search.plugin.shutdown()

    assert [target.replicas for target in response.override.targets] == [3]


@pytest.mark.timeout(30)
async def test_an_mpc_decision_that_comes_too_late_is_not_applied(slow_search):
    plugin, request = slow_search.plugin, slow_search.request
    call = asyncio.create_task(plugin.Propose(request))
    await asyncio.wait_for(_until(slow_search.searching), timeout=5)
    # The pipeline's deadline cancels the call; the search cannot be stopped.
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call

    # The next tick holds the fleet while that search is still running.
    held = await plugin.Propose(request)
    assert "mpc_scale_failed" in held.reject.reason
    assert "still running" in held.reject.reason

    slow_search.finish.set()
    await asyncio.wait_for(asyncio.wrap_future(plugin._search), timeout=5)
    # Its decision was dropped, and the controller did not book it, also not
    # with the fleet of a later tick; the tick after it decides again.
    plugin.settle(ScalingDecision(num_decode=1))
    assert slow_search.booked == []
    slow_search.searching.clear()
    response = await plugin.Propose(request)
    await plugin.shutdown()
    assert slow_search.searching.is_set()
    assert [target.replicas for target in response.override.targets] == [3]


@pytest.mark.timeout(30)
async def test_an_mpc_decision_is_booked_with_the_fleet_the_pipeline_applies(
    slow_search,
):
    plugin, request = slow_search.plugin, slow_search.request
    slow_search.finish.set()

    await plugin.Propose(request)
    # Nothing is booked before the stages after PROPOSE have run, and nothing
    # for a tick that applies no fleet: skipped, timed out, or held.
    assert slow_search.booked == []
    plugin.settle(None)
    await plugin.Propose(request)
    plugin.settle(ScalingDecision(num_decode=2))
    # One decision is booked once.
    plugin.settle(ScalingDecision(num_decode=3))
    await plugin.shutdown()

    assert slow_search.booked == [ScalingDecision(num_decode=2)]


def mpc_request(requests, *, disagg=False):
    """What a tick proposes on that saw ``requests`` in 15 s on one worker
    of each pool."""
    return ProposeStageRequest(
        context=PipelineContext(
            observations=ObservationData(
                traffic=TrafficMetrics(
                    duration_s=15.0, num_req=requests, isl=512, osl=128
                ),
                workers=WorkerState(
                    ready_decode=1,
                    expected_decode=1,
                    ready_prefill=1 if disagg else None,
                    expected_prefill=1 if disagg else None,
                ),
            )
        )
    )


@pytest.mark.timeout(30)
@pytest.mark.parametrize("mode", ["agg", "disagg"])
async def test_the_tick_after_a_late_mpc_decision_plans_as_if_it_was_not_made(
    stub_perf_model, mode
):
    disagg = mode == "disagg"
    planner = config(
        mode=mode,
        ais_perf_model=PERF_MODEL,
        mpc_scaling={
            **MPC,
            "cold_start_seconds": 30.0,
            "adjustment_interval_seconds": 15,
        },
    )

    async def proposal_at_45s(*, timed_out):
        """The fleet proposed at 45 s. The tick at 30 s chose to add workers,
        and that decision was not applied: its search outlived the call's
        deadline, or the controller never booked it."""
        clock = VirtualClock(start_now=30.0)
        plugin = policy_engines.BuiltinMpcPropose(planner, capabilities(disagg), clock)
        for at in range(0, 35, 5):
            plugin.on_completion_feedback(
                sample(
                    at,
                    p=int(disagg),
                    completed=8 * at,
                    good=8 * at,
                    pairs=[(60.0, 12.0)] * 10,
                )
            )
        controller = plugin._policy()
        decide, finish = controller.decide, threading.Event()

        async def outlives_its_call(tick, tick_input):
            finish.wait(timeout=10)
            return await decide(tick, tick_input)

        async def never_booked(tick, tick_input):
            effects, _ = await decide(tick, tick_input)
            return effects, lambda applied: None

        if timed_out:
            controller.decide = outlives_its_call
            call = InProcessTransport(plugin.plugin_id, plugin, timeout_seconds=0.05)
            with pytest.raises(PluginTimeoutError):
                await call.call("Propose", mpc_request(240.0, disagg=disagg))
            finish.set()
            await asyncio.wait_for(asyncio.wrap_future(plugin._search), timeout=5)
        else:
            controller.decide = never_booked
            dropped = await plugin.Propose(mpc_request(240.0, disagg=disagg))
            assert max(target.replicas for target in dropped.override.targets) > 1
        controller.decide = decide
        # The fleet serves on, slower than the controller modelled it.
        for at in (35, 40, 45):
            measured = sample(
                at,
                p=int(disagg),
                completed=8 * at,
                good=240,
                pairs=[(150.0, 12.0)] * 10,
            )
            measured["traffic"]["avg_ttft_ms"] = 150.0
            plugin.on_completion_feedback(measured)
        clock.advance(15.0)
        response = await plugin.Propose(mpc_request(117.0, disagg=disagg))
        await plugin.shutdown()
        return [
            (target.sub_component_type, target.replicas)
            for target in response.override.targets
        ]

    # A booked decision would hold the controller's latency level through the
    # cold start of workers that never started, and this tick would plan
    # without the latencies measured since.
    assert await proposal_at_45s(timed_out=True) == await proposal_at_45s(
        timed_out=False
    )


def ceiling(role, replicas):
    """A CONSTRAIN plugin that allows at most ``replicas`` workers of ``role``
    in the first tick it is called in, and any number afterwards."""

    class Ceiling:
        calls = 0

        async def Constrain(self, req):
            self.calls += 1
            if self.calls > 1:
                return ConstrainStageResponse()
            target = ComponentTarget(
                sub_component_type=role, replicas=replicas, type=OverrideType.AT_MOST
            )
            return ConstrainStageResponse(override=OverrideResult(targets=[target]))

    return Ceiling()


async def mpc_tick_at_30s(engine, *, disagg=False):
    """Run the tick at 30 s of a fleet of one worker per pool that saw 240
    requests in 15 s; returns the feedback callback and the tick's effects."""
    feed, _ = engine.completion_feedback_request()
    for at in range(0, 35, 5):
        feed(
            sample(
                at,
                p=int(disagg),
                completed=8 * at,
                good=8 * at,
                pairs=[(60.0, 12.0)] * 10,
            )
        )
    return feed, await engine.tick(
        engine.initial_tick(30.0), fleet_tick(30.0, 240.0, disagg=disagg)
    )


def fleet_tick(at, requests, *, disagg=False):
    return TickInput(
        now_s=at,
        traffic=TrafficObservation(duration_s=15.0, num_req=requests, isl=512, osl=128),
        worker_counts=WorkerCounts(
            ready_num_decode=1,
            expected_num_decode=1,
            ready_num_prefill=1 if disagg else None,
            expected_num_prefill=1 if disagg else None,
        ),
    )


SLOW_START_MPC = {**MPC, "cold_start_seconds": 30.0, "adjustment_interval_seconds": 15}


async def test_the_tick_after_a_constrained_mpc_decision_plans_from_the_fleet_in_service(
    stub_perf_model,
):
    planner = config(
        mode="disagg", ais_perf_model=PERF_MODEL, mpc_scaling=SLOW_START_MPC
    )

    async def fleet_at_45s(*, books):
        """The fleet chosen at 45 s. The tick at 30 s chose to add prefill
        workers, and a constraint of that tick alone allowed none. ``books``:
        whether the controller is left to book that tick, or books nothing."""
        engine = OrchestratorEngineAdapter(
            planner, capabilities(disagg=True), clock=VirtualClock()
        )
        engine._orchestrator.register_internal(
            "ceiling", "constrain", 0, ceiling("prefill", 1)
        )
        controller = engine._builtins["mpc_propose"]._policy()
        decide, proposed = controller.decide, []

        async def recorded(tick, tick_input):
            effects, book = await decide(tick, tick_input)
            proposed.append(effects.scale_to.num_prefill)
            return effects, book if books else lambda applied: None

        controller.decide = recorded
        feed, held = await mpc_tick_at_30s(engine, disagg=True)
        controller.decide = decide
        assert proposed[0] > 1 and held.scale_to is None
        # The fleet serves on, slower than the controller modelled it.
        for at in (35, 40, 45):
            measured = sample(
                at, p=1, completed=8 * at, good=240, pairs=[(150.0, 12.0)] * 10
            )
            measured["traffic"]["avg_ttft_ms"] = 150.0
            feed(measured)
        effects = await engine.tick(
            held.next_tick, fleet_tick(45.0, 117.0, disagg=True)
        )
        await engine.shutdown()
        return effects.scale_to

    # A booked decision would hold the controller's latency level through the
    # cold start of prefill workers that were never ordered.
    assert await fleet_at_45s(books=True) == await fleet_at_45s(books=False)


async def test_an_mpc_decision_a_constraint_lowered_is_booked_as_it_was_applied(
    stub_perf_model,
):
    planner = config(ais_perf_model=PERF_MODEL, mpc_scaling=SLOW_START_MPC)
    engine = OrchestratorEngineAdapter(planner, capabilities(), clock=VirtualClock())
    engine._orchestrator.register_internal(
        "ceiling", "constrain", 0, ceiling("decode", 2)
    )
    controller = engine._builtins["mpc_propose"]._policy()
    decide, proposed = controller.decide, []

    async def recorded(tick, tick_input):
        effects, book = await decide(tick, tick_input)
        proposed.append(effects.scale_to.num_decode)
        return effects, book

    controller.decide = recorded
    _, effects = await mpc_tick_at_30s(engine)
    await engine.shutdown()

    assert proposed[0] > 2 and effects.scale_to == ScalingDecision(num_decode=2)
    # The controller plans with the one worker that was ordered, which is
    # ready after the cold start.
    assert controller._book_d.orders == [[60.0, 1]]


async def test_an_mpc_decision_of_an_advisory_planner_is_not_booked(stub_perf_model):
    planner = config(
        ais_perf_model=PERF_MODEL, mpc_scaling=SLOW_START_MPC, advisory=True
    )
    engine = OrchestratorEngineAdapter(planner, capabilities(), clock=VirtualClock())
    controller = engine._builtins["mpc_propose"]._policy()
    _, effects = await mpc_tick_at_30s(engine)
    await engine.shutdown()

    # The decision is reported, and the host applies none of it: the
    # controller has ordered no worker.
    assert effects.scale_to.num_decode > 1
    assert controller._book_d.orders == [] and controller._hold_until == 0.0


def test_a_rank_that_has_not_reported_again_keeps_its_frame(stub_perf_model):
    # The MPC counts a decode pass once, at the first decision that sees its
    # frame. The pipeline carries frames encoded, so the plugin must hand the
    # policy the same object for the same frame.
    planner = config(ais_perf_model=PERF_MODEL, mpc_scaling=MPC)
    plugin = policy_engines.BuiltinMpcPropose(planner, capabilities(), VirtualClock())

    def frames(counter):
        frame = ForwardPassMetrics(
            worker_id="w0",
            counter_id=counter,
            wall_time=0.02,
            scheduled_requests=ScheduledRequestMetrics(num_decode_requests=4),
        )
        request = ProposeStageRequest(
            context=PipelineContext(
                observations=ObservationData(
                    fpm=FpmData(decode_engines={"w0/0": encode_fpm(frame)})
                )
            )
        )
        return plugin._tick_input(request, 0.0).fpm_observations.decode

    first = frames(1)
    assert frames(1)[("w0", 0)] is first[("w0", 0)]
    assert frames(2)[("w0", 0)] is not first[("w0", 0)]
    assert frames(2)[("w0", 0)].counter_id == 2


def test_replay_hands_its_telemetry_to_the_policy(agent_client):
    planner = config(agent_scaling=AGENT)
    engine = OrchestratorEngineAdapter(planner, capabilities(), clock=VirtualClock())
    with ReplayPlannerAdapter(planner, engine, capabilities()) as replay:
        callback, interval_ms = replay.telemetry_request()

        assert interval_ms == 5000.0
        callback(sample(5))
        assert engine._builtins["agent_propose"]._feedback_seen


def test_replay_asks_for_no_telemetry_without_a_policy_that_reads_it():
    planner = config()
    engine = OrchestratorEngineAdapter(planner, capabilities(), clock=VirtualClock())
    with ReplayPlannerAdapter(planner, engine, capabilities()) as replay:
        assert replay.telemetry_request() is None


# ---- the agent policy ------------------------------------------------------ #


def test_feasible_fleets_stay_within_the_bounds_and_the_gpu_budget():
    fleets = feasible_fleets(
        topology="disagg",
        gpu_budget=24,
        prefill_gpus=4,
        decode_gpus=8,
        max_prefill=3,
        max_decode=3,
    )

    assert (1, 1) in fleets and (3, 1) in fleets and (2, 2) in fleets
    assert all(4 * p + 8 * d <= 24 for p, d in fleets)
    assert (3, 2) not in fleets
    assert feasible_fleets(
        topology="agg", gpu_budget=24, prefill_gpus=0, decode_gpus=8
    ) == ((0, 1), (0, 2), (0, 3))


def test_resident_workers_count_starting_and_draining_workers():
    snapshot = {
        "active_decode_ids": [0, 1],
        "starting_decode_ids": [2],
        "draining_decode_ids": [3],
    }
    assert resident_workers(snapshot, "decode") == 4
    snapshot["draining_decode_ids"] = [1]
    with pytest.raises(ValueError, match="Overlapping"):
        resident_workers(snapshot, "decode")


def agent(client, **settings):
    return AgentAutoscaler(
        mode="agg",
        context={
            "slo": {"ttft_ms": 100.0, "itl_ms": 20.0},
            "gpu_budget": 32,
            "engines": {"aggregate": {"gpus_per_worker": 8}},
        },
        model=MODEL,
        base_url=ENDPOINT,
        client=client,
        **settings,
    )


async def decide(policy, *, workers=1):
    policy.on_telemetry(sample(5, d=workers))
    try:
        effects = await policy.tick(
            ScheduledTick(at_s=5.0), tick_input(5.0, workers=workers)
        )
    finally:
        await policy.shutdown()
    return effects.scale_to.num_decode


@pytest.mark.parametrize("confidence,expected", [(1.0, 2), (0.5, 1)])
async def test_a_choice_below_the_confidence_threshold_keeps_the_fleet(
    tmp_path, confidence, expected
):
    log = tmp_path / "decisions.jsonl"
    policy = agent(
        answering(confidence=confidence), min_confidence=0.8, decision_log=log
    )

    assert await decide(policy) == expected
    (row,) = [json.loads(line) for line in log.read_text().splitlines()]
    assert row["status"] == "ok" and row["gated"] is (confidence < 0.8)
    assert row["targets"] == {"decode": expected}


@pytest.mark.parametrize("failure_mode", ["hold", "raise"])
async def test_a_failed_decision_keeps_the_fleet_or_stops(tmp_path, failure_mode):
    def refuse(request):
        return httpx.Response(503, text="secret detail")

    client = httpx.AsyncClient(transport=httpx.MockTransport(refuse), base_url=ENDPOINT)
    log = tmp_path / "decisions.jsonl"
    policy = agent(client, failure_mode=failure_mode, decision_log=log)

    if failure_mode == "hold":
        assert await decide(policy) == 1
    else:
        with pytest.raises(RuntimeError, match="agent decision failed"):
            await decide(policy)
    # The log names the kind of failure and nothing the endpoint sent.
    text = log.read_text()
    assert json.loads(text)["error_type"] == "HTTPStatusError"
    assert "secret detail" not in text


async def test_an_answer_the_decision_log_cannot_hold_is_not_applied(tmp_path):
    def respond(request):
        options = json.loads(request.content)["questions"]["fleet"]["criteria"]
        answer = {
            "type": "choice",
            "choice": "p=0,d=2",
            "confidence": 1.0,
            "probabilities": {k: float(k == "p=0,d=2") for k in options},
        }
        body = json.dumps(
            {"model": MODEL, "answers": {"fleet": answer}, "usage": {"cost": 1e999}}
        )
        return httpx.Response(200, content=body)

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url=ENDPOINT
    )
    log = tmp_path / "decisions.jsonl"

    assert await decide(agent(client, decision_log=log)) == 1
    row = json.loads(log.read_text())
    assert row["status"] == "error" and row["error_stage"] == "strict_json"


async def test_a_fleet_below_its_minimum_is_brought_up_to_it_without_a_decision(
    tmp_path,
):
    def unreachable(request):
        raise AssertionError("no decision to make")

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(unreachable), base_url=ENDPOINT
    )
    log = tmp_path / "decisions.jsonl"
    policy = agent(client, min_decode=2, decision_log=log)
    # One worker is running and telemetry says so: below the minimum of two.
    policy.on_telemetry(sample(5, d=1))

    effects = await policy.tick(ScheduledTick(at_s=5.0), tick_input(5.0, workers=1))
    await policy.shutdown()

    assert effects.scale_to.num_decode == 2
    assert json.loads(log.read_text())["response_source"] == "bounds_repair"


async def test_a_fleet_above_the_gpu_budget_is_brought_under_it_without_a_decision(
    tmp_path,
):
    def unreachable(request):
        raise AssertionError("no decision to make")

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(unreachable), base_url=ENDPOINT
    )
    log = tmp_path / "decisions.jsonl"
    # 32 GPUs hold four 8-GPU workers, and five are running.
    policy = agent(client, decision_log=log)
    policy.on_telemetry(sample(5, d=5))

    effects = await policy.tick(ScheduledTick(at_s=5.0), tick_input(5.0, workers=5))
    await policy.shutdown()

    assert effects.scale_to.num_decode == 4
    assert json.loads(log.read_text())["response_source"] == "bounds_repair"


async def test_a_budget_lowered_at_runtime_shrinks_the_fleet(agent_client):
    planner = config(agent_scaling=AGENT, max_gpu_budget=32)
    engine = OrchestratorEngineAdapter(planner, capabilities(), clock=VirtualClock())
    callback, _ = engine.completion_feedback_request()
    tick = engine.initial_tick(0.0)
    for at in (0, 5, 10, 15):
        callback(sample(at, d=4))
    effects = await engine.tick(tick, tick_input(15.0, workers=4))
    asked = len(agent_client)

    planner.max_gpu_budget = 16
    for at in (20, 25, 30):
        callback(sample(at, d=4))
    effects = await engine.tick(effects.next_tick, tick_input(30.0, workers=4))
    await engine.shutdown()

    # Four 8-GPU workers are above 16 GPUs: two stay, and the model is not asked.
    assert effects.scale_to.num_decode == 2
    assert len(agent_client) == asked


def test_fleets_are_not_enumerated_beyond_the_limit():
    with pytest.raises(ValueError, match=f"more than {MAX_POLICY_FLEETS} fleets"):
        feasible_fleets(
            topology="disagg",
            gpu_budget=10**9,
            prefill_gpus=1,
            decode_gpus=1,
            max_prefill=1000,
            max_decode=1000,
            max_total=10**6,
        )


def test_the_limit_counts_the_fleets_the_gpu_budget_leaves():
    # 400 x 400 replica bounds, of which a budget of 400 GPUs leaves 79,800.
    fleets = feasible_fleets(
        topology="disagg",
        gpu_budget=400,
        prefill_gpus=1,
        decode_gpus=1,
        max_prefill=400,
        max_decode=400,
        max_total=800,
    )

    assert len(fleets) == 79_800


def test_wide_replica_bounds_under_a_small_budget_are_not_scanned():
    # One fleet among 50,001 x 50,001 pairs of replica bounds.
    limits = {
        "topology": "disagg",
        "gpu_budget": 100_000,
        "prefill_gpus": 1,
        "decode_gpus": 1,
        "min_prefill": 50_000,
        "max_prefill": 100_000,
        "min_decode": 50_000,
        "max_decode": 100_000,
        "max_total": 200_000,
    }

    assert sum(1 for _ in feasible_decodes(**limits)) == 1
    assert feasible_fleets(**limits) == ((50_000, 50_000),)


@pytest.mark.parametrize("topology", ["agg", "disagg"])
@pytest.mark.parametrize("gpu_budget", [8, 24, 41])
@pytest.mark.parametrize("bounds", [(1, 4, 1, 6), (2, 3, 3, 16), (1, None, 2, None)])
@pytest.mark.parametrize("totals", [(1, None), (4, 7), (6, 6)])
def test_the_fleets_are_those_of_every_pair_checked_against_the_limits(
    topology, gpu_budget, bounds, totals
):
    prefill_gpus, decode_gpus = (4 if topology == "disagg" else 0), 8
    min_prefill, max_prefill, min_decode, max_decode = bounds
    min_total, max_total = totals
    limits = {
        "topology": topology,
        "gpu_budget": gpu_budget,
        "prefill_gpus": prefill_gpus,
        "decode_gpus": decode_gpus,
        "min_prefill": min_prefill,
        "max_prefill": max_prefill,
        "min_decode": min_decode,
        "max_decode": max_decode,
        "min_total": min_total,
        "max_total": max_total,
    }
    most = gpu_budget if max_total is None else max_total
    prefills = (
        range(min_prefill, (max_prefill or most) + 1) if topology == "disagg" else (0,)
    )
    expected = tuple(
        (p, d)
        for p in prefills
        for d in range(min_decode, (max_decode or most) + 1)
        if min_total <= p + d <= most
        and p * prefill_gpus + d * decode_gpus <= gpu_budget
    )

    assert feasible_fleets(**limits) == expected
    assert feasible_fleet_count(**limits) == len(expected)


async def test_an_answer_outside_the_options_is_not_applied():
    policy = agent(answering(choice="p=0,d=4"))

    assert await decide(policy) == 1


async def test_a_fleet_with_one_admissible_target_asks_no_model():
    def unreachable(request):
        raise AssertionError("no decision to make")

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(unreachable), base_url=ENDPOINT
    )
    # Four 8-GPU workers hold the whole budget and may not shrink below four.
    policy = agent(client, min_decode=4)

    assert await decide(policy, workers=4) == 4


@pytest.mark.parametrize(
    "base_url,api_key_env",
    [
        ("http://user:pw@host", None),
        ("http://host/path", None),
        ("ftp://host", None),
        ("http://host", "DECISION_KEY"),
        ("https://host", "lowercase"),
    ],
)
def test_the_decision_endpoint_must_be_a_plain_origin_with_a_protected_key(
    base_url, api_key_env
):
    with pytest.raises(ValueError):
        decision_endpoint_origin(base_url, api_key_env)


def test_a_key_may_go_to_https_or_to_loopback():
    assert decision_endpoint_origin("https://host/", "DECISION_KEY") == "https://host"
    assert decision_endpoint_origin("http://127.0.0.1:8000", "DECISION_KEY")


# ---- feedback from the frontend's series ----------------------------------- #


def frontend_series(until_s, *, ttft_s=0.05, itl_s=0.01, completed=10):
    """The frontend's series of a deployment that serves ten requests in
    every 5 s scrape, well within the objectives. Of the ``completed``
    requests of a scrape, those beyond the ten produce no output token."""
    series = LiveSignals(scrape_interval_s=5.0, lag_scrapes=1)
    for end_s in range(5, until_s + 1, 5):
        series.observe("ttft", end_s, ttft_s, 10)
        series.add_mean("ttft", end_s, 10, 10 * ttft_s)
        series.add_ended(end_s, completed, completed)
        series.add_mean("osl", end_s, 10, 10 * 100.0)
        series.add_itl(end_s, end_s, itl_s, 10 * 99)
    return series


def test_a_policy_reads_the_frontend_series_unless_told_otherwise(agent_client):
    planner = config(agent_scaling=FRONTEND_AGENT)
    engine = OrchestratorEngineAdapter(planner, capabilities(), clock=VirtualClock())

    assert planner.agent_scaling.feedback == "frontend"
    assert planner.reads_frontend_series()
    # Replay telemetry is not handed to the policy itself.
    assert engine.completion_feedback_request() is None
    with ReplayPlannerAdapter(planner, engine, capabilities()) as replay:
        _, interval_ms = replay.telemetry_request()
    # It emulates the frontend's series instead, at their own sampling.
    assert interval_ms == planner.burst_scaling.signals.replay_telemetry_interval_ms


def test_frontend_feedback_needs_the_scrape_interval_it_was_derived_at():
    with pytest.raises(ValidationError, match="scrape_interval_seconds must be 5"):
        config(
            agent_scaling=FRONTEND_AGENT,
            burst_scaling={"signals": {"scrape_interval_seconds": 10}},
        )


async def frontend_ticks(engine, series, steps, *, feed_until=None):
    """Tick ``engine`` at its scale interval over ``series``; the series stop
    being fed at ``feed_until``."""
    engine.attach_live_signals(series)
    decisions, diagnostics = {}, []
    tick = engine.initial_tick(0.0)
    for _ in range(steps):
        at = tick.at_s
        series.advance(at, fed_until_s=None if feed_until is None else feed_until)
        effects = await engine.tick(tick, tick_input(at))
        if effects.scale_to is not None:
            decisions[at] = effects.scale_to.num_decode
        diagnostics.append(effects.diagnostics)
        tick = effects.next_tick
    await engine.shutdown()
    return decisions, diagnostics


async def test_the_agent_policy_decides_on_the_frontend_series(agent_client):
    engine = OrchestratorEngineAdapter(
        config(agent_scaling=FRONTEND_AGENT), capabilities(), clock=VirtualClock()
    )

    decisions, _ = await frontend_ticks(engine, frontend_series(60), 2)

    # The first tick has no readable scrape that began after the planner
    # started; the second one decides.
    assert decisions == {30.0: 2}
    outcomes = agent_client[0]["state"]["current"]["outcomes"]
    assert outcomes["good_rate"] == 1.0
    assert outcomes["mean_ttft_ms"] == pytest.approx(50.0)
    assert outcomes["mean_itl_ms"] == pytest.approx(10.0)
    # Ten requests every 5 s on one 8-GPU worker.
    assert outcomes["goodput_per_gpu"] == pytest.approx(10 / 40.0)


async def test_the_mpc_policy_decides_on_the_frontend_series(stub_perf_model):
    planner = config(ais_perf_model=PERF_MODEL, mpc_scaling={"enabled": True})
    engine = OrchestratorEngineAdapter(planner, capabilities(), clock=VirtualClock())

    _, diagnostics = await frontend_ticks(engine, frontend_series(60), 6)

    # The first scrape that began after the planner started is readable at
    # 15 s; until then the ticks record that there is no feedback.
    reasons = [tick.short_circuit_reason for tick in diagnostics]
    assert all("mpc_scale_no_feedback" in reason for reason in reasons[:2])
    assert reasons[2:] == [""] * 4
    controller = engine._builtins["mpc_propose"]._policy()
    assert controller._observed_outcomes["completed_requests"] == 40
    assert controller._observed_outcomes["good_rate"] == 1.0


async def test_the_mpc_policy_learns_no_good_request_from_one_without_a_token(
    stub_perf_model,
):
    planner = config(ais_perf_model=PERF_MODEL, mpc_scaling={"enabled": True})
    engine = OrchestratorEngineAdapter(planner, capabilities(), clock=VirtualClock())

    # 40 requests complete in every scrape, 10 of them with an output token.
    await frontend_ticks(engine, frontend_series(60, completed=40), 6)

    controller = engine._builtins["mpc_propose"]._policy()
    assert controller._observed_outcomes["good_rate"] == 0.25
    # The share it expects at these latencies follows the measured one.
    assert controller._good_fraction(50.0, 10.0) == pytest.approx(0.25, abs=0.1)


async def inventory_ticks(engine, series, inventories):
    """Tick ``engine`` over ``series`` with the worker inventory of each
    tick; returns the fleets it scaled to by tick time."""
    engine.attach_live_signals(series)
    decisions = {}
    tick = engine.initial_tick(0.0)
    for counts in inventories:
        at = tick.at_s
        series.advance(at)
        observed = TickInput(
            now_s=at,
            traffic=TrafficObservation(duration_s=5.0, num_req=50.0, isl=512, osl=128),
            worker_counts=counts,
        )
        effects = await engine.tick(tick, observed)
        if effects.scale_to is not None:
            decisions[at] = effects.scale_to.num_decode
        tick = effects.next_tick
    await engine.shutdown()
    return decisions


async def test_a_hold_during_a_startup_keeps_the_worker_that_is_starting(monkeypatch):
    requests = []
    monkeypatch.setattr(
        agent_scaling,
        "decision_http_client",
        lambda **_: answering(confidence=0.1, requests=requests),
    )
    engine = OrchestratorEngineAdapter(
        config(agent_scaling={**FRONTEND_AGENT, "min_confidence": 0.9}),
        capabilities(),
        clock=VirtualClock(),
    )
    # A scale-up the connector has verified: one worker serves, one starts,
    # and the expected count is unknown until it is ready.
    starting = WorkerCounts(
        ready_num_decode=1,
        expected_num_decode=None,
        decode_scaling_in_progress=True,
        pending_num_decode=1,
    )

    decisions = await inventory_ticks(engine, frontend_series(120), [starting] * 8)

    # The answers are below the confidence the policy acts on: the fleet is
    # held at both workers, and the startup is not cancelled.
    assert len(requests) >= 3
    assert decisions == {}
    held = [r["state"]["current"]["allocation"]["resident_workers"] for r in requests]
    assert held == [{"prefill": 0, "decode": 2}] * len(requests)


async def test_no_worker_is_added_while_a_removed_one_holds_its_gpu(agent_client):
    # Two 8-GPU workers fill the budget. One was removed and drains.
    engine = OrchestratorEngineAdapter(
        config(agent_scaling=FRONTEND_AGENT, max_gpu_budget=16),
        capabilities(),
        clock=VirtualClock(),
    )
    draining = WorkerCounts(
        ready_num_decode=1, expected_num_decode=1, draining_num_decode=1
    )
    released = WorkerCounts(ready_num_decode=1, expected_num_decode=1)

    decisions = await inventory_ticks(
        engine, frontend_series(120), [draining] * 4 + [released]
    )

    # The endpoint picks the largest fleet it is offered. While the removed
    # worker drains there is no GPU for a second one and nothing to ask; it
    # is offered once the GPUs are released, at the fifth tick.
    assert decisions == {75.0: 2}
    (request,) = agent_client
    assert request["state"]["current"]["allocation"]["free_gpus"] == 8


async def test_a_policy_holds_the_fleet_while_the_series_are_stale(agent_client):
    engine = OrchestratorEngineAdapter(
        config(agent_scaling=FRONTEND_AGENT), capabilities(), clock=VirtualClock()
    )

    # Prometheus returns nothing after 30 s.
    decisions, diagnostics = await frontend_ticks(
        engine, frontend_series(30), 4, feed_until=30
    )

    assert decisions == {30.0: 2}
    assert "stale" in diagnostics[-1].short_circuit_reason
    assert len(agent_client) == 1


async def test_feedback_is_as_old_as_it_was_when_the_series_were_read(agent_client):
    # A live tick reads Prometheus first and decides once the other
    # observations are collected, here one second later. Read 4.5 s into a
    # scrape interval, the newest scrape is 9.5 s old: at the decision it
    # would be past the 10 s the policies accept, in every tick.
    engine = OrchestratorEngineAdapter(
        config(agent_scaling=FRONTEND_AGENT), capabilities(), clock=VirtualClock()
    )
    series = frontend_series(60)
    engine.attach_live_signals(series)
    wall = SimpleNamespace(s=0.0)
    engine._builtins["agent_propose"]._clock = SimpleNamespace(now=lambda: wall.s)

    async def tick_at(tick, *, read_s, decide_s):
        if read_s is not None:
            series.advance(read_s)
        wall.s = decide_s
        return await engine.tick(tick, tick_input(decide_s))

    first = await tick_at(engine.initial_tick(0.0), read_s=19.5, decide_s=20.5)
    second = await tick_at(first.next_tick, read_s=34.5, decide_s=35.5)
    # The next refresh fails: the series stay as they were read at 34.5 s.
    third = await tick_at(second.next_tick, read_s=None, decide_s=50.5)
    await engine.shutdown()

    assert second.scale_to.num_decode == 2
    assert third.scale_to is None
    assert "stale" in third.diagnostics.short_circuit_reason
    assert len(agent_client) == 1


def test_replay_enters_a_requests_latencies_when_it_completes_for_a_policy():
    planner = config(agent_scaling=FRONTEND_AGENT)
    feeder = ReplaySignalFeeder.create(planner)
    # A request of 1,000 tokens at 10 ms per token that completed at 50 s got
    # its first token at 40 s. A policy reads the scrape of its completion.
    feeder.telemetry_callback(
        {
            "interval_start_ms": 49_900,
            "sampled_at_ms": 50_000,
            "traffic": {"avg_osl": 1000.0, "avg_isl": 100.0},
            "completion_feedback": {
                "latency_samples": [[200.0, 10.0]],
                "latency_population": 1,
            },
        }
    )
    feeder.observe_tick({"now_ms": 55_000})
    feeder.observe_tick({"now_ms": 60_000})

    completion, earlier = feeder.signals.scrape_bin(9), feeder.signals.scrape_bin(7)
    assert sum(completion.ttft_buckets) == 1 and sum(earlier.ttft_buckets) == 0
    assert completion.ttft_sum_s == pytest.approx(0.2)
    assert sum(completion.itl_buckets) == pytest.approx(999)
    # The completion is counted in the scrape that holds its latencies, not
    # spread over the ticks.
    assert (completion.ended, completion.completed) == (1, 1)


def test_replay_counts_the_requests_that_ended_without_completing():
    feeder = ReplaySignalFeeder.create(config(agent_scaling=FRONTEND_AGENT))
    for at_ms, ended, pairs in ((100, 1, [[200.0, 10.0]]), (200, 4, [])):
        feeder.telemetry_callback(
            {
                "interval_start_ms": at_ms - 100,
                "sampled_at_ms": at_ms,
                "traffic": {"avg_osl": 100.0, "avg_isl": 100.0},
                "completion_feedback": {
                    "terminal_requests": ended,
                    "latency_samples": pairs,
                    "latency_population": len(pairs),
                },
            }
        )
    feeder.observe_tick({"now_ms": 5_000})
    feeder.observe_tick({"now_ms": 10_000})

    # One request completed; three more ended without a latency.
    first = feeder.signals.scrape_bin(0)
    assert (first.ended, first.completed) == (4, 1)


def test_replay_counts_a_completion_that_produced_no_token():
    feeder = ReplaySignalFeeder.create(config(agent_scaling=FRONTEND_AGENT))
    # 20 requests completed, 5 of them with an output token and so a latency.
    feeder.telemetry_callback(
        {
            "interval_start_ms": 0,
            "sampled_at_ms": 100,
            "traffic": {"avg_osl": 100.0, "avg_isl": 100.0},
            "completion_feedback": {
                "terminal_requests": 20,
                "completed_requests": 20,
                "latency_samples": [[200.0, 10.0]] * 5,
                "latency_population": 5,
            },
        }
    )
    feeder.observe_tick({"now_ms": 5_000})
    feeder.observe_tick({"now_ms": 10_000})

    first = feeder.signals.scrape_bin(0)
    assert (first.ended, first.completed) == (20, 20)
    # The latencies still stand for the five requests that had one.
    assert sum(first.ttft_buckets) == 5
    # The policy's feedback counts all 20 as completed, and as good only
    # those of the five that met the objectives.
    feedback = FrontendFeedback(
        ttft_ms=500.0, itl_ms=50.0, prefill_gpus=0, decode_gpus=8
    )
    feedback.observe_fleet(0.0, WorkerCounts(ready_num_decode=1))
    _, counted = feedback.samples(feeder.signals, 0.0)
    counters = counted["completion_feedback"]
    assert (counters["completed_requests"], counters["good_requests"]) == (20, 5)
    assert counters["latency_population"] == 5


# ---- the live host --------------------------------------------------------- #


class _LiveEnvironment:
    def __init__(self):
        self.state = DeploymentState()
        self.state.decode.num_gpus = 8

    def deployment_state(self):
        return self.state


def live_planner(**settings):
    values = {
        "namespace": "test-ns",
        "environment": "virtual",
        "metric_reporting_prometheus_port": 0,
        "live_dashboard_port": 0,
        "control_api_port": 0,
        **settings,
    }
    with patch("dynamo.planner.core.base.PlannerPrometheusMetrics"):
        return NativePlannerBase(None, config(**values), _LiveEnvironment())


def test_a_live_planner_refuses_feedback_only_replay_delivers():
    with pytest.raises(ValueError, match="'telemetry' is replay-only"):
        live_planner(agent_scaling=AGENT)

    assert live_planner(agent_scaling=FRONTEND_AGENT).config.reads_frontend_series()


async def test_a_runtime_minimum_above_the_policys_replicas_is_refused():
    planner = live_planner(
        agent_scaling={**FRONTEND_AGENT, "max_replicas": 2}, min_endpoint=1
    )

    with pytest.raises(
        _MinimumEndpointValidationError, match="max_replicas .2. is below"
    ):
        await planner.patch_min_endpoints({"min_endpoint": 3})
    assert planner.config.min_endpoint == 1
    assert (await planner.patch_min_endpoints({"min_endpoint": 2}))["min_endpoint"] == 2


async def test_a_runtime_budget_the_agent_cannot_run_with_is_refused():
    planner = live_planner(agent_scaling=FRONTEND_AGENT, max_gpu_budget=8)

    # The control API answers this error, and no other, with a 422.
    with pytest.raises(
        _MinimumEndpointValidationError, match="agent_scaling requires max_gpu_budget"
    ):
        await planner.patch_min_endpoints({"max_gpu_budget": -1})
    # The config the policy runs with is the one from before the request.
    assert planner.config.max_gpu_budget == 8
    assert (await planner.patch_min_endpoints({"max_gpu_budget": 16}))[
        "max_gpu_budget"
    ] == 16


async def test_a_budget_below_the_policys_smallest_fleet_is_refused():
    # Without a minimum endpoint the minimum footprint is no GPU, and a
    # policy still plans one worker: 8 GPUs here.
    settings = {"agent_scaling": FRONTEND_AGENT, "min_endpoint": 0}
    planner = live_planner(**settings, max_gpu_budget=8)
    too_small = "max_gpu_budget=4 is below the 8 GPUs of the smallest fleet"

    with pytest.raises(_MinimumEndpointValidationError, match=too_small):
        await planner.patch_min_endpoints({"max_gpu_budget": 4})
    assert planner.config.max_gpu_budget == 8
    with pytest.raises(ValueError, match=too_small):
        planner.validate_runtime_candidate(
            candidate_config(planner.config, {"max_gpu_budget": 4})
        )
    with pytest.raises(DeploymentValidationError, match=too_small):
        live_planner(
            **settings, max_gpu_budget=4
        )._validate_min_endpoint_budgets_at_startup()


async def test_removing_the_gpu_budget_keeps_the_ceiling_on_the_fleets():
    def planner(max_replicas):
        return live_planner(
            mode="disagg",
            ais_perf_model=PERF_MODEL,
            mpc_scaling={"enabled": True, "max_replicas": max_replicas},
            max_gpu_budget=64,
        )

    # 400 x 400 fleets without a budget: startup refuses that config too.
    wide = planner(400)
    with pytest.raises(
        _MinimumEndpointValidationError,
        match=f"more than {MAX_POLICY_FLEETS} fleets without a GPU budget",
    ):
        await wide.patch_min_endpoints({"max_gpu_budget": -1})
    assert wide.config.max_gpu_budget == 64
    assert (await planner(16).patch_min_endpoints({"max_gpu_budget": -1}))[
        "max_gpu_budget"
    ] == -1
