# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the request flow of a live planner: the completed-request
query of the Prometheus client, ``Metrics.request_flow`` and
``TickInput.request_flow`` as the two live builders fill it from a traffic
pull.

Prometheus is a fake that answers ``custom_query`` by the metric name in the
query; the client, the traffic provider, the builders and the engine adapter
are the real code. The tracker and the replay feed: ``test_request_flow.py``.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import pytest
from prometheus_api_client import PrometheusApiClientException
from requests import ConnectionError as RequestsConnectionError

from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core import RequestFlowObservation
from dynamo.planner.core.base import NativePlannerBase
from dynamo.planner.core.types import (
    EngineCapabilities,
    FpmObservations,
    ScheduledTick,
    TickInput,
    TrafficObservation,
    WorkerCapabilities,
)
from dynamo.planner.environment.metrics_provider.prometheus_traffic_provider import (
    PrometheusTrafficProvider,
)
from dynamo.planner.environment.state import DeploymentState
from dynamo.planner.monitoring import traffic_metrics
from dynamo.planner.monitoring.traffic_metrics import Metrics, PrometheusAPIClient
from dynamo.planner.plugins.builtins.observe import (
    EnvironmentObservePlugin,
    ObserveStageRequest,
)
from dynamo.planner.plugins.clock import VirtualClock
from dynamo.planner.plugins.orchestrator.engine_adapter import OrchestratorEngineAdapter

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

MODEL = "Qwen/Qwen3"
NAMESPACE = "base-ns"
INTERVAL_S = 30
# The completed-request query per ``throughput_metrics_source``.
COMPLETED_QUERY = {
    "frontend": "increase(dynamo_frontend_requests_total[30s])",
    "router": (
        "sum(increase(dynamo_component_router_requests_total"
        '{dynamo_namespace="base_ns"}[30s]))'
    ),
}


def _series(value: Any, *, model: str = "qwen/qwen3", namespace: str = NAMESPACE):
    """One frontend series; the frontend lowercases the model label."""
    return {
        "metric": {"model": model, "dynamo_namespace": namespace},
        "value": [0.0, str(value)],
    }


def _scalar(value: Any) -> list[dict[str, Any]]:
    """The single aggregated sample a router query returns."""
    return [{"metric": {}, "value": [0.0, str(value)]}]


# Completed requests of the window: 80 + 10 over two series of the model (one
# per terminal status), next to another model and another namespace.
COMPLETED = [
    _series(80),
    _series(10),
    _series(1000, model="other"),
    _series(1000, namespace="other-ns"),
]
# Answers by the metric name in the query, first match first: a window of
# 120 arrivals and 90 completions that took 2.5 s on average.
ANSWERS: dict[str, dict[str, Any]] = {
    "frontend": {
        "time_to_first_token_seconds": [_series(0.2)],
        "inter_token_latency_seconds": [_series(0.02)],
        "request_duration_seconds": [_series(2.5)],
        "input_sequence_tokens": [_series(1000)],
        "output_sequence_tokens": [_series(100)],
        "requests_started_total": [_series(70), _series(50)],
        "requests_total": COMPLETED,
    },
    "router": {
        "absent(": [],
        "time_to_first_token_seconds": _scalar(0.2),
        "inter_token_latency_seconds": _scalar(0.02),
        "input_sequence_tokens": _scalar(1000),
        "output_sequence_tokens": _scalar(100),
        "requests_started_total": _scalar(50),
        "requests_total": _scalar(40),
    },
}
FLOW = RequestFlowObservation(INTERVAL_S, 120.0, 90.0, 2.5)

THROUGHPUT_TICK = ScheduledTick(
    at_s=30.0,
    run_load_scaling=True,
    run_throughput_scaling=True,
    need_traffic_metrics=True,
    use_full_traffic_metrics=True,
    traffic_metrics_duration_s=float(INTERVAL_S),
)
# A load tick that pulls the KV hit rate alone, and one that pulls nothing.
KV_TICK = ScheduledTick(
    at_s=35.0,
    run_load_scaling=True,
    need_traffic_metrics=True,
    traffic_metrics_duration_s=5.0,
)
LOAD_TICK = ScheduledTick(at_s=40.0, run_load_scaling=True)


class _FakePrometheus:
    """Stands in for ``PrometheusConnect``: answers a query with the first
    entry of ``answers`` whose metric name it contains (an exception is
    raised) and records every query."""

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = dict(answers)
        self.queries: list[str] = []

    def custom_query(self, query: str) -> Any:
        self.queries.append(query)
        for name, answer in self.answers.items():
            if name in query:
                if isinstance(answer, Exception):
                    raise answer
                return answer
        return []

    def completed_queries(self) -> list[str]:
        return [query for query in self.queries if query in COMPLETED_QUERY.values()]


class _Environment:
    """The part of ``PlannerEnvironment`` the live builders read, on top of a
    real traffic provider: one ready replica per pool, no FPM data. The
    in-flight veto is on unless ``gates`` says otherwise."""

    def __init__(self, source: str, **gates: Any) -> None:
        self.state = DeploymentState(model_name=MODEL)
        self.state.prefill.replicas.active = self.state.decode.replicas.active = 1
        config = PlannerConfig.model_construct(
            namespace=NAMESPACE,
            backend="vllm",
            mode="disagg",
            throughput_adjustment_interval_seconds=INTERVAL_S,
            throughput_metrics_source=source,
            **(gates or {"load_scale_down_min_completion_ratio": 0.7}),
        )
        self.provider = PrometheusTrafficProvider(
            config=config, state_source=self, metrics_state=Metrics()
        )

    def deployment_state(self) -> DeploymentState:
        return self.state

    def metrics_state(self) -> Metrics:
        return self.provider.metrics_state

    async def collect_traffic(self) -> Optional[TrafficObservation]:
        return await self.provider.collect_traffic()

    async def collect_kv_hit_rate_observation(
        self, duration_s: float
    ) -> Optional[TrafficObservation]:
        return await self.provider.collect_kv_hit_rate_observation(duration_s)

    def collect_fpm(self) -> FpmObservations:
        return FpmObservations()


@pytest.fixture
def prometheus(monkeypatch):
    """Fake Prometheus builder: ``prometheus(source, **changed answers)``.
    Every client created afterwards queries the fake."""

    def build(source: str = "frontend", **changes: Any) -> _FakePrometheus:
        fake = _FakePrometheus({**ANSWERS[source], **changes})
        monkeypatch.setattr(traffic_metrics, "PrometheusConnect", lambda **_: fake)
        return fake

    return build


async def _tick_input(
    builder: str, environment: _Environment, tick: ScheduledTick
) -> TickInput:
    if builder == "observe_plugin":
        plugin = EnvironmentObservePlugin(
            environment, require_prefill=True, require_decode=True
        )
        request = ObserveStageRequest(scheduled_tick=tick, now_s=tick.at_s)
        return (await plugin.Observe(request)).tick_input
    planner = NativePlannerBase.__new__(NativePlannerBase)
    planner.environment = environment
    return await planner._gather_tick_input(tick)


BUILDERS = pytest.mark.parametrize("builder", ["observe_plugin", "native_planner"])
# The latency series of a window in which no request completed.
NO_LATENCY = {
    name: [_series("NaN")]
    for name in (
        "time_to_first_token_seconds",
        "inter_token_latency_seconds",
        "request_duration_seconds",
        "output_sequence_tokens",
    )
}


@pytest.mark.parametrize(
    ("source", "answer", "count"),
    [
        # Every series of the model in this namespace, whatever its status.
        ("frontend", COMPLETED, 90.0),
        ("frontend", [], None),
        ("frontend", [_series(5, model="other")], None),
        ("frontend", [_series("NaN")], None),
        ("frontend", PrometheusApiClientException("HTTP 503"), None),
        ("router", _scalar(40), 40.0),
        ("router", _scalar(-1), None),
        ("router", RequestsConnectionError("refused"), None),
    ],
)
def test_completed_request_count_is_none_when_unknown(
    prometheus, source, answer, count
):
    fake = prometheus(source, requests_total=answer)
    client = PrometheusAPIClient("http://prometheus", NAMESPACE, metrics_source=source)

    assert client.get_completed_request_count("30s", MODEL) == count
    assert fake.queries == [COMPLETED_QUERY[source]]


@pytest.mark.parametrize(
    ("num_req", "completed", "duration", "window_s", "flow"),
    [
        (120.0, 90.0, 2.5, INTERVAL_S, (120.0, 90.0, 2.5)),
        # A mean request duration below one second is a duration.
        (120.0, 90.0, 0.4, INTERVAL_S, (120.0, 90.0, 0.4)),
        # Both counts and the window are needed.
        (120.0, 90.0, 2.5, None, None),
        (None, 90.0, 2.5, INTERVAL_S, None),
        (120.0, None, 2.5, INTERVAL_S, None),
        (120.0, math.inf, 2.5, INTERVAL_S, None),
        # A duration that is not positive and finite is unknown.
        (120.0, 90.0, None, INTERVAL_S, (120.0, 90.0, None)),
        (120.0, 90.0, 0.0, INTERVAL_S, (120.0, 90.0, None)),
        (120.0, 90.0, math.inf, INTERVAL_S, (120.0, 90.0, None)),
    ],
)
def test_metrics_request_flow(num_req, completed, duration, window_s, flow):
    metrics = Metrics(
        num_req=num_req,
        completed_req=completed,
        request_duration=duration,
        traffic_window_s=window_s,
    )

    assert metrics.request_flow() == (
        None if flow is None else RequestFlowObservation(INTERVAL_S, *flow)
    )


@BUILDERS
async def test_only_a_full_traffic_pull_fills_the_request_flow(prometheus, builder):
    fake = prometheus()
    environment = _Environment("frontend")

    throughput_tick = await _tick_input(builder, environment, THROUGHPUT_TICK)
    kv_tick = await _tick_input(builder, environment, KV_TICK)
    load_tick = await _tick_input(builder, environment, LOAD_TICK)

    assert throughput_tick.traffic == TrafficObservation(
        INTERVAL_S, 120.0, 1000.0, 100.0
    )
    assert throughput_tick.request_flow == FLOW
    # The KV pull returns an observation of its own; neither load tick
    # queries the completed requests or reports the earlier count again.
    assert kv_tick.traffic is not None and load_tick.traffic is None
    assert (kv_tick.request_flow, load_tick.request_flow) == (None, None)
    assert fake.completed_queries() == [COMPLETED_QUERY["frontend"]]


@BUILDERS
@pytest.mark.parametrize(
    ("gates", "queried"),
    [
        ({"load_scale_down_min_completion_ratio": None}, False),
        ({"load_scale_down_spacing_request_factor": 0.5}, True),
    ],
)
async def test_completed_requests_are_queried_only_for_a_gate_that_reads_them(
    prometheus, builder, gates, queried
):
    fake = prometheus()
    environment = _Environment("frontend", **gates)

    tick_input = await _tick_input(builder, environment, THROUGHPUT_TICK)

    # Without such a gate the pull is the one of a planner without the fields.
    assert tick_input.traffic == TrafficObservation(INTERVAL_S, 120.0, 1000.0, 100.0)
    assert tick_input.request_flow == (FLOW if queried else None)
    assert sum("requests_total" in query for query in fake.queries) == int(queried)


@BUILDERS
@pytest.mark.parametrize("lost", ["failed", "empty", "no_pull"])
async def test_count_of_an_earlier_pull_is_not_reported_again(
    prometheus, builder, lost
):
    fake = prometheus()
    environment = _Environment("frontend")

    known = await _tick_input(builder, environment, THROUGHPUT_TICK)
    if lost == "no_pull":
        # Without a model name the provider queries nothing.
        environment.state.model_name = None
    else:
        failed = PrometheusApiClientException("HTTP 503")
        fake.answers["requests_total"] = failed if lost == "failed" else []
    unknown = await _tick_input(builder, environment, THROUGHPUT_TICK)

    assert known.request_flow == FLOW
    # A completions query that fails or is empty keeps the traffic observation.
    assert unknown.traffic == (None if lost == "no_pull" else known.traffic)
    assert unknown.request_flow is None


@BUILDERS
@pytest.mark.parametrize(
    ("source", "changes", "num_req", "flow"),
    [
        # No completed request in the window: no request duration.
        ("frontend", {"request_duration_seconds": []}, 120.0, (120.0, 90.0, None)),
        # Requests arrived and none completed: the latency averages are
        # undefined, so the pull gives no traffic observation, and the flow
        # is the one the in-flight veto must see.
        (
            "frontend",
            {"requests_total": [_series(0)], **NO_LATENCY},
            None,
            (120.0, 0.0, None),
        ),
        # No request count at all: no traffic observation and no flow.
        ("frontend", {"requests_started_total": [], "requests_total": []}, None, None),
        # The router exports no request duration.
        ("router", {}, 50.0, (50.0, 40.0, None)),
    ],
)
async def test_request_flow_of_a_traffic_pull(
    prometheus, builder, source, changes, num_req, flow
):
    prometheus(source, **changes)

    tick_input = await _tick_input(builder, _Environment(source), THROUGHPUT_TICK)

    traffic = tick_input.traffic
    assert (None if traffic is None else traffic.num_req) == num_req
    assert tick_input.request_flow == (
        None if flow is None else RequestFlowObservation(INTERVAL_S, *flow)
    )


async def test_flow_of_the_throughput_ticks_reaches_the_load_gates(prometheus):
    # Load ticks every 5 s, throughput ticks every 30 s, both loops on.
    prometheus()
    config = PlannerConfig.model_validate(
        {
            "mode": "disagg",
            "optimization_target": "sla",
            "served_model_name": "test",
            "enable_load_scaling": True,
            "enable_throughput_scaling": True,
            "load_adjustment_interval_seconds": 5,
            "throughput_adjustment_interval_seconds": INTERVAL_S,
            "load_predictor": "constant",
            "load_scale_down_min_completion_ratio": 0.7,
            "load_scale_down_spacing_request_factor": 1.0,
        }
    )
    engine = EngineCapabilities(num_gpu=1, max_num_batched_tokens=2048)
    clock = VirtualClock()
    adapter = OrchestratorEngineAdapter(
        config, WorkerCapabilities(prefill=engine, decode=engine), clock=clock
    )
    plugin = EnvironmentObservePlugin(
        _Environment("frontend"), require_prefill=True, require_decode=True
    )
    state = adapter._scaling_state
    fed_at = []

    tick = adapter.initial_tick(start_s=0.0)
    while tick.at_s <= 70.0:
        clock.advance(tick.at_s - clock.now())
        request = ObserveStageRequest(scheduled_tick=tick, now_s=clock.now())
        tick_input = (await plugin.Observe(request)).tick_input
        if tick_input.request_flow is not None:
            fed_at.append(tick_input.now_s)
        tick = (await adapter.tick(tick, tick_input)).next_tick

    assert fed_at == [30.0, 60.0]
    # At 70 s the 60 s window holds both reports.
    assert state.recent_request_flow() == (240.0, 180.0)
    assert state._request_flow.mean_duration_s == 2.5
