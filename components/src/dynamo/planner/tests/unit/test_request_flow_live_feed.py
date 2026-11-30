# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the request flow of a live planner: the completed-request
query of the Prometheus client, ``Metrics.request_flow``,
``TickInput.request_flow`` as the two live builders fill it from a traffic
pull, and the engine adapter that hands it to the load gates.

Prometheus is a fake that answers ``custom_query`` by the metric name in the
query; the client, the traffic provider, the builders and the engine adapter
are the real code. The tracker and the replay feed: ``test_request_flow.py``.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import pytest
from prometheus_api_client import PrometheusApiClientException

from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core import RequestFlowObservation
from dynamo.planner.core.base import NativePlannerBase
from dynamo.planner.core.types import (
    EngineCapabilities,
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


# Completed requests of the window: 80 + 10 over two series of the model (one
# per terminal status), next to another model and another namespace.
COMPLETED = [
    _series(80),
    _series(10),
    _series(1000, model="other"),
    _series(1000, namespace="other-ns"),
]
# Frontend answers by the metric name in the query, first match first: a
# window of 120 arrivals and 90 completions that took 2.5 s on average.
ANSWERS: dict[str, Any] = {
    "time_to_first_token_seconds": [_series(0.2)],
    "inter_token_latency_seconds": [_series(0.02)],
    "request_duration_seconds": [_series(2.5)],
    "input_sequence_tokens": [_series(1000)],
    "output_sequence_tokens": [_series(100)],
    "requests_started_total": [_series(70), _series(50)],
    "requests_total": COMPLETED,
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


class _Environment:
    """The part of ``PlannerEnvironment`` the live builders read, on top of a
    real traffic provider: one ready replica per pool. The in-flight veto
    is on unless ``gates`` says otherwise."""

    def __init__(self, **gates: Any) -> None:
        self.state = DeploymentState(model_name=MODEL)
        self.state.prefill.replicas.active = self.state.decode.replicas.active = 1
        config = PlannerConfig.model_construct(
            namespace=NAMESPACE,
            backend="vllm",
            mode="disagg",
            throughput_adjustment_interval_seconds=INTERVAL_S,
            throughput_metrics_source="frontend",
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


@pytest.fixture
def prometheus(monkeypatch):
    """Fake Prometheus builder: ``prometheus(**changed answers)``. Every
    client created afterwards queries the fake."""

    def build(**changes: Any) -> _FakePrometheus:
        fake = _FakePrometheus({**ANSWERS, **changes})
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


@pytest.mark.parametrize(
    ("source", "answer", "count"),
    [
        # Every series of the model in this namespace, whatever its status.
        ("frontend", COMPLETED, 90.0),
        ("frontend", [_series("NaN")], None),
        # The router query returns one aggregated sample.
        ("router", [{"metric": {}, "value": [0.0, "40"]}], 40.0),
    ],
)
def test_completed_request_count_per_metrics_source(prometheus, source, answer, count):
    fake = prometheus(requests_total=answer)
    client = PrometheusAPIClient("http://prometheus", NAMESPACE, metrics_source=source)

    assert client.get_completed_request_count("30s", MODEL) == count
    assert fake.queries == [COMPLETED_QUERY[source]]


@pytest.mark.parametrize(
    ("num_req", "completed", "duration", "window_s", "flow"),
    [
        # A mean request duration below one second is a duration.
        (120.0, 90.0, 0.4, INTERVAL_S, (120.0, 90.0, 0.4)),
        # Both counts and the window are needed.
        (120.0, 90.0, 2.5, None, None),
        (120.0, None, 2.5, INTERVAL_S, None),
        # A duration that is not positive and finite is unknown.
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
    environment = _Environment(**gates)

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
    environment = _Environment()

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


async def test_engine_adapter_feeds_the_flow_to_the_load_gates():
    config = PlannerConfig.model_validate(
        {
            "mode": "disagg",
            "optimization_target": "sla",
            "served_model_name": "test",
            "enable_load_scaling": True,
            "enable_throughput_scaling": False,
            "load_scale_down_min_completion_ratio": 0.7,
        }
    )
    engine = EngineCapabilities(num_gpu=1, max_num_batched_tokens=2048)
    adapter = OrchestratorEngineAdapter(
        config, WorkerCapabilities(prefill=engine, decode=engine), clock=VirtualClock()
    )
    tick = adapter.initial_tick(start_s=0.0)

    await adapter.tick(tick, TickInput(now_s=tick.at_s, request_flow=FLOW))

    state = adapter._scaling_state
    assert state.recent_request_flow() == (120.0, 90.0)
    assert state._request_flow.mean_duration_s == 2.5
