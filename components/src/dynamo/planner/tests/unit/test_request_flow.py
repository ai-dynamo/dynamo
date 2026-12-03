# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the request flow the load gates read: the tracker (window,
staleness, mean request duration), its feed from ``TickInput.request_flow``
through the engine adapter and from the replay traffic window, and the
warning when a gate needs a flow that never arrives."""

from __future__ import annotations

import math
from dataclasses import asdict, replace

import pytest

from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core import RequestFlowObservation
from dynamo.planner.core.request_flow import RequestFlowTracker
from dynamo.planner.core.types import (
    EngineCapabilities,
    ScheduledTick,
    TickInput,
    WorkerCapabilities,
)
from dynamo.planner.offline.replay_adapter import (
    ReplayPlannerAdapter,
    _request_flow,
    create_replay_planner_adapter,
)
from dynamo.planner.plugins.clock import VirtualClock
from dynamo.planner.plugins.orchestrator.engine_adapter import OrchestratorEngineAdapter
from dynamo.planner.tests.load_gate_stubs import StubFleet
from dynamo.planner.tests.retune_stubs import caps

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

# One tick's TrafficStats dict of the replay: 30 arrivals, 12 completions that
# took 0.8 s to the first token plus 100 tokens at 20 ms.
TRAFFIC = {
    "duration_s": 5.0,
    "num_req": 30,
    "shape_count": 12,
    "avg_ttft_ms": 800.0,
    "avg_osl": 100.0,
    "avg_itl_ms": 20.0,
}
FLOW = RequestFlowObservation(5.0, 30.0, 12.0, 2.8)
NO_DURATION = RequestFlowObservation(5.0, 30.0, 12.0, None)
ABSENT = "absent"  # marks a key a test leaves out of TRAFFIC
# What else a replay tick's snapshot needs here.
SNAPSHOT = {
    "active_prefill_count": 0,
    "active_decode_count": 2,
    "active_prefill_ids": [],
    "active_decode_ids": [0, 1],
}


# -- Tracker -----------------------------------------------------------------


# 30 reports of ``interval_s`` each (report k: k arrivals, 1 completion), read
# ``age_s`` after the last one.
@pytest.mark.parametrize(
    ("interval_s", "age_s", "flow"),
    [
        # 5 s reports: the window is 60 s, (now - 60, now]; nothing in it and
        # the latest report older than two intervals: unknown.
        (5.0, 0.0, (294.0, 12.0)),
        (5.0, 59.9, (30.0, 1.0)),
        (5.0, 60.0, None),
        # 40 s reports: the window holds two, then one; when the next one is
        # late the latest alone is the flow, until it is two intervals old.
        (40.0, 0.0, (59.0, 2.0)),
        (40.0, 60.0, (30.0, 1.0)),
        (40.0, 80.0, None),
        # 180 s reports: a window of one interval, the same grace.
        (180.0, 180.0, (30.0, 1.0)),
        (180.0, 359.9, (30.0, 1.0)),
        (180.0, 360.0, None),
        # Read before the latest report ends: it is no flow, also when
        # earlier reports lie inside the window.
        (180.0, -1.0, None),
        (5.0, -1.0, None),
    ],
)
def test_flow_is_the_window_or_a_late_report_alone(interval_s, age_s, flow):
    tracker = RequestFlowTracker()
    assert not tracker.fed and tracker.flow(0.0) is None
    for k in range(1, 31):
        tracker.observe(interval_s * k, interval_s, float(k), 1.0)

    assert tracker.fed
    assert tracker.flow(30 * interval_s + age_s) == flow
    # Reports older than one window are dropped.
    assert len(tracker._samples) == math.ceil(max(60.0, interval_s) / interval_s)


def test_flow_window_is_at_least_the_interval_of_the_latest_report():
    tracker = RequestFlowTracker()
    tracker.observe(170.0, 10.0, 5.0, 5.0)
    tracker.observe(180.0, 180.0, 7.0, 1.0)

    assert tracker.flow(235.0) == (12.0, 6.0)


@pytest.mark.parametrize(
    "report",
    [
        (math.nan, 5.0, 1, 1),
        (10.0, math.inf, 1, 1),
        (10.0, 5.0, math.nan, 1),
        (10.0, -5.0, 1, 1),
        (10.0, 5.0, -1, 1),
        (10.0, 5.0, 1, -1),
        (5.0, 5.0, 7, 7),  # same time as the previous report
        (4.0, 5.0, 7, 7),  # older than the previous report
    ],
)
def test_invalid_and_out_of_order_reports_are_ignored(report):
    tracker = RequestFlowTracker()
    tracker.observe(5.0, 5.0, 3, 2)

    tracker.observe(*report)

    assert tracker.flow(10.0) == (3.0, 2.0)


def test_mean_request_duration_is_a_moving_mean_over_about_200_completions():
    tracker = RequestFlowTracker()
    for bad in (0.0, -1.0, math.nan, math.inf):
        tracker.observe_duration(bad, 10)
        tracker.observe_duration(10.0, bad)
    assert tracker.mean_duration_s is None

    tracker.observe_duration(100.0, 1)
    first = tracker.mean_duration_s
    # 200 completions move the mean by 1 - 1/e of the difference ...
    tracker.observe_duration(200.0, 200)
    second = tracker.mean_duration_s
    # ... and a single one barely moves it.
    tracker.observe_duration(1000.0, 1)

    assert first == 100.0
    assert second == pytest.approx(163.212, abs=1e-3)
    assert tracker.mean_duration_s == pytest.approx(167.385, abs=1e-3)


# -- Feed ----------------------------------------------------------------------


def test_state_reads_the_flow_at_the_planner_clock():
    state = StubFleet("agg", decode=2).st
    state.observe_request_flow(5.0, 5.0, 10, 4)
    before_the_first_tick = state.recent_request_flow()

    state.observe_clock(5.0)
    fresh = state.recent_request_flow()
    state.observe_clock(70.0)

    assert before_the_first_tick is None
    assert fresh == (10.0, 4.0)
    assert state.recent_request_flow() is None
    assert (state._clock_start_s, state._clock_now_s) == (5.0, 70.0)


@pytest.mark.parametrize(
    ("change", "flow"),
    [
        ({}, FLOW),
        # Nothing completed: no request duration.
        ({"shape_count": 0}, RequestFlowObservation(5.0, 30.0, 0.0, None)),
        # Without both counts and the interval length there is no flow.
        ({"shape_count": ABSENT}, None),
        ({"num_req": None}, None),
        ({"duration_s": ABSENT}, None),
        # The duration needs all three of its numbers.
        ({"avg_ttft_ms": ABSENT}, NO_DURATION),
        ({"avg_osl": ABSENT}, NO_DURATION),
        ({"avg_itl_ms": None}, NO_DURATION),
    ],
)
def test_replay_traffic_window_maps_to_a_request_flow(change, flow):
    window = {k: v for k, v in {**TRAFFIC, **change}.items() if v != ABSENT}

    assert _request_flow(window) == flow


def test_build_tick_input_fills_the_flow_of_this_tick_alone():
    adapter = ReplayPlannerAdapter.__new__(ReplayPlannerAdapter)
    adapter._prefill_fpm_cache = {}
    adapter._decode_fpm_cache = {}
    later = {**TRAFFIC, "num_req": 10, "shape_count": 4}

    tick = ScheduledTick(at_s=5.0)

    load_tick = adapter._build_tick_input(tick, {**SNAPSHOT, "traffic": dict(TRAFFIC)})
    throughput_tick = adapter._build_tick_input(
        ScheduledTick(at_s=10.0, need_traffic_metrics=True),
        {**SNAPSHOT, "traffic": later},
    )

    # Every tick with a traffic window carries that window's flow; the
    # throughput tick's TrafficObservation is the merge since the last one.
    assert load_tick.traffic is None and load_tick.request_flow == FLOW
    assert throughput_tick.traffic.num_req == 40.0
    assert throughput_tick.request_flow == RequestFlowObservation(5.0, 10.0, 4.0, 2.8)
    # The recorded tick input carries the flow.
    record = adapter._tick_input_record
    assert record(load_tick)["request_flow"] == asdict(FLOW)
    assert record(adapter._build_tick_input(tick, SNAPSHOT))["request_flow"] is None


def test_replay_ticks_feed_the_scaling_state_through_the_tick_input():
    # The real chain: replay snapshot -> _build_tick_input ->
    # TickInput.request_flow -> OrchestratorEngineAdapter.tick -> state.
    config = StubFleet(
        "agg",
        load_scale_down_min_completion_ratio=0.7,
        report_interval_hours=None,
        live_dashboard_port=0,
    ).config
    # 50 of 100 requests completed, after 7.8 s each; then nothing completed.
    slow = {**TRAFFIC, "num_req": 100, "shape_count": 50, "avg_ttft_ms": 5800.0}
    idle = {**TRAFFIC, "shape_count": 0}

    with create_replay_planner_adapter(
        config, caps(), capture_details=False
    ) as adapter:
        state = adapter._engine._scaling_state
        adapter.start()
        adapter.on_tick({**SNAPSHOT, "tick_ordinal": 0})  # no traffic window
        fed_without_a_window = state._request_flow.fed
        for ordinal, traffic in enumerate([TRAFFIC] * 13 + [slow, idle], start=1):
            adapter.on_tick(
                {**SNAPSHOT, "tick_ordinal": ordinal, "traffic": dict(traffic)}
            )

    assert not fed_without_a_window
    # Ticks of 5 s: the 60 s window holds the last 12.
    assert state._clock_now_s - state._clock_start_s == 75.0
    assert state.recent_request_flow() == (430.0, 170.0)
    # The mean moves with the 50 completions; the idle tick leaves it alone.
    assert state._request_flow.mean_duration_s == pytest.approx(
        2.8 + 5.0 * (1.0 - math.exp(-50 / 200))
    )


# A 30 s report that ended 70 s before the tick is past its window and grace.
@pytest.mark.parametrize(("age_s", "flow"), [(None, (120.0, 90.0)), (70.0, None)])
async def test_engine_adapter_feeds_the_flow_to_the_load_gates(age_s, flow):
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

    end_s = None if age_s is None else tick.at_s - age_s
    report = replace(RequestFlowObservation(30, 120.0, 90.0, 2.5), end_s=end_s)
    await adapter.tick(tick, TickInput(now_s=tick.at_s, request_flow=report))

    state = adapter._scaling_state
    assert state.recent_request_flow() == flow
    assert state._request_flow.mean_duration_s == 2.5


# -- Warning when the flow never arrives ---------------------------------------


RATIO = {"load_scale_down_min_completion_ratio": 0.7}
SPACING = {"load_scale_down_spacing_request_factor": 1.0}


# The first tick is at 5 s. The host gets five minutes of ticks to report a
# flow, or two throughput intervals when that is longer. Ticks without FPM
# count like the others.
@pytest.mark.parametrize(
    ("gate", "interval_s", "fed", "no_fpm", "warns_at"),
    [
        (RATIO, 60, False, (), 305.0),
        (RATIO, 180, False, (), 365.0),
        (SPACING, 600, False, ("prefill", "decode"), 1205.0),
        (RATIO, 180, True, (), None),
        # The cooldown and the hold read no flow.
        ({"load_scale_cooldown_seconds": 30.0}, 180, False, (), None),
        ({"load_scale_down_hold_share_ticks": 0.5}, 180, False, (), None),
    ],
)
def test_gates_warn_once_without_a_flow(
    gate, interval_s, fed, no_fpm, warns_at, caplog
):
    config = dict(gate, throughput_adjustment_interval_seconds=interval_s)
    fleet = StubFleet("agg", decode=2, **config)
    warned = []

    with caplog.at_level("WARNING"):
        for _ in range(300):
            now = fleet.tick(flow=(1, 1) if fed else None, no_fpm=no_fpm).t
            messages = [record.getMessage() for record in caplog.records]
            warned += [(now, text) for text in messages if "no request flow" in text]
            caplog.clear()

    assert [now for now, _ in warned] == ([] if warns_at is None else [warns_at])
    assert all(f"in the first {warns_at - 5:.0f} s" in text for _, text in warned)
