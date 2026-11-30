# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the request flow the load gates read: the tracker (window,
staleness, mean request duration), its feed from the replay traffic window,
and the warning when a gate needs a flow that never arrives. The feed of a
live planner: ``test_request_flow_live_feed.py``."""

from __future__ import annotations

import math
from dataclasses import asdict

import pytest

from dynamo.planner.core import RequestFlowObservation
from dynamo.planner.core.request_flow import RequestFlowTracker
from dynamo.planner.core.types import ScheduledTick
from dynamo.planner.offline.replay_adapter import ReplayPlannerAdapter, _request_flow
from dynamo.planner.tests.scaling_stubs import StubFleet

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
ABSENT = "absent"  # marks a key a test leaves out of TRAFFIC
# What else a replay tick's snapshot needs here.
SNAPSHOT = {
    "active_prefill_count": 0,
    "active_decode_count": 2,
    "active_prefill_ids": [],
    "active_decode_ids": [0, 1],
}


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
        # 40 s reports: when the next one is late the latest alone is the flow.
        (40.0, 60.0, (30.0, 1.0)),
        # 180 s reports: a window of one interval, the same grace.
        (180.0, 359.9, (30.0, 1.0)),
        (180.0, 360.0, None),
        # Read before the latest report ends: it is no flow.
        (180.0, -1.0, None),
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


@pytest.mark.parametrize(
    "report",
    [
        (math.nan, 5.0, 1, 1),
        (25.0, -5.0, 1, 1),
        (25.0, 5.0, 1, -1),
        (20.0, 5.0, 7, 7),  # same time as the previous report
    ],
)
def test_invalid_and_out_of_order_reports_are_ignored(report):
    tracker = RequestFlowTracker()
    tracker.observe(20.0, 5.0, 3, 2)

    tracker.observe(*report)

    assert tracker.flow(25.0) == (3.0, 2.0)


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
        ({"avg_ttft_ms": ABSENT}, RequestFlowObservation(5.0, 30.0, 12.0, None)),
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


RATIO = {"load_scale_down_min_completion_ratio": 0.7}
SPACING = {"load_scale_down_spacing_request_factor": 1.0}


# The first tick is at 5 s. The host gets five minutes of ticks to report a
# flow, or two throughput intervals when that is longer.
@pytest.mark.parametrize(
    ("gate", "interval_s", "fed", "warns_at"),
    [
        (RATIO, 60, False, 305.0),
        (SPACING, 600, False, 1205.0),
        (RATIO, 180, True, None),
        # The cooldown and the hold read no flow.
        ({"load_scale_cooldown_seconds": 30.0}, 180, False, None),
    ],
)
def test_gates_warn_once_without_a_flow(gate, interval_s, fed, warns_at, caplog):
    config = dict(gate, throughput_adjustment_interval_seconds=interval_s)
    fleet = StubFleet("agg", decode=2, **config)
    warned = []

    with caplog.at_level("WARNING"):
        for _ in range(300):
            now = fleet.tick(flow=(1, 1) if fed else None).t
            messages = [record.getMessage() for record in caplog.records]
            warned += [(now, text) for text in messages if "no request flow" in text]
            caplog.clear()

    assert [now for now, _ in warned] == ([] if warns_at is None else [warns_at])
    assert all(f"in the first {warns_at - 5:.0f} s" in text for _, text in warned)
