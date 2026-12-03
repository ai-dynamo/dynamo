# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``throughput_mode="feedforward"`` next to ``"floor"``: the
lift to the model's count and the scale-down target that steps a pool on a
load tick where every engine is idle.

``ThroughputFleet`` stubs: 60 s throughput interval, 5 s load ticks, SLA
5000 ms / 50 ms, so the default 100 output tokens stay 5 s in a decode pool.
"""

from __future__ import annotations

from typing import Any

import pytest

from dynamo.planner.tests.scaling_stubs import (
    ALL,
    DOWN,
    INTERVAL_S,
    UP,
    ThroughputFleet,
    rps,
)

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

FF: dict[str, Any] = dict(throughput_mode="feedforward")
STEP = "throughput_scale_down"


def agg(decode: int = 12, capacity: float = 2.0, **config: Any):
    """Aggregated fleet whose model answers ``capacity`` rps per worker."""
    fleet = ThroughputFleet("agg", 0, decode, **{**FF, **config})
    fleet.models["decode"].set(capacity)
    return fleet


def disagg(prefill: int = 12, decode: int = 4, **config: Any):
    """Disaggregated fleet: 2 rps per prefill worker, 10 per decode worker."""
    fleet = ThroughputFleet("disagg", prefill, decode, **{**FF, **config})
    fleet.models["prefill"].set(2.0)
    fleet.models["decode"].set(10.0)
    return fleet


def steady(fleet: ThroughputFleet, demand_rps: float, intervals: int = 5, **kw: Any):
    """``intervals`` throughput intervals of a busy fleet at a constant
    demand, with the host applying nothing: the demand reference of the lift
    is known afterwards (four earlier ticks)."""
    for _ in range(intervals):
        fleet.interval(rps(demand_rps), apply=False, **kw)


def test_floor_mode_lifts_on_every_load_tick_and_never_steps():
    fleet = ThroughputFleet("agg", 0, 4)
    fleet.models["decode"].set(2.0)

    lifted = fleet.tick(arrivals=rps(20))
    assert fleet.floors[1] == 10
    assert lifted.decision == (None, 10)

    # 10 rps need 5 of the 10 workers: the idle fleet loses the one replica
    # the load loop takes, not five.
    idle = fleet.tick(arrivals=rps(10), idle=ALL)
    assert fleet.floors[1] == 5
    assert (idle.decision, idle.reason) == ((None, 9), "scale_down")
    assert fleet.targets == (None, None)


@pytest.mark.parametrize(
    ("mode", "bound", "idle_decision"),
    # Floor mode: the current count, which holds the idle
    # scale-down. Feedforward: the neutral bound max(1, min_endpoint).
    [("floor", 4, None), ("feedforward", 2, (None, 3))],
)
def test_tick_without_a_capacity_answer_sets_no_bound_to_lift_to(
    mode, bound, idle_decision, caplog
):
    fleet = agg(4, throughput_mode=mode, min_endpoint=2)
    fleet.tick(arrivals=rps(20), apply=False)
    assert fleet.floors[1] == 10

    fleet.models["decode"].set(None)
    idle = fleet.tick(arrivals=rps(20), idle=ALL, apply=False)

    assert fleet.floors[1] == bound
    assert fleet.throughput_reason == "model_not_ready"
    assert fleet.targets[1] is None
    assert idle.decision == idle_decision
    assert ("holding at the current replica count" in caplog.text) == (mode == "floor")
    # The 10 of the earlier sized tick is no bound to lift to.
    assert fleet.tick(d=UP).decision == (None, 5)


@pytest.mark.parametrize(
    ("demand_rps", "floors", "prefill_up", "decode_up"),
    [
        # The load loop asks for 5 prefill workers, the model says 10.
        (20.0, (10, 10), (10, 1), (10, 10)),
        # The model says 2: the lift is never below the load loop's own.
        (4.0, (2, 2), (5, 1), (5, 2)),
    ],
)
def test_load_scale_up_of_a_pool_is_sized_by_the_model(
    demand_rps, floors, prefill_up, decode_up
):
    fleet = disagg(4, 1)
    fleet.models["decode"].set(2.0)
    # The first observed fleet is no bound.
    fleet.tick()
    assert fleet.floors == (1, 1)

    held = fleet.interval(rps(demand_rps))
    # The load loop is content: the model's count alone lifts nothing.
    assert fleet.floors == floors
    assert {tick.decision for tick in held} == {None}

    # For the pool that scales up only.
    tick = fleet.tick(p=UP)
    assert (tick.decision, tick.reason_prefill) == (prefill_up, "scale_up")
    assert fleet.tick(d=UP).decision == decode_up


@pytest.mark.parametrize(
    ("workers", "earlier", "demand_rps", "rose"),
    [
        # 4 workers at a mean of 8 rps: one worker's share is 2 rps.
        (4, 5, 10.0, True),
        (4, 5, 9.9, False),
        # 1 worker: the demand has to double.
        (1, 5, 16.0, True),
        # The mean needs four earlier throughput ticks.
        (4, 4, 16.0, True),
        (4, 3, 16.0, False),
    ],
)
def test_demand_rise_of_one_replica_share_lifts_the_pool(
    workers, earlier, demand_rps, rose
):
    fleet = agg(workers, capacity=0.5)
    steady(fleet, 8.0, intervals=earlier)
    assert fleet.floors[1] == 16

    tick = fleet.tick(arrivals=rps(demand_rps))

    # demand * n >= mean * (n + 1).
    assert fleet.pool().demand_rose is rose
    assert tick.decision == ((None, fleet.floors[1]) if rose else None)


@pytest.mark.parametrize(("mode", "late"), [("feedforward", 5), ("floor", 10)])
def test_sizing_is_used_for_two_throughput_intervals(mode, late):
    fleet = agg(4, throughput_mode=mode)
    steady(fleet, 2)
    fleet.tick(arrivals=rps(20), apply=False)  # bound 10 (and demand rose)
    fleet.now += 2 * INTERVAL_S - fleet.tick_s

    decisions = [fleet.tick(d=UP, apply=False).decision for _ in range(2)]

    # Two intervals old, then older: feedforward reads the neutral bound,
    # no target and no rise; floor mode keeps its stored bound.
    assert decisions == [(None, 10), (None, late)]
    if mode == "feedforward":
        state = (fleet.floors[1], fleet.targets[1], fleet.pool().demand_rose)
        assert state == (1, None, False)


@pytest.mark.parametrize(
    ("config", "demand_rps", "target"),
    [
        # ceil(10 rps / (utilization * 2 rps per worker)).
        ({}, 10, 5),
        (dict(throughput_target_utilization=0.7), 10, 8),
        # Never below the endpoint minimum.
        (dict(min_endpoint=3), 2, 3),
    ],
)
def test_idle_fleet_steps_to_the_demand_over_the_capacity(config, demand_rps, target):
    fleet = agg(12, **config)

    busy = fleet.tick(arrivals=rps(demand_rps))
    idle = fleet.tick(idle=ALL)

    assert fleet.targets[1] == target
    assert busy.decision is None
    # The idle path of the load loop asks for 11.
    assert (idle.decision, idle.reason) == ((None, target), STEP)


def test_target_rounds_like_the_lower_bound():
    # 2.1 rps over 0.7 x 1 rps per worker is 3.0000000000000004 in floats.
    fleet = agg(12, capacity=1.0, throughput_target_utilization=0.7)

    fleet.tick(arrivals=rps(2.1))
    idle = fleet.tick(idle=ALL)

    assert (fleet.floors[1], fleet.targets[1]) == (4, 4)
    assert (idle.decision, idle.reason) == ((None, 4), STEP)


def test_target_rounding_decides_the_step_when_the_lower_bound_is_capped():
    fleet = agg(
        1,
        capacity=1.0,
        throughput_target_utilization=0.7,
        max_throughput_scaling_replicas=2,
    )

    # The bound rises by at most 2 per throughput tick (1 -> 3, target 4).
    fleet.tick(arrivals=rps(2.1))
    fleet.decode = 5
    idle = fleet.tick(idle=ALL)

    assert (fleet.floors[1], fleet.targets[1]) == (3, 4)
    assert (idle.decision, idle.reason) == ((None, 4), STEP)


@pytest.mark.parametrize(
    ("idle", "straggler", "no_fpm", "decision"),
    [
        (ALL, (), (), (5, 1)),
        # Otherwise the load loop alone acts: one replica less for a pool
        # whose engines are all idle.
        (["prefill"], (), (), (11, 4)),
        (ALL, ["decode"], (), (11, 4)),
        # A pool without FPMs counts as busy.
        (ALL, (), ["decode"], (11, 4)),
    ],
)
def test_target_steps_only_while_every_engine_of_every_pool_is_idle(
    idle, straggler, no_fpm, decision
):
    fleet = disagg(12, 4)

    tick = fleet.tick(arrivals=rps(10), idle=idle, straggler=straggler, no_fpm=no_fpm)

    stepped = decision == (5, 1)
    assert fleet.targets == (5, 1)
    assert tick.decision == decision
    assert [
        reason == STEP
        for reason in (tick.reason, tick.reason_prefill, tick.reason_decode)
    ] == [stepped] * 3


def test_step_goes_no_further_than_the_lower_bound_and_the_delta_cap():
    fleet = agg(12, max_throughput_scaling_replicas=3)

    # The bound falls by at most 3 per throughput tick (12 -> 9, target 5).
    assert fleet.tick(arrivals=rps(10), idle=ALL).decision == (None, 9)
    # The host added replicas since: one load tick takes at most 3 back ...
    fleet.decode = 13
    assert fleet.tick(idle=ALL).decision == (None, 10)
    # ... and the next one stops at the bound.
    assert fleet.tick(idle=ALL).decision == (None, 9)


def test_load_scale_up_makes_the_target_stale_until_the_next_sized_tick():
    fleet = agg(12)
    assert fleet.tick(arrivals=rps(10), d=UP, apply=False).decision == (None, 13)

    # The target was sized before the load loop found the pool short.
    stale = fleet.tick(idle=ALL, apply=False)
    assert fleet.targets[1] == 5
    assert (stale.decision, stale.reason) == ((None, 11), "scale_down")

    renewed = fleet.tick(arrivals=rps(10), idle=ALL)
    assert (renewed.decision, renewed.reason) == ((None, 5), STEP)
    # The label of a step does not stick to the pool.
    later = fleet.tick(d=DOWN)
    assert (later.decision, later.reason) == ((None, 4), "scale_down")


@pytest.mark.parametrize(
    ("wish", "stale", "reasons"),
    [
        # The pool that asked for more loses the one replica of the load
        # loop's idle path; the other pool is stepped to its target.
        pytest.param(dict(p=UP), (11, 1), ("scale_down", STEP), id="prefill"),
        pytest.param(dict(d=UP), (5, 3), (STEP, "scale_down"), id="decode"),
    ],
)
def test_load_scale_up_of_a_disagg_pool_makes_its_own_target_stale(
    wish, stale, reasons
):
    fleet = disagg(12, 4)
    fleet.tick(arrivals=rps(10), apply=False)
    assert fleet.targets == (5, 1)
    assert fleet.tick(apply=False, **wish).changed

    idle = fleet.run(2 * fleet.tick_s, idle=ALL, apply=False)
    renewed = fleet.tick(arrivals=rps(10), idle=ALL, apply=False)

    # Not before the next throughput tick sizes the target again.
    assert [tick.decision for tick in idle] == [stale] * 2
    assert (idle[0].reason_prefill, idle[0].reason_decode) == reasons
    assert renewed.decision == (5, 1)


def test_raise_of_an_idle_pool_to_the_endpoint_minimum_makes_the_target_stale():
    fleet = agg(2, min_endpoint=3)
    fleet.tick(arrivals=rps(10), apply=False)
    assert fleet.targets[1] == 5
    # The idle path asks for the endpoint minimum: one more replica.
    assert fleet.tick(idle=ALL, apply=False).decision == (None, 3)

    # The host added replicas since.
    fleet.decode = 12
    stale = fleet.tick(idle=ALL, apply=False)
    renewed = fleet.tick(arrivals=rps(10), idle=ALL)

    assert (stale.decision, stale.reason) == ((None, 11), "scale_down")
    assert (renewed.decision, renewed.reason) == ((None, 5), STEP)


@pytest.mark.parametrize(
    ("interval_s", "osl", "acts"),
    [
        (60, 1200.0, True),  # 60 s = throughput_adjustment_interval_seconds
        (60, 1201.0, False),
        (30, 601.0, False),
    ],
)
def test_decode_needs_requests_that_fit_in_the_throughput_interval(
    interval_s, osl, acts
):
    fleet = disagg(12, 4, throughput_adjustment_interval_seconds=interval_s)

    step = fleet.tick(arrivals=rps(10), idle=ALL, osl=osl)
    fleet.models["decode"].set(1.0)
    lift = fleet.tick(arrivals=rps(10), d=UP, osl=osl)

    # Prefill is stepped to its target either way; decode goes to its
    # target, or loses the one replica of the load loop's idle path.
    assert step.decision == ((5, 1) if acts else (5, 3))
    # Decode count 10: the load loop's +1 is sized by it, or stands alone.
    assert lift.decision == (5, 10 if acts else 4)


def test_step_skips_the_cooldown():
    fleet = agg(13, load_scale_cooldown_seconds=600)
    start = fleet.tick(d=DOWN)
    assert start.decision == (None, 12)

    tick = fleet.tick(arrivals=rps(10), idle=ALL)

    # The cooldown holds the one less the idle path asks for, not the step.
    # The step starts no cooldown, but it starts the spacing clock.
    assert tick.gate_reason() == "scale_cooldown"
    assert (tick.decision, tick.reason) == ((None, 5), STEP)
    assert fleet.st._load_cooldown_until_s["decode"] == start.t + 600
    assert fleet.st._last_scale_down_s["decode"] == tick.t


def test_step_next_to_a_load_change_of_the_other_pool_starts_no_cooldown():
    fleet = disagg(12, 4, load_scale_cooldown_seconds=600)

    # Decode requests do not fit in the throughput interval: prefill is
    # stepped to its target, decode loses the one replica of the idle path.
    mixed = fleet.tick(arrivals=rps(10), idle=ALL, osl=1201.0)
    after = fleet.tick(p=UP, d=UP)

    # Only decode waits out a cooldown.
    assert mixed.decision == (5, 3)
    assert (mixed.reason_prefill, mixed.reason_decode) == (STEP, "scale_down")
    assert after.decision == (6, 3)
    assert after.gate_reason("decode") == "scale_cooldown"


@pytest.mark.parametrize(
    ("tick", "decision"),
    [
        # A raise to min_endpoint is no scale-up of the latency check: the
        # model's 10 does not size it.
        (dict(), (None, 3)),
        # One more replica that only reaches min_endpoint is not told apart
        # from the raise; a scale-up above it is lifted.
        (dict(d=UP), (None, 3)),
        (dict(d=4), (None, 10)),
    ],
)
def test_raise_to_the_endpoint_minimum_is_not_lifted(tick, decision):
    fleet = agg(2, min_endpoint=3)
    steady(fleet, 20.0)
    assert fleet.floors[1] == 10

    assert fleet.tick(apply=False, **tick).decision == decision
