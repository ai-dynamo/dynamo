# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``throughput_mode="feedforward"``: the load loop keeps the
level, the throughput model sizes changes.

- the lower bound (1 until a throughput tick sizes the pool, neutral again
  for a pool without a capacity answer, after a tick that sizes nothing and
  once the sizing is two intervals old) next to the ``"floor"`` mode,
- the lift: on a scale-up of the pool's latency check that no cooldown
  holds, or after a demand rise of one replica's share,
- the scale-down target, which steps a pool only on a load tick where every
  engine of every pool is idle, and what else blocks the step,
- the decode-residence rule, cooldown and hold next to a lift and a step,
  the aggregated pool, a pool below its endpoint minimum.

Config validation of the mode is in ``test_scaling_knobs_config.py``, a
capacity that misses the SLA in ``test_throughput_capacity.py``.

The fleets are ``ThroughputFleet`` stubs (60 s throughput interval, 5 s load
ticks, SLA 5000 ms / 50 ms): a test sets the per-pool latency sub-decisions
and the capacity answers, everything else is the real code. A request stays
``osl x 50 ms`` in a decode pool: 5 s at the default 100 output tokens.
"""

from __future__ import annotations

from typing import Any, Optional

import pytest

from dynamo.planner.core.types import TrafficObservation
from dynamo.planner.tests.throughput_stubs import (
    ALL,
    DOWN,
    HOLD,
    INTERVAL_S,
    UP,
    ThroughputFleet,
)

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

FF: dict[str, Any] = dict(throughput_mode="feedforward")
STEP = "throughput_scale_down"


def rps(value: float) -> float:
    """Arrivals of one throughput interval at ``value`` requests per second."""
    return value * INTERVAL_S


def agg(decode: int = 12, capacity: Optional[float] = 2.0, **config: Any):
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


# ---------------------------------------------------------------------------
# Mode "floor" (default) and the lower bound
# ---------------------------------------------------------------------------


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
    # None of the feedforward state is kept.
    assert fleet.targets == (None, None)
    assert len(fleet.st._demand_history) == 0
    assert fleet.st._decode_residence_s is None


@pytest.mark.parametrize("mode", ["floor", "feedforward"])
def test_no_lift_before_a_throughput_tick_sized_the_pool(mode):
    fleet = ThroughputFleet("agg", 0, 12, throughput_mode=mode)

    fleet.tick()
    fleet.decode = 4
    tick = fleet.tick(d=UP)

    # The first observed fleet (12) is no bound.
    assert fleet.floors[1] == 1
    assert tick.decision == (None, 5)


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
    # The warning says what happens to the pool in each mode.
    assert ("holding at the current replica count" in caplog.text) == (mode == "floor")
    # The 10 of the earlier sized tick is no bound to lift to.
    assert fleet.tick(d=UP).decision == (None, 5)


@pytest.mark.parametrize(
    ("mode", "unsized", "floors", "reasons", "targets"),
    [
        # Feedforward: the neutral bound max(1, min_endpoint) and no target
        # for the pool; the other pool is sized as usual.
        ("feedforward", "prefill", (1, 1), ("model_not_ready", "set_lower_bound"), 1),
        ("feedforward", "decode", (5, 1), ("set_lower_bound", "model_not_ready"), 5),
        # Floor mode: both pools hold at their current counts.
        ("floor", "prefill", (12, 4), ("model_not_ready", "partner_not_ready"), None),
    ],
)
def test_disaggregated_pool_without_a_capacity_answer(
    mode, unsized, floors, reasons, targets
):
    fleet = disagg(12, 4, throughput_mode=mode, min_endpoint=0)
    fleet.tick(arrivals=rps(10), apply=False)
    assert fleet.floors == (5, 1)

    fleet.models[unsized].set(None)
    fleet.tick(arrivals=rps(10), apply=False)

    diagnostics = fleet.st.diagnostics()
    assert fleet.floors == floors
    assert (
        diagnostics.throughput_decision_reason_prefill,
        diagnostics.throughput_decision_reason_decode,
    ) == reasons
    assert fleet.throughput_reason == "model_not_ready"
    assert fleet.pool(unsized).target is None
    assert fleet.pool(ALL[unsized == "prefill"]).target == targets


# ---------------------------------------------------------------------------
# The lift: when the model's count lifts a pool
# ---------------------------------------------------------------------------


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

    held = fleet.interval(rps(demand_rps))
    # The load loop is content: the model's count alone lifts nothing.
    assert fleet.floors == floors
    assert {tick.decision for tick in held} == {None}

    # For the pool that scales up only.
    tick = fleet.tick(p=UP)
    assert (tick.decision, tick.reason_prefill) == (prefill_up, "scale_up")
    assert fleet.tick(d=UP).decision == decode_up


def test_cooldown_holds_a_load_scale_up_and_its_lift_but_not_a_demand_rise():
    fleet = agg(5, capacity=0.5, load_scale_cooldown_seconds=600)
    steady(fleet, 8.0)
    assert fleet.floors[1] == 16
    assert fleet.tick(d=DOWN).decision == (None, 4)

    held = fleet.tick(d=UP)
    # The lift reads the decision after the gates.
    assert held.gate["decode"] == (None, "scale_cooldown")
    assert held.decision is None

    # A demand rise is no decision of the load loop: 10 rps on 4 workers.
    risen = fleet.tick(arrivals=rps(10.0))
    assert (risen.decision, risen.reason) == ((None, 20), "scale_up")
    # A lift is a change of the load loop: it restarts the cooldown.
    assert fleet.st._load_cooldown_until_s["decode"] == risen.t + 600


@pytest.mark.parametrize(
    ("workers", "demand_rps", "rose"),
    [
        # 4 workers at a mean of 8 rps: one worker's share is 2 rps.
        (4, 10.0, True),
        (4, 9.9, False),
        # 1 worker: the demand has to double.
        (1, 16.0, True),
        (1, 15.9, False),
        # 10 workers: 10 percent.
        (10, 8.8, True),
        (10, 8.7, False),
    ],
)
def test_demand_rise_of_one_replica_share_lifts_the_pool(workers, demand_rps, rose):
    fleet = agg(workers, capacity=0.5)
    steady(fleet, 8.0)
    assert fleet.floors[1] == 16

    tick = fleet.tick(arrivals=rps(demand_rps))

    # demand * n >= mean * (n + 1).
    assert fleet.pool().demand_rose is rose
    assert tick.decision == ((None, fleet.floors[1]) if rose else None)


def test_demand_rise_is_judged_per_pool():
    fleet = disagg(10, 1)
    fleet.models["prefill"].set(0.5)
    fleet.models["decode"].set(2.0)
    steady(fleet, 8.0)

    tick = fleet.tick(arrivals=rps(9.0))

    # +12.5 percent: a share of the ten prefill workers, not of the one
    # decode worker (whose model count is 5).
    assert (fleet.pool("prefill").demand_rose, fleet.pool().demand_rose) == (
        True,
        False,
    )
    assert fleet.floors == (18, 5)
    assert tick.decision == (18, 1)


@pytest.mark.parametrize(
    ("earlier", "before_rps", "demand_rps", "rose"),
    [(3, 8.0, 16.0, False), (4, 8.0, 16.0, True), (5, 0.0, 0.0, False)],
)
def test_demand_rise_needs_four_earlier_throughput_ticks_and_a_demand(
    earlier, before_rps, demand_rps, rose
):
    fleet = agg(4, capacity=0.5)
    steady(fleet, before_rps, intervals=earlier)
    # Both builtin consumers of a throughput tick count it once.
    assert len(fleet.st._demand_history) == earlier

    fleet.tick(arrivals=rps(demand_rps), apply=False)

    assert fleet.pool().demand_rose is rose


@pytest.mark.parametrize(
    ("interval_s", "demand_rps", "rose"),
    [
        # The reference is the mean of the earlier throughput ticks within
        # max(300 s, 5 x throughput_adjustment_interval_seconds). The stub
        # ticks every 60 s: 4 at 4 rps, then 4 at 8 rps. 300 s hold the four
        # at 8 rps (the tick 300 s back is on the open end): with 4 workers
        # a rise from 10 rps on.
        (60, 10.0, True),
        (60, 9.5, False),
        (15, 10.0, True),  # not 75 s, which would hold one tick
        (61, 9.5, True),  # 305 s: five ticks, mean 7.2 rps
        (120, 8.0, True),  # 600 s: all eight, mean 6 rps
    ],
)
def test_demand_reference_window_follows_the_throughput_interval(
    interval_s, demand_rps, rose
):
    fleet = agg(4, capacity=0.5, throughput_adjustment_interval_seconds=interval_s)
    steady(fleet, 4.0, intervals=4)
    steady(fleet, 8.0, intervals=4)

    fleet.interval(rps(demand_rps), apply=False)

    assert fleet.pool().demand_rose is rose


def test_demand_rise_lifts_until_the_next_throughput_tick():
    fleet = agg(4, capacity=0.5)
    steady(fleet, 8.0)

    risen = fleet.interval(rps(10.0), apply=False)[-1]
    during = fleet.run(INTERVAL_S - fleet.tick_s, apply=False)
    after = fleet.tick(arrivals=rps(10.0), apply=False)

    assert risen.decision == (None, 20)
    assert {tick.decision for tick in during} == {(None, 20)}
    # The same demand again: the mean of the window is 8.5 rps, no rise.
    assert after.decision is None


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


@pytest.mark.parametrize("duration_s", [INTERVAL_S, 0.0])
@pytest.mark.parametrize(("mode", "floor"), [("feedforward", 2), ("floor", 10)])
def test_throughput_tick_that_sizes_nothing(mode, floor, duration_s):
    fleet = agg(4, throughput_mode=mode, min_endpoint=2)
    fleet.tick(arrivals=rps(20), apply=False)
    assert fleet.floors[1] == 10

    # A tick without a prediction, or without a traffic duration.
    fleet.st.advance_throughput_from_prediction(
        TrafficObservation(duration_s=duration_s, num_req=0, isl=1000, osl=100),
        predicted_num_req=None if duration_s else 0.0,
        predicted_isl=1000,
        predicted_osl=100,
        predicted_kv_hit_rate=None,
    )

    # Feedforward: the neutral bound max(1, min_endpoint) and no target at
    # once. Floor mode keeps its stored bound.
    assert (fleet.floors[1], fleet.targets[1]) == (floor, None)
    assert fleet.tick(d=UP).decision == (None, max(5, floor))


# ---------------------------------------------------------------------------
# The scale-down target and its step on a load tick
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "demand_rps", "target", "to"),
    [
        # ceil(10 rps / (utilization * 2 rps per worker)).
        ({}, 10, 5, 5),
        (dict(throughput_target_utilization=0.7), 10, 8, 8),
        (dict(throughput_target_utilization=2.0), 10, 3, 3),
        # Never below the endpoint minimum. No demand needs that minimum
        # and no model (no capacity answer here), but at least one replica.
        (dict(min_endpoint=3), 2, 3, 3),
        (dict(capacity=None, min_endpoint=3), 0, 3, 3),
        (dict(capacity=None, min_endpoint=0), 0, 1, 1),
        (dict(min_endpoint=0), 1e-9, 1, 1),
        # 64 GPUs = 8 workers.
        (dict(min_gpu_budget=64, max_gpu_budget=200), 10, 5, 8),
    ],
)
def test_idle_fleet_steps_to_the_demand_over_the_capacity(
    config, demand_rps, target, to
):
    fleet = agg(12, **config)

    busy = fleet.tick(arrivals=rps(demand_rps))
    idle = fleet.tick(idle=ALL)

    assert fleet.targets[1] == target
    assert busy.decision is None
    # The idle path of the load loop asks for 11.
    assert (idle.decision, idle.reason) == ((None, to), STEP)


def test_target_uses_the_rate_of_the_sizing_not_a_diagnostics_field():
    fleet = disagg(12, 4)
    size = fleet.st._size_scale_down_target

    def without_diagnostics(*args: Any) -> None:
        fleet.st._diag_engine_rps_prefill = fleet.st._diag_engine_rps_decode = None
        size(*args)

    fleet.st._size_scale_down_target = without_diagnostics  # type: ignore[method-assign]
    fleet.tick(arrivals=rps(20), apply=False)

    # 2 and 10 rps per worker.
    assert (fleet.pool("prefill").sizing_rps, fleet.pool().sizing_rps) == (2.0, 10.0)
    assert fleet.targets == (10, 2)


@pytest.mark.parametrize(
    ("idle", "straggler", "no_fpm", "decision"),
    [
        (ALL, (), (), (5, 1)),
        # Otherwise the load loop alone acts: one replica less for a pool
        # whose engines are all idle.
        ((), (), (), None),
        (["prefill"], (), (), (11, 4)),
        (["decode"], (), (), (12, 3)),
        (ALL, ["decode"], (), (11, 4)),
        (ALL, ["prefill"], (), (12, 3)),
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

    # The cap also cut the bound of a growing demand (4 + 2), not the target.
    fleet = agg(4, capacity=0.5, max_throughput_scaling_replicas=2)
    fleet.tick(arrivals=rps(10), apply=False)
    assert (fleet.floors[1], fleet.targets[1]) == (6, 20)
    fleet.decode = 21
    assert fleet.tick(idle=ALL).decision == (None, 20)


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


def test_pool_at_its_target_is_left_to_the_load_loop():
    fleet = agg(5)

    tick = fleet.tick(arrivals=rps(10), idle=ALL)

    # The target is no lower bound: the idle path goes below it.
    assert fleet.targets[1] == 5
    assert (tick.decision, tick.reason) == ((None, 4), "scale_down")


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


@pytest.mark.parametrize(
    ("expected", "decision"),
    [
        # A prefill replica is starting (expected = ready): the load loop's
        # one less for prefill, the step for decode.
        (None, (11, 1)),
        # Decode is draining as well (3 expected, 4 ready).
        ((12, 3), (11, 3)),
    ],
)
def test_pool_in_transition_is_not_stepped(expected, decision):
    fleet = disagg(12, 4)

    tick = fleet.tick(arrivals=rps(10), idle=ALL, pending=(1, 0), expected=expected)

    assert fleet.targets == (5, 1)
    assert tick.decision == decision


def test_inflight_veto_does_not_hold_an_idle_fleet():
    fleet = agg(12, load_scale_down_min_completion_ratio=0.7)

    # Arrivals outpace completions: a busy pool keeps its replicas ...
    busy = fleet.tick(arrivals=rps(10), d=DOWN, flow=(100, 50))
    assert busy.gate["decode"] == (None, "scale_down_refused_inflight_growing")
    assert busy.decision is None
    # ... an idle one is exempt, and with it the step.
    assert fleet.tick(idle=ALL, flow=(100, 50)).decision == (None, 5)


# ---------------------------------------------------------------------------
# Decode pool: its requests must fit in the throughput interval
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("interval_s", "osl", "acts"),
    [
        (60, 100.0, True),  # 5 s in the pool
        (60, 1200.0, True),  # 60 s = throughput_adjustment_interval_seconds
        (60, 1201.0, False),
        (30, 600.0, True),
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


def test_decode_residence_is_kept_from_the_last_tick_with_output():
    fleet = disagg(12, 4)

    assert fleet.st._decode_residence_ok() is False
    fleet.tick(arrivals=rps(10), apply=False, osl=4000.0)
    assert fleet.st._decode_residence_s == 200.0
    fleet.tick(arrivals=0.0, apply=False, osl=0.0)
    assert fleet.st._decode_residence_s == 200.0
    fleet.tick(arrivals=rps(10), apply=False, osl=100.0)
    assert fleet.st._decode_residence_s == 5.0
    assert fleet.st._decode_residence_ok() is True


@pytest.mark.parametrize(
    ("wish", "decision"),
    # Only a scale-up of the pool's latency check stops the step (the real
    # check of an idle pool asks for one less; the stub states the others).
    [(HOLD, (5, 1)), (4, (5, 1)), (DOWN, (5, 1)), (UP, (5, 5))],
)
def test_decode_step_does_not_wait_for_the_latency_check_to_agree(wish, decision):
    fleet = disagg(12, 4)

    tick = fleet.tick(arrivals=rps(10), idle=ALL, d=wish)

    assert fleet.targets == (5, 1)
    assert tick.decision == decision


# ---------------------------------------------------------------------------
# Cooldown and hold next to a step
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "first", "stepped"),
    [("disagg", (12, 4), (5, 1)), ("agg", (None, 12), (None, 5))],
)
def test_step_skips_the_cooldown(mode, first, stepped):
    config: dict[str, Any] = dict(load_scale_cooldown_seconds=600)
    fleet = disagg(13, 5, **config) if mode == "disagg" else agg(13, **config)
    start = fleet.tick(p=DOWN, d=DOWN)
    assert start.decision == first

    tick = fleet.tick(arrivals=rps(10), idle=ALL)

    # The cooldown holds the one less the idle path asks for, not the step.
    assert {reason for _, reason in tick.gate.values()} == {"scale_cooldown"}
    assert (tick.decision, tick.reason) == (stepped, STEP)
    cooldown_until = fleet.st._load_cooldown_until_s
    assert {cooldown_until[pool] for pool in tick.gate} == {start.t + 600}


def test_step_starts_no_cooldown_but_restarts_the_hold_and_the_spacing_clock():
    fleet = agg(
        12, load_scale_cooldown_seconds=120, load_scale_down_hold_share_ticks=0.25
    )
    # 96 GPUs ready, 8 per replica: a scale-down needs 3 consecutive ticks.
    held = fleet.run(10, d=DOWN)
    assert {tick.gate["decode"][1] for tick in held} == {
        "scale_down_pending_consecutive"
    }
    assert fleet.st._load_down_streak["decode"] == 2

    tick = fleet.tick(arrivals=rps(10), idle=ALL)

    assert (tick.decision, tick.reason) == ((None, 5), STEP)
    assert fleet.st._load_cooldown_until_s["decode"] == float("-inf")
    assert fleet.st._load_down_streak["decode"] == 0
    assert fleet.st._last_scale_down_s["decode"] == tick.t


def test_step_with_a_load_scale_down_of_the_other_pool_starts_its_cooldown_only():
    fleet = disagg(12, 4, load_scale_cooldown_seconds=120)
    fleet.models["decode"].set(2.5)  # decode count 4 = its fleet

    tick = fleet.tick(arrivals=rps(10), idle=ALL)

    assert tick.decision == (5, 3)
    assert (tick.reason, tick.reason_prefill, tick.reason_decode) == (
        "scale_down",
        STEP,
        "scale_down",
    )
    assert fleet.st._load_cooldown_until_s == {
        "prefill": float("-inf"),
        "decode": tick.t + 120,
    }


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


# ---------------------------------------------------------------------------
# Aggregated pool, and a pool below its endpoint minimum
# ---------------------------------------------------------------------------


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


def test_aggregated_pool_has_no_decode_residence_rule():
    # Requests of 200 s: no obstacle to a step, nor to a lift.
    assert agg(12).tick(arrivals=rps(10), idle=ALL, osl=4000.0).decision == (None, 5)
    lift = agg(4, capacity=0.5).tick(arrivals=rps(8), d=UP, osl=4000.0)
    assert lift.decision == (None, 16)


@pytest.mark.parametrize(
    ("mode", "tick", "decision"),
    [
        # A raise to min_endpoint is no scale-up of the latency check:
        # the model's 10 does not size it.
        ("agg", dict(), (None, 3)),
        ("agg", dict(idle=ALL), (None, 3)),  # the idle path asks for 3 itself
        ("disagg", dict(idle=ALL), (3, 3)),
        # One more replica that only reaches min_endpoint is not told apart
        # from the raise; a scale-up above it is lifted.
        ("agg", dict(d=UP), (None, 3)),
        ("agg", dict(d=4), (None, 10)),
        ("disagg", dict(p=4), (10, 4)),
    ],
)
def test_raise_to_the_endpoint_minimum_is_not_lifted(mode, tick, decision):
    fleet = agg(2, min_endpoint=3) if mode == "agg" else disagg(2, 4, min_endpoint=3)
    steady(fleet, 20.0)
    assert fleet.floors[mode == "agg"] == 10

    assert fleet.tick(apply=False, **tick).decision == decision
