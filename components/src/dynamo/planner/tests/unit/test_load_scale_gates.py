# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the load gates of load scaling.

The gates are the cooldown, the fleet-share hold, the scale-down spacing and
the in-flight veto. The tests cover their order and the reasons they
publish, with and without Global Planner managed allocation.

Only the per-pool latency sub-decisions are stubbed (``scaling_stubs``). The
request-flow tracker and its feed: ``test_request_flow.py``.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import pytest

from dynamo.planner.tests.scaling_stubs import ALL, DOWN, MANAGED, UP, StubFleet, Tick

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

COOLDOWN = "scale_cooldown"
PENDING = "scale_down_pending_consecutive"
INFLIGHT = "scale_down_refused_inflight_growing"
SPACING = "scale_down_spacing"

# The field that switches each gate on, by the reason the gate publishes.
GATES: dict[str, dict[str, Any]] = {
    COOLDOWN: dict(load_scale_cooldown_seconds=30.0),
    PENDING: dict(load_scale_down_hold_share_ticks=0.5),
    SPACING: dict(load_scale_down_spacing_request_factor=1.0),
    INFLIGHT: dict(load_scale_down_min_completion_ratio=0.7),
}
WISH = {"prefill": "p", "decode": "d"}
RAMP = (100, 30)  # arrivals, completions per tick: in-flight work grows
# The load paths: (mode, (prefill, decode) replicas, the pool that wants to
# shrink). Each case below puts one gate on one of them.
AGG = ("agg", (0, 8), "decode")
ONLY_PREFILL = ("prefill", (8, 0), "prefill")
ONLY_DECODE = ("decode", (0, 8), "decode")
DISAGG_PREFILL = ("disagg", (8, 8), "prefill")
DISAGG_DECODE = ("disagg", (8, 8), "decode")


def _fleet(gate: str, mode: str = "disagg", size=(4, 4), **config: Any) -> StubFleet:
    """A fleet with one gate on (plus what ``config`` adds). It observed a
    mean request duration of 20 s, which only the spacing reads."""
    fleet = StubFleet(mode, *size, **{**GATES[gate], **config})
    fleet.st.observe_request_duration(20.0, 100)
    return fleet


def _armed(
    gate: str, mode: str, size: tuple[int, int], pool: str, managed: bool = False
) -> StubFleet:
    """A fleet on whose next tick ``gate`` alone holds a scale-down of ``pool``.

    The cooldown: right after a change. The hold (4 or 8 ticks here): on the
    first tick of the streak. The spacing (20 s): right after a scale-down.
    The in-flight veto: while completions are 30% of arrivals.
    """
    fleet = _fleet(gate, mode, size, **(MANAGED if managed else {}))
    if gate == COOLDOWN:
        assert fleet.tick(**{WISH[pool]: UP}).changed
    elif gate == SPACING:
        assert fleet.tick(**{WISH[pool]: DOWN}).changed
    elif gate == INFLIGHT:
        fleet.warm_up(60, RAMP)
    return fleet


def _reasons(ticks: list[Tick], pool: str = "decode") -> list[Optional[str]]:
    return [tick.gate_reason(pool) for tick in ticks]


def _hold(tick: Tick, pool: str) -> tuple[Optional[int], Optional[int]]:
    """The decision that publishes ``pool`` alone at its ready count."""
    prefill, decode = tick.ready
    return (prefill, None) if pool == "prefill" else (None, decode)


@pytest.mark.parametrize(
    ("mode", "prefill", "decode"),
    [("agg", 0, 3), ("disagg", 3, 3), ("prefill", 3, 0), ("decode", 0, 3)],
)
def test_default_config_emits_the_raw_wish_on_every_tick(mode, prefill, decode):
    fleet = StubFleet(mode, prefill, decode)
    fleet.st.observe_request_duration(100.0, 100)

    count = 3
    for wish in (UP, UP, DOWN, None, DOWN, UP, DOWN, DOWN):
        # A flow and a duration that would trip the veto and the spacing.
        tick = fleet.tick(
            p=wish if prefill else None, d=wish if decode else None, flow=RAMP
        )
        count += {UP: 1, DOWN: -1, None: 0}[wish]
        target = (count if prefill else None, count if decode else None)
        assert tick.decision == (None if wish is None else target)
        assert tick.gate == {}

    assert set(fleet.st._load_cooldown_until_s.values()) == {-math.inf}
    assert fleet.st._load_emitted_from is None
    assert fleet.st._load_down_streak == {"prefill": 0, "decode": 0}


@pytest.mark.parametrize(
    ("path", "gate", "idle", "managed"),
    [
        pytest.param(ONLY_DECODE, COOLDOWN, False, False, id="decode_only-cooldown"),
        pytest.param(
            DISAGG_PREFILL, PENDING, False, True, id="disagg_prefill-hold-managed"
        ),
        pytest.param(
            DISAGG_DECODE, SPACING, False, True, id="disagg_decode-spacing-managed"
        ),
        pytest.param(
            ONLY_PREFILL, INFLIGHT, False, True, id="prefill_only-veto-managed"
        ),
        pytest.param(AGG, PENDING, False, True, id="agg-hold-managed"),
        # The cooldown is the one gate that also holds an idle pool.
        pytest.param(AGG, COOLDOWN, True, False, id="agg-cooldown-idle"),
    ],
)
def test_gate_holds_a_scale_down_and_publishes_its_reason(path, gate, idle, managed):
    mode, size, pool = path
    fleet = _armed(gate, mode, size, pool, managed)

    tick = fleet.tick(**{WISH[pool]: DOWN}, idle=[pool] if idle else ())

    index = ALL.index(pool)
    # A hold is no decision. Managed allocation publishes the held pool at
    # its ready count; the other pool, whose stubbed sub-decision measured
    # nothing, is left out.
    assert tick.decision == (_hold(tick, pool) if managed else None)
    assert tick.gate[pool] == (None, gate)
    assert tick.reason == gate
    if mode == "disagg":
        reasons = {"prefill": tick.reason_prefill, "decode": tick.reason_decode}
        assert reasons == {pool: gate, ALL[1 - index]: "no_change"}


@pytest.mark.parametrize(
    ("path", "gate"),
    [
        pytest.param(AGG, PENDING, id="agg-hold"),
        pytest.param(DISAGG_PREFILL, SPACING, id="disagg_prefill-spacing"),
        pytest.param(DISAGG_DECODE, INFLIGHT, id="disagg_decode-veto"),
        pytest.param(ONLY_DECODE, PENDING, id="decode_only-hold"),
    ],
)
def test_idle_pool_is_exempt_from_every_gate_but_the_cooldown(path, gate):
    mode, size, pool = path
    fleet = _armed(gate, mode, size, pool)

    tick = fleet.tick(**{WISH[pool]: DOWN}, idle=[pool])

    assert tick.gate[pool] == (tick.ready[ALL.index(pool)] - 1, None)
    assert tick.changed


def test_gate_reason_is_the_aggregate_when_the_other_pool_has_no_signal():
    fleet = _armed(SPACING, "disagg", (4, 4), "decode")

    def no_metadata(stats, num_workers):
        fleet.st._diag_load_reason = "missing_engine_metadata"

    fleet.st._prefill_load_decision = no_metadata

    tick = fleet.tick(d=DOWN)

    assert (tick.decision, tick.reason) == (None, SPACING)
    assert tick.reason_prefill == "missing_engine_metadata"
    assert tick.reason_decode == SPACING


@pytest.mark.parametrize(
    ("path", "gate", "managed"),
    [
        pytest.param(AGG, COOLDOWN, True, id="agg-cooldown-managed"),
        pytest.param(DISAGG_PREFILL, PENDING, False, id="disagg_prefill-hold"),
        pytest.param(DISAGG_DECODE, SPACING, False, id="disagg_decode-spacing"),
        pytest.param(ONLY_DECODE, INFLIGHT, True, id="decode_only-veto-managed"),
    ],
)
def test_gate_holds_a_wish_that_gives_up_pending_startups(path, gate, managed):
    # A wish for the ready count is a reduction while a replica is starting.
    mode, size, pool = path
    fleet = _armed(gate, mode, size, pool, managed)
    index = ALL.index(pool)
    cooldown_until = dict(fleet.st._load_cooldown_until_s)
    ready = (fleet.prefill, fleet.decode)
    pending = (int(pool == "prefill"), int(pool == "decode"))
    expected = (ready[0] + pending[0], ready[1] + pending[1])

    tick = fleet.tick(**{WISH[pool]: ready[index]}, pending=pending, expected=expected)

    # No decision, with or without managed allocation (a ready-equal target
    # would cancel the startup), the gate's reason also as the aggregate one,
    # no new cooldown.
    assert tick.gate[pool] == (None, gate)
    assert (tick.decision, tick.reason) == (None, gate)
    assert fleet.st._load_cooldown_until_s == cooldown_until


def test_gates_hold_the_single_decision_of_a_throughput_target():
    # optimization_target="throughput": the aggregated pool gets one
    # utilization decision in place of the latency checks.
    config = dict(optimization_target="throughput", **MANAGED)
    fleet = _fleet(COOLDOWN, "agg", (0, 4), **config)
    fleet.st._agg_easy_decision = lambda stats, n: fleet._wish["decode"]
    assert fleet.tick(d=UP).changed  # 5 replicas, cooldown until 35 s

    held = fleet.tick(d=DOWN)
    starting = fleet.tick(d=5, expected=(0, 6), pending=(0, 1))

    # Managed allocation publishes the hold at the ready count; a wish for
    # the ready count that would give up a starting replica is held as well.
    assert (held.decision, held.reason) == ((None, 5), COOLDOWN)
    assert (starting.decision, starting.reason) == (None, COOLDOWN)


@pytest.mark.parametrize("managed", [False, True])
def test_cooldown_of_an_emitted_reduction_of_pending_startups_is_kept(managed):
    fleet = _fleet(COOLDOWN, **(MANAGED if managed else {}))

    cancelled = fleet.tick(p=4, d=4, expected=(5, 5), pending=(1, 1))  # t = 5
    held = fleet.tick(p=UP)

    assert (cancelled.decision, cancelled.reason) == ((4, 4), "scale_down")
    assert cancelled.changed
    # The ready counts are the same afterwards, yet the cooldown stays.
    assert held.reason == COOLDOWN
    assert fleet.st._load_cooldown_until_s == {"prefill": 35.0, "decode": 35.0}


def test_raise_that_is_still_starting_is_no_decision():
    # 3 replicas below min_endpoint 4; the raise to 4 is starting and the
    # tick asks for nothing else.
    fleet = StubFleet("agg", decode=3, min_endpoint=4)

    tick = fleet.tick(d=3, expected=(0, 4), pending=(0, 1))

    assert tick.decision is None


def test_inflight_veto_holds_a_repeated_cancellation_of_pending_startups():
    # 4 decode replicas of 8 GPUs and one starting: hold 2 ticks. The host
    # confirms a cancellation on a later tick, so the passed one is repeated.
    fleet = _fleet(INFLIGHT, "decode", (0, 4), load_scale_down_hold_share_ticks=0.5)
    starting = dict(d=4, expected=(0, 5), pending=(0, 1))

    ticks = fleet.run(10, **starting)
    ticks += [fleet.tick(**starting, flow=(10000, 0))]  # in-flight work grows
    ticks += [fleet.tick(**starting, flow=(0, 20000))]  # completions caught up
    ticks += [fleet.tick(**starting)]

    # The veto ends the repeat: the cancellation waits the full hold again.
    assert _reasons(ticks) == [PENDING, None, INFLIGHT, PENDING, None]
    assert [tick.decision for tick in ticks] == [None, (None, 4), None, None, (None, 4)]


def test_repeated_cancellation_of_pending_startups_does_not_hold_the_other_pool():
    # Hold 4 ticks. The host never applies the decode cancellation (a floor
    # or the GPU budget keeps the starting replica), so it is repeated.
    fleet = _fleet(PENDING)
    starting = dict(d=4, expected=(4, 5), pending=(0, 1))

    first = fleet.run(20, **starting)
    later = fleet.run(20, p=DOWN, **starting)

    # Prefill counts its hold while decode repeats.
    assert [tick.decision for tick in first] == [None] * 3 + [(None, 4)]
    assert [tick.decision for tick in later] == [(None, 4)] * 3 + [(3, 4)]


@pytest.mark.parametrize("managed", [False, True])
def test_cooldown_is_given_back_when_the_host_applied_nothing(managed):
    # Also a change the Global Planner has not granted: the fleet is the same.
    fleet = _fleet(COOLDOWN, "agg", (0, 2), **(MANAGED if managed else {}))

    dropped = [fleet.tick(d=UP, apply=False) for _ in range(3)]
    applied = fleet.tick(d=UP)  # t = 20: cooldown until 50
    held = fleet.run(25, d=UP)
    after = fleet.tick(d=UP)

    # The dropped decision is emitted again on every tick.
    assert [tick.decision for tick in dropped] == [(None, 3)] * 3
    assert applied.decision == (None, 3)
    assert {tick.reason for tick in held} == {COOLDOWN}
    assert after.t == 50.0 and after.decision == (None, 4)


def test_cooldown_give_back_is_judged_on_the_next_load_tick_only():
    fleet = _fleet(COOLDOWN, "agg", (0, 4), load_scale_cooldown_seconds=600.0)
    assert fleet.tick(d=UP).changed  # t = 5: 5 replicas, cooldown until 605 s
    fleet.tick()  # the change was applied: the cooldown stays
    # A replica that goes away later does not undo that.
    fleet.decode = 4
    fleet.tick()

    held = fleet.tick(d=UP)

    assert (held.decision, held.reason) == (None, COOLDOWN)
    assert fleet.st._load_cooldown_until_s["decode"] == 605.0


@pytest.mark.parametrize(
    ("ready", "progress", "reason"),
    [
        pytest.param(3, {}, COOLDOWN, id="partly_applied"),
        # The target is set but no replica is ready or pending yet.
        pytest.param(2, dict(expected=(0, 4)), "scaling_in_progress", id="rolling_out"),
    ],
)
def test_cooldown_is_kept_when_the_host_started_the_change(ready, progress, reason):
    fleet = _fleet(COOLDOWN, "agg", (0, 2))
    emitted = fleet.tick(d=4, apply=False)  # t = 5: cooldown until 35
    fleet.decode = ready

    ticks = fleet.run(25, d=UP, **progress)

    assert emitted.decision == (None, 4)
    assert [(tick.changed, tick.reason) for tick in ticks] == [(False, reason)] * 5
    assert fleet.st._load_cooldown_until_s["decode"] == 35.0


def test_cooldown_of_one_pool_does_not_hold_the_other():
    fleet = _fleet(COOLDOWN)  # 4 + 4 replicas, cooldown 30 s
    assert fleet.tick(p=UP).decision == (5, 4)  # t = 5: prefill until 35

    decode_up = fleet.tick(p=UP, d=UP)  # t = 10: decode until 40
    held = fleet.run(20, p=UP, d=UP)  # 15 .. 30
    prefill_up = fleet.tick(p=UP, d=UP)  # t = 35: prefill until 65
    decode_again = fleet.tick(p=UP, d=UP)  # t = 40: decode until 70

    # Decode scales up inside prefill's cooldown; each pool then waits out
    # its own.
    assert decode_up.decision == (5, 5)
    assert decode_up.gate == {"prefill": (None, COOLDOWN), "decode": (5, None)}
    assert (decode_up.reason_prefill, decode_up.reason_decode) == (COOLDOWN, "scale_up")
    assert [tick.gate for tick in held] == [
        {"prefill": (None, COOLDOWN), "decode": (None, COOLDOWN)}
    ] * 4
    assert prefill_up.decision == (6, 5)
    assert decode_again.decision == (6, 6)
    assert fleet.st._load_cooldown_until_s == {"prefill": 65.0, "decode": 70.0}


def test_reset_of_the_load_gates_ends_the_cooldown():
    fleet = _fleet(COOLDOWN)
    assert fleet.tick(p=UP).decision == (5, 4)  # t = 5: prefill until 35

    fleet.st.reset_load_gates()

    assert fleet.tick(p=UP).decision == (6, 4)


def test_dropped_change_gives_back_the_cooldown_of_its_own_pools_only():
    fleet = _fleet(COOLDOWN)
    assert fleet.tick(d=UP).changed  # t = 5: decode until 35
    dropped = fleet.tick(p=UP, apply=False)  # t = 10: prefill until 40
    assert fleet.st._load_cooldown_until_s == {"prefill": 40.0, "decode": 35.0}

    again = fleet.tick(p=UP, d=UP)  # t = 15

    # The host applied nothing of the prefill change: prefill may change
    # again, decode still waits out the change of t = 5.
    assert dropped.decision == (5, 5)
    assert again.gate == {"prefill": (5, None), "decode": (None, COOLDOWN)}
    assert again.decision == (5, 5)
    assert fleet.st._load_cooldown_until_s == {"prefill": 45.0, "decode": 35.0}


# 64 GPUs in replicas of 8: hold 4 ticks, spacing 20 s. Gate reason of each
# of 8 ticks that want one decode replica fewer while the host applies
# nothing (None = the scale-down is emitted): (unmanaged, managed).
UNGRANTED = {
    PENDING: (
        [PENDING] * 3 + [None] + [PENDING] * 3 + [None],
        [PENDING] * 3 + [None] * 5,
    ),
    SPACING: ([None] + [SPACING] * 3 + [None] + [SPACING] * 3, [None] * 8),
}


@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize("gate", list(UNGRANTED))
@pytest.mark.parametrize(("mode", "size"), [("agg", (0, 8)), ("disagg", (4, 4))])
def test_ungranted_scale_down_stays_published_under_managed_allocation(
    mode, size, gate, managed
):
    fleet = _fleet(gate, mode, size, **(MANAGED if managed else {}))

    ticks = [fleet.tick(d=DOWN, apply=False) for _ in range(8)]

    # A managed hold publishes the ready count: it would replace the
    # scale-down, so the hold and the spacing of before it come back.
    assert _reasons(ticks) == UNGRANTED[gate][managed]
    down = (None, 7) if mode == "agg" else (4, 3)
    hold = _hold(ticks[0], "decode") if managed else None
    assert [tick.decision for tick in ticks] == [
        down if reason is None else hold for reason in _reasons(ticks)
    ]


# (mode, k, (prefill, decode) replicas, (prefill, decode) GPUs per replica,
# pool, required ticks): floor(k x G / g) with G the GPUs of the ready fleet
# and g the GPUs of one replica of the pool.
SHAPES = [
    # A fleet of two has no hold: 0.5 x 16 / 8 = 1.
    ("disagg", 0.5, (1, 1), (8, 8), "decode", 1),
    # 112 GPUs: the cheaper replica waits longer (decode: 7 ticks).
    ("disagg", 0.5, (4, 12), (4, 8), "prefill", 14),
    ("disagg", 0.35, (12, 4), (4, 8), "decode", 3),  # 0.35 x 80 / 8 = 3.5
    # One pool: G / g is its replica count.
    ("agg", 0.5, (0, 8), (8, 8), "decode", 4),
]


@pytest.mark.parametrize(("mode", "k", "size", "gpu", "pool", "required"), SHAPES)
def test_scale_down_needs_the_fleet_share_hold(mode, k, size, gpu, pool, required):
    fleet = StubFleet(mode, *size, load_scale_down_hold_share_ticks=k, gpu=gpu)

    ticks = fleet.run(5 * required, **{WISH[pool]: DOWN})

    assert _reasons(ticks, pool) == [PENDING] * (required - 1) + [None]
    assert [tick.decision for tick in ticks[:-1]] == [None] * (required - 1)
    assert ticks[-1].gate[pool][0] == size[ALL.index(pool)] - 1


def test_hold_counts_consecutive_ticks_with_the_wish():
    fleet = _fleet(PENDING)  # 4 + 4 replicas of 8 GPUs with k = 0.5: 4 ticks

    before = fleet.run(10, d=DOWN)
    fleet.tick()  # no wish: the streak starts over
    ticks = fleet.run(20, d=DOWN)

    assert _reasons(before) == [PENDING] * 2
    assert _reasons(ticks) == [PENDING] * 3 + [None]
    assert ticks[-1].decision == (4, 3)


@pytest.mark.parametrize(
    ("factor", "duration_s", "run_s", "times"),
    [
        (1.0, 20.0, 65, [10.0, 30.0, 50.0, 70.0]),
        # An unknown request duration never delays anything.
        (1.0, None, 20, [10.0, 15.0, 20.0, 25.0]),
        # The spacing never exceeds ten minutes.
        (3.0, 400.0, 1300, [10.0, 610.0, 1210.0]),
    ],
)
def test_spacing_between_scale_downs_of_a_pool(factor, duration_s, run_s, times):
    fleet = StubFleet("disagg", 8, 20, load_scale_down_spacing_request_factor=factor)
    if duration_s is not None:
        fleet.st.observe_request_duration(duration_s, 100)
    assert fleet.tick(d=UP).changed  # t = 5

    ticks = fleet.run(run_s, d=DOWN)

    # Neither a scale-up nor the first scale-down is spaced.
    assert [tick.t for tick in ticks if tick.changed] == times
    held = [tick for tick in ticks if not tick.changed]
    assert all(tick.gate["decode"] == (None, SPACING) for tick in held)


# The 60 s window holds the flow of 11 earlier ticks and of the tick itself.
@pytest.mark.parametrize(
    ("earlier", "last", "window", "refused"),
    [
        # Strict at the ratio: refused below 0.7 x 1200 completions.
        ((100, 69), (100, 69), (1200.0, 828.0), True),
        ((100, 70), (100, 70), (1200.0, 840.0), False),
        # A ratio over fewer than 20 arrivals is noise.
        ((1, 0), (8, 0), (19.0, 0.0), False),
        ((1, 0), (9, 0), (20.0, 0.0), True),
    ],
)
def test_inflight_veto_thresholds(earlier, last, window, refused):
    fleet = _fleet(INFLIGHT)
    fleet.warm_up(55, earlier)

    tick = fleet.tick(p=DOWN, d=DOWN, flow=last)

    # Both pools are held or released together.
    gated = (None, INFLIGHT) if refused else (3, None)
    assert fleet.st.recent_request_flow() == window
    assert tick.gate == {"prefill": gated, "decode": gated}
    assert tick.decision == (None if refused else (3, 3))


def test_gates_apply_in_order_and_the_first_names_the_reason():
    # 8 decode replicas of 8 GPUs: hold floor(0.3 x 8) = 2 ticks (also at 7
    # replicas), spacing 20 s, cooldown 40 s.
    fleet = _fleet(
        INFLIGHT,
        "decode",
        (0, 8),
        load_scale_down_spacing_request_factor=1.0,
        load_scale_down_hold_share_ticks=0.3,
        load_scale_cooldown_seconds=40.0,
    )
    first = fleet.run(10, d=DOWN)  # t = 10: emitted, cooldown until 50

    # From 15 s every gate would hold; they release one after the other.
    ticks = [fleet.tick(d=DOWN, flow=(10000, 0))]  # 15: in-flight work grows
    ticks += [fleet.tick(d=DOWN, flow=(0, 20000))]  # 20: completions caught up
    ticks += fleet.run(30, d=DOWN)  # 25 .. 50

    assert _reasons(first) == [PENDING, None]
    assert _reasons(ticks) == (
        [INFLIGHT]  # 15
        + [SPACING] * 2  # 20, 25: spaced until 30; these ticks start no streak
        + [PENDING]  # 30: first tick of the streak
        + [COOLDOWN] * 3  # 35 .. 45: the streak kept counting, the hold is met
        + [None]  # 50
    )
    assert [tick.reason for tick in ticks] == _reasons(ticks)[:-1] + ["scale_down"]
    emitted = [(tick.t, tick.decision) for tick in first + ticks if tick.changed]
    assert emitted == [(10.0, (None, 7)), (50.0, (None, 6))]
