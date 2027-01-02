# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the load gates of load scaling.

The gates are the cooldown, the reversal hysteresis cooldown, the fleet-share
hold, the scale-down spacing, the in-flight veto, and the prefill cold-wave
KV hit-rate veto. The tests cover their order and the reasons they publish,
with and without Global Planner managed allocation.

Only the per-pool latency sub-decisions are stubbed (``scaling_stubs``). The
request-flow tracker and its feed: ``test_request_flow.py``.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import pytest

from dynamo.common.forward_pass_metrics import (
    ForwardPassMetrics,
    ScheduledRequestMetrics,
)
from dynamo.common.forward_pass_metrics import encode as encode_fpm
from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.types import WorkerCapabilities, WorkerCounts
from dynamo.planner.plugins.builtins.local_planner import BuiltinLoadPropose
from dynamo.planner.plugins.orchestrator.engine_adapter import OrchestratorEngineAdapter
from dynamo.planner.plugins.types import (
    FpmData,
    ObservationData,
    PipelineContext,
    PredictionData,
    ProposeStageRequest,
    TrafficMetrics,
)
from dynamo.planner.tests.scaling_stubs import ALL, DOWN, MANAGED, UP, StubFleet, Tick

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

COOLDOWN = "scale_cooldown"
REVERSAL = "scale_reversal_cooldown"
PENDING = "scale_down_pending_consecutive"
INFLIGHT = "scale_down_refused_inflight_growing"
LOW_KV_HIT = "scale_down_refused_low_kv_hit_rate"
SPACING = "scale_down_spacing"

# The field that switches each gate on, by the reason the gate publishes.
GATES: dict[str, dict[str, Any]] = {
    COOLDOWN: dict(load_scale_cooldown_seconds=30.0),
    REVERSAL: dict(load_scale_reversal_cooldown_seconds=30.0),
    PENDING: dict(load_scale_down_hold_share_ticks=0.5),
    SPACING: dict(load_scale_down_spacing_request_factor=1.0),
    INFLIGHT: dict(load_scale_down_min_completion_ratio=0.7),
    LOW_KV_HIT: dict(prefill_scale_down_min_kv_hit_rate=0.4),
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
    if gate in (COOLDOWN, REVERSAL):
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
        # A flow, duration, and cold KV hit rate that would trip every gate.
        tick = fleet.tick(
            p=wish if prefill else None,
            d=wish if decode else None,
            flow=RAMP,
            kv_hit_rate=0.05,
        )
        count += {UP: 1, DOWN: -1, None: 0}[wish]
        target = (count if prefill else None, count if decode else None)
        assert tick.decision == (None if wish is None else target)
        assert tick.gate == {}

    assert set(fleet.st._load_cooldown_until_s.values()) == {-math.inf}
    assert fleet.st._load_last_direction == {"prefill": 0, "decode": 0}
    assert set(fleet.st._load_last_direction_s.values()) == {-math.inf}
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


# ---------------------------------------------------------------------------
# Prefill cold-wave KV hit-rate scale-down veto
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kv_hit_rate", "vetoed"),
    [
        (None, False),  # Unknown KV hit rate fails open.
        (0.0, True),
        (0.399, True),
        (0.4, False),  # Strict `<`: equal to threshold is allowed.
        (0.75, False),
    ],
)
@pytest.mark.parametrize("path", [DISAGG_PREFILL, ONLY_PREFILL])
def test_prefill_cold_wave_veto_thresholds(path, kv_hit_rate, vetoed):
    mode, size, _pool = path
    fleet = StubFleet(mode, *size, prefill_scale_down_min_kv_hit_rate=0.4)

    tick = fleet.tick(p=DOWN, kv_hit_rate=kv_hit_rate)

    if vetoed:
        assert tick.decision is None
        assert tick.gate["prefill"] == (None, LOW_KV_HIT)
        assert tick.reason == LOW_KV_HIT
        if mode == "disagg":
            assert tick.reason_prefill == LOW_KV_HIT
            assert tick.reason_decode == "no_change"
    else:
        assert tick.changed
        assert tick.gate["prefill"] == (size[0] - 1, None)
        assert tick.reason == "scale_down"


def test_prefill_cold_wave_veto_never_blocks_prefill_scale_up_or_decode_scaling():
    fleet = StubFleet("disagg", 4, 4, prefill_scale_down_min_kv_hit_rate=0.5)

    # Low KV hit rate allows prefill scale-up and decode scale-down/scale-up.
    p_up = fleet.tick(p=UP, kv_hit_rate=0.05)
    d_down = fleet.tick(d=DOWN, kv_hit_rate=0.05)
    d_up = fleet.tick(d=UP, kv_hit_rate=0.05)

    assert p_up.decision == (5, 4) and p_up.reason_prefill == "scale_up"
    assert d_down.decision == (5, 3) and d_down.reason_decode == "scale_down"
    assert d_up.decision == (5, 4) and d_up.reason_decode == "scale_up"

    # Decode-only and aggregated pools are never blocked by prefill cold-wave veto.
    for mode in ("decode", "agg"):
        other = StubFleet(mode, 0, 4, prefill_scale_down_min_kv_hit_rate=0.5)
        tick = other.tick(d=DOWN, kv_hit_rate=0.05)
        assert tick.decision == (None, 3)
        assert tick.gate["decode"] == (3, None)


def test_prefill_cold_wave_veto_resets_down_streak_and_exempts_idle_pool():
    # 4 + 4 replicas of 8 GPUs with k = 0.5 -> 4 consecutive ticks required.
    fleet = StubFleet(
        "disagg",
        4,
        4,
        prefill_scale_down_min_kv_hit_rate=0.4,
        load_scale_down_hold_share_ticks=0.5,
    )

    warm = fleet.run(10, p=DOWN, kv_hit_rate=0.8)  # streak = 1, 2
    assert _reasons(warm, "prefill") == [PENDING, PENDING]
    assert fleet.st._load_down_streak["prefill"] == 2

    cold = fleet.tick(p=DOWN, kv_hit_rate=0.15)  # cold wave vetoes & resets streak
    assert cold.decision is None
    assert cold.gate["prefill"] == (None, LOW_KV_HIT)
    assert fleet.st._load_down_streak["prefill"] == 0

    # After KV hit rate recovers, the full 4-tick streak must be rebuilt.
    recovered = fleet.run(20, p=DOWN, kv_hit_rate=0.8)
    assert _reasons(recovered, "prefill") == [PENDING, PENDING, PENDING, None]
    assert recovered[-1].decision == (3, 4)

    # An idle prefill pool is exempt so a stale low KV hit rate cannot wedge scale-down.
    idle_down = fleet.tick(p=DOWN, idle=["prefill"], kv_hit_rate=0.05)
    assert idle_down.decision == (2, 4)
    assert idle_down.gate["prefill"] == (2, None)


def test_prefill_cold_wave_veto_respects_gpu_budget_and_decode_pairing():
    # Fixed GPU budget (8 GPUs = 4P + 4D, 1 GPU/replica): cold-wave veto blocks
    # prefill donation, so decode scale-up must hold rather than stealing a prefill GPU.
    fixed = StubFleet(
        "disagg",
        4,
        4,
        gpu=(1, 1),
        min_gpu_budget=8,
        max_gpu_budget=8,
        prefill_scale_down_min_kv_hit_rate=0.4,
    )
    held = fixed.tick(p=DOWN, d=UP, kv_hit_rate=0.1)
    assert held.decision is None
    assert held.reason == "gpu_budget_guard_hold"
    assert held.reason_prefill == LOW_KV_HIT
    assert (fixed.prefill, fixed.decode) == (4, 4)

    # Once KV hit rate recovers, the opposing rebalance (3P, 5D) commits cleanly.
    rebalanced = fixed.tick(p=DOWN, d=UP, kv_hit_rate=0.6)
    assert rebalanced.decision == (3, 5)
    assert (fixed.prefill, fixed.decode) == (3, 5)

    # With budget headroom, decode scales up while prefill stays protected.
    elastic = StubFleet(
        "disagg",
        4,
        4,
        gpu=(1, 1),
        max_gpu_budget=10,
        prefill_scale_down_min_kv_hit_rate=0.4,
    )
    paired = elastic.tick(p=DOWN, d=UP, kv_hit_rate=0.1)
    assert paired.decision == (4, 5)
    assert paired.reason_prefill == LOW_KV_HIT
    assert paired.reason_decode == "scale_up"


def test_prefill_cold_wave_veto_holds_managed_allocation_and_pending_startup():
    fleet = _fleet(LOW_KV_HIT, "disagg", (4, 4), **MANAGED)

    held = fleet.tick(p=DOWN, kv_hit_rate=0.1)
    assert held.decision == (4, None)
    assert held.reason == LOW_KV_HIT
    assert held.reason_prefill == LOW_KV_HIT

    # Pending prefill startup is also protected from cancellation during a cold wave.
    startup = fleet.tick(p=4, expected=(5, 4), pending=(1, 0), kv_hit_rate=0.1)
    assert startup.decision is None
    assert startup.reason == LOW_KV_HIT


def test_prefill_cold_wave_veto_fails_open_after_scrape_gap_without_clearing_sla_state():
    fleet = StubFleet("disagg", 6, 4, prefill_scale_down_min_kv_hit_rate=0.4)

    # Tick 1 observes a cold wave and vetoes prefill scale-down.
    cold = fleet.tick(p=DOWN, kv_hit_rate=0.1)
    assert cold.decision is None
    assert cold.gate["prefill"] == (None, LOW_KV_HIT)
    assert fleet.st._last_kv_hit_rate == 0.1

    # Tick 2 has a scrape gap (kv_hit_rate=None): veto must fail open instead
    # of reusing the stale 0.1, while _last_kv_hit_rate stays 0.1 for SLA prediction.
    gap = fleet.tick(p=DOWN, kv_hit_rate=None)
    assert gap.decision == (5, 4)
    assert gap.gate["prefill"] == (5, None)
    assert fleet.st._last_kv_hit_rate == 0.1

    # Non-finite readings must also fail open.
    for bad in (float("nan"), float("inf")):
        assert fleet.tick(p=DOWN, kv_hit_rate=0.1).gate["prefill"] == (None, LOW_KV_HIT)
        released = fleet.tick(p=DOWN, kv_hit_rate=bad)
        assert released.changed
        assert released.gate["prefill"][1] is None
        if math.isnan(bad):
            assert fleet.st._last_kv_hit_rate == 0.1


@pytest.mark.asyncio
async def test_builtin_load_propose_cold_wave_veto_fails_open_on_traffic_scrape_gap():
    def _encoded_fpm(pool: str, count: int) -> dict[str, bytes]:
        return {
            f"{pool}-{idx}/0": encode_fpm(
                ForwardPassMetrics(
                    worker_id=f"{pool}-{idx}",
                    wall_time=0.02,
                    scheduled_requests=ScheduledRequestMetrics(
                        num_decode_requests=4, sum_decode_kv_tokens=4096
                    ),
                )
            )
            for idx in range(count)
        }

    # Load-only mode: each load tick scrapes fresh traffic metadata.
    load_only = StubFleet(
        "disagg",
        4,
        4,
        enable_throughput_scaling=False,
        prefill_scale_down_min_kv_hit_rate=0.4,
    )
    load_only._wish = {"prefill": 3, "decode": None}
    plugin = BuiltinLoadPropose(load_only.st._config, load_only.st)

    async def _step(
        fleet: StubFleet,
        propose: BuiltinLoadPropose,
        t: float,
        traffic: Optional[TrafficMetrics],
        predictions: Optional[PredictionData] = None,
    ):
        fleet.st.begin_tick()
        fleet.st.observe_clock(t)
        fleet.st.observe_worker_counts(
            WorkerCounts(
                ready_num_prefill=fleet.prefill,
                ready_num_decode=fleet.decode,
                expected_num_prefill=fleet.prefill,
                expected_num_decode=fleet.decode,
            )
        )
        req = ProposeStageRequest(
            context=PipelineContext(
                observations=ObservationData(
                    traffic=traffic,
                    fpm=FpmData(
                        prefill_engines=_encoded_fpm("prefill", fleet.prefill),
                        decode_engines=_encoded_fpm("decode", fleet.decode),
                    ),
                ),
                predictions=predictions,
            )
        )
        return await propose.Propose(req)

    # Tick 1: low KV hit rate vetoes prefill scale-down.
    resp1 = await _step(
        load_only,
        plugin,
        5.0,
        TrafficMetrics(duration_s=5.0, num_req=0.0, isl=0.0, osl=0.0, kv_hit_rate=0.1),
    )
    assert resp1.accept is not None
    assert load_only.st.diagnostics().load_decision_reason_prefill == LOW_KV_HIT
    assert load_only.st._last_kv_hit_rate == 0.1

    # Tick 2: scrape gap returns kv_hit_rate=None -> veto fails open while
    # _last_kv_hit_rate stays 0.1 for SLA prediction.
    resp2 = await _step(
        load_only,
        plugin,
        10.0,
        TrafficMetrics(duration_s=5.0, num_req=0.0, isl=0.0, osl=0.0, kv_hit_rate=None),
    )
    assert resp2.override is not None
    assert {t.sub_component_type: t.replicas for t in resp2.override.targets} == {
        "prefill": 3,
        "decode": 4,
    }
    assert load_only.st._last_kv_hit_rate == 0.1

    # Mixed mode: traffic arrives on throughput ticks; stale predictions must
    # not keep the veto active when the next throughput scrape returns None.
    mixed = StubFleet(
        "disagg",
        4,
        4,
        enable_throughput_scaling=True,
        throughput_adjustment_interval_seconds=60.0,
        prefill_scale_down_min_kv_hit_rate=0.4,
    )
    mixed._wish = {"prefill": 3, "decode": None}
    mixed.st._compute_prefill_replicas = lambda *args, **kwargs: 1
    mixed.st._compute_decode_replicas = lambda *args, **kwargs: 1
    mixed_plugin = BuiltinLoadPropose(mixed.st._config, mixed.st)

    # t=60: throughput tick sees kv_hit_rate=0.1 -> vetoes.
    m1 = await _step(
        mixed,
        mixed_plugin,
        60.0,
        TrafficMetrics(
            duration_s=60.0, num_req=10.0, isl=512.0, osl=128.0, kv_hit_rate=0.1
        ),
        PredictionData(
            predicted_num_req=10.0,
            predicted_isl=512.0,
            predicted_osl=128.0,
            predicted_kv_hit_rate=0.1,
            source="builtin_load_predict",
        ),
    )
    assert m1.accept is not None
    assert mixed.st.diagnostics().load_decision_reason_prefill == LOW_KV_HIT

    # t=65: intermediate load tick (no traffic pull) retains the 60s window reading.
    m2 = await _step(mixed, mixed_plugin, 65.0, traffic=None)
    assert m2.accept is not None
    assert mixed.st.diagnostics().load_decision_reason_prefill == LOW_KV_HIT

    # t=120: next throughput tick hits a scrape gap (traffic.kv_hit_rate=None)
    # while BuiltinLoadPredict still forwards stale predicted_kv_hit_rate=0.1 ->
    # veto fails open and scale-down proceeds while _last_kv_hit_rate stays 0.1.
    m3 = await _step(
        mixed,
        mixed_plugin,
        120.0,
        TrafficMetrics(
            duration_s=60.0, num_req=10.0, isl=512.0, osl=128.0, kv_hit_rate=None
        ),
        PredictionData(
            predicted_num_req=10.0,
            predicted_isl=512.0,
            predicted_osl=128.0,
            predicted_kv_hit_rate=0.1,
            source="builtin_load_predict",
        ),
    )
    assert m3.override is not None
    assert {t.sub_component_type: t.replicas for t in m3.override.targets} == {
        "prefill": 3,
        "decode": 4,
    }
    assert mixed.st._last_kv_hit_rate == 0.1


# ---------------------------------------------------------------------------
# Bidirectional reversal hysteresis cooldown
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("first_wish", "second_wish", "mode", "size", "pool"),
    [
        pytest.param(UP, DOWN, "disagg", (4, 4), "prefill", id="disagg-p-up-then-down"),
        pytest.param(DOWN, UP, "disagg", (4, 4), "prefill", id="disagg-p-down-then-up"),
        pytest.param(UP, DOWN, "disagg", (4, 4), "decode", id="disagg-d-up-then-down"),
        pytest.param(DOWN, UP, "disagg", (4, 4), "decode", id="disagg-d-down-then-up"),
        pytest.param(UP, DOWN, "agg", (0, 4), "decode", id="agg-up-then-down"),
    ],
)
def test_reversal_cooldown_holds_opposite_direction_until_window_expires(
    first_wish, second_wish, mode, size, pool
):
    fleet = StubFleet(mode, *size, load_scale_reversal_cooldown_seconds=30.0)
    key = WISH[pool]

    first = fleet.tick(**{key: first_wish})  # t = 5: reversal held until 35
    assert first.changed

    held = fleet.run(25, **{key: second_wish})  # t = 10 .. 30
    released = fleet.tick(**{key: second_wish})  # t = 35

    assert [t.decision for t in held] == [None] * 5
    assert _reasons(held, pool) == [REVERSAL] * 5
    assert released.t == 35.0 and released.changed
    assert released.gate_reason(pool) is None


def test_reversal_cooldown_allows_same_direction_ramp_immediately():
    fleet = StubFleet("disagg", 4, 4, load_scale_reversal_cooldown_seconds=60.0)

    # Emergency same-direction ramp-up proceeds every tick without delay.
    ups = [fleet.tick(p=UP) for _ in range(3)]  # t = 5, 10, 15 -> 5, 6, 7
    assert [t.decision for t in ups] == [(5, 4), (6, 4), (7, 4)]
    assert fleet.st._load_last_direction["prefill"] == 1
    assert fleet.st._load_last_direction_s["prefill"] == 15.0

    # Immediate reversal to scale-down is held until t = 15 + 60 = 75.
    held = fleet.run(55, p=DOWN)  # t = 20 .. 70
    assert all(
        t.decision is None and t.gate_reason("prefill") == REVERSAL for t in held
    )

    # Once released at t = 75, consecutive same-direction scale-downs run immediately.
    downs = [fleet.tick(p=DOWN) for _ in range(2)]  # t = 75, 80 -> 6, 5
    assert [t.t for t in downs] == [75.0, 80.0]
    assert [t.decision for t in downs] == [(6, 4), (5, 4)]
    assert fleet.st._load_last_direction["prefill"] == -1
    assert fleet.st._load_last_direction_s["prefill"] == 80.0


def test_reversal_cooldown_prevents_fixed_budget_pd_ping_pong():
    fleet = StubFleet(
        "disagg",
        4,
        4,
        gpu=(1, 1),
        min_gpu_budget=8,
        max_gpu_budget=8,
        load_scale_reversal_cooldown_seconds=30.0,
    )

    # First rebalance: (4P, 4D) -> (5P, 3D) at t = 5.
    shift = fleet.tick(p=UP, d=DOWN)
    assert shift.decision == (5, 3)

    # Alternating opposite-direction noise at t = 10..20 is held on both pools.
    ping_pong = fleet.run(15, p=DOWN, d=UP)
    assert [t.decision for t in ping_pong] == [None] * 3
    assert all(
        t.gate == {"prefill": (None, REVERSAL), "decode": (None, REVERSAL)}
        for t in ping_pong
    )

    # Sustained same-direction shift (5P, 3D) -> (6P, 2D) at t = 25 proceeds immediately.
    continue_shift = fleet.tick(p=UP, d=DOWN)
    assert continue_shift.decision == (6, 2)


def test_reversal_cooldown_is_independent_per_pool_and_resets_cleanly():
    fleet = StubFleet("disagg", 4, 4, load_scale_reversal_cooldown_seconds=30.0)

    assert fleet.tick(p=UP).decision == (5, 4)  # t = 5: prefill = +1
    # Decode has no committed direction yet; it can move either way immediately.
    d_down = fleet.tick(p=DOWN, d=DOWN)  # t = 10: prefill held, decode -> 3
    assert d_down.decision == (5, 3)
    assert d_down.gate == {"prefill": (None, REVERSAL), "decode": (3, None)}
    assert (d_down.reason_prefill, d_down.reason_decode) == (REVERSAL, "scale_down")

    fleet.st.reset_load_gates()
    assert fleet.st._load_last_direction == {"prefill": 0, "decode": 0}
    assert set(fleet.st._load_last_direction_s.values()) == {-math.inf}
    assert fleet.tick(p=DOWN, d=UP).decision == (4, 4)


@pytest.mark.parametrize("managed", [False, True])
def test_reversal_cooldown_restores_state_on_dropped_load_change(managed):
    fleet = StubFleet(
        "disagg",
        4,
        4,
        load_scale_reversal_cooldown_seconds=30.0,
        **(MANAGED if managed else {}),
    )
    # Decode commits UP at t = 5.
    assert fleet.tick(d=UP).decision == (4, 5)
    # Prefill emits UP at t = 10, but the host drops it (apply=False).
    dropped = fleet.tick(p=UP, apply=False)
    assert dropped.decision == (5, 5)
    assert fleet.st._load_last_direction == {"prefill": 1, "decode": 1}

    # On the next tick (t = 15), prefill's dropped change rolls back so prefill
    # can scale DOWN immediately while decode still holds its t = 5 UP direction.
    next_tick = fleet.tick(p=DOWN, d=DOWN)
    assert next_tick.gate == {"prefill": (3, None), "decode": (None, REVERSAL)}
    assert next_tick.decision == (3, 5)
    assert fleet.st._load_last_direction == {"prefill": -1, "decode": 1}
    assert fleet.st._load_last_direction_s == {"prefill": 15.0, "decode": 5.0}


def test_reversal_cooldown_exempts_throughput_floor_and_composes_with_cooldown():
    # Throughput floor raise is never blocked by reversal cooldown.
    fleet = StubFleet(
        "disagg",
        4,
        4,
        enable_throughput_scaling=True,
        load_scale_reversal_cooldown_seconds=60.0,
    )
    assert fleet.tick(p=DOWN).decision == (3, 4)  # t = 5: prefill = -1

    # Ordinary load scale-up is held by reversal cooldown.
    held = fleet.tick(p=UP)
    assert held.decision is None and held.gate_reason("prefill") == REVERSAL

    # Raising the throughput lower bound lifts prefill immediately despite reversal window.
    fleet.st._throughput_lower_bound_p = 5
    lifted = fleet.tick(p=UP)
    assert lifted.decision == (5, 4)
    assert lifted.reason_prefill == "scale_up"

    # Composition: shorter general cooldown (15s) holds all directions first;
    # longer reversal cooldown (40s) holds only opposite direction afterwards.
    combo = StubFleet(
        "disagg",
        4,
        4,
        load_scale_cooldown_seconds=15.0,
        load_scale_reversal_cooldown_seconds=40.0,
    )
    assert combo.tick(p=UP).decision == (5, 4)  # t = 5
    t10 = combo.tick(p=DOWN)  # t = 10: inside both -> general cooldown wins
    assert t10.decision is None and t10.gate_reason("prefill") == COOLDOWN
    t15 = combo.tick(p=UP)  # t = 15: inside general cooldown -> held
    assert t15.decision is None and t15.gate_reason("prefill") == COOLDOWN
    t20 = combo.tick(p=DOWN)  # t = 20: past general cooldown, inside reversal -> held
    assert t20.decision is None and t20.gate_reason("prefill") == REVERSAL
    t25 = combo.tick(p=UP)  # t = 25: same direction past general cooldown -> allowed
    assert t25.decision == (6, 4)


def test_reversal_cooldown_holds_pending_startup_cancellation():
    fleet = _armed(REVERSAL, "disagg", (4, 4), "prefill", managed=True)
    # Pool just scaled up to 5 at t = 5; cancelling a 6th pending startup at
    # t = 10 is an opposite-direction reversal and must be held.
    held = fleet.tick(p=5, expected=(6, 4), pending=(1, 0))
    assert held.decision is None
    assert held.gate["prefill"] == (None, REVERSAL)
    assert held.reason == REVERSAL


def test_dropped_startup_reduction_restores_reversal_direction_and_allows_scale_up():
    # Scenario 1: startup reduction is deferred by the adapter and dropped when
    # the pending replica becomes ready first; a subsequent scale-up must not
    # be held by a false -1 reversal direction.
    fleet = StubFleet("disagg", 4, 4, load_scale_reversal_cooldown_seconds=30.0)
    assert fleet.tick(p=UP).decision == (5, 4)  # t = 5: prefill = +1
    fleet.run(35)  # t = 10..40: reversal window expires cleanly

    # At t = 45, 6th prefill replica is starting and load recommends 5 (cancel
    # startup), but the host defers/drops it (apply=False).
    dropped = fleet.tick(p=5, expected=(6, 4), pending=(1, 0), apply=False)
    assert dropped.decision == (5, None)
    assert fleet.st._load_last_direction["prefill"] == -1

    # Before the next tick (t = 50), the 6th replica becomes ready so total
    # allocation stays 6 (reduction was never applied). Scale-up must proceed.
    fleet.prefill = 6
    scale_up = fleet.tick(p=UP)
    assert scale_up.decision == (7, 4)
    assert scale_up.gate["prefill"] == (7, None)
    assert fleet.st._load_last_direction["prefill"] == 1
    assert fleet.st._load_last_direction_s["prefill"] == 50.0

    # Scenario 2: adapter defers a startup reduction for one tick, then
    # confirms and applies it on the second tick; afterwards, reversal holds.
    confirmed = StubFleet("disagg", 5, 4, load_scale_reversal_cooldown_seconds=30.0)
    deferred = confirmed.tick(p=5, expected=(6, 4), pending=(1, 0), apply=False)  # t=5
    assert deferred.decision == (5, None)
    applied = confirmed.tick(p=5, expected=(6, 4), pending=(1, 0), apply=True)  # t=10
    assert applied.decision == (5, None)
    # Next tick (t=15): pending startup is gone (5 ready, 0 pending < 6 before),
    # so direction -1 from t=10 is kept and an immediate scale-up is held.
    held = confirmed.tick(p=UP)
    assert held.decision is None
    assert held.gate["prefill"] == (None, REVERSAL)
    assert confirmed.st._load_last_direction["prefill"] == -1
    assert confirmed.st._load_last_direction_s["prefill"] == 10.0

    # Scenario 3: adapter defers a startup reduction on tick 1, load stops
    # asking for a reduction on tick 2, and the pending replica becomes ready
    # on tick 3 -> no false reversal cooldown delays a later scale-up.
    aborted = StubFleet("disagg", 5, 4, load_scale_reversal_cooldown_seconds=30.0)
    assert aborted.tick(p=5, expected=(6, 4), pending=(1, 0), apply=False).decision == (
        5,
        None,
    )
    assert aborted.tick(p=None, expected=(6, 4), pending=(1, 0)).decision is None
    aborted.prefill = 6
    assert aborted.tick(p=UP).decision == (7, 4)


def test_non_sla_load_only_registers_kv_hit_rate_traffic_when_cold_wave_veto_enabled():
    base_cfg = PlannerConfig(
        mode="disagg",
        optimization_target="throughput",
        enable_load_scaling=True,
        enable_throughput_scaling=False,
    )
    veto_cfg = PlannerConfig(
        mode="disagg",
        optimization_target="throughput",
        enable_load_scaling=True,
        enable_throughput_scaling=False,
        prefill_scale_down_min_kv_hit_rate=0.4,
    )
    base_regs = OrchestratorEngineAdapter(
        base_cfg, WorkerCapabilities()
    )._builtin_registrations()
    veto_regs = OrchestratorEngineAdapter(
        veto_cfg, WorkerCapabilities()
    )._builtin_registrations()

    assert "observations.traffic" not in base_regs["load_propose"]["needs"]
    assert "observations.traffic" in veto_regs["load_propose"]["needs"]
    assert veto_regs["load_propose"]["observation_window_seconds"] == float(
        veto_cfg.load_adjustment_interval_seconds
    )


def test_disagg_pd_simulation_eliminates_ping_pong_and_cold_wave_prefill_drops():
    """End-to-end multi-tick simulation comparing baseline, symmetric cooldown,
    and bidirectional reversal hysteresis + cold-wave prefill veto."""

    def run_scenario(**config: Any) -> dict[str, int]:
        fleet = StubFleet(
            "disagg",
            8,
            8,
            gpu=(1, 1),
            min_gpu_budget=16,
            max_gpu_budget=16,
            **config,
        )
        prev_p = fleet.prefill
        last_dir = 0
        noise_oscillations = 0
        surge_steps = 0
        cold_wave_prefill_drops = 0
        recovery_steps = 0

        # Phase 1 (10 ticks, t=5..50s): closed-loop alternating P<->D noise
        # around equilibrium (8P <-> 9P) under warm cache (kv_hit_rate=0.75).
        # Phase 2 (2 ticks, t=55..60s): genuine sustained prefill demand surge
        # (same direction as the initial +1P shift) while the 60s window from
        # t=5 is still active.
        # Phase 3 (12 ticks, t=65..120s): quiet hold until the 60s window from
        # t=60 expires cleanly at t=120s.
        # Phase 4 (6 ticks, t=125..150s): cold-prompt wave (kv_hit_rate=0.15)
        # where prefill intermittently looks lightly queued while decode asks
        # for GPUs.
        # Phase 5 (2 ticks, t=155..160s): cache warms back to 0.75 and normal
        # P->D rebalancing resumes.
        for idx in range(10):
            if idx % 2 == 0:
                p_wish, d_wish = (UP, DOWN) if fleet.prefill <= 8 else (None, None)
            else:
                p_wish, d_wish = (DOWN, UP) if fleet.prefill >= 9 else (None, None)
            fleet.tick(p=p_wish, d=d_wish, kv_hit_rate=0.75)
            delta_p = fleet.prefill - prev_p
            if delta_p != 0:
                direction = 1 if delta_p > 0 else -1
                if last_dir != 0 and direction == -last_dir:
                    noise_oscillations += 1
                last_dir = direction
            prev_p = fleet.prefill

        for _ in range(2):
            fleet.tick(p=UP, d=DOWN, kv_hit_rate=0.75)
            delta_p = fleet.prefill - prev_p
            if delta_p > 0:
                surge_steps += 1
                last_dir = 1
            prev_p = fleet.prefill

        for _ in range(12):
            fleet.tick(kv_hit_rate=0.75)
            prev_p = fleet.prefill

        for _ in range(6):
            fleet.tick(p=DOWN, d=UP, kv_hit_rate=0.15)
            delta_p = fleet.prefill - prev_p
            if delta_p < 0:
                cold_wave_prefill_drops += 1
            prev_p = fleet.prefill

        for _ in range(2):
            fleet.tick(p=DOWN, d=UP, kv_hit_rate=0.75)
            delta_p = fleet.prefill - prev_p
            if delta_p < 0:
                recovery_steps += 1
            prev_p = fleet.prefill

        return {
            "noise_oscillations": noise_oscillations,
            "surge_steps": surge_steps,
            "cold_wave_prefill_drops": cold_wave_prefill_drops,
            "recovery_steps": recovery_steps,
        }

    baseline = run_scenario()
    symmetric = run_scenario(load_scale_cooldown_seconds=60.0)
    guarded = run_scenario(
        load_scale_reversal_cooldown_seconds=60.0,
        prefill_scale_down_min_kv_hit_rate=0.4,
    )

    # Baseline suffers ping-pong oscillation and strips prefill during cold wave.
    assert baseline["noise_oscillations"] == 9
    assert baseline["surge_steps"] == 2
    assert baseline["cold_wave_prefill_drops"] == 6

    # Symmetric cooldown stops noise but stalls the same-direction surge and
    # still permits cold-wave prefill scale-downs once cooldown expires.
    assert symmetric["noise_oscillations"] == 0
    assert symmetric["surge_steps"] == 0
    assert symmetric["cold_wave_prefill_drops"] >= 1

    # Reversal hysteresis + cold-wave veto eliminates both failure modes while
    # preserving immediate same-direction ramp-ups and post-wave recovery.
    assert guarded["noise_oscillations"] == 0
    assert guarded["surge_steps"] == 2
    assert guarded["cold_wave_prefill_drops"] == 0
    assert guarded["recovery_steps"] == 2
