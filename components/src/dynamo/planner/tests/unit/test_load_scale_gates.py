# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the load gates of load scaling: the cooldown, the
fleet-share hold, the scale-down spacing and the in-flight veto, their order
and the reasons they publish on the single-pool, disaggregated and
aggregated paths, with and without Global Planner managed allocation.

The per-pool latency sub-decisions are stubbed (see
``dynamo.planner.tests.scaling_stubs``); the gates, floors and budget are
the real code. The request-flow tracker and its feed: ``test_request_flow.py``.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Optional

import pytest

from dynamo.common.forward_pass_metrics import (
    ForwardPassMetrics,
    QueuedRequestMetrics,
    ScheduledRequestMetrics,
)
from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.types import (
    EngineCapabilities,
    FpmObservations,
    TickInput,
    WorkerCapabilities,
    WorkerCounts,
)
from dynamo.planner.plugins.clock import VirtualClock
from dynamo.planner.plugins.orchestrator.engine_adapter import OrchestratorEngineAdapter
from dynamo.planner.reconfiguration import candidate_config
from dynamo.planner.tests.scaling_stubs import (
    DOWN,
    MANAGED,
    PASS_TOKENS,
    UP,
    StubFleet,
    Tick,
)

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
BOTH = ["prefill", "decode"]
WISH = {"prefill": "p", "decode": "d"}
RAMP = (100, 30)  # arrivals, completions per tick: in-flight work grows
# (mode, (prefill, decode) replicas, the pool that wants to shrink).
PATHS = [
    ("agg", (0, 8), "decode"),
    ("prefill", (8, 0), "prefill"),
    ("decode", (0, 8), "decode"),
    ("disagg", (8, 8), "prefill"),
    ("disagg", (8, 8), "decode"),
]


def _fleet(gate: str, mode: str = "disagg", size=(4, 4), **config: Any) -> StubFleet:
    """A fleet with one gate on (plus what ``config`` adds). It observed a
    mean request duration of 20 s, which only the spacing reads."""
    fleet = StubFleet(mode, *size, **{**GATES[gate], **config})
    fleet.st.observe_request_duration(20.0, 100)
    return fleet


def _armed(
    gate: str, mode: str, size: tuple[int, int], pool: str, managed: bool = False
) -> StubFleet:
    """A fleet on whose next tick ``gate`` alone holds a scale-down of
    ``pool``: right after a change (cooldown), on the first tick of the
    streak (hold, 4 or 8 ticks here), right after a scale-down (spacing,
    20 s), while completions are 30% of arrivals (in-flight veto)."""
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

    assert fleet.st._load_cooldown_until_s == -math.inf
    assert fleet.st._load_emitted_from is None
    assert fleet.st._load_down_streak == {"prefill": 0, "decode": 0}


@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize("idle", [False, True])
@pytest.mark.parametrize("gate", list(GATES))
@pytest.mark.parametrize(("mode", "size", "pool"), PATHS)
def test_gate_holds_a_scale_down_and_publishes_its_reason(
    mode, size, pool, gate, idle, managed
):
    fleet = _armed(gate, mode, size, pool, managed)

    tick = fleet.tick(**{WISH[pool]: DOWN}, idle=[pool] if idle else ())

    index = BOTH.index(pool)
    if idle and gate != COOLDOWN:
        # A pool whose engines are all idle is exempt from every gate but
        # the cooldown.
        assert tick.gate[pool] == (tick.ready[index] - 1, None)
        assert tick.changed
        return
    # A hold is no decision. Managed allocation publishes the held pool at
    # its ready count; the other pool, whose stubbed sub-decision measured
    # nothing, is left out.
    assert tick.decision == (_hold(tick, pool) if managed else None)
    assert tick.gate[pool] == (None, gate)
    assert tick.reason == gate
    if mode == "disagg":
        reasons = {"prefill": tick.reason_prefill, "decode": tick.reason_decode}
        assert reasons == {pool: gate, BOTH[1 - index]: "no_change"}


@pytest.mark.parametrize("held", BOTH)
def test_held_pool_keeps_its_gate_reason_while_the_other_pool_scales_up(held):
    # Veto, spacing and hold are on: none of them touches a scale-up.
    other = BOTH[1 - BOTH.index(held)]
    fleet = _fleet(INFLIGHT, **GATES[PENDING], **GATES[SPACING])
    fleet.warm_up(60, RAMP)

    tick = fleet.tick(**{WISH[held]: DOWN, WISH[other]: UP})

    assert tick.gate == {held: (None, INFLIGHT), other: (5, None)}
    assert tick.decision == tuple(5 if pool == other else 4 for pool in BOTH)
    # The aggregate reason is the change, the held pool's own is the gate.
    reasons = {"prefill": tick.reason_prefill, "decode": tick.reason_decode}
    assert tick.reason == "scale_up"
    assert reasons == {held: INFLIGHT, other: "scale_up"}


@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize("at_minimum", [False, True])
@pytest.mark.parametrize("gate", list(GATES))
@pytest.mark.parametrize(("mode", "size", "pool"), PATHS)
def test_gate_holds_a_wish_that_gives_up_pending_startups(
    mode, size, pool, gate, at_minimum, managed
):
    # A wish below ready + pending is a reduction: one replica less or, for a
    # pool at min_endpoint, the ready count itself.
    fleet = _armed(gate, mode, size, pool, managed)
    index = BOTH.index(pool)
    cooldown_until = fleet.st._load_cooldown_until_s
    ready = (fleet.prefill, fleet.decode)
    pending = (int(pool == "prefill"), int(pool == "decode"))
    starting = dict(expected=(ready[0] + pending[0], ready[1] + pending[1]))

    wish = ready[index] if at_minimum else DOWN
    tick = fleet.tick(**{WISH[pool]: wish}, pending=pending, **starting)

    # No decision, with or without managed allocation (a ready-equal target
    # would cancel the startup), the gate's reason also as the aggregate one,
    # no new cooldown.
    assert tick.gate[pool] == (None, gate)
    assert (tick.decision, tick.reason) == (None, gate)
    assert fleet.st._load_cooldown_until_s == cooldown_until


@pytest.mark.parametrize("managed", [False, True])
def test_held_easy_wish_below_min_endpoint_keeps_the_gate_reason(managed):
    # 3 replicas below min_endpoint 4; the scale-up to 4 is still starting.
    config = dict(min_endpoint=4, optimization_target="throughput")
    fleet = _fleet(COOLDOWN, "agg", (0, 3), **config, **(MANAGED if managed else {}))
    fleet.st._agg_easy_decision = lambda stats, n: fleet._wish["decode"]
    assert fleet.tick(d=UP, apply=False).decision == (None, 4)  # cooldown until 35 s

    held = fleet.tick(d=3, expected=(0, 4), pending=(0, 1))

    assert (held.decision, held.reason) == (None, COOLDOWN)


@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize("path", ["latency", "idle", "easy"])
def test_aggregated_paths_publish_a_cooldown_hold_under_managed_allocation(
    path, managed
):
    easy = dict(optimization_target="throughput") if path == "easy" else {}
    fleet = _fleet(COOLDOWN, "agg", (0, 4), **easy, **(MANAGED if managed else {}))
    fleet.st._agg_easy_decision = lambda stats, n: fleet._wish["decode"]
    assert fleet.tick(d=UP).changed  # 5 replicas, cooldown until 35 s

    held = fleet.tick(d=DOWN, idle=["decode"] if path == "idle" else ())

    assert held.gate == {"decode": (None, COOLDOWN)}
    assert (held.decision, held.reason) == ((None, 5) if managed else None, COOLDOWN)


@pytest.mark.parametrize("managed", [False, True])
def test_two_held_pools_with_startups_publish_the_prefill_gate(managed, caplog):
    caplog.set_level(logging.DEBUG)
    fleet = _fleet(SPACING, **GATES[PENDING], **(MANAGED if managed else {}))
    assert fleet.tick(p=DOWN, idle=["prefill"]).changed  # spacing until 25 s

    tick = fleet.tick(p=DOWN, d=DOWN, expected=(4, 5), pending=(1, 1))
    decode_alone = fleet.tick(d=DOWN, expected=(4, 5), pending=(1, 1))

    assert tick.gate == {"prefill": (None, SPACING), "decode": (None, PENDING)}
    assert (tick.decision, tick.reason) == (None, SPACING)
    assert (tick.reason_prefill, tick.reason_decode) == (SPACING, PENDING)
    assert (decode_alone.decision, decode_alone.reason) == (None, PENDING)
    held = f"Load gate {PENDING} holds the decode pool at 4 replicas (wish 3)"
    assert held in caplog.text


@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize(("mode", "size", "pool"), PATHS)
def test_emitted_reduction_of_pending_startups_is_a_change(mode, size, pool, managed):
    fleet = _fleet(
        COOLDOWN, mode, size, **GATES[SPACING], **(MANAGED if managed else {})
    )
    pending = (int(pool == "prefill"), int(pool == "decode"))
    starting = dict(expected=(size[0] + pending[0], size[1] + pending[1]))

    cancelled = fleet.tick(**{WISH[pool]: 8}, pending=pending, **starting)  # t = 5
    held = fleet.tick(**{WISH[pool]: UP})

    assert (cancelled.decision, cancelled.reason) == (
        _hold(cancelled, pool),
        "scale_down",
    )
    # The ready count is the same afterwards: nothing is given back.
    assert held.decision == (_hold(held, pool) if managed else None)
    assert held.reason == COOLDOWN
    assert fleet.st._load_cooldown_until_s == 35.0
    # The reduction also starts the spacing clock of the pool.
    other = BOTH[1 - BOTH.index(pool)]
    assert fleet.st._last_scale_down_s == {pool: 5.0, other: -math.inf}


def test_reduction_of_the_startups_of_both_pools_keeps_its_cooldown():
    fleet = _fleet(COOLDOWN)

    cancelled = fleet.tick(p=4, d=4, expected=(5, 5), pending=(1, 1))  # t = 5
    held = fleet.tick(p=UP)

    assert (cancelled.decision, cancelled.reason) == ((4, 4), "scale_down")
    assert (held.decision, held.reason) == (None, COOLDOWN)
    assert fleet.st._load_cooldown_until_s == 35.0


def test_raise_that_is_still_starting_is_no_decision():
    # 3 replicas below min_endpoint 4; the raise to 4 is starting and the
    # tick asks for nothing else.
    fleet = StubFleet("agg", decode=3, min_endpoint=4)

    tick = fleet.tick(d=3, expected=(0, 4), pending=(0, 1))

    assert tick.decision is None


@pytest.mark.parametrize(("mode", "size", "pool"), PATHS)
def test_cooldown_holds_no_wish_that_reduces_nothing(mode, size, pool):
    # Right after a scale-up to 9 replicas. Neither a wish for the ready
    # count with nothing starting nor a tick without a wish while a replica
    # starts is a reduction.
    fleet = _armed(COOLDOWN, mode, size, pool)
    pending = (int(pool == "prefill"), int(pool == "decode"))
    expected = (fleet.prefill + pending[0], fleet.decode + pending[1])

    ready_equal = fleet.tick(**{WISH[pool]: 9})
    no_wish = fleet.tick(pending=pending, expected=expected)

    assert (ready_equal.gate[pool], ready_equal.reason) == ((9, None), "no_change")
    assert (no_wish.decision, no_wish.gate_reason(pool)) == (None, None)
    assert no_wish.reason != COOLDOWN


def test_held_pool_with_startups_leaves_the_reduction_of_the_other_pool_its_reason():
    fleet = _fleet(SPACING)
    assert fleet.tick(p=DOWN).changed  # (3, 4), prefill spaced until 25 s

    tick = fleet.tick(p=DOWN, d=DOWN, expected=(3, 5), pending=(0, 1))

    assert tick.gate == {"prefill": (None, SPACING), "decode": (3, None)}
    assert (tick.decision, tick.reason) == ((None, 3), "scale_down")
    assert tick.reason_prefill == SPACING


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
    assert fleet.st._load_cooldown_until_s == 605.0


@pytest.mark.parametrize(
    ("ready", "progress", "reason"),
    [
        pytest.param(3, {}, COOLDOWN, id="partly_applied"),
        # The target is set but no replica is ready or pending yet.
        pytest.param(2, dict(expected=(0, 4)), "scaling_in_progress", id="rolling_out"),
        # Replicas are starting although the expected count equals the ready one.
        pytest.param(2, dict(pending=(0, 2)), COOLDOWN, id="starting_unannounced"),
    ],
)
def test_cooldown_is_kept_when_the_host_started_the_change(ready, progress, reason):
    fleet = _fleet(COOLDOWN, "agg", (0, 2))
    emitted = fleet.tick(d=4, apply=False)  # t = 5: cooldown until 35
    fleet.decode = ready

    ticks = fleet.run(25, d=UP, **progress)

    assert emitted.decision == (None, 4)
    assert [(tick.changed, tick.reason) for tick in ticks] == [(False, reason)] * 5
    assert fleet.st._load_cooldown_until_s == 35.0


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


def test_ungranted_scale_down_follows_the_wish_and_delays_no_scale_up():
    fleet = _fleet(PENDING, "agg", (0, 8), **GATES[SPACING], **MANAGED)

    asked = [fleet.tick(d=DOWN, apply=False) for _ in range(5)]  # 5 .. 25
    gone = fleet.tick(apply=False)  # 30: no wish, the streak starts over
    up = fleet.tick(d=UP, apply=False)  # 35
    again = fleet.run(20, d=DOWN)  # 40 .. 55: granted at 55
    after = fleet.tick(d=DOWN)  # 60: the granted scale-down spaces the next

    assert [tick.decision for tick in asked] == [(None, 8)] * 3 + [(None, 7)] * 2
    assert (gone.decision, gone.reason) == ((None, 8), "no_change")
    assert up.decision == (None, 9)
    assert _reasons(again) == [PENDING] * 3 + [None] and fleet.decode == 7
    assert (after.decision, after.reason) == ((None, 7), SPACING)


def test_partly_granted_scale_down_keeps_its_spacing():
    fleet = _fleet(SPACING, size=(4, 4), **MANAGED)

    both = fleet.tick(p=DOWN, d=DOWN, apply=False)
    fleet.prefill = 3  # the prefill half is granted
    held = fleet.tick(d=DOWN, apply=False)

    assert both.decision == (3, 3)
    assert (held.decision, held.gate_reason()) == ((None, 4), SPACING)


def test_ungranted_scale_up_gives_no_hold_back():
    fleet = _fleet(PENDING, **MANAGED)  # 4 + 4 replicas of 8 GPUs: 4 ticks
    fleet.run(10, d=DOWN)

    up = fleet.tick(p=UP, d=DOWN, apply=False)
    ticks = fleet.run(20, d=DOWN, apply=False)

    assert up.decision == (5, 4)
    assert _reasons(ticks) == [PENDING] * 3 + [None]


def _adapter(
    mode: str, **config: Any
) -> tuple[OrchestratorEngineAdapter, VirtualClock]:
    """An engine adapter over a real planner state, load ticks every 5 s."""
    settings: dict[str, Any] = dict(
        mode=mode,
        optimization_target="sla",
        served_model_name="test",
        enable_load_scaling=True,
        enable_throughput_scaling=False,
        load_adjustment_interval_seconds=5,
    )
    engine = EngineCapabilities(num_gpu=1, max_num_batched_tokens=2048)
    clock = VirtualClock()
    adapter = OrchestratorEngineAdapter(
        PlannerConfig.model_validate({**settings, **config}),
        WorkerCapabilities(prefill=None if mode == "agg" else engine, decode=engine),
        clock=clock,
    )
    return adapter, clock


async def test_engine_adapter_emits_an_ungranted_scale_down_on_every_tick():
    adapter, clock = _adapter("agg", load_scale_down_hold_share_ticks=0.6, **MANAGED)
    tick = adapter.initial_tick(start_s=0.0)
    state = adapter._scaling_state
    # Both latency checks of the aggregated path want one replica fewer.
    state._agg_regression.has_sufficient_data = lambda: True
    state._agg_prefill_scaling = lambda fpms, workers, tokens: workers - 1
    state._agg_decode_scaling = lambda fpms, workers: workers - 1
    busy = StubFleet("agg", decode=5).fpms("decode", 5)
    emitted = []
    for _ in range(6):
        clock.advance(tick.at_s - clock.now())
        effects = await adapter.tick(
            tick,
            TickInput(
                now_s=clock.now(),
                worker_counts=WorkerCounts(ready_num_decode=5, expected_num_decode=5),
                fpm_observations=FpmObservations(decode=busy),
            ),
        )
        emitted.append(effects.scale_to and effects.scale_to.num_decode)
        tick = effects.next_tick

    # Hold: 3 ticks at 5 GPUs (0.6 x 5). The fleet never changes.
    assert emitted == [5, 5, 4, 4, 4, 4]


WIDTHS = dict(prefill_engine_num_gpu=4, decode_engine_num_gpu=8)
# (mode, k, (prefill, decode) replicas, (prefill, decode) GPUs per replica,
# pool, required ticks). G = GPUs of the ready fleet, g = GPUs of one replica
# of the pool; None = no GPU cost in the capabilities. The hold is the only
# gate field set: a lone hold switches the gates on.
SHAPES = [
    # A fleet of two has no hold: 0.5 x 16 / 8 = 1.
    ("disagg", 0.5, (1, 1), (8, 8), "decode", 1),
    # 112 GPUs: the cheaper replica waits longer (decode: 7 ticks).
    ("disagg", 0.5, (4, 12), (4, 8), "prefill", 14),
    ("disagg", 0.35, (12, 4), (4, 8), "decode", 3),  # 0.35 x 80 / 8 = 3.5
    # No GPU cost in the capabilities: as wide as the config says.
    ("disagg", 0.5, (4, 12), WIDTHS, "prefill", 14),
    # One pool: G / g is its replica count.
    ("agg", 0.5, (0, 8), (8, 8), "decode", 4),
    # 1.16 x 50 / 2 is 28.999999999999996 in floating point: it counts as 29.
    ("decode", 1.16, (0, 25), (2, 2), "decode", 29),
]


@pytest.mark.parametrize(("mode", "k", "size", "gpu", "pool", "required"), SHAPES)
def test_scale_down_needs_the_fleet_share_hold(mode, k, size, gpu, pool, required):
    config = dict(gpu=(None, None), **gpu) if isinstance(gpu, dict) else dict(gpu=gpu)
    fleet = StubFleet(mode, *size, load_scale_down_hold_share_ticks=k, **config)

    ticks = fleet.run(5 * required, **{WISH[pool]: DOWN})

    assert _reasons(ticks, pool) == [PENDING] * (required - 1) + [None]
    assert [tick.decision for tick in ticks[:-1]] == [None] * (required - 1)
    assert ticks[-1].gate[pool][0] == size[BOTH.index(pool)] - 1


# 4 + 4 replicas of 8 GPUs with k = 0.5: 4 ticks (also at 72 GPUs: 4.5).
# (extra config, ticks with a scale-down wish before the breaking tick, the
# breaking tick, its gate reason for decode, extra arguments of later ticks).
@pytest.mark.parametrize(
    ("config", "lead", "breaker", "broken", "after"),
    [
        pytest.param({}, 2, dict(d=None), None, {}, id="wish_gone"),
        pytest.param(
            GATES[INFLIGHT],
            2,
            dict(d=DOWN, flow=(1000, 0)),
            INFLIGHT,
            dict(flow=(0, 1000)),
            id="inflight_veto",
        ),
        # The gates do not evaluate the pool: scaling in progress.
        pytest.param({}, 2, dict(d=DOWN, expected=(4, 5)), None, {}, id="in_progress"),
        # An emitted change of any pool.
        pytest.param({}, 2, dict(d=DOWN, p=UP), PENDING, {}, id="other_pool_changed"),
    ],
)
def test_streak_restarts(config, lead, breaker, broken, after):
    fleet = _fleet(PENDING, **config)

    before = fleet.run(5 * lead, d=DOWN)
    broken_tick = fleet.tick(**breaker)
    ticks = fleet.run(20, d=DOWN, **after)

    assert _reasons(before) == [PENDING] * lead
    assert broken_tick.gate_reason() == broken
    assert _reasons(ticks) == [PENDING] * 3 + [None]
    assert ticks[-1].decision == (fleet.prefill, 3)


def test_spaced_tick_restarts_the_streak():
    # Hold: 4 ticks at 64 GPUs, 3 at 56. Spacing: one request duration (20 s).
    fleet = _fleet(PENDING, **GATES[SPACING])
    before = fleet.run(45, d=DOWN)  # scale-down at 20 s, streak from 40 s on
    # Long requests complete: the spacing grows to its cap, then shrinks back.
    fleet.st.observe_request_duration(1000.0, 10**6)
    spaced = fleet.tick(d=DOWN)  # 50: would have been the third tick
    fleet.st.observe_request_duration(20.0, 10**6)

    after = fleet.run(15, d=DOWN)

    assert _reasons(before) == [PENDING] * 3 + [None] + [SPACING] * 3 + [PENDING] * 2
    assert spaced.gate_reason() == SPACING
    assert _reasons(after) == [PENDING] * 2 + [None]


@pytest.mark.parametrize(
    ("factor", "duration_s", "run_s", "times"),
    [
        (1.0, 20.0, 65, [5.0, 25.0, 45.0, 65.0]),
        # A spacing shorter than a tick, or an unknown request duration,
        # never delays anything.
        (1.0, 4.0, 20, [5.0, 10.0, 15.0, 20.0]),
        (1.0, None, 20, [5.0, 10.0, 15.0, 20.0]),
        # The spacing never exceeds ten minutes.
        (3.0, 400.0, 1300, [5.0, 605.0, 1205.0]),
    ],
)
def test_spacing_between_scale_downs_of_a_pool(factor, duration_s, run_s, times):
    fleet = StubFleet("disagg", 8, 20, load_scale_down_spacing_request_factor=factor)
    if duration_s is not None:
        fleet.st.observe_request_duration(duration_s, 100)

    ticks = fleet.run(run_s, d=DOWN)

    # The first scale-down is never spaced.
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


@pytest.mark.parametrize(
    ("budget", "queued_prefill_tokens", "queued_decode_kv", "decision", "held"),
    [
        # No queue marks a pool: both are held, also at the budget.
        (64, 0, 0, None, BOTH),
        # The budget (8 replicas of 8 GPUs) is full. Decode queue saturated
        # (a fifth of the 4096 KV tokens in service per engine is waiting):
        # prefill is exempt and may free its GPUs.
        (64, 0, 820, (3, 4), ["decode"]),
        # Prefill queue saturated (one pass per publisher): decode is exempt.
        (64, PASS_TOKENS, 0, (4, 3), ["prefill"]),
        # Both saturated: the deeper queue relative to its threshold.
        (64, PASS_TOKENS, 4096, (3, 4), ["decode"]),
        (64, 6 * PASS_TOKENS, 4096, (4, 3), ["prefill"]),
        # Room for one more replica of the saturated pool, or no budget at
        # all: nothing has to shrink, both pools are held.
        (72, 0, 1024, None, BOTH),
        (-1, PASS_TOKENS, 0, None, BOTH),
    ],
)
def test_inflight_veto_exempts_the_other_pool_only_at_the_gpu_budget(
    budget, queued_prefill_tokens, queued_decode_kv, decision, held
):
    fleet = _fleet(INFLIGHT, max_gpu_budget=budget)
    fleet.warm_up(60, RAMP)
    fleet.queued_prefill_tokens = queued_prefill_tokens
    fleet.queued_decode_kv = queued_decode_kv

    tick = fleet.tick(p=DOWN, d=DOWN)

    assert tick.decision == decision
    assert [pool for pool in BOTH if tick.gate_reason(pool) == INFLIGHT] == held


@pytest.mark.parametrize(
    ("queued", "scheduled", "backlog"),
    [(0, 0, 0.0), (1024, 4096, 0.25), (100, 0, math.inf)],
)
def test_decode_backlog_is_waiting_over_served_kv_tokens(queued, scheduled, backlog):
    fleet = StubFleet("disagg", 4, 4)
    stats = {
        ("decode-0", 0): ForwardPassMetrics(
            worker_id="decode-0",
            dp_rank=0,
            wall_time=0.02,
            scheduled_requests=ScheduledRequestMetrics(sum_decode_kv_tokens=scheduled),
            queued_requests=QueuedRequestMetrics(sum_decode_kv_tokens=queued),
        )
    }

    assert fleet.st._decode_backlog(stats) == backlog
    assert fleet.st._decode_backlog({}) is None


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


def test_load_scaling_turned_back_on_resets_the_gate_state():
    gates = {name: value for fields in GATES.values() for name, value in fields.items()}
    adapter, _ = _adapter(
        "disagg",
        enable_throughput_scaling=True,
        throughput_adjustment_interval_seconds=60,
        load_predictor="constant",
        **gates,
    )
    adapter.initial_tick(start_s=0.0)
    state = adapter._scaling_state

    def gate_state_after(updates: dict[str, Any]) -> tuple:
        adapter.apply_runtime_configuration(
            candidate_config(state._config, updates), list(updates), None
        )
        return (
            state._load_cooldown_until_s,
            dict(state._load_down_streak),
            dict(state._last_scale_down_s),
            state._load_emitted_from,
            state.recent_request_flow(),
            state._request_flow.mean_duration_s,
            state._clock_start_s,
        )

    state.observe_clock(5.0)
    state.observe_clock(1000.0)
    state._load_cooldown_until_s = 1100.0
    state._load_down_streak = {"prefill": 3, "decode": 7}
    state._last_scale_down_s = {"prefill": 990.0, "decode": 995.0}
    state._load_emitted_from = (2, 2, 900.0, None)
    state.observe_request_flow(1000.0, 60.0, 100.0, 10.0)
    state.observe_request_duration(30.0, 10.0)
    used = (1100.0, {"prefill": 3, "decode": 7}, {"prefill": 990.0, "decode": 995.0})
    used += ((2, 2, 900.0, None), (100.0, 10.0), 30.0, 5.0)

    # Another runtime field and load scaling going off keep the gate state.
    assert gate_state_after({"load_scaling_down_sensitivity": 70}) == used
    assert gate_state_after({"enable_load_scaling": False}) == used
    # Load scaling coming back starts the gates afresh, at the current time.
    fresh = (-math.inf, {"prefill": 0, "decode": 0})
    fresh += ({"prefill": -math.inf, "decode": -math.inf}, None, None, None, 1000.0)
    assert gate_state_after({"enable_load_scaling": True}) == fresh
