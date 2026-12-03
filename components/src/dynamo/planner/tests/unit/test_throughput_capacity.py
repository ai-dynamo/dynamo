# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the capacity that throughput scaling sizes with:
``throughput_require_eligible_capacity`` and ``throughput_target_utilization``.

The fleets are ``ThroughputFleet`` stubs (both loops enabled, SLA 5000 ms /
50 ms): a test sets the capacity answer of each pool's perf model, and with
load scaling enabled the result of a throughput tick is the stored lower
bound per pool. ``throughput_mode="feedforward"`` is covered in
``test_throughput_feedforward.py``, the config fields in
``test_scaling_knobs_config.py``.
"""

from __future__ import annotations

import logging
from typing import Optional

import pytest

from dynamo.planner.core.types import ScalingDecision, TrafficObservation
from dynamo.planner.tests.throughput_stubs import ALL, DOWN, INTERVAL_S, ThroughputFleet

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]


def rps(value: float) -> float:
    """Arrivals of one throughput interval at ``value`` requests per second."""
    return value * INTERVAL_S


def throughput_decision(
    fleet: ThroughputFleet, demand_rps: float
) -> Optional[ScalingDecision]:
    """Decision of a throughput tick of a planner without the load loop."""
    return fleet.st.advance_throughput_from_prediction(
        TrafficObservation(
            duration_s=INTERVAL_S, num_req=rps(demand_rps), isl=1000, osl=100
        ),
        predicted_num_req=rps(demand_rps),
        predicted_isl=1000,
        predicted_osl=100,
        predicted_kv_hit_rate=None,
    )


# ---------------------------------------------------------------------------
# throughput_require_eligible_capacity
# ---------------------------------------------------------------------------

# How the prefill / decode / aggregated estimate misses the SLA.
MISSES = {
    "not_eligible": {"eligible": False},
    "ttft_above_sla": {"ttft_ms": 5000.1},
    "itl_above_sla": {"itl_ms": 50.1},
}


@pytest.mark.parametrize("mode", ["floor", "feedforward"])
@pytest.mark.parametrize(
    ("pool", "miss"),
    [
        ("prefill", "not_eligible"),
        ("prefill", "ttft_above_sla"),
        ("decode", "not_eligible"),
        ("decode", "itl_above_sla"),
    ],
)
def test_pool_whose_capacity_misses_the_sla_is_left_alone(mode, pool, miss, caplog):
    fleet = ThroughputFleet(
        "disagg",
        4,
        4,
        throughput_require_eligible_capacity=True,
        throughput_mode=mode,
        min_endpoint=2,
    )
    fleet.models["prefill"].set(1.0)
    fleet.models["decode"].set(4.0)
    fleet.models[pool].set(4.0, **MISSES[miss])

    with caplog.at_level(logging.WARNING):
        fleet.tick(arrivals=rps(8), apply=False)

    other = ALL[pool == "prefill"]
    sized = {"prefill": 8, "decode": 2}[other]
    diagnostics = fleet.st.diagnostics()
    # The pool: the neutral bound max(1, min_endpoint), no target, its own
    # reason. The other pool is sized as usual (8 rps over 1 or 4 per worker).
    assert dict(zip(ALL, fleet.floors)) == {pool: 2, other: sized}
    assert {
        "prefill": diagnostics.throughput_decision_reason_prefill,
        "decode": diagnostics.throughput_decision_reason_decode,
    } == {pool: "capacity_misses_sla", other: "set_lower_bound"}
    assert fleet.throughput_reason == "capacity_misses_sla"
    assert fleet.pool(pool).target is None
    assert fleet.pool(other).target == (sized if mode == "feedforward" else None)
    assert "capacity misses the" in caplog.text
    assert "not ready" not in caplog.text


@pytest.mark.parametrize(
    ("mode", "miss"),
    [(mode, "not_eligible") for mode in ("agg", "prefill", "decode")]
    + [("agg", "ttft_above_sla"), ("agg", "itl_above_sla")],
)
def test_single_pool_whose_capacity_misses_the_sla_keeps_scaling_down(mode, miss):
    pool = "prefill" if mode == "prefill" else "decode"
    fleet = ThroughputFleet(
        mode, **{pool: 3}, throughput_require_eligible_capacity=True, min_endpoint=2
    )
    fleet.models[pool].set(4.0, **MISSES[miss])

    fleet.tick(arrivals=rps(80))

    assert fleet.throughput_reason == "capacity_misses_sla"
    # Neither the model's 20 nor the current count, which would hold every
    # scale-down of the load loop.
    assert fleet.floors[pool == "decode"] == 2
    down = fleet.tick(p=DOWN, d=DOWN).decision
    assert down == ((2, None) if mode == "prefill" else (None, 2))


@pytest.mark.parametrize(
    ("prefill_limits", "prefill_reason"),
    [(True, "model_not_ready"), (False, "missing_engine_metadata")],
)
def test_pool_without_an_answer_outranks_one_that_misses_the_sla(
    prefill_limits, prefill_reason
):
    fleet = ThroughputFleet("disagg", 4, 6, throughput_require_eligible_capacity=True)
    fleet.models["prefill"].has_valid_engine_limits = lambda: prefill_limits  # type: ignore[method-assign]
    fleet.models["decode"].set(4.0, itl_ms=50.1)

    fleet.tick(arrivals=rps(8), apply=False)

    diagnostics = fleet.st.diagnostics()
    assert fleet.throughput_reason == prefill_reason
    assert diagnostics.throughput_decision_reason_prefill == prefill_reason
    assert diagnostics.throughput_decision_reason_decode == "capacity_misses_sla"
    # Floor mode: prefill holds at its count, decode has the neutral bound.
    assert fleet.floors == (4, 1)


@pytest.mark.parametrize(
    ("pending", "demand_rps", "targets"),
    [
        # The count of the pool that is left alone is not published.
        ((0, 0), 9, (None, 5)),
        # Startups pending: the sized pool gives up its own, the pool that is
        # left alone keeps its whole allocation.
        ((1, 1), 8, (None, 4)),
    ],
)
def test_throughput_loop_alone_holds_the_pool_and_scales_its_partner(
    pending, demand_rps, targets
):
    fleet = ThroughputFleet(
        "disagg",
        4,
        4,
        enable_load_scaling=False,
        throughput_require_eligible_capacity=True,
    )
    fleet.models["prefill"].set(1.0, ttft_ms=5000.1)
    fleet.models["decode"].set(2.0)
    # The worker counts; the load decision is disabled.
    fleet.tick(expected=(4 + pending[0], 4 + pending[1]), pending=pending)

    decision = throughput_decision(fleet, demand_rps)

    assert decision is not None
    assert (decision.num_prefill, decision.num_decode) == targets
    assert fleet.st.diagnostics().throughput_decision_reason == "capacity_misses_sla"


@pytest.mark.parametrize("miss", sorted(MISSES))
def test_capacity_that_misses_the_sla_is_used_by_default(miss):
    fleet = ThroughputFleet("disagg", 4, 4)
    fleet.models["prefill"].set(1.0, **MISSES[miss])
    fleet.models["decode"].set(4.0, **MISSES[miss])

    aggregated = ThroughputFleet("agg", 0, 4)
    aggregated.models["decode"].set(4.0, **MISSES[miss])

    fleet.tick(arrivals=rps(8))
    aggregated.tick(arrivals=rps(8))

    assert fleet.throughput_reason == aggregated.throughput_reason == "set_lower_bound"
    assert fleet.floors == (8, 2)
    assert aggregated.floors[1] == 2


def test_eligible_capacity_at_the_sla_is_used():
    fleet = ThroughputFleet("disagg", 4, 4, throughput_require_eligible_capacity=True)
    fleet.models["prefill"].set(1.0, ttft_ms=5000.0)
    fleet.models["decode"].set(4.0, itl_ms=50.0)

    fleet.tick(arrivals=rps(8))

    assert fleet.throughput_reason == "set_lower_bound"
    assert fleet.floors == (8, 2)


# ---------------------------------------------------------------------------
# throughput_target_utilization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("utilization", "floors"),
    [(1.0, (5, 1)), (0.75, (7, 2)), (0.5, (10, 2)), (2.0, (3, 1))],
)
def test_utilization_leaves_headroom_below_the_sla_boundary(utilization, floors):
    fleet = ThroughputFleet("disagg", 4, 4, throughput_target_utilization=utilization)
    fleet.models["prefill"].set(2.0)
    fleet.models["decode"].set(10.0)

    fleet.tick(arrivals=rps(10))

    # ceil(10 / (u * 2)) and ceil(10 / (u * 10)).
    assert fleet.floors == floors


def test_utilization_applies_to_the_aggregated_capacity():
    fleet = ThroughputFleet("agg", 0, 4, throughput_target_utilization=0.75)
    fleet.models["decode"].set(2.0)

    fleet.tick(arrivals=rps(10))

    assert fleet.floors[1] == 7


def test_throughput_only_planner_sizes_with_utilization():
    fleet = ThroughputFleet(
        "disagg",
        4,
        4,
        enable_load_scaling=False,
        throughput_target_utilization=0.8,
    )
    fleet.models["prefill"].set(2.0)
    fleet.models["decode"].set(10.0)

    decision = throughput_decision(fleet, 8)

    # ceil(8 / (0.8 * 2)) and ceil(8 / (0.8 * 10)).
    assert decision is not None
    assert (decision.num_prefill, decision.num_decode) == (5, 1)
