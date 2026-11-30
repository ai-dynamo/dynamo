# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the capacity that throughput scaling sizes with:
``throughput_require_eligible_capacity`` (also for a Planner that runs the
throughput loop alone) and ``throughput_target_utilization``.

The fleets are ``ThroughputFleet`` stubs (both loops enabled, SLA 5000 ms /
50 ms): a test sets the capacity answer of each pool's perf model, and with
load scaling enabled the result of a throughput tick is the stored lower
bound per pool.
"""

from __future__ import annotations

import logging

import pytest

from dynamo.planner.tests.scaling_stubs import ALL, MANAGED, ThroughputFleet, rps

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

MISS = "capacity_misses_sla"


@pytest.mark.parametrize("mode", ["floor", "feedforward"])
@pytest.mark.parametrize(
    ("pool", "miss"),
    [
        ("prefill", {"ttft_ms": 5000.1}),
        ("decode", {"itl_ms": 50.1}),
        ("decode", {"eligible": False}),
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
    fleet.models[pool].set(4.0, **miss)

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
    } == {pool: MISS, other: "set_lower_bound"}
    assert fleet.throughput_reason == MISS
    assert fleet.pool(pool).target is None
    assert fleet.pool(other).target == (sized if mode == "feedforward" else None)
    assert "capacity misses the" in caplog.text


def test_aggregated_pool_whose_capacity_misses_the_sla_gets_no_bound():
    config = dict(throughput_require_eligible_capacity=True, min_endpoint=2)
    fleet = ThroughputFleet("agg", 0, 4, **config)
    fleet.models["decode"].set(4.0, itl_ms=50.1)

    fleet.tick(arrivals=rps(80))

    # Neither the model's 20 nor the current count: the neutral bound.
    assert (fleet.floors[1], fleet.throughput_reason) == (2, MISS)


@pytest.mark.parametrize(
    ("required", "ttft_ms", "itl_ms"),
    # Without the field a miss is used; with it an estimate at the SLA is.
    [(False, 5000.1, 50.1), (True, 5000.0, 50.0)],
)
def test_capacity_is_used_by_default_and_at_the_sla(required, ttft_ms, itl_ms):
    config = dict(throughput_require_eligible_capacity=required)
    fleet = ThroughputFleet("disagg", 4, 4, **config)
    fleet.models["prefill"].set(1.0, ttft_ms=ttft_ms)
    fleet.models["decode"].set(4.0, itl_ms=itl_ms, eligible=required)
    aggregated = ThroughputFleet("agg", 0, 4, **config)
    aggregated.models["decode"].set(4.0, ttft_ms=ttft_ms, itl_ms=itl_ms)

    fleet.tick(arrivals=rps(8))
    aggregated.tick(arrivals=rps(8))

    assert fleet.throughput_reason == aggregated.throughput_reason == "set_lower_bound"
    assert fleet.floors == (8, 2)
    assert aggregated.floors[1] == 2


@pytest.mark.parametrize("alone", ALL)
@pytest.mark.parametrize(
    ("config", "demand_rps", "decision", "partner_reason"),
    [
        # ``alone`` misses the SLA; its partner (2 rps per worker, 4 ready)
        # is sized as usual. Decisions are (``alone``, partner): the count
        # of the pool that is left alone is not published.
        ({}, 9, (None, 5), "scale"),
        # An endpoint floor still raises it.
        ({"min_endpoint": 5}, 8, (5, 5), "scale"),
        # Managed allocation publishes the hold of the sized pool alone.
        (MANAGED, 8, (None, 4), "no_change"),
    ],
)
def test_throughput_loop_alone_holds_the_pool_and_scales_its_partner(
    alone, config, demand_rps, decision, partner_reason
):
    fleet = ThroughputFleet(
        "disagg",
        4,
        4,
        enable_load_scaling=False,
        throughput_require_eligible_capacity=True,
        **config,
    )
    partner = ALL[alone == "prefill"]
    fleet.models[alone].set(1.0, eligible=False)
    fleet.models[partner].set(2.0)
    fleet.tick()  # the worker counts; the load decision is disabled

    made = fleet.throughput_decision(rps(demand_rps))

    diagnostics = fleet.st.diagnostics()
    targets = dict(zip(ALL, (made.num_prefill, made.num_decode)))
    reasons = {
        "prefill": diagnostics.throughput_decision_reason_prefill,
        "decode": diagnostics.throughput_decision_reason_decode,
    }
    assert (targets[alone], targets[partner]) == decision
    assert diagnostics.throughput_decision_reason == MISS
    assert (reasons[alone], reasons[partner]) == (MISS, partner_reason)


@pytest.mark.parametrize(
    ("utilization", "floors"),
    [(0.75, (7, 2)), (2.0, (3, 1))],
)
def test_utilization_leaves_headroom_below_the_sla_boundary(utilization, floors):
    fleet = ThroughputFleet("disagg", 4, 4, throughput_target_utilization=utilization)
    fleet.models["prefill"].set(2.0)
    fleet.models["decode"].set(10.0)

    fleet.tick(arrivals=rps(10))

    # ceil(10 / (u * 2)) and ceil(10 / (u * 10)).
    assert fleet.floors == floors
