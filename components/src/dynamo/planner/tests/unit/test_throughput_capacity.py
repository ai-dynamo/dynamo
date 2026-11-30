# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the capacity that throughput scaling sizes with:
``throughput_rank_aware_capacity`` (the attention-DP rank factor, and the
perf model that answers per worker and gets none),
``throughput_require_eligible_capacity`` (also for a Planner that runs the
throughput loop alone, with and without Global Planner managed allocation)
and ``throughput_target_utilization``.

The fleets are ``ThroughputFleet`` stubs (both loops enabled, SLA 5000 ms /
50 ms): a test sets the capacity answer of each pool's perf model, and with
load scaling enabled the result of a throughput tick is the stored lower
bound per pool. ``throughput_mode="feedforward"`` is covered in
``test_throughput_feedforward.py``, the config fields in
``test_scaling_knobs_config.py``.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.perf_model import engine_query
from dynamo.planner.core.state_machine import PlannerScalingState
from dynamo.planner.core.types import EngineCapabilities, WorkerCapabilities
from dynamo.planner.tests.scaling_stubs import ALL, DOWN, MANAGED, ThroughputFleet, rps

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

PERF_MODEL = {"model": "m", "system": "s", "backend": "vllm"}


@pytest.mark.parametrize(
    ("rank_aware", "floors"), [(False, (32, 8)), (True, (4, 1))], ids=["off", "on"]
)
def test_rank_factor_multiplies_the_per_rank_capacity_of_both_disagg_pools(
    rank_aware, floors
):
    fleet = ThroughputFleet("disagg", 4, 4, throughput_rank_aware_capacity=rank_aware)
    fleet.ranks = 8
    fleet.models["prefill"].set(0.5)
    fleet.models["decode"].set(2.0)

    fleet.tick(arrivals=rps(16))

    # 16 rps over 0.5 and 2 rps per rank; a worker has 8 ranks.
    assert fleet.floors == floors
    assert fleet.pool("prefill").ranks == fleet.pool("decode").ranks == 8


def test_rank_count_is_one_before_any_fpm_and_never_shrinks():
    fleet = ThroughputFleet("disagg", 2, 2, throughput_rank_aware_capacity=True)
    for model in fleet.models.values():
        model.set(1.0)

    fleet.tick(arrivals=rps(16), no_fpm=ALL)
    assert fleet.floors == (16, 16)

    fleet.ranks = 8
    fleet.tick()
    # Fewer ranks in a later observation, or none at all, keep the count.
    fleet.ranks = 4
    fleet.tick()
    fleet.tick(arrivals=rps(16), no_fpm=ALL)
    assert fleet.floors == (2, 2)


def test_rank_factor_is_not_applied_to_the_aggregated_capacity():
    fleet = ThroughputFleet("agg", 0, 2, throughput_rank_aware_capacity=True)
    fleet.ranks = 8
    fleet.models["decode"].set(1.0)
    # Not even with a rank count on record (an aggregated pool observes none).
    fleet.pool("decode").ranks = 8

    fleet.tick(arrivals=rps(4))

    assert fleet.floors[1] == 4


def test_rank_factor_reads_the_ranks_the_perf_model_was_built_for(monkeypatch, caplog):
    # The engine-query model over a stand-in for the native perf model.
    monkeypatch.setattr(
        engine_query.AISForwardPassPerfModel,
        "best_available",
        lambda ais_config: SimpleNamespace(diagnostics=dict),
    )
    config = PlannerConfig(
        mode="disagg",
        optimization_target="sla",
        throughput_rank_aware_capacity=True,
        ais_perf_model=[
            {"worker_type": "prefill", **PERF_MODEL},
            {"worker_type": "decode", **PERF_MODEL, "attention_dp": 2},
        ],
    )
    limits = EngineCapabilities(
        max_num_batched_tokens=8192, max_num_seqs=64, max_kv_tokens=400000
    )

    state = PlannerScalingState(
        config, WorkerCapabilities(prefill=limits, decode=limits)
    )
    for pool in ALL:
        state._throughput_pools[pool].ranks = 4

    assert state._prefill_regression.attention_dp_size == 1
    assert state._decode_regression.attention_dp_size == 2
    with caplog.at_level(logging.WARNING):
        factors = [
            (state._capacity_ranks("prefill"), state._capacity_ranks("decode"))
            for _ in range(2)
        ]
    assert factors == [(4, 1)] * 2
    assert [
        record.getMessage()
        for record in caplog.records
        if "throughput_rank_aware_capacity" in record.getMessage()
    ] == [
        "throughput_rank_aware_capacity is not applied to the decode pool: "
        "its perf model already answers per worker"
    ]
    # Without a model (no engine limits yet) the factor is the rank count.
    unbuilt = PlannerScalingState(config, WorkerCapabilities())
    unbuilt._throughput_pools["decode"].ranks = 4
    assert unbuilt._decode_regression.attention_dp_size == 1
    assert unbuilt._capacity_ranks("decode") == 4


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
        ("prefill", "ttft_above_sla"),
        ("decode", "not_eligible"),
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
    [("prefill", "not_eligible"), ("agg", "ttft_above_sla"), ("agg", "itl_above_sla")],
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


MISS = "capacity_misses_sla"
NOT_READY = "model_not_ready"


@pytest.mark.parametrize("alone", ["prefill", "decode"])
@pytest.mark.parametrize(
    ("answer", "config", "pending", "demand_rps", "decision", "reasons"),
    [
        # ``alone`` misses the SLA and is left alone; its partner (2 rps per
        # worker, 4 ready) is sized as usual. Counts and pending startups
        # are (``alone``, partner); reasons are (tick, ``alone``, partner).
        # The count of the pool that is left alone is not published.
        ("misses", {}, (0, 0), 9, (None, 5), (MISS, MISS, "scale")),
        # An endpoint floor still raises it.
        ("misses", {"min_endpoint": 5}, (0, 0), 8, (5, 5), (MISS, MISS, "scale")),
        # Startups pending: the sized pool gives up its own, the pool that is
        # left alone keeps its whole allocation.
        ("misses", {}, (1, 1), 8, (None, 4), (MISS, MISS, None)),
        # Managed allocation publishes the hold of the sized pool alone.
        ("misses", MANAGED, (0, 0), 8, (None, 4), (MISS, MISS, "no_change")),
        # A pool without an answer holds its partner: nothing is published.
        (
            "no_answer",
            MANAGED,
            (0, 0),
            8,
            None,
            (NOT_READY, NOT_READY, "partner_not_ready"),
        ),
    ],
)
def test_throughput_loop_alone_holds_the_pool_and_scales_its_partner(
    alone, answer, config, pending, demand_rps, decision, reasons
):
    fleet = ThroughputFleet(
        "disagg",
        4,
        4,
        enable_load_scaling=False,
        throughput_require_eligible_capacity=True,
        **config,
    )
    partner = "decode" if alone == "prefill" else "prefill"
    if answer == "misses":
        fleet.models[alone].set(
            1.0, **MISSES["ttft_above_sla" if alone == "prefill" else "itl_above_sla"]
        )
    fleet.models[partner].set(2.0)

    def by_pool(of_alone, of_partner):
        """(prefill, decode) of a pair given as (``alone``, partner)."""
        return (of_alone, of_partner) if alone == "prefill" else (of_partner, of_alone)

    # The worker counts; the load decision is disabled.
    fleet.tick(
        expected=by_pool(4 + pending[0], 4 + pending[1]), pending=by_pool(*pending)
    )

    made = fleet.throughput_decision(rps(demand_rps))

    diagnostics = fleet.st.diagnostics()
    assert (made and (made.num_prefill, made.num_decode)) == (
        decision and by_pool(*decision)
    )
    assert (
        diagnostics.throughput_decision_reason,
        diagnostics.throughput_decision_reason_prefill,
        diagnostics.throughput_decision_reason_decode,
    ) == (reasons[0], *by_pool(*reasons[1:]))


def test_capacity_that_misses_the_sla_is_used_by_default():
    fleet = ThroughputFleet("disagg", 4, 4)
    fleet.models["prefill"].set(1.0, ttft_ms=5000.1)
    fleet.models["decode"].set(4.0, eligible=False)

    fleet.tick(arrivals=rps(8))

    assert fleet.throughput_reason == "set_lower_bound"
    assert fleet.floors == (8, 2)


def test_eligible_capacity_at_the_sla_is_used():
    fleet = ThroughputFleet("disagg", 4, 4, throughput_require_eligible_capacity=True)
    fleet.models["prefill"].set(1.0, ttft_ms=5000.0)
    fleet.models["decode"].set(4.0, itl_ms=50.0)
    aggregated = ThroughputFleet("agg", 0, 4, throughput_require_eligible_capacity=True)
    aggregated.models["decode"].set(4.0, ttft_ms=5000.0, itl_ms=50.0)

    fleet.tick(arrivals=rps(8))
    aggregated.tick(arrivals=rps(8))

    assert fleet.throughput_reason == aggregated.throughput_reason == "set_lower_bound"
    assert fleet.floors == (8, 2)
    assert aggregated.floors[1] == 2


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
