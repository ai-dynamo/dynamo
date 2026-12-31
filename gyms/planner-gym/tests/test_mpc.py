# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MPC: capacity model and control-loop contract."""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

import pytest
from feedback_fixtures import sample

dynamo_types = pytest.importorskip(
    "dynamo.planner.core.types",
    reason="MPC adapter tests require the optional Dynamo runtime",
)

from autoscaling_arena.adapters.mpc import (  # noqa: E402
    AISCapacityModel,
    CapacityModel,
    MPCAutoscaler,
    RooflineCapacityModel,
    _ArrivalForecaster,
)
from autoscaling_arena.match_config import (  # noqa: E402
    ReplicaCounts,
    SimAutoscalerConfig,
)
from autoscaling_arena.match_runner import _build_sim_factory  # noqa: E402
from autoscaling_arena.worker_limits import WorkerLimits  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]

# Per-worker KV capacity of the published agg substrate: 29920 blocks x 16.
MAX_KV_TOKENS = 29920 * 16
BEST_AVAILABLE = "aisim_core.sdk.RustForwardPassPerfModel.best_available"


def _ais_model(prefill, decode, mode="op_level"):
    provenance = {"selected_estimation_mode": mode, "selection_failures": ["no data"]}
    return SimpleNamespace(
        diagnostics=lambda: {"provenance": provenance},
        predict_prefill_latency=prefill,
        static_phase_latency=decode,
    )


@pytest.mark.parametrize("disagg", [False, True])
def test_ais_queries_use_deployed_pool_identity(monkeypatch, disagg):
    created = []
    queried = []

    def best_available(config):
        created.append(config)

        def prefill(bs, isl):
            queried.append(("prefill", config["worker_type"], config["tp"]))
            return 12.0

        def decode(**kwargs):
            queried.append(("decode", config["worker_type"], config["tp"]))
            return 15.0  # AIS totals the osl - 1 = 15 steps after the first token

        return _ais_model(prefill, decode)

    monkeypatch.setattr(BEST_AVAILABLE, best_available)
    prefill_config = {
        "worker_type": "prefill" if disagg else "aggregated",
        "tp": 4 if disagg else 8,
    }
    decode_config = {"worker_type": "decode" if disagg else "aggregated", "tp": 8}
    model = AISCapacityModel(prefill_config, decode_config=decode_config)
    assert model.prefill_ms(256) == 12
    assert model.decode_step_ms(1, 256, 16) == 1
    assert len(created) == (2 if disagg else 1)
    assert queried == [
        ("prefill", prefill_config["worker_type"], prefill_config["tp"]),
        ("decode", decode_config["worker_type"], decode_config["tp"]),
    ]


def test_ais_step_time_and_capacity_count_the_steps_after_the_first_token(
    monkeypatch,
):
    """A 16-token output is 15 decode steps: 780 ms of generation is 52 ms a step."""

    monkeypatch.setattr(
        BEST_AVAILABLE,
        lambda config: _ais_model(lambda bs, isl: 100.0, lambda **kwargs: 780.0),
    )
    model = AISCapacityModel({"worker_type": "aggregated"}, max_num_seqs=1)
    assert model.decode_step_ms(1, 256, 16) == pytest.approx(52.0)
    # One request at a time: 100 ms prefill plus the 780 ms the 15 steps take.
    assert model.residence_s(1, 256, 16, 0.0) == pytest.approx(0.88)
    assert model.service_rate(1.0, 256, 16) == pytest.approx(1 / 0.88)


def test_ais_model_without_static_latency_is_refused(monkeypatch):
    model = _ais_model(None, None, mode="fpm_regression")
    monkeypatch.setattr(BEST_AVAILABLE, lambda config: model)
    with pytest.raises(ValueError, match="not fpm_regression: .*no data"):
        AISCapacityModel({"worker_type": "aggregated"}).prefill_ms(256)


class _LinearCapacityModel(CapacityModel):
    """Deterministic engine: 0.03 ms per prefill token, 5 ms decode steps.

    At ISL 8000 / OSL 40 one saturated worker sustains ~4 req/s, so the
    5.4 rps scenarios below need two workers.
    """

    def prefill_ms(self, isl: float) -> float:
        return 0.03 * isl

    def decode_step_ms(self, concurrency: float, isl: float, osl: float) -> float:
        return 5.0 + 0.1 * concurrency


def test_service_rate_is_bounded_by_compute_and_kv():
    model = _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS)
    # Short outputs: prefill-bound. 8000-token prefill = 240 ms -> < 4.17 req/s.
    short = model.service_rate(load_per_worker=5.0, isl=8000, osl=1)
    assert 3.0 < short < 4.17
    # Long outputs: KV-bound. cap = 0.9*478720/(4000+4000) = 53.9 concurrent.
    long_ = model.service_rate(load_per_worker=5.0, isl=4000, osl=4000)
    cap = model.kv_concurrency_cap(4000, 4000)
    assert cap == pytest.approx(0.9 * MAX_KV_TOKENS / 8000)
    assert long_ <= cap / model.residence_s(cap, 4000, 4000, 0.0) + 1e-9
    assert long_ < short
    # Capacity is a saturation property: it must not depend on the offered load.
    assert model.service_rate(0.1, 4000, 4000) == pytest.approx(long_)


def test_bias_moves_toward_measured_capacity_and_is_clamped():
    model = _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS)
    base = model.service_rate(2.0, 4000, 200)
    model.observe_saturated(
        measured_rate_per_worker=base / 2,
        load_per_worker=2.0,
        isl=4000,
        osl=200,
        alpha=1.0,
    )
    assert model.bias == pytest.approx(0.5)
    assert model.service_rate(2.0, 4000, 200) == pytest.approx(base / 2)
    model.observe_saturated(
        measured_rate_per_worker=base * 100,
        load_per_worker=2.0,
        isl=4000,
        osl=200,
        alpha=1.0,
    )
    assert model.bias == pytest.approx(4.0)
    model.observe_saturated(
        measured_rate_per_worker=0.0, load_per_worker=2.0, isl=4000, osl=200
    )
    assert model.bias == pytest.approx(4.0)  # non-positive samples are ignored


def _tick(
    at_s: float,
    *,
    rps: float,
    isl: float,
    osl: float,
    queue: int,
    ready: int,
    expected: int,
):
    fpm = pytest.importorskip("dynamo.planner.forward_pass_metrics")
    counts = dynamo_types.WorkerCounts(
        ready_num_decode=ready,
        expected_num_decode=expected,
        decode_scaling_in_progress=expected != ready,
    )
    traffic = dynamo_types.TrafficObservation(
        duration_s=5.0, num_req=rps * 5.0, isl=isl, osl=osl, kv_hit_rate=0.0
    )
    metrics = fpm.ForwardPassMetrics(
        worker_id="0",
        queued_requests=fpm.QueuedRequestMetrics(num_prefill_requests=queue),
    )
    observations = dynamo_types.FpmObservations(decode={("0", 0): metrics})
    tick = dynamo_types.ScheduledTick(
        at_s=at_s,
        need_worker_states=True,
        need_worker_fpm=True,
        need_traffic_metrics=True,
    )
    return tick, dynamo_types.TickInput(
        now_s=at_s, traffic=traffic, worker_counts=counts, fpm_observations=observations
    )


def _mpc(model: CapacityModel, free_changes: bool = True, **kwargs) -> MPCAutoscaler:
    """A controller for a test; ``free_changes`` drops the price of a fleet change."""
    defaults = {
        "mode": "agg",
        "slo_ttft_ms": 2000.0,
        "slo_itl_ms": 50.0,
        "poll_interval_s": 5.0,
        "min_replicas": 1,
        "max_replicas": 8,
    }
    defaults.update(kwargs)
    mpc = MPCAutoscaler(capacity_model=model, **defaults)
    if free_changes:
        mpc._scale_up_price = mpc._scale_down_price = 0.0
    return mpc


@pytest.mark.parametrize("mode,p,d", [("agg", 0, 2), ("disagg", 2, 1)])
def test_mpc_uses_measured_goodput_per_resident_gpu_second(mode, p, d):
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS),
        mode=mode,
        cold_start_s=0,
        gpus_per_worker=8,
        prefill_gpus_per_worker=4,
    )
    slo = {"ttft_ms": 2000.0, "itl_ms": 50.0, "e2e_ms": None}
    mpc.on_telemetry(sample(p=p, d=d, slo=slo))
    mpc.on_telemetry(
        sample(
            5,
            p=p,
            d=d,
            slo=slo,
            terminal=100,
            completed=90,
            good=20,
            gpu_seconds=120,
            draining_d=1,
        )
    )
    mpc._observe_outcomes(5, (p, d))
    if mode == "agg":
        mpc._update_rho(100, 0)
    else:
        mpc._update_rho_disagg(100, (0, 0))
    assert mpc._rho == pytest.approx(20 / 120)
    assert mpc._observed_outcomes["good_rate"] == 0.2


@pytest.mark.parametrize("poll_interval_s", [5, 10, 15])
def test_goodness_curves_use_every_sample_between_decisions(poll_interval_s):
    """Twelve samples of eight requests on a steady fleet: all 96 are learned from."""
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS),
        poll_interval_s=float(poll_interval_s),
        cold_start_s=0,
    )
    slo = {"ttft_ms": 2000.0, "itl_ms": 50.0, "e2e_ms": None}
    for at in range(0, 61, 5):
        pairs = [(100.0, 10.0)] * 8 if at else ()
        done = 8 * (at // 5)
        mpc.on_telemetry(
            sample(
                at,
                p=0,
                d=1,
                slo=slo,
                pairs=pairs,
                terminal=done,
                completed=done,
                good=done,
                gpu_seconds=at,
            )
        )
        if at % poll_interval_s == 0:
            tick, tick_input = _tick(
                float(at), rps=1.0, isl=500, osl=40, queue=0, ready=1, expected=1
            )
            assert asyncio.run(mpc.tick(tick, tick_input)).scale_to.num_decode == 1
    assert mpc._learned_requests == 96
    # Counts fade with a half-life of fifteen minutes; a minute costs little.
    for curve in (mpc._good_ttft, mpc._good_itl):
        assert 90 < curve.observed <= 96
    assert not mpc._unread_samples


def test_match_factory_passes_the_scorers_short_output_policy():
    entry = SimAutoscalerConfig(
        name="mpc",
        type="mpc",
        config={"forward_model": {"type": "roofline"}},
        start=ReplicaCounts(prefill=0, decode=2),
    )
    factory = _build_sim_factory(
        entry, topology="agg", short_output_itl="fail", feasible_targets=((0, 2),)
    )
    engine = factory(None, None)
    assert engine._feedback.short_output_itl == "fail"
    assert engine._short_output_itl == "fail"
    assert engine._fleet_targets == ((0, 2),)


def test_mpc_does_not_collapse_to_one_replica_under_sustained_load():
    """Keep a sustainable fleet after the backlog clears.

    Constant 5.4 rps at ISL 8000 needs at least two workers under the linear
    engine (one saturated worker sustains ~4 req/s). After the fleet has drained the
    queue, MPC must keep at least the minimum stable fleet.
    """
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS))
    decisions = []
    # Backlog phase on one worker, fleet ramps.
    for i in range(6):
        tick, tick_input = _tick(
            5.0 * i,
            rps=5.4,
            isl=8000,
            osl=40,
            queue=20 + 5 * i,
            ready=1,
            expected=max(1, decisions[-1] if decisions else 1),
        )
        decisions.append(asyncio.run(mpc.tick(tick, tick_input)).scale_to.num_decode)
    assert max(decisions) >= 2
    # Drained phase: the whole fleet is ready and the queue is empty.
    fleet = decisions[-1]
    drained = []
    for i in range(6, 14):
        tick, tick_input = _tick(
            5.0 * i, rps=5.4, isl=8000, osl=40, queue=0, ready=fleet, expected=fleet
        )
        fleet = asyncio.run(mpc.tick(tick, tick_input)).scale_to.num_decode
        drained.append(fleet)
    assert min(drained) >= 2, drained


@pytest.mark.parametrize("mode", ["disagg", "agg"])
def test_mpc_decisions_stay_within_bounds(mode: str):
    mpc = _mpc(
        RooflineCapacityModel(max_kv_tokens=MAX_KV_TOKENS),
        mode=mode,
        min_replicas=2,
        max_replicas=3,
    )
    initial = mpc.initial_tick(0.0)
    assert initial.need_traffic_metrics is True
    for i in range(3):
        tick, tick_input = _tick(
            5.0 * i, rps=3.0, isl=2000, osl=100, queue=10, ready=2, expected=2
        )
        decision = asyncio.run(mpc.tick(tick, tick_input)).scale_to
        assert 2 <= decision.num_decode <= 3
        if mode == "disagg":
            assert 2 <= decision.num_prefill <= 3
        else:
            assert decision.num_prefill is None
    assert mpc.supports_ais_bootstrap is False


@pytest.mark.skipif(
    os.environ.get("ARENA_AIS_TESTS") != "1",
    reason="set ARENA_AIS_TESTS=1 to validate against the AIS perf database",
)
@pytest.mark.parametrize(
    "isl,osl,rps,observed",
    [
        (8300, 39, 5.4, 4.0),  # prefill-bound
        (8190, 39, 5.0, 3.6),
        (4478, 1676, 1.7, 1.4),  # capacity-model regression input
        (4413, 1685, 1.4, 1.4),  # capacity-model regression input
    ],
)
def test_ais_capacity_matches_observed_saturated_rates(
    isl, osl, rps, observed, monkeypatch
):
    """Per-worker rates measured in saturated windows of aggregated replays."""
    # The rates were measured with vLLM 0.24.0, which the simulator still ships
    # data for but answers for only on request.
    monkeypatch.setenv("AIC_ALLOW_UNLISTED_VERSIONS", "1")
    model = AISCapacityModel(
        config={
            "model": "openai/gpt-oss-120b",
            "system": "h200_sxm",
            "backend": "vllm",
            "backend_version": "0.24.0",
            "tp": 1,
            "moe_tp_size": 1,
            "moe_ep_size": 1,
            "attention_dp": 1,
            "worker_type": "aggregated",
            "estimation_mode": "auto",
            "fallback_policy": "deny",
        },
        max_kv_tokens=MAX_KV_TOKENS,
    )
    mu = model.service_rate(rps, isl, osl)
    assert mu == pytest.approx(observed, rel=0.35)


# --------------------------------------------------------------------------- #
# order book / actuation lag
# --------------------------------------------------------------------------- #


def test_order_book_delays_new_capacity_and_cancels_pending_first():
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), cold_start_s=30.0)
    book = mpc._book_d  # aggregated serving keeps its one pool in the decode book
    book.reconcile(100.0, ready=1, expected=1)
    assert mpc._plan_steps == 6 + 5  # ceil(30/5) + horizon
    # Ordering 3 more now: active stays 1 for the six lag steps, then 4.
    schedule = mpc._book_d.schedule(4)
    assert schedule[:6] == [1] * 6 and schedule[6:] == [4] * 5
    mpc._book_d.book(100.0, 4)
    assert mpc._book_d.pending == 3
    # Next tick the harness reports 3 starting workers: the book agrees.
    mpc._book_d.reconcile(105.0, ready=1, expected=4)
    assert mpc._book_d.pending == 3
    # A scale-down to 2 cancels two pending orders, keeps the ready worker.
    schedule = mpc._book_d.schedule(2)
    assert (
        schedule[:5] == [1] * 5 and schedule[5:] == [2] * 6
    )  # the kept order lands at t=130
    mpc._book_d.book(105.0, 2)
    assert mpc._book_d.pending == 1
    # When the harness reports them ready, the book empties.
    mpc._book_d.reconcile(135.0, ready=2, expected=2)
    assert mpc._book_d.pending == 0


def test_reconcile_books_unknown_starting_workers_and_retires_ready_ones():
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), cold_start_s=30.0)
    mpc._book_d.reconcile(10.0, ready=1, expected=3)  # started by someone else
    assert mpc._book_d.pending == 2 and mpc._book_d.orders[0][0] == pytest.approx(40.0)
    mpc._book_d.reconcile(45.0, ready=2, expected=3)  # one came up
    assert mpc._book_d.pending == 1


def test_late_worker_is_not_counted_as_serving_until_reported_ready():
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), cold_start_s=30.0)
    mpc._book_d.reconcile(100.0, ready=1, expected=1)
    mpc._book_d.book(100.0, 2)  # booked for t=130
    # Due at this tick: it serves from the first step.
    mpc._book_d.reconcile(130.0, ready=1, expected=2)
    assert mpc._book_d.schedule(2)[:2] == [2, 2]
    # Five seconds late and still starting: only the ready worker serves now.
    mpc._book_d.reconcile(135.0, ready=1, expected=2)
    assert mpc._book_d.pending == 1
    assert mpc._book_d.schedule(2)[:3] == [1, 2, 2]
    # Still starting a tick later: the current step again has one worker.
    mpc._book_d.reconcile(140.0, ready=1, expected=2)
    assert mpc._book_d.schedule(2)[:3] == [1, 2, 2]
    # Reported ready: the order retires and both workers serve.
    mpc._book_d.reconcile(145.0, ready=2, expected=2)
    assert mpc._book_d.pending == 0
    assert mpc._book_d.schedule(2)[0] == 2


def test_late_worker_rule_applies_to_each_disaggregated_pool():
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS),
        mode="disagg",
        cold_start_s=30.0,
    )
    book = mpc._book_p
    book.reconcile(100.0, 1, 1)
    book.book(100.0, 3)  # two prefill workers booked for t=130
    book.reconcile(130.0, 1, 3)
    assert book.schedule(3)[:2] == [3, 3]
    book.reconcile(135.0, 1, 3)
    assert book.pending == 2
    assert book.schedule(3)[:3] == [1, 3, 3]
    # One came up, one is still late.
    book.reconcile(140.0, 2, 3)
    assert book.pending == 1
    assert book.schedule(3)[:3] == [2, 3, 3]


def test_plan_serves_nothing_while_no_worker_is_ready():
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), cold_start_s=30.0)
    mpc._isl_now, mpc._osl_ema = 500.0, 40.0
    mpc._book_d.reconcile(0.0, ready=0, expected=1)  # the only worker is starting
    assert mpc._book_d.pending == 1
    schedule = mpc._book_d.schedule(1)
    assert schedule[:6] == [0] * 6 and schedule[6:] == [1] * 5
    plan = mpc._queue_plan([2.0] * mpc._plan_steps, 0, 1)
    # Nothing completes before the worker is due; arrivals accumulate.
    assert [step[2] for step in plan[:6]] == [0] * 6
    assert plan[5][0] == pytest.approx(2.0 * 30.0)
    assert plan[6][2] > 0
    # The model-based efficiency estimate sees no completions either.
    mpc._update_rho(2.0, 0)
    assert mpc._good_ema == 0


def test_disaggregated_plan_serves_nothing_while_a_pool_has_no_ready_worker():
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS),
        mode="disagg",
        cold_start_s=30.0,
    )
    mpc._isl_now, mpc._osl_ema = 500.0, 40.0
    mpc._book_p.reconcile(0.0, 1, 1)
    mpc._book_d.reconcile(0.0, 0, 1)  # the only decode worker is starting
    assert mpc._book_d.schedule(1)[:7] == [0] * 6 + [1]
    steps = mpc._plan_steps
    plan = mpc._plan_disagg([2.0] * steps, (0, 0), 1, 1)
    assert [step[2] for step in plan[:6]] == [0] * 6
    assert plan[6][2] > 0
    mpc._update_rho_disagg(2.0, (0, 0))
    assert mpc._good_ema == 0


def test_queue_spike_floor_does_not_wind_up_while_orders_are_in_flight():
    """Pending workers must not cause a new replica order every tick.

    One worker at 5.4 rps / ISL 8000 builds a backlog. After the first
    scale-up is booked, the floor stays at the in-flight fleet as long as that
    fleet clears the backlog within the plan.
    """
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), cold_start_s=30.0)
    tick, tick_input = _tick(
        0.0, rps=5.4, isl=8000, osl=40, queue=20, ready=1, expected=1
    )
    first = asyncio.run(mpc.tick(tick, tick_input)).scale_to.num_decode
    assert first >= 2
    targets = []
    for i in range(1, 6):  # the cold start: workers starting, backlog persists
        tick, tick_input = _tick(
            5.0 * i,
            rps=5.4,
            isl=8000,
            osl=40,
            queue=20 + 4 * i,
            ready=1,
            expected=first,
        )
        targets.append(asyncio.run(mpc.tick(tick, tick_input)).scale_to.num_decode)
    assert max(targets) <= first + 1, targets


def test_queue_spike_floor_holds_in_flight_orders_that_clear_the_backlog():
    """A pending order that clears the backlog must not be cancelled next tick."""
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), cold_start_s=30.0)
    tick, tick_input = _tick(
        0.0, rps=5.4, isl=8000, osl=40, queue=20, ready=1, expected=1
    )
    first = asyncio.run(mpc.tick(tick, tick_input)).scale_to.num_decode
    assert first >= 2
    tick, tick_input = _tick(
        5.0, rps=5.4, isl=8000, osl=40, queue=12, ready=1, expected=first
    )
    second = asyncio.run(mpc.tick(tick, tick_input)).scale_to.num_decode
    assert second >= first, (first, second)
    assert mpc._book_d.pending >= first - 1


# --------------------------------------------------------------------------- #
# scale-down rule
# --------------------------------------------------------------------------- #


def test_scale_down_waits_one_cold_start_and_needs_no_pending_orders():
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS))
    mpc._learned_requests = mpc._warm_up_requests
    fleet = 4
    decisions = []
    for i in range(12):
        tick, tick_input = _tick(
            5.0 * i, rps=0.2, isl=500, osl=40, queue=0, ready=fleet, expected=fleet
        )
        fleet = asyncio.run(mpc.tick(tick, tick_input)).scale_to.num_decode
        decisions.append(fleet)
    # Held for the six lag ticks, then allowed to shrink.
    assert decisions[:5] == [4] * 5, decisions
    assert decisions[-1] == 1, decisions


def test_scale_down_is_blocked_while_orders_are_pending():
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), cold_start_s=30.0)
    mpc._book_d.downsize_ticks = 100  # would otherwise be eligible
    tick, tick_input = _tick(
        0.0, rps=0.2, isl=500, osl=40, queue=0, ready=2, expected=4
    )  # two starting
    decision = asyncio.run(mpc.tick(tick, tick_input)).scale_to.num_decode
    assert decision == 4
    assert mpc._book_d.downsize_ticks == 0


def test_upper_forecast_exceeds_mean_forecast():
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS))
    for _ in range(12):
        mpc._forecaster.update(1.5 * 5.0, 5.0)
    mean, hi = mpc._forecaster.forecast(mpc._plan_steps, 5.0)
    assert mean[0] == pytest.approx(1.5)
    assert all(h > m for m, h in zip(mean, hi))


# --------------------------------------------------------------------------- #
# goodput-per-GPU objective
# --------------------------------------------------------------------------- #


def test_good_fraction_is_about_half_at_each_slo_and_one_well_inside():
    """Before any outcome is seen: the two shares, each a half at its objective."""
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS))
    assert mpc._good_fraction(2000.0, 50.0) == pytest.approx(0.25, abs=0.05)
    assert mpc._good_fraction(200.0, 10.0) > 0.9
    assert mpc._good_fraction(6000.0, 10.0) < 0.01


def test_itl_under_saturation_is_prefill_plus_decode_step():
    model = _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS)
    c = model.saturated_concurrency(8000, 40)
    assert model.itl_ms(1.0, 8000, 40, saturated=True) == pytest.approx(
        0.03 * 8000 + 5.0 + 0.1 * c
    )
    assert model.itl_ms(0.1, 8000, 40) < 50.0  # light load: processor-sharing form


def test_rho_tracks_goodput_per_gpu_second():
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS))
    # 2 rps served well on one worker: 10 requests per 5 s over 5 GPU-seconds,
    # nearly all of them expected good -> rho just below 2.0
    tick, tick_input = _tick(
        0.0, rps=2.0, isl=500, osl=40, queue=0, ready=1, expected=1
    )
    asyncio.run(mpc.tick(tick, tick_input))
    assert 1.8 < mpc._rho <= 2.0


def test_ratio_objective_prefers_one_saturated_replica_over_two_idle_ones():
    """With one worker inside both SLOs, a second GPU only lowers the ratio."""
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS))
    mpc._book_d.reconcile(0.0, ready=1, expected=1)
    mpc._current_replicas = 1
    mpc._isl_now, mpc._osl_ema, mpc._rho = 500.0, 40.0, 1.0
    forecast = [2.0] * mpc._plan_steps
    assert mpc._evaluate_candidate(1, forecast, 0) < mpc._evaluate_candidate(
        2, forecast, 0
    )


# --------------------------------------------------------------------------- #
# arrival forecaster
# --------------------------------------------------------------------------- #


def _feed(f: _ArrivalForecaster, rates, dt=5.0):
    for r in rates:
        f.update(r * dt, dt)


def test_forecaster_level_is_flat_on_constant_traffic_with_noise():
    f = _ArrivalForecaster(bin_s=15.0, tau_s=60.0, trend_window_s=120.0, plan_s=55.0)
    _feed(f, [1.4, 1.6, 1.5, 1.7, 1.3, 1.5] * 6)  # 3 min of jittery 1.5 rps
    mean, hi = f.forecast(11, 5.0)
    assert mean[0] == pytest.approx(1.5, abs=0.1)
    assert mean[-1] == pytest.approx(mean[0])  # no significant trend on flat data
    assert hi[0] - mean[0] == pytest.approx(
        0.84 * (1.5 * (0.25 / (1.75 * 15.0) + 1 / 55.0)) ** 0.5, rel=0.1
    )


def test_forecaster_snaps_to_a_step_within_one_bin():
    f = _ArrivalForecaster(bin_s=15.0, tau_s=60.0)
    _feed(f, [1.0] * 12)  # one minute at 1 rps
    _feed(f, [6.0] * 3)  # one 15 s bin at 6 rps: 90 arrivals vs 15 expected
    assert f.level == pytest.approx(6.0)


def test_forecaster_uses_a_trend_only_when_significant():
    f = _ArrivalForecaster(bin_s=15.0, tau_s=60.0, trend_window_s=120.0)
    _feed(f, [1.0 + 0.1 * i for i in range(24)])  # clean ramp, 2 min
    mean, _ = f.forecast(11, 5.0)
    assert mean[-1] > mean[0]
    g = _ArrivalForecaster(bin_s=15.0, tau_s=60.0, trend_window_s=120.0)
    _feed(g, [2.0, 2.2, 1.8, 2.1, 1.9, 2.0] * 4)
    mean, _ = g.forecast(11, 5.0)
    assert mean[-1] == pytest.approx(mean[0])


# --------------------------------------------------------------------------- #
# disaggregated pools
# --------------------------------------------------------------------------- #


def _disagg_tick(
    at_s,
    *,
    rps,
    isl,
    osl,
    q_prefill,
    q_decode,
    ready_p,
    exp_p,
    ready_d,
    exp_d,
    running_p=0,
    running_d=0,
    pass_ms_d=0.0,
    prefilling_d=0,
):
    fpm = pytest.importorskip("dynamo.planner.forward_pass_metrics")
    counts = dynamo_types.WorkerCounts(
        ready_num_prefill=ready_p,
        expected_num_prefill=exp_p,
        ready_num_decode=ready_d,
        expected_num_decode=exp_d,
    )
    traffic = dynamo_types.TrafficObservation(
        duration_s=5.0, num_req=rps * 5.0, isl=isl, osl=osl, kv_hit_rate=0.0
    )
    pm = fpm.ForwardPassMetrics(
        worker_id="p0",
        scheduled_requests=fpm.ScheduledRequestMetrics(num_prefill_requests=running_p),
        queued_requests=fpm.QueuedRequestMetrics(num_prefill_requests=q_prefill),
    )
    dm = fpm.ForwardPassMetrics(
        worker_id="d0",
        wall_time=pass_ms_d / 1000.0,
        scheduled_requests=fpm.ScheduledRequestMetrics(
            num_prefill_requests=prefilling_d, num_decode_requests=running_d
        ),
        queued_requests=fpm.QueuedRequestMetrics(num_decode_requests=q_decode),
    )
    obs = dynamo_types.FpmObservations(prefill={("p0", 0): pm}, decode={("d0", 0): dm})
    tick = dynamo_types.ScheduledTick(
        at_s=at_s,
        need_worker_states=True,
        need_worker_fpm=True,
        need_traffic_metrics=True,
    )
    return tick, dynamo_types.TickInput(
        now_s=at_s, traffic=traffic, worker_counts=counts, fpm_observations=obs
    )


def test_disagg_pool_capacities_follow_their_binding_resources():
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS),
        mode="disagg",
        kv_transfer_gbps=100.0,
        kv_bytes_per_token=131072,
    )
    mpc._isl_now, mpc._osl_ema = 4500.0, 1680.0
    # prefill: 135 ms prefill + 47 ms transfer -> ~5.5 req/s per prefill worker
    assert mpc._kv_transfer_ms() == pytest.approx(
        4500 * 131072 * 8 / 100e9 * 1000, rel=1e-6
    )
    assert mpc._mu_prefill() == pytest.approx(
        1000 / (135 + mpc._kv_transfer_ms()), rel=1e-6
    )
    # decode: c_sat / ((osl - 1) * T_d(c_sat)) -- KV-bound, far below prefill capacity here
    c = mpc._capacity.saturated_concurrency(4500, 1680)
    assert mpc._mu_decode() == pytest.approx(
        c / (1679 * (5 + 0.1 * c) / 1000), rel=1e-6
    )
    assert mpc._mu_decode() < mpc._mu_prefill()


def _saturated_interval(mpc, *, first, second, rps):
    """Two ticks five seconds apart; ``rps`` arrives between them."""
    shape = {"isl": 4500, "osl": 1680, "ready_p": 2, "exp_p": 2, "ready_d": 2}
    shape["exp_d"] = 2
    asyncio.run(mpc.tick(*_disagg_tick(0.0, rps=1.0, **shape, **first)))
    asyncio.run(mpc.tick(*_disagg_tick(5.0, rps=rps, **{**shape, **second})))


def test_disagg_prefill_learns_its_capacity_from_a_saturated_interval():
    """A prefill pool with a standing queue that delivers half its modelled rate."""
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), mode="disagg", cold_start_s=0
    )
    mpc._isl_now, mpc._osl_ema = 4500.0, 1680.0
    modelled = (mpc._mu_prefill(), mpc._mu_decode())
    # A backlog: more than the arrivals of one interval are waiting.
    state = {"q_prefill": 80, "q_decode": 0}
    assert state["q_prefill"] > 5 * modelled[0]
    # Nothing accumulates, so what arrives is what the two workers deliver.
    _saturated_interval(mpc, first=state, second=state, rps=modelled[0])
    learned = 0.9 + 0.1 * 0.5  # a tenth of the way from 1 to the measured half
    assert mpc._pool_bias == [pytest.approx(learned), 1.0]
    assert mpc._mu_prefill() == pytest.approx(learned * modelled[0])
    assert mpc._mu_decode() == pytest.approx(modelled[1])


def test_disagg_pool_throughput_counts_what_stays_in_the_pool():
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), mode="disagg", cold_start_s=0
    )
    mpc._isl_now, mpc._osl_ema = 4500.0, 1680.0
    modelled = mpc._mu_prefill()
    # 2 x modelled x 5 s arrive; the prefill queue and running set grow by
    # 5 x modelled, so the two workers delivered 5 x modelled: half their rate.
    grown = round(5 * modelled)
    _saturated_interval(
        mpc,
        first={"q_prefill": 80, "q_decode": 0, "running_p": 2},
        second={"q_prefill": 80 + grown - 1, "q_decode": 0, "running_p": 3},
        rps=modelled + grown / 5,
    )
    assert mpc._pool_bias == [pytest.approx(0.95), 1.0]


@pytest.mark.parametrize(
    "fault", ["queue_empties", "fleet_changes", "nothing_leaves", "decode_backs_up"]
)
def test_disagg_prefill_correction_needs_a_steady_saturated_pool(fault):
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), mode="disagg", cold_start_s=0
    )
    first = {"q_prefill": 20, "q_decode": 0}
    second = dict(first)
    rps = 1.0
    if fault == "queue_empties":
        second["q_prefill"] = 6
    if fault == "fleet_changes":
        second.update(ready_p=3, exp_p=3)
    if fault == "nothing_leaves":
        rps = 0.0
    if fault == "decode_backs_up":
        # Prefill that cannot hand its requests over is not at its capacity.
        second["q_decode"] = 20
    _saturated_interval(mpc, first=first, second=second, rps=rps)
    assert mpc._pool_bias == [1.0, 1.0]


def _decode_pass_tick(at_s=0.0, **decode_rank):
    """One decision with no queue anywhere; the decode rank reports ``decode_rank``."""
    shape = {"rps": 1.0, "isl": 4500, "osl": 1680, "q_prefill": 0, "q_decode": 0}
    shape.update(ready_p=2, exp_p=2, ready_d=2, exp_d=2)
    return _disagg_tick(at_s, **shape, **decode_rank)


def test_disagg_decode_learns_its_step_time_from_a_forward_pass():
    """A decode rank whose pass of 8 requests takes 1.25 times the modelled step."""
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), mode="disagg", cold_start_s=0
    )
    mpc._isl_now, mpc._osl_ema = 4500.0, 1680.0
    modelled = (mpc._mu_prefill(), mpc._mu_decode(), mpc._decode_itl_ms(2.0))
    step_ms = 5.0 + 0.1 * 8
    asyncio.run(mpc.tick(*_decode_pass_tick(running_d=8, pass_ms_d=1.25 * step_ms)))
    learned = 0.9 + 0.1 / 1.25  # a tenth of the way from 1 to the measured 0.8
    assert mpc._pool_bias == [1.0, pytest.approx(learned)]
    assert mpc._decode_step_ms(8, 4500, 1680) == pytest.approx(step_ms / learned)
    assert mpc._mu_decode() == pytest.approx(learned * modelled[1])
    # A slower step also raises the concurrency the same load settles at.
    assert mpc._decode_itl_ms(2.0) > modelled[2] / learned
    assert mpc._mu_prefill() == pytest.approx(modelled[0])


@pytest.mark.parametrize(
    "decode_rank",
    [
        {"running_d": 8, "pass_ms_d": 0.0},
        {"running_d": 0, "pass_ms_d": 7.25},
        {"running_d": 8, "pass_ms_d": 7.25, "prefilling_d": 1},
    ],
    ids=["idle_heartbeat", "no_decode_request", "pass_also_prefills"],
)
def test_disagg_decode_correction_needs_a_decode_only_pass(decode_rank):
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), mode="disagg", cold_start_s=0
    )
    asyncio.run(mpc.tick(*_decode_pass_tick(**decode_rank)))
    assert mpc._pool_bias == [1.0, 1.0]


def test_disagg_decode_correction_counts_a_forward_pass_once():
    """The replay keeps a rank's latest frame until the rank reports again."""
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), mode="disagg", cold_start_s=0
    )
    mpc._isl_now, mpc._osl_ema = 4500.0, 1680.0
    rank = {"running_d": 8, "pass_ms_d": 1.25 * (5.0 + 0.1 * 8)}
    _, first = _decode_pass_tick(**rank)
    asyncio.run(mpc.tick(*_decode_pass_tick(**rank)[:1], first))
    once = 0.9 + 0.1 / 1.25
    assert mpc._pool_bias == [1.0, pytest.approx(once)]
    # The rank reports nothing new: the next decision sees the same frame.
    tick, later = _decode_pass_tick(5.0, **rank)
    later.fpm_observations = first.fpm_observations
    asyncio.run(mpc.tick(tick, later))
    assert mpc._pool_bias == [1.0, pytest.approx(once)]
    # A new frame counts, also when it measures what the last one did.
    asyncio.run(mpc.tick(*_decode_pass_tick(10.0, **rank)))
    assert mpc._pool_bias == [1.0, pytest.approx(0.9 * once + 0.1 / 1.25)]


@pytest.mark.parametrize("mode", ["agg", "disagg"])
def test_latency_anchor_skips_a_prediction_made_while_a_worker_starts(mode):
    """Latencies are modelled for the ready workers.

    A sample taken once a starting worker is ready is served by a larger
    fleet than the prediction before it was modelled for.
    """
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), mode=mode, cold_start_s=5.0
    )
    slo = {"ttft_ms": 2000.0, "itl_ms": 50.0, "e2e_ms": None}
    prefill = 0 if mode == "agg" else 1

    def decide(at, *, ready, expected):
        pairs = [(100.0, 10.0)] * 8 if at else ()
        mpc.on_telemetry(
            sample(
                at,
                p=prefill,
                d=ready,
                starting_d=expected - ready,
                slo=slo,
                pairs=pairs,
            )
        )
        if mode == "agg":
            step = _tick(
                float(at),
                rps=1.0,
                isl=500,
                osl=40,
                queue=0,
                ready=ready,
                expected=expected,
            )
        else:
            step = _disagg_tick(
                float(at),
                rps=1.0,
                isl=500,
                osl=40,
                q_prefill=0,
                q_decode=0,
                ready_p=1,
                exp_p=1,
                ready_d=ready,
                exp_d=expected,
            )
        asyncio.run(mpc.tick(*step))
        return list(mpc._anchor)

    unmoved = [0.0, 0.0]
    assert decide(0, ready=1, expected=1) == unmoved
    # A second worker is starting: this prediction is modelled for one worker.
    assert decide(5, ready=1, expected=2) == unmoved
    # It is ready now, and the sample has two active workers and none starting.
    assert decide(10, ready=2, expected=2) == unmoved
    # The prediction of that decision is modelled for both: the measured
    # latencies of the sample now correct the modelled ones.
    assert decide(15, ready=2, expected=2) != unmoved


def test_disagg_sizes_pools_independently_on_a_prefill_backlog():
    """A prefill-only backlog with idle decode must grow the prefill pool, not both."""
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), mode="disagg")
    # Short outputs: decode is cheap (one worker sustains hundreds of req/s), prefill of 8000
    # tokens is the bottleneck at ~4 req/s per worker.
    tick, ti = _disagg_tick(
        0.0,
        rps=8.0,
        isl=8000,
        osl=8,
        q_prefill=30,
        q_decode=0,
        ready_p=1,
        exp_p=1,
        ready_d=1,
        exp_d=1,
    )
    d = asyncio.run(mpc.tick(tick, ti)).scale_to
    assert d.num_prefill >= 2
    assert d.num_decode == 1, (d.num_prefill, d.num_decode)


def test_disagg_plan_drains_each_stage_at_its_own_capacity():
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), mode="disagg", cold_start_s=0
    )
    mpc._isl_now, mpc._osl_ema = 8000.0, 8.0
    mpc._book_p.reconcile(0.0, 1, 1)
    mpc._book_d.reconcile(0.0, 1, 1)
    mu_p, mu_d = mpc._mu_prefill(), mpc._mu_decode()
    assert mu_p < 5 < 100 < mu_d
    idle = [0.0] * mpc._plan_steps
    # 200 requests waiting at decode: the decode worker clears them at once.
    at_decode = mpc._plan_disagg(idle, (0, 200), 1, 1)
    assert at_decode[0][0] == 0 and at_decode[0][2] == 200
    # The same backlog in front of prefill drains at the prefill rate.
    at_prefill = mpc._plan_disagg(idle, (200, 0), 1, 1)
    assert at_prefill[0][0] == pytest.approx(200 - 5 * mu_p)
    assert at_prefill[-1][0] > 50
    # Each wait is charged at its own stage's capacity.
    first_token_ms = mpc._disagg_first_token_ms(0.0, 1, 1)
    assert first_token_ms > mpc._prefill_ms() + mpc._kv_transfer_ms()
    assert at_prefill[0][1] == pytest.approx(200 / mu_p * 1000 + first_token_ms)
    assert at_decode[0][1] == pytest.approx(200 / mu_d * 1000 + first_token_ms)


def test_disagg_does_not_add_prefill_workers_for_a_decode_backlog():
    """Work waiting at decode has been prefilled: only decode capacity clears it."""
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), mode="disagg", cold_start_s=0
    )
    tick, ti = _disagg_tick(
        0.0,
        rps=1.0,
        isl=8000,
        osl=8,
        q_prefill=0,
        q_decode=200,
        ready_p=1,
        exp_p=1,
        ready_d=1,
        exp_d=1,
    )
    d = asyncio.run(mpc.tick(tick, ti)).scale_to
    # One prefill worker handles ~4 req/s, far above the 1 req/s arriving.
    assert (d.num_prefill, d.num_decode) == (1, 1)


def test_disagg_scale_down_needs_the_cold_start_hold_per_pool():
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), mode="disagg")
    mpc._learned_requests = mpc._warm_up_requests
    fleet_p, fleet_d = 4, 4
    seen = []
    for i in range(12):
        tick, ti = _disagg_tick(
            5.0 * i,
            rps=0.2,
            isl=500,
            osl=40,
            q_prefill=0,
            q_decode=0,
            ready_p=fleet_p,
            exp_p=fleet_p,
            ready_d=fleet_d,
            exp_d=fleet_d,
        )
        d = asyncio.run(mpc.tick(tick, ti)).scale_to
        fleet_p, fleet_d = d.num_prefill, d.num_decode
        seen.append((fleet_p, fleet_d))
    assert seen[:5] == [(4, 4)] * 5, seen
    assert seen[-1] == (1, 1), seen


@pytest.mark.parametrize(
    "budget,p_cost,d_cost",
    [(12, 4, 8), (16, 8, 8), (80, 4, 8), (112, 4, 8), (128, 8, 8)],
)
def test_overload_uses_each_runs_budget_and_binding_pool(budget, p_cost, d_cost):
    targets = WorkerLimits(2, 16).targets(
        topology="disagg", gpu_budget=budget, prefill_gpus=p_cost, decode_gpus=d_cost
    )
    mpc = _mpc(
        _LinearCapacityModel(),
        mode="disagg",
        max_replicas=15,
        cold_start_s=0,
        feasible_targets=targets,
        prefill_gpus_per_worker=p_cost,
        gpus_per_worker=d_cost,
    )
    tick, inputs = _disagg_tick(
        5,
        rps=70,
        isl=8000,
        osl=8,
        q_prefill=1000,
        q_decode=0,
        ready_p=1,
        exp_p=1,
        ready_d=1,
        exp_d=1,
    )
    decision = asyncio.run(mpc.tick(tick, inputs)).scale_to
    pair = decision.num_prefill, decision.num_decode
    assert pair in targets
    assert pair == (min(15, (budget - d_cost) // p_cost), 1)
    assert pair[0] * p_cost + pair[1] * d_cost <= budget


def test_overload_reallocates_expensive_decode_workers_within_case_budget():
    targets = WorkerLimits(2, 16).targets(
        topology="disagg", gpu_budget=80, prefill_gpus=4, decode_gpus=8
    )
    mpc = _mpc(
        _LinearCapacityModel(),
        mode="disagg",
        max_replicas=15,
        cold_start_s=0,
        feasible_targets=targets,
        prefill_gpus_per_worker=4,
        gpus_per_worker=8,
    )
    tick, inputs = _disagg_tick(
        5,
        rps=70,
        isl=8000,
        osl=8,
        q_prefill=1000,
        q_decode=0,
        ready_p=4,
        exp_p=4,
        ready_d=8,
        exp_d=8,
    )
    decision = asyncio.run(mpc.tick(tick, inputs)).scale_to
    pair = decision.num_prefill, decision.num_decode
    # The backlog is in front of prefill: decode workers are given up for
    # prefill workers, as far as the plan allows, inside the budget.
    assert pair in targets
    assert pair[0] > 4 and pair[1] < 8
    assert pair[0] * 4 + pair[1] * 8 <= 80


def test_startup_keeps_asymmetric_fleet_until_traffic_is_observed():
    mpc = _mpc(_LinearCapacityModel(), mode="disagg", max_replicas=15, cold_start_s=0)
    tick, inputs = _disagg_tick(
        0,
        rps=0,
        isl=0,
        osl=0,
        q_prefill=0,
        q_decode=0,
        ready_p=12,
        exp_p=12,
        ready_d=4,
        exp_d=4,
    )
    inputs.traffic.duration_s = 0
    decision = asyncio.run(mpc.tick(tick, inputs)).scale_to
    assert (decision.num_prefill, decision.num_decode) == (12, 4)
    assert mpc._forecaster._acc_time == 0


def test_attention_dp_changes_worker_capacity_without_inflating_rank_limits():
    serial = _LinearCapacityModel(max_kv_tokens=1024, max_num_seqs=32)
    parallel = _LinearCapacityModel(
        max_kv_tokens=1024, max_num_seqs=32, prefill_parallelism=8, decode_parallelism=8
    )
    a = _mpc(serial, mode="disagg")
    b = _mpc(parallel, mode="disagg")
    assert parallel.saturated_concurrency(512, 128) == serial.saturated_concurrency(
        512, 128
    )
    assert b._mu_prefill() == pytest.approx(8 * a._mu_prefill())
    assert b._mu_decode() == pytest.approx(8 * a._mu_decode())
    assert b._decode_itl_ms(8) == pytest.approx(a._decode_itl_ms(1))
    assert parallel.service_rate(8, 512, 128) == pytest.approx(
        8 * serial.service_rate(1, 512, 128)
    )


def test_unsaturated_itl_respects_the_sequence_limit():
    one_at_a_time = _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS, max_num_seqs=1)
    unlimited = _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS)
    # Two requests a second, each resident for about a second, overlap; a
    # rank that takes one request at a time decodes it alone.
    assert one_at_a_time.itl_ms(2.0, 500, 200) < unlimited.itl_ms(2.0, 500, 200)
    # A limit at the model's own ceiling leaves the estimate where it was.
    at_ceiling = _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS, max_num_seqs=256)
    assert at_ceiling.itl_ms(2.0, 500, 200) == unlimited.itl_ms(2.0, 500, 200)


def test_aggregate_targets_must_be_a_contiguous_range():
    model = _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS)
    with pytest.raises(ValueError, match="contiguous range"):
        _mpc(model, feasible_targets=((0, 1), (0, 3)))
    mpc = _mpc(model, feasible_targets=((0, 3), (0, 2)))
    assert (mpc._min_replicas, mpc._max_replicas) == (2, 3)
    # Disaggregated fleets are picked from the pairs themselves.
    _mpc(model, mode="disagg", feasible_targets=((1, 1), (3, 3)))


def test_efficiency_weight_can_follow_low_goodput_per_gpu():
    mpc = _mpc(_LinearCapacityModel(), mode="disagg", gpus_per_worker=8)
    mpc._book_p.reconcile(0, 1, 1)
    mpc._book_d.reconcile(0, 1, 1)
    mpc._update_rho_disagg(0.1, (0, 0))
    assert 0 < mpc._rho < 0.01


# --------------------------------------------------------------------------- #
# settings
# --------------------------------------------------------------------------- #


def _decisions(mpc, *, ticks, fleet, **shape):
    """Aggregated decisions over ``ticks`` intervals; every order is ready at once."""
    seen = []
    for i in range(ticks):
        tick, tick_input = _tick(5.0 * i, ready=fleet, expected=fleet, **shape)
        fleet = asyncio.run(mpc.tick(tick, tick_input)).scale_to.num_decode
        seen.append(fleet)
    return seen


QUIET = {"rps": 0.2, "isl": 500, "osl": 40, "queue": 0}
BACKLOG = {"rps": 5.4, "isl": 8000, "osl": 40, "queue": 40}


def _learned(mpc: MPCAutoscaler) -> MPCAutoscaler:
    """Past the warm-up: the outcomes of enough requests have been seen."""
    mpc._learned_requests = mpc._warm_up_requests
    return mpc


def test_scale_down_switch_holds_the_fleet_at_low_load():
    model = _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS)
    free = _learned(_mpc(model, free_changes=False, cold_start_s=0))
    held = _learned(_mpc(model, free_changes=False, cold_start_s=0, scale_down=False))
    assert _decisions(free, ticks=12, fleet=4, **QUIET)[-1] < 4
    assert _decisions(held, ticks=12, fleet=4, **QUIET) == [4] * 12


def test_scale_up_switch_ignores_a_backlog():
    model = _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS)
    free = _mpc(model, free_changes=False, cold_start_s=0)
    held = _mpc(model, free_changes=False, cold_start_s=0, scale_up=False)
    assert _decisions(free, ticks=4, fleet=1, **BACKLOG)[-1] >= 2
    assert _decisions(held, ticks=4, fleet=1, **BACKLOG) == [1] * 4


def test_scale_up_switch_holds_whatever_the_efficiency_weight():
    """A larger fleet is not searched: no weight makes its price small enough."""
    model = _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS)
    held = _mpc(
        model, free_changes=False, cold_start_s=0, scale_up=False, rho_scale=1e-12
    )
    assert _decisions(held, ticks=4, fleet=1, **BACKLOG) == [1] * 4


@pytest.mark.parametrize("shape", [QUIET, BACKLOG], ids=["quiet", "backlog"])
@pytest.mark.parametrize("target_margin", [None, 1.0], ids=["objective", "target"])
def test_both_switches_hold_the_starting_fleet(shape, target_margin):
    mpc = _learned(
        _mpc(
            _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS),
            free_changes=False,
            cold_start_s=0,
            scale_up=False,
            scale_down=False,
            target_margin=target_margin,
        )
    )
    assert _decisions(mpc, ticks=12, fleet=3, **shape) == [3] * 12


@pytest.mark.parametrize("shape", [QUIET, BACKLOG], ids=["quiet", "backlog"])
def test_disaggregated_switches_hold_the_starting_pair(shape):
    mpc = _learned(
        _mpc(
            _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS),
            mode="disagg",
            free_changes=False,
            cold_start_s=0,
            scale_up=False,
            scale_down=False,
        )
    )
    pair = (3, 3)
    for i in range(12):
        tick, tick_input = _disagg_tick(
            5.0 * i,
            rps=shape["rps"],
            isl=shape["isl"],
            osl=shape["osl"],
            q_prefill=shape["queue"],
            q_decode=0,
            ready_p=pair[0],
            exp_p=pair[0],
            ready_d=pair[1],
            exp_d=pair[1],
        )
        decision = asyncio.run(mpc.tick(tick, tick_input)).scale_to
        pair = (decision.num_prefill, decision.num_decode)
        assert pair == (3, 3)


def test_objective_compares_fleets_from_when_new_workers_are_ready():
    """A cold start adds GPU time before any gain; that must not hide the gain."""
    model = _LinearCapacityModel(
        max_kv_tokens=MAX_KV_TOKENS,
        max_num_seqs=256,
        decode_parallelism=8,
        prefill_parallelism=8,
        max_batched_tokens=8192,
    )
    mpc = _mpc(
        model,
        free_changes=False,
        cold_start_s=30,
        slo_ttft_ms=2000.0,
        slo_itl_ms=50.0,
        max_replicas=12,
    )
    mpc._update_rho = lambda *args: None
    mpc._rho = 100.0
    # Three workers at 600 rps hold no queue but miss the ITL objective.
    tick, tick_input = _tick(
        0.0, rps=600.0, isl=500, osl=200, queue=0, ready=3, expected=3
    )
    assert asyncio.run(mpc.tick(tick, tick_input)).scale_to.num_decode > 3


def test_objective_compares_pairs_from_when_new_workers_are_ready():
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS),
        mode="disagg",
        cold_start_s=30,
    )
    mpc._book_p.reconcile(0.0, 1, 1)
    mpc._book_d.reconcile(0.0, 1, 1)
    mpc._isl_now, mpc._osl_ema = 8000.0, 40.0
    mpc._rho = 2.0
    forecast = [5.4] * mpc._plan_steps
    queues = (0.0, 0.0)
    lag = mpc._lag_steps
    # Until it is ready a second prefill worker only adds GPU time,
    assert mpc._cost_disagg(forecast, queues, 2, 1) > mpc._cost_disagg(
        forecast, queues, 1, 1
    )
    # and from then on it pays.
    assert mpc._cost_disagg(forecast, queues, 2, 1, start=lag) < mpc._cost_disagg(
        forecast, queues, 1, 1, start=lag
    )


def test_latency_hold_starts_again_when_a_worker_comes_up_late():
    def booked():
        mpc = _mpc(
            _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS),
            cold_start_s=30.0,
            scale_up=False,
            scale_down=False,
        )
        mpc._book_d.reconcile(100.0, ready=1, expected=1)
        mpc._book_d.book(100.0, 2)  # booked for t=130
        mpc._current_replicas = 2
        mpc._hold_until = 140.0
        return mpc

    shape = {"rps": 1.0, "isl": 500, "osl": 40, "queue": 0}
    # Seen ready at the tick after its booked time: the booked hold stands.
    mpc = booked()
    asyncio.run(mpc.tick(*_tick(135.0, ready=2, expected=2, **shape)))
    assert mpc._hold_until == 140.0
    # Still starting two ticks after it: it joins the fleet when it is seen.
    mpc = booked()
    for at in (130.0, 135.0, 140.0):
        asyncio.run(mpc.tick(*_tick(at, ready=1, expected=2, **shape)))
    assert mpc._hold_until == 140.0
    asyncio.run(mpc.tick(*_tick(145.0, ready=2, expected=2, **shape)))
    assert mpc._hold_until == pytest.approx(145.0 + mpc._residence_s())


def test_prefill_capacity_counts_every_pass_of_a_long_prompt():
    """As the first-token time does; a prompt within the budget takes one pass."""
    model = RooflineCapacityModel(prefill_max_batched_tokens=2048)
    mpc = _mpc(model, mode="disagg", cold_start_s=0)
    mpc._isl_now = 32768.0
    assert mpc._mu_prefill() == pytest.approx(1000.0 / (16 * model.prefill_ms(2048)))
    assert mpc._mu_prefill() < 1000.0 / model.prefill_ms(32768)
    mpc._isl_now = 1024.0
    assert mpc._mu_prefill() == pytest.approx(1000.0 / model.prefill_ms(1024))


def test_latency_hold_runs_from_when_added_workers_join():
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), cold_start_s=30)
    tick, tick_input = _tick(0.0, ready=1, expected=1, **BACKLOG)
    assert asyncio.run(mpc.tick(tick, tick_input)).scale_to.num_decode > 1
    assert mpc._hold_until == pytest.approx(30.0 + mpc._residence_s())


def test_hit_rate_starts_from_its_first_observation():
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS),
        scale_up=False,
        scale_down=False,
    )
    tick, tick_input = _tick(
        0.0, rps=3.0, isl=8000, osl=40, queue=0, ready=2, expected=2
    )
    tick_input.traffic.kv_hit_rate = 0.8
    asyncio.run(mpc.tick(tick, tick_input))
    assert mpc._kv_hit_ema == pytest.approx(0.8)


def test_target_margin_judges_a_larger_fleet_from_when_its_workers_are_ready():
    """Until the cold start is over a larger fleet runs as the current one."""
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS),
        cold_start_s=30,
        target_margin=1.0,
    )
    mpc._isl_now, mpc._osl_ema = 8000.0, 40.0
    forecast = [5.4] * mpc._plan_steps
    mpc._book_d.reconcile(0.0, ready=1, expected=1)
    mpc._current_replicas = 1
    lag = mpc._lag_steps
    # No order changes what the one worker misses during the cold start,
    assert all(mpc._plan_margin(n, forecast, 0) > 1.0 for n in range(1, 9))
    # so the fleet is the smallest that holds the target once it is ready.
    need = next(n for n in range(1, 9) if mpc._plan_margin(n, forecast, 0, lag) <= 1.0)
    assert 1 < need < 8
    assert mpc._target_action(forecast, forecast, 0, 1, False) == need
    # A target no fleet reaches takes the smallest that comes as close as any.
    mpc._target_margin = 0.001
    mpc._book_d.reconcile(0.0, ready=2, expected=2)
    mpc._current_replicas = 2
    idle = [0.0] * mpc._plan_steps
    assert mpc._target_action(idle, idle, 0, 2, False) == 2


def test_target_pair_judges_a_larger_pair_from_when_its_workers_are_ready():
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS),
        mode="disagg",
        cold_start_s=30,
        target_margin=1.0,
    )
    mpc._book_p.reconcile(0.0, 1, 1)
    mpc._book_d.reconcile(0.0, 1, 1)
    mpc._isl_now, mpc._osl_ema = 8000.0, 40.0
    forecast = [5.4] * mpc._plan_steps
    queues = (0.0, 0.0)
    lag = mpc._lag_steps

    def gpus(pair):
        return pair[0] * mpc._prefill_gpus + pair[1] * mpc._gpus_per_worker

    taken = mpc._target_pair(forecast, forecast, queues, (1, 1), True, False, False)
    # Every pair misses the target while the cold start lasts.
    assert mpc._pair_margin(forecast, queues, *taken) > 1.0
    # The pair taken holds it from then on, and no cheaper one does.
    assert mpc._pair_margin(forecast, queues, *taken, start=lag) <= 1.0
    assert all(
        mpc._pair_margin(forecast, queues, *pair, start=lag) > 1.0
        for pair in mpc._fleet_targets
        if gpus(pair) < gpus(taken)
    )


def test_target_margin_takes_the_smallest_fleet_that_holds_the_target():
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS),
        cold_start_s=0,
        target_margin=1.0,
    )
    mpc._isl_now, mpc._osl_ema = 8000.0, 40.0
    forecast = [5.4] * mpc._plan_steps

    def start(fleet):
        mpc._book_d.reconcile(0.0, ready=fleet, expected=fleet)
        mpc._current_replicas = fleet

    start(1)
    margins = [mpc._plan_margin(n, forecast, 0) for n in range(1, 9)]
    # More workers leave more room inside the objectives.
    assert all(a >= b for a, b in zip(margins, margins[1:]))
    assert margins[0] > 1.0 > margins[-1]
    need = next(n for n, margin in zip(range(1, 9), margins) if margin <= 1.0)
    assert mpc._target_action(forecast, forecast, 0, 1, False) == need
    # A larger fleet stays until a reduction has paid for itself,
    start(8)
    mpc._rho = 2.0
    assert mpc._target_action(forecast, forecast, 0, 8, False) == 8
    # then gives up the one worker its credit has paid for,
    mpc._book_d.down_credit = mpc._switch_price(0, 1, mpc._patience)
    assert mpc._target_action(forecast, forecast, 0, 8, True) == 7
    # and with credit for all goes to the smallest fleet that holds the
    # target with room.
    mpc._book_d.down_credit = mpc._switch_price(0, 8, mpc._patience)
    reduced = mpc._target_action(forecast, forecast, 0, 8, True)
    assert need <= reduced < 7
    assert mpc._plan_margin(reduced, forecast, 0) <= 0.85


def test_patience_scales_the_price_of_a_removal():
    model = _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS)
    quick, slow = _mpc(model, patience=0.3), _mpc(model, patience=3.0)
    for mpc in (quick, slow):
        mpc._rho = 2.0
    # The price is the GPU time a removed worker holds while its requests
    # finish, at the going rate of good requests per GPU-second.
    held = quick._gpus_per_worker * quick._drain_s()
    assert quick._switch_price(0, 1, quick._patience) == pytest.approx(0.3 * 2.0 * held)
    assert slow._switch_price(0, 1, slow._patience) == pytest.approx(3.0 * 2.0 * held)


def test_a_patient_controller_removes_a_worker_later():
    model = _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS)

    def first_removal(patience):
        mpc = _learned(_mpc(model, cold_start_s=0, patience=patience))
        seen = _decisions(mpc, ticks=40, fleet=4, **QUIET)
        return next(i for i, fleet in enumerate(seen) if fleet < 4)

    assert first_removal(0.3) < first_removal(10.0)


def test_rho_scale_multiplies_the_efficiency_weight():
    model = _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS)
    plain, doubled = _mpc(model), _mpc(model, rho_scale=2.0)
    for mpc in (plain, doubled):
        tick, tick_input = _tick(
            0.0, rps=2.0, isl=500, osl=40, queue=0, ready=1, expected=1
        )
        asyncio.run(mpc.tick(tick, tick_input))
    assert doubled._rho == pytest.approx(2.0 * plain._rho)


def test_burst_sigma_takes_a_large_change_before_the_bin_is_full():
    slow, fast = _ArrivalForecaster(bin_s=15.0), _ArrivalForecaster(bin_s=15.0)
    fast.early_sigma = 4.0
    for forecaster in (slow, fast):
        _feed(forecaster, [2.0] * 12)
        # One poll interval at ten times the rate; the bin holds three.
        forecaster.update(20.0 * 5.0, 5.0)
    assert slow.level == pytest.approx(2.0, rel=0.1)
    assert fast.level == pytest.approx(20.0)
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), burst_sigma=4)
    assert mpc._forecaster.early_sigma == 4


def test_a_change_taken_early_resets_the_level():
    """Ten arrivals where twenty were due pass one sigma but not the bin's 2.5."""
    forecaster = _ArrivalForecaster(bin_s=15.0)
    forecaster.early_sigma = 1.0
    _feed(forecaster, [4.0] * 12)
    forecaster.update(10.0, 5.0)
    assert forecaster.level == pytest.approx(2.0)


def test_a_saturated_worker_waits_for_one_prefill_pass_a_step():
    """A 32,768-token prompt is prefilled 2,048 tokens a pass, not at once."""
    model = _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS, max_batched_tokens=2048)
    c = model.saturated_concurrency(32768, 40)
    assert model.itl_ms(1.0, 32768, 40, saturated=True) == pytest.approx(
        model.prefill_ms(2048) + model.decode_step_ms(c, 32768, 40)
    )


def test_a_prompt_beyond_the_budget_is_prefilled_in_all_its_passes():
    model = _LinearCapacityModel(max_batched_tokens=8192)
    full = model.prefill_ms(8192)
    # One pass up to the budget, then full passes and the rest.
    assert model.prefill_pass(0.0, 8192)[2] == pytest.approx(full)
    assert model.prefill_pass(0.0, 32768)[2] == pytest.approx(4 * full)
    assert model.prefill_pass(0.0, 20000)[2] == pytest.approx(
        2 * full + model.prefill_ms(20000 - 2 * 8192)
    )
    # A pass is no longer than the budget allows, whatever the prompt.
    assert model.prefill_pass(0.0, 32768)[0] == pytest.approx(full)
    mpc = _disagg_at((1, 1))
    mpc._capacity = model
    mpc._osl_ema = 8.0
    mpc._isl_now = 8192.0
    short = mpc._disagg_first_token_ms(0.0, 1, 1)
    mpc._isl_now = 32768.0
    assert mpc._disagg_first_token_ms(0.0, 1, 1) - short >= 3 * full


def test_prefill_pass_uses_the_prefill_pools_token_budget():
    """A 4,096-token prompt fits one pass of a prefill engine that takes 8,192."""
    shared = _LinearCapacityModel(max_batched_tokens=2048)
    own = _LinearCapacityModel(max_batched_tokens=2048, prefill_max_batched_tokens=8192)
    assert shared.prefill_pass(0.0, 4096)[0] == pytest.approx(shared.prefill_ms(2048))
    assert own.prefill_pass(0.0, 4096)[0] == pytest.approx(own.prefill_ms(4096))


def test_warm_up_counts_outcomes_without_a_latency_sample():
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), cold_start_s=0)
    slo = {"ttft_ms": 2000.0, "itl_ms": 50.0, "e2e_ms": None}
    for at, done in ((0, 0), (5, 8)):
        mpc.on_telemetry(
            sample(
                at,
                p=0,
                d=1,
                slo=slo,
                pairs=(),
                terminal=done,
                completed=done,
                good=done,
                gpu_seconds=at,
            )
        )
    tick, tick_input = _tick(
        5.0, rps=1.0, isl=500, osl=40, queue=0, ready=1, expected=1
    )
    asyncio.run(mpc.tick(tick, tick_input))
    assert mpc._learned_requests == 8


def test_requests_in_flight_carry_into_the_first_plan_steps():
    concurrency = CapacityModel.concurrency
    # Without a step of the plan: the larger of the two.
    assert concurrency(2.0, 10.0, 30.0, None) == 10.0
    # A residence far longer than the step keeps what is in flight,
    assert concurrency(2.0, 10.0, 3000.0, (0.0, 5.0)) == pytest.approx(10.0, abs=0.05)
    # a short one reaches the steady level within the step,
    assert concurrency(2.0, 10.0, 0.5, (5.0, 10.0)) == pytest.approx(2.0, abs=0.01)
    # and in between a later step is closer to the steady level.
    first = concurrency(2.0, 10.0, 10.0, (0.0, 5.0))
    later = concurrency(2.0, 10.0, 10.0, (20.0, 25.0))
    assert 2.0 < later < first < 10.0


def test_requests_in_flight_raise_the_predicted_itl_of_a_smaller_fleet():
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), cold_start_s=0)
    mpc._isl_now, mpc._osl_ema = 500.0, 2000.0
    quiet = mpc._step_itl_ms(0.1, 1, False)
    mpc._in_flight = 60.0
    assert mpc._step_itl_ms(0.1, 1, False) > quiet
    assert mpc._step_itl_ms(0.1, 1, False) > mpc._step_itl_ms(0.1, 2, False)


def test_a_prompt_of_one_more_pass_has_its_own_estimate():
    """8,192 tokens take one pass and 8,193 two, whichever is asked first."""

    def passes(*prompts):
        model = _LinearCapacityModel(
            max_kv_tokens=MAX_KV_TOKENS, max_batched_tokens=8192
        )
        return {isl: model.group_pass(1.0, isl, 40) for isl in prompts}

    assert passes(8192, 8193) == passes(8193, 8192)
    assert len(set(passes(8192, 8193).values())) == 2


def test_latency_anchor_skips_an_interval_that_began_in_the_hold():
    """Requests in flight at a fleet change belong to neither fleet."""
    mpc = _mpc(_LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), cold_start_s=0)
    slo = {"ttft_ms": 2000.0, "itl_ms": 50.0, "e2e_ms": None}

    def decide(at):
        pairs = [(100.0, 10.0)] * 8 if at else ()
        mpc.on_telemetry(sample(at, p=0, d=1, slo=slo, pairs=pairs))
        step = _tick(float(at), rps=1.0, isl=500, osl=40, queue=0, ready=1, expected=1)
        asyncio.run(mpc.tick(*step))
        return list(mpc._anchor)

    unmoved = [0.0, 0.0]
    assert decide(0) == unmoved
    mpc._hold_until = 12.0
    assert decide(5) == unmoved
    assert decide(10) == unmoved
    # The interval from 10 to 15 s ends after the hold and began inside it.
    assert decide(15) == unmoved
    assert decide(20) != unmoved


MIXED = [(100.0, None)] * 4 + [(100.0, 200.0)] * 4
ONE_TOKEN = [(100.0, None)] * 8


@pytest.mark.parametrize(
    "policy,pairs,itl_ms,low,high",
    [
        # Half the requests have one token; the others all miss the ITL.
        ("skip", MIXED, 200.0, 0.45, 0.6),
        ("fail", MIXED, 200.0, 0.0, 0.1),
        # Every request has one token: no ITL was ever measured.
        ("skip", ONE_TOKEN, 20.0, 0.9, 1.0),
        ("fail", ONE_TOKEN, 20.0, 0.0, 0.1),
    ],
)
def test_one_token_requests_hold_or_miss_the_itl_as_the_scorer_says(
    policy, pairs, itl_ms, low, high
):
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS),
        cold_start_s=0,
        short_output_itl=policy,
    )
    slo = {"ttft_ms": 2000.0, "itl_ms": 50.0, "e2e_ms": None}
    for at in range(0, 61, 5):
        done = 8 * (at // 5)
        mpc.on_telemetry(
            sample(
                at,
                p=0,
                d=1,
                slo=slo,
                pairs=pairs if at else (),
                terminal=done,
                completed=done,
                good=done,
                gpu_seconds=at,
            )
        )
        step = _tick(float(at), rps=1.0, isl=500, osl=40, queue=0, ready=1, expected=1)
        asyncio.run(mpc.tick(*step))
    mpc._anchor = [0.0, 0.0]
    assert mpc._short_outputs.share == pytest.approx(
        sum(itl is None for _, itl in pairs) / len(pairs)
    )
    assert low <= mpc._good_fraction(100.0, itl_ms) <= high


SPLIT = [(300.0, None)] * 4 + [(3000.0, 20.0)] * 4


@pytest.mark.parametrize(
    ("policy", "low", "high"), [("fail", 0.0, 0.15), ("skip", 0.4, 0.6)]
)
def test_one_token_policy_meets_the_ttft_of_the_one_token_requests(policy, low, high):
    """The one-token half holds its TTFT, the other half only its ITL: none holds both."""
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS),
        cold_start_s=0,
        short_output_itl=policy,
    )
    slo = {"ttft_ms": 2000.0, "itl_ms": 50.0, "e2e_ms": None}
    for at in range(0, 121, 5):
        done = 8 * (at // 5)
        mpc.on_telemetry(
            sample(
                at,
                p=0,
                d=1,
                slo=slo,
                pairs=SPLIT if at else (),
                terminal=done,
                completed=done,
                good=0,
                gpu_seconds=at,
            )
        )
        step = _tick(float(at), rps=1.0, isl=500, osl=40, queue=0, ready=1, expected=1)
        asyncio.run(mpc.tick(*step))
    mpc._anchor = [0.0, 0.0]
    # At the mean TTFT these requests were seen at.
    assert low <= mpc._good_fraction(1650.0, 20.0) <= high


def test_a_removal_of_two_workers_needs_the_price_of_two():
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS), mode="disagg", cold_start_s=0
    )
    mpc._rho = 2.0
    mpc._book_d.down_credit = 1.5 * mpc._switch_price(0, 1, mpc._patience)
    assert mpc._paid(0, 1) and not mpc._paid(0, 2)
    # Each pool pays for its own workers.
    assert not mpc._paid(1, 1)
    mpc._book_p.down_credit = mpc._switch_price(1, 0, mpc._patience)
    assert mpc._paid(1, 1)


def test_scale_down_gives_up_one_paid_worker_at_a_time():
    model = _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS)
    mpc = _learned(_mpc(model, free_changes=False, cold_start_s=0))
    seen = _decisions(mpc, ticks=120, fleet=6, **QUIET)
    assert seen[-1] < 5
    assert all(before - after <= 1 for before, after in zip([6] + seen, seen))


def _disagg_at(pair, **kwargs):
    mpc = _mpc(
        _LinearCapacityModel(max_kv_tokens=MAX_KV_TOKENS),
        mode="disagg",
        cold_start_s=0,
        **kwargs,
    )
    mpc._book_p.reconcile(0.0, pair[0], pair[0])
    mpc._book_d.reconcile(0.0, pair[1], pair[1])
    return mpc


def test_requests_waiting_for_a_pass_are_not_a_backlog():
    mpc = _disagg_at((1, 1))
    mpc._isl_now, mpc._osl_ema = 8000.0, 8.0
    length, wait, _ = mpc._capacity.prefill_pass(2.0, 8000.0, 0.0)
    waiting = 2.0 * min(wait, length) / 1000.0
    assert waiting > 0
    # The arrivals of the pass in flight wait for the next one, however long
    # the queue behind them is.
    assert mpc._pass_waiting(waiting, 2.0) == pytest.approx(waiting)
    assert mpc._pass_waiting(30, 2.0) == pytest.approx(waiting)
    # In an overloaded pool they are what its next pass takes: far fewer than
    # arrive during that pass.
    length, _, _ = mpc._capacity.prefill_pass(70.0, 8000.0, 0.0)
    takes = mpc._capacity.prefill_pass_takes(8000.0)
    assert takes == pytest.approx(8.0) and 70 * length / 1000 > 10 * takes
    assert mpc._pass_waiting(1000, 70.0) == pytest.approx(takes)
    two = _disagg_at((2, 1))
    two._isl_now, two._osl_ema = 8000.0, 8.0
    assert two._pass_waiting(1000, 140.0) == pytest.approx(2 * takes)


def test_requests_waiting_for_a_pass_are_served_and_owe_no_queue_wait():
    mpc = _disagg_at((1, 1))
    mpc._isl_now, mpc._osl_ema = 8000.0, 8.0
    cap_p, cap_d = mpc._mu_prefill(), mpc._mu_decode()
    whole = mpc._stage_step(70.0, 1000.0, 0.0, cap_p, cap_d, 100.0)
    kept = mpc._stage_step(70.0, 1000.0, 0.0, cap_p, cap_d, 100.0, waiting=8.0)
    # Every request is served or still queued,
    assert kept[:2] == whole[:2] and kept[3:] == whole[3:]
    # and only the queue wait leaves the eight out.
    assert whole[2] - kept[2] == pytest.approx(8.0 / cap_p * 1000.0)
    forecast = [70.0] * mpc._plan_steps
    served = [step[2] for step in mpc._plan_disagg(forecast, (1000.0, 0.0), 1, 1)]
    assert [
        step[2] for step in mpc._plan_disagg(forecast, (1000.0, 0.0, 8.0), 1, 1)
    ] == served


def test_every_pair_plans_from_the_same_backlog():
    mpc = _disagg_at((1, 1))
    mpc._isl_now, mpc._osl_ema = 8000.0, 8.0
    forecast = [2.0] * mpc._plan_steps
    mu_p = mpc._mu_prefill()
    for pair in ((1, 1), (4, 1)):
        first_token_ms = mpc._disagg_first_token_ms(2.0, *pair)
        plan = mpc._plan_disagg(forecast, (30.0, 0.0), *pair)
        assert plan[0][1] == pytest.approx(
            30 / (pair[0] * mu_p) * 1000 + first_token_ms
        )


def test_target_form_reduces_a_pool_only_with_its_guard():
    """No traffic and a target that no fleet holds: every pair is as far from it."""
    mpc = _disagg_at((2, 2), target_margin=0.01, max_replicas=4)
    mpc._isl_now, mpc._osl_ema = 500.0, 40.0
    idle = [0.0] * mpc._plan_steps
    assert mpc._target_pair(idle, idle, (0.0, 0.0), (2, 2), True, False, False) == (
        2,
        2,
    )
    # With the guards and the price of both workers the cheapest pair is taken.
    mpc._rho = 2.0
    mpc._book_p.down_credit = mpc._switch_price(1, 0, mpc._patience)
    mpc._book_d.down_credit = mpc._switch_price(0, 1, mpc._patience)
    assert mpc._target_pair(idle, idle, (0.0, 0.0), (2, 2), True, True, True) == (1, 1)


def test_scale_down_switch_holds_both_pools_in_an_overload():
    """A backlog in front of prefill does not take a decode worker away."""
    targets = WorkerLimits(2, 16).targets(
        topology="disagg", gpu_budget=80, prefill_gpus=4, decode_gpus=8
    )
    mpc = _mpc(
        _LinearCapacityModel(),
        mode="disagg",
        max_replicas=15,
        cold_start_s=0,
        feasible_targets=targets,
        prefill_gpus_per_worker=4,
        gpus_per_worker=8,
        scale_down=False,
    )
    tick, inputs = _disagg_tick(
        5,
        rps=70,
        isl=8000,
        osl=8,
        q_prefill=1000,
        q_decode=0,
        ready_p=4,
        exp_p=4,
        ready_d=8,
        exp_d=8,
    )
    decision = asyncio.run(mpc.tick(tick, inputs)).scale_to
    assert decision.num_prefill >= 4 and decision.num_decode >= 8
