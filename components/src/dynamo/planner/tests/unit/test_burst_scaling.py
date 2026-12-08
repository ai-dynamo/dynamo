# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``burst_scaling`` options of the load and throughput loops, on a real
``PlannerScalingState`` with stubbed perf models and hand-fed frontend
series."""

from typing import Any, Optional, Sequence

import pytest

from dynamo.common.forward_pass_metrics import ForwardPassMetrics, QueuedRequestMetrics
from dynamo.planner.core.live_signals import LiveSignals
from dynamo.planner.core.types import FpmObservations, WorkerCounts
from dynamo.planner.tests.scaling_stubs import (
    INTERVAL_S,
    StubCapacity,
    StubFleet,
    ThroughputFleet,
    rps,
)

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

STEP = 5.0
TTFT, ITL = "agg TTFT", "agg ITL"
# Per scrape interval: (TTFT seconds, requests).
MISS_30 = [(0.1, 70), (1.0, 30)]
MISS_5 = [(0.1, 95), (1.0, 5)]
SHORT = [(1000.0, 100)]
# The guards of observed_latency, switched off one by one in the tests.
NO_GUARDS: dict[str, Any] = dict(
    observed_latency_feasibility=False,
    learned_capacity=False,
    effect_check=False,
    observed_latency_min_utilization=None,
)


class Bench:
    """A scaling state with a perf model that serves ``capacity`` req/s per
    replica and prefills 1000 tokens in 16 ms on an idle engine (31000
    tokens, a default input-length bucket edge, in 496 ms), plus the frontend
    series fed one scrape interval at a time."""

    def __init__(
        self,
        burst: dict[str, Any],
        *,
        ready: int = 4,
        capacity: Optional[float] = 20.0,
        **config: Any,
    ) -> None:
        config.setdefault("throughput_target_utilization", 1.0)
        self.fleet = StubFleet(
            "agg", decode=ready, ttft_ms=500.0, burst_scaling=burst, **config
        )
        self.st = st = self.fleet.st
        self.model = StubCapacity()
        self.model.set(capacity)
        self.model.estimate_idle_prefill_time = (  # type: ignore[attr-defined]
            lambda isl, kv_hit_rate=None: isl * 1.6e-5
        )
        st._agg_regression = self.model  # type: ignore[assignment]
        self.signals = LiveSignals(
            scrape_interval_s=STEP, lag_scrapes=1, sla_ttft_ms=500.0, sla_itl_ms=50.0
        )
        st.live_signals = self.signals
        st._burst_observe_shape(1000.0, 100.0, None)
        self.now = 0.0
        self.ready = ready
        self.sync()

    def sync(self, ready: Optional[int] = None, starting: int = 0) -> None:
        """Show the planner the series up to the last scrape fed and the
        current inventory."""
        if ready is not None:
            self.ready = ready
        clock = self.now + STEP  # the last scrape is one interval old
        self.signals.advance(clock)
        self.st.observe_clock(clock)
        self.st.observe_worker_counts(
            WorkerCounts(
                ready_num_prefill=0,
                ready_num_decode=self.ready,
                expected_num_prefill=0,
                expected_num_decode=self.ready + starting,
            )
        )

    def scrape(
        self,
        started: float = 100.0,
        ttft: Sequence[tuple[float, float]] = (),
        isl: Sequence[tuple[float, float]] = SHORT,
        itl_ms: Optional[float] = None,
    ) -> None:
        self.now += STEP
        signals = self.signals
        signals.add_counts(self.now, started, started)
        for value, count in ttft:
            signals.observe("ttft", self.now, value, count)
        for tokens, count in isl:
            signals.observe("isl", self.now, tokens, count)
            signals.add_mean("isl", self.now, count, tokens * count)
            signals.add_mean("osl", self.now, count, 100.0 * count)
        if itl_ms is not None:
            signals.add_mean("itl", self.now, 1000.0, itl_ms)
        self.sync()

    def run(self, scrapes: int, **kw: Any) -> "Bench":
        for _ in range(scrapes):
            self.scrape(**kw)
        return self

    def wait(self, seconds: float) -> None:
        """Let time pass with the same series window (the test looks at
        holds, not at the series)."""
        self.now += seconds
        self.st.observe_clock(self.now + STEP)

    def fires(
        self, label: str = TTFT, estimates: Optional[Sequence[float]] = None
    ) -> bool:
        """The scale-up test of the load loop; by default with two engines
        that estimate a latency well inside the SLA."""
        sla = 500.0 if "TTFT" in label else 50.0
        if estimates is None:
            estimates = (0.2 * sla, 0.2 * sla)
        return self.st._scale_up_triggered(list(estimates), sla, label)


def _observed(**options: Any) -> dict[str, Any]:
    return {"load": {"observed_latency": True, **NO_GUARDS, **options}}


# ----------------------------------------------------------------------
# Everything off
# ----------------------------------------------------------------------


def test_all_off_decides_as_without_the_options():
    bench = Bench({}).run(13, ttft=[(2.0, 100)])  # every request misses
    st = bench.st
    assert not bench.fires(TTFT, [400.0, 400.0])
    assert not bench.fires(TTFT, [600.0, 400.0])
    assert bench.fires(TTFT, [600.0, 600.0])
    assert not bench.fires(TTFT, [])
    assert st._scale_up_target(4, TTFT) == 5
    assert st._scale_down_allowed(4, "decode")
    assert st._target_utilization() == 1.0
    assert st._burst_demand(3.0) == 3.0
    st._burst_feedback_update()
    assert st._target_utilization() == 1.0
    assert bench.signals.take_notes() == {}


def test_options_stand_down_without_series():
    bench = Bench(
        {
            "throughput": {"peak_demand": True},
            "load": {
                "observed_latency": True,
                "demand_step": True,
                "scale_down_floor": True,
            },
        }
    )
    bench.st.live_signals = None
    assert not bench.fires()
    assert bench.st._scale_up_target(4, TTFT) == 5
    assert bench.st._scale_down_allowed(4, "decode")
    assert bench.st._burst_demand(3.0) == 3.0


def test_options_stand_down_on_stale_series():
    bench = Bench(_observed(scale_down_floor=True))
    bench.signals.max_staleness_s = 30.0
    bench.run(13, started=200.0, ttft=MISS_30)
    assert bench.fires()
    assert not bench.st._scale_down_allowed(2, "decode")
    # Prometheus stops answering: the clock moves on, the series do not.
    bench.signals.advance(bench.now + 60.0, fed_until_s=bench.now)
    assert bench.signals.stale
    assert not bench.fires()
    assert bench.st._scale_down_allowed(2, "decode")


# ----------------------------------------------------------------------
# Load loop: trigger
# ----------------------------------------------------------------------


def test_engine_share_scales_up_when_enough_engines_are_over_the_sla():
    bench = Bench({"load": {"scale_up_engine_share": 0.5}})
    assert bench.fires(TTFT, [600.0, 400.0])
    assert not bench.fires(TTFT, [600.0, 400.0, 400.0])
    assert not bench.fires(TTFT, [400.0, 400.0])
    any_engine = Bench({"load": {"scale_up_engine_share": 0.0}})
    assert any_engine.fires(TTFT, [600.0, 400.0, 400.0])
    assert not any_engine.fires(TTFT, [400.0, 400.0])


def test_observed_ttft_misses_scale_up_whatever_the_engines_estimate():
    assert Bench(_observed()).run(6, ttft=MISS_30).fires()
    assert not Bench(_observed()).run(6, ttft=MISS_5).fires()
    # The observed TTFT says nothing about the ITL check.
    assert not Bench(_observed()).run(6, ttft=MISS_30).fires(ITL)


def test_observed_ttft_fires_without_an_engine_estimate():
    # The aggregated pool has no TTFT estimate while no engine prefills.
    assert Bench(_observed()).run(6, ttft=MISS_30).fires(TTFT, [])


def test_observed_ttft_needs_enough_requests():
    few = [(0.1, 2), (1.0, 2)]  # 16 requests in the 20 s window
    assert not Bench(_observed()).run(6, ttft=few).fires()
    assert Bench(_observed(observed_latency_min_requests=10)).run(6, ttft=few).fires()


def test_observed_itl_scales_up():
    assert Bench(_observed()).run(6, itl_ms=60.0).fires(ITL)
    assert not Bench(_observed()).run(6, itl_ms=54.0).fires(ITL)
    assert not Bench(_observed()).run(6, itl_ms=60.0).fires(TTFT)


def test_observed_latency_waits_for_new_replicas_to_show():
    bench = Bench(_observed(observed_latency_settle=True)).run(8, ttft=MISS_30)
    assert bench.fires()
    bench.sync(ready=5)
    # One window plus the scrape lag: 20 s + 2 * 5 s.
    bench.run(5, ttft=MISS_30)
    assert not bench.fires()
    bench.run(1, ttft=MISS_30)
    assert bench.fires()


# ----------------------------------------------------------------------
# Guards of the observed-latency trigger
# ----------------------------------------------------------------------


def _feasible(**options: Any) -> dict[str, Any]:
    return _observed(observed_latency_feasibility=True, **options)


LONG_30 = [(1000.0, 70), (40000.0, 30)]  # mean 12700 tokens: 203 ms idle


def test_feasibility_discounts_requests_no_fleet_size_can_serve_in_time():
    # The 30 % that miss are the 40000-token prompts (640 ms on an idle engine).
    bench = Bench(_feasible()).run(13, ttft=MISS_30, isl=LONG_30)
    assert not bench.fires()
    note = bench.signals.take_notes()["feasibility"]
    assert note["edge"] == 31000.0 and note["share"] == pytest.approx(0.3)
    # Without the guard the same misses scale the pool, for nothing.
    assert Bench(_observed()).run(13, ttft=MISS_30, isl=LONG_30).fires()


def test_feasibility_still_scales_for_queueing_on_top():
    half = [(0.1, 50), (1.0, 50)]
    assert Bench(_feasible()).run(13, ttft=half, isl=LONG_30).fires()


def test_feasibility_discount_is_a_lower_bound():
    # 20000-token prompts are below the 31000 edge: they are not discounted
    # although the bucket above 15000 holds them.
    isl = [(1000.0, 70), (20000.0, 30)]
    assert Bench(_feasible()).run(13, ttft=MISS_30, isl=isl).fires()


def test_infeasible_mean_length_is_judged_against_a_relaxed_bound():
    long_only = [(40000.0, 100)]  # 640 ms idle: relaxed bound 1.14 s -> edge 2.2 s
    waiting = Bench(_feasible()).run(13, ttft=[(1.5, 100)], isl=long_only)
    assert not waiting.fires()
    assert waiting.signals.take_notes()["feasibility"]["relaxed"] == 2.2
    # A queue on top of the prefill still scales the pool.
    assert Bench(_feasible()).run(13, ttft=[(3.0, 100)], isl=long_only).fires()


def test_feasibility_changes_nothing_when_the_model_cannot_say():
    bench = Bench(_feasible())
    bench.model.estimate_idle_prefill_time = lambda isl, kv_hit_rate=None: None  # type: ignore[attr-defined]
    assert bench.run(13, ttft=MISS_30, isl=LONG_30).fires()


def test_learned_capacity_keeps_the_pool_from_shrinking_back():
    options = dict(scale_down_floor=True, demand_step=True)
    bench = Bench(_observed(learned_capacity=True, **options))
    bench.run(13, started=200.0, ttft=MISS_30)  # 40 req/s on 4 replicas
    assert bench.st._scale_down_allowed(4, "decode")  # 3 * 20 >= 40 by the model
    assert bench.fires()
    assert bench.st._burst_capacity_value("decode") == pytest.approx(0.95 * 40 / 4)
    # The model's 20 req/s per replica was seen to fail at 10: 9.5 it is.
    assert bench.st._scale_up_target(4, TTFT) == 5  # ceil(40 / 9.5)
    assert not bench.st._scale_down_allowed(4, "decode")
    assert not bench.st._scale_down_allowed(5, "decode")  # 4 * 9.5 < 40
    assert bench.st._scale_down_allowed(6, "decode")
    without = Bench(_observed(**options)).run(13, started=200.0, ttft=MISS_30)
    assert without.fires()
    assert without.st._scale_down_allowed(4, "decode")


def test_learned_capacity_expires():
    bench = Bench(
        _observed(
            learned_capacity=True,
            learned_capacity_hold_seconds=600.0,
            scale_down_floor=True,
        )
    ).run(13, started=200.0, ttft=MISS_30)
    assert bench.fires()
    bench.wait(590.0)
    assert bench.st._burst_capacity_value("decode") is not None
    bench.wait(10.0)
    assert bench.st._burst_capacity_value("decode") is None


def test_effect_check_disables_a_trigger_that_does_not_help(caplog):
    bench = Bench(_observed(effect_check=True)).run(6, ttft=MISS_30)
    assert bench.fires()  # at 4 replicas
    assert bench.fires()  # still 4 ready: nothing to judge yet
    bench.sync(ready=5)
    bench.run(6, ttft=MISS_30)
    assert bench.fires()  # strike one: same excess at 5 replicas
    bench.sync(ready=6)
    bench.run(6, ttft=MISS_30)
    with caplog.at_level("WARNING"):
        assert not bench.fires()  # strike two
    assert "did not reduce the observed TTFT SLA excess" in caplog.text
    assert "blocked" in bench.signals.take_notes()["observed_latency"]
    bench.wait(1790.0)
    assert not bench.fires()
    bench.wait(10.0)
    assert bench.fires()


def test_effect_check_accepts_a_scale_up_that_helps():
    bench = Bench(_observed(effect_check=True)).run(6, ttft=MISS_30)
    assert bench.fires()
    bench.sync(ready=5)
    bench.run(6, ttft=[(0.1, 88), (1.0, 12)])  # excess 0.20 -> 0.02
    assert bench.fires()
    bench.sync(ready=6)
    bench.run(6, ttft=[(0.1, 88), (1.0, 12)])  # no better: strike one only
    assert bench.fires()


def test_effect_check_is_inconclusive_when_the_load_rose():
    bench = Bench(_observed(effect_check=True)).run(6, ttft=MISS_30)
    assert bench.fires()
    for ready in (5, 6, 7):
        bench.sync(ready=ready)
        bench.run(6, started=100.0 * 1.2 ** (ready - 4), ttft=MISS_30)
        assert bench.fires()


def test_backstop_bounds_an_observed_latency_scale_up():
    options = _observed(observed_latency_min_utilization=0.5, demand_step=True)
    # Peak 40 req/s, 20 req/s per replica: at most ceil(40 / 10) = 4 replicas.
    bench = Bench(options, ready=3).run(13, started=200.0, ttft=MISS_30)
    assert bench.fires()
    assert bench.st._scale_up_target(3, TTFT) == 4
    bench.sync(ready=4)
    bench.run(6, started=200.0, ttft=MISS_30)
    assert not bench.fires()
    assert bench.signals.take_notes()["observed_latency"]["top"] == 4
    # The engines' own estimates are not bounded by it.
    assert bench.fires(TTFT, [600.0, 600.0])


# ----------------------------------------------------------------------
# Load loop: step and floor
# ----------------------------------------------------------------------


def _queued(requests: int) -> FpmObservations:
    frame = ForwardPassMetrics(
        worker_id="w0",
        queued_requests=QueuedRequestMetrics(num_prefill_requests=requests),
    )
    return FpmObservations(decode={("w0", 0): frame})


def test_demand_step_sizes_the_scale_up_for_the_arrival_rate():
    bench = Bench({"load": {"demand_step": True}}, ready=2)
    assert bench.st._scale_up_target(2, TTFT) == 3  # no rate yet
    bench.run(4, started=500.0)  # 100 req/s, 20 req/s per replica
    assert bench.st._scale_up_target(2, TTFT) == 5
    bench.st._load_fpm_observations = _queued(300)  # + 300 / 30 s
    assert bench.st._scale_up_target(2, TTFT) == 6
    assert bench.st._scale_up_target(7, TTFT) == 8  # never less than one more
    bench.run(4, started=5000.0)
    assert bench.st._scale_up_target(2, TTFT) == 6  # at most 4 more


def test_demand_step_counts_on_the_sizing_utilization():
    bench = Bench(
        {"load": {"demand_step": True, "sizing_utilization": 0.8}}, ready=2
    ).run(4, started=250.0)
    assert bench.st._scale_up_target(2, TTFT) == 4  # ceil(50 / 16)


def test_demand_step_without_capacity_adds_one_replica():
    bench = Bench({"load": {"demand_step": True}}, ready=2, capacity=None)
    bench.run(4, started=500.0)
    assert bench.st._scale_up_target(2, TTFT) == 3


def test_scale_down_floor_keeps_capacity_for_the_recent_peak():
    bench = Bench({"load": {"scale_down_floor": True}})
    bench.run(2, started=200.0).run(10, started=10.0)  # a 10 s burst of 40 req/s
    assert bench.st._scale_down_allowed(3, "decode")  # 2 * 20 >= 40
    assert not bench.st._scale_down_allowed(2, "decode")
    assert bench.signals.take_notes()["floor_decode"] == {"peak": 40.0, "n": 2}
    bench.run(60, started=10.0)  # the burst leaves the 300 s history
    assert bench.st._scale_down_allowed(2, "decode")


def test_scale_down_floor_needs_a_capacity_estimate():
    bench = Bench({"load": {"scale_down_floor": True}}, capacity=None)
    bench.run(12, started=200.0)
    assert bench.st._scale_down_allowed(2, "decode")


def test_scale_down_floor_holds_an_idle_pool():
    fleet = ThroughputFleet(
        "agg",
        decode=3,
        enable_throughput_scaling=False,
        burst_scaling={"load": {"scale_down_floor": True}},
        throughput_target_utilization=1.0,
    )
    fleet.models["decode"].set(20.0)
    signals = LiveSignals(scrape_interval_s=STEP, sla_ttft_ms=500.0, sla_itl_ms=50.0)
    fleet.st.live_signals = signals
    fleet.st._burst_observe_shape(1000.0, 100.0, None)
    for scrape in range(1, 13):
        signals.add_counts(scrape * STEP, 250.0, 250.0)  # 50 req/s
    signals.advance(65.0)
    # Every engine is idle at the tick, yet 2 replicas serve only 40 req/s.
    assert not fleet.tick(idle=("decode",)).changed
    fleet.st.live_signals = None
    assert fleet.tick(idle=("decode",)).decision == (None, 2)


# ----------------------------------------------------------------------
# Throughput loop
# ----------------------------------------------------------------------


def _throughput_fleet(burst: dict[str, Any], **config: Any) -> ThroughputFleet:
    config.setdefault("throughput_target_utilization", 0.8)
    fleet = ThroughputFleet("agg", decode=2, burst_scaling=burst, **config)
    fleet.models["decode"].set(10.0)
    fleet.st.live_signals = LiveSignals(
        scrape_interval_s=STEP, sla_ttft_ms=5000.0, sla_itl_ms=50.0
    )
    return fleet


def _feed_interval(
    fleet: ThroughputFleet,
    start_s: float,
    started: Sequence[float],
    ttft: Sequence[tuple[float, float]] = (),
    itl_ms: Optional[float] = None,
    isl: Sequence[tuple[float, float]] = SHORT,
) -> None:
    """Feed the scrapes of one throughput interval that starts at ``start_s``
    and show them to the planner."""
    signals = fleet.st.live_signals
    assert signals is not None
    for i, count in enumerate(started):
        now = start_s + (i + 1) * STEP
        signals.add_counts(now, count, count)
        for value, weight in ttft:
            signals.observe("ttft", now, value, weight)
        for tokens, weight in isl:
            signals.observe("isl", now, tokens, weight)
            signals.add_mean("isl", now, weight, tokens * weight)
            signals.add_mean("osl", now, weight, 100.0 * weight)
        if itl_ms is not None:
            signals.add_mean("itl", now, 1000.0, itl_ms)
    signals.advance(start_s + (len(started) + 1) * STEP)


def test_peak_demand_sizes_for_the_burst_inside_the_interval():
    fleet = _throughput_fleet({"throughput": {"peak_demand": True}})
    # 20 req/s on average, 50 req/s for 10 s.
    _feed_interval(fleet, 0.0, [250.0, 250.0] + [70.0] * 10)
    fleet.st.observe_clock(65.0)
    assert fleet.st._burst_demand(20.0) == pytest.approx(50.0)
    assert fleet.st._burst_demand(80.0) == 80.0  # the prediction is higher
    fleet.now = INTERVAL_S
    tick = fleet.tick(arrivals=rps(20.0))  # the throughput tick of the interval
    assert tick.decision == (None, 7) and fleet.floors[1] == 7  # ceil(50 / 8)
    note = fleet.st.live_signals.take_notes()["peak_demand"]
    assert note["predicted"] == 20.0 and note["peak"] == 50.0
    # Without the option the same interval is sized for its mean.
    plain = _throughput_fleet({})
    _feed_interval(plain, 0.0, [250.0, 250.0] + [70.0] * 10)
    plain.now = INTERVAL_S
    assert plain.tick(arrivals=rps(20.0)).decision == (None, 3)


def test_peak_demand_window_sets_how_short_a_burst_counts():
    block = {"peak_demand": True, "peak_demand_window_seconds": 30.0}
    fleet = _throughput_fleet({"throughput": block})
    _feed_interval(fleet, 0.0, [250.0, 250.0] + [70.0] * 10)
    fleet.st.observe_clock(65.0)
    # 780 requests in the best 30 s window.
    assert fleet.st._burst_demand(20.0) == pytest.approx(26.0)


def _feedback(**options: Any) -> dict[str, Any]:
    block = {"sla_feedback": True, "sla_feedback_feasibility": False, **options}
    return {"throughput": block}


BAD = [(0.1, 80), (9.0, 20)]  # 20 % above the 5 s SLA of the stub fleet
GOOD = [(0.1, 100)]


def _interval(fleet: ThroughputFleet, index: int, **kw: Any) -> float:
    """Run throughput interval ``index`` with the given observations and
    return the utilization in force after it."""
    start = index * INTERVAL_S
    _feed_interval(fleet, start, [100.0] * 12, **kw)
    fleet.st.observe_clock(start + INTERVAL_S + STEP)
    fleet.st._burst_feedback_update()
    return fleet.st._target_utilization()


def test_sla_feedback_lowers_the_utilization_on_misses():
    fleet = _throughput_fleet(_feedback())
    assert fleet.st._target_utilization() == 0.8
    assert _interval(fleet, 0, ttft=BAD) == pytest.approx(0.8 * 0.93)
    # The two builtin consumers of a throughput tick update it once.
    fleet.st._burst_feedback_update()
    assert fleet.st._target_utilization() == pytest.approx(0.8 * 0.93)
    assert _interval(fleet, 1, ttft=BAD) == pytest.approx(0.8 * 0.93**2)
    # More replicas for the same demand.
    assert fleet.st._replicas_for(80.0, 10.0) == 12  # ceil(80 / 6.92)


def test_sla_feedback_is_bounded_below():
    fleet = _throughput_fleet(_feedback(sla_feedback_min_utilization=0.7))
    for index in range(4):
        _interval(fleet, index, ttft=BAD)
    assert fleet.st._target_utilization() == 0.7


def test_sla_feedback_recovers_slowly_and_only_to_the_configured_target():
    fleet = _throughput_fleet(_feedback(sla_feedback_hold_seconds=0.0))
    _interval(fleet, 0, ttft=BAD)
    low = 0.8 * 0.93
    assert _interval(fleet, 1, ttft=GOOD, itl_ms=30.0) == pytest.approx(low)
    assert _interval(fleet, 2, ttft=GOOD, itl_ms=30.0) == pytest.approx(low + 0.02)
    for index in range(3, 8):
        _interval(fleet, index, ttft=GOOD, itl_ms=30.0)
    assert fleet.st._target_utilization() == 0.8


def test_sla_feedback_holds_after_a_decrease():
    fleet = _throughput_fleet(_feedback())  # 1800 s hold
    _interval(fleet, 0, ttft=BAD)
    for index in range(1, 6):
        assert _interval(fleet, index, ttft=GOOD, itl_ms=30.0) == pytest.approx(
            0.8 * 0.93
        )


def test_sla_feedback_reacts_to_the_mean_itl():
    fleet = _throughput_fleet(_feedback())
    assert _interval(fleet, 0, ttft=GOOD, itl_ms=60.0) == pytest.approx(0.8 * 0.93)
    off = _throughput_fleet(_feedback(sla_feedback_itl=False))
    assert _interval(off, 0, ttft=GOOD, itl_ms=60.0) == 0.8


def test_sla_feedback_ignores_misses_while_replicas_were_starting():
    fleet = _throughput_fleet(_feedback())
    fleet.st.observe_worker_counts(
        WorkerCounts(
            ready_num_prefill=0,
            ready_num_decode=2,
            expected_num_prefill=0,
            expected_num_decode=3,
        )
    )
    assert _interval(fleet, 0, ttft=BAD) == 0.8
    assert _interval(fleet, 1, ttft=BAD) == pytest.approx(0.8 * 0.93)


def test_sla_feedback_needs_enough_requests():
    fleet = _throughput_fleet(_feedback(sla_feedback_min_requests=5000))
    assert _interval(fleet, 0, ttft=BAD) == 0.8


def test_sla_feedback_does_not_chase_misses_no_fleet_size_can_fix():
    def fleet_with(feasibility: bool) -> ThroughputFleet:
        fleet = _throughput_fleet(
            _feedback(sla_feedback_feasibility=feasibility), ttft_ms=500.0
        )
        fleet.st.live_signals = LiveSignals(
            scrape_interval_s=STEP, sla_ttft_ms=500.0, sla_itl_ms=50.0
        )
        fleet.models["decode"].estimate_idle_prefill_time = (  # type: ignore[attr-defined]
            lambda isl, kv_hit_rate=None: isl * 1.6e-5
        )
        return fleet

    kw = dict(ttft=[(0.1, 80), (1.0, 20)], isl=[(1000.0, 80), (40000.0, 20)])
    assert _interval(fleet_with(True), 0, **kw) == 0.8
    assert _interval(fleet_with(False), 0, **kw) == pytest.approx(0.8 * 0.93)
