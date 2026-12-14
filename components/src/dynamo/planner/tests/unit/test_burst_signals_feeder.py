# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``PrometheusSignalFeeder``: the frontend series read from Prometheus."""

from datetime import datetime
from typing import Any, Callable, Optional

import pytest
import requests
from prometheus_api_client import PrometheusApiClientException

from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.monitoring import burst_signals
from dynamo.planner.monitoring.burst_signals import PrometheusSignalFeeder

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

STEP = 5.0
T0 = 1_000_000.0  # a wall time on the scrape grid
MODEL = "Meta/Llama"
TTFT_LES = ("0.1", "0.47", "1", "+Inf")


class FakePrometheus:
    """Answers the range queries from cumulative series given as functions of
    the wall time; a series is absent where its function returns None.

    ``scraped_at`` gives the time of the newest scrape at a wall time: a grid
    point returns the values of that scrape, as Prometheus does. By default
    every grid point is a scrape. ``pod_scraped_at`` gives it for the series
    of one pod. ``up`` gives the ``up`` of a pod at a wall time; a pod
    without one is not a scrape target. ``after_query`` is called with each
    query that was answered.
    """

    def __init__(self) -> None:
        self.series: list[
            tuple[dict[str, str], Callable[[float], Optional[float]]]
        ] = []
        self.queries: list[tuple[str, float, float, str]] = []
        self.fail = False
        self.scraped_at: Callable[[float], float] = lambda t: t
        self.pod_scraped_at: dict[str, Callable[[float], float]] = {}
        self.up: dict[str, Callable[[float], Optional[float]]] = {}
        self.after_query: Callable[[str], None] = lambda query: None

    def add(self, name: str, value: Callable[[float], Optional[float]], **labels: str):
        metric = {
            "__name__": name,
            "model": MODEL.lower(),
            "dynamo_namespace": "ns",
            "pod": "frontend-0",
            **labels,
        }
        self.series.append((metric, value))

    def custom_query_range(
        self, query: str, start_time: datetime, end_time: datetime, step: str
    ) -> list[dict[str, Any]]:
        start, end = start_time.timestamp(), end_time.timestamp()
        scrape_times = query.startswith(
            "max by (model, job, instance, pod) (timestamp("
        )
        health = query.startswith("max by (job, instance, pod) (up) and on ")
        if not scrape_times and not health:
            self.queries.append((query, start, end, step))
        if self.fail:
            raise requests.ConnectionError("prometheus is down")
        try:
            if health:
                return self._up(start, end)
            return self._series(scrape_times, query, start, end)
        finally:
            self.after_query(query)

    def _up(self, start: float, end: float) -> list[dict[str, Any]]:
        out = []
        for pod, up in self.up.items():
            values = []
            t = start
            while t <= end + 1e-6:
                if (v := up(t)) is not None:
                    values.append([t, str(v)])
                t += STEP
            if values:
                out.append({"metric": {"pod": pod}, "values": values})
        return out

    def _series(
        self, scrape_times: bool, query: str, start: float, end: float
    ) -> list[dict[str, Any]]:
        if scrape_times and "__name__" in query:
            # ``timestamp()`` drops the metric name, and Prometheus refuses
            # the series that then differ in nothing.
            raise PrometheusApiClientException(
                "vector cannot contain metrics with the same labelset"
            )
        out = []
        # The scrape time at each grid point, per model and scrape target.
        newest: dict[tuple[tuple[str, str], ...], dict[float, str]] = {}
        for metric, value in self.series:
            if scrape_times and metric["__name__"] != burst_signals.STARTED:
                continue
            scraped_at = self.pod_scraped_at.get(metric["pod"], self.scraped_at)
            values = []
            t = start
            while t <= end + 1e-6:
                v = value(scraped_at(t))
                if v is not None:
                    values.append([t, str(v)])
                t += STEP
            if values:
                out.append({"metric": dict(metric), "values": values})
                scrape_target = tuple(
                    (label, metric[label])
                    for label in ("model", "job", "instance", "pod")
                    if label in metric
                )
                times = newest.setdefault(scrape_target, {})
                for at, _ in values:
                    times.setdefault(at, str(scraped_at(at)))
        if scrape_times:
            return [
                {"metric": dict(scrape_target), "values": sorted(times.items())}
                for scrape_target, times in newest.items()
            ]
        return out


def _feeder(prom: FakePrometheus, **signals: Any) -> PrometheusSignalFeeder:
    config = PlannerConfig.model_validate(
        {
            "mode": "agg",
            "optimization_target": "sla",
            "namespace": "ns",
            "ttft_ms": 500.0,
            "itl_ms": 50.0,
            "burst_scaling": {
                "signals": {"backfill_seconds": 60.0, **signals},
                "throughput": {"peak_demand": True},
            },
        }
    )
    return PrometheusSignalFeeder(config, prom)


def _rate(per_second: float, start: float = 0.0) -> Callable[[float], float]:
    """A counter that has always grown by ``per_second``."""
    return lambda t: start + per_second * (t - T0 + 1000.0)


def test_one_query_selects_every_series_of_the_namespace():
    prom = FakePrometheus()
    feeder = _feeder(prom)
    feeder.refresh(T0, MODEL)
    assert len(prom.queries) == 1
    query, start, end, step = prom.queries[0]
    assert step == "5s"
    assert 'dynamo_namespace="ns"' in query
    for name in burst_signals.SERIES:
        assert name.removeprefix("dynamo_frontend_") in query
    # Backfill, and the newest grid point read is one scrape old.
    assert end == T0 - STEP
    assert start == T0 - STEP - 60.0


def test_counters_become_rates_from_the_first_tick():
    prom = FakePrometheus()
    prom.add(burst_signals.STARTED, _rate(4.0))
    feeder = _feeder(prom)
    signals = feeder.refresh(T0, MODEL)
    # The lifetime count of the counter is the baseline, not an increase.
    assert signals.rate("started", 30.0) == pytest.approx(4.0)
    stats = signals.rolling_rate_stats("started", 10.0, 60.0)
    assert stats is not None and stats.max == pytest.approx(4.0)


def test_later_refreshes_read_only_the_new_grid_points():
    prom = FakePrometheus()
    prom.add(burst_signals.STARTED, _rate(4.0))
    feeder = _feeder(prom)
    feeder.refresh(T0, MODEL)
    feeder.refresh(T0 + 2.0, MODEL)  # no new grid point: no query
    assert len(prom.queries) == 1
    signals = feeder.refresh(T0 + 10.0, MODEL)
    _query, start, end, _step = prom.queries[1]
    assert (start, end) == (T0 - STEP, T0 + STEP)
    assert signals.rate("started", 60.0) == pytest.approx(4.0)


def test_counter_reset_and_new_pod_count_from_zero():
    prom = FakePrometheus()
    restart = T0 + 12.0

    def restarting(t: float) -> float:
        return 5000.0 + 2.0 * (t - T0) if t < restart else 2.0 * (t - restart)

    prom.add(burst_signals.STARTED, restarting)
    # A second frontend pod comes up at T0 + 20 and serves 1 req/s.
    prom.add(
        burst_signals.STARTED,
        lambda t: None if t < T0 + 20.0 else 1.0 * (t - T0 - 20.0),
        pod="frontend-1",
    )
    feeder = _feeder(prom)
    feeder.refresh(T0, MODEL)
    signals = feeder.refresh(T0 + 60.0, MODEL)
    # 2 req/s throughout, less the 4 requests counted between the last
    # scrape and the restart, plus the new pod's 1 req/s over 35 s.
    assert signals.increase("started", 55.0) == pytest.approx(2.0 * 55 - 4.0 + 35.0)


def test_other_models_are_ignored():
    prom = FakePrometheus()
    prom.add(burst_signals.STARTED, _rate(4.0))
    prom.add(burst_signals.STARTED, _rate(100.0), model="other", pod="frontend-9")
    signals = _feeder(prom).refresh(T0, MODEL)
    assert signals.rate("started", 30.0) == pytest.approx(4.0)


def test_histograms_use_the_le_labels():
    prom = FakePrometheus()
    prom.add(burst_signals.STARTED, _rate(10.0))
    # Per second: 6 requests <= 0.1 s, 2 in (0.1, 0.47], 1 in (0.47, 1], 1 above.
    for le, per_second in zip(TTFT_LES, (6.0, 8.0, 9.0, 10.0)):
        prom.add(f"{burst_signals.TTFT}_bucket", _rate(per_second), le=le)
    prom.add(f"{burst_signals.TTFT}_count", _rate(10.0))
    signals = _feeder(prom).refresh(T0, MODEL)
    assert signals.ttft_edges_s == (0.1, 0.47, 1.0)
    hist = signals.hist("ttft", 30.0)
    assert hist is not None and hist.count == pytest.approx(300.0)
    assert hist.miss_share(0.5) == pytest.approx(0.2)
    assert hist.share_above(1.0) == pytest.approx(0.1)


def test_ended_requests_are_counted_by_status():
    prom = FakePrometheus()
    prom.add(burst_signals.STARTED, _rate(10.0))
    # Per second: eight requests succeed, one fails and one is cancelled.
    for per_second, status, error_type in (
        (8.0, "success", "none"),
        (1.0, "error", "internal"),
        (1.0, "error", "cancelled"),
    ):
        prom.add(
            burst_signals.ENDED,
            _rate(per_second),
            endpoint="chat_completions",
            request_type="stream",
            status=status,
            error_type=error_type,
        )
    signals = _feeder(prom).refresh(T0, MODEL)

    newest = signals.scrape_bin(signals.readable_bins() - 1)
    assert newest.ended == pytest.approx(50.0)
    assert newest.completed == pytest.approx(40.0)


def test_means_and_input_length_histogram():
    prom = FakePrometheus()
    prom.add(burst_signals.STARTED, _rate(10.0))
    prom.add(f"{burst_signals.ITL}_count", _rate(1000.0))
    prom.add(f"{burst_signals.ITL}_sum", _rate(40.0))  # 40 ms per gap
    prom.add(f"{burst_signals.ISL}_count", _rate(10.0))
    prom.add(f"{burst_signals.ISL}_sum", _rate(30000.0))
    prom.add(f"{burst_signals.OSL}_count", _rate(10.0))
    prom.add(f"{burst_signals.OSL}_sum", _rate(1500.0))
    for le, per_second in (("3600", 9.0), ("63000", 10.0), ("+Inf", 10.0)):
        prom.add(f"{burst_signals.ISL}_bucket", _rate(per_second), le=le)
    signals = _feeder(prom).refresh(T0, MODEL)
    assert signals.mean_itl_ms(15.0) == pytest.approx(40.0)
    assert signals.shape(60.0) == (pytest.approx(3000.0), pytest.approx(150.0))
    hist = signals.hist("isl", 60.0)
    assert hist is not None and hist.edges == (3600.0, 63000.0)
    assert hist.share_above(3600.0) == pytest.approx(0.1)


def test_pods_with_other_bucket_edges_are_ignored(caplog):
    prom = FakePrometheus()
    for pod in ("frontend-0", "frontend-1"):
        prom.add(burst_signals.STARTED, _rate(10.0), pod=pod)
        for le, per_second in zip(TTFT_LES, (6.0, 8.0, 9.0, 10.0)):
            prom.add(f"{burst_signals.TTFT}_bucket", _rate(per_second), le=le, pod=pod)
        prom.add(f"{burst_signals.TTFT}_count", _rate(10.0), pod=pod)
    # A third pod with other edges serves 50 fast requests per second.
    for le in ("0.5", "+Inf"):
        prom.add(f"{burst_signals.TTFT}_bucket", _rate(50.0), le=le, pod="frontend-2")
    prom.add(f"{burst_signals.TTFT}_count", _rate(50.0), pod="frontend-2")
    with caplog.at_level("WARNING"):
        signals = _feeder(prom).refresh(T0, MODEL)
    assert "disagree on the bucket edges" in caplog.text
    hist = signals.hist("ttft", 30.0)
    assert hist is not None and hist.edges == (0.1, 0.47, 1.0)
    # Its count is left out with its buckets: its requests are not misses.
    assert hist.count == pytest.approx(600.0)
    assert hist.miss_share(0.5) == pytest.approx(0.2)


def test_failed_query_keeps_the_series_and_turns_them_stale(caplog):
    prom = FakePrometheus()
    prom.add(burst_signals.STARTED, _rate(4.0))
    feeder = _feeder(prom, max_staleness_seconds=30.0)
    signals = feeder.refresh(T0, MODEL)
    prom.fail = True
    with caplog.at_level("WARNING"):
        feeder.refresh(T0 + 20.0, MODEL)
    assert "range query failed" in caplog.text
    assert not signals.stale
    assert signals.rate("started", 30.0) == pytest.approx(4.0)
    feeder.refresh(T0 + 40.0, MODEL)
    assert signals.stale
    # Prometheus is back: the gap is read in one query, nothing is lost.
    prom.fail = False
    feeder.refresh(T0 + 45.0, MODEL)
    assert not signals.stale
    assert signals.increase("started", 60.0) == pytest.approx(240.0)


def test_unknown_model_reads_nothing():
    prom = FakePrometheus()
    prom.add(burst_signals.STARTED, _rate(4.0))
    feeder = _feeder(prom)
    signals = feeder.refresh(T0, None)
    assert prom.queries == []
    assert signals.rate("started", 30.0) is None
    signals = feeder.refresh(T0 + 5.0, MODEL)
    assert signals.rate("started", 30.0) == pytest.approx(4.0)


def test_long_outage_starts_over_from_a_backfill():
    prom = FakePrometheus()
    prom.add(burst_signals.STARTED, _rate(4.0))
    feeder = _feeder(prom)
    feeder.refresh(T0, MODEL)
    later = T0 + 5 * 3600.0
    signals = feeder.refresh(later, MODEL)
    _query, start, end, _step = prom.queries[-1]
    assert end == later - STEP and start == end - 60.0
    assert signals.rate("started", 30.0) == pytest.approx(4.0)


def test_long_outage_stays_stale_until_a_query_reads_samples():
    prom = FakePrometheus()
    prom.add(burst_signals.STARTED, _rate(4.0))
    # A backfill shorter than max_staleness_seconds: starting over must not
    # move the series forward before a query has read samples.
    feeder = _feeder(prom, backfill_seconds=0.0, max_staleness_seconds=30.0)
    signals = feeder.refresh(T0, MODEL)
    later = T0 + 5 * 3600.0
    prom.fail = True
    feeder.refresh(later, MODEL)
    assert signals.stale
    # Prometheus answers, without a sample of the model.
    prom.fail = False
    series, prom.series = prom.series, []
    feeder.refresh(later + 5.0, MODEL)
    assert signals.stale
    prom.series = series
    feeder.refresh(later + 10.0, MODEL)
    assert not signals.stale
    # The first sample after the outage sets the level only.
    assert not signals.increase("started", 30.0)
    feeder.refresh(later + 20.0, MODEL)
    assert signals.rate("started", 10.0) == pytest.approx(4.0)


def test_a_new_series_of_a_scraped_frontend_counts_from_zero():
    prom = FakePrometheus()
    labels = {"endpoint": "chat_completions", "request_type": "stream"}
    prom.add(burst_signals.STARTED, _rate(8.0), **labels)
    prom.add(
        burst_signals.ENDED, _rate(8.0), status="success", error_type="none", **labels
    )
    # The first requests that end with this error type create its series:
    # 100 of them between the scrapes of T0 + 5 and T0 + 10.
    prom.add(
        burst_signals.ENDED,
        lambda t: None if t < T0 + 10.0 else 100.0,
        status="error",
        error_type="overloaded",
        **labels,
    )
    feeder = _feeder(prom)
    feeder.refresh(T0, MODEL)
    signals = feeder.refresh(T0 + 20.0, MODEL)

    burst = signals.scrape_bin(signals.bin_of(T0 + 10.0 - signals.origin_s))
    assert (burst.ended, burst.completed) == pytest.approx((140.0, 40.0))
    after = signals.scrape_bin(signals.bin_of(T0 + 15.0 - signals.origin_s))
    assert (after.ended, after.completed) == pytest.approx((40.0, 40.0))


def test_a_grid_point_holds_the_scrape_before_it():
    prom = FakePrometheus()
    prom.add(burst_signals.STARTED, _rate(4.0))
    # Scrapes at 1, 6, 11 s ... of the grid: each grid point returns the
    # values of a scrape that is 4 s older.
    prom.scraped_at = lambda t: (t - 1.0) // STEP * STEP + 1.0
    feeder = _feeder(prom)
    feeder.refresh(T0, MODEL)
    signals = feeder.refresh(T0 + 19.8, MODEL)

    assert not signals.stale
    assert signals.rate("started", 30.0) == pytest.approx(4.0)
    # The newest grid point read is the one of T0 + 10, scraped at T0 + 6.
    assert signals.readable_lag_s == pytest.approx(9.8)


def test_stalled_ingestion_is_not_read_as_intervals_without_traffic():
    prom = FakePrometheus()
    prom.add(burst_signals.STARTED, _rate(4.0))
    # Prometheus answers, but ingests no scrape between T0 + 10 and T0 + 50:
    # the grid points in between return the scrape of T0 + 10.
    prom.scraped_at = lambda t: t if t >= T0 + 50.0 else min(t, T0 + 10.0)
    feeder = _feeder(prom, max_staleness_seconds=30.0)
    feeder.refresh(T0, MODEL)
    signals = feeder.refresh(T0 + 30.0, MODEL)
    # Fed up to the last scrape: the rate is that of the frontend.
    assert signals.rate("started", 30.0) == pytest.approx(4.0)
    assert signals.readable_lag_s == pytest.approx(20.0)
    signals = feeder.refresh(T0 + 45.0, MODEL)
    assert signals.stale
    # Scrapes arrive again: the requests of the gap are spread over it, so
    # the first scrape after it is not read as a burst.
    signals = feeder.refresh(T0 + 60.0, MODEL)
    assert not signals.stale
    assert signals.increase("started", 60.0) == pytest.approx(240.0)
    assert signals.rate("started", 10.0) == pytest.approx(4.0)
    assert signals.rate("started", 30.0) == pytest.approx(4.0)


def test_a_stalled_scrape_of_one_frontend_is_not_read_as_a_drop_in_traffic():
    prom = FakePrometheus()
    prom.add(burst_signals.STARTED, _rate(1.0), pod="frontend-0")
    prom.add(burst_signals.STARTED, _rate(3.0), pod="frontend-1")
    # frontend-1 serves most requests and is not scraped between T0 + 10 and
    # T0 + 40, while Prometheus keeps returning its last scrape.
    prom.pod_scraped_at["frontend-1"] = (
        lambda t: t if t >= T0 + 40.0 else min(t, T0 + 10.0)
    )
    feeder = _feeder(prom, max_staleness_seconds=20.0)
    feeder.refresh(T0, MODEL)
    signals = feeder.refresh(T0 + 35.0, MODEL)
    # Nothing is fed past the last scrape of every frontend: the series turn
    # stale, and the rate they hold is that of both frontends.
    assert signals.stale
    assert signals.readable_lag_s == pytest.approx(25.0)
    assert signals.rate("started", 30.0) == pytest.approx(4.0)
    signals = feeder.refresh(T0 + 50.0, MODEL)
    assert not signals.stale
    assert signals.rate("started", 30.0) == pytest.approx(4.0)
    assert signals.rate("started", 10.0) == pytest.approx(4.0)


def _failing_scrape(prom, until=None):
    """frontend-0 serves 1 request/s and frontend-1 serves 3. Prometheus
    fails to scrape frontend-1 after T0 + 10, up to ``until``: its series
    are stale and its ``up`` is 0."""
    failing = lambda t: t > T0 + 10.0 and (until is None or t < until)  # noqa: E731
    prom.add(burst_signals.STARTED, _rate(1.0), pod="frontend-0")
    prom.add(
        burst_signals.STARTED,
        lambda t: None if failing(t) else _rate(3.0)(t),
        pod="frontend-1",
    )
    prom.up["frontend-0"] = lambda t: 1.0
    prom.up["frontend-1"] = lambda t: 0.0 if failing(t) else 1.0


def test_a_frontend_whose_scrape_fails_is_waited_for():
    prom = FakePrometheus()
    _failing_scrape(prom, until=T0 + 30.0)
    feeder = _feeder(prom)
    feeder.refresh(T0, MODEL)
    signals = feeder.refresh(T0 + 25.0, MODEL)
    # Nothing is fed past the last scrape of both frontends.
    assert signals.readable_lag_s == pytest.approx(15.0)
    assert signals.rate("started", 10.0) == pytest.approx(4.0)
    signals = feeder.refresh(T0 + 40.0, MODEL)
    # The requests frontend-1 served meanwhile are counted where it served them.
    assert signals.readable_lag_s == pytest.approx(5.0)
    assert signals.rate("started", 10.0) == pytest.approx(4.0)
    assert signals.rate("started", 30.0) == pytest.approx(4.0)


def test_a_frontend_whose_scrape_keeps_failing_is_left_out_after_a_while():
    prom = FakePrometheus()
    _failing_scrape(prom)
    feeder = _feeder(prom, max_staleness_seconds=30.0)
    feeder.refresh(T0, MODEL)
    assert feeder.refresh(T0 + 40.0, MODEL).readable_lag_s == pytest.approx(30.0)
    # 30 s after its last sample the series go on without it.
    signals = feeder.refresh(T0 + 50.0, MODEL)
    assert signals.readable_lag_s == pytest.approx(5.0)
    assert signals.rate("started", 10.0) == pytest.approx(1.0)


def test_a_scrape_ingested_between_the_queries_is_read_at_the_next_refresh():
    prom = FakePrometheus()
    prom.add(burst_signals.STARTED, _rate(4.0))
    # The scrape of T0 + 10 is ingested late: until then that grid point
    # returns the scrape of T0 + 5.
    prom.scraped_at = lambda t: T0 + 5.0 if T0 + 10.0 <= t < T0 + 15.0 else t
    feeder = _feeder(prom)
    feeder.refresh(T0, MODEL)

    def ingest(query):
        prom.scraped_at = lambda t: t

    # It arrives between the queries of this refresh.
    prom.after_query = ingest
    signals = feeder.refresh(T0 + 15.0, MODEL)
    # The grid point is not fed from a value its scrape time was not read
    # with: the newest interval fed is the one before it.
    assert signals.readable_lag_s == pytest.approx(10.0)
    assert signals.rate("started", 10.0) == pytest.approx(4.0)
    signals = feeder.refresh(T0 + 20.0, MODEL)
    assert signals.readable_lag_s == pytest.approx(5.0)
    assert signals.rate("started", 10.0) == pytest.approx(4.0)


def test_a_frontend_that_is_gone_does_not_hold_the_others_back():
    prom = FakePrometheus()
    prom.add(burst_signals.STARTED, _rate(1.0), pod="frontend-0")
    # frontend-1 was removed at T0 + 10: Prometheus returns it no more.
    prom.add(
        burst_signals.STARTED,
        lambda t: _rate(3.0)(t) if t <= T0 + 10.0 else None,
        pod="frontend-1",
    )
    feeder = _feeder(prom)
    feeder.refresh(T0, MODEL)
    signals = feeder.refresh(T0 + 40.0, MODEL)
    assert not signals.stale
    assert signals.rate("started", 10.0) == pytest.approx(1.0)


def test_first_sample_of_a_series_only_sets_its_level():
    prom = FakePrometheus()
    # A frontend that has counted a million requests; Prometheus holds its
    # samples of the last 30 s only (a restart, or a short retention).
    prom.add(
        burst_signals.STARTED,
        lambda t: None if t < T0 - 30.0 else 1e6 + 4.0 * (t - T0),
    )
    feeder = _feeder(prom)
    signals = feeder.refresh(T0, MODEL)
    stats = signals.rolling_rate_stats("started", 10.0, 60.0)
    assert stats is not None and stats.max == pytest.approx(4.0)
    # The same for a pod whose series shows up on a later read.
    prom.add(
        burst_signals.STARTED,
        lambda t: None if t < T0 + 20.0 else 5e5 + 1.0 * (t - T0),
        pod="frontend-1",
    )
    signals = feeder.refresh(T0 + 60.0, MODEL)
    stats = signals.rolling_rate_stats("started", 10.0, 60.0)
    assert stats is not None and stats.max == pytest.approx(5.0)


def test_increase_across_missing_scrapes_is_spread_over_them():
    prom = FakePrometheus()
    # No samples for 60 s (the scrapes failed); the frontend kept serving.
    prom.add(
        burst_signals.STARTED,
        lambda t: None if T0 + 10.0 < t < T0 + 70.0 else 4.0 * (t - T0 + 1000.0),
    )
    feeder = _feeder(prom)
    feeder.refresh(T0, MODEL)
    for now in range(5, 125, 5):
        signals = feeder.refresh(T0 + now, MODEL)
    assert signals.increase("started", 120.0) == pytest.approx(480.0)
    stats = signals.rolling_rate_stats("started", 10.0, 120.0)
    # Not 240 requests in the scrape after the gap.
    assert stats is not None and stats.max == pytest.approx(4.0)


def test_prometheus_outage_does_not_become_a_burst():
    prom = FakePrometheus()
    down = (T0 + 10.0, T0 + 70.0)
    prom.add(
        burst_signals.STARTED,
        lambda t: None if down[0] < t < down[1] else 4.0 * (t - T0 + 1000.0),
    )
    feeder = _feeder(prom, max_staleness_seconds=30.0)
    feeder.refresh(T0, MODEL)
    for now in range(5, 125, 5):
        prom.fail = down[0] < T0 + now < down[1]
        signals = feeder.refresh(T0 + now, MODEL)
    assert not signals.stale
    stats = signals.rolling_rate_stats("started", 10.0, 120.0)
    assert stats is not None and stats.max == pytest.approx(4.0)


def test_no_sample_of_the_model_is_not_zero_traffic():
    prom = FakePrometheus()
    # The model's series end at T0 + 10 (its frontends are gone).
    prom.add(
        burst_signals.STARTED,
        lambda t: None if t > T0 + 10.0 else 4.0 * (t - T0 + 1000.0),
    )
    prom.add(burst_signals.STARTED, _rate(9.0), model="other", pod="frontend-9")
    feeder = _feeder(prom, max_staleness_seconds=30.0)
    signals = feeder.refresh(T0, MODEL)
    signals = feeder.refresh(T0 + 30.0, MODEL)
    assert not signals.stale
    # Fed up to the last sample, not to the end of the query.
    assert signals.rate("started", 30.0) == pytest.approx(4.0)
    signals = feeder.refresh(T0 + 45.0, MODEL)
    assert signals.stale


def test_unexpected_error_is_raised():
    class Broken(FakePrometheus):
        def custom_query_range(self, *args: Any, **kw: Any) -> list[dict[str, Any]]:
            metric = {"__name__": burst_signals.STARTED, "model": MODEL.lower()}
            return [{"metric": metric, "values": 3}]  # not a list of samples

    prom = Broken()
    prom.add(burst_signals.STARTED, _rate(4.0))
    with pytest.raises(TypeError):
        _feeder(prom).refresh(T0, MODEL)
