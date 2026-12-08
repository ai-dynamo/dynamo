# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``PrometheusSignalFeeder``: the frontend series read from Prometheus."""

from datetime import datetime
from typing import Any, Callable, Optional

import pytest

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
    """Answers the range query from cumulative series given as functions of
    the wall time; a series is absent where its function returns None."""

    def __init__(self) -> None:
        self.series: list[
            tuple[dict[str, str], Callable[[float], Optional[float]]]
        ] = []
        self.queries: list[tuple[str, float, float, str]] = []
        self.fail = False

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
        self.queries.append((query, start, end, step))
        if self.fail:
            raise ConnectionError("prometheus is down")
        out = []
        for metric, value in self.series:
            values = []
            t = start
            while t <= end + 1e-6:
                v = value(t)
                if v is not None:
                    values.append([t, str(v)])
                t += STEP
            if values:
                out.append({"metric": dict(metric), "values": values})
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
    prom.add(burst_signals.COMPLETED, _rate(3.0))
    feeder = _feeder(prom)
    signals = feeder.refresh(T0, MODEL)
    # The lifetime count of the counter is the baseline, not an increase.
    assert signals.rate("started", 30.0) == pytest.approx(4.0)
    assert signals.rate("completed", 10.0) == pytest.approx(3.0)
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
    # Per second: 6 requests <= 0.1 s, 2 in (0.1, 0.47], 1 in (0.47, 1], 1 above.
    for le, per_second in zip(TTFT_LES, (6.0, 8.0, 9.0, 10.0)):
        prom.add(f"{burst_signals.TTFT}_bucket", _rate(per_second), le=le)
    prom.add(f"{burst_signals.TTFT}_count", _rate(10.0))
    prom.add(f"{burst_signals.TTFT}_sum", _rate(3.0))
    signals = _feeder(prom).refresh(T0, MODEL)
    assert signals.ttft_edges_s == (0.1, 0.47, 1.0)
    hist = signals.hist("ttft", 30.0)
    assert hist is not None and hist.count == pytest.approx(300.0)
    assert hist.miss_share(0.5) == pytest.approx(0.2)
    assert hist.share_above(1.0) == pytest.approx(0.1)


def test_means_and_input_length_histogram():
    prom = FakePrometheus()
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
        for le, per_second in zip(TTFT_LES, (6.0, 8.0, 9.0, 10.0)):
            prom.add(f"{burst_signals.TTFT}_bucket", _rate(per_second), le=le, pod=pod)
    for le in ("0.5", "+Inf"):
        prom.add(f"{burst_signals.TTFT}_bucket", _rate(50.0), le=le, pod="frontend-2")
    prom.add(f"{burst_signals.TTFT}_count", _rate(20.0))
    with caplog.at_level("WARNING"):
        signals = _feeder(prom).refresh(T0, MODEL)
    assert "disagree on the bucket edges" in caplog.text
    hist = signals.hist("ttft", 30.0)
    assert hist is not None and hist.edges == (0.1, 0.47, 1.0)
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
