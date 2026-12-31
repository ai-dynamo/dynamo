# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``ReplaySignalFeeder``: the frontend series emulated from the simulator."""

from typing import Any, Optional

import pytest

from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.offline.replay_signals import ReplaySignalFeeder

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]


def _config(burst: Optional[dict[str, Any]] = None, **fields: Any) -> PlannerConfig:
    return PlannerConfig.model_validate(
        {
            "mode": "agg",
            "optimization_target": "sla",
            "ttft_ms": 500.0,
            "itl_ms": 50.0,
            "burst_scaling": burst or {},
            **fields,
        }
    )


def _feeder(**signals: Any) -> ReplaySignalFeeder:
    burst = {"signals": signals, "load": {"observed_latency": True}}
    feeder = ReplaySignalFeeder.create(_config(burst))
    assert feeder is not None
    return feeder


def _tick(now_s: float, started: float, done: float, isl=3000.0, osl=150.0) -> dict:
    traffic = {"num_req": started, "shape_count": done, "avg_isl": isl, "avg_osl": osl}
    return {"now_ms": now_s * 1000.0, "traffic": traffic}


def _sample(
    start_s: float, end_s: float, pairs, isl=3000.0, osl=151.0, population=None
):
    return {
        "interval_start_ms": start_s * 1000.0,
        "sampled_at_ms": end_s * 1000.0,
        "completion_feedback": {
            "latency_samples": pairs,
            "latency_population": len(pairs) if population is None else population,
        },
        "traffic": {"avg_isl": isl, "avg_osl": osl},
    }


def test_no_feeder_unless_an_option_reads_the_series():
    assert ReplaySignalFeeder.create(_config()) is None
    assert ReplaySignalFeeder.create(_config({"load": {"scale_down_floor": True}}))


def test_tick_counts_become_counters_and_request_shape():
    feeder = _feeder()
    for tick in range(1, 5):
        feeder.observe_tick(_tick(tick * 5.0, started=50.0, done=40.0))
    signals = feeder.signals
    # At 20 s the scrape of 15 s is the newest one read.
    assert signals.rate("started", 15.0) == pytest.approx(10.0)
    # The input length comes with the telemetry, at the first token.
    assert signals.shape(60.0) is None
    feeder.telemetry_callback(_sample(21.0, 21.1, [(300.0, 2.0)]))
    feeder.observe_tick(_tick(30.0, started=50.0, done=40.0))
    assert signals.shape(60.0) == (pytest.approx(3000.0), pytest.approx(150.0))


def test_tick_longer_than_a_scrape_is_spread_over_its_scrapes():
    feeder = _feeder()
    for tick in range(1, 4):
        feeder.observe_tick(_tick(tick * 10.0, started=100.0, done=100.0))
    assert feeder.signals.increase("started", 10.0) == pytest.approx(100.0)
    assert feeder.signals.rate("started", 20.0) == pytest.approx(10.0)


def test_telemetry_completions_become_histogram_counts():
    feeder = _feeder()
    callback = feeder.telemetry_callback
    for interval in range(100):
        start = interval * 0.1
        # One request completes per 100 ms: TTFT 0.2 s or 0.9 s, ITL 2 ms.
        ttft_ms = 900.0 if interval % 4 == 0 else 200.0
        callback(_sample(start, start + 0.1, [(ttft_ms, 2.0)]))
    callback(_sample(10.0, 10.1, []))  # nothing completed: ignored
    feeder.observe_tick(_tick(20.0, started=0.0, done=0.0))
    assert feeder.telemetry_samples == 100
    hist = feeder.signals.hist("ttft", 15.0)
    assert hist is not None and hist.count == pytest.approx(100.0)
    assert hist.miss_share(0.5) == pytest.approx(0.25)
    assert feeder.signals.mean_itl_ms(15.0) == pytest.approx(2.0)
    lengths = feeder.signals.hist("isl", 15.0)
    assert lengths is not None and lengths.count == pytest.approx(100.0)
    assert lengths.share_above(1800.0) == pytest.approx(1.0)
    assert lengths.share_above(3600.0) == pytest.approx(0.0)


def test_ttft_is_back_dated_to_the_first_token():
    feeder = _feeder()
    # Completed at 12.05 s after 150 gaps of 40 ms: first token at 6.05 s.
    feeder.telemetry_callback(_sample(12.0, 12.1, [(300.0, 40.0)]))
    feeder.observe_tick(_tick(25.0, started=0.0, done=0.0))
    signals = feeder.signals
    assert signals.hist("ttft", 15.0).count == 1.0  # scrapes of 5 .. 20 s
    # The frontend observes the input length with the TTFT.
    assert signals.hist("isl", 15.0).count == 1.0
    assert signals.mean_isl(15.0) == pytest.approx(3000.0)
    signals.advance(30.0)
    assert signals.hist("ttft", 15.0).count == 0.0  # scrapes of 10 .. 25 s
    assert signals.hist("isl", 15.0).count == 0.0
    assert signals.mean_isl(15.0) is None
    # The token gaps are spread over the decode, 6.05 .. 12.05 s.
    assert signals.mean_itl_ms(15.0) == pytest.approx(40.0)


def test_sampled_pairs_are_weighted_up_to_the_completions():
    feeder = _feeder()
    pairs = [(200.0, 2.0), (900.0, 2.0)]
    feeder.telemetry_callback(_sample(2.0, 2.1, pairs, population=200))
    feeder.observe_tick(_tick(20.0, started=0.0, done=0.0))
    hist = feeder.signals.hist("ttft", 15.0)
    assert hist is not None and hist.count == pytest.approx(200.0)
    assert hist.miss_share(0.5) == pytest.approx(0.5)


def test_scrape_interval_lag_and_telemetry_interval_follow_the_config():
    signals = {
        "scrape_interval_seconds": 10.0,
        "lag_scrapes": 2,
        "replay_telemetry_interval_ms": 10.0,
    }
    load = {"scale_down_floor": True, "scale_down_floor_window_seconds": 20.0}
    feeder = ReplaySignalFeeder.create(_config({"signals": signals, "load": load}))
    assert feeder is not None
    assert feeder.telemetry_interval_ms == 10.0
    assert feeder.signals.scrape_interval_s == 10.0
    assert feeder.signals.lag_scrapes == 2
