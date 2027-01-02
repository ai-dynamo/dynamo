# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``LiveSignals``: the frontend series of the burst-scaling options."""

import pytest

from dynamo.planner.core.live_signals import (
    DEFAULT_ISL_EDGES,
    DEFAULT_TTFT_EDGES_S,
    LiveSignals,
)

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

STEP = 5.0


def _signals(**kw) -> LiveSignals:
    kw.setdefault("scrape_interval_s", STEP)
    return LiveSignals(**kw)


def _feed_counts(signals: LiveSignals, per_scrape: list[float]) -> float:
    """One entry per scrape interval; returns the time of the last scrape."""
    now = 0.0
    for started in per_scrape:
        now += STEP
        signals.add_started(now, started)
    signals.advance(now)
    return now


def test_default_edges_are_the_frontend_defaults():
    # The largest TTFT edge below a 500 ms SLA and the input-length edge
    # the feasibility guard uses with the default buckets.
    assert 0.47 in DEFAULT_TTFT_EDGES_S and 1.0 in DEFAULT_TTFT_EDGES_S
    assert DEFAULT_TTFT_EDGES_S[0] == 0.0 and DEFAULT_TTFT_EDGES_S[-1] == 480.0
    assert DEFAULT_ISL_EDGES == (
        0.0,
        100.0,
        210.0,
        430.0,
        870.0,
        1800.0,
        3600.0,
        7400.0,
        15000.0,
        31000.0,
        63000.0,
        130000.0,
    )


def test_newest_scrape_is_hidden_by_the_lag():
    signals = _signals(lag_scrapes=1)
    _feed_counts(signals, [10, 20, 30])  # scrapes at 5, 10, 15 s
    # At 15 s the planner reads up to the scrape of 10 s.
    assert signals.increase("started", 10.0) == 30
    assert signals.rate("started", 10.0) == pytest.approx(3.0)
    signals.advance(20.0)
    assert signals.increase("started", 10.0) == 50


def test_started_requests_are_counted_from_one_scrape_on():
    signals = _signals(lag_scrapes=1)
    _feed_counts(signals, [10, 20, 30])  # scrapes at 5, 10, 15 s
    # At 15 s the newest readable scrape is the one of 10 s.
    assert signals.started_over(5.0) == (20, 5.0)
    assert signals.started_over(10.0) == (30, 10.0)
    # A window that is not whole scrapes takes the scrapes that cover it.
    assert signals.started_over(7.0) == (30, 10.0)
    # Two scrapes are readable, whatever the window asks for.
    assert signals.started_over(15.0) == (30, 10.0)


def test_started_requests_are_unknown_before_a_scrape_is_readable():
    signals = _signals(lag_scrapes=1)
    _feed_counts(signals, [10])
    assert signals.started_over(5.0) is None


def test_the_series_are_as_old_as_when_they_were_read_for_one_scrape_interval():
    signals = _signals()
    signals.origin_s = 1000.0
    signals.advance(34.5)
    # A tick uses what it read a moment ago at the time it read it.
    assert signals.time_of_read(1035.5) == 1034.5
    # Series that were not read again are judged by the clock.
    assert signals.time_of_read(1050.5) == 1050.5


def test_window_must_be_fully_readable():
    signals = _signals()
    _feed_counts(signals, [10, 20])
    assert signals.increase("started", 10.0) is None
    assert signals.hist("ttft", 15.0) is None
    assert signals.mean_itl_ms(15.0) is None


@pytest.mark.parametrize("window_s", [7.0, 5.0, 0.0])
def test_window_must_be_whole_scrapes(window_s):
    signals = _signals()
    with pytest.raises(ValueError, match="multiple of the 5 s scrape interval"):
        signals.increase("started", window_s)


def test_rolling_rate_stats():
    signals = _signals()
    _feed_counts(signals, [10, 10, 10, 100, 100, 10, 10, 10, 0])
    stats = signals.rolling_rate_stats("started", 10.0, 30.0)
    assert stats is not None
    # 10 s windows closing at the scrapes of 15 .. 40 s.
    assert stats.n == 6
    assert stats.max == pytest.approx(20.0)  # the two bins of 100
    assert stats.quantile == stats.max
    median = signals.rolling_rate_stats("started", 10.0, 30.0, q=0.5)
    assert median is not None and median.quantile == pytest.approx(6.5)


def test_rolling_rate_stats_use_the_samples_that_exist():
    signals = _signals()
    _feed_counts(signals, [10, 30, 0])
    stats = signals.rolling_rate_stats("started", 10.0, 300.0)
    assert stats is not None and stats.n == 1 and stats.max == pytest.approx(4.0)
    assert signals.rolling_rate_stats("started", 15.0, 300.0) is None


def test_ttft_miss_share_counts_above_the_largest_edge_below_the_sla():
    signals = _signals()
    for scrape in range(1, 5):
        now = scrape * STEP
        for value in (0.1, 0.3, 0.47, 0.48, 2.0):
            signals.observe("ttft", now, value)
    signals.advance(25.0)
    hist = signals.hist("ttft", 15.0)
    assert hist is not None and hist.count == 15
    assert hist.le_edge(0.5) == 0.47
    # 0.47 is inside the bucket ``le=0.47``; 0.48 and 2.0 are above it.
    assert hist.miss_share(0.5) == pytest.approx(0.4)
    assert hist.share_above(1.0) == pytest.approx(0.2)
    assert hist.share_above(0.5) is None  # not a bucket edge


def test_empty_histogram_window_has_no_share():
    signals = _signals()
    signals.advance(30.0)
    hist = signals.hist("ttft", 15.0)
    assert hist is not None and hist.count == 0
    assert hist.miss_share(0.5) is None


def test_histogram_increments_and_edge_change():
    signals = _signals()
    signals.set_edges("ttft", [0.1, 0.5, 1.0])
    for scrape in range(1, 5):
        # 6 below 0.1, 2 in (0.1, 0.5], 1 in (0.5, 1.0], 1 above.
        signals.add_histogram("ttft", scrape * STEP, [6, 2, 1, 1])
    signals.advance(25.0)
    hist = signals.hist("ttft", 15.0)
    assert hist is not None and hist.edges == (0.1, 0.5, 1.0)
    assert hist.count == 30 and hist.cum == (18, 24, 27)
    assert hist.miss_share(0.5) == pytest.approx(0.2)
    with pytest.raises(ValueError, match="bucket increments"):
        signals.add_histogram("ttft", 25.0, [1, 1])
    signals.set_edges("ttft", [0.2, 0.4])
    hist = signals.hist("ttft", 15.0)
    assert hist is not None and hist.count == 0 and hist.edges == (0.2, 0.4)


def test_mean_itl_is_token_weighted_and_spread_over_the_decode():
    signals = _signals()
    # 100 gaps of 40 ms over (0, 10] and 300 gaps of 80 ms over (5, 10].
    signals.add_itl(0.0, 10.0, 0.040, 100)
    signals.add_itl(5.0, 10.0, 0.080, 300)
    signals.advance(20.0)
    assert signals.mean_itl_ms(15.0) == pytest.approx((100 * 40 + 300 * 80) / 400)
    signals.advance(25.0)
    # The window now starts at 5 s: half of the first request's gaps.
    assert signals.mean_itl_ms(15.0) == pytest.approx((50 * 40 + 300 * 80) / 350)


def test_request_shape_is_sum_over_count():
    signals = _signals()
    signals.add_mean("isl", 5.0, 10, 10 * 3000.0)
    signals.add_mean("osl", 5.0, 10, 10 * 150.0)
    signals.add_mean("isl", 10.0, 30, 30 * 1000.0)
    signals.add_mean("osl", 10.0, 30, 30 * 50.0)
    signals.advance(15.0)
    assert signals.shape(60.0) == (pytest.approx(1500.0), pytest.approx(75.0))
    assert signals.mean_isl(60.0) == pytest.approx(1500.0)
    assert _signals().shape(60.0) is None
    assert _signals().mean_isl(60.0) is None


def test_only_fed_bins_are_readable_and_a_long_gap_is_stale():
    signals = _signals(max_staleness_s=30.0)
    for scrape in range(1, 7):
        signals.add_started(scrape * STEP, 10)
    signals.advance(35.0, fed_until_s=30.0)
    assert not signals.stale
    assert signals.increase("started", 30.0) == 60
    # Nothing new is fed: the readable window does not move with the clock.
    signals.advance(60.0, fed_until_s=30.0)
    assert not signals.stale
    assert signals.increase("started", 30.0) == 60
    signals.advance(65.0, fed_until_s=30.0)
    assert signals.stale
    signals.advance(70.0, fed_until_s=65.0)
    assert not signals.stale


def test_readable_lag_grows_while_the_feeder_is_behind():
    signals = _signals(lag_scrapes=1)
    signals.advance(32.0)
    assert signals.readable_lag_s == pytest.approx(7.0)  # newest scrape read: 25 s
    signals.advance(60.0, fed_until_s=30.0)
    assert signals.readable_lag_s == pytest.approx(30.0)


def test_old_scrapes_are_dropped():
    signals = _signals(retention_s=60.0)
    held = []
    for scrape in range(1, 2001):
        now = scrape * STEP
        signals.add_started(now, 10.0)
        signals.observe("ttft", now, 0.1)
        signals.add_mean("itl", now, 100.0, 4.0)
        signals.advance(now)
        held.append(len(signals._started.rows))
    # 12 scrapes of retention, the lag, and the chunk they are dropped in.
    assert max(held) <= 12 + 1 + 64
    assert (
        len(signals._hists["ttft"].rows) == len(signals._means["itl"].rows) == held[-1]
    )
    # The windows inside the retention read as before.
    assert signals.rate("started", 60.0) == pytest.approx(2.0)
    assert signals.hist("ttft", 60.0).count == 12
    assert signals.mean_itl_ms(60.0) == pytest.approx(40.0)
    # An observation dated before the oldest scrape held is not kept.
    signals.observe("ttft", 5.0, 0.1)
    signals.add_started(5.0, 1000.0)
    assert signals.hist("ttft", 60.0).count == 12


def test_longest_window_asked_for_is_kept():
    signals = _signals(retention_s=20.0)
    assert signals.rolling_rate_stats("started", 10.0, 600.0) is None
    for scrape in range(1, 401):
        signals.add_started(scrape * STEP, 20.0 if scrape == 300 else 10.0)
        signals.advance(scrape * STEP)
    stats = signals.rolling_rate_stats("started", 10.0, 600.0)
    # The burst of scrape 300, 100 scrapes back, is still held.
    assert stats is not None and stats.n == 120 and stats.max == pytest.approx(3.0)


def test_notes_are_handed_over_once():
    signals = _signals()
    signals.notes["k"] = 1
    assert signals.take_notes() == {"k": 1}
    assert signals.take_notes() == {}
