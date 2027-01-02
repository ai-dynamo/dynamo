# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Completion feedback built from the frontend's Prometheus series."""

from __future__ import annotations

import pytest

from dynamo.planner.core.frontend_feedback import FrontendFeedback, share_within
from dynamo.planner.core.live_signals import LiveSignals
from dynamo.planner.core.outcome_feedback import OutcomeFeedback
from dynamo.planner.core.types import WorkerCounts

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

SLO = {"ttft_ms": 500.0, "itl_ms": 50.0}
FLEET = WorkerCounts(ready_num_decode=2, expected_num_decode=2)


def signals(**settings):
    return LiveSignals(scrape_interval_s=5.0, **{"lag_scrapes": 1, **settings})


def feedback(**settings):
    return FrontendFeedback(**SLO, prefill_gpus=0, decode_gpus=8, **settings)


def scrape(series, end_s, *, ttfts_s=(), itl_s=0.02, completed=None, failed=0):
    """Enter what the frontend observed in the scrape interval ending at
    ``end_s``; ``failed`` of the streams with a TTFT did not succeed."""
    for ttft in ttfts_s:
        series.observe("ttft", end_s, ttft)
        series.add_mean("ttft", end_s, 1, ttft)
    done = (len(ttfts_s) if completed is None else completed) - failed
    series.add_ended(end_s, done + failed, done)
    # Each of them produced tokens: the frontend observes its output length.
    series.add_mean("osl", end_s, done + failed, (done + failed) * 100.0)
    if done:
        series.observe("itl", end_s, itl_s, done * 99)
        series.add_mean("itl", end_s, done * 99, itl_s * done * 99)


def run(series, translator, until_s, *, fleet=FLEET, start_s=0):
    """Tick every 5 s up to ``until_s``; returns the samples of every tick."""
    emitted = {}
    for now in range(start_s, until_s + 1, 5):
        series.advance(now)
        translator.observe_fleet(now, fleet)
        emitted[now] = translator.samples(series, now)
    return emitted


def test_a_scrape_becomes_a_sample_one_scrape_later():
    series, translator = signals(), feedback()
    scrape(series, 5, ttfts_s=[0.2] * 8 + [0.9] * 2)

    emitted = run(series, translator, 10)

    assert emitted[0] == [] and emitted[5] == []
    baseline, sample = emitted[10]
    assert (baseline["kind"], baseline["sampled_at_ms"]) == ("baseline", 0.0)
    assert (sample["interval_start_ms"], sample["sampled_at_ms"]) == (0.0, 5000.0)
    counters = sample["completion_feedback"]
    assert counters["completed_requests"] == counters["terminal_requests"] == 10
    # Eight of ten are within the TTFT objective, and the mean ITL is far
    # inside its own.
    assert counters["good_requests"] == 8
    # Two 8-GPU workers for five seconds.
    assert counters["gpu_seconds"] == pytest.approx(80.0)
    assert sample["traffic"]["avg_ttft_ms"] == pytest.approx(340.0)
    assert sample["traffic"]["avg_itl_ms"] == pytest.approx(20.0)


def test_a_stream_that_failed_is_ended_and_not_completed():
    series, translator = signals(), feedback()
    # Ten streams got their first token in time; two of them then failed.
    scrape(series, 5, ttfts_s=[0.2] * 10, failed=2)

    (_, sample) = run(series, translator, 10)[10]

    counters = sample["completion_feedback"]
    assert counters["terminal_requests"] == 10
    assert counters["completed_requests"] == counters["good_requests"] == 8


def test_a_completion_without_an_output_token_is_completed_and_not_good():
    series, translator = signals(), feedback()
    # No request of the first scrape produced a token. In the second one ten
    # did, all within the objectives, and ten more did not.
    series.add_ended(5, 40, 40)
    scrape(series, 10, ttfts_s=[0.2] * 10)
    series.add_ended(10, 10, 10)

    emitted = run(series, translator, 15)

    (_, without), (mixed,) = emitted[10], emitted[15]
    counters = without["completion_feedback"]
    assert (counters["completed_requests"], counters["good_requests"]) == (40, 0)
    assert (counters["latency_samples"], counters["latency_population"]) == ([], 0)
    # The counters are cumulative: 20 more completed, and ten of them are good.
    counters = mixed["completion_feedback"]
    assert (counters["completed_requests"], counters["good_requests"]) == (60, 10)
    assert len(counters["latency_samples"]) == counters["latency_population"] == 10


def test_a_first_token_counts_for_a_completion_of_a_later_scrape():
    series, translator = signals(), feedback()
    # Ten streams get their first token in one scrape and complete two
    # scrapes later, as a live frontend observes a long answer.
    for _ in range(10):
        series.observe("ttft", 5, 0.2)
        series.add_mean("ttft", 5, 1, 0.2)
    scrape(series, 15, completed=10)

    emitted = run(series, translator, 20)

    counters = emitted[20][-1]["completion_feedback"]
    assert (counters["completed_requests"], counters["good_requests"]) == (10, 10)
    assert counters["latency_population"] == 10


@pytest.mark.parametrize("ending", ["completed", "cancelled"])
def test_the_first_token_of_an_open_stream_waits_for_that_stream(ending):
    series, translator = signals(), feedback()
    # 40 long streams get their first token and stay open. In the next scrape
    # 40 other requests complete without an output token.
    for _ in range(40):
        series.observe("ttft", 5, 0.2)
        series.add_mean("ttft", 5, 1, 0.2)
    series.add_ended(10, 40, 40)
    # The long streams end two scrapes later.
    scrape(series, 20, completed=40, failed=40 if ending == "cancelled" else 0)

    emitted = run(series, translator, 25)

    counters = emitted[15][-1]["completion_feedback"]
    assert (counters["completed_requests"], counters["good_requests"]) == (40, 0)
    assert counters["latency_population"] == 0
    counters = emitted[25][-1]["completion_feedback"]
    assert counters["terminal_requests"] == 80
    if ending == "completed":
        assert (counters["completed_requests"], counters["good_requests"]) == (80, 40)
        assert counters["latency_population"] == 40
    else:
        assert (counters["completed_requests"], counters["good_requests"]) == (40, 0)


def test_a_cancelled_stream_leaves_no_first_token_to_a_later_completion():
    series, translator = signals(), feedback()
    # Ten streams fail after their first token; ten requests then complete
    # without an output token.
    scrape(series, 5, ttfts_s=[0.2] * 10, failed=10)
    series.add_ended(10, 10, 10)

    emitted = run(series, translator, 15)

    counters = emitted[15][-1]["completion_feedback"]
    assert (counters["terminal_requests"], counters["completed_requests"]) == (20, 10)
    assert counters["good_requests"] == 0


def test_the_policies_reader_takes_the_samples():
    series, translator = signals(), feedback()
    reader = OutcomeFeedback(slo=SLO)
    for end_s in (5, 10, 15):
        scrape(series, end_s, ttfts_s=[0.2] * 8 + [0.9] * 2)

    for samples in run(series, translator, 20).values():
        for sample in samples:
            reader.observe(sample)

    seen = reader.view(20)
    assert seen["completed_requests"] == 30 and seen["good_requests"] == 24
    assert seen["goodput_per_gpu"] == pytest.approx(24 / 240.0)
    assert seen["mean_ttft_ms"] == pytest.approx(340.0)


def test_the_synthesized_pairs_hold_the_means_and_the_shares():
    series, translator = signals(), feedback()
    scrape(series, 5, ttfts_s=[0.2] * 15 + [0.9] * 5, itl_s=0.03)
    # A quarter of the token gaps are far above the 50 ms objective.
    series.observe("itl", 5, 0.2, 20 * 33)
    series.add_mean("itl", 5, 20 * 33, 0.2 * 20 * 33)

    (_, sample) = run(series, translator, 10)[10]

    pairs = sample["completion_feedback"]["latency_samples"]
    assert len(pairs) == 20
    ttfts, itls = zip(*pairs)
    assert sum(ttfts) / 20 == pytest.approx(375.0)
    assert sum(ttft <= 500.0 for ttft in ttfts) == 15
    assert sum(itls) / 20 == pytest.approx(72.5)
    assert sum(itl <= 50.0 for itl in itls) == 15
    assert sample["completion_feedback"]["good_requests"] == round(20 * 0.75 * 0.75)


def test_gpus_are_charged_at_the_observed_fleet_including_starting_workers():
    series, translator = signals(), feedback()
    growing = WorkerCounts(ready_num_decode=2, expected_num_decode=3)

    emitted = run(series, translator, 15, fleet=growing)

    (sample,) = emitted[15]
    assert sample["completion_feedback"]["gpu_seconds"] == pytest.approx(3 * 8 * 10.0)
    assert sample["active_decode_ids"] == [0, 1]
    assert sample["starting_decode_ids"] == [2]


def test_a_draining_worker_holds_its_gpu():
    series, translator = signals(), feedback()
    scrape(series, 5, ttfts_s=[0.2])
    draining = WorkerCounts(
        ready_num_decode=1, expected_num_decode=1, draining_num_decode=1
    )

    emitted = run(series, translator, 10, fleet=draining)

    sample = emitted[10][-1]
    assert sample["active_decode_ids"] == [0]
    assert sample["draining_decode_ids"] == [1]
    # One 8-GPU worker serves and one drains, for five seconds.
    assert sample["completion_feedback"]["gpu_seconds"] == pytest.approx(80.0)


def test_workers_that_left_an_unsettled_fleet_are_taken_to_drain():
    series, translator = signals(), feedback()
    # A live inventory does not count the workers that drain: while it is
    # not settled, the worker that left the fleet may still hold its GPUs.
    leaving = WorkerCounts(ready_num_decode=1, decode_scaling_in_progress=True)
    settled = WorkerCounts(ready_num_decode=1, expected_num_decode=1)
    fleets = {0: FLEET, 5: leaving, 10: leaving, 15: settled}
    draining = {}
    for now, fleet in fleets.items():
        series.advance(now)
        translator.observe_fleet(now, fleet)
        draining[now] = translator._sample("periodic", now, now)["draining_decode_ids"]

    assert draining == {0: [], 5: [1], 10: [1], 15: []}


def test_a_sample_can_name_the_workers_of_its_own_interval():
    # A worker drains until some time after 10 s. The scrape of 5 s to 10 s
    # is read at 15 s, when the inventory no longer counts the worker.
    draining = WorkerCounts(
        ready_num_decode=1, expected_num_decode=1, draining_num_decode=1
    )
    settled = WorkerCounts(ready_num_decode=1, expected_num_decode=1)
    named = {}
    for over_interval in (False, True):
        series, translator = signals(), feedback(fleet_over_interval=over_interval)
        for now in range(0, 31, 5):
            scrape(series, now + 5, ttfts_s=[0.2])
            series.advance(now)
            translator.observe_fleet(now, draining if now <= 10 else settled)
            for sample in translator.samples(series, now):
                if sample["kind"] != "baseline":
                    named.setdefault(over_interval, {})[
                        sample["sampled_at_ms"] / 1000
                    ] = sample["draining_decode_ids"]

    # By the inventory of the tick that reads it: the scrape that ended at
    # 10 s looks like one of a steady fleet.
    assert named[False] == {5: [1], 10: [], 15: [], 20: [], 25: []}
    # By the inventories around its interval: steady from 15 s on.
    assert named[True] == {5: [1], 10: [1], 15: [1], 20: [], 25: []}


def test_samples_carry_the_planners_clock():
    # A live feeder counts from its own origin; the planner's clock is the epoch.
    series, translator = signals(), feedback()
    scrape(series, 5, ttfts_s=[0.2])
    epoch = 1_700_000_000.0
    series.origin_s = epoch
    for now in (0, 5, 10):
        series.advance(now)
        translator.observe_fleet(epoch + now, FLEET)
        # After its start a slow Prometheus query makes the planner read its
        # clock later: the scrape keeps the time it was taken at.
        samples = translator.samples(series, epoch + now + (3.0 if now else 0.0))

    assert samples[-1]["sampled_at_ms"] == pytest.approx((epoch + 5) * 1000.0)
    assert samples[-1]["interval_start_ms"] == pytest.approx(epoch * 1000.0)


def test_a_planner_that_starts_late_reads_from_its_start():
    series, translator = signals(), feedback()
    scrape(series, 5, ttfts_s=[0.2] * 9)
    scrape(series, 25, ttfts_s=[0.2] * 2)
    series.advance(20)

    emitted = run(series, translator, 30, start_s=20)

    baseline, sample = emitted[30]
    assert baseline["sampled_at_ms"] == 20_000.0
    assert sample["completion_feedback"]["completed_requests"] == 2


@pytest.mark.parametrize(
    "limit,total,expected",
    [
        (0.47, None, 0.5),  # on an edge: whole buckets
        (0.735, None, 0.75),  # no sum: the bucket's observations at its middle
        (0.735, 0.22 + 0.69 + 4 * 0.5, 1.0),  # they are near 0.5: all within
        (0.735, 0.22 + 0.69 + 4 * 0.95, 0.5),  # they are near 0.95: none within
        (2.0, None, 1.0),
    ],
)
def test_the_share_within_a_limit_places_its_bucket_by_the_mean(limit, total, expected):
    # Two observations up to 0.22 s, two up to 0.47 s, four up to 1 s.
    edges = (0.22, 0.47, 1.0)
    buckets = (2.0, 2.0, 4.0, 0.0)

    share, _ = share_within(edges, buckets, limit, total)

    assert share == pytest.approx(expected)


def test_an_objective_above_the_last_edge_reads_the_overflow_bucket_by_its_sum():
    # Buckets up to 20 ms and an objective of 50 ms: a 30 ms gap is in +Inf.
    edges = (0.01, 0.02)

    within, _ = share_within(edges, (0.0, 0.0, 4.0), 0.05, total=4 * 0.03)
    beyond, _ = share_within(edges, (0.0, 0.0, 4.0), 0.05, total=4 * 0.2)

    assert within == pytest.approx(1.0)
    assert beyond < 0.1
    # Without the sum nothing places those observations.
    assert share_within(edges, (0.0, 0.0, 4.0), 0.05)[0] == 0.0


def test_an_empty_histogram_has_no_share():
    assert share_within((0.5, 1.0), (0.0, 0.0, 0.0), 0.5) is None


def test_a_scrape_interval_is_read_once_it_is_one_scrape_old():
    series = signals()
    scrape(series, 5, ttfts_s=[0.2, 0.9])
    series.advance(5)
    assert series.readable_bins() == 0 and series.scrape_bin(0) is None

    series.advance(10)

    first = series.scrape_bin(0)
    assert (first.start_s, first.end_s) == (0.0, 5.0)
    assert (first.ended, first.completed) == (2, 2)
    assert sum(first.ttft_buckets) == 2 and first.ttft_sum_s == pytest.approx(1.1)
    assert series.scrape_bin(1) is None
