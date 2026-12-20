# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
from feedback_fixtures import SLO, sample

pytest.importorskip("dynamo.planner.core.types")
from autoscaling_arena.adapters.outcome_feedback import (  # noqa: E402
    GoodnessCurve,
    OutcomeFeedback,
)

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]


@pytest.mark.parametrize("short_policy,expected_good", [("skip", 7), ("fail", 6)])
def test_feedback_uses_actual_completed_slo_counts_and_all_gpu_time(
    short_policy, expected_good
):
    feedback = OutcomeFeedback(slo=SLO, short_output_itl=short_policy)
    feedback.observe(sample())
    assert feedback.view(0) is None
    feedback.observe(
        sample(
            5,
            terminal=10,
            completed=9,
            good=7,
            strict_good=6,
            gpu_seconds=100,
            draining_d=1,
        )
    )
    result = feedback.view(5)
    assert result["good_rate"] == expected_good / 10
    assert result["goodput_per_gpu"] == expected_good / 100
    assert result["average_gpus"] == 20
    assert result["mean_ttft_ms"] == 80
    assert result["mean_itl_ms"] == 12
    assert result["basis"] == "past_completion_window"
    # A duplicate final event cannot double-count any requests or GPU time.
    final = copy.deepcopy(feedback.latest)
    final["kind"] = "final"
    feedback.observe(final)
    assert feedback.view(5) == result


def test_a_rejected_sample_can_be_corrected_and_observed_again():
    feedback = OutcomeFeedback(slo=SLO)
    feedback.observe(sample())
    feedback.observe(sample(5, terminal=10, completed=10, good=7, gpu_seconds=60))
    before = feedback.view(5)
    incomplete = sample(10, terminal=20, completed=20, good=14, gpu_seconds=120)
    del incomplete["traffic"]["itl_count"]
    with pytest.raises(KeyError):
        feedback.observe(incomplete)
    assert feedback.view(5) == before
    feedback.observe(sample(10, terminal=20, completed=20, good=14, gpu_seconds=120))
    assert feedback.view(10)["terminal_requests"] == 20


def test_empty_completions_are_unknown_and_old_intervals_expire():
    feedback = OutcomeFeedback(slo=SLO, window_s=5)
    feedback.observe(sample())
    feedback.observe(sample(5, terminal=10, completed=10, good=7, gpu_seconds=60))
    feedback.observe(sample(10, terminal=10, completed=10, good=7, gpu_seconds=120))
    result = feedback.view(10)
    assert result["good_rate"] is None
    assert result["terminal_requests"] == 0
    assert result["gpu_seconds"] == 60


@pytest.mark.parametrize(
    "fault", ["version", "slo", "negative", "impossible", "overlap", "unbounded"]
)
def test_invalid_feedback_fails_before_entering_a_policy(fault):
    observation = sample(5, terminal=2, completed=2, good=1, gpu_seconds=60)
    data = observation["completion_feedback"]
    if fault == "version":
        data["schema_version"] = 0
    if fault == "slo":
        data["sla"] = {**SLO, "ttft_ms": 1}
    if fault == "negative":
        data["gpu_seconds"] = -1
    if fault == "impossible":
        data["good_requests"] = 3
    if fault == "overlap":
        observation["draining_decode_ids"] = [0]
    if fault == "unbounded":
        data.update(latency_samples=[(1, 1)] * 65, latency_population=65)
    with pytest.raises(ValueError):
        OutcomeFeedback(slo=SLO).observe(observation)


def test_feedback_rejects_time_travel_stale_state_and_counter_reset():
    feedback = OutcomeFeedback(slo=SLO)
    feedback.observe(sample(5, terminal=2, completed=2, good=1, gpu_seconds=60))
    with pytest.raises(ValueError, match="future"):
        feedback.view(4)
    with pytest.raises(ValueError, match="stale"):
        feedback.view(16)
    with pytest.raises(ValueError, match="advance"):
        feedback.observe(sample(4))
    with pytest.raises(ValueError, match="backwards"):
        feedback.observe(sample(10))


def test_goodness_curve_starts_from_an_expectation_around_the_objective():
    curve = GoodnessCurve(width=0.3)
    assert curve.fraction(0.2) > 0.9
    assert curve.fraction(1.0) == pytest.approx(0.5, abs=0.06)
    assert curve.fraction(3.0) < 0.01
    # A narrower expectation falls faster around the objective.
    narrow = GoodnessCurve(width=0.15)
    assert narrow.fraction(0.8) > curve.fraction(0.8)
    assert narrow.fraction(1.3) < curve.fraction(1.3)


def test_goodness_curve_learns_the_measured_share_at_a_margin():
    """The mean holds the objective, but a third of the requests do not."""
    curve = GoodnessCurve()
    for at in range(0, 300, 5):
        curve.observe(0.6, good=20, terminal=30, at_s=at)
    assert curve.fraction(0.6) == pytest.approx(2 / 3, abs=0.03)
    # A margin never visited starts from the nearest measured share,
    assert curve.fraction(0.7) == pytest.approx(2 / 3, abs=0.08)
    # and far from any measurement the expectation still holds.
    assert curve.fraction(5.0) < 0.05


def test_goodness_curve_never_rises_with_the_margin():
    curve = GoodnessCurve()
    # A worse share at the smaller margin: noise, not how latencies behave.
    curve.observe(0.5, good=10, terminal=100, at_s=0)
    curve.observe(0.9, good=90, terminal=100, at_s=5)
    shares = [curve.fraction(0.1 * 1.12**k) for k in range(41)]
    assert all(a >= b - 1e-12 for a, b in zip(shares, shares[1:]))


def test_goodness_curve_forgets_with_its_half_life():
    curve = GoodnessCurve(half_life_s=900)
    curve.observe(0.6, good=0, terminal=100, at_s=0)
    assert curve.observed == 100
    curve.observe(0.6, good=100, terminal=100, at_s=900)
    assert curve.observed == pytest.approx(150)
    # The recent batch counts twice the old one.
    assert curve.fraction(0.6) > 0.55


def test_goodness_curve_ignores_empty_and_invalid_batches():
    curve = GoodnessCurve()
    curve.observe(0.6, good=0, terminal=0, at_s=0)
    curve.observe(float("nan"), good=1, terminal=1, at_s=0)
    curve.observe(0.0, good=1, terminal=1, at_s=0)
    assert curve.observed == 0
