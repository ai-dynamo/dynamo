# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded completion-window feedback, available before each scaling decision.

The source is the ``completion_feedback`` block of a telemetry sample: the
cumulative counts of ended, completed and SLO-satisfying requests, the
integrated GPU-seconds, and a sample of TTFT/ITL pairs per interval. Replay
telemetry carries it at ``COMPLETION_FEEDBACK_INTERVAL_S``.
"""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# The sampling interval the consumers of this feedback were derived at.
COMPLETION_FEEDBACK_INTERVAL_S = 5.0
# The oldest sample a decision may read.
MAX_FEEDBACK_AGE_S = 10.0


def resident_workers(snapshot, pool):
    """Count every allocated worker, including starts and drains."""
    states = [
        set(snapshot[state + "_" + pool + "_ids"])
        for state in ("active", "starting", "draining")
    ]
    if any(a & b for i, a in enumerate(states) for b in states[i + 1 :]):
        raise ValueError("Overlapping worker lifecycle states")
    return len(set().union(*states))


@dataclass(frozen=True)
class _Interval:
    """What one telemetry interval added to the cumulative counters."""

    start_s: float
    end_s: float
    terminal: int
    completed: int
    good: int
    gpu_seconds: float
    ttft_sum: float
    ttft_count: int
    itl_sum: float
    itl_count: int


class OutcomeFeedback:
    """Exact past counters; completions may belong to earlier arrival intervals.

    This is online feedback, not the final arrival-cohort leaderboard score.
    GPU time is integrated by native replay, including starts and drains.
    """

    def __init__(self, *, slo, short_output_itl="skip", window_s=60.0):
        if short_output_itl not in {"fail", "skip"}:
            raise ValueError("invalid short-output ITL policy")
        if not math.isfinite(window_s) or window_s <= 0:
            raise ValueError("feedback window must be positive and finite")
        self.slo = {k: slo.get(k) for k in ("ttft_ms", "itl_ms", "e2e_ms")}
        self.short_output_itl = short_output_itl
        self.window_s = window_s
        self.latest = None
        self._counters = None
        self._windows: deque[_Interval] = deque()
        # The interval of the newest sample, or None when it added no time.
        self.latest_interval = None
        self._sums = [0, 0, 0, 0.0, 0.0, 0, 0.0, 0]

    def observe(self, sample):
        if isinstance(sample, (str, bytes, bytearray)):
            sample = json.loads(sample)
        if not isinstance(sample, Mapping):
            raise TypeError("telemetry must be a mapping")
        feedback = sample.get("completion_feedback")
        if not isinstance(feedback, Mapping) or feedback.get("schema_version") != 1:
            raise ValueError(
                "Dynamo-MPC and Dynamo-Agent require completion feedback v1, which this "
                "replay runtime's telemetry does not carry; see "
                "gyms/planner-gym/docs/mpc.md"
            )
        if feedback["sla"] != self.slo:
            raise ValueError(
                "completion-feedback SLO differs from controller SLO: the "
                f"telemetry scores requests against {dict(feedback['sla'])}, the "
                f"policy scales to {self.slo}; a replay must be given the same "
                "objectives as the planner"
            )
        at = sample["sampled_at_ms"] / 1000
        if not math.isfinite(at) or at < 0:
            raise ValueError("invalid telemetry time")
        if self.latest is not None:
            previous_at = self.latest["sampled_at_ms"] / 1000
            if at == previous_at and sample.get("kind") == "final":
                return
            if at <= previous_at:
                raise ValueError("feedback observations must advance in time")
        else:
            previous_at = sample["interval_start_ms"] / 1000
            if previous_at != 0 and sample.get("kind") != "baseline":
                raise ValueError("completion feedback requires the initial baseline")
        key = (
            "good_requests"
            if self.short_output_itl == "skip"
            else "good_requests_strict_itl"
        )
        counters = {
            k: feedback[k]
            for k in ("terminal_requests", "completed_requests", key, "gpu_seconds")
        }
        if any(
            not isinstance(v, (int, float))
            or isinstance(v, bool)
            or not math.isfinite(v)
            or v < 0
            for v in counters.values()
        ):
            raise ValueError("invalid completion counters")
        if any(type(counters[k]) is not int for k in counters if k != "gpu_seconds"):
            raise ValueError("request counters must be integers")
        if (
            not counters[key]
            <= counters["completed_requests"]
            <= counters["terminal_requests"]
        ):
            raise ValueError("inconsistent completion counters")
        before = self._counters or {k: 0 for k in counters}
        delta = {k: v - before[k] for k, v in counters.items()}
        if any(v < 0 for v in delta.values()):
            raise ValueError("completion counters went backwards")
        if not delta[key] <= delta["completed_requests"] <= delta["terminal_requests"]:
            raise ValueError("inconsistent completion deltas")
        pairs = feedback["latency_samples"]
        if len(pairs) > 64 or len(pairs) > feedback["latency_population"]:
            raise ValueError("invalid bounded latency sample")
        for pair in pairs:
            if (
                len(pair) != 2
                or any(
                    v is not None
                    and (
                        not isinstance(v, (int, float))
                        or isinstance(v, bool)
                        or not math.isfinite(v)
                        or v < 0
                    )
                    for v in pair
                )
                or pair[0] is None
            ):
                raise ValueError("invalid latency pair")
        for pool in ("prefill", "decode"):
            resident_workers(sample, pool)
        interval = None
        if at > previous_at:
            traffic = sample["traffic"]
            interval = _Interval(
                start_s=previous_at,
                end_s=at,
                terminal=delta["terminal_requests"],
                completed=delta["completed_requests"],
                good=delta[key],
                gpu_seconds=delta["gpu_seconds"],
                ttft_sum=traffic["avg_ttft_ms"] * traffic["ttft_count"],
                ttft_count=traffic["ttft_count"],
                itl_sum=traffic["avg_itl_ms"] * traffic["itl_count"],
                itl_count=traffic["itl_count"],
            )
        # State advances only for a sample that was read in full, so a
        # rejected sample can be corrected and observed again.
        self._counters = counters
        self.latest = dict(sample)
        self.latest_interval = interval
        if interval is not None:
            self._windows.append(interval)
            self._add(interval, 1)
        while self._windows and self._windows[0].end_s <= at - self.window_s:
            self._add(self._windows.popleft(), -1)

    def _add(self, w, sign):
        sums = self._sums
        sums[0] += sign * w.terminal
        sums[1] += sign * w.completed
        sums[2] += sign * w.good
        sums[3] += sign * w.gpu_seconds
        sums[4] += sign * w.ttft_sum
        sums[5] += sign * w.ttft_count
        sums[6] += sign * w.itl_sum
        sums[7] += sign * w.itl_count

    def view(self, now_s):
        if self.latest is None:
            return None
        at = self.latest["sampled_at_ms"] / 1000
        if at > now_s + 1e-6:
            raise ValueError("future telemetry must not enter a decision")
        if now_s - at > MAX_FEEDBACK_AGE_S + 1e-6:
            raise ValueError("completion feedback is stale")
        if not self._windows:
            return None
        windows = self._windows
        (
            terminal,
            completed,
            good,
            gpu_seconds,
            ttft_sum,
            ttft_count,
            itl_sum,
            itl_count,
        ) = self._sums
        gpu_seconds = max(0.0, gpu_seconds)
        duration = at - windows[0].start_s
        return {
            "basis": "past_completion_window",
            "start_s": windows[0].start_s,
            "end_s": at,
            "terminal_requests": terminal,
            "completed_requests": completed,
            "good_requests": good,
            "gpu_seconds": gpu_seconds,
            "good_rate": good / terminal if terminal else None,
            "goodput_rps": good / duration,
            "goodput_per_gpu": good / gpu_seconds if gpu_seconds else None,
            "average_gpus": gpu_seconds / duration,
            "mean_ttft_ms": ttft_sum / ttft_count if ttft_count else None,
            "mean_itl_ms": itl_sum / itl_count if itl_count else None,
            "short_output_itl": self.short_output_itl,
        }


class FadingShare:
    """The share of requests of one kind among all; the counts fade with a half-life."""

    def __init__(self, *, half_life_s=900.0):
        self._decay = math.log(2.0) / half_life_s
        self._part = self._whole = 0.0
        self._at = None

    def observe(self, part, whole, at_s):
        if whole <= 0:
            return
        if self._at is not None and at_s > self._at:
            fade = math.exp(-self._decay * (at_s - self._at))
            self._part *= fade
            self._whole *= fade
        self._at = at_s if self._at is None else max(self._at, at_s)
        self._part += part
        self._whole += whole

    @property
    def share(self):
        return self._part / self._whole if self._whole > 0 else 0.0


class GoodnessCurve:
    """Share of requests within one latency objective against the mean latency, learned online.

    The margin is a mean latency over its objective: below 1 the mean holds
    the objective. Each batch of completed requests is recorded under the
    margin of its own mean, with the share of the batch that held the
    objective. The curve answers what share to expect at another margin, such
    as that of a larger or a smaller fleet. It does not assume that latencies
    scale with their mean: where requests divide into fast and slow ones, it
    holds the measured share of each load level. One curve is kept per
    objective, so that a latency far inside its objective earns nothing more
    by falling further.

    Counts fade with a half-life, so the curve follows a changing request
    mix. Every bin starts from the model's own expectation with a small weight,
    and the shares are made non-increasing in the margin.
    """

    #: Margins from 0.1 to 10 in steps of 12 percent.
    _LOW, _STEP, _BINS = 0.1, 1.12, 41
    #: A neighbour counts for at most this many requests, and e times less for
    #: every factor of e**0.35 (about 1.4) between the two margins.
    _VOICE, _REACH = 50.0, 0.35

    def __init__(self, *, half_life_s=900.0, prior_weight=8.0, width=0.3):
        self._decay = math.log(2.0) / half_life_s
        self._prior_weight = prior_weight
        self._width = width
        self._good = [0.0] * self._BINS
        self._total = [0.0] * self._BINS
        self._at = None
        self._shares: Any = None

    def _bin(self, margin):
        if margin <= self._LOW:
            return 0
        return min(
            self._BINS - 1, int(math.log(margin / self._LOW) / math.log(self._STEP))
        )

    def prior(self, margin):
        """The model's expectation: all good well inside the objective, none far outside.

        The expectation falls gradually around the objective, not at it, over
        the width given: requests differ, and a request is slower or faster
        than the mean of its interval.
        """
        x = (1.0 - margin) / self._width
        if x >= 0:
            return 1.0 / (1.0 + math.exp(-x))
        e = math.exp(x)
        return e / (1.0 + e)

    def observe(self, margin, good, terminal, at_s):
        if terminal <= 0 or not math.isfinite(margin) or margin <= 0:
            return
        if self._at is not None and at_s > self._at:
            fade = math.exp(-self._decay * (at_s - self._at))
            self._good = [g * fade for g in self._good]
            self._total = [t * fade for t in self._total]
        self._at = at_s if self._at is None else max(self._at, at_s)
        index = self._bin(margin)
        self._good[index] += good
        self._total[index] += terminal
        self._shares = None

    def _fit(self):
        # A bin also hears from its neighbours, less with their distance and
        # with a bounded voice, so that a margin never visited starts from the
        # nearest measured share and returns to the model's expectation far
        # from any measurement.
        reach = math.log(self._STEP) / self._REACH
        heard = [min(1.0, self._VOICE / t) if t > 0 else 0.0 for t in self._total]
        # Pool adjacent bins that violate the order (share falls as margin grows).
        blocks = []
        for index in range(self._BINS):
            centre = self._LOW * self._STEP ** (index + 0.5)
            weight = self._total[index] + self._prior_weight
            good = self._good[index] + self._prior_weight * self.prior(centre)
            for other in range(self._BINS):
                if other != index and heard[other] > 0:
                    k = heard[other] * math.exp(-abs(other - index) * reach)
                    weight += k * self._total[other]
                    good += k * self._good[other]
            blocks.append([good, weight, 1])
            while len(blocks) > 1 and (
                blocks[-2][0] / blocks[-2][1] < blocks[-1][0] / blocks[-1][1]
            ):
                good, weight, count = blocks.pop()
                blocks[-1][0] += good
                blocks[-1][1] += weight
                blocks[-1][2] += count
        shares = []
        for good, weight, count in blocks:
            shares.extend([good / weight] * count)
        self._shares = shares

    def fraction(self, margin):
        if self._shares is None:
            self._fit()
        return self._shares[self._bin(max(margin, 1e-9))]

    @property
    def observed(self):
        return sum(self._total)
