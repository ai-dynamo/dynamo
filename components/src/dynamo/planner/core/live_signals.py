# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The frontend's Prometheus series as the burst-scaling options read them.

One ``LiveSignals`` per planner. A feeder fills it and the scaling loops read
it as ``PlannerScalingState.live_signals`` (None unless a ``burst_scaling``
option that needs it is on):

* live: ``monitoring/burst_signals.py`` range-queries Prometheus;
* replay: ``offline/replay_signals.py`` emulates the same series from the
  simulator.

What it holds, per scrape interval:

    counters    started   = dynamo_frontend_requests_started_total
                completed = dynamo_frontend_requests_total
    histograms  ttft = dynamo_frontend_time_to_first_token_seconds
                isl  = dynamo_frontend_input_sequence_tokens
                (bucket counts at the real bucket edges, _sum and _count)
    means       itl  = dynamo_frontend_inter_token_latency_seconds
                osl  = dynamo_frontend_output_sequence_tokens
                (_sum and _count only)

Time model. Scrape k happens at ``k * scrape_interval_s`` on the feeder's
clock. Bin k holds the increments between scrapes k and k + 1, that is what
happened in ``(k*S, (k+1)*S]``. At time ``now`` the planner reads the bins
whose closing scrape is at least ``lag_scrapes`` intervals old and has been
fed. Every window is a whole number of bins, so ``increase(w)`` is exact:
``x - x offset w`` at the newest readable scrape, with no extrapolation.

Nothing here is finer than what Prometheus holds: no per-request values, no
timestamps of single requests.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass
from typing import Literal, Optional, Sequence

EPS = 1e-9
CounterName = Literal["started", "completed"]
HistogramName = Literal["ttft", "isl"]


def _round_sig(value: float, sig: int = 2) -> float:
    if value == 0.0:
        return 0.0
    scale = 10.0 ** (sig - 1 - math.floor(math.log10(abs(value))))
    return math.floor(value * scale + 0.5) / scale


def generate_log_buckets(low: float, high: float, count: int) -> tuple[float, ...]:
    """Port of the frontend's ``generate_log_buckets`` (lib/metrics): 0, then
    ``count - 1`` log-spaced edges up to ``high``, rounded to two significant
    figures and de-duplicated."""
    edges = [0.0]
    for i in range(1, count):
        log_value = math.log(low) + (math.log(high) - math.log(low)) * i / (count - 1)
        edge = _round_sig(math.exp(log_value))
        if edge != edges[-1]:
            edges.append(edge)
    return tuple(edges)


# The frontend's default bucket edges (DYN_METRICS_TTFT_{MIN,MAX,COUNT} and
# DYN_METRICS_INPUT_SEQUENCE_{MIN,MAX,COUNT}). Replay emulates the histograms
# at these edges; live reads the edges from the ``le`` labels.
DEFAULT_TTFT_EDGES_S = generate_log_buckets(0.001, 480.0, 18)
DEFAULT_ISL_EDGES = generate_log_buckets(50.0, 128000.0, 12)


@dataclass(frozen=True)
class RateStats:
    """Statistics of the rolling ``window_s`` rate of a counter, sampled at
    every scrape of the last ``history_s`` (PromQL: ``*_over_time`` of a
    ``[history:scrape]`` subquery). Requests per second; ``quantile``
    interpolates linearly."""

    window_s: float
    history_s: float
    n: int  # rolling samples used (<= history_s / scrape interval)
    mean: float
    max: float
    q: float
    quantile: float


@dataclass(frozen=True)
class HistWindow:
    """Increase of one histogram over ``window_s`` ending at ``end_s``.
    ``edges``, ``sum`` are in the unit of the series: seconds for ``ttft``,
    tokens for ``isl``."""

    metric: str
    window_s: float
    end_s: float
    edges: tuple[float, ...]  # finite ``le`` bounds, ascending (+Inf implied)
    cum: tuple[float, ...]  # increase of ``_bucket{le=edge}``, one per edge
    count: float  # increase of ``_count``
    sum: float  # increase of ``_sum``

    def le_edge(self, value: float) -> Optional[float]:
        """Largest real bucket edge ``<= value`` (0.47 for a 0.5 s SLA with
        the default TTFT buckets); None when every edge is larger."""
        best = None
        for edge in self.edges:
            if edge <= value + EPS:
                best = edge
        return best

    def share_above(self, edge: float) -> Optional[float]:
        """``1 - increase(bucket{le=edge}) / increase(count)``: the share of
        observations above a real bucket edge. None when the window holds no
        observation or ``edge`` is not an edge."""
        if self.count <= 0:
            return None
        for bound, cum in zip(self.edges, self.cum):
            if abs(bound - edge) <= EPS:
                return min(1.0, max(0.0, 1.0 - cum / self.count))
        return None

    def miss_share(self, sla: float) -> Optional[float]:
        """Share above the largest edge ``<= sla``: an upper bound of the
        share above the SLA. None when the window holds no observation or
        no edge is ``<= sla``."""
        edge = self.le_edge(sla)
        return None if edge is None else self.share_above(edge)


class _BinnedHistogram:
    """Per-bin increments of one histogram (not cumulative)."""

    def __init__(self, edges: tuple[float, ...]) -> None:
        self.edges = edges
        self.buckets: list[list[float]] = []  # [bin][bucket]; last is +Inf
        self.sums: list[float] = []

    def _grow(self, bin_index: int) -> None:
        while len(self.buckets) <= bin_index:
            self.buckets.append([0.0] * (len(self.edges) + 1))
            self.sums.append(0.0)

    def observe(self, bin_index: int, value: float, weight: float) -> None:
        self._grow(bin_index)
        # ``le`` semantics: the first edge >= value.
        self.buckets[bin_index][bisect_left(self.edges, value)] += weight
        self.sums[bin_index] += value * weight

    def add_increments(
        self, bin_index: int, per_bucket: Sequence[float], total_sum: float
    ) -> None:
        self._grow(bin_index)
        row = self.buckets[bin_index]
        for i, value in enumerate(per_bucket):
            row[i] += value
        self.sums[bin_index] += total_sum

    def window(
        self, first_bin: int, end_bin: int
    ) -> tuple[tuple[float, ...], float, float]:
        """(cumulative finite-edge counts, count, sum) over bins [first, end)."""
        per_bucket = [0.0] * (len(self.edges) + 1)
        total_sum = 0.0
        for k in range(max(first_bin, 0), min(end_bin, len(self.buckets))):
            for i, value in enumerate(self.buckets[k]):
                per_bucket[i] += value
            total_sum += self.sums[k]
        cum, running = [], 0.0
        for value in per_bucket[:-1]:
            running += value
            cum.append(running)
        return tuple(cum), running + per_bucket[-1], total_sum


class LiveSignals:
    """See the module docstring. Queries return None while there is not
    enough data and raise ValueError for a window Prometheus could not
    evaluate (not a multiple of the scrape interval, or too short)."""

    def __init__(
        self,
        *,
        scrape_interval_s: float,
        lag_scrapes: int = 1,
        sla_ttft_ms: Optional[float] = None,
        sla_itl_ms: Optional[float] = None,
        ttft_edges_s: tuple[float, ...] = DEFAULT_TTFT_EDGES_S,
        isl_edges: tuple[float, ...] = DEFAULT_ISL_EDGES,
        max_staleness_s: Optional[float] = None,
    ) -> None:
        self.scrape_interval_s = float(scrape_interval_s)
        self.lag_scrapes = lag_scrapes
        self.sla_ttft_s = None if sla_ttft_ms is None else sla_ttft_ms / 1000.0
        self.sla_itl_s = None if sla_itl_ms is None else sla_itl_ms / 1000.0
        self.max_staleness_s = max_staleness_s
        self._now_s = 0.0
        # Bins [0, _fed_bins) hold everything their scrapes will ever show.
        self._fed_bins = 0
        self._counters: dict[str, list[float]] = {"started": [], "completed": []}
        self._hists: dict[str, _BinnedHistogram] = {
            "ttft": _BinnedHistogram(tuple(ttft_edges_s)),
            "isl": _BinnedHistogram(tuple(isl_edges)),
        }
        # Per bin: [count, sum] of the ITL (seconds, one observation per
        # token gap), input-length and output-length histograms.
        self._means: dict[str, list[list[float]]] = {"itl": [], "isl": [], "osl": []}
        # Written by the scaling logic, read by the host into its tick
        # record: what each enabled option computed on this tick.
        self.notes: dict = {}

    # ------------------------------------------------------------------
    # Feeder side. The scaling loops never call these.
    # ------------------------------------------------------------------

    @property
    def ttft_edges_s(self) -> tuple[float, ...]:
        return self._hists["ttft"].edges

    @property
    def isl_edges(self) -> tuple[float, ...]:
        return self._hists["isl"].edges

    def bin_of(self, time_s: float) -> int:
        """Bin of something that happened at ``time_s``."""
        return max(0, math.ceil(time_s / self.scrape_interval_s - EPS) - 1)

    def advance(self, now_s: float, fed_until_s: Optional[float] = None) -> None:
        """Set the clock. ``fed_until_s``: everything up to that time has
        been fed (default: up to ``now_s``)."""
        self._now_s = now_s
        fed = now_s if fed_until_s is None else fed_until_s
        self._fed_bins = max(
            self._fed_bins, math.floor(fed / self.scrape_interval_s + EPS)
        )

    def set_edges(self, metric: HistogramName, edges: Sequence[float]) -> None:
        """Bucket edges of a histogram as the ``le`` labels give them. A
        change of edges drops what the histogram held."""
        edges = tuple(edges)
        if edges != self._hists[metric].edges:
            self._hists[metric] = _BinnedHistogram(edges)

    def add_counts(self, end_s: float, started: float, completed: float) -> None:
        """Requests started and completed in an interval ending at ``end_s``
        that does not span a scrape."""
        k = self.bin_of(end_s)
        for name, value in (("started", started), ("completed", completed)):
            series = self._counters[name]
            while len(series) <= k:
                series.append(0.0)
            series[k] += value

    def add_mean(
        self,
        metric: Literal["itl", "isl", "osl"],
        end_s: float,
        count: float,
        total: float,
    ) -> None:
        """Increase of ``_count`` and ``_sum`` of a histogram in an interval
        ending at ``end_s`` that does not span a scrape."""
        if count <= 0:
            return
        k = self.bin_of(end_s)
        series = self._means[metric]
        while len(series) <= k:
            series.append([0.0, 0.0])
        series[k][0] += count
        series[k][1] += total

    def observe(
        self,
        metric: HistogramName,
        observed_s: float,
        value: float,
        weight: float = 1.0,
    ) -> None:
        """``weight`` observations of ``value`` made at ``observed_s``
        (replay: the emulated histogram)."""
        if weight > 0:
            self._hists[metric].observe(self.bin_of(observed_s), value, weight)

    def add_histogram(
        self,
        metric: HistogramName,
        end_s: float,
        per_bucket: Sequence[float],
        total_sum: float,
    ) -> None:
        """Increase of a histogram in an interval ending at ``end_s`` that
        does not span a scrape: ``per_bucket`` holds the non-cumulative
        count of every finite bucket, then of the +Inf bucket."""
        hist = self._hists[metric]
        if len(per_bucket) != len(hist.edges) + 1:
            raise ValueError(
                f"{metric}: {len(per_bucket)} bucket increments for "
                f"{len(hist.edges)} edges"
            )
        hist.add_increments(self.bin_of(end_s), per_bucket, total_sum)

    def add_itl(self, start_s: float, end_s: float, itl_s: float, gaps: float) -> None:
        """``gaps`` token gaps of ``itl_s`` each, observed evenly over
        ``(start_s, end_s]`` (all at ``end_s`` when the span is empty)."""
        if gaps <= 0:
            return
        start_s = max(start_s, 0.0)
        span = end_s - start_s
        if span <= EPS:
            self.add_mean("itl", end_s, gaps, itl_s * gaps)
            return
        step = self.scrape_interval_s
        for k in range(math.floor(start_s / step), self.bin_of(end_s) + 1):
            overlap = min(end_s, (k + 1) * step) - max(start_s, k * step)
            if overlap > 0:
                share = gaps * overlap / span
                self.add_mean("itl", (k + 1) * step, share, itl_s * share)

    # ------------------------------------------------------------------
    # Planner side: queries
    # ------------------------------------------------------------------

    @property
    def stale(self) -> bool:
        """The feeder has fallen behind by more than ``max_staleness_s``."""
        if self.max_staleness_s is None:
            return False
        newest_s = self._fed_bins * self.scrape_interval_s
        return self._now_s - newest_s > self.max_staleness_s + EPS

    def _visible_bins(self) -> int:
        """Number of bins the planner can read (may be negative)."""
        by_clock = (
            math.floor(self._now_s / self.scrape_interval_s + EPS) - self.lag_scrapes
        )
        return min(by_clock, self._fed_bins)

    def _bins_of(self, window_s: float, min_scrapes: int, what: str) -> int:
        ratio = window_s / self.scrape_interval_s
        n = round(ratio)
        if abs(ratio - n) > 1e-6 or n < min_scrapes:
            raise ValueError(
                f"{what} window must be a multiple of the "
                f"{self.scrape_interval_s:g} s scrape interval and >= "
                f"{min_scrapes} scrapes, got {window_s} s"
            )
        return n

    def increase(self, name: CounterName, window_s: float) -> Optional[float]:
        """Requests counted over ``window_s`` (>= 2 scrapes) ending at the
        newest readable scrape. None until the window is fully readable."""
        n_bins = self._bins_of(window_s, 2, "increase")
        end = self._visible_bins()
        if end < n_bins:
            return None
        series = self._counters[name]
        return sum(series[k] for k in range(end - n_bins, min(end, len(series))))

    def rate(self, name: CounterName, window_s: float) -> Optional[float]:
        """``increase / window_s`` in requests per second."""
        increase = self.increase(name, window_s)
        return None if increase is None else increase / window_s

    def rolling_rate_stats(
        self, name: CounterName, window_s: float, history_s: float, q: float = 1.0
    ) -> Optional[RateStats]:
        """Max, quantile ``q`` and mean of the rolling ``window_s`` rate
        sampled at each readable scrape of the last ``history_s``. Uses the
        samples that exist (``n``); None until one full window is readable."""
        w_bins = self._bins_of(window_s, 2, "rolling rate")
        h_bins = self._bins_of(history_s, 1, "rolling rate history")
        end = self._visible_bins()
        series = self._counters[name]

        def at(k: int) -> float:
            return series[k] if k < len(series) else 0.0

        # One sample per scrape j (closing bin j - 1) that has a full window.
        rates = [
            sum(at(k) for k in range(j - w_bins, j)) / window_s
            for j in range(max(w_bins, end - h_bins + 1), end + 1)
        ]
        if not rates:
            return None
        ordered = sorted(rates)
        position = q * (len(ordered) - 1)
        lo = math.floor(position)
        hi = min(lo + 1, len(ordered) - 1)
        return RateStats(
            window_s=window_s,
            history_s=history_s,
            n=len(rates),
            mean=sum(rates) / len(rates),
            max=ordered[-1],
            q=q,
            quantile=ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo),
        )

    def hist(self, metric: HistogramName, window_s: float) -> Optional[HistWindow]:
        """Histogram increase over ``window_s`` (>= 3 scrapes) ending at the
        newest readable scrape. None until the window is fully readable."""
        n_bins = self._bins_of(window_s, 3, f"{metric} histogram")
        end = self._visible_bins()
        if end < n_bins:
            return None
        hist = self._hists[metric]
        cum, count, total = hist.window(end - n_bins, end)
        return HistWindow(
            metric=metric,
            window_s=window_s,
            end_s=end * self.scrape_interval_s,
            edges=hist.edges,
            cum=cum,
            count=count,
            sum=total,
        )

    def _mean_parts(
        self, metric: str, window_s: float, min_scrapes: int
    ) -> Optional[tuple[float, float]]:
        n_bins = self._bins_of(window_s, min_scrapes, f"{metric} mean")
        end = self._visible_bins()
        series = self._means[metric]
        count = total = 0.0
        for k in range(max(0, end - n_bins), min(end, len(series))):
            count += series[k][0]
            total += series[k][1]
        return (count, total) if count > 0 else None

    def mean_itl_ms(self, window_s: float) -> Optional[float]:
        """``increase(itl_sum) / increase(itl_count)`` over ``window_s`` in
        milliseconds (token-weighted); None until the window is fully
        readable or while it holds no token gap."""
        n_bins = self._bins_of(window_s, 3, "itl mean")
        if self._visible_bins() < n_bins:
            return None
        parts = self._mean_parts("itl", window_s, 3)
        return None if parts is None else parts[1] / parts[0] * 1000.0

    def shape(self, window_s: float) -> Optional[tuple[float, float]]:
        """(mean input length, mean output length) of the requests completed
        in the last ``window_s`` of readable scrapes; None when there were
        none."""
        isl = self._mean_parts("isl", window_s, 2)
        osl = self._mean_parts("osl", window_s, 2)
        if isl is None or osl is None or isl[1] <= 0 or osl[1] <= 0:
            return None
        return isl[1] / isl[0], osl[1] / osl[0]

    def take_notes(self) -> dict:
        """What the scaling logic noted since the last call."""
        notes, self.notes = self.notes, {}
        return notes
