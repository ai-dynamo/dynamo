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

    counter     started = dynamo_frontend_requests_started_total
    histograms  ttft = dynamo_frontend_time_to_first_token_seconds
                isl  = dynamo_frontend_input_sequence_tokens
                (bucket counts at the real bucket edges and _count)
    means       itl  = dynamo_frontend_inter_token_latency_seconds
                isl  = dynamo_frontend_input_sequence_tokens
                osl  = dynamo_frontend_output_sequence_tokens
                ttft = dynamo_frontend_time_to_first_token_seconds
                (_sum and _count only)

The whole-fleet scaling policies read the series one scrape at a time
(``scrape_bin``); the burst-scaling options read windows of several scrapes.

Time model. Scrape k happens at ``k * scrape_interval_s`` on the feeder's
clock. Bin k holds the increments between scrapes k and k + 1, that is what
happened in ``(k*S, (k+1)*S]``. At time ``now`` the planner reads the bins
whose closing scrape is at least ``lag_scrapes`` intervals old and has been
fed. Every window is a whole number of bins, so ``increase(w)`` is exact:
``x - x offset w`` at the newest readable scrape, with no extrapolation.

Bins older than the longest window a query has asked for (and than
``retention_s``) are dropped, so a planner that runs for weeks holds a
bounded history.

Nothing here is finer than what Prometheus holds: no per-request values, no
timestamps of single requests.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass
from typing import Literal, Optional, Sequence

EPS = 1e-9
CounterName = Literal["started"]
HistogramName = Literal["ttft", "isl", "itl"]
# Old bins are dropped this many at a time.
_DROP_CHUNK = 64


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
# DYN_METRICS_ITL_{MIN,MAX,COUNT}. Only the whole-fleet policies read the
# buckets of this histogram.
DEFAULT_ITL_EDGES_S = generate_log_buckets(0.001, 80.0, 20)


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
    ``edges`` are in the unit of the series: seconds for ``ttft``, tokens
    for ``isl``."""

    metric: str
    window_s: float
    end_s: float
    edges: tuple[float, ...]  # finite ``le`` bounds, ascending (+Inf implied)
    cum: tuple[float, ...]  # increase of ``_bucket{le=edge}``, one per edge
    count: float  # increase of ``_count``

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


@dataclass(frozen=True)
class ScrapeBin:
    """What one scrape interval ``(start_s, end_s]`` added to the series.

    ``ended`` requests ended in the interval, and ``completed`` of them
    succeeded: the frontend's request counter by status. A stream that failed
    or was cancelled after its first tokens is ended, not completed.
    ``with_output`` of the requests that ended had produced an output token,
    whether they succeeded or not: the count of the output-length histogram,
    which the frontend observes when such a request ends.
    ``ttft_buckets`` holds the count of every finite bucket of the TTFT
    histogram (``ttft_edges_s``), then of +Inf. ``itl_buckets`` holds the
    token gaps the same way: the frontend observes the ITL once per token."""

    start_s: float
    end_s: float
    started: float
    ended: float
    completed: float
    with_output: float
    ttft_edges_s: tuple[float, ...]
    ttft_buckets: tuple[float, ...]
    ttft_sum_s: float
    itl_edges_s: tuple[float, ...]
    itl_buckets: tuple[float, ...]
    itl_count: float
    itl_sum_s: float


class _Bins:
    """Rows of per-bin increments, kept from bin ``first`` on."""

    def __init__(self, width: int, first: int = 0) -> None:
        self.width = width
        self.first = first
        self.rows: list[list[float]] = []

    def row(self, bin_index: int) -> Optional[list[float]]:
        """The row of a bin, to add to; None for a bin that was dropped."""
        if bin_index < self.first:
            return None
        while len(self.rows) <= bin_index - self.first:
            self.rows.append([0.0] * self.width)
        return self.rows[bin_index - self.first]

    def value(self, bin_index: int) -> float:
        """First column of a bin; 0 for a bin that is not held."""
        k = bin_index - self.first
        return self.rows[k][0] if 0 <= k < len(self.rows) else 0.0

    def total(self, first_bin: int, end_bin: int) -> list[float]:
        """Column sums over bins [first_bin, end_bin)."""
        out = [0.0] * self.width
        lo = max(first_bin - self.first, 0)
        hi = min(end_bin - self.first, len(self.rows))
        for k in range(lo, hi):
            for i, value in enumerate(self.rows[k]):
                out[i] += value
        return out

    def drop_before(self, bin_index: int) -> None:
        dropped = bin_index - self.first
        if dropped > 0:
            del self.rows[:dropped]
            self.first = bin_index


class LiveSignals:
    """See the module docstring. Queries return None while there is not
    enough data and raise ValueError for a window Prometheus could not
    evaluate (not a multiple of the scrape interval, or too short)."""

    def __init__(
        self,
        *,
        scrape_interval_s: float,
        lag_scrapes: int = 1,
        ttft_edges_s: tuple[float, ...] = DEFAULT_TTFT_EDGES_S,
        isl_edges: tuple[float, ...] = DEFAULT_ISL_EDGES,
        itl_edges_s: tuple[float, ...] = DEFAULT_ITL_EDGES_S,
        max_staleness_s: Optional[float] = None,
        retention_s: float = 3600.0,
    ) -> None:
        self.scrape_interval_s = float(scrape_interval_s)
        self.lag_scrapes = lag_scrapes
        self.max_staleness_s = max_staleness_s
        # The planner's time at the series' time zero. Replay counts both
        # from the start of the trace; a live feeder sets its grid origin.
        self.origin_s = 0.0
        self._now_s = 0.0
        # Bins [0, _fed_bins) hold everything their scrapes will ever show.
        self._fed_bins = 0
        # Bins behind the newest readable scrape that are kept (grows to the
        # longest window a query asks for) and the oldest bin held.
        self._retain_bins = math.ceil(retention_s / self.scrape_interval_s)
        self._first_bin = 0
        self._started = _Bins(1)
        # Per bin: the requests that ended, and those of them that succeeded.
        self._ended = _Bins(2)
        self._edges: dict[str, tuple[float, ...]] = {
            "ttft": tuple(ttft_edges_s),
            "isl": tuple(isl_edges),
            "itl": tuple(itl_edges_s),
        }
        # Per bin: the count of every finite bucket, then of +Inf.
        self._hists: dict[str, _Bins] = {
            metric: _Bins(len(edges) + 1) for metric, edges in self._edges.items()
        }
        # Per bin: [count, sum] of the ITL (seconds, one observation per
        # token gap), input-length, output-length and TTFT (seconds)
        # histograms.
        self._means: dict[str, _Bins] = {
            "itl": _Bins(2),
            "isl": _Bins(2),
            "osl": _Bins(2),
            "ttft": _Bins(2),
        }
        # Written by the scaling logic, read by the host into its tick
        # record: what each enabled option computed on this tick.
        self.notes: dict = {}

    # ------------------------------------------------------------------
    # Feeder side. The scaling loops never call these.
    # ------------------------------------------------------------------

    @property
    def ttft_edges_s(self) -> tuple[float, ...]:
        return self._edges["ttft"]

    @property
    def isl_edges(self) -> tuple[float, ...]:
        return self._edges["isl"]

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
        oldest = self._visible_bins() - self._retain_bins
        if oldest - self._first_bin >= _DROP_CHUNK:
            self._first_bin = oldest
            for bins in (
                self._started,
                self._ended,
                *self._hists.values(),
                *self._means.values(),
            ):
                bins.drop_before(oldest)

    def set_edges(self, metric: HistogramName, edges: Sequence[float]) -> None:
        """Bucket edges of a histogram as the ``le`` labels give them. A
        change of edges drops what the histogram held."""
        edges = tuple(edges)
        if edges != self._edges[metric]:
            self._edges[metric] = edges
            self._hists[metric] = _Bins(len(edges) + 1, self._first_bin)

    def add_started(self, end_s: float, started: float) -> None:
        """Requests started in an interval ending at ``end_s`` that does not
        span a scrape."""
        row = self._started.row(self.bin_of(end_s))
        if row is not None:
            row[0] += started

    def add_ended(self, end_s: float, ended: float, succeeded: float) -> None:
        """Requests that ended, and those of them that succeeded, in an
        interval ending at ``end_s`` that does not span a scrape."""
        row = self._ended.row(self.bin_of(end_s))
        if row is not None:
            row[0] += ended
            row[1] += succeeded

    def add_mean(
        self,
        metric: Literal["itl", "isl", "osl", "ttft"],
        end_s: float,
        count: float,
        total: float,
    ) -> None:
        """Increase of ``_count`` and ``_sum`` of a histogram in an interval
        ending at ``end_s`` that does not span a scrape."""
        if count <= 0:
            return
        row = self._means[metric].row(self.bin_of(end_s))
        if row is not None:
            row[0] += count
            row[1] += total

    def observe(
        self,
        metric: HistogramName,
        observed_s: float,
        value: float,
        weight: float = 1.0,
    ) -> None:
        """``weight`` observations of ``value`` made at ``observed_s``
        (replay: the emulated histogram)."""
        if weight <= 0:
            return
        row = self._hists[metric].row(self.bin_of(observed_s))
        if row is not None:
            # ``le`` semantics: the first edge >= value.
            row[bisect_left(self._edges[metric], value)] += weight

    def add_histogram(
        self, metric: HistogramName, end_s: float, per_bucket: Sequence[float]
    ) -> None:
        """Increase of a histogram in an interval ending at ``end_s`` that
        does not span a scrape: ``per_bucket`` holds the non-cumulative
        count of every finite bucket, then of the +Inf bucket."""
        edges = self._edges[metric]
        if len(per_bucket) != len(edges) + 1:
            raise ValueError(
                f"{metric}: {len(per_bucket)} bucket increments for "
                f"{len(edges)} edges"
            )
        row = self._hists[metric].row(self.bin_of(end_s))
        if row is not None:
            for i, value in enumerate(per_bucket):
                row[i] += value

    def add_itl(self, start_s: float, end_s: float, itl_s: float, gaps: float) -> None:
        """``gaps`` token gaps of ``itl_s`` each, observed evenly over
        ``(start_s, end_s]`` (all at ``end_s`` when the span is empty)."""
        if gaps <= 0:
            return
        start_s = max(start_s, 0.0)
        span = end_s - start_s
        if span <= EPS:
            self.add_mean("itl", end_s, gaps, itl_s * gaps)
            self.observe("itl", end_s, itl_s, gaps)
            return
        step = self.scrape_interval_s
        for k in range(math.floor(start_s / step), self.bin_of(end_s) + 1):
            overlap = min(end_s, (k + 1) * step) - max(start_s, k * step)
            if overlap > 0:
                share = gaps * overlap / span
                self.add_mean("itl", (k + 1) * step, share, itl_s * share)
                self.observe("itl", (k + 1) * step, itl_s, share)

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

    @property
    def read_at_s(self) -> float:
        """The planner's time at which the series were last brought up to
        date (the clock of the last ``advance``)."""
        return self.origin_s + self._now_s

    def time_of_read(self, now_s: float) -> float:
        """The time this tick's series were read at, on the planner's clock.

        A live tick reads Prometheus first and uses the series once its
        other observations are collected. A scrape is up to 10 s old when it
        is read, which is as old as the whole-fleet policies accept: judged
        at the time of use, it would be refused in every tick of a planner
        whose ticks fall late in a scrape interval. The time of the read
        stands for the tick while it is less than one scrape interval before
        ``now_s``. Series that were not refreshed leave ``now_s`` in force,
        and turn stale."""
        waited = now_s - self.read_at_s
        if 0.0 <= waited < self.scrape_interval_s:
            return self.read_at_s
        return now_s

    @property
    def readable_lag_s(self) -> float:
        """How far the newest readable scrape is behind the clock: the lag
        of ``lag_scrapes``, more while the feeder is behind."""
        return self._now_s - self._visible_bins() * self.scrape_interval_s

    def _visible_bins(self) -> int:
        """Number of bins the planner can read (may be negative)."""
        by_clock = (
            math.floor(self._now_s / self.scrape_interval_s + EPS) - self.lag_scrapes
        )
        return min(by_clock, self._fed_bins)

    def readable_bins(self) -> int:
        """Number of scrape intervals the planner can read, from the first."""
        return max(0, self._visible_bins())

    def scrape_bin(self, index: int) -> Optional[ScrapeBin]:
        """Scrape interval ``index`` of the series; None when it is not
        readable yet or is no longer held."""
        if not self._first_bin <= index < self._visible_bins():
            return None
        ttft = self._hists["ttft"].total(index, index + 1)
        itl = self._hists["itl"].total(index, index + 1)
        _, ttft_sum = self._means["ttft"].total(index, index + 1)
        itl_count, itl_sum = self._means["itl"].total(index, index + 1)
        ended, completed = self._ended.total(index, index + 1)
        with_output, _ = self._means["osl"].total(index, index + 1)
        return ScrapeBin(
            start_s=index * self.scrape_interval_s,
            end_s=(index + 1) * self.scrape_interval_s,
            started=self._started.value(index),
            ended=ended,
            completed=completed,
            with_output=with_output,
            ttft_edges_s=self._edges["ttft"],
            ttft_buckets=tuple(ttft),
            ttft_sum_s=ttft_sum,
            itl_edges_s=self._edges["itl"],
            itl_buckets=tuple(itl),
            itl_count=itl_count,
            itl_sum_s=itl_sum,
        )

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

    def _keep(self, n_bins: int) -> None:
        """A query reads ``n_bins`` back: keep at least that many."""
        if n_bins > self._retain_bins:
            self._retain_bins = n_bins

    def increase(self, name: CounterName, window_s: float) -> Optional[float]:
        """Requests counted over ``window_s`` (>= 2 scrapes) ending at the
        newest readable scrape. None until the window is fully readable."""
        n_bins = self._bins_of(window_s, 2, "increase")
        self._keep(n_bins)
        end = self._visible_bins()
        if end < n_bins:
            return None
        return sum(self._started.value(k) for k in range(end - n_bins, end))

    def rate(self, name: CounterName, window_s: float) -> Optional[float]:
        """``increase / window_s`` in requests per second."""
        increase = self.increase(name, window_s)
        return None if increase is None else increase / window_s

    def started_over(self, window_s: float) -> Optional[tuple[float, float]]:
        """(requests started, seconds they started in) over the scrapes that
        cover the last ``window_s`` up to the newest readable one. The count
        of a scrape is the difference of two samples, so one scrape is a
        window here, where ``increase`` stands for a PromQL range and needs
        two. Fewer scrapes while no more are held; None while none is
        readable."""
        n_bins = max(1, math.ceil(window_s / self.scrape_interval_s - EPS))
        self._keep(n_bins)
        end = self._visible_bins()
        first = max(self._first_bin, end - n_bins)
        if end <= first:
            return None
        started = sum(self._started.value(k) for k in range(first, end))
        return started, (end - first) * self.scrape_interval_s

    def rolling_rate_stats(
        self, name: CounterName, window_s: float, history_s: float, q: float = 1.0
    ) -> Optional[RateStats]:
        """Max, quantile ``q`` and mean of the rolling ``window_s`` rate
        sampled at each readable scrape of the last ``history_s``. Uses the
        samples that exist (``n``); None until one full window is readable."""
        w_bins = self._bins_of(window_s, 2, "rolling rate")
        h_bins = self._bins_of(history_s, 1, "rolling rate history")
        self._keep(w_bins + h_bins)
        end = self._visible_bins()
        at = self._started.value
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
        self._keep(n_bins)
        end = self._visible_bins()
        if end < n_bins:
            return None
        per_bucket = self._hists[metric].total(end - n_bins, end)
        cum, running = [], 0.0
        for value in per_bucket[:-1]:
            running += value
            cum.append(running)
        return HistWindow(
            metric=metric,
            window_s=window_s,
            end_s=end * self.scrape_interval_s,
            edges=self._edges[metric],
            cum=tuple(cum),
            count=running + per_bucket[-1],
        )

    def _mean_parts(
        self, metric: str, window_s: float, min_scrapes: int
    ) -> Optional[tuple[float, float]]:
        n_bins = self._bins_of(window_s, min_scrapes, f"{metric} mean")
        self._keep(n_bins)
        end = self._visible_bins()
        count, total = self._means[metric].total(end - n_bins, end)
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

    def mean_isl(self, window_s: float) -> Optional[float]:
        """Mean input length of the requests whose first token came in the
        last ``window_s`` of readable scrapes (the frontend observes the
        input length and the TTFT together); None when there were none."""
        isl = self._mean_parts("isl", window_s, 2)
        return None if isl is None or isl[1] <= 0 else isl[1] / isl[0]

    def shape(self, window_s: float) -> Optional[tuple[float, float]]:
        """(mean input length, mean output length) over the last
        ``window_s`` of readable scrapes; None while either histogram
        holds no observation."""
        isl = self._mean_parts("isl", window_s, 2)
        osl = self._mean_parts("osl", window_s, 2)
        if isl is None or osl is None or isl[1] <= 0 or osl[1] <= 0:
            return None
        return isl[1] / isl[0], osl[1] / osl[0]

    def take_notes(self) -> dict:
        """What the scaling logic noted since the last call."""
        notes, self.notes = self.notes, {}
        return notes
