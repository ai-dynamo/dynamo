# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Completion feedback from the frontend's Prometheus series.

The whole-fleet policies (``mpc_scaling``, ``agent_scaling``) learn from
completion-feedback samples (``outcome_feedback.py``): the counts of ended,
completed and SLO-satisfying requests, the GPU-seconds, and a sample of
TTFT/ITL pairs. Replay telemetry carries them per request. A live planner has
the frontend's series instead (``live_signals.py``), one scrape at a time.
``FrontendFeedback`` turns every readable scrape into a sample of the same
form, so a policy reads both sources the same way.

What a scrape gives exactly: the requests that ended and those of them that
succeeded (the frontend's request counter by status), the mean TTFT and the
mean ITL. What it gives approximately:

* the share of requests within the TTFT objective is read from the TTFT
  histogram. The observations of the bucket that holds the objective are
  placed around their own mean, which the histogram's sum gives;
* the share within the ITL objective is read the same way from the ITL
  histogram, which the frontend observes per token and not per request: it
  is the share of token gaps within the objective, so a long answer counts
  for more than a short one;
* a request that completed without an output token has no latencies and
  met no objective. The frontend observes a TTFT at every first token, and
  the output length of a request that produced a token when that request
  ends. The completions of a scrape that produced a token are therefore at
  most the requests that ended in it with output, and at most the first
  tokens observed up to it that no earlier request with output has taken:
  the first token of a stream that is still open waits for that stream;
* the requests that met both objectives are the completions that produced
  a first token times both shares;
* the latency pairs are synthesized: each objective gets the measured mean
  and the share above, so the pairs hold what the scrape knows and no more;
* GPU-seconds are integrated from the worker counts the planner observes.
  A worker that drains holds its GPU and is counted where the inventory
  says so (``WorkerCounts.draining_num_*``). Where it does not, the workers
  that left the fleet are taken to drain until the inventory is settled;
* the workers a sample names are those of the inventory when it is read,
  one scrape lag after its interval. With ``fleet_over_interval`` they are
  those of the inventories around the interval instead: a worker that
  started or drained in it is named so, also when it is ready or gone by
  the time the sample is read;
* a request of one output token cannot be told apart from the others;
* a stream that fails or is cancelled after its first tokens is ended and
  not completed, but its TTFT and token gaps are in the histograms the
  shares are read from. It also ended with output: a completion without a
  token of the same scrape can be counted in its place.

Samples carry the time of the scrape they describe, which is one scrape lag
older than the planner's clock. The series keep their own clock; its fixed
origin (``LiveSignals.origin_s``) places a scrape on the planner's.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Optional, Sequence

from dynamo.planner.core.live_signals import LiveSignals, ScrapeBin
from dynamo.planner.core.types import WorkerCounts

MAX_PAIRS = 64
# Fleet observations kept for the samples that are still to be read.
_FLEET_HISTORY = 1024
# A latency just outside its objective, for a synthesized pair.
_OUTSIDE = 1.0 + 1e-6


def share_within(
    edges: Sequence[float],
    buckets: Sequence[float],
    limit: float,
    total: Optional[float] = None,
) -> Optional[tuple[float, float]]:
    """(share, mean) of the observations of a histogram that are at most
    ``limit``. ``buckets`` holds the count of every finite bucket, then of
    +Inf; ``total`` is the sum of all observations. None when the histogram
    holds nothing.

    Whole buckets below the limit count in full. In the bucket that holds the
    limit the observations are taken to lie evenly around their own mean,
    as widely as the bucket allows: far from the limit they are all on one
    side of it. Their mean is what ``total`` leaves once every other bucket
    is counted at its middle; without ``total`` it is the bucket's middle.
    A limit above the last edge is held by the +Inf bucket, which has no
    middle: its observations then count only with ``total``.
    """
    observed = sum(buckets)
    if observed <= 0:
        return None
    inside = weighted = elsewhere = 0.0
    holding = None
    for index, edge in enumerate(edges):
        low = edges[index - 1] if index else 0.0
        middle = buckets[index] * (low + edge) / 2.0
        if edge <= limit + 1e-12:
            inside += buckets[index]
            weighted += middle
        elif low < limit:
            holding = (low, edge, buckets[index])
        else:
            elsewhere += middle
    overflow = buckets[len(edges)]
    if edges and limit > edges[-1] and overflow > 0:
        # The +Inf bucket holds the limit. Its observations lie above the
        # last edge, around the mean the sum leaves them.
        if total is not None:
            low = edges[-1]
            mean = max(low, (total - weighted - elsewhere) / overflow)
            holding = (low, max(limit, 2.0 * mean - low), overflow)
    elif edges:
        elsewhere += overflow * edges[-1] * 1.5
    if holding is not None and holding[2] > 0:
        low, high, count = holding
        mean = (low + high) / 2.0
        if total is not None:
            mean = min(high, max(low, (total - weighted - elsewhere) / count))
        reach = min(mean - low, high - mean)
        if reach <= 1e-12:
            part = count if mean <= limit else 0.0
        else:
            part = count * min(1.0, max(0.0, (limit - mean + reach) / (2.0 * reach)))
        inside += part
        weighted += part * (max(low, mean - reach) + min(limit, mean + reach)) / 2.0
    return inside / observed, (weighted / inside if inside > 0 else limit)


def _two_values(
    count: int, inside: int, mean: float, objective: float, typical_inside: float
) -> list[float]:
    """``count`` latencies of which ``inside`` hold ``objective``, with ``mean``.

    Two values are used, one for each side of the objective; the mean is kept
    wherever two such values can hold it.
    """
    outside = count - inside
    if outside == 0:
        return [min(mean, objective)] * count
    if inside == 0:
        return [max(mean, objective * _OUTSIDE)] * count
    low = min(typical_inside, objective)
    high = (count * mean - inside * low) / outside
    if high <= objective:
        high = objective * _OUTSIDE
        low = min(objective, max(0.0, (count * mean - outside * high) / inside))
    return [low] * inside + [high] * outside


class FrontendFeedback:
    """Builds completion-feedback samples from ``LiveSignals``, scrape by scrape."""

    def __init__(
        self,
        *,
        ttft_ms: float,
        itl_ms: float,
        prefill_gpus: int,
        decode_gpus: int,
        fleet_over_interval: bool = False,
    ) -> None:
        """``fleet_over_interval``: name in a sample the workers of its own
        interval, for a policy that judges whether the fleet was steady in
        it. Off, a sample names the workers of the inventory it is read
        with, for a policy that budgets GPUs on the newest sample."""
        self._ttft_ms = ttft_ms
        self._itl_ms = itl_ms
        self._gpus = (prefill_gpus, decode_gpus)
        self._fleet_over_interval = fleet_over_interval
        self._next_bin: Optional[int] = None
        self._baseline_sent = False
        # Cumulative counters of the samples, and what a whole count leaves over.
        self._terminal = self._completed = self._good = 0
        self._carry = {
            "completed": 0.0,
            "failed": 0.0,
            "with_output": 0.0,
            "good": 0.0,
        }
        # The latest shares and means, kept for a scrape that observed none.
        self._ttft_share = self._itl_share = 1.0
        self._typical_ttft_ms: Optional[float] = None
        self._typical_itl_ms: Optional[float] = None
        self._mean_ttft_ms: Optional[float] = None
        self._mean_itl_ms: Optional[float] = None
        # First tokens observed of requests that have not ended yet.
        self._first_tokens = 0.0
        # (planner time, cumulative GPU-seconds) at every fleet observation.
        self._gpu_seconds: deque[tuple[float, float]] = deque()
        # (ready, starting, draining) workers of each pool.
        self._fleet = {"prefill": (0, 0, 0), "decode": (0, 0, 0)}
        # The fleet of each pool when its inventory was last settled.
        self._settled: dict[str, Optional[int]] = {"prefill": None, "decode": None}
        # (planner time, fleet) at every fleet observation.
        self._fleets: deque[tuple[float, dict[str, tuple[int, int, int]]]] = deque(
            maxlen=_FLEET_HISTORY
        )

    def observe_fleet(self, now_s: float, workers: Optional[WorkerCounts]) -> None:
        """Take the worker counts of a tick: GPUs are charged at these counts
        until the next tick."""
        if self._gpu_seconds:
            at, total = self._gpu_seconds[-1]
            rate = sum(
                sum(workers_of_pool) * gpus
                for workers_of_pool, gpus in zip(self._fleet.values(), self._gpus)
            )
            if now_s > at:
                self._gpu_seconds.append((now_s, total + rate * (now_s - at)))
        else:
            self._gpu_seconds.append((now_s, 0.0))
        for role in ("prefill", "decode") if workers is not None else ():
            ready = getattr(workers, f"ready_num_{role}") or 0
            expected = getattr(workers, f"expected_num_{role}")
            fleet = max(ready, expected or ready)
            draining = getattr(workers, f"draining_num_{role}")
            settled = self._settled[role]
            if not getattr(workers, f"{role}_scaling_in_progress"):
                self._settled[role] = fleet
            elif not draining and settled is not None:
                # An inventory that is not settled and counts no drain: the
                # workers that left the fleet may still hold their GPUs.
                draining = max(0, settled - fleet)
            self._fleet[role] = (ready, fleet - ready, draining)
        self._fleets.append((now_s, dict(self._fleet)))

    def _fleet_over(
        self, start_s: float, end_s: float
    ) -> dict[str, tuple[int, int, int]]:
        """The fleet of an interval, from the observation in effect when it
        began to the first one after its end: the workers that were ready
        at each of them, those that were ready or starting at only some
        (they started, or left), and the most that drained."""
        seen = self._fleets
        while len(seen) > 1 and seen[1][0] <= start_s:
            seen.popleft()
        around = []
        for at, fleet in seen:
            around.append(fleet)
            if at >= end_s:
                break
        over = {}
        for role in ("prefill", "decode"):
            ready = min(fleet[role][0] for fleet in around)
            size = max(fleet[role][0] + fleet[role][1] for fleet in around)
            draining = max(fleet[role][2] for fleet in around)
            over[role] = (ready, size - ready, draining)
        return over

    def _gpu_seconds_at(self, time_s: float) -> float:
        """Cumulative GPU-seconds at ``time_s``, between the observed ticks."""
        knots = self._gpu_seconds
        while len(knots) > 2 and knots[1][0] <= time_s:
            knots.popleft()
        (t0, g0), (t1, g1) = knots[0], knots[min(1, len(knots) - 1)]
        if time_s <= t0 or t1 <= t0:
            return g0
        return g0 + (g1 - g0) * min(1.0, (time_s - t0) / (t1 - t0))

    def _whole(self, name: str, amount: float, limit: Optional[int] = None) -> int:
        """The whole requests of ``amount``, carrying the rest to the next scrape."""
        self._carry[name] += amount
        whole = math.floor(self._carry[name] + 1e-9)
        if limit is not None:
            whole = min(whole, limit)
        self._carry[name] = min(1.0, self._carry[name] - whole)
        return whole

    def _latency_pairs(self, scrape: ScrapeBin, completed: int) -> list[list[float]]:
        if completed <= 0 or self._mean_ttft_ms is None or self._mean_itl_ms is None:
            return []
        count = min(MAX_PAIRS, completed)
        ttfts = _two_values(
            count,
            round(count * self._ttft_share),
            self._mean_ttft_ms,
            self._ttft_ms,
            self._typical_ttft_ms or self._mean_ttft_ms,
        )
        itls = _two_values(
            count,
            round(count * self._itl_share),
            self._mean_itl_ms,
            self._itl_ms,
            self._typical_itl_ms or self._mean_itl_ms,
        )
        return [[ttft, itl] for ttft, itl in zip(ttfts, itls)]

    def _sample(self, kind: str, start_s: float, end_s: float) -> dict[str, Any]:
        ids = {}
        fleets = self._fleet
        if self._fleet_over_interval and self._fleets:
            fleets = self._fleet_over(start_s, end_s)
        for role, (ready, starting, draining) in fleets.items():
            fleet = ready + starting
            ids[f"active_{role}_ids"] = list(range(ready))
            ids[f"starting_{role}_ids"] = list(range(ready, fleet))
            ids[f"draining_{role}_ids"] = list(range(fleet, fleet + draining))
        return {
            "kind": kind,
            "sampled_at_ms": end_s * 1000.0,
            "interval_start_ms": start_s * 1000.0,
            **ids,
            "traffic": {
                "avg_ttft_ms": 0.0,
                "ttft_count": 0,
                "avg_itl_ms": 0.0,
                "itl_count": 0,
            },
            "completion_feedback": {
                "schema_version": 1,
                "sla": {
                    "ttft_ms": self._ttft_ms,
                    "itl_ms": self._itl_ms,
                    "e2e_ms": None,
                },
                "terminal_requests": self._terminal,
                "completed_requests": self._completed,
                "good_requests": self._good,
                "good_requests_strict_itl": self._good,
                "gpu_seconds": self._gpu_seconds_at(end_s),
                "latency_samples": [],
                "latency_population": 0,
            },
        }

    def samples(self, signals: LiveSignals, now_s: float) -> list[dict[str, Any]]:
        """The samples of the scrapes that became readable since the last
        call, oldest first. ``now_s`` is the planner's clock; the samples
        are stamped on it."""
        offset = signals.origin_s
        step = signals.scrape_interval_s
        if self._next_bin is None:
            # Start with the first scrape interval that begins from now on:
            # GPUs are charged from now on as well.
            self._next_bin = max(0, math.ceil((now_s - offset) / step - 1e-9))
        out: list[dict[str, Any]] = []
        while self._next_bin < signals.readable_bins():
            scrape = signals.scrape_bin(self._next_bin)
            if scrape is None:
                # No longer held: the feeder fell behind by more than it keeps.
                self._next_bin += 1
                continue
            start_s, end_s = scrape.start_s + offset, scrape.end_s + offset
            if not self._baseline_sent:
                out.append(self._sample("baseline", start_s, start_s))
                self._baseline_sent = True
            out.append(self._scrape_sample(scrape, start_s, end_s))
            self._next_bin += 1
        return out

    def _scrape_sample(
        self, scrape: ScrapeBin, start_s: float, end_s: float
    ) -> dict[str, Any]:
        observed = sum(scrape.ttft_buckets)
        within = share_within(
            scrape.ttft_edges_s,
            scrape.ttft_buckets,
            self._ttft_ms / 1000.0,
            scrape.ttft_sum_s,
        )
        if within is not None:
            self._ttft_share, typical_s = within
            self._typical_ttft_ms = typical_s * 1000.0
            self._mean_ttft_ms = scrape.ttft_sum_s / observed * 1000.0
        within = share_within(
            scrape.itl_edges_s,
            scrape.itl_buckets,
            self._itl_ms / 1000.0,
            scrape.itl_sum_s,
        )
        if within is not None:
            self._itl_share, typical_s = within
            self._typical_itl_ms = typical_s * 1000.0
        if scrape.itl_count > 0:
            self._mean_itl_ms = scrape.itl_sum_s / scrape.itl_count * 1000.0
        completed = self._whole("completed", scrape.completed)
        failed = self._whole("failed", max(0.0, scrape.ended - scrape.completed))
        # The shares and the latency pairs are those of the completions that
        # produced a first token; the others count as completed alone. A
        # request that produced one ended with output in this scrape, and
        # its first token was observed up to it.
        self._first_tokens += observed
        with_output = self._whole("with_output", scrape.with_output)
        with_token = min(completed, with_output, math.floor(self._first_tokens + 1e-9))
        # A request that ended with output takes its first token with it,
        # whether it completed or not.
        self._first_tokens = max(0.0, self._first_tokens - with_output)
        good = self._whole(
            "good", with_token * self._ttft_share * self._itl_share, limit=with_token
        )
        self._completed += completed
        self._terminal += completed + failed
        self._good += good
        sample = self._sample("periodic", start_s, end_s)
        pairs = self._latency_pairs(scrape, with_token)
        if observed > 0 and self._mean_ttft_ms is not None:
            sample["traffic"].update(
                avg_ttft_ms=self._mean_ttft_ms, ttft_count=round(observed)
            )
        if scrape.itl_count > 0 and self._mean_itl_ms is not None:
            sample["traffic"].update(
                avg_itl_ms=self._mean_itl_ms, itl_count=round(scrape.itl_count)
            )
        sample["completion_feedback"].update(
            latency_samples=pairs, latency_population=max(with_token, len(pairs))
        )
        return sample


__all__ = ["FrontendFeedback", "MAX_PAIRS", "share_within"]
