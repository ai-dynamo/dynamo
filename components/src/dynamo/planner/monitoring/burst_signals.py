# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live feeder of ``LiveSignals``: reads the frontend series the
``burst_scaling`` options use from Prometheus.

One range query per refresh returns the raw cumulative series (the counter of
started requests and, by status, of ended ones; TTFT and input-length
histograms; ``_sum`` / ``_count`` of the ITL and output-length histograms) at
the scrape grid. The increments
between two grid points are computed here, per series and aware of counter
resets, then summed over the frontend pods. That is what ``increase()`` would
return for a window of whole scrapes, without its extrapolation and without
one query per window.

Grid. Grid point j is at ``origin + j * scrape_interval`` (wall clock). A
grid point is read once it is ``lag_scrapes`` intervals old, when its sample
has been ingested, and never again. The series are fed up to the newest grid
point that holds a sample of the model. When Prometheus cannot be read, or
returns no sample of the model, the clock still advances and nothing is fed;
``LiveSignals.stale`` then makes the options stand down.

Scrapes. The value Prometheus returns at a grid point is that of the newest
scrape before it, which can be minutes old while ingestion stalls. A second
query returns the time of that scrape for each frontend, read from its
counter of started requests. A frontend has a sample at a grid point only
when its scrape is newer than the grid point before it: a value that an
older scrape left behind is not a sample. A grid point is fed when a
frontend has a sample at it and no frontend returned an older scrape, so
the series count every frontend Prometheus returns. A stalled Prometheus,
or a stalled scrape of one frontend, therefore turns the series stale and
is not read as intervals without traffic, and a scrape is less than one
interval older than the grid point that holds it. When scrapes return, what
a counter gained meanwhile is spread over the grid points in between (below).

Failed scrapes. Prometheus marks the series of a frontend it fails to scrape
stale and returns none of them, as for a frontend that is gone; its ``up``
is 0 in the first case and absent in the second. A third query, sent only
when a frontend that had a sample has none, reads ``up``. No grid point is
fed while the scrape of a frontend fails, for up to ``max_staleness_seconds``
after its last sample: a frontend that still serves requests is not left out
of the counts. After that the series go on without it.

A series never adds more than it gained since its last sample:

* the first sample of a series only sets its level when its frontend has not
  been scraped before. What it counted before (a frontend older than the
  Prometheus history, or one whose earlier samples are gone) is not an
  increase of that scrape;
* a series that appears on a frontend already scraped did not exist at that
  scrape: the frontend creates a series at its first event, such as the
  first request that ends with a new error type. It counts from zero;
* an increase between two samples more than one grid point apart (a scrape
  or Prometheus outage) is spread evenly over the grid points in between.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Optional, Protocol

from prometheus_api_client import PrometheusApiClientException
from requests import RequestException

from dynamo import prometheus_names
from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.live_signals import LiveSignals

logger = logging.getLogger(__name__)

_FRONTEND = prometheus_names.name_prefix.FRONTEND
_NAMES = prometheus_names.frontend_service
STARTED = f"{_FRONTEND}_{_NAMES.REQUESTS_STARTED_TOTAL}"
ENDED = f"{_FRONTEND}_{_NAMES.REQUESTS_TOTAL}"
TTFT = f"{_FRONTEND}_{_NAMES.TIME_TO_FIRST_TOKEN_SECONDS}"
ITL = f"{_FRONTEND}_{_NAMES.INTER_TOKEN_LATENCY_SECONDS}"
ISL = f"{_FRONTEND}_{_NAMES.INPUT_SEQUENCE_TOKENS}"
OSL = f"{_FRONTEND}_{_NAMES.OUTPUT_SEQUENCE_TOKENS}"
SERIES = (
    STARTED,
    ENDED,
    f"{TTFT}_bucket",
    f"{TTFT}_sum",
    f"{TTFT}_count",
    f"{ITL}_bucket",
    f"{ITL}_sum",
    f"{ITL}_count",
    f"{ISL}_bucket",
    f"{ISL}_sum",
    f"{ISL}_count",
    f"{OSL}_sum",
    f"{OSL}_count",
)
# Grid points one query may span; a longer gap starts over from a backfill.
_MAX_POINTS = 2000
# Forget a series that has not been seen for this many seconds.
_SERIES_TTL_S = 3600.0

_SeriesKey = tuple[str, tuple[tuple[str, str], ...]]
# The labels Prometheus gives every series of one scrape target.
_TARGET_LABELS = ("job", "instance", "pod")
_Target = tuple[str, ...]


class RangeQueryClient(Protocol):
    """``prometheus_api_client.PrometheusConnect.custom_query_range``."""

    def custom_query_range(
        self, query: str, start_time: datetime, end_time: datetime, step: str
    ) -> list[dict[str, Any]]:
        ...


def _namespace_matcher(dynamo_namespace: str) -> str:
    namespace = dynamo_namespace.replace("\\", "\\\\").replace('"', '\\"')
    return f'{prometheus_names.labels.NAMESPACE}="{namespace}"'


def series_query(dynamo_namespace: str) -> str:
    """Selector of every series the feeder reads, for one Dynamo namespace."""
    names = "|".join(name.removeprefix(f"{_FRONTEND}_") for name in SERIES)
    return (
        f'{{__name__=~"{_FRONTEND}_({names})",'
        f"{_namespace_matcher(dynamo_namespace)}}}"
    )


def scrape_time_query(dynamo_namespace: str) -> str:
    """The time of the newest scrape behind each grid point, per model and
    scrape target.

    Read from the counter of started requests alone: a scrape samples every
    series of a frontend at once, and ``timestamp()`` fails over series that
    differ only in their metric name.
    """
    by = ", ".join((prometheus_names.labels.MODEL, *_TARGET_LABELS))
    started = f"{STARTED}{{{_namespace_matcher(dynamo_namespace)}}}"
    return f"max by ({by}) (timestamp({started}))"


def scrape_health_query(dynamo_namespace: str, window_s: float) -> str:
    """``up`` of the scrape targets that exposed the counter of started
    requests in the last ``window_s`` seconds: 0 while Prometheus fails to
    scrape a frontend, and no series once it is no longer a target."""
    by = ", ".join(_TARGET_LABELS)
    started = f"{STARTED}{{{_namespace_matcher(dynamo_namespace)}}}"
    return (
        f"max by ({by}) (up) and on ({by}) "
        f"max by ({by}) (last_over_time({started}[{round(window_s * 1000)}ms]))"
    )


class PrometheusSignalFeeder:
    """Owns the ``LiveSignals`` of a live planner."""

    def __init__(self, config: PlannerConfig, client: RangeQueryClient) -> None:
        cfg = config.burst_scaling.signals
        self._client = client
        self._namespace = config.namespace
        self._step = float(cfg.scrape_interval_seconds)
        self._lag = cfg.lag_scrapes
        self._backfill_points = math.ceil(cfg.backfill_seconds / self._step)
        self.signals = LiveSignals(
            scrape_interval_s=self._step,
            lag_scrapes=self._lag,
            max_staleness_s=cfg.max_staleness_seconds,
        )
        self._origin: Optional[float] = None  # wall time of grid point 0
        self._fed = 0  # newest grid point fed
        # Last value of every series and the grid point it was seen at.
        self._last: dict[_SeriesKey, tuple[float, int]] = {}
        # The newest grid point every scrape target had a sample at.
        self._target_seen: dict[_Target, int] = {}
        # Grid points a frontend whose scrape fails is waited for, and the
        # frontends that are being waited for.
        self._wait_points = math.floor(cfg.max_staleness_seconds / self._step)
        self._failing: set[_Target] = set()
        self._warned_edges: set[str] = set()

    # ------------------------------------------------------------------

    def refresh(self, now_wall_s: float, model_name: Optional[str]) -> LiveSignals:
        """Read the grid points that became readable since the last call.
        Synchronous (HTTP requests): call it off the event loop."""
        step = self._step
        if self._origin is None:
            aligned = math.floor(now_wall_s / step) * step
            self._origin = aligned - (self._backfill_points + self._lag) * step
            self.signals.origin_s = self._origin
        now_s = now_wall_s - self._origin
        target = math.floor(now_s / step + 1e-9) - self._lag
        if model_name is not None and target > self._fed:
            # Too far behind (a long outage): start over from a backfill.
            restart = target - self._fed > _MAX_POINTS
            first = target - self._backfill_points if restart else self._fed
            if restart:
                self._last.clear()
                self._target_seen.clear()
            try:
                # The scrape times first: a value read after them is at
                # least as new as the scrape they stand for.
                scrapes = self._query(scrape_time_query(self._namespace), first, target)
                sampled, incomplete = self._scraped(scrapes, first, target, model_name)
                unscraped = self._unscraped(sampled, first, target)
                if unscraped:
                    window_s = (self._wait_points + 1) * step
                    health = self._query(
                        scrape_health_query(self._namespace, window_s), first, target
                    )
                    incomplete |= self._failed(health, unscraped)
                else:
                    self._failing.clear()
                result = self._query(series_query(self._namespace), first, target)
            except (PrometheusApiClientException, RequestException) as error:
                logger.warning(
                    "Burst-scaling signals: Prometheus range query failed: %s", error
                )
            else:
                newest = self._read(
                    result, first, target, model_name, sampled, incomplete
                )
                # Nothing read leaves the series where they were: stale.
                if newest is not None:
                    self._fed = newest
        self.signals.advance(now_s, fed_until_s=self._fed * step)
        return self.signals

    def _query(self, query: str, first: int, last: int) -> list[dict[str, Any]]:
        assert self._origin is not None
        step = self._step
        return self._client.custom_query_range(
            query=query,
            start_time=datetime.fromtimestamp(
                self._origin + first * step, tz=timezone.utc
            ),
            end_time=datetime.fromtimestamp(
                self._origin + last * step, tz=timezone.utc
            ),
            step=f"{step:g}s",
        )

    def _scraped(
        self, result: list[dict[str, Any]], first: int, last: int, model_name: str
    ) -> tuple[dict[_Target, set[int]], set[int]]:
        """Of the grid points ``first`` .. ``last``: those at which each
        scrape target of the model has a sample (its scrape is newer than
        the grid point before), and those at which a target returned what an
        older scrape left behind."""
        assert self._origin is not None
        step = self._step
        wanted_model = model_name.lower()
        sampled: dict[_Target, set[int]] = {}
        left_behind: set[int] = set()
        for series in result or []:
            labels = series.get("metric") or {}
            model = labels.get(prometheus_names.labels.MODEL)
            if (model or "").lower() != wanted_model:
                continue
            scrape_target = tuple(labels.get(label, "") for label in _TARGET_LABELS)
            points = sampled.setdefault(scrape_target, set())
            for timestamp, raw in series.get("values") or []:
                j = round((float(timestamp) - self._origin) / step)
                if not first <= j <= last:
                    continue
                if float(raw) - self._origin > (j - 1) * step + 1e-6:
                    points.add(j)
                else:
                    left_behind.add(j)
        return sampled, left_behind

    def _unscraped(
        self, sampled: dict[_Target, set[int]], first: int, last: int
    ) -> dict[_Target, set[int]]:
        """The grid points after ``first`` at which a scrape target has no
        sample although it had one within the ``_wait_points`` before."""
        unscraped: dict[_Target, set[int]] = {}
        for scrape_target in {*self._target_seen, *sampled}:
            points = sampled.get(scrape_target, set())
            before = first if first in points else self._target_seen.get(scrape_target)
            for j in range(first + 1, last + 1):
                if j in points:
                    before = j
                elif before is not None and j - before <= self._wait_points:
                    unscraped.setdefault(scrape_target, set()).add(j)
        return unscraped

    def _failed(
        self, result: list[dict[str, Any]], unscraped: dict[_Target, set[int]]
    ) -> set[int]:
        """The grid points of ``unscraped`` at which Prometheus failed to
        scrape the target (its ``up`` is 0): the target is not gone."""
        assert self._origin is not None
        failed: set[int] = set()
        failing: set[_Target] = set()
        for series in result or []:
            labels = series.get("metric") or {}
            scrape_target = tuple(labels.get(label, "") for label in _TARGET_LABELS)
            points = unscraped.get(scrape_target, ())
            for timestamp, raw in series.get("values") or []:
                j = round((float(timestamp) - self._origin) / self._step)
                if j in points and float(raw) == 0.0:
                    failed.add(j)
                    failing.add(scrape_target)
        for scrape_target in failing - self._failing:
            logger.warning(
                "Burst-scaling signals: Prometheus fails to scrape frontend %s; "
                "the series wait for it for up to %g s",
                "/".join(label for label in scrape_target if label),
                self._wait_points * self._step,
            )
        self._failing = failing
        return failed

    def _read(
        self,
        result: list[dict[str, Any]],
        first: int,
        last: int,
        model_name: str,
        sampled: dict[_Target, set[int]],
        incomplete: set[int],
    ) -> Optional[int]:
        """Feed the bins after grid point ``first`` from the samples at grid
        points ``first`` .. ``last``. ``sampled`` are the grid points at
        which each scrape target has a sample, ``incomplete`` those at
        which one is not counted: it returned an older scrape, or its
        scrape failed. Returns the newest grid point fed, the newest with a
        sample that is not incomplete; None when there is none."""
        assert self._origin is not None
        step = self._step
        wanted_model = model_name.lower()
        # increments[name][le or ""][j] summed over the frontend pods
        increments: dict[str, dict[str, dict[int, float]]] = {}
        per_series: list[tuple[str, str, _SeriesKey, _Target, dict[int, float]]] = []
        # The grid points every scrape target has a sample at in this read.
        target_points: dict[_Target, set[int]] = {}
        complete = set().union(*sampled.values()) - incomplete
        newest = max(complete, default=first)
        for series in result or []:
            labels = dict(series.get("metric") or {})
            name = labels.pop("__name__", "")
            # The frontend lowercases model names in its labels.
            if (
                name not in SERIES
                or (labels.get("model") or "").lower() != wanted_model
            ):
                continue
            le = labels.pop("le", "")
            if name == ENDED:
                # Summed per status, as a histogram is per bucket.
                le = labels.get("status", "")
            key: _SeriesKey = (name, tuple(sorted(labels.items())) + (("le", le),))
            scrape_target = tuple(labels.get(label, "") for label in _TARGET_LABELS)
            scraped = sampled.get(scrape_target, ())
            points: dict[int, float] = {}
            for timestamp, raw in series.get("values") or []:
                value = float(raw)
                j = round((float(timestamp) - self._origin) / step)
                # What an older scrape left behind is not a sample. The grid
                # points after the newest one fed are read again.
                if math.isfinite(value) and first <= j <= newest and j in scraped:
                    points[j] = value
            per_series.append((name, le, key, scrape_target, points))
            target_points.setdefault(scrape_target, set()).update(points)
        # Bucket edges of each histogram: the ``le`` set most pods agree on.
        pod_edges: dict[str, dict[tuple, set[str]]] = {}
        for name, le, key, _target, _points in per_series:
            if name.endswith("_bucket"):
                pod_edges.setdefault(name, {}).setdefault(key[1][:-1], set()).add(le)
        chosen: dict[str, frozenset[str]] = {}
        for name, pods in pod_edges.items():
            votes = Counter(frozenset(les) for les in pods.values())
            chosen[name] = votes.most_common(1)[0][0]
            if len(votes) > 1 and name not in self._warned_edges:
                self._warned_edges.add(name)
                logger.warning(
                    "Burst-scaling signals: frontend pods disagree on the bucket "
                    "edges of %s; pods with other edges are ignored",
                    name,
                )
        # A pod with other edges is left out of the whole histogram: its
        # ``_count`` without its buckets would all land in the +Inf bucket.
        rejected: dict[str, set[tuple]] = {
            name.removesuffix("_bucket"): {
                pod for pod, les in pods.items() if les != chosen[name]
            }
            for name, pods in pod_edges.items()
        }
        for name, le, key, scrape_target, points in per_series:
            base = name.rsplit("_", 1)[0]
            if key[1][:-1] in rejected.get(base, ()):
                continue
            previous = self._last.get(key)
            for j in sorted(points):
                value = points[j]
                if previous is None:
                    scraped_before = self._scraped_before(
                        scrape_target, j, target_points[scrape_target]
                    )
                    if scraped_before is None:
                        previous = self._last[key] = (value, j)  # sets the level
                        continue
                    # The series did not exist at its frontend's last scrape.
                    previous = (0.0, scraped_before)
                value_before, j_before = previous
                if j <= j_before:
                    continue
                # A counter that went down was reset to zero.
                increase = value if value < value_before else value - value_before
                previous = self._last[key] = (value, j)
                if increase <= 0:
                    continue
                # Evenly over the grid points since the last sample; the
                # share of those fed before this read is dropped.
                share = increase / (j - j_before)
                by_le = increments.setdefault(name, {}).setdefault(le, {})
                for i in range(max(j_before, first) + 1, j + 1):
                    by_le[i] = by_le.get(i, 0.0) + share
        self._feed(first, newest, increments, chosen)
        for scrape_target, seen_at in target_points.items():
            if seen_at:
                self._target_seen[scrape_target] = max(
                    max(seen_at), self._target_seen.get(scrape_target, first)
                )
        horizon = last - math.ceil(_SERIES_TTL_S / step)
        for key in [key for key, (_, seen) in self._last.items() if seen < horizon]:
            del self._last[key]
        for scrape_target in [
            t for t, seen in self._target_seen.items() if seen < horizon
        ]:
            del self._target_seen[scrape_target]
        return newest if complete else None

    def _scraped_before(
        self, scrape_target: _Target, j: int, points: set[int]
    ) -> Optional[int]:
        """The newest grid point before ``j`` at which ``scrape_target`` had a
        sample, in this read (``points``) or an earlier one; None when it
        was not scraped before."""
        earlier = [point for point in points if point < j]
        seen = self._target_seen.get(scrape_target)
        if seen is not None and seen < j:
            earlier.append(seen)
        return max(earlier, default=None)

    def _feed(
        self,
        first: int,
        last: int,
        increments: dict[str, dict[str, dict[int, float]]],
        chosen: dict[str, frozenset[str]],
    ) -> None:
        signals, step = self.signals, self._step

        def plain(name: str, j: int) -> float:
            return increments.get(name, {}).get("", {}).get(j, 0.0)

        histograms = (("ttft", TTFT), ("isl", ISL), ("itl", ITL))
        edges: dict[str, list[tuple[float, str]]] = {}
        for metric, base in histograms:
            les = chosen.get(f"{base}_bucket")
            if les is None:
                continue
            finite = sorted(
                (float(le), le) for le in les if le not in ("+Inf", "Inf", "inf")
            )
            edges[metric] = finite
            signals.set_edges(metric, [edge for edge, _ in finite])  # type: ignore[arg-type]
        for j in range(first + 1, last + 1):
            end_s = j * step  # closes bin j - 1
            signals.add_started(end_s, plain(STARTED, j))
            by_status = increments.get(ENDED, {})
            signals.add_ended(
                end_s,
                sum(points.get(j, 0.0) for points in by_status.values()),
                by_status.get(_NAMES.status.SUCCESS, {}).get(j, 0.0),
            )
            signals.add_mean(
                "itl", end_s, plain(f"{ITL}_count", j), plain(f"{ITL}_sum", j)
            )
            signals.add_mean(
                "isl", end_s, plain(f"{ISL}_count", j), plain(f"{ISL}_sum", j)
            )
            signals.add_mean(
                "osl", end_s, plain(f"{OSL}_count", j), plain(f"{OSL}_sum", j)
            )
            signals.add_mean(
                "ttft", end_s, plain(f"{TTFT}_count", j), plain(f"{TTFT}_sum", j)
            )
            for metric, base in histograms:
                if metric not in edges:
                    continue
                by_le = increments.get(f"{base}_bucket", {})
                total = plain(f"{base}_count", j)
                per_bucket, below = [], 0.0
                for _edge, le in edges[metric]:
                    cumulative = by_le.get(le, {}).get(j, 0.0)
                    per_bucket.append(max(0.0, cumulative - below))
                    below = max(below, cumulative)
                per_bucket.append(max(0.0, total - below))  # the +Inf bucket
                if total > 0:
                    signals.add_histogram(metric, end_s, per_bucket)  # type: ignore[arg-type]
