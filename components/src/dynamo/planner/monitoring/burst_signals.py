# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live feeder of ``LiveSignals``: reads the frontend series the
``burst_scaling`` options use from Prometheus.

One range query per refresh returns the raw cumulative series (request
counters; TTFT and input-length histograms; ``_sum`` / ``_count`` of the ITL
and output-length histograms) at the scrape grid. The increments between two
grid points are computed here, per series and aware of counter resets, then
summed over the frontend pods. That is what ``increase()`` would return for a
window of whole scrapes, without its extrapolation and without one query per
window.

Grid. Grid point j is at ``origin + j * scrape_interval`` (wall clock). A
grid point is read once it is ``lag_scrapes`` intervals old, when its sample
has been ingested, and never again. When Prometheus cannot be read the clock
still advances; ``LiveSignals.stale`` then makes the options stand down.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Optional, Protocol

from dynamo import prometheus_names
from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.live_signals import LiveSignals

logger = logging.getLogger(__name__)

_FRONTEND = prometheus_names.name_prefix.FRONTEND
_NAMES = prometheus_names.frontend_service
STARTED = f"{_FRONTEND}_{_NAMES.REQUESTS_STARTED_TOTAL}"
COMPLETED = f"{_FRONTEND}_{_NAMES.REQUESTS_TOTAL}"
TTFT = f"{_FRONTEND}_{_NAMES.TIME_TO_FIRST_TOKEN_SECONDS}"
ITL = f"{_FRONTEND}_{_NAMES.INTER_TOKEN_LATENCY_SECONDS}"
ISL = f"{_FRONTEND}_{_NAMES.INPUT_SEQUENCE_TOKENS}"
OSL = f"{_FRONTEND}_{_NAMES.OUTPUT_SEQUENCE_TOKENS}"
SERIES = (
    STARTED,
    COMPLETED,
    f"{TTFT}_bucket",
    f"{TTFT}_sum",
    f"{TTFT}_count",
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


class RangeQueryClient(Protocol):
    """``prometheus_api_client.PrometheusConnect.custom_query_range``."""

    def custom_query_range(
        self, query: str, start_time: datetime, end_time: datetime, step: str
    ) -> list[dict[str, Any]]:
        ...


def series_query(dynamo_namespace: str) -> str:
    """Selector of every series the feeder reads, for one Dynamo namespace."""
    names = "|".join(name.removeprefix(f"{_FRONTEND}_") for name in SERIES)
    namespace = dynamo_namespace.replace("\\", "\\\\").replace('"', '\\"')
    return (
        f'{{__name__=~"{_FRONTEND}_({names})",'
        f'{prometheus_names.labels.NAMESPACE}="{namespace}"}}'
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
            sla_ttft_ms=config.ttft_ms,
            sla_itl_ms=config.itl_ms,
            max_staleness_s=cfg.max_staleness_seconds,
        )
        self._origin: Optional[float] = None  # wall time of grid point 0
        self._fed = 0  # grid points read so far (the newest is _fed)
        self._baseline = True  # the next read starts a new baseline
        # Last value of every series and the grid point it was seen at.
        self._last: dict[_SeriesKey, tuple[float, int]] = {}
        self._warned_edges: set[str] = set()

    # ------------------------------------------------------------------

    def refresh(self, now_wall_s: float, model_name: Optional[str]) -> LiveSignals:
        """Read the grid points that became readable since the last call.
        Synchronous (one HTTP request): call it off the event loop."""
        step = self._step
        if self._origin is None:
            aligned = math.floor(now_wall_s / step) * step
            self._origin = aligned - (self._backfill_points + self._lag) * step
        now_s = now_wall_s - self._origin
        target = math.floor(now_s / step + 1e-9) - self._lag
        if model_name is not None and target > self._fed:
            if target - self._fed > _MAX_POINTS:
                # Too far behind (a long outage): start over from a backfill.
                self._fed = target - self._backfill_points
                self._baseline = True
                self._last.clear()
            try:
                self._read(self._fed, target, model_name)
            except Exception as error:  # the client raises library-specific errors
                logger.warning(
                    "Burst-scaling signals: Prometheus range query failed: %s", error
                )
            else:
                self._fed = target
                self._baseline = False
        self.signals.advance(now_s, fed_until_s=self._fed * step)
        return self.signals

    def _read(self, first: int, last: int, model_name: str) -> None:
        """Feed bins ``first`` .. ``last - 1`` from grid points ``first`` ..
        ``last`` (grid point ``first`` only gives the baseline when there is
        none yet)."""
        assert self._origin is not None
        step = self._step
        result = self._client.custom_query_range(
            query=series_query(self._namespace),
            start_time=datetime.fromtimestamp(
                self._origin + first * step, tz=timezone.utc
            ),
            end_time=datetime.fromtimestamp(
                self._origin + last * step, tz=timezone.utc
            ),
            step=f"{step:g}s",
        )
        wanted_model = model_name.lower()
        # increments[name][le or ""][j] summed over the frontend pods
        increments: dict[str, dict[str, dict[int, float]]] = {}
        per_series: list[tuple[str, str, _SeriesKey, dict[int, float]]] = []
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
            key: _SeriesKey = (name, tuple(sorted(labels.items())) + (("le", le),))
            points: dict[int, float] = {}
            for timestamp, raw in series.get("values") or []:
                value = float(raw)
                if math.isfinite(value):
                    points[round((float(timestamp) - self._origin) / step)] = value
            per_series.append((name, le, key, points))
        # Bucket edges of each histogram: the ``le`` set most pods agree on.
        pod_edges: dict[str, dict[tuple, set[str]]] = {}
        for name, le, key, _points in per_series:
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
        for name, le, key, points in per_series:
            if name.endswith("_bucket") and (
                pod_edges[name][key[1][:-1]] != chosen[name]
            ):
                continue
            previous = self._last.get(key)
            value_before = None if previous is None else previous[0]
            for j in range(first, last + 1):
                sample = points.get(j)
                if sample is None:
                    continue
                value = sample
                if value_before is None:
                    # First sight. On a baseline read the first grid point
                    # only sets the level; a series that appears later is a
                    # new frontend pod counting from zero.
                    increase = 0.0 if (self._baseline and j == first) else value
                elif value < value_before:
                    increase = value  # counter reset
                else:
                    increase = value - value_before
                value_before = value
                self._last[key] = (value, j)
                if j > first and increase > 0:
                    by_le = increments.setdefault(name, {}).setdefault(le, {})
                    by_le[j] = by_le.get(j, 0.0) + increase
        self._feed(first, last, increments, chosen)
        horizon = last - math.ceil(_SERIES_TTL_S / step)
        for key in [key for key, (_, seen) in self._last.items() if seen < horizon]:
            del self._last[key]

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

        edges: dict[str, list[tuple[float, str]]] = {}
        for metric, base in (("ttft", TTFT), ("isl", ISL)):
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
            signals.add_counts(end_s, plain(STARTED, j), plain(COMPLETED, j))
            signals.add_mean(
                "itl", end_s, plain(f"{ITL}_count", j), plain(f"{ITL}_sum", j)
            )
            signals.add_mean(
                "isl", end_s, plain(f"{ISL}_count", j), plain(f"{ISL}_sum", j)
            )
            signals.add_mean(
                "osl", end_s, plain(f"{OSL}_count", j), plain(f"{OSL}_sum", j)
            )
            for metric, base in (("ttft", TTFT), ("isl", ISL)):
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
                    signals.add_histogram(
                        metric, end_s, per_bucket, plain(f"{base}_sum", j)  # type: ignore[arg-type]
                    )
