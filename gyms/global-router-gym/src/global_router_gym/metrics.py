# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prometheus text parser and snapshot diffing for dynamo_global_frontend_* metrics."""

from __future__ import annotations

import re
import urllib.request
from dataclasses import dataclass, field

_SAMPLE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)"
    r"(?:\{(?P<labels>[^}]*)\})?\s+"
    r"(?P<value>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[+-]?Inf|NaN)"
)
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


@dataclass(frozen=True)
class MetricSample:
    name: str
    labels: tuple[tuple[str, str], ...]
    value: float

    def label_dict(self) -> dict[str, str]:
        return dict(self.labels)


@dataclass
class GlobalFrontendMetricsSnapshot:
    """Parsed snapshot of Prometheus metrics from one or more Global Frontend endpoints."""

    samples: list[MetricSample] = field(default_factory=list)

    def by_name(self, name: str) -> list[MetricSample]:
        return [s for s in self.samples if s.name == name]

    def sum_where(self, name: str, **labels: str) -> float:
        total = 0.0
        for sample in self.samples:
            if sample.name != name:
                continue
            sample_labels = dict(sample.labels)
            if all(sample_labels.get(k) == v for k, v in labels.items()):
                total += sample.value
        return total


def parse_prometheus_text(text: str) -> GlobalFrontendMetricsSnapshot:
    """Parse Prometheus text exposition format into structured samples."""
    samples: list[MetricSample] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE_RE.match(line)
        if not match:
            continue
        name = match.group("name")
        labels_raw = match.group("labels") or ""
        labels = tuple(
            sorted(
                (k, v.replace('\\"', '"').replace("\\\\", "\\"))
                for k, v in _LABEL_RE.findall(labels_raw)
            )
        )
        try:
            value = float(match.group("value"))
        except ValueError:
            continue
        samples.append(MetricSample(name=name, labels=labels, value=value))
    return GlobalFrontendMetricsSnapshot(samples=samples)


def scrape_prometheus(
    url: str, timeout_sec: float = 10.0
) -> GlobalFrontendMetricsSnapshot:
    """Scrape a Prometheus `/metrics` endpoint over HTTP."""
    with urllib.request.urlopen(url, timeout=timeout_sec) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    return parse_prometheus_text(body)


@dataclass
class GlobalFrontendDelta:
    """Derived counters across a benchmark window (after - before)."""

    requests_by_pool: dict[str, int] = field(default_factory=dict)
    errors_by_pool: dict[str, int] = field(default_factory=dict)
    pool_regions: dict[str, str] = field(default_factory=dict)
    local_requests: int = 0
    remote_requests: int = 0
    affinity_hits: int = 0
    affinity_misses: int = 0
    affinity_moves: int = 0
    affinity_creates: int = 0
    affinity_errors: int = 0

    @property
    def local_region_share(self) -> float | None:
        total = self.local_requests + self.remote_requests
        if total == 0:
            return None
        return self.local_requests / total

    @property
    def session_stickiness(self) -> float | None:
        total = self.affinity_hits + self.affinity_misses
        if total == 0:
            return None
        # Among sessions with an existing lookup, how often affinity stayed pinned
        # rather than moving pools.
        if self.affinity_hits == 0:
            return 0.0
        kept = max(0, self.affinity_hits - self.affinity_moves)
        return kept / self.affinity_hits


def diff_snapshots(
    before: GlobalFrontendMetricsSnapshot,
    after: GlobalFrontendMetricsSnapshot,
) -> GlobalFrontendDelta:
    """Compute counter deltas between pre-run and post-run Prometheus snapshots."""
    before_map: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
    for s in before.samples:
        key = (s.name, s.labels)
        before_map[key] = before_map.get(key, 0.0) + s.value

    after_map: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
    for s in after.samples:
        key = (s.name, s.labels)
        after_map[key] = after_map.get(key, 0.0) + s.value

    delta = GlobalFrontendDelta()
    for (name, labels_tuple), after_val in after_map.items():
        diff_val = max(0.0, after_val - before_map.get((name, labels_tuple), 0.0))
        if diff_val == 0.0:
            continue
        labels = dict(labels_tuple)
        count = int(round(diff_val))

        if name == "dynamo_global_frontend_requests_total":
            pool = labels.get("pool", "unknown")
            status = labels.get("status", "")
            region = labels.get("region")
            if region:
                delta.pool_regions[pool] = region
            delta.requests_by_pool[pool] = delta.requests_by_pool.get(pool, 0) + count
            if not status.startswith("2"):
                delta.errors_by_pool[pool] = delta.errors_by_pool.get(pool, 0) + count
            local_flag = labels.get("local")
            if local_flag == "true":
                delta.local_requests += count
            elif local_flag == "false":
                delta.remote_requests += count
        elif name == "dynamo_global_frontend_affinity_lookups_total":
            outcome = labels.get("outcome")
            if outcome == "hit":
                delta.affinity_hits += count
            elif outcome == "miss":
                delta.affinity_misses += count
        elif name == "dynamo_global_frontend_affinity_store_writes_total":
            reason = labels.get("reason")
            if reason == "move":
                delta.affinity_moves += count
            elif reason == "create":
                delta.affinity_creates += count
        elif name == "dynamo_global_frontend_affinity_store_errors_total":
            delta.affinity_errors += count

    return delta
