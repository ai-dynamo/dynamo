# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scorecard computation and objective evaluation for EvalReport."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from global_router_gym.metrics import GlobalFrontendDelta
from global_router_gym.schema import (
    EvalReport,
    EventExecutionRecord,
    LatencyStats,
    ObjectiveResult,
    ObjectiveThresholds,
    PoolReportMetrics,
    RunProvenance,
    ScenarioSpec,
    SliceMetrics,
)


@dataclass
class RequestRecord:
    """Normalized per-request outcome produced by either live or virtual runners."""

    stream_id: str
    tenant_id: str
    client_region: str
    model: str
    session_id: str | None
    ok: bool
    status_code: int | None = None
    pool_id: str | None = None
    pool_region: str | None = None
    ttft_ms: float | None = None
    itl_ms: float | None = None
    e2e_ms: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    egress_bytes: int = 0
    error: str | None = None


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_vals[lo]
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _latency_stats(values: list[float]) -> LatencyStats:
    if not values:
        return LatencyStats()
    s = sorted(values)
    return LatencyStats(
        p50_ms=_percentile(s, 50.0),
        p95_ms=_percentile(s, 95.0),
        p99_ms=_percentile(s, 99.0),
        mean_ms=sum(s) / len(s),
    )


def _slice_from_records(
    records: list[RequestRecord],
    *,
    fallback_local_share: float | None = None,
    fallback_stickiness: float | None = None,
) -> SliceMetrics:
    total = len(records)
    ok_count = sum(1 for r in records if r.ok)
    err_count = total - ok_count
    ttfts = [r.ttft_ms for r in records if r.ok and r.ttft_ms is not None]
    itls = [r.itl_ms for r in records if r.ok and r.itl_ms is not None]
    e2es = [r.e2e_ms for r in records if r.ok and r.e2e_ms is not None]

    # Compute locality & stickiness directly when per-request pool attribution is available
    attributed = [r for r in records if r.ok and r.pool_region is not None]
    local_share: float | None
    if attributed:
        local_share = sum(
            1 for r in attributed if r.pool_region == r.client_region
        ) / len(attributed)
    else:
        local_share = fallback_local_share

    # Dynamo Global Router pins affinity per (tenant, model, session), so switching
    # models within a multi-model coding session is not a stickiness break.
    session_pools: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in records:
        if r.ok and r.session_id and r.pool_id:
            session_pools[(r.session_id, r.model)].append(r.pool_id)

    stickiness: float | None
    transitions = 0
    stayed = 0
    for pools in session_pools.values():
        for prev, curr in zip(pools, pools[1:]):
            transitions += 1
            if prev == curr:
                stayed += 1
    if transitions > 0:
        stickiness = stayed / transitions
    else:
        stickiness = fallback_stickiness

    egress_bytes = sum(r.egress_bytes for r in records)
    sessions_seen = {r.session_id for r in records if r.session_id}
    failed_sessions = {r.session_id for r in records if r.session_id and not r.ok}

    return SliceMetrics(
        requests_total=total,
        requests_ok=ok_count,
        requests_error=err_count,
        error_rate=(err_count / total) if total > 0 else 0.0,
        sessions_completed=max(0, len(sessions_seen) - len(failed_sessions)),
        sessions_incomplete=len(failed_sessions),
        input_tokens_total=sum(r.input_tokens for r in records),
        output_tokens_total=sum(r.output_tokens for r in records),
        ttft=_latency_stats(ttfts),
        itl=_latency_stats(itls),
        e2e=_latency_stats(e2es),
        local_region_share=local_share,
        session_stickiness=stickiness,
        estimated_egress_gb=(egress_bytes / (1024**3)) if egress_bytes > 0 else None,
    )


def _evaluate_thresholds(
    scope: str,
    thresholds: ObjectiveThresholds,
    metrics: SliceMetrics,
    *,
    pool_imbalance: float | None = None,
) -> list[ObjectiveResult]:
    checks: list[tuple[str, float | None, float | None, bool]] = [
        # (metric_name, threshold, observed, is_upper_bound)
        ("ttft_p50_ms", thresholds.ttft_p50_ms, metrics.ttft.p50_ms, True),
        ("ttft_p95_ms", thresholds.ttft_p95_ms, metrics.ttft.p95_ms, True),
        ("ttft_p99_ms", thresholds.ttft_p99_ms, metrics.ttft.p99_ms, True),
        ("itl_p95_ms", thresholds.itl_p95_ms, metrics.itl.p95_ms, True),
        ("e2e_p95_ms", thresholds.e2e_p95_ms, metrics.e2e.p95_ms, True),
        ("error_rate_max", thresholds.error_rate_max, metrics.error_rate, True),
        (
            "local_region_share_min",
            thresholds.local_region_share_min,
            metrics.local_region_share,
            False,
        ),
        (
            "session_stickiness_min",
            thresholds.session_stickiness_min,
            metrics.session_stickiness,
            False,
        ),
        (
            "max_pool_load_imbalance",
            thresholds.max_pool_load_imbalance,
            pool_imbalance,
            True,
        ),
    ]
    results: list[ObjectiveResult] = []
    for metric_name, threshold, observed, is_upper in checks:
        if threshold is None:
            continue
        if observed is None:
            passed = False
        elif is_upper:
            passed = observed <= threshold
        else:
            passed = observed >= threshold
        results.append(
            ObjectiveResult(
                scope=scope,
                metric=metric_name,
                threshold=threshold,
                observed=observed,
                passed=passed,
            )
        )
    return results


def build_eval_report(
    spec: ScenarioSpec,
    provenance: RunProvenance,
    records: list[RequestRecord],
    *,
    frontend_delta: GlobalFrontendDelta | None = None,
    regional_deltas: dict[str, GlobalFrontendDelta] | None = None,
    events: list[EventExecutionRecord] | None = None,
    raw_metrics: dict[str, Any] | None = None,
) -> EvalReport:
    """Aggregate per-request records and router metrics into an EvalReport."""
    fallback_local = frontend_delta.local_region_share if frontend_delta else None
    fallback_sticky = frontend_delta.session_stickiness if frontend_delta else None

    summary = _slice_from_records(
        records,
        fallback_local_share=fallback_local,
        fallback_stickiness=fallback_sticky,
    )

    by_tenant: dict[str, list[RequestRecord]] = defaultdict(list)
    by_stream: dict[str, list[RequestRecord]] = defaultdict(list)
    by_pool: dict[str, list[RequestRecord]] = defaultdict(list)
    for r in records:
        by_tenant[r.tenant_id].append(r)
        by_stream[r.stream_id].append(r)
        if r.pool_id:
            by_pool[r.pool_id].append(r)

    def _regional_fallbacks(
        recs: list[RequestRecord],
    ) -> tuple[float | None, float | None]:
        if not regional_deltas or not recs:
            return None, None
        regions = {r.client_region for r in recs}
        if len(regions) == 1:
            reg = next(iter(regions))
            rd = regional_deltas.get(reg)
            if rd is not None:
                return rd.local_region_share, rd.session_stickiness
        return None, None

    per_tenant: dict[str, SliceMetrics] = {}
    for tid, recs in sorted(by_tenant.items()):
        fl, fs = _regional_fallbacks(recs)
        per_tenant[tid] = _slice_from_records(
            recs, fallback_local_share=fl, fallback_stickiness=fs
        )

    per_stream: dict[str, SliceMetrics] = {}
    for sid, recs in sorted(by_stream.items()):
        fl, fs = _regional_fallbacks(recs)
        per_stream[sid] = _slice_from_records(
            recs, fallback_local_share=fl, fallback_stickiness=fs
        )

    pool_meta = {p.id: p for p in spec.fleet.pools}
    region_models: dict[str, set[str]] = defaultdict(set)
    for p in spec.fleet.pools:
        region_models[p.region].add(p.model)

    per_pool: dict[str, PoolReportMetrics] = {}
    if by_pool:
        for pid, recs in sorted(by_pool.items()):
            meta = pool_meta.get(pid)
            per_pool[pid] = PoolReportMetrics(
                pool_id=pid,
                region=meta.region if meta else (recs[0].pool_region or "unknown"),
                model=meta.model if meta else recs[0].model,
                requests_total=len(recs),
                requests_error=sum(1 for r in recs if not r.ok),
                ttft=_latency_stats(
                    [r.ttft_ms for r in recs if r.ok and r.ttft_ms is not None]
                ),
            )
    elif frontend_delta and frontend_delta.requests_by_pool:
        for pid, req_count in sorted(frontend_delta.requests_by_pool.items()):
            meta = pool_meta.get(pid)
            resolved_region = (
                meta.region
                if meta
                else frontend_delta.pool_regions.get(pid, pid.split("/")[0])
            )
            models_in_reg = region_models.get(resolved_region, set())
            resolved_model = (
                meta.model
                if meta
                else (
                    next(iter(models_in_reg)) if len(models_in_reg) == 1 else "unknown"
                )
            )
            per_pool[pid] = PoolReportMetrics(
                pool_id=pid,
                region=resolved_region,
                model=resolved_model,
                requests_total=req_count,
                requests_error=frontend_delta.errors_by_pool.get(pid, 0),
            )

    # Pool load imbalance: max share - min share across pools
    pool_imbalance: float | None = None
    if len(per_pool) >= 2:
        counts = [p.requests_total for p in per_pool.values()]
        total_pool_reqs = sum(counts)
        if total_pool_reqs > 0:
            shares = [c / total_pool_reqs for c in counts]
            pool_imbalance = max(shares) - min(shares)

    objective_results: list[ObjectiveResult] = []
    objective_results.extend(
        _evaluate_thresholds(
            "global",
            spec.objectives.global_thresholds,
            summary,
            pool_imbalance=pool_imbalance,
        )
    )
    for tenant_id, thresholds in spec.objectives.per_tenant.items():
        if tenant_id in per_tenant:
            objective_results.extend(
                _evaluate_thresholds(
                    f"tenant:{tenant_id}", thresholds, per_tenant[tenant_id]
                )
            )
    for stream_id, thresholds in spec.objectives.per_stream.items():
        if stream_id in per_stream:
            objective_results.extend(
                _evaluate_thresholds(
                    f"stream:{stream_id}", thresholds, per_stream[stream_id]
                )
            )

    event_records = list(events or [])
    provenance.skipped_events_count = sum(
        1 for ev in event_records if ev.status == "skipped"
    )

    passed = all(obj.passed for obj in objective_results) and summary.requests_total > 0

    return EvalReport(
        provenance=provenance,
        summary=summary,
        per_tenant=per_tenant,
        per_stream=per_stream,
        per_pool=per_pool,
        events=event_records,
        objectives=objective_results,
        passed=passed,
        raw_metrics=raw_metrics or {},
    )


def format_report_summary(report: EvalReport) -> str:
    """Render a compact human-readable scorecard table."""
    s = report.summary
    lines = [
        f"Scenario: {report.provenance.scenario_name} "
        f"[{report.provenance.execution_mode} / {report.provenance.infrastructure_provider or 'sim'}]",
        f"Status:   {'PASS' if report.passed else 'FAIL'} "
        f"(duration={report.provenance.duration_sec:.2f}s, "
        f"skipped_events={report.provenance.skipped_events_count})",
        f"Requests: total={s.requests_total} ok={s.requests_ok} err={s.requests_error} "
        f"err_rate={s.error_rate:.3%} sessions_ok={s.sessions_completed}",
        f"Latency:  TTFT p50={_fmt(s.ttft.p50_ms)} p95={_fmt(s.ttft.p95_ms)} p99={_fmt(s.ttft.p99_ms)} | "
        f"ITL p95={_fmt(s.itl.p95_ms)} | E2E p95={_fmt(s.e2e.p95_ms)}",
    ]
    if s.local_region_share is not None or s.session_stickiness is not None:
        lines.append(
            f"Routing:  local_region_share={_fmt_pct(s.local_region_share)} "
            f"session_stickiness={_fmt_pct(s.session_stickiness)}"
        )
    if report.per_pool:
        lines.append("Pools:")
        for pid, pm in report.per_pool.items():
            lines.append(
                f"  - {pid} ({pm.region}): requests={pm.requests_total} errors={pm.requests_error}"
            )
    if report.objectives:
        lines.append("Objectives:")
        for obj in report.objectives:
            mark = "PASS" if obj.passed else "FAIL"
            lines.append(
                f"  - [{mark}] {obj.scope}.{obj.metric}: observed={obj.observed} threshold={obj.threshold}"
            )
    if report.events:
        lines.append("Events:")
        for ev in report.events:
            lines.append(
                f"  - t={ev.at_ms:.0f}ms {ev.type}: {ev.status}"
                + (f" ({ev.reason})" if ev.reason else "")
            )
    return "\n".join(lines)


def _fmt(val: float | None) -> str:
    return "n/a" if val is None else f"{val:.1f}ms"


def _fmt_pct(val: float | None) -> str:
    return "n/a" if val is None else f"{val:.1%}"
