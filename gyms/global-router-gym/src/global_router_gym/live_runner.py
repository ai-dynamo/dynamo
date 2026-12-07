# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end live runner for deployed_mocker and real_hardware targets."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

from global_router_gym.aiperf_driver import (
    CohortPlan,
    compile_cohort_plans,
    run_cohorts_aws_ssm,
    run_cohorts_local,
)
from global_router_gym.infra import AwsCdkInfraAdapter, make_infra_adapter
from global_router_gym.loaders import dump_eval_report
from global_router_gym.metrics import diff_snapshots
from global_router_gym.schema import (
    EvalReport,
    ExecutionTarget,
    RunProvenance,
    ScenarioSpec,
)
from global_router_gym.scorecard import build_eval_report
from global_router_gym.validation import validate_scenario_for_target


def run_live_scenario(
    spec: ScenarioSpec,
    target: ExecutionTarget,
    *,
    output_dir: str | Path = "runs/latest",
    dry_run: bool = False,
    max_sessions_per_cohort: int | None = None,
    duration_override_ms: float | None = None,
) -> tuple[EvalReport | None, list[CohortPlan]]:
    """Validate, resolve infra, run regional cohorts, scrape metrics, and build EvalReport."""
    if target.mode not in ("deployed_mocker", "real_hardware"):
        raise ValueError(f"run_live_scenario requires live mode, got {target.mode!r}")
    assert target.live is not None

    validation = validate_scenario_for_target(spec, target, raise_on_error=True)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()

    adapter = make_infra_adapter(target)
    env = adapter.prepare(spec)
    try:
        plans = compile_cohort_plans(spec, env, target, out_path / "aiperf")
        if dry_run:
            return None, plans

        duration_ms = (
            duration_override_ms
            if duration_override_ms is not None
            else spec.duration_ms
        )
        aiperf_cfg = target.live.aiperf

        if aiperf_cfg.coordinator == "aws_ssm":
            if isinstance(adapter, AwsCdkInfraAdapter):
                needed_regions = {p.client_region for p in plans}
                needed_bastions = {
                    r: bid
                    for r, bid in env.bastion_instances.items()
                    if r in needed_regions
                }
                adapter.ensure_bastions_online(needed_bastions)
            driver_out = run_cohorts_aws_ssm(
                plans,
                env,
                duration_ms=duration_ms,
                start_barrier_sec=aiperf_cfg.start_barrier_sec,
                timeout_sec=aiperf_cfg.timeout_sec,
                max_sessions_per_cohort=max_sessions_per_cohort,
            )
        elif aiperf_cfg.coordinator == "local":
            driver_out = run_cohorts_local(
                plans,
                duration_ms=duration_ms,
                start_barrier_sec=aiperf_cfg.start_barrier_sec,
                timeout_sec=aiperf_cfg.timeout_sec,
                use_builtin_http_fallback=aiperf_cfg.use_builtin_http_fallback,
                max_sessions_per_cohort=max_sessions_per_cohort,
            )
        else:
            raise NotImplementedError(
                f"Coordinator {aiperf_cfg.coordinator!r} is not implemented in v0.1 yet"
            )

        delta = diff_snapshots(driver_out.before_metrics, driver_out.after_metrics)
        regional_deltas = {
            reg: diff_snapshots(
                driver_out.before_metrics_by_region.get(reg, driver_out.before_metrics),
                after_snap,
            )
            for reg, after_snap in driver_out.after_metrics_by_region.items()
        }
        finished_utc = datetime.now(timezone.utc).isoformat()
        elapsed_sec = time.monotonic() - t0

        notes = [
            f"Live {target.mode} run measuring real client-observed HTTP/SSE TTFT, ITL, and E2E latency.",
            "topology.network RTT/bandwidth parameters were NOT injected (virtual_replay only).",
        ]
        provenance = RunProvenance(
            scenario_name=spec.name,
            execution_mode=target.mode,
            infrastructure_provider=env.provider,
            started_at_utc=started_utc,
            finished_at_utc=finished_utc,
            duration_sec=round(elapsed_sec, 3),
            latency_accounting_notes=notes,
        )

        report = build_eval_report(
            spec,
            provenance,
            driver_out.records,
            frontend_delta=delta,
            regional_deltas=regional_deltas,
            events=validation.skipped_events,
            raw_metrics={
                "frontend_delta": {
                    "requests_by_pool": delta.requests_by_pool,
                    "errors_by_pool": delta.errors_by_pool,
                    "local_requests": delta.local_requests,
                    "remote_requests": delta.remote_requests,
                    "affinity_hits": delta.affinity_hits,
                    "affinity_misses": delta.affinity_misses,
                    "affinity_moves": delta.affinity_moves,
                    "affinity_creates": delta.affinity_creates,
                    "affinity_errors": delta.affinity_errors,
                },
                "environment": {
                    "provider": env.provider,
                    "regional_endpoints": env.regional_endpoints,
                    "bastion_instances": env.bastion_instances,
                    "discovered_pools": env.discovered_pools,
                    "metadata": env.metadata,
                },
                "driver": driver_out.raw_outputs,
            },
        )
        dump_eval_report(report, out_path / "report.json")
        return report, plans
    finally:
        adapter.teardown()
