# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests for the virtual-clock Rust `global-router-sim` fleet runner."""

from __future__ import annotations

from pathlib import Path

import pytest
from global_router_gym.cli import main as cli_main
from global_router_gym.loaders import load_execution_target, load_scenario
from global_router_gym.virtual_runner import run_virtual_scenario

GYM_ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = sorted((GYM_ROOT / "scenarios").glob("*.yaml"))
VIRTUAL_TARGET = GYM_ROOT / "targets" / "virtual_replay.example.yaml"


@pytest.mark.unit
@pytest.mark.pre_merge
@pytest.mark.parametrize("scenario_path", SCENARIOS, ids=[p.name for p in SCENARIOS])
def test_all_bundled_scenarios_run_in_virtual_replay(
    scenario_path: Path, tmp_path: Path
):
    spec = load_scenario(scenario_path)
    target = load_execution_target(VIRTUAL_TARGET)

    report = run_virtual_scenario(
        spec,
        target,
        output_dir=tmp_path / scenario_path.stem,
        max_sessions_per_cohort=12,
    )
    assert report.provenance.execution_mode == "virtual_replay"
    assert report.summary.requests_total > 0
    assert report.summary.requests_ok > 0
    assert report.summary.ttft.p50_ms is not None
    assert (tmp_path / scenario_path.stem / "report.json").is_file()


@pytest.mark.unit
@pytest.mark.pre_merge
def test_virtual_replay_is_deterministic_for_identical_seed(tmp_path: Path):
    spec = load_scenario(GYM_ROOT / "scenarios" / "03_locality_vs_congestion.yaml")
    target = load_execution_target(VIRTUAL_TARGET)

    r1 = run_virtual_scenario(
        spec, target, output_dir=tmp_path / "r1", max_sessions_per_cohort=10
    )
    r2 = run_virtual_scenario(
        spec, target, output_dir=tmp_path / "r2", max_sessions_per_cohort=10
    )

    assert r1.summary.requests_total == r2.summary.requests_total
    assert r1.summary.ttft.p95_ms == pytest.approx(r2.summary.ttft.p95_ms)
    assert r1.summary.local_region_share == pytest.approx(r2.summary.local_region_share)
    assert r1.summary.session_stickiness == pytest.approx(r2.summary.session_stickiness)


@pytest.mark.unit
@pytest.mark.pre_merge
def test_affinity_beats_round_robin_on_stickiness_and_prefix_ttft(tmp_path: Path):
    spec = load_scenario(GYM_ROOT / "scenarios" / "04_affinity_vs_balancing.yaml")
    target = load_execution_target(VIRTUAL_TARGET)

    aff_report = run_virtual_scenario(
        spec, target, output_dir=tmp_path / "affinity", max_sessions_per_cohort=15
    )

    rr_spec = spec.model_copy(deep=True)
    rr_spec.global_router.policy.type = "round_robin"
    rr_report = run_virtual_scenario(
        rr_spec, target, output_dir=tmp_path / "round_robin", max_sessions_per_cohort=15
    )

    assert aff_report.summary.session_stickiness is not None
    assert rr_report.summary.session_stickiness is not None
    assert aff_report.summary.session_stickiness > rr_report.summary.session_stickiness
    assert aff_report.summary.ttft.mean_ms is not None
    assert rr_report.summary.ttft.mean_ms is not None
    assert aff_report.summary.ttft.mean_ms < rr_report.summary.ttft.mean_ms


@pytest.mark.unit
@pytest.mark.pre_merge
def test_perturbation_events_execute_in_virtual_replay(tmp_path: Path):
    # Scenario 07 has both link_degrade and pool_outage events; also inject an affinity_store_outage!
    from global_router_gym.schema import AffinityStoreOutageEvent

    spec = load_scenario(
        GYM_ROOT / "scenarios" / "07_isp_multi_tenant_multi_region.yaml"
    )
    spec.events.append(
        AffinityStoreOutageEvent(at_ms=500.0, region="us-east-2", duration_ms=5000.0)
    )
    target = load_execution_target(VIRTUAL_TARGET)

    report = run_virtual_scenario(
        spec, target, output_dir=tmp_path / "isp", max_sessions_per_cohort=12
    )
    executed_types = {ev.type for ev in report.events if ev.status == "executed"}
    assert {"link_degrade", "pool_outage", "affinity_store_outage"} <= executed_types
    # Circuit breaker / backend errors should be observed during the outage window
    east_stats = report.raw_metrics["router_stats_by_region"]["us-east-2"]
    assert east_stats["affinity_failures"] >= 1 or east_stats["affinity_skipped"] >= 1


@pytest.mark.unit
@pytest.mark.pre_merge
def test_cli_runs_virtual_replay_scenario(tmp_path: Path):
    rc = cli_main(
        [
            "run",
            str(GYM_ROOT / "scenarios" / "01_single_region_baseline.yaml"),
            "--target",
            str(VIRTUAL_TARGET),
            "--max-sessions",
            "8",
            "--output",
            str(tmp_path / "cli_out"),
        ]
    )
    assert rc == 0
    assert (tmp_path / "cli_out" / "report.json").is_file()
