# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Prometheus metrics parsing, diffing, and scorecard evaluation."""

from __future__ import annotations

import pytest

from global_router_gym.loaders import load_scenario
from global_router_gym.metrics import diff_snapshots, parse_prometheus_text
from global_router_gym.schema import EventExecutionRecord, RunProvenance
from global_router_gym.scorecard import (
    RequestRecord,
    build_eval_report,
    format_report_summary,
)

from pathlib import Path

GYM_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_BEFORE = """
# HELP dynamo_global_frontend_requests_total Total forwarded requests
dynamo_global_frontend_requests_total{pool="us-east-2/dynamo/blue",region="us-east-2",local="true",status="200"} 10
dynamo_global_frontend_requests_total{pool="us-west-2/dynamo/blue",region="us-west-2",local="false",status="200"} 2
dynamo_global_frontend_affinity_lookups_total{outcome="hit"} 8
dynamo_global_frontend_affinity_lookups_total{outcome="miss"} 4
dynamo_global_frontend_affinity_store_writes_total{reason="create"} 4
dynamo_global_frontend_affinity_store_writes_total{reason="move"} 0
"""

SAMPLE_AFTER = """
dynamo_global_frontend_requests_total{pool="us-east-2/dynamo/blue",region="us-east-2",local="true",status="200"} 95
dynamo_global_frontend_requests_total{pool="us-west-2/dynamo/blue",region="us-west-2",local="false",status="200"} 17
dynamo_global_frontend_affinity_lookups_total{outcome="hit"} 88
dynamo_global_frontend_affinity_lookups_total{outcome="miss"} 24
dynamo_global_frontend_affinity_store_writes_total{reason="create"} 24
dynamo_global_frontend_affinity_store_writes_total{reason="move"} 4
"""


@pytest.mark.unit
@pytest.mark.pre_merge
def test_prometheus_diff_computes_locality_and_stickiness():
    before = parse_prometheus_text(SAMPLE_BEFORE)
    after = parse_prometheus_text(SAMPLE_AFTER)
    delta = diff_snapshots(before, after)

    assert delta.requests_by_pool["us-east-2/dynamo/blue"] == 85
    assert delta.requests_by_pool["us-west-2/dynamo/blue"] == 15
    assert delta.pool_regions["us-east-2/dynamo/blue"] == "us-east-2"
    assert delta.pool_regions["us-west-2/dynamo/blue"] == "us-west-2"
    assert delta.local_region_share == pytest.approx(0.85)
    # 80 affinity hits, 4 moves -> 76/80 = 0.95 stickiness
    assert delta.session_stickiness == pytest.approx(0.95)


@pytest.mark.unit
@pytest.mark.pre_merge
def test_scorecard_attributes_regional_deltas_to_single_region_tenants():
    spec = load_scenario(GYM_ROOT / "scenarios" / "03_locality_vs_congestion.yaml")
    records = [
        RequestRecord(
            stream_id="west-baseline",
            tenant_id="west-steady",
            client_region="us-west-2",
            model="Qwen/Qwen3-0.6B",
            session_id="w1",
            ok=True,
            status_code=200,
            ttft_ms=50.0,
            itl_ms=6.0,
            e2e_ms=200.0,
        ),
        RequestRecord(
            stream_id="east-surge",
            tenant_id="east-heavy",
            client_region="us-east-2",
            model="Qwen/Qwen3-0.6B",
            session_id="e1",
            ok=True,
            status_code=200,
            ttft_ms=60.0,
            itl_ms=6.0,
            e2e_ms=220.0,
        ),
    ]
    west_delta = diff_snapshots(
        parse_prometheus_text(""),
        parse_prometheus_text(
            'dynamo_global_frontend_requests_total{pool="west/blue",region="us-west-2",local="true",status="200"} 10\n'
        ),
    )
    east_delta = diff_snapshots(
        parse_prometheus_text(""),
        parse_prometheus_text(
            'dynamo_global_frontend_requests_total{pool="east/blue",region="us-east-2",local="true",status="200"} 8\n'
            'dynamo_global_frontend_requests_total{pool="west/blue",region="us-west-2",local="false",status="200"} 2\n'
        ),
    )
    prov = RunProvenance(
        scenario_name=spec.name,
        execution_mode="deployed_mocker",
        infrastructure_provider="aws_cdk",
        started_at_utc="2026-12-02T00:00:00Z",
        finished_at_utc="2026-12-02T00:00:10Z",
        duration_sec=10.0,
    )
    report = build_eval_report(
        spec,
        prov,
        records,
        frontend_delta=west_delta,
        regional_deltas={"us-west-2": west_delta, "us-east-2": east_delta},
    )
    assert report.passed
    assert report.per_tenant["west-steady"].local_region_share == pytest.approx(1.0)
    assert report.per_tenant["east-heavy"].local_region_share == pytest.approx(0.8)
    assert report.per_pool["west/blue"].region == "us-west-2"


@pytest.mark.unit
@pytest.mark.pre_merge
def test_scorecard_evaluates_objectives_and_records_skipped_events():
    spec = load_scenario(GYM_ROOT / "scenarios" / "01_single_region_baseline.yaml")
    records = [
        RequestRecord(
            stream_id="coding-sessions",
            tenant_id="coding-default",
            client_region="us-east-2",
            model="Qwen/Qwen3-0.6B",
            session_id=f"s{i // 4}",
            ok=True,
            status_code=200,
            pool_id="us-east-2/dynamo/pool-a",
            pool_region="us-east-2",
            ttft_ms=120.0 + i,
            itl_ms=12.0,
            e2e_ms=300.0 + i,
            input_tokens=512,
            output_tokens=32,
        )
        for i in range(20)
    ]
    prov = RunProvenance(
        scenario_name=spec.name,
        execution_mode="deployed_mocker",
        infrastructure_provider="existing",
        started_at_utc="2026-12-02T00:00:00Z",
        finished_at_utc="2026-12-02T00:00:10Z",
        duration_sec=10.0,
    )
    skipped = [
        EventExecutionRecord(
            at_ms=5000.0, type="link_degrade", status="skipped", reason="not supported"
        )
    ]
    report = build_eval_report(spec, prov, records, events=skipped)
    assert report.passed
    assert report.provenance.skipped_events_count == 1
    assert report.summary.session_stickiness == pytest.approx(1.0)
    text = format_report_summary(report)
    assert "PASS" in text
    assert "skipped_events=1" in text
