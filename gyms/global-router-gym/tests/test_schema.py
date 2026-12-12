# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ScenarioSpec, ExecutionTarget, and EvalReport schemas."""

from __future__ import annotations

from pathlib import Path

import pytest
from global_router_gym.loaders import dump_eval_report
from global_router_gym.schema import (
    SCHEMA_VERSION,
    EvalReport,
    ExecutionTarget,
    FixedModelBinding,
    FromTraceModelBinding,
    MixtureModelBinding,
    RunProvenance,
    ScenarioSpec,
    SliceMetrics,
)
from pydantic import ValidationError


def _minimal_scenario_dict() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "name": "unit-test-scenario",
        "topology": {
            "regions": ["us-east-2", "us-west-2"],
            "network": {
                "links": [
                    {
                        "from": "us-east-2",
                        "to": "us-west-2",
                        "rtt_ms": 50.0,
                        "bandwidth_gbps": 10.0,
                        "per_conn_mbps": 1000.0,
                        "egress_cost_per_gb": 0.02,
                    }
                ]
            },
        },
        "fleet": {
            "pools": [
                {
                    "id": "us-east-2/dynamo/p1",
                    "region": "us-east-2",
                    "model": "m-large",
                },
                {
                    "id": "us-west-2/dynamo/p2",
                    "region": "us-west-2",
                    "model": "m-small",
                },
            ]
        },
        "global_router": {
            "ingresses": [{"id": "gr-east", "region": "us-east-2", "replicas": 2}],
            "endpoints": {"main": {"routing": {"fixed": "gr-east"}}},
        },
        "tenants": [{"id": "t1", "tier": "enterprise", "credential_id": "tok_1"}],
        "traffic": {
            "streams": [
                {
                    "id": "s1",
                    "tenant": "t1",
                    "endpoint": "main",
                    "client_regions": {"us-east-2": 1.0},
                    "model": {"fixed": "m-large"},
                    "source": {"kind": "aiperf_synthetic", "generator": "agentic_code"},
                }
            ]
        },
    }


@pytest.mark.unit
@pytest.mark.pre_merge
def test_schema_round_trip_and_network_bandwidth():
    spec = ScenarioSpec.model_validate(_minimal_scenario_dict())
    assert spec.topology.network.links[0].bandwidth_gbps == 10.0
    assert spec.topology.network.links[0].per_conn_mbps == 1000.0
    assert spec.topology.network.links[0].egress_cost_per_gb == 0.02
    assert spec.traffic.streams[0].execution.mode == "closed_loop_sessions"

    dumped = spec.model_dump(by_alias=True)
    reloaded = ScenarioSpec.model_validate(dumped)
    assert reloaded == spec


@pytest.mark.unit
@pytest.mark.pre_merge
def test_unknown_yaml_key_rejected():
    data = _minimal_scenario_dict()
    data["typo_key"] = True
    with pytest.raises(ValidationError):
        ScenarioSpec.model_validate(data)


@pytest.mark.unit
@pytest.mark.pre_merge
def test_multi_model_binding_variants():
    data = _minimal_scenario_dict()
    data["traffic"]["streams"] = [
        {
            "id": "fixed-s",
            "tenant": "t1",
            "endpoint": "main",
            "client_regions": {"us-east-2": 1.0},
            "model": {"fixed": "m-large"},
            "source": {"kind": "aiperf_synthetic"},
        },
        {
            "id": "trace-s",
            "tenant": "t1",
            "endpoint": "main",
            "client_regions": {"us-east-2": 1.0},
            "model": {
                "from_trace": {"map": {"haiku": "m-small"}, "default": "m-large"}
            },
            "source": {"kind": "aiperf_public", "dataset": "exgentic_v2"},
        },
        {
            "id": "mix-s",
            "tenant": "t1",
            "endpoint": "main",
            "client_regions": {"us-east-2": 1.0},
            "model": {
                "mixture": [
                    {"model": "m-large", "weight": 0.3},
                    {"model": "m-small", "weight": 0.7},
                ],
                "scope": "per_request",
            },
            "source": {
                "kind": "aiperf_custom",
                "custom_dataset_type": "mooncake_trace",
                "path": "a.jsonl",
            },
        },
    ]
    spec = ScenarioSpec.model_validate(data)
    assert isinstance(spec.traffic.streams[0].model, FixedModelBinding)
    assert isinstance(spec.traffic.streams[1].model, FromTraceModelBinding)
    assert isinstance(spec.traffic.streams[2].model, MixtureModelBinding)


@pytest.mark.unit
@pytest.mark.pre_merge
def test_self_link_and_invalid_sinusoidal_rejected():
    data = _minimal_scenario_dict()
    data["topology"]["network"]["links"] = [
        {"from": "us-east-2", "to": "us-east-2", "rtt_ms": 1.0}
    ]
    with pytest.raises(ValidationError, match="must differ"):
        ScenarioSpec.model_validate(data)

    data = _minimal_scenario_dict()
    data["traffic"]["streams"][0]["execution"] = {
        "mode": "closed_loop_sessions",
        "session_arrival": {
            "type": "sinusoidal",
            "base_rate_per_sec": 5.0,
            "amplitude_per_sec": 10.0,
            "period_ms": 60000,
        },
    }
    with pytest.raises(ValidationError, match="amplitude_per_sec"):
        ScenarioSpec.model_validate(data)


@pytest.mark.unit
@pytest.mark.pre_merge
def test_execution_target_defaults_and_eval_report_dump(tmp_path: Path):
    target = ExecutionTarget(mode="virtual_replay")
    assert target.unsupported_events == "fail"
    assert target.virtual_replay is not None

    report = EvalReport(
        provenance=RunProvenance(
            scenario_name="unit",
            execution_mode="virtual_replay",
            started_at_utc="2026-12-02T00:00:00Z",
            finished_at_utc="2026-12-02T00:00:05Z",
            duration_sec=5.0,
        ),
        summary=SliceMetrics(requests_total=10, requests_ok=10),
    )
    out = dump_eval_report(report, tmp_path / "report.json")
    assert out.is_file()
    reloaded = EvalReport.model_validate_json(out.read_text(encoding="utf-8"))
    assert reloaded.summary.requests_ok == 10
