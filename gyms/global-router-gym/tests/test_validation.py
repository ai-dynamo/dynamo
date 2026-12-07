# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for cross-reference validation and fail-fast capability checks."""

from __future__ import annotations

import pytest
from global_router_gym.schema import ExecutionTarget, ScenarioSpec
from global_router_gym.validation import (
    CapabilityError,
    validate_scenario,
    validate_scenario_for_target,
)


def _base_scenario() -> dict:
    return {
        "schema_version": "0.1",
        "name": "cap-test",
        "topology": {
            "regions": ["us-east-2", "us-west-2"],
            "network": {
                "links": [
                    {
                        "from": "us-east-2",
                        "to": "us-west-2",
                        "rtt_ms": 50.0,
                        "bandwidth_gbps": 10.0,
                    }
                ]
            },
        },
        "fleet": {
            "pools": [
                {"id": "us-east-2/dynamo/blue", "region": "us-east-2", "model": "qwen"},
                {"id": "us-west-2/dynamo/blue", "region": "us-west-2", "model": "qwen"},
            ]
        },
        "global_router": {
            "ingresses": [
                {"id": "gr-east", "region": "us-east-2", "replicas": 2},
                {"id": "gr-west", "region": "us-west-2", "replicas": 2},
            ],
            "endpoints": {"global": {"routing": "nearest_ingress"}},
        },
        "tenants": [{"id": "acme", "tier": "enterprise"}],
        "traffic": {
            "streams": [
                {
                    "id": "main-stream",
                    "tenant": "acme",
                    "endpoint": "global",
                    "client_regions": {"us-east-2": 0.5, "us-west-2": 0.5},
                    "model": {"fixed": "qwen"},
                    "source": {"kind": "aiperf_synthetic"},
                }
            ]
        },
        "events": [
            {
                "at_ms": 10000,
                "type": "pool_outage",
                "pool": "us-east-2/dynamo/blue",
                "duration_ms": 5000,
            },
            {
                "at_ms": 20000,
                "type": "link_degrade",
                "from": "us-east-2",
                "to": "us-west-2",
                "rtt_ms": 120.0,
            },
        ],
    }


@pytest.mark.unit
@pytest.mark.pre_merge
def test_cross_reference_errors_caught():
    data = _base_scenario()
    data["traffic"]["streams"][0]["model"] = {"fixed": "nonexistent-model"}
    data["traffic"]["streams"][0]["tenant"] = "ghost-tenant"
    data["events"][0]["pool"] = "missing-pool"
    spec = ScenarioSpec.model_validate(data)
    res = validate_scenario(spec)
    assert not res.ok
    joined = "\n".join(res.errors)
    assert "nonexistent-model" in joined
    assert "ghost-tenant" in joined
    assert "missing-pool" in joined


@pytest.mark.unit
@pytest.mark.pre_merge
def test_virtual_replay_supports_all_events():
    spec = ScenarioSpec.model_validate(_base_scenario())
    target = ExecutionTarget(mode="virtual_replay")
    res = validate_scenario_for_target(spec, target)
    assert res.ok
    assert res.skipped_events == []


@pytest.mark.unit
@pytest.mark.pre_merge
def test_real_hardware_fails_fast_on_unsupported_events_by_default():
    spec = ScenarioSpec.model_validate(_base_scenario())
    target = ExecutionTarget.model_validate(
        {
            "mode": "real_hardware",
            "live": {
                "infrastructure": {
                    "provider": "existing",
                    "endpoints": {"global": "http://router:8000"},
                }
            },
        }
    )
    with pytest.raises(CapabilityError, match="link_degrade"):
        validate_scenario_for_target(spec, target)


@pytest.mark.unit
@pytest.mark.pre_merge
def test_unsupported_events_skip_records_skipped_events():
    spec = ScenarioSpec.model_validate(_base_scenario())
    target = ExecutionTarget.model_validate(
        {
            "mode": "real_hardware",
            "unsupported_events": "skip",
            "live": {
                "infrastructure": {
                    "provider": "existing",
                    "endpoints": {"global": "http://router:8000"},
                }
            },
        }
    )
    res = validate_scenario_for_target(spec, target)
    assert res.ok
    assert [ev.type for ev in res.skipped_events] == ["pool_outage", "link_degrade"]
    assert all(ev.status == "skipped" for ev in res.skipped_events)


@pytest.mark.unit
@pytest.mark.pre_merge
def test_deployed_mocker_aws_cdk_supports_pool_outage_but_not_link_degrade():
    spec = ScenarioSpec.model_validate(_base_scenario())
    target = ExecutionTarget.model_validate(
        {
            "mode": "deployed_mocker",
            "unsupported_events": "skip",
            "live": {"infrastructure": {"provider": "aws_cdk"}},
        }
    )
    res = validate_scenario_for_target(spec, target)
    assert res.ok
    # pool_outage is supported on aws_cdk; link_degrade is skipped
    assert [ev.type for ev in res.skipped_events] == ["link_degrade"]
