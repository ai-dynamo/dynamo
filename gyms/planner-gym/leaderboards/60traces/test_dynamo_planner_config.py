# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The saved Dynamo results ran with the planner configuration the policy names."""

import json
from pathlib import Path

import pytest
from publish_latest import planner_settings, unapplied_settings

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]

ROOT = Path(__file__).parent


def unapplied(records, wanted):
    """Per case, the settings a completed Dynamo-planner record did not run with.

    Every case of `wanted` has exactly one Dynamo-planner record. A pending one
    has no run to compare; the completed ones are compared all the same.
    """
    planner = [r for r in records if r["plan_job"]["planner"] == "planner"]
    assert sorted(r["plan_job"]["case_id"] for r in planner) == sorted(wanted)
    different = {
        record["plan_job"]["case_id"]: unapplied_settings(
            record, wanted[record["plan_job"]["case_id"]]
        )
        for record in planner
        if record["saved_status"] == "completed"
    }
    return {case: keys for case, keys in different.items() if keys}


def test_saved_dynamo_results_use_the_per_case_planner_config():
    wanted = planner_settings()
    assert len(wanted) == 60
    records = json.loads((ROOT / "inputs/results.json").read_text())["records"]
    assert unapplied(records, wanted) == {}


def test_a_pending_replacement_does_not_hide_a_completed_mismatch():
    def record(case, **fields):
        return {"plan_job": {"case_id": case, "planner": "planner"}, **fields}

    def completed(case, planner_config):
        report = {"results": [{"runtime": {"planner_config": planner_config}}]}
        return record(case, saved_status="completed", report=report)

    wanted = {"first": {"cooldown": 300}, "second": {"cooldown": 60}}
    pending = record("first", saved_status="pending")
    other = {"plan_job": {"case_id": "first", "planner": "keda"}}
    assert (
        unapplied([pending, completed("second", {"cooldown": 60}), other], wanted) == {}
    )
    assert unapplied([pending, completed("second", {"cooldown": 90})], wanted) == {
        "second": {"cooldown": (60, 90)}
    }
    with pytest.raises(AssertionError):
        unapplied([pending], wanted)
