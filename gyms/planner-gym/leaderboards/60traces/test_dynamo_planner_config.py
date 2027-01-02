# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The saved results of each tuned planner ran with the per-case settings the policy names."""

import json
from pathlib import Path

import pytest
from publish_latest import PER_CASE, per_case_settings, unapplied_settings

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]

ROOT = Path(__file__).parent


def unapplied(records, wanted, planner):
    """Per case, the settings a completed record of `planner` did not run with.

    Every case of `wanted` has exactly one record of `planner`. A pending one
    has no run to compare; the completed ones are compared all the same.
    """
    runs = [r for r in records if r["plan_job"]["planner"] == planner]
    assert sorted(r["plan_job"]["case_id"] for r in runs) == sorted(wanted)
    different = {
        record["plan_job"]["case_id"]: unapplied_settings(
            record, wanted[record["plan_job"]["case_id"]], PER_CASE[planner][1]
        )
        for record in runs
        if record["saved_status"] == "completed"
    }
    return {case: keys for case, keys in different.items() if keys}


def test_saved_results_use_the_per_case_settings_of_their_planner():
    wanted = per_case_settings()
    assert sorted(wanted) == ["keda", "mpc", "planner", "reactive"]
    records = json.loads((ROOT / "inputs/results.json").read_text())["records"]
    for planner, cases in wanted.items():
        assert len(cases) == 60
        assert unapplied(records, cases, planner) == {}, planner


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
        unapplied(
            [pending, completed("second", {"cooldown": 60}), other], wanted, "planner"
        )
        == {}
    )
    assert unapplied(
        [pending, completed("second", {"cooldown": 90})], wanted, "planner"
    ) == {"second": {"cooldown": (60, 90)}}
    with pytest.raises(AssertionError):
        unapplied([pending], wanted, "planner")
