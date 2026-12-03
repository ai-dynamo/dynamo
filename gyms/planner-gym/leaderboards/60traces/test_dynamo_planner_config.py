# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The saved Dynamo results ran with the planner configuration the policy names."""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).parent
CONFIGS = ROOT.parents[1] / "configs/60traces"


def test_saved_dynamo_results_use_the_per_case_planner_config():
    policy = yaml.safe_load((CONFIGS / "comparison.yaml").read_text())
    wanted = json.loads((CONFIGS / policy["dynamo_planner_config"]).read_text())
    records = json.loads((ROOT / "inputs/results.json").read_text())["records"]
    ran = {
        record["plan_job"]["case_id"]: record["report"]["results"][0]["runtime"][
            "planner_config"
        ]
        for record in records
        if record["plan_job"]["planner"] == "planner"
    }
    assert sorted(ran) == sorted(wanted["cases"])
    # (configured, recorded) of every key a saved run did not use as configured.
    different = {
        case: {
            key: (value, ran[case].get(key))
            for key, value in config.items()
            if ran[case].get(key) != value
        }
        for case, config in wanted["cases"].items()
    }
    assert {case: keys for case, keys in different.items() if keys} == {}
