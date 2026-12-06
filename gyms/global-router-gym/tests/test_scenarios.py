# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate all bundled starter scenarios and example targets."""

from __future__ import annotations

from pathlib import Path

import pytest

from global_router_gym.cli import main as cli_main
from global_router_gym.loaders import load_execution_target, load_scenario
from global_router_gym.validation import validate_scenario, validate_scenario_for_target

GYM_ROOT = Path(__file__).resolve().parents[1]
SCENARIO_FILES = sorted((GYM_ROOT / "scenarios").glob("*.yaml"))
TARGET_FILES = sorted((GYM_ROOT / "targets").glob("*.yaml"))


@pytest.mark.unit
@pytest.mark.pre_merge
@pytest.mark.parametrize("path", SCENARIO_FILES, ids=lambda p: p.name)
def test_bundled_scenario_validates_against_virtual_replay(path: Path):
    spec = load_scenario(path)
    res = validate_scenario(spec)
    assert res.ok, f"{path.name} failed semantic validation: {res.errors}"

    target = load_execution_target(GYM_ROOT / "targets" / "virtual_replay.example.yaml")
    cap_res = validate_scenario_for_target(spec, target)
    assert cap_res.ok
    assert cap_res.skipped_events == []


@pytest.mark.unit
@pytest.mark.pre_merge
@pytest.mark.parametrize("path", TARGET_FILES, ids=lambda p: p.name)
def test_example_targets_parse(path: Path):
    target = load_execution_target(path)
    assert target.schema_version == "0.1"


@pytest.mark.unit
@pytest.mark.pre_merge
def test_cli_list_and_validate():
    assert cli_main(["list-scenarios", "--dir", str(GYM_ROOT / "scenarios")]) == 0
    assert (
        cli_main(
            [
                "validate",
                str(GYM_ROOT / "scenarios" / "07_isp_multi_tenant_multi_region.yaml"),
                "--target",
                str(GYM_ROOT / "targets" / "virtual_replay.example.yaml"),
            ]
        )
        == 0
    )
