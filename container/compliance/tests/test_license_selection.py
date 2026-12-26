# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Preferred license choices must retain all elected branch obligations."""

import csv
import itertools
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from compliance import generate_go_deps, generate_rust_deps, process_results
from compliance.diff_osrb_csv import new_license_violations
from compliance.generators.common import Component, write_deps_csv, write_merged_csv
from compliance.osrb.package import write_manifest_csv
from compliance.policy.validate import (
    PREFERRED_LICENSES,
    choose_license,
    is_self_checkout,
    parse_spdx,
)

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


@pytest.mark.parametrize(
    ("expression", "expected", "allowed"),
    [
        ("MIT OR Apache-2.0", "Apache-2.0", True),
        ("MIT AND BSD-3-Clause", "MIT AND BSD-3-Clause", True),
        ("MIT AND MIT AND MIT", "MIT", True),
        ("MIT OR MIT", "MIT", True),
        ("(MIT OR Apache-2.0) AND BSD-3-Clause", "Apache-2.0 AND BSD-3-Clause", True),
        ("MIT AND (MPL-2.0 OR Apache-2.0)", "Apache-2.0 AND MIT", True),
        ("(Apache-2.0 AND GPL-3.0-only) OR MIT", "MIT", True),
        ("(Apache-2.0 AND BSD-3-Clause) OR MIT", "Apache-2.0 AND BSD-3-Clause", True),
        ("(MIT OR Apache-2.0) AND MPL-2.0", "Apache-2.0 AND MPL-2.0", False),
        ("LGPL-3.0-or-later OR MPL-2.0", "LGPL-3.0-or-later OR MPL-2.0", False),
        ("Apache-2.0 WITH LLVM-exception", "Apache-2.0 WITH LLVM-exception", False),
        ("Apache-2.0 WITH LLVM-exception OR MIT", "MIT", True),
        ("UNKNOWN", "UNKNOWN", False),
        ("sha256:abc123", "sha256:abc123", False),
        ("MIT AND", "MIT AND", False),
        ("", "UNKNOWN", False),
        (
            "(MIT AND BSD-3-Clause) WITH LLVM-exception",
            "(MIT AND BSD-3-Clause) WITH LLVM-exception",
            False,
        ),
    ],
)
def test_choose_preserves_obligations(expression, expected, allowed):
    assert choose_license(expression) == expected
    assert is_self_checkout(expression) is allowed


@pytest.mark.parametrize(
    "first,second", tuple(itertools.combinations(PREFERRED_LICENSES, 2))
)
def test_preference_order_is_independent_of_or_order(first, second):
    assert choose_license(f"{second} OR {first}") == first


def _evaluate(tree, accepted):
    kind = tree[0]
    if kind == "lic":
        return tree[1] in accepted
    if kind == "with":
        return f"{tree[1][1]} WITH {tree[2]}" in accepted
    if kind == "and":
        return _evaluate(tree[1], accepted) and _evaluate(tree[2], accepted)
    return _evaluate(tree[1], accepted) or _evaluate(tree[2], accepted)


@pytest.mark.parametrize(
    "expression",
    [
        "(MIT OR Apache-2.0) AND MPL-2.0",
        "(Apache-2.0 AND MPL-2.0) OR (MIT AND BSD-3-Clause)",
        "MIT AND (MPL-2.0 OR BSD-3-Clause)",
        "(MIT AND MIT) OR (MPL-2.0 AND Apache-2.0)",
    ],
)
def test_choice_entails_original_for_every_license_assignment(expression):
    original = parse_spdx(expression)
    selected = parse_spdx(choose_license(expression))
    names = ("Apache-2.0", "MIT", "BSD-3-Clause", "MPL-2.0")
    for assignment in itertools.product((False, True), repeat=len(names)):
        accepted = {name for name, enabled in zip(names, assignment) if enabled}
        assert not _evaluate(selected, accepted) or _evaluate(original, accepted)


def test_csv_writers_retain_declared_and_populate_chosen_license(tmp_path):
    component = Component("rust", "example", "1.0", "MIT OR Apache-2.0", None)
    for output in (
        write_deps_csv("rust", [component], tmp_path),
        write_merged_csv([component], {}, tmp_path / "merged.csv"),
    ):
        with output.open(newline="") as handle:
            row = next(csv.DictReader(handle))
        assert row["spdx"] == "MIT OR Apache-2.0"
        assert row["chosen_license"] == "Apache-2.0"


def _row(name, version, spdx):
    return {
        "ecosystem": "rust",
        "name": name,
        "version": version,
        "spdx": spdx,
        "source_url": "",
        "notes": "",
    }


def test_new_license_gate_is_independent_of_version_diff_shape():
    old = [_row("existing", "1", "MPL-2.0")]
    for current in (
        [_row("existing", "2", "MPL-2.0")],
        [_row("existing", "1", "MPL-2.0"), _row("existing", "2", "MPL-2.0")],
    ):
        assert new_license_violations(current, old) == []
    assert new_license_violations([_row("new", "1", "MPL-2.0")], old)
    assert new_license_violations([_row("existing", "2", "MIT AND MPL-2.0")], old)
    assert new_license_violations([_row("new", "1", "MPL-2.0 OR MIT")], old) == []
    assert new_license_violations([_row("new", "1", "MIT AND MPL-2.0")], old)
    stale = dict(_row("new", "1", "MPL-2.0"), chosen_license="MIT")
    assert new_license_violations([stale], old)


@pytest.mark.parametrize("module_mode", (False, True))
@pytest.mark.timeout(30)
def test_cli_fails_closed_without_baseline_but_still_writes_evidence(
    tmp_path, module_mode
):
    current = tmp_path / "current.csv"
    write_merged_csv(
        [Component("rust", "new", "1", "MIT AND MPL-2.0", None)], {}, current
    )
    output = tmp_path / "current.diff.csv"
    container = Path(__file__).resolve().parents[2]
    executable = (
        ["-m", "compliance.diff_osrb_csv"]
        if module_mode
        else [str(container / "compliance/diff_osrb_csv.py")]
    )
    env = dict(os.environ, PYTHONPATH=str(container))
    result = subprocess.run(
        [
            sys.executable,
            *executable,
            "--current",
            str(current),
            "--output",
            str(output),
            "--check-additions",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 1
    assert "new@1" in result.stderr
    assert "requires review" in result.stderr
    with output.open(newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["change"] == "baseline_unavailable"
    assert row["chosen_license"] == "UNKNOWN"


@pytest.mark.parametrize("action", ("compliance-extract", "build-deploy-component"))
@pytest.mark.timeout(30)
def test_action_gate_keeps_both_architecture_reports_on_failure(tmp_path, action):
    repo = Path(__file__).resolve().parents[3]
    action_path = repo / ".github/actions" / action / "action.yml"
    document = yaml.safe_load(action_path.read_text())
    step = next(
        step
        for step in document["runs"]["steps"]
        if step.get("name") == "Compute OSRB diff"
    )
    current_dir = tmp_path / "current"
    base_dir = tmp_path / "base"
    for arch, license_value in (("amd64", "MPL-2.0"), ("arm64", "MIT")):
        current = current_dir / f"linux_{arch}"
        baseline = base_dir / f"linux_{arch}"
        current.mkdir(parents=True)
        baseline.mkdir(parents=True)
        write_merged_csv(
            [Component("rust", "new", "1", license_value, None)],
            {},
            current / "osrb-example-current.csv",
        )
        write_merged_csv([], {}, baseline / "osrb-example-base.csv")
    script = (
        step["run"]
        .replace("/tmp/compliance-base", str(base_dir))
        .replace("/tmp/compliance", str(current_dir))
    )
    env = dict(
        os.environ,
        REPO="ai-dynamo/dynamo",
        BASE_SHA="base",
        BASE_LABEL="test baseline",
        BASE_RUN_ID="",
    )
    result = subprocess.run(
        ["bash", "-c", script],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    for arch in ("amd64", "arm64"):
        folder = current_dir / f"linux_{arch}"
        assert (folder / "osrb-example-current.diff.csv").is_file()
        assert (folder / "baseline/BASELINE.md").is_file()
        assert (folder / "baseline/osrb-example-base.csv").is_file()


@pytest.mark.parametrize("writer_name", ("rust", "go", "legacy"))
@pytest.mark.parametrize("to_file", (True, False))
def test_legacy_writers_include_fresh_choice(tmp_path, capsys, writer_name, to_file):
    row = {
        "package_name": "example",
        "version": "1",
        "spdx_license": "MIT OR Apache-2.0",
    }
    if writer_name == "legacy":
        row["type"] = "python"
        writer = process_results.write_csv
    else:
        row.update(dependency_type="direct", repo_url="")
        writer = (
            generate_rust_deps.write_csv
            if writer_name == "rust"
            else generate_go_deps.write_csv
        )
    output = tmp_path / "output.csv" if to_file else None
    writer([row], output)
    if output:
        with output.open(newline="") as handle:
            result = next(csv.DictReader(handle))
    else:
        result = next(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert result["spdx_license"] == "MIT OR Apache-2.0"
    assert result["chosen_license"] == "Apache-2.0"


def test_release_manifest_recomputes_choice_from_declared_terms(tmp_path):
    row = dict(_row("example", "1", "MIT OR Apache-2.0"), chosen_license="MIT")
    output = tmp_path / "manifest.csv"
    write_manifest_csv([row], set(), {}, output)
    with output.open(newline="") as handle:
        result = next(csv.DictReader(handle))
    assert result["spdx"] == "MIT OR Apache-2.0"
    assert result["chosen_license"] == "Apache-2.0"


def test_legacy_diff_keeps_license_only_changes_visible():
    previous = {
        "package_name": "existing",
        "type": "python",
        "version": "1",
        "spdx_license": "MIT",
    }
    current = dict(previous, spdx_license="MPL-2.0")
    assert process_results.compute_diff([current], [previous]) == [current]


@pytest.mark.timeout(30)
def test_legacy_action_checks_nonparent_additions_and_keeps_csvs(tmp_path):
    repo = Path(__file__).resolve().parents[3]
    document = yaml.safe_load(
        (repo / ".github/actions/compliance-scan/action.yml").read_text()
    )
    step = next(
        step
        for step in document["runs"]["steps"]
        if step.get("name") == "Generate attribution CSVs"
    )
    current, baseline = tmp_path / "current", tmp_path / "base"
    current.mkdir()
    baseline.mkdir()
    (current / "python.tsv").write_text(
        "existing\t1\tMPL-2.0\nnew\t1\tMIT AND MPL-2.0\n"
    )
    (baseline / "python.tsv").write_text("existing\t1\tMPL-2.0\n")
    output = tmp_path / "attribution"
    script = (
        step["run"]
        .replace("/tmp/compliance-target", str(current))
        .replace("/tmp/compliance-base", str(baseline))
        .replace("${{ inputs.artifact_name }}", str(output))
        .replace("${{ steps.resolve-base.outputs.base_image }}", "test-parent")
    )
    result = subprocess.run(
        ["bash", "-c", script], cwd=repo, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 1
    assert "new@1" in result.stderr
    for suffix in (".csv", "_diff.csv"):
        with Path(str(output) + suffix).open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert rows
        assert all(row["chosen_license"] for row in rows)
