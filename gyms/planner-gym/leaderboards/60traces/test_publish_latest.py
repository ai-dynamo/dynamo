# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A publication replaces results only as a whole, validated snapshot, one publisher at a time."""

import copy
import fcntl
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import publish_latest
import pytest
from build_leaderboards import make_report
from extract_timelines import exclusive, lock_path
from publish_latest import PER_CASE, per_case_settings, refresh, write
from test_evidence import completed_record

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]

ROOT = Path(__file__).parent
JOB = "A-HT-S01-mpc"
TUNED = "A-HT-L04-planner"


@pytest.fixture(autouse=True)
def lock_directory(tmp_path, monkeypatch):
    """Keep the lock files of these tests out of the machine's temporary directory."""
    directory = tmp_path / "locks"
    directory.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(directory))


@pytest.fixture
def inputs(tmp_path):
    directory = tmp_path / "inputs"
    shutil.copytree(ROOT / "inputs", directory)
    return directory


def snapshot(directory):
    return {path.name: path.read_bytes() for path in directory.iterdir()}


def saved_record(inputs, job_id):
    return next(
        r
        for r in json.loads((inputs / "results.json").read_text())["records"]
        if r["job_id"] == job_id
    )


def exported(directory, record):
    """Write `record` as the export of its job, with the configuration it ran on."""
    budget = record["report"]["results"][0]["runtime"]["gpu_budget"]
    record.setdefault(
        "budget_audit",
        {"gpu_budget": budget, "peak_allocated_gpus": budget, "telemetry_samples": 1},
    )
    record["config"] = {"backend": {"gpu_budget": budget}}
    directory.mkdir(exist_ok=True)
    (directory / (record["job_id"] + ".json")).write_text(json.dumps(record))
    return directory


@pytest.fixture
def replacement(tmp_path):
    """A valid new result of one job, with the measurements the Traces tab reads."""
    record, case, _ = completed_record("mpc", "A-HT-S01")
    saved = record["report"]["results"][0]
    saved["raw_metrics"].update(
        average_gpus=saved["metrics"]["gpu_hours"] * 3600 / case["test_duration_s"],
        p95_e2e_latency_ms=1.0,
    )
    saved["runtime"].setdefault("autoscaler_config", {}).update(
        per_case_settings()["mpc"]["A-HT-S01"]
    )
    return exported(tmp_path / "exports", record), record


def test_a_valid_replacement_is_published(inputs, replacement):
    exports, record = replacement
    earlier = saved_record(inputs, JOB)["source_sha256"]
    report = refresh(inputs, [exports])
    assert report["counts"] == {"completed": 360}
    assert saved_record(inputs, JOB)["source_sha256"] == record["source_sha256"]
    assert record["source_sha256"] != earlier
    # The snapshot rebuilds on its own, and its series are those of its results.
    assert make_report(inputs)["input_manifest"] == report["input_manifest"]
    assert JOB not in json.loads((inputs / "timelines.json").read_text())["runs"]
    assert not list(inputs.parent.glob(".refresh-*"))


@pytest.mark.parametrize("rejected", ["diagnosis", "trace view"])
def test_a_rejected_replacement_leaves_the_snapshot_as_it_was(
    inputs, replacement, tmp_path, rejected
):
    exports, record = replacement
    before = snapshot(inputs)
    diagnostics = []
    if rejected == "diagnosis":
        # Evidence of another result for a run that stays red.
        evidence = json.loads((inputs / "diagnostic-evidence.json").read_text())["runs"]
        key = next(key for key in evidence if key != JOB)
        diagnostics = [tmp_path / "diagnostics"]
        diagnostics[0].mkdir()
        (diagnostics[0] / "timeline.json").write_text(
            json.dumps({**evidence[key], "job_id": key, "source_sha256": "another"})
        )
        error = "Timeline does not match current result"
    else:
        record["report"]["results"][0]["raw_metrics"]["average_gpus"] *= 2
        exported(exports, record)
        error = "Saved measurements disagree with the score"
    with pytest.raises(ValueError, match=error):
        refresh(inputs, [exports], diagnostics=diagnostics)
    assert snapshot(inputs) == before
    assert make_report(inputs)["counts"] == {"completed": 360}


@pytest.mark.parametrize(
    "tuned_job, key",
    [
        (TUNED, "load_scale_cooldown_seconds"),
        ("A-HT-L01-keda", "queue_threshold"),
        ("A-HT-L01-reactive", "agg_queue_up"),
        ("A-HT-S02-mpc", "rho_scale"),
    ],
)
def test_a_planner_is_replaced_only_by_a_run_with_its_per_case_configuration(
    inputs, tmp_path, tuned_job, key
):
    tuned = saved_record(inputs, tuned_job)
    planner, case = tuned["plan_job"]["planner"], tuned["plan_job"]["case_id"]
    field = PER_CASE[planner][1]
    before = snapshot(inputs)
    untuned = copy.deepcopy(tuned)
    ran = untuned["report"]["results"][0]["runtime"][field]
    assert ran.pop(key) == per_case_settings()[planner][case][key]
    with pytest.raises(ValueError, match=f"{tuned_job}.*per-case {planner}.*{key}"):
        refresh(inputs, [exported(tmp_path / "untuned", untuned)])
    with pytest.raises(ValueError, match=f"No per-case {planner} configuration"):
        refresh(
            inputs,
            [exported(tmp_path / "untuned", untuned)],
            settings={planner: {"A-HT-S01": {}}},
        )
    assert snapshot(inputs) == before
    report = refresh(inputs, [exported(tmp_path / "tuned", tuned)])
    assert report["counts"] == {"completed": 360}
    # Without per-case settings in the policy, every run of the planner qualifies.
    refresh(inputs, [exported(tmp_path / "untuned", untuned)], settings={})
    assert (
        key
        not in saved_record(inputs, tuned_job)["report"]["results"][0]["runtime"][field]
    )


def held(directory):
    """Whether another publisher holds the lock of `directory`."""
    descriptor = os.open(lock_path(directory), os.O_RDONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(descriptor)
    return False


def test_one_publisher_holds_an_inputs_directory_at_a_time(tmp_path):
    directory = tmp_path / "inputs"
    directory.mkdir()
    assert not held(directory)
    with exclusive(directory):
        assert held(directory)
        # One directory has one lock, however its path is spelled.
        assert held(tmp_path / "other" / ".." / "inputs")
        assert not held(tmp_path)
    assert not held(directory)
    with pytest.raises(RuntimeError):
        with exclusive(directory):
            raise RuntimeError("publisher failed")
    assert not held(directory)


def test_merge_and_pages_are_written_under_the_lock(inputs, tmp_path, monkeypatch):
    seen = []
    merge = publish_latest.merge_exports

    def merge_exports(stage, *arguments):
        seen.append(("merge", held(inputs)))
        return merge(stage, *arguments)

    def publish(report, output, directory):
        seen.append(("publish", held(directory)))

    monkeypatch.setattr(publish_latest, "merge_exports", merge_exports)
    monkeypatch.setattr(publish_latest, "publish", publish)
    exports = tmp_path / "exports"
    exports.mkdir()
    refresh(inputs, [exports])
    assert seen == [("merge", True)]
    monkeypatch.setattr(
        sys, "argv", ["publish_latest.py", str(exports), "--inputs", str(inputs)]
    )
    publish_latest.main()
    assert seen[1:] == [("merge", True), ("publish", True)]
    assert not held(inputs)


def test_every_write_has_a_temporary_file_of_its_own(tmp_path):
    directory = tmp_path / "written"
    directory.mkdir()
    path = directory / "results.json"
    path.write_text("previous")
    others = [directory / "results.tmp", directory / "results.json.tmp"]
    for other in others:
        other.write_text("another writer's bytes")
    write(path, {"records": []})
    assert json.loads(path.read_text()) == {"records": []}
    assert [other.read_text() for other in others] == ["another writer's bytes"] * 2
    with pytest.raises(ValueError):
        write(path, {"records": float("nan")})
    assert json.loads(path.read_text()) == {"records": []}
    assert sorted(p.name for p in directory.iterdir()) == sorted(
        ["results.json", "results.tmp", "results.json.tmp"]
    )
