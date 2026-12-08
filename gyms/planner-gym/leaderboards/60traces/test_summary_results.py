# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A result saved as its metrics only: what is checked, what it lacks, and
Dynamo-MPC's 60 per-trace runs, which are saved that way."""

import csv
import json
import math
import re
import shutil
import tempfile
from pathlib import Path

import pytest
from build_leaderboards import (
    SUMMARY_METRICS,
    make_report,
    make_trace_view,
    validate_record,
)
from extract_timelines import timeline_jobs
from publish_latest import refresh
from test_evidence import completed_record

ROOT = Path(__file__).parent
GYM = ROOT.parents[1]
pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]

SIMULATOR = "0.15.0.dev202611230000000114"
PLANNERS = (
    "Dynamo-planner",
    "Dynamo-MPC",
    "Dynamo-Agent",
    "Static",
    "KEDA",
    "Reactive",
)
TOPOLOGIES = {"aggregated": "Aggregated", "disaggregated": "Disaggregated"}
ROW = re.compile(
    r"^\| (\d) \| ([^|]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+)% \| ([\d,.]+) \|$",
    re.MULTILINE,
)


def summary_record(planner="mpc", case_id="A-HT-S01"):
    """A summary of a full-trace run: half the requests good, on the starting fleet."""
    _, case, job = completed_record(planner, case_id)
    hours = job["resources"]["baseline_gpus"] * case["test_duration_s"] / 3600
    goodput = 0.5 * case["scaled_test_requests"] / case["test_duration_s"]
    record = {
        "job_id": job["id"],
        "plan_job": {
            key: job[key] for key in ("id", "case_id", "planner", "trace_sha256")
        },
        "saved_status": "summary",
        "source": "Summary",
        "source_path": "",
        "source_sha256": None,
        "source_bytes": 0,
        "summary": {
            "metrics": {
                "goodput_per_gpu": goodput * case["test_duration_s"] / 3600 / hours,
                "goodput_rps": goodput,
                "good_rate": 0.5,
                "gpu_hours": hours,
                "mean_ttft_ms": 300.0,
                "p99_ttft_ms": 900.0,
                "mean_itl_ms": 20.0,
                "oscillation_count": 2,
                "scale_events": 7,
            },
            "settings": {"scale_down_penalty": 100},
            "simulator": SIMULATOR,
        },
    }
    return record, case, job


def test_a_summary_is_scored_and_marked():
    record, case, job = summary_record()
    row = validate_record(record, case, job)
    assert row["status"] == "completed" and row["summary_only"] is True
    assert row["metrics"] == record["summary"]["metrics"]
    assert set(row["metrics"]) == set(SUMMARY_METRICS)
    # No fingerprint is claimed; the simulator and the settings are kept.
    assert row["source_sha256"] is None and row["source_bytes"] == 0
    assert row["provenance"] == {"packages": {"aisim": SIMULATOR}}
    assert row["configuration"] == {"settings": {"scale_down_penalty": 100}}
    # The limits are the campaign's, as for a pending result.
    assert row["runtime"] == {
        "topology": case["topology"],
        "gpu_budget": job["resources"]["gpu_budget"],
        "worker_limits": job["resources"]["worker_limits"],
    }


def change(record, case, job, kind):
    summary, metrics = record["summary"], record["summary"]["metrics"]
    if kind == "another planner":
        record, case, job = summary_record("keda")
        return record, case, job, "not accepted for this planner"
    if kind == "fingerprint":
        record["source_sha256"] = "0" * 64
        return record, case, job, "no result file, fingerprint or GPU audit"
    if kind == "report":
        record["report"] = {"results": []}
        return record, case, job, "no result file, fingerprint or GPU audit"
    if kind == "audit":
        record["budget_audit"] = {"gpu_budget": 1}
        return record, case, job, "no result file, fingerprint or GPU audit"
    if kind == "trace":
        record["plan_job"]["trace_sha256"] = "0" * 64
        return record, case, job, "Plan trace hash mismatch"
    if kind == "no summary":
        del record["summary"]
        return record, case, job, "Summary missing"
    if kind == "missing metric":
        del metrics["p99_ttft_ms"]
        return record, case, job, "exactly the nine scorecard metrics"
    if kind == "extra metric":
        metrics["p95_ttft_ms"] = 1.0
        return record, case, job, "exactly the nine scorecard metrics"
    if kind == "part of the trace":
        # Goodput of fewer requests than the trace has.
        metrics["goodput_rps"] /= 2
        metrics["goodput_per_gpu"] /= 2
        return record, case, job, "Goodput disagrees with the SLO success fraction"
    if kind == "score":
        metrics["goodput_per_gpu"] *= 1.01
        return record, case, job, "Efficiency disagrees with GPU-hour normalization"
    if kind == "above the ceiling":
        factor = 2 * job["resources"]["gpu_budget"] / job["resources"]["baseline_gpus"]
        metrics["gpu_hours"] *= factor
        metrics["goodput_per_gpu"] /= factor
        return record, case, job, "Mean GPUs exceed the campaign GPU budget"
    if kind == "negative count":
        metrics["scale_events"] = -1
        return record, case, job, "Invalid metric: scale_events"
    if kind == "settings":
        summary["settings"] = None
        return record, case, job, "Summary settings must be a mapping"
    summary["simulator"] = ""
    return record, case, job, "Summary names no simulator version"


@pytest.mark.parametrize(
    "kind",
    [
        "another planner",
        "fingerprint",
        "report",
        "audit",
        "trace",
        "no summary",
        "missing metric",
        "extra metric",
        "part of the trace",
        "score",
        "above the ceiling",
        "negative count",
        "settings",
        "simulator",
    ],
)
def test_a_summary_that_does_not_hold_is_rejected(kind):
    record, case, job, reason = change(*summary_record(), kind)
    row = validate_record(record, case, job)
    assert row["status"] == "invalid" and not row["metrics"]
    assert reason in row["error"]


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    # Keep the publisher's lock file out of the machine's temporary directory.
    locks = tmp_path / "locks"
    locks.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(locks))
    directory = tmp_path / "inputs"
    shutil.copytree(ROOT / "inputs", directory)
    return directory


def saved_records(inputs=ROOT / "inputs"):
    return {
        record["job_id"]: record
        for record in json.loads((inputs / "results.json").read_text())["records"]
    }


def test_the_publisher_takes_a_summary_in_place_of_a_result(inputs, tmp_path):
    # KEDA's result of this trace has a result file and a time series.
    job_id = "A-HT-S01-keda"
    assert job_id in json.loads((inputs / "timelines.json").read_text())["runs"]
    record, _, _ = summary_record("keda")
    exports = tmp_path / "exports"
    exports.mkdir()
    (exports / f"{job_id}.json").write_text(json.dumps(record))
    before = (inputs / "results.json").read_bytes()
    with pytest.raises(ValueError, match="Summary validation failed: " + job_id):
        refresh(inputs, [exports])
    assert (inputs / "results.json").read_bytes() == before

    # Dynamo-MPC's result of this trace is replaced by another summary.
    job_id = "A-HT-S01-mpc"
    record, _, _ = summary_record()
    shutil.rmtree(exports)
    exports.mkdir()
    (exports / f"{job_id}.json").write_text(json.dumps(record))
    report = refresh(inputs, [exports])
    assert report["counts"] == {"completed": 360}
    assert saved_records(inputs)[job_id] == record
    assert report["summary_results"] == {"mpc": 60}
    assert make_report(inputs)["input_manifest"] == report["input_manifest"]


def test_dynamo_mpc_saved_results_are_the_summaries_of_its_per_trace_runs():
    source = GYM / "configs/60traces/dynamo-mpc-config.json"
    settings = json.loads(source.read_text())["cases"]
    records = {
        key: record
        for key, record in saved_records().items()
        if record["plan_job"]["planner"] == "mpc"
    }
    assert sorted(records) == sorted(case + "-mpc" for case in settings)
    for job_id, record in records.items():
        assert record["saved_status"] == "summary"
        summary = record["summary"]
        assert summary["settings"] == settings[record["plan_job"]["case_id"]]
        assert summary["simulator"] == SIMULATOR
        assert 0 < summary["metrics"]["good_rate"] <= 1
    # No other planner's result is a summary.
    assert all(
        record["saved_status"] == "completed"
        for key, record in saved_records().items()
        if key not in records
    )


def test_a_summary_has_its_table_row_and_no_time_series():
    report = make_report(ROOT / "inputs")
    view = make_trace_view(ROOT / "inputs", report)
    assert report["summary_results"] == {"mpc": 60}
    assert view["timeline_runs"]["mpc"] == 0
    assert not [job for job in timeline_jobs(report) if job["planner"] == "mpc"]
    for page in report["pages"].values():
        for case in page["cases"]:
            row = case["rows"]["mpc"]
            detail = view["details"][row["job_id"]]
            # What the nine metrics give, and nothing a result file would add.
            assert set(detail) == {"average_gpus", "oscillation_count", "scale_events"}
            assert math.isclose(
                detail["average_gpus"] * case["duration_s"] / 3600,
                row["metrics"]["gpu_hours"],
            )
            assert detail["average_gpus"] <= row["runtime"]["gpu_budget"]
            assert row["job_id"] not in view["timelines"]


def table(name):
    with open(ROOT / name, newline="") as file:
        return list(csv.DictReader(file))


def standings(topology):
    """Rank as the report does: ties share the average rank and the win."""
    cases = {}
    for run in table(f"{topology}-runs.csv"):
        assert run["status"] == "completed"
        cases.setdefault(run["case_id"], {})[run["planner"]] = run
    assert len(cases) == 30 and all(set(row) == set(PLANNERS) for row in cases.values())
    ranks = {planner: [] for planner in PLANNERS}
    wins = dict.fromkeys(PLANNERS, 0.0)
    for row in cases.values():
        scores = {p: float(run["goodput_per_gpu"]) for p, run in row.items()}
        for planner, score in scores.items():
            better = sum(other > score for other in scores.values())
            same = sum(other == score for other in scores.values())
            ranks[planner].append(better + (same + 1) / 2)
            if not better:
                wins[planner] += 1 / same
    rows = []
    for planner in PLANNERS:
        good = [float(row[planner]["good_rate"]) for row in cases.values()]
        hours = [float(row[planner]["gpu_hours"]) for row in cases.values()]
        rows.append(
            (
                math.fsum(ranks[planner]) / 30,
                planner,
                wins[planner],
                math.fsum(good) / 30,
                math.fsum(hours),
            )
        )
    return [
        (
            str(position),
            planner,
            f"{rank:.3f}",
            f"{won:.2f}",
            f"{100 * good:.2f}",
            f"{hours:,.1f}",
        )
        for position, (rank, planner, won, good, hours) in enumerate(sorted(rows), 1)
    ]


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_readme_standings_are_those_of_the_saved_runs(topology):
    readme = (GYM / "README.md").read_text()
    heading = f"#### {TOPOLOGIES[topology]} serving, 30 traces\n"
    section = readme.split(heading, 1)[1].lstrip("\n").split("\n\n", 1)[0]
    assert ROW.findall(section) == standings(topology)
    # The run tables carry Dynamo-MPC's summaries, named as such.
    sources = {
        run["source"]
        for run in table(f"{topology}-runs.csv")
        if run["planner"] == "Dynamo-MPC"
    }
    assert sources == {"Summary"}
