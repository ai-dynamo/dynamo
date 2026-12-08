# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Publish only current validated results; unfinished replacements have no scores."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import yaml
from build_leaderboards import (
    RED_POLICY,
    has_trace_inputs,
    is_red,
    latency_ratios,
    make_report,
    make_trace_view,
    validate_record,
    write_report,
)
from extract_engines import CONFIGS
from extract_timelines import import_timelines, save
from import_results import experiment_setup, portable, static_entry

ROOT = Path(__file__).parent


def lock_path(inputs):
    """The lock file of an inputs directory.

    It is in the system's temporary directory, so `inputs` holds nothing but
    inputs, and every spelling of the directory's path names the same file.
    """
    name = hashlib.sha256(str(Path(inputs).resolve()).encode()).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"planner-gym-publish-{name}.lock"


@contextmanager
def exclusive(inputs):
    """Let one publisher on this machine work on `inputs` at a time.

    A second publisher waits here and then merges into what the first one wrote.
    """
    descriptor = os.open(lock_path(inputs), os.O_RDONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def planner_settings(configs=CONFIGS):
    """Dynamo-planner's `planner_config` of each case, as the comparison policy names it."""
    policy = yaml.safe_load((configs / "comparison.yaml").read_text())
    name = policy.get("dynamo_planner_config")
    if name is None:
        return {}
    return json.loads((configs / name).read_text())["cases"]


def unapplied_settings(record, settings):
    """The per-case settings a Dynamo-planner run did not use: {key: (configured, recorded)}."""
    ran = record["report"]["results"][0]["runtime"].get("planner_config", {})
    return {
        key: (value, ran.get(key))
        for key, value in settings.items()
        if ran.get(key) != value
    }


def validate_static_export(value, case, resources):
    """Static shares the campaign ceiling but keeps its original resident fleet."""
    proof = value["budget_audit"]
    backend = value["config"]["backend"]
    runtime = value["report"]["results"][0]["runtime"]
    fixed = backend["autoscalers"][0]["config"]
    initial = {
        role: fixed["num_decode" if role == "aggregate" else "num_" + role]
        for role in resources["initial_workers"]
    }
    if (
        proof["gpu_budget"] != resources["gpu_budget"]
        or backend["gpu_budget"] != resources["gpu_budget"]
        or runtime["gpu_budget"] != resources["gpu_budget"]
        or proof["peak_allocated_gpus"] > case["simulated_gpus"]
        or proof["telemetry_samples"] <= 0
        or initial != resources["initial_workers"]
    ):
        raise ValueError("Static GPU audit failed: " + value["job_id"])


def write(path, value):
    save(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def refresh(inputs, exports, *, diagnostics=(), settings=None):
    """Merge exported results into `inputs`; return the report of the new snapshot.

    One publisher at a time merges into `inputs`, and a rejected export leaves
    the previous snapshot as it was. `settings` is Dynamo-planner's
    `planner_config` of each case and defaults to the one the comparison policy
    names. A Dynamo-planner export that did not run with it is rejected: the
    leaderboard ranks the per-case runs.
    """
    with exclusive(inputs):
        return staged_merge(inputs, exports, diagnostics, settings)


def staged_merge(inputs, exports, diagnostics=(), settings=None):
    """Merge in a copy of `inputs` and replace the live files only when it builds.

    Results, diagnoses and the trace view are validated in the copy. The caller
    holds `exclusive(inputs)`.
    """
    if settings is None:
        settings = planner_settings()
    with tempfile.TemporaryDirectory(
        prefix=".refresh-", dir=inputs.parent
    ) as temporary:
        stage = Path(temporary) / "inputs"
        shutil.copytree(inputs, stage)
        report = merge_exports(stage, exports, diagnostics, settings)
        for path in sorted(p for p in stage.iterdir() if p.is_file()):
            target = inputs / path.name
            if not target.exists() or path.read_bytes() != target.read_bytes():
                os.replace(path, target)
    return report


def merge_exports(inputs, exports, diagnostics, settings):
    """Write the exports into `inputs`; build its report, diagnoses and trace view."""
    jobs = {j["id"]: j for j in json.loads((inputs / "plan.json").read_text())["jobs"]}
    cases = {
        c["case_id"]: c
        for c in json.loads((inputs / "catalog.json").read_text())["cases"]
    }
    records = {
        r["job_id"]: r
        for r in json.loads((inputs / "results.json").read_text())["records"]
    }
    updates = {}
    static_path = inputs / "static-latency.json"
    static_evidence = json.loads(static_path.read_text())
    static_records = {r["result"]["case_id"]: r for r in static_evidence["records"]}
    static_updates = set()
    for directory in exports:
        for path in sorted(directory.rglob("*.json")):
            value = json.loads(path.read_text())
            if "job_id" not in value:
                continue
            job_id = value["job_id"]
            if value.get("plan_job", {}).get("planner") == "static":
                case_id = value["plan_job"]["case_id"]
                if (
                    case_id not in cases
                    or job_id != case_id + "-static"
                    or case_id in static_updates
                ):
                    raise ValueError("Unknown or duplicate Static export: " + job_id)
                validate_static_export(
                    value, cases[case_id], jobs[case_id + "-mpc"]["resources"]
                )
                static_records[case_id] = static_entry(
                    value, cases[case_id], value["config"]
                )
                static_updates.add(case_id)
                continue
            if job_id not in jobs or job_id in updates:
                raise ValueError("Unknown or duplicate exported job: " + job_id)
            job = jobs[job_id]
            if value.get("saved_status") == "summary":
                # The metrics of a run whose result file and telemetry were not
                # kept: there is no GPU audit and no configuration to check.
                row = validate_record(value, cases[job["case_id"]], job)
                if row["status"] != "completed":
                    raise ValueError(
                        f"Summary validation failed: {job_id}: {row['error']}"
                    )
                updates[job_id] = value
                continue
            budget = job["resources"]["gpu_budget"]
            proof = value["budget_audit"]
            if (
                proof["gpu_budget"] != budget
                or proof["peak_allocated_gpus"] > budget
                or proof["telemetry_samples"] <= 0
            ):
                raise ValueError("GPU audit failed: " + job_id)
            if value["config"]["backend"]["gpu_budget"] != budget:
                raise ValueError("Configured GPU budget mismatch: " + job_id)
            if (
                validate_record(value, cases[job["case_id"]], job)["status"]
                != "completed"
            ):
                raise ValueError("Result validation failed: " + job_id)
            if job["planner"] == "planner" and settings:
                if job["case_id"] not in settings:
                    raise ValueError("No per-case planner configuration: " + job_id)
                unapplied = unapplied_settings(value, settings[job["case_id"]])
                if unapplied:
                    raise ValueError(
                        f"{job_id} did not run with its per-case planner "
                        f"configuration: {sorted(unapplied)}"
                    )
            updates[job_id] = value
    setups = json.loads((inputs / "experiment-setup.json").read_text())["rows"]
    for key, record in updates.items():
        config = record.pop("config", None)
        if jobs[key]["planner"] == "knowline31b":
            record["source"] = "KnowLine"
            setups[jobs[key]["case_id"]] = experiment_setup(
                config, record["configuration"], jobs[key]["resources"]
            )
        records[key] = portable(record)
    for key, job in jobs.items():
        if key not in records:
            records[key] = {
                "job_id": key,
                "plan_job": job,
                "saved_status": "pending",
                "source": "Replay",
                "source_path": "",
                "source_sha256": None,
                "source_bytes": 0,
                "configuration": {"path": f"configs/{key}.yaml", "sha256": None},
            }
        row = validate_record(records[key], cases[job["case_id"]], job)
        if row["status"] not in {"completed", "pending"}:
            raise ValueError(key + ": " + str(row["validation_issues"]))
    for case, setup in setups.items():
        setup["source_config"] = records[case + "-knowline31b"]["configuration"]
    static_evidence["records"] = [static_records[key] for key in sorted(static_records)]
    write(static_path, static_evidence)
    write(
        inputs / "results.json", {"records": [records[key] for key in sorted(records)]}
    )
    write(inputs / "experiment-setup.json", {"rows": setups})
    report = make_report(inputs, include_diagnostics=False)
    refresh_diagnostics(inputs, report, diagnostics)
    report = make_report(inputs)
    current_trace_view(inputs, report)
    return report


def current_trace_view(inputs, report):
    """The trace view of `report`, or None without the inputs of the Traces tab.

    A replaced result no longer has a time series: its series is dropped first.
    """
    if not has_trace_inputs(inputs, report):
        return None
    if (inputs / "timelines.json").exists():
        import_timelines(None, inputs)
    return make_trace_view(inputs, report)


def reported(name, ratio):
    """A mean latency against its objective, or that the run did not report it."""
    if ratio is None:
        return f"{name} was not reported"
    return f"{name} was {ratio:.2f}× its SLO"


def counted(number, noun):
    """A count with its noun: '1 worker', '3 workers'."""
    return f"{number:,.0f} {noun}" + ("" if round(number) == 1 else "s")


def timeline_explanation(saved, case, setup):
    timeline = saved["timeline"]
    stats = timeline["stats"]
    peaks = {
        role: stats[f"queued_{role}_requests"]["max"] for role in ("prefill", "decode")
    }
    if case["topology"] == "agg":
        queue = f"The queue peaked at {counted(peaks['decode'], 'request')}."
    else:
        queue = f"Queues peaked at {peaks['prefill']:,.0f} prefill and {counted(peaks['decode'], 'decode request')}."
    fleet = timeline["fleet_residence"][0]
    share = fleet["seconds"] / case["duration_s"]
    allocation = (
        counted(fleet["decode"], "shared worker")
        if case["topology"] == "agg"
        else f"{fleet['prefill']} prefill and {counted(fleet['decode'], 'decode worker')}"
    )
    observation = f"{queue} The most frequent ready fleet was {allocation}, present for {share:.1%} of the arrival window; the ready fleet changed {counted(timeline['fleet_changes'], 'time')}."
    if setup["min_gpus"] == setup["gpu_budget"]:
        note = f"The minimum fleet uses all {setup['gpu_budget']} available GPUs. No larger fleet is feasible under this case's budget, so scaling cannot add capacity to relieve the observed queues."
    else:
        note = f"The case allows {setup['gpu_budget']} GPUs. These histories show the applied fleet and observed queues; they do not by themselves establish which alternative scaling decisions would improve SLOs."
    return observation, note


def refresh_diagnostics(inputs, report, directories=()):
    """Retain matching evidence; describe new SLO failures from measured summaries."""
    previous = (
        json.loads((inputs / "red-diagnoses.json").read_text())
        if (inputs / "red-diagnoses.json").exists()
        else {"rows": {}}
    )
    old_evidence = (
        json.loads((inputs / "diagnostic-evidence.json").read_text())["runs"]
        if (inputs / "diagnostic-evidence.json").exists()
        else {}
    )
    supplied = {}
    for directory in directories:
        for path in sorted(directory.rglob("*.json")):
            item = json.loads(path.read_text())
            key = item["job_id"]
            if key in supplied:
                raise ValueError("Duplicate timeline evidence: " + key)
            supplied[key] = item
    diagnoses, evidence = {}, {}
    for page in report["pages"].values():
        for case in page["cases"]:
            for planner in report["core"]:
                row = (
                    report["static_latency"]["rows"][case["case_id"]]
                    if planner == "static"
                    else case["rows"][planner]
                )
                if row["status"] != "completed":
                    continue
                metrics = row["metrics"]
                if not is_red(metrics, case):
                    continue
                key = case["case_id"] + "-" + planner
                if key in supplied:
                    saved = supplied[key]
                    if (
                        saved["source_sha256"] != row["source_sha256"]
                        or saved["trace_sha256"] != case["trace_sha256"]
                        or saved["sla"] != {k: case[k] for k in ("ttft_ms", "itl_ms")}
                        or saved["metrics"] != metrics
                        or not saved.get("timeline_available")
                        or saved["timeline"]["samples"] <= 0
                    ):
                        raise ValueError(
                            "Timeline does not match current result: " + key
                        )
                    observation, note = timeline_explanation(
                        saved, case, report["experiment_setup"]["rows"][case["case_id"]]
                    )
                    evidence[key] = saved
                    diagnoses[key] = {
                        "source_sha256": row["source_sha256"],
                        "trace_sha256": case["trace_sha256"],
                        "basis": "timeline",
                        "evidence_key": key,
                        "summary": f"{metrics['good_rate']:.1%} of requests met both objectives. {observation}",
                        "note": note,
                    }
                    continue
                if (
                    # A summary result has no fingerprint to recognize it by.
                    row["source_sha256"] is not None
                    and previous["rows"].get(key, {}).get("source_sha256")
                    == row["source_sha256"]
                    and key in old_evidence
                ):
                    diagnoses[key], evidence[key] = (
                        previous["rows"][key],
                        old_evidence[key],
                    )
                    continue
                ratios = latency_ratios(metrics, case)
                evidence[key] = {
                    "source_path": row["source_path"],
                    "source_sha256": row["source_sha256"],
                    "trace_sha256": case["trace_sha256"],
                    "timeline_available": False,
                    "duration_s": case["duration_s"],
                    "metrics": metrics,
                    "sla": {"ttft_ms": case["ttft_ms"], "itl_ms": case["itl_ms"]},
                }
                diagnoses[key] = {
                    "source_sha256": row["source_sha256"],
                    "trace_sha256": case["trace_sha256"],
                    "basis": "summary_inference",
                    "evidence_key": key,
                    "summary": f"{metrics['good_rate']:.1%} of requests met both objectives. {reported('Mean TTFT', ratios['mean_ttft_ms'])}; {reported('mean ITL', ratios['mean_itl_ms'])}.",
                    "note": "These measured summaries identify the SLO violation. They do not establish a queueing or scaling root cause without timeline analysis.",
                }
    write(inputs / "red-diagnoses.json", {"policy": RED_POLICY, "rows": diagnoses})
    write(inputs / "diagnostic-evidence.json", {"runs": evidence})


def publish(report, output, inputs=None):
    """Write the pages; Traces and Datasets need the arrival series in `inputs`.

    Returns the trace view the pages were written with.
    """
    trace_view = current_trace_view(inputs, report) if inputs is not None else None
    write_report(report, output, trace_view=trace_view)
    return trace_view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path, nargs="+")
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    parser.add_argument("--mirror", type=Path)
    parser.add_argument("--diagnostics", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    # The pages are written under the same lock, so they show what was merged.
    with exclusive(args.inputs):
        report = staged_merge(args.inputs, args.exports, args.diagnostics)
        publish(report, ROOT, args.inputs)
        if args.mirror:
            publish(report, args.mirror, args.inputs)
    print(json.dumps(report["evidence_counts"]))


if __name__ == "__main__":
    main()
