# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the complete 60-trace HTML, CSV and analysis tables from final results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from autoscaling_arena.resource_policy import (
    case_resources,
    resource_policy_description,
)
from extract_engines import CONFIGS as ENGINE_CONFIGS
from extract_engines import SCHEMA_VERSION as ENGINES_SCHEMA_VERSION
from extract_engines import engine_facts
from extract_timelines import bucket_grid, timeline_jobs, validate_timeline

# Leaderboard names. Saved runs keep the labels they were recorded with
# (cloudAI-MPC, Dynamo, KnowLine-31B); the pages show these instead.
PLANNERS = {
    "mpc": "Dynamo-MPC",
    "planner": "Dynamo-planner",
    "keda": "KEDA",
    "reactive": "Reactive",
    "static": "Static",
    "knowline31b": "Dynamo-Agent",
}
CORE = ("mpc", "planner", "keda", "reactive", "static", "knowline31b")
# A footnote per planner: what it is, and what a reader must know about its
# results. Every page shows the text, and a mark next to the planner's name
# points to it. The marks follow this order: †, ‡, §.
# How Dynamo-planner's footnote ends: which of the other planners run one configuration.
ONE_CONFIGURATION = " Every other planner runs one configuration for all traces."
PER_TRACE_MPC = " Dynamo-MPC's settings were selected the same way. The other planners run one configuration for all traces."
PLANNER_NOTES = {
    "planner": "Dynamo-planner is the Planner built into Dynamo, with its load-based and throughput-based scaling policies. It runs a planner configuration selected per trace by its goodput per GPU on that same trace (in-sample)."
    + ONE_CONFIGURATION,
    "mpc": "Dynamo-MPC is a model predictive controller. At every step it forecasts the arrival rate, predicts TTFT and ITL of the candidate fleets with a performance model of the engines over a horizon that covers the cold-start delay, and takes the fleet with the most requests within the latency objectives per GPU-second.",
    "knowline31b": "Dynamo-Agent uses the open decision model KnowLine-31B (PelaAI/KnowLine-31B-Gen1) to make every scaling decision directly: from the measured serving outcomes, the model chooses the next fleet among the feasible options.",
}
# The label recorded in saved runs. The leaderboard shows PLANNERS instead.
KNOWLINE_RUN_LABEL = "KnowLine-31B"
KNOWLINE_MODEL = "PelaAI/KnowLine-31B-Gen1"
KNOWLINE_REVISION = "8f052a8130e599b53e5324c34f0f5ff90696e1c6"
PAGES = [
    ("index.html", None),
    ("aggregated.html", "agg"),
    ("disaggregated.html", "disagg"),
    ("latency.html", "latency"),
]
TRACE_PAGE = ("traces.html", "trace")
DATASET_PAGE = ("datasets.html", "datasets")
# A result is red when its good rate is below `good_rate_severe_below` or a
# mean latency is at least `mean_severe_ratio` times its objective.
RED_POLICY = {"mean_severe_ratio": 5, "good_rate_severe_below": 0.2}
MEAN_LATENCIES = {"mean_ttft_ms": "ttft_ms", "mean_itl_ms": "itl_ms"}
# The simulator's distribution: `aisim` from 0.14.0 on, `aisimulate` before.
SIMULATOR_PACKAGES = ("aisim", "aisimulate")
# The simulator build of the results saved before this benchmark followed the
# release that Dynamo pins. Later releases score the same replays differently
# (docs/reproducibility.md).
SUPERSEDED_SIMULATOR = "0.13.0.dev202610240000000082"
# Planners whose results may be saved as a summary: the metrics of a run whose
# result file and telemetry were not kept. A summary has no fingerprint, no
# audit of the GPUs in use and no time series (README.md, "Summary results").
SUMMARY_PLANNERS = ("mpc",)
# Added to a planner's footnote while its results are summaries.
SUMMARY_NOTES = {
    "mpc": " It runs settings selected per trace by its goodput per GPU on that same trace (in-sample), recorded in configs/60traces/dynamo-mpc-config.json. Its results are saved as summary metrics only: the result files and the telemetry of these runs were not kept, so they have no time series, no P95 values and no audit of the GPUs in use.",
}
SUMMARY_METRICS = (
    "goodput_per_gpu",
    "goodput_rps",
    "good_rate",
    "gpu_hours",
    "mean_ttft_ms",
    "p99_ttft_ms",
    "mean_itl_ms",
    "oscillation_count",
    "scale_events",
)


def planner_notes(summaries):
    """The footnotes of the pages; `summaries` counts the summary results per planner.

    Dynamo-MPC's summary results are its runs with settings selected per trace,
    which Dynamo-planner's footnote must not count among the single
    configurations.
    """
    notes = {p: PLANNER_NOTES[p] for p in PLANNER_NOTES if p in CORE}
    if summaries.get("mpc"):
        notes["planner"] = (
            notes["planner"].removesuffix(ONE_CONFIGURATION) + PER_TRACE_MPC
        )
        notes["mpc"] += SUMMARY_NOTES["mpc"]
    return notes


def finite(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def close(a, b):
    return finite(a) and finite(b) and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-6)


def latency_ratios(metrics, case):
    """Each reported mean latency over its objective; an unreported mean is None."""
    return {
        metric: metrics[metric] / case[objective]
        if finite(metrics.get(metric))
        else None
        for metric, objective in MEAN_LATENCIES.items()
    }


def is_red(metrics, case):
    """Whether a completed result is red under RED_POLICY.

    A mean the run did not report gives no signal: it is not read as zero, and
    the good rate and the other mean still decide.
    """
    return metrics["good_rate"] < RED_POLICY["good_rate_severe_below"] or any(
        ratio is not None and ratio >= RED_POLICY["mean_severe_ratio"]
        for ratio in latency_ratios(metrics, case).values()
    )


def simulator_version(packages):
    """The simulator version among a run's recorded package versions, or None."""
    for name in SIMULATOR_PACKAGES:
        if packages.get(name):
            return packages[name]
    return None


def simulator_note(rows):
    """The methodology sentence on the simulator the completed results ran on."""
    versions = Counter(
        simulator_version(row["provenance"].get("packages", {}))
        for row in rows
        if row["status"] == "completed"
    )
    if not versions:
        return "No result is completed, so no simulator version is recorded."
    named = {
        version: f"AISimulate {version}" if version else "an unrecorded simulator"
        for version in versions
    }
    one = len(versions) == 1
    if one:
        (version,) = versions
        note = f"The saved results were run on {named[version]}."
    else:
        runs = ", ".join(
            f"{versions[version]} on {named[version]}"
            for version in sorted(versions, key=str)
        )
        note = (
            f"The saved results were run on more than one simulator version ({runs}); "
            "results of different versions are not directly comparable."
        )
    if SUPERSEDED_SIMULATOR in versions:
        replays = (
            "the same replays" if one else f"the replays of {SUPERSEDED_SIMULATOR}"
        )
        score = "a saved score" if one else "a score saved on that version"
        note += (
            f" The simulator release that Dynamo pins now scores {replays} "
            f"differently, so a new replay does not repeat {score}; "
            "docs/reproducibility.md has the details."
        )
    return note


def metric_issues(metrics, case):
    """Why the metrics of a full-trace run cannot be scored; empty when they can."""
    issues = []

    def require(condition, message):
        if not condition:
            issues.append(message)

    for field in ["goodput_per_gpu", "goodput_rps", "good_rate", "gpu_hours"]:
        require(
            finite(metrics.get(field)) and metrics[field] >= 0,
            "Invalid metric: " + field,
        )
    if finite(metrics.get("good_rate")):
        require(metrics["good_rate"] <= 1, "SLO success fraction exceeds one")
        require(
            close(
                metrics.get("goodput_rps"),
                metrics["good_rate"]
                * case["scaled_test_requests"]
                / case["test_duration_s"],
            ),
            "Goodput disagrees with the SLO success fraction",
        )
    for field in MEAN_LATENCIES:
        # A mean the run did not report stays unavailable.
        if metrics.get(field) is not None:
            require(
                finite(metrics[field]) and metrics[field] >= 0,
                "Invalid metric: " + field,
            )
    require(
        finite(metrics.get("gpu_hours")) and metrics["gpu_hours"] > 0,
        "GPU-hour denominator must be positive",
    )
    if (
        all(
            finite(metrics.get(k))
            for k in ["goodput_per_gpu", "goodput_rps", "gpu_hours"]
        )
        and metrics["gpu_hours"] > 0
    ):
        expected = (
            metrics["goodput_rps"]
            * case["test_duration_s"]
            / 3600
            / metrics["gpu_hours"]
        )
        require(
            close(metrics["goodput_per_gpu"], expected),
            "Efficiency disagrees with GPU-hour normalization",
        )
    return issues


def validate_summary(record, case, expected_job, row):
    """A result saved as its metrics only, checked as far as metrics go.

    The goodput must be that of the trace's full request count and window, and
    the mean fleet must fit the GPU ceiling. What a result file and telemetry
    would prove (the trace fingerprint, the GPUs in use at every moment) is not
    claimed: the row carries no fingerprint and is marked `summary_only`.
    """
    resources = expected_job["resources"]
    summary = record.get("summary")
    issues = []

    def require(condition, message):
        if not condition:
            issues.append(message)

    require(
        expected_job["planner"] in SUMMARY_PLANNERS,
        "Summary results are not accepted for this planner",
    )
    require(
        all(record.get(key) is None for key in ("report", "budget_audit"))
        and record.get("source_sha256") is None
        and not record.get("source_bytes")
        and not record.get("source_path"),
        "A summary result has no result file, fingerprint or GPU audit",
    )
    require(
        record.get("plan_job", {}).get("trace_sha256") == case["trace_sha256"],
        "Plan trace hash mismatch",
    )
    if not isinstance(summary, dict):
        summary = {}
        issues.append("Summary missing")
    metrics = summary.get("metrics")
    if not isinstance(metrics, dict) or set(metrics) != set(SUMMARY_METRICS):
        metrics = {}
        issues.append("A summary holds exactly the nine scorecard metrics")
    else:
        issues.extend(metric_issues(metrics, case))
        for field in ("p99_ttft_ms", "oscillation_count", "scale_events"):
            require(
                finite(metrics[field]) and metrics[field] >= 0,
                "Invalid metric: " + field,
            )
        if finite(metrics["gpu_hours"]):
            # The mean fleet; the peak was not recorded.
            mean_gpus = metrics["gpu_hours"] * 3600 / case["test_duration_s"]
            require(
                mean_gpus <= resources["gpu_budget"] * (1 + 1e-9),
                "Mean GPUs exceed the campaign GPU budget",
            )
    require(
        isinstance(summary.get("settings"), dict),
        "Summary settings must be a mapping",
    )
    require(
        isinstance(summary.get("simulator"), str) and bool(summary.get("simulator")),
        "Summary names no simulator version",
    )
    if issues:
        row.update(error="; ".join(issues), validation_issues=issues)
        return row
    row.update(
        status="completed",
        summary_only=True,
        metrics=metrics,
        error=None,
        provenance={"packages": {"aisim": summary["simulator"]}},
        configuration={"settings": summary["settings"]},
        # The campaign's limits for this job, as for a pending result: a
        # summary did not record what the run was held to.
        runtime={
            "topology": case["topology"],
            "gpu_budget": resources["gpu_budget"],
            "worker_limits": resources["worker_limits"],
        },
    )
    return row


def validate_record(record, case, expected_job):
    """Reject partial, mismatched or incompatible reports before ranking."""
    job_id = expected_job["id"]
    resources = expected_job["resources"]
    report = record.get("report", {})
    records = report.get("results", [])
    row = {
        "job_id": job_id,
        "case_id": case["case_id"],
        "planner": expected_job["planner"],
        "name": PLANNERS[expected_job["planner"]],
        "status": "invalid",
        "metrics": {},
        "source": record["source"],
        "source_path": record["source_path"],
        "source_bytes": record["source_bytes"],
        "source_sha256": record["source_sha256"],
        "provenance": report.get("provenance", {}),
        "execution": {},
        "error": None,
        "validation_issues": [],
        "trace_sha256": case["trace_sha256"],
    }
    if record.get("saved_status") == "pending":
        if records or record.get("source_sha256") is not None:
            raise ValueError(
                "A pending result must not retain previous scores or fingerprints"
            )
        row.update(
            status="pending",
            configuration=record["configuration"],
            runtime={
                "topology": case["topology"],
                "gpu_budget": resources["gpu_budget"],
                "worker_limits": resources["worker_limits"],
            },
        )
        return row
    if record.get("saved_status") == "summary":
        return validate_summary(record, case, expected_job, row)
    if len(records) != 1:
        row.update(
            error="Expected exactly one full-case result",
            validation_issues=["result_count"],
        )
        return row
    saved = records[0]
    row.update(execution=saved.get("execution", {}), error=saved.get("error"))
    if saved.get("status") != "ok" or record.get("saved_status") != "completed":
        row["status"] = (
            "failed"
            if saved.get("status") == "failed" or record.get("saved_status") == "failed"
            else "incomplete"
        )
        if not row["error"]:
            row["error"] = "Saved run is not a completed, successful result"
        return row
    issues = []

    def require(condition, message):
        if not condition:
            issues.append(message)

    summary = report.get("summary", {})
    require(
        summary.get("status") == "ok"
        and summary.get("succeeded_runs") == 1
        and summary.get("failed_runs") == 0,
        "Result summary is not one successful run",
    )
    expected_type = (
        "jev" if expected_job["planner"] == "knowline31b" else expected_job["planner"]
    )
    require(
        saved.get("autoscaler_type") == expected_type, "Controller identity mismatch"
    )
    require(report.get("match", {}).get("name") == job_id, "Case identity mismatch")
    require(
        record.get("plan_job", {}).get("trace_sha256") == case["trace_sha256"],
        "Plan trace hash mismatch",
    )
    evaluation = saved.get("evaluation", {})
    trace = evaluation.get("trace", {})
    hashes = (
        [p.get("sha256") for p in trace["shards"]]
        if "shards" in trace
        else [trace.get("sha256")]
    )
    require(hashes == [case["trace_sha256"]], "Executed trace hash mismatch")
    require(
        evaluation.get("max_requests") is None
        and evaluation.get("arrival_speedup") == 1,
        "Truncated or accelerated trace",
    )
    slo = evaluation.get("sla", {})
    require(
        close(slo.get("ttft_ms"), case["ttft_ms"])
        and close(slo.get("itl_ms"), case["itl_ms"]),
        "Latency objectives mismatch",
    )
    raw = saved.get("raw_metrics", {})
    require(
        raw.get("scorecard_schema_version") == 3
        and raw.get("short_output_itl") == "skip",
        "Scoring contract mismatch",
    )
    require(
        raw.get("attempted_requests") == case["scaled_test_requests"],
        "Full request count mismatch",
    )
    measurement = raw.get("measurement", {})
    require(
        measurement.get("basis") == "arrival_window"
        and measurement.get("completion_policy") == "include_drain"
        and measurement.get("gpu_hours_basis") == "lifecycle_window",
        "Measurement basis mismatch",
    )
    require(
        close(measurement.get("start_s"), 0)
        and close(measurement.get("end_s"), case["test_duration_s"]),
        "Full measurement window mismatch",
    )
    runtime = saved.get("runtime", {})
    require(
        runtime.get("gpu_budget") == resources["gpu_budget"],
        "Campaign GPU budget mismatch",
    )
    require(runtime.get("topology") == case["topology"], "Serving topology mismatch")
    require(
        runtime.get("worker_limits") == resources["worker_limits"],
        "Worker limits mismatch",
    )
    if expected_job["planner"] == "knowline31b":
        adapter = runtime.get("autoscaler_config", {})
        model = record.get("decision_model", {})
        decisions = record.get("decision_summary", {})
        last_attempt = runtime.get("jev", {})
        require(
            saved.get("autoscaler") == KNOWLINE_RUN_LABEL,
            "KnowLine controller label mismatch",
        )
        require(
            adapter.get("model") == KNOWLINE_MODEL
            and adapter.get("provider") == "self_hosted"
            and model.get("model") == KNOWLINE_MODEL
            and model.get("provider") == "self_hosted",
            "KnowLine decision model/provider mismatch",
        )
        require(
            model.get("revision") == KNOWLINE_REVISION
            and report.get("match", {}).get("labels", {}).get("model_revision")
            == KNOWLINE_REVISION,
            "KnowLine model revision mismatch",
        )
        require(
            decisions.get("errors") == 0
            and decisions.get("models") == [KNOWLINE_MODEL]
            and (
                decisions.get("calls", 0) > 0
                or (
                    resources["feasible_fleet_count"] == 1
                    and decisions.get("forced_decisions", 0) > 0
                )
            )
            and last_attempt.get("errors") == 0,
            "KnowLine decision evidence missing or contains errors",
        )
        require(
            sum(
                last_attempt.get(key, 0)
                for key in ("calls", "replayed_decisions", "forced_decisions")
            )
            == sum(
                decisions.get(key, 0)
                for key in ("calls", "replayed_decisions", "forced_decisions")
            ),
            "KnowLine cumulative decision count mismatch",
        )
    metrics = saved.get("metrics", {})
    issues.extend(metric_issues(metrics, case))
    if issues:
        row.update(error="; ".join(issues), validation_issues=issues)
        return row
    row.update(
        status="completed",
        metrics=metrics,
        error=None,
        measurement=measurement,
        attempted_requests=raw["attempted_requests"],
        completed_requests=raw.get("completed_requests"),
        runtime=runtime,
        evaluation=evaluation,
    )
    if expected_job["planner"] == "knowline31b":
        row.update(
            decision_model=record["decision_model"],
            decision_summary=record["decision_summary"],
            configuration=record["configuration"],
        )
    return row


def validate_static_latency(entry, case):
    """Validate the current fixed-fleet baseline for every score and latency view."""
    saved, config = entry["result"], entry["config"]
    job, raw, metrics = saved["inputs"], saved["raw_metrics"], saved["metrics"]
    backend, defaults = config["backend"], config["evaluations"]["defaults"]
    controllers, profiles = backend["autoscalers"], config["slo_profiles"]
    issues = []

    def require(condition, message):
        if not condition:
            issues.append(message)

    require(
        saved.get("case_id")
        == job.get("id")
        == entry["receipt"].get("case_id")
        == case["case_id"]
        and saved.get("planner") == "static"
        and saved.get("status") == "completed",
        "identity/status",
    )
    require(
        entry["source_sha256"] == entry["receipt"]["result_sha256"],
        "completion receipt",
    )
    require(
        job.get("trace_sha256") == case["trace_sha256"]
        and job.get("trace_bytes") == case["expanded_test_bytes"],
        "trace identity",
    )
    require(
        job.get("requests")
        == raw.get("attempted_requests")
        == raw.get("completed_requests")
        == saved["request_capture"].get("records")
        == case["scaled_test_requests"],
        "request accounting",
    )
    require(
        close(job.get("duration_s"), case["test_duration_s"])
        and close(job.get("fixed_gpus"), case["simulated_gpus"]),
        "full window/allocation",
    )
    require(
        backend.get("topology") == case["topology"]
        and len(controllers) == 1
        and controllers[0].get("type") == "static",
        "fixed controller/topology",
    )
    fixed = controllers[0].get("config", {}) if len(controllers) == 1 else {}
    require(
        sum(fixed.get(k, 0) or 0 for k in ("num_prefill", "num_decode"))
        == (2 if case["deployment_size"] == "small" else 16),
        "fixed replica count",
    )
    require(
        len(profiles) == 1
        and close(profiles[0].get("ttft_ms"), case["ttft_ms"])
        and close(profiles[0].get("itl_ms"), case["itl_ms"])
        and profiles[0].get("e2e_ms") is None,
        "latency objectives",
    )
    require(
        defaults.get("arrival_speedup") == 1 and defaults.get("max_requests") is None,
        "truncated/accelerated replay",
    )
    measurement = raw.get("measurement", {})
    require(
        raw.get("scorecard_schema_version") == 3
        and raw.get("short_output_itl") == "skip"
        and measurement.get("basis") == "arrival_window"
        and measurement.get("completion_policy") == "include_drain"
        and measurement.get("gpu_hours_basis") == "lifecycle_window"
        and close(measurement.get("start_s"), 0)
        and close(measurement.get("end_s"), case["test_duration_s"]),
        "scoring contract",
    )
    require(
        raw.get("scale_events") == raw.get("oscillation_count") == 0,
        "unexpected scaling",
    )
    require(
        close(
            metrics.get("gpu_hours"),
            case["simulated_gpus"] * case["test_duration_s"] / 3600,
        ),
        "fixed GPU accounting",
    )
    for key in (
        "good_rate",
        "goodput_rps",
        "goodput_per_gpu",
        "mean_ttft_ms",
        "p99_ttft_ms",
        "mean_itl_ms",
    ):
        require(finite(metrics.get(key)) and metrics[key] >= 0, "invalid " + key)
    require(
        finite(metrics.get("good_rate")) and metrics["good_rate"] <= 1,
        "invalid good rate",
    )
    for key in ("mean_ttft_ms", "p99_ttft_ms", "mean_itl_ms"):
        require(
            close(metrics.get(key), raw.get(key))
            and close(metrics.get(key), saved["latency"].get(key)),
            "latency summary mismatch: " + key,
        )
    scored = (
        raw.get("profiles", {}).get(profiles[0]["name"], {})
        if len(profiles) == 1
        else {}
    )
    for key in ("good_rate", "goodput_rps", "goodput_per_gpu"):
        require(close(metrics.get(key), scored.get(key)), "score mismatch: " + key)
    if finite(metrics.get("good_rate")):
        expected = (
            metrics["good_rate"]
            * case["scaled_test_requests"]
            / case["test_duration_s"]
        )
        require(
            close(metrics.get("goodput_rps"), expected)
            and close(
                metrics.get("goodput_per_gpu"), expected / case["simulated_gpus"]
            ),
            "score normalization",
        )
    if issues:
        raise ValueError(case["case_id"] + ": Static rerun " + ", ".join(issues))
    return {
        "case_id": case["case_id"],
        "job_id": case["case_id"] + "-static",
        "planner": "static",
        "name": "Static",
        "status": "completed",
        "latency_rerun": True,
        "metrics": metrics,
        "source": "Static replay",
        "source_path": entry["source_path"],
        "source_sha256": entry["source_sha256"],
        "source_bytes": entry["source_bytes"],
        "configuration": entry["configuration"],
        "trace_sha256": case["trace_sha256"],
        "measurement": measurement,
        "attempted_requests": raw["attempted_requests"],
        "completed_requests": raw["completed_requests"],
        "execution": {
            "wall_time_s": saved["execution"]["wall_time_s"],
            "peak_rss_mb": saved["execution"]["peak_rss_gib"] * 1024,
        },
        "runtime": {
            "topology": backend["topology"],
            "fixed_replicas": (
                {"aggregate": fixed["num_decode"]}
                if backend["topology"] == "agg"
                else {"prefill": fixed["num_prefill"], "decode": fixed["num_decode"]}
            ),
            "simulated_gpus": job["fixed_gpus"],
            **({"replay": saved["replay"]} if saved.get("replay") else {}),
        },
        "provenance": {
            **saved["runtime"],
            "completed_at": entry["receipt"]["completed_at"],
            "request_capture": saved["request_capture"],
            "aisimulate_version": simulator_version(saved["runtime"]["packages"]),
            "origin": "Static full-trace latency evaluation",
        },
        "error": None,
    }


def load_static_latency(inputs, cases):
    path = inputs / "static-latency.json"
    if not path.exists():
        return None
    data = path.read_bytes()
    evidence = json.loads(data)
    records = evidence["records"]
    if (
        len(records) != len(cases)
        or {r["result"]["case_id"] for r in records} != set(cases)
        or evidence.get("source") != "Static latency"
    ):
        raise ValueError("Expected exactly one Static latency rerun for all 60 cases")
    rows = {}
    for entry in records:
        case_id = entry["result"]["case_id"]
        if entry["result"].get("status") != "pending":
            rows[case_id] = validate_static_latency(entry, cases[case_id])
            continue
        if (
            set(entry["result"]) != {"case_id", "planner", "status"}
            or entry["result"]["planner"] != "static"
            or entry.get("source_sha256") is not None
            or entry.get("receipt") is not None
        ):
            raise ValueError(
                "Pending Static result must not retain previous scores or receipts"
            )
        backend = entry["config"]["backend"]
        (controller,) = backend["autoscalers"]
        fixed = controller["config"]
        pools = (
            ("aggregate",) if backend["topology"] == "agg" else ("prefill", "decode")
        )
        fleet = {
            p: fixed["num_decode" if p == "aggregate" else "num_" + p] for p in pools
        }
        gpus = sum(
            fleet[p]
            * backend["engines"][p]["tp_size"]
            * backend["engines"][p].get("attention_dp_size", 1)
            for p in pools
        )
        if (
            controller["type"] != "static"
            or backend["topology"] != cases[case_id]["topology"]
            or gpus != cases[case_id]["simulated_gpus"]
        ):
            raise ValueError(
                "Pending Static configuration differs from the original fleet"
            )
        rows[case_id] = {
            "case_id": case_id,
            "job_id": case_id + "-static",
            "planner": "static",
            "name": "Static",
            "status": "pending",
            "metrics": {},
            "source": "Static replay",
            "source_path": "",
            "source_sha256": None,
            "source_bytes": 0,
            "configuration": entry["configuration"],
            "trace_sha256": cases[case_id]["trace_sha256"],
            "runtime": {
                "topology": backend["topology"],
                "fixed_replicas": fleet,
                "simulated_gpus": gpus,
            },
            "execution": {},
            "provenance": {},
            "validation_issues": [],
            "error": None,
        }
    return {
        "source": evidence["source"],
        "campaign": evidence["campaign"],
        "imported_at": evidence["imported_at"],
        "input_manifest": {
            "path": "inputs/static-latency.json",
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        },
        "rows": rows,
    }


def descending_ranks(values):
    ordered = sorted(values, key=lambda name: (-values[name], name))
    ranks = {}
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        for name in ordered[start:end]:
            ranks[name] = (start + 1 + end) / 2
        start = end
    return ranks


def load_diagnostics(inputs, report):
    """Bind reviewed explanations to exactly the selected red results."""
    path = inputs / "red-diagnoses.json"
    if not path.exists():
        return None
    evidence_path = inputs / "diagnostic-evidence.json"
    data, evidence_data = path.read_bytes(), evidence_path.read_bytes()
    diagnoses, evidence = json.loads(data), json.loads(evidence_data)["runs"]
    if diagnoses.get("policy") != RED_POLICY:
        raise ValueError(
            "Diagnosis color policy does not match the current red thresholds"
        )
    expected = {}
    for page in report["pages"].values():
        for case in page["cases"]:
            for planner in report["core"]:
                row = (
                    report.get("static_latency", {})
                    .get("rows", {})
                    .get(case["case_id"])
                    if planner == "static"
                    else None
                ) or case["rows"][planner]
                if row["status"] == "completed" and is_red(row["metrics"], case):
                    expected[case["case_id"] + "-" + planner] = (case, row)
    if set(diagnoses["rows"]) != set(expected) or set(evidence) != set(expected):
        raise ValueError("Diagnoses and evidence must cover every red result exactly")
    for key, (case, row) in expected.items():
        diagnosis, saved = diagnoses["rows"][key], evidence[key]
        basis = "timeline" if saved["timeline_available"] else "summary_inference"
        if (
            not diagnosis.get("summary", "").strip()
            or not diagnosis.get("note", "").strip()
            or diagnosis.get("basis") != basis
            or diagnosis.get("evidence_key") != key
            or any(
                item.get("source_sha256") != row["source_sha256"]
                or item.get("trace_sha256") != case["trace_sha256"]
                for item in (diagnosis, saved)
            )
            or saved["sla"] != {k: case[k] for k in ("ttft_ms", "itl_ms")}
            or any(
                saved["metrics"].get(k) != row["metrics"].get(k)
                for k in ("good_rate", "mean_ttft_ms", "mean_itl_ms")
            )
        ):
            raise ValueError("Diagnosis does not match the selected result: " + key)
    return {
        **diagnoses,
        "input_manifest": [
            {
                "path": "inputs/" + p.name,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            for p, raw in [(path, data), (evidence_path, evidence_data)]
        ],
    }


def load_experiment_setup(inputs, report):
    path = inputs / "experiment-setup.json"
    if not path.exists():
        return None
    data = path.read_bytes()
    rows = json.loads(data)["rows"]
    cases = {
        c["case_id"]: c for page in report["pages"].values() for c in page["cases"]
    }
    if set(rows) != set(cases):
        raise ValueError("Experiment settings must cover every trace exactly")
    jobs = {
        j["case_id"]: j for j in json.loads((inputs / "plan.json").read_text())["jobs"]
    }
    for case_id, row in rows.items():
        c = cases[case_id]
        expected = jobs[case_id]["resources"]
        static = c["rows"]["static"]["runtime"]
        if (
            row["topology"] != c["topology"]
            or row["initial_workers"] != static["fixed_replicas"]
            or any(
                row[key] != expected[key]
                for key in (
                    "gpus_per_worker",
                    "initial_workers",
                    "min_workers",
                    "max_workers",
                    "gpu_budget",
                    "worker_limits",
                )
            )
            or any(
                c["rows"][p]["runtime"]["gpu_budget"] != expected["gpu_budget"]
                or c["rows"][p]["runtime"]["worker_limits"] != expected["worker_limits"]
                for p in report["core"]
                if p != "static"
            )
        ):
            raise ValueError(
                "Experiment settings disagree with saved evidence: " + case_id
            )
        row.update(
            baseline_gpus=expected["baseline_gpus"],
            initial_gpus=expected["baseline_gpus"],
            **{
                key: expected[key]
                for key in (
                    "gpu_budget_multiplier",
                    "gpu_budget_extra_workers",
                    "max_worker_gpus",
                    "headroom_gpus",
                )
                if key in expected
            },
            feasible_fleet_count=expected["feasible_fleet_count"],
            min_gpus=sum(
                cost * expected["min_workers"][pool]
                for pool, cost in expected["gpus_per_worker"].items()
            ),
        )
    return {
        "rows": rows,
        "budget_mismatches": {},
        "input_manifest": {
            "path": "inputs/" + path.name,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        },
    }


def load_engines(inputs, report):
    """Bind the engine settings of the Datasets tab to the traces, fleets and Static replays."""
    path = inputs / "engines.json"
    if not path.exists():
        return None
    data = path.read_bytes()
    saved = json.loads(data)
    if saved["schema_version"] != ENGINES_SCHEMA_VERSION:
        raise ValueError("Engine settings have another schema version")
    rows = saved["cases"]
    cases = {
        c["case_id"]: c for page in report["pages"].values() for c in page["cases"]
    }
    if set(rows) != set(cases):
        raise ValueError("Engine settings must cover every trace exactly")
    setups = report["experiment_setup"]["rows"]
    replayed = {
        r["result"]["case_id"]: engine_facts(r["config"])
        for r in json.loads((inputs / "static-latency.json").read_text())["records"]
    }
    for case_id, row in rows.items():
        c, setup = cases[case_id], setups[case_id]
        row = dict(row)
        source = row.pop("source_config")
        config = ENGINE_CONFIGS / (case_id + ".yaml")
        if (
            source["path"] != "configs/60traces/" + config.name
            # The fingerprint is checked wherever the base configs are at hand.
            or (
                config.is_file()
                and source["sha256"] != hashlib.sha256(config.read_bytes()).hexdigest()
            )
            or row["topology"] != c["topology"]
            or set(row["engines"]) != set(setup["gpus_per_worker"])
            or row["slo"] != {key: c[key] for key in ("ttft_ms", "itl_ms")}
            or row["static_workers"] != setup["initial_workers"]
            or row["static_gpus"] != setup["baseline_gpus"]
            # A worker's GPUs as the gym counts them: resource_policy.case_resources
            # and the engine world size of match_config.
            or any(
                engine["tp_size"] * engine["attention_dp_size"]
                != setup["gpus_per_worker"][pool]
                for pool, engine in row["engines"].items()
            )
            # The base config serves with what the saved Static replay ran with,
            # and states nothing else.
            or row != replayed[case_id]
        ):
            raise ValueError("Engine settings disagree with saved evidence: " + case_id)
    return {
        "rows": rows,
        "input_manifest": {
            "path": "inputs/" + path.name,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        },
    }


def ranking(rows, case_ids, planners):
    shared = [
        case
        for case in case_ids
        if all(
            rows.get(case + "-" + p, {}).get("status") == "completed" for p in planners
        )
    ]
    rank_by_case = {}
    win_credit = {p: 0.0 for p in planners}
    for case in shared:
        values = {
            p: rows[case + "-" + p]["metrics"]["goodput_per_gpu"] for p in planners
        }
        rank_by_case[case] = descending_ranks(values)
        winners = [p for p in planners if values[p] == max(values.values())]
        for p in winners:
            win_credit[p] += 1 / len(winners)
    leaders = []
    for planner in planners:
        selected = [rows[case + "-" + planner] for case in shared]
        completed = sum(
            rows.get(case + "-" + planner, {}).get("status") == "completed"
            for case in case_ids
        )
        leaders.append(
            {
                "planner": planner,
                "name": PLANNERS[planner],
                "completed": completed,
                "expected": len(case_ids),
                "compared": len(shared),
                "mean_rank": (
                    sum(rank_by_case[c][planner] for c in shared) / len(shared)
                    if shared
                    else None
                ),
                "wins": win_credit[planner],
                "mean_good_rate": (
                    sum(r["metrics"]["good_rate"] for r in selected) / len(shared)
                    if shared
                    else None
                ),
                "gpu_hours": (
                    sum(r["metrics"]["gpu_hours"] for r in selected) if shared else None
                ),
            }
        )
    leaders.sort(
        key=lambda r: (
            r["mean_rank"] if r["mean_rank"] is not None else math.inf,
            r["name"],
        )
    )
    overall = (
        descending_ranks({r["planner"]: -r["mean_rank"] for r in leaders})
        if shared
        else {}
    )
    for row in leaders:
        row["rank"] = overall.get(row["planner"])
    return {
        "shared_cases": shared,
        "excluded_cases": [c for c in case_ids if c not in shared],
        "case_count": len(case_ids),
        "rows": leaders,
        "complete": len(shared) == len(case_ids),
    }


def error_text(row):
    value = row.get("error")
    if isinstance(value, dict):
        return f"{value.get('type', 'Error')}: {value.get('message', '')}"
    return str(value or "")


def make_report(inputs, *, include_diagnostics=True):
    """Validate the files of `inputs` and return the report every page is built from.

    Required: `catalog.json` (the 60 cases), `plan.json` (the 300 dynamic jobs
    and the resource policy), `results.json` (one completed or pending record
    per job) and `static-latency.json` (one Static replay per case). A failed,
    incomplete or invalid result stops the build with a ValueError.

    Optional, each validated against the selected results when present:
    `red-diagnoses.json` with `diagnostic-evidence.json`, `experiment-setup.json`,
    and `engines.json`, which is read only with the experiment setup.

    `include_diagnostics=False` skips the diagnoses and their evidence. A caller
    that is about to rewrite them for new results uses it, because diagnoses of
    replaced results do not validate.
    """
    catalog = json.loads((inputs / "catalog.json").read_text())
    cases = {c["case_id"]: c for c in catalog["cases"]}
    plan = json.loads((inputs / "plan.json").read_text())
    jobs = {j["id"]: j for j in plan["jobs"] if j["planner"] in PLANNERS}
    expected = {
        case_id + "-" + planner
        for case_id in cases
        for planner in CORE
        if planner != "static"
    }
    if len(cases) != 60 or len(plan["jobs"]) != 300 or set(jobs) != expected:
        raise ValueError("Expected 60 traces and 300 dynamic runs")
    for job in jobs.values():
        # Results are ranked in the slot their job ID names.
        if job["id"] != job["case_id"] + "-" + job["planner"]:
            raise ValueError("Job ID does not name its case and planner: " + job["id"])
    baseline_configs = {
        r["result"]["case_id"]: r["config"]
        for r in json.loads((inputs / "static-latency.json").read_text())["records"]
    }
    for job in jobs.values():
        if job["resources"] != case_resources(
            baseline_configs[job["case_id"]], plan["policy"]
        ):
            raise ValueError(
                "Planned resource envelope differs from the campaign policy: "
                + job["id"]
            )
    static_latency = load_static_latency(inputs, cases)
    if static_latency is None:
        raise ValueError("Current Static replay results are required for every case")
    input_manifest = [
        {
            "path": "inputs/" + filename,
            "bytes": (inputs / filename).stat().st_size,
            "sha256": hashlib.sha256((inputs / filename).read_bytes()).hexdigest(),
        }
        for filename in [
            "catalog.json",
            "plan.json",
            "static-latency.json",
            "results.json",
        ]
    ]
    records = json.loads((inputs / "results.json").read_text())["records"]
    if len(records) != len(jobs) or {r["job_id"] for r in records} != set(jobs):
        raise ValueError(
            "Expected exactly one final result per planned case/controller"
        )
    rows = {}
    for record in records:
        job = jobs[record["job_id"]]
        row = validate_record(record, cases[job["case_id"]], job)
        if row["status"] not in {"completed", "pending"}:
            raise ValueError(job["id"] + ": " + str(row["error"]))
        rows[job["id"]] = row
    for case_id in cases:
        rows[case_id + "-static"] = static_latency["rows"][case_id]
    pages = {}
    for topology, prefix, title in [
        ("agg", "A", "Aggregated serving"),
        ("disagg", "D", "Disaggregated serving"),
    ]:
        page_cases = sorted(
            (c for c in cases.values() if c["topology"] == topology),
            key=lambda c: (
                c["regime"] != "HT",
                c["deployment_size"] != "small",
                c["case_id"],
            ),
        )
        details = []
        for case in page_cases:
            case_id = case["case_id"]
            details.append(
                {
                    "case_id": case_id,
                    "dataset": case["dataset"],
                    "source_id": case["source_id"],
                    "topology": topology,
                    "regime": case["regime"],
                    "size": case["deployment_size"],
                    "duration_s": case["test_duration_s"],
                    "requests": case["scaled_test_requests"],
                    "ttft_ms": case["ttft_ms"],
                    "itl_ms": case["itl_ms"],
                    "scale_factor": case["scale_factor"],
                    "trace_sha256": case["trace_sha256"],
                    "rows": {p: rows[case_id + "-" + p] for p in CORE},
                }
            )
        views = {}
        for regime in ["all", "HT", "LC"]:
            ids = [
                c["case_id"]
                for c in page_cases
                if regime == "all" or c["regime"] == regime
            ]
            selected = [
                r for r in rows.values() if r["case_id"] in ids and r["planner"] in CORE
            ]
            views[regime] = {
                "case_ids": ids,
                "counts": dict(Counter(r["status"] for r in selected)),
                "expected": len(selected),
                "core": ranking(rows, ids, CORE),
            }
        pages[topology] = {
            "title": title,
            "prefix": prefix,
            "cases": details,
            "views": views,
        }
    main_rows = [r for r in rows.values() if r["planner"] in CORE]
    summaries = Counter(r["planner"] for r in main_rows if r.get("summary_only"))
    report = {
        **({"static_latency": static_latency} if static_latency else {}),
        "schema_version": 5,
        "resource_policy": {
            **plan["policy"]["resources"],
            **(
                {"worker_limits": plan["policy"]["worker_limits"]}
                if "worker_limits" in plan["policy"]
                else {}
            ),
        },
        "generated_at": datetime.now(UTC).isoformat(),
        "counts": dict(Counter(r["status"] for r in main_rows)),
        "expected": len(main_rows),
        "evidence_counts": dict(Counter(r["status"] for r in rows.values())),
        "evidence_expected": len(rows),
        "scheduled_runs": sum(j["planner"] in CORE for j in jobs.values()),
        "evidence_scheduled_runs": len(jobs),
        "static_baselines": sum(
            r["status"] == "completed" for r in static_latency["rows"].values()
        ),
        "knowline_runs": sum(j["planner"] == "knowline31b" for j in jobs.values()),
        "knowline_completed": sum(
            r["planner"] == "knowline31b" and r["status"] == "completed"
            for r in main_rows
        ),
        "case_count": len(cases),
        "planners": {p: PLANNERS[p] for p in CORE},
        "core": list(CORE),
        "planner_notes": planner_notes(summaries),
        "summary_results": dict(summaries),
        "pages": pages,
        "input_manifest": input_manifest,
        "methodology": [
            "Within each trace, higher goodput per average simulated GPU ranks first. The leaderboard averages these ranks; lower is better.",
            "Every shared case has equal weight. Exact ties receive average ranks and share win credit. Raw scores are available per case.",
            "Only traces completed and validated for every compared controller enter a ranking. A failed or invalid result stops the report build; a metric that was not measured stays empty, never zero.",
            f"Every case allows up to {resource_policy_description(plan['policy']['resources'])}. All planners start with that original fleet; Static holds it fixed. The per-case setup lists the exact worker bounds. Active, starting and draining workers share the GPU ceiling.",
            "The main comparison covers Dynamo-planner, Dynamo-MPC, Dynamo-Agent, Static, KEDA and Reactive on 60 traces. Pending results have no score and do not enter ranks.",
            "Dynamo-planner runs each trace with its own planner configuration, recorded in configs/60traces/dynamo-planner-config.json. Each configuration was selected on the trace it is scored on, by this score, so its ranks are in-sample. "
            + (
                "Dynamo-MPC runs each trace with its own settings, selected the same way and recorded in configs/60traces/dynamo-mpc-config.json, so its ranks are in-sample too. The other planners run one configuration on all 60 traces."
                if summaries["mpc"]
                else "The other planners run one configuration on all 60 traces."
            ),
            *(
                [
                    f"{summaries['mpc']} results of Dynamo-MPC are saved as summary metrics: goodput per GPU, goodput, good rate, GPU hours, mean and P99 TTFT, mean ITL, oscillations and scale events. The result files and the telemetry of these runs were not kept. Their goodput is checked against the trace's full request count and window, and their mean fleet against the GPU ceiling; the trace fingerprint and the GPUs in use at every moment are not verified, and they have no time series and no P95 values."
                ]
                if summaries["mpc"]
                else []
            ),
            "Dynamo-Agent is a scaling agent built around the open decision model PelaAI/KnowLine-31B-Gen1, whose weights are unchanged and served locally. The agent supplies the measured observations, generates the feasible fleet options, states the efficiency objective and validates every answer before acting. Each completed cell represents one independent full-trace result.",
            "Dynamo-Agent decides worker scaling; throughput, request latency and simulated GPU hours describe the serving workload, not KnowLine inference performance. Decision-call latency is recorded separately and is excluded from simulated time and GPU-hour rankings.",
            "Static uses the current validated fixed-allocation replay in every tab, including ranks, winner highlighting and latency.",
            "Every Static replay is checked against the trace fingerprint, full request count, SLOs, measurement window and fixed GPU allocation. The same saved result supplies all Static metrics.",
            "Autoscaling scores preserve the planned trace fingerprint, request count, arrival window, SLOs, worker limits and scorecard contract. Static holds the original 2- or 16-worker starting deployment fixed.",
            "These are saved CPU simulations, not physical GPU-serving measurements. GPU hours are simulated; execution wall time and RAM are diagnostics, not ranking inputs.",
            simulator_note(main_rows),
        ],
        "issues": [r for r in main_rows if r["status"] != "completed"],
    }
    diagnostics = load_diagnostics(inputs, report) if include_diagnostics else None
    if diagnostics:
        report["diagnostics"] = diagnostics
    setup = load_experiment_setup(inputs, report)
    if setup:
        report["experiment_setup"] = setup
        engines = load_engines(inputs, report)
        if engines:
            report["engines"] = engines
    return report


def has_trace_inputs(inputs, report):
    """Whether the Traces tab can be built: it needs the arrival series and the
    experiment setup. Without them the other pages are complete."""
    return (inputs / "arrivals.json").exists() and "experiment_setup" in report


def make_trace_view(inputs, report):
    """Per-trace metrics and time series for the Traces tab; ranks never read them.

    Arriving requests come from the benchmark traces. A planner's behavior over
    time comes from the telemetry of exactly the selected result; runs without
    imported telemetry have no series.
    """
    cases = {
        c["case_id"]: c for page in report["pages"].values() for c in page["cases"]
    }
    manifest = []

    def read(name):
        data = (inputs / name).read_bytes()
        manifest.append(
            {
                "path": "inputs/" + name,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
        return json.loads(data)

    arrivals = read("arrivals.json")["cases"]
    if set(arrivals) != set(cases):
        raise ValueError("Arrivals must cover every trace exactly")
    for case_id, saved in arrivals.items():
        case = cases[case_id]
        width, count = bucket_grid(case["duration_s"])
        counts = saved["counts"]
        if (
            saved["trace_sha256"] != case["trace_sha256"]
            or saved["bucket_s"] != width
            or len(counts) != count
            or any(type(v) is not int or v < 0 for v in counts)
            or sum(counts) != case["requests"]
        ):
            raise ValueError("Arrivals differ from the benchmark trace: " + case_id)
    raw = {
        r["job_id"]: r["report"]["results"][0]["raw_metrics"]
        for r in json.loads((inputs / "results.json").read_text())["records"]
        if r.get("saved_status") == "completed"
    }
    raw.update(
        {
            r["result"]["case_id"] + "-static": r["result"]["raw_metrics"]
            for r in json.loads((inputs / "static-latency.json").read_text())["records"]
            if r["result"].get("status") == "completed"
        }
    )
    jobs = {job["job_id"]: job for job in timeline_jobs(report)}
    details = {}
    for job_id, job in jobs.items():
        saved = raw[job_id]
        row = cases[job["case_id"]]["rows"][job["planner"]]
        (profile,) = saved["profiles"].values()
        if not close(
            saved["average_gpus"] * job["duration_s"] / 3600,
            row["metrics"]["gpu_hours"],
        ) or not close(profile["good_rate"], row["metrics"]["good_rate"]):
            raise ValueError("Saved measurements disagree with the score: " + job_id)
        details[job_id] = {
            "average_gpus": saved["average_gpus"],
            "good_requests": profile["good_count"],
            "p95_ttft_ms": saved["p95_ttft_ms"],
            "p95_e2e_latency_ms": saved["p95_e2e_latency_ms"],
            "oscillation_count": saved["oscillation_count"],
            "scale_events": saved["scale_events"],
        }
    for case in cases.values():
        for row in case["rows"].values():
            if row.get("summary_only"):
                # What the nine metrics give; a summary has no P95 values.
                metrics = row["metrics"]
                details[row["job_id"]] = {
                    "average_gpus": metrics["gpu_hours"] * 3600 / case["duration_s"],
                    "oscillation_count": metrics["oscillation_count"],
                    "scale_events": metrics["scale_events"],
                }
    timelines = {}
    if (inputs / "timelines.json").exists():
        for job_id, saved in read("timelines.json")["runs"].items():
            reason = (
                validate_timeline(saved, jobs[job_id])
                if job_id in jobs
                else "it is not a selected result"
            )
            if reason:
                raise ValueError(f"Timeline of {job_id} rejected: {reason}")
            timelines[job_id] = saved["series"]
    return {
        "arrivals": {
            case_id: {"bucket_s": saved["bucket_s"], "counts": saved["counts"]}
            for case_id, saved in arrivals.items()
        },
        "details": details,
        "timelines": timelines,
        "timeline_runs": {
            planner: sum(jobs[key]["planner"] == planner for key in timelines)
            for planner in CORE
        },
        "input_manifest": manifest,
    }


def write_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export(report, output, trace_view=None):
    output.mkdir(parents=True, exist_ok=True)
    (output / "leaderboards.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    summary_rows = []
    run_fields = [
        "case_id",
        "regime",
        "dataset",
        "planner",
        "status",
        "source",
        "goodput_per_gpu",
        "goodput_rps",
        "good_rate",
        "gpu_hours",
        "mean_ttft_ms",
        "p99_ttft_ms",
        "mean_itl_ms",
        "wall_time_s",
        "peak_rss_gib",
        "error",
        "source_path",
        "source_sha256",
        "dynamo_sha",
        "aisimulate_version",
        "score_is_derived",
        "derived_metrics",
        "decision_model",
        "decision_model_revision",
        "decision_calls",
        "decision_errors",
        "decision_latency_total_s",
        "decision_latency_p50_s",
        "decision_latency_p95_s",
    ]
    for topology, page in report["pages"].items():
        csv_rows = []
        for case in page["cases"]:
            for planner, row in case["rows"].items():
                execution = row.get("execution", {})
                peak = execution.get("peak_rss_mb")
                data = {
                    field: row.get("metrics", {}).get(field) for field in run_fields
                }
                data.update(
                    case_id=case["case_id"],
                    regime=case["regime"],
                    dataset=case["dataset"],
                    planner=PLANNERS[planner],
                    status=row["status"],
                    source=row.get("source"),
                    wall_time_s=execution.get("wall_time_s"),
                    peak_rss_gib=peak / 1024 if finite(peak) else None,
                    error=error_text(row),
                    source_path=row.get("source_path"),
                    source_sha256=row.get("source_sha256"),
                    dynamo_sha=row.get("provenance", {}).get("dynamo_sha"),
                    aisimulate_version=row.get("provenance", {}).get(
                        "aisimulate_version"
                    ),
                    score_is_derived=row.get("provenance", {}).get("score_is_derived"),
                    derived_metrics=";".join(row.get("derived_metrics", [])),
                    decision_model=row.get("decision_model", {}).get("model"),
                    decision_model_revision=row.get("decision_model", {}).get(
                        "revision"
                    ),
                    decision_calls=row.get("decision_summary", {}).get("calls"),
                    decision_errors=row.get("decision_summary", {}).get("errors"),
                    decision_latency_total_s=row.get("decision_summary", {}).get(
                        "total_wall_latency_s"
                    ),
                    decision_latency_p50_s=row.get("decision_summary", {}).get(
                        "p50_wall_latency_s"
                    ),
                    decision_latency_p95_s=row.get("decision_summary", {}).get(
                        "p95_wall_latency_s"
                    ),
                )
                csv_rows.append(data)
        write_csv(
            output
            / (
                "aggregated-runs.csv" if topology == "agg" else "disaggregated-runs.csv"
            ),
            csv_rows,
            run_fields,
        )
        for regime, view in page["views"].items():
            for row in view["core"]["rows"]:
                summary_rows.append(
                    {"topology": topology, "regime": regime, "cohort": "core", **row}
                )
    write_csv(
        output / "leaderboard-summary.csv",
        summary_rows,
        [
            "topology",
            "regime",
            "cohort",
            "planner",
            "name",
            "completed",
            "expected",
            "compared",
            "mean_rank",
            "wins",
            "mean_good_rate",
            "gpu_hours",
            "rank",
        ],
    )
    validation = {
        "generated_at": report["generated_at"],
        "counts": report["counts"],
        "evidence_counts": report["evidence_counts"],
        "selected_completed": report["counts"].get("completed", 0),
        "static_replays_validated": report["static_baselines"],
        "knowline_results_validated": report["knowline_completed"],
        "shared_core_cases": {
            key: page["views"]["all"]["core"]["shared_cases"]
            for key, page in report["pages"].items()
        },
        "input_manifest": report["input_manifest"],
    }
    if report.get("static_latency"):
        supplement = report["static_latency"]
        validation["static_latency"] = {
            "validated_runs": sum(
                r["status"] == "completed" for r in supplement["rows"].values()
            ),
            "input_manifest": supplement["input_manifest"],
        }
        write_csv(
            output / "static-latency-runs.csv",
            [
                {
                    "case_id": case_id,
                    "status": row["status"],
                    **row["metrics"],
                    "source_sha256": row["source_sha256"],
                }
                for case_id, row in supplement["rows"].items()
            ],
            [
                "case_id",
                "status",
                "good_count",
                "good_rate",
                "goodput_rps",
                "goodput_per_gpu",
                "goodput_source",
                "gpu_hours",
                "mean_ttft_ms",
                "p95_ttft_ms",
                "p99_ttft_ms",
                "mean_itl_ms",
                "source_sha256",
            ],
        )
    if report.get("diagnostics"):
        supplement = report["diagnostics"]
        validation["diagnostics"] = {
            "validated_red_results": len(supplement["rows"]),
            "bases": dict(Counter(r["basis"] for r in supplement["rows"].values())),
            "input_manifest": supplement["input_manifest"],
        }
    if report.get("experiment_setup"):
        supplement = report["experiment_setup"]
        validation["experiment_setup"] = {
            "validated_cases": len(supplement["rows"]),
            "case_budget_mismatches": supplement["budget_mismatches"],
            "input_manifest": supplement["input_manifest"],
        }
    if report.get("engines"):
        supplement = report["engines"]
        validation["engines"] = {
            "validated_cases": len(supplement["rows"]),
            "input_manifest": supplement["input_manifest"],
        }
    if trace_view:
        validation["trace_view"] = {
            "arrival_series": len(trace_view["arrivals"]),
            "timeline_runs": trace_view["timeline_runs"],
            "input_manifest": trace_view["input_manifest"],
        }
    (output / "validation.json").write_text(
        json.dumps(validation, indent=2, allow_nan=False) + "\n"
    )


def render(report, template, selected, extra=None):
    payload = (
        json.dumps(
            {"report": report, "selected": selected, **(extra or {})}, allow_nan=False
        )
        .replace("<", "\\u003c")
        .replace("&", "\\u0026")
    )
    return template.replace("__REPORT_DATA__", payload)


def write_pages(report, output, trace_view=None):
    """Every page links the Traces and Datasets tabs only when they are written.

    Both need the arrival series of the trace view; Datasets also needs the
    engine settings of the report.
    """
    template = Path(__file__).with_name("leaderboard.html").read_text()
    datasets = bool(trace_view) and "engines" in report
    linked = {"trace_page": True} if trace_view else None
    if datasets:
        linked["dataset_page"] = True
    # Only the Datasets tab reads the engine settings.
    results = {key: value for key, value in report.items() if key != "engines"}
    for filename, selected in PAGES:
        (output / filename).write_text(render(results, template, selected, linked))
    if trace_view:
        filename, selected = TRACE_PAGE
        (output / filename).write_text(
            render(results, template, selected, {**linked, "traces": trace_view})
        )
    if datasets:
        filename, selected = DATASET_PAGE
        (output / filename).write_text(
            render(
                report,
                template,
                selected,
                {**linked, "arrivals": trace_view["arrivals"]},
            )
        )


def stale_pages(report, output, trace_view=None):
    """Pages in `output` that a build of these inputs does not write: the
    Traces and Datasets tabs when their inputs are missing."""
    names = []
    if not trace_view:
        names.append(TRACE_PAGE[0])
    if not trace_view or "engines" not in report:
        names.append(DATASET_PAGE[0])
    return [output / name for name in names if (output / name).exists()]


def write_report(report, output, *, data_only=False, trace_view=None):
    export(report, output, trace_view)
    if not data_only:
        write_pages(report, output, trace_view)
        for path in stale_pages(report, output, trace_view):
            path.unlink()


def check_report(report, output, *, data_only=False, trace_view=None):
    """Rebuild with the saved timestamp and compare every generated byte."""
    saved = json.loads((output / "leaderboards.json").read_text())
    report = {**report, "generated_at": saved["generated_at"]}
    with tempfile.TemporaryDirectory(prefix="planner-report-check-") as directory:
        stage = Path(directory)
        write_report(report, stage, data_only=data_only, trace_view=trace_view)
        mismatches = [
            path.name
            for path in sorted(stage.iterdir())
            if not (output / path.name).is_file()
            or path.read_bytes() != (output / path.name).read_bytes()
        ]
        if not data_only:
            mismatches += [p.name for p in stale_pages(report, output, trace_view)]
        if mismatches:
            raise ValueError(
                "Saved report differs from its inputs: " + ", ".join(mismatches)
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path(__file__).parent / "inputs")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify saved artifacts without changing them",
    )
    args = parser.parse_args()
    report = make_report(args.inputs)
    trace_view = (
        make_trace_view(args.inputs, report)
        if has_trace_inputs(args.inputs, report)
        else None
    )
    if args.check:
        check_report(report, args.out, data_only=args.data_only, trace_view=trace_view)
    else:
        write_report(report, args.out, data_only=args.data_only, trace_view=trace_view)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "counts": report["counts"],
                "core_shared": {
                    key: len(page["views"]["all"]["core"]["shared_cases"])
                    for key, page in report["pages"].items()
                },
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
