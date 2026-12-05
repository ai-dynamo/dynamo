# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reduce only successful, GPU-audited results for latest-only publication."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml
from compact_results import compact
from extract_timelines import save

GYM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GYM / "scripts"))
from audit_gpu_usage import audit_budget  # noqa: E402


def resident_audit(receipt, session, budget, job_id):
    """The audit of the GPUs one completed run held, checked against `budget`.

    A session that is still on disk is audited here; an archived one carries
    the receipt of its audit.
    """
    if receipt is not None:
        audit = receipt.get("budget_audit")
    elif session is not None and session.is_dir():
        audit = audit_budget(session, budget)
    else:
        raise ValueError(
            "No GPU budget audit: neither a completion receipt nor the session of "
            + job_id
        )
    if audit is None or not (
        audit["gpu_budget"] == budget
        and audit["peak_allocated_gpus"] <= budget
        and audit["telemetry_samples"] > 0
    ):
        raise ValueError("GPU budget audit failed: " + job_id)
    return audit


def is_current(destination, path, config_path, receipt):
    """Whether a saved export is of the run that is on disk now.

    A rerun writes its result after the earlier export, with a configuration,
    size or receipt of its own. Any such difference exports the run again.
    """
    if not destination.exists():
        return False
    if not path.exists():
        # The run is no longer on disk; its export is what remains of it.
        return True
    try:
        saved = json.loads(destination.read_text())
    except ValueError:
        return False
    return (
        isinstance(saved, dict)
        and saved.get("configuration", {}).get("sha256")
        == hashlib.sha256(config_path.read_bytes()).hexdigest()
        and saved.get("source_bytes") == path.stat().st_size
        and destination.stat().st_mtime_ns >= path.stat().st_mtime_ns
        and (
            receipt is None
            or "results_sha256" not in receipt
            or saved.get("source_sha256") == receipt["results_sha256"]
        )
    )


def export(campaign, output, knowline=False):
    plan = json.loads((campaign / "plan.json").read_text())
    jobs = plan["cases"] if knowline else plan["jobs"]
    statuses = (
        {} if knowline else json.loads((campaign / "status.json").read_text())["jobs"]
    )
    output.mkdir(parents=True, exist_ok=True)
    count = 0
    for job in jobs:
        case = job["case_id"]
        planner = "knowline31b" if knowline else job["planner"]
        job_id = case + "-" + planner
        if knowline:
            state_path = campaign / "cases" / case / "state.json"
            if not state_path.exists():
                continue
            receipt = json.loads(state_path.read_text())
            if receipt["state"] != "completed":
                continue
            path = Path(receipt["result"])
            config_path = path.parent / "config.yaml"
        else:
            directory = campaign / "results" / case / planner
            receipt_path = directory / "COMPLETE.json"
            if statuses.get(job_id) != "completed":
                continue
            receipt = (
                json.loads(receipt_path.read_text()) if receipt_path.exists() else None
            )
            path = directory / "results.json"
            config_path = campaign / job["config"]
        destination = output / (job_id + ".json")
        if is_current(destination, path, config_path, receipt):
            count += 1
            continue
        config_bytes = config_path.read_bytes()
        config_sha256 = hashlib.sha256(config_bytes).hexdigest()
        config = yaml.safe_load(config_bytes)
        budget = config["backend"]["gpu_budget"]
        if not knowline:
            if config_sha256 != job["config_sha256"]:
                raise ValueError("Configuration changed: " + job_id)
            if budget != job["resources"]["gpu_budget"]:
                raise ValueError("Configured GPU budget differs from plan: " + job_id)
        audit = resident_audit(
            receipt, None if knowline else campaign / job["session"], budget, job_id
        )
        report, fingerprint = compact(path)
        (row,) = report["results"]
        if row["status"] != "ok" or row["runtime"]["gpu_budget"] != budget:
            raise ValueError("Result is not a successful run on its budget: " + job_id)
        if (
            row["raw_metrics"]["attempted_requests"]
            != row["raw_metrics"]["completed_requests"]
        ):
            raise ValueError("Result has requests that did not complete: " + job_id)
        if (
            not knowline
            and receipt is not None
            and "results_sha256" in receipt
            and fingerprint != receipt["results_sha256"]
        ):
            raise ValueError("Result differs from its completion receipt: " + job_id)
        value = {
            "job_id": job_id,
            "plan_job": {
                "id": job_id,
                "case_id": case,
                "planner": planner,
                "trace_sha256": job["trace_sha256"],
            },
            "source": "Replay",
            "source_path": f"results/{job_id}/results.json",
            "source_sha256": fingerprint,
            "source_bytes": path.stat().st_size,
            "saved_status": "completed",
            "report": report,
            "configuration": {
                "path": f"configs/{job_id}.yaml",
                "sha256": config_sha256,
            },
            "config": config,
            "budget_audit": audit,
        }
        if knowline:
            value.update(
                decision_model={
                    "model": "PelaAI/KnowLine-31B-Gen1",
                    "revision": "8f052a8130e599b53e5324c34f0f5ff90696e1c6",
                    "provider": "self_hosted",
                },
                decision_summary=receipt["decision_summary"],
            )
        save(destination, json.dumps(value, indent=2, allow_nan=False) + "\n")
        count += 1
    print(
        json.dumps({"exported": count, "total": len(jobs), "directory": str(output)}),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--knowline", action="store_true")
    a = p.parse_args()
    export(a.campaign, a.output, a.knowline)
