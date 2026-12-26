# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise portable campaign import through full coverage and semantic validation."""

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pytest
import yaml
from build_leaderboards import make_report, validate_static_latency
from import_results import import_campaign, static_entry
from test_evidence import completed_record, static_record

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]

ROOT = Path(__file__).parent
GYM = ROOT.parents[1]
SPEC = importlib.util.spec_from_file_location(
    "prepare_benchmark", GYM / "scripts/prepare_comparison.py"
)
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


def static_report(case, job_id):
    """The report of a synthetic completed Static replay of `case`."""
    saved = static_record(case)["result"]
    return {
        "match": {"name": job_id},
        "summary": {"status": "ok", "succeeded_runs": 1, "failed_runs": 0},
        "provenance": {"packages": saved["runtime"]["packages"]},
        "results": [
            {
                "status": "ok",
                "autoscaler_type": "static",
                "metrics": saved["metrics"],
                "raw_metrics": saved["raw_metrics"],
                "execution": {
                    "wall_time_s": saved["execution"]["wall_time_s"],
                    "peak_rss_mb": saved["execution"]["peak_rss_gib"] * 1024,
                },
                "evaluation": {
                    "trace": {"sha256": case["trace_sha256"]},
                    "sla": {
                        "ttft_ms": case["ttft_ms"],
                        "itl_ms": case["itl_ms"],
                    },
                },
            }
        ],
    }


@pytest.fixture
def completed_campaign(tmp_path):
    inputs = tmp_path / "inputs"
    shutil.copytree(ROOT / "inputs", inputs)
    catalog = json.loads((inputs / "catalog.json").read_text())
    references = prepare.load_references(inputs / "static-latency.json")
    policy = yaml.safe_load((GYM / "configs/60traces/comparison.yaml").read_text())
    planner_configs = prepare.load_planner_configs(policy, GYM / "configs/60traces")
    autoscaler_configs = prepare.load_autoscaler_configs(
        policy, GYM / "configs/60traces"
    )
    jobs = prepare.build_jobs(
        catalog, references, policy, planner_configs, autoscaler_configs
    )
    cases = {c["case_id"]: c for c in catalog["cases"]}
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    for job in jobs:
        case = cases[job["case_id"]]
        config_path = campaign / "configs" / f"{job['id']}.yaml"
        base = yaml.safe_load(
            (GYM / "configs/60traces" / f"{job['case_id']}.yaml").read_text()
        )
        config = prepare.make_config(base, job, policy, config_path, campaign)
        config_path.parent.mkdir(exist_ok=True)
        config_path.write_text(yaml.safe_dump(config))
        job.update(
            config=str(config_path.relative_to(campaign)),
            config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        )
        if job["planner"] == "static":
            report = static_report(case, job["id"])
        else:
            # Synthetic complete campaign: reuse this case's verified workload/score
            # fields, then set the controller metadata exercised by the importer.
            report = completed_record(job["planner"], job["case_id"])[0]["report"]
            controller = config["backend"]["autoscalers"][0]
            report["match"] = {"name": job["id"], "labels": config["labels"]}
            saved = report["results"][0]
            saved.update(
                autoscaler=controller["name"], autoscaler_type=controller["type"]
            )
            saved["runtime"]["autoscaler_config"] = controller["config"]
            if job["planner"] == "knowline31b":
                saved["runtime"]["jev"] = {
                    "calls": 1,
                    "errors": 0,
                    "models": [controller["config"]["model"]],
                    "replayed_decisions": 0,
                }
        # Import fixtures carry the executed budget required by publication.
        report["results"][0].setdefault("runtime", {})["gpu_budget"] = config[
            "backend"
        ]["gpu_budget"]
        path = campaign / "results" / job["case_id"] / job["planner"] / "results.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(report))
        # The receipt of an archived session carries its resident-GPU audit
        # and names the result the audit is of.
        budget = config["backend"]["gpu_budget"]
        (path.parent / "COMPLETE.json").write_text(
            json.dumps(
                {
                    "results_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "budget_audit": {
                        "gpu_budget": budget,
                        "peak_allocated_gpus": budget,
                        "telemetry_samples": 1,
                    },
                }
            )
        )
    (campaign / "plan.json").write_text(json.dumps({"policy": policy, "jobs": jobs}))
    (campaign / "status.json").write_text(
        json.dumps({"jobs": {j["id"]: "completed" for j in jobs}})
    )
    return campaign, inputs


def test_full_campaign_round_trip_keeps_scores_and_requires_new_diagnoses(
    completed_campaign,
):
    campaign, inputs = completed_campaign
    before = make_report(inputs)
    import_campaign(campaign, inputs)
    after = make_report(inputs, include_diagnostics=False)
    assert before["experiment_setup"]["budget_mismatches"] == {}
    assert after["experiment_setup"]["budget_mismatches"] == {}
    assert after["counts"] == {"completed": 360}
    assert after["resource_policy"] == {"gpu_budget_extra_workers": 3}
    assert any(
        "plus 3 × the largest per-worker GPU cost" in line
        for line in after["methodology"]
    )
    for setup in after["experiment_setup"]["rows"].values():
        assert setup["gpu_budget"] == setup["initial_gpus"] + 3 * max(
            setup["gpus_per_worker"].values()
        )
        assert setup["headroom_gpus"] == 24
        assert "gpu_budget_multiplier" not in setup
    assert "comparison" not in after
    expected = {
        json.loads(path.read_text())["match"]["name"].removesuffix(
            "-static"
        ): json.loads(path.read_text())["results"][0]["metrics"]
        for path in (campaign / "results").glob("*/static/results.json")
    }
    assert {
        k: r["metrics"] for k, r in after["static_latency"]["rows"].items()
    } == expected
    with pytest.raises(ValueError, match="Diagnos"):
        make_report(inputs)
    assert str(campaign) not in (inputs / "results.json").read_text()
    records = json.loads((inputs / "results.json").read_text())["records"]
    static = json.loads((inputs / "static-latency.json").read_text())["records"]
    for record in records + static:
        audit = record["budget_audit"]
        assert 0 < audit["peak_allocated_gpus"] <= audit["gpu_budget"]


@pytest.mark.parametrize(
    "change,error",
    [
        ("missing", "No GPU budget audit"),
        ("resident", "GPU budget audit failed"),
        ("another_result", "differs from its completion receipt"),
        ("unnamed_result", "No GPU budget audit"),
    ],
)
def test_a_result_without_a_passing_resident_gpu_audit_is_not_imported(
    completed_campaign, change, error
):
    campaign, inputs = completed_campaign
    before = {p.name: p.read_bytes() for p in inputs.glob("*.json")}
    path = campaign / "results/D-LC-S01/keda/COMPLETE.json"
    receipt = json.loads(path.read_text())
    if change == "missing":
        path.unlink()
    elif change == "resident":
        receipt["budget_audit"]["peak_allocated_gpus"] += 1
        path.write_text(json.dumps(receipt))
    elif change == "another_result":
        # The audit of a run whose result file was replaced afterwards.
        receipt["results_sha256"] = "0" * 64
        path.write_text(json.dumps(receipt))
    else:
        del receipt["results_sha256"]
        path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match=error + ".*D-LC-S01-keda"):
        import_campaign(campaign, inputs)
    assert {p.name: p.read_bytes() for p in inputs.glob("*.json")} == before


@pytest.mark.parametrize("package", ["aisim", "aisimulate"])
def test_a_static_replay_names_its_simulator_under_either_package_name(package):
    case = json.loads((ROOT / "inputs/catalog.json").read_text())["cases"][0]
    report = static_report(case, case["case_id"] + "-static")
    report["provenance"]["packages"] = {package: "0.15.0.dev202611230000000114"}
    record = {
        "report": report,
        "source_path": "results/static/results.json",
        "source_sha256": "synthetic-static",
        "source_bytes": 1,
        "configuration": {"path": "synthetic.yaml", "sha256": "synthetic"},
    }
    entry = static_entry(record, case, static_record(case)["config"])
    row = validate_static_latency(entry, case)
    assert row["provenance"]["aisimulate_version"] == "0.15.0.dev202611230000000114"


def test_bad_executed_static_trace_leaves_all_published_inputs_unchanged(
    completed_campaign,
):
    campaign, inputs = completed_campaign
    before = {p.name: p.read_bytes() for p in inputs.glob("*.json")}
    path = next((campaign / "results").glob("*/static/results.json"))
    report = json.loads(path.read_text())
    report["results"][0]["evaluation"]["trace"]["sha256"] = "wrong-trace"
    path.write_text(json.dumps(report))
    # The receipt is of this result, so the import reaches the trace check.
    receipt_path = path.parent / "COMPLETE.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["results_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Static executed workload"):
        import_campaign(campaign, inputs)
    assert {p.name: p.read_bytes() for p in inputs.glob("*.json")} == before


@pytest.mark.parametrize("change_config", [False, True])
def test_inflated_gpu_budget_is_rejected_before_publication(
    completed_campaign, change_config
):
    campaign, inputs = completed_campaign
    before = {p.name: p.read_bytes() for p in inputs.glob("*.json")}
    path = campaign / "results/D-LC-S01/mpc/results.json"
    report = json.loads(path.read_text())
    report["results"][0]["runtime"]["gpu_budget"] = 124
    path.write_text(json.dumps(report))
    if change_config:
        config_path = campaign / "configs/D-LC-S01-mpc.yaml"
        config = yaml.safe_load(config_path.read_text())
        config["backend"]["gpu_budget"] = 124
        config_path.write_text(yaml.safe_dump(config))
        plan = json.loads((campaign / "plan.json").read_text())
        next(j for j in plan["jobs"] if j["id"] == "D-LC-S01-mpc")[
            "config_sha256"
        ] = hashlib.sha256(config_path.read_bytes()).hexdigest()
        (campaign / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="executed GPU budget must both match"):
        import_campaign(campaign, inputs)
    assert {p.name: p.read_bytes() for p in inputs.glob("*.json")} == before
