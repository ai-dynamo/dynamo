# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU collection audits live session evidence without a campaign-specific wrapper."""

import hashlib
import json
import os

import export_completed
import pytest
import yaml
from build_leaderboards import KNOWLINE_SERVED_REVISION
from export_completed import export, resident_audit

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


def result_text(requests=10, revision=None):
    """A successful result; a KnowLine run labels the model revision it served."""
    value = {
        "results": [
            {
                "status": "ok",
                "runtime": {"gpu_budget": 20},
                "raw_metrics": {
                    "attempted_requests": requests,
                    "completed_requests": requests,
                },
            }
        ]
    }
    if revision is not None:
        value["match"] = {"labels": {"model_revision": revision}}
    return json.dumps(value)


def one_job_campaign(tmp_path, draining=False):
    """A campaign of one completed CPU job whose session is still on disk."""
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    job = {
        "id": "case-mpc",
        "case_id": "case",
        "planner": "mpc",
        "config": "config.yaml",
        "session": "session",
        "trace_sha256": "a" * 64,
        "resources": {"gpu_budget": 20},
    }
    config = campaign / job["config"]
    config.write_text(yaml.safe_dump({"backend": {"gpu_budget": 20}}))
    job["config_sha256"] = hashlib.sha256(config.read_bytes()).hexdigest()
    (campaign / "plan.json").write_text(json.dumps({"jobs": [job]}))
    (campaign / "status.json").write_text(
        json.dumps({"jobs": {job["id"]: "completed"}})
    )
    result = campaign / "results/case/mpc/results.json"
    result.parent.mkdir(parents=True)
    result.write_text(result_text())
    session = campaign / "session"
    session.mkdir()
    (session / "trace-report.json").write_text(
        json.dumps(
            {
                "prefill_gpus_per_worker": 4,
                "decode_gpus_per_worker": 8,
            }
        )
    )
    (session / "telemetry.jsonl").write_text(
        json.dumps(
            {
                "sampled_at_ms": 5000,
                "active_prefill_ids": ["p0"],
                "active_decode_ids": ["d0"],
                "starting_prefill_ids": ["p1"],
                "starting_decode_ids": [],
                "draining_prefill_ids": [],
                "draining_decode_ids": ["d1"] if draining else [],
            }
        )
        + "\n"
    )
    return campaign, result, session


@pytest.mark.parametrize("draining", [False, True])
def test_unarchived_completed_cpu_job_requires_resident_budget_audit(
    tmp_path, draining
):
    campaign, result, session = one_job_campaign(tmp_path, draining)
    output = tmp_path / "exports"
    if draining:
        with pytest.raises(ValueError, match="GPU budget exceeded"):
            export(campaign, output)
        assert not list(output.glob("*.json"))
    else:
        export(campaign, output)
        saved = json.loads((output / "case-mpc.json").read_text())
        assert saved["budget_audit"]["peak_allocated_gpus"] == 16
        assert saved["source_sha256"] == hashlib.sha256(result.read_bytes()).hexdigest()
    assert result.is_file() and (session / "telemetry.jsonl").is_file()
    assert [path.name for path in output.iterdir()] == (
        [] if draining else ["case-mpc.json"]
    )


def test_an_export_is_kept_only_for_the_run_that_is_on_disk(tmp_path, monkeypatch):
    campaign, result, _ = one_job_campaign(tmp_path)
    output = tmp_path / "exports"
    destination = output / "case-mpc.json"
    export(campaign, output)
    first = destination.read_bytes()

    def reduced_again(path):
        raise AssertionError("An unchanged run is not reduced again")

    with monkeypatch.context() as unchanged:
        unchanged.setattr(export_completed, "compact", reduced_again)
        export(campaign, output)
    assert destination.read_bytes() == first

    # The job ran again: its result is newer than the export and differs from it.
    result.write_text(result_text(requests=12))
    later = destination.stat().st_mtime_ns + 10**9
    os.utime(result, ns=(later, later))
    export(campaign, output)
    saved = json.loads(destination.read_text())
    assert saved["source_sha256"] == hashlib.sha256(result.read_bytes()).hexdigest()
    assert saved["report"]["results"][0]["raw_metrics"]["attempted_requests"] == 12

    # A result of the same size that was written after the export is a rerun too.
    result.write_text(result_text(requests=34))
    later = destination.stat().st_mtime_ns + 10**9
    os.utime(result, ns=(later, later))
    assert result.stat().st_size == saved["source_bytes"]
    export(campaign, output)
    assert (
        json.loads(destination.read_text())["source_sha256"]
        == hashlib.sha256(result.read_bytes()).hexdigest()
    )


def test_a_rerun_that_fails_its_audit_does_not_keep_the_earlier_export(tmp_path):
    campaign, result, session = one_job_campaign(tmp_path)
    output = tmp_path / "exports"
    export(campaign, output)
    result.write_text(result_text(requests=12))
    later = (output / "case-mpc.json").stat().st_mtime_ns + 10**9
    os.utime(result, ns=(later, later))
    sample = json.loads((session / "telemetry.jsonl").read_text())
    sample["draining_decode_ids"] = ["d1"]
    (session / "telemetry.jsonl").write_text(json.dumps(sample) + "\n")
    with pytest.raises(ValueError, match="GPU budget exceeded"):
        export(campaign, output)
    assert not (output / "case-mpc.json").exists()


def test_a_job_that_is_no_longer_completed_loses_its_export(tmp_path):
    campaign, _, _ = one_job_campaign(tmp_path)
    output = tmp_path / "exports"
    export(campaign, output)
    assert (output / "case-mpc.json").exists()
    # The job is queued again: its earlier run is not a result of this campaign.
    (campaign / "status.json").write_text(json.dumps({"jobs": {"case-mpc": "pending"}}))
    export(campaign, output)
    assert not list(output.iterdir())


def test_a_restored_result_of_the_same_size_and_an_older_time_is_exported_again(
    tmp_path,
):
    campaign, result, _ = one_job_campaign(tmp_path)
    output = tmp_path / "exports"
    destination = output / "case-mpc.json"
    export(campaign, output)
    exported = json.loads(destination.read_text())
    result.write_text(result_text(requests=34))
    earlier = destination.stat().st_mtime_ns - 10**9
    os.utime(result, ns=(earlier, earlier))
    assert result.stat().st_size == exported["source_bytes"]
    export(campaign, output)
    saved = json.loads(destination.read_text())
    assert saved["source_sha256"] == hashlib.sha256(result.read_bytes()).hexdigest()
    assert saved["source_sha256"] != exported["source_sha256"]


def knowline_campaign(tmp_path, **receipt):
    """A KnowLine campaign of one completed case, with its attempt on disk."""
    campaign, result, session = one_job_campaign(tmp_path)
    attempt = campaign / "cases/case/attempt-001"
    attempt.mkdir(parents=True)
    result = result.rename(attempt / "results.json")
    result.write_text(result_text(revision=KNOWLINE_SERVED_REVISION))
    session.rename(attempt / "session")
    (campaign / "config.yaml").rename(attempt / "config.yaml")
    (campaign / "plan.json").write_text(
        json.dumps({"cases": [{"case_id": "case", "trace_sha256": "a" * 64}]})
    )
    state = {
        "state": "completed",
        "result": str(result),
        "decision_summary": {"calls": 1, "errors": 0},
        **receipt,
    }
    (campaign / "cases/case/state.json").write_text(json.dumps(state))
    return campaign, result


PASSING = {"gpu_budget": 20, "peak_allocated_gpus": 16, "telemetry_samples": 9}


def test_a_knowline_audit_counts_only_for_the_result_it_was_made_for(tmp_path):
    campaign, result = knowline_campaign(tmp_path, budget_audit=PASSING)
    output = tmp_path / "exports"
    receipt_path = campaign / "cases/case/state.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["results_sha256"] = hashlib.sha256(result.read_bytes()).hexdigest()
    receipt_path.write_text(json.dumps(receipt))
    export(campaign, output, knowline=True)
    saved = json.loads((output / "case-knowline31b.json").read_text())
    assert saved["budget_audit"] == PASSING
    assert saved["decision_model"]["revision"] == KNOWLINE_SERVED_REVISION
    # Another successful replay replaces the file: the receipt is not about it.
    result.write_text(result_text(requests=12, revision=KNOWLINE_SERVED_REVISION))
    later = (output / "case-knowline31b.json").stat().st_mtime_ns + 10**9
    os.utime(result, ns=(later, later))
    with pytest.raises(ValueError, match="differs from its completion receipt"):
        export(campaign, output, knowline=True)
    assert not list(output.iterdir())


def test_a_knowline_receipt_that_names_no_result_is_audited_from_its_session(
    tmp_path,
):
    # A receipt written before receipts named their result.
    campaign, result = knowline_campaign(
        tmp_path, budget_audit={**PASSING, "peak_allocated_gpus": 4}
    )
    output = tmp_path / "exports"
    export(campaign, output, knowline=True)
    saved = json.loads((output / "case-knowline31b.json").read_text())
    # From the telemetry of the attempt: one prefill, one starting, one decode.
    assert saved["budget_audit"]["peak_allocated_gpus"] == 16
    assert saved["source_sha256"] == hashlib.sha256(result.read_bytes()).hexdigest()


def test_an_archived_run_keeps_its_export(tmp_path):
    campaign, result, _ = one_job_campaign(tmp_path)
    output = tmp_path / "exports"
    export(campaign, output)
    first = (output / "case-mpc.json").read_bytes()
    result.unlink()
    export(campaign, output)
    assert (output / "case-mpc.json").read_bytes() == first


@pytest.mark.parametrize(
    "audit",
    [
        None,
        {"gpu_budget": 20, "peak_allocated_gpus": 24, "telemetry_samples": 9},
        {"gpu_budget": 28, "peak_allocated_gpus": 16, "telemetry_samples": 9},
        {"gpu_budget": 20, "peak_allocated_gpus": 16, "telemetry_samples": 0},
    ],
)
def test_a_receipt_must_carry_a_passing_audit_of_the_same_budget(audit):
    receipt = {"results_sha256": "f" * 64}
    if audit is not None:
        receipt["budget_audit"] = audit
    with pytest.raises(ValueError, match="GPU budget audit failed: case-mpc"):
        resident_audit(receipt, None, 20, "case-mpc", "f" * 64)


def test_a_receipt_counts_only_for_the_result_it_names(tmp_path):
    receipt = {"budget_audit": PASSING, "results_sha256": "f" * 64}
    assert resident_audit(receipt, None, 20, "case-mpc", "f" * 64) == PASSING
    with pytest.raises(ValueError, match="differs from its completion receipt"):
        resident_audit(receipt, None, 20, "case-mpc", "0" * 64)
    # A receipt that names no result says nothing about the one on disk.
    for session in (None, tmp_path / "archived"):
        with pytest.raises(ValueError, match="No GPU budget audit.*case-mpc"):
            resident_audit({"budget_audit": PASSING}, session, 20, "case-mpc", "f" * 64)


def test_a_run_without_receipt_or_session_has_no_audit(tmp_path):
    for session in (None, tmp_path / "archived"):
        with pytest.raises(ValueError, match="No GPU budget audit.*case-mpc"):
            resident_audit(None, session, 20, "case-mpc", "f" * 64)
