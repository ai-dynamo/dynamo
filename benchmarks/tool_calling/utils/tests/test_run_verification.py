# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.tool_calling.utils import run_verification as report

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]

VERIFIER_COMMIT = "a" * 40
MODEL = "example/model"
RUNTIME = "dynamo-vllm"
DEPLOYMENT = "candidate image digest; parser commit; checkpoint revision"


def _result(suite: str, state: str = "complete") -> dict:
    total, passed = (144, 129) if suite == "custom" else (50, 38)
    return {
        "suite": suite,
        "model": MODEL,
        "runtime": RUNTIME,
        "profile": "qualification",
        "execution_status": state,
        "verdict": "fail" if suite == "custom" else "inconclusive",
        "summary": {
            "completed": total,
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "score": passed / total,
            "failure_categories": (
                {"dynamo_api": 7, "infrastructure": 2, "model_quality": 6}
                if suite == "custom"
                else {}
            ),
        },
        "coverage": {
            "resolved_case_profile": "generic",
            "applied_capabilities": [],
            "resolved_case_count": 72 if suite == "custom" else 50,
            "generic_record_count": 144 if suite == "custom" else 0,
            "model_specific_record_count": 0,
            "complete_profile_record_count": 0,
            "capability_record_count": 0,
            "modes": ["nonstream", "stream"],
        },
        "provenance": {"selection_hash": f"{suite}-selection"},
        "error": None,
    }


def _arguments(output_dir: Path) -> list[str]:
    return [
        "--base-url",
        "https://example.invalid/v1",
        "--model",
        MODEL,
        "--runtime",
        RUNTIME,
        "--deployment",
        DEPLOYMENT,
        "--output-dir",
        str(output_dir),
    ]


@pytest.fixture
def fake_suites(monkeypatch):
    """Replace only external process calls; retain real reporting and packaging."""

    def install(payloads: dict, returncodes: dict | None = None) -> list[str]:
        calls = []
        codes = returncodes or {}

        def fake_run(command, **kwargs):
            suite = command[command.index("--suite") + 1]
            calls.append(suite)
            directory = Path(command[command.index("--output-dir") + 1])
            directory.mkdir(parents=True, exist_ok=True)
            payload = payloads[suite]
            if payload is not None:
                (directory / "suite-result.json").write_text(json.dumps(payload))
                if suite == "custom":
                    site = directory / "site/models/qualification"
                    (site / "artifacts").mkdir(parents=True)
                    (site / "index.html").write_text(
                        '<a href="artifacts/results.public.jsonl">Records</a>'
                    )
                    (site / "artifacts/results.public.jsonl").write_text("{}\n")
            kwargs["stdout"].write(f"{suite} process output\n")
            return SimpleNamespace(returncode=codes.get(suite, 0))

        monkeypatch.setattr(report.subprocess, "run", fake_run)
        monkeypatch.setattr(
            report.subprocess,
            "check_output",
            lambda *args, **kwargs: VERIFIER_COMMIT + "\n",
        )
        return calls

    return install


@pytest.mark.parametrize("include_metadata", [True, False])
def test_complete_execution_retains_failure_verdict_and_shareable_evidence(
    tmp_path, fake_suites, include_metadata
):
    output = tmp_path / "verification"
    calls = fake_suites({"custom": _result("custom"), "bfcl": _result("bfcl")})

    arguments = _arguments(output)
    if not include_metadata:
        position = arguments.index("--deployment")
        del arguments[position : position + 2]
    assert report.main(arguments) == 0
    assert calls == ["custom", "bfcl"]
    context = json.loads((output / "run-context.json").read_text())
    assert context["verifier_commit"] == VERIFIER_COMMIT
    assert context["deployment"] == (DEPLOYMENT if include_metadata else "not recorded")
    assert context["request_contract"] == {}
    summary = (output / "pr-summary.md").read_text()
    assert "89.58%" in summary
    assert "76.00%" in summary
    assert "| fail |" in summary
    assert "generic" in summary

    with tarfile.open(str(output) + ".tar.gz") as archive:
        names = archive.getnames()
        for suffix in (
            "run-context.json",
            "pr-summary.md",
            "custom/suite-result.json",
            "bfcl/suite-result.json",
            "custom/site/models/qualification/index.html",
            "custom/site/models/qualification/artifacts/results.public.jsonl",
        ):
            assert any(name == suffix or name.endswith("/" + suffix) for name in names)
        html = next(name for name in names if name.endswith("/index.html"))
        with archive.extractfile(html) as handle:
            assert b"artifacts/results.public.jsonl" in handle.read()


def test_bfcl_still_runs_when_custom_fails_before_writing_a_result(
    tmp_path, fake_suites
):
    output = tmp_path / "verification"
    calls = fake_suites({"custom": None, "bfcl": _result("bfcl")}, {"custom": 2})

    assert report.main(_arguments(output)) == 2
    assert calls == ["custom", "bfcl"]
    summary = (output / "pr-summary.md").read_text()
    assert "result unavailable" in summary
    assert "89.58%" not in summary
    assert "76.00%" in summary


@pytest.mark.parametrize("state", ["incomplete", "planned"])
def test_partial_or_planned_results_have_no_final_custom_score(
    tmp_path, fake_suites, state
):
    output = tmp_path / "verification"
    custom = _result("custom", state)
    custom["summary"].update(completed=10, passed=5, failed=5, score=0.5)
    custom["verdict"] = "inconclusive"
    bfcl = _result("bfcl", "planned" if state == "planned" else "complete")
    fake_suites({"custom": custom, "bfcl": bfcl})
    arguments = _arguments(output)
    if state == "planned":
        arguments.append("--dry-run")

    assert report.main(arguments) == (0 if state == "planned" else 2)
    summary = (output / "pr-summary.md").read_text()
    custom_row = next(
        line for line in summary.splitlines() if line.lower().startswith("| custom |")
    )
    assert state in custom_row
    assert "%" not in custom_row
    if state == "planned":
        assert "76.00%" not in summary


def test_existing_output_cannot_be_reused_for_a_different_run(tmp_path, fake_suites):
    output = tmp_path / "verification"
    output.mkdir()
    previous = output / "suite-result.json"
    previous.write_text("previous result")
    calls = fake_suites({"custom": _result("custom"), "bfcl": _result("bfcl")})

    assert report.main(_arguments(output)) == 2
    assert calls == []
    assert previous.read_text() == "previous result"


def test_result_identity_must_match_the_recorded_candidate(tmp_path):
    path = tmp_path / "suite-result.json"
    result = _result("bfcl")
    result["model"] = "example/different-model"
    path.write_text(json.dumps(result))
    context = report.RunContext(
        base_url="https://example.invalid/v1",
        model=MODEL,
        runtime=RUNTIME,
        deployment=DEPLOYMENT,
        request_contract={},
        verifier_commit=VERIFIER_COMMIT,
    )

    with pytest.raises(ValueError, match="model|match|candidate"):
        report.read_result(path, "bfcl", context)
