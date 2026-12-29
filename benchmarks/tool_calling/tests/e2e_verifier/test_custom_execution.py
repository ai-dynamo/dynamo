# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Custom planning, request contracts, reports, and score publication."""

import importlib
import json
import subprocess
from pathlib import Path

import pytest

from benchmarks.tool_calling import custom_runner
from benchmarks.tool_calling.e2e_verifier import cli

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]


@pytest.mark.parametrize(
    ("model", "enabled", "disabled", "record_count"),
    [
        ("meta-models/Muse-Glimmer-30B", {}, {}, 148),
        (
            "MiniMaxAI/MiniMax-M2.7",
            {"thinking": True},
            {"thinking": False},
            144,
        ),
        (
            "nvidia/GLM-5.2-NVFP4",
            {"enable_thinking": True, "thinking": True},
            {"enable_thinking": False, "thinking": False},
            144,
        ),
        (
            "zai-org/GLM-5.3-Flash",
            {"enable_thinking": True, "thinking": True, "clear_thinking": True},
            {"enable_thinking": False, "thinking": False, "clear_thinking": True},
            144,
        ),
        (
            "zai-org/GLM-4.7",
            {"enable_thinking": True, "thinking": True},
            {"enable_thinking": False, "thinking": False},
            144,
        ),
    ],
)
def test_default_custom_contract_can_publish_a_complete_score(
    tmp_path: Path,
    monkeypatch,
    model: str,
    enabled: dict[str, bool],
    disabled: dict[str, bool],
    record_count: int,
) -> None:
    custom_root = Path(__file__).resolve().parents[2] / "custom"
    monkeypatch.syspath_prepend(str(custom_root))
    report = importlib.import_module("tool_calling_static_report")
    original_run_case = report.probe.run_case

    def run_without_http(case, mode, **kwargs):
        # Keep the real pre-dispatch gates: selecting an opt-in deployment case
        # without its metadata must still prevent a final qualification score.
        if case.required_capabilities or case.required_parser_configuration:
            return original_run_case(case, mode, **kwargs)
        return {
            "timestamp": "fixture",
            "iteration": kwargs["iteration"],
            "case_id": case.case_id,
            "description": case.description,
            "mode": mode,
            "api": case.api,
            "pass": True,
            "errors": [],
            "warnings": [],
            "response": {},
        }

    def run_in_process(argv, *, timeout, log_path, env=None):
        returncode = custom_runner.main(list(argv[2:]))
        log_path.write_text("")
        return subprocess.CompletedProcess(argv, returncode, "")

    monkeypatch.setattr(report.probe, "run_case", run_without_http)
    monkeypatch.setattr(cli, "_run_command", run_in_process)
    output_dir = tmp_path / "results"

    exit_code = cli.main(
        [
            "--suite",
            "custom",
            "--base-url",
            "https://example.invalid/v1",
            "--model",
            model,
            "--runtime",
            "dynamo-vllm",
            "--request-contract-json",
            json.dumps(
                {
                    "enabled": enabled,
                    "disabled": disabled,
                    "require_reasoning_exercised": True,
                }
            ),
            "--output-dir",
            str(output_dir),
        ]
    )

    result = json.loads((output_dir / "suite-result.json").read_text())
    assert result["summary"]["score"] == 1.0
    assert exit_code == 0
    assert result["execution_status"] == "complete"
    assert result["verdict"] == "pass"
    assert result["summary"]["passed"] == record_count
    assert result["summary"]["failed"] == 0
    assert result["summary"]["completed"] == record_count
    assert result["summary"]["total"] == record_count
