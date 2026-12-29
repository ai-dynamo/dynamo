# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualification thinking controls come only from the model profiles."""

import json
import re

import pytest

from benchmarks.tool_calling.custom.model_profiles import (
    model_case_profile,
    model_profile,
)
from benchmarks.tool_calling.e2e_verifier.cli import _check_contract_controls, main

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]

# Requests the E2E nightly sends for models whose templates need more than
# `thinking`. A standalone run must send the same controls from the profile alone.
NIGHTLY_CONTROLS = {
    "nvidia/MiniMax-M3-NVFP4": (
        {"thinking": True, "thinking_mode": "enabled"},
        {"thinking": False, "thinking_mode": "disabled"},
    ),
    "google/gemma-4-31B-it": (
        {"enable_thinking": True, "thinking": True},
        {"enable_thinking": False, "thinking": False},
    ),
    "nvidia/GLM-5.2-NVFP4": (
        {"enable_thinking": True, "thinking": True},
        {"enable_thinking": False, "thinking": False},
    ),
    "zai-org/GLM-5.3-Flash": (
        {"clear_thinking": True, "enable_thinking": True, "thinking": True},
        {"clear_thinking": True, "enable_thinking": False, "thinking": False},
    ),
    "Qwen/Qwen3.5-0.8B": (
        {"enable_thinking": True, "thinking": True},
        {"enable_thinking": False, "thinking": False},
    ),
}


def _dry_run(tmp_path, model: str, contract: dict) -> int:
    return main(
        [
            "--suite",
            "custom",
            "--dry-run",
            "--model",
            model,
            "--runtime",
            "dynamo-vllm",
            "--base-url",
            "https://example.invalid/v1",
            "--output-dir",
            str(tmp_path),
            "--request-contract-json",
            json.dumps(contract),
        ]
    )


@pytest.mark.parametrize("model", sorted(NIGHTLY_CONTROLS))
def test_profiles_carry_the_nightly_thinking_controls(model):
    enabled, disabled = NIGHTLY_CONTROLS[model]
    profile = model_case_profile(model)
    settings = model_profile(profile)

    assert settings.enabled_request["chat_template_kwargs"] == enabled
    assert settings.disabled_request["chat_template_kwargs"] == disabled
    _check_contract_controls(
        json.dumps({"enabled": enabled, "disabled": disabled}), profile
    )


@pytest.mark.parametrize(
    ("profile", "contract"),
    [
        ("generic", {}),
        ("generic", {"enabled": {}, "disabled": {}}),
        ("glm5", {"enabled": {"thinking": True}, "disabled": {"thinking": False}}),
        ("gpt_oss", {"enabled": {}, "disabled": {}, "capabilities": ["vision"]}),
        ("muse_glimmer", {"enabled": {}, "require_reasoning_exercised": True}),
    ],
)
def test_contract_may_omit_or_repeat_profile_controls(profile, contract):
    _check_contract_controls(json.dumps(contract), profile)


@pytest.mark.parametrize(
    ("profile", "contract", "keys"),
    [
        ("generic", {"enabled": {"enable_thinking": True}}, ["enable_thinking"]),
        ("minimax_m3", {"disabled": {"thinking_mode": "auto"}}, ["thinking_mode"]),
        ("glm5", {"disabled": {"clear_thinking": True}}, ["clear_thinking"]),
        ("kimi_k3", {"enabled": {"thinking": 1}}, ["thinking"]),
        ("gpt_oss", {"enabled": {"thinking": True}}, ["thinking"]),
        ("muse_glimmer", {"disabled": {"thinking": False}}, ["thinking"]),
    ],
)
def test_contract_cannot_add_or_change_thinking_controls(profile, contract, keys):
    with pytest.raises(
        ValueError,
        match=re.escape(f"controls {keys} differ from model profile {profile}"),
    ):
        _check_contract_controls(json.dumps(contract), profile)


def test_qualification_rejects_unlisted_controls_before_planning(tmp_path, capsys):
    status = _dry_run(
        tmp_path,
        "nvidia/MiniMax-M3-NVFP4",
        {"disabled": {"thinking": False, "thinking_mode": "off"}},
    )

    assert status == 2
    assert "['thinking_mode'] differ from model profile minimax_m3" in (
        capsys.readouterr().err
    )
    assert not (tmp_path / "suite-result.json").exists()
    assert not (tmp_path / "custom-case-ids.json").exists()


@pytest.mark.parametrize("field", ("enabled", "disabled"))
@pytest.mark.parametrize("value", (None, False, 0, "", []))
@pytest.mark.parametrize("dry_run", (False, True))
def test_qualification_rejects_malformed_controls_before_execution(
    tmp_path, monkeypatch, capsys, field, value, dry_run
):
    def unexpected_execution(*_args, **_kwargs):
        pytest.fail("malformed controls must be rejected before launching the suite")

    monkeypatch.setattr(
        "benchmarks.tool_calling.e2e_verifier.cli._run_command", unexpected_execution
    )
    output_dir = tmp_path / "results"
    status = main(
        [
            "--suite",
            "custom",
            "--model",
            "google/gemma-4-31B-it",
            "--runtime",
            "dynamo-vllm",
            "--base-url",
            "https://example.invalid/v1",
            "--output-dir",
            str(output_dir),
            "--request-contract-json",
            json.dumps({field: value}),
            *(["--dry-run"] if dry_run else []),
        ]
    )

    assert status == 2
    assert f"request contract {field} controls must be an object" in (
        capsys.readouterr().err
    )
    assert not (output_dir / "suite-result.json").exists()
    assert not (output_dir / "custom-case-ids.json").exists()


def test_nightly_shaped_contract_plans_unchanged(tmp_path):
    enabled, disabled = NIGHTLY_CONTROLS["zai-org/GLM-5.3-Flash"]
    status = _dry_run(
        tmp_path,
        "zai-org/GLM-5.3-Flash",
        {
            "enabled": enabled,
            "disabled": disabled,
            "require_reasoning_exercised": True,
        },
    )

    result = json.loads((tmp_path / "suite-result.json").read_text())
    assert status == 0
    assert result["execution_status"] == "planned"
    assert result["coverage"]["resolved_case_profile"] == "glm53"
