# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model settings adapt requests while every family shares its scenarios."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2] / "custom"
sys.path.insert(0, str(ROOT))

import model_profiles  # noqa: E402
import tool_calling_probe as probe  # noqa: E402
import tool_calling_static_report as static_report  # noqa: E402

from benchmarks.tool_calling import custom_runner  # noqa: E402

MODEL_NAMES = {
    "generic": "unknown/model",
    "deepseek_v4": "deepseek-ai/DeepSeek-V4-Flash",
    "gemma4": "google/gemma-4-31b-it",
    "qwen3_coder": "Qwen/Qwen3.6-35B-A3B",
    "qwen3_coder_xml": "Qwen/Qwen3.6-27B",
    "qwen3_5": "Qwen/Qwen3.5-0.8B",
    "glm5": "zai-org/GLM-5.2-NVFP4",
    "glm47": "zai-org/GLM-4.7",
    "minimax_m2": "MiniMaxAI/MiniMax-M2.7",
    "minimax_m3": "nvidia/MiniMax-M3-NVFP4",
    "gpt_oss": "openai/gpt-oss-120b",
    "kimi_k2": "nvidia/Kimi-K2.6-NVFP4",
    "kimi_k3": "moonshotai/Kimi-K3",
    "muse_glimmer": "meta-models/Muse-Glimmer-30B",
}
TEMPLATE_DEFAULT_PROFILES = ("muse_glimmer",)
SWITCHABLE_CONTROL_PROFILES = ("generic", "qwen3_coder_xml")
MARKER_HISTORY_PROFILES = ("muse_glimmer", "qwen3_coder_xml")


def shared_cases(profile: str) -> tuple[probe.Case, ...]:
    path = ROOT.parent / "e2e_verifier" / "profiles.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    case_ids = config["profiles"]["qualification"]["custom"]["generic_cases"]
    return probe.select_cases(probe.build_cases(profile), ",".join(case_ids))


def test_every_family_has_explicit_settings_aliases_and_cli_profile() -> None:
    settings = model_profiles.load_model_profiles()

    assert set(settings) == set(MODEL_NAMES) == set(model_profiles.CASE_PROFILES)
    assert probe.INLINE_CASE_PROFILES == model_profiles.CASE_PROFILES
    for profile, model in MODEL_NAMES.items():
        assert probe.model_case_profile(model) == profile
        args = static_report.build_parser().parse_args(
            ["--model", model, "--case-profile", profile]
        )
        assert args.case_profile == profile
        assert len(shared_cases(profile)) == 72


def test_model_settings_are_independent_between_requests() -> None:
    original = model_profiles.model_profile("generic")
    modified = model_profiles.model_profile("generic")
    modified.enabled_request["chat_template_kwargs"]["thinking"] = False

    assert model_profiles.model_profile("generic") == original
    assert model_profiles.model_profile("muse_glimmer").temperature == 1.0
    assert all(
        model_profiles.model_profile(profile).temperature is None
        for profile in MODEL_NAMES
        if profile != "muse_glimmer"
    )


def test_known_dashboard_models_resolve_to_explicit_families() -> None:
    models = {
        model: profile
        for profile, model in MODEL_NAMES.items()
        if profile not in ("generic", "glm47")
    }
    models.update(
        {
            "zai-org/GLM-5.3-Flash": "glm5",
            "deepseek-ai/DeepSeek-V4.1-Flash-1214": "deepseek_v4",
            "deepseek-ai/DeepSeek-V4-Pro": "deepseek_v4",
        }
    )

    assert len(models) == 15
    for model, profile in models.items():
        assert probe.model_case_profile(model) == profile != "generic"
    assert probe.model_case_profile("Qwen/Qwen3-5-0.8B") == "qwen3_5"


def test_default_request_controls_are_independent_between_cases() -> None:
    cases = [
        case
        for case in probe.build_cases("generic")
        if (case.request_overrides or {})
        .get("chat_template_kwargs", {})
        .get("thinking")
        is True
    ]
    cases[0].request_overrides["chat_template_kwargs"]["thinking"] = False

    assert cases[1].request_overrides["chat_template_kwargs"]["thinking"] is True
    rebuilt = next(
        case
        for case in probe.build_cases("generic")
        if case.case_id == cases[0].case_id
    )
    assert rebuilt.request_overrides["chat_template_kwargs"]["thinking"] is True


@pytest.mark.parametrize(
    "invalid",
    ("unsupported_version", "missing_family_settings", "temperature_over_two"),
)
def test_invalid_model_settings_fail_before_running_cases(
    tmp_path: Path, invalid: str
) -> None:
    config = json.loads(model_profiles.MODEL_PROFILE_PATH.read_text(encoding="utf-8"))
    if invalid == "unsupported_version":
        config["schema_version"] = 2
    elif invalid == "missing_family_settings":
        del config["profiles"]["generic"]["enabled_request"]
    else:
        config["profiles"]["generic"]["temperature"] = 2.1
    path = tmp_path / "model_profiles.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError):
        model_profiles.load_model_profiles(path)


def test_runner_accepts_older_external_probes_without_model_settings(
    tmp_path: Path, monkeypatch
) -> None:
    custom_root = tmp_path / "older_custom"
    custom_root.mkdir()
    (custom_root / "tool_calling_static_report.py").touch()
    case = probe.Case(case_id="legacy", description="external probe", messages=())

    def original_builder(_profile):
        return (case,)

    legacy_probe = SimpleNamespace(
        build_cases=original_builder,
        validate_result=lambda _case, _result: ([], []),
    )
    observed = []

    def capture_cases() -> int:
        observed.extend(legacy_probe.build_cases("legacy_family"))
        return 0

    report = SimpleNamespace(probe=legacy_probe, main=capture_cases)
    monkeypatch.setattr(
        custom_runner,
        "importlib",
        SimpleNamespace(import_module=lambda _name: report),
    )

    assert (
        custom_runner.main(
            [
                "--custom-root",
                str(custom_root),
                "--request-contract-json",
                '{"enabled":{"enable_thinking":true}}',
            ]
        )
        == 0
    )
    assert observed[0].request_overrides["chat_template_kwargs"] == {
        "enable_thinking": True
    }
    assert legacy_probe.build_cases is original_builder


def test_runner_respects_family_controls_and_keeps_other_contract_fields(
    monkeypatch,
) -> None:
    observed: dict[str, tuple[probe.Case, ...]] = {}

    def capture_cases() -> int:
        for profile in (
            *TEMPLATE_DEFAULT_PROFILES,
            "gpt_oss",
            *SWITCHABLE_CONTROL_PROFILES,
        ):
            observed[profile] = static_report.probe.build_cases(profile)
        return 0

    contract = {
        "enabled": {"enable_thinking": True, "preserve_thinking": True},
        "disabled": {"enable_thinking": False, "preserve_thinking": False},
        "capabilities": ["vision"],
        "provenance": {"dynamo_sha": "dynamo-build"},
        "parser_configuration": {"chat_processor": "dynamo"},
        "schema_mode": "strict",
    }
    monkeypatch.setattr(static_report, "main", capture_cases)
    monkeypatch.setattr(
        custom_runner,
        "importlib",
        SimpleNamespace(import_module=lambda _name: static_report),
    )

    assert (
        custom_runner.main(
            [
                "--custom-root",
                str(ROOT),
                "--request-contract-json",
                json.dumps(contract),
            ]
        )
        == 0
    )

    for cases in observed.values():
        for case in cases:
            assert case.available_capabilities == ("vision",)
            assert case.runtime_provenance == {
                "dynamo_sha": "dynamo-build",
                "parser_configuration": {"chat_processor": "dynamo"},
            }
            assert case.schema_mode == "strict"

    for profile in (*TEMPLATE_DEFAULT_PROFILES, "gpt_oss"):
        for case in observed[profile]:
            kwargs = (case.request_overrides or {}).get("chat_template_kwargs", {})
            assert not kwargs, (profile, case.case_id, kwargs)

    for profile in SWITCHABLE_CONTROL_PROFILES:
        enabled = next(
            case
            for case in observed[profile]
            if case.case_id == "customer_required_forces_weather"
        )
        disabled = next(
            case
            for case in observed[profile]
            if case.case_id == "customer_required_forces_weather_thinking_disabled"
        )
        for key in ("enable_thinking", "preserve_thinking"):
            assert enabled.request_overrides["chat_template_kwargs"][key] is True
            assert disabled.request_overrides["chat_template_kwargs"][key] is False


@pytest.mark.parametrize("profile", TEMPLATE_DEFAULT_PROFILES)
@pytest.mark.parametrize("stream", (False, True))
def test_always_on_models_keep_shared_request_fields_without_thinking_controls(
    profile: str, stream: bool
) -> None:
    for case in shared_cases(profile):
        payload = probe.build_payload(
            case,
            model=MODEL_NAMES[profile],
            stream=stream,
            temperature=0.0,
            default_max_tokens=4096,
        )
        assert "chat_template_kwargs" not in payload, case.case_id
        assert "reasoning_effort" not in payload, case.case_id
        if case.case_id == "required_max_completion_tokens_alias_truncates":
            assert "max_tokens" not in payload
            assert payload["max_completion_tokens"] == 24


@pytest.mark.parametrize("stream", (False, True))
def test_qwen_xml_shared_cases_use_switchable_reasoning_controls(stream: bool) -> None:
    cases = {case.case_id: case for case in shared_cases("qwen3_coder_xml")}
    for case_id, expected in (
        ("customer_required_forces_weather", True),
        ("customer_required_forces_weather_thinking_disabled", False),
        ("required_max_completion_tokens_alias_truncates", False),
    ):
        case = cases[case_id]
        payload = probe.build_payload(
            case,
            model=MODEL_NAMES["qwen3_coder_xml"],
            stream=stream,
            temperature=0.0,
            default_max_tokens=4096,
        )
        assert payload["chat_template_kwargs"] == {
            "enable_thinking": expected,
            "thinking": expected,
        }
        assert case.expect_reasoning is expected
        if case_id == "required_max_completion_tokens_alias_truncates":
            assert "max_tokens" not in payload
            assert payload["max_completion_tokens"] == 24


@pytest.mark.parametrize(
    "case_id",
    (
        "customer_truncated_tool_markup_hidden",
        "required_truncated_call_reports_length",
        "required_max_completion_tokens_alias_truncates",
    ),
)
def test_qwen_xml_tool_truncation_rejects_reasoning_only_output(case_id: str) -> None:
    case = next(
        case for case in shared_cases("qwen3_coder_xml") if case.case_id == case_id
    )
    result = probe.ChatResult(
        reasoning_content="The budget expired before a tool call.",
        finish_reason="length",
    )

    errors, _ = probe.validate_result(case, result)

    assert "unexpected_reasoning_content" in {error["kind"] for error in errors}


@pytest.mark.parametrize("profile", MARKER_HISTORY_PROFILES)
@pytest.mark.parametrize("field", ("content", "reasoning_content"))
def test_model_reserved_markers_are_rejected_in_both_output_channels(
    profile: str, field: str
) -> None:
    case = next(
        case for case in shared_cases(profile) if case.case_id == "plain_no_tools"
    )
    markers = model_profiles.model_profile(profile).forbidden_output_fragments
    assert markers
    assert set(markers) <= set(case.forbidden_output_fragments)

    for marker in markers:
        values = {"content": "A visible answer.", field: marker}
        result = probe.ChatResult(finish_reason="stop", **values)
        errors, _ = probe.validate_result(case, result)
        kinds = {error["kind"] for error in errors}
        expected = (
            "reserved_marker_leaked_to_content"
            if field == "content"
            else "reserved_marker_leaked_to_reasoning"
        )
        assert expected in kinds, (profile, marker, errors)


def test_muse_marker_settings_cover_recipient_framing_and_atem() -> None:
    forbidden = set(
        model_profiles.model_profile("muse_glimmer").forbidden_output_fragments
    )
    assert {"<|message|>", "<|start|>", "<|eom|>", "<|eot|>", "to=self"} <= forbidden
    assert {"<atem:invoke", "</atem:invoke>", "<atem:parameter"} <= forbidden
    for name in ("meta-models/Muse-Glimmer-30B", "Muse-Spark", "muse_glimmer", "muse"):
        assert probe.model_case_profile(name) == "muse_glimmer"


@pytest.mark.parametrize("profile", MARKER_HISTORY_PROFILES)
def test_shared_agent_case_forwards_reasoning_and_tool_result_history(
    profile: str, monkeypatch
) -> None:
    case = next(
        case
        for case in shared_cases(profile)
        if case.case_id == "agent_weather_then_final_answer"
    )
    call = {
        "id": "call_weather",
        "type": "function",
        "function": {
            "name": "get_weather",
            "arguments": json.dumps({"location": "London", "unit": "celsius"}),
        },
    }
    results = iter(
        (
            probe.ChatResult(
                finish_reason="tool_calls",
                reasoning_content="Use the weather tool for London.",
                tool_calls=[call],
            ),
            probe.ChatResult(
                finish_reason="stop",
                content="London is 15 degrees celsius and cloudy.",
                reasoning_content="The tool result supplies the answer.",
            ),
        )
    )
    requests: list[list[dict]] = []

    def request_chat(_case, _mode, *, messages, **_kwargs):
        requests.append(copy.deepcopy(messages))
        return next(results), {"messages": messages}

    monkeypatch.setattr(probe, "request_chat", request_chat)
    record = probe.run_agent_case(
        case,
        "nonstream",
        iteration=1,
        url="http://unused/v1/chat/completions",
        api_key=None,
        model=MODEL_NAMES[profile],
        temperature=0.0,
        max_tokens=4096,
        timeout=1.0,
        extra_headers={},
        raw_chars=4096,
        record_success_raw=False,
    )

    assert record["pass"] is True, record["errors"]
    assert len(requests) == 2
    assert requests[1][-2] == {
        "role": "assistant",
        "content": None,
        "reasoning_content": "Use the weather tool for London.",
        "tool_calls": [call],
    }
    assert requests[1][-1]["tool_call_id"] == call["id"]
    assert json.loads(requests[1][-1]["content"])["temperature"] == 15
