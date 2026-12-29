# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.tool_calling.e2e_verifier.cli import (
    DEFAULT_PROFILES,
    _bfcl_cases,
    _bfcl_counts,
    _contract_capabilities,
    _custom_selection,
    _custom_verdict,
    _profile,
    _run_bfcl,
    _run_custom,
    main,
)


def test_qualification_profile_has_bounded_stratified_coverage() -> None:
    profile, profile_hash = _profile(DEFAULT_PROFILES, "qualification")

    bfcl_cases = _bfcl_cases(profile["bfcl"])
    assert sum(len(case_ids) for case_ids in bfcl_cases.values()) == 50
    assert set(bfcl_cases) == {
        "simple",
        "multiple",
        "parallel",
        "parallel_multiple",
        "irrelevance",
        "multi_turn_base",
        "multi_turn_miss_func",
        "multi_turn_miss_param",
    }
    assert sum(len(values) for values in profile["tau2"]["tasks"].values()) == 9
    assert set(profile["tau2"]["tasks"]) == {"airline", "retail", "telecom"}
    assert profile["custom"]["case_profile"] == "auto"
    custom_selection, selection_hash = _custom_selection(
        profile["custom"], "google/gemma-4-31B-it"
    )
    assert len(custom_selection["case_ids"]) == 72
    assert len(custom_selection["case_groups"]["generic"]) == 72
    assert custom_selection["case_groups"]["model_specific"] == []
    assert (
        sum(case_id.startswith("customer_") for case_id in custom_selection["case_ids"])
        == 8
    )
    assert "customer_truncated_tool_markup_hidden" in custom_selection["case_ids"]
    assert custom_selection["record_count"] == 144
    assert "exclude_cases" not in profile["custom"]
    assert profile["custom"]["modes"] == ["nonstream", "stream"]
    assert profile["custom"]["concurrency"] == 8
    assert len(selection_hash) == 64
    assert len(profile_hash) == 64


def test_all_public_profiles_resolve_to_the_same_qualification_budget() -> None:
    qualification, _ = _profile(DEFAULT_PROFILES, "qualification")

    for name in ("manual", "pr", "nightly"):
        selected, _ = _profile(DEFAULT_PROFILES, name)
        assert selected == qualification


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("generic_cases", ["only-one"], "exactly 72 generic case IDs"),
        ("modes", ["nonstream"], "modes must be nonstream,stream"),
        ("iterations", 2, "exactly 1 iteration"),
        (
            "complete_case_profiles",
            ["muse_glimmer"],
            "remove complete_case_profiles",
        ),
    ],
)
def test_custom_qualification_budget_is_a_runtime_contract(
    field: str, value, message: str
) -> None:
    profile, _ = _profile(DEFAULT_PROFILES, "qualification")
    config = {**profile["custom"], field: value}

    with pytest.raises(ValueError, match=message):
        _custom_selection(config, "google/gemma-4-31B-it")


def test_custom_selection_appends_matching_model_specific_cases() -> None:
    profile, _ = _profile(DEFAULT_PROFILES, "qualification")

    selection, selection_hash = _custom_selection(
        profile["custom"], "moonshotai/Kimi-K2.6"
    )

    assert selection["resolved_case_profile"] == "kimi_k2"
    assert len(selection["case_groups"]["generic"]) == 72
    assert selection["case_groups"]["model_specific"] == [
        "customer_kimi_consume_prior_tool_result",
        "customer_kimi_parallel_weather_final_answer",
    ]
    assert selection["generic_record_count"] == 144
    assert selection["model_specific_record_count"] == 4
    assert selection["record_count"] == 148
    assert len(selection_hash) == 64


@pytest.mark.parametrize(
    ("model", "case_profile", "family_case_count", "temperature"),
    [
        ("example/model", "generic", 0, 0.0),
        ("deepseek-ai/DeepSeek-V4-Flash", "deepseek_v4", 0, 0.0),
        ("google/gemma-4-31B-it", "gemma4", 0, 0.0),
        ("Qwen/Qwen3.6-35B-A3B", "qwen3_coder", 2, 0.0),
        ("Qwen/Qwen3.6-27B", "qwen3_coder_xml", 2, 0.0),
        ("Qwen/Qwen3.5-0.8B", "qwen3_5", 0, 0.0),
        ("z-ai/GLM-5.3-Flash", "glm53", 0, 0.0),
        ("z-ai/GLM-4.7", "glm47", 0, 0.0),
        ("MiniMaxAI/MiniMax-M2.7", "minimax_m2", 0, 0.0),
        ("nvidia/MiniMax-M3-NVFP4", "minimax_m3", 0, 0.0),
        ("openai/gpt-oss-120b", "gpt_oss", 0, 0.0),
        ("moonshotai/Kimi-K2.6", "kimi_k2", 2, 0.0),
        ("moonshotai/Kimi-K3", "kimi_k3", 0, 0.0),
        ("meta-models/Muse-Glimmer-30B", "muse_glimmer", 2, 1.0),
    ],
)
def test_all_model_families_share_generic_cases_and_bounded_regressions(
    model: str, case_profile: str, family_case_count: int, temperature: float
) -> None:
    profile, _ = _profile(DEFAULT_PROFILES, "qualification")
    custom = profile["custom"]
    selection, selection_hash = _custom_selection(custom, model)

    assert selection["resolved_case_profile"] == case_profile
    assert selection["case_groups"]["generic"] == sorted(custom["generic_cases"])
    assert selection["generic_case_count"] == 72
    assert selection["generic_record_count"] == 144
    assert selection["model_specific_case_count"] == family_case_count
    assert selection["model_specific_record_count"] == family_case_count * 2
    assert selection["case_groups"]["complete_profile"] == []
    assert selection["complete_profile_case_count"] == 0
    assert selection["complete_profile_record_count"] == 0
    assert len(selection["case_ids"]) == 72 + family_case_count
    assert selection["record_count"] == (72 + family_case_count) * 2
    assert selection["temperature"] == temperature
    assert len(selection_hash) == 64


@pytest.mark.parametrize("dry_run", [False, True])
def test_custom_exclusions_are_rejected_before_execution(
    tmp_path: Path, monkeypatch, capsys, dry_run: bool
) -> None:
    profiles = json.loads(DEFAULT_PROFILES.read_text())
    profiles["profiles"]["qualification"]["custom"]["exclude_cases"] = [
        "plain_no_tools"
    ]
    profiles_path = tmp_path / "profiles.json"
    profiles_path.write_text(json.dumps(profiles))
    output_dir = tmp_path / "results"

    def unexpected_execution(*_args, **_kwargs):
        pytest.fail("an unsupported exclusion must fail before launching the suite")

    monkeypatch.setattr(
        "benchmarks.tool_calling.e2e_verifier.cli._run_command", unexpected_execution
    )

    exit_code = main(
        [
            "--suite",
            "custom",
            "--profiles",
            str(profiles_path),
            "--base-url",
            "https://example.invalid/v1",
            "--model",
            "google/gemma-4-31B-it",
            "--runtime",
            "dynamo-vllm",
            "--output-dir",
            str(output_dir),
            *(["--dry-run"] if dry_run else []),
        ]
    )

    assert exit_code == 2
    assert "does not support exclude_cases" in capsys.readouterr().err
    assert not (output_dir / "suite-result.json").exists()


@pytest.mark.parametrize(
    ("model", "overrides", "temperature"),
    [
        ("google/gemma-4-31B-it", {}, 0.25),
        ("meta-models/Muse-Glimmer-30B", {}, 1.0),
        ("meta-models/Muse-Glimmer-30B", {"muse_glimmer": 0.75}, 0.75),
    ],
)
def test_custom_temperature_uses_family_defaults_and_explicit_overrides(
    model: str, overrides: dict[str, float], temperature: float
) -> None:
    profile, _ = _profile(DEFAULT_PROFILES, "qualification")
    config = {
        **profile["custom"],
        "temperature": 0.25,
        "profile_temperatures": overrides,
    }

    selection, _ = _custom_selection(config, model)

    assert selection["temperature"] == temperature


def test_custom_selection_rejects_cross_group_overlap() -> None:
    profile, _ = _profile(DEFAULT_PROFILES, "qualification")
    config = {
        **profile["custom"],
        "model_specific_cases": {
            **profile["custom"]["model_specific_cases"],
            "gemma4": [profile["custom"]["generic_cases"][0]],
        },
    }

    with pytest.raises(ValueError, match="both generic and gemma4 model-specific"):
        _custom_selection(config, "google/gemma-4-31B-it")


VISION_CASES = [
    "regression_tool_images_across_two_rounds",
    "regression_tool_images_in_order",
    "regression_tool_images_multiple_per_result",
    "regression_tool_images_out_of_order_reasoning_effort",
    "regression_tool_images_out_of_order_response_format",
    "regression_tool_images_parallel_three_mixed_counts",
    "regression_tool_images_reverse_order",
    "regression_tool_images_with_user_image",
]


@pytest.mark.parametrize(
    "model",
    [
        "google/gemma-4-31B-it",
        "z-ai/GLM-5.3-Flash",
        "moonshotai/Kimi-K3",
        "Qwen/Qwen3.6-35B-A3B",
        "Qwen/Qwen3.6-27B",
        "meta-models/Muse-Glimmer-30B",
        "MiniMaxAI/MiniMax-M2.7",
        "openai/gpt-oss-120b",
    ],
)
def test_vision_cases_follow_the_declared_capability_not_the_model(model: str) -> None:
    """Not every model accepts images: only a vision deployment selects them."""

    profile, _ = _profile(DEFAULT_PROFILES, "qualification")
    text_only, text_hash = _custom_selection(profile["custom"], model)
    other, other_hash = _custom_selection(
        profile["custom"], model, ("guided_reasoning_three_parsers",)
    )
    vision, vision_hash = _custom_selection(profile["custom"], model, ("vision",))

    assert not set(VISION_CASES) & set(text_only["case_ids"])
    assert text_only["case_groups"]["capability"] == []
    assert text_only["applied_capabilities"] == []
    assert (other, other_hash) == (text_only, text_hash)
    assert vision["case_groups"]["capability"] == VISION_CASES
    assert vision["applied_capabilities"] == ["vision"]
    assert vision["case_ids"] == sorted((*text_only["case_ids"], *VISION_CASES))
    assert vision["capability_record_count"] == 16
    assert vision["record_count"] == text_only["record_count"] + 16
    assert vision_hash != text_hash


def test_text_only_selection_hashes_are_unchanged_by_capability_groups() -> None:
    profile, _ = _profile(DEFAULT_PROFILES, "qualification")
    without = {
        key: value
        for key, value in profile["custom"].items()
        if key != "capability_cases"
    }

    for model in ("google/gemma-4-31B-it", "moonshotai/Kimi-K2.6"):
        _, before = _custom_selection(without, model)
        _, after = _custom_selection(profile["custom"], model)
        assert after == before


@pytest.mark.parametrize(
    ("group", "message"),
    [
        ("generic", "both generic and capability-gated"),
        ("model_specific", "both qwen3_coder model-specific and capability-gated"),
    ],
)
def test_capability_cases_cannot_also_be_unconditional(
    group: str, message: str
) -> None:
    profile, _ = _profile(DEFAULT_PROFILES, "qualification")
    custom = profile["custom"]
    if group == "generic":
        config = {
            **custom,
            "capability_cases": {"vision": [custom["generic_cases"][0]]},
        }
    else:
        config = {
            **custom,
            "capability_cases": {
                "vision": [custom["model_specific_cases"]["qwen3_coder"][0]]
            },
        }

    with pytest.raises(ValueError, match=message):
        _custom_selection(config, "z-ai/GLM-5.3-Flash", ("vision",))


@pytest.mark.parametrize(
    ("contract", "message"),
    [
        ("[]", "request contract must be an object"),
        ('{"capabilities": "vision"}', "capabilities must be a string list"),
    ],
)
def test_contract_capabilities_reject_malformed_input(
    contract: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _contract_capabilities(contract)


def test_custom_dry_run_appends_declared_vision_matrix(tmp_path: Path) -> None:
    output_dir = tmp_path / "custom-gemma4-vision"

    exit_code = main(
        [
            "--suite",
            "custom",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "google/gemma-4-31B-it",
            "--runtime",
            "dynamo-trtllm",
            "--request-contract-json",
            json.dumps(
                {"enabled": {"enable_thinking": True}, "capabilities": ["vision"]}
            ),
            "--output-dir",
            str(output_dir),
            "--dry-run",
        ]
    )

    assert exit_code == 0
    result = json.loads((output_dir / "suite-result.json").read_text())
    selection = json.loads((output_dir / "custom-case-ids.json").read_text())
    command = result["artifacts"]["command"]
    case_ids = command[command.index("--cases") + 1].split(",")
    assert selection["case_ids"] == case_ids
    assert set(VISION_CASES) <= set(case_ids)
    assert selection["record_count"] == 160
    assert result["coverage"]["resolved_case_count"] == 80
    assert result["coverage"]["capability_case_count"] == 8
    assert result["coverage"]["capability_record_count"] == 16
    assert result["coverage"]["applied_capabilities"] == ["vision"]


def test_bfcl_dry_run_writes_normalized_contract(tmp_path: Path) -> None:
    output_dir = tmp_path / "bfcl"

    exit_code = main(
        [
            "--suite",
            "bfcl",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "example/model",
            "--runtime",
            "dynamo-vllm",
            "--output-dir",
            str(output_dir),
            "--dry-run",
        ]
    )

    assert exit_code == 0
    result = json.loads((output_dir / "suite-result.json").read_text())
    assert result["contract_version"] == 1
    assert result["suite"] == "bfcl"
    assert result["execution_status"] == "planned"
    commands = result["artifacts"]["commands"]
    assert len(commands) == 3
    assert all(
        command[command.index("--env") + 1] == "OPENAI_API_KEY"
        for command in commands[1:]
    )
    assert commands[0][-3:-1] == ["python", "-c"]
    assert "--run-ids" in commands[1]
    assert "--limit" not in commands[1]
    assert "/v1/chat/completions" in commands[1][commands[1].index("--model-args") + 1]
    assert "--partial-eval" not in commands[-1]
    selection = json.loads((output_dir / "bfcl-case-ids.json").read_text())
    assert sum(len(case_ids) for case_ids in selection.values()) == 50
    assert result["coverage"]["resolved_case_count"] == 50
    assert len(result["provenance"]["selection_hash"]) == 64
    assert "@sha256:" in result["provenance"]["runner_image"]


@pytest.mark.parametrize("runtime", ("vllm-serve", "sglang-serve"))
def test_native_runtime_labels_round_trip_in_suite_result(
    tmp_path: Path, runtime: str
) -> None:
    output_dir = tmp_path / runtime

    exit_code = main(
        [
            "--suite",
            "bfcl",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "example/model",
            "--runtime",
            runtime,
            "--output-dir",
            str(output_dir),
            "--dry-run",
        ]
    )

    assert exit_code == 0
    result = json.loads((output_dir / "suite-result.json").read_text())
    assert result["runtime"] == runtime
    assert result["execution_status"] == "planned"


@pytest.mark.parametrize(
    ("total_adjustment", "correct_adjustment", "expected_status"),
    [(0, 0, "complete"), (-1, -1, "incomplete"), (0, 1, "incomplete")],
)
def test_bfcl_completes_only_after_exact_generation_and_scoring(
    tmp_path: Path, monkeypatch, total_adjustment, correct_adjustment, expected_status
) -> None:
    output_dir = tmp_path / "bfcl"
    profile, _ = _profile(DEFAULT_PROFILES, "qualification")
    config = profile["bfcl"]
    cases = _bfcl_cases(config)

    def fake_run_command(command, **_kwargs):
        if "generate" in command:
            result_root = output_dir / "result" / "example_model"
            result_root.mkdir(parents=True)
            for category, case_ids in cases.items():
                path = result_root / f"BFCL_v3_{category}_result.json"
                path.write_text(
                    "\n".join(
                        json.dumps({"id": case_id, "result": []})
                        for case_id in case_ids
                    ),
                    encoding="utf-8",
                )
        if "evaluate" in command:
            score_root = output_dir / "score" / "example_model"
            score_root.mkdir(parents=True)
            for index, (category, case_ids) in enumerate(cases.items()):
                path = score_root / f"BFCL_v3_{category}_score.json"
                path.write_text(
                    json.dumps(
                        {
                            "accuracy": 1.0,
                            "correct_count": len(case_ids)
                            + (correct_adjustment if index == 0 else 0),
                            "total_count": len(case_ids)
                            + (total_adjustment if index == 0 else 0),
                        }
                    ),
                    encoding="utf-8",
                )
        return subprocess.CompletedProcess(command, 0, "")

    monkeypatch.setattr(
        "benchmarks.tool_calling.e2e_verifier.cli._run_command", fake_run_command
    )
    args = SimpleNamespace(
        api_key=None,
        base_url="http://127.0.0.1:8000/v1",
        dry_run=False,
        model="example/model",
        output_dir=str(output_dir),
    )
    result = {"coverage": dict(config), "provenance": {}}

    _run_bfcl(args, config, result)

    assert result["execution_status"] == expected_status
    assert result["verdict"] == "inconclusive"
    assert result["summary"] == {
        "passed": 50 + correct_adjustment,
        "failed": total_adjustment - correct_adjustment,
        "total": 50,
        "completed": 50 + total_adjustment,
        "score": 1.0 if expected_status == "complete" else None,
    }


def test_bfcl_stops_before_evaluation_when_generated_ids_drift(
    tmp_path: Path, monkeypatch
) -> None:
    output_dir = tmp_path / "bfcl"
    profile, _ = _profile(DEFAULT_PROFILES, "qualification")
    config = profile["bfcl"]
    cases = _bfcl_cases(config)
    invoked: list[str] = []

    def fake_run_command(command, **_kwargs):
        if "generate" in command:
            invoked.append("generate")
            result_root = output_dir / "result" / "example_model"
            result_root.mkdir(parents=True)
            selected = cases["simple"][:-1]
            (result_root / "BFCL_v3_simple_result.json").write_text(
                "\n".join(
                    json.dumps({"id": case_id, "result": []}) for case_id in selected
                ),
                encoding="utf-8",
            )
        elif "evaluate" in command:
            invoked.append("evaluate")
        return subprocess.CompletedProcess(command, 0, "")

    monkeypatch.setattr(
        "benchmarks.tool_calling.e2e_verifier.cli._run_command", fake_run_command
    )
    args = SimpleNamespace(
        api_key=None,
        base_url="http://127.0.0.1:8000/v1",
        dry_run=False,
        model="example/model",
        output_dir=str(output_dir),
    )
    result = {"coverage": dict(config), "provenance": {}}

    _run_bfcl(args, config, result)

    assert result["execution_status"] == "error"
    assert "did not match the fixed selection" in result["error"]
    assert invoked == ["generate"]


def test_bfcl_stops_before_evaluation_when_generation_has_inference_errors(
    tmp_path: Path, monkeypatch
) -> None:
    output_dir = tmp_path / "bfcl"
    profile, _ = _profile(DEFAULT_PROFILES, "qualification")
    config = profile["bfcl"]
    cases = _bfcl_cases(config)
    failed_id = cases["irrelevance"][0]
    invoked: list[str] = []

    def fake_run_command(command, **_kwargs):
        if "generate" in command:
            invoked.append("generate")
            result_root = output_dir / "result" / "example_model"
            result_root.mkdir(parents=True)
            for category, case_ids in cases.items():
                path = result_root / f"BFCL_v3_{category}_result.json"
                path.write_text(
                    "\n".join(
                        json.dumps(
                            {
                                "id": case_id,
                                "result": (
                                    "Error during inference: 500 Server Error"
                                    if case_id == failed_id
                                    else []
                                ),
                            }
                        )
                        for case_id in case_ids
                    ),
                    encoding="utf-8",
                )
        elif "evaluate" in command:
            invoked.append("evaluate")
        return subprocess.CompletedProcess(command, 0, "")

    monkeypatch.setattr(
        "benchmarks.tool_calling.e2e_verifier.cli._run_command", fake_run_command
    )
    args = SimpleNamespace(
        api_key=None,
        base_url="http://127.0.0.1:8000/v1",
        dry_run=False,
        model="example/model",
        output_dir=str(output_dir),
    )
    result = {"coverage": dict(config), "provenance": {}}

    _run_bfcl(args, config, result)

    assert result["execution_status"] == "incomplete"
    assert result["verdict"] == "inconclusive"
    assert result["coverage"]["generation_error_count"] == 1
    assert result["coverage"]["generation_valid_count"] == 49
    assert result["summary"]["score"] is None
    assert result["summary"]["total"] == 50
    assert invoked == ["generate"]
    errors = json.loads(
        (output_dir / "bfcl-generation-errors.json").read_text(encoding="utf-8")
    )
    assert errors[0]["case_id"] == failed_id


def test_custom_dry_run_uses_realistic_qualification_matrix(tmp_path: Path) -> None:
    output_dir = tmp_path / "custom"

    exit_code = main(
        [
            "--suite",
            "custom",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "google/gemma-4-31B-it",
            "--runtime",
            "dynamo-vllm",
            "--request-contract-json",
            '{"enabled":{"thinking":true},"disabled":{"thinking":false}}',
            "--output-dir",
            str(output_dir),
            "--dry-run",
        ]
    )

    assert exit_code == 0
    result = json.loads((output_dir / "suite-result.json").read_text())
    command = result["artifacts"]["command"]
    assert result["execution_status"] == "planned"
    assert command[1:3] == ["-m", "benchmarks.tool_calling.e2e_verifier.custom_suite"]
    assert "--case-profile" in command
    case_ids = command[command.index("--cases") + 1].split(",")
    assert len(case_ids) == 72
    assert "--exclude-cases" not in command
    assert command[command.index("--modes") + 1] == "nonstream,stream"
    selection = json.loads((output_dir / "custom-case-ids.json").read_text())
    assert selection["case_ids"] == case_ids
    assert selection["resolved_case_profile"] == "gemma4"
    assert selection["case_groups"]["model_specific"] == []
    assert selection["record_count"] == 144
    assert result["coverage"]["resolved_case_count"] == 72
    assert result["coverage"]["generic_case_count"] == 72
    assert result["coverage"]["model_specific_case_count"] == 0
    assert result["provenance"]["selection_hash"] == selection["selection_hash"]


def test_custom_dry_run_appends_model_specific_matrix(tmp_path: Path) -> None:
    output_dir = tmp_path / "custom-kimi-k2"

    exit_code = main(
        [
            "--suite",
            "custom",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "moonshotai/Kimi-K2.6",
            "--runtime",
            "dynamo-vllm",
            "--request-contract-json",
            "{}",
            "--output-dir",
            str(output_dir),
            "--dry-run",
        ]
    )

    assert exit_code == 0
    result = json.loads((output_dir / "suite-result.json").read_text())
    selection = json.loads((output_dir / "custom-case-ids.json").read_text())
    command = result["artifacts"]["command"]
    case_ids = command[command.index("--cases") + 1].split(",")
    assert selection["resolved_case_profile"] == "kimi_k2"
    assert selection["case_ids"] == case_ids
    assert len(selection["case_groups"]["generic"]) == 72
    assert len(selection["case_groups"]["model_specific"]) == 2
    assert selection["record_count"] == 148
    assert result["coverage"]["resolved_case_count"] == 74
    assert result["coverage"]["generic_case_count"] == 72
    assert result["coverage"]["model_specific_case_count"] == 2


def test_muse_custom_dry_run_uses_shared_matrix(tmp_path: Path) -> None:
    output_dir = tmp_path / "custom-muse"

    exit_code = main(
        [
            "--suite",
            "custom",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "meta-models/Muse-Glimmer-30B",
            "--runtime",
            "dynamo-vllm",
            "--request-contract-json",
            '{"enabled":{},"disabled":{},"require_reasoning_exercised":true}',
            "--output-dir",
            str(output_dir),
            "--dry-run",
        ]
    )

    assert exit_code == 0
    result = json.loads((output_dir / "suite-result.json").read_text())
    selection = json.loads((output_dir / "custom-case-ids.json").read_text())
    command = result["artifacts"]["command"]
    case_ids = command[command.index("--cases") + 1].split(",")
    assert selection["resolved_case_profile"] == "muse_glimmer"
    assert selection["case_ids"] == case_ids
    assert len(case_ids) == 74
    assert selection["record_count"] == 148
    assert command[command.index("--temperature") + 1] == "1.0"
    assert result["coverage"]["generic_case_count"] == 72
    assert result["coverage"]["model_specific_case_count"] == 2
    assert result["coverage"]["complete_profile_case_count"] == 0
    assert result["coverage"]["resolved_temperature"] == 1.0


def test_custom_normalizes_the_complete_detailed_report(
    tmp_path: Path, monkeypatch
) -> None:
    output_dir = tmp_path / "custom"
    config, _ = _profile(DEFAULT_PROFILES, "qualification")
    custom_selection, _selection_hash = _custom_selection(
        config["custom"], "google/gemma-4-31B-it"
    )
    report_path = (
        output_dir / "site" / "models" / "qualification" / "artifacts" / "latest.json"
    )

    def fake_run_command(*_args, **_kwargs):
        report_path.parent.mkdir(parents=True)
        report_path.write_text(
            json.dumps(
                {
                    "config": {
                        "case_profile": "gemma4",
                        "case_ids": custom_selection["case_ids"],
                        "modes": ["nonstream", "stream"],
                        "iterations": 1,
                    },
                    "summary": {
                        "passed": 143,
                        "failed": 1,
                        "total": 144,
                        "failure_categories": {
                            "dynamo_api": 1,
                            "infrastructure": 0,
                            "model_quality": 0,
                            "unclassified": 0,
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess([], 1, "")

    monkeypatch.setattr(
        "benchmarks.tool_calling.e2e_verifier.cli._run_command", fake_run_command
    )
    args = SimpleNamespace(
        base_url="http://127.0.0.1:8000/v1",
        model="google/gemma-4-31B-it",
        runtime="dynamo-vllm",
        output_dir=str(output_dir),
        request_contract_json="{}",
        request_timeout=300.0,
    )
    result = {"coverage": dict(config["custom"])}

    _run_custom(args, config["custom"], result)

    assert result["execution_status"] == "complete"
    assert result["verdict"] == "fail"
    assert result["summary"] == {
        "passed": 143,
        "failed": 1,
        "total": 144,
        "completed": 144,
        "score": 143 / 144,
        "failure_categories": {
            "dynamo_api": 1,
            "infrastructure": 0,
            "model_quality": 0,
            "unclassified": 0,
        },
        "failure_subcategories": {},
        "dynamo_api_failures": 1,
        "infrastructure_failures": 0,
        "model_quality_failures": 0,
        "unclassified_failures": 0,
        "dynamo_errors": 1,
        "serving_errors": 1,
    }
    assert result["coverage"]["resolved_case_profile"] == "gemma4"
    assert result["coverage"]["resolved_case_count"] == 72
    assert len(result["provenance"]["selection_hash"]) == 64


@pytest.mark.parametrize(
    ("execution_status", "failure_categories", "expected"),
    [
        (
            "complete",
            {
                "dynamo_api": 1,
                "infrastructure": 0,
                "model_quality": 0,
                "unclassified": 0,
            },
            "fail",
        ),
        (
            "complete",
            {
                "dynamo_api": 0,
                "infrastructure": 1,
                "model_quality": 0,
                "unclassified": 0,
            },
            "inconclusive",
        ),
        (
            "complete",
            {
                "dynamo_api": 0,
                "infrastructure": 0,
                "model_quality": 2,
                "unclassified": 0,
            },
            "pass",
        ),
        (
            "complete",
            {
                "dynamo_api": 0,
                "infrastructure": 0,
                "model_quality": 0,
                "unclassified": 1,
            },
            "inconclusive",
        ),
        (
            "incomplete",
            {
                "dynamo_api": 1,
                "infrastructure": 0,
                "model_quality": 0,
                "unclassified": 0,
            },
            "inconclusive",
        ),
    ],
)
def test_custom_verdict_uses_failure_ownership(
    execution_status: str, failure_categories: dict[str, int], expected: str
) -> None:
    assert _custom_verdict(execution_status, failure_categories) == expected


@pytest.mark.parametrize(
    ("drop_case", "summary", "expected_status", "error_fragment"),
    [
        (
            True,
            {"passed": 144, "failed": 0, "total": 144},
            "incomplete",
            "fixed qualification selection",
        ),
        (
            False,
            {"passed": 143, "failed": 0, "total": 143},
            "incomplete",
            "completed 143/144",
        ),
        (
            False,
            {"passed": 144, "failed": 1, "total": 144},
            "incomplete",
            "inconsistent outcome counts",
        ),
        (
            False,
            {"passed": -1, "failed": 145, "total": 144},
            "incomplete",
            "inconsistent outcome counts",
        ),
        (
            False,
            {
                "passed": 143,
                "failed": 1,
                "total": 144,
                "failure_categories": {"infrastructure": 1},
            },
            "complete",
            None,
        ),
        (
            False,
            {
                "passed": 143,
                "failed": 1,
                "total": 144,
                "failure_categories": {"unclassified": 1},
            },
            "complete",
            None,
        ),
    ],
)
def test_custom_withholds_scores_for_unusable_reports(
    tmp_path: Path, monkeypatch, drop_case, summary, expected_status, error_fragment
) -> None:
    output_dir = tmp_path / "custom"
    config, _ = _profile(DEFAULT_PROFILES, "qualification")
    custom_selection, _selection_hash = _custom_selection(
        config["custom"], "google/gemma-4-31B-it"
    )
    report_path = (
        output_dir / "site" / "models" / "qualification" / "artifacts" / "latest.json"
    )

    def fake_run_command(*_args, **_kwargs):
        report_path.parent.mkdir(parents=True)
        report_path.write_text(
            json.dumps(
                {
                    "config": {
                        "case_profile": "gemma4",
                        "case_ids": custom_selection["case_ids"][:-1]
                        if drop_case
                        else custom_selection["case_ids"],
                        "modes": ["nonstream", "stream"],
                        "iterations": 1,
                    },
                    "summary": summary,
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess([], 0, "")

    monkeypatch.setattr(
        "benchmarks.tool_calling.e2e_verifier.cli._run_command", fake_run_command
    )
    args = SimpleNamespace(
        base_url="http://127.0.0.1:8000/v1",
        model="google/gemma-4-31B-it",
        runtime="dynamo-vllm",
        output_dir=str(output_dir),
        request_contract_json="{}",
        request_timeout=300.0,
    )
    result = {"coverage": dict(config["custom"])}

    _run_custom(args, config["custom"], result)

    assert result["execution_status"] == expected_status
    assert result["verdict"] == "inconclusive"
    assert result["summary"]["score"] is None
    if error_fragment:
        assert error_fragment in result["error"]


def test_tau2_dry_run_uses_fixed_tasks_and_one_trial(tmp_path: Path) -> None:
    output_dir = tmp_path / "tau2"

    exit_code = main(
        [
            "--suite",
            "tau2",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "example/model",
            "--runtime",
            "dynamo-sglang",
            "--output-dir",
            str(output_dir),
            "--simulator-model",
            "simulator/model",
            "--simulator-base-url",
            "https://simulator.example/v1",
            "--simulator-api-key",
            "do-not-persist-this-secret",
            "--dry-run",
        ]
    )

    assert exit_code == 0
    result = json.loads((output_dir / "suite-result.json").read_text())
    assert result["execution_status"] == "planned"
    assert len(result["artifacts"]["commands"]) == 3
    assert result["coverage"]["trials"] == 1
    assert "do-not-persist-this-secret" not in json.dumps(result)


def test_bfcl_counts_aggregate_partial_category_score_files(tmp_path: Path) -> None:
    first = tmp_path / "score" / "model" / "BFCL_v3_simple_python_score.json"
    second = tmp_path / "score" / "model" / "BFCL_v3_parallel_score.json"
    first.parent.mkdir(parents=True)
    first.write_text(
        '{"accuracy": 0.8, "correct_count": 24, "total_count": 30}\n{"valid": false}\n',
        encoding="utf-8",
    )
    second.write_text(
        '{"accuracy": 0.5, "correct_count": 10, "total_count": 20}\n',
        encoding="utf-8",
    )

    assert _bfcl_counts(tmp_path) == (34, 50)


def test_tau_rewards_reads_the_normalized_reward_info(tmp_path: Path) -> None:
    result_path = tmp_path / "airline" / "result.json"
    result_path.parent.mkdir(parents=True)
    result_path.write_text(
        json.dumps(
            {
                "simulations": [
                    {"reward_info": {"reward": 1}},
                    {"reward_info": {"reward": 0}},
                ]
            }
        ),
        encoding="utf-8",
    )

    from benchmarks.tool_calling.e2e_verifier.cli import _tau_rewards

    assert _tau_rewards(tmp_path) == [1.0, 0.0]
