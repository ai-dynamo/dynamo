# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import copy
import dataclasses
import json
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from benchmarks.tool_calling.e2e_verifier import custom_suite, validation
from benchmarks.tool_calling.e2e_verifier.custom_suite import apply_request_contract
from benchmarks.tool_calling.model_tests import cases as model_cases
from benchmarks.tool_calling.model_tests.case import Case
from benchmarks.tool_calling.model_tests.regression_cases import (
    build_guided_output_cases,
    build_regression_cases,
    capability_regression_case_ids,
    common_regression_case_ids,
    guided_output_case_ids,
    profile_regression_case_ids,
)

ROOT = Path(__file__).resolve().parents[2]

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]


def _cases(profile: str) -> dict[str, SimpleNamespace]:
    return {
        case.case_id: case for case in build_regression_cases(SimpleNamespace, profile)
    }


def _png_pixels(url: str) -> tuple[int, int, bytes]:
    png = base64.b64decode(url.removeprefix("data:image/png;base64,"), validate=True)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    offset = 8
    compressed = []
    width = height = 0
    while offset < len(png):
        length = struct.unpack(">I", png[offset : offset + 4])[0]
        kind = png[offset + 4 : offset + 8]
        payload = png[offset + 8 : offset + 8 + length]
        crc = struct.unpack(">I", png[offset + 8 + length : offset + 12 + length])[0]
        assert crc == zlib.crc32(kind + payload) & 0xFFFFFFFF
        if kind == b"IHDR":
            (
                width,
                height,
                depth,
                color,
                compression,
                filtering,
                interlace,
            ) = struct.unpack(">IIBBBBB", payload)
            assert (depth, color, compression, filtering, interlace) == (8, 2, 0, 0, 0)
        elif kind == b"IDAT":
            compressed.append(payload)
        offset += length + 12
    return width, height, zlib.decompress(b"".join(compressed))


@pytest.mark.parametrize(
    "profile",
    [
        "generic",
        "qwen3_coder_xml",
        "qwen3_coder",
        "muse_glimmer",
        "muse_spark_open",
        "kimi_k3",
        "glm5",
        "all",
    ],
)
def test_regressions_are_reachable_from_their_selection_manifests(profile):
    cases = build_regression_cases(SimpleNamespace, profile)
    actual = [case.case_id for case in cases]
    capability_ids = [
        case_id for ids in capability_regression_case_ids().values() for case_id in ids
    ]
    selected = (
        *common_regression_case_ids(),
        *profile_regression_case_ids(profile),
        *capability_ids,
    )

    assert len(actual) == len(set(actual))
    assert set(actual) == set(selected)
    assert all(case.regression_refs for case in cases)


def test_capability_groups_match_the_qualification_manifest_and_case_gates():
    """Vision cases run only where declared; the manifest cannot drift."""

    profiles = json.loads(
        (ROOT / "e2e_verifier" / "profiles.json").read_text(encoding="utf-8")
    )
    manifest = profiles["profiles"]["qualification"]["custom"]["capability_cases"]
    groups = capability_regression_case_ids()

    assert {name: sorted(ids) for name, ids in groups.items()} == manifest
    cases = _cases("generic")
    for capability, case_ids in groups.items():
        for case_id in case_ids:
            assert cases[case_id].required_capabilities == (capability,), case_id
    # No other regression case needs vision, so nothing image-dependent can be
    # selected for a text-only deployment.
    vision_ids = set(groups["vision"])
    assert {
        case.case_id
        for case in cases.values()
        if "vision" in getattr(case, "required_capabilities", ())
    } == vision_ids


@pytest.mark.parametrize("api", ["chat_completions", "responses"])
def test_allowed_catalog_probe_has_no_answer_in_the_messages(api):
    cases = _cases("generic")
    for mode in ("auto", "required"):
        case = cases[f"regression_allowed_tools_{mode}_catalog_{api}"]
        report, reference = case.tools
        token = case.expected_arg_values[0][2]

        assert token not in json.dumps(case.messages)
        assert token not in json.dumps(report)
        assert token in reference["function"]["description"]
        assert case.tool_choice["allowed_tools"]["tools"] == [
            {"type": "function", "function": {"name": "report_catalog"}}
        ]
        assert case.tool_choice["allowed_tools"]["mode"] == mode
        assert case.api == api

    text = cases[f"regression_allowed_tools_auto_text_{api}"]
    assert text.tool_choice["allowed_tools"]["mode"] == "auto"
    assert text.min_tool_calls == 0
    assert text.expected_finish_reasons == ("stop",)

    invalid = cases[f"regression_allowed_tools_unknown_{api}"]
    selected = invalid.tool_choice["allowed_tools"]["tools"][0]["function"]["name"]
    assert selected not in {tool["function"]["name"] for tool in invalid.tools}
    assert invalid.expected_http_status == 400


def test_regex_controls_preserve_declared_schema_and_only_relax_effective_constraints():
    cases = _cases("generic")
    auto = cases["regression_auto_regex_fallback"]
    relaxed = cases["regression_nonstrict_regex_control"]
    declared = auto.tools[0]["function"]["parameters"]

    assert "strict" not in auto.tools[0]["function"]
    assert relaxed.tools[0]["function"]["strict"] is False
    assert declared == relaxed.tools[0]["function"]["parameters"]
    assert declared["properties"]["value"]["pattern"] == r"^(?!\s*$).+"

    original_validator = Draft202012Validator(declared)
    effective_validator = Draft202012Validator(auto.enforced_schemas["record_value"])
    assert not original_validator.is_valid({"value": "", "count": 7})
    assert effective_validator.is_valid({"value": "", "count": 7})
    assert not effective_validator.is_valid({"value": "hello", "count": "7"})
    assert not effective_validator.is_valid(
        {"value": "hello", "count": 7, "extra": True}
    )
    assert relaxed.enforced_schemas["record_value"] is True


def test_escaped_reference_fixture_requires_city_under_standard_pointer_resolution():
    cases = _cases("qwen3_coder_xml")
    case = cases["regression_qwen_escaped_ref_requires_arguments"]
    schema = case.tools[0]["function"]["parameters"]
    validator = Draft202012Validator(schema)

    assert validator.is_valid({"city": "Paris"})
    assert not validator.is_valid({})
    assert case.expected_tool_calls == (
        {"name": "lookup_city", "arguments": {"city": "Paris"}},
    )
    alternate = dict(schema, **{"$ref": "#/$defs/a~0b"})
    assert Draft202012Validator(alternate).is_valid({})

    empty = cases["regression_qwen_auto_nonstrict_empty_arguments"]
    assert empty.tool_choice == "auto"
    assert empty.tools[0]["function"]["strict"] is False
    assert empty.expected_tool_calls == ({"name": "get_today", "arguments": {}},)


def test_raw_string_fixtures_distinguish_decoded_values_from_atom_and_wire_lengths():
    cases = _cases("muse_glimmer")
    for case in cases.values():
        if not case.case_id.startswith("regression_muse_"):
            continue
        call = case.expected_tool_calls[0]
        validator = Draft202012Validator(case.tools[0]["function"]["parameters"])
        assert validator.is_valid(call["arguments"])
        assert case.parallel_tool_calls is False
        assert case.exact_tool_calls == 1

    bounded = cases["regression_muse_bounded_string_two_characters"]
    assert bounded.expected_tool_calls[0]["arguments"]["value"] == "<a"

    quoted = cases["regression_muse_quoted_string_decoded_constraints"]
    value = quoted.expected_tool_calls[0]["arguments"]["value"]
    assert len(value) == 3 and len(value.encode("utf-8")) == 4
    validator = Draft202012Validator(quoted.tools[0]["function"]["parameters"])
    assert not validator.is_valid({"value": json.loads(value)})

    markers = cases["regression_muse_marker_string_stays_one_argument"]
    validator = Draft202012Validator(markers.tools[0]["function"]["parameters"])
    assert not validator.is_valid({"value": "a", "extra": "b"})
    assert (
        '<atem:invoke name="record_literal">'
        in markers.expected_tool_calls[0]["arguments"]["value"]
    )


def test_marker_roundtrip_needs_explicit_support_and_never_silently_passes(monkeypatch):
    cases = {
        case.case_id: case for case in build_regression_cases(Case, "muse_glimmer")
    }
    target = cases["regression_muse_marker_string_stays_one_argument"]
    assert target.required_capabilities == ("muse_delimiter_string_roundtrip",)
    assert (
        cases["regression_muse_bounded_string_two_characters"].required_capabilities
        == ()
    )
    assert (
        cases["regression_muse_quoted_string_decoded_constraints"].required_capabilities
        == ()
    )

    def unexpected_dispatch(*args, **kwargs):
        pytest.fail("an unqualified delimiter-string contract must not dispatch")

    monkeypatch.setattr(custom_suite, "post_json", unexpected_dispatch)
    record = custom_suite.run_case(
        target,
        "nonstream",
        iteration=1,
        url="unused",
        api_key=None,
        model="test-model",
        temperature=0,
        max_tokens=64,
        timeout=1,
        extra_headers={},
        raw_chars=2000,
        record_success_raw=True,
    )

    assert record["pass"] is False
    assert record["failure_category"] == "unclassified"
    assert record["failure_kinds"] == ["capability_unavailable"]
    assert record["errors"][0]["details"]["missing"] == [
        "muse_delimiter_string_roundtrip"
    ]


@pytest.mark.parametrize("content_media_type", [None, "text/plain"])
def test_quoted_argument_fixture_preserves_plain_and_freeform_values(
    content_media_type,
):
    original = next(
        case
        for case in build_regression_cases(Case, "muse_glimmer")
        if case.case_id == "regression_muse_quoted_string_decoded_constraints"
    )
    tools = copy.deepcopy(original.tools)
    if content_media_type:
        tools[0]["function"]["parameters"]["properties"]["value"][
            "contentMediaType"
        ] = content_media_type
    target = dataclasses.replace(original, tools=tools)
    literal = original.expected_tool_calls[0]["arguments"]["value"]

    def result(value):
        return validation.ChatResult(
            finish_reason="tool_calls",
            tool_calls=[
                {
                    "id": "call_literal",
                    "type": "function",
                    "function": {
                        "name": "record_literal",
                        "arguments": json.dumps({"value": value}, ensure_ascii=False),
                    },
                }
            ],
        )

    errors, _ = validation.validate_result(target, result(literal))
    assert errors == []
    errors, _ = validation.validate_result(target, result(json.loads(literal)))
    assert "enforced_schema_violation" in {finding["kind"] for finding in errors}


def test_media_histories_keep_call_identity_and_real_image_pixels_without_text_answers():
    cases = _cases("kimi_k3")
    colors = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255)}
    for suffix, expected_order in (
        ("in_order", ["call_reference_a", "call_reference_b"]),
        ("reverse_order", ["call_reference_b", "call_reference_a"]),
        ("multiple_per_result", ["call_reference_b", "call_reference_a"]),
    ):
        case = cases[f"regression_tool_images_{suffix}"]
        assert case.required_capabilities == ("vision",)
        assert case.tool_choice == "none"
        assistant = case.messages[1]
        assert [call["id"] for call in assistant["tool_calls"]] == [
            "call_reference_a",
            "call_reference_b",
        ]
        results = case.messages[2:]
        assert [result["tool_call_id"] for result in results] == expected_order
        for result in results:
            reference = "A" if result["tool_call_id"] == "call_reference_a" else "B"
            parts = result["content"]
            assert parts[0] == {"type": "text", "text": f"Reference {reference}:"}
            urls = [part["image_url"]["url"] for part in parts[1:]]
            assert len(urls) == len(case.expected_json[reference])
            for url, color in zip(urls, case.expected_json[reference]):
                width, height, pixels = _png_pixels(url)
                assert (width, height) == (96, 96)
                assert pixels == (b"\x00" + bytes(colors[color]) * width) * height


def test_text_results_out_of_order_run_for_every_model():
    """The ordering path also runs for text-only models; none can skip this case."""

    profiles = json.loads(
        (ROOT / "e2e_verifier" / "profiles.json").read_text(encoding="utf-8")
    )
    case_id = "followup_parallel_results_out_of_order"
    assert case_id in profiles["profiles"]["qualification"]["custom"]["generic_cases"]
    assert case_id in common_regression_case_ids()
    for profile in ("generic", "qwen3_coder_xml", "muse_glimmer", "all"):
        assert case_id in _cases(profile)

    case = _cases("generic")[case_id]
    assert not getattr(case, "required_capabilities", ())
    assert "https://github.com/ai-dynamo/frontend-crates/pull/753" in (
        case.regression_refs
    )
    calls = [call["id"] for call in case.messages[1]["tool_calls"]]
    results = case.messages[2:]
    arrived = [result["tool_call_id"] for result in results]
    assert sorted(arrived) == sorted(calls) and arrived != calls
    assert arrived[0] == calls[-1], "results arrive rotated, not merely reversed"
    answer = {}
    for result in results:
        reference, code = result["content"].removeprefix("Reference ").split(": code ")
        # Each result names its own reference: templates without call IDs stay fair.
        assert result["tool_call_id"] == f"call_lookup_{reference.lower()}"
        answer[reference] = code
    assert answer == case.expected_json
    assert len(set(answer.values())) == len(answer)


_MEDIA_ORDER_IDS = {
    "regression_tool_images_parallel_three_mixed_counts": {},
    "regression_tool_images_out_of_order_reasoning_effort": {"reasoning_effort": "low"},
    "regression_tool_images_out_of_order_response_format": {
        "response_format": {"type": "json_object"}
    },
    "regression_tool_images_across_two_rounds": {},
    "regression_tool_images_with_user_image": {},
}


def _solid_color(url: str) -> str:
    names = {
        (255, 0, 0): "red",
        (0, 255, 0): "green",
        (0, 0, 255): "blue",
        (255, 255, 0): "yellow",
    }
    width, height, pixels = _png_pixels(url)
    row = b"\x00" + pixels[1:4] * width
    assert pixels == row * height, "image is not one solid color"
    return names[(pixels[1], pixels[2], pixels[3])]


def _owners(message: dict) -> dict[str, list[str]]:
    """Read each owner label and the images after it, as a model would see them."""

    parts = message["content"]
    if not isinstance(parts, list):
        return {}
    owners: dict[str, list[str]] = {}
    current = None
    for part in parts:
        if part["type"] == "text" and part["text"].startswith("Reference "):
            current = part["text"].removeprefix("Reference ")[0]
            owners[current] = []
        elif part["type"] == "image_url":
            assert current is not None, "an image has no owner label before it"
            owners[current].append(_solid_color(part["image_url"]["url"]))
    return owners


@pytest.mark.parametrize("case_id", sorted(_MEDIA_ORDER_IDS))
def test_media_order_cases_pair_every_image_with_its_labelled_owner(case_id):
    """The expected answer follows from the request alone, for any model.

    Every image sits after its owner's label in the owner's own message, so a
    renderer that reorders tool results must move their images with them.
    """

    case = _cases("generic")[case_id]
    assert case.required_capabilities == ("vision",)
    assert case.tool_choice == "none" and case.exact_tool_calls == 0
    assert case.expected_finish_reasons == ("stop",)
    assert "https://github.com/ai-dynamo/frontend-crates/pull/753" in (
        case.regression_refs
    )
    # Model-agnostic: no family-specific template arguments.
    assert (getattr(case, "request_overrides", None) or {}) == _MEDIA_ORDER_IDS[case_id]

    seen: dict[str, list[str]] = {}
    images = 0
    out_of_order_runs = 0
    for index, message in enumerate(case.messages):
        owners = _owners(message)
        images += sum(len(colors) for colors in owners.values())
        if message["role"] == "tool":
            assert list(owners) == [
                message["tool_call_id"].removeprefix("call_reference_").upper()
            ]
        assert not set(owners) & set(seen), "an owner appears twice"
        seen.update(owners)
        if message["role"] == "assistant" and message.get("tool_calls"):
            calls = [call["id"] for call in message["tool_calls"]]
            arrived = [
                result["tool_call_id"]
                for result in case.messages[index + 1 : index + 1 + len(calls)]
            ]
            assert sorted(arrived) == sorted(calls)
            out_of_order_runs += arrived != calls
    assert seen == case.expected_json
    assert out_of_order_runs == 1
    # Fits deployments that cap images per prompt at four.
    assert images <= 4


_GUIDED_FIELDS = (
    "guided_json",
    "guided_choice",
    "guided_regex",
    "guided_grammar",
    "response_format",
)


@pytest.mark.parametrize("profile", ("glm5", "glm47", "minimax_m2", "all"))
def test_guided_reproduction_is_bounded_to_four_formats_and_one_control(profile):
    cases = build_guided_output_cases(SimpleNamespace, profile)
    assert len(cases) == 5
    assert tuple(case.case_id for case in cases) == guided_output_case_ids(profile)
    assert len({case.case_id for case in cases}) == 5
    for case in cases:
        assert sum(field in case.request_overrides for field in _GUIDED_FIELDS) == 1
        assert case.regression_refs == (
            "https://github.com/ai-dynamo/dynamo/issues/18527",
            "https://github.com/ai-dynamo/dynamo/pull/18718",
            "https://linear.app/nvidia/issue/DGH-2516",
        )


@pytest.mark.parametrize("profile", ("generic", "kimi_k3", "qwen3_coder_xml"))
def test_unrelated_model_profiles_do_not_gain_customer_specific_cases(profile):
    assert build_guided_output_cases(SimpleNamespace, profile) == ()
    assert guided_output_case_ids(profile) == ()


@pytest.mark.parametrize("profile", ("glm5", "glm47", "minimax_m2"))
@pytest.mark.parametrize("stream", (False, True))
def test_resolved_cases_preserve_customer_defaults_through_the_runner(profile, stream):
    selected = {
        case.case_id: case
        for case in model_cases.build_cases(profile)
        if case.case_id in guided_output_case_ids(profile)
    }
    assert set(selected) == set(guided_output_case_ids(profile))
    parser_configuration = (
        {
            "chat_processor": "dynamo",
            "dynamo_reasoning_parser": "minimax_m2",
            "dynamo_tool_call_parser": "minimax_m2",
            "native_reasoning_parser": "minimax-append-think",
        }
        if profile == "minimax_m2"
        else {
            "chat_processor": "dynamo",
            "dynamo_reasoning_parser": "glm45",
            "dynamo_tool_call_parser": "glm47",
            "native_reasoning_parser": "glm45",
        }
    )
    contracted = apply_request_contract(
        selected.values(),
        {
            "enabled": {"thinking": True, "enable_thinking": True},
            "disabled": {"thinking": False},
            "capabilities": ["guided_reasoning_three_parsers"],
            "parser_configuration": parser_configuration,
        },
    )
    for case in contracted:
        payload = custom_suite.build_payload(
            case,
            model="customer-model",
            stream=stream,
            temperature=0.75,
            default_max_tokens=4096,
        )
        assert payload["max_tokens"] == 256
        assert payload["stream"] is stream
        assert "temperature" not in payload
        assert "chat_template_kwargs" not in payload
        assert "tools" not in payload
        assert "tool_choice" not in payload
        assert "reasoning_effort" not in payload
        assert case.expect_content is True
        assert case.expect_usage is True
        assert case.expect_reasoning_usage is True
        assert case.required_parser_configuration == parser_configuration
        assert case.required_capabilities == ("guided_reasoning_three_parsers",)
        if stream:
            assert payload["stream_options"] == {"include_usage": True}
        else:
            assert "stream_options" not in payload


def test_original_json_reproducer_and_control_use_the_same_schema_and_prompt():
    cases = build_guided_output_cases(SimpleNamespace, "glm5")
    json_case, choice, regex, grammar, control = cases
    assert (
        json_case.messages
        == control.messages
        == (
            {
                "role": "user",
                "content": "Give me a JSON object with name and age for Alice, 30.",
            },
        )
    )
    assert (
        json_case.request_overrides["guided_json"]
        == control.request_overrides["response_format"]["json_schema"]["schema"]
    )
    assert (
        json_case.expected_json == control.expected_json == {"name": "Alice", "age": 30}
    )
    assert choice.request_overrides["guided_choice"] == ["Alice", "Bob"]
    assert regex.request_overrides["guided_regex"] == "Alice"
    assert grammar.request_overrides["guided_grammar"] == 'root ::= "Alice"'
    assert all(case.expected_content == "Alice" for case in (choice, regex, grammar))
