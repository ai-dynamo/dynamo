# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import json

import pytest

from benchmarks.tool_calling.e2e_verifier import validation
from benchmarks.tool_calling.model_tests import cases as model_cases

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]


@pytest.fixture
def literal_case():
    return next(
        case
        for case in model_cases.build_cases("muse_glimmer")
        if case.case_id == "regression_muse_marker_string_stays_one_argument"
    )


@pytest.fixture
def literal_result(literal_case):
    expected = literal_case.expected_tool_calls[0]
    value = expected["arguments"]["value"]
    return validation.ChatResult(
        reasoning_content=f"I will copy the requested literal exactly: {value}",
        tool_calls=[
            {
                "id": "call_literal",
                "type": "function",
                "function": {
                    "name": expected["name"],
                    "arguments": json.dumps(expected["arguments"]),
                },
            }
        ],
        finish_reason="tool_calls",
    )


def test_correct_tool_call_can_quote_requested_literal_in_reasoning(
    literal_case, literal_result
):
    errors, _ = validation.validate_result(literal_case, literal_result)

    assert errors == []
    assert "<atem:invoke" in literal_case.forbidden_output_fragments


@pytest.mark.parametrize("channel", ("content", "reasoning_content"))
def test_unrelated_marker_leaks_still_fail(literal_case, literal_result, channel):
    setattr(
        literal_result,
        channel,
        getattr(literal_result, channel) + ' <atem:invoke name="unexpected">',
    )

    errors, _ = validation.validate_result(literal_case, literal_result)

    suffix = "content" if channel == "content" else "reasoning"
    assert f"reserved_marker_leaked_to_{suffix}" in {error["kind"] for error in errors}


def test_requested_literal_in_content_remains_a_marker_leak(
    literal_case, literal_result
):
    literal_result.content = literal_case.expected_tool_calls[0]["arguments"]["value"]

    errors, _ = validation.validate_result(literal_case, literal_result)

    assert "reserved_marker_leaked_to_content" in {error["kind"] for error in errors}


@pytest.mark.parametrize(
    "invalid_call", ("missing", "wrong_name", "wrong_args", "extra")
)
def test_reasoning_literal_requires_exact_expected_calls(
    literal_case, literal_result, invalid_call
):
    if invalid_call == "missing":
        literal_result.tool_calls = []
        literal_result.finish_reason = "stop"
    elif invalid_call == "wrong_name":
        literal_result.tool_calls[0]["function"]["name"] = "unexpected"
    elif invalid_call == "wrong_args":
        literal_result.tool_calls[0]["function"]["arguments"] = json.dumps(
            {"value": "different"}
        )
    else:
        literal_result.tool_calls.append(
            {
                "id": "call_invalid",
                "type": "function",
                "function": {"name": "record_literal", "arguments": "not-json"},
            }
        )

    errors, _ = validation.validate_result(literal_case, literal_result)

    assert "reserved_marker_leaked_to_reasoning" in {error["kind"] for error in errors}


def test_argument_normalization_does_not_relax_marker_literal_matching(
    literal_case, literal_result
):
    value = literal_case.expected_tool_calls[0]["arguments"]["value"]
    literal_case = dataclasses.replace(literal_case, normalize_argument_strings=True)
    literal_result.tool_calls[0]["function"]["arguments"] = json.dumps(
        {"value": value.upper()}
    )

    errors, _ = validation.validate_result(literal_case, literal_result)

    assert "unexpected_tool_calls" not in {error["kind"] for error in errors}
    assert "reserved_marker_leaked_to_reasoning" in {error["kind"] for error in errors}
