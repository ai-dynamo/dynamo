# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preserve the qualification marker pass without runtime monkeypatching."""

import pytest

from benchmarks.tool_calling.e2e_verifier import validation
from benchmarks.tool_calling.model_tests.cases import build_cases

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]


@pytest.fixture
def plain_case():
    return next(
        case for case in build_cases("generic") if case.case_id == "plain_no_tools"
    )


@pytest.mark.parametrize("marker", ("</think>", "<mm:think>", "</mm:think>"))
@pytest.mark.parametrize("location", ("content", "reasoning", "both", "raw"))
def test_qualification_marker_errors_preserve_order_and_raw_fallback(
    plain_case, marker, location
):
    content = marker if location in ("content", "both") else "A visible answer."
    reasoning = marker if location in ("reasoning", "both") else "A useful thought."
    result = validation.ChatResult(
        content=content,
        reasoning_content=reasoning,
        raw_response={"diagnostic": marker},
        finish_reason="stop",
    )
    content_error = {
        "kind": "reasoning_marker_leaked_to_content",
        "message": f"content contains {marker!r}",
    }
    reasoning_error = {
        "kind": "reasoning_marker_leaked_to_reasoning",
        "message": f"reasoning contains {marker!r}",
    }
    raw_error = {
        "kind": "reasoning_marker_leaked_in_response",
        "message": f"response contains {marker!r}",
    }
    expected_extra = {
        "content": [content_error],
        "reasoning": [reasoning_error],
        "both": [content_error, reasoning_error],
        "raw": [raw_error],
    }[location]

    base_errors, base_warnings = validation.validate_result(plain_case, result)
    errors, warnings = validation.validate_qualification_result(plain_case, result)

    assert errors == [*base_errors, *expected_extra]
    assert warnings == base_warnings
    if location in ("content", "both"):
        # The content marker is reported by both existing passes.
        content_errors = [
            error
            for error in errors
            if error["kind"] == "reasoning_marker_leaked_to_content"
        ]
        assert content_errors == [
            {
                "kind": "reasoning_marker_leaked_to_content",
                "message": f"content contains reasoning marker {marker!r}",
            },
            content_error,
        ]


@pytest.mark.parametrize(
    "marker", ("<think>", "<|channel>thought", "◁think▷", "◁/think▷")
)
@pytest.mark.parametrize("location", ("reasoning", "raw"))
def test_content_only_markers_do_not_gain_reasoning_or_raw_errors(
    plain_case, marker, location
):
    result = validation.ChatResult(
        content="A visible answer.",
        reasoning_content=marker if location == "reasoning" else "A useful thought.",
        raw_response={"diagnostic": marker},
        finish_reason="stop",
    )

    base = validation.validate_result(plain_case, result)
    qualified = validation.validate_qualification_result(plain_case, result)

    assert base[0] == []
    assert qualified == base
