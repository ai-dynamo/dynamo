# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from dynamo.frontend.forced_tool_choice import (
    named_tool_choice_name,
    unsatisfiable_forced_tool_choice_message,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


def _tool(name: str) -> SimpleNamespace:
    return SimpleNamespace(function=SimpleNamespace(name=name))


def _named(name: str) -> dict:
    return {"type": "function", "function": {"name": name}}


@pytest.mark.parametrize(
    "tool_choice, tools",
    [
        (None, None),
        ("auto", None),
        ("none", []),
        ("required", [_tool("lookup")]),
        (_named("lookup"), [_tool("lookup")]),
        (_named("lookup"), [{"function": {"name": "lookup"}}]),
        ({"type": "function"}, None),
        ({}, []),
    ],
)
def test_satisfiable_tool_choice_is_allowed(tool_choice, tools):
    assert unsatisfiable_forced_tool_choice_message(tool_choice, tools) is None


@pytest.mark.parametrize(
    "tool_choice",
    [{}, {"type": "function"}, {"type": "function", "function": {}}, "auto", None],
)
def test_named_tool_choice_name_rejects_a_choice_that_names_nothing(tool_choice):
    assert named_tool_choice_name(tool_choice) is None


def test_named_tool_choice_name_reads_a_dict_and_a_typed_choice():
    assert named_tool_choice_name(_named("lookup")) == "lookup"
    typed = SimpleNamespace(type="function", function=SimpleNamespace(name="lookup"))
    assert named_tool_choice_name(typed) == "lookup"


def test_required_choice_with_no_tools_matches_the_rust_frontend():
    message = unsatisfiable_forced_tool_choice_message("required", None)
    assert message == 'tool_choice is "required" but tools is empty'
    assert (
        unsatisfiable_forced_tool_choice_message("required", [])
        == 'tool_choice is "required" but tools is empty'
    )


@pytest.mark.parametrize(
    "tool_choice",
    [
        _named("missing"),
        SimpleNamespace(type="function", function=SimpleNamespace(name="missing")),
    ],
)
@pytest.mark.parametrize("tools", [None, [], [_tool("lookup")]])
def test_named_choice_absent_from_tools_matches_the_rust_frontend(tool_choice, tools):
    assert unsatisfiable_forced_tool_choice_message(tool_choice, tools) == (
        'tool named "missing" in tool_choice is not present in tools'
    )
