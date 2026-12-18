# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forced tool_choice checks shared with the Rust frontend.

``DYN_VLLM_SKIP_REQUEST_VALIDATION`` builds the vLLM request with
``model_construct``, so vLLM's own "tools must be set" validator does not run.
A ``required`` choice, or a named function that is not in ``tools``, would
otherwise be rendered with no grammar and answered as ordinary text.
"""

from __future__ import annotations

from typing import Any


def named_tool_choice_name(tool_choice: Any) -> str | None:
    """Function name of a well-formed named tool choice, otherwise None.

    Accepts the typed vLLM parameter and the raw client dict left in place on
    the request-validation fast path. An empty or missing name is not a choice,
    so malformed values such as ``{}`` or ``{"type": "function"}`` are not
    forced choices.
    """
    if isinstance(tool_choice, dict):
        function = tool_choice.get("function")
        name = function.get("name") if isinstance(function, dict) else None
        if tool_choice.get("type") != "function":
            return None
    else:
        if getattr(tool_choice, "type", None) != "function":
            return None
        name = getattr(getattr(tool_choice, "function", None), "name", None)
    if not isinstance(name, str) or not name:
        return None
    return name


def _tool_function_name(tool: Any) -> str | None:
    if isinstance(tool, dict):
        function = tool.get("function")
        name = function.get("name") if isinstance(function, dict) else None
    else:
        name = getattr(getattr(tool, "function", None), "name", None)
    return name if isinstance(name, str) else None


def unsatisfiable_forced_tool_choice_message(
    tool_choice: Any, tools: Any
) -> str | None:
    """Error text for a forced choice the declared tools cannot satisfy.

    The wording matches ``validate_tool_choice`` in
    ``lib/frontend/protocols/src/openai/validate.rs``. ``auto``, ``none``, and
    any choice that is not forced return None, including when ``tools`` is
    empty: those requests do not promise a tool call.
    """
    if tool_choice == "required":
        if not tools:
            return 'tool_choice is "required" but tools is empty'
        return None

    name = named_tool_choice_name(tool_choice)
    if name is None:
        return None
    available = (
        [_tool_function_name(tool) for tool in tools] if tools is not None else []
    )
    if name not in available:
        return f'tool named "{name}" in tool_choice is not present in tools'
    return None
