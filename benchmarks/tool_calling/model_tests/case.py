# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The declarative shape of an endpoint evaluation case."""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class Case:
    case_id: str
    description: str
    messages: tuple[dict[str, Any], ...]
    tools: tuple[dict[str, Any], ...] = ()
    tool_choice: Any = "auto"
    parallel_tool_calls: bool | None = None
    expected_finish_reasons: tuple[str, ...] = ("tool_calls",)
    expect_no_tool_calls: bool = False
    min_tool_calls: int = 1
    exact_tool_calls: int | None = None
    expected_tool_names: tuple[str, ...] = ()
    expected_tool_calls: tuple[dict[str, Any], ...] = ()
    min_distinct_tool_names: int | None = None
    expected_arg_fragments: tuple[str, ...] = ()
    expected_arg_values: tuple[tuple[str, str, Any], ...] = ()
    forbidden_arg_fragments: tuple[str, ...] = ()
    forbidden_arg_fragments_by_tool: tuple[tuple[str, tuple[str, ...]], ...] = ()
    forbidden_content_fragments: tuple[str, ...] = ()
    forbidden_reasoning_fragments: tuple[str, ...] = ()
    expected_any_content_fragments: tuple[str, ...] = ()
    # Fragments that must all appear in content, in this relative order.
    expected_content_order: tuple[str, ...] = ()
    expected_content: str | None = None
    content_pattern: str | None = None
    expected_json: dict[str, Any] | None = None
    expect_content: bool = False
    expect_reasoning: bool | None = None
    forbidden_output_fragments: tuple[str, ...] = ()
    validate_schema: bool = True
    # This is deliberately opt-in. Typed values and exact-string cases retain
    # strict equality; only prose-valued arguments tolerate case and one final
    # sentence mark.
    normalize_argument_strings: bool = False
    max_tokens: int | None = None
    execute_tools: bool = False
    max_agent_turns: int = 4
    expected_executed_tool_names: tuple[str, ...] = ()
    expected_final_content_fragments: tuple[str, ...] = ()
    scripted_followup: dict[str, Any] | None = None
    request_overrides: dict[str, Any] | None = None
    # Request-validation cases: the endpoint must reject the request with
    # exactly this HTTP status. A 200 response is then a failure.
    expected_http_status: int | None = None
    # Require a usage block with consistent token counts (stream mode sends
    # stream_options.include_usage through request_overrides).
    expect_usage: bool = False
    profiles: tuple[str, ...] = ("generic",)
    api: str = "chat_completions"
    regression_refs: tuple[str, ...] = ()
    required_capabilities: tuple[str, ...] = ()
    available_capabilities: tuple[str, ...] = ()
    expected_response_statuses: tuple[str, ...] = ("completed",)
    schema_mode: str = "auto"
    enforced_schemas: dict[str, Any] | None = None
    runtime_provenance: dict[str, Any] | None = None
    preserve_request_defaults: bool = False
    expect_reasoning_usage: bool = False
    required_parser_configuration: dict[str, str] | None = None
