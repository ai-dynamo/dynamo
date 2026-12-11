# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Normalized HTTP results, response assertions, and failure attribution."""

from __future__ import annotations

import dataclasses
import json
import re
import unicodedata
from collections import Counter
from typing import Any

from benchmarks.tool_calling.model_tests.case import Case

from .request_policy import effective_tool_policy
from .schema_validation import SchemaValidationUnavailable
from .schema_validation import validate_json_schema as validate_full_schema


@dataclasses.dataclass
class ChatResult:
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    finish_reason: str | None = None
    response_id: str = ""
    model: str = ""
    created: int | None = None
    usage: dict[str, Any] | None = None
    chunk_count: int = 0
    ttft_ms: float | None = None
    latency_ms: float = 0.0
    raw_response: Any = None
    parse_errors: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    warnings: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    api: str = "chat_completions"
    response_status: str | None = None
    request_payload: dict[str, Any] | None = None


RAW_TOOL_MARKERS = (
    "<｜DSML｜",
    "</｜DSML｜",
    "<|DSML|",
    "</|DSML|",
    "<|tool_call",
    "<|tool_calls",
    "<tool_call|>",
    '<|"|>',
    "<|tool▁call",
    "<|tool▁calls",
    "<|channel>",
    "<channel|>",
    "<｜tool",
    "<｜tool▁call",
    "<｜tool▁calls",
    "<tool_call",
    "</tool_call>",
    "<minimax:tool_call>",
    "</minimax:tool_call>",
    "<invoke ",
    "</invoke>",
    "<parameter ",
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
    "[TOOL_CALLS]",
    "[/TOOL_CALLS]",
    "]<]minimax[>[",
    "<|channel|>",
    "<|constrain|>",
    "<|message|>",
    "<|call|>",
)
DASH_EQUIVALENTS = str.maketrans(
    {
        "\N{HYPHEN}": "-",
        "\N{NON-BREAKING HYPHEN}": "-",
        "\N{FIGURE DASH}": "-",
        "\N{EN DASH}": "-",
        "\N{EM DASH}": "-",
        "\N{HORIZONTAL BAR}": "-",
        "\N{MINUS SIGN}": "-",
        "\N{SMALL EM DASH}": "-",
        "\N{SMALL HYPHEN-MINUS}": "-",
        "\N{FULLWIDTH HYPHEN-MINUS}": "-",
    }
)
# Reasoning delimiters that must never reach assistant content. Tool markers
# live in RAW_TOOL_MARKERS; these are the thinking-block equivalents.
RAW_REASONING_MARKERS = (
    "<think>",
    "</think>",
    "<|channel>thought",
    "<mm:think>",
    "</mm:think>",
    "◁think▷",
    "◁/think▷",
)
# Phrases a thinking block opens with. Used only as a heuristic for
# thinking-disabled cases whose content should be empty (a forced tool call).
REASONING_PHRASES = (
    "the user wants",
    "the user is asking",
    "the user asked",
    "i need to",
    "let me ",
    "let's ",
    "first, i",
    "i will call",
    "i should call",
    "okay, the user",
)
FAILURE_CATEGORIES = (
    "dynamo_api",
    "infrastructure",
    "model_quality",
    "unclassified",
)
# Fine-grained failure subcategories. Each is owned by exactly one category
# above; the precedence order decides the primary subcategory of a record.
FAILURE_SUBCATEGORIES = {
    "infrastructure": ("transport", "server_error", "rate_limited"),
    "dynamo_api": (
        "request_validation",
        "response_shape",
        "finish_reason",
        "tool_choice_enforcement",
        "tool_call_identity",
        "argument_encoding",
        "marker_leak",
        "reasoning_routing",
    ),
    "model_quality": (
        "tool_selection",
        "argument_values",
        "context_leak",
        "content_quality",
        "agent_loop",
    ),
    "unclassified": ("probe", "unknown_kind"),
}
ERROR_KIND_SUBCATEGORIES = {
    # dynamo_api
    "unexpected_http_status": "request_validation",
    "missing_choice": "response_shape",
    "malformed_choice": "response_shape",
    "malformed_message": "response_shape",
    "malformed_tool_calls": "response_shape",
    "malformed_sse": "response_shape",
    "malformed_stream_choices": "response_shape",
    "malformed_stream_choice": "response_shape",
    "malformed_stream_delta": "response_shape",
    "malformed_stream_tool_delta": "response_shape",
    "malformed_reasoning": "response_shape",
    "stream_json_decode": "response_shape",
    "usage_missing": "response_shape",
    "usage_inconsistent": "response_shape",
    "finish_tool_calls_without_calls": "finish_reason",
    "missing_tool_id": "tool_call_identity",
    "duplicate_tool_ids": "tool_call_identity",
    "tool_id_changed": "tool_call_identity",
    "tool_id_reused_from_history": "tool_call_identity",
    "tool_name_changed": "tool_call_identity",
    "missing_function_name": "tool_call_identity",
    "wrong_tool_type": "tool_call_identity",
    "empty_arguments": "argument_encoding",
    "invalid_arguments_json": "argument_encoding",
    "arguments_not_object": "argument_encoding",
    "argument_stringified_scalar": "argument_encoding",
    "tool_marker_leaked_to_content": "marker_leak",
    "tool_marker_leaked_to_reasoning": "marker_leak",
    "reserved_marker_leaked_to_content": "marker_leak",
    "reserved_marker_leaked_to_reasoning": "marker_leak",
    "reasoning_marker_leaked_to_content": "marker_leak",
    "tool_call_json_leaked_to_content": "marker_leak",
    "unexpected_reasoning_content": "reasoning_routing",
    "unexpected_reasoning_tokens": "reasoning_routing",
    "reasoning_dropped": "reasoning_routing",
    "reasoning_text_in_content": "reasoning_routing",
    "reasoning_mismatch": "reasoning_routing",
    "reasoning_mangled_function_text": "reasoning_routing",
    "reasoning_only_response": "reasoning_routing",
    "empty_response": "reasoning_routing",
    # model_quality
    "too_few_tool_calls": "tool_selection",
    "wrong_tool_call_count": "tool_selection",
    "missing_expected_tool": "tool_selection",
    "unknown_tool_name": "tool_selection",
    "too_few_distinct_tools": "tool_selection",
    "unexpected_tool_calls": "tool_selection",
    "schema_validation": "argument_values",
    "missing_expected_argument_fragment": "argument_values",
    "missing_expected_argument_value": "argument_values",
    "context_leak_to_content": "context_leak",
    "context_leak_to_reasoning": "context_leak",
    "context_leak_to_tool_arguments": "context_leak",
    "missing_content": "content_quality",
    "unexpected_content": "content_quality",
    "content_pattern_mismatch": "content_quality",
    "content_json_decode": "content_quality",
    "unexpected_content_json": "content_quality",
    "missing_expected_content_fragment": "content_quality",
    "content_order_mismatch": "content_quality",
    "missing_reasoning_content": "content_quality",
    "agent_loop_ended_with_tool_calls": "agent_loop",
    "agent_loop_missing_final_content": "agent_loop",
    "agent_loop_no_final_response": "agent_loop",
    "missing_expected_final_content_fragment": "agent_loop",
    "missing_expected_executed_tool": "agent_loop",
    # infrastructure / unclassified
    "request_error": "transport",
    "probe_exception": "probe",
    "schema_unverifiable": "probe",
    "capability_unavailable": "probe",
    "stream_error": "server_error",
    "responses_error": "server_error",
    "stream_incomplete": "response_shape",
    "malformed_stream_chunk": "response_shape",
    "tool_policy_violation": "tool_choice_enforcement",
    "enforced_schema_violation": "argument_encoding",
    "responses_status": "response_shape",
    "responses_shape": "response_shape",
    "responses_stream_incomplete": "response_shape",
    "responses_event_mismatch": "response_shape",
    "responses_item_mismatch": "tool_call_identity",
    "responses_arguments_mismatch": "argument_encoding",
    "responses_duplicate_event": "response_shape",
}
UNCLASSIFIED_ERROR_KINDS = frozenset(
    {"probe_exception", "schema_unverifiable", "capability_unavailable"}
)
INFRASTRUCTURE_ERROR_KINDS = frozenset(
    {"request_error", "stream_error", "responses_error"}
)
DYNAMO_API_ERROR_KINDS = frozenset(
    {
        "tool_policy_violation",
        "enforced_schema_violation",
        "stream_incomplete",
        "malformed_stream_chunk",
        "responses_status",
        "responses_shape",
        "responses_stream_incomplete",
        "responses_event_mismatch",
        "responses_item_mismatch",
        "responses_arguments_mismatch",
        "responses_duplicate_event",
        "arguments_not_object",
        "duplicate_tool_ids",
        "empty_arguments",
        "finish_tool_calls_without_calls",
        "invalid_arguments_json",
        "malformed_choice",
        "malformed_message",
        "malformed_sse",
        "malformed_stream_choice",
        "malformed_stream_choices",
        "malformed_stream_delta",
        "malformed_stream_tool_delta",
        "malformed_tool_calls",
        "malformed_reasoning",
        "missing_choice",
        "missing_function_name",
        "missing_tool_id",
        "reasoning_mangled_function_text",
        "reasoning_mismatch",
        "reasoning_only_response",
        "empty_response",
        "argument_stringified_scalar",
        "tool_call_json_leaked_to_content",
        "tool_id_reused_from_history",
        "unexpected_http_status",
        "usage_missing",
        "usage_inconsistent",
        "stream_json_decode",
        "tool_id_changed",
        "tool_name_changed",
        "unexpected_reasoning_content",
        "unexpected_reasoning_tokens",
        "reasoning_dropped",
        "reasoning_text_in_content",
        "wrong_tool_type",
    }
)
MODEL_QUALITY_ERROR_KINDS = frozenset(
    {
        "agent_loop_ended_with_tool_calls",
        "agent_loop_missing_final_content",
        "agent_loop_no_final_response",
        "content_json_decode",
        "content_order_mismatch",
        "content_pattern_mismatch",
        "context_leak_to_content",
        "context_leak_to_reasoning",
        "context_leak_to_tool_arguments",
        "missing_content",
        "missing_reasoning_content",
        "schema_validation",
        "too_few_distinct_tools",
        "too_few_tool_calls",
        "unexpected_content",
        "unexpected_content_json",
        "unknown_tool_name",
        "wrong_tool_call_count",
    }
)


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _argument_string_literals(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, dict):
        values = value.values()
    elif isinstance(value, list):
        values = value
    else:
        return ()
    return tuple(
        literal for item in values for literal in _argument_string_literals(item)
    )


def _normalize_string_values(value: Any) -> Any:
    """Normalize prose-like string leaves without weakening typed values."""
    if isinstance(value, str):
        normalized = value.casefold().rstrip()
        if normalized.endswith((".", "!")):
            return normalized[:-1]
        return normalized
    if isinstance(value, dict):
        return {key: _normalize_string_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize_string_values(item) for item in value]
    return value


def trunc(value: Any, max_chars: int) -> Any:
    text = json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= max_chars:
        return value
    return {
        "truncated": True,
        "original_chars": len(text),
        "json_prefix": text[:max_chars],
    }


def compact_text(text: str) -> str:
    return re.sub(r"\s+", "", text)


def lower_json_blob(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True).lower()


def error(kind: str, message: str, **details: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"kind": kind, "message": message}
    if details:
        out["details"] = details
    return out


def tool_definitions(
    tools: tuple[dict[str, Any], ...],
    namespace: str | None = None,
) -> dict[tuple[str | None, str], dict[str, Any]]:
    definitions = {}
    for tool in tools:
        if tool.get("type") == "namespace":
            definitions.update(
                tool_definitions(tuple(tool.get("tools") or ()), tool.get("name"))
            )
            continue
        fn = tool.get("function") or tool
        name = fn.get("name")
        if isinstance(name, str):
            identity = (namespace or tool.get("namespace") or fn.get("namespace"), name)
            definitions[identity] = fn
    return definitions


def validate_json_schema(
    value: Any,
    schema: Any,
    path: str = "$",
) -> list[str]:
    return validate_full_schema(value, schema, path)


def find_stringified_scalars(
    value: Any, schema: dict[str, Any], path: str = "$"
) -> list[tuple[str, str, str]]:
    """Find string values standing in for a typed scalar the schema requires.

    A parser that emits ``"3"`` for an integer parameter, or ``"true"`` for a
    boolean, is a Dynamo typing defect rather than a model mistake. Returns
    ``(path, expected_type, raw_string)`` for every such value.
    """
    findings: list[tuple[str, str, str]] = []
    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        if "string" in schema_type:
            return findings
        scalar_types = [t for t in schema_type if t in ("integer", "number", "boolean")]
        schema_type = scalar_types[0] if len(scalar_types) == 1 else None
    if isinstance(value, str) and schema_type in ("integer", "number", "boolean"):
        text = value.strip()
        looks_typed = (
            (schema_type == "boolean" and text.lower() in ("true", "false"))
            or (schema_type == "integer" and re.fullmatch(r"[+-]?\d+", text))
            or (
                schema_type == "number"
                and re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", text)
            )
        )
        if looks_typed:
            findings.append((path, schema_type, value))
        return findings
    if schema_type == "object" and isinstance(value, dict):
        for key, subschema in (schema.get("properties") or {}).items():
            if key in value and isinstance(subschema, dict):
                findings.extend(
                    find_stringified_scalars(value[key], subschema, f"{path}.{key}")
                )
    if schema_type == "array" and isinstance(value, list):
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                findings.extend(
                    find_stringified_scalars(item, item_schema, f"{path}[{idx}]")
                )
    return findings


def history_tool_call_ids(messages: tuple[dict[str, Any], ...]) -> set[str]:
    """Collect tool-call IDs already used by assistant turns in the request."""
    ids: set[str] = set()
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        for tc in message.get("tool_calls") or []:
            if isinstance(tc, dict) and tc.get("id"):
                ids.add(str(tc["id"]))
    return ids


def find_tool_call_json_leaks(content: str, tool_names: list[str]) -> list[str]:
    """Find OpenAI-shaped tool-call JSON for a known tool inside assistant content.

    A parallel call that the streaming jail failed to re-capture surfaces as
    ``{"name": "get_weather", "arguments": ...}`` text in ``content``.
    """
    if not content:
        return []
    leaked: list[str] = []
    for name in tool_names:
        if re.search(r'"name"\s*:\s*"' + re.escape(name) + r'"', content):
            leaked.append(name)
    return leaked


def looks_like_reasoning(content: str) -> bool:
    """Heuristic: long prose that opens like a thinking block."""
    text = content.strip()
    if len(text) < 120:
        return False
    head = text[:400].casefold()
    return any(phrase in head for phrase in REASONING_PHRASES)


def reported_reasoning_tokens(usage: Any) -> int | None:
    """Return usage.completion_tokens_details.reasoning_tokens when present."""
    if not isinstance(usage, dict):
        return None
    details = usage.get("completion_tokens_details")
    if not isinstance(details, dict):
        return None
    value = details.get("reasoning_tokens")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def validate_usage(usage: Any) -> list[dict[str, Any]]:
    """Check the OpenAI usage block is present, integral, and self-consistent."""
    if not isinstance(usage, dict):
        return [error("usage_missing", "response has no usage object")]
    counts: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            return [
                error(
                    "usage_inconsistent",
                    f"usage.{key} is not a non-negative integer: {value!r}",
                    usage=usage,
                )
            ]
        counts[key] = value
    problems: list[dict[str, Any]] = []
    if counts["prompt_tokens"] == 0 or counts["completion_tokens"] == 0:
        problems.append(
            error("usage_inconsistent", "usage reports zero tokens", usage=usage)
        )
    if counts["total_tokens"] != counts["prompt_tokens"] + counts["completion_tokens"]:
        problems.append(
            error(
                "usage_inconsistent",
                "usage.total_tokens != prompt_tokens + completion_tokens",
                usage=usage,
            )
        )
    return problems


def type_matches(value: Any, schema_type: str) -> bool:
    if schema_type == "object":
        return isinstance(value, dict)
    if schema_type == "array":
        return isinstance(value, list)
    if schema_type == "string":
        return isinstance(value, str)
    if schema_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if schema_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if schema_type == "boolean":
        return isinstance(value, bool)
    if schema_type == "null":
        return value is None
    return True


def case_request_payload(
    case: Case, result: ChatResult | None = None
) -> dict[str, Any]:
    if result is not None and result.request_payload is not None:
        return result.request_payload
    return {
        "tools": list(case.tools),
        "tool_choice": case.tool_choice,
        "parallel_tool_calls": case.parallel_tool_calls,
        **(case.request_overrides or {}),
    }


def _tool_choice_requires_call(case: Case, result: ChatResult | None = None) -> bool:
    return effective_tool_policy(case_request_payload(case, result)).requires_call


def _error_failure_category(
    case: Case, result: ChatResult, finding: dict[str, Any]
) -> str:
    kind = str(finding.get("kind") or "")
    details = finding.get("details") or {}

    if kind in INFRASTRUCTURE_ERROR_KINDS:
        return "infrastructure"
    if kind == "http_error":
        status = details.get("status") if isinstance(details, dict) else None
        if not isinstance(status, int) or status in {408, 429} or status >= 500:
            return "infrastructure"
        return "dynamo_api"
    if kind in UNCLASSIFIED_ERROR_KINDS:
        return "unclassified"

    if kind in DYNAMO_API_ERROR_KINDS or "marker_leaked" in kind:
        return "dynamo_api"
    if kind == "unexpected_finish_reason":
        if result.finish_reason is None:
            return "dynamo_api"
        if _tool_choice_requires_call(case, result) and not result.tool_calls:
            return "dynamo_api"
        if result.finish_reason == "tool_calls":
            # The frontend synthesizes tool_calls; when the case forbids it
            # (for example a truncated call), the label is a Dynamo defect.
            return "dynamo_api"
        return "model_quality"
    if kind == "unexpected_tool_calls":
        mode = effective_tool_policy(case_request_payload(case, result)).mode
        return "dynamo_api" if mode == "none" else "model_quality"
    if kind in MODEL_QUALITY_ERROR_KINDS or kind.startswith(
        ("missing_expected_", "too_few_")
    ):
        return "model_quality"
    return "unclassified"


def _error_failure_subcategory(
    case: Case, result: ChatResult, finding: dict[str, Any], category: str
) -> str:
    """Name the fine-grained failure class of one finding within its category."""
    kind = str(finding.get("kind") or "")
    details = finding.get("details") or {}

    if kind == "http_error":
        status = details.get("status") if isinstance(details, dict) else None
        if isinstance(status, int) and status in {408, 429}:
            return "rate_limited"
        if category == "infrastructure":
            return "server_error"
        return "request_validation"
    if kind == "unexpected_finish_reason":
        if result.finish_reason is None:
            return "response_shape"
        if _tool_choice_requires_call(case, result) and not result.tool_calls:
            return "tool_choice_enforcement"
        if (
            effective_tool_policy(case_request_payload(case, result)).mode == "none"
            and result.tool_calls
        ):
            return "tool_choice_enforcement"
        return "finish_reason" if category == "dynamo_api" else "tool_selection"
    if kind == "unexpected_tool_calls" and category == "dynamo_api":
        return "tool_choice_enforcement"
    if "marker_leaked" in kind:
        return "marker_leak"
    subcategory = ERROR_KIND_SUBCATEGORIES.get(kind)
    if subcategory is None:
        if kind.startswith(("missing_expected_", "too_few_")):
            return "tool_selection"
        return "unknown_kind"
    if subcategory not in FAILURE_SUBCATEGORIES.get(category, ()):
        # The kind is known but its ownership was overridden above; keep the
        # record classifiable rather than inventing a cross-category label.
        return FAILURE_SUBCATEGORIES[category][0]
    return subcategory


def classify_failure_detail(
    case: Case, result: ChatResult, errors: list[dict[str, Any]]
) -> tuple[str | None, str | None]:
    """Return the primary (category, subcategory) of a failed request."""
    if not errors:
        return None, None
    classified = [
        (_error_failure_category(case, result, finding), finding) for finding in errors
    ]
    categories = {category for category, _ in classified}
    primary = "unclassified"
    for category in (
        "infrastructure",
        "dynamo_api",
        "unclassified",
        "model_quality",
    ):
        if category in categories:
            primary = category
            break
    subcategories = {
        _error_failure_subcategory(case, result, finding, category)
        for category, finding in classified
        if category == primary
    }
    for subcategory in FAILURE_SUBCATEGORIES[primary]:
        if subcategory in subcategories:
            return primary, subcategory
    return primary, FAILURE_SUBCATEGORIES[primary][-1]


def classify_failure(
    case: Case, result: ChatResult, errors: list[dict[str, Any]]
) -> str | None:
    """Assign one primary ownership category to a failed request."""
    return classify_failure_detail(case, result, errors)[0]


def decode_tool_args(
    tc: dict[str, Any],
    errors: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
    *,
    allow_partial: bool = False,
) -> dict[str, Any] | None:
    fn = tc.get("function") or {}
    args_str = fn.get("arguments", "")
    if not isinstance(args_str, str) or (not args_str and not allow_partial):
        errors.append(
            error("empty_arguments", f"{fn.get('name') or '<unknown>'} has empty args")
        )
        return None
    try:
        args = json.loads(args_str)
    except json.JSONDecodeError as exc:
        if allow_partial:
            warnings.append(
                error(
                    "tool_call_truncated",
                    "The final tool call reached the token limit with incomplete arguments.",
                    tool_name=fn.get("name"),
                )
            )
            return None
        errors.append(
            error(
                "invalid_arguments_json",
                f"{fn.get('name') or '<unknown>'} arguments are not JSON: {exc}",
                arguments=args_str,
            )
        )
        return None
    if not isinstance(args, dict):
        errors.append(
            error(
                "arguments_not_object",
                f"{fn.get('name') or '<unknown>'} arguments decoded to {type(args).__name__}",
                arguments=args,
            )
        )
        return None

    # Some deployments emit functions.<name>:<index> IDs. Accept OpenAI call_* IDs
    # too, because proxies may normalize IDs after parser extraction.
    tc_id = str(tc.get("id") or "")
    name = str(fn.get("name") or "")
    if tc_id and not re.match(r"^(functions\.)?[\w.\-]+:\d+$|^call_[\w\-]+$", tc_id):
        warnings.append(
            error(
                "unexpected_tool_id_format",
                f"tool id {tc_id!r} is not in an expected OpenAI-compatible shape",
                tool_name=name,
            )
        )

    return args


def find_reasoning_corruption(
    reasoning: str,
    decoded_calls: list[tuple[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    if not reasoning:
        return []
    compact_reasoning = compact_text(reasoning)
    findings: list[dict[str, Any]] = []

    for tool_name, args in decoded_calls:
        if len(tool_name) < 5:
            continue
        string_values = [
            value
            for value in flatten_values(args)
            if isinstance(value, str) and len(value) >= 4
        ]
        for value in string_values:
            compact_value = compact_text(value)
            if len(compact_value) < 4:
                continue
            value_prefix = compact_value[: min(16, len(compact_value))]
            for prefix_len in range(4, len(tool_name)):
                bad_join = f"{tool_name[:prefix_len]}{value_prefix}"
                if bad_join in compact_reasoning:
                    findings.append(
                        error(
                            "reasoning_mangled_function_text",
                            (
                                "reasoning appears to splice a truncated function "
                                "name directly into an argument value"
                            ),
                            tool_name=tool_name,
                            argument_value=value,
                            suspicious_fragment=bad_join,
                        )
                    )
                    break
    return findings


def flatten_values(value: Any) -> list[Any]:
    if isinstance(value, dict):
        out: list[Any] = []
        for item in value.values():
            out.extend(flatten_values(item))
        return out
    if isinstance(value, list):
        out = []
        for item in value:
            out.extend(flatten_values(item))
        return out
    return [value]


def validate_agent_final(
    case: Case, final_result: ChatResult | None
) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    if final_result is None:
        errors.append(
            error(
                "agent_loop_no_final_response",
                f"no final response after {case.max_agent_turns} turn(s)",
            )
        )
        return errors

    if final_result.finish_reason == "tool_calls":
        errors.append(
            error(
                "agent_loop_ended_with_tool_calls",
                "agent loop exhausted while model still requested tool calls",
            )
        )

    if not (final_result.content or "").strip():
        errors.append(
            error("agent_loop_missing_final_content", "final answer is empty")
        )

    final_content = normalize_content_for_match(final_result.content or "")
    for fragment in case.expected_final_content_fragments:
        if normalize_content_for_match(fragment) not in final_content:
            errors.append(
                error(
                    "missing_expected_final_content_fragment",
                    f"expected final answer to contain {fragment!r}",
                )
            )
    return errors


def normalize_content_for_match(value: str) -> str:
    """Normalize harmless Unicode variants before natural-language matching."""
    return unicodedata.normalize("NFKC", value).casefold().translate(DASH_EQUIVALENTS)


def validate_executed_tools(
    case: Case, executed_tool_calls: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    expected_counter = Counter(case.expected_executed_tool_names)
    actual_counter = Counter(call["name"] for call in executed_tool_calls)
    for expected_name, expected_count in expected_counter.items():
        actual_count = actual_counter.get(expected_name, 0)
        if actual_count < expected_count:
            errors.append(
                error(
                    "missing_expected_executed_tool",
                    (
                        f"expected at least {expected_count} executed call(s) to "
                        f"{expected_name}, got {actual_count}"
                    ),
                    executed=[call["name"] for call in executed_tool_calls],
                )
            )
    return errors


def validate_result(
    case: Case, result: ChatResult
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    errors = list(result.parse_errors)
    warnings = list(result.warnings)
    allowed_finish = set(case.expected_finish_reasons)
    request_payload = case_request_payload(case, result)
    policy = effective_tool_policy(request_payload)
    truncated_stream = (
        request_payload.get("stream") is True
        and result.finish_reason == "length"
        and "length" in allowed_finish
    )

    if (
        result.api == "responses"
        and result.response_status not in case.expected_response_statuses
    ):
        errors.append(
            error(
                "responses_status",
                f"Responses status {result.response_status!r} is not one of {case.expected_response_statuses!r}",
            )
        )
    if policy.max_calls is not None and len(result.tool_calls) > policy.max_calls:
        errors.append(
            error(
                "tool_policy_violation",
                "parallel_tool_calls=false returned more than one tool call",
                call_count=len(result.tool_calls),
            )
        )
    if (
        policy.requires_call
        and not result.tool_calls
        and result.finish_reason not in (None, "length")
    ):
        errors.append(
            error("tool_policy_violation", "required tool choice returned no tool call")
        )

    if result.finish_reason not in allowed_finish:
        errors.append(
            error(
                "unexpected_finish_reason",
                f"finish_reason={result.finish_reason!r}, expected {sorted(allowed_finish)}",
            )
        )

    if result.finish_reason == "tool_calls" and not result.tool_calls:
        errors.append(
            error(
                "finish_tool_calls_without_calls",
                "finish_reason=tool_calls but no calls",
            )
        )

    if result.finish_reason != "tool_calls" and result.tool_calls:
        warnings.append(
            error(
                "tool_calls_with_non_tool_finish",
                f"tool calls present with finish_reason={result.finish_reason!r}",
            )
        )

    if case.expect_no_tool_calls:
        if result.tool_calls:
            errors.append(
                error(
                    "unexpected_tool_calls",
                    f"expected no tool calls, got {len(result.tool_calls)}",
                )
            )
    else:
        if len(result.tool_calls) < case.min_tool_calls:
            errors.append(
                error(
                    "too_few_tool_calls",
                    f"expected at least {case.min_tool_calls}, got {len(result.tool_calls)}",
                )
            )

    if (
        case.exact_tool_calls is not None
        and len(result.tool_calls) != case.exact_tool_calls
    ):
        errors.append(
            error(
                "wrong_tool_call_count",
                f"expected exactly {case.exact_tool_calls}, got {len(result.tool_calls)}",
            )
        )

    names = []
    decoded_calls: list[tuple[str, dict[str, Any]]] = []
    effective_tools = tuple(request_payload.get("tools") or ())
    declared_tools = tool_definitions(effective_tools)
    schemas = {
        identity: {} if fn.get("parameters") is None else fn["parameters"]
        for identity, fn in declared_tools.items()
    }
    ids = []

    for idx, tc in enumerate(result.tool_calls):
        if tc.get("type") != "function":
            errors.append(
                error("wrong_tool_type", f"tool call {idx} type is {tc.get('type')!r}")
            )

        tc_id = tc.get("id") or ""
        if not tc_id:
            errors.append(error("missing_tool_id", f"tool call {idx} is missing id"))
        ids.append(tc_id)

        fn = tc.get("function") or {}
        name = fn.get("name") or ""
        if not name:
            errors.append(
                error("missing_function_name", f"tool call {idx} missing name")
            )
            continue
        names.append(name)
        namespace = tc.get("namespace") or fn.get("namespace")
        identity = (namespace, name)
        if not policy.allows(name, namespace):
            errors.append(
                error(
                    "tool_policy_violation",
                    f"tool {name!r} is not allowed by tool_choice",
                    allowed_names=sorted(policy.allowed_names),
                )
            )

        if schemas and identity not in schemas:
            errors.append(
                error(
                    "unknown_tool_name",
                    f"tool call {idx} used unknown function {name!r}",
                    known=sorted(
                        f"{ns}.{leaf}" if ns else leaf for ns, leaf in schemas
                    ),
                )
            )

        args = decode_tool_args(
            tc,
            errors,
            warnings,
            allow_partial=truncated_stream and idx == len(result.tool_calls) - 1,
        )
        if args is None:
            continue
        decoded_calls.append((name, args))

        if case.validate_schema and identity in schemas:
            schema = schemas[identity]
            stringified = (
                find_stringified_scalars(args, schema)
                if isinstance(schema, dict)
                else []
            )
            stringified_paths = {path for path, _, _ in stringified}
            for path, expected_type, raw in stringified:
                errors.append(
                    error(
                        "argument_stringified_scalar",
                        f"{path}: expected {expected_type}, got string {raw!r}",
                        tool_name=name,
                        expected_type=expected_type,
                    )
                )
            try:
                schema_errors = validate_json_schema(args, schema)
                enforced_schema = None
                if case.schema_mode == "off":
                    pass
                elif case.schema_mode == "strict":
                    enforced_schema = schema
                elif (
                    case.enforced_schemas is not None and name in case.enforced_schemas
                ):
                    enforced_schema = case.enforced_schemas[name]
                elif declared_tools[identity].get("strict") is True:
                    enforced_schema = schema
                enforced_errors = (
                    validate_json_schema(args, enforced_schema)
                    if enforced_schema is not None
                    else []
                )
            except SchemaValidationUnavailable as exc:
                errors.append(error("schema_unverifiable", str(exc), tool_name=name))
                continue
            for schema_error in enforced_errors:
                errors.append(
                    error("enforced_schema_violation", schema_error, tool_name=name)
                )
            for schema_error in schema_errors:
                problem_path = schema_error.split(":", 1)[0]
                if problem_path in stringified_paths or schema_error in enforced_errors:
                    continue
                errors.append(error("schema_validation", schema_error, tool_name=name))

    nonempty_ids = [tc_id for tc_id in ids if tc_id]
    if len(nonempty_ids) != len(set(nonempty_ids)):
        errors.append(
            error("duplicate_tool_ids", "tool call IDs are not unique", ids=ids)
        )
    reused_ids = sorted(set(nonempty_ids) & history_tool_call_ids(case.messages))
    if reused_ids:
        errors.append(
            error(
                "tool_id_reused_from_history",
                "tool call IDs repeat IDs already used earlier in the conversation",
                ids=reused_ids,
            )
        )

    leaked_names = find_tool_call_json_leaks(
        result.content or "", sorted({name for _, name in schemas})
    )
    if leaked_names:
        errors.append(
            error(
                "tool_call_json_leaked_to_content",
                "assistant content contains tool-call JSON for a known tool",
                tool_names=leaked_names,
            )
        )

    expected_counter = Counter(case.expected_tool_names)
    actual_counter = Counter(names)
    for expected_name, expected_count in expected_counter.items():
        actual_count = actual_counter.get(expected_name, 0)
        if actual_count < expected_count:
            errors.append(
                error(
                    "missing_expected_tool",
                    (
                        f"expected at least {expected_count} call(s) to {expected_name}, "
                        f"got {actual_count}"
                    ),
                    actual_names=names,
                )
            )

    if case.expected_tool_calls:

        def canonical_arguments(arguments: Any) -> str:
            if case.normalize_argument_strings:
                arguments = _normalize_string_values(arguments)
            return json_dumps(arguments)

        expected_calls = Counter(
            (
                str(call.get("name") or ""),
                canonical_arguments(call.get("arguments") or {}),
            )
            for call in case.expected_tool_calls
        )
        actual_calls = Counter(
            (name, canonical_arguments(arguments)) for name, arguments in decoded_calls
        )
        if actual_calls != expected_calls:
            errors.append(
                error(
                    "unexpected_tool_calls",
                    "decoded tool calls did not exactly match the expected calls",
                    expected=[
                        {
                            "name": name,
                            "arguments": json.loads(arguments),
                            "count": count,
                        }
                        for (name, arguments), count in expected_calls.items()
                    ],
                    actual=[
                        {
                            "name": name,
                            "arguments": json.loads(arguments),
                            "count": count,
                        }
                        for (name, arguments), count in actual_calls.items()
                    ],
                )
            )

    if case.min_distinct_tool_names is not None:
        distinct = set(names)
        if len(distinct) < case.min_distinct_tool_names:
            errors.append(
                error(
                    "too_few_distinct_tools",
                    (
                        f"expected at least {case.min_distinct_tool_names} distinct "
                        f"tools, got {sorted(distinct)}"
                    ),
                )
            )

    for fragment in case.forbidden_arg_fragments:
        lower_fragment = fragment.lower()
        for tool_name, args in decoded_calls:
            if lower_fragment in lower_json_blob(args):
                errors.append(
                    error(
                        "context_leak_to_tool_arguments",
                        f"forbidden context fragment {fragment!r} appeared in {tool_name} arguments",
                        tool_name=tool_name,
                        forbidden_fragment=fragment,
                    )
                )

    for tool_name, fragments in case.forbidden_arg_fragments_by_tool:
        for actual_name, args in decoded_calls:
            if actual_name != tool_name:
                continue
            args_blob = lower_json_blob(args)
            for fragment in fragments:
                if fragment.lower() in args_blob:
                    errors.append(
                        error(
                            "context_leak_to_tool_arguments",
                            (
                                f"forbidden context fragment {fragment!r} appeared "
                                f"in {tool_name} arguments"
                            ),
                            tool_name=tool_name,
                            forbidden_fragment=fragment,
                        )
                    )

    arg_blob = lower_json_blob([args for _, args in decoded_calls])
    content_blob = (result.content or "").lower()
    for fragment in case.expected_arg_fragments:
        lower_fragment = fragment.lower()
        if lower_fragment not in arg_blob and lower_fragment not in content_blob:
            errors.append(
                error(
                    "missing_expected_argument_fragment",
                    f"expected fragment {fragment!r} in decoded args or content",
                )
            )

    for tool_name, arg_name, expected_value in case.expected_arg_values:
        matched = False
        for actual_name, args in decoded_calls:
            if actual_name != tool_name:
                continue
            if args.get(arg_name) == expected_value:
                matched = True
                break
        if not matched:
            errors.append(
                error(
                    "missing_expected_argument_value",
                    (
                        f"expected {tool_name}.{arg_name}={expected_value!r} "
                        "in decoded tool arguments"
                    ),
                )
            )

    if case.expect_content and not (result.content or "").strip():
        errors.append(error("missing_content", "expected non-empty assistant content"))

    stripped_content = (result.content or "").strip()
    if case.expected_content is not None and stripped_content != case.expected_content:
        errors.append(
            error(
                "unexpected_content",
                (f"content={stripped_content!r}, expected {case.expected_content!r}"),
            )
        )

    if (
        case.content_pattern is not None
        and re.fullmatch(case.content_pattern, stripped_content) is None
    ):
        errors.append(
            error(
                "content_pattern_mismatch",
                (
                    f"content={stripped_content!r} did not match "
                    f"/{case.content_pattern}/"
                ),
            )
        )

    if case.expected_json is not None:
        try:
            decoded_content = json.loads(stripped_content)
        except json.JSONDecodeError as exc:
            errors.append(
                error(
                    "content_json_decode",
                    f"assistant content is not valid JSON: {exc}",
                )
            )
        else:
            if decoded_content != case.expected_json:
                errors.append(
                    error(
                        "unexpected_content_json",
                        "assistant JSON did not match the expected value",
                        expected=case.expected_json,
                        actual=decoded_content,
                    )
                )

    if case.expect_reasoning is True and not (result.reasoning_content or "").strip():
        errors.append(
            error(
                "missing_reasoning_content",
                "thinking is enabled but reasoning_content is empty",
            )
        )
    if case.expect_reasoning is False and (result.reasoning_content or "").strip():
        errors.append(
            error(
                "unexpected_reasoning_content",
                "thinking is disabled but reasoning_content is non-empty",
            )
        )
    # Thinking disabled plus a forced call: the model has nothing to say in
    # content. Reasoning-looking prose there means the template ignored the
    # flag and the frontend folded the reasoning into content
    # (dynamo #17521 / #17578).
    if (
        case.expect_reasoning is False
        and _tool_choice_requires_call(case, result)
        and result.tool_calls
        and looks_like_reasoning(result.content or "")
    ):
        errors.append(
            error(
                "reasoning_text_in_content",
                (
                    "thinking is disabled and a tool call was forced, but content "
                    "reads like a thinking block"
                ),
                content_chars=len(result.content or ""),
            )
        )
    # An empty reasoning_content is not proof that no thinking happened: the
    # parser may have dropped or re-routed it. When the backend reports
    # reasoning tokens, they must be zero with thinking disabled.
    reasoning_tokens = reported_reasoning_tokens(result.usage)
    if (
        case.expect_reasoning is False
        and reasoning_tokens is not None
        and reasoning_tokens > 0
    ):
        errors.append(
            error(
                "unexpected_reasoning_tokens",
                (
                    "thinking is disabled but usage reports "
                    f"{reasoning_tokens} reasoning tokens"
                ),
                reasoning_tokens=reasoning_tokens,
            )
        )
    if (
        case.expect_reasoning is True
        and not (result.reasoning_content or "").strip()
        and reasoning_tokens is not None
        and reasoning_tokens > 0
    ):
        errors.append(
            error(
                "reasoning_dropped",
                (
                    f"usage reports {reasoning_tokens} reasoning tokens but "
                    "reasoning_content is empty"
                ),
                reasoning_tokens=reasoning_tokens,
            )
        )

    if case.expected_content_order:
        normalized_content = normalize_content_for_match(result.content or "")
        positions = [
            normalized_content.find(normalize_content_for_match(fragment))
            for fragment in case.expected_content_order
        ]
        if any(position < 0 for position in positions) or positions != sorted(
            positions
        ):
            errors.append(
                error(
                    "content_order_mismatch",
                    (
                        "expected content to mention "
                        f"{list(case.expected_content_order)!r} in this order"
                    ),
                    positions=positions,
                )
            )

    if case.expected_any_content_fragments:
        normalized_content = normalize_content_for_match(result.content or "")
        if not any(
            normalize_content_for_match(fragment) in normalized_content
            for fragment in case.expected_any_content_fragments
        ):
            errors.append(
                error(
                    "missing_expected_content_fragment",
                    (
                        "expected at least one response content fragment from "
                        f"{case.expected_any_content_fragments!r}"
                    ),
                )
            )

    for fragment in case.forbidden_content_fragments:
        if fragment.lower() in (result.content or "").lower():
            errors.append(
                error(
                    "context_leak_to_content",
                    f"forbidden context fragment {fragment!r} appeared in assistant content",
                    forbidden_fragment=fragment,
                )
            )

    for fragment in case.forbidden_reasoning_fragments:
        if fragment.lower() in (result.reasoning_content or "").lower():
            errors.append(
                error(
                    "context_leak_to_reasoning",
                    f"forbidden context fragment {fragment!r} appeared in reasoning_content",
                    forbidden_fragment=fragment,
                )
            )

    # A response with neither content nor tool calls is never a valid final
    # turn. Reasoning-only output means the answer was routed into the thinking
    # channel (MiniMax verifier: Error-Only-Reasoning); an entirely empty
    # message with no truncation means the frontend dropped the model output.
    if not result.tool_calls and not (result.content or "").strip():
        if (result.reasoning_content or "").strip():
            if result.finish_reason != "length":
                errors.append(
                    error(
                        "reasoning_only_response",
                        "response carries reasoning but no content and no tool calls",
                    )
                )
        elif result.finish_reason != "length" and not result.parse_errors:
            errors.append(
                error(
                    "empty_response",
                    (
                        "response has no content, reasoning, or tool calls "
                        f"(finish_reason={result.finish_reason!r})"
                    ),
                )
            )

    if case.expect_usage:
        errors.extend(validate_usage(result.usage))
    if case.expect_reasoning_usage:
        usage = result.usage if isinstance(result.usage, dict) else {}
        completion_tokens = usage.get("completion_tokens")
        if reasoning_tokens is None:
            errors.append(
                error(
                    "usage_inconsistent",
                    "usage.completion_tokens_details.reasoning_tokens is missing or is not a non-negative integer",
                )
            )
        elif (
            isinstance(completion_tokens, int)
            and not isinstance(completion_tokens, bool)
            and reasoning_tokens > completion_tokens
        ):
            errors.append(
                error(
                    "usage_inconsistent", "reasoning_tokens exceeds completion_tokens"
                )
            )
        elif (
            (result.content or "").strip()
            and reasoning_tokens == completion_tokens
            and reasoning_tokens > 0
        ):
            # The frontend can count a mixed reasoning/content chunk wholly as
            # reasoning. Public usage alone cannot establish an exact split.
            warnings.append(
                error(
                    "reasoning_usage_estimate",
                    "all completion tokens are reported as reasoning despite visible answer content",
                )
            )

    for marker in RAW_REASONING_MARKERS:
        if marker in (result.content or ""):
            errors.append(
                error(
                    "reasoning_marker_leaked_to_content",
                    f"content contains reasoning marker {marker!r}",
                )
            )

    reasoning_for_marker_checks = result.reasoning_content or ""
    if (
        case.forbidden_output_fragments
        and case.expected_tool_calls
        and len(decoded_calls) == len(result.tool_calls)
    ):
        exact_expected_calls = Counter(
            (str(call.get("name") or ""), json_dumps(call.get("arguments") or {}))
            for call in case.expected_tool_calls
        )
        exact_actual_calls = Counter(
            (name, json_dumps(arguments)) for name, arguments in decoded_calls
        )
        if exact_actual_calls == exact_expected_calls:
            # Correct calls may quote literal argument data in their reasoning.
            literals = _argument_string_literals(
                [call.get("arguments") or {} for call in case.expected_tool_calls]
            )
            for literal in sorted(set(literals), key=len, reverse=True):
                if any(
                    fragment in literal for fragment in case.forbidden_output_fragments
                ):
                    reasoning_for_marker_checks = reasoning_for_marker_checks.replace(
                        literal, "\0" * len(literal)
                    )

    for fragment in case.forbidden_output_fragments:
        if fragment in (result.content or ""):
            errors.append(
                error(
                    "reserved_marker_leaked_to_content",
                    f"content contains reserved marker {fragment!r}",
                )
            )
        if fragment in reasoning_for_marker_checks:
            errors.append(
                error(
                    "reserved_marker_leaked_to_reasoning",
                    f"reasoning contains reserved marker {fragment!r}",
                )
            )

    # Thinking often quotes the call format (`<function=...>` in backticks) before
    # the real call follows. Markup in reasoning is a leak only when an expected call
    # never reached tool_calls; otherwise it is reported as a warning.
    missed_tool_call = not case.expect_no_tool_calls and (
        len(result.tool_calls) < case.min_tool_calls
        or any(actual_counter[name] < count for name, count in expected_counter.items())
    )
    for marker in RAW_TOOL_MARKERS:
        if marker in (result.content or ""):
            errors.append(
                error("tool_marker_leaked_to_content", f"content contains {marker!r}")
            )
        if marker in (result.reasoning_content or ""):
            if missed_tool_call:
                errors.append(
                    error(
                        "tool_marker_leaked_to_reasoning",
                        f"reasoning contains {marker!r} and an expected tool call is missing",
                    )
                )
            else:
                warnings.append(
                    error(
                        "tool_marker_in_reasoning",
                        f"reasoning contains {marker!r}; no expected tool call is missing",
                    )
                )

    errors.extend(find_reasoning_corruption(result.reasoning_content, decoded_calls))
    return errors, warnings


QUALIFICATION_REASONING_MARKERS = ("</think>", "<mm:think>", "</mm:think>")


def validate_qualification_result(
    case: Case, result: ChatResult
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply the qualification marker pass after the base response checks."""
    errors, warnings = validate_result(case, result)
    raw = json.dumps(result.raw_response, sort_keys=True, ensure_ascii=False)
    for marker in QUALIFICATION_REASONING_MARKERS:
        marker_found = False
        if marker in (result.content or ""):
            marker_found = True
            errors.append(
                error(
                    "reasoning_marker_leaked_to_content",
                    f"content contains {marker!r}",
                )
            )
        if marker in (result.reasoning_content or ""):
            marker_found = True
            errors.append(
                error(
                    "reasoning_marker_leaked_to_reasoning",
                    f"reasoning contains {marker!r}",
                )
            )
        if not marker_found and marker in raw:
            errors.append(
                error(
                    "reasoning_marker_leaked_in_response",
                    f"response contains {marker!r}",
                )
            )
    return errors, warnings
