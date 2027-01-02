# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


"""Execute the Custom model-test matrix and publish its artifacts."""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import os
import random
import socket
import time
import traceback
import urllib.error
import urllib.request
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

from ..model_tests.case import Case
from ..model_tests.cases import build_cases, execute_mock_tool
from ..model_tests.families import CASE_PROFILES, model_case_profile, model_profile
from .report import (
    DEFAULT_TITLE,
    ReportWriter,
    local_timestamp,
    public_record,
    safe_slug,
    summarize,
    utc_now,
    write_static_site,
)
from .responses_adapter import build_responses_payload
from .responses_adapter import parse_nonstream as parse_responses_nonstream
from .responses_adapter import parse_stream as parse_responses_stream
from .validation import (
    ChatResult,
    classify_failure,
    classify_failure_detail,
    decode_tool_args,
    error,
    trunc,
    validate_agent_final,
    validate_executed_tools,
)
from .validation import validate_qualification_result as validate_result

DEFAULT_BASE_URL = "https://inference-api.nvidia.com/v1"
DEFAULT_OUTPUT_ROOT = str(Path(__file__).resolve().parents[1] / "custom" / "data")
DEFAULT_SITE_DIR = Path(DEFAULT_OUTPUT_ROOT) / "static-site"
DEFAULT_RUNS_ROOT = Path(DEFAULT_OUTPUT_ROOT) / "static-runs"
ALLOWED_BASE_URL_HOSTS = {
    "inference-api.nvidia.com",
    "integrate.api.nvidia.com",
}


def apply_request_contract(
    cases: Iterable[Any],
    contract: dict[str, Any],
    *,
    apply_reasoning_controls: bool = True,
) -> tuple[Any, ...]:
    enabled = contract.get("enabled", {})
    disabled = contract.get("disabled", {})
    if not isinstance(enabled, dict) or not isinstance(disabled, dict):
        raise ValueError("request contract enabled/disabled values must be objects")
    capabilities = contract.get("capabilities", [])
    provenance = contract.get("provenance", {})
    parser_configuration = contract.get("parser_configuration", {})
    schema_mode = contract.get("schema_mode")
    if not isinstance(capabilities, list) or not all(
        isinstance(value, str) for value in capabilities
    ):
        raise ValueError("request contract capabilities must be a string list")
    if not isinstance(provenance, dict):
        raise ValueError("request contract provenance must be an object")
    if not isinstance(parser_configuration, dict) or not all(
        isinstance(name, str) and isinstance(value, str)
        for name, value in parser_configuration.items()
    ):
        raise ValueError(
            "request contract parser_configuration must be a string mapping"
        )
    if schema_mode is not None and schema_mode not in ("auto", "strict", "off"):
        raise ValueError("request contract schema_mode must be auto, strict or off")
    if (
        not enabled
        and not disabled
        and not capabilities
        and not provenance
        and not parser_configuration
        and schema_mode is None
    ):
        return tuple(cases)
    result: list[Any] = []
    for case in cases:
        overrides = dict(getattr(case, "request_overrides", None) or {})
        current = overrides.get("chat_template_kwargs")
        current = dict(current) if isinstance(current, dict) else {}
        is_disabled = any(value is False for value in current.values())
        expected = disabled if is_disabled else enabled
        if apply_reasoning_controls and expected and not case.preserve_request_defaults:
            current.update(expected)
            overrides["chat_template_kwargs"] = current
        result.append(
            dataclasses.replace(
                case,
                request_overrides=overrides,
                available_capabilities=tuple(capabilities),
                runtime_provenance={
                    **provenance,
                    **(
                        {"parser_configuration": dict(parser_configuration)}
                        if parser_configuration
                        else {}
                    ),
                },
                schema_mode=case.schema_mode if schema_mode is None else schema_mode,
            )
        )
    return tuple(result)


def build_contract_cases(profile: str, contract: dict[str, Any]) -> tuple[Case, ...]:
    """Apply declared deployment facts to the model family's cases."""
    return apply_request_contract(
        build_cases(profile),
        contract,
        apply_reasoning_controls=model_profile(profile).accepts_template_controls,
    )


def normalize_tool_call(tc: Any) -> dict[str, Any]:
    if not isinstance(tc, dict):
        return {"id": "", "type": "", "function": {"name": "", "arguments": ""}}
    fn = tc.get("function")
    if not isinstance(fn, dict):
        fn = {}
    arguments = fn.get("arguments", "")
    if arguments is None:
        arguments = ""
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False)
    return {
        "id": str(tc.get("id") or ""),
        "type": str(tc.get("type") or "function"),
        "function": {
            "name": str(fn.get("name") or ""),
            "arguments": arguments,
        },
    }


def build_payload(
    case: Case,
    *,
    model: str,
    stream: bool,
    temperature: float,
    default_max_tokens: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": list(case.messages),
        "temperature": temperature,
        "stream": stream,
        "max_tokens": case.max_tokens or default_max_tokens,
    }
    if case.tools:
        payload["tools"] = list(case.tools)
    if case.tool_choice is not None:
        payload["tool_choice"] = case.tool_choice
    if case.parallel_tool_calls is not None:
        payload["parallel_tool_calls"] = case.parallel_tool_calls
    if case.request_overrides:
        payload.update(case.request_overrides)
    # An override of max_tokens=None removes the default so an alias such as
    # max_completion_tokens is the only budget the request carries.
    if "max_tokens" in payload and payload["max_tokens"] is None:
        del payload["max_tokens"]
    if "temperature" in payload and payload["temperature"] is None:
        del payload["temperature"]
    # stream_options is only valid on a streaming request; the same case runs
    # in both modes, so drop it from the nonstream payload.
    if not stream:
        payload.pop("stream_options", None)
    if case.api == "responses":
        return build_responses_payload(payload)
    if case.api != "chat_completions":
        raise ValueError(f"unknown API: {case.api!r}")
    return payload


def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None,
    timeout: float,
    extra_headers: dict[str, str],
):
    accept = "text/event-stream" if payload.get("stream") else "application/json"
    headers = {
        "Content-Type": "application/json",
        "Accept": accept,
        **extra_headers,
    }
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    return urllib.request.urlopen(req, timeout=timeout)


def response_reasoning(
    fields: dict[str, Any], parse_errors: list[dict[str, Any]]
) -> str:
    """Read compatible reasoning aliases once, retaining conflicting-field errors."""
    candidates: list[tuple[str, str]] = []
    provider = fields.get("provider_specific_fields")
    sources = [("", fields)]
    if isinstance(provider, dict):
        sources.append(("provider_specific_fields.", provider))
    for prefix, source in sources:
        for name in ("reasoning_content", "reasoning"):
            value = source.get(name)
            if value is None or value == "":
                continue
            if not isinstance(value, str):
                parse_errors.append(
                    error("malformed_reasoning", f"{prefix}{name} is not a string")
                )
                continue
            candidates.append((f"{prefix}{name}", value))
    if not candidates:
        return ""
    selected_name, selected = candidates[0]
    for name, value in candidates[1:]:
        if value != selected:
            parse_errors.append(
                error("reasoning_mismatch", f"{selected_name} differs from {name}")
            )
    return selected


def request_nonstream(
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None,
    timeout: float,
    extra_headers: dict[str, str],
) -> ChatResult:
    started = time.monotonic()
    with post_json(
        url,
        payload,
        api_key=api_key,
        timeout=timeout,
        extra_headers=extra_headers,
    ) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    latency_ms = (time.monotonic() - started) * 1000.0

    raw = json.loads(body)
    result = ChatResult(latency_ms=latency_ms, raw_response=raw)
    result.response_id = str(raw.get("id") or "")
    result.model = str(raw.get("model") or "")
    result.created = raw.get("created")
    result.usage = raw.get("usage")

    choices = raw.get("choices")
    if not isinstance(choices, list) or not choices:
        result.parse_errors.append(error("missing_choice", "response has no choices"))
        return result

    choice = choices[0]
    if not isinstance(choice, dict):
        result.parse_errors.append(error("malformed_choice", "choice is not an object"))
        return result

    result.finish_reason = choice.get("finish_reason")
    message = choice.get("message") or {}
    if not isinstance(message, dict):
        result.parse_errors.append(
            error("malformed_message", "message is not an object")
        )
        return result

    result.content = message.get("content") or ""
    result.reasoning_content = response_reasoning(message, result.parse_errors)

    raw_tool_calls = message.get("tool_calls") or []
    if raw_tool_calls and not isinstance(raw_tool_calls, list):
        result.parse_errors.append(
            error("malformed_tool_calls", "message.tool_calls is not a list")
        )
        return result
    result.tool_calls = [normalize_tool_call(tc) for tc in raw_tool_calls]
    return result


def request_stream(
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None,
    timeout: float,
    extra_headers: dict[str, str],
) -> ChatResult:
    started = time.monotonic()
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_index: dict[int, dict[str, Any]] = {}
    raw_chunks: list[Any] = []
    result = ChatResult(raw_response=raw_chunks)
    saw_done = False

    with post_json(
        url,
        payload,
        api_key=api_key,
        timeout=timeout,
        extra_headers=extra_headers,
    ) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                result.parse_errors.append(
                    error("malformed_sse", f"unexpected SSE line: {line[:120]!r}")
                )
                continue

            data = line[len("data:") :].strip()
            if data == "[DONE]":
                saw_done = True
                break

            if result.chunk_count == 0:
                result.ttft_ms = (time.monotonic() - started) * 1000.0
            result.chunk_count += 1

            try:
                chunk = json.loads(data)
            except json.JSONDecodeError as exc:
                result.parse_errors.append(
                    error("stream_json_decode", str(exc), data=data[:200])
                )
                continue

            raw_chunks.append(chunk)
            if not isinstance(chunk, dict):
                result.parse_errors.append(
                    error("malformed_stream_chunk", "SSE data is not an object")
                )
                continue
            if chunk.get("error") is not None:
                result.parse_errors.append(
                    error(
                        "stream_error",
                        "endpoint emitted an SSE error",
                        error=chunk["error"],
                    )
                )
                continue
            if isinstance(chunk.get("usage"), dict):
                result.usage = chunk["usage"]
            result.response_id = result.response_id or str(chunk.get("id") or "")
            result.model = result.model or str(chunk.get("model") or "")
            result.created = result.created or chunk.get("created")

            choices = chunk.get("choices") or []
            if not isinstance(choices, list):
                result.parse_errors.append(
                    error("malformed_stream_choices", "chunk choices is not a list")
                )
                continue

            for choice in choices:
                if not isinstance(choice, dict):
                    result.parse_errors.append(
                        error("malformed_stream_choice", "stream choice is not object")
                    )
                    continue

                if choice.get("finish_reason") is not None:
                    result.finish_reason = choice.get("finish_reason")

                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    result.parse_errors.append(
                        error("malformed_stream_delta", "stream delta is not object")
                    )
                    continue

                if delta.get("content"):
                    content_parts.append(delta["content"])
                reasoning = response_reasoning(delta, result.parse_errors)
                if reasoning:
                    reasoning_parts.append(reasoning)

                for tc_delta in delta.get("tool_calls") or []:
                    if not isinstance(tc_delta, dict):
                        result.parse_errors.append(
                            error(
                                "malformed_stream_tool_delta", "tool delta not object"
                            )
                        )
                        continue
                    idx = tc_delta.get("index")
                    if not isinstance(idx, int):
                        idx = len(tool_calls_by_index)
                    entry = tool_calls_by_index.setdefault(
                        idx,
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )

                    tc_id = tc_delta.get("id")
                    if tc_id:
                        if entry["id"] and entry["id"] != tc_id:
                            result.parse_errors.append(
                                error(
                                    "tool_id_changed",
                                    f"stream tool id changed at index {idx}",
                                    before=entry["id"],
                                    after=tc_id,
                                )
                            )
                        entry["id"] = str(tc_id)

                    if tc_delta.get("type"):
                        entry["type"] = str(tc_delta["type"])

                    fn_delta = tc_delta.get("function") or {}
                    if isinstance(fn_delta, dict):
                        fn_name = fn_delta.get("name")
                        if fn_name:
                            existing = entry["function"]["name"]
                            if existing and existing != fn_name:
                                result.parse_errors.append(
                                    error(
                                        "tool_name_changed",
                                        f"stream tool name changed at index {idx}",
                                        before=existing,
                                        after=fn_name,
                                    )
                                )
                            entry["function"]["name"] = str(fn_name)

                        if fn_delta.get("arguments"):
                            entry["function"]["arguments"] += str(fn_delta["arguments"])

    if not saw_done:
        result.parse_errors.append(
            error("stream_incomplete", "Chat stream ended without [DONE]")
        )
    result.content = "".join(content_parts)
    result.reasoning_content = "".join(reasoning_parts)
    result.tool_calls = [
        tool_calls_by_index[idx] for idx in sorted(tool_calls_by_index.keys())
    ]
    result.latency_ms = (time.monotonic() - started) * 1000.0
    return result


def assistant_message_from_result(result: ChatResult) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "assistant",
        "content": result.content or None,
    }
    if result.reasoning_content:
        # Thinking-mode tool loops may require preserving assistant
        # reasoning_content in context for follow-up tool-result turns.
        message["reasoning_content"] = result.reasoning_content
    if result.tool_calls:
        message["tool_calls"] = result.tool_calls
    return message


def request_chat(
    case: Case,
    mode: str,
    *,
    messages: list[dict[str, Any]],
    url: str,
    api_key: str | None,
    model: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    extra_headers: dict[str, str],
) -> tuple[ChatResult, dict[str, Any]]:
    stream = mode == "stream"
    payload = build_payload(
        dataclasses.replace(case, messages=tuple(messages)),
        model=model,
        stream=stream,
        temperature=temperature,
        default_max_tokens=max_tokens,
    )
    result = request_completion(
        case.api,
        url,
        payload,
        api_key=api_key,
        timeout=timeout,
        extra_headers=extra_headers,
    )
    return result, payload


def request_completion(
    api: str,
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None,
    timeout: float,
    extra_headers: dict[str, str],
) -> ChatResult:
    if api == "responses":
        responses_url = url.removesuffix("/chat/completions")
        if not responses_url.endswith("/responses"):
            responses_url += "/responses"
        started = time.monotonic()
        with post_json(
            responses_url,
            payload,
            api_key=api_key,
            timeout=timeout,
            extra_headers=extra_headers,
        ) as resp:
            fields = (
                parse_responses_stream(resp)
                if payload.get("stream")
                else parse_responses_nonstream(json.loads(resp.read().decode("utf-8")))
            )
        result = ChatResult(**fields)
        result.latency_ms = (time.monotonic() - started) * 1000.0
    elif payload.get("stream"):
        result = request_stream(
            url,
            payload,
            api_key=api_key,
            timeout=timeout,
            extra_headers=extra_headers,
        )
    else:
        result = request_nonstream(
            url,
            payload,
            api_key=api_key,
            timeout=timeout,
            extra_headers=extra_headers,
        )
    result.request_payload = payload
    return result


def _step_findings(findings: list[dict[str, Any]], step: int) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for finding in findings:
        details = dict(finding.get("details") or {})
        details["step"] = step
        output.append(
            error(
                finding["kind"],
                f"step {step}: {finding['message']}",
                **details,
            )
        )
    return output


def run_scripted_followup_case(
    case: Case,
    mode: str,
    *,
    iteration: int,
    url: str,
    api_key: str | None,
    model: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    extra_headers: dict[str, str],
    raw_chars: int,
    record_success_raw: bool,
) -> dict[str, Any]:
    """Run a deterministic two-step K3 tool-result lifecycle case."""

    started = utc_now()
    first_case = dataclasses.replace(case, scripted_followup=None)
    requests: list[dict[str, Any]] = []
    results: list[ChatResult] = []
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    try:
        first_result, first_payload = request_chat(
            first_case,
            mode,
            messages=list(first_case.messages),
            url=url,
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            extra_headers=extra_headers,
        )
        requests.append(first_payload)
        results.append(first_result)
        step_errors, step_warnings = validate_result(first_case, first_result)
        errors.extend(_step_findings(step_errors, 1))
        warnings.extend(_step_findings(step_warnings, 1))

        followup = dict(case.scripted_followup or {})
        if not errors:
            messages = list(case.messages)
            messages.append(assistant_message_from_result(first_result))
            tool_results = list(followup.get("tool_results") or ())
            pairs = list(zip(first_result.tool_calls, tool_results))
            if followup.get("reverse_results"):
                pairs.reverse()
            for tool_call, tool_result in pairs:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.get("id") or "",
                        "content": tool_result
                        if isinstance(tool_result, (str, list))
                        else json.dumps(tool_result, ensure_ascii=False),
                    }
                )

            followup_case = dataclasses.replace(
                first_case,
                messages=tuple(messages),
                tool_choice=followup.get("tool_choice"),
                expected_finish_reasons=tuple(
                    followup.get("expected_finish_reasons") or ("stop",)
                ),
                expect_no_tool_calls=bool(followup.get("expect_no_tool_calls", False)),
                min_tool_calls=int(followup.get("min_tool_calls") or 0),
                exact_tool_calls=followup.get("exact_tool_calls"),
                expected_tool_names=tuple(followup.get("expected_tool_names") or ()),
                expected_tool_calls=tuple(followup.get("expected_tool_calls") or ()),
                expected_content=followup.get("expected_content"),
                content_pattern=followup.get("content_pattern"),
                expected_json=followup.get("expected_json"),
                expect_reasoning=followup.get("expect_reasoning"),
            )
            second_result, second_payload = request_chat(
                followup_case,
                mode,
                messages=messages,
                url=url,
                api_key=api_key,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                extra_headers=extra_headers,
            )
            requests.append(second_payload)
            results.append(second_result)
            step_errors, step_warnings = validate_result(followup_case, second_result)
            errors.extend(_step_findings(step_errors, 2))
            warnings.extend(_step_findings(step_warnings, 2))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        results.append(
            ChatResult(
                latency_ms=0.0,
                raw_response={"status": exc.code, "body": body},
            )
        )
        errors.append(
            error(
                "http_error",
                f"HTTP {exc.code}: {exc.reason}",
                status=exc.code,
                body=body[:raw_chars],
            )
        )
    except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
        results.append(ChatResult(raw_response={"error": repr(exc)}))
        errors.append(error("request_error", repr(exc)))
    except Exception as exc:  # noqa: BLE001 - probe should report and continue.
        results.append(ChatResult(raw_response={"exception": repr(exc)}))
        errors.append(
            error(
                "probe_exception",
                repr(exc),
                traceback=traceback.format_exc(limit=8),
            )
        )

    final_result = results[-1] if results else ChatResult()
    passed = not errors
    total_latency_ms = round(sum(result.latency_ms for result in results), 3)
    record: dict[str, Any] = {
        "timestamp": started,
        "iteration": iteration,
        "case_id": case.case_id,
        "description": case.description,
        "mode": mode,
        "pass": passed,
        "failure_category": classify_failure(case, final_result, errors),
        "failure_subcategory": classify_failure_detail(case, final_result, errors)[1],
        "failure_kinds": sorted({str(item.get("kind")) for item in errors}),
        "errors": errors,
        "warnings": warnings,
        "scripted_followup": True,
        "steps": [
            {
                "step": index,
                "finish_reason": result.finish_reason,
                "content_chars": len(result.content or ""),
                "reasoning_chars": len(result.reasoning_content or ""),
                "tool_calls": [
                    {
                        "id": tool_call.get("id"),
                        "name": (tool_call.get("function") or {}).get("name"),
                        "arguments": (tool_call.get("function") or {}).get("arguments"),
                    }
                    for tool_call in result.tool_calls
                ],
            }
            for index, result in enumerate(results, start=1)
        ],
        "response": {
            "id": final_result.response_id,
            "model": final_result.model,
            "created": final_result.created,
            "finish_reason": final_result.finish_reason,
            "latency_ms": total_latency_ms,
            "ttft_ms": final_result.ttft_ms,
            "chunk_count": final_result.chunk_count,
            "content_chars": len(final_result.content or ""),
            "reasoning_chars": len(final_result.reasoning_content or ""),
            "tool_calls": [
                {
                    "id": tool_call.get("id"),
                    "name": (tool_call.get("function") or {}).get("name"),
                    "arguments": (tool_call.get("function") or {}).get("arguments"),
                }
                for tool_call in final_result.tool_calls
            ],
            "usage": final_result.usage,
        },
    }
    if errors or record_success_raw:
        record["requests"] = trunc(requests, raw_chars)
        record["raw_responses"] = trunc(
            [result.raw_response for result in results], raw_chars
        )
        if final_result.content:
            record["content"] = final_result.content[:raw_chars]
        if final_result.reasoning_content:
            record["reasoning_content"] = final_result.reasoning_content[:raw_chars]
    return record


def run_agent_case(
    case: Case,
    mode: str,
    *,
    iteration: int,
    url: str,
    api_key: str | None,
    model: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    extra_headers: dict[str, str],
    raw_chars: int,
    record_success_raw: bool,
) -> dict[str, Any]:
    started = utc_now()
    messages = list(case.messages)
    turn_records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    executed_tool_calls: list[dict[str, Any]] = []
    final_result: ChatResult | None = None
    last_payload: dict[str, Any] | None = None

    try:
        for turn in range(1, case.max_agent_turns + 1):
            result, payload = request_chat(
                case,
                mode,
                messages=messages,
                url=url,
                api_key=api_key,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                extra_headers=extra_headers,
            )
            last_payload = payload

            turn_case = dataclasses.replace(
                case,
                expected_finish_reasons=("tool_calls", "stop"),
                expect_no_tool_calls=False,
                min_tool_calls=0,
                exact_tool_calls=None,
                expected_tool_names=(),
                min_distinct_tool_names=None,
                expected_arg_fragments=(),
                expected_any_content_fragments=(),
                expect_content=False,
                execute_tools=False,
                expected_executed_tool_names=(),
                expected_final_content_fragments=(),
            )
            turn_errors, turn_warnings = validate_result(turn_case, result)
            errors.extend(
                error(
                    turn_error["kind"],
                    turn_error["message"],
                    turn=turn,
                    **turn_error.get("details", {}),
                )
                for turn_error in turn_errors
            )
            warnings.extend(
                error(
                    turn_warning["kind"],
                    turn_warning["message"],
                    turn=turn,
                    **turn_warning.get("details", {}),
                )
                for turn_warning in turn_warnings
            )

            turn_records.append(
                {
                    "turn": turn,
                    "id": result.response_id,
                    "finish_reason": result.finish_reason,
                    "latency_ms": round(result.latency_ms, 3),
                    "ttft_ms": None
                    if result.ttft_ms is None
                    else round(result.ttft_ms, 3),
                    "chunk_count": result.chunk_count,
                    "content_chars": len(result.content or ""),
                    "reasoning_chars": len(result.reasoning_content or ""),
                    "tool_calls": [
                        {
                            "id": tc.get("id"),
                            "name": (tc.get("function") or {}).get("name"),
                            "arguments": (tc.get("function") or {}).get("arguments"),
                        }
                        for tc in result.tool_calls
                    ],
                }
            )

            if errors:
                final_result = result
                break

            if result.finish_reason != "tool_calls" or not result.tool_calls:
                final_result = result
                break

            messages.append(assistant_message_from_result(result))
            for tc in result.tool_calls:
                fn = tc.get("function") or {}
                name = str(fn.get("name") or "")
                args = decode_tool_args(tc, errors, warnings)
                if args is None:
                    continue
                tool_result = execute_mock_tool(name, args)
                executed_tool_calls.append(
                    {
                        "turn": turn,
                        "id": tc.get("id") or "",
                        "name": name,
                        "arguments": args,
                        "result": tool_result,
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id") or "",
                        "name": name,
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    }
                )

        errors.extend(validate_agent_final(case, final_result))
        errors.extend(validate_executed_tools(case, executed_tool_calls))

    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        final_result = ChatResult(
            latency_ms=0.0, raw_response={"status": exc.code, "body": body}
        )
        errors.append(
            error(
                "http_error",
                f"HTTP {exc.code}: {exc.reason}",
                status=exc.code,
                body=body[:raw_chars],
            )
        )
    except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
        final_result = ChatResult(latency_ms=0.0, raw_response={"error": repr(exc)})
        errors.append(error("request_error", repr(exc)))
    except Exception as exc:  # noqa: BLE001 - probe should report and continue.
        final_result = ChatResult(latency_ms=0.0, raw_response={"exception": repr(exc)})
        errors.append(
            error(
                "probe_exception",
                repr(exc),
                traceback=traceback.format_exc(limit=8),
            )
        )

    final_result = final_result or ChatResult()
    passed = not errors
    total_latency_ms = round(
        sum(turn.get("latency_ms") or 0.0 for turn in turn_records), 3
    )
    record: dict[str, Any] = {
        "timestamp": started,
        "iteration": iteration,
        "case_id": case.case_id,
        "description": case.description,
        "mode": mode,
        "pass": passed,
        "failure_category": classify_failure(case, final_result, errors),
        "failure_subcategory": classify_failure_detail(case, final_result, errors)[1],
        "failure_kinds": sorted({str(item.get("kind")) for item in errors}),
        "errors": errors,
        "warnings": warnings,
        "agent_loop": True,
        "turns": turn_records,
        "executed_tool_calls": [
            {
                "turn": call["turn"],
                "id": call["id"],
                "name": call["name"],
                "arguments": call["arguments"],
                "result": call["result"],
            }
            for call in executed_tool_calls
        ],
        "response": {
            "id": final_result.response_id,
            "model": final_result.model,
            "created": final_result.created,
            "finish_reason": final_result.finish_reason,
            "latency_ms": total_latency_ms,
            "ttft_ms": None
            if final_result.ttft_ms is None
            else round(final_result.ttft_ms, 3),
            "chunk_count": final_result.chunk_count,
            "content_chars": len(final_result.content or ""),
            "reasoning_chars": len(final_result.reasoning_content or ""),
            "tool_calls": [
                {
                    "id": tc.get("id"),
                    "name": (tc.get("function") or {}).get("name"),
                    "arguments": (tc.get("function") or {}).get("arguments"),
                }
                for tc in final_result.tool_calls
            ],
            "usage": final_result.usage,
        },
    }

    if errors or record_success_raw:
        record["request"] = trunc(
            last_payload
            or build_payload(
                case,
                model=model,
                stream=mode == "stream",
                temperature=temperature,
                default_max_tokens=max_tokens,
            ),
            raw_chars,
        )
        record["final_messages"] = trunc(messages, raw_chars)
        record["raw_response"] = trunc(final_result.raw_response, raw_chars)
        if final_result.content:
            record["content"] = final_result.content[:raw_chars]
        if final_result.reasoning_content:
            record["reasoning_content"] = final_result.reasoning_content[:raw_chars]

    return record


def run_case(
    case: Case,
    mode: str,
    *,
    iteration: int,
    url: str,
    api_key: str | None,
    model: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    extra_headers: dict[str, str],
    raw_chars: int,
    record_success_raw: bool,
) -> dict[str, Any]:
    missing_capabilities = sorted(
        set(case.required_capabilities) - set(case.available_capabilities)
    )
    parser_configuration = (case.runtime_provenance or {}).get(
        "parser_configuration"
    ) or {}
    if not isinstance(parser_configuration, dict):
        parser_configuration = {}
    parser_mismatches = {
        name: {"expected": expected, "actual": parser_configuration.get(name)}
        for name, expected in (case.required_parser_configuration or {}).items()
        if parser_configuration.get(name) != expected
    }
    if missing_capabilities or parser_mismatches:
        finding = error(
            "capability_unavailable",
            "required deployment capabilities or parser configuration were not declared",
            missing=missing_capabilities,
            parser_configuration_mismatches=parser_mismatches,
        )
        return {
            "timestamp": utc_now(),
            "iteration": iteration,
            "case_id": case.case_id,
            "description": case.description,
            "mode": mode,
            "api": case.api,
            "pass": False,
            "failure_category": "unclassified",
            "failure_subcategory": "probe",
            "failure_kinds": [finding["kind"]],
            "errors": [finding],
            "warnings": [],
            "regression_refs": list(case.regression_refs),
            "required_capabilities": list(case.required_capabilities),
            "runtime_provenance": case.runtime_provenance or {},
            "response": {},
        }
    if case.scripted_followup:
        return run_scripted_followup_case(
            case,
            mode,
            iteration=iteration,
            url=url,
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            extra_headers=extra_headers,
            raw_chars=raw_chars,
            record_success_raw=record_success_raw,
        )
    if case.execute_tools:
        return run_agent_case(
            case,
            mode,
            iteration=iteration,
            url=url,
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            extra_headers=extra_headers,
            raw_chars=raw_chars,
            record_success_raw=record_success_raw,
        )

    stream = mode == "stream"
    payload = build_payload(
        case,
        model=model,
        stream=stream,
        temperature=temperature,
        default_max_tokens=max_tokens,
    )
    started = utc_now()

    try:
        result = request_completion(
            case.api,
            url,
            payload,
            api_key=api_key,
            timeout=timeout,
            extra_headers=extra_headers,
        )
        if case.expected_http_status is not None:
            # The request was supposed to be rejected. Response-level checks
            # are meaningless, so report only the contract violation.
            errors = [
                error(
                    "unexpected_http_status",
                    f"expected HTTP {case.expected_http_status}, got a 200 response",
                    expected_status=case.expected_http_status,
                    status=200,
                )
            ]
            warnings = []
        else:
            errors, warnings = validate_result(case, result)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        result = ChatResult(
            latency_ms=0.0, raw_response={"status": exc.code, "body": body}
        )
        if case.expected_http_status == exc.code:
            errors = []
        elif case.expected_http_status is not None and exc.code < 500:
            errors = [
                error(
                    "unexpected_http_status",
                    (
                        f"expected HTTP {case.expected_http_status}, "
                        f"got HTTP {exc.code}: {exc.reason}"
                    ),
                    expected_status=case.expected_http_status,
                    status=exc.code,
                    body=body[:raw_chars],
                )
            ]
        else:
            errors = [
                error(
                    "http_error",
                    f"HTTP {exc.code}: {exc.reason}",
                    status=exc.code,
                    body=body[:raw_chars],
                )
            ]
        warnings = []
    except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
        result = ChatResult(latency_ms=0.0, raw_response={"error": repr(exc)})
        errors = [error("request_error", repr(exc))]
        warnings = []
    except Exception as exc:  # noqa: BLE001 - probe should report and continue.
        result = ChatResult(latency_ms=0.0, raw_response={"exception": repr(exc)})
        errors = [
            error(
                "probe_exception",
                repr(exc),
                traceback=traceback.format_exc(limit=8),
            )
        ]
        warnings = []

    passed = not errors
    failure_category, failure_subcategory = classify_failure_detail(
        case, result, errors
    )
    record: dict[str, Any] = {
        "timestamp": started,
        "iteration": iteration,
        "case_id": case.case_id,
        "description": case.description,
        "mode": mode,
        "api": case.api,
        "regression_refs": list(case.regression_refs),
        "required_capabilities": list(case.required_capabilities),
        "runtime_provenance": case.runtime_provenance or {},
        "pass": passed,
        "failure_category": failure_category,
        "failure_subcategory": failure_subcategory,
        "failure_kinds": sorted({str(item.get("kind")) for item in errors}),
        "errors": errors,
        "warnings": warnings,
        "response": {
            "id": result.response_id,
            "api": result.api,
            "status": result.response_status,
            "model": result.model,
            "created": result.created,
            "finish_reason": result.finish_reason,
            "latency_ms": round(result.latency_ms, 3),
            "ttft_ms": None if result.ttft_ms is None else round(result.ttft_ms, 3),
            "chunk_count": result.chunk_count,
            "content_chars": len(result.content or ""),
            "reasoning_chars": len(result.reasoning_content or ""),
            "tool_calls": [
                {
                    "id": tc.get("id"),
                    "item_id": tc.get("item_id"),
                    "namespace": tc.get("namespace")
                    or (tc.get("function") or {}).get("namespace"),
                    "name": (tc.get("function") or {}).get("name"),
                    "arguments": (tc.get("function") or {}).get("arguments"),
                }
                for tc in result.tool_calls
            ],
            "usage": result.usage,
        },
    }

    if errors or record_success_raw:
        record["request"] = trunc(payload, raw_chars)
        record["raw_response"] = trunc(result.raw_response, raw_chars)
        if result.content:
            record["content"] = result.content[:raw_chars]
        if result.reasoning_content:
            record["reasoning_content"] = result.reasoning_content[:raw_chars]

    return record


def parse_headers(values: list[str]) -> dict[str, str]:
    headers: dict[str, str] = {}
    for value in values:
        if ":" not in value:
            raise ValueError(f"header {value!r} must be formatted as Name: value")
        name, header_value = value.split(":", 1)
        headers[name.strip()] = header_value.strip()
    return headers


def select_cases(
    all_cases: tuple[Case, ...], selector: str, exclude_selector: str = ""
) -> tuple[Case, ...]:
    if selector == "all":
        selected = all_cases
    else:
        requested = {item.strip() for item in selector.split(",") if item.strip()}
        by_id = {case.case_id: case for case in all_cases}
        unknown = sorted(requested - set(by_id))
        if unknown:
            raise ValueError(f"unknown case ID(s): {', '.join(unknown)}")
        selected = tuple(by_id[case_id] for case_id in sorted(requested))

    exclude_patterns = tuple(
        item.strip() for item in exclude_selector.split(",") if item.strip()
    )
    if exclude_patterns:
        selected = tuple(
            case
            for case in selected
            if not any(
                fnmatchcase(case.case_id, pattern) for pattern in exclude_patterns
            )
        )
    if not selected:
        raise ValueError("case selection is empty after exclusions")
    return selected


def parse_modes(value: str) -> tuple[str, ...]:
    modes = tuple(item.strip() for item in value.split(",") if item.strip())
    allowed = {"nonstream", "stream"}
    unknown = sorted(set(modes) - allowed)
    if unknown:
        raise ValueError(f"unknown mode(s): {', '.join(unknown)}")
    if not modes:
        raise ValueError("at least one mode is required")
    return modes


def endpoint_url(base_url: str) -> str:
    return base_url.rstrip("/") + "/chat/completions"


def load_env_file(path: Path | None) -> None:
    if path is None or not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def validate_base_url(base_url: str, *, allow_other_base_url: bool) -> str:
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("base URL must include an http(s) scheme and host")
    host = (parsed.hostname or "").lower()
    if not allow_other_base_url and host not in ALLOWED_BASE_URL_HOSTS:
        allowed = ", ".join(sorted(ALLOWED_BASE_URL_HOSTS))
        raise ValueError(f"base URL host {host!r} is not allowed; expected {allowed}")
    return base_url.rstrip("/")


def run_probe(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    load_env_file(Path(args.env_file).expanduser() if args.env_file else None)
    base_url = validate_base_url(
        args.base_url, allow_other_base_url=args.allow_other_base_url
    )
    case_profile = (
        model_case_profile(args.model)
        if args.case_profile == "auto"
        else args.case_profile
    )
    contract = json.loads(args.request_contract_json)
    if not isinstance(contract, dict):
        raise ValueError("request contract must be an object")
    cases = select_cases(
        build_contract_cases(case_profile, contract), args.cases, args.exclude_cases
    )
    modes = parse_modes(args.modes)
    extra_headers = parse_headers(args.header)
    url = endpoint_url(base_url)
    run_id = f"{local_timestamp()}-{safe_slug(args.model.split('/')[-1])}"
    output_dir = Path(args.output_root).expanduser() / run_id
    config = {
        "base_url": base_url,
        "url": url,
        "model": args.model,
        "auth": "disabled" if args.no_auth else "bearer",
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "timeout_seconds": args.timeout_seconds,
        "modes": modes,
        "case_ids": [case.case_id for case in cases],
        "case_profile": case_profile,
        "exclude_cases": args.exclude_cases,
        "iterations": args.iterations,
        "concurrency": args.concurrency,
        "seed": args.seed,
        "output_dir": str(output_dir),
    }
    if args.dry_run:
        return {
            "schema_version": 1,
            "run_id": run_id,
            "generated_at": utc_now(),
            "config": config,
            "summary": summarize([]),
            "records": [],
        }, []

    api_key = None if args.no_auth else os.environ.get(args.api_key_env)
    if not args.no_auth and not api_key:
        raise RuntimeError(f"missing API key: set ${args.api_key_env}")

    random.seed(args.seed)
    started_at = utc_now()
    started_mono = time.monotonic()
    writer = ReportWriter(output_dir, config=config, cases=cases)
    try:
        for iteration in range(1, args.iterations + 1):
            work = [(case, mode) for case in cases for mode in modes]
            if args.shuffle:
                random.shuffle(work)

            def run_one(item: tuple[Case, str]) -> dict[str, Any]:
                case, mode = item
                if args.case_delay_seconds > 0:
                    time.sleep(args.case_delay_seconds)
                return run_case(
                    case,
                    mode,
                    iteration=iteration,
                    url=url,
                    api_key=api_key,
                    model=args.model,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout_seconds,
                    extra_headers=extra_headers,
                    raw_chars=args.raw_chars,
                    record_success_raw=args.record_success_raw,
                )

            if args.concurrency == 1:
                for item in work:
                    writer.record(run_one(item))
            else:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=args.concurrency
                ) as executor:
                    futures = [executor.submit(run_one, item) for item in work]
                    for future in concurrent.futures.as_completed(futures):
                        writer.record(future.result())
            writer.write_summary()
    finally:
        writer.write_summary()
        writer.close()

    records = [
        public_record(record, detail_chars=args.detail_chars)
        for record in writer.records
    ]
    return {
        "schema_version": 1,
        "title": args.title,
        "run_id": run_id,
        "generated_at": utc_now(),
        "started_at": started_at,
        "duration_seconds": round(time.monotonic() - started_mono, 3),
        "model": args.model,
        "model_label": args.model_label or args.model,
        "config": config,
        "summary": summarize(records),
        "failures": [record for record in records if not record.get("pass")],
        "records": records,
    }, records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Custom tool-calling tests and publish static artifacts."
    )
    parser.add_argument("--site-dir", default=str(DEFAULT_SITE_DIR))
    parser.add_argument("--output-root", default=str(DEFAULT_RUNS_ROOT))
    parser.add_argument("--title", default=DEFAULT_TITLE)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-slug", default=None)
    parser.add_argument("--model-label", default=None)
    parser.add_argument("--no-root-alias", action="store_true")
    parser.add_argument("--api-key-env", default="NVIDIA_API_KEY")
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--no-auth", action="store_true")
    parser.add_argument("--allow-other-base-url", action="store_true")
    parser.add_argument("--header", action="append", default=[])
    parser.add_argument("--cases", default="all")
    parser.add_argument("--exclude-cases", default="")
    parser.add_argument(
        "--case-profile",
        default="auto",
        choices=(
            "auto",
            *CASE_PROFILES,
            "all",
        ),
    )
    parser.add_argument("--modes", default="nonstream,stream")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--case-delay-seconds", type=float, default=0.0)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout-seconds", type=float, default=90.0)
    parser.add_argument("--raw-chars", type=int, default=20000)
    parser.add_argument("--detail-chars", type=int, default=6000)
    parser.add_argument("--record-success-raw", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fail-on-test-failure", action="store_true")
    parser.add_argument("--request-contract-json", default="{}")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.iterations < 1:
        parser.error("--iterations must be >= 1")
    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1")
    report, records = run_probe(args)
    if args.dry_run:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    model_slug = safe_slug(args.model_slug or args.model.split("/")[-1].lower())
    write_static_site(
        report,
        records,
        site_dir=Path(args.site_dir).expanduser(),
        model_slug=model_slug,
        root_alias=not args.no_root_alias,
    )
    latest = Path(args.site_dir) / "models" / model_slug / "artifacts" / "latest.json"
    print(f"Latest JSON: {latest}", flush=True)
    if args.fail_on_test_failure and report["summary"]["failed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
