# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The replay judge must catch changed requests and tool values independently."""

from __future__ import annotations

import copy
import gzip
import hashlib
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from typing import Any

import pytest
import requests

from tests.frontend.trace_replay import __main__ as cli
from tests.frontend.trace_replay import prepare, runner
from tests.frontend.trace_replay.__main__ import main
from tests.frontend.trace_replay.contract import (
    MISSING,
    SCHEDULES,
    ReplayError,
    digest,
    dumps,
    file_digest,
    judge_preprocessed,
    judge_response,
    load_corpus,
    loads,
    parse_case,
    pointer,
    read_request_seeds,
    same_json,
    scheduled_events,
    validate_profile,
    validate_source,
    write_json,
)
from tests.frontend.trace_replay.runner import (
    RunOptions,
    _baseline,
    _environment,
    _execution_configuration,
    _sse_lines,
    _stable_ir,
    _write_junit,
    assemble_sse,
    compare_baseline,
    normalize_unary,
)

FIXTURES = Path(__file__).parent / "trace_replay" / "fixtures" / "deepseek_v41"
AUTHORED = FIXTURES.parent / "deepseek_v41_authored"
GPT_OSS = FIXTURES.parent / "gpt_oss"
pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.core,
    pytest.mark.parallel,
]


def first_fixture_case() -> dict[str, Any]:
    return loads((FIXTURES / "cases.jsonl").read_bytes().splitlines()[0])


def test_unfinished_replay_report_is_an_incomplete_baseline(tmp_path: Path) -> None:
    output = tmp_path / "output"
    assert main(["report", "--output-dir", str(output)]) == 0
    summary = loads((output / "summary.json").read_bytes())
    assert summary["status"] == "infra_error"
    assert summary["exit_code"] == 2
    assert ET.parse(output / "junit.xml").getroot().get("errors") == "1"
    assert _baseline(output, {"harness": "current"}, set()) == (
        "baseline_incomplete",
        {},
    )
    # A replay's own result is kept; only a missing JUnit file is filled in.
    write_json(output / "summary.json", {"executions": 20})
    (output / "junit.xml").unlink()
    assert main(["report", "--output-dir", str(output)]) == 0
    assert loads((output / "summary.json").read_bytes()) == {"executions": 20}
    assert (output / "junit.xml").is_file()


def test_startup_failure_is_a_junit_error_even_with_zero_executions(
    tmp_path: Path,
) -> None:
    path = tmp_path / "junit.xml"
    _write_junit(path, [], ["frontend exited before readiness"])
    suite = ET.parse(path).getroot()
    assert suite.attrib["tests"] == "1"
    assert suite.attrib["errors"] == "1"
    assert suite.find("testcase/error").text == "frontend exited before readiness"


def test_v41_native_bundle_can_omit_nonexistent_generation_config(
    tmp_path: Path,
) -> None:
    corpus = load_corpus(FIXTURES)
    manifest = copy.deepcopy(corpus.manifest)
    source = FIXTURES / manifest["traces"][0]["path"]
    (tmp_path / source.name).write_bytes(source.read_bytes())
    (tmp_path / "manifest.json").write_text(dumps(manifest))
    assert len(load_corpus(tmp_path).profile["model"]["assets"]) == 3
    manifest["profile"]["runtime_config"].update(
        tool_call_parser="deepseek_v4", reasoning_parser="deepseek_v4"
    )
    (tmp_path / "manifest.json").write_text(dumps(manifest))
    with pytest.raises(ReplayError, match="hashed native"):
        load_corpus(tmp_path)
    manifest["profile"]["model"]["assets"]["generation_config.json"] = "0" * 64
    (tmp_path / "manifest.json").write_text(dumps(manifest))
    assert len(load_corpus(tmp_path).profile["model"]["assets"]) == 4


@pytest.mark.parametrize(
    "missing", ["o200k_base.tiktoken", "chat_template.jinja", "generation_config.json"]
)
def test_harmony_requires_pinned_assets(missing: str) -> None:
    profile = load_corpus(GPT_OSS).profile
    del profile["model"]["assets"][missing]
    with pytest.raises(ReplayError, match="hashed native"):
        validate_profile(profile)


@pytest.mark.parametrize("parser", ["reasoning_parser", "tool_call_parser"])
def test_harmony_rejects_mixed_parser_pairs(parser: str) -> None:
    profile = load_corpus(GPT_OSS).profile
    profile["runtime_config"][parser] = "deepseek_v41"
    with pytest.raises(ReplayError, match="matching .* parser pair"):
        validate_profile(profile)


def test_public_v41_capture_bindings_preserve_original_shard() -> None:
    reviewed, _ = prepare._reviewed(
        FIXTURES, *prepare.load_profile(FIXTURES / "manifest.json")
    )
    assert set(reviewed) == {case.identifier for case in load_corpus(FIXTURES).cases}
    lines = (FIXTURES / "cases.jsonl").read_bytes().splitlines(keepends=True)
    # Digest of the five records published together in the original shard.
    assert hashlib.sha256(b"".join(lines[:5])).hexdigest() == (
        "f8b82d961ed3a9672ab24e1883639a0d1d965d093e34ce7320bfb4cde7bf3486"
    )


def test_public_v41_captures_have_reviewed_responses_and_native_assets() -> None:
    corpus = load_corpus(FIXTURES)
    assert [case.identifier for case in corpus.cases] == [
        "bfcl.simple_python_245.thinking-disabled",
        "bfcl.multiple_2.thinking-enabled",
        "bfcl.parallel_82.thinking-enabled",
        "bfcl.parallel_multiple_48.thinking-disabled",
        "bfcl.irrelevance_28.thinking-disabled",
        "bfcl.live_irrelevance_123-9-3.thinking-enabled",
        "bfcl.live_irrelevance_456-123-0.thinking-enabled",
    ]
    leak = corpus.cases[-1].expected_response
    assert leak is not None and len(leak["message"]["content"]) == 459
    assert corpus.profile["runtime_config"]["tool_call_parser"] == "deepseek_v41"
    assert corpus.profile["runtime_config"]["reasoning_parser"] == "deepseek_v41"
    assert set(corpus.profile["model"]["assets"]) == {
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    }


@pytest.mark.parametrize("path,count", [(FIXTURES, 7), (AUTHORED, 7), (GPT_OSS, 3)])
def test_public_corpora_have_complete_review_coverage(path: Path, count: int) -> None:
    corpus = load_corpus(path)
    approved = corpus.manifest["provenance"]["golden_review"]["ids"]
    assert len(corpus.cases) == count
    assert set(approved) == {case.identifier for case in corpus.cases}
    assert all(case.expected_response is not None for case in corpus.cases)


@pytest.mark.parametrize(
    "source",
    [
        {"kind": "authored"},
        {"kind": "benchmark", "context": {}},
        {
            "kind": "custom_report",
            "context": {"ref": "", "pr": "not a URL", "issue": "free text"},
        },
    ],
)
def test_minimal_and_optional_context_sources(source: dict) -> None:
    validate_source(source)


@pytest.mark.parametrize(
    "source",
    [
        {},
        {"kind": "unknown"},
        {"kind": []},
        {"kind": "production", "context": "report"},
        {"kind": "agent_report", "context": {"ref": 5}},
        {"kind": "benchmark", "ref": "wrong nesting"},
    ],
)
def test_invalid_sources_are_rejected(source: dict) -> None:
    with pytest.raises(ReplayError):
        validate_source(source)


def test_json_comparison_preserves_numbers_without_boolean_or_string_coercion() -> None:
    assert same_json(loads("9007199254740993.0"), 9007199254740993)
    assert same_json(loads("1.0"), 1)
    assert not same_json(True, 1)
    assert not same_json("1", 1)
    assert not same_json(loads("9007199254740993.0"), 9007199254740992)
    assert same_json({"x": 1, "y": [True, None]}, {"y": [True, None], "x": 1})
    assert not same_json([1, 2], [2, 1])
    assert loads(dumps({"x": loads("1.2345678901234567890123456789")}))["x"] == loads(
        "1.2345678901234567890123456789"
    )


def test_semantic_fingerprints_ignore_number_spelling_without_rounding() -> None:
    for left, right in (
        ("1", "1.0"),
        ("100", "1e2"),
        ("-0.0", "0"),
        ("9007199254740993", "9007199254740993.0"),
        ("1.2345678901234567890123456789", "1.234567890123456789012345678900"),
    ):
        first, second = {"argument": loads(left)}, {"argument": loads(right)}
        assert same_json(first, second)
        assert digest(first) == digest(second)
    assert digest(1) != digest(True)
    assert digest(1) != digest("1")
    assert digest(loads("9007199254740993.0")) != digest(9007199254740992)
    assert dumps(loads("1.0")) == "1.0"


def test_stable_ir_ignores_dispatch_timing_but_not_request_meaning() -> None:
    request = {
        "token_ids": [1, 2, 3],
        "sampling_options": {"temperature": 0.6},
        "elapsed_since_arrival_ms": 0.64,
    }
    later = {**request, "elapsed_since_arrival_ms": 0.77}
    assert digest(_stable_ir(request)) == digest(_stable_ir(later))
    # The raw observation keeps the timing value.
    assert request["elapsed_since_arrival_ms"] == 0.64
    for changed in (
        {**request, "token_ids": [1, 2, 4]},
        {**request, "sampling_options": {"temperature": 0.7}},
    ):
        assert digest(_stable_ir(request)) != digest(_stable_ir(changed))


@pytest.mark.parametrize("text", ['{"x":1,"x":2}', "NaN", "Infinity", "-Infinity"])
def test_ambiguous_or_nonfinite_json_is_rejected(text: str) -> None:
    with pytest.raises(ReplayError):
        loads(text)


def test_json_pointer_escapes_and_missing_are_distinct_from_null() -> None:
    value = {"a/b": {"~": [None, 3]}}
    assert pointer(value, "/a~1b/~0/1") == 3
    assert pointer(value, "/a~1b/~0/0") is None
    assert pointer(value, "/missing") is MISSING
    assert not same_json(pointer(value, "/missing"), None)


@pytest.mark.parametrize("path", ["/sampling_options/~2", "/missing/~", "/missing/a~2"])
def test_bad_pointer_escape_after_missing_component_fails_at_load(path: str) -> None:
    case = first_fixture_case()
    case["expect"]["preprocessed"]["fields_equal"][path] = 1
    with pytest.raises(ReplayError, match="escape"):
        parse_case(case)


@pytest.mark.parametrize("calls", [False, 0, "", {}])
def test_expected_tool_calls_requires_an_array(calls: Any) -> None:
    case = first_fixture_case()
    case["expect"]["response"]["message"]["tool_calls"] = calls
    with pytest.raises(ReplayError, match="tool_calls.*array"):
        parse_case(case)


@pytest.mark.parametrize(
    "call",
    [
        None,
        "x",
        {},
        {"function": None},
        {"function": []},
        {"function": {}},
        {"function": {"name": 1}},
    ],
)
def test_expected_tool_call_requires_an_object_and_function_name(call: Any) -> None:
    case = first_fixture_case()
    case["expect"]["response"]["message"]["tool_calls"] = [call]
    with pytest.raises(ReplayError, match="tool call|function name"):
        parse_case(case)


@pytest.mark.parametrize("arguments", ["{", '{"x":NaN}', '{"x":1,"x":2}'])
def test_expected_tool_arguments_are_validated_at_load(arguments: str) -> None:
    case = first_fixture_case()
    case["expect"]["response"]["message"]["tool_calls"] = [
        {"function": {"name": "f", "arguments": arguments}}
    ]
    with pytest.raises(ReplayError):
        parse_case(case)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    "arguments,wanted",
    [
        ('{"large":9007199254740993.0}', {"large": 9007199254740993}),
        ({"flag": False}, {"flag": False}),
        ([1, True, None], [1, True, None]),
        (False, False),
        (None, None),
    ],
)
def test_valid_expected_tool_forms_preserve_typed_arguments(
    nested: bool, arguments: Any, wanted: Any
) -> None:
    value = first_fixture_case()
    message = value["expect"]["response"]["message"]
    function = {"name": "f", "arguments": arguments}
    message["tool_calls"] = [{"function": function} if nested else function]
    case = parse_case(value)
    actual = copy.deepcopy(value["expect"]["response"])
    actual["message"]["tool_calls"] = [
        {"type": "function", "function": {"name": "f", "arguments": wanted}}
    ]
    assert not judge_response(case, actual)


@pytest.mark.parametrize("calls", [MISSING, None, []])
def test_expected_optional_tool_calls_normalize_to_no_calls(calls: Any) -> None:
    value = first_fixture_case()
    message = value["expect"]["response"]["message"]
    message.pop("tool_calls")
    if calls is not MISSING:
        message["tool_calls"] = calls
    case = parse_case(value)
    actual = copy.deepcopy(value["expect"]["response"])
    actual["message"]["tool_calls"] = []
    assert not judge_response(case, actual)


def test_wrong_prompt_and_effective_parameter_fail() -> None:
    case = load_corpus(FIXTURES, 1).cases[0]
    actual = {
        "token_ids": list(case.expected_preprocessed["token_ids"]),
        "sampling_options": {"temperature": 0, "seed": 0, "n": 1},
        "stop_conditions": {"max_tokens": 4096, "stop_token_ids_hidden": [1]},
        "eos_token_ids": [1],
    }
    assert not judge_preprocessed(case, actual)
    actual["token_ids"][0] += 1
    actual["sampling_options"]["seed"] = 9
    failures = judge_preprocessed(case, actual)
    assert {failure["path"] for failure in failures} == {
        "/token_ids",
        "/sampling_options/seed",
    }


@pytest.mark.parametrize("change", ["missing_last", "extra_last"])
def test_prompt_with_missing_or_extra_tokens_fails(change: str) -> None:
    case = load_corpus(FIXTURES, 1).cases[0]
    ids = list(case.expected_preprocessed["token_ids"])
    actual = {
        "token_ids": ids[:-1] if change == "missing_last" else [*ids, ids[-1]],
        "sampling_options": {"temperature": 0, "seed": 0, "n": 1},
        "stop_conditions": {"max_tokens": 4096, "stop_token_ids_hidden": [1]},
        "eos_token_ids": [1],
    }
    assert [failure["path"] for failure in judge_preprocessed(case, actual)] == [
        "/token_ids"
    ]


def test_gzip_corpus_limit_does_not_change_total_or_silently_cap_full_run(
    tmp_path: Path,
) -> None:
    corpus = load_corpus(FIXTURES)
    manifest = copy.deepcopy(corpus.manifest)
    source = FIXTURES / manifest["traces"][0]["path"]
    destination = tmp_path / "cases.jsonl.gz"
    with gzip.open(destination, "wb") as stream:
        stream.write(source.read_bytes())
    manifest["traces"] = [
        {"path": destination.name, "sha256": file_digest(destination), "count": 7}
    ]
    (tmp_path / "manifest.json").write_text(dumps(manifest))
    limited = load_corpus(tmp_path, 1)
    assert len(limited.cases) == 1 and limited.total_cases == 7
    assert len(load_corpus(tmp_path).cases) == 7
    with pytest.raises(ReplayError):
        load_corpus(tmp_path, 0)


def test_rechunking_preserves_terminal_eos_and_exact_generated_ids() -> None:
    for case in load_corpus(FIXTURES).cases:
        recorded = [
            token for event in case.worker_events for token in event["token_ids"]
        ]
        for schedule in SCHEDULES:
            events = scheduled_events(case, schedule)
            assert [
                token for event in events for token in event["token_ids"]
            ] == recorded
            assert recorded[-1] == 1
            assert [event.get("finish_reason") for event in events].count("stop") == 1
            assert events[-1]["finish_reason"] == "stop"


@pytest.mark.parametrize(
    "count,lengths",
    [
        (0, [0]),
        (1, [1]),
        (2, [1, 1]),
        (4, [1, 3]),
        (5, [1, 4]),
        (6, [1, 4, 1]),
        (9, [1, 4, 4]),
        (10, [1, 4, 4, 1]),
    ],
)
@pytest.mark.parametrize("finish", ["stop", "length"])
def test_interval4_first_token_batches_and_final_flush(
    count: int, lengths: list[int], finish: str
) -> None:
    ids = list(range(2, count + 1)) + [1] if count else []
    terminal = {
        "index": 0,
        "token_ids": ids[2:],
        "finish_reason": finish,
        "stop_reason": 1 if finish == "stop" else None,
        "tokens": None,
        "text": None,
    }
    case = replace(
        load_corpus(FIXTURES, 1).cases[0],
        worker_events=({"token_ids": ids[:2], "index": 0}, terminal),
    )
    before = copy.deepcopy(case.worker_events)
    frames = scheduled_events(case, "interval4")
    assert [len(frame["token_ids"]) for frame in frames] == lengths
    assert [token for frame in frames for token in frame["token_ids"]] == ids
    assert all(frame.get("finish_reason") is None for frame in frames[:-1])
    assert all(frame.get("stop_reason") is None for frame in frames[:-1])
    assert frames[-1] == {**terminal, "token_ids": frames[-1]["token_ids"]}
    assert all(frame["tokens"] is None and frame["text"] is None for frame in frames)
    assert case.worker_events == before


@pytest.mark.parametrize("schedule", [name for name in SCHEDULES if name != "recorded"])
def test_synthetic_schedules_require_recorded_for_logprobs(schedule: str) -> None:
    case = copy.deepcopy(load_corpus(FIXTURES, 1).cases[0])
    case.worker_events[0]["log_probs"] = []
    with pytest.raises(ReplayError, match="logprob-bearing"):
        scheduled_events(case, schedule)
    assert scheduled_events(case, "recorded") == list(case.worker_events)


def test_cli_and_runner_default_to_all_three_delivery_patterns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    received: list[RunOptions] = []

    def capture_options(options: RunOptions) -> tuple[int, dict[str, Any]]:
        received.append(options)
        return 0, {}

    monkeypatch.setattr(cli, "run", capture_options)
    assert (
        main(
            [
                "run",
                "--corpus",
                str(FIXTURES),
                "--model-dir",
                str(tmp_path / "model"),
                "--output-dir",
                str(tmp_path / "output"),
            ]
        )
        == 0
    )
    assert (
        received[0].schedules
        == RunOptions.schedules
        == (
            "whole",
            "one_token",
            "interval4",
        )
    )
    assert set(RunOptions.schedules) <= set(SCHEDULES)


def _stream(chunks: list[dict], done: bool = True) -> list[str]:
    lines = [line for chunk in chunks for line in ("data: " + dumps(chunk), "")]
    return lines + (["data: [DONE]", ""] if done else [])


def _chunk(delta: dict, finish: str | None = None) -> dict:
    return {
        "id": "response-1",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        "usage": None,
    }


def test_only_one_of_24_channel_orders_matches_the_parallel_completion() -> None:
    case = load_corpus(AUTHORED).cases[-1]
    expected = case.expected_response
    assert expected is not None and expected["finish_reason"] == "length"
    message = expected["message"]
    transitions = [
        _chunk({"reasoning_content": message["reasoning_content"]}),
        _chunk({"content": message["content"]}),
    ]
    for index, call in enumerate(message["tool_calls"]):
        function = call["function"]
        transitions.append(
            _chunk(
                {
                    "tool_calls": [
                        {
                            "index": index,
                            "id": f"call-{index}",
                            "function": {
                                "name": function["name"],
                                "arguments": dumps(function["arguments"]),
                            },
                        }
                    ]
                }
            )
        )
    assert len(transitions) == 4
    rejected = 0
    for permutation in permutations(transitions):
        chunks = [
            _chunk({"role": "assistant"}),
            *permutation,
            _chunk({}, "length"),
            {"id": "response-1", "choices": [], "usage": expected["usage"]},
        ]
        order: list[str] = []
        response = assemble_sse(_stream(chunks), order=order)
        # Accumulation alone loses all cross-channel order, including tool order.
        assert not judge_response(case, response)
        failures = judge_response(case, response, sse_order=order)
        if list(permutation) == transitions:
            assert not failures
        else:
            assert [failure["path"] for failure in failures] == ["/sse_order"]
            rejected += 1
    assert rejected == 23


def test_sse_order_merges_only_adjacent_nonempty_fragments() -> None:
    chunks = [
        _chunk({"role": "assistant", "content": ""}),
        _chunk({"reasoning_content": "A"}),
        _chunk({"reasoning_content": "B"}),
        _chunk(
            {
                "content": " ",
                "tool_calls": [{"index": 0, "function": {"arguments": ""}}],
            }
        ),
        _chunk({"reasoning_content": "C"}),
        _chunk({"tool_calls": [{"index": 0, "id": "id", "function": {"name": "f"}}]}),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}),
        _chunk({}, "tool_calls"),
    ]
    order: list[str] = []
    assemble_sse(_stream(chunks), order=order)
    assert order == [
        "reasoning_content",
        "content",
        "reasoning_content",
        "tool_calls[0]",
    ]
    chunks[1] = _chunk({"content": "x", "reasoning_content": "A"})
    with pytest.raises(ReplayError, match="ambiguous"):
        assemble_sse(_stream(chunks), order=[])
    chunks[1] = _chunk({"content": "x", "tool_calls": [{"index": 0, "id": "id"}]})
    with pytest.raises(ReplayError, match="ambiguous"):
        assemble_sse(_stream(chunks), order=[])


@pytest.mark.parametrize(
    "order", [None, "content", [], ["content", "content"], ["tool_calls[1]"]]
)
def test_invalid_sse_order_is_rejected(order: Any) -> None:
    value = loads((GPT_OSS / "cases.jsonl").read_bytes().splitlines()[-1])
    value["expect"]["response"]["sse_order"] = order
    with pytest.raises(ReplayError, match="sse_order"):
        parse_case(value)


def test_thinking_control_changes_only_the_prompt_and_output_channel() -> None:
    enabled, disabled, omitted = load_corpus(AUTHORED).cases[:3]
    assert enabled.worker_events == disabled.worker_events == omitted.worker_events
    assert enabled.worker_events[0]["token_ids"] == [19923, 2058, 3]
    assert "chat_template_kwargs" not in omitted.request
    assert enabled.expected_preprocessed == omitted.expected_preprocessed
    for case, count, last in ((enabled, 31, 128821), (disabled, 5, 128822)):
        prompt = case.expected_preprocessed["token_ids"]
        assert (len(prompt), prompt[-1]) == (count, last)
        assert case.request["max_tokens"] == 3
    assert enabled.expected_response == omitted.expected_response
    assert (
        enabled.expected_response is not None and disabled.expected_response is not None
    )
    wrong = {
        **enabled.expected_response,
        "message": disabled.expected_response["message"],
    }
    assert [f["path"] for f in judge_response(enabled, wrong)] == ["/message"]


def test_harmony_stop_visibility_is_distinct_from_response_termination() -> None:
    call, returned, answer = load_corpus(GPT_OSS).cases
    call_ids, return_ids = (
        case.worker_events[0]["token_ids"] for case in (call, returned)
    )
    assert len(call_ids) == 28 and call_ids[:-1] == return_ids[:-1]
    assert (call_ids[-1], return_ids[-1]) == (200012, 200002)
    assert call.request == returned.request
    assert call.expected_response == returned.expected_response
    assert answer.worker_events[0]["token_ids"][-1] == 200002
    observed = {
        "token_ids": returned.expected_preprocessed["token_ids"],
        "eos_token_ids": [200012, 200002, 199999],
        "stop_conditions": {
            "max_tokens": returned.request["max_tokens"],
            "stop_token_ids_hidden": [199999],
            "stop_token_ids_visible": [200012, 200002],
        },
    }
    assert not judge_preprocessed(returned, observed)
    stable = _stable_ir(observed)
    observed["stop_conditions"]["stop_token_ids_visible"].reverse()
    assert stable == _stable_ir(observed)
    observed["stop_conditions"].update(
        stop_token_ids_hidden=[200002, 199999], stop_token_ids_visible=[200012]
    )
    assert {failure["path"] for failure in judge_preprocessed(returned, observed)} == {
        "/stop_conditions/stop_token_ids_visible",
        "/stop_conditions/stop_token_ids_hidden",
    }
    assert returned.expected_response is not None
    provisional = {**returned.expected_response, "finish_reason": "length"}
    assert [f["path"] for f in judge_response(returned, provisional)] == [
        "/finish_reason"
    ]


def test_sse_accumulates_typed_tool_arguments_and_detects_wrong_value() -> None:
    case = load_corpus(FIXTURES, 1).cases[0]
    chunks = [
        _chunk(
            {
                "role": "assistant",
                "content": case.expected_response["message"]["content"],
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "discoverer_get",
                            "arguments": '{"element_name":',
                        },
                    }
                ],
            }
        ),
        _chunk(
            {"tool_calls": [{"index": 0, "function": {"arguments": '"radium"}'}}]},
            "tool_calls",
        ),
        {"id": "response-1", "choices": [], "usage": case.expected_response["usage"]},
    ]
    response = assemble_sse(_stream(chunks))
    assert not judge_response(case, response)
    response["message"]["tool_calls"][0]["function"]["arguments"][
        "element_name"
    ] = "uranium"
    assert judge_response(case, response)[0]["path"] == "/message"


@pytest.mark.parametrize("character", ["\u0085", "\u2028", "\u2029"])
def test_requests_sse_preserves_unicode_line_characters(character: str) -> None:
    text = "before" + character + "after"
    chunks = [_chunk({"role": "assistant", "content": text}), _chunk({}, "stop")]
    response = requests.Response()
    response.status_code = 200
    response.encoding = "utf-8"
    response._content = ("\n".join(_stream(chunks)) + "\n").encode("utf-8")
    response._content_consumed = True
    # Exercise requests' real byte-line splitter with a character that its
    # decode_unicode=True path incorrectly treats as a new HTTP line.
    assert assemble_sse(_sse_lines(response))["message"]["content"] == text


def test_requests_sse_rejects_invalid_utf8() -> None:
    response = requests.Response()
    response._content = b"data: \xff\n\n"
    response._content_consumed = True
    with pytest.raises(ReplayError, match="UTF-8"):
        list(_sse_lines(response))


@pytest.mark.parametrize("invalid", [None, False, [], "wrong"])
def test_nonobject_unary_and_streamed_choices_fail_as_replay_errors(
    invalid: Any,
) -> None:
    payload = {"id": "response-1", "choices": [invalid]}
    with pytest.raises(ReplayError, match="choice.*object"):
        normalize_unary(payload)
    with pytest.raises(ReplayError, match="choice.*object"):
        assemble_sse(_stream([payload]))


@pytest.mark.parametrize("invalid", [None, False, [], "wrong"])
@pytest.mark.parametrize("field", ["tool_call", "function"])
def test_nonobject_tool_fields_fail_as_replay_errors(invalid: Any, field: str) -> None:
    call = {"index": 0, "id": "call-1", "type": "function", "function": invalid}
    if field == "tool_call":
        call = invalid
    message = {"role": "assistant", "content": None, "tool_calls": [call]}
    payload = {
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}]
    }
    with pytest.raises(ReplayError):
        normalize_unary(payload)
    with pytest.raises(ReplayError):
        assemble_sse(_stream([_chunk(message, "tool_calls")]))


@pytest.mark.parametrize("mode", ["unary", "sse"])
def test_malformed_wire_response_is_a_product_failure_with_complete_worker_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    corpus = load_corpus(FIXTURES, 1)
    case = corpus.cases[0]

    def malformed_response(
        session: requests.Session, url: str, **kwargs: Any
    ) -> requests.Response:
        request = loads(kwargs["data"])
        annotation = request["nvext"]["annotations"][-1]
        execution_id = loads(annotation.removeprefix(runner.ANNOTATION_PREFIX))[
            "execution_id"
        ]
        ingress = {
            "token_ids": case.expected_preprocessed["token_ids"],
            "sampling_options": {"temperature": 0, "seed": 0, "n": 1},
            "stop_conditions": {"max_tokens": 4096, "stop_token_ids_hidden": [1]},
            "eos_token_ids": [1],
        }
        write_json(tmp_path / "worker" / f"{execution_id}.request.json", ingress)
        write_json(
            tmp_path / "worker" / f"{execution_id}.emission.json",
            {
                "state": "completed",
                "terminal_count": 1,
                "token_ids": [
                    token
                    for event in case.worker_events
                    for token in event["token_ids"]
                ],
            },
        )
        payload = {"id": "response-1", "choices": [None]}
        response = requests.Response()
        response.status_code = 200
        response.encoding = "utf-8"
        response._content = (
            "\n".join(_stream([payload])) + "\n" if mode == "sse" else dumps(payload)
        ).encode("utf-8")
        response._content_consumed = True
        return response

    monkeypatch.setattr(requests.Session, "post", malformed_response)
    result = runner._exchange(
        case,
        mode,
        "whole",
        corpus,
        RunOptions(FIXTURES, tmp_path, tmp_path),
        "http://unused",
    )
    assert result["status"] == "fail"
    assert result["infra_errors"] == []
    assert result["failures"][0]["path"] == "/wire"


@pytest.mark.parametrize("mode", ["unary", "sse"])
@pytest.mark.parametrize("http_status,expected", [(400, "fail"), (503, "infra_error")])
def test_frontend_rejection_without_worker_ingress_is_a_product_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    http_status: int,
    expected: str,
) -> None:
    corpus = load_corpus(FIXTURES, 1)

    def rejected(
        session: requests.Session, url: str, **kwargs: Any
    ) -> requests.Response:
        response = requests.Response()
        response.status_code = http_status
        response.encoding = "utf-8"
        response._content = b'{"error":"rejected"}'
        response._content_consumed = True
        return response

    monkeypatch.setattr(requests.Session, "post", rejected)
    result = runner._exchange(
        corpus.cases[0],
        mode,
        "whole",
        corpus,
        RunOptions(FIXTURES, tmp_path, tmp_path),
        "http://unused",
    )
    assert result["status"] == expected
    assert result["failures"] == [
        {
            "boundary": "response",
            "path": "/http_status",
            "actual": http_status,
            "expected": 200,
        }
    ]
    assert bool(result["infra_errors"]) == (expected == "infra_error")


@pytest.mark.parametrize(
    "variant", ["no_done", "after_finish", "double_finish", "changed_id"]
)
def test_invalid_sse_terminal_and_tool_id_sequences_fail(variant: str) -> None:
    chunks = [_chunk({"role": "assistant", "content": "a"}), _chunk({}, "stop")]
    if variant in ("after_finish", "double_finish"):
        chunks.append(
            _chunk(
                {"content": "b"} if variant == "after_finish" else {},
                "stop" if variant == "double_finish" else None,
            )
        )
    if variant == "changed_id":
        chunks = [
            _chunk(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "one",
                            "function": {"name": "f", "arguments": "{"},
                        }
                    ],
                }
            ),
            _chunk(
                {
                    "tool_calls": [
                        {"index": 0, "id": "two", "function": {"arguments": "}"}}
                    ]
                },
                "tool_calls",
            ),
        ]
    with pytest.raises(ReplayError):
        assemble_sse(_stream(chunks, done=variant != "no_done"))


def test_unary_requires_unique_generated_call_ids() -> None:
    call = {
        "id": "same",
        "type": "function",
        "function": {"name": "f", "arguments": "{}"},
    }
    payload = {
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [call, call],
                },
            }
        ]
    }
    with pytest.raises(ReplayError):
        normalize_unary(payload)


@pytest.mark.parametrize("invalid", [False, 0, "", {}])
def test_wrong_wire_tool_calls_type_cannot_pass_a_no_tool_golden(invalid) -> None:
    message = {"role": "assistant", "content": "Six sides.", "tool_calls": invalid}
    payload = {"choices": [{"index": 0, "finish_reason": "stop", "message": message}]}
    with pytest.raises(ReplayError, match="tool_calls.*array"):
        normalize_unary(payload)
    with pytest.raises(ReplayError, match="tool_calls.*array"):
        assemble_sse(_stream([_chunk(message, "stop")]))


def test_baseline_separates_fix_from_unjudged_change() -> None:
    previous = {"status": "fail", "preprocessed_sha256": "a", "response_sha256": "a"}
    current = {"status": "pass", "preprocessed_sha256": "a", "response_sha256": "b"}
    assert compare_baseline(current, previous) == "fix"
    previous["status"] = "pass"
    assert compare_baseline(current, previous) == "unjudged_change"
    current["status"] = "fail"
    assert compare_baseline(current, previous) == "new_failure"
    assert compare_baseline(current, None) == "infrastructure_unjudged"


def _baseline_files(directory: Path, *, exit_code: int = 0, completed: int = 1) -> str:
    key = dumps(["case", "unary", "whole"])
    summary = {
        "identity": {"test": "identity"},
        "exit_code": exit_code,
        "coverage": {"executions_planned": 1, "executions_completed": completed},
    }
    (directory / "summary.json").write_text(dumps(summary))
    (directory / "observations.jsonl").write_text(
        dumps({"key": loads(key), "status": "pass"}) + "\n"
    )
    return key


@pytest.mark.parametrize(
    "variant", ["exit_2", "preflight_exit_2", "partial_coverage", "missing_row"]
)
def test_incomplete_baseline_does_not_create_product_attention(
    tmp_path: Path, variant: str
) -> None:
    key = _baseline_files(
        tmp_path,
        exit_code=2 if variant in ("exit_2", "preflight_exit_2") else 0,
        completed=0 if variant == "partial_coverage" else 1,
    )
    if variant == "missing_row":
        (tmp_path / "observations.jsonl").write_text("")
    if variant == "preflight_exit_2":
        write_json(tmp_path / "summary.json", {"exit_code": 2, "status": "infra_error"})
    assert _baseline(tmp_path, {"test": "identity"}, {key}) == (
        "baseline_incomplete",
        {},
    )


@pytest.mark.parametrize("record", [None, {}, {"key": None}, {"key": ["case"]}])
def test_malformed_baseline_rows_raise_replay_error(
    tmp_path: Path, record: Any
) -> None:
    key = _baseline_files(tmp_path)
    (tmp_path / "observations.jsonl").write_text(dumps(record) + "\n")
    with pytest.raises(ReplayError, match="baseline observation"):
        _baseline(tmp_path, {"test": "identity"}, {key})


def test_complete_baseline_is_comparable(tmp_path: Path) -> None:
    key = _baseline_files(tmp_path)
    status, rows = _baseline(tmp_path, {"test": "identity"}, {key})
    assert status == "compared" and rows[key]["status"] == "pass"


@pytest.mark.parametrize("failure", ["options", "schedule", "corpus", "assets"])
def test_cli_preflight_failure_writes_summary_and_junit(
    tmp_path: Path, failure: str
) -> None:
    output = tmp_path / "results"
    args = [
        "run",
        "--corpus",
        str(tmp_path / "missing" if failure == "corpus" else FIXTURES),
        "--model-dir",
        str(tmp_path / "missing-assets"),
        "--output-dir",
        str(output),
    ]
    if failure == "options":
        args += ["--concurrency", "0"]
    elif failure == "schedule":
        args += ["--schedules", "interval0"]
    assert main(args) == 2
    summary = loads((output / "summary.json").read_bytes())
    assert summary["status"] == "infra_error"
    if failure == "schedule":
        assert summary["infrastructure_errors"] == ["unsupported mode or schedule"]
    suite = ET.parse(output / "junit.xml").getroot()
    assert suite.attrib["errors"] == "1"
    assert suite.find("testcase/error") is not None


def test_cli_malformed_baseline_writes_summary_and_junit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    output = tmp_path / "results"
    options = RunOptions(FIXTURES, tmp_path, output, baseline=baseline)
    identity = runner.comparison_identity(load_corpus(FIXTURES), options, {})
    write_json(
        baseline / "summary.json",
        {
            "identity": identity,
            "exit_code": 0,
            "coverage": {"executions_planned": 1, "executions_completed": 1},
        },
    )
    (baseline / "observations.jsonl").write_text('{"status":"pass"}\n')
    monkeypatch.setattr(runner, "verify_assets", lambda *_: {})
    assert (
        main(
            [
                "run",
                "--corpus",
                str(FIXTURES),
                "--model-dir",
                str(tmp_path),
                "--output-dir",
                str(output),
                "--baseline",
                str(baseline),
            ]
        )
        == 2
    )
    summary = loads((output / "summary.json").read_bytes())
    assert "baseline observation" in summary["infrastructure_errors"][0]
    assert ET.parse(output / "junit.xml").getroot().attrib["errors"] == "1"


def test_replay_environment_drops_inherited_routes_and_does_not_report_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DYN_MIGRATION_LIMIT", "99")
    monkeypatch.setenv("DYN_DEFAULT_CHAT_TEMPLATE_KWARGS", '{"enable_thinking":false}')
    monkeypatch.setenv("DYN_TOKENIZER", "wrong-model")
    monkeypatch.setenv("DYN_REPLAY_HARNESS_REVISION", "parent-metadata")
    monkeypatch.setenv("TIKTOKEN_ENCODINGS_BASE", "/wrong-vocab")
    monkeypatch.setenv("DYNAMO_PARSERS_DISABLE_QUOTE_AWARE_PARSING", "1")
    monkeypatch.setenv("HF_TOKEN", "test-credential-must-not-be-reported")
    env = _environment(tmp_path)
    assert (
        not {
            "DYN_MIGRATION_LIMIT",
            "DYN_DEFAULT_CHAT_TEMPLATE_KWARGS",
            "DYN_TOKENIZER",
            "DYN_REPLAY_HARNESS_REVISION",
            "TIKTOKEN_ENCODINGS_BASE",
            "DYNAMO_PARSERS_DISABLE_QUOTE_AWARE_PARSING",
        }
        & env.keys()
    )
    assert env["DYN_DISCOVERY_BACKEND"] == "file"
    report = _execution_configuration(["worker"], ["frontend"], env)
    assert report["environment"]["DYN_FILE_KV"] == str(tmp_path / "discovery")
    assert "HF_TOKEN" not in report["environment"]
    assert "test-credential-must-not-be-reported" not in dumps(report)


@pytest.mark.timeout(20)
@pytest.mark.parametrize("corpus", [FIXTURES, GPT_OSS])
def test_startup_report_pins_migration_and_preserves_parent_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corpus: Path
) -> None:
    monkeypatch.setattr(
        runner, "verify_assets", lambda selected, _: selected.profile["model"]["assets"]
    )
    monkeypatch.setattr(runner, "allocate_port", lambda *_: 12345)
    monkeypatch.setattr(runner, "deallocate_port", lambda *_: None)
    monkeypatch.setenv("DYN_REPLAY_HARNESS_REVISION", "harness-metadata")
    monkeypatch.setenv("TIKTOKEN_ENCODINGS_BASE", "/unverified")
    child_env: dict[str, str] = {}

    def unavailable_process(**kwargs: Any) -> None:
        child_env.update(kwargs["env"])
        raise RuntimeError("test startup failure")

    monkeypatch.setattr(runner, "ManagedProcess", unavailable_process)
    code, summary = runner.run(RunOptions(corpus, tmp_path, tmp_path / "results"))
    assert code == 2
    command = summary["build"]["execution"]["frontend_command"]
    assert command[command.index("--migration-limit") + 1] == "0"
    assert summary["harness_revision"] == "harness-metadata"
    reported = summary["build"]["execution"]["environment"]
    assert "DYN_REPLAY_HARNESS_REVISION" not in reported
    for env in (child_env, reported):
        if corpus == GPT_OSS:
            assert env["TIKTOKEN_ENCODINGS_BASE"] == str(tmp_path.resolve())
        else:
            assert "TIKTOKEN_ENCODINGS_BASE" not in env
    foreign = tmp_path / "foreign-cwd"
    package = foreign
    for name in ("tests", "frontend", "trace_replay"):
        package /= name
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
    decoy = package / "worker.py"
    decoy.write_text("raise RuntimeError('foreign worker must not execute')\n")
    probe = "import importlib.util; print(importlib.util.find_spec('tests.frontend.trace_replay.worker').origin)"
    expected = Path(runner.__file__).parent / "worker.py"
    for key in ("worker_command", "frontend_command"):
        child = summary["build"]["execution"][key]
        assert child[:3] == [sys.executable, "-P", "-m"]
        prefix = child[: child.index("-m")]
        resolved = subprocess.run(
            [*prefix, "-c", probe],
            cwd=foreign,
            env=_environment(tmp_path),
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        assert Path(resolved.stdout.strip()) == expected
        unhardened = subprocess.run(
            [prefix[0], "-c", probe],
            cwd=foreign,
            env=_environment(tmp_path),
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        assert Path(unhardened.stdout.strip()) == decoy


@pytest.mark.parametrize("separator", ["\u0085", "\u2028", "\u2029"])
def test_seed_unicode_line_separators_are_string_data(separator: str) -> None:
    seed = {
        "id": "unicode",
        "source": {"kind": "authored", "context": {}},
        "request": {
            "model": "model",
            "messages": [{"role": "user", "content": "a" + separator + "b"}],
        },
    }
    assert read_request_seeds((dumps(seed) + "\n").encode("utf-8"), "model") == [seed]


@pytest.mark.parametrize("encoding", ["utf-16", "utf-8-sig"])
def test_seed_encoding_is_strict_utf8_without_bom(encoding: str) -> None:
    seed = {
        "id": "bad-encoding",
        "source": {"kind": "authored"},
        "request": {"model": "model"},
    }
    with pytest.raises(ReplayError):
        read_request_seeds(dumps(seed).encode(encoding), "model")
