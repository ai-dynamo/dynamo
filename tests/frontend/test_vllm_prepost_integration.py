# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Generator

import pytest
import requests

from tests.frontend.test_prepost import OUTPUTS_INTERVAL_20
from tests.utils.constants import QWEN
from tests.utils.managed_process import DynamoFrontendProcess, ManagedProcess
from tests.utils.port_utils import ServicePorts

logger = logging.getLogger(__name__)

TEST_MODEL = QWEN
CAPTURE_PATH_ENV = "DYN_VLLM_PREPOST_CAPTURE_PATH"
# The stub worker's published token budget; ordinary test prompts are far below it.
TOKEN_BUDGET_LIMIT = 2048
# A prompt holding one of these makes the stub worker raise when its handler is called.
ENTRY_INVALID_MARKER = "raise-invalid-at-entry"
ENTRY_OVERLOAD_MARKER = "raise-overload-at-entry"

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_gutenberg_books",
        "description": "Search for books in the Project Gutenberg library",
        "parameters": {
            "type": "object",
            "properties": {
                "search_terms": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of search terms to find books",
                }
            },
            "required": ["search_terms"],
        },
    },
}

pytestmark = [
    pytest.mark.vllm,
    pytest.mark.core,
    # gpu_1 not gpu_0: vLLM DeviceConfig(device='auto') fails on CPU-only arm64
    # runners with "Failed to infer device type" even for mock tests.
    pytest.mark.gpu_1,
    pytest.mark.xpu_1,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.pre_merge,
    pytest.mark.integration,
    pytest.mark.parallel,
    pytest.mark.model(TEST_MODEL),
]


class MockVllmPrepostWorkerProcess(ManagedProcess):
    """Test worker that captures frontend tokenized requests."""

    def __init__(
        self,
        request,
        *,
        frontend_port: int,
        capture_path: Path,
        worker_id: str = "vllm-prepost-worker",
    ) -> None:
        env = os.environ.copy()
        env[CAPTURE_PATH_ENV] = str(capture_path)

        super().__init__(
            command=["python3", "-m", "tests.frontend.vllm_prepost_worker"],
            env=env,
            health_check_urls=[
                (
                    f"http://localhost:{frontend_port}/v1/models",
                    self._check_models_api,
                )
            ],
            timeout=60,
            display_output=True,
            terminate_all_matching_process_names=False,
            straggler_commands=["-m tests.frontend.vllm_prepost_worker"],
            log_dir=f"{request.node.name}_{worker_id}",
        )

    @staticmethod
    def _check_models_api(response: requests.Response) -> bool:
        try:
            if response.status_code != 200:
                return False
            data = response.json()
        except (ValueError, KeyError):
            return False

        for model in data.get("data", []):
            if model.get("id") == TEST_MODEL:
                return True
        return False


def _read_captured_request(path: Path, timeout_s: float = 20.0) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        time.sleep(0.1)
    raise AssertionError(f"Timed out waiting for captured request at {path}")


def _collect_stream_chunks(response: requests.Response) -> list[dict[str, Any]]:
    response.raise_for_status()

    chunks: list[dict[str, Any]] = []
    saw_done = False
    for line in response.iter_lines(decode_unicode=True):
        if not line:
            continue
        assert line.startswith("data: "), f"Unexpected SSE line: {line!r}"
        payload = line[len("data: ") :]
        if payload == "[DONE]":
            saw_done = True
            break
        chunks.append(json.loads(payload))

    assert saw_done, "Missing [DONE] marker in SSE stream"
    assert chunks, "Expected streamed chunks but got none"
    return chunks


def _collect_reasoning(chunks: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for chunk in chunks:
        for choice in chunk.get("choices", []):
            reasoning = (choice.get("delta") or {}).get("reasoning_content")
            if reasoning is not None:
                parts.append(reasoning)
    return "".join(parts)


def _collect_tool_calls(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[int, dict[str, Any]] = {}

    for chunk in chunks:
        for choice in chunk.get("choices", []):
            for tool_call in (choice.get("delta") or {}).get("tool_calls") or []:
                idx = tool_call["index"]
                if idx not in merged:
                    merged[idx] = {
                        "id": tool_call.get("id"),
                        "type": tool_call.get("type"),
                        "function": {
                            "name": tool_call.get("function", {}).get("name"),
                            "arguments": tool_call.get("function", {}).get(
                                "arguments", ""
                            ),
                        },
                    }
                    continue

                existing = merged[idx]
                if tool_call.get("id") and not existing["id"]:
                    existing["id"] = tool_call["id"]
                if tool_call.get("type") and not existing["type"]:
                    existing["type"] = tool_call["type"]

                incoming_fn = tool_call.get("function", {})
                if incoming_fn.get("name") and not existing["function"]["name"]:
                    existing["function"]["name"] = incoming_fn["name"]
                if incoming_fn.get("arguments"):
                    existing["function"]["arguments"] += incoming_fn["arguments"]

    return [merged[idx] for idx in sorted(merged)]


@pytest.fixture(scope="function")
def start_services(
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports: ServicePorts,
    tmp_path: Path,
) -> Generator[tuple[int, Path], None, None]:
    _ = runtime_services_dynamic_ports

    frontend_port = dynamo_dynamic_ports.frontend_port
    capture_path = tmp_path / "captured_request.json"

    with DynamoFrontendProcess(
        request,
        frontend_port=frontend_port,
        extra_args=[
            "--dyn-chat-processor",
            "vllm",
            "--discovery-backend",
            "etcd",  # Started by the fixture
            "--request-plane",
            "tcp",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "hermes",
            "--reasoning-parser",
            "qwen3",
        ],
        extra_env={
            "DYN_VLLM_STREAM_INTERVAL": "20",
            "DYN_HTTP_OVERLOAD_STATUS_CODE": "529",
        },
        terminate_all_matching_process_names=False,
    ):
        logger.info("Frontend started on port %s", frontend_port)
        with MockVllmPrepostWorkerProcess(
            request,
            frontend_port=frontend_port,
            capture_path=capture_path,
        ):
            logger.info("vLLM pre/post test worker registered model %s", TEST_MODEL)
            yield frontend_port, capture_path


@pytest.mark.timeout(180)  # 0-GiB unit test, floor 180s (3x observed 43s)
def test_vllm_chat_processor_tokenizes_and_streams_tool_calls(
    start_services: tuple[int, Path],
) -> None:
    frontend_port, capture_path = start_services

    payload = {
        "model": TEST_MODEL,
        "messages": [
            {
                "role": "user",
                "content": "What are the titles of some James Joyce books? Use the tool to search.",
            }
        ],
        "tools": [SEARCH_TOOL],
        "tool_choice": "auto",
        "stream": True,
        "max_tokens": 128,
        "nvext": {"agent_hints": {"osl": 64}},
    }

    response = requests.post(
        f"http://localhost:{frontend_port}/v1/chat/completions",
        json=payload,
        headers={"x-dynamo-session-id": "session-123"},
        timeout=60,
        stream=True,
    )
    chunks = _collect_stream_chunks(response)
    captured = _read_captured_request(capture_path)

    assert captured["model"] == TEST_MODEL
    assert isinstance(captured["token_ids"], list) and captured["token_ids"]
    # The processor sets none of these: Dynamo fills them from the client's
    # request and its session header.
    assert captured["agent_context"]["session_id"] == "session-123"
    assert captured["image_cache_scope"] == "session-123"
    assert captured["routing"]["expected_output_tokens"] == 64

    guided_decoding = captured["sampling_options"].get("guided_decoding")
    assert isinstance(guided_decoding, dict)
    structural_tag = guided_decoding.get("structural_tag")
    assert isinstance(structural_tag, dict)
    serialized_tag = json.dumps(structural_tag)
    assert "search_gutenberg_books" in serialized_tag
    assert "search_terms" in serialized_tag

    decoded_prompt = captured["decoded_prompt"]
    assert "What are the titles of some James Joyce books?" in decoded_prompt
    assert "search_gutenberg_books" in decoded_prompt

    reasoning = _collect_reasoning(chunks)
    assert "titles of some James Joyce books" in reasoning

    tool_calls = _collect_tool_calls(chunks)
    assert len(tool_calls) == 1
    tool_call = tool_calls[0]
    assert tool_call["function"]["name"] == "search_gutenberg_books"
    assert json.loads(tool_call["function"]["arguments"]) == {
        "search_terms": ["James Joyce", "Project Gutenberg"],
    }

    content = "".join(
        (choice.get("delta") or {}).get("content") or ""
        for chunk in chunks
        for choice in chunk.get("choices", [])
    )
    assert "<tool_call>" not in content
    assert "</tool_call>" not in content

    finish_reasons = [
        choice.get("finish_reason")
        for chunk in chunks
        for choice in chunk.get("choices", [])
        if choice.get("finish_reason")
    ]
    assert finish_reasons, "Expected at least one finish_reason"
    assert set(finish_reasons) <= {"stop", "tool_calls"}


@pytest.mark.timeout(180)  # 0-GiB unit test, floor 180s (3x observed 43s)
def test_vllm_chat_processor_forwards_max_thinking_tokens(
    start_services: tuple[int, Path],
) -> None:
    """nvext.max_thinking_tokens reaches the worker as
    stop_conditions.max_thinking_tokens after the Python frontend processes it."""
    frontend_port, capture_path = start_services

    payload = {
        "model": TEST_MODEL,
        "messages": [{"role": "user", "content": "Solve: 1+1."}],
        "max_tokens": 32,
        "nvext": {"max_thinking_tokens": 16},
    }

    response = requests.post(
        f"http://localhost:{frontend_port}/v1/chat/completions",
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    captured = _read_captured_request(capture_path)

    assert captured["stop_conditions"]["max_thinking_tokens"] == 16


@pytest.mark.timeout(180)
def test_vllm_chat_processor_forwards_thinking_token_budget(
    start_services: tuple[int, Path],
) -> None:
    """Root-level `thinking_token_budget` reaches the worker as
    stop_conditions.max_thinking_tokens after the Python frontend processes it."""
    frontend_port, capture_path = start_services

    payload = {
        "model": TEST_MODEL,
        "messages": [{"role": "user", "content": "Solve: 1+1."}],
        "max_tokens": 32,
        "thinking_token_budget": 32,
    }

    response = requests.post(
        f"http://localhost:{frontend_port}/v1/chat/completions",
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    captured = _read_captured_request(capture_path)

    assert captured["stop_conditions"]["max_thinking_tokens"] == 32


@pytest.mark.timeout(180)
def test_vllm_chat_processor_thinking_token_budget_overrides_nvext(
    start_services: tuple[int, Path],
) -> None:
    """Root-level `thinking_token_budget` takes precedence over the legacy
    nvext.max_thinking_tokens field."""
    frontend_port, capture_path = start_services

    payload = {
        "model": TEST_MODEL,
        "messages": [{"role": "user", "content": "Solve: 1+1."}],
        "max_tokens": 32,
        "thinking_token_budget": 32,
        "nvext": {"max_thinking_tokens": 16},
    }

    response = requests.post(
        f"http://localhost:{frontend_port}/v1/chat/completions",
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    captured = _read_captured_request(capture_path)

    assert captured["stop_conditions"]["max_thinking_tokens"] == 32


@pytest.mark.timeout(180)
def test_vllm_responses_processor_forwards_thinking_token_budget(
    start_services: tuple[int, Path],
) -> None:
    """Root-level `thinking_token_budget` on a request reaches the
    worker as stop_conditions.max_thinking_tokens after JSON deserialization."""
    frontend_port, capture_path = start_services

    payload = {
        "model": TEST_MODEL,
        "input": "Solve: 1+1.",
        "max_output_tokens": 32,
        "stream": False,
        "thinking_token_budget": 32,
    }

    response = requests.post(
        f"http://localhost:{frontend_port}/v1/responses",
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    captured = _read_captured_request(capture_path)

    assert captured["stop_conditions"]["max_thinking_tokens"] == 32


@pytest.mark.timeout(180)
def test_vllm_responses_processor_thinking_token_budget_overrides_nvext(
    start_services: tuple[int, Path],
) -> None:
    """Root-level `thinking_token_budget` takes precedence over the legacy
    nvext.max_thinking_tokens field."""
    frontend_port, capture_path = start_services

    payload = {
        "model": TEST_MODEL,
        "input": "Solve: 1+1.",
        "max_output_tokens": 32,
        "stream": False,
        "thinking_token_budget": 32,
        "nvext": {"max_thinking_tokens": 16},
    }

    response = requests.post(
        f"http://localhost:{frontend_port}/v1/responses",
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    captured = _read_captured_request(capture_path)

    assert captured["stop_conditions"]["max_thinking_tokens"] == 32


@pytest.mark.timeout(180)
def test_vllm_responses_processor_forwards_max_thinking_tokens(
    start_services: tuple[int, Path],
) -> None:
    """Legacy nvext.max_thinking_tokens alone on request still
    reaches the worker as stop_conditions.max_thinking_tokens."""
    frontend_port, capture_path = start_services

    payload = {
        "model": TEST_MODEL,
        "input": "Solve: 1+1.",
        "max_output_tokens": 32,
        "stream": False,
        "nvext": {"max_thinking_tokens": 16},
    }

    response = requests.post(
        f"http://localhost:{frontend_port}/v1/responses",
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    captured = _read_captured_request(capture_path)

    assert captured["stop_conditions"]["max_thinking_tokens"] == 16


@pytest.mark.timeout(180)
def test_vllm_chat_processor_rejects_prompt_over_token_budget(
    start_services: tuple[int, Path],
) -> None:
    """A prompt over the worker's token budget is a context-length error that
    names the limit, as on Dynamo's own preprocessing path."""
    frontend_port, _ = start_services
    payload = {
        "model": TEST_MODEL,
        "messages": [{"role": "user", "content": "word " * (TOKEN_BUDGET_LIMIT + 100)}],
        "max_tokens": 8,
    }

    response = requests.post(
        f"http://localhost:{frontend_port}/v1/chat/completions",
        json=payload,
        timeout=60,
    )

    assert response.status_code == 400
    assert f"maximum context length is {TOKEN_BUDGET_LIMIT} tokens" in response.text


@pytest.mark.timeout(180)
def test_vllm_chat_processor_keeps_worker_error_raised_at_handler_entry(
    start_services: tuple[int, Path],
) -> None:
    """Invalid input goes first because an overload stops routing to the
    only worker for a second."""
    frontend_port, _ = start_services

    def post(marker: str) -> requests.Response:
        return requests.post(
            f"http://localhost:{frontend_port}/v1/chat/completions",
            json={
                "model": TEST_MODEL,
                "messages": [{"role": "user", "content": marker}],
                "max_tokens": 8,
            },
            timeout=60,
        )

    invalid = post(ENTRY_INVALID_MARKER)
    assert invalid.status_code == 400, invalid.text
    assert "rejected at handler entry" in invalid.text

    overloaded = post(ENTRY_OVERLOAD_MARKER)
    assert overloaded.status_code == 529, overloaded.text
    assert (
        overloaded.json()["error"]["message"] == "overloaded at handler entry"
    ), overloaded.text


@pytest.mark.parametrize("request_plane", ["tcp"], indirect=True)
@pytest.mark.parametrize("event_plane", ["zmq"], indirect=True)
@pytest.mark.timeout(90)  # ~25s including setup/teardown; 3x rounded up.
def test_vllm_chat_processor_local_stop_preserves_stream_terminal(
    start_services: tuple[int, Path],
) -> None:
    """A frontend string stop must retain terminal usage across HTTP requests."""
    frontend_port, capture_path = start_services
    payload = {
        "model": TEST_MODEL,
        "messages": [{"role": "user", "content": "Name some James Joyce books."}],
        "stop": ["James Joyce"],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 128,
    }

    for _ in range(2):
        with requests.post(
            f"http://localhost:{frontend_port}/v1/chat/completions",
            json=payload,
            timeout=60,
            stream=True,
        ) as response:
            chunks = _collect_stream_chunks(response)

        terminal_choices = [
            choice
            for chunk in chunks
            for choice in chunk.get("choices", [])
            if choice.get("finish_reason")
        ]
        assert len(terminal_choices) == 1
        assert terminal_choices[0]["finish_reason"] == "stop"
        assert "James Joyce" not in _collect_reasoning(chunks)

        usages = [chunk["usage"] for chunk in chunks if chunk.get("usage")]
        assert usages, "Local stop must preserve the terminal usage chunk"
        captured = _read_captured_request(capture_path)
        assert usages[-1]["prompt_tokens"] == len(captured["token_ids"])
        # "James Joyce" ends 14 tokens into the second frame. vLLM drops the six
        # tokens after it, so they are not counted, as on Dynamo's own path.
        assert (
            usages[-1]["completion_tokens"]
            == len(OUTPUTS_INTERVAL_20[0].token_ids) + 14
        )
