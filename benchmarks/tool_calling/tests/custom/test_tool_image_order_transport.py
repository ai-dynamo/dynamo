# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dispatch the tool-result order cases to a stub server that reads like a model.

The stub answers from the request it receives, so these tests check the whole
Custom path (request building, both transport modes and answer validation)
and show that each vision case catches the two failure classes seen in
production: images that drift to another tool result when a template reorders
results (frontend-crates #753), and tool-result images an engine rejects
because the template rendered no slot for them (the Gemma 4 recipe template).
The text-only case, which every model runs, fails when a result is lost.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import struct
import sys
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "custom"
sys.path.insert(0, str(ROOT))

import tool_calling_probe as probe  # noqa: E402 -- Custom also supports direct script entrypoints.
from regression_cases import (  # noqa: E402 -- Custom also supports direct script entrypoints.
    capability_regression_case_ids,
)

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]

_VISION_IDS = capability_regression_case_ids()["vision"]
_OUT_OF_ORDER_IDS = tuple(
    case_id for case_id in _VISION_IDS if case_id != "regression_tool_images_in_order"
)
_NAMES = {
    (255, 0, 0): "red",
    (0, 255, 0): "green",
    (0, 0, 255): "blue",
    (255, 255, 0): "yellow",
}


def _color(url: str) -> str:
    png = base64.b64decode(url.removeprefix("data:image/png;base64,"))
    offset, data = 8, b""
    while offset < len(png):
        length = struct.unpack(">I", png[offset : offset + 4])[0]
        if png[offset + 4 : offset + 8] == b"IDAT":
            data += png[offset + 8 : offset + 8 + length]
        offset += length + 12
    pixels = zlib.decompress(data)
    return _NAMES[(pixels[1], pixels[2], pixels[3])]


def _parts(message: dict) -> list[dict]:
    content = message.get("content")
    return content if isinstance(content, list) else []


def _rendered_owners(messages: list[dict], sort_results: bool) -> list[tuple[str, int]]:
    """Owners and image counts in prompt order; sorting mimics GLM-5.3-Flash."""

    rendered: list[dict] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        rendered.append(message)
        index += 1
        calls = [call["id"] for call in message.get("tool_calls") or ()]
        run = []
        while index < len(messages) and messages[index]["role"] == "tool":
            run.append(messages[index])
            index += 1
        if sort_results:
            run.sort(key=lambda result: calls.index(result["tool_call_id"]))
        rendered.extend(run)
    owners = []
    for message in rendered:
        owner = None
        count = 0
        for part in _parts(message):
            if part["type"] == "text" and part["text"].startswith("Reference "):
                owner = part["text"].removeprefix("Reference ")[0]
            elif part["type"] == "image_url":
                count += 1
        if owner is not None:
            owners.append((owner, count))
    return owners


def _answer(payload: dict, behavior: str) -> dict | None:
    messages = payload["messages"]
    text_results = [
        message["content"]
        for message in messages
        if message["role"] == "tool" and isinstance(message.get("content"), str)
    ]
    if text_results:
        # Text-only results: answer from every result the prompt kept.
        if behavior == "loses_a_tool_result":
            text_results = text_results[:-1]
        return dict(
            text.removeprefix("Reference ").split(": code ") for text in text_results
        )
    if behavior == "drops_tool_images" and any(
        part["type"] == "image_url"
        for message in messages
        if message["role"] == "tool"
        for part in _parts(message)
    ):
        return None
    # Images are supplied in request order; each prompt slot takes the next one.
    supplied = [
        _color(part["image_url"]["url"])
        for message in messages
        for part in _parts(message)
        if part["type"] == "image_url"
    ]
    answer: dict[str, list[str]] = {}
    for owner, count in _rendered_owners(messages, behavior == "sorts_results"):
        answer[owner], supplied = supplied[:count], supplied[count:]
    return answer


@pytest.fixture(scope="module")
def _vision_server():
    state: dict = {"behavior": "correct", "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append(payload)
            answer = _answer(payload, state["behavior"])
            if answer is None:
                body = json.dumps(
                    {"error": {"message": "image placeholders do not match images"}}
                ).encode()
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            content = json.dumps(answer, separators=(",", ":"))
            if payload["stream"]:
                chunks = [
                    {
                        "id": "chat_1",
                        "model": "cpu",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": content},
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": "chat_1",
                        "model": "cpu",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    },
                ]
                body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
                body += "data: [DONE]\n\n"
                content_type = "text/event-stream"
            else:
                body = json.dumps(
                    {
                        "id": "chat_1",
                        "model": "cpu",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": content},
                            }
                        ],
                    }
                )
                content_type = "application/json"
            wire = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(wire)))
            self.end_headers()
            self.wfile.write(wire)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions", state
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)


@pytest.fixture
def vision_endpoint(_vision_server):
    url, state = _vision_server
    state.update(behavior="correct", requests=[])
    return url, state


def _run(case_id: str, mode: str, url: str) -> dict:
    case = next(c for c in probe.build_cases("generic") if c.case_id == case_id)
    return probe.run_case(
        dataclasses.replace(case, available_capabilities=("vision",)),
        mode,
        iteration=1,
        url=url,
        api_key=None,
        model="cpu",
        temperature=0,
        max_tokens=256,
        timeout=5,
        extra_headers={},
        raw_chars=20000,
        record_success_raw=True,
    )


@pytest.mark.parametrize("mode", ["nonstream", "stream"])
@pytest.mark.parametrize("case_id", _VISION_IDS)
def test_vision_cases_pass_when_images_keep_their_owners(
    vision_endpoint, case_id, mode
):
    url, state = vision_endpoint
    record = _run(case_id, mode, url)

    assert record["pass"], record["errors"]
    payload = state["requests"][-1]
    case = next(c for c in probe.build_cases("generic") if c.case_id == case_id)
    assert case.expected_json is not None
    sent = sum(
        part["type"] == "image_url"
        for message in payload["messages"]
        for part in _parts(message)
    )
    assert sent == sum(len(colors) for colors in case.expected_json.values())
    for field, value in (case.request_overrides or {}).items():
        if field != "chat_template_kwargs":
            assert payload[field] == value


@pytest.mark.parametrize("mode", ["nonstream", "stream"])
@pytest.mark.parametrize("case_id", _OUT_OF_ORDER_IDS)
def test_vision_cases_fail_when_a_reordering_template_strands_images(
    vision_endpoint, case_id, mode
):
    url, state = vision_endpoint
    state["behavior"] = "sorts_results"
    record = _run(case_id, mode, url)

    assert not record["pass"]
    assert "unexpected_content_json" in record["failure_kinds"]


@pytest.mark.parametrize("mode", ["nonstream", "stream"])
@pytest.mark.parametrize("case_id", _VISION_IDS)
def test_vision_cases_fail_when_tool_result_images_have_no_slots(
    vision_endpoint, case_id, mode
):
    url, state = vision_endpoint
    state["behavior"] = "drops_tool_images"
    record = _run(case_id, mode, url)

    assert not record["pass"]


_TEXT_ID = "followup_parallel_results_out_of_order"


@pytest.mark.parametrize("mode", ["nonstream", "stream"])
def test_text_results_out_of_order_pass_when_every_result_arrives(
    vision_endpoint, mode
):
    url, state = vision_endpoint
    case = next(c for c in probe.build_cases("generic") if c.case_id == _TEXT_ID)
    record = _run(_TEXT_ID, mode, url)

    assert not case.required_capabilities
    assert record["pass"], record["errors"]
    payload = state["requests"][-1]
    assert [m["tool_call_id"] for m in payload["messages"] if m["role"] == "tool"] == [
        "call_lookup_c",
        "call_lookup_a",
        "call_lookup_b",
    ]


@pytest.mark.parametrize("mode", ["nonstream", "stream"])
def test_text_results_out_of_order_fail_when_a_result_is_lost(vision_endpoint, mode):
    url, state = vision_endpoint
    state["behavior"] = "loses_a_tool_result"
    record = _run(_TEXT_ID, mode, url)

    assert not record["pass"]
    assert "unexpected_content_json" in record["failure_kinds"]
