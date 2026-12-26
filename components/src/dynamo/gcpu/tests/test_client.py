# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json

import aiohttp
import pytest
from aiohttp import web

from dynamo.gcpu.client import GcpuClient

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.timeout(5),
]


def client(url, **kwargs):
    return GcpuClient(
        url, "test-model", kwargs.get("api_key", "test-key"), kwargs.get("timeout", 2)
    )


async def test_stream_preserves_tools_reasoning_usage_and_utf8(gcpu_server):
    chunks = [
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"reasoning_content": "考える"},
                    "finish_reason": None,
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-1",
                                "type": "function",
                                "function": {"name": "exec", "arguments": "{}"},
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
        {
            "choices": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        },
    ]

    async def stream(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        # Split UTF-8 and SSE framing across transport writes.
        body = (
            b": keepalive\r\n\r\n"
            + b"".join(
                b"data: " + json.dumps(chunk, ensure_ascii=False).encode() + b"\r\n\r\n"
                for chunk in chunks
            )
            + b"data: [DONE]\r\n\r\n"
        )
        for i in range(0, len(body), 7):
            await response.write(body[i : i + 7])
        return response

    async with gcpu_server(stream) as (url, seen):
        bridge = client(url)
        await bridge.start()
        try:
            request = {
                "model": "public-name",
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [{"type": "function", "function": {"name": "exec"}}],
                "stream": False,
            }
            assert [chunk async for chunk in bridge.generate(request, "one")] == chunks
            assert seen[0] == {
                **request,
                "model": "test-model",
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            assert request["stream"] is False
        finally:
            await bridge.close()


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"api_key": "wrong"}, "HTTP 401"),
        ({"health": {"ok": False}}, "not healthy"),
        ({"models": {"data": [{"id": "different"}]}}, "does not serve"),
    ],
)
async def test_start_rejects_unusable_upstream_and_closes_session(
    gcpu_server, kwargs, match
):
    api_key = kwargs.pop("api_key", "test-key")
    async with gcpu_server(**kwargs) as (url, _):
        bridge = client(url, api_key=api_key)
        with pytest.raises(
            (RuntimeError, ValueError, aiohttp.ClientResponseError), match=match
        ):
            await bridge.start()
        assert bridge.session is None
        await bridge.close()


@pytest.mark.parametrize("status", [400, 429, 503])
async def test_http_errors_are_terminal(gcpu_server, status):
    async with gcpu_server(status=status) as (url, _):
        bridge = client(url)
        await bridge.start()
        try:
            with pytest.raises(
                aiohttp.ClientResponseError, match=f"HTTP {status}"
            ) as error:
                _ = [chunk async for chunk in bridge.generate({}, "one")]
            assert error.value.status == status
            assert not bridge._responses
        finally:
            await bridge.close()


@pytest.mark.parametrize(
    "body,match",
    [
        (b'data: {"error": {"message": "failure"}}\n\n', "failed stream"),
        (b"data: []\n\n", "invalid"),
        (b"data: not-json\n\n", "invalid SSE stream"),
        (b'data: {"choices": []}\n\n', r"before \[DONE\]"),
    ],
)
async def test_malformed_or_truncated_stream_fails(gcpu_server, body, match):
    async def stream(request):
        return web.Response(body=body, content_type="text/event-stream")

    async with gcpu_server(stream) as (url, _):
        bridge = client(url)
        await bridge.start()
        try:
            with pytest.raises(RuntimeError, match=match):
                _ = [chunk async for chunk in bridge.generate({}, "one")]
        finally:
            await bridge.close()


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="finite and positive"):
        client("http://127.0.0.1:8811", timeout=timeout)


@pytest.mark.parametrize(
    "url",
    [
        "file:///tmp/gcpu",
        "http://user:pass@localhost:8811",
        "http://localhost/v1",
        "http://localhost?key=secret",
    ],
)
def test_invalid_origin(url):
    with pytest.raises(ValueError, match="origin without credentials"):
        client(url)


async def test_abort_closes_active_stream(gcpu_server):
    finish = asyncio.Event()

    async def stream(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"choices": []}\n\n')
        await asyncio.wait_for(finish.wait(), 2)
        return response

    async with gcpu_server(stream) as (url, _):
        bridge = client(url)
        await bridge.start()
        output = bridge.generate({}, "cancel")
        try:
            assert await anext(output) == {"choices": []}
            await bridge.abort("cancel")
            with pytest.raises(aiohttp.ClientConnectionError):
                await anext(output)
            assert not bridge._responses
        finally:
            finish.set()
            await output.aclose()
            await bridge.close()


async def test_abort_before_headers_cancels_request(gcpu_server):
    entered, finish = asyncio.Event(), asyncio.Event()

    async def stream(request):
        entered.set()
        await asyncio.wait_for(finish.wait(), 2)
        return web.Response()

    async with gcpu_server(stream) as (url, _):
        bridge = client(url)
        await bridge.start()
        output = bridge.generate({}, "cancel")
        task = asyncio.create_task(anext(output))
        try:
            await asyncio.wait_for(entered.wait(), 1)
            await bridge.abort("cancel")
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)
            assert not bridge._pending
        finally:
            finish.set()
            task.cancel()
            await output.aclose()
            await bridge.close()


async def test_large_tool_call_event(gcpu_server):
    chunk = {
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {"index": 0, "function": {"arguments": "x" * (600 * 1024)}}
                    ]
                },
            }
        ]
    }

    async def stream(request):
        return web.Response(
            body=b"data: " + json.dumps(chunk).encode() + b"\n\ndata: [DONE]\n\n",
            content_type="text/event-stream",
        )

    async with gcpu_server(stream) as (url, _):
        bridge = client(url)
        await bridge.start()
        try:
            assert [item async for item in bridge.generate({}, "large")] == [chunk]
        finally:
            await bridge.close()


async def test_event_size_limit(gcpu_server):
    async def stream(request):
        return web.Response(
            body=b"data: " + b"x" * (4 * 1024 * 1024) + b"\n\n",
            content_type="text/event-stream",
        )

    async with gcpu_server(stream) as (url, _):
        bridge = client(url)
        await bridge.start()
        try:
            with pytest.raises(RuntimeError, match="exceeds 4 MiB"):
                _ = [item async for item in bridge.generate({}, "large")]
        finally:
            await bridge.close()
