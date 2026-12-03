# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the frontend CLI against a standalone WebSocket policy on loopback."""

import asyncio

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from msgspec import msgpack

from tests.frontend.test_request_tracing_logs import (
    JSONL_ENV,
    parse_jsonl_logs,
    read_log_file,
)
from tests.utils.managed_process import DynamoFrontendProcess

pytestmark = [pytest.mark.pre_merge, pytest.mark.integration, pytest.mark.gpu_0]


@pytest.mark.asyncio
@pytest.mark.timeout(15)
async def test_direct_openpi_sessions(request, monkeypatch):
    observed = []
    client_closes = asyncio.Queue()
    reject_next = False
    offline_path = None
    image = {
        b"__ndarray__": True,
        b"dtype": "|u1",
        b"shape": [1, 2],
        b"data": bytes([0, 255]),
    }
    observation = msgpack.encode({"observation/image": image})
    actions = msgpack.encode({"actions": [[1, 0]], "server_timing": {"infer_ms": 1.5}})

    async def policy(req):
        nonlocal offline_path, reject_next
        if reject_next:
            offline_path, reject_next = req.path, False
        if req.path == offline_path:
            raise web.HTTPServiceUnavailable()
        ws = web.WebSocketResponse(autoclose=False)
        await ws.prepare(req)
        await ws.send_bytes(msgpack.encode({"replica": req.path}))
        while True:
            message = await ws.receive()
            if message.type == aiohttp.WSMsgType.CLOSE:
                client_closes.put_nowait((message.data, message.extra))
                await ws.close()
                break
            if message.type not in (aiohttp.WSMsgType.BINARY, aiohttp.WSMsgType.TEXT):
                break
            observed.append((req.path, message.type, message.data))
            if message.type == aiohttp.WSMsgType.TEXT:
                if message.data == "fail":
                    await ws.send_str("policy error")
                    await ws.close(code=1011, message=b"inference failed")
                else:
                    await ws.close(code=1000, message=b"done")
                break
            await ws.send_bytes(actions)
        return ws

    app = web.Application()
    app.router.add_get("/policy", policy)
    app.router.add_get("/policy/", policy)
    monkeypatch.delenv("NATS_SERVER", raising=False)
    async with TestServer(app) as upstream, aiohttp.ClientSession() as client:
        frontend = DynamoFrontendProcess(
            request,
            frontend_port=0,
            extra_env={**JSONL_ENV, "DYN_RUNTIME_INHIBITED_DURATION_SECS": "60"},
            extra_args=[
                "--direct",
                "--direct-backend",
                "openpi",
                "--model-name",
                "arm",
                "--engine-url",
                str(upstream.make_url("/policy").with_scheme("ws")),
                "--engine-url",
                str(upstream.make_url("/policy/").with_scheme("ws")),
            ],
        )
        base = f"http://127.0.0.1:{frontend.http_port}"
        frontend.health_check_urls.append(
            (
                f"{base}/v1/models",
                lambda r: any(m["id"] == "arm" for m in r.json()["data"]),
            )
        )
        route = f"{base}/v1/realtime/robot/openpi"
        with frontend:
            async with asyncio.timeout(10):
                async with client.ws_connect(route + "?model=unknown") as unknown:
                    assert await unknown.receive_str() == (
                        '{"type":"error","error":"Robot policy not available","code":"unsupported"}'
                    )
                    close = await unknown.receive()
                    assert (close.type, close.data) == (aiohttp.WSMsgType.CLOSE, 1000)
                async with (
                    client.ws_connect(route) as first,
                    client.ws_connect(route + "?model=arm") as second,
                ):
                    a = msgpack.decode(await first.receive_bytes())["replica"]
                    b = msgpack.decode(await second.receive_bytes())["replica"]
                    assert {a, b} == {"/policy", "/policy/"}
                    await first.send_bytes(observation)
                    assert await first.receive_bytes() == actions
                    await first.close(code=4001, message=b"session ended")
                    assert await client_closes.get() == (4001, "session ended")
                    await second.send_str("fail")
                    assert await second.receive_str() == "policy error"
                    close = await second.receive()
                    assert (close.type, close.data, close.extra) == (
                        aiohttp.WSMsgType.CLOSE,
                        1011,
                        "inference failed",
                    )
                assert observed == [
                    (a, aiohttp.WSMsgType.BINARY, observation),
                    (b, aiohttp.WSMsgType.TEXT, "fail"),
                ]

                reject_next = True
                async with client.ws_connect(route) as unavailable:
                    close = await unavailable.receive()
                    assert (close.type, close.data) == (aiohttp.WSMsgType.CLOSE, 1011)
                for _ in range(3):
                    async with client.ws_connect(route) as healthy:
                        replica = msgpack.decode(await healthy.receive_bytes())[
                            "replica"
                        ]
                        assert replica in (a, b) and replica != offline_path
                        await healthy.send_str("finish")
                        close = await healthy.receive()
                        assert (close.type, close.data, close.extra) == (
                            aiohttp.WSMsgType.CLOSE,
                            1000,
                            "done",
                        )

        outcomes = [
            (entry["request.outcome"], entry.get("error.type"))
            for entry in parse_jsonl_logs(read_log_file(frontend))
            if entry.get("target") == "request_span" and "request.outcome" in entry
        ]
        assert ("connection_failed", "cannot_connect") in outcomes
        assert ("error", "internal") in outcomes
        assert outcomes.count(("success", None)) == 3
        assert outcomes.count(("cancelled", None)) == 1
