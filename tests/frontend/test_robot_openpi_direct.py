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
from tests.utils.prometheus import find_metric_samples

pytestmark = [pytest.mark.pre_merge, pytest.mark.integration, pytest.mark.gpu_0]


@pytest.mark.asyncio
@pytest.mark.timeout(40)
async def test_direct_openpi_sessions(request, monkeypatch):
    observed = []
    client_closes = asyncio.Queue()
    offline_path = None
    ready = False
    invalid_metadata = asyncio.Queue()
    refused = asyncio.Event()
    image = {
        b"__ndarray__": True,
        b"dtype": "|u1",
        b"shape": [1, 2],
        b"data": bytes([0, 255]),
    }
    observation = msgpack.encode({"observation/image": image})
    actions = msgpack.encode({"actions": [[1, 0]], "server_timing": {"infer_ms": 1.5}})

    async def policy(req):
        if req.path == offline_path:
            refused.set()
            raise web.HTTPServiceUnavailable()
        ws = web.WebSocketResponse(autoclose=False)
        await ws.prepare(req)
        if req.path == "/policy/" and not ready:
            # A WebSocket upgrade alone does not make an OpenPI policy ready.
            await ws.send_bytes(msgpack.encode(["not", "metadata"]))
            invalid_metadata.put_nowait(None)
            await ws.close()
            return ws
        await ws.send_bytes(msgpack.encode({"replica": req.path}))
        received_observation = False
        while True:
            message = await ws.receive()
            if message.type == aiohttp.WSMsgType.CLOSE:
                if received_observation:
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
            received_observation = True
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
            extra_env={**JSONL_ENV, "DYN_RUNTIME_INHIBITED_DURATION_SECS": "1"},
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
        frontend.health_check_ports.append(frontend.http_port)
        route = f"{base}/v1/realtime/robot/openpi"

        async def wait_for_workers(count):
            while True:
                async with client.get(f"{base}/metrics") as response:
                    response.raise_for_status()
                    workers = find_metric_samples(
                        await response.text(),
                        "dynamo_frontend_router_workers",
                        {"model": "arm", "state": "discovered"},
                    )
                if workers == [count]:
                    return
                await asyncio.sleep(0.05)

        async def finish_session():
            async with client.ws_connect(route) as session:
                opening = await session.receive()
                if opening.type == aiohttp.WSMsgType.CLOSE:
                    assert opening.data == 1011
                    return None
                assert opening.type == aiohttp.WSMsgType.BINARY
                replica = msgpack.decode(opening.data)["replica"]
                await session.send_str("finish")
                close = await session.receive()
                assert (close.type, close.data, close.extra) == (
                    aiohttp.WSMsgType.CLOSE,
                    1000,
                    "done",
                )
                return replica

        with frontend:
            async with asyncio.timeout(30):
                # The replica must stay unpublished through a failed probe and retry.
                await invalid_metadata.get()
                await invalid_metadata.get()
                await wait_for_workers(1)
                ready = True
                await wait_for_workers(2)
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

                offline_path = "/policy"
                # The background probe can withdraw the replica before the client dials it.
                during_outage = await finish_session()
                assert during_outage in ("/policy/", None)
                await wait_for_workers(1)
                # The two retries span multiple one-second router reconciliations.
                for _ in range(2):
                    refused.clear()
                    await refused.wait()
                    assert await finish_session() == "/policy/"
                offline_path = None
                await wait_for_workers(2)
                assert {await finish_session(), await finish_session()} == {a, b}

        outcomes = [
            (entry["request.outcome"], entry.get("error.type"))
            for entry in parse_jsonl_logs(read_log_file(frontend))
            if entry.get("target") == "request_span" and "request.outcome" in entry
        ]
        if during_outage is None:
            assert {
                ("connection_failed", "cannot_connect"),
                ("unavailable", "worker_unavailable"),
            }.intersection(outcomes)
        assert ("error", "internal") in outcomes
        assert outcomes.count(("success", None)) == 4 + (during_outage is not None)
        assert outcomes.count(("cancelled", None)) == 1
