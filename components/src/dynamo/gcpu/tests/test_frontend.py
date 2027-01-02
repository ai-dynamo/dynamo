# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only native frontend/worker smoke against the GCPU HTTP protocol."""

import asyncio
import json
import os
import sys
import uuid
from contextlib import asynccontextmanager

import aiohttp
import pytest
from aiohttp import web

pytest.importorskip(
    "dynamo._core.backend",
    reason="Dynamo native bindings are required",
    exc_type=ImportError,
)

from tests.utils.port_utils import allocate_ports, deallocate_ports  # noqa: E402

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.unified,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.timeout(60),
]


@asynccontextmanager
async def process(module, args, env, log):
    with log.open("wb") as output:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            module,
            *args,
            env=env,
            stdout=output,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            yield proc
        finally:
            if proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), 5)
                except TimeoutError:
                    proc.kill()
                    await asyncio.wait_for(proc.wait(), 5)


async def test_chat_through_native_frontend(gcpu_server, tmp_path):
    ports = allocate_ports(1, 18000)
    namespace = f"gcpu-test-{uuid.uuid4().hex}"
    env = {
        **os.environ,
        "GCPU_API_KEY": "test-key",
        "DYN_SYSTEM_PORT": "-1",
        "DYN_FILE_KV": str(tmp_path / "discovery"),
        "DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS": "0",
    }
    base = f"http://127.0.0.1:{ports[0]}"
    common = ["--namespace", namespace, "--discovery-backend", "file"]
    chunks = [
        {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "hello"},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "test-model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    ]

    async def chat(request):
        body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        return web.Response(
            text=body + "data: [DONE]\n\n", content_type="text/event-stream"
        )

    try:
        async with gcpu_server(chat) as (url, seen), process(
            "dynamo.frontend",
            [*common, "--http-port", str(ports[0]), "--router-mode", "round-robin"],
            env,
            tmp_path / "frontend.log",
        ) as frontend, process(
            "dynamo.gcpu",
            [
                *common,
                "--model",
                "test-model",
                "--served-model-name",
                "public",
                "--gcpu-url",
                url,
            ],
            env,
            tmp_path / "worker.log",
        ) as worker, aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=5)
        ) as session:
            async with asyncio.timeout(30):
                while True:
                    assert frontend.returncode is None, (
                        tmp_path / "frontend.log"
                    ).read_text()
                    assert worker.returncode is None, (
                        tmp_path / "worker.log"
                    ).read_text()
                    try:
                        async with session.get(base + "/v1/models") as response:
                            if response.status == 200 and any(
                                m["id"] == "public"
                                for m in (await response.json())["data"]
                            ):
                                break
                    except aiohttp.ClientConnectionError:
                        pass
                    await asyncio.sleep(0.1)

            payload = {
                "model": "public",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 2,
            }
            async with session.post(
                base + "/v1/chat/completions", json={**payload, "stream": False}
            ) as response:
                assert response.status == 200, await response.text()
                result = await response.json()
                assert result["model"] == "public"
                assert result["choices"][0]["message"]["content"] == "hello"
                assert result["usage"]["total_tokens"] == 2

            async with session.post(
                base + "/v1/chat/completions", json={**payload, "stream": True}
            ) as response:
                assert response.status == 200, await response.text()
                body = await response.text()
                events = [
                    json.loads(line[6:])
                    for line in body.splitlines()
                    if line.startswith("data: ") and line != "data: [DONE]"
                ]
                assert any(
                    c.get("delta", {}).get("content") == "hello"
                    for event in events
                    for c in event.get("choices", [])
                )
                assert all(event["model"] == "public" for event in events)
                assert "data: [DONE]" in body
            assert seen and all(
                r["model"] == "test-model" and r["stream"] for r in seen
            )
    except BaseException:
        for log in tmp_path.glob("*.log"):
            print(f"{log.name}:\n{log.read_text()}")
        raise
    finally:
        deallocate_ports(ports)
