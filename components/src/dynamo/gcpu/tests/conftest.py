# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import socket
from contextlib import asynccontextmanager

import pytest
from aiohttp import web


@pytest.fixture
async def gcpu_server():
    runners = []

    @asynccontextmanager
    async def serve(chat=None, *, health=None, models=None, status=200):
        seen = []

        async def health_handler(request):
            return web.json_response(health if health is not None else {"ok": True})

        async def models_handler(request):
            if request.headers.get("Authorization") != "Bearer test-key":
                return web.Response(status=401)
            return web.json_response(
                models if models is not None else {"data": [{"id": "test-model"}]}
            )

        async def chat_handler(request):
            seen.append(await request.json())
            if status != 200:
                return web.json_response(
                    {"error": {"message": "failed"}}, status=status
                )
            if chat is not None:
                return await chat(request)
            return web.Response(
                body=b'data: {"choices": [], "usage": {"total_tokens": 2}}\n\ndata: [DONE]\n\n',
                content_type="text/event-stream",
            )

        app = web.Application()
        app.router.add_get("/health", health_handler)
        app.router.add_get("/v1/models", models_handler)
        app.router.add_post("/v1/chat/completions", chat_handler)
        runner = web.AppRunner(app, shutdown_timeout=1)
        runners.append(runner)
        await runner.setup()
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        await web.SockSite(runner, sock).start()
        try:
            yield f"http://127.0.0.1:{port}", seen
        finally:
            await runner.cleanup()
            runners.remove(runner)

    yield serve
    for runner in runners:
        await runner.cleanup()
