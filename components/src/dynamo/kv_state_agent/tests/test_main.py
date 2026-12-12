# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import os
import signal

import pytest

from dynamo.kv_state_agent import __main__ as agent_main

pytestmark = [pytest.mark.gpu_0, pytest.mark.pre_merge, pytest.mark.unit]


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_sigterm_shuts_the_host_down(monkeypatch: pytest.MonkeyPatch) -> None:
    serving = asyncio.Event()
    shutdown = asyncio.Event()
    unregistered: list[str] = []

    class FakeHost:
        def __init__(self, *_args: object) -> None:
            pass

        async def start(self) -> None:
            pass

        async def wait_terminated(self) -> None:
            await asyncio.Event().wait()

        async def shutdown(self) -> None:
            shutdown.set()

    class FakeEndpoint:
        def __init__(self, name: str) -> None:
            self.name = name

        async def serve_endpoint(self, *_args: object, **_kwargs: object) -> None:
            serving.set()
            await asyncio.Event().wait()

        async def unregister_endpoint_instance(self) -> None:
            unregistered.append(self.name)

    class FakeRuntime:
        def endpoint(self, name: str) -> FakeEndpoint:
            return FakeEndpoint(name)

    monkeypatch.setenv("DYN_NAMESPACE", "test")
    monkeypatch.setattr("sys.argv", ["kv_state_agent"])
    monkeypatch.setattr(agent_main, "KvStateAgentHost", FakeHost)

    worker = asyncio.create_task(agent_main.worker.__wrapped__(FakeRuntime()))
    await serving.wait()
    os.kill(os.getpid(), signal.SIGTERM)
    await worker

    assert shutdown.is_set()
    assert unregistered == ["test.kv_state_agent.health"]
