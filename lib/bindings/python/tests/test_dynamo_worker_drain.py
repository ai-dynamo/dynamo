# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker cancellation with a real in-flight TCP request."""

import asyncio

import pytest

from dynamo.runtime import Endpoint, dynamo_worker

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.parallel,
    pytest.mark.pre_merge,
    pytest.mark.integration,
]


@pytest.fixture(scope="module", autouse=True)
def nats_and_etcd():
    """In-memory discovery and TCP need no external services."""


@pytest.mark.forked
@pytest.mark.timeout(15)
@pytest.mark.parametrize("timeout", [5, 0], ids=["drained", "deadline"])
def test_cancelled_worker_drains_before_cleanup(monkeypatch, timeout):
    monkeypatch.setenv("DYN_DISCOVERY_BACKEND", "mem")
    monkeypatch.setenv("DYN_REQUEST_PLANE", "tcp")
    monkeypatch.setenv("DYN_EVENT_PLANE", "zmq")
    monkeypatch.setenv("DYN_RESPONSE_PLANE", "tcp")
    monkeypatch.setenv("DYN_TCP_RPC_HOST", "127.0.0.1")
    monkeypatch.setenv("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
    monkeypatch.setenv("DYN_RUNTIME_GRACEFUL_SHUTDOWN_TIMEOUT_SECS", str(timeout))
    asyncio.run(_cancel_during_request(timeout))


async def _cancel_during_request(timeout: int) -> None:
    ready: asyncio.Future[Endpoint] = asyncio.get_running_loop().create_future()
    exiting = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    events: list[str] = []

    async def generate(request, context):
        try:
            yield request
            await release.wait()
            events.append("finished")
        finally:
            finished.set()

    @dynamo_worker(register_shutdown=True)
    async def worker(runtime, *, register_shutdown):
        endpoint = runtime.endpoint("shutdown.worker.generate")
        register_shutdown(lambda: events.append("close"))
        ready.set_result(endpoint)
        try:
            await endpoint.serve_endpoint(generate)
        finally:
            exiting.set()

    async with asyncio.TaskGroup() as group:
        task = group.create_task(worker())
        endpoint = await ready
        client = await endpoint.client()
        await client.wait_for_instances()
        stream = await client.generate("started")
        assert (await anext(stream)).data() == "started"

        task.cancel("stop worker")
        await exiting.wait()
        # With a zero deadline, keep the request blocked until cleanup runs.
        if timeout:
            release.set()
        try:
            with pytest.raises(asyncio.CancelledError, match="stop worker"):
                await task
            assert events == (["finished", "close"] if timeout else ["close"])
        finally:
            release.set()
            await finished.wait()
