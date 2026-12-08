# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import uuid
from pathlib import Path

import httpx
import pytest

from dynamo._core import DistributedRuntime
from dynamo.common.utils.worker_shutdown import WorkerShutdown, serve_endpoint
from dynamo.llm import ModelInput, ModelType, WorkerType, register_model

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.integration,
    pytest.mark.gpu_0,
    pytest.mark.core,
    pytest.mark.timeout(30),
]


@pytest.mark.asyncio
async def test_shutdown_rejects_late_endpoint_registration(monkeypatch):
    # Regression: startup completing after withdrawal must not republish a worker.
    monkeypatch.setenv("DYN_SYSTEM_PORT", "0")
    runtime = DistributedRuntime(
        asyncio.get_running_loop(), "mem", "tcp", event_plane="zmq"
    )
    endpoint = runtime.endpoint(f"shutdown{uuid.uuid4().hex}.worker.generate")

    async def handler(request, context=None):
        yield request

    try:
        await runtime.shutdown_engine_routes()
        with pytest.raises(Exception, match="runtime is shutting down"):
            await endpoint.serve_endpoint(handler)
        with pytest.raises(Exception, match="runtime is shutting down"):
            await endpoint.register_endpoint_instance()
    finally:
        await runtime.shutdown_and_wait(timeout_secs=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("push", [False, True], ids=["pull", "push"])
@pytest.mark.parametrize("request_plane", ["tcp", "nats"])
@pytest.mark.parametrize("discovery_backend", ["mem"])
@pytest.mark.parametrize("event_plane", ["zmq"])
async def test_python_draining_rejection_survives_transport(
    push,
    monkeypatch,
    request_plane,
    discovery_backend,
    event_plane,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports,
):
    """Drain already-queued work, and return Unavailable to later callers."""
    system_port = dynamo_dynamic_ports.system_ports[0]
    monkeypatch.setenv("DYN_SYSTEM_PORT", str(system_port))
    monkeypatch.setenv("DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS", "0")
    monkeypatch.setenv("DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT", "5")
    monkeypatch.setenv("DYN_WORKER_SHUTDOWN_CLEANUP_TIMEOUT_SECS", "1")
    monkeypatch.setenv("DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT", "1")
    monkeypatch.setenv("DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT", "2")
    runtime = DistributedRuntime(
        asyncio.get_running_loop(),
        discovery_backend,
        request_plane,
        event_plane=event_plane,
    )
    endpoint = runtime.endpoint(f"shutdown{uuid.uuid4().hex}.worker.generate")
    shutdown = WorkerShutdown(runtime, [endpoint], asyncio.Event())
    cleaned = asyncio.Event()
    cleanup_entered = asyncio.Event()
    release_cleanup = asyncio.Event()

    occupied = asyncio.Event()
    release_slot = asyncio.Event()

    async def pull_handler(request, context=None):
        if request.get("hold"):
            occupied.set()
            await release_slot.wait()
        yield {"value": 1}

    async def push_handler(request, context=None, response_sender=None):
        async for item in pull_handler(request, context):
            if response_sender is None:
                yield item
            else:
                response_sender.send(item)
        if response_sender is not None:
            response_sender.close()

    async def worker():
        try:
            model = (
                Path(__file__).resolve().parents[2]
                / "lib/frontend/llm/tests/data/sample-models/TinyLlama_v1.1"
            )
            await register_model(
                ModelInput.Tokens,
                ModelType.Chat,
                endpoint,
                str(model),
                worker_type=WorkerType.Aggregated,
                ignore_weights=True,
            )
            await serve_endpoint(
                endpoint, push_handler if push else pull_handler, shutdown=shutdown
            )
        finally:
            cleanup_entered.set()
            await release_cleanup.wait()
            cleaned.set()

    serving = asyncio.create_task(shutdown.run(worker(), install_signals=False))
    requested = False
    try:
        client = await endpoint.client()
        instances = await asyncio.wait_for(client.wait_for_instances(), 10)

        async def request(body):
            stream = await client.direct(body, instances[0], annotated=False)
            return [item async for item in stream]

        first = asyncio.create_task(request({"hold": True}))
        await asyncio.wait_for(occupied.wait(), 5)
        queued = asyncio.create_task(request({}))
        async with asyncio.timeout(5):
            while shutdown.inflight != 2:
                await asyncio.sleep(0.01)
        assert not queued.done()
        shutdown.stop_admission()
        stream = await client.direct({}, instances[0])
        with pytest.raises(ValueError, match="Unavailable: worker is not accepting"):
            async for _ in stream:
                pytest.fail("a draining worker emitted data")
        release_slot.set()
        assert await first == [{"value": 1}]
        assert await queued == [{"value": 1}]
        requested = True
        if request_plane == "tcp" and not push:
            entered = asyncio.Event()
            release_control = asyncio.Event()

            async def control(body):
                entered.set()
                await release_control.wait()
                assert not cleanup_entered.is_set()
                return {"status": "ok"}

            runtime.register_engine_route("test_shutdown", control)
            async with httpx.AsyncClient(timeout=2, trust_env=False) as http:
                url = f"http://127.0.0.1:{system_port}/engine/test_shutdown"
                admitted = asyncio.create_task(http.post(url, json={}))
                try:
                    await entered.wait()
                    shutdown.request_shutdown()
                    # A held control must not keep the worker in discovery.
                    async with asyncio.timeout(2):
                        while client.instance_ids():
                            await asyncio.sleep(0.01)
                    assert runtime.engine_routes_closed()
                    assert not cleanup_entered.is_set()
                    assert (await http.post(url, json={})).status_code == 503
                finally:
                    release_control.set()
                    await admitted
        else:
            shutdown.request_shutdown()
        await cleanup_entered.wait()
        if request_plane == "tcp" and not push:
            # One representative case checks publication through the shared handle.
            async with httpx.AsyncClient(timeout=2, trust_env=False) as http:
                response = await http.get(f"http://127.0.0.1:{system_port}/metrics")
                response.raise_for_status()
            samples = [
                line for line in response.text.splitlines() if not line.startswith("#")
            ]
            assert any(
                "shutdown_stage_seconds{" in line
                and 'stage="cleanup"' in line
                and 'reason="started"' in line
                for line in samples
            )
            assert any(
                "shutdown_inflight_requests{" in line and line.endswith(" 0")
                for line in samples
            )
            assert any(
                "shutdown_kv_quiescent{" in line and line.endswith(" -1")
                for line in samples
            )
    finally:
        release_slot.set()
        release_cleanup.set()
        if not requested:
            shutdown.request_shutdown()
        await serving
    assert cleaned.is_set()
