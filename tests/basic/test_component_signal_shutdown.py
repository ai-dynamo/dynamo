# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Signal stops must reach the standalone hosts' existing cleanup."""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
from collections.abc import AsyncIterator
from dataclasses import dataclass

import pytest
import pytest_asyncio

from dynamo.kv_state_agent import __main__ as state_main
from dynamo.pool_relay import __main__ as relay_main
from dynamo.pool_relay.cli import parse_args

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.asyncio,
    pytest.mark.timeout(10),
]


class _Endpoint:
    def __init__(self, runtime: _Runtime) -> None:
        self.runtime = runtime

    async def serve_endpoint(self, callback, **kwargs) -> None:
        future = asyncio.get_running_loop().create_future()
        self.runtime.serving.append(future)
        if len(self.runtime.serving) == self.runtime.endpoint_count:
            self.runtime.registered.set()
        await future


class _Runtime:
    def __init__(self, endpoint_count: int) -> None:
        self.endpoint_count = endpoint_count
        self.registered = asyncio.Event()
        self.serving: list[asyncio.Future[None]] = []
        self.shutdowns = 0

    def endpoint(self, name: str) -> _Endpoint:
        return _Endpoint(self)

    def shutdown(self) -> None:
        self.shutdowns += 1


class _Host:
    def __init__(self) -> None:
        self.terminated: asyncio.Future[
            None
        ] = asyncio.get_running_loop().create_future()
        self.shutdowns = 0
        self.shutdown_error: Exception | None = None

    async def start(self) -> None:
        pass

    def wait_for_shutdown(self) -> asyncio.Future[None]:
        return self.terminated

    def wait_terminated(self) -> asyncio.Future[None]:
        return self.terminated

    async def shutdown(self) -> None:
        self.shutdowns += 1
        if self.shutdown_error is not None:
            raise self.shutdown_error

    async def health(self) -> dict[str, object]:
        return {"host_last_error": None, "wan_last_error": None}

    async def stats(self) -> dict[str, object]:
        return {}

    async def snapshot(self, endpoint: str) -> dict[str, object]:
        return {}


@dataclass
class _Worker:
    component: str
    runtime: _Runtime
    host: _Host
    task: asyncio.Task[None]


@pytest_asyncio.fixture(params=["pool_relay", "kv_state_agent"])
async def running_worker(request, monkeypatch) -> AsyncIterator[_Worker]:
    # A sentinel keeps the test process alive if the worker regresses to
    # ignoring the signal, as an unhandled signal would be ignored by PID 1.
    originals = {}
    task = None
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            originals[sig] = signal.signal(sig, lambda signum, frame: None)
        host = _Host()
        if request.param == "pool_relay":
            monkeypatch.setattr(relay_main, "PoolRelay", lambda *args, **kwargs: host)
            config = parse_args(["--cluster-id", "signal-test", "--watch-all"], {})
            monkeypatch.setattr(relay_main, "parse_args", lambda: config)
            runtime = _Runtime(endpoint_count=3)
            entrypoint = relay_main.worker.__wrapped__
        else:
            monkeypatch.setattr(state_main, "KvStateAgentHost", lambda *args: host)
            monkeypatch.setattr(
                state_main,
                "parse_args",
                lambda: argparse.Namespace(max_slots=8, slots_per_socket=1),
            )
            runtime = _Runtime(endpoint_count=1)
            entrypoint = state_main.worker.__wrapped__
        task = asyncio.create_task(entrypoint(runtime))
        await asyncio.wait_for(runtime.registered.wait(), timeout=2)
        yield _Worker(request.param, runtime, host, task)
    finally:
        try:
            if task is not None:
                if not task.done():
                    task.cancel()
                await asyncio.wait_for(
                    asyncio.gather(task, return_exceptions=True), timeout=2
                )
        finally:
            for sig, original in originals.items():
                signal.signal(sig, original)


@pytest.mark.parametrize(
    "sig", [signal.SIGTERM, signal.SIGINT], ids=lambda sig: sig.name
)
async def test_component_stops_on_signal(running_worker: _Worker, sig) -> None:
    os.kill(os.getpid(), sig)
    await asyncio.wait_for(running_worker.task, timeout=2)

    assert running_worker.runtime.shutdowns == 1
    assert running_worker.host.shutdowns == 1
    assert running_worker.host.terminated.cancelled()
    assert all(future.cancelled() for future in running_worker.runtime.serving)


async def test_signal_does_not_hide_endpoint_failure(running_worker: _Worker) -> None:
    failure = RuntimeError("endpoint failed")
    running_worker.runtime.serving[-1].set_exception(failure)
    os.kill(os.getpid(), signal.SIGTERM)
    with pytest.raises(RuntimeError) as error:
        await asyncio.wait_for(running_worker.task, timeout=2)
    assert error.value is failure
    assert running_worker.host.shutdowns == 1
    assert running_worker.host.terminated.cancelled()


async def test_signal_reports_host_shutdown_failure(running_worker: _Worker) -> None:
    failure = RuntimeError("host shutdown failed")
    running_worker.host.shutdown_error = failure
    os.kill(os.getpid(), signal.SIGTERM)
    with pytest.raises(RuntimeError) as error:
        await asyncio.wait_for(running_worker.task, timeout=2)
    assert error.value is failure
    assert running_worker.runtime.shutdowns == 1


async def test_component_cancellation_cleans_up(running_worker: _Worker) -> None:
    running_worker.task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(running_worker.task, timeout=2)
    assert running_worker.host.shutdowns == 1
    assert running_worker.host.terminated.cancelled()
    assert all(future.cancelled() for future in running_worker.runtime.serving)


async def test_component_preserves_native_termination(running_worker: _Worker) -> None:
    running_worker.host.terminated.set_result(None)
    if running_worker.component == "kv_state_agent":
        with pytest.raises(RuntimeError, match="host intent watch terminated"):
            await asyncio.wait_for(running_worker.task, timeout=2)
    else:
        await asyncio.wait_for(running_worker.task, timeout=2)
    assert running_worker.host.shutdowns == 1
