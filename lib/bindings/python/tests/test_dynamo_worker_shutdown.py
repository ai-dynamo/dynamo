# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lifecycle of a Python-owned worker, without process signals or a Tokio runtime."""

import asyncio
import inspect
import logging
import signal
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dynamo.runtime import DistributedRuntime, dynamo_worker

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.parallel,
    pytest.mark.pre_merge,
    pytest.mark.unit,
]


@pytest.fixture(scope="module", autouse=True)
def nats_and_etcd():
    """The mocked runtime needs neither discovery nor messaging services."""


@pytest.fixture
async def worker_runtime(monkeypatch):
    runtime = Mock(spec=DistributedRuntime)
    monkeypatch.setattr("dynamo.runtime.DistributedRuntime", Mock(return_value=runtime))
    handlers: dict[signal.Signals, Callable[[], None]] = {}
    # Loop removal resets the process handler to the default.
    previous = {signal.SIGINT: Mock(), signal.SIGTERM: signal.SIG_IGN}
    current = previous.copy()
    monkeypatch.setattr(
        "dynamo.runtime.signal",
        SimpleNamespace(
            SIGINT=signal.SIGINT,
            SIGTERM=signal.SIGTERM,
            getsignal=current.get,
            signal=current.__setitem__,
        ),
        raising=False,
    )

    def remove(sig):
        del handlers[sig]
        current[sig] = signal.SIG_DFL

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", handlers.__setitem__)
    monkeypatch.setattr(loop, "remove_signal_handler", remove)
    yield runtime, handlers
    assert current == previous


def test_register_shutdown_is_opt_in():
    option = inspect.signature(dynamo_worker).parameters["register_shutdown"]
    assert option.kind is inspect.Parameter.KEYWORD_ONLY
    assert option.default is False


async def test_default_preserves_caller_arguments(worker_runtime):
    runtime, handlers = worker_runtime

    @dynamo_worker()
    async def worker(rt, config, **kwargs):
        assert not handlers
        assert rt is runtime
        assert config == "test"
        assert kwargs == {"register_shutdown": "caller"}

    await worker("test", register_shutdown="caller")
    runtime.shutdown.assert_not_called()


@pytest.mark.parametrize("first", [signal.SIGINT, signal.SIGTERM])
async def test_signal_requests_shutdown_once(worker_runtime, first):
    runtime, handlers = worker_runtime

    with pytest.warns(DeprecationWarning, match="enable_nats") as warnings:

        @dynamo_worker(enable_nats=True, register_shutdown=True)
        async def worker(rt):
            assert rt is runtime
            assert set(handlers) == {signal.SIGINT, signal.SIGTERM}
            runtime.shutdown.assert_not_called()
            handlers[first]()
            runtime.shutdown.assert_called_once_with()
            handlers[signal.SIGTERM]()
            handlers[signal.SIGINT]()

    assert len(warnings) == 1
    await worker()
    assert not handlers
    runtime.shutdown.assert_called_once_with()


@pytest.mark.parametrize(
    "failure", [None, ValueError("worker"), asyncio.CancelledError()]
)
async def test_hooks_unwind_on_worker_exit(worker_runtime, failure, caplog):
    caplog.set_level(logging.ERROR, logger="dynamo.runtime")
    runtime, handlers = worker_runtime
    events: list[str] = []
    runtime.shutdown.side_effect = lambda: events.append("shutdown")

    async def flush():
        await asyncio.sleep(0)
        events.append("flush")

    def fail():
        raise RuntimeError("failed sync hook")

    async def fail_async():
        raise RuntimeError("failed async hook")

    @dynamo_worker(register_shutdown=True)
    async def worker(rt, *, register_shutdown):
        register_shutdown(lambda: events.append("close"))
        register_shutdown(fail)
        register_shutdown(flush)
        register_shutdown(fail_async)
        assert not events
        if failure is not None:
            raise failure

    if failure is None:
        await worker()
    else:
        with pytest.raises(type(failure)) as raised:
            await worker()
        assert raised.value is failure

    assert events == ["shutdown", "flush", "close"]
    assert "failed sync hook" in caplog.text
    assert "failed async hook" in caplog.text
    assert not handlers
    runtime.shutdown.assert_called_once_with()


@pytest.mark.timeout(5)
@pytest.mark.parametrize(
    "failure", [None, ValueError("worker"), asyncio.CancelledError("first")]
)
async def test_cancellation_during_drain(worker_runtime, failure):
    runtime, _ = worker_runtime
    draining = asyncio.Event()
    release = asyncio.Event()
    events: list[str] = []

    async def drain():
        draining.set()
        await release.wait()
        events.append("drained")

    runtime._wait_for_endpoint_drain = drain

    @dynamo_worker(register_shutdown=True)
    async def worker(rt, *, register_shutdown):
        register_shutdown(lambda: events.append("close"))
        if failure is not None:
            raise failure

    task = asyncio.create_task(worker())
    await draining.wait()
    runtime.shutdown.assert_called_once_with()
    task.cancel("during drain")
    release.set()

    with pytest.raises(type(failure) if failure else asyncio.CancelledError) as raised:
        await task
    if failure is None:
        assert raised.value.args == ("during drain",)
    else:
        assert raised.value is failure
    assert events == ["drained", "close"]


async def test_hooks_are_scoped_to_one_invocation(worker_runtime):
    runtime, handlers = worker_runtime
    events: list[str] = []

    async def close(name):
        events.append(f"close {name}")

    @dynamo_worker(register_shutdown=True)
    async def worker(rt, name, register_shutdown):
        register_shutdown(lambda: close(name))
        handlers[signal.SIGTERM]()
        handlers[signal.SIGINT]()
        events.append(f"exit {name}")

    await worker("first")
    await worker("second")
    assert events == ["exit first", "close first", "exit second", "close second"]
    assert runtime.shutdown.call_count == 2
    assert not handlers


async def test_explicit_registrar_conflict_is_not_silently_overwritten(worker_runtime):
    @dynamo_worker(register_shutdown=True)
    async def worker(rt, *, register_shutdown):
        pytest.fail("an explicit registrar conflicts with the decorator")

    with pytest.raises(TypeError, match="register_shutdown"):
        await worker(register_shutdown=None)


async def test_partial_signal_setup_is_rolled_back(worker_runtime, monkeypatch):
    runtime, handlers = worker_runtime

    def install(sig, callback):
        if handlers:
            raise RuntimeError("second handler failed")
        handlers[sig] = callback

    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", install)

    @dynamo_worker(register_shutdown=True)
    async def worker(rt):
        pytest.fail("worker started after failed signal setup")

    with pytest.raises(RuntimeError, match="second handler failed"):
        await worker()
    assert not handlers
    runtime.shutdown.assert_called_once_with()
