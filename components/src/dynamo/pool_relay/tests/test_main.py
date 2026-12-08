# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import importlib.abc
import importlib.machinery
import logging
import os
import signal
import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest

from dynamo import runtime as dynamo_runtime
from dynamo.llm.exceptions import Cancelled
from dynamo.pool_relay import __main__ as relay_main
from dynamo.pool_relay import worker as relay_worker
from dynamo.pool_relay.cli import PoolRelayCliConfig

pytestmark = [pytest.mark.gpu_0, pytest.mark.pre_merge, pytest.mark.unit]


def _signal_is_caught(sig: signal.Signals) -> bool:
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text().splitlines():
            if line.startswith("SigCgt:"):
                mask = int(line.split()[1], 16)
                return bool(mask & (1 << (sig - 1)))
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return signal.getsignal(sig) not in (signal.SIG_DFL, signal.SIG_IGN)
    handlers = getattr(loop, "_signal_handlers", None)
    return isinstance(handlers, dict) and sig in handlers


def _test_config() -> PoolRelayCliConfig:
    return PoolRelayCliConfig(
        cluster_id="test-cluster",
        namespaces=(),
        endpoint_prefixes=(),
        watch_all=True,
        expected_unique_blocks=1024,
        bind=None,
        tuning=(),
    )


class _FakeEndpoint:
    def __init__(self, runtime: "_FakeRuntime", name: str) -> None:
        self._runtime = runtime
        self.name = name

    async def serve_endpoint(self, *_args: Any, **_kwargs: Any) -> None:
        self._runtime.serve_calls += 1
        self._runtime.endpoints_started.set()
        await self._runtime.stopped.wait()


class _FakeRuntime:
    def __init__(self) -> None:
        self.shutdown_calls = 0
        self.serve_calls = 0
        self.stopped = asyncio.Event()
        self.endpoints_started = asyncio.Event()

    def endpoint(self, name: str) -> _FakeEndpoint:
        return _FakeEndpoint(self, name)

    def shutdown(self) -> None:
        self.shutdown_calls += 1
        self.stopped.set()


class _FakeRelay:
    def __init__(
        self,
        runtime: _FakeRuntime,
        *,
        host_last_error: str | None = None,
        start_blocks: bool = False,
        start_error: Exception | None = None,
        start_succeeds_on_shutdown: bool = False,
        start_error_on_shutdown: Exception | None = None,
        block_shutdown_drain: bool = False,
    ) -> None:
        self._runtime = runtime
        self._host_last_error = host_last_error
        self._start_blocks = start_blocks
        self._start_error = start_error
        self._start_succeeds_on_shutdown = start_succeeds_on_shutdown
        self._start_error_on_shutdown = start_error_on_shutdown
        self._block_shutdown_drain = block_shutdown_drain
        self.start_entered = asyncio.Event()
        self.waiter_started = asyncio.Event()
        self.manual_stop = asyncio.Event()
        self.shutdown_entered = asyncio.Event()
        self.release_shutdown = asyncio.Event()
        self.shutdown_calls = 0

    async def start(self) -> None:
        self.start_entered.set()
        if self._start_error is not None:
            raise self._start_error
        if self._start_blocks:
            await self._runtime.stopped.wait()
            if self._start_error_on_shutdown is not None:
                raise self._start_error_on_shutdown
            if self._start_succeeds_on_shutdown:
                return
            raise Cancelled("sources startup cancelled")

    async def wait_for_shutdown(self) -> None:
        self.waiter_started.set()
        waiters = [
            asyncio.create_task(self._runtime.stopped.wait()),
            asyncio.create_task(self.manual_stop.wait()),
        ]
        try:
            await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in waiters:
                waiter.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)

    async def shutdown(self) -> None:
        self.shutdown_calls += 1
        self.shutdown_entered.set()
        if self._block_shutdown_drain:
            await self.release_shutdown.wait()

    async def health(self) -> dict[str, object]:
        return {"host_last_error": self._host_last_error, "wan_last_error": None}


def test_runtime_shutdown_is_graceful() -> None:
    relay_worker._handle_relay_shutdown({"host_last_error": None})


def test_terminal_host_failure_exits_nonzero() -> None:
    with pytest.raises(SystemExit) as error:
        relay_worker._handle_relay_shutdown({"host_last_error": "injected failure"})

    assert error.value.code == 1


def test_terminal_wan_failure_exits_nonzero() -> None:
    with pytest.raises(SystemExit) as error:
        relay_worker._handle_relay_shutdown(
            {"host_last_error": None, "wan_last_error": "WAN transport failed"}
        )

    assert error.value.code == 1


@pytest.mark.asyncio
async def test_late_host_failure_is_classified_after_shutdown() -> None:
    class LateFailureRelay:
        def __init__(self) -> None:
            self.host_last_error = None

        async def shutdown(self) -> None:
            self.host_last_error = "failure during host drain"

        async def health(self) -> dict[str, object]:
            return {"host_last_error": self.host_last_error}

    with pytest.raises(SystemExit) as error:
        await relay_worker._shutdown_relay(
            LateFailureRelay(), classify_host_failure=True
        )

    assert error.value.code == 1


@pytest.mark.asyncio
async def test_endpoint_failure_is_not_masked_by_late_host_failure() -> None:
    class LateFailureRelay:
        async def shutdown(self) -> None:
            raise RuntimeError("secondary shutdown failure")

        async def health(self) -> dict[str, object]:
            return {"host_last_error": "secondary host failure"}

    await relay_worker._shutdown_relay(LateFailureRelay(), classify_host_failure=False)


@pytest.mark.asyncio
@pytest.mark.timeout(5)
@pytest.mark.parametrize(
    "sig", [signal.SIGTERM, signal.SIGINT], ids=["sigterm", "sigint"]
)
async def test_worker_shuts_down_gracefully_on_signal(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    sig: signal.Signals,
) -> None:
    runtime = _FakeRuntime()
    relay = _FakeRelay(runtime, block_shutdown_drain=True)
    monkeypatch.setattr(relay_worker, "parse_args", _test_config)
    monkeypatch.setattr(relay_worker, "PoolRelay", lambda *_args, **_kwargs: relay)

    with caplog.at_level(logging.INFO, logger=relay_worker.__name__):
        task = asyncio.create_task(relay_worker.worker.__wrapped__(runtime))
        try:
            await asyncio.wait_for(relay.waiter_started.wait(), timeout=2)
            assert _signal_is_caught(signal.SIGTERM)
            os.kill(os.getpid(), sig)
            # Wait until the first signal has been processed and drain is active,
            # then send a second signal deterministically to verify idempotency.
            await asyncio.wait_for(relay.shutdown_entered.wait(), timeout=2)
            assert runtime.shutdown_calls == 1
            os.kill(os.getpid(), sig)
            await asyncio.sleep(0)
            relay.release_shutdown.set()
            await asyncio.wait_for(task, timeout=2)
        finally:
            relay.release_shutdown.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    assert runtime.shutdown_calls == 1
    assert relay.shutdown_calls == 1
    assert f"Received {sig.name}" in caplog.text
    assert "Pool Relay host stopped during runtime shutdown" in caplog.text
    assert "Pool Relay stopped" in caplog.text
    assert not _signal_is_caught(signal.SIGTERM)


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_worker_sigterm_cancelling_startup_exits_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    runtime = _FakeRuntime()
    relay = _FakeRelay(runtime, start_blocks=True)
    monkeypatch.setattr(relay_worker, "parse_args", _test_config)
    monkeypatch.setattr(relay_worker, "PoolRelay", lambda *_args, **_kwargs: relay)

    with caplog.at_level(logging.INFO, logger=relay_worker.__name__):
        task = asyncio.create_task(relay_worker.worker.__wrapped__(runtime))
        try:
            await asyncio.wait_for(relay.start_entered.wait(), timeout=2)
            assert _signal_is_caught(signal.SIGTERM)
            os.kill(os.getpid(), signal.SIGTERM)
            await asyncio.wait_for(task, timeout=2)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    assert runtime.shutdown_calls == 1
    assert relay.shutdown_calls == 0
    assert runtime.serve_calls == 0
    assert "Pool Relay startup interrupted by shutdown signal" in caplog.text
    assert "Pool Relay stopped" in caplog.text
    assert not _signal_is_caught(signal.SIGTERM)


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_worker_genuine_startup_error_propagates_even_with_sigterm(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    runtime = _FakeRuntime()
    relay = _FakeRelay(
        runtime,
        start_blocks=True,
        start_error_on_shutdown=Exception(
            "binding KV Relay gRPC listener at 127.0.0.1:9999: address already in use"
        ),
    )
    monkeypatch.setattr(relay_worker, "parse_args", _test_config)
    monkeypatch.setattr(relay_worker, "PoolRelay", lambda *_args, **_kwargs: relay)

    with caplog.at_level(logging.INFO, logger=relay_worker.__name__):
        task = asyncio.create_task(relay_worker.worker.__wrapped__(runtime))
        try:
            await asyncio.wait_for(relay.start_entered.wait(), timeout=2)
            assert _signal_is_caught(signal.SIGTERM)
            os.kill(os.getpid(), signal.SIGTERM)
            with pytest.raises(Exception, match="address already in use"):
                await asyncio.wait_for(task, timeout=2)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    assert runtime.shutdown_calls == 1
    assert relay.shutdown_calls == 0
    assert runtime.serve_calls == 0
    assert "Pool Relay stopped" not in caplog.text
    assert not _signal_is_caught(signal.SIGTERM)


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_worker_cancelled_startup_without_signal_propagates(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    runtime = _FakeRuntime()
    relay = _FakeRelay(runtime, start_error=Cancelled("sources startup cancelled"))
    monkeypatch.setattr(relay_worker, "parse_args", _test_config)
    monkeypatch.setattr(relay_worker, "PoolRelay", lambda *_args, **_kwargs: relay)

    with caplog.at_level(logging.INFO, logger=relay_worker.__name__):
        with pytest.raises(Cancelled, match="sources startup cancelled"):
            await relay_worker.worker.__wrapped__(runtime)

    assert runtime.shutdown_calls == 0
    assert relay.shutdown_calls == 0
    assert "Pool Relay stopped" not in caplog.text
    assert not _signal_is_caught(signal.SIGTERM)


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_worker_sigterm_after_start_completes_shuts_down_relay(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    runtime = _FakeRuntime()
    relay = _FakeRelay(runtime, start_blocks=True, start_succeeds_on_shutdown=True)
    monkeypatch.setattr(relay_worker, "parse_args", _test_config)
    monkeypatch.setattr(relay_worker, "PoolRelay", lambda *_args, **_kwargs: relay)

    with caplog.at_level(logging.INFO, logger=relay_worker.__name__):
        task = asyncio.create_task(relay_worker.worker.__wrapped__(runtime))
        try:
            await asyncio.wait_for(relay.start_entered.wait(), timeout=2)
            assert _signal_is_caught(signal.SIGTERM)
            os.kill(os.getpid(), signal.SIGTERM)
            await asyncio.wait_for(task, timeout=2)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    assert runtime.shutdown_calls == 1
    assert relay.shutdown_calls == 1
    assert runtime.serve_calls == 0
    assert "Pool Relay stopped" in caplog.text
    assert not _signal_is_caught(signal.SIGTERM)


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_worker_startup_failure_without_signal_propagates(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    runtime = _FakeRuntime()
    relay = _FakeRelay(runtime, start_error=RuntimeError("invalid sources JSON"))
    monkeypatch.setattr(relay_worker, "parse_args", _test_config)
    monkeypatch.setattr(relay_worker, "PoolRelay", lambda *_args, **_kwargs: relay)

    with caplog.at_level(logging.INFO, logger=relay_worker.__name__):
        with pytest.raises(RuntimeError, match="invalid sources JSON"):
            await relay_worker.worker.__wrapped__(runtime)

    assert runtime.shutdown_calls == 0
    assert relay.shutdown_calls == 0
    assert "Pool Relay stopped" not in caplog.text
    assert not _signal_is_caught(signal.SIGTERM)


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_worker_terminal_host_failure_still_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _FakeRuntime()
    relay = _FakeRelay(runtime, host_last_error="injected failure")
    monkeypatch.setattr(relay_worker, "parse_args", _test_config)
    monkeypatch.setattr(relay_worker, "PoolRelay", lambda *_args, **_kwargs: relay)

    async def trigger_failure() -> None:
        await asyncio.wait_for(relay.waiter_started.wait(), timeout=2)
        relay.manual_stop.set()

    trigger = asyncio.create_task(trigger_failure())
    try:
        with pytest.raises(SystemExit) as error:
            await relay_worker.worker.__wrapped__(runtime)
    finally:
        await asyncio.gather(trigger, return_exceptions=True)

    assert error.value.code == 1
    assert runtime.shutdown_calls == 0
    assert relay.shutdown_calls == 1
    assert not _signal_is_caught(signal.SIGTERM)


@pytest.mark.timeout(5)
@pytest.mark.parametrize(
    "sig", [signal.SIGTERM, signal.SIGINT], ids=["sigterm", "sigint"]
)
def test_main_handles_signal_during_worker_import(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    sig: signal.Signals,
) -> None:
    import dynamo.pool_relay as pool_relay_pkg

    caught_during_import: list[bool] = []
    run_calls = 0

    class _SignalOnWorkerImportLoader(importlib.abc.Loader):
        def create_module(
            self, spec: importlib.machinery.ModuleSpec
        ) -> types.ModuleType:
            return types.ModuleType(spec.name)

        def exec_module(self, module: types.ModuleType) -> None:
            caught_during_import.append(_signal_is_caught(signal.SIGTERM))
            os.kill(os.getpid(), sig)
            module.logger = logging.getLogger("dynamo.pool_relay.worker")  # type: ignore[attr-defined]

            def fail_if_run(*_args: Any, **_kwargs: Any) -> None:
                nonlocal run_calls
                run_calls += 1
                raise AssertionError(
                    "worker.run must not be called after early signal during import"
                )

            module.run = fail_if_run  # type: ignore[attr-defined]

    class _SignalOnWorkerImportFinder(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: Any = None,
            target: Any = None,
        ) -> importlib.machinery.ModuleSpec | None:
            if fullname == "dynamo.pool_relay.worker":
                return importlib.machinery.ModuleSpec(
                    fullname, _SignalOnWorkerImportLoader()
                )
            return None

    finder = _SignalOnWorkerImportFinder()
    monkeypatch.delitem(sys.modules, "dynamo.pool_relay.worker", raising=False)
    monkeypatch.delattr(pool_relay_pkg, "worker", raising=False)
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])

    with caplog.at_level(logging.INFO, logger="dynamo.pool_relay.worker"):
        relay_main.main()

    assert caught_during_import == [True]
    assert run_calls == 0
    assert f"Received {sig.name} before Pool Relay startup; exiting" in caplog.text
    assert not _signal_is_caught(signal.SIGTERM)


@pytest.mark.timeout(5)
def test_main_retains_sigterm_during_blocked_runtime_init(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    init_entered = threading.Event()
    init_release = threading.Event()
    caught_during_init: list[bool] = []
    relay_constructed = 0
    created_runtime: list[_FakeRuntime] = []

    def blocking_distributed_runtime(*_args: Any, **_kwargs: Any) -> _FakeRuntime:
        init_entered.set()
        assert init_release.wait(timeout=2), "runtime init barrier was not released"
        runtime = _FakeRuntime()
        created_runtime.append(runtime)
        return runtime

    def fail_if_relay_constructed(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal relay_constructed
        relay_constructed += 1
        raise AssertionError("PoolRelay must not be constructed after early SIGTERM")

    monkeypatch.setattr(
        dynamo_runtime, "DistributedRuntime", blocking_distributed_runtime
    )
    monkeypatch.setattr(relay_worker, "parse_args", _test_config)
    monkeypatch.setattr(relay_worker, "PoolRelay", fail_if_relay_constructed)

    def send_sigterm_during_init() -> None:
        if not init_entered.wait(timeout=2):
            return
        caught_during_init.append(_signal_is_caught(signal.SIGTERM))
        if caught_during_init[-1]:
            os.kill(os.getpid(), signal.SIGTERM)
        init_release.set()

    sender = threading.Thread(target=send_sigterm_during_init, daemon=True)
    sender.start()
    try:
        with caplog.at_level(logging.INFO, logger=relay_worker.__name__):
            relay_main.main()
    finally:
        init_release.set()
        sender.join(timeout=2)

    assert caught_during_init == [True]
    assert len(created_runtime) == 1
    assert created_runtime[0].shutdown_calls == 1
    assert relay_constructed == 0
    assert "Received SIGTERM" in caplog.text
    assert "Pool Relay stopped" in caplog.text
    assert not _signal_is_caught(signal.SIGTERM)
