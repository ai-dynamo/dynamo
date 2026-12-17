# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import os
import threading
import time

import pytest

from dynamo.common.engine_monitor import (
    ENGINE_HEALTH_CHECK_INTERVAL,
    ENGINE_HEALTH_CHECK_INTERVAL_ENV,
    ENGINE_HEALTH_CHECK_TIMEOUT,
    ENGINE_HEALTH_CHECK_TIMEOUT_ENV,
    ENGINE_HEALTH_SHUTDOWN_TIMEOUT,
    ENGINE_HEALTH_SHUTDOWN_TIMEOUT_ENV,
)
from dynamo.trtllm import engine_monitor as engine_monitor_module
from dynamo.trtllm.engine_monitor import TrtllmEngineMonitor

pytestmark = [
    pytest.mark.unit,
    pytest.mark.trtllm,
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
]


class _FakeEngine:
    def __init__(
        self,
        health_results=None,
        *,
        supports_health_check=True,
        fatal_error=None,
        health_exception=None,
    ):
        self._health_results = list(health_results or [True])
        self._supports_health_check = supports_health_check
        self._fatal_error = fatal_error
        self._health_exception = health_exception
        self.check_count = 0
        self.shutdown_count = 0

    def supports_health_check(self):
        return self._supports_health_check

    def check_health(self):
        self.check_count += 1
        if self._health_exception is not None:
            raise self._health_exception
        if len(self._health_results) > 1:
            return self._health_results.pop(0)
        return self._health_results[0]

    def get_health_check_fatal_error(self):
        return self._fatal_error

    def shutdown(self):
        self.shutdown_count += 1


class _BlockingEngine(_FakeEngine):
    def __init__(self):
        super().__init__([True])
        self.release = threading.Event()

    def check_health(self):
        self.check_count += 1
        self.release.wait(timeout=1.0)
        return True


class _HangingShutdownEngine(_FakeEngine):
    def __init__(self, health_results=None, *, fatal_error=None):
        super().__init__(health_results, fatal_error=fatal_error)
        self.release = threading.Event()

    def shutdown(self):
        self.shutdown_count += 1
        self.release.wait()


class _RankDeathEngine(_FakeEngine):
    """Health checks pass until ``rank_dead`` is set.

    A check that sees the dead rank records which thread ran it, then raises
    ``error`` if one is given, or blocks until ``release`` as TRT-LLM's can
    while it aborts requests through a dead rank. With ``records_fatal_error``
    it first records the dead rank as the fatal error, as TRT-LLM's does.
    """

    def __init__(self, *, records_fatal_error=True, error=None):
        super().__init__([True])
        self.records_fatal_error = records_fatal_error
        self.error = error
        self.rank_dead = threading.Event()
        self.release = threading.Event()
        self.passed_checks = 0
        self.dead_rank_check_threads = []
        self.fatal_error_thread = None
        self._count_lock = threading.Lock()
        self._running_checks = 0
        self.max_running_checks = 0

    def check_health(self):
        with self._count_lock:
            self.check_count += 1
            self._running_checks += 1
            self.max_running_checks = max(self.max_running_checks, self._running_checks)
        try:
            return self._check_health()
        finally:
            with self._count_lock:
                self._running_checks -= 1

    def _check_health(self):
        if not self.rank_dead.is_set():
            self.passed_checks += 1
            return True
        thread_name = threading.current_thread().name
        self.dead_rank_check_threads.append(thread_name)
        if self.records_fatal_error and self._fatal_error is None:
            self._fatal_error = RuntimeError("MPI worker rank 0 exited unexpectedly")
            self.fatal_error_thread = thread_name
        if self.error is not None:
            raise self.error
        self.release.wait()
        return False


class _FakeRuntime:
    def __init__(self, *, shutdown_exception=None):
        self.shutdown_count = 0
        self._shutdown_exception = shutdown_exception

    def shutdown(self):
        self.shutdown_count += 1
        if self._shutdown_exception is not None:
            raise self._shutdown_exception


@pytest.fixture(autouse=True)
def _fresh_fatal_exit_lock(monkeypatch):
    # os._exit is patched in these tests, so the process-wide run-once lock
    # would otherwise stay held by the first test that reaches it.
    monkeypatch.setattr(
        engine_monitor_module, "_fatal_exit_lock", threading.Lock(), raising=False
    )


def _record_exit(monkeypatch):
    exit_calls = []

    def exit_fn(code):
        exit_calls.append(code)

    monkeypatch.setattr(os, "_exit", exit_fn)
    return exit_calls


async def _wait_for_exit(exit_calls, timeout=1.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not exit_calls:
        if loop.time() >= deadline:
            raise AssertionError("timed out waiting for os._exit")
        await asyncio.sleep(0.01)


async def _wait_for_check_count(engine, expected=1, timeout=1.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while engine.check_count < expected:
        if loop.time() >= deadline:
            raise AssertionError(
                f"timed out waiting for check_count >= {expected}; "
                f"got {engine.check_count}"
            )
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_monitor_disables_without_health_api():
    engine = _FakeEngine(supports_health_check=False)
    runtime = _FakeRuntime()

    monitor = TrtllmEngineMonitor(
        engine,
        runtime=runtime,
        interval=0.01,
        shutdown_timeout=0.01,
    )

    assert monitor._monitor_task is None
    assert engine.shutdown_count == 0
    assert runtime.shutdown_count == 0
    await monitor.stop()


def test_monitor_env_non_finite_values_fall_back_to_defaults(monkeypatch):
    monkeypatch.setenv(ENGINE_HEALTH_CHECK_INTERVAL_ENV, "nan")
    monkeypatch.setenv(ENGINE_HEALTH_CHECK_TIMEOUT_ENV, "inf")
    monkeypatch.setenv(ENGINE_HEALTH_SHUTDOWN_TIMEOUT_ENV, "-inf")
    engine = _FakeEngine(supports_health_check=False)

    monitor = TrtllmEngineMonitor(engine)

    assert monitor.interval == ENGINE_HEALTH_CHECK_INTERVAL
    assert monitor.check_timeout == ENGINE_HEALTH_CHECK_TIMEOUT
    assert monitor.shutdown_timeout == ENGINE_HEALTH_SHUTDOWN_TIMEOUT


def test_monitor_reads_engine_health_env_overrides(monkeypatch):
    monkeypatch.setenv(ENGINE_HEALTH_CHECK_INTERVAL_ENV, "0.25")
    monkeypatch.setenv(ENGINE_HEALTH_CHECK_TIMEOUT_ENV, "7.5")
    monkeypatch.setenv(ENGINE_HEALTH_SHUTDOWN_TIMEOUT_ENV, "12.5")
    engine = _FakeEngine(supports_health_check=False)

    monitor = TrtllmEngineMonitor(engine)

    assert monitor.interval == 0.25
    assert monitor.check_timeout == 7.5
    assert monitor.shutdown_timeout == 12.5


@pytest.mark.asyncio
async def test_monitor_stops_cleanly_on_shutdown_event():
    shutdown_event = asyncio.Event()
    engine = _FakeEngine([True])
    runtime = _FakeRuntime()
    monitor = TrtllmEngineMonitor(
        engine,
        runtime=runtime,
        shutdown_event=shutdown_event,
        interval=0.01,
        shutdown_timeout=0.01,
    )

    await _wait_for_check_count(engine)
    shutdown_event.set()
    assert monitor._monitor_task is not None
    await asyncio.wait_for(monitor._monitor_task, timeout=1.0)

    assert engine.check_count >= 1
    assert engine.shutdown_count == 0
    assert runtime.shutdown_count == 0


@pytest.mark.asyncio
async def test_monitor_shuts_down_engine_runtime_and_exits_when_unhealthy(monkeypatch):
    exit_calls = _record_exit(monkeypatch)
    shutdown_event = asyncio.Event()
    engine = _FakeEngine([False])
    runtime = _FakeRuntime()

    monitor = TrtllmEngineMonitor(
        engine,
        runtime=runtime,
        shutdown_event=shutdown_event,
        interval=0.01,
        shutdown_timeout=0.01,
    )

    assert monitor._monitor_task is not None
    await asyncio.wait_for(monitor._monitor_task, timeout=1.0)

    assert engine.shutdown_count == 1
    assert runtime.shutdown_count == 1
    assert not shutdown_event.is_set()
    assert exit_calls == [1]


@pytest.mark.asyncio
@pytest.mark.timeout(10)
async def test_monitor_bounds_hanging_engine_shutdown(monkeypatch):
    """Stop admission before waiting for a teardown that cannot finish."""
    exit_calls = _record_exit(monkeypatch)
    engine = _HangingShutdownEngine([False])
    runtime = _FakeRuntime()
    runtime_calls_at_teardown = []
    engine_shutdown = engine.shutdown

    def shutdown_engine():
        runtime_calls_at_teardown.append(runtime.shutdown_count)
        engine_shutdown()

    monkeypatch.setattr(engine, "shutdown", shutdown_engine)

    try:
        monitor = TrtllmEngineMonitor(
            engine,
            runtime=runtime,
            interval=0.01,
            shutdown_timeout=0.2,
        )
        # The loop must keep serving while the teardown waits for its bound.
        ticks = 0
        while not exit_calls:
            await asyncio.sleep(0.01)
            ticks += 1
        await asyncio.wait_for(monitor._monitor_task, timeout=1.0)

        assert ticks > 5
        assert runtime_calls_at_teardown == [1]
        assert engine.shutdown_count == 1
        assert runtime.shutdown_count == 1
        assert exit_calls == [1]
    finally:
        engine.release.set()


@pytest.mark.asyncio
@pytest.mark.timeout(10)
async def test_monitor_stops_waiting_when_engine_dies_during_shutdown(monkeypatch):
    exit_calls = _record_exit(monkeypatch)
    engine = _HangingShutdownEngine([False])
    runtime = _FakeRuntime()

    try:
        monitor = TrtllmEngineMonitor(
            engine,
            runtime=runtime,
            interval=0.01,
            shutdown_timeout=60.0,
        )
        while engine.shutdown_count == 0:
            await asyncio.sleep(0.01)
        engine._fatal_error = RuntimeError("MPI worker rank 0 exited unexpectedly")
        await _wait_for_exit(exit_calls, timeout=3.0)
        await asyncio.wait_for(monitor._monitor_task, timeout=1.0)

        assert engine.shutdown_count == 1
        assert runtime.shutdown_count == 1
        assert exit_calls == [1]
    finally:
        engine.release.set()


@pytest.mark.parametrize(
    ("interval", "expected"),
    [(0.0, 0.05), (0.2, 0.2), (10.0, 0.5)],
)
def test_watchdog_poll_has_positive_floor_and_upper_bound(interval, expected):
    assert engine_monitor_module._watchdog_poll_seconds(interval) == expected


@pytest.mark.timeout(10)
@pytest.mark.parametrize("stop_method", [None, "shutdown_event", "monitor_stop"])
def test_watchdog_exits_when_event_loop_is_blocked(monkeypatch, stop_method):
    """A dead rank can block the loop thread in a TRT-LLM IPC send; the
    watchdog thread must still end the process."""
    exit_calls = _record_exit(monkeypatch)
    engine = _HangingShutdownEngine([True])
    runtime = _FakeRuntime()

    async def start_then_block_loop():
        shutdown_event = asyncio.Event()
        monitor = TrtllmEngineMonitor(
            engine,
            runtime=runtime,
            shutdown_event=shutdown_event,
            interval=0.01,
            shutdown_timeout=60.0,
        )
        engine._fatal_error = RuntimeError("MPI worker rank 0 exited unexpectedly")
        if stop_method == "shutdown_event":
            shutdown_event.set()
        elif stop_method == "monitor_stop":
            await monitor.stop()
        deadline = time.monotonic() + 5.0
        while not exit_calls and time.monotonic() < deadline:
            time.sleep(0.01)

    try:
        asyncio.run(start_then_block_loop())

        assert exit_calls == [1]
        assert engine.shutdown_count == 0
        assert runtime.shutdown_count == 1
    finally:
        engine.release.set()


_OVERDUE_CHECK_THREAD = "trtllm-overdue-health-check"
_OVERDUE_WARNING = "No TRT-LLM health check has run for"


def _record_overdue_attempts(monkeypatch):
    """Record each time the watchdog finds a check overdue by time."""
    attempts = []
    run_overdue = TrtllmEngineMonitor._run_overdue_health_check

    def record(self, wait):
        attempts.append(time.monotonic())
        run_overdue(self, wait)

    monkeypatch.setattr(TrtllmEngineMonitor, "_run_overdue_health_check", record)
    return attempts


def _block_loop_until(condition, timeout=5.0):
    """Block the calling thread, and so its event loop, until ``condition()``."""
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            raise AssertionError("timed out waiting with the event loop blocked")
        time.sleep(0.01)


async def _wait_until(condition, timeout=5.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not condition():
        if loop.time() >= deadline:
            raise AssertionError("timed out waiting with the event loop running")
        await asyncio.sleep(0.01)


def _record_async_checks(monkeypatch):
    """Count the async monitor's health checks as they start and finish."""
    counts = {"started": 0, "finished": 0}
    run_health_check = TrtllmEngineMonitor._run_health_check

    async def record(self):
        counts["started"] += 1
        try:
            return await run_health_check(self)
        finally:
            counts["finished"] += 1

    monkeypatch.setattr(TrtllmEngineMonitor, "_run_health_check", record)
    return counts


async def _wait_for_async_monitor_between_checks(async_checks):
    """Wait until the async monitor has finished a check and not started the
    next. Blocking the loop then leaves every later check to the watchdog."""
    await _wait_until(
        lambda: async_checks["finished"] >= 1
        and async_checks["started"] == async_checks["finished"]
    )


@pytest.mark.timeout(10)
@pytest.mark.parametrize("stop_method", [None, "shutdown_event", "monitor_stop"])
def test_watchdog_runs_overdue_health_check_when_event_loop_is_blocked(
    monkeypatch, stop_method
):
    """A request sent to a dead rank blocks the event loop in an IPC send, so
    the async monitor cannot run the check that finds the dead rank. The
    watchdog must run it and end the process, unless the worker is stopping."""
    monkeypatch.setattr(engine_monitor_module, "_OVERDUE_MARGIN_SECONDS", 0.1)
    exit_calls = _record_exit(monkeypatch)
    async_checks = _record_async_checks(monkeypatch)
    engine = _RankDeathEngine()
    runtime = _FakeRuntime()

    async def kill_rank_then_block_loop():
        shutdown_event = asyncio.Event()
        monitor = TrtllmEngineMonitor(
            engine,
            runtime=runtime,
            shutdown_event=shutdown_event,
            interval=0.1,
            shutdown_timeout=60.0,
        )
        await _wait_for_async_monitor_between_checks(async_checks)
        if stop_method == "shutdown_event":
            shutdown_event.set()
        elif stop_method == "monitor_stop":
            await monitor.stop()
        engine.rank_dead.set()
        # The check is overdue 0.2 s after the last one; give it 0.5 s.
        block_until = time.monotonic() + (3.0 if stop_method is None else 0.5)
        while not exit_calls and time.monotonic() < block_until:
            time.sleep(0.01)
        # Unblock every check before the loop closes and joins its executor.
        engine.release.set()
        await monitor.stop()

    try:
        asyncio.run(kill_rank_then_block_loop())

        if stop_method is None:
            assert exit_calls == [1]
            assert engine.fatal_error_thread == _OVERDUE_CHECK_THREAD
            assert engine.shutdown_count == 0
            assert runtime.shutdown_count == 1
        else:
            assert _OVERDUE_CHECK_THREAD not in engine.dead_rank_check_threads
            assert exit_calls == []
            assert runtime.shutdown_count == 0
    finally:
        engine.release.set()


@pytest.mark.asyncio
@pytest.mark.timeout(10)
async def test_watchdog_leaves_health_checks_to_a_running_event_loop(monkeypatch):
    monkeypatch.setattr(engine_monitor_module, "_OVERDUE_MARGIN_SECONDS", 0.5)
    engine = _FakeEngine([True])
    check_threads = []
    check_health = engine.check_health

    def record_thread():
        check_threads.append(threading.current_thread().name)
        return check_health()

    monkeypatch.setattr(engine, "check_health", record_thread)
    monitor = TrtllmEngineMonitor(engine, interval=0.2, shutdown_timeout=0.01)

    # Five checks span at least four 0.2 s intervals, longer than the 0.7 s
    # after which a check would be overdue.
    await _wait_until(lambda: len(check_threads) >= 5)
    await monitor.stop()

    assert _OVERDUE_CHECK_THREAD not in check_threads


@pytest.mark.timeout(10)
def test_watchdog_runs_one_overdue_health_check_at_a_time(monkeypatch):
    monkeypatch.setattr(engine_monitor_module, "_OVERDUE_MARGIN_SECONDS", 0.1)
    exit_calls = _record_exit(monkeypatch)
    attempts = _record_overdue_attempts(monkeypatch)
    async_checks = _record_async_checks(monkeypatch)
    engine = _RankDeathEngine(records_fatal_error=False)

    async def block_loop_while_check_hangs():
        monitor = TrtllmEngineMonitor(engine, interval=0.1, shutdown_timeout=60.0)
        await _wait_for_async_monitor_between_checks(async_checks)
        engine.rank_dead.set()
        # The first overdue check hangs; wait for two more attempts.
        _block_loop_until(lambda: len(attempts) >= 3)
        overdue_checks = engine.dead_rank_check_threads.count(_OVERDUE_CHECK_THREAD)
        assert engine.max_running_checks == 1
        engine.release.set()
        await monitor.stop()
        return overdue_checks

    try:
        assert asyncio.run(block_loop_while_check_hangs()) == 1
        assert exit_calls == []
    finally:
        engine.release.set()


@pytest.mark.timeout(10)
def test_watchdog_logs_an_overdue_health_check_that_raises(monkeypatch, caplog):
    monkeypatch.setattr(engine_monitor_module, "_OVERDUE_MARGIN_SECONDS", 0.1)
    exit_calls = _record_exit(monkeypatch)
    async_checks = _record_async_checks(monkeypatch)
    engine = _RankDeathEngine(
        records_fatal_error=False, error=RuntimeError("health check failed")
    )

    async def block_loop_while_check_raises():
        monitor = TrtllmEngineMonitor(engine, interval=0.1, shutdown_timeout=60.0)
        await _wait_for_async_monitor_between_checks(async_checks)
        engine.rank_dead.set()
        _block_loop_until(
            lambda: "TRT-LLM health check from the watchdog thread raised."
            in caplog.text
        )
        # Stop before the loop resumes, so the async monitor does not run a
        # raising check of its own.
        await monitor.stop()

    asyncio.run(block_loop_while_check_raises())

    assert _OVERDUE_CHECK_THREAD in engine.dead_rank_check_threads
    assert "TRT-LLM health check from the watchdog thread raised." in caplog.text
    assert exit_calls == []


@pytest.mark.asyncio
@pytest.mark.timeout(10)
async def test_watchdog_does_not_count_a_running_check_as_overdue(monkeypatch, caplog):
    """A check that is still running is not overdue: while it runs, the
    watchdog must not start another or warn that no check has run."""
    monkeypatch.setattr(engine_monitor_module, "_OVERDUE_MARGIN_SECONDS", 0.1)
    _record_exit(monkeypatch)
    attempts = _record_overdue_attempts(monkeypatch)
    engine = _RankDeathEngine(records_fatal_error=False)
    # Every check hangs until released.
    engine.rank_dead.set()
    monitor = TrtllmEngineMonitor(
        engine, interval=0.1, check_timeout=10.0, shutdown_timeout=0.01
    )
    try:
        await _wait_until(lambda: engine.dead_rank_check_threads)
        caplog.clear()
        seen = len(attempts)
        # The running check started no later than the monitor; the watchdog
        # finds it overdue by time 0.2 s after that, once per poll.
        await _wait_until(lambda: len(attempts) >= seen + 2)

        assert len(engine.dead_rank_check_threads) == 1
        assert _OVERDUE_WARNING not in caplog.text
    finally:
        # Stop before releasing, so the released check's False result does not
        # reach the async monitor and shut the worker down.
        await monitor.stop()
        engine.release.set()


@pytest.mark.timeout(10)
def test_async_check_waits_for_a_running_overdue_check(monkeypatch):
    """When the loop recovers while an overdue check is still running, the
    async monitor's check must wait for it, not run TRT-LLM's check alongside
    it; if it cannot start within check_timeout, the worker exits."""
    monkeypatch.setattr(engine_monitor_module, "_OVERDUE_MARGIN_SECONDS", 0.1)
    exit_calls = _record_exit(monkeypatch)
    async_checks = _record_async_checks(monkeypatch)
    engine = _RankDeathEngine(records_fatal_error=False)

    async def recover_loop_while_overdue_check_hangs():
        monitor = TrtllmEngineMonitor(
            engine, interval=0.1, check_timeout=10.0, shutdown_timeout=60.0
        )
        await _wait_for_async_monitor_between_checks(async_checks)
        # Only the next async check, which finds the overdue one hung, should
        # time out; the passing checks before it must not.
        monitor.check_timeout = 0.3
        engine.rank_dead.set()
        _block_loop_until(
            lambda: _OVERDUE_CHECK_THREAD in engine.dead_rank_check_threads
        )
        await _wait_for_exit(exit_calls, timeout=5.0)
        checks_while_hung = list(engine.dead_rank_check_threads)
        engine.release.set()
        await monitor.stop()
        return checks_while_hung

    try:
        checks_while_hung = asyncio.run(recover_loop_while_overdue_check_hangs())

        assert checks_while_hung == [_OVERDUE_CHECK_THREAD]
        assert engine.max_running_checks == 1
        assert exit_calls == [1]
    finally:
        engine.release.set()


def test_fatal_exit_runs_once(monkeypatch):
    exit_calls = _record_exit(monkeypatch)
    engine = _FakeEngine(supports_health_check=False)
    runtime = _FakeRuntime()

    engine_monitor_module.exit_worker_on_fatal_error(engine, runtime, 1.0)
    engine_monitor_module.exit_worker_on_fatal_error(engine, runtime, 1.0)

    assert engine.shutdown_count == 1
    assert runtime.shutdown_count == 1
    assert exit_calls == [1]


@pytest.mark.asyncio
async def test_monitor_exits_when_runtime_shutdown_raises(monkeypatch):
    exit_calls = _record_exit(monkeypatch)
    engine = _FakeEngine([False])
    runtime = _FakeRuntime(shutdown_exception=RuntimeError("runtime shutdown failed"))

    monitor = TrtllmEngineMonitor(
        engine,
        runtime=runtime,
        interval=0.01,
        shutdown_timeout=0.01,
    )

    assert monitor._monitor_task is not None
    await asyncio.wait_for(monitor._monitor_task, timeout=1.0)

    assert engine.shutdown_count == 1
    assert runtime.shutdown_count == 1
    assert exit_calls == [1]


@pytest.mark.asyncio
async def test_monitor_treats_health_exception_as_fatal(monkeypatch):
    exit_calls = _record_exit(monkeypatch)
    engine = _FakeEngine(health_exception=RuntimeError("health failed"))
    runtime = _FakeRuntime()

    monitor = TrtllmEngineMonitor(
        engine,
        runtime=runtime,
        interval=0.01,
        shutdown_timeout=0.01,
    )

    assert monitor._monitor_task is not None
    await asyncio.wait_for(monitor._monitor_task, timeout=1.0)

    assert engine.shutdown_count == 1
    assert runtime.shutdown_count == 1
    assert exit_calls == [1]


@pytest.mark.asyncio
async def test_monitor_treats_health_timeout_as_fatal(monkeypatch):
    exit_calls = _record_exit(monkeypatch)
    engine = _BlockingEngine()
    runtime = _FakeRuntime()

    try:
        monitor = TrtllmEngineMonitor(
            engine,
            runtime=runtime,
            interval=0.01,
            check_timeout=0.01,
            shutdown_timeout=0.01,
        )

        assert monitor._monitor_task is not None
        await asyncio.wait_for(monitor._monitor_task, timeout=1.0)

        assert engine.check_count == 1
        assert engine.shutdown_count == 1
        assert runtime.shutdown_count == 1
        assert exit_calls == [1]
    finally:
        engine.release.set()


@pytest.mark.asyncio
async def test_monitor_shutdown_works_without_runtime(monkeypatch):
    exit_calls = _record_exit(monkeypatch)
    engine = _FakeEngine([False])

    monitor = TrtllmEngineMonitor(
        engine,
        interval=0.01,
        shutdown_timeout=0.01,
    )

    assert monitor._monitor_task is not None
    await asyncio.wait_for(monitor._monitor_task, timeout=1.0)

    assert engine.shutdown_count == 1
    assert exit_calls == [1]


@pytest.mark.asyncio
async def test_monitor_stop_cancels_poll_task():
    engine = _FakeEngine([True])
    runtime = _FakeRuntime()
    monitor = TrtllmEngineMonitor(
        engine,
        runtime=runtime,
        interval=10.0,
        shutdown_timeout=0.01,
    )

    await _wait_for_check_count(engine)
    await monitor.stop()

    assert monitor._monitor_task is None
    assert engine.shutdown_count == 0
    assert runtime.shutdown_count == 0
