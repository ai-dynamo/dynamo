# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Regression tests for vLLM logging integration.

vLLM configures its own logger at import time (before dynamo can act).
These tests verify that dynamo reclaims the vllm logger in the main process,
that VLLM_LOGGING_LEVEL controls the vllm logger level (not DYN_LOG),
and that no config file is written (subprocesses use vLLM's built-in default).
"""

import io
import logging
import os
import select
import signal
import subprocess
import sys
import textwrap
import threading
import time
import weakref

import pytest

import dynamo.runtime.logging as dynamo_logging
from dynamo.runtime.logging import (
    NonBlockingStreamHandler,
    VllmColorFormatter,
    configure_dynamo_logging,
    configure_vllm_logging,
    python_log_level_mapping,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    """Remove logging-related env vars before each test."""
    for var in [
        "DYN_LOG",
        "DYN_LOGGING_CONFIG_PATH",
        "VLLM_LOGGING_LEVEL",
        "VLLM_CONFIGURE_LOGGING",
        "VLLM_LOGGING_CONFIG_PATH",
        "DYN_SKIP_SGLANG_LOG_FORMATTING",
        "SGLANG_LOGGING_CONFIG_PATH",
        "DYN_LOGGING_CONSOLE_QUEUE_LINES",
    ]:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(
        dynamo_logging,
        "_DEFAULT_DYNAMO_LOGGING_CONFIG_PATH",
        str(tmp_path / "default-dynamo-logging.toml"),
    )


@pytest.fixture(autouse=True)
def _clean_loggers():
    """Reset the root and vllm loggers before/after each test."""

    def _reset():
        for name in (None, "vllm", "gpu_memory_service"):
            lgr = logging.getLogger(name)
            for handler in lgr.handlers:
                if isinstance(handler, NonBlockingStreamHandler):
                    handler.close()
            lgr.handlers.clear()
            lgr.setLevel(logging.WARNING if name is None else logging.NOTSET)
        logging.getLogger("vllm").propagate = True
        logging.getLogger("vllm.v1.engine.async_llm").filters.clear()

    _reset()
    yield
    _reset()


def _simulate_vllm_import_time_logger():
    """Reproduce what vLLM's _configure_vllm_root_logger() does at import time."""
    vllm_logger = logging.getLogger("vllm")
    vllm_logger.addHandler(logging.StreamHandler())
    vllm_logger.propagate = False
    return vllm_logger


def test_dictconfig_replaces_vllm_stream_handler():
    """
    Regression: vLLM sets up a StreamHandler at import time. configure_vllm_logging()
    must replace it with a new StreamHandler using VllmColorFormatter so logs
    bypass the Rust bridge and respect VLLM_LOGGING_LEVEL independently.
    """
    vllm_logger = _simulate_vllm_import_time_logger()

    configure_vllm_logging(logging.INFO)

    assert len(vllm_logger.handlers) == 1
    assert isinstance(vllm_logger.handlers[0], NonBlockingStreamHandler)
    assert vllm_logger.handlers[0].stream is sys.stderr
    assert isinstance(vllm_logger.handlers[0].formatter, VllmColorFormatter)
    assert logging.getLogger("gpu_memory_service").handlers == vllm_logger.handlers


def test_vllm_logging_level_controls_vllm_logger(monkeypatch):
    """
    VLLM_LOGGING_LEVEL=DEBUG must set the vllm logger to DEBUG,
    regardless of DYN_LOG.
    """
    monkeypatch.setenv("VLLM_LOGGING_LEVEL", "DEBUG")

    configure_vllm_logging(logging.INFO)

    vllm_logger = logging.getLogger("vllm")
    assert vllm_logger.level == logging.DEBUG
    assert isinstance(vllm_logger.handlers[0], logging.StreamHandler)
    assert isinstance(vllm_logger.handlers[0].formatter, VllmColorFormatter)


def test_dyn_log_does_not_affect_vllm_level(monkeypatch):
    """
    DYN_LOG=debug alone must NOT change the vllm logger level from the
    default INFO. DYN_LOG controls dynamo logging only.
    """
    monkeypatch.setenv("DYN_LOG", "debug")

    configure_dynamo_logging()

    vllm_logger = logging.getLogger("vllm")
    assert vllm_logger.level == logging.INFO
    assert isinstance(vllm_logger.handlers[0], logging.StreamHandler)
    assert isinstance(vllm_logger.handlers[0].formatter, VllmColorFormatter)


def test_default_dyn_log_filters_python_debug_before_bridge():
    """Default DYN_LOG=info must avoid formatting Python DEBUG bridge records."""
    configure_dynamo_logging()

    root_logger = logging.getLogger()
    assert root_logger.level == logging.INFO
    assert root_logger.handlers[0].level == logging.INFO


def test_scoped_dyn_log_debug_keeps_python_debug_available(monkeypatch):
    """Scoped Rust debug filters still need Python DEBUG records forwarded."""
    monkeypatch.setenv("DYN_LOG", "info,dynamo_trtllm=debug")

    configure_dynamo_logging()

    root_logger = logging.getLogger()
    assert root_logger.level == logging.DEBUG
    assert root_logger.handlers[0].level == logging.DEBUG


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ("info", logging.INFO),
        ("warn", logging.WARNING),
        ("info,dynamo_trtllm=debug", logging.DEBUG),
        ("warn,dynamo_trtllm=trace", logging.DEBUG),
    ],
)
def test_python_log_level_mapping(filters, expected):
    assert python_log_level_mapping(filters) == expected


def test_toml_logging_config_keeps_python_debug_available(monkeypatch, tmp_path):
    config_path = tmp_path / "dynamo-logging.toml"
    config_path.touch()
    monkeypatch.setenv("DYN_LOGGING_CONFIG_PATH", str(config_path))

    configure_dynamo_logging()

    root_logger = logging.getLogger()
    assert root_logger.level == logging.DEBUG
    assert root_logger.handlers[0].level == logging.DEBUG


def test_missing_toml_logging_config_does_not_keep_python_debug(monkeypatch, tmp_path):
    monkeypatch.setenv("DYN_LOGGING_CONFIG_PATH", str(tmp_path / "missing.toml"))

    assert python_log_level_mapping("info") == logging.INFO


def test_default_toml_logging_config_keeps_python_debug(monkeypatch, tmp_path):
    config_path = tmp_path / "default-dynamo-logging.toml"
    config_path.touch()
    monkeypatch.setattr(
        dynamo_logging, "_DEFAULT_DYNAMO_LOGGING_CONFIG_PATH", str(config_path)
    )

    assert python_log_level_mapping("info") == logging.DEBUG


def test_no_config_file_written():
    """
    configure_vllm_logging() must NOT set VLLM_LOGGING_CONFIG_PATH.
    Subprocesses should use vLLM's built-in DEFAULT_LOGGING_CONFIG instead
    of a config file pointing to dynamo's LogHandler (which requires the
    Rust runtime that is not available in subprocesses).
    """
    configure_vllm_logging(logging.INFO)

    assert "VLLM_LOGGING_CONFIG_PATH" not in os.environ
    assert os.environ.get("VLLM_CONFIGURE_LOGGING") == "1"


def test_health_check_filter_applied():
    """
    configure_vllm_logging() must add a filter to vllm.v1.engine.async_llm
    that suppresses DEBUG-level check_health messages.
    """
    configure_vllm_logging(logging.INFO)

    async_llm_logger = logging.getLogger("vllm.v1.engine.async_llm")
    assert len(async_llm_logger.filters) == 1

    # Simulate a check_health DEBUG record — should be filtered out
    record = logging.LogRecord(
        name="vllm.v1.engine.async_llm",
        level=logging.DEBUG,
        pathname="",
        lineno=0,
        msg="Called check_health.",
        args=(),
        exc_info=None,
    )
    record.funcName = "check_health"
    health_filter = async_llm_logger.filters[0]
    assert isinstance(health_filter, logging.Filter)
    assert not health_filter.filter(record)

    # Same message at WARNING level — should pass through
    record.levelno = logging.WARNING
    assert health_filter.filter(record)


def test_health_check_filter_not_duplicated():
    """
    Calling configure_vllm_logging() multiple times must not accumulate
    duplicate health-check filters.
    """
    configure_vllm_logging(logging.INFO)
    configure_vllm_logging(logging.INFO)
    configure_vllm_logging(logging.INFO)

    async_llm_logger = logging.getLogger("vllm.v1.engine.async_llm")
    assert len(async_llm_logger.filters) == 1


class _GatedStream:
    """Text stream whose write() blocks while ``gate`` is cleared, like a pipe
    whose reader has stopped reading."""

    def __init__(self):
        self.writes: list[str] = []
        self.gate = threading.Event()
        self.gate.set()
        self._cond = threading.Condition()
        self._blocked = 0

    def write(self, data):
        with self._cond:
            self._blocked += 1
            self._cond.notify_all()
        self.gate.wait()
        with self._cond:
            self._blocked -= 1
        self.writes.append(data)
        return len(data)

    def flush(self):
        pass

    def lines(self) -> list[str]:
        return "".join(self.writes).splitlines(keepends=True)

    def wait_until_blocked(self):
        with self._cond:
            assert self._cond.wait_for(lambda: self._blocked > 0, timeout=5)


@pytest.fixture
def gated_stream():
    stream = _GatedStream()
    yield stream
    # Let writer threads (or a stuck synchronous handler) finish.
    stream.gate.set()


@pytest.fixture
def make_handler():
    handlers = []

    def _make(stream, **kwargs):
        handler = NonBlockingStreamHandler(stream, **kwargs)
        handler.setFormatter(VllmColorFormatter())
        handlers.append(handler)
        return handler

    yield _make
    for handler in handlers:
        handler.close()


def _record(i: int) -> logging.LogRecord:
    record = logging.LogRecord(
        name="vllm.engine",
        level=logging.WARNING if i % 3 == 0 else logging.INFO,
        pathname="/vllm/engine.py",
        lineno=i,
        msg="line %d",
        args=(i,),
        exc_info=None,
        func="step",
    )
    record.created = 1_700_000_000.0 + i
    return record


def _log_in_thread(handler, records) -> threading.Event:
    """Emit records from another thread so a blocking handler fails the test
    instead of hanging it."""
    done = threading.Event()

    def run():
        for record in records:
            handler.handle(record)
        done.set()

    threading.Thread(target=run, daemon=True).start()
    return done


def _stall(handler, stream: _GatedStream, record: logging.LogRecord) -> None:
    """Stop the reader and wait until a write of ``record`` is stuck in it."""
    stream.gate.clear()
    _log_in_thread(handler, [record])
    stream.wait_until_blocked()


def test_nonblocking_handler_output_matches_stream_handler(make_handler):
    """Lines arrive in order, formatted exactly like the synchronous handler."""
    records = [_record(i) for i in range(50)]
    expected = io.StringIO()
    sync_handler = logging.StreamHandler(expected)
    sync_handler.setFormatter(VllmColorFormatter())
    for record in records:
        sync_handler.handle(record)

    actual = io.StringIO()
    handler = make_handler(actual)
    for record in records:
        handler.handle(record)
    handler.flush()

    assert actual.getvalue() == expected.getvalue()


def test_drop_notice_written_when_stream_unblocks(gated_stream, make_handler):
    """With the reader stalled, log calls return and excess lines are dropped.
    The writer thread reports them once the reader is back, then rate-limits."""
    handler = make_handler(gated_stream, queue_lines=2)
    _stall(handler, gated_stream, _record(0))
    done = _log_in_thread(handler, [_record(i) for i in range(1, 10)])
    assert done.wait(timeout=5), "logging blocked on a stalled stream"
    # Line 0 is in write(), lines 1-2 fill the queue, lines 3-9 are dropped.
    assert handler._dropped == 7

    gated_stream.gate.set()
    handler.flush()

    lines = gated_stream.lines()
    assert [line for line in lines if "line " in line] == [
        VllmColorFormatter().format(_record(i)) + "\n" for i in range(3)
    ]
    notices = [line for line in lines if "dropped_lines=" in line]
    assert len(notices) == 1
    assert "WARNING" in notices[0]
    assert "dropped_lines=7" in notices[0]
    assert notices[0].endswith("\n")

    # More drops inside the report interval do not produce a second notice.
    _stall(handler, gated_stream, _record(10))
    assert _log_in_thread(handler, [_record(i) for i in range(11, 15)]).wait(5)
    gated_stream.gate.set()
    handler.flush()
    lines = gated_stream.lines()
    assert len([line for line in lines if "dropped_lines=" in line]) == 1
    assert handler._dropped == 9


def test_flush_waits_for_queued_lines(make_handler):
    stream = io.StringIO()
    handler = make_handler(stream)
    for i in range(1000):
        handler.handle(_record(i))

    handler.flush()

    assert stream.getvalue().count("\n") == 1000


def test_close_does_not_strand_a_record_being_queued(make_handler):
    """A record that emit() is queueing when close() runs is still written."""
    stream = io.StringIO()
    handler = make_handler(stream)
    in_put = threading.Event()
    release = threading.Event()

    put_nowait = handler._queue.put_nowait

    def pausing_put_nowait(item):
        # Hold a log line between emit()'s closed check and the actual put.
        if isinstance(item, str):
            in_put.set()
            assert release.wait(timeout=5)
        put_nowait(item)

    handler._queue.put_nowait = pausing_put_nowait
    logged = _log_in_thread(handler, [_record(0)])
    assert in_put.wait(timeout=5)

    closer = threading.Thread(target=handler.close, daemon=True)
    closer.start()
    # Without the lock, close() queues _STOP ahead of the record and returns.
    closer.join(timeout=0.5)
    release.set()
    assert logged.wait(timeout=5)
    closer.join(timeout=5)
    assert not closer.is_alive()
    handler._thread.join(timeout=5)

    assert stream.getvalue() == VllmColorFormatter().format(_record(0)) + "\n"


def test_exit_flush_is_bounded_on_stalled_stream(
    gated_stream, make_handler, monkeypatch
):
    """logging.shutdown (the atexit hook) returns although lines stay queued."""
    monkeypatch.setattr(dynamo_logging, "_EXIT_FLUSH_TIMEOUT_S", 0.2)
    handler = make_handler(gated_stream)
    _stall(handler, gated_stream, _record(0))
    assert _log_in_thread(handler, [_record(1)]).wait(5)

    done = threading.Event()

    def shutdown():
        logging.shutdown([weakref.ref(handler)])
        done.set()

    start = time.monotonic()
    threading.Thread(target=shutdown, daemon=True).start()

    assert done.wait(timeout=5), "exit flush hung on a stalled stream"
    assert time.monotonic() - start >= 0.2


@pytest.mark.timeout(60)
def test_process_exit_writes_queued_lines():
    """Lines still queued when the interpreter exits are written."""
    script = textwrap.dedent(
        """
        import logging, sys, time
        from dynamo.runtime.logging import NonBlockingStreamHandler

        class SlowStream:
            def write(self, data):
                time.sleep(0.2)
                sys.stdout.write(data)

            def flush(self):
                sys.stdout.flush()

        logger = logging.getLogger("vllm.exit_test")
        logger.propagate = False
        logger.setLevel(logging.INFO)
        logger.addHandler(NonBlockingStreamHandler(SlowStream()))
        for i in range(100):
            logger.info("line %d", i)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [f"line {i}" for i in range(100)]


@pytest.mark.timeout(60)
def test_process_exits_cleanly_when_stderr_is_not_read():
    """With nobody reading stderr, the worker still exits, and exits cleanly:
    a daemon thread stuck in a buffered stderr write makes interpreter shutdown
    abort the process."""
    script = textwrap.dedent(
        """
        import logging
        from dynamo.runtime.logging import configure_vllm_logging

        configure_vllm_logging(logging.INFO)
        logger = logging.getLogger("vllm.exit_test")
        for i in range(20000):
            logger.info("line %d", i)
        """
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        returncode = proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
        stderr = proc.communicate()[1]

    assert returncode == 0, stderr[-2000:]


def _reap(pid: int, timeout: float) -> int | None:
    """Wait for a forked child; after ``timeout`` s, SIGKILL it and return None."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            return status
        time.sleep(0.01)
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    return None


@pytest.mark.timeout(60)
@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork()")
@pytest.mark.filterwarnings("ignore:.*use of fork\\(\\) may lead to deadlocks")
def test_forked_child_writes_directly(make_handler):
    """A forked child has no writer thread, so it must write synchronously."""
    read_fd, write_fd = os.pipe()
    stream = os.fdopen(write_fd, "w")
    handler = make_handler(stream)
    try:
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                handler.handle(_record(42))
                code = 0
            finally:
                os._exit(code)
        status = _reap(pid, timeout=10)
        assert status is not None, "forked child hung writing its log line"
        assert os.waitstatus_to_exitcode(status) == 0

        ready, _, _ = select.select([read_fd], [], [], 5)
        assert ready, "forked child's log line never reached the stream"
        assert os.read(read_fd, 65536).decode() == (
            VllmColorFormatter().format(_record(42)) + "\n"
        )
    finally:
        handler.close()
        stream.close()
        os.close(read_fd)


@pytest.mark.timeout(60)
@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork()")
@pytest.mark.filterwarnings("ignore:.*use of fork\\(\\) may lead to deadlocks")
def test_forked_child_writes_while_another_thread_holds_stream(make_handler):
    """A thread can be stuck writing to the stream at fork(), holding its buffer
    lock, which no thread in the child would ever release. The child's line
    must still reach the pipe once the reader drains it."""
    read_fd, write_fd = os.pipe()
    stream = os.fdopen(write_fd, "w")
    handler = make_handler(stream)
    received = bytearray()

    def drain():
        while chunk := os.read(read_fd, 1 << 20):
            received.extend(chunk)

    hog = threading.Thread(target=stream.write, args=("x" * (4 << 20),), daemon=True)
    drainer = threading.Thread(target=drain, daemon=True)
    pid = None
    reaped = False
    status = None
    try:
        hog.start()
        # Part of the 4 MiB write is in the pipe and the pipe is full, so the hog
        # thread is blocked inside the buffered write.
        assert select.select([read_fd], [], [], 5)[0]

        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                handler.handle(_record(42))
                code = 0
            finally:
                os._exit(code)

        drainer.start()
        status = _reap(pid, timeout=10)
        reaped = True
    finally:
        if pid is not None and not reaped:
            # The child holds the write end, so the drain below would never end.
            _reap(pid, timeout=0)
        # Draining lets the hog finish, so closing the stream does not wait on
        # its buffer lock; closing the write end then ends the drain.
        if drainer.ident is None:
            drainer.start()
        hog.join(timeout=10)
        handler.close()
        stream.close()
        drainer.join(timeout=5)
        os.close(read_fd)

    assert status is not None, "forked child hung writing its log line"
    assert os.waitstatus_to_exitcode(status) == 0
    expected = VllmColorFormatter().format(_record(42)) + "\n"
    assert expected.encode() in received


def test_queue_size_zero_uses_plain_stream_handler(monkeypatch):
    monkeypatch.setenv("DYN_LOGGING_CONSOLE_QUEUE_LINES", "0")

    configure_vllm_logging(logging.INFO)

    handler = logging.getLogger("vllm").handlers[0]
    assert type(handler) is logging.StreamHandler
    assert handler.stream is sys.stderr
    assert isinstance(handler.formatter, VllmColorFormatter)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, 65536), ("128", 128), (" 64 ", 64), ("abc", 65536), ("-1", 65536)],
)
def test_console_queue_lines_env(monkeypatch, value, expected):
    if value is not None:
        monkeypatch.setenv("DYN_LOGGING_CONSOLE_QUEUE_LINES", value)

    configure_vllm_logging(logging.INFO)

    handler = logging.getLogger("vllm").handlers[0]
    assert isinstance(handler, NonBlockingStreamHandler)
    assert handler._queue.maxsize == expected


def test_reconfigure_does_not_leak_writer_threads():
    configure_vllm_logging(logging.INFO)
    configure_vllm_logging(logging.INFO)
    configure_vllm_logging(logging.INFO)

    current = logging.getLogger("vllm").handlers[0]
    assert isinstance(current, NonBlockingStreamHandler)
    writers = [t for t in threading.enumerate() if t.name == "dynamo-vllm-log"]
    deadline = time.monotonic() + 2
    for thread in writers:
        if thread is not current._thread:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
    alive = [t for t in writers if t.is_alive()]
    assert alive == [current._thread]
