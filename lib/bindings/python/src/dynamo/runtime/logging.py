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

import importlib.metadata
import json
import logging
import logging.config
import os
import queue
import select
import tempfile
import threading
import time
from datetime import datetime, timezone
from typing import IO

from dynamo._core import log_message

_DEFAULT_DYNAMO_LOGGING_CONFIG_PATH = "/opt/dynamo/etc/logging.toml"

# Same variable and default as the Rust console writer.
_CONSOLE_QUEUE_LINES_ENV = "DYN_LOGGING_CONSOLE_QUEUE_LINES"
_DEFAULT_CONSOLE_QUEUE_LINES = 65536
_DROP_REPORT_INTERVAL_S = 10.0
_EXIT_FLUSH_TIMEOUT_S = 2.0
_WRITE_BATCH_LINES = 256

# Incremented in the child of every fork(): the writer thread stays in the
# parent, so a handler created before the fork must write directly.
_fork_generation = 0


def _count_fork_in_child() -> None:
    global _fork_generation
    _fork_generation += 1


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_count_fork_in_child)


class LogHandler(logging.Handler):
    """
    Custom logging handler that sends log messages to the Rust env_logger
    """

    def emit(self, record: logging.LogRecord) -> None:
        """
        Emit a log record
        """
        log_entry = self.format(record)
        if record.funcName == "<module>":
            module_path = record.module
        else:
            module_path = f"{record.module}.{record.funcName}"
        log_message(
            record.levelname.lower(),
            log_entry,
            module_path,
            record.pathname,
            record.lineno,
        )


class _HealthCheckFilter(logging.Filter):
    """Suppress DEBUG-level check_health messages from vLLM's AsyncLLM.

    Dynamo's VllmEngineMonitor calls check_health every 2s which floods
    the logs at DEBUG level.  vLLM's own server doesn't have this issue
    because it doesn't run a periodic health check loop.
    """

    def filter(self, record):
        return not (
            record.funcName == "check_health" and record.levelno <= logging.DEBUG
        )


class VllmColorFormatter(logging.Formatter):
    """Formatter that matches Rust tracing's compact colored output style.

    Used for vLLM logs routed through a StreamHandler (bypassing the Rust
    bridge) so that VLLM_LOGGING_LEVEL is respected independently of DYN_LOG
    while still producing visually consistent colored output.
    """

    # ANSI color codes matching Rust tracing's defaults
    _COLORS = {
        "DEBUG": "\033[2m",  # dim
        "INFO": "\033[32m",  # green
        "WARNING": "\033[33m",  # yellow
        "ERROR": "\033[31m",  # red
    }
    _DIM = "\033[2m"
    _RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        )
        level = record.levelname
        color = self._COLORS.get(level, "")
        if record.funcName and record.funcName != "<module>":
            target = f"{record.module}.{record.funcName}"
        else:
            target = record.module
        msg = record.getMessage()
        result = (
            f"{self._DIM}{ts}{self._RESET} "
            f"{color}{level:>5}{self._RESET} "
            f"{self._DIM}{target}{self._RESET}{self._DIM}:{self._RESET} "
            f"{msg}"
        )
        if record.exc_info and record.exc_info[0] is not None:
            result += "\n" + self.formatException(record.exc_info)
        return result


class NonBlockingStreamHandler(logging.StreamHandler):
    """StreamHandler whose writes happen on a background thread.

    A pipe holds about 64 KiB, so a synchronous write to stderr blocks as soon
    as whatever reads it falls behind, and vLLM logs from the worker's event
    loop. Records are formatted on the calling thread and the line is handed to
    a bounded queue drained by a daemon writer thread. When the queue is full
    the line is dropped and counted; the writer thread reports the count with a
    WARNING line written straight to the stream (through the full queue it would
    be dropped too), at the first drop it sees and then at most once per
    ``report_interval`` seconds. ``flush()``, which the ``logging.shutdown``
    atexit hook calls, waits at most 2 s for queued lines, so a stalled reader
    cannot hang process exit. A forked child has no writer thread and writes
    directly.
    """

    _STOP = object()

    def __init__(
        self,
        stream: IO[str] | None = None,
        queue_lines: int = _DEFAULT_CONSOLE_QUEUE_LINES,
        report_interval: float = _DROP_REPORT_INTERVAL_S,
    ) -> None:
        super().__init__(stream)
        self._queue: queue.Queue = queue.Queue(maxsize=queue_lines)
        self._report_interval = report_interval
        self._dropped = 0
        self._closed = False
        self._fork_generation = _fork_generation
        self._thread: threading.Thread | None = threading.Thread(
            target=self._drain, name="dynamo-vllm-log", daemon=True
        )
        try:
            self._thread.start()
        except RuntimeError:
            self._thread = None

    def _forked(self) -> bool:
        return self._fork_generation != _fork_generation

    def _writes_directly(self) -> bool:
        return self._thread is None or self._closed or self._forked()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            if self._forked():
                self._write(msg + self.terminator)
            elif self._thread is None or self._closed:
                self.stream.write(msg + self.terminator)
                self.stream.flush()
            else:
                try:
                    self._queue.put_nowait(msg)
                except queue.Full:
                    # handle() holds self.lock, so the increment does not race.
                    self._dropped += 1
        except RecursionError:
            raise
        except Exception:
            self.handleError(record)

    def _write(self, data: str) -> None:
        """Write to the stream's file descriptor when it has one.

        Writing through the stream's buffer would hold its lock for as long as
        the reader stalls. A forked child inherits that lock held and could
        never take it, and interpreter shutdown aborts the process when a daemon
        thread holds the stderr buffer lock.
        """
        try:
            fd = self.stream.fileno()
        except (AttributeError, OSError, ValueError):
            self.stream.write(data)
            self.stream.flush()
            return
        encoded = memoryview(
            data.encode(
                getattr(self.stream, "encoding", None) or "utf-8",
                getattr(self.stream, "errors", None) or "backslashreplace",
            )
        )
        while encoded:
            try:
                encoded = encoded[os.write(fd, encoded) :]
            except BlockingIOError:
                select.select([], [fd], [])

    def _drain(self) -> None:
        reported = 0
        last_report: float | None = None
        while True:
            try:
                item = self._queue.get(timeout=self._report_interval or None)
            except queue.Empty:
                item = None
            lines: list[str] = []
            flushes: list[threading.Event] = []
            stop = False
            while item is not None:
                if item is self._STOP:
                    stop = True
                    break
                if isinstance(item, threading.Event):
                    flushes.append(item)
                else:
                    lines.append(item + self.terminator)
                if len(lines) >= _WRITE_BATCH_LINES:
                    break
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    item = None
            dropped = self._dropped
            now = time.monotonic()
            if dropped > reported and (
                last_report is None or now - last_report >= self._report_interval
            ):
                lines.append(self._drop_notice(dropped - reported))
                reported = dropped
                last_report = now
            if lines:
                try:
                    self._write("".join(lines))
                except (OSError, ValueError):
                    # A closed or broken stream. The only place to report it is the
                    # stream that just failed; the Rust console writer ignores these
                    # errors too.
                    pass
            for done in flushes:
                done.set()
            if stop or (self._closed and self._queue.empty()):
                return

    def _drop_notice(self, dropped_lines: int) -> str:
        record = logging.LogRecord(
            name=__name__,
            level=logging.WARNING,
            pathname=__file__,
            lineno=0,
            msg="Dropped console log lines because stderr was not being read "
            "fast enough dropped_lines=%d",
            args=(dropped_lines,),
            exc_info=None,
        )
        try:
            return self.format(record) + self.terminator
        except Exception:
            return record.getMessage() + self.terminator

    def flush(self, timeout: float | None = None) -> None:
        """Wait until lines queued so far are written, at most ``timeout`` s."""
        if self._writes_directly():
            return
        if timeout is None:
            timeout = _EXIT_FLUSH_TIMEOUT_S
        deadline = time.monotonic() + timeout
        done = threading.Event()
        while True:
            try:
                self._queue.put_nowait(done)
                break
            except queue.Full:
                if time.monotonic() >= deadline:
                    return
                time.sleep(0.001)
        done.wait(max(0.0, deadline - time.monotonic()))

    def close(self) -> None:
        # handle() holds the handler lock around emit(), so taking it here keeps
        # a record that emit() is about to queue from landing behind _STOP.
        self.acquire()
        try:
            if not self._writes_directly():
                try:
                    self._queue.put_nowait(self._STOP)
                except queue.Full:
                    # The writer exits once it has drained the queue.
                    pass
            self._closed = True
        finally:
            self.release()
        super().close()


def _console_queue_lines() -> int:
    """Queue size from DYN_LOGGING_CONSOLE_QUEUE_LINES; 0 = synchronous writes."""
    try:
        value = int(os.environ.get(_CONSOLE_QUEUE_LINES_ENV, "").strip())
    except ValueError:
        return _DEFAULT_CONSOLE_QUEUE_LINES
    return value if value >= 0 else _DEFAULT_CONSOLE_QUEUE_LINES


# Configure the Python logger to use the NimLogHandler
def configure_logger(
    service_name: str | None, worker_id: int | None, level: int = logging.INFO
) -> None:
    """
    Called once to configure the Python logger to use the LogHandler
    """
    logger = logging.getLogger()
    logger.setLevel(level)
    handler = LogHandler()
    # Child loggers can propagate records below the root logger's level. Keep
    # the bridge handler aligned so those records are dropped before formatting.
    handler.setLevel(level)

    # Simple formatter without date and level info since it's already provided by Rust
    formatter = logging.Formatter("%(message)s")
    formatter_prefix = construct_formatter_prefix(service_name, worker_id)
    if len(formatter_prefix) != 0:
        formatter = logging.Formatter(f"[{formatter_prefix}] %(message)s")

    handler.setFormatter(formatter)
    logger.addHandler(handler)


def construct_formatter_prefix(service_name: str | None, worker_id: int | None) -> str:
    tmp = ""
    if service_name is not None:
        tmp += f"{service_name}"

    if worker_id is not None:
        tmp += f":{worker_id}"

    return tmp.strip()


def configure_dynamo_logging(
    service_name: str | None = None, worker_id: int | None = None
) -> None:
    """
    A single place to configure logging for Dynamo.
    """
    # First, remove any existing handlers to avoid duplication
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # map the DYN_LOG variable to a logging level
    dyn_var = os.environ.get("DYN_LOG", "info")
    dyn_level = log_level_mapping(dyn_var)

    # Configure the logger with Dynamo's handler. Rust applies the final
    # target-specific filtering, but Python should cheaply discard levels that
    # no DYN_LOG directive can enable before formatting bridge records.
    configure_logger(service_name, worker_id, python_log_level_mapping(dyn_var))

    # configure inference engine loggers
    configure_vllm_logging(dyn_level)
    if not get_bool_env_var("DYN_SKIP_SGLANG_LOG_FORMATTING"):
        configure_sglang_logging(dyn_level)

    # loggers that should be configured to ERROR
    error_loggers = ["tag"]
    for logger_name in error_loggers:
        logger = logging.getLogger(logger_name)
        logger.handlers = []
        logger.setLevel(logging.ERROR)
        logger.propagate = True


def log_level_mapping(level: str) -> int:
    """
    The DYN_LOG variable is set using "debug" or "trace" or "info.
    This function maps those to the appropriate logging level and defaults to INFO
    if the variable is not set or a bad value.
    """
    if level == "debug":
        return logging.DEBUG
    elif level == "info":
        return logging.INFO
    elif level == "warn" or level == "warning":
        return logging.WARNING
    elif level == "error":
        return logging.ERROR
    elif level == "critical":
        return logging.CRITICAL
    elif level == "trace":
        return logging.INFO
    else:
        return logging.INFO


def python_log_level_mapping(filters: str) -> int:
    """Return the lowest Python level enabled by a Rust-style DYN_LOG filter."""
    config_path = os.getenv("DYN_LOGGING_CONFIG_PATH")
    if (config_path is not None and os.path.isfile(config_path)) or os.path.isfile(
        _DEFAULT_DYNAMO_LOGGING_CONFIG_PATH
    ):
        # Rust merges TOML log filters after DYN_LOG. Preserve DEBUG records so
        # Python does not discard messages enabled only by file configuration.
        return logging.DEBUG

    levels = []
    for directive in filters.split(","):
        level = directive.rsplit("=", 1)[-1].strip().lower()
        if level == "trace":
            # Python has no TRACE level. Keep DEBUG records available for Rust
            # when any target explicitly enables trace output.
            levels.append(logging.DEBUG)
        else:
            levels.append(log_level_mapping(level))
    return min(levels, default=logging.INFO)


def sglang_logging_config_is_broken() -> bool:
    """Return whether SGLang crashes when SGLANG_LOGGING_CONFIG_PATH is set.

    SGLang 1.0.0 calls logging.config.dictConfig without importing
    logging.config, so spawned subprocesses such as the detokenizer fail at
    startup. Fixed on SGLang main by sgl-project/sglang#50803. Remove this check
    once Dynamo pins an SGLang release that includes that fix.
    """
    try:
        version = importlib.metadata.version("sglang")
    except importlib.metadata.PackageNotFoundError:
        return False
    return version.split("+", 1)[0] == "1.0.0"


def configure_sglang_logging(dyn_level: int) -> None:
    """
    SGLang allows us to create a custom logging config file
    """

    if sglang_logging_config_is_broken():
        # An inherited value would still crash SGLang's subprocesses, so drop it;
        # SGLang then uses its default log format.
        os.environ.pop("SGLANG_LOGGING_CONFIG_PATH", None)
        return

    sglang_level = logging.getLevelName(dyn_level)

    sglang_config = {
        "formatters": {"simple": {"format": "%(message)s"}},
        "handlers": {
            "dynamo": {
                "class": "dynamo.runtime.logging.LogHandler",
                "formatter": "simple",
                "level": sglang_level,
            }
        },
        "loggers": {
            "sglang": {
                "handlers": ["dynamo"],
                "level": sglang_level,
                "propagate": False,
            },
            "gpu_memory_service": {
                "handlers": ["dynamo"],
                "level": sglang_level,
                "propagate": False,
            },
        },
        "version": 1,
        "disable_existing_loggers": False,
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(sglang_config, f)
        os.environ["SGLANG_LOGGING_CONFIG_PATH"] = f.name


def configure_vllm_logging(dyn_level: int) -> None:
    """
    Configure vLLM logging for the main process and subprocesses.

    Main process: replaces vLLM's StreamHandler with a NonBlockingStreamHandler
    that uses VllmColorFormatter and writes to stderr.  This bypasses the Rust
    LogHandler bridge so that VLLM_LOGGING_LEVEL is respected independently of
    DYN_LOG (the Rust bridge filters based on DYN_LOG).  Like Dynamo's own
    console output, lines are formatted on the logging thread and written by a
    background thread through a bounded queue, so a slow stderr reader does not
    block the worker's event loop; when the queue is full, lines are dropped
    and a WARNING line reports how many.  DYN_LOGGING_CONSOLE_QUEUE_LINES sets
    the queue size (default 65536); 0 restores a plain synchronous
    StreamHandler.

    Subprocesses (EngineCore, workers): use vLLM's DEFAULT_LOGGING_CONFIG
    (StreamHandler to stderr) since the Rust runtime is not initialized there.
    Setting VLLM_CONFIGURE_LOGGING=1 without VLLM_LOGGING_CONFIG_PATH causes
    vLLM to use its built-in default config in spawned subprocesses.

    The dyn_level param is kept for signature compatibility but does not control
    the vLLM logger level. Use VLLM_LOGGING_LEVEL env var instead.
    """
    os.environ["VLLM_CONFIGURE_LOGGING"] = "1"

    # vLLM level is controlled exclusively by VLLM_LOGGING_LEVEL.
    # DYN_LOG controls dynamo logging only — it does not affect vLLM.
    vllm_level = os.environ.get("VLLM_LOGGING_LEVEL", "INFO").upper()

    # Use a StreamHandler to stderr with VllmColorFormatter (colored output
    # matching Rust tracing style).  This bypasses the Rust env_filter so
    # VLLM_LOGGING_LEVEL is fully independent of DYN_LOG.
    queue_lines = _console_queue_lines()
    vllm_stderr: dict[str, object] = {
        "formatter": "vllm",
        "stream": "ext://sys.stderr",
    }
    if queue_lines == 0:
        vllm_stderr["class"] = "logging.StreamHandler"
    else:
        vllm_stderr["()"] = "dynamo.runtime.logging.NonBlockingStreamHandler"
        vllm_stderr["queue_lines"] = queue_lines
    main_config = {
        "formatters": {
            "vllm": {
                "()": "dynamo.runtime.logging.VllmColorFormatter",
            }
        },
        "handlers": {"vllm_stderr": vllm_stderr},
        "loggers": {
            "vllm": {
                "handlers": ["vllm_stderr"],
                "level": vllm_level,
                "propagate": False,
            },
            "gpu_memory_service": {
                "handlers": ["vllm_stderr"],
                "level": vllm_level,
                "propagate": False,
            },
        },
        "version": 1,
        "disable_existing_loggers": False,
    }
    logging.config.dictConfig(main_config)

    # Add health-check filter (idempotent — skips if already present).
    async_llm_logger = logging.getLogger("vllm.v1.engine.async_llm")
    if not any(isinstance(f, _HealthCheckFilter) for f in async_llm_logger.filters):
        async_llm_logger.addFilter(_HealthCheckFilter())


def get_bool_env_var(name: str, default: str = "false") -> bool:
    value = os.getenv(name, default)
    value = value.lower()

    truthy_values = ("true", "1")
    falsy_values = ("false", "0")

    if (value not in truthy_values) and (value not in falsy_values):
        logging.warning(
            f"The environment variable {name} has an unrecognized value={value}, treating as false"
        )

    return value in truthy_values
