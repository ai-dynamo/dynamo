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
import tempfile
from datetime import datetime, timezone

from dynamo._core import log_message

_DEFAULT_DYNAMO_LOGGING_CONFIG_PATH = "/opt/dynamo/etc/logging.toml"


def _rust_level_name(levelno: int) -> str:
    # Rust's log_message logs any name other than debug, info, warn and error
    # at INFO, which would hide CRITICAL records below DYN_LOG=warn.
    if levelno >= logging.ERROR:
        return "error"
    if levelno >= logging.WARNING:
        return "warn"
    if levelno >= logging.INFO:
        return "info"
    return "debug"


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
            _rust_level_name(record.levelno),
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

    Main process: replaces vLLM's StreamHandler with a new StreamHandler that
    uses VllmColorFormatter and writes directly to stderr.  This bypasses the
    Rust LogHandler bridge so that VLLM_LOGGING_LEVEL is respected independently
    of DYN_LOG (the Rust bridge filters based on DYN_LOG).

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
    main_config = {
        "formatters": {
            "vllm": {
                "()": "dynamo.runtime.logging.VllmColorFormatter",
            }
        },
        "handlers": {
            "vllm_stderr": {
                "class": "logging.StreamHandler",
                "formatter": "vllm",
                "stream": "ext://sys.stderr",
            }
        },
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
