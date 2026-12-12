# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Restore-time context capture and reload helpers for Dynamo snapshot."""

import contextlib
import json
import logging
import os
import signal
import sys
import time
from inspect import isawaitable
from pathlib import Path
from typing import Awaitable, Callable, Mapping, TypeVar

from dynamo.common.snapshot.constants import (
    KUBERNETES_OPTIONAL_ENV_NAMES,
    KUBERNETES_REQUIRED_ENV_NAMES,
    RESTORE_COMPLETE_FILE,
    RESTORE_FAILED_FILE,
    RESTORE_RUNTIME_ENV_NAMES,
    SNAPSHOT_CONTROL_DIR,
    SNAPSHOT_CONTROL_DIR_ENV,
    SNAPSHOT_RESTORE_CONTEXT_FILE,
    SNAPSHOT_RESTORE_PROXY_BINARY,
    SNAPSHOT_RESTORE_STANDBY_ENV,
)

logger = logging.getLogger(__name__)
ConfigT = TypeVar("ConfigT")
_PROC_ROOT = Path("/proc")
_FOLLOW_INTERVAL_S = 1.0
_CHILD_GRACE_S = 10.0

_RESTORE_RUNTIME_CONFIG_FIELDS = (
    "namespace",
    "discovery_backend",
    "request_plane",
    "event_plane",
)

_SUPPORTED_RESTORE_ENV_NAMES = {
    *KUBERNETES_REQUIRED_ENV_NAMES,
    *KUBERNETES_OPTIONAL_ENV_NAMES,
    *RESTORE_RUNTIME_ENV_NAMES,
}


async def refresh_snapshot_restore_config(
    config: ConfigT,
    parse_config: Callable[[], object | Awaitable[object]],
    runtime_config: Callable[[object], object] | None = None,
) -> ConfigT:
    """Apply restore env, then rebuild backend config through normal parsing.

    Read destination env from ``snapshot-restore-proxy`` or a legacy standby
    context file. Apply that env first and then re-run the runtime parser so
    fields derived from env (namespace, discovery backend, request plane, event
    plane, etc.) follow the same CLI/env precedence as a cold start. This avoids
    brittle ad hoc patches to an already-parsed config object.

    Args:
        parse_config: Zero-argument callable that returns a config object after
            reparsing runtime arguments against the updated environment.
        runtime_config: Selector for the Dynamo runtime config object. Backends
            that embed runtime config under a field (for example SGLang's
            ``config.dynamo_args``) can provide a selector while preserving the
            existing backend config and pre-created engine arguments.

    Returns:
        The original config object with runtime fields refreshed.
    """

    apply_snapshot_restore_env()
    parsed = parse_config()
    if isawaitable(parsed):
        parsed_config = await parsed
    else:
        parsed_config = parsed

    target_runtime_config = runtime_config(config) if runtime_config else config
    parsed_runtime_config = (
        runtime_config(parsed_config) if runtime_config else parsed_config
    )
    _copy_restore_runtime_config(target_runtime_config, parsed_runtime_config)
    _validate_kubernetes_restore_env_for_config(target_runtime_config)
    logger.info(
        "Refreshed snapshot restore runtime config",
        extra={
            "dynamo_namespace": getattr(target_runtime_config, "namespace", None),
            "discovery_backend": getattr(
                target_runtime_config, "discovery_backend", None
            ),
            "request_plane": getattr(target_runtime_config, "request_plane", None),
            "event_plane": getattr(target_runtime_config, "event_plane", None),
        },
    )
    return config


def parse_snapshot_restore_runtime_config(argv: list[str] | None) -> object:
    """Parse Dynamo runtime args after restore env has been applied.

    This uses the same ``DynamoRuntimeArgGroup`` env/CLI handling as normal
    backend startup, but avoids reparsing backend engine args or redoing
    backend-specific side effects such as model fetching.
    """

    import argparse

    from dynamo.common.configuration.groups.runtime_args import (
        DynamoRuntimeArgGroup,
        DynamoRuntimeConfig,
    )

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    DynamoRuntimeArgGroup().add_arguments(parser)
    args, _ = parser.parse_known_args(argv)
    config = DynamoRuntimeConfig.from_cli_args(args)
    config.validate()
    return config


def apply_snapshot_restore_env() -> dict[str, str | None]:
    """Apply destination env from the proxy or legacy context to ``os.environ``."""

    proxy_env = _read_restore_proxy_env()
    if proxy_env is not None:
        # Include absent settings so capture-time values are cleared too.
        return _apply_restore_env(
            {name: proxy_env.get(name) for name in _SUPPORTED_RESTORE_ENV_NAMES},
            source="snapshot-restore-proxy",
        )
    control_dir = os.environ.get(SNAPSHOT_CONTROL_DIR_ENV, SNAPSHOT_CONTROL_DIR)
    context_path = Path(control_dir) / SNAPSHOT_RESTORE_CONTEXT_FILE
    if not context_path.is_file():
        raise RuntimeError(f"snapshot restore context file not found: {context_path}")

    source = str(context_path)
    try:
        restore_context = json.loads(context_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"invalid snapshot restore context from {source}: {exc}"
        ) from exc

    if not isinstance(restore_context, dict):
        raise RuntimeError("snapshot restore context requires an object payload")
    env_config = restore_context.get("env")
    if not isinstance(env_config, dict):
        raise RuntimeError("snapshot restore context requires an object env field")
    return _apply_restore_env(env_config, source=source)


def _read_restore_proxy_env() -> dict[str, str] | None:
    """Read destination env from the ancestor ``snapshot-restore-proxy``.

    Snapshot makes the restored root process a child of the proxy, including
    in shared PID namespaces where PID 1 is the Pod's pause process. The worker
    may sit below that root, for example when a shell script launches it.
    """
    proxy_proc = _find_restore_proxy()
    if proxy_proc is None:
        return None
    try:
        environment = (proxy_proc / "environ").read_bytes()
    except PermissionError as exc:
        raise RuntimeError(
            f"Cannot read destination environment from {proxy_proc / 'environ'}: "
            "ptrace-read access to snapshot-restore-proxy is required"
        ) from exc

    destination_env: dict[str, str] = {}
    for entry in environment.split(b"\0"):
        key, _, value = entry.partition(b"=")
        name = os.fsdecode(key)
        if name in _SUPPORTED_RESTORE_ENV_NAMES:
            destination_env[name] = os.fsdecode(value)
    return destination_env


def _find_restore_proxy() -> Path | None:
    """Return the procfs directory of the nearest proxy ancestor, if any."""
    pid = os.getppid()
    visited: set[int] = set()
    # PID 0 means the parent is outside this PID namespace.
    while pid > 0 and pid not in visited:
        visited.add(pid)
        proc = _PROC_ROOT / str(pid)
        try:
            command = (proc / "cmdline").read_bytes()
            if _is_restore_proxy_command(command):
                return proc
            stat = (proc / "stat").read_bytes()
        except FileNotFoundError:
            # No procfs, or the ancestor exited; keep legacy context loading.
            return None
        if pid == 1:
            return None
        # The command name in parentheses may contain spaces; ppid follows it.
        pid = int(stat.rpartition(b")")[2].split()[1])
    return None


def _is_restore_proxy_command(command: bytes) -> bool:
    """Return whether ``command`` is a lone absolute ``snapshot-restore-proxy`` path."""
    if not command.endswith(b"\0") or b"\0" in command[:-1]:
        return False
    proxy_binary = Path(os.fsdecode(command[:-1]))
    return (
        proxy_binary.is_absolute()
        and proxy_binary.name == SNAPSHOT_RESTORE_PROXY_BINARY
    )


def write_snapshot_restore_context(control_dir: str | None = None) -> None:
    """Capture restore-time environment into the snapshot-control volume.

    The restore standby process runs in the new Pod before CRIU restores the old
    process image. Capturing here lets Kubernetes resolve all env sources
    (literal env, Downward API, ConfigMap, and Secret refs) without teaching the
    operator how to copy runtime env values.

    Args:
        control_dir: Optional snapshot-control directory override. Defaults to
            ``DYN_SNAPSHOT_CONTROL_DIR`` or ``/snapshot-control``.
    """

    # Capture only the non-secret env names Dynamo needs after restore. Missing
    # values are written as null so stale snapshot-time env can be cleared.
    context = {
        "env": {
            name: os.environ.get(name) if name in os.environ else None
            for name in sorted(_SUPPORTED_RESTORE_ENV_NAMES)
        },
    }

    # Write atomically into the shared snapshot-control volume before exec'ing
    # the inert standby process that snapshot-agent restores into.
    control_path = Path(
        control_dir or os.environ.get(SNAPSHOT_CONTROL_DIR_ENV, SNAPSHOT_CONTROL_DIR)
    )
    control_path.mkdir(parents=True, exist_ok=True)
    context_file = control_path / SNAPSHOT_RESTORE_CONTEXT_FILE
    tmp_path = context_file.with_name(f".{context_file.name}.tmp")
    tmp_path.write_text(
        json.dumps(context, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(context_file)
    logger.info("Captured snapshot restore context at %s", context_file)


def _validate_kubernetes_restore_env_for_config(config: object) -> None:
    if getattr(config, "discovery_backend", None) == "kubernetes":
        _validate_kubernetes_restore_env()


def _copy_restore_runtime_config(target: object, source: object) -> None:
    for name in _RESTORE_RUNTIME_CONFIG_FIELDS:
        if hasattr(source, name):
            setattr(target, name, getattr(source, name))


def _validate_kubernetes_restore_env() -> None:
    for env_name in KUBERNETES_REQUIRED_ENV_NAMES:
        if not os.environ.get(env_name):
            raise RuntimeError(
                "snapshot restore context requires a non-empty "
                f"{env_name} for kubernetes discovery"
            )


def _apply_restore_env(
    env_config: Mapping[str, object],
    source: str,
) -> dict[str, str | None]:
    applied = []
    cleared = []
    restored_env: dict[str, str | None] = {}
    for env_name, value in env_config.items():
        if env_name not in _SUPPORTED_RESTORE_ENV_NAMES:
            logger.warning("Ignoring unsupported snapshot restore env %s", env_name)
            continue
        if value is None:
            os.environ.pop(env_name, None)
            cleared.append(env_name)
            restored_env[env_name] = None
            continue
        if not isinstance(value, str):
            raise RuntimeError(
                f"snapshot restore runtime env {env_name} must be a string or null"
            )
        os.environ[env_name] = value
        applied.append(env_name)
        restored_env[env_name] = value

    logger.info(
        "Applied snapshot restore context runtime env",
        extra={
            "source": source,
            "applied_env": sorted(applied),
            "cleared_env": sorted(cleared),
        },
    )
    return restored_env


def maybe_run_restore_standby_mode() -> None:
    """Capture restore env, then follow the restored worker in standby mode.

    Snapshot restores the worker as a child of this process, PID 1 of the
    restore container. This process forwards SIGTERM and SIGINT to it, so it
    drains, and exits with its status once it is gone. Snapshot restores a Pod
    once, so a restarted container whose Pod already used its restore starts
    the worker cold instead.
    """

    if os.environ.get(SNAPSHOT_RESTORE_STANDBY_ENV) != "1":
        return

    control_dir = Path(os.environ.get(SNAPSHOT_CONTROL_DIR_ENV, SNAPSHOT_CONTROL_DIR))
    if any(
        (control_dir / name).exists()
        for name in (RESTORE_COMPLETE_FILE, RESTORE_FAILED_FILE)
    ):
        logger.warning("This Pod's restore was already used; starting the worker cold")
        cold_env = {
            name: value
            for name, value in os.environ.items()
            if name not in (SNAPSHOT_RESTORE_STANDBY_ENV, SNAPSHOT_CONTROL_DIR_ENV)
        }
        os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], cold_env)

    write_snapshot_restore_context()
    sys.exit(_follow_restored_worker())


def _follow_restored_worker() -> int:
    """Forward stop signals to the restored worker and wait for it to exit.

    The restored worker is the PID Snapshot writes to the control directory's
    restore-complete file. Any other child, such as an orphan of a
    `kubectl exec`, is reaped and otherwise ignored. When the worker exits,
    the remaining children get SIGTERM and, after a grace period, SIGKILL, so
    the Pod ends with the worker. A worker that exited before the file named
    it ends the standby as soon as the file appears.

    Returns:
        The worker's exit code, 128 + N if signal N killed it, 1 if the
        worker is gone without having been this process's child, or 0 when
        stopped before a worker was restored.
    """
    stopping: int | None = None
    exited: dict[int, int] = {}

    def note(signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = signum

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, note)
    signalled = False
    while True:
        while (reaped := _reap_child()) is not None:
            exited[reaped[0]] = reaped[1]
        worker = _restored_pid()
        if worker is not None and not (_PROC_ROOT / str(worker)).exists():
            _end_children()
            return exited.get(worker, 1)
        if worker is None and stopping is not None:
            return 0
        # A worker without a handler yet would drop the signal; it gets it
        # once it has one.
        # Read once: a second stop may replace it between the check and the kill.
        stop = stopping
        if worker is not None and stop is not None and not signalled:
            if _catches_signal(worker, stop):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(worker, stop)
                signalled = True
        time.sleep(_FOLLOW_INTERVAL_S)


def _restored_pid() -> int | None:
    """The restored worker's PID from restore-complete, once Snapshot wrote it."""
    control_dir = Path(os.environ.get(SNAPSHOT_CONTROL_DIR_ENV, SNAPSHOT_CONTROL_DIR))
    try:
        text = (control_dir / RESTORE_COMPLETE_FILE).read_text()
    except FileNotFoundError:
        return None
    for line in text.splitlines():
        key, _, value = line.strip().partition("=")
        if key == "pid":
            return int(value)
    return None


def _end_children() -> None:
    """SIGTERM the remaining children, then SIGKILL those still alive."""
    for signum in (signal.SIGTERM, signal.SIGKILL):
        for pid in _list_children():
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signum)
        deadline = time.monotonic() + _CHILD_GRACE_S
        while _list_children() and time.monotonic() < deadline:
            while _reap_child() is not None:
                pass
            time.sleep(_FOLLOW_INTERVAL_S / 10)
    while _reap_child() is not None:
        pass


def _reap_child() -> tuple[int, int] | None:
    """Reap one exited child and return its PID and exit code, if any exited."""
    try:
        pid, status = os.waitpid(-1, os.WNOHANG)
    except ChildProcessError:
        return None
    if pid == 0:
        return None
    code = os.waitstatus_to_exitcode(status)
    return pid, code if code >= 0 else 128 - code


def _list_children() -> list[int]:
    """Return the PIDs of this process's live children."""
    children = []
    for proc in _PROC_ROOT.iterdir():
        if not proc.name.isdigit():
            continue
        try:
            stat = (proc / "stat").read_bytes()
        except (FileNotFoundError, ProcessLookupError):
            continue
        # The command name in parentheses may contain spaces; ppid follows it.
        if int(stat.rpartition(b")")[2].split()[1]) == os.getpid():
            children.append(int(proc.name))
    return children


def _catches_signal(pid: int, signum: int) -> bool:
    """Return whether process ``pid`` has a handler installed for ``signum``."""
    try:
        status = (_PROC_ROOT / str(pid) / "status").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    for line in status.splitlines():
        if line.startswith("SigCgt:"):
            return bool(int(line.split()[1], 16) >> (signum - 1) & 1)
    return False
