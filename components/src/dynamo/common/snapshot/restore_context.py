# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Restore-time environment and configuration helpers for Dynamo snapshot."""

import logging
import os
from inspect import isawaitable
from pathlib import Path
from typing import Awaitable, Callable, TypeVar

from dynamo.common.snapshot.constants import (
    KUBERNETES_OPTIONAL_ENV_NAMES,
    KUBERNETES_REQUIRED_ENV_NAMES,
    RESTORE_RUNTIME_ENV_NAMES,
    SNAPSHOT_CONTROL_DIR,
    SNAPSHOT_CONTROL_DIR_ENV,
    SNAPSHOT_REFRESH_ENVIRONMENT_FILE,
    SNAPSHOT_RESTORE_STANDBY_ENV,
)

logger = logging.getLogger(__name__)
ConfigT = TypeVar("ConfigT")

_RESTORE_RUNTIME_CONFIG_FIELDS = (
    "namespace",
    "discovery_backend",
    "request_plane",
    "response_plane",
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

    Read the restore Pod's env that Snapshot publishes. Apply that env first
    and then re-run the runtime parser so fields derived from env (namespace,
    discovery backend, request plane, response plane, event plane, etc.) follow
    the same CLI/env precedence as a cold start. This avoids brittle ad hoc
    patches to an already-parsed config object.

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
        "Refreshed snapshot restore runtime config: dynamo_namespace=%s "
        "discovery_backend=%s request_plane=%s response_plane=%s event_plane=%s",
        getattr(target_runtime_config, "namespace", None),
        getattr(target_runtime_config, "discovery_backend", None),
        getattr(target_runtime_config, "request_plane", None),
        getattr(target_runtime_config, "response_plane", None),
        getattr(target_runtime_config, "event_plane", None),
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
    """Apply the restore Pod's env that Snapshot publishes to ``os.environ``.

    A restored process keeps the source Pod's env. Before it restores, the
    Snapshot agent writes the restore container's env to
    ``refresh-environment`` in the control directory, in the format of
    ``/proc/<pid>/environ``.
    """

    control_dir = (
        os.environ.get("SNAPSHOT_CONTROL_DIR")
        or os.environ.get(SNAPSHOT_CONTROL_DIR_ENV)
        or SNAPSHOT_CONTROL_DIR
    )
    environment_path = Path(control_dir) / SNAPSHOT_REFRESH_ENVIRONMENT_FILE
    try:
        environment = environment_path.read_bytes()
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"snapshot restore environment not found: {environment_path}"
        ) from exc

    # Clear capture-time values for settings absent from the restore Pod.
    restored_env: dict[str, str | None] = dict.fromkeys(
        sorted(_SUPPORTED_RESTORE_ENV_NAMES)
    )
    for entry in environment.split(b"\0"):
        key, separator, raw_value = entry.partition(b"=")
        name = os.fsdecode(key)
        if separator and name in restored_env:
            restored_env[name] = os.fsdecode(raw_value)

    applied: list[str] = []
    cleared: list[str] = []
    for name, value in restored_env.items():
        if value is None:
            os.environ.pop(name, None)
            cleared.append(name)
        else:
            os.environ[name] = value
            applied.append(name)
    logger.info(
        "Applied snapshot restore environment",
        extra={
            "source": str(environment_path),
            "applied_env": applied,
            "cleared_env": cleared,
        },
    )
    return restored_env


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


def maybe_run_restore_standby_mode() -> None:
    """Sleep when restore standby mode is enabled.

    Nodes without the Snapshot restore proxy run the restore container's own
    command, which must stay inert while the agent restores beside it.
    """

    if os.environ.get(SNAPSHOT_RESTORE_STANDBY_ENV) != "1":
        return

    os.execvp("sleep", ["sleep", "infinity"])
