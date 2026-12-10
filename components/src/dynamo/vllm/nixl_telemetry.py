# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep NIXL transfer telemetry available in every vLLM process.

vLLM asks NIXL for each finished transfer's telemetry and fails the transfer
when the agent has none. Two NIXL settings leave an agent without telemetry,
and this module rewrites both before vLLM builds its agents:

* A false ``NIXL_TELEMETRY_ENABLE``: NIXL 1.4 and later treat it as a veto of
  the capture vLLM asks for.
* The ``prometheus`` exporter in a worker with more than one rank: each rank
  builds its own agent and binds the same port, and NIXL 1.5 runs every rank
  that loses the bind without telemetry.
"""

import logging
import os
import re
import stat
import tempfile
from importlib.metadata import PackageNotFoundError, version

from dynamo.common.utils.nixl_telemetry import (
    NIXL_TELEMETRY_EXPORTER_ENV,
    NIXL_TELEMETRY_MULTIPROC_DIR_ENV,
    PROMETHEUS_EXPORTER,
    PROMETHEUS_MP_EXPORTER,
    nixl_prometheus_base_port,
)

logger = logging.getLogger(__name__)

# NIXL compares these case-insensitively and does not trim whitespace.
_FALSE = frozenset({"n", "0", "no", "off", "false", "disable"})

# Plugin name. A set exporter is read before NIXL_TELEMETRY_DIR or a config file.
_NOP_EXPORTER = "NOP"

# First NIXL release that ships the prometheus_mp exporter.
_MIN_PROMETHEUS_MP_NIXL = (1, 5)


def allow_nixl_telemetry_capture() -> bool:
    """Make the NIXL environment give every vLLM agent a telemetry sink.

    A false NIXL_TELEMETRY_ENABLE is replaced with capture-only collection.
    NIXL 1.4 treats a set false value as a veto of capture_telemetry=True,
    so that value is removed. The exporter is pinned to NOP so 1.4 does not
    fall through to NIXL_TELEMETRY_DIR or a config file. Enable is left
    unset: NIXL 1.3.2 has no NOP plugin and loads an exporter only when
    enable is true.

    Otherwise, the prometheus exporter is replaced with prometheus_mp, which
    serves every rank on the one port; see _share_prometheus_port.

    Returns True when the environment was changed.

    Registered as a vLLM general plugin so Ray model actors apply this policy
    locally, before worker initialization. Driver environment deletions do not
    propagate to actors, and Ray preserves their existing exporter settings.
    vLLM calls the plugin without catching its errors, so it must not raise.
    """
    enable = os.environ.get("NIXL_TELEMETRY_ENABLE")
    if enable is None or enable.lower() not in _FALSE:
        return _share_prometheus_port()

    os.environ.pop("NIXL_TELEMETRY_ENABLE", None)
    os.environ["NIXL_TELEMETRY_EXPORTER"] = _NOP_EXPORTER
    os.environ.pop("NIXL_TELEMETRY_DIR", None)
    logger.info("Pinned NIXL telemetry to the NOP exporter")
    return True


def _share_prometheus_port() -> bool:
    """Serve every rank's NIXL metrics on the one configured Prometheus port.

    With the prometheus exporter, each rank's NIXL agent binds
    NIXL_TELEMETRY_PROMETHEUS_PORT itself. The first rank gets the port, and
    NIXL runs every other rank without telemetry, so vLLM fails all of their
    transfers. prometheus_mp lets one rank bind the port and serve the
    metrics every rank writes to a shared directory; a rank that cannot bind
    still keeps its telemetry.

    Applies when the exporter is prometheus and NIXL builds it: enable is true,
    or unset, because vLLM asks for capture in its agent config. All ranks must
    share NIXL_TELEMETRY_MULTIPROC_DIR. Ray actors do not inherit the driver's
    environment changes, so when the directory is unset each process derives
    the same one from the user and port. Returns True when the environment
    was changed.
    """
    try:
        port = nixl_prometheus_base_port(
            exporters=(PROMETHEUS_EXPORTER, PROMETHEUS_MP_EXPORTER),
            capture_requested=True,
        )
    except ValueError:
        # NIXL reports a malformed value when it builds the agent. Port 0 gives
        # each rank its own ephemeral port, so the ranks do not collide.
        return False
    if port is None:
        return False

    switching = os.environ[NIXL_TELEMETRY_EXPORTER_ENV] == PROMETHEUS_EXPORTER
    if switching and not _nixl_ships_prometheus_mp():
        return False

    changed = False
    if NIXL_TELEMETRY_MULTIPROC_DIR_ENV not in os.environ:
        directory = _shared_multiproc_dir(port)
        if directory is None:
            return False
        os.environ[NIXL_TELEMETRY_MULTIPROC_DIR_ENV] = directory
        changed = True
    if switching:
        os.environ[NIXL_TELEMETRY_EXPORTER_ENV] = PROMETHEUS_MP_EXPORTER
        logger.info(
            "Switched the NIXL telemetry exporter to %s so all ranks share port %d",
            PROMETHEUS_MP_EXPORTER,
            port,
        )
        changed = True
    return changed


def _nixl_ships_prometheus_mp() -> bool:
    """Whether the NIXL package vLLM imports is 1.5.0 or later."""
    try:
        installed = version("nixl")
    except PackageNotFoundError:
        return False
    match = re.match(r"(\d+)\.(\d+)", installed)
    return match is not None and (
        (int(match[1]), int(match[2])) >= _MIN_PROMETHEUS_MP_NIXL
    )


def _shared_multiproc_dir(port: int) -> str | None:
    """Return a private directory that every rank on this host derives alike.

    The name holds the user and port, so ranks of one worker meet in it and
    workers on other ports stay apart. If the directory is not this user's
    own, a private directory for this process alone is used: its metrics may
    then go unserved, but its transfers do not fail.
    """
    uid = os.getuid()
    path = os.path.join(tempfile.gettempdir(), f"nixl-telemetry-{uid}-{port}")
    try:
        os.makedirs(path, mode=0o700, exist_ok=True)
        info = os.lstat(path)
    except OSError:
        info = None
    if (
        info is not None
        and stat.S_ISDIR(info.st_mode)
        and info.st_uid == uid
        and not info.st_mode & 0o077
    ):
        return path

    try:
        fallback = tempfile.mkdtemp(prefix="nixl-telemetry-")
    except OSError as exc:
        logger.warning(
            "Kept the NIXL %s exporter: no directory for %s is usable (%s)",
            PROMETHEUS_EXPORTER,
            NIXL_TELEMETRY_MULTIPROC_DIR_ENV,
            exc,
        )
        return None
    logger.warning(
        "%s is not a private directory owned by this user. Using %s, so this "
        "process's NIXL metrics are not served with the other ranks'.",
        path,
        fallback,
    )
    return fallback
