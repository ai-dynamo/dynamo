# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Module-scoped guard: GMS tests must not leak GPU memory on any device.

GMSServer hosts the RPC server in a subprocess so CUDA state dies with it.
If that ever regresses, this fixture catches it at the module boundary with
a clear message instead of leaving it as a mystery OOM downstream.

The guard compares per-GPU memory.used at module end with the reading at
module start, so memory already on the card when the module starts (for
example a CUDA context from an earlier test in the same sequential pytest
process) is reported but not counted against GMS.
"""

from __future__ import annotations

import logging
import os
import subprocess

import pytest

logger = logging.getLogger(__name__)

# Per-GPU threshold on growth over the module: absorbs small driver residue,
# catches any real leak (the bug behind the subprocess refactor was ~2.4 GiB).
_LEAK_THRESHOLD_MIB = 100


def _nvidia_smi(query: str) -> str | None:
    try:
        return subprocess.check_output(
            ["nvidia-smi", query, "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        return None


def _memory_used_mib() -> list[int] | None:
    out = _nvidia_smi("--query-gpu=memory.used")
    if out is None:
        return None
    try:
        return [int(line) for line in out.splitlines()]
    except ValueError:
        return None


def _compute_apps() -> str:
    # pid, process_name, used_memory (MiB) for every process holding a context.
    out = _nvidia_smi("--query-compute-apps=pid,process_name,used_memory")
    if out is None:
        return "unavailable (nvidia-smi query failed)"
    return out or "none"


@pytest.fixture(scope="module", autouse=True)
def _assert_no_gpu_memory_leak():
    # The restored-engine probe attaches to a GMS server owned by the external
    # CUDA/CRIU controller. That server intentionally remains alive until the
    # probe exits and the controller can finish its own validation and cleanup.
    if os.environ.get("DYN_GMS_EXTERNAL_SERVER") == "1":
        yield
        return

    before_mib = _memory_used_mib()
    if before_mib is not None and any(mib >= _LEAK_THRESHOLD_MIB for mib in before_mib):
        logger.warning(
            "GPU memory already in use before the GMS module (MiB): %s; "
            "compute apps: %s",
            before_mib,
            _compute_apps(),
        )

    yield

    after_mib = _memory_used_mib()
    if before_mib is None and after_mib is None:
        return  # No GPU or unparseable output — skip the check.
    if before_mib is None or after_mib is None:
        logger.warning(
            "Skipping GPU leak check, a memory.used reading failed: "
            "pre-module %s, post-module %s",
            before_mib,
            after_mib,
        )
        return

    # Surfaced live in CI via pyproject.toml's `log_cli_level = "INFO"` so we
    # can confirm the guard is firing with expected values. Safe to leave in —
    # one line per module, useful forensics if a later test ever OOMs.
    logger.info(
        "memory.used per GPU (MiB): pre-module %s, post-module %s",
        before_mib,
        after_mib,
    )

    assert len(before_mib) == len(after_mib), (
        f"GPU count changed during the GMS module: "
        f"pre-module {before_mib}, post-module {after_mib}"
    )
    leakers = [
        (gpu_id, after - before)
        for gpu_id, (before, after) in enumerate(zip(before_mib, after_mib))
        if after - before >= _LEAK_THRESHOLD_MIB
    ]
    apps = None
    if leakers or any(mib >= _LEAK_THRESHOLD_MIB for mib in after_mib):
        apps = _compute_apps()
        logger.warning("compute apps after the GMS module: %s", apps)
    assert not leakers, (
        f"GMS tests left memory pinned on GPU(s): {leakers} "
        f"(growth over the module, threshold {_LEAK_THRESHOLD_MIB} MiB per "
        f"device; pre-module {before_mib}, post-module {after_mib}). "
        f"Compute apps (pid, name, MiB): {apps}"
    )
