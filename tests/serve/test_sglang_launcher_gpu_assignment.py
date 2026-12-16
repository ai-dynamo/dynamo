# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Temporary launcher regression requested in PR #21058; remove after CI."""

import os
import subprocess
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.sglang,
    pytest.mark.core,
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.timeout(30),
]


@pytest.mark.parametrize("launcher", ["disagg.sh", "agg_router.sh"])
@pytest.mark.parametrize("devices,expected", [("1,0", ["1", "0"]), (None, ["0", "1"])])
def test_sglang_launchers_keep_assigned_gpus(tmp_path, launcher, devices, expected):
    recorder = tmp_path / "python3"
    recorder.write_text(
        """#!/bin/bash
if [[ "$*" == *dynamo.sglang* ]]; then
    printf '%s\\n' "$CUDA_VISIBLE_DEVICES" > "$RECORDS/$OTEL_SERVICE_NAME"
fi
"""
    )
    recorder.chmod(0o755)
    env = {
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "RECORDS": str(tmp_path),
        "DYN_LAUNCH_WAIT_ALL": "1",
    }
    if devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = devices
    script = (
        Path(__file__).resolve().parents[2]
        / "examples/backends/sglang/launch"
        / launcher
    )
    result = subprocess.run(
        ["bash", str(script)],
        env=env,
        capture_output=True,
        text=True,
        start_new_session=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    roles = (
        ["dynamo-worker-prefill", "dynamo-worker-decode"]
        if launcher == "disagg.sh"
        else ["dynamo-worker-1", "dynamo-worker-2"]
    )
    assert [(tmp_path / role).read_text().strip() for role in roles] == expected
