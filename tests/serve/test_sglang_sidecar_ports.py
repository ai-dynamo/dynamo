# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.pre_merge, pytest.mark.gpu_0]
LAUNCH = Path(__file__).resolve().parents[2] / "lib/sidecar/sglang/launch"


def _launch(tmp_path, script, options, ports):
    # Record every child, including the frontend. No process binds a port.
    recorder = tmp_path / "python3"
    recorder.write_text('#!/bin/sh\necho "$*" >> "$RECORD"\n')
    recorder.chmod(0o755)
    record = tmp_path / "calls"
    result = subprocess.run(
        ["bash", str(LAUNCH / script), *options],
        env={
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "SGLANG_PYTHON": str(recorder),
            "DYNAMO_SIDECAR_BIN": str(recorder),
            "DYN_LAUNCH_WAIT_ALL": "1",
            "RECORD": str(record),
            **ports,
        },
        capture_output=True,
        text=True,
        start_new_session=True,
        timeout=10,
    )
    return result, record


@pytest.mark.parametrize(
    ("script", "options", "ports", "details"),
    [
        (
            "disagg.sh",
            ["--attn-dp-size", "2"],
            {"SGLANG_DECODE_HTTP_PORT": "30011"},
            ("SGLANG_PREFILL_GRPC_PORT", "SGLANG_DECODE_HTTP_PORT", "30011"),
        ),
        (
            "agg_kv_router.sh",
            ["--dp-size=2"],
            {"DYN_ENGINE_GRPC_PORT2": "29999"},
            ("SGLANG_WORKER1_HTTP_PORT", "SGLANG_WORKER2_GRPC_PORT", "30000"),
        ),
        (
            "disagg_kv_router.sh",
            [],
            {"DYN_ENGINE_HTTP_PORT4": "30020"},
            ("SGLANG_PREFILL2_HTTP_PORT", "SGLANG_DECODE2_HTTP_PORT", "30020"),
        ),
        (
            "disagg.sh",
            ["--attn-dp-size=2"],
            {"SGLANG_PREFILL_GRPC_PORT": "30001"},
            ("30000", "30001", "at least 2 apart"),
        ),
        (
            "disagg.sh",
            ["--attn-dp-size=2"],
            {"SGLANG_DECODE_GRPC_PORT": "65535"},
            ("SGLANG_DECODE_GRPC_PORT", "65536"),
        ),
    ],
)
def test_invalid_listener_ports_rejected_before_launch(
    tmp_path, script, options, ports, details
):
    result, record = _launch(tmp_path, script, options, ports)
    assert result.returncode != 0
    assert not record.exists()
    for detail in details:
        assert detail in result.stderr


def test_adjacent_listener_ranges_are_allowed(tmp_path):
    result, record = _launch(
        tmp_path,
        "disagg.sh",
        ["--attn-dp-size=2"],
        {"SGLANG_DECODE_HTTP_PORT": "30012", "SGLANG_DECODE_GRPC_PORT": "65534"},
    )
    assert result.returncode == 0, result.stderr
    engines = [
        line
        for line in record.read_text().splitlines()
        if "sglang.launch_server" in line
    ]
    assert len(engines) == 2
    assert any("--port 30012 " in line for line in engines)
