# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Temporary launcher regressions requested in PR #21058; remove after CI."""

import os
import subprocess
from pathlib import Path

import pytest

from tests.utils.managed_process import ManagedProcess

pytestmark = [
    pytest.mark.sglang,
    pytest.mark.core,
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.integration,
    pytest.mark.timeout(30),
]


@pytest.mark.parametrize("num_system_ports", [4], indirect=True)
@pytest.mark.parametrize(
    "launcher,options,devices,expected",
    [
        ("disagg.sh", [], "1,0", ["1", "0"]),
        ("agg_router.sh", [], "1,0", ["1", "0"]),
        ("disagg.sh", [], None, ["0", "1"]),
        ("agg_router.sh", [], None, ["0", "1"]),
        ("disagg_router.sh", [], "3,2,1,0", ["3", "2", "0", "1"]),
        ("disagg_router.sh", [], None, ["0", "1", "3", "2"]),
        ("agg_multimodal_router.sh", [], "2,3", ["2", "3"]),
        ("agg_multimodal_router.sh", [], None, ["0", "1"]),
        ("agg_multimodal_router.sh", ["--single-gpu"], "2,3", ["2", "2"]),
        ("agg_multimodal_router.sh", [], "2", None),
        ("disagg.sh", [], "", None),
        ("agg_router.sh", [], "", None),
        ("disagg_router.sh", [], "", None),
        ("_test_agg.sh", [], "2,3", ["2", "3"]),
        ("_test_agg.sh", [], None, ["0", "1"]),
        ("multimodal_epd.sh", [], "2,3", ["2", "3"]),
        ("multimodal_epd.sh", [], None, ["0", "1"]),
        ("multimodal_disagg.sh", [], "2,3,4", ["2", "3", "4"]),
        ("multimodal_disagg.sh", [], None, ["0", "1", "2"]),
    ],
)
def test_sglang_launchers_keep_assigned_gpus(
    tmp_path, dynamo_dynamic_ports, launcher, options, devices, expected
):
    ports = dynamo_dynamic_ports.system_ports
    recorder = tmp_path / "python3"
    recorder.write_text(
        """#!/bin/bash
if [[ "$*" == *dynamo.sglang* ]]; then
    record="$RECORDS/worker-${DYN_SYSTEM_PORT:-$DYN_SYSTEM_PORT3}"
    printf '%s\\n' "$CUDA_VISIBLE_DEVICES" > "$record.tmp"
    mv "$record.tmp" "$record"
fi
exec tail -f "$RECORDS/keepalive"
"""
    )
    recorder.chmod(0o755)
    (tmp_path / "python").symlink_to(recorder)
    curl = tmp_path / "curl"
    curl.write_text(
        """#!/bin/bash
if [[ "$*" == *POST* ]]; then printf '200'; else printf '{"status":"ready"}'; fi
"""
    )
    curl.chmod(0o755)
    (tmp_path / "keepalive").touch()
    env = {
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "RECORDS": str(tmp_path),
        "DYN_LAUNCH_WAIT_ALL": "1",
        "DYN_HTTP_PORT": str(dynamo_dynamic_ports.frontend_port),
        "DYN_SYSTEM_PORT_WORKER1": str(ports[0]),
        "DYN_SYSTEM_PORT_WORKER2": str(ports[1]),
    }
    env.update({f"DYN_SYSTEM_PORT{i}": str(port) for i, port in enumerate(ports, 1)})
    if devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = devices
    script = (
        Path(__file__).resolve().parents[2]
        / "examples/backends/sglang/launch"
        / launcher
    )
    if expected is None:
        result = subprocess.run(
            ["bash", str(script), *options],
            env=env,
            capture_output=True,
            text=True,
            start_new_session=True,
            timeout=20,
        )
        assert result.returncode != 0
        missing_index = 0 if devices == "" else 1
        assert (
            f"CUDA_VISIBLE_DEVICES must name a GPU at index {missing_index}"
            in result.stderr
        )
        assert not list(tmp_path.glob("worker-*"))
    else:
        records = [tmp_path / f"worker-{port}" for port in ports[: len(expected)]]
        with ManagedProcess(
            command=["bash", str(script), *options],
            env=env,
            health_check_funcs=[lambda: all(record.is_file() for record in records)],
            timeout=15,
            log_dir=str(tmp_path),
            terminate_all_matching_process_names=False,
        ):
            assert [record.read_text().strip() for record in records] == expected
