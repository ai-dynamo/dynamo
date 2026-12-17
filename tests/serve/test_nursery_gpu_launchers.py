# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Temporary reviewer-requested launcher checks; remove after remote CI passes."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.unit,
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.timeout(30),
]
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def launcher_env(tmp_path):
    recorder = tmp_path / "python3"
    recorder.write_text(
        f"#!{sys.executable}\n"
        """import json, os, sys
from pathlib import Path
args = sys.argv[1:]
records = Path(os.environ["RECORDS"])
if args == ["-"]:
    sys.stdin.read()
    Path(os.environ["EMBEDDINGS_FILE"]).touch()
    role = "phase1"
elif "--disaggregation-mode" in args:
    role = args[args.index("--disaggregation-mode") + 1]
elif "sglang.launch_server" in args:
    role = "engine"
else:
    role = "frontend" if "dynamo.frontend" in args else "sidecar"
(records / (role + ".json")).write_text(json.dumps(os.environ.get("CUDA_VISIBLE_DEVICES")))
"""
    )
    recorder.chmod(0o755)
    records = tmp_path / "records"
    records.mkdir()
    return {
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "RECORDS": str(records),
        "DYNAMO_HOME": str(ROOT),
        "SGLANG_PYTHON": str(recorder),
        "DYNAMO_SIDECAR_BIN": str(recorder),
        "DYN_LAUNCH_WAIT_ALL": "1",
        "EMBEDDINGS_FILE": str(tmp_path / "embeddings.safetensors"),
    }


@pytest.mark.sglang
@pytest.mark.parametrize("mask", [None, "", "4,7"])
def test_dep_launcher_keeps_unset_and_empty_assignments_distinct(launcher_env, mask):
    if mask is not None:
        launcher_env["CUDA_VISIBLE_DEVICES"] = mask
    result = subprocess.run(
        ["bash", str(ROOT / "lib/sidecar/sglang/launch/dep_kv_router.sh")],
        env=launcher_env,
        capture_output=True,
        text=True,
        start_new_session=True,
        timeout=20,
    )
    records = Path(launcher_env["RECORDS"])
    if mask == "":
        assert result.returncode != 0
        assert "CUDA_VISIBLE_DEVICES must name a visible GPU" in result.stderr
        assert not list(records.iterdir())
    else:
        assert result.returncode == 0, result.stderr
        assert json.loads((records / "engine.json").read_text()) == (mask or "0,1")


@pytest.mark.trtllm
def test_llava_setup_and_encode_worker_use_the_same_assigned_gpu(launcher_env):
    launcher_env["CUDA_VISIBLE_DEVICES"] = "2,3"
    result = subprocess.run(
        ["bash", str(ROOT / "tests/serve/launch/agg_raw_embeddings_llava.sh")],
        env=launcher_env,
        capture_output=True,
        text=True,
        start_new_session=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    records = Path(launcher_env["RECORDS"])
    assert json.loads((records / "phase1.json").read_text()) == "2"
    assert json.loads((records / "encode.json").read_text()) == "2"
    assert json.loads((records / "pd.json").read_text()) == "3"
    assert "Phase 1 GPU: CUDA_VISIBLE_DEVICES=2" in result.stdout
