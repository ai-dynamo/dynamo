# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check GLM launcher compatibility before any worker can start."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.multimodal,
    pytest.mark.timeout(30),
]


@pytest.mark.parametrize("rust_only", [True, False])
def test_glm_launcher_checks_processor_before_workers(tmp_path, rust_only):
    package = tmp_path
    for name in ("vllm", "models", "glm5next", "common"):
        package /= name
        package.mkdir()
        (package / "__init__.py").write_text("")
    (package / "multimodal.py").write_text(
        "class Glm5NextProfilingProcessor: pass\n" if rust_only else ""
    )
    (tmp_path / "python").symlink_to(sys.executable)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "PYTHONPATH": str(tmp_path),
        # Compatible builds stop at the existing port guard, before spawning.
        "DYN_MANAGED_PORTS": "1",
        "DYN_SYSTEM_PORT1": "",
        "NUM_WORKERS": "1",
    }
    launcher = (
        Path(__file__).parents[2]
        / "examples/backends/vllm/launch/agg_multimodal_router.sh"
    )
    result = subprocess.run(
        ["bash", str(launcher), "--model", "zai-org/GLM-5.3-Flash"],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        start_new_session=True,
        check=False,
    )
    assert result.returncode != 0
    assert "launching vLLM worker" not in result.stdout
    if rust_only:
        assert "GLM-5.3-Flash images are not supported" in result.stderr
        assert "DYN_SYSTEM_PORT1" not in result.stderr
    else:
        assert "GLM-5.3-Flash images are not supported" not in result.stderr
        assert "Missing or invalid managed port DYN_SYSTEM_PORT1" in result.stderr
