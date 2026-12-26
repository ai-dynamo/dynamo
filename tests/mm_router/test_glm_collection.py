# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.integration,
    pytest.mark.vllm,
    pytest.mark.multimodal,
    pytest.mark.timeout(60),
]


def test_sglang_wide_pad_skips_before_checkpoint_and_discovery(tmp_path):
    suite = tmp_path / "test_router_rust_mm_glm5_next_e2e.py"
    suite.write_text(
        """import pytest

pytestmark = [pytest.mark.sglang, pytest.mark.model("unused-glm-checkpoint")]

@pytest.fixture
def glm_model_path():
    pytest.fail("checkpoint fixture ran")

@pytest.fixture
def mm_runtime_services():
    pytest.fail("discovery fixture ran")

def test_image(glm_model_path, mm_runtime_services, predownload_models):
    pytest.fail("image test ran")
"""
    )
    bootstrap = """import importlib.machinery
import sys
import types

import pytest

sglang = types.ModuleType("sglang")
sglang.__spec__ = importlib.machinery.ModuleSpec("sglang", loader=None, is_package=True)
sys.modules["sglang"] = sglang
compat = types.ModuleType("dynamo.sglang._compat")
compat.sglang_has_wide_mm_pad_values = lambda: True
sys.modules["dynamo.sglang._compat"] = compat
raise SystemExit(pytest.main(sys.argv[1:]))
"""
    root = Path(__file__).parents[2]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            bootstrap,
            str(suite),
            "-p",
            "tests.conftest",
            "-c",
            str(root / "pyproject.toml"),
            "-o",
            f"cache_dir={tmp_path / '.pytest_cache'}",
            "-m",
            "sglang",
            "-rs",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": f"{root}:{root / 'components/src'}",
            "PYTEST_ADDOPTS": "",
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 skipped" in result.stdout
    assert "exact SGLang image routing needs #17082" in result.stdout
    assert "fixture ran" not in result.stdout
