# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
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


@pytest.mark.parametrize(
    "model_kind,rust_only",
    [
        ("remote_glm", True),
        ("remote_glm", False),
        ("local_glm", True),
        ("local_glm", False),
        ("local_qwen", True),
        ("ngc_glm", True),
        ("ngc_glm", False),
        ("ngc_qwen", True),
    ],
)
@pytest.mark.parametrize(
    "script",
    [
        "agg_multimodal_router.sh",
        "agg_multimodal_router_chat_processor.sh",
        "xpu/agg_multimodal_router_xpu.sh",
        "xpu/agg_multimodal_router_chat_processor_xpu.sh",
    ],
)
def test_glm_launcher_checks_processor_before_workers(
    tmp_path, rust_only, model_kind, script
):
    package = tmp_path
    for name in ("vllm", "models", "glm5next", "common"):
        package /= name
        package.mkdir()
        (package / "__init__.py").write_text("")
    (package / "multimodal.py").write_text(
        "class Glm5NextProfilingProcessor: pass\n" if rust_only else ""
    )
    model = "zai-org/GLM-5.3-Flash"
    if model_kind != "remote_glm":
        checkpoint = tmp_path / (
            "current"
            if model_kind.endswith("glm")
            else "glm-5.3-flash-comparison/Qwen3-VL"
        )
        checkpoint.mkdir(parents=True)
        (checkpoint / "config.json").write_text(
            json.dumps(
                {
                    "architectures": [
                        "Glm5NextForConditionalGeneration"
                        if model_kind.endswith("glm")
                        else "Qwen3VLForConditionalGeneration"
                    ]
                }
            )
        )
        model = str(checkpoint)
        if model_kind.startswith("ngc_"):
            common = tmp_path / "dynamo/common"
            common.mkdir(parents=True)
            (common / "__init__.py").write_text("")
            (common / "model_fetch.py").write_text(
                "async def fetch_model(remote_name, ignore_weights=False):\n"
                "    assert remote_name.startswith('ngc://') and ignore_weights\n"
                f"    return {str(checkpoint)!r}\n"
            )
            model = "ngc://example/team/model:1"
    root = Path(__file__).parents[2]
    (tmp_path / "python").symlink_to(sys.executable)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "PYTHONPATH": f"{tmp_path}:{root / 'components/src'}",
        # Compatible builds stop at the existing port guard, before spawning.
        "DYN_MANAGED_PORTS": "1",
        "DYN_SYSTEM_PORT1": "",
        "NUM_WORKERS": "1",
    }
    launcher = root / "examples/backends/vllm/launch" / script
    result = subprocess.run(
        ["bash", str(launcher), "--model", model, "--hf-token"],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        start_new_session=True,
        check=False,
    )
    assert result.returncode != 0
    assert "launching vLLM worker" not in result.stdout
    if rust_only and not model_kind.endswith("qwen"):
        assert "GLM-5.3-Flash images are not supported" in result.stderr
        assert "DYN_SYSTEM_PORT1" not in result.stderr
    else:
        assert "GLM-5.3-Flash images are not supported" not in result.stderr
        assert "Missing or invalid managed port DYN_SYSTEM_PORT1" in result.stderr
