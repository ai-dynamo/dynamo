# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shlex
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
        ("local_mistral", True),
        ("local_mistral_auto", True),
        ("override_qwen", True),
        ("remote_qwen", True),
        ("remote_mistral", True),
    ],
)
@pytest.mark.parametrize(
    "script",
    [
        "agg_multimodal_router.sh",
        "agg_multimodal_router_chat_processor.sh",
        "xpu/agg_multimodal_router_xpu.sh",
        "xpu/agg_multimodal_router_chat_processor_xpu.sh",
        "agg_multimodal.sh",
        "xpu/agg_multimodal_xpu.sh",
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
    extra_args = ["--hf-token"]
    if model_kind != "remote_glm":
        checkpoint = tmp_path / (
            "current"
            if model_kind.endswith("glm")
            else "glm-5.3-flash-comparison/Qwen3-VL"
        )
        checkpoint.mkdir(parents=True)
        if "mistral" in model_kind:
            (checkpoint / "params.json").write_text("{}")
            if model_kind == "local_mistral":
                extra_args.extend(["--config_format", "mistral"])
        else:
            (checkpoint / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": [
                            "Glm5NextForConditionalGeneration"
                            if model_kind.endswith("glm")
                            or model_kind == "override_qwen"
                            else "Qwen3VLForConditionalGeneration"
                        ]
                    }
                )
            )
        model = str(checkpoint)
        if model_kind == "override_qwen":
            override = tmp_path / "selected-config.json"
            override.write_text('{"model_type": "qwen3_vl"}')
            extra_args.extend(["--hf_config_path", str(override)])
        if model_kind in ("remote_qwen", "remote_mistral"):
            hub = tmp_path / "huggingface_hub"
            hub.mkdir()
            (hub / "__init__.py").write_text(
                "from .errors import LocalEntryNotFoundError\n"
                "def hf_hub_download(repo_id, filename, revision, token):\n"
                "    assert repo_id == 'private/Qwen' and token == 'test-token'\n"
                + (
                    "    if filename == 'config.json':\n"
                    "        raise LocalEntryNotFoundError('not cached')\n"
                    "    assert filename == 'params.json'\n"
                    f"    return {str(checkpoint / 'params.json')!r}\n"
                    if model_kind == "remote_mistral"
                    else f"    return {str(checkpoint / 'config.json')!r}\n"
                )
            )
            (hub / "errors.py").write_text(
                "class EntryNotFoundError(Exception): pass\n"
                "class LocalEntryNotFoundError(Exception): pass\n"
            )
            model = "private/Qwen"
            extra_args = ["--hf_token", "test-token"]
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
    python = tmp_path / "python"
    python.write_text(
        "#!/bin/bash\n"
        'if [[ "$2" == "dynamo.vllm._compat" ]]; then\n'
        f'    exec {shlex.quote(sys.executable)} "$@"\n'
        "fi\n"
        "echo 'compatible preflight reached process startup' >&2\n"
        "exit 1\n"
    )
    python.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "PYTHONPATH": f"{tmp_path}:{root / 'components/src'}",
        "VLLM_EXTRA_ARGS": "",
        # Compatible builds stop at the existing port guard, before spawning.
        "DYN_MANAGED_PORTS": "1",
        "DYN_SYSTEM_PORT1": "",
        "NUM_WORKERS": "1",
    }
    launcher = root / "examples/backends/vllm/launch" / script
    result = subprocess.run(
        ["bash", str(launcher), "--model", model, *extra_args],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        start_new_session=True,
        check=False,
    )
    assert result.returncode != 0
    assert "launching vLLM worker" not in result.stdout
    if rust_only and model_kind.endswith("glm"):
        assert "GLM-5.3-Flash images are not supported" in result.stderr
        assert "DYN_SYSTEM_PORT1" not in result.stderr
    else:
        assert "GLM-5.3-Flash images are not supported" not in result.stderr
        expected = (
            "Missing or invalid managed port DYN_SYSTEM_PORT1"
            if "router" in script
            else "compatible preflight reached process startup"
        )
        assert expected in result.stderr
