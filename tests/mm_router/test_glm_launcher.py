# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from dynamo.vllm._compat import (
    check_glm5next_image_support,
    parse_glm5next_preflight_args,
)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.multimodal,
    pytest.mark.timeout(30),
]


@pytest.mark.parametrize(
    "script,model_kind,rust_only",
    [
        (script, model_kind, rust_only)
        for script in (
            "agg_multimodal_router.sh",
            "agg_multimodal_router_chat_processor.sh",
            "xpu/agg_multimodal_router_xpu.sh",
            "xpu/agg_multimodal_router_chat_processor_xpu.sh",
            "agg_multimodal.sh",
            "xpu/agg_multimodal_xpu.sh",
        )
        for model_kind, rust_only in (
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
            ("redirect_qwen", True),
            ("remote_qwen", True),
            ("remote_mistral", True),
            ("storage_glm", True),
            ("storage_qwen", True),
            ("text_only", True),
            ("zero_media", True),
        )
    ]
    + [
        (script, model_kind, rust_only)
        for script in (
            "disagg_multimodal_p_d.sh",
            "disagg_multimodal_e_pd.sh",
            "disagg_multimodal_epd.sh",
            "xpu/disagg_multimodal_epd_xpu.sh",
            "lora/multimodal/lora_agg.sh",
        )
        for model_kind, rust_only in (
            ("remote_glm", True),
            ("local_glm", False),
            ("local_qwen", True),
        )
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
    extra_args = (
        ["--hf-token"] if script.startswith("agg_") or "/agg_" in script else []
    )
    if model_kind == "text_only":
        extra_args += ["--language-model-only"]
    elif model_kind == "zero_media":
        extra_args += ["--limit-mm-per-prompt", '{"image":0,"video":{"count":0}}']
    if model_kind not in ("remote_glm", "text_only", "zero_media"):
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
        if model_kind == "redirect_qwen":
            utils = tmp_path / "vllm/transformers_utils"
            utils.mkdir()
            (utils / "__init__.py").write_text("")
            (utils / "utils.py").write_text(
                "def maybe_model_redirect(source):\n"
                "    assert source == 'private/Qwen-config'\n"
                f"    with open({str(tmp_path / 'redirect.txt')!r}, 'w') as calls:\n"
                "        calls.write(source)\n"
                f"    return {str(checkpoint)!r}\n"
            )
            extra_args.extend(["--hf-config-path", "private/Qwen-config"])
        if model_kind in ("remote_qwen", "remote_mistral"):
            hub = tmp_path / "huggingface_hub"
            hub.mkdir()
            (hub / "__init__.py").write_text(
                "from .errors import LocalEntryNotFoundError\n"
                "import json\n"
                "def hf_hub_download(repo_id, filename, revision, token):\n"
                f"    with open({str(tmp_path / 'downloads.jsonl')!r}, 'a') as calls:\n"
                "        calls.write(json.dumps([repo_id, filename, revision, token]) + '\\n')\n"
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
                "def needs_local_model_path(model):\n"
                "    return model.startswith('ngc://')\n"
                "async def fetch_model(remote_name, ignore_weights=False):\n"
                "    assert remote_name.startswith('ngc://') and ignore_weights\n"
                f"    return {str(checkpoint)!r}\n"
            )
            model = "ngc://example/team/model:1"
        if model_kind.startswith("storage_"):
            runai = tmp_path / "vllm/transformers_utils"
            runai.mkdir()
            (runai / "__init__.py").write_text("")
            (runai / "runai_utils.py").write_text(
                "import json\n"
                "def is_runai_obj_uri(source): return source.startswith('s3://')\n"
                "class ObjectStorageModel:\n"
                "    def __init__(self, url):\n"
                "        assert url == 's3://example/model'\n"
                f"        self.dir = {str(checkpoint)!r}\n"
                "    def pull_files(self, source, allow_pattern):\n"
                f"        with open({str(tmp_path / 'storage.json')!r}, 'w') as calls:\n"
                "            json.dump([source, allow_pattern], calls)\n"
            )
            model = "s3://example/model"
            extra_args += ["--load-format", "modelexpress"]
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
    curl = tmp_path / "curl"
    curl.write_text("#!/bin/bash\nexit 1\n")
    curl.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "PYTHONPATH": f"{tmp_path}:{root / 'components/src'}",
        "VLLM_EXTRA_ARGS": "",
        "VLLM_MODEL_REDIRECT_PATH": "unused" if model_kind == "redirect_qwen" else "",
        "DYN_LAUNCH_WAIT_ALL": "",
        "DYN_MANAGED_PORTS": "1" if "router" in script else "",
        "DYN_LORA_PATH": str(tmp_path / "loras"),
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
        assert "compatible preflight reached process startup" not in result.stderr
    else:
        assert "GLM-5.3-Flash images are not supported" not in result.stderr
        expected = (
            "Missing or invalid managed port DYN_SYSTEM_PORT1"
            if "router" in script
            else "compatible preflight reached process startup"
        )
        assert expected in result.stderr
    if model_kind == "redirect_qwen":
        assert (tmp_path / "redirect.txt").read_text() == "private/Qwen-config"
    if model_kind in ("remote_qwen", "remote_mistral"):
        calls = [
            json.loads(line)
            for line in (tmp_path / "downloads.jsonl").read_text().splitlines()
        ]
        filenames = (
            ["config.json", "params.json"]
            if model_kind == "remote_mistral"
            else ["config.json"]
        )
        assert calls == [
            ["private/Qwen", filename, None, "test-token"] for filename in filenames
        ]
    if model_kind.startswith("storage_"):
        assert json.loads((tmp_path / "storage.json").read_text()) == [
            "s3://example/model",
            ["*.model", "*.py", "*.json"],
        ]


@pytest.mark.parametrize("cli_override", [False, True])
@pytest.mark.parametrize("config_format", ["auto", "mistral"])
def test_glm_preflight_uses_worker_yaml_options(tmp_path, cli_override, config_format):
    pytest.importorskip("vllm.utils.argparse_utils")
    checkpoint = tmp_path / "weights"
    checkpoint.mkdir()
    selected = tmp_path / "selected-config.json"
    selected.write_text('{"model_type":"qwen3_vl"}')
    override = tmp_path / "override-config.json"
    override.write_text('{"model_type":"qwen3_vl"}')
    config = tmp_path / "worker.yaml"
    config.write_text(
        f"hf-config-path: {selected}\nconfig-format: {config_format}\n"
        "language-model-only: false\nmax-model-len: 4096\nmodel: ignored\n"
    )
    argv = ["--model", str(checkpoint), "--config", str(config)]
    if cli_override:
        argv += [
            "--hf-config-path",
            str(override),
            "--config-format",
            "hf",
            "--language-model-only",
        ]
    args = parse_glm5next_preflight_args(argv)
    assert args.hf_config_path == str(override if cli_override else selected)
    assert args.config_format == ("hf" if cli_override else config_format)
    assert args.model == str(checkpoint)
    assert args.language_model_only is cli_override
    check_glm5next_image_support(
        args.model,
        revision=args.revision,
        token=args.hf_token,
        config_format=args.config_format,
        hf_config_path=args.hf_config_path,
        language_model_only=args.language_model_only,
        limit_mm_per_prompt=args.limit_mm_per_prompt,
    )


@pytest.mark.parametrize(
    "limits,expected",
    [
        (
            [
                "--limit-mm-per-prompt.image.count",
                "0",
                "--limit-mm-per-prompt.video.count",
                "0",
            ],
            {"image": {"count": 0}, "video": {"count": 0}},
        ),
        (
            [
                "--limit-mm-per-prompt.image",
                "0",
                "--limit-mm-per-prompt.video",
                "0",
                "--limit-mm-per-prompt",
                '{"image":1,"video":1}',
            ],
            {"image": 0, "video": 0},
        ),
        (
            [
                "--limit-mm-per-prompt",
                '{"image":0,"video":0}',
                "--limit-mm-per-prompt.image",
                "0",
            ],
            {"image": 0},
        ),
    ],
)
def test_glm_preflight_uses_worker_dotted_limits(limits, expected):
    pytest.importorskip("vllm.utils.argparse_utils")
    args = parse_glm5next_preflight_args(
        ["--model", "zai-org/GLM-5.3-Flash", "--max-model-len", "4096", *limits]
    )
    assert args.limit_mm_per_prompt == expected
