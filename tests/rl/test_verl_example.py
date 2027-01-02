# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU regression coverage for the prebuilt verl trainer and RayJob recipes."""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/rl/verl"
pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.integration,
    pytest.mark.timeout(30),
]


@pytest.mark.parametrize(
    "settings, expected",
    [
        ({}, ["--load", "FLASH_ATTN_SOURCE=build"]),
        (
            {"PUSH": "1", "FLASH_ATTN_CUDA_ARCHS": "80"},
            ["--push", "FLASH_ATTN_CUDA_ARCHS=80"],
        ),
        (
            {
                "FLASH_ATTN_SOURCE": "url",
                "FLASH_ATTN_WHEEL_URL": "https://example.com/flash.whl",
                "FLASH_ATTN_WHEEL_SHA256": "a" * 64,
            },
            ["FLASH_ATTN_SOURCE=url", "FLASH_ATTN_WHEEL_SHA256=" + "a" * 64],
        ),
        (
            {"FLASH_ATTN_SOURCE": "context", "FLASH_ATTN_WHEEL_DIR": "wheel directory"},
            ["--build-context", "fa-prebuilt=wheel directory"],
        ),
        (
            {"EXPORT_WHEEL_DIR": "wheel output"},
            ["--target", "fa-export", "type=local,dest=wheel output"],
        ),
    ],
)
def test_build_routes_wheel_sources_without_losing_arguments(
    tmp_path, settings, expected
):
    docker = tmp_path / "docker"
    docker.write_text(
        f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    docker.chmod(0o755)
    env = {
        "PATH": f"{tmp_path}{os.pathsep}{os.defpath}",
        "IMAGE": "registry.example.com/trainer:test",
        **settings,
    }
    result = subprocess.run(
        ["bash", str(EXAMPLE / "container/build.sh"), "--progress", "plain"],
        env=env,
        text=True,
        capture_output=True,
        timeout=10,
        check=True,
    )
    argv = next(
        json.loads(line) for line in result.stdout.splitlines() if line.startswith("[")
    )
    assert argv[:2] == ["buildx", "build"]
    assert all(value in argv for value in expected)
    assert argv[-3:] == ["--progress", "plain", str(EXAMPLE)]
    if "EXPORT_WHEEL_DIR" in settings:
        assert "--load" not in argv and "--push" not in argv


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"FLASH_ATTN_SOURCE": "url"}, "FLASH_ATTN_WHEEL_URL"),
        ({"FLASH_ATTN_SOURCE": "context"}, "FLASH_ATTN_WHEEL_DIR"),
        ({"FLASH_ATTN_SOURCE": "unknown"}, "must be build, url or context"),
        ({"IMAGE": "registry.example.com/trainer:latest"}, "tag other than latest"),
    ],
)
def test_build_rejects_incomplete_or_ambiguous_inputs(settings, message):
    env = dict(os.environ, IMAGE="registry.example.com/trainer:test")
    for name in (
        "FLASH_ATTN_SOURCE",
        "FLASH_ATTN_WHEEL_DIR",
        "FLASH_ATTN_WHEEL_URL",
        "FLASH_ATTN_WHEEL_SHA256",
        "EXPORT_WHEEL_DIR",
    ):
        env.pop(name, None)
    env.update(settings)
    result = subprocess.run(
        ["bash", str(EXAMPLE / "container/build.sh")],
        env=env,
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert result.returncode != 0
    assert message in result.stderr


@pytest.mark.parametrize(
    "overlay, gpus, steps, model",
    [
        ("deploy", 8, 15, "Qwen2.5-7B-Instruct"),
        ("deploy-a100", 2, 3, "Qwen2.5-0.5B-Instruct"),
    ],
)
def test_composed_recipe_keeps_model_gpu_and_runtime_contracts(
    overlay, gpus, steps, model
):
    kustomize = os.environ.get("KUSTOMIZE_BIN") or shutil.which("kustomize")
    kubectl = shutil.which("kubectl")
    if not kustomize and not kubectl:
        pytest.skip("requires Kustomize or kubectl; recipe-check CI installs Kustomize")
    command = [kustomize, "build"] if kustomize else [kubectl, "kustomize"]
    result = subprocess.run(
        [*command, str(EXAMPLE / overlay)],
        text=True,
        capture_output=True,
        timeout=10,
        check=True,
    )
    objects = {item["kind"]: item for item in yaml.safe_load_all(result.stdout)}
    job = objects["RayJob"]["spec"]
    head = job["rayClusterSpec"]["headGroupSpec"]["template"]["spec"]
    container = head["containers"][0]
    assert int(container["resources"]["limits"]["nvidia.com/gpu"]) == gpus
    assert head["securityContext"]["runAsUser"] == 1000
    assert not any(value in job["entrypoint"] for value in ("#", ";", "`", "\n"))
    args = shlex.split(job["entrypoint"])
    subprocess.run(["bash", "-n", "-c", job["entrypoint"]], check=True, timeout=5)
    values = dict(arg.split("=", 1) for arg in args if "=" in arg)
    assert values["trainer.total_training_steps"] == str(steps)
    assert values["trainer.n_gpus_per_node"] == str(gpus)
    assert values["actor_rollout_ref.model.path"].endswith("/" + model)
    assert (
        values[
            "++actor_rollout_ref.rollout.engine_kwargs.dynamo.request_completion_token_ids"
        ]
        == "true"
    )
    assert (
        values["++actor_rollout_ref.rollout.engine_kwargs.dynamo.request_engine_data"]
        == "true"
    )
    prepare = objects["Job"]["spec"]["template"]["spec"]["containers"][0]
    env = {item["name"]: item.get("value") for item in prepare["env"]}
    assert env["MODEL_DIR"] == values["actor_rollout_ref.model.path"]
    assert env["MODEL_ID"].endswith("/" + model)
    assert objects["PersistentVolumeClaim"]["spec"]["accessModes"] == ["ReadWriteOnce"]
    submitter = job["submitterPodTemplate"]["spec"]["containers"][0]
    ray_version = re.search(
        r"(?m)^ARG RAY_VERSION=(.+)$", (EXAMPLE / "container/Dockerfile").read_text()
    ).group(1)
    assert job["rayClusterSpec"]["rayVersion"] == ray_version
    assert submitter["image"].split(":")[-1].startswith(ray_version + "-")
    assert values["actor_rollout_ref.rollout.tensor_model_parallel_size"] == (
        "1" if gpus == 2 else "2"
    )
    assert container["image"] == prepare["image"]
    head_env = {item["name"]: item.get("value") for item in container["env"]}
    assert head_env["VERL_DYNAMO_REFIT_STRICT"] == "1"
    for pod in (
        head,
        objects["Job"]["spec"]["template"]["spec"],
        job["submitterPodTemplate"]["spec"],
    ):
        assert not pod.get("initContainers")
        for item in pod["containers"]:
            startup = " ".join(item.get("command", []) + item.get("args", []))
            assert "pip install" not in startup and "apt-get install" not in startup
    runtime = yaml.safe_load(job.get("runtimeEnvYAML", "{}"))
    assert not ({"pip", "conda"} & runtime.keys())
