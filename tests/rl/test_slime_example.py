# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit coverage for the Slime example: the weight-sync hook, the Ray job
entrypoint, the trainer image files, and the Kubernetes manifests."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

SLIME_EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "rl" / "slime"
CONTAINER_DIR = SLIME_EXAMPLE / "container"
DEPLOY_DIR = SLIME_EXAMPLE / "deploy"
# The variables that deploy/README.md passes to envsubst.
DEPLOY_VARIABLES = {
    "RWX_STORAGE_CLASS",
    "SLIME_TRAINER_IMAGE",
    "DYNAMO_RUNTIME_VERSION",
    "DYNAMO_FRONTEND_IMAGE",
    "SGLANG_RUNTIME_IMAGE",
}

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    # Some tests run bash and curl in subprocesses; each takes well under a second.
    pytest.mark.timeout(30),
]


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


def _rayjob_spec() -> dict:
    return yaml.safe_load((DEPLOY_DIR / "rayjob.yaml").read_text())["spec"]


def test_make_weights_readable_opens_a_version_to_other_users(tmp_path):
    version_dir = tmp_path / "weight_v000001"
    nested = version_dir / "nested"
    nested.mkdir(parents=True)
    shard = version_dir / "model-00001-of-00001.safetensors"
    shard.write_bytes(b"")
    shard.chmod(0o600)
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"")
    outside.chmod(0o600)
    (version_dir / "link.safetensors").symlink_to(outside)
    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    outside_dir.chmod(0o700)
    (nested / "linked-dir").symlink_to(outside_dir, target_is_directory=True)
    # Opening a FIFO without O_NONBLOCK would hang the hook.
    fifo = version_dir / "pipe"
    os.mkfifo(fifo, 0o600)
    nested.chmod(0o700)
    version_dir.chmod(0o700)

    hook = _load_module(SLIME_EXAMPLE / "dynamo_weight_sync.py")
    hook.make_weights_readable(argparse.Namespace(), str(version_dir), [])

    assert _mode(version_dir) == 0o755
    assert _mode(nested) == 0o755
    assert _mode(shard) == 0o644
    assert _mode(fifo) == 0o600, "the hook must change only regular files"
    assert _mode(outside) == 0o600, "the hook must not follow symbolic links"
    assert _mode(outside_dir) == 0o700, "the hook must not follow symbolic links"


@pytest.mark.parametrize("kind", ["symlink", "file"])
def test_make_weights_readable_refuses_a_version_that_is_not_a_directory(
    tmp_path, kind
):
    target = tmp_path / "target"
    target.mkdir()
    secret = target / "secret"
    secret.write_bytes(b"")
    secret.chmod(0o600)
    target.chmod(0o700)
    version_dir = tmp_path / "weight_v000001"
    if kind == "symlink":
        version_dir.symlink_to(target, target_is_directory=True)
    else:
        version_dir.write_bytes(b"")
        version_dir.chmod(0o600)

    hook = _load_module(SLIME_EXAMPLE / "dynamo_weight_sync.py")
    with pytest.raises(NotADirectoryError):
        hook.make_weights_readable(argparse.Namespace(), str(version_dir), [])

    assert _mode(target) == 0o700
    assert _mode(secret) == 0o600
    if kind == "file":
        assert _mode(version_dir) == 0o600


@pytest.mark.parametrize(
    "script",
    ["launch-slime.sh", "rayjob-entrypoint.sh", "container/build.sh"],
)
def test_scripts_parse(script):
    subprocess.run(["bash", "-n", str(SLIME_EXAMPLE / script)], check=True)


class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.requested.append(self.path)
        status = 503 if self.path in self.server.unhealthy else 200
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format_string, *args):
        pass


@pytest.fixture
def health_server():
    """A local stand-in for the engines' and the frontend's health endpoints."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _HealthHandler)
    server.requested = []
    server.unhealthy = set()
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join()


@pytest.fixture
def entrypoint_path():
    """PATH for the entrypoint: bash 4.4 or newer first, then python3 and curl.

    The entrypoint expands arrays that can be empty under `set -u`, which
    older bash versions reject.
    """
    bash = shutil.which("bash")
    curl = shutil.which("curl")
    if bash is None or curl is None:
        pytest.skip("needs bash and curl")
    version = subprocess.run(
        [bash, "-c", 'echo "${BASH_VERSINFO[0]} ${BASH_VERSINFO[1]}"'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    if (int(version[0]), int(version[1])) < (4, 4):
        pytest.skip(f"needs bash 4.4 or newer, found {'.'.join(version)}")
    directories = [os.path.dirname(path) for path in (bash, sys.executable, curl)]
    return os.pathsep.join([*dict.fromkeys(directories), os.defpath])


@pytest.fixture
def slime_home(tmp_path):
    """A Slime tree whose train.py records how launch-slime.sh started it."""
    home = tmp_path / "slime"
    (home / "scripts" / "models").mkdir(parents=True)
    (home / "scripts" / "models" / "stub.sh").write_text(
        'MODEL_ARGS=(--num-layers 2 --normalization "RMS Norm")\n'
    )
    (home / "train.py").write_text(
        "import json, os, sys\n"
        "with open(os.environ['STUB_TRAIN_RECORD'], 'w') as record:\n"
        "    json.dump({'argv': sys.argv[1:], 'cwd': os.getcwd(),\n"
        "               'pythonpath': os.environ.get('PYTHONPATH', ''),\n"
        "               'rollout_url': os.environ.get('DYNAMO_ROLLOUT_URL')}, record)\n"
    )
    return home


def _run_entrypoint(path, slime_home, tmp_path, *args, **env):
    record = tmp_path / "train-record.json"
    environment = {
        "PATH": path,
        "HOME": str(tmp_path),
        "SLIME_HOME": str(slime_home),
        "STUB_TRAIN_RECORD": str(record),
        **env,
    }
    result = subprocess.run(
        ["bash", str(SLIME_EXAMPLE / "rayjob-entrypoint.sh"), *args],
        env=environment,
        capture_output=True,
        text=True,
        timeout=20,
    )
    return result, record


def test_rayjob_entrypoint_waits_for_the_fleet_then_launches_slime(
    entrypoint_path, health_server, slime_home, tmp_path
):
    address = "{}:{}".format(*health_server.server_address[:2])
    user_args = ["--apply-chat-template-kwargs", '{"enable_thinking": false}']

    result, record = _run_entrypoint(
        entrypoint_path,
        slime_home,
        tmp_path,
        *user_args,
        DYNAMO_ENGINE_ADDRS=f"{address} {address}",
        DYNAMO_ROLLOUT_URL=f"http://{address}/",
        SLIME_MODEL_ARGS_SCRIPT="scripts/models/stub.sh",
    )

    assert result.returncode == 0, result.stderr
    assert health_server.requested == [
        "/health_generate",
        "/health_generate",
        "/health",
    ]
    launched = json.loads(record.read_text())
    assert os.path.realpath(launched["cwd"]) == os.path.realpath(slime_home)
    assert launched["argv"][:3] == ["--rollout-external-engine-addrs", address, address]
    model_args = ["--num-layers", "2", "--normalization", "RMS Norm"]
    assert launched["argv"][-6:] == model_args + user_args
    example_dir = launched["pythonpath"].split(os.pathsep)[0]
    assert os.path.realpath(example_dir) == os.path.realpath(SLIME_EXAMPLE)
    assert launched["rollout_url"] == f"http://{address}/"


def test_rayjob_entrypoint_stops_when_an_engine_is_not_ready(
    entrypoint_path, health_server, slime_home, tmp_path
):
    health_server.unhealthy.add("/health_generate")
    address = "{}:{}".format(*health_server.server_address[:2])

    result, record = _run_entrypoint(
        entrypoint_path,
        slime_home,
        tmp_path,
        DYNAMO_ENGINE_ADDRS=address,
        DYNAMO_ROLLOUT_URL=f"http://{address}",
        DYNAMO_READY_TIMEOUT="1",
    )

    assert result.returncode != 0
    assert f"http://{address}/health_generate" in result.stderr
    assert not record.exists()


def test_rayjob_entrypoint_rejects_a_missing_model_script(
    entrypoint_path, slime_home, tmp_path
):
    result, record = _run_entrypoint(
        entrypoint_path,
        slime_home,
        tmp_path,
        SLIME_MODEL_ARGS_SCRIPT="scripts/models/missing.sh",
        DYNAMO_READY_TIMEOUT="0",
    )

    assert result.returncode != 0
    assert "scripts/models/missing.sh" in result.stderr
    assert not record.exists()


def test_trainer_image_installs_every_adapter_file():
    dockerfile = (CONTAINER_DIR / "Dockerfile").read_text()
    copied = []
    for sources in re.findall(
        r"^COPY --chmod=\d+ (.+) /opt/dynamo/rl/slime/$", dockerfile, re.MULTILINE
    ):
        copied += sources.split()
    for source in copied:
        assert (SLIME_EXAMPLE / source).is_file(), source

    check = _load_module(CONTAINER_DIR / "check_trainer_image.py")
    assert set(copied) == {*check.ADAPTER_FILES, "container/check_trainer_image.py"}


def test_smoke_test_finds_adapter_paths_that_other_users_cannot_use(tmp_path):
    check = _load_module(CONTAINER_DIR / "check_trainer_image.py")
    parent = tmp_path / "rl"
    adapter_dir = parent / "slime"
    adapter_dir.mkdir(parents=True)
    for name in check.ADAPTER_FILES:
        (adapter_dir / name).write_text("")
        (adapter_dir / name).chmod(0o755 if name in check.SCRIPTS else 0o644)
    parent.chmod(0o755)
    adapter_dir.chmod(0o755)
    check.check_modes(adapter_dir, [parent])

    # The owner keeps access, so only the check's view of other users changes.
    parent.chmod(0o744)
    (adapter_dir / "dynamo_weight_sync.py").chmod(0o600)
    (adapter_dir / "rayjob-entrypoint.sh").chmod(0o744)
    with pytest.raises(PermissionError) as error:
        check.check_modes(adapter_dir, [parent])
    message = str(error.value)
    assert f"{parent} (0744)" in message
    assert f"{adapter_dir / 'dynamo_weight_sync.py'} (0600)" in message
    assert f"{adapter_dir / 'rayjob-entrypoint.sh'} (0744)" in message
    assert f"{adapter_dir} (" not in message
    assert "dynamo_generate.py" not in message
    assert "launch-slime.sh" not in message


def test_build_script_reads_slime_prefixed_versions(tmp_path):
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    docker = stub_dir / "docker"
    docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$DOCKER_ARGS"\n')
    docker.chmod(0o755)
    record = tmp_path / "docker-args"
    environment = {
        "PATH": os.pathsep.join([str(stub_dir), os.defpath]),
        "HOME": str(tmp_path),
        "DOCKER_ARGS": str(record),
        "IMAGE": "registry.example.com/rl/dynamo-rl-slime:test",
        # CUDA images export NCCL_VERSION for their own NCCL.
        "NCCL_VERSION": "2.28.3-1",
        "SLIME_NCCL_VERSION": "2.30.7",
        "SLIME_RAY_VERSION": "2.60.0",
    }

    result = subprocess.run(
        ["bash", str(CONTAINER_DIR / "build.sh")],
        env=environment,
        capture_output=True,
        text=True,
        timeout=20,
    )

    assert result.returncode == 0, result.stderr
    args = record.read_text().splitlines()
    assert args[:4] == ["buildx", "build", "--platform", "linux/amd64"]
    build_args = [value for flag, value in zip(args, args[1:]) if flag == "--build-arg"]
    versions = [
        arg
        for arg in build_args
        if arg.split("=")[0] in {"RAY_VERSION", "NCCL_VERSION"}
    ]
    assert versions == ["RAY_VERSION=2.60.0", "NCCL_VERSION=2.30.7"]
    assert os.path.realpath(args[-1]) == os.path.realpath(SLIME_EXAMPLE)


@pytest.mark.parametrize(
    ("code", "version"), [(23007, "2.30.7"), (22907, "2.29.7"), (2804, "2.8.4")]
)
def test_smoke_test_decodes_nccl_versions(code, version):
    check = _load_module(CONTAINER_DIR / "check_trainer_image.py")
    assert check.nccl_version_string(code) == version


def test_smoke_test_finds_the_loaded_nccl_library(tmp_path):
    nccl = "/opt/sglang/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2"
    maps = tmp_path / "maps"
    maps.write_text(
        "7f00a0000000-7f00a0021000 r--p 00000000 00:2a 101 /usr/lib/libc.so.6\n"
        "7f00a0021000-7f00a0040000 rw-p 00000000 00:00 0\n"
        f"7f00a0040000-7f00a9000000 r-xp 00000000 00:2a 202 {nccl}\n"
    )
    check = _load_module(CONTAINER_DIR / "check_trainer_image.py")
    assert check.mapped_library("libnccl.so", str(maps)) == nccl
    assert check.mapped_library("libcudart.so", str(maps)) is None


def test_deploy_manifests_parse_and_use_only_the_documented_variables():
    expected_kinds = {
        "pvc.yaml": ["PersistentVolumeClaim"],
        "prepare-job.yaml": ["Job"],
        "dgd.yaml": ["Service", "Service", "Service", "DynamoGraphDeployment"],
        "rayjob.yaml": ["RayJob"],
    }
    assert sorted(path.name for path in DEPLOY_DIR.glob("*.yaml")) == sorted(
        expected_kinds
    )

    placeholders = set()
    for name, kinds in expected_kinds.items():
        text = (DEPLOY_DIR / name).read_text()
        documents = [doc for doc in yaml.safe_load_all(text) if doc is not None]
        assert [doc["kind"] for doc in documents] == kinds, name
        # envsubst replaces only ${NAME}; it leaves ${MODEL_ARGS[@]} alone.
        placeholders |= set(re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", text))
    assert placeholders == DEPLOY_VARIABLES


def _without_volume_and_model(document: dict) -> dict:
    """Drop what deploy/dgd.yaml adds to ../dynamo.yaml: the volume and the model path."""
    if document["kind"] == "DynamoGraphDeployment":
        for component in document["spec"]["components"]:
            pod = component["podTemplate"]["spec"]
            pod.pop("volumes", None)
            for container in pod["containers"]:
                container.pop("volumeMounts", None)
                args = container.get("args", [])
                for index, arg in enumerate(args[:-1]):
                    if arg in ("--model-path", "--served-model-name"):
                        args[index + 1] = "${MODEL_PATH}"
    return document


def test_deploy_fleet_matches_the_example_fleet():
    # deploy/dgd.yaml copies ../dynamo.yaml, so probes, sidecar arguments, and
    # Services must change in both.
    fleets = []
    for path in (SLIME_EXAMPLE / "dynamo.yaml", DEPLOY_DIR / "dgd.yaml"):
        documents = [doc for doc in yaml.safe_load_all(path.read_text()) if doc]
        fleets.append([_without_volume_and_model(doc) for doc in documents])
    assert fleets[1] == fleets[0]


def test_rayjob_entrypoint_survives_the_kuberay_submitter_shell():
    entrypoint = _rayjob_spec()["entrypoint"]
    # In K8sJobMode, KubeRay pastes the entrypoint into the submitter Pod's
    # `bash -c` script, so the shell there would interpret these characters.
    assert not set("$`;&|#'<>()") & set(entrypoint)

    argv = shlex.split(entrypoint)
    assert argv[:2] == ["bash", "/opt/dynamo/rl/slime/rayjob-entrypoint.sh"]
    assert "--use-score-centering" not in argv
    flags = dict(zip(argv, argv[1:]))
    kwargs = json.loads(flags["--apply-chat-template-kwargs"])
    assert kwargs == {"enable_thinking": False}
    assert flags["--update-weight-transport"] == "disk"
    hook_path = flags["--custom-update-weight-post-write-path"]
    module, _, function = hook_path.rpartition(".")
    hook_module = _load_module(SLIME_EXAMPLE / f"{module}.py")
    assert callable(getattr(hook_module, function))


def test_rayjob_matches_the_trainer_image_and_the_fleet():
    spec = _rayjob_spec()
    dockerfile = (CONTAINER_DIR / "Dockerfile").read_text()
    ray_version = re.search(r"^ARG RAY_VERSION=(\S+)$", dockerfile, re.MULTILINE)
    assert ray_version is not None
    assert spec["rayClusterSpec"]["rayVersion"] == ray_version.group(1)
    submitter = spec["submitterPodTemplate"]["spec"]["containers"][0]["image"]
    assert submitter == f"rayproject/ray:{ray_version.group(1)}-py312"

    env = yaml.safe_load(spec["runtimeEnvYAML"])["env_vars"]
    assert "PYTHONPATH" not in env
    ports = {
        doc["metadata"]["name"]: doc["spec"]["ports"][0]["port"]
        for doc in yaml.safe_load_all((DEPLOY_DIR / "dgd.yaml").read_text())
        if doc["kind"] == "Service"
    }
    engines = [
        f"{name}:{port}"
        for name, port in ports.items()
        if name.startswith("slime-sglang-engine-")
    ]
    assert env["DYNAMO_ENGINE_ADDRS"].split() == engines
    rollout = f"http://slime-sglang-rollout:{ports['slime-sglang-rollout']}"
    assert env["DYNAMO_ROLLOUT_URL"] == rollout
