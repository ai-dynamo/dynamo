# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep shell-wrapped deployment workers reachable by container shutdown signals."""

import json
import os
import re
import selectors
import signal
import subprocess
import time
from pathlib import Path
from string import Template

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER = re.compile(
    r"\bpython3? -m dynamo\.(vllm|sglang|trtllm|tokenspeed|frontend|mocker)\b"
)
pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


def worker_containers(value):
    if isinstance(value, dict):
        command = value.get("command", [])
        args = value.get("args", [])
        if (
            command
            and Path(command[0]).name in {"sh", "bash"}
            and any(WORKER.search(arg) for arg in args)
        ):
            yield value
        for child in value.values():
            yield from worker_containers(child)
    elif isinstance(value, list):
        for child in value:
            yield from worker_containers(child)


def test_recipe_and_gaie_workers_replace_the_shell():
    paths = sorted((REPO_ROOT / "recipes").rglob("*.yaml"))
    paths += sorted((REPO_ROOT / "examples/backends").glob("*/deploy/gaie/*.yaml"))
    violations = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        if not any(
            WORKER.search(line)
            for line in text.splitlines()
            if not line.lstrip().startswith("#")
        ):
            continue
        for resource in yaml.safe_load_all(text):
            for container in worker_containers(resource):
                for arg in container["args"]:
                    for match in WORKER.finditer(arg):
                        if not arg[: match.start()].rstrip().endswith("exec"):
                            violations.append(str(path.relative_to(REPO_ROOT)))
    # Benchmark templates contain placeholders for entire YAML blocks.
    for path in sorted(
        (REPO_ROOT / "benchmarks/frontend/dgd/templates").glob("*.yaml")
    ):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.lstrip().startswith("#"):
                continue
            for match in WORKER.finditer(line):
                if not line[: match.start()].rstrip().endswith("exec"):
                    violations.append(str(path.relative_to(REPO_ROOT)))
    assert not violations, "Worker commands need exec: " + ", ".join(violations)


def test_planner_frontends_replace_the_shell():
    planner = REPO_ROOT / "components/src/dynamo/planner/tests"
    paths = sorted((planner / "manual/perf_test_configs").glob("*.yaml"))
    paths += sorted((planner / "data/profiling_results").rglob("*.yaml"))
    frontend = re.compile(r"\bpython3? -m dynamo\.frontend\b")
    violations = []
    for path in paths:
        for resource in yaml.safe_load_all(path.read_text(encoding="utf-8")):
            for container in worker_containers(resource):
                for arg in container["args"]:
                    for match in frontend.finditer(arg):
                        if not arg[: match.start()].rstrip().endswith("exec"):
                            violations.append(str(path.relative_to(REPO_ROOT)))
    assert not violations, "Frontend commands need exec: " + ", ".join(violations)


@pytest.mark.parametrize(
    "manifest",
    [
        "examples/backends/vllm/deploy/gaie/agg.yaml",
        "examples/backends/vllm/deploy/gaie/disagg.yaml",
        "examples/backends/sglang/deploy/gaie/agg.yaml",
        "recipes/qwen3-0.6b/vllm/agg/gaie/deploy.yaml",
        "recipes/deepseek-v4/deepseek-v4-flash/vllm/agg_b200/deploy.yaml",
        "recipes/deepseek-r1/trtllm/disagg/wide_ep/gb200/deploy.yaml",
        "recipes/kimi-k2.5/tokenspeed/agg/nvidia/deploy.yaml",
        "benchmarks/frontend/dgd/templates/mocker.yaml",
        "benchmarks/frontend/dgd/templates/vllm.yaml",
        "benchmarks/frontend/dgd/templates/vllm-gpt-oss-20b.yaml",
        "examples/deployments/ECS/task_definition_prefillworker.json",
    ],
)
def test_manifest_worker_receives_sigterm(manifest, tmp_path):
    package = tmp_path / "dynamo"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    stub = (
        "import json, os, signal, sys\n"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        "print(json.dumps({'pid': os.getpid()}), flush=True)\n"
        "signal.pause()\n"
    )
    for backend in ("vllm", "sglang", "trtllm", "tokenspeed", "frontend", "mocker"):
        (package / f"{backend}.py").write_text(stub, encoding="utf-8")
    text = (REPO_ROOT / manifest).read_text(encoding="utf-8")
    if manifest.startswith("benchmarks/frontend/dgd/templates/"):
        template = Template(text)
        text = template.substitute(
            {
                name: "" if name.endswith("_BLOCK") else "1"
                for name in template.get_identifiers()
            }
        )
    if manifest.endswith(".json"):
        containers = [
            {"command": container["entryPoint"], "args": container["command"]}
            for container in json.loads(text)["containerDefinitions"]
        ]
    else:
        resources = yaml.safe_load_all(text)
        containers = [
            container
            for resource in resources
            for container in worker_containers(resource)
        ]
    assert containers, f"No shell-wrapped workers found in {manifest}"
    for container in containers:
        process = subprocess.Popen(
            [*container["command"], *container["args"]],
            cwd=tmp_path,
            env={
                **os.environ,
                "PYTHONPATH": str(tmp_path),
                "MODEL_PATH": "unused",
                "SERVED_MODEL_NAME": "unused",
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                assert selector.select(timeout=5), f"Worker did not start in {manifest}"
            ready = process.stdout.readline()
            assert ready, f"Worker exited before starting in {manifest}"
            assert (
                json.loads(ready)["pid"] == process.pid
            ), f"Shell still owns the container PID in {manifest}"
            process.terminate()
            process.communicate(timeout=5)
            assert (
                process.returncode == 0
            ), f"Worker did not handle SIGTERM in {manifest}"
        finally:
            # Reap the whole group if a regression leaves a child behind the shell.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate(timeout=5)


@pytest.mark.parametrize("stop", [signal.SIGTERM, signal.SIGINT, "worker_exit"])
def test_ecs_frontend_reaps_both_children(stop, tmp_path):
    package = tmp_path / "dynamo"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    stub = (
        "import json, os, signal, sys, time\n"
        "from pathlib import Path\n"
        "backend = Path(__file__).stem\n"
        "root = Path(os.environ['ECS_SHUTDOWN_TEST_DIR'])\n"
        "def shutdown(*_):\n"
        "    time.sleep(0.1)\n"
        "    (root / (backend + '.stopped')).write_text('done')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, shutdown)\n"
        "ready = root / (backend + '.ready')\n"
        "pending = ready.with_suffix('.tmp')\n"
        "pending.write_text(json.dumps({'pid': os.getpid()}))\n"
        "pending.replace(ready)\n"
        "while True:\n"
        "    if backend == 'vllm' and (root / 'worker_exit').exists():\n"
        "        sys.exit(7)\n"
        "    time.sleep(0.01)\n"
    )
    for backend in ("frontend", "vllm"):
        (package / f"{backend}.py").write_text(stub, encoding="utf-8")
    (tmp_path / "examples/backends/vllm").mkdir(parents=True)
    task = json.loads(
        (
            REPO_ROOT / "examples/deployments/ECS/task_definition_frontend.json"
        ).read_text(encoding="utf-8")
    )
    container = task["containerDefinitions"][0]
    process = subprocess.Popen(
        [*container["entryPoint"], *container["command"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "ECS_SHUTDOWN_TEST_DIR": str(tmp_path),
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        ready = [tmp_path / f"{backend}.ready" for backend in ("frontend", "vllm")]
        deadline = time.monotonic() + 5
        while not all(path.exists() for path in ready):
            assert (
                process.poll() is None
            ), "ECS command exited before both children started"
            assert time.monotonic() < deadline, "ECS children did not start"
            time.sleep(0.025)
        pids = [json.loads(path.read_text(encoding="utf-8"))["pid"] for path in ready]
        if stop == "worker_exit":
            (tmp_path / "worker_exit").touch()
            expected_status = 7
        else:
            process.send_signal(stop)
            expected_status = 0
        _, stderr = process.communicate(timeout=5)
        assert process.returncode == expected_status, stderr
        assert (tmp_path / "frontend.stopped").exists()
        if stop != "worker_exit":
            assert (tmp_path / "vllm.stopped").exists()
        for pid in pids:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.communicate(timeout=5)
