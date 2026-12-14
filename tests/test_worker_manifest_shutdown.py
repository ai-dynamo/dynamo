# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that GAIE worker commands deliver container shutdown signals."""

import json
import os
import re
import selectors
import signal
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER = re.compile(r"\bpython3? -m dynamo\.(vllm|sglang)\b")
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


@pytest.mark.parametrize(
    "manifest, expected_workers",
    [
        ("examples/backends/vllm/deploy/gaie/agg.yaml", 1),
        ("examples/backends/vllm/deploy/gaie/disagg.yaml", 2),
        ("examples/backends/sglang/deploy/gaie/agg.yaml", 1),
        ("recipes/qwen3-0.6b/vllm/agg/gaie/deploy.yaml", 1),
    ],
)
def test_gaie_worker_receives_sigterm(manifest, expected_workers, tmp_path):
    package = tmp_path / "dynamo"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    stub = (
        "import json, os, signal, sys\n"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        "print(json.dumps({'pid': os.getpid()}), flush=True)\n"
        "signal.pause()\n"
    )
    for backend in ("vllm", "sglang"):
        (package / f"{backend}.py").write_text(stub, encoding="utf-8")
    resource = yaml.safe_load((REPO_ROOT / manifest).read_text(encoding="utf-8"))
    containers = list(worker_containers(resource))
    assert len(containers) == expected_workers
    for container in containers:
        # macOS sh may implicitly exec the last command; Linux dash does not.
        assert container["args"][0].lstrip().startswith("exec "), manifest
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
