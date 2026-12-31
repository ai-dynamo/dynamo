# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frontend listener and Service ports in Kubernetes sweeps."""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

FRONTEND_DIR = Path(__file__).resolve().parents[3] / "benchmarks" / "frontend"
sys.path.insert(0, str(FRONTEND_DIR / "scripts"))

from sweep_core.config import build_argument_parser, config_from_args  # noqa: E402
from sweep_core.planner import build_plan  # noqa: E402
from sweep_executors.k8s_dgd import K8sDgdExecutor  # noqa: E402
from sweep_k8s.template import build_substitution_dict, render_template  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.pre_merge, pytest.mark.gpu_0]


def _config(*args):
    return config_from_args(
        build_argument_parser().parse_args(["--mode", "k8s", *args])
    )


@pytest.mark.parametrize(
    "args, configured, in_cluster",
    [
        (["--dgd-name", "bench"], "bench-frontend:8000", "bench-frontend:8000"),
        (
            ["--dgd-name", "bench", "--frontend-port", "8001"],
            "bench-frontend:8000",
            "bench-frontend:8000",
        ),
        (
            [
                "--dgd-name",
                "bench",
                "--frontend-port",
                "8001",
                "--endpoint",
                "localhost:18000",
            ],
            "localhost:18000",
            "bench-frontend:8000",
        ),
        (["--endpoint", "custom:9000"], "custom:9000", "custom:9000"),
        (["--frontend-port", "8001"], "frontend:8001", "frontend:8001"),
    ],
)
def test_sweep_endpoints(args, configured, in_cluster, tmp_path):
    config = _config(*args)
    executor = K8sDgdExecutor()
    with (
        patch("sweep_k8s.dgd.wait_model_ready") as ready,
        patch("sweep_executors.k8s_dgd.capture_metrics") as metrics,
        patch("sweep_k8s.aiperf.run_aiperf") as aiperf,
    ):
        executor.prepare(config)
        executor.execute_run(build_plan(config).runs[0], tmp_path)

    assert config.k8s.endpoint == configured
    assert ready.call_args.args[0] == in_cluster
    assert [call.args[0] for call in metrics.call_args_list] == [in_cluster, in_cluster]
    assert aiperf.call_args.kwargs["endpoint"] == in_cluster


@pytest.mark.parametrize(
    "template", ["mocker.yaml", "vllm.yaml", "vllm-gpt-oss-20b.yaml"]
)
def test_frontend_template_port(template):
    config = _config("--dgd-name", "bench", "--frontend-port", "8001")
    variables = build_substitution_dict(build_plan(config).runs[0].deploy, config)
    rendered = render_template(FRONTEND_DIR / "dgd" / "templates" / template, variables)
    frontend = yaml.safe_load(rendered)["spec"]["services"]["Frontend"]
    container = frontend["extraPodSpec"]["mainContainer"]

    assert "--http-port 8001" in container["args"][0]
    assert {"name": "http", "containerPort": 8001} in container["ports"]
