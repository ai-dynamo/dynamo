# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frontend listener and Service ports in Kubernetes sweeps."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from tests.utils.constants import DynamoPortRange
from tests.utils.port_utils import reserved_ports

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


@pytest.fixture
def sweep_ports():
    with reserved_ports(count=2, start_port=DynamoPortRange.FRONTEND.value) as ports:
        yield ports


def _check_endpoints(config, tmp_path, configured, in_cluster):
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


def test_default_dgd_endpoint(tmp_path):
    config = _config("--dgd-name", "bench")
    _check_endpoints(config, tmp_path, "bench-frontend:8000", "bench-frontend:8000")


@pytest.mark.parametrize("forwarded", [False, True])
def test_sweep_endpoints(tmp_path, sweep_ports, forwarded):
    listener, local = sweep_ports
    service = "bench-frontend:8000"
    args = ["--dgd-name", "bench", "--frontend-port", str(listener)]
    endpoint = f"localhost:{local}" if forwarded else service
    if forwarded:
        args.extend(["--endpoint", endpoint])
    _check_endpoints(_config(*args), tmp_path, endpoint, service)


@pytest.mark.parametrize("explicit", [False, True])
def test_standalone_endpoint(tmp_path, sweep_ports, explicit):
    listener, custom = sweep_ports
    args = ["--frontend-port", str(listener)]
    endpoint = f"custom:{custom}" if explicit else f"frontend:{listener}"
    if explicit:
        args.extend(["--endpoint", endpoint])
    _check_endpoints(_config(*args), tmp_path, endpoint, endpoint)


def test_model_readiness_after_port_forward_disconnects(sweep_ports):
    listener, local = sweep_ports
    config = _config(
        "--dgd-name",
        "bench",
        "--frontend-port",
        str(listener),
        "--endpoint",
        f"localhost:{local}",
        "--reset-strategy",
        "none",
    )
    executor = K8sDgdExecutor()
    deploy = build_plan(config).runs[0].deploy
    models = json.dumps({"data": [{"id": config.model_name}]})
    with (
        patch("sweep_k8s.dgd.wait_pod"),
        patch("sweep_k8s.dgd.urllib.request.urlopen") as http,
        patch("sweep_k8s.dgd.subprocess.run") as kubectl,
    ):
        http.return_value.__enter__.return_value.read.return_value = models.encode()
        executor.prepare(config)
        executor.apply_deploy(deploy, None)
        assert http.call_args.args[0].full_url == f"http://localhost:{local}/v1/models"
        kubectl.assert_not_called()

        http.reset_mock()
        http.side_effect = ConnectionRefusedError
        kubectl.return_value.returncode = 0
        kubectl.return_value.stdout = models
        executor.apply_deploy(deploy, None)
        assert http.call_args.args[0].full_url == f"http://localhost:{local}/v1/models"
        kubectl.assert_called_once()
        assert kubectl.call_args.args[0][-1] == "http://bench-frontend:8000/v1/models"


@pytest.mark.parametrize(
    "template", ["mocker.yaml", "vllm.yaml", "vllm-gpt-oss-20b.yaml"]
)
def test_frontend_template_port(template, sweep_ports):
    listener, _ = sweep_ports
    config = _config("--dgd-name", "bench", "--frontend-port", str(listener))
    variables = build_substitution_dict(build_plan(config).runs[0].deploy, config)
    rendered = render_template(FRONTEND_DIR / "dgd" / "templates" / template, variables)
    frontend = yaml.safe_load(rendered)["spec"]["services"]["Frontend"]
    container = frontend["extraPodSpec"]["mainContainer"]

    assert f"--http-port {listener}" in container["args"][0]
    assert {"name": "http", "containerPort": listener} in container["ports"]
