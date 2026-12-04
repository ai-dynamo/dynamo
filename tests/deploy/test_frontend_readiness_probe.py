# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the frontend readiness gate of a DynamoGraphDeployment on CPU only.

Install the Dynamo operator built from the change under test, and load an image
that contains the frontend under test into the cluster. Then run:

    python3 -m pytest -n 0 tests/deploy/test_frontend_readiness_probe.py \
        --namespace default --frontend-image <image>

The test deploys one DynamoGraphDeployment and one ConfigMap, and deletes both.
The frontend and the workers run the same image.
"""

import json
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import pytest
import requests

from tests.deploy.efa_utils import runtime_version_override
from tests.utils.managed_process import ManagedProcess

pytestmark = [
    pytest.mark.post_merge,
    pytest.mark.e2e,
    pytest.mark.gpu_0,
    pytest.mark.deploy,
    pytest.mark.k8s,
    pytest.mark.timeout(600),
]

GATE = "nvidia.com/dynamo-frontend-admitted"
TEST_LABEL = "nvidia.com/dynamo-readiness-test"
GRAPH_LABEL = "nvidia.com/dynamo-graph-deployment-name"
COMPONENT_TYPE_LABEL = "nvidia.com/dynamo-component-type"
# The port is per Pod. The host port-forward uses a fixture-allocated port.
FRONTEND_PORT = 8000
FIXTURES = "/readiness-test"
CACHE_DIR = "/home/dynamo/.cache"
COUNT_FILE = f"{CACHE_DIR}/readiness-request-count"
# The default probes of the operator run every 10 s, so a Pod takes a while to be Ready.
POD_TIMEOUT = 180


def _kubectl(namespace, *args, input_text=None, timeout=15, check=True):
    command = ["kubectl", f"--request-timeout={timeout}s", "-n", namespace, *args]
    result = subprocess.run(
        command,
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout + 5,
        check=False,
    )
    if check:
        assert result.returncode == 0, f"{command}: {result.stderr}"
    return result.stdout


def _config_map(run, files):
    return {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": run, "labels": {TEST_LABEL: run}},
        "data": files,
    }


def _graph(run, image, workers):
    """Return a graph of one frontend and `workers` gated counter workers."""
    # Neither component needs NATS or etcd with these planes.
    env = [
        {"name": "DYN_REQUEST_PLANE", "value": "tcp"},
        {"name": "DYN_EVENT_PLANE", "value": "zmq"},
    ]
    # The shell expands the Dynamo namespace that the operator assigns to the graph.
    worker = (
        f"exec python3 {FIXTURES}/counter_worker.py {COUNT_FILE} cpu "
        f'"${{DYN_NAMESPACE}}.workers.generate" '
        f"--model-path {FIXTURES} --completions"
    )
    # The operator needs the runtime version of an image whose tag does not carry one.
    version = runtime_version_override(image)
    runtime = {"runtimeVersionOverride": version} if version else {}
    return {
        "apiVersion": "nvidia.com/v1beta1",
        "kind": "DynamoGraphDeployment",
        "metadata": {
            "name": run,
            "labels": {TEST_LABEL: run},
            # The gate needs Kubernetes discovery, whatever the operator defaults to.
            "annotations": {"nvidia.com/dynamo-discovery-backend": "kubernetes"},
        },
        "spec": {
            "components": [
                {
                    "name": "frontend",
                    "type": "frontend",
                    "replicas": 1,
                    **runtime,
                    "podTemplate": {
                        "spec": {
                            "containers": [
                                {
                                    "name": "main",
                                    "image": image,
                                    "imagePullPolicy": "IfNotPresent",
                                    "env": env,
                                }
                            ]
                        }
                    },
                },
                {
                    "name": "worker",
                    "type": "worker",
                    "replicas": workers,
                    **runtime,
                    "experimental": {"frontendReadinessGate": {}},
                    "podTemplate": {
                        "spec": {
                            "terminationGracePeriodSeconds": 5,
                            "containers": [
                                {
                                    "name": "main",
                                    "image": image,
                                    "imagePullPolicy": "IfNotPresent",
                                    "command": ["/bin/sh", "-c"],
                                    "args": [worker],
                                    "env": env,
                                    "volumeMounts": [
                                        {
                                            "name": "fixtures",
                                            "mountPath": FIXTURES,
                                            "readOnly": True,
                                        },
                                        {"name": "scratch", "mountPath": CACHE_DIR},
                                    ],
                                }
                            ],
                            "volumes": [
                                {"name": "fixtures", "configMap": {"name": run}},
                                {
                                    "name": "scratch",
                                    "emptyDir": {
                                        "medium": "Memory",
                                        "sizeLimit": "32Mi",
                                    },
                                },
                            ],
                        }
                    },
                },
            ]
        },
    }


def _apply(namespace, *items):
    _kubectl(
        namespace,
        "apply",
        "-f",
        "-",
        input_text=json.dumps({"apiVersion": "v1", "kind": "List", "items": items}),
    )


def _pods(namespace, run, component_type):
    """Return the Pods of one component type that are not being deleted, by name."""
    result = _kubectl(
        namespace,
        "get",
        "pods",
        "-l",
        f"{GRAPH_LABEL}={run},{COMPONENT_TYPE_LABEL}={component_type}",
        "-o",
        "json",
    )
    return {
        pod["metadata"]["name"]: pod
        for pod in json.loads(result)["items"]
        if "deletionTimestamp" not in pod["metadata"]
    }


def _new_pod(namespace, run, component_type, known=()):
    """Wait for one Pod of the component type that is not in `known`, and return its name."""
    deadline = time.monotonic() + POD_TIMEOUT
    while True:
        new = sorted(set(_pods(namespace, run, component_type)) - set(known))
        if new:
            assert len(new) == 1, f"Expected one new {component_type} Pod, got {new}"
            return new[0]
        assert time.monotonic() < deadline, f"No new {component_type} Pod of {run}"
        time.sleep(0.5)


def _wait_for_ready(namespace, pod):
    _kubectl(
        namespace,
        "wait",
        f"pod/{pod}",
        "--for=condition=Ready",
        f"--timeout={POD_TIMEOUT}s",
        timeout=POD_TIMEOUT + 5,
    )


def _pod(namespace, pod):
    return json.loads(_kubectl(namespace, "get", f"pod/{pod}", "-o", "json"))


def _condition(pod, condition_type):
    for condition in pod["status"].get("conditions", []):
        if condition["type"] == condition_type:
            return condition
    return {}


def _instance_id(namespace, pod):
    deadline = time.monotonic() + 30
    while True:
        result = _kubectl(
            namespace,
            "get",
            f"dynamoworkermetadata/{pod}",
            "--ignore-not-found",
            "-o",
            "json",
        )
        if result:
            endpoints = json.loads(result)["spec"]["data"].get("endpoints", {}).values()
            for endpoint in endpoints:
                if endpoint["endpoint"] == "generate":
                    return endpoint["instance_id"]
        assert time.monotonic() < deadline, f"No generate endpoint registered by {pod}"
        time.sleep(0.2)


def _count(namespace, pod):
    return int(
        _kubectl(
            namespace,
            "exec",
            pod,
            "-c",
            "main",
            "--",
            "python3",
            "-c",
            "import pathlib, sys; p = pathlib.Path(sys.argv[1]); "
            "print(p.read_text() if p.exists() else 0)",
            COUNT_FILE,
        )
    )


def _expect_status(response, status):
    assert response.status_code == status, f"{response.status_code}: {response.text}"


def _eventually_status(request, status, *, transient=(503,)):
    deadline = time.monotonic() + 30
    while True:
        response = request()
        if response.status_code not in transient or time.monotonic() >= deadline:
            _expect_status(response, status)
            return
        time.sleep(0.2)


def _diagnostics(namespace, run):
    selector = f"{GRAPH_LABEL}={run}"
    print(_kubectl(namespace, "get", "pods", "-l", selector, "-o", "wide", check=False))
    pods = _kubectl(
        namespace, "get", "pods", "-l", selector, "-o", "name", check=False
    ).split()
    for pod in pods:
        conditions = _kubectl(
            namespace,
            "get",
            pod,
            "-o",
            "jsonpath={.spec.readinessGates}{'\\n'}{.status.conditions}",
            check=False,
        )
        logs = _kubectl(namespace, "logs", pod, "-c", "main", "--tail=100", check=False)
        print(f"{pod}:\n{conditions}\n{logs}")


def test_frontend_readiness_gate_releases_an_admitted_worker(
    request, namespace, dynamo_dynamic_ports, tmp_path
):
    image = request.config.getoption("--frontend-image")
    assert (
        image and namespace
    ), "Pass --frontend-image and --namespace for this Kubernetes test"
    run = f"readiness-gate-{uuid4().hex[:8]}"
    root = Path(__file__).resolve().parents[2]
    model = (
        root / "lib/frontend/llm/tests/data/sample-models/mock-llama-3.1-8b-instruct"
    )
    files = {path.name: path.read_text() for path in sorted(model.glob("*.json"))}
    files["counter_worker.py"] = (root / "tests/router/counter_worker.py").read_text()

    port = dynamo_dynamic_ports.frontend_port
    base = f"http://127.0.0.1:{port}"

    def completion():
        body = {"model": "counter", "prompt": "hello", "max_tokens": 1}
        return requests.post(f"{base}/v1/completions", json=body, timeout=5)

    def admitted(worker_id):
        return requests.get(f"{base}/v1/workers/{worker_id}/admitted", timeout=5)

    try:
        _apply(namespace, _config_map(run, files), _graph(run, image, workers=1))
        frontend = _new_pod(namespace, run, "frontend")
        first = _new_pod(namespace, run, "worker")

        # Only the operator opens the gate, so a Ready worker proves that it did.
        _wait_for_ready(namespace, first)
        first_pod = _pod(namespace, first)
        assert {"conditionType": GATE} in first_pod["spec"].get("readinessGates", [])
        admission = _condition(first_pod, GATE)
        assert admission.get("status") == "True", admission
        # The first worker can register before the frontend Pod runs.
        assert admission["reason"] in ("FrontendsAdmitted", "NoFrontends"), admission

        _wait_for_ready(namespace, frontend)
        with ManagedProcess(
            command=[
                "kubectl",
                "-n",
                namespace,
                "port-forward",
                f"pod/{frontend}",
                f"{port}:{FRONTEND_PORT}",
            ],
            health_check_urls=[f"{base}/health"],
            timeout=30,
            log_dir=str(tmp_path),
            terminate_all_matching_process_names=False,
        ):
            _eventually_status(completion, 200, transient=(404, 503))
            first_count = _count(namespace, first)
            assert first_count > 0

            _apply(namespace, _graph(run, image, workers=2))
            second = _new_pod(namespace, run, "worker", known=[first])

            # Every request succeeds during the scale-up, and the first worker
            # serves all of them for as long as the second Pod is not Ready.
            sent = 0
            deadline = time.monotonic() + POD_TIMEOUT
            while True:
                served = _count(namespace, first) - first_count
                second_pod = _pod(namespace, second)
                if _condition(second_pod, "Ready").get("status") == "True":
                    break
                assert served == sent, "A worker that is not Ready received requests"
                assert time.monotonic() < deadline, f"{second} did not become Ready"
                _expect_status(completion(), 200)
                sent += 1
                time.sleep(0.5)

            # The frontend Pod was running, so the operator had to ask it.
            assert {"conditionType": GATE} in second_pod["spec"]["readinessGates"]
            admission = _condition(second_pod, GATE)
            assert admission.get("status") == "True", admission
            assert admission["reason"] == "FrontendsAdmitted", admission

            first_id = _instance_id(namespace, first)
            second_id = _instance_id(namespace, second)
            _eventually_status(lambda: admitted(second_id), 204)
            # The graph has exactly two worker IDs.
            unknown_id = next(i for i in (0, 1, 2) if i not in (first_id, second_id))
            _expect_status(admitted(unknown_id), 503)

            # The first worker keeps serving while the frontend observes the change.
            deadline = time.monotonic() + 60
            while _count(namespace, second) == 0:
                assert (
                    time.monotonic() < deadline
                ), "Released worker received no requests"
                _expect_status(completion(), 200)
                time.sleep(0.2)
    except Exception:
        _diagnostics(namespace, run)
        raise
    finally:
        _kubectl(
            namespace,
            "delete",
            "dynamographdeployment,configmap",
            "-l",
            f"{TEST_LABEL}={run}",
            "--ignore-not-found",
            "--wait=false",
        )
