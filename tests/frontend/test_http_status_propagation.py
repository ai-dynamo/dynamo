# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end client-error propagation checks for a Python engine.

The tests launch a real worker/frontend pair and prove that typed HTTP and
SSRF policy failures survive the TCP/etcd request plane as 4xx responses.
The SSRF case also guards the network boundary with a connection canary.
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Generator

import pytest
import requests

from tests.frontend.test_request_tracing_logs import parse_jsonl_logs, read_log_file
from tests.utils.managed_process import DynamoFrontendProcess, ManagedProcess
from tests.utils.network_canary import (
    ConnectionCanary,
    assert_blocked_url_refused,
    running_canary,
)
from tests.utils.port_utils import ServicePorts

MODEL_NAME = "test-http-status-prop"
ENDPOINT_PATH = "test.http_status_prop.generate"
PASSTHROUGH_MODEL_NAME = "test-http-status-prop-passthrough"
PASSTHROUGH_ENDPOINT_PATH = "test.http_status_prop.generate_passthrough"
EXPECTED_STATUS = 415
BACKEND_MESSAGE = "unsupported-media-via-wire"
EXPECTED_MESSAGE = "Unsupported Media Type"
UNCLASSIFIED_MODELS = {
    path: f"test-http-status-prop-unclassified-{path}"
    for path in ("pull", "push", "on_call")
}
UNCLASSIFIED_MESSAGE = "intentional unclassified failure"

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.integration,
    pytest.mark.gpu_0,
]


class _WorkerProcess(ManagedProcess):
    def __init__(
        self, request, *, frontend_port: int, extra_env: dict[str, str]
    ) -> None:
        env = os.environ.copy()
        env["DYN_MM_ALLOW_INTERNAL"] = "0"
        env["DYN_LOGGING_JSONL"] = "1"
        env.update(extra_env)
        super().__init__(
            command=["python3", "-m", "tests.frontend.http_status_propagation_worker"],
            health_check_urls=[
                (f"http://localhost:{frontend_port}/v1/models", self._model_listed)
            ],
            timeout=60,
            display_output=True,
            terminate_all_matching_process_names=False,
            straggler_commands=["-m tests.frontend.http_status_propagation_worker"],
            log_dir=f"{request.node.name}_worker",
            env=env,
        )

    @staticmethod
    def _model_listed(response: requests.Response) -> bool:
        try:
            if response.status_code != 200:
                return False
            data = response.json()
        except (ValueError, KeyError):
            return False
        # Ready only when both models have been registered and advertised
        listed = {m.get("id") for m in data.get("data", [])}
        return {
            MODEL_NAME,
            PASSTHROUGH_MODEL_NAME,
            *UNCLASSIFIED_MODELS.values(),
        } <= listed


@pytest.fixture(scope="function")
def services_with_worker(
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports: ServicePorts,
) -> Generator[tuple[int, ManagedProcess], None, None]:
    _ = runtime_services_dynamic_ports
    frontend_port = dynamo_dynamic_ports.frontend_port
    params = getattr(request.node, "callspec", None)
    params = params.params if params is not None else {}
    lifecycle = params.get("lifecycle", False)
    extra_env = {
        "DYN_MM_ALLOW_INTERNAL": "0",
        "DYN_LOGGING_JSONL": "1",
        "DYN_LIFECYCLE_TRACE_ENABLED": "1" if lifecycle else "0",
        "DYN_LOGGING_SPAN_EVENTS": "1" if lifecycle else "0",
    }
    with DynamoFrontendProcess(
        request,
        frontend_port=frontend_port,
        extra_args=["--discovery-backend", "etcd", "--request-plane", "tcp"],
        # JSONL logging is what forwards `x-request-id` to the worker.
        extra_env=extra_env,
        terminate_all_matching_process_names=False,
    ):
        with _WorkerProcess(
            request,
            frontend_port=frontend_port,
            extra_env={**extra_env, "DYN_LOG": params.get("worker_log", "info")},
        ) as worker:
            yield frontend_port, worker


@pytest.fixture(scope="function")
def services(services_with_worker) -> int:
    return services_with_worker[0]


@pytest.fixture
def outbound_canary() -> Generator[ConnectionCanary, None, None]:
    with running_canary() as server:
        yield server


def test_http_status_propagates_through_wire(services: int) -> None:
    response = requests.post(
        f"http://localhost:{services}/v1/chat/completions",
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "hello"}],
        },
        timeout=30,
    )
    assert response.status_code == EXPECTED_STATUS, response.text
    assert response.json() == {
        "message": EXPECTED_MESSAGE,
        "type": EXPECTED_MESSAGE,
        "code": EXPECTED_STATUS,
    }
    assert BACKEND_MESSAGE not in response.text


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    ("path", "lifecycle", "worker_log"),
    [
        ("pull", False, "info"),
        ("push", False, "info"),
        ("on_call", False, "info"),
        ("pull", True, "warn"),
        ("on_call", True, "warn"),
        ("pull", True, "info"),
    ],
)
def test_unclassified_worker_error_log_has_request_context(
    services_with_worker, path: str, lifecycle: bool, worker_log: str
) -> None:
    """The worker's unclassified-exception ERROR carries the request's IDs."""
    frontend_port, worker = services_with_worker
    x_request_id = str(uuid.uuid4())
    response = requests.post(
        f"http://localhost:{frontend_port}/v1/chat/completions",
        headers={"x-request-id": x_request_id},
        json={
            "model": UNCLASSIFIED_MODELS[path],
            "messages": [{"role": "user", "content": "hello"}],
        },
        timeout=30,
    )
    assert response.status_code == 500, response.text

    deadline = time.monotonic() + 10
    while True:
        errors = [
            entry
            for entry in parse_jsonl_logs(read_log_file(worker))
            if entry.get("message") == "Python engine raised an unclassified exception"
            and UNCLASSIFIED_MESSAGE in entry.get("error", "")
        ]
        if errors or time.monotonic() > deadline:
            break
        time.sleep(0.2)
    assert len(errors) == 1, errors
    assert errors[0].get("x_request_id") == x_request_id, errors[0]
    assert errors[0].get("trace_id"), errors[0]
    assert errors[0].get("span_id"), errors[0]

    if lifecycle and worker_log == "info":
        entries = parse_jsonl_logs(read_log_file(worker))
        for event in ("SPAN_FIRST_ENTRY", "SPAN_CLOSED"):
            dispatch = [
                entry
                for entry in entries
                if entry.get("message") == event
                and entry.get("span_name") == "request.dispatch"
                and entry.get("x_request_id") == x_request_id
            ]
            assert len(dispatch) == 1, dispatch
            assert dispatch[0].get("trace_id") == errors[0]["trace_id"], dispatch[0]


@pytest.mark.timeout(120)
def test_python_backend_ssrf_rejection_is_4xx_with_zero_egress(
    services: int,
    outbound_canary: ConnectionCanary,
) -> None:
    """Python's batch loader must reject a blocked URL before any connection.

    The ModelInput.Text endpoint bypasses Rust media preprocessing, so the
    rejection comes from the Python loader in the worker.
    """
    response = requests.post(
        f"http://localhost:{services}/v1/chat/completions",
        json={
            "model": PASSTHROUGH_MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this image"},
                        {
                            "type": "image_url",
                            "image_url": {"url": outbound_canary.blocked_url()},
                        },
                    ],
                }
            ],
        },
        timeout=30,
    )

    assert_blocked_url_refused(response, outbound_canary, "is in a blocked range")


@pytest.mark.timeout(30)
def test_outbound_canary_counts_a_real_connection(
    outbound_canary: ConnectionCanary,
) -> None:
    """Prove the shared canary records a real connection."""
    assert outbound_canary.connection_count == 0

    outbound_canary.touch()

    assert outbound_canary.await_connection() == 1
