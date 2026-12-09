# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end client-error propagation checks for a Python engine.

The tests launch a real worker/frontend pair and prove that typed HTTP and
SSRF policy failures survive the TCP/etcd request plane as 4xx responses,
and that a typed exception gets the same status whether the handler raises it
when called or on the first advance of its generator.
The SSRF case also guards the network boundary with a connection canary.
"""

from __future__ import annotations

import os
import time
from typing import Generator

import pytest
import requests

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
TYPED_MODEL_NAME = "test-http-status-prop-typed"
TYPED_ENDPOINT_PATH = "test.http_status_prop.generate_typed"
# Default of DYN_HTTP_OVERLOAD_STATUS_CODE, which this test leaves unset.
OVERLOAD_STATUS = 529
# After a worker overload the router refuses that worker itself for 1 s
# (`REQUEST_PATH_OVERLOAD_COOLDOWN`); waiting it out sends the next case to the worker.
OVERLOAD_LEASE_WAIT_S = 1.5
# A pre-stream rejection outside the request-scoped classes marks the worker
# down for `DYN_RUNTIME_INHIBITED_DURATION_SECS`, which the fixture pins to 5 s.
INHIBIT_WAIT_S = 5.5

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.integration,
    pytest.mark.gpu_0,
]


class _WorkerProcess(ManagedProcess):
    def __init__(self, request, *, frontend_port: int) -> None:
        env = os.environ.copy()
        env["DYN_MM_ALLOW_INTERNAL"] = "0"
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
        # Ready only when all models have been registered and advertised
        listed = {m.get("id") for m in data.get("data", [])}
        return {MODEL_NAME, PASSTHROUGH_MODEL_NAME, TYPED_MODEL_NAME} <= listed


@pytest.fixture(scope="function")
def services(
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports: ServicePorts,
) -> Generator[int, None, None]:
    _ = runtime_services_dynamic_ports
    frontend_port = dynamo_dynamic_ports.frontend_port
    with DynamoFrontendProcess(
        request,
        frontend_port=frontend_port,
        extra_args=["--discovery-backend", "etcd", "--request-plane", "tcp"],
        extra_env={
            "DYN_MM_ALLOW_INTERNAL": "0",
            "DYN_RUNTIME_INHIBITED_DURATION_SECS": "5",
        },
        terminate_all_matching_process_names=False,
    ):
        with _WorkerProcess(request, frontend_port=frontend_port):
            yield frontend_port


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
def test_typed_handler_errors_same_status_at_entry_and_first_advance(
    services: int,
) -> None:
    """Every case runs against the same worker, so a case with no wait before
    the next one also proves its rejection did not mark the worker down. The
    entry status and entry generic cases go last: before the stream starts,
    only invalid-request and overload rejections are request-scoped.
    """
    # (content, stream, expected status, seconds to wait before the next case)
    cases = [
        ("entry invalid", False, 400, 0),
        ("entry invalid", True, 400, 0),
        ("advance invalid", False, 400, 0),
        ("entry overload", False, OVERLOAD_STATUS, OVERLOAD_LEASE_WAIT_S),
        ("entry overload", True, OVERLOAD_STATUS, OVERLOAD_LEASE_WAIT_S),
        ("advance overload", False, OVERLOAD_STATUS, OVERLOAD_LEASE_WAIT_S),
        ("advance generic", False, 500, 0),
        ("entry status", False, EXPECTED_STATUS, INHIBIT_WAIT_S),
        ("entry generic", False, 500, 0),
    ]
    mismatches = []
    for content, stream, expected, wait_after in cases:
        response = requests.post(
            f"http://localhost:{services}/v1/chat/completions",
            json={
                "model": TYPED_MODEL_NAME,
                "messages": [{"role": "user", "content": content}],
                "stream": stream,
            },
            timeout=30,
        )
        if response.status_code != expected:
            mismatches.append(
                f"{content!r} stream={stream}: expected {expected}, "
                f"got {response.status_code} {response.text}"
            )
        time.sleep(wait_after)
    assert not mismatches, "\n".join(mismatches)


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
