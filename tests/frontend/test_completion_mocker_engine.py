# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Parallelization: Hermetic test (xdist-safe via dynamic ports).
# Tested on: Linux (Ubuntu 24.04 container), Intel(R) Core(TM) i9-14900K, 32 vCPU.
# post_merge wall time:
# - Serialized: 97.29s.
# - Parallel (-n auto): 30.29s (67.00s saved, 3.21x).
# GPU Requirement: gpu_0 (CPU-only, mocker does not use GPU)

from __future__ import annotations

import logging
import time
from typing import Any, Dict

import pytest
import requests

from tests.frontend.conftest import MockerWorkerProcess, wait_for_http_completions_ready
from tests.utils.constants import QWEN
from tests.utils.managed_process import DynamoFrontendProcess
from tests.utils.prometheus import find_metric_samples

logger = logging.getLogger(__name__)

TEST_MODEL = QWEN

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu_0,  # Mocker is CPU-only (no GPU required)
    pytest.mark.post_merge,
    pytest.mark.parallel,
    pytest.mark.model(TEST_MODEL),
]


def _send_completion_request(
    payload: Dict[str, Any],
    frontend_port: int,
    timeout: int = 180,
) -> requests.Response:
    """Send a text completion request"""

    headers = {"Content-Type": "application/json"}
    print(f"Sending request: {time.time()}")

    response = requests.post(
        f"http://localhost:{frontend_port}/v1/completions",
        headers=headers,
        json=payload,
        timeout=timeout,
    )
    return response


def test_completion_string_prompt(start_services_with_mocker) -> None:
    frontend_port = start_services_with_mocker
    payload: Dict[str, Any] = {
        "model": TEST_MODEL,
        "prompt": "Tell me about Mars",
        "max_tokens": 2000,
    }

    response = _send_completion_request(payload, frontend_port)

    assert response.status_code == 200, (
        f"Completion request failed with status "
        f"{response.status_code}: {response.text}"
    )


def test_completion_empty_array_prompt(start_services_with_mocker) -> None:
    frontend_port = start_services_with_mocker
    payload: Dict[str, Any] = {
        "model": TEST_MODEL,
        "prompt": [],
        "max_tokens": 2000,
    }

    response = _send_completion_request(payload, frontend_port)

    assert response.status_code == 400, (
        f"Completion request should failed with status 400 but got"
        f"{response.status_code}: {response.text}"
    )


def test_completion_single_element_array_prompt(start_services_with_mocker) -> None:
    frontend_port = start_services_with_mocker
    payload: Dict[str, Any] = {
        "model": TEST_MODEL,
        "prompt": ["Tell me about Mars"],
        "max_tokens": 2000,
    }

    response = _send_completion_request(payload, frontend_port)

    assert response.status_code == 200, (
        f"Completion request failed with status "
        f"{response.status_code}: {response.text}"
    )


def test_completion_multi_element_array_prompt(start_services_with_mocker) -> None:
    frontend_port = start_services_with_mocker
    payload: Dict[str, Any] = {
        "model": TEST_MODEL,
        "prompt": [
            "Tell me about Mars",
            "Tell me about Ceres",
            "Tell me about Jupiter",
        ],
        "max_tokens": 300,
    }

    response = _send_completion_request(payload, frontend_port)
    response_data = response.json()

    assert response.status_code == 200, (
        f"Completion request failed with status "
        f"{response.status_code}: {response.text}"
    )

    expected_choices = len(payload.get("prompt"))  # type: ignore
    choices = len(response_data.get("choices", []))

    assert (
        expected_choices == choices
    ), f"Expected {expected_choices} choices, got {choices}"


@pytest.fixture(scope="function")
def start_services_with_small_worker_limit(
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports,
    predownload_tokenizers,
):
    """Frontend and mocker worker on TCP; only the worker has a 4 KiB frame limit."""
    ports = dynamo_dynamic_ports
    with DynamoFrontendProcess(
        request,
        frontend_port=ports.frontend_port,
        extra_env={
            "DYN_REQUEST_PLANE": "tcp",
            "DYN_TCP_MAX_MESSAGE_SIZE": "33554432",
            "DYN_RESPONSE_STREAM_ESTABLISH_TIMEOUT_SECS": "5",
        },
    ):
        with MockerWorkerProcess(
            request,
            TEST_MODEL,
            ports.frontend_port,
            ports.system_ports[0],
            extra_env={"DYN_REQUEST_PLANE": "tcp", "DYN_TCP_MAX_MESSAGE_SIZE": "4096"},
        ):
            wait_for_http_completions_ready(
                frontend_port=ports.frontend_port, model=TEST_MODEL
            )
            yield ports.frontend_port


def _tcp_request_bytes_sent(frontend_port: int) -> float:
    metrics = requests.get(f"http://localhost:{frontend_port}/metrics", timeout=10)
    metrics.raise_for_status()
    samples = find_metric_samples(metrics.text, "dynamo_transport_tcp_bytes_sent_total")
    assert samples, "frontend TCP send counter is missing"
    return sum(samples)


@pytest.mark.pre_merge
def test_completion_over_worker_frame_limit_returns_413(
    start_services_with_small_worker_limit,
) -> None:
    frontend_port = start_services_with_small_worker_limit
    oversized: Dict[str, Any] = {
        "model": TEST_MODEL,
        "prompt": "hello " * 2000,
        "max_tokens": 4,
    }

    bytes_before = _tcp_request_bytes_sent(frontend_port)
    response = _send_completion_request(oversized, frontend_port, timeout=30)

    assert response.status_code == 413, response.text
    assert "Request payload is too large" in response.text
    # Verify the frontend sent the oversized request to the worker.
    bytes_after_rejection = _tcp_request_bytes_sent(frontend_port)
    assert bytes_after_rejection > bytes_before

    # The rejection must not take the sole worker out of rotation.
    small: Dict[str, Any] = {"model": TEST_MODEL, "prompt": "hello", "max_tokens": 4}
    response = _send_completion_request(small, frontend_port, timeout=30)

    assert response.status_code == 200, response.text
    # The follow-up should send more TCP bytes to the same worker.
    assert _tcp_request_bytes_sent(frontend_port) > bytes_after_rejection
