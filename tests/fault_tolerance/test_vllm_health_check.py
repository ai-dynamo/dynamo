# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import os
import subprocess
import threading
import time
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError

import pytest
import requests

from dynamo.common.engine_monitor import (
    ENGINE_HEALTH_CHECK_INTERVAL,
    ENGINE_HEALTH_CHECK_INTERVAL_ENV,
)
from tests.utils.constants import FAULT_TOLERANCE_MODEL_NAME
from tests.utils.device import get_default_vllm_block_size
from tests.utils.http_checks import check_health_ready, check_models_api
from tests.utils.managed_process import DynamoFrontendProcess, ManagedProcess
from tests.utils.payloads import completions_response_handler
from tests.utils.port_utils import ServicePorts

logger = logging.getLogger(__name__)

pytestmark = [
    pytest.mark.fault_tolerance,
    pytest.mark.vllm,
]

# After its engine core dies, a worker must stop reporting ready within two
# engine health-check intervals and exit on its own, and the frontend must fail
# new requests instead of holding them.
UNREADY_DEADLINE_S = 2 * ENGINE_HEALTH_CHECK_INTERVAL
REQUEST_STATUS_DEADLINE_S = 45
WORKER_EXIT_DEADLINE_S = 10


class DynamoWorkerProcess(ManagedProcess):
    """Process manager for Dynamo worker with vLLM backend"""

    def __init__(
        self,
        request,
        worker_id: str,
        *,
        frontend_port: int,
        system_port: int,
    ):
        self.worker_id = worker_id

        command = [
            "python3",
            "-m",
            "dynamo.vllm",
            "--model",
            FAULT_TOLERANCE_MODEL_NAME,
            "--enforce-eager",
            "--max-model-len",
            "8192",
            "--block-size",
            str(get_default_vllm_block_size()),
        ]

        # Set debug logging environment
        env = os.environ.copy()
        # The passive test's deadline is derived from this interval.
        env[ENGINE_HEALTH_CHECK_INTERVAL_ENV] = str(ENGINE_HEALTH_CHECK_INTERVAL)
        env["DYN_LOG"] = "debug"
        env["DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS"] = '["generate"]'
        env["DYN_SYSTEM_PORT"] = str(system_port)

        # TODO: Have the managed process take a command name explicitly to distinguish
        #       between processes started with the same command.
        log_dir = f"{request.node.name}_{worker_id}"

        super().__init__(
            command=command,
            env=env,
            health_check_urls=[
                (f"http://localhost:{frontend_port}/v1/models", check_models_api),
                (f"http://localhost:{system_port}/health", check_health_ready),
            ],
            timeout=300,
            display_output=True,
            terminate_all_matching_process_names=False,
            stragglers=["VLLM::EngineCore"],
            straggler_commands=["-m dynamo.vllm"],
            log_dir=log_dir,
        )

    def get_pid(self) -> int | None:
        """Get the PID of the worker process"""
        return self.proc.pid if hasattr(self, "proc") and self.proc else None


def send_completion_request(
    prompt: str, max_tokens: int, *, frontend_port: int, timeout: int = 120
) -> requests.Response:
    """Send a completion request to the frontend"""
    payload = {
        "model": FAULT_TOLERANCE_MODEL_NAME,
        "prompt": prompt,
        "max_tokens": max_tokens,
    }

    headers = {"Content-Type": "application/json"}

    logger.info(
        f"Sending completion request with prompt: '{prompt[:50]}...' and max_tokens: {max_tokens}"
    )

    try:
        response = requests.post(
            f"http://localhost:{frontend_port}/v1/completions",
            headers=headers,
            json=payload,
            timeout=timeout,
        )
        logger.info(f"Received response with status code: {response.status_code}")
        return response
    except requests.exceptions.Timeout:
        logger.error(f"Request timed out after {timeout} seconds")
        raise
    except requests.exceptions.RequestException as e:
        logger.error(f"Request failed with error: {e}")
        raise


def seconds_until_unready(health_url: str, since: float, timeout_s: float) -> float:
    """Poll a worker's /health until it stops reporting ready.

    Returns the seconds elapsed since the monotonic time ``since``. A refused
    or dropped connection counts as not ready: the worker may already have
    exited. A request that times out does not count; polling continues.
    """
    deadline = since + timeout_s
    while time.monotonic() < deadline:
        try:
            response = requests.get(health_url, timeout=1)
        except requests.exceptions.Timeout:
            continue
        except requests.exceptions.ConnectionError:
            return time.monotonic() - since
        if not check_health_ready(response):
            return time.monotonic() - since
        time.sleep(0.1)
    pytest.fail(f"{health_url} still reported ready after {timeout_s} s")


def watch_exit(proc: subprocess.Popen) -> Future[float]:
    """Return a future that a background thread resolves to the monotonic
    time ``proc`` exits, so a slow request cannot hide a late exit."""
    exited: Future[float] = Future()

    def poll() -> None:
        while proc.poll() is None:
            time.sleep(0.05)
        exited.set_result(time.monotonic())

    threading.Thread(target=poll, daemon=True).start()
    return exited


@pytest.mark.gpu_1
@pytest.mark.xpu_1
@pytest.mark.e2e
@pytest.mark.model(FAULT_TOLERANCE_MODEL_NAME)
@pytest.mark.nightly
@pytest.mark.timeout(160)  # 3x average (~50s)
@pytest.mark.skip(reason="Flaky, temporarily disabled")
def test_vllm_health_check_active(
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports: ServicePorts,
):
    """
    End-to-end test for worker fault tolerance with migration support.

    This test verifies that when a worker is killed during request processing,
    the system can handle the failure gracefully and migrate the request to
    another worker.
    """

    # Step 1: Start the frontend
    logger.info("Starting frontend...")
    frontend_port = dynamo_dynamic_ports.frontend_port
    system_port = dynamo_dynamic_ports.system_ports[0]
    with DynamoFrontendProcess(request, frontend_port=frontend_port):
        logger.info("Frontend started.")

        # Step 2: Start a worker
        logger.info("Starting worker...")
        with DynamoWorkerProcess(
            request,
            "decode",
            frontend_port=frontend_port,
            system_port=system_port,
        ) as worker:
            logger.info(f"Worker PID: {worker.get_pid()}")

            time.sleep(12)  # Give the model some time to get started.

            # Step 3: Send a test request to prove the worker is live.
            test_response = send_completion_request(
                "Who are you?", 100, frontend_port=frontend_port, timeout=60
            )
            completions_response_handler(test_response)
            logger.info("Test request completed successfully")

            # Step 4: Find and kill vLLM engine processes to force the EngineDeadError condition.
            children = worker.subprocesses()
            logger.info(f"Worker children: {[child.pid for child in children]}")
            for child in children:
                cmdline = child.cmdline()
                if len(cmdline) > 0 and cmdline[0] == "VLLM::EngineCore":
                    logger.warning(
                        f"Killing vLLM engine process {{ pid: {child.pid}, cmdline: '{' '.join(cmdline)}' }}"
                    )
                    child.kill()
                    break

            time.sleep(2)  # Give some time for the worker to stabilize

            # Step 5: Send a request triggering the handler to shutdown everything.
            test_response = send_completion_request(
                "How old are you?", 100, frontend_port=frontend_port, timeout=60
            )
            logger.error(f"Test request failed: {test_response}")

            # Step 6: Ensure the worker process has been stopped as a result of the EngineDeadError condition.
            if worker.is_running():
                pytest.fail(
                    "Worker should not be running after killing vLLM engine process."
                )


@pytest.mark.gpu_1
@pytest.mark.xpu_1
@pytest.mark.e2e
@pytest.mark.model(FAULT_TOLERANCE_MODEL_NAME)
@pytest.mark.nightly
@pytest.mark.timeout(160)  # 3x average (~50s)
def test_vllm_health_check_passive(
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports: ServicePorts,
    predownload_models,
):
    """
    Kill an idle worker's vLLM engine core and check what the engine monitor
    does: /health stops reporting ready within two health-check intervals, the
    frontend fails a new request instead of holding it, and the worker exits
    with the engine monitor's exit code.
    """

    # Step 1: Start the frontend
    logger.info("Starting frontend...")
    frontend_port = dynamo_dynamic_ports.frontend_port
    system_port = dynamo_dynamic_ports.system_ports[0]
    with DynamoFrontendProcess(request, frontend_port=frontend_port):
        logger.info("Frontend started.")

        # Step 2: Start a worker
        logger.info("Starting worker...")
        with DynamoWorkerProcess(
            request,
            "decode",
            frontend_port=frontend_port,
            system_port=system_port,
        ) as worker:
            logger.info(f"Worker PID: {worker.get_pid()}")

            time.sleep(12)  # Give the model some time to get started.

            # Step 3: Send a test request to prove the worker is live.
            test_response = send_completion_request(
                "Who are you?", 100, frontend_port=frontend_port, timeout=60
            )
            completions_response_handler(test_response)
            logger.info("Test request completed successfully")

            # Step 4: Find and kill vLLM engine processes to force the EngineDeadError condition.
            children = worker.subprocesses()
            logger.info(f"Worker children: {[child.pid for child in children]}")
            killed_at = None
            for child in children:
                cmdline = child.cmdline()
                if len(cmdline) > 0 and cmdline[0] == "VLLM::EngineCore":
                    logger.warning(
                        f"Killing vLLM engine process {{ pid: {child.pid}, cmdline: '{' '.join(cmdline)}' }}"
                    )
                    child.kill()
                    killed_at = time.monotonic()
                    break
            assert killed_at is not None, "worker has no VLLM::EngineCore child"
            worker_exit = watch_exit(worker.proc)

            # Step 5: /health stops reporting ready within two health-check intervals.
            unready_after = seconds_until_unready(
                f"http://localhost:{system_port}/health",
                killed_at,
                timeout_s=WORKER_EXIT_DEADLINE_S,
            )
            logger.info(
                "/health stopped reporting ready %.2f s after the kill", unready_after
            )
            assert unready_after <= UNREADY_DEADLINE_S, (
                f"/health reported ready for {unready_after:.2f} s after the engine "
                f"core died; the limit is {UNREADY_DEADLINE_S} s"
            )

            # Step 6: With the worker shutting down, the frontend fails a new
            # request instead of holding it: 503 when it cannot reach the
            # worker, or 404 if it has already dropped the worker's model.
            try:
                response = send_completion_request(
                    "How old are you?",
                    16,
                    frontend_port=frontend_port,
                    timeout=REQUEST_STATUS_DEADLINE_S,
                )
            except requests.exceptions.Timeout:
                pytest.fail(
                    f"Request hung for {REQUEST_STATUS_DEADLINE_S} s after the "
                    "engine core died."
                )
            assert response.status_code in (404, 503), (
                f"request after the engine core died returned "
                f"{response.status_code}: {response.text[:200]}"
            )

            # Step 7: The worker exits on its own, timed from the kill.
            remaining = killed_at + WORKER_EXIT_DEADLINE_S - time.monotonic()
            try:
                exited_at = worker_exit.result(timeout=max(remaining, 0))
            except FutureTimeoutError:
                pytest.fail(
                    f"Worker still running {WORKER_EXIT_DEADLINE_S} s after its "
                    "vLLM engine core was killed."
                )
            exit_after = exited_at - killed_at
            logger.info(
                "Worker exited %.2f s after the kill with code %s",
                exit_after,
                worker.proc.returncode,
            )
            assert exit_after <= WORKER_EXIT_DEADLINE_S, (
                f"Worker exited {exit_after:.2f} s after its vLLM engine core was "
                f"killed; the limit is {WORKER_EXIT_DEADLINE_S} s"
            )
            # The engine monitor exits with 1 (os._exit(1)); a signal or a
            # clean exit means something else stopped the worker.
            assert worker.proc.returncode == 1, (
                f"worker exited with code {worker.proc.returncode}, not the "
                "engine monitor's exit code 1"
            )
