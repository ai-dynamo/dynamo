# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextlib
import json
import logging
import os
import random
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any, Callable, Optional

import aiohttp
import requests

from dynamo.llm import AisPerfConfig, KvRouter, KvRouterConfig
from dynamo.prometheus_names import frontend_service, name_prefix
from tests.router.helper import (
    assert_event_dumps_equal,
    get_runtime,
    managed_runtime,
    poll_for_worker_instances,
    read_routed_worker_from_stream,
    send_inflight_requests,
    send_request_via_python_kv_router,
    verify_response_timing,
    wait_for_frontend_ready,
    wait_for_indexer_workers_active,
    wait_for_workers_ready,
)
from tests.router.router_process import FrontendRouterProcess, KVRouterProcess
from tests.utils.constants import DynamoPortRange
from tests.utils.port_utils import reserved_ports
from tests.utils.router_logs import (
    parse_kv_event_diagnostics,
    select_kv_event_diagnostics,
    wait_for_kv_event_diagnostics,
)
from tests.utils.router_nvext import parse_sse_json_chunks

if TYPE_CHECKING:
    from tests.conftest import NatsServer

logger = logging.getLogger(__name__)

NUM_REQUESTS = 100
BLOCK_SIZE = 16
MIN_INITIAL_WORKERS_ENV = "DYN_ROUTER_MIN_INITIAL_WORKERS"


@contextlib.contextmanager
def min_initial_workers_env(min_initial_workers: int):
    previous = os.environ.get(MIN_INITIAL_WORKERS_ENV)
    os.environ[MIN_INITIAL_WORKERS_ENV] = str(min_initial_workers)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(MIN_INITIAL_WORKERS_ENV, None)
        else:
            os.environ[MIN_INITIAL_WORKERS_ENV] = previous


def _create_kv_router_with_timeout(
    router_factory: Callable[[], KvRouter],
    num_workers: int,
    engine_workers,
    timeout: int = 120,
) -> KvRouter:
    """Create KvRouter in a daemon thread with worker liveness polling.

    KvRouter() is a blocking Rust FFI call that waits for min_initial_workers
    to register.  If a worker crashes (e.g. port conflict, OOM) the call
    blocks forever because pytest signal-based timeout cannot interrupt
    Rust FFI.  This helper runs the call in a daemon thread and polls
    worker liveness every 2 seconds, raising immediately if a worker dies.
    """
    kv_router = None
    kv_router_error = None

    def _create():
        nonlocal kv_router, kv_router_error
        try:
            kv_router = router_factory()
        except Exception as exc:
            kv_router_error = exc

    # NOTE: On timeout or worker death we raise while the daemon thread may
    # still be blocked inside the uninterruptible KvRouter() FFI call.  This is
    # intentional — daemon threads don't block process exit, and the next test
    # reinitializes etcd/NATS state so residual ZMQ handles are harmless.
    with min_initial_workers_env(num_workers):
        router_thread = threading.Thread(target=_create, daemon=True)
        router_thread.start()

        _router_start = time.monotonic()

        while router_thread.is_alive():
            router_thread.join(timeout=2)
            elapsed = time.monotonic() - _router_start
            if elapsed > timeout:
                raise RuntimeError(
                    f"KvRouter initialization timed out after {elapsed:.0f}s "
                    f"waiting for {num_workers} workers to register."
                )
            if hasattr(engine_workers, "worker_processes"):
                for idx, wp in enumerate(engine_workers.worker_processes):
                    if wp.proc and wp.proc.poll() is not None:
                        raise RuntimeError(
                            f"Worker {idx} exited with code {wp.proc.returncode} "
                            f"while waiting for KvRouter to find "
                            f"{num_workers} workers."
                        )

    if kv_router_error is not None:
        raise kv_router_error

    return kv_router


async def _assert_overlap_scores(
    kv_router,
    token_ids: list[int],
    block_size: int,
    expected_device_blocks: dict[tuple[int, int], int],
    label: str,
):
    scores = await kv_router.get_overlap_scores(token_ids, include_shared=False)

    assert scores["block_size"] == block_size
    assert scores["num_blocks"] == len(token_ids) // block_size
    assert scores["shared_cache"]["enabled"] is False

    rows = {(row["worker_id"], row["dp_rank"]): row for row in scores["workers"]}

    for key, expected in expected_device_blocks.items():
        assert key in rows, f"{label}: missing overlap row for {key}"
        row = rows[key]
        assert (
            row["device_blocks"] == expected
        ), f"{label}: expected {key} device_blocks={expected}, got {row}"
        assert row["host_pinned_extension_blocks"] == 0
        assert row["disk_extension_blocks"] == 0
        assert row["shared_beyond_device_blocks"] is None


########################################################
# Test templates
########################################################


def _test_router_basic(
    engine_workers,
    block_size: int,
    request,
    frontend_port: int,
    test_payload: dict,
    num_requests: int,
    frontend_timeout: int = 120,
    store_backend: str = "etcd",
    request_plane: str = "nats",
    router_mode: str = "kv",
    min_initial_workers: int | None = None,
):
    """Basic router test: start router, wait for workers and send concurrent requests via HTTP frontend.

    Assumes engine_workers are already initialized. This function manages router lifecycle.

    This is a shared test implementation for both mocker and vLLM workers.
    Always waits for workers to be properly registered before sending requests to avoid flakiness.

    Supports any router_mode (defaults to "kv" for existing callers).
    block_size is only sent to the frontend CLI when router_mode is "kv".

    Args:
        engine_workers: Backend worker instance ({MockerProcess, VLLMProcess, TRTLLMProcess}) (already initialized with __enter__())
        block_size: Block size for KV cache
        request: Pytest request fixture for managing resources
        frontend_port: Port to start the frontend HTTP server on
        test_payload: Test payload to send to /v1/chat/completions
        num_requests: Number of concurrent requests to send
        frontend_timeout: Timeout for frontend readiness check (default: 120s)
        store_backend: Storage backend to use ("etcd" or "file"). Defaults to "etcd".
        request_plane: Request plane to use ("nats", "tcp"). Defaults to "nats".
        router_mode: Router mode ("kv", "round-robin", "random", "direct"). Defaults to "kv".
        min_initial_workers: Optional frontend startup worker gate. Defaults to None.

    Raises:
        AssertionError: If requests fail or frontend doesn't become ready
        TimeoutError: If frontend doesn't become ready within timeout
    """
    with FrontendRouterProcess(
        request,
        block_size,
        frontend_port,
        engine_workers.namespace,
        store_backend,
        request_plane=request_plane,
        router_mode=router_mode,
        min_initial_workers=min_initial_workers,
    ):
        # Start router frontend
        logger.info(
            f"Starting frontend --router-mode {router_mode} on port {frontend_port}"
        )

        frontend_url = f"http://localhost:{frontend_port}"

        # Always wait for workers to register with frontend to avoid flakiness
        logger.info("Waiting for workers to register with frontend...")
        asyncio.run(
            wait_for_frontend_ready(
                frontend_url=frontend_url,
                expected_num_workers=engine_workers.num_workers,
                timeout=frontend_timeout,
                engine_workers=engine_workers,
                store_backend=store_backend,
                request_plane=request_plane,
            )
        )

        # Send concurrent requests to the frontend
        logger.info(f"Sending {num_requests} concurrent requests to frontend...")
        asyncio.run(
            send_inflight_requests(
                [f"{frontend_url}/v1/chat/completions"],
                test_payload,
                num_requests,
            )
        )

        logger.info(f"Successfully completed {num_requests} requests")


def _test_kv_event_publisher_disabled_diagnostic(
    *,
    frontend,
    engine_workers,
    diagnostic_workers,
    frontend_port: int,
    test_payload: dict,
    model_name: str,
    expected_worker_role: str,
    expected_requirement: str,
    expected_rank_count: int,
    unexpected_worker_roles: tuple[str, ...] = (),
    expected_total_diagnostics: int = 1,
    store_backend: str = "etcd",
    request_plane: str = "tcp",
):
    """Assert an explicit disabled publisher is diagnosed without blocking serving."""

    worker_groups = (
        list(engine_workers)
        if isinstance(engine_workers, (list, tuple))
        else [engine_workers]
    )
    expected_num_workers = sum(group.num_workers for group in worker_groups)

    async def discover_diagnostic_worker_ids() -> set[int]:
        runtime = get_runtime(
            store_backend=store_backend,
            request_plane=request_plane,
        )
        try:
            endpoint = runtime.endpoint(
                f"{diagnostic_workers.namespace}."
                f"{diagnostic_workers.component_name}.generate"
            )
            return set(
                await poll_for_worker_instances(
                    endpoint,
                    diagnostic_workers.num_workers,
                )
            )
        finally:
            runtime.shutdown()

    expected_worker_ids = asyncio.run(discover_diagnostic_worker_ids())
    expected_serving_endpoint = (
        f"{diagnostic_workers.namespace}/{diagnostic_workers.component_name}/generate"
    )
    expected_dp_ranks = ",".join(str(rank) for rank in range(expected_rank_count))

    frontend_url = f"http://localhost:{frontend_port}"
    asyncio.run(
        wait_for_frontend_ready(
            frontend_url=frontend_url,
            expected_num_workers=expected_num_workers,
            timeout=120,
            test_payload=test_payload,
            engine_workers=worker_groups,
            store_backend=store_backend,
            request_plane=request_plane,
        )
    )

    diagnostics = wait_for_kv_event_diagnostics(
        frontend,
        diagnostic_code="kv_event_publisher_disabled",
        expected_count=expected_total_diagnostics,
        worker_role=expected_worker_role,
        timeout_s=10,
    )
    diagnostic = diagnostics[-1]
    assert diagnostic.model == model_name
    assert diagnostic.worker_role == expected_worker_role
    assert diagnostic.requirement == expected_requirement
    assert diagnostic.worker_id in expected_worker_ids
    assert diagnostic.serving_endpoint == expected_serving_endpoint
    assert diagnostic.kv_event_publishing_enabled is False
    assert diagnostic.waited_ms == 0
    assert diagnostic.rank_count == expected_rank_count
    assert diagnostic.dp_ranks == expected_dp_ranks

    async def assert_inference_succeeds() -> None:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{frontend_url}/v1/chat/completions",
                json=test_payload,
            ) as response:
                body = await response.text()
                assert response.status == 200, (
                    "inference must continue when KV event publishing is disabled; "
                    f"status={response.status}, body={body}"
                )

    asyncio.run(assert_inference_succeeds())

    final_diagnostics = parse_kv_event_diagnostics(frontend.read_logs())
    disabled_diagnostics = select_kv_event_diagnostics(
        final_diagnostics,
        diagnostic_code="kv_event_publisher_disabled",
    )
    assert len(disabled_diagnostics) == expected_total_diagnostics, (
        "expected exactly one disabled-publisher diagnostic per worker lifecycle "
        f"after successful inference, got {disabled_diagnostics}"
    )
    for worker_role in unexpected_worker_roles:
        for diagnostic_code in (
            "kv_event_publisher_disabled",
            "kv_event_source_not_observed",
        ):
            unexpected = select_kv_event_diagnostics(
                final_diagnostics,
                diagnostic_code=diagnostic_code,
                worker_role=worker_role,
            )
            assert not unexpected, (
                f"worker role {worker_role!r} does not require KV events, but "
                f"emitted {diagnostic_code!r} diagnostics: {unexpected}"
            )


def _test_router_override_router_config(
    endpoint: str,
    engine_workers,
    request,
    frontend_port: int,
    test_payload: dict,
    num_requests: int,
    cpu_count_file: str,
    gpu_count_file: str,
    block_size: int = BLOCK_SIZE,
    frontend_timeout: int = 120,
    store_backend: str = "etcd",
    request_plane: str = "nats",
):
    """Test that router config overrides are honoured by the frontend by starting frontend
    with different router config and expect getting results aligning with the router config
    set by the workers, note that a specific mock worker is used for this test.

    The frontend is started with --router-mode round-robin.

    Workers must already be started with CUDA_VISIBLE_DEVICES="" (CPU) and "0" (GPU)
    and must call register_model(..., router_config=RouterConfig(RouterMode.DeviceAwareWeighted)),
    this configures the router to use device-aware-weighted routing.

    With the default cuda-to-cpu ratio of 8, sequential requests all go to the GPU worker because
    allowed_cpu_inflight = gpu_inflight / 8 = 0, so the CPU worker receives nothing.

    Args:
        endpoint: Dotted endpoint path (e.g. "namespace.component.generate") used to
            poll discovery for worker instance registration before starting the frontend.
        engine_workers: Backend worker instance already initialized with __enter__().
            Must expose .namespace and .num_workers.
        request: Pytest request fixture for managing resources.
        frontend_port: Port to start the HTTP frontend on.
        test_payload: Payload sent to /v1/chat/completions.
        num_requests: Number of sequential requests to send.
        cpu_count_file: Path to the file where the CPU worker writes its request count.
        gpu_count_file: Path to the file where the GPU worker writes its request count.
        block_size: KV-cache block size (ignored for device-aware-weighted, kept for
            interface consistency).
        frontend_timeout: Seconds to wait for the frontend to become ready.
        store_backend: "etcd" or "file".
        request_plane: "nats" or "tcp".

    Raises:
        AssertionError: If routing distribution does not match expectations.
    """

    def _read_count(path: str) -> int:
        try:
            text = open(path).read().strip()
            return int(text) if text else 0
        except (OSError, ValueError):
            return 0

    with FrontendRouterProcess(
        request,
        block_size,
        frontend_port,
        engine_workers.namespace,
        store_backend,
        request_plane=request_plane,
        router_mode="round-robin",
    ):
        frontend_url = f"http://localhost:{frontend_port}"

        # Use endpoint polling to make sure all workers are ready before proceeding,
        # the helper functions will send requests for liveness check which may
        # affect counting if workers are partially ready.
        runtime = get_runtime(store_backend, request_plane)
        endpoint_obj = runtime.endpoint(endpoint)
        asyncio.run(
            poll_for_worker_instances(
                endpoint_obj, engine_workers.num_workers, frontend_timeout
            )
        )

        logger.info("Waiting for workers to register with frontend...")
        asyncio.run(
            wait_for_frontend_ready(
                frontend_url=frontend_url,
                expected_num_workers=engine_workers.num_workers,
                timeout=frontend_timeout,
                engine_workers=engine_workers,
                store_backend=store_backend,
                request_plane=request_plane,
            )
        )

        logger.info(
            f"Sending {num_requests} requests via device-aware-weighted routing..."
        )
        asyncio.run(
            send_inflight_requests(
                [f"{frontend_url}/v1/chat/completions"],
                test_payload,
                num_requests,
            )
        )

    cpu_count = _read_count(cpu_count_file)
    gpu_count = _read_count(gpu_count_file)

    # There is request sent to indicate liveness, so received request count is
    # larger than the number of requests.
    # This test should actually to confirm that no requests are sent to the CPU worker.
    assert (
        gpu_count >= num_requests
    ), f"GPU worker should receive at least {num_requests} requests, got {gpu_count}"
    assert cpu_count == 0, f"CPU worker should receive 0 requests, got {cpu_count}"
    logger.info(
        f"device-aware-weighted routing verified: GPU={gpu_count}, CPU={cpu_count}"
    )


def _test_router_two_routers(
    engine_workers,
    block_size: int,
    request,
    router_ports: list[int],
    test_payload: dict,
    num_requests: int,
    store_backend: str = "etcd",
):
    """Test two KV routers with alternating requests.

    Assumes engine_workers are already initialized. This function manages router lifecycle.

    This test:
    1. Starts two KV routers on different ports
    2. Sends requests alternating between the two routers

    Args:
        engine_workers: Backend workers (mocker/vllm) already initialized with __enter__()
        block_size: Block size for KV cache
        request: Pytest request fixture for managing resources
        router_ports: List of two port numbers for the routers (e.g., [8091, 8092])
        test_payload: Test payload to send to /v1/chat/completions
        num_requests: Number of concurrent requests to send
        store_backend: Storage backend to use ("etcd" or "file"). Defaults to "etcd".
    """
    kv_routers = []

    try:
        # Start two KV routers on different ports
        for i, port in enumerate(router_ports):
            logger.info(f"Starting KV router frontend on port {port}")
            kv_router = KVRouterProcess(
                request,
                block_size,
                port,
                engine_workers.namespace,
                store_backend,
                min_initial_workers=engine_workers.num_workers,
            )
            kv_router.__enter__()
            kv_routers.append(kv_router)

        # Wait for workers to be ready on both routers
        logger.info("Waiting for workers to register with both routers...")
        for i, port in enumerate(router_ports):
            frontend_url = f"http://localhost:{port}"
            logger.info(f"Waiting for router {i} on port {port} to discover workers...")
            asyncio.run(
                wait_for_frontend_ready(
                    frontend_url=frontend_url,
                    expected_num_workers=engine_workers.num_workers,
                    timeout=120,
                    engine_workers=engine_workers,
                    store_backend=store_backend,
                )
            )
        logger.info("Both routers have discovered workers")

        # Build URLs for both routers
        router_urls = [
            f"http://localhost:{port}/v1/chat/completions" for port in router_ports
        ]

        # Send requests concurrently, alternating between routers
        asyncio.run(
            send_inflight_requests(
                router_urls,
                test_payload,
                num_requests,
            )
        )

        logger.info(
            f"Successfully completed {num_requests} requests across {len(router_ports)} routers"
        )

    finally:
        for kv_router in kv_routers:
            kv_router.__exit__(None, None, None)


def _test_session_affinity(
    engine_workers,
    block_size: int,
    request,
    router_ports: list[int],
    test_payload: dict[str, Any],
    store_backend: str = "etcd",
):
    """Verify replica affinity overrides conflicting per-frontend KV placement."""
    with (
        FrontendRouterProcess(
            request,
            block_size,
            router_ports[0],
            engine_workers.namespace,
            store_backend,
            router_mode="kv",
            min_initial_workers=engine_workers.num_workers,
            event_plane="nats",
            session_affinity_ttl_secs=300,
        ),
        FrontendRouterProcess(
            request,
            block_size,
            router_ports[1],
            engine_workers.namespace,
            store_backend,
            router_mode="kv",
            min_initial_workers=engine_workers.num_workers,
            event_plane="nats",
            session_affinity_ttl_secs=300,
        ),
    ):
        urls = [f"http://localhost:{port}/v1/chat/completions" for port in router_ports]

        async def run_test() -> None:
            runtime = get_runtime(store_backend, "nats")
            endpoint = runtime.endpoint(
                f"{engine_workers.namespace}.{engine_workers.component_name}.generate"
            )
            worker_ids = sorted(
                await poll_for_worker_instances(endpoint, engine_workers.num_workers)
            )
            assert len(worker_ids) >= 2
            worker_a, worker_b = worker_ids[:2]

            for port in router_ports:
                await wait_for_frontend_ready(
                    frontend_url=f"http://localhost:{port}",
                    expected_num_workers=engine_workers.num_workers,
                    timeout=120,
                    engine_workers=engine_workers,
                    store_backend=store_backend,
                    request_plane="nats",
                )

            suffix = uuid.uuid4().hex
            prefix_a = " ".join([f"affinity-alpha-{suffix}"] * (block_size * 2))
            prefix_b = " ".join([f"affinity-beta-{suffix}"] * (block_size * 2))
            session_a_headers = {
                "x-dynamo-session-id": f"local-affinity-a-{uuid.uuid4()}"
            }
            session_b_headers = {
                "x-dynamo-session-id": f"local-affinity-b-{uuid.uuid4()}"
            }

            def payload(content: str, *, query_only: bool = False) -> dict[str, Any]:
                annotations = ["query_instance_id:"] if query_only else []
                return {
                    **test_payload,
                    "messages": [{"role": "user", "content": content}],
                    "stream": True,
                    "max_tokens": 1,
                    "nvext": {
                        "annotations": annotations,
                        "extra_fields": ["worker_id"],
                    },
                }

            async def send(
                client: aiohttp.ClientSession,
                url: str,
                request_payload: dict[str, Any],
                headers: dict[str, str] | None = None,
            ) -> tuple[int, int]:
                async with client.post(
                    url, json=request_payload, headers=headers
                ) as response:
                    body = await response.text()
                    assert response.status == 200, body

                worker_info = None
                for chunk in parse_sse_json_chunks(body):
                    candidate = chunk.get("nvext", {}).get("worker_id")
                    if candidate:
                        worker_info = candidate

                assert worker_info is not None, body
                return (
                    worker_info["decode_worker_id"],
                    worker_info["decode_dp_rank"],
                )

            async def wait_for_prefix_target(
                client: aiohttp.ClientSession,
                url: str,
                content: str,
                expected: tuple[int, int],
            ) -> None:
                for _ in range(50):
                    if (
                        await send(client, url, payload(content, query_only=True))
                        == expected
                    ):
                        return
                    await asyncio.sleep(0.1)
                raise AssertionError(
                    f"KV events did not make prefix target {expected} visible"
                )

            proposal_a = {
                **session_a_headers,
                "x-dynamo-worker-instance-id": str(worker_a),
                "x-dynamo-dp-rank": "0",
            }
            proposal_b = {
                **session_b_headers,
                "x-dynamo-worker-instance-id": str(worker_b),
                "x-dynamo-dp-rank": "0",
            }

            async with aiohttp.ClientSession() as client:
                assert await send(client, urls[0], payload(prefix_a), proposal_a) == (
                    worker_a,
                    0,
                )
                assert await send(client, urls[1], payload(prefix_b), proposal_b) == (
                    worker_b,
                    0,
                )

                await wait_for_prefix_target(client, urls[0], prefix_a, (worker_a, 0))
                await wait_for_prefix_target(client, urls[1], prefix_b, (worker_b, 0))

                deadline = time.monotonic() + 10
                observed_b = None
                observed_a = None
                while time.monotonic() < deadline:
                    observed_b = await send(
                        client,
                        urls[0],
                        payload(prefix_a, query_only=True),
                        session_b_headers,
                    )
                    observed_a = await send(
                        client,
                        urls[1],
                        payload(prefix_b, query_only=True),
                        session_a_headers,
                    )
                    if observed_b == (worker_b, 0) and observed_a == (worker_a, 0):
                        break

                    assert await send(
                        client, urls[0], payload(prefix_a), session_a_headers
                    ) == (worker_a, 0)
                    assert await send(
                        client, urls[1], payload(prefix_b), session_b_headers
                    ) == (worker_b, 0)
                    await asyncio.sleep(0.1)
                else:
                    raise AssertionError(
                        "replica affinity did not converge before the deadline: "
                        f"frontend 1 observed {observed_b}, frontend 2 observed {observed_a}"
                    )

                assert await send(
                    client, urls[0], payload(prefix_a), session_b_headers
                ) == (worker_b, 0)
                assert await send(
                    client, urls[1], payload(prefix_b), session_a_headers
                ) == (worker_a, 0)

        asyncio.run(run_test())


def _test_session_affinity_across_worker_sets(
    initial_workers,
    surviving_workers_factory: Callable[[], Any],
    replacement_workers_factory: Callable[[], Any],
    retire_initial_workers: Callable[[], None],
    namespace_prefix: str,
    block_size: int,
    request,
    frontend_port: int,
    test_payload: dict[str, Any],
    store_backend: str = "etcd",
    rounds: int = 20,
):
    """Verify a session keeps its worker while two WorkerSets serve one model.

    This is a rolling update as the frontend sees it: the replacement workers
    register under another namespace of the same prefix, so the model has two
    WorkerSets until the initial workers leave. The replacement set must be the
    larger one, so that a weighted choice between the sets would move the session.
    """
    with FrontendRouterProcess(
        request,
        block_size,
        frontend_port,
        namespace_prefix,
        store_backend,
        router_mode="kv",
        min_initial_workers=initial_workers.num_workers,
        event_plane="nats",
        session_affinity_ttl_secs=300,
        extra_env={"DYN_NAMESPACE_PREFIX": namespace_prefix},
    ):
        frontend_url = f"http://localhost:{frontend_port}"
        chat_url = f"{frontend_url}/v1/chat/completions"
        ready_url = f"{frontend_url}/v1/models/{test_payload['model']}/ready"

        async def run_test() -> None:
            runtime = get_runtime(store_backend, "nats")

            async def worker_ids(workers) -> set[int]:
                endpoint = runtime.endpoint(
                    f"{workers.namespace}.{workers.component_name}.generate"
                )
                return set(
                    await poll_for_worker_instances(endpoint, workers.num_workers)
                )

            async def wait_for_served_workers(
                client: aiohttp.ClientSession, expected: dict[str, int]
            ) -> None:
                """Wait until the frontend serves these worker counts per namespace."""
                served: dict[str, int] = {}
                for _ in range(300):
                    async with client.get(ready_url) as response:
                        body = await response.json()
                    served = {
                        namespace: sum(
                            role.get("workers", 0)
                            for role in state.get("worker_types", {}).values()
                        )
                        for namespace, state in body.get("namespaces", {}).items()
                    }
                    if all(
                        served.get(namespace, 0) == count
                        for namespace, count in expected.items()
                    ):
                        return
                    await asyncio.sleep(0.2)
                raise AssertionError(
                    f"frontend serves {served}, expected {expected}: {body}"
                )

            async def send(client: aiohttp.ClientSession, session_id: str) -> int:
                """Send one request of a session and return the worker that served it."""
                payload = {
                    **test_payload,
                    "stream": True,
                    "max_tokens": 1,
                    "nvext": {"extra_fields": ["worker_id"]},
                }
                async with client.post(
                    chat_url, json=payload, headers={"x-dynamo-session-id": session_id}
                ) as response:
                    body = await response.text()
                    assert response.status == 200, body
                served_by = [
                    chunk["nvext"]["worker_id"]["decode_worker_id"]
                    for chunk in parse_sse_json_chunks(body)
                    if chunk.get("nvext", {}).get("worker_id")
                ]
                assert served_by, body
                return served_by[-1]

            initial_ids = await worker_ids(initial_workers)
            await wait_for_frontend_ready(
                frontend_url=frontend_url,
                expected_num_workers=initial_workers.num_workers,
                timeout=120,
                engine_workers=initial_workers,
                store_backend=store_backend,
                request_plane="nats",
            )

            session_id = f"rollout-{uuid.uuid4()}"
            async with aiohttp.ClientSession() as client:
                bound = await send(client, session_id)
                assert bound in initial_ids, (bound, initial_ids)

                # Bind before adding a peer so every stale binding names the worker
                # we retire, while its WorkerSet stays eligible through the peer.
                stale_sessions = [f"stale-{uuid.uuid4()}" for _ in range(rounds)]
                for stale_session in stale_sessions:
                    assert await send(client, stale_session) == bound

                with (
                    surviving_workers_factory() as surviving_workers,
                    replacement_workers_factory() as replacement_workers,
                ):
                    assert (
                        replacement_workers.num_workers
                        > len(initial_ids) + surviving_workers.num_workers
                    )
                    replacement_ids = await worker_ids(replacement_workers)
                    assert replacement_ids.isdisjoint(initial_ids)
                    await wait_for_served_workers(
                        client,
                        {
                            initial_workers.namespace: len(initial_ids)
                            + surviving_workers.num_workers,
                            replacement_workers.namespace: len(replacement_ids),
                        },
                    )

                    # The session has a worker, so the larger set must not take it.
                    served_by = [await send(client, session_id) for _ in range(rounds)]
                    assert served_by == [bound] * rounds, (
                        f"session bound to worker {bound} of {sorted(initial_ids)} "
                        f"was served by {served_by} while {sorted(replacement_ids)} "
                        "served the same model"
                    )

                    # Sessions without a worker still reach both sets.
                    new_sessions = {
                        await send(client, f"new-{uuid.uuid4()}")
                        for _ in range(rounds * 2)
                    }
                    assert new_sessions - replacement_ids, new_sessions
                    assert new_sessions & replacement_ids, new_sessions

                    # Keep the old set eligible so stale-binding rejection, not
                    # the single-set fast path, permits spillover to the new set.
                    retire_initial_workers()
                    await wait_for_served_workers(
                        client,
                        {
                            initial_workers.namespace: surviving_workers.num_workers,
                            replacement_workers.namespace: len(replacement_ids),
                        },
                    )
                    rebound_workers = {
                        await send(client, stale_session)
                        for stale_session in stale_sessions
                    }
                    assert rebound_workers.isdisjoint(initial_ids), rebound_workers
                    assert rebound_workers & replacement_ids, (
                        "stale bindings kept sessions on the still-live old set",
                        rebound_workers,
                        replacement_ids,
                    )
                    rebound = await send(client, session_id)
                    assert rebound not in initial_ids, (rebound, initial_ids)
                    served_by = [await send(client, session_id) for _ in range(rounds)]
                    assert served_by == [rebound] * rounds, (rebound, served_by)

        asyncio.run(run_test())


def _test_remote_indexer_decisions(
    engine_workers,
    model_name: str,
    block_size: int = 8,
    use_kv_events: bool = True,
    test_dp_rank: bool = True,
    request_plane: str = "nats",
    store_backend: str = "etcd",
    router_predicted_ttl_secs: Optional[float] = None,
):
    """Validate remote-indexer-backed routing decisions using direct KvRouter instances."""

    async def wait_for_served_indexer(
        runtime,
        expected_query_instances: int,
        expected_record_instances: int,
    ) -> tuple[set[int], set[int]]:
        """Wait for a topology safe to exercise, then return its instance IDs.

        Event-driven owners expose query endpoints only and may be replicated;
        approximate owners require a co-located singleton query/record pair.
        """
        query_endpoint = runtime.endpoint(
            f"{engine_workers.namespace}.{engine_workers.component_name}.kv_indexer_query"
        )
        query_client = await query_endpoint.client()
        record_endpoint = runtime.endpoint(
            f"{engine_workers.namespace}.{engine_workers.component_name}.kv_indexer_record_routing_decision"
        )
        record_client = await record_endpoint.client()

        for _ in range(120):
            query_ids = set(query_client.instance_ids())
            record_ids = set(record_client.instance_ids())

            if use_kv_events:
                if len(query_ids) >= expected_query_instances and len(record_ids) == 0:
                    return query_ids, record_ids
            elif (
                len(query_ids) == expected_query_instances
                and len(record_ids) == expected_record_instances
                and query_ids == record_ids
            ):
                return query_ids, record_ids

            await asyncio.sleep(0.5)

        raise TimeoutError("Timed out waiting for served indexer endpoints to register")

    async def run_test(runtimes):
        """Verify independent consumers share the served indexer's decisions.

        In approximate mode, one consumer records a forced decision and another
        must eventually observe it and reverse its independently computed choice.
        The write acknowledgement is not a read-after-write visibility fence.
        """
        endpoint_path = (
            f"{engine_workers.namespace}.{engine_workers.component_name}.generate"
        )
        expected_num_instances = engine_workers.num_workers

        async def make_router(
            *,
            serve_indexer: bool,
            use_remote_indexer: bool,
            router_predicted_ttl_secs: Optional[float] = None,
        ):
            kv_router_config = KvRouterConfig(
                use_kv_events=use_kv_events,
                router_track_prefill_tokens=True,
                serve_indexer=serve_indexer,
                use_remote_indexer=use_remote_indexer,
                router_predicted_ttl_secs=router_predicted_ttl_secs,
            )
            last_error: Exception | None = None
            for _ in range(60):
                runtime = get_runtime(
                    store_backend=store_backend, request_plane=request_plane
                )
                endpoint = runtime.endpoint(endpoint_path)
                try:
                    with min_initial_workers_env(expected_num_instances):
                        kv_router = KvRouter(
                            endpoint=endpoint,
                            block_size=block_size,
                            kv_router_config=kv_router_config,
                        )
                    return runtime, endpoint, kv_router
                except Exception as error:
                    last_error = error
                    runtime.shutdown()
                    if not (serve_indexer or use_remote_indexer):
                        raise
                    del endpoint
                    del runtime
                    await asyncio.sleep(1.0)

            raise AssertionError(
                "Timed out waiting for model discovery before creating remote-indexer router"
            ) from last_error

        serving_runtimes = []
        serving_endpoints = []
        serving_routers = []

        runtime_a, endpoint_a, router_a = await make_router(
            serve_indexer=True, use_remote_indexer=False
        )
        runtimes.append(runtime_a)
        serving_runtimes.append(runtime_a)
        serving_endpoints.append(endpoint_a)
        serving_routers.append(router_a)

        if use_kv_events:
            runtime_b, endpoint_b, router_b = await make_router(
                serve_indexer=True, use_remote_indexer=False
            )
            runtimes.append(runtime_b)
            serving_runtimes.append(runtime_b)
            serving_endpoints.append(endpoint_b)
            serving_routers.append(router_b)

        owner_query_ids, owner_record_ids = await wait_for_served_indexer(
            serving_runtimes[0],
            expected_query_instances=len(serving_routers),
            expected_record_instances=0 if use_kv_events else 1,
        )

        consumer_runtime, consumer_endpoint, consumer_router = await make_router(
            serve_indexer=False,
            use_remote_indexer=True,
            router_predicted_ttl_secs=router_predicted_ttl_secs,
        )
        runtimes.append(consumer_runtime)
        consumer_query_ids, consumer_record_ids = await wait_for_served_indexer(
            consumer_runtime,
            expected_query_instances=len(serving_routers),
            expected_record_instances=0 if use_kv_events else 1,
        )

        cross_consumer_router = consumer_router
        if not use_kv_events:
            (
                cross_consumer_runtime,
                cross_consumer_endpoint,
                cross_consumer_router,
            ) = await make_router(
                serve_indexer=False,
                use_remote_indexer=True,
                router_predicted_ttl_secs=router_predicted_ttl_secs,
            )
            runtimes.append(cross_consumer_runtime)
            (
                cross_consumer_query_ids,
                cross_consumer_record_ids,
            ) = await wait_for_served_indexer(
                cross_consumer_runtime,
                expected_query_instances=1,
                expected_record_instances=1,
            )
            indexer_instance_sets = (
                owner_record_ids,
                consumer_query_ids,
                consumer_record_ids,
                cross_consumer_query_ids,
                cross_consumer_record_ids,
            )
            assert all(
                instance_ids == owner_query_ids
                for instance_ids in indexer_instance_sets
            ), "both remote consumers must discover the same singleton indexer owner"
            assert (
                consumer_endpoint.connection_id()
                != cross_consumer_endpoint.connection_id()
            ), "remote consumers must use independent runtime connections"
            assert consumer_endpoint.connection_id() not in owner_query_ids
            assert cross_consumer_endpoint.connection_id() not in owner_query_ids

        worker_ids = sorted(
            await poll_for_worker_instances(
                serving_endpoints[0], expected_num_instances, max_wait_time=120
            )
        )
        if len(worker_ids) >= 2:
            worker_a_id = worker_ids[0]
            worker_b_id = worker_ids[1]
        elif len(worker_ids) == 1 and test_dp_rank:
            worker_a_id = worker_ids[0]
            worker_b_id = worker_ids[0]
        else:
            raise AssertionError(
                f"Need at least 2 routing targets but got {len(worker_ids)} worker(s) "
                f"with test_dp_rank={test_dp_rank}"
            )

        dp_rank_a = 0 if test_dp_rank else None
        dp_rank_b = 1 if test_dp_rank else None
        logger.info(
            "Remote-indexer routing targets: worker_a=%s/%s worker_b=%s/%s",
            worker_a_id,
            dp_rank_a,
            worker_b_id,
            dp_rank_b,
        )

        async def wait_for_serving_indexers_live(
            worker_id: int, dp_rank: Optional[int]
        ) -> None:
            """Send fresh pinned probes until every serving router indexes one.

            Workers start their KV event publishers just after the generate
            endpoint registers, so the first requests race KV source activation
            in the serving routers. A new probe per attempt replaces any event
            lost in that window instead of waiting for it.
            """
            key = (worker_id, dp_rank if dp_rank is not None else 0)
            deadline = time.monotonic() + 45
            attempt = 0
            stale: dict[int, int] = {}
            while time.monotonic() < deadline:
                attempt += 1
                probe = [random.randint(1, 10000) for _ in range(2 * block_size)]
                try:
                    await asyncio.wait_for(
                        send_request_via_python_kv_router(
                            kv_python_router=serving_routers[0],
                            model_name=model_name,
                            token_ids=probe,
                            stop_conditions={"ignore_eos": True, "max_tokens": 2},
                            worker_id=worker_id,
                            dp_rank=dp_rank,
                        ),
                        timeout=max(deadline - time.monotonic(), 0.1),
                    )
                except asyncio.TimeoutError:
                    raise AssertionError(
                        f"Probe request for {key} outlived the readiness deadline "
                        f"on attempt {attempt}"
                    ) from None
                probe_deadline = min(deadline, time.monotonic() + 2.0)
                while True:
                    stale = {}
                    for idx, serving_router in enumerate(serving_routers):
                        try:
                            scores = await asyncio.wait_for(
                                serving_router.get_overlap_scores(
                                    probe, include_shared=False
                                ),
                                timeout=max(probe_deadline - time.monotonic(), 0.1),
                            )
                        except asyncio.TimeoutError:
                            stale[idx] = -1
                            continue
                        blocks_by_rank = {
                            (row["worker_id"], row["dp_rank"]): row["device_blocks"]
                            for row in scores["workers"]
                        }
                        if blocks_by_rank.get(key, 0) < 2:
                            stale[idx] = blocks_by_rank.get(key, 0)
                    if not stale or time.monotonic() >= probe_deadline:
                        break
                    await asyncio.sleep(0.05)
                if not stale:
                    if attempt > 1:
                        logger.warning(
                            "Serving routers indexed %s only after %d probes",
                            key,
                            attempt,
                        )
                    return
            raise AssertionError(
                f"Serving routers {sorted(stale)} never indexed probes for {key} "
                f"after {attempt} attempts: device_blocks={stale}"
            )

        if use_kv_events:
            await wait_for_serving_indexers_live(worker_a_id, dp_rank_a)
            await wait_for_serving_indexers_live(worker_b_id, dp_rank_b)

        blocks = [
            [random.randint(1, 10000) for _ in range(block_size)] for _ in range(8)
        ]
        A, B, C, D, E, F, G, H = blocks
        request_specs = [
            (serving_routers[0], A + B, worker_a_id, dp_rank_a, 0.1),
            (serving_routers[0], A + C + D, worker_a_id, dp_rank_a, 0.1),
            (serving_routers[-1], A + C + E, worker_b_id, dp_rank_b, 2.0),
            (consumer_router, A + C + D + F, None, None, 2.0),
            (cross_consumer_router, A + C + E + G, None, None, 2.0),
        ]
        dp_a = dp_rank_a if dp_rank_a is not None else 0
        dp_b = dp_rank_b if dp_rank_b is not None else 0
        expected_overlap_by_request = {
            4: {(worker_a_id, dp_a): 3, (worker_b_id, dp_b): 2},
            5: {(worker_a_id, dp_a): 2, (worker_b_id, dp_b): 3},
        }

        responses: list[dict[str, Optional[int]]] = []
        for i, (
            kv_router,
            token_ids,
            forced_worker_id,
            forced_dp_rank,
            sleep_after,
        ) in enumerate(request_specs, start=1):
            logger.info(
                "Sending remote-indexer request %s/5%s%s",
                i,
                (
                    f" forced_worker_id={forced_worker_id}"
                    if forced_worker_id is not None
                    else ""
                ),
                (
                    f" forced_dp_rank={forced_dp_rank}"
                    if forced_dp_rank is not None
                    else ""
                ),
            )
            if i in expected_overlap_by_request:
                await _assert_overlap_scores(
                    kv_router,
                    token_ids,
                    block_size,
                    expected_overlap_by_request[i],
                    f"request {i}",
                )
            result = await send_request_via_python_kv_router(
                kv_python_router=kv_router,
                model_name=model_name,
                token_ids=token_ids,
                stop_conditions={
                    "ignore_eos": True,
                    "max_tokens": 2,
                },
                worker_id=forced_worker_id,
                dp_rank=forced_dp_rank,
                return_worker_ids=True,
            )
            assert isinstance(result, dict), f"Expected dict result, got {type(result)}"
            responses.append(result)
            if sleep_after > 0:
                await asyncio.sleep(sleep_after)

        req4 = responses[3]
        assert req4["prefill_worker_id"] == worker_a_id, (
            f"Request 4: expected prefill_worker_id={worker_a_id} (longest prefix match), "
            f"got {req4['prefill_worker_id']}"
        )
        if test_dp_rank:
            assert req4["prefill_dp_rank"] == dp_rank_a, (
                f"Request 4: expected prefill_dp_rank={dp_rank_a} "
                f"(longest prefix match), got {req4['prefill_dp_rank']}"
            )
        req5 = responses[4]
        assert req5["prefill_worker_id"] == worker_b_id, (
            f"Request 5: expected prefill_worker_id={worker_b_id} (longest prefix match), "
            f"got {req5['prefill_worker_id']}"
        )
        if test_dp_rank:
            assert req5["prefill_dp_rank"] == dp_rank_b, (
                f"Request 5: expected prefill_dp_rank={dp_rank_b} "
                f"(longest prefix match), got {req5['prefill_dp_rank']}"
            )

        if not use_kv_events:
            selection_tokens = A + C + E + H
            await _assert_overlap_scores(
                cross_consumer_router,
                selection_tokens,
                block_size,
                {(worker_a_id, dp_a): 2, (worker_b_id, dp_b): 3},
                "consumer B before consumer A's selection-changing write",
            )

            forced_response = await send_request_via_python_kv_router(
                kv_python_router=consumer_router,
                model_name=model_name,
                token_ids=selection_tokens,
                stop_conditions={"ignore_eos": True, "max_tokens": 2},
                worker_id=worker_a_id,
                dp_rank=dp_rank_a,
                return_worker_ids=True,
            )
            assert isinstance(
                forced_response, dict
            ), f"Expected dict result from consumer A, got {type(forced_response)}"
            assert forced_response["prefill_worker_id"] == worker_a_id
            if test_dp_rank:
                assert forced_response["prefill_dp_rank"] == dp_rank_a

            deadline = time.monotonic() + 10
            observed_worker_a_blocks = None
            while time.monotonic() < deadline:
                scores = await cross_consumer_router.get_overlap_scores(
                    selection_tokens, include_shared=False
                )
                rows = {
                    (row["worker_id"], row["dp_rank"]): row for row in scores["workers"]
                }
                observed_worker_a_blocks = rows[(worker_a_id, dp_a)]["device_blocks"]
                if observed_worker_a_blocks == 4:
                    break
                await asyncio.sleep(0.05)
            else:
                raise AssertionError(
                    "consumer B did not observe consumer A's accepted write: "
                    f"expected worker A device_blocks=4, got {observed_worker_a_blocks}"
                )

            await _assert_overlap_scores(
                cross_consumer_router,
                selection_tokens,
                block_size,
                {(worker_a_id, dp_a): 4, (worker_b_id, dp_b): 3},
                "consumer B after consumer A's selection-changing write",
            )

            cross_consumer_response = await send_request_via_python_kv_router(
                kv_python_router=cross_consumer_router,
                model_name=model_name,
                token_ids=selection_tokens,
                stop_conditions={"ignore_eos": True, "max_tokens": 2},
                return_worker_ids=True,
            )
            assert isinstance(cross_consumer_response, dict), (
                "Expected dict result from consumer B, got "
                f"{type(cross_consumer_response)}"
            )
            assert cross_consumer_response["prefill_worker_id"] == worker_a_id
            if test_dp_rank:
                assert cross_consumer_response["prefill_dp_rank"] == dp_rank_a

        await poll_for_worker_instances(
            consumer_endpoint, expected_num_instances, max_wait_time=120
        )

    async def test_sync():
        runtimes = []
        try:
            await run_test(runtimes)
        finally:
            for runtime in runtimes:
                runtime.shutdown()

    asyncio.run(test_sync())


def _test_python_router_bindings(
    engine_workers,
    endpoint,
    block_size: int,
    model_name: str,
    num_workers: int,
):
    """Test KvRouter Python bindings with token streaming and config overrides.

    Assumes engine_workers are already initialized. This test creates a KvRouter
    Python object and sends three test requests to verify:
    1. Token streaming with full router config overrides (overlap_score_credit, router_temperature)
    2. Token streaming without any overrides (uses default config)
    3. Token streaming with partial override (only router_temperature)

    All requests use ignore_eos=True with varying max_tokens to test token generation control.

    Args:
        engine_workers: Backend workers (mocker/vllm) already initialized with __enter__()
        endpoint: Dynamo endpoint for the workers
        block_size: Block size for KV cache
        model_name: Model name to use for requests
        num_workers: Expected number of workers

    Raises:
        AssertionError: If requests fail or router doesn't work correctly
    """
    # Create KvRouterConfig with default settings
    kv_router_config = KvRouterConfig()

    kv_router = _create_kv_router_with_timeout(
        router_factory=lambda: KvRouter(
            endpoint=endpoint,
            block_size=block_size,
            kv_router_config=kv_router_config,
        ),
        num_workers=num_workers,
        engine_workers=engine_workers,
    )

    logger.info("Created KvRouter Python object")

    # Wait for workers to be ready
    asyncio.run(wait_for_workers_ready(endpoint, kv_router, num_workers, model_name))

    # Generate random token IDs (100 to 200 tokens)
    num_input_tokens = random.randint(100, 200)
    token_ids = [random.randint(1, 10000) for _ in range(num_input_tokens)]

    # Set up override parameters
    router_config_override = {
        "overlap_score_credit": 0.5,  # Override the default credit
        "router_temperature": 0.5,  # Override the default temperature
    }

    logger.info(f"Generated {num_input_tokens} random token IDs")

    # Test with full overrides
    logger.info(f"Testing with full router config overrides: {router_config_override}")
    asyncio.run(
        send_request_via_python_kv_router(
            kv_python_router=kv_router,
            model_name=model_name,
            token_ids=token_ids,
            stop_conditions={
                "ignore_eos": True,  # Don't stop on EOS token
                "max_tokens": 20,  # Generate exactly 20 tokens
            },
            sampling_options={"temperature": 0.7, "top_p": 0.9},
            output_options={
                "include_input_tokens": False,
                "return_full_text": False,
            },
            router_config_override=router_config_override,
        )
    )

    # Test without overrides
    logger.info("Testing without router config overrides")
    asyncio.run(
        send_request_via_python_kv_router(
            kv_python_router=kv_router,
            model_name=model_name,
            token_ids=token_ids[:50],  # Use fewer tokens for second test,
            stop_conditions={
                "ignore_eos": True,  # Don't stop on EOS token
                "max_tokens": 10,  # Generate exactly 10 tokens for the second test
            },
            sampling_options={"temperature": 0.7, "top_p": 0.9},
            output_options={
                "include_input_tokens": False,
                "return_full_text": False,
            },
            # No router_config_override this time
        )
    )

    # Test with partial override (only temperature)
    partial_override = {"router_temperature": 0.1}
    logger.info(f"Testing with partial router config overrides: {partial_override}")
    asyncio.run(
        send_request_via_python_kv_router(
            kv_python_router=kv_router,
            model_name=model_name,
            token_ids=token_ids[:30],  # Use fewer tokens for third test,
            stop_conditions={
                "ignore_eos": True,  # Don't stop on EOS token
                "max_tokens": 5,  # Generate exactly 5 tokens for the third test
            },
            sampling_options={"temperature": 0.7, "top_p": 0.9},
            output_options={
                "include_input_tokens": False,
                "return_full_text": False,
            },
            router_config_override=partial_override,
        )
    )

    logger.info("KvRouter bindings test completed successfully")


def _test_router_query_instance_id(
    engine_workers,
    block_size: int,
    request,
    frontend_port: int,
    test_payload: dict,
    store_backend: str = "etcd",
):
    """Test query_instance_id annotation returns worker_instance_id and token_data without routing.

    Assumes engine_workers are already initialized. This function manages router lifecycle.

    This tests the early return optimization where a request with 'nvext.annotations': ['query_instance_id']
    receives metadata without waiting for model generation. The router should:
    1. NOT route the request to a worker for generation
    2. Return worker_instance_id as an SSE event (which worker would handle it)
    3. Return token_data as an SSE event (the tokenized input)
    4. Terminate the stream with [DONE]

    This is useful for clients that want to know which worker will handle a request before
    committing to the full generation (e.g., for request routing decisions).

    Args:
        engine_workers: Backend workers (mocker/vllm) already initialized with __enter__()
        block_size: Block size for KV cache
        request: Pytest request fixture for managing resources
        frontend_port: Port for the frontend HTTP server
        test_payload: Base test payload to send to /v1/chat/completions
        store_backend: Storage backend to use ("etcd" or "file"). Defaults to "etcd".

    Raises:
        AssertionError: If annotation response structure is incorrect or contains generation content
    """

    with KVRouterProcess(
        request, block_size, frontend_port, engine_workers.namespace, store_backend
    ):
        # Start KV router (frontend)
        logger.info(f"Starting KV router frontend on port {frontend_port}")

        url = f"http://localhost:{frontend_port}/v1/chat/completions"

        asyncio.run(
            wait_for_frontend_ready(
                frontend_url=f"http://localhost:{frontend_port}",
                expected_num_workers=engine_workers.num_workers,
                timeout=120,
                test_payload=test_payload,
                engine_workers=engine_workers,
                store_backend=store_backend,
            )
        )

        # Test payload with query_instance_id annotation
        # Format: "query_instance_id:" (colon with empty value) for GAIE aggregated mode
        annotated_payload = {
            **test_payload,
            "nvext": {"annotations": ["query_instance_id:"]},
        }

        async def test_annotation_response():
            """Send request with query_instance_id and validate response structure"""
            async with aiohttp.ClientSession() as session:
                logger.info("Sending request with query_instance_id annotation...")

                async with session.post(url, json=annotated_payload) as response:
                    assert (
                        response.status == 200
                    ), f"Expected 200 but got {response.status}"

                    # Collect all response chunks
                    response_chunks = []
                    async for chunk in response.content:
                        if chunk:
                            chunk_str = chunk.decode("utf-8", errors="replace")
                            response_chunks.append(chunk_str)

                    full_response = "".join(response_chunks)
                    logger.info(
                        f"Full SSE response ({len(full_response)} bytes):\n{full_response}"
                    )

                    worker_id_info = None
                    token_list = None

                    for chunk in parse_sse_json_chunks(full_response):
                        logger.info(f"Parsed chunk: {json.dumps(chunk, indent=2)}")

                        nvext = chunk.get("nvext", {})
                        if "worker_id" in nvext:
                            worker_id_info = nvext["worker_id"]
                            logger.info(f"Found worker_id info: {worker_id_info}")
                        if "token_ids" in nvext:
                            token_list = nvext["token_ids"]
                            logger.info(f"Found token_ids: {len(token_list)} tokens")

                    # Validate worker_id info
                    assert (
                        worker_id_info is not None
                    ), f"Missing worker_id in nvext. Response: {full_response}"

                    # For aggregated mode, both prefill and decode should be the same
                    prefill_worker_id = worker_id_info.get("prefill_worker_id")
                    decode_worker_id = worker_id_info.get("decode_worker_id")
                    assert (
                        prefill_worker_id is not None
                    ), f"Missing prefill_worker_id in worker_id: {worker_id_info}"
                    assert (
                        decode_worker_id is not None
                    ), f"Missing decode_worker_id in worker_id: {worker_id_info}"
                    assert (
                        prefill_worker_id == decode_worker_id
                    ), f"For aggregated mode, prefill and decode worker should be same: {worker_id_info}"

                    # Validate token_ids
                    assert (
                        token_list is not None
                    ), f"Missing token_ids in nvext. Response: {full_response}"
                    assert isinstance(
                        token_list, list
                    ), f"token_ids should be a list, got: {type(token_list)}"
                    assert (
                        len(token_list) > 0
                    ), f"token_ids should not be empty: {token_list}"
                    assert all(
                        isinstance(token, int) for token in token_list
                    ), f"All tokens should be integers: {token_list}"

                    logger.info(
                        f"Valid token_ids with {len(token_list)} tokens: {token_list[:10]}{'...' if len(token_list) > 10 else ''}"
                    )

                    return {
                        "prefill_worker_id": prefill_worker_id,
                        "decode_worker_id": decode_worker_id,
                        "token_count": len(token_list),
                        "tokens": token_list,
                    }

        result = asyncio.run(test_annotation_response())

        logger.info("Successfully validated query_instance_id annotation response:")
        logger.info(f"Prefill Worker ID: {result['prefill_worker_id']}")
        logger.info(f"Decode Worker ID: {result['decode_worker_id']}")
        logger.info(f"Token count: {result['token_count']}")


def _parse_frontend_rejection_metric(
    metrics_text: str, model_name: str, endpoint: str
) -> int:
    """Parse frontend model_rejection_total from Prometheus metrics text.

    Args:
        metrics_text: Raw Prometheus metrics text
        model_name: The model name label value
        endpoint: The endpoint label value (e.g. "chat_completions")

    Returns:
        The metric count, or 0 if not found
    """
    metric_name = f"{name_prefix.FRONTEND}_{frontend_service.MODEL_REJECTION_TOTAL}"
    for line in metrics_text.splitlines():
        if not line.startswith(f"{metric_name}{{"):
            continue
        if f'model="{model_name}"' in line and f'endpoint="{endpoint}"' in line:
            parts = line.rsplit(None, 1)
            if len(parts) == 2:
                try:
                    return int(float(parts[1]))
                except ValueError:
                    pass
    return 0


def _get_frontend_rejection_metric(
    frontend_port: int,
    model_name: str,
    endpoint: str,
) -> int:
    """Read the frontend rejection counter from the /metrics endpoint.

    Args:
        frontend_port: Port where the frontend /metrics is served
        model_name: The model name label value
        endpoint: The endpoint label value (e.g. "chat_completions")

    Returns:
        The current rejection count
    """
    metrics_url = f"http://localhost:{frontend_port}/metrics"
    try:
        metrics_response = requests.get(metrics_url, timeout=5)
        metrics_response.raise_for_status()
    except requests.RequestException as e:
        raise AssertionError(
            f"Failed to fetch frontend metrics from {metrics_url}: {e}"
        ) from e

    return _parse_frontend_rejection_metric(metrics_response.text, model_name, endpoint)


def _verify_frontend_rejection_metrics(
    frontend_port: int,
    model_name: str,
    endpoint: str,
    expected_count: int,
) -> None:
    """Verify frontend rejection metrics by scraping the /metrics endpoint."""
    metric_count = _get_frontend_rejection_metric(frontend_port, model_name, endpoint)
    logger.info(f"Frontend rejection metric: model_rejection_total={metric_count}")
    assert metric_count == expected_count, (
        f"Frontend model_rejection_total ({metric_count}) does not match "
        f"expected count ({expected_count})"
    )


def _probe_overload_529_and_assert(
    frontend_port: int,
    test_payload: dict,
    max_tokens: int,
):
    """Send staggered streaming requests until the router rejects with 529.

    Shared core for the aggregated and disaggregated overload tests. The caller
    is responsible for starting the frontend with the desired thresholds and
    waiting until it is ready.

    Sends unique (shuffled) prompts 0.1s apart until the router rejects, then
    asserts:
    1. At least one request is rejected with 529 (the threshold gates the pool)
    2. No other status codes appear
    3. The frontend ``model_rejection_total`` metric increases by the 529 count

    Successes are not required: a single overload-shaped request can exceed the
    threshold before dispatch, so an all-529 burst is a valid outcome.
    """
    url = f"http://localhost:{frontend_port}/v1/chat/completions"
    model_name = test_payload.get("model", "")
    # Read after readiness because its retries can contribute unrelated 529s.
    initial_rejection_count = _get_frontend_rejection_metric(
        frontend_port, model_name, "chat_completions"
    )
    test_payload_529 = {
        **test_payload,
        "max_tokens": max_tokens,
    }

    logger.info("Launching streaming requests until the router returns 529...")

    async def exhaust_resources_and_verify_529():
        stop_event = asyncio.Event()
        observed_statuses = []

        async with aiohttp.ClientSession() as session:
            tasks = []

            async def send_request(req_id, payload):
                try:
                    async with session.post(url, json=payload) as response:
                        status = response.status
                        observed_statuses.append(status)

                        if status == 200:
                            logger.info("Request %s accepted", req_id)
                            await stop_event.wait()
                            return status

                        if status == 529:
                            stop_event.set()
                            body = await response.text()
                            logger.info("Request %s got expected 529: %s", req_id, body)
                            return status

                        body = await response.text()
                        logger.info(
                            "Request %s got unexpected status %s: %s",
                            req_id,
                            status,
                            body,
                        )
                        return status
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.info("Request %s failed: %s", req_id, e)
                    raise

            try:
                for i in range(50):
                    if stop_event.is_set():
                        break

                    content_words = test_payload["messages"][0]["content"].split()
                    random.shuffle(content_words)
                    shuffled_content = " ".join(content_words)
                    unique_payload = {
                        **test_payload_529,
                        "messages": [
                            {
                                **test_payload["messages"][0],
                                "content": shuffled_content,
                            }
                        ],
                    }
                    tasks.append(asyncio.create_task(send_request(i, unique_payload)))
                    await asyncio.sleep(0.1)

                if not stop_event.is_set():
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=10)
                    except asyncio.TimeoutError:
                        logger.error("Timed out waiting for overload 529")
            finally:
                stop_event.set()
                # Statuses are recorded when headers arrive, so cancelling a task
                # that is still draining its body cannot drop an observed 529.
                done, pending = await asyncio.wait(tasks, timeout=5)
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for task in done:
                    task.result()

            return observed_statuses

    results = asyncio.run(exhaust_resources_and_verify_529())

    # Count outcomes
    num_succeeded = sum(1 for s in results if s == 200)
    num_rejected = sum(1 for s in results if s == 529)
    num_other = sum(1 for s in results if s not in (200, 529))

    logger.info(
        "Results: %s succeeded, %s rejected (529), %s other",
        num_succeeded,
        num_rejected,
        num_other,
    )

    # Assert minimum thresholds
    assert (
        num_other == 0
    ), f"Expected only 200 or 529 responses, but got {num_other} other"
    assert num_rejected > 0, f"Expected at least 1 rejection, but got {num_rejected}"

    # Verify rejection metrics from frontend /metrics endpoint
    _verify_frontend_rejection_metrics(
        frontend_port,
        model_name,
        "chat_completions",
        initial_rejection_count + num_rejected,
    )

    logger.info(
        "Successfully verified overload 529: %s rejected, %s succeeded, metrics match",
        num_rejected,
        num_succeeded,
    )


def _test_router_overload_529(
    engine_workers,
    block_size: int,
    request,
    frontend_port: int,
    test_payload: dict,
    blocks_threshold: float | str | None = 0.2,
    tokens_threshold: int | str | None = None,
    tokens_threshold_frac: float | str | None = None,
    router_queue_threshold: float | str | None = None,
    max_tokens: int = 50,
):
    """Test that 529 is returned when all workers are busy, and verify rejection metrics.

    Assumes engine_workers are already initialized. This function manages router lifecycle.
    Uses limited resources to intentionally trigger the overload condition.

    Sends staggered requests (0.1s apart) to exhaust worker resources, then verifies:
    1. Every observed response is either 200 or 529
    2. At least one request is rejected with 529 (worker busy)
    3. The frontend model_rejection_total increase matches the observed 529 count

    Args:
        engine_workers: Backend workers (mocker/vllm) already initialized with __enter__()
        block_size: Block size for KV cache (should be small to exhaust quickly, e.g. 4)
        request: Pytest request fixture for managing resources
        frontend_port: Port for the frontend HTTP server
        test_payload: Base test payload to send to /v1/chat/completions
        blocks_threshold: Active decode blocks threshold for the router (default 0.2)
        tokens_threshold: Active prefill tokens threshold for the router
        tokens_threshold_frac: Fractional active prefill tokens threshold for the router
        router_queue_threshold: Router queue threshold, or "None" to disable queueing
        max_tokens: Output token count for generated overload requests

    Raises:
        AssertionError: If success/rejection counts or metrics don't meet expectations
    """
    logger.info(
        f"Starting KV router frontend on port {frontend_port} with limited resources"
    )

    with KVRouterProcess(
        request=request,
        block_size=block_size,
        frontend_port=frontend_port,
        namespace=engine_workers.namespace,
        blocks_threshold=blocks_threshold,
        tokens_threshold=tokens_threshold,
        tokens_threshold_frac=tokens_threshold_frac,
        router_queue_threshold=router_queue_threshold,
    ):
        frontend_url = f"http://localhost:{frontend_port}"

        logger.info("Waiting for frontend readiness before overload test...")
        asyncio.run(
            wait_for_frontend_ready(
                frontend_url=frontend_url,
                expected_num_workers=engine_workers.num_workers,
                timeout=60,
                engine_workers=engine_workers,
            )
        )

        _probe_overload_529_and_assert(frontend_port, test_payload, max_tokens)


def _test_disagg_router_overload_529(
    prefill_workers,
    decode_workers,
    block_size: int,
    request,
    frontend_port: int,
    test_payload: dict,
    blocks_threshold: float | str | None = None,
    tokens_threshold: int | str | None = None,
    tokens_threshold_frac: float | str | None = None,
    router_queue_threshold: float | str | None = None,
    max_tokens: int = 50,
    store_backend: str = "etcd",
    request_plane: str = "nats",
):
    """Verify disaggregated load-shedding: clients get 529 when the gated pool is busy.

    Assumes the prefill and decode workers are already running (kept alive by the
    caller); this function owns the frontend (router) lifecycle. Registered
    prefill and decode worker types establish separate pools. The model only
    becomes ready (listed in ``/v1/models``) once both worker types are available,
    so the readiness wait below gates on prefill registration.

    Two configurations exercise the two pools (driven by the thresholds the
    caller passes):
    - Prefill rejection: low ``tokens_threshold`` (active-prefill-tokens),
      decode threshold disabled. Gates the prefill pool — the path that was
      previously a silent no-op.
    - Decode rejection: low ``blocks_threshold`` (active-decode-blocks), prefill
      threshold disabled. Gates the decode pool.

    In both cases the shared probe asserts that some requests succeed, some are
    rejected with 529, and the rejection metric matches.

    Raises:
        AssertionError: If no 529 is observed (the threshold did not gate the
        pool) or if any non-200/529 status appears.
    """
    with KVRouterProcess(
        request=request,
        block_size=block_size,
        frontend_port=frontend_port,
        namespace=decode_workers.namespace,
        store_backend=store_backend,
        blocks_threshold=blocks_threshold,
        tokens_threshold=tokens_threshold,
        tokens_threshold_frac=tokens_threshold_frac,
        router_queue_threshold=router_queue_threshold,
        request_plane=request_plane,
        min_initial_workers=decode_workers.num_workers,
    ):
        logger.info(
            "Starting disagg KV router frontend on port %s for overload 529 test",
            frontend_port,
        )
        frontend_url = f"http://localhost:{frontend_port}"

        logger.info(
            "Waiting for prefill and decode workers to register with frontend..."
        )
        asyncio.run(
            wait_for_frontend_ready(
                frontend_url=frontend_url,
                expected_num_workers=(
                    prefill_workers.num_workers + decode_workers.num_workers
                ),
                timeout=120,
                engine_workers=[prefill_workers, decode_workers],
                store_backend=store_backend,
                request_plane=request_plane,
            )
        )

        _probe_overload_529_and_assert(frontend_port, test_payload, max_tokens)


def _test_router_threshold_none_disables_rejection(
    engine_workers,
    block_size: int,
    request,
    frontend_port: int,
    test_payload: dict,
    num_requests: int = 4,
):
    """Test that explicit CLI "None" thresholds disable busy-based rejection end to end.

    Assumes engine_workers are already initialized. This function manages router lifecycle.
    Starts the frontend with literal CLI "None" values for all three threshold knobs,
    verifies the /busy_threshold API reports nulls, then sends overload-shaped traffic and
    confirms no request is rejected with 529 and the frontend rejection metric stays at 0.

    Args:
        engine_workers: Backend workers (mocker/vllm) already initialized with __enter__()
        block_size: Block size for KV cache
        request: Pytest request fixture for managing resources
        frontend_port: Port for the frontend HTTP server
        test_payload: Base test payload to send to /v1/chat/completions
        num_requests: Number of concurrent requests to send under load

    Raises:
        AssertionError: If thresholds are not null or any request is rejected/fails
    """
    logger.info(
        "Starting KV router frontend on port %s with explicit CLI None thresholds",
        frontend_port,
    )

    with reserved_ports(1, DynamoPortRange.FRONTEND) as (admin_port,), KVRouterProcess(
        request=request,
        block_size=block_size,
        frontend_port=frontend_port,
        namespace=engine_workers.namespace,
        blocks_threshold="None",
        tokens_threshold="None",
        tokens_threshold_frac="None",
        extra_env={
            "DYN_ENABLE_FRONTEND_ADMIN_API": "1",
            "DYN_FRONTEND_ADMIN_PORT": str(admin_port),
        },
    ):
        frontend_url = f"http://localhost:{frontend_port}"
        chat_url = f"{frontend_url}/v1/chat/completions"
        busy_threshold_url = f"http://127.0.0.1:{admin_port}/busy_threshold"
        model_name = test_payload.get("model", "test-model")
        load_payload = {
            **test_payload,
            "max_tokens": 50,
        }

        logger.info("Waiting for frontend readiness before explicit-None test...")
        asyncio.run(
            wait_for_frontend_ready(
                frontend_url=frontend_url,
                expected_num_workers=engine_workers.num_workers,
                timeout=60,
                engine_workers=engine_workers,
            )
        )

        async def verify_thresholds_and_send_load():
            async with aiohttp.ClientSession() as session:
                logger.info(
                    "Checking /busy_threshold reports nulls for explicit CLI None thresholds"
                )
                async with session.post(
                    busy_threshold_url,
                    json={"model": model_name},
                ) as response:
                    assert (
                        response.status == 200
                    ), f"POST /busy_threshold (get) failed with status {response.status}"
                    data = await response.json()
                    assert (
                        data.get("active_decode_blocks_threshold") is None
                    ), f"Expected active_decode_blocks_threshold=None: {data}"
                    assert (
                        data.get("active_prefill_tokens_threshold") is None
                    ), f"Expected active_prefill_tokens_threshold=None: {data}"
                    assert (
                        data.get("active_prefill_tokens_threshold_frac") is None
                    ), f"Expected active_prefill_tokens_threshold_frac=None: {data}"
                    logger.info(
                        "POST /busy_threshold returned expected null thresholds: %s",
                        data,
                    )

            logger.info(
                "Launching overload-shaped traffic with explicit None thresholds..."
            )
            stop_event = asyncio.Event()
            response_statuses = asyncio.Queue()

            async with aiohttp.ClientSession() as session:

                async def send_request(req_id: int, payload: dict) -> int:
                    try:
                        async with session.post(chat_url, json=payload) as response:
                            if response.status == 200:
                                logger.info(
                                    "Request %s accepted without rejection", req_id
                                )
                                await response_statuses.put(response.status)
                                await stop_event.wait()
                                return response.status

                            body = await response.text()
                            logger.info(
                                "Request %s got unexpected status %s: %s",
                                req_id,
                                response.status,
                                body,
                            )
                            await response_statuses.put(response.status)
                            return response.status
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.info("Request %s failed with error: %s", req_id, exc)
                        await response_statuses.put(exc)
                        raise

                tasks = []
                try:
                    for i in range(num_requests):
                        content_words = test_payload["messages"][0]["content"].split()
                        random.shuffle(content_words)
                        unique_payload = {
                            **load_payload,
                            "messages": [
                                {
                                    **test_payload["messages"][0],
                                    "content": " ".join(content_words),
                                }
                            ],
                        }
                        tasks.append(
                            asyncio.create_task(send_request(i, unique_payload))
                        )
                        await asyncio.sleep(0.1)
                finally:
                    initial_results = [
                        await response_statuses.get() for _ in range(num_requests)
                    ]
                    stop_event.set()
                    done = await asyncio.gather(*tasks, return_exceptions=True)

                for result in initial_results + done:
                    if isinstance(result, Exception):
                        raise result

                return done

        results = asyncio.run(verify_thresholds_and_send_load())

        num_succeeded = sum(1 for status in results if status == 200)
        num_rejected = sum(1 for status in results if status == 529)
        num_other = sum(1 for status in results if status not in (200, 529))

        logger.info(
            "Results with explicit None thresholds: %s succeeded, %s rejected (529), %s other",
            num_succeeded,
            num_rejected,
            num_other,
        )

        assert num_rejected == 0, f"Expected 0 rejections, but got {num_rejected}"
        assert (
            num_other == 0
        ), f"Expected only 200 or 529 responses, but got {num_other} other"
        assert num_succeeded > 0, "Expected at least one successful request"
        assert (
            num_succeeded == num_requests
        ), f"Expected {num_requests} successful requests, got {num_succeeded}"

        _verify_frontend_rejection_metrics(
            frontend_port,
            model_name,
            "chat_completions",
            0,
        )

        logger.info(
            "Explicit CLI None thresholds disabled busy rejection as expected: %s successes, metrics clean",
            num_succeeded,
        )


async def _zmq_replay_cycle(
    phase: int,
    router,
    router_name: str,
    endpoint,
    indexer_url: str,
    engine_workers,
    send_requests_to_router,
    model_name: str,
):
    """Pause indexer listeners, create gaps, then force each stream to reveal them."""
    await asyncio.sleep(1)
    worker_ids = list(engine_workers.worker_id_to_zmq_ports.keys())
    dp_size = getattr(engine_workers, "dp_size", None) or 1

    logger.info(f"=== ZMQ REPLAY TEST: Phase {phase} ({router_name}) ===")
    async with aiohttp.ClientSession() as session:
        for wid in worker_ids:
            for dp_rank in range(dp_size):
                async with session.post(
                    f"{indexer_url}/test/pause_listener",
                    json={"instance_id": wid, "dp_rank": dp_rank},
                ) as resp:
                    assert (
                        resp.status == 200
                    ), f"Pause {wid}:{dp_rank} failed: {await resp.text()}"

    logger.info("Sending 10 requests while indexer listeners are paused")
    successful_gap = await send_requests_to_router(
        router, 10, f"{router_name} (indexer paused)", endpoint
    )
    assert (
        successful_gap == 10
    ), f"Expected 10 requests while paused, got {successful_gap}"

    async with aiohttp.ClientSession() as session:
        for wid in worker_ids:
            for dp_rank in range(dp_size):
                async with session.post(
                    f"{indexer_url}/test/resume_listener",
                    json={"instance_id": wid, "dp_rank": dp_rank},
                ) as resp:
                    assert (
                        resp.status == 200
                    ), f"Resume {wid}:{dp_rank} failed: {await resp.text()}"

    replay_targets = [
        (wid, dp_rank) for wid in worker_ids for dp_rank in range(dp_size)
    ]
    logger.info(
        "Sending %s targeted requests after resume (triggers gap detection + replay)",
        len(replay_targets),
    )
    post_resume_tasks = []
    for wid, dp_rank in replay_targets:
        request_tokens = [random.randint(1, 10000) for _ in range(30)]
        post_resume_tasks.append(
            asyncio.create_task(
                send_request_via_python_kv_router(
                    kv_python_router=router,
                    model_name=model_name,
                    token_ids=request_tokens,
                    stop_conditions={
                        "ignore_eos": True,
                        "max_tokens": 10,
                    },
                    worker_id=wid,
                    dp_rank=dp_rank,
                )
            )
        )

    post_resume_results = await asyncio.gather(*post_resume_tasks)
    successful_post = sum(1 for result in post_resume_results if result)
    assert successful_post == len(replay_targets), (
        f"Expected {len(replay_targets)} targeted post-resume requests, "
        f"got {successful_post}"
    )
    await asyncio.sleep(2)


def _test_router_indexers_sync(
    engine_workers,
    block_size: int,
    model_name: str,
    num_workers: int,
    store_backend: str = "etcd",
    request_plane: str = "nats",
    event_plane: str | None = None,
    test_nats_interruption: bool = False,
    nats_server: Optional["NatsServer"] = None,
    router_event_threads: int = 4,
    standalone_indexer_url: Optional[str] = None,
    standalone_indexer_b_url: Optional[str] = None,
    test_zmq_replay: bool = False,
):
    """Test that two KV routers have synchronized indexer states after processing requests.

    Assumes engine_workers are already initialized. This test:
    1. Creates first KvRouter (with its own runtime) and sends 25 requests
    2. Creates second KvRouter (with its own runtime, which recovers from workers)
    3. Sends 25 requests to second router
    4. Dumps states from both routers and compares them (should be identical)

    This validates that routers can recover and synchronize state from worker-local indexers.

    When test_nats_interruption=True (requires nats_server and request_plane="tcp"):
    - After first router sends 25 requests, NATS is stopped
    - 10 more requests sent while NATS is down (stored locally by local indexer)
    - NATS restarted (fresh state), recovery mechanism re-syncs
    - Second router starts and sends 25 requests
    - NATS stopped again, 10 more requests sent
    - NATS restarted, 5 more requests sent
    - Verify both routers converge to same state

    Args:
        engine_workers: Backend worker instance ({MockerProcess, VLLMProcess, TRTLLMProcess}) (already initialized with __enter__())
        block_size: Block size for KV cache
        model_name: Model name to use for requests
        num_workers: Expected number of workers
        store_backend: Storage backend to use ("etcd" or "file"). Defaults to "etcd".
        request_plane: Request plane to use ("nats" or "tcp"). Defaults to "nats".
        event_plane: Event plane to use ("nats" or "zmq"). Defaults to runtime behavior.
        test_nats_interruption: If True, test NATS interruption recovery. Defaults to False.
        nats_server: NatsServer instance for stop/start (required if test_nats_interruption=True).

    Raises:
        AssertionError: If router states don't synchronize correctly or snapshot is missing
    """
    if test_nats_interruption and nats_server is None:
        raise ValueError("nats_server is required when test_nats_interruption=True")

    # Use async to manage the test flow
    async def run_test(runtime_stack):
        kv_router_config = KvRouterConfig(router_event_threads=router_event_threads)

        # If standalone indexer mode, launch workers one-by-one and register.
        # We need to create a temporary endpoint just to discover worker IDs.
        if standalone_indexer_url:
            tmp_runtime = runtime_stack.enter_context(
                managed_runtime(store_backend, request_plane, event_plane=event_plane)
            )
            tmp_endpoint = tmp_runtime.endpoint(
                f"{engine_workers.namespace}.{engine_workers.component_name}.generate"
            )
            await engine_workers.launch_workers_with_indexer(tmp_endpoint)

        def sort_key(event):
            data = event["event"]["data"]["stored"]
            blocks = data["blocks"]
            first_block = blocks[0]
            return (
                event["worker_id"],
                first_block["tokens_hash"],
                data["parent_hash"],
            )

        expected_standalone_key = f"{model_name}:default"

        async def fetch_standalone_events(session, indexer_url, indexer_label):
            async with session.get(f"{indexer_url}/dump") as resp:
                assert resp.status == 200, f"GET /dump failed: {resp.status}"
                dump = await resp.json()

            assert expected_standalone_key in dump, (
                f"{indexer_label} missing dump key '{expected_standalone_key}', "
                f"got keys={list(dump.keys())}"
            )
            for k, v in dump.items():
                assert (
                    isinstance(v, dict) and "events" in v
                ), f"{indexer_label} dump key '{k}' returned unexpected format: {v}"
            return sorted(dump[expected_standalone_key]["events"], key=sort_key)

        async def wait_for_standalone_events(
            indexer_url, expected_events, expected_label, actual_label
        ):
            last_error = None
            async with aiohttp.ClientSession() as session:
                for attempt in range(50):
                    try:
                        actual_events = await fetch_standalone_events(
                            session, indexer_url, actual_label
                        )
                        logger.info(
                            f"{actual_label} has {len(actual_events)} events "
                            f"(attempt {attempt + 1})"
                        )
                        assert_event_dumps_equal(
                            expected_events,
                            actual_events,
                            expected_label,
                            actual_label,
                        )
                        return actual_events
                    except (AssertionError, aiohttp.ClientError) as exc:
                        last_error = exc
                        await asyncio.sleep(0.2)

            assert last_error is not None
            raise last_error

        async def send_requests_to_router(router, num_requests, router_name, endpoint):
            # Now send the actual requests
            tasks = []
            for i in range(num_requests):
                # Generate random token IDs for each request
                logger.debug(f"Sending request {i + 1}/{num_requests} to {router_name}")

                # Generate 30 random tokens
                request_tokens = [random.randint(1, 10000) for _ in range(30)]

                # Send request to mocker via the router
                tasks.append(
                    asyncio.create_task(
                        send_request_via_python_kv_router(
                            kv_python_router=router,
                            model_name=model_name,
                            token_ids=request_tokens,
                            stop_conditions={
                                "ignore_eos": True,  # Don't stop on EOS token
                                "max_tokens": 10,  # Generate exactly 10 tokens
                            },
                        )
                    )
                )

            # Wait for all requests to complete
            results = await asyncio.gather(*tasks)
            successful = sum(1 for r in results if r)
            logger.info(
                f"Completed {successful}/{num_requests} requests for {router_name}"
            )
            return successful

        # Create first runtime and endpoint for router 1
        logger.info("Creating first KV router with its own runtime")
        runtime1 = runtime_stack.enter_context(
            managed_runtime(store_backend, request_plane, event_plane=event_plane)
        )
        endpoint1 = runtime1.endpoint(
            f"{engine_workers.namespace}.{engine_workers.component_name}.generate"
        )

        kv_router1 = _create_kv_router_with_timeout(
            router_factory=lambda: KvRouter(
                endpoint=endpoint1,
                block_size=block_size,
                kv_router_config=kv_router_config,
            ),
            num_workers=num_workers,
            engine_workers=engine_workers,
        )

        # Wait for workers to be ready
        await wait_for_workers_ready(endpoint1, kv_router1, num_workers, model_name)

        # Send 25 requests to first router
        logger.info("Sending 25 requests to first router")

        # Send requests to first router
        successful1 = await send_requests_to_router(
            kv_router1, 25, "Router 1", endpoint1
        )
        assert (
            successful1 == 25
        ), f"Expected 25 successful requests to router 1, got {successful1}"

        # NATS interruption test: stop NATS, send requests, restart
        if test_nats_interruption:
            await asyncio.sleep(1)

            assert nats_server is not None  # Validated at function entry
            logger.info("=== NATS INTERRUPTION TEST: Phase 1 ===")
            logger.info("Stopping NATS server")
            nats_server.stop()

            logger.info("Sending 10 requests while NATS is down (via TCP)")
            successful_offline1 = await send_requests_to_router(
                kv_router1, 10, "Router 1 (NATS down)", endpoint1
            )
            assert (
                successful_offline1 == 10
            ), f"Expected 10 successful requests while NATS down, got {successful_offline1}"

            logger.info("Restarting NATS server (fresh state)")
            nats_server.start()

            await asyncio.sleep(5)

        if test_zmq_replay and standalone_indexer_url:
            await _zmq_replay_cycle(
                1,
                kv_router1,
                "Router 1",
                endpoint1,
                standalone_indexer_url,
                engine_workers,
                send_requests_to_router,
                model_name,
            )

        await asyncio.sleep(1)

        if standalone_indexer_url and standalone_indexer_b_url:
            logger.info(
                "Waiting for Standalone A to match Router 1 before launching Indexer B"
            )
            state1_before_peer_json = await kv_router1.dump_events()
            sorted_state1_before_peer = sorted(
                json.loads(state1_before_peer_json), key=sort_key
            )
            await wait_for_standalone_events(
                standalone_indexer_url,
                sorted_state1_before_peer,
                "Router 1",
                "Standalone A",
            )
            logger.info("Standalone A matches Router 1 before Indexer B recovery")

        # Create second runtime and endpoint for router 2
        logger.info("Creating second KV router with its own runtime")
        runtime2 = runtime_stack.enter_context(
            managed_runtime(store_backend, request_plane, event_plane=event_plane)
        )
        endpoint2 = runtime2.endpoint(
            f"{engine_workers.namespace}.{engine_workers.component_name}.generate"
        )

        kv_router2 = _create_kv_router_with_timeout(
            router_factory=lambda: KvRouter(
                endpoint=endpoint2,
                block_size=block_size,
                kv_router_config=kv_router_config,
            ),
            num_workers=num_workers,
            engine_workers=engine_workers,
        )

        # Launch Indexer B alongside Router 2. Workers are passed via --workers
        # so ZMQ sockets connect before recovery, avoiding the slow-joiner problem.
        if standalone_indexer_b_url:
            engine_workers.launch_indexer()
            await wait_for_indexer_workers_active(
                standalone_indexer_b_url, engine_workers.worker_id_to_zmq_ports
            )
            logger.info(
                f"Launched Indexer B at {standalone_indexer_b_url} "
                f"(P2P recovery from Indexer A)"
            )

        # Send 25 requests to second router with initial retry loop
        logger.info("Sending 25 requests to second router")
        successful2 = await send_requests_to_router(
            kv_router2, 25, "Router 2", endpoint2
        )
        assert (
            successful2 == 25
        ), f"Expected 25 successful requests to router 2, got {successful2}"

        # NATS interruption test: stop NATS again, send requests, restart, send more
        if test_nats_interruption:
            await asyncio.sleep(1)

            assert nats_server is not None  # Validated at function entry
            logger.info("=== NATS INTERRUPTION TEST: Phase 2 ===")
            logger.info("Stopping NATS server")
            nats_server.stop()

            logger.info("Sending 10 requests while NATS is down (via TCP)")
            successful_offline2 = await send_requests_to_router(
                kv_router2, 10, "Router 2 (NATS down)", endpoint2
            )
            assert (
                successful_offline2 == 10
            ), f"Expected 10 successful requests while NATS down, got {successful_offline2}"

            logger.info("Restarting NATS server (fresh state)")
            nats_server.start()
            await asyncio.sleep(5)

            logger.info("Sending 5 more requests after NATS recovery")
            successful_recovery = await send_requests_to_router(
                kv_router1, 5, "Router 1 (post-recovery)", endpoint1
            )
            assert (
                successful_recovery == 5
            ), f"Expected 5 successful requests post-recovery, got {successful_recovery}"

        if test_zmq_replay and standalone_indexer_url:
            await _zmq_replay_cycle(
                2,
                kv_router2,
                "Router 2",
                endpoint2,
                standalone_indexer_url,
                engine_workers,
                send_requests_to_router,
                model_name,
            )

        # Wait for internal synchronization and ZMQ event propagation
        logger.info("Waiting for final synchronization")
        await asyncio.sleep(2)

        # Dump states from all sources
        logger.info("Dumping states from all sources")
        state1_json = await kv_router1.dump_events()
        state2_json = await kv_router2.dump_events()

        state1 = json.loads(state1_json)
        state2 = json.loads(state2_json)

        sorted_state1 = sorted(state1, key=sort_key)
        sorted_state2 = sorted(state2, key=sort_key)

        logger.info(f"Router 1 has {len(sorted_state1)} events")
        logger.info(f"Router 2 has {len(sorted_state2)} events")

        assert_event_dumps_equal(sorted_state1, sorted_state2, "Router 1", "Router 2")
        logger.info("Successfully verified Router 1 and Router 2 states are equal")

        # Verify standalone HTTP indexers build the same tree (via ZMQ)
        if standalone_indexer_url:
            sorted_standalone_a = await wait_for_standalone_events(
                standalone_indexer_url, sorted_state1, "Router 1", "Standalone A"
            )
            logger.info("Standalone A matches Router 1")

            if standalone_indexer_b_url:
                await wait_for_standalone_events(
                    standalone_indexer_b_url,
                    sorted_standalone_a,
                    "Standalone A",
                    "Standalone B",
                )
                logger.info(
                    "All 4 dumps match: Router 1, Router 2, Standalone A, Standalone B"
                )

    async def test_sync():
        with contextlib.ExitStack() as runtime_stack:
            await run_test(runtime_stack)

    asyncio.run(test_sync())

    logger.info("Indexers sync test completed successfully")


def _test_router_decisions_disagg(
    prefill_workers,
    decode_workers,
    block_size: int,
    request,
    frontend_port: int,
    test_payload: dict,
    store_backend: str = "etcd",
    request_plane: str = "nats",
    router_ais_config: Optional[dict[str, Any]] = None,
    enable_bootstrap: bool = False,
    require_kv_hit: bool = False,
):
    """Validate KV cache prefix reuse in disaggregated prefill-decode setup via HTTP frontend.

    Assumes prefill_workers and decode_workers are already initialized. This function manages
    router lifecycle and sends progressive requests with overlapping prefixes.

    This test:
    1. Starts the KV router frontend with disagg support
    2. Sends 4 progressive requests where each extends the previous tokens by block_size
    3. Extracts prefill_worker_id and decode_worker_id from response nvext
    4. Verifies all prefill_worker_ids are the same (due to prefix reuse routing)
    5. Verifies prefill_worker_id is NOT in the set of decode_worker_ids (true disagg)

    Args:
        prefill_workers: Prefill workers already initialized with __enter__()
        decode_workers: Decode workers already initialized with __enter__()
        block_size: Block size for KV cache
        request: Pytest request fixture for managing resources
        frontend_port: Port for the frontend HTTP server
        test_payload: Base test payload to send to /v1/chat/completions
        store_backend: Storage backend to use ("etcd" or "file"). Defaults to "etcd".
        router_ais_config: Optional AIS router perf-model config for frontend KV routing.
        require_kv_hit: If True, also assert the router predicted a KV cache hit
            (nvext.timing.kv_hit_rate > 0) for requests 2-4, which share a prefix
            with the previous request. This catches worker/router block-hash
            mismatches that routing to the same worker alone would not.

    Raises:
        AssertionError: If prefill_worker_ids differ across requests (prefix reuse failure)
        AssertionError: If prefill_worker_id is in decode_worker_ids (not true disagg)
    """
    with KVRouterProcess(
        request,
        block_size,
        frontend_port,
        decode_workers.namespace,
        store_backend,
        request_plane=request_plane,
        min_initial_workers=decode_workers.num_workers,
        router_ais_config=router_ais_config,
    ):
        # Start KV router frontend - uses decode_workers namespace for discovery
        # The frontend will auto-discover both prefill and decode workers
        logger.info(
            f"Starting KV router frontend on port {frontend_port} for disagg test"
        )

        frontend_url = f"http://localhost:{frontend_port}"
        chat_url = f"{frontend_url}/v1/chat/completions"

        # Wait for workers to register with frontend
        logger.info(
            "Waiting for prefill and decode workers to register with frontend..."
        )
        asyncio.run(
            wait_for_frontend_ready(
                frontend_url=frontend_url,
                expected_num_workers=(
                    prefill_workers.num_workers + decode_workers.num_workers
                ),
                timeout=120,
                engine_workers=[prefill_workers, decode_workers],
                store_backend=store_backend,
                request_plane=request_plane,
            )
        )

        async def send_progressive_requests():
            """Send 4 progressive requests with overlapping prefixes and collect worker IDs."""
            prefill_worker_ids = []
            decode_worker_ids = []

            # Generate base tokens for progressive prefix extension
            base_content = test_payload["messages"][0]["content"]

            async with aiohttp.ClientSession() as session:
                for i in range(4):
                    # Build progressive content by repeating base content
                    # Each iteration adds more content to extend the prefix
                    progressive_content = " ".join([base_content] * (i + 1))

                    # Create payload with worker_id and timing in extra_fields
                    payload = {
                        **test_payload,
                        "messages": [
                            {
                                "role": "user",
                                "content": progressive_content,
                            }
                        ],
                        "nvext": {"extra_fields": ["worker_id", "timing"]},
                        "stream": True,
                    }

                    logger.info(
                        f"Sending request {i + 1}/4 with progressive prefix "
                        f"(~{len(progressive_content)} chars)"
                    )

                    async with session.post(chat_url, json=payload) as response:
                        assert (
                            response.status == 200
                        ), f"Request {i + 1} failed with status {response.status}"

                        # Collect all chunks and look for nvext with worker_id and timing
                        prefill_wid = None
                        decode_wid = None
                        timing_info = None

                        body = await response.text()
                        for data in parse_sse_json_chunks(body):
                            nvext = data.get("nvext", {})
                            worker_id_info = nvext.get("worker_id", {})
                            if "prefill_worker_id" in worker_id_info:
                                prefill_wid = worker_id_info["prefill_worker_id"]
                            if "decode_worker_id" in worker_id_info:
                                decode_wid = worker_id_info["decode_worker_id"]
                            if "timing" in nvext:
                                timing_info = nvext["timing"]

                        logger.info(
                            f"Request {i + 1}: prefill_worker_id={prefill_wid}, "
                            f"decode_worker_id={decode_wid}, timing={timing_info}"
                        )

                        if prefill_wid is not None:
                            prefill_worker_ids.append(prefill_wid)
                        if decode_wid is not None:
                            decode_worker_ids.append(decode_wid)

                        # Verify timing info is present and valid.
                        # kv_transfer_estimated_latency_ms is measured on both the original
                        # and bootstrap prefill paths (uses first_token_time as stop).
                        assert (
                            timing_info is not None
                        ), f"Request {i + 1}: Expected timing info in final chunk, got None"
                        verify_response_timing(timing_info, disagg=not enable_bootstrap)
                        if require_kv_hit and i > 0:
                            kv_hit_rate = timing_info.get("kv_hit_rate")
                            assert kv_hit_rate is not None and kv_hit_rate > 0, (
                                f"Request {i + 1}: expected kv_hit_rate > 0 on a shared "
                                f"prefix, got {kv_hit_rate}; worker KV event hashes "
                                f"may not match the router's"
                            )

                    # Small delay between requests
                    await asyncio.sleep(1)

            return prefill_worker_ids, decode_worker_ids

        # Run the progressive requests
        prefill_ids, decode_ids = asyncio.run(send_progressive_requests())

        logger.info(f"Collected prefill_worker_ids: {prefill_ids}")
        logger.info(f"Collected decode_worker_ids: {decode_ids}")

        # Verify we got worker IDs from all requests
        assert len(prefill_ids) == 4, (
            f"Expected 4 prefill_worker_ids, got {len(prefill_ids)}. "
            f"Make sure nvext.extra_fields=['worker_id'] is being processed."
        )

        # Verify prefix reuse behavior.
        #
        # With KV events enabled, the router learns cache state asynchronously.
        # With the TCP request plane, we can observe a transient on the *first* request where
        # the second request is routed before the first request's KV "stored" events have been
        # fully ingested. After ingestion, routing stabilizes.
        #
        # So for TCP we assert that requests 2-4 converge to the same prefill worker; for NATS
        # request plane we keep the stronger assertion that all 4 match.
        if request_plane == "tcp":
            unique_prefill_ids = set(prefill_ids[1:])
            assert len(unique_prefill_ids) == 1, (
                f"Expected prefill requests 2-4 to route to the same worker due to prefix reuse, "
                f"but found {len(unique_prefill_ids)} unique prefill_worker_ids: {unique_prefill_ids}. "
                f"Full list: {prefill_ids}"
            )
        else:
            unique_prefill_ids = set(prefill_ids)
            assert len(unique_prefill_ids) == 1, (
                f"Expected all prefill requests to route to the same worker due to prefix reuse, "
                f"but found {len(unique_prefill_ids)} unique prefill_worker_ids: {unique_prefill_ids}. "
                f"Full list: {prefill_ids}"
            )

        # Verify prefill_worker_id is NOT in decode_worker_ids (true disagg)
        unique_decode_ids = set(decode_ids)
        prefill_id = prefill_ids[0]
        assert prefill_id not in unique_decode_ids, (
            f"Prefill worker {prefill_id} should NOT be in decode workers {unique_decode_ids}. "
            f"This suggests disaggregated mode is not working correctly - "
            f"prefill and decode should use separate worker pools."
        )

        logger.info(
            f"Successfully verified disaggregated routing:\n"
            f"  - All 4 requests routed to same prefill_worker_id={prefill_id} (prefix reuse)\n"
            f"  - Prefill worker is NOT in decode worker set {unique_decode_ids} (true disagg)"
        )


def _test_disagg_topology_required_prefill_pin_match_and_mismatch(
    decode_workers,
    block_size: int,
    request,
    frontend_port: int,
    test_payload: dict,
    prefill_zone_a_id: int,
    prefill_zone_b_id: int,
    shared_namespace: str,
    request_plane: str = "tcp",
):
    """Validate required topology constraints derived from pinned prefill workers."""
    with KVRouterProcess(
        request,
        block_size,
        frontend_port,
        namespace=decode_workers.namespace,
        request_plane=request_plane,
        min_initial_workers=decode_workers.num_workers,
    ):
        frontend_url = f"http://localhost:{frontend_port}"
        chat_url = f"{frontend_url}/v1/chat/completions"

        async def run_requests() -> None:
            await wait_for_frontend_ready(
                frontend_url=frontend_url,
                expected_num_workers=decode_workers.num_workers,
                timeout=120,
                engine_workers=decode_workers,
                request_plane=request_plane,
            )

            runtime = get_runtime(request_plane=request_plane)
            prefill_endpoint = runtime.endpoint(f"{shared_namespace}.prefill.generate")

            await poll_for_worker_instances(
                prefill_endpoint, decode_workers.num_workers
            )

            async def post_expect_status(
                session: aiohttp.ClientSession,
                payload: dict,
                expected_status: int,
                message: str,
                retry_statuses: set[int] | None = None,
                timeout_s: float = 30.0,
            ) -> str:
                retry_statuses = retry_statuses or set()
                deadline = asyncio.get_running_loop().time() + timeout_s
                attempt = 0
                last_status = None
                last_body = ""

                while True:
                    attempt += 1
                    async with session.post(chat_url, json=payload) as response:
                        response_body = await response.text()
                        if response.status == expected_status:
                            return response_body

                        last_status = response.status
                        last_body = response_body

                    if (
                        last_status not in retry_statuses
                        or asyncio.get_running_loop().time() >= deadline
                    ):
                        raise AssertionError(
                            f"{message}, got status={last_status} body={last_body}"
                        )

                    logger.info(
                        "%s not ready yet: status=%s attempt=%s; retrying...",
                        message,
                        last_status,
                        attempt,
                    )
                    await asyncio.sleep(1.0)

            zone_a_payload = {
                **test_payload,
                "nvext": {
                    "prefill_worker_id": prefill_zone_a_id,
                },
            }
            topology_ready_payload = {
                **zone_a_payload,
                "messages": [{"role": "user", "content": "test"}],
                "max_tokens": 1,
                "stream": False,
            }
            logger.info("Waiting for topology-valid frontend readiness...")
            await wait_for_frontend_ready(
                frontend_url=frontend_url,
                expected_num_workers=decode_workers.num_workers,
                timeout=120,
                test_payload=topology_ready_payload,
                engine_workers=decode_workers,
                request_plane=request_plane,
            )

            async with aiohttp.ClientSession() as session:
                await post_expect_status(
                    session,
                    zone_a_payload,
                    200,
                    "Expected required KV-transfer topology match to succeed",
                    retry_statuses={404},
                )

            zone_b_payload = {
                **test_payload,
                "nvext": {
                    "prefill_worker_id": prefill_zone_b_id,
                },
            }
            async with aiohttp.ClientSession() as session:
                await post_expect_status(
                    session,
                    zone_b_payload,
                    503,
                    "Expected required KV-transfer topology mismatch to fail",
                )

        asyncio.run(run_requests())


def _test_router_decisions_disagg_round_robin_prefill_dp_rank(
    prefill_workers,
    decode_workers,
    block_size: int,
    request,
    frontend_port: int,
    test_payload: dict,
    expected_prefill_dp_ranks: int,
    store_backend: str = "etcd",
    request_plane: str = "nats",
):
    """Verify disaggregated round-robin requests store prefill KV blocks across DP ranks."""

    with FrontendRouterProcess(
        request,
        block_size,
        frontend_port,
        decode_workers.namespace,
        store_backend,
        request_plane=request_plane,
        router_mode="round-robin",
        min_initial_workers=decode_workers.num_workers,
    ):
        logger.info(
            "Starting round-robin frontend on port %s for disagg prefill dp-rank test",
            frontend_port,
        )

        async def run_test(runtime):
            frontend_url = f"http://localhost:{frontend_port}"
            chat_url = f"{frontend_url}/v1/chat/completions"
            await wait_for_frontend_ready(
                frontend_url=frontend_url,
                expected_num_workers=(
                    prefill_workers.num_workers + decode_workers.num_workers
                ),
                timeout=120,
                engine_workers=[prefill_workers, decode_workers],
                store_backend=store_backend,
                request_plane=request_plane,
            )

            prefill_endpoint = runtime.endpoint(
                f"{prefill_workers.namespace}.prefill.generate"
            )

            observer_router = _create_kv_router_with_timeout(
                router_factory=lambda: KvRouter(
                    endpoint=prefill_endpoint,
                    block_size=block_size,
                    kv_router_config=KvRouterConfig(
                        use_kv_events=True,
                        router_event_threads=4,
                        router_track_prefill_tokens=True,
                        router_prefill_load_model="none",
                    ),
                ),
                num_workers=prefill_workers.num_workers,
                engine_workers=prefill_workers,
            )

            worker_ids = sorted(
                await poll_for_worker_instances(
                    prefill_endpoint,
                    prefill_workers.num_workers,
                )
            )
            prefill_worker_id = worker_ids[0]

            def stored_blocks_by_dp_rank(events_json: str) -> dict[int, int]:
                counts = {dp_rank: 0 for dp_rank in range(expected_prefill_dp_ranks)}
                for event in json.loads(events_json):
                    if event.get("worker_id") != prefill_worker_id:
                        continue
                    stored = event.get("event", {}).get("data", {}).get("stored")
                    if stored is None:
                        continue
                    dp_rank = event.get("event", {}).get("dp_rank", 0)
                    counts[dp_rank] = counts.get(dp_rank, 0) + len(
                        stored.get("blocks", [])
                    )
                return counts

            await asyncio.sleep(2.0)
            baseline_counts = stored_blocks_by_dp_rank(
                await observer_router.dump_events()
            )

            async with aiohttp.ClientSession() as session:
                for request_idx in range(expected_prefill_dp_ranks * 2):
                    prompt_tokens = " ".join(
                        f"prefill-{request_idx}-token-{token_idx}"
                        for token_idx in range(block_size * 3)
                    )
                    payload = {
                        **test_payload,
                        "stream": False,
                        "max_tokens": 1,
                        "messages": [
                            {
                                "role": "user",
                                "content": prompt_tokens,
                            }
                        ],
                    }
                    async with session.post(chat_url, json=payload) as response:
                        assert response.status == 200, (
                            f"Request {request_idx + 1} failed with status "
                            f"{response.status}: {await response.text()}"
                        )
                        await response.text()
                    await asyncio.sleep(0.5)

            await asyncio.sleep(2.0)
            final_counts = stored_blocks_by_dp_rank(await observer_router.dump_events())
            return prefill_worker_id, baseline_counts, final_counts

        async def test_sync():
            with managed_runtime(
                store_backend=store_backend, request_plane=request_plane
            ) as runtime:
                return await run_test(runtime)

        prefill_worker_id, baseline_counts, final_counts = asyncio.run(test_sync())

        delta_counts = {
            dp_rank: final_counts.get(dp_rank, 0) - baseline_counts.get(dp_rank, 0)
            for dp_rank in range(expected_prefill_dp_ranks)
        }
        active_dp_ranks = sorted(
            dp_rank for dp_rank, block_count in delta_counts.items() if block_count > 0
        )

        assert active_dp_ranks == list(range(expected_prefill_dp_ranks)), (
            f"Expected round-robin prefill requests for worker {prefill_worker_id} "
            f"to store KV blocks on dp_ranks {list(range(expected_prefill_dp_ranks))}, "
            f"but saw deltas {delta_counts}"
        )


def _test_router_decisions(
    engine_workers,
    endpoint,
    model_name: str,
    request,
    test_dp_rank: bool = False,
    block_size: int = 8,
    use_kv_events: bool = True,
    router_event_threads: int = 4,
    standalone_indexer_url: Optional[str] = None,
    standalone_selector_url: Optional[str] = None,
    router_ais_config: Optional[dict[str, Any]] = None,
    router_predicted_ttl_secs: Optional[float] = None,
    router_approximate_cache_policy: str = "ttl",
    initial_wait: float = 0.25,
):
    """Validate cross-worker routing decisions based on longest prefix match.

    Assumes engine workers are already initialized.
    Seeds two routing targets (worker a and worker b) with different prefix trees,
    then verifies the router picks the correct worker for subsequent requests.

    Test sequence (7 blocks A-G, each block_size tokens, 5 requests):
    1. [A, B]       → force worker a        (seed worker a's tree)
    2. [A, C, D]    → force worker a        (branch under A on worker a)
    3. [A, C, E]    → force worker b        (seed worker b's tree)
    4. [A, C, D, F] → router picks          (worker a wins: prefix [A,C,D]=3 vs worker b [A,C]=2)
    5. [A, C, E, G] → router picks          (worker b wins: prefix [A,C,E]=3 vs worker a [A,C]=2)

    Args:
        engine_workers: Backend worker instance ({MockerProcess, VLLMProcess, TRTLLMProcess}) (already initialized with __enter__())
        endpoint: Endpoint of the engine workers
        model_name: Name of the model
        request: Pytest request fixture
        test_dp_rank: If True, also forces and validates dp_rank routing (for data parallel setups)
        block_size: KV cache block size. Defaults to 8.
        use_kv_events: If True (default), uses KV events from workers. If False, uses
            approximate routing with the configured retention policy (--no-kv-events mode).
        router_ais_config: Optional AIS router perf-model config for direct KvRouter tests.
        router_approximate_cache_policy: Retention policy for the local approximate indexer.

    Raises:
        AssertionError: If routing decisions don't match expected prefix logic
    """

    # Use async to manage the test flow
    async def test_sync():
        # If standalone indexer mode, launch workers one-by-one and register.
        # Must happen before KvRouter creation since KvRouter blocks until workers appear.
        if standalone_indexer_url:
            await engine_workers.launch_workers_with_indexer(endpoint)

        # Workers register one instance per process (not per dp_rank)
        expected_num_instances = engine_workers.num_workers

        kv_router_config = KvRouterConfig(
            use_kv_events=use_kv_events,
            router_event_threads=router_event_threads,
            router_track_prefill_tokens=True,
            router_prefill_load_model=(
                "ais" if router_ais_config is not None else "none"
            ),
            router_predicted_ttl_secs=router_predicted_ttl_secs,
            router_approximate_cache_policy=router_approximate_cache_policy,
        )
        ais_perf_config = (
            AisPerfConfig(config=router_ais_config)
            if router_ais_config is not None
            else None
        )

        kv_router = _create_kv_router_with_timeout(
            router_factory=lambda: KvRouter(
                endpoint=endpoint,
                block_size=block_size,
                kv_router_config=kv_router_config,
                ais_perf_config=ais_perf_config,
            ),
            num_workers=expected_num_instances,
            engine_workers=engine_workers,
        )

        # Wait for workers to be ready and get their instance IDs
        worker_ids = await wait_for_workers_ready(
            endpoint,
            kv_router,
            expected_num_workers=expected_num_instances,
            model_name=model_name,
        )
        logger.info(f"Workers ready: {worker_ids}")

        # Determine worker a / worker b routing targets
        if len(worker_ids) >= 2:
            worker_a_id = worker_ids[0]
            worker_b_id = worker_ids[1]
        elif len(worker_ids) == 1 and test_dp_rank:
            worker_a_id = worker_ids[0]
            worker_b_id = worker_ids[0]
        else:
            raise AssertionError(
                f"Need at least 2 routing targets but got {len(worker_ids)} worker(s) "
                f"with test_dp_rank={test_dp_rank}"
            )

        dp_rank_a = 0 if test_dp_rank else None
        dp_rank_b = 1 if test_dp_rank else None

        logger.info(
            f"Routing targets: worker_a=(id={worker_a_id}, dp_rank={dp_rank_a}), "
            f"worker_b=(id={worker_b_id}, dp_rank={dp_rank_b})"
        )

        # Generate 7 random blocks (A-G)
        num_blocks = 7
        blocks = [
            [random.randint(1, 10000) for _ in range(block_size)]
            for _ in range(num_blocks)
        ]
        A, B, C, D, E, F, G = blocks

        # 5 requests with specific prefix structure
        request_specs = [
            # (token_ids, forced_worker_id, forced_dp_rank, sleep_after)
            (A + B, worker_a_id, dp_rank_a, 0.1),  # req1: seed worker a
            (
                A + C + D,
                worker_a_id,
                dp_rank_a,
                0.1,
            ),  # req2: branch under A on worker a
            (A + C + E, worker_b_id, dp_rank_b, 2.0),  # req3: seed worker b
            (
                A + C + D + F,
                None,
                None,
                2.0,
            ),  # req4: router picks (worker a should win)
            (
                A + C + E + G,
                None,
                None,
                2.0,
            ),  # req5: router picks (worker b should win)
        ]
        dp_a = dp_rank_a if dp_rank_a is not None else 0
        dp_b = dp_rank_b if dp_rank_b is not None else 0
        expected_overlap_by_request = {
            4: {(worker_a_id, dp_a): 3, (worker_b_id, dp_b): 2},
            5: {(worker_a_id, dp_a): 2, (worker_b_id, dp_b): 3},
        }

        response_worker_ids: list[dict[str, Optional[int]]] = []

        for i, (token_ids, wid_override, dp_override, sleep_after) in enumerate(
            request_specs
        ):
            log_msg = f"Sending request {i + 1}/5 with {len(token_ids)} tokens"
            if wid_override is not None:
                log_msg += f" - FORCING worker_id={wid_override}"
                if dp_override is not None:
                    log_msg += f", dp_rank={dp_override}"
            logger.info(log_msg)

            request_idx = i + 1
            if request_idx in expected_overlap_by_request:
                await _assert_overlap_scores(
                    kv_router,
                    token_ids,
                    block_size,
                    expected_overlap_by_request[request_idx],
                    f"request {request_idx}",
                )

            result = await send_request_via_python_kv_router(
                kv_python_router=kv_router,
                model_name=model_name,
                token_ids=token_ids,
                # XPU workers have longer startup latency; pass as parameter
                # to avoid affecting CUDA tests.
                initial_wait=initial_wait,
                stop_conditions={
                    "ignore_eos": True,
                    "max_tokens": 2,
                },
                worker_id=wid_override,
                dp_rank=dp_override,
                return_worker_ids=True,
            )
            assert isinstance(result, dict), f"Expected dict result, got {type(result)}"
            response_worker_ids.append(result)
            logger.info(
                f"Request {i + 1} response: prefill_worker_id={result.get('prefill_worker_id')}, "
                f"decode_worker_id={result.get('decode_worker_id')}, "
                f"prefill_dp_rank={result.get('prefill_dp_rank')}, "
                f"decode_dp_rank={result.get('decode_dp_rank')}"
            )

            if sleep_after > 0:
                await asyncio.sleep(sleep_after)

        events_json = await kv_router.dump_events()
        return (
            events_json,
            worker_a_id,
            worker_b_id,
            dp_rank_a,
            dp_rank_b,
            response_worker_ids,
            A + C + D + F,  # req4 tokens for standalone indexer /score verification
        )

    # Run the async test
    (
        events_json,
        worker_a_id,
        worker_b_id,
        dp_rank_a,
        dp_rank_b,
        response_worker_ids,
        req4_tokens,
    ) = asyncio.run(test_sync())

    # Verify request 4 routed to worker a (longest prefix match)
    req4 = response_worker_ids[3]
    assert req4["prefill_worker_id"] == worker_a_id, (
        f"Request 4: expected prefill_worker_id={worker_a_id} (longest prefix match), "
        f"got {req4['prefill_worker_id']}"
    )
    if test_dp_rank:
        assert (
            req4["prefill_dp_rank"] == dp_rank_a
        ), f"Request 4: expected prefill_dp_rank={dp_rank_a}, got {req4['prefill_dp_rank']}"

    # Verify request 5 routed to worker b (longest prefix match)
    req5 = response_worker_ids[4]
    assert req5["prefill_worker_id"] == worker_b_id, (
        f"Request 5: expected prefill_worker_id={worker_b_id} (longest prefix match), "
        f"got {req5['prefill_worker_id']}"
    )
    if test_dp_rank:
        assert (
            req5["prefill_dp_rank"] == dp_rank_b
        ), f"Request 5: expected prefill_dp_rank={dp_rank_b}, got {req5['prefill_dp_rank']}"

    logger.info(
        f"Response routing verified: req4 → worker_a (id={worker_a_id}, dp_rank={dp_rank_a}), "
        f"req5 → worker_b (id={worker_b_id}, dp_rank={dp_rank_b})"
    )

    # Parse events and verify event counts per routing target
    events = json.loads(events_json)

    # Always group by (worker_id, dp_rank)
    events_by_key: dict[tuple[int, int], list[Any]] = {}
    for event in events:
        worker_id = event.get("worker_id")
        dp_rank = event.get("event", {}).get("dp_rank", 0)
        key = (worker_id, dp_rank)
        if key not in events_by_key:
            events_by_key[key] = []
        events_by_key[key].append(event)

    def count_stored_blocks(events: list[Any]) -> int:
        total = 0
        for event in events:
            stored = event.get("event", {}).get("data", {}).get("stored")
            if stored is None:
                continue
            total += len(stored.get("blocks", []))
        return total

    logger.info(
        "Stored blocks by (worker_id, dp_rank): "
        f"{[(key, count_stored_blocks(evts)) for key, evts in events_by_key.items()]}"
    )

    # Worker a key: 5 stored blocks (A, B from req1; C, D from req2; F from req4)
    worker_a_key = (worker_a_id, dp_rank_a if dp_rank_a is not None else 0)
    worker_a_blocks = count_stored_blocks(events_by_key.get(worker_a_key, []))
    assert worker_a_blocks == 5, (
        f"Expected worker_a {worker_a_key} to have 5 stored blocks (A,B + C,D + F), "
        f"but found {worker_a_blocks}"
    )

    # Worker b key: 4 stored blocks (A, C, E from req3; G from req5)
    worker_b_key = (worker_b_id, dp_rank_b if dp_rank_b is not None else 0)
    worker_b_blocks = count_stored_blocks(events_by_key.get(worker_b_key, []))
    assert worker_b_blocks == 4, (
        f"Expected worker_b {worker_b_key} to have 4 stored blocks (A,C,E + G), "
        f"but found {worker_b_blocks}"
    )

    logger.info(
        f"Successfully verified cross-worker routing: "
        f"worker_a {worker_a_key} has {worker_a_blocks} stored blocks, "
        f"worker_b {worker_b_key} has {worker_b_blocks} stored blocks"
    )

    # Verify standalone indexer scores via HTTP POST /query
    if standalone_indexer_url:
        _dp_a = dp_rank_a if dp_rank_a is not None else 0
        _dp_b = dp_rank_b if dp_rank_b is not None else 0

        async def _verify_scores():
            # Wait for ZMQ events to propagate to the indexer
            await asyncio.sleep(3)

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{standalone_indexer_url}/query",
                    json={"token_ids": req4_tokens, "model_name": model_name},
                ) as resp:
                    assert resp.status == 200, f"POST /query failed: {resp.status}"
                    scores = (await resp.json())["scores"]

                    id_a = str(worker_a_id)
                    id_b = str(worker_b_id)
                    dp_a = str(_dp_a)
                    dp_b = str(_dp_b)
                    score_a = scores[id_a][dp_a]
                    score_b = scores[id_b][dp_b]

                    logger.info(
                        f"Standalone indexer /query: {id_a}[{dp_a}]={score_a}, "
                        f"{id_b}[{dp_b}]={score_b}"
                    )
                    assert score_a > score_b, (
                        f"Expected instance {id_a} dp_rank {dp_a} score {score_a} > "
                        f"instance {id_b} dp_rank {dp_b} score {score_b} for req4 tokens"
                    )

        asyncio.run(_verify_scores())

    # Verify standalone selection service scores via HTTP POST /overlap_scores.
    if standalone_selector_url:
        _dp_a = dp_rank_a if dp_rank_a is not None else 0
        _dp_b = dp_rank_b if dp_rank_b is not None else 0

        async def _verify_selection_service_scores():
            # The sidecar readiness gate confirms registration; allow KV events to settle.
            await asyncio.sleep(3)

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{standalone_selector_url}/overlap_scores",
                    json={"token_ids": req4_tokens, "model_name": model_name},
                ) as resp:
                    assert (
                        resp.status == 200
                    ), f"POST /overlap_scores failed: {resp.status} {await resp.text()}"
                    body = await resp.json()

                    scores = {
                        (worker["worker_id"], worker["dp_rank"]): worker
                        for worker in body["workers"]
                    }
                    score_a = scores[(worker_a_id, _dp_a)]["device_blocks"]
                    score_b = scores[(worker_b_id, _dp_b)]["device_blocks"]

                    logger.info(
                        "Standalone selection /overlap_scores: %s[%s]=%s, %s[%s]=%s",
                        worker_a_id,
                        _dp_a,
                        score_a,
                        worker_b_id,
                        _dp_b,
                        score_b,
                    )
                    assert score_a > score_b, (
                        f"Expected selection service worker {worker_a_id} dp_rank {_dp_a} "
                        f"score {score_a} > worker {worker_b_id} dp_rank {_dp_b} "
                        f"score {score_b} for req4 tokens"
                    )

        asyncio.run(_verify_selection_service_scores())


def _test_router_cache_salt_isolation(
    engine_workers,
    endpoint,
    model_name: str,
    block_size: int,
):
    """Verify cache-salted engine events remain isolated in the router index."""

    async def test_sync():
        expected_num_instances = engine_workers.num_workers
        kv_router = _create_kv_router_with_timeout(
            router_factory=lambda: KvRouter(
                endpoint=endpoint,
                block_size=block_size,
                kv_router_config=KvRouterConfig(
                    use_kv_events=True,
                    router_event_threads=4,
                ),
            ),
            num_workers=expected_num_instances,
            engine_workers=engine_workers,
        )

        worker_ids = await wait_for_workers_ready(
            endpoint,
            kv_router,
            expected_num_workers=expected_num_instances,
            model_name=model_name,
        )
        assert len(worker_ids) >= 2, "cache-salt isolation requires two workers"

        worker_a = (worker_ids[0], 0)
        worker_b = (worker_ids[1], 0)
        token_ids = list(range(1_000, 1_000 + block_size * 2))
        expected_blocks = len(token_ids) // block_size

        async def generate(cache_salt: str, worker_id: Optional[int] = None) -> int:
            """Run one request and return the worker it was routed to."""
            routing: dict[str, Any] = {"cache_salt": cache_salt}
            if worker_id is not None:
                routing["backend_instance_id"] = worker_id
            request = {
                "model": model_name,
                "token_ids": token_ids,
                "stop_conditions": {"ignore_eos": True, "max_tokens": 2},
                "sampling_options": {},
                "output_options": {},
                "eos_token_ids": [],
                "extra_args": {"nvext": {"cache_salt": cache_salt}},
                "routing": routing,
            }
            stream = await kv_router.generate_from_request(request)
            return await read_routed_worker_from_stream(stream, f"tenant {cache_salt}")

        async def device_blocks(
            cache_salt: Optional[str],
        ) -> dict[tuple[int, int], int]:
            scores = await kv_router.get_overlap_scores(
                token_ids,
                include_shared=False,
                cache_namespace=cache_salt,
            )
            assert scores["block_size"] == block_size
            assert scores["num_blocks"] == expected_blocks
            assert scores["shared_cache"]["enabled"] is False
            return {
                (row["worker_id"], row["dp_rank"]): row["device_blocks"]
                for row in scores["workers"]
            }

        async def wait_for_scores(
            cache_salt: Optional[str],
            expected: dict[tuple[int, int], int],
        ) -> None:
            deadline = time.monotonic() + 10
            last_scores: dict[tuple[int, int], int] = {}
            expected_nonzero = {key: value for key, value in expected.items() if value}
            while time.monotonic() < deadline:
                last_scores = await device_blocks(cache_salt)
                actual_nonzero = {
                    key: value for key, value in last_scores.items() if value
                }
                if actual_nonzero == expected_nonzero:
                    return
                await asyncio.sleep(0.25)
            raise AssertionError(
                f"cache_salt={cache_salt!r}: expected {expected}, got {last_scores}"
            )

        async def wait_for_worker(cache_salt: str, expected: tuple[int, int]) -> None:
            deadline = time.monotonic() + 10
            last_selection: tuple[int, int, int] | None = None
            while time.monotonic() < deadline:
                last_selection = await kv_router.best_worker(
                    token_ids,
                    cache_namespace=cache_salt,
                )
                if (
                    last_selection[:2] == expected
                    and last_selection[2] == expected_blocks
                ):
                    logger.info(
                        "cache_salt=%r selected worker=%s with %d overlap blocks",
                        cache_salt,
                        expected,
                        expected_blocks,
                    )
                    return
                await asyncio.sleep(0.25)
            raise AssertionError(
                f"cache_salt={cache_salt!r}: expected worker {expected} with "
                f"{expected_blocks} overlap blocks, got {last_selection}"
            )

        await generate("tenant-a", worker_a[0])
        await wait_for_scores("tenant-a", {worker_a: expected_blocks})
        await wait_for_scores("tenant-b", {})
        await wait_for_scores(None, {})

        await generate("tenant-b", worker_b[0])
        await wait_for_scores("tenant-b", {worker_b: expected_blocks})
        await wait_for_scores("tenant-a", {worker_a: expected_blocks})
        await wait_for_scores(None, {})
        await wait_for_worker("tenant-a", worker_a)
        await wait_for_worker("tenant-b", worker_b)

        # Unpinned repeats must reach their tenant's worker. Score checks alone
        # miss a misroute: seeding already met them, and its events may arrive late.
        assert await generate("tenant-a") == worker_a[0]
        assert await generate("tenant-b") == worker_b[0]
        await wait_for_scores("tenant-a", {worker_a: expected_blocks})
        await wait_for_scores("tenant-b", {worker_b: expected_blocks})

    asyncio.run(test_sync())


def _test_router_lora_isolation(
    engine_workers,
    endpoint,
    model_name: str,
    block_size: int,
    lora_name: str,
    lora_uri: str,
):
    """Verify LoRA adapter blocks are reused by adapter requests and stay
    isolated from base-model blocks in the router index."""
    from tests.serve.lora_utils import load_lora_adapter

    async def test_sync():
        expected_num_instances = engine_workers.num_workers
        kv_router = _create_kv_router_with_timeout(
            router_factory=lambda: KvRouter(
                endpoint=endpoint,
                block_size=block_size,
                kv_router_config=KvRouterConfig(
                    use_kv_events=True,
                    router_event_threads=4,
                ),
            ),
            num_workers=expected_num_instances,
            engine_workers=engine_workers,
        )

        worker_ids = await wait_for_workers_ready(
            endpoint,
            kv_router,
            expected_num_workers=expected_num_instances,
            model_name=model_name,
        )
        assert len(worker_ids) >= 2, "LoRA isolation requires two workers"

        for system_port in engine_workers.system_ports:
            await asyncio.to_thread(load_lora_adapter, system_port, lora_name, lora_uri)

        worker_a = (worker_ids[0], 0)
        worker_b = (worker_ids[1], 0)
        token_ids = list(range(1_000, 1_000 + block_size * 2))
        expected_blocks = len(token_ids) // block_size

        async def generate(lora: Optional[str], worker_id: Optional[int] = None) -> int:
            """Run one request and return the worker it was routed to."""
            routing: dict[str, Any] = {}
            if lora is not None:
                routing["lora_name"] = lora
            if worker_id is not None:
                routing["backend_instance_id"] = worker_id
            request = {
                "model": lora or model_name,
                "token_ids": token_ids,
                "stop_conditions": {"ignore_eos": True, "max_tokens": 2},
                "sampling_options": {},
                "output_options": {},
                "eos_token_ids": [],
                "routing": routing,
            }
            stream = await kv_router.generate_from_request(request)
            return await read_routed_worker_from_stream(stream, f"lora={lora!r}")

        async def device_blocks(lora: Optional[str]) -> dict[tuple[int, int], int]:
            scores = await kv_router.get_overlap_scores(
                token_ids,
                include_shared=False,
                lora_name=lora,
            )
            assert scores["block_size"] == block_size
            assert scores["num_blocks"] == expected_blocks
            return {
                (row["worker_id"], row["dp_rank"]): row["device_blocks"]
                for row in scores["workers"]
            }

        async def wait_for_scores(
            lora: Optional[str],
            expected: dict[tuple[int, int], int],
        ) -> None:
            deadline = time.monotonic() + 10
            last_scores: dict[tuple[int, int], int] = {}
            while time.monotonic() < deadline:
                last_scores = await device_blocks(lora)
                if {k: v for k, v in last_scores.items() if v} == expected:
                    return
                await asyncio.sleep(0.25)
            raise AssertionError(
                f"lora={lora!r}: expected {expected}, got {last_scores}"
            )

        async def wait_for_worker(lora: Optional[str], expected: tuple[int, int]):
            deadline = time.monotonic() + 10
            last_selection: tuple[int, int, int] | None = None
            while time.monotonic() < deadline:
                last_selection = await kv_router.best_worker(token_ids, lora_name=lora)
                if (
                    last_selection[:2] == expected
                    and last_selection[2] == expected_blocks
                ):
                    return
                await asyncio.sleep(0.25)
            raise AssertionError(
                f"lora={lora!r}: expected worker {expected} with "
                f"{expected_blocks} overlap blocks, got {last_selection}"
            )

        # Adapter blocks are indexed under the adapter, not the base model.
        await generate(lora_name, worker_a[0])
        await wait_for_scores(lora_name, {worker_a: expected_blocks})
        await wait_for_scores(None, {})

        # The same prompt on the base model is cached separately.
        await generate(None, worker_b[0])
        await wait_for_scores(None, {worker_b: expected_blocks})
        await wait_for_scores(lora_name, {worker_a: expected_blocks})
        await wait_for_worker(lora_name, worker_a)
        await wait_for_worker(None, worker_b)

        # Unpinned repeats must go back to the worker that holds their blocks,
        # and must not leave a copy on the other worker.
        assert await generate(lora_name) == worker_a[0]
        assert await generate(None) == worker_b[0]
        await wait_for_scores(lora_name, {worker_a: expected_blocks})
        await wait_for_scores(None, {worker_b: expected_blocks})

    asyncio.run(test_sync())


def _test_busy_threshold_endpoint(
    engine_workers,
    block_size: int,
    request,
    frontend_port: int,
    test_payload: dict,
    store_backend: str = "etcd",
    request_plane: str = "nats",
):
    """Test that the /busy_threshold endpoint can be hit and responds correctly.

    TODO: This doesn't actually test any e2e rejection for now. A proper test would:
    1. Set a very low threshold
    2. Send enough requests to exceed the threshold
    3. Verify that subsequent requests are rejected with 529

    For now, this test only verifies the endpoint is accessible and returns valid responses.

    Args:
        engine_workers: MockerProcess instance (already initialized with __enter__())
        block_size: Block size for KV cache
        request: Pytest request fixture for managing resources
        frontend_port: Port for the frontend HTTP server
        test_payload: Base test payload (used to extract model name)
        store_backend: Storage backend to use ("etcd" or "file"). Defaults to "etcd".
        request_plane: Request plane to use ("nats" or "tcp"). Defaults to "nats".

    Raises:
        AssertionError: If endpoint responses are incorrect
    """
    # Initial thresholds - we need to start with these so the monitor is created
    initial_active_decode_blocks_threshold = 0.9
    initial_active_prefill_tokens_threshold = 1000  # Literal token count threshold

    with reserved_ports(1, DynamoPortRange.FRONTEND) as (admin_port,), KVRouterProcess(
        request,
        block_size,
        frontend_port,
        engine_workers.namespace,
        store_backend,
        blocks_threshold=initial_active_decode_blocks_threshold,
        tokens_threshold=initial_active_prefill_tokens_threshold,
        request_plane=request_plane,
        extra_env={
            "DYN_ENABLE_FRONTEND_ADMIN_API": "1",
            "DYN_FRONTEND_ADMIN_PORT": str(admin_port),
        },
    ):
        # Start KV router frontend with initial thresholds to create monitor
        logger.info(f"Starting KV router frontend on port {frontend_port}")

        frontend_url = f"http://localhost:{frontend_port}"
        busy_threshold_url = f"http://127.0.0.1:{admin_port}/busy_threshold"

        # Wait for workers to register with frontend
        logger.info("Waiting for workers to register with frontend...")
        asyncio.run(
            wait_for_frontend_ready(
                frontend_url=frontend_url,
                expected_num_workers=engine_workers.num_workers,
                timeout=120,
                engine_workers=engine_workers,
                store_backend=store_backend,
                request_plane=request_plane,
            )
        )

        model_name = test_payload.get("model", "test-model")

        async def test_busy_threshold_api():
            async with aiohttp.ClientSession() as session:
                # Test 1: GET /busy_threshold - list all thresholds
                logger.info("Testing GET /busy_threshold (list all)")
                async with session.get(busy_threshold_url) as response:
                    assert (
                        response.status == 200
                    ), f"GET /busy_threshold failed with status {response.status}"
                    data = await response.json()
                    assert (
                        "thresholds" in data
                    ), f"Expected 'thresholds' key in response: {data}"
                    logger.info(f"GET /busy_threshold response: {data}")

                # Test 2: POST /busy_threshold with model only (get thresholds)
                logger.info(
                    f"Testing POST /busy_threshold to get thresholds for model '{model_name}'"
                )
                async with session.post(
                    busy_threshold_url,
                    json={"model": model_name},
                ) as response:
                    assert (
                        response.status == 200
                    ), f"POST /busy_threshold (get) failed with status {response.status}"
                    data = await response.json()
                    assert (
                        data.get("active_decode_blocks_threshold")
                        == initial_active_decode_blocks_threshold
                    ), f"Expected initial active_decode_blocks_threshold={initial_active_decode_blocks_threshold}: {data}"
                    assert (
                        data.get("active_prefill_tokens_threshold")
                        == initial_active_prefill_tokens_threshold
                    ), f"Expected initial active_prefill_tokens_threshold={initial_active_prefill_tokens_threshold}: {data}"
                    logger.info(
                        f"POST /busy_threshold (get) response: status={response.status}, data={data}"
                    )

                # Test 3: POST /busy_threshold to set active_decode_blocks_threshold only
                test_active_decode_blocks_threshold = 0.75
                logger.info(
                    f"Testing POST /busy_threshold to set active_decode_blocks_threshold={test_active_decode_blocks_threshold}"
                )
                async with session.post(
                    busy_threshold_url,
                    json={
                        "model": model_name,
                        "active_decode_blocks_threshold": test_active_decode_blocks_threshold,
                    },
                ) as response:
                    assert (
                        response.status == 200
                    ), f"POST /busy_threshold (set blocks) failed with status {response.status}"
                    data = await response.json()
                    assert (
                        data.get("model") == model_name
                    ), f"Expected model={model_name}: {data}"
                    assert (
                        data.get("active_decode_blocks_threshold")
                        == test_active_decode_blocks_threshold
                    ), f"Expected active_decode_blocks_threshold={test_active_decode_blocks_threshold}: {data}"
                    logger.info(f"POST /busy_threshold (set blocks) response: {data}")

                # Test 4: POST /busy_threshold to set active_prefill_tokens_threshold only
                test_active_prefill_tokens_threshold = (
                    2000  # Literal token count threshold
                )
                logger.info(
                    f"Testing POST /busy_threshold to set active_prefill_tokens_threshold={test_active_prefill_tokens_threshold}"
                )
                async with session.post(
                    busy_threshold_url,
                    json={
                        "model": model_name,
                        "active_prefill_tokens_threshold": test_active_prefill_tokens_threshold,
                    },
                ) as response:
                    assert (
                        response.status == 200
                    ), f"POST /busy_threshold (set tokens) failed with status {response.status}"
                    data = await response.json()
                    assert (
                        data.get("active_prefill_tokens_threshold")
                        == test_active_prefill_tokens_threshold
                    ), f"Expected active_prefill_tokens_threshold={test_active_prefill_tokens_threshold}: {data}"
                    logger.info(f"POST /busy_threshold (set tokens) response: {data}")

                # Test 5: POST /busy_threshold to set both thresholds
                new_active_decode_blocks_threshold = 0.5
                new_active_prefill_tokens_threshold = (
                    1200  # Literal token count threshold
                )
                logger.info(
                    f"Testing POST /busy_threshold to set both thresholds: "
                    f"active_decode_blocks={new_active_decode_blocks_threshold}, active_prefill_tokens={new_active_prefill_tokens_threshold}"
                )
                async with session.post(
                    busy_threshold_url,
                    json={
                        "model": model_name,
                        "active_decode_blocks_threshold": new_active_decode_blocks_threshold,
                        "active_prefill_tokens_threshold": new_active_prefill_tokens_threshold,
                    },
                ) as response:
                    assert (
                        response.status == 200
                    ), f"POST /busy_threshold (set both) failed with status {response.status}"
                    data = await response.json()
                    assert (
                        data.get("active_decode_blocks_threshold")
                        == new_active_decode_blocks_threshold
                    ), f"Expected active_decode_blocks_threshold={new_active_decode_blocks_threshold}: {data}"
                    assert (
                        data.get("active_prefill_tokens_threshold")
                        == new_active_prefill_tokens_threshold
                    ), f"Expected active_prefill_tokens_threshold={new_active_prefill_tokens_threshold}: {data}"
                    logger.info(f"POST /busy_threshold (set both) response: {data}")

                # Test 6: GET /busy_threshold - verify thresholds appear in list
                logger.info("Testing GET /busy_threshold to verify thresholds in list")
                async with session.get(busy_threshold_url) as response:
                    assert (
                        response.status == 200
                    ), f"GET /busy_threshold failed with status {response.status}"
                    data = await response.json()
                    thresholds = data.get("thresholds", [])
                    model_entry = next(
                        (t for t in thresholds if t["model"] == model_name), None
                    )
                    assert (
                        model_entry is not None
                    ), f"Expected model '{model_name}' in thresholds: {data}"
                    assert (
                        model_entry.get("active_decode_blocks_threshold")
                        == new_active_decode_blocks_threshold
                    ), f"Expected active_decode_blocks_threshold={new_active_decode_blocks_threshold}: {data}"
                    assert (
                        model_entry.get("active_prefill_tokens_threshold")
                        == new_active_prefill_tokens_threshold
                    ), f"Expected active_prefill_tokens_threshold={new_active_prefill_tokens_threshold}: {data}"
                    logger.info(f"GET /busy_threshold (after set) response: {data}")

                # Test 7: Invalid active_decode_blocks_threshold value (should fail validation)
                logger.info(
                    "Testing POST /busy_threshold with invalid active_decode_blocks_threshold (>1.0)"
                )
                async with session.post(
                    busy_threshold_url,
                    json={"model": model_name, "active_decode_blocks_threshold": 1.5},
                ) as response:
                    assert (
                        response.status == 400
                    ), f"Expected 400 for invalid active_decode_blocks_threshold, got {response.status}"
                    data = await response.json()
                    logger.info(
                        f"POST /busy_threshold (invalid blocks) response: {data}"
                    )

                # Test 8: active_prefill_tokens_threshold accepts large values (should be valid)
                logger.info(
                    "Testing POST /busy_threshold with large active_prefill_tokens_threshold (valid)"
                )
                async with session.post(
                    busy_threshold_url,
                    json={"model": model_name, "active_prefill_tokens_threshold": 5000},
                ) as response:
                    assert (
                        response.status == 200
                    ), f"Expected 200 for large active_prefill_tokens_threshold, got {response.status}"
                    data = await response.json()
                    assert (
                        data.get("active_prefill_tokens_threshold") == 5000
                    ), f"Expected active_prefill_tokens_threshold=5000: {data}"
                    logger.info(
                        f"POST /busy_threshold (large tokens threshold) response: {data}"
                    )

                # Test 9: Invalid active_prefill_tokens_threshold value (should fail validation for < 0)
                # Note: Returns 422 because -1.0 can't be deserialized into u64 (type validation)
                # vs Test 7 which returns 400 because 1.5 is a valid f64 but fails range validation
                logger.info(
                    "Testing POST /busy_threshold with invalid active_prefill_tokens_threshold (< 0)"
                )
                async with session.post(
                    busy_threshold_url,
                    json={"model": model_name, "active_prefill_tokens_threshold": -1.0},
                ) as response:
                    assert (
                        response.status == 422
                    ), f"Expected 422 for negative active_prefill_tokens_threshold, got {response.status}"
                    data = await response.json()
                    logger.info(
                        f"POST /busy_threshold (invalid tokens) response: {data}"
                    )

                # Test 10: Set active_prefill_tokens_threshold_frac (fraction of max_num_batched_tokens)
                test_frac_threshold = 0.8
                logger.info(
                    f"Testing POST /busy_threshold to set active_prefill_tokens_threshold_frac={test_frac_threshold}"
                )
                async with session.post(
                    busy_threshold_url,
                    json={
                        "model": model_name,
                        "active_prefill_tokens_threshold_frac": test_frac_threshold,
                    },
                ) as response:
                    assert (
                        response.status == 200
                    ), f"POST /busy_threshold (set frac) failed with status {response.status}"
                    data = await response.json()
                    assert (
                        data.get("active_prefill_tokens_threshold_frac")
                        == test_frac_threshold
                    ), f"Expected active_prefill_tokens_threshold_frac={test_frac_threshold}: {data}"
                    logger.info(f"POST /busy_threshold (set frac) response: {data}")

                # Test 11: Verify frac threshold appears in GET /busy_threshold list
                logger.info(
                    "Testing GET /busy_threshold to verify frac threshold in list"
                )
                async with session.get(busy_threshold_url) as response:
                    assert (
                        response.status == 200
                    ), f"GET /busy_threshold failed with status {response.status}"
                    data = await response.json()
                    thresholds = data.get("thresholds", [])
                    model_entry = next(
                        (t for t in thresholds if t["model"] == model_name), None
                    )
                    assert (
                        model_entry is not None
                    ), f"Expected model '{model_name}' in thresholds: {data}"
                    assert (
                        model_entry.get("active_prefill_tokens_threshold_frac")
                        == test_frac_threshold
                    ), f"Expected active_prefill_tokens_threshold_frac={test_frac_threshold}: {data}"
                    logger.info(
                        f"GET /busy_threshold (after set frac) response: {data}"
                    )

                logger.info("All busy_threshold endpoint tests passed!")

        asyncio.run(test_busy_threshold_api())


def _test_disagg_direct_mode(
    prefill_workers,
    decode_workers,
    request,
    frontend_port: int,
    test_payload: dict,
    request_plane: str = "nats",
):
    """E2E test for disaggregated Direct routing mode (simulating GAIE EPP).

    In Direct mode, the router does not select workers itself.
    Worker IDs must be provided via x-dynamo-worker-instance-id and
    x-dynamo-prefill-instance-id
    HTTP headers. The test verifies:
      1. Requests with explicit worker ID headers succeed and return a valid response.
      2. Requests without headers fail (Direct mode rejects unaddressed requests).

    Args:
        prefill_workers: Prefill mocker workers (already started).
        decode_workers: Decode mocker workers (already started).
        request: Pytest request fixture.
        frontend_port: Port for the Direct-mode frontend HTTP server.
        test_payload: Base test payload for /v1/chat/completions.
        request_plane: Transport for request plane ("nats" or "tcp").
    """
    with FrontendRouterProcess(
        request,
        BLOCK_SIZE,
        frontend_port,
        decode_workers.namespace,
        request_plane=request_plane,
        router_mode="direct",
    ):
        frontend_url = f"http://localhost:{frontend_port}"
        chat_url = f"{frontend_url}/v1/chat/completions"
        runtime = get_runtime(request_plane=request_plane)
        prefill_endpoint = runtime.endpoint(
            f"{decode_workers.namespace}.prefill.generate"
        )
        decode_endpoint = runtime.endpoint(
            f"{decode_workers.namespace}.backend.generate"
        )

        async def wait_for_direct_frontend():
            prefill_ids = await poll_for_worker_instances(
                prefill_endpoint,
                prefill_workers.num_workers,
            )
            decode_ids = await poll_for_worker_instances(
                decode_endpoint,
                decode_workers.num_workers,
            )
            headers = {
                "x-dynamo-worker-instance-id": str(decode_ids[0]),
                "x-dynamo-prefill-instance-id": str(prefill_ids[0]),
                "x-dynamo-dp-rank": "0",
                "x-dynamo-prefill-dp-rank": "0",
            }
            await wait_for_frontend_ready(
                frontend_url=frontend_url,
                timeout=120,
                test_payload={**test_payload, "stream": False},
                request_headers=headers,
            )
            return prefill_ids, decode_ids

        prefill_ids, decode_ids = asyncio.run(wait_for_direct_frontend())
        logger.info(f"Discovered prefill workers: {prefill_ids}")
        logger.info(f"Discovered decode workers: {decode_ids}")

        target_prefill = prefill_ids[0]
        target_decode = decode_ids[0]

        async def run_direct_mode_tests():
            # Test 1: Request WITH correct headers should succeed.
            # In direct mode the router is a passthrough — it does not have a
            # KvRouter and does not record worker IDs on the RequestTracker, so
            # the response's nvext will not contain worker_id info.  We only
            # verify that the request is routed successfully (HTTP 200) and
            # produces a valid chat completion response.
            payload = {
                **test_payload,
                "stream": False,
            }
            headers = {
                "x-dynamo-worker-instance-id": str(target_decode),
                "x-dynamo-prefill-instance-id": str(target_prefill),
                "x-dynamo-dp-rank": "0",
                "x-dynamo-prefill-dp-rank": "0",
            }

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    chat_url, json=payload, headers=headers
                ) as response:
                    assert response.status == 200, (
                        "Direct-mode request with headers failed: "
                        f"status={response.status}, body={await response.text()}"
                    )
                    data = await response.json()
                    assert "choices" in data, "Expected 'choices' in response data"
                    assert (
                        len(data["choices"]) > 0
                    ), "Expected at least one choice in response"

                # Test 2: Request WITHOUT headers should fail (Direct mode
                # rejects requests that have no worker ID)
                logger.info(
                    "Sending request without headers (should fail in Direct mode)..."
                )
                no_header_payload = {**test_payload, "stream": False}
                async with session.post(chat_url, json=no_header_payload) as response:
                    assert response.status != 200, (
                        f"Expected non-200 status without routing headers in Direct mode, "
                        f"got {response.status}. Direct mode must reject unaddressed requests."
                    )
                    logger.info(
                        f"Correctly rejected headerless request: status={response.status}"
                    )

        asyncio.run(run_direct_mode_tests())
        logger.info("Direct-mode disagg E2E test passed")


def _test_disagg_per_role_router_modes(
    prefill_workers,
    decode_workers,
    block_size: int,
    request,
    frontend_port: int,
    test_payload: dict,
    store_backend: str = "etcd",
    request_plane: str = "nats",
    router_policy_config: str | None = None,
):
    """Validate that prefill and decode tiers can run different router modes.

    Without ``router_policy_config``, the prefill mockers advertise
    ``RouterConfig(RouterMode.KV)`` in their model deployment cards while the
    decode mockers advertise nothing, so decode inherits the frontend's
    ``--router-mode round-robin``. With it, no worker advertises anything and
    the frontend takes only the policy file, which selects a KV policy for
    prefill and round-robin for decode. Either way, this asserts the two hops
    are genuinely routed on different terms:

    1. Progressive prefix-extending requests converge on ONE prefill worker,
       which only KV routing produces — round-robin would rotate.
    2. Those same requests spread across MORE THAN ONE decode worker, which only
       round-robin produces — KV routing would converge there too.

    Assertion 2 is the one that fails if the per-role override is ignored and
    the whole pipeline silently runs in a single mode.
    """
    num_requests = 4

    with FrontendRouterProcess(
        request,
        block_size,
        frontend_port,
        decode_workers.namespace,
        store_backend,
        request_plane=request_plane,
        router_mode=None if router_policy_config is not None else "round-robin",
        router_policy_config=router_policy_config,
        min_initial_workers=decode_workers.num_workers,
    ):
        frontend_url = f"http://localhost:{frontend_port}"
        chat_url = f"{frontend_url}/v1/chat/completions"

        logger.info(
            "Waiting for prefill and decode workers to register with the frontend..."
        )
        asyncio.run(
            wait_for_frontend_ready(
                frontend_url=frontend_url,
                expected_num_workers=(
                    prefill_workers.num_workers + decode_workers.num_workers
                ),
                timeout=120,
                engine_workers=[prefill_workers, decode_workers],
                store_backend=store_backend,
                request_plane=request_plane,
            )
        )

        async def send_progressive_requests():
            prefill_worker_ids: list[int] = []
            decode_worker_ids: list[int] = []
            base_content = test_payload["messages"][0]["content"]

            async with aiohttp.ClientSession() as session:
                for i in range(num_requests):
                    payload = {
                        **test_payload,
                        "messages": [
                            {
                                "role": "user",
                                "content": " ".join([base_content] * (i + 1)),
                            }
                        ],
                        "nvext": {"extra_fields": ["worker_id"]},
                        "stream": True,
                    }

                    async with session.post(chat_url, json=payload) as response:
                        assert (
                            response.status == 200
                        ), f"Request {i + 1} failed with status {response.status}"

                        prefill_wid = None
                        decode_wid = None
                        body = await response.text()
                        for data in parse_sse_json_chunks(body):
                            worker_id_info = data.get("nvext", {}).get("worker_id", {})
                            if "prefill_worker_id" in worker_id_info:
                                prefill_wid = worker_id_info["prefill_worker_id"]
                            if "decode_worker_id" in worker_id_info:
                                decode_wid = worker_id_info["decode_worker_id"]

                        logger.info(
                            f"Request {i + 1}: prefill_worker_id={prefill_wid}, "
                            f"decode_worker_id={decode_wid}"
                        )
                        if prefill_wid is not None:
                            prefill_worker_ids.append(prefill_wid)
                        if decode_wid is not None:
                            decode_worker_ids.append(decode_wid)

                    await asyncio.sleep(1)

            return prefill_worker_ids, decode_worker_ids

        prefill_ids, decode_ids = asyncio.run(send_progressive_requests())

        logger.info(f"Collected prefill_worker_ids: {prefill_ids}")
        logger.info(f"Collected decode_worker_ids: {decode_ids}")

        assert len(prefill_ids) == num_requests, (
            f"Expected {num_requests} prefill_worker_ids, got {len(prefill_ids)}. "
            f"A prefill hop must have run for every request."
        )
        assert (
            len(decode_ids) == num_requests
        ), f"Expected {num_requests} decode_worker_ids, got {len(decode_ids)}."

        # The prefill tier is KV-routed, so prefix reuse must concentrate it.
        # As in the all-KV disagg test, the TCP request plane can show a
        # transient on the first request before the initial "stored" KV events
        # are ingested, so only requests 2..N are required to converge there.
        converged = prefill_ids[1:] if request_plane == "tcp" else prefill_ids
        assert len(set(converged)) == 1, (
            f"Prefill is KV-routed, so prefix-extending requests must "
            f"converge on one prefill worker; got {set(converged)}. "
            f"Full list: {prefill_ids}"
        )

        # The decode tier is round-robin, so it must NOT converge. If the
        # prefill tier's policy had leaked into the decode router, these would
        # collapse to one.
        assert len(set(decode_ids)) > 1, (
            f"Decode is round-robin, so requests must spread across "
            f"workers; all {num_requests} landed on {set(decode_ids)}. "
            f"This means the per-role router config did not take effect."
        )
        if router_policy_config is not None:
            # Without the file's `decode: round-robin`, decode runs the default
            # KV selector, which breaks ties at random and repeats a worker.
            repeats = [a for a, b in zip(decode_ids, decode_ids[1:]) if a == b]
            assert not repeats, (
                f"Decode is round-robin, so consecutive requests must land on "
                f"different workers; got {decode_ids}."
            )

        assert prefill_ids[0] not in set(decode_ids), (
            f"Prefill worker {prefill_ids[0]} should not appear in the decode "
            f"worker set {set(decode_ids)}."
        )

        logger.info(
            "Verified per-role router modes: prefill converged on "
            f"{set(converged)} (KV) while decode spread across "
            f"{set(decode_ids)} (round-robin)"
        )


def _test_disagg_per_role_session_affinity(
    prefill_workers,
    decode_workers,
    block_size: int,
    request,
    frontend_port: int,
    test_payload: dict,
    store_backend: str = "etcd",
    request_plane: str = "nats",
):
    """Validate that session affinity is configured per hop, not per deployment.

    The prefill workers advertise a session-affinity TTL; the decode workers
    advertise the same router mode without one. Both hops then run round-robin,
    so the only thing that can pin a session is its own affinity setting:

    1. Repeated requests carrying one session id stay on ONE prefill worker,
       because that hop has affinity.
    2. The same requests spread across MULTIPLE decode workers, because that hop
       does not -- round-robin rotates.

    Assertion 2 is the one that fails if the two hops share a TTL: decode would
    pin alongside prefill.

    This covers configurability, not expiry. Proving a TTL elapses would mean
    sleeping past it and asserting a rebind, which is timing-dependent and can
    re-select the same worker.
    """
    num_requests = 4

    with FrontendRouterProcess(
        request,
        block_size,
        frontend_port,
        decode_workers.namespace,
        store_backend,
        request_plane=request_plane,
        router_mode="round-robin",
        min_initial_workers=decode_workers.num_workers,
    ):
        frontend_url = f"http://localhost:{frontend_port}"
        chat_url = f"{frontend_url}/v1/chat/completions"

        asyncio.run(
            wait_for_frontend_ready(
                frontend_url=frontend_url,
                expected_num_workers=(
                    prefill_workers.num_workers + decode_workers.num_workers
                ),
                timeout=120,
                engine_workers=[prefill_workers, decode_workers],
                store_backend=store_backend,
                request_plane=request_plane,
            )
        )

        session_headers = {"x-dynamo-session-id": f"per-role-ttl-{uuid.uuid4()}"}
        content = test_payload["messages"][0]["content"]

        async def send_session_requests():
            prefill_ids: list[int] = []
            decode_ids: list[int] = []
            async with aiohttp.ClientSession() as session:
                for i in range(num_requests):
                    payload = {
                        **test_payload,
                        "messages": [{"role": "user", "content": content}],
                        "nvext": {"extra_fields": ["worker_id"]},
                        "stream": True,
                        "max_tokens": 1,
                    }
                    async with session.post(
                        chat_url, json=payload, headers=session_headers
                    ) as response:
                        assert (
                            response.status == 200
                        ), f"Request {i + 1} failed with status {response.status}"
                        # worker_id repeats across chunks of one stream; record
                        # it once per request so the counts match the requests.
                        prefill_wid = None
                        decode_wid = None
                        body = await response.text()
                        for data in parse_sse_json_chunks(body):
                            worker_id_info = data.get("nvext", {}).get("worker_id", {})
                            if "prefill_worker_id" in worker_id_info:
                                prefill_wid = worker_id_info["prefill_worker_id"]
                            if "decode_worker_id" in worker_id_info:
                                decode_wid = worker_id_info["decode_worker_id"]
                        if prefill_wid is not None:
                            prefill_ids.append(prefill_wid)
                        if decode_wid is not None:
                            decode_ids.append(decode_wid)
                    await asyncio.sleep(0.5)
            return prefill_ids, decode_ids

        prefill_ids, decode_ids = asyncio.run(send_session_requests())
        logger.info(f"Session-pinned prefill_worker_ids: {prefill_ids}")
        logger.info(f"Session-pinned decode_worker_ids: {decode_ids}")

        assert (
            len(prefill_ids) == num_requests
        ), f"Expected {num_requests} prefill_worker_ids, got {len(prefill_ids)}."
        assert (
            len(decode_ids) == num_requests
        ), f"Expected {num_requests} decode_worker_ids, got {len(decode_ids)}."

        assert len(set(prefill_ids)) == 1, (
            f"Prefill advertised a session-affinity TTL, so one session must stay "
            f"pinned to one prefill worker; got {set(prefill_ids)}. Full: {prefill_ids}"
        )
        assert len(set(decode_ids)) > 1, (
            f"Decode advertised no session-affinity TTL, so the same session must "
            f"not be pinned there; all {num_requests} requests landed on "
            f"{set(decode_ids)}. That means the hops are sharing one TTL."
        )

        logger.info(
            "Verified per-hop session affinity: prefill pinned to "
            f"{set(prefill_ids)} (TTL advertised) while decode spread across "
            f"{set(decode_ids)} (no TTL)"
        )
