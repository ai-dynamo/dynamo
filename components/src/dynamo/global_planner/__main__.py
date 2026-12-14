# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
GlobalPlanner - Centralized Scaling Execution Service

Entry point for the GlobalPlanner component.

Usage:
    DYN_NAMESPACE=global-infra python -m dynamo.global_planner

From a config file:
    DYN_NAMESPACE=global-infra python -m dynamo.global_planner \\
        --config /etc/global-planner/config.yaml
"""

import asyncio
import logging
import os
import signal
from typing import Any

from pydantic import BaseModel

from dynamo.global_planner.argparse_config import (
    create_global_planner_parser,
    resolve_config,
)
from dynamo.global_planner.config import GlobalPlannerConfig
from dynamo.global_planner.managed_controller import ManagedAllocationController
from dynamo.global_planner.managed_handler import ManagedRequestHandler
from dynamo.global_planner.managed_kubernetes import ManagedKubernetesCapacity
from dynamo.global_planner.scale_handler import ScaleRequestHandler
from dynamo.runtime import DistributedRuntime, dynamo_worker
from dynamo.runtime.logging import configure_dynamo_logging

configure_dynamo_logging()
logger = logging.getLogger(__name__)

# How long the endpoints get to drain after a stop signal; well inside the
# 60 s termination grace period of an operator-created pod.
_SERVE_STOP_TIMEOUT_S = 10.0


class HealthCheckRequest(BaseModel):
    """Request type for health check endpoint"""

    text: str = "ping"


@dynamo_worker()
async def main(runtime: DistributedRuntime, config: GlobalPlannerConfig):
    """Initialize and run GlobalPlanner.

    The GlobalPlanner is a centralized scaling service that:
    1. Listens for scale requests from Planners
    2. Validates caller authorization (optional)
    3. Executes scaling via Kubernetes API
    4. Returns success/failure status

    Args:
        runtime: Dynamo runtime instance
        config: Validated GlobalPlanner configuration
    """
    # Get Dynamo namespace from environment variable
    namespace = os.environ.get("DYN_NAMESPACE")
    if not namespace:
        raise ValueError(
            "DYN_NAMESPACE environment variable is required but not set. "
            "Please set DYN_NAMESPACE to specify the Dynamo namespace for GlobalPlanner."
        )

    logger.info("=" * 60)
    logger.info("Starting GlobalPlanner")
    logger.info("=" * 60)
    logger.info(f"Namespace: {namespace}")
    config.log_summary()
    logger.info("=" * 60)

    # Get K8s namespace (where GlobalPlanner pod is running)
    k8s_namespace = os.environ.get("POD_NAMESPACE", "default")
    logger.info(f"Running in Kubernetes namespace: {k8s_namespace}")

    # Create the scale request handler: managed allocation is opt-in.
    managed = config.managed_allocation
    controller: ManagedAllocationController | None = None
    handler: ManagedRequestHandler | ScaleRequestHandler
    if managed is not None:
        controller = ManagedAllocationController(
            managed.policy,
            ManagedKubernetesCapacity(managed.policy, k8s_namespace),
            poll_interval_seconds=managed.poll_interval_seconds,
            operation_timeout_seconds=managed.operation_timeout_seconds,
        )
        handler = managed_handler = ManagedRequestHandler(managed, controller)
        authorized_namespaces: list[str] | str = list(
            managed.caller_namespaces.values()
        )
    else:
        authorized_namespaces = config.managed_namespaces or "all"
        handler = ScaleRequestHandler(
            runtime=runtime,
            managed_namespaces=config.managed_namespaces,
            k8s_namespace=k8s_namespace,
            no_operation=config.no_operation,
            max_total_gpus=config.max_total_gpus,
            min_total_gpus=config.min_total_gpus,
            intent_cache_ttl_seconds=config.intent_cache_ttl_seconds,
            priority_config=config.priority,
            gpu_cost_config=config.gpu_cost,
        )

    logger.info("Serving endpoints...")
    scale_endpoint = runtime.endpoint(f"{namespace}.GlobalPlanner.scale_request")
    health_endpoint = runtime.endpoint(f"{namespace}.GlobalPlanner.health")

    async def health_check(request: HealthCheckRequest):
        """Health check endpoint for monitoring"""
        yield {
            "status": "healthy",
            "component": "GlobalPlanner",
            "namespace": namespace,
            "managed_namespaces": authorized_namespaces,
            "allocation_phase": controller.phase.value if controller else "legacy",
            "allocation_reason": controller.reason if controller else None,
        }

    logger.info("  ✓ scale_request - Receives scaling requests from Planners")
    logger.info("  ✓ health - Health check endpoint")
    if controller is not None:
        logger.info("  ✓ allocation_status - Managed allocation status")
    logger.info("=" * 60)
    logger.info("GlobalPlanner is ready and waiting for scale requests")
    logger.info("=" * 60)

    # serve_endpoint is a long-running task — it only returns on shutdown.
    # Awaiting them sequentially would block on scale_request forever and
    # never register the health endpoint, so system_health would never flip
    # to Ready and the operator-injected HTTP probes on :system/live and
    # :system/health would 503 indefinitely. Run concurrently via
    # asyncio.gather; pattern matches components/src/dynamo/planner/__main__.py.
    #
    # Passing health_check_payload to the health endpoint registers it as a
    # health-check target so system_health flips to Ready once the endpoint
    # is live. The payload shape matches HealthCheckRequest so if canary
    # probing is ever enabled it can deserialize cleanly.
    operations = [
        scale_endpoint.serve_endpoint(handler.scale_request),
        health_endpoint.serve_endpoint(
            health_check,
            health_check_payload={"text": "health"},
        ),
    ]
    if controller is not None:
        status_endpoint = runtime.endpoint(
            f"{namespace}.GlobalPlanner.allocation_status"
        )
        operations.extend(
            [
                status_endpoint.serve_endpoint(managed_handler.allocation_status),
                controller.run(),
            ]
        )
    # Cancel the remaining operations when any one fails, so a stopped
    # controller never leaves endpoints accepting demand it cannot serve.
    tasks = [asyncio.ensure_future(operation) for operation in operations]
    # controller.run() is the last operation; the rest serve endpoints.
    controller_task = tasks[-1] if controller is not None else None
    serve_tasks = [task for task in tasks if task is not controller_task]

    # Nothing else in the process handles SIGTERM, and as container PID 1 a
    # signal without a handler is dropped, so the pod would run until SIGKILL.
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    installed: list[signal.Signals] = []

    def on_signal(sig: signal.Signals) -> None:
        if stop.is_set():
            return  # a second signal must not interrupt the shutdown
        logger.info("%s received; stopping GlobalPlanner", sig.name)
        stop.set()
        # Cancel here, not after main wakes: a controller wakeup that is
        # already queued would otherwise start a new scaling operation.
        if controller_task is not None:
            controller_task.cancel()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, on_signal, sig)
            installed.append(sig)
        except (NotImplementedError, RuntimeError, ValueError) as exc:
            # No signal handlers on this platform or off the main thread.
            logger.warning(
                "Cannot install a GlobalPlanner %s handler: %s", sig.name, exc
            )

    operations_done = asyncio.gather(*tasks)
    stop_requested = asyncio.ensure_future(stop.wait())
    waiters: set[asyncio.Future[Any]] = {operations_done, stop_requested}
    try:
        await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        # The signal cancels the controller, which also ends operations_done.
        if not stop.is_set():
            await operations_done
            return
        # Let the controller stop before the endpoints; an in-flight
        # Kubernetes call is bounded by its HTTP timeout.
        if controller_task is not None:
            await asyncio.wait([controller_task])
        runtime.shutdown()
        _, pending = await asyncio.wait(serve_tasks, timeout=_SERVE_STOP_TIMEOUT_S)
        if pending:
            logger.warning(
                "GlobalPlanner endpoints did not stop within %.0f s; cancelling",
                _SERVE_STOP_TIMEOUT_S,
            )
        # A failure during the stop must still fail the process.
        for task in tasks:
            if task.done() and not task.cancelled():
                error = task.exception()
                if error is not None:
                    raise error
        logger.info("GlobalPlanner stopped")
    finally:
        stop_requested.cancel()
        operations_done.cancel()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # After a signal, cancelling the controller ends the gather with
        # CancelledError; mark it retrieved so asyncio does not log it.
        if operations_done.done() and not operations_done.cancelled():
            operations_done.exception()
        for sig in installed:
            loop.remove_signal_handler(sig)


if __name__ == "__main__":
    parser = create_global_planner_parser()
    asyncio.run(main(resolve_config(parser.parse_args())))
