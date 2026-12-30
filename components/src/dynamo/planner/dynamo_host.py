# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamo's ``PlannerHost``: OTLP metrics export and live retune on Kubernetes."""

from __future__ import annotations

import asyncio
import importlib
import logging
import threading
from collections.abc import Callable
from typing import Any, Optional

from prometheus_client import REGISTRY

from dynamo.common.utils.prometheus import get_prometheus_typed
from dynamo.planner.connectors.kubernetes import KubernetesConnector
from dynamo.planner.core.base import NativePlannerBase
from dynamo.planner.core.host import LiveRetuneHandle, RetuneCleanupHandle
from dynamo.planner.monitoring.planner_metrics import PREFIX as PLANNER_METRICS_PREFIX
from dynamo.planner.retune.live.contracts import KubeError, KubeNotFound
from dynamo.planner.retune.live.kube import KubernetesRetuneKube
from dynamo.planner.retune.live.state import find_retune_leases
from dynamo.runtime import DistributedRuntime

logger = logging.getLogger(__name__)

# The background check for a removed live retune reads two Leases, then,
# only if one exists, the DGD; each Kubernetes call is bounded by this.
_LEGACY_RETUNE_CALL_TIMEOUT_SECONDS = 10.0
# The check runs once per start; a transient API error is retried once after
# this long (403 and 404 are not).
_LEGACY_RETUNE_RETRY_SECONDS = 15.0


def _live_retune_bootstrap() -> Any:
    """The live retune stack, loaded only by a planner that runs it.

    It pulls in the DGDR sweep executor and the replay stack behind it;
    a planner with retune config loads it at startup, one without only
    when a removed live retune left its Leases behind.
    """

    return importlib.import_module("dynamo.planner.retune.live.bootstrap")


def _kubernetes_connector(planner: NativePlannerBase) -> Optional[KubernetesConnector]:
    # Only some environments have a deployment controller.
    controller = getattr(planner.environment, "controller", None)
    return controller if isinstance(controller, KubernetesConnector) else None


class DynamoPlannerHost:
    def __init__(self, runtime: Optional[DistributedRuntime]) -> None:
        self._runtime = runtime

    def export_metrics(self, namespace: str) -> Callable[[], None]:
        """Add the dynamo_planner_* families to the runtime's OTLP export.

        The planner's own port keeps serving them for scrapers, so they are not
        added to the runtime's /metrics as well.
        """

        if self._runtime is None:
            return lambda: None
        # The binding has no unregister, so detach is a flag the callback
        # reads. The callback holds the flag, not the planner.
        exported = threading.Event()
        exported.set()

        def collect_typed() -> list:
            if not exported.is_set():
                return []
            # The planner collectors share the global registry with the
            # python_* and process_* defaults; export only the planner's.
            return get_prometheus_typed(
                REGISTRY, metric_prefix_filters=[f"{PLANNER_METRICS_PREFIX}_"]
            )

        # Reserved, never served: like Triton's {namespace}.{server_id}._metrics.
        metrics_endpoint = self._runtime.endpoint(f"{namespace}.Planner._metrics")
        metrics_endpoint.metrics.register_prometheus_typed_callback(collect_typed)
        return exported.clear

    async def build_live_retune(self, planner: NativePlannerBase) -> LiveRetuneHandle:
        return await _live_retune_bootstrap().build_live_retune(planner)

    def supports_live_retune(self, planner: NativePlannerBase) -> bool:
        return _kubernetes_connector(planner) is not None

    async def find_removed_live_retune(
        self, planner: NativePlannerBase
    ) -> Optional[RetuneCleanupHandle]:
        """The clean-up of a live retune whose config was removed.

        Reads the DGD's two retune Leases; only when one exists does it load
        the live retune stack, which rolls back the routers that retune
        deployed and then deletes its Requests and Leases. Without Lease RBAC
        (the default chart) the read answers 403, logged at debug. Any other
        API error but a 404 is retried once.
        """

        connector = _kubernetes_connector(planner)
        if connector is None:
            return None
        kube = KubernetesRetuneKube.from_kube_api(connector.kube_api)
        for retry in (True, False):
            try:
                return await self._find_legacy_retune(
                    planner, kube, connector.parent_dgd_name
                )
            except KubeError as error:
                # ``status`` is set by the Kubernetes client wrapper only.
                if getattr(error, "status", None) == 403:
                    logger.debug("Live retune legacy clean-up check skipped: %s", error)
                    return None
                if not retry or isinstance(error, KubeNotFound):
                    logger.info("Live retune legacy clean-up skipped: %s", error)
                    return None
                logger.info(
                    "Live retune legacy clean-up check failed; retrying in %.0f s: %s",
                    _LEGACY_RETUNE_RETRY_SECONDS,
                    error,
                )
                await asyncio.sleep(_LEGACY_RETUNE_RETRY_SECONDS)
        return None

    async def _find_legacy_retune(
        self, planner: NativePlannerBase, kube: KubernetesRetuneKube, dgd_name: str
    ) -> Optional[RetuneCleanupHandle]:
        """The clean-up of a removed live retune; ``None`` without its Leases."""

        leases = await asyncio.to_thread(
            find_retune_leases,
            kube,
            dgd_name,
            timeout_s=_LEGACY_RETUNE_CALL_TIMEOUT_SECONDS,
        )
        if not leases:
            return None
        # The clean-up takes the leadership Lease: stop cleanly on SIGTERM.
        planner.retune_lease_found.set()
        return await _live_retune_bootstrap().build_legacy_cleanup(
            planner, kube, timeout_s=_LEGACY_RETUNE_CALL_TIMEOUT_SECONDS
        )
