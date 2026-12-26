# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kubernetes backend for the GlobalPlanner capacity control loop.

:class:`KubernetesCapacityManager` is the concrete
:class:`~dynamo.global_planner.capacity_manager.CapacityManager` — the only place
in the control loop that touches Kubernetes. A ``participant_id`` is
``"{namespace}/{deployment_name}"``.

Pool state is read from the v1beta1 DGD component model (``spec.components[]``):
a component's planner pool is its explicit ``prefill``/``decode`` type, or — for
a generic ``worker`` — the role hinted by its Planner's
``TargetReplica.component_name`` (remembered via :meth:`remember_roles`).
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

from kubernetes.client import ApiException
from urllib3.exceptions import HTTPError

from dynamo.global_planner.capacity_manager import (
    CapacityManager,
    PoolSnapshot,
    PoolSpec,
)
from dynamo.global_planner.gpu_cost import GpuCostResolver
from dynamo.planner import KubernetesConnector, TargetReplica
from dynamo.planner.connectors.clients.kubernetes_api import KubernetesAPI
from dynamo.planner.errors import DynamoGraphDeploymentNotFoundError
from dynamo.planner.monitoring.dgd_services import (
    V1BETA1_GENERIC_WORKER_COMPONENT_TYPE,
    Service,
    get_component_type,
    get_components_by_name,
    get_planner_component_role,
)

logger = logging.getLogger(__name__)

# (connect, read) seconds for each Kubernetes read in the capacity-release wait.
_HTTP_TIMEOUT = (3, 10)
# The last read before the deadline still gets this long to finish.
_MIN_READ_WAIT_S = 1.0
# Read failures that the capacity-release wait retries until its deadline.
_RETRYABLE_READ_ERRORS = (
    ApiException,
    DynamoGraphDeploymentNotFoundError,
    HTTPError,
    OSError,
    TimeoutError,
)


class KubernetesCapacityManager(CapacityManager):
    """Observe / scale capacity via ``KubernetesConnector`` per deployment.

    A ``participant_id`` is ``"{namespace}/{deployment_name}"``. One
    ``KubernetesConnector`` is cached per participant.
    """

    def __init__(
        self,
        namespace: str,
        gpu_cost: Optional[GpuCostResolver] = None,
        capacity_release_poll_interval_s: float = 2.0,
    ):
        self.namespace = namespace
        self.capacity_release_poll_interval_s = capacity_release_poll_interval_s
        # Declared GPU costs for pools whose DGD requests no GPUs. Defaulting to
        # an empty resolver preserves the previous behavior exactly: an
        # unpriced pool still fails the read.
        self._gpu_cost = gpu_cost or GpuCostResolver()
        # participant_id -> KubernetesConnector
        self.connectors: dict[str, KubernetesConnector] = {}
        # participant_id -> {component_name: planner_role}. Generic ``worker``
        # components need the role supplied by their Planner's TargetReplica;
        # specialized prefill/decode components do not need a hint.
        self._component_roles: dict[str, dict[str, str]] = {}
        # Participants whose Pod list returned 403; warn once until it succeeds.
        self._pod_list_forbidden: set[str] = set()
        # participant_id -> {component_name: (gpus_per_replica, node_count)} from
        # the last successful read, so a deleted DGD's Pods can still be priced.
        self._last_gpu_shapes: dict[str, dict[str, tuple[int, int]]] = {}
        # Participants whose DGD returned 404; warn once until it is back.
        self._missing: set[str] = set()

    # ------------------------------------------------------------------ #
    # Discovery / registration                                           #
    # ------------------------------------------------------------------ #

    def _managed_deployment_names(
        self, managed_deployments: Optional[set[str]]
    ) -> Optional[set[str]]:
        """Derive the deployment names this GlobalPlanner manages.

        Returns a set of deployment names in explicit mode, or ``None`` in
        implicit mode. The operator convention is
        ``DYN_NAMESPACE = "{namespace}-{deployment_name}"``, so the deployment
        name is the managed identity with the namespace prefix stripped.
        """
        if managed_deployments is None:
            return None

        prefix = f"{self.namespace}-"
        names = set()
        for deployment in managed_deployments:
            if deployment.startswith(prefix):
                names.add(deployment[len(prefix) :])
            else:
                logger.warning(
                    f"Managed deployment '{deployment}' does not start with "
                    f"expected prefix '{prefix}'; cannot derive deployment name"
                )
        return names

    def discover(self, managed_deployments: Optional[set[str]]) -> list[str]:
        """Pre-populate connectors for deployments managed by this GlobalPlanner.

        Ensures the GPU budget accounts for deployments that already exist at
        startup, even if they haven't sent a scale request yet. In explicit mode
        (``managed_deployments`` set) only matching deployments are discovered; in
        implicit mode (``None``) all deployments in the namespace are discovered.
        """
        managed_deployment_names = self._managed_deployment_names(managed_deployments)
        try:
            kube_api = KubernetesAPI(self.namespace)
            dgds = kube_api.list_graph_deployments()
            discovered: list[str] = []
            for dgd in dgds:
                name = dgd.get("metadata", {}).get("name", "")
                if not name:
                    continue
                # In explicit mode, skip deployments not in the managed set.
                if (
                    managed_deployment_names is not None
                    and name not in managed_deployment_names
                ):
                    continue
                participant_id = f"{self.namespace}/{name}"
                if participant_id not in self.connectors:
                    connector = KubernetesConnector(
                        dynamo_namespace="discovered",
                        k8s_namespace=self.namespace,
                        parent_dgd_name=name,
                        raise_not_ready=True,
                    )
                    self.connectors[participant_id] = connector
                discovered.append(name)
            logger.info(
                f"Discovered {len(discovered)} existing deployments: {discovered}"
            )
            return discovered
        except Exception as e:
            logger.warning(f"Failed to discover existing deployments: {e}")
            return []

    def ensure_participant(
        self,
        participant_id: str,
        caller_name: str,
        namespace: str,
        deployment_name: str,
    ) -> None:
        if participant_id not in self.connectors:
            connector = KubernetesConnector(
                dynamo_namespace=caller_name,
                k8s_namespace=namespace,
                parent_dgd_name=deployment_name,
                raise_not_ready=True,
            )
            self.connectors[participant_id] = connector
            logger.debug(f"Created new connector for {participant_id}")
        else:
            logger.debug(f"Reusing cached connector for {participant_id}")

    def participant_exists(self, participant_id: str) -> bool:
        return participant_id in self.connectors

    def remember_roles(self, participant_id: str, targets: list[TargetReplica]) -> None:
        """Remember each target's ``component_name -> planner role`` hint so a
        later ``observe`` can map generic ``worker`` components to prefill/decode.
        """
        role_hints = self._component_roles.setdefault(participant_id, {})
        for target in targets:
            if target.component_name:
                role_hints[target.component_name] = target.sub_component_type.value

    # ------------------------------------------------------------------ #
    # Observe                                                            #
    # ------------------------------------------------------------------ #

    def _resolve_gpu_per_replica(
        self,
        participant_id: str,
        cost_key: str,
        deployment: dict,
        service: Service,
    ) -> int:
        """Use the current operator GPU shape, or a declared cost when it is zero.

        A missing or stale operator shape remains an error so a declaration
        cannot hide an unreadable GPU allocation.
        """
        observed = self._gpu_per_replica(deployment, service)
        if observed != 0:
            return observed
        declared = self._gpu_cost.resolve(participant_id, cost_key)
        return declared if declared is not None else observed

    def observe(self, require_complete: bool = False) -> PoolSnapshot:
        """Read current pool state for every known deployment.

        When ``require_complete`` is true, any unreadable deployment fails the
        whole snapshot so budget enforcement cannot under-count cluster usage.
        A deployment that no longer exists is left out instead: it has no
        replicas, and failing would block every other deployment for good. Its
        connector stays, so a deployment recreated under the same name counts
        again on the next read.

        Snapshots ``self.connectors`` up-front via ``list(...)``: this runs on a
        worker thread (the orchestrator calls it via ``asyncio.to_thread``), and
        a concurrent first-time request for another deployment can insert into
        the dict before it blocks on the scale lock. Without the snapshot, that
        insertion races iteration.
        """
        all_pools: PoolSnapshot = {}
        for key, connector in list(self.connectors.items()):
            try:
                all_pools[key] = self._read_pools(
                    key, connector, self._component_roles.get(key)
                )
                self._missing.discard(key)
            except DynamoGraphDeploymentNotFoundError:
                if key not in self._missing:
                    self._missing.add(key)
                    logger.warning(
                        "Deployment %s does not exist; leaving it out of the "
                        "GPU budget",
                        key,
                    )
            except Exception as e:
                if require_complete:
                    raise RuntimeError(
                        f"Failed to read deployment for {key}: {e}"
                    ) from e
                logger.warning(f"Failed to read deployment for {key}: {e}")
                all_pools[key] = {}
        return all_pools

    def _component_role(
        self,
        component_name: str,
        component: dict,
        role_hints: dict[str, str],
    ) -> str:
        """Resolve a component's planner pool role.

        An explicit ``prefill``/``decode`` type wins; otherwise a generic or
        untyped worker takes the remembered role hint (if any); else ``""``.
        """
        explicit_role = get_planner_component_role(component)
        if explicit_role:
            return explicit_role
        if get_component_type(component) in (
            "",
            V1BETA1_GENERIC_WORKER_COMPONENT_TYPE,
        ):
            return role_hints.get(component_name, "")
        return ""

    @staticmethod
    def _gpu_per_replica(deployment: dict, service: Service) -> int:
        """Return the operator-projected unique GPU cost of one replica."""
        return service.get_gpu_shape(deployment).gpus_per_replica

    @staticmethod
    def _node_count(component: dict) -> int:
        return (component.get("multinode") or {}).get("nodeCount", 1)

    @staticmethod
    def _record_pool_component(
        components_by_pool: dict[str, str],
        pool_key: str,
        component_name: str,
        deployment_name: str,
    ) -> None:
        """Guard against two components resolving to the same planner pool."""
        previous_component = components_by_pool.get(pool_key)
        if previous_component is not None:
            raise ValueError(
                f"Deployment {deployment_name!r} components {previous_component!r} "
                f"and {component_name!r} both resolve to planner pool {pool_key!r}"
            )
        components_by_pool[pool_key] = component_name

    def _read_pools(
        self,
        participant_id: str,
        connector: KubernetesConnector,
        role_hints: Optional[dict[str, str]] = None,
    ) -> dict[str, PoolSpec]:
        """Read the current pool state for one deployment (v1beta1 components).

        An unmapped generic worker is keyed by component name so it still
        contributes to the total; once its Planner sends a request, the
        component-name hint replaces that key with its prefill/decode role.
        """
        deployment = connector.kube_api.get_graph_deployment(connector.parent_dgd_name)
        pools: dict[str, PoolSpec] = {}
        components_by_pool: dict[str, str] = {}
        gpu_shapes: dict[str, tuple[int, int]] = {}
        role_hints = role_hints or {}
        for component_name, component in get_components_by_name(deployment).items():
            pool_key = self._component_role(component_name, component, role_hints)
            component_type = get_component_type(component)
            service = Service(name=component_name, service=component)
            gpu_per_replica = None
            if not pool_key and component_type == "":
                gpu_per_replica = self._gpu_per_replica(deployment, service)
                if gpu_per_replica == 0:
                    continue
                pool_key = component_name
            elif (
                not pool_key and component_type == V1BETA1_GENERIC_WORKER_COMPONENT_TYPE
            ):
                pool_key = component_name
            if not pool_key:
                continue
            cost_key = (
                component_name
                if component_type in ("", V1BETA1_GENERIC_WORKER_COMPONENT_TYPE)
                else pool_key
            )
            self._record_pool_component(
                components_by_pool,
                pool_key,
                component_name,
                connector.parent_dgd_name,
            )
            if gpu_per_replica is None:
                gpu_per_replica = self._resolve_gpu_per_replica(
                    participant_id, cost_key, deployment, service
                )
            if (
                gpu_per_replica == 0
                and self._gpu_cost.resolve(participant_id, cost_key) is None
            ):
                raise ValueError(
                    f"Planner pool component {component_name!r} has an observed zero-GPU shape"
                )
            pools[pool_key] = PoolSpec(
                sub_type=pool_key,
                component_name=component_name,
                current_replicas=service.number_replicas(),
                gpu_per_replica=gpu_per_replica,
            )
            if gpu_per_replica > 0:
                gpu_shapes[component_name] = (
                    gpu_per_replica,
                    self._node_count(component),
                )
        self._last_gpu_shapes[participant_id] = gpu_shapes
        return pools

    # ------------------------------------------------------------------ #
    # Scale                                                              #
    # ------------------------------------------------------------------ #

    async def scale(
        self,
        participant_id: str,
        targets: list[TargetReplica],
        blocking: bool,
    ) -> None:
        """Apply desired replica targets to one participant.

        Raises ``DynamoGraphDeploymentNotReadyError`` when the participant is not
        in a state that can accept scaling; the orchestrator maps that to a soft
        rejection.
        """
        connector = self.connectors[participant_id]
        await connector.set_component_replicas(targets, blocking=blocking)

    async def wait_for_capacity_release(
        self, pools: PoolSnapshot, max_held_gpus: int, timeout_s: float
    ) -> bool:
        """Poll until the GPUs held by ``pools`` and by deleted deployments are
        at most ``max_held_gpus``.

        A scaled-down Pod keeps its GPUs through its termination grace period,
        and the DGD ``Ready`` condition can be true during that time, so only
        the Pod list shows when the GPUs are free. Kubernetes read failures and
        reads still running at the deadline count as not released, so the caller
        fails closed after ``timeout_s``. Other exceptions propagate.
        """
        started = time.monotonic()
        deadline = started + timeout_s
        waiting = False
        while True:
            try:
                held = await asyncio.wait_for(
                    asyncio.to_thread(self._held_gpus, pools),
                    timeout=max(deadline - time.monotonic(), _MIN_READ_WAIT_S),
                )
                detail = f"{held} GPUs held, at most {max_held_gpus} allowed"
            except _RETRYABLE_READ_ERRORS as e:
                held = None
                detail = f"capacity read failed: {e}"
            if held is not None and held <= max_held_gpus:
                if waiting:
                    logger.info(
                        "Scale-down capacity released after %.1fs: %s",
                        time.monotonic() - started,
                        detail,
                    )
                return True
            if time.monotonic() >= deadline:
                logger.warning(
                    "Scale-down capacity still held after %.1fs: %s",
                    timeout_s,
                    detail,
                )
                return False
            if not waiting:
                logger.info(
                    "Waiting up to %.1fs for scale-down capacity release "
                    "before scale-up: %s",
                    timeout_s,
                    detail,
                )
                waiting = True
            await asyncio.sleep(self.capacity_release_poll_interval_s)

    def _held_gpus(self, pools: PoolSnapshot) -> int:
        """Count the GPUs held by ``pools`` and by deleted deployments.

        A pool holds ``max(live replicas, current_replicas) * gpu_per_replica``:
        terminating Pods still hold their GPUs until they exit. A Pod is live
        until it reaches phase ``Succeeded`` or ``Failed``. A replica of a
        multinode component has one Pod per node.
        """
        total = self._deleted_held_gpus()
        for participant_id, participant_pools in pools.items():
            gpu_pools = [
                spec for spec in participant_pools.values() if spec.gpu_per_replica > 0
            ]
            total += sum(s.current_replicas * s.gpu_per_replica for s in gpu_pools)
            connector = self.connectors.get(participant_id)
            if connector is None or not gpu_pools:
                continue
            dgd_name = connector.parent_dgd_name
            live_pods_by_component = self._live_pods(participant_id, connector)
            if live_pods_by_component is None:
                continue
            components = None
            for spec in gpu_pools:
                live_pods = live_pods_by_component.get(spec.component_name, 0)
                if live_pods <= spec.current_replicas:
                    continue
                if components is None:
                    components = get_components_by_name(
                        connector.kube_api.get_graph_deployment(
                            dgd_name, request_timeout=_HTTP_TIMEOUT
                        )
                    )
                component = components.get(spec.component_name, {})
                live_replicas = -(-live_pods // self._node_count(component))
                total += (
                    max(live_replicas - spec.current_replicas, 0) * spec.gpu_per_replica
                )
        return total

    def _deleted_held_gpus(self) -> int:
        """Count the GPUs held by Pods that outlive their deleted deployment.

        Pods are priced with the last GPU shape read before the deletion. If
        there was no such read, live Pods raise, so the release wait goes on
        until they exit instead of counting them as zero.
        """
        total = 0
        for participant_id in list(self._missing):
            connector = self.connectors[participant_id]
            live_pods = self._live_pods(participant_id, connector)
            if not live_pods or not any(live_pods.values()):
                continue
            gpu_shapes = self._last_gpu_shapes.get(participant_id)
            if gpu_shapes is None:
                raise DynamoGraphDeploymentNotFoundError(
                    connector.parent_dgd_name, participant_id.split("/", 1)[0]
                )
            for component_name, (gpus_per_replica, node_count) in gpu_shapes.items():
                live_replicas = -(-live_pods.get(component_name, 0) // node_count)
                total += live_replicas * gpus_per_replica
        return total

    def _live_pods(
        self, participant_id: str, connector: KubernetesConnector
    ) -> Optional[dict[str, int]]:
        """Count one deployment's live Pods by component, terminating included.

        Returns ``None`` when the Global Planner may not list Pods.
        """
        try:
            pods = connector.kube_api.list_pods_for_graph(
                connector.parent_dgd_name, request_timeout=_HTTP_TIMEOUT
            )
        except ApiException as exc:
            if exc.status != 403:
                raise
            if participant_id not in self._pod_list_forbidden:
                self._pod_list_forbidden.add(participant_id)
                logger.warning(
                    "Pod list forbidden for %s; scale-ups count only its "
                    "replica targets, not its terminating Pods, until "
                    "pods/list is granted",
                    participant_id,
                )
            return None
        self._pod_list_forbidden.discard(participant_id)
        pods_by_component = KubernetesAPI.partition_pods_by_component(
            KubernetesAPI.exclude_checkpoint_capture_pods(pods)
        )
        return {
            name: sum(
                1
                for pod in component_pods
                if pod.status is None or pod.status.phase not in ("Succeeded", "Failed")
            )
            for name, component_pods in pods_by_component.items()
        }

    def current_replicas(self, participant_id: str) -> dict[str, int]:
        connector = self.connectors[participant_id]
        role_hints = self._component_roles.get(participant_id, {})
        current_replicas: dict[str, int] = {}
        components_by_pool: dict[str, str] = {}
        deployment = connector.kube_api.get_graph_deployment(connector.parent_dgd_name)
        for component_name, component in get_components_by_name(deployment).items():
            sub_type = self._component_role(component_name, component, role_hints)
            if sub_type:
                self._record_pool_component(
                    components_by_pool,
                    sub_type,
                    component_name,
                    connector.parent_dgd_name,
                )
                current_replicas[sub_type] = Service(
                    name=component_name, service=component
                ).number_replicas()
        return current_replicas
