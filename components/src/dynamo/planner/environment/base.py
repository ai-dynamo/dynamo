# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import inspect
import logging
from typing import Optional

from dynamo.planner.config.backend_components import WORKER_COMPONENT_NAMES
from dynamo.planner.config.defaults import SubComponentType, TargetReplica
from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.connectors.base import (
    PlannerConnector,
    PowerAwareConnector,
    is_power_aware_connector,
    is_startup_aware_connector,
)
from dynamo.planner.core.budget import minimum_power_footprint_fits
from dynamo.planner.core.live_signals import LiveSignals
from dynamo.planner.core.types import (
    BatchDrainLimitDecision,
    BatchSchedulingObservation,
    FpmObservations,
    TrafficObservation,
)
from dynamo.planner.environment.interface import (
    BatchSchedulingProvider,
    PlannerEnvironment,
    RuntimeNamespaceSource,
)
from dynamo.planner.environment.metrics_provider.interface import (
    FpmMetricsProvider,
    TrafficMetricsProvider,
)
from dynamo.planner.environment.state import ComponentState, DeploymentState
from dynamo.planner.errors import DeploymentValidationError
from dynamo.planner.monitoring.dgd_services import (
    ComponentGPUShape,
    ComponentPowerConfig,
)
from dynamo.planner.monitoring.traffic_metrics import Metrics

logger = logging.getLogger(__name__)

# How often the power-disabled startup wait re-checks whether only pending
# startup capacity is keeping the deployment unstable.
STARTUP_PENDING_RECHECK_SECONDS = 10.0

_MDC_REFRESH_FIELDS = (
    "total_kv_blocks",
    "kv_cache_block_size",
    "max_num_seqs",
    "max_num_batched_tokens",
    "context_length",
    "speculative_nextn",
    "data_parallel_size",
)
_MDC_IDENTITY_FIELDS = ("component_name", "endpoint")


class NoopTrafficMetricsProvider:
    async def collect_traffic(self) -> Optional[TrafficObservation]:
        return None

    async def collect_accept_length(self, interval_str: str) -> Optional[float]:
        del interval_str
        return None

    async def collect_kv_hit_rate_observation(
        self, duration_s: float
    ) -> Optional[TrafficObservation]:
        del duration_s
        return None


class NoopFpmMetricsProvider:
    async def async_init(self, namespace: Optional[str] = None) -> None:
        del namespace

    async def refresh(self, state: DeploymentState) -> None:
        del state

    def collect_fpm(self) -> FpmObservations:
        return FpmObservations(prefill=None, decode=None)

    async def shutdown(self) -> None:
        return None


class NoopBatchSchedulingProvider:
    """Disabled-state provider that rejects accidental batch actuation."""

    async def initialize(self) -> None:
        return None

    async def collect(self) -> BatchSchedulingObservation:
        raise RuntimeError("batch scheduling is not configured")

    async def apply_drain_limits(
        self, decisions: list[BatchDrainLimitDecision]
    ) -> None:
        del decisions
        raise RuntimeError("batch drain actuation is not configured")

    async def shutdown(self) -> None:
        return None


class PlannerEnvironmentImpl(PlannerEnvironment):
    """Default environment facade consumed by planner core."""

    def __init__(
        self,
        *,
        config: PlannerConfig,
        controller: PlannerConnector,
        require_prefill: bool,
        require_decode: bool,
        traffic_provider: Optional[TrafficMetricsProvider] = None,
        fpm_provider: Optional[FpmMetricsProvider] = None,
        batch_provider: Optional[BatchSchedulingProvider] = None,
        runtime_namespace_source: Optional[RuntimeNamespaceSource] = None,
    ) -> None:
        self.config = config
        self.require_prefill = require_prefill
        self.require_decode = require_decode
        self.controller = controller
        self.traffic_provider = traffic_provider or NoopTrafficMetricsProvider()
        self.fpm_provider = fpm_provider or NoopFpmMetricsProvider()
        self.batch_provider = batch_provider or NoopBatchSchedulingProvider()
        self.runtime_namespace_source = runtime_namespace_source
        self._state = DeploymentState()
        self._metrics_state = Metrics()

    async def initialize(self) -> None:
        await self.controller.async_init()
        # Native batch actuation first atomically replaces any surviving Redis
        # lease with zero and fences the owned DGDSA. Keeping this before the
        # potentially long deployment-settlement wait prevents stale admission
        # from surviving a cold Planner restart.
        await self.batch_provider.initialize()
        defaults = WORKER_COMPONENT_NAMES.get(self.config.backend)
        await self.controller.validate_deployment(
            prefill_component_name=(
                defaults.prefill_worker_k8s_name
                if self.require_prefill and defaults
                else None
            ),
            decode_component_name=(
                defaults.decode_worker_k8s_name
                if self.require_decode and defaults
                else None
            ),
            require_prefill=self.require_prefill,
            require_decode=self.require_decode,
        )
        # Block until one DGD snapshot is generation-caught-up and worker-stable,
        # then permanently cache power caps from that same snapshot. Replica-count
        # stability alone is not enough: an annotation-only edit bumps
        # metadata.generation without changing desired replicas, so a Planner
        # restart in the controller-status lag could otherwise cache a newer,
        # lower cap while Pods still enforce the previous higher one.
        deployment = await self._wait_for_startup_dgd_snapshot()
        if self.runtime_namespace_source is not None:
            await self.runtime_namespace_source.refresh_runtime_namespace()
        await self._refresh_deployment_state(deployment=deployment)
        self._load_static_power_caps_at_startup(deployment=deployment)
        # FPM init can change the effective runtime namespace / discovery view;
        # re-refresh replica/GPU/model state afterward so the first tick sees
        # post-init truth. This second call intentionally omits the shared
        # deployment snapshot (power caps stay startup-static) and may issue
        # a separate DGD GET for GPU counts — that is expected, not a merge
        # of the shared-GET path above.
        await self.fpm_provider.async_init(self._runtime_namespace_or_none())
        await self._refresh_deployment_state()

    async def refresh(self) -> DeploymentState:
        namespace_changed = False
        if self.runtime_namespace_source is not None:
            namespace_changed = (
                await self.runtime_namespace_source.refresh_runtime_namespace()
            )

        await self._refresh_deployment_state()
        if namespace_changed:
            await self.fpm_provider.async_init(self._runtime_namespace_or_none())
            await self._refresh_deployment_state()
        await self.fpm_provider.refresh(self._state)
        return self._state

    async def refresh_replica_state(self) -> DeploymentState:
        """Refresh worker counts without repeating model, GPU, or FPM work."""
        await self._refresh_replica_counts()
        return self._state

    def deployment_state(self) -> DeploymentState:
        return self._state

    def runtime_namespace(self) -> str:
        return self._runtime_namespace_or_none() or self.config.namespace

    def metrics_state(self) -> Metrics:
        return self._metrics_state

    async def collect_traffic(self) -> Optional[TrafficObservation]:
        return await self.traffic_provider.collect_traffic()

    async def refresh_live_signals(self) -> Optional[LiveSignals]:
        """The frontend series of the ``burst_scaling`` options, read up to
        now; None when the traffic provider has none."""
        refresh = getattr(self.traffic_provider, "refresh_live_signals", None)
        return None if refresh is None else await refresh()

    async def collect_accept_length(self, interval_str: str) -> Optional[float]:
        return await self.traffic_provider.collect_accept_length(interval_str)

    async def collect_kv_hit_rate_observation(
        self, duration_s: float
    ) -> Optional[TrafficObservation]:
        return await self.traffic_provider.collect_kv_hit_rate_observation(duration_s)

    def collect_fpm(self) -> FpmObservations:
        return self.fpm_provider.collect_fpm()

    async def collect_batch_scheduling(self) -> BatchSchedulingObservation:
        return await self.batch_provider.collect()

    async def apply_scaling(
        self, targets: list[TargetReplica], blocking: bool = False
    ) -> None:
        await self.controller.set_component_replicas(targets, blocking=blocking)

    async def apply_batch_drain_limits(
        self, decisions: list[BatchDrainLimitDecision]
    ) -> None:
        await self.batch_provider.apply_drain_limits(decisions)

    async def shutdown(self) -> None:
        try:
            await self.batch_provider.shutdown()
        finally:
            await self.fpm_provider.shutdown()

    async def _refresh_deployment_state(
        self, deployment: Optional[dict] = None
    ) -> None:
        self._refresh_worker_info()
        self._refresh_gpu_counts(deployment=deployment)
        await self._refresh_replica_counts()
        self._refresh_model_name()

    def _shared_dgd_deployment(self) -> Optional[dict]:
        """One DGD GET for GPU + power reads when power awareness is on.

        Only connectors that implement ``PowerAwareConnector`` expose
        ``get_graph_deployment``; others return ``None`` (no-op). Prefer
        ``_wait_for_startup_dgd_snapshot`` at init so caps come from a
        generation-observed, worker-stable snapshot.
        """
        if not self.config.enable_power_awareness:
            return None
        if not is_power_aware_connector(self.controller):
            return None
        return self.controller.get_graph_deployment()

    async def _wait_for_startup_dgd_snapshot(self) -> Optional[dict]:
        """Wait for readiness; when power is on, return a settled DGD snapshot.

        The settled wait (observedGeneration + pod annotation convergence) is
        only required to permanently cache DGD-owned power caps. Power-disabled
        planners use ``_wait_for_startup_ready``, which does not block on
        replicas that are pending startup capacity.
        """
        if self.config.enable_power_awareness:
            if not is_power_aware_connector(self.controller):
                raise DeploymentValidationError(
                    [
                        "Power awareness requires a connector that implements "
                        "PowerAwareConnector (get_graph_deployment, "
                        "get_component_power_configs, "
                        "wait_for_settled_graph_deployment, "
                        "get_power_aware_worker_counts); "
                        "this connector does not."
                    ]
                )
            prefill_name, decode_name = self._power_component_names()
            return await self.controller.wait_for_settled_graph_deployment(
                include_planner=False,
                require_prefill=self.require_prefill,
                require_decode=self.require_decode,
                prefill_component_name=prefill_name,
                decode_component_name=decode_name,
            )
        await self._wait_for_startup_ready()
        return self._shared_dgd_deployment()

    async def _wait_for_startup_ready(self) -> None:
        """Power-disabled startup wait that tolerates pending startup capacity.

        A worker replica that cannot be scheduled (no free accelerator, or a
        preempted replica) keeps the deployment unstable for as long as capacity
        is short, so requiring full stability would block startup and, once the
        wait is exhausted, restart the Planner into the same wait. Startup
        proceeds as soon as every required role has a serving worker and the only
        shortfall is verified pending startup capacity. Otherwise the readiness
        wait, including its timeout, applies unchanged. A serving worker may not
        have published its worker metadata yet; refresh then rebinds the FPM
        subscriber once that metadata names the worker's endpoint.
        """
        ready = asyncio.ensure_future(
            self.controller.wait_for_deployment_ready(include_planner=False)
        )
        try:
            while not ready.done():
                pending_only = await self._startup_blocked_only_by_pending()
                if ready.done():
                    break
                if pending_only:
                    logger.info(
                        "Starting with serving workers while additional replicas "
                        "are pending startup capacity"
                    )
                    return
                await asyncio.wait({ready}, timeout=STARTUP_PENDING_RECHECK_SECONDS)
            ready.result()
        finally:
            if not ready.done():
                ready.cancel()

    async def _startup_blocked_only_by_pending(self) -> bool:
        """True when every required role serves and only pending startup capacity remains."""
        if not is_startup_aware_connector(self.controller):
            return False
        defaults = WORKER_COMPONENT_NAMES.get(self.config.backend)
        if defaults is None:
            return False
        inventory = await self.controller.get_worker_inventory(
            prefill_component_name=(
                defaults.prefill_worker_k8s_name if self.require_prefill else None
            ),
            decode_component_name=(
                defaults.decode_worker_k8s_name if self.require_decode else None
            ),
        )
        if inventory is None or not inventory.startup_in_progress:
            return False
        return all(
            (serving or 0) > 0
            for required, serving in (
                (self.require_prefill, inventory.ready_num_prefill),
                (self.require_decode, inventory.ready_num_decode),
            )
            if required
        )

    @staticmethod
    def _call_with_optional_deployment(method, *, deployment=None, **kwargs):
        """Invoke a connector method, forwarding ``deployment`` when accepted.

        Inspects the callable signature so a real ``TypeError`` raised inside
        the connector (wrong arg types, ``None`` arithmetic, etc.) is not
        swallowed by a retry without ``deployment``. Connectors that support
        the shared-snapshot optimization must name the optional keyword exactly
        ``deployment``; otherwise this deliberately falls back to the ordinary
        connector call (and its own DGD GET).
        """
        if deployment is not None:
            try:
                params = inspect.signature(method).parameters
            except (TypeError, ValueError):
                # Builtins / C extensions without an inspectable signature —
                # fall through to the no-deployment call rather than guess.
                return method(**kwargs)
            if "deployment" in params:
                return method(**kwargs, deployment=deployment)
        return method(**kwargs)

    def _refresh_worker_info(self) -> None:
        get_worker_info = getattr(self.controller, "get_worker_info", None)
        if not callable(get_worker_info):
            return
        if self.require_prefill:
            self._refresh_component_worker_info(
                SubComponentType.PREFILL,
                self._state.prefill,
                get_worker_info,
            )
        if self.require_decode:
            self._refresh_component_worker_info(
                SubComponentType.DECODE,
                self._state.decode,
                get_worker_info,
            )

    def _refresh_component_worker_info(
        self, sub_type: SubComponentType, component_state, get_worker_info
    ) -> None:
        refresh_decode_metadata = (
            sub_type == SubComponentType.DECODE
            and self.config.backend == "vllm"
            and self.config.mode in ("decode", "disagg")
        )
        if (
            not refresh_decode_metadata
            and component_state.info is not None
            and component_state.info.max_num_batched_tokens is not None
        ):
            return

        try:
            fresh = get_worker_info(sub_type, self.config.backend)
        except Exception as exc:
            logger.debug(
                "get_worker_info refresh for %s failed: %s", sub_type.value, exc
            )
            return
        if fresh is None:
            return

        if component_state.info is None:
            component_state.info = fresh
            return

        if refresh_decode_metadata:
            if fresh.registered_metadata:
                # A replacement card is authoritative, including withdrawn fields.
                component_state.info.registered_metadata = True
                component_state.info.data_parallel_size = fresh.data_parallel_size
                component_state.info.speculative_nextn = fresh.speculative_nextn
                component_state.info.max_num_seqs = fresh.max_num_seqs
                component_state.info.total_kv_blocks = fresh.total_kv_blocks
                component_state.info.kv_cache_block_size = fresh.kv_cache_block_size
                component_state.info.max_num_batched_tokens = (
                    fresh.max_num_batched_tokens
                )
            elif component_state.info.registered_metadata:
                return

        # Fallback WorkerInfo carries no capacity fields. Once worker metadata
        # supplies them, its endpoint identity also replaces the fallback guess,
        # and the FPM provider rebinds to it.
        fields: tuple[str, ...] = _MDC_REFRESH_FIELDS
        if any(getattr(fresh, name) is not None for name in _MDC_REFRESH_FIELDS):
            fields += _MDC_IDENTITY_FIELDS
        for field_name in fields:
            fresh_val = getattr(fresh, field_name)
            if (
                fresh_val is not None
                and getattr(component_state.info, field_name) != fresh_val
            ):
                setattr(component_state.info, field_name, fresh_val)

    def _refresh_gpu_counts(self, deployment: Optional[dict] = None) -> None:
        state = self.deployment_state()
        try:
            prefill_shape, decode_shape = self._call_with_optional_deployment(
                self.controller.get_gpu_shapes,
                deployment=deployment,
                require_prefill=self.require_prefill,
                require_decode=self.require_decode,
            )
        except DeploymentValidationError as exc:
            logger.warning(
                "Could not read GPU counts from deployment (%s), "
                "falling back to last observed or configured values",
                exc,
            )
            prefill_shape = self._fallback_gpu_shape(
                state.prefill, self.config.prefill_engine_num_gpu
            )
            decode_shape = self._fallback_gpu_shape(
                state.decode, self.config.decode_engine_num_gpu
            )

        if prefill_shape is None:
            prefill_shape = self._fallback_gpu_shape(
                state.prefill, self.config.prefill_engine_num_gpu
            )
        if decode_shape is None:
            decode_shape = self._fallback_gpu_shape(
                state.decode, self.config.decode_engine_num_gpu
            )

        errors = []
        if self.require_prefill and prefill_shape is None:
            errors.append("Missing prefill_engine_num_gpu in config")
        if self.require_decode and decode_shape is None:
            errors.append("Missing decode_engine_num_gpu in config")
        if errors:
            raise DeploymentValidationError(errors)

        if self.require_prefill:
            state.prefill.num_gpus = prefill_shape.gpus_per_engine
            state.prefill.gpus_per_replica = prefill_shape.gpus_per_replica
        if self.require_decode:
            state.decode.num_gpus = decode_shape.gpus_per_engine
            state.decode.gpus_per_replica = decode_shape.gpus_per_replica

    @staticmethod
    def _fallback_gpu_shape(
        component_state: ComponentState, configured: Optional[int]
    ) -> Optional[ComponentGPUShape]:
        engine = component_state.num_gpus
        if engine is None:
            engine = configured
        if engine is None:
            return None
        replica = component_state.gpus_per_replica
        if replica is None:
            replica = engine
        return ComponentGPUShape(engine, replica)

    def _load_static_power_caps_at_startup(
        self, deployment: Optional[dict] = None
    ) -> None:
        """Read DGD-owned per-GPU caps once at startup; fail closed if bad.

        Caps are startup-static for the Planner lifetime. The operator's DGD
        validating webhook makes a power-annotated component's cap, effective
        NVIDIA GPU count, and node count immutable, and rejects DRA-backed
        allocation for power-annotated components. Changing these inputs requires
        deleting and recreating the DGD, then restarting Planner against the
        settled deployment.
        """
        if not self.config.enable_power_awareness:
            return

        try:
            prefill_cfg, decode_cfg = self._resolve_power_configs(deployment=deployment)
        except Exception as exc:
            raise DeploymentValidationError(
                [f"Failed to resolve DGD-owned power caps at startup: {exc}"]
            ) from exc

        errors: list[str] = []
        if self.require_prefill and prefill_cfg is None:
            errors.append(
                "Power awareness is on and prefill is required, but the connector "
                "returned no prefill power config; cannot cache startup caps."
            )
        if self.require_decode and decode_cfg is None:
            errors.append(
                "Power awareness is on and decode is required, but the connector "
                "returned no decode power config; cannot cache startup caps."
            )
        if errors:
            raise DeploymentValidationError(errors)

        state = self.deployment_state()
        if self.require_prefill and prefill_cfg is not None:
            self._adopt_power_config(state.prefill, prefill_cfg)
        if self.require_decode and decode_cfg is not None:
            self._adopt_power_config(state.decode, decode_cfg)
        self._validate_minimum_power_footprint(prefill_cfg, decode_cfg)

    def _resolve_power_configs(
        self,
        deployment: Optional[dict] = None,
    ) -> tuple[Optional[ComponentPowerConfig], Optional[ComponentPowerConfig]]:
        """Resolve DGD power configs with the same name/generic semantics as startup.

        Uses ``get_component_power_configs`` (explicit backend names + unique
        generic ``type: worker`` fallback). Called at startup only to adopt
        static caps. Never called at runtime — caps are startup-static.
        """
        if not is_power_aware_connector(self.controller):
            raise DeploymentValidationError(
                [
                    "Power awareness requires a connector that implements "
                    "PowerAwareConnector (get_graph_deployment, "
                    "get_component_power_configs, "
                    "wait_for_settled_graph_deployment, "
                    "get_power_aware_worker_counts); "
                    "this connector does not."
                ]
            )

        prefill_name, decode_name = self._power_component_names()
        return self.controller.get_component_power_configs(
            deployment=deployment,
            require_prefill=self.require_prefill,
            require_decode=self.require_decode,
            prefill_component_name=prefill_name,
            decode_component_name=decode_name,
        )

    def _power_component_names(self) -> tuple[Optional[str], Optional[str]]:
        """Backend-default component names used as explicit-name fallbacks.

        Role resolution matches by ``type`` first (disagg) and by the unique
        generic ``type: worker`` component (agg), so these names only matter
        when the DGD renames a component; mirrors ``initialize()``.
        """
        defaults = WORKER_COMPONENT_NAMES.get(self.config.backend)
        prefill_name = (
            defaults.prefill_worker_k8s_name
            if self.require_prefill and defaults
            else None
        )
        decode_name = (
            defaults.decode_worker_k8s_name
            if self.require_decode and defaults
            else None
        )
        return prefill_name, decode_name

    @staticmethod
    def _adopt_power_config(
        component_state: ComponentState, cfg: ComponentPowerConfig
    ) -> None:
        component_state.power_gpu_limit_watts = cfg.gpu_power_limit_watts
        component_state.power_watts_per_replica = cfg.watts_per_replica

    def _validate_minimum_power_footprint(
        self,
        prefill_cfg: Optional[ComponentPowerConfig],
        decode_cfg: Optional[ComponentPowerConfig],
    ) -> None:
        """Fail closed at startup if the minimum footprint can't fit the budget.

        Each required role's effective minimum replicas must fit
        ``total_gpu_power_limit``; otherwise the ceiling is unsatisfiable and
        the planner must not start rather than clamp to an impossible target.
        """
        budget = self.config.total_gpu_power_limit
        if budget is None:
            return
        p_watts = prefill_cfg.watts_per_replica if prefill_cfg else None
        d_watts = decode_cfg.watts_per_replica if decode_cfg else None
        prefill_min_endpoint = self.config.effective_prefill_min_endpoint
        decode_min_endpoint = self.config.effective_decode_min_endpoint
        if not minimum_power_footprint_fits(
            total_budget=budget,
            prefill_min_endpoint=prefill_min_endpoint,
            decode_min_endpoint=decode_min_endpoint,
            p_watts=p_watts,
            d_watts=d_watts,
        ):
            raise DeploymentValidationError(
                [
                    "Infeasible power budget: minimum footprint "
                    f"(prefill_min_endpoint={prefill_min_endpoint} at {p_watts}W, "
                    f"decode_min_endpoint={decode_min_endpoint} at {d_watts}W "
                    "per replica) exceeds "
                    f"total_gpu_power_limit={budget}W. Raise the budget or lower "
                    "the endpoint minimums or per-GPU caps authored on the "
                    "worker components."
                ]
            )

    async def _refresh_replica_counts(self) -> None:
        prefill_name = (
            self._state.prefill.info.k8s_name
            if self.require_prefill and self._state.prefill.info is not None
            else None
        )
        decode_name = (
            self._state.decode.info.k8s_name
            if self.require_decode and self._state.decode.info is not None
            else None
        )
        power_controller: Optional[PowerAwareConnector] = None
        if self.config.enable_power_awareness:
            if not is_power_aware_connector(self.controller):
                raise DeploymentValidationError(
                    [
                        "Power awareness requires a connector that implements "
                        "PowerAwareConnector (get_graph_deployment, "
                        "get_component_power_configs, "
                        "wait_for_settled_graph_deployment, "
                        "get_power_aware_worker_counts); "
                        "this connector does not."
                    ]
                )
            power_controller = self.controller
        if is_startup_aware_connector(self.controller):
            inventory = await self.controller.get_worker_inventory(
                prefill_component_name=prefill_name,
                decode_component_name=decode_name,
            )
            if inventory is not None:
                for required, replicas, active, expected, scaling, pending in (
                    (
                        self.require_prefill,
                        self._state.prefill.replicas,
                        inventory.ready_num_prefill,
                        inventory.expected_num_prefill,
                        inventory.prefill_scaling_in_progress,
                        inventory.pending_num_prefill,
                    ),
                    (
                        self.require_decode,
                        self._state.decode.replicas,
                        inventory.ready_num_decode,
                        inventory.expected_num_decode,
                        inventory.decode_scaling_in_progress,
                        inventory.pending_num_decode,
                    ),
                ):
                    if required:
                        replicas.active = active or 0
                        replicas.expected = expected
                        replicas.scaling = scaling
                        replicas.pending_startup = pending
                return
        # Never retain previously verified pending counts after losing access.
        self._state.prefill.replicas.pending_startup = 0
        self._state.decode.replicas.pending_startup = 0
        if power_controller is not None:
            counts = await power_controller.get_power_aware_worker_counts(
                prefill_component_name=prefill_name,
                decode_component_name=decode_name,
            )
        else:
            counts = await self.controller.get_actual_worker_counts(
                prefill_component_name=prefill_name,
                decode_component_name=decode_name,
            )
        prefill_count, decode_count, stable = counts
        if self.require_prefill:
            self._state.prefill.replicas.active = prefill_count
            self._state.prefill.replicas.expected = prefill_count if stable else None
            self._state.prefill.replicas.scaling = not stable
        if self.require_decode:
            self._state.decode.replicas.active = decode_count
            self._state.decode.replicas.expected = decode_count if stable else None
            self._state.decode.replicas.scaling = not stable

    def _refresh_model_name(self) -> None:
        try:
            self._state.model_name = self.controller.get_model_name(
                require_prefill=self.require_prefill,
                require_decode=self.require_decode,
            )
        except Exception as exc:
            logger.warning("Failed to refresh planner model name: %s", exc)

    def _runtime_namespace_or_none(self) -> Optional[str]:
        if self.runtime_namespace_source is None:
            return None
        return self.runtime_namespace_source.runtime_namespace()
