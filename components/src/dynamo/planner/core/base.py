# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Environment-backed planner runtime plumbing.

This is the candidate replacement for ``core/base.py``.  Planner decision logic
still lives in the engine/plugins; this class owns engine lifecycle,
diagnostics, tick orchestration, and delegates deployment/metrics I/O to a
``PlannerEnvironment``.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import threading
import time
from collections.abc import AsyncIterator, Iterable, Sequence
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, Optional, Protocol

import aiohttp.web
from prometheus_client import REGISTRY, start_http_server

from dynamo.common.utils.prometheus import get_prometheus_typed
from dynamo.planner.config.defaults import SubComponentType, TargetReplica
from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.connectors.kubernetes import KubernetesConnector
from dynamo.planner.control_api import (
    _MinimumEndpointUnavailableError,
    _MinimumEndpointValidationError,
    _start_control_api,
)
from dynamo.planner.core import util
from dynamo.planner.core.engine_protocol import (
    EngineProtocol,
    ReconfigurableEngineProtocol,
)
from dynamo.planner.core.types import (
    EngineCapabilities,
    FpmObservations,
    PlannerEffects,
    RetuneDecision,
    ScheduledTick,
    TickDiagnostics,
    TickInput,
    TrafficObservation,
    WorkerCapabilities,
    WorkerCounts,
)
from dynamo.planner.environment.interface import PlannerEnvironment
from dynamo.planner.environment.state import DeploymentState
from dynamo.planner.errors import DeploymentValidationError, GPUShapeUnavailableError
from dynamo.planner.monitoring.diagnostics_recorder import DiagnosticsRecorder
from dynamo.planner.monitoring.live_dashboard import start_live_dashboard
from dynamo.planner.monitoring.planner_metrics import PREFIX as PLANNER_METRICS_PREFIX
from dynamo.planner.monitoring.planner_metrics import PlannerPrometheusMetrics
from dynamo.planner.offline.trace_data import extract_traffic_observations_from_trace
from dynamo.planner.reconfiguration import (
    PlannerReconfiguration,
    fleet_policy_errors,
    live_retune_sla_errors,
    runtime_candidate_errors,
    runtime_configuration_errors,
)
from dynamo.planner.retune.live.contracts import KubeError, KubeNotFound
from dynamo.planner.retune.live.kube import KubernetesRetuneKube
from dynamo.planner.retune.live.state import find_retune_leases
from dynamo.runtime import DistributedRuntime

if TYPE_CHECKING:
    from dynamo.planner.core.types import RetuneInputs
    from dynamo.planner.monitoring.worker_info import WorkerInfo
    from dynamo.planner.plugins.builtins.local_planner import BuiltinLoadPredict
    from dynamo.planner.plugins.orchestrator.engine_adapter import RetuneHooks

logger = logging.getLogger(__name__)


def _live_retune_bootstrap() -> Any:
    """The live retune stack, loaded only by a planner that runs it.

    It pulls in the DGDR sweep executor and the replay stack behind it;
    a planner with retune config loads it at startup, one without only
    when a removed live retune left its Leases behind.
    """

    return importlib.import_module("dynamo.planner.retune.live.bootstrap")


def _log_legacy_retune_failure(task: asyncio.Task[None]) -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.error(
            "Live retune legacy clean-up check failed", exc_info=task.exception()
        )


class LiveRetuneHandle(Protocol):
    """What ``retune.live.bootstrap.build_live_retune`` returns to the base.

    ``retune_inputs`` is ``None`` while the frontend's startup router config
    does not satisfy the retune premises (the engine then starts with retune
    disabled). ``start`` runs after the engine is bootstrapped and may call
    back ``replace_live_retune``; ``on_effects`` sees every tick's effects
    (it must be cheap and never block); ``stop`` runs before the engine shuts
    down: it aborts the sweep, waits for the sweep thread and releases
    leadership.
    """

    def retune_inputs(self) -> Optional[RetuneInputs]:
        ...

    def hooks(self) -> RetuneHooks:
        ...

    async def start(self, host: NativePlannerBase) -> None:
        ...

    async def stop(self) -> None:
        ...

    def on_effects(self, effects: PlannerEffects) -> Sequence[RetuneDecision]:
        """Take the tick's decisions; return the ones it queued to persist.
        The Planner fields of each apply once it is persisted
        (``retune_decision_persisted``)."""
        ...


class RetuneCleanupHandle(Protocol):
    """What ``retune.live.bootstrap.build_legacy_cleanup`` returns.

    A planner without retune config whose DGD still has the Leases of a
    removed live retune rolls back the routers that retune deployed, then
    deletes its Requests and Leases; ``start`` begins that clean-up and
    ``stop`` releases leadership.
    """

    async def start(self, host: NativePlannerBase) -> None:
        ...

    async def stop(self) -> None:
        ...


_CONFIG_LOCK_TIMEOUT_SECONDS = 10.0
# The background check for a removed live retune reads two Leases, then,
# only if one exists, the DGD; each Kubernetes call is bounded by this.
_LEGACY_RETUNE_CALL_TIMEOUT_SECONDS = 10.0
# The check runs once per start; a transient API error is retried once after
# this long (403 and 404 are not).
_LEGACY_RETUNE_RETRY_SECONDS = 15.0
# A tick waits briefly for the common fast submission path, then leaves the
# task running. It is deliberately not cancelled: a remote request may have
# been accepted even when its response has not arrived, so retrying could
# duplicate an unacknowledged action.
_EFFECT_SUBMISSION_WAIT_SECONDS = 5.0
_GPU_SHAPE_RETRY_MIN_SECONDS = 0.1
_GPU_SHAPE_RETRY_MAX_SECONDS = 5.0


def _engine_caps(
    worker_info,
    num_gpu: Optional[int],
    gpu_cost_per_replica: Optional[int],
    power_watts_per_replica: Optional[int] = None,
) -> Optional[EngineCapabilities]:
    if (
        worker_info is None
        and num_gpu is None
        and gpu_cost_per_replica is None
        and power_watts_per_replica is None
    ):
        return None
    return EngineCapabilities(
        num_gpu=num_gpu,
        gpu_cost_per_replica=gpu_cost_per_replica,
        max_num_batched_tokens=(
            worker_info.max_num_batched_tokens if worker_info else None
        ),
        max_num_seqs=worker_info.max_num_seqs if worker_info else None,
        context_length=worker_info.context_length if worker_info else None,
        max_kv_tokens=worker_info.max_kv_tokens if worker_info else None,
        kv_cache_block_size=worker_info.kv_cache_block_size if worker_info else None,
        speculative_nextn=worker_info.speculative_nextn if worker_info else None,
        power_watts_per_replica=power_watts_per_replica,
    )


def build_worker_capabilities(state: DeploymentState) -> WorkerCapabilities:
    return WorkerCapabilities(
        prefill=_engine_caps(
            state.prefill.info,
            state.prefill.num_gpus,
            state.prefill.gpus_per_replica,
            state.prefill.power_watts_per_replica,
        ),
        decode=_engine_caps(
            state.decode.info,
            state.decode.num_gpus,
            state.decode.gpus_per_replica,
            state.decode.power_watts_per_replica,
        ),
    )


class NativePlannerBase:
    """Base adapter shared by planner modes."""

    require_prefill: bool = False
    require_decode: bool = False

    def __init__(
        self,
        runtime: Optional[DistributedRuntime],
        config: PlannerConfig,
        environment: PlannerEnvironment,
    ) -> None:
        if config.retune is not None and config.retune.executor == "local":
            # Local sweeps replay in this process; a live planner retunes
            # through DGDR v1beta2 Requests only.
            raise ValueError(
                "planner.retune is replay-only with executor 'local'; "
                "use executor: dgdr"
            )
        policy = config.fleet_policy()
        if policy is not None and getattr(config, policy).feedback == "telemetry":
            # Only replay delivers that feedback: a live policy would wait
            # for it and never propose a fleet.
            raise ValueError(
                f"{policy}.feedback 'telemetry' is replay-only; a live planner "
                "reads feedback: frontend"
            )
        self.runtime = runtime
        self.config = config
        self.environment = environment
        self.namespace = config.namespace

        self.prometheus_port = config.metric_reporting_prometheus_port
        self.prometheus_metrics = PlannerPrometheusMetrics()
        if self.prometheus_port != 0:
            try:
                start_http_server(self.prometheus_port)
                logger.info(
                    "Started Prometheus metrics server on port %s",
                    self.prometheus_port,
                )
            except Exception as exc:
                logger.error("Failed to start Prometheus metrics server: %s", exc)
            self.prometheus_metrics.sla_target_ttft_ms.set(config.ttft_ms)
            self.prometheus_metrics.sla_target_itl_ms.set(config.itl_ms)

        self._cumulative_gpu_hours: float = 0.0
        self._last_gpu_hours_update_ts: Optional[float] = None

        # One-shot guard so the "power budget projected zero" warning (emitted
        # when a required role has not yet resolved a per-replica watt value)
        # logs once rather than every tick.
        self._power_projected_zero_warned: bool = False

        self._recorder = DiagnosticsRecorder(config=config)
        self._dashboard_runner: Optional[aiohttp.web.AppRunner] = None
        self._control_api_runner: Optional[aiohttp.web.AppRunner] = None
        self._config_lock = asyncio.Lock()
        self._effect_admission_lock = asyncio.Lock()
        self._config_generation = 0
        self.reconfiguration = PlannerReconfiguration(self)
        # Set while the planner's metrics are attached to the runtime's OTLP
        # export; see _attach_metrics_export.
        self._metrics_exported: Optional[threading.Event] = None
        self._effect_submission_task: Optional[asyncio.Task[None]] = None
        self._effect_submission_outcome_unknown: Optional[str] = None
        self._effect_submission_hold_logged = False
        self._diagnostics_finalized = False
        self._environment_initialized = False
        self._engine: Optional[EngineProtocol] = None
        self._last_worker_counts: Optional[WorkerCounts] = None
        # Live retune (``retune.executor: dgdr``): built in _async_init.
        self._live_retune: Optional[LiveRetuneHandle] = None
        # Without retune config, a Kubernetes planner checks in the background
        # whether a removed live retune left its Leases, and cleans up after it.
        self._legacy_retune_task: Optional[asyncio.Task[None]] = None
        self._legacy_retune_cleanup: Optional[RetuneCleanupHandle] = None
        self._retune_lease_found = asyncio.Event()
        # Background applications of live retune Planner changes.
        self._retune_apply_tasks: set[asyncio.Task[None]] = set()

    async def _async_init(self) -> None:
        # Shutdown is safe for a partially initialized environment and is
        # required if initialize() created subscriptions before failing.
        self._environment_initialized = True
        try:
            self._attach_metrics_export()
            await self.environment.initialize()
            self._validate_min_endpoint_budgets_at_startup()

            if self.config.retune is not None:
                # Before the first _ensure_engine (regression bootstrap builds
                # the engine): the engine takes the live retune inputs/hooks.
                self._live_retune = await self._build_live_retune()
                self._retune_lease_found.set()

            await self._bootstrap_regression()
            await self._bootstrap_engine_plugins_if_needed()

            if self._live_retune is not None:
                await self._live_retune.start(self)
            self._start_legacy_retune_check()

            if self.config.enable_runtime_reconfiguration:
                if self.runtime is None:
                    raise ValueError("system-port reconfiguration requires a runtime")
                self._reconfigurable_engine()
                self.reconfiguration.register(self.runtime)

            if self.config.advisory:
                logger.info(
                    "[ADVISORY] Planner started in advisory mode; scaling "
                    "decisions will be logged but NOT executed, and the "
                    "deployment is never changed."
                )

            if self.config.live_dashboard_port:
                try:
                    self._dashboard_runner = await start_live_dashboard(
                        self._recorder, self.config.live_dashboard_port
                    )
                except Exception as exc:
                    logger.error("Failed to start live dashboard: %s", exc)

            if self.config.control_api_port:
                try:
                    self._control_api_runner = await _start_control_api(
                        self, self.config.control_api_port
                    )
                except OSError as exc:
                    logger.error(
                        "Failed to start planner runtime configuration API: %s",
                        exc,
                    )
        except BaseException:
            await self._shutdown_runtime()
            raise

    def _attach_metrics_export(self) -> None:
        """Add the dynamo_planner_* families to the runtime's OTLP export.

        Only a live planner with metric collection on: without a runtime there
        is no exporter, and with port 0 the gauges are never written. The
        planner's own port keeps serving them for scrapers, so they are not
        added to the runtime's /metrics as well.
        """
        if self.runtime is None or self.prometheus_port == 0:
            return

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
        metrics_endpoint = self.runtime.endpoint(f"{self.namespace}.Planner._metrics")
        metrics_endpoint.metrics.register_prometheus_typed_callback(collect_typed)
        self._metrics_exported = exported

    def _detach_metrics_export(self) -> None:
        exported = self._metrics_exported
        self._metrics_exported = None
        if exported is not None:
            exported.clear()

    @property
    def may_hold_retune_lease(self) -> bool:
        """Whether live retune, or the clean-up of a removed one, may hold
        the retune leadership Lease (known once ``_async_init`` returned)."""

        return self._live_retune is not None or self._legacy_retune_task is not None

    @property
    def retune_lease_found(self) -> asyncio.Event:
        """Set once this planner may hold a retune Lease: at start with live
        retune configured, or when the clean-up check of a removed one finds
        a Lease. ``__main__`` installs its SIGTERM handler then."""

        return self._retune_lease_found

    async def _build_live_retune(self) -> LiveRetuneHandle:
        return await _live_retune_bootstrap().build_live_retune(self)

    def _kubernetes_connector(self) -> Optional[KubernetesConnector]:
        # Only some environments have a deployment controller.
        controller = getattr(self.environment, "controller", None)
        return controller if isinstance(controller, KubernetesConnector) else None

    def _start_legacy_retune_check(self) -> None:
        """Look for a removed live retune in the background.

        Only a Kubernetes planner without retune config. Startup never waits
        for it, and it never fails the planner.
        """

        connector = self._kubernetes_connector()
        if self.config.retune is not None or connector is None:
            return
        task = asyncio.create_task(
            self._legacy_retune_check(connector), name="planner-retune-legacy-check"
        )
        task.add_done_callback(_log_legacy_retune_failure)
        self._legacy_retune_task = task

    async def _legacy_retune_check(self, connector: KubernetesConnector) -> None:
        """Clean up after a live retune whose config was removed.

        Reads the DGD's two retune Leases; only when one exists does it load
        the live retune stack, which rolls back the routers that retune
        deployed and then deletes its Requests and Leases. Without Lease RBAC
        (the default chart) the read answers 403, logged at debug. Any other
        API error but a 404 is retried once.
        """

        kube = KubernetesRetuneKube.from_kube_api(connector.kube_api)
        cleanup: Optional[RetuneCleanupHandle] = None
        for retry in (True, False):
            try:
                cleanup = await self._find_legacy_retune(
                    kube, connector.parent_dgd_name
                )
                break
            except KubeError as error:
                # ``status`` is set by the Kubernetes client wrapper only.
                if getattr(error, "status", None) == 403:
                    logger.debug("Live retune legacy clean-up check skipped: %s", error)
                    return
                if not retry or isinstance(error, KubeNotFound):
                    logger.info("Live retune legacy clean-up skipped: %s", error)
                    return
                logger.info(
                    "Live retune legacy clean-up check failed; retrying in %.0f s: %s",
                    _LEGACY_RETUNE_RETRY_SECONDS,
                    error,
                )
                await asyncio.sleep(_LEGACY_RETUNE_RETRY_SECONDS)
        if cleanup is None:
            return
        self._legacy_retune_cleanup = cleanup
        await cleanup.start(self)

    async def _find_legacy_retune(
        self, kube: KubernetesRetuneKube, dgd_name: str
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
        self._retune_lease_found.set()
        return await _live_retune_bootstrap().build_legacy_cleanup(
            self, kube, timeout_s=_LEGACY_RETUNE_CALL_TIMEOUT_SECONDS
        )

    async def replace_live_retune(
        self,
        inputs: Optional[RetuneInputs],
        *,
        generation: int,
    ) -> None:
        """Swap the engine's live retune controller (supervisor callback).

        Serialized with ticks by the config lock, so no tick runs a
        half-replaced controller. ``inputs=None`` disables retune; a
        construction error propagates to the caller with retune disabled.
        """

        from dynamo.planner.plugins.orchestrator.engine_adapter import (
            OrchestratorEngineAdapter,
        )

        async with self._config_lock:
            engine = self._engine
            if not isinstance(engine, OrchestratorEngineAdapter):
                raise RuntimeError("live retune requires the orchestrator engine")
            engine.replace_retune(inputs, generation=generation, now_s=time.time())

    async def _shutdown_runtime(self) -> None:
        """Release initialized planner resources after normal or failed startup."""

        await self.reconfiguration.close()
        self._detach_metrics_export()
        applying = list(self._retune_apply_tasks)
        for task in applying:
            task.cancel()
        if applying:
            await asyncio.gather(*applying, return_exceptions=True)

        if not self._diagnostics_finalized:
            self._diagnostics_finalized = True
            try:
                self._recorder.finalize()
            except Exception:
                logger.exception("Failed to finalize planner diagnostics")

        control_api_runner = self._control_api_runner
        self._control_api_runner = None
        if control_api_runner is not None:
            try:
                await control_api_runner.cleanup()
            except Exception:
                logger.exception("Failed to stop planner runtime configuration API")

        dashboard_runner = self._dashboard_runner
        self._dashboard_runner = None
        if dashboard_runner is not None:
            try:
                await dashboard_runner.cleanup()
            except Exception:
                logger.exception("Failed to stop planner live dashboard")

        # Before the engine: the supervisor aborts the retune sweep, waits
        # for the engine's sweep thread and then releases leadership.
        live_retune = self._live_retune
        self._live_retune = None
        if live_retune is not None:
            try:
                await live_retune.stop()
            except Exception:
                logger.exception("Failed to stop planner live retune")

        legacy_retune_task = self._legacy_retune_task
        self._legacy_retune_task = None
        if legacy_retune_task is not None:
            legacy_retune_task.cancel()
            await asyncio.wait([legacy_retune_task])
        legacy_retune_cleanup = self._legacy_retune_cleanup
        self._legacy_retune_cleanup = None
        if legacy_retune_cleanup is not None:
            try:
                await legacy_retune_cleanup.stop()
            except Exception:
                logger.exception("Failed to stop the live retune legacy clean-up")

        engine = self._engine
        self._engine = None
        if engine is not None:
            try:
                await engine.shutdown()
            except Exception:
                logger.exception("Failed to stop planner engine")

        effect_submission_task = self._effect_submission_task
        self._effect_submission_task = None
        if effect_submission_task is not None:
            if not effect_submission_task.done():
                effect_submission_task.cancel()
            try:
                await effect_submission_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("Failed pending planner effect submission")

        if self._environment_initialized:
            self._environment_initialized = False
            try:
                await self.environment.shutdown()
            except Exception:
                logger.exception("Failed to stop planner environment")

    def _build_worker_capabilities(self) -> WorkerCapabilities:
        return build_worker_capabilities(self.environment.deployment_state())

    def _runtime_configuration_errors(
        self,
        prefill_min_endpoint: Optional[int],
        decode_min_endpoint: Optional[int],
        min_gpu_budget: int,
        max_gpu_budget: int,
    ) -> list[str]:
        capabilities = self._build_worker_capabilities()
        # A whole-fleet policy has limits of its own: it plans at most its
        # max_replicas workers of a pool, agent_scaling needs a GPU budget,
        # and the budget must hold the smallest fleet the policy plans.
        return runtime_configuration_errors(
            prefill_min_endpoint,
            decode_min_endpoint,
            min_gpu_budget,
            max_gpu_budget,
            self.config.total_gpu_power_limit,
            capabilities,
        ) + fleet_policy_errors(
            self.config,
            prefill_min_endpoint,
            decode_min_endpoint,
            max_gpu_budget,
            capabilities,
        )

    def _validate_min_endpoint_budgets_at_startup(self) -> None:
        prefill_min_endpoint, decode_min_endpoint = self.config.active_min_endpoints()
        errors = self._runtime_configuration_errors(
            prefill_min_endpoint,
            decode_min_endpoint,
            self.config.min_gpu_budget,
            self.config.max_gpu_budget,
        )
        if errors:
            raise DeploymentValidationError(errors)

    def _min_endpoint_response(self) -> dict[str, object]:
        mode = self.config.mode
        if mode == "agg":
            response: dict[str, object] = {
                "mode": mode,
                "min_endpoint": self.config.min_endpoint,
            }
        elif mode == "prefill":
            response = {
                "mode": mode,
                "prefill_min_endpoint": self.config.effective_prefill_min_endpoint,
            }
        elif mode == "decode":
            response = {
                "mode": mode,
                "decode_min_endpoint": self.config.effective_decode_min_endpoint,
            }
        else:
            response = {
                "mode": mode,
                "prefill_min_endpoint": self.config.effective_prefill_min_endpoint,
                "decode_min_endpoint": self.config.effective_decode_min_endpoint,
            }
        response.update(
            min_gpu_budget=self.config.min_gpu_budget,
            max_gpu_budget=self.config.max_gpu_budget,
        )
        return response

    async def get_min_endpoints(self) -> dict[str, object]:
        """Return the active endpoint floors and GPU budgets."""

        async with self._bounded_config_lock():
            return self._min_endpoint_response()

    def validate_runtime_candidate(self, candidate: PlannerConfig) -> None:
        errors = runtime_candidate_errors(candidate, self._build_worker_capabilities())
        if self._live_retune is not None:
            errors.extend(live_retune_sla_errors(self.config, candidate))
        if errors:
            raise ValueError("; ".join(errors))
        self._reconfigurable_engine()

    def _reconfigurable_engine(self) -> ReconfigurableEngineProtocol:
        engine = self._ensure_engine()
        if not isinstance(engine, ReconfigurableEngineProtocol):
            raise ValueError("this engine does not support runtime reconfiguration")
        return engine

    def apply_runtime_candidate(
        self,
        candidate: PlannerConfig,
        fields: Iterable[str],
        predictor: BuiltinLoadPredict | None,
    ) -> None:
        engine = self._reconfigurable_engine()
        engine.apply_runtime_configuration(candidate, fields, predictor)
        self._config_generation += 1
        self.prometheus_metrics.sla_target_ttft_ms.set(self.config.ttft_ms)
        self.prometheus_metrics.sla_target_itl_ms.set(self.config.itl_ms)
        self._sync_fpm_max_age()
        logger.info(
            "Activated planner configuration revision %d", self._config_generation
        )

    def _sync_fpm_max_age(self) -> None:
        """Keep the live FPM freshness window at three load intervals after a
        runtime change of ``load_adjustment_interval_seconds``; the
        subscribers keep their samples."""
        provider = getattr(self.environment, "fpm_provider", None)
        setter = getattr(provider, "set_max_fpm_age_seconds", None)
        if not callable(setter):
            return
        age = self.config.fpm_max_age_seconds
        if getattr(provider, "max_fpm_age_seconds", None) != age:
            setter(age)
            logger.info("FPM freshness window is now %.1fs", age)

    def retune_decision_persisted(self, decision: RetuneDecision) -> None:
        """Apply a persisted live retune decision's Planner fields
        (``LiveRetuneHost``).

        In the background, through ``PlannerReconfiguration.apply_decision``,
        the control API's two-phase path. The supervisor calls this only once
        the decision is written under this process's term.
        """

        if decision.outcome != "applied" or not decision.planner_changes:
            return
        task = asyncio.create_task(
            self._apply_retune_planner_changes(decision),
            name=f"planner-retune-apply-{decision.decision_id}",
        )
        self._retune_apply_tasks.add(task)
        task.add_done_callback(self._retune_apply_tasks.discard)

    async def _apply_retune_planner_changes(self, decision: RetuneDecision) -> None:
        changes = dict(decision.planner_changes)
        try:
            await self.reconfiguration.apply_decision(
                changes, decision.predictor_warmup
            )
            logger.info(
                "Retune %s applied planner changes %s",
                decision.decision_id,
                changes,
            )
        except Exception:
            logger.exception(
                "Retune %s could not apply planner changes %s; the Planner keeps "
                "its configuration",
                decision.decision_id,
                changes,
            )
            controller = getattr(self._engine, "retune_controller", None)
            if controller is not None:
                controller.discard_planner_changes(changes)

    @asynccontextmanager
    async def _bounded_config_lock(self) -> AsyncIterator[None]:
        """Acquire the tick decision lock or ask the caller to retry."""

        try:
            await asyncio.wait_for(
                self._config_lock.acquire(), timeout=_CONFIG_LOCK_TIMEOUT_SECONDS
            )
        except TimeoutError:
            raise _MinimumEndpointUnavailableError(
                "planner decision in progress; retry the request"
            ) from None
        try:
            yield
        finally:
            self._config_lock.release()

    async def patch_min_endpoints(self, updates: dict[str, int]) -> dict[str, object]:
        """Atomically validate and apply a mode-shaped runtime update."""

        endpoint_fields = {
            "disagg": {"prefill_min_endpoint", "decode_min_endpoint"},
            "prefill": {"prefill_min_endpoint"},
            "decode": {"decode_min_endpoint"},
            "agg": {"min_endpoint"},
        }[self.config.mode]
        allowed_fields = endpoint_fields | {"min_gpu_budget", "max_gpu_budget"}
        inactive_fields = sorted(set(updates) - allowed_fields)
        if inactive_fields:
            raise _MinimumEndpointValidationError(
                f"fields are not active in mode='{self.config.mode}': "
                + ", ".join(inactive_fields)
            )

        # Linearize configuration updates with effect admission. A patch that
        # wins this lock invalidates the old generation before any remote task
        # is created; an effect that wins is already admitted before the patch.
        async with self._effect_admission_lock:
            async with self._bounded_config_lock():
                (
                    prefill_min_endpoint,
                    decode_min_endpoint,
                ) = self.config.active_min_endpoints()
                min_gpu_budget = self.config.min_gpu_budget
                max_gpu_budget = self.config.max_gpu_budget
                if "prefill_min_endpoint" in updates:
                    prefill_min_endpoint = updates["prefill_min_endpoint"]
                if "decode_min_endpoint" in updates:
                    decode_min_endpoint = updates["decode_min_endpoint"]
                if "min_endpoint" in updates:
                    decode_min_endpoint = updates["min_endpoint"]
                if "min_gpu_budget" in updates:
                    min_gpu_budget = updates["min_gpu_budget"]
                if "max_gpu_budget" in updates:
                    max_gpu_budget = updates["max_gpu_budget"]

                errors = self._runtime_configuration_errors(
                    prefill_min_endpoint,
                    decode_min_endpoint,
                    min_gpu_budget,
                    max_gpu_budget,
                )
                if errors:
                    raise _MinimumEndpointValidationError("; ".join(errors))

                before = self._min_endpoint_response()
                for field, value in updates.items():
                    setattr(self.config, field, value)
                self._config_generation += 1
                after = self._min_endpoint_response()
                logger.info(
                    "Updated planner runtime configuration: %s -> %s", before, after
                )
                return after

    def _runtime_namespace(self) -> str:
        return self.environment.runtime_namespace()

    def _required_worker_info(self, component: SubComponentType) -> "WorkerInfo":
        state = self.environment.deployment_state()
        info = (
            state.prefill.info
            if component == SubComponentType.PREFILL
            else state.decode.info
        )
        if info is None:
            raise RuntimeError(f"Missing worker info for {component.value}")
        return info

    def _ensure_engine(self) -> EngineProtocol:
        if self._engine is not None:
            return self._engine
        # Deliberately lazy: importing planner core should not load the plugin stack.
        from dynamo.planner.plugins.builtins.observe import EnvironmentObservePlugin
        from dynamo.planner.plugins.orchestrator.engine_adapter import (
            OrchestratorEngineAdapter,
        )

        live_retune = self._live_retune
        self._engine = OrchestratorEngineAdapter(
            self.config,
            self._build_worker_capabilities(),
            observe_plugin=EnvironmentObservePlugin(
                self.environment,
                require_prefill=self.require_prefill,
                require_decode=self.require_decode,
            ),
            retune_inputs=(
                None if live_retune is None else live_retune.retune_inputs()
            ),
            retune_hooks=None if live_retune is None else live_retune.hooks(),
        )
        return self._engine

    async def _install_benchmark_fpms(
        self,
        *,
        prefill_fpms=None,
        decode_fpms=None,
        agg_fpms=None,
    ) -> None:
        # Keep the orchestrator dependency aligned with lazy engine construction.
        from dynamo.planner.plugins.orchestrator.engine_adapter import (
            OrchestratorEngineAdapter,
        )

        engine = self._ensure_engine()
        assert isinstance(engine, OrchestratorEngineAdapter)
        await engine.bootstrap_from_fpms(
            prefill_fpms=prefill_fpms,
            decode_fpms=decode_fpms,
            agg_fpms=agg_fpms,
            historical_traffic=self._load_predictor_warmup_observations(),
        )

    def _load_predictor_warmup_observations(
        self,
    ) -> Optional[list[TrafficObservation]]:
        if self.config.load_predictor_warmup_trace is None:
            return None
        return extract_traffic_observations_from_trace(
            self.config.load_predictor_warmup_trace,
            self.config.throughput_adjustment_interval_seconds,
        )

    async def _bootstrap_engine_plugins_if_needed(self) -> None:
        # Keep the orchestrator dependency aligned with lazy engine construction.
        from dynamo.planner.plugins.orchestrator.engine_adapter import (
            OrchestratorEngineAdapter,
        )

        engine = self._ensure_engine()
        if isinstance(engine, OrchestratorEngineAdapter):
            if engine.plugins_bootstrapped:
                return
            await engine.bootstrap_plugins(
                historical_traffic=self._load_predictor_warmup_observations()
            )

    async def _bootstrap_regression(self) -> None:
        pass

    async def _refresh_and_update_capabilities(self) -> None:
        old_state = self.environment.deployment_state().clone()
        await self.environment.refresh()
        new_state = self.environment.deployment_state().clone()
        if not util.deployment_state_changed(
            old_state,
            new_state,
            self.require_prefill,
            self.require_decode,
        ):
            return
        update_engine_capabilities = getattr(self._engine, "update_capabilities", None)
        if callable(update_engine_capabilities):
            update_engine_capabilities(self._build_worker_capabilities())

    async def _collect_traffic(self) -> Optional[TrafficObservation]:
        return await self.environment.collect_traffic()

    async def _refresh_live_signals(self, engine: EngineProtocol) -> None:
        """Bring the frontend series of the ``burst_scaling`` options up to
        date and hand them to the engine. Nothing to do while every option
        that reads them is off. A failure leaves the series as they were:
        they turn stale and the options stand down."""
        attach = getattr(engine, "attach_live_signals", None)
        refresh = getattr(self.environment, "refresh_live_signals", None)
        if attach is None or refresh is None:
            return
        if not self.config.reads_frontend_series():
            attach(None)
            return
        try:
            attach(await refresh())
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Burst-scaling signal refresh failed")

    async def _collect_kv_hit_rate_observation(
        self, duration_s: float
    ) -> Optional[TrafficObservation]:
        return await self.environment.collect_kv_hit_rate_observation(duration_s)

    def _collect_fpm(self) -> FpmObservations:
        return self.environment.collect_fpm()

    def _emit_observed_traffic_metrics(self) -> None:
        if self.prometheus_port == 0:
            return
        m = self.environment.metrics_state()
        if not m.is_valid():
            return
        # ``is_valid`` enforces these invariants, but mypy cannot narrow
        # dataclass fields through a separate predicate method.
        assert m.ttft is not None
        assert m.itl is not None
        assert m.num_req is not None
        assert m.request_duration is not None
        assert m.isl is not None
        assert m.osl is not None
        self.prometheus_metrics.observed_ttft_ms.set(m.ttft)
        self.prometheus_metrics.observed_itl_ms.set(m.itl)
        self.prometheus_metrics.observed_requests_per_second.set(
            m.num_req / self.config.throughput_adjustment_interval_seconds
        )
        self.prometheus_metrics.observed_request_duration_seconds.set(
            m.request_duration
        )
        self.prometheus_metrics.observed_input_sequence_tokens.set(m.isl)
        self.prometheus_metrics.observed_output_sequence_tokens.set(m.osl)

    def _emit_per_engine_fpm(self, observations: FpmObservations) -> None:
        def labels_for(worker_id: str, dp_rank: int) -> dict[str, str]:
            if observations.has_discovery_worker_ids:
                worker_id = format(int(worker_id), "x")
            return {"worker_id": worker_id, "dp_rank": str(dp_rank)}

        pm = self.prometheus_metrics
        pm.engine_queued_prefill_tokens.clear()
        pm.engine_queued_decode_kv_tokens.clear()
        pm.engine_inflight_decode_kv_tokens.clear()

        for (wid, dp), fpm in (observations.prefill or {}).items():
            pm.engine_queued_prefill_tokens.labels(**labels_for(wid, dp)).set(
                fpm.queued_requests.sum_prefill_tokens
            )

        for (wid, dp), fpm in (observations.decode or {}).items():
            labels = labels_for(wid, dp)
            pm.engine_queued_decode_kv_tokens.labels(**labels).set(
                fpm.queued_requests.sum_decode_kv_tokens
            )
            pm.engine_inflight_decode_kv_tokens.labels(**labels).set(
                fpm.scheduled_requests.sum_decode_kv_tokens
            )

    async def _collect_worker_counts(self) -> WorkerCounts:
        state = self.environment.deployment_state()
        return WorkerCounts(
            ready_num_prefill=(
                state.prefill.replicas.active if self.require_prefill else None
            ),
            ready_num_decode=(
                state.decode.replicas.active if self.require_decode else None
            ),
            expected_num_prefill=(
                state.prefill.replicas.expected if self.require_prefill else None
            ),
            expected_num_decode=(
                state.decode.replicas.expected if self.require_decode else None
            ),
            prefill_scaling_in_progress=(
                self.require_prefill and state.prefill.replicas.scaling
            ),
            decode_scaling_in_progress=(
                self.require_decode and state.decode.replicas.scaling
            ),
            pending_num_prefill=state.prefill.replicas.pending_startup,
            pending_num_decode=state.decode.replicas.pending_startup,
        )

    async def _gather_tick_input(self, tick: ScheduledTick) -> TickInput:
        now = time.time()
        traffic = None
        worker_counts = None
        fpm_obs = None
        batch = None
        request_flow = None

        if tick.need_traffic_metrics:
            if tick.use_full_traffic_metrics:
                traffic = await self._collect_traffic()
                # Flow of the window the pull covered, also without a traffic
                # observation; the window ends at the time taken before the pull.
                request_flow = self.environment.metrics_state().request_flow(now)
            else:
                traffic = await self._collect_kv_hit_rate_observation(
                    tick.traffic_metrics_duration_s
                )
        if tick.need_worker_fpm:
            fpm_obs = self._collect_fpm()
        if tick.need_batch_scheduling:
            try:
                batch = await self.environment.collect_batch_scheduling()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Batch scheduling observation failed; continuing fail-closed"
                )
        if tick.need_worker_states:
            capacity_available = True
            if tick.need_batch_scheduling:
                try:
                    await self.environment.refresh_replica_state()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    capacity_available = False
                    logger.exception(
                        "Post-batch worker-state refresh failed; continuing "
                        "with capacity missing"
                    )
            if capacity_available:
                worker_counts = await self._collect_worker_counts()
        if tick.need_batch_scheduling:
            now = time.time()
        return TickInput(
            now_s=now,
            traffic=traffic,
            worker_counts=worker_counts,
            fpm_observations=fpm_obs,
            batch=batch,
            request_flow=request_flow,
        )

    async def _observe_tick(
        self, engine: EngineProtocol, tick: ScheduledTick
    ) -> TickInput:
        observe = getattr(engine, "observe", None)
        if callable(observe):
            return await observe(tick, time.time())
        return await self._gather_tick_input(tick)

    def _publish_observation_metrics(self, tick_input: TickInput) -> None:
        if tick_input.traffic is not None:
            self._emit_observed_traffic_metrics()
        if tick_input.fpm_observations is not None and self.prometheus_port != 0:
            self._emit_per_engine_fpm(tick_input.fpm_observations)

    async def _apply_effects(self, effects: PlannerEffects) -> None:
        pass

    async def _apply_submitted_effects(self, effects: PlannerEffects) -> None:
        """Apply one admitted drain-and-scaling decision in safety order."""

        if effects.batch_drain_limits and not self.config.advisory:
            await self.environment.apply_batch_drain_limits(effects.batch_drain_limits)
        await self._apply_effects(effects)

    def _effect_submission_done(self, task: asyncio.Task[None]) -> None:
        if self._effect_submission_task is not task:
            return
        if task.cancelled():
            self._mark_effect_submission_unknown("submission task was cancelled")
            return
        exception = task.exception()
        if exception is None:
            self._effect_submission_task = None
            return
        self._mark_effect_submission_unknown(
            f"submission failed: {exception}", exception
        )

    def _mark_effect_submission_unknown(
        self, reason: str, exception: Optional[BaseException] = None
    ) -> None:
        if self._effect_submission_outcome_unknown is not None:
            return
        self._effect_submission_outcome_unknown = reason
        logger.error(
            "Planner effect submission outcome is unknown (%s). Automatic "
            "effect submission is disabled until the Planner is restarted; "
            "verify the deployment state before restarting to avoid duplicating "
            "an action that the remote service may already have applied.",
            reason,
            exc_info=(
                (type(exception), exception, exception.__traceback__)
                if exception is not None
                else None
            ),
        )

    async def _submit_effects(
        self, effects: PlannerEffects, config_generation: int
    ) -> None:
        """Submit at most one effect without cancelling an unacknowledged request."""

        async with self._effect_admission_lock:
            if self._effect_submission_outcome_unknown is not None:
                if not self._effect_submission_hold_logged:
                    logger.error(
                        "Holding planner effects because a previous submission outcome "
                        "is unknown; runtime configuration remains available, but "
                        "automatic submission requires a Planner restart after the "
                        "deployment state is verified"
                    )
                    self._effect_submission_hold_logged = True
                return

            pending = self._effect_submission_task
            if pending is not None:
                if not pending.done():
                    logger.warning(
                        "Skipping planner effect submission while the previous request "
                        "is still awaiting acknowledgement"
                    )
                    return
                if pending.cancelled():
                    self._mark_effect_submission_unknown(
                        "submission task was cancelled"
                    )
                    return
                exception = pending.exception()
                if exception is not None:
                    self._mark_effect_submission_unknown(
                        f"submission failed: {exception}", exception
                    )
                    return
                self._effect_submission_task = None

            async with self._config_lock:
                if config_generation != self._config_generation:
                    logger.info(
                        "Discarding planner effects computed at runtime config generation "
                        "%d; current generation is %d",
                        config_generation,
                        self._config_generation,
                    )
                    return

                # Creating the remote task is the admission point. PATCH uses
                # the same outer lock, so no update can linearize between the
                # generation check and admission.
                task = asyncio.create_task(self._apply_submitted_effects(effects))
                self._effect_submission_task = task
                task.add_done_callback(self._effect_submission_done)

        try:
            await asyncio.wait_for(
                asyncio.shield(task), timeout=_EFFECT_SUBMISSION_WAIT_SECONDS
            )
        except TimeoutError:
            logger.warning(
                "Planner effect submission is still awaiting acknowledgement "
                "after %.1fs; runtime configuration remains available and no "
                "second effect will be submitted until it completes",
                _EFFECT_SUBMISSION_WAIT_SECONDS,
            )
        else:
            if self._effect_submission_task is task:
                self._effect_submission_task = None

    def _current_worker_counts(self) -> tuple[int, int]:
        """Best-known current (prefill, decode) ready worker counts.

        Reads ``self._last_worker_counts``, cached each tick in ``run()`` from
        the tick input — the count source the orchestrator engine exposes.
        Returns ``(0, 0)`` before the first worker-state tick populates it.
        Consumed by ``_log_decision_summary``.
        """
        if self._last_worker_counts is not None:
            return (
                self._last_worker_counts.ready_num_prefill or 0,
                self._last_worker_counts.ready_num_decode or 0,
            )
        return 0, 0

    def _publish_power_budget_metrics(self, num_p: int, num_d: int) -> None:
        """Emit power-budget gauges from DGD-resolved caps (read-only observe path).

        Per-replica watts come from the cached deployment state
        (``power_watts_per_replica``, resolved once from operator-projected DGD
        component status during Planner startup), so this performs no
        apiserver I/O and never blocks the tick loop. DGD admission rejects
        changes to the cached power tuple; changing it requires replacing the
        DGD and starting a new Planner. These gauges are advisory
        observability; the projected power budget (over the requested caps,
        not the effective hardware draw) is applied separately by the final
        budget clamp.

        The projection gauges are published only once every required role has
        a resolved per-replica watt value and the total budget is a positive
        integer; the typed parser and Pydantic keep these integral, so there
        is no NaN to clamp.
        """
        if self.prometheus_port == 0 or not self.config.enable_power_awareness:
            return
        pm = self.prometheus_metrics
        state = self.environment.deployment_state()

        budget = self.config.total_gpu_power_limit
        if budget is None or budget <= 0:
            # Startup validation already requires budget > 0; guard here so a
            # degenerate value can never publish a divide-by-zero utilization.
            return

        p_watts = state.prefill.power_watts_per_replica
        d_watts = state.decode.power_watts_per_replica
        if (self.require_prefill and p_watts is None) or (
            self.require_decode and d_watts is None
        ):
            if not self._power_projected_zero_warned:
                logger.warning(
                    "power_projected_watts not published: per-replica watts "
                    "unresolved (prefill=%s, decode=%s). Caps were not "
                    "available in current DGD component status.",
                    p_watts,
                    d_watts,
                )
                self._power_projected_zero_warned = True
            return

        projected = num_p * (p_watts or 0) + num_d * (d_watts or 0)
        pm.power_budget_total_watts.set(budget)
        pm.power_projected_watts.set(projected)
        pm.power_budget_utilization.set(projected / budget)

    async def _apply_scaling_targets(
        self, targets: list[TargetReplica], blocking: bool = False
    ) -> None:
        if self.config.advisory or not targets:
            return
        await self.environment.apply_scaling(targets, blocking=blocking)

    def _log_decision_summary(self, effects: PlannerEffects) -> None:
        """Log a one-line summary of the scaling decision after each tick.

        Current worker counts come from ``_current_worker_counts`` — the
        cached ``self._last_worker_counts`` set in ``run()``.
        """
        decision = effects.scale_to
        diag = effects.diagnostics

        current_p, current_d = self._current_worker_counts()
        if self._last_worker_counts is not None:
            current_p += self._last_worker_counts.pending_num_prefill
            current_d += self._last_worker_counts.pending_num_decode

        rec_p = decision.num_prefill if decision else None
        rec_d = decision.num_decode if decision else None

        delta_p = (rec_p - current_p) if rec_p is not None else 0
        delta_d = (rec_d - current_d) if rec_d is not None else 0

        if decision is None or (delta_p == 0 and delta_d == 0):
            action = "hold"
        elif (delta_p > 0 or delta_d > 0) and (delta_p < 0 or delta_d < 0):
            action = "rebalance"
        elif delta_p > 0 or delta_d > 0:
            action = "scale_up"
        else:
            action = "scale_down"

        logger.info(
            "[summary] %s | current: prefill=%d decode=%d | "
            "recommended: prefill=%s decode=%s (delta: %+d / %+d) | "
            "load_reason=%s throughput_reason=%s | "
            "est_ttft=%.1fms est_itl=%.1fms",
            action.upper(),
            current_p,
            current_d,
            rec_p if rec_p is not None else "-",
            rec_d if rec_d is not None else "-",
            delta_p,
            delta_d,
            diag.load_decision_reason or "n/a",
            diag.throughput_decision_reason or "n/a",
            diag.estimated_ttft_ms or 0,
            diag.estimated_itl_ms or 0,
        )

    def _publish_inventory_and_gpu_hours(self, tick_input: TickInput) -> None:
        if tick_input.worker_counts is None:
            return
        num_p = tick_input.worker_counts.ready_num_prefill or 0
        num_d = tick_input.worker_counts.ready_num_decode or 0

        now = tick_input.now_s
        state = self.environment.deployment_state()
        prefill_gpus = state.prefill.gpus_per_replica or state.prefill.num_gpus or 0
        decode_gpus = state.decode.gpus_per_replica or state.decode.num_gpus or 0
        if self._last_gpu_hours_update_ts is not None:
            dt_s = max(0.0, now - self._last_gpu_hours_update_ts)
            self._cumulative_gpu_hours += (
                (num_p * prefill_gpus + num_d * decode_gpus) * dt_s / 3600.0
            )
        self._last_gpu_hours_update_ts = now

        if self.prometheus_port == 0:
            return
        self.prometheus_metrics.num_prefill_replicas.set(num_p)
        self.prometheus_metrics.num_decode_replicas.set(num_d)
        self.prometheus_metrics.gpu_hours.set(self._cumulative_gpu_hours)
        self._publish_power_budget_metrics(num_p, num_d)

    @staticmethod
    def _set_if_observed(gauge, value: Optional[float]) -> None:
        """None = no new observation this tick -> leave the gauge unchanged.

        A concrete value (including 0.0) = asserted observation -> publish it.
        Mirrors the set/unset semantics documented on ``PredictionData``.
        """
        if value is not None:
            gauge.set(value)

    def _report_diagnostics(self, tick: ScheduledTick, diag: TickDiagnostics) -> None:
        if self.prometheus_port == 0:
            return
        pm = self.prometheus_metrics
        interval = self.config.throughput_adjustment_interval_seconds

        self._set_if_observed(pm.estimated_ttft_ms, diag.estimated_ttft_ms)
        self._set_if_observed(pm.estimated_itl_ms, diag.estimated_itl_ms)

        if tick.run_load_scaling:
            pm.load_scaling_decision.state(diag.load_decision_reason or "unset")

        # Predicted-load / engine-capacity gauges: ``PredictionData`` supports
        # partial predictions, so each gauge is gated on its own diagnostic --
        # a tick that asserts only some fields must not zero the others. Fields
        # are nulled by _reset_diag() at every tick start, so `is not None`
        # means "produced this tick" (builtin throughput loop or an
        # independently-scheduled PREDICT plugin).
        self._set_if_observed(
            pm.predicted_requests_per_second,
            (
                diag.predicted_num_req / interval
                if diag.predicted_num_req is not None and interval > 0
                else None
            ),
        )
        self._set_if_observed(pm.predicted_input_sequence_tokens, diag.predicted_isl)
        self._set_if_observed(pm.predicted_output_sequence_tokens, diag.predicted_osl)
        self._set_if_observed(
            pm.engine_prefill_capacity_requests_per_second, diag.engine_rps_prefill
        )
        self._set_if_observed(
            pm.engine_decode_capacity_requests_per_second, diag.engine_rps_decode
        )
        # The throughput-decision enum stays gated on the builtin throughput
        # cadence: it reflects a builtin-loop decision, not a plugin prediction.
        if tick.run_throughput_scaling:
            pm.throughput_scaling_decision.state(
                diag.throughput_decision_reason or "unset"
            )

    @staticmethod
    def _should_emit_tick_diagnostics(
        tick: ScheduledTick, effects: PlannerEffects
    ) -> bool:
        diag = effects.diagnostics
        return (
            tick.run_load_scaling
            or tick.run_throughput_scaling
            or tick.run_fleet_policy
            or effects.scale_to is not None
            or bool(effects.batch_drain_limits)
            or bool(diag.audit_events)
            or bool(diag.short_circuit_reason)
        )

    async def _run_one_tick(
        self, engine: EngineProtocol, tick: ScheduledTick
    ) -> ScheduledTick:
        """Execute one complete environment-to-scaling planner tick."""
        await self._refresh_and_update_capabilities()
        await self._refresh_live_signals(engine)
        tick_input = await self._observe_tick(engine, tick)
        self._publish_observation_metrics(tick_input)
        self._publish_inventory_and_gpu_hours(tick_input)
        if tick_input.worker_counts is not None:
            self._last_worker_counts = tick_input.worker_counts

        # Snapshot the runtime configuration generation with the decision. The
        # external submission does not hold this lock: it may await a remote
        # response indefinitely, while GET/PATCH must remain available.
        async with self._config_lock:
            config_generation = self._config_generation
            effects = await engine.tick(tick, tick_input)
        if self._live_retune is not None:
            # Retune decisions go to the live supervisor's outbox, which
            # persists them before actuating routers and before calling back
            # retune_decision_persisted for the Planner fields; _apply_effects
            # never sees router parameters.
            try:
                self._live_retune.on_effects(effects)
            except Exception:
                logger.exception("Live retune failed to take the tick's effects")
        await self._submit_effects(effects, config_generation)
        emit_diagnostics = self._should_emit_tick_diagnostics(tick, effects)
        if emit_diagnostics:
            self._report_diagnostics(tick, effects.diagnostics)
            self._log_decision_summary(effects)

        if self._recorder.enabled and emit_diagnostics:
            try:
                self._recorder.record(
                    tick_input,
                    effects,
                    self.environment.metrics_state(),
                    self._cumulative_gpu_hours,
                )
                if self._recorder.should_generate_report(tick_input.now_s):
                    self._recorder.generate_report()
            except Exception as exc:
                logger.error("Diagnostics report failed: %s", exc)

        assert effects.next_tick is not None
        return effects.next_tick

    async def run(self) -> None:
        engine = self._ensure_engine()
        next_tick = engine.initial_tick(time.time())
        tick_generation = self._config_generation

        try:
            while True:
                if tick_generation != self._config_generation:
                    # An activation since the pending tick was planned may
                    # change which loops it runs and what it pulls.
                    tick_generation = self._config_generation
                    if isinstance(engine, ReconfigurableEngineProtocol):
                        next_tick = engine.next_scheduled_tick()
                # Read every iteration: a runtime reconfiguration may change
                # the load interval.
                poll_interval = self.config.load_adjustment_interval_seconds / 10
                gpu_shape_retry_interval = min(
                    max(poll_interval, _GPU_SHAPE_RETRY_MIN_SECONDS),
                    _GPU_SHAPE_RETRY_MAX_SECONDS,
                )
                now = time.time()
                if now < next_tick.at_s:
                    await asyncio.sleep(min(next_tick.at_s - now, poll_interval))
                    continue

                try:
                    next_tick = await self._run_one_tick(engine, next_tick)
                except GPUShapeUnavailableError as exc:
                    logger.warning(
                        "Skipping planner tick until the operator publishes a current GPU shape: %s; retrying in %.1fs",
                        exc,
                        gpu_shape_retry_interval,
                    )
                    await asyncio.sleep(gpu_shape_retry_interval)
        finally:
            await self._shutdown_runtime()
