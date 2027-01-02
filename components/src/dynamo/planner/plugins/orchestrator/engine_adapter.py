# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``OrchestratorEngineAdapter`` — production ``EngineProtocol`` adapter
for the plugin chain.

Wraps ``LocalPlannerOrchestrator`` behind the same ``initial_tick`` /
``tick`` / ``shutdown`` interface consumed by ``NativePlannerBase``.

Architecture invariant: PipelineContext is the only input channel
--------------------------------------------------------------------
All plugins — both in-process builtins and external gRPC plugins —
receive their per-tick inputs through
``PipelineContext.observations`` exclusively. There is **no**
``prime_tick(...)`` side-channel, ``self._last_fpm``-style stash,
or any other path that delivers observation data to a plugin instance
outside of the stage RPC.

This invariant ensures:
  * Plugin API is uniform across in-process and over-wire transports.
  * Adding a new observation field requires touching one schema
    (``ObservationData``), not two delivery paths.
  * Builtin plugins and external plugins receive byte-identical input,
    so public plugin behavior can be tested against the same context shape.

Internal responsibilities
-------------------------

1. **Tick lifecycle cadence tracking**:
   Owns the single ``scale_interval_seconds`` pipeline cadence. Plugin
   ``execution_interval_seconds`` values decide which builtins or external
   plugins fire on each pipeline tick.
2. **TickInput → PipelineContext bridge**:
   Extracts ``traffic`` into ``TrafficMetrics``, ``worker_counts``
   (counts + scaling-in-progress flags) into ``WorkerState``, and
   per-engine FPM observations into ``FpmData`` (msgspec/msgpack-
   encoded, keyed by ``"<worker_id>/<dp_rank>"``), plus generic batch
   scheduling observations into ``BatchSchedulingData`` on
   ``ObservationData``.
   External plugins declaring ``needs=["observations.fpm"]`` receive
   the FPM map; an empty/absent submap means "no FPM this tick".
3. **FPM regression observation**:
   Before load-cadence ticks, feeds FPM into the shared scaling-state
   regression models. This is a planner-internal regression-fit path,
   distinct from delivering FPM to plugins that request
   ``observations.fpm``.
4. **Request flow observation**:
   Feeds ``TickInput.request_flow`` into the shared scaling state for the
   load gates. Planner-internal like the FPM regression path: not part of
   ``ObservationData``, no plugin receives it.
5. **PipelineOutcome → PlannerEffects projection**:
   Reads the orchestrator's ``final_proposal.targets``, detects "no
   change" against ``worker_counts``, applies final component minimum / GPU
   budget invariants, and projects to
   ``PlannerEffects.scale_to`` and fills diagnostics from the shared
   scaling state.

Bootstrap API
-------------

``install_regressions`` + ``bootstrap_plugins`` mirror
``LocalPlannerOrchestrator``'s equivalents but are exposed on the
adapter so callers (mode subclasses) have a single entry point.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Optional, Sequence

from dynamo.common.forward_pass_metrics import encode as _encode_fpm_record
from dynamo.planner.config.planner_config import PlannerConfig, resolve_min_endpoint
from dynamo.planner.monitoring.signal_health import PlannerSignalHealth

if TYPE_CHECKING:
    import grpc.aio

    from dynamo.planner.retune.controller import RetuneController
    from dynamo.planner.retune.live.contracts import HarvestAllowed, LaunchGate

from dynamo.planner.core.batch_policy import plan_batch_schedule
from dynamo.planner.core.budget import (
    apply_power_budget,
    bounds_for_total,
    compute_tolerance,
    proportional_clamp_pair,
    proportional_clamp_single,
)
from dynamo.planner.core.state_machine import PlannerScalingState
from dynamo.planner.core.types import (
    BatchDrainLimitDecision,
    BatchSchedulingObservation,
    FpmObservations,
    PlannerEffects,
    RetuneInputs,
    ScalingDecision,
    ScheduledTick,
    TickInput,
    TrafficObservation,
    WorkerCapabilities,
    WorkerCounts,
)
from dynamo.planner.plugins.builtins import (
    BuiltinAgentPropose,
    BuiltinLoadPredict,
    BuiltinLoadPropose,
    BuiltinMpcPropose,
    BuiltinThroughputPropose,
)
from dynamo.planner.plugins.builtins.observe import (
    EnvironmentObserver,
    ObserveStageRequest,
)
from dynamo.planner.plugins.clock import Clock, VirtualClock, WallClock
from dynamo.planner.plugins.merge import type_aware_merge
from dynamo.planner.plugins.merge.types import ComponentKey
from dynamo.planner.plugins.orchestrator.orchestrator import LocalPlannerOrchestrator
from dynamo.planner.plugins.orchestrator.pipeline import PipelineOutcome
from dynamo.planner.plugins.registry.auth import AllowUnauthenticatedAuth
from dynamo.planner.plugins.registry.circuit_breaker import CircuitBreaker
from dynamo.planner.plugins.registry.config import build_auth_validator
from dynamo.planner.plugins.registry.server import PluginRegistryServer
from dynamo.planner.plugins.scheduler import PluginScheduler
from dynamo.planner.plugins.transport.config import make_transport_for_endpoint
from dynamo.planner.plugins.types import (
    BatchDispatcherFeedback as BatchDispatcherFeedbackData,
)
from dynamo.planner.plugins.types import BatchJobDemand as BatchJobDemandData
from dynamo.planner.plugins.types import (
    BatchSchedulingData,
    ComponentTarget,
    FpmData,
    ObservationData,
    OverrideResult,
    OverrideType,
    PipelineContext,
)
from dynamo.planner.plugins.types import PoolTrafficDemand as PoolTrafficDemandData
from dynamo.planner.plugins.types import TrafficMetrics, WorkerState
from dynamo.planner.reconfiguration import (
    SCALING_POLICY_FIELDS,
    predictor_rebuild_required,
)

log = logging.getLogger(__name__)

_POLICY_BUILTINS = {"mpc_scaling": "mpc_propose", "agent_scaling": "agent_propose"}


@dataclass(frozen=True)
class RetuneHooks:
    """Live retune hooks a planner host hands every retune controller.

    ``sweep_fn(request, *, cancel, abort)`` runs one sweep (the DGDR
    executor); ``launch_gate`` and ``harvest_allowed`` are the live
    supervisor's predicates (see ``retune.controller``); ``phase_s`` is the
    epoch phase the window schedule is anchored at. Replay passes no hooks.
    """

    sweep_fn: Callable[..., Any]
    launch_gate: LaunchGate
    harvest_allowed: HarvestAllowed
    phase_s: float = 0.0


def _no_sweep() -> None:
    """Queued behind the live sweeps by ``retune_sweeps_done``."""


class OrchestratorEngineAdapter:
    """``EngineProtocol``-compatible wrapper around the builtin plugin chain.

    Lifecycle:

    1. ``OrchestratorEngineAdapter(config, capabilities)`` — builds
       orchestrator + local-planner builtins + registers them.
    2. ``install_regressions(prefill=, decode=, agg=)`` — fill the
       orchestrator's shared regression store.
    3. ``await bootstrap_plugins(historical_traffic=)`` — warm predictor
       + fire plugin Bootstrap RPCs.
    4. ``initial_tick(start_s)`` — get the first scheduled tick.
    5. ``await tick(scheduled_tick, tick_input)`` — repeatedly.
    6. ``await shutdown()`` — release plugin transports.

    When ``config.retune`` is set, the adapter also owns a
    ``RetuneController`` built from ``retune_inputs``: ``initial_tick``
    anchors its window schedule, every ``tick`` runs it after the plugin
    pipeline, and ``shutdown`` closes it.

    A live host also passes ``retune_hooks``. Live, missing
    ``retune_inputs`` (the frontend's startup router config does not satisfy
    the retune premises) or a controller that fails construction leaves the
    adapter in a disabled state, retune configured but no controller,
    instead of failing the planner; ``replace_retune`` later installs or
    removes a controller without rebuilding the engine.
    """

    def __init__(
        self,
        config: PlannerConfig,
        capabilities: WorkerCapabilities,
        *,
        observe_plugin: Optional[EnvironmentObserver] = None,
        clock: Optional[Clock] = None,
        retune_inputs: Optional[RetuneInputs] = None,
        retune_hooks: Optional[RetuneHooks] = None,
    ) -> None:
        self._config = config
        self._capabilities = capabilities
        self._observe_plugin = observe_plugin
        # Clock is shared with all sub-components (CircuitBreaker,
        # PluginRegistryServer, PluginScheduler, LocalPlannerOrchestrator).
        # Default ``WallClock`` is correct for production / K8s smoke
        # where ``tick_input.now_s`` already tracks wall-clock.
        # Replay paths pass a ``VirtualClock`` and call
        # ``advance_clock_to(tick_input.now_s)`` on each tick so plugin
        # scheduler ``is_due`` checks see trace time, not real time.
        # Without this hook a fast-forward replay (1hr trace in 10s real
        # time) would leave plugins with execution_interval >> 10s
        # never re-firing after the first tick.
        self._clock: Clock = clock if clock is not None else WallClock()
        self._startup_down_candidate: Optional[
            tuple[Optional[int], Optional[int]]
        ] = None
        self._startup_down_inventory: Optional[
            tuple[Optional[int], Optional[int], int, int]
        ] = None
        self._startup_down_since = 0.0
        self._startup_down_sources: frozenset[str] = frozenset()

        # Scale_interval cadence model — pipeline fires once per
        # ``scale_interval_seconds`` regardless of individual plugin
        # cadences.  Per-plugin throttling (via
        # ``RegisteredPlugin.execution_interval_seconds``) handles
        # which plugins actually fire each tick.
        self._scale_interval: float = float(config.scheduling.scale_interval_seconds)
        # ``_last_tick_s`` is wall-epoch (matches ``tick_input.now_s`` /
        # ``ScheduledTick.at_s``).  ``_last_tick_monotonic`` is the
        # clock-domain twin used by the lazy-traffic-pull due-check
        # against ``RegisteredPlugin.last_call_at`` — which the
        # ``PluginScheduler.record_evaluation`` path stores in
        # ``self._clock.monotonic()`` domain.  Without the parallel
        # field, ``_is_due(p, _last_tick_s + scale_interval)`` would
        # compare wall-epoch against monotonic; in production
        # ``WallClock`` deployments that's ~1.7e9 vs ~1e3 — every
        # plugin reads as "due" and lazy-pull silently degenerates to
        # always-pull.  Replay path is unaffected because
        # ``VirtualClock.monotonic()`` is synchronised to
        # ``tick_input.now_s`` at the top of ``tick()``.
        self._last_tick_s: float = 0.0
        self._last_tick_monotonic: float = 0.0
        self._last_load_loop_monotonic: float = 0.0
        self._last_throughput_loop_monotonic: float = 0.0

        # Batch scheduling is a native planner decision made on every pipeline
        # tick when enabled, independent of whether any plugin is due.
        self._batch_scheduling_enabled = config.batch_scheduling.enabled
        # Emit one rollout-hold warning per continuous mid-rollout stretch;
        # reset when the deployment is stable again so the next rollout warns.
        self._power_rollout_hold_warned: bool = False

        # Plugin-framework metrics live alongside the adapter so they
        # share the orchestrator's lifecycle.  Use the default global
        # ``prometheus_client.REGISTRY`` so planner's existing
        # ``start_http_server`` on ``metric_reporting_prometheus_port``
        # picks them up automatically.  Construction is lazy-guarded: if
        # an adapter is built a second time in the same Python process
        # (replay, tests), the first construction claims the metric
        # names on REGISTRY and the second would raise "Duplicated
        # timeseries" — we tolerate that by falling back to ``None`` so
        # emission becomes a no-op instead of crashing.
        from dynamo.planner.monitoring.planner_metrics import PluginFrameworkMetrics

        self._plugin_framework_metrics: Optional[PluginFrameworkMetrics]
        try:
            self._plugin_framework_metrics = PluginFrameworkMetrics()
        except ValueError:
            # Duplicate registration (only happens in tests / repeated
            # init in one process) — metrics emission disabled, but
            # the adapter still runs normally.
            self._plugin_framework_metrics = None

        self._signal_health = PlannerSignalHealth(
            config, self._plugin_framework_metrics
        )

        # Build orchestrator + scheduler + circuit_breaker + registry.
        # All transport-shaped knobs (timeouts + wire security) live under
        # ``plugin_registration.transport``; we hand that subtree to the
        # transport factory verbatim. ``scheduling`` keeps only tick-level
        # knobs (``tick_max_duration_seconds`` etc).
        cb = CircuitBreaker(self._clock)
        transport_config = config.plugin_registration.transport
        # Live ticks run under wall-clock budgets: the whole-tick deadline
        # and the per-call timeout of in-process plugins. Under a
        # ``VirtualClock`` (replay) a tick takes no simulated time, so it runs
        # to completion: a wall-clock budget would make the simulated
        # decisions depend on host speed and load. No looser replay guard
        # replaces them, since a loaded host can outlast any bound; a retune
        # sweep still kills its candidate replays at its own timeout. gRPC
        # plugins keep their call timeout; they are remote services, outside
        # the simulation.
        wall_clock_budgets = not isinstance(self._clock, VirtualClock)

        def _factory(plugin_id, endpoint, *, in_process_instance=None):
            return make_transport_for_endpoint(
                plugin_id,
                endpoint,
                transport_config,
                in_process_instance=in_process_instance,
                in_process_timeout=wall_clock_budgets,
            )

        # Build the auth validator from config when ``trusted_sources`` is
        # set; otherwise fall back to ``AllowUnauthenticatedAuth`` so legacy
        # deployments that never configured plugin_registration still come
        # up (with the dev-mode WARN). Production manifests should populate
        # ``plugin_registration.auth.trusted_sources`` to opt in.
        auth_cfg = config.plugin_registration.auth
        if auth_cfg.trusted_sources:
            auth = build_auth_validator(auth_cfg)
        else:
            auth = AllowUnauthenticatedAuth()
        server = PluginRegistryServer(
            clock=self._clock,
            auth=auth,
            circuit_breaker=cb,
            transport_factory=_factory,
            # Honour the user-configured protocol-version range on the
            # orchestrator path.  Without this, ``planner.plugin_registration
            # .protocol_version_min/max`` was ineffective for plugins
            # registering through the gateway under the orchestrator path
            # (server defaulted to ``("1.0", "1.0")``).  Mirrors the
            # ``protocol_versions=...`` argument that
            # ``build_registry_from_config`` already passes on the
            # static-config path.
            protocol_versions=(
                config.plugin_registration.protocol_version_min,
                config.plugin_registration.protocol_version_max,
            ),
            # Phase-align ``registered_at`` to scale_interval boundary so
            # plugins with identical execution intervals fire on the same
            # pipeline tick irrespective of registration-time skew (see
            # design doc §4.3).  ``SchedulingConfig.scale_interval_seconds``
            # defaults to 5.0 — passes through unchanged on configs that
            # don't override it.
            scale_interval_seconds=config.scheduling.scale_interval_seconds,
        )
        scheduler = PluginScheduler(
            server, cb, self._clock, metrics=self._plugin_framework_metrics
        )
        self._orchestrator = LocalPlannerOrchestrator(
            registry=server,
            scheduler=scheduler,
            circuit_breaker=cb,
            clock=self._clock,
            tick_max_duration_seconds=(
                config.scheduling.tick_max_duration_seconds
                if wall_clock_budgets
                else None
            ),
            capabilities=capabilities,
            metrics=self._plugin_framework_metrics,
        )
        self._scaling_state = PlannerScalingState(config, capabilities)

        # Registration gateway lifecycle: populated lazily by
        # ``_maybe_start_gateway`` if config opts in; consumed by
        # ``shutdown``.  Default ``None`` keeps the typical (gateway
        # disabled) deployment path zero-cost.
        self._gateway_server: Optional[grpc.aio.Server] = None

        self._builtins: dict[str, object] = {}
        self._plugins_bootstrapped = False
        self._in_process_plugins_loaded = False
        self._register_builtin_plugins()
        self._retune_hooks = retune_hooks
        self._retune: Optional[RetuneController] = None
        # Live: the one sweep thread every controller generation submits to,
        # so a rebuilt controller's sweep queues behind a dropped one and two
        # generations never sweep at once.
        self._retune_executor: Optional[ThreadPoolExecutor] = None
        if retune_hooks is None or self._config.retune is None:
            self._retune = self._build_retune_controller(retune_inputs)
        elif retune_inputs is None:
            log.warning(
                "planner.retune is configured but its live premises do not "
                "hold; retune stays disabled until they do"
            )
        else:
            try:
                self._retune = self._build_retune_controller(
                    retune_inputs, generation=0
                )
            except ValueError as exc:
                # A live planner never exits on a retune premise: the
                # supervisor keeps running (to roll routers back) and may
                # install a controller later through replace_retune.
                log.error(
                    "planner.retune controller construction failed; retune "
                    "stays disabled: %s",
                    exc,
                )

    def _build_retune_controller(
        self,
        retune_inputs: Optional[RetuneInputs],
        *,
        generation: int = 0,
    ) -> Optional[RetuneController]:
        """Build the retune controller iff ``config.retune`` is set.

        The controller validates the retune setup in its constructor, so an
        invalid one fails here, at engine construction. With live hooks the
        controller gets them, ``generation`` and the adapter's shared sweep
        executor; without (replay) it is built exactly as before.
        """
        if self._config.retune is None:
            return None
        if retune_inputs is None:
            raise ValueError(
                "planner.retune requires retune inputs (the trace and pinned "
                "engine to replay); this host did not provide them"
            )
        # Local import keeps the retune stack (sweep workers, replay API) out
        # of the import chain of planners that never enable retune, and avoids
        # an import cycle through dynamo.replay, whose planner host imports
        # this module.
        from dynamo.planner.retune.controller import RetuneController

        hooks = self._retune_hooks
        if hooks is None:
            return RetuneController(
                self._config,
                retune_inputs,
                self._capabilities,
                self._clock,
                self._scale_interval,
            )
        if self._retune_executor is None:
            self._retune_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="planner-retune"
            )
        return RetuneController(
            self._config,
            retune_inputs,
            self._capabilities,
            self._clock,
            self._scale_interval,
            sweep_fn=hooks.sweep_fn,
            launch_gate=hooks.launch_gate,
            harvest_allowed=hooks.harvest_allowed,
            generation=generation,
            executor=self._retune_executor,
        )

    @property
    def retune_controller(self) -> Optional[RetuneController]:
        """The installed retune controller; ``None`` without retune or when
        a live retune is disabled."""

        return self._retune

    def replace_retune(
        self,
        retune_inputs: Optional[RetuneInputs],
        *,
        generation: int,
        now_s: float,
    ) -> None:
        """Swap the live retune controller without rebuilding the engine.

        The old controller's sweep is aborted (``drop_pending``) and the
        controller closed. With ``retune_inputs`` a new controller of
        ``generation`` is built with the same hooks and anchored at ``now_s``
        and the hooks' phase; with ``None`` the adapter stays disabled. Every
        generation submits to the adapter's one sweep thread, so the new
        controller's first sweep queues behind the old one while that still
        runs. A construction error is raised after the old controller is
        gone, leaving the adapter disabled. Callers serialize this with
        ticks (the planner's config lock).
        """
        hooks = self._retune_hooks
        if self._config.retune is None or hooks is None:
            raise RuntimeError("replace_retune requires a live retune configuration")
        old = self._retune
        self._retune = None
        if old is not None:
            try:
                old.drop_pending()
            except Exception:
                log.exception("retune controller drop_pending failed")
            try:
                old.close()
            except Exception:
                log.exception("retune controller close failed")
        if retune_inputs is None:
            log.info(
                "retune controller generation %d: disabled (premises do not hold)",
                generation,
            )
            return
        controller = self._build_retune_controller(retune_inputs, generation=generation)
        if controller is None:
            raise RuntimeError("replace_retune requires a live retune configuration")
        controller.start(now_s, hooks.phase_s)
        self._retune = controller
        log.info("retune controller generation %d installed", generation)

    def retune_sweeps_done(self) -> Optional[Future[None]]:
        """A future done once every live sweep submitted so far returned.

        The sweep thread runs one sweep at a time in submission order, so a
        no-op queued behind them completes after the last one. ``None``
        without live retune or once the engine is shut down.
        """
        executor = self._retune_executor
        if executor is None:
            return None
        try:
            return executor.submit(_no_sweep)
        except RuntimeError:  # shut down
            return None

    @property
    def plugins_bootstrapped(self) -> bool:
        return self._plugins_bootstrapped

    def attach_live_signals(self, signals: Any) -> None:
        """Hand the scaling state the frontend series the host feeds
        (``core/live_signals.py``) for the ``burst_scaling`` options; None
        detaches them."""
        self._scaling_state.live_signals = signals
        policy = self._policy_builtin()
        if policy is not None:
            policy.attach_frontend_series(signals)

    def _builtin_registrations(self) -> dict[str, dict[str, Any]]:
        """``register_internal`` arguments (without the instance) of every
        builtin the current scaling policy runs, keyed by builtin name."""
        cfg = self._config
        throughput_interval = float(cfg.throughput_adjustment_interval_seconds)
        load_interval = float(cfg.load_adjustment_interval_seconds)
        registrations: dict[str, dict[str, Any]] = {}
        if cfg.enable_throughput_scaling:
            registrations["load_predict"] = {
                "plugin_type": "predict",
                "priority": 0,
                "execution_interval_seconds": throughput_interval,
                "needs": ["observations.traffic"],
                "requires_produced_fields": [],
                "observation_window_seconds": throughput_interval,
            }
            registrations["throughput_propose"] = {
                "plugin_type": "propose",
                "priority": 20,
                "execution_interval_seconds": throughput_interval,
                "needs": ["observations.traffic", "predictions"],
                "requires_produced_fields": ["predictions"],
                "observation_window_seconds": throughput_interval,
            }
        if cfg.enable_load_scaling:
            needs = ["observations.fpm", "observations.workers"]
            observation_window = 0.0
            if cfg.optimization_target == "sla" and not cfg.enable_throughput_scaling:
                needs.append("observations.traffic")
                observation_window = load_interval
            registrations["load_propose"] = {
                "plugin_type": "propose",
                "priority": 10,
                "execution_interval_seconds": load_interval,
                "needs": needs,
                "requires_produced_fields": [],
                "observation_window_seconds": observation_window,
            }
        # A whole-fleet policy runs alone: the config has the two loops
        # above off with it.
        policy = cfg.fleet_policy()
        if policy is not None:
            interval = float(getattr(cfg, policy).adjustment_interval_seconds)
            registrations[_POLICY_BUILTINS[policy]] = {
                "plugin_type": "propose",
                "priority": 30,
                "execution_interval_seconds": interval,
                "needs": [
                    "observations.traffic",
                    "observations.fpm",
                    "observations.workers",
                ],
                "requires_produced_fields": [],
                "observation_window_seconds": interval,
            }
        return registrations

    def _new_builtin(self, name: str) -> Any:
        if name == "load_predict":
            return BuiltinLoadPredict(self._config, self._capabilities)
        if name == "throughput_propose":
            return BuiltinThroughputPropose(self._config, self._scaling_state)
        if name == "mpc_propose":
            return BuiltinMpcPropose(self._config, self._capabilities, self._clock)
        if name == "agent_propose":
            return BuiltinAgentPropose(self._config, self._capabilities, self._clock)
        return BuiltinLoadPropose(self._config, self._scaling_state)

    def _policy_builtin(self) -> Any:
        """The whole-fleet policy builtin that is registered, if one is."""
        for name in _POLICY_BUILTINS.values():
            if name in self._builtins:
                return self._builtins[name]
        return None

    def completion_feedback_request(
        self,
    ) -> Optional[tuple[Callable[[Mapping[str, Any]], None], float]]:
        """What a whole-fleet policy needs of the host's telemetry: (callback
        for a sample that carries ``completion_feedback``, sampling interval
        in seconds), or None without such a policy."""
        policy = self._policy_builtin()
        if policy is None or not policy.reads_telemetry:
            return None
        return policy.on_completion_feedback, policy.completion_feedback_interval_s

    def _register_builtin_plugins(self) -> None:
        """Register the in-process builtins that implement local planning."""
        for name, registration in self._builtin_registrations().items():
            instance = self._new_builtin(name)
            self._builtins[name] = instance
            self._orchestrator.register_internal(
                plugin_id=instance.plugin_id, instance=instance, **registration
            )

    def _reconcile_builtin_plugins(
        self, predictor: Optional[BuiltinLoadPredict]
    ) -> None:
        """Make the registered builtins match the current scaling policy.

        A builtin the policy no longer runs is unregistered; one it newly
        runs is registered as at startup, so it first fires one interval
        after the last tick, and its loop restarts with it; one it keeps is
        updated in place (interval, observation window and needs), keeping
        its state, its phase and its loop's phase. A new or kept load
        predictor takes ``predictor``'s prepared forecasts when given.

        The throughput lower bounds are dropped when throughput scaling
        turns off, and when load scaling turns on: the throughput loop sets
        them only while load scaling runs, so a bound left from before load
        scaling went off would floor its first decisions at a stale target.
        The state of the load gates is dropped when load scaling turns on.
        """
        load_was_running = "load_propose" in self._builtins
        throughput_was_running = "throughput_propose" in self._builtins
        desired = self._builtin_registrations()
        for name in [name for name in self._builtins if name not in desired]:
            removed: Any = self._builtins.pop(name)
            self._orchestrator.unregister_internal(
                removed.plugin_id, reason="scaling_policy"
            )
        for name, registration in desired.items():
            instance: Any = self._builtins.get(name)
            if instance is None:
                instance = self._new_builtin(name)
                if name == "load_predict" and predictor is not None:
                    instance.install_prepared_predictors(predictor)
                self._builtins[name] = instance
                self._orchestrator.register_internal(
                    plugin_id=instance.plugin_id, instance=instance, **registration
                )
                # Anchored at the last tick, as initial_tick anchors the
                # startup builtins, so it fires on the tick its loop is due
                # (register_internal aligns to the scale interval instead,
                # which a wall-clock tick is not).
                plugin = self._orchestrator._registry.get_plugin(instance.plugin_id)
                if plugin is not None:
                    plugin.registered_at = self._last_tick_monotonic
                continue
            if name == "load_predict" and predictor is not None:
                instance.install_prepared_predictors(predictor)
            plugin = self._orchestrator._registry.get_plugin(instance.plugin_id)
            if plugin is None:  # pragma: no cover - registered above or at startup
                raise RuntimeError(f"builtin {name} is not registered")
            plugin.execution_interval_seconds = registration[
                "execution_interval_seconds"
            ]
            plugin.observation_window_seconds = registration[
                "observation_window_seconds"
            ]
            plugin.needs = list(registration["needs"])
            plugin.requires_produced_fields = list(
                registration["requires_produced_fields"]
            )
        load_started = self._config.enable_load_scaling and not load_was_running
        if not self._config.enable_throughput_scaling or load_started:
            self._scaling_state.reset_throughput_lower_bounds()
        # A loop restarts with its newly registered builtins, as at startup;
        # a kept loop keeps the phase its kept builtins fire at.
        if load_started:
            self._scaling_state.reset_load_gates()
            self._last_load_loop_monotonic = self._last_tick_monotonic
        if self._config.enable_throughput_scaling and not throughput_was_running:
            self._last_throughput_loop_monotonic = self._last_tick_monotonic

    # ------------------------------------------------------------------
    # Bootstrap API (delegates to orchestrator)
    # ------------------------------------------------------------------

    def install_regressions(
        self,
        *,
        prefill: Optional[Any] = None,
        decode: Optional[Any] = None,
        agg: Optional[Any] = None,
    ) -> None:
        self._scaling_state.install_regressions(prefill=prefill, decode=decode, agg=agg)
        self._orchestrator.install_regressions(prefill=prefill, decode=decode, agg=agg)

    def update_capabilities(self, capabilities: WorkerCapabilities) -> None:
        """Refresh worker capabilities after late runtime discovery."""
        self._capabilities = capabilities
        self._scaling_state.update_capabilities(capabilities)
        self._orchestrator.update_capabilities(capabilities)
        for name in ("load_predict", *_POLICY_BUILTINS.values()):
            update_caps = getattr(self._builtins.get(name), "update_capabilities", None)
            if callable(update_caps):
                update_caps(capabilities)

    async def bootstrap_plugins(
        self, *, historical_traffic: Optional[Sequence[TrafficObservation]] = None
    ) -> None:
        if self._plugins_bootstrapped:
            return
        self._load_in_process_plugins_from_config()
        # Order matters: register static external plugins from config
        # **before** dispatching Bootstrap so they receive the same
        # ``warm_from_observations`` / ``Bootstrap`` RPC fan-out as the
        # builtin in-process plugins.  The previous order
        # (bootstrap → register externals) silently denied static
        # external plugins access to ``historical_traffic`` — they
        # registered into an already-bootstrapped registry and never
        # saw the Bootstrap pass.
        #
        # Gateway opens last so a plugin trying to register via the
        # network can't race the bootstrap fan-out (the gateway's
        # plugins are intentionally a runtime-only path; they
        # cannot receive ``historical_traffic`` because Bootstrap has
        # already moved past them — that's a deliberate scope split
        # and is the documented contract for dynamic registration).
        await self._wire_external_plugins_from_config()
        await self._orchestrator.bootstrap_plugins(
            historical_traffic=historical_traffic
        )
        await self._maybe_start_gateway()
        self._plugins_bootstrapped = True

    def _load_in_process_plugins_from_config(self) -> None:
        if self._in_process_plugins_loaded:
            return
        specs = list(self._config.plugin_registration.in_process_plugins)
        if not specs:
            self._in_process_plugins_loaded = True
            return
        from dynamo.planner.plugins.orchestrator.in_process_loader import (
            load_in_process_plugins,
        )

        load_in_process_plugins(self._orchestrator, specs)
        self._in_process_plugins_loaded = True

    async def _wire_external_plugins_from_config(self) -> None:
        """Register the static-config external plugin list.

        Idempotent at the orchestrator level (registry rejects
        duplicates), but the adapter only ever calls this once per
        bootstrap. Per-entry failures are logged but don't raise — a
        bad ConfigMap entry must NOT prevent the planner from running.
        """
        entries = list(self._config.scheduling.external_plugins)
        if not entries:
            return
        accepted, failures = await self._orchestrator.register_external_from_config(
            entries
        )
        if failures:
            log.warning(
                "external plugin bootstrap: accepted=%d failed=%d failures=%s",
                accepted,
                len(failures),
                failures,
            )
        else:
            log.info(
                "external plugin bootstrap: accepted=%d (all entries OK)",
                accepted,
            )

    async def _maybe_start_gateway(self) -> None:
        """Stand up the gRPC registration gateway if configured.

        Stores the running ``grpc.aio.Server`` on ``self._gateway_server``
        so ``shutdown()`` can stop it cleanly. Failure to start the
        gateway IS fatal — it usually means a port collision or bad
        bind address, which the operator needs to know immediately
        rather than discovering later when plugins fail to register.
        """
        gw_cfg = self._config.scheduling.gateway
        if not gw_cfg.enabled:
            return
        # Local import keeps the gateway module out of the cold-start
        # import chain for deployments that never enable it.
        from dynamo.planner.plugins.registry.gateway import start_gateway_server

        grpc_server, actual_listen = await start_gateway_server(
            self._orchestrator.registry,
            listen=gw_cfg.listen,
            allow_insecure=gw_cfg.allow_insecure,
        )
        self._gateway_server = grpc_server
        log.info("plugin registration gateway listening at %s", actual_listen)

    async def bootstrap_from_fpms(
        self,
        *,
        prefill_fpms: Optional[Sequence[Any]] = None,
        decode_fpms: Optional[Sequence[Any]] = None,
        agg_fpms: Optional[Sequence[Any]] = None,
        historical_traffic: Optional[Sequence[TrafficObservation]] = None,
    ) -> None:
        """One-shot pre-first-tick bootstrap from benchmark FPMs.

        Loads benchmark FPMs and warms predictor plugins through the plugin
        chain:

        1. ``install_regressions_from_fpms`` — in SLA mode, build the
           regression models from benchmark FPMs and install them on the
           orchestrator's shared store (easy mode skips — no regressions).
        2. ``bootstrap_plugins`` — warm ``BuiltinLoadPredict`` from
           ``historical_traffic`` and fan out Bootstrap RPC.

        Replay uses these two steps separately (regressions are installed
        once benchmark FPMs are generated; plugins are bootstrapped at
        adapter construction), so the regression-install half lives in its
        own synchronous method.
        """
        self.install_regressions_from_fpms(
            prefill_fpms=prefill_fpms, decode_fpms=decode_fpms, agg_fpms=agg_fpms
        )
        await self.bootstrap_plugins(historical_traffic=historical_traffic)

    def install_regressions_from_fpms(
        self,
        *,
        prefill_fpms: Optional[Sequence[Any]] = None,
        decode_fpms: Optional[Sequence[Any]] = None,
        agg_fpms: Optional[Sequence[Any]] = None,
    ) -> None:
        """Build regression models from benchmark FPMs and install them on
        the orchestrator's shared store. Synchronous; does NOT bootstrap
        plugins. No-op in easy mode (no regression models are used)."""
        if self._config.optimization_target != "sla":
            return
        self._scaling_state.load_benchmark_fpms(
            prefill_fpms=list(prefill_fpms) if prefill_fpms else None,
            decode_fpms=list(decode_fpms) if decode_fpms else None,
            agg_fpms=list(agg_fpms) if agg_fpms else None,
        )
        self.install_regressions(
            prefill=getattr(self._scaling_state, "_prefill_regression", None),
            decode=getattr(self._scaling_state, "_decode_regression", None),
            agg=getattr(self._scaling_state, "_agg_regression", None),
        )

    # ------------------------------------------------------------------
    # EngineProtocol
    # ------------------------------------------------------------------

    def initial_tick(self, start_s: float) -> ScheduledTick:
        """First scheduled tick under the scale_interval cadence model.

        Pipeline fires at ``start_s + scale_interval`` regardless of
        load / throughput interval configuration — those intervals live
        on individual plugin
        ``execution_interval_seconds`` values rather than on the
        pipeline cadence.
        """
        self._last_tick_s = start_s
        self._last_tick_monotonic = self._clock.monotonic()
        self._last_load_loop_monotonic = self._last_tick_monotonic
        self._last_throughput_loop_monotonic = self._last_tick_monotonic
        for plugin in self._orchestrator._registry.all_plugins():
            if plugin.is_builtin and plugin.last_call_at == float("-inf"):
                plugin.registered_at = self._last_tick_monotonic
        if self._retune is not None:
            if self._retune_hooks is None:
                # Anchors the retune window schedule (s0) at the planner start.
                self._retune.start(start_s)
            else:
                # Live: anchored at the configured epoch phase instead.
                self._retune.start(start_s, self._retune_hooks.phase_s)
        return self._compute_next_scheduled_tick()

    def next_scheduled_tick(self) -> ScheduledTick:
        """The pending tick recomputed under the active configuration.

        The host's pending tick was planned under the configuration of the
        tick before it: an activation in between can change which loops and
        plugins it runs and whether it pulls traffic. Its time is unchanged,
        because the scale interval is fixed.
        """
        return self._compute_next_scheduled_tick()

    def apply_runtime_configuration(
        self,
        candidate: PlannerConfig,
        fields: Iterable[str],
        predictor: BuiltinLoadPredict | None,
    ) -> None:
        """Activate ``candidate``'s ``fields`` in the running engine.

        A scaling-policy change re-registers the builtins
        (``_reconcile_builtin_plugins``). ``predictor`` is the prepared load
        predictor; it is required when the candidate needs a new one
        (``reconfiguration.predictor_rebuild_required``: throughput scaling
        turning on, or a predictor field or the throughput interval
        changing). Everything is checked before anything changes. The host
        then replaces its pending tick with ``next_scheduled_tick()``.
        """
        fields = list(fields)
        if predictor is not None:
            if not isinstance(predictor, BuiltinLoadPredict):
                raise TypeError(
                    "runtime prediction updates require the builtin load predictor"
                )
            if not candidate.enable_throughput_scaling:
                raise ValueError(
                    "a prepared load predictor requires throughput scaling"
                )
        elif predictor_rebuild_required(self._config, candidate):
            raise ValueError(
                "this configuration change needs a new load predictor "
                "(throughput scaling turned on, or a predictor field or "
                "throughput_adjustment_interval_seconds changed); prepare one"
            )
        active = self._builtins.get("load_predict")
        if active is not None and not isinstance(active, BuiltinLoadPredict):
            raise TypeError(
                "runtime prediction updates require the builtin load predictor"
            )
        changed = {
            field
            for field in fields
            if getattr(self._config, field) != getattr(candidate, field)
        }
        for field in changed:
            setattr(self._config, field, getattr(candidate, field))
        if changed & SCALING_POLICY_FIELDS:
            self._reconcile_builtin_plugins(predictor)
        elif active is not None and predictor is not None:
            active.install_prepared_predictors(predictor)
        if changed or predictor is not None:
            self._orchestrator.invalidate_runtime_configuration()
            self._startup_down_candidate = None
            self._startup_down_inventory = None
            self._startup_down_sources = frozenset()

    async def tick(
        self,
        scheduled_tick: ScheduledTick,
        tick_input: TickInput,
    ) -> PlannerEffects:
        # NOTE: we intentionally do NOT gate plugins via ``plugin.enabled``
        # on top of ``ScheduledTick.run_*_scaling`` flags. Each plugin's
        # own config-toggle check (``if not self._config.enable_load_scaling:
        # return accept``) is already a per-tick no-op when the corresponding
        # toggle is off; those config toggles remain authoritative for
        # plugin self-gating.

        # 0. Sync the shared clock to ``tick_input.now_s`` when we hold a
        #    manually-advanced clock (replay / test). Plugin scheduler
        #    ``is_due``, CircuitBreaker cooldown, and HOLD_LAST cache age
        #    all read ``self._clock.monotonic()`` — without this bump the
        #    plugin layer would see real wall-clock instead of replay
        #    trace time, and any plugin with ``execution_interval`` >>
        #    fast-forward duration would never re-fire after the first
        #    tick.  ``WallClock`` ignores this path (no-op) — production
        #    K8s already runs in real time.
        if isinstance(self._clock, VirtualClock):
            delta = tick_input.now_s - self._clock.monotonic()
            if delta > 0:
                self._clock.advance(delta)

        self._scaling_state.begin_tick()
        self._scaling_state.observe_clock(tick_input.now_s)
        flow = tick_input.request_flow
        if flow is not None:
            self._scaling_state.observe_request_flow(
                tick_input.now_s if flow.end_s is None else flow.end_s,
                flow.duration_s,
                flow.arrivals,
                flow.completions,
            )
            if flow.mean_request_duration_s is not None:
                self._scaling_state.observe_request_duration(
                    flow.mean_request_duration_s, flow.completions
                )
        if tick_input.worker_counts is not None:
            self._scaling_state.observe_worker_counts(tick_input.worker_counts)
        policy = self._policy_builtin()
        if policy is not None:
            # The plugin context carries ready and expected workers only.
            policy.observe_worker_counts(tick_input.worker_counts)

        # 1. Observe FPM into regressions before load proposal consumes
        #    the fitted perf models.
        is_easy = self._config.optimization_target != "sla"
        if (
            scheduled_tick.run_load_scaling
            and not is_easy
            and tick_input.fpm_observations is not None
        ):
            self._scaling_state.observe_fpm(tick_input.fpm_observations)

        # 2. Advance the scale_interval cadence pointer. Under the
        #    model there is one base interval; pipeline tick fires every
        #    ``scale_interval`` seconds and individual plugin cadences
        #    are handled inside the orchestrator by per-plugin
        #    ``execution_interval_seconds`` throttling.
        self._last_tick_s = tick_input.now_s
        # Monotonic twin — see ``__init__`` for why we keep both.  Read
        # *after* the optional VirtualClock sync above so replay sees
        # ``last_tick_monotonic == tick_input.now_s`` and production
        # wall-clock deployments see the
        # boot-relative value that plugin ``last_call_at`` is recorded in.
        self._last_tick_monotonic = self._clock.monotonic()
        if scheduled_tick.run_load_scaling:
            self._last_load_loop_monotonic = self._last_tick_monotonic
        if scheduled_tick.run_throughput_scaling:
            self._last_throughput_loop_monotonic = self._last_tick_monotonic

        # 3. Build PipelineContext + baseline and drive the orchestrator.
        ctx = self._tick_input_to_context(tick_input)
        baseline = self._baseline_from_worker_counts(tick_input.worker_counts)
        outcome = await self._orchestrator.tick(
            ctx,
            baseline,
            tick_now=scheduled_tick.at_monotonic_s,
        )

        # 4. Project PipelineOutcome onto PlannerEffects.
        batch_plan = None
        if scheduled_tick.need_batch_scheduling:
            # Evaluate after the potentially slow plugin pipeline. The floor,
            # drain cap, diagnostics, and lease therefore share one decision
            # timestamp, and stale observations fail closed before projection.
            publication_now_s = max(tick_input.now_s, self._clock.now())
            batch_plan = plan_batch_schedule(
                replace(tick_input, now_s=publication_now_s),
                self._config.batch_scheduling.to_policy_config(),
                decision_id=ctx.decision_id,
            )
        worker_counts = tick_input.worker_counts or WorkerCounts()
        # A retune-only planner (retune with both scaling modes off) keeps
        # the deployment's replicas: no GPU-budget, min-endpoint, or
        # batch-floor repair. Decided by config, so a disabled live retune
        # (no controller) keeps them too.
        retune_only = (
            self._config.retune is not None and not self._config.scaling_enabled()
        )
        scale_to = (
            None
            if retune_only
            else self._project_scale_to(
                outcome,
                worker_counts,
                batch_replica_floor=(
                    batch_plan.replica_floor if batch_plan is not None else None
                ),
                batch_idle_replica_target=(
                    batch_plan.idle_replica_target if batch_plan is not None else None
                ),
            )
        )
        batch_drain_limits, batch_audit_event = self._project_batch_drain_limits(
            outcome, batch_plan, scale_to, worker_counts
        )
        if policy is not None:
            # The stages after PROPOSE and the final budgets may have changed
            # or dropped the fleet the policy proposed, and an advisory
            # Planner applies none.
            policy.settle(None if self._config.advisory else scale_to)

        # 5. Populate diagnostics from the shared scaling state. Consumed by
        #    the diagnostics recorder for HTML reports + Prometheus gauges.
        diagnostics = self._scaling_state.diagnostics()
        if (
            outcome.predict_outcome is not None
            and outcome.predict_outcome.prediction is not None
        ):
            p = outcome.predict_outcome.prediction
            diagnostics.predicted_num_req = p.predicted_num_req
            diagnostics.predicted_isl = p.predicted_isl
            diagnostics.predicted_osl = p.predicted_osl
            diagnostics.predicted_kv_hit_rate = p.predicted_kv_hit_rate
        elif (
            scheduled_tick.run_throughput_scaling
            and outcome.predict_outcome is not None
            and diagnostics.throughput_decision_reason is None
        ):
            reasons = outcome.predict_outcome.reasons
            if "predict_failed" in reasons:
                diagnostics.throughput_decision_reason = "predict_failed"
            elif "no_traffic_data" in reasons:
                diagnostics.throughput_decision_reason = "no_traffic_data"

        if scheduled_tick.run_load_scaling and not self._config.enable_load_scaling:
            diagnostics.load_decision_reason = "disabled"

        # Surface pipeline execute_action / short_circuit_reason /
        # audit_events.  Same data is emitted as Prometheus
        # ``tick_skip_reasons_total`` etc., but exposing it on
        # ``TickDiagnostics`` lets in-process consumers (replay
        # adapter, diagnostics recorder) distinguish ``apply`` from
        # ``skip_short_circuit`` / ``skip_no_targets`` /
        # ``skip_tick_timeout`` without scraping metrics.
        diagnostics.execute_action = outcome.execute_action
        diagnostics.short_circuit_reason = outcome.short_circuit_reason
        diagnostics.audit_events = list(outcome.audit_events)
        if batch_audit_event is not None:
            diagnostics.audit_events.append(batch_audit_event)

        self._signal_health.observe(
            scheduled_tick, tick_input, self._capabilities, diagnostics
        )

        effects = PlannerEffects(
            scale_to=scale_to,
            next_tick=self._compute_next_scheduled_tick(),
            diagnostics=diagnostics,
            batch_drain_limits=batch_drain_limits,
        )

        # 6. Retune runs after the plugin pipeline, outside the
        #    orchestrator's per-tick deadline. It launches a sweep or turns a
        #    finished one into a decision; the replays and the preparation of
        #    a new predictor run in the sweep's worker processes (under a
        #    VirtualClock the tick awaits a launched sweep inline). Its audit
        #    strings force diagnostics emission in both hosts.
        if self._retune is not None:
            retune = await self._retune.on_tick(
                tick_input.now_s, tick_input.worker_counts
            )
            effects.router_parameters = retune.router_parameters
            effects.retune_decisions = list(retune.decisions)
            diagnostics.audit_events.extend(retune.audit_events)

        return effects

    async def observe(self, scheduled_tick: ScheduledTick, now_s: float) -> TickInput:
        """Run the in-process OBSERVE plugin for native planner execution.

        Replay and tests can continue to bypass observation collection by
        calling ``tick(..., tick_input)`` directly.
        """
        if self._observe_plugin is None:
            raise RuntimeError("No observe plugin configured")
        response = await self._observe_plugin.Observe(
            ObserveStageRequest(scheduled_tick=scheduled_tick, now_s=now_s)
        )
        return response.tick_input

    async def shutdown(self) -> None:
        # Stop the gateway BEFORE unregistering plugins so no new
        # external Register / Heartbeat call can race the teardown.
        if self._gateway_server is not None:
            try:
                await self._gateway_server.stop(grace=0.5)
            except Exception as exc:
                # Don't let a gateway shutdown error mask the real
                # planner shutdown work that follows.
                log.warning(
                    "gateway server stop raised %s: %s — continuing shutdown",
                    type(exc).__name__,
                    exc,
                )
            self._gateway_server = None
        if self._retune is not None:
            try:
                # Kills in-flight sweep workers and stops the sweep thread.
                self._retune.close()
            except Exception as exc:
                # Don't let a retune teardown error mask the plugin shutdown
                # that follows.
                log.warning(
                    "retune controller close raised %s: %s — continuing shutdown",
                    type(exc).__name__,
                    exc,
                )
        if self._retune_executor is not None:
            self._retune_executor.shutdown(wait=False, cancel_futures=True)
        policy = self._policy_builtin()
        try:
            if policy is not None:
                # Closes what the policy holds, such as its endpoint client.
                await policy.shutdown()
        finally:
            # The plugins are shut down also when the policy's cleanup
            # failed; its error is raised after that.
            await self._orchestrator.shutdown()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_next_scheduled_tick(self) -> ScheduledTick:
        """Next pipeline tick under the scale_interval cadence model.

        Pipeline fires at ``self._last_tick_s + scale_interval`` —
        a single base cadence with no dual-cadence merge. Per-plugin
        ``execution_interval_seconds`` throttling (in
        ``PluginScheduler._is_due``) handles which plugins actually
        fire each tick.

        Observation collection (``need_traffic_metrics``,
        ``traffic_metrics_duration_s``) is gated on whether any
        registered plugin both lists ``observations.traffic`` in its
        ``needs`` AND would be due at the next tick.  This recovers
        the lazy-pull cost profile (one Prometheus query per
        ``throughput_adjustment_interval_seconds`` in mixed mode)
        without leaking the cadence-type concept into the
        ScheduledTick API — plugins only see the window they
        themselves declared via ``observation_window_seconds``.
        """
        at_s = self._last_tick_s + self._scale_interval
        # Due-check operates in the monotonic domain that
        # ``RegisteredPlugin.last_call_at`` lives in — NOT wall-epoch.
        # ``at_s`` (wall-epoch) is for ``ScheduledTick.at_s`` only.
        at_monotonic = self._last_tick_monotonic + self._scale_interval
        # A retune-only planner (both scaling modes off) runs no load loop:
        # no load-loop diagnostics and no FPM pull (``internal_fpm_due``
        # below). Gate on any scaling, not ``enable_load_scaling``, because
        # throughput-only SLA planners still need the load loop for FPM.
        # A whole-fleet policy runs no load loop either: its builtin asks for
        # the FPM it reads.
        load_loop_due = (
            self._config.scaling_enabled()
            and self._config.fleet_policy() is None
            and self._interval_due(
                self._last_load_loop_monotonic,
                float(self._config.load_adjustment_interval_seconds),
                at_monotonic,
            )
        )
        throughput_loop_due = (
            self._config.enable_throughput_scaling
            and self._interval_due(
                self._last_throughput_loop_monotonic,
                float(self._config.throughput_adjustment_interval_seconds),
                at_monotonic,
            )
        )
        batch_loop_due = self._batch_scheduling_enabled

        # Lazy traffic pull: only when some currently-registered,
        # currently-due plugin actually consumes
        # ``observations.traffic``.  Without any such plugin the
        # pipeline still ticks (e.g. for FPM-driven load decisions or
        # worker-state-only constrain logic), it just skips the
        # Prometheus query.
        #
        # ``needs`` are dot-paths into ``PipelineContext`` per the proto
        # contract.  Match the parent path ``"observations.traffic"``
        # AND any sub-path ``"observations.traffic.<field>"`` — both
        # require the traffic observation to be present, since the
        # sub-path can only resolve if its parent does.  The trailing
        # ``.`` in the prefix is load-bearing: it stops false-positives
        # on a sibling like ``"observations.traffic_legacy"`` (no such
        # field today but defensive against future schema additions).
        def due_consumers(path: str):
            prefix = f"{path}."
            return [
                p
                for p in self._orchestrator._registry.all_plugins()
                if any(n == path or n.startswith(prefix) for n in p.needs)
                and self._orchestrator._scheduler._is_due(p, at_monotonic)
            ]

        traffic_consumers_due = due_consumers("observations.traffic")
        if traffic_consumers_due:
            need_traffic = True
            use_full_traffic = any(
                not (
                    p.plugin_id == "builtin_load_propose"
                    and not self._config.enable_throughput_scaling
                )
                for p in traffic_consumers_due
            )
            # Aggregation window: max declared
            # ``observation_window_seconds`` across due consumers.
            # Declared 0.0 means "scale_interval freshness" — i.e. the
            # plugin doesn't need a longer window, so falls back to
            # the base cadence here.
            declared = [
                p.observation_window_seconds
                for p in traffic_consumers_due
                if p.observation_window_seconds > 0
            ]
            traffic_duration_s = (
                max(declared) if declared else float(self._scale_interval)
            )
        else:
            need_traffic = False
            use_full_traffic = False
            traffic_duration_s = 0.0

        fpm_consumers_due = due_consumers("observations.fpm")
        policy = self._policy_builtin()
        policy_due = policy is not None and any(
            p.plugin_id == policy.plugin_id
            for p in due_consumers("observations.workers")
        )
        internal_fpm_due = self._config.optimization_target == "sla" and load_loop_due

        # ``run_load_scaling`` / ``run_throughput_scaling`` flags are
        # preserved on ScheduledTick for back-compat observability: they
        # mean the corresponding legacy builtin loop is due on this tick,
        # not merely that the plugin pipeline fired.  Input collection is
        # described by the separate need_* fields below.
        return ScheduledTick(
            at_s=at_s,
            at_monotonic_s=at_monotonic,
            run_load_scaling=load_loop_due,
            run_throughput_scaling=throughput_loop_due,
            run_fleet_policy=policy_due,
            need_batch_scheduling=batch_loop_due,
            need_worker_states=True,
            need_worker_fpm=bool(fpm_consumers_due) or internal_fpm_due,
            need_traffic_metrics=need_traffic,
            use_full_traffic_metrics=use_full_traffic,
            traffic_metrics_duration_s=traffic_duration_s,
        )

    @staticmethod
    def _interval_due(last_s: float, interval_s: float, at_s: float) -> bool:
        return at_s - last_s >= interval_s - 1e-9

    def _observe_fpm(self, obs: FpmObservations) -> None:
        """Mirror ``PlannerScalingState._observe_fpm`` — feeds observations
        into the orchestrator-owned regression models.

        ``obs.prefill`` / ``obs.decode`` are already
        ``dict[(worker_id, dp_rank) -> ForwardPassMetrics]`` — exactly the
        shape ``PlannerEnginePerfModel.add_observations`` consumes, so we
        hand the whole dict over in one call. The regression model only
        exposes ``add_observations`` (plural, dict-based); there is no
        singular ``add_observation`` on this class.
        """
        mode = self._config.mode
        if mode == "agg":
            if obs.decode:
                agg = self._orchestrator.get_regression("agg")
                if agg is not None:
                    agg.add_observations(obs.decode)
            return
        if obs.prefill:
            p_reg = self._orchestrator.get_regression("prefill")
            if p_reg is not None:
                p_reg.add_observations(obs.prefill)
        if obs.decode:
            d_reg = self._orchestrator.get_regression("decode")
            if d_reg is not None:
                d_reg.add_observations(obs.decode)

    def _tick_input_to_context(self, ti: TickInput) -> PipelineContext:
        traffic = None
        if ti.traffic is not None:
            traffic = TrafficMetrics(
                duration_s=ti.traffic.duration_s,
                num_req=ti.traffic.num_req,
                isl=ti.traffic.isl,
                osl=ti.traffic.osl,
                kv_hit_rate=ti.traffic.kv_hit_rate,
                accept_length=ti.traffic.accept_length,
            )
        workers = None
        if ti.worker_counts is not None:
            workers = WorkerState(
                ready_prefill=ti.worker_counts.ready_num_prefill,
                ready_decode=ti.worker_counts.ready_num_decode,
                expected_prefill=ti.worker_counts.expected_num_prefill,
                expected_decode=ti.worker_counts.expected_num_decode,
                prefill_scaling_in_progress=ti.worker_counts.prefill_scaling_in_progress,
                decode_scaling_in_progress=ti.worker_counts.decode_scaling_in_progress,
            )
        # FPM observations: encode per-engine ``ForwardPassMetrics`` to
        # msgpack bytes (the wire format the proto README + ``FpmData``
        # docstring already prescribe), keyed by "<worker_id>/<dp_rank>"
        # so cross-language plugins can decode without knowing about the
        # tuple key. Without this, external load-based plugins that
        # declare ``needs=["observations.fpm"]`` would always see None
        # and could not implement load-based decisions through
        # the public PipelineContext API.
        fpm = self._encode_fpm(ti.fpm_observations)
        batch = self._encode_batch(ti.batch)
        return PipelineContext(
            request_id=f"tick-{ti.now_s}",
            decision_id=f"d-{ti.now_s}",
            observations=ObservationData(
                traffic=traffic,
                fpm=fpm,
                workers=workers,
                batch=batch,
            ),
        )

    @staticmethod
    def _encode_batch(
        obs: Optional[BatchSchedulingObservation],
    ) -> Optional[BatchSchedulingData]:
        """Project generic core batch observations onto the plugin contract."""

        if obs is None:
            return None
        return BatchSchedulingData(
            job_demands=[
                BatchJobDemandData(
                    observed_at_s=job.observed_at_s,
                    pool_id=job.pool_id,
                    job_id=job.job_id,
                    status=job.status,
                    total_requests=job.total_requests,
                    completed_requests=job.completed_requests,
                    failed_requests=job.failed_requests,
                    deadline_at_s=job.deadline_at_s,
                    work_class=job.work_class,
                    remaining_requests=job.remaining_requests,
                )
                for job in obs.job_demands
            ],
            pool_traffic=[
                PoolTrafficDemandData(
                    observed_at_s=pool.observed_at_s,
                    pool_id=pool.pool_id,
                    online_offered_rps=pool.online_offered_rps,
                    frontend_active_requests=pool.frontend_active_requests,
                )
                for pool in obs.pool_traffic
            ],
            dispatcher_feedback=[
                BatchDispatcherFeedbackData(
                    observed_at_s=feedback.observed_at_s,
                    pool_id=feedback.pool_id,
                    observation_window_s=feedback.observation_window_s,
                    queued_requests=feedback.queued_requests,
                    inflight_requests=feedback.inflight_requests,
                    actual_dispatch_rps=feedback.actual_dispatch_rps,
                    applied_max_admission_rps=feedback.applied_max_admission_rps,
                )
                for feedback in obs.dispatcher_feedback
            ],
        )

    @staticmethod
    def _encode_fpm(obs: Optional[FpmObservations]) -> Optional[FpmData]:
        """Encode ``FpmObservations`` for transport over the public
        ``PipelineContext.observations.fpm`` channel.

        Encoding contract (matches the proto README in
        ``plugins/proto/v1/README.md``):
        - per-engine map key = ``f"{worker_id}/{dp_rank}"`` (flat str
          since proto3 ``map<string, bytes>`` can't carry a tuple key)
        - per-engine map value = msgpack-encoded ``ForwardPassMetrics``
          via the canonical ``dynamo.common.forward_pass_metrics.encode``
          helper (shared module-level encoder) so cross-language plugins
          decode with any standard msgpack library and the wire format
          stays in lock-step with the rest of dynamo's FPM serialization.

        Returns None when ``obs`` is None (no FPM this tick) or when
        both prefill+decode submaps are empty.
        """
        if obs is None:
            return None
        if not obs.prefill and not obs.decode:
            return None
        prefill_engines: dict[str, bytes] = {}
        decode_engines: dict[str, bytes] = {}
        if obs.prefill:
            for (worker_id, dp_rank), fpm_obs in obs.prefill.items():
                prefill_engines[f"{worker_id}/{dp_rank}"] = _encode_fpm_record(fpm_obs)
        if obs.decode:
            for (worker_id, dp_rank), fpm_obs in obs.decode.items():
                decode_engines[f"{worker_id}/{dp_rank}"] = _encode_fpm_record(fpm_obs)
        return FpmData(
            prefill_engines=prefill_engines,
            decode_engines=decode_engines,
        )

    @staticmethod
    def _baseline_from_worker_counts(
        counts: Optional[WorkerCounts],
    ) -> dict[ComponentKey, int]:
        """Seed the PROPOSE-stage baseline with current worker counts so
        the merge chain has a reference point. Without this, when all
        PROPOSE plugins return Accept (e.g. FPM worker-count mismatch
        in load_propose), ``type_aware_merge`` produces empty targets
        → RECONCILE sees empty → CONSTRAIN's ``AT_LEAST(min_endpoint)``
        dominates with ``baseline.get(key, 0) == 0`` → result is
        ``min_endpoint`` instead of current.

        Projecting that back through ``_project_scale_to``'s no-change
        detection (``num_p == current_p``) would incorrectly report a
        scale-down; passing the worker counts as baseline lets the
        merge preserve the current value end-to-end so the projection
        returns ``None`` (matching the planner's scale_to semantic for the
        "load plugin had no opinion" case).
        """
        if counts is None:
            return {}
        out: dict[ComponentKey, int] = {}
        if counts.ready_num_prefill is not None:
            out[ComponentKey(sub_component_type="prefill")] = counts.ready_num_prefill
        if counts.ready_num_decode is not None:
            out[ComponentKey(sub_component_type="decode")] = counts.ready_num_decode
        return out

    @staticmethod
    def _startup_reduction_sources(
        outcome: PipelineOutcome, role: str, ready: int
    ) -> frozenset[str]:
        # Hand-authored outcomes predating provenance metadata retain their
        # explicit-component contract. Production pipelines always supply it.
        if outcome.propose_results is None:
            return (
                frozenset({"explicit_proposal"})
                if ComponentKey(sub_component_type=role) in outcome.proposed_components
                else frozenset()
            )
        sources: set[str] = set()
        for merged, results in (
            (outcome.propose_outcome, outcome.propose_results),
            (outcome.reconcile_outcome, outcome.reconcile_results or []),
        ):
            if merged is None or merged.proposal is None:
                continue
            merged_target = next(
                (
                    t.replicas
                    for t in merged.proposal.targets
                    if t.sub_component_type == role
                ),
                None,
            )
            if merged_target is None or merged_target > ready:
                continue
            for result in results:
                if not isinstance(result.result, OverrideResult):
                    continue
                if any(
                    t.sub_component_type == role
                    and t.replicas is not None
                    and t.replicas <= ready
                    and t.type in (OverrideType.SET, OverrideType.AT_MOST)
                    for t in result.result.targets
                ):
                    sources.add(result.plugin_id)
        return frozenset(sources)

    def _project_startup_scale_down(
        self,
        outcome: PipelineOutcome,
        counts: WorkerCounts,
        *,
        batch_replica_floor: Optional[int] = None,
    ) -> Optional[ScalingDecision]:
        """Only explicit, sustained reductions may interrupt a verified startup.

        Keep all pending capacity in budget accounting. A merged ready-count
        baseline is not a request to cancel that capacity. No up-proposal is
        clamped into a down-proposal, and drain/rollout snapshots never enter
        this path. The connector rechecks that invariant before writing.
        """
        assert outcome.final_proposal is not None
        proposed = {
            t.sub_component_type: t.replicas for t in outcome.final_proposal.targets
        }
        targets: dict[str, int] = {}
        sources: set[str] = set()
        gpu_total = 0
        power_total = 0
        mode = self._config.mode
        roles = (
            ("prefill", "decode")
            if mode == "disagg"
            else (("prefill",) if mode == "prefill" else ("decode",))
        )
        for role, ready, pending, caps in (
            (
                "prefill",
                counts.ready_num_prefill,
                counts.pending_num_prefill,
                self._capabilities.prefill,
            ),
            (
                "decode",
                counts.ready_num_decode,
                counts.pending_num_decode,
                self._capabilities.decode,
            ),
        ):
            if role not in roles:
                continue
            if ready is None:
                self._startup_down_candidate = None
                return None
            desired = ready + pending
            target = proposed.get(role)
            role_sources = self._startup_reduction_sources(outcome, role, ready)
            if not role_sources:
                target = None
            if target is not None:
                target = max(
                    target,
                    resolve_min_endpoint(
                        self._config, "prefill" if role == "prefill" else "decode"
                    ),
                )
                if role == "decode" and batch_replica_floor is not None:
                    target = max(target, batch_replica_floor)
                if target <= ready and target < desired:
                    targets[role] = target
                    sources.update(role_sources)
            effective = targets.get(role, desired)
            gpu_cost = caps.resolved_gpu_cost_per_replica if caps else None
            if gpu_cost is None and (
                self._config.min_gpu_budget >= 0 or self._config.max_gpu_budget >= 0
            ):
                self._startup_down_candidate = None
                return None
            gpu_total += effective * (gpu_cost or 0)
            watts = caps.power_watts_per_replica if caps else None
            if self._config.enable_power_awareness and watts is None:
                self._startup_down_candidate = None
                return None
            power_total += effective * (watts or 0)

        inventory = (
            counts.ready_num_prefill,
            counts.ready_num_decode,
            counts.pending_num_prefill,
            counts.pending_num_decode,
        )
        if not targets:
            evaluated = outcome.evaluated_proposal_plugins
            saved_targets = dict(
                zip(("prefill", "decode"), self._startup_down_candidate or (None, None))
            )

            def conflicts(target: ComponentTarget) -> bool:
                saved = saved_targets.get(target.sub_component_type)
                return (
                    saved is not None
                    and target.replicas is not None
                    and target.replicas > saved
                    and target.type in (OverrideType.SET, OverrideType.AT_LEAST)
                )

            conflicts_with_candidate = any(
                conflicts(target)
                for result in (outcome.propose_results or [])
                + (outcome.reconcile_results or [])
                + (outcome.constrain_results or [])
                if isinstance(result.result, OverrideResult)
                for target in result.result.targets
            )
            saved_decode_target = saved_targets.get("decode")
            if (
                batch_replica_floor is not None
                and saved_decode_target is not None
                and batch_replica_floor > saved_decode_target
            ):
                conflicts_with_candidate = True
            # A plugin throttled between observations has made no new claim.
            # Preserve its timer, but never execute without a fresh proposal.
            # A fresh ACCEPT (including missing FPM), error, or up signal
            # invalidates the previous recommendation.
            if (
                evaluated is None
                or self._startup_down_sources.intersection(evaluated)
                or conflicts_with_candidate
                or inventory != self._startup_down_inventory
            ):
                self._startup_down_candidate = None
            return None

        min_gpu, max_gpu = self._config.min_gpu_budget, self._config.max_gpu_budget
        power_limit = self._config.total_gpu_power_limit
        if (
            (min_gpu >= 0 and gpu_total < min_gpu)
            or (max_gpu >= 0 and gpu_total > max_gpu)
            or (
                self._config.enable_power_awareness
                and power_limit is not None
                and power_total > power_limit
            )
        ):
            self._startup_down_candidate = None
            return None
        candidate = (targets.get("prefill"), targets.get("decode"))
        now = self._clock.monotonic()
        # HOLD_LAST cache replay cannot count as a second observation.
        if outcome.evaluated_proposal_plugins is not None and not sources.issubset(
            outcome.evaluated_proposal_plugins
        ):
            if (
                candidate != self._startup_down_candidate
                or inventory != self._startup_down_inventory
                or sources != self._startup_down_sources
            ):
                self._startup_down_candidate = None
            return None
        if (
            candidate != self._startup_down_candidate
            or inventory != self._startup_down_inventory
            or sources != self._startup_down_sources
        ):
            self._startup_down_candidate = candidate
            self._startup_down_inventory = inventory
            self._startup_down_since = now
            self._startup_down_sources = frozenset(sources)
            return None
        # Require a full load observation interval with the same recommendation
        # before reversing a scale-up. Faster plugin ticks cannot bypass this.
        if (
            now - self._startup_down_since
            < self._config.load_adjustment_interval_seconds
        ):
            return None
        return ScalingDecision(num_prefill=candidate[0], num_decode=candidate[1])

    def _project_batch_drain_limits(
        self, outcome, batch_plan, scale_to, worker_counts: WorkerCounts
    ):
        """Project one batch plan to a leased dispatcher decision.

        A rejected/timed-out plugin pipeline must not leave a positive prior
        lease live until expiry. The policy was still evaluated on this tick,
        so reuse its newly computed lease identity/expiry while forcing
        admission to zero. ``skip_no_targets`` is not a rejection: it means
        the plugin pipeline had no scaling opinion, while the native batch
        decision remains valid.
        """

        if batch_plan is None:
            return [], None

        drain_limit = batch_plan.drain_limit
        verified_desired_decode = worker_counts.expected_num_decode
        if verified_desired_decode is None:
            if (
                worker_counts.ready_num_decode is not None
                and worker_counts.pending_num_decode > 0
            ):
                # During verified startup the Kubernetes connector deliberately
                # leaves ``expected`` unknown, but ``ready + pending`` is the
                # authoritative desired count. Pending capacity may preserve a
                # replica floor; the policy still computes admission from ready
                # capacity only.
                verified_desired_decode = (
                    worker_counts.ready_num_decode + worker_counts.pending_num_decode
                )
            elif not worker_counts.decode_scaling_in_progress:
                verified_desired_decode = worker_counts.ready_num_decode
        effective_decode = (
            scale_to.num_decode
            if scale_to is not None and scale_to.num_decode is not None
            else verified_desired_decode
        )
        floor_blocked = batch_plan.replica_floor is not None and (
            effective_decode is None or effective_decode < batch_plan.replica_floor
        )
        if outcome.execute_action in ("skip_short_circuit", "skip_tick_timeout"):
            drain_limit = BatchDrainLimitDecision(
                pool_id=drain_limit.pool_id,
                max_admission_rps=0.0,
                valid_until_s=drain_limit.valid_until_s,
                decision_id=drain_limit.decision_id,
            )
            audit_event = (
                "batch_drain_limit_safety_pause:"
                f"pipeline_action={outcome.execute_action}:"
                f"pool_id={drain_limit.pool_id}:"
                f"decision_id={drain_limit.decision_id}"
            )
            log.warning(
                "Batch scheduling safety pause: pipeline_action=%s "
                "pool_id=%s decision_id=%s valid_until_s=%s",
                outcome.execute_action,
                drain_limit.pool_id,
                drain_limit.decision_id,
                drain_limit.valid_until_s,
            )
        elif floor_blocked:
            # GPU/power caps are the final scaling boundary and are allowed to
            # make the requested floor infeasible. Never pair that reduced
            # capacity target with a positive drain lease.
            drain_limit = BatchDrainLimitDecision(
                pool_id=drain_limit.pool_id,
                max_admission_rps=0.0,
                valid_until_s=drain_limit.valid_until_s,
                decision_id=drain_limit.decision_id,
            )
            audit_event = (
                "batch_floor_blocked_by_final_budget:"
                f"pool_id={drain_limit.pool_id}:"
                f"replica_floor={batch_plan.replica_floor}:"
                f"effective_decode={effective_decode}:"
                f"decision_id={drain_limit.decision_id}"
            )
            log.warning(
                "Batch scheduling drain paused because final budget blocked "
                "the replica floor: pool_id=%s replica_floor=%s "
                "effective_decode=%s decision_id=%s valid_until_s=%s",
                drain_limit.pool_id,
                batch_plan.replica_floor,
                effective_decode,
                drain_limit.decision_id,
                drain_limit.valid_until_s,
            )
        elif batch_plan.diagnostics.safety_paused:
            policy_reasons = ",".join(batch_plan.diagnostics.infeasible_reasons)
            audit_event = (
                "batch_drain_limit_safety_pause:"
                "reason=policy_safety_pause:"
                f"policy_reasons={policy_reasons}:"
                f"pool_id={drain_limit.pool_id}:"
                f"decision_id={drain_limit.decision_id}"
            )
            log.warning(
                "Batch scheduling policy safety pause: pipeline_action=%s "
                "policy_reasons=%s pool_id=%s decision_id=%s valid_until_s=%s",
                outcome.execute_action,
                policy_reasons,
                drain_limit.pool_id,
                drain_limit.decision_id,
                drain_limit.valid_until_s,
            )
        else:
            audit_event = (
                "batch_drain_limit_decision:"
                f"pipeline_action={outcome.execute_action}:"
                f"pool_id={drain_limit.pool_id}:"
                f"max_admission_rps={drain_limit.max_admission_rps}:"
                f"replica_floor={batch_plan.replica_floor}:"
                f"idle_replica_target={batch_plan.idle_replica_target}:"
                f"decision_id={drain_limit.decision_id}"
            )
            log.info(
                "Batch scheduling decision: pipeline_action=%s pool_id=%s "
                "replica_floor=%s max_admission_rps=%s decision_id=%s "
                "valid_until_s=%s idle_replica_target=%s",
                outcome.execute_action,
                drain_limit.pool_id,
                batch_plan.replica_floor,
                drain_limit.max_admission_rps,
                drain_limit.decision_id,
                drain_limit.valid_until_s,
                batch_plan.idle_replica_target,
            )

        return [drain_limit], audit_event

    def _project_scale_to(
        self,
        outcome,
        worker_counts: WorkerCounts,
        *,
        batch_replica_floor: Optional[int] = None,
        batch_idle_replica_target: Optional[int] = None,
    ):
        """Project the pipeline outcome onto ``PlannerEffects.scale_to``
        with planner "no change -> None" detection for local execution.

        Global Planner also receives explicit stable same-count recommendations
        so they can replace older retained demand.

        ``type_aware_merge`` fills omitted roles from the ready-count baseline.
        ``PipelineOutcome.proposed_components`` preserves which roles PROPOSE
        actually targeted before that merge, so the power path can charge
        baseline peers without treating them as adjustable targets.
        """
        if batch_replica_floor is not None and (
            isinstance(batch_replica_floor, bool)
            or not isinstance(batch_replica_floor, int)
            or batch_replica_floor < 0
        ):
            raise ValueError("batch_replica_floor must be a non-negative integer")
        if batch_idle_replica_target is not None and (
            isinstance(batch_idle_replica_target, bool)
            or not isinstance(batch_idle_replica_target, int)
            or batch_idle_replica_target < 0
        ):
            raise ValueError("batch_idle_replica_target must be a non-negative integer")

        pipeline_has_proposal = (
            outcome.execute_action == "apply" and outcome.final_proposal is not None
        )
        batch_floor_allowed = batch_replica_floor is not None and (
            outcome.execute_action in ("apply", "skip_no_targets")
        )
        batch_idle_target_allowed = batch_idle_replica_target is not None and (
            outcome.execute_action in ("apply", "skip_no_targets")
        )
        if worker_counts.startup_in_progress:
            if not pipeline_has_proposal:
                self._startup_down_candidate = None
                return None
            return self._project_startup_scale_down(
                outcome,
                worker_counts,
                batch_replica_floor=(
                    batch_replica_floor if batch_floor_allowed else None
                ),
            )
        self._startup_down_candidate = None
        if (
            not pipeline_has_proposal
            and not batch_floor_allowed
            and not batch_idle_target_allowed
        ):
            return None

        by_comp = (
            {t.sub_component_type: t.replicas for t in outcome.final_proposal.targets}
            if pipeline_has_proposal
            else {}
        )
        num_p = by_comp.get("prefill")
        num_d = by_comp.get("decode")

        prefill_key = ComponentKey(sub_component_type="prefill")
        decode_key = ComponentKey(sub_component_type="decode")
        prefill_proposed = prefill_key in outcome.proposed_components
        decode_proposed = decode_key in outcome.proposed_components

        current_p = worker_counts.ready_num_prefill
        current_d = worker_counts.ready_num_decode
        mode = self._config.mode
        prefill_min_endpoint = resolve_min_endpoint(self._config, "prefill")
        decode_min_endpoint = resolve_min_endpoint(self._config, "decode")

        def _role_scaling(
            current: Optional[int], expected: Optional[int], in_progress: bool
        ) -> bool:
            return in_progress or (
                current is not None and expected is not None and current != expected
            )

        deployment_scaling = _role_scaling(
            current_p,
            worker_counts.expected_num_prefill,
            worker_counts.prefill_scaling_in_progress,
        ) or _role_scaling(
            current_d,
            worker_counts.expected_num_decode,
            worker_counts.decode_scaling_in_progress,
        )
        # A stable ready-equal recommendation can cancel older retained demand
        # at Global Planner. Only explicit proposals carry demand: merged
        # baseline echoes and observation-only ticks must leave it unchanged.
        publish_unchanged_demand = (
            self._config.global_planner_managed_allocation and not deployment_scaling
        )
        # Managed demand treats a RECONCILE SET as explicit even without PROPOSE;
        # AT_LEAST/AT_MOST only echo the ready-count baseline, so they are not.
        reconcile_set_components = (
            frozenset(
                ComponentKey(sub_component_type=target.sub_component_type)
                for result in outcome.reconcile_results or []
                if isinstance(result.result, OverrideResult)
                for target in result.result.targets
                if target.type == OverrideType.SET and target.replicas is not None
            )
            if publish_unchanged_demand
            else frozenset()
        )
        prefill_explicit = prefill_proposed or prefill_key in reconcile_set_components
        decode_explicit = decode_proposed or decode_key in reconcile_set_components
        gpu_budget_reconcile = (
            not deployment_scaling and self._gpu_budget_reconcile_needed(worker_counts)
        )
        prefill_floor_needed = (
            mode in ("disagg", "prefill")
            and not deployment_scaling
            and current_p is not None
            and current_p < prefill_min_endpoint
        )
        decode_floor_needed = (
            mode in ("disagg", "decode", "agg")
            and not deployment_scaling
            and current_d is not None
            and current_d < decode_min_endpoint
        )
        if prefill_floor_needed:
            num_p = max(num_p or 0, prefill_min_endpoint)
        if decode_floor_needed:
            num_d = max(num_d or 0, decode_min_endpoint)

        # The batch policy floor is a native, dynamic final invariant. It can
        # raise an explicit plugin target or synthesize a decode target when
        # the plugin pipeline has no opinion. Do not echo the ready baseline
        # when it already satisfies the floor: that remains a true no-op.
        # Any explicit decode override counts as plugin intent, whether it came
        # from PROPOSE or from a custom RECONCILE plugin: checking only PROPOSE
        # provenance would compare the floor against the stale desired count
        # and let a RECONCILE-only SET below the floor through unrepaired.
        batch_floor_needed = False
        if (
            batch_replica_floor is not None
            and batch_floor_allowed
            and mode in ("disagg", "decode", "agg")
        ):
            decode_targeted = (
                decode_proposed or decode_key in outcome.targeted_components
            )
            batch_floor_baseline = (
                num_d
                if decode_targeted
                else (
                    worker_counts.expected_num_decode
                    if worker_counts.expected_num_decode is not None
                    else current_d
                )
            )
            if batch_floor_baseline is None:
                if batch_replica_floor > 0:
                    num_d = batch_replica_floor
                    batch_floor_needed = True
            elif batch_floor_baseline < batch_replica_floor:
                num_d = batch_replica_floor
                batch_floor_needed = True

        # An authoritative idle plan is a native decode recommendation: it can
        # scale a stable pool down after the last batch completes. Compose it
        # with explicit PROPOSE/RECONCILE targets, then replay the exact
        # CONSTRAIN inputs so external AT_LEAST/AT_MOST bounds retain their
        # normal final-stage semantics. GPU/power budgets remain the last
        # invariant below. Never synthesize this downscale while any role is
        # rolling because the settled desired inventory is not trustworthy.
        batch_idle_target_needed = False
        if (
            batch_idle_target_allowed
            and batch_idle_replica_target is not None
            and not deployment_scaling
            and current_d is not None
            and mode in ("disagg", "decode", "agg")
        ):
            idle_decode_target = max(
                batch_idle_replica_target,
                decode_min_endpoint,
            )
            if decode_key in outcome.targeted_components:
                upstream_decode_target = None
                for stage_outcome in (
                    outcome.reconcile_outcome,
                    outcome.propose_outcome,
                ):
                    if stage_outcome is None or stage_outcome.proposal is None:
                        continue
                    upstream_decode_target = next(
                        (
                            target.replicas
                            for target in stage_outcome.proposal.targets
                            if target.sub_component_type == "decode"
                        ),
                        None,
                    )
                    if upstream_decode_target is not None:
                        break
                # Hand-authored/legacy outcomes may not carry intermediate
                # merge records; their explicit-component mask still makes the
                # final target authoritative.
                if upstream_decode_target is None:
                    upstream_decode_target = num_d
                if upstream_decode_target is not None:
                    idle_decode_target = max(
                        idle_decode_target,
                        upstream_decode_target,
                    )
            if outcome.constrain_results is not None:
                constrained_idle = type_aware_merge(
                    outcome.constrain_results,
                    {decode_key: idle_decode_target},
                    set_allowed=False,
                )
                if constrained_idle.short_circuited:
                    # Production would already have returned a short-circuit
                    # outcome. Treat inconsistent provenance as no safe scale.
                    return None
                if constrained_idle.proposal is not None:
                    constrained_decode_target = next(
                        (
                            target.replicas
                            for target in constrained_idle.proposal.targets
                            if target.sub_component_type == "decode"
                        ),
                        None,
                    )
                    if constrained_decode_target is not None:
                        idle_decode_target = constrained_decode_target
            num_d = idle_decode_target
            batch_idle_target_needed = True

        floor_reconcile = mode == "disagg" and (
            prefill_floor_needed or decode_floor_needed or batch_floor_needed
        )

        if self._config.enable_power_awareness or publish_unchanged_demand:
            # Restore the explicit-target mask before the final budget
            # boundary. Omitted roles are still charged via ``current_*`` inside
            # the clamps, but can never become emitted targets. A disaggregated
            # floor repair temporarily keeps both roles adjustable so the paired
            # GPU/power clamps can first shrink a peer that occupies the budget.
            if (
                not prefill_explicit
                and not prefill_floor_needed
                and not floor_reconcile
                and not gpu_budget_reconcile
            ):
                num_p = None
            if (
                not decode_explicit
                and not decode_floor_needed
                and not batch_floor_needed
                and not batch_idle_target_needed
                and not floor_reconcile
                and not gpu_budget_reconcile
            ):
                num_d = None
            if num_p is None and num_d is None:
                return None
        else:
            p_unchanged = (num_p is None) or (num_p == current_p)
            d_unchanged = (num_d is None) or (num_d == current_d)
            if p_unchanged and d_unchanged and not gpu_budget_reconcile:
                return None

        num_p, num_d = self._apply_final_budget(num_p, num_d, worker_counts)

        if floor_reconcile:
            # Drop unchanged merged-baseline echoes after a paired clamp. A peer
            # that was actually reduced to make room for the floor remains an
            # emitted target; an unchanged peer must not cancel its own rollout.
            if (
                num_p is not None
                and num_p == current_p
                and not prefill_explicit
                and not prefill_floor_needed
            ):
                num_p = None
            if (
                num_d is not None
                and num_d == current_d
                and not decode_explicit
                and not decode_floor_needed
                and not batch_floor_needed
            ):
                num_d = None

        if self._config.enable_power_awareness and not publish_unchanged_demand:
            # Suppress only a proven stable no-op. During a rollout ``expected``
            # is unknown, so an explicit target equal to transient ready may be
            # intentional cancellation of the in-flight desired count.
            expected_p = worker_counts.expected_num_prefill
            expected_d = worker_counts.expected_num_decode
            if num_p is not None and expected_p is not None and num_p == expected_p:
                num_p = None
            if num_d is not None and expected_d is not None and num_d == expected_d:
                num_d = None
            if batch_idle_target_needed and num_d is not None and num_d == current_d:
                num_d = None
            if num_p is None and num_d is None:
                return None
        else:
            p_unchanged = (num_p is None) or (num_p == current_p)
            d_unchanged = (num_d is None) or (num_d == current_d)
            if p_unchanged and d_unchanged and not publish_unchanged_demand:
                return None

        return ScalingDecision(num_prefill=num_p, num_decode=num_d)

    def _gpu_budget_reconcile_needed(self, worker_counts: WorkerCounts) -> bool:
        min_gpus = self._config.min_gpu_budget
        max_gpus = self._config.max_gpu_budget
        if min_gpus < 0 and max_gpus < 0:
            return False

        mode = self._config.mode
        if mode == "prefill":
            components = [
                (worker_counts.ready_num_prefill, self._capabilities.prefill),
            ]
        elif mode in ("decode", "agg"):
            components = [(worker_counts.ready_num_decode, self._capabilities.decode)]
        elif mode == "disagg":
            components = [
                (worker_counts.ready_num_prefill, self._capabilities.prefill),
                (worker_counts.ready_num_decode, self._capabilities.decode),
            ]
        else:
            return False

        total_gpus = 0
        gpu_costs: list[int] = []
        for replicas, capabilities in components:
            if replicas is None or capabilities is None:
                return False
            gpu_cost = capabilities.resolved_gpu_cost_per_replica
            if gpu_cost is None or gpu_cost <= 0:
                return False
            total_gpus += replicas * gpu_cost
            gpu_costs.append(gpu_cost)

        tolerance = (
            compute_tolerance(gpu_costs) if min_gpus >= 0 and max_gpus >= 0 else 0
        )
        in_bounds, _ = bounds_for_total(total_gpus, min_gpus, max_gpus, tolerance)
        return not in_bounds

    def _apply_final_budget(
        self,
        num_p: Optional[int],
        num_d: Optional[int],
        worker_counts: WorkerCounts,
    ) -> tuple[Optional[int], Optional[int]]:
        """Final invariant boundary: GPU budget then power budget.

        Order is deliberate and non-commutative — the GPU clamp fits replica
        counts to the GPU band first, then the power clamp holds the result to
        the projected ``total_gpu_power_limit`` (a bound on projected draw from
        the requested caps, not a proven hardware limit). Applied here once, it
        covers builtin and external-plugin proposals alike.
        """
        proposed_p, proposed_d = num_p, num_d
        num_p, num_d = self._apply_gpu_final_budget(num_p, num_d, worker_counts)
        return self._apply_power_final_budget(
            num_p,
            num_d,
            worker_counts,
            proposed_before_gpu=(proposed_p, proposed_d),
        )

    def _hold_scale_up_during_rollout(
        self,
        num_p: Optional[int],
        num_d: Optional[int],
        ready_p: Optional[int],
        ready_d: Optional[int],
        p_watts: Optional[int],
        d_watts: Optional[int],
        worker_counts: WorkerCounts,
    ) -> tuple[Optional[int], Optional[int]]:
        """Hold every scale-up at its ready count while ANY power-relevant role
        is mid-rollout (conservative, fail-closed).

        The Kubernetes environment tracks a single deployment-wide stability
        flag, so a rollout of *either* role marks *both* roles' ``expected``
        (settled) count unknown (None) — there is no per-role desired target to
        reason about. A rolling role's settled power can only be charged at its
        transient ready count, which undercounts it, so while any role rolls no
        role may scale up above its ready count; otherwise the settled total (the
        rolling role at its unknown-but-larger desired plus another role grown)
        can exceed the budget. Scale-downs stay allowed. A held scale-up becomes
        ``None`` immediately, so the already-issued rollout's DGD desired is left
        untouched even when the other role legitimately scales down this tick.

        Rollout *state*, not None targets, is the signal — ``type_aware_merge``
        fills a role a plugin omitted from the baseline, so the proposal usually
        carries a target for every role. (A future per-role desired/stability
        connector contract could relax this to only the roles actually rolling.)
        """

        def _rolling(ready, expected, watts):
            return ready is not None and expected is None and bool(watts)

        any_rolling = _rolling(
            ready_p, worker_counts.expected_num_prefill, p_watts
        ) or _rolling(ready_d, worker_counts.expected_num_decode, d_watts)
        if not any_rolling:
            self._power_rollout_hold_warned = False
            return num_p, num_d

        held_roles: list[str] = []
        if num_p is not None and ready_p is not None and num_p > ready_p:
            held_roles.append(f"prefill at {ready_p} (proposed {num_p})")
            num_p = None
        if num_d is not None and ready_d is not None and num_d > ready_d:
            held_roles.append(f"decode at {ready_d} (proposed {num_d})")
            num_d = None
        if held_roles and not self._power_rollout_hold_warned:
            log.warning(
                "power budget: holding %s — a power-relevant role is "
                "mid-rollout with an unknown settled target, so a scale-up "
                "cannot be safely budgeted this tick (further holds this "
                "rollout are silent)",
                "; ".join(held_roles),
            )
            self._power_rollout_hold_warned = True
        return num_p, num_d

    def _apply_power_final_budget(
        self,
        num_p: Optional[int],
        num_d: Optional[int],
        worker_counts: WorkerCounts,
        proposed_before_gpu: Optional[tuple[Optional[int], Optional[int]]] = None,
    ) -> tuple[Optional[int], Optional[int]]:
        """Clamp the GPU-clamped proposal to the DGD-owned power budget.

        Reads startup-cached per-replica watts from ``WorkerCapabilities`` (no
        DGD I/O). No-op unless power awareness is on and a total budget is
        configured. Power wins over the GPU floor when they conflict — this
        runs after the GPU clamp and only lowers counts.

        Fails closed during a rollout: while any power-relevant role is
        mid-rollout (its settled target unknown), every role's scale-up is held
        at its ready count — see ``_hold_scale_up_during_rollout`` — so a
        proposal cannot admit an over-budget settled state.
        """
        if not self._config.enable_power_awareness:
            return num_p, num_d
        budget = self._config.total_gpu_power_limit
        if budget is None:
            return num_p, num_d

        p_caps = self._capabilities.prefill
        d_caps = self._capabilities.decode
        p_watts = p_caps.power_watts_per_replica if p_caps else None
        d_watts = d_caps.power_watts_per_replica if d_caps else None

        ready_p = worker_counts.ready_num_prefill
        ready_d = worker_counts.ready_num_decode

        num_p, num_d = self._hold_scale_up_during_rollout(
            num_p, num_d, ready_p, ready_d, p_watts, d_watts, worker_counts
        )

        new_p, new_d, reason = apply_power_budget(
            num_p,
            num_d,
            ready_p,
            ready_d,
            p_watts,
            d_watts,
            budget,
            resolve_min_endpoint(self._config, "prefill"),
            resolve_min_endpoint(self._config, "decode"),
        )
        if reason is not None and (new_p, new_d) != (num_p, num_d):
            gpu_then_power = ""
            if proposed_before_gpu is not None and proposed_before_gpu != (
                num_p,
                num_d,
            ):
                gpu_then_power = (
                    f" [GPU clamp first adjusted proposed "
                    f"prefill {proposed_before_gpu[0]}->{num_p} "
                    f"decode {proposed_before_gpu[1]}->{num_d}; "
                    f"power wins over GPU floor]"
                )
            log.warning(
                "power budget clamp (%s): prefill %s->%s decode %s->%s "
                "(budget=%sW, prefill=%sW/replica, decode=%sW/replica)%s",
                reason,
                num_p,
                new_p,
                num_d,
                new_d,
                budget,
                p_watts,
                d_watts,
                gpu_then_power,
            )
        return new_p, new_d

    def _apply_gpu_final_budget(
        self,
        num_p: Optional[int],
        num_d: Optional[int],
        worker_counts: WorkerCounts,
    ) -> tuple[Optional[int], Optional[int]]:
        """Clamp proposed counts to the GPU budget band.

        Disagg proposals that name both roles use a joint proportional clamp.
        When power awareness is on and exactly one role is proposed (the
        power-induced proposal-mask path), the peer is charged at its ready
        count and the adjustable role is sized against the residual GPU
        ceiling/floor — joint-then-discard would leave the applied state over
        ``max_gpu_budget``. Power-off disagg keeps the historical joint clamp
        and discards the unproposed role's result.
        """
        prefill_min_endpoint = resolve_min_endpoint(self._config, "prefill")
        decode_min_endpoint = resolve_min_endpoint(self._config, "decode")
        min_gpus = self._config.min_gpu_budget
        max_gpus = self._config.max_gpu_budget
        mode = self._config.mode

        def clamp_single(component: str, replicas: Optional[int]) -> Optional[int]:
            if replicas is None:
                return None
            min_endpoint = (
                prefill_min_endpoint if component == "prefill" else decode_min_endpoint
            )
            caps = (
                self._capabilities.prefill
                if component == "prefill"
                else self._capabilities.decode
            )
            gpu = caps.resolved_gpu_cost_per_replica if caps else None
            if gpu is None:
                return max(replicas, min_endpoint)
            return proportional_clamp_single(
                max(replicas, min_endpoint),
                gpu,
                min_gpus,
                max_gpus,
                min_endpoint,
            )

        if mode == "prefill":
            return clamp_single("prefill", num_p), num_d
        if mode in ("decode", "agg"):
            return num_p, clamp_single("decode", num_d)
        if mode != "disagg":
            return num_p, num_d

        proposed_p = num_p is not None
        proposed_d = num_d is not None
        ready_p = worker_counts.ready_num_prefill
        ready_d = worker_counts.ready_num_decode
        base_p = num_p if proposed_p else ready_p
        base_d = num_d if proposed_d else ready_d
        if base_p is None or base_d is None:
            return clamp_single("prefill", num_p), clamp_single("decode", num_d)

        p_caps = self._capabilities.prefill
        d_caps = self._capabilities.decode
        p_gpu = p_caps.resolved_gpu_cost_per_replica if p_caps else None
        d_gpu = d_caps.resolved_gpu_cost_per_replica if d_caps else None
        if p_gpu is None or d_gpu is None:
            return (
                max(base_p, prefill_min_endpoint) if proposed_p else None,
                max(base_d, decode_min_endpoint) if proposed_d else None,
            )

        # Both roles proposed: joint proportional clamp (unchanged).
        if proposed_p and proposed_d:
            clamped_p, clamped_d = proportional_clamp_pair(
                max(base_p, prefill_min_endpoint),
                max(base_d, decode_min_endpoint),
                p_gpu,
                d_gpu,
                min_gpus,
                max_gpus,
                prefill_min_endpoint,
                decode_min_endpoint,
            )
            return clamped_p, clamped_d

        if not proposed_p and not proposed_d:
            return None, None

        # Power-awareness collapses ready-equal peers to None before this
        # clamp, which makes the latent joint-then-discard over-ceiling bug
        # reachable on ordinary one-role proposals. Residual sizing is gated
        # to that power path so power-off disagg keeps historical joint-clamp
        # behavior (see Ted P2 on #12012). A general residual GPU-budget
        # correction belongs in a focused follow-up.
        if self._config.enable_power_awareness:
            # base_* already proved ready_peer is non-None above.
            if proposed_p:
                assert ready_d is not None
                fixed_gpus = ready_d * d_gpu
                residual_max = max(0, max_gpus - fixed_gpus) if max_gpus >= 0 else -1
                residual_min = (
                    -1
                    if min_gpus < 0 or (min_gpus - fixed_gpus) <= 0
                    else (min_gpus - fixed_gpus)
                )
                desired_p = max(base_p, prefill_min_endpoint)
                # When the fixed peer alone meets/exceeds the ceiling,
                # proportional_clamp_single would return 0 (infeasible). Hold
                # at ready instead — never emit a spurious scale-to-zero.
                if residual_max >= 0 and residual_max < prefill_min_endpoint * p_gpu:
                    if ready_p is None:
                        return None, None
                    return min(desired_p, ready_p), None
                return (
                    proportional_clamp_single(
                        desired_p,
                        p_gpu,
                        residual_min,
                        residual_max,
                        prefill_min_endpoint,
                    ),
                    None,
                )
            assert ready_p is not None
            fixed_gpus = ready_p * p_gpu
            residual_max = max(0, max_gpus - fixed_gpus) if max_gpus >= 0 else -1
            residual_min = (
                -1
                if min_gpus < 0 or (min_gpus - fixed_gpus) <= 0
                else (min_gpus - fixed_gpus)
            )
            desired_d = max(base_d, decode_min_endpoint)
            if residual_max >= 0 and residual_max < decode_min_endpoint * d_gpu:
                if ready_d is None:
                    return None, None
                return None, min(desired_d, ready_d)
            return (
                None,
                proportional_clamp_single(
                    desired_d,
                    d_gpu,
                    residual_min,
                    residual_max,
                    decode_min_endpoint,
                ),
            )

        # Power off: historical joint clamp, then discard the unproposed role.
        clamped_p, clamped_d = proportional_clamp_pair(
            max(base_p, prefill_min_endpoint),
            max(base_d, decode_min_endpoint),
            p_gpu,
            d_gpu,
            min_gpus,
            max_gpus,
            prefill_min_endpoint,
            decode_min_endpoint,
        )
        return clamped_p if proposed_p else None, clamped_d if proposed_d else None
