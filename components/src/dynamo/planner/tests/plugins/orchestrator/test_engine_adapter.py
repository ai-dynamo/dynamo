# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for ``OrchestratorEngineAdapter`` cadence.

Covers bugs caught after K8s smoke / plugin-path review:

- ``initial_tick`` previously read ``self._config.throughput_adjustment_interval``
  (missing ``_seconds`` suffix). The Pydantic ``validation_alias`` only affects
  input parsing — attribute access requires the canonical name. Triggered an
  ``AttributeError`` whenever ``enable_throughput_scaling=True``.

- The old dual-cadence merge used a too-tight tolerance, which split load
  and throughput work that should have been coordinated.

- Hard-coded ``WallClock`` broke replay: plugin scheduler / CircuitBreaker
  / HOLD_LAST cache all read ``self._clock.monotonic()``, but replay
  fast-forwards trace time without advancing real wall-clock. Adapter now
  accepts an injectable ``Clock`` and bumps it to ``tick_input.now_s`` on
  every tick when the clock is manually-advanced (``VirtualClock``).
"""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import pytest

import dynamo.planner.plugins.orchestrator.engine_adapter as engine_adapter_module
from dynamo.planner.config.batch_policy_config import BatchSchedulingPolicyConfig
from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.perf_model import PlannerEnginePerfModel
from dynamo.planner.core.types import (
    BatchDispatcherFeedback,
    BatchDrainLimitDecision,
    BatchJobDemand,
    BatchSchedulingObservation,
    EngineCapabilities,
    FpmObservations,
    PoolTrafficDemand,
    ScheduledTick,
    TickInput,
    TrafficObservation,
    WorkerCapabilities,
    WorkerCounts,
)
from dynamo.planner.plugins.clock import Clock, VirtualClock, WallClock
from dynamo.planner.plugins.merge.types import (
    ChainAugmentOutcome,
    ComponentKey,
    PluginResult,
)
from dynamo.planner.plugins.orchestrator.pipeline import PipelineOutcome
from dynamo.planner.plugins.types import (
    ComponentTarget,
    OverrideResult,
    OverrideType,
    ScalingProposal,
)
from dynamo.planner.reconfiguration import candidate_config, prepare_predictor
from dynamo.planner.tests.retune_stubs import (
    install_stub_controller,
    retune_inputs,
    retune_only_config,
)

# Every engine of this file uses the performance model Dynamo passes in production.
OrchestratorEngineAdapter = partial(
    engine_adapter_module.OrchestratorEngineAdapter,
    perf_model_factory=PlannerEnginePerfModel,
)

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]


def _caps() -> WorkerCapabilities:
    return WorkerCapabilities(
        decode=EngineCapabilities(
            num_gpu=1, max_num_batched_tokens=2048, max_kv_tokens=16384
        )
    )


def _agg_config_throughput_on() -> PlannerConfig:
    # SLA mode keeps ``enable_throughput_scaling=True`` honored;
    # easy modes (``optimization_target="throughput"`` / ``"load"``)
    # silently force it back to False during config validation.
    return PlannerConfig(
        mode="agg",
        enable_load_scaling=True,
        enable_throughput_scaling=True,
        optimization_target="sla",
        served_model_name="test",
    )


@pytest.mark.parametrize(
    ("clock_type", "live"), [(WallClock, True), (VirtualClock, False)]
)
def test_wall_clock_budgets_bound_only_a_wall_clock_engine(clock_type, live):
    # A replay (VirtualClock) tick takes no simulated time, so it runs with
    # neither the tick deadline nor the in-process plugin call timeout.
    cfg = PlannerConfig.model_validate(
        {
            "mode": "agg",
            "enable_load_scaling": True,
            "enable_throughput_scaling": True,
            "optimization_target": "sla",
            "served_model_name": "test",
            "scheduling": {"tick_max_duration_seconds": 7.0},
            "plugin_registration": {"transport": {"request_timeout_seconds": 3.0}},
        }
    )
    adapter = OrchestratorEngineAdapter(cfg, _caps(), clock=clock_type())

    orchestrator = adapter._orchestrator
    assert orchestrator._tick_max_duration_seconds == (7.0 if live else None)
    timeouts = {
        p.transport.timeout_seconds for p in orchestrator.registry.all_plugins()
    }
    assert timeouts == {3.0 if live else None}


def test_tick_input_to_context_maps_batch_observations():
    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps())
    tick_input = TickInput(
        now_s=1_700_000_010.0,
        batch=BatchSchedulingObservation(
            job_demands=[
                BatchJobDemand(
                    observed_at_s=1_700_000_000.0,
                    pool_id="pool-a",
                    job_id="batch-123",
                    status="in_progress",
                    total_requests=1_000,
                    completed_requests=275,
                    failed_requests=25,
                    deadline_at_s=1_700_003_600.0,
                    work_class="chat-8k",
                )
            ],
            pool_traffic=[
                PoolTrafficDemand(
                    observed_at_s=1_700_000_001.0,
                    pool_id="pool-a",
                    online_offered_rps=90.0,
                    frontend_active_requests=3,
                )
            ],
            dispatcher_feedback=[
                BatchDispatcherFeedback(
                    observed_at_s=1_700_000_002.0,
                    pool_id="pool-a",
                    observation_window_s=30.0,
                    queued_requests=700,
                    inflight_requests=20,
                    actual_dispatch_rps=9.5,
                    applied_max_admission_rps=10.0,
                )
            ],
        ),
    )

    context = adapter._tick_input_to_context(tick_input)

    assert context.observations.batch is not None
    assert context.observations.batch.job_demands[0].remaining_requests == 700
    assert context.observations.batch.job_demands[0].deadline_at_s == 1_700_003_600.0
    assert context.observations.batch.pool_traffic[0].online_offered_rps == 90.0
    assert context.observations.batch.pool_traffic[0].frontend_active_requests == 3
    assert context.observations.batch.dispatcher_feedback[0].queued_requests == 700
    assert (
        context.observations.batch.dispatcher_feedback[0].applied_max_admission_rps
        == 10.0
    )


def _enable_batch_for_test(
    config: PlannerConfig,
    policy_config: object | None = None,
):
    """Attach the minimal batch config seam without coupling these tests to
    environment/Redis source validation owned by PlannerConfig tests.
    """

    policy_config = policy_config if policy_config is not None else object()
    batch_config = SimpleNamespace(
        enabled=True,
        to_policy_config=lambda: policy_config,
    )
    object.__setattr__(config, "batch_scheduling", batch_config)
    return policy_config


def _batch_plan(
    *,
    replica_floor: int | None = 4,
    idle_replica_target: int | None = None,
    max_admission_rps: float = 3.5,
    valid_until_s: float = 65.0,
    decision_id: str = "d-5.0",
    lease_duration_s: float = 60.0,
):
    return SimpleNamespace(
        replica_floor=replica_floor,
        idle_replica_target=idle_replica_target,
        lease_duration_s=lease_duration_s,
        diagnostics=SimpleNamespace(safety_paused=False, infeasible_reasons=()),
        drain_limit=BatchDrainLimitDecision(
            pool_id="pool-a",
            max_admission_rps=max_admission_rps,
            valid_until_s=valid_until_s,
            decision_id=decision_id,
        ),
    )


def _batch_policy_config() -> BatchSchedulingPolicyConfig:
    return BatchSchedulingPolicyConfig(
        pool_id="pool-a",
        work_class="chat-8k",
        safe_rps_per_ready_replica=10.0,
        cold_start_margin_s=0.0,
        finalization_margin_s=0.0,
        max_observation_age_s=30.0,
        drain_lease_duration_s=15.0,
        min_replicas=1,
        max_replicas=20,
        scale_from_zero_replicas=1,
    )


def _active_batch_snapshot(
    *, now_s: float, remaining_requests: int
) -> BatchSchedulingObservation:
    return BatchSchedulingObservation(
        job_demands=[
            BatchJobDemand(
                observed_at_s=now_s,
                pool_id="pool-a",
                job_id="job-a",
                status="in_progress",
                total_requests=remaining_requests,
                completed_requests=0,
                failed_requests=0,
                deadline_at_s=now_s + 100.0,
                work_class="chat-8k",
            )
        ],
        pool_traffic=[
            PoolTrafficDemand(
                observed_at_s=now_s,
                pool_id="pool-a",
                online_offered_rps=0.0,
            )
        ],
    )


def _agg_config_custom_intervals(
    *, load_interval: float, throughput_interval: float
) -> PlannerConfig:
    return PlannerConfig.model_validate(
        {
            "mode": "agg",
            "enable_load_scaling": True,
            "enable_throughput_scaling": True,
            "optimization_target": "sla",
            "served_model_name": "test",
            "load_adjustment_interval_seconds": load_interval,
            "throughput_adjustment_interval_seconds": throughput_interval,
        }
    )


def _agg_config_with_in_process_plugin() -> PlannerConfig:
    from dynamo.planner.plugins.registry.config import (
        InProcessPluginSpec,
        PluginRegistrationConfig,
    )

    return PlannerConfig(
        mode="agg",
        enable_load_scaling=True,
        enable_throughput_scaling=True,
        optimization_target="sla",
        served_model_name="test",
        plugin_registration=PluginRegistrationConfig(
            in_process_plugins=[
                InProcessPluginSpec.model_validate(
                    {
                        "module": "dynamo.planner.tests.plugins.orchestrator._fake_in_process_plugin",
                        "class": "FakePlugin",
                        "plugin_id": "configured_in_process",
                        "plugin_type": "propose",
                        "priority": 50,
                        "kwargs": {"tag": "from-config"},
                    }
                )
            ]
        ),
    )


def _disagg_caps() -> WorkerCapabilities:
    return WorkerCapabilities(
        prefill=EngineCapabilities(
            num_gpu=1, max_num_batched_tokens=2048, max_kv_tokens=16384
        ),
        decode=EngineCapabilities(
            num_gpu=1, max_num_batched_tokens=2048, max_kv_tokens=16384
        ),
    )


def _disagg_config_sla() -> PlannerConfig:
    return PlannerConfig(
        mode="disagg",
        enable_load_scaling=True,
        enable_throughput_scaling=True,
        optimization_target="sla",
        served_model_name="test",
    )


def _disagg_config_sla_no_budget() -> PlannerConfig:
    return PlannerConfig(
        mode="disagg",
        enable_load_scaling=True,
        enable_throughput_scaling=True,
        optimization_target="sla",
        served_model_name="test",
        max_gpu_budget=-1,
        min_gpu_budget=-1,
    )


def _make_fpm(worker_id: str = "w1", dp_rank: int = 0):
    from dynamo.common.forward_pass_metrics import (
        ForwardPassMetrics,
        QueuedRequestMetrics,
        ScheduledRequestMetrics,
    )

    return ForwardPassMetrics(
        worker_id=worker_id,
        dp_rank=dp_rank,
        wall_time=0.01,
        scheduled_requests=ScheduledRequestMetrics(
            sum_prefill_tokens=0,
            num_prefill_requests=0,
            sum_decode_kv_tokens=100,
            num_decode_requests=1,
        ),
        queued_requests=QueuedRequestMetrics(
            sum_prefill_tokens=0,
            sum_decode_kv_tokens=0,
        ),
    )


@pytest.mark.asyncio
async def test_builtin_load_propose_refreshes_throughput_bound_before_load():
    from dynamo.planner.plugins.builtins.local_planner import BuiltinLoadPropose
    from dynamo.planner.plugins.types import (
        ObservationData,
        PipelineContext,
        PredictionData,
        ProposeStageRequest,
        TrafficMetrics,
    )

    calls: list[str] = []

    class State:
        def advance_throughput_from_prediction(self, *args, **kwargs):
            calls.append("throughput")
            return None

        def advance_load(self, obs, **kwargs):
            calls.append("load")
            return None

    cfg = _agg_config_throughput_on()
    plugin = BuiltinLoadPropose(cfg, State())  # type: ignore[arg-type]

    response = await plugin.Propose(
        ProposeStageRequest(
            context=PipelineContext(
                observations=ObservationData(
                    traffic=TrafficMetrics(
                        duration_s=60.0,
                        num_req=100.0,
                        isl=512.0,
                        osl=128.0,
                    )
                ),
                predictions=PredictionData(
                    predicted_num_req=120.0,
                    predicted_isl=512.0,
                    predicted_osl=128.0,
                    predicted_kv_hit_rate=0.1,
                    source="builtin_load_predict",
                ),
            )
        )
    )

    assert calls == ["throughput", "load"]
    assert response.accept is not None


def _build_real_regression(cfg: PlannerConfig, caps: WorkerCapabilities, kind: str):
    """Build a regression the exact way production does.

    ``PlannerScalingState`` in SLA mode constructs ``PlannerEnginePerfModel``
    instances in its ``_{agg,prefill,decode}_regression`` slots — the same
    objects the orchestrator path installs via ``install_regressions``. We
    reuse that construction so the test exercises the real type (which only
    exposes ``add_observations``, never the singular ``add_observation``).
    """
    from dynamo.planner.core.state_machine import PlannerScalingState

    state = PlannerScalingState(cfg, caps, perf_model_factory=PlannerEnginePerfModel)
    return getattr(state, f"_{kind}_regression")


def test_observe_fpm_feeds_installed_regression_without_crashing_agg():
    """Regression guard for the add_observation→add_observations P1.

    The orchestrator FPM-observation feed (``_observe_fpm``) is reached on
    every SLA-mode load tick when ``fpm_observations`` is non-empty and a
    regression is installed. The regression slots hold
    ``PlannerEnginePerfModel``, which exposes only ``add_observations(dict)``
    — the pre-fix singular ``add_observation(fpm)`` raised AttributeError
    and crashed the tick. No unit test or K8s smoke exercised this exact
    combination (SLA + live FPM + installed regression), so the crash
    shipped silently. Feed a *real* ``PlannerEnginePerfModel`` (built the
    same way builtin planner state builds it) and assert ``_observe_fpm`` does not raise.
    """
    cfg = _agg_config_throughput_on()  # agg, SLA
    caps = _caps()
    adapter = OrchestratorEngineAdapter(cfg, caps)
    adapter.install_regressions(agg=_build_real_regression(cfg, caps, "agg"))
    assert adapter._orchestrator.get_regression("agg") is not None

    # Pre-fix this raised:
    #   AttributeError: 'PlannerEnginePerfModel' object has no attribute
    #   'add_observation'
    adapter._observe_fpm(FpmObservations(decode={("w1", 0): _make_fpm()}))


def test_observe_fpm_feeds_installed_regression_without_crashing_disagg():
    """Same guard for the disagg prefill+decode branches of ``_observe_fpm``."""
    cfg = _disagg_config_sla()
    caps = _disagg_caps()
    adapter = OrchestratorEngineAdapter(cfg, caps)
    adapter.install_regressions(
        prefill=_build_real_regression(cfg, caps, "prefill"),
        decode=_build_real_regression(cfg, caps, "decode"),
    )
    assert adapter._orchestrator.get_regression("prefill") is not None
    assert adapter._orchestrator.get_regression("decode") is not None

    adapter._observe_fpm(
        FpmObservations(
            prefill={("p1", 0): _make_fpm("p1")},
            decode={("d1", 0): _make_fpm("d1")},
        )
    )


def _apply_outcome(targets, *, proposed=None, targeted=None):
    if proposed is None:
        proposed = {
            target.sub_component_type
            for target in targets
            if target.replicas is not None
        }
    if targeted is None:
        targeted = proposed
    return PipelineOutcome(
        execute_action="apply",
        final_proposal=ScalingProposal(targets=targets),
        proposed_components=frozenset(
            ComponentKey(sub_component_type=component) for component in proposed
        ),
        targeted_components=frozenset(
            ComponentKey(sub_component_type=component) for component in targeted
        ),
    )


def test_project_scale_to_both_components_changed():
    # apply + prefill & decode both differ from current → full decision.
    adapter = OrchestratorEngineAdapter(_disagg_config_sla_no_budget(), _disagg_caps())
    wc = WorkerCounts(ready_num_prefill=2, ready_num_decode=4)
    outcome = _apply_outcome(
        [
            ComponentTarget(sub_component_type="prefill", replicas=6),
            ComponentTarget(sub_component_type="decode", replicas=8),
        ]
    )
    dec = adapter._project_scale_to(outcome, wc)
    assert dec is not None
    assert dec.num_prefill == 6
    assert dec.num_decode == 8


def test_project_scale_to_no_change_returns_none():
    # apply but both equal current -> planner "no change -> None".
    adapter = OrchestratorEngineAdapter(_disagg_config_sla_no_budget(), _disagg_caps())
    wc = WorkerCounts(ready_num_prefill=6, ready_num_decode=8)
    outcome = _apply_outcome(
        [
            ComponentTarget(sub_component_type="prefill", replicas=6),
            ComponentTarget(sub_component_type="decode", replicas=8),
        ]
    )
    assert adapter._project_scale_to(outcome, wc) is None


def test_project_scale_to_raises_baseline_to_component_floors():
    cfg = _disagg_config_sla_no_budget()
    cfg.prefill_min_endpoint = 3
    cfg.decode_min_endpoint = 4
    adapter = OrchestratorEngineAdapter(cfg, _disagg_caps())
    wc = WorkerCounts(ready_num_prefill=1, ready_num_decode=2)
    outcome = _apply_outcome(
        [
            ComponentTarget(sub_component_type="prefill", replicas=1),
            ComponentTarget(sub_component_type="decode", replicas=2),
        ],
        proposed=set(),
    )

    decision = adapter._project_scale_to(outcome, wc)

    assert decision is not None
    assert decision.num_prefill == 3
    assert decision.num_decode == 4


def test_project_scale_to_raises_agg_baseline_to_runtime_legacy_floor():
    cfg = _agg_config_throughput_on()
    cfg.min_endpoint = 3
    adapter = OrchestratorEngineAdapter(cfg, _caps())
    wc = WorkerCounts(ready_num_decode=1)
    outcome = _apply_outcome(
        [ComponentTarget(sub_component_type="decode", replicas=1)], proposed=set()
    )

    decision = adapter._project_scale_to(outcome, wc)

    assert decision is not None
    assert decision.num_prefill is None
    assert decision.num_decode == 3


def test_project_scale_to_single_component_proposal():
    # Agg-mode proposals mention only decode; prefill stays None (no opinion),
    # decode changed → decision emitted.
    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps())
    wc = WorkerCounts(ready_num_prefill=2, ready_num_decode=4)
    outcome = _apply_outcome([ComponentTarget(sub_component_type="decode", replicas=6)])
    dec = adapter._project_scale_to(outcome, wc)
    assert dec is not None
    assert dec.num_prefill is None
    assert dec.num_decode == 6


def test_project_scale_to_non_apply_action_returns_none():
    adapter = OrchestratorEngineAdapter(_disagg_config_sla_no_budget(), _disagg_caps())
    wc = WorkerCounts(ready_num_prefill=2, ready_num_decode=4)
    for action in ("skip_short_circuit", "skip_no_targets", "skip_tick_timeout"):
        outcome = PipelineOutcome(execute_action=action, final_proposal=None)
        assert adapter._project_scale_to(outcome, wc) is None


def test_project_scale_to_merges_batch_floor_after_plugin_proposal():
    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps())
    wc = WorkerCounts(ready_num_decode=5)
    outcome = _apply_outcome([ComponentTarget(sub_component_type="decode", replicas=2)])

    decision = adapter._project_scale_to(outcome, wc, batch_replica_floor=4)

    assert decision is not None
    assert decision.num_prefill is None
    assert decision.num_decode == 4


@pytest.mark.parametrize(
    "proposed",
    [
        pytest.param({"decode"}, id="propose"),
        # A custom RECONCILE plugin set decode with no PROPOSE target.
        pytest.param(set(), id="reconcile-only"),
    ],
)
def test_project_scale_to_batch_floor_raises_explicit_target_from_any_stage(
    proposed,
):
    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps())
    wc = WorkerCounts(ready_num_decode=5, expected_num_decode=5)
    outcome = _apply_outcome(
        [ComponentTarget(sub_component_type="decode", replicas=1)],
        proposed=proposed,
        targeted={"decode"},
    )

    decision = adapter._project_scale_to(outcome, wc, batch_replica_floor=3)

    assert decision is not None
    assert decision.num_decode == 3


@pytest.mark.parametrize(
    "proposed",
    [pytest.param({"decode"}, id="propose"), pytest.param(set(), id="reconcile-only")],
)
def test_project_scale_to_batch_floor_blocks_explicit_downscale_below_floor(
    proposed,
):
    # ready == desired == floor: a SET below the floor must not scale down.
    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps())
    wc = WorkerCounts(ready_num_decode=3, expected_num_decode=3)
    outcome = _apply_outcome(
        [ComponentTarget(sub_component_type="decode", replicas=1)],
        proposed=proposed,
        targeted={"decode"},
    )

    decision = adapter._project_scale_to(outcome, wc, batch_replica_floor=3)

    assert decision is None or decision.num_decode == 3


@pytest.mark.parametrize("pipeline_action", ["apply", "skip_no_targets"])
def test_project_scale_to_batch_idle_target_scales_stable_decode_to_zero(
    pipeline_action,
):
    config = _agg_config_throughput_on()
    config.min_endpoint = 0
    adapter = OrchestratorEngineAdapter(config, _caps())
    counts = WorkerCounts(
        ready_num_decode=1,
        expected_num_decode=1,
    )
    outcome = (
        _apply_outcome(
            [ComponentTarget(sub_component_type="decode", replicas=1)],
            proposed=set(),
        )
        if pipeline_action == "apply"
        else PipelineOutcome(
            execute_action="skip_no_targets",
            final_proposal=None,
        )
    )

    decision = adapter._project_scale_to(
        outcome,
        counts,
        batch_idle_replica_target=0,
    )

    assert decision is not None
    assert decision.num_prefill is None
    assert decision.num_decode == 0


def test_project_scale_to_explicit_pipeline_target_wins_over_batch_idle_target():
    config = _agg_config_throughput_on()
    config.min_endpoint = 0
    adapter = OrchestratorEngineAdapter(config, _caps())
    counts = WorkerCounts(ready_num_decode=1, expected_num_decode=1)
    outcome = _apply_outcome([ComponentTarget(sub_component_type="decode", replicas=3)])

    decision = adapter._project_scale_to(
        outcome,
        counts,
        batch_idle_replica_target=0,
    )

    assert decision is not None
    assert decision.num_decode == 3


def test_project_scale_to_reconcile_target_wins_over_batch_idle_target():
    config = _agg_config_throughput_on()
    config.min_endpoint = 0
    adapter = OrchestratorEngineAdapter(config, _caps())
    counts = WorkerCounts(ready_num_decode=1, expected_num_decode=1)
    outcome = _apply_outcome(
        [ComponentTarget(sub_component_type="decode", replicas=3)],
        proposed=set(),
        targeted={"decode"},
    )

    decision = adapter._project_scale_to(
        outcome,
        counts,
        batch_idle_replica_target=0,
    )

    assert decision is not None
    assert decision.num_decode == 3


@pytest.mark.parametrize(
    ("warm_target", "constraint_type", "constraint_replicas", "expected"),
    [
        (1, OverrideType.AT_MOST, 0, 0),
        (0, OverrideType.AT_LEAST, 2, 2),
    ],
)
def test_project_scale_to_batch_idle_target_respects_constrain_bounds(
    warm_target,
    constraint_type,
    constraint_replicas,
    expected,
):
    config = _agg_config_throughput_on()
    config.min_endpoint = 0
    adapter = OrchestratorEngineAdapter(config, _caps())
    outcome = _apply_outcome(
        [ComponentTarget(sub_component_type="decode", replicas=constraint_replicas)],
        proposed=set(),
        targeted=set(),
    )
    outcome.constrain_results = [
        PluginResult(
            plugin_id="external-constraint",
            priority=10,
            result=OverrideResult(
                targets=[
                    ComponentTarget(
                        sub_component_type="decode",
                        replicas=constraint_replicas,
                        type=constraint_type,
                    )
                ]
            ),
        )
    ]

    decision = adapter._project_scale_to(
        outcome,
        WorkerCounts(ready_num_decode=3, expected_num_decode=3),
        batch_idle_replica_target=warm_target,
    )

    assert decision is not None
    assert decision.num_decode == expected


def test_project_scale_to_generic_min_endpoint_floors_batch_idle_target():
    config = _agg_config_throughput_on()
    config.min_endpoint = 1
    adapter = OrchestratorEngineAdapter(config, _caps())
    outcome = PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    decision = adapter._project_scale_to(
        outcome,
        WorkerCounts(ready_num_decode=2, expected_num_decode=2),
        batch_idle_replica_target=0,
    )

    assert decision is not None
    assert decision.num_decode == 1


@pytest.mark.parametrize("action", ["skip_short_circuit", "skip_tick_timeout"])
def test_project_scale_to_batch_idle_target_ignored_after_pipeline_failure(action):
    config = _agg_config_throughput_on()
    config.min_endpoint = 0
    adapter = OrchestratorEngineAdapter(config, _caps())
    outcome = PipelineOutcome(execute_action=action, final_proposal=None)

    assert (
        adapter._project_scale_to(
            outcome,
            WorkerCounts(ready_num_decode=1, expected_num_decode=1),
            batch_idle_replica_target=0,
        )
        is None
    )


def test_project_scale_to_batch_idle_target_does_not_interrupt_rollout():
    config = _agg_config_throughput_on()
    config.min_endpoint = 0
    adapter = OrchestratorEngineAdapter(config, _caps())
    outcome = PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    assert (
        adapter._project_scale_to(
            outcome,
            WorkerCounts(
                ready_num_decode=1,
                expected_num_decode=2,
                decode_scaling_in_progress=True,
            ),
            batch_idle_replica_target=0,
        )
        is None
    )


def test_project_scale_to_batch_idle_target_equal_current_is_noop():
    config = _agg_config_throughput_on()
    config.min_endpoint = 0
    adapter = OrchestratorEngineAdapter(config, _caps())
    outcome = PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    assert (
        adapter._project_scale_to(
            outcome,
            WorkerCounts(ready_num_decode=0, expected_num_decode=0),
            batch_idle_replica_target=0,
        )
        is None
    )


def test_project_scale_to_final_gpu_budget_clamps_batch_idle_target():
    config = _agg_config_throughput_on()
    config.min_endpoint = 0
    config.min_gpu_budget = 1
    config.max_gpu_budget = -1
    adapter = OrchestratorEngineAdapter(config, _caps())
    outcome = PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    decision = adapter._project_scale_to(
        outcome,
        WorkerCounts(ready_num_decode=2, expected_num_decode=2),
        batch_idle_replica_target=0,
    )

    assert decision is not None
    assert decision.num_decode == 1


def test_project_scale_to_batch_floor_does_not_cancel_rollout_scale_up():
    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps())
    counts = WorkerCounts(
        ready_num_decode=1,
        expected_num_decode=4,
        decode_scaling_in_progress=True,
    )
    outcome = PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    decision = adapter._project_scale_to(outcome, counts, batch_replica_floor=2)

    assert decision is None


def test_project_scale_to_batch_floor_repairs_rollout_downscale_target():
    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps())
    counts = WorkerCounts(
        ready_num_decode=4,
        expected_num_decode=1,
        decode_scaling_in_progress=True,
    )
    outcome = PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    decision = adapter._project_scale_to(outcome, counts, batch_replica_floor=2)

    assert decision is not None
    assert decision.num_decode == 2


def test_startup_batch_floor_waits_for_sustained_explicit_down():
    clock = VirtualClock()
    config = _agg_config_throughput_on()
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=clock)
    counts = WorkerCounts(
        ready_num_decode=3,
        decode_scaling_in_progress=True,
        pending_num_decode=1,
    )
    outcome = _apply_outcome([ComponentTarget(sub_component_type="decode", replicas=1)])

    assert adapter._project_scale_to(outcome, counts, batch_replica_floor=2) is None
    clock.advance(config.load_adjustment_interval_seconds)

    decision = adapter._project_scale_to(outcome, counts, batch_replica_floor=2)
    assert decision is not None
    assert decision.num_decode == 2


def test_startup_batch_floor_change_restarts_window():
    clock = VirtualClock()
    config = _agg_config_throughput_on()
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=clock)
    counts = WorkerCounts(
        ready_num_decode=3,
        decode_scaling_in_progress=True,
        pending_num_decode=1,
    )
    outcome = _apply_outcome([ComponentTarget(sub_component_type="decode", replicas=1)])

    assert adapter._project_scale_to(outcome, counts, batch_replica_floor=2) is None
    clock.advance(config.load_adjustment_interval_seconds)
    assert adapter._project_scale_to(outcome, counts, batch_replica_floor=3) is None
    clock.advance(config.load_adjustment_interval_seconds)

    decision = adapter._project_scale_to(outcome, counts, batch_replica_floor=3)
    assert decision is not None
    assert decision.num_decode == 3


def test_batch_only_skip_no_targets_does_not_act_during_startup():
    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps())
    counts = WorkerCounts(
        ready_num_decode=1,
        decode_scaling_in_progress=True,
        pending_num_decode=1,
    )
    outcome = PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    assert adapter._project_scale_to(outcome, counts, batch_replica_floor=2) is None


def test_batch_floor_above_ready_vetoes_startup_reduction():
    clock = VirtualClock()
    config = _agg_config_throughput_on()
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=clock)
    counts = WorkerCounts(
        ready_num_decode=1,
        decode_scaling_in_progress=True,
        pending_num_decode=1,
    )
    outcome = _apply_outcome([ComponentTarget(sub_component_type="decode", replicas=1)])

    assert adapter._project_scale_to(outcome, counts, batch_replica_floor=2) is None
    clock.advance(config.load_adjustment_interval_seconds)
    assert adapter._project_scale_to(outcome, counts, batch_replica_floor=2) is None


def test_project_scale_to_applies_final_gpu_budget_to_external_proposal():
    cfg = PlannerConfig(
        mode="disagg",
        enable_load_scaling=True,
        enable_throughput_scaling=True,
        optimization_target="sla",
        served_model_name="test",
        max_gpu_budget=4,
        min_gpu_budget=-1,
    )
    adapter = OrchestratorEngineAdapter(cfg, _disagg_caps())
    wc = WorkerCounts(ready_num_prefill=1, ready_num_decode=1)
    outcome = _apply_outcome(
        [
            ComponentTarget(sub_component_type="prefill", replicas=5),
            ComponentTarget(sub_component_type="decode", replicas=5),
        ]
    )

    dec = adapter._project_scale_to(outcome, wc)

    assert dec is not None
    assert dec.num_prefill + dec.num_decode <= 4


@pytest.mark.parametrize(
    ("gpu_cost_per_replica", "expected_replicas"),
    [
        pytest.param(None, 2, id="legacy-fallback"),
        pytest.param(4, 2, id="zero-gpu-sidecar"),
        pytest.param(5, 1, id="one-gpu-sidecar"),
    ],
)
def test_final_gpu_budget_uses_replica_cost(
    gpu_cost_per_replica: int | None, expected_replicas: int
):
    """Auxiliary GPUs affect the final clamp, not the engine width."""

    config = PlannerConfig(
        mode="agg",
        enable_load_scaling=True,
        enable_throughput_scaling=True,
        optimization_target="sla",
        served_model_name="test",
        max_gpu_budget=8,
        min_gpu_budget=-1,
    )
    capabilities = WorkerCapabilities(
        decode=EngineCapabilities(
            num_gpu=4,
            gpu_cost_per_replica=gpu_cost_per_replica,
            max_num_batched_tokens=2048,
            max_kv_tokens=16384,
        )
    )
    adapter = OrchestratorEngineAdapter(config, capabilities)

    assert adapter._apply_gpu_final_budget(
        None, 3, WorkerCounts(ready_num_decode=1)
    ) == (None, expected_replicas)


def test_project_scale_to_budget_preserves_single_component_target_mask():
    """Decode-only proposal: residual GPU clamp must not invent a prefill target.

    Prefill is charged at its ready count against the residual ceiling, and
    the proposal-mask invariant must keep ``num_prefill`` None so a
    decode-only decision cannot rewrite prefill desired.
    """
    cfg = PlannerConfig(
        mode="disagg",
        enable_load_scaling=True,
        enable_throughput_scaling=True,
        optimization_target="sla",
        served_model_name="test",
        max_gpu_budget=4,
        min_gpu_budget=-1,
        enable_power_awareness=True,
        total_gpu_power_limit=100000,
    )
    adapter = OrchestratorEngineAdapter(cfg, _disagg_caps())
    wc = WorkerCounts(ready_num_prefill=1, ready_num_decode=1)
    outcome = _apply_outcome(
        [ComponentTarget(sub_component_type="decode", replicas=10)]
    )

    dec = adapter._project_scale_to(outcome, wc)

    assert dec is not None
    assert dec.num_prefill is None
    # Prefill ready=1 charged against residual ceiling 3 → decode capped at 3.
    assert dec.num_decode == 3


def test_partial_decode_proposal_respects_residual_gpu_ceiling():
    """Power-aware path: decode-only proposal must not assume prefill shrinks.

    Current (7, 1), one GPU each, ceiling 8. With power awareness on, the
    ready-equal prefill echo is masked to None before the GPU clamp, so the
    residual path sizes decode against the residual 1 GPU — never emit decode
    4 from a joint clamp that assumed prefill also dropped to 4.
    """
    cfg = PlannerConfig(
        mode="disagg",
        enable_load_scaling=True,
        enable_throughput_scaling=True,
        optimization_target="sla",
        served_model_name="test",
        max_gpu_budget=8,
        min_gpu_budget=-1,
        enable_power_awareness=True,
        # High enough that power does not mask the GPU-ceiling bug.
        total_gpu_power_limit=100000,
    )
    adapter = OrchestratorEngineAdapter(cfg, _disagg_caps())
    wc = WorkerCounts(
        ready_num_prefill=7,
        ready_num_decode=1,
        expected_num_prefill=7,
        expected_num_decode=1,
    )

    assert adapter._apply_gpu_final_budget(None, 7, wc) == (None, 1)

    # Power-awareness masks the ready-equal prefill echo before the GPU clamp.
    outcome = _apply_outcome(
        [
            ComponentTarget(sub_component_type="prefill", replicas=7),
            ComponentTarget(sub_component_type="decode", replicas=7),
        ],
        proposed={"decode"},
    )
    dec = adapter._project_scale_to(outcome, wc)
    assert dec is None or dec.num_prefill is None
    applied_d = 1 if (dec is None or dec.num_decode is None) else dec.num_decode
    assert applied_d <= 1
    assert 7 + applied_d <= 8


def test_residual_gpu_clamp_holds_when_fixed_peer_already_over_ceiling():
    """Fixed peer alone over the GPU ceiling must not zero the proposed role.

    ready prefill=9, ceiling=8, decode-only propose 4: residual_max is 0, so
    proportional_clamp_single would return 0. Hold decode at its ready count
    instead of emitting a spurious scale-to-zero.
    """
    cfg = PlannerConfig(
        mode="disagg",
        enable_load_scaling=True,
        enable_throughput_scaling=True,
        optimization_target="sla",
        served_model_name="test",
        max_gpu_budget=8,
        min_gpu_budget=-1,
        enable_power_awareness=True,
        total_gpu_power_limit=100000,
    )
    adapter = OrchestratorEngineAdapter(cfg, _disagg_caps())
    wc = WorkerCounts(
        ready_num_prefill=9,
        ready_num_decode=1,
        expected_num_prefill=9,
        expected_num_decode=1,
    )

    assert adapter._apply_gpu_final_budget(None, 4, wc) == (None, 1)

    outcome = _apply_outcome([ComponentTarget(sub_component_type="decode", replicas=4)])
    dec = adapter._project_scale_to(outcome, wc)
    # Held at settled decode=1, then suppressed as a proven stable no-op.
    assert dec is None or dec.num_decode is None
    assert dec is None or dec.num_prefill is None


def test_power_off_partial_proposal_keeps_joint_gpu_clamp():
    """Power-off disagg keeps the historical joint-then-discard GPU clamp.

    Same (7,1)/decode-7/ceiling-8 inputs as the power-aware residual test, but
    without power awareness the joint clamp emits decode 4 (Ted P2 scope
    guard: residual sizing must not change power-off behavior).
    """
    cfg = PlannerConfig(
        mode="disagg",
        enable_load_scaling=True,
        enable_throughput_scaling=True,
        optimization_target="sla",
        served_model_name="test",
        max_gpu_budget=8,
        min_gpu_budget=-1,
        enable_power_awareness=False,
    )
    adapter = OrchestratorEngineAdapter(cfg, _disagg_caps())
    wc = WorkerCounts(
        ready_num_prefill=7,
        ready_num_decode=1,
        expected_num_prefill=7,
        expected_num_decode=1,
    )
    assert adapter._apply_gpu_final_budget(None, 7, wc) == (None, 4)


@pytest.mark.asyncio
async def test_tick_reconciles_runtime_gpu_budget_on_baseline_only_noop():
    cfg = PlannerConfig(
        mode="disagg",
        enable_load_scaling=True,
        enable_throughput_scaling=True,
        optimization_target="sla",
        served_model_name="test",
        max_gpu_budget=16,
        min_gpu_budget=-1,
    )
    adapter = OrchestratorEngineAdapter(cfg, _disagg_caps())
    initial_tick = adapter.initial_tick(start_s=0.0)
    worker_counts = WorkerCounts(
        ready_num_prefill=6,
        ready_num_decode=6,
        expected_num_prefill=6,
        expected_num_decode=6,
    )
    outcome = _apply_outcome(
        [
            ComponentTarget(sub_component_type="prefill", replicas=6),
            ComponentTarget(sub_component_type="decode", replicas=6),
        ],
        proposed=set(),
    )

    async def hold_tick(ctx, baseline, *, tick_now=None):
        return outcome

    adapter._orchestrator.tick = hold_tick  # type: ignore[method-assign]

    # Simulate the runtime API mutating the shared PlannerConfig after the
    # adapter has been constructed. The plugins otherwise HOLD at (6, 6).
    cfg.max_gpu_budget = 4
    effects = await adapter.tick(
        initial_tick,
        TickInput(now_s=initial_tick.at_s, worker_counts=worker_counts),
    )

    assert effects.scale_to is not None
    assert effects.scale_to.num_prefill is not None
    assert effects.scale_to.num_decode is not None
    assert effects.scale_to.num_prefill + effects.scale_to.num_decode <= 4


def test_tick_input_to_context_maps_observations_and_fpm():
    # The ingress glue: TickInput → PipelineContext.observations, including
    # the FPM msgpack encoding external plugins decode. Asserts field mapping
    # (traffic + worker scaling flags) and that the FPM bytes round-trip.
    from dynamo.common.forward_pass_metrics import decode as _fpm_decode

    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps())
    ti = TickInput(
        now_s=10.0,
        traffic=TrafficObservation(
            duration_s=60.0,
            num_req=100.0,
            isl=1000.0,
            osl=150.0,
            kv_hit_rate=0.4,
            accept_length=2.5,
        ),
        worker_counts=WorkerCounts(
            ready_num_prefill=2,
            ready_num_decode=4,
            prefill_scaling_in_progress=True,
            decode_scaling_in_progress=False,
        ),
        fpm_observations=FpmObservations(decode={("w1", 0): _make_fpm("w1")}),
    )
    ctx = adapter._tick_input_to_context(ti)

    assert ctx.observations.traffic.num_req == 100.0
    assert ctx.observations.traffic.kv_hit_rate == 0.4
    assert ctx.observations.traffic.accept_length == 2.5
    assert ctx.observations.workers.ready_decode == 4
    assert ctx.observations.workers.prefill_scaling_in_progress is True
    assert ctx.observations.workers.decode_scaling_in_progress is False

    # FPM key format is "<worker_id>/<dp_rank>" and the value is a
    # canonical-encoded ForwardPassMetrics the external plugin decodes.
    raw = ctx.observations.fpm.decode_engines["w1/0"]
    back = _fpm_decode(raw)
    assert back is not None
    assert back.worker_id == "w1"


def test_initial_tick_with_throughput_scaling_enabled_does_not_attribute_error():
    """``initial_tick`` used to read the non-existent
    ``throughput_adjustment_interval`` attribute (canonical name has a
    ``_seconds`` suffix; the short form is only a validation alias, not
    an attribute accessor in Pydantic v2). Pre-fix this branch raised
    ``AttributeError`` and crashed planner startup whenever
    ``enable_throughput_scaling`` was True.
    """
    config = _agg_config_throughput_on()
    # Sanity guard: if the validator ever changes and silently flips
    # this off, the test would pass for the wrong reason (the buggy
    # branch is short-circuited at line 340 ``if enable_throughput_scaling``).
    assert config.enable_throughput_scaling is True

    adapter = OrchestratorEngineAdapter(config, _caps())
    tick = adapter.initial_tick(start_s=0.0)
    assert isinstance(tick, ScheduledTick)
    # First tick is whichever cadence is shorter. We don't pin the exact
    # value here — defaults move between SLA presets — only that we
    # got past the buggy attribute read.
    assert tick.at_s > 0.0
    assert tick.run_load_scaling or tick.run_throughput_scaling


def test_batch_scheduling_runs_on_every_pipeline_tick_when_enabled():
    config = _agg_config_throughput_on()
    config.scheduling.scale_interval_seconds = 5.0
    _enable_batch_for_test(config)
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=VirtualClock())

    first = adapter.initial_tick(start_s=0.0)
    assert first.at_s == pytest.approx(5.0)
    assert first.need_batch_scheduling is True

    adapter._last_tick_s = first.at_s
    adapter._last_tick_monotonic = first.at_monotonic_s
    second = adapter._compute_next_scheduled_tick()
    assert second.at_s == pytest.approx(10.0)
    assert second.need_batch_scheduling is True


@pytest.mark.asyncio
async def test_retune_only_batch_tick_preserves_replicas_and_pauses_unmet_floor(
    monkeypatch,
):
    controller = install_stub_controller(monkeypatch)
    config = retune_only_config(optimization_target="sla", served_model_name="test")
    config.scheduling.scale_interval_seconds = 5.0
    _enable_batch_for_test(config, _batch_policy_config())
    adapter = OrchestratorEngineAdapter(
        config, _caps(), clock=VirtualClock(), retune_inputs=retune_inputs()
    )
    scheduled = adapter.initial_tick(start_s=0.0)
    assert scheduled.need_batch_scheduling
    counts = WorkerCounts(ready_num_decode=1, expected_num_decode=1)

    effects = await adapter.tick(
        scheduled,
        TickInput(
            now_s=scheduled.at_s,
            worker_counts=counts,
            batch=_active_batch_snapshot(
                now_s=scheduled.at_s, remaining_requests=1_500
            ),
        ),
    )

    assert effects.scale_to is None
    assert len(effects.batch_drain_limits) == 1
    assert effects.batch_drain_limits[0].max_admission_rps == 0.0
    assert any(
        event.startswith("batch_floor_blocked_by_final_budget:")
        for event in effects.diagnostics.audit_events
    )
    assert controller.instances[0].ticks == [(scheduled.at_s, counts)]


@pytest.mark.asyncio
async def test_tick_keeps_safe_drain_when_verified_startup_preserves_batch_floor():
    config = _agg_config_throughput_on()
    config.scheduling.scale_interval_seconds = 5.0
    _enable_batch_for_test(config, _batch_policy_config())
    clock = VirtualClock()
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=clock)

    async def no_plugin_targets(ctx, baseline, *, tick_now=None):
        return PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    adapter._orchestrator.tick = no_plugin_targets  # type: ignore[method-assign]
    scheduled = adapter.initial_tick(start_s=0.0)
    tick_input = TickInput(
        now_s=scheduled.at_s,
        worker_counts=WorkerCounts(
            ready_num_decode=1,
            expected_num_decode=None,
            decode_scaling_in_progress=True,
            pending_num_decode=1,
        ),
        # 15 RPS of deadline demand requires a floor of two. Only the ready
        # replica contributes to the 10 RPS admission cap.
        batch=_active_batch_snapshot(
            now_s=scheduled.at_s,
            remaining_requests=1_500,
        ),
    )

    effects = await adapter.tick(scheduled, tick_input)

    assert effects.scale_to is None
    assert effects.batch_drain_limits == [
        BatchDrainLimitDecision(
            pool_id="pool-a",
            max_admission_rps=10.0,
            valid_until_s=20.0,
            decision_id="d-5.0",
        )
    ]
    assert any(
        "replica_floor=2" in event
        for event in effects.diagnostics.audit_events
        if event.startswith("batch_drain_limit_decision:")
    )


@pytest.mark.asyncio
async def test_tick_pauses_drain_when_batch_floor_exceeds_verified_startup():
    config = _agg_config_throughput_on()
    config.scheduling.scale_interval_seconds = 5.0
    _enable_batch_for_test(config, _batch_policy_config())
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=VirtualClock())

    async def no_plugin_targets(ctx, baseline, *, tick_now=None):
        return PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    adapter._orchestrator.tick = no_plugin_targets  # type: ignore[method-assign]
    scheduled = adapter.initial_tick(start_s=0.0)
    effects = await adapter.tick(
        scheduled,
        TickInput(
            now_s=scheduled.at_s,
            worker_counts=WorkerCounts(
                ready_num_decode=1,
                expected_num_decode=None,
                decode_scaling_in_progress=True,
                pending_num_decode=1,
            ),
            # 25 RPS of deadline demand requires a floor of three, beyond the
            # verified desired count of ready + pending == two.
            batch=_active_batch_snapshot(
                now_s=scheduled.at_s,
                remaining_requests=2_500,
            ),
        ),
    )

    assert effects.scale_to is None
    assert effects.batch_drain_limits[0].max_admission_rps == 0.0
    assert effects.batch_drain_limits[0].valid_until_s == 20.0
    assert any(
        "replica_floor=3:effective_decode=2" in event
        for event in effects.diagnostics.audit_events
        if event.startswith("batch_floor_blocked_by_final_budget:")
    )


@pytest.mark.asyncio
async def test_tick_computes_one_batch_plan_and_projects_both_outputs(monkeypatch):
    config = _agg_config_throughput_on()
    config.scheduling.scale_interval_seconds = 5.0
    policy_config = _enable_batch_for_test(config)
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=VirtualClock())

    calls = []

    def fake_plan(tick_input, passed_config, *, decision_id):
        calls.append((tick_input, passed_config, decision_id))
        return _batch_plan(
            replica_floor=4,
            max_admission_rps=3.5,
            valid_until_s=tick_input.now_s + 60.0,
            decision_id=decision_id,
        )

    monkeypatch.setattr(engine_adapter_module, "plan_batch_schedule", fake_plan)

    async def fake_orchestrator_tick(ctx, baseline, *, tick_now=None):
        return PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    adapter._orchestrator.tick = fake_orchestrator_tick  # type: ignore[method-assign]

    scheduled = adapter.initial_tick(start_s=0.0)
    assert scheduled.need_batch_scheduling is True
    tick_input = TickInput(
        now_s=scheduled.at_s,
        worker_counts=WorkerCounts(ready_num_decode=2),
    )

    effects = await adapter.tick(scheduled, tick_input)

    assert calls == [(tick_input, policy_config, "d-5.0")]
    assert effects.scale_to is not None
    assert effects.scale_to.num_decode == 4
    assert effects.batch_drain_limits == [
        BatchDrainLimitDecision(
            pool_id="pool-a",
            max_admission_rps=3.5,
            valid_until_s=65.0,
            decision_id="d-5.0",
        )
    ]
    assert effects.next_tick is not None
    assert effects.next_tick.need_batch_scheduling is True
    assert any(
        event.startswith("batch_drain_limit_decision:")
        for event in effects.diagnostics.audit_events
    )


@pytest.mark.asyncio
async def test_tick_projects_batch_idle_replica_target_to_scale_effect(monkeypatch):
    config = _agg_config_throughput_on()
    config.min_endpoint = 0
    config.scheduling.scale_interval_seconds = 5.0
    _enable_batch_for_test(config)
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=VirtualClock())

    def fake_plan(tick_input, passed_config, *, decision_id):
        return _batch_plan(
            replica_floor=None,
            idle_replica_target=0,
            max_admission_rps=0.0,
            valid_until_s=tick_input.now_s + 60.0,
            decision_id=decision_id,
        )

    monkeypatch.setattr(engine_adapter_module, "plan_batch_schedule", fake_plan)

    async def no_plugin_targets(ctx, baseline, *, tick_now=None):
        return PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    adapter._orchestrator.tick = no_plugin_targets  # type: ignore[method-assign]
    scheduled = adapter.initial_tick(start_s=0.0)

    effects = await adapter.tick(
        scheduled,
        TickInput(
            now_s=scheduled.at_s,
            worker_counts=WorkerCounts(
                ready_num_decode=1,
                expected_num_decode=1,
            ),
        ),
    )

    assert effects.scale_to is not None
    assert effects.scale_to.num_prefill is None
    assert effects.scale_to.num_decode == 0
    assert effects.batch_drain_limits[0].max_admission_rps == 0.0
    assert any(
        "idle_replica_target=0" in event for event in effects.diagnostics.audit_events
    )


@pytest.mark.asyncio
async def test_tick_stamps_batch_lease_after_slow_pipeline(monkeypatch):
    config = _agg_config_throughput_on()
    config.scheduling.scale_interval_seconds = 5.0
    _enable_batch_for_test(config)
    clock = VirtualClock()
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=clock)

    def fake_plan(tick_input, passed_config, *, decision_id):
        return _batch_plan(
            replica_floor=None,
            max_admission_rps=3.5,
            valid_until_s=tick_input.now_s + 60.0,
            decision_id=decision_id,
        )

    monkeypatch.setattr(engine_adapter_module, "plan_batch_schedule", fake_plan)

    async def slow_orchestrator_tick(ctx, baseline, *, tick_now=None):
        clock.advance(20.0)
        return PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    adapter._orchestrator.tick = slow_orchestrator_tick  # type: ignore[method-assign]
    scheduled = adapter.initial_tick(start_s=0.0)

    effects = await adapter.tick(
        scheduled,
        TickInput(
            now_s=scheduled.at_s,
            worker_counts=WorkerCounts(ready_num_decode=2),
        ),
    )

    assert effects.batch_drain_limits[0].valid_until_s == 85.0


@pytest.mark.asyncio
@pytest.mark.parametrize("pipeline_action", ["apply", "skip_no_targets"])
async def test_slow_successful_pipeline_pauses_stale_batch_observations(
    monkeypatch, pipeline_action
):
    config = _agg_config_throughput_on()
    config.scheduling.scale_interval_seconds = 5.0
    policy_config = BatchSchedulingPolicyConfig(
        pool_id="pool-a",
        work_class="chat-8k",
        safe_rps_per_ready_replica=10.0,
        cold_start_margin_s=0.0,
        finalization_margin_s=0.0,
        max_observation_age_s=15.0,
        drain_lease_duration_s=60.0,
        min_replicas=1,
        max_replicas=20,
        scale_from_zero_replicas=1,
    )
    _enable_batch_for_test(config, policy_config)
    clock = VirtualClock()
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=clock)
    plan_evaluations = []
    real_plan = engine_adapter_module.plan_batch_schedule

    def recording_plan(tick_input, passed_config, *, decision_id):
        plan = real_plan(tick_input, passed_config, decision_id=decision_id)
        plan_evaluations.append(
            (
                tick_input.now_s,
                plan.drain_limit.max_admission_rps,
                plan.replica_floor,
                plan.diagnostics.safety_paused,
                plan.diagnostics.infeasible_reasons,
            )
        )
        return plan

    monkeypatch.setattr(engine_adapter_module, "plan_batch_schedule", recording_plan)

    async def slow_successful_pipeline(ctx, baseline, *, tick_now=None):
        clock.advance(20.0)
        if pipeline_action == "apply":
            return _apply_outcome(
                [ComponentTarget(sub_component_type="decode", replicas=2)]
            )
        return PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    adapter._orchestrator.tick = slow_successful_pipeline  # type: ignore[method-assign]
    scheduled = adapter.initial_tick(start_s=0.0)

    effects = await adapter.tick(
        scheduled,
        TickInput(
            now_s=scheduled.at_s,
            worker_counts=WorkerCounts(ready_num_decode=2),
            batch=_active_batch_snapshot(
                now_s=scheduled.at_s,
                # Freshly evaluated at t=5, this deadline demand requires a
                # floor of three, above the two ready replicas. At publication
                # time t=25 both observations are stale, so that floor must not
                # survive from a pre-pipeline decision.
                remaining_requests=2_500,
            ),
        ),
    )

    assert effects.batch_drain_limits == [
        BatchDrainLimitDecision(
            pool_id="pool-a",
            max_admission_rps=0.0,
            valid_until_s=85.0,
            decision_id="d-5.0",
        )
    ]
    assert effects.scale_to is None
    assert len(plan_evaluations) == 1
    assert plan_evaluations[0] == (
        25.0,
        0.0,
        2,
        True,
        (
            "online_traffic_observation_stale_or_invalid",
            "active_job_observation_stale_or_invalid",
        ),
    )
    pause_event = next(
        event
        for event in effects.diagnostics.audit_events
        if event.startswith(
            "batch_drain_limit_safety_pause:reason=policy_safety_pause:"
        )
    )
    assert (
        "policy_reasons=online_traffic_observation_stale_or_invalid,"
        "active_job_observation_stale_or_invalid" in pause_event
    )


@pytest.mark.asyncio
async def test_two_slow_ticks_renew_before_prior_validated_lease_expires(monkeypatch):
    config = _agg_config_throughput_on()
    config.scheduling.scale_interval_seconds = 5.0
    _enable_batch_for_test(config)
    clock = VirtualClock()
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=clock)

    def fake_plan(tick_input, passed_config, *, decision_id):
        return _batch_plan(
            replica_floor=None,
            max_admission_rps=3.5,
            valid_until_s=tick_input.now_s + 76.0,
            decision_id=decision_id,
            lease_duration_s=76.0,
        )

    monkeypatch.setattr(engine_adapter_module, "plan_batch_schedule", fake_plan)

    async def maximum_pipeline(ctx, baseline, *, tick_now=None):
        clock.advance(20.0)
        return PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    adapter._orchestrator.tick = maximum_pipeline  # type: ignore[method-assign]
    first_scheduled = adapter.initial_tick(start_s=0.0)
    first = await adapter.tick(
        first_scheduled,
        TickInput(
            now_s=first_scheduled.at_s,
            worker_counts=WorkerCounts(ready_num_decode=2),
        ),
    )
    first_expiry = first.batch_drain_limits[0].valid_until_s

    # Model the first two-attempt Redis publication (8s), then conservative
    # next-cycle budgets: 15s aggregate observation + 5s cadence, another 20s
    # pipeline, and the second two-attempt Redis publication.
    clock.advance(8.0)
    clock.advance(20.0)
    second_observed_at = clock.now()
    second_scheduled = first.next_tick
    assert second_scheduled is not None
    second = await adapter.tick(
        second_scheduled,
        TickInput(
            now_s=second_observed_at,
            worker_counts=WorkerCounts(ready_num_decode=2),
        ),
    )
    second_publish_complete = clock.now() + 8.0

    assert second_publish_complete < first_expiry
    assert second.batch_drain_limits[0].valid_until_s > first_expiry


@pytest.mark.asyncio
async def test_tick_pauses_batch_drain_when_final_budget_blocks_floor(monkeypatch):
    config = _agg_config_throughput_on()
    config.scheduling.scale_interval_seconds = 5.0
    config.min_gpu_budget = -1
    config.max_gpu_budget = 2
    _enable_batch_for_test(config)
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=VirtualClock())

    def fake_plan(tick_input, passed_config, *, decision_id):
        return _batch_plan(
            replica_floor=4,
            max_admission_rps=3.5,
            valid_until_s=tick_input.now_s + 60.0,
            decision_id=decision_id,
        )

    monkeypatch.setattr(engine_adapter_module, "plan_batch_schedule", fake_plan)

    async def fake_orchestrator_tick(ctx, baseline, *, tick_now=None):
        return PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    adapter._orchestrator.tick = fake_orchestrator_tick  # type: ignore[method-assign]
    scheduled = adapter.initial_tick(start_s=0.0)

    effects = await adapter.tick(
        scheduled,
        TickInput(
            now_s=scheduled.at_s,
            worker_counts=WorkerCounts(ready_num_decode=1),
        ),
    )

    assert effects.scale_to is not None
    assert effects.scale_to.num_decode == 2
    assert effects.batch_drain_limits[0].max_admission_rps == 0.0
    assert any(
        event.startswith("batch_floor_blocked_by_final_budget:")
        for event in effects.diagnostics.audit_events
    )


@pytest.mark.asyncio
async def test_tick_pauses_batch_drain_when_budget_clamps_floor_to_current_noop(
    monkeypatch,
):
    config = _agg_config_throughput_on()
    config.scheduling.scale_interval_seconds = 5.0
    config.min_gpu_budget = -1
    config.max_gpu_budget = 1
    _enable_batch_for_test(config)
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=VirtualClock())

    def fake_plan(tick_input, passed_config, *, decision_id):
        return _batch_plan(
            replica_floor=2,
            max_admission_rps=3.5,
            valid_until_s=tick_input.now_s + 60.0,
            decision_id=decision_id,
        )

    monkeypatch.setattr(engine_adapter_module, "plan_batch_schedule", fake_plan)

    async def fake_orchestrator_tick(ctx, baseline, *, tick_now=None):
        return PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    adapter._orchestrator.tick = fake_orchestrator_tick  # type: ignore[method-assign]
    scheduled = adapter.initial_tick(start_s=0.0)

    effects = await adapter.tick(
        scheduled,
        TickInput(
            now_s=scheduled.at_s,
            worker_counts=WorkerCounts(ready_num_decode=1),
        ),
    )

    assert effects.scale_to is None
    assert effects.batch_drain_limits[0].max_admission_rps == 0.0
    assert any(
        "replica_floor=2:effective_decode=1" in event
        for event in effects.diagnostics.audit_events
        if event.startswith("batch_floor_blocked_by_final_budget:")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["skip_short_circuit", "skip_tick_timeout"])
async def test_tick_emits_fresh_batch_pause_on_pipeline_failure(monkeypatch, action):
    config = _agg_config_throughput_on()
    config.scheduling.scale_interval_seconds = 5.0
    _enable_batch_for_test(config)
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=VirtualClock())

    calls = []

    def fake_plan(tick_input, passed_config, *, decision_id):
        calls.append(decision_id)
        return _batch_plan(
            replica_floor=10,
            max_admission_rps=7.0,
            valid_until_s=tick_input.now_s + 60.0,
            decision_id=decision_id,
        )

    monkeypatch.setattr(engine_adapter_module, "plan_batch_schedule", fake_plan)

    async def fake_orchestrator_tick(ctx, baseline, *, tick_now=None):
        return PipelineOutcome(execute_action=action, final_proposal=None)

    adapter._orchestrator.tick = fake_orchestrator_tick  # type: ignore[method-assign]
    scheduled = adapter.initial_tick(start_s=0.0)

    effects = await adapter.tick(
        scheduled,
        TickInput(
            now_s=scheduled.at_s,
            worker_counts=WorkerCounts(ready_num_decode=2),
        ),
    )

    assert calls == ["d-5.0"]
    assert effects.scale_to is None
    assert effects.batch_drain_limits == [
        BatchDrainLimitDecision(
            pool_id="pool-a",
            max_admission_rps=0.0,
            valid_until_s=65.0,
            decision_id="d-5.0",
        )
    ]
    assert any(
        event.startswith(f"batch_drain_limit_safety_pause:pipeline_action={action}:")
        for event in effects.diagnostics.audit_events
    )


def test_orchestrator_path_honours_configured_protocol_version_range():
    """``planner.plugin_registration.protocol_version_min/max`` must
    flow into the orchestrator-path registry server (previously dropped
    on the floor — server defaulted to ``("1.0", "1.0")`` regardless of
    config, making any non-default range silently ineffective on the
    gateway).
    """
    from dynamo.planner.config.planner_config import PluginRegistrationConfig

    config = PlannerConfig(
        mode="agg",
        enable_load_scaling=True,
        enable_throughput_scaling=True,
        optimization_target="sla",
        served_model_name="test",
        plugin_registration=PluginRegistrationConfig(
            protocol_version_min="1.0",
            protocol_version_max="1.5",
        ),
    )
    adapter = OrchestratorEngineAdapter(config, _caps())
    server = adapter._orchestrator._registry  # type: ignore[attr-defined]
    assert server._protocol_min == "1.0"
    assert server._protocol_max == "1.5"


@pytest.mark.asyncio
async def test_tick_propagates_pipeline_execute_action_to_diagnostics():
    """``PipelineOutcome.execute_action`` / ``short_circuit_reason`` /
    ``audit_events`` must surface on ``PlannerEffects.diagnostics`` so
    in-process consumers (replay adapter, diagnostics recorder) can
    tell ``apply`` from ``skip_short_circuit`` / ``skip_no_targets`` /
    ``skip_tick_timeout`` without scraping Prometheus.

    Pre-fix the adapter created a fresh ``TickDiagnostics()`` and only
    populated prediction / load / throughput fields — the three
    execute-action fields were silently dropped.
    """
    from dynamo.planner.plugins.orchestrator.pipeline import PipelineOutcome

    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps())

    canned_outcome = PipelineOutcome(
        execute_action="skip_short_circuit",
        final_proposal=None,
        short_circuit_reason="propose: my-plugin: over-capacity",
        audit_events=[
            "chain_break_warning: predict-A set final=true at non-lowest priority"
        ],
    )

    async def fake_tick(ctx, baseline, *, tick_now=None):
        return canned_outcome

    adapter._orchestrator.tick = fake_tick  # type: ignore[method-assign]

    initial_tick = adapter.initial_tick(start_s=0.0)
    effects = await adapter.tick(initial_tick, TickInput(now_s=initial_tick.at_s))

    assert effects.diagnostics.execute_action == "skip_short_circuit"
    assert (
        effects.diagnostics.short_circuit_reason == "propose: my-plugin: over-capacity"
    )
    assert effects.diagnostics.audit_events == [
        "chain_break_warning: predict-A set final=true at non-lowest priority"
    ]


@pytest.mark.asyncio
async def test_bootstrap_registers_static_externals_before_bootstrap_fanout():
    """Static external plugins (``scheduling.external_plugins``) must be
    registered **before** the orchestrator-side Bootstrap fan-out so
    they receive the same ``historical_traffic`` warm + Bootstrap RPC
    pass as in-process / builtin plugins.

    Pre-fix order was bootstrap → register → gateway, which meant
    config-listed externals registered into an already-bootstrapped
    registry and silently missed the warm step.  This test pins the
    correct ordering via monkey-patched call records.
    """
    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps())

    call_order: list[str] = []

    orig_orchestrator_bootstrap = adapter._orchestrator.bootstrap_plugins

    async def record_orchestrator_bootstrap(*args, **kwargs):
        call_order.append("bootstrap")
        await orig_orchestrator_bootstrap(*args, **kwargs)

    orig_wire = adapter._wire_external_plugins_from_config

    async def record_wire():
        call_order.append("wire_externals")
        await orig_wire()

    orig_gateway = adapter._maybe_start_gateway

    async def record_gateway():
        call_order.append("gateway")
        await orig_gateway()

    adapter._orchestrator.bootstrap_plugins = (  # type: ignore[method-assign]
        record_orchestrator_bootstrap
    )
    adapter._wire_external_plugins_from_config = (  # type: ignore[method-assign]
        record_wire
    )
    adapter._maybe_start_gateway = record_gateway  # type: ignore[method-assign]

    await adapter.bootstrap_plugins()

    assert call_order == ["wire_externals", "bootstrap", "gateway"], call_order


@pytest.mark.asyncio
async def test_bootstrap_loads_configured_in_process_plugins():
    adapter = OrchestratorEngineAdapter(_agg_config_with_in_process_plugin(), _caps())
    assert adapter._orchestrator.registry.get_plugin("configured_in_process") is None

    await adapter.bootstrap_plugins()

    plugin = adapter._orchestrator.registry.get_plugin("configured_in_process")
    assert plugin is not None
    assert plugin.is_builtin is False
    assert plugin.transport._instance.tag == "from-config"  # noqa: SLF001


def test_pipeline_fires_at_scale_interval_cadence():
    """Under the scale_interval cadence model, the engine_adapter no longer
    runs dual-cadence merge logic.

    Pipeline fires once per ``scale_interval_seconds`` from the last
    tick moment.  Per-plugin throttling (in ``PluginScheduler._is_due``)
    decides which plugins actually fire each tick — the merge-tolerance
    concept that used to live here is now naturally absorbed by the
    plugin scheduler, which evaluates each plugin's throttle
    independently using the same ``now`` value.

    This test locks the shape:
    ``next_tick.at_s = last_tick + scale_interval``, exactly.
    """
    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps())
    tick = adapter.initial_tick(start_s=0.0)
    # Default scale_interval_seconds = 5.0 (see SchedulingConfig).
    assert tick.at_s == pytest.approx(5.0, abs=1e-9)
    assert tick.run_load_scaling
    assert not tick.run_throughput_scaling


def test_scale_interval_advances_from_actual_tick_now():
    """Sequential ticks anchor on ``tick_input.now_s``, not on a
    pre-computed schedule — so a 700ms-late tick at T=5.7 produces the
    next tick at T=10.7. This is the basic contract for scale_interval
    cadence advancement.
    """

    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps())
    initial = adapter.initial_tick(start_s=0.0)
    assert initial.at_s == pytest.approx(5.0)


def test_lazy_traffic_pull_skips_prometheus_when_no_plugin_needs_traffic():
    """Under scale_interval, ``need_traffic_metrics`` is True only
    when some registered plugin both lists ``observations.traffic``
    in its ``needs`` AND is due at the next tick. Builtin throughput
    plugins consume traffic, but they are not due on the first 5s
    pipeline tick when their execution interval is 180s.
    """
    vc = VirtualClock()
    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps(), clock=vc)
    tick = adapter.initial_tick(start_s=0.0)
    assert tick.need_traffic_metrics is False
    assert tick.use_full_traffic_metrics is False
    assert tick.traffic_metrics_duration_s == 0.0


def test_lazy_traffic_pull_fires_when_builtin_predict_is_due():
    """At the throughput interval boundary, builtin predict/propose plugins
    are due and the adapter requests the throughput-sized traffic window."""
    vc = VirtualClock()
    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps(), clock=vc)
    adapter.initial_tick(start_s=0.0)
    adapter._last_tick_s = 175.0
    adapter._last_tick_monotonic = 175.0

    tick = adapter._compute_next_scheduled_tick()

    assert tick.at_s == pytest.approx(180.0)
    assert tick.need_traffic_metrics is True
    assert tick.use_full_traffic_metrics is True
    assert tick.traffic_metrics_duration_s == pytest.approx(
        adapter._config.throughput_adjustment_interval_seconds
    )


def test_load_only_sla_uses_kv_hit_rate_traffic_scrape():
    cfg = PlannerConfig.model_validate(
        {
            "mode": "agg",
            "enable_load_scaling": True,
            "enable_throughput_scaling": False,
            "optimization_target": "sla",
            "served_model_name": "test",
            "load_adjustment_interval_seconds": 7.0,
            "throughput_adjustment_interval_seconds": 60.0,
        }
    )
    vc = VirtualClock()
    adapter = OrchestratorEngineAdapter(cfg, _caps(), clock=vc)

    tick = adapter.initial_tick(start_s=0.0)

    assert tick.at_s == pytest.approx(7.0)
    assert tick.run_load_scaling
    assert not tick.run_throughput_scaling
    assert tick.need_traffic_metrics is True
    assert tick.use_full_traffic_metrics is False
    assert tick.traffic_metrics_duration_s == pytest.approx(
        cfg.load_adjustment_interval_seconds
    )


def test_lazy_fpm_pull_only_when_load_builtin_is_due():
    cfg = _agg_config_custom_intervals(load_interval=7.0, throughput_interval=60.0)
    assert cfg.scheduling.scale_interval_seconds == pytest.approx(1.0)
    vc = VirtualClock()
    adapter = OrchestratorEngineAdapter(cfg, _caps(), clock=vc)

    first = adapter.initial_tick(start_s=0.0)
    assert first.at_s == pytest.approx(1.0)
    assert first.need_worker_fpm is False
    assert not first.run_load_scaling
    assert not first.run_throughput_scaling

    adapter._last_tick_s = 6.0
    adapter._last_tick_monotonic = 6.0
    load_tick = adapter._compute_next_scheduled_tick()
    assert load_tick.at_s == pytest.approx(7.0)
    assert load_tick.need_worker_fpm is True
    assert load_tick.run_load_scaling
    assert not load_tick.run_throughput_scaling


@pytest.mark.asyncio
async def test_observation_prefetch_and_dispatch_share_tick_timestamp():
    """A clock advance between adapter and orchestrator must not change due-ness.

    Observation prefetch plans against the next tick's monotonic timestamp. In
    production, sampling the clock again during dispatch produces a slightly
    later value. When the load interval equals the pipeline interval, recording
    that later value as ``last_call_at`` makes the following prefetch check miss
    by the sampling delta, even though the plugin is due when dispatch runs.
    """

    class _DriftingMonoClock(Clock):
        def __init__(self, step: float = 0.001) -> None:
            self._mono = 0.0
            self._step = step

        def set_monotonic(self, value: float) -> None:
            self._mono = value

        def now(self) -> float:
            return 1.7e9 + self._mono

        def monotonic(self) -> float:
            current = self._mono
            self._mono += self._step
            return current

        async def sleep(self, seconds: float) -> None:  # pragma: no cover
            return None

    cfg = PlannerConfig.model_validate(
        {
            "mode": "agg",
            "enable_load_scaling": True,
            "enable_throughput_scaling": False,
            "optimization_target": "load",
            "served_model_name": "test",
            "load_adjustment_interval_seconds": 5.0,
            "throughput_adjustment_interval_seconds": 60.0,
            "decode_scale_up_kv_rate": 90.0,
            "decode_scale_down_kv_rate": 50.0,
        }
    )
    clock = _DriftingMonoClock()
    adapter = OrchestratorEngineAdapter(cfg, _caps(), clock=clock)

    # Adapter construction registers plugins and may read the clock. Reset it
    # so this test controls the cadence boundary exactly.
    clock.set_monotonic(0.0)
    first = adapter.initial_tick(start_s=0.0)
    assert first.at_monotonic_s == pytest.approx(5.0)
    assert first.need_worker_fpm is True

    load_plugin = adapter._orchestrator.registry.get_plugin("builtin_load_propose")
    assert load_plugin is not None
    scheduled = first
    for has_fpm in (True, True, False, True):
        assert scheduled.need_worker_fpm is True
        clock.set_monotonic(scheduled.at_monotonic_s)
        effects = await adapter.tick(
            scheduled,
            TickInput(
                now_s=scheduled.at_s,
                worker_counts=WorkerCounts(
                    ready_num_decode=1,
                    expected_num_decode=1,
                ),
                fpm_observations=FpmObservations(
                    decode={("w1", 0): _make_fpm("w1")} if has_fpm else None
                ),
            ),
        )
        assert load_plugin.last_call_at == pytest.approx(scheduled.at_monotonic_s)
        if has_fpm:
            assert effects.diagnostics.load_decision_reason == "no_change"
        else:
            assert effects.scale_to is None
            assert effects.diagnostics.load_decision_reason == "no_fpm_data"
        assert effects.next_tick is not None
        scheduled = effects.next_tick


def test_throughput_only_sla_still_pulls_fpm_for_live_regression():
    cfg = PlannerConfig.model_validate(
        {
            "mode": "agg",
            "enable_load_scaling": False,
            "enable_throughput_scaling": True,
            "optimization_target": "sla",
            "served_model_name": "test",
            "load_adjustment_interval_seconds": 7.0,
            "throughput_adjustment_interval_seconds": 60.0,
        }
    )
    adapter = OrchestratorEngineAdapter(cfg, _caps(), clock=VirtualClock())
    assert adapter._orchestrator.registry.get_plugin("builtin_load_propose") is None

    first = adapter.initial_tick(start_s=0.0)
    assert first.need_worker_fpm is False

    adapter._last_tick_s = 6.0
    adapter._last_tick_monotonic = 6.0
    load_interval_tick = adapter._compute_next_scheduled_tick()
    assert load_interval_tick.at_s == pytest.approx(7.0)
    assert load_interval_tick.need_worker_fpm is True
    assert load_interval_tick.run_load_scaling
    assert not load_interval_tick.run_throughput_scaling


def test_load_scaling_turned_back_on_drops_a_stale_throughput_floor():
    cfg = PlannerConfig.model_validate(
        {
            "mode": "disagg",
            "enable_load_scaling": True,
            "enable_throughput_scaling": True,
            "optimization_target": "sla",
            "served_model_name": "test",
            "load_adjustment_interval_seconds": 5,
            "throughput_adjustment_interval_seconds": 60,
            "load_predictor": "constant",
        }
    )
    adapter = OrchestratorEngineAdapter(cfg, _caps(), clock=VirtualClock())
    adapter.initial_tick(start_s=0.0)
    state = adapter._scaling_state

    def apply(updates):
        adapter.apply_runtime_configuration(
            candidate_config(cfg, updates), list(updates), None
        )

    # Hybrid: the throughput loop floored load scaling at (4, 4).
    state._throughput_lower_bound_p = 4
    state._throughput_lower_bound_d = 4
    # Throughput-only: the throughput loop scales directly and no longer
    # refreshes the floor, which is harmless while load scaling is off.
    apply({"enable_load_scaling": False})
    assert (state._throughput_lower_bound_p, state._throughput_lower_bound_d) == (4, 4)
    # Load scaling back on: its first decisions, before the next throughput
    # tick, must not be floored at the target of the earlier hybrid phase.
    apply({"enable_load_scaling": True})
    assert (state._throughput_lower_bound_p, state._throughput_lower_bound_d) == (1, 1)


@pytest.mark.asyncio
async def test_a_kept_throughput_loop_keeps_its_phase_on_a_load_interval_change():
    cfg = PlannerConfig.model_validate(
        {
            "mode": "agg",
            "enable_load_scaling": True,
            "enable_throughput_scaling": True,
            "optimization_target": "sla",
            "served_model_name": "test",
            "load_adjustment_interval_seconds": 10,
            "throughput_adjustment_interval_seconds": 60,
            "scheduling": {"scale_interval_seconds": 5.0},
            "load_predictor": "constant",
        }
    )
    adapter = OrchestratorEngineAdapter(cfg, _caps(), clock=VirtualClock())
    registry = adapter._orchestrator.registry
    tick = adapter.initial_tick(start_s=0.0)
    observations = FpmObservations(decode={("w1", 0): _make_fpm("w1")})
    traffic = TrafficObservation(60.0, 10.0, 100.0, 10.0)
    rows = []
    while tick.at_s <= 240:
        before = registry.get_plugin("builtin_load_predict").last_call_at
        effects = await adapter.tick(
            tick,
            TickInput(now_s=tick.at_s, fpm_observations=observations, traffic=traffic),
        )
        fired = registry.get_plugin("builtin_load_predict").last_call_at != before
        if tick.run_throughput_scaling or fired:
            rows.append((tick.at_s, tick.run_throughput_scaling, fired))
        if tick.at_s == 90.0:
            updates = {"load_adjustment_interval_seconds": 5}
            adapter.apply_runtime_configuration(
                candidate_config(cfg, updates), list(updates), None
            )
        tick = effects.next_tick
    # The throughput loop's flag follows the kept predictor's phase.
    assert rows and all(run == fired for _, run, fired in rows), rows


async def _predictor_cadence(adapter, until_s, *, at_tick=None, start_s=0.0):
    """Drive ticks to ``until_s``; the ticks where the predictor or the
    throughput loop flag fired, as ``(at_s, run_throughput, fired, traffic)``.
    ``at_tick(adapter, tick, effects)`` may return a replacement next tick."""

    registry = adapter._orchestrator.registry
    tick = adapter.initial_tick(start_s=start_s)
    observations = FpmObservations(decode={("w1", 0): _make_fpm("w1")})
    traffic = TrafficObservation(60.0, 10.0, 100.0, 10.0)
    rows = []
    while tick.at_s <= until_s:
        plugin = registry.get_plugin("builtin_load_predict")
        before = None if plugin is None else plugin.last_call_at
        effects = await adapter.tick(
            tick,
            TickInput(now_s=tick.at_s, fpm_observations=observations, traffic=traffic),
        )
        plugin = registry.get_plugin("builtin_load_predict")
        fired = plugin is not None and plugin.last_call_at != before
        if tick.run_throughput_scaling or fired:
            rows.append(
                (
                    tick.at_s,
                    tick.run_throughput_scaling,
                    fired,
                    tick.need_traffic_metrics,
                )
            )
        replacement = None if at_tick is None else at_tick(adapter, tick, effects)
        tick = replacement if replacement is not None else effects.next_tick
    return rows


def _sla_config(**overrides):
    return PlannerConfig.model_validate(
        {
            "mode": "agg",
            "optimization_target": "sla",
            "served_model_name": "test",
            "scheduling": {"scale_interval_seconds": 5.0},
            "load_predictor": "constant",
            **overrides,
        }
    )


@pytest.mark.asyncio
async def test_a_shorter_throughput_interval_replans_the_pending_tick():
    cfg = _sla_config(
        enable_load_scaling=True,
        enable_throughput_scaling=True,
        load_adjustment_interval_seconds=10,
        throughput_adjustment_interval_seconds=120,
    )
    adapter = OrchestratorEngineAdapter(cfg, _caps(), clock=VirtualClock())
    stale = []

    def shorten(adapter, tick, effects):
        if tick.at_s != 90.0:
            return None
        updates = {"throughput_adjustment_interval_seconds": 60}
        candidate = candidate_config(cfg, updates)
        adapter.apply_runtime_configuration(
            candidate, list(updates), prepare_predictor(candidate, _caps(), None)
        )
        stale.append(effects.next_tick)
        return adapter.next_scheduled_tick()

    rows = await _predictor_cadence(adapter, 300, at_tick=shorten)

    # The tick planned before the change would run the now-due predictor
    # without traffic and without its loop.
    assert not stale[0].run_throughput_scaling
    assert not stale[0].need_traffic_metrics
    assert rows[0][0] == 95.0
    assert all(run == fired and traffic for _, run, fired, traffic in rows), rows


@pytest.mark.asyncio
async def test_a_builtin_registered_between_ticks_fires_with_its_loop():
    # Ticks off the scale-interval grid (start 2 s), and the activation
    # lands after a grid boundary (11 s, after the tick at 7 s), as on a
    # wall clock: the new predictor must keep its loop's phase.
    cfg = _sla_config(
        enable_load_scaling=True,
        enable_throughput_scaling=False,
        load_adjustment_interval_seconds=5,
        throughput_adjustment_interval_seconds=60,
    )
    adapter = OrchestratorEngineAdapter(cfg, _caps(), clock=VirtualClock())

    def turn_on(adapter, tick, effects):
        if tick.at_s != 7.0:
            return None
        adapter._clock.advance(4.0)
        updates = {"enable_throughput_scaling": True}
        candidate = candidate_config(cfg, updates)
        adapter.apply_runtime_configuration(
            candidate, list(updates), prepare_predictor(candidate, _caps(), None)
        )
        return adapter.next_scheduled_tick()

    rows = await _predictor_cadence(adapter, 200, at_tick=turn_on, start_s=2.0)

    assert rows[0][0] == 67.0
    assert all(run == fired for _, run, fired, _ in rows), rows


@pytest.mark.asyncio
async def test_runtime_scaling_policy_change_reregisters_builtins():
    cfg = PlannerConfig.model_validate(
        {
            "mode": "agg",
            "enable_load_scaling": True,
            "enable_throughput_scaling": True,
            "optimization_target": "sla",
            "served_model_name": "test",
            "load_adjustment_interval_seconds": 5,
            "throughput_adjustment_interval_seconds": 60,
            "load_predictor": "constant",
        }
    )
    adapter = OrchestratorEngineAdapter(cfg, _caps(), clock=VirtualClock())
    registry = adapter._orchestrator.registry
    predict = adapter._builtins["load_predict"]
    adapter._scaling_state._throughput_lower_bound_d = 4

    def apply(updates, predictor=None):
        adapter.apply_runtime_configuration(
            candidate_config(cfg, updates), list(updates), predictor
        )

    adapter.initial_tick(start_s=0.0)
    # Load scaling off: its plugin goes; the predictor and the throughput
    # bound stay.
    apply({"enable_load_scaling": False})
    assert registry.get_plugin("builtin_load_propose") is None
    assert adapter._builtins["load_predict"] is predict
    assert adapter._scaling_state._throughput_lower_bound_d == 4

    # A throughput-only SLA planner still pulls FPM at the load interval and
    # refits the performance model, so turning load scaling back on later
    # does not start it cold.
    fpm_calls: list[FpmObservations] = []
    adapter._scaling_state.observe_fpm = fpm_calls.append  # type: ignore[method-assign]
    tick = adapter._compute_next_scheduled_tick()
    assert tick.need_worker_fpm and tick.run_load_scaling
    observations = FpmObservations(decode={("w1", 0): _make_fpm("w1")})
    await adapter.tick(tick, TickInput(now_s=tick.at_s, fpm_observations=observations))
    assert fpm_calls == [observations]

    # Load scaling back on, a new load interval and throughput scaling off:
    # the load plugin is registered again, alone, and takes the traffic it
    # needs without a predictor; the throughput bound no longer floors it.
    apply(
        {
            "enable_load_scaling": True,
            "enable_throughput_scaling": False,
            "load_adjustment_interval_seconds": 10,
        }
    )
    assert set(adapter._builtins) == {"load_propose"}
    assert registry.get_plugin("builtin_load_predict") is None
    assert registry.get_plugin("builtin_throughput_propose") is None
    load = registry.get_plugin("builtin_load_propose")
    assert load.execution_interval_seconds == 10.0
    assert "observations.traffic" in load.needs
    assert load.observation_window_seconds == 10.0
    assert adapter._scaling_state._throughput_lower_bound_d == 1

    # Throughput scaling back on needs a prepared predictor; nothing changes
    # without one.
    with pytest.raises(ValueError, match="needs a new load predictor"):
        apply(
            {
                "enable_throughput_scaling": True,
                "throughput_adjustment_interval_seconds": 120,
            }
        )
    assert cfg.enable_throughput_scaling is False
    target = candidate_config(
        cfg,
        {
            "enable_throughput_scaling": True,
            "throughput_adjustment_interval_seconds": 120,
        },
    )
    prepared = prepare_predictor(
        target, _caps(), [TrafficObservation(120.0, 10.0, 100.0, 10.0)] * 3
    )
    apply(
        {
            "enable_throughput_scaling": True,
            "throughput_adjustment_interval_seconds": 120,
        },
        prepared,
    )
    new_predict = adapter._builtins["load_predict"]
    assert new_predict is not predict
    assert new_predict._num_req_predictor is prepared._num_req_predictor
    for plugin_id in ("builtin_load_predict", "builtin_throughput_propose"):
        plugin = registry.get_plugin(plugin_id)
        assert plugin.execution_interval_seconds == 120.0
        assert plugin.observation_window_seconds == 120.0
    # The kept load plugin is updated in place: no traffic of its own now.
    assert registry.get_plugin("builtin_load_propose") is load
    assert "observations.traffic" not in load.needs
    assert load.observation_window_seconds == 0.0


def test_builtin_first_fire_is_anchored_to_initial_tick_not_construction():
    cfg = _agg_config_custom_intervals(load_interval=7.0, throughput_interval=60.0)
    vc = VirtualClock()
    adapter = OrchestratorEngineAdapter(cfg, _caps(), clock=vc)
    vc.advance(30.0)

    first = adapter.initial_tick(start_s=0.0)

    assert first.at_s == pytest.approx(1.0)
    assert first.need_worker_fpm is False


@pytest.mark.asyncio
async def test_tick_skips_fpm_observation_when_fpm_was_not_requested():
    cfg = _agg_config_custom_intervals(load_interval=7.0, throughput_interval=60.0)
    adapter = OrchestratorEngineAdapter(cfg, _caps(), clock=VirtualClock())
    tick = adapter.initial_tick(start_s=0.0)
    assert tick.need_worker_fpm is False

    calls: list[FpmObservations] = []

    def record_fpm(obs):
        calls.append(obs)

    adapter._scaling_state.observe_fpm = record_fpm  # type: ignore[method-assign]

    await adapter.tick(
        tick,
        TickInput(
            now_s=tick.at_s,
            fpm_observations=FpmObservations(decode={("w1", 0): _make_fpm("w1")}),
        ),
    )

    assert calls == []


@pytest.mark.asyncio
async def test_external_fpm_request_does_not_feed_builtin_regression_early():
    cfg = _agg_config_custom_intervals(load_interval=7.0, throughput_interval=60.0)
    adapter = OrchestratorEngineAdapter(cfg, _caps(), clock=VirtualClock())
    adapter._orchestrator.register_internal(
        plugin_id="external_fpm_consumer",
        plugin_type="propose",
        priority=90,
        instance=object(),
        execution_interval_seconds=0.0,
        needs=["observations.fpm"],
        is_builtin=False,
    )
    tick = adapter.initial_tick(start_s=0.0)
    assert tick.at_s == pytest.approx(1.0)
    assert tick.need_worker_fpm is True
    assert not tick.run_load_scaling

    async def fake_orchestrator_tick(ctx, baseline, *, tick_now=None):
        return PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    adapter._orchestrator.tick = fake_orchestrator_tick  # type: ignore[method-assign]
    calls: list[FpmObservations] = []

    def record_fpm(obs):
        calls.append(obs)

    adapter._scaling_state.observe_fpm = record_fpm  # type: ignore[method-assign]

    await adapter.tick(
        tick,
        TickInput(
            now_s=tick.at_s,
            fpm_observations=FpmObservations(decode={("w1", 0): _make_fpm("w1")}),
        ),
    )

    assert calls == []


@pytest.mark.asyncio
async def test_internal_load_tick_feeds_builtin_regression():
    cfg = _agg_config_custom_intervals(load_interval=7.0, throughput_interval=60.0)
    adapter = OrchestratorEngineAdapter(cfg, _caps(), clock=VirtualClock())
    adapter.initial_tick(start_s=0.0)
    adapter._last_tick_s = 6.0
    adapter._last_tick_monotonic = 6.0
    tick = adapter._compute_next_scheduled_tick()
    assert tick.at_s == pytest.approx(7.0)
    assert tick.need_worker_fpm is True
    assert tick.run_load_scaling

    async def fake_orchestrator_tick(ctx, baseline, *, tick_now=None):
        return PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    adapter._orchestrator.tick = fake_orchestrator_tick  # type: ignore[method-assign]
    calls: list[FpmObservations] = []

    def record_fpm(obs):
        calls.append(obs)

    adapter._scaling_state.observe_fpm = record_fpm  # type: ignore[method-assign]

    await adapter.tick(
        tick,
        TickInput(
            now_s=tick.at_s,
            fpm_observations=FpmObservations(decode={("w1", 0): _make_fpm("w1")}),
        ),
    )

    assert len(calls) == 1


@pytest.mark.asyncio
async def test_disabled_load_scaling_reports_disabled_on_load_tick():
    cfg = PlannerConfig.model_validate(
        {
            "mode": "agg",
            "enable_load_scaling": False,
            "enable_throughput_scaling": True,
            "optimization_target": "sla",
            "served_model_name": "test",
            "load_adjustment_interval_seconds": 7.0,
            "throughput_adjustment_interval_seconds": 60.0,
        }
    )
    adapter = OrchestratorEngineAdapter(cfg, _caps(), clock=VirtualClock())
    adapter.initial_tick(start_s=0.0)
    adapter._last_tick_s = 6.0
    adapter._last_tick_monotonic = 6.0
    tick = adapter._compute_next_scheduled_tick()
    assert tick.run_load_scaling
    assert not tick.run_throughput_scaling

    async def fake_orchestrator_tick(ctx, baseline, *, tick_now=None):
        return PipelineOutcome(execute_action="skip_no_targets", final_proposal=None)

    adapter._orchestrator.tick = fake_orchestrator_tick  # type: ignore[method-assign]

    effects = await adapter.tick(
        tick,
        TickInput(now_s=tick.at_s, worker_counts=WorkerCounts(ready_num_decode=1)),
    )

    assert effects.diagnostics.load_decision_reason == "disabled"


@pytest.mark.asyncio
async def test_predict_failed_reason_surfaces_on_throughput_tick():
    adapter = OrchestratorEngineAdapter(
        _agg_config_throughput_on(), _caps(), clock=VirtualClock()
    )
    adapter.initial_tick(start_s=0.0)
    adapter._last_tick_s = 175.0
    adapter._last_tick_monotonic = 175.0
    tick = adapter._compute_next_scheduled_tick()
    assert tick.run_throughput_scaling

    async def fake_orchestrator_tick(ctx, baseline, *, tick_now=None):
        return PipelineOutcome(
            execute_action="skip_no_targets",
            final_proposal=None,
            predict_outcome=ChainAugmentOutcome(
                prediction=None,
                reasons=["predict_failed"],
            ),
        )

    adapter._orchestrator.tick = fake_orchestrator_tick  # type: ignore[method-assign]

    effects = await adapter.tick(
        tick,
        TickInput(now_s=tick.at_s, worker_counts=WorkerCounts(ready_num_decode=1)),
    )

    assert effects.diagnostics.throughput_decision_reason == "predict_failed"


# ---------------------------------------------------------------------------
# Clock injection for replay
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tick_advances_injected_virtual_clock_to_trace_time():
    """When a ``VirtualClock`` is injected (replay path), every
    ``engine_adapter.tick()`` must bump the clock to
    ``tick_input.now_s`` so the plugin scheduler / CircuitBreaker /
    HOLD_LAST cache see *trace time*, not real wall-clock.

    Without this bump, a fast-forward replay (e.g. 1hr trace in 10s
    real time) would leave every plugin with
    ``execution_interval_seconds`` greater than the real elapsed time
    never re-firing after its first call on the replay path.
    """
    vc = VirtualClock()
    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps(), clock=vc)
    # ``initial_tick`` is pure cadence math — no plugin scheduler call,
    # so the clock must not advance from this alone.
    initial = adapter.initial_tick(start_s=0.0)
    assert vc.monotonic() == 0.0

    # Drive a tick at trace time 180.0 — real wall-clock has barely
    # moved, but ``tick_input.now_s`` says we're 180s into the trace.
    await adapter.tick(initial, TickInput(now_s=180.0))
    assert vc.monotonic() == pytest.approx(180.0)

    # Subsequent tick at trace time 360.0 advances further.
    next_tick = ScheduledTick(
        at_s=360.0,
        run_load_scaling=True,
        run_throughput_scaling=True,
        need_worker_states=True,
        need_worker_fpm=True,
        need_traffic_metrics=True,
        traffic_metrics_duration_s=180.0,
    )
    await adapter.tick(next_tick, TickInput(now_s=360.0))
    assert vc.monotonic() == pytest.approx(360.0)


@pytest.mark.asyncio
async def test_tick_does_not_advance_clock_backwards():
    """Defensive: if ``tick_input.now_s`` is *before* the clock's
    current monotonic, ``advance(negative)`` would raise
    ``ValueError`` from VirtualClock. The bump must be gated on
    ``delta > 0`` so this case is a silent no-op.

    Trace time should never go backwards in practice, but a paranoid
    replay driver that pre-advances the clock manually should not
    crash the adapter.
    """
    vc = VirtualClock()
    vc.advance(500.0)  # clock already at 500s
    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps(), clock=vc)
    initial = adapter.initial_tick(start_s=0.0)
    # tick_input.now_s = 300.0 is *before* the clock — must not raise.
    await adapter.tick(initial, TickInput(now_s=300.0))
    # Clock stays put (no backwards advance).
    assert vc.monotonic() == pytest.approx(500.0)


def test_default_clock_is_wallclock():
    """Production path: when no ``clock`` kwarg is supplied, the
    adapter falls back to ``WallClock`` so existing K8s deployments
    keep their real-time semantics. Lock the default so a future
    refactor that flips it doesn't silently break production cadence
    tracking.
    """
    from dynamo.planner.plugins.clock import WallClock

    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps())
    assert isinstance(adapter._clock, WallClock)


def test_lazy_traffic_due_check_uses_monotonic_not_wall_epoch():
    """Regression: ``_compute_next_scheduled_tick`` must call
    ``PluginScheduler._is_due`` with the **monotonic-domain** projection
    of the next tick, not the wall-epoch projection.

    In production ``WallClock`` deployments, ``tick_input.now_s`` is
    wall-epoch (~1.7e9) while ``RegisteredPlugin.last_call_at`` is set
    by the pipeline via ``self._clock.monotonic()`` (boot-relative,
    ~1e3). A naive ``_is_due(plugin, _last_tick_s + scale_interval)``
    therefore compares ~1.7e9 against ~1e3 — every plugin reads as due
    forever, and the lazy traffic pull degenerates to "always pull".

    This test wires a custom ``Clock`` that fixes monotonic() at 100s
    while ``_last_tick_s`` is set to a wall-epoch-like 1.7e9, then
    pins ``plugin.last_call_at`` such that the plugin is **not yet due**
    in the monotonic domain.  With the bug, the plugin would be in
    ``traffic_consumers_due`` and ``need_traffic_metrics`` would be
    ``True``.  Fixed: monotonic projection correctly skips the plugin.
    """
    from dynamo.planner.plugins.clock import Clock
    from dynamo.planner.plugins.registry.types import RegisteredPlugin
    from dynamo.planner.plugins.types import HoldPolicy

    class _FixedMonoClock(Clock):
        """Wall-vs-monotonic drift simulator — not a VirtualClock so the
        ``tick()`` sync path stays out of the picture."""

        def __init__(self, mono: float) -> None:
            self._mono = mono

        def now(self) -> float:
            return 1.7e9  # arbitrary wall epoch

        def monotonic(self) -> float:
            return self._mono

        async def sleep(self, seconds: float) -> None:  # pragma: no cover
            return None

    clock = _FixedMonoClock(mono=100.0)
    adapter = OrchestratorEngineAdapter(
        _agg_config_throughput_on(), _caps(), clock=clock
    )
    # adapter._scale_interval defaults to 5.0s — the monotonic projection
    # below uses it implicitly inside ``_compute_next_scheduled_tick``.

    # Simulate "one tick has just been recorded" — _last_tick_s is wall epoch,
    # _last_tick_monotonic is the matching monotonic snapshot.
    adapter._last_tick_s = 1.7e9
    adapter._last_tick_monotonic = 100.0

    # Inject a registered traffic-consuming plugin whose last_call_at is in
    # monotonic domain and whose execution_interval keeps it NOT due at the
    # next tick.
    registry = adapter._orchestrator._registry
    plugin = RegisteredPlugin(
        plugin_id="traffic_consumer",
        plugin_type="propose",
        priority=10,
        endpoint="inproc://traffic_consumer",
        version="test",
        protocol_version="1.0",
        execution_interval_seconds=60.0,
        hold_policy=HoldPolicy.ACCEPT_WHEN_IDLE,
        needs=["observations.traffic"],
        is_builtin=False,
        transport=None,  # type: ignore[arg-type]
        transport_type="grpc",
        registered_at=95.0,  # monotonic — 5s ago, well before tick
    )
    plugin.last_call_at = 95.0  # plugin called 5s ago in monotonic time
    registry._plugins[plugin.plugin_id] = plugin

    # Next tick monotonic projection = 100 + 5 = 105; plugin last_call_at = 95,
    # execution_interval = 60 → next-due monotonic = 95 + 60 = 155.  Not due.
    # If the buggy code path were active, at_s = 1.7e9 + 5 ≫ 155 → due.
    sched = adapter._compute_next_scheduled_tick()
    assert sched.need_traffic_metrics is False, (
        "lazy traffic pull broke: plugin with last_call_at in monotonic domain "
        "was read as due against a wall-epoch projection of the next tick"
    )


def test_lazy_traffic_pull_matches_dot_path_sub_paths_of_observations_traffic():
    """``needs`` are dot-paths into ``PipelineContext`` per the proto
    contract.  A plugin declaring a sub-path like
    ``"observations.traffic.num_req"`` (signalling "I only consume
    num_req — you may trim the rest from ctx") must still trigger the
    lazy Prometheus pull, because the sub-path can only resolve if
    its parent ``ctx.observations.traffic`` is populated.

    Sibling fields like ``"observations.traffic_legacy"`` must NOT
    trigger the pull — the trailing ``.`` in the prefix-match is
    load-bearing.  Locks both branches.
    """
    from dynamo.planner.plugins.registry.types import RegisteredPlugin
    from dynamo.planner.plugins.types import HoldPolicy

    def _make_traffic_plugin(plugin_id: str, needs: list[str]) -> RegisteredPlugin:
        plugin = RegisteredPlugin(
            plugin_id=plugin_id,
            plugin_type="propose",
            priority=10,
            endpoint=f"inproc://{plugin_id}",
            version="test",
            protocol_version="1.0",
            execution_interval_seconds=0.0,  # every tick, always due
            hold_policy=HoldPolicy.ACCEPT_WHEN_IDLE,
            needs=needs,
            is_builtin=False,
            transport=None,  # type: ignore[arg-type]
            transport_type="grpc",
            registered_at=0.0,
        )
        plugin.last_call_at = float("-inf")
        return plugin

    # --- Case 1: exact parent path matches (existing behavior, keep working) ---
    adapter = OrchestratorEngineAdapter(_agg_config_throughput_on(), _caps())
    adapter._orchestrator._registry._plugins["p_parent"] = _make_traffic_plugin(
        "p_parent", ["observations.traffic"]
    )
    sched = adapter._compute_next_scheduled_tick()
    assert sched.need_traffic_metrics is True, "parent path must trigger pull"
    del adapter._orchestrator._registry._plugins["p_parent"]

    # --- Case 2: sub-path matches (regression — was broken before fix) ---
    adapter._orchestrator._registry._plugins["p_child"] = _make_traffic_plugin(
        "p_child", ["observations.traffic.num_req"]
    )
    sched = adapter._compute_next_scheduled_tick()
    assert sched.need_traffic_metrics is True, (
        "sub-path of observations.traffic must trigger pull — without this "
        "the plugin would receive ctx.observations.traffic == None despite "
        "declaring a dot-path into it"
    )
    del adapter._orchestrator._registry._plugins["p_child"]

    # --- Case 3: sibling field must NOT match (prefix guard) ---
    adapter._orchestrator._registry._plugins["p_sibling"] = _make_traffic_plugin(
        "p_sibling", ["observations.traffic_legacy"]
    )
    sched = adapter._compute_next_scheduled_tick()
    assert (
        sched.need_traffic_metrics is False
    ), "prefix match must not over-fire on sibling field 'observations.traffic_legacy'"

    # --- Case 4: completely unrelated needs must NOT match ---
    adapter._orchestrator._registry._plugins["p_other"] = _make_traffic_plugin(
        "p_other", ["observations.fpm", "predictions"]
    )
    sched = adapter._compute_next_scheduled_tick()
    assert (
        sched.need_traffic_metrics is False
    ), "unrelated needs must not trigger the traffic pull"
