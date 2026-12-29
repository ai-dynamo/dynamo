# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cancellation of startup capacity must not race a drain or manufacture demand."""

from copy import deepcopy
from datetime import datetime, timezone
from threading import Lock
from unittest.mock import AsyncMock, Mock

import pytest
from kubernetes import client

from dynamo.common.forward_pass_metrics import (
    ForwardPassMetrics,
    QueuedRequestMetrics,
    ScheduledRequestMetrics,
)
from dynamo.planner.config.defaults import SubComponentType, TargetReplica
from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.connectors.clients.kubernetes_api import KubernetesAPI
from dynamo.planner.connectors.global_planner import GlobalPlannerConnector
from dynamo.planner.connectors.kubernetes import KubernetesConnector
from dynamo.planner.core.perf_model.ais_adapter import PlannerEnginePerfModel
from dynamo.planner.core.state_machine import PlannerScalingState
from dynamo.planner.core.types import (
    EngineCapabilities,
    FpmObservations,
    TickInput,
    WorkerCapabilities,
    WorkerCounts,
)
from dynamo.planner.environment.base import PlannerEnvironmentImpl
from dynamo.planner.plugins.builtins.observe import EnvironmentObservePlugin
from dynamo.planner.plugins.clock import VirtualClock
from dynamo.planner.plugins.merge.types import ComponentKey
from dynamo.planner.plugins.orchestrator.engine_adapter import OrchestratorEngineAdapter
from dynamo.planner.plugins.orchestrator.pipeline import PipelineOutcome
from dynamo.planner.plugins.types import ComponentTarget, ScalingProposal

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]


def _config(mode="disagg", **kwargs):
    return PlannerConfig(
        mode=mode,
        optimization_target="load",
        served_model_name="test",
        prefill_scale_up_queue_tokens=1000,
        prefill_scale_down_queue_tokens=100,
        decode_scale_up_kv_rate=80,
        decode_scale_down_kv_rate=20,
        min_gpu_budget=-1,
        max_gpu_budget=-1,
        **kwargs,
    )


def _caps():
    return WorkerCapabilities(
        prefill=EngineCapabilities(
            num_gpu=1, max_num_batched_tokens=1024, max_kv_tokens=1000
        ),
        decode=EngineCapabilities(
            num_gpu=1, max_num_batched_tokens=1024, max_kv_tokens=1000
        ),
    )


def _counts(ready=1, pending=1, prefill=1):
    return WorkerCounts(
        ready_num_prefill=prefill,
        ready_num_decode=ready,
        prefill_scaling_in_progress=True,
        decode_scaling_in_progress=True,
        pending_num_decode=pending,
    )


def _obs(ready=1, kv=0, prefill=1, decode_requests=0, prefill_queue=0, wall_time=0.0):
    return FpmObservations(
        prefill={
            (f"p{i}", 0): ForwardPassMetrics(
                worker_id=f"p{i}",
                queued_requests=QueuedRequestMetrics(sum_prefill_tokens=prefill_queue),
            )
            for i in range(prefill)
        },
        decode={
            (f"d{i}", 0): ForwardPassMetrics(
                worker_id=f"d{i}",
                wall_time=wall_time,
                scheduled_requests=ScheduledRequestMetrics(
                    num_decode_requests=decode_requests, sum_decode_kv_tokens=kv
                ),
            )
            for i in range(ready)
        },
    )


def _outcome(p=None, d=None, explicit=("prefill", "decode")):
    return PipelineOutcome(
        execute_action="apply",
        final_proposal=ScalingProposal(
            targets=[
                ComponentTarget(sub_component_type=role, replicas=value)
                for role, value in (("prefill", p), ("decode", d))
                if value is not None
            ]
        ),
        proposed_components=frozenset(
            ComponentKey(sub_component_type=role) for role in explicit
        ),
    )


@pytest.mark.parametrize("mode", ["disagg", "decode", "agg"])
@pytest.mark.parametrize("ready", [1, 3])
def test_load_can_cancel_startup_and_drain_serving_workers(mode, ready):
    state = PlannerScalingState(_config(mode), _caps())
    state.observe_worker_counts(_counts(ready))
    decision = state.advance_load(_obs(ready))
    assert decision is not None
    assert decision.num_decode == max(1, ready - 1)
    assert decision.num_prefill is None


@pytest.mark.parametrize(
    ("mode", "target"),
    [
        ("prefill", "load"),
        ("prefill", "latency"),
        ("prefill", "throughput"),
        ("decode", "load"),
        ("agg", "load"),
    ],
)
def test_startup_cancellation_preserves_last_ready_worker_with_zero_floor(mode, target):
    config = _config(mode, min_endpoint=0)
    config.optimization_target = target
    capabilities = _caps()
    capabilities.prefill.context_length = 4096
    state = PlannerScalingState(config, capabilities)
    counts = _counts()
    if mode == "prefill":
        counts.pending_num_prefill, counts.pending_num_decode = 1, 0
    state.observe_worker_counts(counts)
    decision = state.advance_load(_obs())
    assert decision is not None
    assert (decision.num_prefill if mode == "prefill" else decision.num_decode) == 1


@pytest.mark.parametrize("kv", [500, 950])
def test_hold_or_scale_up_signal_does_not_cancel_startup(kv):
    state = PlannerScalingState(_config(), _caps())
    state.observe_worker_counts(_counts())
    assert state.advance_load(_obs(kv=kv)) is None


def test_unknown_scaling_or_drain_stays_blocked():
    state = PlannerScalingState(_config(), _caps())
    state.observe_worker_counts(_counts(ready=3, pending=0))
    assert state.advance_load(_obs(ready=3)) is None


def test_missing_fpm_does_not_cancel_pending_peer():
    state = PlannerScalingState(_config(), _caps())
    state.observe_worker_counts(_counts())
    obs = _obs()
    obs.decode = None
    assert state.advance_load(obs) is None


def test_startup_projection_requires_sustained_explicit_down_signal():
    config = _config()
    clock = VirtualClock()
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=clock)
    counts = _counts()
    down = _outcome(d=1)
    assert adapter._project_scale_to(down, counts) is None
    # Repeated fast plugin ticks cannot accelerate the stabilization interval.
    for _ in range(5):
        assert adapter._project_scale_to(down, counts) is None
    clock.advance(config.load_adjustment_interval_seconds)
    # A renewed up signal resets stabilization; it must not become cancellation.
    assert adapter._project_scale_to(_outcome(d=3), counts) is None
    assert adapter._project_scale_to(down, counts) is None
    clock.advance(config.load_adjustment_interval_seconds)
    decision = adapter._project_scale_to(down, counts)
    assert decision is not None and decision.num_decode == 1
    assert decision.num_prefill is None
    # An omitted role's baseline echo is never a cancellation request.
    assert adapter._project_scale_to(_outcome(p=1, d=1, explicit=()), counts) is None


@pytest.mark.parametrize(
    "floor,ceiling,target,allowed",
    [
        (3, -1, 1, False),  # Ready-equal cancellation would cross GPU floor.
        (-1, 2, 1, True),
        (-1, 2, 5, False),  # Up proposal must not be clamped into a down proposal.
    ],
)
def test_startup_gpu_bounds(floor, ceiling, target, allowed):
    config = _config()
    config.min_gpu_budget, config.max_gpu_budget = floor, ceiling
    clock = VirtualClock()
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=clock)
    counts, outcome = _counts(), _outcome(d=target)
    assert adapter._project_scale_to(outcome, counts) is None
    clock.advance(config.load_adjustment_interval_seconds)
    assert (adapter._project_scale_to(outcome, counts) is not None) is allowed


def _deployment():
    return {
        "metadata": {"name": "qwen", "uid": "qwen-uid", "generation": 2},
        "spec": {
            "components": [
                {
                    "name": "p",
                    "type": "prefill",
                    "replicas": 1,
                    "scalingAdapter": {},
                },
                {
                    "name": "d",
                    "type": "decode",
                    "replicas": 2,
                    "scalingAdapter": {},
                },
            ]
        },
        "status": {
            "observedGeneration": 2,
            "conditions": [{"type": "Ready", "status": "False"}],
            "components": {
                "p": {"replicas": 1, "updatedReplicas": 1, "readyReplicas": 1},
                "d": {"replicas": 2, "updatedReplicas": 2, "readyReplicas": 1},
            },
        },
    }


def _pods():
    return [
        client.V1Pod(
            metadata=client.V1ObjectMeta(
                name=name, labels={"nvidia.com/dynamo-component": component}
            ),
            status=client.V1PodStatus(phase=phase),
        )
        for name, component, phase in [
            ("p0", "p", "Running"),
            ("d0", "d", "Running"),
            ("d1", "d", "Pending"),
        ]
    ]


def _connector(deployment, pods):
    api = KubernetesAPI.__new__(KubernetesAPI)
    api.current_namespace = "default"
    api.get_graph_deployment = Mock(side_effect=lambda _: deepcopy(deployment))
    api.list_pods_for_graph = Mock(return_value=pods)
    # DGDSA writes precede DGD reconciliation; neither depends on Planner's latch.
    scale_targets = {
        component["name"]: component.get("replicas", 1)
        for component in deployment["spec"]["components"]
    }
    legacy_write = Mock()
    api.update_graph_replicas = legacy_write

    def adapter(name):
        return {
            "apiVersion": "nvidia.com/v1beta1",
            "kind": "DynamoGraphDeploymentScalingAdapter",
            "metadata": {
                "name": KubernetesAPI.scaling_adapter_name("qwen", name),
                "uid": f"adapter-{name}-uid",
                "resourceVersion": "101",
                "ownerReferences": [
                    {
                        "apiVersion": "nvidia.com/v1beta1",
                        "kind": "DynamoGraphDeployment",
                        "name": "qwen",
                        "uid": "qwen-uid",
                        "controller": True,
                    }
                ],
            },
            "spec": {
                "dgdRef": {"name": "qwen", "componentName": name},
                "replicas": scale_targets[name],
            },
        }

    api.get_service_scaling_adapter = Mock(side_effect=lambda _, name: adapter(name))

    def update_adapter(graph_name, name, target, **_kwargs):
        scale_targets[name] = target
        legacy_write(graph_name, name, target)

    api.update_scaling_adapter_replicas = Mock(side_effect=update_adapter)
    api.update_dgd_replicas_directly = Mock(
        side_effect=lambda graph_name, name, target: legacy_write(
            graph_name, name, target
        )
    )
    api.get_service_replica_target = Mock(
        side_effect=lambda _, name: scale_targets[name]
    )
    api._test_scale_targets = scale_targets
    api.fetch_authoritative_replica_targets = Mock(
        side_effect=lambda snapshot: KubernetesAPI.fetch_authoritative_replica_targets(
            api, snapshot
        )
    )
    connector = KubernetesConnector.__new__(KubernetesConnector)
    connector.graph_deployment_name = "qwen"
    connector.kube_api = api
    connector.raise_not_ready = False
    connector._startup_scale_down_lock = Lock()
    connector._startup_scale_down_targets = {}
    connector._startup_read_warnings = set()
    connector._batch_writer_id = None
    return connector


@pytest.mark.parametrize(
    "unsafe",
    [
        "drain",
        "scale_down",
        "rollout",
        "failed_rollout",
        "stale",
        "old_template",
        "failed_pod",
    ],
)
def test_inventory_refuses_to_label_unsafe_states_as_startup(unsafe):
    deployment, pods = _deployment(), _pods()
    if unsafe == "drain":
        pods[0].metadata.deletion_timestamp = datetime.now(timezone.utc)
    elif unsafe == "scale_down":
        deployment["spec"]["components"][1]["replicas"] = 1
    elif unsafe in ("rollout", "failed_rollout"):
        deployment["status"]["rollingUpdate"] = {
            "phase": "Failed" if unsafe == "failed_rollout" else "InProgress"
        }
    elif unsafe == "stale":
        deployment["metadata"]["generation"] += 1
    elif unsafe == "old_template":
        deployment["status"]["components"]["d"]["updatedReplicas"] = 1
    else:
        pods[2].status.phase = "Failed"
    connector = _connector(deployment, pods)
    inventory = connector._get_worker_inventory_sync("p", "d")
    assert not inventory.startup_in_progress


@pytest.mark.asyncio
async def test_connector_cancels_startup_and_holds_until_drain_finishes():
    deployment, pods = _deployment(), _pods()
    connector = _connector(deployment, pods)
    inventory = await connector.get_worker_inventory("p", "d")
    assert inventory.pending_num_decode == 1
    target = [
        TargetReplica(sub_component_type=SubComponentType.DECODE, desired_replicas=1)
    ]
    await connector.set_component_replicas(target, blocking=False)
    connector.kube_api.update_graph_replicas.assert_called_once_with("qwen", "d", 1)
    # Async DGDSA application has not reached the DGD yet: no repeat writes.
    await connector.set_component_replicas(target, blocking=False)
    assert not (await connector.get_worker_inventory("p", "d")).startup_in_progress
    connector.kube_api.update_graph_replicas.assert_called_once()
    deployment["spec"]["components"][1]["replicas"] = 1
    deployment["status"]["components"]["d"] = {
        "replicas": 1,
        "updatedReplicas": 1,
        "readyReplicas": 1,
    }
    deployment["status"]["conditions"][0]["status"] = "True"
    # Even if Ready/counts have converged, a deleting Pod still blocks reversal.
    pods[2].metadata.deletion_timestamp = datetime.now(timezone.utc)
    up = [TargetReplica(sub_component_type=SubComponentType.DECODE, desired_replicas=2)]
    await connector.set_component_replicas(up, blocking=False)
    connector.kube_api.update_graph_replicas.assert_called_once()
    pods.pop()
    await connector.set_component_replicas(up, blocking=False)
    assert connector.kube_api.update_graph_replicas.call_count == 2


def _frontend_short_deployment(decode_replicas=2):
    """Workers settled at ``decode_replicas``; one of two Frontend Pods unready."""
    deployment = _deployment()
    deployment["spec"]["components"][1]["replicas"] = decode_replicas
    deployment["spec"]["components"].append(
        {"name": "fe", "type": "frontend", "replicas": 2}
    )
    deployment["status"]["components"]["d"] = {
        "replicas": decode_replicas,
        "updatedReplicas": decode_replicas,
        "readyReplicas": decode_replicas,
    }
    deployment["status"]["components"]["fe"] = {
        "replicas": 2,
        "updatedReplicas": 2,
        "readyReplicas": 1,
    }
    return deployment


def _frontend_short_pods(decode_replicas=2):
    components = (
        [("p0", "p")]
        + [(f"d{index}", "d") for index in range(decode_replicas)]
        + [("fe0", "fe"), ("fe1", "fe")]
    )
    return [
        client.V1Pod(
            metadata=client.V1ObjectMeta(
                name=name, labels={"nvidia.com/dynamo-component": component}
            ),
            status=client.V1PodStatus(phase="Running"),
        )
        for name, component in components
    ]


def _decode_target(replicas):
    return [
        TargetReplica(
            sub_component_type=SubComponentType.DECODE, desired_replicas=replicas
        )
    ]


@pytest.mark.asyncio
async def test_frontend_only_unready_deployment_still_scales_workers():
    connector = _connector(_frontend_short_deployment(), _frontend_short_pods())
    connector.kube_api.wait_for_graph_deployment_ready = AsyncMock()

    await connector.set_component_replicas(_decode_target(4), blocking=True)

    connector.kube_api.update_graph_replicas.assert_called_once_with("qwen", "d", 4)
    # DGD Ready stays False on the Frontend, so wait on worker stability only.
    connector.kube_api.wait_for_graph_deployment_ready.assert_awaited_once_with(
        "qwen", include_planner=False
    )


@pytest.mark.asyncio
async def test_frontend_only_unready_keeps_worker_drain_guard():
    # Status already reads zero while the old worker Pod still terminates.
    pods = _frontend_short_pods(decode_replicas=0)
    pods.append(
        client.V1Pod(
            metadata=client.V1ObjectMeta(
                name="d-old",
                labels={"nvidia.com/dynamo-component": "d"},
                deletion_timestamp=datetime.now(timezone.utc),
            ),
            status=client.V1PodStatus(phase="Running"),
        )
    )
    connector = _connector(_frontend_short_deployment(decode_replicas=0), pods)

    await connector.set_component_replicas(_decode_target(1), blocking=False)

    connector.kube_api.update_graph_replicas.assert_not_called()


@pytest.mark.asyncio
async def test_frontend_only_unready_ignores_terminating_frontend_pod():
    pods = _frontend_short_pods()
    pods[-1].metadata.deletion_timestamp = datetime.now(timezone.utc)
    connector = _connector(_frontend_short_deployment(), pods)

    await connector.set_component_replicas(_decode_target(3), blocking=False)

    connector.kube_api.update_graph_replicas.assert_called_once_with("qwen", "d", 3)


@pytest.mark.asyncio
async def test_frontend_only_unready_requires_pod_snapshot():
    connector = _connector(_frontend_short_deployment(), _frontend_short_pods())
    connector.kube_api.list_pods_for_graph.side_effect = client.ApiException(status=403)

    await connector.set_component_replicas(_decode_target(4), blocking=False)

    connector.kube_api.update_graph_replicas.assert_not_called()


@pytest.mark.asyncio
async def test_frontend_only_unready_checks_dgdsa_target_before_dgd_propagation():
    connector = _connector(_frontend_short_deployment(), _frontend_short_pods())
    # An earlier DGDSA write to 8 has not reached the DGD spec or status yet.
    connector.kube_api._test_scale_targets["d"] = 8

    await connector.set_component_replicas(_decode_target(10), blocking=False)

    connector.kube_api.update_graph_replicas.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("target", [-1, 3])
async def test_unready_connector_rejects_non_reductions_and_negative_targets(target):
    connector = _connector(_deployment(), _pods())
    await connector.set_component_replicas(
        [
            TargetReplica(
                sub_component_type=SubComponentType.DECODE, desired_replicas=target
            )
        ],
        blocking=False,
    )
    connector.kube_api.update_graph_replicas.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize(
    ("gates", "neutral_tick"),
    [
        ({}, False),
        ({"load_scale_down_hold_share_ticks": 0.5}, False),
        ({"load_scale_down_hold_share_ticks": 0.5}, True),
        ({"load_scale_cooldown_seconds": 30.0}, False),
    ],
)
async def test_builtin_pipeline_cancels_pending_decode_after_observation_window(
    mode, gates, neutral_tick
):
    """4 ready decode workers, 1 starting, floor 4, steady low decode load:
    the starting replica is given up once the gates let the reduction through."""
    config = _config(mode, min_endpoint=4, **gates)
    clock = VirtualClock()
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=clock)
    counts = _counts(ready=4, pending=1, prefill=4)
    # One decode request per worker at 10% KV (scale-down threshold 20%);
    # prefill queues sit between its thresholds.
    low = _obs(ready=4, kv=100, prefill=4, decode_requests=1, prefill_queue=500)
    neutral = _obs(ready=4, kv=500, prefill=4, decode_requests=1, prefill_queue=500)
    # Load ticks until the first emitted reduction, plus one to confirm it.
    # A 0.5 fleet-share hold is 2 ticks for 4 GPUs (agg), 4 for 8 (disagg).
    hold_ticks = (
        {"agg": 2, "disagg": 4}[mode]
        if "load_scale_down_hold_share_ticks" in gates
        else 0
    )
    applies_at = max(hold_ticks, 1)
    if neutral_tick:
        # A neutral tick where the reduction would be applied: the
        # cancellation starts over and waits the full hold again.
        neutral_at = applies_at
        applies_at = 2 * applies_at + 1
    tick = adapter.initial_tick(start_s=0.0)
    for index in range(applies_at + 1):
        assert tick is not None
        obs = neutral if neutral_tick and index == neutral_at else low
        effects = await adapter.tick(
            tick,
            TickInput(now_s=tick.at_s, worker_counts=counts, fpm_observations=obs),
        )
        if index < applies_at:
            assert effects.scale_to is None, index
        else:
            assert effects.scale_to is not None
            assert effects.scale_to.num_decode == 4
            assert effects.scale_to.num_prefill is None
        tick = effects.next_tick


@pytest.mark.asyncio
@pytest.mark.timeout(10)
@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("inventory_changes", [False, True])
async def test_builtin_pipeline_invalidates_startup_repeat_between_load_ticks(
    mode, inventory_changes
):
    config = _config(
        mode,
        min_endpoint=4,
        enable_throughput_scaling=False,
        load_adjustment_interval_seconds=3,
        load_scale_cooldown_seconds=60,
        scheduling={"scale_interval_seconds": 1},
    )
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=VirtualClock())
    starting = _counts(ready=4, pending=1, prefill=4)
    became_ready = _counts(ready=5, pending=0, prefill=4)
    tick = adapter.initial_tick(start_s=0.0)

    # The first load tick proposes cancellation at t=3. At t=4 a worker
    # becomes ready, then the original counts return at t=5, before load
    # scaling runs again at t=6. That new startup must meet the cooldown.
    for second in range(1, 7):
        assert tick is not None
        assert tick.at_s == second
        assert tick.run_load_scaling is (second % 3 == 0)
        counts = became_ready if inventory_changes and second == 4 else starting
        obs = _obs(
            ready=counts.ready_num_decode,
            kv=100,
            prefill=4,
            decode_requests=1,
            prefill_queue=500,
        )
        effects = await adapter.tick(
            tick,
            TickInput(now_s=tick.at_s, worker_counts=counts, fpm_observations=obs),
        )
        if second < 6 or inventory_changes:
            assert effects.scale_to is None, second
        else:
            assert effects.scale_to is not None
            assert effects.scale_to.num_decode == 4
            assert effects.scale_to.num_prefill is None
        if second == 6 and inventory_changes:
            assert effects.diagnostics.load_decision_reason_decode == "scale_cooldown"
        tick = effects.next_tick


@pytest.mark.asyncio
async def test_builtin_pipeline_keeps_ready_peer_reduction_with_startup_cancellation():
    config = _config(
        prefill_min_endpoint=3,
        decode_min_endpoint=4,
        load_scale_down_hold_share_ticks=0.25,
    )
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=VirtualClock())
    counts = _counts(ready=4, pending=1, prefill=4)
    obs = _obs(ready=4, kv=100, prefill=4, decode_requests=1, prefill_queue=1)
    tick = adapter.initial_tick(start_s=0.0)

    # Eight ready GPUs give both pools a two-tick hold. Confirmation then
    # needs the same pair on the next load tick, even though only decode starts.
    for index in range(3):
        assert tick is not None
        effects = await adapter.tick(
            tick,
            TickInput(now_s=tick.at_s, worker_counts=counts, fpm_observations=obs),
        )
        if index < 2:
            assert effects.scale_to is None, index
        else:
            assert effects.scale_to is not None
            assert effects.scale_to.num_prefill == 3
            assert effects.scale_to.num_decode == 4
        tick = effects.next_tick


@pytest.mark.asyncio
async def test_builtin_pipeline_repeats_sla_decode_reduction_without_ttft():
    config = PlannerConfig(
        mode="agg",
        optimization_target="sla",
        enable_throughput_scaling=False,
        enable_load_scaling=True,
        served_model_name="test",
        min_endpoint=1,
        min_gpu_budget=-1,
        max_gpu_budget=-1,
        load_scale_down_hold_share_ticks=0.5,
        load_agg_itl_estimate="expected",
        ais_perf_model={
            "model": "example/model",
            "system": "unprofiled",
            "backend": "vllm",
            "estimation_mode": "fpm_regression",
        },
    )
    caps = _caps()
    regression = PlannerEnginePerfModel(
        worker_type="aggregated", config=config, capabilities=caps.decode
    )
    regression.load_benchmark_fpms(
        [
            ForwardPassMetrics(
                worker_id="history",
                wall_time=0.002 + 0.0001 * batch,
                scheduled_requests=ScheduledRequestMetrics(
                    num_decode_requests=batch,
                    sum_decode_kv_tokens=batch * 20,
                ),
            )
            for batch in range(1, 17)
        ]
    )
    # One live prefill pass supplies the next request's input length, without
    # training a mixed pass. TTFT remains unavailable while decode has a fit.
    regression.add_observations(
        {
            ("history", 0): ForwardPassMetrics(
                worker_id="history",
                wall_time=0.01,
                scheduled_requests=ScheduledRequestMetrics(
                    num_prefill_requests=1, sum_prefill_tokens=100
                ),
            )
        }
    )
    assert regression.has_sufficient_data()
    assert regression.has_live_prefill
    adapter = OrchestratorEngineAdapter(config, caps, clock=VirtualClock())
    adapter.install_regressions(agg=regression)
    counts = _counts(ready=4, pending=1, prefill=0)
    obs = _obs(ready=4, kv=100, prefill=0, decode_requests=1, wall_time=0.0025)
    tick = adapter.initial_tick(start_s=0.0)

    for index in range(3):
        assert tick is not None
        effects = await adapter.tick(
            tick,
            TickInput(now_s=tick.at_s, worker_counts=counts, fpm_observations=obs),
        )
        group = [obs.decode[("d0", 0)]]
        assert (
            regression.estimate_queued_prefill_time(
                group, max_num_batched_tokens=caps.decode.max_num_batched_tokens
            )
            is None
        )
        itl = regression.estimate_scheduled_decode_itl(group, expected=True)
        assert itl is not None and 0 < itl * 1000 < config.itl_ms * 0.8
        if index < 2:
            assert effects.scale_to is None, index
        else:
            assert effects.scale_to is not None
            assert effects.scale_to.num_prefill is None
            assert effects.scale_to.num_decode == 3
        tick = effects.next_tick


@pytest.mark.parametrize("mode", ["decode", "agg"])
def test_startup_easy_consolidation_does_not_immediately_require_scale_up(mode):
    config = _config(mode)
    config.optimization_target = "throughput"
    state = PlannerScalingState(config, _caps())
    state.observe_worker_counts(_counts(ready=2))
    # Each serving worker is under the 60% down threshold, but merging them
    # would use 110% KV capacity. Only cancel the pending third worker.
    decision = state.advance_load(_obs(ready=2, kv=550))
    assert decision is not None and decision.num_decode == 2
    # Once the pending worker is gone, unchanged load must continue to hold.
    state.observe_worker_counts(WorkerCounts(ready_num_decode=2, expected_num_decode=2))
    for _ in range(5):
        decision = state.advance_load(_obs(ready=2, kv=550))
        assert decision is None or decision.num_decode == 2


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_sla_one_ready_worker_can_cancel_startup_without_division_by_zero(role):
    config = PlannerConfig(
        mode=role,
        optimization_target="sla",
        enable_throughput_scaling=False,
        enable_load_scaling=True,
        served_model_name="test",
        min_gpu_budget=-1,
        max_gpu_budget=-1,
    )
    state = PlannerScalingState(config, _caps())
    counts = _counts()
    if role == "prefill":
        counts.pending_num_prefill, counts.pending_num_decode = 1, 0
    state.observe_worker_counts(counts)
    regression = Mock()
    regression.has_sufficient_data.return_value = True
    regression.avg_isl = 100
    obs = _obs()
    regression.query_groups.return_value = [
        ("worker", list((obs.prefill if role == "prefill" else obs.decode).values()))
    ]
    regression.estimate_queued_prefill_time.side_effect = lambda *args, **kwargs: (
        0.005 if kwargs.get("queue_scale") == 0 else 0.01
    )
    regression.estimate_scheduled_decode_itl.return_value = 0.001
    if role == "prefill":
        state._prefill_regression = regression
    else:
        state._decode_regression = regression
    decision = state.advance_load(obs)
    assert decision is not None
    assert (decision.num_prefill if role == "prefill" else decision.num_decode) == 1


def test_pending_peer_capacity_is_preserved_and_charged_to_budget():
    config = _config()
    config.min_gpu_budget = config.max_gpu_budget = 4
    clock = VirtualClock()
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=clock)
    counts = _counts()
    counts.pending_num_prefill = 2
    outcome = _outcome(p=1, d=1, explicit=("decode",))
    # p keeps desired=3, d cancels to 1: total=4, although only 2 are Ready.
    assert adapter._project_scale_to(outcome, counts) is None
    clock.advance(config.load_adjustment_interval_seconds)
    decision = adapter._project_scale_to(outcome, counts)
    assert (
        decision is not None
        and decision.num_prefill is None
        and decision.num_decode == 1
    )


@pytest.mark.parametrize("minimum,ready,expected", [(2, 3, 2), (2, 1, None)])
def test_startup_projection_preserves_component_minimum(minimum, ready, expected):
    config = _config(decode_min_endpoint=minimum)
    clock = VirtualClock()
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=clock)
    counts, outcome = _counts(ready), _outcome(d=0)
    adapter._project_scale_to(outcome, counts)
    clock.advance(config.load_adjustment_interval_seconds)
    decision = adapter._project_scale_to(outcome, counts)
    assert (decision.num_decode if decision else None) == expected


@pytest.mark.asyncio
async def test_connector_rechecks_for_drain_between_observation_and_write():
    deployment, pods = _deployment(), _pods()
    connector = _connector(deployment, pods)
    assert (await connector.get_worker_inventory("p", "d")).startup_in_progress
    pods[0].metadata.deletion_timestamp = datetime.now(timezone.utc)
    await connector.set_component_replicas(
        [TargetReplica(sub_component_type=SubComponentType.DECODE, desired_replicas=1)],
        blocking=False,
    )
    connector.kube_api.update_graph_replicas.assert_not_called()


@pytest.mark.asyncio
async def test_environment_passes_startup_inventory_to_observer_and_clears_it_on_drain():
    deployment, pods = _deployment(), _pods()
    connector = _connector(deployment, pods)
    environment = PlannerEnvironmentImpl(
        config=_config(),
        controller=connector,
        require_prefill=True,
        require_decode=True,
    )
    environment.deployment_state().prefill.info = Mock(k8s_name="p")
    environment.deployment_state().decode.info = Mock(k8s_name="d")
    observer = EnvironmentObservePlugin(
        environment, require_prefill=True, require_decode=True
    )
    await environment._refresh_replica_counts()
    assert observer._collect_worker_counts().pending_num_decode == 1
    pods[0].metadata.deletion_timestamp = datetime.now(timezone.utc)
    await environment._refresh_replica_counts()
    assert not observer._collect_worker_counts().startup_in_progress


def _global_planner(local):
    """A pool Planner's GlobalPlannerConnector reading its DGD through ``local``."""
    connector = GlobalPlannerConnector(Mock(), "runtime", "global")
    connector._local_k8s_connector = local
    connector._local_k8s_init_attempted = True
    return connector


@pytest.mark.asyncio
@pytest.mark.parametrize("global_planner", [False, True])
@pytest.mark.parametrize("mode", ["disagg", "agg"])
async def test_startup_wait_sees_pending_capacity_under_dgd_component_names(
    mode, global_planner
):
    deployment, pods = _deployment(), _pods()
    if mode == "agg":
        worker = deployment["spec"]["components"][1]
        worker.update(name="worker", type="worker")
        deployment["spec"]["components"] = [worker]
        deployment["status"]["components"] = {
            "worker": deployment["status"]["components"]["d"]
        }
        pods = pods[1:]
        for pod in pods:
            pod.metadata.labels["nvidia.com/dynamo-component"] = "worker"
    controller = _connector(deployment, pods)
    environment = PlannerEnvironmentImpl(
        config=_config(mode),
        controller=_global_planner(controller) if global_planner else controller,
        require_prefill=mode == "disagg",
        require_decode=True,
    )
    assert await environment._startup_blocked_only_by_pending()


def test_pending_lookup_resolves_untyped_component_by_explicit_name():
    deployment, pods = _deployment(), _pods()
    prefill, decode = deployment["spec"]["components"]
    prefill["replicas"] = 2
    decode.update(type="", replicas=1)
    deployment["status"]["components"] = {
        "p": {"replicas": 2, "updatedReplicas": 2, "readyReplicas": 1},
        "d": {"replicas": 1, "updatedReplicas": 1, "readyReplicas": 1},
    }
    pods[2].metadata.name = "p1"
    pods[2].metadata.labels["nvidia.com/dynamo-component"] = "p"
    inventory = _connector(deployment, pods)._get_worker_inventory_sync("p", "d")
    assert (inventory.pending_num_prefill, inventory.pending_num_decode) == (1, 0)


@pytest.mark.parametrize("mode", ["disagg", "decode", "agg"])
def test_budget_clamped_up_proposal_cannot_cancel_startup(mode):
    config = _config(mode)
    config.max_gpu_budget = 2 if mode == "disagg" else 1
    state = PlannerScalingState(config, _caps())
    state.observe_worker_counts(_counts())
    assert state.advance_load(_obs(kv=950)) is None


@pytest.mark.parametrize("requested,expected", [(1, 1), (4, None)])
def test_throughput_cancels_startup_only_for_actual_down_intent(requested, expected):
    config = _config()
    config.enable_load_scaling = False
    config.enable_throughput_scaling = True
    config.max_gpu_budget = 2
    state = PlannerScalingState(config, _caps())
    state.observe_worker_counts(_counts())
    state._compute_prefill_replicas = Mock(return_value=1)
    state._compute_decode_replicas = Mock(return_value=requested)
    decision = state._throughput_disagg(1.0, 100.0, 100.0)
    assert (decision.num_decode if decision else None) == expected


def test_worker_becoming_ready_restarts_startup_stabilization():
    config = _config()
    clock = VirtualClock()
    adapter = OrchestratorEngineAdapter(config, _caps(), clock=clock)
    counts, outcome = _counts(ready=2, pending=2), _outcome(d=1)
    adapter._project_scale_to(outcome, counts)
    clock.advance(config.load_adjustment_interval_seconds)
    counts.ready_num_decode, counts.pending_num_decode = 3, 1
    assert adapter._project_scale_to(outcome, counts) is None
    clock.advance(config.load_adjustment_interval_seconds)
    assert adapter._project_scale_to(outcome, counts).num_decode == 1


@pytest.mark.parametrize("power_limit,allowed", [(500, False), (800, True)])
def test_startup_power_budget_includes_pending_peers(power_limit, allowed):
    config = _config()
    config.enable_power_awareness = True
    config.total_gpu_power_limit = power_limit
    caps = _caps()
    caps.prefill.power_watts_per_replica = caps.decode.power_watts_per_replica = 200
    counts = _counts()
    counts.pending_num_prefill = 2
    clock = VirtualClock()
    adapter = OrchestratorEngineAdapter(config, caps, clock=clock)
    outcome = _outcome(d=1, explicit=("decode",))
    adapter._project_scale_to(outcome, counts)
    clock.advance(config.load_adjustment_interval_seconds)
    assert (adapter._project_scale_to(outcome, counts) is not None) is allowed
