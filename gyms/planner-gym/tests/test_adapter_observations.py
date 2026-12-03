# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rival policies must distinguish rank measurements from missing telemetry."""

import asyncio
import importlib
import json

import pytest

planner_types = pytest.importorskip("dynamo.planner.core.types")
metrics = importlib.import_module("dynamo.common.forward_pass_metrics")
adapters = importlib.import_module("autoscaling_arena.adapters")
aggregation = importlib.import_module("autoscaling_arena.adapters.aggregation")

pytestmark = [pytest.mark.pre_merge, pytest.mark.gpu_0, pytest.mark.unit]


def _rank_metrics(worker_id, rank, *, kv_tokens=0, waiting=0):
    return metrics.ForwardPassMetrics(
        worker_id=worker_id,
        dp_rank=rank,
        scheduled_requests=metrics.ScheduledRequestMetrics(
            sum_decode_kv_tokens=kv_tokens,
        ),
        queued_requests=metrics.QueuedRequestMetrics(num_prefill_requests=waiting),
    )


def _fleet(dp_size, *, kv_tokens=1600):
    return {
        (str(worker), rank): _rank_metrics(str(worker), rank, kv_tokens=kv_tokens)
        for worker in range(4)
        for rank in range(dp_size)
    }


@pytest.mark.parametrize("dp_size", [1, 4])
@pytest.mark.parametrize("pool", ["prefill", "decode", "all"])
def test_saturated_rank_caches_mean_a_saturated_worker(dp_size, pool):
    role = "prefill" if pool == "prefill" else "decode"
    fpm = planner_types.FpmObservations(**{role: _fleet(dp_size)})
    caps = planner_types.WorkerCapabilities(
        **{role: planner_types.EngineCapabilities(max_kv_tokens=1600 * dp_size)}
    )

    assert aggregation.aggregate_kv_util(fpm, caps, pool=pool) == pytest.approx(1.0)


def test_worker_utilization_is_not_weighted_by_reported_rank_count():
    fpm = planner_types.FpmObservations(
        decode={
            ("a", 0): _rank_metrics("a", 0, kv_tokens=1600),
            ("a", 1): _rank_metrics("a", 1, kv_tokens=1600),
            ("b", 0): _rank_metrics("b", 0, kv_tokens=1600),
        }
    )
    caps = planner_types.WorkerCapabilities(
        decode=planner_types.EngineCapabilities(max_kv_tokens=6400)
    )
    # Worker a reports 0.5 of its total capacity; worker b reports 0.25.
    assert aggregation.aggregate_kv_util(fpm, caps) == pytest.approx(0.375)


def test_combined_pools_use_each_roles_capacity_and_worker_identity():
    fpm = planner_types.FpmObservations(
        prefill={("same-id", 0): _rank_metrics("same-id", 0, kv_tokens=800)},
        decode={("same-id", 0): _rank_metrics("same-id", 0, kv_tokens=2400)},
    )
    caps = planner_types.WorkerCapabilities(
        prefill=planner_types.EngineCapabilities(max_kv_tokens=1600),
        decode=planner_types.EngineCapabilities(max_kv_tokens=3200),
    )
    assert aggregation.aggregate_kv_util(fpm, caps, pool="all") == pytest.approx(0.625)


def _observations(kind, role):
    if kind == "absent":
        return None
    if kind == "unset":
        return planner_types.FpmObservations()
    if kind == "empty":
        return planner_types.FpmObservations(**{role: {}})
    if kind == "wrong_pool":
        other = "decode" if role == "prefill" else "prefill"
        return planner_types.FpmObservations(
            **{other: {("other", 0): _rank_metrics("other", 0)}}
        )
    return planner_types.FpmObservations(
        **{role: {("idle", 0): _rank_metrics("idle", 0)}}
    )


@pytest.mark.parametrize("kind", ["absent", "unset", "empty", "wrong_pool", "idle"])
def test_measurements_preserve_missing_vs_observed_zero(kind):
    fpm = _observations(kind, "prefill")
    queue = aggregation.aggregate_queue_depth(fpm, pool="prefill")
    caps = planner_types.WorkerCapabilities(
        prefill=planner_types.EngineCapabilities(max_kv_tokens=1600)
    )
    kv = aggregation.aggregate_kv_util(fpm, caps, pool="prefill")
    if kind == "idle":
        assert queue == 0
        assert kv == 0.0
    else:
        assert queue is None
        assert kv is None


def test_queue_totals_include_each_rank_in_the_selected_pool():
    fpm = planner_types.FpmObservations(
        prefill={
            ("a", 0): _rank_metrics("a", 0, waiting=2),
            ("a", 1): _rank_metrics("a", 1, waiting=3),
        },
        decode={("b", 0): _rank_metrics("b", 0, waiting=10)},
    )
    assert aggregation.aggregate_queue_depth(fpm, pool="prefill") == 5
    assert aggregation.aggregate_queue_depth(fpm, pool="all") == 15


def _tick(engine, fpm, *, ready=1):
    counts = planner_types.WorkerCounts(
        ready_num_prefill=ready,
        ready_num_decode=ready,
        expected_num_prefill=4,
        expected_num_decode=4,
        prefill_scaling_in_progress=ready < 4,
        decode_scaling_in_progress=ready < 4,
    )
    return asyncio.run(
        engine.tick(
            engine.initial_tick(15.0),
            planner_types.TickInput(
                now_s=15.0, worker_counts=counts, fpm_observations=fpm
            ),
        )
    )


@pytest.mark.parametrize(
    "factory", [adapters.KedaAutoscaler, adapters.ReactiveAutoscaler]
)
@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("kind", ["absent", "unset", "empty", "idle"])
def test_queue_policies_hold_missing_measurements_but_scale_down_measured_idle(
    factory, mode, kind
):
    role = "prefill" if mode == "disagg" else "decode"
    effects = _tick(factory(mode=mode), _observations(kind, role))
    target = (
        effects.scale_to.num_prefill
        if mode == "disagg"
        else effects.scale_to.num_decode
    )
    if kind == "idle":
        assert target < 4
    else:
        assert target == 4


@pytest.mark.parametrize(
    "factory", [adapters.KedaAutoscaler, adapters.ReactiveAutoscaler]
)
def test_disagg_queue_policies_ignore_other_pool_measurements(factory):
    effects = _tick(factory(mode="disagg"), _observations("wrong_pool", "prefill"))
    assert effects.scale_to.num_prefill == 4


@pytest.mark.parametrize(
    "factory", [adapters.KedaAutoscaler, adapters.ReactiveAutoscaler]
)
def test_dp4_cache_saturation_scales_up_instead_of_down(factory):
    caps = planner_types.WorkerCapabilities(
        decode=planner_types.EngineCapabilities(max_kv_tokens=6400)
    )
    effects = _tick(
        factory(mode="disagg", capabilities=caps),
        planner_types.FpmObservations(decode=_fleet(4)),
        ready=4,
    )
    assert effects.scale_to.num_decode == 5


class _SetupCaptured(Exception):
    """Stops a replay once its controller and replay adapter are built."""


def _engine_args(dp_size):
    # 100 blocks of 16 tokens: one rank holds 1600 KV tokens.
    return json.dumps(
        {
            "dp_size": dp_size,
            "engine": {
                "num_gpu_blocks": 100,
                "block_size": 16,
                "timing_model": {"type": "fixed", "prefill_ms": 10.0, "decode_ms": 5.0},
            },
        }
    )


def _replay_setup(monkeypatch, factory, *, mode="agg", dp_size=8, prefill_dp_size=2):
    """The engine a replay builds and the capabilities of its replay adapter."""
    pytest.importorskip(
        "dynamo._core", reason="requires the optional native replay runtime"
    )
    sims = pytest.importorskip("autoscaling_arena.runners.sims")
    seen = {}

    def capture(**kwargs):
        seen.update(engine=kwargs["engine"], capabilities=kwargs["capabilities"])
        raise _SetupCaptured

    monkeypatch.setattr(sims, "ReplayPlannerAdapter", capture)
    engine_args = (
        {"extra_engine_args": _engine_args(dp_size)}
        if mode == "agg"
        else {
            "prefill_engine_args": _engine_args(prefill_dp_size),
            "decode_engine_args": _engine_args(dp_size),
        }
    )
    with pytest.raises(_SetupCaptured):
        sims.run_arena_replay(
            trace_file="unused.jsonl",
            autoscaler=factory,
            substrate_config={"mode": mode},
            **engine_args,
        )
    return seen


def _sim_factory(autoscaler_type, *, topology="agg", config=None):
    match_config = importlib.import_module("autoscaling_arena.match_config")
    match_runner = importlib.import_module("autoscaling_arena.match_runner")
    autoscaler = match_config.SimAutoscalerConfig(
        name=autoscaler_type,
        type=autoscaler_type,
        start=match_config.ReplicaCounts(prefill=1, decode=1),
        config=config or {},
    )
    return match_runner._build_sim_factory(autoscaler, topology=topology), autoscaler


def _record_planner_capabilities(monkeypatch):
    """Capture what the builtin Planner factory hands its engine."""
    planner_adapter = importlib.import_module("autoscaling_arena.adapters.planner")
    built = []

    def engine(config, capabilities, **kwargs):
        built.append(capabilities)
        return object()

    monkeypatch.setattr(planner_adapter, "OrchestratorEngineAdapter", engine)
    return built


@pytest.mark.parametrize("autoscaler_type", ["keda", "reactive"])
@pytest.mark.parametrize("dp_size", [1, 8])
def test_rival_controllers_get_the_kv_capacity_of_a_whole_worker(
    monkeypatch, autoscaler_type, dp_size
):
    factory, _ = _sim_factory(autoscaler_type)
    seen = _replay_setup(monkeypatch, factory, dp_size=dp_size)

    rival_caps = seen["engine"]._capabilities
    assert rival_caps is seen["capabilities"]
    assert rival_caps.decode.max_kv_tokens == 1600 * dp_size
    # Every rank of every worker is full: the rival reads a saturated fleet.
    fpm = planner_types.FpmObservations(decode=_fleet(dp_size))
    assert aggregation.aggregate_kv_util(fpm, rival_caps) == pytest.approx(1.0)


def test_mpc_capacity_model_gets_the_kv_capacity_of_a_whole_worker(monkeypatch):
    factory, _ = _sim_factory("mpc", config={"forward_model": {"type": "roofline"}})
    seen = _replay_setup(monkeypatch, factory)

    assert seen["capabilities"].decode.max_kv_tokens == 1600 * 8
    assert seen["engine"]._capacity._max_kv_tokens == 1600 * 8


def test_rival_controllers_get_each_pools_own_rank_count(monkeypatch):
    factory, _ = _sim_factory("keda", topology="disagg")
    caps = _replay_setup(monkeypatch, factory, mode="disagg")["capabilities"]

    assert caps.prefill.max_kv_tokens == 1600 * 2
    assert caps.decode.max_kv_tokens == 1600 * 8


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("limited", [False, True])
def test_builtin_planner_gets_the_kv_capacity_of_one_rank(
    monkeypatch, tmp_path, mode, limited
):
    match_runner = importlib.import_module("autoscaling_arena.match_runner")
    built = _record_planner_capabilities(monkeypatch)
    factory, autoscaler = _sim_factory("planner", topology=mode)
    if limited:
        monkeypatch.setattr(
            match_runner, "feasible_worker_targets", lambda *args: ((1, 1),)
        )
        factory = match_runner._limit_sim_factory(
            factory, None, autoscaler, tmp_path / "limits.jsonl"
        )
    seen = _replay_setup(monkeypatch, factory, mode=mode)

    (planner_caps,) = built
    assert planner_caps is seen["capabilities"]
    assert planner_caps.decode.max_kv_tokens == 1600
    if mode == "disagg":
        assert planner_caps.prefill.max_kv_tokens == 1600


def test_worker_limits_keep_a_rivals_whole_worker_capacity(monkeypatch, tmp_path):
    match_runner = importlib.import_module("autoscaling_arena.match_runner")
    factory, autoscaler = _sim_factory("keda")
    monkeypatch.setattr(
        match_runner, "feasible_worker_targets", lambda *args: ((1, 1),)
    )
    limited = match_runner._limit_sim_factory(
        factory, None, autoscaler, tmp_path / "limits.jsonl"
    )
    caps = _replay_setup(monkeypatch, limited)["capabilities"]

    assert caps.decode.max_kv_tokens == 1600 * 8


@pytest.mark.parametrize(
    "wrappers", [0, 1, 2], ids=["bare", "limited", "limited_twice"]
)
def test_unmarked_factory_of_the_builtin_planner_is_rejected(
    monkeypatch, tmp_path, wrappers
):
    match_runner = importlib.import_module("autoscaling_arena.match_runner")
    marked, autoscaler = _sim_factory("planner")

    def factory(config, capabilities):
        return marked(config, capabilities)

    monkeypatch.setattr(
        match_runner, "feasible_worker_targets", lambda *args: ((1, 1),)
    )
    for index in range(wrappers):
        factory = match_runner._limit_sim_factory(
            factory, None, autoscaler, tmp_path / f"limits-{index}.jsonl"
        )
    with pytest.raises(ValueError, match="per_rank_capabilities = True"):
        _replay_setup(monkeypatch, factory)
