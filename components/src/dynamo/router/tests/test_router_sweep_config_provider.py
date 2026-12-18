# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402
# Optional-dependency preflight must run before the simulation imports.

"""Parity tests for the Router-owned Sweeper sweep configuration provider."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

pytest.importorskip(
    "aisim.sweeper",
    reason="AI Simulate is an optional Dynamo simulation dependency",
)

from aisim.config_adapter import PredictionAdapterContext, RecommendationAdapterContext
from aisim.sweeper.provider import CandidateContext, SweepContext
from aisim.sweeper.replay import BackendDeploymentSpec

import dynamo.router.simulation.provider as router_provider_module
from dynamo.router.simulation import create_provider

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.planner,
]

# For tests of the sources that the deprecated router section reads (the AIS
# load model without ``ais_perf_model``). Its warning is tested in
# test_router_ais_perf_model_key.py.
_old_router_section = pytest.mark.filterwarnings(
    "ignore:router.prefill_load_model.type:FutureWarning"
)


def _sweep_context() -> SweepContext:
    return SweepContext(
        core_search_space={"deployment_mode": ["agg", "disagg"]},
        workload={"trace_path": "trace.jsonl"},
        goal={"target": "throughput"},
        show_progress=False,
    )


def _candidate_context() -> CandidateContext:
    deployment = BackendDeploymentSpec(
        deployment_mode="agg",
        backend="vllm",
        backend_version="0.11.0",
    )
    return CandidateContext(
        sample={"deployment_mode": "agg"},
        backend_deployment=deployment,
    )


def test_round_robin_only_has_no_inactive_router_dimensions() -> None:
    plan = create_provider().generate_search_space(
        {"mode": ["round_robin"]},
        _sweep_context(),
    )

    assert plan.fragment.choices_by_branch == {
        "agg": {"mode": ["round_robin"]},
        "disagg": {"mode": ["round_robin"]},
    }
    assert plan.potential_runtime_hooks == ()


def test_round_robin_materializes_no_dynamo_hook() -> None:
    adapter = create_provider()
    plan = adapter.generate_search_space(
        {"mode": ["round_robin"]},
        _sweep_context(),
    )

    replay_spec = adapter.materialize_replay(
        plan,
        {"mode": "round_robin"},
        _candidate_context(),
    )

    assert replay_spec.config == {"mode": "round_robin"}
    assert replay_spec.runtime_hooks == ()


def test_kv_router_materializes_current_router_config_without_kvbm() -> None:
    adapter = create_provider()
    plan = adapter.generate_search_space(
        {
            "mode": ["kv_router"],
            "overlap_score_credit": [0.5],
            "prefill_load_scale": [4.0],
            "temperature": [0.2],
        },
        _sweep_context(),
    )

    replay_spec = adapter.materialize_replay(
        plan,
        {
            "mode": "kv_router",
            "overlap_score_credit": 0.5,
            "prefill_load_scale": 4.0,
            "temperature": 0.2,
        },
        _candidate_context(),
    )

    assert replay_spec.config == {
        "mode": "kv_router",
        "overlap_score_credit": 0.5,
        "prefill_load_scale": 4.0,
        "router_temperature": 0.2,
    }
    hook = replay_spec.runtime_hooks[0]
    assert hook.provider == "dynamo.router"
    assert hook.kind == "placement_policy"
    assert hook.config == {
        "router_mode": "kv_router",
        "router_config": {
            "overlap_score_credit": 0.5,
            "prefill_load_scale": 4.0,
            "router_temperature": 0.2,
        },
    }
    assert "host_cache_hit_weight" not in hook.config["router_config"]
    assert "disk_cache_hit_weight" not in hook.config["router_config"]


def test_kv_router_rejects_admission_pins_until_replay_supports_them() -> None:
    with pytest.raises(ValueError, match="admission-control"):
        create_provider().generate_search_space(
            {
                "mode": ["kv_router"],
                "active_decode_blocks_threshold": 16,
            },
            _sweep_context(),
        )


def test_provider_owns_its_adapter_and_hook_abi_versions() -> None:
    adapter = create_provider()

    assert router_provider_module._PROVIDER_API_VERSION == 1
    assert router_provider_module._ROUTER_HOOK_API_VERSION == 1
    assert adapter.api_version == router_provider_module._PROVIDER_API_VERSION
    assert adapter.config_adapter_api_version == 3
    assert adapter.section == "router"


def test_public_router_validation_is_owned_by_dynamo_adapter() -> None:
    adapter = create_provider()
    prediction_context = PredictionAdapterContext(engine={}, traffic={}, evaluation={})
    recommendation_context = RecommendationAdapterContext(
        engine={},
        traffic={},
        evaluation={},
        optimization={},
        sweep=_sweep_context(),
    )

    assert adapter.compile_prediction({}, prediction_context).config == {
        "policy": "round_robin",
        "prefill_load_model": {"type": "none"},
    }
    plan = adapter.compile_recommendation({}, recommendation_context)
    assert plan.fragment.choices_by_branch["agg"] == {
        "mode": ["round_robin", "kv_router"]
    }
    conditional = plan.fragment.conditional_by_branch["agg"][0]
    assert conditional.selector == "mode"
    assert conditional.values == ["kv_router"]
    assert conditional.choices["prefill_load_model_type"] == ["none", "ais"]
    assert conditional.choices["temperature"] == [0.0, 0.2, 0.5, 1.0]

    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        adapter.compile_prediction({"not_a_router_knob": True}, prediction_context)
    with pytest.raises(ValueError, match="less than or equal to 31536000"):
        adapter.compile_prediction(
            {
                "policy": "kv_router",
                "conversation_affinity": {"ttl_seconds": 31_536_001},
            },
            prediction_context,
        )
    with pytest.raises(ValueError, match="round_robin rejects"):
        adapter.compile_recommendation(
            {
                "policy": "round_robin",
                "prefill_load_model": {"type": "ais"},
            },
            recommendation_context,
        )


def test_public_router_search_accepts_custom_values_and_emits_public_config() -> None:
    adapter = create_provider()
    plan = adapter.generate_search_space(
        {
            "policy": {"choices": ["round_robin", "kv_router"]},
            "prefill_load_model": {"type": "none"},
            "overlap_score_credit": {"choices": [0.1]},
            "prefill_load_scale": {"choices": [3.0]},
            "temperature": {"choices": [0.1]},
        },
        _sweep_context(),
    )

    choices = plan.fragment.choices_by_branch["agg"]
    assert choices["mode"] == ["round_robin", "kv_router"]
    assert choices["temperature"] == [0.1]
    replay_spec = adapter.materialize_replay(
        plan,
        {
            "mode": "kv_router",
            "prefill_load_model_type": "none",
            "overlap_score_credit": 0.1,
            "prefill_load_scale": 3.0,
            "temperature": 0.1,
        },
        _candidate_context(),
    )

    assert replay_spec.config == {
        "policy": "kv_router",
        "prefill_load_model": {"type": "none"},
        "overlap_score_credit": 0.1,
        "prefill_load_scale": 3.0,
        "temperature": 0.1,
    }
    assert replay_spec.runtime_hooks[0].config["ais_perf_config"] is None


def test_public_router_search_without_policy_matches_recommendation() -> None:
    adapter = create_provider()
    plan = adapter.generate_search_space(
        {"prefill_load_model": {"type": {"choices": ["none", "ais"]}}},
        _sweep_context(),
    )

    assert plan.state["public_schema"] is True
    assert plan.fragment.choices_by_branch["agg"] == {
        "mode": ["round_robin", "kv_router"]
    }
    (conditional,) = plan.fragment.conditional_by_branch["agg"]
    assert conditional.values == ["kv_router"]
    assert conditional.choices["prefill_load_model_type"] == ["none", "ais"]
    replay_spec = adapter.materialize_replay(
        plan, {"mode": "round_robin"}, _candidate_context()
    )
    assert replay_spec.config == {
        "policy": "round_robin",
        "prefill_load_model": {"type": "none"},
    }


def test_public_router_search_without_policy_rejects_unknown_fields() -> None:
    with pytest.raises(ValueError, match="types"):
        create_provider().generate_search_space(
            {"prefill_load_model": {"types": "ais"}},
            _sweep_context(),
        )


def test_public_router_prediction_materializes_runtime_hook() -> None:
    replay_spec = create_provider().compile_prediction(
        {
            "policy": "kv_router",
            "prefill_load_model": {"type": "none"},
            "temperature": 0.1,
        },
        PredictionAdapterContext(
            engine={},
            traffic={},
            evaluation={},
        ),
    )

    assert replay_spec.config["policy"] == "kv_router"
    assert replay_spec.runtime_hooks[0].config["router_config"] == {
        "overlap_score_credit": 1.0,
        "prefill_load_scale": 1.0,
        "router_temperature": 0.1,
        "router_prefill_load_model": "none",
    }


def test_public_router_prediction_forwards_use_kv_events() -> None:
    replay_spec = create_provider().compile_prediction(
        {"policy": "kv_router", "use_kv_events": False},
        PredictionAdapterContext(engine={}, traffic={}, evaluation={}),
    )

    assert replay_spec.config["use_kv_events"] is False
    assert (
        replay_spec.runtime_hooks[0].config["router_config"]["use_kv_events"] is False
    )
    with pytest.raises(ValueError, match="do not accept null"):
        create_provider().compile_prediction(
            {"policy": "kv_router", "use_kv_events": None},
            PredictionAdapterContext(engine={}, traffic={}, evaluation={}),
        )


def test_public_router_policy_config_reaches_runtime_config() -> None:
    context = PredictionAdapterContext(engine={}, traffic={}, evaluation={})
    replay_spec = create_provider().compile_prediction(
        {"policy": "kv_router", "policy_config": "two-tier.yaml"},
        context,
    )

    assert replay_spec.config["policy_config"] == "two-tier.yaml"
    router_config = replay_spec.runtime_hooks[0].config["router_config"]
    assert router_config["router_policy_config"] == "two-tier.yaml"

    with pytest.raises(ValueError, match="round_robin requires"):
        create_provider().compile_prediction(
            {"policy": "round_robin", "policy_config": "two-tier.yaml"},
            context,
        )


@_old_router_section
def test_public_router_ais_load_model_reaches_runtime_config() -> None:
    replay_spec = create_provider().compile_prediction(
        {
            "policy": "kv_router",
            "prefill_load_model": {"type": "ais"},
        },
        PredictionAdapterContext(
            engine={
                "mode": "aggregated",
                "model": "example/model",
                "hardware": "h200_sxm",
                "backend": "vllm",
                "backend_version": "0.11.0",
                "workers": {
                    "aggregated": {
                        "parallelism": {
                            "tensor": 1,
                            "attention_data": 1,
                            "moe_tensor": 1,
                            "moe_expert": 1,
                        }
                    }
                },
            },
            traffic={},
            evaluation={},
        ),
    )

    hook_config = replay_spec.runtime_hooks[0].config
    assert hook_config["router_config"]["router_prefill_load_model"] == "ais"
    from aisim_core.sdk import ForwardPassPerfModelConfig

    expected = ForwardPassPerfModelConfig(
        backend="vllm",
        system="h200_sxm",
        model="example/model",
        backend_version="0.11.0",
        worker_type="aggregated",
    ).to_dict(resolve_systems_paths=False)
    expected["systems_paths"] = []
    assert hook_config["ais_perf_config"] == expected


@pytest.mark.parametrize("nested_path", [None, "matching", "conflicting"])
def test_public_router_preserves_external_fpm_path_and_controls(
    tmp_path, nested_path
) -> None:
    roots = [tmp_path / "first", tmp_path / "second"]
    for root in roots:
        root.mkdir()
    fpm_path = str(tmp_path / "forward.parquet")
    controls = {"correction": {"enabled": False}}
    if nested_path is not None:
        controls["fpm_interpolation"] = {
            "fpm_parquet_path": fpm_path
            if nested_path == "matching"
            else str(tmp_path / "other.parquet")
        }
    engine = {
        "mode": "disaggregated",
        "model": "example/model",
        "hardware": "h200_sxm",
        "backend": "vllm",
        "workers": {
            "prefill": {
                "timing": {
                    "estimation_mode": "fpm_interpolation",
                    "fpm_parquet_path": fpm_path,
                    "systems_paths": [str(root) for root in roots],
                    "estimator_config": controls,
                },
            }
        },
    }
    original = deepcopy(engine)
    context = PredictionAdapterContext(engine=engine, traffic={}, evaluation={})
    public = {"policy": "kv_router", "prefill_load_model": {"type": "ais"}}
    if nested_path == "conflicting":
        with pytest.raises(ValueError, match="conflicting fpm_parquet_path"):
            create_provider().compile_prediction(public, context)
    else:
        with pytest.warns(FutureWarning, match="without router.ais_perf_model"):
            replay_spec = create_provider().compile_prediction(public, context)
        perf_config = replay_spec.runtime_hooks[0].config["ais_perf_config"]
        assert perf_config["worker_type"] == "prefill"
        assert perf_config["systems_paths"] == [str(root) for root in roots]
        assert perf_config["estimation_mode"] == "fpm_interpolation"
        assert perf_config["estimator_config"] == {
            "correction": {"enabled": False},
            "fpm_interpolation": {"fpm_parquet_path": fpm_path},
        }
    assert engine == original


def test_router_public_schema_rejects_internal_fields_and_supports_ranges() -> None:
    adapter = create_provider()
    context = RecommendationAdapterContext(
        engine={},
        traffic={},
        evaluation={},
        optimization={},
        sweep=_sweep_context(),
    )
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        adapter.compile_recommendation(
            {"policy": "kv_router", "mode": ["round_robin"]}, context
        )

    plan = adapter.compile_recommendation(
        {
            "policy": "kv_router",
            "temperature": {"range": {"min": 0.1, "max": 1.0}},
            "prefill_load_scale": {"range": {"min": 0.25, "max": 32.0, "scale": "log"}},
        },
        context,
    )
    assert plan.fragment.float_ranges_by_branch["agg"] == {
        "temperature": (0.1, 1.0),
        "prefill_load_scale": (0.25, 32.0),
    }
    assert plan.fragment.log_float_ranges_by_branch["agg"] == ["prefill_load_scale"]


def test_round_robin_load_model_error_names_the_conflict() -> None:
    with pytest.raises(ValueError, match="rejects prefill_load_model.type"):
        create_provider().compile_recommendation(
            {
                "policy": "round_robin",
                "prefill_load_model": {"type": "ais"},
            },
            RecommendationAdapterContext(
                engine={},
                traffic={},
                evaluation={},
                optimization={},
                sweep=_sweep_context(),
            ),
        )


def test_mixed_router_policy_preserves_continuous_and_log_ranges() -> None:
    adapter = create_provider()
    context = RecommendationAdapterContext(
        engine={},
        traffic={},
        evaluation={},
        optimization={},
        sweep=_sweep_context(),
    )
    plan = adapter.compile_recommendation(
        {
            "policy": {"choices": ["round_robin", "kv_router"]},
            "temperature": {"range": {"min": 0.1, "max": 1.0}},
            "prefill_load_scale": {"range": {"min": 0.25, "max": 32.0, "scale": "log"}},
        },
        context,
    )

    conditional = plan.fragment.conditional_by_branch["agg"][0]
    assert conditional.float_ranges == {
        "temperature": (0.1, 1.0),
        "prefill_load_scale": (0.25, 32.0),
    }
    assert conditional.log_float_ranges == ["prefill_load_scale"]
    assert plan.fragment.choices_by_branch["agg"] == {
        "mode": ["round_robin", "kv_router"]
    }

    kv_router = adapter.materialize_candidate(
        plan,
        {
            "mode": "kv_router",
            "prefill_load_model_type": "none",
            "overlap_score_credit": 0.5,
            "prefill_load_scale": 3.25,
            "temperature": 0.75,
        },
        _candidate_context(),
    )
    assert kv_router.config["policy"] == "kv_router"
    assert kv_router.config["prefill_load_scale"] == 3.25
    assert kv_router.config["temperature"] == 0.75

    round_robin = adapter.materialize_candidate(
        plan,
        {"mode": "round_robin"},
        _candidate_context(),
    )
    assert round_robin.config == {
        "policy": "round_robin",
        "prefill_load_model": {"type": "none"},
    }
    assert round_robin.runtime_hooks == ()


@_old_router_section
def test_candidate_ais_materialization_preserves_independent_router_controls(
    tmp_path,
) -> None:
    adapter = create_provider()
    plan = adapter.compile_recommendation(
        {
            "policy": "kv_router",
            "prefill_load_model": {"type": "ais"},
        },
        RecommendationAdapterContext(
            engine={},
            traffic={},
            evaluation={},
            optimization={},
            sweep=_sweep_context(),
        ),
    )
    selection = {
        name: values[0]
        for name, values in plan.fragment.choices_by_branch["agg"].items()
    }
    context = CandidateContext(
        sample={
            "deployment_mode": "agg",
            "backend": "vllm",
            "backend_version": "0.11.0",
            "hardware_sku": "h200_sxm",
            "model_name": "example/model",
            "tp": 1,
            "attention_dp": 1,
        },
        backend_deployment=BackendDeploymentSpec(
            deployment_mode="agg",
            backend="vllm",
            backend_version="0.11.0",
        ),
    )

    controls = {"fpm_regression": {"sampling": {"bins_per_axis": [2, 8]}}}
    plan.state["core_search_space"].update(
        {
            "systems_paths": [str(tmp_path)],
            "role_estimator_controls": {
                "agg": {
                    "estimation_mode": "fpm_regression",
                    "estimator_config": controls,
                }
            },
        }
    )
    fallback = adapter.materialize_candidate(plan, selection, context)
    fallback_config = fallback.runtime_hooks[0].config["ais_perf_config"]
    assert fallback_config["worker_type"] == "aggregated"
    assert fallback_config["moe_tp_size"] is None
    assert fallback_config["moe_ep_size"] is None
    assert fallback_config["systems_paths"] == [str(tmp_path)]
    assert fallback_config["estimation_mode"] == "fpm_regression"
    assert fallback_config["estimator_config"] == controls
    canonical = {
        "model": "example/model",
        "system": "h200_sxm",
        "backend": "vllm",
        "worker_type": "aggregated",
        "systems_paths": ["/first", "/second"],
        "estimator_config": {"correction": {"enabled": False}},
    }
    context.sample["forward_pass_estimators"] = {"agg": {"config": canonical}}
    result = adapter.materialize_candidate(plan, selection, context)
    assert result.runtime_hooks[0].config["ais_perf_config"] == canonical
    assert result.runtime_hooks[0].config["ais_perf_config"] is not canonical


@pytest.mark.parametrize(
    "config",
    [
        {"policy": "kv_router", "overlap_score_credit": None},
        {"policy": "kv_router", "prefill_load_scale": None},
        {"policy": "kv_router", "temperature": None},
    ],
)
def test_router_rejects_explicit_null_numeric_knobs(
    config: dict[str, object],
) -> None:
    adapter = create_provider()
    with pytest.raises(ValueError, match="do not accept null"):
        adapter.compile_prediction(
            config,
            PredictionAdapterContext(engine={}, traffic={}, evaluation={}),
        )
    with pytest.raises(ValueError, match="do not accept null"):
        adapter.compile_recommendation(
            config,
            RecommendationAdapterContext(
                engine={},
                traffic={},
                evaluation={},
                optimization={},
                sweep=_sweep_context(),
            ),
        )


def test_router_stepped_float_range_includes_exact_endpoint() -> None:
    plan = create_provider().compile_recommendation(
        {
            "policy": "kv_router",
            "temperature": {"range": {"min": 0.1, "max": 0.3, "step": 0.1}},
        },
        RecommendationAdapterContext(
            engine={},
            traffic={},
            evaluation={},
            optimization={},
            sweep=_sweep_context(),
        ),
    )

    assert plan.fragment.choices_by_branch["agg"]["temperature"] == [
        0.1,
        0.2,
        0.3,
    ]


def test_singleton_round_robin_policy_domain_uses_conditional_default() -> None:
    plan = create_provider().compile_recommendation(
        {"policy": {"choices": ["round_robin"]}},
        RecommendationAdapterContext(
            engine={},
            traffic={},
            evaluation={},
            optimization={},
            sweep=_sweep_context(),
        ),
    )

    assert plan.fragment.choices_by_branch == {
        "agg": {"mode": ["round_robin"]},
        "disagg": {"mode": ["round_robin"]},
    }


def test_kv_router_prediction_materializes_documented_defaults() -> None:
    spec = create_provider().compile_prediction(
        {"policy": "kv_router"},
        PredictionAdapterContext(engine={}, traffic={}, evaluation={}),
    )
    assert spec.config == {
        "policy": "kv_router",
        "prefill_load_model": {"type": "none"},
        "overlap_score_credit": 1.0,
        "prefill_load_scale": 1.0,
        "temperature": 0.0,
    }


def test_both_kv_router_plan_shapes_expand_knob_domains_identically() -> None:
    adapter = create_provider()
    context = RecommendationAdapterContext(
        engine={},
        traffic={},
        evaluation={},
        optimization={},
        sweep=_sweep_context(),
    )
    knobs = {
        "overlap_score_credit": {"range": {"min": 0.5, "max": 0.5}},
        "prefill_load_scale": {"range": {"min": 0, "max": 1, "step": 0.3}},
        "temperature": {"range": {"min": 0.1, "max": 1.0}},
    }
    flat = adapter.compile_recommendation({"policy": "kv_router", **knobs}, context)
    mixed = adapter.compile_recommendation(
        {"policy": {"choices": ["round_robin", "kv_router"]}, **knobs}, context
    )

    expanded = {
        "prefill_load_model_type": ["none", "ais"],
        "overlap_score_credit": [0.5],
        "prefill_load_scale": [0.0, 0.3, 0.6, 0.9],
    }
    conditional = mixed.fragment.conditional_by_branch["agg"][0]
    assert flat.fragment.choices_by_branch["agg"] == {"mode": ["kv_router"], **expanded}
    assert conditional.choices == expanded
    assert (
        flat.fragment.float_ranges_by_branch["agg"]
        == conditional.float_ranges
        == {"temperature": (0.1, 1.0)}
    )
    assert flat.fragment.log_float_ranges_by_branch["agg"] == []
    assert conditional.log_float_ranges == []


def test_recommendation_policy_config_scalar_and_round_trip() -> None:
    adapter = create_provider()
    rec_ctx = RecommendationAdapterContext(
        engine={},
        traffic={},
        evaluation={},
        optimization={},
        sweep=_sweep_context(),
    )
    pred_ctx = PredictionAdapterContext(engine={}, traffic={}, evaluation={})

    plan = adapter.compile_recommendation(
        {
            "policy": "kv_router",
            "prefill_load_model": {"type": "none"},
            "overlap_score_credit": 0.5,
            "prefill_load_scale": 2.0,
            "temperature": 0.0,
            "policy_config": "two-tier.yaml",
        },
        rec_ctx,
    )

    assert plan.fragment.choices_by_branch["agg"]["policy_config"] == ["two-tier.yaml"]
    assert json.loads(json.dumps(plan.state)) == plan.state

    selection = {
        name: values[0]
        for name, values in plan.fragment.choices_by_branch["agg"].items()
    }
    replay_spec = adapter.materialize_candidate(plan, selection, _candidate_context())

    assert replay_spec.config == {
        "policy": "kv_router",
        "prefill_load_model": {"type": "none"},
        "overlap_score_credit": 0.5,
        "prefill_load_scale": 2.0,
        "temperature": 0.0,
        "policy_config": "two-tier.yaml",
    }
    assert (
        replay_spec.runtime_hooks[0].config["router_config"]["router_policy_config"]
        == "two-tier.yaml"
    )
    predicted = adapter.compile_prediction(replay_spec.config, pred_ctx)
    assert predicted == replay_spec

    with pytest.raises(KeyError, match="policy_config"):
        adapter.materialize_candidate(
            plan,
            {k: v for k, v in selection.items() if k != "policy_config"},
            _candidate_context(),
        )
    with pytest.raises(TypeError, match="policy_config selection must be a string"):
        adapter.materialize_candidate(
            plan,
            {**selection, "policy_config": 123},
            _candidate_context(),
        )


def test_recommendation_policy_config_choices_with_null_and_mixed_policy() -> None:
    adapter = create_provider()
    rec_ctx = RecommendationAdapterContext(
        engine={},
        traffic={},
        evaluation={},
        optimization={},
        sweep=_sweep_context(),
    )
    pred_ctx = PredictionAdapterContext(engine={}, traffic={}, evaluation={})

    plan = adapter.compile_recommendation(
        {
            "policy": {"choices": ["round_robin", "kv_router"]},
            "prefill_load_model": {"type": "none"},
            "overlap_score_credit": 1.0,
            "prefill_load_scale": 1.0,
            "temperature": 0.0,
            "policy_config": {"choices": [None, "sticky.yaml", "two-tier.yaml"]},
        },
        rec_ctx,
    )

    assert plan.fragment.choices_by_branch["agg"] == {
        "mode": ["round_robin", "kv_router"]
    }
    (conditional,) = plan.fragment.conditional_by_branch["agg"]
    assert conditional.choices["policy_config"] == [
        None,
        "sticky.yaml",
        "two-tier.yaml",
    ]
    assert json.loads(json.dumps(plan.state)) == plan.state

    rr_spec = adapter.materialize_candidate(
        plan, {"mode": "round_robin"}, _candidate_context()
    )
    assert rr_spec.config == {
        "policy": "round_robin",
        "prefill_load_model": {"type": "none"},
    }
    assert rr_spec.runtime_hooks == ()
    assert adapter.compile_prediction(rr_spec.config, pred_ctx) == rr_spec

    base_selection = {
        "mode": "kv_router",
        "prefill_load_model_type": "none",
        "overlap_score_credit": 1.0,
        "prefill_load_scale": 1.0,
        "temperature": 0.0,
    }
    default_spec = adapter.materialize_candidate(
        plan, {**base_selection, "policy_config": None}, _candidate_context()
    )
    assert "policy_config" not in default_spec.config
    assert (
        "router_policy_config"
        not in default_spec.runtime_hooks[0].config["router_config"]
    )
    assert adapter.compile_prediction(default_spec.config, pred_ctx) == default_spec

    sticky_spec = adapter.materialize_candidate(
        plan, {**base_selection, "policy_config": "sticky.yaml"}, _candidate_context()
    )
    assert sticky_spec.config["policy_config"] == "sticky.yaml"
    assert (
        sticky_spec.runtime_hooks[0].config["router_config"]["router_policy_config"]
        == "sticky.yaml"
    )
    assert adapter.compile_prediction(sticky_spec.config, pred_ctx) == sticky_spec

    flat_choices_plan = adapter.compile_recommendation(
        {
            "policy": "kv_router",
            "policy_config": {"choices": ["a.yaml", "b.yaml"]},
        },
        rec_ctx,
    )
    assert flat_choices_plan.fragment.choices_by_branch["agg"]["policy_config"] == [
        "a.yaml",
        "b.yaml",
    ]
    explicit_none_plan = adapter.compile_recommendation(
        {"policy": "kv_router", "policy_config": None},
        rec_ctx,
    )
    assert "policy_config" not in explicit_none_plan.fragment.choices_by_branch["agg"]


@pytest.mark.parametrize(
    "bad_policy_config",
    [
        {"range": {"min": 0, "max": 1}},
        ["a.yaml", "b.yaml"],
        {"choices": []},
        {"choices": ["a.yaml", "a.yaml"]},
        {"choices": [None, None]},
        {"choices": [123]},
        123,
    ],
)
def test_recommendation_rejects_invalid_policy_config_domains(
    bad_policy_config: object,
) -> None:
    with pytest.raises(ValueError):
        create_provider().compile_recommendation(
            {"policy": "kv_router", "policy_config": bad_policy_config},
            RecommendationAdapterContext(
                engine={},
                traffic={},
                evaluation={},
                optimization={},
                sweep=_sweep_context(),
            ),
        )


def test_recommendation_conversation_affinity_and_use_kv_events_round_trip() -> None:
    adapter = create_provider()
    rec_ctx = RecommendationAdapterContext(
        engine={},
        traffic={},
        evaluation={},
        optimization={},
        sweep=_sweep_context(),
    )
    pred_ctx = PredictionAdapterContext(engine={}, traffic={}, evaluation={})

    plan = adapter.compile_recommendation(
        {
            "policy": {"choices": ["round_robin", "kv_router"]},
            "prefill_load_model": {"type": "none"},
            "overlap_score_credit": 1.0,
            "prefill_load_scale": 1.0,
            "temperature": 0.0,
            "use_kv_events": False,
            "conversation_affinity": {"mode": "sibling_group", "ttl_seconds": 600.0},
        },
        rec_ctx,
    )
    assert json.loads(json.dumps(plan.state)) == plan.state

    rr_spec = adapter.materialize_candidate(
        plan, {"mode": "round_robin"}, _candidate_context()
    )
    assert rr_spec.config == {
        "policy": "round_robin",
        "prefill_load_model": {"type": "none"},
    }
    assert rr_spec.runtime_hooks == ()

    kv_spec = adapter.materialize_candidate(
        plan,
        {
            "mode": "kv_router",
            "prefill_load_model_type": "none",
            "overlap_score_credit": 1.0,
            "prefill_load_scale": 1.0,
            "temperature": 0.0,
        },
        _candidate_context(),
    )
    assert kv_spec.config["use_kv_events"] is False
    assert kv_spec.config["conversation_affinity"] == {
        "mode": "sibling_group",
        "ttl_seconds": 600.0,
    }
    hook_cfg = kv_spec.runtime_hooks[0].config
    assert hook_cfg["router_config"]["use_kv_events"] is False
    assert hook_cfg["conversation_affinity"] == {
        "mode": "sibling_group",
        "ttl_seconds": 600.0,
    }
    assert adapter.compile_prediction(kv_spec.config, pred_ctx) == kv_spec

    with pytest.raises(ValueError, match="do not accept null"):
        adapter.compile_recommendation(
            {"policy": "kv_router", "use_kv_events": None}, rec_ctx
        )
    with pytest.raises(ValueError, match="less than or equal to 31536000"):
        adapter.compile_recommendation(
            {
                "policy": "kv_router",
                "conversation_affinity": {"ttl_seconds": 31_536_001},
            },
            rec_ctx,
        )


@pytest.mark.parametrize("policy", ["round_robin", {"choices": ["round_robin"]}])
@pytest.mark.parametrize(
    "extra",
    [
        {"policy_config": "two-tier.yaml"},
        {"policy_config": {"choices": [None, "two-tier.yaml"]}},
        {"policy_config": None},
        {"conversation_affinity": {"mode": "session"}},
        {"use_kv_events": False},
    ],
)
def test_recommendation_round_robin_rejects_kv_startup_fields(
    policy: object, extra: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match="round_robin rejects KV-router fields"):
        create_provider().compile_recommendation(
            {"policy": policy, **extra},
            RecommendationAdapterContext(
                engine={},
                traffic={},
                evaluation={},
                optimization={},
                sweep=_sweep_context(),
            ),
        )


def test_public_router_search_without_policy_supports_policy_config_and_affinity() -> (
    None
):
    adapter = create_provider()
    plan = adapter.generate_search_space(
        {
            "policy_config": {"choices": [None, "two-tier.yaml"]},
            "conversation_affinity": {"mode": "session", "ttl_seconds": 120.0},
            "use_kv_events": False,
        },
        _sweep_context(),
    )

    assert plan.state["public_schema"] is True
    (conditional,) = plan.fragment.conditional_by_branch["agg"]
    assert conditional.choices["policy_config"] == [None, "two-tier.yaml"]
    assert plan.state["use_kv_events"] is False
    assert plan.state["conversation_affinity"] == {
        "mode": "session",
        "ttl_seconds": 120.0,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("policy_config", "two-tier.yaml"),
        ("use_kv_events", False),
        ("conversation_affinity", {"mode": "session", "ttl_seconds": 120.0}),
    ],
)
def test_public_router_search_with_kv_router_policy_supports_startup_field(
    field: str, value: object
) -> None:
    adapter = create_provider()
    plan = adapter.generate_search_space(
        {"policy": "kv_router", field: value}, _sweep_context()
    )

    assert plan.state["public_schema"] is True
    choices = plan.fragment.choices_by_branch["agg"]
    assert choices["mode"] == ["kv_router"]
    selection = {name: values[0] for name, values in choices.items()}
    replay_spec = adapter.materialize_candidate(plan, selection, _candidate_context())
    assert replay_spec.config["policy"] == "kv_router"
    assert replay_spec.config[field] == value


def test_public_router_search_with_mixed_policy_supports_policy_config_choices() -> (
    None
):
    plan = create_provider().generate_search_space(
        {
            "policy": {"choices": ["round_robin", "kv_router"]},
            "policy_config": {"choices": [None, "two-tier.yaml"]},
        },
        _sweep_context(),
    )

    assert plan.state["public_schema"] is True
    assert plan.fragment.choices_by_branch["agg"]["mode"] == [
        "round_robin",
        "kv_router",
    ]
    (conditional,) = plan.fragment.conditional_by_branch["agg"]
    assert conditional.choices["policy_config"] == [None, "two-tier.yaml"]


def test_public_router_search_round_robin_rejects_startup_fields() -> None:
    with pytest.raises(ValueError, match="use_kv_events"):
        create_provider().generate_search_space(
            {"policy": "round_robin", "use_kv_events": False}, _sweep_context()
        )
