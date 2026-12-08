# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamo Router implementation of the Sweeper sweep-configuration-provider ABI."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy

from aisim.config.common import Choices
from aisim.config_adapter import PredictionAdapterContext, RecommendationAdapterContext
from aisim.sweeper.provider import (
    AdapterReplaySpec,
    AdapterSearchPlan,
    CandidateContext,
    ConditionalSearchSpace,
    InfeasibleCandidate,
    JSONValue,
    RuntimeHookSpec,
    SearchSpaceFragment,
    SweepContext,
)

from dynamo.aisimulate.domains import ContinuousDomain, expand_domain
from dynamo.common.ais_perf_model import router_perf_config

from .config import (
    ROUTER_KNOB_DEFAULTS,
    ROUTER_PUBLIC_TO_LIVE,
    USE_ENGINE_PERF_MODEL,
    RouterPredictionConfig,
    RouterRecommendationConfig,
    RouterSearchSpace,
)

_PROVIDER_API_VERSION = 1
_ROUTER_HOOK_API_VERSION = 1
# KV-router knob values a prediction materializes when the config omits them;
# ``RouterPredictionConfig`` fills the same values for ``policy: kv_router``.
_PREDICTION_DEFAULTS: dict[str, float] = {
    "overlap_score_credit": 1.0,
    "prefill_load_scale": 1.0,
    "temperature": 0.0,
}
_HOOK = RuntimeHookSpec(
    provider="dynamo.router",
    kind="placement_policy",
    api_version=_ROUTER_HOOK_API_VERSION,
)


def _deployment_modes(
    core_search_space: Mapping[str, JSONValue],
) -> list[str]:
    raw_modes = core_search_space.get("deployment_mode", ["agg", "disagg"])
    if not isinstance(raw_modes, list):
        raise TypeError("core deployment_mode must be a list")
    return [str(mode) for mode in raw_modes]


def _has_explicit_load_model_type(public: RouterRecommendationConfig) -> bool:
    """Return whether the section writes ``prefill_load_model.type``."""
    return (
        "prefill_load_model" in public.model_fields_set
        and "type" in public.prefill_load_model.model_fields_set
    )


def _float_selection(selection: Mapping[str, JSONValue], name: str) -> float:
    value = selection[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Router {name} selection must be numeric")
    return float(value)


def _engine_perf_config(context: CandidateContext) -> dict[str, JSONValue] | None:
    """Return the AIS perf model config of the engine a candidate's router reads.

    That is the prefill engine of a disaggregated candidate and the aggregated
    engine otherwise. The result is ``None`` when it has no AIS perf model.
    """
    sample = context.sample
    role = "prefill" if str(sample["deployment_mode"]) == "disagg" else "agg"
    resolved = sample.get("forward_pass_estimators", {})
    config = (
        resolved.get(role, {}).get("config") if isinstance(resolved, Mapping) else None
    )
    if isinstance(config, Mapping):
        return deepcopy(dict(config))
    # Custom AIC timing is deliberately absent from the resolver's estimator map.
    timing = sample.get(f"{role}_timing_model")
    if isinstance(timing, Mapping) and timing.get("provider") in ("aic", "ais"):
        config = timing.get("config")
        if isinstance(config, Mapping):
            capacity_fields = {
                "gpu_memory_utilization",
                "mem_fraction_static",
                "free_gpu_memory_fraction",
                "cuda_graph_reserved_bytes",
            }
            return deepcopy(
                {
                    key: value
                    for key, value in config.items()
                    if key not in capacity_fields
                }
            )
    return None


class DynamoRouterSweepConfigProvider:
    """Router search-space preparation and replay-spec materialization."""

    name = "dynamo.router"
    section = "router"
    config_adapter_api_version = 3
    # Keep the implemented provider ABI independent from the installed consumer.
    api_version = _PROVIDER_API_VERSION

    def compile_prediction(
        self,
        config: Mapping[str, JSONValue],
        context: PredictionAdapterContext,
    ) -> AdapterReplaySpec:
        public = RouterPredictionConfig.model_validate(config)
        concrete = public.model_dump(mode="json", exclude_none=True)
        if public.policy == "round_robin":
            return AdapterReplaySpec(config=concrete)
        router_config: dict[str, JSONValue] = {}
        for name, default in _PREDICTION_DEFAULTS.items():
            value = getattr(public, name)
            router_config[ROUTER_PUBLIC_TO_LIVE[name]] = (
                value if value is not None else default
            )
        router_config["router_prefill_load_model"] = public.prefill_load_model.type
        if public.use_kv_events is not None:
            router_config["use_kv_events"] = public.use_kv_events
        if public.policy_config is not None:
            router_config["router_policy_config"] = public.policy_config
        written = public.ais_perf_model
        perf_config: dict[str, JSONValue]
        if public.prefill_load_model.type != "ais":
            perf_config = {"ais_perf_config": None}
        elif written is None or written == USE_ENGINE_PERF_MODEL:
            # {use: engine}, which is also the default: the replay runner
            # fills the config from the engine it builds.
            perf_config = {"ais_perf_config": None, "ais_perf_config_from_engine": True}
        else:
            worker_type = (
                "prefill"
                if str(context.engine.get("mode", "aggregated")) == "disaggregated"
                else "aggregated"
            )
            perf_config = {"ais_perf_config": router_perf_config(written, worker_type)}
        return AdapterReplaySpec(
            config=concrete,
            runtime_hooks=(
                RuntimeHookSpec(
                    provider=_HOOK.provider,
                    kind=_HOOK.kind,
                    api_version=_HOOK.api_version,
                    config={
                        "router_mode": public.policy,
                        "router_config": router_config,
                        **(
                            {"conversation_affinity": concrete["conversation_affinity"]}
                            if public.conversation_affinity is not None
                            else {}
                        ),
                        **perf_config,
                    },
                ),
            ),
        )

    def compile_recommendation(
        self,
        config: Mapping[str, JSONValue],
        context: RecommendationAdapterContext,
    ) -> AdapterSearchPlan:
        return self._compile_public_search(
            RouterRecommendationConfig.model_validate(config), context.sweep
        )

    def _compile_public_search(
        self,
        public: RouterRecommendationConfig,
        context: SweepContext,
    ) -> AdapterSearchPlan:
        policies = (
            list(public.policy.choices)
            if isinstance(public.policy, Choices)
            else [public.policy]
        )
        load_model = public.prefill_load_model.type
        load_models = (
            list(load_model.choices)
            if isinstance(load_model, Choices)
            else [load_model]
        )
        modes = _deployment_modes(context.core_search_space)
        written = public.ais_perf_model
        if policies == ["round_robin"]:
            fragment = SearchSpaceFragment(
                choices_by_branch={mode: {"mode": ["round_robin"]} for mode in modes}
            )
            return AdapterSearchPlan(
                fragment=fragment,
                state={
                    "public_schema": True,
                    "ais_perf_model": deepcopy(written),
                },
            )
        # A section that does not write the load model type searches ais as a
        # default choice: a candidate whose engine has no AIS perf model is
        # then left out. Without the key the router reads the perf model of
        # the engine, as with {use: engine}.
        by_default = written is None and not _has_explicit_load_model_type(public)
        if written is None:
            written = USE_ENGINE_PERF_MODEL
        # A written value is read here, once per searched worker type, and
        # the plan keeps what was read: its candidates stay the same when a
        # file the value names changes later.
        perf_configs: dict[str, JSONValue] = {}
        if written is not None and written != USE_ENGINE_PERF_MODEL:
            # A value this read rejects or a searched mode without an entry is
            # an error before the search: otherwise each candidate of that mode
            # that reads the value fails on its own, and the recommendation
            # silently comes from the other candidates or the search ends
            # without a candidate. A value that only the perf model rejects
            # still fails each candidate that reads it.
            for mode in modes:
                worker_type = "prefill" if mode == "disagg" else "aggregated"
                perf_configs[worker_type] = router_perf_config(written, worker_type)
        perf_model_state: dict[str, JSONValue] = {
            "ais_perf_model": deepcopy(written),
            "ais_perf_model_by_default": by_default,
            "ais_perf_configs": perf_configs,
        }

        # One expansion for both KV-router plan shapes: finite domains become
        # choices, continuous ones go to the sampler's float ranges.
        expanded: dict[str, list[JSONValue]] = {}
        ranges: dict[str, tuple[float, float]] = {}
        log_ranges: list[str] = []
        for name, defaults in ROUTER_KNOB_DEFAULTS.items():
            domain = expand_domain(getattr(public, name), defaults)
            if isinstance(domain, ContinuousDomain):
                ranges[name] = (domain.minimum, domain.maximum)
                if domain.log:
                    log_ranges.append(name)
            else:
                expanded[name] = domain

        if set(policies) == {"round_robin", "kv_router"}:
            conditional = ConditionalSearchSpace(
                selector="mode",
                values=["kv_router"],
                choices={
                    "prefill_load_model_type": list(load_models),
                    **{name: list(values) for name, values in expanded.items()},
                },
                float_ranges=deepcopy(ranges),
                log_float_ranges=list(log_ranges),
            )
            fragment = SearchSpaceFragment(
                choices_by_branch={mode: {"mode": list(policies)} for mode in modes},
                conditional_by_branch={mode: [deepcopy(conditional)] for mode in modes},
            )
            return AdapterSearchPlan(
                fragment=fragment,
                state={
                    "public_schema": True,
                    "conditional_public": True,
                    **perf_model_state,
                },
                potential_runtime_hooks=(_HOOK,),
            )

        choices: dict[str, list[JSONValue]] = {
            "mode": ["kv_router"],
            "prefill_load_model_type": list(load_models),
            **expanded,
        }
        return AdapterSearchPlan(
            fragment=SearchSpaceFragment(
                choices_by_branch={mode: deepcopy(choices) for mode in modes},
                float_ranges_by_branch={mode: deepcopy(ranges) for mode in modes},
                log_float_ranges_by_branch={mode: list(log_ranges) for mode in modes},
            ),
            state={
                "public_schema": True,
                **perf_model_state,
            },
            potential_runtime_hooks=(_HOOK,),
        )

    def materialize_candidate(
        self,
        plan: AdapterSearchPlan,
        selection: Mapping[str, JSONValue],
        context: CandidateContext,
    ) -> AdapterReplaySpec:
        return self.materialize_replay(plan, selection, context)

    def generate_search_space(
        self,
        search_spec: Mapping[str, JSONValue],
        context: SweepContext,
    ) -> AdapterSearchPlan:
        if "policy" not in search_spec and "prefill_load_model" in search_spec:
            # Without policy this is a recommendation spec: both policies, with
            # the load model and knobs searched only under kv_router.
            return self._compile_public_search(
                RouterRecommendationConfig.model_validate(search_spec), context
            )
        public_schema = "policy" in search_spec or "prefill_load_model" in search_spec
        space = RouterSearchSpace.model_validate(search_spec)
        choices: dict[str, list[JSONValue]] = {"mode": list(space.mode)}
        kv_router_possible = "kv_router" in space.mode
        if kv_router_possible:
            choices.update(
                overlap_score_credit=list(space.overlap_score_credit),
                prefill_load_scale=list(space.prefill_load_scale),
                temperature=list(space.temperature),
                prefill_load_model_type=list(space.prefill_load_model_type),
            )
        fragment = SearchSpaceFragment(
            choices_by_branch={
                mode: deepcopy(choices)
                for mode in _deployment_modes(context.core_search_space)
            }
        )
        load_model = search_spec.get("prefill_load_model")
        return AdapterSearchPlan(
            fragment=fragment,
            state={
                "search_space": space.model_dump(mode="json"),
                "public_schema": public_schema,
                # As in a recommendation section: ais is a default choice only
                # when the section does not write the load model type.
                "ais_perf_model_by_default": not (
                    isinstance(load_model, Mapping)
                    and load_model.get("type") is not None
                ),
            },
            potential_runtime_hooks=(_HOOK,) if kv_router_possible else (),
        )

    def materialize_replay(
        self,
        plan: AdapterSearchPlan,
        selection: Mapping[str, JSONValue],
        context: CandidateContext,
    ) -> AdapterReplaySpec:
        if not isinstance(plan.state, dict):
            raise TypeError("Router adapter search plan state must be a mapping")
        raw_space = plan.state.get("search_space")
        if raw_space is not None:
            if not isinstance(raw_space, dict):
                raise TypeError("Router adapter search-space state must be a mapping")
            RouterSearchSpace.model_validate(raw_space)
        public_schema = plan.state.get("public_schema") is True

        configuration = selection.get("configuration")
        if isinstance(configuration, Mapping):
            selection = {**selection, **configuration}

        mode = str(selection["mode"])
        if mode == "round_robin":
            load_model = str(selection.get("prefill_load_model_type", "none"))
            if load_model != "none":
                raise ValueError("round_robin requires prefill_load_model.type='none'")
            return AdapterReplaySpec(
                config=(
                    {
                        "policy": mode,
                        "prefill_load_model": {"type": "none"},
                    }
                    if public_schema
                    else {"mode": mode}
                )
            )
        if mode != "kv_router":
            raise ValueError(f"unsupported Router mode {mode!r}")

        router_config: dict[str, JSONValue] = {
            live: _float_selection(selection, public)
            for public, live in ROUTER_PUBLIC_TO_LIVE.items()
        }
        load_model = str(selection.get("prefill_load_model_type", "none"))
        if public_schema:
            router_config["router_prefill_load_model"] = load_model
        concrete_config: dict[str, JSONValue]
        if public_schema:
            concrete_config = {
                "policy": mode,
                "prefill_load_model": {"type": load_model},
                **{
                    public: router_config[live]
                    for public, live in ROUTER_PUBLIC_TO_LIVE.items()
                },
            }
        else:
            concrete_config = {"mode": mode, **router_config}
        ais_perf_config: dict[str, JSONValue] | None = None
        if public_schema and load_model == "ais":
            # A plan made by generate_search_space has no place for the key:
            # ais is one of its default choices, read from the engine.
            written = plan.state.get("ais_perf_model", USE_ENGINE_PERF_MODEL)
            concrete_config["ais_perf_model"] = deepcopy(written)
            worker_type = (
                "prefill"
                if str(context.sample["deployment_mode"]) == "disagg"
                else "aggregated"
            )
            if written == USE_ENGINE_PERF_MODEL:
                ais_perf_config = _engine_perf_config(context)
                if ais_perf_config is None:
                    if plan.state.get("ais_perf_model_by_default", True):
                        # The section did not ask for the ais load model, so
                        # the search goes on without this candidate.
                        raise InfeasibleCandidate(
                            "router.prefill_load_model.type: ais needs an AIS "
                            f"perf model on the {worker_type} engine; it has none"
                        )
                    raise ValueError(
                        "router.ais_perf_model: {use: engine}, the default, needs "
                        f"an AIS perf model on the {worker_type} engine; it has none"
                    )
            else:
                ais_perf_config = deepcopy(plan.state["ais_perf_configs"][worker_type])
        hook_config: dict[str, JSONValue] = {
            "router_mode": mode,
            "router_config": router_config,
        }
        if public_schema:
            hook_config["ais_perf_config"] = ais_perf_config
        hook = RuntimeHookSpec(
            provider=_HOOK.provider,
            kind=_HOOK.kind,
            api_version=_HOOK.api_version,
            config=hook_config,
        )
        return AdapterReplaySpec(
            config=concrete_config,
            runtime_hooks=(hook,),
        )


def create_provider() -> DynamoRouterSweepConfigProvider:
    """Create the entry-point registered Router sweep configuration provider."""

    return DynamoRouterSweepConfigProvider()
