# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prediction and recommendation config owned by the Dynamo Router adapter."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Annotated, Any, Literal, TypeAlias

from aisim.config.common import Choices, NumericRange
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)

from dynamo.aisimulate.domains import (
    CHOICE_FORM,
    CHOICES,
    KNOB_FORM,
    RANGE,
    SCALAR,
    stepped_numeric_values,
)
from dynamo.common.ais_perf_model import has_relative_paths
from dynamo.common.configuration.utils import join_names
from dynamo.common.router_thresholds import (
    DEFAULT_THRESHOLDS,
    THRESHOLD_DOMAINS,
    validate_threshold,
)

MODES = frozenset({"kv_router", "round_robin"})
LOAD_MODELS = frozenset({"none", "ais"})
StrictFiniteFloat = Annotated[float, Field(strict=True, ge=0.0, allow_inf_nan=False)]
Policy = Literal["round_robin", "kv_router"]
LoadModelType = Literal["none", "ais"]

RouterKnobDomain: TypeAlias = Annotated[
    Annotated[StrictFiniteFloat, SCALAR]
    | Annotated[Choices[StrictFiniteFloat], CHOICES]
    | Annotated[NumericRange, RANGE],
    KNOB_FORM,
]
PolicyDomain: TypeAlias = Annotated[
    Annotated[Policy, SCALAR] | Annotated[Choices[Policy], CHOICES], CHOICE_FORM
]
LoadModelTypeDomain: TypeAlias = Annotated[
    Annotated[LoadModelType, SCALAR] | Annotated[Choices[LoadModelType], CHOICES],
    CHOICE_FORM,
]
ROUTER_KNOB_DEFAULTS = THRESHOLD_DOMAINS
# Knobs of the linear policy, under the names a router section took while that
# policy was the default; ``router_temperature`` is the live name of ``temperature``.
_LINEAR_POLICY_KNOBS = (
    "overlap_score_credit",
    "prefill_load_scale",
    "temperature",
    "router_temperature",
    "overlap_score_credit_decay",
    "decode_active_request_weight",
)


def _reject_linear_policy_knobs(value: Any) -> None:
    """Fail on a linear-policy knob with the names of the knobs to tune instead."""
    if not isinstance(value, Mapping):
        return
    written = [name for name in _LINEAR_POLICY_KNOBS if name in value]
    if written:
        raise ValueError(
            f"{join_names(written)} {'belongs' if len(written) == 1 else 'belong'} "
            "to the dynamo-linear-cost-fn policy; the default two-tier policy is "
            "tuned with cache_threshold, balance_abs_threshold and "
            "balance_rel_threshold"
        )


class PrefillLoadModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: LoadModelType = "none"


class PrefillLoadRecommendationModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: LoadModelTypeDomain = Field(
        default_factory=lambda: Choices[LoadModelType](choices=["none", "ais"])
    )


class ConversationAffinityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["session", "sibling_group"] = "session"
    ttl_seconds: float = Field(
        default=300.0, ge=1.0, le=31_536_000, allow_inf_nan=False
    )


# ``router.ais_perf_model`` written this way: the router reads the perf model
# of the engine it routes to.
USE_ENGINE_PERF_MODEL = {"use": "engine"}


def _check_ais_perf_model(value: Any) -> Any:
    """Check the value written at ``router.ais_perf_model``; return it as written."""
    if value is None:
        return value
    if isinstance(value, str):
        raise ValueError(
            "router.ais_perf_model must be {use: engine}, a perf model config or "
            "a list of configs, not a string"
        )
    if isinstance(value, Mapping) and value == USE_ENGINE_PERF_MODEL:
        return value
    # {use: engine} is a value of its own: the key use is wrong in a config and
    # in an entry of a list, where it would fail only once a deployment mode
    # selects that entry.
    entries = value if isinstance(value, list) else [value]
    if any(isinstance(entry, Mapping) and "use" in entry for entry in entries):
        raise ValueError(
            "router.ais_perf_model: write {use: engine} alone, or a perf model "
            "config without the key use"
        )
    # The adapter does not know the folder of the config file, so a relative
    # path has no folder to start at.
    if has_relative_paths(value):
        raise ValueError(
            "router.ais_perf_model: relative paths are not allowed here; write "
            "absolute paths"
        )
    return value


class RouterPredictionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy: Policy = "round_robin"
    prefill_load_model: PrefillLoadModel = Field(default_factory=PrefillLoadModel)
    ais_perf_model: dict[str, Any] | list[dict[str, Any]] | None = None
    cache_threshold: StrictFiniteFloat | None = None
    balance_abs_threshold: StrictFiniteFloat | None = None
    balance_rel_threshold: StrictFiniteFloat | None = None
    # --no-router-kv-events: the router indexes its own routing decisions instead.
    use_kv_events: StrictBool | None = None
    conversation_affinity: ConversationAffinityConfig | None = None
    # Router policy YAML, the file the live router takes as ``--router-policy-config``.
    # A worker-selection policy it selects replaces the default cost function.
    policy_config: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _validate_no_linear_policy_knobs(cls, value: Any) -> Any:
        _reject_linear_policy_knobs(value)
        return value

    @field_validator("ais_perf_model", mode="before")
    @classmethod
    def _validate_ais_perf_model(cls, value: Any) -> Any:
        return _check_ais_perf_model(value)

    @field_validator(
        "cache_threshold",
        "balance_abs_threshold",
        "balance_rel_threshold",
        "use_kv_events",
        mode="before",
    )
    @classmethod
    def _reject_explicit_null(cls, value: Any) -> Any:
        if value is None:
            raise ValueError("Router knobs do not accept null")
        return value

    @model_validator(mode="after")
    def _validate_policy(self) -> RouterPredictionConfig:
        if self.policy == "round_robin":
            conflicts = {
                "conversation_affinity",
                "cache_threshold",
                "policy_config",
                "balance_abs_threshold",
                "balance_rel_threshold",
                "use_kv_events",
            }.intersection(self.model_fields_set)
            if self.prefill_load_model.type != "none" or conflicts:
                raise ValueError(
                    "round_robin requires prefill_load_model.type='none' and "
                    f"rejects KV-router knobs {sorted(conflicts)}"
                )
        else:
            for name, default in DEFAULT_THRESHOLDS.items():
                value = getattr(self, name)
                if value is None:
                    setattr(self, name, default)
                else:
                    validate_threshold(name, value)
        if self.ais_perf_model is not None and self.prefill_load_model.type != "ais":
            raise ValueError(
                "router.ais_perf_model requires router.prefill_load_model.type: ais"
            )
        return self


class RouterRecommendationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy: PolicyDomain = Field(
        default_factory=lambda: Choices[Policy](choices=["round_robin", "kv_router"])
    )
    prefill_load_model: PrefillLoadRecommendationModel = Field(
        default_factory=PrefillLoadRecommendationModel
    )
    ais_perf_model: dict[str, Any] | list[dict[str, Any]] | None = None
    cache_threshold: RouterKnobDomain | None = None
    balance_abs_threshold: RouterKnobDomain | None = None
    balance_rel_threshold: RouterKnobDomain | None = None

    @field_validator("ais_perf_model", mode="before")
    @classmethod
    def _validate_ais_perf_model(cls, value: Any) -> Any:
        return _check_ais_perf_model(value)

    @field_validator(
        "cache_threshold",
        "balance_abs_threshold",
        "balance_rel_threshold",
        mode="before",
    )
    @classmethod
    def _reject_explicit_null(cls, value: Any) -> Any:
        if value is None:
            raise ValueError("Router numeric knobs do not accept null")
        return value

    @model_validator(mode="before")
    @classmethod
    def _apply_conditional_defaults(cls, value: Any) -> Any:
        _reject_linear_policy_knobs(value)
        if not isinstance(value, Mapping):
            return value
        raw_policy = value.get("policy")
        round_robin_only = raw_policy == "round_robin" or (
            isinstance(raw_policy, Mapping)
            and set(raw_policy) == {"choices"}
            and raw_policy["choices"] == ["round_robin"]
        )
        if round_robin_only:
            resolved = dict(value)
            resolved.setdefault("prefill_load_model", {"type": "none"})
            return resolved
        return value

    @model_validator(mode="after")
    def _validate_policy(self) -> RouterRecommendationConfig:
        policies = (
            set(self.policy.choices)
            if isinstance(self.policy, Choices)
            else {self.policy}
        )
        if policies == {"round_robin"}:
            conflicts = {
                "cache_threshold",
                "balance_abs_threshold",
                "balance_rel_threshold",
            }.intersection(self.model_fields_set)
            load_types = (
                set(self.prefill_load_model.type.choices)
                if isinstance(self.prefill_load_model.type, Choices)
                else {self.prefill_load_model.type}
            )
            if load_types != {"none"}:
                raise ValueError(
                    "router.policy=round_robin rejects prefill_load_model.type "
                    f"{sorted(load_types)}; only 'none' is allowed"
                )
            if conflicts:
                raise ValueError(
                    "router.policy=round_robin rejects KV-router fields "
                    f"{sorted(conflicts)}"
                )
        elif "round_robin" in policies:
            load_types = (
                set(self.prefill_load_model.type.choices)
                if isinstance(self.prefill_load_model.type, Choices)
                else {self.prefill_load_model.type}
            )
            if "none" not in load_types:
                raise ValueError(
                    "router policy domain containing round_robin requires "
                    "prefill_load_model.type to include none"
                )
        for name in THRESHOLD_DOMAINS:
            domain = getattr(self, name)
            if isinstance(domain, NumericRange):
                validate_threshold(name, domain.range.min)
                validate_threshold(name, domain.range.max)
                if (
                    name == "balance_abs_threshold"
                    and domain.range.min != domain.range.max
                    and (
                        domain.range.step is None
                        or not float(domain.range.step).is_integer()
                    )
                ):
                    raise ValueError("balance_abs_threshold requires an integer step")
            elif domain is not None:
                for value in (
                    domain.choices if isinstance(domain, Choices) else [domain]
                ):
                    validate_threshold(name, value)
        if self.ais_perf_model is not None:
            load_types = (
                set(self.prefill_load_model.type.choices)
                if isinstance(self.prefill_load_model.type, Choices)
                else {self.prefill_load_model.type}
            )
            if "ais" not in load_types:
                raise ValueError(
                    "router.ais_perf_model requires ais among the "
                    "router.prefill_load_model.type choices"
                )
        return self


# Live names a retune domain might be written with -> the public name to use.
# The thresholds have the same public and live name.
_ROUTER_LIVE_NAME_HINTS = {
    "router_mode": "policy",
    "router_prefill_load_model": "prefill_load_model.type",
}


class RouterRetuneConfig(RouterRecommendationConfig):
    """Retune uses the recommendation domains for the running default policy."""

    policy: PolicyDomain = "kv_router"

    @model_validator(mode="before")
    @classmethod
    def _reject_live_names_and_other_policies(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        for live, public in _ROUTER_LIVE_NAME_HINTS.items():
            if live in value:
                raise ValueError(
                    f"retune.router.{live} is not a public router name; "
                    f"write {public} instead"
                )
        if "ais_perf_model" in value:
            raise ValueError(
                "retune.router.ais_perf_model is not supported: a running router "
                "keeps the perf model it started with"
            )
        policy = value.get("policy", "kv_router")
        if policy != "kv_router" and policy != {"choices": ["kv_router"]}:
            raise ValueError(
                "retune.router.policy is fixed at startup and retune requires "
                f"kv_router; got {policy!r}"
            )
        return value


class RouterSearchSpace(BaseModel):
    """Normalized legacy Sweeper provider input."""

    model_config = ConfigDict(extra="forbid")

    mode: list[str] = Field(default_factory=lambda: ["kv_router", "round_robin"])
    cache_threshold: list[float] = Field(
        default_factory=lambda: list(THRESHOLD_DOMAINS["cache_threshold"])
    )
    balance_abs_threshold: list[float] = Field(
        default_factory=lambda: list(THRESHOLD_DOMAINS["balance_abs_threshold"])
    )
    balance_rel_threshold: list[float] = Field(
        default_factory=lambda: list(THRESHOLD_DOMAINS["balance_rel_threshold"])
    )
    prefill_load_model_type: list[str] = Field(default_factory=lambda: ["none"])
    active_decode_blocks_threshold: int | None = None
    active_prefill_tokens_threshold: int | None = None
    active_prefill_tokens_threshold_frac: float | None = None
    no_admission_control: bool = False
    public_schema: bool = False

    @model_validator(mode="before")
    @classmethod
    def _normalize_public_schema(cls, value: Any) -> Any:
        _reject_linear_policy_knobs(value)
        if not isinstance(value, Mapping) or "policy" not in value:
            return value
        public = dict(value)
        normalized = {
            "public_schema": True,
            "mode": domain_choices(public.pop("policy"), ["kv_router", "round_robin"]),
            **{
                key: domain_choices(public.pop(key, None), list(values))
                for key, values in THRESHOLD_DOMAINS.items()
            },
        }
        load_model = public.pop("prefill_load_model", None)
        raw_type = load_model.get("type") if isinstance(load_model, Mapping) else None
        normalized["prefill_load_model_type"] = domain_choices(
            raw_type, ["none", "ais"]
        )
        normalized.update(public)
        return normalized

    @model_validator(mode="after")
    def _validate_choices(self) -> RouterSearchSpace:
        string_domains: tuple[
            tuple[str, list[str], frozenset[str]],
            ...,
        ] = (
            ("mode", self.mode, MODES),
            ("prefill_load_model_type", self.prefill_load_model_type, LOAD_MODELS),
        )
        for name, string_values, allowed in string_domains:
            if not string_values:
                raise ValueError(f"{name} must list at least one choice")
            string_invalid = [value for value in string_values if value not in allowed]
            if string_invalid:
                raise ValueError(
                    f"{name} has invalid choices {string_invalid}; "
                    f"allowed: {sorted(allowed)}"
                )
        for name in THRESHOLD_DOMAINS:
            values = getattr(self, name)
            if not values:
                raise ValueError(f"{name} must list at least one choice")
            for value in values:
                if not math.isfinite(value):
                    raise ValueError(f"{name} must be finite")
                validate_threshold(name, value)
        if "kv_router" not in self.mode:
            return self
        admission_pins = {
            "active_decode_blocks_threshold": self.active_decode_blocks_threshold,
            "active_prefill_tokens_threshold": self.active_prefill_tokens_threshold,
            "active_prefill_tokens_threshold_frac": self.active_prefill_tokens_threshold_frac,
        }
        enabled = [name for name, value in admission_pins.items() if value is not None]
        if self.no_admission_control:
            enabled.append("no_admission_control")
        if enabled:
            raise ValueError(
                "Router admission-control knobs are not supported by the Dynamo "
                "replay API; remove " + ", ".join(enabled)
            )
        return self


def domain_choices(value: Any, default: list[Any]) -> list[Any]:
    if value is None:
        return list(default)
    if isinstance(value, Mapping) and set(value) == {"choices"}:
        choices = value["choices"]
        if not isinstance(choices, list) or not choices:
            raise ValueError("Router choices must be a nonempty list")
        if len({repr(choice) for choice in choices}) != len(choices):
            raise ValueError("Router choices must contain unique values")
        return list(choices)
    if isinstance(value, Mapping) and set(value) == {"range"}:
        raw = value["range"]
        if not isinstance(raw, Mapping):
            raise ValueError("Router range must be a mapping")
        unknown = set(raw) - {"min", "max", "step", "scale"}
        if unknown:
            raise ValueError(f"Router range has unknown fields {sorted(unknown)}")
        if "min" not in raw or "max" not in raw:
            raise ValueError("Router range requires min and max")
        minimum, maximum = raw["min"], raw["max"]
        if (
            isinstance(minimum, bool)
            or isinstance(maximum, bool)
            or not isinstance(minimum, (int, float))
            or not isinstance(maximum, (int, float))
            or not math.isfinite(float(minimum))
            or not math.isfinite(float(maximum))
            or minimum > maximum
        ):
            raise ValueError("Router range requires finite numeric min <= max")
        step = raw.get("step")
        if (
            step is None
            or isinstance(step, bool)
            or not isinstance(step, (int, float))
            or step <= 0
            or raw.get("scale", "linear") != "linear"
        ):
            raise ValueError("Router numeric ranges require a stepped linear range")
        return stepped_numeric_values(minimum, maximum, step)
    if isinstance(value, Mapping):
        raise ValueError("Router domains must contain exactly choices or range")
    return [value]
