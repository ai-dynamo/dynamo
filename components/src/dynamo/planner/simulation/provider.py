# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamo Planner implementation of the Sweeper sweep-configuration-provider ABI."""

from __future__ import annotations

import itertools
import math
import os
import warnings
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from enum import Enum
from typing import Any, cast

from aisim.config.common import Choices, IntegerRange, NumericRange
from aisim.config_adapter import PredictionAdapterContext, RecommendationAdapterContext
from aisim.sweeper.provider import (
    AdapterReplaySpec,
    AdapterSearchPlan,
    CandidateContext,
    InfeasibleCandidate,
    JSONValue,
    RuntimeHookSpec,
    SearchSpaceFragment,
    SweepContext,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)
from tqdm import tqdm  # type: ignore[import-untyped]

from dynamo.aisimulate.domains import stepped_numeric_values
from dynamo.planner.config.defaults import SLAPlannerDefaults
from dynamo.planner.config.planner_config import (
    AIS_PERF_MODEL_FROM_ENGINE,
    PlannerConfig,
)

from .config import (
    PLANNER_PASSTHROUGH,
    PLANNER_PUBLIC_TO_CONFIG,
    FleetPolicyMapping,
    PlannerRecommendationConfig,
    Policy,
    inner_planner_config,
    validate_preset_mapping,
)
from .load_predictor import (
    LOAD_PREDICTOR_PRESETS,
    complete_predictor_preset,
    predictor_fields,
    sweep_load_predictor,
)
from .presets import (
    FLEET_POLICIES,
    FPM_SAMPLING,
    LOAD_SENSITIVITY,
    SCALING_POLICIES,
    fleet_policy,
    fpm_fields,
    load_sensitivity_fields,
    scaling_fields,
)

_SCALING_KEYS = frozenset(
    {
        "enable_throughput_scaling",
        "enable_load_scaling",
        "throughput_adjustment_interval_seconds",
        "load_adjustment_interval_seconds",
    }
)
_FPM_KEYS = frozenset({"max_num_fpm_samples", "fpm_sample_bucket_size"})
_LOAD_KEYS = frozenset({"load_scaling_down_sensitivity", "load_min_observations"})
_PREDICTOR_KEYS = frozenset(
    {
        "load_predictor",
        "load_predictor_log1p",
        "prophet_window_size",
        "kalman_q_level",
        "kalman_q_trend",
        "kalman_r",
        "kalman_min_points",
    }
)
_PROVIDER_API_VERSION = 1
_PLANNER_HOOK_API_VERSION = 1
# Accepted by ``aisimulate predict`` only. ``retune`` is an opaque mapping that
# ``PlannerConfig`` validates; ``advisory`` replays with the deployment held
# fixed and records the recommendations. A recommendation sweep has no use for
# any of them.
_RETUNE = "retune"
_WARMUP_TRACE = "load_predictor_warmup_trace"
_ADVISORY = "advisory"
_PREDICTION_ONLY_FIELDS = (_WARMUP_TRACE, _RETUNE, _ADVISORY)
# Alone in the planner section: a live retune sweep's candidates
# (``RetuneSweepSpec``). Each candidate replays the live Planner's
# configuration with one point's fields applied. ``aisimulate recommend``
# searches its points; each candidate's concrete config is the section with
# its one point, which ``aisimulate predict`` replays as that candidate.
RETUNE_SWEEP = "retune_sweep"
RETUNE_POINT = "retune_point"


_HOOK = RuntimeHookSpec(
    provider="dynamo.planner",
    kind="scaling_policy",
    api_version=_PLANNER_HOOK_API_VERSION,
)


def _default_scaling_policies() -> list[str | dict[str, Any]]:
    return list(SCALING_POLICIES)


def _default_fpm_sampling() -> list[str | dict[str, Any]]:
    return list(FPM_SAMPLING)


def _default_load_sensitivity() -> list[str | dict[str, Any]]:
    return list(LOAD_SENSITIVITY)


def _default_load_predictors() -> list[str | dict[str, Any]]:
    return list(LOAD_PREDICTOR_PRESETS)


def _public_values(value: Any, defaults: list[Any]) -> list[Any]:
    if value is None:
        return list(defaults)
    if isinstance(value, Mapping) and set(value) == {"choices"}:
        choices = value["choices"]
        if not isinstance(choices, list) or not choices:
            raise ValueError("Planner choices must be a nonempty list")
        if len({repr(choice) for choice in choices}) != len(choices):
            raise ValueError("Planner choices must contain unique values")
        return list(choices)
    if isinstance(value, Mapping) and set(value) == {"range"}:
        raw = value["range"]
        if not isinstance(raw, Mapping):
            raise ValueError("Planner range must be a mapping")
        unknown = set(raw) - {"min", "max", "step", "scale"}
        if unknown:
            raise ValueError(f"Planner range has unknown fields {sorted(unknown)}")
        if "min" not in raw or "max" not in raw:
            raise ValueError("Planner range requires min and max")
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
            raise ValueError("Planner range requires finite numeric min <= max")
        step = raw.get("step")
        if raw.get("scale", "linear") == "log":
            if isinstance(minimum, int) and isinstance(maximum, int):
                return list(range(minimum, maximum + 1))
            return [minimum, maximum]
        if (
            step is None
            or isinstance(step, bool)
            or not isinstance(step, (int, float))
            or step <= 0
        ):
            raise ValueError("Planner independent numeric ranges require step")
        if all(isinstance(bound, int) for bound in (minimum, maximum, step)):
            return list(range(minimum, maximum + 1, step))
        # In Decimal, so float drift cannot drop the endpoint (0.0..0.3 step
        # 0.1 ends at 0.3); every value is a float.
        return stepped_numeric_values(minimum, maximum, step)
    if isinstance(value, Mapping):
        raise ValueError("Planner domains must contain exactly choices or range")
    return [value]


def _independent_preset_mappings(
    group: str,
    control: Mapping[str, Any],
    planner: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Expand ``preset: false`` of one group into every knob combination.

    Each knob uses its domain in ``planner`` (``type`` in ``control`` for the
    predictor family), or the group's default domain when omitted.
    """
    names, dimensions = independent_preset_dimensions(group, control, planner)
    mappings = [
        dict(zip(names, combination, strict=True))
        for combination in itertools.product(*dimensions)
    ]
    if group == "fpm_sampling":
        mappings = [
            mapping
            for mapping in mappings
            if math.isqrt(mapping["fpm_sample_bucket_size"]) ** 2
            == mapping["fpm_sample_bucket_size"]
        ]
    return mappings


def independent_preset_dimensions(
    group: str,
    control: Mapping[str, Any],
    planner: Mapping[str, Any],
) -> tuple[list[str], list[list[Any]]]:
    """The knob names and value lists whose product ``preset: false`` expands.

    Lets a caller bound the number of combinations before building them.
    Arguments as for ``_independent_preset_mappings``.
    """
    specifications: dict[str, tuple[dict[str, Any], list[Any]]] = {
        "scaling_policy": (
            {
                "enable_throughput_scaling": planner.get("enable_throughput_scaling"),
                "enable_load_scaling": planner.get("enable_load_scaling"),
                "throughput_adjustment_interval_seconds": planner.get(
                    "throughput_adjustment_interval_seconds"
                ),
                "load_adjustment_interval_seconds": planner.get(
                    "load_adjustment_interval_seconds"
                ),
            },
            [[False, True], [False, True], [180, 600], [5, 10]],
        ),
        "fpm_sampling": (
            {
                "max_num_fpm_samples": planner.get("max_num_fpm_samples"),
                "fpm_sample_bucket_size": planner.get("fpm_sample_bucket_size"),
            },
            [[32, 64, 128], [4, 16, 64]],
        ),
        "load_sensitivity": (
            {
                "load_scaling_down_sensitivity": planner.get(
                    "load_scaling_down_sensitivity"
                ),
                "load_min_observations": planner.get("load_min_observations"),
            },
            [[70, 80, 90], [3, 5, 8]],
        ),
        "load_predictor": (
            {
                "load_predictor": control.get("type"),
                "load_predictor_log1p": planner.get("load_predictor_log1p"),
                "prophet_window_size": planner.get("prophet_window_size"),
                "kalman_q_level": planner.get("kalman_q_level"),
                "kalman_q_trend": planner.get("kalman_q_trend"),
                "kalman_r": planner.get("kalman_r"),
                "kalman_min_points": planner.get("kalman_min_points"),
            },
            [
                ["constant", "arima", "prophet", "kalman"],
                [False, True],
                [20, 50],
                [1.0, 10.0],
                [0.1, 1.0],
                [5.0, 10.0],
                [3, 5],
            ],
        ),
    }
    values, defaults = specifications[group]
    names = list(values)
    dimensions = [
        _public_values(values[name], defaults[index])
        for index, name in enumerate(names)
    ]
    return names, dimensions


def _validate_preset_entries(
    name: str,
    values: list[str | dict[str, Any]],
    presets: frozenset[str],
    allowed_keys: frozenset[str],
    required_keys: frozenset[str],
) -> None:
    if not values:
        raise ValueError(f"{name}.preset must list at least one choice")
    for value in values:
        if isinstance(value, str):
            if value not in presets:
                raise ValueError(
                    f"{name}.preset has invalid choice {value!r}; "
                    f"allowed: {sorted(presets)}"
                )
            continue
        unknown = set(value) - allowed_keys
        missing = required_keys - set(value)
        if unknown:
            raise ValueError(
                f"{name}.preset mapping has unknown keys {sorted(unknown)}; "
                f"allowed: {sorted(allowed_keys)}"
            )
        if missing:
            raise ValueError(
                f"{name}.preset mapping is missing required keys {sorted(missing)}"
            )


class ScalingPolicySearch(BaseModel):
    """Preset choices that cover every scaling-policy knob."""

    model_config = ConfigDict(extra="forbid")

    preset: list[str | dict[str, Any]] = Field(
        default_factory=_default_scaling_policies
    )

    @model_validator(mode="after")
    def _validate_preset(self) -> ScalingPolicySearch:
        loops = []
        for entry in self.preset:
            if isinstance(entry, dict) and fleet_policy(entry) is not None:
                validate_preset_mapping(FleetPolicyMapping, "scaling_policy", entry)
            else:
                loops.append(entry)
        if loops or not self.preset:
            _validate_preset_entries(
                "scaling_policy",
                loops,
                frozenset(SCALING_POLICIES),
                _SCALING_KEYS,
                _SCALING_KEYS,
            )
        return self


class FpmSamplingSearch(BaseModel):
    """Preset choices that cover every FPM-sampling knob."""

    model_config = ConfigDict(extra="forbid")

    preset: list[str | dict[str, Any]] = Field(default_factory=_default_fpm_sampling)

    @model_validator(mode="after")
    def _validate_preset(self) -> FpmSamplingSearch:
        _validate_preset_entries(
            "fpm_sampling",
            self.preset,
            frozenset(FPM_SAMPLING),
            _FPM_KEYS,
            _FPM_KEYS,
        )
        return self


class LoadSensitivitySearch(BaseModel):
    """Preset choices that cover every load-sensitivity knob."""

    model_config = ConfigDict(extra="forbid")

    preset: list[str | dict[str, Any]] = Field(
        default_factory=_default_load_sensitivity
    )

    @model_validator(mode="after")
    def _validate_preset(self) -> LoadSensitivitySearch:
        _validate_preset_entries(
            "load_sensitivity",
            self.preset,
            frozenset(LOAD_SENSITIVITY),
            _LOAD_KEYS,
            _LOAD_KEYS,
        )
        return self


class LoadPredictorSearch(BaseModel):
    """Preset choices that cover every load-predictor knob."""

    model_config = ConfigDict(extra="forbid")

    preset: list[str | dict[str, Any]] = Field(default_factory=_default_load_predictors)

    @field_validator("preset", mode="after")
    @classmethod
    def _complete_custom_presets(
        cls, values: list[str | dict[str, Any]]
    ) -> list[str | dict[str, Any]]:
        del cls
        completed: list[str | dict[str, Any]] = []
        for value in values:
            if isinstance(value, str):
                completed.append(value)
                continue
            unknown = set(value) - _PREDICTOR_KEYS
            if unknown:
                raise ValueError(
                    "load_predictor.preset mapping has unknown keys "
                    f"{sorted(unknown)}; allowed: {sorted(_PREDICTOR_KEYS)}"
                )
            if "load_predictor" not in value:
                raise ValueError(
                    "load_predictor.preset mapping is missing required key "
                    "'load_predictor'"
                )
            completed.append(complete_predictor_preset(value))
        return completed

    @model_validator(mode="after")
    def _validate_preset(self) -> LoadPredictorSearch:
        _validate_preset_entries(
            "load_predictor",
            self.preset,
            frozenset(LOAD_PREDICTOR_PRESETS),
            _PREDICTOR_KEYS,
            _PREDICTOR_KEYS,
        )
        return self


class RetuneSweepSpec(BaseModel):
    """``planner.retune_sweep``: the candidates of a live retune sweep.

    ``base`` is the live Planner configuration (only
    ``PLANNER_RETUNE_SWEEP_BASE_FIELDS``), ``points`` the Planner fields each
    candidate sets (the searchable runtime fields), and ``warmup`` the
    recorded history before the window, keyed by throughput interval in
    seconds, as ``TrafficObservation`` rows in field order: the load
    predictor warmup of a candidate that scales on throughput at that
    interval.
    """

    model_config = ConfigDict(extra="forbid")

    base: dict[str, Any]
    points: list[dict[str, Any]] = Field(min_length=1)
    warmup: dict[str, list[list[float | None]]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_fields(self) -> RetuneSweepSpec:
        from dynamo.planner.reconfiguration import (
            PREDICTOR_FIELDS,
            SCALING_POLICY_FIELDS,
        )

        from .config import (
            PLANNER_RETUNE_KNOBS,
            PLANNER_RETUNE_SWEEP_BASE_FIELDS,
            PLANNER_RETUNE_SWEEP_SCHEDULING_FIELDS,
        )

        extra = sorted(set(self.base) - PLANNER_RETUNE_SWEEP_BASE_FIELDS)
        if extra:
            raise ValueError(f"retune_sweep.base cannot set {extra}")
        scheduling = self.base.get("scheduling", {})
        if not isinstance(scheduling, dict) or set(scheduling) - (
            PLANNER_RETUNE_SWEEP_SCHEDULING_FIELDS
        ):
            raise ValueError(
                "retune_sweep.base.scheduling may set only "
                f"{sorted(PLANNER_RETUNE_SWEEP_SCHEDULING_FIELDS)}"
            )
        searchable = (
            set(PLANNER_RETUNE_KNOBS.values())
            | {"load_scaling_down_sensitivity"}
            | PREDICTOR_FIELDS
            | SCALING_POLICY_FIELDS
        )
        for point in self.points:
            unknown = sorted(set(point) - searchable)
            if unknown:
                raise ValueError(f"retune_sweep point {point} sets {unknown}")
        for interval, rows in self.warmup.items():
            if not interval.isdigit() or int(interval) < 1:
                raise ValueError(
                    f"retune_sweep.warmup keys are intervals in seconds, got {interval!r}"
                )
            if any(len(row) != len(_OBSERVATION_FIELDS) for row in rows):
                raise ValueError(
                    f"retune_sweep.warmup rows have {len(_OBSERVATION_FIELDS)} "
                    f"values ({', '.join(_OBSERVATION_FIELDS)})"
                )
        return self


_OBSERVATION_FIELDS = (
    "duration_s",
    "num_req",
    "isl",
    "osl",
    "kv_hit_rate",
    "accept_length",
)


def _retune_sweep_planner_config(
    spec: RetuneSweepSpec,
    point: Mapping[str, JSONValue],
    sample: Mapping[str, JSONValue] | None,
) -> dict[str, JSONValue]:
    """The inner planner configuration of one retune sweep candidate.

    ``base`` with ``point`` applied, retune off, not advisory (a candidate is
    scored on the replicas it would drive), without reports or listeners,
    and with the GPUs per worker of the candidate's pinned engine
    (``sample``), validated as a whole. Only the fields it sets are
    serialized, never environment-derived connection settings.
    """

    payload: dict[str, Any] = inner_planner_config(spec.base, point)
    if sample is not None:
        mode = str(sample["deployment_mode"])
        if mode == "disagg":
            payload["prefill_engine_num_gpu"] = _int_value(
                sample, "prefill_tp"
            ) * _int_value(sample, "prefill_attention_dp")
            payload["decode_engine_num_gpu"] = _int_value(
                sample, "decode_tp"
            ) * _int_value(sample, "decode_attention_dp")
        else:
            payload["decode_engine_num_gpu"] = _int_value(sample, "tp") * _int_value(
                sample, "attention_dp"
            )
    resolved = PlannerConfig.model_validate(
        {
            **payload,
            "metric_pulling_prometheus_endpoint": "",
            "metric_pulling_prometheus_token": None,
            "metric_pulling_prometheus_token_file": None,
            "metric_pulling_prometheus_ssl_verify": False,
            "metric_pulling_prometheus_ca_bundle": None,
            "metric_pulling_prometheus_request_timeout_seconds": (
                SLAPlannerDefaults.metric_pulling_prometheus_request_timeout_seconds
            ),
        }
    )
    # Retune is off, so PlannerConfig requires a scaling mode: a candidate
    # always replays a planner that scales.
    return resolved.model_dump(mode="json", include=set(payload))


def _retune_sweep_warmup(
    spec: RetuneSweepSpec, planner_config: Mapping[str, JSONValue]
) -> tuple[str, list[list[float | None]]] | None:
    """The candidate's throughput interval and its warmup rows, if any."""

    if not planner_config.get("enable_throughput_scaling"):
        return None
    interval = str(planner_config.get("throughput_adjustment_interval_seconds"))
    rows = spec.warmup.get(interval)
    return None if rows is None else (interval, rows)


def _retune_sweep_replay(
    spec: RetuneSweepSpec,
    point: Mapping[str, JSONValue],
    sample: Mapping[str, JSONValue],
) -> AdapterReplaySpec:
    """The replay of one retune sweep candidate.

    Its config is the section narrowed to the point and its own warmup: a
    Candidate's ``adapters["dynamo.planner"]`` names the point, and the
    config alone replays it again.
    """

    planner_config = _retune_sweep_planner_config(spec, point, sample)
    hook_config: dict[str, JSONValue] = {"planner_config": planner_config}
    warmup = _retune_sweep_warmup(spec, planner_config)
    if warmup is not None:
        hook_config["warmup_observations"] = cast(JSONValue, warmup[1])
    section = {
        "base": deepcopy(spec.base),
        "points": [deepcopy(dict(point))],
        "warmup": {} if warmup is None else {warmup[0]: deepcopy(warmup[1])},
    }
    return AdapterReplaySpec(
        config={RETUNE_SWEEP: cast(JSONValue, section)},
        runtime_hooks=(replace(_HOOK, config=hook_config),),
    )


_LEGACY_PRESET_REMOVAL_NOTE = (
    "Legacy flat Dynamo Planner Sweeper preset fields are deprecated and will be "
    "removed after the 1.5 release. Nest choices under each sub-item's 'preset' field."
)


class PlannerSearchSpace(BaseModel):
    """Validated Planner-owned search space."""

    model_config = ConfigDict(extra="forbid")

    scaling_policy: ScalingPolicySearch = Field(default_factory=ScalingPolicySearch)
    fpm_sampling: FpmSamplingSearch = Field(default_factory=FpmSamplingSearch)
    load_sensitivity: LoadSensitivitySearch = Field(
        default_factory=LoadSensitivitySearch
    )
    load_predictor: LoadPredictorSearch = Field(default_factory=LoadPredictorSearch)
    min_endpoint: int | None = Field(default=None, ge=1)
    prefill_min_endpoint: int | None = Field(default=None, ge=1)
    decode_min_endpoint: int | None = Field(default=None, ge=1)
    # ``None`` preserves the legacy provider behavior of inheriting the
    # candidate's GPU budget. The public schema always supplies its default 8.
    max_num_gpus: int | None = Field(default=None, ge=1)
    max_throughput_scaling_replicas: int = Field(
        default=PlannerConfig.model_fields["max_throughput_scaling_replicas"].default,
        ge=1,
    )
    public_schema: bool = False
    public_policy: list[str] | None = None
    planner_target: str | None = None
    public_min_workers: list[int] | None = None
    public_prefill_min_workers: list[int | None] | None = None
    public_decode_min_workers: list[int | None] | None = None

    @model_validator(mode="before")
    @classmethod
    def _upgrade_legacy_flat_presets(cls, data: Any) -> Any:
        # Backward compatibility: remove this conversion after the 1.5 release.
        if not isinstance(data, Mapping):
            return data

        upgraded = dict(data)
        if "public_schema" not in upgraded:
            public_keys = {
                "policy",
                "target",
                "max_num_gpus",
                "min_workers",
                "prefill_min_workers",
                "decode_min_workers",
            }
            public_schema = bool(public_keys.intersection(upgraded))
            if public_schema:
                upgraded["public_schema"] = True
                upgraded.setdefault(
                    "max_num_gpus", PlannerConfig.model_fields["max_gpu_budget"].default
                )
            public_policy = upgraded.pop("policy", None)
            if public_schema:
                upgraded["public_policy"] = _public_values(
                    public_policy, ["disabled", "enabled"]
                )
            public_target = upgraded.pop("target", None)
            if public_target is not None:
                upgraded["planner_target"] = public_target
            for public_name, normalized_name, defaults in (
                (
                    "min_workers",
                    "public_min_workers",
                    [PlannerConfig.model_fields["min_endpoint"].default],
                ),
                ("prefill_min_workers", "public_prefill_min_workers", [None]),
                ("decode_min_workers", "public_decode_min_workers", [None]),
            ):
                if public_name in upgraded:
                    upgraded[normalized_name] = _public_values(
                        upgraded.pop(public_name), defaults
                    )
        if upgraded.get("public_schema") is True:
            predictor_control = upgraded.get("load_predictor")
            if isinstance(predictor_control, Mapping):
                preset = predictor_control.get("preset")
                if isinstance(preset, list):
                    for entry in preset:
                        if not isinstance(entry, Mapping):
                            continue
                        missing = _PREDICTOR_KEYS - set(entry)
                        if missing:
                            raise ValueError(
                                "load_predictor.preset mapping is missing required "
                                f"keys {sorted(missing)}"
                            )
        for group in (
            "scaling_policy",
            "fpm_sampling",
            "load_sensitivity",
            "load_predictor",
        ):
            control = upgraded.get(group)
            if not isinstance(control, Mapping) or "preset" not in control:
                continue
            preset = control["preset"]
            if preset == "default":
                upgraded.pop(group)
            elif preset is False or preset == {}:
                upgraded[group] = {
                    "preset": _independent_preset_mappings(group, control, upgraded)
                }
        for public_knob in (
            _SCALING_KEYS
            | _FPM_KEYS
            | _LOAD_KEYS
            | (_PREDICTOR_KEYS - {"load_predictor"})
        ):
            upgraded.pop(public_knob, None)
        legacy_fields: list[str] = []
        for name in ("scaling_policy", "fpm_sampling", "load_sensitivity"):
            value = upgraded.get(name)
            if value is not None and not isinstance(value, (Mapping, BaseModel)):
                upgraded[name] = {"preset": value}
                legacy_fields.append(name)

        if "load_predictor_candidates" in upgraded:
            if "load_predictor" in upgraded:
                raise ValueError(
                    "load_predictor_candidates cannot be combined with load_predictor"
                )
            upgraded["load_predictor"] = {
                "preset": upgraded.pop("load_predictor_candidates")
            }
            legacy_fields.append("load_predictor_candidates")

        if legacy_fields:
            warnings.warn(
                f"{_LEGACY_PRESET_REMOVAL_NOTE} Legacy fields: "
                f"{', '.join(legacy_fields)}.",
                FutureWarning,
                stacklevel=4,
            )
        return upgraded

    @model_validator(mode="after")
    def _validate_public_fields(self) -> PlannerSearchSpace:
        if self.public_policy is not None:
            invalid = sorted(set(self.public_policy) - {"disabled", "enabled"})
            if invalid:
                raise ValueError(
                    f"planner.policy choices must be disabled or enabled; got {invalid}"
                )
        if self.planner_target not in (None, "throughput", "latency", "sla", "load"):
            raise ValueError("planner.target must be throughput, latency, sla, or load")
        domains: tuple[
            tuple[str, Sequence[int | None] | None, int],
            ...,
        ] = (
            ("min_workers", self.public_min_workers, 0),
            ("prefill_min_workers", self.public_prefill_min_workers, 1),
            ("decode_min_workers", self.public_decode_min_workers, 1),
        )
        for name, worker_values, minimum in domains:
            if worker_values is None:
                continue
            if not worker_values:
                raise ValueError(f"planner.{name} choices cannot be empty")
            worker_invalid = [
                value
                for value in worker_values
                if value is not None and value < minimum
            ]
            if worker_invalid:
                raise ValueError(
                    f"planner.{name} choices must be >= {minimum}; "
                    f"got {worker_invalid}"
                )
        return self


def _plain(value: Any) -> Any:
    return value.value if isinstance(value, Enum) else value


def _planner_optimization_target(goal: Mapping[str, JSONValue]) -> str:
    target = str(_plain(goal.get("target", "throughput")))
    if target == "pareto":
        raw_objectives = goal.get("pareto_objectives")
        objectives = (
            {str(_plain(objective)) for objective in raw_objectives}
            if isinstance(raw_objectives, list)
            else set()
        )
        if objectives.intersection({"goodput", "goodput_per_gpu"}):
            return "sla"
        return "throughput"
    return {
        "throughput": "throughput",
        "throughput_per_gpu": "throughput",
        "throughput_per_user": "throughput",
        "ttft": "latency",
        "e2e_latency": "latency",
        "goodput": "sla",
        "goodput_per_gpu": "sla",
    }[target]


def _policy_filter(
    policies: list[str | dict[str, Any]],
    *,
    optimization_target: str,
    sla: Mapping[str, JSONValue] | None,
) -> tuple[list[str | dict[str, Any]], list[str | dict[str, Any]]]:
    kept: list[str | dict[str, Any]] = []
    dropped: list[str | dict[str, Any]] = []
    for policy in policies:
        fields = scaling_fields(policy)
        # Throughput scaling and the whole-fleet policies scale to the SLA.
        needs_sla = (
            bool(fields["enable_throughput_scaling"])
            or fleet_policy(policy) is not None
        )
        allowed = not needs_sla or optimization_target == "sla"
        if optimization_target == "sla" and (
            sla is None or sla.get("ttft_ms") is None or sla.get("itl_ms") is None
        ):
            allowed = not needs_sla
        (kept if allowed else dropped).append(policy)
    return kept, dropped


def _scales(entry: str | dict[str, Any]) -> bool:
    """Whether a scaling-policy entry changes the fleet: it enables a scaling
    mode or runs a whole-fleet policy."""

    fields = scaling_fields(entry)
    return bool(
        fields["enable_throughput_scaling"]
        or fields["enable_load_scaling"]
        or fleet_policy(entry) is not None
    )


def _deployment_modes(
    core_search_space: Mapping[str, JSONValue],
) -> list[str]:
    raw_modes = core_search_space.get("deployment_mode", ["agg", "disagg"])
    if not isinstance(raw_modes, list):
        raise TypeError("core deployment_mode must be a list")
    return [str(mode) for mode in raw_modes]


def _json_choices(values: list[str | dict[str, Any]]) -> list[JSONValue]:
    return cast(list[JSONValue], deepcopy(values))


def _int_value(values: Mapping[str, JSONValue], name: str) -> int:
    value = values[name]
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise TypeError(f"Planner candidate field {name} must be numeric")
    return int(value)


def _float_value(values: Mapping[str, JSONValue], name: str) -> float:
    value = values[name]
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise TypeError(f"Planner candidate field {name} must be numeric")
    return float(value)


class DynamoPlannerSweepConfigProvider:
    """Planner search-space preparation and replay-spec materialization."""

    name = "dynamo.planner"
    section = "planner"
    config_adapter_api_version = 3
    # Provider-owned constant: importing the consumer's current API_VERSION would
    # let an older wheel accidentally self-certify against a newer core package.
    api_version = _PROVIDER_API_VERSION

    def compile_prediction(
        self,
        config: Mapping[str, JSONValue],
        context: PredictionAdapterContext,
    ) -> AdapterReplaySpec:
        if RETUNE_SWEEP in config:
            return self._compile_retune_sweep_point(config, context)
        unknown = (
            set(config)
            - PLANNER_PUBLIC_TO_CONFIG.keys()
            - {"policy", *_PREDICTION_ONLY_FIELDS, *FLEET_POLICIES}
        )
        if unknown:
            raise ValueError(f"Extra inputs are not permitted: {sorted(unknown)}")
        policy: Policy = TypeAdapter(Policy).validate_python(
            config.get("policy", "disabled")
        )
        if policy == "disabled":
            if config.get(_RETUNE) is not None:
                raise ValueError(
                    "planner.retune requires planner.policy: enabled; for retune "
                    "with fixed replicas also set enable_load_scaling: false and "
                    "enable_throughput_scaling: false"
                )
            if config.get(_ADVISORY):
                raise ValueError(
                    "planner.advisory requires planner.policy: enabled: a "
                    "disabled planner makes no recommendations"
                )
            for name in FLEET_POLICIES:
                block = config.get(name)
                if isinstance(block, Mapping) and block.get("enabled"):
                    raise ValueError(f"planner.{name} requires planner.policy: enabled")
            return AdapterReplaySpec(config={"policy": "disabled"})
        raw_sla = context.evaluation.get("sla")
        sla = raw_sla if isinstance(raw_sla, Mapping) else None
        candidate_config = dict(config)
        if config.get(_WARMUP_TRACE) is not None:
            candidate_config[_WARMUP_TRACE] = _warmup_trace_path(config[_WARMUP_TRACE])
        if config.get(_RETUNE) is not None:
            candidate_config[_RETUNE] = _retune_with_evaluation_sla(
                config[_RETUNE], sla
            )
        planner_config = _planner_config_payload(
            candidate_config,
            sample=_prediction_sample(context.engine),
            optimization_target=config.get(
                "target", PlannerConfig.model_fields["optimization_target"].default
            ),
            sla=sla,
            min_endpoint=None,
            prefill_min_endpoint=None,
            decode_min_endpoint=None,
        )
        return AdapterReplaySpec(
            config=_public_planner_config(planner_config),
            runtime_hooks=(replace(_HOOK, config={"planner_config": planner_config}),),
        )

    def compile_recommendation(
        self,
        config: Mapping[str, JSONValue],
        context: RecommendationAdapterContext,
    ) -> AdapterSearchPlan:
        if RETUNE_SWEEP in config:
            return self._compile_retune_sweep(config, context)
        if _RETUNE in config:
            raise ValueError(
                "planner.retune is not supported by aisimulate recommend: each "
                "candidate replays a static planner configuration. Measure retune "
                "with aisimulate predict instead"
            )
        if _ADVISORY in config:
            raise ValueError(
                "planner.advisory is not supported by aisimulate recommend: an "
                "advisory candidate never scales, so it is scored on its starting "
                "replicas. Replay recommendations with aisimulate predict instead"
            )
        for name in FLEET_POLICIES:
            if name in config:
                raise ValueError(
                    f"planner.{name} is a scaling policy choice in aisimulate "
                    f"recommend: list {{{name}: {{enabled: true}}}} under "
                    "planner.scaling_policy.preset"
                )
        public = PlannerRecommendationConfig.model_validate(config)
        policies = (
            set(public.policy.choices)
            if isinstance(public.policy, Choices)
            else {public.policy}
        )
        if policies == {"disabled"}:
            modes = _deployment_modes(context.sweep.core_search_space)
            return AdapterSearchPlan(
                fragment=SearchSpaceFragment(
                    choices_by_branch={mode: {"policy": ["disabled"]} for mode in modes}
                ),
                state={"forced_disabled": True},
            )
        normalized = public.model_dump(mode="python", exclude_none=True)
        plan = self.generate_search_space(normalized, context.sweep)
        normalized_space = PlannerSearchSpace.model_validate(plan.state["search_space"])
        independent_groups = [
            group
            for group in ("scaling_policy", "fpm_sampling", "load_sensitivity")
            if (control := getattr(public, group)) is not None
            and control.preset in (False, {})
            and any(
                group in choices for choices in plan.fragment.choices_by_branch.values()
            )
        ]
        if not independent_groups:
            return plan
        choices_by_branch = deepcopy(plan.fragment.choices_by_branch)
        log_discrete_by_branch: dict[str, list[str]] = {
            branch: [] for branch in choices_by_branch
        }
        for branch, branch_choices in choices_by_branch.items():
            for group in independent_groups:
                if group not in branch_choices:
                    continue
                branch_choices.pop(group)
                mappings = getattr(normalized_space, group).preset
                keys = (
                    list(mappings[0])
                    if mappings and isinstance(mappings[0], dict)
                    else []
                )
                for key in keys:
                    values = []
                    for mapping in mappings:
                        assert isinstance(mapping, dict)
                        value = mapping[key]
                        if value not in values:
                            values.append(value)
                    branch_choices[key] = values
                    domain = getattr(public, key, None)
                    if (
                        isinstance(domain, (IntegerRange, NumericRange))
                        and domain.range.scale == "log"
                    ):
                        log_discrete_by_branch[branch].append(key)
        state = deepcopy(plan.state)
        assert isinstance(state, dict)
        state["independent_groups"] = independent_groups
        return replace(
            plan,
            fragment=replace(
                plan.fragment,
                choices_by_branch=choices_by_branch,
                log_discrete_choices_by_branch=log_discrete_by_branch,
            ),
            state=state,
        )

    def _compile_retune_sweep(
        self,
        config: Mapping[str, JSONValue],
        context: RecommendationAdapterContext,
    ) -> AdapterSearchPlan:
        """A live retune sweep: one choice per candidate point.

        Every point is validated on the base before any candidate runs, so a
        Request the live Planner built wrong fails as a whole instead of
        publishing no candidates.
        """

        extra = sorted(set(config) - {RETUNE_SWEEP})
        if extra:
            raise ValueError(f"planner.{RETUNE_SWEEP} cannot be combined with {extra}")
        spec = RetuneSweepSpec.model_validate(config[RETUNE_SWEEP])
        for point in spec.points:
            try:
                _retune_sweep_planner_config(spec, point, None)
            except ValueError as error:
                raise ValueError(
                    f"planner.{RETUNE_SWEEP} point {point} is invalid: {error}"
                ) from None
        points = cast(list[JSONValue], deepcopy(spec.points))
        return AdapterSearchPlan(
            fragment=SearchSpaceFragment(
                choices_by_branch={
                    mode: {RETUNE_POINT: list(points)}
                    for mode in _deployment_modes(context.sweep.core_search_space)
                }
            ),
            state={RETUNE_SWEEP: spec.model_dump(mode="json")},
            potential_runtime_hooks=(_HOOK,),
        )

    @staticmethod
    def _compile_retune_sweep_point(
        config: Mapping[str, JSONValue],
        context: PredictionAdapterContext,
    ) -> AdapterReplaySpec:
        """One live retune sweep candidate (``retune_sweep`` with one point),
        as a recommendation emits it."""

        extra = sorted(set(config) - {RETUNE_SWEEP})
        if extra:
            raise ValueError(f"planner.{RETUNE_SWEEP} cannot be combined with {extra}")
        spec = RetuneSweepSpec.model_validate(config[RETUNE_SWEEP])
        if len(spec.points) != 1:
            raise ValueError(
                f"aisimulate predict replays one planner.{RETUNE_SWEEP} point, got "
                f"{len(spec.points)}"
            )
        return _retune_sweep_replay(
            spec, spec.points[0], _prediction_sample(context.engine)
        )

    @staticmethod
    def _materialize_retune_sweep(
        raw: JSONValue,
        selection: Mapping[str, JSONValue],
        context: CandidateContext,
    ) -> AdapterReplaySpec:
        spec = RetuneSweepSpec.model_validate(raw)
        point = selection.get(RETUNE_POINT)
        if not isinstance(point, dict):
            raise TypeError(f"Planner {RETUNE_POINT} selection must be a mapping")
        try:
            return _retune_sweep_replay(spec, point, context.sample)
        except ValueError as error:
            raise InfeasibleCandidate(f"Planner candidate: {error}") from error

    def materialize_candidate(
        self,
        plan: AdapterSearchPlan,
        selection: Mapping[str, JSONValue],
        context: CandidateContext,
    ) -> AdapterReplaySpec:
        if isinstance(plan.state, dict) and RETUNE_SWEEP in plan.state:
            return self._materialize_retune_sweep(
                plan.state[RETUNE_SWEEP], selection, context
            )
        if isinstance(plan.state, dict) and plan.state.get("forced_disabled") is True:
            return AdapterReplaySpec(config={"policy": "disabled"})
        materialized = dict(selection)
        if isinstance(plan.state, dict):
            raw_space = plan.state.get("search_space")
            if isinstance(raw_space, dict):
                space = PlannerSearchSpace.model_validate(raw_space)
                for group in plan.state.get("independent_groups", []):
                    mappings = getattr(space, group).preset
                    keys = (
                        list(mappings[0])
                        if mappings and isinstance(mappings[0], dict)
                        else []
                    )
                    group_mapping = {key: materialized.pop(key) for key in keys}
                    materialized[group] = group_mapping
        try:
            return self.materialize_replay(plan, materialized, context)
        except ValueError as exc:
            raise InfeasibleCandidate(f"Planner candidate: {exc}") from exc

    def generate_search_space(
        self,
        search_spec: Mapping[str, JSONValue],
        context: SweepContext,
    ) -> AdapterSearchPlan:
        space = PlannerSearchSpace.model_validate(search_spec)
        optimization_target = _planner_optimization_target(context.goal)
        raw_sla = context.goal.get("sla")
        sla = raw_sla if isinstance(raw_sla, Mapping) else None
        kept, dropped = _policy_filter(
            space.scaling_policy.preset,
            optimization_target=optimization_target,
            sla=sla,
        )
        scaling_control = search_spec.get("scaling_policy")
        explicit_presets = isinstance(scaling_control, Mapping) and isinstance(
            scaling_control.get("preset"), list
        )
        if dropped and space.public_schema and explicit_presets:
            raise ValueError(
                "Planner scaling_policy contains choices that "
                "are incompatible with the selected optimization target/SLA: "
                f"{dropped}"
            )
        if dropped and context.show_progress:
            if optimization_target != "sla":
                target = str(_plain(context.goal.get("target", "throughput")))
                tqdm.write(
                    f"smart-sweep: dropped {len(dropped)} throughput-scaling or "
                    f"whole-fleet policy option(s) for target={target} (needs SLA): "
                    f"{dropped}"
                )
            else:
                tqdm.write(
                    f"smart-sweep: dropped {len(dropped)} planner-scaling policy "
                    f"option(s) for e2e-only SLA (planner needs ttft_ms+itl_ms): "
                    f"{dropped}"
                )
        if not kept:
            if optimization_target != "sla":
                raise ValueError(
                    "every Planner scaling_policy enables throughput scaling or a "
                    "whole-fleet policy, which require a goodput target"
                )
            raise ValueError(
                "Planner throughput scaling and whole-fleet policies require "
                "evaluation.sla.ttft_ms and evaluation.sla.itl_ms"
            )

        space.scaling_policy = ScalingPolicySearch(preset=kept)
        trace_path = context.workload.get("trace_path")
        trace_format = context.workload.get("trace_format")
        raw_trace_paths = context.workload.get("trace_paths")
        trace_paths = (
            [str(path) for path in raw_trace_paths]
            if isinstance(raw_trace_paths, list)
            else None
        )
        predictor_result = sweep_load_predictor(
            policies=kept,
            candidates=space.load_predictor.preset,
            trace_path=str(trace_path) if trace_path is not None else None,
            trace_paths=trace_paths,
            trace_format=str(trace_format) if trace_format is not None else None,
            show_progress=context.show_progress,
        )
        scaling_possible = any(_scales(policy) for policy in kept)
        local_choices: dict[str, list[JSONValue]] = {
            "scaling_policy": _json_choices(kept)
        }
        if space.public_policy is not None:
            local_choices["policy"] = cast(list[JSONValue], list(space.public_policy))
        if any(scaling_fields(policy)["enable_throughput_scaling"] for policy in kept):
            local_choices["fpm_sampling"] = _json_choices(space.fpm_sampling.preset)
        if any(scaling_fields(policy)["enable_load_scaling"] for policy in kept):
            local_choices["load_sensitivity"] = _json_choices(
                space.load_sensitivity.preset
            )
        choices_by_branch: dict[str, dict[str, list[JSONValue]]] = {}
        for mode in _deployment_modes(context.core_search_space):
            branch_choices = deepcopy(local_choices)
            if space.public_min_workers is not None:
                branch_choices["min_workers"] = list(space.public_min_workers)
            if mode == "disagg" and space.public_prefill_min_workers is not None:
                branch_choices["prefill_min_workers"] = list(
                    space.public_prefill_min_workers
                )
            if mode == "disagg" and space.public_decode_min_workers is not None:
                branch_choices["decode_min_workers"] = list(
                    space.public_decode_min_workers
                )
            choices_by_branch[mode] = branch_choices
        fragment = SearchSpaceFragment(choices_by_branch=choices_by_branch)
        state: dict[str, JSONValue] = {
            "search_space": space.model_dump(mode="json"),
            "optimization_target": optimization_target,
            "sla": dict(sla) if sla is not None else None,
            "load_predictor": predictor_result.to_state(),
        }
        diagnostics: dict[str, JSONValue] = {
            "dropped_scaling_policies": _json_choices(dropped),
            "load_predictor_reason": predictor_result.reason,
            "load_predictor_losses": predictor_result.to_state()["losses"],
        }
        return AdapterSearchPlan(
            fragment=fragment,
            state=state,
            diagnostics=diagnostics,
            potential_runtime_hooks=(
                (_HOOK,)
                if scaling_possible
                or (
                    space.public_policy is not None and "enabled" in space.public_policy
                )
                else ()
            ),
        )

    def materialize_replay(
        self,
        plan: AdapterSearchPlan,
        selection: Mapping[str, JSONValue],
        context: CandidateContext,
    ) -> AdapterReplaySpec:
        if not isinstance(plan.state, dict):
            raise TypeError("Planner adapter search plan state must be a mapping")
        state = plan.state
        raw_space = state["search_space"]
        if not isinstance(raw_space, dict):
            raise TypeError("Planner adapter search-space state must be a mapping")
        space = PlannerSearchSpace.model_validate(raw_space)
        public_schema = space.public_schema

        scaling_entry = selection["scaling_policy"]
        if not isinstance(scaling_entry, (str, dict)):
            raise TypeError(
                "Planner scaling_policy selection must be a string or mapping"
            )
        scaling = scaling_fields(scaling_entry)
        policy = fleet_policy(scaling_entry)
        scaling_enabled = _scales(scaling_entry)
        candidate_config: dict[str, JSONValue] = {
            "scaling_policy": deepcopy(scaling_entry),
            **scaling,
        }
        if policy is not None and isinstance(scaling_entry, dict):
            candidate_config[policy] = deepcopy(scaling_entry[policy])
        policy_enabled = (
            str(selection.get("policy")) == "enabled"
            if public_schema
            else scaling_enabled
        )
        if not policy_enabled or not scaling_enabled:
            return AdapterReplaySpec(
                config=({"policy": "disabled"} if public_schema else candidate_config)
            )
        candidate_config[
            "max_throughput_scaling_replicas"
        ] = space.max_throughput_scaling_replicas

        if scaling["enable_throughput_scaling"]:
            fpm_entry = selection["fpm_sampling"]
            if not isinstance(fpm_entry, (str, dict)):
                raise TypeError("Planner FPM selection must be a string or mapping")
            candidate_config.update(fpm_fields(fpm_entry))
        if scaling["enable_load_scaling"]:
            load_entry = selection["load_sensitivity"]
            if not isinstance(load_entry, (str, dict)):
                raise TypeError(
                    "Planner load-sensitivity selection must be a string or mapping"
                )
            candidate_config.update(load_sensitivity_fields(load_entry))

        if scaling["enable_throughput_scaling"]:
            predictor_state = state["load_predictor"]
            if not isinstance(predictor_state, dict):
                raise TypeError("Planner load-predictor state must be a mapping")
            winners = predictor_state["best_by_interval"]
            if not isinstance(winners, dict):
                raise TypeError("Planner load-predictor winners must be a mapping")
            interval = scaling["throughput_adjustment_interval_seconds"]
            winner = winners.get(str(interval))
            if isinstance(winner, (str, dict)):
                candidate_config.update(predictor_fields(winner))

        min_endpoint = (
            _int_value(selection, "min_workers")
            if selection.get("min_workers") is not None
            else space.min_endpoint
        )
        prefill_min_endpoint = (
            _int_value(selection, "prefill_min_workers")
            if selection.get("prefill_min_workers") is not None
            else space.prefill_min_endpoint
        )
        decode_min_endpoint = (
            _int_value(selection, "decode_min_workers")
            if selection.get("decode_min_workers") is not None
            else space.decode_min_endpoint
        )
        planner_target = space.planner_target or str(state["optimization_target"])
        planner_config = _planner_config_payload(
            candidate_config,
            sample=context.sample,
            optimization_target=planner_target,
            sla=state["sla"] if isinstance(state["sla"], dict) else None,
            min_endpoint=min_endpoint,
            prefill_min_endpoint=prefill_min_endpoint,
            decode_min_endpoint=decode_min_endpoint,
            max_num_gpus=space.max_num_gpus,
        )
        hook = RuntimeHookSpec(
            provider=_HOOK.provider,
            kind=_HOOK.kind,
            api_version=_HOOK.api_version,
            config={"planner_config": planner_config},
        )
        if not public_schema:
            return AdapterReplaySpec(
                config={
                    "scaling_policy": deepcopy(scaling_entry),
                    **planner_config,
                },
                runtime_hooks=(hook,),
            )

        return AdapterReplaySpec(
            config=_public_planner_config(planner_config), runtime_hooks=(hook,)
        )


def _public_planner_config(
    planner_config: Mapping[str, JSONValue]
) -> dict[str, JSONValue]:
    return {
        "policy": "enabled",
        **{
            public: planner_config[runtime]
            for public, runtime in PLANNER_PUBLIC_TO_CONFIG.items()
            if planner_config.get(runtime) is not None
        },
        **{
            name: deepcopy(planner_config[name])
            for name in (*_PREDICTION_ONLY_FIELDS, *FLEET_POLICIES)
            if planner_config.get(name) is not None
        },
    }


def _warmup_trace_path(value: JSONValue) -> JSONValue:
    """Make the warmup trace absolute against the working directory, like
    ``traffic.source.paths``, so every process of the run reads the same
    files. A file, a directory of shards or a glob; the replay reports one
    that matches nothing."""

    if not isinstance(value, str):
        return value  # PlannerConfig reports the type error.
    return os.path.abspath(os.path.expanduser(value))


def _retune_with_evaluation_sla(
    retune: JSONValue, sla: Mapping[str, JSONValue] | None
) -> JSONValue:
    """Score retune against ``evaluation.sla`` unless it sets its own SLA.

    The Planner's own ``ttft_ms``/``itl_ms`` follow ``evaluation.sla`` only for
    ``target: sla``; without this default, other targets would score retune
    against Planner defaults while AISimulate reports goodput against
    ``evaluation.sla``.
    """

    if not isinstance(retune, Mapping):
        return retune  # PlannerConfig reports the type error.
    merged = deepcopy(dict(retune))
    for public, field in (("ttft_ms", "sla_ttft_ms"), ("itl_ms", "sla_itl_ms")):
        if sla is not None and sla.get(public) is not None and field not in merged:
            merged[field] = _float_value(sla, public)
    return cast(JSONValue, merged)


def _prediction_sample(engine: Mapping[str, JSONValue]) -> dict[str, JSONValue]:
    public_mode = str(engine.get("mode", "aggregated"))
    mode = "disagg" if public_mode == "disaggregated" else "agg"
    workers = engine.get("workers")
    if not isinstance(workers, Mapping):
        raise TypeError("Planner prediction requires engine.workers")
    sample: dict[str, JSONValue] = {"deployment_mode": mode}
    roles = ("prefill", "decode") if mode == "disagg" else ("aggregated",)
    for role in roles:
        worker = workers.get(role)
        if not isinstance(worker, Mapping):
            raise TypeError(f"Planner prediction requires engine.workers.{role}")
        parallel = worker.get("parallelism")
        if not isinstance(parallel, Mapping):
            raise TypeError(f"Planner prediction requires {role} parallelism")
        prefix = "" if role == "aggregated" else f"{role}_"
        sample[f"{prefix}tp"] = int(parallel.get("tensor", 1))
        sample[f"{prefix}attention_dp"] = int(parallel.get("attention_data", 1))
    return sample


def _planner_config_payload(
    candidate_config: Mapping[str, JSONValue],
    *,
    sample: Mapping[str, JSONValue],
    optimization_target: str,
    sla: Mapping[str, JSONValue] | None,
    min_endpoint: int | None,
    prefill_min_endpoint: int | None,
    decode_min_endpoint: int | None,
    max_num_gpus: int | None = None,
) -> dict[str, JSONValue]:
    mode = str(sample["deployment_mode"])
    payload: dict[str, JSONValue] = {
        "mode": mode,
        "optimization_target": optimization_target,
        "report_interval_hours": None,
        "live_dashboard_port": 0,
        "metric_pulling_prometheus_extra_query_params": None,
    }
    for key in PLANNER_PASSTHROUGH:
        if key in candidate_config and not (
            key.endswith("_interval_seconds") and candidate_config[key] is None
        ):
            payload[key] = candidate_config[key]
    for key in (*_PREDICTION_ONLY_FIELDS, *FLEET_POLICIES):
        if candidate_config.get(key) is not None:
            payload[key] = candidate_config[key]
    if max_num_gpus is not None:
        payload["max_gpu_budget"] = max_num_gpus
    elif sample.get("gpu_budget") is not None:
        payload["max_gpu_budget"] = _int_value(sample, "gpu_budget")
    if sample.get("min_gpu_budget") is not None:
        payload["min_gpu_budget"] = _int_value(sample, "min_gpu_budget")
    if min_endpoint is not None:
        payload["min_endpoint"] = min_endpoint
    if mode in ("disagg", "prefill") and prefill_min_endpoint is not None:
        payload["prefill_min_endpoint"] = prefill_min_endpoint
    if mode in ("disagg", "decode") and decode_min_endpoint is not None:
        payload["decode_min_endpoint"] = decode_min_endpoint

    if mode == "disagg":
        payload["prefill_engine_num_gpu"] = _int_value(
            sample, "prefill_tp"
        ) * _int_value(sample, "prefill_attention_dp")
        payload["decode_engine_num_gpu"] = _int_value(sample, "decode_tp") * _int_value(
            sample, "decode_attention_dp"
        )
    else:
        payload["decode_engine_num_gpu"] = _int_value(sample, "tp") * _int_value(
            sample, "attention_dp"
        )

    for public, runtime in PLANNER_PUBLIC_TO_CONFIG.items():
        if public != runtime and public in candidate_config:
            payload[runtime] = candidate_config[public]

    if optimization_target == "sla" and sla is not None:
        if sla.get("ttft_ms") is not None:
            payload["ttft_ms"] = _float_value(sla, "ttft_ms")
        if sla.get("itl_ms") is not None:
            payload["itl_ms"] = _float_value(sla, "itl_ms")
    if optimization_target == "load":
        if mode in ("disagg", "prefill"):
            payload["prefill_scale_up_queue_tokens"] = 1
            payload["prefill_scale_down_queue_tokens"] = 0
        if mode in ("agg", "disagg", "decode"):
            payload["decode_scale_up_kv_rate"] = 90.0
            payload["decode_scale_down_kv_rate"] = 70.0
    # Offline materialization must not read the live Prometheus connection settings.
    resolved = PlannerConfig.model_validate(
        {
            **payload,
            "metric_pulling_prometheus_endpoint": "",
            "metric_pulling_prometheus_token": None,
            "metric_pulling_prometheus_token_file": None,
            "metric_pulling_prometheus_ssl_verify": False,
            "metric_pulling_prometheus_ca_bundle": None,
            "metric_pulling_prometheus_request_timeout_seconds": (
                SLAPlannerDefaults.metric_pulling_prometheus_request_timeout_seconds
            ),
            "metric_reporting_prometheus_port": 0,
        },
        # The replay runner gives mpc_scaling the perf model of the engines
        # it replays.
        context={AIS_PERF_MODEL_FROM_ENGINE: True},
    )
    for interval, enabled in (
        ("throughput_adjustment_interval_seconds", resolved.enable_throughput_scaling),
        ("load_adjustment_interval_seconds", resolved.enable_load_scaling),
    ):
        if (
            enabled
            and interval in candidate_config
            and candidate_config[interval] is None
        ):
            raise ValueError(
                f"{interval} cannot be null while its scaling mode is enabled"
            )
    if resolved.enable_throughput_scaling and (
        sla is None or sla.get("ttft_ms") is None or sla.get("itl_ms") is None
    ):
        raise ValueError(
            "Planner throughput scaling requires evaluation.sla.ttft_ms and evaluation.sla.itl_ms"
        )
    policy = resolved.fleet_policy()
    if policy is not None and (
        sla is None or sla.get("ttft_ms") is None or sla.get("itl_ms") is None
    ):
        raise ValueError(
            f"planner.{policy} requires evaluation.sla.ttft_ms and "
            "evaluation.sla.itl_ms"
        )
    # Serialize only adapter-owned fields, never environment-derived connection credentials.
    dumped = resolved.model_dump(
        mode="json", include=set(payload) | set(PLANNER_PUBLIC_TO_CONFIG.values())
    )
    if _RETUNE in payload:
        # Hand the replay host the validated mapping as written, not the dump
        # with every RetuneConfig default filled in.
        dumped[_RETUNE] = deepcopy(payload[_RETUNE])
    for name in FLEET_POLICIES:
        if name in payload:
            # Only the fields the section writes, as validated.
            dumped[name] = getattr(resolved, name).model_dump(
                mode="json", exclude_unset=True
            )
    return dumped


def create_provider() -> DynamoPlannerSweepConfigProvider:
    """Create the entry-point registered Planner sweep configuration provider."""

    return DynamoPlannerSweepConfigProvider()
