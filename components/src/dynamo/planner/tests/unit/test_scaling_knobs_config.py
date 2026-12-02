# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the PlannerConfig fields of the load-scaling gates and of
throughput sizing: defaults, per-field ranges, the rank factor next to an
attention-DP perf model and the requirements of
``throughput_mode="feedforward"``."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from pydantic import ValidationError

from dynamo.planner.config.defaults import SLAPlannerDefaults
from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.state_machine import PlannerScalingState
from dynamo.planner.core.types import WorkerCapabilities

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

DEFAULTS: dict[str, Any] = {
    "load_agg_itl_estimate": "worst_case",
    "load_scale_cooldown_seconds": 0.0,
    "load_scale_down_min_completion_ratio": None,
    "load_scale_down_spacing_request_factor": 0.0,
    "load_scale_down_hold_share_ticks": 0.0,
    "throughput_require_eligible_capacity": False,
    "throughput_target_utilization": 1.0,
    "throughput_mode": "floor",
}
# Every field set to something else.
NON_DEFAULTS: dict[str, Any] = {
    "load_agg_itl_estimate": "expected",
    "load_scale_cooldown_seconds": 120.0,
    "load_scale_down_min_completion_ratio": 0.7,
    "load_scale_down_spacing_request_factor": 1.0,
    "load_scale_down_hold_share_ticks": 0.5,
    "throughput_require_eligible_capacity": True,
    "throughput_target_utilization": 0.7,
    "throughput_mode": "feedforward",
}
# The least a feedforward configuration needs.
FEEDFORWARD: dict[str, Any] = {
    "mode": "disagg",
    "optimization_target": "sla",
    "enable_load_scaling": True,
    "enable_throughput_scaling": True,
    "throughput_mode": "feedforward",
}


def _state(**fields: Any) -> PlannerScalingState:
    return PlannerScalingState(
        PlannerConfig.model_validate(fields), WorkerCapabilities()
    )


# ----------------------------------------------------------------------
# Defaults
# ----------------------------------------------------------------------


def test_defaults_switch_every_knob_off():
    config = PlannerConfig()

    assert {name: getattr(config, name) for name in DEFAULTS} == DEFAULTS
    assert {name: getattr(SLAPlannerDefaults, name) for name in DEFAULTS} == DEFAULTS
    assert not _state()._load_gates_enabled()


def test_knob_fields_are_the_documented_ones():
    knob_fields = {
        name
        for name in PlannerConfig.model_fields
        if name.startswith(("load_scale_", "load_agg_itl_", "throughput_"))
    } - {"throughput_adjustment_interval_seconds", "throughput_metrics_source"}

    assert knob_fields == set(DEFAULTS) == set(NON_DEFAULTS)
    assert len(knob_fields) == 8


def test_config_round_trips_through_a_dump():
    config = PlannerConfig.model_validate({**FEEDFORWARD, **NON_DEFAULTS})

    assert {name: getattr(config, name) for name in NON_DEFAULTS} == NON_DEFAULTS
    assert PlannerConfig.model_validate_json(config.model_dump_json()) == config
    assert PlannerConfig.model_validate(json.loads(config.model_dump_json())) == config


# ----------------------------------------------------------------------
# Per-field ranges
# ----------------------------------------------------------------------


REJECTED: dict[str, list[Any]] = {
    "load_agg_itl_estimate": ["average"],
    "load_scale_cooldown_seconds": [-1, math.inf, math.nan],
    "load_scale_down_min_completion_ratio": [0, -0.1, 1.01, math.inf, math.nan],
    "load_scale_down_spacing_request_factor": [-0.5, math.inf, math.nan],
    "load_scale_down_hold_share_ticks": [-0.01, 100.01, math.inf, math.nan, "long"],
    "throughput_require_eligible_capacity": ["sometimes"],
    "throughput_target_utilization": [0.0, -0.5, 2.01, math.inf, math.nan],
    "throughput_mode": ["off"],
}
ACCEPTED: dict[str, list[Any]] = {
    "load_agg_itl_estimate": ["expected"],
    "load_scale_cooldown_seconds": [0.0, 120.0],
    "load_scale_down_min_completion_ratio": [0.01, 1.0, None],
    "load_scale_down_spacing_request_factor": [0.0, 10.0],
    "load_scale_down_hold_share_ticks": [0.0, 100.0],
    "throughput_require_eligible_capacity": [True],
    "throughput_target_utilization": [0.01, 2.0],
    "throughput_mode": ["floor"],
}


def _cases(values_by_field: dict[str, list[Any]]) -> list[tuple[str, Any]]:
    assert set(values_by_field) == set(DEFAULTS)
    return [
        (name, value) for name in values_by_field for value in values_by_field[name]
    ]


@pytest.mark.parametrize(("field", "value"), _cases(REJECTED))
def test_out_of_range_value_is_rejected(field, value):
    with pytest.raises(ValidationError) as error:
        PlannerConfig.model_validate({field: value})

    assert field in str(error.value)


@pytest.mark.parametrize(("field", "value"), _cases(ACCEPTED))
def test_boundary_value_is_accepted(field, value):
    # Alone, next to the defaults: no field needs another one to be set.
    config = PlannerConfig.model_validate({field: value})

    assert getattr(config, field) == value


@pytest.mark.parametrize(
    "field",
    [
        "load_scale_cooldown_seconds",
        "load_scale_down_min_completion_ratio",
        "load_scale_down_spacing_request_factor",
        "load_scale_down_hold_share_ticks",
    ],
)
def test_each_load_gate_field_alone_switches_the_gates_on(field):
    assert _state(**{field: NON_DEFAULTS[field]})._load_gates_enabled()


# ----------------------------------------------------------------------
# throughput_mode="feedforward"
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "disabled", ["enable_throughput_scaling", "enable_load_scaling"]
)
def test_feedforward_needs_both_loops(disabled):
    fields = {**FEEDFORWARD, disabled: False}

    with pytest.raises(
        ValidationError,
        match="throughput_mode='feedforward' requires enable_throughput_scaling "
        "and enable_load_scaling",
    ):
        PlannerConfig.model_validate(fields)

    # One loop alone keeps working in floor mode.
    PlannerConfig.model_validate({**fields, "throughput_mode": "floor"})


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_feedforward_is_for_disaggregated_and_aggregated_fleets(mode):
    with pytest.raises(ValidationError, match="requires mode 'disagg' or 'agg'"):
        PlannerConfig.model_validate({**FEEDFORWARD, "mode": mode})

    # Both loops and one of these modes are all it needs.
    for supported in ("disagg", "agg"):
        PlannerConfig.model_validate({**FEEDFORWARD, "mode": supported})
    # Floor mode keeps working for a single pool.
    PlannerConfig.model_validate(
        {**FEEDFORWARD, "mode": mode, "throughput_mode": "floor"}
    )


@pytest.mark.parametrize("target", ["throughput", "latency"])
@pytest.mark.parametrize("loops", [{}, {"enable_load_scaling": False}])
def test_feedforward_needs_the_sla_target(target, loops):
    # The target is named first, whatever the two loop switches say.
    fields = {**FEEDFORWARD, **loops, "optimization_target": target}

    with pytest.raises(
        ValidationError,
        match="throughput_mode='feedforward' requires optimization_target='sla'",
    ):
        PlannerConfig.model_validate(fields)

    # Floor mode keeps working: such a target switches throughput scaling off.
    PlannerConfig.model_validate({**fields, "throughput_mode": "floor"})
