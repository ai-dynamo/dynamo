# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the PlannerConfig fields of the load-scaling gates and of
throughput sizing: defaults, per-field ranges, the requirements of
``throughput_mode="feedforward"``, and the fields under runtime
reconfiguration and retune."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from pydantic import ValidationError

from dynamo.planner.config.defaults import SLAPlannerDefaults
from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.reconfiguration import RUNTIME_FIELDS, candidate_config
from dynamo.planner.retune.domains import scaling_point_error
from dynamo.planner.simulation.config import inner_planner_config, retune_sweep_base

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
    "throughput_rank_aware_capacity": False,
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
    "throughput_rank_aware_capacity": True,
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
# Per field: values at the edges of its range, values outside it.
RANGES: dict[str, tuple[list[Any], list[Any]]] = {
    "load_agg_itl_estimate": (["expected"], ["average"]),
    "load_scale_cooldown_seconds": ([0.0, 120.0], [-1, math.inf]),
    "load_scale_down_min_completion_ratio": ([0.01, 1.0, None], [0, 1.01, math.nan]),
    "load_scale_down_spacing_request_factor": ([0.0, 10.0], [-0.5, math.inf]),
    "load_scale_down_hold_share_ticks": ([0.0, 100.0], [-0.01, 100.01, math.nan]),
    "throughput_rank_aware_capacity": ([True], ["sometimes"]),
    "throughput_require_eligible_capacity": ([True], ["sometimes"]),
    "throughput_target_utilization": ([0.01, 2.0], [0.0, 2.01, math.inf]),
    "throughput_mode": (["floor"], ["off"]),
}


def test_defaults_switch_every_knob_off():
    config = PlannerConfig()

    assert {name: getattr(config, name) for name in DEFAULTS} == DEFAULTS
    assert {name: getattr(SLAPlannerDefaults, name) for name in DEFAULTS} == DEFAULTS


def test_config_round_trips_through_a_dump_and_a_retune_sweep_base():
    config = PlannerConfig.model_validate({**FEEDFORWARD, **NON_DEFAULTS})
    dump = json.loads(config.model_dump_json())
    inner = PlannerConfig.model_validate(inner_planner_config(retune_sweep_base(dump)))

    assert {name: getattr(config, name) for name in NON_DEFAULTS} == NON_DEFAULTS
    assert PlannerConfig.model_validate(dump) == config
    # The inner planner of a live retune sweep candidate runs with the same
    # nine fields as the planner that asked for the sweep.
    assert {name: getattr(inner, name) for name in NON_DEFAULTS} == NON_DEFAULTS
    # At the defaults the base leaves the nine fields out: a Run on a Planner
    # image without them accepts it.
    default_base = retune_sweep_base(PlannerConfig().model_dump(mode="json"))
    assert DEFAULTS.keys().isdisjoint(default_base)


@pytest.mark.parametrize("field", sorted(DEFAULTS))
def test_field_range(field):
    accepted, rejected = RANGES[field]

    # Alone, next to the defaults: no field needs another one to be set.
    for value in accepted:
        assert getattr(PlannerConfig.model_validate({field: value}), field) == value
    for value in rejected:
        with pytest.raises(ValidationError, match=field):
            PlannerConfig.model_validate({field: value})


BOTH_LOOPS = "requires enable_throughput_scaling and enable_load_scaling"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"enable_throughput_scaling": False}, BOTH_LOOPS),
        ({"enable_load_scaling": False}, BOTH_LOOPS),
        ({"mode": "decode"}, "requires mode 'disagg' or 'agg'"),
        ({"optimization_target": "throughput"}, "requires optimization_target='sla'"),
        # The target is named first, whatever the two loop switches say.
        (
            {
                "optimization_target": "latency",
                "enable_load_scaling": False,
                "enable_throughput_scaling": False,
            },
            "requires optimization_target='sla'",
        ),
    ],
)
def test_feedforward_requirements(change, message):
    fields = {**FEEDFORWARD, **change}

    with pytest.raises(
        ValidationError, match=f"throughput_mode='feedforward' {message}"
    ):
        PlannerConfig.model_validate(fields)

    # Floor mode has none of them; feedforward also runs an aggregated fleet.
    PlannerConfig.model_validate({**fields, "throughput_mode": "floor"})
    PlannerConfig.model_validate({**FEEDFORWARD, "mode": "agg"})


@pytest.mark.parametrize("field", sorted(NON_DEFAULTS))
def test_knob_field_is_not_a_runtime_field(field):
    config = PlannerConfig.model_validate(FEEDFORWARD)
    value = "floor" if field == "throughput_mode" else NON_DEFAULTS[field]

    assert field not in RUNTIME_FIELDS
    with pytest.raises(ValueError, match=rf"unknown fields: \['{field}'\]"):
        candidate_config(config, {field: value})


@pytest.mark.parametrize(
    ("throughput", "load"), [(True, True), (True, False), (False, True)]
)
def test_retune_drops_a_policy_that_turns_a_loop_off_under_feedforward(
    throughput, load
):
    feedforward = PlannerConfig.model_validate(FEEDFORWARD)
    floor = PlannerConfig.model_validate({**FEEDFORWARD, "throughput_mode": "floor"})
    point = {"enable_throughput_scaling": throughput, "enable_load_scaling": load}

    error = scaling_point_error(point, feedforward)

    assert scaling_point_error(point, floor) is None
    if throughput and load:
        assert error is None
        assert candidate_config(feedforward, point).throughput_mode == "feedforward"
    else:
        assert error is not None and "throughput_mode 'feedforward'" in error
        # The pre-screen drops what activating the point would reject.
        with pytest.raises(ValueError, match="throughput_mode='feedforward' requires"):
            candidate_config(feedforward, point)
