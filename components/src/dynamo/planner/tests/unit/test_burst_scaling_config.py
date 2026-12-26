# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``PlannerConfig.burst_scaling``: defaults, serialization and validation."""

import pytest
from pydantic import ValidationError

from dynamo.planner.config.planner_config import BurstScalingConfig, PlannerConfig
from dynamo.planner.reconfiguration import candidate_config

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]


def _config(**fields) -> PlannerConfig:
    return PlannerConfig.model_validate(
        {"mode": "agg", "optimization_target": "sla", **fields}
    )


def test_everything_is_off_by_default():
    burst = _config().burst_scaling
    assert not burst.enabled
    assert not burst.throughput.peak_demand and not burst.throughput.sla_feedback
    assert burst.throughput.peak_demand_window_seconds == 10.0
    assert not burst.load.scale_down_floor
    assert not burst.load.observed_latency


def test_default_block_is_not_serialized():
    assert "burst_scaling" not in _config().model_dump()
    assert "burst_scaling" not in _config().model_dump_json()
    dumped = _config(burst_scaling={"throughput": {"peak_demand": True}}).model_dump()
    assert dumped["burst_scaling"]["throughput"]["peak_demand"] is True
    assert PlannerConfig.model_validate(dumped).burst_scaling.throughput.peak_demand


@pytest.mark.parametrize(
    "block",
    [
        {"throughput": {"peak_demand": True}},
        {"throughput": {"sla_feedback": True}},
        {"load": {"scale_down_floor": True}},
        {"load": {"observed_latency": True}},
    ],
)
def test_options_that_read_the_frontend_series(block):
    burst = _config(burst_scaling=block).burst_scaling
    assert burst.enabled


def test_unknown_option_is_rejected():
    with pytest.raises(ValidationError, match="peak_demnd"):
        _config(burst_scaling={"throughput": {"peak_demnd": True}})


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("throughput", "peak_demand_window_seconds", 12.0),  # not whole scrapes
        ("throughput", "peak_demand_window_seconds", 5.0),  # a rate needs two
        ("load", "observed_latency_window_seconds", 10.0),  # a share needs three
        ("load", "scale_down_floor_window_seconds", 7.5),
    ],
)
def test_windows_must_be_whole_scrapes(section, field, value):
    block = {
        "throughput": {"peak_demand": True},
        "load": {"scale_down_floor": True, "observed_latency": True},
    }
    block[section][field] = value
    with pytest.raises(ValidationError, match="scrape interval"):
        _config(burst_scaling=block)


def test_windows_follow_the_configured_scrape_interval():
    block = {
        "signals": {"scrape_interval_seconds": 15.0},
        "throughput": {"peak_demand": True, "peak_demand_window_seconds": 30.0},
    }
    assert _config(burst_scaling=block).burst_scaling.enabled
    block["throughput"]["peak_demand_window_seconds"] = 10.0
    with pytest.raises(ValidationError, match="15 s scrape interval"):
        _config(burst_scaling=block)


def test_windows_of_options_that_are_off_are_not_checked():
    block = {"throughput": {"peak_demand_window_seconds": 12.0}}
    assert not _config(burst_scaling=block).burst_scaling.enabled


def test_feedback_bounds_are_ordered():
    with pytest.raises(ValidationError, match="sla_feedback_miss_low"):
        BurstScalingConfig.model_validate(
            {"throughput": {"sla_feedback_miss_low": 0.2}}
        )
    with pytest.raises(ValidationError, match="sla_feedback_max_utilization"):
        BurstScalingConfig.model_validate(
            {"throughput": {"sla_feedback_max_utilization": 0.4}}
        )


def test_feedback_lower_bound_is_not_above_the_resolved_upper_bound():
    feedback = {"throughput": {"sla_feedback": True}}
    # The upper bound defaults to throughput_target_utilization: with the
    # default lower bound of 0.5 a miss would raise the utilization.
    with pytest.raises(ValidationError, match="sla_feedback_min_utilization"):
        _config(throughput_target_utilization=0.3, burst_scaling=feedback)
    low = {"throughput": {"sla_feedback": True, "sla_feedback_min_utilization": 0.2}}
    assert _config(throughput_target_utilization=0.3, burst_scaling=low)
    wide = {"throughput": {"sla_feedback": True, "sla_feedback_max_utilization": 0.9}}
    assert _config(throughput_target_utilization=0.3, burst_scaling=wide)
    # Not checked while the feedback is off.
    off = {"throughput": {"peak_demand": True}}
    assert _config(throughput_target_utilization=0.3, burst_scaling=off)


def test_other_optimization_targets_are_rejected():
    block = {"load": {"scale_down_floor": True}}
    for target in ("throughput", "latency"):
        with pytest.raises(ValidationError, match="optimization_target='sla'"):
            _config(optimization_target=target, burst_scaling=block)
        assert not _config(optimization_target=target).burst_scaling.enabled


def test_router_metrics_source_is_rejected():
    with pytest.raises(ValidationError, match="throughput_metrics_source='frontend'"):
        _config(
            throughput_metrics_source="router",
            burst_scaling={"throughput": {"peak_demand": True}},
        )
    # Nothing reads the frontend series: any source will do.
    assert not _config(throughput_metrics_source="router").burst_scaling.enabled


def test_retune_is_rejected_while_an_option_is_on():
    retune = {"interval_seconds": 21600, "router": "default"}
    assert _config(retune=retune).retune is not None
    with pytest.raises(ValidationError, match="not supported together with retune"):
        _config(retune=retune, burst_scaling={"load": {"scale_down_floor": True}})


def test_runtime_update_keeps_the_section_as_written():
    # The runtime configuration API revalidates a dump of the config.
    plain = candidate_config(_config(), {"min_endpoint": 2})
    assert plain.min_endpoint == 2 and not plain.burst_scaling.enabled

    burst = {"load": {"scale_down_floor": True, "scale_down_floor_quantile": 0.9}}
    updated = candidate_config(_config(burst_scaling=burst), {"min_endpoint": 2})
    assert updated.min_endpoint == 2
    assert updated.burst_scaling.load.scale_down_floor
    assert updated.burst_scaling.load.scale_down_floor_quantile == 0.9


def test_runtime_update_cannot_change_the_section():
    with pytest.raises(ValueError, match="burst_scaling"):
        candidate_config(
            _config(), {"burst_scaling": {"load": {"scale_down_floor": True}}}
        )
