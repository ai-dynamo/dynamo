# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402
# Optional-dependency preflight must run before the simulation imports.

"""The classification of every KV router policy parameter for retune."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

pytest.importorskip(
    "aisim.sweeper",
    reason="AI Simulate is an optional Dynamo simulation dependency",
)

from dynamo.common.router_thresholds import DEFAULT_THRESHOLDS, ROUTER_PUBLIC_TO_LIVE
from dynamo.llm import KvRouterConfig
from dynamo.router.simulation.config import (
    ROUTER_KNOB_DEFAULTS,
    RouterPredictionConfig,
    RouterRecommendationConfig,
    RouterRetuneConfig,
    RouterSearchSpace,
)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.planner,
]


def test_retune_domain_matches_live_policy() -> None:
    parameters = KvRouterConfig().policy_parameters("aggregated")
    assert parameters == DEFAULT_THRESHOLDS
    assert set(parameters) == set(ROUTER_PUBLIC_TO_LIVE.values())
    assert ROUTER_KNOB_DEFAULTS.keys() == ROUTER_PUBLIC_TO_LIVE.keys()
    for key, value in parameters.items():
        assert value in ROUTER_KNOB_DEFAULTS[key]


@pytest.mark.parametrize(
    "invalid",
    [
        {"cache_threshold": 1.1},
        {"balance_rel_threshold": 0.9},
        {"balance_abs_threshold": 0.5},
        {"overlap_score_credit": 1.0},
    ],
)
def test_reject_invalid_threshold(invalid):
    with pytest.raises(ValidationError):
        RouterRetuneConfig.model_validate(invalid)


_LINEAR_POLICY_KNOBS = (
    "overlap_score_credit",
    "prefill_load_scale",
    "temperature",
    "router_temperature",
    "overlap_score_credit_decay",
    "decode_active_request_weight",
)


@pytest.mark.parametrize(
    "schema",
    [
        RouterPredictionConfig,
        RouterRecommendationConfig,
        RouterRetuneConfig,
        RouterSearchSpace,
    ],
)
@pytest.mark.parametrize("knob", _LINEAR_POLICY_KNOBS)
def test_router_sections_name_the_thresholds_for_a_linear_policy_knob(
    schema, knob
) -> None:
    with pytest.raises(
        ValidationError,
        match=(
            f"{knob} belongs to the dynamo-linear-cost-fn policy; the default "
            "two-tier policy is tuned with cache_threshold, balance_abs_threshold "
            "and balance_rel_threshold"
        ),
    ):
        schema.model_validate({"policy": "kv_router", knob: 1.0})


def test_router_section_names_every_linear_policy_knob_it_sets() -> None:
    with pytest.raises(
        ValidationError,
        match=(
            "overlap_score_credit, prefill_load_scale and temperature belong to "
            "the dynamo-linear-cost-fn policy"
        ),
    ):
        RouterPredictionConfig.model_validate(
            {
                "policy": "kv_router",
                "temperature": 0.0,
                "prefill_load_scale": 1.0,
                "overlap_score_credit": 1.0,
            }
        )


def test_retune_router_section_rejects_key() -> None:
    with pytest.raises(
        ValidationError, match=r"retune\.router\.ais_perf_model is not supported"
    ):
        RouterRetuneConfig.model_validate({"ais_perf_model": {"use": "engine"}})
