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

from dynamo.common.router_thresholds import DEFAULT_THRESHOLDS
from dynamo.llm import KvRouterConfig
from dynamo.router.simulation.config import (
    ROUTER_KNOB_DEFAULTS,
    ROUTER_PUBLIC_TO_LIVE,
    RouterRetuneConfig,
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


def test_retune_router_section_rejects_key() -> None:
    with pytest.raises(
        ValidationError, match=r"retune\.router\.ais_perf_model is not supported"
    ):
        RouterRetuneConfig.model_validate({"ais_perf_model": {"use": "engine"}})
