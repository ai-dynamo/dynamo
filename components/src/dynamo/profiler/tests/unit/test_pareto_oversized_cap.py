# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest

from dynamo.profiler.aic.pareto_analysis import (
    _get_best_configs_under_constraint,
    get_best_configs_for_target_load,
)

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
]


def test_get_best_configs_for_target_load_excludes_oversized_layouts():
    df = pd.DataFrame(
        [
            {
                "parallel": "tp4",
                "num_total_gpus": 4,
                "seq/s": 10.0,
                "tokens/s/gpu": 200.0,
                "tpot": 30.0,
            },
            {
                "parallel": "tp16",
                "num_total_gpus": 16,
                "seq/s": 35.0,
                "tokens/s/gpu": 180.0,
                "tpot": 30.0,
            },
        ]
    )
    res = get_best_configs_for_target_load(
        pareto_df=df,
        constraint_col="tpot",
        constraint_value=50.0,
        target_request_rate=40.0,
        max_total_gpus=8,
        group_by="parallel",
    )
    assert not res.empty
    assert (res["total_gpus_needed"] <= 8).all()
    assert res.iloc[0]["parallel"] == "tp4"
    assert res.iloc[0]["replicas_needed"] == 2
    assert res.iloc[0]["tokens/s/gpu_cluster"] == pytest.approx(200.0)

    oversized_only = df[df["parallel"] == "tp16"].copy()
    res_empty = get_best_configs_for_target_load(
        pareto_df=oversized_only,
        constraint_col="tpot",
        constraint_value=50.0,
        target_request_rate=40.0,
        max_total_gpus=8,
        group_by="parallel",
    )
    assert res_empty.empty


def test_get_best_configs_for_target_load_filters_oversized_before_sla_fallback():
    # Case 1: only oversized layout meets SLA; feasible layout must be returned as fallback.
    df_mixed = pd.DataFrame(
        [
            {
                "parallel": "tp4",
                "num_total_gpus": 4,
                "seq/s": 10.0,
                "tokens/s/gpu": 200.0,
                "tpot": 60.0,
            },
            {
                "parallel": "tp16",
                "num_total_gpus": 16,
                "seq/s": 35.0,
                "tokens/s/gpu": 300.0,
                "tpot": 25.0,
            },
        ]
    )
    res_mixed = get_best_configs_for_target_load(
        pareto_df=df_mixed,
        constraint_col="tpot",
        constraint_value=50.0,
        target_request_rate=40.0,
        max_total_gpus=8,
        group_by="parallel",
    )
    assert not res_mixed.empty
    assert (res_mixed["num_total_gpus"] <= 8).all()
    assert res_mixed.iloc[0]["parallel"] == "tp4"

    # Case 2: neither layout meets SLA; SLA fallback must still exclude oversized layouts.
    df_all_exceed = df_mixed.copy()
    df_all_exceed.loc[df_all_exceed["parallel"] == "tp16", "tpot"] = 55.0
    res_fallback = get_best_configs_for_target_load(
        pareto_df=df_all_exceed,
        constraint_col="tpot",
        constraint_value=50.0,
        target_request_rate=40.0,
        max_total_gpus=8,
        group_by="parallel",
    )
    assert not res_fallback.empty
    assert (res_fallback["num_total_gpus"] <= 8).all()
    assert res_fallback.iloc[0]["parallel"] == "tp4"


def test_get_best_configs_under_constraint_excludes_oversized_layouts():
    # Oversized layout meets SLA while feasible layout exceeds SLA:
    # default picker must filter oversized layouts before SLA filtering.
    df = pd.DataFrame(
        [
            {
                "parallel": "tp4",
                "num_total_gpus": 4,
                "tokens/s/gpu": 200.0,
                "tpot": 60.0,
            },
            {
                "parallel": "tp16",
                "num_total_gpus": 16,
                "tokens/s/gpu": 300.0,
                "tpot": 25.0,
            },
        ]
    )
    res = _get_best_configs_under_constraint(
        total_gpus=8,
        pareto_df=df,
        target_value=50.0,
        constraint_col="tpot",
        top_n=1,
        group_by="parallel",
    )
    assert not res.empty
    assert (res["num_total_gpus"] <= 8).all()
    assert res.iloc[0]["parallel"] == "tp4"
    assert res.iloc[0]["tokens/s/gpu_cluster"] == pytest.approx(200.0)

    oversized_only = df[df["parallel"] == "tp16"].copy()
    res_empty = _get_best_configs_under_constraint(
        total_gpus=8,
        pareto_df=oversized_only,
        target_value=50.0,
        constraint_col="tpot",
        top_n=1,
        group_by="parallel",
    )
    assert res_empty.empty
