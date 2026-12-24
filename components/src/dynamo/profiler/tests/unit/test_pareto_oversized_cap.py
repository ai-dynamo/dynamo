# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest

from dynamo.profiler.aic.pareto_analysis import get_best_configs_for_target_load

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
