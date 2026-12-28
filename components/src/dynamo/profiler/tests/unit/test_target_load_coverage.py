# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest

from dynamo.profiler.aic.pareto_analysis import get_best_configs_for_target_load

pytestmark = [pytest.mark.gpu_0, pytest.mark.unit, pytest.mark.pre_merge]


def test_capped_throughput_uses_only_replicas_that_fit():
    profiles = pd.DataFrame(
        {
            "num_total_gpus": [16, 4],
            "seq/s": [35.0, 10.0],
            "tokens/s/gpu": [180.0, 200.0],
            "tpot": [30.0, 30.0],
        }
    )
    best = get_best_configs_for_target_load(
        profiles, "tpot", 50.0, target_request_rate=31.0, max_total_gpus=8, top_n=1
    ).iloc[0]

    assert best["num_total_gpus"] == 4
    assert best["tokens/s/gpu_cluster"] == pytest.approx(200.0)
    assert best["load_served_pct"] == pytest.approx(64.5)  # 20 of 31 requests/s


def test_capped_concurrency_reports_used_gpus(caplog):
    profiles = pd.DataFrame(
        {"num_total_gpus": [3], "concurrency": [32], "tokens/s/gpu": [50], "tpot": [30]}
    )
    best = get_best_configs_for_target_load(
        profiles, "tpot", 50.0, target_concurrency=33, max_total_gpus=5
    ).iloc[0]

    assert best["load_served_pct"] == pytest.approx(97.0)
    assert "uses 3 GPUs" in caplog.text


def test_no_replica_fits_budget(caplog):
    profiles = pd.DataFrame(
        {"num_total_gpus": [4], "seq/s": [10], "tokens/s/gpu": [50], "tpot": [30]}
    )
    best = get_best_configs_for_target_load(
        profiles, "tpot", 50.0, target_request_rate=11.0, max_total_gpus=2
    ).iloc[0]

    assert best["load_served_pct"] == 0
    assert best["tokens/s/gpu_cluster"] == 0
    assert "No replica fits the 2-GPU budget" in caplog.text
