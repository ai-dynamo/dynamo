# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load-match selection across serving modes and backends."""

from unittest.mock import Mock

import pandas as pd
import pytest

from dynamo.profiler.aic.cli_main import _execute_tasks
from dynamo.profiler.aic.task_v2 import Task

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.planner,
    pytest.mark.aiconfigurator,
]


def _task(
    mode: str, gpus: int, throughput: float, *, backend: str = "vllm", tpot: float = 10
) -> Task:
    """Supply one measured point per experiment, with ten output tokens per request."""
    task = Mock(spec=Task)
    task.serving_mode = mode
    task.primary_backend_name = backend
    task.total_gpus = 8
    task.tpot = 20
    task.request_latency = None
    task.run.return_value = pd.DataFrame(
        [
            {
                "ttft": 50,
                "tpot": tpot,
                "tokens/s/user": 1000 / tpot,
                "tokens/s/gpu": throughput,
                "seq/s": throughput * gpus / 10,
                "concurrency": gpus * 10,
                "num_total_gpus": gpus,
            }
        ]
    )
    return task


@pytest.mark.parametrize("target", ["target_request_rate", "target_concurrency"])
def test_exact_budget_is_a_full_fit(target: str) -> None:
    tasks = {"agg": _task("agg", 1, 100), "disagg": _task("disagg", 8, 100)}
    chosen, configs, _, throughputs, _, _ = _execute_tasks(
        tasks, mode="default", max_total_gpus=8, **{target: 10}
    )
    assert chosen == "agg"
    assert configs[chosen].iloc[0]["total_gpus_needed"] == 1
    assert throughputs == {"agg": 100, "disagg": 100}


def test_full_fit_beats_capped_deployment() -> None:
    # Even two four-GPU replicas can only serve 16 req/s.
    tasks = {"agg": _task("agg", 1, 100), "disagg": _task("disagg", 4, 20)}
    chosen, configs, *_ = _execute_tasks(
        tasks, mode="default", max_total_gpus=8, target_request_rate=25
    )
    assert chosen == "agg"
    assert configs["disagg"].iloc[0]["total_gpus_needed"] == 8


def test_all_capped_compare_effective_throughput() -> None:
    # Six GPUs at 100 tokens/s/GPU serve more than eight at 70.
    tasks = {"agg": _task("agg", 1, 70), "disagg": _task("disagg", 3, 100)}
    chosen, _, _, throughputs, latencies, _ = _execute_tasks(
        tasks, mode="default", max_total_gpus=8, target_request_rate=100
    )
    assert chosen == "disagg"
    assert throughputs == {"agg": 70, "disagg": 75}
    assert latencies[chosen]["load_served_pct"] == pytest.approx(50.0)


def test_merge_ranks_before_truncating_and_preserves_winning_backend() -> None:
    tasks = {
        "agg_vllm": _task("agg", 4, 200),
        "agg_sglang": _task("agg", 1, 100, backend="sglang"),
        "disagg_vllm": _task("disagg", 8, 300),
    }
    chosen, configs, _, _, latencies, _ = _execute_tasks(
        tasks, mode="default", top_n=1, max_total_gpus=8, target_request_rate=10
    )
    assert chosen == "agg"
    assert configs[chosen]["_task_key"].tolist() == ["agg_sglang"]
    assert latencies[chosen]["total_gpus_needed"] == 1


def test_merge_prefers_full_fit_when_only_one_backend_is_capped() -> None:
    tasks = {
        "agg_vllm": _task("agg", 3, 150),
        "agg_sglang": _task("agg", 2, 90, backend="sglang"),
        "disagg_vllm": _task("disagg", 8, 85),
    }
    # At concurrency 75 the three-GPU replica would need nine GPUs. The two
    # remaining options both need eight, so throughput breaks the tie.
    chosen, configs, _, _, latencies, _ = _execute_tasks(
        tasks, mode="default", max_total_gpus=8, target_concurrency=75
    )
    assert chosen == "agg"
    assert configs[chosen].iloc[0]["_task_key"] == "agg_sglang"
    assert latencies[chosen]["replicas_needed"] == 4
    assert "load_served_pct" not in latencies[chosen]


def test_merged_latencies_follow_the_winning_row_within_a_backend() -> None:
    # Both rows miss the TPOT limit. The backend ranks the closest first,
    # but the throughput merge promotes the faster configuration.
    agg = _task("agg", 1, 100, tpot=21)
    agg.run.return_value = pd.concat(
        [
            agg.run.return_value.assign(parallel="tp1", ttft=44, request_latency=233),
            _task("agg", 2, 200, tpot=30).run.return_value.assign(
                parallel="tp2", ttft=55, request_latency=325
            ),
        ],
        ignore_index=True,
    )
    tasks = {
        "agg_vllm": agg,
        "agg_sglang": _task("agg", 1, 45, backend="sglang", tpot=26),
        "disagg_vllm": _task("disagg", 2, 50, tpot=25),
    }
    chosen, configs, _, _, latencies, _ = _execute_tasks(tasks, mode="default")
    assert chosen == "agg"
    assert configs[chosen].iloc[0]["parallel"] == "tp2"
    assert latencies[chosen] == {"ttft": 55, "tpot": 30, "request_latency": 325}


def test_sla_fallback_cannot_displace_feasible_result() -> None:
    tasks = {"agg": _task("agg", 1, 100, tpot=30), "disagg": _task("disagg", 2, 100)}
    chosen, *_ = _execute_tasks(
        tasks, mode="default", max_total_gpus=8, target_request_rate=10
    )
    assert chosen == "disagg"


def test_request_latency_takes_precedence_for_sla_fallbacks() -> None:
    tasks = {"agg": _task("agg", 1, 100), "disagg": _task("disagg", 2, 100)}
    for task, latency in zip(tasks.values(), (300, 210), strict=True):
        task.request_latency = 200
        task.run.return_value["request_latency"] = latency

    chosen, *_ = _execute_tasks(
        tasks, mode="default", max_total_gpus=8, target_request_rate=10
    )
    assert chosen == "disagg"


def test_default_search_still_maximizes_throughput() -> None:
    tasks = {"agg": _task("agg", 1, 100), "disagg": _task("disagg", 8, 200)}
    chosen, *_ = _execute_tasks(tasks, mode="default")
    assert chosen == "disagg"
