# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rank-imbalance (straggler) measure over per-rank ForwardPassMetrics."""

import pytest

from dynamo.common.forward_pass_metrics import (
    ForwardPassMetrics,
    ScheduledRequestMetrics,
)
from dynamo.planner.monitoring.rank_imbalance import (
    decode_load,
    prefill_load,
    rank_imbalance,
)

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]


def _fpm(worker, rank, prefill=0, decode_kv=0, wall=0.1):
    return (worker, rank), ForwardPassMetrics(
        worker_id=worker,
        dp_rank=rank,
        wall_time=wall,
        scheduled_requests=ScheduledRequestMetrics(
            sum_prefill_tokens=prefill, sum_decode_kv_tokens=decode_kv
        ),
    )


def _stats(*items):
    return dict(items)


def test_equal_load_is_zero():
    stats = _stats(_fpm("w", 0, prefill=100), _fpm("w", 1, prefill=100))
    result = rank_imbalance(stats, prefill_load)
    assert result is not None
    assert result.worst == pytest.approx(0.0)


def test_busiest_rank_above_mean():
    stats = _stats(_fpm("w", 0, prefill=300), _fpm("w", 1, prefill=100))
    result = rank_imbalance(stats, prefill_load)
    assert result is not None
    assert result.worst == pytest.approx(0.5)
    assert result.workers == 1


def test_decode_uses_kv_tokens():
    stats = _stats(_fpm("w", 0, decode_kv=900), _fpm("w", 1, decode_kv=300))
    result = rank_imbalance(stats, decode_load)
    assert result is not None
    assert result.worst == pytest.approx(0.5)


def test_workers_are_judged_separately():
    stats = _stats(
        _fpm("a", 0, prefill=100),
        _fpm("a", 1, prefill=100),
        _fpm("b", 0, prefill=300),
        _fpm("b", 1, prefill=100),
    )
    result = rank_imbalance(stats, prefill_load)
    assert result is not None
    assert result.worst == pytest.approx(0.5)
    assert result.mean == pytest.approx(0.25)
    assert result.workers == 2


def test_single_rank_is_unavailable():
    assert rank_imbalance(_stats(_fpm("w", 0, prefill=100)), prefill_load) is None


def test_heartbeat_frame_is_unavailable():
    stats = _stats(_fpm("w", 0, prefill=300), _fpm("w", 1, wall=0.0))
    assert rank_imbalance(stats, prefill_load) is None


def test_no_load_is_unavailable():
    stats = _stats(_fpm("w", 0), _fpm("w", 1))
    assert rank_imbalance(stats, prefill_load) is None


def test_empty_is_unavailable():
    assert rank_imbalance({}, prefill_load) is None
