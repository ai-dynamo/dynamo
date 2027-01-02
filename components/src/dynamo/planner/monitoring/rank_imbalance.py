# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Straggler measure: how uneven the load is across the DP ranks of a worker."""

from dataclasses import dataclass
from typing import Callable, Mapping, Optional

from dynamo.common.forward_pass_metrics import ForwardPassMetrics


@dataclass(frozen=True)
class RankImbalance:
    worst: float
    mean: float
    workers: int


def prefill_load(fpm: ForwardPassMetrics) -> float:
    return float(fpm.scheduled_requests.sum_prefill_tokens)


def decode_load(fpm: ForwardPassMetrics) -> float:
    return float(fpm.scheduled_requests.sum_decode_kv_tokens)


def rank_imbalance(
    stats: Mapping[tuple[str, int], ForwardPassMetrics],
    load_of: Callable[[ForwardPassMetrics], float],
) -> Optional[RankImbalance]:
    """(busiest rank - mean) / mean per worker, summarized over workers.

    Returns None when no worker can be judged: fewer than two ranks, a
    heartbeat frame (wall_time == 0), or no load at all.
    """
    by_worker: dict[str, list[ForwardPassMetrics]] = {}
    for (worker_id, _rank), fpm in stats.items():
        by_worker.setdefault(worker_id, []).append(fpm)

    values: list[float] = []
    for frames in by_worker.values():
        if len(frames) < 2 or any(f.wall_time == 0.0 for f in frames):
            continue
        loads = [load_of(f) for f in frames]
        avg = sum(loads) / len(loads)
        if avg <= 0:
            continue
        values.append((max(loads) - avg) / avg)

    if not values:
        return None
    return RankImbalance(
        worst=max(values), mean=sum(values) / len(values), workers=len(values)
    )
