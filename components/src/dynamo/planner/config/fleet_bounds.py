# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How many fleets a whole-fleet scaling policy (``mpc_scaling``,
``agent_scaling``) may choose from."""

from __future__ import annotations

# Most fleets a policy enumerates; more means that its replica bounds and
# the GPU budget were left open.
MAX_POLICY_FLEETS = 100_000


def feasible_fleet_count(
    *,
    topology: str,
    gpu_budget: int,
    prefill_gpus: int,
    decode_gpus: int,
    min_prefill: int = 1,
    max_prefill: int | None = None,
    min_decode: int = 1,
    max_decode: int | None = None,
    min_total: int = 1,
    max_total: int | None = None,
) -> int:
    """The number of (prefill, decode) pairs within the worker and GPU
    limits, as ``agent_scaling.feasible_fleets`` enumerates them. Counting
    stops once it is above ``MAX_POLICY_FLEETS``."""
    if max_total is None:
        max_total = gpu_budget
    d_max = min(max_total, max_decode or max_total, gpu_budget // decode_gpus)
    prefills: range = range(1)
    if topology == "disagg":
        p_max = min(max_total, max_prefill or max_total, gpu_budget // prefill_gpus)
        prefills = range(min_prefill, p_max + 1)
    count = 0
    for prefill in prefills:
        highest = min(
            d_max,
            max_total - prefill,
            (gpu_budget - prefill * prefill_gpus) // decode_gpus,
        )
        count += max(0, highest - max(min_decode, min_total - prefill) + 1)
        if count > MAX_POLICY_FLEETS:
            break
    return count


__all__ = ["MAX_POLICY_FLEETS", "feasible_fleet_count"]
