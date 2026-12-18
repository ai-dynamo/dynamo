# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How many fleets a whole-fleet scaling policy (``mpc_scaling``,
``agent_scaling``) may choose from."""

from __future__ import annotations

from typing import Any, Iterator

# Most fleets a policy enumerates; more means that its replica bounds and
# the GPU budget were left open.
MAX_POLICY_FLEETS = 100_000


def feasible_decodes(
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
) -> Iterator[tuple[int, range]]:
    """For each prefill count that a fleet within the worker and GPU limits
    can have, the decode counts that make such a fleet with it.

    An aggregated deployment has no prefill pool: its prefill count is 0.
    Only prefill counts that leave room for ``min_decode`` workers are
    visited, so wide replica bounds under a small GPU budget cost nothing.
    """
    if max_total is None:
        max_total = gpu_budget
    d_max = min(max_total, max_decode or max_total, gpu_budget // decode_gpus)
    prefills = range(1)
    if topology == "disagg":
        p_max = min(
            max_total - min_decode,
            max_prefill or max_total,
            (gpu_budget - min_decode * decode_gpus) // prefill_gpus,
        )
        prefills = range(max(min_prefill, min_total - d_max), p_max + 1)
    for prefill in prefills:
        highest = min(
            d_max,
            max_total - prefill,
            (gpu_budget - prefill * prefill_gpus) // decode_gpus,
        )
        yield prefill, range(max(min_decode, min_total - prefill), highest + 1)


def feasible_fleet_count(**limits: Any) -> int:
    """The number of (prefill, decode) pairs within the worker and GPU
    limits (the arguments of ``feasible_decodes``). Counting stops once it
    is above ``MAX_POLICY_FLEETS``."""
    count = 0
    for _, decodes in feasible_decodes(**limits):
        count += len(decodes)
        if count > MAX_POLICY_FLEETS:
            break
    return count


__all__ = ["MAX_POLICY_FLEETS", "feasible_decodes", "feasible_fleet_count"]
