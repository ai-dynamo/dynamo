# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Enforce the replay GPU budget during worker startup and graceful draining."""

import logging
from dataclasses import replace
from typing import Any

from dynamo.planner.core.types import PlannerEffects, ScalingDecision
from dynamo.planner.offline.replay_adapter import ReplayPlannerAdapter

logger = logging.getLogger(__name__)


class BudgetedReplayPlannerAdapter(ReplayPlannerAdapter):
    """Admit scale-ups only against GPUs already free in the native snapshot.

    A lower desired replica count does not release GPUs until those workers
    finish draining. Constrain effects before the parent records its targets
    and scaling events, so subsequent observations and GPU accounting describe
    the admitted transition.

    ``feasible_targets`` are the fleets the run allows, and every admitted
    fleet is one of them: a reduction is applied only as far as they allow
    until the growth it makes room for can start. Without them a requested
    reduction is always applied in full.
    """

    def __init__(self, *args, feasible_targets=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._feasible_targets = (
            None if feasible_targets is None else frozenset(feasible_targets)
        )

    def _compute_scale_decision(
        self, effects: PlannerEffects, result: dict[str, Any], now_s: float
    ) -> tuple[int | None, int | None]:
        budget = self._config.max_gpu_budget
        if budget >= 0 and effects.scale_to is not None:
            roles = ("prefill", "decode") if self._is_disagg else ("decode",)
            current = {role: result[f"non_draining_{role}_count"] for role in roles}
            costs = {
                role: getattr(self._config, f"{role}_engine_num_gpu") for role in roles
            }
            allocated = sum(
                costs[role]
                * len(
                    set().union(
                        *(
                            result[f"{state}_{role}_ids"]
                            for state in ("active", "starting", "draining")
                        )
                    )
                )
                for role in roles
            )
            if allocated > budget:
                raise ValueError(
                    f"native replay allocation {allocated} exceeds GPU budget {budget}"
                )
            requested = {
                role: getattr(effects.scale_to, f"num_{role}") for role in roles
            }
            desired = {
                role: current[role] if requested[role] is None else requested[role]
                for role in roles
            }
            additions = sum(
                max(0, desired[role] - current[role]) * costs[role] for role in roles
            )
            allowed = self._feasible_targets
            p_current = current.get("prefill", 0)
            p_desired = desired.get("prefill", 0)
            d_current, d_desired = current["decode"], desired["decode"]
            if allocated + additions > budget or (
                # A request that fits the budget is still held to the run's
                # feasible fleets. Match Config runs project every request
                # onto them first; a direct replay call does not.
                allowed is not None
                and (p_desired, d_desired) not in allowed
            ):
                # Growing either pool can use only current headroom, never
                # capacity promised by a reduction. The closest admissible
                # fleet keeps a requested reduction wherever the run's
                # feasible fleets allow it.
                headroom = budget - allocated
                candidates = (
                    (p, d)
                    for p in range(
                        min(p_current, p_desired), max(p_current, p_desired) + 1
                    )
                    for d in range(
                        min(d_current, d_desired), max(d_current, d_desired) + 1
                    )
                    if max(0, p - p_current) * costs.get("prefill", 0)
                    + max(0, d - d_current) * costs["decode"]
                    <= headroom
                    and (allowed is None or (p, d) in allowed)
                )
                p, d = min(
                    candidates,
                    key=lambda pair: (
                        (pair[0] - p_desired) ** 2 + (pair[1] - d_desired) ** 2,
                        sum(pair),
                        pair,
                    ),
                    default=(p_current, d_current),
                )
                logger.info(
                    "GPU budget or feasible fleets changed the request at t=%s: requested=%s admitted=%s allocated=%s budget=%s",
                    now_s,
                    desired,
                    (p, d),
                    allocated,
                    budget,
                )
                effects = replace(
                    effects,
                    scale_to=ScalingDecision(
                        num_prefill=p if self._is_disagg else None, num_decode=d
                    ),
                )
        return super()._compute_scale_decision(effects, result, now_s)
