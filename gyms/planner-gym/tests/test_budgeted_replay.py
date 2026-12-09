# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU admission includes workers still starting or draining in either pool."""

from types import SimpleNamespace

import pytest

pytest.importorskip("dynamo.planner.offline.replay_adapter")
from autoscaling_arena.runners.budgeted_replay import (  # noqa: E402
    BudgetedReplayPlannerAdapter,
)
from autoscaling_arena.worker_limits import WorkerLimits  # noqa: E402

from dynamo.planner.core.types import PlannerEffects, ScalingDecision  # noqa: E402
from dynamo.planner.offline.replay_adapter import ReplayPlannerAdapter  # noqa: E402

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


def admit(
    monkeypatch,
    *,
    budget,
    costs,
    current,
    draining=(0, 0),
    starting=(0, 0),
    desired,
    mode="disagg",
    targets=None,
):
    adapter = object.__new__(BudgetedReplayPlannerAdapter)
    adapter._feasible_targets = None if targets is None else frozenset(targets)
    adapter._config = SimpleNamespace(
        max_gpu_budget=budget,
        prefill_engine_num_gpu=costs[0],
        decode_engine_num_gpu=costs[1],
    )
    adapter._is_disagg = mode == "disagg"
    snapshot = {}
    for index, role in enumerate(("prefill", "decode")):
        snapshot[f"non_draining_{role}_count"] = current[index]
        snapshot[f"active_{role}_ids"] = list(range(current[index] - starting[index]))
        snapshot[f"starting_{role}_ids"] = list(
            range(current[index] - starting[index], current[index])
        )
        snapshot[f"draining_{role}_ids"] = list(
            range(current[index], current[index] + draining[index])
        )
    monkeypatch.setattr(
        ReplayPlannerAdapter,
        "_compute_scale_decision",
        lambda self, effects, result, now_s: effects.scale_to,
    )
    decision = adapter._compute_scale_decision(
        PlannerEffects(
            scale_to=ScalingDecision(num_prefill=desired[0], num_decode=desired[1])
        ),
        snapshot,
        5.0,
    )
    return (decision.num_prefill, decision.num_decode)


@pytest.mark.parametrize(
    "budget,costs,start,target,intermediate",
    [
        (128, (8, 8), (12, 4), (15, 1), (12, 1)),
        (80, (4, 8), (8, 6), (12, 4), (8, 4)),
        (112, (4, 8), (12, 8), (8, 10), (8, 8)),
        (16, (8, 8), (1, 1), (1, 1), (1, 1)),
        (12, (4, 8), (1, 1), (1, 1), (1, 1)),
    ],
)
def test_rebalance_waits_for_drain(
    monkeypatch, budget, costs, start, target, intermediate
):
    assert (
        admit(monkeypatch, budget=budget, costs=costs, current=start, desired=target)
        == intermediate
    )
    draining = tuple(max(0, old - new) for old, new in zip(start, intermediate))
    assert (
        admit(
            monkeypatch,
            budget=budget,
            costs=costs,
            current=intermediate,
            draining=draining,
            desired=target,
        )
        == intermediate
    )
    assert (
        admit(
            monkeypatch,
            budget=budget,
            costs=costs,
            current=intermediate,
            desired=target,
        )
        == target
    )


@pytest.mark.parametrize(
    "desired,admitted",
    [
        # Below the smallest feasible fleet, although it fits the budget: the
        # adapter answers with the closest feasible fleet.
        ((0, 1), (None, 2)),
        # A feasible fleet passes as it was requested.
        ((0, 3), (0, 3)),
        ((0, 2), (0, 2)),
    ],
)
def test_a_request_within_the_budget_is_held_to_the_feasible_fleets(
    monkeypatch, desired, admitted
):
    request = dict(budget=24, costs=(0, 8), current=(0, 2), desired=desired, mode="agg")
    assert admit(monkeypatch, targets=((0, 2), (0, 3)), **request) == admitted
    # Without feasible fleets the request is applied as before.
    assert admit(monkeypatch, **request) == desired


def test_a_disaggregated_request_between_feasible_fleets_keeps_what_they_allow(
    monkeypatch,
):
    # Two workers at least in total: one pool may not be emptied for the other.
    targets = {(p, d) for p in range(1, 4) for d in range(1, 4) if p + d <= 4}
    request = dict(budget=40, costs=(8, 8), current=(2, 2), targets=targets)
    assert admit(monkeypatch, desired=(0, 2), **request) == (1, 2)
    assert admit(monkeypatch, desired=(1, 3), **request) == (1, 3)


def test_starting_workers_consume_budget(monkeypatch):
    assert admit(
        monkeypatch,
        budget=80,
        costs=(4, 8),
        current=(8, 6),
        starting=(2, 1),
        desired=(12, 4),
    ) == (8, 4)


def test_partial_headroom_allows_only_affordable_additions(monkeypatch):
    assert admit(
        monkeypatch, budget=128, costs=(8, 8), current=(10, 4), desired=(15, 1)
    ) == (12, 1)


def test_aggregate_rebound_waits_for_drain(monkeypatch):
    assert admit(
        monkeypatch,
        budget=16,
        costs=(0, 8),
        current=(0, 1),
        draining=(0, 1),
        desired=(None, 2),
        mode="agg",
    ) == (None, 1)
    assert admit(
        monkeypatch,
        budget=16,
        costs=(0, 8),
        current=(0, 1),
        desired=(None, 2),
        mode="agg",
    ) == (None, 2)


def _fleets(budget, costs, minimum, maximum):
    return WorkerLimits(minimum, maximum).targets(
        topology="disagg",
        gpu_budget=budget,
        prefill_gpus=costs[0],
        decode_gpus=costs[1],
    )


def test_admitted_fleets_stay_within_the_runs_worker_limits(monkeypatch):
    def step(current, targets):
        return admit(
            monkeypatch,
            budget=128,
            costs=(8, 8),
            current=current,
            desired=(15, 1),
            targets=targets,
        )

    # Sixteen workers exactly and no free GPU: no step toward (15, 1) keeps
    # sixteen workers, so the fleet is held.
    assert step((12, 4), _fleets(128, (8, 8), 16, 16)) == (12, 4)
    # With two workers of slack the reduction goes as far as the floor allows
    # and continues as the drained GPUs become free.
    slack = _fleets(128, (8, 8), 14, 16)
    assert step((12, 4), slack) == (12, 2)
    assert step((12, 2), slack) == (14, 1)
    assert step((14, 1), slack) == (15, 1)


@pytest.mark.parametrize("budget,costs", [(40, (4, 8)), (72, (8, 8))])
def test_limits_at_the_pool_minimums_do_not_change_admission(
    monkeypatch, budget, costs
):
    targets = _fleets(budget, costs, 2, budget)
    compared = 0
    for current in targets:
        for desired in targets:
            for draining in ((0, 0), (1, 0), (0, 1), (2, 1)):
                resident = [n + extra for n, extra in zip(current, draining)]
                if sum(n * cost for n, cost in zip(resident, costs)) > budget:
                    continue
                request = {
                    "budget": budget,
                    "costs": costs,
                    "current": current,
                    "draining": draining,
                    "desired": desired,
                }
                assert admit(monkeypatch, **request, targets=targets) == admit(
                    monkeypatch, **request
                )
                compared += 1
    assert compared > 200
