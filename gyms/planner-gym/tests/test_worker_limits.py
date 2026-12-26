# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import yaml
from autoscaling_arena.match_config import (
    MatchConfigError,
    feasible_worker_targets,
    parse_match_config,
)
from autoscaling_arena.worker_limits import WorkerLimits, project_target

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]


def test_all_asymmetric_disagg_splits_are_allowed_with_unequal_gpu_costs():
    targets = WorkerLimits(2, 16).targets(
        topology="disagg", gpu_budget=124, prefill_gpus=4, decode_gpus=8
    )
    assert len(targets) == 120
    assert (1, 15) in targets and (15, 1) in targets and (1, 1) in targets
    assert (8, 9) not in targets
    for p in range(32):
        for d in range(32):
            applied = project_target((p, d), (1, 1), targets)
            assert applied in targets
            if (p, d) in targets:
                assert applied == (p, d)
    # At capacity, a one-pool scale-up cannot silently force the other pool down.
    assert project_target((15, 2), (15, 1), targets) == (15, 1)


def test_gpu_budget_still_constrains_the_total_worker_range():
    targets = WorkerLimits(2, 16).targets(
        topology="disagg", gpu_budget=16, prefill_gpus=8, decode_gpus=8
    )
    assert targets == ((1, 1),)
    agg = WorkerLimits(2, 16).targets(
        topology="agg", gpu_budget=128, prefill_gpus=0, decode_gpus=8
    )
    assert agg == tuple((0, n) for n in range(2, 17))


@pytest.mark.timeout(5)
def test_the_fleet_search_is_bounded_by_the_gpu_budget():
    # Without a budget bound this walks 10,000 x 10,000 pairs to return six.
    targets = WorkerLimits(1, 10_000).targets(
        topology="disagg", gpu_budget=4, prefill_gpus=1, decode_gpus=1
    )
    assert targets == ((1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (3, 1))


def test_the_fleet_search_skips_pairs_that_high_minimums_rule_out():
    # One fleet among 50,001 x 50,001 pairs of replica bounds.
    targets = WorkerLimits(1, 200_000).targets(
        topology="disagg",
        gpu_budget=100_000,
        prefill_gpus=1,
        decode_gpus=1,
        min_prefill=50_000,
        max_prefill=100_000,
        min_decode=50_000,
        max_decode=100_000,
    )
    assert targets == ((50_000, 50_000),)


@pytest.mark.parametrize("topology", ["agg", "disagg"])
def test_bounding_the_search_keeps_every_feasible_fleet(topology):
    limits = WorkerLimits(2, 9)
    for budget in range(1, 40):
        for prefill_gpus, decode_gpus in ((1, 1), (4, 8), (8, 4), (3, 5)):
            for caps in ({}, {"max_prefill": 3, "max_decode": 4, "min_decode": 2}):
                prefills = (
                    range(caps.get("min_prefill", 1), caps.get("max_prefill", 9) + 1)
                    if topology == "disagg"
                    else (0,)
                )
                expected = tuple(
                    (p, d)
                    for p in prefills
                    for d in range(
                        caps.get("min_decode", 1), caps.get("max_decode", 9) + 1
                    )
                    if 2 <= p + d <= 9 and p * prefill_gpus + d * decode_gpus <= budget
                )
                assert (
                    limits.targets(
                        topology=topology,
                        gpu_budget=budget,
                        prefill_gpus=prefill_gpus,
                        decode_gpus=decode_gpus,
                        **caps,
                    )
                    == expected
                )


@pytest.mark.parametrize("bounds", [(True, 16), (17, 16), (0, 16)])
def test_invalid_limits_are_rejected(bounds):
    with pytest.raises(ValueError):
        WorkerLimits(*bounds)


def disagg_config():
    path = (
        Path(__file__).resolve().parents[1]
        / "configs/match.controlled-disagg.example.yaml"
    )
    config = yaml.safe_load(path.read_text())
    config["backend"].update(
        gpu_budget=16, worker_limits={"min_total": 2, "max_total": 16}
    )
    config["backend"]["autoscalers"] = [
        {
            "name": "test",
            "type": "reactive",
            "start": {"prefill": 1, "decode": 1},
            "config": {
                "min_prefill": 1,
                "max_prefill": 15,
                "min_decode": 1,
                "max_decode": 15,
            },
        }
    ]
    return config


def test_match_requires_allocation_enforcement_before_relaxing_pool_maxima(tmp_path):
    config = disagg_config()
    resolved = parse_match_config(config, source_path=tmp_path / "match.yaml")
    assert (
        len(feasible_worker_targets(resolved.backend, resolved.backend.autoscalers[0]))
        == 120
    )
    del config["backend"]["worker_limits"]
    with pytest.raises(MatchConfigError, match="maximum fleet requires"):
        parse_match_config(config, source_path=tmp_path / "match.yaml")


def test_null_planner_role_minimums_fall_back_to_min_endpoint(tmp_path):
    config = disagg_config()
    config["backend"]["autoscalers"][0].update(type="planner", config={})
    resolved = parse_match_config(config, source_path=tmp_path / "match.yaml")
    backend = resolved.backend
    planner = backend.autoscalers[0]
    for planner_config, first in (
        ({"prefill_min_endpoint": None, "decode_min_endpoint": None}, (1, 1)),
        ({"min_endpoint": 2, "prefill_min_endpoint": None}, (2, 2)),
        ({"min_endpoint": 2, "decode_min_endpoint": 1}, (2, 1)),
    ):
        backend.planner_config.clear()
        backend.planner_config.update(planner_config)
        backend.planner_config.setdefault("decode_min_endpoint", None)
        assert feasible_worker_targets(backend, planner)[0] == first


@pytest.mark.parametrize(
    "bounds",
    [
        {"min_total": True, "max_total": 16},
        {"min_total": 17, "max_total": 16},
        {"min_total": 0, "max_total": 16},
        {"min_total": 3, "max_total": 16},
        {"min_total": 2, "max_total": 16, "typo": 1},
    ],
)
def test_invalid_limits_or_start_fail_before_replay(tmp_path, bounds):
    config = disagg_config()
    config["backend"]["worker_limits"] = bounds
    with pytest.raises(MatchConfigError):
        parse_match_config(config, source_path=tmp_path / "match.yaml")
