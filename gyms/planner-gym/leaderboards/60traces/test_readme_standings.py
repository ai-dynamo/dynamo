# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The standings in the gym's README are those of the saved runs."""

import csv
import math
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent
GYM = ROOT.parents[1]
pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]

PLANNERS = (
    "Dynamo-planner",
    "Dynamo-MPC",
    "Dynamo-Agent",
    "Dynamo-RL",
    "Static",
    "KEDA",
    "Reactive",
)
TOPOLOGIES = {"aggregated": "Aggregated", "disaggregated": "Disaggregated"}
ROW = re.compile(
    r"^\| ([\d.]+) \| ([^|]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+)% \| ([\d,.]+) \|$",
    re.MULTILINE,
)


def table(name):
    with open(ROOT / name, newline="") as file:
        return list(csv.DictReader(file))


def standings(topology):
    """Rank as the report does: ties share the average rank and the win."""
    cases = {}
    for run in table(f"{topology}-runs.csv"):
        assert run["status"] == "completed"
        cases.setdefault(run["case_id"], {})[run["planner"]] = run
    assert len(cases) == 30 and all(set(row) == set(PLANNERS) for row in cases.values())
    ranks = {planner: [] for planner in PLANNERS}
    wins = dict.fromkeys(PLANNERS, 0.0)
    for row in cases.values():
        scores = {p: float(run["goodput_per_gpu"]) for p, run in row.items()}
        for planner, score in scores.items():
            better = sum(other > score for other in scores.values())
            same = sum(other == score for other in scores.values())
            ranks[planner].append(better + (same + 1) / 2)
            if not better:
                wins[planner] += 1 / same
    rows = []
    for planner in PLANNERS:
        good = [float(row[planner]["good_rate"]) for row in cases.values()]
        hours = [float(row[planner]["gpu_hours"]) for row in cases.values()]
        rows.append(
            (
                math.fsum(ranks[planner]) / 30,
                planner,
                wins[planner],
                math.fsum(good) / 30,
                math.fsum(hours),
            )
        )
    rows.sort()
    return [
        (
            position([row[0] for row in rows], rank),
            planner,
            f"{rank:.3f}",
            f"{won:.2f}",
            f"{100 * good:.2f}",
            f"{hours:,.1f}",
        )
        for rank, planner, won, good, hours in rows
    ]


def position(means, mean):
    """The place of a mean rank among the sorted `means`, as the report gives it.

    Planners with one mean rank share the mean of their places: two that lead
    are both at 1.5.
    """
    return f"{means.index(mean) + 1 + (means.count(mean) - 1) / 2:g}"


def test_planners_with_one_mean_rank_share_their_position():
    means = [1.5, 1.5, 3.0, 4.2, 4.2, 4.2]
    assert [position(means, mean) for mean in means] == [
        "1.5",
        "1.5",
        "3",
        "5",
        "5",
        "5",
    ]
    assert ROW.findall("| 1.5 | KEDA | 1.500 | 15.00 | 70.00% | 1,234.5 |") == [
        ("1.5", "KEDA", "1.500", "15.00", "70.00", "1,234.5")
    ]


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_readme_standings_are_those_of_the_saved_runs(topology):
    readme = (GYM / "README.md").read_text()
    heading = f"#### {TOPOLOGIES[topology]} serving, 30 traces\n"
    section = readme.split(heading, 1)[1].lstrip("\n").split("\n\n", 1)[0]
    assert ROW.findall(section) == standings(topology)
