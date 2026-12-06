# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check Dynamo-MPC's per-trace runs and the README standings that use them."""

import csv
import json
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
    "Static",
    "KEDA",
    "Reactive",
)
TOPOLOGIES = {"aggregated": "Aggregated", "disaggregated": "Disaggregated"}
ROW = re.compile(
    r"^\| (\d) \| ([^|]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+)% \| ([\d,.]+) \|$",
    re.MULTILINE,
)


def table(name):
    with open(ROOT / name, newline="") as file:
        return list(csv.DictReader(file))


def per_trace_runs():
    return {run["case_id"]: run for run in table("dynamo-mpc-per-trace-runs.csv")}


def test_per_trace_runs_are_one_per_case_with_the_settings_of_the_file():
    source = GYM / "configs/60traces/dynamo-mpc-config.json"
    settings = json.loads(source.read_text())["cases"]
    runs = table("dynamo-mpc-per-trace-runs.csv")
    assert [run["case_id"] for run in runs] == list(settings)
    for run in runs:
        assert run["planner"] == "Dynamo-MPC"
        assert json.loads(run["settings"]) == settings[run["case_id"]]
        assert float(run["goodput_per_gpu"]) > 0 and float(run["gpu_hours"]) > 0
        assert 0 < float(run["good_rate"]) <= 1


def standings(topology):
    """Rank as the report does: ties share the average rank and the win."""
    runs = per_trace_runs()
    cases = {}
    for run in table(f"{topology}-runs.csv"):
        assert run["status"] == "completed"
        if run["planner"] == "Dynamo-MPC":
            run = runs[run["case_id"]]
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
    return [
        (
            str(position),
            planner,
            f"{rank:.3f}",
            f"{won:.2f}",
            f"{100 * good:.2f}",
            f"{hours:,.1f}",
        )
        for position, (rank, planner, won, good, hours) in enumerate(sorted(rows), 1)
    ]


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_readme_standings_rank_dynamo_mpc_on_its_per_trace_runs(topology):
    readme = (GYM / "README.md").read_text()
    heading = f"#### {TOPOLOGIES[topology]} serving, 30 traces\n"
    section = readme.split(heading, 1)[1].lstrip("\n").split("\n\n", 1)[0]
    assert ROW.findall(section) == standings(topology)
