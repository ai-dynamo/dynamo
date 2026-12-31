#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Make the inputs of the rows without tiers: more-agents-than-cache and small-and-large-agents.

  make_agent_runs.py INPUTS

They come from inputs that the suites already have, so INPUTS must hold schedules/b-1200-s59. The
random numbers are seeded: the files are the same each time.

Each schedule is a fixed list of agent runs, dealt to a number of slots. A slot starts its next run
when the one before is done. The run is what the agent did in the trace, with its sub-agents.
"""

from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path
from typing import Any

SOURCE = "schedules/b-1200-s59"
TIER, POLICY_CLASS = "agents", "best_effort"
SMALL = (1, 40)  # Requests of a run: up to the smallest quarter of the trace
LARGE = (233, 618)  # From the largest quarter to the largest tenth. Longer ones would take days
START_WITHIN_S = 60.0
NO_END_S = 1e7
NODE_OUTPUT = 3  # Place in a node of its output tokens
NODE_NEEDS = 5  # Place in a node of what it waits for: [node, start or end, delay in ms, ...]


def pick(recorded: list[dict], sizes: list[tuple[int, int]], count: int, rng: random.Random) -> list[dict]:
    """The same number of runs of each size, in random order. A run may be in the list twice: each
    copy has prompts of its own."""
    chosen = []
    for low, high in sizes:
        fits = [run for run in recorded if low <= len(run["nodes"]) <= high]
        chosen += rng.choices(fits, k=count // len(sizes))
    rng.shuffle(chosen)
    return [copy.deepcopy(run) for run in chosen]


def cut_gaps(runs: list[dict], longest_ms: float) -> None:
    for run in runs:
        for node in run["nodes"]:
            for need in node[NODE_NEEDS]:
                need[2] = min(need[2], longest_ms)


def hours_alone(run: dict) -> float:
    """Roughly how long a run takes on idle workers, with its tool gaps: 50 ms to a first token and
    5 ms for each output token. Good enough to deal the runs evenly."""
    started: dict[int, float] = {}
    ended: dict[int, float] = {}
    left = [*range(len(run["nodes"]))]
    while left:  # A request may wait for one that is later in the list
        waiting = []
        for number in left:
            node = run["nodes"][number]
            needs = [(ended if need[1] else started, need[0], need[2]) for need in node[NODE_NEEDS]]
            if any(other not in times for times, other, _ in needs):
                waiting.append(number)
                continue
            started[number] = max((times[other] + delay for times, other, delay in needs), default=0.0)
            ended[number] = started[number] + 50 + 5 * node[NODE_OUTPUT]
        if len(waiting) == len(left):
            raise ValueError("requests that wait for each other")
        left = waiting
    return max(ended.values(), default=0.0) / 3.6e6


def in_turn(runs: list[dict], slots: int) -> list[list[int]]:
    return [[*range(slot, len(runs), slots)] for slot in range(slots)]


def evenly(runs: list[dict], slots: int, rng: random.Random) -> list[list[int]]:
    """Slots with about the same hours of work, so that all of them stay full for most of the time.
    The longest run goes first, to the slot with the least. Then each slot's order is random."""
    hours = [hours_alone(run) for run in runs]
    lanes: list[list[int]] = [[] for _ in range(slots)]
    for item in sorted(range(len(runs)), key=lambda item: -hours[item]):
        min(lanes, key=lambda lane: sum(hours[other] for other in lane)).append(item)
    for lane in lanes:
        rng.shuffle(lane)
    return lanes


def deal(lanes: list[list[int]], rng: random.Random) -> list[dict[str, Any]]:
    plan = []
    for slot, items in enumerate(lanes):
        start = round(rng.uniform(0, START_WITHIN_S), 3) if len(lanes) > 1 else 0.0
        entries = [
            {"play": item, "tmpl": item, "t_star_s": None, "until_s": NO_END_S}
            for item in items
        ]
        entries[0]["at_s"] = start
        stay = [[start, NO_END_S]]
        plan.append({"cls": POLICY_CLASS, "stays": stay, "entries": entries, "k": slot, "tier": TIER})
    return plan


def make(
    inputs: Path,
    name: str,
    seed: int,
    sizes: list[tuple[int, int]],
    slots: int,
    count: int,
    gap_s: float,
    even: bool = False,
) -> None:
    source, folder = inputs / SOURCE, inputs / f"schedules/{name}-s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    with (source / "templates.jsonl").open() as file:
        head, *recorded = map(json.loads, file)
    first: dict[int, dict] = {}
    for run in recorded:  # The first of a play is all of it. The others start in the middle
        first.setdefault(run["play"], run)
    rng = random.Random(seed)
    runs = pick([*first.values()], sizes, count, rng)
    cut_gaps(runs, gap_s * 1e3)
    with (folder / "templates.jsonl").open("w") as file:
        head.update(templates=len(runs), cold=len(runs))
        file.write(json.dumps(head, separators=(",", ":")) + "\n")
        for item, run in enumerate(runs):
            file.write(json.dumps({**run, "i": item, "play": item}) + "\n")
    lanes = evenly(runs, slots, rng) if even else in_turn(runs, slots)
    schedule = json.loads((source / "schedule.json").read_text())
    schedule.update(
        seed=seed, users=slots, peak=slots, hours=NO_END_S / 3600, horizon_s=NO_END_S,
        cold=len(runs), scenario=name, plan=deal(lanes, rng),
    )  # fmt: skip
    (folder / "schedule.json").write_text(json.dumps(schedule, separators=(",", ":")))
    with (source / "hints.jsonl").open() as old, (folder / "hints.jsonl").open("w") as new:
        for line in filter(str.strip, old):
            hint = json.loads(line)
            if hint.get("next_request_ms") is not None:
                hint["next_request_ms"] = min(hint["next_request_ms"], int(gap_s * 1e3))
            new.write(json.dumps(hint) + "\n")


# The settings of make() for each schedule
SCHEDULES: dict[str, dict[str, Any]] = {
    "agents-96-longer": dict(sizes=[(1, LARGE[1])], slots=96, count=864, gap_s=300, even=True),
    "agents-48-small-large-longer": dict(
        sizes=[SMALL, LARGE], slots=48, count=576, gap_s=30, even=True
    ),
    "agents-48-small-large-longer-alone": dict(sizes=[SMALL, LARGE], slots=1, count=576, gap_s=30),
}


def main() -> None:
    inputs = Path(sys.argv[1])
    for seed in (53, 59):
        for name, settings in SCHEDULES.items():
            make(inputs, name, seed, **settings)


if __name__ == "__main__":
    main()
