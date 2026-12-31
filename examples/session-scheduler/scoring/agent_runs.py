# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How fast a fixed list of agent runs was done. `experience.py agents` prints it.

The list is dealt to a fixed number of slots, and a slot starts its next run when the one before is
done. So every scheduler does the same work, and tiers and targets play no part.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from score import Turn, User, plan_slot, quantiles, ratio, show, table

POINTS = (0.5, 0.9, 1.0)
MOST = 0.9  # A few long runs decide when the last turn ends, so also show when most were done


@dataclass
class AgentRun:
    """One agent with its sub-agents."""

    slot: int
    item: int  # Its place in the list
    size: int  # The requests it consists of
    turns: list[Turn]

    @property
    def finished(self) -> bool:
        return sum(turn.status == 200 for turn in self.turns) == self.size

    @property
    def end(self) -> float:
        return max(turn.end for turn in self.turns)


def busy_s(turns: list[Turn], stop: float) -> float:
    """The time in which at least one request was under way, from when the client first sent it to its
    last token. So it counts refusals and the router's queue, but not the agent's tools."""
    total, until = 0.0, 0.0
    for start, end in sorted((t.sent, stop if t.end is None or t.first is None else t.end) for t in turns):
        total += max(0.0, end - max(start, until))
        until = max(until, end)
    return total


def agent_runs(folder: Path, users: dict[str, User]) -> list[AgentRun]:
    """Every run of the list, also one that never started."""
    schedule = folder / "schedule" if (folder / "schedule").is_dir() else folder
    plan = json.loads((schedule / "schedule.json").read_text())["plan"]
    with (schedule / "templates.jsonl").open() as file:
        next(file)
        sizes = [len(json.loads(line)["nodes"]) for line in file]
    turns = defaultdict(list)
    for user in users.values():
        for turn in user.turns:
            # A session is cp<6 digits of slot><6 digits of the slot's nth run>:...
            turns[plan_slot(turn.session), int(turn.session[8:14])].append(turn)
    return [
        AgentRun(slot, entry["tmpl"], sizes[entry["tmpl"]], turns[slot, number])
        for slot, lane in enumerate(plan)
        for number, entry in enumerate(lane["entries"])
    ]


def all_slots_full(runs: list[AgentRun], stop: float) -> tuple[float, float]:
    """From when the last slot started to when the first one had no runs left."""
    lanes = defaultdict(list)
    for run in runs:
        lanes[run.slot].append(run)
    start = max(min((t.sent for run in lane for t in run.turns), default=stop) for lane in lanes.values())
    ends = (max(r.end for r in lane) if all(r.finished for r in lane) else stop for lane in lanes.values())
    return start, max(start, min(ends))


def summary(
    runs: list[AgentRun], stop: float, again: dict[int, int], alone: dict[int, float] | None
) -> dict[str, Any]:
    done = [turn for run in runs for turn in run.turns if turn.status == 200]
    full = all_slots_full(runs, stop)

    def an_hour(times: list[float], start: float, end: float) -> float | None:
        return ratio(3600 * sum(start <= at <= end for at in times), end - start)

    turn_ends = sorted(turn.end for turn in done)
    run_ends = [run.end for run in runs if run.finished]
    most = math.ceil(MOST * sum(run.size for run in runs))  # Of the list, not of the turns done
    found: dict[str, Any] = {
        "runs": len(runs),
        "runs_unfinished": sum(not run.finished for run in runs),
        "hours": stop / 3600,
        "hours_most": turn_ends[most - 1] / 3600 if most <= len(turn_ends) else None,
        "turns_an_hour": an_hour(turn_ends, 0.0, stop),
        "runs_an_hour": an_hour(run_ends, 0.0, stop),
        "full_hours": (full[1] - full[0]) / 3600,
        "full_turns_an_hour": an_hour(turn_ends, *full),
        "full_runs_an_hour": an_hour(run_ends, *full),
        "output_tokens_s": ratio(sum(turn.output for turn in done), stop),
        "again_share": ratio(sum(again.get(id(t), 0) for t in done), sum(t.prompt for t in done)),
        "refusals": sum(len(turn.refused) + len(turn.expired) for run in runs for turn in run.turns),
        "longest_wait_s": max((t.first - t.sent for t in done if t.first is not None), default=None),
    }
    if alone is not None:
        # An unfinished run counts with what it got to, so its slowdown is a lower bound.
        slow = [(run.size, busy_s(run.turns, stop) / alone[run.item]) for run in runs if run.turns]
        slow.sort()
        half = len(slow) // 2
        every = [value for _, value in slow]
        found["slowdown"] = quantiles(every, POINTS)
        found["slowdown_small"] = quantiles(every[:half], POINTS)
        found["slowdown_large"] = quantiles(every[half:], POINTS)
        speeds = [1 / value for value in every]
        found["evenness"] = ratio(sum(speeds) ** 2, len(speeds) * sum(speed**2 for speed in speeds))
    return found


LINES = (
    ("Agent runs in the list", "runs", 0),
    ("Runs not finished", "runs_unfinished", 0),
    ("Turns finished an hour, all slots full", "full_turns_an_hour", 0),
    ("Runs finished an hour, all slots full", "full_runs_an_hour", 1),
    ("Hours with all slots full", "full_hours", 2),
    ("Turns finished an hour, whole time", "turns_an_hour", 0),
    ("Runs finished an hour, whole time", "runs_an_hour", 1),
    (f"Hours until {MOST:.0%} of the turns were done", "hours_most", 2),
    ("Hours until the last request ended", "hours", 2),
    ("Output, tokens a second", "output_tokens_s", 0),
    ("Prompt tokens computed again, share", "again_share", 3),
    ("Longest wait for a first token s", "longest_wait_s", 0),
    ("Refusals", "refusals", 0),
    ("Slowdown against alone", "slowdown", 2),
    ("Slowdown, smaller half of the runs", "slowdown_small", 2),
    ("Slowdown, larger half of the runs", "slowdown_large", 2),
    ("Evenness of slowdown", "evenness", 3),
)


def render(names: list[str], found: list[dict[str, Any]]) -> str:
    out = ["# How fast the agent runs were done", ""]
    lines = [[t, *(show(one[k], d) for one in found)] for t, k, d in LINES if k in found[0]]
    out += table(["", *names], lines)
    out.append(
        "All slots full: from when the last slot started to when the first one had no runs left. "
        "Slowdown is the time a run had a request under way, from sending to the last token, against "
        "the same run alone. Its three figures are for the middle run, the run at p90 and the worst one."
    )
    return "\n".join(out) + "\n"
