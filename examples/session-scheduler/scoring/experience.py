#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What each user got from a run, whichever scheduler ran it.

It needs the request and refusal records only, so it treats every scheduler alike. The session
scheduler's logs add why a user waited.

  experience.py run RUN                one run: a table per tier, and the worst users
  experience.py compare RUN RUN ...    runs of the same users side by side, against the first
  experience.py user RUN NAME          everything that happened to one user
  experience.py agents RUN ...         how fast a fixed list of agent runs was done. With
                                       --alone RUN, also how much each was slowed down

RUN is a folder of run_suite.py, or one with requests.jsonl, refusals.jsonl and promises.yaml.

Terms:
- User: a session and its sub-agents. A turn is one request, with its refusals and retries.
- Wait: from when a turn was first sent to its first token. For a turn that got none, to the end of
  the run, so it is a lower bound.
- Time alone: what a turn would take on an idle system, from a fixed pace (--pace). The pace is the
  same for every scheduler, so it matters little which one you choose.
- Slowdown: a user's time from sending to the last token, over all turns, divided by the time alone.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import agent_runs
import score
from score import Run, Tier, Turn, User, quantiles, ratio, read_jsonl, show, table

POINTS = (0.5, 0.9, 1.0)
SAME = 0.1  # Two users' waits or slowdowns within this share of each other are the same
SAME_S = 1.0
UNKNOWN_TURN_S = 2.0  # Time alone of a turn that was only ever refused: no record says how long it is


@dataclass
class Pace:
    """An idle system: seconds before a first token, and per 1,000 new prompt and output tokens."""

    first_s: float = 0.05
    prompt_s: float = 0.01
    output_s: float = 5.0


@dataclass
class Experience:
    """One user over the turns it sent in the window. Times in seconds."""

    user: str
    tier: str
    came: float
    turns: int = 0
    served: int = 0
    never_served: int = 0  # Not served, and past its target or without one when the run ended
    unfinished: int = 0  # Not served, and not late yet
    on_target: int = 0
    # From its very first try to its first answer, refusals included. None if it came before the window.
    first_wait: float | None = None
    waits: list[float | None] = field(default_factory=list)  # Median, p90, longest
    later_wait: float | None = None  # Longest, of turns after its first one was served
    token_ms: list[float | None] = field(default_factory=list)
    slow_tokens: int = 0  # Turns over the token target
    refusals: int = 0
    retries: int = 0
    prompt_tokens: int = 0
    again_tokens: int | None = None  # Prompt tokens it had sent before and that were computed again
    output_tokens: int = 0
    time_s: float = 0.0
    alone_s: float = 0.0
    reasons: dict[str, float] = field(default_factory=dict)  # From the session scheduler's logs

    @property
    def slowdown(self) -> float:
        return self.time_s / self.alone_s if self.alone_s else 1.0


@dataclass
class Loaded:
    name: str
    run: Run
    tiers: list[Tier]
    targets: dict
    users: dict[str, User]
    folder: Path
    unknown: int
    start: float
    stop: float


def find(folder: Path, *names: str) -> Path | None:
    return next((folder / name for name in names if (folder / name).exists()), None)


def load(folder: Path, policy: Path | None, minutes: str | None) -> Loaded:
    requests = find(folder, "requests.jsonl")
    policy = policy or find(folder, "promises.yaml", "policy.yaml")
    if requests is None or policy is None:
        raise SystemExit(f"{folder}: no requests.jsonl, or no promises.yaml (or give --policy)")
    tiers, targets = score.load_policy(policy)
    logs = folder / "scheduler"
    logs = logs if (logs / "scheduler.seat.jsonl").exists() else None
    run = score.load_run(requests, find(folder, "refusals.jsonl", "requests.refusals.jsonl"), logs)
    users, unknown = score.build_users(run, plan_tiers(folder, run))
    start, stop = (float(m) * 60 for m in minutes.split("-")) if minutes else (0.0, run.end + 1)
    return Loaded(folder.name, run, tiers, targets, users, folder, unknown, start, stop)


def plan_tiers(folder: Path, run: Run) -> dict[str, str]:
    """The tier of each user from the schedule: a user who was never served has no record of it."""
    schedule = find(folder, "schedule/schedule.json", "schedule.json")
    if schedule is None:
        return {}
    plan = json.loads(schedule.read_text())["plan"]
    tiers = {}
    for turn in run.turns.values():
        slot = score.plan_slot(turn.session)
        if slot is not None:
            tiers[score.root_of(turn.session, run.parents)] = plan[slot]["tier"]
    return tiers


def turns_again(user: User) -> dict[int, int]:
    """Prompt tokens computed again, by turn. A turn is taken to repeat its session's longest prompt
    so far, as an agent's does. An edited context counts too much."""
    longest: Counter = Counter()
    again = {}
    for turn in user.turns:
        if turn.reused is not None:
            again[id(turn)] = max(0, min(longest[turn.session], turn.prompt) - turn.reused)
        if turn.first is not None:
            longest[turn.session] = max(longest[turn.session], turn.prompt)
    return again


def experience(user: User, tier: Tier, loaded: Loaded, pace: Pace) -> Experience | None:
    if not any(loaded.start <= turn.sent < loaded.stop for turn in user.turns):
        return None
    run, got = loaded.run, Experience(user.name, user.tier, user.came)
    again = turns_again(user)
    served_at = min((t.first for t in user.turns if t.first is not None), default=float("inf"))
    seen: Counter = Counter()
    for turn in user.turns:
        turn_new = max(0, turn.prompt - seen[turn.session])
        seen[turn.session] = max(seen[turn.session], turn.prompt)
        if not loaded.start <= turn.sent < loaded.stop:
            continue
        target = loaded.targets.get(turn.policy_class or tier.policy_class, (tier.ttft_s, tier.itl_s))
        hit = score.on_time(turn, turn.sent, target, run.end)
        wait = wait_of(turn, run)
        got.turns += 1
        got.served += turn.first is not None
        got.unfinished += turn.first is None and hit is None and target[0] is not None
        got.on_target += hit is True
        got.waits.append(wait)
        if turn.sent > served_at:
            got.later_wait = max(got.later_wait or 0.0, wait)
        if turn.itl_s:
            got.token_ms.append(turn.itl_s * 1e3)
            got.slow_tokens += bool(target[1] and turn.itl_s > target[1])
        got.refusals += len(turn.refused) + len(turn.expired)
        got.retries += max(0, len(turn.tries) - 1)
        got.prompt_tokens += turn.prompt if turn.first is not None else 0
        if id(turn) in again:
            got.again_tokens = (got.again_tokens or 0) + again[id(turn)]
        got.output_tokens += turn.output if turn.first is not None else 0
        if turn.status is None:
            got.alone_s += UNKNOWN_TURN_S
        else:
            got.alone_s += pace.first_s + (turn_new * pace.prompt_s + turn.asked * pace.output_s) / 1e3
        done = turn.end if turn.first is not None and turn.end is not None else run.end
        got.time_s += max(done - turn.sent, 0.0)
    got.never_served = got.turns - got.served - got.unfinished
    came = user.turns[0].sent
    if came >= loaded.start:
        got.first_wait = max(0.0, min(served_at, run.end) - came)
    got.waits = quantiles(got.waits, POINTS)
    got.token_ms = quantiles(got.token_ms, POINTS)
    return got


def wait_of(turn: Turn, run: Run) -> float:
    return max(0.0, (run.end if turn.first is None else turn.first) - turn.sent)


def evenness(slowdowns: list[float]) -> float | None:
    """Jain's index of the users' speeds: 1 when all are slowed the same, near 0 when few are not."""
    speeds = [1 / max(value, 1e-9) for value in slowdowns]
    return ratio(sum(speeds) ** 2, len(speeds) * sum(speed**2 for speed in speeds)) if speeds else None


def hold_log(loaded: Loaded) -> dict[str, list[tuple[float, str, str]]]:
    """The scheduler's reasons per session: time, reason and detail. A reason lasts until the next."""
    path = loaded.folder / "scheduler" / "scheduler.hold.jsonl"
    holds: dict[str, list] = {}
    if loaded.run.has_seat_log and path.exists():
        for row in read_jsonl(path):
            at = row["t"] - loaded.run.clock_offset_s
            ahead = (row.get("ahead") or {}).get("verdict")
            text = f"behind another user ({ahead})" if ahead else row.get("detail") or ""
            holds.setdefault(row["session"], []).append((at, row["verdict"], text))
    return holds


NOT_HELD = ("admit", "not held")


def add_reasons(got: Experience, user: User, loaded: Loaded, holds: dict) -> None:
    """Seconds of this user's waits by the reason the scheduler gave, and how often it lost its seat."""
    reasons: Counter = Counter()
    for turn in user.turns:
        if not loaded.start <= turn.sent < loaded.stop:
            continue
        until = loaded.run.end if turn.first is None else turn.first
        rows = holds.get(turn.session, [])
        for (at, verdict, _), after in zip(rows, [*(row[0] for row in rows[1:]), loaded.run.end]):
            held = min(after, until) - max(at, turn.sent)
            if held > 0 and verdict not in NOT_HELD:
                reasons[verdict] += held
    got.reasons = {why: round(held, 1) for why, held in reasons.most_common()}


def measure(loaded: Loaded, pace: Pace, reasons: bool = True) -> dict[str, Experience]:
    tiers = {tier.name: tier for tier in loaded.tiers}
    holds = hold_log(loaded) if reasons else {}
    found = {}
    for name, user in loaded.users.items():
        if user.tier in tiers and (got := experience(user, tiers[user.tier], loaded, pace)):
            if holds:
                add_reasons(got, user, loaded, holds)
            found[name] = got
    return found


# A user who waited this long for any turn counts as stuck. One early answer must not hide it.
LONG_WAIT_S = 600.0


def summary(rows: list[Experience], seconds: float) -> dict[str, Any]:
    turns = sum(row.turns for row in rows)
    judged = turns - sum(row.unfinished for row in rows)
    again = [row.again_tokens for row in rows if row.again_tokens is not None]
    slow = [row.slowdown for row in rows]
    later = [row.later_wait for row in rows if row.later_wait is not None]
    return {
        "users": len(rows),
        "users_served": sum(row.served > 0 for row in rows),
        "users_never_served": sum(not row.served for row in rows),
        "users_refused_never_served": sum(not row.served and row.refusals > 0 for row in rows),
        "users_waited_long": ratio(sum(row.waits[2] >= LONG_WAIT_S for row in rows), len(rows)),
        "turns": turns,
        "turns_never_served": sum(row.never_served for row in rows),
        "turns_on_target": ratio(sum(row.on_target for row in rows), judged),
        "new_users": sum(row.first_wait is not None for row in rows),
        "first_wait_s": quantiles([w for row in rows if (w := row.first_wait) is not None], POINTS),
        "typical_wait_s": quantiles([row.waits[0] for row in rows], POINTS),
        "longest_wait_s": quantiles([row.waits[2] for row in rows], POINTS),
        "later_wait_s": quantiles(later, POINTS),
        "token_ms": quantiles([row.token_ms[0] for row in rows if row.token_ms[0]], POINTS),
        "turns_with_slow_tokens": ratio(sum(row.slow_tokens for row in rows), sum(r.served for r in rows)),
        "refusals": sum(row.refusals for row in rows),
        "users_refused": sum(row.refusals > 0 for row in rows),
        "retries": sum(row.retries for row in rows),
        "again_share": ratio(sum(again), sum(row.prompt_tokens for row in rows)) if again else None,
        "slowdown": quantiles(slow, POINTS),
        "evenness": evenness(slow),
        "output_tokens_s": sum(row.output_tokens for row in rows) / seconds,
    }


LINES = (
    ("Users", "users", 0),
    ("Users served at least once", "users_served", 0),
    ("Users never served", "users_never_served", 0),
    ("Users refused", "users_refused", 0),
    ("Users refused and never served", "users_refused_never_served", 0),
    ("Share of users who waited 10 minutes or more for a turn", "users_waited_long", 3),
    ("Turns sent", "turns", 0),
    ("Turns never served", "turns_never_served", 0),
    ("Share of offered turns on target", "turns_on_target", 3),
    ("Output, tokens a second", "output_tokens_s", 0),
    ("New users, who came in these minutes", "new_users", 0),
    ("Wait until first answer s, new users", "first_wait_s", 1),
    ("Typical wait of a user s", "typical_wait_s", 1),
    ("Longest wait of a user s", "longest_wait_s", 1),
    ("Longest wait once served s", "later_wait_s", 1),
    ("Typical time per token ms", "token_ms", 1),
    ("Share of served turns with slow tokens", "turns_with_slow_tokens", 3),
    ("Refusals", "refusals", 0),
    ("Retries", "retries", 0),
    ("Prompt tokens computed again, share", "again_share", 3),
    ("Slowdown", "slowdown", 1),
    ("Evenness of slowdown", "evenness", 3),
)
NOTE = (
    "Three figures are for the middle user, the user at p90 and the worst one. Evenness is 1 when all "
    "users are slowed the same. Time of turns that got no answer runs to the end of the run."
)


def by_tier(loaded: Loaded, rows: dict[str, Experience]) -> dict[str, dict]:
    seconds = min(loaded.stop, loaded.run.end) - loaded.start
    names = [tier.name for tier in loaded.tiers]
    groups = {name: [row for row in rows.values() if row.tier == name] for name in names}
    return {name: summary(group, seconds) for name, group in {**groups, "all": [*rows.values()]}.items()}


def text_of(row: Experience) -> str:
    parts = [f"{row.served} of {row.turns} turns served", f"longest wait {row.waits[2]:.0f} s"]
    if row.refusals:
        parts.append(f"refused {row.refusals} times")
    parts.append(f"slowdown {row.slowdown:.0f}")
    if row.reasons:
        parts.append("held by " + ", ".join(f"{why} {s:.0f} s" for why, s in [*row.reasons.items()][:3]))
    return "; ".join(parts)


def left_out(loaded: Loaded) -> str:
    return (
        f"**{loaded.name}: {loaded.unknown} turns are left out, because their tier is not known. They "
        "were never served. Put the run's schedule.json in its folder to count them.**"
    )


def render_run(loaded: Loaded, rows: dict[str, Experience], worst: int) -> str:
    tiers = by_tier(loaded, rows)
    out = [f"# What users got: {loaded.name}", ""]
    if loaded.unknown:
        out += [left_out(loaded), ""]
    out += table(["", *tiers], [[t, *(show(s[k], d) for s in tiers.values())] for t, k, d in LINES])
    out += [NOTE, "", "## Worst users", ""]
    for tier in loaded.tiers:
        mine = [row for row in rows.values() if row.tier == tier.name]
        for row in sorted(mine, key=lambda row: (row.served > 0, -row.slowdown))[:worst]:
            out.append(f"- {tier.name}: {text_of(row)} (`{row.user}`)")
    return "\n".join(out) + "\n"


def change(before: float | None, after: float | None) -> str:
    """Whether a wait or a slowdown got shorter, longer or stayed the same."""
    if before is None or after is None:
        return "same"
    if abs(after - before) <= max(SAME * max(before, after), SAME_S):
        return "same"
    return "better" if after < before else "worse"


def paired(first: dict[str, Experience], other: dict[str, Experience], tier: str) -> dict[str, Any]:
    """The same users in two runs. A user in one run only came later than the other run got to."""
    both = [n for n, row in first.items() if n in other and tier in ("all", row.tier)]
    moved = Counter(change(first[n].waits[1], other[n].waits[1]) for n in both)
    longest = Counter(change(first[n].waits[2], other[n].waits[2]) for n in both)
    return {
        "both": len(both),
        "only_first": sum(n not in other and tier in ("all", row.tier) for n, row in first.items()),
        "only_other": sum(n not in first and tier in ("all", row.tier) for n, row in other.items()),
        "wait_p90": dict(moved),
        "longest_wait": dict(longest),
        "served_only_by_first": sum(bool(first[n].served) and not other[n].served for n in both),
        "served_only_by_other": sum(bool(other[n].served) and not first[n].served for n in both),
    }


def render_compare(runs: list[tuple[Loaded, dict[str, Experience]]], worst: int) -> str:
    names = [loaded.name for loaded, _ in runs]
    tiers = [by_tier(loaded, rows) for loaded, rows in runs]
    out = ["# What the same users got", ""]
    for loaded, _ in runs:
        out += [left_out(loaded), ""] if loaded.unknown else []
    for tier in tiers[0]:
        out += [f"## {tier.capitalize()}", ""]
        out += table(["", *names], [[t, *(show(s[tier][k], d) for s in tiers)] for t, k, d in LINES])
    out += [NOTE, "", f"## User by user, against {names[0]}", ""]
    first = runs[0][1]
    lines = []
    for (loaded, rows), name in zip(runs[1:], names[1:]):
        for tier in tiers[0]:
            pair = paired(first, rows, tier)
            counts = [
                " / ".join(str(pair[key].get(how, 0)) for how in ("better", "same", "worse"))
                for key in ("wait_p90", "longest_wait")
            ]
            served = [str(pair["served_only_by_first"]), str(pair["served_only_by_other"])]
            lines.append([name, tier, str(pair["both"]), *counts, *served])
    head = ["Run", "Tier", "Users in both", "p90 wait better / same / worse", "Longest wait, the same way"]
    out += table([*head, "Served only by the first", "Served only by this one"], lines)
    out += [f"The same: within {SAME:.0%} or {SAME_S:g} s.", ""]
    for (loaded, rows), name in zip(runs[1:], names[1:]):
        both = [n for n in first if n in rows]
        gap = {n: rows[n].waits[2] - first[n].waits[2] for n in both}
        for title, chosen in (
            (f"Users who waited longest on {name} compared with {names[0]}", sorted(both, key=gap.get)[::-1]),
            (f"Users who waited longest on {names[0]} compared with {name}", sorted(both, key=gap.get)),
        ):
            out += [f"{title}:", ""]
            for n in chosen[:worst]:
                a, b = first[n].waits[2], rows[n].waits[2]
                out.append(f"- {first[n].tier}: {names[0]} {a:.0f} s, {name} {b:.0f} s (`{n}`)")
            out.append("")
    return "\n".join(out) + "\n"


def pick_user(loaded: Loaded, name: str) -> User:
    """A user by its name or the start of it, or by the name of one of its sessions."""
    name = score.root_of(name, loaded.run.parents)
    found = [user for key, user in loaded.users.items() if key.startswith(name)]
    if len(found) != 1:
        raise SystemExit(f"{loaded.name}: {len(found)} users match {name!r}" + "".join(f"\n  {u.name}" for u in found[:10]))
    return found[0]


def timeline(loaded: Loaded, user: User) -> list[tuple[float, str, str]]:
    """Everything that is recorded of one user: time, session and what happened."""
    again = turns_again(user)
    events = []

    def short(session: str) -> str:
        return "main" if session == user.name else session.split(":session:")[-1].removeprefix("subagent:")

    for number, turn in enumerate(user.turns, 1):
        who, label = short(turn.session), f"turn {number}"
        events.append((turn.sent, who, f"{label}: sent"))
        events += [(at, who, f"{label}: tried again") for at in sorted(turn.tries)[1:]]
        events += [(at, who, f"{label}: refused (429)") for at in turn.refused]
        events += [(at, who, f"{label}: refused at the wait limit (429)") for at in turn.expired]
        if turn.first is not None:
            text = f"{label}: first token after {turn.first - turn.sent:.1f} s, {turn.prompt:,} prompt tokens"
            if turn.reused is not None:
                text += f", {turn.reused:,} from cache"
            if again.get(id(turn)):
                text += f", {again[id(turn)]:,} computed again"
            events.append((turn.first, who, text))
        if turn.end is not None and turn.status == 200:
            events.append((turn.end, who, f"{label}: done, {turn.output:,} tokens at {turn.itl_s * 1e3:.1f} ms"))
        elif turn.end is not None:
            events.append((turn.end, who, f"{label}: ended with status {turn.status}"))
        elif turn.first is None:
            events.append((loaded.run.end, who, f"{label}: not served when the run ended"))
    sessions = {turn.session for turn in user.turns}
    for row in loaded.run.seats:
        if row["session"] in sessions:
            text = "got a seat" if row["event"] == "seat" else "lost its seat"
            events.append((row["t"], short(row["session"]), f"scheduler: {text} ({row['why']})"))
    for session, rows in hold_log(loaded).items():
        if session in sessions:
            last = None
            for at, verdict, detail in rows:
                if verdict != last and verdict not in NOT_HELD:
                    events.append((at, short(session), f"scheduler: held, {verdict} {detail}".rstrip()))
                last = verdict
    return sorted(events, key=lambda event: event[0])


def measure_agents(loaded: list[Loaded], alone: Loaded | None) -> list[dict[str, Any]]:
    """The figures of agent_runs.py for each run of the same list."""
    times = None
    if alone:
        by_item = agent_runs.agent_runs(alone.folder, alone.users)
        if not all(run.finished for run in by_item):
            raise SystemExit(f"{alone.name}: not every agent run finished alone")
        times = {run.item: agent_runs.busy_s(run.turns, alone.run.end) for run in by_item}
    found = []
    for one in loaded:
        again = {key: tokens for user in one.users.values() for key, tokens in turns_again(user).items()}
        runs = agent_runs.agent_runs(one.folder, one.users)
        found.append(agent_runs.summary(runs, one.run.end, again, times))
    return found


def parse_pace(text: str) -> Pace:
    return Pace(*(float(value) for value in text.split(",")))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("run", "one run"), ("compare", "runs side by side"), ("user", "one user"), ("agents", "a list of agent runs")):
        command = commands.add_parser(name, help=text)
        command.add_argument("runs", type=Path, nargs="+" if name in ("compare", "agents") else 1, metavar="RUN")
        command.add_argument("--policy", type=Path, help="tiers and targets, if the folder has none")
        if name == "user":
            command.add_argument("name", help="a user or session, or the start of a user's name")
            continue
        if name == "agents":
            command.add_argument("--alone", type=Path, help="the same list, one run at a time")
            command.add_argument("--json", type=Path, help="also write the figures here")
            continue
        command.add_argument("--minutes", help="only turns sent in these minutes, such as 15-75")
        command.add_argument("--worst", type=int, default=3, help="how many worst users to list")
        command.add_argument("--out", type=Path, help="also write the report and every user here")
        command.add_argument(
            "--pace",
            type=parse_pace,
            default=Pace(),
            help="an idle system: seconds to a first token, ms per prompt token, ms per output token "
            "(default 0.05,0.01,5)",
        )
    args = parser.parse_args()
    loaded = [load(run.resolve(), args.policy, getattr(args, "minutes", None)) for run in args.runs]
    if args.command == "user":
        user = pick_user(loaded[0], args.name)
        print(f"{user.name}, {user.tier}, {len(user.turns)} turns\n")
        for at, who, text in timeline(loaded[0], user):
            print(f"{at / 60:8.2f} min  {who:24} {text}")
        return 0
    if args.command == "agents":
        alone = args.alone and load(args.alone.resolve(), args.policy, None)
        found = measure_agents(loaded, alone)
        print(agent_runs.render([one.name for one in loaded], found))
        if args.json:
            args.json.write_text(json.dumps({one.name: row for one, row in zip(loaded, found)}))
        return 0
    if args.command == "compare" and len(loaded) < 2:
        parser.error("compare needs two runs or more")
    measured = [(one, measure(one, args.pace, reasons=args.command == "run")) for one in loaded]
    text = (render_run(*measured[0], args.worst) if args.command == "run" else render_compare(measured, args.worst))
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "experience.md").write_text(text)
        for one, rows in measured:
            with (args.out / f"users-{one.name}.jsonl").open("w") as file:
                for row in rows.values():
                    file.write(json.dumps({**asdict(row), "slowdown": row.slowdown}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
