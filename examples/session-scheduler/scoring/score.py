#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score one run of the session scheduler, simulated or live, against its own policy file.

It prints the on-time shares, the output and the promise checks of every tier, and writes a report
of the users with the worst experience. Tiers, goals, targets and wait limits come from the policy.

Terms:
- Turn: one request. A refused turn and its retries are one turn, sent when it was first tried.
- User: a session and its sub-agents, found through the parent session header.
- Let in: when the scheduler first gave the user a seat. Not known without its logs.
- On time: first token and time per token both within the targets of the turn's policy class.
- Offered: every turn, timed from when it was sent. Refused and never served turns are in it.
- Admitted: turns of users who were let in, timed from when the turn was sent or the user was let
  in, whichever is later. A turn refused after that is late.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import yaml

CANCELED = 499  # The run ended before the turn did
# What a simulated record says instead of a status. A client that is rejected gave up on its retries.
TERMINAL_STATUS = {"completed": 200, "canceled": CANCELED, "rejected": 429, "failed": 500}
LATE_IN_LINE = 1.1  # A seat later than this many times the limit is counted
CLOCK_SLACK_S = 1  # Between the client's and the scheduler's time of one event
# The per-user report. Times in seconds.
MANY_REFUSALS = 3
QUICK_RESEAT_S = 5
SLOW_TOKENS = 2  # Times the target
LONG_WAIT_S = 300  # For the first turn after losing the seat to another user
SUBAGENT_WAIT_S = 60  # For a sub-agent's turn after its parent session ended
RETURN_GAP_S = 60
RETURN_PROMPT_TOKENS = 4096
RETURN_REUSED = 0.5
NEED_LOGS = ("waited_for_first_seat", "waited_after_giving_way", "lost_seat_for_a_moment", "subagent_left_behind")
GAVE_WAY = {"cycle", "rotate_out", "family_parked"}  # Why a seat goes to another user


@dataclass
class Tier:
    name: str
    policy_class: str
    goal: float | None
    limit_s: float | None
    ttft_s: float | None = None
    itl_s: float | None = None


@dataclass
class Turn:
    session: str
    tenant: str | None = None
    policy_class: str | None = None
    tier: str | None = None
    sent: float = math.inf
    first: float | None = None  # First token
    end: float | None = None
    itl_s: float = 0.0
    prompt: int = 0
    reused: int | None = None
    output: int = 0
    asked: int = 0  # Output tokens it asked for, also when it got none
    status: int | None = None  # None: no record, so it was never served
    tries: list[float] = field(default_factory=list)
    refused: list[float] = field(default_factory=list)
    expired: list[float] = field(default_factory=list)  # Refused at the wait limit. Keeps its place


@dataclass
class Run:
    turns: dict[str, Turn]
    parents: dict[str, str]
    tiers_of: dict[str, str]  # Session to tier, for turns without a record
    seats: list[dict[str, Any]]
    has_seat_log: bool
    end: float
    clock_offset_s: float = 0.0  # The scheduler's clock less the client's


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open() as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def load_policy(path: Path) -> tuple[list[Tier], dict[str, tuple[float | None, float | None]]]:
    """The tiers, best first, and the targets of each policy class in seconds."""
    policy = yaml.safe_load(path.read_text())
    targets = {}
    for entry in policy["policy_classes"]:
        ttft, itl = entry.get("slo_ttft_ms"), entry.get("slo_itl_ms")
        targets[entry["name"]] = (ttft and ttft / 1e3, itl and itl / 1e3)
    default = policy.get("default_policy_class") or policy["policy_classes"][0]["name"]
    tiers = []
    parameters = policy["request_classifier"]["parameters"]
    if "tier_order" not in parameters:
        sys.exit(
            f"{path} has no tier_order. Add it beside tiers under request_classifier.parameters, "
            "with every tier once, best first, for example tier_order: [gold, silver, bronze]"
        )
    for name in parameters["tier_order"]:
        entry = parameters["tiers"][name]
        policy_class = entry.get("class", default)
        tiers.append(
            Tier(
                name,
                policy_class,
                entry.get("on_time"),
                entry.get("max_wait_s"),
                *targets[policy_class],
            )
        )
    return tiers, targets


def load_run(requests: Path, refusals: Path | None, logs: Path | None) -> Run:
    """Read the records of a simulated or a live run.

    A live client writes no headers and no reason for a refusal, and its clock is not the
    scheduler's. The scheduler's logs fill in what is missing.

    A session id is one session per tenant. An id that several tenants use gets the tenant added,
    so that their sessions are not taken for one.
    """
    turns: dict[str, Turn] = {}
    parents: dict[str, str] = {}
    tiers_of: dict[str, str] = {}
    no_parent_field = set()  # Sessions whose records cannot name a parent
    tenants = defaultdict(set)
    named_parent: list[tuple[Turn, str]] = []
    end = 0.0
    for row in read_jsonl(requests):
        if (row.get("request_id") or "").endswith(":primer"):  # Fills the cache before the run
            continue
        headers = ((row.get("metadata") or {}).get("client") or {}).get("headers") or {}
        first, last = row.get("first_token_ms"), row.get("terminal_time_ms")
        output = row.get("output_length") or 0
        status = row.get("status", TERMINAL_STATUS.get(row.get("terminal_status")))
        if first is None and status == 200 and not output:
            first = last  # It asked for no output, so it has no first token
        turn = Turn(
            session=row["session_id"],
            tenant=headers.get("x-dynamo-meta-tenant"),
            policy_class=headers.get("x-dynamo-meta-policy-class"),
            tier=headers.get("x-dynamo-meta-tier"),
            sent=row["arrival_time_ms"] / 1e3,
            first=None if first is None else first / 1e3,
            end=None if last is None else last / 1e3,
            itl_s=(row.get("itl_ms") or 0) / 1e3,
            prompt=row.get("input_length") or 0,
            reused=row.get("first_admission_reused_input_tokens"),
            output=output,
            asked=row.get("requested_output_length") or output,
            status=status,
        )
        turns[row["uuid"]] = turn
        tenants[turn.session].add(turn.tenant)
        if parent := headers.get("x-dynamo-parent-session-id"):
            named_parent.append((turn, parent))
        if not headers:
            no_parent_field.add(turn.session)
        end = max(end, turn.end or 0)

    shared = {session for session, names in tenants.items() if len(names) > 1}

    def own(session: str, tenant: str | None) -> str:
        # The scheduler's logs give a request without a tenant its session id as one.
        return f"{session} of {tenant or session}" if session in shared else session

    for turn, parent in named_parent:
        parents[own(turn.session, turn.tenant)] = own(parent, turn.tenant)
    for turn in turns.values():
        turn.session = own(turn.session, turn.tenant)
        if turn.tier:
            tiers_of[turn.session] = turn.tier

    unexplained: list[tuple[Turn, float]] = []
    for row in read_jsonl(refusals) if refusals else ():
        turn = turns.get(row["uuid"])
        if turn is None:
            turn = turns[row["uuid"]] = Turn(row["session"])
            no_parent_field.add(turn.session)
        turn.policy_class = turn.policy_class or row.get("class")
        end = max(end, row["t"])
        if row["kind"] in ("offer", "retry"):
            turn.sent = min(turn.sent, row["t"])
            turn.tries.append(row["t"])
        elif row["kind"] == "refused":
            if row.get("reason") is None:
                unexplained.append((turn, row["t"]))
            else:
                (turn.expired if row["reason"] == "expired" else turn.refused).append(row["t"])

    sessions = {turn.session for turn in turns.values()}
    seats, door = [], []
    if logs:
        logged = defaultdict(set)
        for row in read_jsonl(logs / "scheduler.seat.jsonl"):
            tenant = row.get("tenant")
            logged[row["session"]].add(tenant)
            for key in ("session", "family", "parent"):
                if row.get(key):
                    row[key] = own(row[key], tenant)
            if row["session"] in sessions:
                seats.append(row)
        mixed = [session for session, names in logged.items() if len(names) > 1 and session not in shared]
        if mixed:
            print(
                f"{len(mixed)} session ids, such as {mixed[0]}, are used by several tenants, and the "
                "requests do not say whose they are: each is scored as one session",
                file=sys.stderr,
            )
        if (logs / "scheduler.refuse.jsonl").exists():
            door = [r for r in read_jsonl(logs / "scheduler.refuse.jsonl") if r["session"] in sessions]
    offset = clock_offset(seats, turns, {turn.session for turn, _ in unexplained})
    for row in seats + door:
        row["t"] -= offset
        if row.get("let_in_t") is not None:
            row["let_in_t"] -= offset
        tiers_of.setdefault(row["session"], row["tier"])
        parent = row.get("parent") or row.get("family")
        if row["session"] in no_parent_field and parent not in (None, row["session"]):
            parents.setdefault(row["session"], parent)
    for session in no_parent_field:
        # AISimulate's users client and its live twin name the sessions of one stay
        # <stay>:session:<name>, and its main session <stay>:session:root.
        root = session.split(":session:")[0] + ":session:root"
        if session != root and root in sessions:
            parents.setdefault(session, root)

    # A refusal that is also in the scheduler's log was at the door. The others were at the wait limit.
    at_door = defaultdict(list)
    for row in door:
        at_door[row["session"]].append(row["t"])
    for turn, at in unexplained:
        known = not door or any(abs(at - other) <= CLOCK_SLACK_S for other in at_door[turn.session])
        (turn.refused if known else turn.expired).append(at)
    return Run(turns, parents, tiers_of, seats, logs is not None, end, offset)


def clock_offset(seats: list[dict], turns: dict[str, Turn], refused: set[str]) -> float:
    """The scheduler's clock less the client's: when sessions joined the line, on both clocks.

    Sessions that were refused are left out, because their wait may start at a later try.
    """
    sent: dict[str, float] = {}
    for turn in turns.values():
        sent[turn.session] = min(sent.get(turn.session, math.inf), turn.sent)
    joined: dict[str, float] = {}
    for row in seats:
        if row["event"] == "seat" and row.get("waited_s") is not None:
            joined.setdefault(row["session"], row["t"] - row["waited_s"])
    refused = refused | {turn.session for turn in turns.values() if turn.refused or turn.expired}
    offset = quantiles([at - sent[name] for name, at in joined.items() if name not in refused], (0.5,))[0]
    # A simulated run has one clock. What is left there is the rounding of the logs.
    return offset if offset is not None and abs(offset) > 0.01 else 0.0


@dataclass
class User:
    name: str
    tier: str
    turns: list[Turn] = field(default_factory=list)
    let_in: float | None = None
    refused: list[float] = field(default_factory=list)  # At the door, not at the wait limit
    tries: list[float] = field(default_factory=list)

    @property
    def came(self) -> float:
        return self.turns[0].sent


def build_users(run: Run, plan_tiers: dict[str, str]) -> tuple[dict[str, User], int]:
    """Group the turns by user. Also returns the number of turns whose tier is not known."""
    members = defaultdict(list)
    for turn in run.turns.values():
        members[root_of(turn.session, run.parents)].append(turn)
    let_in: dict[str, float] = {}
    for row in run.seats:
        if row["event"] == "seat":
            name = root_of(row["session"], run.parents)
            at = row["t"] if row.get("let_in_t") is None else row["let_in_t"]
            let_in[name] = min(let_in.get(name, math.inf), at)
    users, unknown = {}, 0
    for name, turns in members.items():
        turns.sort(key=lambda turn: turn.sent)
        known = (turn.tier or run.tiers_of.get(turn.session) for turn in turns)
        tier = next((tier for tier in known if tier), None) or plan_tiers.get(name)
        if tier is None:
            unknown += len(turns)
            continue
        user = users[name] = User(name, tier, turns, let_in.get(name))
        user.refused = sorted(at for turn in turns for at in turn.refused)
        user.tries = sorted(at for turn in turns for at in turn.tries)
    return users, unknown


def root_of(session: str, parents: dict[str, str]) -> str:
    seen = {session}
    while (parent := parents.get(session)) and parent not in seen:
        seen.add(parent)
        session = parent
    return session


def on_time(turn: Turn, clock: float, target: tuple, end: float) -> bool | None:
    """None: no first token when the run ended, and not known to be late."""
    ttft, itl = target
    if turn.status not in (200, CANCELED, None):
        return False
    if turn.first is None:
        return False if ttft is not None and end - clock > ttft else None
    return (ttft is None or turn.first - clock <= ttft) and (itl is None or turn.itl_s <= itl)


def quantiles(values: list[float], points: tuple[float, ...]) -> list[float | None]:
    ordered = sorted(values)
    return [ordered[int(p * (len(ordered) - 1))] if ordered else None for p in points]


def ratio(part: float, whole: float) -> float | None:
    return part / whole if whole else None


def in_line_since(user: User) -> float | None:
    """When the user joined the line for its first seat: its first try after the last refusal."""
    before = [at for at in user.refused if user.let_in is None or at < user.let_in]
    if not before:
        return user.came
    return next((at for at in user.tries if at > before[-1] + 1e-6), None)


def score_tier(tier: Tier, users: list[User], run: Run, targets: dict, start: float, stop: float) -> dict:
    offered, admitted, ttft, itl = [], [], [], []
    offered_users, admitted_users = [], []
    unfinished = sent = 0
    tokens = Counter()
    for user in users:
        mine, mine_admitted = [], []
        for turn in user.turns:
            target = targets.get(turn.policy_class or tier.policy_class, (tier.ttft_s, tier.itl_s))
            in_window = start <= turn.sent < stop
            hit = on_time(turn, turn.sent, target, run.end)
            if in_window:
                sent += 1
                if turn.first is not None:
                    ttft.append(turn.first - turn.sent)
                    if turn.itl_s > 0:
                        itl.append(turn.itl_s * 1e3)
                    tokens["all"] += turn.output
                    tokens["on_time"] += turn.output if hit else 0
                if hit is None:
                    unfinished += 1
                else:
                    mine.append(hit)
            if user.let_in is not None:
                clock = max(turn.sent, user.let_in)
                hit = on_time(turn, clock, target, run.end)
                if any(at >= user.let_in for at in turn.refused + turn.expired):
                    hit = False
                if start <= clock < stop and hit is not None:
                    mine_admitted.append(hit)
        offered += mine
        admitted += mine_admitted
        for hits, group in ((mine, offered_users), (mine_admitted, admitted_users)):
            if hits and tier.goal is not None:
                group.append(sum(hits) / len(hits) >= tier.goal)
    seconds = stop - start
    return {
        "goal": tier.goal,
        "users": sum(any(start <= turn.sent < stop for turn in user.turns) for user in users),
        "turns_sent": sent,
        "turns_unfinished": unfinished,
        "offered_turns": ratio(sum(offered), len(offered)),
        "admitted_turns": ratio(sum(admitted), len(admitted)),
        "offered_users": ratio(sum(offered_users), len(offered_users)),
        "admitted_users": ratio(sum(admitted_users), len(admitted_users)),
        "turns_on_time": sum(offered),
        "all_tokens_s": tokens["all"] / seconds,
        "on_time_tokens_s": tokens["on_time"] / seconds,
        "ttft_s": quantiles(ttft, (0.5, 0.9, 0.99)),
        "itl_ms": quantiles(itl, (0.5, 0.9, 0.99)),
    }


def check_promises(tier: Tier, users: list[User], run: Run, start: float, stop: float) -> dict:
    """The wait limit, and refusals. Users are counted when they first came in the window.

    Without the scheduler's logs, what depends on who was let in is None.
    """
    limit = math.inf if tier.limit_s is None else tier.limit_s
    new = [user for user in users if start <= user.came < stop]
    seated = [user for user in new if user.let_in is not None]
    waits = [max(0.0, user.let_in - user.came) for user in seated]
    line = [(user, since) for user in new if (since := in_line_since(user)) is not None]
    line = [(user, since) for user, since in line if user.let_in is None or since <= user.let_in + CLOCK_SLACK_S]
    late = [u for u, since in line if (run.end if u.let_in is None else u.let_in) - since > limit]
    never_or_late = [u for u in new if u.let_in is None or u.let_in - u.came > limit]

    # A turn sent after its user was let in, up to its first token
    between, waiting = [], 0
    for user in users:
        for turn in user.turns:
            if user.let_in is None or turn.sent < user.let_in or not start <= turn.sent < stop:
                continue
            if turn.first is None:
                waiting += run.end - turn.sent > limit
            else:
                between.append(turn.first - turn.sent)
    refused_later = 0
    for user in users:
        served = min((turn.first for turn in user.turns if turn.first is not None), default=math.inf)
        refused_later += any(at > served for at in user.refused)
    seatings = [
        row.get("waited_s") or 0
        for row in run.seats
        if row["event"] == "seat" and row["tier"] == tier.name and row["session"] == row["family"]
    ]
    gave_way = sum(
        row["event"] == "unseat"
        and row["tier"] == tier.name
        and row["why"] == "cycle"
        and row["session"] == row["family"]
        and start <= row["t"] < stop
        for row in run.seats
    )
    checks = {
        "refused_at_first": sum(
            any(user.let_in is None or at < user.let_in for at in user.refused) for user in new
        ),
        "never_let_in": len(new) - len(seated),
        "wait_from_first_try_s": [*quantiles(waits, (0.5, 0.9)), max(waits, default=None)],
        "accepted_into_line": len(line),
        "accepted_but_late": len(late),
        "accepted_but_late_share": ratio(len(late), len(line)),
        "late_or_never_share": ratio(len(never_or_late), len(new)),
        "turns_after_let_in": len(between),
        "turns_over_limit": sum(wait > limit for wait in between),
        "longest_turn_wait_s": max(between, default=None),
        "turns_still_waiting_over_limit": waiting,
        "gave_way": gave_way,
    }
    whole_run = {
        "new_users": len(users),
        "never_let_in": sum(user.let_in is None for user in users),
        "longest_in_line_s": max(seatings, default=None),
        "longest_in_line_x_limit": ratio(max(seatings, default=0), limit),
        "seated_over_1_1x_limit": sum(wait > LATE_IN_LINE * limit for wait in seatings),
    }
    if not run.has_seat_log:
        checks, whole_run = dict.fromkeys(checks), dict.fromkeys(whole_run)
    whole_run["refused_after_served"] = refused_later
    return {"limit_s": tier.limit_s, "new_users": len(new), **checks, "whole_run": whole_run}


def owed_turns(schedule: Path, users: dict[str, User], start: float, stop: float) -> dict[str, int]:
    """Turns the users would have sent by now on a system without waits, less those they sent.

    The pace of such a system comes from the schedule. The count depends on it, and on the window:
    a turn that stays owed counts in every window, so compare the same window only.
    """
    plan = json.loads(schedule.read_text())
    scenario = plan.get("scenario") or {}
    ttft, itl = scenario.get("ttft", 0.5), scenario.get("itl", 0.03)
    wanted = {entry["tmpl"] for user in plan["plan"] for entry in user["entries"]}
    templates = {}
    with (schedule.parent / plan["templates"]).open() as file:
        for line in file:
            row = json.loads(line)
            if row.get("i") in wanted:
                templates[row["i"]] = play_times(row["nodes"], ttft, itl)
    sent = Counter()
    for user in users.values():
        slot = plan_slot(user.name)
        sent[slot] += sum(turn.sent < stop for turn in user.turns)
    owed: Counter = Counter()
    for slot, user in enumerate(plan["plan"]):
        due, now = [], 0.0
        for entry in user["entries"]:
            if now >= entry.get("until_s", math.inf):
                continue
            now = max(now, entry.get("at_s") or 0.0)
            if now >= plan["horizon_s"]:
                break
            arrivals, length = templates[entry["tmpl"]]
            due += [now + at for at in arrivals if now + at < stop]
            if arrivals or length:
                now += length + (plan.get("cooldown_s") or 0.0)
        in_window = sum(at >= start for at in due)
        owed[user["tier"]] += min(in_window, max(0, len(due) - sent[slot]))
    return dict(owed)


def plan_slot(session: str) -> int | None:
    """The user's place in the schedule: a session is cp<6 digits of user><6 digits of stay>:..."""
    return int(session[2:8]) if session.startswith("cp") and session[2:8].isdigit() else None


def play_times(nodes: list, ttft: float, itl: float) -> tuple[list[float], float]:
    """When each request of one stay is sent, and when the stay ends, on a system without waits.

    A node is [request, session, ..., output tokens, start in ms, dependencies]. A dependency is
    [node, 0 for its start or 1 for its end, delay in ms, ...].
    """
    base = min((node[4] for node in nodes if not node[5]), default=0.0) / 1e3
    sent: dict[int, float] = {}
    ends: dict[int, float] = {}
    todo = list(range(len(nodes)))
    while todo:
        left = []
        for i in todo:
            output, begin, needs = nodes[i][3], nodes[i][4] / 1e3, nodes[i][5]
            if any(need[0] not in sent for need in needs):
                left.append(i)
                continue
            after = [(ends if kind else sent)[at] + delay / 1e3 for at, kind, delay in (n[:3] for n in needs)]
            sent[i] = max([max(0.0, begin - base), *after])
            ends[i] = sent[i] + ttft + output * itl
        if len(left) == len(todo):
            raise ValueError("the schedule has requests that wait for each other")
        todo = left
    arrivals = [at for i, at in sent.items() if not nodes[i][0].endswith(":primer")]
    return arrivals, max(ends.values(), default=0.0)


RULES = {
    "waited_for_first_seat": "First seat after the wait limit, or never",
    "refused_many_times": f"One turn refused {MANY_REFUSALS} times or more",
    "refused_after_served": "Refused at the door after being served",
    "waited_after_giving_way": f"Gave its seat to another user, then waited {LONG_WAIT_S} s or more",
    "lost_seat_for_a_moment": f"Lost its seat and got it back within {QUICK_RESEAT_S} s",
    "subagent_left_behind": f"A sub-agent waited {SUBAGENT_WAIT_S} s or more after its parent ended",
    "cache_lost": "Came back and had to recompute more than half of its context",
    "slow_tokens": f"A turn took over {SLOW_TOKENS} times the target per token",
    "failed": "A request ended without a 200",
    "late_in_a_row": "Most turns in a row that were not on time",
}


def user_events(user: User, tier: Tier, run: Run, log: list[dict], targets: dict) -> Iterator[tuple]:
    """What went wrong for one user, over the whole run: (rule, size, time, text)."""
    limit = math.inf if tier.limit_s is None else tier.limit_s
    since = in_line_since(user)
    if user.let_in is None:
        if run.end - user.came > limit:
            waited = run.end - user.came
            yield "waited_for_first_seat", waited, user.came, f"never let in, {waited:.0f} s"
    elif since is not None and user.let_in - since > limit:
        waited = user.let_in - since
        yield "waited_for_first_seat", waited, user.came, f"let in after {waited:.0f} s in line"
    served = min((turn.first for turn in user.turns if turn.first is not None), default=math.inf)
    if later := [at for at in user.refused if at > served]:
        yield "refused_after_served", len(later), later[0], f"refused {len(later)} times"

    seat_times, gave_way, lost = defaultdict(list), [], {}
    root_ended = None
    for row in log:
        session, at = row["session"], row["t"]
        if row["event"] == "seat":
            seat_times[session].append(at)
            if session in lost and at - lost[session][0] <= QUICK_RESEAT_S:
                gone = at - lost[session][0]
                yield "lost_seat_for_a_moment", 1, at, f"{lost[session][1]}, back after {gone:.1f} s"
            lost.pop(session, None)
        elif row["event"] == "unseat":
            lost[session] = (at, row["why"])
            if row["why"] in GAVE_WAY:
                gave_way.append(at)
            if row["why"] == "session_final" and session == user.name:
                root_ended = at

    by_session, row_of_late, longest = defaultdict(list), 0, (0, 0.0)
    for turn in user.turns:
        by_session[turn.session].append(turn)
        target = targets.get(turn.policy_class or tier.policy_class, (tier.ttft_s, tier.itl_s))
        wait = (run.end if turn.first is None else turn.first) - turn.sent
        text = f"{wait:.0f} s to first token" if turn.first is not None else "never served"
        refusals = len(turn.refused) + len(turn.expired)
        if refusals >= MANY_REFUSALS:
            yield "refused_many_times", refusals, turn.sent, f"refused {refusals} times"
        if turn.status not in (200, None):
            yield "failed", 1, turn.sent, f"status {turn.status}"
        if target[1] and turn.itl_s > SLOW_TOKENS * target[1]:
            yield "slow_tokens", turn.itl_s / target[1], turn.sent, f"{turn.itl_s * 1e3:.0f} ms a token"
        if turn.session != user.name and root_ended is not None and turn.sent > root_ended:
            if wait >= SUBAGENT_WAIT_S:
                yield "subagent_left_behind", wait, turn.sent, text
        i = bisect.bisect_right(gave_way, turn.sent) - 1
        if wait >= LONG_WAIT_S and i >= 0:
            if not any(gave_way[i] < at <= turn.sent for at in seat_times[turn.session]):
                yield "waited_after_giving_way", wait, turn.sent, text
        row_of_late = row_of_late + 1 if on_time(turn, turn.sent, target, run.end) is False else 0
        longest = max(longest, (row_of_late, turn.sent))
    if longest[0]:
        yield "late_in_a_row", longest[0], longest[1], f"{longest[0]} turns"

    for session, turns in by_session.items():
        unseated = sorted(row["t"] for row in log if row["session"] == session and row["event"] == "unseat")
        seen, last = 0, None
        for turn in turns:
            if turn.status is None:
                continue
            prompt = min(seen, turn.prompt)
            if last is not None and turn.reused is not None and prompt >= RETURN_PROMPT_TOKENS:
                away = bisect.bisect_right(unseated, turn.sent) > bisect.bisect_left(unseated, last)
                if (away or turn.sent - last >= RETURN_GAP_S) and turn.reused < RETURN_REUSED * prompt:
                    text = f"reused {turn.reused:,} of {prompt:,} tokens"
                    yield "cache_lost", prompt - turn.reused, turn.sent, text
            seen, last = max(seen, turn.prompt), turn.end or last


def report_users(tiers: list[Tier], users: dict[str, User], run: Run, targets: dict) -> dict:
    logs = defaultdict(list)
    for row in run.seats:
        logs[root_of(row["session"], run.parents)].append(row)
    by_name = {tier.name: tier for tier in tiers}
    totals = Counter(user.tier for user in users.values())
    found: dict[str, list] = {rule: [] for rule in RULES}
    for user in users.values():
        if user.tier in by_name:
            for rule, size, at, text in user_events(user, by_name[user.tier], run, logs[user.name], targets):
                found[rule].append((size, user.tier, user.name, at, text))
    report = {}
    for rule, events in found.items():
        hit = {name: {event[2] for event in events if event[1] == name} for name in by_name}
        worst: dict[str, dict] = {}
        for size, tier, name, at, text in sorted(events, reverse=True):
            if len(worst) == 5:
                break
            worst.setdefault(name, {"tier": tier, "user": name, "minute": round(at / 60, 1), "what": text})
        report[rule] = {
            "events": len(events),
            "users": {name: len(names) for name, names in hit.items()},
            "users_share": {name: ratio(len(names), totals[name]) for name, names in hit.items()},
            "worst": list(worst.values()),
        }
    return report


def show(value: Any, digits: int = 0) -> str:
    if isinstance(value, list):
        return " / ".join(show(item, digits) for item in value)
    return "-" if value is None else f"{value:,.{digits}f}"


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    lines = [head, ["---"] * len(head), *rows]
    return ["| " + " | ".join(line) + " |" for line in lines] + [""]


def render(score: dict) -> str:
    tiers = score["tiers"]
    out = [f"# Score, minutes {score['minutes']}", ""]
    if not score["scheduler_logs"]:
        out += ["No scheduler logs, so who was let in, and when, is not recorded. What needs it shows -.", ""]
    if score["clock_offset_s"]:
        out += [f"The scheduler's clock is {score['clock_offset_s']:.3f} s ahead of the client's; corrected.", ""]
    if score["turns_without_tier"]:
        out += [f"{score['turns_without_tier']} turns are left out: their tier is not known.", ""]
    if not any(tier["on_time"]["turns_sent"] for tier in tiers.values()):
        out += ["**No turns were sent in these minutes.** Choose minutes of the run with `--minutes`.", ""]

    out += ["## On-time shares", ""]
    rows = []
    for name, tier in tiers.items():
        views = tier["on_time"]
        goal = views["goal"]
        met = "-"
        if goal is not None and views["admitted_turns"] is not None:
            met = "yes" if views["admitted_turns"] >= goal else "NO"
        shares = [views[key] for key in ("admitted_turns", "offered_turns", "admitted_users", "offered_users")]
        counts = [views["users"], views["turns_sent"], views["turns_unfinished"]]
        rows.append([name, show(goal, 2), met, *(show(x, 3) for x in shares), *(show(x) for x in counts)])
    head = ["Tier", "Goal", "Met", "Admitted turns", "Offered turns", "Admitted users", "Offered users"]
    out += table(head + ["Users", "Turns sent", "Unfinished"], rows)
    out += ["The goal is judged on admitted turns. The user columns are the share of users who got the goal.", ""]

    out += ["## Output", ""]
    rows = [
        [name, show(t["on_time"]["on_time_tokens_s"]), show(t["on_time"]["all_tokens_s"])]
        for name, t in tiers.items()
    ]
    total = score["output"]
    rows.append(["All", show(total["on_time_tokens_s"]), show(total["all_tokens_s"])])
    if score["weights"]:
        label = ", ".join(f"{name} {weight:g}" for name, weight in score["weights"].items())
        weighted = (show(total["weighted_on_time_tokens_s"]), show(total["weighted_all_tokens_s"]))
        rows.append([f"Weighted: {label}", *weighted])
    out += table(["Tier", "On-time tokens a second", "All tokens a second"], rows)
    out += ["Tokens of the turns sent in the window. On time is judged as for offered turns.", ""]

    out += ["## Speed", ""]
    rows = [[n, show(t["on_time"]["ttft_s"], 2), show(t["on_time"]["itl_ms"], 1)] for n, t in tiers.items()]
    out += table(["Tier", "First token s, p50 / p90 / p99", "Token ms, p50 / p90 / p99"], rows)

    out += ["## Promises", ""]
    names = list(tiers)
    checks = [tiers[name]["promises"] for name in names]
    whole = [check["whole_run"] for check in checks]
    lines = [
        ("Wait limit s", [show(c["limit_s"]) for c in checks]),
        ("New users", [show(c["new_users"]) for c in checks]),
        ("Refused before a first seat", [show(c["refused_at_first"]) for c in checks]),
        ("Never let in", [show(c["never_let_in"]) for c in checks]),
        ("First try to seat s, p50 / p90 / longest", [show(c["wait_from_first_try_s"]) for c in checks]),
        ("Accepted into the line", [show(c["accepted_into_line"]) for c in checks]),
        (
            "Accepted, but no seat within the limit",
            [f"{show(c['accepted_but_late'])} ({show(c['accepted_but_late_share'], 3)})" for c in checks],
        ),
        (
            "Late or never from the first try, refusals included",
            [show(c["late_or_never_share"], 3) for c in checks],
        ),
        (
            "Turns after being let in, over the limit",
            [f"{show(c['turns_over_limit'])} of {show(c['turns_after_let_in'])}" for c in checks],
        ),
        ("Longest wait for such a turn s", [show(c["longest_turn_wait_s"]) for c in checks]),
        ("Such turns still waiting over the limit", [show(c["turns_still_waiting_over_limit"]) for c in checks]),
        ("Gave the seat to a waiting user", [show(c["gave_way"]) for c in checks]),
        ("Whole run: longest time in line s", [show(w["longest_in_line_s"]) for w in whole]),
        ("Whole run: the same, times the limit", [show(w["longest_in_line_x_limit"], 2) for w in whole]),
        (f"Whole run: seated after {LATE_IN_LINE} x the limit", [show(w["seated_over_1_1x_limit"]) for w in whole]),
        ("Whole run: refused after being served", [show(w["refused_after_served"]) for w in whole]),
    ]
    if "turns_owed" in tiers[names[0]]["on_time"]:
        views = [tiers[name]["on_time"] for name in names]
        lines.append(("Turns owed", [show(view["turns_owed"]) for view in views]))
        shares = [show(view["offered_and_owed_turns"], 3) for view in views]
        lines.append(("On-time share of turns offered and owed", shares))
    out += table(["Check", *names], [[label, *values] for label, values in lines])

    out += ["## Users with a bad experience, whole run", ""]
    rows = []
    for rule, entry in score["users"].items():
        if entry is None:
            rows.append([RULES[rule], "not recorded", *("-" for _ in names)])
            continue
        cells = [f"{entry['users'][n]} ({show(entry['users_share'][n], 3)})" for n in names]
        rows.append([RULES[rule], show(entry["events"]), *cells])
    out += table(["What happened", "Times", *(f"{name} users" for name in names)], rows)
    for rule, entry in score["users"].items():
        if entry and entry["worst"]:
            out += [f"{RULES[rule]}, worst:", ""]
            for item in entry["worst"]:
                out.append(f"- minute {item['minute']}, {item['tier']}: {item['what']} (`{item['user']}`)")
            out.append("")
    return "\n".join(out)


def score_run(args: argparse.Namespace) -> dict:
    tiers, targets = load_policy(args.policy)
    run = load_run(args.requests, args.refusals, args.scheduler_logs)
    first, last = (float(minute) for minute in args.minutes.split("-"))
    start, stop = first * 60, min(last * 60, run.end)
    plan_tiers: dict[str, str] = {}
    if args.schedule:
        plan = json.loads(args.schedule.read_text())["plan"]
        for turn in run.turns.values():
            slot = plan_slot(turn.session)
            if slot is not None:
                plan_tiers[root_of(turn.session, run.parents)] = plan[slot]["tier"]
    users, unknown = build_users(run, plan_tiers)
    names = {tier.name for tier in tiers}
    measured = any(turn.reused is not None for turn in run.turns.values())
    unknown += sum(len(user.turns) for user in users.values() if user.tier not in names)
    result: dict[str, Any] = {}
    for tier in tiers:
        mine = [user for user in users.values() if user.tier == tier.name]
        result[tier.name] = {
            "on_time": score_tier(tier, mine, run, targets, start, stop),
            "promises": check_promises(tier, mine, run, start, stop),
        }
    keys = ("on_time_tokens_s", "all_tokens_s")
    output = {key: sum(tier["on_time"][key] for tier in result.values()) for key in keys}
    if args.weights:
        for key in keys:
            output[f"weighted_{key}"] = sum(
                args.weights.get(name, 0) * tier["on_time"][key] for name, tier in result.items()
            )
    owed = owed_turns(args.schedule, users, start, stop) if args.schedule else None
    if owed is not None:
        for name, tier in result.items():
            views = tier["on_time"]
            views["turns_owed"] = owed.get(name, 0)
            views["offered_and_owed_turns"] = ratio(
                views["turns_on_time"], views["turns_sent"] - views["turns_unfinished"] + owed.get(name, 0)
            )
    report = report_users(tiers, users, run, targets)
    if not measured:
        report["cache_lost"] = None
    if not run.has_seat_log:
        report.update(dict.fromkeys(NEED_LOGS))
    return {
        "minutes": f"{first:g}-{max(first, round(stop / 60, 1)):g}",
        "scheduler_logs": run.has_seat_log,
        "clock_offset_s": run.clock_offset_s,
        "turns_without_tier": unknown,
        "tiers": result,
        "weights": args.weights,
        "output": output,
        "users": report,
    }


def parse_weights(text: str) -> dict[str, float]:
    return {name: float(weight) for name, weight in (item.split("=") for item in text.split(","))}


def main() -> int:
    parser = argparse.ArgumentParser(description="Score one run of the session scheduler.")
    parser.add_argument("--policy", type=Path, required=True, help="the policy file of the run")
    parser.add_argument("--requests", type=Path, required=True, help="per-request records, JSON lines")
    parser.add_argument("--refusals", type=Path, help="log of offers, refusals and retries")
    parser.add_argument("--scheduler-logs", type=Path, help="folder with the scheduler's decision logs")
    parser.add_argument("--schedule", type=Path, help="the users schedule, to count turns owed")
    parser.add_argument("--minutes", default="15-75", help="scored minutes (default 15-75)")
    parser.add_argument("--weights", type=parse_weights, help="tier weights for output, such as a=2,b=1")
    parser.add_argument("--out", type=Path, required=True, help="folder for score.md and score.json")
    args = parser.parse_args()
    score = score_run(args)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "score.json").write_text(json.dumps(score, indent=2) + "\n")
    text = render(score)
    (args.out / "score.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
