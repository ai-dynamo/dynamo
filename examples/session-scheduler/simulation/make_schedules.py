#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Make the schedules of the suites from the public agent traces.

  make_schedules.py --traces TRACES --inputs INPUTS b-1200-s59 a-1663-s59
  make_schedules.py --traces TRACES --inputs INPUTS --suite short

TRACES is a folder with traces.jsonl of the Hugging Face dataset semianalysisai/cc-traces-weka-062126.
A schedule goes to INPUTS/schedules/<name>-s<seed>. The random numbers are seeded: the files are the
same each time.

A schedule has three files. templates.jsonl has the sessions: the 393 recorded ones, then those that
are cut short because their user leaves. schedule.json has the users: when each one comes and goes, and
which sessions it plays. hints.jsonl has what a client can tell about each request.

The steps: read_sessions() turns the traces into sessions, make_users() draws the users of a base
schedule, and the functions after it change a base schedule: bursts, long stays, leavers, wrong hints.
"""

from __future__ import annotations

import argparse
import copy
import functools
import gc
import hashlib
import heapq
import itertools
import json
import math
import random
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import make_agent_runs
import run_suite
import yaml

DATASET = "semianalysisai/cc-traces-weka-062126"
REVISION = "23f152f6f0f9399a85901b89a6458def0ef16729"
TRACES_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/traces.jsonl"
TRACES_SHA256 = "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276"
FILES = ("schedule.json", "templates.jsonl", "hints.jsonl")
BLOCK = 64  # Tokens of a KV block in the traces
CLOSE_S = 1e-6  # Two times this close are the same

# A session, as the users client of AISimulate reads it, is a list of nodes, one per request:
# [request id, session id, input tokens, output tokens, not before (ms), needs, base, shared, blocks].
# Its prompt is the first `shared` blocks of the node `base`, then `blocks`.
ID, SESSION, OUTPUT, NEEDS, BASE, SHARED, BLOCKS = 0, 1, 3, 5, 6, 7, 8
# A need is [node, START or END of it, delay in ms, kind].
START, END = 0, 1
NEXT_TURN, SPAWN, JOIN, IN_ORDER = 0, 1, 2, 3

# ---------------------------------------------------------------------------------- the traces
# This part does what AISimulate's trace importer does for the AgentX client of aiperf
# (crates/core/src/replay/loadgen/weka.rs): it finds the agents in a trace and what each request waits
# for. The schedules were first made with that importer, and the request ids follow its names.


@dataclass
class Request:
    """One request of a trace. `order` is its place in the trace or in its sub-agent."""

    name: str
    order: int
    start: float
    end: float
    has_time: bool  # The trace says how long it took
    record: dict[str, Any]

    @property
    def hashes(self) -> list[int]:
        return self.record.get("hash_ids") or []

    @property
    def model(self) -> str:
        return self.record["model"]


@dataclass
class Chain:
    """Requests that continue each other's prompt. The tail is the last one that has block hashes."""

    requests: list[Request]
    fork_depth: int = 0  # Blocks that its first request shares with the tail it forked from
    fork_time: float = 0.0
    tail: Request | None = None
    joined: int | None = None  # The chain that took this one over

    def add(self, request: Request) -> None:
        self.requests.append(request)
        if request.hashes:
            self.tail = request


@dataclass
class Stream:
    """One conversation: the main one, a side chain of it, or one of a sub-agent."""

    session: str
    requests: list[Request]
    scope: str  # Streams of the same agent
    place: tuple[int, int]  # Where it starts in the trace
    spawned_by: int = -1  # Place of a request in the main conversation


def read_request(record: dict[str, Any], name: str, order: int, not_before: float = 0.0) -> Request:
    start = max(float(record["t"]), not_before)
    took = float(record.get("api_time") or 0.0)
    return Request(name, order, start, start + max(took, 0.0), took > 0, record)


def by_time(request: Request) -> tuple:
    return request.start, request.order


def shared_blocks(a: list[int], b: list[int]) -> int:
    """Length of the prefix that two lists share."""
    low, high = 0, min(len(a), len(b))
    if a[:high] == b[:high]:
        return high
    while high - low > 1:  # They differ before `high` and not before `low`
        middle = (low + high) // 2
        if a[low:middle] == b[low:middle]:
            low = middle
        else:
            high = middle
    return low


def split_title(requests: list[Request]) -> tuple[list[Request], list[Request]]:
    """Set aside a first request that only makes a title: its prompt has nothing to do with the rest."""
    requests = sorted(requests, key=by_time)
    first, rest = requests[0], requests[1:]
    if not rest or not first.hashes:
        return [], requests
    if any(shared_blocks(first.hashes, other.hashes) for other in rest):
        return [], requests
    if first.record["out"] > 64:
        seen = {block for other in rest for block in other.hashes}
        if not seen.isdisjoint(first.hashes):
            return [], requests
    return [first], rest


def continues(chains: list[Chain], request: Request) -> int | None:
    """The chain whose whole last prompt starts this one. The longest wins."""
    best, longest = None, 0
    for number, chain in enumerate(chains):
        tail = chain.tail
        if tail is None or not longest < len(tail.hashes) <= len(request.hashes):
            continue
        if tail.model != request.model or tail.end > request.start + CLOSE_S:
            continue
        if tail.hashes == request.hashes[: len(tail.hashes)]:
            best, longest = number, len(tail.hashes)
    return best


def find_chains(requests: list[Request]) -> list[list[Request]]:
    """Split the requests of one agent into conversations. The main one is first."""
    chains: list[Chain] = []
    owner: dict[str, int] = {}
    forks: dict[str, list[int]] = {}  # By the request they fork from
    tails: dict[str, Request] = {}
    for request in sorted(requests, key=by_time):
        tails[request.name] = request
        number: int | None = 0
        if not chains:
            chains.append(Chain([]))
        elif request.hashes:
            number = continues(chains, request)
            if number is None and all(chain.tail is None for chain in chains):
                number = 0
        if number is None:
            depth, _, parent = max(
                (shared_blocks(chain.tail.hashes, request.hashes), len(chain.tail.hashes), -index)
                for index, chain in enumerate(chains)
                if chain.tail
            )
            number = len(chains)
            chains.append(Chain([], depth, request.start))
            if depth:
                forks.setdefault(chains[-parent].tail.name, []).append(number)
        owner[request.name] = number
        chains[number].add(request)

    # An agent that edits its context, for example to compact it, forks from its own last request. Put
    # such a fork back behind it: the deepest one that starts after that request ended.
    names = [*forks]
    heapq.heapify(names)
    done: set[str] = set()
    while names:
        name = heapq.heappop(names)
        number = owner[name]
        while chains[number].joined is not None:
            number = chains[number].joined
        chain, tail = chains[number], tails[name]
        if name in done or chain.tail is not tail:
            done.add(name)
            continue
        done.add(name)
        open_forks = [fork for fork in forks[name] if chains[fork].joined is None]
        fits = [fork for fork in open_forks if same_agent(chains[fork], tail)]
        if not fits:
            continue
        chosen = max(fits, key=lambda f: (chains[f].fork_depth, -chains[f].fork_time, -f))
        moved = chains[chosen]
        for request in moved.requests:
            owner[request.name] = number
        chain.requests += moved.requests
        chain.tail, moved.requests, moved.joined = moved.tail, [], number
        for fork in open_forks:  # The others may continue the new tail
            if fork == chosen:
                continue
            first = chains[fork].requests[0]
            depth = shared_blocks(chain.tail.hashes, first.hashes)
            if depth and chain.tail.start <= first.start + CLOSE_S:
                chains[fork].fork_depth = depth
                forks.setdefault(chain.tail.name, []).append(fork)
                done.discard(chain.tail.name)
                heapq.heappush(names, chain.tail.name)
    left = [chain.requests for chain in chains if chain.joined is None]
    return sorted(left, key=lambda requests: by_time(requests[0]))


def same_agent(fork: Chain, tail: Request) -> bool:
    first = fork.requests[0]
    late = first.start - tail.end > 3600 and fork.fork_depth / len(tail.hashes) < 0.5
    in_time = tail.end <= first.start + CLOSE_S
    return fork.fork_depth > 0 and in_time and first.model == tail.model and not late


def conversations(requests: list[Request], name: str, outer: int | None = None) -> list[Stream]:
    """The streams of one agent. The first is its main conversation."""
    title, rest = split_title(requests)
    main, *side = find_chains(rest)
    streams = []
    for number, chain in enumerate([sorted(main + title, key=by_time), *side]):
        session = name if number == 0 else f"{name}:worker:{number - 1}"
        place = (chain[0].order, 0) if outer is None else (outer, number)
        streams.append(Stream(session, chain, name, place))
    return streams


class Needs:
    """What each request waits for: (request, START or END, delay in ms, kind)."""

    def __init__(self) -> None:
        self.of: dict[str, list[tuple[str, int, float, int]]] = {}

    def add(self, request: Request, other: Request, when: int, seconds: float, kind: int) -> None:
        needs = self.of.setdefault(request.name, [])
        if not any((other.name, when, kind) == (n[0], n[1], n[3]) for n in needs):
            needs.append((other.name, when, milliseconds(seconds), kind))


def milliseconds(seconds: float) -> float:
    """To the nanosecond, half up."""
    exact = max(seconds, 0.0) * 1e9
    whole = math.floor(exact)
    return (whole + (exact - whole >= 0.5)) / 1e6


def latest_before(request: Request, stream: Stream) -> Request | None:
    """The last request of another stream that was over when this one was sent."""
    over = [
        other
        for other in stream.requests
        if other.start < request.start and other.end <= request.start + CLOSE_S
    ]
    return max(over, key=lambda other: (other.end, other.start, other.name), default=None)


def read_trace(trace: dict[str, Any]) -> tuple[list[Stream], Needs]:
    """The streams of a trace and what each request waits for, as aiperf replays it: the next turn
    comes the recorded gap after the last one ends, and a sub-agent starts with, or after, the turn of
    the main conversation that spawned it. A later turn waits until it is done."""
    top, subagents = [], []
    for order, record in enumerate(trace["requests"]):
        if record.get("type") == "subagent":
            subagents.append((order, record))
        else:
            top.append(read_request(record, f"outer:{order}", order))
    streams = conversations(top, "root")
    main, side = streams[0].requests, streams[1:]

    def turn_before(order: int) -> int:
        return max((n for n, turn in enumerate(main) if turn.order < order), default=-1)

    def joined_by(order: int, end: float) -> int:
        later = [
            (turn.order, n)
            for n, turn in enumerate(main)
            if turn.order > order and turn.start + CLOSE_S >= end
        ]
        return min(later)[1] if later else -1  # None: nothing waits for it

    # Streams that the same turn spawns and the same turn waits for are a group. It starts with the
    # first of them. [start, streams] by (spawning turn, joining turn)
    groups: list[dict[tuple[int, int], list]] = [{}, {}]
    for order, record in subagents:
        marker = float(record["t"])
        requests = [
            read_request(inner, f"outer:{order}:inner:{n}", n, marker)
            for n, inner in enumerate(record["requests"])
        ]
        spawn = turn_before(order)
        if spawn < 0:
            continue  # Nothing spawned it, and aiperf leaves it out
        end = max([marker, *(request.end for request in requests)])
        if record.get("duration_ms") is not None:
            end = marker + record["duration_ms"] / 1000.0
        group = groups[0].setdefault((spawn, joined_by(order, end)), [marker, []])
        group[0] = min(group[0], marker)
        if requests:
            new = conversations(requests, f"subagent:{order}:{record['agent_id']}", order)
            group[1] += new
            streams += new
    for stream in side:
        first = stream.requests[0]
        end = max(request.end for request in stream.requests)
        key = (max(turn_before(first.order), 0), joined_by(first.order, end))
        group = groups[1].setdefault(key, [first.start, []])
        group[0] = min(group[0], first.start)
        group[1].append(stream)

    needs = Needs()
    for stream in streams:
        for last, request in zip(stream.requests, stream.requests[1:]):
            needs.add(request, last, END, request.start - last.end, NEXT_TURN)
    # Streams of one agent keep their recorded order.
    scopes: dict[str, list[Stream]] = {}
    for stream in streams:
        scopes.setdefault(stream.scope, []).append(stream)
    for scope in scopes.values():
        for stream in scope if len(scope) > 1 else []:
            for request in stream.requests:
                found = [latest_before(request, other) for other in scope if other is not stream]
                last = [other for other in found if other]
                for other in last:
                    implied = any(
                        other.start < later.start and other.end <= later.start + CLOSE_S
                        for later in last
                    )
                    if not implied:
                        needs.add(request, other, END, 0.0, IN_ORDER)
    for (spawn, join), (start, members) in (
        item for kind in groups for item in sorted(kind.items(), key=lambda item: item[0])
    ):
        parent = main[spawn]
        overlaps = parent.has_time and start < parent.end
        for stream in members:
            stream.spawned_by = spawn
            first = stream.requests[0]
            if overlaps:
                needs.add(first, parent, START, first.start - parent.start, SPAWN)
            else:
                needs.add(first, parent, END, first.start - start, SPAWN)
            if join > spawn:
                needs.add(main[join], stream.requests[-1], END, 0.0, JOIN)
    return streams, needs


def first_message(stream: Stream) -> Iterator[tuple[Request, int]]:
    """Each request with the number of its blocks that are in the first user message. aiperf renders
    each stream as its own chat, so streams share no blocks after that."""
    last: list[int] = []
    first = kept = 0
    for request in stream.requests:
        covered = min(request.record["in"] // BLOCK, len(request.hashes))
        common = shared_blocks(last, request.hashes)
        if common == 0:
            first = kept = covered
        else:
            still = min(common, kept)
            first = min(first, still)
            kept = still + max(covered - common, 0)
        yield request, first
        last = request.hashes


def encode(play: str, rows: list[tuple]) -> dict[str, Any]:
    """A session in the client's format. Rows are nodes with the whole prompt as block numbers, and with
    request ids in their needs."""
    place = {row[ID]: number for number, row in enumerate(rows)}
    numbers: dict[Any, int] = {}
    last_of: dict[str, int] = {}
    prompts, nodes = [], []
    for number, (*head, needs, blocks) in enumerate(rows):
        prompt = [numbers.setdefault(block, len(numbers)) for block in blocks]
        prompts.append(prompt)
        near = [place[need[0]] for need in needs]
        if head[SESSION] in last_of:
            near.append(last_of[head[SESSION]])
        base, shared = -1, 0
        for other in near:
            if other < number and (common := shared_blocks(prompts[other], prompt)) > shared:
                base, shared = other, common
        last_of[head[SESSION]] = number
        nodes.append([*head, [[place[n[0]], *n[1:]] for n in needs], base, shared, prompt[shared:]])
    return {"i": -1, "play": play, "blocks": len(numbers), "nodes": nodes}


def cut(session: dict[str, Any], keep: set[int]) -> dict[str, Any]:
    """A session with only these requests."""
    prompts: list[list[int]] = []
    rows = []
    nodes = session["nodes"]
    for number, node in enumerate(nodes):
        prompt = prompts[node[BASE]][: node[SHARED]] if node[BASE] >= 0 else []
        prompts.append(prompt + node[BLOCKS])
        if number in keep:
            needs = [(nodes[need[0]][ID], *need[1:]) for need in node[NEEDS]]
            rows.append((*node[:NEEDS], needs, prompts[-1]))
    return encode(session["play"], rows)


def recorded_hints(streams: list[Stream]) -> dict[str, dict[str, int]]:
    """What a client knows about each request: its output, and when the stream's next request comes
    and how many tokens of it are new. Without a next request: 300 s and none."""
    hints = {}
    main, *others = streams
    held: list[set[int]] = []  # What each earlier stream had sent when it ended
    sent: set[int] = set()  # What the main conversation had sent after this many turns
    turns = 0
    for stream in [main, *sorted(others, key=lambda stream: stream.place)]:
        seen: set[int] = set()
        if stream is not main:
            if stream.spawned_by + 1 < turns:
                sent, turns = set(), 0
            for turn in main.requests[turns : stream.spawned_by + 1]:
                sent.update(turn.hashes)
            turns = stream.spawned_by + 1
            seen |= sent
            # A sub-agent's prompt often repeats that of an earlier one.
            first = stream.requests[0].hashes
            nearest, longest = None, known(first, seen)
            for other in held:
                if (length := known(first, other)) > longest:
                    nearest, longest = other, length
            seen |= nearest or set()
            held.append(seen)
        for request, after in zip(stream.requests, [*stream.requests[1:], None]):
            seen.update(request.hashes)
            gap, new = 300.0, 0
            if after:
                # From the recorded times, before a sub-agent's are moved to its marker
                took = float(request.record.get("api_time") or 0.0)
                gap = float(after.record["t"]) - float(request.record["t"]) - took
                same = shared_blocks(request.hashes, after.hashes)
                cached = (same + known(after.hashes[same:], seen)) * BLOCK
                new = after.record["in"] - min(after.record["in"], cached)
            hints[request.name] = {
                "osl": request.record["out"],
                "next_request_ms": math.floor(round(max(gap, 0.0), 2) * 1000.0 + 0.5),
                "next_new_tokens": new,
            }
    return hints


def known(blocks: list[int], seen: set[int]) -> int:
    """Length of the prefix that was seen before."""
    return next((n for n, block in enumerate(blocks) if block not in seen), len(blocks))


def blake3_id(text: str) -> str:
    """The first 16 digits of the BLAKE3 hash of a short text. AISimulate names a trace with it, and
    Python has no BLAKE3 of its own. Enough for texts up to 64 bytes: one block, no tree."""
    start = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A)
    start += (0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19)
    data = text.encode()
    if len(data) > 64:
        raise ValueError("text is longer than one block")
    padded = data.ljust(64, b"\0")
    words = [int.from_bytes(padded[n : n + 4], "little") for n in range(0, 64, 4)]
    state = [*start, *start[:4], 0, 0, len(data), 0b1011]  # First and last block, and root

    def mix(a: int, b: int, c: int, d: int, x: int, y: int) -> None:
        for word, turn_d, turn_b in ((x, 16, 12), (y, 8, 7)):
            state[a] = (state[a] + state[b] + word) & 0xFFFFFFFF
            state[d] = turned(state[d] ^ state[a], turn_d)
            state[c] = (state[c] + state[d]) & 0xFFFFFFFF
            state[b] = turned(state[b] ^ state[c], turn_b)

    for _ in range(7):
        for n in range(4):
            mix(n, 4 + n, 8 + n, 12 + n, words[2 * n], words[2 * n + 1])
        for n in range(4):
            c, d = 8 + (n + 2) % 4, 12 + (n + 3) % 4
            mix(n, 4 + (n + 1) % 4, c, d, words[8 + 2 * n], words[9 + 2 * n])
        words = [words[n] for n in (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)]
    return b"".join((state[n] ^ state[n + 8]).to_bytes(4, "little") for n in range(2)).hex()


def turned(word: int, bits: int) -> int:
    return (word >> bits | word << (32 - bits)) & 0xFFFFFFFF


def read_session(number: int, line: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One trace as a session, and the hints of its requests."""
    trace = json.loads(line)
    prefix = f"weka:{blake3_id(f'weka.jsonl#{number:06d}')}"
    streams, needs = read_trace(trace)
    root = streams[0].requests[0].start
    first_start = min(request.start for stream in streams for request in stream.requests)
    rows, names = [], {}
    alone = -1  # Blocks that no other request has get a number of their own
    for index, stream in enumerate(streams):
        private = (index + 1) << 40
        for request, first in first_message(stream):
            full, rest = divmod(request.record["in"], BLOCK)
            hashes = request.hashes[:full]
            blocks = hashes[:first] + [block + private for block in hashes[first:]]
            for _ in range(full - len(hashes) + (rest > 0)):
                blocks.append(alone)
                alone -= 1
            waits = [(f"{prefix}:request:{n[0]}", *n[1:]) for n in needs.of.get(request.name, [])]
            row_id = f"{prefix}:request:{request.name}"
            names[row_id] = request.name
            size = (request.record["in"], request.record["out"])
            # Only the first request has a time of its own. The others wait for requests.
            at = milliseconds(min(request.start, root) - first_start)
            session = f"{prefix}:session:{stream.session}"
            rows.append((row_id, session, *size, at, waits, blocks))
    rows.sort(key=lambda row: row[ID])
    hints = recorded_hints(streams)
    session = encode(trace["id"][:12], rows)
    session["i"] = number
    return session, [{"request_id": row[ID], **hints[names[row[ID]]]} for row in rows]


def read_sessions(traces: Path, jobs: int) -> tuple[list[dict], list[dict]]:
    """The recorded sessions with two turns or more, and the hints of all their requests."""
    sessions, hints = [], []
    with traces.open() as file, ProcessPoolExecutor(jobs) as pool:
        lines = (line for line in file if has_two_turns(line))
        # A few at a time, as the traces are large.
        while batch := [*itertools.islice(lines, 4 * jobs)]:
            numbers = range(len(sessions), len(sessions) + len(batch))
            for session, session_hints in pool.map(read_session, numbers, batch):
                sessions.append(session)
                hints += session_hints
    return sessions, hints


def has_two_turns(line: str) -> bool:
    if not line.strip():
        return False
    return sum(r.get("type") != "subagent" for r in json.loads(line)["requests"]) >= 2


# ------------------------------------------------------------------------------- base schedules

HOUR, MINUTE = 3600.0, 60.0
STAY_H = 3.0  # Mean stay of a user
MIN_STAY_MIN, MIN_AWAY_MIN, AWAY_MEAN_MIN = 30.0, 20.0, 90.0
QUIET_MIN = 15.0  # A user is active if it sent a request in the last 15 minutes
FIRST_TOKEN_S, TOKEN_S = 0.5, 0.03  # Speed that the draw assumes, to know when a session is done
PAST_THE_END = 1.5  # A user who stays has sessions for 1.5 times the length of the schedule
CONTEXT_LIMIT = 1048576
CASE_B, CASE_A = (0.09, 0.73, 0.18), (0.017438, 0.140709, 0.841852)  # Gold, silver, bronze
GROUPS = ("priority", "standard", "batch")  # Their names in the seeds of the random draws
LABELS = {
    "priority": ("standard", {"tenant": "A", "tier": "gold"}),
    "standard": ("standard", {"tenant": "B", "tier": "silver"}),
    "batch": ("best_effort", {"tenant": "C", "tier": "bronze"}),
}


@dataclass
class Schedule:
    head: dict[str, Any]  # First line of templates.jsonl
    sessions: list[dict[str, Any]]
    doc: dict[str, Any]  # schedule.json
    hints: list[dict[str, Any]]
    spaced_hints: bool = (
        False  # A space after each comma and colon. It only matters for the checksums
    )
    long_users: list[int] = field(default_factory=list)

    def changed(self, **changes: Any) -> Schedule:
        """A copy to change. Its sessions and hints are not copied: replace them, do not edit them."""
        new = replace(self, head=dict(self.head), doc=copy.deepcopy(self.doc), **changes)
        new.sessions, new.hints = [*new.sessions], [*new.hints]
        return new

    def write(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)

        def write_lines(name: str, values: Iterable[Any], spaced: bool = False) -> None:
            separators = None if spaced else (",", ":")
            with (folder / name).open("w") as file:
                file.writelines(json.dumps(v, separators=separators) + "\n" for v in values)

        (folder / "schedule.json").write_text(json.dumps(self.doc, separators=(",", ":")))
        write_lines("templates.jsonl", itertools.chain([self.head], self.sessions))
        write_lines("hints.jsonl", self.hints, self.spaced_hints)


def timeline(session: dict[str, Any]) -> tuple[list[float], list[float]]:
    """When each request starts and ends, if the session starts at 0 and nothing has to wait."""
    nodes = session["nodes"]
    start: list[Any] = [None] * len(nodes)
    end: list[Any] = [None] * len(nodes)
    for first in range(len(nodes)):
        stack = [first]
        while stack:
            number = stack[-1]
            needs = nodes[number][NEEDS]
            todo = [need[0] for need in needs if start[need[0]] is None]
            if start[number] is None and todo:
                stack += todo
                continue
            stack.pop()
            if start[number] is None:
                times = [(start, end)[when][other] + ms / 1000.0 for other, when, ms, _ in needs]
                start[number] = max([0.0, *times])
                output = nodes[number][OUTPUT]
                end[number] = start[number] + (FIRST_TOKEN_S + output * TOKEN_S)
    return start, end


def share(seed: int, tag: str, key: str) -> float:
    """A number from 0 to 1 that depends on nothing but its name."""
    digest = hashlib.sha256(f"{seed}:{tag}:{key}".encode()).hexdigest()
    return int(digest[:13], 16) / 16.0**13


@dataclass(eq=False)
class User:
    number: int  # In its tier, by arrival
    came: float
    stays: list[list[float]]
    left: float = math.inf
    next_play: float = 0.0  # When its next session starts
    plays: list[tuple[float, int]] = field(default_factory=list)  # Start and session
    active: list[list[float]] = field(default_factory=list)
    back: float = 0.0


def active_users(
    want: Callable[[float], float],
    length: float,
    rng: random.Random,
    times: list[tuple[list[float], list[float]]],
    seed: int,
    group: str,
) -> list[tuple[int, list[tuple[float, float]], list[int]]]:
    """Gold or silver users, so that `want` of them are active at any time. When fewer are, users who
    left come back, and then new ones come. When more are, some leave. Users also leave at a steady
    rate. Returns the number, stays and sessions of each."""
    quiet = QUIET_MIN * MINUTE
    present: list[User] = []
    away: list[User] = []
    users: list[User] = []
    spans = [sorted(zip(*both)) for both in times]

    def play_until(user: User, until: float) -> None:
        while user.next_play <= until and user.next_play < user.left:
            session, start = rng.randrange(len(times)), user.next_play
            user.plays.append((start, session))
            for a, b in spans[session]:
                begin, over = start + a, start + b + quiet
                if user.active and begin <= user.active[-1][1]:
                    user.active[-1][1] = max(user.active[-1][1], over)
                else:
                    user.active.append([begin, over])
            user.next_play = start + max(b for _, b in spans[session])

    def leave(user: User, at: float) -> None:
        user.left = user.stays[-1][1] = at
        user.plays = [play for play in user.plays if play[0] < at]
        user.active = [[a, min(b, at)] for a, b in user.active if a < at]
        present.remove(user)
        u = share(seed, "away", f"{group}:{user.number}:{len(user.stays)}")
        user.back = at + (MIN_AWAY_MIN + -math.log(1.0 - u) * AWAY_MEAN_MIN) * 60
        away.append(user)

    def is_active(user: User, at: float) -> bool:
        if not user.came <= at < user.left:
            return False
        return any(a <= at <= b for a, b in reversed(user.active))

    for minute in range(math.ceil(length / MINUTE)):
        now = minute * MINUTE
        later = now + MINUTE
        for user in present:
            play_until(user, later + quiet)
        for user in [*present]:
            may_leave = now - user.came >= MIN_STAY_MIN * MINUTE
            if may_leave and rng.random() < MINUTE / (STAY_H * HOUR):
                leave(user, now + rng.random() * MINUTE)
        active = [user for user in present if is_active(user, later)]
        target = round(want(min(later, length)))
        while len(active) > target:
            old = [user for user in active if now - user.came >= MIN_STAY_MIN * MINUTE]
            user = rng.choice(old or active)
            active.remove(user)
            leave(user, now + rng.random() * MINUTE)
        due = sorted((user for user in away if user.back <= later), key=lambda user: user.back)
        while len(active) < target:
            at = now + rng.random() * MINUTE
            if due:
                user = due.pop(0)
                away.remove(user)
                at = max(at, user.back)
                user.stays.append([at, math.inf])
            else:
                user = User(len(users), at, [[at, math.inf]])
                users.append(user)
            user.came = user.next_play = at
            user.left = math.inf
            play_until(user, later + quiet)
            present.append(user)
            active.append(user)

    result = []
    for user in users:
        stays = [(a, min(b, length)) for a, b in user.stays if min(b, length) - a > 1.0]
        if stays and stays[-1][1] >= length:
            user.left = math.inf
            play_until(user, PAST_THE_END * length)
        if stays:
            result.append((user.number, stays, [session for _, session in user.plays]))
    return result


def ready_users(
    want: Callable[[float], float], length: float, rng: random.Random
) -> list[list[tuple[float, float]]]:
    """Bronze users, so that `want` of them are there at any time, active or not. Returns the stays of
    each. A place that is free for 20 minutes is used again."""
    places: list[list[list[float]]] = []
    present: list[int] = []

    def leave(place: int, at: float) -> None:
        stay = places[place][-1]
        stay[1] = max(at, stay[0] + 1.0)
        present.remove(place)

    for minute in range(math.ceil(length / MINUTE)):
        now = minute * MINUTE
        target = round(want(min(now + MINUTE, length)))

        def stayed(place: int) -> bool:
            return now - places[place][-1][0] >= MIN_STAY_MIN * MINUTE

        for place in [*present]:
            if stayed(place) and rng.random() < MINUTE / (STAY_H * HOUR):
                leave(place, now + rng.random() * MINUTE)
        while len(present) > target:
            old = [place for place in present if stayed(place)]
            leave(rng.choice(old or present), now + rng.random() * MINUTE)
        if len(present) < target:
            taken = {*present}
            free = [
                place
                for place, stays in enumerate(places)
                if place not in taken and now - stays[-1][1] >= MIN_AWAY_MIN * MINUTE
            ]
            rng.shuffle(free)
            while len(present) < target:
                place = free.pop() if free else len(places)
                if place == len(places):
                    places.append([])
                places[place].append([now + rng.random() * MINUTE, length])
                present.append(place)
    return [[(a, b) for a, b in stays if b - a > 1.0] for stays in places]


def make_users(
    sessions: list[dict[str, Any]],
    hints: list[dict[str, Any]],
    peak: int,
    mix: tuple[float, float, float],
    hours: float,
    arrive_min: float,
    seed: int,
) -> Schedule:
    """A base schedule: `peak` users at once, in the mix of the case. They arrive over the first minutes,
    stay for 3 hours on average, and play one recorded session after another."""
    length = hours * HOUR
    times = [timeline(session) for session in sessions]
    largest = max(node[2] + max(node[OUTPUT], 1) for s in sessions for node in s["nodes"])
    if largest > CONTEXT_LIMIT:
        raise ValueError(f"a request has {largest} tokens, more than the model's {CONTEXT_LIMIT}")

    rng = random.Random(seed)
    slots: list[tuple[str, int, list[tuple[float, float]], list[int]]] = []
    for group, part in zip(GROUPS, mix):

        def want(at: float) -> float:
            return min(1.0, at / (arrive_min * MINUTE)) * peak * part

        if group != "batch":
            for number, stays, plays in active_users(want, length, rng, times, seed, group):
                slots.append((group, number, stays, plays))
        else:
            own = random.Random(f"{seed}:stays:{group}")
            all_stays = filter(None, ready_users(want, length, own))
            slots += ((group, number, stays, []) for number, stays in enumerate(all_stays))
    random.Random(f"{seed}:shuffle").shuffle(slots)

    templates, plan = [*sessions], []
    for group, number, stays, drawn in slots:
        own = random.Random(f"{seed}:user:{group}:{number}")
        plays = iter(drawn)
        entries: list[dict[str, Any]] = []
        for came, left in stays:
            last = left >= length
            end = PAST_THE_END * length if last else left
            now, first = came, True
            while now < end:
                play = next(plays, None)
                if play is None:
                    play = own.randrange(len(sessions))
                starts = [start + now for start in times[play][0]]
                entry = {"play": play, "tmpl": play, "t_star_s": None}
                if first and came > 0:
                    entry["at_s"] = round(came, 3)
                if not last:
                    entry["until_s"] = round(left, 3)
                gone = not last and max(starts) >= end  # It leaves before the session is done
                if gone:
                    keep = {n for n, start in enumerate(starts) if start < end}
                    if not keep:
                        break
                    entry["tmpl"] = len(templates)
                    templates.append({**cut(sessions[play], keep), "i": len(templates)})
                entries.append(entry)
                if gone:
                    break
                now = max(done + now for done in times[play][1])
                first = False
        label, tier = LABELS[group]
        rounded = [[round(a, 3), round(b, 3)] for a, b in stays]
        plan.append({"cls": label, "stays": rounded, "entries": entries, "k": number, **tier})

    head = {
        "schema": "aisim.users.templates",
        "version": 1,
        "block_size": BLOCK,
        "templates": len(templates),
        "cold": len(sessions),
    }
    doc = {
        "schema": "aisim.users.schedule.timed",
        "version": 2,
        "timed": True,
        "seed": seed,
        "users": len(plan),
        "peak": peak,
        "hours": hours,
        "horizon_s": length,
        "warm": False,
        "cooldown_s": 0.0,
        "loss_cooldown_s": 120.0,
        "templates": "templates.jsonl",
        "cold": len(sessions),
        "scenario": scenario(peak, arrive_min, len(sessions), largest),
        "plan": plan,
        "client_headers": True,
        "hints": {"osl": True, "next_turn": True},
        "hint_values": "hints.jsonl",
    }
    return Schedule(head, templates, doc, hints)


def scenario(peak: int, arrive_min: float, sessions: int, largest: int) -> dict[str, Any]:
    """How the users were drawn. The replay does not read it. It has the names and the unused settings
    of the first generator, so that the files stay the same."""
    return {
        "scenario": "day-pc",
        "peak": peak,
        "start": "ramp",
        "ramp_min": arrive_min,
        "join": "cold",
        "stay_h": STAY_H,
        "min_stay_min": MIN_STAY_MIN,
        "min_away_min": MIN_AWAY_MIN,
        "bursts": None,
        "burst_share": 0.2,
        "burst_window_min": 5.0,
        "idle_min_min": 10.0,
        "idle_max_min": 60.0,
        "surge_frac": 0.8,
        "ttft": FIRST_TOKEN_S,
        "itl": TOKEN_S,
        "margin": PAST_THE_END,
        "night_frac": 1.0,
        "day_start_h": 4.0,
        "day_end_h": 14.0,
        "day_ramp_h": 2.0,
        "quiet_min": QUIET_MIN,
        "max_context": {
            "limit": CONTEXT_LIMIT,
            "scale": 1,
            "rule": "end",
            "plays": sessions,
            "plays_over": 0,
            "max_play_peak": largest,
            "rule_text": "a play whose peak (scale x input + output, output at least 1, every request) "
            "exceeds limit is sent without its requests over limit and every request that depends on one",
            "entries_ended": 0,
        },
        "stable_draws": True,
        "stable_rule": "joins per class from Random('<seed>:stays:<class>'), each user's plays from "
        "Random('<seed>:user:<class>:<k>'), user order from Random('<seed>:shuffle')",
        "returns": True,
        "away_mean_min": AWAY_MEAN_MIN,
        "away_rule": "a user that leaves is away min_away_min + Exp(mean away_mean_min) minutes, from "
        "u = sha256('<seed>:away:<class>:<k>:<n>'), n its stays so far; it comes back as the same user "
        "with a new play from its start, before any new user arrives",
    }


# ----------------------------------------------------------------------- changes of a base schedule


def add_burst(source: Schedule, tier: str, minute: int) -> Schedule:
    """Let up to 40 gold or 240 silver users, who would come later, all come within one minute."""
    new = source.changed()
    plan, at = new.doc["plan"], minute * MINUTE
    short, count = {"gold": ("gb", 40), "silver": ("sb", 240)}[tier]
    rng = random.Random(f"p1:{short}:{new.doc['seed']}:t{minute}")
    free = []
    for user in plan:
        near = any(a < at + 60 and b > at - 120 for a, b in user["stays"])
        if user["tier"] == tier and not near:
            free += [(user, stay) for stay in user["stays"] if stay[0] >= at + 60][:1]
    rng.shuffle(free)
    moved = free[:count]
    for user, stay in moved:
        [entry] = [entry for entry in user["entries"] if entry.get("at_s") == stay[0]]
        stay[0] = entry["at_s"] = round(at + rng.uniform(0, 60), 3)
    new.doc["p1_scenario"] = {
        "scen": short,
        "t_s": at,
        "tier": tier,
        "n": len(moved),
        "free": len(free),
        "k": sorted(user["k"] for user, _ in moved),
    }
    return new


def play_alone(session: dict[str, Any], longest_gap: float = 1e9) -> tuple[list, list]:
    """A session on its own, with 1 s and then 15 ms per token for each turn. Returns its stopping
    points as (time, pause), where nothing runs for 30 s or more, and its turns as (start, end, node) in
    order of time."""
    nodes = session["nodes"]
    after: list[list[int]] = [[] for _ in nodes]
    left = [len(node[NEEDS]) for node in nodes]
    for number, node in enumerate(nodes):
        for need in node[NEEDS]:
            after[need[0]].append(number)
    ready = [number for number, count in enumerate(left) if not count]
    ends, turns = [0.0] * len(nodes), []
    while ready:
        number = ready.pop()
        needs = nodes[number][NEEDS]
        start = max([0.0, *(ends[n[0]] + min(longest_gap, n[2] / 1e3) for n in needs)])
        ends[number] = start + 1 + 0.015 * nodes[number][OUTPUT]
        turns.append((start, ends[number], number))
        for other in after[number]:
            left[other] -= 1
            if not left[other]:
                ready.append(other)
    turns.sort(key=lambda turn: turn[0])
    stops, busy = [], 0.0
    for start, end, _ in turns:
        if start - busy >= 30 and busy > 0:
            stops.append((busy, start - busy))
        busy = max(busy, end)
    return stops, turns


def renamed(session: dict[str, Any], number: int, prefix: str) -> dict[str, Any]:
    """A copy with its own request ids, whose needs may be edited."""
    nodes = [
        [prefix + node[ID], *node[1:NEEDS], [[*need] for need in node[NEEDS]], *node[BASE:]]
        for node in session["nodes"]
    ]
    return {**session, "i": number, "nodes": nodes}


def finish(schedule: Schedule) -> Schedule:
    schedule.doc["users"] = len(schedule.doc["plan"])
    schedule.head["templates"] = len(schedule.sessions)
    return schedule


def long_stays(source: Schedule, families: int) -> Schedule:
    """Replace the silver users by `families` users with one long session each: 20 stopping points or
    more in 110 minutes. Pauses are 5 minutes at most. They arrive over 20 minutes."""
    new = source.changed()
    lasts, longest_gap, arrive = 6600, 300.0, 1200.0
    of_request = {hint["request_id"]: hint for hint in source.hints}
    long, seen = [], set()
    for session in source.sessions:
        stops, turns = play_alone(session, longest_gap)
        nodes = session["nodes"]
        # Sub-agents can go on after the main session has ended.
        main_end = max(end for _, end, n in turns if nodes[n][SESSION].endswith(":session:root"))
        enough = sum(at < lasts for at, _ in stops) >= 20 and main_end >= lasts
        if not enough or session["play"] in seen:
            continue
        seen.add(session["play"])
        copied = renamed(session, len(new.sessions), "long:")
        for old, node in zip(nodes, copied["nodes"]):
            for need in node[NEEDS]:
                need[2] = min(need[2], longest_gap * 1000)
            hint = dict(of_request[old[ID]], request_id=node[ID])
            hint["next_request_ms"] = min(hint["next_request_ms"], int(longest_gap * 1000))
            new.hints.append(hint)
        long.append(len(new.sessions))
        new.sessions.append(copied)

    plan, rng = new.doc["plan"], random.Random(new.doc["seed"])
    silver = [number for number, user in enumerate(plan) if user["tier"] == "silver"]
    label = {key: plan[silver[0]][key] for key in ("cls", "tenant", "tier")}
    while len(silver) < families:
        silver.append(len(plan))
        plan.append({**label, "entries": [], "stays": []})
    rng.shuffle(silver)
    drawn: list[int] = []
    while len(drawn) < families:
        order = [*long]
        rng.shuffle(order)
        drawn += order
    for number in silver:
        plan[number].update(entries=[], stays=[])
    for number, session in zip(silver[:families], drawn):
        at = round(rng.uniform(0, arrive), 3)
        play = new.sessions[session]["play"]
        entry = {"play": play, "tmpl": session, "t_star_s": None, "at_s": at}
        plan[number].update(entries=[entry], stays=[[at, new.doc["horizon_s"]]])
    new.long_users = sorted(silver[:families])
    return finish(new)


def add_breaks(source: Schedule) -> Schedule:
    """Let 30 % of the long users go away once for 15 to 60 minutes, at a stopping point 15 to 45 minutes
    into their session. Half of them have a client whose hints tell the true pause. The others' hints
    tell none."""
    new = source.changed()
    rng = random.Random(new.doc["seed"] * 1000 + 17)
    of_request = {hint["request_id"]: hint for hint in source.hints}

    @functools.cache
    def with_break(number: int, quarter: int, tells: bool) -> int | None:
        session = source.sessions[number]
        stops, turns = play_alone(session)
        stops = [stop for stop in stops if 900 <= stop[0] <= 2700]
        if not stops:
            return None
        at, pause = rng.choice(stops)
        longer = (rng.uniform(quarter * 900, quarter * 900 + 900) - pause) * 1000
        prefix = f"away{quarter}{'h' if tells else 'n'}:"
        copied = renamed(session, len(new.sessions), prefix)
        nodes = copied["nodes"]
        starts = {n: start for start, _, n in turns}
        ends = {n: end for _, end, n in turns}
        last = set()  # The last requests of their sessions before the break
        for n, node in enumerate(nodes):
            if starts[n] < at + pause - CLOSE_S:
                continue
            for need in node[NEEDS]:
                if ends[need[0]] <= at + CLOSE_S:
                    need[2] += longer
                    if nodes[need[0]][SESSION] == node[SESSION]:
                        last.add(need[0])
        for n, (old, node) in enumerate(zip(session["nodes"], nodes)):
            hint = dict(of_request[old[ID]], request_id=node[ID])
            if not tells:
                del hint["next_request_ms"], hint["next_new_tokens"]
            elif n in last:
                hint["next_request_ms"] = int(hint["next_request_ms"] + longer)
            new.hints.append(hint)
        new.sessions.append(copied)
        return len(new.sessions) - 1

    users = [*source.long_users]
    rng.shuffle(users)
    wanted, count = round(0.3 * len(users)), 0
    for user in users:
        if count == wanted:
            break
        [entry] = new.doc["plan"][user]["entries"]
        session = with_break(entry["tmpl"], 1 + count % 3, count % 2 == 0)
        if session is not None:
            entry["tmpl"] = session
            count += 1
    return finish(new)


def add_leavers(source: Schedule, tiers: list[str], part: float, to_gold: float = 0.0) -> Schedule:
    """In this part of the stays of these tiers, the user stops for good in the middle of a session and
    does not say so. If it had later stays, they become a new user's. Half of the leavers have a client
    that sends no hints about the next request, and so have as many users who stay: a missing hint does
    not give a leaver away. `to_gold` first turns this part of the silver users into gold ones."""
    new = source.changed()
    seed, plan = new.doc["seed"], new.doc["plan"]
    rng = random.Random(seed * 1000 + 11)
    of_request = {hint["request_id"]: hint for hint in source.hints}
    never = new.doc["horizon_s"] + 1e6

    @functools.cache
    def without_hints(number: int) -> int:
        copied = renamed(source.sessions[number], len(new.sessions), "nohint:")
        for old, node in zip(source.sessions[number]["nodes"], copied["nodes"]):
            if node[ID] not in of_request:  # Two cuts of a session have the same request ids
                hint = {"request_id": node[ID], "osl": of_request[old[ID]]["osl"]}
                of_request[node[ID]] = hint
                new.hints.append(hint)
        new.sessions.append(copied)
        return len(new.sessions) - 1

    @functools.cache
    def in_time(number: int) -> list[int]:
        return [node for _, _, node in play_alone(source.sessions[number])[1]]

    if to_gold:
        silver = [user for user in plan if user["tier"] == "silver"]
        gold = next(user for user in plan if user["tier"] == "gold")
        label = {key: gold[key] for key in ("cls", "tenant", "tier")}
        chosen = random.Random(seed * 1000 + 13).sample(silver, round(to_gold * len(silver)))
        for user in chosen:
            user.update(label)

    stay_on: list[tuple[str, list[dict]]] = []
    left: Counter[str] = Counter()
    silent: Counter[str] = Counter()
    for user in [*plan]:
        tier = user["tier"]
        stays: list[list[dict]] = []
        for entry in user["entries"]:
            if not stays or "at_s" in entry:
                stays.append([])
            stays[-1].append(entry)
        for number, stay in enumerate(stays) if tier in tiers else []:
            leaves, place, after = rng.random(), rng.randrange(len(stay)), rng.uniform(0.1, 0.9)
            if leaves >= part:
                stay_on.append((tier, stay))
                continue
            entry = stay[place]
            nodes = source.sessions[entry["tmpl"]]["nodes"]
            sent = {*in_time(entry["tmpl"])[: max(1, int(len(nodes) * after))]}
            # The first requests that never come. Everything else waits for them.
            held = [
                n
                for n, node in enumerate(nodes)
                if n not in sent and node[NEEDS] and all(need[0] in sent for need in node[NEEDS])
            ]
            starts_late = any(n not in sent and not node[NEEDS] for n, node in enumerate(nodes))
            if len(nodes) < 5 or not held or starts_late:
                stay_on.append((tier, stay))
                continue
            entry["holds"] = [[n, never] for n in held]
            left[tier] += 1
            if left[tier] % 2:
                silent[tier] += 1
                for played in stay[: place + 1]:
                    played["tmpl"] = without_hints(played["tmpl"])
            before = [entry for earlier in stays[:number] for entry in earlier]
            later = [entry for others in stays[number + 1 :] for entry in others]
            if later:
                rest = {key: user[key] for key in user if key not in ("entries", "stays")}
                rest.update(entries=later, stays=user["stays"][number + 1 :])
                plan.append(rest)
            user["entries"] = before + stay[: place + 1]
            break
    for tier in tiers:
        same = [stay for other, stay in stay_on if other == tier]
        for stay in rng.sample(same, min(len(same), silent[tier])):
            for entry in stay:
                entry["tmpl"] = without_hints(entry["tmpl"])
    return finish(new)


def wrong_hints(source: Schedule, part: float) -> Schedule:
    """Multiply each hint by its own factor from 1 - part to 1 + part."""
    new = source.changed(spaced_hints=True)

    def off(request: str, name: str, value: int) -> int:
        digest = hashlib.sha256(f"0:{request}:{name}".encode()).hexdigest()
        factor = 1.0 + part * (2.0 * (int(digest[:16], 16) / 2.0**64) - 1.0)
        return max(1, round(value * factor)) if value > 0 else value

    new.hints = [
        {k: v if k == "request_id" else off(hint["request_id"], k, v) for k, v in hint.items()}
        for hint in source.hints
    ]
    new.doc["hint_noise"] = {
        "p": part,
        "dist": "uniform [1-p, 1+p] per request and field",
        "seed": "0",
        "rows": len(new.hints),
    }
    return new


# ---------------------------------------------------------------------------------- the schedules

# Users at once, mix, hours, minutes over which they arrive
DRAWN: dict[str, tuple[int, tuple[float, float, float], float, float]] = {
    "b-800": (800, CASE_B, 2.0, 10.0),
    "b-1200": (1200, CASE_B, 2.0, 10.0),
    "b-1200-arrive-2": (1200, CASE_B, 2.0, 2.0),
    "b-1200-arrive-30": (1200, CASE_B, 2.0, 30.0),
    "b-1200-arrive-60": (1200, CASE_B, 2.0, 60.0),
    "b-1600": (1600, CASE_B, 5.0, 10.0),
    "a-1663": (1663, CASE_A, 2.0, 10.0),
    "a-3326": (3326, CASE_A, 5.0, 10.0),
    # Not a schedule of its own. The bursts need users who come later.
    "a-1663-5h": (1663, CASE_A, 5.0, 10.0),
}
# The schedule that another one comes from, and the change
CHANGED: dict[str, tuple[str, Callable[..., Schedule], tuple]] = {
    **{
        f"a-1663-{tier}-burst-{minute}": ("a-1663-5h", add_burst, (tier, minute))
        for tier in ("gold", "silver")
        for minute in (30, 120)
    },
    "b-long-1140": ("b-1200", long_stays, (1140,)),
    "b-long-1520": ("b-1200", long_stays, (1520,)),
    "b-long-1140-breaks": ("b-long-1140", add_breaks, ()),
    "b-long-1520-breaks": ("b-long-1520", add_breaks, ()),
    **{
        f"{name}-leave-{who}": (source, add_leavers, (tiers, 0.2))
        for name, source in (("b-1200", "b-1200"), ("b-long", "b-long-1140"))
        for who, tiers in (("gold", ["gold"]), ("silver", ["silver"]), ("both", ["gold", "silver"]))
    },
    "b-gold-near-limit": ("b-1200", add_leavers, (["gold"], 0.0, 0.65)),
    "b-gold-near-limit-leave": ("b-1200", add_leavers, (["gold"], 0.2, 0.65)),
    **{
        f"{source}-hints-{percent}": (source, wrong_hints, (percent / 100,))
        for source in ("a-1663", "b-1200")
        for percent in (20, 50)
    },
}


class Maker:
    def __init__(self, traces: Path, inputs: Path, jobs: int) -> None:
        self.traces, self.inputs, self.jobs = traces, inputs, jobs

    @functools.cached_property
    def recorded(self) -> tuple[list[dict], list[dict]]:
        return read_sessions(self.traces, self.jobs)

    @functools.lru_cache(maxsize=2)
    def source(self, name: str, seed: int) -> Schedule:
        return self.make(name, seed)

    def make(self, name: str, seed: int) -> Schedule:
        if name in DRAWN:
            return make_users(*self.recorded, *DRAWN[name], seed)
        source, change, settings = CHANGED[name]
        return change(self.source(source, seed), *settings)

    def write(self, name: str, seed: int) -> None:
        folder = self.inputs / f"schedules/{name}-s{seed}"
        if all((folder / file).is_file() for file in FILES):
            return
        if name in make_agent_runs.SCHEDULES:
            needed = self.inputs / make_agent_runs.SOURCE
            self.write(*split_name(needed.name))
            make_agent_runs.make(self.inputs, name, seed, **make_agent_runs.SCHEDULES[name])
            return
        # Under another name first, so that a folder with the right name is always complete.
        partial = folder.with_name(folder.name + ".partial")
        is_source = any(name == source for source, *_ in CHANGED.values())
        (self.source if is_source else self.make)(name, seed).write(partial)
        partial.rename(folder)


def split_name(schedule: str) -> tuple[str, int]:
    match = re.fullmatch(r"(.+)-s(\d+)", schedule)
    if not match:
        raise SystemExit(f"{schedule}: a schedule ends in its seed, as in b-1200-s59")
    return match[1], int(match[2])


def in_order(schedule: tuple[str, int]) -> tuple:
    """Schedules that come from the same one follow each other, so that it is made once."""
    name, seed = schedule
    sources = [name]
    while sources[0] in CHANGED:
        sources.insert(0, CHANGED[sources[0]][0])
    return seed, sources


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def compare(folder: Path, checksums: dict[str, str]) -> str:
    """How a schedule compares with inputs.sha256."""
    names = {file: f"schedules/{folder.name}/{file}" for file in FILES}
    if not checksums.keys() & names.values():
        return "made, no checksum to compare with"
    wrong = [f for f, name in names.items() if sha256(folder / f) != checksums.get(name)]
    return f"DIFFERENT: {', '.join(wrong)}" if wrong else "same as inputs.sha256"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("schedule", nargs="*", help="name and seed, for example b-1200-s59")
    parser.add_argument("--suite", choices=("short", "comprehensive"), help="all of a suite")
    parser.add_argument("--traces", type=Path, required=True, help="folder with traces.jsonl")
    parser.add_argument("--inputs", type=Path, required=True, help="the schedules go here")
    parser.add_argument("--jobs", type=int, default=4, help="processes that read the traces")
    args = parser.parse_args()
    wanted = {split_name(schedule) for schedule in args.schedule}
    if args.suite:
        config = yaml.safe_load((run_suite.HERE / "suites.yaml").read_text())
        cells = run_suite.load_cells(config, args.suite)
        wanted |= {split_name(Path(cell["folder"]).name) for cell in cells}
    if not wanted:
        parser.error("name a schedule or a suite")
    can = {*DRAWN, *CHANGED, *make_agent_runs.SCHEDULES}
    cannot = sorted(f"{name}-s{seed}" for name, seed in wanted if name not in can)
    traces = args.traces / "traces.jsonl"
    if not traces.is_file():
        parser.error(f"no {traces}. Get it from {TRACES_URL}")
    if sha256(traces) != TRACES_SHA256:
        parser.error(f"{traces} is not the file at {TRACES_URL}")

    gc.disable()  # Nothing here has cycles, and the collector is slow with this many lists
    checksums = run_suite.load_checksums(run_suite.HERE / "inputs.sha256")
    maker = Maker(traces, args.inputs, args.jobs)
    different = False
    for name, seed in sorted((item for item in wanted if item[0] in can), key=in_order):
        maker.write(name, seed)
        result = compare(args.inputs / f"schedules/{name}-s{seed}", checksums)
        different |= result.startswith("DIFFERENT")
        print(f"{name}-s{seed}: {result}", flush=True)
    for schedule in cannot:
        print(f"{schedule}: no recipe")
    # Every suite has some without a recipe. That is an error only for one that was asked for by name.
    return 1 if different or {*cannot} & {*args.schedule} else 0


if __name__ == "__main__":
    sys.exit(main())
