# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.11"
# dependencies = ["aiperf==0.13.0", "aiohttp", "numpy", "orjson", "uvloop"]
# ///
"""Run a fixed-rate, open-loop replay of the AgentX Weka 062126-256k workload.

AIPerf identifies the main, flattened and nested agent chains. The sender
samples a shared time boundary per root and its children. It primes active
streams before running lead-in and scored offers without a drain between them.
Each root and all its children use a single frontend, independent of VIP status.
It replaces recorded gaps with fixed spacing and sends token IDs directly to
/v1/completions. It does not wait for previous responses or synthesize chat
text. This measures routing under identical offered traffic across policies.
"""

import argparse
import asyncio
import hashlib
import math
import multiprocessing
import signal
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from multiprocessing.connection import wait
from pathlib import Path

import aiohttp
import numpy as np
import orjson
import uvloop
from aiperf.dataset.loader.weka_trace import WekaTrace, WekaTraceLoader
from aiperf.timing.trajectory_source import _seed_for_trace_lane

TRACE = Path(__file__).resolve().parents[3] / ".hack" / "traces.jsonl"


@dataclass(slots=True)
class Turn:
    root: str
    session: str
    outer: int
    inner: int | None
    timestamp: float
    hashes: np.ndarray
    output: int

    @property
    def key(self):
        return (
            f"{self.root}:{self.outer}:{self.inner if self.inner is not None else '-'}"
        )


def digest(s):
    return hashlib.sha256(s.encode()).digest()


def load_turns(path):
    """Process one root at a time. Keep 32-bit block IDs until dispatch."""
    loader = WekaTraceLoader()
    turns, roots = [], set()
    fingerprint = hashlib.sha256()
    with path.open("rb") as src:
        for line in src:
            fingerprint.update(line)
            trace = WekaTrace.model_validate_json(line)
            root = trace.id
            if root in roots or trace.block_size != 64:
                raise ValueError(
                    f"Expected unique roots and 64-token blocks for {root}"
                )
            roots.add(root)
            # AIPerf 0.13 exposes source indices before it builds chat histories.
            plans = loader._build_reconstruction_plans({root: [trace]})
            streams = [(root, plans.parent_plans[0].normals)]
            streams.extend((p.session_id, p.requests) for p in plans.flat_plans)
            for session, requests in streams:
                for outer, req in requests:
                    turns.append(make_turn(root, session, outer, None, req))
            for child in plans.child_plans:
                for inner, req in zip(
                    child.request_inner_indices, child.requests, strict=True
                ):
                    turns.append(
                        make_turn(
                            root, child.session_id, child.source_outer_idx, inner, req
                        )
                    )
    if len(roots) != 393:
        raise ValueError(f"Expected 393 AgentX roots, got {len(roots)}")
    turns.sort(key=lambda t: (t.timestamp, t.root, t.outer, t.inner or 0))
    return turns, fingerprint.hexdigest()


def balanced_vips(offers, warm_count, fe_by_root):
    """Choose whole roots using planned request counts only, before sending traffic."""
    roots = sorted(fe_by_root, key=lambda root: digest(f"42:{root}"))
    index = {r: i for i, r in enumerate(roots)}
    # Lead-in and four quarters, the same windows per frontend, then 12 shorter intervals.
    volume = np.zeros((len(roots), 37))
    for i, turn in enumerate(offers):
        window = (
            0
            if i < warm_count
            else 1 + 4 * (i - warm_count) // (len(offers) - warm_count)
        )
        row = volume[index[turn.root]]
        row[window] += 1
        row[5 + 4 * window + fe_by_root[turn.root]] += 1
        if i >= warm_count:
            row[25 + 12 * (i - warm_count) // (len(offers) - warm_count)] += 1
    vip, standard = np.arange(39), np.arange(39, len(roots))
    # First spread VIPs over FEs. Then refine the overall 10% share per window.
    for weight in (0.3, 0.05):
        shares = volume / np.maximum(1, volume.sum(axis=0))
        shares[:, 5:25] *= weight
        shares[:, 25:] *= 0.65
        for _ in range(len(vip)):
            err = shares[vip].sum(axis=0) - 0.1 * shares.sum(axis=0)
            costs = np.square(err - shares[vip, None] + shares[standard]).sum(axis=-1)
            i, j = np.unravel_index(costs.argmin(), costs.shape)
            if costs[i, j] + 1e-14 >= err @ err:
                break
            vip[i], standard[j] = standard[j], vip[i]
    return [roots[i] for i in vip], volume[vip, :5].sum(axis=0).astype(int).tolist()


def snapshot(turns):
    """Draw a Weka wall-clock start from the middle half of each root tree."""
    groups = defaultdict(list)
    for turn in turns:
        groups[turn.root].append(turn)
    prime, future, starts = [], [], {}
    for lane, root in enumerate(sorted(groups)):
        tree = groups[root]
        first = tree[0].timestamp
        span = tree[-1].timestamp - first
        rng = np.random.default_rng(_seed_for_trace_lane(42, root, lane))
        cut = rng.uniform(first + 0.25 * span, first + 0.75 * span)
        starts[root] = cut
        previous = {}
        for turn in tree:
            turn.timestamp -= cut
            if turn.timestamp < 0:
                previous[turn.session] = turn
                continue
            # Warm only streams with both a predecessor and a future turn.
            if turn.session in previous:
                prime.append(replace(previous.pop(turn.session), output=1))
            future.append(turn)
    for phase in (prime, future):
        phase.sort(key=lambda t: (t.timestamp, t.root, t.outer, t.inner or 0))
    return prime, future, starts


def make_turn(root, session, outer, inner, req):
    if len(req.hash_ids) * 64 != req.input_length:
        raise ValueError(f"Unaligned input for {root}:{outer}:{inner}")
    return Turn(
        root,
        session,
        outer,
        inner,
        req.t,
        np.array(req.hash_ids, dtype=np.uint32),
        max(1, req.output_length),
    )


def now_ms():
    return time.time_ns() / 1e6


def payload(turn, blocks, root_number, model, priority):
    # The first token scopes the synthetic block to its source trace. The
    # remaining deterministic tokens encode the local hash without cache bust.
    tokens = blocks[turn.hashes]
    tokens[:, 0] = root_number + 256
    return orjson.dumps(
        {
            "model": model,
            "prompt": tokens.ravel(),
            "max_tokens": turn.output,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
            "nvext": {
                "extra_fields": ["worker_id", "timing"],
                "agent_hints": {"strict_priority": priority},
            },
        },
        option=orjson.OPT_SERIALIZE_NUMPY,
    )


async def read_stream(response, row):
    async for line in response.content:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            return
        # The interior tokens carry neither timestamps nor aggregate metrics.
        if (
            row["first_ms"] is not None
            and row["internal_id"] is not None
            and b'"error"' not in data
            and b'"prompt_tokens"' not in data
            and b'"worker_id"' not in data
            and b'"timing"' not in data
        ):
            continue
        chunk = orjson.loads(data)
        if error := chunk.get("error"):
            row["error"] = str(error)[:300]
            return
        if row["internal_id"] is None and chunk.get("id"):
            row["internal_id"] = (
                chunk["id"].removeprefix("chatcmpl-").removeprefix("cmpl-")
            )
        if row["first_ms"] is None and any(
            c.get("text") for c in chunk.get("choices", [])
        ):
            row["first_ms"] = now_ms()
            row["ttft_ms"] = row["first_ms"] - row["start_ms"]
        ext = chunk.get("nvext") or {}
        worker = (ext.get("worker_id") or {}).get("decode_worker_id")
        if worker is not None:
            row["worker_id"] = str(worker)
        if timing := ext.get("timing"):
            row["timing"] = timing
        if usage := chunk.get("usage"):
            row["prompt_tokens"] = usage["prompt_tokens"]
            row["completion_tokens"] = usage["completion_tokens"]
            row["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get(
                "cached_tokens"
            )
    row["error"] = "missing [DONE]"


def prepare(args):
    turns, fingerprint = load_turns(args.trace)
    count = math.ceil(args.rate * args.duration)
    warm_count = math.ceil(args.lead_in_rate * args.lead_in)
    prime, future, starts = snapshot(turns)
    total = warm_count + count
    if total > len(future):
        raise ValueError(
            f"{total} offers exceed {len(future)} turns after trajectory starts"
        )
    roots = {r: i for i, r in enumerate(sorted({t.root for t in turns}))}
    fe_by_root = {r: digest(f"fe:42:{r}")[0] % 4 for r in roots}
    if len({t.key for t in turns}) != len(turns):
        raise ValueError("Duplicate source turn IDs")
    nblocks = 1 + max(int(t.hashes.max()) for t in turns)
    blocks = np.random.default_rng(42).integers(
        1024, 32000, (nblocks, 64), dtype=np.uint32
    )
    offers = future[:total]
    vip, vip_counts = balanced_vips(offers, warm_count, fe_by_root)
    args.out.mkdir(exist_ok=True, parents=True)
    summary = dict(
        rate=args.rate,
        duration=args.duration,
        urls=args.urls,
        model=args.model,
        trace=str(args.trace),
        sha256=fingerprint,
        vip_roots=vip,
        vip_method="seed 42, 39 whole roots, greedy swaps minimizing squared error from 10% of scheduled requests per quarter with FE weights 0.30 then 0.05 and 12 subwindows with weight 0.65",
        vip_lead_in=vip_counts[0],
        vip_by_quarter=vip_counts[1:],
        frontend_assignment="root-pinned sha256(fe:42:<root>)[0] % 4",
        fe_by_root=fe_by_root,
        reports_with_cache_usage=0,
        reports_with_cache_hits=0,
        missing_ttft=0,
        token_count_mismatches=0,
        missing_internal_id=0,
        seed=42,
        turns=len(turns),
        trajectory_start_s=starts,
        trajectory_ratio=[0.25, 0.75],
        post_snapshot_turns=len(future),
        prime_offered=len(prime),
        prime_concurrency=args.prime_concurrency,
        lead_in_s=args.lead_in,
        lead_in_rate=args.lead_in_rate,
        lead_in_offered=warm_count,
        lead_in_completed=0,
        lead_in_errors=0,
        lead_in_inflight_at_start=0,
        lead_in_pending_at_end=0,
        offered=count,
        completed=0,
        errors=0,
        peak_inflight=0,
        mode="AIPerf 0.13 Weka chains, fixed rate per phase, token IDs",
    )
    summary["schedule_sha256"] = hashlib.sha256(
        orjson.dumps(
            [
                args.rate,
                args.lead_in_rate,
                warm_count,
                len(prime),
                [
                    (
                        t.key,
                        t.session,
                        t.output,
                        len(t.hashes),
                        fe_by_root[t.root],
                        t.root in vip,
                    )
                    for t in prime + offers
                ],
            ]
        )
    ).hexdigest()
    print(
        f"Priming {len(prime)} active streams, then {warm_count} lead-in and {count} scored offers",
        flush=True,
    )
    # The prime session closes before forking. All senders share the same clock.
    summary["prime_start_ms"] = now_ms()
    asyncio.run(prime_cache(args, summary, prime, roots, blocks))
    summary["prime_end_ms"] = now_ms()
    delay = (1.0 if args.shard_by_fe else 0.0) + warm_count / args.lead_in_rate
    start, epoch = time.monotonic() + delay, now_ms() + delay * 1000
    summary.update(
        lead_in_start_ms=epoch - warm_count * 1000 / args.lead_in_rate,
        start_ms=epoch,
        end_ms=epoch + args.duration * 1000,
        driver_processes=4 if args.shard_by_fe else 1,
    )
    (args.out / "driver.json").write_bytes(
        orjson.dumps(summary, option=orjson.OPT_INDENT_2)
    )
    print(
        f"Loaded {len(turns)} AgentX turns. Sending {count} requests to {args.urls}",
        flush=True,
    )
    return summary, offers, roots, blocks, start


async def issue(client, args, summary, roots, blocks, turn, scheduled_ms, phase):
    fe = summary["fe_by_root"][turn.root]
    priority = int(turn.root in summary["vip_roots"])
    request_id = f"{phase}:{turn.key}"
    headers = {
        "Content-Type": "application/json",
        "X-Request-ID": request_id,
        "X-Dynamo-Session-ID": turn.session,
        "X-Dynamo-Request-Strict-Priority": str(priority),
    }
    if turn.session != turn.root:
        headers["X-Dynamo-Parent-Session-ID"] = turn.root
    row = dict(
        request_id=request_id,
        internal_id=None,
        root=turn.root,
        session=turn.session,
        outer=turn.outer,
        inner=turn.inner,
        fe=fe,
        priority=priority,
        vip=bool(priority),
        isl=len(turn.hashes) * 64,
        osl=turn.output,
        scheduled_ms=scheduled_ms,
        first_ms=None,
        ttft_ms=None,
        prompt_tokens=None,
        completion_tokens=None,
        cached_tokens=None,
        worker_id=None,
        error=None,
        status=0,
    )
    body = payload(turn, blocks, roots[turn.root], args.model, priority)
    row["start_ms"] = now_ms()
    try:
        async with client.post(
            args.urls[fe] + "/v1/completions", data=body, headers=headers
        ) as resp:
            del body
            row["status"] = resp.status
            if resp.status == 200:
                await read_stream(resp, row)
                if resp.headers.get("X-Request-ID", request_id) != request_id:
                    row["error"] = "X-Request-ID mismatch"
            else:
                row["error"] = (await resp.text())[:300] or f"HTTP {resp.status}"
    except (aiohttp.ClientError, TimeoutError, orjson.JSONDecodeError) as exc:
        row["error"] = repr(exc)[:300]
    except asyncio.CancelledError:
        row["error"] = "drain timeout"
    row["end_ms"] = now_ms()
    if not row["error"] and row["completion_tokens"] is None:
        row["error"] = "missing usage"
    return row


async def prime_cache(args, summary, turns, roots, blocks):
    limit = asyncio.Semaphore(args.prime_concurrency)

    async def one(turn):
        async with limit:
            row = await issue(
                client, args, summary, roots, blocks, turn, now_ms(), "prime"
            )
            if (
                row["error"]
                or row["prompt_tokens"] != row["isl"]
                or row["completion_tokens"] != 1
            ):
                raise RuntimeError(
                    f"Cache prime failed for {turn.key}: {row['error'] or 'unexpected usage'}"
                )
            output.write(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE))

    async with aiohttp.ClientSession() as client:
        with (args.out / "prime.jsonl").open("wb") as output:
            async with asyncio.TaskGroup() as group:
                for turn in turns:
                    group.create_task(one(turn))


async def replay(args, plan, shard=None):
    summary, turns, roots, blocks, start = plan
    fe_by_root, epoch = summary["fe_by_root"], summary["start_ms"]
    filename = "requests.jsonl" if shard is None else f"client-{shard}.jsonl"
    warm_file = "lead-in.jsonl" if shard is None else f"lead-in-{shard}.jsonl"
    active, warming = set(), set()

    async def send(turn, scheduled_ms, warm):
        row = await issue(
            client,
            args,
            summary,
            roots,
            blocks,
            turn,
            scheduled_ms,
            "lead" if warm else "agentx",
        )
        request_id = row["request_id"]
        if warm:
            summary["lead_in_inflight_at_start"] += (
                row["start_ms"] <= epoch < row["end_ms"]
            )
            failed = (
                row["error"]
                or row["prompt_tokens"] != row["isl"]
                or row["completion_tokens"] != row["osl"]
            )
            summary["lead_in_errors" if failed else "lead_in_completed"] += 1
            warm_output.write(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE))
            return
        if row["error"]:
            summary["errors"] += 1
            if summary["errors"] <= 3:
                print(request_id, row["error"], flush=True)
        else:
            summary["completed"] += 1
            summary["missing_internal_id"] += row["internal_id"] is None
            summary["missing_ttft"] += row["ttft_ms"] is None
            summary["token_count_mismatches"] += (
                row["prompt_tokens"] != row["isl"]
                or row["completion_tokens"] != row["osl"]
            )
            if row["cached_tokens"] is not None:
                summary["reports_with_cache_usage"] += 1
                summary["reports_with_cache_hits"] += row["cached_tokens"] > 0
        output.write(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE))

    timeout = aiohttp.ClientTimeout(total=args.lead_in + args.duration + args.grace)
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0), timeout=timeout
    ) as client:
        with (
            (args.out / filename).open("wb") as output,
            (args.out / warm_file).open("wb") as warm_output,
        ):
            async with asyncio.TaskGroup() as group:
                for i, turn in enumerate(turns):
                    if shard is not None and fe_by_root[turn.root] != shard:
                        continue
                    n = i - summary["lead_in_offered"]
                    offset = n / (args.lead_in_rate if n < 0 else args.rate)
                    await asyncio.sleep(max(0, start + offset - time.monotonic()))
                    if len(active) >= args.max_inflight:
                        raise RuntimeError(
                            "Driver in-flight limit reached. Reduce the offered rate."
                        )
                    if offset == 0 and now_ms() < epoch:
                        await asyncio.sleep(0.001)
                    task = group.create_task(
                        send(turn, epoch + offset * 1000, offset < 0)
                    )
                    active.add(task)
                    if offset < 0:
                        warming.add(task)
                        task.add_done_callback(warming.discard)
                    task.add_done_callback(active.discard)
                    summary["peak_inflight"] = max(
                        summary["peak_inflight"], len(active) - len(warming)
                    )
                await asyncio.sleep(max(0, start + args.duration - time.monotonic()))
                summary["pending_at_end"] = len(active) - len(warming)
                summary["lead_in_pending_at_end"] = len(warming)
                if active:
                    _, pending = await asyncio.wait(list(active), timeout=args.grace)
                    for task in pending:
                        task.cancel()
    summary["drain_end_ms"] = now_ms()
    if shard is not None:
        (args.out / f"client-{shard}.json").write_bytes(orjson.dumps(summary))


def run_shard(args, plan, shard):
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    uvloop.run(replay(args, plan, shard))


def run(args):
    plan = prepare(args)
    summary = plan[0]
    if not args.shard_by_fe:
        asyncio.run(replay(args, plan))
    else:
        ctx = multiprocessing.get_context("fork")
        children = [
            ctx.Process(target=run_shard, args=(args, plan, fe)) for fe in range(4)
        ]

        def stop(*_):
            raise SystemExit(143)

        signal.signal(signal.SIGTERM, stop)
        try:
            for child in children:
                child.start()
            pending = {child.sentinel: child for child in children}
            while pending:
                for sentinel in wait(pending):
                    child = pending.pop(sentinel)
                    child.join()
                    if child.exitcode:
                        raise RuntimeError(
                            f"Driver process {child.pid} exited with {child.exitcode}"
                        )
        finally:
            for child in children:
                if child.is_alive():
                    child.terminate()
                    child.join()
        parts = [
            orjson.loads((args.out / f"client-{i}.json").read_bytes()) for i in range(4)
        ]
        for field in (
            "errors",
            "completed",
            "missing_ttft",
            "missing_internal_id",
            "token_count_mismatches",
            "reports_with_cache_usage",
            "reports_with_cache_hits",
            "pending_at_end",
            "lead_in_completed",
            "lead_in_errors",
            "lead_in_pending_at_end",
            "lead_in_inflight_at_start",
        ):
            summary[field] = sum(p[field] for p in parts)
        summary["drain_end_ms"] = max(p["drain_end_ms"] for p in parts)
        intervals = []
        for prefix, filename, expected in [
            ("client", "requests.jsonl", summary["offered"]),
            ("lead-in", "lead-in.jsonl", summary["lead_in_offered"]),
        ]:
            records = []
            for i in range(4):
                with (args.out / f"{prefix}-{i}.jsonl").open("rb") as src:
                    for line in src:
                        row = orjson.loads(line)
                        records.append((row["scheduled_ms"], line))
                        if prefix == "client":
                            intervals.extend(
                                [(row["start_ms"], 1), (row["end_ms"], -1)]
                            )
            if len(records) != expected:
                raise RuntimeError(f"Driver lost {prefix} requests")
            with (args.out / filename).open("wb") as out:
                out.writelines(line for _, line in sorted(records))
        active = 0
        for _, change in sorted(intervals):
            active += change
            summary["peak_inflight"] = max(active, summary["peak_inflight"])
    (args.out / "driver.json").write_bytes(
        orjson.dumps(summary, option=orjson.OPT_INDENT_2)
    )
    print(
        {
            k: summary[k]
            for k in ("completed", "errors", "peak_inflight", "pending_at_end")
        },
        flush=True,
    )

    if summary["lead_in_errors"]:
        raise RuntimeError(f"{summary['lead_in_errors']} lead-in requests failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--urls",
        required=True,
        type=lambda s: [u.strip().rstrip("/") for u in s.split(",")],
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", default="demo")
    parser.add_argument("--trace", type=Path, default=TRACE)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument(
        "--duration", type=float, default=120, help="Scored offer duration in seconds"
    )
    parser.add_argument(
        "--lead-in",
        type=float,
        default=30,
        help="Unscored seconds before measurement",
    )
    parser.add_argument(
        "--lead-in-rate", type=float, help="Defaults to the measured rate"
    )
    parser.add_argument("--prime-concurrency", type=int, default=16)
    parser.add_argument("--grace", type=float, default=120)
    parser.add_argument(
        "--max-inflight",
        type=int,
        default=4096,
        help="Outstanding request limit per sender process",
    )
    parser.add_argument(
        "--shard-by-fe",
        action="store_true",
        help="Use one sender process per frontend, keeping the same global schedule",
    )
    args = parser.parse_args()
    if len(args.urls) != 4 or args.rate <= 0 or args.duration <= 0:
        parser.error("Supply four comma-separated URLs and positive rate and duration")
    if args.lead_in_rate is None:
        args.lead_in_rate = args.rate
    if args.lead_in_rate <= 0 or args.lead_in < 0 or args.prime_concurrency < 1:
        parser.error("Use nonnegative lead-in and positive rates and prime concurrency")
    run(args)
