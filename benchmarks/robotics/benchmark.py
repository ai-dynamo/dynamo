# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark independent RoboLab/MuJoCo clients sharing one Dynamo frontend."""

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import numpy as np
from policies.cosmos3.client import Cosmos3Client

from benchmarks.robotics.panda_lift import make_lift, rollout


def worker(args, index, session, barrier, directory):
    seed = args.seed + index
    result = {"env": index, "seed": seed, "episode_id": session}
    try:
        with closing(Cosmos3Client(remote_uri=args.endpoint)) as client:
            if args.warmup:
                with closing(make_lift(seed, 1, args.control_hz)) as warmup:
                    rollout(warmup, client, 1, episode=session + 1)
                client.reset()
            with closing(make_lift(seed, args.steps, args.control_hz)) as env:
                result.update(
                    rollout(
                        env, client, args.steps, episode=session, start_barrier=barrier
                    )
                )
    except Exception as exc:
        barrier.abort()
        result["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    temporary = directory / f"env-{index}.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(directory / f"env-{index}.json")


def summarize(results, control_hz):
    complete = [r for r in results if "error" not in r]
    metrics = {
        "envs": len(results),
        "completed": len(complete),
        "errors": len(results) - len(complete),
        "lifts": sum(r["success"] for r in complete),
    }
    if len(complete) != len(results):
        return metrics
    elapsed = max(r["end_s"] for r in complete) - min(r["start_s"] for r in complete)
    chunks = [c for r in complete for c in r["chunks"]]
    latencies = [c["client_infer_s"] for c in chunks]
    on_time = sum(
        c["client_infer_s"] <= min(r["open_loop_horizon"], c["shape"][0]) / control_hz
        for r in complete
        for c in r["chunks"]
    )
    events = []
    for c in chunks:
        events.extend([(c["start_s"], 1), (c["start_s"] + c["client_infer_s"], -1)])
    active = peak = 0
    for _, change in sorted(events):
        active += change
        peak = max(active, peak)
    metrics.update(
        wall_s=elapsed,
        chunks=len(chunks),
        chunks_per_s=len(chunks) / elapsed,
        control_steps_per_s=sum(r["steps"] for r in complete) / elapsed,
        chunk_latency_s=dict(
            zip(("p50", "p95", "p99"), np.percentile(latencies, (50, 95, 99)).tolist())
        ),
        chunks_within_deadline=on_time,
        deadline_hit_pct=100 * on_time / len(chunks),
        peak_overlapping_infer_calls=peak,
    )
    return metrics


def run_level(args, count, directory):
    directory.mkdir()
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(count, timeout=args.timeout)
    processes = []
    deadline = time.monotonic() + args.timeout
    try:
        for index in range(count):
            p = ctx.Process(
                target=worker, args=(args, index, uuid4().int >> 80, barrier, directory)
            )
            p.start()
            processes.append(p)
        for p in processes:
            p.join(max(0, deadline - time.monotonic()))
    finally:
        for p in processes:
            if p.is_alive():
                p.kill()
            p.join()
    results = []
    for i, p in enumerate(processes):
        path = directory / f"env-{i}.json"
        if path.exists():
            results.append(json.loads(path.read_text()))
        else:
            results.append(
                {
                    "env": i,
                    "seed": args.seed + i,
                    "error": f"worker exited {p.exitcode} or exceeded {args.timeout}s",
                }
            )
            path.write_text(json.dumps(results[-1], indent=2) + "\n")
    return summarize(results, args.control_hz)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--envs",
        type=int,
        nargs="+",
        default=[1, 2, 4],
        help="Concurrency levels, run in order",
    )
    parser.add_argument(
        "--steps", type=int, default=96, help="Maximum control steps per episode"
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="First environment seed at each level"
    )
    parser.add_argument("--control-hz", type=int, default=15)
    parser.add_argument(
        "--warmup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="One unmeasured policy call per client",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Wall-clock limit per concurrency level, including setup",
    )
    parser.add_argument("--endpoint", required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("edge-bench-" + time.strftime("%Y%m%d-%H%M%S")),
        help="New results directory",
    )
    args = parser.parse_args()
    if min(*args.envs, args.steps, args.control_hz, args.timeout) < 1 or len(
        set(args.envs)
    ) != len(args.envs):
        parser.error(
            "Levels must be unique, and levels, steps, control frequency and timeout must be positive"
        )
    if not 0 <= args.seed <= 2**32 - max(args.envs):
        parser.error("Each environment seed must fit in an unsigned 32-bit integer")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "config": {**vars(args), "output": str(args.output)},
        "stack": {
            k: os.environ[k]
            for k in (
                "ROBOLAB_REVISION",
                "FRONTEND_IMAGE_ID",
                "FRONTEND_RUNTIME",
                "COSMOS_IMAGE_ID",
                "MUJOCO_EGL_DEVICE_ID",
            )
            if k in os.environ
        },
        "levels": [],
    }
    for count in args.envs:
        metrics = run_level(args, count, args.output / f"envs-{count}")
        report["levels"].append(metrics)
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\nEnvs  Complete  Chunks/s  p50 (s)  p95 (s)  On time   Lifts")
    for row in report["levels"]:
        n = row["completed"]
        if "chunk_latency_s" in row:
            print(
                f"{row['envs']:4}  {n:3}/{row['envs']:<3}   {row['chunks_per_s']:7.2f}"
                f"  {row['chunk_latency_s']['p50']:7.2f}  {row['chunk_latency_s']['p95']:7.2f}"
                f"  {row['chunks_within_deadline']:3}/{row['chunks']:<4}  {row['lifts']}/{n}"
            )
        else:
            print(f"{row['envs']:4}    {n}/{row['envs']}     failed")
    print(f"Results: {args.output / 'summary.json'}")
    raise SystemExit(int(any(row["errors"] for row in report["levels"])))


if __name__ == "__main__":
    main()
