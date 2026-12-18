# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize Redis RPCs for cache priming and for lead-in through final drain."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*m")
FIELD = re.compile(r'\b(\w+)="?(\w+)"?')


def calls(file):
    for line in file:
        if "Redis admission rpc" in line:
            line = ANSI.sub("", line)
            ts_ms = datetime.fromisoformat(line.split()[0]).timestamp() * 1000
            yield ts_ms, dict(FIELD.findall(line))


def latency(samples):
    samples.sort()
    return {
        f"p{p}": round(samples[math.ceil(len(samples) * p / 100) - 1] / 1000, 3)
        for p in (50, 95)
    }


def rpc_stats(rows):
    times = defaultdict(list)
    peaks = Counter()
    pending = grants = waiting = 0
    revisions = set()
    for fe, row in rows:
        op = row["op"]
        times[op].append(int(row["elapsed_us"]))
        if op == "admit":
            peaks[fe] = max(peaks[fe], int(row["inflight"]))
            waiting += row["waiting"] == "true"
        pending = max(pending, int(row["pending"]))
        grants += int(row["grants"])
        revisions.add(int(row["revision"]))
    if len(revisions) != len(rows):
        raise ValueError("Duplicate Redis RPC revision")
    return {
        "calls": {op: len(t) for op, t in times.items()},
        "rpc_ms": {op: latency(t) for op, t in times.items()},
        "peak_inflight_admissions_by_fe": dict(peaks),
        "initially_waiting": waiting,
        "fallback_checks": len(times.get("check", [])),
        "peak_pending": pending,
        "grants": grants,
    }


def summarize(path: Path) -> dict:
    d = json.loads((path / "driver.json").read_text())
    if d.get("errors") or d.get("lead_in_errors") or "drain_end_ms" not in d:
        raise ValueError(f"{path}: failed or incomplete workload")
    start = d.get("lead_in_start_ms", d["start_ms"])
    prime, traffic = [], []
    for fe in range(4):
        with (path / f"fe{fe}.log").open() as file:
            for ts_ms, row in calls(file):
                if ts_ms >= start:
                    traffic.append((fe, row))
                elif ts_ms >= d.get("prime_start_ms", start):
                    prime.append((fe, row))
    results = {"prime": rpc_stats(prime), "lead_in_and_measured": rpc_stats(traffic)}
    expected = (
        d.get("prime_offered", 0),
        d.get("lead_in_completed", 0) + d["completed"],
    )
    for (phase, report), n in zip(results.items(), expected, strict=True):
        if report["grants"] != n or report["calls"].get("admit", 0) != n:
            raise ValueError(
                f"{path}: {phase} expected {n} admissions and grants. Got {report}"
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({str(run): summarize(run) for run in args.runs}, indent=2))
