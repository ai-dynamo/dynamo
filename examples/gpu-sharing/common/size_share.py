#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
r"""Check which GPU shares meet a low-rate model's latency targets.

For each measured share, prints the engine's load (engine_load) and the average
time to the first TTFT violation (avg_first_sla_violation), and whether the share
passes the ITL, load, and violation checks. Requests are assumed to arrive as a
Poisson process at rps, the rate in requests per second. The checks apply at low
rates, where a request usually finishes before the next one arrives; the load
check (engine_load < 1) rejects shares where requests overlap.
Standard library only.

Inputs are measured with one request in flight: the median TTFT (prefill_ms)
and the median ITL (itl_ms), both in ms.

One share:
    python3 size_share.py --rps 0.1 --osl 256 --ttft-max 20 --itl-max 100 \
        --prefill 243.5 --itl 8.3

Every share in a CSV with columns share,prefill_ms,itl_ms:
    python3 size_share.py --rps 0.1 --osl 256 --ttft-max 20 --itl-max 100 \
        --curves curves.csv
"""

import argparse
import csv
import math
import sys


def poisson(k, lam):
    return math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1)) if k >= 0 else 0.0


def poisson_tail(k0, lam):
    """P(arrivals >= k0), summed directly so that small tails keep their precision."""
    total, k = 0.0, max(k0, 0)
    while True:
        term = poisson(k, lam)
        total += term
        if k > lam and term < total * 1e-17:
            return total
        k += 1


def violation_rate(engine_load, l_max):
    """1 - theta_1 for the queue-length matrix Q on states 0..l_max.

    Power iteration finds the quasi-stationary distribution v; the mass that leaves
    through the top of the queue per step is then 1 - theta_1.
    """
    n = l_max + 1
    p = [poisson(k, engine_load) for k in range(n + 1)]
    # Q[j][to]: the queue goes from j to `to` while the engine finishes one request.
    Q = [
        [p[to - j + 1] if to >= 1 and to - j + 1 >= 0 else 0.0 for to in range(n)]
        for j in range(n)
    ]
    Q[0][0] = p[0] + p[1]
    if n > 1:
        Q[1][0] = p[0]
    # Probability, from each state, of the queue growing past l_max in one step.
    leak = [poisson_tail(l_max - j + 2, engine_load) for j in range(n)]
    v = [1.0 / n] * n
    for _ in range(100_000):
        w = [sum(v[j] * Q[j][to] for j in range(n)) for to in range(n)]
        s = sum(w)
        w = [x / s for x in w]
        done = max(abs(a - b) for a, b in zip(v, w)) < 1e-14
        v = w
        if done:
            break
    return sum(v[j] * leak[j] for j in range(n))


def check(args, prefill_ms, itl_ms):
    """Run the three checks for one share."""
    T_p, F_d = prefill_ms / 1000, itl_ms / 1000
    T_eff = T_p + args.osl * F_d  # engine time per request, served one at a time
    engine_load = args.rps * T_eff
    l_max = math.floor((args.ttft_max - T_p) / T_eff)
    avg_first_sla_violation = (
        0.0
        if l_max < 0 or engine_load >= 1
        else T_eff / violation_rate(engine_load, l_max)
    )
    failed = [
        name
        for name, ok in [
            ("ITL", itl_ms <= args.itl_max),
            ("load", engine_load < 1),
            ("violation", avg_first_sla_violation >= args.avg_first_sla_violation_min),
        ]
        if not ok
    ]
    result = ("fails " + ", ".join(failed)) if failed else "admitted"
    return engine_load, avg_first_sla_violation, result


def load_curves(path):
    """Read share -> (prefill_ms, itl_ms); a share measured twice keeps the slower values."""
    shares = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            share = float(row["share"])
            new = (float(row["prefill_ms"]), float(row["itl_ms"]))
            old = shares.get(share, (0.0, 0.0))
            shares[share] = (max(old[0], new[0]), max(old[1], new[1]))
    return shares


def fmt_time(seconds):
    if seconds > 1e7:
        return "> 100 days"
    for unit, size in (("h", 3600), ("min", 60)):
        if seconds >= size:
            return f"{seconds / size:.1f} {unit}"
    return f"{seconds:.1f} s"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--rps", type=float, required=True, help="requests per second")
    ap.add_argument("--osl", type=int, required=True, help="output tokens per request")
    ap.add_argument("--ttft-max", type=float, required=True, help="TTFT ceiling, s")
    ap.add_argument("--itl-max", type=float, required=True, help="ITL ceiling, ms")
    ap.add_argument(
        "--avg-first-sla-violation-min",
        type=float,
        default=3600,
        help="required average time to the first TTFT violation, s (default 3600)",
    )
    ap.add_argument("--curves", help="CSV with columns share,prefill_ms,itl_ms")
    ap.add_argument("--prefill", type=float, help="one share: median TTFT, ms")
    ap.add_argument("--itl", type=float, help="one share: median ITL, ms")
    args = ap.parse_args()

    if args.curves:
        shares = load_curves(args.curves)
    elif args.prefill is not None and args.itl is not None:
        shares = {None: (args.prefill, args.itl)}
    else:
        ap.error("give --curves, or --prefill and --itl")

    print(
        f"{'share':>6} {'ITL ms':>7} {'engine_load':>11} {'avg_first_sla_violation':>23}  result"
    )
    admitted = []
    for share in sorted(shares, key=lambda s: -1 if s is None else s):
        prefill_ms, itl_ms = shares[share]
        engine_load, avg_first_sla_violation, result = check(args, prefill_ms, itl_ms)
        label = "-" if share is None else share
        print(
            f"{label:>6} {itl_ms:>7.1f} {engine_load:>11.2f}"
            f" {fmt_time(avg_first_sla_violation):>23}  {result}"
        )
        if result == "admitted":
            admitted.append(share)
    if args.curves:
        print(f"\nsmallest admitted share: {min(admitted) if admitted else 'none'}")
    return 0 if admitted else 1


if __name__ == "__main__":
    sys.exit(main())
