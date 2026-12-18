# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSV per 30s of scored offers. Queue depth integrates all waits, including lead-in."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from replay import quantiles, ratio, read_rows


def pressure(spans, begin, end):
    """Return the time-weighted mean waiting and percent of time with any backlog."""
    area = busy = 0
    last = begin
    for start, book in sorted(spans):
        lo, hi = max(begin, start), min(end, book)
        if hi > lo:
            area += hi - lo
            busy += max(0, hi - max(last, lo))
            last = max(last, hi)
    return round(area / (end - begin), 3), ratio(busy, end - begin)


def windows(path):
    run = json.loads((path / "driver.json").read_text())
    rows = list(read_rows(path / "requests.jsonl"))
    events = defaultdict(dict)
    for f in path.glob("fe[0-9]*.jsonl"):
        for e in read_rows(f):
            events[e["fe"], e["request"]][e["event"]] = e["ts_us"]
    queue, submitted, http = [], [], []
    lead = path / "lead-in.jsonl"
    for r in rows + (list(read_rows(lead)) if lead.exists() else []):
        if r["status"] != 200 or r["error"]:
            raise ValueError(f"Failed request {r['request_id']}")
        ev = events[r["fe"], r["internal_id"]]
        queue.append((ev.get("visible", ev["queue"]), ev["book"]))
        submitted.append((ev["queue"], ev["book"]))
        if arrival := r.get("timing", {}).get("request_received_ms"):
            http.append((arrival * 1000, ev["book"]))
    start = round(run["start_ms"] * 1000)
    stop = round(run["end_ms"] * 1000)
    for begin in range(start, stop, 30_000_000):
        end = min(begin + 30_000_000, stop)
        offers = [r for r in rows if begin <= round(r["scheduled_ms"] * 1000) < end]
        vip = sum(r["vip"] for r in offers)
        ttft = [
            quantiles(r["ttft_ms"] for r in offers if r["vip"] == v)["p95"]
            for v in (True, False)
        ]
        span = (path.name, (begin - start) // 1_000_000, (end - start) / 1e6)
        volumes = (sum(r[k] for r in offers) for k in ("isl", "osl"))
        actual = [r for r in rows if begin <= round(r["start_ms"] * 1000) < end]
        mix = (
            len(offers),
            vip,
            ratio(vip, len(offers)),
            len(actual),
            sum(r["vip"] for r in actual),
        )
        depths = pressure(queue, begin, end) + pressure(submitted, begin, end)
        ingress = pressure(http, begin, end)[0] if len(http) == len(queue) else None
        yield (*span, *mix, *volumes, *depths, ingress, *ttft)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    out = csv.writer(sys.stdout)
    columns = (
        "run start_s end_s scheduled vip vip_pct sent sent_vip input_tokens output_tokens "
        "queue_mean queue_busy_pct submit_mean submit_busy_pct "
        "http_mean vip_ttft_p95_ms standard_ttft_p95_ms"
    )
    out.writerow(columns.split())
    for run in parser.parse_args().runs:
        out.writerows(windows(run))
