# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare two completed redis_demo runs and build an offline browser presentation."""

import argparse
import gzip
import hashlib
import json
import math
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path


def read_rows(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as src:
        for i, line in enumerate(src, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as e:
                    raise ValueError(f"{path}:{i}: {e}") from e


def quantiles(values):
    data = sorted(x for x in values if x is not None)
    return {
        "n": len(data),
        **{
            f"p{p}": round(data[math.ceil(len(data) * p / 100) - 1], 3)
            if data
            else None
            for p in (50, 95, 99)
        },
    }


def ratio(n, total):
    return round(n * 100 / total, 3) if total else None


def summarize(rows, end_ms, seconds, elapsed):
    ok = [r for r in rows if r["status"] == 200 and not r.get("error")]
    timed = [r for r in ok if r["end_ms"] <= end_ms]
    hits = [
        r for r in ok if r.get("cached_tokens") is not None and r.get("prompt_tokens")
    ]
    reused = sum(r["cached_tokens"] for r in hits)
    prompt = sum(r["prompt_tokens"] for r in hits)
    output = [
        r["completion_tokens"] for r in ok if r.get("completion_tokens") is not None
    ]
    return {
        "sent": len(rows),
        "completed": len(ok),
        "errors": len(rows) - len(ok),
        "completed_in_window": len(timed),
        "completed_per_s": round(len(timed) / seconds, 3),
        "completed_per_s_including_drain": round(len(ok) / elapsed, 3),
        "output_tokens_reported": sum(output),
        "output_coverage": len(output),
        "output_tokens_per_s_including_drain": round(sum(output) / elapsed, 2)
        if len(output) == len(ok)
        else None,
        "cache_coverage": len(hits),
        "cache_hit_pct": ratio(reused, prompt),
        "cached_tokens": reused,
        "prompt_tokens_with_cache_report": prompt,
        "ttft_ms": quantiles(r.get("ttft_ms") for r in ok),
        "schedule_delay_ms": quantiles(
            r["start_ms"] - r["scheduled_ms"]
            for r in rows
            if r.get("scheduled_ms") is not None
        ),
    }


def load_validation(path):
    pair = json.loads(path.read_text())
    if not pair["same_workload"] or any(
        pair[k]["errors"] for k in ("replica_sync", "redis")
    ):
        raise ValueError(f"{path}: pair failed validation")
    return pair


def analyze(path, margin_us, workers, validation=None, *, story=None):
    driver = json.loads((path / "driver.json").read_text())
    start = round(driver["start_ms"] * 1000)
    end = driver["end_ms"]
    seconds = (end - driver["start_ms"]) / 1000
    rows = list(read_rows(path / "requests.jsonl"))
    if not rows or seconds <= 0:
        raise ValueError(f"{path}: need client records and a positive offer window")
    elapsed = (
        max(end, driver.get("drain_end_ms", 0), max(r["end_ms"] for r in rows))
        - driver["start_ms"]
    ) / 1000
    counts = Counter()
    events = defaultdict(dict)
    files = sorted(path.glob("fe[0-9]*.jsonl"))
    for file in files:
        for ev in read_rows(file):
            key = int(ev["fe"]), str(ev["request"])
            kind = ev["event"]
            if kind in events[key]:
                counts[f"duplicate_{kind}"] += 1
            else:
                events[key][kind] = ev
    if not events:
        raise ValueError(f"{path}: no FE events found")

    # Join FE-internal request IDs to the client's HTTP IDs. Do not consume warmup traffic.
    client = {}
    for i, r in enumerate(rows):
        for k in ("internal_id", "request_id", "dynamo_id"):
            if r.get(k):
                client[int(r["fe"]), str(r[k])] = i
    # Keep priming and lead-in work in the illustrated queue state, never in scored metrics.
    warm = {}
    for name in ("prime.jsonl", "lead-in.jsonl"):
        if (path / name).is_file():
            for row in read_rows(path / name):
                for field in ("internal_id", "request_id", "dynamo_id"):
                    if row.get(field):
                        warm[int(row["fe"]), str(row[field])] = row["request_id"]
    if story is not None:
        for key, record in events.items():
            if key in warm:
                story[warm[key]] = record
    events = {k: r for k, r in events.items() if k not in warm}
    # The launcher probes each frontend once before the offer window.
    events = {
        key: rec
        for key, rec in events.items()
        if any(e["ts_us"] >= start for e in rec.values())
    }
    if any(key not in client for key in events):
        for file in sorted(path.glob("trace[0-9]*.jsonl*")):
            for row in read_rows(file):
                req = row.get("event", row).get("request", {})
                fe = int(file.name.split(".")[0][5:])
                external = fe, str(req.get("x_request_id"))
                if external in client and req.get("request_id"):
                    client[fe, str(req["request_id"])] = client[external]

    if driver.get("offered", len(rows)) != len(rows):
        counts["driver_offers_mismatch"] += 1
    stats_errors = sum(bool(r.get("error")) or r["status"] != 200 for r in rows)
    if driver.get("errors", stats_errors) != stats_errors:
        counts["driver_errors_mismatch"] += 1
    if len({r["request_id"] for r in rows}) != len(rows):
        counts["duplicate_client_ids"] += 1
    selected = {}
    for key, record in events.items():
        if key not in client:
            counts["unmatched_fe_requests"] += 1
            continue
        i = client[key]
        if i in selected:
            counts["multiple_fe_attempts"] += 1
            continue
        selected[i] = record
        if story is not None:
            story[rows[i]["request_id"]] = record
    if not selected:
        raise ValueError(
            f"{path}: no matching FE and client IDs. Check internal_id and trace files."
        )
    booked = {str(e["book"]["worker"]) for e in selected.values() if "book" in e}
    worker_ids = sorted(booked, key=int)
    if len(booked) > workers:
        raise ValueError(
            f"{path}: saw {len(booked)} workers, expected at most {workers}"
        )
    worker_index = {w: i for i, w in enumerate(worker_ids)}
    stats = {
        k: summarize(group, end, seconds, elapsed)
        for k, group in [
            ("all", rows),
            ("vip", [r for r in rows if r["vip"]]),
            ("standard", [r for r in rows if not r["vip"]]),
        ]
    }
    if story is not None:
        stats["vip"]["avg_itl_ms"] = vip_itl(path, rows)
        stats["standard"]["frontend_ttft_ms"] = [
            quantiles(
                r["ttft_ms"]
                for r in rows
                if r["fe"] == fe
                and not r["vip"]
                and r["status"] == 200
                and not r["error"]
            )
            for fe in range(4)
        ]
    wait = {"vip": [], "standard": []}
    by_fe = defaultdict(Counter)
    normal = defaultdict(list)
    entries = []
    roots = {}
    seen_sessions = {}
    for k in ("missing_ttft", "token_count_mismatches", "missing_internal_id"):
        if driver.get(k):
            counts[k] = driver[k]
    for i, row in enumerate(rows):
        fe, vip = int(row["fe"]), bool(row["vip"])
        if not 0 <= fe < 4:
            raise ValueError(f"{path}: expected FE indices 0 through 3")
        root = row["root"]
        if root not in roots:
            by_fe[fe]["roots"] += 1
            by_fe[fe]["vip_roots"] += int(vip)
        if roots.setdefault(root, (fe, vip)) != (fe, vip):
            counts["root_assignment_changed"] += 1
        session = row.get("session", root)
        if seen_sessions.setdefault(session, (fe, vip)) != (fe, vip):
            counts["session_assignment_changed"] += 1
        if "fe_by_root" in driver and driver["fe_by_root"].get(root) != fe:
            counts["root_fe_mismatch"] += 1
        if "vip_roots" in driver and (root in driver["vip_roots"]) != vip:
            counts["root_priority_mismatch"] += 1
        by_fe[fe]["sent"] += 1
        by_fe[fe]["vip"] += int(vip)
        rec = selected.get(i, {})
        if "book" not in rec:
            counts["no_booking"] += 1
            if "queue" in rec:
                counts["queued_without_booking"] += 1
            continue
        book = rec["book"]
        b = int(book["ts_us"])
        q = int(rec["queue"]["ts_us"]) if "queue" in rec else None
        r = int(rec["release"]["ts_us"]) if "release" in rec else None
        if row.get("worker_id") is not None and str(row["worker_id"]) != str(
            book["worker"]
        ):
            counts["worker_mismatch"] += 1
        if bool(book["vip"]) != vip or (
            "queue" in rec and bool(rec["queue"]["vip"]) != vip
        ):
            counts["priority_mismatch"] += 1
        if q is None:
            counts["no_queue_event"] += 1
        if r is None:
            counts["missing_release"] += 1
        if (q is not None and q > b) or (r is not None and r < b):
            raise ValueError(f"{path}: timestamp order for request {book['request']}")
        if q is not None:
            wait["vip" if vip else "standard"].append((b - q) / 1000)
            by_fe[fe]["vip_queued" if vip else "standard_queued"] += 1
        if not vip:
            normal[fe].append((b, i))
        entries.append(
            (
                i,
                fe,
                vip,
                q,
                b,
                r,
                worker_index[str(book["worker"])],
                int(book["blocks"]),
            )
        )
    if not entries:
        raise ValueError(f"{path}: no booked requests matched")
    for group in normal.values():
        group.sort()

    # Count a VIP once, regardless of how many other frontends booked during its wait.
    def first_pass(fe, q, b, gap):
        candidates = []
        for origin, stream in normal.items():
            if origin != fe:
                j = bisect_right(stream, (q + gap, len(rows)))
                if j < len(stream) and stream[j][0] < b - gap:
                    candidates.append(stream[j])
        return min(candidates, default=None)

    examples = []
    compact = []
    raw = passes = submitted_passes = submitted_raw = visible_count = 0
    over_ids = set((validation or {}).get("over_budget_request_ids", []))
    if validation is not None:
        if margin_us != 1000:
            raise ValueError("The capacity validator uses a fixed 1 ms margin")
        eligible = validation["eligible_first_pass_margin_1ms"]
        index = {row["request_id"]: i for i, row in enumerate(rows)}
    visible_wait, coordination = [], []
    for i, fe, vip, submit, b, r, w, blocks in entries:
        # 'queue' is local submission. A successful Redis commit makes the request
        # visible to all FEs, sometimes in the same transaction that grants it.
        visible = selected[i].get("visible")
        visible_count += visible is not None
        q = int(visible["ts_us"]) if visible else submit
        if submit is not None and not submit <= q <= b:
            raise ValueError(
                f"{path}: queue/visibility/booking order for {rows[i]['request_id']}"
            )
        passed = None
        if vip and q is not None and submit is not None:
            visible_wait.append((b - q) / 1000)
            coordination.append((q - submit) / 1000)
            submitted_passes += first_pass(fe, submit, b, margin_us) is not None
            submitted_raw += first_pass(fe, submit, b, 0) is not None
            passed = first_pass(fe, q, b, margin_us)
            raw += first_pass(fe, q, b, 0) is not None
            passes += passed is not None
            by_fe[fe]["passed"] += passed is not None
            if validation is not None:
                other = eligible.get(rows[i]["request_id"])
                passed = None
                if other is not None:
                    j = index[other]
                    t = int(selected[j]["book"]["ts_us"])
                    if (
                        rows[j]["vip"]
                        or rows[j]["fe"] == fe
                        or not q + margin_us < t < b - margin_us
                    ):
                        raise ValueError(
                            f"{path}: eligible pass does not match the booking journal"
                        )
                    passed = (t, j)
            if passed:
                t, j = passed
                if validation is not None:
                    by_fe[fe]["eligible_passed"] += 1
                examples.append(
                    {
                        "queue_us": q - start,
                        "pass_us": t - start,
                        "book_us": b - start,
                        "vip_fe": fe,
                        "other_fe": int(rows[j]["fe"]),
                        "vip_id": rows[i]["request_id"],
                        "other_id": rows[j]["request_id"],
                        "other_worker": worker_index[
                            str(selected[j]["book"]["worker"])
                        ],
                        "vip_blocks": blocks,
                        "other_blocks": int(selected[j]["book"]["blocks"]),
                    }
                )
        compact.append(
            [
                q - start if q is not None else None,
                b - start,
                r - start if r is not None else None,
                fe,
                w,
                int(vip),
                blocks,
                int(passed is not None),
                submit - start if submit is not None else None,
                int(rows[i]["request_id"] in over_ids),
            ]
        )
    examples.sort(key=lambda e: e["pass_us"])
    for k, values in wait.items():
        stats[k]["queue_wait_ms"] = quantiles(values)
    if visible_count and visible_count != len(entries):
        counts["missing_visible"] = len(entries) - visible_count
    n = len(wait["vip"])
    stats["vip"].update(
        {
            "waited_over_two_margins": sum(
                x > 2 * margin_us / 1000 for x in visible_wait
            ),
            "visible_wait_ms": quantiles(visible_wait),
            "submit_to_visible_ms": quantiles(coordination),
            "passed_from_submit": submitted_passes,
            "passed_pct_from_submit": ratio(submitted_passes, n),
            "passed_from_submit_zero_margin": submitted_raw,
            "passed": passes,
            "passed_pct": ratio(passes, n),
            "passed_zero_margin": raw,
            "passed_pct_of_sent": ratio(passes, stats["vip"]["sent"]),
        }
    )
    # Use a reproducible example near the middle of the run. Never pick the longest wait.
    example = min(
        examples, key=lambda e: abs(e["pass_us"] - seconds * 500000), default=None
    )
    # Compare the ordered prompt identities rather than run-specific UUIDs or wall time.
    ordered = sorted(rows, key=lambda r: r["scheduled_ms"])
    rate = driver.get("rate")
    if rate and any(
        abs(r["scheduled_ms"] - driver["start_ms"] - i * 1000 / rate) > 0.01
        for i, r in enumerate(ordered)
    ):
        counts["irregular_planned_schedule"] += 1
    workload = [
        driver.get("sha256"),
        driver.get("model"),
        rate,
        driver.get("duration"),
        [
            (r["request_id"], r["fe"], r["vip"], r.get("isl"), r.get("osl"))
            for r in ordered
        ],
    ]
    # Middle 80% of scheduled arrivals. The run still includes the complete drain.
    steady = [
        r
        for r in rows
        if 0.1 <= (r["scheduled_ms"] - driver["start_ms"]) / (seconds * 1000) < 0.9
    ]
    steady_stats = {}
    for is_vip, name in [(True, "vip"), (False, "standard")]:
        steady_stats[name] = quantiles(
            r.get("ttft_ms")
            for r in steady
            if bool(r["vip"]) == is_vip and r["status"] == 200 and not r.get("error")
        )
    config = (
        json.loads((path / "config.json").read_text())
        if (path / "config.json").exists()
        else {}
    )
    worker_file = path / "mocker.json"
    engine = (
        json.loads(worker_file.read_text())["engine"] if worker_file.exists() else {}
    )
    timing = engine.get("timing_model", {})
    capacity = engine.get("num_gpu_blocks", config.get("capacity"))
    block_size = engine.get("block_size", 64)
    fraction = config.get("budget")
    if fraction is None and capacity and "blocks" in config:
        fraction = config["blocks"] / capacity
    summary = {
        "hop_ms": config.get("hop"),
        "timing": timing.get(
            "provider", timing.get("type", config.get("timing", "polynomial"))
        ),
        "speedup": engine.get("speedup_ratio", 1),
        "system": timing.get("config", {}).get("system"),
        "tp": timing.get("config", {}).get("tp"),
        "capacity_blocks": capacity,
        "capacity_tokens": capacity * block_size if capacity else None,
        "budget_pct": round(fraction * 100, 2) if fraction else None,
        "worker_metrics": (validation or {}).get("worker_metrics"),
        "rate": rate,
        "lead_in_s": driver.get("lead_in_s", 0),
        "lead_in_rate": driver.get("lead_in_rate", rate),
        "source_sha256": driver.get("sha256"),
        "model": driver.get("model"),
        "sessions": len(seen_sessions),
        "roots": len(roots),
        "steady_ttft_ms": steady_stats,
        "run": path.name,
        "offer_s": round(seconds, 4),
        "with_drain_s": round(elapsed, 4),
        "workload_sha256": hashlib.sha256(json.dumps(workload).encode()).hexdigest(),
        "fe_files": len(files),
        "seen_workers": len(booked),
        "matched_bookings": len(entries),
        "visible_events": visible_count,
        "checks": dict(counts),
        "frontends": dict(by_fe),
        "example": example,
        **stats,
    }
    if validation is not None:
        if (
            validation["workload_sha256"] != summary["workload_sha256"]
            or validation["run"] != path.name
            or validation["raw_passed_vips_margin_1ms"] != passes
            or validation["eligible_passed_vips_margin_1ms"] != len(examples)
            or validation["queued_vips"] != n
        ):
            raise ValueError(f"{path}: stale or mismatched capacity validation")
        summary["vip"].update(
            eligible_passed=len(examples),
            eligible_passed_pct=ratio(len(examples), n),
            eligible_from_submit=validation.get(
                "eligible_passed_from_submit_margin_1ms"
            ),
        )
        summary["budget_blocks"] = validation["worker_budget_blocks"]
        summary["peak_blocks"] = validation["peak_unique_prompt_blocks_per_worker"]
        summary["over_budget"] = validation["bookings_finishing_above_budget"]
        summary["timed_over_budget"] = "over_budget_request_ids" in validation
        if summary["timed_over_budget"] and (
            len(over_ids) != summary["over_budget"]
            or sum(e[-1] for e in compact) != len(over_ids)
        ):
            raise ValueError(
                f"{path}: over-budget IDs do not match the booking journal"
            )
    return summary, compact


def timing_label(r):
    if r["timing"] == "ais":
        return (
            f"{r['speedup']:g}× AIS ({r['system'].upper()} TP{r['tp']} model, no GPU)"
        )
    return f"{r['speedup']:g}× {r['timing']}"


def markdown(report):
    local, redis = report["replica_sync"], report["redis"]
    lines = [
        "# Global Priority Scheduling with Redis",
        "",
        f"Both deployments ran {local['rate']:g} AgentX requests per second for "
        f"{local['offer_s']:g} seconds after {local['lead_in_s']:g} seconds of warmup "
        f"at {local['lead_in_rate']:g} requests per second. Each had {local['fe_files']} Dynamo "
        f"frontends and {report['workers']} CPU Mocker workers. Each worker had "
        f"{local['capacity_tokens']:,} KV tokens and a {local['budget_pct']:g}% active "
        f"prompt budget. The run used {timing_label(local)} and added "
        f"{local['hop_ms']} ms per coordination hop.",
        "",
        "| VIP latency | Local queues | Redis | Change |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (("ttft_ms", "p95 TTFT"), ("avg_itl_ms", "p95 ITL")):
        a, b = (r["vip"][key]["p95"] for r in (local, redis))
        lines.append(
            f"| {label} | {a:,.3f} ms | {b:,.3f} ms | {(b / a - 1) * 100:+.2f}% |"
        )
    lines.extend(
        [
            "",
            "TTFT runs from client submission to first text. ITL uses the mean time between tokens for each multi-token VIP request. Each percentile covers the full measured workload, including responses that finished after arrivals stopped.",
            "",
            "## Recorded example",
            "",
        ]
    )
    for name, ex in report["illustrations"].items():
        lines.append(
            f"- {name.capitalize()} used VIP `{ex['vip_id']}` on frontend {ex['vip_fe'] + 1} "
            f"and standard request `{ex['standard_id']}` on frontend {ex['standard_fe'] + 1}."
        )
    lines.extend(
        [
            "",
            report["sample_rule"],
            f"Across the measured window, {report['illustrations']['redis']['vip_overtakes']} of {redis['vip']['sent']} VIPs were booked before at least one earlier standard request from another frontend. This count excludes warmup requests and ties in Redis commit order.",
            "The local check reconstructs the active prompt blocks immediately before the standard booking. The Redis check uses the shared queue order at the time of the VIP booking. Counts include requests still waiting from warmup.",
            "",
            "## Comparison checks",
            "",
            "| Metric | Local queues | Redis |",
            "|---|---:|---:|",
        ]
    )

    def add(label, fn):
        lines.append(f"| {label} | {fn(local)} | {fn(redis)} |")

    add("Completed requests", lambda r: r["all"]["completed"])
    add("Errors", lambda r: r["all"]["errors"])
    add("VIP requests", lambda r: r["vip"]["sent"])
    add("VIP requests with multiple tokens", lambda r: r["vip"]["avg_itl_ms"]["n"])
    add("Prompt cache hits by token (%)", lambda r: r["all"]["cache_hit_pct"])
    add("Standard p95 TTFT (ms)", lambda r: r["standard"]["ttft_ms"]["p95"])
    add("Completed requests/s during arrivals", lambda r: r["all"]["completed_per_s"])
    add("Total seconds including drain", lambda r: r["with_drain_s"])
    if "peak_blocks" in local:
        add("Peak booked prompt blocks on one worker", lambda r: r["peak_blocks"])
        add("Budget per worker in blocks", lambda r: r["budget_blocks"])
    if fairness := report.get("fairness"):
        lines.extend(
            [
                "",
                "## Frontend fairness",
                "",
                "Each session and its child requests stayed on the same frontend in both deployments. The table groups standard requests by that frontend. Each column uses the same requests, including responses that finished during drain.",
                "",
                "| Frontend | Requests | Local p95 TTFT | Redis p95 TTFT |",
                "|---|---:|---:|---:|",
            ]
        )
        for i, (n, left, right) in enumerate(
            zip(fairness["counts"], *fairness["p95_ms"], strict=True), 1
        ):
            lines.append(
                f"| FE {i} | {n:,} | {left / 1000:.2f} s | {right / 1000:.2f} s |"
            )
        lines.extend(
            [
                "",
                "The ratio compares the largest frontend p95 with the smallest. Local queue depth gives no extra priority across frontends. Redis orders requests globally and can admit a smaller standard request from the first 16 entries when an earlier one cannot fit. The comparison measures both changes together.",
            ]
        )
        if ex := fairness["example"]:
            lines.extend(
                [
                    "",
                    f"At {ex['offset_us'] / 1e6:.6f} s, FE {ex['short_fe'] + 1} booked its only request after {ex['wait_us']:,} µs. FE {ex['long_fe'] + 1} had {ex['depth']:,} waiting. Its oldest had waited {ex['age_us'] / 1e6:.1f} s. Both requests had standard priority. Either fit the selected worker under the reconstructed KV budget.",
                    "",
                    f"- Booked request `{ex['booked']}`",
                    f"- Waiting request `{ex['waiting']}`",
                ]
            )
    if kv := report.get("kv"):
        lines.extend(
            [
                "",
                "## KV overbooking",
                "",
                f"During the {local['offer_s']:g}-second measurement, {kv['over'][0]} of {report['workers']} workers exceeded their booking limit with replica sync. With Redis, {kv['over'][1]} exceeded it. The limit was {kv['limit']:,} unique active prompt blocks per worker. These counts measure reservations. Physical KV usage is measured separately.",
            ]
        )
        if case := kv["case"]:
            lines.extend(
                [
                    "",
                    f"At {case['offset_us'] / 1e6:.6f} seconds, local worker {case['local_worker']} had {case['remaining']:,} blocks left in its budget. Frontends {case['frontends'][0] + 1} and {case['frontends'][1] + 1} made bookings {case['gap_us']} µs apart. Together they exceeded the budget by {case['extra']:,} blocks.",
                    "",
                ]
            )
            for key, blocks, worker in zip(
                case["ids"], case["blocks"], case["redis_workers"], strict=True
            ):
                lines.append(
                    f"- `{key}` requested {blocks:,} blocks. Redis booked worker {worker}."
                )
    lines.extend(
        ["", f"Both runs used schedule fingerprint `{local['workload_sha256']}`."]
    )
    return "\n".join(lines) + "\n"


def vip_itl(path, rows):
    """Each successful, multi-token VIP contributes one request-average ITL."""
    vips = {
        row["request_id"]: (row["fe"], row.get("internal_id"))
        for row in rows
        if row["vip"]
        and row["status"] == 200
        and not row.get("error")
        and (row.get("completion_tokens") or 0) > 1
    }
    values = {}
    for file in sorted(path.glob("trace[0-9]*.jsonl*")):
        fe = int(file.name.split(".")[0][5:])
        for row in read_rows(file):
            event = row.get("event", row)
            if event.get("event_type") != "request_end":
                continue
            req = event["request"]
            rid = req.get("x_request_id")
            if rid not in vips:
                continue
            if (fe, req["request_id"]) != vips[rid] or rid in values:
                raise ValueError(f"{path}: inconsistent VIP trace ID {rid}")
            x = req.get("avg_itl_ms")
            if x is None or not math.isfinite(x) or x < 0:
                raise ValueError(f"{path}: missing or invalid ITL for {rid}")
            values[rid] = x
    if len(values) != len(vips) or not values:
        raise ValueError(
            f"{path}: matched {len(values)} of {len(vips)} VIP ITL records"
        )
    return quantiles(values.values())


def examples(before, after, validation, margin):
    """Prefer a reversal of the exact same two requests, then a common VIP."""

    def order(event):
        return event.get("revision", event["ts_us"])

    def entry(record):
        return order(record.get("visible") or record["queue"])

    def scored(records):
        return {
            k: r
            for k, r in records.items()
            if not k.startswith(("lead:", "prime:")) and "book" in r and "queue" in r
        }

    def view(records, vip_id, standard_id, shared):
        target = records[vip_id if shared else standard_id]["book"]
        tick = order(target)
        waiting = Counter()
        running = 0
        earlier = 0
        vip_fe = records[vip_id]["book"]["fe"]
        for rec in records.values():
            if "book" not in rec or "queue" not in rec:
                continue
            book = rec["book"]
            if entry(rec) <= tick < order(book):
                waiting[book["fe"]] += 1
                if (
                    shared
                    and not book["vip"]
                    and book["fe"] != vip_fe
                    and entry(rec) < entry(records[vip_id])
                ):
                    earlier += 1
            if (
                book["worker"] == target["worker"]
                and order(book) < tick
                and ("release" not in rec or order(rec["release"]) > tick)
            ):
                running += 1
        return dict(
            vip_id=vip_id,
            standard_id=standard_id,
            vip_fe=records[vip_id]["book"]["fe"],
            standard_fe=records[standard_id]["book"]["fe"],
            worker_id=str(target["worker"]),
            waiting_by_fe=dict(waiting),
            active_before=running,
            earlier_standard=earlier,
        )

    a, b = scored(before), scored(after)
    if validation is not None:
        candidates = validation["eligible_first_pass_margin_1ms"]
    else:
        standards = defaultdict(list)
        for k, r in a.items():
            if not r["book"]["vip"]:
                standards[r["book"]["fe"]].append((order(r["book"]), k))
        for stream in standards.values():
            stream.sort()
        candidates = {}
        for k, r in a.items():
            if r["book"]["vip"]:
                for fe, stream in standards.items():
                    if fe == r["book"]["fe"]:
                        continue
                    j = bisect_right(
                        stream, entry(r) + margin, key=lambda pair: pair[0]
                    )
                    if j < len(stream) and stream[j][0] < order(r["book"]) - margin:
                        candidates[k] = stream[j][1]
                        break
    if not candidates:
        raise ValueError("No local cross-frontend pass was recorded")
    target = (
        min(order(r["book"]) for r in a.values())
        + max(order(r["book"]) for r in a.values())
    ) / 2
    ranked = sorted(candidates, key=lambda k: abs(order(a[k]["book"]) - target))

    def precedes(v, s):
        return (
            not s["book"]["vip"]
            and s["book"]["fe"] != v["book"]["fe"]
            and entry(s) < entry(v)
            and order(v["book"]) < order(s["book"])
        )

    # Count only measured pairs with an unambiguous order in separate commits.
    standards = [r for r in b.values() if not r["book"]["vip"]]
    overtakes = sum(
        any(precedes(v, s) for s in standards) for v in b.values() if v["book"]["vip"]
    )

    def shared_view(v, s):
        return dict(view(after, v, s, True), vip_overtakes=overtakes)

    # Redis decision order comes from committed revisions. Exclude ties.
    for v in ranked:
        s = candidates[v]
        if precedes(b[v], b[s]):
            return view(before, v, s, False), shared_view(v, s)
    more = [k for k, r in b.items() if r["book"]["vip"] and k not in candidates]
    normals = sorted((entry(r), k) for k, r in b.items() if not r["book"]["vip"])
    for v in ranked + more:
        for timestamp, s in normals:
            if timestamp >= entry(b[v]):
                break
            if precedes(b[v], b[s]):
                left = v if v in candidates else ranked[0]
                return view(before, left, candidates[left], False), shared_view(v, s)
    raise ValueError(
        "No Redis VIP was booked ahead of a visible standard request on another frontend"
    )


def playback(path, records, example, imbalance):
    """Keep the lead-in requests still waiting or running at time zero."""
    driver = json.loads((path / "driver.json").read_text())
    start = round(driver["start_ms"] * 1000)
    stop = round(driver["end_ms"] * 1000)
    rows = []
    vip_waits = []
    for request_id, record in records.items():
        arrival = (record.get("visible") or record["queue"])["ts_us"]
        book = record["book"]
        release = record["release"]["ts_us"]
        # Measure both waits from frontend submission. Redis visibility
        # comes later, after the first network hop.
        if book["vip"] and request_id.startswith("agentx:"):
            queued = record["queue"]["ts_us"]
            vip_waits.append([queued - start, book["ts_us"] - queued])
        if arrival < stop and release > start:
            rows.append(
                [
                    arrival - start,
                    book["ts_us"] - start,
                    release - start,
                    book["fe"],
                    book["worker"],
                    int(book["vip"]),
                ]
            )
    workers = {w: i for i, w in enumerate(sorted({row[4] for row in rows}, key=int))}
    for row in rows:
        row[4] = workers[row[4]]

    def booking(request_id):
        record = records[request_id]
        book = record["book"]
        return dict(
            fe=book["fe"],
            worker=workers[book["worker"]],
            submitted=record["queue"]["ts_us"] - start,
            booked=book["ts_us"] - start,
        )

    pair = [booking(example[key]) for key in ("vip_id", "standard_id")]
    standard = (
        [booking(imbalance[key]) for key in ("booked", "waiting")] if imbalance else []
    )
    return dict(
        rows=sorted(rows), waits=sorted(vip_waits), pair=pair, standard=standard
    )


def kv_comparison(validation, before, after):
    """Use measured peaks and follow the same two prompts across deployments."""
    if not validation or "kv_window" not in validation["replica_sync"]:
        return None
    local, shared = (validation[k] for k in ("replica_sync", "redis"))
    limit = local["worker_budget_blocks"]
    if limit != shared["worker_budget_blocks"]:
        raise ValueError("The two KV budgets differ")
    peaks, worker_ids = [], []
    for run in (local, shared):
        values = run["kv_window"]["peaks"]
        ids = sorted(values, key=int)
        if len(ids) != run["configured_workers"]:
            raise ValueError("Incomplete worker history for the KV comparison")
        worker_ids.append(ids)
        peaks.append([values[w] for w in ids])
    case = local["kv_window"]["collision"]
    if case:
        for request, fe, blocks in zip(
            case["ids"], case["frontends"], case["blocks"], strict=True
        ):
            for records in (before, after):
                book = records[request]["book"]
                if book["fe"] != fe or book["blocks"] != blocks:
                    raise ValueError("KV example differs between deployments")
            if before[request]["book"]["worker"] != case["worker"]:
                raise ValueError("KV example has a stale worker ID")
        case = dict(
            case,
            local_worker=worker_ids[0].index(case["worker"]) + 1,
            redis_workers=[
                worker_ids[1].index(after[k]["book"]["worker"]) + 1 for k in case["ids"]
            ],
            remaining=limit - case["used"],
            extra=case["used"] + sum(case["blocks"]) - limit,
        )
    return dict(
        limit=limit,
        peaks=peaks,
        over=[sum(n > limit for n in row) for row in peaks],
        case=case,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("redis", type=Path)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--margin-ms", type=float, default=1)
    ap.add_argument(
        "--validation",
        type=Path,
        help="Capacity validation JSON from validate.py --slots --json",
    )
    ap.add_argument(
        "--workers",
        type=int,
        choices=range(1, 33),
        help="For recordings without config.json",
    )
    args = ap.parse_args()
    counts = set()
    for run in (args.baseline, args.redis):
        cfg = run / "config.json"
        if cfg.exists():
            count = json.loads(cfg.read_text()).get("workers")
            if count is not None:
                counts.add(count)
    if args.workers is not None:
        counts.add(args.workers)
    if len(counts) > 1:
        ap.error("Worker counts must agree across both recordings and --workers")
    args.workers = next(iter(counts), 32)
    if not 1 <= args.workers <= 32:
        ap.error("The replay supports 1 to 32 workers")
    if args.margin_ms < 0:
        ap.error("margin cannot be negative")
    check = args.validation or args.baseline.parent / (
        "check-" + args.baseline.name.removeprefix("base-") + ".json"
    )
    validation = load_validation(check) if args.validation or check.is_file() else {}
    if validation and not all(
        "eligible_first_pass_margin_1ms" in validation[k]
        for k in ("replica_sync", "redis")
    ):
        validation = {}
    before, after = {}, {}
    a, _ = analyze(
        args.baseline,
        round(args.margin_ms * 1000),
        args.workers,
        validation.get("replica_sync"),
        story=before,
    )
    b, _ = analyze(
        args.redis,
        round(args.margin_ms * 1000),
        args.workers,
        validation.get("redis"),
        story=after,
    )
    report = {
        "workers": args.workers,
        "replica_sync": a,
        "redis": b,
        "margin_ms": args.margin_ms,
        "same_workload": a["workload_sha256"] == b["workload_sha256"],
        "pass_boundary": "Local queue entry vs first committed Redis visibility"
        if b["visible_events"]
        else "Queue event only. No separate Redis visibility measurement.",
        "sample_rule": "The illustration prefers a reversal for the same VIP and standard request, then the same VIP, then separate examples. Ties use proximity to the midpoint of the local booking timeline.",
    }
    if not report["same_workload"]:
        ap.error("Presentation needs identical scheduled workloads")
    local, global_queue = examples(
        before, after, validation.get("replica_sync"), round(args.margin_ms * 1000)
    )
    report["illustrations"] = {"local": local, "redis": global_queue}
    report["kv"] = kv_comparison(validation, before, after)
    by_fe = [run["standard"]["frontend_ttft_ms"] for run in (a, b)]
    counts = [fe["n"] for fe in by_fe[0]]
    if counts != [fe["n"] for fe in by_fe[1]]:
        ap.error(
            "The two recordings have different standard request counts by frontend"
        )
    if all(counts):
        report["fairness"] = dict(
            counts=counts,
            p95_ms=[[fe["p95"] for fe in run] for run in by_fe],
            example=validation.get("replica_sync", {}).get("queue_example"),
        )
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    details = markdown(report)
    (out / "report.md").write_text(details)
    print(details)
    imbalance = report.get("fairness", {}).get("example")
    runs = [
        playback(args.baseline, before, local, imbalance),
        playback(args.redis, after, global_queue, imbalance),
    ]
    if imbalance:
        short, long = runs[0]["standard"]
        t = short["booked"]
        depths = Counter(fe for q, b, _, fe, _, _ in runs[0]["rows"] if q < t <= b)
        if (
            t != imbalance["offset_us"]
            or depths[short["fe"]] != 1
            or depths[long["fe"]] != imbalance["depth"]
            or long["booked"] <= t
            or t - long["submitted"] != imbalance["age_us"]
        ):
            raise ValueError("The queue imbalance example does not match the recording")
    peak = 1
    for run, summary in zip(runs, (a, b), strict=True):
        rows = run["rows"]
        if (
            quantiles(wait / 1000 for _, wait in run["waits"])
            != summary["vip"]["queue_wait_ms"]
        ):
            raise ValueError("Replay wait times do not match recorded VIP bookings")
        active = Counter()
        changes = [
            (ts, delta, w)
            for _, book, end, _, w, _ in rows
            for ts, delta in ((book, 1), (end, -1))
            if ts < a["offer_s"] * 1e6
        ]
        for ts, delta, worker in sorted(changes):
            active[worker] += delta
            if ts >= 0:
                peak = max(peak, active[worker])
    payload = dict(
        local=local,
        shared=global_queue,
        ttft=[r["vip"]["ttft_ms"]["p95"] for r in (a, b)],
        vip_median=[r["vip"]["ttft_ms"]["p50"] for r in (a, b)],
        standard_count=a["standard"]["sent"],
        timing=timing_label(a),
        frontends=a["fe_files"],
        workers=args.workers,
        hop=a["hop_ms"],
        vip_count=a["vip"]["sent"],
        seconds=a["offer_s"],
        rate=a["rate"],
        traffic=[run["rows"] for run in runs],
        waits=[run["waits"] for run in runs],
        pairs=[run["pair"] for run in runs],
        standard_pairs=[run["standard"] for run in runs],
        standard_ttft=[r["standard"]["ttft_ms"]["p95"] for r in (a, b)],
        wait_p95=[r["vip"]["queue_wait_ms"]["p95"] for r in (a, b)],
        peak=peak,
        kv=report["kv"],
        fairness=report.get("fairness"),
        budget_pct=a["budget_pct"],
    )
    data = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    html = Path(__file__).with_name("replay.html").read_text().replace("/*DATA*/", data)
    (out / "index.html").write_text(html)


if __name__ == "__main__":
    main()
