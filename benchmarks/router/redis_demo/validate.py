# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check paired AgentX offers against response usage, FE journals and request_end traces."""

import argparse
import hashlib
import json
from array import array
from collections import Counter, OrderedDict, defaultdict, deque
from pathlib import Path

from replay import analyze, read_rows


def fits(chain, refs, cap):
    # The trace hashes are cumulative. If the last required prefix block
    # is active on this worker, all preceding blocks are active there too.
    needed = len(refs) + len(chain) - cap
    return needed <= 0 or (needed <= len(chain) and chain[needed - 1] in refs)


def peak_worker(snapshot, chains, client_ids, start_us):
    """Count shared blocks once, separate from each origin's exclusive blocks."""
    worker, ts, bookings = snapshot
    masks = defaultdict(int)
    first = previous = burst = bookings[0][1]
    for key, begin in bookings:
        if begin - previous > 1000:
            burst = begin
        previous = begin
        for block in chains[key]:
            masks[block] |= 1 << key[0]
    counts = Counter(masks.values())
    by_fe = {str(fe): counts[1 << fe] for fe in range(4)}
    return dict(
        worker=str(worker),
        ts_us=ts,
        offset_us=ts - start_us,
        burst_start_us=first,
        burst_start_offset_us=first - start_us,
        last_burst_start_us=burst,
        last_burst_start_offset_us=burst - start_us,
        blocks=len(masks),
        by_fe=by_fe,
        shared_blocks=len(masks) - sum(by_fe.values()),
        request_ids=[client_ids[k] for k, _ in bookings],
    )


def redis_events(file):
    rows = list(read_rows(file))
    if any("revision" not in r for r in rows if r["event"] != "queue"):
        raise ValueError(f"{file}: missing Redis decision order")
    return rows, "revision"


def worker_metrics(path, start_us):
    """Aggregate sampled peaks. Each Mocker rank reports cumulative preemptions."""
    engine = json.loads((path.parent / "mocker.json").read_text())["engine"]
    total = engine["num_gpu_blocks"]
    ranks = {}
    mismatches = 0
    for row in read_rows(path):
        if row["ts_us"] < start_us:
            continue
        worker = str(row["worker"])
        if row["rank"] != 0:
            raise ValueError("The demo expects one rank per worker")
        mismatches += row["total"] != total
        fields = (
            "active",
            "inactive",
            "kv",
            "resident",
            "running",
            "waiting",
            "preemptions",
        )
        if worker not in ranks:
            ranks[worker] = dict.fromkeys(fields, 0)
        peak = ranks[worker]
        for k in fields:
            if row[k] > peak[k]:
                peak[k] = row[k]

    def highest(k):
        return max((r[k] for r in ranks.values()), default=None)

    return dict(
        workers=len(ranks),
        total_blocks_per_worker=total,
        capacity_mismatches=mismatches,
        peaks_by_worker=ranks,
        kv_peak_by_worker={w: r["kv"] for w, r in ranks.items()},
        kv_peak=highest("kv"),
        resident_peak=highest("resident"),
        active_peak=highest("active"),
        inactive_peak=highest("inactive"),
        max_waiting=highest("waiting"),
        max_running=highest("running"),
        workers_with_wait=sum(r["waiting"] > 0 for r in ranks.values()),
        preemptions=sum(r["preemptions"] for r in ranks.values()),
        workers_with_preemptions=sum(r["preemptions"] > 0 for r in ranks.values()),
    )


def slot_summary(path, start_ms, chains, stats, client_ids):
    """Reconstruct capacity from origin journals, independent of each FE's delayed view."""
    config = json.loads((path / "config.json").read_text())
    cap = config["blocks"]
    events = []
    canaries = defaultdict(set)
    visible, queued, granted = {}, {}, {}
    positions = {}
    order_sources = set()
    depth_events = []
    local_arrivals = []
    for file in sorted(path.glob("fe[0-9]*.jsonl")):
        if config["arm"] == "redis":
            journal, source = redis_events(file)
        else:
            journal, source = read_rows(file), "timestamp"
        order_sources.add(source)
        for event in journal:
            kind, ts = event["event"], event["ts_us"]
            key = (event["fe"], event["request"])
            if key not in chains:
                if ts < start_ms * 1000 and kind in ("book", "release"):
                    canaries[key].add(kind)
                continue
            # Carry warm work across the boundary so capacity is reconstructed
            # exactly, but never include it in the scored priority cohort.
            scored = client_ids[key].startswith("agentx:")
            position = event.get("revision", ts)
            arrival = "visible" if config["arm"] == "redis" else "queue"
            if scored and (kind == arrival or kind == "book"):
                depth_events.append((position, 1 if kind == arrival else -1))
            if config["arm"] == "base" and kind == "queue":
                local_arrivals.append((ts, key, event["vip"]))
            if scored and kind == "queue" and event["vip"]:
                queued[key] = ts
            if scored and kind == "visible" and event["vip"]:
                visible[key] = ts
                positions[key] = position
            if kind in ("book", "release"):
                # Each commit applies frees, then VIP grants, then standard
                # grants. Stable sorting preserves journal order in each phase.
                phase = 0 if kind == "release" else (2 if event["vip"] else 3)
                if scored and phase == 2:
                    granted[key] = ts
                events.append(
                    (position, phase, key, event["worker"], event["blocks"], ts)
                )
    if visible and visible.keys() != queued.keys():
        raise ValueError("Missing visibility events")
    starts = visible or queued
    if len(order_sources) != 1:
        raise ValueError("Mixed Redis ordering sources")
    source = order_sources.pop()
    versioned = source != "timestamp"
    positions = positions or queued
    order = {key: (pos, i) for i, (key, pos) in enumerate(positions.items())}
    submissions = deque(sorted((ts, key) for key, ts in queued.items()))
    # Compare queue depth between decisions. Arrivals admitted in the same
    # transaction do not represent requests waiting after commit.
    depth = peak_depth = 0
    for pos, delta in sorted(depth_events):
        depth += delta
        peak_depth = max(peak_depth, depth)

    # Only visit currently pending VIPs. Exact ties on either end of the
    # wait are excluded: we cannot infer cross-frontend order from a tie.
    waiting = OrderedDict()
    passed, eligible, eligible_margin = set(), set(), {}
    eligible_from_submit = set()
    over_ids = []
    snapshot = None
    head_no_fit = grants_with_waiters = 0
    active = {}
    held = defaultdict(Counter)
    start_us = round(start_ms * 1000)
    stop_us = start_us + round(stats["offer_s"] * 1_000_000)
    peaks = Counter()
    previous = {}
    collision = None
    arrivals = deque(sorted(local_arrivals))
    queues = defaultdict(OrderedDict)
    queue_example = None
    peak = longest = peak_requests = bookings = 0
    # Acknowledgements can return out of order across publishers. The revision
    # gives the decision order and the winning publisher wrote each batch in order.
    events.sort(key=lambda e: e[0] if versioned else e[:2])
    for pos, phase, key, worker, blocks, ts in events:
        while submissions and submissions[0][0] <= ts:
            submit, pending = submissions.popleft()
            waiting[pending] = submit
        refs = held[worker]
        chain = chains[key]
        in_window = start_us <= ts < stop_us
        if in_window:
            # Include carried bookings even when the first event is a release.
            peaks[worker] = max(peaks[worker], len(refs))
        if phase == 0:
            previous.pop(worker, None)
            begin, owner = active.pop(key)
            if owner != worker:
                raise ValueError(f"Release changed worker for {key}")
            longest = max(longest, ts - begin)
            for block in chain:
                refs[block] -= 1
                if not refs[block]:
                    del refs[block]
            continue
        scored = client_ids[key].startswith("agentx:")
        if scored and phase == 2:
            del waiting[key]
        elif scored:
            oldest = None
            for vip, submit in waiting.items():
                if submit >= ts or vip[0] == key[0]:
                    continue
                room = fits(chains[vip], refs, cap)
                if room and submit + 1000 < ts < granted[vip] - 1000:
                    eligible_from_submit.add(vip)
                # A request can be in flight to Redis but not yet visible.
                if positions[vip] >= pos:
                    continue
                passed.add(vip)
                if oldest is None or order[vip] < order[oldest]:
                    oldest = vip
                if room:
                    eligible.add(vip)
                    if starts[vip] + 1000 < ts < granted[vip] - 1000:
                        eligible_margin.setdefault(client_ids[vip], client_ids[key])
            if oldest is not None:
                grants_with_waiters += 1
                head_no_fit += not fits(chains[oldest], refs, cap)
        if len(chain) != blocks or key in active:
            raise ValueError(f"Inconsistent booking for {key}")
        # A short local queue can book ahead of a much older remote head.
        # Require equal priority and enough capacity for either request alone.
        if not versioned and queue_example is None:
            while arrivals and arrivals[0][0] <= ts:
                entered, request, vip = arrivals.popleft()
                queues[request[0]][request] = (entered, vip)
            own = queues[key[0]]
            submitted, _ = own.pop(key)
            if (
                in_window
                and scored
                and phase == 3
                and not own
                and fits(chain, refs, cap)
            ):
                for fe, queue in queues.items():
                    if len(queue) < 1000:
                        continue
                    head = next(iter(queue))
                    since, _ = queue[head]
                    if (
                        since < submitted
                        and client_ids[head].startswith("agentx:")
                        and not any(v for _, v in queue.values())
                        and fits(chains[head], refs, cap)
                    ):
                        queue_example = dict(
                            offset_us=ts - start_us,
                            short_fe=key[0],
                            long_fe=fe,
                            depth=len(queue),
                            age_us=ts - since,
                            wait_us=ts - submitted,
                            booked=client_ids[key],
                            waiting=client_ids[head],
                        )
                        break
        active[key] = (ts, worker)
        before = len(refs)
        refs.update(chain)
        if in_window:
            peaks[worker] = max(peaks[worker], len(refs))
            # Find the first consecutive local bookings within a replica hop
            # where each prompt fits alone and the two together exceed the cap.
            prior = previous.pop(worker, None)
            if not versioned and scored and len(refs) - before == blocks:
                previous[worker] = (key, ts, before)
                if prior and collision is None:
                    first, then, used = prior
                    if (
                        first[0] != key[0]
                        and 0 < ts - then < config["hop"] * 1000
                        and max(before, used + blocks) <= cap < len(refs)
                    ):
                        collision = dict(
                            worker=worker,
                            offset_us=then - start_us,
                            gap_us=ts - then,
                            used=used,
                            blocks=[before - used, blocks],
                            frontends=[first[0], key[0]],
                            ids=[client_ids[first], client_ids[key]],
                        )
        if ts >= start_ms * 1000 and len(refs) > peak:
            peak = len(refs)
            snapshot = (
                worker,
                ts,
                [(k, begin) for k, (begin, w) in active.items() if w == worker],
            )
        peak_requests = max(peak_requests, len(active))
        if scored and len(refs) > cap:
            over_ids.append(client_ids[key])
        bookings += 1
    if active or waiting or bookings != len(chains):
        raise ValueError("Incomplete slot history")
    if not versioned and len(passed) != stats["vip"]["passed_zero_margin"]:
        raise ValueError("Reconstructed cross-frontend passes disagree with replay")
    origin = "local queue, reconstructed origin load"
    if config["arm"] == "redis":
        origin = (
            "Redis commit visibility" if visible else "legacy Redis queue timestamps"
        )
    return dict(
        canary_fes=sorted(
            fe for (fe, _), seen in canaries.items() if seen == {"book", "release"}
        ),
        peak_active_requests=peak_requests,
        max_booking_ms=round(longest / 1000, 3),
        queue_example=queue_example,
        kv_window=dict(peaks=peaks, collision=collision),
        worker_budget_blocks=cap,
        peak_unique_prompt_blocks_per_worker=peak,
        bookings_finishing_above_budget=len(over_ids),
        over_budget_request_ids=over_ids,
        peak_worker=peak_worker(snapshot, chains, client_ids, round(start_ms * 1000)),
        priority_basis=origin,
        slot_order=source,
        peak_pending_requests=peak_depth if depth == 0 else None,
        queued_vips=len(queued),
        raw_passed_vips=len(passed),
        eligible_passed_vips=len(eligible),
        raw_passed_vips_margin_1ms=stats["vip"]["passed"],
        eligible_passed_vips_margin_1ms=len(eligible_margin),
        eligible_passed_ids_margin_1ms=list(eligible_margin),
        eligible_first_pass_margin_1ms=eligible_margin,
        raw_passed_from_submit_margin_1ms=stats["vip"]["passed_from_submit"],
        eligible_passed_from_submit_margin_1ms=len(eligible_from_submit),
        standard_grants_with_remote_vips=grants_with_waiters,
        oldest_remote_vip_did_not_fit=head_no_fit,
    )


def validate(path, slots=False):
    driver = json.loads((path / "driver.json").read_text())
    rows = list(read_rows(path / "requests.jsonl"))
    workers = json.loads((path / "config.json").read_text())["workers"]
    stats, _ = analyze(path, 1000, workers)
    counts = Counter(stats["checks"])
    clients = {r["request_id"]: r for r in rows}
    roots = driver["fe_by_root"]
    vip = set(driver["vip_roots"])
    if len(roots) != 393 or len(vip) != 39 or not vip.issubset(roots):
        counts["invalid_cohort"] += 1
    for root, fe in roots.items():
        if fe != hashlib.sha256(f"fe:42:{root}".encode()).digest()[0] % 4:
            counts["invalid_frontend"] += 1

    for r in rows:
        inner = r["inner"] if r["inner"] is not None else "-"
        expected = f"agentx:{r['root']}:{r['outer']}:{inner}"
        if (
            r["request_id"] != expected
            or r["priority"] != int(r["vip"])
            or r["vip"] != (r["root"] in vip)
        ):
            counts["invalid_turn"] += 1
        if (r["prompt_tokens"], r["completion_tokens"]) != (r["isl"], r["osl"]):
            counts["unexpected_length"] += 1
        if r["cached_tokens"] is None or not 0 <= r["cached_tokens"] <= r["isl"]:
            counts["invalid_cache_usage"] += 1

    if (
        len(clients) != driver["offered"]
        or stats["all"]["completed"] != driver["completed"]
    ):
        counts["incomplete_run"] += 1
    for name, count in (("prime", "prime_offered"), ("lead-in", "lead_in_offered")):
        if count not in driver:
            continue
        warm = list(read_rows(path / f"{name}.jsonl"))
        if len(warm) != driver[count] or any(
            r["error"]
            or r["status"] != 200
            or r["fe"] != roots[r["root"]]
            or r["vip"] != (r["root"] in vip)
            for r in warm
        ):
            counts["bad_warmup"] += 1
        clients.update({r["request_id"]: r for r in warm})

    # File origin records the actual FE independently of the client assignment.
    joined = set()
    chains = {}
    client_ids = {}
    for file in sorted(path.glob("trace[0-9]*.jsonl*")):
        fe = int(file.name.split(".")[0][5:])
        for line in read_rows(file):
            event = line.get("event", line)
            req = event["request"]
            key = req.get("x_request_id")
            if key not in clients:
                continue
            r = clients[key]
            if key in joined:
                counts["duplicate_request_end"] += 1
            joined.add(key)
            if slots:
                replay = req["replay"]
                if replay["trace_block_size"] != 64:
                    raise ValueError("Slot reconstruction expects 64-token blocks")
                client_ids[fe, req["request_id"]] = key
                chains[fe, req["request_id"]] = array(
                    "Q", replay["input_sequence_hashes"]
                )
            if fe != r["fe"] or req["request_id"] != r["internal_id"]:
                counts["correlation_mismatch"] += 1
            agent = event.get("agent_context") or {}
            parent = r["root"] if r["session"] != r["root"] else None
            if (
                agent.get("session_id") != r["session"]
                or agent.get("parent_session_id") != parent
            ):
                counts["session_header_mismatch"] += 1
            if (
                req.get("input_tokens") != r["isl"]
                or req.get("output_tokens") != r["osl"]
            ):
                counts["trace_length_mismatch"] += 1

    traffic = stats["all"]
    if traffic["errors"]:
        counts["request_errors"] = traffic["errors"]
    if not traffic["cached_tokens"]:
        counts["no_measured_reuse"] += 1
    if len(joined) != len(clients):
        counts["missing_request_end"] = len(clients) - len(joined)
    details = {}
    if slots and not counts:
        details = slot_summary(path, driver["start_ms"], chains, stats, client_ids)
    if slots and (path / "worker.jsonl").exists():
        details["worker_metrics"] = worker_metrics(
            path / "worker.jsonl", round(driver["start_ms"] * 1000)
        )
        metrics = details["worker_metrics"]
        if metrics["capacity_mismatches"]:
            counts["capacity_mismatches"] = metrics["capacity_mismatches"]
        if metrics["workers"] != workers:
            counts["worker_coverage_mismatch"] += 1
    # Compare actual prompt hashes as well as the load generator's plan.
    fingerprint = hashlib.sha256()
    for key in sorted(chains, key=client_ids.get):
        fingerprint.update(client_ids[key].encode("utf8") + b"\x00")
        fingerprint.update(chains[key])
    result = dict(
        prompt_chains_sha256=fingerprint.hexdigest() if slots else None,
        run=path.name,
        workload_sha256=stats["workload_sha256"],
        configured_workers=workers,
        requests=len(rows),
        roots=stats["roots"],
        sessions=stats["sessions"],
        bookings=stats["matched_bookings"],
        request_end=sum(key.startswith("agentx:") for key in joined),
        warmup_request_end=sum(not key.startswith("agentx:") for key in joined),
        schedule_sha256=driver.get("schedule_sha256"),
        cache_reports=traffic["cache_coverage"],
        cache_hit_pct=traffic["cache_hit_pct"],
        errors=counts,
        **details,
    )
    replay_fields = {
        "eligible_passed_ids_margin_1ms",
        "eligible_first_pass_margin_1ms",
        "over_budget_request_ids",
        "peak_worker",
        "kv_window",
    }
    brief = {k: v for k, v in result.items() if k not in replay_fields}
    if "worker_metrics" in brief:
        brief["worker_metrics"] = {
            k: v
            for k, v in brief["worker_metrics"].items()
            if not k.endswith("_by_worker")
        }
    print(json.dumps(brief, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("redis", type=Path)
    parser.add_argument(
        "--slots",
        action="store_true",
        help="Reconstruct peak per-worker active prompt blocks, canaries and observed booking time",
    )
    parser.add_argument(
        "--json",
        type=Path,
        help="Write paired checks and eligible request IDs for the replay",
    )
    args = parser.parse_args()
    base = validate(args.baseline, args.slots)
    redis = validate(args.redis, args.slots)
    same = (
        base["workload_sha256"] == redis["workload_sha256"]
        and base["prompt_chains_sha256"] == redis["prompt_chains_sha256"]
        and base["schedule_sha256"] == redis["schedule_sha256"]
    )
    print(
        f"Same schedule, priority, lengths, checked prefixes and frontend assignments: {same}"
    )
    if args.json:
        report = dict(same_workload=same, replica_sync=base, redis=redis)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    raise SystemExit(0 if same and not base["errors"] and not redis["errors"] else 1)
