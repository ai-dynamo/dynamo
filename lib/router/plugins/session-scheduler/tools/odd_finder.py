#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Odd-experience finder: per-session and per-family oddities in ONE run's logs.

Aggregate scores (attainment, throughput) hide single sessions that had a bad time for a fixable reason: a gold
session held behind a head the plugin had already passed, a warm turn priced as fully new and serialized as a long
prefill while prefill workers sat idle, a root released between sub-agent turns and reseated seconds later. This
script reads one run's existing logs, streams them line by line, checks each session and family against the rules
in RULES below and writes a short markdown report plus a JSON summary (counts per rule, the worst few sessions per
rule with a one-line timeline).

Usage:
  python3 -I odd_finder.py RUN_DIR [--arm ARM] [--out PREFIX] [--frontend LOG] [--policy YAML] [--top N]
RUN_DIR is either
  - a sim cell: <arm>.jsonl (request records), <arm>.refusals.jsonl, <arm>.logs/scheduler.*.jsonl, <arm>.options.json
    (every arm in the cell unless --arm), or
  - a live run: live.jsonl, live.refusals.jsonl, scheduler.*.jsonl[.gz], live.policy.yaml (and --frontend for the
    frontend log's "Selected worker" lines, optional).
Writes PREFIX.odd.md and PREFIX.odd.json (default PREFIX: RUN_DIR/<arm> for a cell, RUN_DIR/odd for live) and prints the
markdown path. Stdlib only; no file is loaded whole (a 4 h cell runs in seconds).

Clocks: sim records are in ms on the sim clock and the plugin logs in s on the same clock. Live: the client logs are on
the client's clock, the plugin logs on the plugin's; the offset is estimated from the plugin's first-seat waits and the
client's offers (reported). Live request ids differ between the client and the plugin, so a client request is paired
with the plugin's price line for the same session in order.
"""
import argparse, bisect, glob, gzip, json, math, os, re, sys, time
from datetime import datetime
from collections import Counter, defaultdict

# ---------------------------------------------------------------------------------------------------------------------
# Thresholds: every rule's knobs in one place. Times in seconds, tokens in tokens.
RULES = {
    # 1 waited in the plugin or router queue this long while at least one prefill worker had nothing in flight
    "idle_wait": {"min_idle_overlap_s": 30.0},
    # 2 held behind_earlier behind a session whose own verdict was "not held" (passed the gate, waiting on the router)
    "behind_passed": {"min_held_s": 5.0},
    # 3 forecast on time at dispatch, but first token later than the class target after dispatch
    "forecast_miss": {"late_factor": 1.0},
    # 4 the price (router view) counted far more new tokens than the engine computed: index miss / under-credited cache
    "price_overcount": {"min_extra_tokens": 8192, "min_ratio": 2.0,
                        # live without FPM detail: priced own prefill >= min_priced_s, first token < fast_share of it
                        "min_priced_s": 1.0, "fast_share": 0.25},
    # 5 a warm return (a turn after an unseat, or after a think gap) recomputed most of the context it had already seen
    "warm_recompute": {"min_prefix_tokens": 4096, "max_hit": 0.5, "return_gap_s": 60.0},
    # 6 seat lost and retaken within this time
    "quick_reseat": {"within_s": 5.0},
    # 7 refused (429 / wait-limit expiry) while prefill had room: some worker idle this share of the turn's wait
    "refused_with_room": {"min_idle_share": 0.5, "min_wait_s": 1.0},
    # 8 never seated (offers, no seat, no completed turn) or first seat after the tier's wait limit (policy, else this)
    "never_seated": {"default_wait_limit_s": 600.0, "end_margin_s": 600.0},
    # 9 a sub-agent turn offered after its root's final request, then waiting this long or never served
    "stranded_member": {"min_wait_s": 60.0},
    # 10 a turn after a rotation unseat of its family that waited this long to first token
    "rotation_gap": {"min_wait_s": 300.0},
    # 11 cheap extras: a turn refused this many times; a non-200 end; ITL over this multiple of the class target
    "retry_storm": {"min_refusals": 3},
    "failed": {},
    "slow_itl": {"itl_factor": 2.0},
}
DEFAULT_TTFT_S = {"standard": 8.0}          # used when the policy file is not found
DEFAULT_ITL_S = {"standard": 0.040, "best_effort": 0.200}
ROTATION_UNSEATS = {"cycle", "rotate_out", "family_parked", "swap_out", "lower_cap", "rotate"}
PASSED = {"not held", "admit"}
# Hold verdicts that mean "no KV room / a seat cap": a wait behind one of these is the M1 seat gate doing its job.
KV_HOLDS = {"kv_budget", "protect_cap", "family_cap", "lower_cap", "protect", "rotation_outside", "wait_target",
            "outside", "cycle"}
TOP = 5
RULE_TEXT = {
    "idle_wait": "admitted attempt waited in the plugin/router queue while a prefill worker had nothing in flight",
    "behind_passed": "held behind_earlier behind a head the plugin had already passed",
    "forecast_miss": "forecast on time at dispatch, first token late after dispatch",
    "price_overcount": "price counted far more new tokens than the engine computed (peer copy / index miss / cache under-credited)",
    "warm_recompute": "warm return recomputed most of its seen context",
    "quick_reseat": "seat lost and retaken within seconds",
    "refused_with_room": "refused while prefill had room and the wait was not a KV/seat-cap hold",
    "never_seated": "never seated, or first seat after the wait limit",
    "stranded_member": "sub-agent turn after its root's final request waited long or was never served",
    "rotation_gap": "turn after a rotation unseat waited long",
    "retry_storm": "turn refused many times",
    "failed": "request ended without a 200",
    "slow_itl": "ITL far over the class target",
}


# ---------------------------------------------------------------------------------------------------------------------
def opener(path):
    """Open a log, plain or .gz (the plain file wins when both exist). None if neither exists."""
    for p in (path, path + ".gz"):
        if os.path.exists(p):
            return gzip.open(p, "rt") if p.endswith(".gz") else open(p)
    return None


def lines(path):
    f = opener(path)
    if f is None:
        return
    with f:
        for l in f:
            if l.strip():
                try:
                    yield json.loads(l)
                except ValueError:
                    continue


def short(s):
    """user7:trace:0a1b:session:subagent:6:subagent_002_64068d35 -> user7/subagent:6:subagent_002"""
    if not s:
        return "-"
    head = s.split(":", 1)[0]
    tail = s.split(":session:", 1)[1] if ":session:" in s else s
    tail = re.sub(r"_[0-9a-f]{8}$", "", tail)
    return head + "/" + tail[:32]


SID = re.compile(r"cp\d+:[^:\s\"]+:[0-9a-f]+:session:[^\s\"]+")
PAIR_ISL_TOL = 512          # live: a client request and a price line pair when their input lengths differ by at most this


WORKER = re.compile(r":worker:\d+$")


def _f(v):
    try: return float(v)
    except (TypeError, ValueError): return None


def plugin_dir(d):
    """Where a live run keeps the plugin logs: the run dir, live.logs/, or another *.logs/ dir."""
    for p in [d, os.path.join(d, "live.logs")] + sorted(glob.glob(os.path.join(d, "*.logs"))):
        if any(os.path.exists(os.path.join(p, f"scheduler.{n}.jsonl{z}")) for n in ("seat", "hold", "price") for z in ("", ".gz")):
            return p
    return d


def canon(s):
    """One session id form for every log: the 'cpNNN:<src>:<hash>:session:...' part of whatever the log carries."""
    if not s:
        return s
    m = SID.search(str(s))
    return m.group(0) if m else str(s)


def family_of(s):
    """Fallback family root from the session id."""
    if ":session:" in s:
        return s.split(":session:", 1)[0] + ":session:root"
    return s


def parse_policy(path):
    """Class TTFT/ITL targets and tier wait limits from a policy yaml, without a yaml library."""
    ttft, itl, wl = {}, {}, {}
    if not path or not os.path.exists(path):
        return ttft, itl, wl
    cur = None; in_classes = False; wl_indent = None
    for raw in open(path):
        l = raw.split("#", 1)[0].rstrip()
        if not l.strip():
            continue
        ind = len(l) - len(l.lstrip())
        if l.startswith("policy_classes:"):
            in_classes = True; continue
        if in_classes and ind == 0 and not l.startswith("-"):
            in_classes = False
        if in_classes:
            m = re.match(r"\s*-\s*name:\s*(\S+)", l)
            if m:
                cur = m.group(1).strip("'\""); continue
            m = re.match(r"\s*slo_ttft_ms:\s*([\d.]+)", l)
            if m and cur:
                ttft[cur] = float(m.group(1)) / 1000.0
            m = re.match(r"\s*slo_itl_ms:\s*([\d.]+)", l)
            if m and cur:
                itl[cur] = float(m.group(1)) / 1000.0
        if wl_indent is not None:
            if ind > wl_indent:
                m = re.match(r"\s*(\w+):\s*([\d.]+)", l)
                if m:
                    wl[m.group(1)] = float(m.group(2))
                continue
            wl_indent = None
        m = re.match(r"(\s*)wait_limit_s:\s*(.*)$", l)
        if m and not wl:
            rest = m.group(2).strip()
            if rest.startswith("{"):
                for k, v in re.findall(r"(\w+):\s*([\d.]+)", rest):
                    wl[k] = float(v)
            elif not rest:
                wl_indent = len(m.group(1))
    return ttft, itl, wl


class Busy:
    """Prefill-worker occupancy: time with at least one worker idle, queried for any window in O(log n)."""

    def __init__(self, intervals, workers):
        ev = []
        for w, a, b in intervals:
            if b > a:
                ev.append((a, 1, w)); ev.append((b, -1, w))
        ev.sort(key=lambda x: (x[0], x[1]))
        self.workers = max(1, workers)
        self.ts, self.cum, self.idle = [], [0.0], []
        per = defaultdict(int)   # requests in prefill per worker
        busy = 0                 # workers with at least one
        for t, d, w in ev:
            before = per[w] > 0
            per[w] += d
            busy += (per[w] > 0) - before
            self.ts.append(t)
            self.idle.append(busy < self.workers)
        for i in range(len(self.ts) - 1):
            self.cum.append(self.cum[-1] + (self.ts[i + 1] - self.ts[i]) * (1 if self.idle[i] else 0))
        self.n_intervals = len(intervals)

    def some_idle(self, a, b):
        """Seconds of [a, b] with fewer prefills in flight than prefill workers."""
        if b <= a or not self.ts:
            return 0.0
        def upto(t):
            if t <= self.ts[0]:
                return 0.0
            i = bisect.bisect_right(self.ts, t) - 1
            if i >= len(self.ts) - 1:
                return self.cum[-1] + (t - self.ts[-1])   # after the last event every worker is idle
            return self.cum[i] + (t - self.ts[i]) * (1 if self.idle[i] else 0)
        lead = max(0.0, min(b, self.ts[0]) - a)            # before the first prefill, every worker is idle
        return lead + upto(b) - upto(max(a, self.ts[0]))


# ---------------------------------------------------------------------------------------------------------------------
class Run:
    def __init__(self, kind, label):
        self.kind, self.label = kind, label
        self.req = {}                      # key -> dict (see add_req)
        self.by_sess = defaultdict(list)   # session -> [req key]
        self.sess = {}                     # session -> {tier, cls, family, parent}
        self.seat = defaultdict(list)      # session -> [(t, event, why, extra)]
        self.hold = defaultdict(list)      # session -> [(t, verdict, ahead, ahead_verdict, detail)]
        self.refusals = defaultdict(list)  # req key -> [t]
        self.offers = defaultdict(list)    # req key -> [t]
        self.plugin_refuse = []            # (t, session, reason)
        self.price = {}                    # plugin request id -> (t, isl, cached, priced_s, session)
        self.fc = {}                       # plugin request id -> (t, ttft forecast)
        self.computed = defaultdict(int)   # plugin request id -> prefill tokens computed (FPM detail)
        self.pstart = {}                   # plugin request id -> first prefill pass end time
        self.pt0 = {}                      # plugin request id -> tokens already computed at its first prefill pass
        self.busy = None
        self.notes = []
        self.ttft, self.itl, self.wl = {}, {}, {}
        self.t_end = 0.0
        self.t_start = None

    def info(self, s):
        return self.sess.setdefault(s, {"tier": None, "cls": None, "family": None, "parent": None})

    def note_sess(self, s, tier=None, cls=None, family=None, parent=None):
        i = self.info(s)
        if tier and not i["tier"]: i["tier"] = tier
        if cls and not i["cls"]: i["cls"] = cls
        if family and not i["family"]: i["family"] = family
        if parent and not i["parent"]: i["parent"] = parent

    def fam(self, s):
        i = self.sess.get(s) or {}
        return i.get("family") or family_of(s)

    def tier(self, s):
        return (self.sess.get(s) or {}).get("tier") or "?"


def read_plugin_logs(run, d, need_fpm):
    tenants = defaultdict(set)
    for r in lines(os.path.join(d, "scheduler.seat.jsonl")):
        s = canon(r.get("session")); t = r.get("t")
        if s is None or t is None: continue
        tenants[s].add(r.get("tenant"))
        run.note_sess(s, r.get("tier"), r.get("class"), canon(r.get("family")))
        ex = {k: r[k] for k in ("waited_s", "router_s", "seated_s", "rotate", "from") if k in r}
        run.seat[s].append((t, r.get("event"), r.get("why"), ex))
        run.t_end = max(run.t_end, t)
    mixed = [s for s, names in tenants.items() if len(names) > 1]
    if mixed:
        run.notes.append(f"{len(mixed)} session ids, such as {short(mixed[0])}, are used by several tenants: "
                         "each is reported as one session, so read its findings with care")
    for r in lines(os.path.join(d, "scheduler.hold.jsonl")):
        s = canon(r.get("session")); t = r.get("t")
        if s is None or t is None: continue
        run.note_sess(s, r.get("tier"), r.get("class"), canon(r.get("family")), canon(r.get("parent")))
        a = r.get("ahead") or {}
        run.hold[s].append((t, r.get("verdict"), canon(a.get("session")), a.get("verdict"), None))
        run.t_end = max(run.t_end, t)
    for r in lines(os.path.join(d, "scheduler.refuse.jsonl")):
        run.plugin_refuse.append((r.get("t"), canon(r.get("session")), r.get("reason") or r.get("why") or r.get("verdict")))
    for r in lines(os.path.join(d, "scheduler.price.jsonl")):
        rid = r.get("request")
        if rid is None: continue
        ps = canon(r.get("session"))
        # [5]: the most any candidate worker held (all tiers), for the peer-copy split
        run.price[rid] = (r.get("t"), r.get("isl") or 0, r.get("cached") or 0, r.get("priced_s"), ps, r.get("best_cached"))
        if ps:
            run.note_sess(ps, r.get("tier"), r.get("class"))
    # Forecast: turn lines always; FPM pass detail (live) gives prefill busy time and tokens computed per request.
    passes = []          # (w, start, end)
    prefill_w = set()
    f = opener(os.path.join(d, "scheduler.forecast.jsonl"))
    if f is not None:
        with f:
            for l in f:
                if '"kind":"turn"' in l:
                    r = json.loads(l)
                    if r.get("rid") is not None:
                        run.fc[r["rid"]] = (r.get("t"), r.get("ttft"))
                    if r.get("worker") is not None:
                        prefill_w.add(r["worker"])
                elif '"kind":"pass"' in l:
                    r = json.loads(l)
                    passes.append((r.get("w"), r.get("t", 0) - (r.get("step") or 0), r.get("t", 0)))
    have_detail = False
    if need_fpm and passes:
        f = opener(os.path.join(d, "scheduler.forecast.jsonl"))
        wre = re.compile(r'"w":(\d+)')
        with f:
            for l in f:
                if '"kind":"fpm"' not in l:
                    continue
                m = wre.search(l)
                if not m or int(m.group(1)) not in prefill_w:
                    continue
                r = json.loads(l)
                for q in r.get("req") or []:
                    if not q: continue
                    have_detail = True
                    rid = q[0]
                    # [rid, tokens this pass, tokens already computed]: the first entry's third field is the cache hit
                    run.computed[rid] += int(q[1] or 0) if len(q) > 1 else 0
                    if rid not in run.pstart:
                        run.pstart[rid] = r.get("t")
                        run.pt0[rid] = int(q[2] or 0) if len(q) > 2 else None
    return passes, prefill_w, have_detail


def load_sim(d, arm):
    run = Run("sim", f"{os.path.basename(os.path.normpath(d))} arm {arm}")
    opts = {}
    try:
        opts = json.load(open(os.path.join(d, arm + ".options.json")))
    except (OSError, ValueError):
        pass
    o = opts.get("options") or {}
    pol = o.get("policy_file") or opts.get("policy_file")
    run.policy_path = pol
    pw = None
    if o.get("disagg"):
        try: pw = int(str(o["disagg"]).split(",")[0])
        except ValueError: pass
    read_plugin_logs(run, os.path.join(d, arm + ".logs"), need_fpm=False)
    for r in lines(os.path.join(d, arm + ".refusals.jsonl")):
        u = r.get("uuid"); t = r.get("t")
        if u is None: continue
        k = r.get("kind")
        if k == "offer":
            run.offers[u].append(t)
            if r.get("session"):
                run.note_sess(r["session"], cls=r.get("class"))
                if u not in run.req:
                    run.req[u] = {"s": r["session"], "offer": t, "done": False}
                    run.by_sess[r["session"]].append(u)
        elif k == "refused":
            run.refusals[u].append(t)
        elif k == "retry":
            run.offers[u].append(t)
        run.t_end = max(run.t_end, t or 0)
    intervals = []
    workers = set()
    for r in lines(os.path.join(d, arm + ".jsonl")):
        u = r.get("uuid"); s = r.get("session_id")
        if u is None or s is None: continue
        h = ((r.get("metadata") or {}).get("client") or {}).get("headers") or {}
        run.note_sess(s, h.get("x-dynamo-meta-tier"), h.get("x-dynamo-meta-policy-class"), None,
                      h.get("x-dynamo-parent-session-id"))
        ms = lambda k: (r.get(k) / 1000.0) if r.get(k) is not None else None
        rh = [x for x in (r.get("routing_history") or []) if x.get("pool") == "prefill"]
        q = rh[0] if rh else {}
        e = run.req.get(u)
        if e is None:
            e = run.req[u] = {"s": s, "offer": ms("arrival_time_ms")}
            run.by_sess[s].append(u)
        isl = r.get("input_length") or 0
        e.update({
            "done": True, "arr": ms("arrival_time_ms"), "disp": ms("dispatched_at_ms"),
            "qin": (q.get("queue_entered_at_ms") or 0) / 1000.0 if q.get("queue_entered_at_ms") else None,
            "qwait": (q.get("queue_wait_ms") or 0) / 1000.0,
            "padm": ms("prefill_admit_ms"), "pend": ms("source_held_ms") or ms("first_token_ms"),
            "ft": ms("first_token_ms"), "end": ms("terminal_time_ms"), "status": r.get("status"),
            "isl": isl, "reuse": r.get("first_admission_reused_input_tokens"),
            "host": r.get("first_admission_host_reused_input_tokens") or 0,
            "overlap": q.get("reported_overlap_tokens"), "w": r.get("prefill_worker_idx"),
            "itl": (r.get("itl_ms") or 0) / 1000.0 if r.get("itl_ms") else None, "pid": u,
        })
        if e["padm"] is not None and e["pend"] is not None:
            intervals.append((e["w"], e["padm"], e["pend"]))
        if e["w"] is not None:
            workers.add(e["w"])
        run.t_end = max(run.t_end, e["end"] or 0)
    run.busy = Busy(intervals, pw or len(workers) or 1)
    run.notes.append(f"prefill busy from {len(intervals)} request prefill spans (admit -> KV held), {run.busy.workers} workers")
    return run


def load_live(d, frontend, block_tokens):
    run = Run("live", os.path.basename(os.path.normpath(d)))
    run.policy_path = None
    for p in ("live.policy.yaml", "policy.yaml"):
        if os.path.exists(os.path.join(d, p)):
            run.policy_path = os.path.join(d, p); break
    pdir = plugin_dir(d)
    run.notes.append(f"plugin logs from {pdir}")
    passes, prefill_w, have_detail = read_plugin_logs(run, pdir, need_fpm=True)
    # 1. Client offers and records on the client clock (shifted to the plugin clock once the offset is known).
    cl_first = {}
    for r in lines(os.path.join(d, "live.refusals.jsonl")):
        u = r.get("uuid"); t = r.get("t"); s = canon(r.get("session") or r.get("session_id"))
        if u is None or t is None: continue
        k = r.get("kind")
        if k == "offer":
            run.offers[u].append(t)
            if s:
                run.note_sess(s, cls=r.get("class"))
                cl_first.setdefault(s, t)
                if u not in run.req:
                    run.req[u] = {"s": s, "offer": t, "done": False}
                    run.by_sess[s].append(u)
        elif k == "refused":
            run.refusals[u].append(t)
        elif k == "retry":
            run.offers[u].append(t)
    recs = defaultdict(list)     # session -> [(arrival s client clock, uuid)] of served requests
    crid = {}                    # client request id (the frontend's x_request_id) -> uuid
    for r in lines(os.path.join(d, "live.jsonl")):
        u = r.get("uuid") or r.get("request_id") or r.get("x_request_id")
        h = ((r.get("metadata") or {}).get("client") or {}).get("headers") or {}
        s = canon(r.get("session_id") or r.get("session") or h.get("x-dynamo-session-id"))
        if u is None or s is None: continue
        if r.get("request_id"):
            crid[r["request_id"]] = u
        run.note_sess(s, r.get("tier") or h.get("x-dynamo-meta-tier"), r.get("class") or h.get("x-dynamo-meta-policy-class"))
        sec = lambda k: (r.get(k) / 1000.0) if isinstance(r.get(k), (int, float)) else None
        e = run.req.get(u)
        if e is None:
            e = run.req[u] = {"s": s, "offer": sec("arrival_time_ms")}
            run.by_sess[s].append(u)
            cl_first[s] = min(cl_first.get(s, e["offer"] or 0), e["offer"] or 0)
        st = r.get("status")
        try: st = int(st)
        except (TypeError, ValueError): st = None
        ft = sec("first_token_ms")
        if st is None and ft is not None and not r.get("error"): st = 200
        e.update({"done": True, "arr": sec("arrival_time_ms"), "ft": ft, "end": sec("terminal_time_ms"),
                  "status": st, "isl": r.get("input_length") or r.get("isl") or 0, "err": r.get("error"),
                  "itl": (r.get("itl_ms") or 0) / 1000.0 if r.get("itl_ms") else None})
        if st == 200 and e["arr"] is not None:
            recs[s].append((e["arr"], u))
    known = set(run.seat) | set(run.hold) | {p[4] for p in run.price.values() if p[4]}
    # A client session the plugin does not know but whose id without a ':worker:N' suffix it does: use the plugin's.
    remap = {c: WORKER.sub("", c) for c in list(run.by_sess) if c not in known and WORKER.sub("", c) in known}
    for c, k in remap.items():
        for u in run.by_sess.pop(c):
            run.req[u]["s"] = k; run.by_sess[k].append(u)
        if c in recs: recs[k].extend(recs.pop(c))
        if c in cl_first: cl_first[k] = min(cl_first.pop(c), cl_first.get(k, float("inf")))
        i = run.sess.pop(c, None)
        if i: run.note_sess(k, i["tier"], i["cls"])
    if remap:
        run.notes.append(f"live session ids: {len(remap)} client sessions mapped to the plugin's id without ':worker:N'")
    cs = set(run.by_sess)
    run.notes.append(f"live session ids: {len(cs & known)} of {len(cs)} client sessions found in the plugin logs"
                     + ("" if cs & known or not cs else f" (client e.g. {next(iter(cs))!r}, plugin e.g. {next(iter(known), None)!r})"))
    # 2. Pair served client requests with the plugin's price lines: same session, input length within PAIR_ISL_TOL,
    #    in order (each price line used once).
    price_by_s = defaultdict(list)
    for rid, p in run.price.items():
        if p[4]: price_by_s[p[4]].append((p[0], rid, p[1]))
    for x in price_by_s.values(): x.sort()
    pairs = []
    fe = read_frontend(run, frontend) if frontend else {}
    # 2a. Exact: the frontend's line carries both the plugin's request id and the client's (x_request_id).
    used_u, used_r = set(), set()
    for rid, x in fe.items():
        u = crid.get(x.get("x_request_id"))
        if u is not None and rid in run.price and u not in used_u and run.req[u].get("arr") is not None:
            pairs.append((u, rid, run.price[rid][0] - run.req[u]["arr"])); used_u.add(u); used_r.add(rid)
    n_exact = len(pairs)
    # 2b. Otherwise: same session, input length within PAIR_ISL_TOL, in order.
    for s, rs in recs.items():
        rs.sort(); ps = [x for x in price_by_s.get(s, []) if x[1] not in used_r]; j = 0
        for a, u in rs:
            if u in used_u: continue
            isl = run.req[u]["isl"]
            k = j
            while k < len(ps) and abs(ps[k][2] - isl) > PAIR_ISL_TOL:
                k += 1
            if k < len(ps):
                pairs.append((u, ps[k][1], ps[k][0] - a)); j = k + 1
    # 3. Clock offset plugin - client: first seats (seat time - waited_s vs first client offer), else the pairs'
    #    10th percentile of (price time - client arrival): a price line is written at dispatch, after any hold.
    diffs = []
    for s, ev in run.seat.items():
        if s not in cl_first: continue
        for t, e, why, ex in ev:
            if e == "seat" and "waited_s" in ex:
                diffs.append(t - ex["waited_s"] - cl_first[s]); break
    diffs.sort()
    if len(diffs) >= 20:
        off = diffs[len(diffs) // 2]
        how = f"median of {len(diffs)} sessions' first seat - wait - first client offer"
    elif len(pairs) >= 20:
        pd = sorted(x[2] for x in pairs); off = pd[len(pd) // 10]
        how = f"10th percentile of {len(pd)} paired (price time - client arrival)"
    else:
        off = 0.0; how = f"only {len(diffs)} first seats and {len(pairs)} pairs, under 20: 0, times not aligned"
    run.notes.append(f"live clock offset plugin - client {off:.3f} s ({how})")
    for e in run.req.values():
        for k in ("offer", "arr", "ft", "end"):
            if e.get(k) is not None: e[k] += off
        run.t_end = max(run.t_end, e.get("end") or e.get("arr") or 0)
    for u in run.refusals:
        run.refusals[u] = [t + off for t in run.refusals[u]]
    for u in run.offers:
        run.offers[u] = [t + off for t in run.offers[u]]
    # Frontend clock -> plugin clock: the 1st percentile of (frontend selection time - price time); a price line is
    # written at dispatch and the prefill worker is selected at or after it.
    fd = sorted(fe[rid]["ts"] - run.price[rid][0] for rid in fe if rid in run.price and fe[rid].get("ts") is not None)
    fe_off = fd[len(fd) // 100] if len(fd) >= 20 else None
    if fe_off is not None:
        run.notes.append(f"frontend clock - plugin clock {fe_off:.3f} s (1st percentile of {len(fd)} selection - price times); "
                         "the prefill worker's selection time stands in for prefill start (rules 1, 4, 7 timelines)")
    if block_tokens is None:
        rr = sorted(run.price[rid][2] / float(fe[rid]["effective_cached_blocks"]) for rid in fe if rid in run.price
                    and run.price[rid][2] > 0 and _f(fe[rid].get("effective_cached_blocks")))
        block_tokens = 2 ** round(math.log2(rr[len(rr) // 2])) if rr else 64
        run.notes.append(f"block size {block_tokens} tokens " + (f"(median price cached / frontend cached blocks over {len(rr)})" if rr else "(default)"))
    src = Counter(); bad_pick = 0
    for u, rid, _ in pairs:
        e = run.req[u]; e["pid"] = rid; e["disp"] = run.price[rid][0]
        if rid in run.pstart: e["padm"] = run.pstart[rid]
        if run.pt0.get(rid) is not None:
            e["reuse"] = run.pt0[rid]; e["reuse_src"] = "FPM"
        elif rid in run.computed:
            e["reuse"] = max(0, e["isl"] - run.computed[rid]); e["reuse_src"] = "FPM"
        elif rid in fe:
            c = fe_cached(fe[rid], block_tokens)
            if c is not None:
                e["reuse"] = min(c, e["isl"]); e["reuse_src"] = "frontend"
        if rid in fe:
            e["fe"] = fe[rid]
            if fe_off is not None and fe[rid].get("ts") is not None and e.get("padm") is None:
                pk = fe[rid]["ts"] - fe_off
                # only a pick between dispatch and first token (log second-resolution or clock skew otherwise)
                if e["disp"] - 1 <= pk <= (e.get("ft") if e.get("ft") is not None else pk) + 1:
                    e["padm"] = pk; e["padm_src"] = "frontend selection"
                else:
                    bad_pick += 1
        e["priced_s"] = run.price[rid][3]
        src[e.get("reuse_src", "none")] += 1
    if bad_pick:
        run.notes.append(f"{bad_pick} frontend picks fell outside dispatch..first token and were not used")
    run.notes.append(f"live pairing: {len(pairs)} of {sum(len(x) for x in recs.values())} served client requests matched to plugin "
                     f"price lines ({n_exact} by the frontend's request_id/x_request_id, the rest by session and input length "
                     f"within {PAIR_ISL_TOL})")
    run.notes.append("engine-side cache hit for rules 4 and 5: " + ", ".join(f"{k} {n}" for k, n in src.most_common()) +
                     ("" if have_detail else "; no FPM request detail in the run dir") +
                     (f"; frontend = (effective cached + host pinned blocks) x {block_tokens} tokens, the router's view, not the engine's"
                      if src.get("frontend") else ""))
    pw = [(w, a, b) for w, a, b in passes if w in prefill_w]
    if pw:
        run.busy = Busy(pw, len(prefill_w))
        run.notes.append(f"prefill busy from {len(pw)} FPM passes on {len(prefill_w)} prefill workers")
    else:
        # No FPM passes in the run dir: a prefill worker is busy from the frontend's pick of it to the turn's first token.
        fw = {x.get("worker_id") for x in fe.values() if x.get("worker_type") == "prefill" and x.get("worker_id")}
        iv = [(e["fe"].get("worker_id"), e["padm"], e["ft"]) for e in run.req.values()
              if e.get("padm_src") and e.get("ft") is not None and e["fe"].get("worker_type") == "prefill"]
        run.busy = Busy(iv, len(fw) or 1)
        run.notes.append(f"no FPM passes in the run dir: prefill busy = frontend pick -> first token of {len(iv)} paired turns on "
                         f"{len(fw)} prefill workers (an upper bound on busy time)" if iv else
                         "no FPM passes and no frontend picks: prefill idleness unknown, so rules 1 and 7 cannot fire")
    return run


ANSI = re.compile(r"\x1b\[[0-9;]*m")
KV = re.compile(r'(\w+)=("([^"]*)"|\S+)')
TS = re.compile(r"\s*(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(\.\d+)?Z?")


def read_frontend(run, path):
    """Frontend log 'Selected worker' lines -> {request_id: {field: value}}, the prefill pick preferred."""
    f = opener(path)
    if f is None:
        run.notes.append(f"frontend log {path} not found"); return {}
    by = {}; n = 0
    with f:
        for l in f:
            if "Selected worker" not in l: continue
            kv = {m.group(1): (m.group(3) if m.group(3) is not None else m.group(2)) for m in KV.finditer(ANSI.sub("", l))}
            rid = kv.get("request_id")
            if not rid: continue
            n += 1
            keep = {k: v for k, v in kv.items() if k in ("worker_type", "worker_id", "dp_rank", "selection", "x_request_id")
                    or "overlap" in k or "cached" in k or "blocks" in k or "pinned" in k}
            m = TS.match(ANSI.sub("", l))
            if m:
                try:
                    keep["ts"] = datetime.fromisoformat(m.group(1) + (m.group(2) or "")[:7] + "+00:00").timestamp()
                except ValueError:
                    pass
            old = by.get(rid)
            if old is None or (old.get("worker_type") != "prefill" and keep.get("worker_type") == "prefill"):
                by[rid] = keep
    run.notes.append(f"frontend: {n} 'Selected worker' lines, {len(by)} request ids")
    return by


def fe_cached(x, block_tokens):
    """Tokens the router saw cached for the picked worker: effective cached (else overlap) blocks + host pinned blocks."""
    def num(k):
        try: return float(x[k])
        except (KeyError, TypeError, ValueError): return None
    b = num("effective_cached_blocks")
    if b is None: b = num("overlap_blocks")
    if b is None: return None
    return int((b + (num("host_pinned_blocks") or 0)) * block_tokens)


# ---------------------------------------------------------------------------------------------------------------------
def held_in(run, s, a, b):
    """Plugin hold time per verdict for session s within [a, b] (a verdict lasts until the session's next line)."""
    hs = run.hold.get(s) or []
    out = Counter(); aheads = []
    for i, (t, v, ah, av, det) in enumerate(hs):
        nt = hs[i + 1][0] if i + 1 < len(hs) else b
        lo, hi = max(a, t), min(b, nt)
        if hi > lo and v not in PASSED:
            out[v] += hi - lo
            if ah: aheads.append((ah, av))
    return out, aheads


def dominant(run, s, a, b):
    """Why a wait in [a, b] lasted: the hold verdict with the most time (behind_earlier -> its head's verdict), as
    (kind, reason) with kind kv (seat gate), compute (ttft / prefill_rho / ... holds, or a head that had passed) or
    router (no plugin hold for most of the wait)."""
    held, aheads = held_in(run, s, a, b)
    if not held or sum(held.values()) < 0.5 * (b - a):
        return "router", "no plugin hold"
    v = held.most_common(1)[0][0]
    if v == "behind_earlier" and aheads:
        av = aheads[-1][1] or "?"
        if av in PASSED:
            return "compute", "behind a passed head"
        return ("kv" if av in KV_HOLDS else "compute"), f"behind a head on {av}"
    return ("kv" if v in KV_HOLDS else "compute"), v


def head_waiting(run, ah, t):
    """True if session ah had a turn offered by t and not yet in prefill (sim) / first token (live) at t."""
    for u in run.by_sess.get(ah) or []:
        e = run.req[u]
        st = max([x for x in (run.offers.get(u) or []) + [e.get("offer")] if x is not None and x <= t] or [None], key=lambda x: x or 0)
        en = e.get("padm") or e.get("ft")
        if st is not None and (en is None or en > t):
            return True
    return False


def timeline(run, s, a, b, focus=None, limit=14):
    """One line: the session's events in [a, b], times relative to a."""
    ev = []
    for t, v, ah, av, det in run.hold.get(s) or []:
        if a <= t <= b:
            x = f"hold {v}"
            if ah: x += f"(ahead {short(ah)}: {av})"
            ev.append((t, x))
    for t, e, why, ex in run.seat.get(s) or []:
        if a <= t <= b:
            ev.append((t, f"{e} {why}" + (f" router {ex['router_s']:.1f}s" if ex.get("router_s") else "")))
    for u in run.by_sess.get(s) or []:
        e = run.req[u]
        for t in run.offers.get(u) or [e.get("offer")]:
            if t is not None and a <= t <= b: ev.append((t, "offer"))
        for t in run.refusals.get(u) or []:
            if a <= t <= b: ev.append((t, "REFUSED"))
        for k, name in (("qin", "router queue"), ("padm", "prefill"), ("ft", "first token")):
            t = e.get(k)
            if t is not None and a <= t <= b:
                extra = ""
                if k == "padm" and e.get("isl"):
                    extra = f" isl {e['isl'] // 1000}k" + (f" reuse {e['reuse'] // 1000}k" if e.get("reuse") is not None else "")
                ev.append((t, name + extra))
    ev.sort(key=lambda x: x[0])
    # a run of more than 3 hold lines (a family's members flapping between admit and a hold) becomes one entry
    out, i = [], 0
    while i < len(ev):
        j = i
        while j < len(ev) and ev[j][1].startswith("hold "):
            j += 1
        if j == i:
            out.append(ev[i]); i += 1
        elif j - i > 3:
            c = Counter(x[1].split("(")[0][5:] for x in ev[i:j])
            out.append((ev[i][0], f"{j - i} holds over {ev[j - 1][0] - ev[i][0]:.0f}s (" + ", ".join(f"{k} {n}" for k, n in c.most_common(3)) + ")"))
            i = j
        else:
            out.extend(ev[i:j]); i = j
    ev = out
    if len(ev) > limit:
        if focus is not None:
            i = min(range(len(ev)), key=lambda j: abs(ev[j][0] - focus))
            lo = max(0, min(i - limit // 2, len(ev) - limit))
            ev = ev[lo:lo + limit]
        else:
            ev = ev[:limit]
    return f"t0={a:.0f}s: " + "; ".join(f"+{t - a:.1f} {x}" for t, x in ev)


def check(run):
    pol_ttft, pol_itl, pol_wl = parse_policy(run.policy_path)
    ttft = pol_ttft or dict(DEFAULT_TTFT_S)
    itl = pol_itl or dict(DEFAULT_ITL_S)
    run.notes.append("targets from " + (f"policy {run.policy_path}" if pol_ttft else "defaults (policy not found)") +
                     f": TTFT {ttft}, ITL {itl}, wait limit {pol_wl or 'default'}")
    cls_of = lambda s: (run.sess.get(s) or {}).get("cls") or "standard"
    hits = defaultdict(list)    # rule -> [(score, session, text, a, b, focus)]

    def hit(rule, s, score, text, a, b, focus=None, sub=None):
        hits[rule].append((score, s, text, a, b, focus, sub))

    # Per-request rules
    for u, e in run.req.items():
        s = e["s"]; c = cls_of(s); tgt = ttft.get(c)
        offer = e.get("offer"); ft = e.get("ft")
        # 1 idle wait: from the turn's offer (or arrival) to prefill admit (sim) / first prefill pass (live) / first token
        # The admitted attempt only: the last offer before prefill (a refused attempt is rules 7, 8 and 11).
        stop = e.get("padm") or ft
        tries = [x for x in (run.offers.get(u) or []) + [offer, e.get("arr")] if x is not None and (stop is None or x <= stop)]
        start = max(tries) if tries else None
        if start is not None and stop is not None and stop > start:
            ov = run.busy.some_idle(start, stop)
            if ov >= RULES["idle_wait"]["min_idle_overlap_s"]:
                held, aheads = held_in(run, s, start, stop)
                ph = sum(held.values())
                who = ", ".join(f"{v} {x:.0f}s" for v, x in held.most_common(3)) or "no plugin hold"
                rq = (stop - start) - ph
                kind, why = dominant(run, s, start, stop)
                hit("idle_wait", s, ov, f"waited {stop - start:.0f}s, a prefill worker idle {ov:.0f}s of it; held by: {who}; "
                    f"rest (router/engine queue) {rq:.0f}s" + (f"; ahead {short(aheads[-1][0])}" if aheads else ""),
                    start, stop + 1, start, sub=f"{kind}_wait")
        # 3 forecast miss
        pid = e.get("pid")
        fc = run.fc.get(pid) if pid is not None else None
        # the forecast log's turn line is written after the turn's prefill; its dispatch time is the price line's
        pr = run.price.get(pid) if pid is not None else None
        disp = pr[0] if pr and pr[0] is not None else None
        if tgt and fc and fc[1] is not None and ft is not None and disp is not None:
            after = ft - disp
            if fc[1] <= tgt and after > tgt * RULES["forecast_miss"]["late_factor"]:
                hit("forecast_miss", s, after - tgt, f"forecast {fc[1]:.2f}s at dispatch, first token {after:.2f}s after "
                    f"dispatch (target {tgt:.0f}s), isl {e.get('isl', 0) // 1000}k", disp - 5, ft + 1, disp)
        # 4 price overcount
        p = run.price.get(pid) if pid is not None else None
        if p and e.get("reuse") is not None:
            pnew = max(0, p[1] - p[2]); enew = max(0, (e.get("isl") or p[1]) - e["reuse"])
            extra = pnew - enew
            if extra >= RULES["price_overcount"]["min_extra_tokens"] and pnew >= RULES["price_overcount"]["min_ratio"] * max(enew, 1):
                host = e.get("host") or 0
                blind = p[2] < 0.1 * e["reuse"]
                rsrc = e.get("reuse_src", "engine record" if run.kind == "sim" else "FPM")
                # The price is the placed worker's own prefix. When another worker held the
                # hit (best_cached), the engine loaded it from there (a KVCR peer copy); the gate's
                # forecast priced the turn at that best prefix, and the meter is repriced at the
                # engine's reuse when the prefill leg ends (rate_rule.true_up).
                best = p[5] if len(p) > 5 else None
                peer = best is not None and best - p[2] >= 0.5 * extra
                why = (f"another worker held {best // 1000}k: placed off the holder, the engine loaded the copy (gate priced the best prefix)"
                       if peer else
                       ("router saw none of the engine's hit (index miss" + (", host hit" if host >= 0.5 * extra else "") + ")") if blind else
                       ("hit under-credited (index held less than the engine reused" + (f"; host share {host / max(1, e['reuse']):.0%}" if run.kind == "sim" else "") + ")"))
                hit("price_overcount", s, extra, f"priced {pnew // 1000}k new, {'the router saw' if rsrc == 'frontend' else 'engine computed'} {enew // 1000}k (isl {p[1] // 1000}k, "
                    f"priced cached {p[2] // 1000}k, {'router (frontend) cached' if rsrc == 'frontend' else 'engine reuse'} {e['reuse'] // 1000}k" + (f", host {host // 1000}k" if run.kind == "sim" else "")
                    + (f", router overlap {e['overlap'] // 1000}k" if e.get("overlap") is not None else "") + f"): {why}",
                    (e.get("offer") or p[0]) - 1, (ft or p[0]) + 1, p[0], sub=("peer_copy" if peer else "router_saw_none" if blind else "partial_credit") + ("_vs_frontend" if rsrc == "frontend" else ""))
        # 4b live without the engine's own hit: first token far sooner after the prefill worker was picked than the
        # plugin's price of the turn's own prefill allows (the engine had cache the price did not count)
        if run.kind == "live" and p and e.get("reuse_src") != "FPM" and e.get("padm") is not None and ft is not None:
            ps_ = e.get("priced_s") or 0
            took = ft - e["padm"]
            if ps_ >= RULES["price_overcount"]["min_priced_s"] and took < RULES["price_overcount"]["fast_share"] * ps_:
                hit("price_overcount", s, ps_ - took, f"priced {max(0, p[1] - p[2]) // 1000}k new ({ps_:.1f}s of prefill), first token "
                    f"{took:.2f}s after the prefill worker was picked: the engine had cache the price did not count (timing; "
                    f"isl {p[1] // 1000}k, priced cached {p[2] // 1000}k)", (offer or p[0]) - 1, ft + 1, e["padm"], sub="fast_first_token")
        # 11 retry storm / failed / slow ITL
        nref = len(run.refusals.get(u) or [])
        if nref >= RULES["retry_storm"]["min_refusals"]:
            hit("retry_storm", s, nref, f"refused {nref} times" + (", never served" if not e.get("done") else ""),
                offer or 0, (ft or run.refusals[u][-1]) + 1)
        if e.get("done") and e.get("status") not in (200, None):
            hit("failed", s, 1, f"status {e.get('status')} {str(e.get('err') or '')[:60]}", (offer or 0) - 1, (e.get("end") or offer or 0) + 1)
        it = itl.get(c)
        if it and e.get("itl") and e["itl"] > it * RULES["slow_itl"]["itl_factor"]:
            hit("slow_itl", s, e["itl"] / it, f"ITL {e['itl'] * 1000:.0f} ms vs target {it * 1000:.0f} ms", (offer or 0), (e.get("end") or 0))

    # Per-session rules
    for s, us in run.by_sess.items():
        rs = sorted((run.req[u] for u in us), key=lambda e: e.get("offer") or e.get("arr") or 0)
        seats = run.seat.get(s) or []
        # 6 quick reseat
        last_un = None
        for t, ev, why, ex in seats:
            if ev == "unseat":
                last_un = (t, why)
            elif ev == "seat" and last_un is not None:
                dt = t - last_un[0]
                if dt <= RULES["quick_reseat"]["within_s"]:
                    hit("quick_reseat", s, 1, f"unseat {last_un[1]} -> seat {why} after {dt:.1f}s", last_un[0] - 30, t + 5, last_un[0], sub=f"after_{last_un[1]}")
                last_un = None
        # 5 warm return
        prev_isl = 0; prev_end = None
        for e in rs:
            off = e.get("offer") or e.get("arr")
            if e.get("done") and off is not None and prev_end is not None and e.get("reuse") is not None:
                prefix = min(prev_isl, e.get("isl") or 0)
                gap = off - prev_end
                un = [(t, why) for t, ev, why, ex in seats if ev == "unseat" and prev_end <= t <= off]
                if prefix >= RULES["warm_recompute"]["min_prefix_tokens"] and (un or gap >= RULES["warm_recompute"]["return_gap_s"]):
                    hit_ = e["reuse"] / prefix
                    if hit_ < RULES["warm_recompute"]["max_hit"]:
                        cause = f"after unseat {un[-1][1]}" if un else f"after a {gap:.0f}s think"
                        hit("warm_recompute", s, prefix - e["reuse"], f"{cause}: reused {e['reuse'] // 1000}k of {prefix // 1000}k seen "
                            f"(recomputed {(prefix - e['reuse']) // 1000}k" + (", hit per the frontend" if e.get("reuse_src") == "frontend" else "") + ")", prev_end - 5, (e.get("ft") or off) + 1, off,
                            sub=f"after_{un[-1][1]}" if un else "after_think")
            if e.get("done"):
                prev_isl = max(prev_isl, e.get("isl") or 0); prev_end = e.get("end") or prev_end
        # 8 never seated / waited past the wait limit
        tier = run.tier(s)
        wl = pol_wl.get(tier, RULES["never_seated"]["default_wait_limit_s"])
        first_offer = min((e.get("offer") for e in rs if e.get("offer") is not None), default=None)
        seated = [x for x in seats if x[1] == "seat"]
        if first_offer is not None and not seated and not any(e.get("done") and e.get("status") == 200 for e in rs):
            if run.t_end - first_offer > RULES["never_seated"]["end_margin_s"]:
                hit("never_seated", s, run.t_end - first_offer, f"never seated: first offer at {first_offer:.0f}s, "
                    f"{sum(len(run.refusals.get(u) or []) for u in us)} refusals, run end {run.t_end:.0f}s", first_offer - 1, run.t_end,
                    sub="never_seated")
        elif seated and seated[0][3].get("waited_s", 0) > wl:
            w = seated[0][3]["waited_s"]
            hit("never_seated", s, w, f"first seat after {w:.0f}s (wait limit {wl:.0f}s)", seated[0][0] - w - 1, seated[0][0] + 1, sub="past_wait_limit")

    # 2 behind a passed head
    for s, hs in run.hold.items():
        for i, (t, v, ah, av, det) in enumerate(hs):
            if v != "behind_earlier" or av not in PASSED: continue
            nxt = [x[0] for x in hs[i + 1:i + 2]] + [x[0] for x in run.seat.get(s, []) if x[0] >= t][:1]
            # Once the named head seats or leaves, this session waits behind some other
            # head; older logs do not name it (the hold line kept the first head), so the
            # hold counts here only until then.
            nxt += [x[0] for x in run.seat.get(ah, []) if x[0] >= t and x[1] in ("seat", "leave")][:1]
            end = min(nxt) if nxt else t
            held = end - t
            if held >= RULES["behind_passed"]["min_held_s"]:
                # The head's next seat carries router_s (gate Go -> dispatch) and its Go came before this hold
                nx = next((x for x in run.seat.get(ah, []) if x[0] >= t and x[1] == "seat"), None)
                ar = nx[3].get("router_s") if nx else None
                conf = bool(ar and ar > 0 and nx[0] - ar <= t + 1e-6)
                sub = "head_seating_on_router" if conf else ("head_turn_queued" if head_waiting(run, ah, t) else "head_not_waiting")
                hit("behind_passed", s, held, f"held {held:.0f}s behind {short(ah)} ({av}" + (f", that head's router wait {ar:.0f}s" if ar else "") + f"; {sub})",
                    t - 5, end + 1, t, sub=sub)

    # 7 refused while prefill had room (client refusals and plugin refusals)
    for u, ts in run.refusals.items():
        e = run.req.get(u) or {}
        s = e.get("s")
        if not s: continue
        offs = run.offers.get(u) or [e.get("offer")]
        for t in ts:
            o = max([x for x in offs if x is not None and x <= t] or [t])
            wait = t - o
            if wait < RULES["refused_with_room"]["min_wait_s"]: continue
            idle = run.busy.some_idle(o, t)
            if idle / wait >= RULES["refused_with_room"]["min_idle_share"]:
                kind, why = dominant(run, s, o, t)
                if kind == "kv":      # held for KV room or a seat cap: no room, the gate's own refusal
                    continue
                held, _ = held_in(run, s, o, t)
                who = ", ".join(f"{v} {x:.0f}s" for v, x in held.most_common(2)) or "no plugin hold"
                hit("refused_with_room", s, idle, f"refused after {wait:.0f}s, a prefill worker idle {idle / wait:.0%} of it; "
                    f"mostly {why}; held by: {who}", o - 1, t + 1, t, sub=f"{kind}_wait")

    # 9 stranded member and 10 rotation gap (family level)
    root_final = {}
    for s, ev in run.seat.items():
        for t, e, why, ex in ev:
            if e == "unseat" and why == "session_final" and run.fam(s) == s:
                root_final[s] = max(root_final.get(s, 0), t)
    rot = defaultdict(list)   # family -> [t] rotation unseats
    for s, ev in run.seat.items():
        for t, e, why, ex in ev:
            if e == "unseat" and (why in ROTATION_UNSEATS or ex.get("rotate")) and why != "session_final":
                rot[run.fam(s)].append(t)
    for f in rot: rot[f].sort()
    for s, us in run.by_sess.items():
        f = run.fam(s)
        for u in us:
            e = run.req[u]; o = e.get("offer")
            if o is None: continue
            ft = e.get("ft")
            wait = (ft if ft is not None else run.t_end) - o
            if f != s and f in root_final and o > root_final[f] and wait >= RULES["stranded_member"]["min_wait_s"]:
                hit("stranded_member", s, wait, f"offered {o - root_final[f]:.0f}s after root {short(f)}'s final, "
                    + (f"first token after {wait:.0f}s" if ft is not None else "never served"), root_final[f] - 5, (ft or run.t_end) + 1, o)
            rs_ = rot.get(f)
            if rs_ and wait >= RULES["rotation_gap"]["min_wait_s"]:
                i = bisect.bisect_right(rs_, o) - 1
                if i >= 0:
                    # the family's last rotation unseat before this offer, with no seat of this session in between
                    tu = rs_[i]
                    reseat = [t for t, ev, why, ex in run.seat.get(s, []) if ev == "seat" and tu < t <= o]
                    if not reseat:
                        hit("rotation_gap", s, wait, f"rotated out at {tu:.0f}s; next turn offered {o - tu:.0f}s later waited "
                            + (f"{wait:.0f}s to first token" if ft is not None else "and was never served"), tu - 5, (ft or run.t_end) + 1, o)
    for t, s, why in run.plugin_refuse:
        if s and t is not None:
            # plugin 429s: room is judged as for client refusals over the 60 s before
            idle = run.busy.some_idle(t - 60, t)
            if idle / 60.0 >= RULES["refused_with_room"]["min_idle_share"]:
                hit("refused_with_room", s, idle, f"plugin refused ({why}); a prefill worker idle {idle / 60:.0%} of the minute before", t - 60, t + 1, t)
    return hits, ttft


def summarize(run, hits, top):
    sessions = set(run.by_sess) | set(run.seat) | set(run.hold)
    sessions = {s for s in sessions if run.by_sess.get(s)}
    fams = {run.fam(s) for s in sessions}
    tiers = Counter(run.tier(s) for s in sessions)
    ftier = {}
    for x in sorted(sessions, key=lambda x: run.fam(x) != x):   # a root's own tier first
        ftier.setdefault(run.fam(x), run.tier(x))
    ftiers = Counter(ftier.values())
    out = {"run": run.label, "kind": run.kind, "sessions": len(sessions), "families": len(fams), "requests": len(run.req),
           "sessions_by_tier": dict(tiers), "families_by_tier": dict(ftiers), "end_s": round(run.t_end, 1), "rules": {}, "notes": run.notes,
           "thresholds": RULES}
    worst = {}
    for rule in RULES:
        h = hits.get(rule, [])
        ss = {x[1] for x in h}; ff = {run.fam(s) for s in ss}
        bt = Counter(run.tier(s) for s in ss)
        fb = Counter(ftier.get(f, "?") for f in ff)
        sub = defaultdict(lambda: [0, set()])
        for x in h:
            if x[6]:
                sub[x[6]][0] += 1; sub[x[6]][1].add(x[1])
        out["rules"][rule] = {
            "events": len(h), "sessions": len(ss), "families": len(ff),
            "sessions_share": round(len(ss) / max(1, len(sessions)), 4), "families_share": round(len(ff) / max(1, len(fams)), 4),
            "sessions_by_tier": dict(bt),
            "sessions_share_by_tier": {t: round(bt[t] / max(1, tiers[t]), 4) for t in bt},
            "families_by_tier": dict(fb),
            "families_share_by_tier": {t: round(fb[t] / max(1, ftiers[t]), 4) for t in fb},
            "split": {k: {"events": v[0], "sessions": len(v[1])} for k, v in sorted(sub.items())},
        }
        # worst: highest score, one per session
        seen = set(); w = []
        hs = sorted(h, key=lambda x: -x[0])
        for x in hs:
            if x[1] in seen: continue
            seen.add(x[1]); w.append(x)
            if len(w) >= top: break
        # every split shows at least its worst two, so a rare split (e.g. a router-side wait) is not hidden
        for label in sub:
            have = sum(1 for x in w if x[6] == label)
            for x in hs:
                if have >= 2: break
                if x[6] == label and x[1] not in seen:
                    seen.add(x[1]); w.append(x); have += 1
        worst[rule] = w
    return out, worst


def markdown(run, out, worst, ttft):
    L = [f"# Odd experiences: {run.label}", "",
         f"{out['kind']} run, {out['requests']} requests, {out['sessions']} sessions, {out['families']} families "
         f"(sessions {', '.join(f'{t} {n}' for t, n in sorted(out['sessions_by_tier'].items()))}; families "
         f"{', '.join(f'{t} {n}' for t, n in sorted(out['families_by_tier'].items()))}), end {out['end_s']:.0f} s.", "",
         "| # | rule | events | sessions (share) | families (share) | sessions by tier (share of tier) | families by tier | split (events/sessions) |",
         "|---|---|---|---|---|---|---|---|"]
    for i, (rule, r) in enumerate(out["rules"].items(), 1):
        bt = ", ".join(f"{t} {n} ({r['sessions_share_by_tier'][t]:.1%})" for t, n in sorted(r["sessions_by_tier"].items())) or "-"
        fb = ", ".join(f"{t} {n} ({r['families_share_by_tier'][t]:.1%})" for t, n in sorted(r["families_by_tier"].items())) or "-"
        sp = ", ".join(f"{k} {v['events']}/{v['sessions']}" for k, v in r["split"].items()) or "-"
        L.append(f"| {i} | `{rule}`: {RULE_TEXT[rule]} | {r['events']} | {r['sessions']} ({r['sessions_share']:.1%}) | "
                 f"{r['families']} ({r['families_share']:.1%}) | {bt} | {fb} | {sp} |")
    L.append("")
    for rule, w in worst.items():
        if not w: continue
        L.append(f"## `{rule}`: worst {len(w)} sessions")
        for score, s, text, a, b, focus, sub in w:
            L.append(f"- **{short(s)}** ({run.tier(s)}" + (f", {sub}" if sub else "") + f"): {text}")
            L.append(f"  - {timeline(run, s, a, b, focus)}")
        L.append("")
    L.append("## Notes")
    L += [f"- {n}" for n in out["notes"]]
    th = "; ".join(f"{k} {v}" for k, v in RULES.items() if v)
    L.append(f"- thresholds: {th}")
    return "\n".join(L) + "\n"


def table(d):
    """Sessions flagged per rule (events in brackets) for every report in d, one row each."""
    ps = sorted(glob.glob(os.path.join(d, "*.odd.json")))
    print("| run | sessions | " + " | ".join(RULES) + " |")
    print("|---" * (len(RULES) + 2) + "|")
    for p in ps:
        j = json.load(open(p))
        row = [f"{j['rules'].get(r, {}).get('sessions', '-')} ({j['rules'].get(r, {}).get('events', '-')})" for r in RULES]
        print(f"| {os.path.basename(p)[:-len('.odd.json')]} | {j['sessions']} | " + " | ".join(row) + " |")
    print(f"\n{len(ps)} reports; cell: sessions flagged (events). Rules: odd_finder.py RULES.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--table", metavar="DIR", help="print one markdown table (sessions per rule) of every *.odd.json in DIR")
    ap.add_argument("--arm", help="sim arm (default: every arm in the cell)")
    ap.add_argument("--out", help="output prefix (default RUN_DIR/<arm> or RUN_DIR/odd)")
    ap.add_argument("--frontend", help="live: frontend log with 'Selected worker' lines")
    ap.add_argument("--block-tokens", type=int, default=None,
                    help="live: tokens per KV block for the frontend's cached blocks (default: inferred from the price lines, else 64)")
    ap.add_argument("--policy", help="policy yaml for class targets and wait limits (default: the run's own)")
    ap.add_argument("--top", type=int, default=TOP)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    if a.table:
        return table(a.table)
    if not a.run_dir:
        ap.error("RUN_DIR or --table")
    d = a.run_dir.rstrip("/")
    t0 = time.time()
    runs = []
    if os.path.exists(os.path.join(d, "live.jsonl")) or os.path.exists(os.path.join(d, "live.jsonl.gz")):
        runs.append((load_live(d, a.frontend, a.block_tokens), a.out or os.path.join(d, "odd")))
    else:
        arms = [a.arm] if a.arm else sorted(os.path.basename(p)[:-len(".summary.json")] for p in glob.glob(os.path.join(d, "*.summary.json")))
        if not arms:
            arms = sorted(os.path.basename(p)[:-len(".logs")] for p in glob.glob(os.path.join(d, "*.logs")))
        if not arms:
            sys.exit(f"{d}: neither a sim cell (<arm>.jsonl + <arm>.logs/) nor a live run (live.jsonl)")
        for arm in arms:
            if not os.path.exists(os.path.join(d, arm + ".jsonl")):
                continue
            runs.append((load_sim(d, arm), (a.out + "." + arm if a.out and len(arms) > 1 else a.out) or os.path.join(d, arm)))
    for run, prefix in runs:
        if a.policy:
            run.policy_path = a.policy
        hits, ttft = check(run)
        out, worst = summarize(run, hits, a.top)
        out["elapsed_s"] = round(time.time() - t0, 1)
        md = markdown(run, out, worst, ttft)
        open(prefix + ".odd.md", "w").write(md)
        out["worst"] = {r: [{"session": s, "tier": run.tier(s), "score": round(sc, 2), "what": tx} for sc, s, tx, *_ in w] for r, w in worst.items()}
        json.dump(out, open(prefix + ".odd.json", "w"), indent=1)
        if not a.quiet:
            print(prefix + ".odd.md")


if __name__ == "__main__":
    main()
