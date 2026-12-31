// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The decision logs and the fire counters.

use super::*;
use dynamo_kv_router::plugins::testing::with_clock;

/// A run driven only by a hand-moved clock, as offline replay drives the context clock:
/// tokio's clock is not paused and plays no part. Returns the hold log and the gold seats
/// left after the idle end.
fn fake_clock_run(dir: &std::path::Path) -> (String, u64) {
    use dynamo_admission::host::ClassifyRequestHostExt;

    let (clock, hand) = Clock::manual();
    let context = with_clock(RequestClassifierContext::new(16, Vec::new), move || {
        clock.now()
    });
    let mut c = kv_only();
    c.admission.sessions.idle_end_s = 60.0;
    let inputs = Inputs {
        identity: Arc::new(test_identity()),
        hints: Arc::new(HeaderHints),
        pool: Arc::new(FixedPool(PoolSnapshot {
            hot_hbm_tokens: 1_000,
            total_hbm_tokens: 1_000,
            total_dram_tokens: 0,
            decode_workers: 1,
            decode_batch: None,
            decode_active: None,
            used_tokens: None,
        })),
        decode: Arc::default(),
        forward_passes: None,
        clock: Clock::from_context(&context),
        block_size: 16,
    };
    let mut s =
        SessionScheduler::new(c, inputs).with_log(crate::decision_log::DecisionLog::in_dir(dir));
    let gate = s.dispatch_gate().unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let send = |s: &mut SessionScheduler, id: &str, session: &SessionContext, isl| {
        let r = ClassifyRequest::with_timing(isl, 0, hand.now())
            .with_request_id(id)
            .with_session_context(session.clone());
        classify(s, r).unwrap()
    };
    let at = |id: &'static str, session: &'static SessionContext| {
        DispatchHead::new(Some(id), Some(session), 1, None, "standard", hand.now())
    };
    let a: &'static SessionContext = Box::leak(Box::new(ctx("a", "gold", false)));
    let b: &'static SessionContext = Box::leak(Box::new(ctx("b", "gold", false)));
    send(&mut s, "a1", a, 600);
    gate.dispatched(&at("a1", a), None);
    hand.advance(Duration::from_secs(10));
    let rb = send(&mut s, "b1", b, 600);
    assert_eq!(
        rb.due_at(),
        Some(hand.now() + Duration::from_secs(600)),
        "the due time is on the context clock"
    );
    assert!(matches!(
        gate.check(&at("b1", b)),
        DispatchDecision::Hold { .. }
    ));
    hand.advance(Duration::from_secs(20));
    rt.block_on(s.on_event(ClassifyEvent::Completed {
        request_id: "a1".into(),
        worker: WorkerWithDpRank::new(1, 0),
        context_tokens: Some(650),
        finish_reason: None,
        at: hand.now(),
    }));
    // a sits idle; 61 s of context time later the tick ends it and frees b's seat.
    hand.advance(Duration::from_secs(61));
    s.tick();
    let gold_seats = s.inner().state.lock().table.tier_load("gold").seats;
    assert_eq!(gate.check(&at("b1", b)), DispatchDecision::go(None));
    gate.dispatched(&at("b1", b), None);
    drop(gate);
    drop(s);
    let log = std::fs::read_to_string(dir.join("scheduler.hold.jsonl")).unwrap();
    (log, gold_seats)
}

#[test]
fn a_fake_clock_drives_due_times_idle_end_and_log_time_and_runs_repeat() {
    let base = std::env::temp_dir().join(format!("ss-clock-{}", std::process::id()));
    let (one, two) = (base.join("one"), base.join("two"));
    for d in [&one, &two] {
        let _ = std::fs::remove_dir_all(d);
        std::fs::create_dir_all(d).unwrap();
    }
    let (log, seats) = fake_clock_run(&one);
    assert_eq!(seats, 0, "the idle end ran on context time");
    let t: Vec<f64> = log
        .lines()
        .map(|l| {
            let i = l.find("\"t\":").unwrap() + 4;
            l[i..].split([',', '}']).next().unwrap().parse().unwrap()
        })
        .collect();
    assert_eq!(t.first(), Some(&10.0), "b's hold, logged at simulated 10 s");
    assert_eq!(t.last(), Some(&91.0), "b's admit, logged at simulated 91 s");
    let (again, _) = fake_clock_run(&two);
    assert_eq!(log, again, "the same input gives the same decisions");
    let _ = std::fs::remove_dir_all(&base);
}

/// A `behind_earlier` hold line names the head the session waits behind now. Gold
/// `a` seats; `b` and then `x` do not fit; `c` fits but waits behind `b`. `b`'s client
/// leaves: `c` still waits, now behind `x`, and its hold log says so in a new line,
/// not `b`, which has gone. With the hold log off nothing changes.
#[test]
fn a_hold_line_follows_the_head_when_the_first_head_leaves() {
    use dynamo_admission::host::ClassifyRequestHostExt;
    use serde_json::Value;

    let dir = std::env::temp_dir().join(format!("ss-hold-log-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (clock, hand) = Clock::manual();
    let context = with_clock(RequestClassifierContext::new(16, Vec::new), move || {
        clock.now()
    });
    let mut c = kv_only();
    c.admission.sessions.idle_end_s = 600.0;
    c.admission.fairness.within_tier.remove("gold");
    let inputs = Inputs {
        identity: Arc::new(test_identity()),
        hints: Arc::new(HeaderHints),
        pool: Arc::new(FixedPool(PoolSnapshot {
            hot_hbm_tokens: 1_000,
            total_hbm_tokens: 1_000,
            total_dram_tokens: 0,
            decode_workers: 1,
            decode_batch: None,
            decode_active: None,
            used_tokens: None,
        })),
        decode: Arc::default(),
        forward_passes: None,
        clock: Clock::from_context(&context),
        block_size: 16,
    };
    let mut s =
        SessionScheduler::new(c, inputs).with_log(crate::decision_log::DecisionLog::in_dir(&dir));
    let gate = s.dispatch_gate().unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    let send = |s: &mut SessionScheduler, id: &str, session: &SessionContext, isl| {
        let r = ClassifyRequest::with_timing(isl, 0, hand.now())
            .with_request_id(id)
            .with_session_context(session.clone());
        classify(s, r).unwrap()
    };
    let at = |id: &'static str, session: &'static SessionContext| {
        DispatchHead::new(Some(id), Some(session), 1, None, "standard", hand.now())
    };
    let held = |d: DispatchDecision| matches!(d, DispatchDecision::Hold { .. });
    let a: &'static SessionContext = Box::leak(Box::new(ctx("a", "gold", false)));
    let b: &'static SessionContext = Box::leak(Box::new(ctx("b", "gold", false)));
    let x: &'static SessionContext = Box::leak(Box::new(ctx("x", "gold", false)));
    let cc: &'static SessionContext = Box::leak(Box::new(ctx("c", "gold", false)));
    send(&mut s, "a1", a, 600);
    assert_eq!(gate.check(&at("a1", a)), DispatchDecision::go(None));
    gate.dispatched(&at("a1", a), None);
    for (id, session) in [("b1", b), ("x1", x), ("c1", cc)] {
        hand.advance(Duration::from_secs(1));
        send(&mut s, id, session, if id == "c1" { 100 } else { 600 });
        assert!(held(gate.check(&at(id, session))), "{id}");
    }
    hand.advance(Duration::from_secs(1));
    rt.block_on(cancel(&mut s, "b1"));
    assert!(held(gate.check(&at("x1", x))));
    for _ in 0..2 {
        hand.advance(Duration::from_secs(1));
        assert!(held(gate.check(&at("c1", cc))));
    }
    drop(gate);
    drop(s);
    let aheads: Vec<String> = std::fs::read_to_string(dir.join("scheduler.hold.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .filter(|l| l["session"] == "c" && l["verdict"] == "behind_earlier")
        .map(|l| l["ahead"]["session"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(aheads, ["b", "x"], "one line per head, none repeated");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The decision logs and the fire counters, on a hand-moved clock: gold
/// `a` seats; `b` does not fit (kv_budget); `c` fits but waits behind `b` (its hold line
/// names `b` and `b`'s own kv_budget hold); `a` ends idle and both seat. `c`'s id holds a
/// quote and a control character: every line must still be JSON.
#[test]
fn the_decision_logs_and_fire_counters_follow_a_hold_behind_a_kv_blocked_head() {
    use dynamo_admission::host::ClassifyRequestHostExt;
    use serde_json::Value;

    let dir = std::env::temp_dir().join(format!("ss-obs-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (clock, hand) = Clock::manual();
    let context = with_clock(RequestClassifierContext::new(16, Vec::new), move || {
        clock.now()
    });
    let mut c = kv_only();
    c.admission.sessions.idle_end_s = 60.0;
    // No protect cap on gold: the holds here are the KV fit and the order.
    c.admission.fairness.within_tier.remove("gold");
    let inputs = Inputs {
        identity: Arc::new(test_identity()),
        hints: Arc::new(HeaderHints),
        pool: Arc::new(FixedPool(PoolSnapshot {
            hot_hbm_tokens: 1_000,
            total_hbm_tokens: 1_000,
            total_dram_tokens: 0,
            decode_workers: 1,
            decode_batch: None,
            decode_active: None,
            used_tokens: None,
        })),
        decode: Arc::default(),
        forward_passes: None,
        clock: Clock::from_context(&context),
        block_size: 16,
    };
    let mut s =
        SessionScheduler::new(c, inputs).with_log(crate::decision_log::DecisionLog::in_dir(&dir));
    let gate = s.dispatch_gate().unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let send = |s: &mut SessionScheduler, id: &str, session: &SessionContext, isl| {
        let r = ClassifyRequest::with_timing(isl, 0, hand.now())
            .with_request_id(id)
            .with_session_context(session.clone());
        classify(s, r).unwrap()
    };
    let at = |id: &'static str, session: &'static SessionContext| {
        DispatchHead::new(Some(id), Some(session), 1, None, "standard", hand.now())
    };
    let odd = "c\"\u{1b}";
    let a: &'static SessionContext = Box::leak(Box::new(ctx("a", "gold", false)));
    let b: &'static SessionContext = Box::leak(Box::new(ctx("b", "gold", false)));
    let cc: &'static SessionContext = Box::leak(Box::new(ctx(odd, "gold", false)));
    send(&mut s, "a1", a, 600);
    assert_eq!(gate.check(&at("a1", a)), DispatchDecision::go(None));
    gate.dispatched(&at("a1", a), None);
    hand.advance(Duration::from_secs(10));
    send(&mut s, "b1", b, 600);
    assert!(matches!(
        gate.check(&at("b1", b)),
        DispatchDecision::Hold { .. }
    ));
    assert!(matches!(
        gate.check(&at("b1", b)),
        DispatchDecision::Hold { .. }
    ));
    send(&mut s, "c1", cc, 100);
    assert!(matches!(
        gate.check(&at("c1", cc)),
        DispatchDecision::Hold { .. }
    ));
    hand.advance(Duration::from_secs(20));
    rt.block_on(s.on_event(ClassifyEvent::Completed {
        request_id: "a1".into(),
        worker: WorkerWithDpRank::new(1, 0),
        context_tokens: Some(650),
        finish_reason: None,
        at: hand.now(),
    }));
    hand.advance(Duration::from_secs(61));
    s.tick();
    for (id, session) in [("b1", b), ("c1", cc)] {
        assert_eq!(
            gate.check(&at(id, session)),
            DispatchDecision::go(None),
            "{id}"
        );
        gate.dispatched(&at(id, session), None);
    }
    hand.advance(Duration::from_secs(1));
    s.tick();

    // L4: the counters, and the knob list with every configured knob.
    let stats = s.stats();
    assert_eq!(stats.holds["kv_budget"].held, 1, "one new hold, two checks");
    assert_eq!(stats.holds["kv_budget"].checks, 2);
    assert_eq!(stats.holds["kv_budget"].by_tier["gold"], 1);
    assert_eq!(stats.holds["behind_earlier"].held, 1);
    assert_eq!((stats.seated, stats.idle_ends, stats.expired), (3, 1, 0));
    let knobs = s.knobs();
    let kv = knobs.iter().find(|k| k.knob == "checks.kv_aware").unwrap();
    assert!(kv.configured);
    assert_eq!(kv.fired, 1);
    let idle = knobs
        .iter()
        .find(|k| k.knob == "sessions.idle_end_s")
        .unwrap();
    assert_eq!((idle.configured, idle.fired), (true, 1));
    drop(gate);
    drop(s);

    let read = |name: &str| -> Vec<Value> {
        std::fs::read_to_string(dir.join(name))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("{name}: {e}: {l}")))
            .collect()
    };
    // L5 and L7: c's hold names b, b's state and b's own hold; c's id round-trips.
    let holds = read("scheduler.hold.jsonl");
    let behind = holds
        .iter()
        .find(|l| l["verdict"] == "behind_earlier")
        .expect("c's hold line");
    assert_eq!(behind["session"], odd);
    assert_eq!(behind["ahead"]["session"], "b");
    assert_eq!(behind["ahead"]["state"], "lobby");
    assert_eq!(behind["ahead"]["verdict"], "kv_budget");
    assert!(
        behind["ahead"]["detail"]
            .as_str()
            .unwrap()
            .starts_with("KvBudget")
    );
    assert_eq!(behind["ahead"]["away"], false);
    // L2: every seat and unseat, an admit with no hold before it included.
    let seat: Vec<(String, String, String)> = read("scheduler.seat.jsonl")
        .iter()
        .map(|l| {
            let f = |k: &str| l[k].as_str().unwrap().to_owned();
            (f("event"), f("session"), f("why"))
        })
        .collect();
    let e = |ev: &str, id: &str, why: &str| (ev.to_owned(), id.to_owned(), why.to_owned());
    assert_eq!(
        seat,
        [
            e("seat", "a", "admit"),
            e("unseat", "a", "idle_end"),
            e("seat", "b", "admit"),
            e("seat", odd, "admit"),
        ]
    );
    // L1 and L6: one line a sweep; the last after both seated.
    let seats = read("scheduler.seats.jsonl");
    assert!(seats.len() >= 2);
    let last = seats.last().unwrap();
    assert!(last["prefill_rho"].is_number());
    assert!(last["prefill_backlog_tokens"].is_number());
    let gold = &last["tiers"]["gold"];
    assert_eq!(
        (gold["seated"].as_u64(), gold["waiting"].as_u64()),
        (Some(2), Some(0))
    );
    assert!(gold["floor"].is_number());
    // Gold is not a protect tier here: no protect field (see
    // `the_seats_line_carries_a_protect_tiers_cap`).
    assert!(gold.get("protect").is_none());
    // L4: the periodic line and the final one at drop.
    let stats_lines = read("scheduler.stats.jsonl");
    let fin = stats_lines.last().unwrap();
    assert_eq!(fin["final"], true);
    assert_eq!(fin["t"].as_f64(), Some(92.0));
    assert!(
        fin["knobs"]
            .as_array()
            .unwrap()
            .iter()
            .any(|k| k["knob"] == "checks.kv_aware" && k["fired"] == 1)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A pass's optional FPM detail becomes one `kind: fpm` forecast audit line
/// (engine end time, KV-load waits, per-request tokens) and changes no decision.
#[tokio::test(start_paused = true)]
async fn pass_detail_writes_an_fpm_audit_line() {
    use serde_json::Value;
    let dir = std::env::temp_dir().join(format!("ss-fpm-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let s = scheduler(kv_only(), 100_000)
        .with_log(crate::decision_log::DecisionLog::in_dir_with_forecast(&dir));
    let before = s.stats();
    let detail = RequestDetail {
        prefills: vec![PrefillProgress {
            request_id: "r2".into(),
            tokens: 512,
            computed_before: 1024,
        }],
        kv_loads: vec![KvLoad {
            request_id: "r1".into(),
            tokens: 4096,
            start_time: 10.0,
            finish_time: None,
        }],
        end_time: 10.25,
    };
    let worker = WorkerWithDpRank::new(3, 0);
    s.inner
        .state
        .lock()
        .on_pass_detail(worker, &detail, Instant::now());
    assert_eq!(s.stats(), before);
    drop(s);
    let text = std::fs::read_to_string(dir.join("scheduler.forecast.jsonl")).unwrap();
    let line: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
    assert_eq!(line["kind"], "fpm");
    assert_eq!(line["w"], 3);
    assert_eq!(line["end"], 10.25);
    assert_eq!(
        line["loads"][0],
        serde_json::json!(["r1", 4096, 10.0, null])
    );
    assert_eq!(line["req"][0], serde_json::json!(["r2", 512, 1024]));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The seats line carries a protect tier's own cap at its last step; other tiers none.
#[tokio::test(start_paused = true)]
async fn the_seats_line_carries_a_protect_tiers_cap() {
    use serde_json::Value;
    let dir = std::env::temp_dir().join(format!("ss-protect-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut s =
        scheduler(kv_only(), 100_000).with_log(crate::decision_log::DecisionLog::in_dir(&dir));
    let gate = s.dispatch_gate().unwrap();
    seat_done(&mut s, gate.as_ref(), "g", "gold", 1_000).await;
    for _ in 0..3 {
        tokio::time::advance(Duration::from_secs(30)).await;
        s.tick();
    }
    drop(gate);
    drop(s);
    let text = std::fs::read_to_string(dir.join("scheduler.seats.jsonl")).unwrap();
    let last: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
    let p = &last["tiers"]["gold"]["protect"];
    assert!(p["cap"].is_number(), "{p}");
    assert!(
        p["scale"].is_number() && p["typical_ctx"].is_number(),
        "{p}"
    );
    assert!(p["busy"].is_boolean() && p["step"].is_string(), "{p}");
    assert!(last["tiers"]["silver"].get("protect").is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Live, a frontend stopped by a signal may never drop the scheduler: every sweep puts its
/// lines on disk while the scheduler lives, far below the 16-line buffer flush.
#[tokio::test(start_paused = true)]
async fn a_sweep_puts_its_log_lines_on_disk_while_the_scheduler_lives() {
    let dir = std::env::temp_dir().join(format!("ss-sweep-flush-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut s =
        scheduler(kv_only(), 100_000).with_log(crate::decision_log::DecisionLog::in_dir(&dir));
    let gate = s.dispatch_gate().unwrap();
    seat_done(&mut s, gate.as_ref(), "g", "gold", 1_000).await;
    tokio::time::advance(Duration::from_secs(30)).await;
    s.tick();
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap_or_default();
    let seats = read("scheduler.seats.jsonl").lines().count();
    assert!(
        (1..16).contains(&seats),
        "the sweep's seats lines are on disk before 16 and before drop: {seats}"
    );
    assert_eq!(
        read("scheduler.seat.jsonl").lines().count(),
        1,
        "the seat line is on disk too"
    );
    drop(gate);
    drop(s);
    let _ = std::fs::remove_dir_all(&dir);
}
