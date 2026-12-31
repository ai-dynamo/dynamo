// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The class without a goal gives way (`fairness.batch_yield`).

use super::*;

/// Bronze's best_effort yields to standard. Use with [`warm`].
fn yield_config() -> SessionSchedulerConfig {
    let mut c = kv_only_tables();
    c.admission.fairness.batch_yield = Some(crate::config::BatchYield {
        class: "best_effort".into(),
        watch: vec!["standard".into()],
    });
    c.validate().unwrap();
    c
}

/// While a standard session waits, bronze's best_effort seats on none of its HOT cap if the
/// waiter needs it all; once no standard session waits, bronze seats.
#[tokio::test(start_paused = true)]
async fn bronze_yields_while_standard_waits_and_seats_when_standard_is_idle() {
    let mut s = on_time(warm(scheduler(yield_config(), 1_000)));
    let gate = s.dispatch_gate().unwrap();
    // A silver session too big for the HOT budget (900) waits.
    let w = ctx("w", "silver", false);
    offer(&mut s, "w1", &w, 950);
    tokio::time::advance(Duration::from_secs(1)).await;
    s.tick();
    assert_eq!(s.inner().state.lock().yield_level(), 1.0);
    let b = ctx_class("b", "bronze", "best_effort");
    offer(&mut s, "b1", &b, 10);
    assert!(matches!(
        gate.check(&head("b1", &b)),
        DispatchDecision::Hold { .. }
    ));
    {
        let state = s.inner().state.lock();
        let bs = state.table.get("b").unwrap().clone();
        assert!(matches!(
            state.seat_verdict(&bs, Instant::now()),
            Err(crate::admission::HoldReason::KvBudget { hot_room: 0, .. })
        ));
    }
    // The silver session leaves: nobody of standard waits, bronze seats.
    cancel(&mut s, "w1").await;
    tokio::time::advance(Duration::from_secs(1)).await;
    s.tick();
    assert_eq!(s.inner().state.lock().yield_level(), 0.0);
    assert_eq!(gate.check(&head("b1", &b)), DispatchDecision::go(None));
}

/// A subagent of `parent` in `tier` and policy class `class`.
fn sub_class(session: &str, parent: &str, tier: &str, class: &str) -> SessionContext {
    let mut h = BTreeMap::new();
    h.insert(
        "x-dynamo-meta-tenant-tier".to_owned(),
        vec![tier.to_owned()],
    );
    h.insert(
        "x-dynamo-meta-policy-class".to_owned(),
        vec![class.to_owned()],
    );
    SessionContext::new(session.into(), Some(parent.into()), None, None)
        .with_agent_headers(Arc::new(h))
}

/// Bronze's HOT room is the HOT budget (900) less all booked less standard's waiting
/// next-turn KV, for new seats and for its families' subagents alike. Gold books 500 in
/// flight and a silver turn of 300 waits, the yield level at 0 (no tick): about 100 is left
/// for bronze, 50 once a 50-token bronze seat goes.
#[tokio::test(start_paused = true)]
async fn bronze_room_standard_need_leaves_what_standard_books_and_waits_for() {
    let mut s = warm(scheduler(yield_config(), 1_000));
    let gate = s.dispatch_gate().unwrap();
    // A bronze family seated first, its turn done: its rider comes later.
    let p = ctx_class("p", "bronze", "best_effort");
    offer(&mut s, "p1", &p, 10);
    assert_eq!(gate.check(&head("p1", &p)), go());
    gate.dispatched(&head("p1", &p), None);
    complete(&mut s, "p1", 10).await;
    let g = ctx("g", "gold", false);
    offer(&mut s, "g1", &g, 500);
    assert_eq!(gate.check(&head("g1", &g)), go());
    gate.dispatched(&head("g1", &g), None);
    // Offered, not yet asked: a standard waiter with a request.
    let w = ctx("w", "silver", false);
    offer(&mut s, "w1", &w, 300);
    let small = ctx_class("b", "bronze", "best_effort");
    offer(&mut s, "b1", &small, 50);
    assert_eq!(gate.check(&head("b1", &small)), go());
    gate.dispatched(&head("b1", &small), None);
    let big = ctx_class("c", "bronze", "best_effort");
    offer(&mut s, "c1", &big, 150);
    assert!(
        is_hold(gate.check(&head("c1", &big))),
        "150 is over the room left beside the waiter"
    );
    {
        let state = s.inner().state.lock();
        let cs = state.table.get("c").unwrap().clone();
        match state.seat_verdict(&cs, Instant::now()) {
            Err(crate::admission::HoldReason::KvBudget { hot_room, .. }) => {
                // 900 - 500 (gold) - 50 (b) - 300 (waiter) less p's booking.
                assert!((1..150).contains(&hot_room), "{hot_room}");
            }
            v => panic!("{v:?}"),
        }
    }
}

/// A seated bronze family's subagent takes its root's seated-turn rule. Under standard
/// load (a silver waiter, the yield level at 1) it goes if it fits the HOT budget (900)
/// beside all booked, else waits up to bronze's `seated_turn_hold_s` (120 s) from its
/// arrival and goes anyway. A silver subagent (a promised tier) needs its tier's HOT room.
#[tokio::test(start_paused = true)]
async fn a_seated_bronze_familys_rider_takes_the_seated_turn_rule() {
    let c = yield_config();
    // DRAM so TOTAL never binds: only HOT is under test.
    let mut s = on_time(warm(scheduler_dram(c, 1_000, 4_000)));
    let gate = s.dispatch_gate().unwrap();
    // Seat a bronze and a silver family while nothing else waits.
    let p = ctx_class("p", "bronze", "best_effort");
    offer(&mut s, "p1", &p, 10);
    assert_eq!(gate.check(&head("p1", &p)), go());
    gate.dispatched(&head("p1", &p), None);
    complete(&mut s, "p1", 10).await;
    let q = ctx("q", "silver", false);
    offer(&mut s, "q1", &q, 10);
    assert_eq!(gate.check(&head("q1", &q)), go());
    gate.dispatched(&head("q1", &q), None);
    complete(&mut s, "q1", 10).await;
    // A silver turn too big for the HOT budget waits: the level goes to 1.
    let w = ctx("w", "silver", false);
    offer(&mut s, "w1", &w, 950);
    tokio::time::advance(Duration::from_secs(1)).await;
    s.tick();
    assert_eq!(s.inner().state.lock().yield_level(), 1.0);
    // A small rider: the HOT budget has room.
    let a1 = sub_class("p:a1", "p", "bronze", "best_effort");
    offer(&mut s, "a1", &a1, 20);
    assert_eq!(gate.check(&head("a1", &a1)), go());
    gate.dispatched(&head("a1", &a1), None);
    complete(&mut s, "a1", 30).await;
    // Gold fills the HOT budget (870 of 900 in flight).
    let g = ctx("g", "gold", false);
    offer(&mut s, "g1", &g, 870);
    gate.dispatched(&head("g1", &g), None);
    let a2 = sub_class("p:a2", "p", "bronze", "best_effort");
    offer(&mut s, "a2", &a2, 100);
    assert!(is_hold(gate.check(&head("a2", &a2))), "HOT full");
    tokio::time::advance(Duration::from_secs(60)).await;
    assert!(is_hold(gate.check(&head("a2", &a2))), "within 120 s");
    tokio::time::advance(Duration::from_secs(61)).await;
    assert_eq!(
        gate.check(&head("a2", &a2)),
        go(),
        "past bronze's seated-turn hold"
    );
    // A silver rider over its tier's HOT room waits past 120 s.
    let r = sub("q:a1", "q", "silver");
    offer(&mut s, "r1", &r, 100);
    tokio::time::advance(Duration::from_secs(121)).await;
    assert!(is_hold(gate.check(&head("r1", &r))), "silver rider");
}

/// A silver waiter whose request is gone no longer keeps
/// bronze's KV room. Cancelled, it leaves the lobby (`Cancelled`); refused at its
/// wait limit, it stays in the lobby away, keeping its place for
/// its client's retry, but with no request to admit it is not a waiter ahead of bronze in
/// `kv_check` and does not hold the batch-yield level up (either would zero bronze's
/// HOT room until it went overdue). Its retry counts again.
#[tokio::test(start_paused = true)]
async fn a_silver_waiter_without_a_request_keeps_no_room_from_bronze() {
    for refused in [false, true] {
        let mut s = on_time(warm(scheduler(yield_config(), 1_000)));
        let gate = s.dispatch_gate().unwrap();
        // A silver session too big for the HOT budget (900) waits.
        let w = ctx("w", "silver", false);
        offer(&mut s, "w1", &w, 950);
        tokio::time::advance(Duration::from_secs(1)).await;
        let b = ctx_class("b", "bronze", "best_effort");
        offer(&mut s, "b1", &b, 10);
        let bronze_verdict = |s: &SessionScheduler| {
            let state = s.inner().state.lock();
            let bs = state.table.get("b").unwrap().clone();
            state.seat_verdict(&bs, Instant::now())
        };
        assert!(
            matches!(
                bronze_verdict(&s),
                Err(crate::admission::HoldReason::KvBudget { hot_room: 0, .. })
            ),
            "the waiting silver turn is ahead of bronze"
        );
        if refused {
            tokio::time::advance(Duration::from_secs(600)).await;
            refuse(&mut s, "w1").await;
            let state = s.inner().state.lock();
            let ws = state.table.get("w").unwrap();
            assert!(ws.away && ws.is_waiting(), "a refusal keeps the place");
        } else {
            cancel(&mut s, "w1").await;
            let state = s.inner().state.lock();
            assert_eq!(state.table.get("w").unwrap().state, SeatState::Ended);
        }
        // The batch yield steps back once no standard session waits with a request.
        tokio::time::advance(Duration::from_secs(1)).await;
        s.tick();
        assert_eq!(
            s.inner().state.lock().yield_level(),
            0.0,
            "refused {refused}"
        );
        assert_eq!(bronze_verdict(&s), Ok(()), "refused {refused}");
        assert_eq!(
            gate.check(&head("b1", &b)),
            DispatchDecision::go(None),
            "refused {refused}"
        );
        if refused {
            // The client retries: its turn is a waiter ahead of bronze again.
            offer(&mut s, "w2", &w, 950);
            let state = s.inner().state.lock();
            assert!(!state.table.get("w").unwrap().away);
            assert!(
                state
                    .table
                    .class_loads()
                    .values()
                    .any(|l| l.waiting_tokens >= 950),
                "the retry counts as a waiter ahead again"
            );
        }
    }
}

/// An idle cluster, no standard turn waiting or in flight and
/// too few judged turns to read the guard, holds no yield; bronze seats.
#[tokio::test(start_paused = true)]
async fn an_idle_cluster_holds_no_yield() {
    let c = yield_config();
    let n_min = crate::steering::MIN_JUDGED;
    let mut s = warm(scheduler(c, 1_000_000));
    let gate = s.dispatch_gate().unwrap();
    // A few late turns, fewer than the guard's n_min: thin.
    feed_standard(&s, n_min - 1, 20.0, false);
    tokio::time::advance(Duration::from_secs(10)).await;
    s.tick();
    let thin = s
        .inner()
        .state
        .lock()
        .steering
        .guard_level("standard", false, 0.5);
    assert_eq!(thin, 1.0, "a live standard turn would raise it");
    let b = ctx_class("b", "bronze", "best_effort");
    offer(&mut s, "b1", &b, 10);
    assert_eq!(s.inner().state.lock().yield_level(), 0.0);
    assert_eq!(gate.check(&head("b1", &b)), go());
}

/// A silver turn runs, `judged` standard turns were on time, too few to read a guard, and
/// bronze fits: it seats.
fn seats_bronze_beside_a_live_standard_turn(mut s: SessionScheduler, judged: usize) {
    let gate = s.dispatch_gate().unwrap();
    feed_standard(&s, judged, 20.0, true);
    let v = ctx("v", "silver", false);
    offer(&mut s, "v1", &v, 100);
    assert_eq!(gate.check(&head("v1", &v)), go());
    gate.dispatched(&head("v1", &v), None);
    s.tick();
    let b = ctx_class("b", "bronze", "best_effort");
    offer(&mut s, "b1", &b, 10);
    assert_eq!(gate.check(&head("b1", &b)), go(), "{judged} judged");
}

#[tokio::test(start_paused = true)]
async fn bronze_seats_beside_standard_just_after_the_start() {
    for judged in [0, 5] {
        let s = scheduler(yield_config(), 1_000);
        tokio::time::advance(Duration::from_secs(30)).await;
        seats_bronze_beside_a_live_standard_turn(s, judged);
    }
}

#[tokio::test(start_paused = true)]
async fn bronze_seats_beside_standard_on_a_quiet_cluster() {
    for judged in [0, 5] {
        let s = warm(scheduler(yield_config(), 1_000));
        seats_bronze_beside_a_live_standard_turn(s, judged);
    }
}

/// Standard turns that are late take bronze's room as soon as they show it, from the first
/// seconds after the start and on few turns. One late turn alone does not.
#[tokio::test(start_paused = true)]
async fn bronze_gives_way_to_late_standard_turns_from_the_start() {
    let n_min = crate::steering::MIN_JUDGED;
    for (late, gives_way) in [(1, false), (5, true), (n_min + 10, true)] {
        let mut s = scheduler(yield_config(), 1_000);
        let gate = s.dispatch_gate().unwrap();
        tokio::time::advance(Duration::from_secs(30)).await;
        feed_standard(&s, late, 20.0, false);
        let v = ctx("v", "silver", false);
        offer(&mut s, "v1", &v, 100);
        assert_eq!(gate.check(&head("v1", &v)), go());
        gate.dispatched(&head("v1", &v), None);
        tokio::time::advance(Duration::from_secs(1)).await;
        s.tick();
        let b = ctx_class("b", "bronze", "best_effort");
        offer(&mut s, "b1", &b, 10);
        assert_eq!(
            is_hold(gate.check(&head("b1", &b))),
            gives_way,
            "{late} late"
        );
    }
}

/// Bronze yields while a standard session waits in the lobby with a request, and not while
/// standard only has a turn in flight. The kv_budget hold line carries the level.
#[tokio::test(start_paused = true)]
async fn bronze_yields_while_standard_waits_and_logs_the_level() {
    let dir = std::env::temp_dir().join(format!("ss-giving-way-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut s = warm(scheduler(yield_config(), 1_000))
        .with_log(crate::decision_log::DecisionLog::in_dir(&dir));
    let gate = s.dispatch_gate().unwrap();
    let level = |s: &SessionScheduler| s.inner().state.lock().yield_level();
    // A silver session too big for the HOT budget (900) waits.
    let w = ctx("w", "silver", false);
    offer(&mut s, "w1", &w, 950);
    tokio::time::advance(Duration::from_secs(1)).await;
    s.tick();
    assert_eq!(level(&s), 1.0, "waiting");
    let b = ctx_class("b", "bronze", "best_effort");
    offer(&mut s, "b1", &b, 10);
    assert!(is_hold(gate.check(&head("b1", &b))));
    cancel(&mut s, "w1").await;
    tokio::time::advance(Duration::from_secs(1)).await;
    s.tick();
    assert_eq!(level(&s), 0.0, "nothing live");
    assert_eq!(gate.check(&head("b1", &b)), go());
    // A silver turn in flight, nothing waiting, nothing judged.
    let v = ctx("v", "silver", false);
    offer(&mut s, "v1", &v, 100);
    assert_eq!(gate.check(&head("v1", &v)), go());
    gate.dispatched(&head("v1", &v), None);
    tokio::time::advance(Duration::from_secs(1)).await;
    s.tick();
    assert_eq!(level(&s), 0.0, "in flight");
    finish(&mut s, "v1", 150).await;
    tokio::time::advance(Duration::from_secs(1)).await;
    s.tick();
    assert_eq!(level(&s), 0.0, "finished");
    drop(gate);
    drop(s);
    let holds: Vec<serde_json::Value> = std::fs::read_to_string(dir.join("scheduler.hold.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let bronze = holds
        .iter()
        .find(|l| l["session"] == "b" && l["verdict"] == "kv_budget")
        .expect("bronze held on kv_budget");
    assert_eq!(bronze["yield_scale"], 1.0, "{bronze}");
    // The terms of its room: the yield took its whole cap; silver's 950 is ahead.
    assert_eq!(bronze["hot_terms"]["hot_cap"], 0, "{bronze}");
    assert_eq!(bronze["hot_terms"]["isl_ahead"], 950, "{bronze}");
    assert!(
        holds
            .iter()
            .filter(|l| l["verdict"] != "kv_budget")
            .all(|l| l.get("yield_scale").is_none()),
        "{holds:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Bronze yields while standard is short on enough judged turns in the
/// fast window (n_min, the guard's own minimum), with no turn waiting or in flight; once
/// those turns are older than the fast window the need ends (the window does not grow
/// back toward the slow one). On-time turns are no need.
#[tokio::test(start_paused = true)]
async fn bronze_yields_while_standard_is_short_on_enough_turns() {
    let c = yield_config();
    let n_min = crate::steering::MIN_JUDGED;
    let fast = crate::steering::FAST_WINDOW_S;
    let s = warm(scheduler(c, 1_000_000));
    feed_standard(&s, n_min + 10, 20.0, false);
    tokio::time::advance(Duration::from_secs(10)).await;
    s.tick();
    assert_eq!(s.inner().state.lock().yield_level(), 1.0, "short: yields");
    // The late turns age out of the fast window (still in the slow one).
    tokio::time::advance(Duration::from_secs_f64(fast)).await;
    s.tick();
    assert_eq!(s.inner().state.lock().yield_level(), 0.0, "aged out");
    // Enough on-time turns: healthy, no need.
    feed_standard(&s, n_min + 10, 20.0, true);
    tokio::time::advance(Duration::from_secs(10)).await;
    s.tick();
    assert_eq!(s.inner().state.lock().yield_level(), 0.0, "healthy");
}

/// Bronze gives up only the HOT a waiting standard session needs. HOT budget 900,
/// bronze 400 in flight, a 600-token silver session waits: bronze may keep 900 - 600 = 300
/// of its 400, so the level is 1 - 300 / 400 = .25 and the silver session then fits. Once
/// nobody waits the level is 0 at the next step.
#[tokio::test(start_paused = true)]
async fn the_yield_frees_only_the_kv_a_standard_waiter_needs() {
    let mut s = on_time(warm(scheduler(yield_config(), 1_000)));
    let gate = s.dispatch_gate().unwrap();
    let b = ctx_class("b", "bronze", "best_effort");
    offer(&mut s, "b1", &b, 400);
    gate.dispatched(&head("b1", &b), None);
    let w = ctx("w", "silver", false);
    offer(&mut s, "w1", &w, 600);
    assert!(is_hold(gate.check(&head("w1", &w))));
    tokio::time::advance(Duration::from_secs(1)).await;
    s.tick();
    assert_eq!(s.inner().state.lock().yield_level(), 0.25);
    assert_eq!(gate.check(&head("w1", &w)), go());
    gate.dispatched(&head("w1", &w), None);
    tokio::time::advance(Duration::from_secs(1)).await;
    s.tick();
    assert_eq!(s.inner().state.lock().yield_level(), 0.0, "released");
}

/// A standard waiter that fits beside bronze asks nothing of it, however much of the
/// HOT budget it takes (bronze's room already leaves it); one that does not fit at all
/// takes the level to 1.
#[tokio::test(start_paused = true)]
async fn the_yield_asks_nothing_for_a_waiter_that_fits() {
    let mut s = on_time(warm(scheduler(yield_config(), 1_000)));
    let gate = s.dispatch_gate().unwrap();
    let b = ctx_class("b", "bronze", "best_effort");
    offer(&mut s, "b1", &b, 100);
    gate.dispatched(&head("b1", &b), None);
    // Offered, not yet asked at the gate: in the lobby with a request.
    for (session, tokens, want) in [("w", 100, 0.0), ("u", 800, 0.0), ("v", 950, 1.0)] {
        let w = ctx(session, "silver", false);
        offer(&mut s, session, &w, tokens);
        tokio::time::advance(Duration::from_secs(1)).await;
        s.tick();
        assert_eq!(s.inner().state.lock().yield_level(), want, "{tokens}");
        cancel(&mut s, session).await;
    }
}

/// The guard part follows the guard's burn: nothing judged asks nothing, and
/// on enough judged turns it is `(burn - 1) / YIELD_BURN_BAND`, partial for a class a
/// little over its budget; on-time turns ask nothing.
#[tokio::test(start_paused = true)]
async fn the_yield_follows_the_guards_burn() {
    // Nothing judged, a silver turn in flight: 0.
    let mut s = warm(scheduler(yield_config(), 1_000_000));
    let gate = s.dispatch_gate().unwrap();
    let v = ctx("v", "silver", false);
    offer(&mut s, "v1", &v, 100);
    assert_eq!(gate.check(&head("v1", &v)), go());
    gate.dispatched(&head("v1", &v), None);
    tokio::time::advance(Duration::from_secs(10)).await;
    s.tick();
    assert_eq!(s.inner().state.lock().yield_level(), 0.0, "none judged");
    // 30% of 400 judged turns late against standard's budget of .28: a little over.
    let s = warm(scheduler(yield_config(), 1_000_000));
    feed_standard(&s, 280, 20.0, true);
    feed_standard(&s, 120, 21.0, false);
    tokio::time::advance(Duration::from_secs(10)).await;
    s.tick();
    {
        let state = s.inner().state.lock();
        let level = state.yield_level();
        assert!(level > 0.05 && level < 0.95, "partial: {level}");
        assert_eq!(state.yield_parts, (0.0, level));
    }
    // On time: nothing.
    let s = warm(scheduler(yield_config(), 1_000_000));
    feed_standard(&s, 400, 20.0, true);
    tokio::time::advance(Duration::from_secs(10)).await;
    s.tick();
    assert_eq!(s.inner().state.lock().yield_level(), 0.0, "on time");
}

/// The seats log carries `batch_yield {level, kv, guard}`, and the stats the sum of
/// the level.
#[tokio::test(start_paused = true)]
async fn the_seats_log_carries_the_yield_level() {
    let dir = std::env::temp_dir().join(format!("ss-yield-log-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut s = warm(scheduler(yield_config(), 1_000))
        .with_log(crate::decision_log::DecisionLog::in_dir(&dir));
    let w = ctx("w", "silver", false);
    offer(&mut s, "w1", &w, 950);
    for _ in 0..2 {
        tokio::time::advance(Duration::from_secs(1)).await;
        s.tick();
    }
    let sum = s.stats().batch_yield_level_sum;
    drop(s);
    let text = std::fs::read_to_string(dir.join("scheduler.seats.jsonl")).unwrap();
    let last: serde_json::Value =
        serde_json::from_str(text.lines().last().expect("a seats line")).unwrap();
    assert_eq!(last["batch_yield"]["level"], 1.0, "{last}");
    assert_eq!(last["batch_yield"]["kv"], 1.0, "{last}");
    assert!(sum >= 1.0, "{sum}");
    let _ = std::fs::remove_dir_all(&dir);
}
