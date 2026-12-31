// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The KV a session books, and the pool it is booked on.

use super::*;

/// Every reader of the TOTAL budget has the one figure: the KV check's cap, the protect
/// cap's sizing, and the idle-seat headroom (also the seats log). On Mooncake the
/// workers register no host tier (dram 0): with `shared_pool` the pool is the DRAM side.
/// A host tier registered beside it is not added to it.
#[tokio::test(start_paused = true)]
async fn every_total_reader_has_the_same_budget() {
    // (worker DRAM, shared pool, the room); HBM is 1,000.
    for (dram, pool_tokens, room) in [
        (0, None, 1_000),
        (0, Some(6_000), 6_000),
        (0, Some(400), 1_000),
        (3_000, None, 3_000),
        (3_000, Some(2_000), 2_000),
    ] {
        let mut c = kv_only();
        c.admission.checks.kv_aware.shared_pool = pool_tokens.and_then(shared);
        let want = c.admission.checks.kv_aware.total_headroom * room as f64;
        let pool = PoolSnapshot {
            total_dram_tokens: dram,
            ..parked_pool()
        };
        let s = scheduler_pool(c, pool);
        let state = s.inner().state.lock();
        let case = format!("dram {dram} pool {pool_tokens:?}");
        let check = state.seat_inputs_for_test(Instant::now()).caps().1;
        assert_eq!(check, want as u64, "the KV check, {case}");
        assert_eq!(state.cap_budgets_for_test().1, want, "seat caps, {case}");
        assert_eq!(
            state.caps_total_for_test(),
            want as u64,
            "idle headroom, {case}"
        );
    }
}

/// A request of a silver session whose client says the conversation was compacted.
fn ctx_compacted(session: &str, value: &str) -> SessionContext {
    let c = ctx(session, "silver", false);
    let mut h = c.agent_headers().clone();
    h.insert("x-dynamo-hint-compacted".to_owned(), vec![value.to_owned()]);
    SessionContext::new(session.into(), None, None, None).with_agent_headers(Arc::new(h))
}

/// A session's booking follows its prompt up at once, and down only when the client says it
/// compacted the conversation or the prompt falls below half the booking.
#[tokio::test(start_paused = true)]
async fn a_booking_shrinks_on_a_compaction_hint_or_a_halved_prompt() {
    // (the prompt after a turn of 1000 tokens, its hint, the booking then, why it shrank)
    for (isl, hint, booked, why) in [
        (700, None, 1_000, None),
        (700, Some("true"), 700, Some("hint")),
        (950, Some("1"), 950, Some("hint")),
        (700, Some("false"), 1_000, None),
        (700, Some("soon"), 1_000, None),
        (500, None, 1_000, None),
        (499, None, 499, Some("halved")),
        (1_200, Some("true"), 1_200, None),
    ] {
        let mut s = scheduler(kv_only(), 10_000);
        let gate = s.dispatch_gate().unwrap();
        seat_done(&mut s, gate.as_ref(), "a", "silver", 1_000).await;
        let a = hint.map_or(ctx("a", "silver", false), |v| ctx_compacted("a", v));
        offer(&mut s, "a-2", &a, isl);
        let total = |s: &SessionScheduler| s.inner().state.lock().table.booked().1;
        assert_eq!(total(&s), booked, "{isl} {hint:?}");
        let shrinks = s.stats().booking_shrinks;
        let want = why.map(|w| (w, 1)).into_iter().collect();
        assert_eq!(shrinks, want, "{isl} {hint:?}");
        // The hint speaks of one request; growth afterwards raises the booking.
        gate.dispatched(&head("a-2", &a), None);
        finish(&mut s, "a-2", isl).await;
        offer(&mut s, "a-3", &ctx("a", "silver", false), 1_500);
        assert_eq!(total(&s), 1_500);
    }
}

/// A shrunk booking still covers the session's other open turns, and changes no other
/// member's of the family.
#[tokio::test(start_paused = true)]
async fn a_shrunk_booking_covers_open_turns_and_leaves_the_family_alone() {
    let mut s = scheduler(kv_only(), 10_000);
    let gate = s.dispatch_gate().unwrap();
    seat_done(&mut s, gate.as_ref(), "a", "silver", 1_000).await;
    let m = sub("a:s1", "a", "silver");
    offer(&mut s, "s1", &m, 600);
    gate.dispatched(&head("s1", &m), None);
    let a = ctx("a", "silver", false);
    offer(&mut s, "a-2", &a, 800);
    gate.dispatched(&head("a-2", &a), None);
    offer(&mut s, "a-3", &ctx_compacted("a", "true"), 100);
    let context = |s: &SessionScheduler, id: &str| {
        let state = s.inner().state.lock();
        state.table.get(id).unwrap().context_tokens
    };
    assert_eq!(context(&s, "a"), 800, "a-2 is in flight");
    assert_eq!(context(&s, "a:s1"), 600);
    // The sub-agent's own compaction leaves its parent's booking alone.
    finish(&mut s, "s1", 600).await;
    offer(&mut s, "s2", &m, 200);
    assert_eq!((context(&s, "a"), context(&s, "a:s1")), (800, 200));
}

/// Seats book TOTAL = HBM + DRAM, never HBM alone. A seated-context pool
/// with HBM but no DRAM (no worker registered a host tier; a vLLM KVCR tier behind the
/// Guard memory service publishes none) is raised as an error once it has lasted
/// `NO_DRAM_GRACE_S`: the `kv_no_dram` report flag (a gauge when exported) and one
/// `kv_no_dram_alarms` count per episode.
#[tokio::test(start_paused = true)]
async fn a_seated_context_pool_without_dram_is_raised_loudly() {
    let s = scheduler_pool(kv_only(), PoolSnapshot::one_pool(10_000, 0, 1));
    s.tick();
    assert!(!s.report().kv_no_dram, "not within the grace");
    tokio::time::advance(Duration::from_secs_f64(NO_DRAM_GRACE_S - 1.0)).await;
    s.tick();
    assert!(!s.report().kv_no_dram, "not within the grace");
    assert_eq!(s.stats().kv_no_dram_alarms, 0);
    tokio::time::advance(Duration::from_secs(1)).await;
    s.tick();
    assert!(s.report().kv_no_dram, "raised once the grace is over");
    assert_eq!(s.stats().kv_no_dram_alarms, 1);
    tokio::time::advance(Duration::from_secs(1_200)).await;
    s.tick();
    assert!(s.report().kv_no_dram);
    assert_eq!(s.stats().kv_no_dram_alarms, 1, "one episode, however long");

    // Disagg with KVCR: the decode pool has no host tier, the prefill pool has one.
    let kvcr = PoolSnapshot {
        hot_hbm_tokens: 10_000,
        total_hbm_tokens: 10_000,
        total_dram_tokens: 50_000,
        decode_workers: 1,
        ..PoolSnapshot::default()
    };
    let s = scheduler_pool(kv_only(), kvcr);
    s.tick();
    assert!(!s.report().kv_no_dram);
    assert_eq!(s.stats().kv_no_dram_alarms, 0);

    // No pool yet (no rank registered) is not an error.
    let s = scheduler_pool(kv_only(), PoolSnapshot::default());
    s.tick();
    assert!(!s.report().kv_no_dram);
}

/// A pool whose value the test changes between ticks.
struct SwitchPool(std::sync::Mutex<PoolSnapshot>);

impl crate::inputs::PoolView for SwitchPool {
    fn snapshot(&self) -> PoolSnapshot {
        *self.0.lock().unwrap()
    }
}

/// Workers register HBM and DRAM separately: at startup the first sweep can see the
/// prefill pool's HBM before its DRAM (every sim cell did). HBM alone for less than
/// `NO_DRAM_GRACE_S` is not an error; a worker that loses its host tier later gets the
/// same grace, and is raised once it lasts.
#[tokio::test(start_paused = true)]
async fn dram_registering_after_hbm_is_not_raised() {
    let hbm_only = PoolSnapshot::one_pool(10_000, 0, 1);
    let both = PoolSnapshot::one_pool(10_000, 50_000, 1);
    let pool = Arc::new(SwitchPool(std::sync::Mutex::new(hbm_only)));
    let inputs = Inputs {
        identity: Arc::new(test_identity()),
        hints: Arc::new(HeaderHints),
        pool: pool.clone(),
        decode: Arc::default(),
        forward_passes: None,
        clock: Clock::tokio(),
        block_size: 16,
    };
    let s = SessionScheduler::new(kv_only(), inputs);
    for _ in 0..30 {
        s.tick();
        tokio::time::advance(Duration::from_secs(1)).await;
    }
    *pool.0.lock().unwrap() = both;
    s.tick();
    tokio::time::advance(Duration::from_secs(3_600)).await;
    s.tick();
    assert!(!s.report().kv_no_dram);
    assert_eq!(
        s.stats().kv_no_dram_alarms,
        0,
        "a startup ordering is no alarm"
    );

    // A worker drops its host tier later: the episode gets its own grace, then is raised.
    *pool.0.lock().unwrap() = hbm_only;
    s.tick();
    tokio::time::advance(Duration::from_secs(30)).await;
    s.tick();
    assert_eq!(s.stats().kv_no_dram_alarms, 0);
    tokio::time::advance(Duration::from_secs_f64(NO_DRAM_GRACE_S)).await;
    s.tick();
    assert!(s.report().kv_no_dram);
    assert_eq!(s.stats().kv_no_dram_alarms, 1);
}

/// Seats book on the plugin's projection; the drift check compares it
/// with the engines' reported KV use and alarms past 20% of the pool,
/// once per excursion. It never changes a verdict.
#[tokio::test(start_paused = true)]
async fn the_drift_check_alarms_when_engine_use_and_booking_part() {
    let pool = PoolSnapshot {
        hot_hbm_tokens: 2_000,
        total_hbm_tokens: 2_000,
        total_dram_tokens: 0,
        decode_workers: 1,
        decode_batch: None,
        decode_active: None,
        used_tokens: Some(1_000),
    };
    let mut s = scheduler_pool(kv_only(), pool);
    s.tick();
    let d = s.report().kv_drift.unwrap();
    assert_eq!((d.engine_used, d.booked), (1_000, 0));
    assert!(d.alarm && (d.drift - 0.5).abs() < 1e-9, "{d:?}");
    s.tick();
    assert_eq!(s.stats().kv_drift_alarms, 1, "one alarm per excursion");
    // The engines' 1000 tokens do not hold a session the booking has room for.
    let a = ctx("a", "silver", false);
    let gate = s.dispatch_gate().unwrap();
    offer(&mut s, "a1", &a, 900);
    assert_eq!(gate.check(&head("a1", &a)), DispatchDecision::go(None));
    gate.dispatched(&head("a1", &a), None);
    s.tick();
    let d = s.report().kv_drift.unwrap();
    assert_eq!(d.booked, 900);
    assert!(!d.alarm, "back within the threshold: {d:?}");
    assert_eq!(s.stats().kv_drift_alarms, 1);
}

/// With a shared pool the seats book context the engines do not hold, so there is nothing
/// alike to compare: no drift, no alarm, however far apart the two figures are.
#[tokio::test(start_paused = true)]
async fn a_shared_pool_has_no_drift_check() {
    for (pool_tokens, checked) in [(None, true), (Some(6_000), false)] {
        let mut c = kv_only();
        c.admission.checks.kv_aware.shared_pool = pool_tokens.and_then(shared);
        let pool = PoolSnapshot {
            used_tokens: Some(1_000),
            ..PoolSnapshot::one_pool(2_000, 0, 1)
        };
        let s = scheduler_pool(c, pool);
        s.tick();
        assert_eq!(s.report().kv_drift.is_some(), checked, "{pool_tokens:?}");
        assert_eq!(
            s.stats().kv_drift_alarms,
            u64::from(checked),
            "{pool_tokens:?}"
        );
    }
}

/// A2 hysteresis: once raised, the alarm holds until the drift is under 80% of the threshold.
#[tokio::test(start_paused = true)]
async fn the_drift_alarm_clears_only_well_under_the_threshold() {
    let pool = |used| PoolSnapshot {
        hot_hbm_tokens: 10_000,
        total_hbm_tokens: 10_000,
        total_dram_tokens: 0,
        decode_workers: 1,
        decode_batch: None,
        decode_active: None,
        used_tokens: Some(used),
    };
    // 1800 of 10000 booked against 0 reported: 18%, under the 20% alarm but over 16%.
    let mut s = scheduler_pool(kv_only(), pool(0));
    let a = ctx("a", "silver", false);
    let gate = s.dispatch_gate().unwrap();
    offer(&mut s, "a1", &a, 1_800);
    gate.dispatched(&head("a1", &a), None);
    s.tick();
    assert!(!s.report().kv_drift.unwrap().alarm, "not raised at 18%");
    // With b's 700 more: 25%, raised.
    let mut s = scheduler_pool(kv_only(), pool(0));
    let gate = s.dispatch_gate().unwrap();
    let b = ctx("b", "silver", true);
    offer(&mut s, "a1", &a, 1_800);
    gate.dispatched(&head("a1", &a), None);
    offer(&mut s, "b1", &b, 700);
    gate.dispatched(&head("b1", &b), None);
    s.tick();
    assert!(s.report().kv_drift.unwrap().drift < -0.2);
    assert_eq!(s.stats().kv_drift_alarms, 1);
    // b ends: 18% again, still raised.
    complete(&mut s, "b1", 700).await;
    s.tick();
    let d = s.report().kv_drift.unwrap();
    assert_eq!(d.booked, 1_800);
    assert!(d.alarm, "held between 16% and 20%: {d:?}");
}
