// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `protect` tier sizes its own seats.

use super::*;

/// the unit policy's checks, no floors. Use with [`warm`].
fn protect_config() -> SessionSchedulerConfig {
    let mut c = m1();
    c.admission.fairness.batch_yield = None;
    for t in c.admission.tenant_tiers.values_mut() {
        t.floor_seats = 0;
        t.kv_reserve = 0.0;
    }
    // The cap's tests grow seated contexts past TOTAL; the idle-seat headroom would end those
    // seats before the cap acts.
    c.admission.sessions.idle_seats = idle_ends_for_heads();
    c
}

/// Seat `n` gold sessions of `isl` tokens, each served to its stopping point; returns how many
/// seated and the first hold reason after that.
async fn fill_gold(
    s: &mut SessionScheduler,
    gate: &dyn DispatchGate,
    n: usize,
    isl: usize,
    next_turn_tokens: Option<u64>,
) -> (usize, Option<crate::admission::HoldReason>) {
    let mut seated = 0;
    for i in 0..n {
        let id = format!("g{i}");
        let c = ctx(&id, "gold", false);
        let r = format!("{id}-1");
        offer(s, &r, &c, isl);
        s.inner()
            .state
            .lock()
            .table
            .update(&id, |x| x.hints.next_turn_tokens = next_turn_tokens);
        s.tick();
        if gate.check(&head(&r, &c)) != (DispatchDecision::go(None)) {
            let state = s.inner().state.lock();
            let sess = state.table.get(&id).unwrap().clone();
            return (seated, state.seat_verdict(&sess, Instant::now()).err());
        }
        gate.dispatched(&head(&r, &c), None);
        first_token(s, &r).await;
        complete(s, &r, isl).await;
        seated += 1;
        tokio::time::advance(Duration::from_secs(11)).await;
    }
    (seated, None)
}

/// Seat up to `n` sessions of `tier` of `isl` tokens (ids `<prefix><i>`), each served once;
/// returns how many seated and the first hold reason.
async fn fill_tier(
    s: &mut SessionScheduler,
    gate: &dyn DispatchGate,
    tier: &str,
    prefix: &str,
    n: usize,
    isl: usize,
) -> (usize, Option<crate::admission::HoldReason>) {
    let mut seated = 0;
    for i in 0..n {
        let id = format!("{prefix}{i}");
        let c = ctx(&id, tier, false);
        let r = format!("{id}-1");
        offer(s, &r, &c, isl);
        s.tick();
        if gate.check(&head(&r, &c)) != (DispatchDecision::go(None)) {
            let state = s.inner().state.lock();
            let sess = state.table.get(&id).unwrap().clone();
            return (seated, state.seat_verdict(&sess, Instant::now()).err());
        }
        gate.dispatched(&head(&r, &c), None);
        first_token(s, &r).await;
        complete(s, &r, isl).await;
        seated += 1;
        tokio::time::advance(Duration::from_secs(11)).await;
    }
    (seated, None)
}

/// KV only (compute checks and the rate rule off), with the protect cap on.
fn kv_cap_config() -> SessionSchedulerConfig {
    let mut c = protect_config();
    let cb = &mut c.admission.checks.compute_budget;
    cb.step_table = None;
    // Idle seats would end for a head held on TOTAL before the cap holds any.
    c.admission.sessions.idle_seats = no_idle_ends();
    c
}

const CAP_POOL: PoolSnapshot = PoolSnapshot {
    hot_hbm_tokens: 100_000,
    total_hbm_tokens: 100_000,
    total_dram_tokens: 100_000,
    decode_workers: 2,
    decode_batch: None,
    decode_active: None,
    used_tokens: None,
};

/// With `kv_aware.shared_pool` and no host tier on the workers (Mooncake), the protect cap
/// sizes its KV seats from the pool, as the KV check does, not from the prefill HBM alone; the
/// seats line shows that budget.
#[tokio::test(start_paused = true)]
async fn the_protect_cap_sizes_kv_seats_from_the_shared_pool() {
    let dir = std::env::temp_dir().join(format!("ss-pool-caps-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut c = kv_cap_config();
    c.admission.checks.kv_aware.shared_pool = shared(600_000);
    let pool = PoolSnapshot {
        total_dram_tokens: 0,
        ..CAP_POOL
    };
    let mut s = scheduler_pool(c, pool).with_log(crate::decision_log::DecisionLog::in_dir(&dir));
    let gate = s.dispatch_gate().unwrap();
    // 150,000 booked: past the HBM (100,000), well inside the pool.
    for (tier, n, isl) in [("gold", 3, 30_000), ("silver", 3, 20_000)] {
        let seated = fill_tier(&mut s, gate.as_ref(), tier, tier, n, isl).await.0;
        assert_eq!(seated, n, "{tier}");
    }
    let state = s.inner().state.lock();
    let total = 0.95 * 600_000.0;
    let gold = state.protect_cap("gold").unwrap();
    let want = total / gold.typical_ctx.unwrap();
    assert!((gold.kv_seats.unwrap() - want).abs() < 1e-6, "{gold:?}");
    drop(state);
    drop(gate);
    drop(s);
    let text = std::fs::read_to_string(dir.join("scheduler.seats.jsonl")).unwrap();
    for line in text.lines() {
        let line: serde_json::Value = serde_json::from_str(line).unwrap();
        assert_eq!(line["total_cap"], 570_000, "{line}");
    }
    assert!(!text.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Cases 0-D shapes: gold fits its KV and compute, so its own cap sits above its demand
/// and never holds a gold session.
#[tokio::test(start_paused = true)]
async fn protect_sizing_is_inert_while_gold_fits() {
    let pool = PoolSnapshot {
        hot_hbm_tokens: 2_000_000,
        total_hbm_tokens: 2_000_000,
        total_dram_tokens: 8_000_000,
        decode_workers: 2,
        decode_batch: None,
        decode_active: None,
        used_tokens: None,
    };
    let mut s = warm(scheduler_pool(protect_config(), pool));
    let gate = s.dispatch_gate().unwrap();
    let (seated, hold) = fill_gold(&mut s, gate.as_ref(), 40, 20_000, None).await;
    assert_eq!((seated, hold), (40, None));
    let state = s.inner().state.lock();
    let cap = state.protect_cap("gold").unwrap();
    assert!(cap.cap.unwrap() > 100.0, "{cap:?}");
    assert_eq!(cap.scale, 1.0);
}

/// Gold alone exceeds TOTAL KV once its sessions grow. The cap sizes on a family's next-turn
/// KV: the root's context plus its hinted next-turn tokens, and its sub-agents'. So gold stops
/// below what the KV fit on today's context alone would seat, sooner with sub-agents, and the
/// held session waits for its wait limit.
#[tokio::test(start_paused = true)]
async fn protect_caps_gold_when_gold_alone_exceeds_kv() {
    // TOTAL is .95 x 200k = 190k. A root has 10k now and expects 30k more: 40k, so 4.75 fit
    // (on 10k contexts 19 would). With a seated 10k sub-agent: 50k, so 3.8 fit.
    for (sub_agent, ctx_tokens, fit) in [(false, 40_000.0, 4), (true, 50_000.0, 3)] {
        let mut c = protect_config();
        c.admission.checks.compute_budget.step_table = None;
        let mut s = warm(scheduler_pool(
            c,
            PoolSnapshot::one_pool(100_000, 200_000, 2),
        ));
        let gate = s.dispatch_gate().unwrap();
        let mut seated = 0;
        let mut hold = None;
        for i in 0..12 {
            let id = format!("g{i}");
            let c = ctx(&id, "gold", false);
            let r = format!("{id}-1");
            offer(&mut s, &r, &c, 10_000);
            s.inner().state.lock().table.update(&id, |x| {
                x.hints.next_turn_tokens = Some(30_000);
            });
            tokio::time::advance(Duration::from_secs(11)).await;
            s.tick();
            if gate.check(&head(&r, &c)) != (DispatchDecision::go(None)) {
                let state = s.inner().state.lock();
                let sess = state.table.get(&id).unwrap().clone();
                hold = state.seat_verdict(&sess, Instant::now()).err();
                break;
            }
            run_turn(&mut s, gate.as_ref(), &r, &c).await;
            if sub_agent {
                let m = sub(&format!("{id}:a"), &id, "gold");
                let mr = format!("{id}:a-1");
                offer(&mut s, &mr, &m, 10_000);
                assert_eq!(gate.check(&head(&mr, &m)), go(), "rides its root's seat");
                run_turn(&mut s, gate.as_ref(), &mr, &m).await;
            }
            seated += 1;
        }
        assert_eq!(seated, fit);
        let Some(crate::admission::HoldReason::ProtectCap { seats, .. }) = hold else {
            panic!("{hold:?}");
        };
        assert_eq!(seats, fit);
        let cap = s.inner().state.lock().protect_cap("gold").unwrap().clone();
        assert!(
            (cap.typical_ctx.unwrap() - ctx_tokens).abs() < 1.0,
            "{cap:?}"
        );
        assert_eq!(cap.compute_seats, None);
    }
}

/// Send an offered turn of 10,000 tokens and finish it.
async fn run_turn(
    s: &mut SessionScheduler,
    gate: &dyn DispatchGate,
    request: &str,
    session: &SessionContext,
) {
    gate.dispatched(&head(request, session), None);
    first_token(s, request).await;
    complete(s, request, 10_000).await;
}

/// Case E: gold alone exceeds compute. Gold is exempt from the live cap and the rate rule,
/// so only its own cap stops it, at the decode batch the
/// ITL allows over its duty.
#[tokio::test(start_paused = true)]
async fn protect_caps_gold_when_gold_alone_exceeds_compute() {
    let pool = PoolSnapshot {
        hot_hbm_tokens: 100_000_000,
        total_hbm_tokens: 100_000_000,
        total_dram_tokens: 0,
        decode_workers: 1,
        decode_batch: None,
        decode_active: None,
        used_tokens: None,
    };
    let mut c = protect_config();
    // A slow decode: 3x the table's step, so about 4 turns fit the .9 x 40 ms ITL.
    let table = c
        .admission
        .checks
        .compute_budget
        .step_table
        .as_mut()
        .unwrap();
    table.decode_s.iter_mut().for_each(|v| *v *= 3.0);
    let mut s = warm(scheduler_pool(c, pool));
    let gate = s.dispatch_gate().unwrap();
    let (seated, hold) = fill_gold(&mut s, gate.as_ref(), 200, 1_000, None).await;
    let cap = s.inner().state.lock().protect_cap("gold").unwrap().clone();
    let compute = cap.compute_seats.unwrap();
    // About 4 turns per decode step fit, over the duty of seats that are mostly idle.
    assert!(compute < 150.0, "{cap:?}");
    assert!(cap.kv_seats.unwrap() > 1000.0);
    // Its seated turns are on time here, so steering may raise the cap up to 2x the size,
    // never further: gold stops well short of its 200 sessions.
    assert!(cap.scale <= crate::fairness::SCALE_MAX);
    assert_eq!(seated as f64, (compute * cap.scale).floor(), "{cap:?}");
    assert!(seated < 200);
    assert!(
        matches!(hold, Some(crate::admission::HoldReason::ProtectCap { .. })),
        "{hold:?}"
    );
}

/// Case E: the decode workers' HOT budget bounds the decode batch too, so with the
/// HBM small the protect cap's compute seats fall below what the ITL alone allows (turns
/// past it waited for KV room at the decode worker).
#[tokio::test(start_paused = true)]
async fn protect_decode_seats_are_bounded_by_the_hot_budget() {
    let mut got = Vec::new();
    for hbm in [100_000_000, 20_000] {
        let pool = PoolSnapshot {
            hot_hbm_tokens: hbm,
            total_hbm_tokens: hbm,
            total_dram_tokens: 100_000_000,
            decode_workers: 1,
            decode_batch: None,
            decode_active: None,
            used_tokens: None,
        };
        let mut s = warm(scheduler_pool(protect_config(), pool));
        let gate = s.dispatch_gate().unwrap();
        fill_gold(&mut s, gate.as_ref(), 120, 1_000, None).await;
        let cap = s.inner().state.lock().protect_cap("gold").unwrap().clone();
        got.push(cap.compute_seats.unwrap());
    }
    let (big, small) = (got[0], got[1]);
    // HOT .9 x 20k holds 18 turns of 1k, far fewer than the ITL allows; same duty in both.
    assert!(small < big / 2.0, "{small} vs {big}");
}

/// Seated gold sessions keep their seats when the cap falls under them: their next turns
/// go, and gold is never rotated out; only new sessions wait.
#[tokio::test(start_paused = true)]
async fn seated_sessions_keep_their_seats_under_the_protect_cap() {
    let pool = PoolSnapshot {
        hot_hbm_tokens: 100_000,
        total_hbm_tokens: 100_000,
        total_dram_tokens: 100_000,
        decode_workers: 2,
        decode_batch: None,
        decode_active: None,
        used_tokens: None,
    };
    let mut c = protect_config();
    c.admission.checks.compute_budget.step_table = None;
    let mut s = warm(scheduler_pool(c, pool));
    let gate = s.dispatch_gate().unwrap();
    let (seated, _) = fill_gold(&mut s, gate.as_ref(), 8, 10_000, None).await;
    assert_eq!(seated, 8);
    // Their contexts grow to 60k: the cap falls to 3 under the 8 seats.
    for i in 0..8 {
        s.inner()
            .state
            .lock()
            .table
            .update(&format!("g{i}"), |x| x.context_tokens = 60_000);
    }
    tokio::time::advance(Duration::from_secs(1900)).await;
    s.tick();
    let cap = s
        .inner()
        .state
        .lock()
        .protect_cap("gold")
        .unwrap()
        .cap
        .unwrap();
    assert!(cap < 8.0, "{cap}");
    // Every seated session's next turn goes; a new one waits.
    for i in 0..8 {
        let id = format!("g{i}");
        let c = ctx(&id, "gold", false);
        let r = format!("{id}-2");
        offer(&mut s, &r, &c, 60_000);
        assert_eq!(
            gate.check(&head(&r, &c)),
            DispatchDecision::go(None),
            "{id}"
        );
    }
    let n = ctx("new", "gold", false);
    offer(&mut s, "new-1", &n, 1_000);
    assert!(matches!(
        gate.check(&head("new-1", &n)),
        DispatchDecision::Hold { until: Some(_) }
    ));
    tokio::time::advance(Duration::from_secs(60)).await;
    s.tick();
    assert_eq!(gold_seats(&s), 8, "no gold seat was taken away");
}

/// Steering reads gold's seated turns only: turns that waited a minute in the lobby and
/// were served at once from their seat are on time there, though late in the offered
/// window; the cap's scale does not move while the pool is busy.
#[tokio::test(start_paused = true)]
async fn the_lobby_wait_does_not_move_the_protect_cap() {
    let pool = PoolSnapshot {
        hot_hbm_tokens: 1_000_000,
        total_hbm_tokens: 1_000_000,
        total_dram_tokens: 1_000_000,
        decode_workers: 2,
        decode_batch: None,
        decode_active: None,
        used_tokens: None,
    };
    let mut c = protect_config();
    c.admission.checks.compute_budget.step_table = None;
    let mut s = warm(scheduler_pool(c, pool));
    let gate = s.dispatch_gate().unwrap();
    // A prefill queue on the only prefill worker: the pool is busy.
    s.inner()
        .state
        .lock()
        .note_backlog(WorkerWithDpRank::new(1, 0), 50_000);
    for i in 0..40 {
        let id = format!("g{i}");
        let c = ctx(&id, "gold", false);
        let r = format!("{id}-1");
        offer(&mut s, &r, &c, 1_000);
        // A minute in the lobby (8 s TTFT): late from the first offer.
        tokio::time::advance(Duration::from_secs(60)).await;
        gate.dispatched(&head(&r, &c), None);
        tokio::time::advance(Duration::from_secs(1)).await;
        first_token(&mut s, &r).await;
        complete(&mut s, &r, 1_000).await;
        s.tick();
    }
    tokio::time::advance(Duration::from_secs(20)).await;
    s.tick();
    let state = s.inner().state.lock();
    let now_s = state.secs(Instant::now());
    let (n, miss, _) = state.steering.seated_lateness("gold", now_s).unwrap();
    assert!(n >= 30 && miss == 0, "seated: {n} judged, {miss} late");
    let offered = state.steering.window("gold", "standard").unwrap();
    let (n_off, miss_off) = offered.count(now_s, 3000.0);
    assert_eq!(
        n_off, miss_off,
        "every offered turn is late from its first offer"
    );
    assert_eq!(state.protect_cap("gold").unwrap().scale, 1.0);
}

/// Late seated turns while busy cut the cap; the same lateness with an idle pool does not.
#[tokio::test(start_paused = true)]
async fn late_seated_turns_cut_the_protect_cap_only_while_busy() {
    for busy in [true, false] {
        let pool = PoolSnapshot {
            hot_hbm_tokens: 1_000_000,
            total_hbm_tokens: 1_000_000,
            total_dram_tokens: 1_000_000,
            decode_workers: 2,
            decode_batch: None,
            decode_active: None,
            used_tokens: None,
        };
        let mut c = protect_config();
        c.admission.checks.compute_budget.step_table = None;
        let mut s = warm(scheduler_pool(c, pool));
        let gate = s.dispatch_gate().unwrap();
        if busy {
            s.inner()
                .state
                .lock()
                .note_backlog(WorkerWithDpRank::new(1, 0), 50_000);
        }
        for i in 0..40 {
            let id = format!("g{i}");
            let c = ctx(&id, "gold", false);
            let r = format!("{id}-1");
            offer(&mut s, &r, &c, 1_000);
            gate.dispatched(&head(&r, &c), None);
            // 20 s from the seat to the first token: late.
            tokio::time::advance(Duration::from_secs(20)).await;
            first_token(&mut s, &r).await;
            complete(&mut s, &r, 1_000).await;
            s.tick();
        }
        tokio::time::advance(Duration::from_secs(20)).await;
        s.tick();
        let scale = s.inner().state.lock().protect_cap("gold").unwrap().scale;
        if busy {
            assert!(scale < 1.0, "busy: {scale}");
        } else {
            assert_eq!(scale, 1.0, "idle");
        }
    }
}

/// Case E: turns in flight filling the HOT budget (the decode HBM) make the pool busy,
/// so late seated turns cut the protect cap with no prefill backlog and the meter idle.
#[tokio::test(start_paused = true)]
async fn late_seated_turns_cut_the_protect_cap_while_hot_is_full() {
    let pool = PoolSnapshot {
        hot_hbm_tokens: 100_000,
        total_hbm_tokens: 100_000,
        total_dram_tokens: 1_000_000,
        decode_workers: 1,
        decode_batch: None,
        decode_active: None,
        used_tokens: None,
    };
    let mut c = protect_config();
    c.admission.checks.compute_budget.step_table = None;
    let mut s = warm(scheduler_pool(c, pool));
    let gate = s.dispatch_gate().unwrap();
    // Three rounds of 29 gold turns of 3,000 tokens in flight together (87k of a 90k HOT
    // budget, over .9 of it), each 20 s to its first token: late.
    for round in 0..3 {
        let ids: Vec<String> = (0..29).map(|i| format!("g{round}-{i}")).collect();
        for id in &ids {
            let c = ctx(id, "gold", false);
            let r = format!("{id}-1");
            offer(&mut s, &r, &c, 3_000);
            gate.dispatched(&head(&r, &c), None);
        }
        tokio::time::advance(Duration::from_secs(20)).await;
        for id in &ids {
            first_token(&mut s, &format!("{id}-1")).await;
        }
        s.tick();
        tokio::time::advance(Duration::from_secs(11)).await;
        s.tick();
        for id in &ids {
            complete(&mut s, &format!("{id}-1"), 3_000).await;
        }
    }
    let state = s.inner().state.lock();
    let cap = state.protect_cap("gold").unwrap();
    assert!(cap.scale < 1.0, "HOT full: cut, scale {}", cap.scale);
}

/// The protect cap's typical context is a family's whole KV, the root's and
/// its seated or waiting members'.
#[test]
fn the_protect_caps_typical_context_counts_the_whole_family() {
    use crate::fairness::{ProtectCap, typical_context};
    use crate::session::SeatState;
    let t0 = Instant::now();
    let mut table = crate::session::SessionTable::new(64);
    let mut root = crate::session::tests::session("p", "gold", t0, 100);
    root.state = SeatState::Seated;
    table.insert(root);
    for (id, ctx) in [("p:a1", 300), ("p:a2", 600)] {
        let mut m = crate::session::tests::session(id, "gold", t0, ctx);
        m.parent = Some("p".into());
        m.up = Some("p".into());
        m.state = SeatState::Seated;
        table.insert(m);
    }
    let mut cap = ProtectCap::default();
    assert_eq!(
        typical_context(&mut cap, &table, "gold", 0.0, 1800.0),
        Some(1_000.0)
    );
}

/// A cold start sizes from the waiting sessions, and the cap never reads zero.
#[test]
fn a_cold_protect_cap_sizes_from_its_waiters_and_is_never_zero() {
    use crate::fairness::{ProtectCap, ProtectIn, protect_step, typical_context};
    let t0 = Instant::now();
    let mut table = crate::session::SessionTable::new(64);
    let mut cap = ProtectCap::default();
    assert_eq!(typical_context(&mut cap, &table, "gold", 0.0, 1800.0), None);
    table.insert(crate::session::tests::session("w", "gold", t0, 30_000));
    let ctx = typical_context(&mut cap, &table, "gold", 0.0, 1800.0);
    assert_eq!(ctx, Some(30_000.0));
    // A context bigger than all KV: the cap is still one seat.
    let input = ProtectIn {
        now_s: 0.0,
        seats: 0,
        waiting: 1,
        kv_seats: Some(0.2),
        compute_seats: None,
        seated: None,
        busy: false,
        floor_seats: 0,
    };
    protect_step(&mut cap, input);
    assert_eq!(cap.cap, Some(1.0));
    protect_step(
        &mut cap,
        ProtectIn {
            floor_seats: 2,
            ..input
        },
    );
    assert_eq!(cap.cap, Some(2.0), "never under the tier's floor");
}

/// A gold waiter at the cap gets no pass when its wait limit expires: it is refused (a plain
/// 429) and not seated.
#[tokio::test(start_paused = true)]
async fn a_capped_gold_waiter_is_refused_at_its_wait_limit_not_seated() {
    let pool = PoolSnapshot {
        hot_hbm_tokens: 100_000,
        total_hbm_tokens: 100_000,
        total_dram_tokens: 200_000,
        decode_workers: 2,
        decode_batch: None,
        decode_active: None,
        used_tokens: None,
    };
    let mut c = protect_config();
    c.admission.checks.compute_budget.step_table = None;
    let mut s = warm(scheduler_pool(c, pool));
    let gate = s.dispatch_gate().unwrap();
    // A busy pool, so the idle rise does not lift the cap meanwhile.
    s.inner()
        .state
        .lock()
        .note_backlog(WorkerWithDpRank::new(1, 0), 50_000);
    // 10k now and 30k expected next: 190k / 40k = 4.75, so four seat, while the KV fit on
    // today's 10k contexts would let the fifth in at its limit.
    let (seated, hold) = fill_gold(&mut s, gate.as_ref(), 6, 10_000, Some(30_000)).await;
    assert_eq!(seated, 4);
    assert!(matches!(
        hold,
        Some(crate::admission::HoldReason::ProtectCap { .. })
    ));
    let w = ctx("g4", "gold", false);
    // Just before and at its 600 s wait limit it is still held, never let go.
    tokio::time::advance(Duration::from_secs(600)).await;
    s.tick();
    assert!(matches!(
        gate.check(&head("g4-1", &w)),
        DispatchDecision::Hold { .. }
    ));
    {
        let state = s.inner().state.lock();
        let g4 = state.table.get("g4").unwrap().clone();
        let inputs_fit = state.seat_inputs_for_test(Instant::now()).kv_fit(&g4);
        assert!(
            inputs_fit.is_ok(),
            "the KV fit alone would seat it: {inputs_fit:?}"
        );
    }
    refuse(&mut s, "g4-1").await;
    assert_eq!(gold_seats(&s), 4);
    let state = s.inner().state.lock();
    assert!(!state.table.get("g4").unwrap().is_seated());
    let r = state.report(Instant::now());
    assert_eq!(r.row("gold", "standard").unwrap().refusals, 1);
}

/// Coordinator rule 2: a seated session's turn is judged from its arrival, so a wait at the
/// gate counts as lateness in the protect signal (only the lobby wait before the seat is
/// left out).
#[tokio::test(start_paused = true)]
async fn a_seated_sessions_gate_wait_moves_the_protect_signal() {
    let mut s = warm(scheduler_pool(
        protect_config(),
        PoolSnapshot {
            hot_hbm_tokens: 1_000_000,
            total_hbm_tokens: 1_000_000,
            total_dram_tokens: 1_000_000,
            decode_workers: 2,
            decode_batch: None,
            decode_active: None,
            used_tokens: None,
        },
    ));
    let gate = s.dispatch_gate().unwrap();
    let (seated, _) = fill_gold(&mut s, gate.as_ref(), 1, 1_000, None).await;
    assert_eq!(seated, 1);
    let g = ctx("g0", "gold", false);
    offer(&mut s, "g0-2", &g, 1_000);
    // 20 s at the gate before dispatch, then served at once.
    tokio::time::advance(Duration::from_secs(20)).await;
    gate.dispatched(&head("g0-2", &g), None);
    first_token(&mut s, "g0-2").await;
    complete(&mut s, "g0-2", 1_000).await;
    tokio::time::advance(Duration::from_secs(10)).await;
    let state = s.inner().state.lock();
    let now_s = state.secs(Instant::now());
    let (n, miss, _) = state.steering.seated_lateness("gold", now_s).unwrap();
    assert_eq!(
        (n, miss),
        (2, 1),
        "the first turn on time, the gate-held one late"
    );
}

/// Gold at its own seat cap cannot use a seat, so its line keeps no silver family from one while
/// there is room. With room under gold's cap the better tier goes first.
#[tokio::test(start_paused = true)]
async fn a_line_at_its_own_cap_holds_no_lower_tier_up() {
    use crate::admission::HoldReason;

    let mut c = kv_cap_config();
    for (tier, floor) in [("gold", 2), ("silver", 1)] {
        c.admission.tenant_tiers.get_mut(tier).unwrap().floor_seats = floor;
    }
    let mut s = warm(scheduler_pool(
        c,
        PoolSnapshot::one_pool(1_000_000, 2_000_000, 2),
    ));
    let gate = s.dispatch_gate().unwrap();
    for (tier, n) in [("gold", 3), ("silver", 1)] {
        let seated = fill_tier(&mut s, gate.as_ref(), tier, tier, n, 1_000).await;
        assert_eq!(seated, (n, None), "{tier}");
    }
    for tier in ["gold", "silver"] {
        let id = format!("{tier}-waits");
        offer(&mut s, &format!("{id}-1"), &ctx(&id, tier, false), 1_000);
    }
    let mut state = s.inner().state.lock();
    let mut verdict = |tier: &str, gold_cap: f64| {
        state.set_protect_cap_for_test("gold", gold_cap);
        let waiter = state.table.get(&format!("{tier}-waits")).unwrap().clone();
        state.seat_verdict(&waiter, Instant::now())
    };
    assert_eq!(
        verdict("gold", 3.0),
        Err(HoldReason::ProtectCap { seats: 3, cap: 3.0 })
    );
    assert_eq!(verdict("silver", 3.0), Ok(()));
    assert_eq!(
        verdict("silver", 4.0),
        Err(HoldReason::BehindEarlier {
            ahead: "gold-waits".into()
        })
    );
}
