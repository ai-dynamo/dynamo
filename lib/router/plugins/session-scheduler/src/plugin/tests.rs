// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The scheduler through the router's own interface: classify, gate, events and ticks.
//! Shared builders here; one file per subject.

mod booking;
mod families;
mod gate;
mod giving_way;
mod hints;
mod identity;
mod idle;
mod logs;
mod prices;
mod protect;
mod report;
mod rotation;
mod rotation_gate;
mod taking_turns;
mod turn_table;
mod wiring;

use super::*;
use crate::classify::{session_id, session_key};
use crate::config::IdleSeats;
use crate::config::tests::{m1, m1_parameters_yaml};
use crate::inputs::{FixedPool, HeaderHints, HeaderIdentity, PoolSnapshot};
use crate::scheduler::NO_DRAM_GRACE_S;
use crate::session::SeatState;
use dynamo_kv_router::plugins::testing::{classify, classify_request};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// The tests' sessions carry their tier as an agent header (see [`ctx`]), and a tenant where the
/// test is about tenants. Without one the scheduler knows a session by its bare id.
pub(crate) fn test_identity() -> HeaderIdentity {
    HeaderIdentity {
        tenant_header: "x-dynamo-meta-tenant".to_owned(),
        tier_header: "x-dynamo-meta-tenant-tier".to_owned(),
        class_header: "x-dynamo-meta-policy-class".to_owned(),
    }
}

pub(crate) fn kv_only() -> SessionSchedulerConfig {
    let mut c = m1();
    c.admission.checks.compute_budget.step_table = None;
    for t in c.admission.tenant_tiers.values_mut() {
        t.kv_reserve = 0.0;
        t.floor_seats = 0;
    }
    // An idle seat would end for a head held on TOTAL before any rotation or parking.
    c.admission.sessions.idle_seats = no_idle_ends();
    c
}

/// Idle seats never end.
pub(crate) fn no_idle_ends() -> IdleSeats {
    IdleSeats {
        min_idle_s: f64::INFINITY,
        any_tier_after_s: f64::INFINITY,
        headroom_high: f64::INFINITY,
        headroom_low: f64::INFINITY,
    }
}

/// Idle seats end between these two shares of the TOTAL budget.
pub(crate) fn idle_headroom(high: f64, low: f64) -> IdleSeats {
    IdleSeats {
        headroom_high: high,
        headroom_low: low,
        ..IdleSeats::default()
    }
}

/// Idle seats end only for a head held on TOTAL, not to keep headroom.
pub(crate) fn idle_ends_for_heads() -> IdleSeats {
    IdleSeats {
        headroom_high: f64::INFINITY,
        ..IdleSeats::default()
    }
}

/// `kv_only` with the unit policy's step table, so the forecast and its checks run.
pub(crate) fn kv_only_tables() -> SessionSchedulerConfig {
    let mut c = kv_only();
    c.admission.checks.compute_budget.step_table = m1().admission.checks.compute_budget.step_table;
    c
}

pub(crate) fn scheduler(config: SessionSchedulerConfig, hbm: u64) -> SessionScheduler {
    scheduler_dram(config, hbm, 0)
}

/// `scheduler` with `dram` tokens of host KV beyond its copy of HBM: TOTAL is `hbm + dram`.
pub(crate) fn scheduler_dram(
    config: SessionSchedulerConfig,
    hbm: u64,
    dram: u64,
) -> SessionScheduler {
    scheduler_identity(config, hbm, dram, Arc::new(test_identity()))
}

/// `scheduler_dram` with another identity.
pub(crate) fn scheduler_identity(
    config: SessionSchedulerConfig,
    hbm: u64,
    dram: u64,
    identity: Arc<dyn Identity>,
) -> SessionScheduler {
    let inputs = Inputs {
        identity,
        hints: Arc::new(HeaderHints),
        pool: Arc::new(FixedPool(PoolSnapshot {
            hot_hbm_tokens: hbm,
            total_hbm_tokens: hbm,
            total_dram_tokens: if dram > 0 { hbm + dram } else { 0 },
            decode_workers: 1,
            decode_batch: None,
            decode_active: None,
            used_tokens: None,
        })),
        decode: Arc::default(),
        forward_passes: None,
        clock: Clock::tokio(),
        block_size: 16,
    };
    SessionScheduler::new(config, inputs)
}

pub(crate) fn ctx(session: &str, tier: &str, last: bool) -> SessionContext {
    let mut h = BTreeMap::new();
    h.insert(
        "x-dynamo-meta-tenant-tier".to_owned(),
        vec![tier.to_owned()],
    );
    SessionContext::new(session.into(), None, last.then_some(true), None)
        .with_agent_headers(Arc::new(h))
}

/// `ctx` of a request that names its turn.
pub(crate) fn ctx_turn(session: &str, tier: &str, turn: &str) -> SessionContext {
    let session = ctx(session, tier, false);
    let mut h = session.agent_headers().clone();
    h.insert(TURN_ID_HEADER.to_owned(), vec![turn.to_owned()]);
    session.with_agent_headers(Arc::new(h))
}

pub(crate) fn offer(
    s: &mut SessionScheduler,
    request: &str,
    session: &SessionContext,
    tokens: usize,
) -> ClassifyRequest {
    classify(
        s,
        classify_request(tokens, Some(request), Some(session.clone()), None),
    )
    .unwrap()
}

pub(crate) fn head<'a>(request: &'a str, session: &'a SessionContext) -> DispatchHead<'a> {
    DispatchHead::new(
        Some(request),
        Some(session),
        1,
        None,
        "standard",
        Instant::now(),
    )
}

pub(crate) fn wakes(gate: &dyn DispatchGate) -> Arc<AtomicUsize> {
    let n = Arc::new(AtomicUsize::new(0));
    let c = Arc::clone(&n);
    gate.attach(DispatchRecheck::new(Arc::new(move || {
        c.fetch_add(1, Ordering::Relaxed);
    })));
    n
}

/// Seat `id` (tier `tier`, `isl` tokens), finish its turn, and mark its slice given at a
/// stopping point.
pub(crate) async fn seat_done(
    s: &mut SessionScheduler,
    gate: &dyn DispatchGate,
    id: &str,
    tier: &str,
    isl: usize,
) {
    let c = ctx(id, tier, false);
    let r = format!("{id}-1");
    offer(s, &r, &c, isl);
    gate.dispatched(&head(&r, &c), None);
    s.on_event(ClassifyEvent::Completed {
        request_id: r,
        worker: WorkerWithDpRank::new(1, 0),
        context_tokens: Some(isl),
        finish_reason: None,
        at: Instant::now(),
    })
    .await;
    s.inner().state.lock().table.update(id, |x| {
        x.stops_since_seat = 8;
        x.at_stop = true;
    });
}

/// HBM 1000 and DRAM 200: TOTAL 1140 (headroom .95), HOT 900.
pub(crate) fn parked_pool() -> PoolSnapshot {
    PoolSnapshot {
        hot_hbm_tokens: 1_000,
        total_hbm_tokens: 1_000,
        total_dram_tokens: 1_200,
        decode_workers: 1,
        decode_batch: None,
        decode_active: None,
        used_tokens: None,
    }
}

/// `kv_aware.shared_pool` for a pool of `capacity_tokens`.
pub(crate) fn shared(capacity_tokens: u64) -> Option<crate::config::SharedPool> {
    Some(crate::config::SharedPool {
        capacity_tokens,
        load_tokens_per_s: 50_000.0,
    })
}

pub(crate) fn paused(s: &SessionScheduler) -> Vec<String> {
    let mut out: Vec<String> = s
        .inner()
        .state
        .lock()
        .table
        .iter()
        .filter(|x| x.state == SeatState::Paused)
        .map(|x| session_id(&x.id).to_owned())
        .collect();
    out.sort();
    out
}

/// The sessions waiting for a seat, in the order they are served.
pub(crate) fn in_line(state: &State) -> Vec<String> {
    let keys: std::collections::BTreeSet<_> = state.table.lobby().values().flatten().collect();
    keys.into_iter().map(|k| k.session.clone()).collect()
}

/// Drive `s` as a host does with no request events: move time to the wake-up it asks for
/// and tick, until it asks for none or `span` has passed. Returns the tick times from now.
pub(crate) async fn tick_as_host(s: &mut SessionScheduler, span: Duration) -> Vec<Duration> {
    let start = Instant::now();
    let mut ticks = Vec::new();
    while let Some(at) = RequestClassifier::next_wakeup(s) {
        if at.saturating_duration_since(start) > span {
            break;
        }
        tokio::time::advance(at.saturating_duration_since(Instant::now())).await;
        RequestClassifier::tick(s);
        ticks.push(Instant::now() - start);
    }
    ticks
}

/// The router refuses `request` at its queue deadline (`QueueDeadline`).
pub(crate) async fn refuse(s: &mut SessionScheduler, request: &str) {
    abort(s, request, AbortReason::QueueDeadline).await;
}

/// The client of `request` leaves (`Cancelled`).
pub(crate) async fn cancel(s: &mut SessionScheduler, request: &str) {
    abort(s, request, AbortReason::Cancelled).await;
}

pub(crate) async fn abort(s: &mut SessionScheduler, request: &str, reason: AbortReason) {
    s.on_event(ClassifyEvent::Aborted {
        request_id: request.into(),
        worker: None,
        error: None,
        reason,
        at: Instant::now(),
    })
    .await;
}

pub(crate) fn scheduler_pool(
    config: SessionSchedulerConfig,
    pool: PoolSnapshot,
) -> SessionScheduler {
    let inputs = Inputs {
        identity: Arc::new(test_identity()),
        hints: Arc::new(HeaderHints),
        pool: Arc::new(FixedPool(pool)),
        decode: Arc::default(),
        forward_passes: None,
        clock: Clock::tokio(),
        block_size: 16,
    };
    SessionScheduler::new(config, inputs)
}

pub(crate) fn ctx_class(session: &str, tier: &str, class: &str) -> SessionContext {
    let mut h = BTreeMap::new();
    h.insert(
        "x-dynamo-meta-tenant-tier".to_owned(),
        vec![tier.to_owned()],
    );
    h.insert(
        "x-dynamo-meta-policy-class".to_owned(),
        vec![class.to_owned()],
    );
    SessionContext::new(session.into(), None, None, None).with_agent_headers(Arc::new(h))
}

pub(crate) async fn first_token(s: &mut SessionScheduler, request: &str) {
    s.on_event(ClassifyEvent::Responding {
        request_id: request.into(),
        worker: WorkerWithDpRank::new(1, 0),
        at: Instant::now(),
    })
    .await;
}

pub(crate) async fn complete(s: &mut SessionScheduler, request: &str, context: usize) {
    s.on_event(ClassifyEvent::Completed {
        request_id: request.into(),
        worker: WorkerWithDpRank::new(1, 0),
        context_tokens: Some(context),
        finish_reason: None,
        at: Instant::now(),
    })
    .await;
}

/// `s` started long enough ago that its steering windows count every turn.
pub(crate) fn warm(s: SessionScheduler) -> SessionScheduler {
    s.inner().state.lock().warm_for_test();
    s
}

pub(crate) fn gold_seats(s: &SessionScheduler) -> u64 {
    s.inner().state.lock().table.tier_load("gold").seats
}

/// `s` with standard judged on time, so only waiting KV raises the yield level.
pub(crate) fn on_time(s: SessionScheduler) -> SessionScheduler {
    feed_standard(&s, 400, 20.0, true);
    s.tick();
    assert_eq!(s.inner().state.lock().yield_level(), 0.0);
    s
}

/// Feed `n` standard turns of silver to the steering windows, `age_s` old, on time or not.
pub(crate) fn feed_standard(s: &SessionScheduler, n: usize, age_s: f64, met: bool) {
    let mut state = s.inner().state.lock();
    let now_s = state.secs(Instant::now());
    for i in 0..n {
        let id = format!("f{i}-{age_s}-{met}");
        state
            .steering
            .record("silver", "standard", &id, now_s - age_s, met);
    }
}

/// A subagent's session: its tier as [`ctx`], with its parent.
pub(crate) fn sub(session: &str, parent: &str, tier: &str) -> SessionContext {
    let mut h = BTreeMap::new();
    h.insert(
        "x-dynamo-meta-tenant-tier".to_owned(),
        vec![tier.to_owned()],
    );
    SessionContext::new(session.into(), Some(parent.into()), None, None)
        .with_agent_headers(Arc::new(h))
}

pub(crate) async fn finish(s: &mut SessionScheduler, request: &str, context_tokens: usize) {
    s.on_event(ClassifyEvent::Completed {
        request_id: request.into(),
        worker: WorkerWithDpRank::new(1, 0),
        context_tokens: Some(context_tokens),
        finish_reason: None,
        at: Instant::now(),
    })
    .await;
}

pub(crate) fn go() -> DispatchDecision {
    DispatchDecision::go(None)
}

pub(crate) fn is_hold(d: DispatchDecision) -> bool {
    matches!(d, DispatchDecision::Hold { .. })
}

pub(crate) fn seats(s: &SessionScheduler, tier: &str) -> u64 {
    s.inner().state.lock().table.tier_load(tier).seats
}

pub(crate) fn try_offer(
    s: &mut SessionScheduler,
    request: &str,
    session: &SessionContext,
    tokens: usize,
) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
    classify(
        s,
        classify_request(tokens, Some(request), Some(session.clone()), None),
    )
}

pub(crate) async fn pass(s: &SessionScheduler, secs: u64) {
    tokio::time::advance(Duration::from_secs(secs)).await;
    s.tick();
}

/// Park session `id` as a rotation would: paused, its KV booked in DRAM.
pub(crate) fn park_for_test(s: &SessionScheduler, id: &str) {
    s.inner().state.lock().table.update(id, |x| {
        x.state = SeatState::Paused;
        x.seat_taken = Some(Instant::now());
    });
}
