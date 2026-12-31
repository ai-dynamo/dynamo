// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The turn table's cap.

use super::*;

/// The 429 a full turn table answers with, from a failed `classify`.
fn turn_table_refusal(e: &(dyn std::error::Error + 'static)) -> bool {
    e.downcast_ref::<dynamo_error::DynamoError>()
        .is_some_and(|e| {
            e.error_type() == dynamo_error::ErrorClass::RateLimited
                && e.message().starts_with("turn_table_full")
        })
}

/// C12: at its cap the turn table evicts only turns whose refusal or finish never arrived
/// (an undispatched turn past its due time by a further wait limit); below the cap it
/// evicts nothing, even such a turn. With nothing to evict a new turn gets a 429 and no
/// session changes; the table looks again a sweep period later. A queue head whose turn
/// was evicted is held, never passed. Warned at 80% of the cap; the gauge reads the share.
#[tokio::test(start_paused = true)]
async fn the_turn_table_at_its_cap_evicts_only_lost_turns_and_refuses_new_ones() {
    // HOT 900 of 1000: one 600-token session seats, the others wait.
    let mut s = scheduler(kv_only(), 1_000);
    s.inner().state.lock().max_turns = 3;
    let limit = s.inner().state.lock().config.wait_limit("silver");
    let gate = s.dispatch_gate().unwrap();
    let ctxs: BTreeMap<&str, SessionContext> = ["a", "b", "c", "d", "e", "f"]
        .into_iter()
        .map(|id| (id, ctx(id, "silver", false)))
        .collect();
    let try_offer = |s: &mut SessionScheduler, id: &str| {
        classify(
            s,
            classify_request(600, Some(&format!("{id}1")), Some(ctxs[id].clone()), None),
        )
    };
    let tracked = |s: &SessionScheduler| {
        let mut ids: Vec<String> = s.inner().state.lock().turns.keys().cloned().collect();
        ids.sort();
        ids
    };
    offer(&mut s, "a1", &ctxs["a"], 600);
    assert_eq!(
        gate.check(&head("a1", &ctxs["a"])),
        DispatchDecision::go(None)
    );
    gate.dispatched(&head("a1", &ctxs["a"]), None);
    let rb = offer(&mut s, "b1", &ctxs["b"], 600);
    assert!(
        !s.inner().state.lock().turn_table_warned,
        "2 of 3: under 80%"
    );
    assert_eq!(
        gate.check(&head("b1", &ctxs["b"])),
        DispatchDecision::Hold { until: rb.due_at() }
    );
    // b1's refusal never arrives. Past its due time by a further wait limit it is lost,
    // but below the cap it stays.
    tokio::time::advance(limit * 2 + Duration::from_secs(1)).await;
    try_offer(&mut s, "c").unwrap();
    assert_eq!(tracked(&s), ["a1", "b1", "c1"]);
    assert!(
        s.inner().state.lock().turn_table_warned,
        "the third turn: 80%"
    );
    assert_eq!(s.report().turn_table_usage, Some(1.0));
    // At the cap: b1 goes, d1 comes in.
    try_offer(&mut s, "d").unwrap();
    assert_eq!(tracked(&s), ["a1", "c1", "d1"]);
    assert_eq!(s.stats().turn_table_evicted, 1);
    // b1 still queued: held, asked again after `STEP_S`.
    let adjust = Duration::from_secs_f64(crate::steering::STEP_S);
    assert_eq!(
        gate.check(&head("b1", &ctxs["b"])),
        DispatchDecision::Hold {
            until: Some(Instant::now() + adjust)
        }
    );
    assert_eq!(s.stats().unknown_turn_holds, 1);
    // A turn of an unknown session (the calibration's own) still goes.
    assert_eq!(
        gate.check(&head("z1", &ctx("z", "silver", false))),
        DispatchDecision::go(None)
    );
    // Nothing lost: c1 and d1 are past their due time but within a further wait limit,
    // a1 is in flight. A 429, and no session for e.
    tokio::time::advance(limit + Duration::from_secs(1)).await;
    let err = try_offer(&mut s, "e").unwrap_err();
    assert!(turn_table_refusal(err.as_ref()), "{err}");
    assert!(s.inner().state.lock().turn_table_warned);
    assert!(s.inner().state.lock().table.get("e").is_none());
    assert_eq!(tracked(&s), ["a1", "c1", "d1"]);
    assert_eq!(s.stats().turn_table_full, 1);
    // c1 and d1 lost too, within a sweep period of the empty look: refused again without
    // a look; past it, they go and f1 comes in.
    tokio::time::advance(limit * 2 + Duration::from_secs(1)).await;
    s.inner().state.lock().turn_scan_empty_at = Some(Instant::now());
    let err = try_offer(&mut s, "f").unwrap_err();
    assert!(turn_table_refusal(err.as_ref()), "{err}");
    tokio::time::advance(SWEEP_EVERY).await;
    try_offer(&mut s, "f").unwrap();
    assert_eq!(tracked(&s), ["a1", "f1"]);
    assert_eq!(s.stats().turn_table_evicted, 3);
    assert_eq!(s.stats().turn_table_full, 2);
    // f1 found 1 of 3 after the eviction, under 70%: the warning re-armed.
    assert!(!s.inner().state.lock().turn_table_warned);
}

/// C12: a dispatched turn is evicted only once it has been in flight longer than
/// `sessions.idle_end_s` (its finish never arrived); a waiting turn without a due time
/// (a seated session's) never is.
#[tokio::test(start_paused = true)]
async fn an_in_flight_turn_is_evicted_only_past_the_idle_end() {
    let mut s = scheduler(kv_only(), 100_000);
    s.inner().state.lock().max_turns = 1;
    let idle_end =
        Duration::from_secs_f64(s.inner().state.lock().config.admission.sessions.idle_end_s);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "silver", false);
    let b = ctx("b", "silver", false);
    offer(&mut s, "a1", &a, 600);
    gate.dispatched(&head("a1", &a), None);
    let worker = WorkerWithDpRank::new(1, 0);
    s.inner().decode.pick("a1", worker, Instant::now());
    assert_eq!(s.inner().decode.count_on(worker), 1);
    tokio::time::advance(idle_end - Duration::from_secs(1)).await;
    let err = classify(
        &mut s,
        classify_request(600, Some("b1"), Some(b.clone()), None),
    )
    .unwrap_err();
    assert!(turn_table_refusal(err.as_ref()), "{err}");
    tokio::time::advance(Duration::from_secs(1)).await;
    offer(&mut s, "b1", &b, 600);
    assert_eq!(s.stats().turn_table_evicted, 1);
    // Its session has nothing in flight now, so its seat can end or rotate as any idle one.
    {
        let state = s.inner().state.lock();
        let a = state.table.get("a").unwrap();
        assert_eq!((a.in_flight, a.last_request_end), (0, Some(Instant::now())));
    }
    assert_eq!(
        s.inner().decode.count_on(worker),
        0,
        "its decode slot is free"
    );
    // A waiting turn with no due time (a seated session's, or one back from a rotation)
    // is live however long it waits.
    let state = s.inner().state.lock();
    let mut waiting = state.turns.get("b1").unwrap().clone();
    waiting.due_at = None;
    waiting.dispatched_at = None;
    assert!(!state.turn_evictable(&waiting, Instant::now() + idle_end * 2));
}

/// A turn sent again after a worker failure is one turn in flight, not two.
#[tokio::test(start_paused = true)]
async fn a_retried_turn_is_in_flight_once() {
    let mut s = scheduler(kv_only(), 100_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "silver", false);
    offer(&mut s, "a1", &a, 600);
    gate.dispatched(&head("a1", &a), None);
    gate.dispatched(&head("a1", &a), None);
    assert_eq!(s.inner().state.lock().table.get("a").unwrap().in_flight, 1);
    complete(&mut s, "a1", 700).await;
    assert_eq!(s.inner().state.lock().table.get("a").unwrap().in_flight, 0);
}

/// C12: below the cap the gate answers as before for every legitimate path: a session's
/// first turn, a sessionless request's one-request session, an untracked request of an
/// unknown session; and no turn is evicted.
#[tokio::test(start_paused = true)]
async fn below_the_cap_the_gate_answers_as_before() {
    let mut s = scheduler(kv_only(), 100_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "silver", false);
    offer(&mut s, "a1", &a, 600);
    assert_eq!(
        gate.check(&head("a1", &a)),
        DispatchDecision::go(None),
        "a first turn"
    );
    gate.dispatched(&head("a1", &a), None);
    classify(&mut s, classify_request(600, Some("p1"), None, None)).unwrap();
    let bare = DispatchHead::new(Some("p1"), None, 1, None, "standard", Instant::now());
    assert_eq!(gate.check(&bare), DispatchDecision::go(None), "sessionless");
    let stranger = DispatchHead::new(Some("q1"), None, 1, None, "standard", Instant::now());
    assert_eq!(gate.check(&stranger), DispatchDecision::go(None));
    let stats = s.stats();
    assert_eq!(
        (
            stats.turn_table_full,
            stats.turn_table_evicted,
            stats.unknown_turn_holds
        ),
        (0, 0, 0)
    );
    assert!(!s.inner().state.lock().turn_table_warned);
    // A sessionless request's turn is looked up by its one-request session: untracked
    // while that session lives, it is held.
    s.inner().state.lock().turns.remove("p1");
    assert!(matches!(gate.check(&bare), DispatchDecision::Hold { .. }));
}
