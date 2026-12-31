// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One turn at the gate: seat, hold, refusal, retry, cancel.

use super::*;

#[tokio::test(start_paused = true)]
async fn classify_sets_the_lane_and_due_time_of_every_request() {
    let mut s = scheduler(kv_only(), 1_000);
    // No session id: a one-request session in the default tier (bronze), queued with
    // a due time like any other.
    let plain = classify(&mut s, classify_request(10, Some("p"), None, None)).unwrap();
    assert_eq!(
        plain.due_at(),
        Some(plain.ingress_at() + Duration::from_secs(3600))
    );
    assert_eq!(s.inner().state.lock().turns["p"].tier, "bronze");
    let gold = ctx("g", "gold", false);
    let r = offer(&mut s, "g1", &gold, 100);
    assert_eq!(r.due_at(), Some(r.ingress_at() + Duration::from_secs(600)));
    let bronze = ctx("b", "bronze", false);
    let r = offer(&mut s, "b1", &bronze, 100);
    assert_eq!(r.due_at(), Some(r.ingress_at() + Duration::from_secs(3600)));
    let missing = classify(&mut s, classify_request(10, None, Some(gold.clone()), None));
    assert!(missing.unwrap_err().to_string().contains("request ID"));
}

/// A request with no session id is a one-request session in its tier
/// and class. The gate holds it while KV is full, seats it when room frees, and it ends
/// with its request. It is counted, labelled, and left out of the session views.
#[tokio::test(start_paused = true)]
async fn a_sessionless_request_is_a_one_request_session_through_the_gate() {
    // HOT 900; bronze's share of it 225.
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "silver", true);
    offer(&mut s, "a1", &a, 800);
    gate.dispatched(&head("a1", &a), None);
    classify(&mut s, classify_request(200, Some("p1"), None, None)).unwrap();
    {
        let state = s.inner().state.lock();
        let session = state.table.get("sessionless:p1").unwrap();
        assert_eq!(
            (session.tenant.as_str(), session.tier.as_str()),
            ("sessionless:p1", "bronze")
        );
    }
    let bare = DispatchHead::new(Some("p1"), None, 1, None, "standard", Instant::now());
    assert!(
        matches!(gate.check(&bare), DispatchDecision::Hold { .. }),
        "no session context is no pass: the pool is full"
    );
    complete(&mut s, "a1", 700).await;
    assert_eq!(gate.check(&bare), DispatchDecision::go(None));
    gate.dispatched(&bare, None);
    {
        let state = s.inner().state.lock();
        let p = state.table.get("sessionless:p1").unwrap();
        assert!(p.sessionless && p.is_seated());
        assert_eq!(state.table.booked(), (200, 200));
    }
    complete(&mut s, "p1", 250).await;
    {
        let state = s.inner().state.lock();
        assert_eq!(
            state.table.get("sessionless:p1").unwrap().state,
            SeatState::Ended,
            "it ends with its request"
        );
        assert_eq!(state.table.booked(), (0, 0));
    }
    assert_eq!(s.stats().sessionless, 1);
    let report = s.report();
    let bronze = report.row("bronze", "standard").unwrap();
    assert_eq!(
        (bronze.turns, bronze.sessions),
        (1, 0),
        "a turn, not a session"
    );
}

/// A scheduler over one decode worker that runs one turn at a time.
fn one_decode_slot() -> SessionScheduler {
    use dynamo_kv_router::plugins::testing::with_pools;

    let context = with_pools(RequestClassifierContext::new(16, Vec::new), |role| {
        let (id, slots) = match role {
            WorkerType::Decode => (1, Some(1)),
            WorkerType::Prefill => (2, None),
            _ => return Vec::new(),
        };
        let capacity = WorkerCapacity::new(None, Some(100_000)).with_max_num_seqs(slots);
        let info = WorkerInfo::new(WorkerWithDpRank::new(id, 0), capacity);
        vec![PoolWorker::new(info)]
    });
    let mut inputs = Inputs::live(&context);
    inputs.identity = Arc::new(test_identity());
    SessionScheduler::new(kv_only(), inputs)
}

/// The decode cap's counters (every held ask by the limit that bound, each held
/// turn once) and its hold episode, which a turn passing the cap again closes.
#[tokio::test(start_paused = true)]
async fn decode_cap_holds_are_counted_by_limit_and_by_turn() {
    let mut s = one_decode_slot();
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "gold", false);
    offer(&mut s, "a1", &a, 100);
    s.inner.state.lock().sweep_now(Instant::now());
    assert_eq!(gate.check(&head("a1", &a)), DispatchDecision::go(None));
    gate.dispatched(&head("a1", &a), None);
    let b = ctx("b", "bronze", false);
    offer(&mut s, "b1", &b, 100);
    for _ in 0..3 {
        assert!(matches!(
            gate.check(&head("b1", &b)),
            DispatchDecision::Hold { .. }
        ));
    }
    let stats = s.stats();
    assert_eq!(stats.decode_cap_holds, 3, "every ask");
    assert_eq!(stats.decode_cap_turns_held, 1, "one turn");
    assert_eq!(stats.decode_cap_holds_by.get("max_num_seqs"), Some(&3));
    assert_eq!(
        s.inner().state.lock().decode_cap_episode.get().map(|e| e.1),
        Some(3)
    );
    complete(&mut s, "a1", 200).await;
    assert_eq!(gate.check(&head("b1", &b)), DispatchDecision::go(None));
    assert_eq!(s.inner().state.lock().decode_cap_episode.get(), None);
    assert_eq!(s.stats().decode_cap_turns_held, 1);
}

/// `held_turns`: a turn of a family with a seat, once however often the gate is asked, until the
/// gate lets it go. A session held the same way before it has a seat is not one.
#[tokio::test(start_paused = true)]
async fn held_turns_has_each_held_turn_of_a_seated_family_once() {
    let mut s = one_decode_slot();
    let gate = s.dispatch_gate().unwrap();
    let held = |s: &SessionScheduler| s.inner().state.lock().held_turns();
    let b = ctx("b", "bronze", false);
    offer(&mut s, "b1", &b, 100);
    s.inner.state.lock().sweep_now(Instant::now());
    assert_eq!(gate.check(&head("b1", &b)), DispatchDecision::go(None));
    gate.dispatched(&head("b1", &b), None);
    complete(&mut s, "b1", 200).await;
    let a = ctx("a", "gold", false);
    offer(&mut s, "a1", &a, 100);
    assert_eq!(gate.check(&head("a1", &a)), DispatchDecision::go(None));
    gate.dispatched(&head("a1", &a), None);

    offer(&mut s, "b2", &b, 100);
    let c = ctx("c", "bronze", false);
    offer(&mut s, "c1", &c, 100);
    assert!(held(&s).is_empty(), "not asked yet");
    for _ in 0..3 {
        assert!(is_hold(gate.check(&head("b2", &b))));
        assert!(is_hold(gate.check(&head("c1", &c))));
    }
    let class = s.inner().state.lock().turns["b2"].class.clone();
    let key = ("bronze".to_owned(), class, "max_num_seqs");
    assert_eq!(held(&s), BTreeMap::from([(key, 1)]), "c has no seat");
    {
        let state = s.inner().state.lock();
        let inputs = state.seat_inputs_for_test(Instant::now());
        assert_eq!(inputs.decode_limit("standard"), Some(1));
    }

    complete(&mut s, "a1", 200).await;
    assert_eq!(gate.check(&head("b2", &b)), DispatchDecision::go(None));
    assert!(held(&s).is_empty());
}

/// A refused sessionless request leaves at once (its retry is a new one-request
/// session), and one aborted after dispatch ends its session.
#[tokio::test(start_paused = true)]
async fn a_sessionless_request_leaves_when_refused_or_aborted() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "silver", false);
    offer(&mut s, "a1", &a, 600);
    gate.dispatched(&head("a1", &a), None);
    let r = classify(&mut s, classify_request(600, Some("p1"), None, None)).unwrap();
    tokio::time::advance(Duration::from_secs(3600)).await;
    assert!(r.due_at().is_some_and(|due| Instant::now() >= due));
    refuse(&mut s, "p1").await;
    {
        let state = s.inner().state.lock();
        let p = state.table.get("sessionless:p1").unwrap();
        assert_eq!(p.state, SeatState::Ended, "refused: no place kept");
        assert!(!p.away);
    }

    let mut s = scheduler(kv_only(), 10_000);
    let gate = s.dispatch_gate().unwrap();
    classify(&mut s, classify_request(600, Some("p2"), None, None)).unwrap();
    let bare = DispatchHead::new(Some("p2"), None, 1, None, "standard", Instant::now());
    assert_eq!(gate.check(&bare), DispatchDecision::go(None));
    gate.dispatched(&bare, None);
    refuse(&mut s, "p2").await;
    {
        let state = s.inner().state.lock();
        assert_eq!(
            state.table.get("sessionless:p2").unwrap().state,
            SeatState::Ended
        );
        assert_eq!(state.table.booked(), (0, 0));
    }
}

#[tokio::test(start_paused = true)]
async fn the_gate_seats_what_fits_holds_the_rest_and_wakes_on_a_freed_seat() {
    // HOT 900 of 1000: one 600-token session fits, a second waits.
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let woken = wakes(gate.as_ref());
    let a = ctx("a", "silver", true);
    let b = ctx("b", "silver", false);
    offer(&mut s, "a1", &a, 600);
    let rb = offer(&mut s, "b1", &b, 600);
    assert_eq!(gate.check(&head("a1", &a)), DispatchDecision::go(None));
    gate.dispatched(&head("a1", &a), None);
    assert_eq!(
        gate.check(&head("b1", &b)),
        DispatchDecision::Hold { until: rb.due_at() },
        "held until its due time, when the router refuses it"
    );
    // a's final stopping points: its seat frees and the queue is woken.
    let before = woken.load(Ordering::Relaxed);
    s.on_event(ClassifyEvent::Completed {
        request_id: "a1".into(),
        worker: WorkerWithDpRank::new(1, 0),
        context_tokens: Some(700),
        finish_reason: None,
        at: Instant::now(),
    })
    .await;
    assert!(woken.load(Ordering::Relaxed) > before);
    assert_eq!(gate.check(&head("b1", &b)), DispatchDecision::go(None));
}

#[tokio::test(start_paused = true)]
async fn a_seated_sessions_next_turn_goes_and_a_subagent_rides_its_parents_seat() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "gold", false);
    offer(&mut s, "a1", &a, 100);
    gate.dispatched(&head("a1", &a), None);
    s.on_event(ClassifyEvent::Completed {
        request_id: "a1".into(),
        worker: WorkerWithDpRank::new(1, 0),
        context_tokens: Some(200),
        finish_reason: None,
        at: Instant::now(),
    })
    .await;
    offer(&mut s, "a2", &a, 250);
    assert_eq!(gate.check(&head("a2", &a)), DispatchDecision::go(None));
    gate.dispatched(&head("a2", &a), None);
    // A subagent of a seated parent rides its seat once its own KV fits.
    let child = sub("child", "a", "gold");
    offer(&mut s, "c1", &child, 50);
    assert_eq!(gate.check(&head("c1", &child)), DispatchDecision::go(None));
    gate.dispatched(&head("c1", &child), None);
    let state = s.inner().state.lock();
    assert_eq!(
        state.table.tier_load("gold").seats,
        1,
        "one seat for parent and subagent"
    );
}

/// A hold always has a recheck time or a wake-up: a fit-at-limit
/// tier's turn back from a rotation has no due time, so its Hold falls back to the next
/// steering step, as every other held turn without a due time does.
#[tokio::test(start_paused = true)]
async fn a_resumed_fit_at_limit_turn_is_held_with_a_recheck_time() {
    let c = kv_only();
    let adjust = Duration::from_secs_f64(crate::steering::STEP_S);
    let mut s = scheduler(c, 1_000);
    let gate = s.dispatch_gate().unwrap();
    seat_done(&mut s, gate.as_ref(), "b", "bronze", 50).await;
    s.inner()
        .state
        .lock()
        .table
        .update("b", |x| x.state = SeatState::Paused);
    seat_done(&mut s, gate.as_ref(), "g", "gold", 900).await;
    let b = ctx("b", "bronze", false);
    let r = offer(&mut s, "b2", &b, 100);
    assert_eq!(r.due_at(), None, "a resumed turn is never refused");
    assert!(s.inner().state.lock().table.get("b").unwrap().resumed);
    assert_eq!(
        gate.check(&head("b2", &b)),
        DispatchDecision::Hold {
            until: Some(Instant::now() + adjust)
        }
    );
}

#[tokio::test(start_paused = true)]
async fn a_turn_cancelled_before_dispatch_takes_its_session_out_of_the_lobby() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "silver", false);
    offer(&mut s, "a1", &a, 800);
    gate.dispatched(&head("a1", &a), None);
    let b = ctx("b", "silver", false);
    let c = ctx("c", "silver", false);
    offer(&mut s, "b1", &b, 800);
    tokio::time::advance(Duration::from_secs(1)).await;
    offer(&mut s, "c1", &c, 50);
    assert!(matches!(
        gate.check(&head("c1", &c)),
        DispatchDecision::Hold { .. }
    ));
    // b's client gives up well before its due time.
    tokio::time::advance(Duration::from_secs(10)).await;
    cancel(&mut s, "b1").await;
    let state = s.inner().state.lock();
    assert_eq!(state.table.get("b").unwrap().state, SeatState::Ended);
    assert_eq!(state.table.lobby_len(), 1);
    drop(state);
    assert_eq!(gate.check(&head("c1", &c)), DispatchDecision::go(None));
}

/// A cancelled turn ends a waiting session only when no other turn of it waits: a client that
/// resends before its old request is cancelled keeps its place, and the resent turn still
/// needs a seat.
#[tokio::test(start_paused = true)]
async fn a_cancelled_turn_leaves_a_session_with_another_turn_waiting() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "silver", false);
    offer(&mut s, "a1", &a, 800);
    gate.dispatched(&head("a1", &a), None);
    let b = ctx("b", "silver", false);
    offer(&mut s, "b1", &b, 800);
    let since = Instant::now();
    s.inner()
        .state
        .lock()
        .table
        .update("b", |b| b.resumed = true);
    tokio::time::advance(Duration::from_secs(10)).await;
    offer(&mut s, "b2", &b, 800);
    cancel(&mut s, "b1").await;
    {
        let state = s.inner().state.lock();
        let b = state.table.get("b").unwrap();
        assert!(b.is_waiting() && b.resumed);
        assert_eq!(b.queued_since, Some(since), "it keeps its place");
    }
    assert!(is_hold(gate.check(&head("b2", &b))));
    cancel(&mut s, "b2").await;
    let state = s.inner().state.lock();
    assert_eq!(state.table.get("b").unwrap().state, SeatState::Ended);
}

/// A waiter's expiry at its wait limit and a client cancel each wake the dispatch queue at once, so the line moves on the event,
/// not on the next sweep; after a cancel the waiter behind goes on that recheck.
#[tokio::test(start_paused = true)]
async fn an_expiry_or_a_client_cancel_wakes_the_queue_at_once() {
    for how in ["expire", "cancel"] {
        let mut s = scheduler(kv_only(), 1_000);
        let gate = s.dispatch_gate().unwrap();
        let woken = wakes(gate.as_ref());
        let a = ctx("a", "silver", false);
        offer(&mut s, "a1", &a, 800);
        gate.dispatched(&head("a1", &a), None);
        let b = ctx("b", "silver", false);
        let c = ctx("c", "silver", false);
        offer(&mut s, "b1", &b, 800);
        tokio::time::advance(Duration::from_secs(1)).await;
        offer(&mut s, "c1", &c, 50);
        assert!(is_hold(gate.check(&head("b1", &b))), "{how}");
        assert!(is_hold(gate.check(&head("c1", &c))), "{how}");
        // Within one sweep period of the last event: only the event itself can wake.
        let before = woken.load(Ordering::Relaxed);
        if how == "expire" {
            refuse(&mut s, "b1").await;
        } else {
            cancel(&mut s, "b1").await;
        }
        assert!(
            woken.load(Ordering::Relaxed) > before,
            "{how}: the queue is woken by the event"
        );
        let state = s.inner().state.lock();
        let bs = state.table.get("b").unwrap();
        if how == "expire" {
            // Refused at its wait limit: away, keeping its place for its client's retry.
            assert!(bs.away && bs.is_waiting(), "{how}");
        } else {
            assert_eq!(bs.state, SeatState::Ended, "{how}");
        }
        let cancelled = how != "expire";
        drop(state);
        if cancelled {
            assert_eq!(gate.check(&head("c1", &c)), go(), "{how}");
        }
    }
}

/// A session marked final while another of its turns still waits keeps its seat for that
/// turn, and ends with the last one marked final.
#[tokio::test(start_paused = true)]
async fn a_final_turn_does_not_end_a_session_with_another_turn_waiting() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let last = ctx("a", "silver", true);
    offer(&mut s, "a-1", &last, 300);
    gate.dispatched(&head("a-1", &last), None);
    offer(&mut s, "a-2", &last, 300);
    finish(&mut s, "a-1", 300).await;
    let seated = |s: &SessionScheduler| {
        let state = s.inner().state.lock();
        state.table.get("a").unwrap().is_seated()
    };
    assert!(seated(&s));
    gate.dispatched(&head("a-2", &last), None);
    finish(&mut s, "a-2", 300).await;
    assert!(!seated(&s));
}

/// A held turn whose session has no seat (ended or paused) needs one: it is judged as a
/// waiter's turn, and letting it go seats the session and books its KV.
#[tokio::test(start_paused = true)]
async fn a_turn_of_a_session_without_a_seat_takes_one_before_it_goes() {
    for state in [SeatState::Ended, SeatState::Paused] {
        let mut s = scheduler(kv_only(), 1_000);
        let gate = s.dispatch_gate().unwrap();
        let (a, b) = (ctx("a", "silver", false), ctx("b", "silver", false));
        offer(&mut s, "a-1", &a, 300);
        offer(&mut s, "b-1", &b, 800);
        gate.dispatched(&head("b-1", &b), None);
        s.inner()
            .state
            .lock()
            .table
            .update("a", |x| x.state = state);
        assert!(is_hold(gate.check(&head("a-1", &a))), "{state:?}: no room");
        let end = ctx("b", "silver", true);
        offer(&mut s, "b-2", &end, 10);
        gate.dispatched(&head("b-2", &end), None);
        finish(&mut s, "b-1", 800).await;
        finish(&mut s, "b-2", 800).await;
        assert_eq!(gate.check(&head("a-1", &a)), go(), "{state:?}");
        gate.dispatched(&head("a-1", &a), None);
        let state = s.inner().state.lock();
        assert!(state.table.get("a").unwrap().is_seated());
        assert_eq!(state.table.booked(), (300, 300));
    }
}

/// C7: refusal follows the abort reason, not the clock. A client that leaves after its
/// turn's due time loses its place; a queue-deadline refusal keeps it (marked away), even
/// when the host stamps it a hair before the due time.
#[tokio::test(start_paused = true)]
async fn refusal_follows_the_abort_reason_not_the_due_time() {
    for (reason, advance_s) in [
        (AbortReason::Cancelled, 601),
        (AbortReason::QueueDeadline, 599),
    ] {
        let mut s = scheduler(kv_only(), 1_000);
        let gate = s.dispatch_gate().unwrap();
        let a = ctx("a", "silver", false);
        offer(&mut s, "a1", &a, 800);
        gate.dispatched(&head("a1", &a), None);
        let b = ctx("b", "silver", false);
        offer(&mut s, "b1", &b, 800);
        tokio::time::advance(Duration::from_secs(advance_s)).await;
        abort(&mut s, "b1", reason).await;
        let state = s.inner().state.lock();
        let seat = state.table.get("b").unwrap();
        if reason == AbortReason::QueueDeadline {
            assert_ne!(seat.state, SeatState::Ended, "a refusal keeps the place");
            assert!(seat.away, "a refused session waits away for its retry");
        } else {
            assert_eq!(seat.state, SeatState::Ended, "a cancel leaves the lobby");
            assert!(!seat.away);
        }
    }
}

/// A gold waiter goes ahead of a silver one that waits already and is held on its KV, with the
/// exemption of a `protect` tier and without it.
#[tokio::test(start_paused = true)]
async fn gold_goes_ahead_of_a_held_silver_session() {
    use crate::admission::HoldReason;

    for exempt in [true, false] {
        let mut c = kv_only();
        if !exempt {
            c.admission
                .fairness
                .within_tier
                .get_mut("gold")
                .unwrap()
                .preset = crate::config::Preset::Share;
        }
        let mut s = scheduler(c, 1_000);
        let gate = s.dispatch_gate().unwrap();
        let g0 = ctx("g0", "gold", false);
        offer(&mut s, "g0-1", &g0, 100);
        gate.dispatched(&head("g0-1", &g0), None);
        // Silver's session does not fit: it is held on its own KV.
        let big = ctx("big", "silver", false);
        offer(&mut s, "big-1", &big, 5_000);
        let verdict = |s: &SessionScheduler, id: &str| {
            let state = s.inner().state.lock();
            let sess = state.table.get(id).unwrap().clone();
            state.seat_verdict(&sess, Instant::now())
        };
        assert!(matches!(
            verdict(&s, "big"),
            Err(HoldReason::KvBudget { .. })
        ));
        tokio::time::advance(Duration::from_secs(1)).await;
        let g1 = ctx("g1", "gold", false);
        offer(&mut s, "g1-1", &g1, 100);
        assert_eq!(verdict(&s, "g1"), Ok(()));
        assert_eq!(
            verdict(&s, "big"),
            Err(HoldReason::BehindEarlier { ahead: "g1".into() })
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_refused_session_keeps_its_place_and_first_offer_for_its_retry() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "silver", false);
    let b = ctx("b", "silver", false);
    let c = ctx("c", "silver", false);
    offer(&mut s, "a1", &a, 800);
    gate.dispatched(&head("a1", &a), None);
    offer(&mut s, "b1", &b, 800);
    tokio::time::advance(Duration::from_secs(100)).await;
    offer(&mut s, "c1", &c, 800);
    tokio::time::advance(Duration::from_secs(501)).await;
    refuse(&mut s, "b1").await;
    {
        let state = s.inner().state.lock();
        let bs = state.table.get("b").unwrap();
        assert!(bs.away);
        assert_eq!(state.table.lobby_len(), 2, "b keeps its place in the lobby");
    }
    // b retries: it is ahead of c again, and its turn keeps the first offer.
    tokio::time::advance(Duration::from_secs(5)).await;
    let rb = offer(&mut s, "b2", &b, 800);
    let state = s.inner().state.lock();
    let order = in_line(&state);
    assert_eq!(order, ["b", "c"]);
    let first = state.turns["b2"].first_offer;
    assert_eq!(rb.ingress_at() - first, Duration::from_secs(606));
    assert!(state.table.get("b").unwrap().retried);
}

/// A family refused at its wait limit has no request until its client tries again. Until then the
/// ones behind it go when they fit; once it is back it is first in line again.
#[tokio::test(start_paused = true)]
async fn a_refused_family_holds_nobody_up_while_it_is_away() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let silver = |id: &str| ctx(id, "silver", false);
    let (a, b, c, d) = (silver("a"), silver("b"), silver("c"), silver("d"));
    offer(&mut s, "a1", &a, 800);
    gate.dispatched(&head("a1", &a), None);
    // No room for b. c and d would fit, but came later.
    offer(&mut s, "b1", &b, 800);
    tokio::time::advance(Duration::from_secs(100)).await;
    offer(&mut s, "c1", &c, 50);
    offer(&mut s, "d1", &d, 50);
    assert!(is_hold(gate.check(&head("c1", &c))));
    tokio::time::advance(Duration::from_secs(501)).await;
    refuse(&mut s, "b1").await;
    assert_eq!(gate.check(&head("c1", &c)), go());
    gate.dispatched(&head("c1", &c), None);
    tokio::time::advance(Duration::from_secs(5)).await;
    offer(&mut s, "b2", &b, 800);
    assert!(is_hold(gate.check(&head("d1", &d))));
    let state = s.inner().state.lock();
    let ds = state.table.get("d").unwrap().clone();
    assert_eq!(
        state.seat_verdict(&ds, Instant::now()),
        Err(crate::admission::HoldReason::BehindEarlier { ahead: "b".into() })
    );
}

/// With the client's stable turn id, a refused session's request is its retry only
/// when it names the refused turn. The retry keeps the place and the first offer; a request
/// naming another turn (the client gave the refused one up) waits from now, behind the
/// sessions that waited meanwhile, on its own clock, and is counted.
#[tokio::test(start_paused = true)]
async fn a_request_naming_another_turn_is_not_the_refused_turns_retry() {
    for (retry_turn, is_retry) in [("b:1", true), ("b:2", false)] {
        let mut s = scheduler(kv_only(), 1_000);
        let gate = s.dispatch_gate().unwrap();
        let a = ctx("a", "silver", false);
        let b1 = ctx_turn("b", "silver", "b:1");
        let b2 = ctx_turn("b", "silver", retry_turn);
        let c = ctx("c", "silver", false);
        offer(&mut s, "a1", &a, 800);
        gate.dispatched(&head("a1", &a), None);
        let first = offer(&mut s, "b1", &b1, 800).ingress_at();
        tokio::time::advance(Duration::from_secs(100)).await;
        offer(&mut s, "c1", &c, 800);
        tokio::time::advance(Duration::from_secs(501)).await;
        refuse(&mut s, "b1").await;
        tokio::time::advance(Duration::from_secs(5)).await;
        let rb = offer(&mut s, "b2", &b2, 800);
        let state = s.inner().state.lock();
        let order = in_line(&state);
        let t = &state.turns["b2"];
        assert_eq!(t.turn_id.as_deref(), Some(retry_turn));
        if is_retry {
            assert_eq!(order, ["b", "c"], "the retry keeps b's place");
            assert_eq!(t.first_offer, first, "and the refused turn's first offer");
            assert!(state.table.get("b").unwrap().retried);
            assert_eq!(state.stats().retry_other_turn, 0);
        } else {
            assert_eq!(order, ["c", "b"], "another turn waits from now");
            assert_eq!(t.first_offer, rb.ingress_at(), "on its own clock");
            assert!(!state.table.get("b").unwrap().retried);
            assert_eq!(state.stats().retry_other_turn, 1);
        }
    }
}

/// The retry clock and the kept place share one anchor, the refused attempt. A
/// session refused twice, whose second retry comes well inside its place's overdue window,
/// keeps the first offer of its first attempt, though that is over two wait limits ago.
#[tokio::test(start_paused = true)]
async fn a_session_refused_twice_keeps_its_first_offer_on_the_second_retry() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "silver", false);
    let b = ctx("b", "silver", false);
    offer(&mut s, "a1", &a, 800);
    gate.dispatched(&head("a1", &a), None);
    let r1 = offer(&mut s, "b1", &b, 800);
    let t0 = r1.ingress_at();
    tokio::time::advance(Duration::from_secs(601)).await;
    refuse(&mut s, "b1").await;
    tokio::time::advance(Duration::from_secs(5)).await;
    offer(&mut s, "b2", &b, 800);
    tokio::time::advance(Duration::from_secs(601)).await;
    refuse(&mut s, "b2").await;
    tokio::time::advance(Duration::from_secs(5)).await;
    s.tick();
    let r3 = offer(&mut s, "b3", &b, 800);
    let state = s.inner().state.lock();
    assert!(
        r3.ingress_at() - t0 > Duration::from_secs(1200),
        "the second retry is past two wait limits from the first offer"
    );
    assert_eq!(in_line(&state)[0], "b", "b still holds its place");
    assert_eq!(
        state.turns["b3"].first_offer, t0,
        "the second retry keeps the first attempt's first offer"
    );
}

/// A silver session whose cold 934k-token first turn cannot meet
/// its TTFT even on an idle fleet is a certain miss. It seats, and
/// the session behind it is not held `behind_earlier`.
#[tokio::test(start_paused = true)]
async fn a_certain_miss_at_the_head_does_not_block_later_sessions() {
    let mut s = scheduler(kv_only_tables(), 100_000_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "silver", false);
    let b = ctx("b", "silver", false);
    offer(&mut s, "a1", &a, 934_528);
    offer(&mut s, "b1", &b, 1_000);
    assert_eq!(gate.check(&head("a1", &a)), go());
    gate.dispatched(&head("a1", &a), None);
    let state = s.inner().state.lock();
    let bs = state.table.get("b").unwrap().clone();
    assert_eq!(state.seat_verdict(&bs, Instant::now()), Ok(()));
    drop(state);
    assert_eq!(gate.check(&head("b1", &b)), go());
}

#[tokio::test(start_paused = true)]
async fn an_away_session_whose_retry_is_overdue_ends() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "silver", false);
    let b = ctx("b", "silver", false);
    offer(&mut s, "a1", &a, 800);
    gate.dispatched(&head("a1", &a), None);
    offer(&mut s, "b1", &b, 800);
    tokio::time::advance(Duration::from_secs(601)).await;
    refuse(&mut s, "b1").await;
    tokio::time::advance(Duration::from_secs(1201)).await;
    s.tick();
    assert_eq!(s.inner().state.lock().table.lobby_len(), 0);
}

#[tokio::test(start_paused = true)]
async fn a_bronze_seated_turn_waits_its_tiers_own_hold() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    seat_done(&mut s, gate.as_ref(), "a", "bronze", 800).await;
    seat_done(&mut s, gate.as_ref(), "b", "silver", 800).await;
    let (a, b) = (ctx("a", "bronze", false), ctx("b", "silver", false));
    offer(&mut s, "b2", &b, 800);
    gate.dispatched(&head("b2", &b), None);
    let t0 = Instant::now();
    offer(&mut s, "a2", &a, 800);
    assert_eq!(
        gate.check(&head("a2", &a)),
        DispatchDecision::Hold {
            until: Some(t0 + Duration::from_secs(120))
        }
    );
}

/// Prefill room is asked for the family in front of each tenant, not for every waiting turn: the
/// answer projects the prefill queues, and a turn behind its own tenant waits whatever it is.
#[tokio::test(start_paused = true)]
async fn prefill_room_is_asked_once_for_each_tenant() {
    let mut s = scheduler(kv_only_tables(), 100_000_000);
    let gate = s.dispatch_gate().unwrap();
    let worker = WorkerWithDpRank::new(1, 0);
    let a = ctx("a", "silver", false);
    offer(&mut s, "a1", &a, 1_000);
    gate.dispatched(&head("a1", &a), None);
    let of = |i: usize| {
        let c = ctx_class(&format!("z{i}"), "bronze", "best_effort");
        let mut h = c.agent_headers().clone();
        h.insert(
            "x-dynamo-meta-tenant".to_owned(),
            vec![format!("t{}", i % 2)],
        );
        c.with_agent_headers(Arc::new(h))
    };
    let waiting: Vec<_> = (0..40).map(|i| (format!("z{i}-1"), of(i))).collect();
    for (i, (r, z)) in waiting.iter().enumerate() {
        offer(&mut s, r, z, 9_000 + 16 * i);
    }
    let fill = |s: &SessionScheduler, n: usize| {
        let mut state = s.inner().state.lock();
        let now_s = state.secs(Instant::now());
        let queue = &mut state.forecast.as_mut().unwrap().queue;
        queue.set_workers(&[worker]);
        for i in 0..n {
            queue.sent(&format!("p{i}"), worker, 8_192, 0, 0, now_s);
        }
    };
    fill(&s, 100);
    for pass in 1..=2 {
        for (r, z) in &waiting {
            assert!(matches!(
                gate.check(&head(r, z)),
                DispatchDecision::Hold { .. }
            ));
        }
        let asked = s.stats().decode_cap_holds_by.get("prefill").copied();
        assert_eq!(asked, Some(2 * pass), "one for each tenant and pass");
    }
}

/// While prefill is too busy for the shortest prompt, one projection answers for every held turn,
/// also of families with a seat and of requests without a tenant (each its own tenant).
#[tokio::test(start_paused = true)]
async fn a_full_prefill_queue_is_projected_once_for_all_held_turns() {
    let mut s = scheduler(kv_only_tables(), 100_000_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "silver", false);
    let bronze: Vec<_> = (0..40)
        .map(|i| ctx_class(&format!("z{i}"), "bronze", "best_effort"))
        .collect();
    for (i, z) in bronze.iter().enumerate().take(20) {
        let first = format!("z{i}-1");
        offer(&mut s, &first, z, 1_000);
        gate.dispatched(&head(&first, z), None);
        complete(&mut s, &first, 1_000).await;
    }
    offer(&mut s, "a1", &a, 1_000);
    gate.dispatched(&head("a1", &a), None);
    for (i, z) in bronze.iter().enumerate() {
        offer(&mut s, &format!("z{i}-2"), z, 9_000 + 16 * i);
    }
    let worker = WorkerWithDpRank::new(1, 0);
    {
        let mut state = s.inner().state.lock();
        let now_s = state.secs(Instant::now());
        let queue = &mut state.forecast.as_mut().unwrap().queue;
        queue.set_workers(&[worker]);
        for i in 0..100 {
            queue.sent(&format!("p{i}"), worker, 8_192, 0, 0, now_s);
        }
    }
    for (i, z) in bronze.iter().enumerate() {
        assert!(is_hold(gate.check(&head(&format!("z{i}-2"), z))));
    }
    assert_eq!(s.stats().decode_cap_holds_by.get("prefill"), Some(&40));
    let state = s.inner().state.lock();
    assert_eq!(state.forecast.as_ref().unwrap().queue.asked_behind(), 1);
}

/// A seated family's turn that waits for prefill (its tier has no goal) goes at the latest after
/// its tier's own wait limit, however busy prefill still is.
#[tokio::test(start_paused = true)]
async fn a_seated_turn_held_for_prefill_goes_at_its_tiers_wait_limit() {
    let mut s = scheduler(kv_only_tables(), 100_000_000);
    let gate = s.dispatch_gate().unwrap();
    let worker = WorkerWithDpRank::new(1, 0);
    let (z, a) = (
        ctx_class("z", "bronze", "best_effort"),
        ctx("a", "silver", false),
    );
    offer(&mut s, "z1", &z, 1_000);
    gate.dispatched(&head("z1", &z), None);
    complete(&mut s, "z1", 1_000).await;
    offer(&mut s, "a1", &a, 1_000);
    gate.dispatched(&head("a1", &a), None);
    offer(&mut s, "z2", &z, 9_000);
    let fill = |s: &SessionScheduler, tag: &str| {
        let mut state = s.inner().state.lock();
        let now_s = state.secs(Instant::now());
        let queue = &mut state.forecast.as_mut().unwrap().queue;
        queue.set_workers(&[worker]);
        for i in 0..100 {
            queue.sent(&format!("{tag}{i}"), worker, 8_192, 0, 0, now_s);
        }
    };
    let held = |s: &SessionScheduler| {
        let hold = matches!(gate.check(&head("z2", &z)), DispatchDecision::Hold { .. });
        let state = s.inner().state.lock();
        assert!(state.table.get("z").unwrap().is_seated());
        assert_eq!(state.turns["z2"].held_by.get(), hold.then_some("prefill"));
        hold
    };
    assert!(!held(&s), "a free prefill worker");
    fill(&s, "p");
    assert!(held(&s));
    tokio::time::advance(Duration::from_secs(3_598)).await;
    fill(&s, "q");
    assert!(held(&s));
    tokio::time::advance(Duration::from_secs(2)).await;
    assert!(!held(&s), "past its wait limit");
}

#[tokio::test(start_paused = true)]
async fn a_promised_tiers_seated_turn_is_never_held_on_hot() {
    // Case E: HOT full of in-flight turns held every gold turn up to the gate's 10 s,
    // over its 8 s TTFT. Only bronze (no promise) waits.
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    seat_done(&mut s, gate.as_ref(), "g", "gold", 800).await;
    seat_done(&mut s, gate.as_ref(), "v", "silver", 800).await;
    seat_done(&mut s, gate.as_ref(), "z", "bronze", 800).await;
    // A third session's turn fills HOT.
    let w = ctx("w", "silver", false);
    seat_done(&mut s, gate.as_ref(), "w", "silver", 800).await;
    offer(&mut s, "w2", &w, 800);
    gate.dispatched(&head("w2", &w), None);
    let t0 = Instant::now();
    for (id, tier) in [("g", "gold"), ("v", "silver")] {
        let c = ctx(id, tier, false);
        let r = format!("{id}2");
        offer(&mut s, &r, &c, 800);
        assert_eq!(
            gate.check(&head(&r, &c)),
            DispatchDecision::go(None),
            "{tier} goes with HOT full"
        );
    }
    let z = ctx("z", "bronze", false);
    offer(&mut s, "z2", &z, 800);
    assert_eq!(
        gate.check(&head("z2", &z)),
        DispatchDecision::Hold {
            until: Some(t0 + Duration::from_secs(120))
        },
        "bronze, unpromised, still waits its tier's hold"
    );
}

#[tokio::test(start_paused = true)]
async fn a_fitting_bronze_waiter_seats_at_its_wait_limit_whatever_the_order() {
    // y, blocked on its own size, is not skipped: x waits behind it by order.
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let (y, x) = (ctx("y", "bronze", false), ctx("x", "bronze", false));
    offer(&mut s, "y1", &y, 950); // too big to fit: holds the head of bronze's order
    tokio::time::advance(Duration::from_secs(1)).await;
    offer(&mut s, "x1", &x, 100);
    let due = s.inner().state.lock().turns["x1"].due_at.unwrap();
    assert_eq!(
        gate.check(&head("x1", &x)),
        DispatchDecision::Hold {
            until: Some(due - crate::scheduler::FIT_AT_LIMIT_LEAD)
        },
        "behind y, asked again just before its due time"
    );
    tokio::time::advance(Duration::from_secs(3600) - Duration::from_millis(400)).await;
    assert_eq!(gate.check(&head("x1", &x)), DispatchDecision::go(None));
}

/// Plan speed bar: with 1,000 sessions waiting, classify and a gate check each stay under
/// 1 ms at p99 (release build; a debug build gets a looser bound). The lobby is the worst
/// case for the order check: 100 tenants over three tiers and two classes, every head
/// blocked on its KV size and so passed by skip-blocked-head.
#[tokio::test(start_paused = true)]
async fn classify_and_gate_stay_under_a_millisecond_at_p99_with_1000_waiters() {
    let c = m1();
    let mut s = scheduler(c, 200_000);
    let gate = s.dispatch_gate().unwrap();
    let tiers = ["gold", "silver", "bronze"];
    let ctx_of = |i: usize| {
        let tier = tiers[i % 3];
        let mut h = BTreeMap::new();
        h.insert(
            "x-dynamo-meta-tenant".to_owned(),
            vec![format!("t{}", i % 100)],
        );
        h.insert(
            "x-dynamo-meta-tenant-tier".to_owned(),
            vec![tier.to_owned()],
        );
        SessionContext::new(format!("s{i}"), None, None, None).with_agent_headers(Arc::new(h))
    };
    let p99 = |mut v: Vec<Duration>| {
        v.sort();
        v[v.len() * 99 / 100]
    };
    let mut classify_t = Vec::new();
    let mut waiting = Vec::new();
    for i in 0..1_050 {
        let c = ctx_of(i);
        let r = format!("r{i}");
        let t = std::time::Instant::now();
        offer(&mut s, &r, &c, 4_000 + (i % 7) * 500);
        classify_t.push(t.elapsed());
        if matches!(gate.check(&head(&r, &c)), DispatchDecision::Go { .. }) {
            gate.dispatched(&head(&r, &c), None);
        } else {
            waiting.push((r, c));
        }
    }
    // The sweep marks the KV-blocked heads.
    tokio::time::advance(Duration::from_secs(1)).await;
    s.tick();
    assert!(waiting.len() >= 1_000, "{} waiting", waiting.len());
    let mut check_t = Vec::new();
    for _ in 0..3 {
        for (r, c) in &waiting {
            let t = std::time::Instant::now();
            let d = gate.check(&head(r, c));
            check_t.push(t.elapsed());
            assert!(matches!(d, DispatchDecision::Hold { .. }));
        }
    }
    let bar = if cfg!(debug_assertions) {
        Duration::from_millis(20)
    } else {
        Duration::from_millis(1)
    };
    let (pc, pg) = (p99(classify_t), p99(check_t));
    // The once-a-second sweep re-marks every waiter: O(lobby), off the request path.
    tokio::time::advance(Duration::from_secs(1)).await;
    let t = std::time::Instant::now();
    s.tick();
    let sweep = t.elapsed();
    eprintln!("1000 waiters: classify p99 {pc:?}, gate check p99 {pg:?}, sweep {sweep:?}");
    assert!(pc < bar && pg < bar, "classify {pc:?}, check {pg:?}");
    assert!(sweep < bar * 50, "sweep {sweep:?}");
}

/// A head the gate let go, waiting on router room only (a
/// long-prefill slot), holds no one up: the session behind it is judged on its own checks.
/// Once the gate holds that head again (here on KV, taken by the session that went past it)
/// it holds its place again, so it is not overtaken for good; its dispatch clears the mark.
#[tokio::test(start_paused = true)]
async fn a_head_the_gate_let_go_holds_no_one_while_it_waits_on_the_router() {
    let mut c = kv_only();
    // No protect cap on gold: the holds here are the KV fit and the order.
    c.admission.fairness.within_tier.remove("gold");
    // Turns over 500 uncached tokens are long prefills: a's is, b's and n's are not.
    c.long_prompt_tokens = 500;
    let mut s = scheduler(c, 1_000);
    let gate = s.dispatch_gate().unwrap();
    let passed = |s: &SessionScheduler, id: &str| {
        s.inner()
            .state
            .lock()
            .table
            .get(id)
            .unwrap()
            .gate_passed
            .is_some()
    };
    let verdict = |s: &SessionScheduler, id: &str| {
        let state = s.inner().state.lock();
        let x = state.table.get(id).unwrap().clone();
        state.seat_verdict(&x, Instant::now())
    };
    let behind = |id: &str| Err(crate::admission::HoldReason::BehindEarlier { ahead: id.into() });
    let a = ctx("a", "gold", false);
    // b's one turn is its session's last: its end frees its seat and KV.
    let b = ctx("b", "gold", true);
    offer(&mut s, "a1", &a, 600);
    tokio::time::advance(Duration::from_secs(1)).await;
    offer(&mut s, "b1", &b, 450);
    // Before the gate has passed a, b waits behind it as before.
    assert!(is_hold(gate.check(&head("b1", &b))));
    assert_eq!(verdict(&s, "b"), behind("a"));
    // The gate lets a go; the router has no room for it yet (no dispatch).
    assert_eq!(gate.check(&head("a1", &a)), go());
    assert!(passed(&s, "a"));
    // In the router's same pass a still holds its place.
    assert!(is_hold(gate.check(&head("b1", &b))));
    assert_eq!(verdict(&s, "b"), behind("a"));
    // Still undispatched ROUTER_WAIT_PASS later, the router asks again: a waits on router
    // room only, and b is no longer held behind it: it fits, so it goes and seats.
    s.inner().state.lock().sweep_now(Instant::now());
    tokio::time::advance(crate::session::ROUTER_WAIT_PASS).await;
    assert!(
        s.inner().state.lock().sweep_now(Instant::now()),
        "the sweep wakes the gate when a turns passable"
    );
    assert_eq!(gate.check(&head("a1", &a)), go());
    assert_eq!(verdict(&s, "b"), Ok(()));
    assert_eq!(gate.check(&head("b1", &b)), go());
    gate.dispatched(&head("b1", &b), None);
    assert!(!passed(&s, "b"), "dispatch clears the mark");
    // The router asks about a again: b's seat took its room, so the gate holds it, and it
    // holds its place again: a newcomer waits behind it.
    assert!(is_hold(gate.check(&head("a1", &a))));
    assert!(!passed(&s, "a"), "a hold clears the mark");
    let n = ctx("n", "gold", false);
    offer(&mut s, "n1", &n, 10);
    assert!(is_hold(gate.check(&head("n1", &n))));
    assert_eq!(verdict(&s, "n"), behind("a"));
    // b ends; a fits and goes first, then n.
    finish(&mut s, "b1", 460).await;
    tokio::time::advance(Duration::from_secs(1)).await;
    s.tick();
    assert_eq!(gate.check(&head("a1", &a)), go());
    gate.dispatched(&head("a1", &a), None);
    assert!(!passed(&s, "a"));
    assert_eq!(gate.check(&head("n1", &n)), go());
}

/// Yielding its place is for a long prefill only: a short head the gate let go and the router
/// has not placed keeps its place, so the sessions behind it seat one by one on the busy
/// prefill.
#[tokio::test(start_paused = true)]
async fn a_short_head_the_gate_let_go_keeps_its_place() {
    let mut c = kv_only();
    c.admission.fairness.within_tier.remove("gold");
    c.long_prompt_tokens = 500;
    let mut s = scheduler(c, 1_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "gold", false);
    let b = ctx("b", "gold", false);
    offer(&mut s, "a1", &a, 400);
    tokio::time::advance(Duration::from_secs(1)).await;
    offer(&mut s, "b1", &b, 100);
    assert_eq!(gate.check(&head("a1", &a)), go());
    assert!(
        s.inner()
            .state
            .lock()
            .table
            .get("a")
            .unwrap()
            .gate_passed
            .is_none()
    );
    tokio::time::advance(crate::session::ROUTER_WAIT_PASS * 2).await;
    s.tick();
    assert!(is_hold(gate.check(&head("b1", &b))));
    let state = s.inner().state.lock();
    let x = state.table.get("b").unwrap().clone();
    assert_eq!(
        state.seat_verdict(&x, Instant::now()),
        Err(crate::admission::HoldReason::BehindEarlier { ahead: "a".into() })
    );
}

/// The gate marks only a long prefill it let go, never a short one.
#[tokio::test(start_paused = true)]
async fn only_a_long_head_the_gate_let_go_is_marked() {
    for (isl, want) in [(600, true), (100, false)] {
        let mut c = kv_only();
        c.admission.fairness.within_tier.remove("gold");
        c.long_prompt_tokens = 500;
        let mut s = scheduler(c, 10_000);
        let gate = s.dispatch_gate().unwrap();
        let a = ctx("a", "gold", false);
        offer(&mut s, "a1", &a, isl);
        assert_eq!(gate.check(&head("a1", &a)), go());
        let marked = s
            .inner()
            .state
            .lock()
            .table
            .get("a")
            .unwrap()
            .gate_passed
            .is_some();
        assert_eq!(marked, want, "isl {isl}");
    }
}
