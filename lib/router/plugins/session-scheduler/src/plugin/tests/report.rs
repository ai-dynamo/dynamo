// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! On-time judgement and the reported views.

use super::*;

/// Gold's (judged, missed) over the last `span_s` as steering reads it now.
fn gold_window(s: &SessionScheduler, span_s: f64) -> (usize, usize) {
    let state = s.inner().state.lock();
    let now_s = state.secs(Instant::now());
    state
        .steering
        .window("gold", "standard")
        .map_or((0, 0), |w| w.count(now_s, span_s))
}

#[tokio::test(start_paused = true)]
async fn steering_sees_a_stuck_gold_turn_at_its_ttft_deadline_not_at_its_refusal() {
    // Turns are judged by arrival; no first token within 8 s is a miss.
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    seat_done(&mut s, gate.as_ref(), "a", "silver", 900).await;
    let g = ctx("g", "gold", false);
    offer(&mut s, "g1", &g, 900);
    assert!(matches!(
        gate.check(&head("g1", &g)),
        DispatchDecision::Hold { .. }
    ));
    tokio::time::advance(Duration::from_secs(5)).await;
    assert_eq!(gold_window(&s, 300.0), (0, 0), "before its deadline");
    tokio::time::advance(Duration::from_secs(10)).await;
    assert_eq!(
        gold_window(&s, 300.0),
        (1, 1),
        "15 s after arrival, still waiting, long before the 600 s refusal"
    );
}

#[tokio::test(start_paused = true)]
async fn a_refused_turn_and_its_served_retry_are_one_turn_for_steering() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    seat_done(&mut s, gate.as_ref(), "a", "silver", 900).await;
    let g = ctx("g", "gold", false);
    offer(&mut s, "g1", &g, 900);
    tokio::time::advance(Duration::from_secs(601)).await;
    refuse(&mut s, "g1").await;
    // The client retries; room frees; the retry is served.
    s.inner()
        .state
        .lock()
        .table
        .update("a", |x| x.state = SeatState::Ended);
    offer(&mut s, "g2", &g, 900);
    gate.dispatched(&head("g2", &g), None);
    s.on_event(ClassifyEvent::Responding {
        request_id: "g2".into(),
        worker: WorkerWithDpRank::new(1, 0),
        at: Instant::now(),
    })
    .await;
    s.on_event(ClassifyEvent::Completed {
        request_id: "g2".into(),
        worker: WorkerWithDpRank::new(1, 0),
        context_tokens: Some(1000),
        finish_reason: None,
        at: Instant::now(),
    })
    .await;
    assert_eq!(gold_window(&s, 1800.0), (1, 1), "one late turn, not two");
}

/// Event delivery lags under load: a turn is judged by each event's `at`, not by when the event
/// reaches the plugin. Here the first token came 1 s after the offer and the last 1 s later
/// (101 tokens: ITL 10 ms, under standard's 40 ms), but both events arrive 20 s late, past
/// gold's 8 s TTFT.
#[tokio::test(start_paused = true)]
async fn a_late_event_is_judged_by_its_at_not_its_arrival() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let g = ctx("g", "gold", false);
    let t0 = Instant::now();
    offer(&mut s, "g1", &g, 100);
    gate.dispatched(&head("g1", &g), None);
    tokio::time::advance(Duration::from_secs(20)).await;
    for e in [
        ClassifyEvent::Responding {
            request_id: "g1".into(),
            worker: WorkerWithDpRank::new(1, 0),
            at: t0 + Duration::from_secs(1),
        },
        ClassifyEvent::Completed {
            request_id: "g1".into(),
            worker: WorkerWithDpRank::new(1, 0),
            context_tokens: Some(201),
            finish_reason: None,
            at: t0 + Duration::from_secs(2),
        },
    ] {
        s.on_event(e).await;
    }
    let r = s.report();
    let row = r.row("gold", "standard").unwrap();
    assert_eq!(row.offered_turns, Some(1.0));
    assert_eq!(row.admitted_turns, Some(1.0));
    let ttft = row.ttft_mean_s.unwrap();
    assert!((ttft - 1.0).abs() < 1e-6, "ttft {ttft}");
    let itl = row.itl_mean_s.unwrap();
    assert!((itl - 0.01).abs() < 1e-6, "itl {itl}");
}

#[tokio::test(start_paused = true)]
async fn the_admitted_view_clocks_a_turn_from_when_its_family_was_let_in() {
    // 20 s waiting for a seat is late to the user, but not to the family once let in.
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let g = ctx("g", "gold", false);
    offer(&mut s, "g1", &g, 100);
    tokio::time::advance(Duration::from_secs(20)).await;
    gate.dispatched(&head("g1", &g), None);
    for e in [
        ClassifyEvent::Responding {
            request_id: "g1".into(),
            worker: WorkerWithDpRank::new(1, 0),
            at: Instant::now(),
        },
        ClassifyEvent::Completed {
            request_id: "g1".into(),
            worker: WorkerWithDpRank::new(1, 0),
            context_tokens: Some(101),
            finish_reason: None,
            at: Instant::now(),
        },
    ] {
        s.on_event(e).await;
    }
    let r = s.report();
    let row = r.row("gold", "standard").unwrap();
    assert_eq!(row.offered_turns, Some(0.0));
    assert_eq!(row.admitted_turns, Some(1.0));
    assert_eq!(row.offered_families, Some(0.0));
    assert_eq!(row.admitted_families, Some(1.0));
}

/// Let in is the gate's decision that held until the turn was sent: a later hold voids an
/// earlier one, and the wait in the router's queue after it counts against the turn.
#[tokio::test(start_paused = true)]
async fn let_in_is_the_gates_last_decision_not_the_dispatch() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let (a, b) = (ctx("a", "gold", false), ctx("b", "gold", false));
    let after = async |secs| tokio::time::advance(Duration::from_secs(secs)).await;
    let go = DispatchDecision::go(None);
    let t0 = Instant::now();
    offer(&mut s, "b1", &b, 800);
    assert_eq!(gate.check(&head("b1", &b)), go);
    // Another family takes the room before the router sends b's turn.
    offer(&mut s, "a1", &a, 800);
    gate.dispatched(&head("a1", &a), None);
    after(5).await;
    assert_ne!(gate.check(&head("b1", &b)), go);
    complete(&mut s, "a1", 800).await;
    s.inner()
        .state
        .lock()
        .table
        .update("a", |s| s.state = SeatState::Ended);
    after(5).await;
    assert_eq!(gate.check(&head("b1", &b)), go);
    after(9).await;
    gate.dispatched(&head("b1", &b), None);
    let let_in = |id: &str| s.inner().state.lock().table.get(id).unwrap().let_in_at;
    assert_eq!(let_in("b"), Some(t0 + Duration::from_secs(10)));
    first_token(&mut s, "b1").await;
    complete(&mut s, "b1", 801).await;
    let r = s.report();
    // a on time; b's first token came 9 s after it was let in, over gold's 8 s.
    assert_eq!(r.row("gold", "standard").unwrap().admitted_turns, Some(0.5));
}

/// A refused turn is late in the admitted views only when its family was let in before.
#[tokio::test(start_paused = true)]
async fn a_refused_turn_of_an_admitted_family_is_late() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let row = |s: &SessionScheduler| {
        let r = s.report();
        let row = r.row("gold", "standard").unwrap();
        (row.offered_turns, row.admitted_turns, row.admitted_families)
    };
    // Never let in: only the offered views see the refusal.
    let b = ctx("b", "gold", false);
    offer(&mut s, "b1", &b, 100);
    refuse(&mut s, "b1").await;
    assert_eq!(row(&s), (Some(0.0), None, None));
    let a = ctx("a", "gold", false);
    offer(&mut s, "a1", &a, 100);
    gate.dispatched(&head("a1", &a), None);
    first_token(&mut s, "a1").await;
    complete(&mut s, "a1", 101).await;
    assert_eq!(row(&s), (Some(0.5), Some(1.0), Some(1.0)));
    offer(&mut s, "a2", &a, 100);
    refuse(&mut s, "a2").await;
    assert_eq!(row(&s), (Some(1.0 / 3.0), Some(0.5), Some(0.0)));
}

#[tokio::test(start_paused = true)]
async fn finished_and_refused_turns_land_in_the_windows() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "gold", false);
    let b = ctx("b", "gold", false);
    offer(&mut s, "a1", &a, 800);
    gate.dispatched(&head("a1", &a), None);
    offer(&mut s, "b1", &b, 800);
    s.on_event(ClassifyEvent::Responding {
        request_id: "a1".into(),
        worker: WorkerWithDpRank::new(1, 0),
        at: Instant::now(),
    })
    .await;
    tokio::time::advance(Duration::from_secs(601)).await;
    refuse(&mut s, "b1").await;
    s.on_event(ClassifyEvent::Completed {
        request_id: "a1".into(),
        worker: WorkerWithDpRank::new(1, 0),
        context_tokens: Some(801),
        finish_reason: None,
        at: Instant::now(),
    })
    .await;
    let state = s.inner().state.lock();
    let w = state.steering.window("gold", "standard").unwrap();
    let now_s = state.secs(Instant::now());
    assert_eq!(w.count(now_s, 1000.0), (2, 1), "a on time, b refused");
}

#[tokio::test(start_paused = true)]
async fn the_report_shows_four_views_throughput_and_goodput() {
    let mut s = scheduler(kv_only(), 1_000_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "gold", false);
    offer(&mut s, "a1", &a, 100);
    tokio::time::advance(Duration::from_secs(5)).await;
    gate.dispatched(&head("a1", &a), None);
    s.on_event(ClassifyEvent::Responding {
        request_id: "a1".into(),
        worker: WorkerWithDpRank::new(1, 0),
        at: Instant::now(),
    })
    .await;
    tokio::time::advance(Duration::from_secs(1)).await;
    s.on_event(ClassifyEvent::Completed {
        request_id: "a1".into(),
        worker: WorkerWithDpRank::new(1, 0),
        context_tokens: Some(150),
        finish_reason: None,
        at: Instant::now(),
    })
    .await;
    let r = s.report();
    let g = r.row("gold", "standard").unwrap();
    assert_eq!(g.offered_turns, Some(1.0));
    assert_eq!(g.admitted_turns, Some(1.0));
    assert_eq!(g.offered_families, Some(1.0));
    assert_eq!(g.admitted_families, Some(1.0));
    assert_eq!(g.wait_for_seat_max_s, 5.0);
    assert!(g.goodput_tok_s > 0.0 && (g.goodput_tok_s - g.throughput_tok_s).abs() < 1e-9);
}
