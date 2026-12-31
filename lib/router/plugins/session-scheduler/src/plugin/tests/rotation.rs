// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rotation: a seat goes to a waiter at its family's stopping point.

use super::*;

#[tokio::test(start_paused = true)]
async fn a_rotated_session_leaves_the_lobby_books_nothing_and_resumes_from_its_next_turn() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    seat_done(&mut s, gate.as_ref(), "a", "silver", 800).await;
    let b = ctx("b", "silver", false);
    offer(&mut s, "b1", &b, 800);
    assert!(matches!(
        gate.check(&head("b1", &b)),
        DispatchDecision::Hold { .. }
    ));
    tokio::time::advance(Duration::from_secs(121)).await;
    s.tick();
    {
        let state = s.inner().state.lock();
        assert_eq!(state.table.get("a").unwrap().state, SeatState::Paused);
        assert_eq!(
            state.table.lobby_len(),
            1,
            "only b waits; a paused is not in the lobby"
        );
        assert_eq!(
            state.table.booked(),
            (0, 0),
            "with no DRAM tier, a paused session's KV is not kept, so it books nothing"
        );
    }
    assert_eq!(gate.check(&head("b1", &b)), DispatchDecision::go(None));
    gate.dispatched(&head("b1", &b), None);
    // a's next turn re-enters the lobby from its arrival and is never refused.
    tokio::time::advance(Duration::from_secs(7)).await;
    let a = ctx("a", "silver", false);
    let r = offer(&mut s, "a2", &a, 850);
    assert_eq!(r.due_at(), None);
    let state = s.inner().state.lock();
    let sa = state.table.get("a").unwrap();
    assert_eq!(sa.state, SeatState::Lobby);
    assert!(sa.resumed);
    assert_eq!(sa.arrived, r.ingress_at());
    assert_eq!(sa.queued_since, Some(r.ingress_at()));
}

/// Every rotation unseat line in the seat log names the rotation's
/// reason (`rotate`, `RotateWhy::name`), for each of its reasons, with the family
/// parked as one. `why` stays the
/// rotation's seat event, which cannot tell `share` from `yield`; no other line has it.
#[tokio::test(start_paused = true)]
async fn every_rotation_unseat_names_its_reason() {
    use crate::fairness::{RotateWhy, Rotation, StopBy};
    let all = [
        RotateWhy::Slice,
        RotateWhy::SliceFloor,
        RotateWhy::Gone,
        RotateWhy::Share,
        RotateWhy::Yield,
    ];
    for why in all {
        let dir =
            std::env::temp_dir().join(format!("ss-rotate-{}-{}", std::process::id(), why.name()));
        let _ = std::fs::remove_dir_all(&dir);
        let c = kv_only();
        let mut s = scheduler(c, 100_000).with_log(crate::decision_log::DecisionLog::in_dir(&dir));
        let gate = s.dispatch_gate().unwrap();
        seat_done(&mut s, gate.as_ref(), "a", "silver", 100).await;
        let m = sub("a:s1", "a", "silver");
        offer(&mut s, "s1", &m, 20);
        gate.dispatched(&head("s1", &m), None);
        finish(&mut s, "s1", 20).await;
        s.inner().state.lock().apply_rotations_for_test(
            &[Rotation {
                session: "a".to_owned(),
                for_tier: "silver".to_owned(),
                why,
                stop: StopBy::Hint,
            }],
            Instant::now(),
        );
        drop(gate);
        drop(s);
        let lines: Vec<serde_json::Value> =
            std::fs::read_to_string(dir.join("scheduler.seat.jsonl"))
                .unwrap()
                .lines()
                .map(|l| serde_json::from_str(l).unwrap())
                .collect();
        let case = why.name();
        let root = lines
            .iter()
            .find(|l| l["event"] == "unseat" && l["session"] == "a")
            .unwrap_or_else(|| panic!("{case}: no unseat line"));
        assert_eq!(root["rotate"], why.name(), "{case}");
        assert_eq!(root["why"], why.event(), "{case}");
        assert_eq!(root["stop_by"], "hint", "{case}");
        let member = lines
            .iter()
            .find(|l| l["event"] == "unseat" && l["session"] == "a:s1");
        let member = member.unwrap_or_else(|| panic!("{case}: member parked"));
        assert_eq!(member["why"], "family_parked", "{case}");
        assert_eq!(member["rotate"], why.name(), "{case}");
        let others = lines.iter().filter(|l| l.get("rotate").is_some()).count();
        assert_eq!(others, 2, "{case}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

fn ctx_hinted(session: &str, tier: &str, think_s: f64) -> SessionContext {
    let mut h = BTreeMap::new();
    h.insert(
        "x-dynamo-meta-tenant-tier".to_owned(),
        vec![tier.to_owned()],
    );
    h.insert(
        crate::inputs::NEXT_REQUEST_HEADER.to_owned(),
        vec![(1_000.0 * think_s).to_string()],
    );
    SessionContext::new(session.into(), None, None, None).with_agent_headers(Arc::new(h))
}

#[tokio::test(start_paused = true)]
async fn the_cycle_counts_stopping_points_not_requests_and_rotates_only_at_one() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    // Nine requests of one burst (short think), then one that is a stopping point.
    for i in 0..10 {
        let think = if i == 9 { 45.0 } else { 2.0 };
        let a = ctx_hinted("a", "silver", think);
        let r = format!("a{i}");
        offer(&mut s, &r, &a, 100);
        gate.dispatched(&head(&r, &a), None);
        s.on_event(ClassifyEvent::Completed {
            request_id: r,
            worker: WorkerWithDpRank::new(1, 0),
            context_tokens: Some(800),
            finish_reason: None,
            at: Instant::now(),
        })
        .await;
        let state = s.inner().state.lock();
        let sa = state.table.get("a").unwrap();
        assert_eq!(sa.stops_since_seat, u32::from(i == 9));
        assert_eq!(sa.at_stop, i == 9);
    }
    // Mid-turn with a full slice (8 stopping points): no rotation until the seat is idle 120 s.
    s.inner().state.lock().table.update("a", |x| {
        x.stops_since_seat = 8;
        x.at_stop = false;
    });
    let b = ctx("b", "silver", false);
    offer(&mut s, "b1", &b, 800);
    assert!(is_hold(gate.check(&head("b1", &b))), "short of seats");
    tokio::time::advance(Duration::from_secs(150)).await;
    s.inner().state.lock().table.update("a", |x| {
        x.last_request_end = Some(Instant::now() - Duration::from_secs(60));
        x.family_last_end = x.last_request_end;
    });
    s.tick();
    assert_eq!(
        s.inner().state.lock().table.get("a").unwrap().state,
        SeatState::Seated
    );
    tokio::time::advance(Duration::from_secs(61)).await;
    s.tick();
    assert_eq!(
        s.inner().state.lock().table.get("a").unwrap().state,
        SeatState::Paused,
        "a seat idle 120 s is a stopping point and counts as one"
    );
}

#[tokio::test(start_paused = true)]
async fn rotation_keeps_its_pace() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    for id in ["a", "b", "c"] {
        seat_done(&mut s, gate.as_ref(), id, "silver", 300).await;
    }
    for id in ["w1", "w2", "w3"] {
        let w = ctx(id, "silver", false);
        offer(&mut s, &format!("{id}-1"), &w, 900);
    }
    let w1 = ctx("w1", "silver", false);
    assert!(is_hold(gate.check(&head("w1-1", &w1))), "short of seats");
    let paused = |s: &SessionScheduler| {
        s.inner()
            .state
            .lock()
            .table
            .iter()
            .filter(|x| x.state == SeatState::Paused)
            .count()
    };
    tokio::time::advance(Duration::from_secs(121)).await;
    s.tick();
    assert_eq!(
        paused(&s),
        1,
        "three waiters with 480 s left need one per look"
    );
    tokio::time::advance(Duration::from_secs(1)).await;
    s.tick();
    assert_eq!(paused(&s), 1, "the next look is check_s later");
    tokio::time::advance(Duration::from_secs(4)).await;
    s.tick();
    assert_eq!(paused(&s), 2);
    tokio::time::advance(Duration::from_secs(5)).await;
    s.tick();
    assert_eq!(paused(&s), 3);
}

/// A seat rotates only while its tier
/// is short of seats: the last verdict on one of its waiters was a hold a freed seat
/// relieves. A waiter that waited long but was never held for seats rotates nothing; a
/// seat for a waiter clears it.
#[tokio::test(start_paused = true)]
async fn a_seat_rotates_only_once_a_waiter_is_held_for_seats() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    for id in ["a", "b", "c"] {
        seat_done(&mut s, gate.as_ref(), id, "silver", 300).await;
    }
    let w = ctx("w", "silver", false);
    offer(&mut s, "w-1", &w, 500);
    tokio::time::advance(Duration::from_secs(121)).await;
    s.tick();
    assert!(paused(&s).is_empty(), "waited 121 s, never held: not short");
    // TOTAL room .95 x 1,000 less 900 booked: held for seats, so silver is short.
    assert!(is_hold(gate.check(&head("w-1", &w))));
    tokio::time::advance(Duration::from_secs(5)).await;
    s.tick();
    assert_eq!(paused(&s).len(), 1);
    // Still held for seats (350 free): short until it seats, one seat per look.
    assert!(is_hold(gate.check(&head("w-1", &w))));
    tokio::time::advance(Duration::from_secs(5)).await;
    s.tick();
    assert_eq!(paused(&s).len(), 2);
    assert_eq!(gate.check(&head("w-1", &w)), go());
    tokio::time::advance(Duration::from_secs(5)).await;
    s.tick();
    assert_eq!(paused(&s).len(), 2, "seated: no longer short");
}

/// A seat whose next turn has arrived is never rotated out, however long the turn before it
/// has been over: neither for its own turn nor for a seated sub-agent's.
#[tokio::test(start_paused = true)]
async fn a_seat_with_a_turn_waiting_to_be_sent_is_not_rotated_out() {
    for member_waits in [false, true] {
        let mut s = scheduler(kv_only(), 1_000);
        let gate = s.dispatch_gate().unwrap();
        let m = sub("a:s1", "a", "silver");
        for id in ["a", "b", "c"] {
            seat_done(&mut s, gate.as_ref(), id, "silver", 280).await;
            if id == "a" {
                offer(&mut s, "s1", &m, 20);
                gate.dispatched(&head("s1", &m), None);
                finish(&mut s, "s1", 20).await;
            }
        }
        let w = ctx("w", "silver", false);
        offer(&mut s, "w-1", &w, 500);
        tokio::time::advance(Duration::from_secs(121)).await;
        assert!(is_hold(gate.check(&head("w-1", &w))));
        // The longest seated family is a, and its next turn is here.
        if member_waits {
            offer(&mut s, "s2", &m, 20);
        } else {
            offer(&mut s, "a-2", &ctx("a", "silver", false), 280);
        }
        s.tick();
        assert_eq!(paused(&s), ["b"], "{member_waits}");
    }
}

/// A family whose only turn was cut off after it was sent (the client left, or its worker
/// failed) can give its seat to a waiter like any other that has been idle.
#[tokio::test(start_paused = true)]
async fn a_family_whose_first_turn_was_cut_off_rotates_out() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "silver", false);
    offer(&mut s, "a-1", &a, 800);
    gate.dispatched(&head("a-1", &a), None);
    cancel(&mut s, "a-1").await;
    let w = ctx("w", "silver", false);
    offer(&mut s, "w-1", &w, 800);
    assert!(is_hold(gate.check(&head("w-1", &w))));
    // Under two minutes idle it is not at a stopping point.
    pass(&s, 110).await;
    assert!(paused(&s).is_empty());
    // The waiter has waited past half its bound, so one stopping point is enough.
    for _ in 0..40 {
        assert!(is_hold(gate.check(&head("w-1", &w))));
        pass(&s, 5).await;
        if !paused(&s).is_empty() {
            break;
        }
    }
    assert_eq!(paused(&s), ["a"]);
}

/// A waiter held for HOT (turns in flight fill HBM, TOTAL has room) may get in as soon as one of
/// them ends, so no seat rotates at first. When the hold lasts, the seated families keep HBM full,
/// and one of them gives up its seat.
#[tokio::test(start_paused = true)]
async fn a_hold_by_the_running_turns_asks_for_a_seat_once_it_lasts() {
    let mut s = scheduler_dram(kv_only(), 1_000, 10_000);
    let gate = s.dispatch_gate().unwrap();
    // a: seated and at a stopping point (60 s think hinted), so it could be parked.
    let a = ctx_hinted("a", "silver", 60.0);
    offer(&mut s, "a-1", &a, 100);
    gate.dispatched(&head("a-1", &a), None);
    finish(&mut s, "a-1", 100).await;
    // b and c in flight: 600 of HOT booked.
    for id in ["b", "c"] {
        let c = ctx(id, "silver", false);
        let r = format!("{id}-1");
        offer(&mut s, &r, &c, 300);
        gate.dispatched(&head(&r, &c), None);
    }
    let w = ctx("w", "silver", false);
    offer(&mut s, "w-1", &w, 500);
    match gate.check(&head("w-1", &w)) {
        DispatchDecision::Hold { .. } => {}
        d => panic!("w should be held for HOT, got {d:?}"),
    }
    assert!(
        s.inner().state.lock().table.get("a").unwrap().at_stop,
        "a is at a stopping point"
    );
    tokio::time::advance(Duration::from_secs(5)).await;
    s.tick();
    assert!(paused(&s).is_empty(), "it may pass by itself");
    // Past half the 600 s limit, when silver's cycle takes one stopping point.
    tokio::time::advance(Duration::from_secs(296)).await;
    s.tick();
    assert_eq!(paused(&s), ["a"]);
}

/// A request arriving ends the family's stopping point, so a seat with a
/// request waiting is never parked as if between bursts.
#[tokio::test(start_paused = true)]
async fn a_request_arriving_ends_the_familys_stopping_point() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx_hinted("a", "silver", 60.0);
    offer(&mut s, "a-1", &a, 300);
    gate.dispatched(&head("a-1", &a), None);
    finish(&mut s, "a-1", 300).await;
    let at_stop = |s: &SessionScheduler| s.inner().state.lock().table.get("a").unwrap().at_stop;
    assert!(at_stop(&s));
    for id in ["b", "c"] {
        seat_done(&mut s, gate.as_ref(), id, "silver", 300).await;
    }
    offer(&mut s, "a-2", &a, 300);
    assert!(!at_stop(&s), "a's next request arrived");
    let w = ctx("w", "silver", false);
    offer(&mut s, "w-1", &w, 500);
    assert!(is_hold(gate.check(&head("w-1", &w))));
    tokio::time::advance(Duration::from_secs(5)).await;
    s.tick();
    assert!(!paused(&s).contains(&"a".to_owned()), "a is mid-burst");
}

/// A subagent of `parent` whose requests hint a next think of `think_s`.
fn sub_hinted(session: &str, parent: &str, tier: &str, think_s: f64) -> SessionContext {
    let mut h = BTreeMap::new();
    h.insert(
        "x-dynamo-meta-tenant-tier".to_owned(),
        vec![tier.to_owned()],
    );
    h.insert(
        crate::inputs::NEXT_REQUEST_HEADER.to_owned(),
        vec![(1_000.0 * think_s).to_string()],
    );
    SessionContext::new(session.into(), Some(parent.into()), None, None)
        .with_agent_headers(Arc::new(h))
}

/// One request of `who`, let go and finished.
async fn run_request(
    s: &mut SessionScheduler,
    gate: &dyn DispatchGate,
    request: &str,
    who: &SessionContext,
) {
    offer(s, request, who, 10);
    assert_eq!(gate.check(&head(request, who)), go());
    gate.dispatched(&head(request, who), None);
    finish(s, request, 60).await;
}

/// With no pause and no hint, every 64th request is a stopping point.
#[tokio::test(start_paused = true)]
async fn every_max_requests_th_request_is_a_stopping_point() {
    let max = m1().admission.fairness.max_requests;
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx_hinted("a", "silver", 2.0);
    for i in 1..=130u32 {
        run_request(&mut s, gate.as_ref(), &format!("a{i}"), &a).await;
        let state = s.inner().state.lock();
        let sa = state.table.get("a").unwrap();
        assert_eq!(sa.stops_since_seat, i / max, "request {i}");
        assert_eq!(sa.at_stop, i % max == 0);
    }
}

/// Stopping points are judged per family. A busy
/// family is parked as one at its next stopping point, never between the requests of a
/// burst; a subagent that never pauses gives one at the family's 64th request.
#[tokio::test(start_paused = true)]
async fn a_busy_family_is_parked_at_its_next_stopping_point() {
    for hinted in [true, false] {
        let mut s = scheduler(kv_only(), 1_000);
        let gate = s.dispatch_gate().unwrap();
        seat_done(&mut s, gate.as_ref(), "r", "silver", 300).await;
        s.inner()
            .state
            .lock()
            .table
            .update("r", |x| x.requests_since_stop = 0);
        // The subagent is in the middle of a burst (2 s thinks).
        let a = sub_hinted("r:a", "r", "silver", 2.0);
        offer(&mut s, "a0", &a, 50);
        assert_eq!(gate.check(&head("a0", &a)), go());
        gate.dispatched(&head("a0", &a), None);
        // 350 booked of 950: a 700 waiter is held for seats.
        let w = ctx("w", "silver", false);
        offer(&mut s, "w-1", &w, 700);
        tokio::time::advance(Duration::from_secs(121)).await;
        assert!(is_hold(gate.check(&head("w-1", &w))));
        s.tick();
        assert!(paused(&s).is_empty(), "a request of the family is open");
        // Its request ends mid-burst.
        finish(&mut s, "a0", 60).await;
        tokio::time::advance(Duration::from_secs(5)).await;
        s.tick();
        assert!(paused(&s).is_empty(), "mid-burst: not a stopping point");
        if hinted {
            // A long think hinted with nothing open: the family's stopping point.
            let stop = sub_hinted("r:a", "r", "silver", 45.0);
            run_request(&mut s, gate.as_ref(), "a1", &stop).await;
        } else {
            // Never pausing: the family's 64th request since its last stopping point.
            for i in 1..64 {
                let at_stop = s.inner().state.lock().table.get("r").unwrap().at_stop;
                assert!(!at_stop, "request {i}");
                run_request(&mut s, gate.as_ref(), &format!("a{i}"), &a).await;
            }
        }
        assert!(s.inner().state.lock().table.get("r").unwrap().at_stop);
        // Found at the next look, with no new request needed.
        tokio::time::advance(Duration::from_secs(5)).await;
        s.tick();
        assert_eq!(paused(&s), ["r", "r:a"]);
        // The stats name the rule: the hinted long think, or the request count.
        let by = if hinted { "gap" } else { "max_requests" };
        assert_eq!(s.stats().stopping_points, BTreeMap::from([(by, 1)]));
        assert_eq!(s.stats().rotations_by_stop, BTreeMap::from([(by, 1)]));
        // The freed room seats the waiter.
        assert_eq!(gate.check(&head("w-1", &w)), go());
    }
}

/// A subagent of `parent` that sends the stopping-point hint (`stop`) and a next think.
fn sub_stop(session: &str, parent: &str, tier: &str, stop: bool, think_s: f64) -> SessionContext {
    let mut h = BTreeMap::new();
    h.insert(
        "x-dynamo-meta-tenant-tier".to_owned(),
        vec![tier.to_owned()],
    );
    h.insert(
        crate::inputs::NEXT_REQUEST_HEADER.to_owned(),
        vec![(1_000.0 * think_s).to_string()],
    );
    h.insert(
        crate::inputs::STOPPING_POINT_HEADER.to_owned(),
        vec![stop.to_string()],
    );
    SessionContext::new(session.into(), Some(parent.into()), None, None)
        .with_agent_headers(Arc::new(h))
}

/// Once a session sends the stopping-point hint, only `true` makes a stopping point: a
/// long hinted think sent with `false` does not. The stats count the stopping point and the
/// rotation it allowed under `hint`.
#[tokio::test(start_paused = true)]
async fn the_stopping_point_hint_is_the_only_gap_rule_once_sent_and_is_counted() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    seat_done(&mut s, gate.as_ref(), "r", "silver", 300).await;
    s.inner()
        .state
        .lock()
        .table
        .update("r", |x| x.requests_since_stop = 0);
    let a = sub_stop("r:a", "r", "silver", false, 2.0);
    offer(&mut s, "a0", &a, 50);
    assert_eq!(gate.check(&head("a0", &a)), go());
    gate.dispatched(&head("a0", &a), None);
    let w = ctx("w", "silver", false);
    offer(&mut s, "w-1", &w, 700);
    tokio::time::advance(Duration::from_secs(121)).await;
    assert!(is_hold(gate.check(&head("w-1", &w))));
    s.tick();
    finish(&mut s, "a0", 60).await;
    let at_stop = |s: &SessionScheduler| s.inner().state.lock().table.get("r").unwrap().at_stop;
    let long_false = sub_stop("r:a", "r", "silver", false, 45.0);
    run_request(&mut s, gate.as_ref(), "a1", &long_false).await;
    assert!(
        !at_stop(&s),
        "a 45 s think sent with false is no stopping point"
    );
    tokio::time::advance(Duration::from_secs(5)).await;
    s.tick();
    assert!(paused(&s).is_empty());
    let stop = sub_stop("r:a", "r", "silver", true, 1.0);
    run_request(&mut s, gate.as_ref(), "a2", &stop).await;
    assert!(at_stop(&s));
    assert_eq!(s.stats().stopping_points, BTreeMap::from([("hint", 1)]));
    tokio::time::advance(Duration::from_secs(5)).await;
    s.tick();
    assert_eq!(paused(&s), ["r", "r:a"]);
    assert_eq!(s.stats().rotations_by_stop, BTreeMap::from([("hint", 1)]));
}

/// A gap counts only while no request of the family is open. The root's
/// long think while its subagent works is no stopping point; the subagent's, once nothing
/// is open, is.
#[tokio::test(start_paused = true)]
async fn a_members_open_request_stops_a_gap_from_counting() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let stops = |s: &SessionScheduler| {
        let state = s.inner().state.lock();
        let r = state.table.get("r").unwrap();
        (r.at_stop, r.stops_since_seat)
    };
    let r = ctx_hinted("r", "silver", 45.0);
    run_request(&mut s, gate.as_ref(), "r1", &r).await;
    assert_eq!(stops(&s), (true, 1), "nothing open: a stopping point");
    let a = sub_hinted("r:a", "r", "silver", 2.0);
    offer(&mut s, "a1", &a, 10);
    assert_eq!(gate.check(&head("a1", &a)), go());
    gate.dispatched(&head("a1", &a), None);
    run_request(&mut s, gate.as_ref(), "r2", &r).await;
    assert_eq!(stops(&s), (false, 1), "a member's request is open");
    finish(&mut s, "a1", 60).await;
    assert_eq!(
        stops(&s),
        (false, 1),
        "a short think after the last open request"
    );
    let long = sub_hinted("r:a", "r", "silver", 45.0);
    run_request(&mut s, gate.as_ref(), "a2", &long).await;
    assert_eq!(stops(&s), (true, 2));
}

#[tokio::test(start_paused = true)]
async fn host_ticks_alone_rotate_seats() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    for id in ["a", "b", "c"] {
        seat_done(&mut s, gate.as_ref(), id, "silver", 300).await;
    }
    for id in ["w1", "w2", "w3"] {
        let w = ctx(id, "silver", false);
        offer(&mut s, &format!("{id}-1"), &w, 900);
        // The router asks the gate about each queued head.
        assert!(is_hold(gate.check(&head(&format!("{id}-1"), &w))));
    }
    tick_as_host(&mut s, Duration::from_secs(130)).await;
    let state = s.inner().state.lock();
    let paused = state
        .table
        .iter()
        .filter(|x| x.state == SeatState::Paused)
        .count();
    assert!(paused >= 1, "rotation ran on ticks alone");
}
