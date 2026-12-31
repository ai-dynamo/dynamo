// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A parent and its sub-agents hold one seat and one place.

use super::*;

/// `sub` on its last request.
fn sub_final(session: &str, parent: &str, tier: &str) -> SessionContext {
    let headers = sub(session, parent, tier).agent_headers().clone();
    SessionContext::new(session.into(), Some(parent.into()), Some(true), None)
        .with_agent_headers(Arc::new(headers))
}

/// Mark seated `id` parked, as a rotation does.
fn park(s: &SessionScheduler, id: &str) {
    s.inner().state.lock().table.update(id, |x| {
        x.state = SeatState::Paused;
    });
}

/// Family root `r` with member `m` (both served once, then parked by a
/// rotation), `a` busy with 800 of the 1000 tokens, then `m`'s next turn `m2` (300, does
/// not fit) brings `r` back to the lobby, and `c` (50, fits) arrives behind it. `c` waits
/// behind `r` (`behind_earlier`): `r` holds its place while its family has a request.
async fn stale_head_setup() -> (SessionScheduler, Arc<dyn DispatchGate>, SessionContext) {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let r = ctx("r", "silver", false);
    let m = sub("m", "r", "silver");
    offer(&mut s, "r1", &r, 100);
    assert_eq!(gate.check(&head("r1", &r)), go());
    gate.dispatched(&head("r1", &r), None);
    finish(&mut s, "r1", 100).await;
    offer(&mut s, "m1", &m, 100);
    assert_eq!(gate.check(&head("m1", &m)), go());
    gate.dispatched(&head("m1", &m), None);
    finish(&mut s, "m1", 100).await;
    for id in ["r", "m"] {
        s.inner()
            .state
            .lock()
            .table
            .update(id, |x| x.state = SeatState::Paused);
    }
    let a = ctx("a", "silver", false);
    offer(&mut s, "a1", &a, 800);
    assert_eq!(gate.check(&head("a1", &a)), go());
    gate.dispatched(&head("a1", &a), None);
    offer(&mut s, "m2", &m, 300);
    assert!(is_hold(gate.check(&head("m2", &m))));
    assert_eq!(
        s.inner().state.lock().table.get("r").unwrap().state,
        SeatState::Lobby,
        "m's turn brings its paused root back to the lobby"
    );
    tokio::time::advance(Duration::from_secs(1)).await;
    let c = ctx("c", "silver", false);
    offer(&mut s, "c1", &c, 50);
    assert!(
        is_hold(gate.check(&head("c1", &c))),
        "c waits behind r while r's family has a request"
    );
    (s, gate, c)
}

/// A member's client cancels its waiting turn. Its root, back in the
/// lobby only for that turn, has nothing left to admit: it parks again and no longer holds
/// the sessions behind it. Its family's next turn re-enters the lobby from its arrival
/// (behind the waiters that came meanwhile), as any paused family's does.
#[tokio::test(start_paused = true)]
async fn a_root_left_with_no_request_after_a_member_cancel_does_not_hold_the_lobby() {
    let (mut s, gate, c) = stale_head_setup().await;
    tokio::time::advance(Duration::from_secs(10)).await;
    cancel(&mut s, "m2").await;
    {
        let state = s.inner().state.lock();
        assert_eq!(state.table.get("m").unwrap().state, SeatState::Ended);
        let r = state.table.get("r").unwrap();
        assert_eq!(r.state, SeatState::Paused, "nothing to admit: parked again");
        assert_eq!(r.queued_since, None);
        assert_eq!(state.table.lobby_len(), 1, "only c waits");
    }
    assert_eq!(s.stats().lobby_no_request, 1);
    assert_eq!(gate.check(&head("c1", &c)), go(), "c is no longer held");
    gate.dispatched(&head("c1", &c), None);
    // The family's next turn: r resumes from now, not from its old place.
    tokio::time::advance(Duration::from_secs(5)).await;
    let m = sub("m", "r", "silver");
    let m3 = offer(&mut s, "m3", &m, 300);
    let state = s.inner().state.lock();
    let r = state.table.get("r").unwrap();
    assert_eq!(r.state, SeatState::Lobby);
    assert!(r.resumed);
    assert_eq!(r.queued_since, Some(m3.ingress_at()));
}

/// Retry keeps its place. A member refused at its wait limit is away and its client
/// retries: its root keeps holding its place meanwhile, and the retry
/// continues the root's wait. Only when the retry is overdue (it never came) does the
/// root park.
#[tokio::test(start_paused = true)]
async fn a_root_whose_member_retries_keeps_its_place_until_the_retry_is_overdue() {
    let (mut s, gate, c) = stale_head_setup().await;
    let since = s.inner().state.lock().table.get("r").unwrap().queued_since;
    assert!(since.is_some());
    refuse(&mut s, "m2").await;
    {
        let state = s.inner().state.lock();
        assert!(state.table.get("m").unwrap().away);
        assert_eq!(state.table.get("r").unwrap().state, SeatState::Lobby);
    }
    assert_eq!(
        gate.check(&head("c1", &c)),
        go(),
        "nobody waits for a family with no request"
    );
    assert_eq!(s.stats().lobby_no_request, 0);
    // The retry comes: r still waits from its first place.
    tokio::time::advance(Duration::from_secs(2)).await;
    let m = sub("m", "r", "silver");
    offer(&mut s, "m2", &m, 300);
    {
        let state = s.inner().state.lock();
        let r = state.table.get("r").unwrap();
        assert_eq!((r.state, r.queued_since), (SeatState::Lobby, since));
    }
    assert!(is_hold(gate.check(&head("c1", &c))));
    // Refused again, and this time the client gives up: at the overdue time the member
    // ends and the root, with nothing left, parks.
    refuse(&mut s, "m2").await;
    tokio::time::advance(Duration::from_secs(1_201)).await;
    s.tick();
    let state = s.inner().state.lock();
    assert_eq!(state.table.get("m").unwrap().state, SeatState::Ended);
    assert_eq!(state.table.get("r").unwrap().state, SeatState::Paused);
    drop(state);
    assert_eq!(s.stats().lobby_no_request, 1);
}

/// The root parks only when its family has no turn left. Another member's turn still
/// waiting keeps it in the lobby (and the waiter behind it held); with nothing left the root
/// parks.
#[tokio::test(start_paused = true)]
async fn a_root_parks_only_when_its_family_has_no_turn_left() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let r = ctx("r", "silver", false);
    let m = sub("m", "r", "silver");
    let n = sub("n", "r", "silver");
    for (req, c) in [("r1", &r), ("m1", &m), ("n1", &n)] {
        offer(&mut s, req, c, 100);
        assert_eq!(gate.check(&head(req, c)), go());
        gate.dispatched(&head(req, c), None);
        finish(&mut s, req, 100).await;
    }
    for id in ["r", "m", "n"] {
        s.inner()
            .state
            .lock()
            .table
            .update(id, |x| x.state = SeatState::Paused);
    }
    let a = ctx("a", "silver", false);
    offer(&mut s, "a1", &a, 800);
    assert_eq!(gate.check(&head("a1", &a)), go());
    gate.dispatched(&head("a1", &a), None);
    offer(&mut s, "m2", &m, 300);
    offer(&mut s, "n2", &n, 300);
    assert!(is_hold(gate.check(&head("m2", &m))));
    assert!(is_hold(gate.check(&head("n2", &n))));
    tokio::time::advance(Duration::from_secs(1)).await;
    let c = ctx("c", "silver", false);
    offer(&mut s, "c1", &c, 50);
    assert!(is_hold(gate.check(&head("c1", &c))));
    cancel(&mut s, "m2").await;
    assert_eq!(
        s.inner().state.lock().table.get("r").unwrap().state,
        SeatState::Lobby,
        "n's turn still waits: r keeps its place"
    );
    assert!(is_hold(gate.check(&head("c1", &c))));
    cancel(&mut s, "n2").await;
    {
        let state = s.inner().state.lock();
        assert_eq!(state.table.get("n").unwrap().state, SeatState::Ended);
        assert_eq!(state.table.get("r").unwrap().state, SeatState::Paused);
    }
    assert_eq!(s.stats().lobby_no_request, 1);
    assert_eq!(gate.check(&head("c1", &c)), go());
}

/// Case "parent seated": a subagent rides its
/// seated parent's seat once its own KV fits TOTAL, with no service order and no tier cap;
/// a subagent too big for the TOTAL room waits, still holding no seat or lobby place.
#[tokio::test(start_paused = true)]
async fn a_subagent_of_a_seated_parent_rides_once_its_kv_fits_total() {
    // TOTAL room: .95 x 1,000.
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let p = ctx("p", "gold", false);
    offer(&mut s, "p1", &p, 250);
    gate.dispatched(&head("p1", &p), None);
    // y holds 300 of TOTAL until its last stopping points.
    let y = ctx("y", "gold", true);
    offer(&mut s, "y1", &y, 300);
    gate.dispatched(&head("y1", &y), None);
    // A gold waiter of the same tenant, too big to fit, waits ahead in the lobby.
    let w = ctx("w", "gold", false);
    offer(&mut s, "w1", &w, 800);
    assert!(is_hold(gate.check(&head("w1", &w))));
    // Fits: goes past the waiter ahead (no order), rides (no seat of its own).
    let small = sub("p:a1", "p", "gold");
    offer(&mut s, "a1", &small, 50);
    assert_eq!(gate.check(&head("a1", &small)), go());
    gate.dispatched(&head("a1", &small), None);
    // Too big for TOTAL (600 booked of 950, 350 left): waits.
    let big = sub("p:a2", "p", "gold");
    offer(&mut s, "a2", &big, 400);
    assert!(is_hold(gate.check(&head("a2", &big))));
    {
        let state = s.inner().state.lock();
        assert_eq!(
            state.table.tier_load("gold").seats,
            2,
            "p's group holds one seat, y the other"
        );
        assert!(state.table.get("p:a1").unwrap().is_seated());
        let a2 = state.table.get("p:a2").unwrap();
        assert!(a2.on_parent() && a2.is_waiting());
        assert_eq!(
            state.table.lobby_key("p:a2"),
            None,
            "no lobby place of its own"
        );
    }
    // y ends (650 left): it fits, the waiter ahead still waiting.
    finish(&mut s, "y1", 300).await;
    assert!(is_hold(gate.check(&head("w1", &w))));
    assert_eq!(gate.check(&head("a2", &big)), go());
    gate.dispatched(&head("a2", &big), None);
    assert_eq!(s.inner().state.lock().table.tier_load("gold").seats, 1);

    // A cycle tier's HOT cap binds a rider too: with the HOT share full (840
    // in flight of 900) but TOTAL room left (110), the subagent waits.
    let p = ctx("p", "silver", false);
    let small = sub("p:a1", "p", "silver");
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    offer(&mut s, "p1", &p, 840);
    gate.dispatched(&head("p1", &p), None);
    offer(&mut s, "a1", &small, 100);
    {
        let state = s.inner().state.lock();
        let a1 = state.table.get("p:a1").unwrap().clone();
        assert!(matches!(
            state.seat_inputs_for_test(Instant::now()).seat_check(&a1),
            Err(crate::admission::HoldReason::KvBudget { .. })
        ));
    }
    assert!(is_hold(gate.check(&head("a1", &small))));
}

/// A member riding its seated family's seat is refused at its wait limit but not ordered by
/// it: the router queue orders its turn by its class's first-token target, not behind every turn
/// of its class arriving within the limit. A new session and a member of a
/// root still waiting keep the wait limit as their place. A seated session's turn has no due
/// time. A seat taken at dispatch logs the time the turn waited in the router queue after
/// the gate let it go (`router_s`).
#[tokio::test(start_paused = true)]
async fn a_riding_member_is_refused_at_its_wait_limit_but_not_ordered_by_it() {
    use serde_json::Value;

    let dir = std::env::temp_dir().join(format!("ss-riders-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let c = kv_only();
    let mut s = scheduler(c, 1_000).with_log(crate::decision_log::DecisionLog::in_dir(&dir));
    let gate = s.dispatch_gate().unwrap();
    let limit = Duration::from_secs(600);
    let unordered = |r: &ClassifyRequest| {
        let limit = Some(r.ingress_at() + limit);
        assert_eq!(r.expiry_at().or(r.due_at()), limit);
        r.expiry_at().is_some() && r.due_at() == Some(r.ingress_at() + Duration::from_secs(8))
    };
    let p = ctx("p", "gold", false);
    let r = offer(&mut s, "p1", &p, 100);
    assert!(!unordered(&r), "a new session waiting for a seat");
    let early = sub("p:a0", "p", "gold");
    let r = offer(&mut s, "a0", &early, 50);
    assert!(!unordered(&r), "a member of a waiting root");
    // p's own turn: the gate lets it go, and the router queue holds it 3 s more.
    assert_eq!(gate.check(&head("p1", &p)), go());
    tokio::time::advance(Duration::from_secs(3)).await;
    gate.dispatched(&head("p1", &p), None);
    let m = sub("p:a1", "p", "gold");
    let r = offer(&mut s, "a1", &m, 50);
    assert!(unordered(&r), "a member riding a seated root");
    assert_eq!(gate.check(&head("a1", &m)), go());
    gate.dispatched(&head("a1", &m), None);
    finish(&mut s, "a1", 50).await;
    let r = offer(&mut s, "p2", &p, 120);
    assert_eq!(r.due_at(), None, "a seated session's turn is never refused");
    assert_eq!(r.expiry_at(), None);
    drop(gate);
    drop(s);
    let seat: Vec<Value> = std::fs::read_to_string(dir.join("scheduler.seat.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let router = |id: &str| {
        seat.iter()
            .find(|l| l["event"] == "seat" && l["session"] == id)
            .map(|l| l["router_s"].as_f64())
            .unwrap()
    };
    assert_eq!(
        router("p"),
        Some(3.0),
        "3 s in the router queue after the go"
    );
    assert_eq!(router("p:a1"), None, "went at the gate's first go");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Case "parent waiting in the lobby": its subagent waits with it and never ahead of it;
/// the group seats as one, on the first of its turns the gate lets go, and holds one seat.
#[tokio::test(start_paused = true)]
async fn a_parent_never_waits_behind_its_subagent_and_the_group_seats_as_one() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    // x fills the KV until its last stopping points.
    let x = ctx("x", "gold", true);
    offer(&mut s, "x1", &x, 900);
    gate.dispatched(&head("x1", &x), None);
    let p = ctx("p", "gold", false);
    offer(&mut s, "p1", &p, 100);
    assert!(is_hold(gate.check(&head("p1", &p))));
    tokio::time::advance(Duration::from_secs(1)).await;
    let a = sub("p:a1", "p", "gold");
    offer(&mut s, "a1", &a, 50);
    assert!(is_hold(gate.check(&head("a1", &a))));
    assert!(is_hold(gate.check(&head("p1", &p))));
    {
        let state = s.inner().state.lock();
        assert!(state.table.get("p:a1").unwrap().on_parent());
        assert_eq!(state.table.lobby_key("p:a1"), None);
        let p_now = state.table.get("p").unwrap().clone();
        assert!(
            !matches!(
                state.seat_verdict(&p_now, Instant::now()),
                Err(crate::admission::HoldReason::BehindEarlier { .. })
            ),
            "the parent never waits behind its own subagent"
        );
    }
    finish(&mut s, "x1", 900).await;
    // The subagent's turn reaches the gate first: it seats the root, and rides.
    assert_eq!(gate.check(&head("a1", &a)), go());
    gate.dispatched(&head("a1", &a), None);
    assert_eq!(gate.check(&head("p1", &p)), go());
    let state = s.inner().state.lock();
    assert!(state.table.get("p").unwrap().is_seated());
    assert!(state.table.get("p:a1").unwrap().is_seated());
    assert_eq!(state.table.tier_load("gold").seats, 1);
}

/// A subagent whose waiting root is behind an earlier waiter of its own tenant holds on
/// every check, counted on the root as the full verdict would be, until the head goes.
#[tokio::test(start_paused = true)]
async fn a_subagent_of_a_root_behind_its_own_tenant_holds_until_the_head_goes() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let x = ctx("x", "gold", true);
    offer(&mut s, "x1", &x, 900);
    gate.dispatched(&head("x1", &x), None);
    let q = ctx("q", "gold", false);
    offer(&mut s, "q1", &q, 100);
    assert!(is_hold(gate.check(&head("q1", &q))));
    tokio::time::advance(Duration::from_secs(1)).await;
    let p = ctx("p", "gold", false);
    offer(&mut s, "p1", &p, 50);
    assert!(is_hold(gate.check(&head("p1", &p))));
    let a = sub("p:a1", "p", "gold");
    offer(&mut s, "a1", &a, 20);
    let behind = |s: &SessionScheduler| {
        let h = s
            .stats()
            .holds
            .get("behind_earlier")
            .cloned()
            .unwrap_or_default();
        (h.checks, h.held)
    };
    for _ in 0..3 {
        let before = behind(&s);
        assert!(is_hold(gate.check(&head("a1", &a))));
        assert_eq!(
            behind(&s),
            (before.0 + 1, before.1),
            "one more check, no new hold"
        );
        let state = s.inner().state.lock();
        let p_now = state.table.get("p").unwrap().clone();
        assert!(matches!(
            state.seat_verdict(&p_now, Instant::now()),
            Err(crate::admission::HoldReason::BehindEarlier { .. })
        ));
    }
    finish(&mut s, "x1", 900).await;
    assert_eq!(gate.check(&head("q1", &q)), go());
    gate.dispatched(&head("q1", &q), None);
    // The head has gone: the rider's check takes the full verdict again, here the gold
    // tier's seat cap, a new hold on the root.
    let protect = |s: &SessionScheduler| s.stats().holds.get("protect_cap").map_or(0, |h| h.held);
    let before = protect(&s);
    assert!(is_hold(gate.check(&head("a1", &a))));
    assert_eq!(protect(&s), before + 1);
}

/// Case "subagent before its parent": with its parent unknown a subagent is a session of
/// its own; when the parent arrives the group joins. A subagent seated on its own hands the
/// seat to its parent at once; a waiting one gives the parent its earlier place.
#[tokio::test(start_paused = true)]
async fn a_parent_arriving_after_its_subagent_takes_over_its_seat_or_place() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let a = sub("p:a1", "p", "gold");
    offer(&mut s, "a1", &a, 50);
    assert_eq!(gate.check(&head("a1", &a)), go());
    gate.dispatched(&head("a1", &a), None);
    assert_eq!(s.inner().state.lock().table.tier_load("gold").seats, 1);
    let p = ctx("p", "gold", false);
    offer(&mut s, "p1", &p, 100);
    assert_eq!(
        gate.check(&head("p1", &p)),
        go(),
        "the parent takes the seat at once"
    );
    {
        let state = s.inner().state.lock();
        assert!(state.table.get("p").unwrap().is_seated());
        assert!(state.table.get("p:a1").unwrap().on_parent());
        assert_eq!(state.table.tier_load("gold").seats, 1);
    }

    // Waiting: the parent waits in its subagent's earlier place, ahead of a later waiter.
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let x = ctx("x", "gold", true);
    offer(&mut s, "x1", &x, 900);
    gate.dispatched(&head("x1", &x), None);
    let b = sub("q:a1", "q", "gold");
    offer(&mut s, "b1", &b, 50);
    let early = Instant::now();
    assert!(is_hold(gate.check(&head("b1", &b))));
    tokio::time::advance(Duration::from_secs(5)).await;
    let w = ctx("w", "gold", false);
    offer(&mut s, "w1", &w, 50);
    tokio::time::advance(Duration::from_secs(5)).await;
    let q = ctx("q", "gold", false);
    offer(&mut s, "q1", &q, 50);
    let state = s.inner().state.lock();
    assert!(state.table.get("q:a1").unwrap().on_parent());
    assert_eq!(state.table.lobby_key("q:a1"), None);
    assert_eq!(state.table.lobby_key("q").unwrap().order_at, early);
    let w_now = state.table.get("w").unwrap().clone();
    assert_eq!(
        state.seat_verdict(&w_now, Instant::now()),
        Err(crate::admission::HoldReason::BehindEarlier { ahead: "q".into() })
    );
}

/// Case "parent paused or rotated out": a subagent's turn brings its root back to the
/// lobby to resume (never refused); the subagent waits with it and has no due time.
#[tokio::test(start_paused = true)]
async fn a_subagent_of_a_paused_parent_resumes_it_and_waits_with_it() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let p = ctx("p", "gold", false);
    offer(&mut s, "p1", &p, 100);
    gate.dispatched(&head("p1", &p), None);
    finish(&mut s, "p1", 100).await;
    s.inner()
        .state
        .lock()
        .table
        .update("p", |x| x.state = SeatState::Paused);
    let a = sub("p:a1", "p", "gold");
    let r = offer(&mut s, "a1", &a, 50);
    assert_eq!(r.due_at(), None, "waiting on a resumed root: never refused");
    {
        let state = s.inner().state.lock();
        let root = state.table.get("p").unwrap();
        assert!(root.is_waiting() && root.resumed);
        assert!(state.table.get("p:a1").unwrap().on_parent());
        assert_eq!(state.table.tier_load("gold").seats, 0);
    }
    // Room for both: the group seats on the subagent's turn.
    assert_eq!(gate.check(&head("a1", &a)), go());
    gate.dispatched(&head("a1", &a), None);
    let state = s.inner().state.lock();
    assert!(state.table.get("p").unwrap().is_seated());
    assert_eq!(state.table.tier_load("gold").seats, 1);
}

/// Case "parent unknown": a subagent whose parent the table does not have, or whose parent
/// ended, is a session of its own (its own seat, order and caps).
#[tokio::test(start_paused = true)]
async fn a_subagent_with_no_parent_in_play_is_a_session_of_its_own() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let a = sub("ghost:a1", "ghost", "gold");
    offer(&mut s, "a1", &a, 50);
    {
        let state = s.inner().state.lock();
        assert!(!state.table.get("ghost:a1").unwrap().on_parent());
        assert!(state.table.lobby_key("ghost:a1").is_some());
    }
    gate.dispatched(&head("a1", &a), None);
    assert_eq!(s.inner().state.lock().table.tier_load("gold").seats, 1);

    // A parent's session-final end: its subagent on it is promoted to root and keeps the
    // family's seat.
    let p = ctx("p", "gold", true);
    offer(&mut s, "p1", &p, 100);
    gate.dispatched(&head("p1", &p), None);
    let c = sub("p:a1", "p", "gold");
    offer(&mut s, "c1", &c, 50);
    gate.dispatched(&head("c1", &c), None);
    finish(&mut s, "c1", 60).await;
    assert_eq!(s.inner().state.lock().table.tier_load("gold").seats, 2);
    finish(&mut s, "p1", 100).await;
    let state = s.inner().state.lock();
    let c = state.table.get("p:a1").unwrap();
    assert!(!c.on_parent() && c.is_seated());
    assert_eq!(state.table.tier_load("gold").seats, 2, "ghost:a1 and p:a1");
    crate::session::tests::check(&state.table);
}

/// A root's session-final turn ends it at once, and a member that arrives after it heads a
/// family of its own.
#[tokio::test(start_paused = true)]
async fn a_roots_final_ends_it_and_a_later_member_heads_a_family() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let p = ctx("p", "gold", true);
    offer(&mut s, "p1", &p, 100);
    gate.dispatched(&head("p1", &p), None);
    finish(&mut s, "p1", 120).await;
    assert_eq!(seats(&s, "gold"), 0, "ended at its final");
    let a = sub("p:a1", "p", "gold");
    offer(&mut s, "a1", &a, 50);
    let state = s.inner().state.lock();
    assert!(!state.table.get("p:a1").unwrap().on_parent());
    assert_eq!(state.stats().family_orphans, 1);
}

/// `p` and `x` seated on 400 and 500 of 1,000 tokens, `w` (600) held on KV, first in line. A new
/// family has to wait behind `w`.
async fn a_family_and_a_waiter(last: bool) -> (SessionScheduler, Arc<dyn DispatchGate>) {
    let mut c = kv_only();
    c.admission.sessions.idle_seats.min_idle_s = 60.0;
    let mut s = scheduler(c, 1_000);
    let gate = s.dispatch_gate().unwrap();
    for (id, isl, last) in [("p", 400, last), ("x", 500, false)] {
        let (session, request) = (ctx(id, "silver", last), format!("{id}1"));
        offer(&mut s, &request, &session, isl);
        assert_eq!(gate.check(&head(&request, &session)), go());
        gate.dispatched(&head(&request, &session), None);
    }
    let w = ctx("w", "silver", false);
    offer(&mut s, "w1", &w, 600);
    assert!(is_hold(gate.check(&head("w1", &w))));
    pass(&s, 1).await;
    (s, gate)
}

/// A parent's last request ends its family's seat, and a sub-agent it started asks right after.
/// The family goes on with its seat: the sub-agent does not go to the back of the line. Its
/// siblings ride with it.
#[tokio::test(start_paused = true)]
async fn a_sub_agent_right_after_its_parents_last_request_goes_on_with_the_seat() {
    let (mut s, gate) = a_family_and_a_waiter(true).await;
    let seated_at = s.inner().state.lock().table.get("p").unwrap().seated_at;
    pass(&s, 10).await;
    finish(&mut s, "p1", 400).await;
    assert_eq!(
        seats(&s, "silver"),
        1,
        "the seat ends with the last request"
    );
    let n = ctx("n", "silver", false);
    offer(&mut s, "n1", &n, 50);
    assert!(is_hold(gate.check(&head("n1", &n))), "a new family waits");
    for (id, request) in [("p:a", "a1"), ("p:b", "b1")] {
        let a = sub(id, "p", "silver");
        offer(&mut s, request, &a, 50);
        assert_eq!(gate.check(&head(request, &a)), go(), "{id}");
        gate.dispatched(&head(request, &a), None);
    }
    let state = s.inner().state.lock();
    assert_eq!(
        state.table.tier_load("silver").seats,
        2,
        "one for p's family"
    );
    let a = state.table.get("p:a").unwrap();
    assert_eq!(a.seated_at, seated_at, "the same seat: its time runs on");
    assert_eq!(state.stats().family_seats_kept, 1);
    crate::session::tests::check(&state.table);
}

/// The seat is not kept for ever: past the time an idle seat is kept, a late sub-agent joins the
/// line. So does the parent itself, which said that it was done.
#[tokio::test(start_paused = true)]
async fn a_family_that_is_done_does_not_get_its_seat_back_later() {
    let (mut s, gate) = a_family_and_a_waiter(true).await;
    finish(&mut s, "p1", 400).await;
    let p = ctx("p", "silver", false);
    offer(&mut s, "p2", &p, 50);
    assert!(is_hold(gate.check(&head("p2", &p))));
    cancel(&mut s, "p2").await;
    pass(&s, 61).await;
    let a = sub("p:a", "p", "silver");
    offer(&mut s, "a1", &a, 50);
    assert!(is_hold(gate.check(&head("a1", &a))));
    assert_eq!(s.stats().family_seats_kept, 0);
}

/// The seat goes on to a sub-agent that is in play without one when its parent ends: waiting for
/// KV of its own, or parked in an earlier rotation.
#[tokio::test(start_paused = true)]
async fn a_member_without_a_seat_goes_on_with_its_parents() {
    for parked in [false, true] {
        let (mut s, gate) = a_family_and_a_waiter(true).await;
        let a = sub("p:a", "p", "silver");
        if parked {
            offer(&mut s, "a0", &a, 50);
            gate.dispatched(&head("a0", &a), None);
            finish(&mut s, "a0", 50).await;
            park(&s, "p:a");
            finish(&mut s, "p1", 400).await;
            offer(&mut s, "a1", &a, 50);
        } else {
            offer(&mut s, "a1", &a, 300);
            assert!(is_hold(gate.check(&head("a1", &a))), "no room beside p");
            finish(&mut s, "p1", 400).await;
        }
        assert_eq!(gate.check(&head("a1", &a)), go(), "parked: {parked}");
        gate.dispatched(&head("a1", &a), None);
        assert_eq!(seats(&s, "silver"), 2);
        crate::session::tests::check(&s.inner().state.lock().table);
    }
}

/// The seat goes down a chain: the parent ends with one sub-agent seated and others waiting for
/// KV, and that one ends a moment later. The others go on with the seat. So do its own
/// sub-agents, also when it ends before the parent does.
#[tokio::test(start_paused = true)]
async fn a_seat_goes_on_through_members_that_end_one_after_another() {
    for (parent, order) in [
        ("p", ["p1", "a1"]),
        ("p:a", ["p1", "a1"]),
        ("p:a", ["a1", "p1"]),
    ] {
        let (mut s, gate) = a_family_and_a_waiter(true).await;
        let a = sub_final("p:a", "p", "silver");
        offer(&mut s, "a1", &a, 50);
        gate.dispatched(&head("a1", &a), None);
        for (id, request) in [("p:b", "b1"), ("p:c", "c1")] {
            let m = sub(id, parent, "silver");
            offer(&mut s, request, &m, 300);
            assert!(is_hold(gate.check(&head(request, &m))), "no room beside p");
        }
        for request in order {
            finish(&mut s, request, 50).await;
            pass(&s, 2).await;
        }
        let b = sub("p:b", parent, "silver");
        assert_eq!(gate.check(&head("b1", &b)), go(), "{parent}, {order:?}");
        gate.dispatched(&head("b1", &b), None);
        let state = s.inner().state.lock();
        assert_eq!(state.table.tier_load("silver").seats, 2, "x and p");
        crate::session::tests::check(&state.table);
    }
}

/// A sub-agent that took over its family's seat and never reports back loses it by the idle rule,
/// as any quiet family does.
#[tokio::test(start_paused = true)]
async fn a_sub_agent_that_goes_quiet_loses_the_seat_it_took_over() {
    let mut c = kv_only();
    c.admission.sessions.idle_seats = idle_ends_for_heads();
    let mut s = scheduler(c, 1_000);
    let gate = s.dispatch_gate().unwrap();
    let p = ctx("p", "silver", true);
    offer(&mut s, "p1", &p, 400);
    gate.dispatched(&head("p1", &p), None);
    finish(&mut s, "p1", 400).await;
    let a = sub("p:a", "p", "silver");
    offer(&mut s, "a1", &a, 500);
    gate.dispatched(&head("a1", &a), None);
    finish(&mut s, "a1", 500).await;
    let w = ctx("w", "silver", false);
    offer(&mut s, "w1", &w, 600);
    pass(&s, 59).await;
    assert!(is_hold(gate.check(&head("w1", &w))), "still kept");
    pass(&s, 5).await;
    assert_eq!(seats(&s, "silver"), 0, "ended as idle");
    assert_eq!(gate.check(&head("w1", &w)), go());
}

/// A late member, sent after its parent finished, gets its 429 at
/// the wait limit even when its arrival brings its family's head back from a rotation. Root r
/// ends; its worker r:w heads the family and is rotated out; the late member r:l joins r:w,
/// which resumes. r:l's turn is due at its wait limit; r:w's own member r:w:x (its parent in
/// play) rides the return, no due.
#[tokio::test(start_paused = true)]
async fn a_late_member_is_due_at_its_wait_limit_when_its_family_head_returns() {
    let mut s = scheduler(kv_only(), 100_000);
    let gate = s.dispatch_gate().unwrap();
    let r = ctx("r", "silver", true);
    offer(&mut s, "r1", &r, 1_000);
    gate.dispatched(&head("r1", &r), None);
    let w = sub("r:w", "r", "silver");
    offer(&mut s, "w1", &w, 500);
    gate.dispatched(&head("w1", &w), None);
    finish(&mut s, "r1", 1_200).await;
    finish(&mut s, "w1", 600).await;
    {
        let state = s.inner().state.lock();
        assert!(!state.table.get("r").unwrap().in_play(), "r left play");
        assert!(
            state.table.get("r:w").unwrap().is_top(),
            "r:w heads the family"
        );
    }
    park(&s, "r:w");
    tokio::time::advance(Duration::from_secs(100)).await;
    let l = sub("r:l", "r", "silver");
    let t = offer(&mut s, "l1", &l, 300);
    {
        let state = s.inner().state.lock();
        let lm = state.table.get("r:l").unwrap();
        assert!(lm.on_parent() && state.table.is_late_member(lm));
        let head_ = state.table.get("r:w").unwrap();
        assert!(
            head_.resumed && head_.is_waiting(),
            "its arrival resumed r:w"
        );
    }
    assert_eq!(
        t.due_at(),
        Some(t.ingress_at() + Duration::from_secs(600)),
        "a late member is refused at silver's wait limit"
    );
    let x = sub("r:w:x", "r:w", "silver");
    let tx = offer(&mut s, "x1", &x, 100);
    assert_eq!(
        tx.due_at(),
        None,
        "a member of a returning head rides its return"
    );
    let state = s.inner().state.lock();
    assert!(
        !state
            .table
            .is_late_member(state.table.get("r:w:x").unwrap())
    );
    crate::session::tests::check(&state.table);
}

/// A root that seats wakes its waiting members at once (the gate is notified), through its
/// own turn or when it arrives after its subagents; each then rides if its own KV fits
/// TOTAL, and one that does not fit stays waiting.
#[tokio::test(start_paused = true)]
async fn a_root_seating_wakes_its_waiting_members_and_each_rides_if_it_fits() {
    // Through the root's own turn. TOTAL is 950.
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let woken = wakes(gate.as_ref());
    let x = ctx("x", "gold", true);
    offer(&mut s, "x1", &x, 600);
    gate.dispatched(&head("x1", &x), None);
    let p = ctx("p", "gold", false);
    offer(&mut s, "p1", &p, 400);
    assert!(is_hold(gate.check(&head("p1", &p))));
    let members = [
        (sub("p:a1", "p", "gold"), "a1", 50),
        (sub("p:a2", "p", "gold"), "a2", 50),
        (sub("p:a3", "p", "gold"), "a3", 500),
    ];
    for (m, r, isl) in &members {
        offer(&mut s, r, m, *isl);
        assert!(is_hold(gate.check(&head(r, m))));
    }
    finish(&mut s, "x1", 600).await;
    assert_eq!(gate.check(&head("p1", &p)), go());
    let before = woken.load(Ordering::Relaxed);
    gate.dispatched(&head("p1", &p), None);
    assert!(
        woken.load(Ordering::Relaxed) > before,
        "the root's seat wakes its members"
    );
    // 400 booked: a1 and a2 fit and go; a3 (500 of 450 left) waits.
    for (m, r, _) in &members[..2] {
        assert_eq!(gate.check(&head(r, m)), go());
        gate.dispatched(&head(r, m), None);
    }
    let (a3, r3, _) = &members[2];
    assert!(is_hold(gate.check(&head(r3, a3))));
    {
        let state = s.inner().state.lock();
        assert_eq!(state.table.tier_load("gold").seats, 1);
        assert!(state.table.get("p:a3").unwrap().is_waiting());
    }

    // The root arrives after its subagents: the orphan family's head, seated, hands the
    // root its seat, and the gate is woken for the members (the siblings rode the head's
    // seat while the parent was absent; the one too big for TOTAL still waits).
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let woken = wakes(gate.as_ref());
    let c0 = sub("q:a0", "q", "gold");
    offer(&mut s, "c0", &c0, 50);
    gate.dispatched(&head("c0", &c0), None);
    let w = ctx("w", "gold", false);
    offer(&mut s, "w1", &w, 920);
    assert!(is_hold(gate.check(&head("w1", &w))));
    tokio::time::advance(Duration::from_secs(1)).await;
    let members = [
        (sub("q:a1", "q", "gold"), "c1", 50),
        (sub("q:a2", "q", "gold"), "c2", 50),
        (sub("q:a3", "q", "gold"), "c3", 860),
    ];
    // c1 and c2 ride q:a0's seat at once, past the earlier waiter; c3 (860 of 800 left)
    // waits.
    for (m, r, isl) in &members {
        offer(&mut s, r, m, *isl);
    }
    for (m, r, _) in &members[..2] {
        assert_eq!(gate.check(&head(r, m)), go());
        gate.dispatched(&head(r, m), None);
    }
    let (c3, r3, _) = &members[2];
    assert!(is_hold(gate.check(&head(r3, c3))));
    let q = ctx("q", "gold", false);
    let before = woken.load(Ordering::Relaxed);
    offer(&mut s, "q1", &q, 10);
    assert!(
        woken.load(Ordering::Relaxed) > before,
        "the group joining wakes its members"
    );
    assert_eq!(gate.check(&head("q1", &q)), go());
    assert!(is_hold(gate.check(&head(r3, c3))));
    let state = s.inner().state.lock();
    assert_eq!(state.table.tier_load("gold").seats, 1);
    assert!(state.table.get("q:a3").unwrap().on_parent());
}

/// Siblings naming the same absent parent are one family.
/// The first holds the seat and is judged as a top-level session; the others ride it with
/// the TOTAL rider fit. A sibling of another absent parent is another family.
#[tokio::test(start_paused = true)]
async fn orphan_siblings_of_an_absent_parent_share_one_seat() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let sibs: Vec<(SessionContext, String)> = (1..=4)
        .map(|i| (sub(&format!("q:a{i}"), "q", "gold"), format!("a{i}")))
        .collect();
    for (m, r) in &sibs {
        offer(&mut s, r, m, 50);
        assert_eq!(gate.check(&head(r, m)), go(), "{r}");
        gate.dispatched(&head(r, m), None);
    }
    {
        let state = s.inner().state.lock();
        let t = &state.table;
        assert_eq!(t.tier_load("gold").seats, 1, "one family seat, not four");
        assert_eq!(t.tier_load("gold").riders, 3);
        assert!(t.get("q:a1").unwrap().is_top());
        for i in 2..=4 {
            let m = t.get(&format!("q:a{i}")).unwrap();
            assert_eq!(m.up.as_deref(), Some("q:a1"));
            assert_eq!(t.root_of(m).id, "q:a1");
            assert_eq!(t.lobby_key(&m.id), None);
        }
        crate::session::tests::check(t);
    }
    // Another absent parent: another family, its own seat.
    let o = sub("z:a1", "z", "gold");
    offer(&mut s, "z1", &o, 50);
    gate.dispatched(&head("z1", &o), None);
    assert_eq!(s.inner().state.lock().table.tier_load("gold").seats, 2);

    // The head waiting: its siblings wait with it, no place of their own, and the family
    // seats as one.
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let x = ctx("x", "gold", true);
    offer(&mut s, "x1", &x, 940);
    gate.dispatched(&head("x1", &x), None);
    let (h, m) = (sub("q:a1", "q", "gold"), sub("q:a2", "q", "gold"));
    offer(&mut s, "h1", &h, 20);
    offer(&mut s, "m1", &m, 20);
    assert!(is_hold(gate.check(&head("m1", &m))));
    {
        let state = s.inner().state.lock();
        assert_eq!(
            state.table.lobby_len(),
            1,
            "only the head waits in the lobby"
        );
        assert_eq!(state.table.tier_load("gold").waiting_top, 1);
    }
    finish(&mut s, "x1", 940).await;
    assert_eq!(gate.check(&head("m1", &m)), go());
    gate.dispatched(&head("m1", &m), None);
    let state = s.inner().state.lock();
    assert!(state.table.get("q:a1").unwrap().is_seated());
    assert_eq!(state.table.tier_load("gold").seats, 1);
    crate::session::tests::check(&state.table);
}

/// When the absent parent arrives it adopts the orphan family's head and
/// takes its seat; the siblings follow (their root is the parent): one seat throughout, no
/// double count.
#[tokio::test(start_paused = true)]
async fn an_arriving_parent_adopts_its_orphan_family_with_one_seat() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    for (id, r) in [("q:a1", "a1"), ("q:a2", "a2"), ("q:a3", "a3")] {
        let m = sub(id, "q", "gold");
        offer(&mut s, r, &m, 50);
        gate.dispatched(&head(r, &m), None);
    }
    assert_eq!(s.inner().state.lock().table.tier_load("gold").seats, 1);
    let q = ctx("q", "gold", false);
    offer(&mut s, "q1", &q, 10);
    assert_eq!(gate.check(&head("q1", &q)), go());
    let state = s.inner().state.lock();
    let t = &state.table;
    assert!(t.get("q").unwrap().is_seated() && t.get("q").unwrap().is_top());
    for id in ["q:a1", "q:a2", "q:a3"] {
        let m = t.get(id).unwrap();
        assert!(m.on_parent() && m.is_seated(), "{id}");
        assert_eq!(t.root_of(m).id, "q", "{id}");
    }
    assert_eq!(t.tier_load("gold").seats, 1);
    assert_eq!(t.tier_load("gold").riders, 3);
    crate::session::tests::check(t);
}

/// FAMILY-AUDIT 8: a root's session-final end promotes its oldest seated member to root;
/// the family keeps exactly one seat and the other members re-point to the heir. A
/// subagent of the ended root arriving later joins the heir's family.
#[tokio::test(start_paused = true)]
async fn a_root_ending_promotes_a_member_and_the_family_keeps_one_seat() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let p = ctx("p", "gold", true);
    offer(&mut s, "p1", &p, 100);
    gate.dispatched(&head("p1", &p), None);
    let mut members = Vec::new();
    for (id, r) in [("p:a1", "a1"), ("p:a2", "a2"), ("p:a3", "a3")] {
        tokio::time::advance(Duration::from_secs(1)).await;
        let m = sub(id, "p", "gold");
        offer(&mut s, r, &m, 50);
        gate.dispatched(&head(r, &m), None);
        members.push((m, r));
    }
    assert_eq!(s.inner().state.lock().table.tier_load("gold").seats, 1);
    finish(&mut s, "p1", 100).await;
    {
        let state = s.inner().state.lock();
        let t = &state.table;
        assert_eq!(t.get("p").unwrap().state, SeatState::Ended);
        assert_eq!(t.tier_load("gold").seats, 1, "one seat, not three");
        let heir = t.get("p:a1").unwrap();
        assert!(
            heir.is_top() && heir.is_seated(),
            "the oldest seated member"
        );
        for id in ["p:a2", "p:a3"] {
            assert_eq!(t.get(id).unwrap().up.as_deref(), Some("p:a1"), "{id}");
        }
        crate::session::tests::check(t);
    }
    // A new subagent of the ended root rides the heir's family seat.
    let late = sub("p:a4", "p", "gold");
    offer(&mut s, "a4", &late, 50);
    assert_eq!(gate.check(&head("a4", &late)), go());
    gate.dispatched(&head("a4", &late), None);
    // The heir ends too: the next oldest is promoted.
    finish(&mut s, "a1", 60).await;
    s.inner()
        .state
        .lock()
        .table
        .update("p:a1", |m| m.state = SeatState::Ended);
    let state = s.inner().state.lock();
    let t = &state.table;
    assert_eq!(t.tier_load("gold").seats, 1);
    assert!(t.get("p:a2").unwrap().is_top());
    for id in ["p:a3", "p:a4"] {
        assert_eq!(t.root_of(t.get(id).unwrap()).id, "p:a2", "{id}");
    }
    crate::session::tests::check(t);
}

/// A stalled subagent stalls its parent, so a seated family's member
/// waiting on its TOTAL rider fit goes before a new session of its tier or a lower one;
/// the new session never takes the KV it needs.
#[tokio::test(start_paused = true)]
async fn a_seated_familys_waiting_subagent_goes_before_a_new_session() {
    // TOTAL room: .95 x 1,000.
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let p = ctx("p", "gold", false);
    offer(&mut s, "p1", &p, 400);
    gate.dispatched(&head("p1", &p), None);
    finish(&mut s, "p1", 400).await;
    // y holds 300 of TOTAL until its last turn ends: 250 left.
    let y = ctx("y", "gold", true);
    offer(&mut s, "y1", &y, 300);
    gate.dispatched(&head("y1", &y), None);
    // p's subagent needs 300: it waits on its rider fit.
    let a = sub("p:a1", "p", "gold");
    offer(&mut s, "a1", &a, 300);
    assert!(is_hold(gate.check(&head("a1", &a))));
    assert_eq!(
        s.inner()
            .state
            .lock()
            .table
            .tier_load("gold")
            .riders_waiting_tokens,
        300
    );
    // A new session of the same tier (100 would fit the 250 left) and one of a lower
    // tier do not take it.
    let n = ctx("n", "gold", false);
    offer(&mut s, "n1", &n, 100);
    assert!(is_hold(gate.check(&head("n1", &n))));
    let m = ctx("m", "silver", false);
    offer(&mut s, "m1", &m, 100);
    assert!(is_hold(gate.check(&head("m1", &m))));
    // y ends (550 left): the subagent rides first, then the new session fits the rest.
    finish(&mut s, "y1", 300).await;
    assert_eq!(gate.check(&head("a1", &a)), go());
    gate.dispatched(&head("a1", &a), None);
    assert_eq!(gate.check(&head("n1", &n)), go());
    let state = s.inner().state.lock();
    assert_eq!(state.table.tier_load("gold").riders_waiting_tokens, 0);
    crate::session::tests::check(&state.table);
}

/// FAMILY-AUDIT 9d: seat and hold lines name the family (its root id), the seats line
/// counts riders, and orphan-family creation, adoption and promotion are logged as
/// `family` events (fields added only).
#[tokio::test(start_paused = true)]
async fn family_events_and_fields_are_logged() {
    use serde_json::Value;

    let dir = std::env::temp_dir().join(format!("ss-family-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut s =
        scheduler(kv_only(), 1_000).with_log(crate::decision_log::DecisionLog::in_dir(&dir));
    let gate = s.dispatch_gate().unwrap();
    // An orphan family: q:a1 heads it, q:a2 rides; then q arrives and adopts the head.
    let (h, m) = (sub("q:a1", "q", "gold"), sub("q:a2", "q", "gold"));
    offer(&mut s, "h1", &h, 50);
    gate.dispatched(&head("h1", &h), None);
    offer(&mut s, "m1", &m, 50);
    gate.dispatched(&head("m1", &m), None);
    let q = ctx("q", "gold", true);
    offer(&mut s, "q1", &q, 10);
    gate.dispatched(&head("q1", &q), None);
    // A waiting member's hold line (too big for TOTAL).
    let big = sub("q:a3", "q", "gold");
    offer(&mut s, "b1", &big, 2_000);
    assert!(is_hold(gate.check(&head("b1", &big))));
    tokio::time::advance(Duration::from_secs(2)).await;
    s.tick();
    // q's session-final end promotes q:a1.
    finish(&mut s, "q1", 10).await;
    tokio::time::advance(Duration::from_secs(2)).await;
    s.tick();
    drop(gate);
    drop(s);
    let read = |name: &str| -> Vec<Value> {
        std::fs::read_to_string(dir.join(name))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    };
    let seat = read("scheduler.seat.jsonl");
    let f = |l: &Value, k: &str| l[k].as_str().unwrap_or("-").to_owned();
    let rows: Vec<[String; 5]> = seat
        .iter()
        .map(|l| {
            [
                f(l, "event"),
                f(l, "why"),
                f(l, "session"),
                f(l, "family"),
                f(l, "from"),
            ]
        })
        .collect();
    let r = |a: &str, b: &str, c: &str, d: &str, e: &str| [a, b, c, d, e].map(str::to_owned);
    assert_eq!(
        rows,
        [
            r("family", "orphan", "q:a1", "q:a1", "q"),
            r("seat", "admit", "q:a1", "q:a1", "-"),
            r("seat", "parent", "q:a2", "q:a1", "-"),
            r("family", "adopt", "q:a1", "q", "q"),
            r("seat", "child", "q", "q", "-"),
            r("unseat", "session_final", "q", "q", "-"),
            r("family", "promote", "q:a1", "q:a1", "q"),
        ]
    );
    assert!(
        seat.iter()
            .all(|l| l["seats"].is_u64() && l["tier"] == "gold")
    );
    let hold = read("scheduler.hold.jsonl");
    let b = hold.iter().find(|l| l["session"] == "q:a3").unwrap();
    assert_eq!(
        (b["family"].as_str(), b["parent"].as_str()),
        (Some("q"), Some("q"))
    );
    // While q held the seat with q:a1 and q:a2 riding.
    let seats = read("scheduler.seats.jsonl");
    assert!(
        seats
            .iter()
            .any(|l| l["tiers"]["gold"]["seated"] == 1 && l["tiers"]["gold"]["riders"] == 2),
        "{seats:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A subagent whose (tier, class) differs from its family root's is a family of
/// its own (warned, counted), whether its parent is in play or arrives later.
#[tokio::test(start_paused = true)]
async fn a_member_of_another_tier_or_class_is_a_family_of_its_own() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let p = ctx("p", "gold", false);
    offer(&mut s, "p1", &p, 50);
    gate.dispatched(&head("p1", &p), None);
    let odd = sub("p:a1", "p", "silver");
    offer(&mut s, "a1", &odd, 50);
    gate.dispatched(&head("a1", &odd), None);
    {
        let state = s.inner().state.lock();
        assert!(state.table.get("p:a1").unwrap().is_top());
        assert_eq!(state.table.tier_load("silver").seats, 1);
        assert_eq!(state.table.tier_load("gold").seats, 1);
    }
    // An orphan of another tier than its arriving parent: not adopted.
    let o = sub("q:a1", "q", "silver");
    offer(&mut s, "o1", &o, 50);
    gate.dispatched(&head("o1", &o), None);
    let q = ctx("q", "gold", false);
    offer(&mut s, "q1", &q, 50);
    let state = s.inner().state.lock();
    assert!(state.table.get("q:a1").unwrap().is_top());
    assert!(
        state.table.get("q").unwrap().is_waiting() || state.table.get("q").unwrap().is_seated()
    );
    assert_eq!(state.table.tier_load("silver").seats, 2);
    drop(state);
    assert_eq!(s.stats().family_mismatches, 2);
}

/// FAMILY-AUDIT 5: every turn in flight counts, a family's members' included; duty is
/// turns in flight per family seat, not clamped at 1, so the live cap and the decode
/// forecast see a family fanning out.
#[tokio::test(start_paused = true)]
async fn a_family_fanning_out_counts_every_turn_in_flight() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let p = ctx("p", "gold", false);
    offer(&mut s, "p1", &p, 50);
    gate.dispatched(&head("p1", &p), None);
    for (id, r) in [("p:a1", "a1"), ("p:a2", "a2"), ("p:a3", "a3")] {
        let m = sub(id, "p", "gold");
        offer(&mut s, r, &m, 50);
        gate.dispatched(&head(r, &m), None);
    }
    {
        let state = s.inner().state.lock();
        let l = state.table.class_load("standard");
        assert_eq!((l.seats, l.in_flight), (1, 4));
        assert_eq!(state.table.tier_load("gold").in_flight, 4);
        assert_eq!(state.table.tier_load("gold").in_flight_tokens, 200);
    }
    tokio::time::advance(Duration::from_secs(2)).await;
    s.tick();
    let duty = s.inner().state.lock().duty()["standard"];
    assert!((duty - 4.0).abs() < 1e-9, "four turns on one seat: {duty}");
}

/// The family in-flight cap: with another family in flight (HOT share 900 / 2 = 450) and
/// the tier's HOT room short, a rider's first turn waits, and goes once the other family's
/// turn ends. A seated member's later turn over the share waits on its own lane, is never
/// refused (no due time), and goes once its family's turn ends. While the tier's HOT room
/// takes the turn, nobody waits for it and it goes at once.
#[tokio::test(start_paused = true)]
async fn a_family_runs_at_most_its_share_in_flight() {
    let mut s = scheduler_dram(kv_only(), 1_000, 100_000);
    let gate = s.dispatch_gate().unwrap();
    let q = ctx("q", "silver", false);
    offer(&mut s, "q1", &q, 400);
    gate.dispatched(&head("q1", &q), None);
    let p = ctx("p", "silver", false);
    offer(&mut s, "p1", &p, 300);
    gate.dispatched(&head("p1", &p), None);
    // The rider: the tier's HOT room is 200, its turn needs 300.
    let a = sub("p:a1", "p", "silver");
    offer(&mut s, "a1", &a, 300);
    assert!(is_hold(gate.check(&head("a1", &a))));
    finish(&mut s, "q1", 400).await;
    assert_eq!(gate.check(&head("a1", &a)), go(), "share 900 with q idle");
    gate.dispatched(&head("a1", &a), None);
    finish(&mut s, "a1", 300).await;
    // q in flight again; a seated member's next turn over the share waits.
    offer(&mut s, "q2", &q, 400);
    assert_eq!(gate.check(&head("q2", &q)), go());
    gate.dispatched(&head("q2", &q), None);
    let queued = offer(&mut s, "a2", &a, 300);
    assert!(
        queued.due_at().is_none(),
        "a seated member's turn is never refused"
    );
    assert!(
        s.inner()
            .state
            .lock()
            .table
            .get("p:a1")
            .unwrap()
            .is_seated()
    );
    assert!(is_hold(gate.check(&head("a2", &a))));
    assert_eq!(s.stats().holds["family_cap"].held, 1);
    let held = || s.inner().state.lock().held_turns();
    let key = ("silver".to_owned(), "standard".to_owned(), "family_cap");
    assert_eq!(held(), BTreeMap::from([(key, 1)]));
    finish(&mut s, "p1", 300).await;
    assert_eq!(gate.check(&head("a2", &a)), go());
    assert!(s.inner().state.lock().held_turns().is_empty());
    // The tier's HOT room takes the turn: it goes at once.
    let mut s = scheduler_dram(kv_only(), 1_000, 100_000);
    let gate = s.dispatch_gate().unwrap();
    offer(&mut s, "q1", &q, 100);
    gate.dispatched(&head("q1", &q), None);
    offer(&mut s, "p1", &p, 300);
    gate.dispatched(&head("p1", &p), None);
    offer(&mut s, "a1", &a, 200);
    assert_eq!(gate.check(&head("a1", &a)), go());
}

/// Least-served first: a family's attained service is the engine time of its
/// completed turns, on its root; a promoted heir inherits it, and an arriving parent takes
/// its orphan family's.
#[tokio::test(start_paused = true)]
async fn a_familys_attained_service_follows_the_family() {
    let mut s = scheduler_dram(kv_only(), 1_000, 100_000);
    let gate = s.dispatch_gate().unwrap();
    let p = ctx("p", "gold", true);
    offer(&mut s, "p1", &p, 100);
    gate.dispatched(&head("p1", &p), None);
    let a = sub("p:a1", "p", "gold");
    offer(&mut s, "a1", &a, 50);
    gate.dispatched(&head("a1", &a), None);
    tokio::time::advance(Duration::from_secs(3)).await;
    finish(&mut s, "a1", 60).await;
    {
        let state = s.inner().state.lock();
        assert!((state.table.get("p").unwrap().served_s - 3.0).abs() < 1e-6);
    }
    tokio::time::advance(Duration::from_secs(2)).await;
    // p's last request ends it: its member is promoted and inherits 3 + 5 s.
    finish(&mut s, "p1", 100).await;
    {
        let state = s.inner().state.lock();
        let heir = state.table.get("p:a1").unwrap();
        assert!(heir.is_top());
        assert!((heir.served_s - 8.0).abs() < 1e-6, "{}", heir.served_s);
    }
    // An orphan family's service moves to its parent when it arrives.
    let o = sub("q:a1", "q", "gold");
    offer(&mut s, "o1", &o, 50);
    gate.dispatched(&head("o1", &o), None);
    tokio::time::advance(Duration::from_secs(4)).await;
    finish(&mut s, "o1", 60).await;
    let q = ctx("q", "gold", false);
    offer(&mut s, "q1", &q, 10);
    let state = s.inner().state.lock();
    assert!((state.table.get("q").unwrap().served_s - 4.0).abs() < 1e-6);
    assert_eq!(state.table.get("q:a1").unwrap().served_s, 0.0);
    crate::session::tests::check(&state.table);
}

/// The family views and the `sessions` count read families (a root and its subagent are one).
#[tokio::test(start_paused = true)]
async fn the_session_views_count_the_fairness_unit() {
    let mut s = scheduler(kv_only(), 10_000);
    let gate = s.dispatch_gate().unwrap();
    // Family p (root, a subagent, and a subagent of it) and a lone session g.
    let ss = [
        (ctx("p", "gold", false), "p1"),
        (sub("p:a1", "p", "gold"), "a1"),
        (sub("p:a1:b", "p:a1", "gold"), "b1"),
        (ctx("g", "gold", false), "g1"),
    ];
    for (x, r) in &ss {
        offer(&mut s, r, x, 50);
        gate.dispatched(&head(r, x), None);
        finish(&mut s, r, 60).await;
    }
    let report = s.report();
    let row = report
        .rows
        .iter()
        .find(|r| r.tier == "gold" && r.class == "standard")
        .unwrap();
    assert_eq!(row.sessions, 2);
    assert_eq!(row.turns, 4);
}
