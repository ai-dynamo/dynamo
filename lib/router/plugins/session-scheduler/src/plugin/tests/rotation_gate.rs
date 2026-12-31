// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rotation admission: new families are refused while the wait for a seat is over the limit.

use super::*;

/// `kv_only` with the rotation gate on for silver (bound `limit_s`, quick to arm),
/// retries keeping their place.
fn rotation_config(limit_s: f64) -> SessionSchedulerConfig {
    let mut c = kv_only();
    let ra = &mut c.admission.rotation_admission;
    ra.tiers.insert(
        "silver".to_owned(),
        crate::config::RotationTier {
            max_cycle_wait_s: limit_s,
            keep_place_s: None,
        },
    );
    c
}

/// Nothing turns over (one seat, held by a session that never finishes), so once the
/// silver tier has been backlogged for `MIN_BACKLOG_S` a new family is refused at once with
/// a typed 429 naming `no_capacity`, nothing kept, counted and logged (`gate: rotation`);
/// so is a worker naming a parent the table never saw. Before the meter arms, a waiting
/// member's retry, a seated family's next turn and subagent, and an ungated tier are never
/// refused. Off, nobody is.
#[tokio::test(start_paused = true)]
async fn rotation_gate_refuses_new_families_when_nothing_turns_over() {
    for on in [true, false] {
        let mut c = rotation_config(600.0);
        if !on {
            c.admission.rotation_admission.tiers.clear();
        }
        let dir = std::env::temp_dir().join(format!("ss-rotation-{}-{on}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut s = scheduler(c, 1_000);
        s.inner().state.lock().log = crate::decision_log::DecisionLog::in_dir(&dir);
        let gate = s.dispatch_gate().unwrap();
        let a = ctx("a", "silver", false);
        offer(&mut s, "a1", &a, 600);
        gate.dispatched(&head("a1", &a), None);
        // Before the meter arms: admitted, and it waits.
        let b = ctx("b", "silver", false);
        assert!(try_offer(&mut s, "b1", &b, 600).is_ok());
        for _ in 0..36 {
            pass(&s, 10).await;
        }
        let c1 = ctx("c", "silver", false);
        let r = try_offer(&mut s, "c1", &c1, 600);
        if !on {
            assert!(r.is_ok(), "off: never refused");
            assert!(s.inner().state.lock().rotation_for_test("silver").is_none());
            let _ = std::fs::remove_dir_all(&dir);
            continue;
        }
        {
            let state = s.inner().state.lock();
            let r = state.rotation_for_test("silver").unwrap();
            assert!(r.armed && r.closed && r.broken, "{r:?}");
            assert_eq!((r.seats, r.waiting, r.n), (1, 1, 2.0));
            assert_eq!(r.projected_new_s, None, "unbounded");
        }
        let err = r.expect_err("armed, nothing turns over: refused");
        let e = err
            .downcast_ref::<dynamo_error::DynamoError>()
            .expect("a typed client error");
        assert_eq!(e.error_type(), dynamo_error::ErrorClass::RateLimited);
        assert!(e.to_string().contains("no_capacity"), "{e}");
        assert!(
            s.inner().state.lock().table.get("c").is_none(),
            "no place kept"
        );
        // Members are never judged: a waiter's retry, the seated family's next turn and
        // its subagent.
        refuse(&mut s, "b1").await;
        assert!(try_offer(&mut s, "b1", &b, 600).is_ok());
        complete(&mut s, "a1", 600).await;
        assert!(try_offer(&mut s, "a2", &a, 600).is_ok());
        assert!(try_offer(&mut s, "ac1", &sub("a-child", "a", "silver"), 10).is_ok());
        // A worker naming a parent the table never saw starts a family: refused.
        assert!(try_offer(&mut s, "xw1", &sub("x-worker", "x", "silver"), 600).is_err());
        // An ungated tier.
        assert!(try_offer(&mut s, "g1", &ctx("g", "gold", false), 600).is_ok());
        assert_eq!(s.stats().rotation_refused["silver/new"], 2);
        assert_eq!(
            s.stats().rotation_admitted["silver/new"],
            2,
            "a and b, before arming"
        );
        assert_eq!(s.stats().rotation_closings["silver"], 1);
        s.inner().state.lock().log.flush_all();
        let log = std::fs::read_to_string(dir.join("scheduler.refuse.jsonl")).unwrap();
        let lines: Vec<serde_json::Value> = log
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["gate"], "rotation");
        assert_eq!(lines[0]["session"], "c");
        assert_eq!(lines[0]["reason"], "no_capacity");
        assert_eq!(lines[0]["kind"], "new");
        assert_eq!(lines[0]["seats"], 1);
        assert!(lines[0]["projected_wait_s"].is_null());
        assert_eq!(lines[0]["rules"], serde_json::json!(["forecast"]));
        assert_eq!(lines[1]["parent"], "x");
        let seats = std::fs::read_to_string(dir.join("scheduler.seats.jsonl")).unwrap();
        let last: serde_json::Value = serde_json::from_str(seats.lines().last().unwrap()).unwrap();
        assert_eq!(last["rotation"]["silver"]["closed"], true);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// A family refused early is an offered turn and an offered family; its retries are the same
/// turn, clocked from the first refusal, though the scheduler keeps no place for it.
#[tokio::test(start_paused = true)]
async fn an_early_refusal_counts_as_one_offered_turn_from_its_first_refusal() {
    let mut s = scheduler(rotation_config(600.0), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "silver", false);
    offer(&mut s, "a1", &a, 600);
    gate.dispatched(&head("a1", &a), None);
    first_token(&mut s, "a1").await;
    offer(&mut s, "b1", &ctx("b", "silver", false), 600);
    for _ in 0..36 {
        pass(&s, 10).await;
    }
    let c1 = ctx("c", "silver", false);
    for id in ["c1", "c2", "c3"] {
        assert!(try_offer(&mut s, id, &c1, 100).is_err());
        pass(&s, 10).await;
    }
    complete(&mut s, "a1", 601).await;
    cancel(&mut s, "b1").await;
    let row = |s: &SessionScheduler| s.report().row("silver", "standard").unwrap().clone();
    let r = row(&s);
    assert_eq!((r.turns, r.refusals, r.sessions), (2, 3, 2));
    assert_eq!((r.offered_turns, r.admitted_turns), (Some(0.5), Some(1.0)));
    assert_eq!(r.admitted_families, Some(1.0), "c was never let in");
    // The line clears: c is let in and served at once, 30 s after its first refusal.
    s.inner().state.lock().rotation_meters_clear_for_test();
    offer(&mut s, "c4", &c1, 100);
    assert_eq!(
        s.inner().state.lock().turns["c4"].first_offer,
        Instant::now()
    );
    gate.dispatched(&head("c4", &c1), None);
    first_token(&mut s, "c4").await;
    complete(&mut s, "c4", 101).await;
    let r = row(&s);
    assert_eq!(r.turns, 2);
    assert_eq!((r.offered_turns, r.admitted_turns), (Some(0.5), Some(1.0)));
}

/// With a measured turnover (0.01 seatings per second), one seat and one waiter, a
/// newcomer is projected `(N + 1 - S) / R`: 200 s, then 300 s and 400 s for the next ones
/// admitted before the sweep counts them, and the fourth (500 s) is over .8 x 600 and
/// refused. After the sweep the waiters are counted: still refused, but a lapsed member
/// (admitted up to 1.0 x 600) would be let in.
#[tokio::test(start_paused = true)]
async fn rotation_gate_counts_families_admitted_since_the_sweep() {
    let mut s = scheduler(rotation_config(600.0), 1_000);
    let gate = s.dispatch_gate().unwrap();
    // a ends with its first turn (session final), so its seat frees for b below.
    let a = ctx("a", "silver", true);
    offer(&mut s, "a1", &a, 600);
    gate.dispatched(&head("a1", &a), None);
    offer(&mut s, "b1", &ctx("b", "silver", false), 600);
    s.inner()
        .state
        .lock()
        .set_rotation_rate_for_test("silver", 18.0, Instant::now());
    pass(&s, 1).await;
    {
        let state = s.inner().state.lock();
        let r = state.rotation_for_test("silver").unwrap();
        assert_eq!((r.seats, r.waiting, r.n), (1, 1, 2.0));
        let p = r.projected_new_s.unwrap();
        assert!((p - 200.0).abs() < 1.0, "{p}");
        assert!(!r.closed);
    }
    for id in ["c", "d", "e"] {
        assert!(
            try_offer(&mut s, &format!("{id}1"), &ctx(id, "silver", false), 600).is_ok(),
            "{id}"
        );
    }
    let err = try_offer(&mut s, "f1", &ctx("f", "silver", false), 600).unwrap_err();
    assert!(err.to_string().contains("rotation is full"), "{err}");
    pass(&s, 1).await;
    let before = {
        let state = s.inner().state.lock();
        let r = state.rotation_for_test("silver").unwrap();
        assert_eq!(r.n, 5.0);
        assert!(r.closed && !r.broken, "{r:?}");
        assert!(r.admits(r.rate_per_s, 0.0, 1.0).0 && !r.admits(r.rate_per_s, 0.0, 0.8).0);
        r.rate_per_s.unwrap()
    };
    // A waiter that waited `backlog_wait_s` taking a seat counts in the turnover.
    pass(&s, 10).await;
    complete(&mut s, "a1", 600).await;
    let b = ctx("b", "silver", false);
    assert_eq!(gate.check(&head("b1", &b)), DispatchDecision::go(None));
    gate.dispatched(&head("b1", &b), None);
    pass(&s, 1).await;
    let after = s
        .inner()
        .state
        .lock()
        .rotation_for_test("silver")
        .unwrap()
        .rate_per_s
        .unwrap();
    assert!(after > before * 1.04, "{before} -> {after}");
}

/// An idle member keeps its membership for its lease (fixed 900 s here): counted
/// idle, never judged on return. Past the lease it lapses: counted, a `lease` seat event,
/// its parked booking kept. Its return is judged
/// as a lapsed family: admitted under `LAPSED_ADMIT_BELOW` while newcomers are refused,
/// and its wait to a seat is a returning member's after the lease.
#[tokio::test(start_paused = true)]
async fn an_idle_member_lapses_after_its_lease_and_returns_ahead_of_newcomers() {
    let mut s = scheduler_dram(rotation_config(600.0), 1_000, 10_000);
    let gate = s.dispatch_gate().unwrap();
    let (x, y) = (ctx("x", "silver", false), ctx("y", "silver", false));
    for (r, c) in [("x1", &x), ("y1", &y)] {
        offer(&mut s, r, c, 300);
        gate.dispatched(&head(r, c), None);
    }
    complete(&mut s, "x1", 300).await;
    complete(&mut s, "y1", 300).await;
    park_for_test(&s, "x");
    park_for_test(&s, "y");
    pass(&s, 600).await;
    {
        let state = s.inner().state.lock();
        let r = state.rotation_for_test("silver").unwrap();
        assert_eq!((r.seats, r.idle, r.lapsed), (0, 2, 0));
    }
    pass(&s, 150).await;
    // y comes back within its lease: never judged, whatever the gate reads. It waits under
    // half the bound below, so the gate still takes new families.
    s.inner()
        .state
        .lock()
        .set_rotation_rate_for_test("silver", 0.0, Instant::now());
    assert!(try_offer(&mut s, "y2", &y, 300).is_ok());
    assert!(s.inner().state.lock().table.get("y").unwrap().is_waiting());
    pass(&s, 151).await;
    {
        let state = s.inner().state.lock();
        let xs = state.table.get("x").unwrap();
        assert!(xs.lapsed);
        let r = state.rotation_for_test("silver").unwrap();
        assert_eq!((r.idle, r.lapsed), (0, 1));
    }
    assert_eq!(s.stats().lease_expiries["silver"], 1);
    // Turnover about .005/s, y waiting, no seat (N = 1): newcomer z reads (2 - 0) / .005
    // = about 400 s <= .8 x 600, admitted; w then reads about 595 s > 480, refused; x,
    // lapsed, reads the same 595 s <= 1.0 x 600, admitted.
    s.inner()
        .state
        .lock()
        .set_rotation_rate_for_test("silver", 9.09, Instant::now());
    pass(&s, 1).await;
    assert!(try_offer(&mut s, "z1", &ctx("z", "silver", false), 300).is_ok());
    assert!(try_offer(&mut s, "w1", &ctx("w", "silver", false), 300).is_err());
    assert!(
        try_offer(&mut s, "x2", &x, 300).is_ok(),
        "a lapsed member, ahead"
    );
    {
        let state = s.inner().state.lock();
        let xs = state.table.get("x").unwrap();
        assert!(!xs.lapsed && xs.is_waiting());
        assert_eq!(xs.back_after_lease, Some(true));
    }
    assert_eq!(s.stats().rotation_admitted["silver/lapsed"], 1);
    assert_eq!(s.stats().rotation_refused["silver/new"], 1);
}

/// A family whose idle seat was ended to free KV stays in the rotation like a parked one: it
/// counts in the projection until its lease runs out. The scheduler took the seat, so its return
/// is judged only once its tier no longer keeps its place.
#[tokio::test(start_paused = true)]
async fn a_family_whose_idle_seat_ended_for_kv_keeps_its_place() {
    for (keep, joins) in [(None, true), (Some(950.0), false)] {
        idle_seat_ended_for_kv(keep, joins).await;
    }
}

async fn idle_seat_ended_for_kv(keep: Option<f64>, joins: bool) {
    let mut c = rotation_config(600.0);
    let door = &mut c.admission.rotation_admission;
    door.tiers.get_mut("silver").unwrap().keep_place_s = keep;
    c.admission.sessions.idle_seats = idle_headroom(0.85, 0.50);
    let mut s = scheduler(c, 1_000);
    let gate = s.dispatch_gate().unwrap();
    // 900 booked of 950: past the high mark, x, idle longest, gives its seat up.
    for (id, tokens) in [("x", 500), ("y", 400)] {
        seat_done(&mut s, gate.as_ref(), id, "silver", tokens).await;
        pass(&s, 1).await;
    }
    pass(&s, 61).await;
    let rotation = |s: &SessionScheduler| {
        let state = s.inner().state.lock();
        assert!(state.table.get("x").unwrap().idle_ended);
        let r = state.rotation_for_test("silver").unwrap();
        (r.seats, r.idle, state.table.get("x").unwrap().lapsed)
    };
    pass(&s, 1).await;
    assert_eq!(rotation(&s), (1, 1, false));
    pass(&s, 900).await;
    assert_eq!(rotation(&s), (1, 0, true));
    assert_eq!(s.stats().lease_expiries["silver"], 1);

    // Nothing turns over, and it does not fit: it joins the line if it kept its place, and is
    // refused if not. With a turn that fits it is seated.
    pass(&s, 60).await;
    s.inner()
        .state
        .lock()
        .set_rotation_rate_for_test("silver", 0.0, Instant::now());
    let x = ctx("x", "silver", false);
    let back = try_offer(&mut s, "x2", &x, 600);
    assert_eq!(back.is_ok(), joins, "kept {keep:?}");
    if joins {
        assert!(s.inner().state.lock().table.get("x").unwrap().is_waiting());
        return;
    }
    s.inner()
        .state
        .lock()
        .set_rotation_rate_for_test("silver", 9.09, Instant::now());
    assert!(try_offer(&mut s, "x2", &x, 500).is_ok());
    assert_eq!(gate.check(&head("x2", &x)), go());
    gate.dispatched(&head("x2", &x), None);
    assert!(s.inner().state.lock().table.get("x").unwrap().is_seated());
}

/// A rotation parks a sub-agent with its family. The parent gets its seat back and ends its session
/// before the sub-agent's next turn. The sub-agent now heads the family, whose seat the scheduler
/// took from it: it keeps the place, however late it comes.
#[tokio::test(start_paused = true)]
async fn a_parked_sub_agent_keeps_its_place_when_its_parent_ends() {
    use crate::fairness::{RotateWhy, Rotation, StopBy};
    let mut s = scheduler_dram(rotation_config(600.0), 1_000, 10_000);
    let gate = s.dispatch_gate().unwrap();
    for id in ["a", "p"] {
        seat_done(&mut s, gate.as_ref(), id, "silver", 300).await;
    }
    let c = sub("c", "p", "silver");
    offer(&mut s, "c1", &c, 100);
    assert_eq!(gate.check(&head("c1", &c)), go());
    gate.dispatched(&head("c1", &c), None);
    complete(&mut s, "c1", 100).await;
    let taken = [Rotation {
        session: "p".to_owned(),
        for_tier: "silver".to_owned(),
        why: RotateWhy::Slice,
        stop: StopBy::Hint,
    }];
    s.inner()
        .state
        .lock()
        .apply_rotations_for_test(&taken, Instant::now());
    let last = ctx("p", "silver", true);
    offer(&mut s, "p2", &last, 300);
    assert_eq!(gate.check(&head("p2", &last)), go());
    gate.dispatched(&head("p2", &last), None);
    complete(&mut s, "p2", 300).await;
    pass(&s, 1_000).await;
    offer(&mut s, "w1", &ctx("w", "silver", false), 900);
    pass(&s, 1).await;
    shut_the_door(&s);
    assert!(
        try_offer(&mut s, "n1", &ctx("n", "silver", false), 300).is_err(),
        "a new family"
    );
    let back = try_offer(&mut s, "c2", &c, 100);
    assert!(back.is_ok(), "{}", back.unwrap_err());
}

/// A family back long after its idle seat ended joins the line behind one already waiting. It does
/// not take a seat at once: that seat is gone, and here there is no room for it.
#[tokio::test(start_paused = true)]
async fn a_long_away_family_whose_idle_seat_ended_joins_the_line() {
    let mut c = rotation_config(600.0);
    c.admission.sessions.idle_seats = idle_headroom(0.85, 0.50);
    let mut s = scheduler(c, 1_000);
    let gate = s.dispatch_gate().unwrap();
    for (id, tokens) in [("x", 500), ("y", 400)] {
        seat_done(&mut s, gate.as_ref(), id, "silver", tokens).await;
        pass(&s, 1).await;
    }
    pass(&s, 62).await;
    assert!(s.inner().state.lock().table.get("x").unwrap().idle_ended);
    let y = ctx("y", "silver", false);
    offer(&mut s, "y2", &y, 400);
    assert_eq!(gate.check(&head("y2", &y)), go());
    gate.dispatched(&head("y2", &y), None);
    pass(&s, 900).await;
    let w = ctx("w", "silver", false);
    offer(&mut s, "w1", &w, 600);
    assert!(is_hold(gate.check(&head("w1", &w))), "y runs: no room");
    s.inner()
        .state
        .lock()
        .set_rotation_rate_for_test("silver", 9.09, Instant::now());
    assert!(try_offer(&mut s, "x2", &ctx("x", "silver", false), 600).is_ok());
    let state = s.inner().state.lock();
    let line = in_line(&state);
    assert_eq!(line, ["w", "x"]);
}

/// Live metrics. The gated tier's counters exist from the start (zero), each sweep
/// sets the gauges, and a member getting its seat back observes the cycle-back and
/// returning-member histograms.
#[tokio::test(start_paused = true)]
async fn rotation_metrics_are_exported() {
    use crate::metrics::tests::{labels, series};
    let metrics = prometheus::Registry::new();
    let mut s = scheduler_dram(rotation_config(600.0), 1_000, 10_000);
    {
        let mut state = s.inner().state.lock();
        let export = crate::rotation::RotationExport::new(&metrics, &state.config).unwrap();
        state.set_rotation_export(Arc::new(export));
    }
    let silver = labels(&[("tier", "silver")]);
    let refused_new = labels(&[("tier", "silver"), ("kind", "new")]);
    assert_eq!(
        series(&metrics, "rotation_refusals_total").get(&refused_new),
        Some(&0.0)
    );
    let gate = s.dispatch_gate().unwrap();
    let x = ctx("x", "silver", false);
    offer(&mut s, "x1", &x, 300);
    gate.dispatched(&head("x1", &x), None);
    complete(&mut s, "x1", 300).await;
    park_for_test(&s, "x");
    pass(&s, 30).await;
    assert_eq!(
        series(&metrics, "rotation_idle_members").get(&silver),
        Some(&1.0)
    );
    assert_eq!(
        series(&metrics, "max_cycle_wait_seconds").get(&silver),
        Some(&600.0)
    );
    offer(&mut s, "x2", &x, 300);
    pass(&s, 5).await;
    assert_eq!(gate.check(&head("x2", &x)), DispatchDecision::go(None));
    gate.dispatched(&head("x2", &x), None);
    assert_eq!(
        series(&metrics, "cycle_back_wait_seconds"),
        [(silver, 5.0)].into()
    );
    assert_eq!(
        series(&metrics, "returning_member_wait_seconds"),
        [(labels(&[("tier", "silver"), ("lease", "within")]), 5.0)].into()
    );
}

/// Early refusal is on only for the tiers named, and bad values are refused.
#[test]
fn rotation_admission_values_are_checked() {
    use crate::config::RotationTier;
    let c = crate::config::tests::m1();
    let ra = &c.admission.rotation_admission;
    assert!(ra.tiers.is_empty() && !ra.on(), "off by default");
    assert_eq!(ra.admit_below, 0.8);
    let check = |f: &dyn Fn(&mut crate::config::RotationAdmission)| {
        let mut c = crate::config::tests::m1();
        let ra = &mut c.admission.rotation_admission;
        ra.tiers.insert(
            "silver".to_owned(),
            RotationTier {
                max_cycle_wait_s: 600.0,
                keep_place_s: None,
            },
        );
        f(ra);
        c.validate()
    };
    assert!(check(&|_| {}).is_ok());
    let tier = |t: &'static str, w: f64| {
        move |r: &mut crate::config::RotationAdmission| {
            r.tiers.insert(
                t.to_owned(),
                RotationTier {
                    max_cycle_wait_s: w,
                    keep_place_s: None,
                },
            );
        }
    };
    assert!(check(&tier("platinum", 600.0)).is_err());
    assert!(check(&tier("gold", 600.0)).is_err(), "a protect tier");
    assert!(check(&tier("silver", 0.0)).is_err());
    assert!(check(&|r| r.admit_below = 0.0).is_err());
    assert!(check(&|r| r.admit_below = 1.2).is_err());
}

/// While silver's projected cycle-back wait (`(N - S) / R`, live seats and waiters) is over
/// W, no silver seat is taken (share and yield rotations), but for a higher
/// tier's waiter or by the cycle's own rotations. Under the bound or unarmed nothing is
/// held.
#[tokio::test(start_paused = true)]
async fn an_unseat_is_held_while_the_projection_is_over_the_bound() {
    use crate::fairness::{RotateWhy, Rotation, StopBy};
    // (W, armed, held for silver)
    for (w, armed, held) in [(60.0, true, true), (1e6, true, false), (60.0, false, false)] {
        let mut s = scheduler(rotation_config(w), 1_000);
        let gate = s.dispatch_gate().unwrap();
        seat_done(&mut s, gate.as_ref(), "a", "silver", 300).await;
        // One silver waiter: N 2 on 1 seat; at 0.01/s the projection is 100 s.
        offer(&mut s, "b1", &ctx("b", "silver", false), 900);
        if armed {
            s.inner()
                .state
                .lock()
                .set_rotation_rate_for_test("silver", 18.0, Instant::now());
        }
        pass(&s, 1).await;
        let state = s.inner().state.lock();
        for (why, for_tier, held) in [
            (RotateWhy::Slice, "silver", false),
            (RotateWhy::SliceFloor, "silver", false),
            (RotateWhy::Share, "silver", held),
            (RotateWhy::Yield, "silver", held),
            (RotateWhy::Yield, "gold", false),
        ] {
            let mut rs = vec![Rotation {
                session: "a".into(),
                for_tier: for_tier.into(),
                why,
                stop: StopBy::Idle,
            }];
            state.hold_rotations_for_test(&mut rs);
            assert_eq!(rs.is_empty(), held, "{why:?} for {for_tier}, {w} {armed}");
        }
    }
}

/// A gated tier is one line by time waited: a family back from a rotation goes behind a new one
/// that has waited longer, however much either has been served.
#[tokio::test(start_paused = true)]
async fn a_gated_tier_is_one_line_by_time_waited() {
    let mut s = scheduler(rotation_config(600.0), 1_000);
    let gate = s.dispatch_gate().unwrap();
    for id in ["a", "r"] {
        seat_done(&mut s, gate.as_ref(), id, "silver", 300).await;
    }
    park_for_test(&s, "r");
    s.inner()
        .state
        .lock()
        .table
        .update("r", |r| r.served_s = 300.0);
    let r = ctx("r", "silver", false);
    let line = |s: &SessionScheduler| -> Vec<String> {
        let state = s.inner().state.lock();
        in_line(&state)
    };
    offer(&mut s, "n1", &ctx("n", "silver", false), 900);
    pass(&s, 5).await;
    offer(&mut s, "r-2", &r, 900);
    pass(&s, 5).await;
    offer(&mut s, "m1", &ctx("m", "silver", false), 900);
    assert_eq!(line(&s), ["n", "r", "m"]);
}

/// While a family back from a rotation waits, every unseat of its tier is held but the cycle's (a
/// cycle gives it a seat back, whatever the projection) and one for a higher tier. Once it has waited half the bound a
/// new family is refused.
#[tokio::test(start_paused = true)]
async fn a_waiting_returning_family_holds_other_unseats_and_the_door() {
    use crate::fairness::{RotateWhy, Rotation, StopBy};
    let metrics = prometheus::Registry::new();
    let mut s = scheduler(rotation_config(600.0), 1_000);
    {
        let mut state = s.inner().state.lock();
        let export = crate::rotation::RotationExport::new(&metrics, &state.config).unwrap();
        state.set_rotation_export(Arc::new(export));
    }
    let shown_s = || {
        let name = "returning_family_longest_wait_seconds";
        let silver = crate::metrics::tests::labels(&[("tier", "silver")]);
        crate::metrics::tests::series(&metrics, name)[&silver]
    };
    let gate = s.dispatch_gate().unwrap();
    seat_done(&mut s, gate.as_ref(), "a", "silver", 300).await;
    seat_done(&mut s, gate.as_ref(), "r", "silver", 300).await;
    park_for_test(&s, "r");
    pass(&s, 10).await;
    assert_eq!(shown_s(), 0.0, "r is away, not in line");
    // r comes back with a turn that does not fit: it waits, resumed.
    offer(&mut s, "r-2", &ctx("r", "silver", false), 900);
    offer(&mut s, "n1", &ctx("n", "silver", false), 900);
    {
        let state = s.inner().state.lock();
        assert!(state.table.get("r").unwrap().resumed);
    }
    // A slow turnover: the projection is over the bound.
    s.inner()
        .state
        .lock()
        .set_rotation_rate_for_test("silver", 0.01, Instant::now());
    pass(&s, 1).await;
    {
        let state = s.inner().state.lock();
        for (why, for_tier, goes) in [
            (RotateWhy::Share, "silver", false),
            (RotateWhy::Slice, "silver", true),
            (RotateWhy::SliceFloor, "silver", true),
            (RotateWhy::Yield, "gold", true),
            (RotateWhy::Yield, "bronze", false),
        ] {
            let mut rs = vec![Rotation {
                session: "a".into(),
                for_tier: for_tier.into(),
                why,
                stop: StopBy::Idle,
            }];
            state.hold_rotations_for_test(&mut rs);
            assert_eq!(rs.len() == 1, goes, "{why:?} for {for_tier}");
        }
    }
    for _ in 0..31 {
        pass(&s, 10).await;
    }
    assert!(
        s.inner().state.lock().table.get("r").unwrap().resumed,
        "still waiting"
    );
    // A fast turnover now: only the returning family's wait (310 s >= 300 s) refuses.
    s.inner()
        .state
        .lock()
        .set_rotation_rate_for_test("silver", 1e6, Instant::now());
    let r = try_offer(&mut s, "y1", &ctx("y", "silver", false), 10);
    let why = r.expect_err("a returning family waits").to_string();
    assert!(why.contains("a returning family has waited 3"), "{why}");
    assert!((300.0..=311.0).contains(&shown_s()), "{}", shown_s());
}

/// The gate starts to judge after half the limit of backlog when that is under
/// `MIN_BACKLOG_S`, so a short limit is enforced before its first waiters reach it.
#[tokio::test(start_paused = true)]
async fn a_short_wait_limit_is_enforced_before_its_first_waiters_reach_it() {
    for (limit_s, refused) in [(120.0, true), (600.0, false)] {
        let mut s = scheduler(rotation_config(limit_s), 1_000);
        let gate = s.dispatch_gate().unwrap();
        let a = ctx("a", "silver", false);
        offer(&mut s, "a1", &a, 600);
        gate.dispatched(&head("a1", &a), None);
        offer(&mut s, "b1", &ctx("b", "silver", false), 600);
        let newcomer = |s: &mut SessionScheduler, id: &str| {
            try_offer(s, &format!("{id}1"), &ctx(id, "silver", false), 600).is_err()
        };
        for _ in 0..6 {
            pass(&s, 10).await;
        }
        assert!(!newcomer(&mut s, "c"), "50 s of backlog, limit {limit_s}");
        for _ in 0..4 {
            pass(&s, 10).await;
        }
        assert_eq!(newcomer(&mut s, "d"), refused, "limit {limit_s}");
    }
}

/// New families that wait 2.5 times as long as forecast raise the next forecasts by 2.5, once
/// 20 of them are known, so a family is refused that the plain forecast would let in.
#[tokio::test(start_paused = true)]
async fn late_new_families_raise_the_forecast_for_the_next() {
    let mut s = scheduler(rotation_config(600.0), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let session = |i: usize| ctx(&format!("f{i}"), "silver", true);
    let rate = |s: &SessionScheduler| {
        let mut state = s.inner().state.lock();
        state.set_rotation_rate_for_test("silver", 18.0, Instant::now());
    };
    let rotation = |s: &SessionScheduler| {
        let state = s.inner().state.lock();
        state.rotation_for_test("silver").unwrap().clone()
    };
    offer(&mut s, "r0", &session(0), 600);
    gate.dispatched(&head("r0", &session(0)), None);
    for i in 1..=20 {
        // One seat, given up every 100 s as the meter has it: forecast 100 s, real 250 s.
        rate(&s);
        pass(&s, 1).await;
        assert_eq!(rotation(&s).correction, 1.0, "{i}: too few to judge");
        let (now, next) = (format!("r{}", i - 1), format!("r{i}"));
        assert!(try_offer(&mut s, &next, &session(i), 600).is_ok());
        pass(&s, 249).await;
        complete(&mut s, &now, 600).await;
        pass(&s, 1).await;
        gate.dispatched(&head(&next, &session(i)), None);
    }
    rate(&s);
    pass(&s, 1).await;
    let r = rotation(&s);
    assert_eq!((r.judged, r.within_limit), (20, Some(1.0)));
    assert!((r.correction - 2.5).abs() < 0.02, "{r:?}");
    // The next family is forecast 100 s, 250 s corrected. The one after it 200 s, 500 s
    // corrected: over .8 of 600.
    assert!(try_offer(&mut s, "n1", &session(21), 600).is_ok());
    let err = try_offer(&mut s, "n2", &session(22), 600).unwrap_err();
    assert!(err.to_string().contains("wait 50"), "{err}");
}

/// With nobody of the tier in line and a seat free, a new family gets it at once, whatever the
/// forecast says. With no seat free the forecast decides.
#[tokio::test(start_paused = true)]
async fn a_free_seat_with_nobody_in_line_is_never_refused() {
    let mut s = scheduler(rotation_config(120.0), 1_000);
    let gate = s.dispatch_gate().unwrap();
    seat_done(&mut s, gate.as_ref(), "a", "silver", 300).await;
    // One seat given up in half an hour: one more family is forecast far past the limit.
    let mut state = s.inner().state.lock();
    state.set_rotation_rate_for_test("silver", 1.0, Instant::now());
    drop(state);
    let n = try_offer(&mut s, "n1", &ctx("n", "silver", false), 900);
    assert!(n.is_err(), "it does not fit, so it would wait");
    let m = ctx("m", "silver", false);
    assert!(try_offer(&mut s, "m1", &m, 300).is_ok());
    assert_eq!(gate.check(&head("m1", &m)), go());
}

/// A sub-agent that arrives before its parent is let in and seated as the head of their family.
/// The parent joins it: it is never judged as a new family, however full the rotation is.
#[tokio::test(start_paused = true)]
async fn a_parent_joins_its_seated_sub_agent_whatever_the_door_says() {
    let mut s = scheduler(rotation_config(600.0), 1_000);
    let gate = s.dispatch_gate().unwrap();
    let child = sub("p-child", "p", "silver");
    offer(&mut s, "c1", &child, 600);
    gate.dispatched(&head("c1", &child), None);
    first_token(&mut s, "c1").await;
    offer(&mut s, "w1", &ctx("w", "silver", false), 600);
    pass(&s, 1).await;
    let mut state = s.inner().state.lock();
    state.set_rotation_rate_for_test("silver", 0.0, Instant::now());
    drop(state);
    assert!(
        try_offer(&mut s, "n1", &ctx("n", "silver", false), 600).is_err(),
        "a new family"
    );
    let p = ctx("p", "silver", false);
    let parent = try_offer(&mut s, "p1", &p, 100);
    assert!(parent.is_ok(), "{}", parent.unwrap_err());
    let state = s.inner().state.lock();
    assert!(
        state.table.get("p").unwrap().is_seated(),
        "on the seat of its family"
    );
}

/// A family served before comes back 1,000 s after it lost its seat, while the door is shut. If
/// the scheduler took the seat it joins the line, for as long as its tier keeps places (always by
/// default), behind those already there. After that it is judged as new.
#[tokio::test(start_paused = true)]
async fn a_family_whose_seat_was_taken_is_never_refused_while_it_keeps_its_place() {
    use crate::fairness::{RotateWhy, Rotation, StopBy};
    let cases = [
        (RotateWhy::Slice, None, true),
        (RotateWhy::SliceFloor, None, true),
        (RotateWhy::Slice, Some(1_100.0), true),
        (RotateWhy::Slice, Some(950.0), false),
        // Shorter than the lease: over once it ran out, though the family still counts.
        (RotateWhy::Slice, Some(300.0), false),
        // A guess that the user had gone took it: the scheduler took it all the same.
        (RotateWhy::Gone, None, true),
        (RotateWhy::Gone, Some(950.0), false),
    ];
    for (why, keep, joins) in cases {
        let case = format!("{why:?}, kept {keep:?}");
        let mut c = rotation_config(600.0);
        let ra = &mut c.admission.rotation_admission;
        ra.tiers.get_mut("silver").unwrap().keep_place_s = keep;
        let mut s = scheduler_dram(c, 1_000, 10_000);
        let gate = s.dispatch_gate().unwrap();
        for id in ["x", "r", "a"] {
            seat_done(&mut s, gate.as_ref(), id, "silver", 300).await;
        }
        let rotate = |session: &str, why| Rotation {
            session: session.to_owned(),
            for_tier: "silver".to_owned(),
            why,
            stop: StopBy::Hint,
        };
        let taken = [rotate("x", why)];
        s.inner()
            .state
            .lock()
            .apply_rotations_for_test(&taken, Instant::now());
        pass(&s, if keep == Some(300.0) { 400 } else { 1_000 }).await;
        // One that is still active waits before it.
        let taken = [rotate("r", RotateWhy::Slice)];
        s.inner()
            .state
            .lock()
            .apply_rotations_for_test(&taken, Instant::now());
        offer(&mut s, "r2", &ctx("r", "silver", false), 900);
        pass(&s, 1).await;
        s.inner()
            .state
            .lock()
            .set_rotation_rate_for_test("silver", 0.0, Instant::now());
        let new = try_offer(&mut s, "n1", &ctx("n", "silver", false), 900);
        assert!(new.is_err(), "{case}: the door is shut");
        let x = try_offer(&mut s, "x2", &ctx("x", "silver", false), 900);
        assert_eq!(x.is_ok(), joins, "{case}");
        let state = s.inner().state.lock();
        let line = in_line(&state);
        let want: &[&str] = if joins { &["r", "x"] } else { &["r"] };
        assert_eq!(line, want, "{case}");
        assert_eq!(
            state.table.get("x").unwrap().lapsed,
            !joins && keep != Some(300.0),
            "{case}"
        );
    }
}

/// `kv_only` with silver's door on, every state gauge recorded, and `x`, served before, away for
/// 1,000 s since a rotation took its seat. Nothing turns over: the door is shut.
async fn away_with_the_door_shut(
    keep_place_s: Option<f64>,
) -> (
    SessionScheduler,
    impl Fn(&str) -> Option<f64>,
    Arc<dyn DispatchGate>,
) {
    let metrics = prometheus::Registry::new();
    let mut c = rotation_config(600.0);
    let ra = &mut c.admission.rotation_admission;
    ra.tiers.get_mut("silver").unwrap().keep_place_s = keep_place_s;
    let mut s = scheduler_dram(c, 1_000, 10_000);
    {
        let mut state = s.inner().state.lock();
        let export = crate::rotation::RotationExport::new(&metrics, &state.config).unwrap();
        state.set_rotation_export(Arc::new(export));
        state.telemetry = crate::telemetry::Telemetry::new(&metrics, &state.config).unwrap();
    }
    let gate = s.dispatch_gate().unwrap();
    seat_done(&mut s, gate.as_ref(), "x", "silver", 300).await;
    park_for_test(&s, "x");
    pass(&s, 1_000).await;
    shut_the_door(&s);
    let last = move |metric: &str| {
        let rows = crate::metrics::tests::series(&metrics, metric);
        let row = rows.iter().find(|(labels, _)| labels["tier"] == "silver");
        row.map(|(_, value)| *value)
    };
    (s, last, gate)
}

fn shut_the_door(s: &SessionScheduler) {
    let mut state = s.inner().state.lock();
    state.set_rotation_rate_for_test("silver", 0.0, Instant::now());
}

/// A family that keeps its place joins the line: it is waiting, not resting, from its return, and
/// starved once past the limit.
#[tokio::test(start_paused = true)]
async fn a_returning_family_is_shown_in_line() {
    let (mut s, last, gate) = away_with_the_door_shut(None).await;
    assert_eq!(last("parked_sessions"), Some(1.0), "away: resting");
    let x = ctx("x", "silver", false);
    assert!(try_offer(&mut s, "x2", &x, 300).is_ok());
    for (secs, waited, starved) in [(120, 120.0, 0.0), (490, 610.0, 1.0)] {
        pass(&s, secs).await;
        assert_eq!(last("parked_sessions"), Some(0.0));
        assert_eq!(last("lobby_sessions"), Some(1.0));
        assert_eq!(last("lobby_oldest_wait_seconds"), Some(waited));
        assert_eq!(last("starved_families"), Some(starved));
        assert_eq!(last("refused_families"), Some(0.0));
    }
    gate.dispatched(&head("x2", &x), None);
    assert_eq!(last("cycle_back_wait_seconds"), Some(610.0));
    assert_eq!(last("returning_member_wait_seconds"), Some(610.0));
}

/// Families refused at the door, one let in before and one new with a sub-agent, are shown as
/// refused, not resting or in line, until they are let in or stop retrying. The wait of the one
/// let in again counts from its first refusal; its turn is one offered turn, late.
#[tokio::test(start_paused = true)]
async fn refused_families_are_shown_as_refused_while_they_retry() {
    let (mut s, last, gate) = away_with_the_door_shut(Some(900.0)).await;
    let dir = std::env::temp_dir().join(format!("ss-refused-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    s = s.with_log(crate::decision_log::DecisionLog::in_dir(&dir));
    let x = ctx("x", "silver", false);
    let (n, child) = (ctx("n", "silver", false), sub("n:s1", "n", "silver"));
    let gauges = |refused: f64, oldest: f64, parked: f64| {
        assert_eq!(last("refused_families"), Some(refused));
        assert_eq!(last("refused_oldest_wait_seconds"), Some(oldest));
        assert_eq!(last("parked_sessions"), Some(parked));
        assert_eq!(last("lobby_sessions"), Some(0.0));
        assert_eq!(last("lobby_oldest_wait_seconds"), Some(0.0));
        assert_eq!(last("starved_families"), Some(0.0));
    };
    // Too large for the room left, so no free seat lets them in.
    for _ in 0..12 {
        for (turn, who) in [("x2", &x), ("n1", &n), ("c1", &child)] {
            assert!(try_offer(&mut s, turn, who, 50_000).is_err());
        }
        pass(&s, 10).await;
        shut_the_door(&s);
    }
    gauges(2.0, 120.0, 0.0);
    // x is let in; n's client gives up, 120 s after its last try.
    s.inner().state.lock().rotation_meters_clear_for_test();
    assert!(try_offer(&mut s, "x2", &x, 300).is_ok());
    pass(&s, 5).await;
    assert_eq!(last("refused_families"), Some(2.0), "refreshed every 10 s");
    gate.dispatched(&head("x2", &x), None);
    assert_eq!(last("cycle_back_wait_seconds"), Some(125.0));
    assert_eq!(last("returning_member_wait_seconds"), Some(125.0));
    first_token(&mut s, "x2").await;
    complete(&mut s, "x2", 301).await;
    let row = s.report().row("silver", "standard").unwrap().clone();
    assert_eq!((row.refusals, row.turns), (36, 4), "x-1, x2, n1, c1");
    pass(&s, 10).await;
    assert_eq!(last("refused_families"), Some(1.0), "x is in");
    pass(&s, 120).await;
    gauges(0.0, 0.0, 0.0);
    s.inner().state.lock().log.flush_all();
    let log = std::fs::read_to_string(dir.join("scheduler.seats.jsonl")).unwrap();
    let most = log
        .lines()
        .filter_map(|l| {
            let line: serde_json::Value = serde_json::from_str(l).unwrap();
            line["refused"]["silver"]["families"].as_u64()
        })
        .max();
    assert_eq!(most, Some(2));
    let _ = std::fs::remove_dir_all(&dir);
}
