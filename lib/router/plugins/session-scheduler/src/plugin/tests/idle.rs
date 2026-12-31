// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Idle seats: when they end, and who gets the room.

use super::*;

#[tokio::test(start_paused = true)]
async fn a_session_idle_past_its_limit_ends_and_is_reseated_when_it_returns() {
    let mut c = kv_only();
    c.admission.sessions.idle_end_s = 60.0;
    let mut s = scheduler(c, 1_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "silver", false);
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
    tokio::time::advance(Duration::from_secs(61)).await;
    s.tick();
    assert_eq!(s.inner().state.lock().table.tier_load("silver").seats, 0);
    let r = offer(&mut s, "a2", &a, 300);
    assert_eq!(r.due_at(), None, "re-seated at once");
    assert_eq!(gate.check(&head("a2", &a)), DispatchDecision::go(None));
}

/// An idle-ended session of a protect tier that comes back re-seats at once, past its
/// tier's own cap too, and is never refused.
#[tokio::test(start_paused = true)]
async fn an_idle_ended_session_back_at_its_protect_cap_reseats_at_once() {
    let mut c = kv_only();
    c.admission.sessions.idle_end_s = 60.0;
    let mut s = scheduler(c, 100_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "gold", false);
    seat_done(&mut s, gate.as_ref(), "a", "gold", 100).await;
    tokio::time::advance(Duration::from_secs(50)).await;
    seat_done(&mut s, gate.as_ref(), "b", "gold", 100).await;
    tokio::time::advance(Duration::from_secs(11)).await;
    s.tick();
    {
        let mut st = s.inner().state.lock();
        assert_eq!(
            st.table.tier_load("gold").seats,
            1,
            "a ended idle, b seated"
        );
        st.set_protect_cap_for_test("gold", 1.0);
    }
    let r = offer(&mut s, "a2", &a, 200);
    assert_eq!(r.due_at(), None, "never refused");
    assert_eq!(gate.check(&head("a2", &a)), DispatchDecision::go(None));
    assert_eq!(s.inner().state.lock().table.tier_load("gold").seats, 2);
}

/// A turn more than an hour after its session's last turn ended is
/// counted per tier, whether the session was idle-ended (`idle_end_s` 3600) or kept.
#[tokio::test(start_paused = true)]
async fn returns_after_an_hour_idle_are_counted_per_tier() {
    for idle_end in [3_600.0, 86_400.0] {
        let mut config = kv_only();
        config.admission.sessions.idle_end_s = idle_end;
        let mut s = scheduler_pool(config, parked_pool());
        let gate = s.dispatch_gate().unwrap();
        seat_done(&mut s, gate.as_ref(), "a", "silver", 100).await;
        tokio::time::advance(Duration::from_secs(3_000)).await;
        let a = ctx("a", "silver", false);
        offer(&mut s, "a2", &a, 120);
        assert!(s.stats().returns_after_long_idle.is_empty(), "{idle_end}");
        gate.dispatched(&head("a2", &a), None);
        complete(&mut s, "a2", 120).await;
        tokio::time::advance(Duration::from_secs(3_700)).await;
        s.tick();
        offer(&mut s, "a3", &a, 140);
        assert_eq!(
            s.stats().returns_after_long_idle.get("silver"),
            Some(&1),
            "{idle_end}"
        );
    }
}

/// An idle seat past 2 x
/// its hinted think ends for a head of its tier held on TOTAL (state kept, booking released);
/// one within it stays. Off, both stay and the head waits.
#[tokio::test(start_paused = true)]
async fn idle_seats_give_way_to_a_head_held_on_total() {
    for on in [false, true] {
        let mut config = kv_only();
        config.admission.sessions.idle_end_s = 86_400.0;
        if on {
            config.admission.sessions.idle_seats = idle_ends_for_heads();
        }
        let mut s = scheduler_pool(config, parked_pool());
        let gate = s.dispatch_gate().unwrap();
        seat_done(&mut s, gate.as_ref(), "old", "silver", 500).await;
        s.inner().state.lock().table.update("old", |x| {
            x.hints.next_think_s = Some(30.0);
            x.at_stop = false;
        });
        tokio::time::advance(Duration::from_secs(100)).await;
        seat_done(&mut s, gate.as_ref(), "new", "silver", 500).await;
        s.inner().state.lock().table.update("new", |x| {
            x.hints.next_think_s = Some(30.0);
            x.at_stop = false;
        });
        tokio::time::advance(Duration::from_secs(10)).await;
        // TOTAL 1140, booked 1000: g (300) is held on TOTAL.
        let g = ctx("g", "silver", false);
        offer(&mut s, "g1", &g, 300);
        tokio::time::advance(Duration::from_secs(1)).await;
        s.tick();
        let state = s.inner().state.lock();
        let old = state.table.get("old").unwrap();
        assert_eq!(old.state == SeatState::Ended, on, "on {on}");
        assert!(
            state.table.get("new").unwrap().is_seated(),
            "idle 11 s < 60 s"
        );
        drop(state);
        assert_eq!(s.stats().idle_seat_yields, u64::from(on));
        let go = gate.check(&head("g1", &g)) == DispatchDecision::go(None);
        assert_eq!(go, on);
    }
}

/// A family refused at its wait limit has no request until its client tries again: no idle seat
/// ends for it before that. One does for a family behind it that has a request.
#[tokio::test(start_paused = true)]
async fn no_idle_seat_ends_for_a_refused_family_that_is_away() {
    for back in [true, false] {
        idle_seat_and_an_away_family(back).await;
    }
}

async fn idle_seat_and_an_away_family(back: bool) {
    let mut config = kv_only();
    config.admission.sessions.idle_end_s = 86_400.0;
    config.admission.sessions.idle_seats = idle_ends_for_heads();
    let mut s = scheduler_pool(config, parked_pool());
    let gate = s.dispatch_gate().unwrap();
    // A seat whose idle time counts from its last turn; g waits its whole limit beside it.
    seat_done(&mut s, gate.as_ref(), "old", "silver", 1_000).await;
    let think = |s: &SessionScheduler, think_s: f64| {
        s.inner().state.lock().table.update("old", |x| {
            x.hints.next_think_s = Some(think_s);
            x.at_stop = false;
        });
    };
    let seated =
        |s: &SessionScheduler| s.inner().state.lock().table.get("old").unwrap().is_seated();
    let g = ctx("g", "silver", false);
    offer(&mut s, "g1", &g, 300);
    think(&s, 500.0);
    tokio::time::advance(Duration::from_secs(601)).await;
    refuse(&mut s, "g1").await;
    think(&s, 30.0);
    s.tick();
    assert!(seated(&s), "nobody to end it for");
    if back {
        offer(&mut s, "g2", &g, 300);
    } else {
        offer(&mut s, "h1", &ctx("h", "silver", false), 300);
    }
    tokio::time::advance(Duration::from_secs(1)).await;
    s.tick();
    assert!(!seated(&s), "g back {back}, else h behind it");
}

/// A higher tier's idle seat gives way to a lower tier's head held on TOTAL
/// only once idle past `any_tier_after_s`; a recent one stays. With the threshold at 24 h,
/// neither ends and the head waits (24 h D m1par: idle gold seats held TOTAL, silver fell
/// under its floor).
#[tokio::test(start_paused = true)]
async fn a_higher_tiers_seat_gives_way_only_after_any_tier_after_s() {
    for after in [86_400.0, 3_600.0] {
        let on = after < 86_400.0;
        let mut config = kv_only();
        config.admission.sessions.idle_end_s = 86_400.0;
        config.admission.sessions.idle_seats = IdleSeats {
            any_tier_after_s: after,
            ..idle_ends_for_heads()
        };
        let mut s = scheduler_pool(config, parked_pool());
        let gate = s.dispatch_gate().unwrap();
        seat_done(&mut s, gate.as_ref(), "old", "gold", 500).await;
        tokio::time::advance(Duration::from_secs(4_000)).await;
        seat_done(&mut s, gate.as_ref(), "new", "gold", 500).await;
        tokio::time::advance(Duration::from_secs(100)).await;
        // TOTAL 1140, booked 1000: silver h (300) is held on TOTAL.
        let h = ctx("h", "silver", false);
        offer(&mut s, "h1", &h, 300);
        tokio::time::advance(Duration::from_secs(1)).await;
        s.tick();
        let state = s.inner().state.lock();
        assert_eq!(
            state.table.get("old").unwrap().state == SeatState::Ended,
            on,
            "after {after}"
        );
        assert!(
            state.table.get("new").unwrap().is_seated(),
            "idle 101 s < {after} s"
        );
        drop(state);
        assert_eq!(s.stats().idle_seat_yields, u64::from(on));
        let go = gate.check(&head("h1", &h)) == DispatchDecision::go(None);
        assert_eq!(go, on, "after {after}");
    }
}

/// Idle seats end before
/// any head is held, once booked TOTAL is above `high` x the budget, lowest tier first and
/// then least recently active, until booked TOTAL is at or below `low` x the budget; a seat
/// within `max(think_mult x hinted think, min_idle_s)` stays. TOTAL 1140, booked 1000 by
/// gold `g` (idle 200 s) and silver `s` (idle 100 s, or 40 s); no head is waiting.
#[tokio::test(start_paused = true)]
async fn idle_seats_free_total_headroom_before_any_head_is_held() {
    // (headroom, silver's hinted think, s idle for, ended g, ended s)
    let cases = [
        (None, 30.0, 99, false, false),
        (Some((0.90, 0.50)), 30.0, 99, false, false), // 1000 <= 1026: under the high mark
        (Some((0.85, 0.50)), 30.0, 99, false, true),  // frees 430: silver first
        (Some((0.85, 0.30)), 30.0, 99, true, true),   // frees 658: both
        (Some((0.85, 0.50)), 60.0, 99, true, false),  // s within 2 x 60 s: g instead
        (Some((0.85, 0.50)), 5.0, 40, true, false),   // s within min_idle_s 60: g instead
    ];
    for (hr, think, after, want_g, want_s) in cases {
        let mut config = kv_only();
        config.admission.sessions.idle_end_s = 86_400.0;
        let (high, low) = hr.unwrap_or((f64::INFINITY, f64::INFINITY));
        config.admission.sessions.idle_seats = idle_headroom(high, low);
        let mut s = scheduler_pool(config, parked_pool());
        let gate = s.dispatch_gate().unwrap();
        seat_done(&mut s, gate.as_ref(), "g", "gold", 500).await;
        tokio::time::advance(Duration::from_secs(100)).await;
        seat_done(&mut s, gate.as_ref(), "s", "silver", 500).await;
        for (id, t) in [("g", 30.0), ("s", think)] {
            s.inner().state.lock().table.update(id, |x| {
                x.hints.next_think_s = Some(t);
                x.at_stop = false;
            });
        }
        tokio::time::advance(Duration::from_secs(after)).await;
        s.tick();
        let state = s.inner().state.lock();
        let ended = |id| state.table.get(id).unwrap().state == SeatState::Ended;
        assert_eq!((ended("g"), ended("s")), (want_g, want_s), "{hr:?} {think}");
        let booked = state.table.booked().1;
        drop(state);
        let n = u64::from(want_g) + u64::from(want_s);
        assert_eq!(s.stats().idle_headroom_ends, n, "{hr:?} {think}");
        assert_eq!(s.stats().idle_seat_yields, 0, "no head was held");
        assert_eq!(booked, 1_000 - 500 * n, "{hr:?} {think}");
    }
}

/// The idle-seat headroom marks are shares of the shared pool's budget: 1,000 booked by two
/// idle seats is over .85 of the HBM (1,000) but far under .85 of a 6,000 pool, so nobody
/// ends; over .85 of a pool of 1,200 (budget 1,140) silver ends, as with a host tier.
#[tokio::test(start_paused = true)]
async fn idle_headroom_measures_against_the_shared_pool() {
    for (pool_tokens, want_s) in [(6_000, false), (1_200, true)] {
        let mut config = kv_only();
        config.admission.checks.kv_aware.shared_pool = shared(pool_tokens);
        config.admission.sessions.idle_end_s = 86_400.0;
        config.admission.sessions.idle_seats = idle_headroom(0.85, 0.50);
        let pool = PoolSnapshot {
            total_dram_tokens: 0,
            ..parked_pool()
        };
        let mut s = scheduler_pool(config, pool);
        let gate = s.dispatch_gate().unwrap();
        for (id, tier) in [("g", "gold"), ("s", "silver")] {
            seat_done(&mut s, gate.as_ref(), id, tier, 500).await;
            s.inner().state.lock().table.update(id, |x| {
                x.hints.next_think_s = Some(30.0);
                x.at_stop = false;
            });
        }
        tokio::time::advance(Duration::from_secs(99)).await;
        s.tick();
        let state = s.inner().state.lock();
        let ended = |id| state.table.get(id).unwrap().state == SeatState::Ended;
        assert_eq!((ended("g"), ended("s")), (false, want_s), "{pool_tokens}");
        drop(state);
        assert_eq!(s.stats().idle_headroom_ends, u64::from(want_s));
    }
}

/// `long_think_need` helper: four seats of 250 (TOTAL 1140, booked 1000) of `tier`,
/// each whose latest turn hinted `think` s, idle `idle` s; then, with `head` set, a head of
/// that tier (300, short 160) is held on TOTAL and the scheduler ticks.
async fn long_need_run(
    rules: IdleSeats,
    tier: &str,
    think: f64,
    idle: u64,
    head_tier: Option<&str>,
    turns: Option<(usize, usize)>,
) -> (SessionScheduler, bool) {
    long_need_run_mixed(rules, tier, [Some(think); 4], idle, head_tier, turns).await
}

/// [`long_need_run`] with each seat's own think hint (`None`: the client sent none) for
/// seats a, b, c, d; their turns end at the same instant, so the yield's order among
/// equally idle seats is by id.
async fn long_need_run_mixed(
    rules: IdleSeats,
    tier: &str,
    thinks: [Option<f64>; 4],
    idle: u64,
    head_tier: Option<&str>,
    turns: Option<(usize, usize)>,
) -> (SessionScheduler, bool) {
    let mut config = kv_only();
    config.admission.sessions.idle_end_s = 86_400.0;
    config.admission.sessions.idle_seats = rules;
    let mut s = scheduler_pool(config, parked_pool());
    let gate = s.dispatch_gate().unwrap();
    for (id, think) in ["a", "b", "c", "d"].into_iter().zip(thinks) {
        seat_done(&mut s, gate.as_ref(), id, tier, 250).await;
        s.inner().state.lock().table.update(id, |x| {
            x.hints.next_think_s = think;
            x.at_stop = false;
        });
    }
    tokio::time::advance(Duration::from_secs(idle)).await;
    if let Some((n, met)) = turns {
        s.inner()
            .state
            .lock()
            .returning_turns_for_test(tier, Instant::now(), n, met);
    }
    let mut go = false;
    if let Some(ht) = head_tier {
        let g = ctx("g", ht, false);
        offer(&mut s, "g1", &g, 300);
        tokio::time::advance(Duration::from_secs(1)).await;
        s.tick();
        go = gate.check(&head("g1", &g)) == DispatchDecision::go(None);
    } else {
        s.tick();
    }
    (s, go)
}

/// `long_think_need`, clause (a): a seat on a long hinted think (>= `long_think_s`)
/// idle past `min_idle_s` gives way only to a head of its tier or a higher one held on
/// TOTAL. With no head held, the headroom path keeps it (plain `long_think_s` ends it);
/// a lower tier's head does not take it; a short think or one idle under `min_idle_s`
/// stays.
#[tokio::test(start_paused = true)]
async fn a_long_think_gives_way_only_to_a_held_head_of_its_tier_or_higher() {
    // (seat tier, think, idle s, head tier, long ends, headroom ends, head goes)
    type Case<'a> = (&'a str, f64, u64, Option<&'a str>, u64, u64, bool);
    let cases: [Case; 6] = [
        ("silver", 300.0, 70, None, 0, 0, false), // need: no head, none end
        ("silver", 300.0, 70, Some("silver"), 1, 0, true), // same tier held
        ("silver", 300.0, 70, Some("gold"), 1, 0, true), // higher tier held
        ("gold", 300.0, 70, Some("silver"), 0, 0, false), // lower tier held
        ("silver", 100.0, 70, Some("silver"), 0, 0, false), // short think
        ("silver", 300.0, 30, Some("silver"), 0, 0, false), // under min_idle_s
    ];
    for (tier, think, idle, ht, want_long, want_hr, want_go) in cases {
        let (s, go) = long_need_run(idle_headroom(0.85, 0.50), tier, think, idle, ht, None).await;
        let why = format!("{tier} {think} {idle} {ht:?}");
        assert_eq!(s.stats().idle_long_ends, want_long, "{why}");
        assert_eq!(s.stats().idle_headroom_ends, want_hr, "{why}");
        assert_eq!(s.stats().idle_seat_yields, 0, "{why}");
        assert_eq!(go, want_go, "{why}");
        if want_long > 0 {
            let state = s.inner().state.lock();
            let backs = ["a", "b", "c", "d"]
                .iter()
                .filter(|id| state.table.get(id).unwrap().long_think_ended)
                .count();
            assert_eq!(backs, 1, "an idle_long end marks the next turn returning");
        }
    }
}

/// A seat whose client sends no think hint gives way to a held head once idle for the least
/// wait, 60 s, as a plain yield: it is never a long think.
#[tokio::test(start_paused = true)]
async fn a_seat_without_a_think_hint_gives_way_after_the_least_wait() {
    for (idle, ends) in [(30, false), (70, true)] {
        let (s, go) = long_need_run_mixed(
            idle_ends_for_heads(),
            "silver",
            [None; 4],
            idle,
            Some("silver"),
            None,
        )
        .await;
        let st = s.stats();
        assert_eq!(
            (st.idle_seat_yields, st.idle_long_ends, go),
            (u64::from(ends), 0, ends),
            "idle {idle}"
        );
    }
}

/// Hinted and unhinted idle seats mixed. Equally idle seats give way in their usual
/// order (here by id) whichever carries the hint: a long think (300 s, past 60 s, need and
/// guard open) gives way as `idle_long`, an unhinted seat as `idle_yield`, and neither jumps
/// the other. A short hinted think (100 s, so 200 s) still holds its seat, and the next
/// seat, unhinted, gives way instead.
#[tokio::test(start_paused = true)]
async fn hinted_and_unhinted_idle_seats_give_way_in_the_same_order() {
    let (l, n) = (Some(300.0), None);
    // (thinks for a b c d, idle_yield ends, idle_long ends, the ended seat)
    let cases = [
        ([n, n, l, l], 1, 0, "a"),
        ([l, l, n, n], 0, 1, "a"),
        ([n, l, l, l], 1, 0, "a"),
        ([l, n, n, n], 0, 1, "a"),
        ([Some(100.0), n, l, l], 1, 0, "b"),
        ([Some(100.0), l, n, n], 0, 1, "b"),
    ];
    for (thinks, want_yield, want_long, gone) in cases {
        let (s, go) = long_need_run_mixed(
            idle_ends_for_heads(),
            "silver",
            thinks,
            70,
            Some("silver"),
            None,
        )
        .await;
        let why = format!("{thinks:?}");
        assert_eq!(s.stats().idle_seat_yields, want_yield, "{why}");
        assert_eq!(s.stats().idle_long_ends, want_long, "{why}");
        assert!(go, "{why}");
        let state = s.inner().state.lock();
        let ended: Vec<&str> = ["a", "b", "c", "d"]
            .into_iter()
            .filter(|id| state.table.get(id).unwrap().idle_ended)
            .collect();
        assert_eq!(ended, [gone], "{why}");
    }
}

/// A tier's seats on a long think give way only while the turns that came back after one
/// were on time at its target plus the margin (silver .70 + .02); too few such turns do not
/// stop them.
#[tokio::test(start_paused = true)]
async fn a_long_think_keeps_its_seat_while_such_turns_come_back_late() {
    // (turns back, on time, a seat ends)
    for (n, met, want) in [(20, 15, true), (20, 14, false), (9, 0, true)] {
        let (s, go) = long_need_run(
            idle_ends_for_heads(),
            "silver",
            300.0,
            70,
            Some("silver"),
            Some((n, met)),
        )
        .await;
        assert_eq!(s.stats().idle_long_ends > 0, want, "{met} of {n}");
        assert_eq!(go, want, "{met} of {n}");
    }
}

/// Four silver seats of 250 (a, b, c, d), each on a 300 s hinted think, own
/// turns ended 70 s ago; `family_s[i]`, when set, says the family's last request ended that
/// many seconds ago instead (a member worked since). Then a silver head (300) is held on
/// TOTAL and the scheduler ticks. Returns the ids ended `idle_long` and whether the head
/// goes.
async fn long_need_family_run(family_s: [Option<u64>; 4]) -> (Vec<String>, bool) {
    let rules = idle_ends_for_heads();
    let mut config = kv_only();
    config.admission.sessions.idle_end_s = 86_400.0;
    config.admission.sessions.idle_seats = rules;
    let mut s = scheduler_pool(config, parked_pool());
    let gate = s.dispatch_gate().unwrap();
    let ids = ["a", "b", "c", "d"];
    for id in ids {
        seat_done(&mut s, gate.as_ref(), id, "silver", 250).await;
        s.inner().state.lock().table.update(id, |x| {
            x.hints.next_think_s = Some(300.0);
            x.at_stop = false;
        });
    }
    tokio::time::advance(Duration::from_secs(70)).await;
    let now = Instant::now();
    for (id, f) in ids.into_iter().zip(family_s) {
        if let Some(f) = f {
            s.inner().state.lock().table.update(id, |x| {
                x.family_last_end = Some(now - Duration::from_secs(f));
            });
        }
    }
    let g = ctx("g", "silver", false);
    offer(&mut s, "g1", &g, 300);
    tokio::time::advance(Duration::from_secs(1)).await;
    s.tick();
    let go = gate.check(&head("g1", &g)) == DispatchDecision::go(None);
    let state = s.inner().state.lock();
    let ended = ids
        .iter()
        .filter(|id| state.table.get(id).is_some_and(|x| x.idle_ended))
        .map(|id| id.to_string())
        .collect();
    (ended, go)
}

/// A seat on a long think gives way (`idle_long`) only once its whole family has been
/// idle `min_idle_s`, not just the root's own turn. A family whose member ended a request
/// 10 s ago keeps its seat; the next seat in the yield order gives way instead; with every
/// family busy, none gives way and the head waits.
#[tokio::test(start_paused = true)]
async fn a_long_think_root_keeps_its_seat_while_its_family_works() {
    let busy = Some(10);
    let idle = Some(65);
    type Case<'a> = ([Option<u64>; 4], &'a [&'a str], bool);
    let cases: [Case; 4] = [
        ([None; 4], &["a"], true),                // own ends only: a first
        ([idle; 4], &["a"], true),                // family idle 65 s too: same
        ([busy, None, None, None], &["b"], true), // a's family working: b instead
        ([busy; 4], &[], false),                  // every family working: none
    ];
    for (fam, want, want_go) in cases {
        let (ended, go) = long_need_family_run(fam).await;
        assert_eq!(ended, want, "{fam:?}");
        assert_eq!(go, want_go, "{fam:?}");
    }
}

/// The same through real members. Root a's own turn, hinted a 300 s think, ended over a minute
/// ago, but its family still works: its sub-agent's turn on a's seat ended 2 s ago, or the
/// sub-agent's own worker still runs. b gives way (equally idle by its own end, next by id), not
/// a, whose member's next turn would seat it again seconds later.
#[tokio::test(start_paused = true)]
async fn a_long_think_root_keeps_its_seat_while_a_member_works() {
    for nested in [false, true] {
        let mut config = kv_only();
        config.admission.sessions.idle_end_s = 86_400.0;
        config.admission.sessions.idle_seats = idle_ends_for_heads();
        let mut s = scheduler_pool(config, parked_pool());
        let gate = s.dispatch_gate().unwrap();
        for id in ["a", "b", "c", "d"] {
            seat_done(&mut s, gate.as_ref(), id, "silver", 250).await;
            s.inner().state.lock().table.update(id, |x| {
                x.hints.next_think_s = Some(300.0);
                x.at_stop = false;
            });
        }
        if !nested {
            tokio::time::advance(Duration::from_secs(64)).await;
        }
        let m = sub("a:s1", "a", "silver");
        offer(&mut s, "s1", &m, 20);
        assert_eq!(gate.check(&head("s1", &m)), go(), "it rides a's seat");
        gate.dispatched(&head("s1", &m), None);
        finish(&mut s, "s1", 20).await;
        if nested {
            let w = sub("a:s1:w0", "a:s1", "silver");
            offer(&mut s, "w0", &w, 30);
            assert_eq!(gate.check(&head("w0", &w)), go(), "the worker rides too");
            gate.dispatched(&head("w0", &w), None);
        }
        tokio::time::advance(Duration::from_secs(if nested { 70 } else { 2 })).await;
        offer(&mut s, "g1", &ctx("g", "silver", false), 300);
        tokio::time::advance(Duration::from_secs(1)).await;
        s.tick();
        assert_eq!(s.stats().idle_long_ends, 1);
        let state = s.inner().state.lock();
        let ended = |id: &str| state.table.get(id).unwrap().idle_ended;
        assert!(!ended("a"), "nested {nested}: a's family is working");
        assert!(ended("b"), "nested {nested}: b gives way instead");
    }
}

/// What seat a's family did while its own last turn was long over.
#[derive(Debug, Clone, Copy, PartialEq)]
enum FamilyWork {
    Nothing,
    /// A sub-agent's turn ended 2 s ago.
    MemberDone,
    /// Its own next turn arrived 16 s ago and is not sent yet.
    TurnWaits,
}

/// The idle-seat paths that must look at the whole family.
#[derive(Debug, Clone, Copy, PartialEq)]
enum IdlePath {
    /// `idle_yield` for a silver head held on TOTAL, silver seats.
    Yield,
    /// `idle_yield` of a higher tier's seat (gold) for a silver head, past
    /// `any_tier_after_s`.
    AnyTier,
    /// `idle_headroom`: no head, booked TOTAL over the high mark.
    Headroom,
}

/// Four seats a, b, c, d (250 each, silver; gold for `AnyTier`) whose own turns ended 66 s ago;
/// a's sub-agent `a:s1` ran a turn on a's seat that ended 2 s ago (`member`; else none). Then
/// `path` gets its chance to end idle seats. Returns the seats it ended, in id order. Every
/// seat is past its own wait, and a is first in each path's order (equal ends, then id).
async fn idle_path_run(path: IdlePath, work: FamilyWork) -> Vec<&'static str> {
    let tier = if path == IdlePath::AnyTier {
        "gold"
    } else {
        "silver"
    };
    let rules = match path {
        IdlePath::Yield => idle_ends_for_heads(),
        IdlePath::AnyTier => IdleSeats {
            any_tier_after_s: 30.0,
            ..idle_ends_for_heads()
        },
        // Booked 1000 > .85 x 1140: frees down to .50 x 1140 = 570, two seats.
        IdlePath::Headroom => idle_headroom(0.85, 0.50),
    };
    let mut config = kv_only();
    config.admission.sessions.idle_end_s = 86_400.0;
    config.admission.sessions.idle_seats = rules;
    let mut s = scheduler_pool(config, parked_pool());
    let gate = s.dispatch_gate().unwrap();
    let ids = ["a", "b", "c", "d"];
    for id in ids {
        seat_done(&mut s, gate.as_ref(), id, tier, 250).await;
        s.inner().state.lock().table.update(id, |x| {
            x.at_stop = false;
        });
    }
    // The member's turn starts while every seat is under its own wait (no idle end can
    // fire at its offer) and ends 2 s before the path's chance, the seats then 66 s idle.
    tokio::time::advance(Duration::from_secs(50)).await;
    let m = sub("a:s1", "a", tier);
    let member = work == FamilyWork::MemberDone;
    if work == FamilyWork::TurnWaits {
        offer(&mut s, "a-2", &ctx("a", tier, false), 250);
    }
    if member {
        offer(&mut s, "s1", &m, 20);
        assert_eq!(
            gate.check(&head("s1", &m)),
            go(),
            "the member rides a's seat"
        );
        gate.dispatched(&head("s1", &m), None);
    }
    tokio::time::advance(Duration::from_secs(14)).await;
    if member {
        finish(&mut s, "s1", 20).await;
    }
    tokio::time::advance(Duration::from_secs(2)).await;
    match path {
        IdlePath::Headroom => s.tick(),
        _ => {
            let g = ctx("g", "silver", false);
            offer(&mut s, "g1", &g, 300);
            tokio::time::advance(Duration::from_secs(1)).await;
            s.tick();
        }
    }
    let state = s.inner().state.lock();
    let st = state.stats();
    let ended: Vec<&str> = ids
        .into_iter()
        .filter(|id| state.table.get(id).unwrap().idle_ended)
        .collect();
    let counted = match path {
        IdlePath::Yield | IdlePath::AnyTier => st.idle_seat_yields,
        IdlePath::Headroom => st.idle_headroom_ends,
    };
    assert_eq!(counted, ended.len() as u64, "{path:?} {work:?}");
    ended
}

/// Every idle-seat path (not only `idle_long`) waits for the whole family.
/// Root a's own turn ended 66 s ago, past every path's wait, but its sub-agent's turn on a's
/// seat ended 2 s ago: a keeps its seat and the next seat in the path's order gives way
/// instead. Without the member, a goes first. The same while a's own next turn has
/// arrived and waits to be sent.
#[tokio::test(start_paused = true)]
async fn every_idle_path_keeps_a_root_whose_family_just_worked() {
    use IdlePath::*;
    // (path, ended with no member, ended with a's member just done)
    let cases: [(IdlePath, &[&str], &[&str]); 3] = [
        (Yield, &["a"], &["b"]),
        (AnyTier, &["a"], &["b"]),
        (Headroom, &["a", "b"], &["b", "c"]),
    ];
    for (path, alone, busy) in cases {
        for (work, ended) in [
            (FamilyWork::Nothing, alone),
            (FamilyWork::MemberDone, busy),
            (FamilyWork::TurnWaits, busy),
        ] {
            assert_eq!(idle_path_run(path, work).await, ended, "{path:?} {work:?}");
        }
    }
}

/// A headroom-ended seat keeps its state; its next turn re-seats with its context, and
/// a new session that would have been held on TOTAL seats at once.
#[tokio::test(start_paused = true)]
async fn after_a_headroom_end_a_new_session_seats_and_the_ended_one_returns() {
    for on in [false, true] {
        let mut config = kv_only();
        config.admission.sessions.idle_end_s = 86_400.0;
        if on {
            config.admission.sessions.idle_seats = idle_headroom(0.80, 0.50);
        }
        let mut s = scheduler_pool(config, parked_pool());
        let gate = s.dispatch_gate().unwrap();
        seat_done(&mut s, gate.as_ref(), "a", "gold", 1_000).await;
        s.inner()
            .state
            .lock()
            .table
            .update("a", |x| x.at_stop = false);
        tokio::time::advance(Duration::from_secs(120)).await;
        s.tick();
        let n = ctx("n", "gold", false);
        offer(&mut s, "n1", &n, 400);
        let go = gate.check(&head("n1", &n)) == DispatchDecision::go(None);
        assert_eq!(go, on, "on {on}");
        assert_eq!(s.stats().idle_headroom_ends, u64::from(on));
        if on {
            gate.dispatched(&head("n1", &n), None);
            let a = ctx("a", "gold", false);
            offer(&mut s, "a2", &a, 1_000);
            let state = s.inner().state.lock();
            assert!(state.table.get("a").unwrap().is_seated(), "a re-seats");
            assert_eq!(state.table.booked().1, 1_400);
        }
    }
}

/// A parked family that never comes back leaves the scheduler's working set after
/// `idle_end_s`, sub-agents first, and its next turn is a new family's.
#[tokio::test(start_paused = true)]
async fn a_parked_family_that_never_returns_ends() {
    let mut s = scheduler(kv_only(), 10_000);
    let gate = s.dispatch_gate().unwrap();
    seat_done(&mut s, gate.as_ref(), "a", "silver", 300).await;
    let m = sub("a:s1", "a", "silver");
    offer(&mut s, "s1", &m, 20);
    gate.dispatched(&head("s1", &m), None);
    finish(&mut s, "s1", 20).await;
    park_for_test(&s, "a");
    park_for_test(&s, "a:s1");
    let live = |s: &SessionScheduler| {
        let state = s.inner().state.lock();
        state.table.iter().map(|s| s.id.clone()).collect::<Vec<_>>()
    };
    pass(&s, 86_390).await;
    assert_eq!(live(&s), ["a", "a:s1"]);
    pass(&s, 20).await;
    pass(&s, 1).await;
    assert!(live(&s).is_empty());
    offer(&mut s, "a-2", &ctx("a", "silver", false), 300);
    let state = s.inner().state.lock();
    let a = state.table.get("a").unwrap();
    assert!(a.is_waiting() && !a.resumed);
}

/// A parked sub-agent that never comes back stops counting as its parent's work after
/// `idle_end_s`, so the parent's own idle seat ends.
#[tokio::test(start_paused = true)]
async fn a_parked_sub_agent_does_not_hold_its_parents_seat_for_ever() {
    let mut s = scheduler(kv_only(), 10_000);
    let gate = s.dispatch_gate().unwrap();
    seat_done(&mut s, gate.as_ref(), "a", "silver", 300).await;
    let m = sub("a:s1", "a", "silver");
    offer(&mut s, "s1", &m, 20);
    gate.dispatched(&head("s1", &m), None);
    finish(&mut s, "s1", 20).await;
    park_for_test(&s, "a:s1");
    pass(&s, 86_410).await;
    pass(&s, 1).await;
    assert!(!s.inner().state.lock().table.get("a").unwrap().is_seated());
}

/// A seat is not ended for a day without a request while a request waits to be sent.
#[tokio::test(start_paused = true)]
async fn a_seat_with_a_turn_waiting_to_be_sent_does_not_end_as_idle() {
    let mut s = scheduler(kv_only(), 1_000);
    let gate = s.dispatch_gate().unwrap();
    seat_done(&mut s, gate.as_ref(), "a", "silver", 300).await;
    tokio::time::advance(Duration::from_secs(86_390)).await;
    offer(&mut s, "a-2", &ctx("a", "silver", false), 300);
    pass(&s, 20).await;
    assert!(s.inner().state.lock().table.get("a").unwrap().is_seated());
}

#[tokio::test(start_paused = true)]
async fn host_ticks_alone_end_an_idle_session_and_then_ask_for_none() {
    let mut c = kv_only();
    c.admission.sessions.idle_end_s = 60.0;
    let mut s = scheduler(c, 1_000);
    let gate = s.dispatch_gate().unwrap();
    seat_done(&mut s, gate.as_ref(), "a", "gold", 300).await;
    assert_eq!(RequestClassifier::tick_interval(&s), Some(SWEEP_EVERY));
    let ticks = tick_as_host(&mut s, Duration::from_secs(600)).await;
    {
        let state = s.inner().state.lock();
        let a = state.table.get("a").unwrap();
        assert_eq!(a.state, SeatState::Ended);
        assert!(a.idle_ended, "ended by the idle end, on ticks alone");
    }
    assert_eq!(
        RequestClassifier::next_wakeup(&s),
        None,
        "with every session ended the scheduler asks for no tick, so a replay can finish"
    );
    let last = *ticks.last().expect("the host ticked");
    assert!(
        (Duration::from_secs(60)..=Duration::from_secs(61)).contains(&last),
        "the idle end came at 60 s, not at a later event: {last:?}"
    );
    assert!(
        ticks.windows(2).all(|t| t[1] - t[0] == SWEEP_EVERY),
        "one tick a second while the session lives"
    );
}
