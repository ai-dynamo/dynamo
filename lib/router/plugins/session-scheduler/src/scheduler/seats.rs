// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Who holds a seat: seating, idle seats that end, rotation at stopping points, and parked families.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use tokio::time::Instant;

use super::{Outcome, State};
use crate::admission::HoldReason;
use crate::config::IdleSeats;
use crate::fairness::{self, RotateWhy, StopBy};
use crate::session::{SeatState, Session};

/// How far back the turns that came back after a long think are read, seconds.
const LONG_THINK_WINDOW_S: f64 = 1800.0;

/// How far over its tier's target the on-time share of those turns must be.
const LONG_THINK_MARGIN: f64 = 0.02;

/// Fewer such turns than this say nothing.
const LONG_THINK_MIN_JUDGED: usize = 10;

impl State {
    /// Seat top-level session `id` now: the fire counters, the seat
    /// metrics and its state. Returns how long it waited, or `None` if it has a seat.
    pub(super) fn take_seat(&mut self, id: &str, now: Instant) -> Option<f64> {
        let s = self.table.get(id)?;
        if s.is_seated() || !s.is_top() {
            return None;
        }
        let wait_start = s.queued_since;
        // A member getting its seat back after a rotation parked it, and an idle member
        // back (within its lease or after it).
        let (cycle_back, back) = (s.resumed, s.back_after_lease);
        let refused_since = s.refused_since;
        self.count_seating(s);
        self.table.update(id, |s| {
            s.back_after_lease = None;
            s.seat_taken = None;
            s.refused_since = None;
            s.state = SeatState::Seated;
            s.idle_ended = false;
            // A seat kept in the family runs on; any other starts now.
            let kept = s.ended_seat.take();
            s.seated_at = kept.and_then(|k| k.seated_at).or(Some(now));
            s.stops_since_seat = kept.map_or(0, |k| k.stops_since_seat);
            s.queued_since = None;
            s.resumed = false;
            s.away = false;
            s.absent = false;
            s.kv_blocked_since = None;
            s.gate_passed = None;
        });
        let s = self.table.get(id)?;
        let since = |b: Instant| now.saturating_duration_since(b).as_secs_f64();
        let waited = wait_start.map_or(0.0, since);
        // Time spent refused at the door counts in a returning family's wait.
        let returning = refused_since.map_or(waited, |b| since(b).max(waited));
        let (tier, kept) = (s.tier.clone(), s.retried);
        let sessionless = s.sessionless;
        if let Some(pace) = self.paces.get_mut(&tier) {
            pace.took();
        }
        let at_s = self.secs(now);
        self.metrics.record_seat(&tier, at_s, waited, kept);
        self.telemetry.seat_wait(&tier, waited, kept);
        if let Some(x) = &self.rotation_export
            && !sessionless
        {
            if cycle_back {
                x.cycle_back_wait
                    .with_label_values(&[&tier])
                    .observe(returning);
            }
            if let Some(after) = back {
                let lease = if after { "after" } else { "within" };
                x.returning_wait
                    .with_label_values(&[tier.as_str(), lease])
                    .observe(returning);
            }
        }
        self.count_turnover(&tier);
        self.judge_forecast(id, at_s);
        Some(waited)
    }

    /// A family of `tier` took a seat: counted in a gated tier's seat turnover.
    fn count_turnover(&mut self, tier: &str) {
        let ra = &self.config.admission.rotation_admission;
        if ra.bound(tier).is_some() {
            self.rotation_meters
                .entry(tier.to_owned())
                .or_default()
                .seated();
        }
    }

    /// End away sessions whose retry is overdue: two wait limits after the refused attempt.
    pub(super) fn end_overdue(&mut self, now: Instant) -> bool {
        let overdue: Vec<String> = self
            .table
            .iter()
            .filter(|s| s.away && s.is_waiting())
            .filter(|s| {
                now.saturating_duration_since(s.arrived) > self.config.wait_limit(&s.tier) * 2
            })
            .map(|s| s.id.clone())
            .collect();
        for id in &overdue {
            self.table.update(id, |s| {
                s.state = SeatState::Ended;
                s.away = false;
            });
            self.forget_waiter(id);
            self.seat_event(id, now, "leave", "overdue", None);
            // A member's retry that never came leaves its waiting root with no request.
            self.park_requestless(id, now);
        }
        self.stats.borrow_mut().c.overdue_ends += overdue.len() as u64;
        !overdue.is_empty()
    }

    /// Whether a turn of family `root` is in the queue: its own or a member's, not yet dispatched.
    fn family_in_queue(&self, root: &str) -> bool {
        let in_family = |id: &str| {
            self.table
                .get(id)
                .is_some_and(|s| self.table.root_of(s).id == root)
        };
        self.turns
            .values()
            .any(|t| t.dispatched_at.is_none() && in_family(&t.session))
    }

    /// Set [`Session::absent`] on the root of `id`'s family.
    pub(super) fn set_absent(&mut self, id: &str, absent: bool) {
        let root = self.table.get(id).map(|s| self.table.root_of(s));
        if let Some(root) = root.filter(|r| r.absent != absent).map(|r| r.id.clone()) {
            self.table.update(&root, |r| r.absent = absent);
        }
    }

    /// Whether family `root` (a waiting root) still has something to wait for: a turn in the
    /// queue, or a member refused at its wait limit whose client's retry is still expected (away:
    /// retry keeps place).
    fn family_has_request(&self, root: &str) -> bool {
        self.table
            .riders_of(root)
            .iter()
            .any(|m| self.table.get(m).is_some_and(|m| m.away && m.is_waiting()))
            || self.family_in_queue(root)
    }

    /// After a request of `id`'s family left without being served (a client cancel, a
    /// refusal, an overdue retry, an evicted lost turn), a root left waiting with nothing to
    /// admit goes back to `Paused`. A member's turn put it in the lobby (a paused root resumes
    /// for it, [`Self::follow_root`]); with that turn gone it would hold its place in the order
    /// check (`behind_earlier`) for ever, with no request that could ever be seated, and count
    /// as a waiter everywhere. Its next turn re-enters the lobby from its arrival, as any
    /// paused family's does. An away root (its own refused turn, retry expected) is left to the
    /// away rules. Returns whether it parked the root.
    pub(super) fn park_requestless(&mut self, id: &str, now: Instant) -> bool {
        let Some(root) = self.table.get(id).map(|s| self.table.root_of(s).id.clone()) else {
            return false;
        };
        // A turn of it left the queue: does another still wait there?
        let waiting = self.table.get(&root).is_some_and(Session::is_waiting);
        self.set_absent(&root, waiting && !self.family_in_queue(&root));
        let stale = self
            .table
            .get(&root)
            .is_some_and(|r| r.is_waiting() && !r.away);
        if !stale || self.family_has_request(&root) {
            return false;
        }
        self.table.update(&root, |r| {
            r.state = SeatState::Paused;
            r.resumed = false;
            r.queued_since = None;
            r.kv_blocked_since = None;
        });
        self.forget_waiter(&root);
        self.seat_event(&root, now, "leave", "no_request", None);
        self.stats.borrow_mut().c.lobby_no_request += 1;
        true
    }

    /// Recompute the pairs at risk. Returns whether any changed.
    pub fn refresh_at_risk(&mut self, now: Instant) -> bool {
        let config = Arc::clone(&self.config);
        let at_risk = self.steering.at_risk(&config, self.secs(now));
        let seated_at_risk: Vec<(usize, String)> = self
            .steering
            .seated_at_risk(self.secs(now))
            .into_iter()
            .map(|(tier, class)| (config.shed_rank(&tier), class))
            .collect();
        let changed = at_risk != self.at_risk || seated_at_risk != self.seated_at_risk;
        self.at_risk = at_risk;
        self.seated_at_risk = seated_at_risk;
        changed
    }

    pub(super) fn end_idle(&mut self, now: Instant) -> bool {
        let idle = Duration::from_secs_f64(self.config.admission.sessions.idle_end_s);
        let ids = self.table.idle_past(now, idle);
        for id in &ids {
            if !self.table.get(id).is_some_and(Session::is_seated) {
                // A parked session holds no seat, so this ends its claim to come back to one: a
                // later turn of it waits like a new session's.
                self.table.update(id, |s| {
                    s.state = SeatState::Ended;
                    s.resumed = false;
                });
                self.seat_event(id, now, "leave", "idle_end", None);
                continue;
            }
            self.stats.borrow_mut().c.idle_ends += 1;
            self.table.update(id, |s| {
                s.state = SeatState::Ended;
                s.idle_ended = true;
            });
            self.note_idle_ended(id);
            self.seat_event(id, now, "unseat", "idle_end", None);
        }
        !ids.is_empty()
    }

    /// Rotate seats out: look every [`fairness::ROTATE_CHECK_S`], at each short tier's
    /// [`fairness::Pace`].
    pub(super) fn rotate(&mut self, now: Instant) -> bool {
        if self.last_rotate_check.is_some_and(|at| {
            now.saturating_duration_since(at).as_secs_f64() < fairness::ROTATE_CHECK_S
        }) {
            return false;
        }
        self.last_rotate_check = Some(now);
        let mut wanted: BTreeMap<String, usize> = BTreeMap::new();
        for tier in self.short_tiers() {
            let needs = self.line_needs(&tier, now);
            let pace = self.paces.entry(tier.clone()).or_default();
            wanted.insert(tier, pace.allow(now, needs));
        }
        let mut rotations = fairness::rotations(&self.config, &self.table, now, &wanted);
        self.hold_rotations(&mut rotations);
        self.apply_rotations(&rotations, now)
    }

    /// Seats a second `tier`'s line needs, for a `cycle` tier: the others promise no wait between
    /// turns.
    fn line_needs(&self, tier: &str, now: Instant) -> f64 {
        let within = self.config.within(tier);
        let Some(limit) = within.and_then(|w| w.max_wait_between_turns_s) else {
            return 0.0;
        };
        let waiting = self.table.lobby().values().flatten();
        let waited = waiting
            .filter_map(|k| self.table.get(&k.session))
            .filter(|s| s.tier == tier)
            .map(|s| now.saturating_duration_since(s.order_at()).as_secs_f64())
            .collect();
        fairness::line_needs(waited, limit)
    }

    /// Unseat what `rotations` picked (the root, and its idle members with it), log each unseat
    /// with the rotation's reason (seat log `rotate`), and keep the stats. Whether anything
    /// changed.
    pub(super) fn apply_rotations(
        &mut self,
        rotations: &[fairness::Rotation],
        now: Instant,
    ) -> bool {
        for r in rotations {
            self.paces.entry(r.for_tier.clone()).or_default().gave(now);
            // Picked at the family's stopping point: every member is idle, so the family parks
            // as one.
            self.park_family(&r.session, &r.for_tier, r.why, r.stop, now);
        }
        !rotations.is_empty()
    }

    /// The root of `id`'s family (itself when it rides no seat).
    pub(super) fn family_root(&self, id: &str) -> Option<String> {
        let s = self.table.get(id)?;
        Some(self.table.root_of(s).id.clone())
    }

    /// Whether a request of `root`'s family is open: the root or a member on its seat with a
    /// turn waiting to be sent or in flight, or waiting for a seat.
    pub(super) fn family_open(&self, root: &str) -> bool {
        let open = |s: &Session| s.has_open_turn() || s.is_waiting();
        self.table.get(root).is_some_and(open)
            || self
                .table
                .riders_of(root)
                .iter()
                .any(|id| self.table.get(id).is_some_and(open))
    }

    /// A request of a family arrived, so the family is no longer at a
    /// stopping point.
    pub(super) fn family_request_began(&mut self, id: &str) {
        if let Some(root) = self.family_root(id) {
            self.table.update(&root, |r| r.at_stop = false);
        }
    }

    /// A request of a family ended. The family is at a stopping point when no
    /// request of it is open and the gap after this one is one (`hinted`: the stopping-point
    /// hint or a hinted think of [`fairness::STOP_MIN_GAP_S`] or more), or the family's requests
    /// since its last stopping point reach `max_requests`. A gap while another member's request is
    /// open does not count. The count and the cycle's stopping points are kept on the root.
    pub(super) fn family_request_ended(&mut self, id: &str, hinted: Option<StopBy>, now: Instant) {
        let Some(root) = self.family_root(id) else {
            return;
        };
        let open = self.family_open(&root);
        let mut by = None;
        self.table.update(&root, |r| {
            r.requests_since_stop += 1;
            let stop = !open
                && (hinted.is_some()
                    || r.requests_since_stop >= self.config.admission.fairness.max_requests);
            if !open {
                r.family_last_end = Some(now);
            }
            if stop {
                r.requests_since_stop = 0;
                r.stops_since_seat += 1;
                by = Some(hinted.unwrap_or(StopBy::MaxRequests));
                r.stop_by = by;
            }
            r.at_stop = stop;
        });
        if let Some(by) = by {
            self.stats.borrow_mut().stopping_point(by);
            // No pause to expect: its next request may come before the next look.
            if by == StopBy::MaxRequests {
                self.last_rotate_check = None;
                self.rotate(now);
            }
        }
    }

    /// Every tenant's lobby head held on TOTAL KV alone (`kv_budget` with its turn within the
    /// HOT room and `need > total_room`), with its tier's shed rank and its shortfall, highest
    /// tier first.
    fn total_short_heads(&self, now: Instant) -> Vec<(usize, String, u64)> {
        let inputs = self.seat_inputs(now);
        let mut heads: Vec<(usize, String, u64)> = self
            .table
            .lobby()
            .values()
            // The first with a request to seat: one refused and not back yet has none.
            .filter_map(|set| {
                let mut waiting = set.iter().filter_map(|k| self.table.get(&k.session));
                waiting.find(|s| !s.absent)
            })
            .filter_map(|s| match inputs.seat_check(s) {
                Err(HoldReason::KvBudget {
                    need,
                    hot_room,
                    total_room,
                }) if need <= hot_room && need > total_room => Some((
                    self.config.shed_rank(&s.tier),
                    s.id.clone(),
                    need - total_room,
                )),
                _ => None,
            })
            .collect();
        heads.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        heads
    }

    /// Idle seats give way to a head held on TOTAL (see [`crate::config::IdleSeats`]). Counted as
    /// `idle_seat_yields`, seat event `idle_yield`; a seat on a long think as `idle_long_ends`,
    /// seat event `idle_long`.
    pub(super) fn yield_idle_seats(&mut self, now: Instant) -> bool {
        let rules = self.config.admission.sessions.idle_seats;
        let heads = self.total_short_heads(now);
        if heads.is_empty() {
            return false;
        }
        let busy_parents = self.busy_parents();
        let working = self.family_working(now, rules.min_idle_s);
        let now_s = self.secs(now);
        // (session, on a long think)
        let mut ended: BTreeMap<String, bool> = BTreeMap::new();
        let mut order: Vec<String> = Vec::new();
        for (rank, head, short) in heads {
            let mut idle: Vec<(Option<Instant>, String, u64, bool)> = self
                .table
                .iter()
                .filter(|s| s.is_idle() && s.id != head && !busy_parents.contains(&s.id))
                .filter(|s| !ended.contains_key(&s.id) && !working.contains(&s.id))
                .filter_map(|s| {
                    let end = s.last_request_end.or(s.seated_at)?;
                    let idle = now.saturating_duration_since(end).as_secs_f64();
                    let think = s.hints.next_think_s;
                    let long = if self.config.shed_rank(&s.tier) > rank {
                        if idle <= rules.any_tier_after_s {
                            return None;
                        }
                        false
                    } else if idle > rules.wait_s(think) {
                        false
                    } else if IdleSeats::long_think(think)
                        && idle > rules.min_idle_s
                        && self.long_thinks_return_on_time(&s.tier, now_s)
                    {
                        true
                    } else {
                        return None;
                    };
                    Some((Some(end), s.id.clone(), self.table.total_of(s), long))
                })
                .collect();
            idle.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
            let mut freed = 0u64;
            for (_, id, total, long) in idle {
                if freed >= short {
                    break;
                }
                freed = freed.saturating_add(total);
                order.push(id.clone());
                ended.insert(id, long);
            }
        }
        for id in &order {
            let long = ended[id];
            self.end_idle_seat(id, if long { "idle_long" } else { "idle_yield" }, now);
            if long {
                self.table.update(id, |s| s.long_think_ended = true);
            }
        }
        let long = ended.values().filter(|long| **long).count();
        let mut st = self.stats.borrow_mut();
        st.c.idle_seat_yields += (ended.len() - long) as u64;
        st.c.idle_long_ends += long as u64;
        !ended.is_empty()
    }

    /// The idle seat of `id` was ended: in a gated tier it stays a member of the rotation.
    fn note_idle_ended(&mut self, id: &str) {
        let ra = &self.config.admission.rotation_admission;
        if self
            .table
            .get(id)
            .is_some_and(|s| ra.bound(&s.tier).is_some())
        {
            self.idle_ended_members.insert(id.to_owned());
        }
    }

    /// End idle seat `id` to free KV: its booking is given back and its KV released, its state
    /// kept. The scheduler took this seat, so its family keeps its place, as after a rotation.
    fn end_idle_seat(&mut self, id: &str, why: &'static str, now: Instant) {
        self.table.update(id, |s| {
            s.state = SeatState::Ended;
            s.idle_ended = true;
            s.seat_taken = Some(now);
            s.queued_since = Some(now);
        });
        self.note_idle_ended(id);
        self.seat_event(id, now, "unseat", why, None);
    }

    /// Whether `s`'s family (its root and every member riding it) has no request open and has been
    /// idle more than `min_s`: from the root's `family_last_end`, else the latest own end, else
    /// when it was seated. A root's think hint covers its own next turn only, and its sub-agents
    /// may keep working on its seat meanwhile.
    fn family_idle_over(&self, s: &Session, now: Instant, min_s: f64) -> bool {
        let root = self.table.root_of(s);
        if self.family_open(&root.id) {
            return false;
        }
        let end = [
            root.family_last_end,
            root.last_request_end,
            s.last_request_end,
        ]
        .into_iter()
        .flatten()
        .max()
        .or(s.seated_at);
        end.is_some_and(|e| now.saturating_duration_since(e).as_secs_f64() > min_s)
    }

    /// The idle seats whose family is still working: a request of the family open, or its last one
    /// ended `min_s` or less ago. No idle-seat end takes them: a member's next turn would seat
    /// them again at once, so ending them frees nothing.
    fn family_working(&self, now: Instant, min_s: f64) -> BTreeSet<String> {
        self.table
            .iter()
            .filter(|s| s.is_idle() && !self.family_idle_over(s, now, min_s))
            .map(|s| s.id.clone())
            .collect()
    }

    /// Keep a judged turn's verdict when it is the first since its session's seat ended on a long
    /// think.
    pub(super) fn note_returning_turn(&mut self, o: &Outcome, on_time: bool) {
        let mut back = false;
        self.table.update(&o.session, |s| {
            back = std::mem::take(&mut s.long_think_ended);
        });
        if !back {
            return;
        }
        let w = self.returning_turns.entry(o.tier.clone()).or_default();
        w.push_back((o.at_s, on_time));
        while w
            .front()
            .is_some_and(|f| f.0 < o.at_s - LONG_THINK_WINDOW_S)
        {
            w.pop_front();
        }
    }

    /// Whether `tier`'s seats on a long think may give way now: while the turns that came back
    /// after one were on time at the tier's target plus [`LONG_THINK_MARGIN`]. Under
    /// [`LONG_THINK_MIN_JUDGED`] such turns, or with no target, always.
    fn long_thinks_return_on_time(&self, tier: &str, now_s: f64) -> bool {
        let targets = self.config.admission.targets.get(tier);
        let Some(target) = targets.and_then(|m| m.values().copied().reduce(f64::min)) else {
            return true;
        };
        let (mut n, mut met) = (0, 0);
        for &(t, on_time) in self.returning_turns.get(tier).into_iter().flatten() {
            if t >= now_s - LONG_THINK_WINDOW_S {
                n += 1;
                met += usize::from(on_time);
            }
        }
        n < LONG_THINK_MIN_JUDGED || met as f64 >= (target + LONG_THINK_MARGIN) * n as f64
    }

    fn busy_parents(&self) -> BTreeSet<String> {
        self.table
            .iter()
            .filter(|s| !s.is_idle() && s.state != SeatState::Ended)
            .flat_map(|s| [s.parent.clone(), s.up.clone()])
            .flatten()
            .collect()
    }

    /// Idle seats free TOTAL headroom before any head is held (see [`crate::config::IdleSeats`]).
    /// Counted as `idle_headroom_ends`; seat event `idle_headroom`.
    pub(super) fn free_idle_headroom(&mut self, now: Instant) -> bool {
        let rules = self.config.admission.sessions.idle_seats;
        let cap = self.caps_total() as f64;
        let booked = self.table.booked().1;
        if booked as f64 <= rules.headroom_high * cap {
            return false;
        }
        let need = booked.saturating_sub((rules.headroom_low * cap) as u64);
        let busy_parents = self.busy_parents();
        let working = self.family_working(now, rules.min_idle_s);
        let mut idle: Vec<(usize, Option<Instant>, String, u64)> = self
            .table
            .iter()
            .filter(|s| s.is_idle() && !busy_parents.contains(&s.id))
            // The whole family idle, not just this seat's own turn.
            .filter(|s| !working.contains(&s.id))
            .filter(|s| {
                let Some(end) = s.last_request_end.or(s.seated_at) else {
                    return false;
                };
                let idle = now.saturating_duration_since(end).as_secs_f64();
                idle > rules.wait_s(s.hints.next_think_s)
            })
            .map(|s| {
                (
                    self.config.shed_rank(&s.tier),
                    s.last_request_end.or(s.seated_at),
                    s.id.clone(),
                    self.table.total_of(s),
                )
            })
            .filter(|&(_, _, _, total)| total > 0)
            .collect();
        idle.sort();
        let mut freed = 0u64;
        let mut ended: Vec<String> = Vec::new();
        for (_, _, id, total) in idle {
            if freed >= need {
                break;
            }
            freed = freed.saturating_add(total);
            ended.push(id);
        }
        for id in &ended {
            self.end_idle_seat(id, "idle_headroom", now);
        }
        self.stats.borrow_mut().c.idle_headroom_ends += ended.len() as u64;
        !ended.is_empty()
    }

    /// Park `root` and every member on its seat: paused, booking no KV. Each one's next turn brings
    /// the family back to the lobby.
    fn park_family(
        &mut self,
        root: &str,
        for_tier: &str,
        why: RotateWhy,
        stop: StopBy,
        now: Instant,
    ) {
        self.stats.borrow_mut().rotation(why, stop);
        let members: Vec<String> = self
            .table
            .riders_of(root)
            .into_iter()
            .filter(|id| self.table.get(id).is_some_and(Session::is_seated))
            .collect();
        let event = why.event();
        let rotate = why;
        for id in std::iter::once(root.to_owned()).chain(members) {
            self.table.update(&id, |s| {
                s.state = SeatState::Paused;
                // Members too: one of them may head the family by its next turn.
                s.seat_taken = Some(now);
            });
            let (why, by) = if id == root {
                (event, Some(stop))
            } else {
                ("family_parked", None)
            };
            self.seat_event_rotate(&id, now, why, by, rotate);
        }
        tracing::debug!(
            target: "session_scheduler",
            session = crate::classify::session_id(root),
            for_tier = %for_tier,
            why = ?why,
            "family parked"
        );
    }

    /// Mark each waiting session blocked on its own size or not (the hold log names a blocked
    /// head, and a change asks the gate again).
    pub(super) fn mark_blocked(&mut self, now: Instant) -> bool {
        let waiting: Vec<String> = self
            .table
            .lobby()
            .values()
            .flat_map(|set| set.iter().map(|k| k.session.clone()))
            .collect();
        let mut changes: Vec<(String, Option<Instant>)> = Vec::new();
        {
            let inputs = self.seat_inputs(now);
            for id in waiting {
                let Some(s) = self.table.get(&id) else {
                    continue;
                };
                let blocked = inputs.seat_check(s).err().is_some_and(|r| r.is_kv());
                let mark = if blocked {
                    Some(s.kv_blocked_since.unwrap_or(now))
                } else {
                    None
                };
                if mark != s.kv_blocked_since {
                    changes.push((id, mark));
                }
            }
        }
        let changed = !changes.is_empty();
        for (id, mark) in changes {
            self.table.update(&id, |s| s.kv_blocked_since = mark);
        }
        changed
    }
}
