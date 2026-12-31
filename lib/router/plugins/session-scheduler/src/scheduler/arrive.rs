// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The arrival of a turn: which session and family it belongs to, what it books, and its place in the line.

use std::cell::Cell;

use tokio::time::Instant;

use super::{
    Offer, Outcome, Queueing, SHRINK_HALVED, SHRINK_HINT, SWEEP_EVERY, State, TURN_TABLE_REARM,
    TURN_TABLE_WARN, Turn, merge_hints, nanos_since,
};
use crate::classify::{self, Who};
use crate::inputs::Hints;
use crate::session::{SeatState, Session};
use crate::telemetry::NO_CAPACITY;

/// A session's turn after this long idle (s) is counted in `returns_after_long_idle`.
const LONG_IDLE_S: f64 = 3600.0;

impl State {
    /// Log the table's promotions since the last call. Returns whether there were any (a
    /// promoted member's held turn is judged anew).
    pub(super) fn log_promotions(&mut self, now: Instant) -> bool {
        let promoted = self.table.take_promotions();
        for p in &promoted {
            self.family_event(&p.heir, now, "promote", &p.from);
            self.keep_family_seat(&p.heir, Some(&p.from), now);
        }
        !promoted.is_empty()
    }

    /// Waiting sub-agent `id` heads a family whose seat has just ended with a last request: that
    /// of `left`, whose place `id` takes, or its parent's or a sibling's. The family goes on with
    /// that seat. The gate asks only for KV room,
    /// as for a member of a seated family. "Just" is as long as an idle family keeps its seat
    /// while others wait. Past that the sub-agent joins the line.
    fn keep_family_seat(&mut self, id: &str, left: Option<&str>, now: Instant) {
        let within = self.config.admission.sessions.idle_seats.min_idle_s;
        let Some(s) = self.table.get(id).filter(|s| s.is_top() && s.is_waiting()) else {
            return;
        };
        let left = left.and_then(|left| self.table.get(left));
        let kept = left
            .and_then(|left| Some((left, left.ended_seat?)))
            .or_else(|| self.table.last_to_leave(s))
            .filter(|(_, seat)| now.saturating_duration_since(seat.ended).as_secs_f64() <= within)
            .map(|(from, seat)| (seat, from.let_in_at, from.served_s));
        if let Some((seat, let_in_at, served_s)) = kept {
            self.table.update(id, |s| {
                s.ended_seat = Some(seat);
                s.let_in_at = let_in_at.or(s.let_in_at);
                s.served_s = s.served_s.max(served_s);
            });
        } else if s.queued_since == Some(now) {
            // A new wait: it left the line since it was offered that seat.
            self.table.update(id, |s| s.ended_seat = None);
        }
    }

    /// Member `id` names a parent whose family root `root` has another (tier, class): it is a
    /// family of its own (warned and counted).
    fn family_mismatch(&self, id: &str, tier: &str, class: &str, root: &Session) {
        self.stats.borrow_mut().c.family_mismatches += 1;
        tracing::warn!(
            target: "session_scheduler",
            session = classify::session_id(id),
            tier,
            class,
            root = classify::session_id(&root.id),
            root_tier = %root.tier,
            root_class = %root.class,
            "subagent's tier or class differs from its family root's: a family of its own"
        );
    }

    /// Whether `offer` would start a new family: a request of a session the table has
    /// never seen, naming no parent, or naming one whose family the table has never seen
    /// ([`SessionTable::knows_family`]: the parent in any state, or a sibling). A parent whose
    /// sub-agent came first joins that family ([`Self::adopt_orphans`]). A known session,
    /// in any state (seated, waiting, away, parked, idle-ended or ended), and a subagent or
    /// worker of a known family (even one whose root's session has ended) continue a family
    /// already admitted. Sessionless requests are no family.
    pub(super) fn starts_family(&self, offer: &Offer) -> bool {
        if offer.sessionless || self.table.knows_family(&offer.session) {
            return false;
        }
        match offer
            .parent
            .as_deref()
            .filter(|p| *p != offer.session.as_str())
        {
            Some(p) => !self.table.knows_family(p),
            None => true,
        }
    }

    /// Report a turn refused before it reached the table, which keeps no place: one offered turn
    /// however often it is retried, clocked from the first refusal. `lapsed_root`: its family's
    /// root, let in before.
    pub(super) fn count_early_refusal(
        &mut self,
        offer: &Offer,
        lapsed_root: Option<&str>,
        now: Instant,
    ) {
        let turn = offer.turn_id.as_deref();
        let unit = lapsed_root.or(offer.parent.as_deref());
        let unit = unit.unwrap_or(&offer.session);
        let first = self
            .metrics
            .refused_early(&offer.session, turn, now, &offer.who.tier, unit);
        let let_in = lapsed_root.is_some_and(|root| self.let_in_at(root).is_some());
        let o = Outcome {
            session: offer.session.clone(),
            unit: unit.to_owned(),
            tier: offer.who.tier.clone(),
            class: offer.who.class.clone(),
            at_s: self.secs(now),
            served: false,
            offered_on_time: false,
            admitted_on_time: let_in.then_some(false),
            output_tokens: 0,
            first_offer_ns: nanos_since(self.epoch, first),
            ttft_s: None,
            itl_s: None,
            sessionless: offer.sessionless,
            wait_between_s: None,
        };
        let promised = self.config.target(&o.tier, &o.class).is_some();
        let r = self.metrics.record(&o, promised);
        let room = self.seat_inputs(now).has_room(offer.isl);
        self.telemetry.refused(&o, r, NO_CAPACITY, room);
    }

    /// Take a new turn. Returns how the router should queue it.
    pub fn offer(&mut self, mut offer: Offer) -> Queueing {
        let now = offer.ingress;
        if offer.sessionless {
            self.count_sessionless(&offer);
        }
        let context_tokens = self.context_to_book(&offer);
        let known = self
            .table
            .get(&offer.session)
            .filter(|s| s.state != SeatState::Ended || s.idle_ended)
            .cloned();
        // An idle-ended session takes its seat back at once.
        let reseated = known.as_ref().is_some_and(|s| s.state == SeatState::Ended);
        let (first, wake) = match known {
            Some(s) => {
                let first = self.known_session(&s, &offer, context_tokens);
                (first, self.join_family(&offer.session, now))
            }
            None => {
                offer.hints = self.limit_hints(offer.hints, context_tokens, &offer.who.tier);
                let orphan_of = self.new_session(&offer, context_tokens);
                if let Some(parent) = &orphan_of {
                    self.family_event(&offer.session, now, "orphan", parent);
                }
                let adopted = self.adopt_orphans(&offer.session, now);
                (now, self.join_family(&offer.session, now) | adopted)
            }
        };
        if reseated
            && self
                .table
                .get(&offer.session)
                .is_some_and(|s| s.is_seated() && s.is_top())
        {
            self.seat_event(&offer.session, now, "seat", "idle_return", Some(0.0));
        }
        self.keep_family_seat(&offer.session, None, now);
        let (due_at, due_unordered) = self.due(&offer.session, now);
        self.count_offer(&offer, first);
        let offered_at = self
            .metrics
            .offered_at(&offer.session, offer.turn_id.as_deref())
            .map_or(first, |early| early.min(first));
        let session = offer.session.clone();
        self.insert_turn(offer, first, offered_at, due_at);
        self.set_absent(&session, false);
        Queueing {
            due_at,
            due_unordered,
            wake,
        }
    }

    /// The gateway named a tier that the policy does not have, so the request is of the default
    /// tier. Counted, and warned of once.
    pub fn count_unknown_tier(&self, sent: &str) {
        let mut stats = self.stats.borrow_mut();
        stats.c.unknown_tiers += 1;
        if stats.c.unknown_tiers == 1 {
            tracing::warn!(
                target: "session_scheduler",
                sent_tier = sent,
                default_tier = %self.config.admission.identity.default_tier,
                "a request with a tier the policy does not have: it is served as the default \
                 tier; the stats line counts these (unknown_tiers)"
            );
        }
    }

    /// A session keeps the tier and class of its first request: its seat, its place in line and
    /// its family are of that tier. Another pair on a later one is counted, and warned of once.
    fn count_pair_change(&self, s: &Session, sent: &Who) {
        if s.tier == sent.tier && s.class == sent.class {
            return;
        }
        let mut stats = self.stats.borrow_mut();
        stats.c.pair_changes += 1;
        if stats.c.pair_changes == 1 {
            tracing::warn!(
                target: "session_scheduler",
                session = classify::session_id(&s.id),
                tier = %s.tier,
                class = %s.class,
                sent_tier = %sent.tier,
                sent_class = %sent.class,
                "a request with another tier or class than its session: the session keeps those \
                 of its first request; the stats line counts these (pair_changes)"
            );
        }
    }

    /// `hints` within what a session of `tier` that books `context_tokens` can come to: one
    /// context, and at most half of what its tier may book, so that no one session fills it.
    fn limit_hints(&self, hints: Hints, context_tokens: u64, tier: &str) -> Hints {
        let sized = hints.osl_tokens.or(hints.next_turn_tokens).is_some();
        let bookable = || {
            let kv = &self.config.admission.checks.kv_aware;
            let pool = self.pool.snapshot();
            let share = self.config.tier(tier).map_or(1.0, |t| t.gate_share);
            let hot = kv.hot_share * share * pool.hot_hbm_tokens as f64;
            hot.min(pool.total_budget(kv)) as u64
        };
        let max_context = sized
            .then(|| Some(self.pool.max_context()?.min(bookable() / 2)))
            .flatten();
        let max_think_s = self.config.admission.sessions.idle_end_s;
        hints.within(context_tokens, max_context, max_think_s)
    }

    /// A request with no session id. Should not happen: counted (stats line) and warned once.
    fn count_sessionless(&mut self, offer: &Offer) {
        let n = {
            let mut stats = self.stats.borrow_mut();
            stats.c.sessionless += 1;
            stats.c.sessionless
        };
        if n == 1 {
            tracing::warn!(
                target: "session_scheduler",
                session = classify::session_id(&offer.session),
                tier = %offer.who.tier,
                class = %offer.who.class,
                "a request with no session id: gated as a one-request session; the \
                 stats line counts these (sessionless)"
            );
        }
    }

    /// A turn of a session the table knows (`s`, as it was): back to the line after a rotation,
    /// back in its seat after an idle end, or its next request. Returns when the turn was first
    /// offered, which a retry of a refused turn keeps.
    fn known_session(&mut self, s: &Session, offer: &Offer, context_tokens: u64) -> Instant {
        let now = offer.ingress;
        self.count_pair_change(s, &offer.who);
        let hints = self.limit_hints(merge_hints(s.hints, offer.hints), context_tokens, &s.tier);
        let first = classify::first_offer(
            s.refused_turn_offer.as_ref(),
            offer.ingress,
            self.config.wait_limit(&offer.who.tier) * 2,
            offer.turn_id.as_deref(),
        );
        // An away session's request naming another turn than the refused one is
        // not its retry: the client gave that turn up, so this one waits from now.
        let other_turn = s.away
            && s.refused_turn_offer
                .as_ref()
                .is_some_and(|r| r.is_other_turn(offer.turn_id.as_deref()));
        if other_turn {
            self.stats.borrow_mut().c.retry_other_turn += 1;
        }
        if let Some(end) = s.last_request_end.filter(|_| s.in_flight == 0) {
            let gap = now.saturating_duration_since(end).as_secs_f64();
            // A turn after over an hour idle.
            if gap > LONG_IDLE_S {
                *self
                    .stats
                    .borrow_mut()
                    .c
                    .returns_after_long_idle
                    .entry(s.tier.clone())
                    .or_default() += 1;
            }
        }
        self.table.update(&offer.session, |s| {
            if s.joins_line() {
                // Back from a rotation, or long after its idle seat ended: wait in the lobby to
                // resume, from now, never refused.
                s.state = SeatState::Lobby;
                s.idle_ended = false;
                s.resumed = true;
                s.arrived = now;
                s.queued_since = Some(now);
            } else if s.state == SeatState::Ended {
                // Idle-ended and back: the end was a guess that proved wrong.
                s.state = SeatState::Seated;
                s.idle_ended = false;
                s.seat_taken = None;
                s.seated_at = Some(now);
                s.queued_since = None;
                s.stops_since_seat = 0;
            } else if s.is_waiting() {
                // A retry keeping its place keeps the start of its wait.
                s.queued_since = if s.away && other_turn {
                    Some(now)
                } else {
                    s.queued_since.or(Some(now))
                };
            }
            s.retried = s.away && !other_turn;
            s.away = false;
            s.refused_turn_offer = None;
            s.arrived = now;
            s.pending_isl = offer.isl;
            s.pending_cached = offer.max_cached();
            s.hbm_resident = offer.hbm_resident;
            s.context_tokens = context_tokens;
            s.hints = hints;
            s.sends_stop_hint |= offer.hints.stopping_point.is_some();
            s.kv_blocked_since = None;
            s.gate_passed = None;
        });
        // An idle member of a gated tier back (paused or idle-ended, top-level).
        if s.is_top()
            && s.in_flight == 0
            && (s.state == SeatState::Paused || (s.state == SeatState::Ended && s.idle_ended))
        {
            let since = s
                .family_last_end
                .or(s.last_request_end)
                .or(s.seated_at)
                .unwrap_or(s.arrived);
            let gap = now.saturating_duration_since(since).as_secs_f64();
            self.note_return(&offer.session, &s.tier, gap);
        }
        // A session back from a rotation, counted per tier.
        if s.state == SeatState::Paused {
            let mut st = self.stats.borrow_mut();
            *st.c.parked_returns.entry(s.tier.clone()).or_default() += 1;
        }
        first
    }

    /// A session the table does not know. Returns the absent parent a new orphan family is keyed
    /// by, when this session heads it.
    fn new_session(&mut self, offer: &Offer, context_tokens: u64) -> Option<String> {
        // A subagent whose parent is in play rides its seat. One whose parent is absent
        // rides the seat of the first sibling naming that parent (an orphan family);
        // the first such sibling holds the seat as a top-level session until the parent
        // arrives.
        let named = offer
            .parent
            .as_deref()
            .filter(|p| *p != offer.session.as_str());
        let who = &offer.who;
        let in_play = self.table.parent_in_play(named);
        // A member's (tier, class) must be its family root's; else it is a family of
        // its own (traces never mix them; a cheap guard).
        let mismatch = in_play
            .map(|p| self.table.root_of(p))
            .filter(|r| !(r.tier == who.tier && r.class == who.class));
        if let Some(r) = mismatch {
            self.family_mismatch(&offer.session, &who.tier, &who.class, r);
        }
        let up = match (in_play, mismatch) {
            (Some(p), None) => Some(p.id.clone()),
            (Some(_), Some(_)) => None,
            (None, _) => named.and_then(|p| {
                self.table
                    .orphan_head(p, &offer.session, &who.tier, &who.class)
                    .map(|s| s.id.clone())
            }),
        };
        let orphan_head = named
            .filter(|_| up.is_none() && in_play.is_none())
            .map(str::to_owned);
        self.table.insert(new_session(offer, up, context_tokens));
        orphan_head
    }

    /// Let a member follow its family's root, and log a member that became one. Returns whether
    /// held turns should be asked again.
    fn join_family(&mut self, id: &str, now: Instant) -> bool {
        let member = self.table.get(id).is_some_and(Session::on_parent);
        let followed = member && self.follow_root(id, now);
        self.log_promotions(now) | followed
    }

    /// When session `id`'s turn is refused if it still waits (`None`: never), and whether that
    /// time leaves its place in the queue alone.
    fn due(&self, id: &str, now: Instant) -> (Option<Instant>, bool) {
        let s = self.table.get(id).expect("in the table");
        let root = self.table.root_of(s);
        // A member riding its seated family's seat is ordered as the family's other turns, by
        // its class due time; its wait limit only refuses it.
        let rides = s.on_parent() && root.is_seated();
        // A subagent waiting on a root back from a rotation is never refused, as its root,
        // unless it is a late member: sent after its parent finished, it
        // waits outside like a newcomer and gets its 429 at the wait limit, even when its
        // arrival brought its family's head back from a rotation.
        let never_refused =
            s.resumed || (s.on_parent() && root.resumed && !self.table.is_late_member(s));
        let waits = s.state == SeatState::Lobby;
        let limit_due =
            (waits && !never_refused).then(|| classify::due_at(&self.config, &s.tier, now));
        let unordered = rides && limit_due.is_some();
        (limit_due, unordered)
    }

    /// Tell steering and the session of a new turn, first offered at `first`.
    fn count_offer(&mut self, offer: &Offer, first: Instant) {
        // A retry keeps the first offer, so to steering it is the same turn.
        let first_s = self.secs(first);
        let s = self.table.get(&offer.session).expect("in the table");
        self.steering
            .offer(&s.tier, &s.class, &offer.session, first_s);
        if s.is_seated() {
            self.steering
                .seated_offer(&s.tier, &s.class, &offer.session, first_s, first_s);
        }
        self.family_request_began(&offer.session);
        self.table.update(&offer.session, |s| s.waiting_turns += 1);
    }

    /// Track the turn until it ends.
    fn insert_turn(
        &mut self,
        offer: Offer,
        first_offer: Instant,
        offered_at: Instant,
        due_at: Option<Instant>,
    ) {
        let unit = self.unit_of(&offer.session);
        let s = self.table.get(&offer.session).expect("in the table");
        let (tier, class) = (s.tier.clone(), s.class.clone());
        self.turns.insert(
            offer.request_id,
            Turn {
                session: offer.session,
                unit,
                tier,
                class,
                isl: offer.isl,
                first_offer,
                offered_at,
                ingress: offer.ingress,
                due_at,
                go_at: Cell::new(None),
                passed_at: Cell::new(None),
                let_in_at: None,
                decode_cap_held: Cell::new(false),
                held_by: Cell::new(None),
                dispatched_at: None,
                worker: None,
                first_token_at: None,
                session_final: offer.session_final,
                sessionless: offer.sessionless,
                hints: offer.hints,
                turn_id: offer.turn_id,
                gate_ttft_s: None,
                progress: offer.progress,
                cached: offer.cached,
                cached_lower: offer.cached_lower,
                pooled: offer.pooled,
                priced: false,
                meter_ids: (None, None),
                audit: None,
                sent_at: None,
                prefill_done_at: None,
            },
        );
    }

    /// The context session `offer.session` books from this request on: its largest so far, or
    /// the request's own when that is larger or the client shortened the conversation.
    ///
    /// The client shortened it when the request says so, or when the prompt is under half the
    /// booking. A smaller drop with no hint is more often a side request, and the next one is
    /// back at full size. The booking still covers every other open turn of the session.
    fn context_to_book(&self, offer: &Offer) -> u64 {
        let Some(s) = self.table.get(&offer.session) else {
            return offer.isl;
        };
        let booked = s.context_tokens;
        if offer.isl >= booked {
            return offer.isl;
        }
        let why = if offer.hints.compacted {
            SHRINK_HINT
        } else if offer.isl < booked / 2 {
            SHRINK_HALVED
        } else {
            return booked;
        };
        let open = if s.has_open_turn() {
            let turns = self.turns.values().filter(|t| t.session == s.id);
            turns
                .map(|t| t.isl.max(t.progress.context_tokens() as u64))
                .max()
        } else {
            None
        };
        let context = offer.isl.max(open.unwrap_or(0)).min(booked);
        if context < booked {
            *self
                .stats
                .borrow_mut()
                .c
                .booking_shrinks
                .entry(why)
                .or_default() += 1;
        }
        context
    }

    /// Subagents of `id` that arrived before it (or outlived an earlier session of that id) join
    /// it: the group holds one seat, its root's. A subagent seated on its own hands its seat to
    /// the root at once, so a parent never waits behind its own subagent; a waiting one gives the
    /// root its place in the lobby when that is earlier.
    ///
    /// Returns whether any joined: their held turns are now judged on the group (they ride
    /// at once when the root holds a seat and their KV fits TOTAL), so the gate must ask
    /// again.
    fn adopt_orphans(&mut self, id: &str, now: Instant) -> bool {
        // Never an ancestor of `id`: a parent link back down the chain would make a cycle.
        let ancestors = self
            .table
            .get(id)
            .map(|s| self.table.ancestors(s))
            .unwrap_or_default();
        let Some(root) = self.table.get(id).map(|s| self.table.root_of(s).clone()) else {
            return false;
        };
        let mut orphans: Vec<String> = Vec::new();
        for c in self.table.orphans_of(id) {
            if ancestors.contains(&c) {
                continue;
            }
            let Some(o) = self.table.get(&c) else {
                continue;
            };
            if o.tier == root.tier && o.class == root.class {
                orphans.push(c);
            } else {
                let (tier, class) = (o.tier.clone(), o.class.clone());
                self.family_mismatch(&c, &tier, &class, &root);
            }
        }
        if orphans.is_empty() {
            return false;
        }
        let mut had_seat = false;
        let mut earliest: Option<Instant> = None;
        // Each joining orphan head brings its family's attained service to the new root, and when
        // the family was let in.
        let mut served = 0.0;
        let mut let_in: Option<Instant> = None;
        for c in &orphans {
            self.table.update(c, |c| {
                had_seat |= c.is_seated();
                served += std::mem::take(&mut c.served_s);
                let_in = [let_in, c.let_in_at].into_iter().flatten().min();
                if c.is_waiting() && !c.away {
                    earliest = match (earliest, c.queued_since) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    };
                }
                c.up = Some(id.to_owned());
            });
            // It no longer waits in a place of its own.
            self.forget_waiter(c);
        }
        let Some(root) = self.table.get(id).map(|s| self.table.root_of(s).id.clone()) else {
            return true;
        };
        for c in &orphans {
            self.family_event(c, now, "adopt", id);
        }
        if served > 0.0 {
            self.table.update(&root, |r| r.served_s += served);
        }
        if let Some(at) = let_in {
            self.let_in(&root, at);
        }
        if had_seat {
            self.fit_go.borrow_mut().remove(&root);
            if let Some(waited) = self.take_seat(&root, now) {
                self.seat_event(&root, now, "seat", "child", Some(waited));
            }
        } else if let Some(at) = earliest {
            self.table.update(&root, |r| {
                if r.is_waiting() {
                    r.queued_since = Some(r.queued_since.map_or(at, |q| q.min(at)));
                }
            });
        }
        true
    }

    /// A turn of subagent `id`, on its parent, arrived: it wakes its group. A root paused by a
    /// rotation re-enters the lobby to resume (never refused); an idle-ended root is seated
    /// again, or joins the line too when it is long away (as its own return would). A subagent not seated, or seated while its root is
    /// not, waits: the gate seats it on the root's seat once its KV fits
    /// ([`SeatInputs::rider_fit`]). Returns whether the root changed state (the gate must ask
    /// its waiting members again).
    fn follow_root(&mut self, id: &str, now: Instant) -> bool {
        let Some(root) = self.table.get(id).map(|s| self.table.root_of(s).id.clone()) else {
            return false;
        };
        let mut returned = false;
        let mut resumed = false;
        self.table.update(&root, |r| match r.state {
            _ if r.joins_line() => {
                resumed = true;
                r.state = SeatState::Lobby;
                r.idle_ended = false;
                r.resumed = true;
                r.arrived = now;
                r.queued_since = Some(now);
            }
            SeatState::Ended if r.idle_ended => {
                returned = true;
                r.state = SeatState::Seated;
                r.idle_ended = false;
                r.seat_taken = None;
                r.seated_at = Some(now);
                r.queued_since = None;
                r.stops_since_seat = 0;
            }
            _ => {}
        });
        if returned {
            self.seat_event(&root, now, "seat", "idle_return", Some(0.0));
        }
        let root_seated = self.table.get(&root).is_some_and(Session::is_seated);
        self.table.update(id, |s| {
            if !root_seated && s.state != SeatState::Lobby && s.in_flight == 0 {
                s.state = SeatState::Lobby;
                s.seated_at = None;
                s.queued_since = Some(now);
            }
        });
        returned || resumed
    }

    /// Whether the turn table has room for one more turn. Call before [`Self::offer`];
    /// `false` means refuse the turn (a 429) without touching any session. At the cap it
    /// first evicts the turns whose events were lost ([`Self::turn_evictable`]); a waiting or
    /// in-flight turn is never evicted. Warns at [`TURN_TABLE_WARN`] of the cap and when it
    /// first refuses.
    pub fn turn_room(&mut self, now: Instant) -> bool {
        if self.turns.len() >= self.max_turns {
            let rescan = self
                .turn_scan_empty_at
                .is_none_or(|at| now.saturating_duration_since(at) >= SWEEP_EVERY);
            if rescan {
                let evicted = self.evict_turns(now);
                self.turn_scan_empty_at = (evicted == 0).then_some(now);
            }
        }
        let len = self.turns.len();
        let cap = self.max_turns;
        let share = len as f64 / cap.max(1) as f64;
        // Warned once as this turn brings the table to the warning share; again only after
        // it fell below the re-arm share.
        if (len + 1) as f64 >= TURN_TABLE_WARN * cap as f64 {
            if !self.turn_table_warned {
                self.turn_table_warned = true;
                tracing::warn!(
                    target: "session_scheduler",
                    turns = len,
                    cap,
                    "the turn table is at {:.0}% of its cap; at the cap new turns are refused \
                     (429) unless ended or overdue turns can be evicted",
                    share * 100.0
                );
            }
        } else if share < TURN_TABLE_REARM {
            self.turn_table_warned = false;
        }
        if len < cap {
            self.turn_table_full = false;
            return true;
        }
        self.stats.borrow_mut().c.turn_table_full += 1;
        if !self.turn_table_full {
            self.turn_table_full = true;
            tracing::error!(
                target: "session_scheduler",
                turns = len,
                cap,
                "the turn table is full of waiting or in-flight turns: new turns are refused \
                 (429) until one ends; the stats line counts them (turn_table_full)"
            );
        }
        false
    }

    /// A turn whose events were lost, safe to drop at the cap. Undispatched: past its
    /// due time by a further wait limit (the router refuses a waiter at its due time, so its
    /// abort never arrived). Dispatched: in flight longer than `sessions.idle_end_s` (its
    /// finish never arrived). A waiting turn with no due time (seated, or back from a
    /// rotation) and every other in-flight turn are live and stay.
    pub fn turn_evictable(&self, t: &Turn, now: Instant) -> bool {
        match t.dispatched_at {
            Some(at) => {
                now.saturating_duration_since(at).as_secs_f64()
                    >= self.config.admission.sessions.idle_end_s
            }
            None => t
                .due_at
                .is_some_and(|due| now >= due + self.config.wait_limit(&t.tier)),
        }
    }

    /// Drop every evictable turn ([`Self::turn_evictable`]); returns how many.
    fn evict_turns(&mut self, now: Instant) -> usize {
        let gone: Vec<String> = self
            .turns
            .iter()
            .filter(|(_, t)| self.turn_evictable(t, now))
            .map(|(id, _)| id.clone())
            .collect();
        let mut waiting = Vec::new();
        for id in &gone {
            let Some(t) = self.turns.remove(id) else {
                continue;
            };
            self.decode.end(id);
            if let Some(f) = self.forecast.as_mut() {
                f.queue.forget(id);
            }
            if t.dispatched_at.is_some() {
                self.cut_off(&t, now);
            } else {
                waiting.push(t.session);
            }
        }
        for session in &waiting {
            self.turn_left(session);
            self.park_requestless(session, now);
        }
        if !gone.is_empty() {
            self.stats.borrow_mut().c.turn_table_evicted += gone.len() as u64;
            tracing::warn!(
                target: "session_scheduler",
                evicted = gone.len(),
                left = self.turns.len(),
                "turn table at its cap: dropped turns whose finish or refusal never arrived"
            );
        }
        gone.len()
    }

    /// A turn of session `id` that waited to be sent waits no longer.
    pub(super) fn turn_left(&mut self, id: &str) {
        self.table.update(id, |s| {
            s.waiting_turns = s.waiting_turns.saturating_sub(1);
        });
    }

    /// The turn table's size as a share of its cap (the `turn_table_usage_ratio` gauge).
    pub fn turn_table_usage(&self) -> f64 {
        self.turns.len() as f64 / self.max_turns.max(1) as f64
    }
}

/// A session as its first request finds it: waiting in the line, under `up`'s seat when it is a
/// member of a family in play.
pub(super) fn new_session(offer: &Offer, up: Option<String>, context_tokens: u64) -> Session {
    let now = offer.ingress;
    Session {
        id: offer.session.clone(),
        parent: offer.parent.clone(),
        up,
        tenant: offer.who.tenant.clone(),
        tier: offer.who.tier.clone(),
        class: offer.who.class.clone(),
        state: SeatState::Lobby,
        in_flight: 0,
        waiting_turns: 0,
        first_offer: now,
        arrived: now,
        queued_since: Some(now),
        seated_at: None,
        let_in_at: None,
        context_tokens,
        pending_isl: offer.isl,
        pending_cached: offer.max_cached(),
        turns_served: 0,
        stops_since_seat: 0,
        at_stop: false,
        stop_by: None,
        sends_stop_hint: offer.hints.stopping_point.is_some(),
        resumed: false,
        last_request_end: None,
        requests_since_stop: 0,
        family_last_end: None,
        hints: offer.hints,
        long_think_ended: false,
        kv_blocked_since: None,
        gate_passed: None,
        away: false,
        absent: false,
        idle_ended: false,
        ended_seat: None,
        refused_turn_offer: None,
        retried: false,
        hbm_resident: offer.hbm_resident,
        sessionless: offer.sessionless,
        served_s: 0.0,
        lapsed: false,
        seat_taken: None,
        refused_since: None,
        back_after_lease: None,
    }
}
