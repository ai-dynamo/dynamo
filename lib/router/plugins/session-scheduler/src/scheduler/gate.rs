// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The dispatch gate: whether a waiting turn may go now, and why not.

use std::collections::BTreeSet;
use std::time::Duration;

use dynamo_kv_router::plugins::experimental::dispatch_gate::DispatchDecision;
use tokio::time::Instant;

use super::{FIT_AT_LIMIT_LEAD, State, Turn};
use crate::admission::{HoldReason, SeatInputs, SeatNeed};
use crate::classify::{self, session_id};
use crate::decision_log::{Ahead, KvPicture, Verdict};
use crate::fairness;
use crate::rotation::BACKLOG_WAIT_S;
use crate::session::{SeatState, Session};
use crate::steering::STEP_S;

/// A seated turn with no attainment target whose KV does not fit the HOT budget waits at most
/// this long from its arrival, then goes.
const SEATED_HOLD: Duration = Duration::from_secs(120);

/// The same in a tier that has a target for another class.
const SEATED_HOLD_PROMISED_TIER: Duration = Duration::from_secs(10);

/// [`HoldReason::BehindEarlier`]'s name in the counters and the decision log.
const BEHIND_EARLIER: &str = "behind_earlier";

/// [`HoldReason::KvBudget`]'s name in the counters and the decision log.
const KV_BUDGET: &str = "kv_budget";

impl State {
    pub(super) fn kv_picture(&self) -> KvPicture {
        let pool = self.pool.snapshot();
        let (hot, total) = self.table.booked();
        KvPicture {
            hot_hbm: pool.hot_hbm_tokens,
            hbm: pool.total_hbm_tokens,
            dram: pool.total_dram_tokens,
            hot,
            total,
        }
    }

    fn log_verdict(&self, s: &Session, now: Instant, verdict: &Result<(), HoldReason>) {
        let name = verdict.as_ref().err().map_or("admit", HoldReason::name);
        // A `behind_earlier` hold whose head changed is written too, so the line names
        // the session this one waits behind now, not the first head of its wait.
        let ahead_moved = matches!(verdict, Err(HoldReason::BehindEarlier { ahead })
            if self.log.ahead_changes(&s.id, ahead));
        if !self.log.verdict_changes(&s.id, name) && !ahead_moved {
            return;
        }
        let detail = verdict
            .as_ref()
            .err()
            .map_or_else(String::new, |r| match r {
                HoldReason::BehindEarlier { ahead } => {
                    let ahead = session_id(ahead).to_owned();
                    format!("{:?}", HoldReason::BehindEarlier { ahead })
                }
                r => format!("{r:?}"),
            });
        // L5: what the head this session waits behind is doing.
        let ahead = match verdict {
            Err(HoldReason::BehindEarlier { ahead }) => Some(self.ahead_state(ahead, now)),
            _ => None,
        };
        self.log.verdict(Verdict {
            t: self.secs(now),
            session: &s.id,
            tenant: &s.tenant,
            tier: &s.tier,
            class: &s.class,
            parent: s.parent.as_deref(),
            family: &self.table.root_of(s).id,
            verdict: name,
            detail,
            kv: self.kv_picture(),
            ahead,
            // The batch-yield level a kv_budget hold was made at, so a live log tells the
            // yield (the yielding class's HOT cap scaled by 1 - y) from other KV holds. Read only.
            yield_scale: (matches!(verdict, Err(HoldReason::KvBudget { .. }))
                && self.config.admission.fairness.batch_yield.is_some())
            .then_some(self.yield_level),
            // A rider's hold has another HOT rule: its room is not these terms'.
            hot_terms: match verdict {
                Err(HoldReason::KvBudget { hot_room, .. }) => {
                    Some(self.seat_inputs(now).hot_terms(s)).filter(|h| h.room() == *hot_room)
                }
                _ => None,
            },
        });
    }

    /// The table's view of session `id`, a waiter ahead of another.
    fn ahead_state(&self, id: &str, now: Instant) -> Ahead {
        let Some(a) = self.table.get(id) else {
            return Ahead {
                session: id.to_owned(),
                state: "gone",
                away: false,
                kv_blocked: false,
                waited_s: 0.0,
            };
        };
        let state = match a.state {
            SeatState::Lobby => "lobby",
            SeatState::Paused => "paused",
            SeatState::Seated => "seated",
            SeatState::Ended => "ended",
        };
        let since = a.queued_since.unwrap_or(a.arrived);
        Ahead {
            session: id.to_owned(),
            state,
            away: a.away,
            kv_blocked: a.kv_blocked_since.is_some(),
            waited_s: (now.saturating_duration_since(since).as_secs_f64() * 1000.0).round()
                / 1000.0,
        }
    }

    /// Count a gate verdict on waiting session `s` (fire counters).
    fn count_verdict(&self, s: &Session, verdict: &Result<(), HoldReason>, now: Instant) {
        let name = verdict.as_ref().err().map_or("admit", HoldReason::name);
        let mut stats = self.stats.borrow_mut();
        if stats.is_new(&s.id, name) {
            match verdict {
                Err(HoldReason::BehindEarlier { ahead }) => {
                    if self.table.get(ahead).is_some_and(|a| a.away) {
                        stats.c.away_held_place += 1;
                    }
                }
                Err(HoldReason::KvBudget {
                    need,
                    hot_room,
                    total_room,
                }) => {
                    // Would it fit without the room kept for other tiers?
                    let (hot_kept, total_kept) = self.seat_inputs(now).reserve_from(s);
                    if (hot_kept > 0 || total_kept > 0)
                        && *need <= hot_room + hot_kept
                        && *need <= total_room + total_kept
                    {
                        stats.c.reserve_bound += 1;
                    }
                }
                _ => {}
            }
        }
        stats.verdict(&s.id, &s.tier, name);
        // Only a waiter's verdict: a seated family's turn says nothing about the line.
        if s.is_top() && s.is_waiting() {
            self.note_seat_need(&s.tier, verdict);
        }
    }

    /// Keep what the front of `tier`'s line is held by. A waiter behind another is not the front.
    fn note_seat_need(&self, tier: &str, verdict: &Result<(), HoldReason>) {
        let need = match verdict {
            Err(HoldReason::BehindEarlier { .. }) => return,
            Err(hold) => hold.seat_need(),
            Ok(()) => SeatNeed::None,
        };
        // Every gate check lands here: write only a change, so a check allocates nothing.
        let mut needs = self.seat_needs.borrow_mut();
        if needs.get(tier) != Some(&need) {
            needs.insert(tier.to_owned(), need);
        }
    }

    /// The tiers short of seats now: the front of the tier's line is held, and either a freed seat
    /// relieves that hold or a family has waited [`BACKLOG_WAIT_S`]. Counts the tier's family
    /// seats and waiters ([`SessionTable::tier_load`]), never every session: a subagent on its
    /// parent's seat is not top-level, so a family is one unit. To make the family the
    /// fairness unit beyond that, only this count and the candidate rule in
    /// [`fairness::rotations`] change.
    pub(super) fn short_tiers(&self) -> BTreeSet<String> {
        self.seat_needs
            .borrow()
            .iter()
            .filter(|(tier, need)| match need {
                SeatNeed::None => false,
                SeatNeed::IfItLasts => self.longest_wait_s(tier) >= BACKLOG_WAIT_S,
                SeatNeed::Now => self.table.tier_load(tier).waiting_top > 0,
            })
            .map(|(tier, _)| tier.clone())
            .collect()
    }

    /// How long the family of `tier` that waits longest for a seat has waited, s; 0 with none.
    fn longest_wait_s(&self, tier: &str) -> f64 {
        let now = self.last_sweep.unwrap_or(self.epoch);
        let waits = self.table.lobby().values().flatten().filter_map(|k| {
            let s = self.table.get(&k.session).filter(|s| s.tier == tier)?;
            Some(now.saturating_duration_since(s.order_at()))
        });
        waits.max().unwrap_or_default().as_secs_f64()
    }

    pub(super) fn seat_inputs(&self, now: Instant) -> SeatInputs<'_> {
        SeatInputs {
            config: &self.config,
            table: &self.table,
            pool: self.pool.snapshot(),
            forecast: self.forecast.as_ref(),
            duty: &self.duty,
            meter: &self.meter,
            prefill_workers: self.backlog.len(),
            at_risk: self.at_risk.clone(),
            seated_at_risk: &self.seated_at_risk,
            protect_caps: &self.protect_caps,
            yield_level: self.yield_level,
            decode_turn_s: self.decode_turn_s,
            decode_slots: self.decode_limits.total_limit(),
            worker_limits: self.worker_limits(),
            now_s: self.secs(now),
        }
    }

    /// Whether waiting session `s` may seat now.
    pub fn seat_verdict(&self, s: &Session, now: Instant) -> Result<(), HoldReason> {
        fairness::order_check(&self.config, &self.table, &self.protect_caps, now, s)?;
        self.seat_inputs(now).seat_check(s)
    }

    /// The gate's answer for queue head `request_id` of session `session` (the request's
    /// session id, or its one-request session's id when it has none). A turn the scheduler
    /// does not track but whose session it knows is held, never passed: it bypassed
    /// the seat, tier and capacity checks before. It is asked again after [`STEP_S`],
    /// and the router refuses it at its due time. A turn of an unknown session (the
    /// startup calibration's own requests) goes.
    ///
    /// A waiting session whose own turn the gate lets go is marked
    /// [`Session::gate_passed`] until it is dispatched or held again, so the service order
    /// does not hold the sessions behind it while it waits on router room only
    /// ([`crate::session::ROUTER_WAIT_PASS`]).
    pub fn gate_check(&mut self, request_id: &str, id: &str, now: Instant) -> DispatchDecision {
        // The scan runs only for a turn whose record was lost.
        let known = || self.table.iter().any(|s| session_id(&s.id) == id);
        if !self.turns.contains_key(request_id) && known() {
            let n = {
                let mut stats = self.stats.borrow_mut();
                stats.c.unknown_turn_holds += 1;
                stats.c.unknown_turn_holds
            };
            if n == 1 {
                tracing::warn!(
                    target: "session_scheduler",
                    request_id,
                    session = id,
                    "a queued turn of a known session is not tracked: held; the stats line \
                     counts these (unknown_turn_holds)"
                );
            }
            return DispatchDecision::Hold {
                until: Some(now + Duration::from_secs_f64(STEP_S)),
            };
        }
        let decision = self.check(request_id, now);
        self.apply_gate_mark(now);
        if let Some(t) = self.turns.get(request_id) {
            if matches!(decision, DispatchDecision::Go { .. }) {
                t.go_at.set(t.go_at.get().or(Some(now)));
                t.passed_at.set(t.passed_at.get().or(Some(now)));
            } else {
                t.passed_at.set(None);
            }
        }
        decision
    }

    /// Set [`Session::gate_passed`] from the last check's mark. A change only: a session
    /// already marked keeps the time it was first let go, and only a waiting session is marked.
    fn apply_gate_mark(&mut self, now: Instant) {
        let Some((id, passed)) = self.gate_mark.take() else {
            return;
        };
        let change = self.table.get(&id).is_some_and(|s| {
            if passed {
                s.gate_passed.is_none() && s.is_waiting()
            } else {
                s.gate_passed.is_some()
            }
        });
        if change {
            self.table
                .update(&id, |s| s.gate_passed = passed.then_some(now));
        }
    }

    /// Count a decode cap hold (every ask, by the limit that binds, and each turn once)
    /// and log the start of a hold episode with the terms it was made on.
    fn note_decode_cap_hold(
        &self,
        turn: &Turn,
        hold: &HoldReason,
        decode_slots: Option<u64>,
        now: Instant,
    ) {
        let HoldReason::DecodeCap(room) = hold else {
            return;
        };
        turn.held_by.set(Some(room.bound.key()));
        let mut stats = self.stats.borrow_mut();
        stats.c.decode_cap_holds += 1;
        *stats
            .c
            .decode_cap_holds_by
            .entry(room.bound.key())
            .or_insert(0) += 1;
        if !turn.decode_cap_held.replace(true) {
            stats.c.decode_cap_turns_held += 1;
        }
        match self.decode_cap_episode.get() {
            Some((start_s, asks)) => self.decode_cap_episode.set(Some((start_s, asks + 1))),
            None => {
                self.decode_cap_episode.set(Some((self.secs(now), 1)));
                tracing::debug!(
                    target: "session_scheduler",
                    in_flight = room.in_flight,
                    cap = room.cap,
                    bound = room.bound.key(),
                    decode_slots,
                    "decode cap holding"
                );
            }
        }
    }

    /// The gate's answer for a queue head. Reads only.
    pub fn check(&self, request_id: &str, now: Instant) -> DispatchDecision {
        let go = DispatchDecision::go(None);
        self.gate_mark.set(None);
        let Some(turn) = self.turns.get(request_id) else {
            return go;
        };
        turn.held_by.set(None);
        let Some(s) = self.table.get(&turn.session) else {
            return go;
        };
        // Past the decode cap no turn of a tier without a target goes; it is asked again
        // on the next notify (a turn ending frees a slot), or at the latest at its due time or
        // after [`STEP_S`].
        // A turn with a seat has no due time, so its wait is measured from its own arrival.
        let inputs = self.seat_inputs(now);
        let limit = classify::due_at(&self.config, &s.tier, turn.ingress);
        let capped = inputs.decode_cap_check(s).and_then(|()| {
            // The order first: it is a lookup, and the prefill part projects the queues. A turn
            // behind its own tenant's head is held below, whatever prefill has room for.
            if now + FIT_AT_LIMIT_LEAD >= limit || self.waits_behind_own_tenant(s, turn, now) {
                return Ok(());
            }
            inputs.prefill_check(s)
        });
        if let Err(hold) = capped {
            self.note_decode_cap_hold(turn, &hold, inputs.decode_slots, now);
            // The plugin holds it: it holds its place again.
            self.gate_mark.set(Some((s.id.clone(), false)));
            tracing::trace!(target: "session_scheduler", request_id, ?hold, "decode cap hold");
            let recheck = now + Duration::from_secs_f64(STEP_S);
            return DispatchDecision::Hold {
                until: Some(turn.due_at.map_or(recheck, |due| due.min(recheck))),
            };
        }
        if let Some((start_s, asks)) = self.decode_cap_episode.take() {
            tracing::debug!(
                target: "session_scheduler",
                held_s = self.secs(now) - start_s,
                asks,
                "decode cap released"
            );
        }
        let waits_on_root = s.on_parent() && !self.table.root_of(s).is_seated();
        match s.state {
            SeatState::Seated if !waits_on_root => self.seated_turn(s, turn, now),
            _ if s.on_parent() || s.ended_seat.is_some() => self.rider_turn(s, turn, now),
            // Without a seat, its turn is a waiter's. No rule takes the seat of a session with
            // a turn waiting, so an ended or paused one is not expected here; if one comes, it
            // needs a seat like any other.
            SeatState::Seated | SeatState::Lobby | SeatState::Paused | SeatState::Ended => {
                // At its wait limit a fitting session seats
                // whatever the order, instead of being refused.
                let at_limit = turn
                    .due_at
                    .is_some_and(|due| now + FIT_AT_LIMIT_LEAD >= due);
                // Not at an admission wait target, which refuses: fit-at-limit is the
                // wait limit's alternative to a refusal, and at a short target it would seat a
                // best-effort newcomer ahead of the order.
                let fit_at_limit = !self.config.is_promised_tier(&s.tier);
                // Most checks are of a waiter already behind an earlier one of its own tenant,
                // asked again on each notify. That verdict needs no walk of the other tenants:
                // the same hold, the same counts, nothing new to log.
                if !(fit_at_limit && at_limit) && self.still_behind_own_tenant(s, now) {
                    self.gate_mark.set(Some((s.id.clone(), false)));
                    self.stats
                        .borrow_mut()
                        .verdict(&s.id, &s.tier, BEHIND_EARLIER);
                    return self.hold_decision(turn, now, fit_at_limit, at_limit);
                }
                let mut verdict = self.seat_verdict(s, now);
                // Never past a protect tier's own cap: at its wait limit a capped session gets
                // a plain 429 like any other.
                let capped = matches!(verdict, Err(HoldReason::ProtectCap { .. }));
                if verdict.is_err() && fit_at_limit && at_limit && !capped {
                    verdict = self.seat_inputs(now).kv_fit(s);
                    if verdict.is_ok() {
                        self.fit_go.borrow_mut().insert(s.id.clone());
                    }
                }
                self.count_verdict(s, &verdict, now);
                self.log_verdict(s, now, &verdict);
                // Mark only a long prefill (its uncached tokens on the best cached prefix), which
                // waits for room shorter turns do not use; a short
                // head keeps its place, pacing the seats behind it on the busy prefill.
                let long =
                    turn.isl.saturating_sub(s.pending_cached) > self.config.long_prompt_tokens;
                self.gate_mark
                    .set(Some((s.id.clone(), verdict.is_ok() && long)));
                match verdict {
                    Ok(()) => go,
                    Err(_) => self.hold_decision(turn, now, fit_at_limit, at_limit),
                }
            }
        }
    }

    /// The hold a waiting turn gets. Never a bare Hold:
    /// a turn without a due time (a parked session back, never refused) is asked again on the
    /// next notify, or at the latest after [`STEP_S`].
    fn hold_decision(
        &self,
        turn: &Turn,
        now: Instant,
        fit_at_limit: bool,
        at_limit: bool,
    ) -> DispatchDecision {
        let recheck = || now + Duration::from_secs_f64(STEP_S);
        if fit_at_limit && !at_limit {
            // A fit-at-limit session is asked once more just before its due time.
            DispatchDecision::Hold {
                until: Some(
                    turn.due_at
                        .map_or_else(recheck, |due| due - FIT_AT_LIMIT_LEAD),
                ),
            }
        } else {
            // The router refuses it at its due time.
            DispatchDecision::Hold {
                until: Some(turn.due_at.unwrap_or_else(recheck)),
            }
        }
    }

    /// Whether `s`'s turn needs a seat first and its family waits behind another of its own
    /// tenant, so the order alone holds it ([`Self::seat_verdict`]). Not in the last moment before
    /// its due time, when a turn may go out of order.
    fn waits_behind_own_tenant(&self, s: &Session, turn: &Turn, now: Instant) -> bool {
        let root = self.table.root_of(s);
        turn.due_at.is_none_or(|due| now + FIT_AT_LIMIT_LEAD < due)
            && root.ended_seat.is_none()
            && self.table.held_by_own_tenant(root, now)
    }

    /// Whether waiter `s`'s last verdict was `behind_earlier` and it still waits behind a
    /// waiter of its own tenant that holds its place. Then [`Self::seat_verdict`] is that
    /// hold again whatever the other tenants hold ([`fairness::earlier`] always finds the own
    /// tenant's head before `s`), its counters change only by the check, and its decision
    /// log line is unchanged. Exact, not a heuristic: anything else takes the full path.
    fn still_behind_own_tenant(&self, s: &Session, now: Instant) -> bool {
        self.stats.borrow().last_is(&s.id, BEHIND_EARLIER)
            && !self.log.verdict_changes(&s.id, BEHIND_EARLIER)
            && self.table.held_by_own_tenant(s, now)
            && self.logged_ahead_waits(s)
    }

    /// The head `s`'s last hold line named still waits, in the lobby or paused (or no
    /// line names one: the hold log is off). Once that head seated, left or ended, the full
    /// check runs once and logs the head `s` waits behind now; the verdict is the same either
    /// way (only the log reads this).
    fn logged_ahead_waits(&self, s: &Session) -> bool {
        self.log.logged_ahead(&s.id).is_none_or(|a| {
            self.table
                .get(&a)
                .is_some_and(|a| matches!(a.state, SeatState::Lobby | SeatState::Paused))
        })
    }

    /// A turn of subagent `s`, on its parent and not seated. With its root seated it rides the
    /// root's seat once its own KV fits TOTAL ([`SeatInputs::rider_fit`]): no service order,
    /// no tier cap. With its root waiting, the group seats as one at the root's place: the
    /// root's seat verdict, then this subagent's KV with the root's added. Not fitting, it
    /// waits, and is refused at its wait limit like any waiter (never while its root is back
    /// from a rotation: it then has no due time, unless it is a late member).
    fn rider_turn(&self, s: &Session, turn: &Turn, now: Instant) -> DispatchDecision {
        let root = self.table.root_of(s);
        // The family's seat ended a moment ago and its root goes on with it.
        let has_seat = root.is_seated() || root.ended_seat.is_some();
        // As in [`Self::check`]: a waiting root still behind its own tenant's head holds the
        // group again, with the same counts and no new log line for the root or this rider.
        // The full path below stops at the root's verdict too: rider_fit and family_check
        //  run only after the root's verdict passes.
        if !has_seat
            && root.is_waiting()
            && self.still_behind_own_tenant(root, now)
            && !self.log.verdict_changes(&s.id, BEHIND_EARLIER)
        {
            self.stats
                .borrow_mut()
                .verdict(&root.id, &root.tier, BEHIND_EARLIER);
            return DispatchDecision::Hold {
                until: Some(
                    turn.due_at
                        .unwrap_or_else(|| now + Duration::from_secs_f64(STEP_S)),
                ),
            };
        }
        let inputs = self.seat_inputs(now);
        // A rider of a seated family of a tier without a
        // target fits on TOTAL, passes the family in-flight cap, then takes the seated-turn
        // rule on HOT (its root's own turn's rule).
        let seated_rule = has_seat && self.config.target(&s.tier, &s.class).is_none();
        let verdict = if seated_rule {
            let v = inputs
                .rider_fit_total(s)
                .and_then(|()| inputs.family_check(s));
            if v.is_ok() {
                // Held on HOT, the turn keeps its last verdict until it goes (as a seated
                // turn's HOT hold, counted in `seated_turn_holds`).
                let hot = self.seated_hot_hold(s, turn, now);
                if matches!(hot, DispatchDecision::Hold { .. }) {
                    return hot;
                }
            }
            self.count_verdict(s, &v, now);
            v
        } else if has_seat {
            let v = inputs.rider_fit(s, 0).and_then(|()| inputs.family_check(s));
            self.count_verdict(s, &v, now);
            v
        } else {
            let v = self.seat_verdict(root, now);
            if root.is_waiting() {
                self.count_verdict(root, &v, now);
                self.log_verdict(root, now, &v);
            }
            let v = v
                .and_then(|()| inputs.rider_fit(s, root.turn_tokens()))
                .and_then(|()| inputs.family_check(s));
            // The family waits as one: what holds this member keeps its root waiting too.
            if root.is_waiting() {
                self.note_seat_need(&root.tier, &v);
            }
            v
        };
        self.log_verdict(s, now, &verdict);
        match verdict {
            Ok(()) => DispatchDecision::go(None),
            Err(hold) => {
                if has_seat {
                    turn.held_by.set(Some(hold.name()));
                }
                DispatchDecision::Hold {
                    until: Some(
                        turn.due_at
                            .unwrap_or_else(|| now + Duration::from_secs_f64(STEP_S)),
                    ),
                }
            }
        }
    }

    /// A seated session's turn goes, unless its HOT booking does not fit; then it waits up to
    /// [`SEATED_HOLD`] from its arrival and goes anyway. A
    /// promised pair's turn is never held on HOT: a 10 s
    /// hold over an 8 s TTFT would make every full hold a miss.
    ///
    /// A turn of a family already running a turn goes
    /// only within the family's share ([`SeatInputs::family_check`]), whatever its tier; held, it
    /// is asked again at the next notify (a family turn finishing) or after [`STEP_S`],
    /// and is never refused (a seated session's turn has no due time).
    fn seated_turn(&self, s: &Session, turn: &Turn, now: Instant) -> DispatchDecision {
        let family = self.seat_inputs(now).family_check(s);
        if let Err(hold) = &family {
            turn.held_by.set(Some(hold.name()));
            self.count_verdict(s, &family, now);
            self.log_verdict(s, now, &family);
            return DispatchDecision::Hold {
                until: Some(now + Duration::from_secs_f64(STEP_S)),
            };
        }
        // Close a family_cap hold in the counters and the decision log (a no-op otherwise).
        self.count_verdict(s, &family, now);
        self.log_verdict(s, now, &family);
        self.seated_hot_hold(s, turn, now)
    }

    /// The seated-turn rule's HOT part ([`Self::seated_turn`]): `s`'s turn goes if its KV fits
    /// the HOT budget beside all booked, else waits up to [`SEATED_HOLD`] from
    /// its arrival and goes anyway. A promised pair or a session with a turn in flight: it goes.
    /// Also a rider's of a seated family in a tier without a target.
    fn seated_hot_hold(&self, s: &Session, turn: &Turn, now: Instant) -> DispatchDecision {
        let go = DispatchDecision::go(None);
        if s.in_flight > 0 || self.config.target(&s.tier, &s.class).is_some() {
            return go;
        }
        let hold = if self.config.is_promised_tier(&s.tier) {
            SEATED_HOLD_PROMISED_TIER
        } else {
            SEATED_HOLD
        };
        let until = turn.ingress + hold;
        if now >= until {
            return go;
        }
        let inputs = self.seat_inputs(now);
        let (hot_cap, _) = inputs.caps();
        let (hot_booked, _) = self.table.booked();
        let already = self.table.hot_of(s);
        let need = s.turn_tokens().saturating_sub(already);
        if hot_booked + need <= hot_cap {
            go
        } else {
            turn.held_by.set(Some(KV_BUDGET));
            self.stats.borrow_mut().c.seated_turn_holds += 1;
            DispatchDecision::Hold { until: Some(until) }
        }
    }
}
