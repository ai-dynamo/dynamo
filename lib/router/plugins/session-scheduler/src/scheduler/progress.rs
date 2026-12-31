// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A turn from dispatch to its end: seated, sent, first token, finished, cancelled or refused.

use dynamo_kv_router::plugins::request_classifier::WorkerWithDpRank;
use tokio::time::Instant;

use super::{
    Judged, Outcome, PASS_LOOKBACK, State, Turn, TurnAudit, nanos_since, placed_cached, pool_load_s,
};
use crate::admission::RATE_WINDOW_S;
use crate::classify;
use crate::decision_log::{PriceLine, Verdict};
use crate::fairness::{self, StopBy};
use crate::session::{EndedSeat, SeatState, Session};
use crate::telemetry::WAIT_LIMIT;

/// The forecast's figures for one turn, taken when it is sent.
struct DispatchPrice {
    /// Prompt tokens it finds cached, at most all but one.
    cached: u64,
    /// Its forecast TTFT, for the metric.
    gate_ttft_s: Option<f64>,
    /// See [`Turn::audit`].
    audit: Option<Box<TurnAudit>>,
}

impl State {
    /// The router took the head out of the queue to admit it. Returns whether anything other
    /// waiting turns depend on changed.
    pub fn dispatched(&mut self, request_id: &str, now: Instant) -> bool {
        let Some(turn) = self.turns.get(request_id) else {
            return false;
        };
        // A turn sent again after a worker failure comes through the queue twice: the same turn,
        // still in flight.
        let again = turn.dispatched_at.is_some();
        self.decode.admit(request_id, &turn.tier, &turn.class);
        let session = turn.session.clone();
        let isl = turn.isl;
        // The time it waited in the router queue after the gate let it go.
        let router_s = turn
            .go_at
            .get()
            .map(|go| now.saturating_duration_since(go).as_secs_f64());
        let turn_passed_at = turn.passed_at.get();
        let Some(s) = self.table.get(&session) else {
            return false;
        };
        let had_no_seat = !s.is_seated();
        let own_seat = had_no_seat && s.is_top();
        let wait_start = s.queued_since;
        // A subagent on its parent goes on the group's seat: when its root has none, this turn
        // seats the root (the gate judged the root's place), and the subagent rides it.
        let root = s
            .on_parent()
            .then(|| self.table.root_of(s))
            .filter(|r| !r.is_seated())
            .map(|r| r.id.clone());
        let price = self.price_at_dispatch(s, isl, now);
        let let_in_at = self.let_in(&session, turn_passed_at.unwrap_or(now));
        let mut changed = false;
        for id in root.iter().chain(own_seat.then_some(&session)) {
            let kept = self.table.get(id).is_some_and(|s| s.ended_seat.is_some());
            if let Some(waited) = self.take_seat(id, now) {
                changed = true;
                let why = if kept {
                    self.stats.borrow_mut().c.family_seats_kept += 1;
                    "family"
                } else if self.fit_go.borrow_mut().remove(id) {
                    self.stats.borrow_mut().c.fit_at_limit += 1;
                    "fit_at_limit"
                } else {
                    "admit"
                };
                tracing::debug!(target: "session_scheduler", session = crate::classify::session_id(id), "seated");
                self.seat_event_at_dispatch(id, now, why, waited, router_s);
            }
        }
        let rider = self
            .table
            .get(&session)
            .is_some_and(|s| s.on_parent() && !s.is_seated());
        self.table.update(&session, |s| {
            if !s.is_seated() {
                s.state = SeatState::Seated;
                s.idle_ended = false;
                s.seat_taken = None;
                s.seated_at = Some(now);
                s.queued_since = None;
                s.stops_since_seat = 0;
                s.resumed = false;
            }
            s.kv_blocked_since = None;
            s.gate_passed = None;
            if !again {
                s.waiting_turns = s.waiting_turns.saturating_sub(1);
                s.in_flight += 1;
            }
        });
        if rider {
            changed = true;
            self.forget_waiter(&session);
            let waited = wait_start.map_or(0.0, |b| now.saturating_duration_since(b).as_secs_f64());
            self.seat_event_at_dispatch(&session, now, "parent", waited, router_s);
        }
        let now_s = self.secs(now);
        if let Some(f) = self.forecast.as_mut() {
            f.queue.dispatch(request_id, isl, price.cached, now_s);
        }
        if let Some(t) = self.turns.get_mut(request_id) {
            t.dispatched_at = Some(now);
            t.let_in_at = let_in_at;
            t.gate_ttft_s = price.gate_ttft_s;
            t.audit = price.audit;
            if had_no_seat {
                // Its seat starts its clock for the protect tier's seated lateness.
                let first_s = nanos_since(self.epoch, t.first_offer) as f64 / 1e9;
                self.steering
                    .seated_offer(&t.tier, &t.class, &t.session, first_s, now_s);
            }
        }
        changed
    }

    /// What the forecast says of a turn of `s` with a prompt of `isl` tokens as it is sent.
    fn price_at_dispatch(&self, s: &Session, isl: u64, now: Instant) -> DispatchPrice {
        let cached = s.pending_cached.min(isl.saturating_sub(1));
        // Reported only (the TTFT forecast metric): a pure read, so it moves no later forecast.
        let gate_ttft_s = self.forecast.as_ref().map(|f| {
            f.queue
                .peek_ttft_s(self.secs(now), (isl - cached).max(1), cached)
        });
        let audit = match &self.forecast {
            Some(f) if self.log.wants_forecast() => {
                let now_s = self.secs(now);
                let batch: u64 = self.table.tier_loads().values().map(|l| l.in_flight).sum();
                let snap = self.pool.snapshot();
                let workers = u64::from(snap.decode_workers.max(1));
                let batch_pw = (batch + 1).div_ceil(workers);
                let ctx = s.turn_tokens();
                let new = (isl - cached).max(1);
                Some(Box::new(TurnAudit {
                    backlog: self.min_backlog(),
                    cached,
                    batch_pw,
                    ctx,
                    own_fit: f.fitted.prefill_s(new, cached),
                    step_fit: f.fitted.decode_s(batch_pw, ctx),
                    engine_batch: snap.decode_batch.map(u64::from),
                    bl_queue: self.min_engine_backlog(),
                    ttft_qm: f.queue.ttft_s(now_s, new, cached),
                    qm_n: f.queue.modelled(),
                }))
            }
            _ => None,
        };
        DispatchPrice {
            cached,
            gate_ttft_s,
            audit,
        }
    }

    /// The family of `id` is let in at `at`, unless it already was. Returns when it was.
    pub(super) fn let_in(&mut self, id: &str, at: Instant) -> Option<Instant> {
        let root = self.family_root(id)?;
        self.table.note_let_in(&root, at)
    }

    /// When the family of `id` was let in, if it was.
    pub(super) fn let_in_at(&self, id: &str) -> Option<Instant> {
        let s = self.table.get(id)?;
        self.table.root_of(s).let_in_at
    }

    /// Count a seating (fire counters), before the table seats `s`: under its tier's floor,
    /// a retry keeping its place, and the earlier waiters of its tenant and class it passed
    /// (away) or went ahead of by HBM residency. Looks at most [`PASS_LOOKBACK`]
    /// waiters each way.
    pub(super) fn count_seating(&self, s: &Session) {
        let mut stats = self.stats.borrow_mut();
        stats.forget(&s.id);
        let c = &mut stats.c;
        c.seated += 1;
        c.retry_kept_place += u64::from(s.retried);
        c.served_later += u64::from(s.served_s > 0.0);
        let floor = self
            .config
            .tier(&s.tier)
            .map_or(0, |t| u64::from(t.floor_seats));
        if self.table.tier_load(&s.tier).seats < floor {
            c.seated_under_floor += 1;
        }
        let (Some(key), Some(lobby)) = (
            self.table.lobby_key(&s.id),
            self.table.lobby().get(&s.tenant),
        ) else {
            return;
        };
        let same = |k: &crate::session::LobbyKey| {
            self.table
                .get(&k.session)
                .filter(|o| o.class == s.class && o.id != s.id)
        };
        let mut away = false;
        for o in lobby
            .range(..key.clone())
            .rev()
            .take(PASS_LOOKBACK)
            .filter_map(same)
        {
            away |= o.away;
        }
        c.passed_away += u64::from(away);
        if s.hbm_resident {
            let mine = s.order_at();
            let ahead = lobby
                .range(key.clone()..)
                .skip(1)
                .take(PASS_LOOKBACK)
                .take_while(|k| {
                    k.order_at.saturating_duration_since(key.order_at)
                        <= crate::session::HBM_PREFERENCE
                })
                .filter_map(same)
                .any(|o| o.order_at() < mine);
            c.hbm_ahead += u64::from(ahead);
        }
    }

    /// The prefill leg finished (`PrefillDone`). Feeds the queue model and the forecast
    /// audit; without forward passes, calibrates the prefill from `Sent` to this event in
    /// disaggregated serving. Reprices the turn in both meters at the prefix the
    /// engine reported reusing, so they count the prefill it did, not the classify-time estimate.
    pub fn prefill_done(&mut self, request_id: &str, engine_cached: Option<usize>, at: Instant) {
        let at_s = self.secs(at);
        if let Some(f) = self.forecast.as_mut() {
            f.queue.prefill_done(request_id, at_s);
        }
        if let Some(t) = self.turns.get_mut(request_id) {
            t.prefill_done_at = Some(at);
        }
        let (Some(f), Some(c)) = (&self.forecast, engine_cached) else {
            return;
        };
        let Some(t) = self.turns.get(request_id) else {
            return;
        };
        let cached = (c as u64).min(t.isl.saturating_sub(1));
        let cost = f.fitted.prefill_s(t.isl - cached, cached);
        let (class_id, tier_id) = t.meter_ids;
        if let Some(id) = class_id {
            self.meter.reprice(id, cost);
        }
        if let Some(id) = tier_id {
            self.tier_meter.reprice(id, cost);
        }
    }

    /// The turn went to `worker`: price its prefill for the rate rule's meter, at that worker's
    /// cached prefix.
    pub fn sent(&mut self, request_id: &str, worker: WorkerWithDpRank, now: Instant) {
        let now_s = self.secs(now);
        let pool_rate = self
            .config
            .admission
            .checks
            .kv_aware
            .shared_pool
            .map_or(0.0, |sp| sp.load_tokens_per_s);
        let Some(t) = self.turns.get_mut(request_id) else {
            return;
        };
        t.worker = Some(worker);
        t.sent_at = Some(now);
        let cached = placed_cached(t.isl, &t.cached, worker);
        // The shared pool's part is a load.
        let load_s = pool_load_s(&t.pooled, worker, pool_rate);
        let (isl, class, tier) = (t.isl, t.class.clone(), t.tier.clone());
        if let Some(f) = self.forecast.as_mut() {
            // The best prefix over workers (the KV pool loads what another worker computed);
            // the placed worker's lower-tier part is a KV load before it computes.
            let best = t.cached.iter().map(|(_, c)| *c).max().unwrap_or(0);
            let lower = t
                .cached_lower
                .iter()
                .find(|(w, _)| *w == worker)
                .map_or(0, |(_, c)| *c);
            f.queue.sent(request_id, worker, isl, best, lower, now_s);
        }
        if t.priced {
            return;
        }
        t.priced = true;
        if let Some(f) = &self.forecast {
            let cost = f.fitted.prefill_s(isl - cached, cached) + load_s;
            let rank = self.config.class_rank(&class);
            let class_id = self.meter.add(now_s, rank, cost);
            let tier_id = self
                .tier_meter
                .add(now_s, self.config.shed_rank(&tier), cost);
            t.meter_ids = (class_id, tier_id);
            self.log_price(request_id, worker, now_s, cached, cost);
        }
    }

    /// One price line for `request_id` placed on `worker`.
    fn log_price(
        &self,
        request_id: &str,
        worker: WorkerWithDpRank,
        now_s: f64,
        cached: u64,
        cost: f64,
    ) {
        if !self.log.wants_price() {
            return;
        }
        let Some(t) = self.turns.get(request_id) else {
            return;
        };
        let rank = self.config.class_rank(&t.class);
        let pool = self.backlog.len().max(1) as f64 * RATE_WINDOW_S;
        let lower = t
            .cached_lower
            .iter()
            .find(|(w, _)| *w == worker)
            .map_or(0, |(_, c)| *c)
            .min(cached);
        let pooled = t
            .pooled
            .iter()
            .find(|(w, _)| *w == worker)
            .map(|(_, n)| *n)
            .filter(|n| *n > 0);
        let pool_rate = self
            .config
            .admission
            .checks
            .kv_aware
            .shared_pool
            .map_or(0.0, |sp| sp.load_tokens_per_s);
        self.log.price(PriceLine {
            t: now_s,
            request: request_id,
            session: &t.session,
            tier: &t.tier,
            class: &t.class,
            isl: t.isl,
            cached,
            cached_lower: lower,
            best_cached: t.cached.iter().map(|(_, c)| *c).max().unwrap_or(0),
            placed_seen: t.cached.iter().any(|(w, _)| *w == worker),
            priced_s: cost,
            rho_class: self.meter.used_s(rank) / pool,
            pool: pooled,
            pool_s: pooled.map(|_| pool_load_s(&t.pooled, worker, pool_rate)),
        });
    }

    /// The first token came back.
    pub fn responding(&mut self, request_id: &str, now: Instant) {
        let now_s = self.secs(now);
        let Some(t) = self.turns.get_mut(request_id) else {
            return;
        };
        if t.first_token_at.is_some() {
            return;
        }
        t.first_token_at = Some(now);
        if let (Some(gate), Some(dispatched)) = (t.gate_ttft_s, t.dispatched_at) {
            self.telemetry.forecast(
                &t.tier,
                &t.class,
                gate,
                now.saturating_duration_since(dispatched).as_secs_f64(),
            );
        }
        if let Some(f) = self.forecast.as_mut() {
            f.queue.responding(request_id, now_s);
        }
        let Some(t) = self.turns.get_mut(request_id) else {
            return;
        };
        let (session, first) = (t.session.clone(), t.first_offer);
        let first_s = self.secs(first);
        self.steering.first_token(&session, first_s, now_s);
    }

    /// Judge a served turn against its class's service level.
    fn judge(&self, t: &Turn, now: Instant, output_tokens: u64) -> Judged {
        let Some(level) = self.config.service_level(&t.class) else {
            return Judged {
                offered: true,
                admitted: true,
                from_first_offer: true,
                itl_ok: true,
            };
        };
        let first_token = t.first_token_at.unwrap_or(now);
        let itl_ok = match (level.itl_s(), output_tokens) {
            (Some(itl), n) if n > 1 => {
                let decode_s = now.saturating_duration_since(first_token).as_secs_f64();
                decode_s / (n - 1) as f64 <= itl
            }
            _ => true,
        };
        let ttft_ok = |from: Instant| {
            level
                .ttft()
                .is_none_or(|ttft| first_token.saturating_duration_since(from) <= ttft)
        };
        Judged {
            offered: itl_ok && ttft_ok(t.offered_at),
            admitted: itl_ok && ttft_ok(t.admitted_from(t.let_in_at)),
            from_first_offer: itl_ok && ttft_ok(t.first_offer),
            itl_ok,
        }
    }

    /// A turn finished. Returns its outcome.
    pub fn completed(
        &mut self,
        request_id: &str,
        context_tokens: Option<usize>,
        now: Instant,
    ) -> Option<Outcome> {
        let t = self.turns.remove(request_id)?;
        if let Some(f) = self.forecast.as_mut() {
            f.queue.forget(request_id);
        }
        let ctx = context_tokens
            .map(|c| c as u64)
            .unwrap_or_else(|| t.progress.context_tokens() as u64);
        let output_tokens = ctx.saturating_sub(t.isl);
        let now_s = self.secs(now);
        self.note_decode_time(&t, now);
        if let Some(a) = &t.audit {
            self.audit_turn(request_id, &t, a, now, output_tokens);
        }
        let judged = self.judge(&t, now, output_tokens);
        // A later turn of its session (one was served before): its wait from first offer to
        // dispatch is a wait between turns.
        let wait_between_s = t.dispatched_at.filter(|_| {
            self.table
                .get(&t.session)
                .is_some_and(|s| s.turns_served > 0)
        });
        let wait_between_s =
            wait_between_s.map(|d| d.saturating_duration_since(t.offered_at).as_secs_f64());
        let first_s = self.secs(t.first_offer);
        self.steering.finished(&t.session, first_s, judged.itl_ok);
        self.end_request(&t, ctx, now);
        let first_token = t.first_token_at.unwrap_or(now);
        let itl_s = (output_tokens > 1).then(|| {
            now.saturating_duration_since(first_token).as_secs_f64() / (output_tokens - 1) as f64
        });
        let outcome = Outcome {
            first_offer_ns: nanos_since(self.epoch, t.offered_at),
            ttft_s: Some(
                first_token
                    .saturating_duration_since(t.offered_at)
                    .as_secs_f64(),
            ),
            itl_s,
            unit: t.unit,
            session: t.session,
            tier: t.tier,
            class: t.class,
            at_s: now_s,
            served: true,
            offered_on_time: judged.offered,
            admitted_on_time: Some(judged.admitted),
            output_tokens,
            sessionless: t.sessionless,
            wait_between_s,
        };
        self.settle(&outcome, judged.from_first_offer, false);
        Some(outcome)
    }

    /// The mean time a turn holds its decode slot. The wait for a slot is priced by it.
    fn note_decode_time(&mut self, t: &Turn, now: Instant) {
        if let Some(first) = t.first_token_at {
            let d = now.saturating_duration_since(first).as_secs_f64();
            self.decode_turn_s = if self.decode_turn_s > 0.0 {
                0.98 * self.decode_turn_s + 0.02 * d
            } else {
                d
            };
        }
    }

    /// Close a finished request on its session and family: what it books from now on, the
    /// service it had, whether the family is at a stopping point, and the session's end.
    fn end_request(&mut self, t: &Turn, ctx: u64, now: Instant) {
        // Is the gap after this request a stopping point, and by which rule?
        let hinted = self.table.get(&t.session).and_then(|s| {
            if s.sends_stop_hint {
                (t.hints.stopping_point == Some(true)).then_some(StopBy::Hint)
            } else {
                t.hints
                    .next_think_s
                    .is_some_and(|v| v >= fairness::STOP_MIN_GAP_S)
                    .then_some(StopBy::Gap)
            }
        });
        // The family's attained service (least-served first): the turn's engine time. Added before
        // this request can end the root, so a promoted heir inherits it.
        if let Some(d) = t.dispatched_at
            && let Some(root) = self
                .table
                .get(&t.session)
                .map(|s| self.table.root_of(s).id.clone())
        {
            let served = now.saturating_duration_since(d).as_secs_f64();
            self.table.update(&root, |r| r.served_s += served);
        }
        let mut ended = false;
        let end = t.sessionless || t.session_final;
        self.table.update(&t.session, |s| {
            s.in_flight = s.in_flight.saturating_sub(1);
            s.context_tokens = ctx.max(s.context_tokens);
            s.pending_isl = 0;
            s.pending_cached = 0;
            s.turns_served += 1;
            s.last_request_end = Some(now);
            if end && !s.has_open_turn() {
                s.ended_seat = (s.is_seated() && s.is_top()).then_some(EndedSeat {
                    ended: now,
                    seated_at: s.seated_at,
                    stops_since_seat: s.stops_since_seat,
                });
                s.state = SeatState::Ended;
                ended = true;
            }
        });
        self.family_request_ended(&t.session, hinted, now);
        if ended {
            if !t.sessionless {
                self.stats.borrow_mut().c.session_final_ends += 1;
            }
            self.seat_event(&t.session, now, "unseat", "session_final", None);
        }
        self.log_promotions(now);
    }

    /// A judged turn into the metrics. (Steering reads the turns themselves, by arrival.)
    /// `on_time`: from its first offer as the scheduling rules read it. `room`: a refused turn's
    /// KV fitted.
    fn settle(&mut self, o: &Outcome, on_time: bool, room: bool) {
        let promised = self.config.target(&o.tier, &o.class).is_some();
        if promised {
            self.note_returning_turn(o, on_time);
        }
        let r = self.metrics.record(o, promised);
        if o.served {
            self.telemetry.served(o, r, promised);
        } else {
            self.telemetry.refused(o, r, WAIT_LIMIT, room);
        }
    }

    /// A turn aborted. `refused` when the host ended it at its queue deadline
    /// (`AbortReason::QueueDeadline`): before dispatch that is a refusal at its wait limit and
    /// returns that outcome (a miss in the offered views). Otherwise nothing is judged.
    pub fn aborted(&mut self, request_id: &str, refused: bool, now: Instant) -> Option<Outcome> {
        let t = self.turns.remove(request_id)?;
        if let Some(f) = self.forecast.as_mut() {
            f.queue.forget(request_id);
        }
        if t.dispatched_at.is_some() {
            self.cut_off(&t, now);
            return None;
        }
        self.turn_left(&t.session);
        if refused {
            return Some(self.expired(t, now));
        }
        self.cancelled(&t, now);
        None
    }

    /// A turn ended early after it was sent: a client that left, a worker lost, or a turn whose
    /// finish never arrived.
    pub(super) fn cut_off(&mut self, t: &Turn, now: Instant) {
        let mut ended = false;
        self.table.update(&t.session, |s| {
            s.in_flight = s.in_flight.saturating_sub(1);
            s.pending_isl = 0;
            s.pending_cached = 0;
            // The idle clock starts here, as after a finished turn. A family whose first
            // turn was cut off would otherwise have none, and could never give up its seat.
            s.last_request_end = Some(now);
            // A one-request session ends with its request.
            if t.sessionless && s.in_flight == 0 && s.state != SeatState::Ended {
                s.state = SeatState::Ended;
                ended = true;
            }
        });
        if ended {
            self.seat_event(&t.session, now, "unseat", "session_final", None);
        }
        if let Some(root) = self.family_root(&t.session)
            && !self.family_open(&root)
        {
            self.table.update(&root, |r| r.family_last_end = Some(now));
        }
    }

    /// The client gave up a turn that was still waiting.
    fn cancelled(&mut self, t: &Turn, now: Instant) {
        // Cancelled while waiting: with no other turn waiting, the session leaves the lobby and
        // holds no place; a later turn starts a new wait.
        let left = self.table.update(&t.session, |s| {
            let leaves = s.is_waiting() && s.waiting_turns == 0;
            if leaves {
                s.state = SeatState::Ended;
                s.away = false;
                s.resumed = false;
                s.kv_blocked_since = None;
                s.gate_passed = None;
            }
            leaves
        });
        if left == Some(true) {
            self.forget_waiter(&t.session);
            self.seat_event(&t.session, now, "leave", "cancel", None);
        }
        self.park_requestless(&t.session, now);
        self.log_promotions(now);
    }

    /// A turn refused at its wait limit.
    fn expired(&mut self, t: Turn, now: Instant) -> Outcome {
        if self.log.is_on()
            && let Some(s) = self.table.get(&t.session)
        {
            self.log.verdict(Verdict {
                t: self.secs(now),
                session: &s.id,
                tenant: &s.tenant,
                tier: &s.tier,
                class: &s.class,
                parent: s.parent.as_deref(),
                family: &self.table.root_of(s).id,
                verdict: "expire",
                detail: format!(
                    "waited_s={:.1}",
                    now.saturating_duration_since(t.ingress).as_secs_f64()
                ),
                kv: self.kv_picture(),
                ahead: None,
                yield_scale: None,
                hot_terms: None,
            });
        }
        self.stats.borrow_mut().c.expired += 1;
        let let_in = self.let_in_at(&t.session).is_some();
        let room = self
            .table
            .get(&t.session)
            .is_some_and(|s| self.seat_inputs(now).has_room(s.turn_tokens()));
        self.forget_waiter(&t.session);
        if self.on_refused(&t) {
            self.seat_event(&t.session, now, "leave", "expire", None);
        }
        self.park_requestless(&t.session, now);
        self.log_promotions(now);
        let outcome = Outcome {
            first_offer_ns: nanos_since(self.epoch, t.offered_at),
            unit: t.unit,
            session: t.session,
            tier: t.tier,
            class: t.class,
            ttft_s: None,
            itl_s: None,
            at_s: self.secs(now),
            served: false,
            offered_on_time: false,
            admitted_on_time: let_in.then_some(false),
            output_tokens: 0,
            sessionless: t.sessionless,
            wait_between_s: None,
        };
        self.settle(&outcome, false, room);
        outcome
    }

    /// A waiting session's turn was refused at its wait limit. The session stays in the lobby,
    /// away: it keeps its place (the start of its wait) and the refused turn's first offer for
    /// its client's retry. A sessionless request's session leaves the lobby.
    /// Returns whether the session left the lobby.
    fn on_refused(&mut self, t: &Turn) -> bool {
        self.table
            .update(&t.session, |s| {
                let mut left = false;
                if s.is_waiting() {
                    // A retry of a sessionless request comes as a new one-request session,
                    // so its session has no place to keep.
                    if !t.sessionless {
                        s.away = true;
                        s.refused_turn_offer = Some(classify::RefusedTurn {
                            first_offer: t.first_offer,
                            attempt: t.ingress,
                            turn_id: t.turn_id.clone(),
                        });
                    } else {
                        s.state = SeatState::Ended;
                        left = true;
                    }
                }
                s.kv_blocked_since = None;
                s.gate_passed = None;
                left
            })
            .unwrap_or(false)
    }

    /// A waiter left the lobby: drop its last verdict and any pending fit-at-limit go.
    pub(super) fn forget_waiter(&self, id: &str) {
        self.stats.borrow_mut().forget(id);
        self.fit_go.borrow_mut().remove(id);
    }
}
