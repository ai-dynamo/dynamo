// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What the scheduler tells the outside: the stats line, seat and family events, live metrics, and the KV checks.

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::Ordering;

use tokio::time::Instant;

use super::{NO_DRAM_GRACE_S, NO_DRAM_LOG_EVERY_S, State, nanos_since};
use crate::admission::RATE_WINDOW_S;
use crate::decision_log::{ParkedLine, ProtectLine, SeatEvent, SeatsLine, TierSeats, YieldLine};
use crate::fairness::{RotateWhy, StopBy};
use crate::metrics::{KvDrift, RefusedFamily, Report, Unfinished};
use crate::session::SeatState;
use crate::telemetry::{ClassLoad, HOT, LoadState, Refused, SET_ASIDE, SHARED, TOTAL, TierState};

/// How far the engines' reported KV use and the TOTAL booking may differ, as a share of the
/// pool's KV, before the drift check warns.
const DRIFT_ALARM: f64 = 0.20;

impl State {
    /// The fire counters now (with the decode picker's).
    pub fn stats(&self) -> crate::stats::Counters {
        let mut c = self.stats.borrow().c.clone();
        if let Some(d) = &self.decode_counts {
            c.decode_picks = d.picks.load(Ordering::Relaxed);
            c.decode_groups_moved = d.moved.load(Ordering::Relaxed);
            c.decode_groups_overflow = d.overflow.load(Ordering::Relaxed);
            c.decode_groups_over_cap = d.over_cap.load(Ordering::Relaxed);
            c.decode_groups_filler = d.filler.load(Ordering::Relaxed);
            c.decode_groups_need = d.need.load(Ordering::Relaxed);
        }
        c
    }

    /// Every knob with its fire count.
    pub fn knobs(&self) -> Vec<crate::stats::Knob> {
        self.stats.borrow().knobs(&self.config)
    }

    /// The stats line: a `session_scheduler::stats` log line listing every configured
    /// knob and its count (and the unconfigured ones that fired), and a
    /// `scheduler.stats.jsonl` line when the decision logs are on.
    pub(super) fn emit_stats(&self, at_s: f64, last: bool) {
        let knobs = self.knobs();
        let counters = self.stats();
        let fired: Vec<String> = knobs
            .iter()
            .filter(|k| k.configured || k.fired > 0)
            .map(|k| {
                let off = if k.configured { "" } else { " (off)" };
                format!("{}={}{off}", k.knob, k.fired)
            })
            .collect();
        let zero: Vec<&str> = knobs
            .iter()
            .filter(|k| k.configured && k.fired == 0)
            .map(|k| k.knob)
            .collect();
        tracing::info!(
            target: "session_scheduler::stats",
            "t={at_s:.0} final={last} fired: {} | zero: {} | sessionless={} pair_changes={} \
             unknown_tiers={}",
            fired.join(", "),
            if zero.is_empty() { "-".to_owned() } else { zero.join(", ") },
            counters.sessionless,
            counters.pair_changes,
            counters.unknown_tiers,
        );
        self.log.stats(at_s, last, &knobs, &counters);
    }

    /// A seat event, when the seat log is on.
    pub(super) fn seat_event(
        &self,
        id: &str,
        now: Instant,
        event: &'static str,
        why: &'static str,
        waited_s: Option<f64>,
    ) {
        self.seat_event_stop(id, now, event, why, waited_s, None);
    }

    /// A seat taken at dispatch ([`Self::seat_event`], event `seat`), with the time the turn
    /// waited in the router queue after the gate first let it go (`router_s`).
    pub(super) fn seat_event_at_dispatch(
        &self,
        id: &str,
        now: Instant,
        why: &'static str,
        waited_s: f64,
        router_s: Option<f64>,
    ) {
        self.seat_event_full(id, now, "seat", why, Some(waited_s), None, router_s, None);
    }

    /// [`Self::seat_event`], naming the stopping-point rule a rotation's unseat came at.
    fn seat_event_stop(
        &self,
        id: &str,
        now: Instant,
        event: &'static str,
        why: &'static str,
        waited_s: Option<f64>,
        stop_by: Option<StopBy>,
    ) {
        self.seat_event_full(id, now, event, why, waited_s, stop_by, None, None);
    }

    /// A rotation's unseat ([`Self::seat_event_stop`], event `unseat`, `why` the rotation's
    /// seat event), naming the rotation's reason (`rotate`, [`RotateWhy::name`]).
    pub(super) fn seat_event_rotate(
        &self,
        id: &str,
        now: Instant,
        why: &'static str,
        stop_by: Option<StopBy>,
        rotate: RotateWhy,
    ) {
        self.seat_event_full(id, now, "unseat", why, None, stop_by, None, Some(rotate));
    }

    #[allow(clippy::too_many_arguments)]
    fn seat_event_full(
        &self,
        id: &str,
        now: Instant,
        event: &'static str,
        why: &'static str,
        waited_s: Option<f64>,
        stop_by: Option<StopBy>,
        router_s: Option<f64>,
        rotate: Option<RotateWhy>,
    ) {
        let Some(s) = self.table.get(id) else {
            return;
        };
        self.telemetry.seat_event(&s.tier, event, why);
        if !self.log.wants_seat() {
            return;
        }
        let unseat = event == "unseat";
        self.log.seat(SeatEvent {
            t: self.secs(now),
            session: &s.id,
            family: &self.table.root_of(s).id,
            from: None,
            tenant: &s.tenant,
            tier: &s.tier,
            class: &s.class,
            event,
            why,
            waited_s,
            seated_s: unseat
                .then(|| {
                    s.seated_at
                        .map(|a| now.saturating_duration_since(a).as_secs_f64())
                })
                .flatten(),
            turns: unseat.then_some(u64::from(s.turns_served)),
            seats: self.table.tier_load(&s.tier).seats,
            sessionless: s.sessionless,
            stop_by: stop_by.map(StopBy::name),
            router_s: router_s.filter(|r| *r > 0.0),
            let_in_t: (event == "seat")
                .then(|| self.table.root_of(s).let_in_at)
                .flatten()
                .map(|at| self.secs(at)),
            rotate: rotate.map(RotateWhy::name),
        });
    }

    /// A family event (seat log, event `family`): `why` is `orphan` (session `id` heads a new
    /// family keyed by its absent parent `from`), `adopt` (head `id` joined its parent `from`,
    /// which arrived) or `promote` (member `id` became root when root `from` left play).
    pub(super) fn family_event(&self, id: &str, now: Instant, why: &'static str, from: &str) {
        {
            let c = &mut self.stats.borrow_mut().c;
            match why {
                "orphan" => c.family_orphans += 1,
                "adopt" => c.family_adoptions += 1,
                _ => c.family_promotions += 1,
            }
        }
        if !self.log.wants_seat() {
            return;
        }
        let Some(s) = self.table.get(id) else {
            return;
        };
        self.log.seat(SeatEvent {
            t: self.secs(now),
            session: &s.id,
            family: &self.table.root_of(s).id,
            from: Some(from),
            tenant: &s.tenant,
            tier: &s.tier,
            class: &s.class,
            event: "family",
            why,
            waited_s: None,
            seated_s: None,
            turns: None,
            seats: self.table.tier_load(&s.tier).seats,
            sessionless: s.sessionless,
            stop_by: None,
            router_s: None,
            let_in_t: None,
            rotate: None,
        });
    }

    /// The report now: four views, throughput and goodput per (tier, class), and the latest
    /// drift check.
    pub fn report(&self, now: Instant) -> Report {
        let table = &self.table;
        let mut report = self.metrics.report(
            &self.config,
            self.secs(now),
            &|tier| table.tier_load(tier).seats,
            &self.unfinished(now),
        );
        report.kv_drift = self.kv_drift;
        report.kv_no_dram = self.kv_no_dram_logged_s.is_some();
        report.turn_table_usage = Some(self.turn_table_usage());
        report
    }

    /// The turns with no first token yet, and whether each is past its TTFT target.
    fn unfinished(&self, now: Instant) -> Vec<Unfinished> {
        let waiting = self.turns.values().filter(|t| t.first_token_at.is_none());
        waiting
            .map(|t| {
                let ttft = self.config.service_level(&t.class).and_then(|l| l.ttft());
                let late = |from: Instant| {
                    ttft.is_some_and(|ttft| now.saturating_duration_since(from) > ttft)
                };
                let let_in = t.let_in_at.or_else(|| self.let_in_at(&t.session));
                Unfinished {
                    session: t.session.clone(),
                    first_offer_ns: nanos_since(self.epoch, t.offered_at),
                    unit: t.unit.clone(),
                    tier: t.tier.clone(),
                    class: t.class.clone(),
                    offered_late: late(t.offered_at),
                    admitted_late: let_in.is_some() && late(t.admitted_from(let_in)),
                    sessionless: t.sessionless,
                }
            })
            .collect()
    }

    /// Seats book TOTAL = HBM + DRAM. A TOTAL
    /// pool with HBM but no DRAM (no worker registered a host tier: a vLLM worker whose KVCR
    /// tier is served by the Guard memory service publishes none, `kv_hints.py`) books seats
    /// on HBM alone, a hidden seat cap. Booking goes on (HBM alone only ever seats fewer), but
    /// it is an error once it has lasted [`NO_DRAM_GRACE_S`] (workers register HBM and DRAM
    /// separately, so a fleet coming up shows HBM alone for a few sweeps): logged at error
    /// level then and every [`NO_DRAM_LOG_EVERY_S`] while it lasts, counted once per episode
    /// (`kv_no_dram_alarms`), and exported as the `kv_no_dram` gauge.
    pub(super) fn check_dram(&mut self, now: Instant) {
        let pool = self.pool.snapshot();
        // With a shared pool, workers' own DRAM is not part of TOTAL.
        let kv = &self.config.admission.checks.kv_aware;
        if kv.shared_pool.is_some() || !pool.total_has_no_dram() {
            self.kv_no_dram_since_s = None;
            if self.kv_no_dram_logged_s.take().is_some() {
                tracing::info!(
                    target: "session_scheduler",
                    t = self.secs(now),
                    dram_tokens = pool.total_dram_tokens,
                    "the seated-context pool reports DRAM again: seats book HBM + DRAM"
                );
            }
            return;
        }
        let now_s = self.secs(now);
        let since = *self.kv_no_dram_since_s.get_or_insert(now_s);
        if now_s - since < NO_DRAM_GRACE_S {
            return;
        }
        let first = self.kv_no_dram_logged_s.is_none();
        if !first
            && self
                .kv_no_dram_logged_s
                .is_some_and(|at| now_s - at < NO_DRAM_LOG_EVERY_S)
        {
            return;
        }
        if first {
            self.stats.borrow_mut().c.kv_no_dram_alarms += 1;
        }
        self.kv_no_dram_logged_s = Some(now_s);
        tracing::error!(
            target: "session_scheduler",
            t = now_s,
            hbm_tokens = pool.total_hbm_tokens,
            since_s = since,
            "seats must book HBM + DRAM, but the seated-context pool (prefill in disagg) reports \
             no DRAM: no worker registered a host tier (cache_owner_capacity_blocks; a vLLM KVCR \
             tier behind the Guard memory service publishes none). Seats are booked on HBM \
             alone, which caps them far below the pool. Fix the workers' host tier registration"
        );
    }

    /// Drift check: booking stays on the plugin's own projection; this
    /// only compares it with the KV the engines report in use (HBM plus DRAM), as a share of
    /// the pool's KV. Past [`DRIFT_ALARM`] it warns once and counts an alarm; it warns
    /// again only after the drift has come back under 80% of the threshold. Nothing when the
    /// pool reports no use, or with a shared pool: the booking then counts context in that
    /// pool, the engines report only their own KV, and the plugin does not split its booking
    /// between the two.
    pub(super) fn check_drift(&mut self, now: Instant) {
        if self.config.admission.checks.kv_aware.shared_pool.is_some() {
            return;
        }
        let pool = self.pool.snapshot();
        let capacity = pool.total_tokens();
        let measured = pool.used_tokens.map(|used| (used, self.table.booked().1));
        let Some((used, booked)) = measured.filter(|_| capacity > 0) else {
            self.kv_drift = None;
            return;
        };
        let drift = (used as f64 - booked as f64) / capacity as f64;
        let was = self.kv_drift.is_some_and(|d| d.alarm);
        let alarm_on = if was {
            drift.abs() >= DRIFT_ALARM * 0.8
        } else {
            drift.abs() > DRIFT_ALARM
        };
        if alarm_on && !was {
            self.stats.borrow_mut().c.kv_drift_alarms += 1;
            tracing::warn!(
                target: "session_scheduler",
                t = self.secs(now),
                engine_used = used,
                booked,
                capacity,
                drift,
                threshold = DRIFT_ALARM,
                "KV drift: measured KV and the TOTAL booking differ past the threshold"
            );
        } else if was && !alarm_on {
            tracing::info!(
                target: "session_scheduler",
                t = self.secs(now),
                engine_used = used,
                booked,
                drift,
                "KV drift back under the threshold"
            );
        }
        self.kv_drift = Some(KvDrift {
            engine_used: used,
            booked,
            drift,
            alarm: alarm_on,
        });
    }

    /// The live metrics' periodic part: the fire counters' growth each sweep, and the state
    /// gauges every [`crate::telemetry::STATE_EVERY_S`].
    pub(super) fn export_telemetry(&mut self, now: Instant, now_s: f64) {
        self.telemetry.counters(&self.stats.get_mut().c);
        if !self.telemetry.state_due(now_s) {
            return;
        }
        let mut by: BTreeMap<String, TierState> = BTreeMap::new();
        let refused = self.refused_now(now);
        for f in &refused {
            let e = by.entry(f.tier.to_owned()).or_default();
            e.refused.add(now.saturating_duration_since(f.since));
        }
        let refused: HashSet<&str> = refused.iter().map(|f| f.unit).collect();
        for s in self.table.iter() {
            let booked = self.table.total_of(s);
            let e = by.entry(s.tier.clone()).or_default();
            match s.state {
                SeatState::Seated => e.booked_seated += booked,
                SeatState::Paused | SeatState::Lobby | SeatState::Ended => {}
            }
            if !s.is_top() {
                continue;
            }
            match s.state {
                SeatState::Seated => e.seated += 1,
                // Its user is refused at the door and retries: not resting.
                SeatState::Paused if refused.contains(s.id.as_str()) => {}
                SeatState::Paused => e.parked += 1,
                SeatState::Lobby => {
                    e.waiting += 1;
                    let waited = now.saturating_duration_since(s.order_at()).as_secs_f64();
                    e.oldest_wait_s = e.oldest_wait_s.max(waited);
                    if waited >= self.config.wait_limit(&s.tier).as_secs_f64() {
                        e.starved += 1;
                    }
                }
                SeatState::Ended => {}
            }
        }
        for (tier, held) in self.stats.get_mut().held_now() {
            by.entry(tier).or_default().held = held;
        }
        self.telemetry.state(now_s, &by);
        let mut unfinished: BTreeMap<(String, String), [u64; 2]> = BTreeMap::new();
        for t in self.unfinished(now) {
            let e = unfinished.entry((t.tier, t.class)).or_default();
            e[usize::from(t.offered_late)] += 1;
        }
        if let Some(x) = &self.rotation_export {
            let waited = self.returners_waiting(now);
            for tier in self.config.admission.rotation_admission.tiers.keys() {
                let longest_s = waited.get(tier).copied().unwrap_or(0.0);
                x.returning_longest
                    .with_label_values(&[tier])
                    .set(longest_s);
            }
        }
        let held_turns = self.held_turns();
        let inputs = self.seat_inputs(now);
        let (kv_hot, kv_total) = inputs.caps();
        let classes = self.config.service_levels.keys();
        let by_class = classes
            .map(|c| {
                let load = ClassLoad {
                    prefill_use: inputs.prefill_use(c),
                    decode_limit: inputs.decode_limit(c),
                    slot_wait_s: inputs.decode_slot_wait_s(c),
                };
                (c.clone(), load)
            })
            .collect();
        let limits = self.worker_limits.as_ref();
        let mut decode_turns: BTreeMap<(String, &'static str), u64> = BTreeMap::new();
        for (worker, tiers) in self.pool.decode_turns_by_tier() {
            let open = limits.and_then(|l| l.get(worker)).is_some_and(|l| l.open);
            let state = if open { SET_ASIDE } else { SHARED };
            for (tier, n) in tiers {
                *decode_turns.entry((tier, state)).or_default() += n;
            }
        }
        let shared_pool = self.config.admission.checks.kv_aware.shared_pool;
        self.telemetry.load(&LoadState {
            unfinished,
            held_turns,
            kv_budget: [(HOT, kv_hot), (TOTAL, kv_total)],
            kv_pool: shared_pool.map(|p| p.capacity_tokens),
            decode_turns,
            by_class,
        });
    }

    /// Turns of families with a seat that the gate holds now, by (tier, class, reason).
    pub(crate) fn held_turns(&self) -> BTreeMap<(String, String, &'static str), u64> {
        let mut held = BTreeMap::new();
        for t in self.turns.values().filter(|t| t.dispatched_at.is_none()) {
            let Some(reason) = t.held_by.get() else {
                continue;
            };
            let root = self.table.get(&t.session).map(|s| self.table.root_of(s));
            if root.is_some_and(|r| r.is_seated() || r.ended_seat.is_some()) {
                *held
                    .entry((t.tier.clone(), t.class.clone(), reason))
                    .or_default() += 1;
            }
        }
        held
    }

    /// The families refused at the door whose clients still retry, but those let in since.
    fn refused_now(&self, now: Instant) -> Vec<RefusedFamily<'_>> {
        let mut refused = self.metrics.refused_families(now);
        refused.retain(|f| {
            let s = self.table.get(f.unit).map(|s| self.table.root_of(s));
            !s.is_some_and(|s| s.is_seated() || s.is_waiting())
        });
        refused
    }

    /// The seats log: per tier seated, waiting and floor seats, with the
    /// prefill pool's busy fraction and backlog.
    pub(super) fn log_seats(&self, now: Instant, now_s: f64) {
        if !self.log.wants_seats() {
            return;
        }
        let config = &self.config;
        let window = RATE_WINDOW_S;
        let pool_s = self.backlog.len().max(1) as f64 * window;
        let loads = self.table.tier_loads();
        let mut tiers = BTreeMap::new();
        for tier in config.admission.tenant_tiers.keys().chain(loads.keys()) {
            if tiers.contains_key(tier) {
                continue;
            }
            let l = self.table.tier_load(tier);
            let floor = config.tier(tier).map_or(0, |t| u64::from(t.floor_seats));
            tiers.insert(
                tier.clone(),
                TierSeats {
                    seated: l.seats,
                    riders: l.riders,
                    waiting: l.waiting,
                    waiting_top: l.waiting_top,
                    in_flight: l.in_flight,
                    floor,
                    hot: l.hot,
                    total: l.total,
                    protect: self.protect.get(tier).map(ProtectLine::of),
                },
            );
        }
        let mut refused: BTreeMap<String, Refused> = BTreeMap::new();
        for f in self.refused_now(now) {
            let e = refused.entry(f.tier.to_owned()).or_default();
            e.add(now.saturating_duration_since(f.since));
        }
        self.log.seats(&SeatsLine {
            t: (now_s * 1000.0).round() / 1000.0,
            prefill_rho: ((self.meter.total_s() / pool_s).max(0.0) * 10_000.0).round() / 10_000.0,
            prefill_backlog_tokens: self.min_backlog(),
            prefill_workers: self.backlog.len(),
            lobby: self.table.lobby_len(),
            total_cap: self.caps_total(),
            tiers,
            parked: self.parked_line(),
            refused,
            rotation: self.rotation.clone(),
            batch_yield: self
                .config
                .admission
                .fairness
                .batch_yield
                .as_ref()
                .map(|_| YieldLine {
                    level: (self.yield_level * 1e4).round() / 1e4,
                    kv: (self.yield_parts.0 * 1e4).round() / 1e4,
                    guard: (self.yield_parts.1 * 1e4).round() / 1e4,
                }),
        });
    }

    /// The parked sessions as the seats line reports them: every session
    /// paused by a rotation or back in the lobby to resume, at its full context (`potential`:
    /// what could come back), and the oversubscription (seated booking + potential) / TOTAL budget.
    fn parked_line(&self) -> ParkedLine {
        let mut p = ParkedLine::default();
        let mut seated = 0u64;
        for s in self.table.iter() {
            if s.is_seated() {
                seated += self.table.total_of(s);
                continue;
            }
            if !(s.state == SeatState::Paused || (s.state == SeatState::Lobby && s.resumed)) {
                continue;
            }
            let full = s.context_tokens.max(s.pending_isl);
            p.n += 1;
            p.potential += full;
        }
        let total = self.caps_total();
        p.seated_total = seated;
        p.oversub = if total > 0 {
            ((seated + p.potential) as f64 / total as f64 * 1000.0).round() / 1000.0
        } else {
            0.0
        };
        p
    }
}
