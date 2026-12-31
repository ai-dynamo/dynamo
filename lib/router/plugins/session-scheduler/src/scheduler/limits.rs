// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The limits stepped at each sweep: decode slots, turns per decode worker, a protected tier's own seat cap, and how far the class without a goal gives way.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use tokio::time::Instant;

use super::{State, Turn};
use crate::admission::RATE_WINDOW_S;
use crate::fairness;
use crate::steering::{SLOW_WINDOW_S, STEP_S};

/// How often the batch-yield level is set.
const YIELD_STEP_S: f64 = 1.0;

/// How far a watched class's burn may go over its budget before it asks the whole batch yield.
const YIELD_BURN_BAND: f64 = 0.5;

/// Time constant of the measured duty (share of seat time with a turn in flight).
const DUTY_TAU_S: f64 = 300.0;

/// What a seat cap's sizing reads from the pool at one step ([`State::cap_view`]).
struct CapView {
    /// The TOTAL budget, tokens.
    total: f64,
    workers: f64,
    /// The HOT budget, tokens.
    hot_tokens: f64,
    /// Prefill workers x the rate rule's window, s.
    prefill_pool: f64,
    /// Prefill use of every class over the window.
    prefill_use: f64,
    /// A prefill queue on every worker.
    queued: bool,
    /// Turns in flight at [`fairness::BUSY_HOT`] of the HOT budget.
    hot_bound: bool,
    /// The tightest promised ITL x `decode_headroom`.
    itl_limit: Option<f64>,
}

impl CapView {
    /// The pool is busy (a cut needs it): prefill use at [`fairness::BUSY_PREFILL_USE`], a prefill
    /// queue on every worker, or the HOT budget nearly full.
    fn busy(&self) -> bool {
        self.prefill_use >= fairness::BUSY_PREFILL_USE || self.queued || self.hot_bound
    }
}

impl State {
    pub fn duty(&self) -> &BTreeMap<String, f64> {
        &self.duty
    }

    /// Share the limit per decode worker with the decode picker; refreshed at each sweep.
    pub fn share_limits(&mut self, limits: crate::worker_limits::SharedLimits) {
        self.shared_limits = Some(limits);
    }

    /// Read each decode rank's limit and turns in flight; count the ranks that went
    /// over. Detection only: nothing here holds or moves a turn.
    pub(super) fn step_decode_limits(&mut self, now: Instant) {
        let ranks = self.pool.decode_ranks();
        let now_s = self.secs(now);
        let out = self.decode_limits.step(now_s, &ranks, &self.log);
        self.stats.get_mut().c.decode_over_limit += out.went_over;
    }

    /// Predict each decode worker's limit and size the workers set
    /// aside for filler. Returns whether a limit moved.
    pub(super) fn step_worker_limits(&mut self, now: Instant) -> bool {
        let now_s = self.secs(now);
        let (Some(limits), Some(forecast)) = (&self.worker_limits, &self.forecast) else {
            return false;
        };
        let config = &self.config;
        let promised = config.promised_pairs();
        let target_itl = promised
            .iter()
            .filter_map(|(_, c, _)| config.service_level(c)?.itl_s())
            .reduce(f64::min);
        let filler_itl = config
            .filler_class()
            .and_then(|c| config.service_level(c)?.itl_s());
        // Mean context of the turns in flight; with none, slots and the next sweep bound it.
        let filler_tier = |tier: &str| limits.is_filler(&self.tier_class(tier));
        let mean = |only_filler: bool| {
            let (tokens, n) = self
                .table
                .tier_loads()
                .iter()
                .filter(|(t, l)| l.in_flight > 0 && (!only_filler || filler_tier(t)))
                .fold((0u64, 0u64), |(t, n), (_, l)| {
                    (t + l.in_flight_tokens, n + l.in_flight)
                });
            tokens.checked_div(n)
        };
        let context = mean(false).unwrap_or(1).max(1);
        let filler_context = mean(true).unwrap_or(context).max(1);
        let headroom = config.admission.checks.compute_budget.decode_headroom;
        let most = crate::admission::MAX_BATCH_PER_WORKER;
        let batch = |itl: Option<f64>, share: f64, context: u64| {
            itl.map_or(most, |itl| {
                forecast.fitted.max_batch(context, itl * share, most)
            })
        };
        let loads = self.table.class_loads();
        let in_flight = |filler: bool| {
            let of = loads.iter().filter(|(c, _)| limits.is_filler(c) == filler);
            of.map(|(_, l)| l.in_flight).sum::<u64>()
        };
        let waits = |t: &&Turn| t.dispatched_at.is_none() && limits.is_filler(&t.class);
        let demand = crate::worker_limits::Demand {
            batches: crate::worker_limits::Batches {
                target: batch(target_itl, headroom.max(1.0), context),
                shared: batch(target_itl, headroom, context),
                open: batch(filler_itl, headroom, filler_context),
            },
            context,
            filler_context,
            kv_share: headroom.min(1.0),
            target_wanted: in_flight(false),
            filler_wanted: in_flight(true) + self.turns.values().filter(waits).count() as u64,
        };
        let ranks = self.pool.decode_rank_loads();
        let mut limits = limits.clone();
        let was_open = limits.open();
        let changed = limits.step(now_s, &ranks, demand);
        if limits.open() != was_open {
            tracing::info!(
                target: "session_scheduler",
                open = limits.open(),
                was = was_open,
                target_need = limits.target_workers(),
                target_wanted = demand.target_wanted,
                filler_wanted = demand.filler_wanted,
                "decode workers set aside for filler"
            );
        }
        if let Some(c) = &self.decode_counts {
            let open = limits.open() as u64;
            c.filler.store(open, Ordering::Relaxed);
            c.need
                .store(limits.target_workers() as u64, Ordering::Relaxed);
        }
        if let Some(shared) = &self.shared_limits {
            *shared.write() = limits.clone();
        }
        self.worker_limits = Some(limits);
        changed
    }

    /// The limits per decode worker, once a decode worker is known; `None` with the option
    /// off.
    pub fn worker_limits(&self) -> Option<&crate::worker_limits::WorkerLimits> {
        self.worker_limits.as_ref().filter(|l| !l.is_empty())
    }

    /// Each decode rank's running-request limit (the engine's `max_num_seqs`) and its turns in
    /// flight, as of the latest sweep. What a tier-aware action at the limit reads.
    pub fn decode_limits(&self) -> &crate::decode_limit::DecodeLimits {
        &self.decode_limits
    }

    /// The batch-yield level: every [`YIELD_STEP_S`], the larger part of [`Self::yield_target`].
    /// Returns whether it moved.
    pub(super) fn step_yield(&mut self, now: Instant, now_s: f64) -> bool {
        let Some(by) = &self.config.admission.fairness.batch_yield else {
            return false;
        };
        if self.yield_at_s.is_some_and(|t| now_s - t < YIELD_STEP_S) {
            return false;
        }
        self.yield_parts = self.yield_target(by, now);
        self.yield_at_s = Some(now_s);
        let level = self.yield_parts.0.max(self.yield_parts.1).clamp(0.0, 1.0);
        let moved = level != self.yield_level;
        if moved {
            tracing::debug!(target: "session_scheduler", level, "batch yield");
        }
        let c = &mut self.stats.get_mut().c;
        c.batch_yield_moves += u64::from(moved);
        c.batch_yield_on_steps += u64::from(level > 0.0);
        c.batch_yield_max = c.batch_yield_max.max(level);
        c.batch_yield_level_sum += level;
        self.yield_level = level;
        moved
    }

    /// Whether `class` has a live turn: in the turn table and not lost (`turn_evictable`): a
    /// lobby waiter with a request, a seated turn held at the gate, or a turn in flight.
    fn class_live(&self, class: &str, now: Instant) -> bool {
        self.turns
            .values()
            .any(|t| t.class == class && !self.turn_evictable(t, now))
    }

    /// The batch-yield level's target parts `(kv, guard)`, each in [0, 1]: only as much
    /// as the watched classes need.
    ///
    /// KV: `W` = the watched classes' waiters' next-turn KV (with a request; an away
    /// session, refused and its client's retry not yet here, asks none), `H` = the HOT budget,
    /// `Bh` / `Bb` = HOT booked by the other classes / by the yield class, and `A = H - Bh - W`
    /// the HOT the yield class may keep. The watched classes count `(1 - y) x Bb` of it, so
    /// `y >= 1 - A / Bb` lets every waiter fit (1 when `A <= 0`). No waiter: 0. New seats of the
    /// yield class need no level: their room already leaves `W`.
    ///
    /// Guard: the largest [`crate::steering::Steering::guard_level`] over the watched classes. A
    /// class with a live turn reads the grown window, a few turns for only what they prove. A
    /// class with none reads only measured turns: once load ends the level falls when the fast
    /// window empties, so the class that gives way is not held on an idle cluster.
    fn yield_target(&self, by: &crate::config::BatchYield, now: Instant) -> (f64, f64) {
        let w: u64 = by
            .watch
            .iter()
            .map(|c| self.table.class_load(c).waiting_tokens)
            .sum();
        let kv = if w == 0 {
            0.0
        } else {
            let h = self.seat_inputs(now).caps().0 as f64;
            let tiers = self.config.admission.tenant_tiers.keys();
            let bb: u64 = tiers.map(|t| self.table.pair_load(&by.class, t).hot).sum();
            let a = h - self.table.booked().0.saturating_sub(bb) as f64 - w as f64;
            if a <= 0.0 {
                1.0
            } else if bb > 0 {
                (1.0 - a / bb as f64).max(0.0)
            } else {
                0.0
            }
        };
        let guard = by
            .watch
            .iter()
            .map(|c| {
                self.steering
                    .guard_level(c, !self.class_live(c, now), YIELD_BURN_BAND)
            })
            .fold(0.0, f64::max);
        (kv, guard)
    }

    /// The batch-yield level now (0 when off).
    pub fn yield_level(&self) -> f64 {
        self.yield_level
    }

    /// Each `protect` tier's cap now (tests and logs).
    pub fn protect_cap(&self, tier: &str) -> Option<&fairness::ProtectCap> {
        self.protect.get(tier)
    }

    /// The HOT and TOTAL budgets a seat cap's sizing reads now, tokens (tests).
    #[cfg(test)]
    pub fn cap_budgets_for_test(&self) -> (f64, f64) {
        let view = self.cap_view();
        (view.hot_tokens, view.total)
    }

    /// What a seat cap's sizing reads from the pool now (the protect caps).
    fn cap_view(&self) -> CapView {
        let config = &self.config;
        let cb = &config.admission.checks.compute_budget;
        let pool = self.pool.snapshot();
        let kv = &config.admission.checks.kv_aware;
        let prefill_pool = self.backlog.len().max(1) as f64 * RATE_WINDOW_S;
        // Turns in flight filling the HOT budget (the decode HBM) also make the pool busy.
        let hot_tokens = kv.hot_share * pool.hot_hbm_tokens as f64;
        CapView {
            total: pool.total_budget(kv),
            workers: f64::from(pool.decode_workers.max(1)),
            hot_tokens,
            prefill_pool,
            prefill_use: self.meter.total_s() / prefill_pool,
            queued: !self.backlog.is_empty() && self.min_backlog() > 0,
            hot_bound: hot_tokens > 0.0
                && self.table.booked().0 as f64 >= fairness::BUSY_HOT * hot_tokens,
            itl_limit: config
                .promised_pairs()
                .iter()
                .filter_map(|(_, c, _)| config.service_level(c)?.itl_s())
                .reduce(f64::min)
                .map(|itl| cb.decode_headroom * itl),
        }
    }

    /// The class a tier's sessions run in now (its first session's; else the default class).
    pub(super) fn tier_class(&self, tier: &str) -> String {
        self.table
            .iter()
            .find(|s| s.tier == tier)
            .map(|s| s.class.clone())
            .unwrap_or_else(|| self.config.default_class.clone())
    }

    /// Decode seats at typical context `ctx`: the batch the ITL allows on the decode workers,
    /// never more than their HOT budget holds at that context (where the decode HBM
    /// binds first, turns past it wait for KV room at the decode worker), over `class`'s
    /// measured duty (the live cap). `None` without a forecast or a context.
    fn decode_seats(&self, v: &CapView, class: &str, ctx: Option<f64>) -> Option<f64> {
        let duty = self
            .duty
            .get(class)
            .copied()
            .unwrap_or(0.5)
            .max(crate::admission::MIN_DUTY);
        match (&self.forecast, v.itl_limit, ctx) {
            (Some(f), Some(limit), Some(c)) => {
                let batch =
                    f.fitted
                        .max_batch(c as u64, limit, crate::admission::MAX_BATCH_PER_WORKER);
                let held = v.hot_tokens / c;
                Some((batch as f64 * v.workers).min(held) / duty)
            }
            _ => None,
        }
    }

    /// Prefill seats: a tier holding `seats` at measured prefill use `prefill_use` stays on time up to
    /// `budget` of the prefill pool (once it holds [`fairness::SIZE_MIN_SEATED`] seats and uses
    /// over [`fairness::MIN_PREFILL_USE`]).
    fn prefill_seats(&self, seats: u64, prefill_use: f64, budget: f64) -> Option<f64> {
        (self.forecast.is_some()
            && seats >= fairness::SIZE_MIN_SEATED
            && prefill_use > fairness::MIN_PREFILL_USE)
            .then(|| seats as f64 * budget.max(0.0) / prefill_use)
    }

    /// Step each `protect` tier's own seat cap every [`STEP_S`] (see
    /// [`fairness::ProtectCap`]). Returns whether a cap moved.
    pub(super) fn step_protect(&mut self, now_s: f64) -> bool {
        if self.protect.is_empty() || now_s < self.next_protect_s {
            return false;
        }
        let config = Arc::clone(&self.config);
        self.next_protect_s = now_s + STEP_S;
        let v = self.cap_view();
        let mut moved = false;
        let tiers: Vec<String> = self.protect.keys().cloned().collect();
        for tier in tiers {
            let load = self.table.tier_load(&tier);
            let class = self.tier_class(&tier);
            let mut cap = self.protect.remove(&tier).unwrap_or_default();
            let ctx = fairness::typical_context(&mut cap, &self.table, &tier, now_s, SLOW_WINDOW_S);
            cap.typical_ctx = ctx;
            let kv_seats = ctx.map(|c| v.total / c);
            // Decode: the live cap for this tier's seats alone.
            let decode_seats = self.decode_seats(&v, &class, ctx);
            // Prefill: the tier's own measured use, scaled to what stays on time.
            let tier_use = self.tier_meter.at(config.shed_rank(&tier)) / v.prefill_pool;
            let prefill_seats =
                self.prefill_seats(load.seats, tier_use, fairness::ON_TIME_PREFILL_USE);
            let compute_seats = match (decode_seats, prefill_seats) {
                (Some(d), Some(p)) => Some(d.min(p)),
                (d, p) => d.or(p),
            };
            let decode_bound = decode_seats.is_some_and(|d| load.seats as f64 >= d);
            let input = fairness::ProtectIn {
                now_s,
                seats: load.seats,
                waiting: load.waiting_top,
                kv_seats,
                compute_seats,
                seated: self.steering.seated_lateness(&tier, now_s),
                busy: v.busy() || decode_bound,
                floor_seats: config.tier(&tier).map_or(0, |t| u64::from(t.floor_seats)),
            };
            if fairness::protect_step(&mut cap, input) {
                moved = true;
                tracing::debug!(
                    target: "session_scheduler",
                    tier = %tier,
                    cap = ?cap.cap,
                    scale = cap.scale,
                    kv_seats = ?cap.kv_seats,
                    compute_seats = ?cap.compute_seats,
                    typical_ctx = ?cap.typical_ctx,
                    "protect cap"
                );
            }
            match cap.cap {
                Some(c) => self.protect_caps.insert(tier.clone(), c),
                None => self.protect_caps.remove(&tier),
            };
            self.protect.insert(tier, cap);
        }
        moved
    }

    /// The TOTAL budget, whole tokens, as the KV check books against it
    /// ([`PoolSnapshot::total_budget`]).
    pub(super) fn caps_total(&self) -> u64 {
        let kv = &self.config.admission.checks.kv_aware;
        self.pool.snapshot().total_budget(kv) as u64
    }

    /// Each class's share of seat time with a turn in flight, exponentially averaged.
    pub(super) fn update_duty(&mut self, now: Instant) {
        let now_s = self.secs(now);
        let k = match self.duty_at_s {
            Some(t) => 1.0 - (-(now_s - t).max(0.0) / DUTY_TAU_S).exp(),
            None => 1.0,
        };
        self.duty_at_s = Some(now_s);
        for (class, l) in self.table.class_loads() {
            if l.seats == 0 {
                continue;
            }
            // Turns in flight per family seat: a family running several turns at once counts
            // each (no clamp at 1), so the live cap and decode forecast see its fan-out.
            let sample = l.in_flight as f64 / l.seats as f64;
            let d = self.duty.entry(class.clone()).or_insert(sample);
            *d += k * (sample - *d);
        }
    }
}
