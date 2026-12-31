// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Session admission control: may this waiting session take a seat now?
//!
//! Three checks, each switchable in `admission.checks` (KV fit, tier
//! reserves and floors, and compute):
//!
//! - **KV** (`kv_aware`): the session's next turn fits its tier's HOT cap (`gate_share` of
//!   `hot_share` of HBM, for the turns in flight) and its context fits the TOTAL budget
//!   (`total_headroom` of HBM plus DRAM), against all booked, after the room other tiers keep
//!   within the session's class: the unused part of each tier's
//!   `kv_reserve` (a share of this tier's HOT cap and of the TOTAL cap), and room for the
//!   waiters of each tier under its `floor_seats`. Other classes' waiters ahead are kept too.
//! - **Compute** (`compute_budget`): the forecast TTFT of its turn is within `own_ttft_margin`
//!   times its class's target, unless it is a certain miss (`floor_exempt`: over the target even
//!   on an idle fleet, which waiting cannot fix); the decode step with it added stays within
//!   `decode_headroom` times the tightest promised ITL; and with `livecap`, seats stay under the
//!   measured live capacity (the decode batch that ITL allows, over the measured share of seat
//!   time a seated session has a turn in flight).
//! - **Protect sizing** (always on for a `protect` tier): a `protect` tier seats
//!   no more than its own cap, sized from its own KV and compute (see
//!   [`crate::fairness::ProtectCap`]). A tier exempt from the live cap and the rate rule
//!   is still bounded by its own capacity; no lower tier's seats count against it. Seated
//!   sessions keep their seats; a held session waits and is refused at its wait limit.
//! - **Batch yield** (`fairness.batch_yield`, gate side): while its level `y` is
//!   over 0, the yield class seats on `1 - y` of its HOT cap, and a class ranked above it does
//!   not count `y` of the yield class's booked KV.
//!
//! Each tier books against its `gate_share` of the HOT budget. A tier under its floor is never
//! held by its own cap: floors are the minimum each tier keeps.
//!
//! Everything here is a pure function of its inputs, so the gate can call it as a read.

use std::collections::BTreeMap;

use crate::config::SessionSchedulerConfig;
use crate::forecast::Forecast;
use crate::inputs::PoolSnapshot;
use crate::session::{Session, SessionTable};

/// A new session waits while its first turn's forecast TTFT is over this many times its class's
/// target.
pub const OWN_TTFT_MARGIN: f64 = 1.2;
/// The look-back of the prefill meters, s ([`crate::config::RateRule`]).
pub const RATE_WINDOW_S: f64 = 120.0;

/// Why a waiting session does not seat now.
#[derive(Clone, Debug, PartialEq)]
pub enum HoldReason {
    /// A session ahead of it in service order waits.
    BehindEarlier { ahead: String },
    /// Its KV does not fit the room left.
    KvBudget {
        need: u64,
        hot_room: u64,
        total_room: u64,
    },
    /// Its forecast TTFT is over the class's limit.
    Ttft { forecast_s: f64, limit_s: f64 },
    /// The decode step with it added is over the headroom.
    Decode { step_s: f64, limit_s: f64 },
    /// The predicted decode population with it added is over the live capacity.
    LiveCap { pred_with: f64, cap: f64 },
    /// The prefill rate rule: used + own over the threshold.
    PrefillRate { used: f64, own: f64, cap: f64 },
    /// A `protect` tier at its own seat cap (its KV and compute size, steered by its seated
    /// turns' lateness).
    ProtectCap { seats: u64, cap: f64 },
    /// The family already runs its share (the family in-flight cap): its turns in
    /// flight against its share of the live decode cap, or its HOT KV in flight plus this
    /// turn's against its share of its tier's HOT cap (a share not checked reads as infinite
    /// or `u64::MAX`).
    FamilyCap {
        in_flight: u64,
        turns_share: f64,
        hot: u64,
        need: u64,
        hot_share: u64,
    },
    /// The turns in flight are at the decode workers' cap ([`DecodeRoom`]).
    DecodeCap(DecodeRoom),
}

/// The decode cap: the turns in flight one more turn joins, and the most there may be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeRoom {
    pub in_flight: u64,
    pub cap: u64,
    pub bound: DecodeCapBound,
}

impl DecodeRoom {
    /// One more turn goes over the cap.
    fn is_full(self) -> bool {
        self.in_flight + 1 > self.cap
    }
}

/// Which limit the decode cap is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DecodeCapBound {
    /// The engines' running-request limits (`max_num_seqs`), while no worker limit is known.
    MaxNumSeqs,
    /// The scheduler's limits per worker ([`crate::worker_limits`]).
    Forecast,
    /// Not a limit on decode: the turn's prompt would make a turn of a class with a goal late.
    Prefill,
}

impl DecodeCapBound {
    /// The stats key (`decode_cap_holds_by`).
    pub fn key(self) -> &'static str {
        match self {
            Self::MaxNumSeqs => "max_num_seqs",
            Self::Forecast => "forecast",
            Self::Prefill => "prefill",
        }
    }
}

/// What a new seat's HOT room is made of (log only): the cap for its class and tier, the
/// HOT booked against it, the other tiers' unused `kv_reserve` kept out of it, and the input
/// of the waiters of the classes ahead.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct HotTerms {
    pub hot_cap: u64,
    pub hot_booked: u64,
    pub reserve_from: u64,
    pub isl_ahead: u64,
}

impl HotTerms {
    pub fn room(&self) -> u64 {
        self.hot_cap
            .saturating_sub(self.hot_booked)
            .saturating_sub(self.reserve_from)
            .saturating_sub(self.isl_ahead)
    }
}

impl HoldReason {
    pub fn name(&self) -> &'static str {
        match self {
            Self::BehindEarlier { .. } => "behind_earlier",
            Self::KvBudget { .. } => "kv_budget",
            Self::Ttft { .. } => "ttft",
            Self::Decode { .. } => "decode",
            Self::LiveCap { .. } => "livecap",
            Self::PrefillRate { .. } => "prefill_rho",
            Self::ProtectCap { .. } => "protect_cap",
            Self::FamilyCap { .. } => "family_cap",
            Self::DecodeCap(_) => "decode_cap",
        }
    }

    /// A hold on the session's own KV size. Later sessions do not pass it.
    pub fn is_kv(&self) -> bool {
        matches!(self, Self::KvBudget { .. })
    }

    /// What a waiter held for this reason needs from the seated families.
    pub fn seat_need(&self) -> SeatNeed {
        match self {
            Self::KvBudget {
                need, total_room, ..
            } if need > total_room => SeatNeed::Now,
            Self::LiveCap { .. } => SeatNeed::Now,
            // Its own tier's size, not the room, or its place in line.
            Self::ProtectCap { .. } | Self::BehindEarlier { .. } => SeatNeed::None,
            _ => SeatNeed::IfItLasts,
        }
    }
}

/// Whether a waiter needs a seated family to give up its seat.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SeatNeed {
    #[default]
    None,
    /// It is held by what is running now: decode, prefill, or the KV of the turns in flight. That
    /// may pass by itself. When it lasts, the seated families keep the engines full, and only
    /// fewer of them make room.
    IfItLasts,
    /// A freed seat relieves the hold at once: the TOTAL KV budget (an idle seat's context books
    /// it) or the live cap (seats times duty).
    Now,
}

/// The prefill work the gate let go, for the rate rule.
#[derive(Clone, Debug, Default)]
pub struct PrefillMeter {
    /// (time s, class rank, priced prefill s, id), oldest first.
    events: std::collections::VecDeque<(f64, usize, f64, u64)>,
    /// Priced seconds in the window per class rank.
    by_rank: Vec<f64>,
    next_id: u64,
}

impl PrefillMeter {
    /// Count `cost_s` at `t`; the id lets [`Self::reprice`] correct it later.
    pub fn add(&mut self, t: f64, rank: usize, cost_s: f64) -> Option<u64> {
        if !(cost_s.is_finite() && cost_s > 0.0) {
            return None;
        }
        if self.by_rank.len() <= rank {
            self.by_rank.resize(rank + 1, 0.0);
        }
        self.by_rank[rank] += cost_s;
        let id = self.next_id;
        self.next_id += 1;
        // Kept in time order, so `expire` (which stops at the first entry inside the window)
        // drops exactly the work older than the window, whatever order the events arrive in.
        // Live events of different requests can arrive out of `at` order; replay's arrive in
        // order, so this is the plain push there.
        if self.events.back().is_none_or(|&(last, _, _, _)| last <= t) {
            self.events.push_back((t, rank, cost_s, id));
        } else {
            let at = self.events.partition_point(|&(e, _, _, _)| e <= t);
            self.events.insert(at, (t, rank, cost_s, id));
        }
        Some(id)
    }

    /// Replace the cost counted under `id` with `cost_s` (kept at its time and rank). Work
    /// already out of the window is left alone.
    pub fn reprice(&mut self, id: u64, cost_s: f64) {
        if !(cost_s.is_finite() && cost_s >= 0.0) {
            return;
        }
        if let Some(e) = self.events.iter_mut().rev().find(|e| e.3 == id) {
            self.by_rank[e.1] = (self.by_rank[e.1] - e.2 + cost_s).max(0.0);
            e.2 = cost_s;
        }
    }

    /// Drop work older than `window_s`.
    pub fn expire(&mut self, now: f64, window_s: f64) {
        while let Some(&(t, rank, cost, _)) = self.events.front() {
            if now - t <= window_s {
                break;
            }
            self.by_rank[rank] = (self.by_rank[rank] - cost).max(0.0);
            self.events.pop_front();
        }
        if self.events.is_empty() {
            self.by_rank.iter_mut().for_each(|v| *v = 0.0);
        }
    }

    /// Priced seconds in the window of the classes ranked at or above `rank`.
    pub fn used_s(&self, rank: usize) -> f64 {
        self.by_rank.iter().take(rank + 1).sum()
    }

    /// Priced seconds in the window at index `rank` alone.
    pub fn at(&self, rank: usize) -> f64 {
        self.by_rank.get(rank).copied().unwrap_or(0.0)
    }

    /// Priced seconds in the window of every index.
    pub fn total_s(&self) -> f64 {
        self.by_rank.iter().sum()
    }
}

/// Everything a seat check reads besides the session.
pub struct SeatInputs<'a> {
    pub config: &'a SessionSchedulerConfig,
    pub table: &'a SessionTable,
    pub pool: PoolSnapshot,
    pub forecast: Option<&'a Forecast>,
    /// Measured share of seat time with a turn in flight, per class (live capacity).
    pub duty: &'a BTreeMap<String, f64>,
    /// The prefill work let go in the rate rule's window, and the prefill workers.
    pub meter: &'a PrefillMeter,
    pub prefill_workers: usize,
    /// The highest-tier promised pair at risk, with its tier's shed rank.
    pub at_risk: Option<(usize, String, String)>,
    /// The promised pairs at risk on their seated turns, as (tier shed rank, class): what arms
    /// the need-driven rate rule ([`crate::config::RateMode::Need`]).
    pub seated_at_risk: &'a [(usize, String)],
    /// Each `protect` tier's own seat cap now (absent: not sized yet).
    pub protect_caps: &'a BTreeMap<String, f64>,
    /// The batch-yield level now (0: off or at rest).
    pub yield_level: f64,
    /// Mean decode time of a turn (first token to finish), s; 0 before any ends.
    pub decode_turn_s: f64,
    /// The decode pool's running slots, the sum of its ranks' `max_num_seqs`, when every rank
    /// reports one ([`crate::decode_limit::DecodeLimits::total_limit`]).
    pub decode_slots: Option<u64>,
    /// Each decode worker's predicted limit (`None`: no worker known yet).
    pub worker_limits: Option<&'a crate::worker_limits::WorkerLimits>,
    pub now_s: f64,
}

/// Seats a live-capacity estimate never goes past, per decode worker.
pub(crate) const MAX_BATCH_PER_WORKER: u64 = 4096;
/// Lowest duty the live cap divides by (a pool of idle seats would otherwise get no cap).
pub(crate) const MIN_DUTY: f64 = 0.05;

impl SeatInputs<'_> {
    fn under_floor(&self, tier: &str) -> bool {
        self.config
            .tier(tier)
            .is_some_and(|t| u64::from(t.floor_seats) > self.table.tier_load(tier).seats)
    }

    /// The tier's share of the HOT budget (its `gate_share`).
    fn gate_share(&self, tier: &str) -> f64 {
        self.config.tier(tier).map_or(1.0, |t| t.gate_share)
    }

    /// HOT and TOTAL caps in tokens, the HOT one before any tier's share. HOT reads the decode
    /// pool's HBM, TOTAL the seated-context pool's HBM + DRAM (the prefill pool in disagg) or
    /// shared pool ([`PoolSnapshot::total_budget`]).
    pub fn caps(&self) -> (u64, u64) {
        let kv = &self.config.admission.checks.kv_aware;
        let hot = (kv.hot_share * self.pool.hot_hbm_tokens as f64) as u64;
        (hot, self.pool.total_budget(kv) as u64)
    }

    /// `tier`'s HOT cap now: its gate share of the HOT budget.
    pub(crate) fn tier_hot_cap(&self, tier: &str) -> u64 {
        (self.caps().0 as f64 * self.gate_share(tier)) as u64
    }

    /// Whether `class` is the batch-yield class.
    fn is_yield_class(&self, class: &str) -> bool {
        let by = &self.config.admission.fairness.batch_yield;
        by.as_ref().is_some_and(|by| by.class == class)
    }

    /// `s`'s HOT cap before the batch yield's scale: its tier's ([`Self::tier_hot_cap`]), or
    /// for the batch-yield class the whole HOT budget.
    fn class_hot_cap(&self, s: &Session) -> u64 {
        if self.is_yield_class(&s.class) {
            self.caps().0
        } else {
            self.tier_hot_cap(&s.tier)
        }
    }

    /// The HOT a rider or a family turn of `s` leaves for the higher classes' waiters: their
    /// next-turn KV for the batch-yield class (a new seat's [`Self::kv_check`] counts it as
    /// waiters ahead already), else 0 (riders and family turns skip the order).
    fn need_kept(&self, s: &Session) -> u64 {
        if self.is_yield_class(&s.class) {
            self.isl_ahead_in_other_classes(s)
        } else {
            0
        }
    }

    /// The batch-yield terms for a session of `class`: the multiple
    /// on its own HOT cap (`1 - y` for the yield class, else 1), and the (HOT, TOTAL) KV of the
    /// yield class it does not count (`y` of it, for a class ranked above the yield class).
    fn yield_terms(&self, class: &str) -> (f64, (u64, u64)) {
        let Some(by) = &self.config.admission.fairness.batch_yield else {
            return (1.0, (0, 0));
        };
        let y = self.yield_level.clamp(0.0, 1.0);
        if y <= 0.0 {
            return (1.0, (0, 0));
        }
        if by.class == class {
            return (1.0 - y, (0, 0));
        }
        if self.config.class_rank(class) >= self.config.class_rank(&by.class) {
            return (1.0, (0, 0));
        }
        let (hot, total) = self
            .config
            .admission
            .tenant_tiers
            .keys()
            .map(|t| self.table.pair_load(&by.class, t))
            .fold((0, 0), |(h, t), l| (h + l.hot, t + l.total));
        (1.0, ((hot as f64 * y) as u64, (total as f64 * y) as u64))
    }

    /// The (HOT, TOTAL) room other tiers keep from `s`, counted within `s`'s class: the unused part
    /// of each other tier's `kv_reserve`, a share of `s`'s tier's HOT cap and of the TOTAL cap,
    /// less what that tier books in `s`'s class; and room for (floor - seats) waiters of `s`'s
    /// class of each other tier under its floor there. A tier's waiters in a higher class are kept
    /// as waiters ahead ([`Self::isl_ahead_in_other_classes`]), not here.
    pub fn reserve_from(&self, s: &Session) -> (u64, u64) {
        let hot_cap = self.tier_hot_cap(&s.tier);
        let total_cap = self.caps().1;
        let (mut hot, mut total) = (0u64, 0u64);
        for (name, t) in &self.config.admission.tenant_tiers {
            if *name == s.tier {
                continue;
            }
            let load = self.table.pair_load(&s.class, name);
            if t.kv_reserve > 0.0 && self.reserve_needed(name) {
                hot += ((t.kv_reserve * hot_cap as f64) as u64).saturating_sub(load.hot);
                total += ((t.kv_reserve * total_cap as f64) as u64).saturating_sub(load.total);
            }
            let floor = u64::from(t.floor_seats);
            if floor > load.seats && load.waiting_top > 0 {
                let k = (floor - load.seats).min(load.waiting_top);
                // A waiting family's whole KV: its root's and the members waiting with it.
                let each = (load.waiting_tokens + load.waiting_member_tokens) / load.waiting_top;
                hot += each * k;
                total += each * k;
            }
        }
        (hot, total)
    }

    /// Whether `tier` keeps its `kv_reserve` now: only while it is short. It has a top-level
    /// waiter with a request in the lobby, or a promised pair of it is at risk (over all its
    /// turns or its seated ones).
    fn reserve_needed(&self, tier: &str) -> bool {
        let load = self.table.tier_load(tier);
        let rank = self.config.shed_rank(tier);
        load.waiting_top > load.waiting_away_top
            || self.at_risk.as_ref().is_some_and(|(_, t, _)| t == tier)
            || self.seated_at_risk.iter().any(|(r, _)| *r == rank)
    }

    /// The next-turn KV of the waiters of every higher-ranked class. A session that is away
    /// (refused, its client's retry not here yet) has no request and does not count.
    fn isl_ahead_in_other_classes(&self, s: &Session) -> u64 {
        let rank = self.config.class_rank(&s.class);
        self.table
            .class_loads()
            .iter()
            .filter(|(class, _)| self.config.class_rank(class) < rank)
            .map(|(_, load)| load.waiting_tokens)
            .sum()
    }

    /// The TOTAL KV that members of seated families wait to ride on, in `s`'s tier and the
    /// tiers above it: a session taking a seat keeps it free, so a seated family's waiting
    /// subagent goes before any new session of its tier or a lower one (a
    /// stalled subagent stalls its parent). A member's own rider fit does not count it.
    fn family_kept(&self, s: &Session) -> u64 {
        let rank = self.config.shed_rank(&s.tier);
        self.table
            .tier_loads()
            .iter()
            .filter(|(t, _)| self.config.shed_rank(t) >= rank)
            .map(|(_, l)| l.riders_waiting_tokens)
            .sum()
    }

    /// Whether a family turn or rider of `tier` skips the HOT part of the family in-flight cap
    /// and the rider's tier HOT room: a `protect` tier's do, since its protect cap
    /// sizes it on HOT.
    fn family_skips_hot(&self, tier: &str) -> bool {
        self.config.is_protect(tier)
    }

    fn kv_check(&self, s: &Session) -> Result<(), HoldReason> {
        let (yield_scale, (hot_yielded, total_yielded)) = self.yield_terms(&s.class);
        let hot_cap = (self.class_hot_cap(s) as f64 * yield_scale) as u64;
        let total_cap = self.caps().1;
        let (hot_booked, total_booked) = self.table.booked();
        let (hot_booked, total_booked) = (
            hot_booked.saturating_sub(hot_yielded),
            total_booked.saturating_sub(total_yielded),
        );
        let (hot_kept, total_kept) = self.reserve_from(s);
        let ahead = self.isl_ahead_in_other_classes(s);
        let family = self.family_kept(s);
        let hot_room = hot_cap
            .saturating_sub(hot_booked)
            .saturating_sub(hot_kept)
            .saturating_sub(ahead);
        let total_room = total_cap
            .saturating_sub(total_booked)
            .saturating_sub(total_kept)
            .saturating_sub(ahead)
            .saturating_sub(family);
        let total_need = s.turn_tokens();
        let need = s.turn_tokens();
        let hot_ok = need <= hot_room;
        if hot_ok && total_need <= total_room {
            Ok(())
        } else {
            Err(HoldReason::KvBudget {
                need,
                hot_room,
                total_room,
            })
        }
    }

    /// The terms of [`Self::kv_check`]'s `hot_room` for `s`, for the hold log.
    pub fn hot_terms(&self, s: &Session) -> HotTerms {
        let (yield_scale, (yielded, _)) = self.yield_terms(&s.class);
        HotTerms {
            hot_cap: (self.class_hot_cap(s) as f64 * yield_scale) as u64,
            hot_booked: self.table.booked().0.saturating_sub(yielded),
            reserve_from: self.reserve_from(s).0,
            isl_ahead: self.isl_ahead_in_other_classes(s),
        }
    }

    /// A rider of a seated family in a tier without a target fits on TOTAL alone; its
    /// HOT is then the seated-turn rule's (`State::seated_hot_hold`).
    pub fn rider_fit_total(&self, s: &Session) -> Result<(), HoldReason> {
        let (hot_cap, total_cap) = self.caps();
        let (hot_booked, total_booked) = self.table.booked();
        let total_room = total_cap.saturating_sub(total_booked);
        let need = s.turn_tokens();
        if need <= total_room {
            Ok(())
        } else {
            Err(HoldReason::KvBudget {
                need,
                hot_room: hot_cap.saturating_sub(hot_booked),
                total_room,
            })
        }
    }

    /// Whether subagent `s`, on its parent, fits to ride the group's seat: its own next-turn
    /// KV, plus `extra` (its root's, when the root seats with it), against the TOTAL room left
    /// (HBM plus DRAM, `total_headroom`). No service order, no tier cap or reserve, no HOT
    /// share: the group's seat was (or is being) won by its root; this only keeps a big
    /// subagent from overbooking KV.
    ///
    /// Its turn also needs
    /// its tier's HOT room, as a new session's: the tier's HOT cap (at its gate share and batch
    /// yield) less all booked and the room other tiers keep. The service order and the waiters
    /// ahead still do not count: the family holds its seat (the batch-yield
    /// class's rider leaves the higher classes' waiting KV).
    pub fn rider_fit(&self, s: &Session, extra: u64) -> Result<(), HoldReason> {
        let (_, total_cap) = self.caps();
        let (hot_booked, total_booked) = self.table.booked();
        let total_room = total_cap.saturating_sub(total_booked);
        let need = s.turn_tokens().saturating_add(extra);
        let (yield_scale, (hot_yielded, _)) = self.yield_terms(&s.class);
        let tier_cap = (self.class_hot_cap(s) as f64 * yield_scale) as u64;
        let hot_room = tier_cap
            .saturating_sub(hot_booked.saturating_sub(hot_yielded))
            .saturating_sub(self.reserve_from(s).0)
            .saturating_sub(self.need_kept(s));
        let hot_need = if self.family_skips_hot(&s.tier) {
            0
        } else {
            s.turn_tokens()
        };
        if need <= total_room && hot_need <= hot_room {
            Ok(())
        } else {
            Err(HoldReason::KvBudget {
                need,
                hot_room,
                total_room,
            })
        }
    }

    /// The family in-flight cap:
    /// with its family already running a turn, a further turn of `s` (a member or the root)
    /// goes only within the family's share. Decode: the family's turns in flight plus this one
    /// within the live decode cap (the batch the tightest promised ITL allows on the decode
    /// workers) over the families with a turn in flight, every
    /// tier (at least 1); skipped for a tier exempt from the live cap or under its floor, as
    /// the live cap is. HOT: the family's HOT KV in flight plus this turn's within its tier's
    /// HOT cap over the tier's families with a turn in flight. A family with nothing in flight
    /// always passes, so the cap never stalls a family; a held turn waits on its own lane only.
    /// A family over its share waits only while the resource is
    /// short: the pool's turns in flight (the reported decode batch, else the table's count)
    /// at the live decode cap, or its tier's HOT room (as for a rider) under this turn's need.
    pub fn family_check(&self, s: &Session) -> Result<(), HoldReason> {
        let fam = self.table.family_load(&self.table.root_of(s).id);
        if fam.in_flight == 0 {
            return Ok(());
        }
        let cb = &self.config.admission.checks.compute_budget;
        let (turns_share, pool_short) = match (self.forecast, self.tightest_itl_s()) {
            (Some(forecast), Some(itl_s))
                if !self.under_floor(&s.tier) && !self.config.cap_exempt(&s.tier) =>
            {
                let limit_s = cb.decode_headroom * itl_s;
                let workers = u64::from(self.pool.decode_workers.max(1));
                let batch =
                    forecast
                        .fitted
                        .max_batch(self.mean_context(s), limit_s, MAX_BATCH_PER_WORKER);
                // A target class's turns count once placed on a decode worker: a turn still in
                // prefill or hand-off holds no decode slot.
                let placed = |(sent, cap): (u64, u64)| {
                    let limits = self.worker_limits.filter(|l| !l.is_filler(&s.class));
                    (limits.map_or(sent, |l| l.target_placed()), cap)
                };
                let (now, cap) = self.worker_room(&s.class).map(placed).unwrap_or_else(|| {
                    let now = self.pool.decode_batch.map(u64::from).unwrap_or_else(|| {
                        self.table.tier_loads().values().map(|l| l.in_flight).sum()
                    });
                    (now, batch.saturating_mul(workers))
                });
                let cap = cap as f64;
                let share = (cap / self.table.active_families().max(1) as f64).max(1.0);
                (share, (now + 1) as f64 > cap)
            }
            _ => (f64::INFINITY, false),
        };
        let need = s.turn_tokens().saturating_sub(self.table.hot_of(s));
        let (hot_share, hot_short) = if !self.family_skips_hot(&s.tier) {
            let (yield_scale, (hot_yielded, _)) = self.yield_terms(&s.class);
            let tier_cap = ((self.class_hot_cap(s) as f64 * yield_scale) as u64)
                .saturating_sub(self.need_kept(s));
            let room = tier_cap
                .saturating_sub(self.table.booked().0.saturating_sub(hot_yielded))
                .saturating_sub(self.reserve_from(s).0);
            (
                tier_cap / self.table.tier_load(&s.tier).active_families.max(1),
                need > room,
            )
        } else {
            (u64::MAX, false)
        };
        let over_turns = (fam.in_flight + 1) as f64 > turns_share && pool_short;
        let over_hot = fam.hot.saturating_add(need) > hot_share && hot_short;
        if over_turns || over_hot {
            Err(HoldReason::FamilyCap {
                in_flight: fam.in_flight,
                turns_share,
                hot: fam.hot,
                need,
                hot_share,
            })
        } else {
            Ok(())
        }
    }

    /// The decode cap: may one more turn of `s` go to the engines? Past it a turn waits here, in
    /// service order, instead of in the decode engine's FCFS queue, which holds the decode KV
    /// it pulled. Only the turns of a tier without a target wait for it.
    pub fn decode_cap_check(&self, s: &Session) -> Result<(), HoldReason> {
        if self.config.is_promised_tier(&s.tier) {
            return Ok(());
        }
        let room = self.decode_room(&s.class);
        if room.is_full() {
            Err(HoldReason::DecodeCap(room))
        } else {
            Ok(())
        }
    }

    /// The prefill part of the decode cap: a turn of a tier without a target also waits while its
    /// prompt would make a turn of a class with a goal late ([`Self::makes_goals_late`]). Each
    /// turn is asked, since most of a new family's prompt tokens come after its first turn. It
    /// projects the prefill queues, so the caller asks it last.
    pub fn prefill_check(&self, s: &Session) -> Result<(), HoldReason> {
        if self.config.is_promised_tier(&s.tier) || !self.makes_goals_late(s) {
            return Ok(());
        }
        Err(HoldReason::DecodeCap(DecodeRoom {
            bound: DecodeCapBound::Prefill,
            ..self.decode_room(&s.class)
        }))
    }

    /// The decode cap holds each of this filler session's turns against the workers' limits, so
    /// its seats need no room kept by the live cap.
    fn filler_held_by_turn(&self, s: &Session) -> bool {
        self.worker_limits.is_some_and(|l| l.is_filler(&s.class))
            && !self.config.is_promised_tier(&s.tier)
    }

    /// The expected wait for a decode slot: with the turns in flight at or over the cap, the
    /// turns ahead of this one over the cap, each freeing a slot after a turn's mean decode
    /// time spread over the cap's slots. 0 under the cap or before any turn has ended.
    pub fn decode_queue_wait_s(&self, s: &Session) -> f64 {
        self.decode_slot_wait_s(&s.class)
    }

    /// [`Self::decode_queue_wait_s`] for any turn of `class`.
    pub fn decode_slot_wait_s(&self, class: &str) -> f64 {
        let DecodeRoom { in_flight, cap, .. } = self.decode_room(class);
        let over = (in_flight + 1).saturating_sub(cap);
        if over == 0 || cap == 0 {
            return 0.0;
        }
        over as f64 * self.decode_turn_s / cap as f64
    }

    /// The turns on decode up to which a turn of `class` may join, `None` while nothing limits
    /// them. The filler class counts every turn against its limit, a target class only the target
    /// classes' turns.
    pub fn decode_limit(&self, class: &str) -> Option<u64> {
        Some(self.decode_room(class).cap).filter(|cap| *cap != u64::MAX)
    }

    /// The decode cap now for a turn of `class`: the workers' limits, else the engines' slots (the
    /// larger of the plugin's turns in flight and the engines' own count against them), else
    /// no limit.
    fn decode_room(&self, class: &str) -> DecodeRoom {
        if let Some((in_flight, cap)) = self.worker_room(class) {
            return DecodeRoom {
                in_flight,
                cap,
                bound: DecodeCapBound::Forecast,
            };
        }
        let sent: u64 = self.table.tier_loads().values().map(|l| l.in_flight).sum();
        DecodeRoom {
            in_flight: sent.max(self.pool.decode_active.map_or(0, u64::from)),
            cap: self.decode_slots.unwrap_or(u64::MAX),
            bound: DecodeCapBound::MaxNumSeqs,
        }
    }

    /// The turns in flight one more turn of `class` joins, and the workers' limit on them. A
    /// filler turn counts every turn against the sum of the workers' limits; a target class's
    /// turn counts only the target classes' turns, since filler gives way. `None` while no
    /// decode worker is known.
    fn worker_room(&self, class: &str) -> Option<(u64, u64)> {
        let limits = self.worker_limits?;
        let loads = self.table.class_loads();
        if limits.is_filler(class) {
            let placed: u64 = loads.values().map(|l| l.in_flight).sum();
            let engines = self.pool.decode_active.map_or(0, u64::from);
            return Some((placed.max(engines), limits.filler_total()));
        }
        let target = loads.iter().filter(|(c, _)| !limits.is_filler(c));
        Some((
            target.map(|(_, l)| l.in_flight).sum(),
            limits.target_total(),
        ))
    }

    /// The tightest ITL target among promised pairs, seconds.
    fn tightest_itl_s(&self) -> Option<f64> {
        self.config
            .promised_pairs()
            .iter()
            .filter_map(|(_, class, _)| self.config.service_level(class)?.itl_s())
            .reduce(f64::min)
    }

    /// The tightest TTFT target among the promised pairs of the tiers above `s`'s in `tier_order`
    /// that have a turn waiting or in flight, seconds.
    fn tightest_live_ttft_s(&self, s: &Session) -> Option<f64> {
        let rank = self.config.shed_rank(&s.tier);
        self.config
            .promised_pairs()
            .iter()
            .filter(|(tier, class, _)| {
                let pair = self.table.pair_load(class, tier);
                // The class's tokens leave out a waiter whose client is away between retries.
                let waits = pair.waiting > 0 && self.table.class_load(class).waiting_tokens > 0;
                self.config.shed_rank(tier) > rank && (pair.in_flight > 0 || waits)
            })
            .filter_map(|(_, class, _)| self.config.service_level(class)?.ttft())
            .map(|t| t.as_secs_f64())
            .reduce(f64::min)
    }

    /// Whether the prompt of `s`'s turn would make a turn that arrives behind it miss the tightest
    /// target of [`Self::tightest_live_ttft_s`]. It looks at the turn behind, not at its own first
    /// token, so a long prompt goes when prefill has room for others beside it. With no such turn
    /// waiting or in flight, nobody is behind it.
    fn makes_goals_late(&self, s: &Session) -> bool {
        let (Some(forecast), Some(limit_s)) = (self.forecast, self.tightest_live_ttft_s(s)) else {
            return false;
        };
        let late = |new, cached| forecast.queue.ttft_behind_s(self.now_s, new, cached) > limit_s;
        // A queue too long for the shortest prompt is too long for every other: one answer for all
        // the turns held at that time, kept until the queues change.
        let (new, cached) = Self::prefill_split(s);
        late(1, 0) || late(new, cached)
    }

    /// Mean context of the turns in flight with this one added. Only turns in flight are in
    /// the decode batch; idle seats' context (in TOTAL) is not.
    fn mean_context(&self, s: &Session) -> u64 {
        let (tokens, in_flight) = self.table.tier_loads().values().fold((0, 0), |(t, n), l| {
            (t + l.in_flight_tokens, n + l.in_flight)
        });
        (tokens + s.turn_tokens()) / (in_flight + 1)
    }

    /// The turn's prefill: its input less the best cached prefix, and that prefix.
    pub(crate) fn prefill_split(s: &Session) -> (u64, u64) {
        let isl = s.pending_isl.max(1);
        let cached = s.pending_cached.min(isl - 1);
        (isl - cached, cached)
    }

    fn compute_check(&self, s: &Session) -> Result<(), HoldReason> {
        let cb = &self.config.admission.checks.compute_budget;
        let Some(forecast) = self.forecast else {
            return Ok(());
        };
        if let Some(ttft) = self.config.service_level(&s.class).and_then(|l| l.ttft()) {
            let (new, cached) = Self::prefill_split(s);
            let forecast_s =
                forecast.queue.ttft_s(self.now_s, new, cached) + self.decode_queue_wait_s(s);
            let target_s = ttft.as_secs_f64();
            let limit_s = OWN_TTFT_MARGIN * target_s;
            // The TTFT floor: a turn whose own
            // prefill alone, on an idle fleet, is over the target is a certain miss. Waiting
            // cannot help it, so it is not held here; held, it would block every later session.
            let certain_miss = || forecast.queue.alone_ttft_s(new, cached) > target_s;
            if forecast_s > limit_s && !certain_miss() {
                return Err(HoldReason::Ttft {
                    forecast_s,
                    limit_s,
                });
            }
        }
        let Some(itl_s) = self.tightest_itl_s() else {
            return Ok(());
        };
        let limit_s = cb.decode_headroom * itl_s;
        let workers = u64::from(self.pool.decode_workers.max(1));
        let context = self.mean_context(s);
        let batch = self
            .pool
            .decode_batch
            .map(u64::from)
            .unwrap_or_else(|| self.table.tier_loads().values().map(|l| l.in_flight).sum());
        let per_worker = (batch + 1).div_ceil(workers);
        let step_s = forecast.fitted.decode_s(per_worker, context);
        let full = self
            .worker_room(&s.class)
            .map_or(step_s > limit_s, |(now, cap)| now + 1 > cap);
        if full {
            return Err(HoldReason::Decode { step_s, limit_s });
        }
        if !self.under_floor(&s.tier)
            && !self.config.cap_exempt(&s.tier)
            && !self.filler_held_by_turn(s)
        {
            // Each class's seats at its own measured duty,
            // plus this session at its class's, against the batch the ITL allows.
            let batch = forecast
                .fitted
                .max_batch(context, limit_s, MAX_BATCH_PER_WORKER);
            let room = self.worker_room(&s.class);
            let cap = room.map_or(batch.saturating_mul(workers), |(_, cap)| cap) as f64;
            // A target class's seats leave the filler's out, as its turns do.
            let counts = |c: &str| {
                self.worker_limits
                    .is_none_or(|w| w.is_filler(&s.class) || !w.is_filler(c))
            };
            let duty = |c: &str| self.duty.get(c).copied().unwrap_or(0.5).max(MIN_DUTY);
            let pred: f64 = self
                .table
                .class_loads()
                .iter()
                .filter(|(c, _)| counts(c))
                .map(|(c, l)| l.seats as f64 * duty(c))
                .sum();
            let pred_with = pred + duty(&s.class);
            if pred_with > cap {
                return Err(HoldReason::LiveCap { pred_with, cap });
            }
        }
        Ok(())
    }

    /// The prefill workers' time in the rate rule's window, s.
    fn prefill_window_s(&self) -> f64 {
        self.prefill_workers.max(1) as f64 * RATE_WINDOW_S
    }

    /// The share of the prefill workers' time that `class` and the classes above it took in the
    /// rate rule's window.
    pub fn prefill_use(&self, class: &str) -> f64 {
        self.meter.used_s(self.config.class_rank(class)) / self.prefill_window_s()
    }

    /// The prefill rate rule ([`crate::config::RateRule`]).
    fn rate_check(&self, s: &Session) -> Result<(), HoldReason> {
        let rr = &self.config.admission.checks.compute_budget.rate_rule;
        let (Some(forecast), Some(&cap)) = (self.forecast, rr.thresholds.get(&s.class)) else {
            return Ok(());
        };
        if self.config.cap_exempt(&s.tier) || self.under_floor(&s.tier) {
            return Ok(());
        }
        let (new, cached) = Self::prefill_split(s);
        let own_s = forecast.fitted.prefill_s(new, cached);
        if self
            .config
            .service_level(&s.class)
            .and_then(|l| l.ttft())
            .is_some_and(|t| own_s > t.as_secs_f64())
        {
            return Ok(());
        }
        let used = self.prefill_use(&s.class);
        let own = own_s / self.prefill_window_s();
        if used + own <= cap || used <= 0.5 * cap {
            return Ok(());
        }
        Err(HoldReason::PrefillRate { used, own, cap })
    }

    /// A `protect` tier's own seat cap: a new top-level session seats only while the tier's
    /// seats stay within it. A tier under its floor seats regardless; a subagent rides its
    /// parent's seat.
    fn protect_cap_check(&self, s: &Session) -> Result<(), HoldReason> {
        let Some(&cap) = self.protect_caps.get(&s.tier) else {
            return Ok(());
        };
        let full = crate::fairness::at_own_cap(self.config, self.table, self.protect_caps, &s.tier);
        if s.on_parent() || !full {
            return Ok(());
        }
        let seats = self.table.tier_load(&s.tier).seats;
        Err(HoldReason::ProtectCap { seats, cap })
    }

    /// Whether `tokens` more KV fit beside everything booked, reserves and order aside
    /// (reported only: a refusal with room free).
    pub fn has_room(&self, tokens: u64) -> bool {
        let ((hot, total), (hot_cap, total_cap)) = (self.table.booked(), self.caps());
        hot.saturating_add(tokens) <= hot_cap && total.saturating_add(tokens) <= total_cap
    }

    /// Whether `s`'s KV fits now, order and the other checks aside (for
    /// `fit_at_limit`).
    pub fn kv_fit(&self, s: &Session) -> Result<(), HoldReason> {
        self.kv_check(s)
    }

    /// Whether `s` may take a seat now, order aside.
    pub fn seat_check(&self, s: &Session) -> Result<(), HoldReason> {
        self.protect_cap_check(s)?;
        self.kv_check(s)?;
        self.rate_check(s)?;
        self.compute_check(s)
    }
}

#[cfg(test)]
mod tests {
    use tokio::time::Instant;

    use super::*;
    use crate::config::Preset;
    use crate::config::tests::m1;
    use crate::session::SeatState;
    use crate::session::tests::session;

    static NO_CAPS: BTreeMap<String, f64> = BTreeMap::new();
    static NO_DUTY: BTreeMap<String, f64> = BTreeMap::new();
    static NO_METER: PrefillMeter = PrefillMeter {
        events: std::collections::VecDeque::new(),
        by_rank: Vec::new(),
        next_id: 0,
    };

    fn pool(hbm: u64, dram: u64) -> PoolSnapshot {
        PoolSnapshot {
            hot_hbm_tokens: hbm,
            total_hbm_tokens: hbm,
            // The DRAM tier copies HBM, so it is the larger tier: TOTAL is `hbm + dram`.
            total_dram_tokens: if dram > 0 { hbm + dram } else { 0 },
            decode_workers: 2,
            decode_batch: None,
            decode_active: None,
            used_tokens: None,
        }
    }

    /// A pool with room for any booking, for tests of the other checks.
    fn huge_pool() -> PoolSnapshot {
        pool(1 << 50, 0)
    }

    /// `seated_at_risk` with gold's standard pair short, so gold keeps its reserve.
    fn gold_short(c: &SessionSchedulerConfig) -> [(usize, String); 1] {
        [(c.shed_rank("gold"), "standard".to_owned())]
    }

    fn inputs<'a>(
        config: &'a SessionSchedulerConfig,
        table: &'a SessionTable,
        pool: PoolSnapshot,
        forecast: Option<&'a Forecast>,
    ) -> SeatInputs<'a> {
        SeatInputs {
            config,
            table,
            pool,
            forecast,
            duty: &NO_DUTY,
            meter: &NO_METER,
            prefill_workers: 1,
            at_risk: None,
            seated_at_risk: &[],
            protect_caps: &NO_CAPS,
            yield_level: 0.0,
            decode_turn_s: 0.0,
            decode_slots: None,
            worker_limits: None,
            now_s: 0.0,
        }
    }

    fn kv_only() -> SessionSchedulerConfig {
        let mut c = m1();
        c.admission.checks.compute_budget.step_table = None;
        c.admission.checks.kv_aware.total_headroom = 1.0;
        // No reserves or floors unless a test sets them.
        for t in c.admission.tenant_tiers.values_mut() {
            t.kv_reserve = 0.0;
            t.floor_seats = 0;
            t.gate_share = 1.0;
        }
        c
    }

    fn seat(table: &mut SessionTable, id: &str, tier: &str, ctx: u64, in_flight: bool) {
        let mut s = session(id, tier, Instant::now(), ctx);
        s.state = SeatState::Seated;
        s.in_flight = u32::from(in_flight);
        table.insert(s);
    }

    #[test]
    fn the_meter_reprices_an_entry_in_place_and_expires_the_new_cost() {
        let mut m = PrefillMeter::default();
        let a = m.add(0.0, 0, 100.0).unwrap();
        m.add(10.0, 1, 50.0);
        m.reprice(a, 30.0);
        assert_eq!((m.at(0), m.at(1), m.total_s()), (30.0, 50.0, 80.0));
        m.expire(605.0, 600.0);
        assert_eq!((m.at(0), m.total_s()), (0.0, 50.0));
        m.reprice(a, 500.0);
        assert_eq!(m.total_s(), 50.0, "out of the window: left alone");
        assert_eq!(m.add(20.0, 0, 0.0), None);
    }

    #[test]
    fn hot_and_total_budgets_bind() {
        let c = kv_only();
        let mut table = SessionTable::new(64);
        seat(&mut table, "busy", "silver", 600, true);
        seat(&mut table, "idle", "silver", 200, false);
        let t0 = Instant::now();
        // HOT cap 900 of 1000 HBM; 600 in flight. TOTAL 2000 with DRAM, 800 booked.
        let i = inputs(&c, &table, pool(1000, 1000), None);
        assert!(i.seat_check(&session("a", "silver", t0, 300)).is_ok());
        assert!(matches!(
            i.seat_check(&session("b", "silver", t0, 301)),
            Err(HoldReason::KvBudget { hot_room: 300, .. })
        ));
        // TOTAL: HBM 1000 with no DRAM, 800 booked: 200 left.
        let i = inputs(&c, &table, pool(1000, 0), None);
        assert!(i.seat_check(&session("c", "silver", t0, 200)).is_ok());
        assert!(matches!(
            i.seat_check(&session("d", "silver", t0, 201)),
            Err(HoldReason::KvBudget {
                total_room: 200,
                ..
            })
        ));
        // With DRAM in TOTAL the same session fits.
        let i = inputs(&c, &table, pool(1000, 1000), None);
        assert!(i.seat_check(&session("d", "silver", t0, 201)).is_ok());
    }

    /// Seated context books TOTAL (HBM plus DRAM), and HBM gates only turns in
    /// flight. Idle seats whose context adds up to all of HBM leave HOT free, so a new session
    /// seats while TOTAL has room; with a TOTAL on HBM alone it would not.
    #[test]
    fn a_session_seats_while_total_has_room_even_with_hbm_full_of_parked_context() {
        let c = kv_only();
        let mut table = SessionTable::new(64);
        for n in 0..5 {
            seat(&mut table, &format!("parked{n}"), "silver", 200, false);
        }
        assert_eq!(table.booked(), (0, 1000), "parked context: TOTAL only");
        let t0 = Instant::now();
        // HBM 1000 (HOT cap 900, nothing in flight), DRAM 4000: TOTAL 5000, 1000 booked.
        let i = inputs(&c, &table, pool(1000, 4000), None);
        assert!(i.seat_check(&session("new", "silver", t0, 500)).is_ok());
        // Its turn in flight books HBM: HOT has 400 of its 900 left for the next turn.
        seat(&mut table, "new", "silver", 500, true);
        assert_eq!(table.booked(), (500, 1500));
        let i = inputs(&c, &table, pool(1000, 4000), None);
        assert!(i.seat_check(&session("next", "silver", t0, 400)).is_ok());
        assert!(matches!(
            i.seat_check(&session("big", "silver", t0, 401)),
            Err(HoldReason::KvBudget { hot_room: 400, .. })
        ));
    }

    #[test]
    fn a_tiers_gate_share_caps_its_hot_booking() {
        let mut c = kv_only();
        c.admission
            .tenant_tiers
            .get_mut("bronze")
            .unwrap()
            .gate_share = 0.25;
        let table = SessionTable::new(64);
        let t0 = Instant::now();
        // HOT 900: bronze may book up to .25 of it, gold and silver all of it.
        let i = inputs(&c, &table, pool(1000, 1000), None);
        assert!(i.seat_check(&session("b", "bronze", t0, 225)).is_ok());
        assert!(i.seat_check(&session("b", "bronze", t0, 226)).is_err());
        assert!(i.seat_check(&session("s", "silver", t0, 900)).is_ok());
    }

    #[test]
    fn a_tiers_unused_reserve_is_kept_from_the_others() {
        let mut c = kv_only();
        c.admission.tenant_tiers.get_mut("gold").unwrap().kv_reserve = 0.3;
        let mut table = SessionTable::new(64);
        let t0 = Instant::now();
        let short = gold_short(&c);
        let mut i = inputs(&c, &table, pool(1000, 0), None);
        i.seated_at_risk = &short;
        // HOT 900, gold keeps 270: silver sees 630.
        assert!(i.seat_check(&session("s", "silver", t0, 630)).is_ok());
        assert!(i.seat_check(&session("s", "silver", t0, 631)).is_err());
        assert!(i.seat_check(&session("g", "gold", t0, 900)).is_ok());
        // Gold using its reserve frees the others from keeping it.
        seat(&mut table, "g1", "gold", 270, true);
        let mut i = inputs(&c, &table, pool(1000, 0), None);
        i.seated_at_risk = &short;
        assert!(i.seat_check(&session("s", "silver", t0, 630)).is_ok());
    }

    /// Gold's unused reserve is kept from silver only while gold
    /// is short: a gold waiter with a request, or a gold pair at risk (share loop or seated).
    #[test]
    fn a_need_driven_reserve_is_kept_only_while_its_tier_is_short() {
        let mut c = kv_only();
        c.admission.tenant_tiers.get_mut("gold").unwrap().kv_reserve = 0.3;
        let t0 = Instant::now();
        let silver = session("s", "silver", t0, 10);
        let mut table = SessionTable::new(64);
        // Gold not short: nothing kept, and silver sees the whole HOT 900.
        let i = inputs(&c, &table, pool(1000, 0), None);
        assert_eq!(i.reserve_from(&silver), (0, 0));
        assert!(i.seat_check(&session("s", "silver", t0, 900)).is_ok());
        // Gold pair at risk (share loop): HOT 270 and TOTAL 300 kept.
        let mut i = inputs(&c, &table, pool(1000, 0), None);
        i.at_risk = Some((c.shed_rank("gold"), "gold".into(), "standard".into()));
        assert_eq!(i.reserve_from(&silver), (270, 300));
        // Silver at risk does not keep gold's reserve.
        i.at_risk = Some((c.shed_rank("silver"), "silver".into(), "standard".into()));
        assert_eq!(i.reserve_from(&silver), (0, 0));
        // A gold seated pair at risk keeps it.
        let seated = [(c.shed_rank("gold"), "standard".to_owned())];
        let mut i = inputs(&c, &table, pool(1000, 0), None);
        i.seated_at_risk = &seated;
        assert_eq!(i.reserve_from(&silver), (270, 300));
        // A gold waiter with a request keeps it; an away one does not.
        let mut g = session("gw", "gold", t0, 10);
        g.state = SeatState::Lobby;
        g.away = true;
        table.insert(g);
        let i = inputs(&c, &table, pool(1000, 0), None);
        assert_eq!(i.reserve_from(&silver), (0, 0));
        table.update("gw", |x| x.away = false);
        let i = inputs(&c, &table, pool(1000, 0), None);
        assert_eq!(i.reserve_from(&silver), (270, 300));
        assert!(i.seat_check(&session("s", "silver", t0, 631)).is_err());
    }

    /// Gold on `share`: no tier is exempt from the caps.
    fn no_protect(c: &mut SessionSchedulerConfig) {
        c.admission
            .fairness
            .within_tier
            .get_mut("gold")
            .unwrap()
            .preset = Preset::Share;
    }

    fn best_effort(id: &str, t0: Instant, ctx: u64) -> Session {
        let mut b = session(id, "bronze", t0, ctx);
        b.class = "best_effort".into();
        b
    }

    fn m1_forecast(c: &SessionSchedulerConfig) -> Forecast {
        let cb = &c.admission.checks.compute_budget;
        Forecast::new(cb.step_table.clone().unwrap(), cb.queue_model.clone())
    }

    /// `forecast` with one prefill worker holding `n` requests of 8,192 new tokens each.
    fn behind(forecast: &Forecast, n: u32) -> Forecast {
        let worker = dynamo_kv_router::plugins::request_classifier::WorkerWithDpRank::new(1, 0);
        let mut f = forecast.clone();
        f.queue.set_workers(&[worker]);
        for i in 0..n {
            f.queue.sent(&format!("q{i}"), worker, 8_192, 0, 0, 0.0);
        }
        f
    }

    /// Under the unit policy, as is, bronze seats on an idle cluster. The tier reserve
    /// keeps gold's `kv_reserve` as a share of the session's tier's hot cap (its gate share of
    /// HOT), and counts gold's use within the session's class only.
    #[test]
    fn bronze_seats_on_an_idle_cluster_under_m1() {
        let c = m1();
        let forecast = m1_forecast(&c);
        let table = SessionTable::new(64);
        let t0 = Instant::now();
        // HBM 1M, DRAM 4M: HOT .9 x 1M, TOTAL .95 x 4M. Gold is not short and keeps nothing.
        let pool = PoolSnapshot {
            total_dram_tokens: 4_000_000,
            ..pool(1_000_000, 0)
        };
        let mut i = inputs(&c, &table, pool, Some(&forecast));
        assert!(i.seat_check(&best_effort("b", t0, 10_000)).is_ok());
        let held = |i: &SeatInputs<'_>, need, total_room| {
            assert!(i.kv_fit(&best_effort("b", t0, need - 1)).is_ok());
            assert_eq!(
                i.kv_fit(&best_effort("b", t0, need)),
                Err(HoldReason::KvBudget {
                    need,
                    hot_room: need - 1,
                    total_room,
                })
            );
        };
        held(&i, 900_001, 3_800_000);
        // Gold short: it keeps .3 of bronze's gate share (.25) of HOT and .3 of TOTAL.
        let short = gold_short(&c);
        i.seated_at_risk = &short;
        held(&i, 832_501, 2_660_000);
    }

    /// Gold's reserve still protects gold: a silver (standard) session sees gold's unused .3
    /// of its cap kept, which shrinks as gold books; bronze keeps .3 of its gate share (gold books
    /// nothing in best_effort) and sees gold's load in the global booking; gold keeps nothing
    /// for itself.
    #[test]
    fn gold_reserve_protects_gold_within_each_class() {
        let mut c = kv_only();
        let tiers = &mut c.admission.tenant_tiers;
        tiers.get_mut("gold").unwrap().kv_reserve = 0.3;
        tiers.get_mut("bronze").unwrap().gate_share = 0.25;
        let mut table = SessionTable::new(64);
        let t0 = Instant::now();
        let short = gold_short(&c);
        // DRAM so TOTAL never binds. HOT 900. Silver: 900 - 270 = 630. Bronze: 900 - .3 x 225 =
        // 833.
        let mut i = inputs(&c, &table, pool(1000, 10_000), None);
        i.seated_at_risk = &short;
        assert!(i.kv_fit(&session("s", "silver", t0, 630)).is_ok());
        assert!(i.kv_fit(&session("s", "silver", t0, 631)).is_err());
        assert!(i.kv_fit(&best_effort("b", t0, 833)).is_ok());
        assert!(i.kv_fit(&best_effort("b", t0, 834)).is_err());
        assert!(i.kv_fit(&session("g", "gold", t0, 900)).is_ok());
        // Gold books 200 in flight: silver's kept part falls to 70 (900 - 200 - 70 = 630);
        // bronze still keeps 67 and sees the 200 booked (900 - 200 - 67 = 633).
        seat(&mut table, "g1", "gold", 200, true);
        let mut i = inputs(&c, &table, pool(1000, 10_000), None);
        i.seated_at_risk = &short;
        assert!(i.kv_fit(&session("s", "silver", t0, 630)).is_ok());
        assert!(i.kv_fit(&session("s", "silver", t0, 631)).is_err());
        assert!(i.kv_fit(&best_effort("b", t0, 633)).is_ok());
        assert!(i.kv_fit(&best_effort("b", t0, 634)).is_err());
        // Gold's own turns keep nothing for gold: 900 - 200.
        assert!(i.kv_fit(&session("g", "gold", t0, 700)).is_ok());
        assert!(i.kv_fit(&session("g", "gold", t0, 701)).is_err());
    }

    /// The floors' reserve counts a tier's floor and waiters within the session's
    /// class: silver's floor keeps room from a standard session, while a best_effort session
    /// keeps silver's waiters once, as waiters of a higher class ahead.
    #[test]
    fn a_floor_keeps_room_within_its_class_and_higher_waiters_count_once() {
        let mut c = kv_only();
        c.admission
            .tenant_tiers
            .get_mut("silver")
            .unwrap()
            .floor_seats = 2;
        let mut table = SessionTable::new(64);
        let t0 = Instant::now();
        table.insert(session("w1", "silver", t0, 200));
        table.insert(session("w2", "silver", t0, 200));
        let i = inputs(&c, &table, pool(1000, 0), None);
        // Gold (standard): two silver waiters' floor room, 900 - 400.
        assert!(i.kv_fit(&session("g", "gold", t0, 500)).is_ok());
        assert!(i.kv_fit(&session("g", "gold", t0, 501)).is_err());
        // Bronze (best_effort): the same two waiters, once, as standard waiters ahead.
        assert!(i.kv_fit(&best_effort("b", t0, 500)).is_ok());
        assert!(matches!(
            i.kv_fit(&best_effort("b", t0, 501)),
            Err(HoldReason::KvBudget { hot_room: 500, .. })
        ));
    }

    #[test]
    fn total_headroom_caps_the_total_budget() {
        let mut c = kv_only();
        c.admission.checks.kv_aware.total_headroom = 0.95;
        let table = SessionTable::new(64);
        let t0 = Instant::now();
        // TOTAL .95 x 2000 = 1900; HOT 900 binds a turn first, so seat context.
        let mut table2 = SessionTable::new(64);
        seat(&mut table2, "idle", "silver", 1_100, false);
        let i = inputs(&c, &table2, pool(1000, 1000), None);
        assert!(i.kv_fit(&session("a", "silver", t0, 800)).is_ok());
        assert!(matches!(
            i.kv_fit(&session("b", "silver", t0, 801)),
            Err(HoldReason::KvBudget {
                total_room: 800,
                ..
            })
        ));
        let i = inputs(&c, &table, pool(1000, 1000), None);
        assert_eq!(i.caps(), (900, 1900));

        // Disagg: HOT is the decode pool's HBM, TOTAL the larger of the prefill pool's HBM and
        // DRAM, never one side's HBM with the other's DRAM nor a sum of both sides.
        let disagg = PoolSnapshot {
            hot_hbm_tokens: 400,
            total_hbm_tokens: 1000,
            total_dram_tokens: 3000,
            ..pool(0, 0)
        };
        let i = inputs(&c, &table, disagg, None);
        assert_eq!(i.caps(), (360, 2850));
        let i = inputs(&c, &table, pool(1000, 0), None);
        assert_eq!(i.caps().1, 950, "no DRAM tier: HBM");

        // `shared_pool`: TOTAL's room is the larger of the prefill HBM and the one pool figure;
        // per-worker DRAM is not counted. HOT unchanged.
        c.admission.checks.kv_aware.shared_pool = Some(crate::config::SharedPool {
            capacity_tokens: 5000,
            load_tokens_per_s: 50_000.0,
        });
        let i = inputs(&c, &table, disagg, None);
        assert_eq!(
            i.caps(),
            (360, 4750),
            "max(HBM 1000, pool 5000) x .95, DRAM 3000 ignored"
        );
        // A pool smaller than the workers' own DRAM still books the pool, not that DRAM.
        c.admission.checks.kv_aware.shared_pool = Some(crate::config::SharedPool {
            capacity_tokens: 2000,
            load_tokens_per_s: 50_000.0,
        });
        let i = inputs(&c, &table, disagg, None);
        assert_eq!(
            i.caps(),
            (360, 1900),
            "max(HBM 1000, pool 2000) x .95, DRAM 3000 ignored"
        );
    }

    #[test]
    fn a_tier_under_its_floor_keeps_room_for_its_waiters() {
        let mut c = kv_only();
        c.admission
            .tenant_tiers
            .get_mut("silver")
            .unwrap()
            .floor_seats = 2;
        let mut table = SessionTable::new(64);
        let t0 = Instant::now();
        table.insert(session("w1", "silver", t0, 200));
        table.insert(session("w2", "silver", t0, 200));
        table.insert(session("w3", "silver", t0, 200));
        let i = inputs(&c, &table, pool(1000, 0), None);
        // Two silver waiters' room (400) is kept from bronze: 500 left of HOT 900.
        assert!(i.seat_check(&session("b", "bronze", t0, 500)).is_ok());
        assert!(i.seat_check(&session("b", "bronze", t0, 501)).is_err());
    }

    #[test]
    fn the_forecast_prices_the_cached_prefix_and_counts_only_turns_in_flight_for_context() {
        let forecast = m1_forecast(&m1());
        let c = kv_only();
        // Idle seats book TOTAL, but only the turn in flight is in the batch.
        let mut table = SessionTable::new(64);
        for n in 0..10 {
            seat(&mut table, &format!("idle{n}"), "silver", 1_000_000, false);
        }
        seat(&mut table, "busy", "silver", 1_000, true);
        let t0 = Instant::now();
        let i = inputs(&c, &table, pool(100_000_000, 0), Some(&forecast));
        assert_eq!(i.mean_context(&session("a", "silver", t0, 1_000)), 1_000);
        // A 150k-token turn prefills under the 8 s target from scratch; behind 30 requests its
        // forecast passes 1.2 x 8 s and it waits. Alone, with all but 1,000 tokens cached on a
        // worker its own prefill is about .1 s and it seats.
        let queued = behind(&forecast, 30);
        let mut i = i;
        i.forecast = Some(&queued);
        let mut long = session("a", "silver", t0, 150_000);
        let cold = forecast.queue.ttft_s(0.0, 150_000, 0);
        assert!(cold < 8.0, "{cold}");
        assert!(matches!(i.seat_check(&long), Err(HoldReason::Ttft { .. })));
        i.forecast = Some(&forecast);
        long.pending_cached = 149_000;
        let warm = forecast.queue.ttft_s(0.0, 1_000, 149_000);
        assert!(warm < 0.2, "{warm}");
        assert!(i.seat_check(&long).is_ok(), "{:?}", i.seat_check(&long));
    }

    fn compute_only() -> (SessionSchedulerConfig, Forecast) {
        let forecast = m1_forecast(&m1());
        (kv_only(), forecast)
    }

    /// A turn whose own prefill on an idle fleet is already over its
    /// class's TTFT target is a certain miss. Waiting cannot help it, so the TTFT check lets it
    /// through, under load too (case 0's 934k-token cold first turn, forecast 37 s against
    /// 12 s, held the head of the lobby for the whole run).
    #[test]
    fn a_certain_miss_is_not_held_on_its_own_ttft() {
        let (c, forecast) = compute_only();
        let queued = behind(&forecast, 50);
        let table = SessionTable::new(64);
        let t0 = Instant::now();
        let huge = session("a", "silver", t0, 934_528);
        assert!(forecast.queue.ttft_s(0.0, 934_527, 0) > 12.0);
        let mut i = inputs(&c, &table, pool(100_000_000, 0), Some(&forecast));
        assert!(i.seat_check(&huge).is_ok(), "{:?}", i.seat_check(&huge));
        i.forecast = Some(&queued);
        assert!(i.seat_check(&huge).is_ok(), "{:?}", i.seat_check(&huge));
        // Own prefill over the 8 s target on an idle fleet: a certain miss, so load does not
        // hold it.
        let over_target = session("b", "silver", t0, 300_000);
        let own = forecast.queue.ttft_s(0.0, 299_999, 0);
        assert!(own > 8.0, "{own}");
        assert!(i.seat_check(&over_target).is_ok());
    }

    /// A turn that meets its target on an idle fleet is no certain miss: under load it waits
    /// for the load to drop, and seats once it has.
    #[test]
    fn a_turn_that_meets_ttft_once_load_drops_still_waits() {
        let (c, forecast) = compute_only();
        let table = SessionTable::new(64);
        let t0 = Instant::now();
        let s = session("a", "silver", t0, 100_000);
        assert!(forecast.queue.ttft_s(0.0, 99_999, 0) < 8.0);
        let mut i = inputs(&c, &table, pool(100_000_000, 0), Some(&forecast));
        let queued = behind(&forecast, 50);
        i.forecast = Some(&queued);
        assert!(matches!(i.seat_check(&s), Err(HoldReason::Ttft { .. })));
        i.forecast = Some(&forecast);
        assert!(i.seat_check(&s).is_ok());
    }

    /// While no worker limit is known, the decode cap is the engines' slots: a tier without a
    /// target waits past them (the larger of the plugin's turns and the engines' own count),
    /// a tier with one goes, and every turn's forecast carries the wait for a slot.
    #[test]
    fn without_worker_limits_the_decode_cap_is_the_engines_slots() {
        let c = kv_only();
        let mut table = SessionTable::new(64);
        for n in 0..4 {
            seat(&mut table, &format!("s{n}"), "silver", 1000, true);
        }
        let (gold, bronze) = (session("g", "gold", Instant::now(), 1000), filler_session());
        let mut i = inputs(&c, &table, pool(10_000_000, 0), None);
        i.decode_turn_s = 20.0;
        assert!(i.decode_cap_check(&bronze).is_ok(), "no limit known");
        i.decode_slots = Some(5);
        assert!(i.decode_cap_check(&bronze).is_ok());
        assert_eq!(i.decode_queue_wait_s(&gold), 0.0);
        i.decode_slots = Some(4);
        let full = |in_flight| {
            Err(HoldReason::DecodeCap(DecodeRoom {
                in_flight,
                cap: 4,
                bound: DecodeCapBound::MaxNumSeqs,
            }))
        };
        assert_eq!(i.decode_cap_check(&bronze), full(4));
        assert!(i.decode_cap_check(&gold).is_ok());
        // This turn is one over: one slot's wait, a 20 s turn over 4 slots.
        assert!((i.decode_queue_wait_s(&gold) - 5.0).abs() < 1e-9);
        i.pool.decode_active = Some(7);
        assert_eq!(i.decode_cap_check(&bronze), full(7));
        assert!((i.decode_queue_wait_s(&gold) - 20.0).abs() < 1e-9);
        i.decode_turn_s = 0.0;
        assert_eq!(i.decode_queue_wait_s(&gold), 0.0, "no turn has ended yet");
    }

    /// A gold family over its share is held on a pool full of turns placed on the decode
    /// workers, not on turns only sent.
    #[test]
    fn a_target_family_is_held_on_placed_turns_not_on_sent_ones() {
        use crate::worker_limits::{Batches, Demand, WorkerLimits};
        let loads = |placed: u64| {
            [1, 2].map(|id| crate::inputs::DecodeRankLoad {
                worker: dynamo_kv_router::plugins::request_classifier::WorkerWithDpRank::new(id, 0),
                kv_tokens: None,
                slots: None,
                classes: vec![
                    (Some("standard".to_owned()), placed),
                    (Some("best_effort".to_owned()), 1),
                ],
            })
        };
        let demand = Demand {
            batches: Batches {
                target: 3,
                shared: 3,
                open: 6,
            },
            context: 1,
            filler_context: 1,
            kv_share: 1.0,
            target_wanted: 6,
            filler_wanted: 0,
        };
        let mut table = SessionTable::new(64);
        for n in 0..6 {
            let mut s = session(&format!("g{n}"), "gold", Instant::now(), 1000);
            s.state = SeatState::Seated;
            s.in_flight = 1;
            table.insert(s);
        }
        // Six sent turns fill the limit of 6 whatever the workers hold.
        for (placed, held) in [(1, false), (3, true)] {
            let mut c = kv_only();
            no_protect(&mut c);
            for t in c.admission.tenant_tiers.values_mut() {
                t.floor_seats = 0;
            }
            let forecast = m1_forecast(&m1());
            let mut limits = WorkerLimits::new("best_effort".to_owned(), "standard".to_owned());
            limits.step(0.0, &loads(placed), demand);
            assert_eq!(limits.target_placed(), 2 * placed);
            let mut i = inputs(&c, &table, pool(10_000_000, 0), Some(&forecast));
            i.worker_limits = Some(&limits);
            let got = i.family_check(table.get("g0").unwrap());
            assert_eq!(got.is_err(), held, "placed {placed}: {got:?}");
        }
    }

    /// Two decode workers: 3 turns on the shared one (4 for a
    /// target turn), 6 on the one filler has alone.
    fn worker_limits() -> crate::worker_limits::WorkerLimits {
        use crate::worker_limits::{Batches, Demand, WorkerLimits};
        let mut limits = WorkerLimits::new("best_effort".to_owned(), "standard".to_owned());
        let loads = [1, 2].map(|id| crate::inputs::DecodeRankLoad {
            worker: dynamo_kv_router::plugins::request_classifier::WorkerWithDpRank::new(id, 0),
            kv_tokens: None,
            slots: None,
            classes: Vec::new(),
        });
        let demand = Demand {
            batches: Batches {
                target: 4,
                shared: 3,
                open: 6,
            },
            context: 1,
            filler_context: 1,
            kv_share: 1.0,
            target_wanted: 2,
            filler_wanted: 100,
        };
        limits.step(0.0, &loads, demand);
        assert_eq!((limits.filler_total(), limits.target_total()), (9, 6));
        limits
    }

    /// A seated best-effort bronze session, with a turn in flight or idle.
    fn seat_filler(table: &mut SessionTable, id: &str, in_flight: bool) {
        let mut b = session(id, "bronze", Instant::now(), 1000);
        b.class = "best_effort".into();
        b.state = SeatState::Seated;
        b.in_flight = u32::from(in_flight);
        table.insert(b);
    }

    fn filler_session() -> Session {
        let mut b = session("b", "bronze", Instant::now(), 1000);
        b.class = "best_effort".into();
        b
    }

    /// Filler counts every turn against the sum of the workers' limits, a target class only
    /// the target classes' turns; the engines' slots no longer matter. In the decode cap and the
    /// decode check.
    #[test]
    fn filler_counts_room_per_worker_and_target_turns_count_their_own() {
        let mut c = kv_only();
        for t in c.admission.tenant_tiers.values_mut() {
            t.floor_seats = 0;
        }
        let forecast = m1_forecast(&m1());
        let limits = worker_limits();
        let (silver, bronze) = (
            session("s", "silver", Instant::now(), 1000),
            filler_session(),
        );
        let mut table = SessionTable::new(64);
        for n in 0..2 {
            seat(&mut table, &format!("s{n}"), "silver", 1000, true);
        }
        for n in 0..6 {
            seat_filler(&mut table, &format!("b{n}"), true);
        }
        let duty = BTreeMap::from([
            ("standard".to_owned(), 1.0),
            ("best_effort".to_owned(), 1.0),
        ]);
        // (decode cap, decode check) lets one more turn of `s` go. Silver has a target, so the cap
        // never holds it.
        let go = |table: &SessionTable, s: &Session| {
            let ask = |cap: bool| {
                let mut i = inputs(&c, table, pool(10_000_000, 0), Some(&forecast));
                i.worker_limits = Some(&limits);
                i.decode_slots = Some(1);
                i.duty = &duty;
                if cap {
                    i.decode_cap_check(s)
                } else {
                    i.compute_check(s)
                }
            };
            [ask(true), ask(false)]
        };
        // 8 in flight, 2 of them silver: bronze has one turn left of 9, silver four of 6.
        assert!(go(&table, &bronze).iter().all(Result::is_ok));
        assert!(go(&table, &silver).iter().all(Result::is_ok));
        // 9 in flight: bronze is full. Silver does not see bronze's turns.
        seat_filler(&mut table, "b6", true);
        let [cap, decode] = go(&table, &bronze);
        assert!(matches!(
            cap,
            Err(HoldReason::DecodeCap(DecodeRoom {
                in_flight: 9,
                cap: 9,
                bound: DecodeCapBound::Forecast,
            }))
        ));
        assert!(matches!(decode, Err(HoldReason::Decode { .. })));
        assert!(go(&table, &silver).iter().all(Result::is_ok));
        // 6 silver: silver is full at both workers' shared limit.
        for n in 2..6 {
            seat(&mut table, &format!("s{n}"), "silver", 1000, true);
        }
        let [cap, decode] = go(&table, &silver);
        assert!(cap.is_ok());
        assert!(matches!(decode, Err(HoldReason::Decode { .. })));
    }

    /// After a drop in load the turns per seat still read the busy spell while
    /// the workers' limits follow the turns there are, and the live cap held bronze for two
    /// minutes beside idle workers. A filler session whose every turn the decode cap holds is not
    /// held by the live cap; silver is, and so is filler the decode cap does not hold.
    #[test]
    fn the_live_cap_leaves_filler_to_the_decode_cap() {
        let mut c = kv_only();
        for t in c.admission.tenant_tiers.values_mut() {
            t.floor_seats = 0;
        }
        let forecast = m1_forecast(&m1());
        // 20 bronze and 10 silver seats, 2 of each with a turn, at the busy spell's duty.
        let mut table = SessionTable::new(64);
        for n in 0..20 {
            seat_filler(&mut table, &format!("b{n}"), n < 2);
        }
        for n in 0..10 {
            seat(&mut table, &format!("s{n}"), "silver", 1000, n < 2);
        }
        let duty = BTreeMap::from([
            ("standard".to_owned(), 1.0),
            ("best_effort".to_owned(), 1.0),
        ]);
        let silver = session("s", "silver", Instant::now(), 1000);
        let limits = worker_limits();
        let live = |s: &Session| {
            let mut i = inputs(&c, &table, pool(10_000_000, 0), Some(&forecast));
            i.worker_limits = Some(&limits);
            i.duty = &duty;
            match i.compute_check(s) {
                Ok(()) => false,
                Err(HoldReason::LiveCap { .. }) => true,
                Err(e) => panic!("{e:?}"),
            }
        };
        assert!(!live(&filler_session()));
        assert!(live(&silver));
    }

    /// The engines' own count holds filler too, and the family cap reads the same room.
    #[test]
    fn worker_room_reads_the_engines_count_and_the_family_cap_reads_it() {
        let mut c = kv_only();
        for t in c.admission.tenant_tiers.values_mut() {
            t.floor_seats = 0;
        }
        let forecast = m1_forecast(&m1());
        let limits = worker_limits();
        let mut table = SessionTable::new(64);
        for n in 0..9 {
            seat_filler(&mut table, &format!("b{n}"), true);
        }
        let mut i = inputs(&c, &table, pool(10_000_000, 0), Some(&forecast));
        i.worker_limits = Some(&limits);
        assert_eq!(i.worker_room("best_effort"), Some((9, 9)));
        assert_eq!(i.worker_room("standard"), Some((0, 6)));
        i.pool.decode_active = Some(12);
        assert_eq!(i.worker_room("best_effort"), Some((12, 9)));
        assert_eq!(i.worker_room("standard"), Some((0, 6)));
        // One family of nine active ones asks for a second turn on a full pool: held.
        let b0 = table.get("b0").unwrap();
        assert!(matches!(
            i.family_check(b0),
            Err(HoldReason::FamilyCap { in_flight: 1, .. })
        ));
        i.worker_limits = None;
        i.pool.decode_active = None;
        assert_eq!(i.worker_room("best_effort"), None);
        assert!(
            i.family_check(b0).is_ok(),
            "the forecast's mean batch has room"
        );
    }

    /// A turn without a goal is held while its prompt would make a turn behind it late, seated or
    /// not, and only while a class with a goal has a turn waiting or in flight. A turn of a class
    /// with a goal is never held for it.
    #[test]
    fn a_turn_without_a_goal_waits_while_its_prompt_would_make_the_goals_late() {
        let c = kv_only();
        let free = m1_forecast(&m1());
        let queued = behind(&free, 50);
        let t0 = Instant::now();
        let new = best_effort("b", t0, 8_192);
        let mut busy = SessionTable::new(64);
        seat(&mut busy, "s", "silver", 1_000, true);
        let held = |table: &SessionTable, forecast: &Forecast, s: &Session| {
            let i = inputs(&c, table, huge_pool(), Some(forecast));
            match i.prefill_check(s) {
                Ok(()) => false,
                Err(HoldReason::DecodeCap(r)) => r.bound == DecodeCapBound::Prefill,
                v => panic!("{v:?}"),
            }
        };
        assert!(!held(&busy, &free, &new), "a free prefill pool");
        assert!(held(&busy, &queued, &new), "a queue past the target");
        let mut seated = new.clone();
        seated.state = SeatState::Seated;
        assert!(held(&busy, &queued, &seated), "a seated family's next turn");
        let silver = session("w", "silver", t0, 8_192);
        assert!(!held(&busy, &queued, &silver));
        // Nobody with a goal: seated and thinking, or not there at all.
        let mut thinking = SessionTable::new(64);
        seat(&mut thinking, "s", "silver", 1_000, false);
        assert!(!held(&thinking, &queued, &new), "a seat without a turn");
        assert!(!held(&SessionTable::new(64), &queued, &new), "nobody");
        // A waiter of a class with a goal counts as much as a turn in flight.
        let mut waiting = SessionTable::new(64);
        waiting.insert(session("w", "silver", t0, 1_000));
        let i = inputs(&c, &waiting, huge_pool(), Some(&queued));
        assert_eq!(i.tightest_live_ttft_s(&new), Some(8.0));
        assert!(i.prefill_check(&new).is_err());
        // `tier_order` says who is ahead: a tier below the turn's own holds nothing.
        let mut last = c.clone();
        last.admission.fairness.tier_order = ["gold", "bronze", "silver"].map(String::from).into();
        let i = inputs(&last, &waiting, huge_pool(), Some(&queued));
        assert_eq!(i.tightest_live_ttft_s(&new), None);
        assert!(i.prefill_check(&new).is_ok());
    }

    #[test]
    fn compute_holds_on_ttft_decode_and_live_capacity() {
        let c = m1();
        let table_cfg = c
            .admission
            .checks
            .compute_budget
            .step_table
            .clone()
            .unwrap();
        let forecast = Forecast::new(
            table_cfg,
            c.admission.checks.compute_budget.queue_model.clone(),
        );
        let c = kv_only();
        let mut table = SessionTable::new(10_000);
        let t0 = Instant::now();
        let big = huge_pool();
        let mut i = inputs(&c, &table, big, Some(&forecast));
        assert!(i.seat_check(&session("a", "silver", t0, 1000)).is_ok());
        // A queue that takes past 1.2 x 8 s holds a new session.
        let queued = behind(&forecast, 50);
        i.forecast = Some(&queued);
        assert!(matches!(
            i.seat_check(&session("a", "silver", t0, 1000)),
            Err(HoldReason::Ttft { .. })
        ));
        // A decode batch whose step passes .9 x 40 ms holds it.
        i.forecast = Some(&forecast);
        i.pool.decode_batch = Some(2 * 256);
        assert!(matches!(
            i.seat_check(&session("a", "silver", t0, 100_000)),
            Err(HoldReason::Decode { .. })
        ));
        // Live cap: at duty 1, seats are capped at the batch the ITL allows on 2 workers.
        let per_worker = forecast.fitted.max_batch(1_000_000, 0.9 * 0.040, 4096);
        assert!(per_worker > 1);
        for n in 0..2 * per_worker {
            seat(&mut table, &format!("s{n}"), "silver", 1_000_000, false);
        }
        let busy = BTreeMap::from([("standard".to_owned(), 1.0)]);
        let idle = BTreeMap::from([("standard".to_owned(), 0.05)]);
        let mut i = inputs(&c, &table, big, Some(&forecast));
        i.duty = &busy;
        let held = i.seat_check(&session("a", "silver", t0, 1_000_000));
        assert!(matches!(held, Err(HoldReason::LiveCap { .. })), "{held:?}");
        // Gold is left out of the live cap.
        assert!(i.seat_check(&session("g", "gold", t0, 1_000_000)).is_ok());
        i.duty = &idle;
        assert!(i.seat_check(&session("a", "silver", t0, 1_000_000)).is_ok());
        // Per class: bronze seats that rarely have a turn in flight weigh little.
        let mut mixed = SessionTable::new(100_000);
        for n in 0..2 * per_worker {
            let mut b = session(&format!("b{n}"), "bronze", t0, 1_000_000);
            b.class = "best_effort".into();
            b.state = SeatState::Seated;
            mixed.insert(b);
        }
        let duty = BTreeMap::from([
            ("standard".to_owned(), 1.0),
            ("best_effort".to_owned(), 0.05),
        ]);
        let mut i = inputs(&c, &mixed, big, Some(&forecast));
        i.duty = &duty;
        assert!(i.seat_check(&session("a", "silver", t0, 1_000_000)).is_ok());
    }

    /// The logged terms add up to the hold's `hot_room`, each one in its own field.
    #[test]
    fn hot_terms_add_up_to_the_holds_room() {
        let mut c = kv_only();
        c.admission.tenant_tiers.get_mut("gold").unwrap().kv_reserve = 0.3;
        let mut table = SessionTable::new(64);
        let t0 = Instant::now();
        let short = gold_short(&c);
        seat(&mut table, "busy", "silver", 200, true);
        table.insert(session("w", "silver", t0, 150));
        let mut i = inputs(&c, &table, pool(10_000, 0), None);
        i.seated_at_risk = &short;
        let mut b = session("b", "bronze", t0, 9_000);
        b.class = "best_effort".into();
        let terms = i.hot_terms(&b);
        assert_eq!((terms.hot_booked, terms.isl_ahead), (200, 150));
        assert_eq!(terms.hot_cap, i.class_hot_cap(&b));
        assert_eq!(terms.reserve_from, i.reserve_from(&b).0);
        assert!(terms.reserve_from > 0);
        let Err(HoldReason::KvBudget { hot_room, .. }) = i.seat_check(&b) else {
            panic!("held on KV");
        };
        assert_eq!(hot_room, terms.room());
        assert_eq!(hot_room, terms.hot_cap - 200 - 150 - terms.reserve_from);
    }

    #[test]
    fn a_lower_class_keeps_room_for_the_waiters_of_a_higher_class() {
        // A bronze (best_effort) session must leave room for
        // every waiting standard turn; a standard session reserves nothing for bronze.
        let c = kv_only();
        let mut table = SessionTable::new(64);
        let t0 = Instant::now();
        table.insert(session("w", "silver", t0, 400));
        let mut bw = session("bw", "bronze", t0, 300);
        bw.class = "best_effort".into();
        table.insert(bw);
        let i = inputs(&c, &table, pool(1000, 0), None);
        let mut b = session("b", "bronze", t0, 500);
        b.class = "best_effort".into();
        // HOT 900: 400 kept for the silver waiter leaves 500.
        assert!(i.seat_check(&b).is_ok());
        b.context_tokens = 501;
        assert!(matches!(
            i.seat_check(&b),
            Err(HoldReason::KvBudget { hot_room: 500, .. })
        ));
        assert!(
            i.seat_check(&session("s", "silver", t0, 900)).is_ok(),
            "standard keeps nothing for bronze waiters"
        );
    }

    /// A refused session waiting for its client's retry has no request to admit, so a lower class
    /// does not keep room for it.
    #[test]
    fn an_away_waiter_keeps_no_room_from_a_lower_class() {
        let c = kv_only();
        let mut table = SessionTable::new(64);
        let t0 = Instant::now();
        table.insert(session("w", "silver", t0, 400));
        let mut b = session("b", "bronze", t0, 500);
        b.class = "best_effort".into();
        // HOT 900 less w's 400.
        let i = inputs(&c, &table, pool(1000, 0), None);
        assert!(i.seat_check(&b).is_ok());
        b.context_tokens = 501;
        assert!(matches!(
            i.seat_check(&b),
            Err(HoldReason::KvBudget { hot_room: 500, .. })
        ));
        table.update("w", |s| s.away = true);
        let i = inputs(&c, &table, pool(1000, 0), None);
        assert!(i.seat_check(&b).is_ok(), "away is not ahead");
    }

    #[test]
    fn the_prefill_rate_rule_holds_new_sessions_over_their_threshold() {
        // Standard .5, best_effort .85 of the prefill pool over 120 s.
        let c = m1();
        let forecast = Forecast::new(
            c.admission
                .checks
                .compute_budget
                .step_table
                .clone()
                .unwrap(),
            c.admission.checks.compute_budget.queue_model.clone(),
        );
        let mut c = kv_only();
        // .5 for standard (the unit policy runs .75).
        c.admission
            .checks
            .compute_budget
            .rate_rule
            .thresholds
            .insert("standard".to_owned(), 0.5);
        let table = SessionTable::new(64);
        let t0 = Instant::now();
        let mut meter = PrefillMeter::default();
        // 66 s of standard prefill let go in the window on one worker: .55 of the pool.
        meter.add(0.0, c.class_rank("standard"), 66.0);
        let mut i = inputs(&c, &table, pool(1_000_000, 0), Some(&forecast));
        i.meter = &meter;
        let silver = session("s", "silver", t0, 1000);
        assert!(matches!(
            i.seat_check(&silver),
            Err(HoldReason::PrefillRate { .. })
        ));
        assert!(
            i.seat_check(&session("g", "gold", t0, 1000)).is_ok(),
            "gold is exempt"
        );
        let mut b = session("b", "bronze", t0, 1000);
        b.class = "best_effort".into();
        assert!(
            i.seat_check(&b).is_ok(),
            "standard's work under best_effort's .85"
        );
        // A tier under its floor skips the rule.
        let mut floored = c.clone();
        floored
            .admission
            .tenant_tiers
            .get_mut("silver")
            .unwrap()
            .floor_seats = 1;
        let mut i = inputs(&floored, &table, pool(1_000_000, 0), Some(&forecast));
        i.meter = &meter;
        assert!(i.seat_check(&silver).is_ok());
        // Work-conserving: under half the threshold one large onboarding of a class with no TTFT
        // target still starts.
        let mut no_ttft = c.clone();
        no_ttft
            .service_levels
            .get_mut("best_effort")
            .unwrap()
            .ttft_ms = None;
        let mut big = session("big", "bronze", t0, 10_000_000);
        big.class = "best_effort".into();
        for (used_s, held) in [(50.0, false), (52.0, true)] {
            let mut m = PrefillMeter::default();
            m.add(0.0, c.class_rank("standard"), used_s);
            let mut i = inputs(&no_ttft, &table, pool(1_000_000_000, 0), Some(&forecast));
            i.meter = &m;
            assert_eq!(i.seat_check(&big).is_err(), held, "used {used_s} s");
        }
    }

    /// The rate rule prices a session's own prefill with the
    /// fit (`Fitted::prefill_s`), not the raw table. Prefill passes three times the
    /// table's time: with the meter just under the threshold by the table's price, the table
    /// lets the session start and the fit holds it.
    #[test]
    fn the_rate_rule_prices_its_own_prefill_with_the_fit() {
        use crate::inputs::ForwardPass;
        use dynamo_kv_router::plugins::request_classifier::WorkerWithDpRank;
        let base = m1();
        let cb = &base.admission.checks.compute_budget;
        let step = cb.step_table.clone().unwrap();
        let tab = Forecast::new(step.clone(), cb.queue_model.clone());
        let mut fit = Forecast::new(step.clone(), cb.queue_model.clone());
        let sizes = [1024u64, 2048, 4096, 8192, 16384, 32768];
        for i in 0..3000u32 {
            let n = sizes[i as usize % sizes.len()];
            let pass = ForwardPass {
                worker: WorkerWithDpRank::new(1, 0),
                prefill_requests: 1,
                prefill_tokens: n,
                prefill_prefix_tokens: 0,
                decode_batch: 0,
                mean_context_tokens: 0,
                queued_prefill_tokens: 0,
                step_s: 3.0 * step.prefill_s(n, 0),
            };
            fit.on_forward_pass(f64::from(i) * 0.1, &pass);
        }
        let isl = 16384;
        let (t, f) = (tab.fitted.prefill_s(isl, 0), fit.fitted.prefill_s(isl, 0));
        assert!(f > 2.0 * t && f < 8.0, "fit {f} table {t}");
        let mut c = kv_only();
        c.admission
            .checks
            .compute_budget
            .rate_rule
            .thresholds
            .insert("standard".to_owned(), 0.5);
        let table = SessionTable::new(64);
        let mut meter = PrefillMeter::default();
        // 60 s is the threshold (.5 of 120 s on one worker); the meter sits between the
        // two prices.
        meter.add(0.0, c.class_rank("standard"), 60.0 - (t + f) / 2.0);
        let silver = session("s", "silver", Instant::now(), isl);
        let mut i = inputs(&c, &table, pool(1_000_000, 0), Some(&tab));
        i.meter = &meter;
        assert!(i.seat_check(&silver).is_ok(), "the table's price fits");
        let mut i = inputs(&c, &table, pool(1_000_000, 0), Some(&fit));
        i.meter = &meter;
        assert!(matches!(
            i.seat_check(&silver),
            Err(HoldReason::PrefillRate { .. })
        ));
    }

    /// The live cap sizes the batch with the fit. Decode passes
    /// twice the table's step: seats the table's batch allows are over the fit's.
    #[test]
    fn the_live_cap_reads_the_fit() {
        use crate::inputs::ForwardPass;
        use dynamo_kv_router::plugins::request_classifier::WorkerWithDpRank;
        let base = m1();
        let cb = &base.admission.checks.compute_budget;
        let step = cb.step_table.clone().unwrap();
        let tab = Forecast::new(step.clone(), cb.queue_model.clone());
        let mut fit = Forecast::new(step.clone(), cb.queue_model.clone());
        for i in 0..4000u32 {
            let b = 1 + i % 64;
            let pass = ForwardPass {
                worker: WorkerWithDpRank::new(1, 0),
                prefill_requests: 0,
                prefill_tokens: 0,
                prefill_prefix_tokens: 0,
                decode_batch: b,
                mean_context_tokens: 100_000,
                queued_prefill_tokens: 0,
                step_s: 2.0 * step.decode_s(u64::from(b), 100_000),
            };
            fit.on_forward_pass(f64::from(i) * 0.05, &pass);
        }
        let limit = 0.9 * 0.040;
        let (t_pw, f_pw) = (
            tab.fitted.max_batch(100_000, limit, 4096),
            fit.fitted.max_batch(100_000, limit, 4096),
        );
        assert!(f_pw < t_pw, "fit {f_pw} table {t_pw}");
        let c = kv_only();
        let mut table = SessionTable::new(10_000);
        // Seats the fit's cap on 2 workers holds, at duty 1, with room under the table's.
        for n in 0..2 * f_pw {
            seat(&mut table, &format!("s{n}"), "silver", 100_000, false);
        }
        let busy = BTreeMap::from([("standard".to_owned(), 1.0)]);
        let t0 = Instant::now();
        let big = pool(10_000_000, 0);
        let mut i = inputs(&c, &table, big, Some(&tab));
        i.duty = &busy;
        assert!(i.seat_check(&session("a", "silver", t0, 100_000)).is_ok());
        let mut i = inputs(&c, &table, big, Some(&fit));
        i.duty = &busy;
        assert!(matches!(
            i.seat_check(&session("a", "silver", t0, 100_000)),
            Err(HoldReason::LiveCap { .. })
        ));
    }

    /// Events of different requests can arrive out of time order: the window drops
    /// exactly the work older than it, as if they had arrived in order.
    #[test]
    fn the_rate_meter_expires_by_time_whatever_the_arrival_order() {
        let mut in_order = PrefillMeter::default();
        in_order.add(10.0, 0, 2.0);
        in_order.add(11.0, 0, 3.0);
        let mut swapped = PrefillMeter::default();
        swapped.add(11.0, 0, 3.0);
        swapped.add(10.0, 0, 2.0);
        for m in [&mut in_order, &mut swapped] {
            m.expire(610.5, 600.0);
            assert_eq!(m.total_s(), 3.0, "t=10 is out of the window, t=11 is in");
            m.expire(611.5, 600.0);
            assert_eq!(m.total_s(), 0.0);
        }
    }

    #[test]
    fn a_hold_says_whether_its_waiter_needs_a_seat() {
        let kv = |hot_room, total_room| HoldReason::KvBudget {
            need: 10,
            hot_room,
            total_room,
        };
        let live_cap = HoldReason::LiveCap {
            pred_with: 2.0,
            cap: 1.0,
        };
        assert_eq!(kv(100, 5).seat_need(), SeatNeed::Now, "TOTAL-bound");
        assert_eq!(live_cap.seat_need(), SeatNeed::Now);
        for r in [
            kv(5, 100),
            HoldReason::Ttft {
                forecast_s: 9.0,
                limit_s: 8.0,
            },
            HoldReason::Decode {
                step_s: 1.0,
                limit_s: 0.5,
            },
            HoldReason::PrefillRate {
                used: 1.0,
                own: 0.1,
                cap: 0.5,
            },
        ] {
            assert_eq!(r.seat_need(), SeatNeed::IfItLasts, "{}", r.name());
        }
        for r in [
            HoldReason::BehindEarlier { ahead: "a".into() },
            HoldReason::ProtectCap { seats: 1, cap: 1.0 },
        ] {
            assert_eq!(r.seat_need(), SeatNeed::None, "{}", r.name());
        }
    }

    #[test]
    fn only_a_kv_hold_lets_later_sessions_pass() {
        assert!(
            HoldReason::KvBudget {
                need: 1,
                hot_room: 0,
                total_room: 0
            }
            .is_kv()
        );
        assert!(
            !HoldReason::LiveCap {
                pred_with: 1.0,
                cap: 1.0
            }
            .is_kv()
        );
    }

    /// A family member: rides `root`'s seat.
    fn member(id: &str, root: &str, tier: &str, ctx: u64, in_flight: bool) -> Session {
        let mut m = session(id, tier, Instant::now(), ctx);
        m.parent = Some(root.to_owned());
        m.up = Some(root.to_owned());
        m.state = SeatState::Seated;
        m.in_flight = u32::from(in_flight);
        m
    }

    /// The family in-flight cap, HOT part: with its family running a turn, a further turn goes
    /// only while the family's HOT in flight stays within its tier's HOT cap over the tier's
    /// families with a turn in flight, or its tier's HOT room takes it. A family with nothing in
    /// flight always passes.
    #[test]
    fn a_familys_hot_in_flight_is_capped_at_its_share_of_the_tier() {
        let c = kv_only();
        let mut table = SessionTable::new(64);
        // HOT cap 900 of 1000 HBM. Family p: root 100 and member 300 in flight.
        seat(&mut table, "p", "silver", 100, true);
        table.insert(member("p:a1", "p", "silver", 300, true));
        table.insert(member("p:a2", "p", "silver", 500, false));
        table.insert(member("p:a3", "p", "silver", 600, false));
        crate::session::tests::check(&table);
        assert_eq!(table.family_load("p").in_flight, 2);
        assert_eq!(table.tier_load("silver").active_families, 1);
        let big = pool(1000, 1_000_000);
        let i = inputs(&c, &table, big, None);
        assert!(
            i.family_check(table.get("p:a2").unwrap()).is_ok(),
            "400 + 500 <= 900"
        );
        assert!(matches!(
            i.family_check(table.get("p:a3").unwrap()),
            Err(HoldReason::FamilyCap {
                hot: 400,
                need: 600,
                hot_share: 900,
                ..
            })
        ));
        // A second silver family with a turn in flight halves the share: 400 + 100 > 450.
        seat(&mut table, "q", "silver", 50, true);
        table.insert(member("p:a4", "p", "silver", 100, false));
        assert_eq!(table.tier_load("silver").active_families, 2);
        let i = inputs(&c, &table, big, None);
        // Over its share, but the tier's HOT room (900 - 450) takes the 100, so nobody is
        // delayed and it goes; the 600 does not fit the room and waits.
        assert!(i.family_check(table.get("p:a4").unwrap()).is_ok());
        assert!(matches!(
            i.family_check(table.get("p:a3").unwrap()),
            Err(HoldReason::FamilyCap { hot_share: 450, .. })
        ));
        // A family with nothing in flight passes, whatever its size.
        seat(&mut table, "r", "silver", 5_000, false);
        let i = inputs(&c, &table, big, None);
        assert!(i.family_check(table.get("r").unwrap()).is_ok());
    }

    /// A protect tier's (gold's) family turn and rider are never held on HOT; its new seat
    /// is. A tier of another preset (silver, cycle) keeps both HOT gates.
    #[test]
    fn a_protect_tiers_family_skips_the_hot_gates_its_cap_already_sizes() {
        let c = kv_only();
        let mut table = SessionTable::new(64);
        // HOT cap 900 of 1000 HBM, all of it booked by turns in flight.
        seat(&mut table, "g", "gold", 400, true);
        table.insert(member("g:a1", "g", "gold", 500, true));
        table.insert(member("g:a2", "g", "gold", 100, false));
        seat(&mut table, "s", "silver", 0, false);
        table.insert(member("s:a1", "s", "silver", 850, true));
        table.insert(member("s:a2", "s", "silver", 100, false));
        table.insert(session("g2", "gold", Instant::now(), 100));
        table.insert(session("s2", "silver", Instant::now(), 100));
        crate::session::tests::check(&table);
        let big = pool(1000, 1_000_000);
        let held = |c: &SessionSchedulerConfig, table: &SessionTable, id: &str| {
            let i = inputs(c, table, big, None);
            let s = table.get(id).unwrap();
            if s.on_parent() {
                i.family_check(s).is_err()
            } else {
                i.kv_check(s).is_err()
            }
        };
        // Both new seats are held on HOT.
        assert!(held(&c, &table, "g2"));
        assert!(held(&c, &table, "s2"));
        assert!(
            !held(&c, &table, "g:a2"),
            "gold family turn skips the HOT part"
        );
        let i = inputs(&c, &table, big, None);
        let mut rider = member("g:r", "g", "gold", 100, false);
        rider.state = SeatState::Lobby;
        assert!(
            i.rider_fit(&rider, 0).is_ok(),
            "gold rider needs TOTAL only"
        );
        let mut srider = member("s:r", "s", "silver", 100, false);
        srider.state = SeatState::Lobby;
        assert!(
            i.rider_fit(&srider, 0).is_err(),
            "silver rider still needs HOT room"
        );
        assert!(held(&c, &table, "s:a2"), "silver family keeps the HOT part");
    }

    /// The family in-flight cap, decode part: the family's turns in flight plus this one within
    /// the live decode cap over every family with a turn in flight (at least 1). A tier exempt
    /// from the live cap (gold) skips it.
    #[test]
    fn a_familys_turns_in_flight_are_capped_at_its_share_of_the_live_cap() {
        let m = m1();
        let step = m
            .admission
            .checks
            .compute_budget
            .step_table
            .clone()
            .unwrap();
        let forecast = Forecast::new(step, m.admission.checks.compute_budget.queue_model.clone());
        let c = kv_only();
        let per_worker = forecast.fitted.max_batch(1_000_000, 0.9 * 0.040, 4096);
        // pool() has 2 decode workers: the live cap is 2 x per_worker turns.
        let cap = 2 * per_worker;
        let mut table = SessionTable::new(100_000);
        seat(&mut table, "p", "silver", 1_000_000, true);
        table.insert(member("p:a1", "p", "silver", 1_000_000, false));
        let mut g = session("g", "gold", Instant::now(), 1_000_000);
        g.state = SeatState::Seated;
        g.in_flight = 1;
        table.insert(g);
        table.insert(member("g:a1", "g", "gold", 1_000_000, false));
        // Half the cap's worth of families in flight: share 2, so a second turn goes.
        for n in 0..cap / 2 - 2 {
            seat(&mut table, &format!("s{n}"), "silver", 1_000_000, true);
        }
        assert_eq!(table.active_families(), cap / 2);
        let big = huge_pool();
        let i = inputs(&c, &table, big, Some(&forecast));
        assert!(i.family_check(table.get("p:a1").unwrap()).is_ok());
        // As many families in flight as the cap: share 1, so the family's second turn waits.
        for n in cap / 2 - 2..cap - 2 {
            seat(&mut table, &format!("s{n}"), "silver", 1_000_000, true);
        }
        let i = inputs(&c, &table, big, Some(&forecast));
        assert!(
            matches!(
                i.family_check(table.get("p:a1").unwrap()),
                Err(HoldReason::FamilyCap { in_flight: 1, .. })
            ),
            "{:?}",
            i.family_check(table.get("p:a1").unwrap())
        );
        // Gold is exempt from the live cap, so from its decode share too.
        assert!(i.family_check(table.get("g:a1").unwrap()).is_ok());
        // Held only while the pool is at the cap: with the pool reporting a decode batch with
        // room, it goes.
        let mut room = big;
        room.decode_batch = Some(0);
        let i = inputs(&c, &table, room, Some(&forecast));
        assert!(i.family_check(table.get("p:a1").unwrap()).is_ok());
    }

    /// A rider's first turn needs its tier's HOT room too, not only TOTAL.
    #[test]
    fn a_riders_first_turn_needs_its_tiers_hot_room() {
        let c = kv_only();
        let mut table = SessionTable::new(64);
        seat(&mut table, "x", "silver", 800, true);
        seat(&mut table, "p", "silver", 50, false);
        let mut rider = member("p:a1", "p", "silver", 200, false);
        rider.state = SeatState::Lobby;
        table.insert(rider);
        let rider = table.get("p:a1").unwrap();
        // HOT cap 900, 800 in flight: 100 left for a 200 turn; TOTAL has plenty.
        let i = inputs(&c, &table, pool(1000, 1_000_000), None);
        assert!(matches!(
            i.rider_fit(rider, 0),
            Err(HoldReason::KvBudget { hot_room: 100, .. })
        ));
    }

    /// The floor's KV reserve keeps room for a waiting family's whole KV, its
    /// root's and the members waiting with it.
    #[test]
    fn the_floor_reserve_counts_a_waiting_familys_whole_kv() {
        let mut c = kv_only();
        c.admission
            .tenant_tiers
            .get_mut("gold")
            .unwrap()
            .floor_seats = 1;
        let t0 = Instant::now();
        let mut table = SessionTable::new(64);
        table.insert(session("w", "gold", t0, 100));
        let mut m = member("w:a1", "w", "gold", 50, false);
        m.state = SeatState::Lobby;
        table.insert(m);
        crate::session::tests::check(&table);
        assert_eq!(table.tier_load("gold").waiting_member_tokens, 50);
        let i = inputs(&c, &table, pool(1000, 1000), None);
        assert_eq!(i.reserve_from(&session("s", "silver", t0, 10)), (150, 150));
    }
}
