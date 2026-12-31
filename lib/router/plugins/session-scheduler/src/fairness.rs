// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Queue control: who seats next, and who gives a seat back.
//!
//! **Service order** (per tier). The order holds within
//! a policy class: a waiter never waits behind a session of another class (with the example
//! policies gold and silver share `standard`; bronze's `best_effort` never holds them up, and the
//! tier reserves and floors keep their room). Within a class, waiting sessions are ordered per
//! tenant first come (by the start of their wait, so a retry keeps its place). Across tenants,
//! in this order:
//!
//! 1. a tier under its `floor_seats` goes ahead of every tier at or over its floor;
//! 2. the better tier goes first, as `tier_order` is written;
//! 3. within a tier the tenant with fewer seats goes first;
//! 4. then the one that has waited longer.
//!
//! A session waits while a session ahead of it waits ([`HoldReason::BehindEarlier`]), except a
//! session ahead that the gate let go and that waits on router room only
//! ([`crate::session::ROUTER_WAIT_PASS`]). The table indexes the waiters by whether they hold
//! their place, so a check costs O(tenants x log lobby), not O(lobby).
//!
//! **An exempt tier never waits behind a lower tier**. A waiter of a
//! cap-exempt tier ([`SessionSchedulerConfig::cap_exempt`]: for example the top tier) does not wait for its
//! place behind a waiter of a lower, non-exempt tier: it is judged on its own fit. The waiter
//! ahead may be held by a cap the exempt tier skips (a deadlock otherwise). It still waits behind
//! earlier waiters of its own tenant, of another exempt tier, and of any higher tier. Room a lower
//! tier keeps (`kv_reserve`, floor waiters) still counts in its KV fit. The skip drops whole
//! tenants from the walk, so the cost stays O(tenants x log lobby).
//!
//! **A tier held by its own seat cap holds no other tier up** ([`at_own_cap`]). A `protect` tier at
//! its cap cannot use a seat, however long its line: without this rule its line would keep every
//! lower tier of the class at its floor while there is room for more.
//!
//! **Rotation**: look every [`ROTATE_CHECK_S`], at the pace the waiting tier's line needs
//! ([`Pace`]):
//!
//! - rotation acts for a tier short of seats: the front of its line is held by a check a freed
//!   seat relieves, or by what is running now (decode, prefill, turns in flight) once a family
//!   has waited [`crate::rotation::BACKLOG_WAIT_S`]
//!   ([`crate::admission::HoldReason::seat_need`]). Never for the tier's own `protect` cap;
//! - a seat rotates only at a stopping point: the family's latest request was one, or the
//!   family has been idle [`STOP_IDLE_S`] (which counts as one). One made by `max_requests` has
//!   no pause to expect, so the look happens at that moment;
//! - `protect` tiers are never rotated out;
//! - the seat of a user who seems to have gone goes first ([`gone_for`]), whatever its slice;
//! - `cycle` tiers: a seat that has given its slice (`cycle_stops` stopping points and
//!   `min_seat_s`, or one once the oldest waiter has waited half of `max_wait_between_turns_s`);
//! - `share` tiers: a seat with at least one stopping point since seated, for a waiter of its own
//!   tier; any idle seat at a stopping point for a waiter of a higher tier (`yield`);
//! - a tier at or under its floor keeps its seats; a parent with a working subagent keeps its
//!   seat; lowest tier first, then the most hinted think still to go, then longest seated.
//!
//! A rotated-out session is paused: not live, out of the lobby, booking nothing. Its next turn
//! re-enters the lobby from its arrival and is never refused.
//!
//! **Protect sizes its own tier** ([`ProtectCap`]). A `protect` tier seats at
//! most `min(KV seats, compute seats) x scale`:
//!
//! - KV seats: the TOTAL budget (`total_headroom` of HBM plus DRAM) over the tier's typical
//!   session context ([`typical_context`]);
//! - compute seats: the decode batch the tightest promised ITL allows on the decode workers
//!   over the class's measured duty (the live cap, for this tier's seats alone), and, once the
//!   tier holds [`SIZE_MIN_SEATED`] seats and uses prefill, its seats scaled to
//!   [`ON_TIME_PREFILL_USE`] of the prefill pool by its own measured prefill use;
//! - `scale` (1 at start, in [[`SCALE_MIN`], [`SCALE_MAX`]]) is steered by the lateness of the
//!   tier's **seated** turns only (the lobby wait is left out: counting lobby
//!   waiters as late would cut the cap further the longer they wait): cut while they are under
//!   target with the pool busy, raised while they are on target with margin, or the pool is idle,
//!   and the tier waits at its cap.
//!
//! The tier's floor seats always seat. Seated sessions keep their seats (a `protect` tier is
//! never rotated); the rest wait and are refused at their wait limit (a plain 429). Only the
//! tier's own seats, KV and prefill count, so a cap-exempt tier is never held back for a
//! lower tier, but is no longer unbounded by its own capacity. With the tier inside its
//! capacity the cap sits above its demand and never binds.

use std::collections::{BTreeMap, VecDeque};
use std::time::Duration;

use tokio::time::Instant;

use crate::admission::HoldReason;
use crate::config::{Preset, SessionSchedulerConfig};
use crate::session::{LobbyKey, PassRule, Session, SessionTable};

/// Where a tenant's first waiter stands among the tenants of its class, the lowest first: a tier
/// under its floor seats, then the better tier, then the tenant with fewer seats.
type Place = (bool, usize, u64);

fn place(config: &SessionSchedulerConfig, table: &SessionTable, tenant: &str, tier: &str) -> Place {
    let floor = config.tier(tier).map_or(0, |t| u64::from(t.floor_seats));
    let at_floor = table.tier_load(tier).seats >= floor;
    let from_the_top = usize::MAX - config.shed_rank(tier);
    (at_floor, from_the_top, table.tenant_seats(tenant))
}

/// Whether `tier` is a `protect` tier with as many seats as its own cap allows. A tier under its
/// floor never is.
pub fn at_own_cap(
    config: &SessionSchedulerConfig,
    table: &SessionTable,
    protect_caps: &BTreeMap<String, f64>,
    tier: &str,
) -> bool {
    let seats = table.tier_load(tier).seats;
    let floor = config.tier(tier).map_or(0, |t| u64::from(t.floor_seats));
    seats >= floor
        && protect_caps
            .get(tier)
            .is_some_and(|cap| (seats + 1) as f64 > *cap)
}

/// The nearest session ahead of `s` in service order that it must wait behind, if any.
///
/// Reads the table's order index ([`SessionTable::order_index`]): per tenant, the first waiter
/// of `s`'s class that holds its place. Waiters it may pass are never walked, so a check costs
/// O(tenants x log lobby). A cap-exempt `s` skips tenants of a lower, non-exempt tier, and any `s`
/// skips tenants of another tier that is at its own cap.
pub fn earlier(
    config: &SessionSchedulerConfig,
    table: &SessionTable,
    protect_caps: &BTreeMap<String, f64>,
    now: Instant,
    s: &Session,
) -> Option<LobbyKey> {
    debug_assert!(
        *table.pass_rule() == PassRule::from_config(config),
        "the table's pass rule must come from this policy"
    );
    let key = &table.lobby_key(&s.id)?;
    let mine = place(config, table, &s.tenant, &s.tier);
    let exempt = config.cap_exempt(&s.tier);
    let my_rank = config.shed_rank(&s.tier);
    let mut best: Option<(Place, &LobbyKey)> = None;
    for (tenant, idx) in table.order_index(&s.class) {
        let (at, first) = if *tenant == s.tenant {
            (mine, idx.first_holding(Some(key), now))
        } else {
            let Some(first) = idx.first_holding(None, now) else {
                continue;
            };
            let tier = table.get(&first.session).map_or("", |f| f.tier.as_str());
            // An exempt waiter never waits for its place behind a lower, non-exempt tier:
            // that waiter may be held by a cap the exempt tier skips. The tenant's tier is
            // its first waiter's, as for its place.
            if exempt && !config.cap_exempt(tier) && config.shed_rank(tier) < my_rank {
                continue;
            }
            if tier != s.tier && at_own_cap(config, table, protect_caps, tier) {
                continue;
            }
            (place(config, table, tenant, tier), Some(first))
        };
        let Some(first) = first else { continue };
        if (at, first) < (mine, key) && best.is_none_or(|best| (at, first) < best) {
            best = Some((at, first));
        }
    }
    best.map(|(_, k)| k.clone())
}

/// The order-only verdict for `s`: wait behind an earlier session, or go on to the checks.
pub fn order_check(
    config: &SessionSchedulerConfig,
    table: &SessionTable,
    protect_caps: &BTreeMap<String, f64>,
    now: Instant,
    s: &Session,
) -> Result<(), HoldReason> {
    match earlier(config, table, protect_caps, now, s) {
        Some(ahead) => Err(HoldReason::BehindEarlier {
            ahead: ahead.session,
        }),
        None => Ok(()),
    }
}

/// Why a seat was rotated out (for logs and metrics).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotateWhy {
    /// The cycle preset's slice: turns and seat time given.
    Slice,
    /// The cycle preset's floor: the oldest waiter waited half the bar.
    SliceFloor,
    /// The cycle preset, a user who seems to have gone ([`gone_for`]): no slice to give.
    Gone,
    /// The share preset, for a waiter of its own tier.
    Share,
    /// The share preset, yielding to a higher tier's waiter.
    Yield,
}

impl RotateWhy {
    /// Every rotation's stats key, as [`Self::name`] gives them, but the options' (seeded only
    /// while their option is on, so a default policy exports what it did before them).
    pub const NAMES: [&'static str; 5] = ["slice", "slice_floor", "gone", "share", "yield"];

    /// The stats key (and the `reason` of the `rotations_total` metric).
    pub fn name(self) -> &'static str {
        match self {
            Self::Slice => "slice",
            Self::SliceFloor => "slice_floor",
            Self::Gone => "gone",
            Self::Share => "share",
            Self::Yield => "yield",
        }
    }

    /// The seat event a rotation logs for the family root.
    pub fn event(self) -> &'static str {
        match self {
            Self::Slice | Self::SliceFloor | Self::Gone => "cycle",
            Self::Share | Self::Yield => "rotate_out",
        }
    }
}

/// Rotation is looked at this often.
pub const ROTATE_CHECK_S: f64 = 5.0;
/// The pace serves a line within this share of its limit: a freed seat takes a moment to fill, and
/// seated families stop when they stop.
pub const PACE_AIM: f64 = 0.9;
/// A seat given up counts as not taken yet for this long, s.
const TAKEN_WITHIN_S: f64 = 10.0;
/// A hinted next think of at least this makes a request a stopping point, for a session that
/// does not send the stopping-point hint.
pub const STOP_MIN_GAP_S: f64 = 30.0;
/// A family idle this long is at a stopping point in any case.
pub const STOP_IDLE_S: u64 = 120;
/// A family idle for this many times the think its client hinted seems to have gone.
pub const GONE_THINKS: f64 = 2.0;
/// A family whose client never said how long it would pause seems to have gone after this long
/// idle.
pub const GONE_UNHINTED_S: f64 = 600.0;

/// Which rule made a stopping point (stats only: the rules themselves do not change with it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopBy {
    /// The client's hint, `x-dynamo-hint-stopping-point: true`.
    Hint,
    /// A hinted next think of at least [`STOP_MIN_GAP_S`].
    Gap,
    /// `max_requests` requests with no other stopping point.
    MaxRequests,
    /// The family idle [`STOP_IDLE_S`].
    Idle,
}

impl StopBy {
    /// Every stopping point's stats key, as [`Self::name`] gives them.
    pub const NAMES: [&'static str; 4] = ["hint", "gap", "max_requests", "idle"];

    /// The stats key.
    pub fn name(self) -> &'static str {
        match self {
            Self::Hint => "hint",
            Self::Gap => "gap",
            Self::MaxRequests => "max_requests",
            Self::Idle => "idle",
        }
    }

    /// The stopping point a rotation picked `s` at: its latest request's, when it is at one,
    /// else its idle seat.
    fn of(s: &Session) -> Self {
        match s.stop_by {
            Some(by) if s.at_stop => by,
            _ => Self::Idle,
        }
    }
}

/// How many seats may change hands for one tier's waiters: one per look, or as many as its line
/// needs to be served within the limit when that is more.
#[derive(Debug)]
pub struct Pace {
    /// Rotations allowed now. It grows with time, by about one look's worth at most, and falls as
    /// waiters take seats that freed up by themselves, by as much.
    allowed: f64,
    /// Seats the line needed per look, at the last one.
    look: f64,
    at: Option<Instant>,
    /// Seats given up that no waiter of the tier took yet, oldest first.
    untaken: VecDeque<Instant>,
}

impl Default for Pace {
    fn default() -> Self {
        Self {
            allowed: 1.0,
            look: 1.0,
            at: None,
            untaken: VecDeque::new(),
        }
    }
}

impl Pace {
    /// How many seats may go at `now`, with a line that needs `per_s` of them a second. More than
    /// one only while the waiters take the seats given up before: a line held by something else
    /// must not empty the tier's seats.
    pub fn allow(&mut self, now: Instant, per_s: f64) -> usize {
        let per_s = per_s.max(1.0 / ROTATE_CHECK_S);
        let secs = |at: Instant| now.saturating_duration_since(at).as_secs_f64();
        let grown = self.allowed + self.at.map_or(0.0, |at| secs(at) * per_s);
        let look = per_s * ROTATE_CHECK_S;
        self.look = look;
        // What a look leaves over is less than one; unused looks do not add up.
        self.allowed = grown.min(if look > 1.0 { look + 1.0 } else { 1.0 });
        self.at = Some(now);
        while self
            .untaken
            .front()
            .is_some_and(|&at| secs(at) > TAKEN_WITHIN_S)
        {
            self.untaken.pop_front();
        }
        // The margin is for rounding: 5 s at one in 5 s is one.
        let whole = (self.allowed + 1e-6) as usize;
        whole.min(1).max(whole.saturating_sub(self.untaken.len()))
    }

    /// A seat was given up for the tier at `now`.
    pub fn gave(&mut self, now: Instant) {
        self.allowed = (self.allowed - 1.0).max(0.0);
        self.untaken.push_back(now);
    }

    /// A waiter of the tier took a seat. One that was not given up for it freed up by itself: the
    /// line needs one fewer.
    pub fn took(&mut self) {
        if self.untaken.pop_front().is_none() {
            self.allowed = (self.allowed - 1.0).max(-self.look);
        }
    }
}

/// Seats a second a line needs so that each of its waiters gets one within [`PACE_AIM`] of
/// `limit_s`. `waited_s`: how long each has waited, any order.
pub fn line_needs(mut waited_s: Vec<f64>, limit_s: f64) -> f64 {
    waited_s.sort_by(|a, b| b.total_cmp(a));
    let left = |waited: f64| (PACE_AIM * limit_s - waited).max(ROTATE_CHECK_S);
    let place = 1..=waited_s.len();
    place
        .zip(&waited_s)
        .map(|(place, waited)| place as f64 / left(*waited))
        .fold(0.0, f64::max)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rotation {
    pub session: String,
    pub for_tier: String,
    pub why: RotateWhy,
    /// The stopping point it rotated at.
    pub stop: StopBy,
}

/// Whether `s` stands for a rotation unit: a session of its own, or a family's root (a
/// subagent on its parent's seat goes with its root).
fn rotation_unit(s: &Session) -> bool {
    s.is_top()
}

/// The rotations to make now, higher tiers' waiters first. `wanted` names the tiers short of
/// seats, and how many each may have now ([`Pace`]): a seat rotates only for one of them.
///
/// The unit that holds a seat and rotates is the family: a root and the subagents riding its
/// seat (a subagent is never a candidate itself; the caller parks the root's members with it).
/// To change the unit, change [`rotation_unit`] and the caller's shortness count.
pub fn rotations(
    config: &SessionSchedulerConfig,
    table: &SessionTable,
    now: Instant,
    wanted: &BTreeMap<String, usize>,
) -> Vec<Rotation> {
    let idle = Duration::from_secs(STOP_IDLE_S);
    // With any `cycle` tier a resumed waiter counts as a waiter too.
    let count_resumed = config
        .admission
        .fairness
        .within_tier
        .values()
        .any(|w| w.preset == Preset::Cycle);
    // Oldest top-level waiter per tier.
    let mut oldest: Vec<(String, Duration)> = Vec::new();
    for s in table.iter() {
        if s.is_waiting() && s.is_top() && (!s.resumed || count_resumed) {
            let waited = now.saturating_duration_since(s.order_at());
            match oldest.iter_mut().find(|(t, _)| *t == s.tier) {
                Some((_, w)) => *w = (*w).max(waited),
                None => oldest.push((s.tier.clone(), waited)),
            }
        }
    }
    // Higher tiers' waiters first.
    oldest.sort_by(|a, b| {
        config
            .shed_rank(&b.0)
            .cmp(&config.shed_rank(&a.0))
            .then_with(|| a.0.cmp(&b.0))
    });
    // A root with a request of its family open (a member in flight or waiting) is never
    // rotated: the family is not at a stopping point.
    let busy_parents = table.busy_parents();
    let mut out: Vec<Rotation> = Vec::new();
    for (waiter_tier, waited) in oldest {
        let Some(&wanted) = wanted.get(&waiter_tier) else {
            continue;
        };
        let waiter_rank = config.shed_rank(&waiter_tier);
        // (seated for, the family's root, why, gone for)
        let mut candidates: Vec<(Duration, &Session, RotateWhy, Option<f64>)> = table
            .iter()
            .filter(|s| rotation_unit(s) && s.is_idle() && !busy_parents.contains(&s.id))
            .filter(|s| out.iter().all(|r| r.session != s.id))
            .filter_map(|s| {
                let within = config.within(&s.tier)?;
                let victim_rank = config.shed_rank(&s.tier);
                if victim_rank > waiter_rank {
                    return None;
                }
                let seated = now.saturating_duration_since(s.seated_at?);
                // Only at a stopping point; a long idle family counts as one: no
                // request of it open since.
                let last_end = s.family_last_end.or(s.last_request_end);
                let idle_long = last_end.is_some_and(|e| now.saturating_duration_since(e) >= idle);
                if !idle_long && !s.at_stop {
                    return None;
                }
                let stops = s.stops_since_seat + u32::from(idle_long && !s.at_stop);
                let gone = gone_for(s, now);
                let why = match within.preset {
                    Preset::Protect => return None,
                    Preset::Cycle if gone.is_some() => RotateWhy::Gone,
                    Preset::Cycle => {
                        let bar = within.max_wait_between_turns_s.unwrap_or(f64::INFINITY);
                        let (turns, seat_s, why) = if waited.as_secs_f64() > bar / 2.0 {
                            (1, 0.0, RotateWhy::SliceFloor)
                        } else {
                            (
                                within.cycle_stops.unwrap_or(1),
                                within.min_seat_s.unwrap_or(0.0),
                                RotateWhy::Slice,
                            )
                        };
                        if stops < turns || seated.as_secs_f64() < seat_s {
                            return None;
                        }
                        why
                    }
                    Preset::Share if victim_rank < waiter_rank => RotateWhy::Yield,
                    Preset::Share => {
                        if stops < 1 {
                            return None;
                        }
                        RotateWhy::Share
                    }
                };
                Some((seated, s, why, gone))
            })
            .collect();
        // Users who seem to have gone first. Then lowest tier first, then the longest gone, the
        // most hinted think still to go, longest seated, and id.
        candidates.sort_by(|a, b| {
            let gone = |x: Option<f64>| x.unwrap_or(-1.0);
            (b.3.is_some().cmp(&a.3.is_some()))
                .then_with(|| {
                    let rank = |s: &Session| config.shed_rank(&s.tier);
                    rank(a.1).cmp(&rank(b.1))
                })
                .then_with(|| gone(b.3).total_cmp(&gone(a.3)))
                .then_with(|| {
                    // Most hinted think still to go first.
                    think_left(b.1, now).total_cmp(&think_left(a.1, now))
                })
                .then_with(|| b.0.cmp(&a.0))
                .then_with(|| a.1.id.cmp(&b.1.id))
        });
        let mut given = 0;
        for (_, s, why, _) in candidates {
            if given == wanted {
                break;
            }
            // A tier keeps its floor seats.
            let floor = config.tier(&s.tier).map_or(0, |t| u64::from(t.floor_seats));
            let going = out
                .iter()
                .filter(|r| table.get(&r.session).is_some_and(|x| x.tier == s.tier));
            if floor > 0 && table.tier_load(&s.tier).seats <= floor + going.count() as u64 {
                continue;
            }
            given += 1;
            out.push(Rotation {
                session: s.id.clone(),
                for_tier: waiter_tier.clone(),
                why,
                stop: StopBy::of(s),
            });
        }
    }
    out
}

/// A protect cap's scale never goes below this, nor above [`SCALE_MAX`].
pub const SCALE_MIN: f64 = 0.25;
pub const SCALE_MAX: f64 = 2.0;
/// The cut rule: cut `CUT_GAIN x (burn - 1)`, at most
/// `MAX_CUT`, where burn is the seated miss rate over the target's budget.
pub const CUT_GAIN: f64 = 0.25;
pub const MAX_CUT: f64 = 0.5;
/// Seated attainment over target by this much lets the cap rise.
pub const RISE_MARGIN: f64 = 0.03;
/// Scale added per rising step.
const RISE_STEP: f64 = 0.05;
/// Least time between two cuts, seconds.
const CUT_DWELL_S: f64 = 120.0;
/// The prefill pool's measured use (all classes) at which it counts as busy.
pub const BUSY_PREFILL_USE: f64 = 0.5;
/// Share of the HOT budget booked by turns in flight at which the pool counts as busy (the decode
/// HBM binds while prefill use stays under [`BUSY_PREFILL_USE`]).
pub const BUSY_HOT: f64 = 0.9;
/// Prefill use a tier may grow to on its own and stay on time.
pub const ON_TIME_PREFILL_USE: f64 = 0.8;
/// Seats a tier holds before its prefill use sizes it, and the
/// least prefill use that does.
pub const SIZE_MIN_SEATED: u64 = 8;
pub const MIN_PREFILL_USE: f64 = 0.05;

/// A seat's hinted think still to go, s: its latest turn's hinted think minus the time
/// since its family's (else its own) last request ended; 0 without a hint or end.
pub fn think_left(s: &Session, now: Instant) -> f64 {
    let Some(think) = s.hints.next_think_s else {
        return 0.0;
    };
    let Some(end) = s.family_last_end.or(s.last_request_end) else {
        return 0.0;
    };
    (think - now.saturating_duration_since(end).as_secs_f64()).max(0.0)
}

/// How long ago the user of an idle family seems to have gone, s, or `None` while it may still
/// come back as said: from [`GONE_THINKS`] times its hinted think, at least [`STOP_IDLE_S`]; from [`GONE_UNHINTED_S`] idle when its client sends no hint. A guess: a family
/// that does come back waits for a seat like any rotated one, and keeps its place.
pub fn gone_for(s: &Session, now: Instant) -> Option<f64> {
    let end = s.family_last_end.or(s.last_request_end)?;
    let idle = now.saturating_duration_since(end).as_secs_f64();
    let expected = s.hints.next_think_s.map_or(GONE_UNHINTED_S, |think| {
        (GONE_THINKS * think).max(STOP_IDLE_S as f64)
    });
    (idle >= expected).then_some(idle - expected)
}

/// The KV a session's next turn needs: its context now (or the pending turn's input) plus the
/// hinted output of the turn in flight, plus the hinted new tokens of the turn after.
pub fn next_turn_kv(s: &Session) -> u64 {
    s.turn_tokens()
        .saturating_add(s.hints.next_turn_tokens.unwrap_or(0))
}

/// One `protect` tier's own seat cap and what sizes it.
#[derive(Clone, Debug)]
pub struct ProtectCap {
    /// (time s, mean next-turn KV of the tier's seated sessions), over the slow window.
    samples: VecDeque<(f64, f64)>,
    /// Steering's multiple on the size.
    pub scale: f64,
    last_cut_s: f64,
    /// The last step's typical context, KV seats, compute seats and cap.
    pub typical_ctx: Option<f64>,
    pub kv_seats: Option<f64>,
    pub compute_seats: Option<f64>,
    pub cap: Option<f64>,
    /// The last step's inputs and move, for the seats log.
    pub busy: bool,
    pub seated: Option<(usize, usize, f64)>,
    pub step: &'static str,
}

impl Default for ProtectCap {
    fn default() -> Self {
        Self {
            samples: VecDeque::new(),
            scale: 1.0,
            last_cut_s: f64::NEG_INFINITY,
            typical_ctx: None,
            kv_seats: None,
            compute_seats: None,
            cap: None,
            busy: false,
            seated: None,
            step: "none",
        }
    }
}

/// The tier's typical session context (the one place it is defined; the handoff session's
/// proposed default): the running mean, over the last `window_s`, of the mean
/// [`next_turn_kv`] of the tier's seated top-level sessions, each with its seated and waiting
/// members' added (a family's whole KV), sampled at each step. Before the
/// tier has held a seat in the window, the mean next-turn KV of its waiting sessions, so a cold
/// start sizes from what waits instead of reading zero. `None` with neither.
pub fn typical_context(
    cap: &mut ProtectCap,
    table: &SessionTable,
    tier: &str,
    now_s: f64,
    window_s: f64,
) -> Option<f64> {
    let mean = |waiting: bool| {
        let (n, sum) = table
            .iter()
            .filter(|s| s.tier == tier && s.is_top())
            .filter(|s| {
                if waiting {
                    s.is_waiting()
                } else {
                    s.is_seated()
                }
            })
            .fold((0u64, 0f64), |(n, sum), s| {
                // The whole family's KV: the root's and its members'.
                (n + 1, sum + table.family_sum(s, next_turn_kv) as f64)
            });
        (n > 0).then(|| sum / n as f64)
    };
    if let Some(m) = mean(false) {
        cap.samples.push_back((now_s, m));
    }
    while cap
        .samples
        .front()
        .is_some_and(|&(t, _)| now_s - t > window_s)
    {
        cap.samples.pop_front();
    }
    if cap.samples.is_empty() {
        return mean(true).filter(|m| *m > 0.0);
    }
    let sum: f64 = cap.samples.iter().map(|(_, m)| m).sum();
    Some(sum / cap.samples.len() as f64).filter(|m| *m > 0.0)
}

/// One step's input to a protect cap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProtectIn {
    pub now_s: f64,
    /// The tier's seated top-level sessions and top-level waiters.
    pub seats: u64,
    pub waiting: u64,
    pub kv_seats: Option<f64>,
    pub compute_seats: Option<f64>,
    /// The tier's seated turns (judged, missed) and target (see
    /// [`crate::steering::Steering::seated_lateness`]).
    pub seated: Option<(usize, usize, f64)>,
    /// The pool is busy (prefill use at [`BUSY_PREFILL_USE`], a prefill queue on every worker, or
    /// the tier's decode population at its compute seats).
    pub busy: bool,
    /// The cap never goes under the tier's floor seats, nor under 1.
    pub floor_seats: u64,
}

/// One step of a protect cap: steer the scale on the seated turns, then size the cap. Returns
/// whether the cap moved. While the pool is busy the scale never rises with the judged seated
/// turns under target. With the pool not busy it rises while the tier waits at its cap, late seated
/// turns or not (else the cap can freeze low with the pool idle).
pub fn protect_step(cap: &mut ProtectCap, i: ProtectIn) -> bool {
    let judged = i
        .seated
        .filter(|&(n, _, _)| n >= crate::steering::MIN_JUDGED)
        .map(|(n, miss, target)| (1.0 - miss as f64 / n as f64, target));
    let size = match (i.kv_seats, i.compute_seats) {
        (Some(k), Some(c)) => Some(k.min(c)),
        (k, c) => k.or(c),
    };
    let at_cap = cap.cap.is_some_and(|c| i.seats as f64 + 1.0 > c);
    cap.busy = i.busy;
    cap.seated = i.seated;
    cap.step = "none";
    if let Some((a, target)) = judged.filter(|&(a, t)| a < t)
        && i.busy
        && i.now_s - cap.last_cut_s >= CUT_DWELL_S
    {
        let burn = (1.0 - a) / (1.0 - target).max(1e-9);
        let cut = (CUT_GAIN * (burn - 1.0)).clamp(0.0, MAX_CUT);
        cap.scale = (cap.scale * (1.0 - cut)).max(SCALE_MIN);
        cap.last_cut_s = i.now_s;
        cap.step = "cut";
    } else if i.waiting > 0
        && at_cap
        && (!i.busy || !judged.is_some_and(|(a, t)| a < t))
        && (!i.busy || judged.is_some_and(|(a, t)| a >= t + RISE_MARGIN))
    {
        cap.scale = (cap.scale + RISE_STEP).min(SCALE_MAX);
        cap.step = "rise";
    }
    let floor = i.floor_seats.max(1) as f64;
    let next = size.map(|s| (s * cap.scale).max(floor));
    // Only a whole seat more or less changes what seats.
    let moved = next.map(f64::floor) != cap.cap.map(f64::floor);
    cap.kv_seats = i.kv_seats;
    cap.compute_seats = i.compute_seats;
    cap.cap = next;
    moved
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::m1;
    use crate::session::SeatState;
    use crate::session::tests::{check, session};

    /// The order alone: no tier at a cap of its own.
    fn order_check(
        config: &SessionSchedulerConfig,
        table: &SessionTable,
        now: Instant,
        s: &Session,
    ) -> Result<(), HoldReason> {
        super::order_check(config, table, &BTreeMap::new(), now, s)
    }

    fn no_floors() -> SessionSchedulerConfig {
        let mut c = m1();
        for t in c.admission.tenant_tiers.values_mut() {
            t.floor_seats = 0;
        }
        c
    }

    /// The policy with no cap-exempt tier (gold waits in service order like any tier).
    fn no_exempt(mut c: SessionSchedulerConfig) -> SessionSchedulerConfig {
        c.admission
            .fairness
            .within_tier
            .get_mut("gold")
            .unwrap()
            .preset = Preset::Share;
        c
    }

    fn seat(table: &mut SessionTable, id: &str, tier: &str, at: Instant) {
        let mut s = session(id, tier, at, 10);
        s.state = SeatState::Seated;
        s.seated_at = Some(at);
        table.insert(s);
    }

    /// With the pool idle and the tier waiting at its cap,
    /// late seated turns no longer freeze the cap; with the pool busy they still never raise
    /// it, and a late busy pool still cuts.
    #[test]
    fn a_late_tier_rises_only_while_the_pool_is_idle() {
        let at = |seated, busy, now_s| ProtectIn {
            now_s,
            seats: 10,
            waiting: 5,
            kv_seats: Some(10.0),
            compute_seats: None,
            seated,
            busy,
            floor_seats: 0,
        };
        let mut cap = ProtectCap {
            cap: Some(10.0),
            ..ProtectCap::default()
        };
        let late = Some((40, 10, 0.9));
        protect_step(&mut cap, at(late, false, 100.0));
        assert_eq!(cap.step, "rise", "late, idle: rises");
        assert!((cap.scale - 1.05).abs() < 1e-9);
        let before = cap.scale;
        protect_step(&mut cap, at(late, true, 110.0));
        assert_eq!(cap.step, "cut", "late, busy: cuts");
        assert!(cap.scale < before);
        let before = cap.scale;
        // Busy again within the dwell: no second cut, and no rise.
        protect_step(&mut cap, at(late, true, 120.0));
        assert_eq!((cap.step, cap.scale), ("none", before));
        // Idle but nobody waiting: no rise.
        protect_step(
            &mut cap,
            ProtectIn {
                waiting: 0,
                ..at(late, false, 130.0)
            },
        );
        assert_eq!(cap.step, "none");
    }

    /// Whatever each holds, the better tier's waiter goes first; within a tier the tenant with
    /// fewer seats does, and then the one that has waited longer.
    #[test]
    fn the_better_tier_goes_first_then_the_tenant_with_fewer_seats() {
        let c = no_floors();
        let t0 = Instant::now();
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        for i in 0..8 {
            seat(&mut table, &format!("g{i}"), "gold", t0);
        }
        let of = |id: &str, tenant: &str, at: u64| {
            let mut s = session(id, "silver", t0 + Duration::from_secs(at), 10);
            s.tenant = tenant.into();
            s
        };
        for id in ["s0", "s1"] {
            let mut s = of(id, "many", 0);
            s.state = SeatState::Seated;
            s.seated_at = Some(t0);
            table.insert(s);
        }
        table.insert(of("many-waiter", "many", 1));
        table.insert(of("few-waiter", "few", 5));
        table.insert(of("none-waiter", "none", 6));
        let now = t0 + Duration::from_secs(10);
        let check = |table: &SessionTable, id: &str| {
            order_check(&c, table, now, &table.get(id).unwrap().clone())
        };
        let behind = |ahead: &str| {
            Err(HoldReason::BehindEarlier {
                ahead: ahead.into(),
            })
        };
        assert!(check(&table, "few-waiter").is_ok());
        assert_eq!(check(&table, "none-waiter"), behind("few-waiter"));
        assert_eq!(check(&table, "many-waiter"), behind("few-waiter"));
        table.insert(session("gw", "gold", t0 + Duration::from_secs(9), 10));
        assert!(check(&table, "gw").is_ok());
        assert_eq!(check(&table, "few-waiter"), behind("gw"));
    }

    #[test]
    fn a_tier_under_its_floor_goes_first() {
        let mut c = no_floors();
        let t0 = Instant::now();
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        seat(&mut table, "g0", "gold", t0);
        for i in 0..5 {
            seat(&mut table, &format!("s{i}"), "silver", t0);
        }
        table.insert(session("sw", "silver", t0, 10));
        table.insert(session("gw", "gold", t0 + Duration::from_secs(5), 10));
        let now = t0 + Duration::from_secs(10);
        let sw = table.get("sw").unwrap().clone();
        assert!(order_check(&c, &table, now, &sw).is_err());
        c.admission
            .tenant_tiers
            .get_mut("silver")
            .unwrap()
            .floor_seats = 10;
        assert!(order_check(&c, &table, now, &sw).is_ok());
    }

    #[test]
    fn waiters_of_another_class_never_hold_a_session() {
        let c = no_floors();
        let t0 = Instant::now();
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        let mut b = session("b", "bronze", t0, 10);
        b.class = "best_effort".into();
        table.insert(b);
        table.insert(session("s", "silver", t0, 10));
        table.insert(session("g", "gold", t0 + Duration::from_secs(1), 10));
        let now = t0 + Duration::from_secs(10);
        let g = table.get("g").unwrap().clone();
        let s = table.get("s").unwrap().clone();
        // Gold goes before silver although later, and bronze's
        // best_effort waiter holds neither.
        assert!(order_check(&c, &table, now, &g).is_ok());
        assert_eq!(
            order_check(&c, &table, now, &s),
            Err(HoldReason::BehindEarlier { ahead: "g".into() })
        );
    }

    #[test]
    fn within_a_tenant_first_come_first_served() {
        let c = no_floors();
        let t0 = Instant::now();
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        table.insert(session("big", "silver", t0, 10));
        table.insert(session("small", "silver", t0 + Duration::from_secs(1), 10));
        let now = t0 + Duration::from_secs(10);
        let small = table.get("small").unwrap().clone();
        assert!(order_check(&c, &table, now, &small).is_err());
        // Blocked on its own KV size, it still holds its place.
        table.update("big", |s| s.kv_blocked_since = Some(t0));
        assert!(order_check(&c, &table, now, &small).is_err());
    }

    /// [`rotations`] with every tier that has a waiter short of seats.
    fn rotations_short(
        c: &SessionSchedulerConfig,
        table: &SessionTable,
        now: Instant,
    ) -> Vec<Rotation> {
        let short = table
            .iter()
            .filter(|s| s.is_waiting())
            .map(|s| (s.tier.clone(), 1))
            .collect();
        rotations(c, table, now, &short)
    }

    #[test]
    fn the_cycle_rotates_a_seat_after_its_slice_or_one_turn_past_half_the_bar() {
        let c = no_floors();
        let t0 = Instant::now();
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        seat(&mut table, "seated", "silver", t0);
        table.update("seated", |s| {
            s.at_stop = true;
            s.stops_since_seat = 7
        });
        table.insert(session("waiter", "silver", t0, 10));
        let at = |s| t0 + Duration::from_secs(s);
        assert!(
            rotations_short(&c, &table, at(200)).is_empty(),
            "7 of 8 turns"
        );
        table.update("seated", |s| {
            s.at_stop = true;
            s.stops_since_seat = 8
        });
        let r = rotations_short(&c, &table, at(200));
        assert_eq!(r[0].session, "seated");
        assert_eq!(r[0].why, RotateWhy::Slice);
        table.update("seated", |s| {
            s.at_stop = true;
            s.stops_since_seat = 1
        });
        let r = rotations_short(&c, &table, at(301));
        assert_eq!(r[0].why, RotateWhy::SliceFloor);
        // A seat with a turn in flight, or under a floor, stays.
        table.update("seated", |s| s.in_flight = 1);
        assert!(rotations_short(&c, &table, at(301)).is_empty());
    }

    #[test]
    fn gold_is_never_rotated_and_bronze_yields_to_higher_tiers() {
        let c = no_floors();
        let t0 = Instant::now();
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        seat(&mut table, "gold-seat", "gold", t0);
        table.update("gold-seat", |s| {
            s.at_stop = true;
            s.stops_since_seat = 100
        });
        seat(&mut table, "bronze-seat", "bronze", t0);
        table.insert(session("gold-waiter", "gold", t0, 10));
        // Between two requests of one turn the bronze seat yields to no one.
        assert!(rotations_short(&c, &table, t0 + Duration::from_secs(60)).is_empty());
        table.update("bronze-seat", |s| s.at_stop = true);
        let r = rotations_short(&c, &table, t0 + Duration::from_secs(60));
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].session, "bronze-seat");
        assert_eq!(r[0].why, RotateWhy::Yield);
        // A bronze waiter does not take another bronze seat before it has had a turn.
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        seat(&mut table, "bronze-seat", "bronze", t0);
        table.insert(session("bronze-waiter", "bronze", t0, 10));
        assert!(rotations_short(&c, &table, t0 + Duration::from_secs(60)).is_empty());
        table.update("bronze-seat", |s| {
            s.at_stop = true;
            s.stops_since_seat = 1
        });
        assert_eq!(
            rotations_short(&c, &table, t0 + Duration::from_secs(60))[0].why,
            RotateWhy::Share
        );
    }

    /// At a stopping point the seat with the most hinted think still to go rotates out
    /// first, before the longest seated.
    #[test]
    fn think_left_picks_the_seat_away_longest() {
        let c = no_floors();
        let t0 = Instant::now();
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        seat(&mut table, "long-seated", "bronze", t0);
        seat(&mut table, "away", "bronze", t0 + Duration::from_secs(10));
        for (id, think) in [("long-seated", 40.0), ("away", 900.0)] {
            table.update(id, |s| {
                s.at_stop = true;
                s.stops_since_seat = 1;
                s.last_request_end = Some(t0 + Duration::from_secs(20));
                s.hints.next_think_s = Some(think);
            });
        }
        table.insert(session("waiter", "bronze", t0, 10));
        let at = t0 + Duration::from_secs(60);
        assert_eq!(think_left(table.get("away").unwrap(), at), 860.0);
        assert_eq!(think_left(table.get("long-seated").unwrap(), at), 0.0);
        assert_eq!(rotations_short(&c, &table, at)[0].session, "away");
    }

    /// The seat of a user who seems to have gone goes before a lower tier's and before one still
    /// away as hinted, and gives no slice. Without a hint that takes 10 minutes, not 2.
    #[test]
    fn a_seat_whose_user_has_gone_goes_first() {
        let c = no_floors();
        let t0 = Instant::now();
        let run = |hint: Option<f64>, idle_s: u64| {
            let mut table = SessionTable::new(64);
            table.set_pass_rule(PassRule::from_config(&c));
            let at = t0 + Duration::from_secs(3_600);
            for (id, tier, idle, think) in [
                ("bronze", "bronze", 60, Some(900.0)),
                ("gone", "silver", idle_s, hint),
            ] {
                seat(&mut table, id, tier, t0);
                table.update(id, |s| {
                    s.at_stop = true;
                    s.stops_since_seat = 1;
                    s.last_request_end = Some(at - Duration::from_secs(idle));
                    s.hints.next_think_s = think;
                });
            }
            table.insert(session("waiter", "silver", at, 10));
            let r = &rotations_short(&c, &table, at)[0];
            (r.session.clone(), r.why)
        };
        let gone = ("gone".to_owned(), RotateWhy::Gone);
        let bronze = ("bronze".to_owned(), RotateWhy::Yield);
        assert_eq!(run(Some(45.0), 119), bronze);
        assert_eq!(run(Some(45.0), 120), gone);
        assert_eq!(run(Some(300.0), 599), bronze, "twice the hinted think");
        assert_eq!(run(Some(300.0), 600), gone);
        assert_eq!(run(None, 599), bronze);
        assert_eq!(run(None, 600), gone);
    }

    /// With no think hints at all every seat
    /// scores 0 and the tie goes to the longest seated, whatever order the seats were seated
    /// or inserted in.
    #[test]
    fn think_left_without_hints_is_the_seated_order() {
        for order in [[0u64, 10, 20], [20, 0, 10], [10, 20, 0]] {
            let c = no_floors();
            let t0 = Instant::now();
            let mut table = SessionTable::new(64);
            table.set_pass_rule(PassRule::from_config(&c));
            for (id, off) in ["x", "y", "z"].into_iter().zip(order) {
                seat(&mut table, id, "bronze", t0 + Duration::from_secs(off));
                table.update(id, |s| {
                    s.at_stop = true;
                    s.stops_since_seat = 1;
                    s.last_request_end = Some(t0 + Duration::from_secs(30));
                    s.hints.next_think_s = None;
                });
                assert_eq!(think_left(table.get(id).unwrap(), t0), 0.0);
            }
            table.insert(session("waiter", "bronze", t0, 10));
            let at = t0 + Duration::from_secs(60);
            let think = rotations_short(&c, &table, at);
            let first = ["x", "y", "z"][order.iter().position(|&o| o == 0).unwrap()];
            assert_eq!(think[0].session, first, "{order:?}: longest seated");
        }
    }

    /// Hinted and unhinted seats mixed under `think_left`. Only a hinted think still to go
    /// moves a seat ahead; a seat without a hint counts as 0, the same as a hinted seat whose
    /// think has run out, and those go by seated time (either way round). An unhinted seat is
    /// never put behind a hinted seat that is back (think run out) or ahead of one still away.
    #[test]
    fn think_left_mixed_hinted_and_unhinted_seats() {
        let run = |seats: &[(&str, u64, Option<f64>)]| {
            let c = no_floors();
            let t0 = Instant::now();
            let mut table = SessionTable::new(64);
            table.set_pass_rule(PassRule::from_config(&c));
            for &(id, off, think) in seats {
                seat(&mut table, id, "bronze", t0 + Duration::from_secs(off));
                table.update(id, |s| {
                    s.at_stop = true;
                    s.stops_since_seat = 1;
                    s.last_request_end = Some(t0 + Duration::from_secs(30));
                    s.hints.next_think_s = think;
                });
            }
            table.insert(session("waiter", "bronze", t0, 10));
            rotations_short(&c, &table, t0 + Duration::from_secs(60))[0]
                .session
                .clone()
        };
        // A hinted seat still away (870 s left) goes first, even seated last.
        let away = ("away", 20, Some(900.0));
        assert_eq!(run(&[("plain", 0, None), away]), "away");
        // A hinted seat whose think ran out (30 s hint, idle 30 s) ties the unhinted seat at 0:
        // the longest seated goes, whichever carries the hint.
        assert_eq!(
            run(&[("plain", 0, None), ("back", 10, Some(30.0))]),
            "plain"
        );
        assert_eq!(run(&[("plain", 10, None), ("back", 0, Some(30.0))]), "back");
        // A zero hint is the same as none.
        assert_eq!(run(&[("plain", 10, None), ("zero", 0, Some(0.0))]), "zero");
        assert_eq!(run(&[("plain", 0, None), ("zero", 10, Some(0.0))]), "plain");
    }

    /// For a waiter of the top tier the lowest tier's seat goes first, whatever the tiers are
    /// called and however long each has been seated.
    #[test]
    fn the_lowest_tiers_seat_goes_first_whatever_its_name() {
        let t0 = Instant::now();
        for names in [
            ["a", "m", "z"],
            ["a", "z", "m"],
            ["m", "a", "z"],
            ["m", "z", "a"],
            ["z", "a", "m"],
            ["z", "m", "a"],
        ] {
            let c = crate::tier_tests::tests::three_tiers(names);
            let [top, middle, last] = names;
            let mut table = SessionTable::new(64);
            table.set_pass_rule(PassRule::from_config(&c));
            // Two of the middle tier, over its floor of one, seated before the last tier's.
            for (id, tier, at) in [("x", middle, 0), ("w", middle, 0), ("y", last, 10)] {
                seat(&mut table, id, tier, t0 + Duration::from_secs(at));
                table.update(id, |s| {
                    s.at_stop = true;
                    s.stops_since_seat = 8;
                });
            }
            table.insert(session("waiter", top, t0, 10));
            let short = BTreeMap::from([(top.to_owned(), 1)]);
            let at = |s| t0 + Duration::from_secs(s);
            let first = |table: &SessionTable| rotations(&c, table, at(200), &short)[0].clone();
            let r = first(&table);
            assert_eq!(
                (r.session.as_str(), r.why),
                ("y", RotateWhy::Yield),
                "{names:?}"
            );
            // With the last tier's seat busy the middle tier gives one up.
            table.update("y", |s| s.in_flight = 1);
            assert_eq!(first(&table).why, RotateWhy::Slice, "{names:?}");
        }
    }

    #[test]
    fn a_seat_rotates_only_for_a_tier_short_of_seats() {
        let c = no_floors();
        let t0 = Instant::now();
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        seat(&mut table, "seated", "silver", t0);
        table.update("seated", |s| {
            s.at_stop = true;
            s.stops_since_seat = 8
        });
        table.insert(session("waiter", "silver", t0, 10));
        let at = |s| t0 + Duration::from_secs(s);
        let none = BTreeMap::new();
        let silver = BTreeMap::from([("silver".to_owned(), 1)]);
        // Waited 200 s, a full slice given: nothing while silver has room.
        assert!(rotations(&c, &table, at(200), &none).is_empty());
        // Short: no wait needed, the slice is (8 turns and silver's 120 s min seat).
        let r = rotations(&c, &table, at(130), &silver);
        assert_eq!(
            (r[0].session.as_str(), r[0].why),
            ("seated", RotateWhy::Slice)
        );
        table.update("seated", |s| s.stops_since_seat = 7);
        assert!(
            rotations(&c, &table, at(130), &silver).is_empty(),
            "7 of 8 turns"
        );
        // Past half the bar (max wait between turns) one turn is enough, short or not.
        let r = rotations(&c, &table, at(301), &silver);
        assert_eq!(r[0].why, RotateWhy::SliceFloor);
        // Another tier short does not rotate silver's seat for silver.
        let gold = BTreeMap::from([("gold".to_owned(), 1)]);
        assert!(rotations(&c, &table, at(301), &gold).is_empty());
    }

    /// A family with a request open (a subagent on its seat in flight) is not at a stopping
    /// point and is never picked; once every member is idle, its root's stopping point picks
    /// it. The idle-seat fallback is the family's: `STOP_IDLE_S` since its
    /// last open request ended.
    #[test]
    fn a_family_is_picked_only_with_no_request_open() {
        let c = no_floors();
        let t0 = Instant::now();
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        seat(&mut table, "root", "silver", t0);
        table.update("root", |s| {
            s.at_stop = true;
            s.stops_since_seat = 8
        });
        let mut child = session("root:a", "silver", t0, 10);
        child.parent = Some("root".into());
        child.up = Some("root".into());
        child.state = SeatState::Seated;
        child.in_flight = 1;
        table.insert(child);
        table.insert(session("waiter", "silver", t0, 10));
        let short = BTreeMap::from([("silver".to_owned(), 1)]);
        let now = t0 + Duration::from_secs(130);
        assert!(rotations(&c, &table, now, &short).is_empty());
        table.update("root:a", |s| s.in_flight = 0);
        let r = rotations(&c, &table, now, &short);
        assert_eq!(r[0].session, "root", "the root stands for its family");
        // Not at a stopping point: the family's last request ended 90 s ago, under idle_s,
        // though the root's own ended 190 s ago.
        table.update("root", |s| {
            s.at_stop = false;
            s.last_request_end = Some(t0);
            s.family_last_end = Some(t0 + Duration::from_secs(100));
        });
        let at = |secs| t0 + Duration::from_secs(secs);
        assert!(rotations(&c, &table, at(190), &short).is_empty());
        assert_eq!(
            rotations(&c, &table, at(230), &short).len(),
            1,
            "family idle idle_s"
        );
    }

    /// Two of three seats may go, but the tier has a floor of two.
    #[test]
    fn several_seats_go_at_once_down_to_the_floor() {
        let mut c = no_floors();
        let t0 = Instant::now();
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        for id in ["a", "b", "c"] {
            seat(&mut table, id, "silver", t0);
            table.update(id, |s| {
                s.at_stop = true;
                s.stops_since_seat = 8
            });
        }
        table.insert(session("waiter", "silver", t0, 10));
        let two = BTreeMap::from([("silver".to_owned(), 2)]);
        let at = t0 + Duration::from_secs(130);
        assert_eq!(rotations(&c, &table, at, &two).len(), 2);
        c.admission
            .tenant_tiers
            .get_mut("silver")
            .unwrap()
            .floor_seats = 2;
        assert_eq!(rotations(&c, &table, at, &two).len(), 1);
    }

    #[test]
    fn a_line_needs_the_pace_of_its_most_pressed_waiter() {
        assert_eq!(line_needs(Vec::new(), 200.0), 0.0);
        // Aims at 180 s: the third in line has 170 s left, the first 80 s.
        assert_eq!(line_needs(vec![10.0, 100.0, 10.0], 200.0), 3.0 / 170.0);
        assert_eq!(line_needs(vec![10.0, 150.0, 10.0], 200.0), 1.0 / 30.0);
        // Past the limit: at the next look.
        assert_eq!(line_needs(vec![500.0, 500.0], 200.0), 2.0 / ROTATE_CHECK_S);
    }

    #[test]
    fn the_pace_is_one_per_look_or_what_the_line_needs() {
        let t0 = Instant::now();
        let at = |s| t0 + Duration::from_secs(s);
        let mut p = Pace::default();
        assert_eq!(p.allow(at(0), 0.0), 1);
        p.gave(at(0));
        assert_eq!(p.allow(at(1), 0.0), 0, "a look out of turn");
        assert_eq!(p.allow(at(5), 0.0), 1);
        assert_eq!(p.allow(at(500), 0.0), 1, "unused looks do not add up");
        // 0.5 a second: 2.5 per look, so 2 and 3 in turn while the waiters take them.
        let mut given = 0;
        for look in 0..20 {
            let now = at(505 + 5 * look);
            for _ in 0..p.allow(now, 0.5) {
                p.gave(now);
                p.took();
                given += 1;
            }
        }
        assert_eq!(given, 51, "50, and the one not used at 500 s");
        // Nobody takes them: back to one per look.
        for look in 0..4 {
            let now = at(700 + 5 * look);
            let n = p.allow(now, 0.5);
            assert_eq!(n, if look == 0 { 3 } else { 1 }, "look {look}");
            (0..n).for_each(|_| p.gave(now));
        }
    }

    #[test]
    fn a_tier_at_its_floor_keeps_its_seats() {
        let mut c = no_floors();
        c.admission
            .tenant_tiers
            .get_mut("silver")
            .unwrap()
            .floor_seats = 1;
        let t0 = Instant::now();
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        seat(&mut table, "seated", "silver", t0);
        table.update("seated", |s| {
            s.at_stop = true;
            s.stops_since_seat = 9
        });
        table.insert(session("waiter", "gold", t0, 10));
        assert!(rotations_short(&c, &table, t0 + Duration::from_secs(400)).is_empty());
    }

    fn warm(id: &str, tier: &str, at: Instant) -> Session {
        let mut s = session(id, tier, at, 10);
        s.hbm_resident = true;
        s
    }

    /// HBM residency is only a small ordering preference. A waiter whose KV is
    /// in HBM goes ahead of a waiter of its tenant that started up to
    /// `HBM_PREFERENCE` earlier, and no further.
    #[test]
    fn an_hbm_resident_waiter_goes_ahead_only_within_the_slack() {
        let c = no_floors();
        let t0 = Instant::now();
        let now = t0 + Duration::from_secs(10);
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        table.insert(session("cold", "silver", t0, 10));
        table.insert(warm("warm", "silver", t0 + Duration::from_secs(1)));
        let get = |t: &SessionTable, id: &str| t.get(id).unwrap().clone();
        assert!(order_check(&c, &table, now, &get(&table, "warm")).is_ok());
        assert_eq!(
            order_check(&c, &table, now, &get(&table, "cold")),
            Err(HoldReason::BehindEarlier {
                ahead: "warm".into()
            })
        );
        // 3 s later than the cold waiter is past the 2 s slack: it waits behind it.
        let mut later = SessionTable::new(64);
        later.set_pass_rule(PassRule::from_config(&c));
        later.insert(session("cold", "silver", t0, 10));
        later.insert(warm("late", "silver", t0 + Duration::from_secs(3)));
        check(&later);
        assert_eq!(
            order_check(&c, &later, now, &get(&later, "late")),
            Err(HoldReason::BehindEarlier {
                ahead: "cold".into()
            })
        );
        check(&table);
    }

    /// The preference moves a waiter only among waiters tied with it on tier and tenant seats:
    /// never past a higher tier, a tier under its floor, or a tenant with a lower load.
    #[test]
    fn the_hbm_preference_never_crosses_a_tier_a_floor_or_a_lower_load() {
        let mut c = no_floors();
        let t0 = Instant::now();
        let now = t0 + Duration::from_secs(10);
        let get = |t: &SessionTable, id: &str| t.get(id).unwrap().clone();

        // A higher tier: equal loads tie to gold, however early and warm the silver waiter.
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        table.insert(warm("s", "silver", t0));
        table.insert(session("g", "gold", t0 + Duration::from_secs(5), 10));
        assert_eq!(
            order_check(&c, &table, now, &get(&table, "s")),
            Err(HoldReason::BehindEarlier { ahead: "g".into() })
        );

        // A tier under its floor goes first, however early and warm the gold waiter (gold
        // not exempt here: an exempt tier waits behind no lower tier at all).
        c = no_exempt(c);
        c.admission
            .tenant_tiers
            .get_mut("silver")
            .unwrap()
            .floor_seats = 1;
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        table.insert(warm("g", "gold", t0));
        table.insert(session("s", "silver", t0 + Duration::from_secs(5), 10));
        assert_eq!(
            order_check(&c, &table, now, &get(&table, "g")),
            Err(HoldReason::BehindEarlier { ahead: "s".into() })
        );

        // A tenant with a lower load goes first, however early and warm the other's waiter.
        let c = no_floors();
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        let mut seated = session("a0", "silver", t0, 10);
        seated.tenant = "A".into();
        seated.state = SeatState::Seated;
        table.insert(seated);
        let mut a = warm("a", "silver", t0);
        a.tenant = "A".into();
        table.insert(a);
        let mut b = session("b", "silver", t0 + Duration::from_secs(5), 10);
        b.tenant = "B".into();
        table.insert(b);
        assert_eq!(
            order_check(&c, &table, now, &get(&table, "a")),
            Err(HoldReason::BehindEarlier { ahead: "b".into() })
        );
        check(&table);
    }

    /// The gate's fast path (`State::check`): a waiter behind a waiter of its own tenant that
    /// holds its place always waits behind someone, whatever the other tenants hold and as
    /// marks flip; one that is not may or may not, and takes the full path.
    #[test]
    fn a_waiter_held_by_its_own_tenant_always_waits_behind_someone() {
        let t0 = Instant::now();
        let c = no_floors();
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        let mut x: u64 = 11;
        let mut next = || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            x >> 33
        };
        for i in 0..90u64 {
            let tier = ["gold", "silver", "silver", "bronze"][(next() % 4) as usize];
            let mut s = waiter(
                &format!("w{i:03}"),
                &format!("t{}", next() % 5),
                tier,
                t0 + Duration::from_secs(i),
            );
            match next() % 6 {
                0 | 1 => s.gate_passed = Some(t0),
                2 => s.absent = true,
                _ => {}
            }
            table.insert(s);
        }
        for i in 0..12u64 {
            seat(
                &mut table,
                &format!("seated{i}"),
                ["gold", "silver"][(i % 2) as usize],
                t0,
            );
        }
        check(&table);
        let (mut held, mut free) = (0, 0);
        for step in 0..8u64 {
            let now = t0 + Duration::from_secs(step * 120);
            for i in 0..90u64 {
                let Some(s) = table.get(&format!("w{i:03}")).cloned() else {
                    continue;
                };
                if table.held_by_own_tenant(&s, now) {
                    held += 1;
                    assert!(
                        matches!(
                            order_check(&c, &table, now, &s),
                            Err(HoldReason::BehindEarlier { .. })
                        ),
                        "{} at {step}",
                        s.id
                    );
                } else {
                    free += 1;
                }
            }
        }
        assert!(
            held > 100 && free > 50,
            "both paths are exercised: {held} {free}"
        );
    }

    fn waiter(id: &str, tenant: &str, tier: &str, at: Instant) -> Session {
        let mut s = session(id, tier, at, 10);
        s.tenant = tenant.into();
        if tier == "bronze" {
            s.class = "best_effort".into();
        }
        s
    }

    /// A waiter the gate let go (`gate_passed`, waiting on router room) holds its place
    /// for `ROUTER_WAIT_PASS`, then none: the order and the own-tenant shortcut skip it, in its
    /// tenant and across tenants, and it holds its place again once the mark clears.
    #[test]
    fn a_waiter_the_gate_let_go_holds_no_place() {
        let c = no_floors();
        let t0 = Instant::now();
        let at = |s| t0 + Duration::from_secs(s);
        let now = at(100);
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        table.insert(waiter("g1", "G", "gold", at(1)));
        table.insert(waiter("g2", "G", "gold", at(2)));
        table.insert(waiter("s1", "S", "silver", at(3)));
        let get = |t: &SessionTable, id: &str| t.get(id).unwrap().clone();
        let behind = |id: &str| Err(HoldReason::BehindEarlier { ahead: id.into() });
        let order = |t: &SessionTable, id: &str, at: Instant| order_check(&c, t, at, &get(t, id));
        assert_eq!(order(&table, "g2", now), behind("g1"));
        assert_eq!(order(&table, "s1", now), behind("g1"));
        assert!(table.held_by_own_tenant(&get(&table, "g2"), now));
        // Let go at `now`: it keeps its place until ROUTER_WAIT_PASS has passed.
        table.update("g1", |s| s.gate_passed = Some(now));
        check(&table);
        assert_eq!(order(&table, "g2", now), behind("g1"));
        assert!(table.held_by_own_tenant(&get(&table, "g2"), now));
        let later = now + crate::session::ROUTER_WAIT_PASS;
        // The sweep's advance says a head the gate let go turned passable (it wakes the gate).
        assert!(table.advance(later));
        check(&table);
        assert!(order(&table, "g2", later).is_ok());
        assert!(!table.held_by_own_tenant(&get(&table, "g2"), later));
        assert_eq!(order(&table, "s1", later), behind("g2"));
        table.update("g1", |s| s.gate_passed = None);
        check(&table);
        assert_eq!(order(&table, "g2", later), behind("g1"));
        assert_eq!(order(&table, "s1", later), behind("g1"));
    }

    /// A cap-exempt tier (gold) is never held back for a lower tier. A gold
    /// waiter behind a silver waiter (which a cap gold skips may hold) goes on its own fit;
    /// it still waits behind earlier gold, silver still waits behind gold, and bronze's order
    /// is unchanged.
    #[test]
    fn an_exempt_waiter_never_waits_behind_a_lower_tier() {
        // Silver has no seat, so under a floor of one it goes ahead of gold.
        let plain = no_floors();
        let mut c = plain.clone();
        let silver = c.admission.tenant_tiers.get_mut("silver").unwrap();
        silver.floor_seats = 1;
        assert!(c.cap_exempt("gold") && !c.cap_exempt("silver") && !c.cap_exempt("bronze"));
        let t0 = Instant::now();
        let at = |s| t0 + Duration::from_secs(s);
        let now = at(100);
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        for i in 0..8 {
            let mut g = waiter(&format!("g{i}"), "G", "gold", t0);
            g.state = SeatState::Seated;
            g.seated_at = Some(t0);
            table.insert(g);
        }
        table.insert(waiter("s1", "S", "silver", at(1)));
        table.insert(waiter("g1", "G", "gold", at(2)));
        table.insert(waiter("g2", "G", "gold", at(3)));
        table.insert(waiter("s2", "S", "silver", at(4)));
        check(&table);
        let get = |t: &SessionTable, id: &str| t.get(id).unwrap().clone();
        let behind = |id: &str| Err(HoldReason::BehindEarlier { ahead: id.into() });

        // Gold behind a silver waiter: judged on its own fit.
        assert!(order_check(&c, &table, now, &get(&table, "g1")).is_ok());
        // Gold behind earlier gold of its own tenant still waits.
        assert_eq!(
            order_check(&c, &table, now, &get(&table, "g2")),
            behind("g1")
        );
        // Silver keeps its order: s1 first, s2 behind it.
        assert!(order_check(&c, &table, now, &get(&table, "s1")).is_ok());
        assert_eq!(
            order_check(&c, &table, now, &get(&table, "s2")),
            behind("s1")
        );
        // Not exempt (gold on `share`): gold waits behind silver as before.
        assert_eq!(
            order_check(&no_exempt(c.clone()), &table, now, &get(&table, "g1")),
            behind("s1")
        );
        // Gold behind another gold tenant with fewer seats waits.
        table.insert(waiter("h1", "H", "gold", at(5)));
        assert_eq!(
            order_check(&c, &table, now, &get(&table, "g1")),
            behind("h1")
        );

        // Silver at its floor waits behind gold.
        let c = plain;
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        table.insert(waiter("s", "S", "silver", t0));
        table.insert(waiter("g", "G", "gold", at(1)));
        assert_eq!(order_check(&c, &table, now, &get(&table, "s")), behind("g"));
        assert!(order_check(&c, &table, now, &get(&table, "g")).is_ok());

        // Bronze unchanged: a bronze tenant waits behind a bronze tenant with fewer seats.
        let mut table = SessionTable::new(64);
        table.set_pass_rule(PassRule::from_config(&c));
        let mut seated = waiter("a0", "A", "bronze", t0);
        seated.state = SeatState::Seated;
        seated.seated_at = Some(t0);
        table.insert(seated);
        table.insert(waiter("a1", "A", "bronze", t0));
        table.insert(waiter("b1", "B", "bronze", at(1)));
        check(&table);
        assert_eq!(
            order_check(&c, &table, now, &get(&table, "a1")),
            behind("b1")
        );
        assert!(order_check(&c, &table, now, &get(&table, "b1")).is_ok());
    }
}
