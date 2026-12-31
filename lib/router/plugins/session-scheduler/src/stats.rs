// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fire counters: how often each configured check, cap and loop acted in a run, always kept
//! (plain integer adds under the scheduler's lock) and reported with each metrics report and
//! once when the scheduler is dropped, as a `session_scheduler::stats` log line and, with
//! `DYN_SESSION_SCHEDULER_LOG_DIR`, a `scheduler.stats.jsonl` line.
//!
//! A knob that never fired did nothing. Every configured knob is listed with its count, so a zero shows.
//!
//! Hold counts are new holds: a waiting session's verdict changed to that reason (the hold
//! log's lines, kept whether or not the log is on). `checks` counts every gate evaluation that
//! held, so a head held all run shows there too.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::config::{Preset, SessionSchedulerConfig};
use crate::fairness::{RotateWhy, StopBy};

/// The reasons a waiting session is held, by [`crate::admission::HoldReason::name`]. `decode_cap`
/// is not one: it holds a turn, not a session, and is counted in [`Counters::decode_cap_holds`].
pub const HOLD_REASONS: [&str; 8] = [
    "behind_earlier",
    "kv_budget",
    "ttft",
    "decode",
    "livecap",
    "prefill_rho",
    "protect_cap",
    "family_cap",
];

/// The reasons the gate holds a turn of a family that has a seat: the decode cap by the limit that
/// binds ([`crate::admission::DecodeCapBound::key`]), KV room, and the family's share of turns.
pub const TURN_HOLD_REASONS: [&str; 5] = [
    "max_num_seqs",
    "forecast",
    "prefill",
    "kv_budget",
    "family_cap",
];

/// One hold reason's counts.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct HoldCount {
    /// New holds (a session's verdict changed to this reason).
    pub held: u64,
    /// Gate evaluations that held for this reason.
    pub checks: u64,
    /// New holds per tier.
    pub by_tier: BTreeMap<String, u64>,
}

/// Every counter. Field names are the stats line's keys.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Counters {
    pub holds: BTreeMap<&'static str, HoldCount>,
    /// A `fit_at_limit` session seated at its wait limit past the order or a non-KV check.
    pub fit_at_limit: u64,
    /// A seated session's turn held because its HOT booking did not fit (kv_aware).
    pub seated_turn_holds: u64,
    /// Gate answers that held a turn at the decode cap (every ask, as
    /// `seated_turn_holds`; a held turn is asked again on each notify).
    pub decode_cap_holds: u64,
    /// `decode_cap_holds` by the limit that bound (`max_num_seqs`, `forecast`).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub decode_cap_holds_by: BTreeMap<&'static str, u64>,
    /// Turns (attempts) the decode cap held at least once.
    #[serde(skip_serializing_if = "is_zero")]
    pub decode_cap_turns_held: u64,
    /// Times a decode rank's turns in flight went over its `max_num_seqs` (each crossing
    /// once; tracked whether or not anything holds at the limit).
    pub decode_over_limit: u64,
    /// New `kv_budget` holds that fit without the room kept for other tiers (`kv_reserve`, or
    /// other tiers' floors).
    pub reserve_bound: u64,
    /// Turns refused at their wait limit.
    pub expired: u64,
    /// Sessions seated, and of them: under their tier's floor, passing an earlier KV-blocked
    /// waiter of their tenant and class, passing an away waiter that
    /// gave up its place, ahead of an earlier waiter by HBM residency, a
    /// retry that kept its place.
    pub seated: u64,
    pub seated_under_floor: u64,
    pub passed_away: u64,
    pub hbm_ahead: u64,
    /// Seatings of a waiter whose place its family's attained service moved later.
    pub served_later: u64,
    pub retry_kept_place: u64,
    /// New `behind_earlier` holds whose session ahead is away.
    pub away_held_place: u64,
    /// Rotations by why (`slice` and `slice_floor` are the cycle preset; `share` and `yield`
    /// the share preset).
    pub rotations: BTreeMap<&'static str, u64>,
    /// Rotations by the stopping point they were made at (`hint`, `gap`, `max_requests`,
    /// `idle`: [`crate::fairness::StopBy`]).
    pub rotations_by_stop: BTreeMap<&'static str, u64>,
    /// Rotations by (why, stopping point) together, for the `rotations_total` metric. Not in
    /// the stats line, which has both splits above.
    #[serde(skip)]
    pub rotations_joint: BTreeMap<(&'static str, &'static str), u64>,
    /// Stopping points reached at a request's end, by rule (`hint`, `gap`, `max_requests`);
    /// an idle seat is one only when a rotation looks, so idle shows in `rotations_by_stop`.
    pub stopping_points: BTreeMap<&'static str, u64>,
    pub idle_ends: u64,
    pub overdue_ends: u64,
    /// Waiting family roots parked again because their family's last waiting request
    /// left unserved (a member's cancel, refusal or overdue retry): nothing left to admit.
    pub lobby_no_request: u64,
    pub session_final_ends: u64,
    /// Family events: orphan families headed, heads adopted by their arriving parent, members
    /// promoted to root when a root left play.
    pub family_orphans: u64,
    pub family_adoptions: u64,
    pub family_promotions: u64,
    /// Sub-agents that went on with the seat their family had until its last request ended.
    pub family_seats_kept: u64,
    /// Subagents whose (tier, class) differs from their family root's: each made a family of
    /// its own.
    pub family_mismatches: u64,
    /// Turns sent with another tier or class than their session's first: the session keeps the
    /// pair it has. Left out while zero.
    #[serde(skip_serializing_if = "is_zero")]
    pub pair_changes: u64,
    /// Requests that named a tier the policy does not have, served as the default tier. Left out
    /// while zero.
    #[serde(skip_serializing_if = "is_zero")]
    pub unknown_tiers: u64,
    /// Batch-yield steps with the level above 0, its moves, and its highest level.
    pub batch_yield_on_steps: u64,
    pub batch_yield_moves: u64,
    pub batch_yield_max: f64,
    /// The sum of the level over yield steps (mean level = sum / steps).
    #[serde(skip_serializing_if = "is_zero_f")]
    pub batch_yield_level_sum: f64,
    /// Protect-cap steps that moved a cap.
    pub protect_cap_moves: u64,
    /// Decode picks (from the decode picker sharing this scheduler's slot).
    pub decode_picks: u64,
    /// Decode picks moved off the least-loaded worker, outside the class's own workers, and over
    /// the worker's limit; and now the workers set aside for filler and the ones the target
    /// classes need. Left out while zero.
    #[serde(skip_serializing_if = "is_zero")]
    pub decode_groups_moved: u64,
    #[serde(skip_serializing_if = "is_zero")]
    pub decode_groups_overflow: u64,
    #[serde(skip_serializing_if = "is_zero")]
    pub decode_groups_over_cap: u64,
    #[serde(skip_serializing_if = "is_zero")]
    pub decode_groups_filler: u64,
    #[serde(skip_serializing_if = "is_zero")]
    pub decode_groups_need: u64,
    /// Requests with no session id, each gated as a one-request session (should not
    /// happen).
    pub sessionless: u64,
    /// The turn table at its cap: turns refused (429) because every tracked turn was
    /// waiting or in flight, and turns dropped because their finish or refusal never arrived;
    /// queue heads held because the scheduler did not track their turn though it knew their
    /// session. Left out of the stats line while zero.
    #[serde(skip_serializing_if = "is_zero")]
    pub turn_table_full: u64,
    #[serde(skip_serializing_if = "is_zero")]
    pub turn_table_evicted: u64,
    #[serde(skip_serializing_if = "is_zero")]
    pub unknown_turn_holds: u64,
    /// Drift alarms raised: engine-reported KV use and the TOTAL booking apart by more than
    /// `DRIFT_ALARM` of the pool's KV.
    pub kv_drift_alarms: u64,
    /// Episodes of a seated-context (TOTAL) pool with HBM but no DRAM: seats booked on HBM
    /// alone (`State::check_dram`). Left out of the stats line while zero.
    #[serde(skip_serializing_if = "is_zero")]
    pub kv_no_dram_alarms: u64,
    /// Per tier, parked sessions whose next turn came back.
    pub parked_returns: BTreeMap<String, u64>,
    /// Bookings that shrank to a shorter prompt, by why: `hint` (the client said it compacted)
    /// or `halved` (the prompt fell below half the booking). Left out while there are none.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub booking_shrinks: BTreeMap<&'static str, u64>,
    /// Per tier, turns of a known session (seated, parked or idle-ended) that came more than
    /// an hour after its last turn ended (state lost at `idle_end_s` 3600).
    pub returns_after_long_idle: BTreeMap<String, u64>,
    /// Idle seats ended for a head held on TOTAL.
    pub idle_seat_yields: u64,
    /// Idle seats ended to bring booked TOTAL from above the high-water mark down to the
    /// low-water mark.
    pub idle_headroom_ends: u64,
    /// Idle seats on a hinted long think ended for a held TOTAL head of their tier or higher.
    /// Left out of the stats line while zero.
    #[serde(skip_serializing_if = "is_zero")]
    pub idle_long_ends: u64,
    /// Requests of an away session (a turn refused at its wait limit) whose stable turn id
    ///  named another turn: the client gave up the refused turn, so the new one started
    /// its own clock and wait instead of taking the refused turn's place. Left out of the
    /// stats line while zero.
    #[serde(skip_serializing_if = "is_zero")]
    pub retry_other_turn: u64,
    /// `admission.rotation_admission`: families the gate admitted and refused, keyed
    /// `<tier>/<kind>` (`new`, `lapsed`); leases that ran out, per tier; times admission closed,
    /// per tier; parked bookings released at lease expiry and on a probe's eviction, per tier. Left
    /// out while empty.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub rotation_admitted: BTreeMap<String, u64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub rotation_refused: BTreeMap<String, u64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub lease_expiries: BTreeMap<String, u64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub rotation_closings: BTreeMap<String, u64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub rotation_unseats_held: BTreeMap<String, u64>,
}

fn is_zero_f(x: &f64) -> bool {
    *x == 0.0
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// The counters and the per-session last verdict (with the session's tier) that tells a new
/// hold from a repeat.
#[derive(Debug, Default)]
pub struct Stats {
    pub c: Counters,
    last: crate::IdMap<String, (&'static str, String)>,
}

/// One configured knob and its fire count.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Knob {
    pub knob: &'static str,
    pub configured: bool,
    pub fired: u64,
    pub what: &'static str,
}

impl Stats {
    /// A gate verdict on a waiting session: `verdict` is a hold reason's name or `admit`.
    pub fn verdict(&mut self, session: &str, tier: &str, verdict: &'static str) {
        if verdict == "admit" {
            self.last.remove(session);
            return;
        }
        let h = self.c.holds.entry(verdict).or_default();
        h.checks += 1;
        if self.last.get(session).is_some_and(|(v, _)| *v == verdict) {
            return;
        }
        h.held += 1;
        *h.by_tier.entry(tier.to_owned()).or_default() += 1;
        self.last
            .insert(session.to_owned(), (verdict, tier.to_owned()));
    }

    /// Whether `session`'s last hold was `verdict` (and it was not admitted since).
    pub fn last_is(&self, session: &str, verdict: &str) -> bool {
        self.last.get(session).is_some_and(|(v, _)| *v == verdict)
    }

    /// Whether this verdict on `session` is a new hold (call before [`Self::verdict`]).
    pub fn is_new(&self, session: &str, verdict: &'static str) -> bool {
        verdict != "admit" && self.last.get(session).is_none_or(|(v, _)| *v != verdict)
    }

    /// Sessions held now, by tier and the reason of their latest hold (a session leaves this
    /// when admitted, seated, refused or gone).
    pub fn held_now(&self) -> BTreeMap<String, BTreeMap<&'static str, u64>> {
        let mut out: BTreeMap<String, BTreeMap<&'static str, u64>> = BTreeMap::new();
        for (verdict, tier) in self.last.values() {
            *out.entry(tier.clone())
                .or_default()
                .entry(*verdict)
                .or_default() += 1;
        }
        out
    }

    /// The session left the lobby (seated, refused or gone).
    pub fn forget(&mut self, session: &str) {
        self.last.remove(session);
    }

    pub fn stopping_point(&mut self, by: StopBy) {
        *self.c.stopping_points.entry(by.name()).or_default() += 1;
    }

    pub fn rotation(&mut self, why: RotateWhy, stop: StopBy) {
        *self.c.rotations_by_stop.entry(stop.name()).or_default() += 1;
        let key = why.name();
        *self.c.rotations.entry(key).or_default() += 1;
        *self
            .c
            .rotations_joint
            .entry((key, stop.name()))
            .or_default() += 1;
    }

    fn held(&self, reason: &str) -> u64 {
        self.c.holds.get(reason).map_or(0, |h| h.held)
    }

    fn rotated(&self, keys: &[&str]) -> u64 {
        keys.iter()
            .map(|k| self.c.rotations.get(k).copied().unwrap_or(0))
            .sum()
    }

    /// Every knob the policy has, configured or not, with its fire count.
    pub fn knobs(&self, config: &SessionSchedulerConfig) -> Vec<Knob> {
        let a = &config.admission;
        let cb = &a.checks.compute_budget;
        let f = &a.fairness;
        let preset = |p: Preset| f.within_tier.values().any(|w| w.preset == p);
        let knob = |knob, configured, fired, what| Knob {
            knob,
            configured,
            fired,
            what,
        };
        vec![
            knob(
                "checks.kv_aware",
                true,
                self.held("kv_budget") + self.c.seated_turn_holds,
                "new kv_budget holds + seated-turn HOT holds",
            ),
            knob(
                "checks.compute_budget (ttft)",
                cb.step_table.is_some(),
                self.held("ttft"),
                "new ttft holds",
            ),
            knob(
                "checks.compute_budget (decode)",
                cb.step_table.is_some(),
                self.held("decode"),
                "new decode holds",
            ),
            knob(
                "checks.compute_budget.decode_cap",
                true,
                self.c.decode_cap_holds,
                "turns held at the decode cap (gate answers)",
            ),
            knob(
                "decode max_num_seqs (always tracked)",
                true,
                self.c.decode_over_limit,
                "times a decode rank's turns in flight went over its max_num_seqs",
            ),
            knob(
                "checks.compute_budget.livecap",
                cb.step_table.is_some(),
                self.held("livecap"),
                "new livecap holds",
            ),
            knob(
                "checks.compute_budget.rate_rule",
                !cb.rate_rule.thresholds.is_empty(),
                self.held("prefill_rho"),
                "new prefill_rho holds",
            ),
            knob(
                "protect_cap",
                preset(Preset::Protect),
                self.held("protect_cap"),
                "new protect_cap holds",
            ),
            knob(
                "fairness order (behind_earlier)",
                true,
                self.held("behind_earlier"),
                "new behind_earlier holds",
            ),
            knob(
                "fairness.wait_limit_s",
                !f.wait_limit_s.is_empty(),
                self.c.expired,
                "turns refused at their wait limit",
            ),
            knob(
                "fairness.fit_at_limit",
                f.within_tier.keys().any(|t| !config.is_promised_tier(t)),
                self.c.fit_at_limit,
                "seated at the wait limit on KV fit alone",
            ),
            knob(
                "fairness.away_holds_place",
                true,
                self.c.away_held_place,
                "new behind_earlier holds behind an away session",
            ),
            knob(
                "fairness.retry_keeps_place",
                true,
                self.c.retry_kept_place,
                "seatings of a retry that kept its place",
            ),
            knob(
                "fairness.batch_yield",
                f.batch_yield.is_some(),
                self.c.batch_yield_on_steps,
                "yield steps with the level above 0",
            ),
            knob(
                "fairness.rotate",
                preset(Preset::Share),
                self.rotated(&["share", "yield"]),
                "share-preset rotations",
            ),
            knob(
                "fairness.within_tier (cycle)",
                preset(Preset::Cycle),
                self.rotated(&["slice", "slice_floor"]),
                "cycle rotations",
            ),
            knob(
                "fairness.hbm_preference_s",
                true,
                self.c.hbm_ahead,
                "seatings ahead of an earlier waiter by HBM residency",
            ),
            knob(
                "fairness.family.in_flight_cap",
                true,
                self.held("family_cap"),
                "new family_cap holds",
            ),
            knob(
                "fairness.family.least_served_first",
                true,
                self.c.served_later,
                "seatings placed later by family service",
            ),
            knob(
                "tenant_tiers floor_seats",
                a.tenant_tiers.values().any(|t| t.floor_seats > 0),
                self.c.seated_under_floor,
                "seatings under the tier's floor",
            ),
            knob(
                "tenant_tiers kv_reserve",
                a.tenant_tiers.values().any(|t| t.kv_reserve > 0.0),
                self.c.reserve_bound,
                "new kv_budget holds the kept reserve caused",
            ),
            knob(
                "sessions.idle_end_s",
                a.sessions.idle_end_s > 0.0,
                self.c.idle_ends,
                "seats ended idle",
            ),
            knob(
                "sessions.end_on_session_final",
                true,
                self.c.session_final_ends,
                "seats ended by a session-final turn",
            ),
            knob(
                "family seat kept past its parent's last request",
                true,
                self.c.family_seats_kept,
                "seats a sub-agent went on with",
            ),
            knob(
                "admission.rotation_admission",
                a.rotation_admission.on(),
                self.c.rotation_refused.values().sum(),
                "families refused at the rotation gate (projected cycle-back wait over the bound)",
            ),
            knob(
                "sessions.idle_seat_yield.long_think_need",
                true,
                self.c.idle_long_ends,
                "idle seats on a hinted long think ended for a held head of their tier or higher",
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hold counts once per change of reason, as the hold log writes it; every evaluation
    /// counts in `checks`; an admit or a forget starts over.
    #[test]
    fn a_hold_counts_once_per_change_and_every_check() {
        let mut s = Stats::default();
        s.verdict("a", "gold", "kv_budget");
        s.verdict("a", "gold", "kv_budget");
        assert!(!s.is_new("a", "kv_budget"));
        s.verdict("a", "gold", "ttft");
        s.verdict("a", "gold", "kv_budget");
        s.verdict("a", "gold", "admit");
        s.verdict("a", "gold", "kv_budget");
        s.forget("a");
        assert!(s.is_new("a", "kv_budget"));
        let kv = &s.c.holds["kv_budget"];
        assert_eq!((kv.held, kv.checks), (3, 4));
        assert_eq!(kv.by_tier["gold"], 3);
        assert_eq!(s.c.holds["ttft"].held, 1);
        assert!(!s.c.holds.contains_key("admit"));
    }

    /// Every knob is listed, configured or not, under the names `m1score.py` prints.
    #[test]
    fn every_knob_is_listed_with_its_configuration() {
        let config = crate::config::tests::m1();
        let knobs = Stats::default().knobs(&config);
        let names: Vec<&str> = knobs.iter().map(|k| k.knob).collect();
        for want in [
            "checks.kv_aware",
            "checks.compute_budget (ttft)",
            "checks.compute_budget.livecap",
            "checks.compute_budget.rate_rule",
            "fairness.batch_yield",
            "admission.rotation_admission",
        ] {
            assert!(names.contains(&want), "{want}");
        }
        assert!(knobs.iter().all(|k| k.fired == 0));
        let on = |n: &str| knobs.iter().find(|k| k.knob == n).unwrap().configured;
        assert!(on("checks.kv_aware"));
        assert!(!on("admission.rotation_admission"), "off by default");
    }
}
