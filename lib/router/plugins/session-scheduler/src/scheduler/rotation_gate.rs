// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rotation admission: a new family joins a cycling tier only while the wait to get a seat back stays under the tier's limit.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use tokio::time::Instant;

use super::arrive::new_session;
use super::{Offer, State};
use crate::decision_log::RotationRefuseLine;
use crate::fairness;
use crate::rotation::{self as rot, RotationExport, RotationRefusal, TierRotation};
use crate::session::{SeatState, Session};
use crate::telemetry::NO_CAPACITY;
use crate::wait_error::Expected;

/// A tier's families between turns, without a seat.
#[derive(Debug, Clone, Copy, Default)]
struct IdleMembers {
    /// Those whose lease still runs, and how many of them are expected back in time.
    members: u64,
    weight: f64,
    /// Those whose lease ran out.
    lapsed: u64,
}

impl State {
    /// `rotation_admission`: whether `offer` is judged by the gate, and as what: a new
    /// family (`starts_family`), or the return of a family that lapsed or lost its place, with the
    /// root's id. `None`: it continues a family in the rotation (or is no family).
    fn gate_subject(&self, offer: &Offer) -> Option<Option<String>> {
        if offer.sessionless {
            return None;
        }
        if self.starts_family(offer) {
            return Some(None);
        }
        let s = self.table.get(&offer.session).or_else(|| {
            offer
                .parent
                .as_deref()
                .filter(|p| *p != offer.session.as_str())
                .and_then(|p| self.table.get(p))
        })?;
        let root = self.table.root_of(s);
        let away = !root.is_seated() && !root.is_waiting();
        let out = root.lapsed || self.keeps_place(root, offer.ingress) == Some(false);
        (away && out).then(|| Some(root.id.clone()))
    }

    /// Whether the family of `root` still has the place it had when the scheduler took its seat
    /// (`keep_place_s`). `None`: the scheduler did not take it.
    fn keeps_place(&self, root: &Session, now: Instant) -> Option<bool> {
        let taken = root.seat_taken?;
        let tier = self
            .config
            .admission
            .rotation_admission
            .tiers
            .get(&root.tier)?;
        Some(tier.keeps_place(now.saturating_duration_since(taken).as_secs_f64()))
    }

    /// Whether the family of `offer` could take a seat now: nobody of its tier with a request is in
    /// line, and it passes every check. The forecast is about a queue, so it does not keep such a seat empty.
    fn free_seat(&self, offer: &Offer, lapsed_root: Option<&str>) -> bool {
        let load = self.table.tier_load(&offer.who.tier);
        if load.waiting_top > load.waiting_away_top {
            return false;
        }
        let family = match lapsed_root.and_then(|root| self.table.get(root)) {
            Some(root) => Session {
                pending_isl: offer.isl,
                ..root.clone()
            },
            None => new_session(offer, None, 0),
        };
        self.seat_inputs(offer.ingress).seat_check(&family).is_ok()
    }

    /// `rotation_admission`: admit `offer` into its tier's rotation, or refuse it at
    /// once (429 `no_capacity`, no place kept). Only a new family is judged, and one let in before
    /// that left by itself or lost its place; the scheduler never refuses a family it took the seat
    /// of while that family keeps its place. The projection is the latest sweep's
    /// rotation plus the families admitted since, plus this one. Logged and counted.
    pub fn rotation_gate(&mut self, offer: &Offer) -> Option<RotationRefusal> {
        let ra = &self.config.admission.rotation_admission;
        let tier = offer.who.tier.clone();
        let limit = ra.bound(&tier)?;
        let lapsed_root = self.gate_subject(offer)?;
        let share = ra.admit_below;
        let kind = if lapsed_root.is_some() {
            "lapsed"
        } else {
            "new"
        };
        let by_right = lapsed_root
            .as_deref()
            .and_then(|root| self.table.get(root))
            .is_some_and(|root| self.keeps_place(root, offer.ingress) == Some(true));
        let r = self
            .rotation
            .get(&tier)
            .cloned()
            .unwrap_or_else(|| TierRotation::empty(limit));
        let rate = self
            .rotation_meters
            .get(&tier)
            .and_then(|m| m.rate(rot::min_backlog_s(limit)));
        let extra = self.rotation_admitted.get(&tier).copied().unwrap_or(0.0);
        let (in_time, wait) = r.admits(rate, extra, share);
        // No new family while a returning one has waited half the bound.
        let waiting = self.returners_waiting(offer.ingress);
        let returning_waited_s = waiting.get(&tier).copied().unwrap_or(0.0);
        let held = returning_waited_s >= 0.5 * limit;
        let admit = by_right || in_time && !held;
        let now = offer.ingress;
        let seat_free = !admit && self.free_seat(offer, lapsed_root.as_deref());
        if admit || seat_free {
            *self.rotation_admitted.entry(tier.clone()).or_default() += 1.0;
            if !by_right && !seat_free && rate.is_some() && wait.is_finite() && wait > 0.0 {
                let family = lapsed_root.clone().unwrap_or_else(|| offer.session.clone());
                let expected = Expected {
                    joined_s: self.secs(now),
                    forecast_s: wait,
                };
                self.expected.insert(family, (tier.clone(), expected));
            }
            if let Some(root) = &lapsed_root {
                let turn = offer.turn_id.as_deref();
                let refused_since = self.metrics.offered_at(&offer.session, turn);
                self.table.update(root, |s| {
                    s.lapsed = false;
                    s.refused_since = refused_since;
                    s.back_after_lease = Some(true);
                });
            }
            let c = &mut self.stats.get_mut().c;
            *c.rotation_admitted
                .entry(format!("{tier}/{kind}"))
                .or_default() += 1;
            if let Some(x) = &self.rotation_export {
                x.admitted.with_label_values(&[tier.as_str(), kind]).inc();
            }
            return None;
        }
        let refusal = RotationRefusal {
            gate: "rotation",
            tier: tier.clone(),
            tenant: offer.who.tenant.clone(),
            class: offer.who.class.clone(),
            kind,
            seats: r.seats,
            n: r.n + extra,
            rate_per_s: rate.unwrap_or(0.0),
            projected_wait_s: wait.is_finite().then_some(wait),
            correction: r.correction,
            limit_s: limit,
            admit_share: share,
            returning_waited_s,
            rules: [(!in_time, rot::FORECAST), (held, rot::RETURNING_WAIT)]
                .into_iter()
                .filter_map(|(refused, rule)| refused.then_some(rule))
                .collect(),
        };
        *self
            .stats
            .get_mut()
            .c
            .rotation_refused
            .entry(format!("{tier}/{kind}"))
            .or_default() += 1;
        if let Some(x) = &self.rotation_export {
            x.refused.with_label_values(&[tier.as_str(), kind]).inc();
        }
        self.count_early_refusal(offer, lapsed_root.as_deref(), now);
        self.log.refuse_rotation(RotationRefuseLine {
            t: self.secs(now),
            session: &offer.session,
            parent: offer.parent.as_deref(),
            reason: NO_CAPACITY,
            refusal: &refusal,
        });
        Some(refusal)
    }

    /// Whether a seat of `tier` stays with its family now, for a waiter of shed rank `for_rank`
    /// (`None`: for no waiter, to free KV): the tier's projected cycle-back wait `(N - S) / R` is
    /// over its bound, with S and the waiters read live and the idle members' return weights from
    /// the latest sweep (the same projection as the gate's). Never before the meter is armed, and
    /// never against a higher tier.
    fn seat_stays(&self, tier: &str, for_rank: Option<usize>) -> bool {
        let ra = &self.config.admission.rotation_admission;
        let Some(limit) = ra.bound(tier) else {
            return false;
        };
        if for_rank.is_some_and(|r| r > self.config.shed_rank(tier)) {
            return false;
        }
        let Some(rate) = self
            .rotation_meters
            .get(tier)
            .and_then(|m| m.rate(rot::min_backlog_s(limit)))
        else {
            return false;
        };
        let load = self.table.tier_load(tier);
        let idle_weight = self.rotation.get(tier).map_or(0.0, |r| r.idle_weight);
        let n = (load.seats + load.waiting_top) as f64 + idle_weight;
        rot::projected_wait_s(n, load.seats, rate) > limit
    }

    /// [`Self::hold_rotations`] for tests.
    #[cfg(test)]
    pub fn hold_rotations_for_test(&self, rotations: &mut Vec<fairness::Rotation>) {
        self.hold_rotations(rotations);
    }

    /// Per gated tier with a returning family waiting (a resumed top-level waiter), the longest such wait, s.
    pub(super) fn returners_waiting(&self, now: Instant) -> BTreeMap<String, f64> {
        let tiers = &self.table.pass_rule().gated;
        let mut out: BTreeMap<String, f64> = BTreeMap::new();
        if tiers.is_empty() {
            return out;
        }
        for s in self.table.iter() {
            if s.resumed && s.is_waiting() && s.is_top() && tiers.contains(&s.tier) {
                let w = now
                    .saturating_duration_since(s.queued_since.unwrap_or(s.arrived))
                    .as_secs_f64();
                let e = out.entry(s.tier.clone()).or_default();
                *e = e.max(w);
            }
        }
        out
    }

    /// Whether an unseat of `tier` that is neither a cycle rotation nor for a higher tier is held
    /// now because a returning family of the tier waits.
    fn held_for_returners(&self, tier: &str, returners: &BTreeMap<String, f64>) -> bool {
        returners.contains_key(tier)
    }

    /// Count unseats `seat_stays` held (`rotation_unseats_held`).
    fn count_unseats_held(&self, held: &[(String, &'static str)]) {
        if held.is_empty() {
            return;
        }
        let mut st = self.stats.borrow_mut();
        for (tier, why) in held {
            *st.c
                .rotation_unseats_held
                .entry(format!("{tier}/{why}"))
                .or_default() += 1;
        }
    }

    /// Drop the rotations whose seat may not be taken now.
    pub(super) fn hold_rotations(&self, rotations: &mut Vec<fairness::Rotation>) {
        if !self.config.admission.rotation_admission.on() {
            return;
        }
        let mut held = Vec::new();
        // Before the first sweep nobody has waited: the scheduler's epoch, never the system
        // clock (tests/no_system_clock.rs).
        let returners = self.returners_waiting(self.last_sweep.unwrap_or(self.epoch));
        let gated = &self.table.pass_rule().gated;
        rotations.retain(|r| {
            let Some(tier) = self.table.get(&r.session).map(|s| s.tier.clone()) else {
                return true;
            };
            let cycle = r.why.event() == "cycle";
            let for_rank = self.config.shed_rank(&r.for_tier);
            // Never held: a cycle gives a returning family its seat back, and a higher tier goes
            // first.
            let keep = gated.contains(&tier) && cycle
                || for_rank > self.config.shed_rank(&tier)
                || !(self.held_for_returners(&tier, &returners)
                    || self.seat_stays(&tier, Some(for_rank)));
            if !keep {
                held.push((tier, r.why.event()));
            }
            keep
        });
        self.count_unseats_held(&held);
    }

    /// `rotation_admission`, at each sweep: for every gated tier, mark the turnover
    /// meter's backlog, measure the rotation (seats, waiters, idle members and their return
    /// weights), end the leases that ran out, and set the gauges.
    pub(super) fn step_rotation(&mut self, now: Instant) {
        let ra = self.config.admission.rotation_admission.clone();
        if !ra.on() {
            return;
        }
        self.mark_backlogged(now);
        let idle = self.idle_members(now);
        self.judge_gone(now);
        for (tier, t) in &ra.tiers {
            let idle = idle.get(tier).copied().unwrap_or_default();
            self.project_rotation(tier, t.max_cycle_wait_s, idle, now);
        }
        self.rotation_admitted.clear();
    }

    /// Tell each gated tier's turnover meter whether the tier is backlogged: a family has waited
    /// [`rot::BACKLOG_WAIT_S`] for a seat.
    fn mark_backlogged(&mut self, now: Instant) {
        let ra = &self.config.admission.rotation_admission;
        let now_s = self.secs(now);
        let backlog_wait = Duration::from_secs_f64(rot::BACKLOG_WAIT_S);
        // Backlogged tiers: a top-level waiter that waited `backlog_wait_s`.
        let mut backlogged: BTreeSet<String> = BTreeSet::new();
        for k in self.table.lobby().values().flatten() {
            if let Some(s) = self.table.get(&k.session)
                && !s.sessionless
                && ra.tiers.contains_key(&s.tier)
                && s.queued_since
                    .is_some_and(|q| now.saturating_duration_since(q) >= backlog_wait)
            {
                backlogged.insert(s.tier.clone());
            }
        }
        for tier in ra.tiers.keys() {
            let m = self.rotation_meters.entry(tier.clone()).or_default();
            let seats = self.table.tier_load(tier).seats;
            m.sweep(now_s, rot::TURNOVER_TAU_S, backlogged.contains(tier), seats);
        }
    }

    /// Each gated tier's families that hold no seat and wait for nothing, but may come back. Ends
    /// the leases that ran out.
    fn idle_members(&mut self, now: Instant) -> BTreeMap<String, IdleMembers> {
        let gaps: BTreeMap<String, Vec<f64>> = self
            .return_gaps
            .iter()
            .map(|(t, q)| {
                let mut v: Vec<f64> = q.iter().copied().collect();
                v.sort_by(f64::total_cmp);
                (t.clone(), v)
            })
            .collect();
        let mut idle: BTreeMap<String, IdleMembers> = BTreeMap::new();
        let mut expired: Vec<(String, String)> = Vec::new();
        // Those whose idle seat was ended stay members until they return or their lease ends.
        let mut idle_ended = std::mem::take(&mut self.idle_ended_members);
        idle_ended.retain(|id| {
            let s = self.table.get(id);
            s.is_some_and(|s| s.state == SeatState::Ended && s.idle_ended && !s.lapsed)
        });
        let paused = self.table.iter().filter(|s| s.state == SeatState::Paused);
        let ended = idle_ended.iter().filter_map(|id| self.table.get(id));
        for s in paused.chain(ended) {
            let Some(limit) = self.config.admission.rotation_admission.bound(&s.tier) else {
                continue;
            };
            if !s.is_top() || s.sessionless {
                continue;
            }
            if s.lapsed {
                idle.entry(s.tier.clone()).or_default().lapsed += 1;
                continue;
            }
            if self.family_open(&s.id) {
                continue;
            }
            let since = s
                .family_last_end
                .or(s.last_request_end)
                .or(s.seated_at)
                .unwrap_or(s.arrived);
            let idle_s = now.saturating_duration_since(since).as_secs_f64();
            let hint = s.hints.next_think_s;
            if idle_s > rot::LEASE_S {
                expired.push((s.tier.clone(), s.id.clone()));
                continue;
            }
            let g = gaps.get(&s.tier).map_or(&[][..], Vec::as_slice);
            let w = rot::return_weight(idle_s, hint, g, limit);
            let m = idle.entry(s.tier.clone()).or_default();
            m.members += 1;
            m.weight += w;
        }
        self.idle_ended_members = idle_ended;
        for (tier, id) in &expired {
            idle.entry(tier.clone()).or_default().lapsed += 1;
            self.end_lease(tier, id, now);
        }
        idle
    }

    /// Project how long a family of `tier` waits to get its seat back, and open or close the
    /// tier to new families.
    fn project_rotation(&mut self, tier: &str, limit_s: f64, idle: IdleMembers, now: Instant) {
        let now_s = self.secs(now);
        let ra = &self.config.admission.rotation_admission;
        let load = self.table.tier_load(tier);
        let rate = self
            .rotation_meters
            .get(tier)
            .and_then(|m| m.rate(rot::min_backlog_s(limit_s)));
        let n = (load.seats + load.waiting_top) as f64 + idle.weight;
        let projected = rate.map_or(0.0, |r| rot::projected_wait_s(n, load.seats, r));
        let projected_new = rate.map_or(0.0, |r| rot::projected_wait_s(n + 1.0, load.seats, r));
        let errors = self.wait_errors.entry(tier.to_owned()).or_default();
        let waiting = self.expected.values().filter(|(t, _)| t == tier);
        let correction = errors.correction(
            ra.let_in_on_time,
            waiting.map(|(_, e)| (now_s - e.joined_s) / e.forecast_s),
        );
        let r = TierRotation {
            correction,
            judged: errors.judged(),
            within_limit: errors.within_limit(),
            seats: load.seats,
            waiting: load.waiting_top,
            idle: idle.members,
            idle_weight: idle.weight,
            n,
            armed: rate.is_some(),
            rate_per_s: rate,
            slice_s: rate.filter(|r| *r > 0.0).map(|r| load.seats as f64 / r),
            projected_s: projected.is_finite().then_some(projected),
            projected_new_s: projected_new.is_finite().then_some(projected_new),
            limit_s,
            closed: projected_new * correction > ra.admit_below * limit_s,
            broken: projected > limit_s,
            lapsed: idle.lapsed,
        };
        if let Some(x) = &self.rotation_export {
            x.set(tier, &r);
        }
        let was_closed = self.rotation.get(tier).is_some_and(|o| o.closed);
        if r.closed != was_closed {
            let c = &mut self.stats.get_mut().c;
            if r.closed {
                *c.rotation_closings.entry(tier.to_owned()).or_default() += 1;
            }
            tracing::info!(
                target: "session_scheduler",
                tier = %tier,
                closed = r.closed,
                projected_new_s = ?r.projected_new_s,
                limit_s,
                families = n,
                seats = load.seats,
                "rotation admission {}",
                if r.closed { "closed" } else { "reopened" }
            );
        }
        self.rotation.insert(tier.to_owned(), r);
    }

    /// Family `id` got its seat: compare its forecast wait with the real one.
    pub(super) fn judge_forecast(&mut self, id: &str, now_s: f64) {
        let Some((tier, e)) = self.expected.remove(id) else {
            return;
        };
        let Some(limit) = self.config.admission.rotation_admission.bound(&tier) else {
            return;
        };
        let waited_s = now_s - e.joined_s;
        if let Some(x) = &self.rotation_export {
            x.new_wait.with_label_values(&[&tier]).observe(waited_s);
            let outcome = if waited_s <= limit { "met" } else { "missed" };
            x.let_in.with_label_values(&[tier.as_str(), outcome]).inc();
        }
        self.wait_errors
            .entry(tier)
            .or_default()
            .judge(e, waited_s, limit);
    }

    /// New families that left the line without a seat of their own. One that had waited past the
    /// limit was forecast wrong; one that left before it says nothing.
    fn judge_gone(&mut self, now: Instant) {
        let now_s = self.secs(now);
        let gone: Vec<String> = self
            .expected
            .keys()
            .filter(|id| {
                !self
                    .table
                    .get(id)
                    .is_some_and(|s| s.is_waiting() && s.is_top())
            })
            .cloned()
            .collect();
        for id in gone {
            let (tier, e) = &self.expected[&id];
            let limit = self.config.admission.rotation_admission.bound(tier);
            if limit.is_some_and(|limit| now_s - e.joined_s > limit) {
                self.judge_forecast(&id, now_s);
            } else {
                self.expected.remove(&id);
            }
        }
    }

    /// `rotation_admission`: `root`'s membership ends, its lease over.
    fn end_lease(&mut self, tier: &str, root: &str, now: Instant) {
        self.table.update(root, |s| s.lapsed = true);
        *self
            .stats
            .get_mut()
            .c
            .lease_expiries
            .entry(tier.to_owned())
            .or_default() += 1;
        if let Some(x) = &self.rotation_export {
            x.lease_expiries.with_label_values(&[tier, "expiry"]).inc();
        }
        self.seat_event(root, now, "lease", "expiry", None);
    }

    /// `rotation_admission`: a gated tier's idle member `id` is back after `gap_s`
    /// idle: the gap feeds the tier's return weights, and its next seating is a returning
    /// member's (within its lease unless the gate readmitted it after the lease).
    pub(super) fn note_return(&mut self, id: &str, tier: &str, gap_s: f64) {
        if self
            .config
            .admission
            .rotation_admission
            .bound(tier)
            .is_none()
            || !gap_s.is_finite()
        {
            return;
        }
        let q = self.return_gaps.entry(tier.to_owned()).or_default();
        if q.len() == rot::GAP_SAMPLES {
            q.pop_front();
        }
        q.push_back(gap_s.max(0.0));
        // Only a member that now waits for its seat has a returning wait (an idle-ended one
        // is re-seated at once).
        self.table.update(id, |s| {
            if s.is_waiting() {
                s.back_after_lease.get_or_insert(false);
            } else {
                s.back_after_lease = None;
            }
        });
    }

    /// Install the live rotation metrics and create the gated tiers' label values.
    pub fn set_rotation_export(&mut self, export: Arc<RotationExport>) {
        let ra = &self.config.admission.rotation_admission;
        if ra.on() {
            for tier in ra.tiers.keys() {
                export.precreate(tier);
            }
        }
        self.rotation_export = Some(export);
    }
}
