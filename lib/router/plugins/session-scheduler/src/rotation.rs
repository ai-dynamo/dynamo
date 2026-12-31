// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rotation admission (`admission.rotation_admission`; off while no tier is listed): a tier's
//! rotation takes a new family only while the projected cycle-back wait stays under the tier's
//! bound.
//!
//! **The rotation.** A gated tier's admitted families (top-level sessions; members ride their
//! root): seated ones, waiting ones (new, resumed after a rotation, away after a wait-limit
//! refusal) and idle members (paused or idle-ended, no request open) on a lease. An idle member
//! holds no seat and no lobby place; it counts in the projection weighted by its chance of
//! coming back within the bound ([`return_weight`]). Its next request within the lease rejoins
//! by right (the usual resume: back of the lobby, never refused). Past the lease it lapses: it
//! no longer counts in the projection.
//!
//! **Its place.** A family whose seat a rotation took may always come back to the line, or for the
//! tier's `keep_place_s` when that is set, lapsed or not. After that, and once lapsed when it left
//! by itself (its idle seat was ended), its next request is judged as a new family's. Either way
//! it joins at the back of the line: behind every family already there, and ahead of those that
//! come later, active ones too, so it cannot wait for ever.
//!
//! **The projection.** With S family seats, N families in the rotation and slice time T (how
//! long a family holds a seat per seating), a member waits about `(N / S - 1) x T` to get its
//! seat back. T is not measured directly: the tier's seat turnover R (seats its families give up
//! per second while it is backlogged, plus what the pool adds while it fills, [`TurnoverMeter`])
//! is S / T in a full pool, so the wait is
//! `(N - S) / R` ([`projected_wait_s`]); T is reported as S / R. A newcomer is judged with
//! itself in N (`N + 1`). The gate is need-driven: until the meter is armed (the tier has had a
//! backlog for [`min_backlog_s`], recently) every family is admitted.
//!
//! **The correction.** The projection is an average, and seats come free in bursts. So a new
//! family's projected wait is first multiplied by a factor read from how wrong the recent
//! projections were ([`crate::wait_error`]). Only the admission of new and lapsed families reads
//! it.
//!
//! **When the bound breaks** (the projection without any newcomer is over the bound: a surge, a
//! wave of returns): new families are refused until it drains.
//!
//! **One line.** A gated tier's waiters are one line by time waited: new families and those back
//! from a rotation alike. While a returning family waits, or while the projection is over the
//! bound, a seat of the tier is taken only by the cycle's own rotations or for a higher tier. Once
//! a returning family has waited half the bound, no new family is let in.

use dynamo_kv_router::plugins::request_classifier::prometheus::{
    self, CounterVec, GaugeVec, HistogramVec, Registry,
};
use serde::Serialize;

use crate::config::SessionSchedulerConfig;
use crate::metrics;
use crate::telemetry::{NO_CAPACITY, TIER, buckets_with};
pub use crate::turnover::TurnoverMeter;

/// How long an idle admitted family keeps its membership, s.
pub const LEASE_S: f64 = 900.0;
/// Time constant of the seat turnover meter and its backlogged time, s.
pub const TURNOVER_TAU_S: f64 = 1800.0;
/// The gate acts only once the decayed backlogged time reaches this, s, or half the wait limit
/// when that is less ([`min_backlog_s`]).
pub const MIN_BACKLOG_S: f64 = 300.0;
/// A tier is backlogged while a top-level waiter has waited this long, s; only seats given up
/// while it is backlogged count in the turnover.
pub const BACKLOG_WAIT_S: f64 = 10.0;

/// The backlogged time that arms the gate of a tier with wait limit `limit_s`: under the limit,
/// so the gate judges before the first waiters reach it.
pub fn min_backlog_s(limit_s: f64) -> f64 {
    MIN_BACKLOG_S.min(0.5 * limit_s)
}

/// How many recent member return gaps per tier [`return_weight`] reads.
pub const GAP_SAMPLES: usize = 512;

/// The chance an idle member comes back within `horizon_s`, having been idle `idle_s`.
///
/// With a hinted next think `hint_s` not yet reached: 1 when the hinted return is within the
/// horizon, else 0. Otherwise (no hint, or the hint has passed) the tier's recent return gaps
/// (`gaps`, sorted ascending) give `P(idle < G <= idle + horizon | G > idle)`; 0 when no gap that
/// long was seen (a member idle longer than any seen return is taken as gone).
pub fn return_weight(idle_s: f64, hint_s: Option<f64>, gaps: &[f64], horizon_s: f64) -> f64 {
    if let Some(h) = hint_s.filter(|h| h.is_finite() && *h > idle_s) {
        return if h - idle_s <= horizon_s { 1.0 } else { 0.0 };
    }
    let above = gaps.partition_point(|g| *g <= idle_s);
    let longer = gaps.len() - above;
    if longer == 0 {
        return 0.0;
    }
    let within = gaps.partition_point(|g| *g <= idle_s + horizon_s) - above;
    within as f64 / longer as f64
}

/// The projected cycle-back wait with `n` families in the rotation, `seats` family seats and
/// seat turnover `rate_per_s`: `(n - seats) / rate`, 0 when every family has a seat, unbounded
/// when nothing turns over.
pub fn projected_wait_s(n: f64, seats: u64, rate_per_s: f64) -> f64 {
    let over = n - seats as f64;
    if over <= 0.0 {
        0.0
    } else if rate_per_s > 0.0 {
        over / rate_per_s
    } else {
        f64::INFINITY
    }
}

/// One gated tier's rotation, as the latest sweep measured it (seats lines, gauges).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TierRotation {
    /// Family seats (S).
    pub seats: u64,
    /// Top-level waiters: new, resumed, away.
    pub waiting: u64,
    /// Idle members on a lease, and the sum of their return weights.
    pub idle: u64,
    pub idle_weight: f64,
    /// Families in the rotation, idle members weighted (N).
    pub n: f64,
    /// The turnover meter is armed (backlogged long enough).
    pub armed: bool,
    /// Seats a queue of the tier gets per second (R), once armed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rate_per_s: Option<f64>,
    /// Slice time S / R, s (T).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slice_s: Option<f64>,
    /// The projected cycle-back wait now and for one more family, s (0 unarmed; `None`:
    /// unbounded).
    pub projected_s: Option<f64>,
    pub projected_new_s: Option<f64>,
    /// What the projection is multiplied by for a new family, from how wrong it was lately (at
    /// least 1, [`crate::wait_error`]); how many families that was read from; and the share of
    /// them seated within the bound.
    pub correction: f64,
    pub judged: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub within_limit: Option<f64>,
    /// The bound (W).
    pub limit_s: f64,
    /// Admission of new families is closed (`projected_new_s` x `correction` over `admit_below`
    /// x W).
    pub closed: bool,
    /// The bound is broken (`projected_s` over W).
    pub broken: bool,
    /// Lapsed members (lease expired, not back yet): the parked ones, and in the sweep that finds
    /// it those whose idle seat was ended.
    pub lapsed: u64,
}

impl TierRotation {
    /// A tier before its first sweep.
    pub fn empty(limit_s: f64) -> Self {
        Self {
            seats: 0,
            waiting: 0,
            idle: 0,
            idle_weight: 0.0,
            n: 0.0,
            armed: false,
            rate_per_s: None,
            slice_s: None,
            projected_s: None,
            projected_new_s: None,
            correction: 1.0,
            judged: 0,
            within_limit: None,
            limit_s,
            closed: false,
            broken: false,
            lapsed: 0,
        }
    }

    /// Whether a family is admitted: the projected wait with it, and those admitted since the
    /// sweep (`extra`), corrected, within `share` x the bound. The wait returned is not corrected.
    pub fn admits(&self, rate_per_s: Option<f64>, extra: f64, share: f64) -> (bool, f64) {
        let Some(rate) = rate_per_s else {
            return (true, 0.0);
        };
        let w = projected_wait_s(self.n + extra + 1.0, self.seats, rate);
        (w * self.correction <= share * self.limit_s, w)
    }
}

/// A rotation-admission refusal: what the projection read. Logged (`scheduler.refuse.jsonl`,
/// `gate: rotation`) and carried in the client's 429.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RotationRefusal {
    pub gate: &'static str,
    pub tier: String,
    pub tenant: String,
    pub class: String,
    /// `new` (a family the table never saw) or `lapsed` (one let in before that lost its place).
    pub kind: &'static str,
    pub seats: u64,
    pub n: f64,
    pub rate_per_s: f64,
    /// `None` when unbounded (armed with no counted seating).
    pub projected_wait_s: Option<f64>,
    /// What the wait was multiplied by before it was judged.
    pub correction: f64,
    pub limit_s: f64,
    pub admit_share: f64,
    /// The longest a returning family of the tier has waited, seconds.
    pub returning_waited_s: f64,
    /// Which rules refused it: [`FORECAST`], [`RETURNING_WAIT`], or both.
    pub rules: Vec<&'static str>,
}

/// [`RotationRefusal::rules`]: the projected wait is over the limit's share.
pub const FORECAST: &str = "forecast";
/// [`RotationRefusal::rules`]: a returning family has waited half the limit.
pub const RETURNING_WAIT: &str = "returning_wait";

impl RotationRefusal {
    pub fn message(&self) -> String {
        if !self.rules.contains(&FORECAST) {
            return format!(
                "{NO_CAPACITY}: tier {} rotation is full (a returning family has waited {:.0} s of \
                 {:.0} s); no place is kept, retry later or elsewhere",
                self.tier, self.returning_waited_s, self.limit_s,
            );
        }
        let wait = self
            .projected_wait_s
            .map(|w| w * self.correction)
            .map_or_else(|| "unbounded".to_owned(), |w| format!("{w:.0} s"));
        format!(
            "{}: tier {} rotation is full (projected cycle-back wait {wait} over {:.0} s, {:.1} \
             families on {} seats); no place is kept, retry later or elsewhere",
            NO_CAPACITY,
            self.tier,
            self.admit_share * self.limit_s,
            self.n,
            self.seats,
        )
    }
}

/// Live metrics of rotation admission (monitorable live), registered with the
/// router's plugin metrics as `session_scheduler_<name>` and exported as
/// `dynamo_component_router_plugin_session_scheduler_<name>`. Seats are in the general
/// set's `seated_sessions`, and 429s in its
/// `refusals_total{reason="no_capacity"}`, recorded
/// through [`crate::telemetry::Telemetry`]. The cycle-back and returning-member waits are recorded
/// whatever the gate's setting (they describe any cycle tier); the rest only while the gate is on.
pub struct RotationExport {
    pub cycle_back_wait: HistogramVec,
    pub returning_wait: HistogramVec,
    pub projected: GaugeVec,
    pub correction: GaugeVec,
    pub new_wait: HistogramVec,
    pub let_in: CounterVec,
    pub limit: GaugeVec,
    pub size: GaugeVec,
    pub slice: GaugeVec,
    pub idle: GaugeVec,
    pub closed: GaugeVec,
    pub returning_longest: GaugeVec,
    pub broken: GaugeVec,
    pub admitted: CounterVec,
    pub refused: CounterVec,
    pub lease_expiries: CounterVec,
}

/// Wait buckets, s. Each gated tier's wait limit is added as an edge: alerts compare a wait
/// quantile with it.
pub const WAIT_BUCKETS: [f64; 10] = [
    15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 900.0, 1200.0, 1800.0, 3600.0,
];

impl RotationExport {
    pub fn new(
        registry: &Registry,
        config: &SessionSchedulerConfig,
    ) -> Result<Self, prometheus::Error> {
        let tiers = &config.admission.rotation_admission.tiers;
        let buckets = buckets_with(&WAIT_BUCKETS, tiers.values().map(|t| t.max_cycle_wait_s));
        let gauge = |name: &str, help: &str| metrics::gauge(registry, name, help, &[TIER]);
        let counter = |name: &str, help: &str, labels: &[&str]| {
            metrics::counter(registry, name, help, labels)
        };
        let hist = |name: &str, help: &str, labels: &[&str]| {
            metrics::histogram(registry, name, help, labels, &buckets)
        };
        Ok(Self {
            cycle_back_wait: hist(
                "cycle_back_wait_seconds",
                "Wait of an admitted family to get its seat back after it was parked, from its \
                 next request to its seat",
                &[TIER],
            )?,
            returning_wait: hist(
                "returning_member_wait_seconds",
                "Wait to a seat of an idle member coming back, within its lease or after it",
                &[TIER, "lease"],
            )?,
            projected: gauge(
                "projected_cycle_wait_seconds",
                "Projected cycle-back wait for one more family (+Inf: nothing turns over)",
            )?,
            correction: gauge(
                "wait_forecast_correction_ratio",
                "What the projected wait is multiplied by before a new family is judged, from how \
                 wrong it was for recent families (1: not corrected)",
            )?,
            new_wait: hist(
                "new_family_wait_seconds",
                "Wait of a new family from joining the line to its seat",
                &[TIER],
            )?,
            let_in: counter(
                "new_families_seated_total",
                "New families that got their seat, or gave up after the wait limit, by outcome \
                 (met: seated within the limit, missed)",
                &[TIER, "outcome"],
            )?,
            limit: gauge(
                "max_cycle_wait_seconds",
                "The tier's bound on the cycle-back wait (max_cycle_wait_s)",
            )?,
            size: gauge(
                "rotation_families",
                "Families in the rotation, idle members weighted by their expected return (N)",
            )?,
            slice: gauge(
                "rotation_slice_seconds",
                "Slice time S / R, R the seat turnover while backlogged (T)",
            )?,
            idle: gauge("rotation_idle_members", "Idle members on a lease")?,
            closed: gauge(
                "rotation_admission_closed",
                "1 while new families are refused by the projection (over admit_below x the bound)",
            )?,
            returning_longest: gauge(
                "returning_family_longest_wait_seconds",
                "Longest wait now of a family that lost its seat and is back in line (0: none). \
                 New families are refused from half the bound",
            )?,
            broken: gauge(
                "rotation_bound_broken",
                "1 while the projection without a newcomer is over the bound",
            )?,
            admitted: counter(
                "rotation_families_admitted_total",
                "Families admitted into the rotation by the gate (kind new or lapsed)",
                &[TIER, "kind"],
            )?,
            refused: counter(
                "rotation_refusals_total",
                "Families refused at the gate with 429 no_capacity, by kind (new or lapsed)",
                &[TIER, "kind"],
            )?,
            lease_expiries: counter(
                "rotation_lease_expiries_total",
                "Idle members that lost membership, by reason (expiry)",
                &[TIER, "reason"],
            )?,
        })
    }

    /// Create every bounded label value of a gated tier at startup (metrics rule L6), so
    /// `rate()` and `absent()` work from the first scrape.
    pub fn precreate(&self, tier: &str) {
        for kind in ["new", "lapsed"] {
            self.admitted.with_label_values(&[tier, kind]);
            self.refused.with_label_values(&[tier, kind]);
        }
        for outcome in ["met", "missed"] {
            self.let_in.with_label_values(&[tier, outcome]);
        }
        self.lease_expiries.with_label_values(&[tier, "expiry"]);
        self.returning_longest.with_label_values(&[tier]).set(0.0);
    }

    /// Set the per-tier gauges from a sweep's measurement.
    pub fn set(&self, tier: &str, r: &TierRotation) {
        let t = [tier];
        self.projected
            .with_label_values(&t)
            .set(r.projected_new_s.unwrap_or(f64::INFINITY));
        self.correction.with_label_values(&t).set(r.correction);
        self.limit.with_label_values(&t).set(r.limit_s);
        self.size.with_label_values(&t).set(r.n);
        if let Some(s) = r.slice_s {
            self.slice.with_label_values(&t).set(s);
        }
        self.idle.with_label_values(&t).set(r.idle as f64);
        self.closed
            .with_label_values(&t)
            .set(f64::from(u8::from(r.closed)));
        self.broken
            .with_label_values(&t)
            .set(f64::from(u8::from(r.broken)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hint_not_yet_reached_counts_whole_or_not_at_all() {
        assert_eq!(return_weight(100.0, Some(300.0), &[], 600.0), 1.0);
        assert_eq!(return_weight(100.0, Some(800.0), &[], 600.0), 0.0);
        // Exactly at the horizon: counted.
        assert_eq!(return_weight(100.0, Some(700.0), &[], 600.0), 1.0);
    }

    /// Past its hint, or with none, the observed gaps decide: of the gaps longer than the idle
    /// time so far, the share ending within the horizon.
    #[test]
    fn observed_gaps_give_the_conditional_chance_of_return() {
        let gaps = [10.0, 20.0, 200.0, 500.0, 1_000.0, 5_000.0];
        // Idle 100 s: 4 gaps longer, 2 of them (200, 500) end by 700.
        assert_eq!(return_weight(100.0, None, &gaps, 600.0), 0.5);
        // A passed hint is ignored.
        assert_eq!(return_weight(100.0, Some(50.0), &gaps, 600.0), 0.5);
        // Idle 600 s: 1,000 and 5,000 longer, 1,000 ends by 1,200.
        assert_eq!(return_weight(600.0, None, &gaps, 600.0), 0.5);
        // Longer than any seen return: gone.
        assert_eq!(return_weight(6_000.0, None, &gaps, 600.0), 0.0);
        assert_eq!(return_weight(0.0, None, &[], 600.0), 0.0);
        // A gap equal to the idle time is not longer.
        assert_eq!(return_weight(200.0, None, &[200.0, 300.0], 600.0), 1.0);
    }

    #[test]
    fn the_wait_is_the_excess_over_the_turnover() {
        assert_eq!(projected_wait_s(10.0, 10, 0.1), 0.0);
        assert_eq!(projected_wait_s(9.0, 10, 0.0), 0.0);
        assert_eq!(projected_wait_s(16.0, 10, 0.1), 60.0);
        assert_eq!(projected_wait_s(11.0, 10, 0.0), f64::INFINITY);
    }

    /// Unarmed, every family is admitted; armed, one more family is admitted while the wait
    /// with it (and those admitted since the sweep) is within the share of the bound.
    #[test]
    fn admits_within_the_share_of_the_bound() {
        let r = TierRotation {
            seats: 10,
            n: 14.0,
            limit_s: 600.0,
            ..TierRotation::empty(600.0)
        };
        assert_eq!(r.admits(None, 100.0, 0.8), (true, 0.0));
        // (14 + 1 - 10) / 0.01 = 500 <= 480? no.
        assert!(!r.admits(Some(0.01), 0.0, 0.8).0);
        assert!(r.admits(Some(0.01), 0.0, 1.0).0);
        // (14 + 1 - 10) / 0.02 = 250; two admitted since: 350; four: 450; five: 500.
        assert!(r.admits(Some(0.02), 4.0, 0.8).0);
        assert!(!r.admits(Some(0.02), 5.0, 0.8).0);
    }
}
