// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The settings the scheduler runs on, with every default filled in. An operator does not write
//! these: [`crate::policy`] is the file's format and turns it into a [`SessionSchedulerConfig`].
//!
//! [`SessionSchedulerConfig::validate`] checks the values together, so an inconsistent file fails
//! at startup, not mid-run.

use std::collections::BTreeMap;
use std::time::Duration;

use dynamo_kv_router::plugins::request_classifier::PolicyClassTargets;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error, PartialEq)]
#[error("invalid session-scheduler configuration: {0}")]
pub struct ConfigError(pub String);

pub(crate) fn invalid(message: impl Into<String>) -> ConfigError {
    ConfigError(message.into())
}

/// Every setting of the session scheduler.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SessionSchedulerConfig {
    /// Service level per policy class, from the router policy file's `policy_classes`
    /// (`slo_ttft_ms`, `slo_itl_ms`) as the provider receives them: never a key of the
    /// plugin's parameters. Set by [`Self::with_policy_classes`].
    pub service_levels: BTreeMap<String, ServiceLevel>,
    /// A turn with more uncached prompt tokens than this is a long prefill: once the gate let it
    /// go, the turns behind it may pass it while it waits for a worker.
    pub long_prompt_tokens: u64,
    /// The class of a request that names none (Dynamo's `default_policy_class`).
    pub default_class: String,
    pub admission: Admission,
}

/// One policy class's promise per turn. A class with no TTFT target (best effort) is never
/// judged late on TTFT.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ServiceLevel {
    pub ttft_ms: Option<f64>,
    pub itl_ms: Option<f64>,
}

impl ServiceLevel {
    pub fn ttft(&self) -> Option<Duration> {
        self.ttft_ms.map(|ms| Duration::from_secs_f64(ms / 1000.0))
    }

    pub fn itl_s(&self) -> Option<f64> {
        self.itl_ms.map(|ms| ms / 1000.0)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Admission {
    pub identity: Identity,
    pub tenant_tiers: BTreeMap<String, TierConfig>,
    /// Attainment promise per (tier, class). Absent: no promise.
    pub targets: BTreeMap<String, BTreeMap<String, f64>>,
    pub checks: Checks,
    pub fairness: Fairness,
    pub sessions: Sessions,
    /// Admit a new family into a tier's rotation only while the projected cycle-back wait
    /// stays under the tier's bound (off while no tier is listed). See
    /// [`crate::rotation`].
    pub rotation_admission: RotationAdmission,
}

/// `admission.rotation_admission` (off by default). A tier's rotation is
/// its admitted families: seated, waiting, and idle members on a lease. A new family joins only
/// while the projected cycle-back wait (the wait a member has to get its seat back),
/// `(N + 1 - S) / R` with N the families in the rotation (idle members weighted by their
/// expected return), S the tier's family seats and R its seat turnover while backlogged, stays
/// at or under `admit_below` x the tier's `max_cycle_wait_s`; otherwise it gets an immediate
/// 429 `no_capacity` that keeps no place.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RotationAdmission {
    /// The gated tiers and their bound. None: no tier is gated, metered or leased.
    pub tiers: BTreeMap<String, RotationTier>,
    /// A new family is admitted while the projected wait including it is at most this share
    /// of `max_cycle_wait_s`.
    pub admit_below: f64,
    /// The share of new families the projected wait must cover ([`crate::wait_error`]).
    pub let_in_on_time: f64,
}

/// One gated tier (`rotation_admission.tiers.<tier>`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct RotationTier {
    /// The bound on the wait to get a seat back, s (W).
    pub max_cycle_wait_s: f64,
    /// How long a family may always come back to the line after the scheduler took its seat, s.
    /// `None`: always. After it the family is judged as a new one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_place_s: Option<f64>,
}

impl RotationTier {
    /// Whether a family whose seat was taken `ago_s` ago still has its place.
    pub fn keeps_place(&self, ago_s: f64) -> bool {
        self.keep_place_s.is_none_or(|keep| ago_s <= keep)
    }
}

impl RotationAdmission {
    /// The bound of `tier`, if it is gated.
    pub fn bound(&self, tier: &str) -> Option<f64> {
        self.tiers.get(tier).map(|t| t.max_cycle_wait_s)
    }

    pub fn on(&self) -> bool {
        !self.tiers.is_empty()
    }
}

/// How a request's identity resolves. Tenant and tier arrive as request tags, read
/// under `request_classifier.request_tags` in the router policy, not here; see
/// [`crate::inputs::Identity`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Identity {
    /// The tier of a request that names none or one the policy does not know.
    pub default_tier: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct TierConfig {
    /// Share of the hot and total KV budgets kept for the tier while it does not use it.
    pub kv_reserve: f64,
    /// Seats the tier keeps: a tier under its floor seats first, keeps KV room for its
    /// waiters and is never cycled out.
    pub floor_seats: u32,
    /// The share of the HOT budget the tier's sessions may book in all.
    /// Default 1.
    pub gate_share: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Checks {
    pub kv_aware: KvAware,
    pub compute_budget: ComputeBudget,
}

/// Session admission on KV: is there room for the session's KV, now and next turn?
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct KvAware {
    /// Share of HBM for the turns in flight (the HOT budget).
    pub hot_share: f64,
    /// Share of the TOTAL budget seated context may fill.
    /// Default 1.
    pub total_headroom: f64,
    /// Optional (absent = off): a fleet-wide shared KV pool (vLLM `MooncakeStoreConnector`
    /// behind a Mooncake master, router `--shared-cache-type vllm_mooncake`). The router reports
    /// its hits as one set of block positions every prefill worker can load beyond its own
    /// prefix. What the plugin does with them is set by each key of its own.
    pub shared_pool: Option<SharedPool>,
}

/// `checks.kv_aware.shared_pool`. With the key, the plugin's KV model is HBM plus one DRAM pool
/// that every prefill worker loads from:
/// - TOTAL's room is the larger of the prefill pool's HBM and `capacity_tokens`. Per-worker
///   DRAM is not counted, and the no-DRAM alarm is off.
/// - Classify rows count the pool's run beyond each worker's prefix as cached, in its lower
///   tier, so admission and the fleet-wide match see it; the placed worker's pool part is priced
///   as a load (`load_tokens_per_s`).
///
/// Absent (the default): none of this.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SharedPool {
    /// The pool's usable KV in tokens: one figure for the fleet. Required, > 0.
    pub capacity_tokens: u64,
    /// The rate a prefill worker loads the pool's part at, tokens per second. Default 50,000:
    /// the low end of the loads measured into prefill, 42-100k tokens per second.
    pub load_tokens_per_s: f64,
}

/// Session admission on compute: can its turns meet the class targets?
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ComputeBudget {
    /// Hold a new session if the decode step it adds would pass this share of the tightest
    /// promised ITL target.
    pub decode_headroom: f64,
    /// Measured engine step times: the prior of the fitted forecast. Required: only unit tests
    /// run without them, with no forecast and the checks here off.
    pub step_table: Option<StepTable>,
    /// The flat prefill rate rule.
    pub rate_rule: RateRule,
    /// The prefill engines' scheduler settings. See [`QueueModelConfig`].
    pub queue_model: QueueModelConfig,
}

/// `compute_budget.queue_model` : the prefill engines' scheduler as
/// [`crate::queue_model`] runs it (vLLM 0.34 `Scheduler.schedule`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct QueueModelConfig {
    /// The engine's `max_num_batched_tokens`: new tokens per pass.
    pub budget_tokens: u64,
    /// The engine's `--long-prefill-token-threshold` (0: off): with more than one eligible
    /// request, none takes more than this per pass.
    pub long_prefill_tokens: u64,
    /// `--long-prefill-token-threshold-adaptive`: the cap is `max(threshold, budget //
    /// eligible)`.
    pub adaptive: bool,
}

/// The prefill rate rule: a new session of a class with a threshold waits while the prefill work
/// the gate let go in the last [`crate::admission::RATE_WINDOW_S`] (its class and every class
/// above it, each dispatch priced at its placed worker's all-tier cached prefix, and again at
/// the prefix the engine reused once its prefill ends) plus its own cold first turn, over the
/// prefill pool's capacity, is over the threshold. Work-conserving: a pool under half the
/// threshold lets one large onboarding start. `protect` tiers, and a
/// tier under its floor, skip it, as does a session whose own cold prefill alone is over its
/// class's TTFT target.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RateRule {
    /// Threshold per policy class (a class not listed has no rule).
    pub thresholds: BTreeMap<String, f64>,
}

/// Engine step times. Prefill is piecewise linear in `new + prefix_weight x prefix` tokens,
/// extrapolated past the last point; decode is bilinear over (batch, context), clamped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepTable {
    pub prefill_tokens: Vec<f64>,
    pub prefill_s: Vec<f64>,
    #[serde(default)]
    pub prefix_weight: f64,
    pub decode_batch: Vec<f64>,
    pub decode_context: Vec<f64>,
    /// Row-major: `decode_s[b * decode_context.len() + c]`.
    pub decode_s: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Fairness {
    /// Every tier once, the best first.
    pub tier_order: Vec<String>,
    pub within_tier: BTreeMap<String, WithinTier>,
    pub wait_limit_s: BTreeMap<String, f64>,
    /// A lower class gives way while a watched class needs its KV. Absent: off. See
    /// [`BatchYield`].
    pub batch_yield: Option<BatchYield>,
    /// Requests after its last stopping point at which a family is at one in any case, so a
    /// family that never pauses still reaches one.
    pub max_requests: u32,
}

/// `fairness.batch_yield`: a yield level `y` in [0, 1], set every second to as much as the
/// `watch` classes need from `class` ([`crate::scheduler::State::yield_level`]). While `y > 0`,
/// `class` seats on `1 - y` of its HOT cap, and a session of a class ranked above it does not
/// count `y` of its booked KV (HOT and TOTAL) in its KV fit. `class`'s HOT cap is the whole HOT
/// budget; its room is that less everything booked and less the higher classes' waiting
/// next-turn KV, so it uses what they neither book nor wait for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchYield {
    /// The class that gives way.
    pub class: String,
    /// The classes whose waiting sessions or missed targets raise the level.
    pub watch: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct WithinTier {
    pub preset: Preset,
    /// `cycle`: stopping points a seat gives before it may rotate out.
    pub cycle_stops: Option<u32>,
    /// `cycle`: the wait between a user's turns the cycle aims to keep under. Once the oldest
    /// waiter has waited half of it, one stopping point is enough to rotate a seat.
    pub max_wait_between_turns_s: Option<f64>,
    /// `cycle`: seat time a seat gives before it may rotate out, until the oldest waiter has waited
    /// half of `max_wait_between_turns_s`.
    pub min_seat_s: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Preset {
    /// Seated users keep their seats; others wait.
    Protect,
    /// Seats rotate every `cycle_stops` stopping points; a rotated-out user waits its turn to
    /// get a seat back.
    Cycle,
    /// Spare room spread across waiting users; seats yield to higher tiers.
    Share,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Sessions {
    pub idle_end_s: f64,
    /// When idle seats end (not a setting).
    pub idle_seats: IdleSeats,
}

/// When idle seats end. An idle seat has no turn in flight and no member of its family working.
/// The values are not in the policy file; tests change them.
///
/// - While a lobby head is held on TOTAL alone, idle seats of its tier or lower end, least
///   recently active first, as few as cover what the head is short of. A seat of a higher tier
///   ends for it only once idle more than `any_tier_after_s`.
/// - While booked TOTAL is above `headroom_high` x the budget, idle seats end, lowest tier first,
///   until it is at or below `headroom_low` x the budget, so a head finds room at once.
///
/// A seat counts as idle long enough after [`Self::wait_s`]. An ended seat gives back its booking
/// and keeps its state: the session's next turn seats it again with its full context.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct IdleSeats {
    pub min_idle_s: f64,
    pub any_tier_after_s: f64,
    pub headroom_high: f64,
    pub headroom_low: f64,
}

/// A seat is kept for this many times the think its latest turn hinted.
const THINK_MULT: f64 = 2.0;
/// A hinted think of at least this long is a long think: the seat gives way after `min_idle_s`
/// to a head held on TOTAL, instead of being kept for the whole think.
const LONG_THINK_S: f64 = 300.0;

impl Default for IdleSeats {
    fn default() -> Self {
        Self {
            min_idle_s: 60.0,
            any_tier_after_s: 3600.0,
            headroom_high: 0.85,
            headroom_low: 0.8,
        }
    }
}

impl IdleSeats {
    /// How long a seat must be idle before it may end, from its latest turn's hinted think.
    pub fn wait_s(&self, think_s: Option<f64>) -> f64 {
        (THINK_MULT * think_s.unwrap_or(0.0)).max(self.min_idle_s)
    }

    /// Whether a hinted think is a long one.
    pub fn long_think(think_s: Option<f64>) -> bool {
        think_s.is_some_and(|t| t >= LONG_THINK_S)
    }
}

fn positive(value: f64, name: &str) -> Result<(), ConfigError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(invalid(format!("{name} must be finite and positive")))
    }
}

fn fraction(value: f64, name: &str) -> Result<(), ConfigError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(invalid(format!("{name} must be in [0, 1]")))
    }
}

fn ascending(points: &[f64]) -> bool {
    points.iter().all(|p| p.is_finite()) && points.windows(2).all(|w| w[0] < w[1])
}

impl StepTable {
    pub fn validate(&self) -> Result<(), ConfigError> {
        let non_negative = |values: &[f64]| values.iter().all(|v| v.is_finite() && *v >= 0.0);
        if self.prefill_tokens.is_empty() || self.prefill_tokens.len() != self.prefill_s.len() {
            return Err(invalid(
                "step_table prefill_tokens and prefill_s must be non-empty and the same length",
            ));
        }
        if !ascending(&self.prefill_tokens) || !non_negative(&self.prefill_s) {
            return Err(invalid(
                "step_table prefill_tokens must ascend and prefill_s be non-negative",
            ));
        }
        if !(self.prefix_weight.is_finite() && self.prefix_weight >= 0.0) {
            return Err(invalid("step_table prefix_weight must be non-negative"));
        }
        if self.decode_batch.is_empty()
            || self.decode_context.is_empty()
            || self.decode_s.len() != self.decode_batch.len() * self.decode_context.len()
        {
            return Err(invalid(
                "step_table decode_s must hold decode_batch x decode_context values",
            ));
        }
        if !ascending(&self.decode_batch)
            || !ascending(&self.decode_context)
            || !non_negative(&self.decode_s)
        {
            return Err(invalid(
                "step_table decode axes must ascend and decode_s be non-negative",
            ));
        }
        Ok(())
    }
}

impl SessionSchedulerConfig {
    /// Take each class's TTFT and ITL targets from the router policy file's `policy_classes`.
    /// A class declared by more than one profile (the root and a model, or two models)
    /// must carry the same targets in each: the plugin judges a class by one service level.
    pub fn with_policy_classes(
        mut self,
        classes: &[PolicyClassTargets],
    ) -> Result<Self, ConfigError> {
        let ms = |v: Option<std::num::NonZeroU32>| v.map(|v| f64::from(v.get()));
        let mut levels: BTreeMap<String, ServiceLevel> = BTreeMap::new();
        for class in classes {
            let level = ServiceLevel {
                ttft_ms: ms(class.slo_ttft_ms),
                itl_ms: ms(class.slo_itl_ms),
            };
            match levels.get(&class.name) {
                Some(seen) if *seen != level => {
                    return Err(invalid(format!(
                        "policy class {:?} has different slo_ttft_ms / slo_itl_ms in two \
                         profiles{}; the session scheduler judges a class by one service level",
                        class.name,
                        class
                            .model
                            .as_deref()
                            .map(|m| format!(" (one is model {m:?})"))
                            .unwrap_or_default()
                    )));
                }
                _ => {
                    levels.insert(class.name.clone(), level);
                }
            }
        }
        self.service_levels = levels;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        self.validate_classes()?;
        self.validate_tiers()?;
        self.validate_targets()?;
        self.validate_kv()?;
        self.validate_compute()?;
        self.validate_rotation_admission()?;
        self.validate_fairness()?;
        self.validate_batch_yield()?;
        positive(self.admission.sessions.idle_end_s, "sessions.idle_end_s")
    }

    fn tier_known(&self, tier: &str, at: &str) -> Result<(), ConfigError> {
        if self.admission.tenant_tiers.contains_key(tier) {
            Ok(())
        } else {
            Err(invalid(format!("{at} names unknown tier {tier:?}")))
        }
    }

    fn validate_classes(&self) -> Result<(), ConfigError> {
        if self.service_levels.is_empty() {
            return Err(invalid(
                "the router policy file declares no policy_classes: the session scheduler \
                 judges turns by their class's slo_ttft_ms and slo_itl_ms",
            ));
        }
        for (class, level) in &self.service_levels {
            for (value, name) in [(level.ttft_ms, "ttft_ms"), (level.itl_ms, "itl_ms")] {
                if let Some(v) = value {
                    positive(v, &format!("service_levels.{class}.{name}"))?;
                }
            }
        }
        if !self.service_levels.contains_key(&self.default_class) {
            return Err(invalid(format!(
                "default_class {:?} is not a policy class",
                self.default_class
            )));
        }
        Ok(())
    }

    fn validate_tiers(&self) -> Result<(), ConfigError> {
        let a = &self.admission;
        if a.tenant_tiers.is_empty() {
            return Err(invalid("tenant_tiers must name at least one tier"));
        }
        let mut reserve = 0.0;
        for (tier, t) in &a.tenant_tiers {
            fraction(t.kv_reserve, &format!("tenant_tiers.{tier}.kv_reserve"))?;
            reserve += t.kv_reserve;
            if !(t.gate_share.is_finite() && t.gate_share > 0.0 && t.gate_share <= 1.0) {
                return Err(invalid(format!(
                    "tenant_tiers.{tier}.gate_share must be in (0, 1]"
                )));
            }
        }
        if reserve > 1.0 {
            return Err(invalid("tenant_tiers kv_reserve must sum to at most 1"));
        }
        self.tier_known(&a.identity.default_tier, "identity.default_tier")
    }

    fn validate_targets(&self) -> Result<(), ConfigError> {
        for (tier, classes) in &self.admission.targets {
            self.tier_known(tier, "targets")?;
            for (class, target) in classes {
                let Some(level) = self.service_levels.get(class) else {
                    return Err(invalid(format!(
                        "targets.{tier} names class {class:?}, which is not a policy class"
                    )));
                };
                if level.ttft_ms.is_none() || level.itl_ms.is_none() {
                    return Err(invalid(format!(
                        "targets.{tier}.{class}: a promised class needs slo_ttft_ms and \
                         slo_itl_ms on its policy class"
                    )));
                }
                if !(target.is_finite() && *target > 0.0 && *target < 1.0) {
                    return Err(invalid(format!("targets.{tier}.{class} must be in (0, 1)")));
                }
            }
        }
        Ok(())
    }

    fn validate_kv(&self) -> Result<(), ConfigError> {
        let kv = &self.admission.checks.kv_aware;
        if !(kv.hot_share.is_finite() && kv.hot_share > 0.0 && kv.hot_share <= 1.0) {
            return Err(invalid("checks.kv_aware.hot_share must be in (0, 1]"));
        }
        if !(kv.total_headroom.is_finite() && kv.total_headroom > 0.0 && kv.total_headroom <= 1.0) {
            return Err(invalid("checks.kv_aware.total_headroom must be in (0, 1]"));
        }
        if kv
            .shared_pool
            .is_some_and(|sp| !(sp.load_tokens_per_s.is_finite() && sp.load_tokens_per_s > 0.0))
        {
            return Err(invalid(
                "checks.kv_aware.shared_pool.load_tokens_per_s must be > 0",
            ));
        }
        if kv.shared_pool.is_some_and(|sp| sp.capacity_tokens == 0) {
            return Err(invalid(
                "checks.kv_aware.shared_pool.capacity_tokens must be > 0",
            ));
        }
        Ok(())
    }

    fn validate_compute(&self) -> Result<(), ConfigError> {
        let cb = &self.admission.checks.compute_budget;
        positive(cb.decode_headroom, "checks.compute_budget.decode_headroom")?;
        let qm = &cb.queue_model;
        if qm.budget_tokens == 0 {
            return Err(invalid(
                "checks.compute_budget.queue_model.budget_tokens must be positive",
            ));
        }
        cb.step_table
            .as_ref()
            .ok_or_else(|| invalid("checks.compute_budget needs step_table"))?
            .validate()?;
        for (class, t) in &cb.rate_rule.thresholds {
            if !self.service_levels.contains_key(class) {
                return Err(invalid(format!(
                    "compute_budget.rate_rule.thresholds: unknown class {class}"
                )));
            }
            positive(*t, "compute_budget.rate_rule.thresholds")?;
        }
        Ok(())
    }

    fn validate_rotation_admission(&self) -> Result<(), ConfigError> {
        let a = &self.admission;
        let ra = &a.rotation_admission;
        for (tier, t) in &ra.tiers {
            self.tier_known(tier, "rotation_admission.tiers")?;
            // Rotation parks seats of cycle and share tiers only.
            if a.fairness
                .within_tier
                .get(tier)
                .is_some_and(|w| w.preset == Preset::Protect)
            {
                return Err(invalid(format!(
                    "rotation_admission.tiers.{tier}: a protect tier is never rotated, so it has \
                     no cycle-back wait to bound"
                )));
            }
            positive(
                t.max_cycle_wait_s,
                &format!("rotation_admission.tiers.{tier}.max_cycle_wait_s"),
            )?;
            if let Some(keep) = t.keep_place_s {
                positive(
                    keep,
                    &format!("rotation_admission.tiers.{tier}.keep_place_s"),
                )?;
            }
        }
        if !(ra.admit_below.is_finite() && ra.admit_below > 0.0 && ra.admit_below <= 1.0) {
            return Err(invalid("rotation_admission.admit_below must be in (0, 1]"));
        }
        if !(ra.let_in_on_time > 0.0 && ra.let_in_on_time < 1.0) {
            return Err(invalid(
                "rotation_admission.let_in_on_time must be in (0, 1)",
            ));
        }
        Ok(())
    }

    fn validate_fairness(&self) -> Result<(), ConfigError> {
        let a = &self.admission;
        let f = &a.fairness;
        check_tier_order(&f.tier_order, a.tenant_tiers.keys())?;
        for tier in &f.tier_order {
            let Some(w) = f.within_tier.get(tier) else {
                return Err(invalid(format!("fairness.within_tier needs tier {tier:?}")));
            };
            if w.preset == Preset::Cycle {
                match w.cycle_stops {
                    Some(n) if n > 0 => {}
                    _ => {
                        return Err(invalid(format!(
                            "fairness.within_tier.{tier}: cycle needs cycle_stops >= 1"
                        )));
                    }
                }
                positive(
                    w.max_wait_between_turns_s.unwrap_or(0.0),
                    &format!("fairness.within_tier.{tier}.max_wait_between_turns_s"),
                )?;
            }
            if let Some(s) = w.min_seat_s
                && !(s.is_finite() && s >= 0.0)
            {
                return Err(invalid(format!(
                    "fairness.within_tier.{tier}.min_seat_s must be >= 0"
                )));
            }
            let Some(limit) = f.wait_limit_s.get(tier) else {
                return Err(invalid(format!(
                    "fairness.wait_limit_s needs tier {tier:?}"
                )));
            };
            positive(*limit, &format!("fairness.wait_limit_s.{tier}"))?;
        }
        for tier in f.within_tier.keys().chain(f.wait_limit_s.keys()) {
            self.tier_known(tier, "fairness")?;
        }
        if f.max_requests == 0 {
            return Err(invalid("max_requests must be at least 1"));
        }
        Ok(())
    }

    fn validate_batch_yield(&self) -> Result<(), ConfigError> {
        let Some(by) = &self.admission.fairness.batch_yield else {
            return Ok(());
        };
        let known = |c: &str| self.service_levels.contains_key(c);
        if !known(&by.class) {
            return Err(invalid(format!(
                "fairness.batch_yield.class {:?} has no service level",
                by.class
            )));
        }
        if by.watch.is_empty() {
            return Err(invalid("fairness.batch_yield.watch is empty"));
        }
        for c in &by.watch {
            if !known(c) || *c == by.class {
                return Err(invalid(format!(
                    "fairness.batch_yield.watch: {c:?} must be another class with a service level"
                )));
            }
            if self.class_rank(c) >= self.class_rank(&by.class) {
                return Err(invalid(format!(
                    "fairness.batch_yield.watch: {c:?} must rank above {:?}",
                    by.class
                )));
            }
        }
        Ok(())
    }

    /// The tier's rank, the reverse of its place in `tier_order`: 0 is the last tier and gives way
    /// first. An unknown tier ranks with it.
    pub fn shed_rank(&self, tier: &str) -> usize {
        self.admission
            .fairness
            .tier_order
            .iter()
            .rev()
            .position(|t| t == tier)
            .unwrap_or(0)
    }

    /// Whether `tier` is exempt from the caps that hold a lower tier (the live cap, the family
    /// cap's share of decode turns and the prefill rate rule): a `protect` tier is, since its own
    /// seat cap bounds it. An exempt tier is never held for its place behind a lower, non-exempt
    /// tier's waiter ([`crate::fairness::earlier`]).
    pub fn cap_exempt(&self, tier: &str) -> bool {
        self.is_protect(tier)
    }

    pub fn tier(&self, tier: &str) -> Option<&TierConfig> {
        self.admission.tenant_tiers.get(tier)
    }

    pub fn within(&self, tier: &str) -> Option<&WithinTier> {
        self.admission.fairness.within_tier.get(tier)
    }

    /// Whether `tier` is a `protect` tier (it sizes its own seats).
    pub fn is_protect(&self, tier: &str) -> bool {
        self.within(tier)
            .is_some_and(|w| w.preset == Preset::Protect)
    }

    /// A tier's wait limit (the tier's own; the longest one for an unknown tier).
    pub fn wait_limit(&self, tier: &str) -> Duration {
        let limits = &self.admission.fairness.wait_limit_s;
        let s = limits
            .get(tier)
            .copied()
            .unwrap_or_else(|| limits.values().copied().fold(0.0, f64::max));
        Duration::from_secs_f64(s)
    }

    /// The class with the loosest ITL target (no target is loosest, ties by name) that no
    /// promised pair names; `None` when there is none or no promised pair has an ITL target.
    pub fn filler_class(&self) -> Option<&str> {
        let promised = self.promised_pairs();
        promised
            .iter()
            .find_map(|(_, c, _)| self.service_level(c)?.itl_s())?;
        let looseness = |l: &ServiceLevel| l.itl_s().unwrap_or(f64::INFINITY);
        self.service_levels
            .iter()
            .filter(|(class, _)| !promised.iter().any(|(_, c, _)| c == *class))
            .max_by(|a, b| looseness(a.1).total_cmp(&looseness(b.1)))
            .map(|(class, _)| class.as_str())
    }

    /// A class's rank, 0 the highest: classes with a TTFT target first, tightest first, then the
    /// rest by name. No two classes share a rank.
    pub fn class_rank(&self, class: &str) -> usize {
        let key = |c: &str| {
            let ttft = self.service_level(c).and_then(|l| l.ttft_ms);
            (
                ttft.is_none(),
                ttft.map(|t| (t * 1000.0) as u64),
                c.to_owned(),
            )
        };
        let mine = key(class);
        self.service_levels.keys().filter(|c| key(c) < mine).count()
    }

    pub fn service_level(&self, class: &str) -> Option<&ServiceLevel> {
        self.service_levels.get(class)
    }

    /// The attainment promised to (tier, class), if any.
    pub fn target(&self, tier: &str, class: &str) -> Option<f64> {
        self.admission.targets.get(tier)?.get(class).copied()
    }

    /// Whether `tier` has an attainment target in some class.
    pub fn is_promised_tier(&self, tier: &str) -> bool {
        self.admission
            .targets
            .get(tier)
            .is_some_and(|classes| !classes.is_empty())
    }

    pub fn promised_pairs(&self) -> Vec<(String, String, f64)> {
        self.admission
            .targets
            .iter()
            .flat_map(|(tier, classes)| {
                classes
                    .iter()
                    .map(move |(class, t)| (tier.clone(), class.clone(), *t))
            })
            .collect()
    }
}

/// `order` must list every one of `tiers` once.
pub(crate) fn check_tier_order<'a>(
    order: &[String],
    tiers: impl Iterator<Item = &'a String> + Clone,
) -> Result<(), ConfigError> {
    for (i, tier) in order.iter().enumerate() {
        if !tiers.clone().any(|t| t == tier) {
            return Err(invalid(format!("tier_order names unknown tier {tier:?}")));
        }
        if order[..i].contains(tier) {
            return Err(invalid(format!("tier_order lists tier {tier:?} twice")));
        }
    }
    match tiers.into_iter().find(|t| !order.contains(t)) {
        Some(tier) => Err(invalid(format!(
            "tier_order does not list tier {tier:?}: it must list every tier once, best first"
        ))),
        None => Ok(()),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::policy::PolicyParameters;

    /// The policy file the unit tests run on.
    pub(crate) const M1_POLICY: &str = include_str!("../tests/data/unit-policy.yaml");

    /// Its prefill engine: 8192 token steps, long prompts capped at 1024, adaptive.
    pub(crate) const QUEUE_MODEL: QueueModelConfig = QueueModelConfig {
        budget_tokens: 8192,
        long_prefill_tokens: 1024,
        adaptive: true,
    };

    fn policy() -> serde_yaml::Value {
        serde_yaml::from_str(M1_POLICY).unwrap()
    }

    pub(crate) fn m1_parameters_yaml() -> String {
        serde_yaml::to_string(&policy()["request_classifier"]["parameters"]).unwrap()
    }

    /// The classes of policy file `file` with their targets, as the router hands them to the
    /// provider of the file's classifier.
    pub(crate) fn policy_classes(file: &str) -> Vec<PolicyClassTargets> {
        use std::sync::Arc;

        use dynamo_kv_router::plugins::request_classifier::*;
        use dynamo_kv_router::plugins::testing::classifier_from_policy_file;
        use parking_lot::Mutex;

        struct Unused;
        impl RequestClassifier for Unused {}

        let classes = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&classes);
        let mut registry = RouterPluginRegistry::default();
        let provider = move |parameters: &RequestClassifierParameters| {
            *seen.lock() = parameters.policy_classes().to_vec();
            let factory: RequestClassifierFactory = Arc::new(|_| Box::new(Unused));
            Ok(factory)
        };
        registry
            .register_request_classifier(crate::plugin::SESSION_SCHEDULER_TYPE, Arc::new(provider))
            .unwrap();
        let context = RequestClassifierContext::new(16, Vec::new);
        classifier_from_policy_file(&registry, file, context).unwrap();
        let classes = classes.lock();
        classes.clone()
    }

    /// The unit policy's classes.
    pub(crate) fn m1_policy_classes() -> Vec<PolicyClassTargets> {
        policy_classes(M1_POLICY)
    }

    /// Parse plugin parameters as the provider does, with the unit policy's classes.
    fn parse(v: serde_yaml::Value) -> Result<SessionSchedulerConfig, String> {
        let policy: PolicyParameters = serde_yaml::from_value(v).map_err(|e| e.to_string())?;
        policy
            .resolve(&m1_policy_classes())
            .map_err(|e| e.to_string())
    }

    /// The unit policy with its `request_classifier.parameters` replaced by `parameters_yaml`.
    pub(crate) fn m1_policy_file(parameters_yaml: &str) -> String {
        let mut v = policy();
        v["request_classifier"]["parameters"] = serde_yaml::from_str(parameters_yaml).unwrap();
        serde_yaml::to_string(&v).unwrap()
    }

    /// The classifier the router builds from the unit policy with `parameters_yaml` as the plugin's
    /// parameters: its provider also gets the file's policy classes.
    pub(crate) fn m1_classifier(
        registry: &dynamo_kv_router::plugins::RouterPluginRegistry,
        parameters_yaml: &str,
        context: dynamo_kv_router::plugins::request_classifier::RequestClassifierContext,
    ) -> Result<
        Box<dyn dynamo_kv_router::plugins::request_classifier::RequestClassifier>,
        dynamo_kv_router::plugins::request_classifier::RequestClassifierRegistryError,
    > {
        dynamo_kv_router::plugins::testing::classifier_from_policy_file(
            registry,
            &m1_policy_file(parameters_yaml),
            context,
        )
        .map(|classifier| classifier.expect("the file configures a classifier"))
    }

    pub(crate) fn m1() -> SessionSchedulerConfig {
        parse(policy()["request_classifier"]["parameters"].clone()).unwrap()
    }

    fn with(edit: impl FnOnce(&mut SessionSchedulerConfig)) -> Result<(), ConfigError> {
        let mut c = m1();
        edit(&mut c);
        c.validate()
    }

    #[test]
    fn the_unit_policy_resolves_to_the_expected_settings() {
        let c = m1();
        assert_eq!(c.default_class, "standard");
        let a = &c.admission;
        assert_eq!(a.identity.default_tier, "bronze");
        assert_eq!(a.tenant_tiers["gold"].kv_reserve, 0.30);
        assert_eq!(a.tenant_tiers["gold"].floor_seats, 2);
        assert_eq!(c.target("gold", "standard"), Some(0.90));
        assert_eq!(c.target("silver", "standard"), Some(0.70));
        assert_eq!(c.target("bronze", "best_effort"), None);
        assert_eq!(a.checks.kv_aware.hot_share, 0.90);
        assert_eq!(a.checks.compute_budget.queue_model, QUEUE_MODEL);
        assert_eq!(a.checks.kv_aware.shared_pool, None);
        assert_eq!(a.checks.compute_budget.decode_headroom, 0.9);
        assert_eq!(a.fairness.tier_order, ["gold", "silver", "bronze"]);
        assert_eq!(a.fairness.within_tier["gold"].preset, Preset::Protect);
        assert_eq!(a.fairness.within_tier["silver"].cycle_stops, Some(8));
        assert!(a.fairness.batch_yield.is_some());
        assert_eq!(c.wait_limit("bronze"), Duration::from_secs(3600));
        assert_eq!(a.sessions.idle_end_s, 86_400.0);
        assert_eq!(c.shed_rank("bronze"), 0);
        assert_eq!(c.service_level("standard").unwrap().itl_s(), Some(0.04));
        assert_eq!(
            c.service_level("standard").unwrap().ttft(),
            Some(Duration::from_secs(8))
        );
    }

    /// The plugin judges each class by the policy file's own `slo_ttft_ms` and
    /// `slo_itl_ms`; a promised class without both targets
    /// is refused, and a class with different targets in two profiles is refused.
    #[test]
    fn service_levels_come_from_the_policy_classes() {
        let c = m1();
        assert_eq!(c.service_level("best_effort").unwrap().itl_s(), Some(0.2));
        assert_eq!(c.service_level("best_effort").unwrap().ttft(), None);
        assert_eq!(c.service_levels.len(), 2);

        let params: PolicyParameters =
            serde_yaml::from_value(policy()["request_classifier"]["parameters"].clone()).unwrap();
        let err = params.clone().resolve(&[]).unwrap_err().to_string();
        assert!(err.contains("declares no policy_classes"), "{err}");

        let mut no_itl = m1_policy_classes();
        no_itl[0].slo_itl_ms = None;
        let err = params.clone().resolve(&no_itl).unwrap_err().to_string();
        assert!(err.contains("targets.gold.standard"), "{err}");

        let mut twice = m1_policy_classes();
        let mut model = twice[0].clone();
        model.model = Some("m".into());
        twice.push(model.clone());
        assert!(params.clone().resolve(&twice).is_ok(), "same targets");
        model.slo_itl_ms = std::num::NonZeroU32::new(50);
        twice.push(model);
        let err = params.resolve(&twice).unwrap_err().to_string();
        assert!(err.contains("\"standard\" has different"), "{err}");
    }

    /// The filler class is the loosest of the classes that no pair promises; no target is the
    /// loosest. There is none without a promised ITL target to size the workers by.
    #[test]
    fn the_filler_class_is_the_loosest_class_nothing_promises() {
        let with = |edit: &dyn Fn(&mut SessionSchedulerConfig)| {
            let mut c = m1();
            edit(&mut c);
            c.filler_class().map(str::to_owned)
        };
        assert_eq!(with(&|_| {}).as_deref(), Some("best_effort"));
        let loosest = with(&|c| {
            let level = |itl_ms| ServiceLevel {
                ttft_ms: None,
                itl_ms,
            };
            c.service_levels
                .insert("a_batch".into(), level(Some(500.0)));
            c.service_levels.insert("z_batch".into(), level(None));
        });
        assert_eq!(loosest.as_deref(), Some("z_batch"));
        let one_class = with(&|c| c.service_levels.retain(|class, _| class == "standard"));
        assert_eq!(one_class, None);
        let no_itl = with(&|c| {
            for l in c.service_levels.values_mut() {
                l.itl_ms = None;
            }
        });
        assert_eq!(no_itl, None);
    }

    /// A seat is kept for twice the think its client hinted, and for the least wait without a
    /// hint. A think of 300 s or more is a long one.
    #[test]
    fn a_seat_is_kept_for_twice_the_hinted_think() {
        let rules = IdleSeats::default();
        let waits = [None, Some(10.0), Some(100.0), Some(300.0)].map(|t| rules.wait_s(t));
        assert_eq!(waits, [60.0, 60.0, 200.0, 600.0]);
        assert!(!IdleSeats::long_think(None));
        assert!(!IdleSeats::long_think(Some(299.0)));
        assert!(IdleSeats::long_think(Some(300.0)));
    }

    #[test]
    fn inconsistent_values_fail_validation() {
        assert!(with(|c| c.admission.identity.default_tier = "platinum".into()).is_err());
        assert!(with(|c| c.default_class = "nope".into()).is_err());
        assert!(
            with(|c| {
                c.admission
                    .targets
                    .entry("silver".into())
                    .or_default()
                    .insert("best_effort".into(), 0.5);
            })
            .is_err(),
            "a promised class needs both targets"
        );
        assert!(
            with(|c| c
                .admission
                .targets
                .get_mut("gold")
                .unwrap()
                .insert("standard".into(), 1.2)
                .map(|_| ())
                .unwrap())
            .is_err()
        );
        assert!(with(|c| c.admission.checks.kv_aware.hot_share = 0.0).is_err());
        assert!(
            with(|c| c
                .admission
                .tenant_tiers
                .get_mut("silver")
                .unwrap()
                .kv_reserve = 0.8)
            .is_err()
        );
        assert!(with(|c| c.admission.fairness.tier_order.pop().map(|_| ()).unwrap()).is_err());
        assert!(
            with(|c| c.admission.fairness.tier_order =
                vec!["bronze".into(), "bronze".into(), "gold".into()])
            .is_err()
        );
        assert!(
            with(|c| {
                c.admission.fairness.within_tier.remove("bronze");
            })
            .is_err()
        );
        assert!(
            with(|c| {
                c.admission
                    .fairness
                    .within_tier
                    .get_mut("silver")
                    .unwrap()
                    .cycle_stops = Some(0);
            })
            .is_err()
        );
        assert!(
            with(|c| {
                c.admission.fairness.wait_limit_s.remove("gold");
            })
            .is_err()
        );
        assert!(with(|c| c.admission.checks.compute_budget.step_table = None).is_err());
        assert!(with(|c| c.admission.sessions.idle_end_s = 0.0).is_err());
        assert!(with(|c| c.admission.fairness.max_requests = 0).is_err());
        let pool = |capacity_tokens, load_tokens_per_s| {
            with(|c| {
                c.admission.checks.kv_aware.shared_pool = Some(SharedPool {
                    capacity_tokens,
                    load_tokens_per_s,
                })
            })
        };
        assert!(pool(1_000_000, 50_000.0).is_ok());
        assert!(pool(0, 50_000.0).is_err());
        assert!(pool(1_000_000, 0.0).is_err());
    }

    #[test]
    fn step_tables_are_checked() {
        let mut t = m1().admission.checks.compute_budget.step_table.unwrap();
        assert!(t.validate().is_ok());
        t.decode_s.pop();
        assert!(t.validate().is_err());
        let mut t = m1().admission.checks.compute_budget.step_table.unwrap();
        t.prefill_tokens.swap(0, 1);
        assert!(t.validate().is_err());
    }
}
