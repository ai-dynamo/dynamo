// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! RampMeter-style expected-KV-demand session admission control.
//!
//! Inspired by *Understanding and Preventing KV Capacity Driven Metastability in Agentic LLM
//! Serving* (arXiv:2612.38927; proposal issue #21537), this module provides an opt-in,
//! default-off admission controller that estimates the expected KV cache token demand of open
//! multi-turn sessions and holds *new* sessions when admitting them would push expected demand
//! above a configured fraction of KV capacity. Existing sessions are never gated so active
//! agentic workflows can drain without thrashing the KV pool.
//!
//! # Architecture & Complexity
//!
//! - [`RampMeterConfig`] configures capacity, threshold, six idle-time bins, return-probability
//!   priors, online adaptation parameters, and the maximum wait bound for new sessions.
//!   [`RampMeterConfig::default`] is disabled (`enabled: false`), leaving default router behavior
//!   unchanged.
//! - [`ExpectedDemandEstimator`] tracks each open session's longest observed prompt/prefix token
//!   count and last activity timestamp on a caller-supplied monotonic logical clock (`Duration`
//!   since estimator creation). Sessions live in one of six idle-time bins maintained by six
//!   timestamp-ordered FIFO queues plus per-bin aggregates (`session_count`,
//!   `longest_tokens_sum`, and online return probability). Because timestamps are monotonic,
//!   [`ExpectedDemandEstimator::advance`] migrates only sessions whose idle time crossed a bin
//!   edge (or expired) from the front of each bin queue, giving **O(1) amortized** per-call
//!   updates and **O(1)** expected-demand queries (a sum over six bins) rather than scanning all
//!   sessions on every check. Occasional queue compaction runs only when stale entries exceed
//!   `4 * max(open_sessions, 64)`, preserving O(1) amortized cost and bounded memory.
//! - [`RampMeterGateCore`] combines [`RampMeterConfig`] and [`ExpectedDemandEstimator`] to
//!   produce [`RampMeterDecision::Admit`] or [`RampMeterDecision::Hold`].
//! - [`RampMeterGate`] adapts [`RampMeterGateCore`] to [`DispatchGate`] using wall-clock
//!   [`tokio::time::Instant`] mapped onto the estimator's logical clock via a construction-time
//!   epoch (`now.saturating_duration_since(epoch)`). [`DispatchGate::check`] is strictly a
//!   read with respect to session membership (it advances idle-bin aging for `now` and inspects
//!   expected demand without registering the candidate session); only [`DispatchGate::dispatched`]
//!   (or explicit lifecycle passthroughs) registers or updates sessions.
//!
//! # Simplifications vs. Paper & Follow-Up Work
//!
//! - **Online return-probability estimator**: Each bin tracks exponentially decayed
//!   pseudo-counts `(returns, total)` seeded from `return_probability_priors` and `prior_weight`.
//!   When a session returns after an idle gap in bin `b`, bins `0..=b` record a return (the
//!   session reached each of those bins and eventually returned); when a session ends explicitly
//!   at idle gap in bin `b` or expires past the expiry horizon, bins `0..=b` (or `0..=5` on
//!   expiry) record a non-return. This estimates `P(returns eventually | reached bin b)` online
//!   without retaining full per-session inter-arrival histories.
//! - **Single-pool token budget**: This module models a single aggregate KV token capacity
//!   (`capacity_tokens`) rather than per-worker or disaggregated prefill/decode pools.
//! - **Router wiring (follow-up)**: Wiring [`RampMeterConfig`] into router CLI/YAML flags,
//!   host classifier installation, and Prometheus metrics export is intentionally deferred to a
//!   follow-up PR.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use tokio::time::Instant;

use dynamo_router_protocol::worker::WorkerWithDpRank;

use crate::classifier::{DispatchDecision, DispatchGate, DispatchHead, DispatchRecheck};

/// Number of idle-time bins tracked by [`ExpectedDemandEstimator`].
pub const RAMP_METER_NUM_BINS: usize = 6;

/// Default upper edges separating the six idle-time bins:
/// `[0, 10s)`, `[10s, 30s)`, `[30s, 60s)`, `[60s, 180s)`, `[180s, 600s)`, `[600s, expiry)`.
pub const DEFAULT_IDLE_BIN_EDGES: [Duration; RAMP_METER_NUM_BINS - 1] = [
    Duration::from_secs(10),
    Duration::from_secs(30),
    Duration::from_secs(60),
    Duration::from_secs(180),
    Duration::from_secs(600),
];

/// Default prior conditional return probabilities for each of the six idle-time bins.
pub const DEFAULT_RETURN_PROBABILITY_PRIORS: [f64; RAMP_METER_NUM_BINS] =
    [0.90, 0.75, 0.55, 0.35, 0.15, 0.05];

/// Default maximum wait duration for a held new session before unconditional admission.
pub const DEFAULT_MAX_NEW_SESSION_WAIT: Duration = Duration::from_secs(30);

/// Default upper bound on `retry_after` returned in [`RampMeterDecision::Hold`].
pub const DEFAULT_RETRY_INTERVAL: Duration = Duration::from_millis(250);

/// Default idle duration after which an inactive session expires without an explicit `end_session`.
pub const DEFAULT_SESSION_EXPIRY: Duration = Duration::from_secs(3600);

/// Default pseudo-count weight for per-bin return-probability priors.
pub const DEFAULT_PRIOR_WEIGHT: f64 = 10.0;

/// Default per-observation exponential decay factor for online return-probability updates.
pub const DEFAULT_OBSERVATION_DECAY: f64 = 0.99;

/// Minimum live-session floor used when deciding whether to compact stale bin-queue entries.
const COMPACTION_MIN_SESSIONS: usize = 64;

/// Validation error returned by [`RampMeterConfig::validate`].
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum RampMeterConfigError {
    /// `capacity_tokens` was zero while RampMeter is enabled.
    #[error("ramp_meter capacity_tokens must be greater than zero when enabled")]
    ZeroCapacity,
    /// `threshold` was NaN, infinite, or non-positive.
    #[error("ramp_meter threshold must be finite and greater than zero, got {0}")]
    InvalidThreshold(f64),
    /// `idle_bin_edges` were not strictly increasing or started at zero.
    #[error("ramp_meter idle_bin_edges must be strictly increasing and greater than zero")]
    NonIncreasingBinEdges,
    /// `max_new_session_wait` was zero while RampMeter is enabled.
    #[error("ramp_meter max_new_session_wait must be greater than zero when enabled")]
    ZeroMaxNewSessionWait,
    /// `retry_interval` was zero while RampMeter is enabled.
    #[error("ramp_meter retry_interval must be greater than zero when enabled")]
    ZeroRetryInterval,
    /// A bin return-probability prior was NaN, infinite, or outside `[0.0, 1.0]`.
    #[error(
        "ramp_meter return_probability_priors[{bin}] must be finite and in [0.0, 1.0], got {value}"
    )]
    InvalidReturnProbabilityPrior { bin: usize, value: f64 },
    /// `prior_weight` was NaN, infinite, or non-positive.
    #[error("ramp_meter prior_weight must be finite and greater than zero, got {0}")]
    InvalidPriorWeight(f64),
    /// `observation_decay` was NaN, infinite, or outside `(0.0, 1.0]`.
    #[error("ramp_meter observation_decay must be finite and in (0.0, 1.0], got {0}")]
    InvalidObservationDecay(f64),
    /// Explicit `session_expiry` did not exceed the last idle bin edge.
    #[error(
        "ramp_meter session_expiry ({expiry:?}) must be strictly greater than last idle bin edge ({last_edge:?})"
    )]
    SessionExpiryNotAfterLastEdge {
        expiry: Duration,
        last_edge: Duration,
    },
}

/// Configuration for RampMeter expected-KV-demand session admission control.
///
/// Defaults to disabled (`enabled: false`), preserving existing behavior when opt-in is not
/// enabled. Call [`Self::validate`] before constructing an estimator or gate (their constructors
/// also validate automatically).
#[derive(Debug, Clone, PartialEq)]
pub struct RampMeterConfig {
    /// Whether new-session admission gating is enabled. Defaults to `false`.
    pub enabled: bool,
    /// Total KV cache capacity in tokens used as the denominator for expected demand.
    pub capacity_tokens: u64,
    /// Fraction of `capacity_tokens` above which new sessions are held. Defaults to `1.0`.
    /// A new session is held when
    /// `expected_demand_tokens(now) + new_session_estimate_tokens > capacity_tokens * threshold`.
    pub threshold: f64,
    /// Five strictly increasing idle-time boundaries defining six idle bins:
    /// - Bin 0: `[0, edges[0])`
    /// - Bin 1: `[edges[0], edges[1])`
    /// - Bin 2: `[edges[1], edges[2])`
    /// - Bin 3: `[edges[2], edges[3])`
    /// - Bin 4: `[edges[3], edges[4])`
    /// - Bin 5: `[edges[4], effective_session_expiry())`
    ///
    /// Defaults to `[10s, 30s, 60s, 180s, 600s]`.
    pub idle_bin_edges: [Duration; RAMP_METER_NUM_BINS - 1],
    /// Maximum duration a new session may be held before it is admitted unconditionally to
    /// prevent starvation. Defaults to `30s`.
    pub max_new_session_wait: Duration,
    /// Prior conditional return probabilities for each of the six idle bins, each in `[0.0, 1.0]`.
    /// Defaults to `[0.90, 0.75, 0.55, 0.35, 0.15, 0.05]`.
    pub return_probability_priors: [f64; RAMP_METER_NUM_BINS],
    /// Pseudo-count strength of the per-bin priors. Must be finite and `> 0.0`.
    /// Defaults to `10.0`.
    pub prior_weight: f64,
    /// Exponential decay factor in `(0.0, 1.0]` applied per observation in each bin so online
    /// return probabilities adapt to workload changes. `1.0` disables decay. Defaults to `0.99`.
    pub observation_decay: f64,
    /// Maximum retry interval returned in [`RampMeterDecision::Hold`]; the actual `retry_after`
    /// is clamped to the remaining wait budget (`max_new_session_wait - queued_for`).
    /// Defaults to `250ms`.
    pub retry_interval: Duration,
    /// Optional idle duration after which an inactive session is expired automatically on
    /// [`ExpectedDemandEstimator::advance`] and counted as a non-return across all bins.
    ///
    /// When `None` (default), defaults to `max(DEFAULT_SESSION_EXPIRY, 2 * idle_bin_edges[4])`
    /// so returning sessions are retained across longer pauses while keeping bin 5 non-empty and
    /// memory bounded without explicit `end_session` calls. When `Some(d)`, `d` must exceed
    /// `idle_bin_edges[4]`.
    pub session_expiry: Option<Duration>,
}

impl Default for RampMeterConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            capacity_tokens: 0,
            threshold: 1.0,
            idle_bin_edges: DEFAULT_IDLE_BIN_EDGES,
            max_new_session_wait: DEFAULT_MAX_NEW_SESSION_WAIT,
            return_probability_priors: DEFAULT_RETURN_PROBABILITY_PRIORS,
            prior_weight: DEFAULT_PRIOR_WEIGHT,
            observation_decay: DEFAULT_OBSERVATION_DECAY,
            retry_interval: DEFAULT_RETRY_INTERVAL,
            session_expiry: None,
        }
    }
}

impl RampMeterConfig {
    /// Sets all six bin return-probability priors to the same value.
    pub fn with_uniform_prior(mut self, prior: f64) -> Self {
        self.return_probability_priors = [prior; RAMP_METER_NUM_BINS];
        self
    }

    /// Validates all configuration invariants.
    pub fn validate(&self) -> Result<(), RampMeterConfigError> {
        if self.enabled && self.capacity_tokens == 0 {
            return Err(RampMeterConfigError::ZeroCapacity);
        }
        if !self.threshold.is_finite() || self.threshold <= 0.0 {
            return Err(RampMeterConfigError::InvalidThreshold(self.threshold));
        }
        if self.idle_bin_edges[0].is_zero() {
            return Err(RampMeterConfigError::NonIncreasingBinEdges);
        }
        for pair in self.idle_bin_edges.windows(2) {
            if pair[1] <= pair[0] {
                return Err(RampMeterConfigError::NonIncreasingBinEdges);
            }
        }
        if self.enabled && self.max_new_session_wait.is_zero() {
            return Err(RampMeterConfigError::ZeroMaxNewSessionWait);
        }
        if self.enabled && self.retry_interval.is_zero() {
            return Err(RampMeterConfigError::ZeroRetryInterval);
        }
        for (bin, &value) in self.return_probability_priors.iter().enumerate() {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(RampMeterConfigError::InvalidReturnProbabilityPrior { bin, value });
            }
        }
        if !self.prior_weight.is_finite() || self.prior_weight <= 0.0 {
            return Err(RampMeterConfigError::InvalidPriorWeight(self.prior_weight));
        }
        if !self.observation_decay.is_finite()
            || self.observation_decay <= 0.0
            || self.observation_decay > 1.0
        {
            return Err(RampMeterConfigError::InvalidObservationDecay(
                self.observation_decay,
            ));
        }
        if let Some(expiry) = self.session_expiry {
            let last_edge = self.idle_bin_edges[RAMP_METER_NUM_BINS - 2];
            if expiry <= last_edge {
                return Err(RampMeterConfigError::SessionExpiryNotAfterLastEdge {
                    expiry,
                    last_edge,
                });
            }
        }
        Ok(())
    }

    /// Returns the effective idle expiry duration (`session_expiry`, or
    /// `max(DEFAULT_SESSION_EXPIRY, 2 * idle_bin_edges[4])`).
    pub fn effective_session_expiry(&self) -> Duration {
        self.session_expiry.unwrap_or_else(|| {
            let last_edge = self.idle_bin_edges[RAMP_METER_NUM_BINS - 2];
            DEFAULT_SESSION_EXPIRY.max(last_edge.saturating_mul(2))
        })
    }

    /// Returns the effective expected-demand limit in tokens (`capacity_tokens * threshold`).
    pub fn demand_limit_tokens(&self) -> f64 {
        self.capacity_tokens as f64 * self.threshold
    }
}

/// Per-bin metrics exposed by [`ExpectedDemandSnapshot`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IdleBinSnapshot {
    /// Number of currently tracked open sessions whose idle time falls in this bin.
    pub session_count: usize,
    /// Sum of longest observed prompt/prefix token counts for sessions in this bin.
    pub longest_tokens_sum: u64,
    /// Current online conditional return-probability estimate for this bin.
    pub return_probability: f64,
    /// Expected KV token demand contributed by this bin (`longest_tokens_sum * return_probability`).
    pub expected_demand_tokens: f64,
}

/// Metric snapshot of [`ExpectedDemandEstimator`] at a point in logical time.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpectedDemandSnapshot {
    /// Logical timestamp at which the snapshot was taken.
    pub now: Duration,
    /// Total open sessions tracked across all six bins.
    pub open_sessions: usize,
    /// Per-bin session counts, token aggregates, return probabilities, and expected demand.
    pub bins: [IdleBinSnapshot; RAMP_METER_NUM_BINS],
    /// Total expected KV token demand summed across all bins.
    pub expected_demand_tokens: f64,
    /// Configured KV capacity in tokens.
    pub capacity_tokens: u64,
    /// Effective demand limit (`capacity_tokens * threshold`).
    pub demand_limit_tokens: f64,
    /// Ratio `expected_demand_tokens / capacity_tokens` (`0.0` when `capacity_tokens == 0`).
    pub expected_utilization: f64,
    /// Cumulative count of sessions expired due to inactivity.
    pub expired_sessions_total: u64,
    /// Cumulative count of sessions closed explicitly via `end_session`.
    pub ended_sessions_total: u64,
}

#[derive(Debug, Clone)]
struct SessionEntry {
    longest_tokens: u64,
    last_activity: Duration,
    bin: usize,
    generation: u64,
}

#[derive(Debug, Clone)]
struct BinState {
    session_count: usize,
    longest_tokens_sum: u64,
    weighted_returns: f64,
    weighted_total: f64,
    queue: VecDeque<(Arc<str>, u64)>,
}

impl BinState {
    fn new(prior: f64, prior_weight: f64) -> Self {
        Self {
            session_count: 0,
            longest_tokens_sum: 0,
            weighted_returns: prior * prior_weight,
            weighted_total: prior_weight,
            queue: VecDeque::new(),
        }
    }

    #[inline]
    fn return_probability(&self) -> f64 {
        if self.weighted_total <= 0.0 {
            return 0.0;
        }
        (self.weighted_returns / self.weighted_total).clamp(0.0, 1.0)
    }

    #[inline]
    fn record_outcome(&mut self, returned: bool, decay: f64) {
        self.weighted_returns = self.weighted_returns * decay + if returned { 1.0 } else { 0.0 };
        self.weighted_total = self.weighted_total * decay + 1.0;
    }

    #[inline]
    fn expected_demand_tokens(&self) -> f64 {
        self.longest_tokens_sum as f64 * self.return_probability()
    }

    #[inline]
    fn add_session(&mut self, longest_tokens: u64) {
        self.session_count += 1;
        self.longest_tokens_sum = self.longest_tokens_sum.saturating_add(longest_tokens);
    }

    #[inline]
    fn remove_session(&mut self, longest_tokens: u64) {
        debug_assert!(self.session_count > 0);
        debug_assert!(self.longest_tokens_sum >= longest_tokens);
        self.session_count = self.session_count.saturating_sub(1);
        self.longest_tokens_sum = self.longest_tokens_sum.saturating_sub(longest_tokens);
    }
}

/// Online estimator of expected KV cache token demand across open agentic sessions.
///
/// Uses an explicit monotonic logical clock (`now: Duration`) so all aging, bin migration,
/// expiration, and probability updates are deterministic and directly unit-testable without
/// wall-clock sleeping. Passing a `now` earlier than a previously observed timestamp is clamped
/// to the last observed timestamp to preserve queue monotonicity invariants.
#[derive(Debug, Clone)]
pub struct ExpectedDemandEstimator {
    capacity_tokens: u64,
    demand_limit_tokens: f64,
    idle_bin_edges: [Duration; RAMP_METER_NUM_BINS - 1],
    session_expiry: Duration,
    observation_decay: f64,
    last_now: Duration,
    next_generation: u64,
    sessions: FxHashMap<Arc<str>, SessionEntry>,
    bins: [BinState; RAMP_METER_NUM_BINS],
    queued_entries: usize,
    expired_sessions_total: u64,
    ended_sessions_total: u64,
}

impl ExpectedDemandEstimator {
    /// Creates a new estimator from a validated [`RampMeterConfig`].
    pub fn new(config: &RampMeterConfig) -> Result<Self, RampMeterConfigError> {
        config.validate()?;
        let bins = std::array::from_fn(|i| {
            BinState::new(config.return_probability_priors[i], config.prior_weight)
        });
        Ok(Self {
            capacity_tokens: config.capacity_tokens,
            demand_limit_tokens: config.demand_limit_tokens(),
            idle_bin_edges: config.idle_bin_edges,
            session_expiry: config.effective_session_expiry(),
            observation_decay: config.observation_decay,
            last_now: Duration::ZERO,
            next_generation: 0,
            sessions: FxHashMap::default(),
            bins,
            queued_entries: 0,
            expired_sessions_total: 0,
            ended_sessions_total: 0,
        })
    }

    /// Maps an idle duration to its bin index in `0..RAMP_METER_NUM_BINS`.
    #[inline]
    pub fn bin_for_idle(&self, idle: Duration) -> usize {
        for (idx, &edge) in self.idle_bin_edges.iter().enumerate() {
            if idle < edge {
                return idx;
            }
        }
        RAMP_METER_NUM_BINS - 1
    }

    /// Advances the estimator's logical clock to `now`, migrating sessions whose idle time crossed
    /// bin boundaries and expiring sessions idle for at least `effective_session_expiry()`.
    ///
    /// Returns the number of sessions expired during this call.
    pub fn advance(&mut self, now: Duration) -> usize {
        let effective_now = now.max(self.last_now);
        self.last_now = effective_now;

        let mut expired_count = 0usize;
        // Process from highest bin to lowest so any session migrated into a higher bin enters
        // after older sessions already in that bin, preserving ascending `last_activity` order.
        for bin_idx in (0..RAMP_METER_NUM_BINS).rev() {
            while let Some((front_id, front_gen)) = self.bins[bin_idx].queue.front() {
                let front_gen = *front_gen;

                let Some(entry) = self.sessions.get(front_id) else {
                    self.bins[bin_idx].queue.pop_front();
                    self.queued_entries = self.queued_entries.saturating_sub(1);
                    continue;
                };
                if entry.generation != front_gen || entry.bin != bin_idx {
                    self.bins[bin_idx].queue.pop_front();
                    self.queued_entries = self.queued_entries.saturating_sub(1);
                    continue;
                }

                let idle = effective_now.saturating_sub(entry.last_activity);
                let stays_in_bin = if bin_idx == RAMP_METER_NUM_BINS - 1 {
                    idle < self.session_expiry
                } else {
                    idle < self.idle_bin_edges[bin_idx]
                };
                if stays_in_bin {
                    break;
                }

                let Some((session_id, _)) = self.bins[bin_idx].queue.pop_front() else {
                    break;
                };
                self.queued_entries = self.queued_entries.saturating_sub(1);

                if idle >= self.session_expiry {
                    if let Some(removed) = self.sessions.remove(&session_id) {
                        self.bins[bin_idx].remove_session(removed.longest_tokens);
                        self.record_outcome_through_bin(RAMP_METER_NUM_BINS - 1, false);
                        self.expired_sessions_total += 1;
                        expired_count += 1;
                    }
                } else {
                    let target_bin = self.bin_for_idle(idle);
                    debug_assert!(target_bin > bin_idx);
                    if let Some(session) = self.sessions.get_mut(&session_id) {
                        let tokens = session.longest_tokens;
                        let generation = session.generation;
                        session.bin = target_bin;
                        self.bins[bin_idx].remove_session(tokens);
                        self.bins[target_bin].add_session(tokens);
                        self.bins[target_bin]
                            .queue
                            .push_back((session_id, generation));
                        self.queued_entries += 1;
                    }
                }
            }
        }

        expired_count
    }

    /// Records a dispatched call for `session_id` with `prompt_tokens` at logical time `now`.
    ///
    /// - If `session_id` is new (or previously ended/expired), registers it in bin 0.
    /// - If `session_id` is already open, records a return event for the bins reached during its
    ///   idle gap (`0..=bin_for_idle(idle)`), updates its longest observed prefix tokens, and
    ///   moves it back to bin 0.
    pub fn observe_call(&mut self, session_id: &str, prompt_tokens: u64, now: Duration) {
        let effective_now = now.max(self.last_now);
        self.advance(effective_now);

        if let Some((key, entry)) = self.sessions.get_key_value(session_id) {
            let key = Arc::clone(key);
            let old_bin = entry.bin;
            let old_tokens = entry.longest_tokens;
            let idle = effective_now.saturating_sub(entry.last_activity);
            let idle_bin = self.bin_for_idle(idle);

            self.record_outcome_through_bin(idle_bin, true);
            self.bins[old_bin].remove_session(old_tokens);

            let new_tokens = old_tokens.max(prompt_tokens);
            let new_gen = self.allocate_generation();
            if let Some(session) = self.sessions.get_mut(&key) {
                session.longest_tokens = new_tokens;
                session.last_activity = effective_now;
                session.bin = 0;
                session.generation = new_gen;
            }
            self.bins[0].add_session(new_tokens);
            self.bins[0].queue.push_back((key, new_gen));
            self.queued_entries += 1;
            self.maybe_compact_queues();
        } else {
            let key: Arc<str> = Arc::from(session_id);
            let generation = self.allocate_generation();
            let entry = SessionEntry {
                longest_tokens: prompt_tokens,
                last_activity: effective_now,
                bin: 0,
                generation,
            };
            self.sessions.insert(Arc::clone(&key), entry);
            self.bins[0].add_session(prompt_tokens);
            self.bins[0].queue.push_back((key, generation));
            self.queued_entries += 1;
            self.maybe_compact_queues();
        }
    }

    /// Explicitly closes `session_id` at logical time `now`, recording a non-return across the
    /// idle bins reached since its last call and removing it from open-session tracking.
    ///
    /// Returns `true` if the session was open and removed, or `false` if unknown/already expired.
    pub fn end_session(&mut self, session_id: &str, now: Duration) -> bool {
        let effective_now = now.max(self.last_now);
        self.advance(effective_now);

        let Some(removed) = self.sessions.remove(session_id) else {
            return false;
        };
        let idle = effective_now.saturating_sub(removed.last_activity);
        let idle_bin = self.bin_for_idle(idle);
        self.bins[removed.bin].remove_session(removed.longest_tokens);
        self.record_outcome_through_bin(idle_bin, false);
        self.ended_sessions_total += 1;
        self.maybe_compact_queues();
        true
    }

    /// Expires all sessions whose idle time at `now` is at least `max_idle`, recording each as a
    /// non-return across the bins it reached.
    ///
    /// Returns the number of sessions expired (including any expired by the configured
    /// `effective_session_expiry()`).
    pub fn expire_idle(&mut self, now: Duration, max_idle: Duration) -> usize {
        let effective_now = now.max(self.last_now);
        let mut expired = self.advance(effective_now);

        let min_bin = self.bin_for_idle(max_idle);
        for bin_idx in (min_bin..RAMP_METER_NUM_BINS).rev() {
            while let Some((front_id, front_gen)) = self.bins[bin_idx].queue.front() {
                let front_gen = *front_gen;

                let Some(entry) = self.sessions.get(front_id) else {
                    self.bins[bin_idx].queue.pop_front();
                    self.queued_entries = self.queued_entries.saturating_sub(1);
                    continue;
                };
                if entry.generation != front_gen || entry.bin != bin_idx {
                    self.bins[bin_idx].queue.pop_front();
                    self.queued_entries = self.queued_entries.saturating_sub(1);
                    continue;
                }

                let idle = effective_now.saturating_sub(entry.last_activity);
                if idle < max_idle {
                    break;
                }

                let Some((session_id, _)) = self.bins[bin_idx].queue.pop_front() else {
                    break;
                };
                self.queued_entries = self.queued_entries.saturating_sub(1);

                if let Some(removed) = self.sessions.remove(&session_id) {
                    let idle_bin = self.bin_for_idle(idle);
                    self.bins[bin_idx].remove_session(removed.longest_tokens);
                    self.record_outcome_through_bin(idle_bin, false);
                    self.expired_sessions_total += 1;
                    expired += 1;
                }
            }
        }

        expired
    }

    /// Returns whether `session_id` is currently tracked as an open session (at the estimator's
    /// last advanced timestamp).
    #[inline]
    pub fn is_known_session(&self, session_id: &str) -> bool {
        self.sessions.contains_key(session_id)
    }

    /// Returns the number of currently tracked open sessions.
    #[inline]
    pub fn open_sessions(&self) -> usize {
        self.sessions.len()
    }

    /// Advances to `now` and returns the total expected KV demand in tokens across all six bins.
    pub fn expected_demand_tokens(&mut self, now: Duration) -> f64 {
        self.advance(now);
        self.expected_demand_tokens_current()
    }

    /// Returns the total expected KV demand in tokens at the estimator's last advanced timestamp
    /// without mutating state.
    #[inline]
    pub fn expected_demand_tokens_current(&self) -> f64 {
        self.bins.iter().map(BinState::expected_demand_tokens).sum()
    }

    /// Advances to `now` and returns a complete metric snapshot across all six idle-time bins.
    pub fn snapshot(&mut self, now: Duration) -> ExpectedDemandSnapshot {
        self.advance(now);
        let bins = std::array::from_fn(|i| {
            let bin = &self.bins[i];
            let return_probability = bin.return_probability();
            IdleBinSnapshot {
                session_count: bin.session_count,
                longest_tokens_sum: bin.longest_tokens_sum,
                return_probability,
                expected_demand_tokens: bin.longest_tokens_sum as f64 * return_probability,
            }
        });
        let expected_demand_tokens: f64 = bins.iter().map(|b| b.expected_demand_tokens).sum();
        let expected_utilization = if self.capacity_tokens > 0 {
            expected_demand_tokens / self.capacity_tokens as f64
        } else {
            0.0
        };
        ExpectedDemandSnapshot {
            now: self.last_now,
            open_sessions: self.sessions.len(),
            bins,
            expected_demand_tokens,
            capacity_tokens: self.capacity_tokens,
            demand_limit_tokens: self.demand_limit_tokens,
            expected_utilization,
            expired_sessions_total: self.expired_sessions_total,
            ended_sessions_total: self.ended_sessions_total,
        }
    }

    #[inline]
    fn allocate_generation(&mut self) -> u64 {
        self.next_generation = self.next_generation.wrapping_add(1);
        self.next_generation
    }

    #[inline]
    fn record_outcome_through_bin(&mut self, max_bin: usize, returned: bool) {
        let decay = self.observation_decay;
        for bin in &mut self.bins[..=max_bin] {
            bin.record_outcome(returned, decay);
        }
    }

    fn maybe_compact_queues(&mut self) {
        let threshold = self.sessions.len().max(COMPACTION_MIN_SESSIONS) * 4;
        if self.queued_entries <= threshold {
            return;
        }
        let sessions = &self.sessions;
        let mut live_total = 0usize;
        for (bin_idx, bin) in self.bins.iter_mut().enumerate() {
            bin.queue.retain(|(id, generation)| {
                sessions
                    .get(id)
                    .is_some_and(|entry| entry.generation == *generation && entry.bin == bin_idx)
            });
            live_total += bin.queue.len();
        }
        self.queued_entries = live_total;
    }
}

/// Admission decision produced by [`RampMeterGateCore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RampMeterDecision {
    /// Admit the request for dispatch.
    Admit,
    /// Hold the new-session request and recheck after at most `retry_after`.
    Hold { retry_after: Duration },
}

/// Pure, logical-clock session admission gate combining [`RampMeterConfig`] and
/// [`ExpectedDemandEstimator`].
#[derive(Debug, Clone)]
pub struct RampMeterGateCore {
    config: RampMeterConfig,
    estimator: ExpectedDemandEstimator,
}

impl RampMeterGateCore {
    /// Constructs a new gate core after validating `config`.
    pub fn new(config: RampMeterConfig) -> Result<Self, RampMeterConfigError> {
        let estimator = ExpectedDemandEstimator::new(&config)?;
        Ok(Self { config, estimator })
    }

    /// Returns a reference to the gate's configuration.
    pub fn config(&self) -> &RampMeterConfig {
        &self.config
    }

    /// Returns a shared reference to the underlying estimator.
    pub fn estimator(&self) -> &ExpectedDemandEstimator {
        &self.estimator
    }

    /// Returns a mutable reference to the underlying estimator.
    pub fn estimator_mut(&mut self) -> &mut ExpectedDemandEstimator {
        &mut self.estimator
    }

    /// Evaluates whether a request should be admitted or held at logical time `now`.
    ///
    /// Rules (applied in order):
    /// 1. Disabled config -> [`RampMeterDecision::Admit`].
    /// 2. Existing session (`!is_new_session`) -> [`RampMeterDecision::Admit`].
    /// 3. `queued_for >= max_new_session_wait` -> [`RampMeterDecision::Admit`] (bounded wait).
    /// 4. `expected_demand_tokens(now) + new_session_estimate_tokens > capacity_tokens * threshold`
    ///    -> [`RampMeterDecision::Hold`] with `retry_after = min(retry_interval, remaining_wait)`.
    /// 5. Otherwise (including exact equality `==`) -> [`RampMeterDecision::Admit`].
    pub fn check(
        &mut self,
        is_new_session: bool,
        new_session_estimate_tokens: u64,
        queued_for: Duration,
        now: Duration,
    ) -> RampMeterDecision {
        if !self.config.enabled || !is_new_session {
            return RampMeterDecision::Admit;
        }
        if queued_for >= self.config.max_new_session_wait {
            return RampMeterDecision::Admit;
        }

        let expected = self.estimator.expected_demand_tokens(now);
        let projected = expected + new_session_estimate_tokens as f64;
        if projected > self.config.demand_limit_tokens() {
            let remaining = self.config.max_new_session_wait.saturating_sub(queued_for);
            let retry_after = self.config.retry_interval.min(remaining);
            RampMeterDecision::Hold { retry_after }
        } else {
            RampMeterDecision::Admit
        }
    }

    /// Convenience check for a request with an optional session identifier.
    ///
    /// Sessionless requests (`None`) are always admitted. For session-bearing requests, advances
    /// the estimator to `now` before checking whether `session_id` is already open (without
    /// registering it), then delegates to [`Self::check`].
    pub fn check_session(
        &mut self,
        session_id: Option<&str>,
        new_session_estimate_tokens: u64,
        queued_for: Duration,
        now: Duration,
    ) -> RampMeterDecision {
        if !self.config.enabled {
            return RampMeterDecision::Admit;
        }
        let Some(session_id) = session_id else {
            return RampMeterDecision::Admit;
        };
        self.estimator.advance(now);
        let is_new = !self.estimator.is_known_session(session_id);
        self.check(is_new, new_session_estimate_tokens, queued_for, now)
    }

    /// Advances the estimator's logical clock to `now`.
    pub fn advance(&mut self, now: Duration) -> usize {
        self.estimator.advance(now)
    }

    /// Records a dispatched call in the underlying estimator.
    pub fn observe_call(&mut self, session_id: &str, prompt_tokens: u64, now: Duration) {
        self.estimator.observe_call(session_id, prompt_tokens, now);
    }

    /// Explicitly ends a session in the underlying estimator.
    pub fn end_session(&mut self, session_id: &str, now: Duration) -> bool {
        self.estimator.end_session(session_id, now)
    }

    /// Expires sessions idle for at least `max_idle` at `now`.
    pub fn expire_idle(&mut self, now: Duration, max_idle: Duration) -> usize {
        self.estimator.expire_idle(now, max_idle)
    }

    /// Returns whether `session_id` is currently tracked as an open session.
    pub fn is_known_session(&self, session_id: &str) -> bool {
        self.estimator.is_known_session(session_id)
    }

    /// Returns the expected KV demand in tokens at `now`.
    pub fn expected_demand_tokens(&mut self, now: Duration) -> f64 {
        self.estimator.expected_demand_tokens(now)
    }

    /// Returns a point-in-time metric snapshot at `now`.
    pub fn snapshot(&mut self, now: Duration) -> ExpectedDemandSnapshot {
        self.estimator.snapshot(now)
    }
}

/// [`DispatchGate`] adapter around [`RampMeterGateCore`].
///
/// Maps monotonic [`tokio::time::Instant`] wall time onto the estimator's logical clock using
/// the construction-time epoch (`now.saturating_duration_since(epoch)`).
///
/// # Contract Notes
///
/// - [`DispatchGate::check`] never registers the candidate session; it only advances idle-bin
///   timestamps for `Instant::now()` and reads whether the session is known and whether projected
///   demand exceeds the configured limit.
/// - [`DispatchGate::dispatched`] registers/updates the dispatched session via `observe_call`
///   and notifies any attached [`DispatchRecheck`] handle (outside internal locks).
/// - Classifiers installing this gate should key each session's lane with
///   [`crate::ClassifyRequest::set_lane_key`] (for example, by session ID) so holding a new
///   session does not block unrelated requests in the shared queue.
#[derive(Debug)]
pub struct RampMeterGate {
    epoch: Instant,
    enabled: bool,
    inner: Mutex<RampMeterGateCore>,
    recheck: Mutex<Option<DispatchRecheck>>,
}

impl RampMeterGate {
    /// Creates a new [`RampMeterGate`] whose logical-clock epoch is `Instant::now()`.
    pub fn new(config: RampMeterConfig) -> Result<Self, RampMeterConfigError> {
        Self::with_epoch(config, Instant::now())
    }

    /// Creates a new [`RampMeterGate`] with an explicit logical-clock epoch.
    pub fn with_epoch(
        config: RampMeterConfig,
        epoch: Instant,
    ) -> Result<Self, RampMeterConfigError> {
        let enabled = config.enabled;
        let core = RampMeterGateCore::new(config)?;
        Ok(Self {
            epoch,
            enabled,
            inner: Mutex::new(core),
            recheck: Mutex::new(None),
        })
    }

    /// Records a call observation for `session_id` at the current wall-clock instant and
    /// notifies the attached [`DispatchRecheck`], if any.
    pub fn observe_call(&self, session_id: &str, prompt_tokens: u64) {
        let now = self.elapsed_since_epoch(Instant::now());
        self.inner
            .lock()
            .observe_call(session_id, prompt_tokens, now);
        self.notify_recheck();
    }

    /// Explicitly ends `session_id` at the current wall-clock instant.
    ///
    /// If the session was open, removes it and notifies the attached [`DispatchRecheck`] because
    /// expected demand decreased and held new sessions may now be eligible to proceed.
    pub fn end_session(&self, session_id: &str) -> bool {
        let now = self.elapsed_since_epoch(Instant::now());
        let removed = self.inner.lock().end_session(session_id, now);
        if removed {
            self.notify_recheck();
        }
        removed
    }

    /// Expires sessions idle for at least `max_idle` at the current wall-clock instant.
    ///
    /// Notifies the attached [`DispatchRecheck`] if at least one session expired.
    pub fn expire_idle(&self, max_idle: Duration) -> usize {
        let now = self.elapsed_since_epoch(Instant::now());
        let expired = self.inner.lock().expire_idle(now, max_idle);
        if expired > 0 {
            self.notify_recheck();
        }
        expired
    }

    /// Returns whether `session_id` is currently tracked as an open session.
    pub fn is_known_session(&self, session_id: &str) -> bool {
        let now = self.elapsed_since_epoch(Instant::now());
        let mut core = self.inner.lock();
        core.advance(now);
        core.is_known_session(session_id)
    }

    /// Returns a point-in-time metric snapshot at the current wall-clock instant.
    pub fn snapshot(&self) -> ExpectedDemandSnapshot {
        let now = self.elapsed_since_epoch(Instant::now());
        self.inner.lock().snapshot(now)
    }

    /// Returns a clone of the gate's configuration.
    pub fn config(&self) -> RampMeterConfig {
        self.inner.lock().config().clone()
    }

    #[inline]
    fn elapsed_since_epoch(&self, now: Instant) -> Duration {
        now.saturating_duration_since(self.epoch)
    }

    fn notify_recheck(&self) {
        let recheck = self.recheck.lock().clone();
        if let Some(recheck) = recheck {
            recheck.notify();
        }
    }

    fn check_with_clock(
        &self,
        head: &DispatchHead<'_>,
        mut now_fn: impl FnMut() -> Instant,
    ) -> DispatchDecision {
        if !self.enabled {
            return DispatchDecision::go(None);
        }
        let Some(session_ctx) = head.info().session_context() else {
            return DispatchDecision::go(None);
        };

        let estimate_tokens = head.info().isl_tokens() as u64;
        let (decision, max_new_session_wait, retry_interval, checked_at) = {
            let mut core = self.inner.lock();
            let checked_at = now_fn();
            let now = self.elapsed_since_epoch(checked_at);
            let queued_for = checked_at.saturating_duration_since(head.queued_at());
            let decision = core.check_session(
                Some(session_ctx.session_id()),
                estimate_tokens,
                queued_for,
                now,
            );
            (
                decision,
                core.config().max_new_session_wait,
                core.config().retry_interval,
                checked_at,
            )
        };

        match decision {
            RampMeterDecision::Admit => DispatchDecision::go(None),
            RampMeterDecision::Hold { retry_after } => {
                let after_check = now_fn();
                let after_queued_for = after_check.saturating_duration_since(head.queued_at());
                if after_queued_for >= max_new_session_wait {
                    return DispatchDecision::go(None);
                }

                let deadline = checked_at + retry_after;
                let until = if deadline > after_check {
                    deadline
                } else {
                    let remaining = max_new_session_wait - after_queued_for;
                    after_check + retry_interval.min(remaining)
                };
                DispatchDecision::Hold { until: Some(until) }
            }
        }
    }
}

impl DispatchGate for RampMeterGate {
    fn check(&self, head: &DispatchHead<'_>) -> DispatchDecision {
        self.check_with_clock(head, Instant::now)
    }

    fn dispatched(&self, head: &DispatchHead<'_>, _target: Option<WorkerWithDpRank>) {
        if let Some(session_ctx) = head.info().session_context() {
            let now = self.elapsed_since_epoch(Instant::now());
            let prompt_tokens = head.info().isl_tokens() as u64;
            self.inner
                .lock()
                .observe_call(session_ctx.session_id(), prompt_tokens, now);
            self.notify_recheck();
        }
    }

    fn attach(&self, recheck: DispatchRecheck) {
        *self.recheck.lock() = Some(recheck);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use dynamo_router_protocol::session::SessionContext;

    use super::*;

    fn test_config(capacity_tokens: u64) -> RampMeterConfig {
        RampMeterConfig {
            enabled: true,
            capacity_tokens,
            threshold: 1.0,
            idle_bin_edges: DEFAULT_IDLE_BIN_EDGES,
            max_new_session_wait: Duration::from_secs(10),
            return_probability_priors: [1.0, 0.8, 0.6, 0.4, 0.2, 0.1],
            prior_weight: 10.0,
            observation_decay: 0.95,
            retry_interval: Duration::from_millis(500),
            session_expiry: None,
        }
    }

    #[test]
    fn default_config_is_disabled_and_valid() {
        let cfg = RampMeterConfig::default();
        assert!(!cfg.enabled);
        assert_eq!(cfg.threshold, 1.0);
        assert_eq!(cfg.effective_session_expiry(), DEFAULT_SESSION_EXPIRY);
        assert_eq!(cfg.validate(), Ok(()));
    }

    #[test]
    fn config_validation_rejects_invalid_settings() {
        let mut cfg = RampMeterConfig {
            enabled: true,
            capacity_tokens: 0,
            ..Default::default()
        };
        assert_eq!(cfg.validate(), Err(RampMeterConfigError::ZeroCapacity));

        cfg.capacity_tokens = 10_000;
        for bad_threshold in [0.0, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad = cfg.clone();
            bad.threshold = bad_threshold;
            assert!(matches!(
                bad.validate(),
                Err(RampMeterConfigError::InvalidThreshold(_))
            ));
        }

        let mut bad_edges = cfg.clone();
        bad_edges.idle_bin_edges[0] = Duration::ZERO;
        assert_eq!(
            bad_edges.validate(),
            Err(RampMeterConfigError::NonIncreasingBinEdges)
        );

        // Equal adjacent edges
        let mut eq_edges = cfg.clone();
        eq_edges.idle_bin_edges[2] = eq_edges.idle_bin_edges[1];
        assert_eq!(
            eq_edges.validate(),
            Err(RampMeterConfigError::NonIncreasingBinEdges)
        );

        // Decreasing edges
        let mut dec_edges = cfg.clone();
        dec_edges.idle_bin_edges[4] = Duration::from_secs(100);
        assert_eq!(
            dec_edges.validate(),
            Err(RampMeterConfigError::NonIncreasingBinEdges)
        );

        // Zero max_new_session_wait when enabled (allowed when disabled)
        let mut zero_wait = cfg.clone();
        zero_wait.max_new_session_wait = Duration::ZERO;
        assert_eq!(
            zero_wait.validate(),
            Err(RampMeterConfigError::ZeroMaxNewSessionWait)
        );
        zero_wait.enabled = false;
        assert_eq!(zero_wait.validate(), Ok(()));

        // Zero retry interval when enabled
        let mut zero_retry = cfg.clone();
        zero_retry.retry_interval = Duration::ZERO;
        assert_eq!(
            zero_retry.validate(),
            Err(RampMeterConfigError::ZeroRetryInterval)
        );

        // Invalid return probability priors
        for bad_prior in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
            let mut bad = cfg.clone();
            bad.return_probability_priors[3] = bad_prior;
            assert!(matches!(
                bad.validate(),
                Err(RampMeterConfigError::InvalidReturnProbabilityPrior { bin: 3, .. })
            ));
        }

        // Invalid prior weight & decay
        let mut bad_weight = cfg.clone();
        bad_weight.prior_weight = 0.0;
        assert!(matches!(
            bad_weight.validate(),
            Err(RampMeterConfigError::InvalidPriorWeight(_))
        ));

        for bad_decay in [0.0, -0.1, 1.01, f64::NAN] {
            let mut bad = cfg.clone();
            bad.observation_decay = bad_decay;
            assert!(matches!(
                bad.validate(),
                Err(RampMeterConfigError::InvalidObservationDecay(_))
            ));
        }

        // Explicit session expiry not strictly after last edge
        let mut bad_expiry = cfg.clone();
        bad_expiry.session_expiry = Some(DEFAULT_IDLE_BIN_EDGES[4]);
        assert!(matches!(
            bad_expiry.validate(),
            Err(RampMeterConfigError::SessionExpiryNotAfterLastEdge { .. })
        ));
    }

    #[test]
    fn returning_session_after_25_minutes_is_not_gated_as_new() {
        let mut gate = RampMeterGateCore::new(test_config(10_000)).unwrap();
        gate.observe_call("returning", 9_000, Duration::ZERO);
        gate.observe_call("active", 9_000, Duration::from_secs(1_499));

        let now = Duration::from_secs(1_500);
        assert!(matches!(
            gate.check_session(Some("new"), 2_000, Duration::ZERO, now),
            RampMeterDecision::Hold { .. }
        ));
        assert_eq!(
            gate.check_session(Some("returning"), 9_000, Duration::ZERO, now),
            RampMeterDecision::Admit
        );
        assert!(gate.is_known_session("returning"));
    }

    #[test]
    fn effective_session_expiry_respects_floor_scaling_and_override() {
        let mut cfg = test_config(10_000);
        assert_eq!(cfg.effective_session_expiry(), DEFAULT_SESSION_EXPIRY);

        cfg.idle_bin_edges = [
            Duration::from_secs(60),
            Duration::from_secs(300),
            Duration::from_secs(600),
            Duration::from_secs(1200),
            Duration::from_secs(2400),
        ];
        assert_eq!(cfg.effective_session_expiry(), Duration::from_secs(4800));

        cfg.idle_bin_edges = DEFAULT_IDLE_BIN_EDGES;
        cfg.session_expiry = Some(Duration::from_secs(1200));
        assert_eq!(cfg.effective_session_expiry(), Duration::from_secs(1200));
        assert_eq!(cfg.validate(), Ok(()));
    }

    #[test]
    fn bin_assignment_and_migration_across_idle_growth_and_expiry() {
        let mut cfg = test_config(100_000);
        cfg.session_expiry = Some(Duration::from_secs(1200));
        let mut est = ExpectedDemandEstimator::new(&cfg).unwrap();

        est.observe_call("s1", 4_000, Duration::ZERO);
        assert!(est.is_known_session("s1"));

        // Walk through all six bins: [0,10), [10,30), [30,60), [60,180), [180,600), [600,1200)
        let checkpoints = [
            (Duration::from_secs(0), 0usize),
            (Duration::from_secs(9), 0),
            (Duration::from_secs(10), 1),
            (Duration::from_secs(29), 1),
            (Duration::from_secs(30), 2),
            (Duration::from_secs(60), 3),
            (Duration::from_secs(180), 4),
            (Duration::from_secs(600), 5),
            (Duration::from_secs(1199), 5),
        ];

        for (t, expected_bin) in checkpoints {
            let snap = est.snapshot(t);
            assert_eq!(snap.open_sessions, 1, "at t={t:?}");
            for b in 0..RAMP_METER_NUM_BINS {
                if b == expected_bin {
                    assert_eq!(snap.bins[b].session_count, 1, "at t={t:?}, bin={b}");
                    assert_eq!(
                        snap.bins[b].longest_tokens_sum, 4_000,
                        "at t={t:?}, bin={b}"
                    );
                } else {
                    assert_eq!(snap.bins[b].session_count, 0, "at t={t:?}, bin={b}");
                    assert_eq!(snap.bins[b].longest_tokens_sum, 0, "at t={t:?}, bin={b}");
                }
            }
        }

        // At t = 1200s (configured session_expiry), s1 expires without returning.
        let snap = est.snapshot(Duration::from_secs(1200));
        assert_eq!(snap.open_sessions, 0);
        assert!(!est.is_known_session("s1"));
        assert_eq!(snap.expired_sessions_total, 1);
        assert_eq!(snap.expected_demand_tokens, 0.0);
        // Expiry recorded a non-return across all bins, lowering return probabilities from priors.
        for b in 0..RAMP_METER_NUM_BINS {
            assert!(
                snap.bins[b].return_probability < cfg.return_probability_priors[b],
                "bin {b} probability did not decrease after expiry"
            );
        }
    }

    #[test]
    fn return_probability_updates_move_in_expected_directions() {
        let mut cfg = test_config(100_000);
        cfg = cfg.with_uniform_prior(0.5);
        let mut est = ExpectedDemandEstimator::new(&cfg).unwrap();

        let initial = est.snapshot(Duration::ZERO);
        let p_init: [f64; RAMP_METER_NUM_BINS] =
            std::array::from_fn(|i| initial.bins[i].return_probability);

        // Session returns after 45s idle (bin 2): bins 0, 1, 2 should strictly increase; 3..5 unchanged.
        est.observe_call("s1", 1_000, Duration::ZERO);
        est.observe_call("s1", 2_000, Duration::from_secs(45));
        let after_return = est.snapshot(Duration::from_secs(45));
        for (b, &p_before) in p_init.iter().enumerate().take(3) {
            assert!(
                after_return.bins[b].return_probability > p_before,
                "bin {b} should increase after return in bin 2"
            );
        }
        for (b, &p_before) in p_init.iter().enumerate().skip(3) {
            assert_eq!(
                after_return.bins[b].return_probability, p_before,
                "bin {b} should remain unchanged"
            );
        }

        // Session ends after 15s idle (bin 1): bins 0 and 1 should strictly decrease.
        let p_before_end = [
            after_return.bins[0].return_probability,
            after_return.bins[1].return_probability,
            after_return.bins[2].return_probability,
        ];
        assert!(est.end_session("s1", Duration::from_secs(60)));
        let after_end = est.snapshot(Duration::from_secs(60));
        assert_eq!(after_end.ended_sessions_total, 1);
        assert!(after_end.bins[0].return_probability < p_before_end[0]);
        assert!(after_end.bins[1].return_probability < p_before_end[1]);
        assert_eq!(after_end.bins[2].return_probability, p_before_end[2]);
    }

    #[test]
    fn expected_demand_aggregates_longest_tokens_across_bins() {
        let mut cfg = test_config(100_000);
        cfg.return_probability_priors = [1.0, 0.5, 0.25, 0.1, 0.05, 0.01];
        let mut est = ExpectedDemandEstimator::new(&cfg).unwrap();

        // s1 starts at t=0 with 10_000 tokens; at t=40s it sits in bin 2 (p=0.25) -> 2_500.
        est.observe_call("s1", 10_000, Duration::ZERO);
        // s2 starts at t=25s with 8_000 tokens; at t=40s idle=15s -> bin 1 (p=0.5) -> 4_000.
        est.observe_call("s2", 8_000, Duration::from_secs(25));
        // s3 starts at t=38s with 2_000 tokens, then at t=39s with 1_500 (shorter);
        // longest stays 2_000 in bin 0 (p=1.0 -> stays 1.0 even after return) -> 2_000.
        est.observe_call("s3", 2_000, Duration::from_secs(38));
        est.observe_call("s3", 1_500, Duration::from_secs(39));

        let demand = est.expected_demand_tokens(Duration::from_secs(40));
        let expected = 10_000.0 * 0.25 + 8_000.0 * 0.5 + 2_000.0 * 1.0;
        assert!(
            (demand - expected).abs() < 1e-9,
            "expected {expected}, got {demand}"
        );

        let snap = est.snapshot(Duration::from_secs(40));
        assert_eq!(snap.open_sessions, 3);
        assert_eq!(snap.bins[0].longest_tokens_sum, 2_000);
        assert_eq!(snap.bins[1].longest_tokens_sum, 8_000);
        assert_eq!(snap.bins[2].longest_tokens_sum, 10_000);
        assert!((snap.expected_utilization - expected / 100_000.0).abs() < 1e-9);
    }

    #[test]
    fn gate_core_threshold_boundary_existing_max_wait_and_disabled() {
        let mut cfg = test_config(10_000);
        cfg.threshold = 0.8; // limit = 8_000 tokens
        cfg.return_probability_priors = [1.0; RAMP_METER_NUM_BINS];
        cfg.max_new_session_wait = Duration::from_secs(5);
        cfg.retry_interval = Duration::from_millis(500);

        let mut core = RampMeterGateCore::new(cfg.clone()).unwrap();
        core.observe_call("existing", 6_000, Duration::ZERO);

        // Just below limit: 6_000 + 1_999 = 7_999 < 8_000 -> Admit
        assert_eq!(
            core.check(true, 1_999, Duration::ZERO, Duration::ZERO),
            RampMeterDecision::Admit
        );

        // Exact boundary: 6_000 + 2_000 = 8_000 == 8_000 -> Admit (strict > holds)
        assert_eq!(
            core.check(true, 2_000, Duration::ZERO, Duration::ZERO),
            RampMeterDecision::Admit
        );

        // Just above limit: 6_000 + 2_001 = 8_001 > 8_000 -> Hold with retry_interval
        assert_eq!(
            core.check(true, 2_001, Duration::ZERO, Duration::ZERO),
            RampMeterDecision::Hold {
                retry_after: Duration::from_millis(500),
            }
        );

        // Retry clamped to remaining max_new_session_wait
        assert_eq!(
            core.check(
                true,
                2_001,
                Duration::from_millis(4_800),
                Duration::from_secs(1)
            ),
            RampMeterDecision::Hold {
                retry_after: Duration::from_millis(200),
            }
        );

        // Existing session is never gated even when far over capacity
        core.observe_call("existing2", 20_000, Duration::from_secs(1));
        assert_eq!(
            core.check(false, 50_000, Duration::ZERO, Duration::from_secs(1)),
            RampMeterDecision::Admit
        );

        // New session held until max_new_session_wait, then admitted unconditionally
        assert_eq!(
            core.check(true, 5_000, Duration::from_secs(5), Duration::from_secs(1)),
            RampMeterDecision::Admit
        );
        assert_eq!(
            core.check(true, 5_000, Duration::from_secs(6), Duration::from_secs(1)),
            RampMeterDecision::Admit
        );

        // Disabled config always admits even when over capacity
        let mut disabled_cfg = cfg;
        disabled_cfg.enabled = false;
        let mut disabled_core = RampMeterGateCore::new(disabled_cfg).unwrap();
        disabled_core.observe_call("big", 50_000, Duration::ZERO);
        assert_eq!(
            disabled_core.check(true, 50_000, Duration::ZERO, Duration::ZERO),
            RampMeterDecision::Admit
        );
    }

    #[test]
    fn reopened_session_does_not_reuse_stale_queue_entry() {
        let cfg = test_config(100_000);
        let mut est = ExpectedDemandEstimator::new(&cfg).unwrap();

        est.observe_call("B", 1_000, Duration::from_secs(0));
        est.observe_call("A", 2_000, Duration::from_secs(1));
        est.observe_call("C", 3_000, Duration::from_secs(2));
        assert!(est.end_session("A", Duration::from_secs(2)));
        est.observe_call("A", 5_000, Duration::from_secs(9));

        let snap = est.snapshot(Duration::from_secs(12));
        assert_eq!(snap.open_sessions, 3);
        assert_eq!(snap.bins[0].session_count, 1);
        assert_eq!(snap.bins[0].longest_tokens_sum, 5_000);
        assert_eq!(snap.bins[1].session_count, 2);
        assert_eq!(snap.bins[1].longest_tokens_sum, 4_000);
        for bin in &snap.bins[2..] {
            assert_eq!(bin.session_count, 0);
            assert_eq!(bin.longest_tokens_sum, 0);
        }
        assert_eq!(est.sessions.get("A").unwrap().bin, 0);
        assert_eq!(est.sessions.get("B").unwrap().bin, 1);
        assert_eq!(est.sessions.get("C").unwrap().bin, 1);
    }

    #[test]
    fn queue_compaction_keeps_repeated_session_updates_bounded() {
        let cfg = test_config(100_000);
        let mut est = ExpectedDemandEstimator::new(&cfg).unwrap();
        est.observe_call("anchor-session", 500, Duration::ZERO);
        for i in 0..500u64 {
            est.observe_call("hot-session", 1_000 + i, Duration::from_millis(i + 1));
        }
        assert_eq!(est.open_sessions(), 2);
        assert!(est.queued_entries <= COMPACTION_MIN_SESSIONS * 4);
        let snap = est.snapshot(Duration::from_millis(501));
        assert_eq!(snap.open_sessions, 2);
        assert_eq!(snap.bins[0].session_count, 2);
        assert_eq!(snap.bins[0].longest_tokens_sum, 1_999);
    }

    #[tokio::test(start_paused = true)]
    async fn dispatch_gate_adapter_respects_read_only_check_and_lifecycle() {
        let mut cfg = test_config(10_000);
        cfg.return_probability_priors = [1.0; RAMP_METER_NUM_BINS];
        cfg.max_new_session_wait = Duration::from_secs(5);
        cfg.retry_interval = Duration::from_millis(500);

        let gate = RampMeterGate::new(cfg).unwrap();
        let wakes = Arc::new(AtomicUsize::new(0));
        let wakes_clone = Arc::clone(&wakes);
        gate.attach(DispatchRecheck::new(Arc::new(move || {
            wakes_clone.fetch_add(1, Ordering::Relaxed);
        })));

        let s_existing = SessionContext::new("sess-existing".to_string(), None, None, None);
        let s_new = SessionContext::new("sess-new".to_string(), None, None, None);

        // 1. Check on a fresh session under capacity returns Go and MUST NOT register the session.
        let now = Instant::now();
        let head_existing = DispatchHead::new(
            Some("req-1"),
            Some(&s_existing),
            9_000,
            None,
            "default",
            now,
        );
        assert_eq!(gate.check(&head_existing), DispatchDecision::go(None));
        assert!(!gate.is_known_session("sess-existing"));
        assert_eq!(gate.snapshot().open_sessions, 0);

        gate.dispatched(&head_existing, None);
        assert!(gate.is_known_session("sess-existing"));
        assert_eq!(gate.snapshot().open_sessions, 1);
        assert_eq!(wakes.load(Ordering::Relaxed), 1);

        // 3. New session pushing expected demand over capacity (9_000 + 2_000 > 10_000) is Held.
        let head_new = DispatchHead::new(Some("req-2"), Some(&s_new), 2_000, None, "default", now);
        assert_eq!(
            gate.check(&head_new),
            DispatchDecision::Hold {
                until: Some(now + Duration::from_millis(500)),
            }
        );
        // Still not registered after being checked/held.
        assert!(!gate.is_known_session("sess-new"));

        // 4. Existing session goes even when over capacity.
        let head_existing_turn2 = DispatchHead::new(
            Some("req-3"),
            Some(&s_existing),
            12_000,
            None,
            "default",
            now,
        );
        assert_eq!(gate.check(&head_existing_turn2), DispatchDecision::go(None));

        // 5. Sessionless request is never held even when over capacity.
        let head_sessionless = DispatchHead::new(Some("req-4"), None, 50_000, None, "default", now);
        assert_eq!(gate.check(&head_sessionless), DispatchDecision::go(None));

        // 6. Advance virtual clock past max_new_session_wait: held new session is now admitted.
        tokio::time::advance(Duration::from_secs(5)).await;
        assert_eq!(gate.check(&head_new), DispatchDecision::go(None));

        // 7. Ending an existing session lowers demand and wakes recheck.
        assert!(gate.end_session("sess-existing"));
        assert!(!gate.is_known_session("sess-existing"));
        assert_eq!(wakes.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn dispatch_gate_check_deadline_stays_in_future_after_lock_contention() {
        let mut cfg = test_config(10_000);
        cfg.return_probability_priors = [1.0; RAMP_METER_NUM_BINS];
        cfg.max_new_session_wait = Duration::from_secs(10);
        cfg.retry_interval = Duration::from_millis(20);

        let gate = Arc::new(RampMeterGate::new(cfg).unwrap());
        gate.observe_call("sess-existing", 9_000);

        let queued_at = Instant::now();
        let guard = gate.inner.lock();
        let started = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let started_clone = Arc::clone(&started);
        let gate_clone = Arc::clone(&gate);

        let handle = std::thread::spawn(move || {
            let s_new = SessionContext::new("sess-new".to_string(), None, None, None);
            let head_new = DispatchHead::new(
                Some("req-new"),
                Some(&s_new),
                2_000,
                None,
                "default",
                queued_at,
            );
            started_clone.store(true, Ordering::Release);
            gate_clone.check(&head_new)
        });

        while !started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(60));
        let unlock_at = Instant::now();
        drop(guard);

        let decision = handle.join().unwrap();
        match decision {
            DispatchDecision::Hold { until: Some(until) } => {
                assert!(
                    until > unlock_at,
                    "retry deadline {until:?} must remain after lock release {unlock_at:?}"
                );
                assert!(
                    until <= queued_at + Duration::from_secs(10),
                    "retry deadline must not exceed max_new_session_wait"
                );
            }
            other => panic!("expected Hold with future deadline, got {other:?}"),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn dispatch_gate_check_recomputes_or_admits_when_estimator_outlasts_retry_deadline() {
        let mut cfg = test_config(10_000);
        cfg.return_probability_priors = [1.0; RAMP_METER_NUM_BINS];
        cfg.max_new_session_wait = Duration::from_secs(5);
        cfg.retry_interval = Duration::from_millis(250);

        let t0 = Instant::now();
        let gate = RampMeterGate::with_epoch(cfg, t0).unwrap();
        gate.observe_call("sess-existing", 9_000);

        let s_new = SessionContext::new("sess-new".to_string(), None, None, None);
        let head_new = DispatchHead::new(Some("req-new"), Some(&s_new), 2_000, None, "default", t0);

        // Estimator work exceeds retry_interval (250ms) while wait budget remains.
        let mut samples = [t0, t0 + Duration::from_millis(400)].into_iter();
        assert_eq!(
            gate.check_with_clock(&head_new, || samples.next().unwrap()),
            DispatchDecision::Hold {
                until: Some(t0 + Duration::from_millis(650)),
            }
        );

        // Estimator work exceeds retry_interval with less than retry_interval remaining before max wait.
        let mut samples = [
            t0 + Duration::from_millis(4_500),
            t0 + Duration::from_millis(4_900),
        ]
        .into_iter();
        assert_eq!(
            gate.check_with_clock(&head_new, || samples.next().unwrap()),
            DispatchDecision::Hold {
                until: Some(t0 + Duration::from_secs(5)),
            }
        );

        // Estimator work crosses max_new_session_wait: admit immediately instead of dropping wake-up.
        let mut samples = [
            t0 + Duration::from_millis(4_800),
            t0 + Duration::from_millis(5_050),
        ]
        .into_iter();
        assert_eq!(
            gate.check_with_clock(&head_new, || samples.next().unwrap()),
            DispatchDecision::go(None)
        );
    }
}
