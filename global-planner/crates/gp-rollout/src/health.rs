// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pluggable canary health gates evaluated before advancing canary weights.
//!
//! Checks TTFT, TPOT, Goodrate, sample count, and error rate bounds (explicitly
//! excluding goodput/GPU).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use dynamo_global_common::{PolicyVersion, PoolKey, RolloutId, VirtualPoolId};
use gp_schema::LatencyPercentiles;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::RolloutError;

/// Context supplied to [`CanaryHealthGate::evaluate`] after a canary weight
/// step has converged across 100% of Global Router replicas.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CanaryStepContext {
    pub rollout_id: RolloutId,
    pub virtual_pool_id: VirtualPoolId,
    pub outgoing_pool: PoolKey,
    pub canary_pool: PoolKey,
    pub canary_weight: f64,
    pub step_index: usize,
    pub policy_version: PolicyVersion,
    /// Length of the observation window that ends at this evaluation: the
    /// bake for the first evaluation of a step, the recheck interval after a
    /// [`CanaryHealthDecision::Hold`]. Telemetry sources should measure both
    /// pools over this same window.
    #[serde(default)]
    pub observation_window_ms: u64,
    /// Either pool wants more replicas than it has been granted (known only
    /// with capacity-aware steps). Latency then reflects the shortage, not
    /// the version.
    #[serde(default)]
    pub model_short: bool,
    /// Time since the step's traffic was committed, or since its capacity
    /// was last regrown: roughly how long its new replicas have served.
    #[serde(default)]
    pub step_age_ms: u64,
}

/// Outcome of a canary health gate check.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum CanaryHealthDecision {
    Healthy,
    Unhealthy {
        reason: String,
        /// The replacement returns more errors than allowed. A
        /// capacity-neutral rollback then moves all traffic off it at once if
        /// the outgoing pool's ready replicas can carry it, instead of in
        /// step with the outgoing pool's regrowth.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        errors: bool,
    },
    /// Neither advance nor roll back: keep the current weight and evaluate
    /// again after a fresh window. Used when the evidence cannot tell the
    /// versions apart (both degraded together, telemetry missing or stale).
    Hold {
        reason: String,
        /// The window held too few requests to judge. The next evaluation
        /// widens the window from the step start (up to
        /// `HoldConfig::max_window_ms`) instead of starting a fresh one.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        more_samples: bool,
        /// Held only because the step is inside its cold-start grace. Such a
        /// hold restarts the hold clock, so `HoldConfig::timeout_ms` counts
        /// only holds after the grace.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        cold_start: bool,
    },
}

impl CanaryHealthDecision {
    pub fn is_healthy(&self) -> bool {
        matches!(self, Self::Healthy)
    }

    pub fn is_hold(&self) -> bool {
        matches!(self, Self::Hold { .. })
    }
}

/// Pluggable health gate queried after each canary weight step converges.
/// Returning [`CanaryHealthDecision::Unhealthy`] triggers an immediate rollback
/// to `canary weight = 0.0`. Returning [`CanaryHealthDecision::Hold`] keeps the
/// current weight and re-evaluates, bounded by `RolloutConfig::hold`.
#[async_trait]
pub trait CanaryHealthGate: Send + Sync {
    async fn evaluate(&self, ctx: &CanaryStepContext)
    -> Result<CanaryHealthDecision, RolloutError>;
}

/// Health gate that always passes (useful for dry-run rollouts and smoke tests).
#[derive(Clone, Copy, Debug, Default)]
pub struct AlwaysHealthyGate;

#[async_trait]
impl CanaryHealthGate for AlwaysHealthyGate {
    async fn evaluate(
        &self,
        _ctx: &CanaryStepContext,
    ) -> Result<CanaryHealthDecision, RolloutError> {
        Ok(CanaryHealthDecision::Healthy)
    }
}

/// Observed canary telemetry snapshot evaluated by [`ThresholdHealthGate`].
///
/// Tracks TTFT (P90/P95), TPOT (P90/P95), Goodrate, error rate, and sample
/// volume — explicitly excluding goodput/GPU.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CanaryTelemetry {
    pub sample_requests: u64,
    /// Fraction of requests meeting TTFT & TPOT SLA bounds (`0.0..=1.0`).
    pub goodrate: f64,
    /// Time-To-First-Token P90 and P95 in milliseconds.
    pub ttft: LatencyPercentiles,
    /// Time-Per-Output-Token P90 and P95 in milliseconds.
    pub tpot: LatencyPercentiles,
    /// Fraction of requests failing with transport/server errors (`0.0..=1.0`).
    #[serde(default)]
    pub error_rate: f64,
}

/// Bounds enforced by [`ThresholdHealthGate`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ThresholdHealthThresholds {
    /// Minimum observed requests before declaring a canary step healthy.
    #[serde(default)]
    pub min_sample_requests: u64,
    /// Minimum required Goodrate (`0.0..=1.0`).
    pub min_goodrate: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ttft_p90_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ttft_p95_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tpot_p90_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tpot_p95_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_error_rate: Option<f64>,
}

impl ThresholdHealthThresholds {
    /// Validates that every configured threshold is finite and in range.
    pub fn validate(&self) -> Result<(), RolloutError> {
        if !self.min_goodrate.is_finite() || !(0.0..=1.0).contains(&self.min_goodrate) {
            return Err(RolloutError::InvalidConfig {
                reason: "min_goodrate must be finite and within [0.0, 1.0]".to_string(),
            });
        }
        for (name, opt) in [
            ("max_ttft_p90_ms", self.max_ttft_p90_ms),
            ("max_ttft_p95_ms", self.max_ttft_p95_ms),
            ("max_tpot_p90_ms", self.max_tpot_p90_ms),
            ("max_tpot_p95_ms", self.max_tpot_p95_ms),
        ] {
            if let Some(v) = opt
                && (!v.is_finite() || v <= 0.0)
            {
                return Err(RolloutError::InvalidConfig {
                    reason: format!("{name} must be finite and > 0.0"),
                });
            }
        }
        if let Some(rate) = self.max_error_rate
            && (!rate.is_finite() || !(0.0..=1.0).contains(&rate))
        {
            return Err(RolloutError::InvalidConfig {
                reason: "max_error_rate must be finite and within [0.0, 1.0]".to_string(),
            });
        }
        Ok(())
    }

    /// Evaluates one [`CanaryTelemetry`] observation against these bounds.
    pub fn check(&self, telemetry: &CanaryTelemetry) -> CanaryHealthDecision {
        let mut violations = Vec::new();

        if telemetry.sample_requests < self.min_sample_requests {
            violations.push(format!(
                "sample_requests {} < min_sample_requests {}",
                telemetry.sample_requests, self.min_sample_requests
            ));
        }
        if !telemetry.goodrate.is_finite() || telemetry.goodrate < self.min_goodrate {
            violations.push(format!(
                "goodrate {:.4} < min_goodrate {:.4}",
                telemetry.goodrate, self.min_goodrate
            ));
        }
        if let Some(limit) = self.max_ttft_p90_ms
            && (!telemetry.ttft.p90_ms.is_finite() || telemetry.ttft.p90_ms > limit)
        {
            violations.push(format!(
                "ttft_p90_ms {:.2} > max_ttft_p90_ms {:.2}",
                telemetry.ttft.p90_ms, limit
            ));
        }
        if let Some(limit) = self.max_ttft_p95_ms
            && (!telemetry.ttft.p95_ms.is_finite() || telemetry.ttft.p95_ms > limit)
        {
            violations.push(format!(
                "ttft_p95_ms {:.2} > max_ttft_p95_ms {:.2}",
                telemetry.ttft.p95_ms, limit
            ));
        }
        if let Some(limit) = self.max_tpot_p90_ms
            && (!telemetry.tpot.p90_ms.is_finite() || telemetry.tpot.p90_ms > limit)
        {
            violations.push(format!(
                "tpot_p90_ms {:.2} > max_tpot_p90_ms {:.2}",
                telemetry.tpot.p90_ms, limit
            ));
        }
        if let Some(limit) = self.max_tpot_p95_ms
            && (!telemetry.tpot.p95_ms.is_finite() || telemetry.tpot.p95_ms > limit)
        {
            violations.push(format!(
                "tpot_p95_ms {:.2} > max_tpot_p95_ms {:.2}",
                telemetry.tpot.p95_ms, limit
            ));
        }
        let errors = self
            .max_error_rate
            .is_some_and(|limit| !telemetry.error_rate.is_finite() || telemetry.error_rate > limit);
        if let Some(limit) = self.max_error_rate
            && errors
        {
            violations.push(format!(
                "error_rate {:.4} > max_error_rate {:.4}",
                telemetry.error_rate, limit
            ));
        }

        if violations.is_empty() {
            CanaryHealthDecision::Healthy
        } else {
            CanaryHealthDecision::Unhealthy {
                reason: violations.join("; "),
                errors,
            }
        }
    }
}

/// Source of live or simulated [`CanaryTelemetry`] snapshots for [`ThresholdHealthGate`].
#[async_trait]
pub trait CanaryTelemetrySource: Send + Sync {
    async fn fetch_telemetry(
        &self,
        ctx: &CanaryStepContext,
    ) -> Result<CanaryTelemetry, RolloutError>;

    /// Telemetry of one pool (the canary or the outgoing baseline) over the
    /// window that ends now and lasts `ctx.observation_window_ms`. Both pools
    /// must be measured over the same window so that load affects them alike.
    ///
    /// Return `Ok(None)` when fresh data does not cover the window (missing,
    /// stale or reset metrics). The default reports nothing, so a comparative
    /// gate holds with a source that only implements
    /// [`fetch_telemetry`](Self::fetch_telemetry).
    async fn fetch_pool_window(
        &self,
        _ctx: &CanaryStepContext,
        _pool: &PoolKey,
    ) -> Result<Option<PoolWindowTelemetry>, RolloutError> {
        Ok(None)
    }
}

/// One pool's telemetry over one observation window, for gates that compare
/// the canary against the outgoing pool.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PoolWindowTelemetry {
    pub telemetry: CanaryTelemetry,
    /// Queued requests per ready replica, averaged over the window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queued_per_replica: Option<f64>,
}

/// Telemetry source that returns a pre-programmed sequence of snapshots across
/// successive canary steps (replaying the final snapshot if polled again).
#[derive(Clone, Debug)]
pub struct SequenceTelemetrySource {
    snapshots: Arc<Mutex<VecDeque<CanaryTelemetry>>>,
    last: Arc<Mutex<Option<CanaryTelemetry>>>,
}

impl SequenceTelemetrySource {
    pub fn new(snapshots: impl IntoIterator<Item = CanaryTelemetry>) -> Self {
        Self {
            snapshots: Arc::new(Mutex::new(snapshots.into_iter().collect())),
            last: Arc::new(Mutex::new(None)),
        }
    }
}

#[async_trait]
impl CanaryTelemetrySource for SequenceTelemetrySource {
    async fn fetch_telemetry(
        &self,
        _ctx: &CanaryStepContext,
    ) -> Result<CanaryTelemetry, RolloutError> {
        let mut queue = self.snapshots.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(next) = queue.pop_front() {
            *self.last.lock().unwrap_or_else(|e| e.into_inner()) = Some(next.clone());
            return Ok(next);
        }
        self.last
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| RolloutError::HealthGateError {
                reason: "telemetry source has no snapshots configured".to_string(),
            })
    }
}

/// Health gate verifying canary TTFT, TPOT, Goodrate, sample count, and error
/// rate against [`ThresholdHealthThresholds`].
pub struct ThresholdHealthGate<S> {
    thresholds: ThresholdHealthThresholds,
    source: S,
}

impl<S: CanaryTelemetrySource> ThresholdHealthGate<S> {
    pub fn new(thresholds: ThresholdHealthThresholds, source: S) -> Result<Self, RolloutError> {
        thresholds.validate()?;
        Ok(Self { thresholds, source })
    }

    pub fn thresholds(&self) -> &ThresholdHealthThresholds {
        &self.thresholds
    }
}

#[async_trait]
impl<S: CanaryTelemetrySource> CanaryHealthGate for ThresholdHealthGate<S> {
    async fn evaluate(
        &self,
        ctx: &CanaryStepContext,
    ) -> Result<CanaryHealthDecision, RolloutError> {
        let telemetry = self.source.fetch_telemetry(ctx).await?;
        Ok(self.thresholds.check(&telemetry))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_thresholds() -> ThresholdHealthThresholds {
        ThresholdHealthThresholds {
            min_sample_requests: 50,
            min_goodrate: 0.95,
            max_ttft_p90_ms: Some(200.0),
            max_ttft_p95_ms: Some(300.0),
            max_tpot_p90_ms: Some(30.0),
            max_tpot_p95_ms: Some(45.0),
            max_error_rate: Some(0.01),
        }
    }

    fn good_telemetry() -> CanaryTelemetry {
        CanaryTelemetry {
            sample_requests: 200,
            goodrate: 0.98,
            ttft: LatencyPercentiles {
                p90_ms: 110.0,
                p95_ms: 160.0,
            },
            tpot: LatencyPercentiles {
                p90_ms: 15.0,
                p95_ms: 22.0,
            },
            error_rate: 0.002,
        }
    }

    #[test]
    fn thresholds_validate_rejects_invalid_bounds() {
        let mut t = base_thresholds();
        t.min_goodrate = 1.2;
        assert!(matches!(
            t.validate(),
            Err(RolloutError::InvalidConfig { .. })
        ));

        let mut t = base_thresholds();
        t.max_ttft_p95_ms = Some(0.0);
        assert!(matches!(
            t.validate(),
            Err(RolloutError::InvalidConfig { .. })
        ));

        let mut t = base_thresholds();
        t.max_error_rate = Some(-0.1);
        assert!(matches!(
            t.validate(),
            Err(RolloutError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn thresholds_check_detects_ttft_tpot_goodrate_sample_and_error_breaches() {
        let t = base_thresholds();
        assert_eq!(t.check(&good_telemetry()), CanaryHealthDecision::Healthy);

        let bad = CanaryTelemetry {
            sample_requests: 10,
            goodrate: 0.80,
            ttft: LatencyPercentiles {
                p90_ms: 250.0,
                p95_ms: 400.0,
            },
            tpot: LatencyPercentiles {
                p90_ms: 40.0,
                p95_ms: 60.0,
            },
            error_rate: 0.05,
        };
        match t.check(&bad) {
            CanaryHealthDecision::Unhealthy { reason, errors } => {
                assert!(errors);
                assert!(reason.contains("sample_requests"));
                assert!(reason.contains("goodrate"));
                assert!(reason.contains("ttft_p90_ms"));
                assert!(reason.contains("ttft_p95_ms"));
                assert!(reason.contains("tpot_p90_ms"));
                assert!(reason.contains("tpot_p95_ms"));
                assert!(reason.contains("error_rate"));
            }
            other => panic!("expected unhealthy, got {other:?}"),
        }
    }
}
