// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Comparative canary health gate: judges the canary pool against the
//! outgoing pool over the same observation window.
//!
//! An absolute threshold cannot tell a bad version from a demand spike that
//! slows every version. Comparing the two pools under the same load can:
//!
//! - An error rate above the outgoing pool's by more than a margin rolls back.
//! - A latency or queueing regression against the outgoing pool counts only
//!   when the canary is at or above a fraction of its SLO, so a canary that is
//!   slower while it warms its cache, but well inside its targets, passes.
//!   A counted regression rolls back, or holds while the model is short of
//!   GPUs (a shortage explains latency, not errors) or while the step is
//!   inside its optional cold-start grace.
//! - Both pools degraded together holds.
//! - Missing or stale telemetry, or too few requests, holds.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use dynamo_global_common::PoolKey;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::RolloutError;
use crate::health::{
    CanaryHealthDecision, CanaryHealthGate, CanaryStepContext, CanaryTelemetry,
    CanaryTelemetrySource, PoolWindowTelemetry,
};

/// Tolerances for [`ComparativeHealthGate`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ComparativeHealthPolicy {
    /// Requests each pool needs in the window before it can be judged.
    pub min_sample_requests: u64,
    /// Canary error rate may exceed the outgoing pool's by this much.
    pub error_rate_margin: f64,
    /// Error rate above which a pool counts as degraded.
    pub max_error_rate: f64,
    /// Canary error rate that rolls back when the outgoing pool has too few
    /// requests to compare against.
    pub fatal_error_rate: f64,
    /// A latency regression is `canary > outgoing * latency_ratio + slack`.
    pub latency_ratio: f64,
    pub ttft_slack_ms: f64,
    pub tpot_slack_ms: f64,
    /// A queueing regression is `canary > outgoing * queue_ratio + queue_slack`
    /// (queued requests per ready replica).
    pub queue_ratio: f64,
    pub queue_slack: f64,
    /// P95 time to first token target. Without any SLO, latency and queueing
    /// never roll back; errors still do.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_p95_slo_ms: Option<f64>,
    /// P95 time per output token target.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tpot_p95_slo_ms: Option<f64>,
    /// Latency and queueing regressions count only when the canary's P95 TTFT
    /// or TPOT is at or above this fraction of its SLO.
    pub latency_slo_fraction: f64,
    /// For this long after a step's traffic is committed, a latency or
    /// queueing regression holds the step instead of rolling it back: new
    /// replicas start with empty caches and stay slow until they warm. Error
    /// regressions still roll back. 0 turns the grace off.
    pub cold_start_grace_ms: u64,
}

impl Default for ComparativeHealthPolicy {
    fn default() -> Self {
        Self {
            min_sample_requests: 50,
            error_rate_margin: 0.02,
            max_error_rate: 0.05,
            fatal_error_rate: 0.25,
            latency_ratio: 1.25,
            ttft_slack_ms: 50.0,
            tpot_slack_ms: 5.0,
            queue_ratio: 1.5,
            queue_slack: 1.0,
            ttft_p95_slo_ms: None,
            tpot_p95_slo_ms: None,
            latency_slo_fraction: 0.8,
            cold_start_grace_ms: 0,
        }
    }
}

impl ComparativeHealthPolicy {
    pub fn validate(&self) -> Result<(), RolloutError> {
        let invalid = |reason: &str| {
            Err(RolloutError::InvalidConfig {
                reason: reason.to_string(),
            })
        };
        for (name, rate) in [
            ("error_rate_margin", self.error_rate_margin),
            ("max_error_rate", self.max_error_rate),
            ("fatal_error_rate", self.fatal_error_rate),
        ] {
            if !rate.is_finite() || !(0.0..=1.0).contains(&rate) {
                return invalid(&format!("{name} must be finite and within [0.0, 1.0]"));
            }
        }
        for (name, ratio) in [
            ("latency_ratio", self.latency_ratio),
            ("queue_ratio", self.queue_ratio),
        ] {
            if !ratio.is_finite() || ratio < 1.0 {
                return invalid(&format!("{name} must be finite and >= 1.0"));
            }
        }
        for (name, slack) in [
            ("ttft_slack_ms", self.ttft_slack_ms),
            ("tpot_slack_ms", self.tpot_slack_ms),
            ("queue_slack", self.queue_slack),
        ] {
            if !slack.is_finite() || slack < 0.0 {
                return invalid(&format!("{name} must be finite and >= 0.0"));
            }
        }
        for (name, slo) in [
            ("ttft_p95_slo_ms", self.ttft_p95_slo_ms),
            ("tpot_p95_slo_ms", self.tpot_p95_slo_ms),
        ] {
            if let Some(v) = slo
                && (!v.is_finite() || v <= 0.0)
            {
                return invalid(&format!("{name} must be finite and > 0.0"));
            }
        }
        if !self.latency_slo_fraction.is_finite()
            || self.latency_slo_fraction <= 0.0
            || self.latency_slo_fraction > 1.0
        {
            return invalid("latency_slo_fraction must be within (0.0, 1.0]");
        }
        Ok(())
    }

    /// Judges the canary against the outgoing pool over one window, as if
    /// any cold-start grace had passed.
    ///
    /// `model_short` is true while either pool wants more replicas than it
    /// has been granted; it turns a latency regression into a hold.
    pub fn compare(
        &self,
        canary: Option<&PoolWindowTelemetry>,
        outgoing: Option<&PoolWindowTelemetry>,
        model_short: bool,
    ) -> CanaryHealthDecision {
        self.compare_step(canary, outgoing, model_short, u64::MAX)
    }

    /// [`Self::compare`] for a step whose traffic was committed
    /// `step_age_ms` ago.
    pub fn compare_step(
        &self,
        canary: Option<&PoolWindowTelemetry>,
        outgoing: Option<&PoolWindowTelemetry>,
        model_short: bool,
        step_age_ms: u64,
    ) -> CanaryHealthDecision {
        let (Some(new), Some(old)) = (canary, outgoing) else {
            return hold("telemetry missing or stale");
        };
        if !well_formed(new) || !well_formed(old) {
            return hold("telemetry not finite");
        }
        let (n, o) = (&new.telemetry, &old.telemetry);
        if n.sample_requests < self.min_sample_requests {
            return CanaryHealthDecision::Hold {
                reason: format!(
                    "too few canary requests ({} < {})",
                    n.sample_requests, self.min_sample_requests
                ),
                more_samples: true,
                cold_start: false,
            };
        }
        if o.sample_requests < self.min_sample_requests {
            // No control traffic to compare to: only absolute guards apply.
            if n.error_rate >= self.fatal_error_rate {
                return erroring(format!(
                    "error rate {:.3} with no outgoing traffic to compare",
                    n.error_rate
                ));
            }
            if self.degraded(n) {
                return hold("canary degraded with no outgoing traffic to compare");
            }
            return CanaryHealthDecision::Healthy;
        }

        if n.error_rate > o.error_rate + self.error_rate_margin {
            return erroring(format!(
                "error rate {:.3} vs {:.3} on the outgoing pool",
                n.error_rate, o.error_rate
            ));
        }

        let mut regressions = Vec::new();
        if worse(
            n.ttft.p95_ms,
            o.ttft.p95_ms,
            self.latency_ratio,
            self.ttft_slack_ms,
        ) {
            regressions.push(format!(
                "ttft p95 {:.0}ms vs {:.0}ms",
                n.ttft.p95_ms, o.ttft.p95_ms
            ));
        }
        if worse(
            n.tpot.p95_ms,
            o.tpot.p95_ms,
            self.latency_ratio,
            self.tpot_slack_ms,
        ) {
            regressions.push(format!(
                "tpot p95 {:.1}ms vs {:.1}ms",
                n.tpot.p95_ms, o.tpot.p95_ms
            ));
        }
        if let (Some(nq), Some(oq)) = (new.queued_per_replica, old.queued_per_replica)
            && worse(nq, oq, self.queue_ratio, self.queue_slack)
        {
            regressions.push(format!("queue {nq:.1} vs {oq:.1} per replica"));
        }
        let detail = regressions.join("; ");
        if !regressions.is_empty() && self.near_slo(n) {
            if model_short {
                return hold(&format!("model short of GPUs; not judging {detail}"));
            }
            if step_age_ms < self.cold_start_grace_ms {
                return CanaryHealthDecision::Hold {
                    reason: format!(
                        "cold-start grace ({}s of {}s); not judging {detail}",
                        step_age_ms / 1000,
                        self.cold_start_grace_ms / 1000
                    ),
                    more_samples: false,
                    cold_start: true,
                };
            }
            return unhealthy(detail);
        }
        if self.degraded(n) && self.degraded(o) {
            return hold("both versions degraded together");
        }
        CanaryHealthDecision::Healthy
    }

    fn degraded(&self, t: &CanaryTelemetry) -> bool {
        t.error_rate > self.max_error_rate
            || self.ttft_p95_slo_ms.is_some_and(|slo| t.ttft.p95_ms > slo)
            || self.tpot_p95_slo_ms.is_some_and(|slo| t.tpot.p95_ms > slo)
    }

    fn near_slo(&self, t: &CanaryTelemetry) -> bool {
        let f = self.latency_slo_fraction;
        self.ttft_p95_slo_ms
            .is_some_and(|slo| t.ttft.p95_ms >= f * slo)
            || self
                .tpot_p95_slo_ms
                .is_some_and(|slo| t.tpot.p95_ms >= f * slo)
    }
}

fn well_formed(w: &PoolWindowTelemetry) -> bool {
    let t = &w.telemetry;
    t.error_rate.is_finite()
        && t.ttft.p95_ms.is_finite()
        && t.tpot.p95_ms.is_finite()
        && w.queued_per_replica.is_none_or(f64::is_finite)
}

fn worse(new: f64, old: f64, ratio: f64, slack: f64) -> bool {
    new > old * ratio + slack
}

fn hold(reason: &str) -> CanaryHealthDecision {
    CanaryHealthDecision::Hold {
        reason: reason.to_string(),
        more_samples: false,
        cold_start: false,
    }
}

fn unhealthy(reason: String) -> CanaryHealthDecision {
    CanaryHealthDecision::Unhealthy {
        reason,
        errors: false,
    }
}

fn erroring(reason: String) -> CanaryHealthDecision {
    CanaryHealthDecision::Unhealthy {
        reason,
        errors: true,
    }
}

/// Health gate comparing the canary pool against the outgoing pool over the
/// same window, using [`CanaryTelemetrySource::fetch_pool_window`].
///
/// Telemetry errors hold the step rather than failing the rollout: missing
/// evidence never advances or rolls back a step.
pub struct ComparativeHealthGate<S> {
    policy: ComparativeHealthPolicy,
    source: S,
}

impl<S: CanaryTelemetrySource> ComparativeHealthGate<S> {
    pub fn new(policy: ComparativeHealthPolicy, source: S) -> Result<Self, RolloutError> {
        policy.validate()?;
        Ok(Self { policy, source })
    }

    pub fn policy(&self) -> &ComparativeHealthPolicy {
        &self.policy
    }
}

#[async_trait]
impl<S: CanaryTelemetrySource> CanaryHealthGate for ComparativeHealthGate<S> {
    async fn evaluate(
        &self,
        ctx: &CanaryStepContext,
    ) -> Result<CanaryHealthDecision, RolloutError> {
        let canary = self.source.fetch_pool_window(ctx, &ctx.canary_pool).await;
        let outgoing = self.source.fetch_pool_window(ctx, &ctx.outgoing_pool).await;
        let (canary, outgoing) = match (canary, outgoing) {
            (Ok(c), Ok(o)) => (c, o),
            (Err(err), _) | (_, Err(err)) => {
                return Ok(hold(&format!("telemetry unavailable: {err}")));
            }
        };
        Ok(self.policy.compare_step(
            canary.as_ref(),
            outgoing.as_ref(),
            ctx.model_short,
            ctx.step_age_ms,
        ))
    }
}

/// Telemetry source returning a scripted sequence of per-pool windows
/// (replaying the last entry once a pool's script is exhausted). `None`
/// entries model missing or stale telemetry.
#[derive(Clone, Debug, Default)]
pub struct ScriptedPoolTelemetrySource {
    windows: Arc<Mutex<BTreeMap<PoolKey, VecDeque<Option<PoolWindowTelemetry>>>>>,
    last: Arc<Mutex<BTreeMap<PoolKey, Option<PoolWindowTelemetry>>>>,
}

impl ScriptedPoolTelemetrySource {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends windows returned for `pool` by successive calls.
    pub fn push(
        &self,
        pool: PoolKey,
        windows: impl IntoIterator<Item = Option<PoolWindowTelemetry>>,
    ) {
        let mut guard = self.windows.lock().unwrap_or_else(|e| e.into_inner());
        guard.entry(pool).or_default().extend(windows);
    }
}

#[async_trait]
impl CanaryTelemetrySource for ScriptedPoolTelemetrySource {
    async fn fetch_telemetry(
        &self,
        ctx: &CanaryStepContext,
    ) -> Result<CanaryTelemetry, RolloutError> {
        self.fetch_pool_window(ctx, &ctx.canary_pool)
            .await?
            .map(|w| w.telemetry)
            .ok_or_else(|| RolloutError::HealthGateError {
                reason: "no canary telemetry scripted".to_string(),
            })
    }

    async fn fetch_pool_window(
        &self,
        _ctx: &CanaryStepContext,
        pool: &PoolKey,
    ) -> Result<Option<PoolWindowTelemetry>, RolloutError> {
        let next = self
            .windows
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(pool)
            .and_then(VecDeque::pop_front);
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        match next {
            Some(window) => {
                last.insert(pool.clone(), window.clone());
                Ok(window)
            }
            None => Ok(last.get(pool).cloned().flatten()),
        }
    }
}

#[cfg(test)]
mod tests {
    use dynamo_global_common::{PolicyVersion, RolloutId, VirtualPoolId};
    use gp_schema::LatencyPercentiles;

    use super::*;

    fn window(requests: u64, error_rate: f64, ttft_p95: f64, tpot_p95: f64) -> PoolWindowTelemetry {
        PoolWindowTelemetry {
            telemetry: CanaryTelemetry {
                sample_requests: requests,
                goodrate: 1.0,
                ttft: LatencyPercentiles {
                    p90_ms: ttft_p95,
                    p95_ms: ttft_p95,
                },
                tpot: LatencyPercentiles {
                    p90_ms: tpot_p95,
                    p95_ms: tpot_p95,
                },
                error_rate,
            },
            queued_per_replica: None,
        }
    }

    fn policy() -> ComparativeHealthPolicy {
        ComparativeHealthPolicy {
            ttft_p95_slo_ms: Some(2_000.0),
            tpot_p95_slo_ms: Some(50.0),
            ..ComparativeHealthPolicy::default()
        }
    }

    fn is_unhealthy(d: &CanaryHealthDecision) -> bool {
        matches!(d, CanaryHealthDecision::Unhealthy { .. })
    }

    #[test]
    fn matching_versions_pass() {
        let w = window(500, 0.001, 300.0, 20.0);
        assert_eq!(
            policy().compare(Some(&w), Some(&w), false),
            CanaryHealthDecision::Healthy
        );
    }

    #[test]
    fn error_regression_beyond_margin_rolls_back_even_when_short() {
        let old = window(500, 0.01, 300.0, 20.0);
        let bad = window(500, 0.40, 300.0, 20.0);
        assert!(matches!(
            policy().compare(Some(&bad), Some(&old), false),
            CanaryHealthDecision::Unhealthy { errors: true, .. }
        ));
        assert!(is_unhealthy(&policy().compare(
            Some(&bad),
            Some(&old),
            true
        )));
        // Within the margin: not a regression.
        let close = window(500, 0.025, 300.0, 20.0);
        assert!(
            policy()
                .compare(Some(&close), Some(&old), false)
                .is_healthy()
        );
    }

    /// A demand spike pushes both versions over their SLO. An absolute gate
    /// rolls the good version back; the comparative gate holds.
    #[test]
    fn spike_degrading_both_versions_holds() {
        let old = window(500, 0.06, 4_000.0, 60.0);
        let new = window(500, 0.06, 4_200.0, 62.0);
        let decision = policy().compare(Some(&new), Some(&old), false);
        assert_eq!(
            decision,
            CanaryHealthDecision::Hold {
                reason: "both versions degraded together".to_string(),
                more_samples: false,
                cold_start: false,
            }
        );
    }

    /// Fix 3: a canary slower than the outgoing pool but well inside its SLO
    /// (for example, while it warms its cache) is not a regression.
    #[test]
    fn latency_regression_counts_only_near_the_slo() {
        let old = window(500, 0.0, 200.0, 10.0);
        let cold = window(500, 0.0, 900.0, 10.0); // 4.5x slower, < 80% of 2,000 ms
        assert!(
            policy()
                .compare(Some(&cold), Some(&old), false)
                .is_healthy()
        );

        let slow = window(500, 0.0, 1_700.0, 10.0); // >= 80% of SLO
        assert!(is_unhealthy(&policy().compare(
            Some(&slow),
            Some(&old),
            false
        )));

        // Without any SLO, latency never rolls back.
        let no_slo = ComparativeHealthPolicy::default();
        assert!(no_slo.compare(Some(&slow), Some(&old), false).is_healthy());
    }

    #[test]
    fn latency_regression_holds_while_the_model_is_short() {
        let old = window(500, 0.0, 200.0, 10.0);
        let slow = window(500, 0.0, 1_700.0, 10.0);
        assert!(policy().compare(Some(&slow), Some(&old), true).is_hold());
    }

    #[test]
    fn cold_start_grace_holds_latency_but_not_errors() {
        let graced = ComparativeHealthPolicy {
            cold_start_grace_ms: 600_000,
            ..policy()
        };
        let mut old = window(500, 0.0, 200.0, 10.0);
        old.queued_per_replica = Some(1.5);
        let mut cold = window(500, 0.0, 1_700.0, 10.0);
        cold.queued_per_replica = Some(20.0);
        match graced.compare_step(Some(&cold), Some(&old), false, 60_000) {
            CanaryHealthDecision::Hold {
                reason, cold_start, ..
            } => {
                assert!(cold_start);
                assert!(
                    reason.contains("ttft") && reason.contains("queue"),
                    "{reason}"
                );
            }
            other => panic!("expected a cold-start hold, got {other:?}"),
        }

        let failing = window(500, 0.40, 1_700.0, 10.0);
        assert!(is_unhealthy(&graced.compare_step(
            Some(&failing),
            Some(&old),
            false,
            60_000
        )));

        // After the grace, and without one, the regression rolls back.
        assert!(is_unhealthy(&graced.compare_step(
            Some(&cold),
            Some(&old),
            false,
            600_000
        )));
        assert!(is_unhealthy(&policy().compare_step(
            Some(&cold),
            Some(&old),
            false,
            0
        )));
    }

    #[test]
    fn queue_regression_counts_near_the_slo() {
        let mut old = window(500, 0.0, 1_000.0, 10.0);
        old.queued_per_replica = Some(1.0);
        let mut new = window(500, 0.0, 1_700.0, 10.0);
        new.queued_per_replica = Some(6.0);
        // TTFT 1,700 <= 1,000 * 1.25 + 50 is not a latency regression; the
        // queue is, and the canary is near its SLO.
        let decision = policy().compare(Some(&new), Some(&old), false);
        match decision {
            CanaryHealthDecision::Unhealthy { reason, errors } => {
                assert!(reason.contains("queue") && !errors)
            }
            other => panic!("expected unhealthy, got {other:?}"),
        }
    }

    #[test]
    fn missing_stale_or_thin_telemetry_holds() {
        let w = window(500, 0.0, 200.0, 10.0);
        assert!(policy().compare(None, Some(&w), false).is_hold());
        assert!(policy().compare(Some(&w), None, false).is_hold());
        let thin = window(10, 0.5, 200.0, 10.0);
        assert!(policy().compare(Some(&thin), Some(&w), false).is_hold());
        let nan = window(500, f64::NAN, 200.0, 10.0);
        assert!(policy().compare(Some(&nan), Some(&w), false).is_hold());
    }

    #[test]
    fn no_outgoing_traffic_applies_absolute_guards_only() {
        let idle = window(0, 0.0, 0.0, 0.0);
        let fatal = window(500, 0.30, 200.0, 10.0);
        assert!(is_unhealthy(&policy().compare(
            Some(&fatal),
            Some(&idle),
            false
        )));
        let degraded = window(500, 0.10, 200.0, 10.0);
        assert!(
            policy()
                .compare(Some(&degraded), Some(&idle), false)
                .is_hold()
        );
        let fine = window(500, 0.0, 200.0, 10.0);
        assert!(
            policy()
                .compare(Some(&fine), Some(&idle), false)
                .is_healthy()
        );
    }

    #[test]
    fn policy_validation_rejects_bad_values() {
        for bad in [
            ComparativeHealthPolicy {
                latency_ratio: 0.9,
                ..policy()
            },
            ComparativeHealthPolicy {
                error_rate_margin: 1.5,
                ..policy()
            },
            ComparativeHealthPolicy {
                ttft_p95_slo_ms: Some(0.0),
                ..policy()
            },
            ComparativeHealthPolicy {
                latency_slo_fraction: 0.0,
                ..policy()
            },
        ] {
            assert!(bad.validate().is_err());
        }
        assert!(policy().validate().is_ok());
    }

    fn ctx(canary: &PoolKey, outgoing: &PoolKey) -> CanaryStepContext {
        CanaryStepContext {
            rollout_id: RolloutId::new("r1").unwrap(),
            virtual_pool_id: VirtualPoolId::new("vp").unwrap(),
            outgoing_pool: outgoing.clone(),
            canary_pool: canary.clone(),
            canary_weight: 0.1,
            step_index: 0,
            policy_version: PolicyVersion(1),
            observation_window_ms: 60_000,
            model_short: false,
            step_age_ms: 0,
        }
    }

    #[tokio::test]
    async fn gate_reads_both_pools_and_holds_on_a_missing_baseline() {
        let v1 = PoolKey::new("cluster-1", "ns", "v1").unwrap();
        let v2 = PoolKey::new("cluster-1", "ns", "v2").unwrap();
        let source = ScriptedPoolTelemetrySource::new();
        let w = window(500, 0.0, 200.0, 10.0);
        source.push(v2.clone(), [Some(w.clone()), Some(w.clone())]);
        source.push(v1.clone(), [None, Some(w)]);
        let gate = ComparativeHealthGate::new(policy(), source).unwrap();
        assert!(gate.evaluate(&ctx(&v2, &v1)).await.unwrap().is_hold());
        assert!(gate.evaluate(&ctx(&v2, &v1)).await.unwrap().is_healthy());
    }
}
