// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Global and per-SLA-tier evaluation scorecards.
//!
//! Tracks Throughput, Goodrate, TTFT (P90, P95), and TPOT (P90, P95).
//! Explicitly excludes goodput/GPU.

use std::collections::BTreeMap;

use dynamo_global_common::VirtualPoolId;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::SchemaValidationError;

/// Tail latency percentiles (P90 and P95 in milliseconds).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LatencyPercentiles {
    /// 90th-percentile latency in milliseconds.
    pub p90_ms: f64,
    /// 95th-percentile latency in milliseconds.
    pub p95_ms: f64,
}

impl LatencyPercentiles {
    pub fn validate(&self, field: &'static str) -> Result<(), SchemaValidationError> {
        if !self.p90_ms.is_finite() || self.p90_ms < 0.0 {
            return Err(SchemaValidationError::InvalidScorecard {
                field,
                reason: "p90_ms must be finite and >= 0.0",
            });
        }
        if !self.p95_ms.is_finite() || self.p95_ms < 0.0 {
            return Err(SchemaValidationError::InvalidScorecard {
                field,
                reason: "p95_ms must be finite and >= 0.0",
            });
        }
        if self.p90_ms > self.p95_ms {
            return Err(SchemaValidationError::InvalidScorecard {
                field,
                reason: "p90_ms must be <= p95_ms",
            });
        }
        Ok(())
    }
}

/// Fleet or per-tier throughput metrics (explicitly excluding goodput/GPU).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ThroughputMetrics {
    /// Completed requests per second.
    pub requests_per_sec: f64,
    /// Generated output tokens per second.
    pub output_tokens_per_sec: f64,
    /// Total processed tokens (input + output) per second.
    pub total_tokens_per_sec: f64,
}

impl ThroughputMetrics {
    pub fn validate(&self) -> Result<(), SchemaValidationError> {
        for (field, value) in [
            ("requests_per_sec", self.requests_per_sec),
            ("output_tokens_per_sec", self.output_tokens_per_sec),
            ("total_tokens_per_sec", self.total_tokens_per_sec),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(SchemaValidationError::InvalidScorecard {
                    field,
                    reason: "must be finite and >= 0.0",
                });
            }
        }
        Ok(())
    }
}

/// Evaluation metrics for one SLA tier.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TierScorecard {
    /// SLA tier name (e.g., `"realtime"`, `"interactive"`, `"batch"`).
    pub tier: String,
    /// Total requests evaluated in this tier.
    pub total_requests: u64,
    /// Requests in this tier that met both TTFT and TPOT SLA thresholds.
    pub good_requests: u64,
    /// Fraction of requests meeting TTFT & TPOT SLA targets (`0.0..=1.0`).
    pub goodrate: f64,
    /// Achieved throughput for this tier.
    pub throughput: ThroughputMetrics,
    /// Time-To-First-Token P90 and P95 in milliseconds.
    pub ttft: LatencyPercentiles,
    /// Time-Per-Output-Token P90 and P95 in milliseconds.
    pub tpot: LatencyPercentiles,
    /// Whether `goodrate` met the tier's configured `target_goodrate`.
    pub meets_sla_target: bool,
}

impl TierScorecard {
    pub fn validate(&self) -> Result<(), SchemaValidationError> {
        if self.tier.is_empty()
            || self.tier.trim() != self.tier
            || self.tier.chars().any(char::is_control)
        {
            return Err(SchemaValidationError::InvalidScorecard {
                field: "tier",
                reason: "must be non-empty without surrounding whitespace or control characters",
            });
        }
        if self.good_requests > self.total_requests {
            return Err(SchemaValidationError::InvalidScorecard {
                field: "good_requests",
                reason: "cannot exceed total_requests",
            });
        }
        if !self.goodrate.is_finite() || !(0.0..=1.0).contains(&self.goodrate) {
            return Err(SchemaValidationError::InvalidScorecard {
                field: "goodrate",
                reason: "must be finite and within [0.0, 1.0]",
            });
        }
        self.throughput.validate()?;
        self.ttft.validate("ttft")?;
        self.tpot.validate("tpot")?;
        Ok(())
    }
}

/// Coverage and arrival-time leakage audit attached to a [`Scorecard`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RoutingAuditSummary {
    /// Total requests evaluated through the routing policy.
    pub total_requests: u64,
    /// Fraction of requests routed to a valid pool (`1.0` for valid plans).
    pub coverage_ratio: f64,
    /// Fraction of requests routed via `fallback_virtual_pool` (`0.0..=1.0`).
    pub fallback_ratio: f64,
    /// Request counts partitioned by target `virtual_pool_id`.
    #[serde(default)]
    pub requests_by_virtual_pool: BTreeMap<VirtualPoolId, u64>,
    /// Number of arrival-time leakage violations detected (`0` for valid plans).
    pub leakage_violations: u64,
}

impl RoutingAuditSummary {
    pub fn validate(&self) -> Result<(), SchemaValidationError> {
        if !self.coverage_ratio.is_finite() || !(0.0..=1.0).contains(&self.coverage_ratio) {
            return Err(SchemaValidationError::InvalidScorecard {
                field: "coverage_ratio",
                reason: "must be finite and within [0.0, 1.0]",
            });
        }
        if !self.fallback_ratio.is_finite() || !(0.0..=1.0).contains(&self.fallback_ratio) {
            return Err(SchemaValidationError::InvalidScorecard {
                field: "fallback_ratio",
                reason: "must be finite and within [0.0, 1.0]",
            });
        }
        Ok(())
    }
}

/// Global and per-SLA-tier evaluation scorecard for a [`crate::FleetPlan`].
///
/// Tracks Throughput, Goodrate, TTFT (P90, P95), and TPOT (P90, P95).
/// Explicitly excludes goodput/GPU.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Scorecard {
    /// Identifier of the evaluated [`crate::FleetPlan`].
    pub plan_id: String,
    /// Total requests evaluated across all tiers.
    pub total_requests: u64,
    /// Total requests meeting their tier's TTFT & TPOT SLA targets.
    pub good_requests: u64,
    /// Global goodrate fraction (`0.0..=1.0`).
    pub goodrate: f64,
    /// Global achieved throughput.
    pub throughput: ThroughputMetrics,
    /// Global TTFT P90 and P95 in milliseconds.
    pub ttft: LatencyPercentiles,
    /// Global TPOT P90 and P95 in milliseconds.
    pub tpot: LatencyPercentiles,
    /// Per-SLA-tier scorecards keyed by tier name.
    pub per_tier: BTreeMap<String, TierScorecard>,
    /// Optional routing coverage and leakage audit report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing_audit: Option<RoutingAuditSummary>,
}

impl Scorecard {
    pub fn validate(&self) -> Result<(), SchemaValidationError> {
        if self.plan_id.is_empty()
            || self.plan_id.trim() != self.plan_id
            || self.plan_id.chars().any(char::is_control)
        {
            return Err(SchemaValidationError::InvalidScorecard {
                field: "plan_id",
                reason: "must be non-empty without surrounding whitespace or control characters",
            });
        }
        if self.good_requests > self.total_requests {
            return Err(SchemaValidationError::InvalidScorecard {
                field: "good_requests",
                reason: "cannot exceed total_requests",
            });
        }
        if !self.goodrate.is_finite() || !(0.0..=1.0).contains(&self.goodrate) {
            return Err(SchemaValidationError::InvalidScorecard {
                field: "goodrate",
                reason: "must be finite and within [0.0, 1.0]",
            });
        }
        self.throughput.validate()?;
        self.ttft.validate("ttft")?;
        self.tpot.validate("tpot")?;
        for (key, tier_card) in &self.per_tier {
            if key != &tier_card.tier {
                return Err(SchemaValidationError::TierKeyMismatch {
                    key: key.clone(),
                    tier: tier_card.tier.clone(),
                });
            }
            tier_card.validate()?;
        }
        if let Some(audit) = &self.routing_audit {
            audit.validate()?;
        }
        Ok(())
    }
}
