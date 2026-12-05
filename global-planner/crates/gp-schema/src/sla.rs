// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fleet SLA specifications and per-tier TTFT/TPOT latency targets.

use std::collections::BTreeSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::SchemaValidationError;

/// Latency and goodrate SLA target for one traffic tier.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TierSlaTarget {
    /// Tier name (e.g., `"realtime"`, `"interactive"`, `"batch"`).
    pub tier: String,
    /// Maximum acceptable Time-To-First-Token in milliseconds (`> 0.0`).
    pub max_ttft_ms: f64,
    /// Maximum acceptable Time-Per-Output-Token in milliseconds (`> 0.0`).
    pub max_tpot_ms: f64,
    /// Target fraction of requests meeting both TTFT and TPOT thresholds
    /// (`0.0..=1.0`, default `0.95`).
    #[serde(default = "default_target_goodrate")]
    pub target_goodrate: f64,
    /// Relative tier importance weight for multi-tier plan ranking (`> 0.0`,
    /// default `1.0`).
    #[serde(default = "default_priority_weight")]
    pub priority_weight: f64,
}

fn default_target_goodrate() -> f64 {
    0.95
}

fn default_priority_weight() -> f64 {
    1.0
}

impl TierSlaTarget {
    /// Returns `true` if a request with realized `(ttft_ms, tpot_ms)` meets
    /// both TTFT and TPOT SLA thresholds for this tier.
    pub fn meets(&self, ttft_ms: f64, tpot_ms: f64) -> bool {
        ttft_ms.is_finite()
            && tpot_ms.is_finite()
            && ttft_ms >= 0.0
            && tpot_ms >= 0.0
            && ttft_ms <= self.max_ttft_ms
            && tpot_ms <= self.max_tpot_ms
    }

    pub fn validate(&self) -> Result<(), SchemaValidationError> {
        if self.tier.is_empty()
            || self.tier.trim() != self.tier
            || self.tier.chars().any(char::is_control)
        {
            return Err(SchemaValidationError::InvalidSlaTarget {
                tier: self.tier.clone(),
                field: "tier",
                reason: "must be non-empty without surrounding whitespace or control characters",
            });
        }
        if !self.max_ttft_ms.is_finite() || self.max_ttft_ms <= 0.0 {
            return Err(SchemaValidationError::InvalidSlaTarget {
                tier: self.tier.clone(),
                field: "max_ttft_ms",
                reason: "must be finite and > 0.0",
            });
        }
        if !self.max_tpot_ms.is_finite() || self.max_tpot_ms <= 0.0 {
            return Err(SchemaValidationError::InvalidSlaTarget {
                tier: self.tier.clone(),
                field: "max_tpot_ms",
                reason: "must be finite and > 0.0",
            });
        }
        if !self.target_goodrate.is_finite() || !(0.0..=1.0).contains(&self.target_goodrate) {
            return Err(SchemaValidationError::InvalidSlaTarget {
                tier: self.tier.clone(),
                field: "target_goodrate",
                reason: "must be finite and within [0.0, 1.0]",
            });
        }
        if !self.priority_weight.is_finite() || self.priority_weight <= 0.0 {
            return Err(SchemaValidationError::InvalidSlaTarget {
                tier: self.tier.clone(),
                field: "priority_weight",
                reason: "must be finite and > 0.0",
            });
        }
        Ok(())
    }
}

/// Fleet-wide SLA specification containing per-tier latency targets and a
/// mandatory default tier for untagged traffic.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SlaSpec {
    /// Per-tier latency targets (tier names must be unique).
    pub tiers: Vec<TierSlaTarget>,
    /// Default tier applied to requests without an explicit `sla_tier`.
    pub default_tier: String,
}

impl SlaSpec {
    /// Validates all tier definitions and confirms `default_tier` exists.
    pub fn validate(&self) -> Result<(), SchemaValidationError> {
        if self.tiers.is_empty() {
            return Err(SchemaValidationError::EmptySlaTiers);
        }
        let mut seen = BTreeSet::new();
        for target in &self.tiers {
            target.validate()?;
            if !seen.insert(target.tier.as_str()) {
                return Err(SchemaValidationError::DuplicateSlaTier {
                    tier: target.tier.clone(),
                });
            }
        }
        if !seen.contains(self.default_tier.as_str()) {
            return Err(SchemaValidationError::UnknownDefaultSlaTier {
                default_tier: self.default_tier.clone(),
            });
        }
        Ok(())
    }

    /// Returns the set of defined tier names.
    pub fn tier_names(&self) -> BTreeSet<&str> {
        self.tiers.iter().map(|t| t.tier.as_str()).collect()
    }

    /// Resolves the [`TierSlaTarget`] for `tier`, falling back to `default_tier`.
    pub fn target_for(&self, tier: Option<&str>) -> Option<&TierSlaTarget> {
        if let Some(name) = tier
            && let Some(found) = self.tiers.iter().find(|t| t.tier == name)
        {
            return Some(found);
        }
        self.tiers.iter().find(|t| t.tier == self.default_tier)
    }

    /// Returns `true` if `(ttft_ms, tpot_ms)` meets the SLA target for `tier`
    /// (falling back to `default_tier`).
    pub fn meets_sla(&self, tier: Option<&str>, ttft_ms: f64, tpot_ms: f64) -> bool {
        self.target_for(tier)
            .is_some_and(|target| target.meets(ttft_ms, tpot_ms))
    }
}
