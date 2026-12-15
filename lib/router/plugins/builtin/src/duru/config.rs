// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::Deserialize;
use thiserror::Error;

use crate::thunderagent::{ConfigError as ThunderAgentConfigError, ThunderAgentConfig};

#[derive(Debug, Error)]
pub enum DuruConfigError {
    #[error("invalid Duru configuration: {0}")]
    Invalid(&'static str),
    #[error(transparent)]
    ThunderAgent(#[from] ThunderAgentConfigError),
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DuruConfig {
    /// Optional normalized-slowdown threshold `alpha` above which a waiting request may
    /// bypass normal capacity checks as an admission exception.
    pub alpha: Option<f64>,
    /// Optional path to a Duru calibration JSON file (prefill/decode standalone cost tables).
    /// When omitted, standalone work is estimated with the linear fallback parameters.
    pub calibration_path: Option<String>,
    /// Prefill chunk budget used for five-step lookahead on zero-work roots and coarse
    /// standalone work estimation.
    pub prefill_budget: usize,
    /// Token budget for distinct logical prefix blocks retained per session.
    pub max_history_tokens_per_session: usize,
    /// Optional fixed cluster worker capacity `G` for `LiveU` entitlement accounting.
    /// When omitted, uses the live worker count from the capacity snapshot (minimum 1).
    pub capacity_override: Option<f64>,
    /// Fallback standalone prefill cost in milliseconds per uncached prompt token when no
    /// calibration table is configured.
    pub fallback_prefill_ms_per_token: f64,
    /// Fallback standalone decode cost in milliseconds per generated token when no
    /// calibration table is configured.
    pub fallback_decode_ms_per_step: f64,
    /// Optional case-insensitive captured agent-header name (e.g. `x-codex-thread-id`) carrying the
    /// multi-agent root identifier. When `None` (the default), falls back to
    /// `SessionContext::parent_session_id`, then `SessionContext::session_id`.
    pub root_header: Option<String>,
    /// Optional multiplier to project a root's `U` score onto `backend_priority`.
    pub backend_priority_scale: Option<f64>,
    /// Inclusive lower bound for quantized `backend_priority` values.
    pub backend_priority_min: i32,
    /// Inclusive upper bound for quantized `backend_priority` values.
    pub backend_priority_max: i32,
    /// Underlying ThunderAgent capacity, retention, and placement parameters.
    pub thunderagent: ThunderAgentConfig,
}

impl Default for DuruConfig {
    fn default() -> Self {
        Self {
            alpha: Some(1.0),
            calibration_path: None,
            prefill_budget: 512,
            max_history_tokens_per_session: 100_000_000,
            capacity_override: None,
            fallback_prefill_ms_per_token: 0.05,
            fallback_decode_ms_per_step: 15.0,
            root_header: None,
            backend_priority_scale: None,
            backend_priority_min: 0,
            backend_priority_max: 1_000_000,
            thunderagent: ThunderAgentConfig::default(),
        }
    }
}

impl DuruConfig {
    /// Quantize a `U` score into the configured `[backend_priority_min, backend_priority_max]` band.
    pub fn quantize_priority(&self, score: Option<f64>) -> Option<i32> {
        let scale = self.backend_priority_scale?;
        let score = score.filter(|value| value.is_finite())?;
        let min = self.backend_priority_min as f64;
        let max = self.backend_priority_max as f64;
        Some((score * scale).round().clamp(min, max) as i32)
    }

    pub fn validate(&self) -> Result<(), DuruConfigError> {
        if let Some(alpha) = self.alpha
            && (!alpha.is_finite() || alpha <= 0.0)
        {
            return Err(DuruConfigError::Invalid(
                "alpha must be finite and positive",
            ));
        }
        if self.prefill_budget == 0 {
            return Err(DuruConfigError::Invalid("prefill_budget must be positive"));
        }
        if let Some(capacity) = self.capacity_override
            && (!capacity.is_finite() || capacity <= 0.0)
        {
            return Err(DuruConfigError::Invalid(
                "capacity_override must be finite and positive",
            ));
        }
        if !self.fallback_prefill_ms_per_token.is_finite()
            || self.fallback_prefill_ms_per_token <= 0.0
        {
            return Err(DuruConfigError::Invalid(
                "fallback_prefill_ms_per_token must be finite and positive",
            ));
        }
        if !self.fallback_decode_ms_per_step.is_finite() || self.fallback_decode_ms_per_step <= 0.0
        {
            return Err(DuruConfigError::Invalid(
                "fallback_decode_ms_per_step must be finite and positive",
            ));
        }
        if self
            .root_header
            .as_ref()
            .is_some_and(|header| header.trim().is_empty())
        {
            return Err(DuruConfigError::Invalid("root_header must not be empty"));
        }
        if let Some(scale) = self.backend_priority_scale
            && (!scale.is_finite() || scale <= 0.0)
        {
            return Err(DuruConfigError::Invalid(
                "backend_priority_scale must be finite and positive",
            ));
        }
        if self.backend_priority_min > self.backend_priority_max {
            return Err(DuruConfigError::Invalid(
                "backend_priority_min must be <= backend_priority_max",
            ));
        }
        self.thunderagent.validate()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_empty_root_header() {
        let config = DuruConfig {
            root_header: Some(String::new()),
            ..DuruConfig::default()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn validates_default_and_rejects_bad_alpha() {
        assert!(DuruConfig::default().validate().is_ok());
        let disabled: DuruConfig = serde_json::from_str(r#"{"alpha":null}"#).unwrap();
        assert_eq!(disabled.alpha, None);
        assert_eq!(disabled.max_history_tokens_per_session, 100_000_000);

        let bad_alpha = DuruConfig {
            alpha: Some(0.0),
            ..DuruConfig::default()
        };
        assert!(bad_alpha.validate().is_err());

        let bad_budget = DuruConfig {
            prefill_budget: 0,
            ..DuruConfig::default()
        };
        assert!(bad_budget.validate().is_err());
    }
}
