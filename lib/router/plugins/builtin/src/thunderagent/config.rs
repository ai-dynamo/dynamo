// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::time::Duration;

use serde::Deserialize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("invalid ThunderAgent configuration: {0}")]
    Invalid(&'static str),
}

/// Retained KV groups sharing one physical block pool (DeepSeek V4).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetainedGroups {
    pub retention_interval: usize,
    pub scheduler_block_size: usize,
    pub groups: Vec<CacheGroup>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheGroup {
    pub block_size: usize,
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub extra_retained_tokens: usize,
}

impl RetainedGroups {
    fn charge(&self, tokens: usize) -> usize {
        let blocks = self
            .groups
            .iter()
            .map(|g| {
                let total = tokens.div_ceil(g.block_size);
                let Some(window) = g.sliding_window else {
                    return total;
                };
                let need = (window - 1).div_ceil(g.block_size);
                let segment = self.retention_interval / g.block_size;
                let full = tokens / g.block_size;
                let checkpoints = (full / segment) * need.min(segment)
                    + (full % segment).saturating_sub(segment.saturating_sub(need));
                let tail = window
                    .saturating_add(g.extra_retained_tokens)
                    .div_ceil(g.block_size);
                total.min(
                    checkpoints
                        .saturating_add(tail)
                        .saturating_add(1)
                        .saturating_add(need.saturating_mul(2)),
                )
            })
            .fold(0usize, usize::saturating_add);
        blocks.saturating_mul(self.scheduler_block_size)
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ThunderAgentConfig {
    pub pause_threshold: f64,
    pub pause_target: f64,
    pub resume_hysteresis: f64,
    /// Longest a queued turn waits for room before it is dispatched anyway.
    pub resume_timeout_seconds: f64,
    pub session_retention_seconds: f64,
    pub non_tool_retention_seconds: Option<f64>,
    pub acting_token_weight: f64,
    pub acting_decay_tau_seconds: f64,
    pub buffer_per_program: usize,
    pub retained_groups: Option<RetainedGroups>,
    pub max_tracked_requests: usize,
}

impl Default for ThunderAgentConfig {
    fn default() -> Self {
        Self {
            pause_threshold: 0.95,
            pause_target: 0.80,
            resume_hysteresis: 0.10,
            resume_timeout_seconds: 1_800.0,
            session_retention_seconds: 1_800.0,
            non_tool_retention_seconds: None,
            acting_token_weight: 1.0,
            acting_decay_tau_seconds: 1.0,
            buffer_per_program: 100,
            retained_groups: None,
            max_tracked_requests: 10_000,
        }
    }
}

impl ThunderAgentConfig {
    pub(super) fn charge(&self, tokens: usize) -> usize {
        let buffered = tokens.saturating_add(self.buffer_per_program);
        self.retained_groups
            .as_ref()
            .map_or(buffered, |profile| profile.charge(buffered))
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if let Some(p) = &self.retained_groups
            && (p.retention_interval == 0
                || p.scheduler_block_size == 0
                || p.groups.is_empty()
                || p.groups.iter().any(|g| {
                    g.block_size == 0
                        || !p.retention_interval.is_multiple_of(g.block_size)
                        || g.sliding_window == Some(0)
                }))
        {
            return Err(ConfigError::Invalid("invalid retained KV groups"));
        }
        validate_fraction(self.pause_threshold, "pause_threshold must be in [0, 1]")?;
        validate_fraction(self.pause_target, "pause_target must be in [0, 1]")?;
        if self.pause_target > self.pause_threshold {
            return Err(ConfigError::Invalid(
                "pause_target must not exceed pause_threshold",
            ));
        }
        validate_fraction(
            self.resume_hysteresis,
            "resume_hysteresis must be in [0, 1]",
        )?;
        if self.resume_hysteresis > self.pause_threshold {
            return Err(ConfigError::Invalid(
                "resume_hysteresis must not exceed pause_threshold",
            ));
        }
        validate_duration(
            self.resume_timeout_seconds,
            "resume_timeout_seconds must be positive",
        )?;
        validate_duration(
            self.session_retention_seconds,
            "session_retention_seconds must be positive",
        )?;
        if let Some(seconds) = self.non_tool_retention_seconds {
            validate_duration(seconds, "non_tool_retention_seconds must be positive")?;
            if seconds > self.session_retention_seconds {
                return Err(ConfigError::Invalid(
                    "non_tool_retention_seconds must not exceed session_retention_seconds",
                ));
            }
        }
        if !self.acting_token_weight.is_finite() || self.acting_token_weight <= 0.0 {
            return Err(ConfigError::Invalid(
                "acting_token_weight must be finite and positive",
            ));
        }
        if !self.acting_decay_tau_seconds.is_finite() || self.acting_decay_tau_seconds <= 0.0 {
            return Err(ConfigError::Invalid(
                "acting_decay_tau_seconds must be finite and positive",
            ));
        }
        if self.max_tracked_requests == 0 {
            return Err(ConfigError::Invalid(
                "max_tracked_requests must be positive",
            ));
        }
        Ok(())
    }

    pub(crate) fn resume_timeout(&self) -> Duration {
        Duration::from_secs_f64(self.resume_timeout_seconds)
    }

    pub(crate) fn session_retention(&self) -> Duration {
        Duration::from_secs_f64(self.session_retention_seconds)
    }

    pub(crate) fn non_tool_retention(&self) -> Option<Duration> {
        self.non_tool_retention_seconds.map(Duration::from_secs_f64)
    }
}

fn validate_fraction(value: f64, message: &'static str) -> Result<(), ConfigError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(ConfigError::Invalid(message))
    }
}

fn validate_duration(value: f64, message: &'static str) -> Result<(), ConfigError> {
    match Duration::try_from_secs_f64(value) {
        Ok(duration) if !duration.is_zero() => Ok(()),
        _ => Err(ConfigError::Invalid(message)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_optional_non_tool_retention() {
        assert_eq!(ThunderAgentConfig::default().non_tool_retention(), None);
        let mut config = ThunderAgentConfig {
            session_retention_seconds: 120.0,
            non_tool_retention_seconds: Some(60.0),
            ..Default::default()
        };
        assert!(config.validate().is_ok());
        for invalid in [0.0, -1.0, f64::NAN, 121.0] {
            config.non_tool_retention_seconds = Some(invalid);
            assert!(config.validate().is_err());
        }
    }

    #[test]
    fn validates_control_values() {
        assert!(ThunderAgentConfig::default().validate().is_ok());
        assert!(
            ThunderAgentConfig {
                pause_target: 0.96,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            ThunderAgentConfig {
                resume_timeout_seconds: 0.0,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn rejects_the_removed_scheduler_interval() {
        let error =
            serde_json::from_str::<ThunderAgentConfig>(r#"{"scheduler_interval_seconds": 5}"#)
                .unwrap_err();
        assert!(error.to_string().contains("scheduler_interval_seconds"));
    }
}

#[cfg(test)]
mod retained_pool_tests {
    use super::*;

    #[test]
    fn charge_matches_archived_deepseek_group_geometry() {
        let groups = [
            (256, None),
            (64, Some(128)),
            (64, Some(128)),
            (4, Some(8)),
            (8, Some(128)),
        ]
        .into_iter()
        .map(|(block_size, sliding_window)| CacheGroup {
            block_size,
            sliding_window,
            extra_retained_tokens: 0,
        })
        .collect();
        let profile = RetainedGroups {
            retention_interval: 16384,
            scheduler_block_size: 256,
            groups,
        };
        for (tokens, blocks) in [
            (0, 0),
            (1, 5),
            (1024, 74),
            (16383, 152),
            (16384, 156),
            (16385, 157),
            (32768, 242),
            (1048576, 5574),
        ] {
            assert_eq!(profile.charge(tokens), blocks * 256);
        }
    }
}
