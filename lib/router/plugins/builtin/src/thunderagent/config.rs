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
    pub max_tracked_requests: usize,
    /// Rank programs by their latest turn's policy class, earlier in the profile first: pause lower
    /// classes first; a held higher-class turn may pause idle lower-class programs on one worker.
    pub class_aware: bool,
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
            max_tracked_requests: 10_000,
            class_aware: false,
        }
    }
}

impl ThunderAgentConfig {
    pub fn validate(&self) -> Result<(), ConfigError> {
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
