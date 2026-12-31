// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::{Result, ensure};

use crate::loadgen::{AgenticProfileOptions, AgenticSnapshotOptions, AgenticWarmupPolicy};

/// Optional AgentX phases for the existing typed workload replay API.
#[derive(Clone, Debug)]
pub struct AgenticReplayOptions {
    pub snapshot: Option<AgenticSnapshotOptions>,
    pub warmup: bool,
    pub warmup_policy: AgenticWarmupPolicy,
    pub profile: Option<AgenticProfileOptions>,
    pub arrival_speedup_ratio: f64,
}

impl Default for AgenticReplayOptions {
    fn default() -> Self {
        Self {
            snapshot: None,
            warmup: false,
            warmup_policy: AgenticWarmupPolicy::default(),
            profile: None,
            arrival_speedup_ratio: 1.0,
        }
    }
}

impl AgenticReplayOptions {
    pub fn has_phases(&self) -> bool {
        self.snapshot.is_some() || self.warmup || self.profile.is_some()
    }

    pub fn validate(&self, lanes: Option<usize>, max_sim_time_ms: Option<f64>) -> Result<()> {
        ensure!(
            self.arrival_speedup_ratio.is_finite() && self.arrival_speedup_ratio > 0.0,
            "arrival_speedup_ratio must be finite and greater than zero"
        );
        if let Some(profile) = &self.profile {
            profile.validate()?;
            ensure!(
                self.snapshot.is_some(),
                "agentic_profile requires agentic_snapshot"
            );
            ensure!(
                max_sim_time_ms.is_none(),
                "agentic_profile cannot be combined with max_sim_time_ms"
            );
        }
        ensure!(
            !self.warmup || self.snapshot.is_some(),
            "agentic_warmup requires agentic_snapshot"
        );
        ensure!(
            self.warmup_policy != AgenticWarmupPolicy::LiveTrajectoryV1
                || (self.warmup && self.profile.is_some()),
            "live_trajectory_v1 requires agentic_warmup and agentic_profile"
        );
        ensure!(
            self.snapshot.is_none() || lanes.is_some_and(|lanes| lanes > 0),
            "agentic_snapshot requires positive agentic_lanes"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn invalid_phase_combinations_fail_before_execution() {
        let cases = [
            (
                AgenticReplayOptions {
                    warmup: true,
                    ..Default::default()
                },
                Some(1),
                None,
                "agentic_warmup requires agentic_snapshot",
            ),
            (
                AgenticReplayOptions {
                    profile: Some(AgenticProfileOptions::default()),
                    ..Default::default()
                },
                Some(1),
                None,
                "agentic_profile requires agentic_snapshot",
            ),
            (
                AgenticReplayOptions {
                    snapshot: Some(serde_json::from_value(json!({"seed": 7})).unwrap()),
                    ..Default::default()
                },
                None,
                None,
                "agentic_snapshot requires positive agentic_lanes",
            ),
            (
                AgenticReplayOptions {
                    snapshot: Some(serde_json::from_value(json!({"seed": 7})).unwrap()),
                    profile: Some(AgenticProfileOptions::default()),
                    ..Default::default()
                },
                Some(1),
                Some(100.0),
                "agentic_profile cannot be combined with max_sim_time_ms",
            ),
            (
                AgenticReplayOptions {
                    arrival_speedup_ratio: f64::NAN,
                    ..Default::default()
                },
                None,
                None,
                "arrival_speedup_ratio must be finite and greater than zero",
            ),
            (
                AgenticReplayOptions {
                    snapshot: Some(serde_json::from_value(json!({"seed": 7})).unwrap()),
                    warmup: true,
                    warmup_policy: AgenticWarmupPolicy::LiveTrajectoryV1,
                    ..Default::default()
                },
                Some(1),
                None,
                "live_trajectory_v1 requires agentic_warmup and agentic_profile",
            ),
            (
                AgenticReplayOptions {
                    snapshot: Some(serde_json::from_value(json!({"seed": 7})).unwrap()),
                    profile: Some(AgenticProfileOptions::default()),
                    warmup_policy: AgenticWarmupPolicy::LiveTrajectoryV1,
                    ..Default::default()
                },
                Some(1),
                None,
                "live_trajectory_v1 requires agentic_warmup and agentic_profile",
            ),
        ];
        for (options, lanes, time_limit, expected) in cases {
            assert_eq!(
                options.validate(lanes, time_limit).unwrap_err().to_string(),
                expected
            );
        }
    }
}
