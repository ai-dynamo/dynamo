// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical worker roles used by routing hosts and worker-selection policies.
//!
//! Each worker has exactly one role. `Aggregated` handles prefill and decode in one process;
//! `Prefill`, `Decode`, and `Encode` identify one stage in a disaggregated topology. Roles are
//! orthogonal to the model's public API surface.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// Processing stage a single worker handles.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WorkerType {
    Prefill,
    Decode,
    Encode,
    Aggregated,
}

impl WorkerType {
    /// Canonical lowercase string form used for wire values, logs, and metric labels.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Encode => "encode",
            Self::Aggregated => "aggregated",
        }
    }

    /// Pool label expected by Dynamo's built-in worker selector.
    ///
    /// The built-in selector historically distinguishes only prefill pools from all other pools.
    /// Keep that scoring and metric-label contract while typed roles select custom policies.
    pub const fn default_selector_label(&self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode | Self::Encode | Self::Aggregated => "decode",
        }
    }
}

impl fmt::Display for WorkerType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error from parsing a [`WorkerType`] string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseWorkerTypeError {
    pub token: String,
}

impl fmt::Display for ParseWorkerTypeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unrecognized worker_type: {:?}", self.token)
    }
}

impl std::error::Error for ParseWorkerTypeError {}

impl FromStr for WorkerType {
    type Err = ParseWorkerTypeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "prefill" => Ok(Self::Prefill),
            "decode" => Ok(Self::Decode),
            "encode" => Ok(Self::Encode),
            "aggregated" => Ok(Self::Aggregated),
            _ => Err(ParseWorkerTypeError {
                token: s.to_string(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_selector_labels_and_serde_wire_format_match_role_contract() {
        for (role, wire, selector_label) in [
            (WorkerType::Prefill, "prefill", "prefill"),
            (WorkerType::Decode, "decode", "decode"),
            (WorkerType::Encode, "encode", "decode"),
            (WorkerType::Aggregated, "aggregated", "decode"),
        ] {
            assert_eq!(role.to_string(), wire);
            assert_eq!(role.default_selector_label(), selector_label);
            assert_eq!(serde_json::to_string(&role).unwrap(), format!("\"{wire}\""));
        }
    }

    #[test]
    fn parses_canonical_names_and_rejects_unknown_inputs() {
        assert_eq!("prefill".parse(), Ok(WorkerType::Prefill));
        assert_eq!("Decode".parse(), Ok(WorkerType::Decode));
        assert_eq!(" encode ".parse(), Ok(WorkerType::Encode));
        assert_eq!("aggregated".parse(), Ok(WorkerType::Aggregated));

        for invalid in ["wibble", "", "prefill|decode"] {
            assert!(invalid.parse::<WorkerType>().is_err());
        }
    }
}
