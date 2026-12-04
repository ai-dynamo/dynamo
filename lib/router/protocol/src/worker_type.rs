// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical worker roles used by routing hosts and worker-selection policies.
//!
//! Each worker has exactly one role. `Aggregated` handles prefill and decode in one process;
//! `Prefill`, `Decode`, and `Encode` identify one stage in a disaggregated topology. `Draft`
//! is the draft model of a speculative decoding verifier: the frontend selects one for a
//! request and names it to the verifier, but sends it no request. Roles are orthogonal to the
//! model's public API surface.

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
    Draft,
}

impl WorkerType {
    /// Canonical lowercase string form used for wire values, logs, and metric labels.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Encode => "encode",
            Self::Aggregated => "aggregated",
            Self::Draft => "draft",
        }
    }

    /// Whether the frontend sends requests to workers of this role. A draft worker is only
    /// named to the verifier that the request goes to.
    pub const fn takes_requests(&self) -> bool {
        !matches!(self, Self::Draft)
    }

    /// Pool label expected by Dynamo's built-in worker selector.
    ///
    /// The built-in selector historically distinguishes only prefill pools from all other pools.
    /// Keep that scoring and metric-label contract while typed roles select custom policies.
    pub const fn default_selector_label(&self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode | Self::Encode | Self::Aggregated | Self::Draft => "decode",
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
            "draft" => Ok(Self::Draft),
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
    fn display_canonical_lowercase() {
        assert_eq!(WorkerType::Prefill.to_string(), "prefill");
        assert_eq!(WorkerType::Decode.to_string(), "decode");
        assert_eq!(WorkerType::Encode.to_string(), "encode");
        assert_eq!(WorkerType::Aggregated.to_string(), "aggregated");
    }

    #[test]
    fn built_in_selector_preserves_prefill_and_decode_pool_labels() {
        assert_eq!(WorkerType::Prefill.default_selector_label(), "prefill");
        assert_eq!(WorkerType::Decode.default_selector_label(), "decode");
        assert_eq!(WorkerType::Encode.default_selector_label(), "decode");
        assert_eq!(WorkerType::Aggregated.default_selector_label(), "decode");
    }

    #[test]
    fn parses_canonical_names_case_insensitively() {
        assert_eq!("prefill".parse(), Ok(WorkerType::Prefill));
        assert_eq!("Decode".parse(), Ok(WorkerType::Decode));
        assert_eq!(" encode ".parse(), Ok(WorkerType::Encode));
        assert_eq!("aggregated".parse(), Ok(WorkerType::Aggregated));
    }

    #[test]
    fn rejects_unknown_and_empty_names() {
        assert!("wibble".parse::<WorkerType>().is_err());
        assert!("".parse::<WorkerType>().is_err());
        assert!("prefill|decode".parse::<WorkerType>().is_err());
    }

    #[test]
    fn serde_json_wire_format_is_canonical_lowercase() {
        assert_eq!(
            serde_json::to_string(&WorkerType::Prefill).unwrap(),
            "\"prefill\""
        );
        assert_eq!(
            serde_json::to_string(&WorkerType::Decode).unwrap(),
            "\"decode\""
        );
        assert_eq!(
            serde_json::to_string(&WorkerType::Encode).unwrap(),
            "\"encode\""
        );
        assert_eq!(
            serde_json::to_string(&WorkerType::Aggregated).unwrap(),
            "\"aggregated\""
        );
    }
}
