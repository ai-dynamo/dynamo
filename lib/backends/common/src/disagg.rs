// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Disaggregated-serving mode for unified backends.
//!
//! [`DisaggregationMode`] is metadata carried on [`crate::WorkerConfig`]. The
//! [`crate::Worker`] consumes it for two registration-time decisions (the
//! `worker_type` / `ModelType` pair to register with, and whether the model
//! advertises a local KV indexer). Engines consult it to switch their per-mode
//! protocol divergence (KV-transfer config, bootstrap handshake,
//! `disaggregated_params` codec) inside `generate` and `drain`.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::{BackendError, DynamoError, ErrorType};

/// Disaggregation role this worker is playing.
///
/// `Aggregated` is the default: the worker handles prefill and decode in the
/// same engine. `Prefill` and `Decode` workers split the two phases across
/// processes / GPUs and exchange KV cache via the engine-specific transport.
/// `Encode` workers run a multimodal encoder upstream of Prefill/Aggregated
/// and emit an opaque `encoder_result` payload on their terminal chunk.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum DisaggregationMode {
    /// Single worker handles prefill and decode in one engine. Default.
    #[default]
    #[serde(alias = "agg", alias = "aggregated")]
    #[value(name = "agg", alias = "aggregated")]
    Aggregated,
    /// Worker only runs the prefill phase and hands off KV cache to a decode
    /// peer. Registered with `ModelType::empty()` and `WorkerType::Prefill`
    /// so the frontend's prefill router targets it via `worker_type`.
    Prefill,
    /// Worker only runs the decode phase, consuming KV cache produced by a
    /// prefill peer. Does not advertise a local KV indexer.
    Decode,
    /// Worker runs a multimodal encoder and emits an opaque `encoder_result`
    /// payload on its terminal chunk. Registered as `WorkerType::Encode` with
    /// topology needs `[[Prefill, Decode], [Aggregated]]`. Does not advertise
    /// a local KV indexer.
    Encode,
    /// Worker is the draft model of a speculative decoding verifier. It takes
    /// no requests: the frontend's draft router selects one for a request and
    /// names it to the verifier. Registered as `WorkerType::Draft` with no
    /// public surface. Only an engine that
    /// [serves the draft role](crate::LLMEngine::serves_draft_role) accepts
    /// this mode.
    Draft,
}

impl DisaggregationMode {
    /// CLI-friendly slug. Matches the value `clap` parses from the
    /// `--disaggregation-mode` flag.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Aggregated => "agg",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Encode => "encode",
            Self::Draft => "draft",
        }
    }

    /// Discovery component a worker of this role registers under, so the
    /// frontend can route the disaggregated prefill/decode handoff separately.
    /// Prefill registers as `prefill`, Encode as `encode`, Draft as `draft`,
    /// and decode and aggregated share `backend`.
    pub fn discovery_component(&self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Encode => "encode",
            Self::Draft => "draft",
            Self::Aggregated | Self::Decode => "backend",
        }
    }

    /// The component a worker in this role registers under. An aggregated
    /// worker keeps `configured`; each disaggregated role registers under its
    /// own fixed component, which is how the frontend finds each pool.
    pub fn registration_component<'a>(&self, configured: &'a str) -> &'a str {
        match self {
            Self::Aggregated => configured,
            role => role.discovery_component(),
        }
    }

    /// `true` when this worker only runs the prefill phase.
    pub fn is_prefill(&self) -> bool {
        matches!(self, Self::Prefill)
    }

    /// `true` when this worker only runs the decode phase.
    pub fn is_decode(&self) -> bool {
        matches!(self, Self::Decode)
    }

    /// `true` when this worker runs the encoder phase.
    pub fn is_encode(&self) -> bool {
        matches!(self, Self::Encode)
    }

    /// `true` when this worker is the draft of a speculative decoding verifier.
    pub fn is_draft(&self) -> bool {
        matches!(self, Self::Draft)
    }
}

impl fmt::Display for DisaggregationMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DisaggregationMode {
    type Err = DynamoError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            // Accept both the canonical CLI slug and the long form so callers
            // that round-trip through serde JSON ("aggregated") and CLI ("agg")
            // both work.
            "agg" | "aggregated" => Ok(Self::Aggregated),
            "prefill" => Ok(Self::Prefill),
            "decode" => Ok(Self::Decode),
            "encode" => Ok(Self::Encode),
            "draft" => Ok(Self::Draft),
            other => Err(DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                .message(format!(
                    "unknown disaggregation mode '{other}' (expected one of: agg, prefill, decode, encode, draft)"
                ))
                .build()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_canonical_slugs() {
        assert_eq!(
            "agg".parse::<DisaggregationMode>().unwrap(),
            DisaggregationMode::Aggregated
        );
        assert_eq!(
            "prefill".parse::<DisaggregationMode>().unwrap(),
            DisaggregationMode::Prefill
        );
        assert_eq!(
            "decode".parse::<DisaggregationMode>().unwrap(),
            DisaggregationMode::Decode
        );
        assert_eq!(
            "encode".parse::<DisaggregationMode>().unwrap(),
            DisaggregationMode::Encode
        );
    }

    #[test]
    fn parses_aggregated_alias_and_is_case_insensitive() {
        assert_eq!(
            "AGGREGATED".parse::<DisaggregationMode>().unwrap(),
            DisaggregationMode::Aggregated
        );
        assert_eq!(
            "  Prefill  ".parse::<DisaggregationMode>().unwrap(),
            DisaggregationMode::Prefill
        );
    }

    #[test]
    fn rejects_unknown() {
        let e = "not-a-mode".parse::<DisaggregationMode>().unwrap_err();
        assert_eq!(
            e.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
    }

    #[test]
    fn display_round_trips_through_from_str() {
        for mode in [
            DisaggregationMode::Aggregated,
            DisaggregationMode::Prefill,
            DisaggregationMode::Decode,
            DisaggregationMode::Encode,
        ] {
            let printed = mode.to_string();
            assert_eq!(printed.parse::<DisaggregationMode>().unwrap(), mode);
        }
    }

    #[test]
    fn only_an_aggregated_worker_keeps_its_configured_component() {
        assert_eq!(
            DisaggregationMode::Aggregated.registration_component("custom"),
            "custom"
        );
        for role in [
            DisaggregationMode::Prefill,
            DisaggregationMode::Decode,
            DisaggregationMode::Encode,
        ] {
            assert_eq!(
                role.registration_component("custom"),
                role.discovery_component()
            );
        }
    }

    #[test]
    fn predicates_match_variants() {
        assert!(DisaggregationMode::Prefill.is_prefill());
        assert!(!DisaggregationMode::Prefill.is_decode());
        assert!(!DisaggregationMode::Prefill.is_encode());
        assert!(DisaggregationMode::Decode.is_decode());
        assert!(!DisaggregationMode::Decode.is_encode());
        assert!(DisaggregationMode::Encode.is_encode());
        assert!(!DisaggregationMode::Encode.is_prefill());
        assert!(!DisaggregationMode::Encode.is_decode());
        assert!(!DisaggregationMode::Aggregated.is_prefill());
        assert!(!DisaggregationMode::Aggregated.is_decode());
        assert!(!DisaggregationMode::Aggregated.is_encode());
    }

    #[test]
    fn discovery_component_matches_worker_role() {
        assert_eq!(DisaggregationMode::Prefill.discovery_component(), "prefill");
        assert_eq!(DisaggregationMode::Encode.discovery_component(), "encode");
        assert_eq!(DisaggregationMode::Decode.discovery_component(), "backend");
        assert_eq!(
            DisaggregationMode::Aggregated.discovery_component(),
            "backend"
        );
    }

    #[test]
    fn default_is_aggregated() {
        assert_eq!(
            DisaggregationMode::default(),
            DisaggregationMode::Aggregated
        );
    }

    #[test]
    fn serde_round_trip_uses_lowercase() {
        let json = serde_json::to_string(&DisaggregationMode::Prefill).unwrap();
        assert_eq!(json, "\"prefill\"");
        let back: DisaggregationMode = serde_json::from_str(&json).unwrap();
        assert_eq!(back, DisaggregationMode::Prefill);

        let json = serde_json::to_string(&DisaggregationMode::Encode).unwrap();
        assert_eq!(json, "\"encode\"");
        let back: DisaggregationMode = serde_json::from_str(&json).unwrap();
        assert_eq!(back, DisaggregationMode::Encode);
    }
}
