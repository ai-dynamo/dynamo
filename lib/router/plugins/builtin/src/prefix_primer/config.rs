// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::time::Duration;

use serde::Deserialize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PrefixPrimerConfigError {
    #[error("invalid prefix_primer configuration: {0}")]
    Invalid(&'static str),
}

/// Configuration for the [`prefix_primer`](super) cold-prefix coalescing classifier.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PrefixPrimerConfig {
    /// Number of leading complete KV blocks hashed to identify a shared prefix.
    /// Requests with fewer complete blocks than `prefix_blocks` pass through unheld.
    pub prefix_blocks: usize,
    /// Minimum uncached prompt tokens required before a cold prefix is primed.
    /// Requests that already have most of their prefix cached (or are shorter than
    /// this threshold) bypass the primer immediately.
    pub min_uncached_tokens: usize,
    /// Maximum time (in milliseconds) a sibling waits for the primer request to finish
    /// prefill (`ClassifyEvent::Responding`) before being released anyway.
    pub max_hold_ms: u64,
    /// How long (in seconds) a primed prefix is treated as warm after prefill finishes.
    pub warm_ttl_secs: f64,
    /// Maximum number of concurrent siblings held per cold prefix; excess arrivals pass
    /// through without waiting.
    pub max_waiters_per_prefix: usize,
    /// Maximum number of distinct prefixes tracked in the classifier state table.
    pub max_tracked_prefixes: usize,
    /// When `true`, released siblings and warm arrivals receive a soft worker selection
    /// target pointing at the worker that primed the prefix (respecting hard pins and
    /// worker capacity limits).
    pub guide_to_primed_worker: bool,
    /// Policy class names (for example, `["interactive"]`) that never wait behind a
    /// cold-prefix primer.
    pub bypass_classes: Vec<String>,
}

impl Default for PrefixPrimerConfig {
    fn default() -> Self {
        Self {
            prefix_blocks: 8,
            min_uncached_tokens: 512,
            max_hold_ms: 2_500,
            warm_ttl_secs: 30.0,
            max_waiters_per_prefix: 64,
            max_tracked_prefixes: 16_384,
            guide_to_primed_worker: true,
            bypass_classes: Vec::new(),
        }
    }
}

const MAX_HOLD_MS: u64 = 86_400_000;

impl PrefixPrimerConfig {
    pub fn validate(&self) -> Result<(), PrefixPrimerConfigError> {
        if self.prefix_blocks == 0 {
            return Err(PrefixPrimerConfigError::Invalid(
                "prefix_blocks must be positive",
            ));
        }
        if self.max_hold_ms == 0 || self.max_hold_ms > MAX_HOLD_MS {
            return Err(PrefixPrimerConfigError::Invalid(
                "max_hold_ms must be positive and at most 86400000 (24h)",
            ));
        }
        match Duration::try_from_secs_f64(self.warm_ttl_secs) {
            Ok(d) if !d.is_zero() => {}
            _ => {
                return Err(PrefixPrimerConfigError::Invalid(
                    "warm_ttl_secs must be finite and positive",
                ));
            }
        }
        if self.max_waiters_per_prefix == 0 {
            return Err(PrefixPrimerConfigError::Invalid(
                "max_waiters_per_prefix must be positive",
            ));
        }
        if self.max_tracked_prefixes == 0 {
            return Err(PrefixPrimerConfigError::Invalid(
                "max_tracked_prefixes must be positive",
            ));
        }
        if self
            .bypass_classes
            .iter()
            .any(|c| c.is_empty() || c.trim() != c)
        {
            return Err(PrefixPrimerConfigError::Invalid(
                "bypass_classes entries must be non-empty and must not have leading or trailing whitespace",
            ));
        }
        Ok(())
    }

    pub(crate) fn max_hold(&self) -> Duration {
        Duration::from_millis(self.max_hold_ms)
    }

    pub(crate) fn warm_ttl(&self) -> Duration {
        Duration::try_from_secs_f64(self.warm_ttl_secs).unwrap_or(Duration::ZERO)
    }

    pub(crate) fn bypass_class_set(&self) -> HashSet<String> {
        self.bypass_classes
            .iter()
            .map(|c| c.trim().to_owned())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_valid() {
        assert!(PrefixPrimerConfig::default().validate().is_ok());
    }

    #[test]
    fn rejects_invalid_values_and_unknown_fields() {
        for cfg in [
            PrefixPrimerConfig {
                prefix_blocks: 0,
                ..Default::default()
            },
            PrefixPrimerConfig {
                max_hold_ms: 0,
                ..Default::default()
            },
            PrefixPrimerConfig {
                max_hold_ms: u64::MAX,
                ..Default::default()
            },
            PrefixPrimerConfig {
                warm_ttl_secs: 0.0,
                ..Default::default()
            },
            PrefixPrimerConfig {
                warm_ttl_secs: f64::NAN,
                ..Default::default()
            },
            PrefixPrimerConfig {
                max_waiters_per_prefix: 0,
                ..Default::default()
            },
            PrefixPrimerConfig {
                max_tracked_prefixes: 0,
                ..Default::default()
            },
            PrefixPrimerConfig {
                bypass_classes: vec![" ".to_owned()],
                ..Default::default()
            },
            PrefixPrimerConfig {
                bypass_classes: vec![" interactive".to_owned()],
                ..Default::default()
            },
            PrefixPrimerConfig {
                bypass_classes: vec!["interactive ".to_owned()],
                ..Default::default()
            },
        ] {
            assert!(cfg.validate().is_err(), "expected invalid config: {cfg:?}");
        }

        let err = serde_json::from_str::<PrefixPrimerConfig>(r#"{"not_a_field": 1}"#).unwrap_err();
        assert!(err.to_string().contains("not_a_field"));
    }
}
