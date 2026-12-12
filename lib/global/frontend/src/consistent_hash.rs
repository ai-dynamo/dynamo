// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CLI configuration for `--router-policy consistent-hash`.

use std::time::Duration;

use anyhow::{Result, bail};
use clap::Args;
use dynamo_global_router::{AdaptivePrefixConfig, ConsistentHashConfig};

#[derive(Args)]
pub(crate) struct ConsistentHashArgs {
    /// `consistent-hash`: maximum normalized Relay load (0..1+) before a key
    /// spills from its primary HRW pool to the next HRW pool.
    #[arg(
        long = "consistent-hash-bounded-load",
        env = "DYN_GLOBAL_CONSISTENT_HASH_BOUNDED_LOAD",
        default_value_t = 0.80
    )]
    bounded_load: f64,
    /// `consistent-hash`: proportional spillover multiplier over estimated
    /// prompt tokens when Relay reports `active_prefill_tokens` (0 disables).
    #[arg(
        long = "consistent-hash-prefill-spill-ratio",
        env = "DYN_GLOBAL_CONSISTENT_HASH_PREFILL_SPILL_RATIO",
        default_value_t = 2.5
    )]
    prefill_spill_ratio: f64,
    /// `consistent-hash`: load factor (>= 1) for local in-flight bounded-load
    /// fallback when Relay load reports are absent.
    #[arg(
        long = "consistent-hash-in-flight-factor",
        env = "DYN_GLOBAL_CONSISTENT_HASH_IN_FLIGHT_FACTOR",
        default_value_t = 1.25
    )]
    in_flight_factor: f64,
    /// `consistent-hash`: canonical prompt chunk size in bytes for adaptive
    /// prefix hashing.
    #[arg(
        long = "consistent-hash-chunk-bytes",
        env = "DYN_GLOBAL_CONSISTENT_HASH_CHUNK_BYTES",
        default_value_t = 4096,
        value_parser = clap::value_parser!(usize)
    )]
    chunk_bytes: usize,
    /// `consistent-hash`: maximum chunk depth inspected when locating shared
    /// prefix branch points (1 disables adaptive splitting).
    #[arg(
        long = "consistent-hash-max-depth",
        env = "DYN_GLOBAL_CONSISTENT_HASH_MAX_DEPTH",
        default_value_t = 160,
        value_parser = clap::value_parser!(u16).range(1..)
    )]
    max_depth: u16,
    /// `consistent-hash`: exponential-decay half-life in seconds for terminal
    /// traffic share tracking.
    #[arg(
        long = "consistent-hash-half-life-secs",
        env = "DYN_GLOBAL_CONSISTENT_HASH_HALF_LIFE_SECS",
        default_value_t = 30,
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    half_life_secs: u64,
    /// `consistent-hash`: minimum repeat rate (0..=1) at a candidate branch
    /// point required to commit an adaptive split.
    #[arg(
        long = "consistent-hash-min-reuse-rate",
        env = "DYN_GLOBAL_CONSISTENT_HASH_MIN_REUSE_RATE",
        default_value_t = 0.20
    )]
    min_reuse_rate: f64,
    /// `consistent-hash`: disable adaptive branch-point splitting and hash only
    /// the leading chunk.
    #[arg(
        long = "consistent-hash-disable-adaptive",
        env = "DYN_GLOBAL_CONSISTENT_HASH_DISABLE_ADAPTIVE",
        default_value_t = false
    )]
    disable_adaptive: bool,
}

impl ConsistentHashArgs {
    pub(crate) fn build(&self, region: Option<String>) -> Result<ConsistentHashConfig> {
        if !(self.bounded_load.is_finite() && self.bounded_load > 0.0) {
            bail!("--consistent-hash-bounded-load must be a positive finite number");
        }
        if !(self.prefill_spill_ratio.is_finite() && self.prefill_spill_ratio >= 0.0) {
            bail!("--consistent-hash-prefill-spill-ratio must be a non-negative finite number");
        }
        if !(self.in_flight_factor.is_finite() && self.in_flight_factor >= 1.0) {
            bail!("--consistent-hash-in-flight-factor must be at least 1");
        }
        if self.chunk_bytes < 64 {
            bail!("--consistent-hash-chunk-bytes must be at least 64");
        }
        if !(self.min_reuse_rate.is_finite() && (0.0..=1.0).contains(&self.min_reuse_rate)) {
            bail!("--consistent-hash-min-reuse-rate must be between 0 and 1");
        }
        Ok(ConsistentHashConfig {
            region,
            bounded_load_threshold: self.bounded_load,
            prefill_spill_ratio: self.prefill_spill_ratio,
            in_flight_load_factor: self.in_flight_factor,
            prefix: AdaptivePrefixConfig {
                enabled: !self.disable_adaptive,
                chunk_size: self.chunk_bytes,
                max_depth: self.max_depth,
                half_life: Duration::from_secs(self.half_life_secs),
                min_reuse_rate: self.min_reuse_rate,
                ..AdaptivePrefixConfig::default()
            },
            ..ConsistentHashConfig::default()
        })
    }
}
