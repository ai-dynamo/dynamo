// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Simulation input, read as JSON.

use serde::Deserialize;

use crate::engine::PoolEngineConfig;

#[derive(Debug, Clone, Deserialize)]
pub struct FleetSimConfig {
    pub duration_ms: f64,
    #[serde(default = "default_seed")]
    pub seed: u64,
    pub regions: Vec<String>,
    #[serde(default)]
    pub links: Vec<LinkConfig>,
    #[serde(default = "default_rtt")]
    pub default_rtt_ms: f64,
    #[serde(default = "default_bw")]
    pub default_bandwidth_gbps: f64,
    pub pools: Vec<PoolConfig>,
    #[serde(default = "default_replicas")]
    pub ingress_replicas_per_region: usize,
    pub routing: RoutingConfig,
    pub sessions: Vec<SessionConfig>,
    #[serde(default)]
    pub events: Vec<ScheduledEvent>,
    /// Tokens synthesized per entry of [`TurnConfig::prefix_hashes`].
    #[serde(default = "default_prefix_block_tokens")]
    pub prefix_block_tokens: usize,
    /// Lockstep quantum: pools advance together in windows of this length,
    /// and the router sees a pool's completions at the end of the window
    /// they fall in.
    #[serde(default = "default_sync_interval")]
    pub sync_interval_ms: f64,
    /// How long past `duration_ms` in-flight requests may run before the
    /// simulation stops and records them as incomplete.
    #[serde(default = "default_drain_limit")]
    pub drain_limit_ms: f64,
}

fn default_seed() -> u64 {
    42
}
fn default_rtt() -> f64 {
    60.0
}
fn default_bw() -> f64 {
    10.0
}
fn default_replicas() -> usize {
    1
}
fn default_prefix_block_tokens() -> usize {
    64
}
fn default_sync_interval() -> f64 {
    5.0
}
fn default_drain_limit() -> f64 {
    600_000.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct LinkConfig {
    pub from_region: String,
    pub to_region: String,
    pub rtt_ms: f64,
    #[serde(default)]
    pub jitter_ms: f64,
    #[serde(default = "default_bw")]
    pub bandwidth_gbps: f64,
    #[serde(default)]
    pub per_conn_mbps: Option<f64>,
    #[serde(default)]
    pub loss_rate: f64,
    #[serde(default)]
    pub egress_cost_per_gb: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PoolConfig {
    pub id: String,
    pub region: String,
    pub model: String,
    #[serde(default)]
    pub engine: PoolEngineConfig,
    /// Capacity the pool's Relay reports; defaults to
    /// `max_sequences * replicas`.
    #[serde(default)]
    pub max_concurrency: Option<u64>,
    #[serde(default = "default_relay_window")]
    pub relay_report_window_ms: u64,
}

fn default_relay_window() -> u64 {
    1000
}

#[derive(Debug, Clone, Deserialize)]
pub struct RoutingConfig {
    pub policy: String,
    #[serde(default = "default_headroom")]
    pub headroom_factor: f64,
    #[serde(default = "default_idle_ttl")]
    pub idle_ttl_sec: u64,
    #[serde(default)]
    pub cache_ttl_sec: Option<u64>,
    #[serde(default = "default_cache_cap")]
    pub cache_capacity: usize,
    #[serde(default = "default_breaker_failures")]
    pub breaker_failures: u32,
    #[serde(default = "default_breaker_cooldown")]
    pub breaker_cooldown_ms: u64,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    #[serde(default)]
    pub affinity_store: AffinityStoreConfig,
}

fn default_headroom() -> f64 {
    2.0
}
fn default_idle_ttl() -> u64 {
    300
}
fn default_cache_cap() -> usize {
    100_000
}
fn default_breaker_failures() -> u32 {
    5
}
fn default_breaker_cooldown() -> u64 {
    5000
}
fn default_timeout_ms() -> u64 {
    20
}

#[derive(Debug, Clone, Deserialize)]
pub struct AffinityStoreConfig {
    /// `memory`, `dynamodb`, or `dynamodb_mrec` (eventually consistent).
    #[serde(default = "default_store_kind")]
    pub kind: String,
    #[serde(default = "default_read_lat")]
    pub read_latency_ms: f64,
    #[serde(default = "default_write_lat")]
    pub write_latency_ms: f64,
    #[serde(default)]
    pub mrec_replication_lag_ms: f64,
}

fn default_store_kind() -> String {
    "memory".into()
}
fn default_read_lat() -> f64 {
    3.0
}
fn default_write_lat() -> f64 {
    8.0
}

impl Default for AffinityStoreConfig {
    fn default() -> Self {
        Self {
            kind: default_store_kind(),
            read_latency_ms: default_read_lat(),
            write_latency_ms: default_write_lat(),
            mrec_replication_lag_ms: 0.0,
        }
    }
}

/// A closed-loop session: each turn is sent once the previous one completes
/// and its `tool_wait_ms` elapses.
#[derive(Debug, Clone, Deserialize)]
pub struct SessionConfig {
    pub session_id: String,
    pub stream_id: String,
    pub tenant_id: String,
    #[serde(default)]
    pub credential_id: Option<String>,
    pub client_region: String,
    pub start_ms: f64,
    #[serde(default = "default_true")]
    pub use_session_header: bool,
    pub turns: Vec<TurnConfig>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct TurnConfig {
    pub model: String,
    pub input_tokens: usize,
    pub output_tokens: usize,
    /// Prompt block hashes; equal hashes become equal token blocks, so the
    /// pool's KV cache sees the shared prefix.
    #[serde(default)]
    pub prefix_hashes: Vec<u64>,
    #[serde(default)]
    pub tool_wait_ms: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ScheduledEvent {
    pub at_ms: f64,
    #[serde(default)]
    pub duration_ms: Option<f64>,
    #[serde(rename = "type")]
    pub event_type: String,
    #[serde(default)]
    pub pool_id: Option<String>,
    #[serde(default)]
    pub replicas: Option<usize>,
    #[serde(default)]
    pub from_region: Option<String>,
    #[serde(default)]
    pub to_region: Option<String>,
    #[serde(default)]
    pub override_rtt_ms: Option<f64>,
    #[serde(default)]
    pub override_bandwidth_gbps: Option<f64>,
    #[serde(default)]
    pub loss_rate: Option<f64>,
    #[serde(default)]
    pub region: Option<String>,
}
