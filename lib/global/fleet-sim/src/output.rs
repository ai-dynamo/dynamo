// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Simulation output, written as JSON.

use std::collections::BTreeMap;

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct RequestRecord {
    pub stream_id: String,
    pub tenant_id: String,
    pub client_region: String,
    pub model: String,
    pub session_id: Option<String>,
    pub ok: bool,
    pub status_code: Option<u16>,
    pub pool_id: Option<String>,
    pub pool_region: Option<String>,
    /// Virtual time the client sent the request.
    pub sent_at_ms: f64,
    pub ttft_ms: Option<f64>,
    pub itl_ms: Option<f64>,
    pub e2e_ms: Option<f64>,
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub egress_bytes: u64,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EventExecutionRecord {
    pub at_ms: f64,
    #[serde(rename = "type")]
    pub event_type: String,
    pub status: String,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RegionStats {
    pub affinity_hits: u64,
    pub affinity_misses: u64,
    pub affinity_creates: u64,
    pub affinity_moves: u64,
    pub affinity_refreshes: u64,
    pub affinity_conflicts: u64,
    pub affinity_failures: u64,
    pub affinity_timeouts: u64,
    pub affinity_skipped: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub per_replica_requests: Vec<u64>,
}

/// One replay of one pool: from spawn until it is retired, or the end.
#[derive(Debug, Clone, Serialize)]
pub struct PoolGenerationRecord {
    pub pool_id: String,
    pub generation: u64,
    pub started_ms: f64,
    /// When the router could first select it.
    pub joined_ms: f64,
    pub retired_ms: Option<f64>,
    pub requests: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct FleetSimOutput {
    pub records: Vec<RequestRecord>,
    pub router_stats_by_region: BTreeMap<String, RegionStats>,
    pub events: Vec<EventExecutionRecord>,
    pub pool_peaks: BTreeMap<String, u64>,
    pub pool_generations: Vec<PoolGenerationRecord>,
    pub total_egress_gb: f64,
    pub estimated_egress_cost_usd: f64,
    pub simulated_wall_ms: f64,
}
