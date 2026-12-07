// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic virtual-clock multi-DGD fleet simulator.
//!
//! Executes the production `dynamo-global-router` control plane
//! (`VirtualRouterGroup`, `PoolSignals`, `InFlightTracker`, `place_at`,
//! `headroom`, `StoreBackedSessionAffinity`, `Breaker`, and MREC
//! `VirtualAffinityBackend`) against:
//! - a shared inter-region network model (RTT, jitter, shared link bandwidth
//!   serialization queues, per-connection caps, loss, and egress accounting),
//! - per-pool serving + LRU prefix-cache KV engines (prefill/decode throughput,
//!   slot queueing, and KV block occupancy reported via delayed Relay windows),
//! - closed-loop multi-turn sessions, and
//! - scheduled perturbation events (`pool_outage`, `link_degrade`, `relay_drop`,
//!   `affinity_store_outage`, `traffic_spike`).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::io::{self, Read};
use std::sync::Arc;
use std::time::{Duration, Instant};

use dynamo_global_common::{PoolId, PoolKey};
use dynamo_global_router::affinity::{tenant_id, AffinityConfig, BreakerConfig};
use dynamo_global_router::virtual_clock::{
    VirtualAffinityBackend, VirtualAffinityOutcome, VirtualAffinityPolicy,
    VirtualAffinityStoreConfig, VirtualPolicy, VirtualRouterGroup,
};
use dynamo_global_router::{InFlightGuard, LoadReport, Pool, RelaySource, RoutingRequest};
use serde::{Deserialize, Serialize};
use url::Url;

#[derive(Debug, Deserialize)]
struct SimConfig {
    duration_ms: f64,
    #[serde(default = "default_seed")]
    seed: u64,
    regions: Vec<String>,
    #[serde(default)]
    links: Vec<SimLink>,
    #[serde(default = "default_rtt")]
    default_rtt_ms: f64,
    #[serde(default = "default_bw")]
    default_bandwidth_gbps: f64,
    pools: Vec<SimPoolConfig>,
    #[serde(default = "default_replicas")]
    ingress_replicas_per_region: usize,
    routing: SimRoutingConfig,
    sessions: Vec<SimSession>,
    #[serde(default)]
    events: Vec<SimScheduledEvent>,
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

#[derive(Debug, Clone, Deserialize)]
struct SimLink {
    from_region: String,
    to_region: String,
    rtt_ms: f64,
    #[serde(default)]
    jitter_ms: f64,
    #[serde(default = "default_bw")]
    bandwidth_gbps: f64,
    #[serde(default)]
    per_conn_mbps: Option<f64>,
    #[serde(default)]
    loss_rate: f64,
    #[serde(default)]
    egress_cost_per_gb: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct SimPoolConfig {
    id: String,
    region: String,
    model: String,
    workers: usize,
    max_concurrency: u64,
    kv_cache_blocks: u64,
    #[serde(default = "default_block_size")]
    block_size: usize,
    #[serde(default = "default_prefill_tps")]
    prefill_tok_per_s: f64,
    #[serde(default = "default_decode_tps")]
    decode_tok_per_s: f64,
    #[serde(default = "default_relay_window")]
    relay_report_window_ms: u64,
}

fn default_block_size() -> usize {
    64
}
fn default_prefill_tps() -> f64 {
    12_000.0
}
fn default_decode_tps() -> f64 {
    120.0
}
fn default_relay_window() -> u64 {
    1000
}

#[derive(Debug, Clone, Deserialize)]
struct SimRoutingConfig {
    policy: String,
    #[serde(default = "default_headroom")]
    headroom_factor: f64,
    #[serde(default = "default_idle_ttl")]
    idle_ttl_sec: u64,
    #[serde(default)]
    cache_ttl_sec: Option<u64>,
    #[serde(default = "default_cache_cap")]
    cache_capacity: usize,
    #[serde(default = "default_breaker_failures")]
    breaker_failures: u32,
    #[serde(default = "default_breaker_cooldown")]
    breaker_cooldown_ms: u64,
    #[serde(default = "default_timeout_ms")]
    timeout_ms: u64,
    #[serde(default)]
    affinity_store: SimAffinityStoreConfig,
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
struct SimAffinityStoreConfig {
    #[serde(default = "default_store_kind")]
    kind: String,
    #[serde(default = "default_read_lat")]
    read_latency_ms: f64,
    #[serde(default = "default_write_lat")]
    write_latency_ms: f64,
    #[serde(default)]
    mrec_replication_lag_ms: f64,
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

impl Default for SimAffinityStoreConfig {
    fn default() -> Self {
        Self {
            kind: default_store_kind(),
            read_latency_ms: default_read_lat(),
            write_latency_ms: default_write_lat(),
            mrec_replication_lag_ms: 0.0,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct SimSession {
    session_id: String,
    stream_id: String,
    tenant_id: String,
    #[serde(default)]
    credential_id: Option<String>,
    client_region: String,
    start_ms: f64,
    #[serde(default = "default_true")]
    use_session_header: bool,
    turns: Vec<SimTurn>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
struct SimTurn {
    model: String,
    input_tokens: usize,
    output_tokens: usize,
    #[serde(default)]
    prefix_hashes: Vec<u64>,
    #[serde(default)]
    tool_wait_ms: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct SimScheduledEvent {
    at_ms: f64,
    #[serde(default)]
    duration_ms: Option<f64>,
    #[serde(rename = "type")]
    event_type: String,
    #[serde(default)]
    pool_id: Option<String>,
    #[serde(default)]
    replicas: Option<usize>,
    #[serde(default)]
    from_region: Option<String>,
    #[serde(default)]
    to_region: Option<String>,
    #[serde(default)]
    override_rtt_ms: Option<f64>,
    #[serde(default)]
    override_bandwidth_gbps: Option<f64>,
    #[serde(default)]
    loss_rate: Option<f64>,
    #[serde(default)]
    region: Option<String>,
}

#[derive(Debug, Serialize)]
struct SimRequestRecord {
    stream_id: String,
    tenant_id: String,
    client_region: String,
    model: String,
    session_id: Option<String>,
    ok: bool,
    status_code: Option<u16>,
    pool_id: Option<String>,
    pool_region: Option<String>,
    ttft_ms: Option<f64>,
    itl_ms: Option<f64>,
    e2e_ms: Option<f64>,
    input_tokens: usize,
    output_tokens: usize,
    egress_bytes: u64,
    error: Option<String>,
}

#[derive(Debug, Serialize)]
struct SimEventExecutionRecord {
    at_ms: f64,
    #[serde(rename = "type")]
    event_type: String,
    status: String,
    reason: Option<String>,
}

#[derive(Debug, Serialize)]
struct SimRegionStats {
    affinity_hits: u64,
    affinity_misses: u64,
    affinity_creates: u64,
    affinity_moves: u64,
    affinity_refreshes: u64,
    affinity_conflicts: u64,
    affinity_failures: u64,
    affinity_timeouts: u64,
    affinity_skipped: u64,
    cache_hits: u64,
    cache_misses: u64,
    per_replica_requests: Vec<u64>,
}

#[derive(Debug, Serialize)]
struct SimOutput {
    records: Vec<SimRequestRecord>,
    router_stats_by_region: BTreeMap<String, SimRegionStats>,
    events: Vec<SimEventExecutionRecord>,
    pool_peaks: BTreeMap<String, u64>,
    total_egress_gb: f64,
    estimated_egress_cost_usd: f64,
    simulated_wall_ms: f64,
}

/// Deterministic xorshift64* PRNG so virtual runs are 100% reproducible.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed.max(1) }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
}

/// Runtime state of a simulated link (including shared bandwidth serialization queue).
struct LinkState {
    base_rtt_ms: f64,
    jitter_ms: f64,
    base_bandwidth_gbps: f64,
    per_conn_mbps: Option<f64>,
    base_loss_rate: f64,
    egress_cost_per_gb: f64,
    // Dynamic degradation overrides
    override_rtt_ms: Option<f64>,
    override_bandwidth_gbps: Option<f64>,
    override_loss_rate: Option<f64>,
    // Shared link busy-until timestamp for bandwidth queueing
    busy_until_ms: f64,
}

impl LinkState {
    fn effective_rtt_ms(&self) -> f64 {
        self.override_rtt_ms.unwrap_or(self.base_rtt_ms)
    }

    fn effective_bandwidth_bps(&self) -> f64 {
        let bw_gbps = self
            .override_bandwidth_gbps
            .unwrap_or(self.base_bandwidth_gbps)
            .max(0.001);
        let shared = bw_gbps * 1e9;
        match self.per_conn_mbps {
            Some(cap_mbps) => shared.min(cap_mbps.max(0.1) * 1e6),
            None => shared,
        }
    }

    fn effective_loss(&self) -> f64 {
        self.override_loss_rate.unwrap_or(self.base_loss_rate)
    }

    /// Transmit `bytes` over this directional link at `now_ms`.
    /// Returns `(one_way_delay_ms, dropped, egress_cost_usd)`.
    fn transmit(&mut self, now_ms: f64, bytes: u64, rng: &mut Rng) -> (f64, bool, f64) {
        if self.effective_loss() > 0.0 && rng.next_f64() < self.effective_loss() {
            return (self.effective_rtt_ms() * 0.5, true, 0.0);
        }
        let jitter = if self.jitter_ms > 0.0 {
            (rng.next_f64() * 2.0 - 1.0) * self.jitter_ms
        } else {
            0.0
        };
        let prop_ms = (self.effective_rtt_ms() * 0.5 + jitter).max(0.05);
        let bits = (bytes as f64) * 8.0;
        let ser_ms = (bits / self.effective_bandwidth_bps()) * 1000.0;
        let queue_start = self.busy_until_ms.max(now_ms);
        let queue_wait_ms = queue_start - now_ms;
        self.busy_until_ms = queue_start + ser_ms;
        let cost = (bytes as f64 / (1024.0 * 1024.0 * 1024.0)) * self.egress_cost_per_gb;
        (prop_ms + queue_wait_ms + ser_ms, false, cost)
    }
}

/// Per-pool simulated serving & KV prefix-cache state.
struct PoolSimState {
    cfg: SimPoolConfig,
    pool: Pool,
    healthy: bool,
    relay_suppressed: bool,
    in_flight: u64,
    generating: u64,
    peak_in_flight: u64,
    /// Per-worker next-free timestamps for FCFS slot queueing.
    slot_free_at_ms: Vec<f64>,
    /// LRU prefix block cache: `hash -> last_used_ms`.
    cached_blocks: HashMap<u64, f64>,
    /// Currently active KV blocks held by in-flight requests.
    active_kv_blocks: u64,
}

impl PoolSimState {
    fn new(cfg: SimPoolConfig) -> Self {
        let key = PoolKey::new(&cfg.region, "dynamo", &cfg.id)
            .unwrap_or_else(|_| PoolKey::new("sim", "dynamo", "pool").unwrap());
        let frontends = (0..cfg.workers.max(1))
            .map(|i| Url::parse(&format!("http://{}-{i}:8000", cfg.id.replace('/', "-"))).unwrap())
            .collect();
        let pool = Pool::new(&key, &cfg.model, &cfg.region, frontends);
        let total_slots = (cfg.max_concurrency as usize).max(1);
        Self {
            cfg,
            pool,
            healthy: true,
            relay_suppressed: false,
            in_flight: 0,
            generating: 0,
            peak_in_flight: 0,
            slot_free_at_ms: vec![0.0; total_slots],
            cached_blocks: HashMap::new(),
            active_kv_blocks: 0,
        }
    }

    fn prefix_cache_hit_tokens(&mut self, turn: &SimTurn, now_ms: f64) -> usize {
        if turn.prefix_hashes.is_empty() {
            return 0;
        }
        let mut hit_blocks = 0usize;
        for h in &turn.prefix_hashes {
            if let Some(ts) = self.cached_blocks.get_mut(h) {
                *ts = now_ms;
                hit_blocks += 1;
            } else {
                break;
            }
        }
        // Insert all prefix hashes into cache, evicting oldest if over kv_cache_blocks.
        for h in &turn.prefix_hashes {
            self.cached_blocks.insert(*h, now_ms);
        }
        let cap = self.cfg.kv_cache_blocks as usize;
        if self.cached_blocks.len() > cap && cap > 0 {
            let overflow = self.cached_blocks.len() - cap;
            let mut entries: Vec<(u64, f64)> =
                self.cached_blocks.iter().map(|(&k, &t)| (k, t)).collect();
            entries.sort_by(|a, b| a.1.total_cmp(&b.1));
            for (k, _) in entries.into_iter().take(overflow) {
                self.cached_blocks.remove(&k);
            }
        }
        (hit_blocks * self.cfg.block_size).min(turn.input_tokens)
    }

    /// Admit a request at `arrive_ms`, returning `(ttft_ms, itl_ms, total_service_ms, kv_blocks_held)`.
    fn admit_request(&mut self, arrive_ms: f64, turn: &SimTurn) -> (f64, f64, f64, u64) {
        self.in_flight += 1;
        self.peak_in_flight = self.peak_in_flight.max(self.in_flight);

        // Pick earliest-free concurrency slot (FCFS queueing when saturated).
        let (slot_idx, slot_ready) = self
            .slot_free_at_ms
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, &t)| (i, t))
            .unwrap_or((0, arrive_ms));
        let start_ms = slot_ready.max(arrive_ms);
        let queue_wait_ms = start_ms - arrive_ms;

        // Prefix-cache hit reduces uncached prefill work!
        let cached_toks = self.prefix_cache_hit_tokens(turn, start_ms);
        let uncached_toks = turn.input_tokens.saturating_sub(cached_toks).max(1);

        // Contention slowdown when many concurrent requests share the GPU pool.
        let conc_pressure =
            1.0 + 0.35 * ((self.in_flight as f64) / (self.cfg.max_concurrency.max(1) as f64));
        let prefill_ms =
            (uncached_toks as f64 / self.cfg.prefill_tok_per_s.max(100.0)) * 1000.0 * conc_pressure;
        let decode_tps_per_req = (self.cfg.decode_tok_per_s / conc_pressure).max(5.0);
        let itl_ms = 1000.0 / decode_tps_per_req;
        let decode_ms = itl_ms * (turn.output_tokens.max(1) as f64);

        let ttft_ms = queue_wait_ms + prefill_ms + itl_ms;
        let total_ms = queue_wait_ms + prefill_ms + decode_ms;
        self.slot_free_at_ms[slot_idx] = arrive_ms + total_ms;

        let kv_blocks =
            ((turn.input_tokens + turn.output_tokens).div_ceil(self.cfg.block_size.max(1))) as u64;
        self.active_kv_blocks = self
            .active_kv_blocks
            .saturating_add(kv_blocks)
            .min(self.cfg.kv_cache_blocks);
        self.generating += 1;

        (ttft_ms, itl_ms, total_ms, kv_blocks)
    }

    fn complete_request(&mut self, kv_blocks: u64) {
        self.in_flight = self.in_flight.saturating_sub(1);
        self.generating = self.generating.saturating_sub(1);
        self.active_kv_blocks = self.active_kv_blocks.saturating_sub(kv_blocks);
    }

    fn load_report(&self) -> LoadReport {
        LoadReport {
            in_flight: self.in_flight,
            generating: self.generating,
            max_concurrency: Some(self.cfg.max_concurrency.max(1)),
            window: Duration::from_millis(self.cfg.relay_report_window_ms.max(50)),
        }
    }
}

#[derive(Debug)]
enum EventKind {
    SessionTurn {
        session_idx: usize,
        turn_idx: usize,
    },
    RequestComplete {
        req_id: u64,
    },
    RelayTick {
        pool_idx: usize,
    },
    DeliverRelayReport {
        target_region: String,
        pool_id: PoolId,
        source: RelaySource,
        load: LoadReport,
        kv_used: u64,
        kv_total: u64,
        window: Duration,
    },
    StartPerturbation {
        event_idx: usize,
    },
    EndPerturbation {
        event_idx: usize,
    },
}

struct SimEvent {
    at_ms: f64,
    seq: u64,
    kind: EventKind,
}

impl PartialEq for SimEvent {
    fn eq(&self, other: &Self) -> bool {
        self.at_ms == other.at_ms && self.seq == other.seq
    }
}
impl Eq for SimEvent {}
impl PartialOrd for SimEvent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for SimEvent {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap order: smaller timestamp first, then smaller seq.
        other
            .at_ms
            .total_cmp(&self.at_ms)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

struct InFlightRequest {
    session_idx: usize,
    turn_idx: usize,
    pool_idx: usize,
    kv_blocks: u64,
    record: SimRequestRecord,
    _guard: InFlightGuard,
}

fn build_policy(cfg: &SimRoutingConfig) -> VirtualPolicy {
    match cfg.policy.as_str() {
        "round_robin" => VirtualPolicy::RoundRobin,
        "least_in_flight" => VirtualPolicy::LeastInFlight,
        _ => VirtualPolicy::Affinity(VirtualAffinityPolicy {
            headroom_factor: cfg.headroom_factor,
            idle_ttl: Duration::from_secs(cfg.idle_ttl_sec.max(1)),
            cache_ttl: cfg.cache_ttl_sec.map(|s| Duration::from_secs(s.max(1))),
            cache_capacity: cfg.cache_capacity.max(1),
            config: AffinityConfig {
                scope: "gym-virtual".into(),
                policy: "headroom-v1".into(),
                timeout: Duration::from_millis(cfg.timeout_ms.max(1)),
                breaker: BreakerConfig {
                    failures: cfg.breaker_failures.max(1),
                    cooldown: Duration::from_millis(cfg.breaker_cooldown_ms.max(1)),
                },
            },
        }),
    }
}

fn update_router_rtts(
    routers: &HashMap<String, VirtualRouterGroup>,
    links: &HashMap<(String, String), LinkState>,
    regions: &[String],
    default_rtt_ms: f64,
) {
    for (src_region, group) in routers {
        let mut rtts = HashMap::new();
        for dst_region in regions {
            if dst_region == src_region {
                continue;
            }
            let rtt_ms = links
                .get(&(src_region.clone(), dst_region.clone()))
                .map(|l| l.effective_rtt_ms())
                .unwrap_or(default_rtt_ms);
            rtts.insert(
                dst_region.clone(),
                Duration::from_secs_f64((rtt_ms / 1000.0).max(0.0)),
            );
        }
        group.set_region_round_trips(rtts);
    }
}

fn run_simulation(config: SimConfig) -> SimOutput {
    let wall_start = Instant::now();
    let mut rng = Rng::new(config.seed);

    // 1) Initialize links (symmetric fallback if only one direction is specified).
    let mut links: HashMap<(String, String), LinkState> = HashMap::new();
    for l in &config.links {
        let state = LinkState {
            base_rtt_ms: l.rtt_ms,
            jitter_ms: l.jitter_ms,
            base_bandwidth_gbps: l.bandwidth_gbps,
            per_conn_mbps: l.per_conn_mbps,
            base_loss_rate: l.loss_rate,
            egress_cost_per_gb: l.egress_cost_per_gb,
            override_rtt_ms: None,
            override_bandwidth_gbps: None,
            override_loss_rate: None,
            busy_until_ms: 0.0,
        };
        links.insert((l.from_region.clone(), l.to_region.clone()), state);
    }
    // Add symmetric reverse links where not explicitly specified.
    for l in &config.links {
        links
            .entry((l.to_region.clone(), l.from_region.clone()))
            .or_insert(LinkState {
                base_rtt_ms: l.rtt_ms,
                jitter_ms: l.jitter_ms,
                base_bandwidth_gbps: l.bandwidth_gbps,
                per_conn_mbps: l.per_conn_mbps,
                base_loss_rate: l.loss_rate,
                egress_cost_per_gb: l.egress_cost_per_gb,
                override_rtt_ms: None,
                override_bandwidth_gbps: None,
                override_loss_rate: None,
                busy_until_ms: 0.0,
            });
    }

    // Ensure every pair of distinct regions has a link entry using default_rtt_ms / default_bandwidth_gbps.
    for r1 in &config.regions {
        for r2 in &config.regions {
            if r1 == r2 {
                continue;
            }
            links.entry((r1.clone(), r2.clone())).or_insert(LinkState {
                base_rtt_ms: config.default_rtt_ms,
                jitter_ms: 0.0,
                base_bandwidth_gbps: config.default_bandwidth_gbps,
                per_conn_mbps: None,
                base_loss_rate: 0.0,
                egress_cost_per_gb: 0.0,
                override_rtt_ms: None,
                override_bandwidth_gbps: None,
                override_loss_rate: None,
                busy_until_ms: 0.0,
            });
        }
    }

    // 2) Initialize pools.
    let mut pools: Vec<PoolSimState> = config.pools.into_iter().map(PoolSimState::new).collect();
    let pool_idx_by_id: HashMap<String, usize> = pools
        .iter()
        .enumerate()
        .map(|(i, p)| (p.cfg.id.clone(), i))
        .collect();
    let pool_idx_by_pool_id: HashMap<PoolId, usize> = pools
        .iter()
        .enumerate()
        .map(|(i, p)| (p.pool.id.clone(), i))
        .collect();

    // 3) Initialize production dynamo-global-router VirtualRouterGroups & VirtualAffinityBackend.
    let strongly_consistent = config.routing.affinity_store.kind != "dynamodb_mrec";
    let backend = VirtualAffinityBackend::new(
        VirtualAffinityStoreConfig {
            read_latency_ms: config.routing.affinity_store.read_latency_ms,
            write_latency_ms: config.routing.affinity_store.write_latency_ms,
            mrec_replication_lag_ms: config.routing.affinity_store.mrec_replication_lag_ms,
            strongly_consistent,
        },
        config.regions.clone(),
    );
    let policy = build_policy(&config.routing);

    let mut all_regions: HashSet<String> = config.regions.iter().cloned().collect();
    for s in &config.sessions {
        all_regions.insert(s.client_region.clone());
    }
    for p in &pools {
        all_regions.insert(p.cfg.region.clone());
    }
    let regions_vec: Vec<String> = {
        let mut v: Vec<String> = all_regions.into_iter().collect();
        v.sort();
        v
    };

    let mut routers: HashMap<String, VirtualRouterGroup> = HashMap::new();
    for reg in &regions_vec {
        routers.insert(
            reg.clone(),
            VirtualRouterGroup::new(
                reg.clone(),
                config.ingress_replicas_per_region.max(1),
                policy.clone(),
                Some(Arc::clone(&backend)),
            ),
        );
    }
    update_router_rtts(&routers, &links, &regions_vec, config.default_rtt_ms);

    // Seed initial Relay load reports at t=0 so pools start with known 0% occupancy.
    for (p_idx, p) in pools.iter().enumerate() {
        let source = RelaySource {
            runtime_id: (p_idx + 1) as u64,
            incarnation: 1,
        };
        let report = p.load_report();
        for group in routers.values() {
            group.broadcast_load_report(&p.pool.id, source, report, 0.0);
            group.broadcast_kv_report(
                &p.pool.id,
                source,
                0,
                p.cfg.kv_cache_blocks.max(1),
                report.window,
                0.0,
            );
        }
    }

    // 4) Seed event queue.
    let mut heap: BinaryHeap<SimEvent> = BinaryHeap::new();
    let mut next_seq: u64 = 1;
    let mut push = |heap: &mut BinaryHeap<SimEvent>, at_ms: f64, kind: EventKind| {
        let seq = next_seq;
        next_seq += 1;
        heap.push(SimEvent { at_ms, seq, kind });
    };

    let sessions = config.sessions;
    for (s_idx, s) in sessions.iter().enumerate() {
        if !s.turns.is_empty() && s.start_ms <= config.duration_ms {
            push(
                &mut heap,
                s.start_ms.max(0.0),
                EventKind::SessionTurn {
                    session_idx: s_idx,
                    turn_idx: 0,
                },
            );
        }
    }

    for (p_idx, p) in pools.iter().enumerate() {
        let first_tick = p.cfg.relay_report_window_ms.max(50) as f64;
        if first_tick <= config.duration_ms {
            push(
                &mut heap,
                first_tick,
                EventKind::RelayTick { pool_idx: p_idx },
            );
        }
    }

    let scheduled_events = config.events;
    for (e_idx, ev) in scheduled_events.iter().enumerate() {
        if ev.at_ms <= config.duration_ms {
            push(
                &mut heap,
                ev.at_ms.max(0.0),
                EventKind::StartPerturbation { event_idx: e_idx },
            );
            if let Some(dur) = ev.duration_ms {
                let end_ms = ev.at_ms + dur;
                if dur > 0.0 && end_ms <= config.duration_ms + 1.0 {
                    push(
                        &mut heap,
                        end_ms,
                        EventKind::EndPerturbation { event_idx: e_idx },
                    );
                }
            }
        }
    }

    // 5) Main discrete-event simulation loop.
    let mut records: Vec<SimRequestRecord> = Vec::new();
    let mut executed_events: Vec<SimEventExecutionRecord> = Vec::new();
    let mut in_flight_reqs: HashMap<u64, InFlightRequest> = HashMap::new();
    let mut next_req_id: u64 = 1;
    let mut total_egress_bytes: u64 = 0;
    let mut total_egress_cost_usd: f64 = 0.0;

    while let Some(evt) = heap.pop() {
        let now_ms = evt.at_ms;
        match evt.kind {
            EventKind::RelayTick { pool_idx } => {
                if now_ms > config.duration_ms {
                    continue;
                }
                let p = &pools[pool_idx];
                let window_ms = p.cfg.relay_report_window_ms.max(50) as f64;
                if p.healthy && !p.relay_suppressed {
                    let source = RelaySource {
                        runtime_id: (pool_idx + 1) as u64,
                        incarnation: 1,
                    };
                    let report = p.load_report();
                    let kv_used = p.active_kv_blocks;
                    let kv_total = p.cfg.kv_cache_blocks.max(1);
                    let src_region = p.cfg.region.clone();
                    for dst_region in &regions_vec {
                        let prop_ms = if *dst_region == src_region {
                            0.5
                        } else {
                            links
                                .get(&(src_region.clone(), dst_region.clone()))
                                .map(|l| l.effective_rtt_ms() * 0.5)
                                .unwrap_or(config.default_rtt_ms * 0.5)
                        };
                        push(
                            &mut heap,
                            now_ms + prop_ms,
                            EventKind::DeliverRelayReport {
                                target_region: dst_region.clone(),
                                pool_id: p.pool.id.clone(),
                                source,
                                load: report,
                                kv_used,
                                kv_total,
                                window: report.window,
                            },
                        );
                    }
                }
                if now_ms + window_ms <= config.duration_ms {
                    push(
                        &mut heap,
                        now_ms + window_ms,
                        EventKind::RelayTick { pool_idx },
                    );
                }
            }
            EventKind::DeliverRelayReport {
                target_region,
                pool_id,
                source,
                load,
                kv_used,
                kv_total,
                window,
            } => {
                if let Some(group) = routers.get(&target_region) {
                    group.broadcast_load_report(&pool_id, source, load, now_ms);
                    group.broadcast_kv_report(&pool_id, source, kv_used, kv_total, window, now_ms);
                }
            }
            EventKind::StartPerturbation { event_idx } => {
                let ev = &scheduled_events[event_idx];
                match ev.event_type.as_str() {
                    "pool_outage" => {
                        if let Some(pid) = &ev.pool_id {
                            if let Some(&p_idx) = pool_idx_by_id.get(pid) {
                                pools[p_idx].healthy = false;
                                let pool_id = pools[p_idx].pool.id.clone();
                                for group in routers.values() {
                                    group.forget_pool(&pool_id);
                                }
                                executed_events.push(SimEventExecutionRecord {
                                    at_ms: now_ms,
                                    event_type: ev.event_type.clone(),
                                    status: "executed".into(),
                                    reason: Some(format!("took pool {pid} offline")),
                                });
                            }
                        }
                    }
                    "pool_restore" => {
                        if let Some(pid) = &ev.pool_id {
                            if let Some(&p_idx) = pool_idx_by_id.get(pid) {
                                pools[p_idx].healthy = true;
                                executed_events.push(SimEventExecutionRecord {
                                    at_ms: now_ms,
                                    event_type: ev.event_type.clone(),
                                    status: "executed".into(),
                                    reason: Some(format!("restored pool {pid}")),
                                });
                            }
                        }
                    }
                    "pool_scale" => {
                        if let Some(pid) = &ev.pool_id {
                            if let Some(&p_idx) = pool_idx_by_id.get(pid) {
                                let new_replicas = ev.replicas.unwrap_or(1);
                                if new_replicas == 0 {
                                    pools[p_idx].healthy = false;
                                } else {
                                    let old_w = pools[p_idx].cfg.workers.max(1) as f64;
                                    let scale = (new_replicas as f64) / old_w;
                                    pools[p_idx].cfg.workers = new_replicas;
                                    let new_cap =
                                        ((pools[p_idx].cfg.max_concurrency as f64 * scale).round()
                                            as u64)
                                            .max(1);
                                    pools[p_idx].cfg.max_concurrency = new_cap;
                                    pools[p_idx]
                                        .slot_free_at_ms
                                        .resize(new_cap as usize, now_ms);
                                    pools[p_idx].healthy = true;
                                }
                                executed_events.push(SimEventExecutionRecord {
                                    at_ms: now_ms,
                                    event_type: ev.event_type.clone(),
                                    status: "executed".into(),
                                    reason: Some(format!(
                                        "scaled pool {pid} to {new_replicas} replicas"
                                    )),
                                });
                            }
                        }
                    }
                    "link_degrade" => {
                        if let (Some(from_r), Some(to_r)) = (&ev.from_region, &ev.to_region) {
                            for pair in [
                                (from_r.clone(), to_r.clone()),
                                (to_r.clone(), from_r.clone()),
                            ] {
                                if let Some(link) = links.get_mut(&pair) {
                                    if let Some(rtt) = ev.override_rtt_ms {
                                        link.override_rtt_ms = Some(rtt);
                                    }
                                    if let Some(bw) = ev.override_bandwidth_gbps {
                                        link.override_bandwidth_gbps = Some(bw);
                                    }
                                    link.override_loss_rate = ev.loss_rate;
                                }
                            }
                            update_router_rtts(
                                &routers,
                                &links,
                                &regions_vec,
                                config.default_rtt_ms,
                            );
                            executed_events.push(SimEventExecutionRecord {
                                at_ms: now_ms,
                                event_type: ev.event_type.clone(),
                                status: "executed".into(),
                                reason: Some(format!("degraded link {from_r}<->{to_r}")),
                            });
                        }
                    }
                    "relay_drop" => {
                        if let Some(pid) = &ev.pool_id {
                            if let Some(&p_idx) = pool_idx_by_id.get(pid) {
                                pools[p_idx].relay_suppressed = true;
                                executed_events.push(SimEventExecutionRecord {
                                    at_ms: now_ms,
                                    event_type: ev.event_type.clone(),
                                    status: "executed".into(),
                                    reason: Some(format!("suppressed Relay reports from {pid}")),
                                });
                            }
                        }
                    }
                    "affinity_store_outage" => {
                        backend.set_outage(ev.region.as_deref(), true);
                        executed_events.push(SimEventExecutionRecord {
                            at_ms: now_ms,
                            event_type: ev.event_type.clone(),
                            status: "executed".into(),
                            reason: Some(format!(
                                "injected affinity store outage in {:?}",
                                ev.region
                            )),
                        });
                    }
                    other => {
                        executed_events.push(SimEventExecutionRecord {
                            at_ms: now_ms,
                            event_type: other.into(),
                            status: "skipped".into(),
                            reason: Some("unknown event type".into()),
                        });
                    }
                }
            }
            EventKind::EndPerturbation { event_idx } => {
                let ev = &scheduled_events[event_idx];
                match ev.event_type.as_str() {
                    "pool_outage" => {
                        if let Some(pid) = &ev.pool_id {
                            if let Some(&p_idx) = pool_idx_by_id.get(pid) {
                                pools[p_idx].healthy = true;
                            }
                        }
                    }
                    "link_degrade" => {
                        if let (Some(from_r), Some(to_r)) = (&ev.from_region, &ev.to_region) {
                            for pair in [
                                (from_r.clone(), to_r.clone()),
                                (to_r.clone(), from_r.clone()),
                            ] {
                                if let Some(link) = links.get_mut(&pair) {
                                    link.override_rtt_ms = None;
                                    link.override_bandwidth_gbps = None;
                                    link.override_loss_rate = None;
                                }
                            }
                            update_router_rtts(
                                &routers,
                                &links,
                                &regions_vec,
                                config.default_rtt_ms,
                            );
                        }
                    }
                    "relay_drop" => {
                        if let Some(pid) = &ev.pool_id {
                            if let Some(&p_idx) = pool_idx_by_id.get(pid) {
                                pools[p_idx].relay_suppressed = false;
                            }
                        }
                    }
                    "affinity_store_outage" => {
                        backend.set_outage(ev.region.as_deref(), false);
                    }
                    _ => {}
                }
            }
            EventKind::SessionTurn {
                session_idx,
                turn_idx,
            } => {
                if now_ms > config.duration_ms {
                    continue;
                }
                let sess = &sessions[session_idx];
                let turn = &sess.turns[turn_idx];

                // Build eligible healthy candidate pools for this model.
                let candidates: Vec<&Pool> = pools
                    .iter()
                    .filter(|p| p.healthy && p.cfg.model == turn.model)
                    .map(|p| &p.pool)
                    .collect();

                let tenant_hash = tenant_id(sess.credential_id.as_deref());
                let req_session = sess.use_session_header.then_some(sess.session_id.as_str());
                let routing_req = RoutingRequest::new(&turn.model)
                    .with_session(req_session)
                    .with_tenant(&tenant_hash);

                let group = &routers[&sess.client_region];
                let Some(decision) = group.select_at(now_ms, &routing_req, &candidates) else {
                    records.push(SimRequestRecord {
                        stream_id: sess.stream_id.clone(),
                        tenant_id: sess.tenant_id.clone(),
                        client_region: sess.client_region.clone(),
                        model: turn.model.clone(),
                        session_id: Some(sess.session_id.clone()),
                        ok: false,
                        status_code: Some(503),
                        pool_id: None,
                        pool_region: None,
                        ttft_ms: None,
                        itl_ms: None,
                        e2e_ms: Some(1.0),
                        input_tokens: turn.input_tokens,
                        output_tokens: 0,
                        egress_bytes: 0,
                        error: Some("no healthy candidate pool".into()),
                    });
                    continue;
                };

                let _ = decision.affinity_outcome == VirtualAffinityOutcome::Hit;
                let p_idx = pool_idx_by_pool_id[&decision.pool_id];
                let pool_cfg_id = pools[p_idx].cfg.id.clone();
                let pool_region = pools[p_idx].cfg.region.clone();

                // Estimate wire bytes (prompt ~4 bytes/tok + JSON overhead, output ~5 bytes/tok SSE).
                let req_bytes = (turn.input_tokens as u64) * 4 + 256;
                let resp_bytes = (turn.output_tokens as u64) * 5 + 256;

                let (net_out_ms, dropped_out, cost_out) = if sess.client_region == pool_region {
                    (0.5, false, 0.0)
                } else if let Some(link) =
                    links.get_mut(&(sess.client_region.clone(), pool_region.clone()))
                {
                    link.transmit(now_ms + decision.affinity_overhead_ms, req_bytes, &mut rng)
                } else {
                    (config.default_rtt_ms * 0.5, false, 0.0)
                };

                if dropped_out {
                    records.push(SimRequestRecord {
                        stream_id: sess.stream_id.clone(),
                        tenant_id: sess.tenant_id.clone(),
                        client_region: sess.client_region.clone(),
                        model: turn.model.clone(),
                        session_id: Some(sess.session_id.clone()),
                        ok: false,
                        status_code: Some(502),
                        pool_id: Some(pool_cfg_id),
                        pool_region: Some(pool_region),
                        ttft_ms: None,
                        itl_ms: None,
                        e2e_ms: Some(decision.affinity_overhead_ms + net_out_ms),
                        input_tokens: turn.input_tokens,
                        output_tokens: 0,
                        egress_bytes: 0,
                        error: Some("network packet loss on outbound hop".into()),
                    });
                    drop(decision.in_flight_guard);
                    continue;
                }

                let arrive_at_pool_ms = now_ms + decision.affinity_overhead_ms + net_out_ms;
                let (pool_ttft_ms, itl_ms, pool_total_ms, kv_blocks) =
                    pools[p_idx].admit_request(arrive_at_pool_ms, turn);

                let (net_back_ms, dropped_back, cost_back) = if sess.client_region == pool_region {
                    (0.5, false, 0.0)
                } else if let Some(link) =
                    links.get_mut(&(pool_region.clone(), sess.client_region.clone()))
                {
                    link.transmit(arrive_at_pool_ms + pool_ttft_ms, resp_bytes, &mut rng)
                } else {
                    (config.default_rtt_ms * 0.5, false, 0.0)
                };

                let egress_bytes = if sess.client_region != pool_region {
                    req_bytes + resp_bytes
                } else {
                    0
                };
                total_egress_bytes += egress_bytes;
                total_egress_cost_usd += cost_out + cost_back;

                let total_ttft_ms =
                    decision.affinity_overhead_ms + net_out_ms + pool_ttft_ms + net_back_ms;
                let total_e2e_ms =
                    decision.affinity_overhead_ms + net_out_ms + pool_total_ms + net_back_ms;

                let record = if dropped_back {
                    SimRequestRecord {
                        stream_id: sess.stream_id.clone(),
                        tenant_id: sess.tenant_id.clone(),
                        client_region: sess.client_region.clone(),
                        model: turn.model.clone(),
                        session_id: Some(sess.session_id.clone()),
                        ok: false,
                        status_code: Some(502),
                        pool_id: Some(pool_cfg_id),
                        pool_region: Some(pool_region),
                        ttft_ms: None,
                        itl_ms: None,
                        e2e_ms: Some(total_e2e_ms),
                        input_tokens: turn.input_tokens,
                        output_tokens: 0,
                        egress_bytes,
                        error: Some("network packet loss on return hop".into()),
                    }
                } else {
                    SimRequestRecord {
                        stream_id: sess.stream_id.clone(),
                        tenant_id: sess.tenant_id.clone(),
                        client_region: sess.client_region.clone(),
                        model: turn.model.clone(),
                        session_id: Some(sess.session_id.clone()),
                        ok: true,
                        status_code: Some(200),
                        pool_id: Some(pool_cfg_id),
                        pool_region: Some(pool_region),
                        ttft_ms: Some(total_ttft_ms),
                        itl_ms: Some(itl_ms),
                        e2e_ms: Some(total_e2e_ms),
                        input_tokens: turn.input_tokens,
                        output_tokens: turn.output_tokens,
                        egress_bytes,
                        error: None,
                    }
                };

                let req_id = next_req_id;
                next_req_id += 1;
                in_flight_reqs.insert(
                    req_id,
                    InFlightRequest {
                        session_idx,
                        turn_idx,
                        pool_idx: p_idx,
                        kv_blocks,
                        record,
                        _guard: decision.in_flight_guard,
                    },
                );
                push(
                    &mut heap,
                    now_ms + total_e2e_ms,
                    EventKind::RequestComplete { req_id },
                );
            }
            EventKind::RequestComplete { req_id } => {
                let Some(mut inflight) = in_flight_reqs.remove(&req_id) else {
                    continue;
                };
                let pool = &mut pools[inflight.pool_idx];
                pool.complete_request(inflight.kv_blocks);
                // If pool died mid-request, mark request as 503 error!
                if !pool.healthy && inflight.record.ok {
                    inflight.record.ok = false;
                    inflight.record.status_code = Some(503);
                    inflight.record.error = Some("pool outage during in-flight generation".into());
                }
                let ok = inflight.record.ok;
                let s_idx = inflight.session_idx;
                let t_idx = inflight.turn_idx;
                records.push(inflight.record);
                // Guard drops here, decrementing the replica's InFlightTracker.
                drop(inflight._guard);

                // Closed-loop: schedule next turn after tool_wait_ms!
                if ok && t_idx + 1 < sessions[s_idx].turns.len() {
                    let next_at = now_ms + sessions[s_idx].turns[t_idx].tool_wait_ms.max(0.0);
                    if next_at <= config.duration_ms {
                        push(
                            &mut heap,
                            next_at,
                            EventKind::SessionTurn {
                                session_idx: s_idx,
                                turn_idx: t_idx + 1,
                            },
                        );
                    }
                }
            }
        }
    }

    // Drain any remaining in-flight records if simulation duration elapsed.
    for (_, inflight) in in_flight_reqs {
        records.push(inflight.record);
    }

    let mut router_stats_by_region = BTreeMap::new();
    for (reg, group) in &routers {
        let st = group.stats();
        router_stats_by_region.insert(
            reg.clone(),
            SimRegionStats {
                affinity_hits: st.affinity_hits,
                affinity_misses: st.affinity_misses,
                affinity_creates: st.affinity_creates,
                affinity_moves: st.affinity_moves,
                affinity_refreshes: st.affinity_refreshes,
                affinity_conflicts: st.affinity_conflicts,
                affinity_failures: st.affinity_failures,
                affinity_timeouts: st.affinity_timeouts,
                affinity_skipped: st.affinity_skipped,
                cache_hits: st.cache_hits,
                cache_misses: st.cache_misses,
                per_replica_requests: st.per_replica_requests,
            },
        );
    }

    let mut pool_peaks = BTreeMap::new();
    for p in &pools {
        pool_peaks.insert(p.cfg.id.clone(), p.peak_in_flight);
    }

    SimOutput {
        records,
        router_stats_by_region,
        events: executed_events,
        pool_peaks,
        total_egress_gb: (total_egress_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        estimated_egress_cost_usd: total_egress_cost_usd,
        simulated_wall_ms: wall_start.elapsed().as_secs_f64() * 1000.0,
    }
}

fn main() {
    let mut input = String::new();
    io::stdin()
        .read_to_string(&mut input)
        .expect("failed to read SimConfig JSON from stdin");
    let config: SimConfig = serde_json::from_str(&input).expect("failed to parse SimConfig JSON");
    let output = run_simulation(config);
    serde_json::to_writer(io::stdout(), &output).expect("failed to write SimOutput JSON");
}
