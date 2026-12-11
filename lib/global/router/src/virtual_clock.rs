// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic virtual-clock multi-replica state machine for Global Router
//! simulation and replay.
//!
//! Calls the production [`PoolSignals`], [`InFlightTracker`], [`place_at`],
//! [`headroom`], [`StoreBackedSessionAffinity`], and circuit-breaker logic
//! without Tokio timers or wall-clock sleeps so a discrete-event fleet
//! simulator can evaluate hours of multi-region traffic in milliseconds.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use dynamo_global_common::{
    ArrivalContext, CompiledSelector, PoolEvalContext, PoolId, PrefixHashingConfig, RolloutPhase,
};
use parking_lot::Mutex;

use crate::affinity::{
    ANONYMOUS_TENANT, AffinityBinding, AffinityConfig, AffinityError, AffinityKey, AffinityStats,
    Breaker, CacheStats, Expected, StoreBackedSessionAffinity, WriteOutcome, headroom, place_at,
};
use crate::consistent_hash::{AdaptivePrefixHasher, AdaptivePrefixTelemetry};
use crate::load::{InFlightGuard, InFlightTracker};
use crate::policy::{
    SelectorPoolCandidate, compute_hrw_for_candidates, next_u01, select_with_compiled_selector,
};
use crate::pool::Pool;
use crate::selector::{Cursors, RoutingRequest, reachable};
use crate::signals::{LoadReport, PoolSignals, RelaySource};

/// Default deterministic RNG seed for [`VirtualSelectorPolicy`].
const DEFAULT_VIRTUAL_SELECTOR_RNG_SEED: u64 = 0xD1A0_5E1E_C701_2026;

/// Virtual-clock policy configuration for a [`VirtualRouterGroup`].
#[derive(Clone, Debug)]
pub enum VirtualPolicy {
    RoundRobin,
    LeastInFlight,
    Affinity(VirtualAffinityPolicy),
    Selector(VirtualSelectorPolicy),
}

/// Configuration for virtual-clock [`VirtualPolicy::Selector`] executing a
/// compiled ASL [`CompiledSelector`].
#[derive(Clone, Debug)]
pub struct VirtualSelectorPolicy {
    pub selector: Arc<CompiledSelector>,
    /// Optional `PoolId -> virtual_pool` label mapping. Defaults to `pool.id`
    /// when a pool is not explicitly mapped.
    pub virtual_pools: HashMap<PoolId, String>,
    /// Optional `PoolId -> display pool_id` mapping (e.g., short pool names in
    /// fleet-sim). Defaults to `pool.id.to_string()`.
    pub pool_names: HashMap<PoolId, String>,
    /// Optional affinity store configuration used for reads (when
    /// `selector.inputs().reads_affinity`) and warm writes (whenever a session
    /// and backend are present).
    pub affinity: Option<VirtualAffinityPolicy>,
    /// Deterministic PRNG seed for `Softmax` and `TopKRandom` selection modes.
    pub rng_seed: u64,
}

impl VirtualSelectorPolicy {
    pub fn new(selector: Arc<CompiledSelector>) -> Self {
        Self {
            selector,
            virtual_pools: HashMap::new(),
            pool_names: HashMap::new(),
            affinity: None,
            rng_seed: DEFAULT_VIRTUAL_SELECTOR_RNG_SEED,
        }
    }

    pub fn with_virtual_pools(mut self, virtual_pools: HashMap<PoolId, String>) -> Self {
        self.virtual_pools = virtual_pools;
        self
    }

    pub fn with_pool_names(mut self, pool_names: HashMap<PoolId, String>) -> Self {
        self.pool_names = pool_names;
        self
    }

    pub fn with_affinity(mut self, affinity: VirtualAffinityPolicy) -> Self {
        self.affinity = Some(affinity);
        self
    }

    pub fn with_rng_seed(mut self, seed: u64) -> Self {
        self.rng_seed = seed;
        self
    }
}

/// Candidate pool descriptor passed to
/// [`VirtualRouterGroup::select_with_selector_at`].
#[derive(Clone, Copy, Debug)]
pub struct VirtualSelectorPool<'a> {
    pub pool: &'a Pool,
    pub virtual_pool: &'a str,
    pub pool_name: &'a str,
    pub phase: RolloutPhase,
    pub weight: f64,
    /// Optional fallback capacity used when no Relay load report has arrived yet.
    pub max_concurrency: Option<u64>,
    /// Optional live in-flight fallback used when no Relay load report has arrived yet.
    pub fallback_in_flight: Option<u64>,
}

/// Configuration for virtual-clock [`VirtualPolicy::Affinity`].
#[derive(Clone, Debug)]
pub struct VirtualAffinityPolicy {
    pub headroom_factor: f64,
    pub idle_ttl: Duration,
    pub cache_ttl: Option<Duration>,
    pub cache_capacity: usize,
    pub config: AffinityConfig,
}

impl Default for VirtualAffinityPolicy {
    fn default() -> Self {
        Self {
            headroom_factor: 2.0,
            idle_ttl: Duration::from_secs(300),
            cache_ttl: Some(Duration::from_secs(5)),
            cache_capacity: 100_000,
            config: AffinityConfig::default(),
        }
    }
}

/// Configuration for [`VirtualAffinityBackend`].
#[derive(Clone, Debug)]
pub struct VirtualAffinityStoreConfig {
    pub read_latency_ms: f64,
    pub write_latency_ms: f64,
    /// Cross-region replication lag (0.0 for single-region / strong consistency;
    /// >0.0 for DynamoDB Global Tables MREC).
    pub mrec_replication_lag_ms: f64,
    /// If true, every write is immediately visible in every region (in-memory / strongly consistent).
    pub strongly_consistent: bool,
}

impl Default for VirtualAffinityStoreConfig {
    fn default() -> Self {
        Self {
            read_latency_ms: 3.0,
            write_latency_ms: 8.0,
            mrec_replication_lag_ms: 0.0,
            strongly_consistent: true,
        }
    }
}

#[derive(Clone, Debug)]
struct PendingReplication {
    deliver_at_ms: f64,
    target_region: String,
    key: AffinityKey,
    binding: AffinityBinding,
}

#[derive(Debug, Default)]
struct BackendInner {
    /// Regional table replicas: `region -> key -> binding`.
    tables: HashMap<String, HashMap<AffinityKey, AffinityBinding>>,
    /// Global authoritative store used when `strongly_consistent == true`.
    strong_table: HashMap<AffinityKey, AffinityBinding>,
    /// Delayed MREC replication events sorted by `deliver_at_ms`.
    pending_replications: VecDeque<PendingReplication>,
    /// Regions currently experiencing a backend outage (or `global_outage`).
    down_regions: HashMap<String, bool>,
    global_outage: bool,
    /// All known regions participating in MREC replication.
    known_regions: Vec<String>,
    /// Monotonic deterministic revision counter.
    next_rev: u64,
}

/// Virtual-clock affinity store supporting single-region strong consistency and
/// multi-region eventual consistency (DynamoDB MREC) plus outage injection.
#[derive(Debug)]
pub struct VirtualAffinityBackend {
    config: VirtualAffinityStoreConfig,
    inner: Mutex<BackendInner>,
    reads: AtomicU64,
    writes: AtomicU64,
}

impl VirtualAffinityBackend {
    pub fn new(config: VirtualAffinityStoreConfig, regions: Vec<String>) -> Arc<Self> {
        let mut inner = BackendInner {
            known_regions: regions.clone(),
            ..BackendInner::default()
        };
        for r in regions {
            inner.tables.entry(r).or_default();
        }
        Arc::new(Self {
            config,
            inner: Mutex::new(inner),
            reads: AtomicU64::new(0),
            writes: AtomicU64::new(0),
        })
    }

    pub fn config(&self) -> &VirtualAffinityStoreConfig {
        &self.config
    }

    /// Total number of backend `read_at` calls executed on this store.
    pub fn read_count(&self) -> u64 {
        self.reads.load(Ordering::Relaxed)
    }

    /// Total number of backend `compare_exchange_at` calls executed on this store.
    pub fn write_count(&self) -> u64 {
        self.writes.load(Ordering::Relaxed)
    }

    /// Inject or clear an outage for a specific region (`Some(region)`) or globally (`None`).
    pub fn set_outage(&self, region: Option<&str>, down: bool) {
        let mut inner = self.inner.lock();
        match region {
            Some(r) => {
                inner.down_regions.insert(r.to_owned(), down);
            }
            None => {
                inner.global_outage = down;
            }
        }
    }

    /// Apply any MREC replication events whose `deliver_at_ms <= now_ms`.
    pub fn advance_to(&self, now_ms: f64) {
        let mut inner = self.inner.lock();
        Self::flush_replications(&mut inner, now_ms);
    }

    fn flush_replications(inner: &mut BackendInner, now_ms: f64) {
        let mut remaining = VecDeque::new();
        while let Some(evt) = inner.pending_replications.pop_front() {
            if evt.deliver_at_ms <= now_ms {
                let table = inner.tables.entry(evt.target_region).or_default();
                let should_apply = match table.get(&evt.key) {
                    Some(existing) => evt.binding.updated_at >= existing.updated_at,
                    None => true,
                };
                if should_apply {
                    table.insert(evt.key, evt.binding);
                }
            } else {
                remaining.push_back(evt);
            }
        }
        inner.pending_replications = remaining;
    }

    fn is_down(inner: &BackendInner, region: &str) -> bool {
        inner.global_outage || inner.down_regions.get(region).copied().unwrap_or(false)
    }

    fn next_revision(&self) -> String {
        let mut inner = self.inner.lock();
        inner.next_rev += 1;
        format!("vrev-{}", inner.next_rev)
    }

    pub fn read_at(
        &self,
        region: &str,
        key: &AffinityKey,
        now_ms: f64,
    ) -> Result<(Option<AffinityBinding>, f64), AffinityError> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        let mut inner = self.inner.lock();
        Self::flush_replications(&mut inner, now_ms);
        if Self::is_down(&inner, region) {
            return Err(AffinityError::Backend(format!(
                "affinity backend unavailable in {region}"
            )));
        }
        let val = if self.config.strongly_consistent {
            inner.strong_table.get(key).cloned()
        } else {
            inner.tables.get(region).and_then(|t| t.get(key)).cloned()
        };
        Ok((val, self.config.read_latency_ms))
    }

    pub fn compare_exchange_at(
        &self,
        region: &str,
        key: &AffinityKey,
        expected: &Expected,
        binding: &AffinityBinding,
        now_ms: f64,
    ) -> Result<(WriteOutcome, f64), AffinityError> {
        self.writes.fetch_add(1, Ordering::Relaxed);
        let mut inner = self.inner.lock();
        Self::flush_replications(&mut inner, now_ms);
        if Self::is_down(&inner, region) {
            return Err(AffinityError::Backend(format!(
                "affinity backend unavailable in {region}"
            )));
        }

        let outcome = if self.config.strongly_consistent {
            Self::apply_cas(&mut inner.strong_table, key, expected, binding)
        } else {
            let table = inner.tables.entry(region.to_owned()).or_default();
            let outcome = Self::apply_cas(table, key, expected, binding);
            if outcome == WriteOutcome::Applied {
                let deliver_at = now_ms + self.config.mrec_replication_lag_ms;
                let targets: Vec<String> = inner
                    .known_regions
                    .iter()
                    .filter(|r| r.as_str() != region)
                    .cloned()
                    .collect();
                for target in targets {
                    inner.pending_replications.push_back(PendingReplication {
                        deliver_at_ms: deliver_at,
                        target_region: target,
                        key: key.clone(),
                        binding: binding.clone(),
                    });
                }
            }
            outcome
        };
        Ok((outcome, self.config.write_latency_ms))
    }

    fn apply_cas(
        table: &mut HashMap<AffinityKey, AffinityBinding>,
        key: &AffinityKey,
        expected: &Expected,
        binding: &AffinityBinding,
    ) -> WriteOutcome {
        match (table.get(key), expected) {
            (Some(existing), Expected::Revision(rev)) if existing.revision == *rev => {
                table.insert(key.clone(), binding.clone());
                WriteOutcome::Applied
            }
            (Some(_), Expected::Unreadable) => {
                table.insert(key.clone(), binding.clone());
                WriteOutcome::Applied
            }
            (None, Expected::Absent | Expected::Unreadable) => {
                table.insert(key.clone(), binding.clone());
                WriteOutcome::Applied
            }
            _ => WriteOutcome::Conflict,
        }
    }
}

/// Per-replica read-through affinity cache operating purely on virtual time.
#[derive(Debug)]
struct VirtualAffinityCache {
    ttl_ms: f64,
    capacity: usize,
    entries: Mutex<HashMap<AffinityKey, (Option<AffinityBinding>, f64)>>,
    stats: Arc<CacheStats>,
}

impl VirtualAffinityCache {
    fn new(ttl: Duration, capacity: usize, stats: Arc<CacheStats>) -> Self {
        Self {
            ttl_ms: ttl.as_secs_f64() * 1000.0,
            capacity,
            entries: Mutex::new(HashMap::new()),
            stats,
        }
    }

    fn fresh_at(&self, key: &AffinityKey, now_ms: f64) -> Option<Option<AffinityBinding>> {
        let entries = self.entries.lock();
        let (binding, read_at) = entries.get(key)?;
        ((now_ms - *read_at) < self.ttl_ms).then(|| binding.clone())
    }

    fn remember_at(&self, key: &AffinityKey, binding: Option<AffinityBinding>, now_ms: f64) {
        let mut entries = self.entries.lock();
        if entries.contains_key(key) || entries.len() < self.capacity {
            entries.insert(key.clone(), (binding, now_ms));
        } else {
            self.stats.invalidations.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn forget(&self, key: &AffinityKey) {
        if self.entries.lock().remove(key).is_some() {
            self.stats.invalidations.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Outcome of session affinity consultation for a routed request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VirtualAffinityOutcome {
    NoSession,
    Hit,
    Miss,
    /// Affinity read was statically skipped because `!selector.inputs().reads_affinity`
    /// (0ms read latency), while the write/upsert still ran to keep bindings warm.
    ReadSkipped,
    SkippedBreakerOpen,
    BackendError,
    Timeout,
}

/// Result of routing one request through a [`VirtualRouterGroup`] at virtual time `now_ms`.
#[derive(Debug)]
pub struct VirtualRoutingDecision {
    pub pool_id: PoolId,
    pub pool_region: String,
    pub replica_index: usize,
    pub local: bool,
    pub affinity_overhead_ms: f64,
    pub affinity_outcome: VirtualAffinityOutcome,
    pub affinity_moved: bool,
    /// Guard that decrements the chosen replica's [`InFlightTracker`] when dropped
    /// (i.e. when the request completes in the simulator).
    pub in_flight_guard: InFlightGuard,
}

/// Snapshot of aggregated counters across all replicas in a [`VirtualRouterGroup`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VirtualRouterGroupStats {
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
    pub cache_invalidations: u64,
    pub per_replica_requests: Vec<u64>,
}

/// One Global Frontend replica inside a regional [`VirtualRouterGroup`].
struct VirtualReplica {
    in_flight: Arc<InFlightTracker>,
    signals: Arc<PoolSignals>,
    rr_pools: Cursors<String>,
    lif_ties: AtomicUsize,
    rng_state: AtomicU64,
    breaker: Breaker,
    cache: Option<VirtualAffinityCache>,
    affinity_stats: Arc<AffinityStats>,
    cache_stats: Arc<CacheStats>,
    prefix_hasher: Mutex<Option<(PrefixHashingConfig, Arc<AdaptivePrefixHasher>)>>,
    requests: AtomicU64,
}

/// A regional group of `N` independent Global Frontend replicas behind an ingress LB.
///
/// Each replica maintains its own [`InFlightTracker`], its own [`PoolSignals`]
/// (receiving Relay reports on its own schedule), its own circuit [`Breaker`],
/// and its own read-through affinity cache — faithfully modeling multi-replica
/// herding, stale Relay windows, and split-brain affinity.
pub struct VirtualRouterGroup {
    region: String,
    epoch: Instant,
    /// Base Unix timestamp in seconds for deterministic affinity `expires_at`.
    unix_epoch_secs: u64,
    policy: VirtualPolicy,
    backend: Option<Arc<VirtualAffinityBackend>>,
    replicas: Vec<VirtualReplica>,
    lb_cursor: AtomicUsize,
}

impl VirtualRouterGroup {
    pub fn new(
        region: impl Into<String>,
        replica_count: usize,
        policy: VirtualPolicy,
        backend: Option<Arc<VirtualAffinityBackend>>,
    ) -> Self {
        let replica_count = replica_count.max(1);
        let region = region.into();
        let base_seed = match &policy {
            VirtualPolicy::Selector(cfg) => cfg.rng_seed,
            _ => DEFAULT_VIRTUAL_SELECTOR_RNG_SEED,
        };
        let mut replicas = Vec::with_capacity(replica_count);
        for replica_idx in 0..replica_count {
            let in_flight = Arc::new(InFlightTracker::new());
            let signals = Arc::new(PoolSignals::new(in_flight.clone()));
            let affinity_stats = Arc::new(AffinityStats::default());
            let cache_stats = Arc::new(CacheStats::default());
            let (breaker, cache) = match &policy {
                VirtualPolicy::Affinity(cfg) => {
                    let breaker = Breaker::new(cfg.config.breaker);
                    let cache = cfg.cache_ttl.map(|ttl| {
                        VirtualAffinityCache::new(ttl, cfg.cache_capacity, cache_stats.clone())
                    });
                    (breaker, cache)
                }
                VirtualPolicy::Selector(cfg) => match &cfg.affinity {
                    Some(aff) => {
                        let breaker = Breaker::new(aff.config.breaker);
                        let cache = aff.cache_ttl.map(|ttl| {
                            VirtualAffinityCache::new(ttl, aff.cache_capacity, cache_stats.clone())
                        });
                        (breaker, cache)
                    }
                    None => (Breaker::new(Default::default()), None),
                },
                _ => (Breaker::new(Default::default()), None),
            };
            let seed = base_seed
                ^ (replica_idx as u64)
                    .wrapping_add(1)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15);
            replicas.push(VirtualReplica {
                in_flight,
                signals,
                rr_pools: Cursors::default(),
                lif_ties: AtomicUsize::new(0),
                rng_state: AtomicU64::new(seed),
                breaker,
                cache,
                affinity_stats,
                cache_stats,
                prefix_hasher: Mutex::new(None),
                requests: AtomicU64::new(0),
            });
        }
        Self {
            region,
            epoch: Instant::now(),
            unix_epoch_secs: 1_800_000_000,
            policy,
            backend,
            replicas,
            lb_cursor: AtomicUsize::new(0),
        }
    }

    pub fn region(&self) -> &str {
        &self.region
    }

    pub fn replica_count(&self) -> usize {
        self.replicas.len()
    }

    /// Aggregates point-in-time [`AdaptivePrefixTelemetry`] across all replicas
    /// in this regional group, or returns `None` if no HRW-reading ASL selector
    /// has run yet.
    pub fn prefix_hasher_telemetry(&self) -> Option<AdaptivePrefixTelemetry> {
        let mut combined = AdaptivePrefixTelemetry::default();
        let mut any = false;
        for replica in &self.replicas {
            let guard = replica.prefix_hasher.lock();
            if let Some((_, hasher)) = guard.as_ref() {
                let snap = hasher.snapshot_telemetry();
                any = true;
                combined.splits_committed += snap.splits_committed;
                combined.splits_rejected += snap.splits_rejected;
                combined.splits_pruned += snap.splits_pruned;
                combined.active_scopes += snap.active_scopes;
                combined.active_splits += snap.active_splits;
                combined.max_active_split_depth = combined
                    .max_active_split_depth
                    .max(snap.max_active_split_depth);
                for (depth, count) in snap.split_depth_histogram {
                    *combined.split_depth_histogram.entry(depth).or_insert(0) += count;
                }
            }
        }
        any.then_some(combined)
    }

    fn instant_at(&self, now_ms: f64) -> Instant {
        self.epoch + Duration::from_secs_f64((now_ms.max(0.0)) / 1000.0)
    }

    fn unix_duration_at(&self, now_ms: f64) -> Duration {
        Duration::from_secs(self.unix_epoch_secs)
            + Duration::from_secs_f64((now_ms.max(0.0)) / 1000.0)
    }

    /// Set the measured region round trips on every replica in this group.
    pub fn set_region_round_trips(&self, round_trips: HashMap<String, Duration>) {
        for replica in &self.replicas {
            replica.signals.set_region_round_trips(round_trips.clone());
        }
    }

    /// Deliver a Relay load report to a specific replica at virtual time `now_ms`.
    pub fn deliver_load_report(
        &self,
        replica_idx: usize,
        pool: &PoolId,
        source: RelaySource,
        report: LoadReport,
        now_ms: f64,
    ) {
        let now = self.instant_at(now_ms);
        self.replicas[replica_idx]
            .signals
            .record_load_at(pool, source, report, now);
    }

    /// Deliver a Relay load report to all replicas in this group at virtual time `now_ms`.
    pub fn broadcast_load_report(
        &self,
        pool: &PoolId,
        source: RelaySource,
        report: LoadReport,
        now_ms: f64,
    ) {
        let now = self.instant_at(now_ms);
        for replica in &self.replicas {
            replica.signals.record_load_at(pool, source, report, now);
        }
    }

    /// Deliver a Relay KV report to all replicas in this group at virtual time `now_ms`.
    pub fn broadcast_kv_report(
        &self,
        pool: &PoolId,
        source: RelaySource,
        used: u64,
        total: u64,
        window: Duration,
        now_ms: f64,
    ) {
        let now = self.instant_at(now_ms);
        for replica in &self.replicas {
            replica
                .signals
                .record_kv_at(pool, source, used, total, window, now);
        }
    }

    /// Forget a pool's signals across all replicas (e.g., pool removed/drained).
    pub fn forget_pool(&self, pool: &PoolId) {
        for replica in &self.replicas {
            replica.signals.forget(pool);
        }
    }

    /// Route one request at virtual time `now_ms`, picking the next ingress replica
    /// round-robin (like an ALB).
    pub fn select_at(
        &self,
        now_ms: f64,
        request: &RoutingRequest<'_>,
        candidates: &[&Pool],
    ) -> Option<VirtualRoutingDecision> {
        let replica_idx = self.lb_cursor.fetch_add(1, Ordering::Relaxed) % self.replicas.len();
        self.select_on_replica_at(replica_idx, now_ms, request, candidates)
    }

    /// Route one request through a specific ingress replica at virtual time `now_ms`.
    pub fn select_on_replica_at(
        &self,
        replica_idx: usize,
        now_ms: f64,
        request: &RoutingRequest<'_>,
        candidates: &[&Pool],
    ) -> Option<VirtualRoutingDecision> {
        let replica = &self.replicas[replica_idx];
        replica.requests.fetch_add(1, Ordering::Relaxed);

        match &self.policy {
            VirtualPolicy::RoundRobin => {
                let reachable_pools: Vec<&Pool> = candidates
                    .iter()
                    .copied()
                    .filter(|p| reachable(p))
                    .collect();
                let pos = replica
                    .rr_pools
                    .next(request.model, reachable_pools.len())?;
                let pool = reachable_pools[pos];
                let guard = replica.in_flight.start(&pool.id);
                Some(VirtualRoutingDecision {
                    pool_id: pool.id.clone(),
                    pool_region: pool.location.region.clone(),
                    replica_index: replica_idx,
                    local: pool.location.region == self.region,
                    affinity_overhead_ms: 0.0,
                    affinity_outcome: VirtualAffinityOutcome::NoSession,
                    affinity_moved: false,
                    in_flight_guard: guard,
                })
            }
            VirtualPolicy::LeastInFlight => {
                let counts: Vec<(&Pool, u64)> = candidates
                    .iter()
                    .copied()
                    .filter(|p| reachable(p))
                    .map(|p| (p, replica.in_flight.get(&p.id)))
                    .collect();
                let fewest = counts.iter().map(|(_, c)| *c).min()?;
                let tied: Vec<&Pool> = counts
                    .iter()
                    .filter(|(_, c)| *c == fewest)
                    .map(|(p, _)| *p)
                    .collect();
                let turn = replica.lif_ties.fetch_add(1, Ordering::Relaxed) % tied.len();
                let pool = tied[turn];
                let guard = replica.in_flight.start(&pool.id);
                Some(VirtualRoutingDecision {
                    pool_id: pool.id.clone(),
                    pool_region: pool.location.region.clone(),
                    replica_index: replica_idx,
                    local: pool.location.region == self.region,
                    affinity_overhead_ms: 0.0,
                    affinity_outcome: VirtualAffinityOutcome::NoSession,
                    affinity_moved: false,
                    in_flight_guard: guard,
                })
            }
            VirtualPolicy::Affinity(cfg) => {
                self.select_affinity_at(replica_idx, replica, cfg, now_ms, request, candidates)
            }
            VirtualPolicy::Selector(cfg) => {
                let owned_ids: Vec<String> = candidates
                    .iter()
                    .map(|p| {
                        cfg.pool_names
                            .get(&p.id)
                            .cloned()
                            .unwrap_or_else(|| p.id.to_string())
                    })
                    .collect();
                let vp_pools: Vec<VirtualSelectorPool<'_>> = candidates
                    .iter()
                    .zip(owned_ids.iter())
                    .map(|(pool, name)| {
                        let vp = cfg
                            .virtual_pools
                            .get(&pool.id)
                            .map(String::as_str)
                            .unwrap_or(name.as_str());
                        VirtualSelectorPool {
                            pool,
                            virtual_pool: vp,
                            pool_name: name.as_str(),
                            phase: RolloutPhase::Active,
                            weight: 1.0,
                            max_concurrency: None,
                            fallback_in_flight: None,
                        }
                    })
                    .collect();
                self.select_selector_at(
                    replica_idx,
                    replica,
                    &cfg.selector,
                    cfg.affinity.as_ref(),
                    now_ms,
                    request,
                    &vp_pools,
                )
            }
        }
    }

    /// Route one request at virtual time `now_ms` using an explicit
    /// [`CompiledSelector`] and per-candidate virtual-pool metadata, picking
    /// the next ingress replica round-robin.
    ///
    /// This allows callers such as `fleet-sim` to hot-swap ASL selector
    /// policies mid-simulation while preserving each replica's [`PoolSignals`],
    /// [`InFlightTracker`], circuit breaker, and affinity cache.
    pub fn select_with_selector_at(
        &self,
        now_ms: f64,
        compiled: &CompiledSelector,
        affinity_cfg: Option<&VirtualAffinityPolicy>,
        request: &RoutingRequest<'_>,
        candidates: &[VirtualSelectorPool<'_>],
    ) -> Option<VirtualRoutingDecision> {
        let replica_idx = self.lb_cursor.fetch_add(1, Ordering::Relaxed) % self.replicas.len();
        let replica = &self.replicas[replica_idx];
        replica.requests.fetch_add(1, Ordering::Relaxed);
        let default_aff = match &self.policy {
            VirtualPolicy::Affinity(cfg) => Some(cfg),
            VirtualPolicy::Selector(cfg) => cfg.affinity.as_ref(),
            _ => None,
        };
        self.select_selector_at(
            replica_idx,
            replica,
            compiled,
            affinity_cfg.or(default_aff),
            now_ms,
            request,
            candidates,
        )
    }

    fn region_rtt_ms_for(&self, replica: &VirtualReplica, pool: &Pool) -> f64 {
        if pool.location.region == self.region {
            return 0.0;
        }
        replica
            .signals
            .region_round_trips()
            .get(&pool.location.region)
            .map_or(0.0, |rtt| rtt.as_secs_f64() * 1000.0)
    }

    #[allow(clippy::too_many_arguments)]
    fn select_selector_at(
        &self,
        replica_idx: usize,
        replica: &VirtualReplica,
        compiled: &CompiledSelector,
        affinity_cfg: Option<&VirtualAffinityPolicy>,
        now_ms: f64,
        request: &RoutingRequest<'_>,
        candidates: &[VirtualSelectorPool<'_>],
    ) -> Option<VirtualRoutingDecision> {
        let now_instant = self.instant_at(now_ms);

        // Hard system guards outside the AST: model match, reachable, exclude Inactive.
        let live: Vec<VirtualSelectorPool<'_>> = candidates
            .iter()
            .copied()
            .filter(|c| {
                c.pool.model == request.model
                    && reachable(c.pool)
                    && c.phase != RolloutPhase::Inactive
            })
            .collect();
        if live.is_empty() {
            return None;
        }

        let owned_arrival;
        let arrival = match request.arrival {
            Some(ctx) => ctx,
            None => {
                owned_arrival = ArrivalContext {
                    model: Some(request.model.to_owned()),
                    org_id: (request.tenant != ANONYMOUS_TENANT).then(|| request.tenant.to_owned()),
                    has_session: request.session.is_some(),
                    estimated_prompt_tokens: request.estimated_prompt_tokens,
                    prompt_cache_key: request.prompt_cache_key.map(str::to_owned),
                    ..ArrivalContext::default()
                };
                &owned_arrival
            }
        };

        let has_draining = live.iter().any(|c| c.phase == RolloutPhase::Draining);
        let needs_affinity_read = compiled.inputs().reads_affinity || has_draining;

        let pick_pool = |pinned_id: Option<&PoolId>| -> Option<&Pool> {
            // Preserve sticky sessions pinned to a Draining pool.
            if let Some(pid) = pinned_id
                && let Some(draining) = live
                    .iter()
                    .find(|c| c.phase == RolloutPhase::Draining && c.pool.id == *pid)
            {
                return Some(draining.pool);
            }
            let eligible_live: Vec<VirtualSelectorPool<'_>> = live
                .iter()
                .copied()
                .filter(|c| {
                    matches!(c.phase, RolloutPhase::Active | RolloutPhase::Canary) && c.weight > 0.0
                })
                .collect();
            if eligible_live.is_empty() {
                return None;
            }
            let candidate_pool_ids: Vec<&str> = eligible_live.iter().map(|c| c.pool_name).collect();
            let hrw = compute_hrw_for_candidates(
                compiled,
                &replica.prefix_hasher,
                request,
                &candidate_pool_ids,
                now_instant,
            );
            let scored_candidates: Vec<SelectorPoolCandidate<'_, '_>> = eligible_live
                .iter()
                .enumerate()
                .map(|(idx, c)| {
                    let occupancy = replica.signals.occupancy_at(&c.pool.id, now_instant);
                    let (sig_in_flight, sig_max_conc) =
                        replica.signals.load_counts_at(&c.pool.id, now_instant);
                    let max_concurrency = sig_max_conc.or(c.max_concurrency);
                    let (load, slots, kv_util, in_flight, active_prefill_tokens) = match occupancy {
                        Some(occ) => (
                            occ.load,
                            occ.slots,
                            occ.kv.unwrap_or(0.0),
                            sig_in_flight,
                            occ.active_prefill_tokens,
                        ),
                        None => {
                            let inf = c.fallback_in_flight.unwrap_or(sig_in_flight);
                            let sl = max_concurrency
                                .filter(|&cap| cap > 0)
                                .map_or(0.0, |cap| inf as f64 / cap as f64);
                            (sl, sl, 0.0, inf, None)
                        }
                    };
                    let prefill_queue = replica
                        .signals
                        .prefill_queue_ratio_at(&c.pool.id, now_instant)
                        .unwrap_or(0.0);
                    let rtt_ms = self.region_rtt_ms_for(replica, c.pool);
                    let is_local_region = c.pool.location.region == self.region;
                    let is_pinned = pinned_id.is_some_and(|id| id == &c.pool.id);
                    SelectorPoolCandidate {
                        pool: c.pool,
                        eval_ctx: PoolEvalContext {
                            virtual_pool: c.virtual_pool,
                            pool_id: c.pool_name,
                            region: c.pool.location.region.as_str(),
                            phase: c.phase,
                            load,
                            slots,
                            kv_util,
                            prefill_queue,
                            rtt_ms,
                            is_pinned,
                            is_local_region,
                            weight: c.weight,
                            in_flight,
                            max_concurrency,
                            active_prefill_tokens,
                            hrw_rank: hrw.ranks[idx],
                            hrw_score: hrw.scores[idx],
                            prefix_chunk_hashes: &hrw.chunk_hashes,
                            candidate_pool_ids: &candidate_pool_ids,
                        },
                        weighted_rollout_vp: c.phase == RolloutPhase::Canary,
                    }
                })
                .collect();
            let u01 = next_u01(&replica.rng_state);
            let tie_turn = replica.lif_ties.fetch_add(1, Ordering::Relaxed);
            select_with_compiled_selector(
                compiled,
                arrival,
                &scored_candidates,
                u01,
                tie_turn,
                |_vp| next_u01(&replica.rng_state),
            )
        };

        let mut overhead_ms = 0.0;
        let mut outcome = VirtualAffinityOutcome::NoSession;
        let mut moved = false;

        let chosen_pool: &Pool = if !needs_affinity_read {
            // Static affinity read gating: 0 backend reads, 0ms read latency!
            let chosen = pick_pool(None)?;

            // Keep affinity store warm via unconditional upsert when a session + store exist.
            if let (Some(session), Some(cfg), Some(backend)) =
                (request.session, affinity_cfg, &self.backend)
            {
                let now_millis_u64 = now_ms.max(0.0) as u64;
                if !replica.breaker.admit_at(now_millis_u64) {
                    replica
                        .affinity_stats
                        .skipped
                        .fetch_add(1, Ordering::Relaxed);
                    outcome = VirtualAffinityOutcome::SkippedBreakerOpen;
                } else {
                    let key = AffinityKey {
                        scope: cfg.config.scope.as_str().into(),
                        tenant: request.tenant.to_owned(),
                        policy: cfg.config.policy.as_str().into(),
                        model: request.model.to_owned(),
                        session: session.to_owned(),
                    };
                    let timeout_ms = cfg.config.timeout.as_secs_f64() * 1000.0;
                    let unix_now = self.unix_duration_at(now_ms);
                    let upsert_obs = crate::affinity::AffinitySnapshot {
                        pool: None,
                        expires_at: None,
                        expected: Expected::Unreadable,
                    };
                    if let Ok(Some(new_binding)) = StoreBackedSessionAffinity::prepare_bind_at(
                        &upsert_obs,
                        &chosen.id,
                        cfg.idle_ttl,
                        &replica.affinity_stats,
                        unix_now,
                        backend.next_revision(),
                    ) {
                        match backend.compare_exchange_at(
                            &self.region,
                            &key,
                            &Expected::Unreadable,
                            &new_binding,
                            now_ms,
                        ) {
                            Ok((WriteOutcome::Applied, lat_ms)) => {
                                overhead_ms += lat_ms;
                                if overhead_ms > timeout_ms {
                                    overhead_ms = timeout_ms;
                                    replica
                                        .affinity_stats
                                        .timeouts
                                        .fetch_add(1, Ordering::Relaxed);
                                    replica.breaker.failed_at(now_millis_u64);
                                    outcome = VirtualAffinityOutcome::Timeout;
                                } else {
                                    if let Some(cache) = &replica.cache {
                                        cache.remember_at(&key, Some(new_binding), now_ms);
                                    }
                                    replica.breaker.succeeded();
                                    outcome = VirtualAffinityOutcome::ReadSkipped;
                                }
                            }
                            Ok((WriteOutcome::Conflict, lat_ms)) => {
                                overhead_ms += lat_ms.min(timeout_ms);
                                replica
                                    .affinity_stats
                                    .conflicts
                                    .fetch_add(1, Ordering::Relaxed);
                                replica.breaker.succeeded();
                                outcome = VirtualAffinityOutcome::ReadSkipped;
                            }
                            Err(_) => {
                                replica
                                    .affinity_stats
                                    .failures
                                    .fetch_add(1, Ordering::Relaxed);
                                replica.breaker.failed_at(now_millis_u64);
                                outcome = VirtualAffinityOutcome::BackendError;
                            }
                        }
                    } else {
                        outcome = VirtualAffinityOutcome::ReadSkipped;
                    }
                }
            }
            chosen
        } else if let (Some(session), Some(cfg), Some(backend)) =
            (request.session, affinity_cfg, &self.backend)
        {
            let now_millis_u64 = now_ms.max(0.0) as u64;
            if !replica.breaker.admit_at(now_millis_u64) {
                replica
                    .affinity_stats
                    .skipped
                    .fetch_add(1, Ordering::Relaxed);
                outcome = VirtualAffinityOutcome::SkippedBreakerOpen;
                pick_pool(None)?
            } else {
                let key = AffinityKey {
                    scope: cfg.config.scope.as_str().into(),
                    tenant: request.tenant.to_owned(),
                    policy: cfg.config.policy.as_str().into(),
                    model: request.model.to_owned(),
                    session: session.to_owned(),
                };
                let timeout_ms = cfg.config.timeout.as_secs_f64() * 1000.0;
                let unix_now = self.unix_duration_at(now_ms);
                let mut timed_out = false;
                let mut backend_err = false;
                let mut applied = false;
                let mut selected: Option<&Pool> = None;

                for _attempt in 0..2 {
                    let binding = if let Some(cache) = &replica.cache {
                        if let Some(cached) = cache.fresh_at(&key, now_ms) {
                            replica.cache_stats.hits.fetch_add(1, Ordering::Relaxed);
                            cached
                        } else {
                            replica.cache_stats.misses.fetch_add(1, Ordering::Relaxed);
                            match backend.read_at(&self.region, &key, now_ms) {
                                Ok((val, lat_ms)) => {
                                    overhead_ms += lat_ms;
                                    if overhead_ms > timeout_ms {
                                        overhead_ms = timeout_ms;
                                        timed_out = true;
                                        break;
                                    }
                                    cache.remember_at(&key, val.clone(), now_ms);
                                    val
                                }
                                Err(_) => {
                                    cache.forget(&key);
                                    backend_err = true;
                                    break;
                                }
                            }
                        }
                    } else {
                        match backend.read_at(&self.region, &key, now_ms) {
                            Ok((val, lat_ms)) => {
                                overhead_ms += lat_ms;
                                if overhead_ms > timeout_ms {
                                    overhead_ms = timeout_ms;
                                    timed_out = true;
                                    break;
                                }
                                val
                            }
                            Err(_) => {
                                backend_err = true;
                                break;
                            }
                        }
                    };

                    let observed =
                        StoreBackedSessionAffinity::snapshot_from_binding_at(binding, unix_now);
                    let pinned_live = observed
                        .pool
                        .as_ref()
                        .filter(|pid| live.iter().any(|c| c.pool.id == **pid));
                    if pinned_live.is_some() {
                        replica.affinity_stats.hits.fetch_add(1, Ordering::Relaxed);
                        outcome = VirtualAffinityOutcome::Hit;
                    } else {
                        replica
                            .affinity_stats
                            .misses
                            .fetch_add(1, Ordering::Relaxed);
                        outcome = VirtualAffinityOutcome::Miss;
                    }

                    let Some(choice) = pick_pool(pinned_live) else {
                        // All pools rejected by the selector expression.
                        return None;
                    };
                    selected = Some(choice);
                    moved = pinned_live.is_some_and(|p| *p != choice.id);

                    let prepared = StoreBackedSessionAffinity::prepare_bind_at(
                        &observed,
                        &choice.id,
                        cfg.idle_ttl,
                        &replica.affinity_stats,
                        unix_now,
                        backend.next_revision(),
                    );
                    let Ok(maybe_binding) = prepared else {
                        backend_err = true;
                        break;
                    };
                    let Some(new_binding) = maybe_binding else {
                        applied = true;
                        break;
                    };

                    match backend.compare_exchange_at(
                        &self.region,
                        &key,
                        &observed.expected,
                        &new_binding,
                        now_ms,
                    ) {
                        Ok((WriteOutcome::Applied, lat_ms)) => {
                            overhead_ms += lat_ms;
                            if overhead_ms > timeout_ms {
                                overhead_ms = timeout_ms;
                                timed_out = true;
                                break;
                            }
                            if let Some(cache) = &replica.cache {
                                cache.remember_at(&key, Some(new_binding), now_ms);
                            }
                            applied = true;
                            break;
                        }
                        Ok((WriteOutcome::Conflict, lat_ms)) => {
                            overhead_ms += lat_ms;
                            if let Some(cache) = &replica.cache {
                                cache.forget(&key);
                            }
                            if overhead_ms > timeout_ms {
                                overhead_ms = timeout_ms;
                                timed_out = true;
                                break;
                            }
                        }
                        Err(_) => {
                            if let Some(cache) = &replica.cache {
                                cache.forget(&key);
                            }
                            backend_err = true;
                            break;
                        }
                    }
                }

                if timed_out {
                    replica
                        .affinity_stats
                        .timeouts
                        .fetch_add(1, Ordering::Relaxed);
                    replica.breaker.failed_at(now_millis_u64);
                    outcome = VirtualAffinityOutcome::Timeout;
                } else if backend_err {
                    replica
                        .affinity_stats
                        .failures
                        .fetch_add(1, Ordering::Relaxed);
                    replica.breaker.failed_at(now_millis_u64);
                    outcome = VirtualAffinityOutcome::BackendError;
                } else {
                    if !applied {
                        replica
                            .affinity_stats
                            .conflicts
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    replica.breaker.succeeded();
                }

                match selected {
                    Some(pool) => pool,
                    None => pick_pool(None)?,
                }
            }
        } else {
            pick_pool(None)?
        };

        let guard = replica.in_flight.start(&chosen_pool.id);
        Some(VirtualRoutingDecision {
            pool_id: chosen_pool.id.clone(),
            pool_region: chosen_pool.location.region.clone(),
            replica_index: replica_idx,
            local: chosen_pool.location.region == self.region,
            affinity_overhead_ms: overhead_ms,
            affinity_outcome: outcome,
            affinity_moved: moved,
            in_flight_guard: guard,
        })
    }

    fn select_affinity_at(
        &self,
        replica_idx: usize,
        replica: &VirtualReplica,
        cfg: &VirtualAffinityPolicy,
        now_ms: f64,
        request: &RoutingRequest<'_>,
        candidates: &[&Pool],
    ) -> Option<VirtualRoutingDecision> {
        let now_instant = self.instant_at(now_ms);
        let placed = place_at(candidates, &self.region, &replica.signals, now_instant);
        let mut choice = headroom(&placed, placed.first(), cfg.headroom_factor)?;

        let mut overhead_ms = 0.0;
        let mut outcome = VirtualAffinityOutcome::NoSession;
        let mut moved = false;

        if let (Some(session), Some(backend)) = (request.session, &self.backend) {
            let now_millis_u64 = now_ms.max(0.0) as u64;
            if !replica.breaker.admit_at(now_millis_u64) {
                replica
                    .affinity_stats
                    .skipped
                    .fetch_add(1, Ordering::Relaxed);
                outcome = VirtualAffinityOutcome::SkippedBreakerOpen;
            } else {
                let key = AffinityKey {
                    scope: cfg.config.scope.as_str().into(),
                    tenant: request.tenant.to_owned(),
                    policy: cfg.config.policy.as_str().into(),
                    model: request.model.to_owned(),
                    session: session.to_owned(),
                };
                let timeout_ms = cfg.config.timeout.as_secs_f64() * 1000.0;
                let unix_now = self.unix_duration_at(now_ms);
                let mut timed_out = false;
                let mut backend_err = false;
                let mut applied = false;

                // Mirror production AffinitySelector: at most 2 attempts for CAS conflicts.
                for _attempt in 0..2 {
                    // 1) Read through cache (if configured) or directly from backend.
                    let binding = if let Some(cache) = &replica.cache {
                        if let Some(cached) = cache.fresh_at(&key, now_ms) {
                            replica.cache_stats.hits.fetch_add(1, Ordering::Relaxed);
                            cached
                        } else {
                            replica.cache_stats.misses.fetch_add(1, Ordering::Relaxed);
                            match backend.read_at(&self.region, &key, now_ms) {
                                Ok((val, lat_ms)) => {
                                    overhead_ms += lat_ms;
                                    if overhead_ms > timeout_ms {
                                        overhead_ms = timeout_ms;
                                        timed_out = true;
                                        break;
                                    }
                                    cache.remember_at(&key, val.clone(), now_ms);
                                    val
                                }
                                Err(_) => {
                                    cache.forget(&key);
                                    backend_err = true;
                                    break;
                                }
                            }
                        }
                    } else {
                        match backend.read_at(&self.region, &key, now_ms) {
                            Ok((val, lat_ms)) => {
                                overhead_ms += lat_ms;
                                if overhead_ms > timeout_ms {
                                    overhead_ms = timeout_ms;
                                    timed_out = true;
                                    break;
                                }
                                val
                            }
                            Err(_) => {
                                backend_err = true;
                                break;
                            }
                        }
                    };

                    let observed =
                        StoreBackedSessionAffinity::snapshot_from_binding_at(binding, unix_now);
                    let pinned = observed
                        .pool
                        .as_ref()
                        .and_then(|pid| placed.iter().find(|c| c.pool.id == *pid));
                    if pinned.is_some() {
                        replica.affinity_stats.hits.fetch_add(1, Ordering::Relaxed);
                        outcome = VirtualAffinityOutcome::Hit;
                    } else {
                        replica
                            .affinity_stats
                            .misses
                            .fetch_add(1, Ordering::Relaxed);
                        outcome = VirtualAffinityOutcome::Miss;
                    }
                    choice = headroom(&placed, pinned.or(placed.first()), cfg.headroom_factor)
                        .expect("placement candidates are nonempty");
                    moved = pinned.is_some_and(|p| p.pool.id != choice.pool.id);

                    // 2) Decide if bind needs a write using exact production half-idle logic.
                    let prepared = StoreBackedSessionAffinity::prepare_bind_at(
                        &observed,
                        &choice.pool.id,
                        cfg.idle_ttl,
                        &replica.affinity_stats,
                        unix_now,
                        backend.next_revision(),
                    );
                    let Ok(maybe_binding) = prepared else {
                        backend_err = true;
                        break;
                    };
                    let Some(new_binding) = maybe_binding else {
                        applied = true;
                        break;
                    };

                    match backend.compare_exchange_at(
                        &self.region,
                        &key,
                        &observed.expected,
                        &new_binding,
                        now_ms,
                    ) {
                        Ok((WriteOutcome::Applied, lat_ms)) => {
                            overhead_ms += lat_ms;
                            if overhead_ms > timeout_ms {
                                overhead_ms = timeout_ms;
                                timed_out = true;
                                break;
                            }
                            if let Some(cache) = &replica.cache {
                                cache.remember_at(&key, Some(new_binding), now_ms);
                            }
                            applied = true;
                            break;
                        }
                        Ok((WriteOutcome::Conflict, lat_ms)) => {
                            overhead_ms += lat_ms;
                            if let Some(cache) = &replica.cache {
                                cache.forget(&key);
                            }
                            if overhead_ms > timeout_ms {
                                overhead_ms = timeout_ms;
                                timed_out = true;
                                break;
                            }
                        }
                        Err(_) => {
                            if let Some(cache) = &replica.cache {
                                cache.forget(&key);
                            }
                            backend_err = true;
                            break;
                        }
                    }
                }

                if timed_out {
                    replica
                        .affinity_stats
                        .timeouts
                        .fetch_add(1, Ordering::Relaxed);
                    replica.breaker.failed_at(now_millis_u64);
                    outcome = VirtualAffinityOutcome::Timeout;
                } else if backend_err {
                    replica
                        .affinity_stats
                        .failures
                        .fetch_add(1, Ordering::Relaxed);
                    replica.breaker.failed_at(now_millis_u64);
                    outcome = VirtualAffinityOutcome::BackendError;
                } else {
                    if !applied {
                        replica
                            .affinity_stats
                            .conflicts
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    replica.breaker.succeeded();
                }
            }
        }

        let guard = replica.in_flight.start(&choice.pool.id);
        Some(VirtualRoutingDecision {
            pool_id: choice.pool.id.clone(),
            pool_region: choice.pool.location.region.clone(),
            replica_index: replica_idx,
            local: choice.pool.location.region == self.region,
            affinity_overhead_ms: overhead_ms,
            affinity_outcome: outcome,
            affinity_moved: moved,
            in_flight_guard: guard,
        })
    }

    /// Aggregate counters across all replicas in this group.
    pub fn stats(&self) -> VirtualRouterGroupStats {
        let mut agg = VirtualRouterGroupStats::default();
        for r in &self.replicas {
            agg.affinity_hits += r.affinity_stats.hits.load(Ordering::Relaxed);
            agg.affinity_misses += r.affinity_stats.misses.load(Ordering::Relaxed);
            agg.affinity_creates += r.affinity_stats.creates.load(Ordering::Relaxed);
            agg.affinity_moves += r.affinity_stats.moves.load(Ordering::Relaxed);
            agg.affinity_refreshes += r.affinity_stats.refreshes.load(Ordering::Relaxed);
            agg.affinity_conflicts += r.affinity_stats.conflicts.load(Ordering::Relaxed);
            agg.affinity_failures += r.affinity_stats.failures.load(Ordering::Relaxed);
            agg.affinity_timeouts += r.affinity_stats.timeouts.load(Ordering::Relaxed);
            agg.affinity_skipped += r.affinity_stats.skipped.load(Ordering::Relaxed);
            agg.cache_hits += r.cache_stats.hits.load(Ordering::Relaxed);
            agg.cache_misses += r.cache_stats.misses.load(Ordering::Relaxed);
            agg.cache_invalidations += r.cache_stats.invalidations.load(Ordering::Relaxed);
            agg.per_replica_requests
                .push(r.requests.load(Ordering::Relaxed));
        }
        agg
    }

    /// Inspect each replica's current in-flight count per pool (for diagnostics/tests).
    pub fn per_replica_in_flight(&self, pool: &PoolId) -> Vec<u64> {
        self.replicas
            .iter()
            .map(|r| r.in_flight.get(pool))
            .collect()
    }

    /// Convenience summary of total in-flight across all replicas per pool.
    pub fn total_in_flight_by_pool(&self, pools: &[&Pool]) -> BTreeMap<String, u64> {
        let mut map = BTreeMap::new();
        for p in pools {
            let sum: u64 = self.replicas.iter().map(|r| r.in_flight.get(&p.id)).sum();
            map.insert(p.id.to_string(), sum);
        }
        map
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::affinity::BreakerConfig;
    use crate::selector::tests::regional_pool;

    const RELAY: RelaySource = RelaySource {
        runtime_id: 1,
        incarnation: 1,
    };

    fn load_report(in_flight: u64, capacity: u64, window_ms: u64) -> LoadReport {
        LoadReport {
            in_flight,
            generating: in_flight,
            max_concurrency: Some(capacity),
            active_prefill_tokens: None,
            window: Duration::from_millis(window_ms),
        }
    }

    #[test]
    fn pool_signals_virtual_clock_expires_without_sleeping() {
        let in_flight = Arc::new(InFlightTracker::new());
        let signals = PoolSignals::new(in_flight.clone());
        let pool = regional_pool("us-east-2", "blue", "qwen", &["http://blue:8000"]);
        let t0 = Instant::now();

        signals.record_load_at(&pool.id, RELAY, load_report(32, 64, 1000), t0);
        // Fresh at t0 + 2500ms (within 3 * 1000ms).
        assert_eq!(
            signals
                .occupancy_at(&pool.id, t0 + Duration::from_millis(2500))
                .unwrap()
                .slots,
            0.5
        );
        // Expired at t0 + 3001ms.
        assert_eq!(
            signals.occupancy_at(&pool.id, t0 + Duration::from_millis(3001)),
            None
        );
    }

    #[test]
    fn multi_replica_herding_diverges_from_single_replica_during_stale_relay_window() {
        let pool_a = regional_pool("us-east-2", "pool-a", "qwen", &["http://a:8000"]);
        let pool_b = regional_pool("us-east-2", "pool-b", "qwen", &["http://b:8000"]);
        let candidates = [&pool_a, &pool_b];

        // 4 replicas all receive a stale report saying pool-a is empty (0/10) and pool-b is 20% (2/10).
        let backend = VirtualAffinityBackend::new(
            VirtualAffinityStoreConfig::default(),
            vec!["us-east-2".into()],
        );
        let group = VirtualRouterGroup::new(
            "us-east-2",
            4,
            VirtualPolicy::Affinity(VirtualAffinityPolicy::default()),
            Some(backend),
        );
        group.broadcast_load_report(&pool_a.id, RELAY, load_report(0, 10, 2000), 0.0);
        group.broadcast_load_report(&pool_b.id, RELAY, load_report(2, 10, 2000), 0.0);

        // Before the next Relay report arrives, each of the 4 replicas independently sees
        // only its OWN in-flight count (0), so all 4 send their first request to pool-a!
        let mut guards = Vec::new();
        let mut pool_a_hits = 0;
        for i in 0..4 {
            let sid = format!("s{i}");
            let req = RoutingRequest::new("qwen").with_session(Some(&sid));
            let dec = group.select_at(10.0 + i as f64, &req, &candidates).unwrap();
            if dec.pool_id == pool_a.id {
                pool_a_hits += 1;
            }
            guards.push(dec.in_flight_guard);
        }
        assert_eq!(
            pool_a_hits, 4,
            "all 4 replicas herd onto pool-a before Relay catches up"
        );
        assert_eq!(group.per_replica_in_flight(&pool_a.id), vec![1, 1, 1, 1]);
    }

    #[test]
    fn mrec_replication_lag_and_breaker_outage_recovery() {
        let east_pool = regional_pool("us-east-2", "east", "qwen", &["http://east:8000"]);
        let west_pool = regional_pool("us-west-2", "west", "qwen", &["http://west:8000"]);
        let candidates = [&east_pool, &west_pool];

        let backend = VirtualAffinityBackend::new(
            VirtualAffinityStoreConfig {
                read_latency_ms: 2.0,
                write_latency_ms: 5.0,
                mrec_replication_lag_ms: 150.0,
                strongly_consistent: false,
            },
            vec!["us-east-2".into(), "us-west-2".into()],
        );
        let policy = VirtualPolicy::Affinity(VirtualAffinityPolicy {
            headroom_factor: 2.0,
            idle_ttl: Duration::from_secs(60),
            cache_ttl: Some(Duration::from_secs(10)),
            cache_capacity: 1024,
            config: AffinityConfig {
                breaker: BreakerConfig {
                    failures: 2,
                    cooldown: Duration::from_millis(500),
                },
                ..AffinityConfig::default()
            },
        });
        let east = VirtualRouterGroup::new("us-east-2", 1, policy.clone(), Some(backend.clone()));
        let west = VirtualRouterGroup::new("us-west-2", 1, policy, Some(backend.clone()));

        east.set_region_round_trips(HashMap::from([(
            "us-west-2".into(),
            Duration::from_millis(60),
        )]));
        west.set_region_round_trips(HashMap::from([(
            "us-east-2".into(),
            Duration::from_millis(60),
        )]));
        for g in [&east, &west] {
            g.broadcast_load_report(&east_pool.id, RELAY, load_report(10, 100, 5000), 0.0);
            g.broadcast_load_report(&west_pool.id, RELAY, load_report(10, 100, 5000), 0.0);
        }

        // 1) Session created in East at t=10ms -> pinned to east_pool.
        let req = RoutingRequest::new("qwen").with_session(Some("sess-mrec"));
        let d1 = east.select_at(10.0, &req, &candidates).unwrap();
        assert_eq!(d1.pool_id, east_pool.id);
        assert_eq!(d1.affinity_outcome, VirtualAffinityOutcome::Miss);

        // 2) Before MREC replication arrives (t=50ms < 160ms), West misses and pins west_pool!
        let d2 = west.select_at(50.0, &req, &candidates).unwrap();
        assert_eq!(d2.pool_id, west_pool.id);
        assert_eq!(d2.affinity_outcome, VirtualAffinityOutcome::Miss);

        // 3) After MREC replication arrives (t=250ms), a fresh session created in East is visible in West!
        let req2 = RoutingRequest::new("qwen").with_session(Some("sess-replicated"));
        let d3 = east.select_at(100.0, &req2, &candidates).unwrap();
        assert_eq!(d3.pool_id, east_pool.id);
        let d4 = west.select_at(300.0, &req2, &candidates).unwrap();
        assert_eq!(d4.pool_id, east_pool.id);
        assert_eq!(d4.affinity_outcome, VirtualAffinityOutcome::Hit);

        // 4) Backend outage trips circuit breaker after 2 failures, then skips during cooldown,
        //    then recovers on probe after cooldown!
        backend.set_outage(Some("us-east-2"), true);
        let req_down = RoutingRequest::new("qwen").with_session(Some("sess-down-1"));
        assert_eq!(
            east.select_at(400.0, &req_down, &candidates)
                .unwrap()
                .affinity_outcome,
            VirtualAffinityOutcome::BackendError
        );
        let req_down2 = RoutingRequest::new("qwen").with_session(Some("sess-down-2"));
        assert_eq!(
            east.select_at(410.0, &req_down2, &candidates)
                .unwrap()
                .affinity_outcome,
            VirtualAffinityOutcome::BackendError
        );
        // Breaker is now open until 410 + 500 = 910ms!
        let req_skip = RoutingRequest::new("qwen").with_session(Some("sess-down-3"));
        assert_eq!(
            east.select_at(500.0, &req_skip, &candidates)
                .unwrap()
                .affinity_outcome,
            VirtualAffinityOutcome::SkippedBreakerOpen
        );

        // Recover backend and advance past cooldown (t=950ms): probe succeeds and closes breaker.
        backend.set_outage(Some("us-east-2"), false);
        let req_rec = RoutingRequest::new("qwen").with_session(Some("sess-recovered"));
        assert_eq!(
            east.select_at(950.0, &req_rec, &candidates)
                .unwrap()
                .affinity_outcome,
            VirtualAffinityOutcome::Miss
        );
        assert_eq!(east.stats().affinity_failures, 2);
        assert_eq!(east.stats().affinity_skipped, 1);
    }

    #[test]
    fn virtual_selector_skips_affinity_reads_when_unused_and_keeps_writes_warm() {
        use dynamo_global_common::{SelectionMode, SelectorPolicy};

        let short_pool = regional_pool("us-east-2", "short", "qwen", &["http://short:8000"]);
        let long_pool = regional_pool("us-east-2", "long", "qwen", &["http://long:8000"]);
        let candidates = [&short_pool, &long_pool];

        let backend = VirtualAffinityBackend::new(
            VirtualAffinityStoreConfig {
                read_latency_ms: 4.0,
                write_latency_ms: 7.0,
                mrec_replication_lag_ms: 0.0,
                strongly_consistent: true,
            },
            vec!["us-east-2".into()],
        );

        let no_aff_compiled = Arc::new(
            SelectorPolicy {
                org_lists: BTreeMap::new(),
                app_lists: BTreeMap::new(),
                expr: "if(coalesce(req.input_tokens, 0) <= 2048, if(pool.vp == 'short', pool.load, pool.load + 10.0), if(pool.vp == 'long', pool.load, pool.load + 10.0))".to_owned(),
                selection: SelectionMode::ArgMin,
                prefix_hashing: None,
            }
            .compile()
            .unwrap(),
        );
        assert!(!no_aff_compiled.inputs().reads_affinity);

        let vp_map = HashMap::from([
            (short_pool.id.clone(), "short".to_owned()),
            (long_pool.id.clone(), "long".to_owned()),
        ]);
        let policy = VirtualPolicy::Selector(
            VirtualSelectorPolicy::new(no_aff_compiled)
                .with_virtual_pools(vp_map.clone())
                .with_affinity(VirtualAffinityPolicy::default())
                .with_rng_seed(7),
        );
        let group = VirtualRouterGroup::new("us-east-2", 1, policy, Some(backend.clone()));

        let ctx = ArrivalContext {
            input_tokens: Some(512),
            has_session: true,
            ..ArrivalContext::default()
        };
        let req = RoutingRequest::new("qwen")
            .with_session(Some("sess-asl-1"))
            .with_arrival(Some(&ctx));

        let d1 = group.select_at(10.0, &req, &candidates).unwrap();
        assert_eq!(d1.pool_id, short_pool.id);
        assert_eq!(d1.affinity_outcome, VirtualAffinityOutcome::ReadSkipped);
        // 0ms read latency, 7ms write latency only!
        assert!((d1.affinity_overhead_ms - 7.0).abs() < 1e-9);
        assert_eq!(backend.read_count(), 0);
        assert_eq!(backend.write_count(), 1);

        // Now evaluate an affinity-reading selector against the SAME backend:
        // because the previous write kept the store warm, turn 2 immediately HITS `short_pool`!
        let with_aff_compiled = Arc::new(
            SelectorPolicy {
                org_lists: BTreeMap::new(),
                app_lists: BTreeMap::new(),
                expr: "if(pool.is_pinned, 0.0, 5.0)".to_owned(),
                selection: SelectionMode::ArgMin,
                prefix_hashing: None,
            }
            .compile()
            .unwrap(),
        );
        assert!(with_aff_compiled.inputs().reads_affinity);
        let group_aff = VirtualRouterGroup::new(
            "us-east-2",
            1,
            VirtualPolicy::Selector(
                VirtualSelectorPolicy::new(with_aff_compiled)
                    .with_virtual_pools(vp_map)
                    .with_affinity(VirtualAffinityPolicy::default()),
            ),
            Some(backend.clone()),
        );
        let d2 = group_aff.select_at(20.0, &req, &candidates).unwrap();
        assert_eq!(d2.pool_id, short_pool.id);
        assert_eq!(d2.affinity_outcome, VirtualAffinityOutcome::Hit);
        assert_eq!(backend.read_count(), 1);
    }

    #[test]
    fn virtual_selector_supports_all_reject_softmax_and_topk_random() {
        use dynamo_global_common::{SelectionMode, SelectorPolicy};

        let a = regional_pool("us-east-2", "a", "qwen", &["http://a:8000"]);
        let b = regional_pool("us-east-2", "b", "qwen", &["http://b:8000"]);
        let candidates = [&a, &b];
        let vp_map = HashMap::from([
            (a.id.clone(), "a".to_owned()),
            (b.id.clone(), "b".to_owned()),
        ]);

        // All-reject returns None.
        let reject_sel = Arc::new(
            SelectorPolicy {
                org_lists: BTreeMap::new(),
                app_lists: BTreeMap::new(),
                expr: "if(pool.load < 0.0, 0.0, reject)".to_owned(),
                selection: SelectionMode::ArgMin,
                prefix_hashing: None,
            }
            .compile()
            .unwrap(),
        );
        let reject_group = VirtualRouterGroup::new(
            "us-east-2",
            1,
            VirtualPolicy::Selector(
                VirtualSelectorPolicy::new(reject_sel).with_virtual_pools(vp_map.clone()),
            ),
            None,
        );
        assert!(
            reject_group
                .select_at(0.0, &RoutingRequest::new("qwen"), &candidates)
                .is_none()
        );

        // TopKRandom with k=2, epsilon=0.0 distributes across both pools deterministically.
        let topk_sel = Arc::new(
            SelectorPolicy {
                org_lists: BTreeMap::new(),
                app_lists: BTreeMap::new(),
                expr: "if(pool.vp == 'a', 1.0, 2.0)".to_owned(),
                selection: SelectionMode::TopKRandom { k: 2, epsilon: 0.0 },
                prefix_hashing: None,
            }
            .compile()
            .unwrap(),
        );
        let topk_group = VirtualRouterGroup::new(
            "us-east-2",
            1,
            VirtualPolicy::Selector(
                VirtualSelectorPolicy::new(topk_sel)
                    .with_virtual_pools(vp_map)
                    .with_rng_seed(12345),
            ),
            None,
        );
        let (mut a_cnt, mut b_cnt) = (0usize, 0usize);
        for i in 0..100 {
            let dec = topk_group
                .select_at(i as f64, &RoutingRequest::new("qwen"), &candidates)
                .unwrap();
            if dec.pool_id == a.id {
                a_cnt += 1;
            } else if dec.pool_id == b.id {
                b_cnt += 1;
            }
        }
        assert!(a_cnt > 25 && b_cnt > 25, "a={a_cnt} b={b_cnt}");
    }

    #[test]
    fn virtual_selector_adaptive_prefix_hashes_commits_splits_and_reports_telemetry() {
        use dynamo_global_common::{PrefixHashMode, PrefixHashingConfig, SelectionMode, SelectorPolicy};

        let p0 = regional_pool("us-east-2", "p0", "qwen", &["http://p0:8000"]);
        let p1 = regional_pool("us-east-2", "p1", "qwen", &["http://p1:8000"]);
        let p2 = regional_pool("us-east-2", "p2", "qwen", &["http://p2:8000"]);
        let p3 = regional_pool("us-east-2", "p3", "qwen", &["http://p3:8000"]);
        let pools = [&p0, &p1, &p2, &p3];
        let vp_map = HashMap::from([
            (p0.id.clone(), "p0".to_owned()),
            (p1.id.clone(), "p1".to_owned()),
            (p2.id.clone(), "p2".to_owned()),
            (p3.id.clone(), "p3".to_owned()),
        ]);

        let adaptive_sel = Arc::new(
            SelectorPolicy {
                org_lists: BTreeMap::new(),
                app_lists: BTreeMap::new(),
                expr: "coalesce(pool.hrw_rank, 0)".to_owned(),
                selection: SelectionMode::ArgMin,
                prefix_hashing: Some(PrefixHashingConfig {
                    mode: PrefixHashMode::Adaptive,
                    chunk_size: 64,
                    max_depth: 8,
                    min_samples: 8.0,
                    hot_share_factor: 1.5,
                    probe_samples: 12,
                    confirm_probe_samples: 24,
                    min_reuse_rate: 0.4,
                    max_top_child_share: 0.6,
                    ..PrefixHashingConfig::default()
                }),
            }
            .compile()
            .unwrap(),
        );
        let group = VirtualRouterGroup::new(
            "us-east-2",
            1,
            VirtualPolicy::Selector(
                VirtualSelectorPolicy::new(adaptive_sel).with_virtual_pools(vp_map),
            ),
            None,
        );

        // Shared 2-block system prompt [1001, 1002], diverging at depth 2 into 4 reused sub-prefixes.
        let mut distinct_after_split = std::collections::HashSet::new();
        for i in 0..80u64 {
            let sub_branch = 5000 + (i % 4);
            let hashes = [1001u64, 1002, sub_branch, 9000 + i];
            let req = RoutingRequest::new("qwen").with_prefix_hashes(Some(&hashes));
            let dec = group.select_at((i * 10) as f64, &req, &pools).unwrap();
            if i >= 40 {
                distinct_after_split.insert(dec.pool_id);
            }
        }

        let telem = group
            .prefix_hasher_telemetry()
            .expect("telemetry must be populated after HRW requests");
        assert!(
            telem.splits_committed >= 1,
            "expected adaptive split to commit on shared prefix diverging into 4 reused branches: {telem:?}"
        );
        assert!(telem.active_splits >= 1);
        assert_eq!(telem.max_active_split_depth, 2);
        assert!(
            distinct_after_split.len() >= 2,
            "expected traffic to fan out across multiple pools after split, got {distinct_after_split:?}"
        );
    }
}
