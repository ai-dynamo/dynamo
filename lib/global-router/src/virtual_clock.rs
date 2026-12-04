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

use dynamo_global_common::PoolId;
use parking_lot::Mutex;

use crate::affinity::{
    AffinityBinding, AffinityConfig, AffinityError, AffinityKey, AffinityStats, Breaker,
    CacheStats, Expected, StoreBackedSessionAffinity, WriteOutcome, headroom, place_at,
};
use crate::load::{InFlightGuard, InFlightTracker};
use crate::pool::Pool;
use crate::selector::{Cursors, RoutingRequest, reachable};
use crate::signals::{LoadReport, PoolSignals, RelaySource};

/// Virtual-clock policy configuration for a [`VirtualRouterGroup`].
#[derive(Clone, Debug)]
pub enum VirtualPolicy {
    RoundRobin,
    LeastInFlight,
    Affinity(VirtualAffinityPolicy),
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
        })
    }

    pub fn config(&self) -> &VirtualAffinityStoreConfig {
        &self.config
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
        if entries.contains_key(key) {
            entries.insert(key.clone(), (binding, now_ms));
        } else if entries.len() < self.capacity {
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
    breaker: Breaker,
    cache: Option<VirtualAffinityCache>,
    affinity_stats: Arc<AffinityStats>,
    cache_stats: Arc<CacheStats>,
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
        let mut replicas = Vec::with_capacity(replica_count);
        for _ in 0..replica_count {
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
                _ => (Breaker::new(Default::default()), None),
            };
            replicas.push(VirtualReplica {
                in_flight,
                signals,
                rr_pools: Cursors::default(),
                lif_ties: AtomicUsize::new(0),
                breaker,
                cache,
                affinity_stats,
                cache_stats,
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
                let reachable_pools: Vec<&Pool> =
                    candidates.iter().copied().filter(|p| reachable(p)).collect();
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
        }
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
}
