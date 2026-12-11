// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adaptive branch-point prefix hashing for zero-tokenizer consistent hashing.
//!
//! Requests start by hashing the first canonical chunk (`depth = 0`). When a
//! terminal `(depth, hash)` attracts more than a fair share of a scope's
//! recent traffic (tracked via lazy exponential decay), the hasher probes a
//! small window of subsequent requests to locate the earliest chunk depth
//! `j* > depth` where prompts diverge (path compression across multi-chunk
//! shared prefixes such as long system prompts).
//!
//! A split `depth -> j*` is committed only if children at `j*` spread load
//! (`top_child_share <= max_top_child_share`) and exhibit genuine reuse
//! (`reuse_rate >= min_reuse_rate`). When Stage 1 (`probe_samples`) finds a
//! well-spread divergence whose reuse is not yet above `min_reuse_rate` (e.g.,
//! hundreds of concurrent conversations sharing one system prompt), the probe
//! enters a depth-locked Stage 2 confirmation window (`confirm_probe_samples`)
//! at `j*` before committing or rejecting. This splits high-concurrency shared
//! system prompts while still refusing to split hot documents followed by
//! unique one-off user turns, preserving KV cache locality.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use dashmap::DashMap;
use dynamo_global_common::{PrefixHashMode, PrefixHashingConfig};
use parking_lot::{Mutex, RwLock};
use xxhash_rust::xxh3::{xxh3_64, xxh3_64_with_seed};

use super::prompt::{ChunkCursor, ChunkHash, PromptPrefix};

const SCOPE_SEED_2: u64 = 0x9e37_79b9_7f4a_7c15;

/// Configuration for [`AdaptivePrefixHasher`].
#[derive(Clone, Debug)]
pub struct AdaptivePrefixConfig {
    /// Whether adaptive branch-point splitting is enabled. When `false`,
    /// always hashes chunk `0` (leading-chunk consistent hashing).
    pub enabled: bool,
    /// Size of each canonical prompt chunk in bytes.
    pub chunk_size: usize,
    /// Maximum chunk depth inspected during path-compressed probing
    /// (covering up to `chunk_size * max_depth` canonical bytes).
    pub max_depth: u16,
    /// Exponential-decay half-life for terminal traffic weights.
    pub half_life: Duration,
    /// Minimum decayed request weight for a scope before hot-partition
    /// detection activates (prevents cold-start noise).
    pub min_samples: f64,
    /// Hotness threshold multiplier relative to `1 / num_pools`. A terminal
    /// is considered hot when its traffic share exceeds
    /// `(hot_share_factor / num_pools).clamp(0.05, 0.90)`.
    pub hot_share_factor: f64,
    /// Number of requests sampled in Stage 1 while locating the earliest
    /// well-spread branch depth.
    pub probe_samples: usize,
    /// Maximum total samples (including Stage 1) collected in Stage 2
    /// depth-locked confirmation when Stage 1 finds a well-spread divergence
    /// whose reuse rate has not yet reached `min_reuse_rate` (for example,
    /// hundreds of concurrent conversations sharing a system prompt).
    pub confirm_probe_samples: usize,
    /// Minimum repeat fraction `(n_reaching - distinct) / n_reaching` at the
    /// candidate branch depth required to commit a split.
    pub min_reuse_rate: f64,
    /// Maximum share of the single largest child at the candidate branch depth;
    /// prevents splitting when almost all traffic would remain in one bucket.
    pub max_top_child_share: f64,
    /// Cooldown before re-probing a terminal whose split was rejected.
    pub probe_cooldown: Duration,
    /// Idle duration after which an unused split entry is pruned.
    pub idle_ttl: Duration,
    /// Maximum active entries in a scope's split table.
    pub max_split_entries: usize,
    /// Maximum terminals tracked in a scope's heavy-hitter table.
    pub max_tracked_terminals: usize,
    /// Maximum `(model, tenant)` scopes retained before idle scopes are
    /// reclaimed.
    pub max_tracked_scopes: usize,
}

impl Default for AdaptivePrefixConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            chunk_size: 4096,
            max_depth: 160,
            half_life: Duration::from_secs(30),
            min_samples: 32.0,
            hot_share_factor: 1.0,
            probe_samples: 64,
            confirm_probe_samples: 1024,
            min_reuse_rate: 0.20,
            max_top_child_share: 0.85,
            probe_cooldown: Duration::from_secs(30),
            idle_ttl: Duration::from_secs(300),
            max_split_entries: 64,
            max_tracked_terminals: 64,
            max_tracked_scopes: 1024,
        }
    }
}

impl AdaptivePrefixConfig {
    /// Converts an ASL [`PrefixHashingConfig`] into an [`AdaptivePrefixConfig`].
    pub fn from_selector_config(cfg: &PrefixHashingConfig) -> Self {
        Self {
            enabled: matches!(cfg.mode, PrefixHashMode::Adaptive),
            chunk_size: cfg.chunk_size,
            max_depth: cfg.max_depth,
            half_life: Duration::from_secs(cfg.half_life_secs),
            min_samples: cfg.min_samples,
            hot_share_factor: cfg.hot_share_factor,
            probe_samples: cfg.probe_samples,
            confirm_probe_samples: cfg.confirm_probe_samples,
            min_reuse_rate: cfg.min_reuse_rate,
            max_top_child_share: cfg.max_top_child_share,
            idle_ttl: Duration::from_secs(cfg.idle_ttl_secs),
            ..Self::default()
        }
    }
}

/// Cumulative counters for adaptive prefix hashing (primarily for inspection
/// and tests).
#[derive(Debug, Default)]
pub struct AdaptivePrefixStats {
    pub splits_committed: AtomicU64,
    pub splits_rejected: AtomicU64,
    pub splits_pruned: AtomicU64,
}

/// Point-in-time snapshot of adaptive prefix hashing state exposed to online
/// control-plane telemetry (e.g. `fleet-sim-mcp` `query_telemetry`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AdaptivePrefixTelemetry {
    pub splits_committed: u64,
    pub splits_rejected: u64,
    pub splits_pruned: u64,
    pub active_scopes: usize,
    pub active_splits: usize,
    pub max_active_split_depth: u16,
    pub split_depth_histogram: BTreeMap<u16, usize>,
}

trait ChunkStream {
    fn next_chunk(&mut self) -> Option<ChunkHash>;
}

impl ChunkStream for ChunkCursor<'_> {
    #[inline]
    fn next_chunk(&mut self) -> Option<ChunkHash> {
        ChunkCursor::next_chunk(self)
    }
}

struct SliceChunkStream<'a> {
    hashes: &'a [u64],
    idx: usize,
}

impl<'a> SliceChunkStream<'a> {
    fn new(hashes: &'a [u64]) -> Self {
        Self { hashes, idx: 0 }
    }
}

impl ChunkStream for SliceChunkStream<'_> {
    #[inline]
    fn next_chunk(&mut self) -> Option<ChunkHash> {
        let &hash = self.hashes.get(self.idx)?;
        self.idx += 1;
        Some(ChunkHash { hash, full: true })
    }
}

#[derive(Debug)]
struct SplitEntry {
    next_depth: u16,
    /// Milliseconds since [`ScopeAdaptiveState::created_at`], updated via a
    /// relaxed atomic max only when a prompt actually reaches `next_depth`.
    last_seen_ms: AtomicU64,
}

#[derive(Debug)]
struct Probe {
    /// For each sampled request, the chained hashes at depths
    /// `origin_depth + 1, origin_depth + 2, ...` for full chunks only.
    samples: Vec<Vec<u64>>,
}

impl Probe {
    fn with_capacity(probe_samples: usize) -> Self {
        Self {
            samples: Vec::with_capacity(probe_samples),
        }
    }
}

/// Stage 2 depth-locked confirmation state for a candidate split depth `j*`.
#[derive(Debug)]
struct ConfirmProbe {
    candidate_depth: u16,
    total_seen: usize,
    n_reaching: usize,
    seen: HashSet<u64>,
}

#[derive(Debug)]
enum ProbeState {
    Idle,
    Probing(Probe),
    Confirming(ConfirmProbe),
    Cooldown { until: Instant },
}

#[derive(Debug)]
enum ProbeAction {
    None,
    Stage1,
    Stage2(u16),
}

#[derive(Debug)]
struct TerminalStat {
    weight: f64,
    last_updated: Instant,
    probe: ProbeState,
}

#[derive(Debug)]
struct TerminalTracker {
    total_weight: f64,
    total_updated_at: Instant,
    /// Raw observation count since the last idle gap (`> idle_ttl`). Gates
    /// `min_samples` independently of arrival rate so low-RPS long-context
    /// deployments (e.g. `0.25 req/s`, where a 60s EWMA asymptotes below 32)
    /// still trigger probing once enough requests have been seen.
    recent_samples: u64,
    /// Monotonic watermark preventing concurrent threads from moving the clock
    /// backwards after reading `Instant::now()` before taking the lock.
    last_now: Instant,
    terminals: HashMap<(u16, u64), TerminalStat>,
    ops: u64,
}

#[derive(Debug)]
struct ScopeAdaptiveState {
    created_at: Instant,
    last_active_ms: AtomicU64,
    splits: RwLock<HashMap<(u16, u64), SplitEntry>>,
    tracker: Mutex<TerminalTracker>,
}

impl ScopeAdaptiveState {
    fn new(now: Instant) -> Self {
        Self {
            created_at: now,
            last_active_ms: AtomicU64::new(0),
            splits: RwLock::new(HashMap::new()),
            tracker: Mutex::new(TerminalTracker {
                total_weight: 0.0,
                total_updated_at: now,
                recent_samples: 0,
                last_now: now,
                terminals: HashMap::new(),
                ops: 0,
            }),
        }
    }

    #[inline]
    fn elapsed_ms(&self, now: Instant) -> u64 {
        now.saturating_duration_since(self.created_at)
            .as_millis()
            .min(u128::from(u64::MAX)) as u64
    }
}

/// 128-bit scope key derived from `(model, tenant)` without heap allocation.
#[inline]
fn scope_key(model: &str, tenant: &str) -> (u64, u64) {
    let model_seed = xxh3_64(model.as_bytes());
    let k1 = xxh3_64_with_seed(tenant.as_bytes(), model_seed);
    let tenant_seed = xxh3_64_with_seed(tenant.as_bytes(), SCOPE_SEED_2);
    let k2 = xxh3_64_with_seed(model.as_bytes(), tenant_seed);
    (k1, k2)
}

/// Per-`(model, tenant)` adaptive prefix hasher.
#[derive(Debug)]
pub struct AdaptivePrefixHasher {
    config: AdaptivePrefixConfig,
    scopes: DashMap<(u64, u64), Arc<ScopeAdaptiveState>>,
    stats: Arc<AdaptivePrefixStats>,
}

impl AdaptivePrefixHasher {
    pub fn new(config: AdaptivePrefixConfig) -> Self {
        Self::with_stats(config, Arc::default())
    }

    pub fn with_stats(config: AdaptivePrefixConfig, stats: Arc<AdaptivePrefixStats>) -> Self {
        Self {
            config,
            scopes: DashMap::new(),
            stats,
        }
    }

    pub fn stats(&self) -> Arc<AdaptivePrefixStats> {
        self.stats.clone()
    }

    /// Returns a point-in-time telemetry snapshot of active scopes and split
    /// depths so an outer controller or online planner can tune `max_depth`,
    /// `fixed_depth`, or `min_reuse_rate`.
    pub fn snapshot_telemetry(&self) -> AdaptivePrefixTelemetry {
        let mut active_splits = 0usize;
        let mut max_depth = 0u16;
        let mut histogram: BTreeMap<u16, usize> = BTreeMap::new();
        for entry in self.scopes.iter() {
            let splits = entry.value().splits.read();
            for split in splits.values() {
                active_splits += 1;
                max_depth = max_depth.max(split.next_depth);
                *histogram.entry(split.next_depth).or_insert(0) += 1;
            }
        }
        AdaptivePrefixTelemetry {
            splits_committed: self.stats.splits_committed.load(Ordering::Relaxed),
            splits_rejected: self.stats.splits_rejected.load(Ordering::Relaxed),
            splits_pruned: self.stats.splits_pruned.load(Ordering::Relaxed),
            active_scopes: self.scopes.len(),
            active_splits,
            max_active_split_depth: max_depth,
            split_depth_histogram: histogram,
        }
    }

    /// Computes chained chunk hashes `[h0, h1, ...]` up to `max_chunks` for an
    /// HTTP [`PromptPrefix`], powering explicit-depth ASL builtins
    /// (`hrw_rank_at(depth)` / `hrw_score_at(depth)`).
    pub fn chunk_hashes_for_prefix(
        &self,
        model: &str,
        tenant: &str,
        prefix: &PromptPrefix<'_>,
        max_chunks: usize,
    ) -> Vec<u64> {
        let key = scope_key(model, tenant);
        let mut cursor = prefix.chunks(self.config.chunk_size);
        let mut out = Vec::new();
        let mut acc = key.0;
        for _ in 0..max_chunks {
            let Some(chunk) = cursor.next_chunk() else {
                break;
            };
            acc = mix_prefix(acc, chunk.hash);
            out.push(acc);
            if !chunk.full {
                break;
            }
        }
        out
    }

    /// Computes chained chunk hashes `[h0, h1, ...]` up to `max_chunks` for
    /// pre-hashed prefix slices (e.g., KV block prefix hashes from offline
    /// fleet traces), matching [`Self::resolve_chunk_hashes_at`].
    pub fn chunk_hashes_for_slice(
        &self,
        model: &str,
        tenant: &str,
        chunk_hashes: &[u64],
        max_chunks: usize,
    ) -> Vec<u64> {
        let key = scope_key(model, tenant);
        let mut out = Vec::with_capacity(chunk_hashes.len().min(max_chunks));
        let mut acc = key.0;
        for &h in chunk_hashes.iter().take(max_chunks) {
            acc = mix_prefix(acc, h);
            out.push(acc);
        }
        out
    }

    /// Resolves pre-hashed prefix chunks (e.g., KV block prefix hashes from
    /// offline fleet traces) through the exact same adaptive split table as
    /// live HTTP byte streams.
    pub fn resolve_chunk_hashes_at(
        &self,
        model: &str,
        tenant: &str,
        chunk_hashes: &[u64],
        num_pools: usize,
        update_stats: bool,
        now: Instant,
    ) -> Option<u64> {
        let mut stream = SliceChunkStream::new(chunk_hashes);
        self.resolve_stream_at(
            model,
            tenant,
            &mut stream,
            chunk_hashes.len(),
            num_pools,
            update_stats,
            now,
        )
    }

    fn scope_state(&self, key: (u64, u64), now: Instant) -> Arc<ScopeAdaptiveState> {
        if let Some(existing) = self.scopes.get(&key) {
            return Arc::clone(existing.value());
        }
        if self.config.max_tracked_scopes > 0 && self.scopes.len() >= self.config.max_tracked_scopes
        {
            self.reclaim_idle_scopes(now);
        }
        let entry = self
            .scopes
            .entry(key)
            .or_insert_with(|| Arc::new(ScopeAdaptiveState::new(now)));
        Arc::clone(entry.value())
    }

    fn reclaim_idle_scopes(&self, now: Instant) {
        let ttl_ms = self
            .config
            .idle_ttl
            .saturating_mul(2)
            .as_millis()
            .min(u128::from(u64::MAX)) as u64;
        self.scopes.retain(|_, state| {
            let now_ms = state.elapsed_ms(now);
            let last = state.last_active_ms.load(Ordering::Relaxed);
            now_ms.saturating_sub(last) <= ttl_ms
        });
        if self.scopes.len() >= self.config.max_tracked_scopes {
            let oldest = self
                .scopes
                .iter()
                .max_by_key(|entry| {
                    let state = entry.value();
                    state
                        .elapsed_ms(now)
                        .saturating_sub(state.last_active_ms.load(Ordering::Relaxed))
                })
                .map(|entry| *entry.key());
            if let Some(oldest_key) = oldest {
                self.scopes.remove(&oldest_key);
            }
        }
    }

    /// Resolves `prefix` for `(model, tenant)` into a stable 64-bit routing
    /// hash, updating recency-weighted traffic statistics and adaptive branch
    /// points when `update_stats` is `true`.
    pub fn resolve_at(
        &self,
        model: &str,
        tenant: &str,
        prefix: &PromptPrefix<'_>,
        num_pools: usize,
        update_stats: bool,
        now: Instant,
    ) -> Option<u64> {
        let mut cursor = prefix.chunks(self.config.chunk_size);
        let est_chunks = prefix.byte_len() / self.config.chunk_size.max(1);
        self.resolve_stream_at(
            model,
            tenant,
            &mut cursor,
            est_chunks,
            num_pools,
            update_stats,
            now,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_stream_at<S: ChunkStream>(
        &self,
        model: &str,
        tenant: &str,
        cursor: &mut S,
        est_chunks: usize,
        num_pools: usize,
        update_stats: bool,
        now: Instant,
    ) -> Option<u64> {
        let first = cursor.next_chunk()?;
        let key = scope_key(model, tenant);
        let h0 = mix_prefix(key.0, first.hash);

        if !self.config.enabled || self.config.max_depth <= 1 {
            return Some(h0);
        }

        let scope_state = self.scope_state(key, now);
        let now_ms = scope_state.elapsed_ms(now);
        let last_active = scope_state.last_active_ms.load(Ordering::Relaxed);
        if now_ms > last_active {
            scope_state
                .last_active_ms
                .fetch_max(now_ms, Ordering::Relaxed);
        }
        let ttl_ms = self.config.idle_ttl.as_millis().min(u128::from(u64::MAX)) as u64;

        // 1. Walk the path-compressed split table starting from (0, h0).
        let mut depth: u16 = 0;
        let mut hash: u64 = h0;
        let mut can_advance = first.full;
        let mut hit_short_internal = false;

        while can_advance {
            let lookup = {
                let splits = scope_state.splits.read();
                match splits.get(&(depth, hash)) {
                    Some(entry) => {
                        let last = entry.last_seen_ms.load(Ordering::Relaxed);
                        if now_ms.saturating_sub(last) > ttl_ms {
                            SplitLookup::Expired
                        } else {
                            SplitLookup::Active(entry.next_depth)
                        }
                    }
                    None => SplitLookup::Missing,
                }
            };

            let next_depth = match lookup {
                SplitLookup::Active(next_depth) => next_depth,
                SplitLookup::Missing => break,
                SplitLookup::Expired => {
                    let mut splits = scope_state.splits.write();
                    if let Some(entry) = splits.get(&(depth, hash))
                        && now_ms.saturating_sub(entry.last_seen_ms.load(Ordering::Relaxed))
                            > ttl_ms
                    {
                        splits.remove(&(depth, hash));
                        self.stats.splits_pruned.fetch_add(1, Ordering::Relaxed);
                    }
                    break;
                }
            };

            let pre_depth = depth;
            let pre_hash = hash;
            let mut reached = true;
            while depth < next_depth {
                match cursor.next_chunk() {
                    Some(chunk) if chunk.full => {
                        depth += 1;
                        hash = mix_prefix(hash, chunk.hash);
                    }
                    _ => {
                        reached = false;
                        can_advance = false;
                        break;
                    }
                }
            }
            if !reached {
                // Prompt ended before `next_depth`: keep the pre-hop hash so
                // shorter multi-turn conversations stay pinned rather than
                // drifting on every turn, and do not refresh `last_seen_ms`
                // so a stale deep split can expire via `idle_ttl`.
                depth = pre_depth;
                hash = pre_hash;
                hit_short_internal = true;
                break;
            }
            // Refresh `last_seen_ms` only after confirming the prompt reached
            // `next_depth`.
            let splits = scope_state.splits.read();
            if let Some(entry) = splits.get(&(pre_depth, pre_hash))
                && now_ms > entry.last_seen_ms.load(Ordering::Relaxed)
            {
                entry.last_seen_ms.fetch_max(now_ms, Ordering::Relaxed);
            }
        }

        if !update_stats || hit_short_internal {
            return Some(hash);
        }

        // 2. Update lazy exponential-decay traffic weights under `tracker`.
        let terminal_key = (depth, hash);
        let half_life_secs = self.config.half_life.as_secs_f64().max(0.001);
        let (should_prune, probe_action, effective_now) = {
            let mut tracker = scope_state.tracker.lock();
            let now = now.max(tracker.last_now);
            tracker.last_now = now;
            tracker.ops = tracker.ops.wrapping_add(1);
            let should_prune = tracker.ops.is_multiple_of(64);

            let dt = now.saturating_duration_since(tracker.total_updated_at);
            if dt > self.config.idle_ttl {
                tracker.recent_samples = 0;
            }
            tracker.recent_samples = tracker.recent_samples.saturating_add(1);
            let total_decay = decay_factor(dt, half_life_secs);
            tracker.total_weight = tracker.total_weight * total_decay + 1.0;
            tracker.total_updated_at = now;
            let total_weight = tracker.total_weight;
            let recent_samples = tracker.recent_samples;

            if !tracker.terminals.contains_key(&terminal_key)
                && tracker.terminals.len() >= self.config.max_tracked_terminals
            {
                evict_lightest_terminal(&mut tracker.terminals, now, half_life_secs);
            }

            let term = tracker
                .terminals
                .entry(terminal_key)
                .or_insert_with(|| TerminalStat {
                    weight: 0.0,
                    last_updated: now,
                    probe: ProbeState::Idle,
                });
            let term_decay = decay_factor(
                now.saturating_duration_since(term.last_updated),
                half_life_secs,
            );
            term.weight = term.weight * term_decay + 1.0;
            term.last_updated = now;
            let share = term.weight / total_weight;

            if let ProbeState::Cooldown { until } = term.probe
                && now >= until
            {
                term.probe = ProbeState::Idle;
            }

            if matches!(term.probe, ProbeState::Idle)
                && num_pools > 1
                && can_advance
                && depth + 1 < self.config.max_depth
                && (recent_samples as f64) >= self.config.min_samples
            {
                let hot_threshold =
                    (self.config.hot_share_factor / num_pools as f64).clamp(0.05, 0.90);
                if share > hot_threshold {
                    term.probe =
                        ProbeState::Probing(Probe::with_capacity(self.config.probe_samples));
                }
            }

            let action = match &term.probe {
                ProbeState::Probing(_) => ProbeAction::Stage1,
                ProbeState::Confirming(confirm) => ProbeAction::Stage2(confirm.candidate_depth),
                ProbeState::Idle | ProbeState::Cooldown { .. } => ProbeAction::None,
            };
            (should_prune, action, now)
        };

        // 3. Periodically prune idle splits outside `tracker`.
        let effective_now_ms = scope_state.elapsed_ms(effective_now);
        if should_prune && !scope_state.splits.read().is_empty() {
            let mut splits = scope_state.splits.write();
            let before = splits.len();
            splits.retain(|_, entry| {
                effective_now_ms.saturating_sub(entry.last_seen_ms.load(Ordering::Relaxed))
                    <= ttl_ms
            });
            let removed = before.saturating_sub(splits.len()) as u64;
            if removed > 0 {
                self.stats
                    .splits_pruned
                    .fetch_add(removed, Ordering::Relaxed);
            }
        }

        // 4. Collect probe chunks outside locks, then record the sample.
        match probe_action {
            ProbeAction::None => {}
            ProbeAction::Stage1 => {
                let remaining = usize::from(self.config.max_depth.saturating_sub(depth + 1));
                let mut sample = Vec::with_capacity(remaining.min(est_chunks));
                let mut chain = hash;
                for _ in 0..remaining {
                    match cursor.next_chunk() {
                        Some(chunk) if chunk.full => {
                            chain = mix_prefix(chain, chunk.hash);
                            sample.push(chain);
                        }
                        _ => break,
                    }
                }

                let committed_next_depth = {
                    let mut tracker = scope_state.tracker.lock();
                    let now = effective_now.max(tracker.last_now);
                    tracker.last_now = now;
                    let mut outcome = None;
                    if let Some(term) = tracker.terminals.get_mut(&terminal_key)
                        && let ProbeState::Probing(ref mut probe) = term.probe
                    {
                        probe.samples.push(sample);
                        if probe.samples.len() >= self.config.probe_samples {
                            outcome = Some(evaluate_probe(
                                depth,
                                &probe.samples,
                                self.config.max_depth,
                                self.config.min_reuse_rate,
                                self.config.max_top_child_share,
                            ));
                        }
                    }
                    match outcome {
                        Some(ProbeOutcome::Commit(next_depth)) => {
                            tracker.terminals.remove(&terminal_key);
                            Some(next_depth)
                        }
                        Some(ProbeOutcome::NeedsConfirm(confirm)) => {
                            if self.config.confirm_probe_samples <= confirm.total_seen {
                                if let Some(term) = tracker.terminals.get_mut(&terminal_key) {
                                    term.probe = ProbeState::Cooldown {
                                        until: now + self.config.probe_cooldown,
                                    };
                                }
                                self.stats.splits_rejected.fetch_add(1, Ordering::Relaxed);
                                tracing::debug!(
                                    model,
                                    depth,
                                    "rejected adaptive prefix split; entering cooldown"
                                );
                            } else if let Some(term) = tracker.terminals.get_mut(&terminal_key) {
                                term.probe = ProbeState::Confirming(confirm);
                            }
                            None
                        }
                        Some(ProbeOutcome::Reject) => {
                            if let Some(term) = tracker.terminals.get_mut(&terminal_key) {
                                term.probe = ProbeState::Cooldown {
                                    until: now + self.config.probe_cooldown,
                                };
                            }
                            self.stats.splits_rejected.fetch_add(1, Ordering::Relaxed);
                            tracing::debug!(
                                model,
                                depth,
                                "rejected adaptive prefix split; entering cooldown"
                            );
                            None
                        }
                        None => None,
                    }
                };

                if let Some(next_depth) = committed_next_depth {
                    self.commit_split(
                        &scope_state,
                        model,
                        terminal_key,
                        next_depth,
                        effective_now_ms,
                    );
                }
            }
            ProbeAction::Stage2(candidate_depth) => {
                let steps = usize::from(candidate_depth.saturating_sub(depth));
                let mut chain = hash;
                let mut reached_candidate = steps > 0;
                for _ in 0..steps {
                    match cursor.next_chunk() {
                        Some(chunk) if chunk.full => {
                            chain = mix_prefix(chain, chunk.hash);
                        }
                        _ => {
                            reached_candidate = false;
                            break;
                        }
                    }
                }
                let child_hash = reached_candidate.then_some(chain);

                let committed_next_depth = {
                    let mut tracker = scope_state.tracker.lock();
                    let now = effective_now.max(tracker.last_now);
                    tracker.last_now = now;
                    let mut commit = None;
                    let mut reject = false;
                    if let Some(term) = tracker.terminals.get_mut(&terminal_key)
                        && let ProbeState::Confirming(ref mut confirm) = term.probe
                        && confirm.candidate_depth == candidate_depth
                    {
                        confirm.total_seen += 1;
                        if let Some(h) = child_hash {
                            confirm.n_reaching += 1;
                            confirm.seen.insert(h);
                        }
                        let enough_reach = confirm.n_reaching * 2 >= confirm.total_seen;
                        let reuse_rate = if confirm.n_reaching > 0 {
                            (confirm.n_reaching - confirm.seen.len()) as f64
                                / confirm.n_reaching as f64
                        } else {
                            0.0
                        };
                        if enough_reach && reuse_rate >= self.config.min_reuse_rate {
                            commit = Some(confirm.candidate_depth);
                        } else if confirm.total_seen >= self.config.confirm_probe_samples {
                            reject = true;
                        }
                    }
                    if let Some(next_depth) = commit {
                        tracker.terminals.remove(&terminal_key);
                        Some(next_depth)
                    } else if reject {
                        if let Some(term) = tracker.terminals.get_mut(&terminal_key) {
                            term.probe = ProbeState::Cooldown {
                                until: now + self.config.probe_cooldown,
                            };
                        }
                        self.stats.splits_rejected.fetch_add(1, Ordering::Relaxed);
                        tracing::debug!(
                            model,
                            depth,
                            candidate_depth,
                            "rejected adaptive prefix split after confirmation; entering cooldown"
                        );
                        None
                    } else {
                        None
                    }
                };

                if let Some(next_depth) = committed_next_depth {
                    self.commit_split(
                        &scope_state,
                        model,
                        terminal_key,
                        next_depth,
                        effective_now_ms,
                    );
                }
            }
        }

        Some(hash)
    }

    fn commit_split(
        &self,
        scope_state: &ScopeAdaptiveState,
        model: &str,
        terminal_key: (u16, u64),
        next_depth: u16,
        now_ms: u64,
    ) {
        let mut splits = scope_state.splits.write();
        if splits.len() >= self.config.max_split_entries {
            evict_oldest_split(&mut splits);
        }
        splits.insert(
            terminal_key,
            SplitEntry {
                next_depth,
                last_seen_ms: AtomicU64::new(now_ms),
            },
        );
        self.stats.splits_committed.fetch_add(1, Ordering::Relaxed);
        tracing::debug!(
            model,
            from_depth = terminal_key.0,
            to_depth = next_depth,
            "committed adaptive prefix split point"
        );
    }

    /// Number of active split points currently learned for `(model, tenant)`.
    #[cfg(test)]
    pub(crate) fn split_count(&self, model: &str, tenant: &str) -> usize {
        self.scopes
            .get(&scope_key(model, tenant))
            .map_or(0, |entry| entry.splits.read().len())
    }
}

enum SplitLookup {
    Active(u16),
    Expired,
    Missing,
}

enum ProbeOutcome {
    Commit(u16),
    NeedsConfirm(ConfirmProbe),
    Reject,
}

/// Evaluates a completed Stage 1 probe to find the earliest divergent chunk
/// depth `j* > origin_depth` that spreads load (`top_child_share <=
/// max_top_child_share`). Depths where a single outlier creates `distinct > 1`
/// while `top_child_share > max_top_child_share` are skipped so the probe keeps
/// walking the dominant shared prefix.
fn evaluate_probe(
    origin_depth: u16,
    samples: &[Vec<u64>],
    max_depth: u16,
    min_reuse_rate: f64,
    max_top_child_share: f64,
) -> ProbeOutcome {
    let total_samples = samples.len();
    if total_samples < 2 {
        return ProbeOutcome::Reject;
    }
    let width = usize::from(max_depth.saturating_sub(origin_depth + 1));
    let mut counts: HashMap<u64, usize> = HashMap::new();

    for offset in 0..width {
        counts.clear();
        let mut n_reaching = 0usize;
        for sample in samples {
            if let Some(&h) = sample.get(offset) {
                n_reaching += 1;
                *counts.entry(h).or_insert(0) += 1;
            }
        }
        // Require at least half the sampled prompts to reach this chunk depth.
        if n_reaching * 2 < total_samples {
            return ProbeOutcome::Reject;
        }
        let distinct = counts.len();
        if distinct <= 1 {
            continue;
        }
        let top_child = counts.values().copied().max().unwrap_or(0);
        let top_child_share = top_child as f64 / n_reaching as f64;
        if top_child_share > max_top_child_share {
            // A dominant prefix still carries almost all traffic (e.g. a single
            // early outlier); keep walking deeper along that prefix.
            continue;
        }
        let candidate_depth = origin_depth + 1 + offset as u16;
        let reuse_rate = (n_reaching - distinct) as f64 / n_reaching as f64;
        if reuse_rate >= min_reuse_rate {
            return ProbeOutcome::Commit(candidate_depth);
        }
        let seen: HashSet<u64> = counts.keys().copied().collect();
        return ProbeOutcome::NeedsConfirm(ConfirmProbe {
            candidate_depth,
            total_seen: total_samples,
            n_reaching,
            seen,
        });
    }

    ProbeOutcome::Reject
}

fn evict_lightest_terminal(
    terminals: &mut HashMap<(u16, u64), TerminalStat>,
    now: Instant,
    half_life_secs: f64,
) {
    let mut candidate: Option<((u16, u64), f64)> = None;
    let mut fallback: Option<((u16, u64), f64)> = None;

    for (&key, stat) in terminals.iter_mut() {
        let decay = decay_factor(
            now.saturating_duration_since(stat.last_updated),
            half_life_secs,
        );
        stat.weight *= decay;
        stat.last_updated = now;

        let is_probing = matches!(
            stat.probe,
            ProbeState::Probing(_) | ProbeState::Confirming(_)
        );
        if !is_probing && candidate.is_none_or(|(_, w)| stat.weight < w) {
            candidate = Some((key, stat.weight));
        }
        if fallback.is_none_or(|(_, w)| stat.weight < w) {
            fallback = Some((key, stat.weight));
        }
    }

    if let Some((key, _)) = candidate.or(fallback) {
        terminals.remove(&key);
    }
}

fn evict_oldest_split(split_table: &mut HashMap<(u16, u64), SplitEntry>) {
    if let Some((&oldest_key, _)) = split_table
        .iter()
        .min_by_key(|(_, entry)| entry.last_seen_ms.load(Ordering::Relaxed))
    {
        split_table.remove(&oldest_key);
    }
}

#[inline]
fn decay_factor(elapsed: Duration, half_life_secs: f64) -> f64 {
    let dt = elapsed.as_secs_f64();
    if dt <= 0.0 {
        1.0
    } else {
        (-dt / half_life_secs).exp2()
    }
}

#[inline]
pub(crate) fn mix_prefix(prev: u64, chunk_hash: u64) -> u64 {
    xxh3_64_with_seed(&chunk_hash.to_le_bytes(), prev)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use crate::affinity::ANONYMOUS_TENANT;

    use super::*;

    fn test_config() -> AdaptivePrefixConfig {
        AdaptivePrefixConfig {
            chunk_size: 64,
            max_depth: 12,
            min_samples: 16.0,
            probe_samples: 32,
            confirm_probe_samples: 96,
            min_reuse_rate: 0.20,
            max_top_child_share: 0.85,
            probe_cooldown: Duration::from_secs(30),
            idle_ttl: Duration::from_secs(60),
            ..AdaptivePrefixConfig::default()
        }
    }

    #[test]
    fn skips_multi_chunk_shared_system_prompt_and_pins_multi_turn_conversations() {
        let hasher = AdaptivePrefixHasher::new(test_config());
        let start = Instant::now();
        // 160-byte shared system prompt spans chunks 0, 1, and half of chunk 2
        // (chunk_size = 64 -> divergence occurs at chunk 2).
        let sys = "S".repeat(160);
        let repos: Vec<String> = (0..12)
            .map(|i| format!("{sys}REPO-{i:02}-{}", "R".repeat(96)))
            .collect();

        // Warm up past min_samples (16) + probe_samples (32).
        for step in 0..80 {
            let prompt = &repos[step % repos.len()];
            let prefix = PromptPrefix::from_raw_bytes(prompt.as_bytes());
            let _ = hasher.resolve_at(
                "kimi",
                ANONYMOUS_TENANT,
                &prefix,
                4,
                true,
                start + Duration::from_millis(step as u64 * 20),
            );
        }

        assert_eq!(hasher.split_count("kimi", ANONYMOUS_TENANT), 1);
        assert_eq!(hasher.stats().splits_committed.load(Ordering::Relaxed), 1);

        // Distinct repos now produce distinct routing hashes.
        let hashes: HashSet<u64> = repos
            .iter()
            .map(|p| {
                let prefix = PromptPrefix::from_raw_bytes(p.as_bytes());
                hasher
                    .resolve_at(
                        "kimi",
                        ANONYMOUS_TENANT,
                        &prefix,
                        4,
                        false,
                        start + Duration::from_secs(2),
                    )
                    .unwrap()
            })
            .collect();
        assert_eq!(hashes.len(), repos.len());

        // Turn 2 appends a long conversation tail: the hash stays identical to Turn 1.
        let turn1 = format!("{}user turn 1", repos[3]);
        let turn2 = format!("{turn1} assistant reply {} user turn 2", "T".repeat(500));
        let h1 = hasher
            .resolve_at(
                "kimi",
                ANONYMOUS_TENANT,
                &PromptPrefix::from_raw_bytes(turn1.as_bytes()),
                4,
                false,
                start + Duration::from_secs(3),
            )
            .unwrap();
        let h2 = hasher
            .resolve_at(
                "kimi",
                ANONYMOUS_TENANT,
                &PromptPrefix::from_raw_bytes(turn2.as_bytes()),
                4,
                false,
                start + Duration::from_secs(4),
            )
            .unwrap();
        assert_eq!(h1, h2);
    }

    #[test]
    fn two_stage_confirmation_splits_500_concurrent_conversations_sharing_system_prompt() {
        let hasher = AdaptivePrefixHasher::new(AdaptivePrefixConfig {
            chunk_size: 64,
            max_depth: 12,
            ..AdaptivePrefixConfig::default()
        });
        let start = Instant::now();
        let sys = "S".repeat(160);
        let convs: Vec<String> = (0..500)
            .map(|i| format!("{sys}CONV-{i:04}-{}", "C".repeat(96)))
            .collect();

        // 500 concurrent 4-turn conversations (2,000 requests): Stage 1 sees
        // ~6% reuse (< 20%), enters Stage 2 depth-locked confirmation, and
        // commits once repeat rate crosses min_reuse_rate.
        for step in 0..2000 {
            let conv_idx = (step * 73) % convs.len();
            let turn = step / convs.len();
            let prompt = format!("{} turn-{turn}", convs[conv_idx]);
            let prefix = PromptPrefix::from_raw_bytes(prompt.as_bytes());
            let _ = hasher.resolve_at(
                "kimi",
                ANONYMOUS_TENANT,
                &prefix,
                4,
                true,
                start + Duration::from_millis(step as u64 * 5),
            );
        }

        assert_eq!(hasher.split_count("kimi", ANONYMOUS_TENANT), 1);
        assert!(hasher.stats().splits_committed.load(Ordering::Relaxed) >= 1);

        let hashes: HashSet<u64> = convs
            .iter()
            .map(|p| {
                hasher
                    .resolve_at(
                        "kimi",
                        ANONYMOUS_TENANT,
                        &PromptPrefix::from_raw_bytes(p.as_bytes()),
                        4,
                        false,
                        start + Duration::from_secs(20),
                    )
                    .unwrap()
            })
            .collect();
        assert_eq!(hashes.len(), convs.len());
    }

    #[test]
    fn reuse_guard_refuses_to_split_hot_doc_with_unique_turns() {
        let hasher = AdaptivePrefixHasher::new(test_config());
        let start = Instant::now();
        // 256-byte shared document (4 full chunks), followed by a unique question per request.
        let hot_doc = "D".repeat(256);

        // Exceed min_samples (16) + confirm_probe_samples (96) so Stage 2 rejects.
        for step in 0..140 {
            let prompt = format!("{hot_doc}unique-question-{step:06}-{}", "Q".repeat(64));
            let prefix = PromptPrefix::from_raw_bytes(prompt.as_bytes());
            let _ = hasher.resolve_at(
                "kimi",
                ANONYMOUS_TENANT,
                &prefix,
                4,
                true,
                start + Duration::from_millis(step as u64 * 20),
            );
        }

        assert_eq!(hasher.split_count("kimi", ANONYMOUS_TENANT), 0);
        assert_eq!(hasher.stats().splits_committed.load(Ordering::Relaxed), 0);
        assert!(hasher.stats().splits_rejected.load(Ordering::Relaxed) >= 1);

        // Two different unique questions after the hot doc still hash to the same pool key.
        let p1 = format!("{hot_doc}question-alpha-{}", "A".repeat(64));
        let p2 = format!("{hot_doc}question-beta-{}", "B".repeat(64));
        let h1 = hasher
            .resolve_at(
                "kimi",
                ANONYMOUS_TENANT,
                &PromptPrefix::from_raw_bytes(p1.as_bytes()),
                4,
                false,
                start + Duration::from_secs(5),
            )
            .unwrap();
        let h2 = hasher
            .resolve_at(
                "kimi",
                ANONYMOUS_TENANT,
                &PromptPrefix::from_raw_bytes(p2.as_bytes()),
                4,
                false,
                start + Duration::from_secs(5),
            )
            .unwrap();
        assert_eq!(h1, h2);
    }

    #[test]
    fn single_early_outlier_does_not_abort_deep_probe() {
        let hasher = AdaptivePrefixHasher::new(AdaptivePrefixConfig {
            chunk_size: 64,
            max_depth: 24,
            min_samples: 16.0,
            probe_samples: 64,
            max_top_child_share: 0.85,
            min_reuse_rate: 0.20,
            ..AdaptivePrefixConfig::default()
        });
        let start = Instant::now();
        // Chunk 0 shared by all; chunks 1..15 shared by 63/64 requests, branching
        // across 12 repos at chunk 16. One outlier diverges at chunk 1.
        let chunk0 = "0".repeat(64);
        let shared_rest = "S".repeat(15 * 64);
        let repos: Vec<String> = (0..12)
            .map(|i| format!("{chunk0}{shared_rest}REPO-{i:02}-{}", "R".repeat(96)))
            .collect();
        let outlier = format!("{chunk0}OUTLIER-{}", "O".repeat(20 * 64));

        for step in 0..100 {
            let prompt = if step == 40 {
                &outlier
            } else {
                &repos[step % repos.len()]
            };
            let _ = hasher.resolve_at(
                "kimi",
                ANONYMOUS_TENANT,
                &PromptPrefix::from_raw_bytes(prompt.as_bytes()),
                4,
                true,
                start + Duration::from_millis(step as u64 * 20),
            );
        }

        assert_eq!(hasher.split_count("kimi", ANONYMOUS_TENANT), 1);
        assert_eq!(hasher.stats().splits_committed.load(Ordering::Relaxed), 1);
        let hashes: HashSet<u64> = repos
            .iter()
            .map(|p| {
                hasher
                    .resolve_at(
                        "kimi",
                        ANONYMOUS_TENANT,
                        &PromptPrefix::from_raw_bytes(p.as_bytes()),
                        4,
                        false,
                        start + Duration::from_secs(5),
                    )
                    .unwrap()
            })
            .collect();
        assert_eq!(hashes.len(), repos.len());
    }

    #[test]
    fn shorter_prompts_under_active_split_stay_pinned_and_allow_stale_split_expiry() {
        let hasher = AdaptivePrefixHasher::new(AdaptivePrefixConfig {
            chunk_size: 64,
            max_depth: 24,
            min_samples: 16.0,
            probe_samples: 32,
            idle_ttl: Duration::from_secs(30),
            ..AdaptivePrefixConfig::default()
        });
        let start = Instant::now();
        // Learn a deep split (0, h0) -> 16 (1024 bytes).
        let chunk0 = "H".repeat(64);
        let deep_mid = "D".repeat(15 * 64);
        let deep_repos: Vec<String> = (0..8)
            .map(|i| format!("{chunk0}{deep_mid}DEEP-{i:02}-{}", "R".repeat(96)))
            .collect();
        for step in 0..70 {
            let _ = hasher.resolve_at(
                "kimi",
                ANONYMOUS_TENANT,
                &PromptPrefix::from_raw_bytes(deep_repos[step % deep_repos.len()].as_bytes()),
                4,
                true,
                start + Duration::from_millis(step as u64 * 20),
            );
        }
        assert_eq!(hasher.split_count("kimi", ANONYMOUS_TENANT), 1);

        // Shorter conversation sharing chunk0 (5 full chunks on Turn 1, 7 on Turn 2,
        // both < 16): must keep pre-hop h0 so Turn 1 and Turn 2 do not churn pools.
        let short_turn1 = format!("{chunk0}{}", "M".repeat(4 * 64 + 16));
        let short_turn2 = format!("{short_turn1}{}", "N".repeat(2 * 64 + 16));
        let h_t1 = hasher
            .resolve_at(
                "kimi",
                ANONYMOUS_TENANT,
                &PromptPrefix::from_raw_bytes(short_turn1.as_bytes()),
                4,
                true,
                start + Duration::from_secs(10),
            )
            .unwrap();
        let h_t2 = hasher
            .resolve_at(
                "kimi",
                ANONYMOUS_TENANT,
                &PromptPrefix::from_raw_bytes(short_turn2.as_bytes()),
                4,
                true,
                start + Duration::from_secs(20),
            )
            .unwrap();
        assert_eq!(
            h_t1, h_t2,
            "shorter prompts must stay pinned on pre-hop hash"
        );

        // Keep sending shorter prompts past idle_ttl=30s: because they do not
        // reach depth 16, they must NOT refresh (0, h0)->16, so the stale split
        // expires and the new shallower branch point at chunk 2 is learned.
        let shallow_repos: Vec<String> = (0..8)
            .map(|i| {
                format!(
                    "{chunk0}{}SHALLOW-{i:02}-{}",
                    "X".repeat(64),
                    "Y".repeat(96)
                )
            })
            .collect();
        let t_shift = start + Duration::from_secs(35);
        for step in 0..80 {
            let _ = hasher.resolve_at(
                "kimi",
                ANONYMOUS_TENANT,
                &PromptPrefix::from_raw_bytes(shallow_repos[step % shallow_repos.len()].as_bytes()),
                4,
                true,
                t_shift + Duration::from_millis(step as u64 * 20),
            );
        }
        assert!(hasher.stats().splits_pruned.load(Ordering::Relaxed) >= 1);
        assert_eq!(hasher.stats().splits_committed.load(Ordering::Relaxed), 2);
        let shallow_hashes: HashSet<u64> = shallow_repos
            .iter()
            .map(|p| {
                hasher
                    .resolve_at(
                        "kimi",
                        ANONYMOUS_TENANT,
                        &PromptPrefix::from_raw_bytes(p.as_bytes()),
                        4,
                        false,
                        t_shift + Duration::from_secs(5),
                    )
                    .unwrap()
            })
            .collect();
        assert_eq!(shallow_hashes.len(), shallow_repos.len());
    }

    #[test]
    fn recency_decay_adapts_to_traffic_shift_and_prunes_idle_splits() {
        let hasher = AdaptivePrefixHasher::new(test_config());
        let start = Instant::now();

        // Regime A: 300 requests across system prompt A -> 8 repos.
        // Without decay, 65 requests of Regime B would only be 65/365 = 17.8%
        // (< 25% hot_threshold for 4 pools) and would never trigger a probe.
        let sys_a = "A".repeat(128);
        for step in 0..300 {
            let prompt = format!("{sys_a}repo-a-{:02}-{}", step % 8, "x".repeat(80));
            let _ = hasher.resolve_at(
                "kimi",
                ANONYMOUS_TENANT,
                &PromptPrefix::from_raw_bytes(prompt.as_bytes()),
                4,
                true,
                start + Duration::from_millis(step as u64 * 10),
            );
        }
        assert_eq!(hasher.split_count("kimi", ANONYMOUS_TENANT), 1);

        // Jump 90s forward (3 half-lives -> regime A decayed to 12.5%, past idle_ttl=60s).
        // Send only 65 requests of Regime B so the test fails unless decay works.
        let t_b = start + Duration::from_secs(93);
        let sys_b = "B".repeat(192);
        for step in 0..65 {
            let prompt = format!("{sys_b}repo-b-{:02}-{}", step % 8, "y".repeat(80));
            let _ = hasher.resolve_at(
                "kimi",
                ANONYMOUS_TENANT,
                &PromptPrefix::from_raw_bytes(prompt.as_bytes()),
                4,
                true,
                t_b + Duration::from_millis(step as u64 * 50),
            );
        }

        // Regime A's split was pruned and Regime B's split is now active.
        assert_eq!(hasher.split_count("kimi", ANONYMOUS_TENANT), 1);
        assert!(hasher.stats().splits_pruned.load(Ordering::Relaxed) >= 1);
        assert_eq!(hasher.stats().splits_committed.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn single_pool_never_triggers_splitting() {
        let hasher = AdaptivePrefixHasher::new(test_config());
        let start = Instant::now();
        let sys = "S".repeat(128);
        for step in 0..80 {
            let prompt = format!("{sys}repo-{:02}-{}", step % 8, "R".repeat(80));
            let _ = hasher.resolve_at(
                "kimi",
                ANONYMOUS_TENANT,
                &PromptPrefix::from_raw_bytes(prompt.as_bytes()),
                1,
                true,
                start + Duration::from_millis(step as u64 * 20),
            );
        }
        assert_eq!(hasher.split_count("kimi", ANONYMOUS_TENANT), 0);
    }

    #[test]
    fn default_config_splits_deep_shared_prefix_beyond_64kb() {
        // Mirrors production traces with >64 KB shared prefixes (e.g. ~260 KB
        // identical prefix diverging around chunk 64).
        let hasher = AdaptivePrefixHasher::new(AdaptivePrefixConfig::default());
        let start = Instant::now();
        let deep_shared = "P".repeat(260 * 1024);
        let branches: Vec<String> = (0..12)
            .map(|i| format!("{deep_shared}BRANCH-{i:02}-{}", "B".repeat(8192)))
            .collect();

        for step in 0..110 {
            let prompt = &branches[step % branches.len()];
            let prefix = PromptPrefix::from_raw_bytes(prompt.as_bytes());
            let _ = hasher.resolve_at(
                "lightning",
                ANONYMOUS_TENANT,
                &prefix,
                8,
                true,
                start + Duration::from_millis(step as u64 * 20),
            );
        }

        assert_eq!(hasher.split_count("lightning", ANONYMOUS_TENANT), 1);
        let hashes: HashSet<u64> = branches
            .iter()
            .map(|p| {
                hasher
                    .resolve_at(
                        "lightning",
                        ANONYMOUS_TENANT,
                        &PromptPrefix::from_raw_bytes(p.as_bytes()),
                        8,
                        false,
                        start + Duration::from_secs(5),
                    )
                    .unwrap()
            })
            .collect();
        assert_eq!(hashes.len(), branches.len());
    }

    #[test]
    fn low_rps_long_context_probes_and_splits() {
        // At 0.25 req/s (4s inter-arrival) with a 60s EWMA half-life,
        // `total_weight` asymptotes to 0.25 / (ln 2 / 60) ~= 21.6 < 32.
        // Gating `min_samples` on `recent_samples` (reset only on >idle_ttl
        // gaps) ensures low-RPS long-context deployments still probe and split.
        let hasher = AdaptivePrefixHasher::new(AdaptivePrefixConfig::default());
        let start = Instant::now();
        let shared = "S".repeat(12 * 1024);
        let chats: Vec<String> = (0..16)
            .map(|i| format!("{shared}CHAT-{i:02}-{}", "U".repeat(8192)))
            .collect();

        for step in 0..120 {
            let prompt = &chats[step % chats.len()];
            let prefix = PromptPrefix::from_raw_bytes(prompt.as_bytes());
            let _ = hasher.resolve_at(
                "glm-5.3",
                ANONYMOUS_TENANT,
                &prefix,
                2,
                true,
                start + Duration::from_secs(step as u64 * 4),
            );
        }

        assert_eq!(hasher.split_count("glm-5.3", ANONYMOUS_TENANT), 1);
        assert_eq!(hasher.stats().splits_committed.load(Ordering::Relaxed), 1);
    }
}
