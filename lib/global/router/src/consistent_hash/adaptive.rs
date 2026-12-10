// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adaptive branch-point prefix hashing for zero-tokenizer consistent hashing.
//!
//! Requests start by hashing the first canonical chunk (`depth = 0`). When a
//! terminal `(depth, hash)` attracts more than a fair share of a model's
//! recent traffic (tracked via lazy exponential decay), the hasher probes a
//! small window of subsequent requests to locate the earliest chunk depth
//! `j* > depth` where prompts diverge (path compression across multi-chunk
//! shared prefixes such as long system prompts).
//!
//! A split `depth -> j*` is committed only if children at `j*` exhibit genuine
//! reuse (`reuse_rate >= min_reuse_rate`) and spread load (`top_child_share <=
//! max_top_child_share`). This splits shared system prompts across repos or
//! conversations while refusing to split hot documents followed by unique
//! one-off user turns, preserving KV cache locality.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use dashmap::DashMap;
use parking_lot::{Mutex, RwLock};
use xxhash_rust::xxh3::{xxh3_64, xxh3_64_with_seed};

use super::prompt::PromptPrefix;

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
    /// Minimum decayed request weight for a model before hot-partition
    /// detection activates (prevents cold-start noise).
    pub min_samples: f64,
    /// Hotness threshold multiplier relative to `1 / num_pools`. A terminal
    /// is considered hot when its traffic share exceeds
    /// `(hot_share_factor / num_pools).clamp(0.05, 0.90)`.
    pub hot_share_factor: f64,
    /// Number of requests sampled while probing a hot terminal for its first
    /// divergent chunk and child reuse rate.
    pub probe_samples: usize,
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
    /// Maximum active entries in a model's split table.
    pub max_split_entries: usize,
    /// Maximum terminals tracked in a model's heavy-hitter table.
    pub max_tracked_terminals: usize,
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
            min_reuse_rate: 0.20,
            max_top_child_share: 0.85,
            probe_cooldown: Duration::from_secs(30),
            idle_ttl: Duration::from_secs(300),
            max_split_entries: 64,
            max_tracked_terminals: 64,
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

#[derive(Debug)]
struct SplitEntry {
    next_depth: u16,
    /// Milliseconds since [`ModelAdaptiveState::created_at`], updated via a
    /// relaxed atomic store so steady-state lookups never need a write lock.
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

#[derive(Debug)]
enum ProbeState {
    Idle,
    Probing(Probe),
    Cooldown { until: Instant },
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
    terminals: HashMap<(u16, u64), TerminalStat>,
    ops: u64,
}

#[derive(Debug)]
struct ModelAdaptiveState {
    created_at: Instant,
    splits: RwLock<HashMap<(u16, u64), SplitEntry>>,
    tracker: Mutex<TerminalTracker>,
}

impl ModelAdaptiveState {
    fn new(now: Instant) -> Self {
        Self {
            created_at: now,
            splits: RwLock::new(HashMap::new()),
            tracker: Mutex::new(TerminalTracker {
                total_weight: 0.0,
                total_updated_at: now,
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

/// Per-model adaptive prefix hasher.
#[derive(Debug)]
pub struct AdaptivePrefixHasher {
    config: AdaptivePrefixConfig,
    models: DashMap<String, Arc<ModelAdaptiveState>>,
    stats: Arc<AdaptivePrefixStats>,
}

impl AdaptivePrefixHasher {
    pub fn new(config: AdaptivePrefixConfig) -> Self {
        Self::with_stats(config, Arc::default())
    }

    pub fn with_stats(config: AdaptivePrefixConfig, stats: Arc<AdaptivePrefixStats>) -> Self {
        Self {
            config,
            models: DashMap::new(),
            stats,
        }
    }

    pub fn stats(&self) -> Arc<AdaptivePrefixStats> {
        self.stats.clone()
    }

    fn model_state(&self, model: &str, now: Instant) -> Arc<ModelAdaptiveState> {
        // Fast path: read-only shard lookup with zero String allocation.
        if let Some(existing) = self.models.get(model) {
            return Arc::clone(existing.value());
        }
        let entry = self
            .models
            .entry(model.to_owned())
            .or_insert_with(|| Arc::new(ModelAdaptiveState::new(now)));
        Arc::clone(entry.value())
    }

    /// Resolves `prefix` for `model` into a stable 64-bit routing hash,
    /// updating recency-weighted traffic statistics and adaptive branch points
    /// when `update_stats` is `true`.
    pub fn resolve(
        &self,
        model: &str,
        prefix: &PromptPrefix<'_>,
        num_pools: usize,
        update_stats: bool,
    ) -> Option<u64> {
        self.resolve_at(model, prefix, num_pools, update_stats, Instant::now())
    }

    /// Like [`resolve`](Self::resolve) with an explicit clock for deterministic
    /// testing.
    pub fn resolve_at(
        &self,
        model: &str,
        prefix: &PromptPrefix<'_>,
        num_pools: usize,
        update_stats: bool,
        now: Instant,
    ) -> Option<u64> {
        let mut cursor = prefix.chunks(self.config.chunk_size);
        let first = cursor.next_chunk()?;
        let model_seed = xxh3_64(model.as_bytes());
        let h0 = mix_prefix(model_seed, first.hash);

        if !self.config.enabled || self.config.max_depth <= 1 {
            return Some(h0);
        }

        let model_state = self.model_state(model, now);
        let now_ms = model_state.elapsed_ms(now);
        let ttl_ms = self.config.idle_ttl.as_millis().min(u128::from(u64::MAX)) as u64;

        // 1. Walk the path-compressed split table starting from (0, h0).
        //    Only a brief read lock is taken per hop; all chunk hashing runs
        //    completely lock-free so concurrent threads never serialize.
        let mut depth: u16 = 0;
        let mut hash: u64 = h0;
        let mut can_advance = first.full;
        let mut hit_short_internal = false;

        while can_advance {
            let lookup = {
                let splits = model_state.splits.read();
                match splits.get(&(depth, hash)) {
                    Some(entry) => {
                        let last = entry.last_seen_ms.load(Ordering::Relaxed);
                        if now_ms.saturating_sub(last) > ttl_ms {
                            SplitLookup::Expired
                        } else {
                            // Only write when the millisecond advances to keep
                            // the cache line clean under multi-thread contention.
                            if now_ms > last {
                                entry.last_seen_ms.store(now_ms, Ordering::Relaxed);
                            }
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
                    let mut splits = model_state.splits.write();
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
                // Prompt ended before the split target; keep the deepest full
                // chunk hash without re-tracking an already-split node.
                hit_short_internal = true;
                break;
            }
        }

        if !update_stats || hit_short_internal {
            return Some(hash);
        }

        // 2. Update lazy exponential-decay traffic weights under a brief lock
        //    (no chunk hashing occurs while holding `tracker`).
        let terminal_key = (depth, hash);
        let half_life_secs = self.config.half_life.as_secs_f64().max(0.001);
        let (should_prune, needs_probe_sample) = {
            let mut tracker = model_state.tracker.lock();
            tracker.ops = tracker.ops.wrapping_add(1);
            let should_prune = tracker.ops.is_multiple_of(64);

            let total_decay = decay_factor(
                now.saturating_duration_since(tracker.total_updated_at),
                half_life_secs,
            );
            tracker.total_weight = tracker.total_weight * total_decay + 1.0;
            tracker.total_updated_at = now;
            let total_weight = tracker.total_weight;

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
                && total_weight >= self.config.min_samples
            {
                let hot_threshold =
                    (self.config.hot_share_factor / num_pools as f64).clamp(0.05, 0.90);
                if share > hot_threshold {
                    term.probe =
                        ProbeState::Probing(Probe::with_capacity(self.config.probe_samples));
                }
            }

            (should_prune, matches!(term.probe, ProbeState::Probing(_)))
        };

        // 3. Periodically prune idle splits outside the tracker lock.
        if should_prune && !model_state.splits.read().is_empty() {
            let mut splits = model_state.splits.write();
            let before = splits.len();
            splits.retain(|_, entry| {
                now_ms.saturating_sub(entry.last_seen_ms.load(Ordering::Relaxed)) <= ttl_ms
            });
            let removed = before.saturating_sub(splits.len()) as u64;
            if removed > 0 {
                self.stats
                    .splits_pruned
                    .fetch_add(removed, Ordering::Relaxed);
            }
        }

        // 4. If this terminal is actively probing, hash probe chunks completely
        //    lock-free before briefly re-acquiring `tracker` to record the sample.
        if needs_probe_sample {
            let remaining = usize::from(self.config.max_depth.saturating_sub(depth + 1));
            let mut sample = Vec::with_capacity(remaining);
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
                let mut tracker = model_state.tracker.lock();
                let mut decision = None;
                if let Some(term) = tracker.terminals.get_mut(&terminal_key)
                    && let ProbeState::Probing(ref mut probe) = term.probe
                {
                    probe.samples.push(sample);
                    if probe.samples.len() >= self.config.probe_samples {
                        decision = Some(evaluate_probe(
                            depth,
                            &probe.samples,
                            self.config.max_depth,
                            self.config.min_reuse_rate,
                            self.config.max_top_child_share,
                        ));
                    }
                }
                match decision {
                    Some(Some(next_depth)) => {
                        tracker.terminals.remove(&terminal_key);
                        Some(next_depth)
                    }
                    Some(None) => {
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
                let mut splits = model_state.splits.write();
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
                    from_depth = depth,
                    to_depth = next_depth,
                    "committed adaptive prefix split point"
                );
            }
        }

        Some(hash)
    }

    /// Number of active split points currently learned for `model`.
    #[cfg(test)]
    pub(crate) fn split_count(&self, model: &str) -> usize {
        self.models
            .get(model)
            .map_or(0, |entry| entry.splits.read().len())
    }
}

enum SplitLookup {
    Active(u16),
    Expired,
    Missing,
}

/// Evaluates a completed probe to find the earliest divergent chunk depth
/// `j* > origin_depth` that passes both reuse and load-relief guards.
fn evaluate_probe(
    origin_depth: u16,
    samples: &[Vec<u64>],
    max_depth: u16,
    min_reuse_rate: f64,
    max_top_child_share: f64,
) -> Option<u16> {
    let total_samples = samples.len();
    if total_samples < 2 {
        return None;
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
            return None;
        }
        let distinct = counts.len();
        if distinct <= 1 {
            // All reaching prompts are identical at this depth; keep walking.
            continue;
        }
        // Earliest divergence found: evaluate reuse and relief guards.
        let reuse_rate = (n_reaching - distinct) as f64 / n_reaching as f64;
        let top_child = counts.values().copied().max().unwrap_or(0);
        let top_child_share = top_child as f64 / n_reaching as f64;
        return if reuse_rate >= min_reuse_rate && top_child_share <= max_top_child_share {
            Some(origin_depth + 1 + offset as u16)
        } else {
            None
        };
    }

    None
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

        let is_probing = matches!(stat.probe, ProbeState::Probing(_));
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
        0.5_f64.powf(dt / half_life_secs)
    }
}

#[inline]
pub(crate) fn mix_prefix(prev: u64, chunk_hash: u64) -> u64 {
    xxh3_64_with_seed(&chunk_hash.to_le_bytes(), prev)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    fn test_config() -> AdaptivePrefixConfig {
        AdaptivePrefixConfig {
            chunk_size: 64,
            max_depth: 12,
            min_samples: 16.0,
            probe_samples: 32,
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
                &prefix,
                4,
                true,
                start + Duration::from_millis(step as u64 * 20),
            );
        }

        assert_eq!(hasher.split_count("kimi"), 1);
        assert_eq!(hasher.stats().splits_committed.load(Ordering::Relaxed), 1);

        // Distinct repos now produce distinct routing hashes.
        let hashes: HashSet<u64> = repos
            .iter()
            .map(|p| {
                let prefix = PromptPrefix::from_raw_bytes(p.as_bytes());
                hasher
                    .resolve_at("kimi", &prefix, 4, false, start + Duration::from_secs(2))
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
                &PromptPrefix::from_raw_bytes(turn1.as_bytes()),
                4,
                false,
                start + Duration::from_secs(3),
            )
            .unwrap();
        let h2 = hasher
            .resolve_at(
                "kimi",
                &PromptPrefix::from_raw_bytes(turn2.as_bytes()),
                4,
                false,
                start + Duration::from_secs(4),
            )
            .unwrap();
        assert_eq!(h1, h2);
    }

    #[test]
    fn reuse_guard_refuses_to_split_hot_doc_with_unique_turns() {
        let hasher = AdaptivePrefixHasher::new(test_config());
        let start = Instant::now();
        // 256-byte shared document (4 full chunks), followed by a unique question per request.
        let hot_doc = "D".repeat(256);

        for step in 0..80 {
            let prompt = format!("{hot_doc}unique-question-{step:06}-{}", "Q".repeat(64));
            let prefix = PromptPrefix::from_raw_bytes(prompt.as_bytes());
            let _ = hasher.resolve_at(
                "kimi",
                &prefix,
                4,
                true,
                start + Duration::from_millis(step as u64 * 20),
            );
        }

        assert_eq!(hasher.split_count("kimi"), 0);
        assert_eq!(hasher.stats().splits_committed.load(Ordering::Relaxed), 0);
        assert!(hasher.stats().splits_rejected.load(Ordering::Relaxed) >= 1);

        // Two different unique questions after the hot doc still hash to the same pool key.
        let p1 = format!("{hot_doc}question-alpha-{}", "A".repeat(64));
        let p2 = format!("{hot_doc}question-beta-{}", "B".repeat(64));
        let h1 = hasher
            .resolve_at(
                "kimi",
                &PromptPrefix::from_raw_bytes(p1.as_bytes()),
                4,
                false,
                start + Duration::from_secs(2),
            )
            .unwrap();
        let h2 = hasher
            .resolve_at(
                "kimi",
                &PromptPrefix::from_raw_bytes(p2.as_bytes()),
                4,
                false,
                start + Duration::from_secs(2),
            )
            .unwrap();
        assert_eq!(h1, h2);
    }

    #[test]
    fn recency_decay_adapts_to_traffic_shift_and_prunes_idle_splits() {
        let hasher = AdaptivePrefixHasher::new(test_config());
        let start = Instant::now();

        // Regime A: system prompt A -> 8 repos.
        let sys_a = "A".repeat(128);
        for step in 0..80 {
            let prompt = format!("{sys_a}repo-a-{:02}-{}", step % 8, "x".repeat(80));
            let _ = hasher.resolve_at(
                "kimi",
                &PromptPrefix::from_raw_bytes(prompt.as_bytes()),
                4,
                true,
                start + Duration::from_millis(step as u64 * 50),
            );
        }
        assert_eq!(hasher.split_count("kimi"), 1);

        // Jump 90s forward (3 half-lives -> regime A decayed to 12.5%, past idle_ttl=60s).
        // Regime B takes over with a different system prompt B -> 8 repos.
        let t_b = start + Duration::from_secs(90);
        let sys_b = "B".repeat(192);
        for step in 0..100 {
            let prompt = format!("{sys_b}repo-b-{:02}-{}", step % 8, "y".repeat(80));
            let _ = hasher.resolve_at(
                "kimi",
                &PromptPrefix::from_raw_bytes(prompt.as_bytes()),
                4,
                true,
                t_b + Duration::from_millis(step as u64 * 50),
            );
        }

        // Regime A's split was pruned and Regime B's split is now active.
        assert_eq!(hasher.split_count("kimi"), 1);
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
                &PromptPrefix::from_raw_bytes(prompt.as_bytes()),
                1,
                true,
                start + Duration::from_millis(step as u64 * 20),
            );
        }
        assert_eq!(hasher.split_count("kimi"), 0);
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
                &prefix,
                8,
                true,
                start + Duration::from_millis(step as u64 * 20),
            );
        }

        assert_eq!(hasher.split_count("lightning"), 1);
        let hashes: HashSet<u64> = branches
            .iter()
            .map(|p| {
                hasher
                    .resolve_at(
                        "lightning",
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
}
