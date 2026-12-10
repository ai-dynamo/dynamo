// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Highest-Random-Weight (HRW / Rendezvous) consistent-hash pool selector with
//! adaptive prefix branch-point detection and bounded-load spillover.

use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use dynamo_global_common::PoolId;
use xxhash_rust::xxh3::{xxh3_64, xxh3_64_with_seed};

use super::adaptive::{AdaptivePrefixConfig, AdaptivePrefixHasher, AdaptivePrefixStats};
use crate::Pool;
use crate::load::InFlightTracker;
use crate::selector::{Cursors, PoolSelector, PoolTarget, RoutingRequest, reachable, target};
use crate::signals::PoolSignals;

/// Configuration for [`ConsistentHashSelector`].
#[derive(Clone, Debug)]
pub struct ConsistentHashConfig {
    /// Region this process runs in, if known. When set, local-region pools are
    /// ranked before remote regions; traffic spills to the nearest remote
    /// region only when all local pools exceed `bounded_load_threshold` or are
    /// unreachable.
    pub region: Option<String>,
    /// Maximum normalized Relay occupancy (`PoolOccupancy::load`, 1.0 = full)
    /// before a key spills from its primary HRW pool to the next HRW pool.
    pub bounded_load_threshold: f64,
    /// Proportional prefill-queue spillover multiplier applied to the request's
    /// estimated prompt tokens. When Relay reports `active_prefill_tokens`, a
    /// request stays on its primary under-threshold HRW pool unless another
    /// under-threshold backup pool has at least
    /// `max(estimated_prompt_tokens, min_spill_prefill_tokens) * prefill_spill_ratio`
    /// fewer active prefill tokens, in which case it spills to the backup with
    /// the smallest prefill queue. Set to `0.0` to disable prefill spillover.
    pub prefill_spill_ratio: f64,
    /// Floor on the request token estimate used to compute the proportional
    /// prefill spillover margin, preventing short prompts from oscillating on
    /// small prefill-queue fluctuations.
    pub min_spill_prefill_tokens: u64,
    /// Load factor (`1 + epsilon`) for local [`InFlightTracker`] bounded-load
    /// fallback when no Relay occupancy reports are available.
    pub in_flight_load_factor: f64,
    /// Minimum local in-flight requests on the primary HRW pool before
    /// local-only fallback spills to a backup pool. Keeps hot prefixes pinned
    /// at low fleet concurrency.
    pub min_in_flight_before_spill: u64,
    /// Adaptive prefix branch-point configuration.
    pub prefix: AdaptivePrefixConfig,
}

impl Default for ConsistentHashConfig {
    fn default() -> Self {
        Self {
            region: None,
            bounded_load_threshold: 0.80,
            prefill_spill_ratio: 2.5,
            min_spill_prefill_tokens: 1024,
            in_flight_load_factor: 1.25,
            min_in_flight_before_spill: 4,
            prefix: AdaptivePrefixConfig::default(),
        }
    }
}

/// Routes requests with shared prompts or session keys to the same warm pool
/// via Highest-Random-Weight (HRW) consistent hashing, spilling deterministically
/// down the HRW ranking when a pool exceeds its load bound.
///
/// Key precedence:
/// 1. Explicit session header (`RoutingRequest::session`), tenant-scoped.
/// 2. Explicit `prompt_cache_key` (`RoutingRequest::prompt_cache_key`), tenant-scoped.
/// 3. Adaptive prefix hash over `RoutingRequest::prefix` (zero-tokenizer).
/// 4. Least-loaded fallback when no key or prompt bytes are present.
#[derive(Debug)]
pub struct ConsistentHashSelector {
    signals: Arc<PoolSignals>,
    in_flight: Arc<InFlightTracker>,
    config: ConsistentHashConfig,
    adaptive: AdaptivePrefixHasher,
    frontends: Cursors<PoolId>,
}

impl ConsistentHashSelector {
    pub fn new(
        signals: Arc<PoolSignals>,
        in_flight: Arc<InFlightTracker>,
        config: ConsistentHashConfig,
    ) -> Self {
        let adaptive = AdaptivePrefixHasher::new(config.prefix.clone());
        Self {
            signals,
            in_flight,
            config,
            adaptive,
            frontends: Cursors::default(),
        }
    }

    /// Adaptive prefix hashing counters for inspection and tests.
    pub fn adaptive_stats(&self) -> Arc<AdaptivePrefixStats> {
        self.adaptive.stats()
    }

    /// Selects a pool using an explicit clock (for deterministic tests).
    pub fn select_at<'a>(
        &self,
        request: &RoutingRequest<'_>,
        candidates: &[&'a Pool],
        now: Instant,
    ) -> Option<PoolTarget<'a>> {
        let reachable_pools: Vec<&'a Pool> = candidates
            .iter()
            .copied()
            .filter(|pool| reachable(pool))
            .collect();
        if reachable_pools.is_empty() {
            return None;
        }

        let (local, remote) = self.partition_by_locality(&reachable_pools);
        let share_pool_count = if !local.is_empty() {
            local.len()
        } else {
            reachable_pools.len()
        };

        let req_tokens = request
            .estimated_prompt_tokens
            .or_else(|| request.prefix.map(|p| ((p.byte_len() / 4) as u64).max(1)))
            .unwrap_or(self.config.min_spill_prefill_tokens);

        let key_hash = self.derive_key_hash(request, share_pool_count, now);
        let chosen = match key_hash {
            Some(key_hash) => self.pick_hrw(key_hash, req_tokens, &local, &remote),
            None => self.pick_least_loaded(&local, &remote),
        }?;

        target(&self.frontends, chosen)
    }

    fn derive_key_hash(
        &self,
        request: &RoutingRequest<'_>,
        num_pools: usize,
        now: Instant,
    ) -> Option<u64> {
        if let Some(session) = request.session
            && !session.is_empty()
        {
            return Some(hash_explicit_key(request.model, request.tenant, session));
        }
        if let Some(cache_key) = request.prompt_cache_key
            && !cache_key.is_empty()
        {
            return Some(hash_explicit_key(request.model, request.tenant, cache_key));
        }
        if let Some(prefix) = &request.prefix
            && !prefix.is_empty()
        {
            return self
                .adaptive
                .resolve_at(request.model, prefix, num_pools, !request.retry, now);
        }
        None
    }

    fn partition_by_locality<'a>(&self, pools: &[&'a Pool]) -> (Vec<&'a Pool>, Vec<&'a Pool>) {
        let Some(region) = self.config.region.as_deref() else {
            return (pools.to_vec(), Vec::new());
        };
        let mut local = Vec::new();
        let mut remote = Vec::new();
        for &pool in pools {
            if pool.location.region == region {
                local.push(pool);
            } else {
                remote.push(pool);
            }
        }
        (local, remote)
    }

    fn pick_hrw<'a>(
        &self,
        key_hash: u64,
        req_tokens: u64,
        local: &[&'a Pool],
        remote: &[&'a Pool],
    ) -> Option<&'a Pool> {
        // 1. Try local-region pools first.
        if !local.is_empty() {
            let local_ranked = self.rank_hrw(key_hash, local);
            let local_has_relay = local_ranked.iter().any(|c| c.load.is_some());

            if local_has_relay {
                if let Some(chosen) = self.pick_under_threshold(&local_ranked, req_tokens) {
                    return Some(chosen);
                }
                // All local pools are overloaded or have unknown load: spill to
                // the nearest remote region that has a pool under threshold.
                if let Some(remote_pool) =
                    self.pick_remote_hrw_under_threshold(key_hash, req_tokens, remote)
                {
                    return Some(remote_pool);
                }
                // Fleet-wide saturation: keep traffic local on the least-loaded
                // local pool (breaking ties by prefill tokens, then HRW rank).
                return local_ranked
                    .iter()
                    .enumerate()
                    .min_by(|(idx_a, a), (idx_b, b)| {
                        let la = a.load.unwrap_or(f64::INFINITY);
                        let lb = b.load.unwrap_or(f64::INFINITY);
                        la.total_cmp(&lb)
                            .then_with(|| {
                                a.active_prefill_tokens
                                    .unwrap_or(u64::MAX)
                                    .cmp(&b.active_prefill_tokens.unwrap_or(u64::MAX))
                            })
                            .then_with(|| idx_a.cmp(idx_b))
                    })
                    .map(|(_, c)| c.pool);
            }

            // No Relay signals for local pools: use local in-flight bounded load.
            return Some(self.pick_local_in_flight_bounded(&local_ranked));
        }

        // 2. No local pools reachable: route across remote regions ordered by RTT.
        if remote.is_empty() {
            return None;
        }
        if let Some(pool) = self.pick_remote_hrw_under_threshold(key_hash, req_tokens, remote) {
            return Some(pool);
        }
        // Fallback within the nearest remote region group.
        let groups = self.remote_groups_by_rtt(remote);
        let nearest = groups.first()?;
        let ranked = self.rank_hrw(key_hash, nearest);
        if ranked.iter().any(|c| c.load.is_some()) {
            ranked
                .iter()
                .enumerate()
                .min_by(|(idx_a, a), (idx_b, b)| {
                    let la = a.load.unwrap_or(f64::INFINITY);
                    let lb = b.load.unwrap_or(f64::INFINITY);
                    la.total_cmp(&lb)
                        .then_with(|| {
                            a.active_prefill_tokens
                                .unwrap_or(u64::MAX)
                                .cmp(&b.active_prefill_tokens.unwrap_or(u64::MAX))
                        })
                        .then_with(|| idx_a.cmp(idx_b))
                })
                .map(|(_, c)| c.pool)
        } else {
            Some(self.pick_local_in_flight_bounded(&ranked))
        }
    }

    /// Selects the primary under-threshold HRW pool unless its active prefill
    /// queue exceeds an under-threshold backup's queue by more than
    /// `max(req_tokens, min_spill_prefill_tokens) * prefill_spill_ratio`.
    /// Scans all remaining under-threshold backups so hot prefixes spill to
    /// the least prefill-congested pool rather than hammering only rank 2.
    fn pick_under_threshold<'a>(
        &self,
        ranked: &[RankedPool<'a>],
        req_tokens: u64,
    ) -> Option<&'a Pool> {
        let (home_idx, home) = ranked.iter().enumerate().find(|(_, c)| {
            c.load
                .is_some_and(|load| load < self.config.bounded_load_threshold)
        })?;

        if self.config.prefill_spill_ratio > 0.0
            && let Some(home_prefill) = home.active_prefill_tokens
        {
            let eff_tokens = req_tokens.max(self.config.min_spill_prefill_tokens);
            let margin = ((eff_tokens as f64) * self.config.prefill_spill_ratio).ceil() as u64;
            let best_alt = ranked[home_idx + 1..]
                .iter()
                .enumerate()
                .filter_map(|(offset, c)| {
                    let under = c
                        .load
                        .is_some_and(|load| load < self.config.bounded_load_threshold);
                    let prefill = c.active_prefill_tokens?;
                    under.then_some((prefill, offset, c.pool))
                })
                .min_by_key(|&(prefill, offset, _)| (prefill, offset));

            if let Some((alt_prefill, _, alt_pool)) = best_alt
                && home_prefill > alt_prefill.saturating_add(margin)
            {
                return Some(alt_pool);
            }
        }

        Some(home.pool)
    }

    fn pick_remote_hrw_under_threshold<'a>(
        &self,
        key_hash: u64,
        req_tokens: u64,
        remote: &[&'a Pool],
    ) -> Option<&'a Pool> {
        if remote.is_empty() {
            return None;
        }
        for group in self.remote_groups_by_rtt(remote) {
            let ranked = self.rank_hrw(key_hash, &group);
            if let Some(chosen) = self.pick_under_threshold(&ranked, req_tokens) {
                return Some(chosen);
            }
        }
        None
    }

    /// Groups remote pools by region, ordered from lowest measured RTT to
    /// highest (unmeasured regions last, preserving catalog order on ties).
    fn remote_groups_by_rtt<'a>(&self, remote: &[&'a Pool]) -> Vec<Vec<&'a Pool>> {
        let rtts = self.signals.region_round_trips();
        let mut regions: Vec<(&str, Duration, Vec<&'a Pool>)> = Vec::new();
        for &pool in remote {
            if let Some((_, _, list)) = regions
                .iter_mut()
                .find(|(region, _, _)| *region == pool.location.region)
            {
                list.push(pool);
            } else {
                let rtt = rtts
                    .get(&pool.location.region)
                    .copied()
                    .unwrap_or(Duration::MAX);
                regions.push((pool.location.region.as_str(), rtt, vec![pool]));
            }
        }
        regions.sort_by_key(|(_, rtt, _)| *rtt);
        regions.into_iter().map(|(_, _, pools)| pools).collect()
    }

    fn rank_hrw<'a>(&self, key_hash: u64, pools: &[&'a Pool]) -> Vec<RankedPool<'a>> {
        let mut ranked: Vec<RankedPool<'a>> = Vec::with_capacity(pools.len());
        for &pool in pools {
            let occ = self.signals.occupancy(&pool.id);
            ranked.push(RankedPool {
                pool,
                score: hrw_score(key_hash, &pool.id),
                load: occ.map(|o| o.load),
                active_prefill_tokens: occ.and_then(|o| o.active_prefill_tokens),
                in_flight: self.in_flight.get(&pool.id),
            });
        }
        ranked.sort_by(|a, b| {
            b.score
                .cmp(&a.score)
                .then_with(|| a.pool.id.as_str().cmp(b.pool.id.as_str()))
        });
        ranked
    }

    fn pick_local_in_flight_bounded<'a>(&self, ranked: &[RankedPool<'a>]) -> &'a Pool {
        let total: u64 = ranked.iter().map(|c| c.in_flight).sum();
        let cap = (((total + 1) as f64 * self.config.in_flight_load_factor) / ranked.len() as f64)
            .ceil() as u64;
        let cap = cap.max(self.config.min_in_flight_before_spill);

        if let Some(under) = ranked.iter().find(|c| c.in_flight < cap) {
            return under.pool;
        }
        ranked
            .iter()
            .enumerate()
            .min_by_key(|(idx, c)| (c.in_flight, *idx))
            .map(|(_, c)| c.pool)
            .expect("ranked pools are non-empty")
    }

    fn pick_least_loaded<'a>(&self, local: &[&'a Pool], remote: &[&'a Pool]) -> Option<&'a Pool> {
        let rtts = self.signals.region_round_trips();
        let all = local.iter().chain(remote.iter()).copied();
        let local_region = self.config.region.as_deref();

        all.min_by(|a, b| {
            let dist = |p: &Pool| {
                if local_region.is_some_and(|r| p.location.region == r) {
                    Duration::ZERO
                } else if local_region.is_some() {
                    rtts.get(&p.location.region)
                        .copied()
                        .unwrap_or(Duration::MAX)
                } else {
                    Duration::ZERO
                }
            };
            let load = |p: &Pool| {
                self.signals
                    .occupancy(&p.id)
                    .map_or(f64::INFINITY, |occ| occ.load)
            };
            dist(a)
                .cmp(&dist(b))
                .then_with(|| load(a).total_cmp(&load(b)))
                .then_with(|| self.in_flight.get(&a.id).cmp(&self.in_flight.get(&b.id)))
                .then_with(|| a.id.as_str().cmp(b.id.as_str()))
        })
    }
}

#[async_trait]
impl PoolSelector for ConsistentHashSelector {
    fn uses_prefix_key(&self) -> bool {
        true
    }

    async fn select<'a>(
        &self,
        request: &RoutingRequest<'_>,
        candidates: &[&'a Pool],
    ) -> Option<PoolTarget<'a>> {
        self.select_at(request, candidates, Instant::now())
    }
}

struct RankedPool<'a> {
    pool: &'a Pool,
    score: u64,
    load: Option<f64>,
    active_prefill_tokens: Option<u64>,
    in_flight: u64,
}

#[inline]
fn hrw_score(key_hash: u64, pool_id: &PoolId) -> u64 {
    xxh3_64_with_seed(pool_id.as_str().as_bytes(), key_hash)
}

fn hash_explicit_key(model: &str, tenant: &str, key: &str) -> u64 {
    let seed = xxh3_64(model.as_bytes());
    let seed = xxh3_64_with_seed(tenant.as_bytes(), seed);
    xxh3_64_with_seed(key.as_bytes(), seed)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use crate::consistent_hash::PromptPrefix;
    use crate::selector::tests::{pool, regional_pool};
    use crate::signals::{LoadReport, RelaySource};

    use super::*;

    const RELAY: RelaySource = RelaySource {
        runtime_id: 1,
        incarnation: 1,
    };

    fn set_load(signals: &PoolSignals, pool: &Pool, load: f64) {
        set_load_with_prefill(signals, pool, load, None);
    }

    fn set_load_with_prefill(
        signals: &PoolSignals,
        pool: &Pool,
        load: f64,
        active_prefill_tokens: Option<u64>,
    ) {
        let in_flight = (load * 100.0).round() as u64;
        signals.record_load(
            &pool.id,
            RELAY,
            LoadReport {
                in_flight,
                generating: in_flight,
                max_concurrency: Some(100),
                active_prefill_tokens,
                window: Duration::from_secs(20),
            },
        );
    }

    fn selector_with_region(
        signals: Arc<PoolSignals>,
        in_flight: Arc<InFlightTracker>,
        region: Option<&str>,
    ) -> ConsistentHashSelector {
        ConsistentHashSelector::new(
            signals,
            in_flight,
            ConsistentHashConfig {
                region: region.map(str::to_owned),
                ..ConsistentHashConfig::default()
            },
        )
    }

    #[test]
    fn hrw_is_deterministic_and_minimally_disruptive_on_membership_change() {
        let in_flight = Arc::new(InFlightTracker::new());
        let signals = Arc::new(PoolSignals::new(in_flight.clone()));
        let pools: Vec<Pool> = ["a", "b", "c", "d"]
            .iter()
            .map(|name| pool(name, "qwen", &[&format!("http://{name}:8000")]))
            .collect();
        let selector = selector_with_region(signals, in_flight, None);
        let now = Instant::now();

        let all_refs: Vec<&Pool> = pools.iter().collect();
        let subset_refs: Vec<&Pool> = pools[..3].iter().collect();

        let mut moved_from_surviving = 0usize;
        let mut stayed_on_same = 0usize;
        for i in 0..200 {
            let key = format!("session-{i}");
            let req = RoutingRequest::new("qwen").with_session(Some(&key));
            let first = &selector.select_at(&req, &all_refs, now).unwrap().pool.id;
            let second = &selector.select_at(&req, &all_refs, now).unwrap().pool.id;
            assert_eq!(first, second, "same key must hash deterministically");

            let after_drop = &selector.select_at(&req, &subset_refs, now).unwrap().pool.id;
            if *first != pools[3].id {
                if after_drop == first {
                    stayed_on_same += 1;
                } else {
                    moved_from_surviving += 1;
                }
            }
        }
        assert_eq!(
            moved_from_surviving, 0,
            "keys on surviving pools must never move when another pool leaves"
        );
        assert!(stayed_on_same > 100);
    }

    #[test]
    fn relay_bounded_load_spills_deterministically_to_hrw_rank_two_then_remote() {
        let in_flight = Arc::new(InFlightTracker::new());
        let signals = Arc::new(PoolSignals::new(in_flight.clone()));
        signals.set_region_round_trips(HashMap::from([
            ("oregon".to_owned(), Duration::from_millis(45)),
            ("tokyo".to_owned(), Duration::from_millis(130)),
        ]));
        let ohio_a = regional_pool("ohio", "ohio-a", "qwen", &["http://ohio-a:8000"]);
        let ohio_b = regional_pool("ohio", "ohio-b", "qwen", &["http://ohio-b:8000"]);
        let oregon = regional_pool("oregon", "oregon-a", "qwen", &["http://oregon-a:8000"]);
        let tokyo = regional_pool("tokyo", "tokyo-a", "qwen", &["http://tokyo-a:8000"]);
        let pools = [&ohio_a, &ohio_b, &oregon, &tokyo];
        for p in pools {
            set_load(&signals, p, 0.2);
        }

        let selector = selector_with_region(signals.clone(), in_flight, Some("ohio"));
        let now = Instant::now();
        let req = RoutingRequest::new("qwen").with_prompt_cache_key(Some("doc-42"));

        // Under threshold: stays on local HRW rank 1.
        let rank1 = selector.select_at(&req, &pools, now).unwrap().pool;
        assert_eq!(rank1.location.region, "ohio");
        let rank2 = if rank1.id == ohio_a.id {
            &ohio_b
        } else {
            &ohio_a
        };

        // Rank 1 saturates (>= 0.80): spills deterministically to local HRW rank 2.
        set_load(&signals, rank1, 0.85);
        for _ in 0..5 {
            assert_eq!(
                selector.select_at(&req, &pools, now).unwrap().pool.id,
                rank2.id
            );
        }

        // Both local pools saturate: spills to nearest remote region (oregon, not tokyo).
        set_load(&signals, rank2, 0.90);
        assert_eq!(
            selector.select_at(&req, &pools, now).unwrap().pool.id,
            oregon.id
        );

        // Fleet-wide saturation: stays local on least-loaded local pool (rank1 at 0.85 < rank2 at 0.90).
        set_load(&signals, &oregon, 0.95);
        set_load(&signals, &tokyo, 0.95);
        assert_eq!(
            selector.select_at(&req, &pools, now).unwrap().pool.id,
            rank1.id
        );
    }

    #[test]
    fn local_in_flight_fallback_keeps_low_concurrency_sticky_and_spills_under_load() {
        let in_flight = Arc::new(InFlightTracker::new());
        let signals = Arc::new(PoolSignals::new(in_flight.clone()));
        let a = pool("a", "qwen", &["http://a:8000"]);
        let b = pool("b", "qwen", &["http://b:8000"]);
        let pools = [&a, &b];
        let selector = selector_with_region(signals, in_flight.clone(), None);
        let now = Instant::now();
        let req = RoutingRequest::new("qwen").with_prompt_cache_key(Some("hot-key"));

        let home = selector.select_at(&req, &pools, now).unwrap().pool;
        let alt = if home.id == a.id { &b } else { &a };

        // 3 concurrent requests (< min_in_flight_before_spill = 4): stays pinned on home.
        let _low: Vec<_> = (0..3).map(|_| in_flight.start(&home.id)).collect();
        assert_eq!(
            selector.select_at(&req, &pools, now).unwrap().pool.id,
            home.id
        );

        // Push home to 6 in-flight while alt is idle (cap = ceil(7 * 1.25 / 2) = 5): spills to alt.
        let _more: Vec<_> = (0..3).map(|_| in_flight.start(&home.id)).collect();
        assert_eq!(
            selector.select_at(&req, &pools, now).unwrap().pool.id,
            alt.id
        );
    }

    #[test]
    fn adaptive_prefix_routing_shards_shared_system_prompt_across_pools() {
        let in_flight = Arc::new(InFlightTracker::new());
        let signals = Arc::new(PoolSignals::new(in_flight.clone()));
        let pools: Vec<Pool> = (0..4)
            .map(|i| pool(&format!("p{i}"), "kimi", &[&format!("http://p{i}:8000")]))
            .collect();
        let refs: Vec<&Pool> = pools.iter().collect();
        let selector = ConsistentHashSelector::new(
            signals,
            in_flight,
            ConsistentHashConfig {
                prefix: AdaptivePrefixConfig {
                    chunk_size: 64,
                    max_depth: 12,
                    min_samples: 16.0,
                    probe_samples: 32,
                    ..AdaptivePrefixConfig::default()
                },
                ..ConsistentHashConfig::default()
            },
        );
        let start = Instant::now();
        let sys = "S".repeat(160);
        let repos: Vec<String> = (0..16)
            .map(|i| format!("{sys}repo-{i:02}-{}", "R".repeat(96)))
            .collect();

        // Initially all requests share chunk 0 and land on a single pool.
        let initial_pools: std::collections::HashSet<PoolId> = repos
            .iter()
            .map(|p| {
                let req = RoutingRequest::new("kimi")
                    .with_prefix(Some(PromptPrefix::from_raw_bytes(p.as_bytes())));
                selector
                    .select_at(&req, &refs, start)
                    .unwrap()
                    .pool
                    .id
                    .clone()
            })
            .collect();
        assert_eq!(initial_pools.len(), 1);

        // Drive traffic so the adaptive hasher discovers the branch point past the system prompt.
        for step in 0..80 {
            let p = &repos[step % repos.len()];
            let req = RoutingRequest::new("kimi")
                .with_prefix(Some(PromptPrefix::from_raw_bytes(p.as_bytes())));
            let _ =
                selector.select_at(&req, &refs, start + Duration::from_millis(step as u64 * 20));
        }

        // Now repos shard across multiple pools deterministically.
        let after_pools: std::collections::HashSet<PoolId> = repos
            .iter()
            .map(|p| {
                let req = RoutingRequest::new("kimi")
                    .with_prefix(Some(PromptPrefix::from_raw_bytes(p.as_bytes())));
                selector
                    .select_at(&req, &refs, start + Duration::from_secs(2))
                    .unwrap()
                    .pool
                    .id
                    .clone()
            })
            .collect();
        assert!(
            after_pools.len() >= 3,
            "expected repos to spread across pools after adaptive split, got {:?}",
            after_pools.len()
        );
    }

    #[test]
    fn key_precedence_prefers_session_over_prompt_cache_key_over_prefix() {
        let in_flight = Arc::new(InFlightTracker::new());
        let signals = Arc::new(PoolSignals::new(in_flight.clone()));
        let pools: Vec<Pool> = (0..8)
            .map(|i| pool(&format!("p{i}"), "qwen", &[&format!("http://p{i}:8000")]))
            .collect();
        let refs: Vec<&Pool> = pools.iter().collect();
        let selector = selector_with_region(signals, in_flight, None);
        let now = Instant::now();

        // Same session with two completely different prompts must route identically.
        let r1 = RoutingRequest::new("qwen")
            .with_session(Some("sess-1"))
            .with_prompt_cache_key(Some("ck-a"))
            .with_prefix(Some(PromptPrefix::from_raw_bytes(b"prompt alpha")));
        let r2 = RoutingRequest::new("qwen")
            .with_session(Some("sess-1"))
            .with_prompt_cache_key(Some("ck-b"))
            .with_prefix(Some(PromptPrefix::from_raw_bytes(b"prompt beta")));
        assert_eq!(
            selector.select_at(&r1, &refs, now).unwrap().pool.id,
            selector.select_at(&r2, &refs, now).unwrap().pool.id
        );

        // Without session, prompt_cache_key overrides different prompt bodies.
        let c1 = RoutingRequest::new("qwen")
            .with_prompt_cache_key(Some("shared-ck"))
            .with_prefix(Some(PromptPrefix::from_raw_bytes(b"prompt one")));
        let c2 = RoutingRequest::new("qwen")
            .with_prompt_cache_key(Some("shared-ck"))
            .with_prefix(Some(PromptPrefix::from_raw_bytes(b"prompt two")));
        assert_eq!(
            selector.select_at(&c1, &refs, now).unwrap().pool.id,
            selector.select_at(&c2, &refs, now).unwrap().pool.id
        );
    }

    #[test]
    fn prefill_spillover_keeps_home_within_margin_and_spills_to_least_queued_backup() {
        let in_flight = Arc::new(InFlightTracker::new());
        let signals = Arc::new(PoolSignals::new(in_flight.clone()));
        let pools: Vec<Pool> = ["a", "b", "c", "d"]
            .iter()
            .map(|name| pool(name, "qwen", &[&format!("http://{name}:8000")]))
            .collect();
        let refs: Vec<&Pool> = pools.iter().collect();
        let selector = selector_with_region(signals.clone(), in_flight, None);
        let now = Instant::now();

        for p in &pools {
            set_load_with_prefill(&signals, p, 0.25, Some(0));
        }

        // 4,000-token request with default prefill_spill_ratio = 2.5 -> margin = 10,000 tokens.
        let req = RoutingRequest::new("qwen")
            .with_prompt_cache_key(Some("hot-doc"))
            .with_estimated_prompt_tokens(Some(4_000));
        let key_hash = hash_explicit_key("qwen", crate::affinity::ANONYMOUS_TENANT, "hot-doc");
        let ranked = selector.rank_hrw(key_hash, &refs);
        let (rank1, rank2, rank3, rank4) = (
            ranked[0].pool,
            ranked[1].pool,
            ranked[2].pool,
            ranked[3].pool,
        );

        // Within margin (home = 10,000, backups = 0): stays pinned on rank1 for KV locality.
        set_load_with_prefill(&signals, rank1, 0.25, Some(10_000));
        assert_eq!(
            selector.select_at(&req, &refs, now).unwrap().pool.id,
            rank1.id
        );

        // Above margin (home = 25,000 > best_alt 2,000 + 10,000), while rank2 is also
        // busy (20,000) and rank3 is lightest (2,000): spills across all backups to rank3.
        set_load_with_prefill(&signals, rank1, 0.25, Some(25_000));
        set_load_with_prefill(&signals, rank2, 0.25, Some(20_000));
        set_load_with_prefill(&signals, rank3, 0.25, Some(2_000));
        set_load_with_prefill(&signals, rank4, 0.25, Some(8_000));
        assert_eq!(
            selector.select_at(&req, &refs, now).unwrap().pool.id,
            rank3.id
        );

        // If rank3 exceeds occupancy threshold (0.85 >= 0.80), skips it and spills to rank4.
        set_load_with_prefill(&signals, rank3, 0.85, Some(0));
        assert_eq!(
            selector.select_at(&req, &refs, now).unwrap().pool.id,
            rank4.id
        );

        // When Relay does not report active_prefill_tokens, stays on under-threshold rank1.
        for p in &pools {
            set_load(&signals, p, 0.25);
        }
        assert_eq!(
            selector.select_at(&req, &refs, now).unwrap().pool.id,
            rank1.id
        );
    }
}
