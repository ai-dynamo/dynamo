// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;

use super::config::CacheHitWeights;
use crate::protocols::WorkerConfigLike;
use dynamo_kv_events::residency::StorageTier;
use dynamo_kv_indexer::TieredMatchDetails;
use dynamo_router_protocol::worker::{DpRank, WorkerId, WorkerWithDpRank};
use dynamo_worker_selection::SharedCacheHits;
use rustc_hash::FxHashMap;
use serde::Serialize;

use super::TierOverlapBlocks;

#[derive(Debug, Clone, Default)]
pub struct CacheHitEstimates {
    pub effective_overlap_blocks: FxHashMap<WorkerWithDpRank, f64>,
    pub cached_tokens: FxHashMap<WorkerWithDpRank, usize>,
}

/// Compact overlap state retained while a request waits for scheduling.
#[derive(Debug, Clone, Default)]
pub struct OverlapSignals {
    pub tier_overlap_blocks: TierOverlapBlocks,
    pub effective_overlap_blocks: FxHashMap<WorkerWithDpRank, f64>,
    pub effective_cached_tokens: FxHashMap<WorkerWithDpRank, usize>,
}

impl OverlapSignals {
    pub fn selected_worker_tiers<C: WorkerConfigLike>(
        &self,
        worker: WorkerWithDpRank,
        config: &C,
    ) -> SelectedWorkerTierSnapshot {
        let start = config.data_parallel_start_rank();
        let end = start.saturating_add(config.data_parallel_size());
        let mut dp_device_blocks = Vec::new();
        let mut gpu_blocks = 0;
        let mut host_pinned_blocks = 0;
        let mut disk_blocks = 0;

        for dp_rank in start..end {
            let rank = WorkerWithDpRank::new(worker.worker_id, dp_rank);
            let device = saturating_u32(
                self.tier_overlap_blocks
                    .device
                    .get(&rank)
                    .copied()
                    .unwrap_or(0),
            );
            let host = device.saturating_add(saturating_u32(
                self.tier_overlap_blocks
                    .host_pinned
                    .get(&rank)
                    .copied()
                    .unwrap_or(0),
            ));
            let disk = host.saturating_add(saturating_u32(
                self.tier_overlap_blocks
                    .disk
                    .get(&rank)
                    .copied()
                    .unwrap_or(0),
            ));

            dp_device_blocks.push((dp_rank, device));
            gpu_blocks = gpu_blocks.max(device);
            host_pinned_blocks = host_pinned_blocks.max(host);
            disk_blocks = disk_blocks.max(disk);
        }

        if dp_device_blocks.is_empty() {
            let device = saturating_u32(
                self.tier_overlap_blocks
                    .device
                    .get(&worker)
                    .copied()
                    .unwrap_or(0),
            );
            let host = device.saturating_add(saturating_u32(
                self.tier_overlap_blocks
                    .host_pinned
                    .get(&worker)
                    .copied()
                    .unwrap_or(0),
            ));
            let disk = host.saturating_add(saturating_u32(
                self.tier_overlap_blocks
                    .disk
                    .get(&worker)
                    .copied()
                    .unwrap_or(0),
            ));
            dp_device_blocks.push((worker.dp_rank, device));
            gpu_blocks = device;
            host_pinned_blocks = host;
            disk_blocks = disk;
        }

        SelectedWorkerTierSnapshot {
            dp_device_blocks,
            gpu_blocks,
            host_pinned_blocks,
            disk_blocks,
        }
    }
}

/// Raw selected-worker overlap from the exact inputs used for final scheduling.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SelectedWorkerTierSnapshot {
    pub dp_device_blocks: Vec<(DpRank, u32)>,
    pub gpu_blocks: u32,
    pub host_pinned_blocks: u32,
    pub disk_blocks: u32,
}

/// Borrowed analysis helper. It never owns indexer details or crosses an await.
pub struct OverlapAnalysis<'a> {
    weights: &'a CacheHitWeights,
    block_size: u32,
    tiered: &'a TieredMatchDetails,
}

impl<'a> OverlapAnalysis<'a> {
    pub fn new(
        weights: &'a CacheHitWeights,
        block_size: u32,
        tiered: &'a TieredMatchDetails,
    ) -> Self {
        Self {
            weights,
            block_size,
            tiered,
        }
    }

    pub fn signals(&self) -> OverlapSignals {
        let estimates =
            cache_hit_estimates_from_tiered_matches(self.weights, self.block_size, self.tiered);
        OverlapSignals {
            tier_overlap_blocks: tier_overlap_blocks_from_tiered_matches(self.tiered),
            effective_overlap_blocks: estimates.effective_overlap_blocks,
            effective_cached_tokens: estimates.cached_tokens,
        }
    }

    pub fn scores_response(
        &self,
        num_blocks: usize,
        expected_workers: impl IntoIterator<Item = WorkerWithDpRank>,
        shared_cache_enabled: bool,
        shared_cache_hits: Option<&SharedCacheHits>,
        shared_cache_error: Option<String>,
    ) -> OverlapScoresResponse {
        build_overlap_scores_response(
            self.tiered,
            self.block_size,
            num_blocks,
            expected_workers,
            shared_cache_enabled,
            shared_cache_hits,
            shared_cache_error,
        )
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkerOverlapScore {
    pub worker_id: WorkerId,
    pub dp_rank: DpRank,
    pub device_blocks: usize,
    pub host_pinned_blocks: usize,
    pub disk_blocks: usize,
    pub host_pinned_extension_blocks: usize,
    pub disk_extension_blocks: usize,
    /// Shared-cache blocks this rank can load past its local prefix (`disk_blocks`):
    /// the unbroken run starting there, or zero when it is shorter than the engine
    /// loads. `None` when the shared cache was not queried.
    pub shared_beyond_device_blocks: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SharedCacheOverlapScore {
    pub enabled: bool,
    pub total_hit_blocks: u32,
    pub ranges: Vec<(u32, u32)>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OverlapScoresResponse {
    pub block_size: u32,
    pub num_blocks: usize,
    pub workers: Vec<WorkerOverlapScore>,
    pub shared_cache: SharedCacheOverlapScore,
}

pub fn cache_hit_estimates_from_tiered_matches(
    weights: &CacheHitWeights,
    block_size: u32,
    tiered_matches: &TieredMatchDetails,
) -> CacheHitEstimates {
    let mut effective_overlap_blocks: FxHashMap<_, _> = tiered_matches
        .device
        .overlap_scores
        .scores
        .iter()
        .map(|(worker, overlap)| (*worker, *overlap as f64))
        .collect();

    for (storage_tier, tier_matches) in &tiered_matches.lower_tier {
        let weight = cache_hit_weight_for_tier(weights, *storage_tier);
        if weight == 0.0 {
            continue;
        }
        for (worker, hits) in &tier_matches.hits {
            if *hits == 0 {
                continue;
            }
            let effective = effective_overlap_blocks.entry(*worker).or_insert(0.0);
            *effective = add_hits(*effective, *hits, weight);
        }
    }

    let cached_tokens = effective_overlap_blocks
        .iter()
        .map(|(worker, overlap)| (*worker, cached_tokens(*overlap, block_size)))
        .collect();

    CacheHitEstimates {
        effective_overlap_blocks,
        cached_tokens,
    }
}

pub fn tier_overlap_blocks_from_tiered_matches(
    tiered_matches: &TieredMatchDetails,
) -> TierOverlapBlocks {
    let mut tier_overlap_blocks = TierOverlapBlocks::default();
    tier_overlap_blocks.device.extend(
        tiered_matches
            .device
            .overlap_scores
            .scores
            .iter()
            .map(|(worker, hits)| (*worker, *hits as usize)),
    );

    if let Some(host_matches) = tiered_matches.lower_tier.get(&StorageTier::HostPinned) {
        tier_overlap_blocks.host_pinned.extend(
            host_matches
                .hits
                .iter()
                .map(|(worker, hits)| (*worker, *hits)),
        );
    }

    for tier in [StorageTier::Disk, StorageTier::External] {
        if let Some(matches) = tiered_matches.lower_tier.get(&tier) {
            for (worker, hits) in &matches.hits {
                *tier_overlap_blocks.disk.entry(*worker).or_default() += *hits;
            }
        }
    }

    tier_overlap_blocks
}

pub fn build_overlap_scores_response(
    tiered: &TieredMatchDetails,
    block_size: u32,
    num_blocks: usize,
    expected_workers: impl IntoIterator<Item = WorkerWithDpRank>,
    shared_cache_enabled: bool,
    shared_cache_hits: Option<&SharedCacheHits>,
    shared_cache_error: Option<String>,
) -> OverlapScoresResponse {
    let mut all_workers: HashSet<_> = expected_workers.into_iter().collect();
    all_workers.extend(tiered.device.overlap_scores.scores.keys().copied());
    for matches in tiered.lower_tier.values() {
        all_workers.extend(matches.hits.keys().copied());
    }

    let host = tiered.lower_tier.get(&StorageTier::HostPinned);
    let disk = tiered.lower_tier.get(&StorageTier::Disk);
    let external = tiered.lower_tier.get(&StorageTier::External);

    let mut workers: Vec<_> = all_workers
        .into_iter()
        .map(|worker| {
            let device_blocks = tiered
                .device
                .overlap_scores
                .scores
                .get(&worker)
                .copied()
                .unwrap_or(0) as usize;
            let host_pinned_extension_blocks = host
                .and_then(|matches| matches.hits.get(&worker))
                .copied()
                .unwrap_or(0);
            let disk_extension_blocks = disk
                .and_then(|matches| matches.hits.get(&worker))
                .copied()
                .unwrap_or(0)
                + external
                    .and_then(|matches| matches.hits.get(&worker))
                    .copied()
                    .unwrap_or(0);
            let host_pinned_blocks = device_blocks + host_pinned_extension_blocks;
            let disk_blocks = host_pinned_blocks + disk_extension_blocks;
            // `disk_blocks` ends the worker's local prefix, where a shared-cache load starts.
            let shared_beyond_device_blocks = shared_cache_hits
                .map(|hits| hits.loadable_beyond(u32::try_from(disk_blocks).unwrap_or(u32::MAX)));

            WorkerOverlapScore {
                worker_id: worker.worker_id,
                dp_rank: worker.dp_rank,
                device_blocks,
                host_pinned_blocks,
                disk_blocks,
                host_pinned_extension_blocks,
                disk_extension_blocks,
                shared_beyond_device_blocks,
            }
        })
        .collect();
    workers.sort_by_key(|worker| (worker.worker_id, worker.dp_rank));

    let shared_cache = match shared_cache_hits {
        Some(hits) => SharedCacheOverlapScore {
            enabled: shared_cache_enabled,
            total_hit_blocks: hits.total_hits(),
            ranges: hits
                .ranges()
                .iter()
                .map(|range| (range.start, range.end))
                .collect(),
            error: shared_cache_error,
        },
        None => SharedCacheOverlapScore {
            enabled: shared_cache_enabled,
            total_hit_blocks: 0,
            ranges: Vec::new(),
            error: shared_cache_error,
        },
    };

    OverlapScoresResponse {
        block_size,
        num_blocks,
        workers,
        shared_cache,
    }
}

/// One lower tier's weighted hits added to a worker's effective overlap.
#[inline]
fn add_hits(effective: f64, hits: usize, weight: f64) -> f64 {
    #[cfg(feature = "rattle")]
    let sum = rattle::add_hits(effective, hits, weight);
    #[cfg(not(feature = "rattle"))]
    let sum = rust_add_hits(effective, hits, weight);
    sum
}

/// The tokens an effective overlap covers.
#[inline]
fn cached_tokens(effective: f64, block_size: u32) -> usize {
    #[cfg(feature = "rattle")]
    let tokens = rattle::cached_tokens(effective, block_size);
    #[cfg(not(feature = "rattle"))]
    let tokens = rust_cached_tokens(effective, block_size);
    tokens
}

/// `add_hits` in Rust. With the `rattle` feature, the tests check the Rattle sum against it.
#[cfg_attr(feature = "rattle", allow(dead_code))]
#[inline]
fn rust_add_hits(effective: f64, hits: usize, weight: f64) -> f64 {
    effective + hits as f64 * weight
}

/// `cached_tokens` in Rust. With the `rattle` feature, the tests check the Rattle count
/// against it.
#[cfg_attr(feature = "rattle", allow(dead_code))]
#[inline]
fn rust_cached_tokens(effective: f64, block_size: u32) -> usize {
    (effective * block_size as f64).round().max(0.0) as usize
}

#[cfg(feature = "rattle")]
mod rattle {
    unsafe extern "C" {
        fn rattle_add_hits(effective: f64, hits: u64, weight: f64) -> f64;
        fn rattle_cached_tokens(effective: f64, block_size: u32) -> u64;
    }

    /// `rust_add_hits`, by the Rattle cache-hit arithmetic in `lib/router/rattle/cache_hits`.
    pub(super) fn add_hits(effective: f64, hits: usize, weight: f64) -> f64 {
        // SAFETY: the function reads its arguments and nothing else.
        unsafe { rattle_add_hits(effective, hits as u64, weight) }
    }

    /// `rust_cached_tokens`, by the Rattle cache-hit arithmetic.
    pub(super) fn cached_tokens(effective: f64, block_size: u32) -> usize {
        // SAFETY: the function reads its arguments and nothing else.
        unsafe { rattle_cached_tokens(effective, block_size) as usize }
    }
}

fn saturating_u32(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

fn cache_hit_weight_for_tier(weights: &CacheHitWeights, tier: StorageTier) -> f64 {
    match tier {
        StorageTier::Device => 1.0,
        StorageTier::HostPinned => weights.host,
        StorageTier::Disk | StorageTier::External => weights.disk,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    use crate::test_utils::SimpleWorkerConfig;
    use dynamo_kv_indexer::OverlapScores;
    use dynamo_kv_indexer::{LowerTierMatchDetails, MatchDetails};
    use dynamo_router_protocol::worker::WorkerWithDpRank;
    use dynamo_worker_selection::SharedCacheHits;

    #[cfg(feature = "rattle")]
    #[test]
    fn rattle_cache_hit_arithmetic_matches_rust() {
        let effectives = [
            0.0,
            -0.0,
            0.25,
            2.5,
            3.5,
            -1.5,
            1e300,
            -1e300,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::MIN_POSITIVE,
            4_503_599_627_370_495.5,
        ];
        let hits = [0, 1, 7, 1 << 40, usize::MAX];
        let weights = [
            0.0,
            -0.0,
            0.25,
            0.5,
            1.0,
            -2.0,
            1e-300,
            f64::INFINITY,
            f64::NAN,
        ];
        let block_sizes = [0, 1, 16, 64, u32::MAX];
        let same = |rattle: f64, rust: f64| {
            rattle.to_bits() == rust.to_bits() || (rattle.is_nan() && rust.is_nan())
        };
        for &effective in &effectives {
            for &hit in &hits {
                for &weight in &weights {
                    let rattle = super::rattle::add_hits(effective, hit, weight);
                    let rust = rust_add_hits(effective, hit, weight);
                    assert!(
                        same(rattle, rust),
                        "{effective} + {hit} * {weight}: {rattle} vs {rust}"
                    );
                }
            }
            for &block_size in &block_sizes {
                assert_eq!(
                    super::rattle::cached_tokens(effective, block_size),
                    rust_cached_tokens(effective, block_size),
                    "{effective} * {block_size}"
                );
            }
        }
    }

    #[test]
    fn converts_weighted_and_raw_tier_overlap_once() {
        let worker = WorkerWithDpRank::new(7, 1);
        let mut device = OverlapScores::new();
        device.scores.insert(worker, 2);
        let mut host = LowerTierMatchDetails::default();
        host.hits.insert(worker, 3);
        let mut disk = LowerTierMatchDetails::default();
        disk.hits.insert(worker, 4);
        let mut external = LowerTierMatchDetails::default();
        external.hits.insert(worker, 5);
        let tiered = TieredMatchDetails {
            device: MatchDetails {
                overlap_scores: device,
                last_matched_hashes: Default::default(),
                kv_transfer_candidates: None,
            },
            lower_tier: HashMap::from([
                (StorageTier::HostPinned, host),
                (StorageTier::Disk, disk),
                (StorageTier::External, external),
            ]),
        };
        let weights = CacheHitWeights {
            host: 0.5,
            disk: 0.25,
        };

        let estimates = cache_hit_estimates_from_tiered_matches(&weights, 16, &tiered);
        let tiers = tier_overlap_blocks_from_tiered_matches(&tiered);

        assert_eq!(estimates.effective_overlap_blocks[&worker], 5.75);
        assert_eq!(estimates.cached_tokens[&worker], 92);
        assert_eq!(tiers.device[&worker], 2);
        assert_eq!(tiers.host_pinned[&worker], 3);
        assert_eq!(tiers.disk[&worker], 9);
    }

    /// Default tier weights; `worker_2` has lower-tier hits but no device row.
    #[test]
    fn weighted_cache_hit_estimates_include_lower_tiers() {
        let worker_1 = WorkerWithDpRank::new(1, 0);
        let worker_2 = WorkerWithDpRank::new(2, 0);
        let mut device = OverlapScores::new();
        device.scores.insert(worker_1, 2);
        let mut host = LowerTierMatchDetails::default();
        host.hits.insert(worker_1, 1);
        host.hits.insert(worker_2, 1);
        let mut disk = LowerTierMatchDetails::default();
        disk.hits.insert(worker_1, 2);
        let tiered = TieredMatchDetails {
            device: MatchDetails {
                overlap_scores: device,
                ..Default::default()
            },
            lower_tier: HashMap::from([(StorageTier::HostPinned, host), (StorageTier::Disk, disk)]),
        };

        let estimates =
            cache_hit_estimates_from_tiered_matches(&CacheHitWeights::default(), 16, &tiered);

        assert_eq!(estimates.effective_overlap_blocks[&worker_1], 3.25);
        assert_eq!(estimates.cached_tokens[&worker_1], 52);
        assert_eq!(estimates.effective_overlap_blocks[&worker_2], 0.75);
        assert_eq!(estimates.cached_tokens[&worker_2], 12);
    }

    #[test]
    fn score_response_uses_explicit_block_count_and_raw_shared_hits() {
        let warm = WorkerWithDpRank::new(7, 1);
        let idle = WorkerWithDpRank::new(3, 0);
        let mut device = OverlapScores::new();
        device.scores.insert(warm, 2);
        let mut host = LowerTierMatchDetails::default();
        host.hits.insert(warm, 1);
        let mut external = LowerTierMatchDetails::default();
        external.hits.insert(warm, 2);
        let tiered = TieredMatchDetails {
            device: MatchDetails {
                overlap_scores: device,
                ..Default::default()
            },
            lower_tier: HashMap::from([
                (StorageTier::HostPinned, host),
                (StorageTier::External, external),
            ]),
        };
        // A gap at block 7: neither worker can load blocks 8-9.
        let shared = SharedCacheHits::from_ranges(vec![0..7, 8..10]);

        let response =
            build_overlap_scores_response(&tiered, 16, 9, [warm, idle], true, Some(&shared), None);

        assert_eq!(response.num_blocks, 9);
        assert_eq!(response.workers[0].worker_id, idle.worker_id);
        assert_eq!(response.workers[1].worker_id, warm.worker_id);
        assert_eq!(response.workers[0].shared_beyond_device_blocks, Some(7));
        let warm_score = &response.workers[1];
        assert_eq!(warm_score.host_pinned_blocks, 3);
        assert_eq!(warm_score.disk_blocks, 5);
        // The shared run continues past the host and disk blocks, not the device prefix.
        assert_eq!(warm_score.shared_beyond_device_blocks, Some(2));
        assert!(response.shared_cache.enabled);
        assert_eq!(response.shared_cache.total_hit_blocks, 9);
    }

    #[test]
    fn selected_worker_snapshot_includes_zero_ranks_and_saturates() {
        let worker_id = 9;
        let rank_2 = WorkerWithDpRank::new(worker_id, 2);
        let config = SimpleWorkerConfig {
            data_parallel_start_rank: 2,
            data_parallel_size: 2,
            ..Default::default()
        };
        let mut signals = OverlapSignals::default();
        signals
            .tier_overlap_blocks
            .device
            .insert(rank_2, usize::MAX);
        signals.tier_overlap_blocks.host_pinned.insert(rank_2, 1);
        signals.tier_overlap_blocks.disk.insert(rank_2, 1);

        let snapshot = signals.selected_worker_tiers(rank_2, &config);

        assert_eq!(snapshot.dp_device_blocks, vec![(2, u32::MAX), (3, 0)]);
        assert_eq!(snapshot.gpu_blocks, u32::MAX);
        assert_eq!(snapshot.host_pinned_blocks, u32::MAX);
        assert_eq!(snapshot.disk_blocks, u32::MAX);
    }
}
