// SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
    /// Unweighted sub-block tail tokens per rank, at its longest tier. Empty
    /// unless the router indexes tails.
    pub partial_tail_tokens: FxHashMap<WorkerWithDpRank, usize>,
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
            partial_tail_tokens: partial_tail_tokens_by_rank(self.tiered),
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
            *effective_overlap_blocks.entry(*worker).or_insert(0.0) += *hits as f64 * weight;
        }
    }

    // A sub-block tail adds a fraction of a block at its tier's weight, once per
    // rank at its best tier. Block counts stay whole: only this estimate sees it.
    if !tiered_matches.partial_tail_tokens.is_empty() && block_size > 0 {
        let mut tail_blocks: FxHashMap<WorkerWithDpRank, f64> = FxHashMap::default();
        for (&(worker, tier), &tokens) in &tiered_matches.partial_tail_tokens {
            let credit =
                tokens as f64 * cache_hit_weight_for_tier(weights, tier) / block_size as f64;
            let best = tail_blocks.entry(worker).or_insert(0.0);
            *best = best.max(credit);
        }
        for (worker, credit) in tail_blocks {
            if credit > 0.0 {
                *effective_overlap_blocks.entry(worker).or_insert(0.0) += credit;
            }
        }
    }

    let cached_tokens = effective_overlap_blocks
        .iter()
        .map(|(worker, overlap)| {
            (
                *worker,
                (*overlap * block_size as f64).round().max(0.0) as usize,
            )
        })
        .collect();

    CacheHitEstimates {
        effective_overlap_blocks,
        cached_tokens,
    }
}

fn partial_tail_tokens_by_rank(
    tiered_matches: &TieredMatchDetails,
) -> FxHashMap<WorkerWithDpRank, usize> {
    let mut by_rank = FxHashMap::default();
    for (&(worker, _), &tokens) in &tiered_matches.partial_tail_tokens {
        let longest = by_rank.entry(worker).or_insert(0);
        *longest = tokens.max(*longest);
    }
    by_rank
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
            ..Default::default()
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
            ..Default::default()
        };

        let estimates =
            cache_hit_estimates_from_tiered_matches(&CacheHitWeights::default(), 16, &tiered);

        assert_eq!(estimates.effective_overlap_blocks[&worker_1], 3.25);
        assert_eq!(estimates.cached_tokens[&worker_1], 52);
        assert_eq!(estimates.effective_overlap_blocks[&worker_2], 0.75);
        assert_eq!(estimates.cached_tokens[&worker_2], 12);
    }

    /// A tail adds its tokens as a fraction of a block at its tier's weight,
    /// once per rank at its best tier, and leaves block counts whole.
    #[test]
    fn partial_tail_tokens_add_a_weighted_fraction_of_a_block() {
        let device_tail = WorkerWithDpRank::new(1, 0);
        let host_tail = WorkerWithDpRank::new(2, 0);
        let mut device = OverlapScores::new();
        device.scores.insert(device_tail, 2);
        device.scores.insert(host_tail, 2);
        let mut tiered = TieredMatchDetails {
            device: MatchDetails {
                overlap_scores: device,
                ..Default::default()
            },
            ..Default::default()
        };
        let weights = CacheHitWeights {
            host: 0.5,
            disk: 0.25,
        };
        let without = cache_hit_estimates_from_tiered_matches(&weights, 16, &tiered);

        tiered
            .partial_tail_tokens
            .insert((device_tail, StorageTier::Device), 8);
        tiered
            .partial_tail_tokens
            .insert((device_tail, StorageTier::HostPinned), 12);
        tiered
            .partial_tail_tokens
            .insert((host_tail, StorageTier::HostPinned), 8);
        let with = cache_hit_estimates_from_tiered_matches(&weights, 16, &tiered);

        assert_eq!(without.effective_overlap_blocks[&device_tail], 2.0);
        assert_eq!(with.effective_overlap_blocks[&device_tail], 2.5);
        assert_eq!(with.cached_tokens[&device_tail], 40);
        assert_eq!(with.effective_overlap_blocks[&host_tail], 2.25);
        assert_eq!(with.cached_tokens[&host_tail], 36);
        assert_eq!(
            tier_overlap_blocks_from_tiered_matches(&tiered).device[&device_tail],
            2
        );
        let signals = OverlapAnalysis::new(&weights, 16, &tiered).signals();
        assert_eq!(signals.partial_tail_tokens[&device_tail], 12);
        assert_eq!(signals.partial_tail_tokens[&host_tail], 8);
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
            ..Default::default()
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
