// SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sub-block tail index (`--kv-index-partial-tails`).
//!
//! An engine whose hash unit is smaller than the KV block size (vLLM
//! `--prefix-match-unit`) can reuse a prompt's trailing partial block. It
//! publishes that tail as a store of unit-sized blocks that chains below the
//! last full block, or below the root for a prompt shorter than one block.
//! The radix trees index full blocks only, so tails are kept here, per
//! `(worker, dp_rank, tier)`, as edges from a parent external hash and a unit
//! [`LocalBlockHash`] to the tail node's external hash.
//!
//! A lookup walks a worker's tail from the end of its full-block match. A tail
//! chained below a hash the walk never reaches, such as an interior unit hash
//! the engine did not publish, is therefore never credited.

use parking_lot::RwLock;
use rustc_hash::FxHashMap;

use crate::TieredMatchDetails;
use crate::lower_tier_indexers::lower_tier_query_order;
use crate::prelude::{
    BlockHashOptions, ExternalSequenceBlockHash, KvCacheEventData, KvCacheStoredBlockData,
    LocalBlockHash, ResidencyDomain, RouterEvent, StorageTier, WorkerId, WorkerWithDpRank,
    compute_block_hash_for_seq,
};

type TailEdge = (Option<ExternalSequenceBlockHash>, LocalBlockHash);

/// One rank's tails in one tier.
#[derive(Debug, Default)]
struct RankTails {
    unit: u32,
    /// The tail node at each edge. A `None` parent is the root.
    children: FxHashMap<TailEdge, ExternalSequenceBlockHash>,
    /// The edge of each tail node, for removals, which name only the node.
    edges: FxHashMap<ExternalSequenceBlockHash, TailEdge>,
}

impl RankTails {
    fn store(
        &mut self,
        unit: u32,
        parent: Option<ExternalSequenceBlockHash>,
        blocks: &[KvCacheStoredBlockData],
    ) {
        // The normalizer keeps one unit per rank until a clear, so a new unit
        // means the engine restarted: the old tails name nothing it holds.
        if self.unit != unit {
            self.children.clear();
            self.edges.clear();
            self.unit = unit;
        }
        let mut parent = parent;
        for block in blocks {
            let edge = (parent, block.tokens_hash);
            if let Some(previous) = self.edges.insert(block.block_hash, edge)
                && previous != edge
                && self.children.get(&previous) == Some(&block.block_hash)
            {
                self.children.remove(&previous);
            }
            if let Some(replaced) = self.children.insert(edge, block.block_hash)
                && replaced != block.block_hash
            {
                self.edges.remove(&replaced);
            }
            parent = Some(block.block_hash);
        }
    }

    fn remove(&mut self, hashes: &[ExternalSequenceBlockHash]) {
        for hash in hashes {
            if let Some(edge) = self.edges.remove(hash)
                && self.children.get(&edge) == Some(hash)
            {
                self.children.remove(&edge);
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }

    /// Units matched from `anchor` along `unit_hashes`.
    fn walk(
        &self,
        anchor: Option<ExternalSequenceBlockHash>,
        unit_hashes: &[LocalBlockHash],
        mut can_resume: impl FnMut(ExternalSequenceBlockHash) -> bool,
    ) -> usize {
        let mut parent = anchor;
        let mut matched = 0;
        for (offset, &unit_hash) in unit_hashes.iter().enumerate() {
            let Some(&child) = self.children.get(&(parent, unit_hash)) else {
                break;
            };
            parent = Some(child);
            if can_resume(child) {
                matched = offset + 1;
            }
        }
        matched
    }
}

/// What the other indexes do with an event once the tail index has seen it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TailDisposition {
    /// A tail store, which no other index takes.
    Consumed,
    /// Any other event. A removal or clear may already have dropped tails.
    Continue,
}

/// Tails of every worker-owned rank and tier of one routing partition.
#[derive(Debug, Default)]
pub struct PartialTailIndex {
    ranks: RwLock<FxHashMap<(WorkerWithDpRank, StorageTier), RankTails>>,
}

impl PartialTailIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Apply the part of `event` that concerns tails.
    ///
    /// Removals name no size, so each one is also looked up here, but only
    /// for a rank and tier that holds tails. A clear from a worker-owned
    /// source drops all of that rank's tails. Tails are only stored for
    /// worker-owned events, so a cache-owner clear has none to drop.
    pub fn apply_event(&self, event: &RouterEvent) -> TailDisposition {
        if event.kv_cache_group.is_some() {
            return TailDisposition::Continue;
        }
        let worker_owned = event.resolved_residency_domain() == Ok(ResidencyDomain::Worker);
        if !worker_owned {
            return if event.partial_tail_unit.is_some() {
                TailDisposition::Consumed
            } else {
                TailDisposition::Continue
            };
        }
        let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
        if let Some(unit) = event.partial_tail_unit {
            if let KvCacheEventData::Stored(store) = &event.event.data {
                self.ranks
                    .write()
                    .entry((worker, event.storage_tier))
                    .or_default()
                    .store(unit.get(), store.parent_hash, &store.blocks);
            }
            return TailDisposition::Consumed;
        }
        match &event.event.data {
            KvCacheEventData::Removed(remove) => {
                let key = (worker, event.storage_tier);
                // Read first: most removals name full blocks only, and must
                // not take the write lock.
                let names_a_tail = self.ranks.read().get(&key).is_some_and(|rank| {
                    remove
                        .block_hashes
                        .iter()
                        .any(|hash| rank.edges.contains_key(hash))
                });
                if !names_a_tail {
                    return TailDisposition::Continue;
                }
                let mut ranks = self.ranks.write();
                if let Some(rank) = ranks.get_mut(&key) {
                    rank.remove(&remove.block_hashes);
                    if rank.is_empty() {
                        ranks.remove(&key);
                    }
                }
            }
            KvCacheEventData::Cleared => {
                self.remove_rank(worker);
            }
            KvCacheEventData::Stored(_) => {}
        }
        TailDisposition::Continue
    }

    pub(crate) fn dump_events(&self) -> Vec<RouterEvent> {
        let ranks = self.ranks.read();
        let mut events = Vec::new();
        for (&(worker, tier), rank) in ranks.iter() {
            let Some(unit) = std::num::NonZeroU32::new(rank.unit) else {
                continue;
            };
            for (&hash, &(parent_hash, tokens_hash)) in &rank.edges {
                let mut event = RouterEvent::new(
                    worker.worker_id,
                    crate::prelude::KvCacheEvent {
                        event_id: 0,
                        dp_rank: worker.dp_rank,
                        data: KvCacheEventData::Stored(crate::prelude::KvCacheStoreData {
                            parent_hash,
                            start_position: None,
                            blocks: vec![KvCacheStoredBlockData {
                                block_hash: hash,
                                tokens_hash,
                                mm_extra_info: None,
                            }],
                        }),
                    },
                )
                .with_partial_tail_unit(unit);
                event.storage_tier = tier;
                events.push(event);
            }
        }
        events
    }

    /// Drop every tier's tails of one rank.
    pub fn remove_rank(&self, worker: WorkerWithDpRank) {
        let mut ranks = self.ranks.write();
        if !ranks.is_empty() {
            ranks.retain(|(rank, _), _| *rank != worker);
        }
    }

    /// Drop every tier's tails of every rank of a worker.
    pub fn remove_worker(&self, worker_id: WorkerId) {
        let mut ranks = self.ranks.write();
        if !ranks.is_empty() {
            ranks.retain(|(rank, _), _| rank.worker_id != worker_id);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.ranks.read().is_empty()
    }

    /// Record in `tiered.partial_tail_tokens` the tail tokens each rank holds
    /// past the end of its full-block match, per tier.
    ///
    /// `can_resume` must confirm that a hybrid rank holds a complete recurrent
    /// checkpoint at the tail endpoint in the same tier.
    /// `tokens` and `options` are the request's, as hashed for `tiered`;
    /// multimodal requests are not credited, so `block_mm_infos` is ignored.
    /// The unit hashes of one block window are computed once per request and
    /// unit, and only for a window some rank with tails starts at. They are
    /// computed without the lock, so tail writers do not wait on hashing.
    pub fn credit(
        &self,
        tiered: &mut TieredMatchDetails,
        tokens: &[u32],
        block_size: u32,
        options: BlockHashOptions<'_>,
        mut can_resume: impl FnMut(WorkerWithDpRank, StorageTier, ExternalSequenceBlockHash) -> bool,
    ) {
        if block_size == 0 {
            return;
        }
        let block = block_size as usize;
        // The engine always computes the final prompt token.
        let reusable = tokens.len().saturating_sub(1);
        // (rank, tier, anchor, window start, unit, at most this many units)
        let mut walks = Vec::new();
        for (&(worker, tier), rank) in self.ranks.read().iter() {
            let Some((matched_blocks, anchor)) = full_block_anchor(tiered, worker) else {
                continue;
            };
            let start = matched_blocks.saturating_mul(block);
            let unit = rank.unit as usize;
            if unit == 0 || start >= reusable {
                continue;
            }
            // A tail is shorter than a block.
            let max_units = (block / unit)
                .saturating_sub(1)
                .min((reusable - start) / unit);
            if max_units > 0 {
                walks.push((worker, tier, anchor, start, rank.unit, max_units));
            }
        }
        if walks.is_empty() {
            return;
        }
        let options = BlockHashOptions {
            block_mm_infos: None,
            ..options
        };
        let mut windows: FxHashMap<(usize, u32), Vec<LocalBlockHash>> = FxHashMap::default();
        for &(_, _, _, start, unit, _) in &walks {
            windows.entry((start, unit)).or_insert_with(|| {
                // A tail is at most `block / unit - 1` units, so the window
                // stops one unit short of the block (`unit < block` here).
                let end = tokens
                    .len()
                    .min(start + block - unit as usize + options.lookahead());
                compute_block_hash_for_seq(&tokens[start..end], unit, options)
            });
        }
        let ranks = self.ranks.read();
        for (worker, tier, anchor, start, unit, max_units) in walks {
            // A rank cleared or restarted with another unit since the first
            // read is skipped.
            let Some(rank) = ranks.get(&(worker, tier)).filter(|rank| rank.unit == unit) else {
                continue;
            };
            let unit_hashes = &windows[&(start, unit)];
            let matched = rank.walk(
                anchor,
                &unit_hashes[..max_units.min(unit_hashes.len())],
                |hash| can_resume(worker, tier, hash),
            );
            if matched > 0 {
                tiered
                    .partial_tail_tokens
                    .insert((worker, tier), matched * unit as usize);
            }
        }
    }
}

/// Where `worker`'s full-block match ends: its block count and last external
/// hash, after the deepest tier that extended it. `None` when the match has
/// blocks but no hash to walk from.
fn full_block_anchor(
    tiered: &TieredMatchDetails,
    worker: WorkerWithDpRank,
) -> Option<(usize, Option<ExternalSequenceBlockHash>)> {
    for tier in lower_tier_query_order().into_iter().rev() {
        if let Some(continuation) = tiered
            .lower_tier
            .get(&tier)
            .and_then(|details| details.next_continuations.get(&worker))
        {
            return anchor(continuation.start_pos, continuation.last_matched_hash);
        }
    }
    let matched = tiered
        .device
        .overlap_scores
        .scores
        .get(&worker)
        .copied()
        .unwrap_or(0) as usize;
    anchor(
        matched,
        tiered.device.last_matched_hashes.get(&worker).copied(),
    )
}

fn anchor(
    matched_blocks: usize,
    hash: Option<ExternalSequenceBlockHash>,
) -> Option<(usize, Option<ExternalSequenceBlockHash>)> {
    match (matched_blocks, hash) {
        (0, _) => Some((0, None)),
        (_, Some(hash)) => Some((matched_blocks, Some(hash))),
        (_, None) => None,
    }
}

#[cfg(test)]
pub(crate) fn unit(value: u32) -> std::num::NonZeroU32 {
    std::num::NonZeroU32::new(value).expect("a tail unit is not zero")
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::backend::test_util::flush;
    use crate::prelude::{KvCacheEvent, KvCacheStoreData};
    use crate::testing::{remove_event, router_event, stored_blocks_with_sequence_hashes};
    use crate::{Indexer, IndexerPolicy, KvIndexerMetrics, create_indexer_with_policy};
    use dynamo_router_protocol::identity::{
        CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
        RoutingScopeId, StableDpSlotId,
    };

    const BLOCK: u32 = 8;
    const UNIT: u32 = 2;

    fn unit_hashes(tokens: &[u32]) -> Vec<LocalBlockHash> {
        compute_block_hash_for_seq(tokens, UNIT, BlockHashOptions::default())
    }

    fn full_store(
        worker: WorkerWithDpRank,
        parent: Option<u64>,
        tokens: &[u32],
        hash: u64,
    ) -> RouterEvent {
        router_event(
            worker.worker_id,
            0,
            worker.dp_rank,
            KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: parent.map(ExternalSequenceBlockHash),
                start_position: None,
                blocks: stored_blocks_with_sequence_hashes(
                    &compute_block_hash_for_seq(tokens, BLOCK, BlockHashOptions::default()),
                    &[hash],
                ),
            }),
        )
    }

    /// A tail store of `tokens` at `UNIT`, one external hash per unit.
    fn tail_store(
        worker: WorkerWithDpRank,
        parent: Option<u64>,
        tokens: &[u32],
        hashes: &[u64],
    ) -> RouterEvent {
        router_event(
            worker.worker_id,
            0,
            worker.dp_rank,
            KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: parent.map(ExternalSequenceBlockHash),
                start_position: None,
                blocks: stored_blocks_with_sequence_hashes(&unit_hashes(tokens), hashes),
            }),
        )
        .with_partial_tail_unit(unit(UNIT))
    }

    fn in_tier(mut event: RouterEvent, tier: StorageTier) -> RouterEvent {
        event.storage_tier = tier;
        event
    }

    fn remove(worker: WorkerWithDpRank, hashes: &[u64]) -> RouterEvent {
        remove_event(
            worker.worker_id,
            0,
            worker.dp_rank,
            hashes
                .iter()
                .copied()
                .map(ExternalSequenceBlockHash)
                .collect(),
        )
    }

    fn clear(worker: WorkerWithDpRank) -> RouterEvent {
        router_event(
            worker.worker_id,
            0,
            worker.dp_rank,
            KvCacheEventData::Cleared,
        )
    }

    /// Device matches with `blocks` full blocks ending at `last`, per worker.
    fn device_match(matches: &[(WorkerWithDpRank, u32, u64)]) -> TieredMatchDetails {
        let mut tiered = TieredMatchDetails::default();
        for &(worker, blocks, last) in matches {
            tiered.device.overlap_scores.scores.insert(worker, blocks);
            tiered
                .device
                .last_matched_hashes
                .insert(worker, ExternalSequenceBlockHash(last));
        }
        tiered
    }

    fn credited(
        index: &PartialTailIndex,
        mut tiered: TieredMatchDetails,
        tokens: &[u32],
    ) -> FxHashMap<(WorkerWithDpRank, StorageTier), usize> {
        index.credit(
            &mut tiered,
            tokens,
            BLOCK,
            BlockHashOptions::default(),
            |_, _, _| true,
        );
        tiered.partial_tail_tokens
    }

    const A: WorkerWithDpRank = WorkerWithDpRank {
        worker_id: 1,
        dp_rank: 0,
    };
    const B: WorkerWithDpRank = WorkerWithDpRank {
        worker_id: 2,
        dp_rank: 0,
    };

    /// One full block, then three tail units and the final prompt token.
    fn prompt() -> Vec<u32> {
        (0..15).collect()
    }

    #[test]
    fn walk_credits_the_matched_prefix_of_a_tail_and_stops_at_divergence() {
        let index = PartialTailIndex::new();
        let tokens = prompt();
        assert_eq!(
            index.apply_event(&tail_store(A, Some(100), &tokens[8..14], &[11, 12, 13])),
            TailDisposition::Consumed
        );
        // B's second unit differs from the request.
        assert_eq!(
            index.apply_event(&tail_store(B, Some(100), &[8, 9, 99, 99], &[21, 22])),
            TailDisposition::Consumed
        );

        let matches = device_match(&[(A, 1, 100), (B, 1, 100)]);
        let credit = credited(&index, matches.clone(), &tokens);
        assert_eq!(credit[&(A, StorageTier::Device)], 6);
        assert_eq!(credit[&(B, StorageTier::Device)], 2);

        // The engine computes the final prompt token, so it is never credited.
        let credit = credited(&index, matches, &tokens[..13]);
        assert_eq!(credit[&(A, StorageTier::Device)], 4);
    }

    #[test]
    fn root_tail_is_credited_without_a_full_block() {
        let index = PartialTailIndex::new();
        index.apply_event(&tail_store(A, None, &[20, 21, 22, 23], &[31, 32]));
        let credit = credited(&index, TieredMatchDetails::default(), &[20, 21, 22, 23, 24]);
        assert_eq!(credit[&(A, StorageTier::Device)], 4);
    }

    /// vLLM chains a longer device tail below an interior unit hash it never
    /// published. No walk reaches that hash, so the tail is never credited.
    #[test]
    fn a_tail_below_an_unpublished_parent_is_not_credited() {
        let index = PartialTailIndex::new();
        let tokens = prompt();
        // The tokens are the first unit after the matched block, so only the
        // parent tells this tail apart from one stored below block 100.
        index.apply_event(&tail_store(A, Some(999), &tokens[8..10], &[12]));
        let credit = credited(&index, device_match(&[(A, 1, 100)]), &tokens);
        assert!(credit.is_empty());
    }

    #[test]
    fn removals_drop_tail_nodes_and_ignore_unknown_hashes() {
        let index = PartialTailIndex::new();
        let tokens = prompt();
        index.apply_event(&tail_store(A, Some(100), &tokens[8..14], &[11, 12, 13]));
        // A full block's removal, or an unknown hash, changes nothing.
        assert_eq!(
            index.apply_event(&remove(A, &[100, 555])),
            TailDisposition::Continue
        );
        assert_eq!(
            credited(&index, device_match(&[(A, 1, 100)]), &tokens)[&(A, StorageTier::Device)],
            6
        );
        index.apply_event(&remove(A, &[12]));
        assert_eq!(
            credited(&index, device_match(&[(A, 1, 100)]), &tokens)[&(A, StorageTier::Device)],
            2
        );
        index.apply_event(&remove(A, &[11, 13]));
        assert!(index.is_empty());
    }

    #[test]
    fn rank_tier_worker_and_owner_clears() {
        let index = PartialTailIndex::new();
        let tokens = prompt();
        let a1 = WorkerWithDpRank::new(A.worker_id, 1);
        let host_tail = in_tier(
            tail_store(A, Some(100), &tokens[8..10], &[41]),
            StorageTier::HostPinned,
        );
        for event in [
            tail_store(A, Some(100), &tokens[8..10], &[11]),
            host_tail,
            tail_store(a1, Some(100), &tokens[8..10], &[51]),
            tail_store(B, Some(100), &tokens[8..10], &[21]),
        ] {
            index.apply_event(&event);
        }
        let all = device_match(&[(A, 1, 100), (a1, 1, 100), (B, 1, 100)]);
        assert_eq!(credited(&index, all.clone(), &tokens).len(), 4);

        // A cache-owner clear names no worker-owned tail.
        let owner = CacheOwnerId::new(
            PoolId::new(
                IndexerDomainId::new(
                    CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                    RoutingScopeId::new([2; 16], IdentitySource::Explicit),
                ),
                ClusterId::new(3),
            ),
            StableDpSlotId::new([4; 16], IdentitySource::Explicit),
        );
        index.apply_event(&RouterEvent::with_cache_owner(
            A.worker_id,
            KvCacheEvent {
                event_id: 0,
                data: KvCacheEventData::Cleared,
                dp_rank: 0,
            },
            StorageTier::HostPinned,
            owner,
        ));
        assert_eq!(credited(&index, all.clone(), &tokens).len(), 4);

        // A state-agent stream still owns Worker-domain tails.
        let tail = tail_store(A, Some(11), &tokens[10..12], &[12]).with_state_source(owner);
        index.apply_event(&tail);
        assert_eq!(
            credited(&index, all.clone(), &tokens)[&(A, StorageTier::Device)],
            4
        );

        let mut owner_remove = remove(A, &[41]);
        owner_remove.residency_domain =
            crate::prelude::WireResidencyDomain::explicit(ResidencyDomain::CacheOwner);
        owner_remove.storage_tier = StorageTier::HostPinned;
        owner_remove.state_source = Some(owner);
        index.apply_event(&owner_remove);
        assert_eq!(credited(&index, all.clone(), &tokens).len(), 4);

        // A rank's clear drops every tier of that rank only.
        index.apply_event(&clear(A).with_state_source(owner));
        let credit = credited(&index, all.clone(), &tokens);
        assert_eq!(credit.len(), 2);
        assert!(credit.contains_key(&(a1, StorageTier::Device)));

        index.remove_worker(A.worker_id);
        let credit = credited(&index, all.clone(), &tokens);
        assert_eq!(
            credit.keys().collect::<Vec<_>>(),
            vec![&(B, StorageTier::Device)]
        );
        index.remove_rank(B);
        assert!(index.is_empty());
    }

    /// The tail walk starts where the deepest tier left a worker's match.
    #[test]
    fn lower_tier_continuation_is_the_anchor() {
        let index = PartialTailIndex::new();
        let tokens: Vec<u32> = (0..23).collect();
        let host_tail = in_tier(
            tail_store(A, Some(200), &tokens[16..20], &[61, 62]),
            StorageTier::HostPinned,
        );
        index.apply_event(&host_tail);
        let mut tiered = device_match(&[(A, 1, 100)]);
        let mut host = crate::LowerTierMatchDetails::default();
        host.hits.insert(A, 1);
        host.next_continuations.insert(
            A,
            crate::LowerTierContinuation::new(2, ExternalSequenceBlockHash(200)),
        );
        tiered.lower_tier.insert(StorageTier::HostPinned, host);
        let credit = credited(&index, tiered, &tokens);
        assert_eq!(credit[&(A, StorageTier::HostPinned)], 4);
    }

    fn indexer(partial_tails: bool) -> Indexer {
        create_indexer_with_policy(
            BLOCK,
            1,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            &IndexerPolicy {
                partial_tails,
                ..IndexerPolicy::event_driven()
            },
        )
    }

    async fn tail_tokens(
        indexer: &Indexer,
        tokens: &[u32],
    ) -> (
        FxHashMap<WorkerWithDpRank, u32>,
        FxHashMap<(WorkerWithDpRank, StorageTier), usize>,
    ) {
        flush(indexer).await;
        let hashes = compute_block_hash_for_seq(tokens, BLOCK, BlockHashOptions::default());
        let mut tiered = indexer.find_tiered_matches(hashes).await.unwrap();
        indexer.credit_partial_tails(&mut tiered, tokens, BLOCK, BlockHashOptions::default());
        let scores = tiered
            .device
            .overlap_scores
            .scores
            .iter()
            .map(|(worker, blocks)| (*worker, *blocks))
            .collect();
        (scores, tiered.partial_tail_tokens)
    }

    #[tokio::test]
    async fn peer_snapshot_preserves_partial_tail_credit() {
        let tokens = prompt();
        let short = [20, 21, 22, 23, 24];
        for num_threads in [1, 2] {
            let make_indexer = || {
                create_indexer_with_policy(
                    BLOCK,
                    num_threads,
                    Arc::new(KvIndexerMetrics::new_unregistered()),
                    &IndexerPolicy {
                        partial_tails: true,
                        ..IndexerPolicy::event_driven()
                    },
                )
            };
            let original = make_indexer();
            for event in [
                full_store(A, None, &tokens[..8], 100),
                tail_store(A, Some(100), &tokens[8..14], &[11, 12, 13]),
                in_tier(
                    tail_store(B, None, &short[..4], &[31, 32]),
                    StorageTier::HostPinned,
                ),
            ] {
                original.apply_event_routed(event).await.unwrap();
            }
            let recovered = make_indexer();
            for event in original.dump_events().await.unwrap() {
                recovered.apply_event_routed(event).await.unwrap();
            }
            for probe in [&tokens[..], &short[..]] {
                let before = tail_tokens(&original, probe).await;
                assert!(!before.1.is_empty());
                assert_eq!(tail_tokens(&recovered, probe).await, before);
            }
        }
    }

    #[tokio::test]
    async fn hybrid_tails_require_a_current_checkpoint_on_the_same_rank_and_tier() {
        use crate::prelude::{KvCacheGroupKind, KvCacheGroupTag};
        let tokens = [20, 21, 22, 23, 24, 25, 26];
        for threads in [1, 2] {
            let indexer = create_indexer_with_policy(
                BLOCK,
                threads,
                Arc::new(KvIndexerMetrics::new_unregistered()),
                &IndexerPolicy {
                    partial_tails: true,
                    ..IndexerPolicy::event_driven()
                },
            );
            for worker in [A, B] {
                indexer
                    .apply_event_routed(tail_store(worker, None, &tokens[..6], &[31, 32, 33]))
                    .await
                    .unwrap();
            }
            indexer
                .apply_event_routed(in_tier(
                    tail_store(A, None, &tokens[..6], &[31, 32, 33]),
                    StorageTier::HostPinned,
                ))
                .await
                .unwrap();
            let checkpoint = |worker, hashes: &[u64], tier| {
                let mut event = in_tier(
                    tail_store(worker, None, &tokens[..hashes.len() * 2], hashes),
                    tier,
                );
                event.partial_tail_unit = None;
                event.with_kv_cache_group(KvCacheGroupTag {
                    kind: KvCacheGroupKind::RecurrentCheckpoint,
                })
            };
            indexer
                .apply_event_routed(checkpoint(A, &[], StorageTier::Device))
                .await
                .unwrap();
            let (_, tails) = tail_tokens(&indexer, &tokens).await;
            assert!(!tails.contains_key(&(A, StorageTier::Device)));
            assert!(!tails.contains_key(&(A, StorageTier::HostPinned)));
            assert_eq!(tails[&(B, StorageTier::Device)], 6);

            indexer
                .apply_event_routed(checkpoint(B, &[31, 32, 33], StorageTier::Device))
                .await
                .unwrap();
            indexer
                .apply_event_routed(checkpoint(A, &[31, 32], StorageTier::HostPinned))
                .await
                .unwrap();
            let (_, tails) = tail_tokens(&indexer, &tokens).await;
            assert!(!tails.contains_key(&(A, StorageTier::Device)));
            assert_eq!(tails[&(A, StorageTier::HostPinned)], 4);

            indexer
                .apply_event_routed(checkpoint(A, &[31], StorageTier::Device))
                .await
                .unwrap();
            let (_, tails) = tail_tokens(&indexer, &tokens).await;
            assert_eq!(tails[&(A, StorageTier::Device)], 2);
            let removal = remove(A, &[31]).with_kv_cache_group(KvCacheGroupTag {
                kind: KvCacheGroupKind::RecurrentCheckpoint,
            });
            indexer.apply_event_routed(removal).await.unwrap();
            let (_, tails) = tail_tokens(&indexer, &tokens).await;
            assert!(!tails.contains_key(&(A, StorageTier::Device)));
            assert_eq!(tails[&(A, StorageTier::HostPinned)], 4);
            indexer
                .apply_event_routed(checkpoint(A, &[31], StorageTier::Device))
                .await
                .unwrap();
            let (_, tails) = tail_tokens(&indexer, &tokens).await;
            assert_eq!(tails[&(A, StorageTier::Device)], 2);
        }
    }

    /// A recorded event stream of full blocks, root and chained tails,
    /// removals and a clear, replayed through the router's indexer: the
    /// predicted tail tokens at each probe, including when the longer tail
    /// loses a unit. Replayed with the option off, the stream gives what it
    /// gives without its tail events.
    #[tokio::test]
    async fn replayed_tail_stream_predicts_tail_tokens_and_is_inert_when_off() {
        let tokens = prompt();
        let short: Vec<u32> = vec![20, 21, 22, 23, 24];
        let stream = vec![
            full_store(A, None, &tokens[..8], 100),
            full_store(B, None, &tokens[..8], 100),
            tail_store(A, Some(100), &tokens[8..14], &[11, 12, 13]),
            tail_store(B, Some(100), &tokens[8..12], &[21, 22]),
            tail_store(B, None, &short[..4], &[31, 32]),
        ];
        let probe_after_removal = vec![remove(A, &[12])];
        let probe_after_clear = vec![clear(B)];

        let on = indexer(true);
        assert!(on.indexes_partial_tails());
        for event in stream.clone() {
            on.apply_event_routed(event).await.unwrap();
        }
        let (scores, tails) = tail_tokens(&on, &tokens).await;
        assert_eq!((scores[&A], scores[&B]), (1, 1));
        assert_eq!(tails[&(A, StorageTier::Device)], 6);
        assert_eq!(tails[&(B, StorageTier::Device)], 4);
        let (_, tails) = tail_tokens(&on, &short).await;
        assert_eq!(tails[&(B, StorageTier::Device)], 4);
        assert!(!tails.contains_key(&(A, StorageTier::Device)));

        // A loses its second unit: the walk stops after one, so B now holds
        // the longer matched tail.
        for event in probe_after_removal.clone() {
            on.apply_event_routed(event).await.unwrap();
        }
        let (_, tails) = tail_tokens(&on, &tokens).await;
        assert_eq!(tails[&(A, StorageTier::Device)], 2);
        assert_eq!(tails[&(B, StorageTier::Device)], 4);

        for event in probe_after_clear.clone() {
            on.apply_event_routed(event).await.unwrap();
        }
        let (scores, tails) = tail_tokens(&on, &tokens).await;
        assert!(!scores.contains_key(&B));
        assert_eq!(
            tails.keys().collect::<Vec<_>>(),
            vec![&(A, StorageTier::Device)]
        );

        on.remove_worker(A.worker_id).await;
        assert!(tail_tokens(&on, &tokens).await.1.is_empty());

        // Off: the tail events are dropped and nothing else changes.
        let off = indexer(false);
        let without_tails = indexer(false);
        let all: Vec<_> = stream
            .into_iter()
            .chain(probe_after_removal)
            .chain(probe_after_clear)
            .collect();
        for event in all {
            if event.partial_tail_unit.is_none() {
                without_tails
                    .apply_event_routed(event.clone())
                    .await
                    .unwrap();
            }
            off.apply_event_routed(event).await.unwrap();
        }
        for probe in [&tokens, &short] {
            let (off_scores, off_tails) = tail_tokens(&off, probe).await;
            let (expected_scores, _) = tail_tokens(&without_tails, probe).await;
            assert_eq!(off_scores, expected_scores);
            assert!(off_tails.is_empty());
        }
        assert_eq!(
            off.dump_events().await.unwrap().len(),
            without_tails.dump_events().await.unwrap().len()
        );
    }
}
