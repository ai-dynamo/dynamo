// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};

use crate::edge_index::EdgeIndex;
use crate::prelude::*;

/// Target capacity when growing a leaf edge: caps slack at 1/4 of the new length
/// (minimum 1 extra slot so tiny leaves do not reallocate on every single block),
/// preserving geometric amortized O(1) appends without Vec's 2x doubling bloat.
#[inline]
pub(crate) fn leaf_edge_capacity(new_len: usize) -> usize {
    new_len.saturating_add((new_len / 4).max(1))
}

/// Reserves capacity for appending `additional` entries to a leaf edge:
/// large batch jumps (`> 2x old_cap`) reserve exact `new_len`, while incremental
/// appends grow geometrically by 1.25x to cap leaf slack at <= 25%.
#[inline]
pub(crate) fn reserve_leaf_edge<T>(edge: &mut Vec<T>, additional: usize) {
    let old_len = edge.len();
    let new_len = old_len + additional;
    let old_cap = edge.capacity();
    if new_len > old_cap {
        let target_cap = if new_len > old_cap.saturating_mul(2) {
            new_len
        } else {
            leaf_edge_capacity(new_len)
        };
        edge.reserve_exact(target_cap.saturating_sub(old_len));
    }
}

/// Shrinks a retained split prefix via alloc + copy (not `shrink_to_fit`, which
/// calls `realloc` and does not shrink under mimalloc when `new_size >= old_size / 2`)
/// whenever excess capacity exceeds 25% of the retained length. The geometric
/// threshold bounds prefix slack at <= 25% (0% whenever a split drops > 20%)
/// while keeping repeated near-tail splits strictly amortized O(n).
#[inline]
pub(crate) fn shrink_split_prefix<T: Clone>(edge: &mut Vec<T>) {
    let len = edge.len();
    if edge.capacity() > len.saturating_add(len / 4) {
        *edge = edge.to_vec();
    }
}

pub(crate) fn append_dump_events(
    events: &mut Vec<RouterEvent>,
    event_id: &mut u64,
    parent_hash: Option<ExternalSequenceBlockHash>,
    edge: &[(LocalBlockHash, ExternalSequenceBlockHash)],
    full_workers: &[WorkerWithDpRank],
    worker_cutoffs: &[(WorkerWithDpRank, usize)],
) {
    let blocks = edge
        .iter()
        .map(|&(tokens_hash, block_hash)| KvCacheStoredBlockData {
            block_hash,
            tokens_hash,
            mm_extra_info: None,
        })
        .collect::<Vec<_>>();

    for &worker in full_workers {
        events.push(dump_event(worker, *event_id, parent_hash, blocks.clone()));
        *event_id += 1;
    }
    for &(worker, cutoff) in worker_cutoffs {
        events.push(dump_event(
            worker,
            *event_id,
            parent_hash,
            blocks[..cutoff].to_vec(),
        ));
        *event_id += 1;
    }
}

fn dump_event(
    worker: WorkerWithDpRank,
    event_id: u64,
    parent_hash: Option<ExternalSequenceBlockHash>,
    blocks: Vec<KvCacheStoredBlockData>,
) -> RouterEvent {
    RouterEvent::new(
        worker.worker_id,
        KvCacheEvent {
            event_id,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash,
                start_position: None,
                blocks,
            }),
            dp_rank: worker.dp_rank,
        },
    )
}

pub(crate) struct RemoveOutcome {
    pub(crate) stale_hashes: Vec<ExternalSequenceBlockHash>,
}

#[derive(Debug)]
pub(crate) struct NodeState {
    /// Compressed edge: sequence of `(LocalBlockHash, ExternalSequenceBlockHash)` pairs.
    /// Empty for the root node; non-empty for all other nodes.
    pub(crate) edge: Vec<(LocalBlockHash, ExternalSequenceBlockHash)>,
    /// Reverse index: `ExternalSequenceBlockHash` -> position in `edge`.
    pub(crate) edge_index: EdgeIndex,
    /// Workers with partial edge coverage. `worker_cutoffs[w] = k` means worker `w`
    /// has cached `edge[0..k]`, where `0 < k < edge.len()`.
    pub(crate) worker_cutoffs: FxHashMap<WorkerWithDpRank, usize>,
    /// Workers with full edge coverage.
    pub(crate) full_edge_workers: FxHashSet<WorkerWithDpRank>,
}

impl NodeState {
    pub(crate) fn empty() -> Self {
        Self {
            edge: Vec::new(),
            edge_index: EdgeIndex::default(),
            worker_cutoffs: FxHashMap::default(),
            full_edge_workers: FxHashSet::default(),
        }
    }

    pub(crate) fn for_blocks(blocks: &[KvCacheStoredBlockData], worker: WorkerWithDpRank) -> Self {
        let edge = blocks
            .iter()
            .map(|block| (block.tokens_hash, block.block_hash))
            .collect::<Vec<_>>();
        let mut full_edge_workers = FxHashSet::with_capacity_and_hasher(1, FxBuildHasher);
        full_edge_workers.insert(worker);

        Self {
            edge_index: EdgeIndex::build(&edge),
            edge,
            worker_cutoffs: FxHashMap::default(),
            full_edge_workers,
        }
    }

    /// The position of `hash` in the edge; its last one if the edge repeats it.
    #[inline]
    pub(crate) fn position(&self, hash: ExternalSequenceBlockHash) -> Option<usize> {
        self.edge_index.position(&self.edge, hash)
    }

    #[inline]
    pub(crate) fn current_cutoff(&self, worker: WorkerWithDpRank) -> usize {
        if self.full_edge_workers.contains(&worker) {
            self.edge.len()
        } else {
            self.worker_cutoffs.get(&worker).copied().unwrap_or(0)
        }
    }

    #[inline]
    pub(crate) fn covers_pos(&self, worker: WorkerWithDpRank, pos: usize) -> bool {
        self.full_edge_workers.contains(&worker)
            || matches!(self.worker_cutoffs.get(&worker), Some(&cutoff) if pos < cutoff)
    }

    fn newly_uncovered_hashes(
        &self,
        new_cutoff: usize,
        old_cutoff: usize,
    ) -> Vec<ExternalSequenceBlockHash> {
        debug_assert!(new_cutoff <= old_cutoff);
        debug_assert!(old_cutoff <= self.edge.len());
        self.edge[new_cutoff..old_cutoff]
            .iter()
            .map(|&(_, hash)| hash)
            .collect()
    }

    #[inline]
    pub(crate) fn drop_worker(&mut self, worker: WorkerWithDpRank) {
        self.full_edge_workers.remove(&worker);
        self.worker_cutoffs.remove(&worker);
    }

    #[inline]
    pub(crate) fn promote_to_full(&mut self, worker: WorkerWithDpRank) -> bool {
        if self.full_edge_workers.contains(&worker) {
            return false;
        }

        self.worker_cutoffs.remove(&worker);
        self.full_edge_workers.insert(worker);
        true
    }

    pub(crate) fn cover_prefix_for_worker(
        &mut self,
        worker: WorkerWithDpRank,
        cutoff: usize,
    ) -> bool {
        debug_assert!(cutoff <= self.edge.len());
        if cutoff == 0 {
            return false;
        }
        if cutoff >= self.edge.len() {
            return self.promote_to_full(worker);
        }
        if self.full_edge_workers.contains(&worker) {
            return false;
        }

        match self.worker_cutoffs.get_mut(&worker) {
            Some(existing) if *existing >= cutoff => false,
            Some(existing) => {
                *existing = cutoff;
                true
            }
            None => {
                self.worker_cutoffs.insert(worker, cutoff);
                true
            }
        }
    }

    pub(crate) fn tail_hash_is(&self, hash: ExternalSequenceBlockHash) -> bool {
        self.edge
            .last()
            .is_some_and(|&(_, edge_hash)| edge_hash == hash)
    }

    pub(crate) fn suffix_matches_store(
        &self,
        parent_pos: usize,
        blocks: &[KvCacheStoredBlockData],
    ) -> bool {
        let Some(suffix) = self.edge.get(parent_pos + 1..) else {
            return false;
        };
        if blocks.len() > suffix.len() {
            return false;
        }

        suffix
            .iter()
            .zip(blocks)
            .all(|(&(local_hash, block_hash), block)| {
                local_hash == block.tokens_hash && block_hash == block.block_hash
            })
    }

    pub(crate) fn store_starts_with_suffix(
        &self,
        parent_pos: usize,
        blocks: &[KvCacheStoredBlockData],
    ) -> Option<usize> {
        let suffix = self.edge.get(parent_pos + 1..)?;
        if blocks.len() <= suffix.len() {
            return None;
        }
        if !suffix
            .iter()
            .zip(blocks)
            .all(|(&(local_hash, block_hash), block)| {
                local_hash == block.tokens_hash && block_hash == block.block_hash
            })
        {
            return None;
        }

        Some(suffix.len())
    }

    pub(crate) fn append_blocks_to_leaf(
        &mut self,
        worker: WorkerWithDpRank,
        blocks: &[KvCacheStoredBlockData],
    ) {
        debug_assert!(!blocks.is_empty());

        let old_len = self.edge.len();
        let downgraded_workers = self
            .full_edge_workers
            .iter()
            .copied()
            .filter(|&full_worker| full_worker != worker)
            .collect::<Vec<_>>();
        for downgraded_worker in downgraded_workers {
            self.full_edge_workers.remove(&downgraded_worker);
            self.worker_cutoffs.insert(downgraded_worker, old_len);
        }
        self.promote_to_full(worker);

        reserve_leaf_edge(&mut self.edge, blocks.len());
        self.edge.extend(
            blocks
                .iter()
                .map(|block| (block.tokens_hash, block.block_hash)),
        );
        self.edge_index.extend(&self.edge, old_len);
    }

    pub(crate) fn remove_worker_at_pos(
        &mut self,
        worker: WorkerWithDpRank,
        pos: usize,
        removed_hash: ExternalSequenceBlockHash,
    ) -> RemoveOutcome {
        let current_cutoff = self.current_cutoff(worker);
        if pos >= current_cutoff {
            return RemoveOutcome {
                stale_hashes: vec![removed_hash],
            };
        }

        let new_cutoff = pos;
        let stale_hashes = self.newly_uncovered_hashes(new_cutoff, current_cutoff);

        if new_cutoff == 0 {
            self.drop_worker(worker);
        } else {
            self.full_edge_workers.remove(&worker);
            self.worker_cutoffs.insert(worker, new_cutoff);
        }

        RemoveOutcome { stale_hashes }
    }

    pub(crate) fn has_any_workers(&self) -> bool {
        !self.full_edge_workers.is_empty() || !self.worker_cutoffs.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn worker() -> WorkerWithDpRank {
        WorkerWithDpRank::new(1, 0)
    }

    fn block(hash: u64) -> KvCacheStoredBlockData {
        KvCacheStoredBlockData {
            tokens_hash: LocalBlockHash(hash),
            block_hash: ExternalSequenceBlockHash(hash),
            mm_extra_info: None,
        }
    }

    #[test]
    fn leaf_to_root_removes_return_only_newly_uncovered_hashes() {
        let worker = worker();
        let blocks = [block(1), block(2), block(3), block(4)];
        let mut state = NodeState::for_blocks(&blocks, worker);

        let pos_4 = state.position(ExternalSequenceBlockHash(4)).unwrap();
        let outcome = state.remove_worker_at_pos(worker, pos_4, ExternalSequenceBlockHash(4));
        assert_eq!(outcome.stale_hashes, vec![ExternalSequenceBlockHash(4)]);
        assert_eq!(state.current_cutoff(worker), 3);

        let pos_3 = state.position(ExternalSequenceBlockHash(3)).unwrap();
        let outcome = state.remove_worker_at_pos(worker, pos_3, ExternalSequenceBlockHash(3));
        assert_eq!(outcome.stale_hashes, vec![ExternalSequenceBlockHash(3)]);
        assert_eq!(state.current_cutoff(worker), 2);

        let pos_2 = state.position(ExternalSequenceBlockHash(2)).unwrap();
        let outcome = state.remove_worker_at_pos(worker, pos_2, ExternalSequenceBlockHash(2));
        assert_eq!(outcome.stale_hashes, vec![ExternalSequenceBlockHash(2)]);
        assert_eq!(state.current_cutoff(worker), 1);

        let pos_1 = state.position(ExternalSequenceBlockHash(1)).unwrap();
        let outcome = state.remove_worker_at_pos(worker, pos_1, ExternalSequenceBlockHash(1));
        assert_eq!(outcome.stale_hashes, vec![ExternalSequenceBlockHash(1)]);
        assert_eq!(state.current_cutoff(worker), 0);
        assert!(!state.has_any_workers());
    }
}
