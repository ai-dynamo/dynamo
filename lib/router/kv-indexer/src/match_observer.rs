// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::MatchDetails;
use crate::prelude::{
    ExternalSequenceBlockHash, LocalBlockHash, ResidencyOwnerKey, WorkerWithDpRank,
};
use rustc_hash::{FxHashMap, FxHashSet};

/// One compressed edge that matched the request: its coverage, and the blocks
/// of it that matched.
#[derive(Clone, Copy)]
pub struct MatchEdge<'a> {
    pub full_workers: &'a FxHashSet<WorkerWithDpRank>,
    pub worker_cutoffs: &'a FxHashMap<WorkerWithDpRank, usize>,
    pub first_node: bool,
    /// One-based position of `blocks[0]` from the request root.
    pub first_position: usize,
    /// The edge's blocks that matched the request, in order.
    pub blocks: &'a [(LocalBlockHash, ExternalSequenceBlockHash)],
}

/// Optional query-local evidence collection during an attention-tree walk.
///
/// Candidate workers are announced before the first block. Block positions are
/// one-based from the request root; final worker scores bound each worker's
/// actual coverage. Callbacks must not mutate or reenter the indexer and should
/// only update query-local state: concurrent trees invoke them under their
/// existing node read guard.
///
/// The concurrent compressed tree reports through `observe_edge`, once per
/// matched edge, and hands the surviving set to `emit_match_details`. The
/// single-thread `RadixTree` and the lower-tier walks call the per-worker and
/// per-block callbacks themselves, and that tree emits the credit itself.
/// `observe_edge` forwards to those callbacks unless an observer overrides it,
/// so an observer written against them sees the same sequence from either
/// tree. One that overrides `observe_edge` or `emit_match_details` to take
/// its candidates from them must not be given to `RadixTree`.
pub trait MatchObserver: Send {
    /// One matched edge of the concurrent tree, reported after its blocks
    /// were compared and under its node's read guard. Override it to take the
    /// candidates from `edge` and the blocks as one slice. The default
    /// announces the first node's workers, then each block.
    fn observe_edge(&mut self, edge: MatchEdge<'_>) {
        if edge.first_node {
            self.reserve_workers(edge.full_workers.len() + edge.worker_cutoffs.len());
            for &worker in edge.full_workers {
                self.observe_worker(worker);
            }
            for &worker in edge.worker_cutoffs.keys() {
                self.observe_worker(worker);
            }
        }
        for (offset, &(_, hash)) in edge.blocks.iter().enumerate() {
            self.observe_block(edge.first_position + offset, hash);
        }
    }

    /// Optional first-node candidate count, delivered before worker callbacks.
    /// This is a capacity hint; final match scores still determine coverage.
    fn reserve_workers(&mut self, _count: usize) {}
    fn observe_worker(&mut self, worker: WorkerWithDpRank);
    fn observe_cache_owner(&mut self, _owner: ResidencyOwnerKey) {}
    fn observe_block(&mut self, position: usize, hash: ExternalSequenceBlockHash);

    /// Consume the query-owned surviving set while emitting final credit. Prior
    /// cutoff results are already in `details`; implementations must handle
    /// those too. Returning the set hands it back for the tree's ordinary
    /// emission; `None` means this observer emitted the credit.
    ///
    /// `active_fingerprint` is the XOR of
    /// [`mix_worker`](crate::concurrent_radix_tree_compressed::mix_worker)
    /// over `active`, as the tree keeps it for the set. With the set's size
    /// it tells an observer that another worker set has the same members, up
    /// to a fingerprint collision, without a pass over them.
    fn emit_match_details(
        &mut self,
        active: FxHashSet<WorkerWithDpRank>,
        _active_fingerprint: u64,
        _raw_end: u32,
        _raw_hash: Option<ExternalSequenceBlockHash>,
        _details: &mut MatchDetails,
    ) -> Option<FxHashSet<WorkerWithDpRank>> {
        Some(active)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tokio_util::sync::CancellationToken;

    use super::*;
    use crate::prelude::{LocalBlockHash, compute_seq_hash_for_block};
    use crate::testing::{make_remove_event_with_parent, make_store_event};
    use crate::{
        KvIndexer, KvIndexerMetrics, MatchDetails, RadixTree, ThreadPoolIndexer,
        concurrent_radix_tree_compressed::ConcurrentRadixTreeCompressed,
    };

    #[derive(Default)]
    struct RecordingObserver {
        workers: Vec<WorkerWithDpRank>,
        blocks: Vec<(usize, ExternalSequenceBlockHash)>,
        reserved_workers: Option<usize>,
        worker_capacity: usize,
    }

    impl MatchObserver for RecordingObserver {
        fn reserve_workers(&mut self, count: usize) {
            assert!(self.workers.is_empty() && self.blocks.is_empty());
            assert!(self.reserved_workers.replace(count).is_none());
            self.workers.reserve(count);
            self.worker_capacity = self.workers.capacity();
        }

        fn observe_worker(&mut self, worker: WorkerWithDpRank) {
            assert!(self.reserved_workers.is_some());
            assert!(
                self.blocks.is_empty(),
                "workers must precede matched blocks"
            );
            self.workers.push(worker);
            assert_eq!(self.workers.capacity(), self.worker_capacity);
        }

        fn observe_block(&mut self, position: usize, hash: ExternalSequenceBlockHash) {
            self.blocks.push((position, hash));
        }
    }

    fn query() -> Vec<LocalBlockHash> {
        vec![LocalBlockHash(11), LocalBlockHash(12), LocalBlockHash(99)]
    }

    fn assert_observed_prefix(observer: &RecordingObserver, details: &MatchDetails) {
        assert_eq!(observer.reserved_workers, Some(2));
        let mut workers = observer.workers.clone();
        workers.sort_unstable();
        assert_eq!(
            workers,
            [WorkerWithDpRank::new(1, 0), WorkerWithDpRank::new(2, 0)]
        );
        let hashes = compute_seq_hash_for_block(&query()[..2]);
        assert_eq!(
            observer.blocks,
            vec![
                (1, ExternalSequenceBlockHash(hashes[0])),
                (2, ExternalSequenceBlockHash(hashes[1])),
            ]
        );
        assert_eq!(
            details.overlap_scores.scores[&WorkerWithDpRank::new(1, 0)],
            2
        );
        assert_eq!(
            details.overlap_scores.scores[&WorkerWithDpRank::new(2, 0)],
            1
        );
    }

    #[test]
    fn single_tree_observes_positions_and_preserves_partial_worker_coverage() {
        let mut tree = RadixTree::new();
        for worker in [1, 2] {
            tree.apply_event(make_store_event(worker, &[11, 12, 13]))
                .unwrap();
        }
        tree.apply_event(make_remove_event_with_parent(2, &[11], &[12, 13]))
            .unwrap();
        let expected = tree.find_match_details_with_options(query(), false, true);
        let mut observer = RecordingObserver::default();
        let details = tree.find_match_details_with_observer(query(), false, true, &mut observer);
        assert_observed_prefix(&observer, &details);
        assert_eq!(
            details.overlap_scores.scores,
            expected.overlap_scores.scores
        );
        assert_eq!(details.last_matched_hashes, expected.last_matched_hashes);
        assert_eq!(
            details.kv_transfer_candidates.unwrap().block_hashes,
            expected.kv_transfer_candidates.unwrap().block_hashes,
        );
        for missed in [vec![], vec![LocalBlockHash(98)]] {
            let mut observer = RecordingObserver::default();
            let details =
                tree.find_match_details_with_observer(missed, false, false, &mut observer);
            assert!(details.overlap_scores.scores.is_empty());
            assert!(observer.workers.is_empty());
            assert!(observer.blocks.is_empty());
            assert!(observer.reserved_workers.is_none());
        }
    }

    #[tokio::test]
    async fn concurrent_tree_observes_positions_without_retaining_a_hint_chain() {
        let indexer = ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 2, 16);
        for worker in [1, 2] {
            indexer
                .apply_event_and_wait(make_store_event(worker, &[11, 12, 13]))
                .await
                .unwrap();
        }
        indexer
            .apply_event_and_wait(make_remove_event_with_parent(2, &[11], &[12, 13]))
            .await
            .unwrap();
        let expected =
            indexer
                .backend()
                .find_match_details_impl_with_options(&query(), false, false);
        let mut observer = RecordingObserver::default();
        let details = indexer.backend().find_match_details_impl_with_observer(
            &query(),
            false,
            false,
            &mut observer,
        );
        assert_observed_prefix(&observer, &details);
        assert_eq!(
            details.overlap_scores.scores,
            expected.overlap_scores.scores
        );
        assert_eq!(details.last_matched_hashes, expected.last_matched_hashes);
        assert!(details.kv_transfer_candidates.is_none());
        for missed in [vec![], vec![LocalBlockHash(98)]] {
            let mut observer = RecordingObserver::default();
            let details = indexer.backend().find_match_details_impl_with_observer(
                &missed,
                false,
                false,
                &mut observer,
            );
            assert!(details.overlap_scores.scores.is_empty());
            assert!(observer.workers.is_empty());
            assert!(observer.blocks.is_empty());
            assert!(observer.reserved_workers.is_none());
        }
    }

    #[tokio::test]
    async fn concurrent_observer_keeps_absolute_positions_across_split_edges() {
        let indexer = ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 2, 16);
        indexer
            .apply_event_and_wait(make_store_event(1, &[11, 12, 13]))
            .await
            .unwrap();
        indexer
            .apply_event_and_wait(make_store_event(2, &[11, 12, 14]))
            .await
            .unwrap();
        let query = [LocalBlockHash(11), LocalBlockHash(12), LocalBlockHash(13)];
        let mut observer = RecordingObserver::default();
        let details = indexer.backend().find_match_details_impl_with_observer(
            &query,
            false,
            false,
            &mut observer,
        );
        assert_eq!(
            observer.blocks,
            compute_seq_hash_for_block(&query)
                .into_iter()
                .enumerate()
                .map(|(i, hash)| (i + 1, ExternalSequenceBlockHash(hash)))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            details.overlap_scores.scores[&WorkerWithDpRank::new(1, 0)],
            3
        );
        assert_eq!(
            details.overlap_scores.scores[&WorkerWithDpRank::new(2, 0)],
            2
        );
    }

    #[tokio::test]
    async fn actor_returns_the_owned_collector_with_matches() {
        let stop = CancellationToken::new();
        let indexer = KvIndexer::new(
            stop.clone(),
            16,
            Arc::new(KvIndexerMetrics::new_unregistered()),
        );
        for worker in [1, 2] {
            indexer
                .apply_event_and_wait(make_store_event(worker, &[11, 12, 13]))
                .await
                .unwrap();
        }
        indexer
            .apply_event_and_wait(make_remove_event_with_parent(2, &[11], &[12, 13]))
            .await
            .unwrap();
        let (details, observer) = indexer
            .find_match_details_with_observer(query(), false, Box::<RecordingObserver>::default())
            .await
            .unwrap();
        assert_observed_prefix(&observer, &details);
        assert!(details.kv_transfer_candidates.is_none());
        stop.cancel();
    }
}
