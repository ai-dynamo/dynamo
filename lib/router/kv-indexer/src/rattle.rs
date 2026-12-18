// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The KV indexer written in Rattle (`lib/router/rattle`), behind [`SyncIndexer`].
//!
//! [`RattleTree`] owns one tree in `librattle_kv_indexer.so` and has `RadixTree`'s methods.
//! [`RattleIndexer`] shares one tree between a [`crate::ThreadPoolIndexer`]'s lanes: events
//! take its write lock and matches take its read lock.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::{Mutex, RwLock};

use crate::prelude::*;
use crate::{
    KvIndexerMetrics, KvRouterError, MatchDetails, MatchObserver, ResidentBlockTracker,
    SyncIndexer, WorkerLookupStats, WorkerTask,
};

/// Whether this build links the Rattle KV indexer.
pub const LINKED: bool = true;

mod ffi {
    use std::ffi::c_void;

    // A Rattle slice is two C parameters: its address and its length.
    #[link(name = "rattle_kv_indexer")]
    unsafe extern "C" {
        pub fn rattle_kv_new() -> *mut c_void;
        pub fn rattle_kv_free(index: *mut c_void);
        #[allow(clippy::too_many_arguments)]
        pub fn rattle_kv_store(
            index: *mut c_void,
            worker_id: u64,
            dp_rank: u32,
            has_parent: bool,
            parent: u64,
            externals: *const u64,
            externals_len: usize,
            locals: *const u64,
            locals_len: usize,
        ) -> u32;
        pub fn rattle_kv_remove(
            index: *mut c_void,
            worker_id: u64,
            dp_rank: u32,
            externals: *const u64,
            externals_len: usize,
        ) -> u32;
        pub fn rattle_kv_clear(index: *mut c_void, worker_id: u64, dp_rank: u32);
        pub fn rattle_kv_remove_worker(index: *mut c_void, worker_id: u64);
        pub fn rattle_kv_remove_worker_dp_rank(index: *mut c_void, worker_id: u64, dp_rank: u32);
        pub fn rattle_kv_clear_all_blocks(index: *mut c_void, worker_id: u64);
        #[allow(clippy::too_many_arguments)]
        pub fn rattle_kv_find_matches(
            index: *const c_void,
            sequence: *const u64,
            sequence_len: usize,
            early_exit: bool,
            worker_ids: *mut u64,
            worker_ids_len: usize,
            dp_ranks: *mut u32,
            dp_ranks_len: usize,
            depths: *mut u32,
            depths_len: usize,
            lasts: *mut u64,
            lasts_len: usize,
        ) -> usize;
        pub fn rattle_kv_match_path(
            index: *const c_void,
            sequence: *const u64,
            sequence_len: usize,
            externals: *mut u64,
            externals_len: usize,
        ) -> usize;
        pub fn rattle_kv_rank_len(index: *const c_void, worker_id: u64, dp_rank: u32) -> u64;
        pub fn rattle_kv_rank_count(index: *const c_void) -> usize;
        pub fn rattle_kv_current_size(index: *const c_void) -> usize;
        pub fn rattle_kv_contains(
            index: *const c_void,
            worker_id: u64,
            dp_rank: u32,
            external: u64,
        ) -> bool;
        pub fn rattle_kv_rank_blocks(
            index: *const c_void,
            worker_ids: *mut u64,
            worker_ids_len: usize,
            dp_ranks: *mut u32,
            dp_ranks_len: usize,
            counts: *mut u64,
            counts_len: usize,
        ) -> usize;
        pub fn rattle_kv_dump_take(index: *mut c_void) -> usize;
        pub fn rattle_kv_dump_block_count(index: *const c_void) -> usize;
        #[allow(clippy::too_many_arguments)]
        pub fn rattle_kv_dump_read(
            index: *mut c_void,
            worker_ids: *mut u64,
            worker_ids_len: usize,
            dp_ranks: *mut u32,
            dp_ranks_len: usize,
            has_parents: *mut u8,
            has_parents_len: usize,
            parents: *mut u64,
            parents_len: usize,
            starts: *mut u64,
            starts_len: usize,
            ends: *mut u64,
            ends_len: usize,
            externals: *mut u64,
            externals_len: usize,
            locals: *mut u64,
            locals_len: usize,
        );
    }
}

/// The status of a store that changed nothing.
const DUPLICATE_STORE: u32 = 4;

fn event_error(status: u32) -> Result<(), KvCacheEventError> {
    match status {
        0 | DUPLICATE_STORE => Ok(()),
        1 => Err(KvCacheEventError::ParentBlockNotFound),
        2 => Err(KvCacheEventError::BlockNotFound),
        _ => Err(KvCacheEventError::InvalidBlockSequence),
    }
}

/// One Rattle radix tree. `&self` methods only read it, so they may run concurrently.
pub struct RattleTree {
    index: NonNull<c_void>,
}

// SAFETY: The Rattle tree has no thread affinity: it holds plain owned collections and is
// allocated from the shared object's heap, which is thread-safe. Mutation needs `&mut self`.
unsafe impl Send for RattleTree {}
// SAFETY: Methods that take `&self` only read the tree.
unsafe impl Sync for RattleTree {}

impl Default for RattleTree {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for RattleTree {
    fn drop(&mut self) {
        // SAFETY: `index` came from `rattle_kv_new` and is freed once.
        unsafe { ffi::rattle_kv_free(self.index.as_ptr()) }
    }
}

impl RattleTree {
    pub fn new() -> Self {
        // SAFETY: `rattle_kv_new` has no preconditions and returns a fresh box.
        let index = unsafe { ffi::rattle_kv_new() };
        Self {
            index: NonNull::new(index).expect("rattle_kv_new returned null"),
        }
    }

    fn read(&self) -> *const c_void {
        self.index.as_ptr()
    }

    fn write(&mut self) -> *mut c_void {
        self.index.as_ptr()
    }

    pub fn apply_event(&mut self, event: RouterEvent) -> Result<(), KvCacheEventError> {
        self.apply_event_reporting(event).map(|_| ())
    }

    /// Applies `event`, and returns whether it was a store that changed nothing.
    pub fn apply_event_reporting(&mut self, event: RouterEvent) -> Result<bool, KvCacheEventError> {
        let worker_id = event.worker_id;
        let dp_rank = event.event.dp_rank;
        match event.event.data {
            KvCacheEventData::Stored(store) => {
                let externals: Vec<u64> = store.blocks.iter().map(|b| b.block_hash.0).collect();
                let locals: Vec<u64> = store.blocks.iter().map(|b| b.tokens_hash.0).collect();
                let (has_parent, parent) = match store.parent_hash {
                    Some(hash) => (true, hash.0),
                    None => (false, 0),
                };
                // SAFETY: The slices are live for the call, and the tree is borrowed mutably.
                let status = unsafe {
                    ffi::rattle_kv_store(
                        self.write(),
                        worker_id,
                        dp_rank,
                        has_parent,
                        parent,
                        externals.as_ptr(),
                        externals.len(),
                        locals.as_ptr(),
                        locals.len(),
                    )
                };
                event_error(status).map(|()| status == DUPLICATE_STORE)
            }
            KvCacheEventData::Removed(remove) => {
                let externals: Vec<u64> = remove.block_hashes.iter().map(|h| h.0).collect();
                // SAFETY: As above.
                event_error(unsafe {
                    ffi::rattle_kv_remove(
                        self.write(),
                        worker_id,
                        dp_rank,
                        externals.as_ptr(),
                        externals.len(),
                    )
                })
                .map(|()| false)
            }
            KvCacheEventData::Cleared => {
                // SAFETY: The tree is borrowed mutably.
                unsafe { ffi::rattle_kv_clear(self.write(), worker_id, dp_rank) };
                Ok(false)
            }
        }
    }

    pub fn find_matches(&self, sequence: &[LocalBlockHash], early_exit: bool) -> OverlapScores {
        self.find_match_details(sequence, early_exit).overlap_scores
    }

    /// The external hashes of the blocks a full-length match walks, in order.
    pub fn match_path(&self, sequence: &[LocalBlockHash]) -> Vec<ExternalSequenceBlockHash> {
        // `LocalBlockHash` is a transparent `u64`.
        let query: Vec<u64> = sequence.iter().map(|h| h.0).collect();
        let mut externals = vec![0u64; query.len()];
        // SAFETY: Read-only call with buffers as long as the lengths passed.
        let count = unsafe {
            ffi::rattle_kv_match_path(
                self.read(),
                query.as_ptr(),
                query.len(),
                externals.as_mut_ptr(),
                externals.len(),
            )
        };
        externals.truncate(count.min(query.len()));
        externals
            .into_iter()
            .map(ExternalSequenceBlockHash)
            .collect()
    }

    /// How many blocks `worker` holds, or `None` for a rank the tree doesn't know.
    pub fn rank_len(&self, worker: WorkerWithDpRank) -> Option<usize> {
        // SAFETY: Read-only call.
        let len = unsafe { ffi::rattle_kv_rank_len(self.read(), worker.worker_id, worker.dp_rank) };
        (len != u64::MAX).then_some(len as usize)
    }

    /// [`Self::find_match_details`], and with `retain_kv_transfer_chain` the
    /// matched path as the transfer chain, as `RadixTree` retains it.
    pub fn find_match_details_with_options(
        &self,
        sequence: &[LocalBlockHash],
        early_exit: bool,
        retain_kv_transfer_chain: bool,
    ) -> MatchDetails {
        let mut details = self.find_match_details(sequence, early_exit);
        if retain_kv_transfer_chain {
            details.retain_kv_transfer_candidates(self.match_path(sequence));
        }
        details
    }

    /// [`Self::find_match_details`] without an early exit, reporting to
    /// `observer` as `RadixTree` does: the first block's ranks, then each
    /// matched block with its one-based position.
    pub fn find_match_details_with_observer(
        &self,
        sequence: &[LocalBlockHash],
        retain_kv_transfer_chain: bool,
        observer: &mut dyn MatchObserver,
    ) -> MatchDetails {
        let mut details = self.find_match_details(sequence, false);
        let path = self.match_path(sequence);
        if retain_kv_transfer_chain {
            details.retain_kv_transfer_candidates(path.clone());
        }
        if !path.is_empty() {
            observer.reserve_workers(details.overlap_scores.scores.len());
            for &worker in details.overlap_scores.scores.keys() {
                observer.observe_worker(worker);
            }
        }
        for (offset, hash) in path.into_iter().enumerate() {
            observer.observe_block(offset + 1, hash);
        }
        details
    }

    /// Scores, and the last block that each scored rank matched.
    pub fn find_match_details(
        &self,
        sequence: &[LocalBlockHash],
        early_exit: bool,
    ) -> MatchDetails {
        let mut details = MatchDetails::new();
        if sequence.is_empty() {
            return details;
        }
        let query: Vec<u64> = sequence.iter().map(|h| h.0).collect();
        // SAFETY: Read-only call.
        let mut capacity = unsafe { ffi::rattle_kv_rank_count(self.read()) };
        loop {
            let mut worker_ids = vec![0u64; capacity];
            let mut dp_ranks = vec![0u32; capacity];
            let mut depths = vec![0u32; capacity];
            let mut lasts = vec![0u64; capacity];
            // SAFETY: Every buffer is live and as long as the length passed with it.
            let count = unsafe {
                ffi::rattle_kv_find_matches(
                    self.read(),
                    query.as_ptr(),
                    query.len(),
                    early_exit,
                    worker_ids.as_mut_ptr(),
                    capacity,
                    dp_ranks.as_mut_ptr(),
                    capacity,
                    depths.as_mut_ptr(),
                    capacity,
                    lasts.as_mut_ptr(),
                    capacity,
                )
            };
            if count > capacity {
                capacity = count;
                continue;
            }
            for i in 0..count {
                let worker = WorkerWithDpRank::new(worker_ids[i], dp_ranks[i]);
                details.overlap_scores.scores.insert(worker, depths[i]);
                details
                    .last_matched_hashes
                    .insert(worker, ExternalSequenceBlockHash(lasts[i]));
            }
            return details;
        }
    }

    pub fn remove_worker(&mut self, worker_id: WorkerId) {
        // SAFETY: The tree is borrowed mutably.
        unsafe { ffi::rattle_kv_remove_worker(self.write(), worker_id) }
    }

    pub fn remove_worker_dp_rank(&mut self, worker_id: WorkerId, dp_rank: DpRank) {
        // SAFETY: The tree is borrowed mutably.
        unsafe { ffi::rattle_kv_remove_worker_dp_rank(self.write(), worker_id, dp_rank) }
    }

    pub fn clear_all_blocks(&mut self, worker_id: WorkerId) {
        // SAFETY: The tree is borrowed mutably.
        unsafe { ffi::rattle_kv_clear_all_blocks(self.write(), worker_id) }
    }

    pub fn current_size(&self) -> usize {
        // SAFETY: Read-only call.
        unsafe { ffi::rattle_kv_current_size(self.read()) }
    }

    pub fn contains_worker_block(
        &self,
        worker: WorkerWithDpRank,
        block_hash: ExternalSequenceBlockHash,
    ) -> bool {
        // SAFETY: Read-only call.
        unsafe {
            ffi::rattle_kv_contains(self.read(), worker.worker_id, worker.dp_rank, block_hash.0)
        }
    }

    /// Every registered rank and its block count, ordered by rank.
    pub fn rank_blocks(&self) -> Vec<(WorkerWithDpRank, usize)> {
        // SAFETY: Read-only calls with buffers as long as the lengths passed.
        let mut capacity = unsafe { ffi::rattle_kv_rank_count(self.read()) };
        loop {
            let mut worker_ids = vec![0u64; capacity];
            let mut dp_ranks = vec![0u32; capacity];
            let mut counts = vec![0u64; capacity];
            let count = unsafe {
                ffi::rattle_kv_rank_blocks(
                    self.read(),
                    worker_ids.as_mut_ptr(),
                    capacity,
                    dp_ranks.as_mut_ptr(),
                    capacity,
                    counts.as_mut_ptr(),
                    capacity,
                )
            };
            if count > capacity {
                capacity = count;
                continue;
            }
            return (0..count)
                .map(|i| {
                    (
                        WorkerWithDpRank::new(worker_ids[i], dp_ranks[i]),
                        counts[i] as usize,
                    )
                })
                .collect();
        }
    }

    pub fn get_workers(&self) -> Vec<WorkerId> {
        let mut workers: Vec<WorkerId> = self
            .rank_blocks()
            .into_iter()
            .map(|(worker, _)| worker.worker_id)
            .collect();
        workers.dedup();
        workers
    }

    /// The tree as stored events, parents before children. Takes `&mut self` because the
    /// dump is staged inside the Rattle index.
    pub fn dump_tree_as_events(&mut self) -> Vec<RouterEvent> {
        // SAFETY: The tree is borrowed mutably, and every buffer is as long as its length.
        let event_count = unsafe { ffi::rattle_kv_dump_take(self.write()) };
        let block_count = unsafe { ffi::rattle_kv_dump_block_count(self.read()) };
        let mut worker_ids = vec![0u64; event_count];
        let mut dp_ranks = vec![0u32; event_count];
        let mut has_parents = vec![0u8; event_count];
        let mut parents = vec![0u64; event_count];
        let mut starts = vec![0u64; event_count];
        let mut ends = vec![0u64; event_count];
        let mut externals = vec![0u64; block_count];
        let mut locals = vec![0u64; block_count];
        unsafe {
            ffi::rattle_kv_dump_read(
                self.write(),
                worker_ids.as_mut_ptr(),
                event_count,
                dp_ranks.as_mut_ptr(),
                event_count,
                has_parents.as_mut_ptr(),
                event_count,
                parents.as_mut_ptr(),
                event_count,
                starts.as_mut_ptr(),
                event_count,
                ends.as_mut_ptr(),
                event_count,
                externals.as_mut_ptr(),
                block_count,
                locals.as_mut_ptr(),
                block_count,
            )
        };
        (0..event_count)
            .map(|i| {
                let blocks = (starts[i] as usize..ends[i] as usize)
                    .map(|b| KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(externals[b]),
                        tokens_hash: LocalBlockHash(locals[b]),
                        mm_extra_info: None,
                    })
                    .collect();
                RouterEvent::new(
                    worker_ids[i],
                    KvCacheEvent {
                        event_id: i as u64,
                        data: KvCacheEventData::Stored(KvCacheStoreData {
                            parent_hash: (has_parents[i] != 0)
                                .then_some(ExternalSequenceBlockHash(parents[i])),
                            start_position: None,
                            blocks,
                        }),
                        dp_rank: dp_ranks[i],
                    },
                )
            })
            .collect()
    }
}

/// A [`RattleTree`] that every lane of a [`crate::ThreadPoolIndexer`] shares.
#[derive(Default)]
pub struct RattleIndexer {
    tree: RwLock<RattleTree>,
    lanes: AtomicUsize,
    /// One tracker for the shared tree, which every lane updates under the tree's write lock.
    resident_blocks: Mutex<Option<ResidentBlockTracker>>,
    pub(crate) native_block_ids: crate::native_block_ids::NativeBlockIds,
}

impl RattleIndexer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Scores, and the last block that each scored rank matched.
    pub fn find_match_details(
        &self,
        sequence: &[LocalBlockHash],
        early_exit: bool,
    ) -> MatchDetails {
        self.tree.read().find_match_details(sequence, early_exit)
    }

    /// See [`RattleTree::find_match_details_with_options`].
    pub fn find_match_details_with_options(
        &self,
        sequence: &[LocalBlockHash],
        early_exit: bool,
        retain_kv_transfer_chain: bool,
    ) -> MatchDetails {
        self.tree.read().find_match_details_with_options(
            sequence,
            early_exit,
            retain_kv_transfer_chain,
        )
    }

    /// See [`RattleTree::find_match_details_with_observer`].
    pub fn find_match_details_with_observer(
        &self,
        sequence: &[LocalBlockHash],
        retain_kv_transfer_chain: bool,
        observer: &mut dyn MatchObserver,
    ) -> MatchDetails {
        self.tree.read().find_match_details_with_observer(
            sequence,
            retain_kv_transfer_chain,
            observer,
        )
    }

    /// Applies `event` and counts it, and then sets its rank's resident count.
    fn apply(&self, event: RouterEvent, counters: Option<&crate::PreBoundEventCounters>) -> bool {
        self.native_block_ids.observe(&event);
        let kind = crate::EventKind::of(&event.event.data);
        let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
        let mut tree = self.tree.write();
        let result = tree.apply_event_reporting(event);
        if let Some(tracker) = self.resident_blocks.lock().as_mut() {
            tracker.update(worker, tree.rank_len(worker));
        }
        drop(tree);
        if let Err(error) = &result {
            tracing::warn!("Failed to apply event: {error:?}");
        }
        let applied = result.is_ok();
        if let Some(counters) = counters {
            if result == Ok(true) {
                counters.inc_warning(crate::EventWarningKind::DuplicateStore);
            }
            counters.inc(kind, result.map(|_| ()));
        }
        applied
    }
}

impl SyncIndexer for RattleIndexer {
    fn worker(
        &self,
        event_receiver: flume::Receiver<WorkerTask>,
        metrics: Option<Arc<KvIndexerMetrics>>,
    ) -> anyhow::Result<()> {
        // The tree is shared, so one lane answers for all of it where lanes' answers add up.
        let lane = self.lanes.fetch_add(1, Ordering::Relaxed);
        let counters = metrics.as_ref().map(|m| m.prebind());
        while let Ok(task) = event_receiver.recv() {
            match task {
                WorkerTask::Event(event) => {
                    self.apply(event, counters.as_ref());
                }
                WorkerTask::EventWithAck { event, resp } => {
                    let applied = self.apply(event, counters.as_ref());
                    let _ = resp.send(applied);
                }
                WorkerTask::ApproximateLru(task) => task.complete(Err(KvRouterError::Unsupported(
                    "approximate LRU requires ConcurrentRadixTreeCompressed".to_string(),
                ))),
                #[cfg(feature = "bench")]
                WorkerTask::InstallObservation { resp, .. } => {
                    let _ = resp.send(false);
                }
                #[cfg(feature = "bench")]
                WorkerTask::ObservedEvent { event, .. } => {
                    self.apply(event, counters.as_ref());
                }
                #[cfg(feature = "bench")]
                WorkerTask::SealObservation(resp) => {
                    let _ = resp.send(None);
                }
                #[cfg(feature = "bench")]
                WorkerTask::HarvestObservation(resp) => drop(resp),
                WorkerTask::Anchor { .. } => {
                    tracing::warn!("RattleIndexer does not support anchors");
                }
                WorkerTask::RemoveWorker {
                    worker_id,
                    sweep_tree,
                    resp,
                } => {
                    self.native_block_ids.remove_worker(worker_id);
                    if sweep_tree {
                        self.tree.write().remove_worker(worker_id);
                    }
                    if let Some(tracker) = self.resident_blocks.lock().as_mut() {
                        tracker.remove(|worker| worker.worker_id == worker_id);
                    }
                    let _ = resp.send(());
                }
                WorkerTask::RemoveWorkerDpRank {
                    worker_id,
                    dp_rank,
                    sweep_tree,
                } => {
                    let rank = WorkerWithDpRank::new(worker_id, dp_rank);
                    self.native_block_ids.remove_rank(rank);
                    if sweep_tree {
                        self.tree.write().remove_worker_dp_rank(worker_id, dp_rank);
                    }
                    if let Some(tracker) = self.resident_blocks.lock().as_mut() {
                        tracker.remove(|worker| worker == rank);
                    }
                }
                WorkerTask::DumpEvents(sender) => {
                    let _ = sender.send(Ok(Vec::new()));
                }
                WorkerTask::Stats(sender) => {
                    let counts = if lane == 0 {
                        self.tree.read().rank_blocks()
                    } else {
                        Vec::new()
                    };
                    let _ = sender.send(WorkerLookupStats::from_worker_block_counts(counts));
                }
                WorkerTask::ContainsWorkerBlock {
                    worker,
                    block_hash,
                    resp,
                } => {
                    let resident = self.tree.read().contains_worker_block(worker, block_hash);
                    let _ = resp.send(resident);
                }
                WorkerTask::Flush(sender) => {
                    let _ = sender.send(());
                }
                WorkerTask::TrackResidentBlocks(counts) => {
                    // Every lane gets the same handle; the first one starts the shared tracker
                    // with every rank the tree holds.
                    let tree = self.tree.read();
                    let mut resident_blocks = self.resident_blocks.lock();
                    if resident_blocks.is_none() {
                        *resident_blocks =
                            Some(ResidentBlockTracker::new(counts, tree.rank_blocks()));
                    }
                }
                WorkerTask::Terminate => {
                    // Readers get `None` instead of counts that nothing updates anymore.
                    self.resident_blocks.lock().take();
                    break;
                }
            }
        }
        Ok(())
    }

    fn find_matches(&self, sequence: &[LocalBlockHash], early_exit: bool) -> OverlapScores {
        self.tree.read().find_matches(sequence, early_exit)
    }

    fn dump_events(&self) -> Option<Vec<RouterEvent>> {
        let mut events = self.tree.write().dump_tree_as_events();
        self.native_block_ids.attach_to_dump(&mut events);
        Some(events)
    }
}

#[cfg(test)]
mod tests {
    use rustc_hash::{FxHashMap, FxHashSet};

    use super::*;
    use crate::testing::{
        make_clear_event_with_dp_rank, make_store_event_with_parent, remove_event,
    };

    fn on(worker: WorkerWithDpRank, mut event: RouterEvent) -> RouterEvent {
        event.worker_id = worker.worker_id;
        event.event.dp_rank = worker.dp_rank;
        event
    }

    fn local(doc: &[u64]) -> Vec<LocalBlockHash> {
        doc.iter().copied().map(LocalBlockHash).collect()
    }

    /// Which sequence hashes each rank holds, where a removal also drops every held block
    /// that extends the removed one: a rank's score is how many leading blocks it holds.
    /// `RadixTree` keeps such descendants when they sit below another node (the
    /// `TODO(CORRECTNESS)` in its `apply_removed`), so it isn't the reference here.
    #[derive(Default)]
    struct Model {
        held: FxHashMap<WorkerWithDpRank, FxHashSet<ExternalSequenceBlockHash>>,
    }

    impl Model {
        fn holds(&self, worker: WorkerWithDpRank, hash: ExternalSequenceBlockHash) -> bool {
            self.held
                .get(&worker)
                .is_some_and(|set| set.contains(&hash))
        }

        fn apply(&mut self, event: &RouterEvent, docs: &[Vec<ExternalSequenceBlockHash>]) {
            let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
            match &event.event.data {
                KvCacheEventData::Stored(store) => {
                    let set = self.held.entry(worker).or_default();
                    if store.parent_hash.is_none_or(|parent| set.contains(&parent)) {
                        set.extend(store.blocks.iter().map(|block| block.block_hash));
                    }
                }
                KvCacheEventData::Removed(remove) => {
                    let set = self.held.entry(worker).or_default();
                    for hash in &remove.block_hashes {
                        set.remove(hash);
                        for doc in docs {
                            if let Some(pos) = doc.iter().position(|h| h == hash) {
                                for later in &doc[pos + 1..] {
                                    set.remove(later);
                                }
                            }
                        }
                    }
                }
                KvCacheEventData::Cleared => {
                    self.held.remove(&worker);
                }
            }
        }

        fn scores(&self, doc: &[ExternalSequenceBlockHash]) -> FxHashMap<WorkerWithDpRank, u32> {
            self.held
                .keys()
                .map(|&worker| {
                    let leading = doc.iter().take_while(|&&h| self.holds(worker, h)).count();
                    (worker, leading as u32)
                })
                .filter(|&(_, leading)| leading > 0)
                .collect()
        }
    }

    /// Runs `RadixTree`'s random workload, and checks after every step that the Rattle tree,
    /// and a tree replayed from its dump, score each document as the model does.
    #[test]
    fn matches_the_model_on_random_events() {
        let workers = [
            WorkerWithDpRank::new(1, 0),
            WorkerWithDpRank::new(1, 1),
            WorkerWithDpRank::new(2, 0),
            WorkerWithDpRank::new(3, 0),
        ];
        for seed in 0..16 {
            let mut rng = fastrand::Rng::with_seed(seed);
            let mut docs = vec![(1..=24).collect::<Vec<u64>>()];
            for doc_id in 1..10 {
                let parent = &docs[rng.usize(..docs.len())];
                let mut doc = parent[..rng.usize(1..parent.len())].to_vec();
                doc.extend((0..rng.u64(1..=12)).map(|i| 1000 * doc_id + i));
                docs.push(doc);
            }
            let doc_hashes: Vec<Vec<ExternalSequenceBlockHash>> = docs
                .iter()
                .map(|doc| {
                    compute_seq_hash_for_block(&local(doc))
                        .into_iter()
                        .map(ExternalSequenceBlockHash)
                        .collect()
                })
                .collect();

            let mut model = Model::default();
            let mut tree = RattleTree::new();
            for step in 0..1500 {
                let worker = workers[rng.usize(..workers.len())];
                let doc_id = rng.usize(..docs.len());
                let (doc, hashes) = (&docs[doc_id], &doc_hashes[doc_id]);
                let held: Vec<usize> = (0..doc.len())
                    .filter(|&pos| model.holds(worker, hashes[pos]))
                    .collect();
                let event = match rng.u32(..100) {
                    0..45 => {
                        let starts: Vec<usize> = (0..doc.len())
                            .filter(|&pos| pos == 0 || model.holds(worker, hashes[pos - 1]))
                            .collect();
                        let start = starts[rng.usize(..starts.len())];
                        let end = rng.usize(start + 1..=doc.len());
                        let store =
                            make_store_event_with_parent(0, &doc[..start], &doc[start..end]);
                        on(worker, store)
                    }
                    45..75 if !held.is_empty() => {
                        let pos = held[rng.usize(..held.len())];
                        on(worker, remove_event(0, 0, 0, vec![hashes[pos]]))
                    }
                    75..95 if !held.is_empty() => {
                        let from = held[rng.usize(..held.len())];
                        let run = held.iter().rev().take_while(|&&pos| pos >= from);
                        on(
                            worker,
                            remove_event(0, 0, 0, run.map(|&pos| hashes[pos]).collect()),
                        )
                    }
                    95..98 => make_clear_event_with_dp_rank(worker.worker_id, worker.dp_rank),
                    98 => {
                        tree.remove_worker(worker.worker_id);
                        model.held.retain(|w, _| w.worker_id != worker.worker_id);
                        continue;
                    }
                    99 => {
                        tree.clear_all_blocks(worker.worker_id);
                        model.held.retain(|w, _| w.worker_id != worker.worker_id);
                        continue;
                    }
                    _ => continue,
                };
                model.apply(&event, &doc_hashes);
                let debug_event = format!("{:?}", event.event.data);
                tree.apply_event(event).unwrap_or_else(|error| {
                    panic!("seed {seed} step {step} {debug_event}: {error:?}")
                });

                let mut replayed = RattleTree::new();
                for event in tree.dump_tree_as_events() {
                    replayed.apply_event(event).unwrap();
                }
                let size: usize = model.held.values().map(FxHashSet::len).sum();
                assert_eq!(tree.current_size(), size, "seed {seed} step {step}");
                for (doc, hashes) in docs.iter().zip(&doc_hashes) {
                    let query = local(doc);
                    let details = tree.find_match_details(&query, false);
                    let ours = details.overlap_scores.scores;
                    assert_eq!(
                        model.scores(hashes),
                        ours,
                        "seed {seed} step {step} {doc:?}"
                    );
                    for (worker, &score) in &ours {
                        assert_eq!(
                            details.last_matched_hashes[worker],
                            hashes[score as usize - 1]
                        );
                    }
                    assert_eq!(replayed.find_matches(&query, false).scores, ours);
                }
            }
        }
    }

    #[test]
    fn early_exit_stops_at_a_single_rank() {
        let mut tree = RattleTree::new();
        tree.apply_event(crate::testing::make_store_event(1, &[1, 2, 3]))
            .unwrap();
        let scores = tree.find_matches(&local(&[1, 2, 3]), true).scores;
        assert_eq!(scores.get(&WorkerWithDpRank::new(1, 0)), Some(&1));
        let scores = tree.find_matches(&local(&[1, 2, 3]), false).scores;
        assert_eq!(scores.get(&WorkerWithDpRank::new(1, 0)), Some(&3));
    }
}
