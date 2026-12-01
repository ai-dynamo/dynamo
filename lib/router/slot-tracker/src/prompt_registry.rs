// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crossbeam_utils::sync::ShardedLockReadGuard;
use dynamo_tokens::SequenceHash;
use indexmap::IndexMap;
#[cfg(test)]
use rustc_hash::FxHashSet;
use rustc_hash::{FxBuildHasher, FxHashMap};
use seqlock::SeqLock;
use std::collections::HashMap;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::time::Instant;

use super::PrefillTokenDeltas;
use super::prefill_tracker::PrefillLoadSnapshot;
use super::prompt_membership_trie::PromptMembershipTrie;
use super::sharded_lock::ShardedRwLock;
use super::single::PromptMembershipDelta;
use super::topology::WorkerTopologyChange;
use crate::busy::FullRankCounts;
use dynamo_router_protocol::worker::{WorkerCapacity, WorkerWithDpRank};

/// Ephemeral, request-specific view of worker load.
///
/// Values are materialized for one incoming request at a specific instant and
/// should be passed to worker selection immediately. Do not persist, reuse, or
/// publish this projection as durable worker state.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WorkerLoadProjection {
    pub active_prefill_tokens: usize,
    pub active_decode_blocks: usize,
    pub active_requests: usize,
    /// Request blocks not already shared with active sequences on this worker.
    ///
    /// These blocks may still exist in an inactive cache; this field describes
    /// additional active block footprint, not cache misses.
    pub additional_active_blocks: usize,
}

impl WorkerLoadProjection {
    pub fn potential_decode_blocks(self) -> usize {
        self.active_decode_blocks + self.additional_active_blocks
    }
}

pub type PotentialLoadMaps = (
    FxHashMap<WorkerWithDpRank, usize>,
    FxHashMap<WorkerWithDpRank, usize>,
    Option<FxHashMap<WorkerWithDpRank, usize>>,
);

/// Reusable snapshot of a worker's currently tracked execution state.
///
/// `active_blocks` is the worker's unique active decode load in blocks.
/// `prefill` retains the decay state needed to evaluate active prefill load in
/// tokens at a caller-provided instant. Unlike [`WorkerLoadProjection`], this
/// snapshot contains no incoming-request-specific state.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct WorkerLoadSnapshot {
    pub(super) active_blocks: usize,
    pub(super) membership_epoch: u64,
    pub(super) remaining_bound: Option<usize>,
    pub(super) active_requests: usize,
    /// Requests not yet marked prefill-complete; the rest are decoding.
    pub(super) prefill_requests: usize,
    pub(super) prefill: PrefillLoadSnapshot,
}

impl WorkerLoadSnapshot {
    pub(super) fn active_tokens(&self, decay_now: Instant) -> usize {
        let native = self.prefill.active_tokens_at(decay_now);
        self.remaining_bound
            .map_or(native, |bound| native.min(bound))
    }

    /// This rank's load as a request's projection sees it at `decay_now`.
    fn projection(
        &self,
        decay_now: Instant,
        additional_active_blocks: usize,
    ) -> WorkerLoadProjection {
        WorkerLoadProjection {
            active_prefill_tokens: self.active_tokens(decay_now),
            active_decode_blocks: self.active_blocks,
            active_requests: self.active_requests,
            additional_active_blocks,
        }
    }
}

#[derive(Debug)]
struct WorkerLoadSlot {
    // SeqLock gives the hot projection path a lock-free read of the latest
    // whole-worker snapshot. Writers mark the sequence odd, replace the
    // snapshot, then mark the sequence even. Readers only return after seeing
    // the same even sequence before and after copying the `Copy` payload, so a
    // copy that overlaps a write is retried instead of exposing a mixed
    // snapshot. Writers still serialize with each other, but they do not wait
    // for readers.
    //
    // The upstream crate implements the copy with `read_volatile`, which is
    // technically UB under Rust/LLVM if a writer mutates the same memory at the
    // same time: volatile is not atomic and does not by itself legalize a data
    // race. See https://github.com/Amanieu/seqlock/issues/2#issuecomment-473606523.
    //
    // `WorkerLoadSnapshot` is a small `Copy` value with no references or drop
    // state. The sequence check is what makes the read logically race-free for
    // this slot: a reader either observes a stable whole snapshot or retries.
    // In practice this is the same seqlock/READ_ONCE pattern the crate is
    // designed for, while avoiding the per-worker RwLock read on every request.
    load: SeqLock<WorkerLoadSnapshot>,
    progress: parking_lot::RwLock<Option<super::confirmed_progress::ValidatedSnapshot>>,
}

impl WorkerLoadSlot {
    fn new(load: WorkerLoadSnapshot) -> Self {
        Self {
            load: SeqLock::new(load),
            progress: Default::default(),
        }
    }

    fn snapshot(&self) -> WorkerLoadSnapshot {
        let mut load = self.load.read();
        // Publication can be skipped for this decision if the update is busy.
        if let Some(guard) = self.progress.try_read()
            && let Some(snapshot) = guard.as_ref()
        {
            load.remaining_bound = snapshot.bound(load.membership_epoch);
        }
        load
    }

    fn replace(&self, load: WorkerLoadSnapshot) {
        *self.load.lock_write() = load;
    }
}

#[derive(Debug, Default)]
struct WorkerLoadTable {
    // IndexMap gives us the dense full-worker scan plus point lookup shape that was previously
    // hand-rolled as Vec<WorkerLoadSlot> + FxHashMap<WorkerWithDpRank, usize>.
    entries: IndexMap<WorkerWithDpRank, WorkerLoadSlot, FxBuildHasher>,
    // Each entry's reported capacity, parallel to `entries` by index. Kept out of the load
    // slot so the per-request scan streams the same bytes as before and reads capacity only
    // when a pass judges busy thresholds.
    capacities: Vec<WorkerCapacity>,
    /// Changes whenever a rank is added or removed, or reports another capacity.
    version: u64,
}

impl WorkerLoadTable {
    fn len(&self) -> usize {
        self.entries.len()
    }

    fn get(&self, worker: WorkerWithDpRank) -> Option<WorkerLoadSnapshot> {
        self.entries.get(&worker).map(WorkerLoadSlot::snapshot)
    }

    /// One entry with its position, so a caller can pair it with [`Self::capacity_at`].
    fn get_indexed(&self, worker: WorkerWithDpRank) -> Option<(usize, WorkerLoadSnapshot)> {
        self.entries
            .get_full(&worker)
            .map(|(index, _, slot)| (index, slot.snapshot()))
    }

    fn iter(&self) -> impl Iterator<Item = (WorkerWithDpRank, WorkerLoadSnapshot)> + '_ {
        self.entries
            .iter()
            .map(|(&worker, slot)| (worker, slot.snapshot()))
    }

    /// Every entry with its position, so a caller can pair it with [`Self::capacity_at`].
    fn iter_indexed(
        &self,
    ) -> impl Iterator<Item = (usize, WorkerWithDpRank, WorkerLoadSnapshot)> + '_ {
        self.entries
            .iter()
            .enumerate()
            .map(|(index, (&worker, slot))| (index, worker, slot.snapshot()))
    }

    #[inline]
    fn capacity_at(&self, index: usize) -> WorkerCapacity {
        self.capacities[index]
    }

    fn set_capacity(&mut self, worker: WorkerWithDpRank, capacity: WorkerCapacity) -> bool {
        let Some(index) = self.entries.get_index_of(&worker) else {
            return false;
        };
        if self.capacities[index] != capacity {
            self.capacities[index] = capacity;
            // Full ranks counted before this were judged against the old capacity.
            self.version += 1;
        }
        true
    }

    fn ensure_worker(&mut self, worker: WorkerWithDpRank) {
        let before = self.entries.len();
        self.entries
            .entry(worker)
            .or_insert_with(|| WorkerLoadSlot::new(WorkerLoadSnapshot::default()));
        if self.entries.len() > before {
            self.capacities.push(WorkerCapacity::default());
            self.version += 1;
        }
    }

    fn update(&self, worker: WorkerWithDpRank, load: WorkerLoadSnapshot) -> bool {
        let Some(slot) = self.entries.get(&worker) else {
            return false;
        };
        slot.replace(load);
        true
    }

    fn upsert(&mut self, worker: WorkerWithDpRank, load: WorkerLoadSnapshot) {
        if let Some(slot) = self.entries.get(&worker) {
            slot.replace(load);
        } else {
            self.entries.insert(worker, WorkerLoadSlot::new(load));
            self.capacities.push(WorkerCapacity::default());
            self.version += 1;
        }
    }

    fn remove(&mut self, worker: WorkerWithDpRank) {
        // `swap_remove` moves the last entry into the hole; mirror it so indices stay aligned.
        if let Some((index, _, _)) = self.entries.swap_remove_full(&worker) {
            self.capacities.swap_remove(index);
            self.version += 1;
        }
    }
}

/// Per-rank load at one decay instant, read on demand instead of projected for every rank.
///
/// Holds the load table's read lock, so ranks are not added or removed while it is
/// alive. Each lookup copies that rank's latest load, so load updates from other tasks
/// can land between two lookups.
pub struct WorkerLoadReader<'a> {
    loads: ShardedLockReadGuard<'a, WorkerLoadTable>,
    decay_now: Instant,
}

impl WorkerLoadReader<'_> {
    /// `worker`'s load as a projection without a token sequence sees it, or `None` for a
    /// rank the table does not hold.
    pub fn get(&self, worker: WorkerWithDpRank) -> Option<WorkerLoadProjection> {
        self.loads
            .get(worker)
            .map(|load| load.projection(self.decay_now, 0))
    }
}

#[derive(Default)]
pub(super) struct PromptRegistry {
    // WARNING: prompt membership and worker load are only eventually consistent.
    // Each mutation still starts from one worker-local source of truth: we mutate the chosen
    // `ActiveSequences`, derive an exact `PromptMembershipDelta` plus `WorkerLoadSnapshot`, then
    // publish them separately here. The trie and load map converge to the correct final state
    // after the write finishes, but reads can still observe a mixed membership/load state that
    // never existed atomically and make a suboptimal routing choice.
    membership: PromptMembershipTrie,
    loads: ShardedRwLock<WorkerLoadTable>,
    #[cfg(test)]
    cleanup_attempts: AtomicUsize,
}

impl PromptRegistry {
    pub(super) fn new(workers: impl IntoIterator<Item = WorkerWithDpRank>) -> Self {
        let registry = Self::default();
        let mut loads = registry.loads.write();
        for worker in workers {
            loads.ensure_worker(worker);
        }
        drop(loads);
        registry
    }

    pub(super) fn booked_membership(&self, worker: WorkerWithDpRank) -> Option<(u64, usize)> {
        let table = self.loads.read();
        let load = table.entries.get(&worker)?.load.read();
        Some((load.membership_epoch, load.active_requests))
    }

    pub(super) fn record_progress(
        &self,
        worker: WorkerWithDpRank,
        snapshot: super::confirmed_progress::ValidatedSnapshot,
    ) {
        let table = self.loads.read();
        if let Some(slot) = table.entries.get(&worker) {
            *slot.progress.write() = Some(snapshot);
        }
    }

    pub(super) fn replace_worker_load_state(
        &self,
        worker: WorkerWithDpRank,
        load: WorkerLoadSnapshot,
    ) {
        self.upsert_worker_load(worker, load);
    }

    pub(super) fn apply_membership_delta_and_load(
        &self,
        worker: WorkerWithDpRank,
        delta: PromptMembershipDelta,
        load: WorkerLoadSnapshot,
    ) {
        self.apply_membership_delta_and_load_without_cleanup(worker, delta, load);
        self.maybe_cleanup();
    }

    /// Apply one per-worker sequence mutation in lifecycle order.
    ///
    /// `delta` generation and application must remain serialized by the worker
    /// slot's `sequences.write()` lock. Removals must be applied before stores
    /// because expiry is evaluated before the new request is acquired, and both
    /// path boundaries describe that exact intermediate state.
    pub(super) fn apply_membership_delta_and_load_without_cleanup(
        &self,
        worker: WorkerWithDpRank,
        delta: PromptMembershipDelta,
        load: WorkerLoadSnapshot,
    ) {
        for remove in delta.removes {
            self.membership
                .remove_path(worker, &remove.path, remove.remove_from);
        }
        for store in delta.stores {
            self.membership
                .store_path(worker, &store.path, store.new_suffix_start);
        }
        self.upsert_worker_load(worker, load);
    }

    fn upsert_worker_load(&self, worker: WorkerWithDpRank, load: WorkerLoadSnapshot) {
        if self.loads.read().update(worker, load) {
            return;
        }
        self.loads.write().upsert(worker, load);
    }

    pub(super) fn maybe_cleanup(&self) {
        #[cfg(test)]
        self.cleanup_attempts.fetch_add(1, Ordering::Relaxed);
        self.membership.maybe_cleanup();
    }

    #[cfg(test)]
    pub(super) fn cleanup_attempts(&self) -> usize {
        self.cleanup_attempts.load(Ordering::Relaxed)
    }

    /// Record the capacity a registered rank reports. Returns `false` for an unknown rank.
    pub(super) fn set_worker_capacity(
        &self,
        worker: WorkerWithDpRank,
        capacity: WorkerCapacity,
    ) -> bool {
        self.loads.write().set_capacity(worker, capacity)
    }

    pub(super) fn apply_topology_change_without_cleanup(&self, change: &WorkerTopologyChange) {
        for removed in &change.removed {
            self.membership.remove_worker(removed.worker);
            self.loads.write().remove(removed.worker);
        }

        for &worker in &change.added {
            self.loads.write().ensure_worker(worker);
        }
    }

    fn project_loads_from_membership<const INCLUDE_ACTIVE_REQUESTS: bool>(
        &self,
        query_len: usize,
        matched_depth: &FxHashMap<WorkerWithDpRank, usize>,
        prefill_token_deltas: &PrefillTokenDeltas,
        decay_now: Instant,
    ) -> PotentialLoadMaps {
        let loads = self.loads.read();
        let mut potential_blocks = FxHashMap::with_capacity_and_hasher(loads.len(), FxBuildHasher);
        let mut potential_tokens = FxHashMap::with_capacity_and_hasher(loads.len(), FxBuildHasher);
        let mut active_requests = INCLUDE_ACTIVE_REQUESTS
            .then(|| FxHashMap::with_capacity_and_hasher(loads.len(), FxBuildHasher));

        for (worker, load) in loads.iter() {
            let overlap_depth = matched_depth.get(&worker).copied().unwrap_or(0);
            let new_blocks = query_len.saturating_sub(overlap_depth);
            let active_tokens = load.active_tokens(decay_now);
            let added_tokens = prefill_token_deltas.tokens_for(worker);

            potential_blocks.insert(worker, load.active_blocks + new_blocks);
            potential_tokens.insert(worker, active_tokens + added_tokens);
            if let Some(active_requests) = active_requests.as_mut() {
                active_requests.insert(worker, load.active_requests);
            }
        }

        (potential_blocks, potential_tokens, active_requests)
    }

    pub(super) fn potential_blocks_and_tokens<const INCLUDE_ACTIVE_REQUESTS: bool>(
        &self,
        token_sequence: Option<&[SequenceHash]>,
        prefill_token_deltas: &PrefillTokenDeltas,
        decay_now: Instant,
    ) -> PotentialLoadMaps {
        let query_len = token_sequence.map_or(0, |query| query.len());
        let matched_depth = self.membership.compute_overlap_depths(token_sequence);
        self.project_loads_from_membership::<INCLUDE_ACTIVE_REQUESTS>(
            query_len,
            &matched_depth,
            prefill_token_deltas,
            decay_now,
        )
    }

    /// The `additional_active_blocks` a projection of `token_sequence` gives `worker`,
    /// computed for that rank alone.
    pub(super) fn additional_active_blocks(
        &self,
        token_sequence: &[SequenceHash],
        worker: WorkerWithDpRank,
    ) -> usize {
        token_sequence
            .len()
            .saturating_sub(self.membership.overlap_depth_for(token_sequence, worker))
    }

    /// Project every registered rank's load for one request into `projections`. With
    /// `full_ranks`, the same pass also judges each rank's projection against the busy
    /// thresholds it carries and counts the ranks without room per worker. Returns the
    /// load table's version, which changes whenever a rank is added or removed, or reports
    /// another capacity.
    pub fn project_worker_loads_into(
        &self,
        token_sequence: Option<&[SequenceHash]>,
        decay_now: Instant,
        projections: &mut FxHashMap<WorkerWithDpRank, WorkerLoadProjection>,
        full_ranks: Option<&mut FullRankCounts>,
    ) -> u64 {
        let query_len = token_sequence.map_or(0, |query| query.len());
        let matched_depth = self.membership.compute_overlap_depths(token_sequence);
        let loads = self.loads.read();
        let version = loads.version;
        let project = |worker: WorkerWithDpRank, load: WorkerLoadSnapshot| {
            let overlap_depth = matched_depth.get(&worker).copied().unwrap_or(0);
            load.projection(decay_now, query_len.saturating_sub(overlap_depth))
        };

        // A reused map usually still holds the previous request's projection over the same
        // workers. Overwriting values in place avoids re-inserting every worker; any key-set
        // mismatch falls back to a rebuild. Equal lengths plus every worker found means the
        // key sets are equal because worker keys are unique.
        let Some(full_ranks) = full_ranks else {
            if projections.len() == loads.len()
                && loads.iter().all(|(worker, load)| {
                    projections
                        .get_mut(&worker)
                        .map(|projection| *projection = project(worker, load))
                        .is_some()
                })
            {
                return version;
            }

            projections.clear();
            projections.reserve(loads.len());
            projections.extend(
                loads
                    .iter()
                    .map(|(worker, load)| (worker, project(worker, load))),
            );
            return version;
        };

        // The same two shapes, judging each rank as its projection is written.
        if projections.len() == loads.len() {
            let refreshed = loads.iter_indexed().all(|(index, worker, load)| {
                projections
                    .get_mut(&worker)
                    .map(|projection| {
                        *projection = project(worker, load);
                        full_ranks.record(worker, loads.capacity_at(index), projection);
                    })
                    .is_some()
            });
            if refreshed {
                return version;
            }
            // The in-place pass counted a prefix before the key sets diverged.
            full_ranks.clear();
        }

        projections.clear();
        projections.reserve(loads.len());
        projections.extend(loads.iter_indexed().map(|(index, worker, load)| {
            let projection = project(worker, load);
            full_ranks.record(worker, loads.capacity_at(index), &projection);
            (worker, projection)
        }));
        version
    }

    /// Overwrite each of `workers`' entries in `projections` with its entry in
    /// [`Self::project_worker_loads_into`], and judge it again in the `full_ranks` that pass
    /// counted. `version` is what that pass returned: false, with nothing overwritten, when
    /// a rank was added or removed since, or reported another capacity.
    pub(super) fn reproject_worker_loads(
        &self,
        token_sequence: Option<&[SequenceHash]>,
        decay_now: Instant,
        workers: &[WorkerWithDpRank],
        version: u64,
        projections: &mut FxHashMap<WorkerWithDpRank, WorkerLoadProjection>,
        mut full_ranks: Option<&mut FullRankCounts>,
    ) -> bool {
        // Each edge on the query's path is matched once for every worker.
        let additional_active_blocks: Vec<usize> = match token_sequence {
            Some(query) => {
                let path = self.membership.overlap_path(query);
                workers
                    .iter()
                    .map(|&worker| query.len().saturating_sub(path.depth_for(worker)))
                    .collect()
            }
            None => vec![0; workers.len()],
        };
        let loads = self.loads.read();
        if loads.version != version {
            return false;
        }
        // NOTE(perf): read every rank before writing any. A slot read ends in a memory
        // barrier, and `projections` was filled on another thread, so written in the same
        // loop each cache miss on it would wait for the one before.
        // Capacity is read only for a pass that judges busy thresholds, as in the full pass.
        let is_judged = full_ranks.is_some();
        let reread: Vec<Option<(WorkerLoadProjection, WorkerCapacity)>> = workers
            .iter()
            .zip(additional_active_blocks)
            .map(|(&worker, additional_active_blocks)| {
                let (index, load) = loads.get_indexed(worker)?;
                let capacity = if is_judged {
                    loads.capacity_at(index)
                } else {
                    WorkerCapacity::default()
                };
                Some((
                    load.projection(decay_now, additional_active_blocks),
                    capacity,
                ))
            })
            .collect();
        drop(loads);
        for (&worker, reread) in workers.iter().zip(reread) {
            // The ranks are those of the pass, so one it did not project is not registered.
            if let (Some((reread, capacity)), Some(projection)) =
                (reread, projections.get_mut(&worker))
            {
                if let Some(full_ranks) = full_ranks.as_deref_mut() {
                    full_ranks.rejudge(worker, capacity, projection, &reread);
                }
                *projection = reread;
            }
        }
        true
    }

    pub(super) fn record_full_worker_ranks_at(
        &self,
        decay_now: Instant,
        full_ranks: &mut FullRankCounts,
    ) {
        full_ranks.clear();
        let loads = self.loads.read();
        for (index, worker, load) in loads.iter_indexed() {
            full_ranks.record(
                worker,
                loads.capacity_at(index),
                &load.projection(decay_now, 0),
            );
        }
    }

    /// Read ranks' loads one at a time at `decay_now` under one read guard.
    pub fn worker_load_reader(&self, decay_now: Instant) -> WorkerLoadReader<'_> {
        WorkerLoadReader {
            loads: self.loads.read(),
            decay_now,
        }
    }

    pub(super) fn active_blocks(&self) -> HashMap<WorkerWithDpRank, usize> {
        self.loads
            .read()
            .iter()
            .map(|(worker, load)| (worker, load.active_blocks))
            .collect()
    }

    pub(super) fn active_request_counts(&self) -> HashMap<WorkerWithDpRank, usize> {
        self.loads
            .read()
            .iter()
            .map(|(worker, load)| (worker, load.active_requests))
            .collect()
    }

    pub(super) fn active_tokens(&self, decay_now: Instant) -> HashMap<WorkerWithDpRank, usize> {
        self.loads
            .read()
            .iter()
            .map(|(worker, load)| (worker, load.active_tokens(decay_now)))
            .collect()
    }

    #[cfg(any(test, feature = "testing"))]
    pub(super) fn any_worker_matches_active_tokens(
        &self,
        decay_now: Instant,
        mut predicate: impl FnMut(WorkerWithDpRank, usize) -> bool,
    ) -> bool {
        self.loads
            .read()
            .iter()
            .any(|(worker, load)| predicate(worker, load.active_tokens(decay_now)))
    }

    #[cfg(test)]
    pub(super) fn assert_consistent_with_workers(
        &self,
        expected_loads: &FxHashMap<WorkerWithDpRank, WorkerLoadSnapshot>,
        expected_blocks: &FxHashMap<WorkerWithDpRank, FxHashSet<SequenceHash>>,
    ) {
        let actual_loads: FxHashMap<_, _> = self.loads.read().iter().collect();
        let actual_blocks = self.membership.worker_hashes();
        assert_eq!(
            actual_loads, *expected_loads,
            "prompt registry worker loads drifted from per-worker state",
        );
        assert_eq!(
            actual_blocks, *expected_blocks,
            "prompt registry prompt membership drifted from per-worker state",
        );
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn is_block_index_empty(&self) -> bool {
        self.membership.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use rustc_hash::{FxHashMap, FxHashSet};

    use super::*;
    use crate::prefill_tracker::AnchoredPrefillSnapshot;
    use crate::single::{PromptMembershipRemove, PromptMembershipStore};
    use crate::topology::RemovedWorkerState;
    use dynamo_router_protocol::worker::WorkerWithDpRank;

    fn worker(worker_id: u64, dp_rank: u32) -> WorkerWithDpRank {
        WorkerWithDpRank::new(worker_id, dp_rank)
    }

    fn store(path: &[SequenceHash], new_suffix_start: usize) -> PromptMembershipDelta {
        PromptMembershipDelta {
            stores: vec![PromptMembershipStore {
                path: path.to_vec(),
                new_suffix_start,
            }],
            removes: Vec::new(),
        }
    }

    #[test]
    fn worker_load_read_does_not_wait_for_progress_publication() {
        let slot = std::sync::Arc::new(WorkerLoadSlot::new(worker_load_snapshot(3)));
        let (done, read) = std::sync::mpsc::channel();
        let publishing = slot.progress.write();
        let reader = std::sync::Arc::clone(&slot);
        let handle = std::thread::spawn(move || {
            let _ = done.send(reader.snapshot());
        });
        let result = read.recv_timeout(std::time::Duration::from_secs(2));
        drop(publishing);
        handle.join().unwrap();
        let load = result.expect("worker load waited for progress publication");
        assert_eq!(load.active_blocks, 3);
        assert_eq!(load.remaining_bound, None);
    }

    fn worker_load_snapshot(active_blocks: usize) -> WorkerLoadSnapshot {
        WorkerLoadSnapshot {
            membership_epoch: 0,
            remaining_bound: None,
            active_blocks,
            active_requests: 0,
            prefill_requests: 0,
            prefill: PrefillLoadSnapshot::default(),
        }
    }

    fn anchored_load_snapshot(
        active_blocks: usize,
        prefill_full_tokens_sum: usize,
        anchored_tokens: usize,
        expected_prefill_duration: Option<Duration>,
        anchored_since: Instant,
    ) -> WorkerLoadSnapshot {
        WorkerLoadSnapshot {
            membership_epoch: 0,
            remaining_bound: None,
            active_blocks,
            active_requests: 0,
            prefill_requests: 0,
            prefill: PrefillLoadSnapshot {
                prefill_full_tokens_sum,
                anchored_prefill: Some(AnchoredPrefillSnapshot {
                    initial_effective_prefill_tokens: anchored_tokens,
                    expected_prefill_duration,
                    anchored_since,
                }),
                all_prefills_modeled: expected_prefill_duration.is_some(),
            },
        }
    }

    fn hash_set(hashes: &[SequenceHash]) -> FxHashSet<SequenceHash> {
        hashes.iter().copied().collect()
    }

    fn naive_potential_loads(
        expected_loads: &FxHashMap<WorkerWithDpRank, WorkerLoadSnapshot>,
        expected_blocks: &FxHashMap<WorkerWithDpRank, FxHashSet<SequenceHash>>,
        token_sequence: Option<&[SequenceHash]>,
        prefill_token_deltas: &PrefillTokenDeltas,
        decay_now: Instant,
    ) -> (
        FxHashMap<WorkerWithDpRank, usize>,
        FxHashMap<WorkerWithDpRank, usize>,
    ) {
        let mut potential_blocks =
            FxHashMap::with_capacity_and_hasher(expected_loads.len(), FxBuildHasher);
        let mut potential_tokens =
            FxHashMap::with_capacity_and_hasher(expected_loads.len(), FxBuildHasher);

        for (&worker, load) in expected_loads {
            let overlap_depth = token_sequence.map_or(0, |query| {
                let worker_blocks = expected_blocks
                    .get(&worker)
                    .expect("worker must have a prompt membership entry");
                query
                    .iter()
                    .position(|hash| !worker_blocks.contains(hash))
                    .unwrap_or(query.len())
            });
            let new_blocks =
                token_sequence.map_or(0, |query| query.len().saturating_sub(overlap_depth));
            let added_tokens = prefill_token_deltas.tokens_for(worker);

            potential_blocks.insert(worker, load.active_blocks + new_blocks);
            potential_tokens.insert(worker, load.active_tokens(decay_now) + added_tokens);
        }

        (potential_blocks, potential_tokens)
    }

    #[test]
    fn removed_hash_can_be_restored_by_later_store() {
        let worker = worker(1, 0);
        let registry = PromptRegistry::new([worker]);
        let mut expected_loads = FxHashMap::default();
        let mut expected_blocks = FxHashMap::default();

        registry.apply_membership_delta_and_load(worker, store(&[42], 0), worker_load_snapshot(1));
        let load = worker_load_snapshot(1);
        registry.apply_membership_delta_and_load(
            worker,
            PromptMembershipDelta {
                removes: vec![PromptMembershipRemove {
                    path: vec![42],
                    remove_from: 0,
                }],
                ..Default::default()
            },
            load,
        );
        registry.apply_membership_delta_and_load(worker, store(&[42], 0), load);
        expected_loads.insert(worker, load);
        expected_blocks.insert(worker, hash_set(&[42]));

        registry.assert_consistent_with_workers(&expected_loads, &expected_blocks);
    }

    #[test]
    fn staggered_prefix_overlap_matches_naive_projection() {
        let worker_a = worker(1, 0);
        let worker_b = worker(2, 0);
        let worker_c = worker(3, 0);
        let registry = PromptRegistry::new([worker_a, worker_b, worker_c]);
        let decay_now = Instant::now();
        let full_prompt: Vec<SequenceHash> = (1_u64..=96).collect();
        let mut expected_loads = FxHashMap::default();
        let mut expected_blocks = FxHashMap::default();

        for (worker, prompt_len) in [(worker_a, 96usize), (worker_b, 64), (worker_c, 33)] {
            let blocks = full_prompt[..prompt_len].to_vec();
            let load = worker_load_snapshot(prompt_len);
            registry.apply_membership_delta_and_load(worker, store(&blocks, 0), load);
            expected_loads.insert(worker, load);
            expected_blocks.insert(worker, blocks.into_iter().collect());
        }

        registry.assert_consistent_with_workers(&expected_loads, &expected_blocks);

        let expected = naive_potential_loads(
            &expected_loads,
            &expected_blocks,
            Some(&full_prompt),
            &PrefillTokenDeltas::none(),
            decay_now,
        );
        let actual = registry.potential_blocks_and_tokens::<false>(
            Some(&full_prompt),
            &PrefillTokenDeltas::none(),
            decay_now,
        );

        assert_eq!(actual.0, expected.0);
        assert_eq!(actual.1, expected.1);
    }

    #[test]
    fn load_only_update_preserves_prompt_membership_and_active_token_projection() {
        let worker = worker(1, 0);
        let registry = PromptRegistry::new([worker]);
        let now = Instant::now();
        let anchored_since = now.checked_sub(Duration::from_secs(3)).unwrap_or(now);
        let mut expected_loads = FxHashMap::default();
        let mut expected_blocks = FxHashMap::default();

        registry.apply_membership_delta_and_load(
            worker,
            store(&[1, 2, 3], 0),
            worker_load_snapshot(3),
        );
        expected_blocks.insert(worker, hash_set(&[1, 2, 3]));

        let updated_load =
            anchored_load_snapshot(5, 12, 10, Some(Duration::from_secs(10)), anchored_since);
        registry.replace_worker_load_state(worker, updated_load);
        expected_loads.insert(worker, updated_load);

        registry.assert_consistent_with_workers(&expected_loads, &expected_blocks);
        assert_eq!(registry.active_tokens(now).get(&worker).copied(), Some(9));
        let mut projections = FxHashMap::default();
        registry.project_worker_loads_into(None, now, &mut projections, None);
        assert_eq!(
            registry.worker_load_reader(now).get(worker),
            projections.get(&worker).copied()
        );
        assert_eq!(
            registry
                .worker_load_reader(now)
                .get(WorkerWithDpRank::new(2, 0)),
            None
        );

        let actual = registry.potential_blocks_and_tokens::<false>(
            Some(&[1, 2, 3]),
            &PrefillTokenDeltas::none(),
            now,
        );
        assert_eq!(actual.0.get(&worker).copied(), Some(5));
        assert_eq!(actual.1.get(&worker).copied(), Some(9));
    }

    #[test]
    fn removing_worker_clears_prompt_membership_and_load_state() {
        let worker_a = worker(1, 0);
        let worker_b = worker(2, 0);
        let registry = PromptRegistry::new([worker_a, worker_b]);
        let mut expected_loads = FxHashMap::default();
        let mut expected_blocks = FxHashMap::default();

        let load_a = worker_load_snapshot(3);
        let load_b = worker_load_snapshot(2);
        registry.apply_membership_delta_and_load(worker_a, store(&[1, 2, 3], 0), load_a);
        registry.apply_membership_delta_and_load(worker_b, store(&[1, 2], 0), load_b);
        expected_loads.insert(worker_a, load_a);
        expected_loads.insert(worker_b, load_b);
        expected_blocks.insert(worker_a, hash_set(&[1, 2, 3]));
        expected_blocks.insert(worker_b, hash_set(&[1, 2]));

        registry.apply_topology_change_without_cleanup(&WorkerTopologyChange {
            added: Vec::new(),
            removed: vec![RemovedWorkerState { worker: worker_a }],
        });
        expected_loads.remove(&worker_a);
        expected_blocks.remove(&worker_a);

        registry.assert_consistent_with_workers(&expected_loads, &expected_blocks);
        assert!(!registry.active_blocks().contains_key(&worker_a));

        let actual = registry.potential_blocks_and_tokens::<false>(
            Some(&[1, 2, 3]),
            &PrefillTokenDeltas::none(),
            Instant::now(),
        );
        assert_eq!(actual.0.get(&worker_b).copied(), Some(3));
    }

    #[test]
    fn reused_projection_map_tracks_load_and_worker_set_changes() {
        let worker_a = worker(1, 0);
        let worker_b = worker(2, 0);
        let worker_c = worker(3, 0);
        let registry = PromptRegistry::new([worker_a, worker_b]);
        let decay_now = Instant::now();
        let query = [1, 2, 3];
        registry.apply_membership_delta_and_load(
            worker_a,
            store(&[1, 2], 0),
            worker_load_snapshot(2),
        );
        registry.apply_membership_delta_and_load(worker_b, store(&[1], 0), worker_load_snapshot(1));

        let fresh_projection = || {
            let mut projections = FxHashMap::default();
            registry.project_worker_loads_into(Some(&query), decay_now, &mut projections, None);
            projections
        };
        let mut reused = FxHashMap::default();
        registry.project_worker_loads_into(Some(&query), decay_now, &mut reused, None);
        assert_eq!(reused, fresh_projection());

        // Same worker set: values are refreshed in place.
        registry.replace_worker_load_state(worker_b, worker_load_snapshot(7));
        registry.project_worker_loads_into(Some(&query), decay_now, &mut reused, None);
        assert_eq!(reused[&worker_b].active_decode_blocks, 7);
        assert_eq!(reused, fresh_projection());

        // Same size but a different worker set: the stale worker must not survive.
        registry.apply_topology_change_without_cleanup(&WorkerTopologyChange {
            added: vec![worker_c],
            removed: vec![RemovedWorkerState { worker: worker_a }],
        });
        registry.project_worker_loads_into(Some(&query), decay_now, &mut reused, None);
        assert!(!reused.contains_key(&worker_a));
        assert_eq!(reused, fresh_projection());
    }

    #[test]
    fn projection_pass_counts_full_ranks_against_each_ranks_capacity() {
        use crate::busy::BusyThresholds;

        let worker_a = worker(1, 0);
        let worker_b = worker(2, 0);
        let worker_c = worker(3, 0);
        let registry = PromptRegistry::new([worker_a, worker_b]);
        let decay_now = Instant::now();
        let limits = BusyThresholds {
            decode_busy_threshold_frac: Some(0.5),
            ..Default::default()
        };
        // Both ranks hold 7 blocks; only worker 1 reports the 8-block capacity that makes
        // 7 blocks "full". An unknown rank cannot be given a capacity.
        let capacity = WorkerCapacity::new(Some(100), Some(8));
        assert!(registry.set_worker_capacity(worker_a, capacity));
        assert!(!registry.set_worker_capacity(worker_c, capacity));
        registry.replace_worker_load_state(worker_a, worker_load_snapshot(7));
        registry.replace_worker_load_state(worker_b, worker_load_snapshot(7));

        let mut projections = FxHashMap::default();
        let mut full_ranks = FullRankCounts::default();
        full_ranks.reset(limits);
        registry.project_worker_loads_into(
            None,
            decay_now,
            &mut projections,
            Some(&mut full_ranks),
        );
        assert!(full_ranks.worker_is_full(1, 1));
        assert!(
            !full_ranks.worker_is_full(2, 1),
            "unreported capacity is never full"
        );
        assert_eq!(projections[&worker_a].active_decode_blocks, 7);
        let mut count_only = FullRankCounts::default();
        count_only.reset(limits);
        registry.record_full_worker_ranks_at(decay_now, &mut count_only);
        for worker_id in [1, 2, 3] {
            for dp_size in [1, 2] {
                assert_eq!(
                    count_only.worker_is_full(worker_id, dp_size),
                    full_ranks.worker_is_full(worker_id, dp_size),
                );
            }
        }

        // Worker 1 leaves and worker 3 arrives with the same capacity and load. The in-place
        // pass counts a prefix before it notices the key sets diverged; the rebuild must count
        // every rank exactly once.
        registry.apply_topology_change_without_cleanup(&WorkerTopologyChange {
            added: vec![worker_c],
            removed: vec![RemovedWorkerState { worker: worker_a }],
        });
        assert!(registry.set_worker_capacity(worker_c, capacity));
        registry.replace_worker_load_state(worker_c, worker_load_snapshot(7));
        full_ranks.reset(limits);
        registry.project_worker_loads_into(
            None,
            decay_now,
            &mut projections,
            Some(&mut full_ranks),
        );
        assert!(
            !full_ranks.worker_is_full(1, 1),
            "a removed worker leaves no count"
        );
        assert!(full_ranks.worker_is_full(3, 1));
        assert!(!full_ranks.worker_is_full(3, 2), "one rank is counted once");
        assert_eq!(projections.len(), 2);
        registry.record_full_worker_ranks_at(decay_now, &mut count_only);
        for worker_id in [1, 2, 3] {
            for dp_size in [1, 2] {
                assert_eq!(
                    count_only.worker_is_full(worker_id, dp_size),
                    full_ranks.worker_is_full(worker_id, dp_size),
                );
            }
        }
    }

    #[test]
    fn reprojection_judges_the_ranks_it_rereads_again() {
        use crate::busy::BusyThresholds;

        let worker_a = worker(1, 0);
        let worker_b = worker(1, 1);
        let registry = PromptRegistry::new([worker_a, worker_b]);
        let decay_now = Instant::now();
        // A rank past 4 of its 8 blocks is full.
        let capacity = WorkerCapacity::new(Some(100), Some(8));
        assert!(registry.set_worker_capacity(worker_a, capacity));
        assert!(registry.set_worker_capacity(worker_b, capacity));
        registry.replace_worker_load_state(worker_a, worker_load_snapshot(7));

        let mut projections = FxHashMap::default();
        let mut full_ranks = FullRankCounts::default();
        full_ranks.reset(BusyThresholds {
            decode_busy_threshold_frac: Some(0.5),
            ..Default::default()
        });
        let version = registry.project_worker_loads_into(
            None,
            decay_now,
            &mut projections,
            Some(&mut full_ranks),
        );
        assert!(!full_ranks.worker_is_full(1, 2));
        let mut reproject = |workers: &[WorkerWithDpRank], full_ranks: &mut FullRankCounts| {
            registry.reproject_worker_loads(
                None,
                decay_now,
                workers,
                version,
                &mut projections,
                Some(full_ranks),
            )
        };

        // A rank re-read on the same side of its limit is not counted again.
        assert!(reproject(&[worker_a, worker_b], &mut full_ranks));
        assert!(!full_ranks.worker_is_full(1, 2));

        // The other rank fills: re-reading it alone makes the worker full.
        registry.replace_worker_load_state(worker_b, worker_load_snapshot(7));
        assert!(reproject(&[worker_b], &mut full_ranks));
        assert!(full_ranks.worker_is_full(1, 2));

        // Both drain: a worker without a full rank leaves no count behind.
        registry.replace_worker_load_state(worker_a, worker_load_snapshot(0));
        registry.replace_worker_load_state(worker_b, worker_load_snapshot(0));
        assert!(reproject(&[worker_a, worker_b], &mut full_ranks));
        assert!(full_ranks.is_empty());

        // The counts were judged against the capacity the rank reported then.
        assert!(registry.set_worker_capacity(worker_a, capacity));
        assert!(reproject(&[worker_a], &mut full_ranks));
        assert!(registry.set_worker_capacity(worker_a, WorkerCapacity::new(Some(100), Some(16))));
        assert!(!reproject(&[worker_a], &mut full_ranks));
    }

    #[test]
    fn dp_ranks_with_same_worker_id_remain_isolated() {
        let worker_a = worker(1, 0);
        let worker_b = worker(1, 1);
        let registry = PromptRegistry::new([worker_a, worker_b]);
        let decay_now = Instant::now();
        let mut expected_loads = FxHashMap::default();
        let mut expected_blocks = FxHashMap::default();

        let load_a = worker_load_snapshot(3);
        let load_b = worker_load_snapshot(1);
        registry.apply_membership_delta_and_load(worker_a, store(&[1, 2, 3], 0), load_a);
        registry.apply_membership_delta_and_load(worker_b, store(&[1], 0), load_b);
        expected_loads.insert(worker_a, load_a);
        expected_loads.insert(worker_b, load_b);
        expected_blocks.insert(worker_a, hash_set(&[1, 2, 3]));
        expected_blocks.insert(worker_b, hash_set(&[1]));

        registry.assert_consistent_with_workers(&expected_loads, &expected_blocks);

        let expected = naive_potential_loads(
            &expected_loads,
            &expected_blocks,
            Some(&[1, 2, 3]),
            &PrefillTokenDeltas::none(),
            decay_now,
        );
        let actual = registry.potential_blocks_and_tokens::<false>(
            Some(&[1, 2, 3]),
            &PrefillTokenDeltas::none(),
            decay_now,
        );

        assert_eq!(actual.0, expected.0);
        assert_eq!(actual.1, expected.1);
    }
}
