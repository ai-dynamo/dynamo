// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prompt membership held in a Rattle KV tree (`lib/router/rattle/kv_indexer`), with the
//! methods of [`PromptMembershipTrie`](super::prompt_membership_trie::PromptMembershipTrie).
//!
//! Each rank's active prompts are stored as blocks whose external and local hashes are both
//! the block's sequence hash, so a match's depth for a rank is the trie's overlap depth. One
//! lock guards the tree: stores and removals take it for writing, matches for reading.

use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr::NonNull;

use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_tokens::SequenceHash;
use parking_lot::RwLock;
use rustc_hash::FxHashMap;
#[cfg(test)]
use rustc_hash::FxHashSet;

mod ffi {
    use std::ffi::c_void;

    // A Rattle slice is two C parameters: its address and its length.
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
        pub fn rattle_kv_remove_worker_dp_rank(index: *mut c_void, worker_id: u64, dp_rank: u32);
        pub fn rattle_kv_matcher_new() -> *mut c_void;
        pub fn rattle_kv_matcher_free(matcher: *mut c_void);
        pub fn rattle_kv_matcher_clear(matcher: *mut c_void);
        pub fn rattle_kv_matcher_find(
            index: *const c_void,
            matcher: *mut c_void,
            sequence: *const u64,
            sequence_len: usize,
            early_exit: bool,
        );
        #[allow(clippy::too_many_arguments)]
        pub fn rattle_kv_matcher_read(
            matcher: *const c_void,
            worker_ids: *mut u64,
            worker_ids_len: usize,
            dp_ranks: *mut u32,
            dp_ranks_len: usize,
            depths: *mut u32,
            depths_len: usize,
            lasts: *mut u64,
            lasts_len: usize,
        ) -> usize;
        #[cfg(any(test, feature = "testing"))]
        pub fn rattle_kv_dump_take(index: *mut c_void) -> usize;
        #[cfg(any(test, feature = "testing"))]
        pub fn rattle_kv_dump_block_count(index: *const c_void) -> usize;
        #[cfg(any(test, feature = "testing"))]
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

/// The store status for a parent the rank doesn't hold.
const PARENT_BLOCK_NOT_FOUND: u32 = 1;

/// One Rattle index, freed on drop.
struct Index(NonNull<c_void>);

// SAFETY: The Rattle index has no thread affinity: it holds plain owned collections.
unsafe impl Send for Index {}
// SAFETY: Only `rattle_kv_matcher_find` reads through `&Index`, and it only reads the tree.
unsafe impl Sync for Index {}

impl Index {
    fn new() -> Self {
        // SAFETY: `rattle_kv_new` returns a fresh index that this value owns.
        let index = unsafe { ffi::rattle_kv_new() };
        Self(NonNull::new(index).expect("rattle_kv_new returned null"))
    }
}

impl Drop for Index {
    fn drop(&mut self) {
        // SAFETY: The index came from `rattle_kv_new` and is freed once.
        unsafe { ffi::rattle_kv_free(self.0.as_ptr()) }
    }
}

/// A thread's match scratch: the Rattle matcher and the columns its scores are read into.
struct Scratch {
    matcher: NonNull<c_void>,
    worker_ids: Vec<u64>,
    dp_ranks: Vec<u32>,
    depths: Vec<u32>,
    lasts: Vec<u64>,
}

impl Scratch {
    fn new() -> Self {
        // SAFETY: `rattle_kv_matcher_new` returns a fresh matcher that this value owns.
        let matcher = unsafe { ffi::rattle_kv_matcher_new() };
        Self {
            matcher: NonNull::new(matcher).expect("rattle_kv_matcher_new returned null"),
            worker_ids: Vec::new(),
            dp_ranks: Vec::new(),
            depths: Vec::new(),
            lasts: Vec::new(),
        }
    }

    /// Reads the matcher's scores into the columns; returns how many there are.
    fn read(&mut self) -> usize {
        loop {
            let capacity = self.worker_ids.len();
            // SAFETY: Each column is live, holds `capacity` items, and is written only up to
            // that length; the matcher is this thread's own.
            let count = unsafe {
                ffi::rattle_kv_matcher_read(
                    self.matcher.as_ptr(),
                    self.worker_ids.as_mut_ptr(),
                    capacity,
                    self.dp_ranks.as_mut_ptr(),
                    capacity,
                    self.depths.as_mut_ptr(),
                    capacity,
                    self.lasts.as_mut_ptr(),
                    capacity,
                )
            };
            if count <= capacity {
                return count;
            }
            self.worker_ids.resize(count, 0);
            self.dp_ranks.resize(count, 0);
            self.depths.resize(count, 0);
            self.lasts.resize(count, 0);
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // SAFETY: The matcher came from `rattle_kv_matcher_new` and is freed once.
        unsafe { ffi::rattle_kv_matcher_free(self.matcher.as_ptr()) }
    }
}

thread_local! {
    static SCRATCH: RefCell<Option<Scratch>> = const { RefCell::new(None) };
}

/// Each rank's overlap depth for one query, from [`RattleMembership::overlap_path`].
pub(super) struct OverlapPath(FxHashMap<WorkerWithDpRank, usize>);

impl OverlapPath {
    /// `worker`'s entry in [`RattleMembership::compute_overlap_depths`].
    pub(super) fn depth_for(&self, worker: WorkerWithDpRank) -> usize {
        self.0.get(&worker).copied().unwrap_or(0)
    }
}

pub(super) struct RattleMembership {
    index: RwLock<Index>,
}

impl Default for RattleMembership {
    fn default() -> Self {
        Self {
            index: RwLock::new(Index::new()),
        }
    }
}

impl RattleMembership {
    /// The Rattle tree purges dead entries as it writes, so there is no sweep to run.
    pub(super) fn maybe_cleanup(&self) {}

    pub(super) fn store_path(
        &self,
        worker: WorkerWithDpRank,
        path: &[SequenceHash],
        new_suffix_start: usize,
    ) {
        assert!(
            new_suffix_start < path.len(),
            "prompt store suffix must start inside a non-empty path"
        );
        let blocks = &path[new_suffix_start..];
        let parent = new_suffix_start
            .checked_sub(1)
            .map(|position| path[position]);
        let index = self.index.write();
        // SAFETY: The write guard gives this call the only access to the index; `blocks` is
        // live for the call, and the tree copies what it keeps.
        let status = unsafe {
            ffi::rattle_kv_store(
                index.0.as_ptr(),
                worker.worker_id,
                worker.dp_rank,
                parent.is_some(),
                parent.unwrap_or(0),
                blocks.as_ptr(),
                blocks.len(),
                blocks.as_ptr(),
                blocks.len(),
            )
        };
        drop(index);
        if status == PARENT_BLOCK_NOT_FOUND {
            tracing::warn!(
                ?worker,
                new_suffix_start,
                "worker no longer covers the prompt store prefix"
            );
        }
    }

    pub(super) fn remove_path(
        &self,
        worker: WorkerWithDpRank,
        path: &[SequenceHash],
        remove_from: usize,
    ) {
        assert!(
            remove_from < path.len(),
            "prompt removal must remove a non-empty suffix"
        );
        let blocks = &path[remove_from..];
        let index = self.index.write();
        // SAFETY: The write guard gives this call the only access to the index, and `blocks`
        // is live for the call. A block the rank no longer holds is skipped.
        unsafe {
            ffi::rattle_kv_remove(
                index.0.as_ptr(),
                worker.worker_id,
                worker.dp_rank,
                blocks.as_ptr(),
                blocks.len(),
            );
        }
    }

    pub(super) fn remove_worker(&self, worker: WorkerWithDpRank) {
        let index = self.index.write();
        // SAFETY: The write guard gives this call the only access to the index.
        unsafe {
            ffi::rattle_kv_remove_worker_dp_rank(index.0.as_ptr(), worker.worker_id, worker.dp_rank)
        }
    }

    pub(super) fn compute_overlap_depths(
        &self,
        query: Option<&[SequenceHash]>,
    ) -> FxHashMap<WorkerWithDpRank, usize> {
        let mut depths = FxHashMap::default();
        let Some(query) = query.filter(|query| !query.is_empty()) else {
            return depths;
        };
        SCRATCH.with_borrow_mut(|scratch| {
            let scratch = scratch.get_or_insert_with(Scratch::new);
            {
                let index = self.index.read();
                // SAFETY: The read guard keeps writers out; the matcher is this thread's own,
                // and `query` is live for the call.
                unsafe {
                    ffi::rattle_kv_matcher_clear(scratch.matcher.as_ptr());
                    ffi::rattle_kv_matcher_find(
                        index.0.as_ptr(),
                        scratch.matcher.as_ptr(),
                        query.as_ptr(),
                        query.len(),
                        false,
                    );
                }
            }
            let count = scratch.read();
            depths.reserve(count);
            for row in 0..count {
                let depth = scratch.depths[row] as usize;
                if depth > 0 {
                    let worker =
                        WorkerWithDpRank::new(scratch.worker_ids[row], scratch.dp_ranks[row]);
                    depths.insert(worker, depth);
                }
            }
        });
        depths
    }

    /// `worker`'s entry in [`Self::compute_overlap_depths`].
    pub(super) fn overlap_depth_for(
        &self,
        query: &[SequenceHash],
        worker: WorkerWithDpRank,
    ) -> usize {
        self.compute_overlap_depths(Some(query))
            .get(&worker)
            .copied()
            .unwrap_or(0)
    }

    /// Every rank's overlap depth for `query`, for reading several of them.
    pub(super) fn overlap_path(&self, query: &[SequenceHash]) -> OverlapPath {
        OverlapPath(self.compute_overlap_depths(Some(query)))
    }

    /// Each rank's held blocks, as a dump of the tree lists them.
    #[cfg(any(test, feature = "testing"))]
    fn dump(&self) -> Vec<(WorkerWithDpRank, Vec<SequenceHash>)> {
        let index = self.index.write();
        let ptr = index.0.as_ptr();
        // SAFETY: The write guard gives these calls the only access to the index; each column
        // is live and holds as many items as its length says.
        unsafe {
            let events = ffi::rattle_kv_dump_take(ptr);
            let blocks = ffi::rattle_kv_dump_block_count(ptr);
            let mut worker_ids = vec![0u64; events];
            let mut dp_ranks = vec![0u32; events];
            let mut has_parents = vec![0u8; events];
            let mut parents = vec![0u64; events];
            let mut starts = vec![0u64; events];
            let mut ends = vec![0u64; events];
            let mut externals = vec![0u64; blocks];
            let mut locals = vec![0u64; blocks];
            ffi::rattle_kv_dump_read(
                ptr,
                worker_ids.as_mut_ptr(),
                events,
                dp_ranks.as_mut_ptr(),
                events,
                has_parents.as_mut_ptr(),
                events,
                parents.as_mut_ptr(),
                events,
                starts.as_mut_ptr(),
                events,
                ends.as_mut_ptr(),
                events,
                externals.as_mut_ptr(),
                blocks,
                locals.as_mut_ptr(),
                blocks,
            );
            (0..events)
                .map(|event| {
                    let worker = WorkerWithDpRank::new(worker_ids[event], dp_ranks[event]);
                    let held = externals[starts[event] as usize..ends[event] as usize].to_vec();
                    (worker, held)
                })
                .collect()
        }
    }

    #[cfg(test)]
    pub(super) fn worker_hashes(&self) -> FxHashMap<WorkerWithDpRank, FxHashSet<SequenceHash>> {
        let mut worker_hashes: FxHashMap<_, FxHashSet<_>> = FxHashMap::default();
        for (worker, held) in self.dump() {
            if !held.is_empty() {
                worker_hashes.entry(worker).or_default().extend(held);
            }
        }
        worker_hashes
    }

    #[cfg(any(test, feature = "testing"))]
    pub(super) fn is_empty(&self) -> bool {
        self.dump().iter().all(|(_, held)| held.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt_membership_trie::PromptMembershipTrie;

    fn worker(worker_id: u64, dp_rank: u32) -> WorkerWithDpRank {
        WorkerWithDpRank::new(worker_id, dp_rank)
    }

    /// Random prompt lifecycles applied to both the Rust trie and the Rattle tree give the
    /// same overlap depths for every query.
    #[test]
    fn rattle_membership_matches_the_trie() {
        let mut rng = fastrand::Rng::with_seed(7);
        for _ in 0..40 {
            let trie = PromptMembershipTrie::default();
            let rattle = RattleMembership::default();
            let workers: Vec<_> = (0..4).map(|id| worker(id, (id % 2) as u32)).collect();
            // Each rank's active prompts, as the block tracker would hold them: a prompt is a
            // path from a small hash forest, stored as the suffix past what the rank holds.
            let mut held: FxHashMap<WorkerWithDpRank, Vec<Vec<SequenceHash>>> =
                FxHashMap::default();
            let prompt = |rng: &mut fastrand::Rng| -> Vec<SequenceHash> {
                let root = rng.u64(0..3);
                let len = rng.usize(1..12);
                let branch = rng.usize(0..len);
                let fork = rng.u64(0..3);
                // A sequence hash names its whole prefix, so a forked block's hash names
                // where the fork starts as well as which fork it is.
                (0..len as u64)
                    .map(|depth| {
                        if depth as usize >= branch {
                            (root << 32)
                                | (1 << 31)
                                | ((branch as u64) << 20)
                                | (fork << 16)
                                | depth
                        } else {
                            (root << 32) | depth
                        }
                    })
                    .collect()
            };
            for _ in 0..200 {
                let w = workers[rng.usize(0..workers.len())];
                let prompts = held.entry(w).or_default();
                match rng.u8(0..10) {
                    0..=5 => {
                        let path = prompt(&mut rng);
                        let covered = prompts
                            .iter()
                            .map(|other| {
                                other.iter().zip(&path).take_while(|(a, b)| a == b).count()
                            })
                            .max()
                            .unwrap_or(0);
                        if covered < path.len() {
                            trie.store_path(w, &path, covered);
                            rattle.store_path(w, &path, covered);
                        }
                        prompts.push(path);
                    }
                    6..=8 if !prompts.is_empty() => {
                        let path = prompts.swap_remove(rng.usize(0..prompts.len()));
                        let kept = prompts
                            .iter()
                            .map(|other| {
                                other.iter().zip(&path).take_while(|(a, b)| a == b).count()
                            })
                            .max()
                            .unwrap_or(0);
                        if kept < path.len() {
                            trie.remove_path(w, &path, kept);
                            rattle.remove_path(w, &path, kept);
                        }
                    }
                    9 => {
                        prompts.clear();
                        trie.remove_worker(w);
                        rattle.remove_worker(w);
                    }
                    _ => {}
                }
                let query = prompt(&mut rng);
                let expected = trie.compute_overlap_depths(Some(&query));
                assert_eq!(
                    rattle.compute_overlap_depths(Some(&query)),
                    expected,
                    "{query:?}"
                );
                let path = rattle.overlap_path(&query);
                for &w in &workers {
                    let depth = expected.get(&w).copied().unwrap_or(0);
                    assert_eq!(rattle.overlap_depth_for(&query, w), depth);
                    assert_eq!(path.depth_for(w), depth);
                }
            }
            assert_eq!(rattle.is_empty(), trie.is_empty());
        }
    }
}
