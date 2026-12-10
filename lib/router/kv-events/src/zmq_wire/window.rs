// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Resume points of sliding-window cache groups.
//!
//! An engine can resume a cached prefix of a sliding-window model at block
//! `H` only while each window group still holds the last `k` blocks up to
//! `H`, or every block from the start of the sequence to `H` when there are
//! fewer: vLLM's `SlidingWindowManager.find_longest_cache_hit` and SGLang's
//! SWA match validator both check this. Engines report a window group's
//! blocks one at a time, so the normalizer keeps the parent of each block it
//! has seen a window group store, and derives from it which blocks are
//! resume points. See `ZmqEventNormalizer::join_recurrent_groups`.

use std::collections::hash_map::Entry;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use dynamo_router_protocol::worker::WorkerWithDpRank;

/// Where a block's chain continues.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum Parent {
    /// The block is the first of its sequence.
    Root,
    Block(u64),
}

/// Parents and children of the blocks window groups have stored, per worker.
/// A block whose parent is unknown ends its chain: the blocks before it are
/// not counted toward its window, which can only under-credit a worker.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(super) struct HashChain {
    parents: FxHashMap<(WorkerWithDpRank, u64), Parent>,
    /// Inverse of `parents`. Few blocks have more than one child.
    children: FxHashMap<(WorkerWithDpRank, u64), Vec<u64>>,
}

impl HashChain {
    pub(super) fn is_empty(&self) -> bool {
        self.parents.is_empty()
    }

    /// Remember `hash`'s parent. A hash's parent never changes, so the first
    /// one learned is kept. Returns whether it was new.
    pub(super) fn link(&mut self, worker: WorkerWithDpRank, hash: u64, parent: Parent) -> bool {
        let Entry::Vacant(entry) = self.parents.entry((worker, hash)) else {
            return false;
        };
        entry.insert(parent);
        if let Parent::Block(parent) = parent {
            self.children
                .entry((worker, parent))
                .or_default()
                .push(hash);
        }
        true
    }

    /// Forget `hash`'s parent. Its own children keep theirs, so they are
    /// found again if it comes back.
    pub(super) fn unlink(&mut self, worker: WorkerWithDpRank, hash: u64) {
        let Some(Parent::Block(parent)) = self.parents.remove(&(worker, hash)) else {
            return;
        };
        if let Entry::Occupied(mut entry) = self.children.entry((worker, parent)) {
            let children = entry.get_mut();
            if let Some(index) = children.iter().position(|&child| child == hash) {
                children.swap_remove(index);
            }
            if children.is_empty() {
                entry.remove();
            }
        }
    }

    pub(super) fn parent(&self, worker: WorkerWithDpRank, hash: u64) -> Option<Parent> {
        self.parents.get(&(worker, hash)).copied()
    }

    pub(super) fn children(&self, worker: WorkerWithDpRank, hash: u64) -> &[u64] {
        self.children
            .get(&(worker, hash))
            .map_or(&[], |children| children.as_slice())
    }

    pub(super) fn forget_worker(&mut self, worker: WorkerWithDpRank) {
        self.parents.retain(|(known, _), _| *known != worker);
        self.children.retain(|(known, _), _| *known != worker);
    }

    pub(super) fn clear(&mut self) {
        self.parents.clear();
        self.children.clear();
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.parents.len()
    }
}

/// How many of the `k` blocks of one window group ending at `hash` are
/// cached, counting `k` when the sequence starts within them: `hash` is a
/// resume point for the group exactly when this is `k`.
///
/// `memo` holds exact answers for blocks of one evaluation, so blocks of one
/// chain checked parent first cost one step each instead of `k`.
pub(super) fn window_reach(
    k: u32,
    hash: u64,
    present: impl Fn(u64) -> bool,
    parent: impl Fn(u64) -> Option<Parent>,
    memo: &mut FxHashMap<u64, u32>,
) -> u32 {
    let mut path = Vec::new();
    let mut current = hash;
    // What the block before the last one on `path` contributes, or `None`
    // when the walk stopped after `k` cached blocks.
    let before = loop {
        if let Some(&reach) = memo.get(&current) {
            break Some(reach);
        }
        if !present(current) {
            break Some(0);
        }
        path.push(current);
        if path.len() >= k as usize {
            break None;
        }
        match parent(current) {
            None => break Some(0),
            Some(Parent::Root) => break Some(k),
            Some(Parent::Block(parent)) => current = parent,
        }
    };
    let Some(mut reach) = before else {
        // Only the first block is known to reach `k`; the others reach at
        // least as far, but their own answer needs the blocks before.
        memo.insert(hash, k);
        return k;
    };
    for &block in path.iter().rev() {
        reach = reach.saturating_add(1).min(k);
        memo.insert(block, reach);
    }
    reach
}
