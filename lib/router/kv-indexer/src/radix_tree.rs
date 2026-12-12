// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Single-threaded compressed radix tree for KV cache routing.

use std::{
    cell::RefCell,
    collections::{VecDeque, hash_map::Entry},
    rc::{Rc, Weak},
};

use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};

use super::compressed_radix::{NodeState, append_dump_events};
use super::edge_index::EdgeIndex;
use super::{
    EventWarningKind, MatchDetails, MatchObserver, PreBoundEventCounters,
    ResidentBlockCountsHandle, ResidentBlockTracker,
};
use crate::prelude::*;

pub(crate) type SharedRadixBlock = Rc<RefCell<RadixBlock>>;
type WorkerLookup = FxHashMap<ExternalSequenceBlockHash, SharedRadixBlock>;

#[derive(Debug)]
pub(crate) struct RadixBlock {
    state: NodeState,
    children: FxHashMap<LocalBlockHash, SharedRadixBlock>,
    parent: Weak<RefCell<RadixBlock>>,
    /// Once a node has children it is never eligible for leaf extension again.
    internal: bool,
}

impl RadixBlock {
    fn root() -> Self {
        Self {
            state: NodeState::empty(),
            children: FxHashMap::default(),
            parent: Weak::new(),
            internal: true,
        }
    }

    fn for_blocks(
        blocks: &[KvCacheStoredBlockData],
        worker: WorkerWithDpRank,
        parent: &SharedRadixBlock,
    ) -> Self {
        Self {
            state: NodeState::for_blocks(blocks, worker),
            children: FxHashMap::default(),
            parent: Rc::downgrade(parent),
            internal: false,
        }
    }

    fn prune_unreachable(node: &SharedRadixBlock) {
        let (parent, key) = {
            let mut node_ref = node.borrow_mut();
            debug_assert!(!node_ref.state.edge.is_empty(), "cannot prune the root");
            if node_ref.state.full_edge_workers.is_empty() {
                node_ref.children.clear();
            }
            if node_ref.state.has_any_workers() {
                return;
            }
            (
                node_ref.parent.upgrade(),
                node_ref.state.edge.first().map(|&(key, _)| key),
            )
        };
        if let (Some(parent), Some(key)) = (parent, key) {
            let mut parent = parent.borrow_mut();
            // A detached node can outlive its old edge through a worker lookup.
            // Do not remove a replacement that now uses the same local hash.
            if parent
                .children
                .get(&key)
                .is_some_and(|child| Rc::ptr_eq(child, node))
            {
                parent.children.remove(&key);
            }
        }
    }
}

pub struct RadixTree {
    pub(crate) native_block_ids: std::sync::Arc<crate::native_block_ids::NativeBlockIds>,
    root: SharedRadixBlock,
    lookup: FxHashMap<WorkerWithDpRank, WorkerLookup>,
    /// Live per-rank block counts, once a policy reads them.
    resident_blocks: Option<ResidentBlockTracker>,
}

impl Default for RadixTree {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for RadixTree {
    fn drop(&mut self) {
        let mut stack = self
            .root
            .borrow_mut()
            .children
            .drain()
            .map(|(_, child)| child)
            .collect::<Vec<_>>();
        for (_, worker_lookup) in self.lookup.drain() {
            stack.extend(worker_lookup.into_values());
        }

        while let Some(block) = stack.pop() {
            if let Ok(cell) = Rc::try_unwrap(block) {
                stack.extend(cell.into_inner().children.into_values());
            }
        }
    }
}

impl RadixTree {
    pub fn new() -> Self {
        Self {
            root: Rc::new(RefCell::new(RadixBlock::root())),
            native_block_ids: std::sync::Arc::default(),
            lookup: FxHashMap::default(),
            resident_blocks: None,
        }
    }

    pub(crate) fn contains_worker_block(
        &self,
        worker: WorkerWithDpRank,
        block_hash: ExternalSequenceBlockHash,
    ) -> bool {
        self.lookup
            .get(&worker)
            .is_some_and(|lookup| lookup.contains_key(&block_hash))
    }

    pub fn find_match_details(
        &self,
        sequence: Vec<LocalBlockHash>,
        early_exit: bool,
    ) -> MatchDetails {
        self.find_match_details_with_options(sequence, early_exit, false)
    }

    pub fn find_match_details_with_options(
        &self,
        sequence: Vec<LocalBlockHash>,
        early_exit: bool,
        retain_kv_transfer_chain: bool,
    ) -> MatchDetails {
        self.find_match_details_observing(sequence, early_exit, retain_kv_transfer_chain, None)
    }

    pub(crate) fn find_match_details_with_observer(
        &self,
        sequence: Vec<LocalBlockHash>,
        early_exit: bool,
        retain_kv_transfer_chain: bool,
        observer: &mut dyn MatchObserver,
    ) -> MatchDetails {
        self.find_match_details_observing(
            sequence,
            early_exit,
            retain_kv_transfer_chain,
            Some(observer),
        )
    }

    fn find_match_details_observing(
        &self,
        sequence: Vec<LocalBlockHash>,
        early_exit: bool,
        retain_kv_transfer_chain: bool,
        mut observer: Option<&mut dyn MatchObserver>,
    ) -> MatchDetails {
        let mut details = MatchDetails::new();
        if sequence.is_empty() {
            return details;
        }

        let mut next = self.root.borrow().children.get(&sequence[0]).cloned();
        let mut active = FxHashSet::default();
        let mut matched_depth = 0usize;
        let mut seq_pos = 0usize;
        let mut first_node = true;
        let mut last_matched_hash = None;
        let mut kv_transfer_chain =
            retain_kv_transfer_chain.then(|| Vec::with_capacity(sequence.len()));

        while seq_pos < sequence.len() {
            let Some(node) = next.take() else {
                break;
            };
            let node = node.borrow();
            let walk_len = node.state.edge.len().min(sequence.len() - seq_pos);
            let edge_match_len = if let Some(observer) = observer.as_deref_mut() {
                if first_node {
                    observer.reserve_workers(
                        node.state.full_edge_workers.len() + node.state.worker_cutoffs.len(),
                    );
                    for &worker in &node.state.full_edge_workers {
                        observer.observe_worker(worker);
                    }
                    for &worker in node.state.worker_cutoffs.keys() {
                        observer.observe_worker(worker);
                    }
                }
                let mut matched = 0;
                for (offset, &(local_hash, external_hash)) in
                    node.state.edge.iter().take(walk_len).enumerate()
                {
                    if local_hash != sequence[seq_pos + offset] {
                        break;
                    }
                    observer.observe_block(seq_pos + offset + 1, external_hash);
                    matched += 1;
                }
                matched
            } else {
                node.state
                    .edge
                    .iter()
                    .take(walk_len)
                    .zip(&sequence[seq_pos..])
                    .take_while(|((local_hash, _), query_hash)| local_hash == *query_hash)
                    .count()
            };

            if edge_match_len == 0 {
                break;
            }

            if let Some(block_hashes) = kv_transfer_chain.as_mut() {
                block_hashes.extend(
                    node.state
                        .edge
                        .iter()
                        .take(edge_match_len)
                        .map(|(_, block_hash)| *block_hash),
                );
            }

            if first_node {
                active.clone_from(&node.state.full_edge_workers);
                for (&worker, &cutoff) in &node.state.worker_cutoffs {
                    let contribution = cutoff.min(edge_match_len);
                    if contribution == 0 {
                        continue;
                    }
                    details
                        .overlap_scores
                        .scores
                        .insert(worker, contribution as u32);
                    details
                        .last_matched_hashes
                        .insert(worker, node.state.edge[contribution - 1].1);
                }
                first_node = false;
            } else {
                active.retain(|worker| {
                    if node.state.full_edge_workers.contains(worker) {
                        return true;
                    }

                    if let Some(&cutoff) = node.state.worker_cutoffs.get(worker) {
                        let contribution = cutoff.min(edge_match_len);
                        details
                            .overlap_scores
                            .scores
                            .insert(*worker, (matched_depth + contribution) as u32);
                        let hash = if contribution > 0 {
                            node.state.edge[contribution - 1].1
                        } else {
                            last_matched_hash.expect("non-root match must have a prior hash")
                        };
                        details.last_matched_hashes.insert(*worker, hash);
                    } else {
                        details
                            .overlap_scores
                            .scores
                            .insert(*worker, matched_depth as u32);
                        if let Some(hash) = last_matched_hash {
                            details.last_matched_hashes.insert(*worker, hash);
                        }
                    }
                    false
                });
            }

            matched_depth += edge_match_len;
            last_matched_hash = Some(node.state.edge[edge_match_len - 1].1);

            if active.is_empty()
                || edge_match_len < node.state.edge.len()
                || matched_depth == sequence.len()
                || (early_exit && active.len() == 1)
            {
                break;
            }

            seq_pos += edge_match_len;
            next = node.children.get(&sequence[seq_pos]).cloned();
        }

        for worker in active {
            details
                .overlap_scores
                .scores
                .insert(worker, matched_depth as u32);
            if let Some(hash) = last_matched_hash {
                details.last_matched_hashes.insert(worker, hash);
            }
        }

        if let Some(block_hashes) = kv_transfer_chain {
            details.retain_kv_transfer_candidates(block_hashes);
        }

        details
    }

    pub fn find_matches(&self, sequence: Vec<LocalBlockHash>, early_exit: bool) -> OverlapScores {
        self.find_match_details(sequence, early_exit).overlap_scores
    }

    pub fn apply_event(&mut self, event: RouterEvent) -> Result<(), KvCacheEventError> {
        self.apply_event_with_counters(event, None)
    }

    pub(crate) fn apply_event_with_counters(
        &mut self,
        event: RouterEvent,
        counters: Option<&PreBoundEventCounters>,
    ) -> Result<(), KvCacheEventError> {
        self.native_block_ids.observe(&event);
        let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
        let event_id = event.event.event_id;
        self.lookup.entry(worker).or_default();

        let result = match event.event.data {
            KvCacheEventData::Stored(store) => self.apply_stored(worker, store, event_id, counters),
            KvCacheEventData::Removed(remove) => self.apply_removed(worker, remove, event_id),
            KvCacheEventData::Cleared => {
                self.drop_rank(worker);
                Ok(())
            }
        };
        if let Some(tracker) = &mut self.resident_blocks {
            tracker.update(worker, self.lookup.get(&worker).map(WorkerLookup::len));
        }
        result
    }

    fn apply_stored(
        &mut self,
        worker: WorkerWithDpRank,
        store: KvCacheStoreData,
        event_id: u64,
        counters: Option<&PreBoundEventCounters>,
    ) -> Result<(), KvCacheEventError> {
        // NOTE: This is a single-threaded indexer defense, not a cross-indexer validation
        // contract. Publishers must not emit self-referencing stores; concurrent consumer
        // indexers intentionally trust that guarantee to avoid this O(blocks) hot-path scan.
        // Do not copy this validation into CRTC solely for implementation parity.
        if let Some(parent_hash) = store.parent_hash
            && store
                .blocks
                .iter()
                .any(|block| block.block_hash == parent_hash)
        {
            tracing::warn!(
                worker_id = worker.worker_id,
                dp_rank = worker.dp_rank,
                event_id,
                ?parent_hash,
                "Detected self-referencing store event"
            );
            return Err(KvCacheEventError::InvalidBlockSequence);
        }

        let mut duplicate_store = !store.blocks.is_empty();
        let mut parent = match store.parent_hash {
            Some(parent_hash) => {
                let Some(node) = self.lookup[&worker].get(&parent_hash).cloned() else {
                    self.log_missing_parent(worker, event_id, &store);
                    return Err(KvCacheEventError::ParentBlockNotFound);
                };
                let parent_pos = {
                    let node_ref = node.borrow();
                    let Some(pos) = node_ref.state.position(parent_hash) else {
                        self.log_missing_parent(worker, event_id, &store);
                        return Err(KvCacheEventError::ParentBlockNotFound);
                    };
                    if !node_ref.state.covers_pos(worker, pos) {
                        self.lookup.get_mut(&worker).unwrap().remove(&parent_hash);
                        self.log_missing_parent(worker, event_id, &store);
                        return Err(KvCacheEventError::ParentBlockNotFound);
                    }
                    pos
                };

                if let Some(done_duplicate) =
                    self.try_reuse_parent_edge(worker, &node, parent_pos, &store.blocks)
                {
                    duplicate_store &= done_duplicate;
                    if duplicate_store && let Some(counters) = counters {
                        counters.inc_warning(EventWarningKind::DuplicateStore);
                    }
                    return Ok(());
                }

                if !node.borrow().state.tail_hash_is(parent_hash) {
                    self.split_node(&node, parent_pos + 1);
                }
                node
            }
            None => self.root.clone(),
        };

        let mut remaining = store.blocks.as_slice();
        while !remaining.is_empty() {
            let first_local = remaining[0].tokens_hash;
            let child = parent.borrow().children.get(&first_local).cloned();

            let Some(child) = child else {
                let can_extend = {
                    let parent_ref = parent.borrow();
                    !parent_ref.state.edge.is_empty()
                        && !parent_ref.internal
                        && parent_ref
                            .state
                            .covers_pos(worker, parent_ref.state.edge.len() - 1)
                };
                if can_extend {
                    parent
                        .borrow_mut()
                        .state
                        .append_blocks_to_leaf(worker, remaining);
                    self.update_lookup_for_blocks(worker, remaining, &parent);
                    duplicate_store = false;
                    break;
                }

                let child = Rc::new(RefCell::new(RadixBlock::for_blocks(
                    remaining, worker, &parent,
                )));
                {
                    let mut parent_ref = parent.borrow_mut();
                    parent_ref.internal = true;
                    parent_ref.children.insert(first_local, child.clone());
                }
                self.update_lookup_for_blocks(worker, remaining, &child);
                duplicate_store = false;
                break;
            };

            let (edge_len, match_len) = {
                let child_ref = child.borrow();
                let edge_len = child_ref.state.edge.len();
                let match_len = child_ref
                    .state
                    .edge
                    .iter()
                    .zip(remaining)
                    .take_while(|((local_hash, _), block)| *local_hash == block.tokens_hash)
                    .count();
                (edge_len, match_len)
            };

            if match_len < edge_len {
                if match_len == remaining.len() {
                    let changed = child
                        .borrow_mut()
                        .state
                        .cover_prefix_for_worker(worker, match_len);
                    duplicate_store &= !changed;
                    duplicate_store &= !self.update_lookup_for_blocks(worker, remaining, &child);
                    break;
                }

                self.split_node(&child, match_len);
                child.borrow_mut().state.promote_to_full(worker);
                self.update_lookup_for_blocks(worker, &remaining[..match_len], &child);

                let tail = &remaining[match_len..];
                let tail_node = Rc::new(RefCell::new(RadixBlock::for_blocks(tail, worker, &child)));
                {
                    let mut child_ref = child.borrow_mut();
                    child_ref.internal = true;
                    child_ref
                        .children
                        .insert(tail[0].tokens_hash, tail_node.clone());
                }
                self.update_lookup_for_blocks(worker, tail, &tail_node);
                duplicate_store = false;
                break;
            }

            if child.borrow_mut().state.promote_to_full(worker) {
                duplicate_store = false;
            }
            if self.update_lookup_for_blocks(worker, &remaining[..edge_len], &child) {
                duplicate_store = false;
            }
            remaining = &remaining[edge_len..];
            parent = child;
        }

        if duplicate_store && let Some(counters) = counters {
            counters.inc_warning(EventWarningKind::DuplicateStore);
        }
        Ok(())
    }

    fn try_reuse_parent_edge(
        &mut self,
        worker: WorkerWithDpRank,
        node: &SharedRadixBlock,
        parent_pos: usize,
        blocks: &[KvCacheStoredBlockData],
    ) -> Option<bool> {
        let (reuse_cutoff, append_start) = {
            let node_ref = node.borrow();
            if node_ref.state.suffix_matches_store(parent_pos, blocks) {
                (Some(parent_pos + 1 + blocks.len()), None)
            } else if !node_ref.internal {
                (
                    None,
                    node_ref.state.store_starts_with_suffix(parent_pos, blocks),
                )
            } else {
                (None, None)
            }
        };

        if let Some(cutoff) = reuse_cutoff {
            let changed = node
                .borrow_mut()
                .state
                .cover_prefix_for_worker(worker, cutoff);
            let lookup_changed = self.update_lookup_for_blocks(worker, blocks, node);
            return Some(!changed && !lookup_changed);
        }

        if let Some(append_start) = append_start {
            node.borrow_mut()
                .state
                .append_blocks_to_leaf(worker, &blocks[append_start..]);
            self.update_lookup_for_blocks(worker, blocks, node);
            return Some(false);
        }

        None
    }

    fn split_node(&mut self, node: &SharedRadixBlock, pos: usize) {
        let suffix = {
            let mut node_ref = node.borrow_mut();
            debug_assert!(pos > 0 && pos < node_ref.state.edge.len());

            let suffix_edge = node_ref.state.edge.split_off(pos);
            let suffix_first_local = suffix_edge[0].0;
            let state = &mut node_ref.state;
            state.edge_index.truncate(&state.edge);

            let mut suffix_full = FxHashSet::with_capacity_and_hasher(
                node_ref.state.full_edge_workers.len(),
                FxBuildHasher,
            );
            suffix_full.extend(node_ref.state.full_edge_workers.iter().copied());
            let mut suffix_cutoffs = FxHashMap::with_capacity_and_hasher(
                node_ref.state.worker_cutoffs.len(),
                FxBuildHasher,
            );
            let mut promote_prefix = Vec::new();
            for (&worker, &cutoff) in &node_ref.state.worker_cutoffs {
                if cutoff < pos {
                    continue;
                }
                promote_prefix.push(worker);
                let suffix_cutoff = cutoff - pos;
                if suffix_cutoff > 0 {
                    suffix_cutoffs.insert(worker, suffix_cutoff);
                }
            }
            for worker in promote_prefix {
                node_ref.state.worker_cutoffs.remove(&worker);
                node_ref.state.full_edge_workers.insert(worker);
            }

            let suffix = Rc::new(RefCell::new(RadixBlock {
                state: NodeState {
                    edge_index: EdgeIndex::build(&suffix_edge),
                    edge: suffix_edge,
                    worker_cutoffs: suffix_cutoffs,
                    full_edge_workers: suffix_full,
                },
                children: std::mem::take(&mut node_ref.children),
                parent: Rc::downgrade(node),
                internal: node_ref.internal,
            }));
            for child in suffix.borrow().children.values() {
                child.borrow_mut().parent = Rc::downgrade(&suffix);
            }
            node_ref.children.insert(suffix_first_local, suffix.clone());
            node_ref.internal = true;
            suffix
        };

        // A worker's lookup may not name this node for every hash it covers here:
        // the worker can hold the same hash on another node, or its lookup may have
        // been cleared. Move only the entries that still name the split node.
        let suffix_ref = suffix.borrow();
        let edge_len = suffix_ref.state.edge.len();
        let full = suffix_ref
            .state
            .full_edge_workers
            .iter()
            .map(|&worker| (worker, edge_len));
        let partial = suffix_ref
            .state
            .worker_cutoffs
            .iter()
            .map(|(&worker, &cutoff)| (worker, cutoff));
        for (worker, cutoff) in full.chain(partial) {
            let Some(lookup) = self.lookup.get_mut(&worker) else {
                continue;
            };
            for &(_, hash) in &suffix_ref.state.edge[..cutoff] {
                if let Some(entry) = lookup.get_mut(&hash)
                    && Rc::ptr_eq(entry, node)
                {
                    *entry = suffix.clone();
                }
            }
        }
        drop(suffix_ref);
        RadixBlock::prune_unreachable(&suffix);
    }

    fn update_lookup_for_blocks(
        &mut self,
        worker: WorkerWithDpRank,
        blocks: &[KvCacheStoredBlockData],
        node: &SharedRadixBlock,
    ) -> bool {
        let lookup = self.lookup.get_mut(&worker).unwrap();
        let mut changed = false;
        for block in blocks {
            match lookup.insert(block.block_hash, node.clone()) {
                Some(existing) if Rc::ptr_eq(&existing, node) => {}
                _ => changed = true,
            }
        }
        changed
    }

    fn log_missing_parent(
        &self,
        worker: WorkerWithDpRank,
        event_id: u64,
        store: &KvCacheStoreData,
    ) {
        tracing::warn!(
            worker_id = worker.worker_id,
            dp_rank = worker.dp_rank,
            event_id,
            parent_hash = ?store.parent_hash,
            num_blocks = store.blocks.len(),
            "Failed to find parent block; skipping store operation"
        );
    }

    fn apply_removed(
        &mut self,
        worker: WorkerWithDpRank,
        remove: KvCacheRemoveData,
        event_id: u64,
    ) -> Result<(), KvCacheEventError> {
        let Some(lookup) = self.lookup.get_mut(&worker) else {
            return Err(KvCacheEventError::BlockNotFound);
        };
        let mut first_error = None;
        // Hashes this event already dropped while truncating a node. They only
        // matter when a later hash misses the lookup, which is rare, so they are
        // indexed on the first miss instead of on every truncation.
        let mut eagerly_removed = Vec::new();
        let mut eagerly_removed_index = FxHashSet::default();
        let mut block_hashes = remove.block_hashes.into_iter().peekable();

        while let Some(block_hash) = block_hashes.next() {
            let Some(node) = lookup.remove(&block_hash) else {
                eagerly_removed_index.extend(eagerly_removed.drain(..));
                if eagerly_removed_index.contains(&block_hash) {
                    continue;
                }
                tracing::warn!(
                    worker_id = worker.worker_id,
                    dp_rank = worker.dp_rank,
                    event_id,
                    ?block_hash,
                    "Failed to find block to remove; skipping remove operation"
                );
                first_error.get_or_insert(KvCacheEventError::BlockNotFound);
                continue;
            };

            let (min_pos, min_hash) = {
                let node_ref = node.borrow();
                let Some(first_pos) = node_ref.state.position(block_hash) else {
                    drop(node_ref);
                    lookup.insert(block_hash, node);
                    first_error.get_or_insert(KvCacheEventError::BlockNotFound);
                    continue;
                };
                let mut min_pos = first_pos;
                let mut min_hash = block_hash;
                if node_ref.state.covers_pos(worker, first_pos) {
                    while let Some(&candidate_hash) = block_hashes.peek() {
                        let Some(candidate_node) = lookup.get(&candidate_hash) else {
                            break;
                        };
                        if !Rc::ptr_eq(&node, candidate_node) {
                            break;
                        }
                        let Some(candidate_pos) = node_ref.state.position(candidate_hash) else {
                            break;
                        };
                        if !node_ref.state.covers_pos(worker, candidate_pos) {
                            break;
                        }
                        if candidate_pos < min_pos {
                            min_pos = candidate_pos;
                            min_hash = candidate_hash;
                        }
                        block_hashes.next();
                    }
                }
                (min_pos, min_hash)
            };

            let (outcome, lost_full_edge) = {
                let mut node_ref = node.borrow_mut();
                let was_full = node_ref.state.full_edge_workers.contains(&worker);
                let outcome = node_ref
                    .state
                    .remove_worker_at_pos(worker, min_pos, min_hash);
                let lost_full_edge =
                    was_full && !node_ref.state.full_edge_workers.contains(&worker);
                (outcome, lost_full_edge)
            };
            // A worker covers a node only if it covers the whole path above it, so
            // losing the end of this edge also ends its coverage of every descendant.
            if lost_full_edge {
                Self::invalidate_descendants(&node, worker, lookup, &mut eagerly_removed);
            }
            RadixBlock::prune_unreachable(&node);
            for &stale_hash in &outcome.stale_hashes {
                lookup.remove(&stale_hash);
            }
            eagerly_removed.extend_from_slice(&outcome.stale_hashes);
        }

        first_error.map_or(Ok(()), Err)
    }

    /// Drops `worker` from every node below `node` and from the lookup entries that
    /// name those nodes, appending the dropped hashes to `stale_hashes`.
    ///
    /// Only nodes the worker fully covers are descended into: a worker with partial
    /// or no coverage of a node covers nothing below it. Every block visited is
    /// removed from the index, so the walk costs no more than storing those blocks
    /// did, plus a check of each child of the nodes the worker fully covered.
    fn invalidate_descendants(
        node: &SharedRadixBlock,
        worker: WorkerWithDpRank,
        lookup: &mut WorkerLookup,
        stale_hashes: &mut Vec<ExternalSequenceBlockHash>,
    ) {
        // Push only covered children: a shared node can have many children from
        // other workers, and those need a check but no clone or allocation.
        let push_covered = |stack: &mut Vec<SharedRadixBlock>,
                            children: &FxHashMap<_, SharedRadixBlock>| {
            stack.extend(
                children
                    .values()
                    .filter(|child| child.borrow().state.current_cutoff(worker) > 0)
                    .cloned(),
            );
        };
        let mut stack = Vec::new();
        push_covered(&mut stack, &node.borrow().children);
        let mut touched = Vec::new();
        while let Some(child) = stack.pop() {
            {
                let mut child_ref = child.borrow_mut();
                let cutoff = child_ref.state.current_cutoff(worker);
                if cutoff == child_ref.state.edge.len() {
                    push_covered(&mut stack, &child_ref.children);
                }
                for &(_, hash) in &child_ref.state.edge[..cutoff] {
                    // The worker may hold the same hash on another node; keep that entry.
                    if let Entry::Occupied(entry) = lookup.entry(hash)
                        && Rc::ptr_eq(entry.get(), &child)
                    {
                        entry.remove();
                        stale_hashes.push(hash);
                    }
                }
                child_ref.state.drop_worker(worker);
            }
            touched.push(child);
        }
        // Prune deepest first, so a parent sees its children already detached.
        for child in touched.iter().rev() {
            RadixBlock::prune_unreachable(child);
        }
    }

    fn remove_or_clear_worker_blocks(&mut self, worker_id: WorkerId, keep_worker: bool) {
        let workers = self
            .lookup
            .keys()
            .filter(|worker| worker.worker_id == worker_id)
            .copied()
            .collect::<Vec<_>>();

        for worker in workers {
            let Some((worker_key, blocks)) = self.lookup.remove_entry(&worker) else {
                continue;
            };
            let mut seen = FxHashSet::default();
            for node in blocks.into_values() {
                if !seen.insert(Rc::as_ptr(&node)) {
                    continue;
                }
                node.borrow_mut().state.drop_worker(worker);
                RadixBlock::prune_unreachable(&node);
            }
            if keep_worker {
                self.lookup.insert(worker_key, FxHashMap::default());
            }
        }
    }

    pub fn remove_worker(&mut self, worker_id: WorkerId) {
        self.native_block_ids.remove_worker(worker_id);
        self.remove_or_clear_worker_blocks(worker_id, false);
        if let Some(tracker) = &mut self.resident_blocks {
            tracker.remove(|worker| worker.worker_id == worker_id);
        }
    }

    pub fn remove_worker_dp_rank(&mut self, worker_id: WorkerId, dp_rank: DpRank) {
        let rank = WorkerWithDpRank { worker_id, dp_rank };
        self.native_block_ids.remove_rank(rank);
        self.drop_rank(rank);
        if let Some(tracker) = &mut self.resident_blocks {
            tracker.remove(|worker| worker == rank);
        }
    }

    /// Drops `worker`'s blocks and lookup entry. Callers decide the rank's resident block counter:
    /// a clear leaves it at 0, a removal withdraws it.
    fn drop_rank(&mut self, worker: WorkerWithDpRank) {
        let Some(blocks) = self.lookup.remove(&worker) else {
            return;
        };
        let mut seen = FxHashSet::default();
        for node in blocks.into_values() {
            if !seen.insert(Rc::as_ptr(&node)) {
                continue;
            }
            node.borrow_mut().state.drop_worker(worker);
            RadixBlock::prune_unreachable(&node);
        }
    }

    pub fn clear_all_blocks(&mut self, worker_id: WorkerId) {
        self.remove_or_clear_worker_blocks(worker_id, true);
        if let Some(tracker) = &mut self.resident_blocks {
            for (worker, blocks) in &self.lookup {
                if worker.worker_id == worker_id {
                    tracker.update(*worker, Some(blocks.len()));
                }
            }
        }
    }

    pub fn get_workers(&self) -> Vec<WorkerId> {
        let mut workers = self
            .lookup
            .keys()
            .map(|worker| worker.worker_id)
            .collect::<Vec<_>>();
        workers.sort_unstable();
        workers.dedup();
        workers
    }

    pub fn dump_tree_as_events(&self) -> Vec<RouterEvent> {
        let mut events = Vec::new();
        let mut event_id = 0u64;
        let mut queue = self
            .root
            .borrow()
            .children
            .values()
            .cloned()
            .map(|node| (node, None))
            .collect::<VecDeque<_>>();

        while let Some((start_node, parent_hash)) = queue.pop_front() {
            let mut merged_edge = Vec::new();
            let mut current = start_node;

            loop {
                let (full_workers, cutoffs, live_children, can_merge) = {
                    let node = current.borrow();
                    if !node.state.has_any_workers() && node.children.is_empty() {
                        break;
                    }
                    merged_edge.extend_from_slice(&node.state.edge);
                    let live_children = node
                        .children
                        .values()
                        .filter(|child| {
                            let child = child.borrow();
                            child.state.has_any_workers() || !child.children.is_empty()
                        })
                        .cloned()
                        .collect::<Vec<_>>();
                    let can_merge =
                        node.state.worker_cutoffs.is_empty() && live_children.len() == 1 && {
                            let child = live_children[0].borrow();
                            child.state.worker_cutoffs.is_empty()
                                && child.state.full_edge_workers == node.state.full_edge_workers
                                && child.state.has_any_workers()
                        };
                    (
                        node.state
                            .full_edge_workers
                            .iter()
                            .copied()
                            .collect::<Vec<_>>(),
                        node.state
                            .worker_cutoffs
                            .iter()
                            .map(|(&worker, &cutoff)| (worker, cutoff))
                            .collect::<Vec<_>>(),
                        live_children,
                        can_merge,
                    )
                };

                if can_merge {
                    current = live_children[0].clone();
                    continue;
                }
                if merged_edge.is_empty() {
                    break;
                }

                let last_hash = merged_edge.last().unwrap().1;

                append_dump_events(
                    &mut events,
                    &mut event_id,
                    parent_hash,
                    &merged_edge,
                    &full_workers,
                    &cutoffs,
                );
                for child in live_children {
                    queue.push_back((child, Some(last_hash)));
                }
                break;
            }
        }

        self.native_block_ids.attach_to_dump(&mut events);
        events
    }

    pub fn current_size(&self) -> usize {
        self.lookup.values().map(FxHashMap::len).sum()
    }

    /// Keeps live per-rank block counts in `counts` from now on, starting with the ranks held now.
    pub(crate) fn track_resident_blocks(&mut self, counts: ResidentBlockCountsHandle) {
        self.resident_blocks = Some(ResidentBlockTracker::new(
            counts,
            self.lookup
                .iter()
                .map(|(worker, worker_lookup)| (*worker, worker_lookup.len())),
        ));
    }

    #[cfg(test)]
    pub(crate) fn tree_size_for_worker(&self, worker: WorkerWithDpRank) -> Option<usize> {
        self.lookup.get(&worker).map(FxHashMap::len)
    }

    #[cfg(test)]
    pub(crate) fn edge_lengths_for_test(&self) -> Vec<usize> {
        let mut queue = VecDeque::from([self.root.clone()]);
        let mut lengths = Vec::new();
        while let Some(node) = queue.pop_front() {
            let node = node.borrow();
            for child in node.children.values() {
                lengths.push(child.borrow().state.edge.len());
                queue.push_back(child.clone());
            }
        }
        lengths.sort_unstable();
        lengths
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::testing::{
        create_remove_event, create_store_event, make_clear_event_with_dp_rank, make_store_event,
        make_store_event_with_parent, remove_event, snapshot_events,
    };

    fn seq_hash(blocks: &[u64]) -> ExternalSequenceBlockHash {
        let local_hashes = blocks
            .iter()
            .copied()
            .map(LocalBlockHash)
            .collect::<Vec<_>>();
        ExternalSequenceBlockHash(*compute_seq_hash_for_block(&local_hashes).last().unwrap())
    }

    fn on(worker: WorkerWithDpRank, mut event: RouterEvent) -> RouterEvent {
        event.worker_id = worker.worker_id;
        event.event.dp_rank = worker.dp_rank;
        event
    }

    /// A `RadixTree` fed alongside a set-semantics reference, in which a worker
    /// matches every leading query block it still holds. The tree may score a
    /// worker lower than the reference, but never higher.
    #[derive(Default)]
    struct ReferenceTree {
        tree: RadixTree,
        held: FxHashMap<WorkerWithDpRank, FxHashSet<ExternalSequenceBlockHash>>,
    }

    impl ReferenceTree {
        fn apply(&mut self, event: RouterEvent) {
            let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
            match &event.event.data {
                KvCacheEventData::Stored(store) => {
                    let held = self.held.entry(worker).or_default();
                    if store
                        .parent_hash
                        .is_none_or(|parent| held.contains(&parent))
                    {
                        held.extend(store.blocks.iter().map(|block| block.block_hash));
                    }
                }
                KvCacheEventData::Removed(remove) => {
                    if let Some(held) = self.held.get_mut(&worker) {
                        for hash in &remove.block_hashes {
                            held.remove(hash);
                        }
                    }
                }
                KvCacheEventData::Cleared => {
                    self.held.remove(&worker);
                }
            }
            let _ = self.tree.apply_event(event);
        }

        fn remove_worker(&mut self, worker_id: WorkerId) {
            self.held.retain(|worker, _| worker.worker_id != worker_id);
            self.tree.remove_worker(worker_id);
        }

        fn clear_all_blocks(&mut self, worker_id: WorkerId) {
            self.held.retain(|worker, _| worker.worker_id != worker_id);
            self.tree.clear_all_blocks(worker_id);
        }

        fn holds(&self, worker: WorkerWithDpRank, hash: ExternalSequenceBlockHash) -> bool {
            self.held
                .get(&worker)
                .is_some_and(|held| held.contains(&hash))
        }

        /// Returns the tree's scores for `query`, or describes the first worker
        /// the tree credits with more leading blocks than the worker holds.
        fn checked_scores(
            &self,
            query: &[u64],
        ) -> Result<FxHashMap<WorkerWithDpRank, u32>, String> {
            let local_hashes = query
                .iter()
                .copied()
                .map(LocalBlockHash)
                .collect::<Vec<_>>();
            let hashes = compute_seq_hash_for_block(&local_hashes);
            let scores = self.tree.find_matches(local_hashes, false).scores;
            for (&worker, &score) in &scores {
                let held = hashes
                    .iter()
                    .take_while(|&&hash| self.holds(worker, ExternalSequenceBlockHash(hash)))
                    .count();
                if score as usize > held {
                    return Err(format!(
                        "{worker:?} scored {score} on {query:?} but holds {held} leading blocks"
                    ));
                }
            }
            Ok(scores)
        }

        fn scores(&self, query: &[u64]) -> FxHashMap<WorkerWithDpRank, u32> {
            self.checked_scores(query).unwrap()
        }
    }

    #[test]
    fn cache_churn_releases_evicted_branches() {
        let mut tree = RadixTree::new();
        tree.apply_event(create_store_event(1, 0, vec![1, 2, 3], None))
            .unwrap();
        for hash in [4, 5, 6, 7, 8] {
            for worker in [1, 2] {
                tree.apply_event(create_store_event(worker, hash, vec![1, 2, hash], None))
                    .unwrap();
            }
            let branch = Rc::downgrade(
                &tree.lookup[&WorkerWithDpRank::new(1, 0)][&ExternalSequenceBlockHash(hash * 100)],
            );
            if hash == 4 {
                // Splitting the parent moves its existing children to the suffix.
                tree.apply_event(create_store_event(1, hash, vec![1, 99], None))
                    .unwrap();
            }
            tree.apply_event(create_remove_event(1, hash + 1, vec![hash]))
                .unwrap();
            assert!(
                branch.upgrade().is_some(),
                "another worker still owns the branch"
            );
            match hash % 4 {
                0 => tree
                    .apply_event(create_remove_event(2, hash + 1, vec![hash]))
                    .unwrap(),
                1 => tree.remove_worker(2),
                2 => tree.remove_worker_dp_rank(2, 0),
                _ => tree.clear_all_blocks(2),
            }
            assert!(
                branch.upgrade().is_none(),
                "evicted branch is still retained"
            );
            assert_eq!(tree.edge_lengths_for_test(), vec![1, 1, 1, 1]);
            assert_eq!(tree.current_size(), if hash % 4 == 0 { 6 } else { 4 });
        }
    }

    #[test]
    fn removing_parent_block_releases_descendant_branches() {
        let worker1 = WorkerWithDpRank::new(1, 0);
        let worker2 = WorkerWithDpRank::new(2, 0);
        let mut tree = RadixTree::new();
        for blocks in [vec![1, 2, 3, 4], vec![1, 2, 3, 9]] {
            tree.apply_event(create_store_event(2, 0, blocks, None))
                .unwrap();
        }
        tree.apply_event(create_store_event(1, 0, vec![1, 2, 3], None))
            .unwrap();
        let old_branch = Rc::downgrade(&tree.lookup[&worker2][&ExternalSequenceBlockHash(400)]);
        for worker in [1, 2] {
            tree.apply_event(create_remove_event(worker, 1, vec![3]))
                .unwrap();
        }
        // Losing block 3 ends worker 2's coverage of both branches below it.
        assert!(old_branch.upgrade().is_none());
        assert_eq!(tree.tree_size_for_worker(worker2), Some(2));

        tree.apply_event(create_store_event(
            1,
            2,
            vec![3],
            Some(ExternalSequenceBlockHash(200)),
        ))
        .unwrap();
        tree.apply_event(create_store_event(
            1,
            3,
            vec![4],
            Some(ExternalSequenceBlockHash(300)),
        ))
        .unwrap();
        // Worker 2's block 4 was already dropped with its parent.
        assert!(matches!(
            tree.apply_event(create_remove_event(2, 3, vec![4])),
            Err(KvCacheEventError::BlockNotFound)
        ));

        let scores = tree.find_matches((1..=4).map(LocalBlockHash).collect(), false);
        assert_eq!(scores.scores.get(&worker1), Some(&4));
        assert_eq!(scores.scores.get(&worker2), Some(&2));
    }

    #[test]
    fn split_releases_unowned_suffix() {
        let mut tree = RadixTree::new();
        for worker in [1, 2] {
            tree.apply_event(create_store_event(worker, 0, vec![1, 2, 3], None))
                .unwrap();
        }
        tree.apply_event(create_remove_event(1, 1, vec![2]))
            .unwrap();
        tree.apply_event(create_remove_event(2, 1, vec![1]))
            .unwrap();
        assert_eq!(tree.edge_lengths_for_test(), vec![3]);

        tree.apply_event(create_store_event(
            1,
            2,
            vec![9],
            Some(ExternalSequenceBlockHash(100)),
        ))
        .unwrap();

        assert_eq!(tree.edge_lengths_for_test(), vec![1, 1]);
        assert_eq!(tree.current_size(), 2);
    }

    #[test]
    fn rejects_self_referencing_store() {
        let mut tree = RadixTree::new();
        tree.apply_event(create_store_event(0, 0, vec![1], None))
            .unwrap();
        let result = tree.apply_event(create_store_event(
            0,
            1,
            vec![1, 2],
            Some(ExternalSequenceBlockHash(100)),
        ));
        assert!(matches!(
            result,
            Err(KvCacheEventError::InvalidBlockSequence)
        ));
    }

    #[test]
    fn linear_tree_dumps_as_one_event() {
        let mut tree = RadixTree::new();
        tree.apply_event(make_store_event(0, &[1, 2, 3, 4]))
            .unwrap();

        assert_eq!(tree.edge_lengths_for_test(), vec![4]);
        assert_eq!(
            snapshot_events(tree.dump_tree_as_events()),
            vec![make_store_event(0, &[1, 2, 3, 4])]
        );
    }

    #[test]
    fn find_match_details_can_retain_kv_transfer_candidates() {
        let mut tree = RadixTree::new();
        tree.apply_event(make_store_event(7, &[11, 12])).unwrap();
        tree.apply_event(make_store_event(8, &[11, 12, 13]))
            .unwrap();

        let details = tree.find_match_details_with_options(
            vec![
                LocalBlockHash(11),
                LocalBlockHash(12),
                LocalBlockHash(13),
                LocalBlockHash(14),
            ],
            false,
            true,
        );

        let expected_hashes = compute_seq_hash_for_block(&[
            LocalBlockHash(11),
            LocalBlockHash(12),
            LocalBlockHash(13),
        ])
        .into_iter()
        .map(ExternalSequenceBlockHash)
        .collect::<Vec<_>>();

        let candidates = details.kv_transfer_candidates.unwrap();
        assert_eq!(candidates.block_hashes, expected_hashes);
        assert_eq!(
            candidates.owner_prefix_blocks,
            vec![
                (WorkerWithDpRank::new(7, 0).into(), 2),
                (WorkerWithDpRank::new(8, 0).into(), 3),
            ]
        );
    }

    #[test]
    fn batched_same_edge_removal_matches_serial_orderings() {
        fn tree_with_blocks() -> RadixTree {
            let mut tree = RadixTree::new();
            tree.apply_event(create_store_event(0, 0, vec![1, 2, 3, 4], None))
                .unwrap();
            tree
        }

        let mut serial = tree_with_blocks();
        serial
            .apply_event(create_remove_event(0, 1, vec![4]))
            .unwrap();
        serial
            .apply_event(create_remove_event(0, 2, vec![2]))
            .unwrap();
        let expected = snapshot_events(serial.dump_tree_as_events());

        for hashes in [vec![4, 2], vec![2, 4]] {
            let mut batched = tree_with_blocks();
            batched
                .apply_event(create_remove_event(0, 1, hashes))
                .unwrap();
            assert_eq!(snapshot_events(batched.dump_tree_as_events()), expected);
        }
    }

    #[test]
    fn batched_removal_preserves_mixed_nodes_duplicates_and_errors() {
        fn split_tree() -> RadixTree {
            let mut tree = RadixTree::new();
            tree.apply_event(create_store_event(0, 0, vec![1, 2, 3, 4], None))
                .unwrap();
            tree.apply_event(create_store_event(1, 0, vec![1, 2, 5], None))
                .unwrap();
            assert_eq!(tree.edge_lengths_for_test(), vec![1, 2, 2]);
            tree
        }

        let mut serial = split_tree();
        serial
            .apply_event(create_remove_event(0, 1, vec![4]))
            .unwrap();
        serial
            .apply_event(create_remove_event(0, 2, vec![2]))
            .unwrap();

        let mut batched = split_tree();
        batched
            .apply_event(create_remove_event(0, 1, vec![4, 2, 2]))
            .unwrap();
        assert_eq!(
            snapshot_events(batched.dump_tree_as_events()),
            snapshot_events(serial.dump_tree_as_events())
        );

        let mut with_missing = split_tree();
        assert_eq!(
            with_missing.apply_event(create_remove_event(0, 1, vec![999, 3, 3])),
            Err(KvCacheEventError::BlockNotFound)
        );
        let mut expected = split_tree();
        expected
            .apply_event(create_remove_event(0, 1, vec![3]))
            .unwrap();
        assert_eq!(
            snapshot_events(with_missing.dump_tree_as_events()),
            snapshot_events(expected.dump_tree_as_events())
        );
    }

    #[test]
    fn hashes_truncated_earlier_in_a_removal_are_not_missing() {
        fn two_root_tree() -> RadixTree {
            let mut tree = RadixTree::new();
            tree.apply_event(create_store_event(0, 0, vec![1, 2, 3, 4], None))
                .unwrap();
            tree.apply_event(create_store_event(0, 1, vec![10], None))
                .unwrap();
            tree
        }

        let mut expected = two_root_tree();
        expected
            .apply_event(create_remove_event(0, 2, vec![2]))
            .unwrap();
        expected
            .apply_event(create_remove_event(0, 3, vec![10]))
            .unwrap();
        let expected = snapshot_events(expected.dump_tree_as_events());

        // Removing 2 truncates 3 and 4 before they are listed, and 10 is
        // truncated after an unrelated miss has already been checked.
        let mut listed_later = two_root_tree();
        listed_later
            .apply_event(create_remove_event(0, 2, vec![2, 10, 4, 3]))
            .unwrap();
        assert_eq!(
            snapshot_events(listed_later.dump_tree_as_events()),
            expected
        );

        let mut with_missing = two_root_tree();
        assert_eq!(
            with_missing.apply_event(create_remove_event(0, 2, vec![2, 999, 10, 3, 10])),
            Err(KvCacheEventError::BlockNotFound)
        );
        assert_eq!(
            snapshot_events(with_missing.dump_tree_as_events()),
            expected
        );
    }

    #[test]
    fn compact_dump_preserves_order_and_replays() {
        let mut tree = RadixTree::new();
        tree.apply_event(make_store_event(1, &[1, 2, 3, 4, 5, 6]))
            .unwrap();
        tree.apply_event(make_store_event(2, &[1, 2, 3])).unwrap();
        tree.apply_event(crate::testing::make_store_event_with_parent(
            2,
            &[1, 2, 3],
            &[7, 8],
        ))
        .unwrap();

        let events = tree.dump_tree_as_events();
        let represented_blocks = events
            .iter()
            .map(|event| match &event.event.data {
                KvCacheEventData::Stored(store) => store.blocks.len(),
                _ => 0,
            })
            .sum::<usize>();
        assert_eq!(events.len(), 4);
        assert_eq!(represented_blocks, 11);
        assert_eq!(
            events
                .iter()
                .map(|event| event.event.event_id)
                .collect::<Vec<_>>(),
            (0..events.len() as u64).collect::<Vec<_>>()
        );

        let mut seen = HashSet::new();
        for event in &events {
            let KvCacheEventData::Stored(store) = &event.event.data else {
                panic!("tree dumps must contain only stored events");
            };
            if let Some(parent_hash) = store.parent_hash {
                assert!(
                    seen.contains(&(event.worker_id, event.event.dp_rank, parent_hash)),
                    "dump child appeared before its worker-specific parent"
                );
            }
            for block in &store.blocks {
                seen.insert((event.worker_id, event.event.dp_rank, block.block_hash));
            }
        }

        let mut restored = RadixTree::new();
        for event in events.clone() {
            restored.apply_event(event).unwrap();
        }
        assert_eq!(
            snapshot_events(restored.dump_tree_as_events()),
            snapshot_events(events.clone())
        );

        let mut uncompressed_events = Vec::new();
        let mut uncompressed_event_id = 0;
        for event in &events {
            let KvCacheEventData::Stored(store) = &event.event.data else {
                unreachable!();
            };
            let mut parent_hash = store.parent_hash;
            for block in &store.blocks {
                append_dump_events(
                    &mut uncompressed_events,
                    &mut uncompressed_event_id,
                    parent_hash,
                    &[(block.tokens_hash, block.block_hash)],
                    &[WorkerWithDpRank::new(event.worker_id, event.event.dp_rank)],
                    &[],
                );
                parent_hash = Some(block.block_hash);
            }
        }

        let compact = events;
        let uncompressed = uncompressed_events;
        assert!(
            serde_json::to_vec(&compact).unwrap().len()
                < serde_json::to_vec(&uncompressed).unwrap().len()
        );
    }

    /// Worker 1 holds `[1, 2, 3]` on a node it shares with worker 2, plus a child
    /// `[4, 5]` that only worker 1 holds; worker 2 also holds a child `[7]`. Removing block 2 for worker 1 leaves the
    /// shared node alive for worker 2.
    fn tree_after_mid_edge_removal_above_child() -> RadixTree {
        let mut tree = RadixTree::new();
        tree.apply_event(make_store_event(1, &[1, 2, 3])).unwrap();
        tree.apply_event(make_store_event(2, &[1, 2, 3])).unwrap();
        // Worker 2's branch makes `[1, 2, 3]` internal, so `[4, 5]` becomes a child
        // node instead of extending the leaf.
        tree.apply_event(make_store_event_with_parent(2, &[1, 2, 3], &[7]))
            .unwrap();
        tree.apply_event(make_store_event_with_parent(1, &[1, 2, 3], &[4, 5]))
            .unwrap();
        tree.apply_event(remove_event(1, 3, 0, vec![seq_hash(&[1, 2])]))
            .unwrap();
        tree
    }

    #[test]
    fn mid_edge_removal_invalidates_descendants_for_that_worker() {
        let worker1 = WorkerWithDpRank::new(1, 0);
        let worker2 = WorkerWithDpRank::new(2, 0);
        let mut tree = tree_after_mid_edge_removal_above_child();

        assert_eq!(tree.tree_size_for_worker(worker1), Some(1));
        assert_eq!(tree.tree_size_for_worker(worker2), Some(4));
        let scores = tree.find_matches((1..=5).map(LocalBlockHash).collect(), false);
        assert_eq!(scores.scores.get(&worker1), Some(&1));
        assert_eq!(scores.scores.get(&worker2), Some(&3));

        // A block below the removed one is no longer a valid store parent.
        assert!(matches!(
            tree.apply_event(make_store_event_with_parent(1, &[1, 2, 3, 4, 5], &[6])),
            Err(KvCacheEventError::ParentBlockNotFound)
        ));

        // Restoring only the removed blocks must not bring back `[4, 5]`.
        tree.apply_event(make_store_event_with_parent(1, &[1], &[2, 3]))
            .unwrap();
        let scores = tree.find_matches((1..=5).map(LocalBlockHash).collect(), false);
        assert_eq!(scores.scores.get(&worker1), Some(&3));
        assert_eq!(tree.tree_size_for_worker(worker1), Some(3));
    }

    #[test]
    fn mid_edge_removal_dump_has_worker_specific_parents_and_replays() {
        let tree = tree_after_mid_edge_removal_above_child();
        let events = tree.dump_tree_as_events();

        let mut seen = HashSet::new();
        for event in &events {
            let KvCacheEventData::Stored(store) = &event.event.data else {
                panic!("tree dumps must contain only stored events");
            };
            if let Some(parent_hash) = store.parent_hash {
                assert!(
                    seen.contains(&(event.worker_id, event.event.dp_rank, parent_hash)),
                    "dump emitted {event:?} without its worker-specific parent"
                );
            }
            for block in &store.blocks {
                seen.insert((event.worker_id, event.event.dp_rank, block.block_hash));
            }
        }

        // The replay may compress edges differently, so compare what it indexes.
        let mut restored = RadixTree::new();
        for event in events {
            restored.apply_event(event).unwrap();
        }
        for worker in [WorkerWithDpRank::new(1, 0), WorkerWithDpRank::new(2, 0)] {
            assert_eq!(
                restored.tree_size_for_worker(worker),
                tree.tree_size_for_worker(worker)
            );
        }
        for query in [vec![1, 2, 3, 4, 5], vec![1, 2, 3, 7]] {
            let query = query.into_iter().map(LocalBlockHash).collect::<Vec<_>>();
            assert_eq!(
                restored.find_matches(query.clone(), false).scores,
                tree.find_matches(query, false).scores
            );
        }
    }

    #[test]
    fn mid_edge_removal_in_one_event_skips_invalidated_descendant_hashes() {
        let worker1 = WorkerWithDpRank::new(1, 0);
        let mut tree = RadixTree::new();
        tree.apply_event(make_store_event(1, &[1, 2, 3])).unwrap();
        tree.apply_event(make_store_event(2, &[1, 2, 3])).unwrap();
        // Worker 2's branch makes `[1, 2, 3]` internal, so `[4, 5]` becomes a child
        // node instead of extending the leaf.
        tree.apply_event(make_store_event_with_parent(2, &[1, 2, 3], &[7]))
            .unwrap();
        tree.apply_event(make_store_event_with_parent(1, &[1, 2, 3], &[4, 5]))
            .unwrap();

        // Engines may report a parent before its descendants in one remove event.
        tree.apply_event(remove_event(
            1,
            3,
            0,
            vec![
                seq_hash(&[1, 2]),
                seq_hash(&[1, 2, 3, 4]),
                seq_hash(&[1, 2, 3, 4, 5]),
            ],
        ))
        .unwrap();
        assert_eq!(tree.tree_size_for_worker(worker1), Some(1));
    }

    #[test]
    fn split_keeps_lookup_entries_that_name_another_node() {
        let mut tree = ReferenceTree::default();
        for event in [
            make_store_event(3, &[1, 2, 3, 6000, 6001]),
            make_store_event_with_parent(3, &[1, 2, 3], &[4, 5, 6, 7, 8, 9, 10, 11, 12, 13]),
            make_store_event(1, &[1, 2, 3, 4]),
            remove_event(3, 0, 0, vec![seq_hash(&[1, 2, 3])]),
            make_store_event_with_parent(1, &[1, 2, 3, 4], &[5, 6, 7, 7000]),
            // Worker 1 leaves [1, 2, 3] without a full holder, which detaches its
            // subtree while worker 3 still holds bits there.
            remove_event(1, 0, 0, vec![seq_hash(&[1])]),
            // Worker 3 stores 2..=11 again on the live path.
            make_store_event_with_parent(3, &[1], &[2, 3, 4, 5]),
            make_store_event_with_parent(3, &[1, 2, 3, 4, 5], &[6, 7, 8, 9, 10, 11]),
            // Worker 1 splits detached nodes that still carry worker 3's stale bits.
            make_store_event_with_parent(
                1,
                &[1, 2, 3, 4, 5, 6],
                &[
                    7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 1000,
                ],
            ),
            make_store_event_with_parent(1, &(1..=10).collect::<Vec<_>>(), &[11, 12, 4000]),
            // Worker 3's removal must still reach the live node holding 11.
            remove_event(3, 0, 0, vec![seq_hash(&(1..=11).collect::<Vec<_>>())]),
        ] {
            tree.apply(event);
        }

        let scores = tree.scores(&(1..=11).collect::<Vec<_>>());
        assert_eq!(scores.get(&WorkerWithDpRank::new(3, 0)), Some(&10));
    }

    #[test]
    fn split_skips_workers_without_lookup() {
        let two_workers = (WorkerWithDpRank::new(1, 0), WorkerWithDpRank::new(2, 0));
        let two_ranks = (WorkerWithDpRank::new(7, 0), WorkerWithDpRank::new(7, 1));
        let clear: fn(&mut ReferenceTree, WorkerWithDpRank) = |tree, worker| {
            tree.apply(make_clear_event_with_dp_rank(
                worker.worker_id,
                worker.dp_rank,
            ))
        };
        let remove_worker: fn(&mut ReferenceTree, WorkerWithDpRank) =
            |tree, worker| tree.remove_worker(worker.worker_id);
        let clear_all_blocks: fn(&mut ReferenceTree, WorkerWithDpRank) =
            |tree, worker| tree.clear_all_blocks(worker.worker_id);

        for ((stale, splitter), drop_stale) in [
            (two_workers, clear),
            (two_ranks, clear),
            (two_workers, remove_worker),
            (two_workers, clear_all_blocks),
        ] {
            let mut tree = ReferenceTree::default();
            for (worker, event) in [
                (splitter, make_store_event(0, &[1, 2, 3, 4])),
                (
                    stale,
                    make_store_event(0, &[1, 2, 3, 4, 5, 4000, 4001, 4002]),
                ),
                (
                    splitter,
                    make_store_event_with_parent(0, &[1, 2], &[3, 4, 5, 6, 7, 8, 9, 10]),
                ),
                (
                    stale,
                    make_store_event_with_parent(0, &[1, 2], &[3, 4, 5, 6, 1000, 1001, 1002]),
                ),
                (splitter, remove_event(0, 0, 0, vec![seq_hash(&[1])])),
                (
                    splitter,
                    make_store_event_with_parent(0, &[1, 2, 3, 4, 5, 6], &[1000, 1001, 1002, 1003]),
                ),
                // Detaches everything below [1, 2]. Once `stale` stores those blocks
                // again on the live path, its lookup no longer names the detached
                // [1000, ..] node that still carries its bits.
                (stale, remove_event(0, 0, 0, vec![seq_hash(&[1, 2])])),
                (stale, make_store_event(0, &[1, 2, 3, 4, 5, 6])),
                (
                    stale,
                    make_store_event_with_parent(0, &[1, 2], &[3, 4, 5, 6, 1000, 1001, 1002]),
                ),
            ] {
                tree.apply(on(worker, event));
            }
            drop_stale(&mut tree, stale);
            // Splits the detached node, which still carries bits for `stale`.
            tree.apply(on(
                splitter,
                make_store_event_with_parent(0, &[1, 2, 3, 4, 5, 6, 1000], &[1001, 5000]),
            ));

            assert_eq!(tree.tree.tree_size_for_worker(stale).unwrap_or(0), 0);
            assert!(
                tree.scores(&[1, 2, 3, 4, 5, 6, 1000, 1001, 5000])
                    .is_empty()
            );
            tree.apply(on(stale, make_store_event(0, &[1, 2, 3])));
            assert_eq!(
                tree.scores(&[1, 2, 3, 4]),
                FxHashMap::from_iter([(stale, 3)])
            );
        }
    }

    #[test]
    fn random_events_never_overcount() {
        let workers = [
            WorkerWithDpRank::new(1, 0),
            WorkerWithDpRank::new(1, 1),
            WorkerWithDpRank::new(2, 0),
            WorkerWithDpRank::new(3, 0),
        ];
        for seed in 0..32 {
            let mut rng = fastrand::Rng::with_seed(seed);
            // Each document shares a prefix with an earlier one, so stores split
            // and extend edges, and holes detach subtrees.
            let mut docs = vec![(1..=24).collect::<Vec<u64>>()];
            for doc_id in 1..10 {
                let parent = &docs[rng.usize(..docs.len())];
                let mut doc = parent[..rng.usize(1..parent.len())].to_vec();
                doc.extend((0..rng.u64(1..=12)).map(|i| 1000 * doc_id + i));
                docs.push(doc);
            }
            let doc_hashes = docs
                .iter()
                .map(|doc| {
                    let local_hashes = doc.iter().copied().map(LocalBlockHash).collect::<Vec<_>>();
                    compute_seq_hash_for_block(&local_hashes)
                        .into_iter()
                        .map(ExternalSequenceBlockHash)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();

            let mut tree = ReferenceTree::default();
            for step in 0..2000 {
                let worker = workers[rng.usize(..workers.len())];
                let doc_id = rng.usize(..docs.len());
                let (doc, hashes) = (&docs[doc_id], &doc_hashes[doc_id]);
                let held = (0..doc.len())
                    .filter(|&pos| tree.holds(worker, hashes[pos]))
                    .collect::<Vec<_>>();
                match rng.u32(..100) {
                    0..45 => {
                        let starts = (0..doc.len())
                            .filter(|&pos| pos == 0 || tree.holds(worker, hashes[pos - 1]))
                            .collect::<Vec<_>>();
                        let start = starts[rng.usize(..starts.len())];
                        let end = rng.usize(start + 1..=doc.len());
                        let event =
                            make_store_event_with_parent(0, &doc[..start], &doc[start..end]);
                        tree.apply(on(worker, event));
                    }
                    45..75 if !held.is_empty() => {
                        let pos = held[rng.usize(..held.len())];
                        tree.apply(on(worker, remove_event(0, 0, 0, vec![hashes[pos]])));
                    }
                    // Evict a held run tail-first, as an engine frees a sequence.
                    75..95 if !held.is_empty() => {
                        let from = held[rng.usize(..held.len())];
                        let run = held.iter().rev().take_while(|&&pos| pos >= from);
                        let event = remove_event(0, 0, 0, run.map(|&pos| hashes[pos]).collect());
                        tree.apply(on(worker, event));
                    }
                    95..98 => tree.apply(make_clear_event_with_dp_rank(
                        worker.worker_id,
                        worker.dp_rank,
                    )),
                    98 => tree.remove_worker(worker.worker_id),
                    99 => tree.clear_all_blocks(worker.worker_id),
                    _ => continue,
                }
                for doc in &docs {
                    if let Err(overcount) = tree.checked_scores(doc) {
                        panic!("seed {seed} step {step}: {overcount}");
                    }
                }
                if step % 50 == 0 {
                    assert_dump_replays(
                        &tree.tree,
                        &workers,
                        &docs,
                        &format!("seed {seed} step {step}"),
                    );
                }
            }
        }
    }

    /// Replays `tree`'s dump into a new tree and checks that every event has its
    /// worker-specific parent and that the replay indexes the same blocks.
    fn assert_dump_replays(
        tree: &RadixTree,
        workers: &[WorkerWithDpRank],
        queries: &[Vec<u64>],
        context: &str,
    ) {
        let mut restored = RadixTree::new();
        for event in tree.dump_tree_as_events() {
            if let Err(error) = restored.apply_event(event.clone()) {
                panic!("{context}: replaying {event:?} failed with {error:?}");
            }
        }
        for &worker in workers {
            assert_eq!(
                restored.tree_size_for_worker(worker).unwrap_or(0),
                tree.tree_size_for_worker(worker).unwrap_or(0),
                "{context}: {worker:?} indexes a different number of blocks after replay"
            );
        }
        for query in queries {
            let query = query
                .iter()
                .copied()
                .map(LocalBlockHash)
                .collect::<Vec<_>>();
            assert_eq!(
                restored.find_matches(query.clone(), false).scores,
                tree.find_matches(query, false).scores,
                "{context}: scores differ after replay"
            );
        }
    }
}
