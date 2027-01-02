// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::VecDeque;
use std::sync::Arc;
use std::thread::JoinHandle;

use dynamo_tokens::SequenceHash;
use parking_lot::{Mutex, RwLock};
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};

use crate::cleanup::{self, CleanableNode, CleanupGuard, CleanupState};
use dynamo_router_protocol::worker::WorkerWithDpRank;

type SharedNode = Arc<RwLock<PromptTrieNode>>;

#[derive(Debug, Default)]
pub(super) struct PromptTrieNode {
    edge: Vec<SequenceHash>,
    worker_cutoffs: FxHashMap<WorkerWithDpRank, usize>,
    full_edge_workers: FxHashSet<WorkerWithDpRank>,
    children: FxHashMap<SequenceHash, SharedNode>,
}

impl PromptTrieNode {
    fn full_edge_workers_for(worker: WorkerWithDpRank) -> FxHashSet<WorkerWithDpRank> {
        let mut full_edge_workers = FxHashSet::with_capacity_and_hasher(1, FxBuildHasher);
        full_edge_workers.insert(worker);
        full_edge_workers
    }

    fn current_cutoff(&self, worker: WorkerWithDpRank) -> usize {
        if self.full_edge_workers.contains(&worker) {
            self.edge.len()
        } else {
            self.worker_cutoffs.get(&worker).copied().unwrap_or(0)
        }
    }

    fn covers_pos(&self, worker: WorkerWithDpRank, pos: usize) -> bool {
        self.full_edge_workers.contains(&worker)
            || matches!(self.worker_cutoffs.get(&worker), Some(&cutoff) if pos < cutoff)
    }

    fn clear_children_if_unreachable(&mut self) {
        if self.full_edge_workers.is_empty() {
            self.children.clear();
        }
    }

    fn drop_worker(&mut self, worker: WorkerWithDpRank) {
        self.full_edge_workers.remove(&worker);
        self.worker_cutoffs.remove(&worker);
        self.clear_children_if_unreachable();
    }

    fn promote_to_full(&mut self, worker: WorkerWithDpRank) {
        if !self.full_edge_workers.contains(&worker) {
            self.worker_cutoffs.remove(&worker);
            self.full_edge_workers.insert(worker);
        }
    }

    fn extend_worker_to(&mut self, worker: WorkerWithDpRank, end: usize) {
        debug_assert!(end > 0 && end <= self.edge.len());
        if end == self.edge.len() {
            self.promote_to_full(worker);
            return;
        }
        if self.full_edge_workers.contains(&worker) {
            return;
        }
        self.worker_cutoffs
            .entry(worker)
            .and_modify(|cutoff| *cutoff = (*cutoff).max(end))
            .or_insert(end);
    }

    fn truncate_worker_at(&mut self, worker: WorkerWithDpRank, pos: usize) {
        let current_cutoff = self.current_cutoff(worker);
        if pos >= current_cutoff {
            return;
        }

        if pos == 0 {
            self.drop_worker(worker);
        } else {
            self.full_edge_workers.remove(&worker);
            self.worker_cutoffs.insert(worker, pos);
            self.clear_children_if_unreachable();
        }
    }

    #[cfg(test)]
    pub(super) fn has_child(&self, first_hash: SequenceHash) -> bool {
        self.children.contains_key(&first_hash)
    }

    #[cfg(any(test, feature = "testing"))]
    fn live_children(&self) -> Vec<SharedNode> {
        self.children
            .values()
            .filter(|child| {
                let guard = child.read();
                guard.has_any_workers() || !guard.children.is_empty()
            })
            .cloned()
            .collect()
    }
}

impl CleanableNode for PromptTrieNode {
    type ChildKey = SequenceHash;

    fn has_any_workers(&self) -> bool {
        !self.full_edge_workers.is_empty() || !self.worker_cutoffs.is_empty()
    }

    fn children(&self) -> &FxHashMap<SequenceHash, SharedNode> {
        &self.children
    }

    fn remove_child(&mut self, key: &SequenceHash) {
        self.children.remove(key);
    }
}

/// The nodes a query's path visits, each with how many of the query's blocks its edge
/// matches, from [`PromptMembershipTrie::overlap_path`].
pub(super) struct OverlapPath(Vec<(SharedNode, usize)>);

impl OverlapPath {
    /// `worker`'s entry in [`PromptMembershipTrie::compute_overlap_depths`].
    pub(super) fn depth_for(&self, worker: WorkerWithDpRank) -> usize {
        let mut depth = 0usize;
        for (node, edge_match_len) in &self.0 {
            let guard = node.read();
            if !guard.full_edge_workers.contains(&worker) {
                let cutoff = guard.worker_cutoffs.get(&worker).copied().unwrap_or(0);
                return depth + cutoff.min(*edge_match_len);
            }
            depth += edge_match_len;
        }
        depth
    }
}

#[derive(Default)]
pub(super) struct PromptMembershipTrie {
    root: SharedNode,
    cleanup: Arc<CleanupState>,
    sweeper: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for PromptMembershipTrie {
    fn drop(&mut self) {
        // A running sweep holds node references, so join it before draining the trie.
        if let Some(sweeper) = self.sweeper.get_mut().take() {
            let _ = sweeper.join();
        }
        let mut stack: Vec<SharedNode> = Vec::new();
        {
            let mut root = self.root.write();
            stack.extend(root.children.drain().map(|(_, child)| child));
        }

        while let Some(node) = stack.pop() {
            if let Ok(rwlock) = Arc::try_unwrap(node) {
                let mut inner = rwlock.into_inner();
                stack.extend(inner.children.drain().map(|(_, child)| child));
            }
        }
    }
}

impl PromptMembershipTrie {
    /// Start the stale-child sweep on its own thread if the throttle interval has elapsed.
    ///
    /// Safe to call from any write path; it returns without waiting for the sweep.
    /// The sweep walks the whole trie, and callers include the replica-sync task and paths that hold a worker slot lock.
    /// Nothing happens until [`CLEANUP_INTERVAL_MS`](crate::cleanup::CLEANUP_INTERVAL_MS) has passed since the last completion, and only one sweep runs at a time.
    pub(super) fn maybe_cleanup(&self) {
        if !self.cleanup.try_schedule() {
            return;
        }
        // Held across the spawn so a later sweep's handle cannot be overwritten by this one.
        let mut sweeper = self.sweeper.lock();
        let root = Arc::clone(&self.root);
        let state = Arc::clone(&self.cleanup);
        let spawned = std::thread::Builder::new()
            .name("prompt-trie-sweep".to_string())
            .spawn(move || {
                let mut guard = CleanupGuard::new(&state);
                cleanup::sweep_stale_children(&root);
                // Release the trie before the next sweep can be scheduled and replace this handle.
                drop(root);
                guard.mark_completed();
            });
        self.record_sweep_spawn(&mut sweeper, spawned);
    }

    /// Keep the handle of a started sweep, or release the schedule if the thread did not start.
    fn record_sweep_spawn(
        &self,
        sweeper: &mut Option<JoinHandle<()>>,
        spawned: std::io::Result<JoinHandle<()>>,
    ) {
        match spawned {
            Ok(handle) => *sweeper = Some(handle),
            Err(error) => {
                tracing::warn!(%error, "Failed to spawn the prompt trie sweep thread");
                // Count the attempt so the spawn is retried once per interval, not on every write.
                CleanupGuard::new(&self.cleanup).mark_completed();
            }
        }
    }

    fn split_node(node: &mut PromptTrieNode, pos: usize) {
        debug_assert!(pos > 0 && pos < node.edge.len());

        let suffix_edge = node.edge.split_off(pos);
        let suffix_first_hash = suffix_edge[0];

        let mut suffix_full =
            FxHashSet::with_capacity_and_hasher(node.full_edge_workers.len(), FxBuildHasher);
        let mut suffix_cutoffs =
            FxHashMap::with_capacity_and_hasher(node.worker_cutoffs.len(), FxBuildHasher);
        let mut to_promote = Vec::with_capacity(node.worker_cutoffs.len());

        for &worker in &node.full_edge_workers {
            suffix_full.insert(worker);
        }

        for (&worker, &cutoff) in &node.worker_cutoffs {
            if cutoff >= pos {
                to_promote.push(worker);
                let suffix_cutoff = cutoff - pos;
                if suffix_cutoff > 0 {
                    suffix_cutoffs.insert(worker, suffix_cutoff);
                }
            }
        }

        for worker in to_promote {
            node.worker_cutoffs.remove(&worker);
            node.full_edge_workers.insert(worker);
        }

        let suffix_children = std::mem::take(&mut node.children);
        let suffix = Arc::new(RwLock::new(PromptTrieNode {
            edge: suffix_edge,
            worker_cutoffs: suffix_cutoffs,
            full_edge_workers: suffix_full,
            children: suffix_children,
        }));
        node.children.insert(suffix_first_hash, suffix);
    }

    fn matching_prefix_len(edge: &[SequenceHash], path: &[SequenceHash]) -> usize {
        edge.iter()
            .zip(path)
            .take_while(|(edge_hash, path_hash)| edge_hash == path_hash)
            .count()
    }

    fn new_path_node(worker: WorkerWithDpRank, edge: Vec<SequenceHash>) -> SharedNode {
        debug_assert!(!edge.is_empty());
        Arc::new(RwLock::new(PromptTrieNode {
            edge,
            worker_cutoffs: FxHashMap::default(),
            full_edge_workers: PromptTrieNode::full_edge_workers_for(worker),
            children: FxHashMap::default(),
        }))
    }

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

        let mut current = self.root.read().children.get(&path[0]).cloned();
        if current.is_none() {
            let mut root = self.root.write();
            current = root.children.get(&path[0]).cloned();
            if current.is_none() {
                if new_suffix_start != 0 {
                    tracing::warn!(
                        ?worker,
                        new_suffix_start,
                        "prompt store prefix is missing from the trie"
                    );
                    return;
                }
                root.children
                    .insert(path[0], Self::new_path_node(worker, path.to_vec()));
                return;
            }
        }
        let mut current = current.expect("root child was inserted or observed");

        let mut path_pos = 0;
        loop {
            let mut node = current.write();
            let remaining = &path[path_pos..];
            let edge_len = node.edge.len();
            let match_len = Self::matching_prefix_len(&node.edge, remaining);
            if match_len == 0 {
                tracing::warn!(?worker, path_pos, "prompt trie path changed during store");
                return;
            }

            let existing_prefix_len = new_suffix_start.saturating_sub(path_pos).min(match_len);
            if existing_prefix_len > 0 && !node.covers_pos(worker, existing_prefix_len - 1) {
                tracing::warn!(
                    ?worker,
                    path_pos,
                    existing_prefix_len,
                    "worker no longer covers the prompt store prefix"
                );
                return;
            }

            let path_ends = match_len == remaining.len();
            let edge_ends = match_len == edge_len;
            if !edge_ends {
                if path_ends {
                    if path_pos + match_len > new_suffix_start {
                        node.extend_worker_to(worker, match_len);
                    }
                    return;
                }

                if path_pos + match_len < new_suffix_start {
                    tracing::warn!(
                        ?worker,
                        path_pos,
                        match_len,
                        new_suffix_start,
                        "prompt store diverged inside its existing prefix"
                    );
                    return;
                }

                Self::split_node(&mut node, match_len);
                if path_pos + match_len > new_suffix_start {
                    node.promote_to_full(worker);
                }
                let tail = &remaining[match_len..];
                debug_assert!(!tail.is_empty());
                node.children
                    .insert(tail[0], Self::new_path_node(worker, tail.to_vec()));
                return;
            }

            if path_pos + edge_len > new_suffix_start {
                node.promote_to_full(worker);
            }
            path_pos += edge_len;
            if path_pos == path.len() {
                return;
            }

            let next_hash = path[path_pos];
            let next = match node.children.get(&next_hash).cloned() {
                Some(next) => next,
                None => {
                    if path_pos < new_suffix_start {
                        tracing::warn!(
                            ?worker,
                            path_pos,
                            new_suffix_start,
                            "prompt store prefix is missing from the trie"
                        );
                        return;
                    }
                    node.children.insert(
                        next_hash,
                        Self::new_path_node(worker, path[path_pos..].to_vec()),
                    );
                    return;
                }
            };
            drop(node);
            current = next;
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

        let mut current = {
            let root = self.root.read();
            let Some(node) = root.children.get(&path[0]).cloned() else {
                return;
            };
            node
        };
        let mut path_pos = 0;

        loop {
            let mut node = current.write();
            let remaining = &path[path_pos..];
            let edge_len = node.edge.len();
            let match_len = Self::matching_prefix_len(&node.edge, remaining);
            if match_len == 0 || (match_len < edge_len && match_len < remaining.len()) {
                tracing::warn!(?worker, path_pos, "prompt removal path is missing");
                return;
            }

            if path_pos + edge_len <= remove_from {
                if match_len != edge_len {
                    tracing::warn!(?worker, path_pos, "prompt removal prefix is missing");
                    return;
                }
                path_pos += edge_len;
                let Some(next) = node.children.get(&path[path_pos]).cloned() else {
                    return;
                };
                drop(node);
                current = next;
                continue;
            }

            let local_remove_from = remove_from.saturating_sub(path_pos);
            debug_assert!(local_remove_from < match_len);
            node.truncate_worker_at(worker, local_remove_from);

            if match_len == remaining.len() {
                return;
            }
            debug_assert_eq!(match_len, node.edge.len());
            path_pos += match_len;
            let Some(next) = node.children.get(&path[path_pos]).cloned() else {
                return;
            };
            drop(node);
            current = next;
        }
    }

    pub(super) fn remove_worker(&self, worker: WorkerWithDpRank) {
        let mut nodes = {
            let root = self.root.read();
            VecDeque::from_iter(root.children.values().cloned())
        };
        while let Some(node) = nodes.pop_front() {
            let mut guard = node.write();
            guard.drop_worker(worker);
            nodes.extend(guard.children.values().cloned());
        }
    }

    pub(super) fn compute_overlap_depths(
        &self,
        query: Option<&[SequenceHash]>,
    ) -> FxHashMap<WorkerWithDpRank, usize> {
        let Some(query) = query else {
            return FxHashMap::default();
        };
        if query.is_empty() {
            return FxHashMap::default();
        }

        let mut matched_depth = FxHashMap::default();
        let mut active = FxHashSet::default();
        let mut active_count = 0usize;
        let mut query_pos = 0usize;
        let mut depth = 0usize;
        let mut first_node = true;

        let mut next_child = {
            let root = self.root.read();
            root.children.get(&query[0]).cloned()
        };

        loop {
            if query_pos >= query.len() {
                break;
            }

            let Some(child) = next_child.take() else {
                break;
            };

            let edge_len;
            let edge_match_len;
            {
                let guard = child.read();
                edge_len = guard.edge.len();
                let walk_len = edge_len.min(query.len() - query_pos);

                let mut match_len = 1usize;
                for i in 1..walk_len {
                    if guard.edge[i] != query[query_pos + i] {
                        break;
                    }
                    match_len += 1;
                }
                edge_match_len = match_len;

                let prev_depth = depth;
                if first_node {
                    matched_depth
                        .reserve(guard.full_edge_workers.len() + guard.worker_cutoffs.len());
                    active = guard.full_edge_workers.clone();
                    active_count = active.len();
                    for (&worker, &cutoff) in &guard.worker_cutoffs {
                        let contribution = cutoff.min(edge_match_len);
                        if contribution > 0 {
                            matched_depth.insert(worker, contribution);
                        }
                    }
                    first_node = false;
                } else if !guard.worker_cutoffs.is_empty() {
                    active.retain(|worker| {
                        if guard.full_edge_workers.contains(worker) {
                            true
                        } else if let Some(&cutoff) = guard.worker_cutoffs.get(worker) {
                            matched_depth.insert(*worker, prev_depth + cutoff.min(edge_match_len));
                            false
                        } else {
                            matched_depth.insert(*worker, prev_depth);
                            false
                        }
                    });
                    active_count = active.len();
                } else {
                    let full_count = guard.full_edge_workers.len();
                    if full_count != active_count {
                        active.retain(|worker| {
                            if guard.full_edge_workers.contains(worker) {
                                true
                            } else {
                                matched_depth.insert(*worker, prev_depth);
                                false
                            }
                        });
                        active_count = active.len();
                    }
                }

                next_child = if edge_match_len == edge_len
                    && active_count > 0
                    && query_pos + edge_match_len < query.len()
                {
                    guard
                        .children
                        .get(&query[query_pos + edge_match_len])
                        .cloned()
                } else {
                    None
                };
            }

            if active_count == 0 {
                break;
            }

            depth += edge_match_len;
            if edge_match_len < edge_len {
                break;
            }
            query_pos += edge_match_len;
        }

        for worker in active {
            matched_depth.insert(worker, depth);
        }

        matched_depth
    }

    /// `worker`'s entry in [`Self::compute_overlap_depths`], walking only the query's path.
    pub(super) fn overlap_depth_for(
        &self,
        query: &[SequenceHash],
        worker: WorkerWithDpRank,
    ) -> usize {
        let mut depth = 0usize;
        let mut next_child = query
            .first()
            .and_then(|first| self.root.read().children.get(first).cloned());
        while let Some(child) = next_child.take() {
            let guard = child.read();
            let edge_match_len = Self::matching_prefix_len(&guard.edge, &query[depth..]);
            if !guard.full_edge_workers.contains(&worker) {
                let cutoff = guard.worker_cutoffs.get(&worker).copied().unwrap_or(0);
                return depth + cutoff.min(edge_match_len);
            }
            depth += edge_match_len;
            if edge_match_len < guard.edge.len() || depth == query.len() {
                break;
            }
            next_child = guard.children.get(&query[depth]).cloned();
        }
        depth
    }

    /// The nodes `query`'s path visits, for reading several workers' overlap depths while
    /// matching each edge against the query once.
    pub(super) fn overlap_path(&self, query: &[SequenceHash]) -> OverlapPath {
        let mut nodes = Vec::new();
        let Some(first) = query.first() else {
            return OverlapPath(nodes);
        };
        let mut next_child = self.root.read().children.get(first).cloned();
        let mut query_pos = 0usize;
        while let Some(child) = next_child.take() {
            let guard = child.read();
            let edge_match_len = Self::matching_prefix_len(&guard.edge, &query[query_pos..]);
            query_pos += edge_match_len;
            if edge_match_len == guard.edge.len() && query_pos < query.len() {
                next_child = guard.children.get(&query[query_pos]).cloned();
            }
            drop(guard);
            nodes.push((child, edge_match_len));
        }
        OverlapPath(nodes)
    }

    #[cfg(test)]
    pub(super) fn worker_hashes(&self) -> FxHashMap<WorkerWithDpRank, FxHashSet<SequenceHash>> {
        let mut worker_hashes = FxHashMap::default();
        let mut stack = vec![self.root.clone()];

        while let Some(node) = stack.pop() {
            let guard = node.read();
            for &worker in &guard.full_edge_workers {
                worker_hashes
                    .entry(worker)
                    .or_insert_with(FxHashSet::default)
                    .extend(guard.edge.iter().copied());
            }
            for (&worker, &cutoff) in &guard.worker_cutoffs {
                worker_hashes
                    .entry(worker)
                    .or_insert_with(FxHashSet::default)
                    .extend(guard.edge[..cutoff].iter().copied());
            }
            stack.extend(guard.children.values().cloned());
        }

        worker_hashes
    }

    #[cfg(any(test, feature = "testing"))]
    pub(super) fn is_empty(&self) -> bool {
        let root = self.root.read();
        root.live_children().is_empty()
    }

    #[cfg(test)]
    pub(super) fn make_cleanup_due(&mut self) {
        Arc::get_mut(&mut self.cleanup)
            .expect("no sweep thread holds the cleanup state")
            .make_due();
    }

    #[cfg(test)]
    pub(super) fn root_child(&self, first_hash: SequenceHash) -> Option<SharedNode> {
        self.root.read().children.get(&first_hash).cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expected_depths(
        prompts_by_worker: &FxHashMap<WorkerWithDpRank, Vec<Vec<SequenceHash>>>,
        query: &[SequenceHash],
    ) -> FxHashMap<WorkerWithDpRank, usize> {
        prompts_by_worker
            .iter()
            .filter_map(|(&worker, prompts)| {
                let depth = prompts
                    .iter()
                    .map(|prompt| PromptMembershipTrie::matching_prefix_len(prompt, query))
                    .max()
                    .unwrap_or(0);
                (depth > 0).then_some((worker, depth))
            })
            .collect()
    }

    fn worker(worker_id: u64, dp_rank: u32) -> WorkerWithDpRank {
        WorkerWithDpRank::new(worker_id, dp_rank)
    }

    #[test]
    fn full_path_continuations_extend_and_trim() {
        let trie = PromptMembershipTrie::default();
        let worker = worker(1, 0);

        trie.store_path(worker, &[1, 2, 3], 0);
        trie.store_path(worker, &[1, 2, 3, 4, 5], 3);

        assert_eq!(
            trie.compute_overlap_depths(Some(&[1, 2, 3, 4, 5])),
            FxHashMap::from_iter([(worker, 5)]),
        );

        trie.remove_path(worker, &[1, 2, 3, 4, 5], 3);
        assert_eq!(
            trie.compute_overlap_depths(Some(&[1, 2, 3, 4, 5])),
            FxHashMap::from_iter([(worker, 3)]),
        );
    }

    #[test]
    fn branching_continuations_across_workers_match_expected_depths() {
        let trie = PromptMembershipTrie::default();
        let worker_a = worker(1, 0);
        let worker_b = worker(2, 0);

        trie.store_path(worker_a, &[1, 2, 3, 4], 0);
        trie.store_path(worker_b, &[1, 2, 5], 0);

        assert_eq!(
            trie.compute_overlap_depths(Some(&[1, 2, 3, 4])),
            FxHashMap::from_iter([(worker_a, 4), (worker_b, 2)]),
        );
        assert_eq!(
            trie.compute_overlap_depths(Some(&[1, 2, 5])),
            FxHashMap::from_iter([(worker_a, 2), (worker_b, 3)]),
        );
    }

    #[test]
    fn partial_suffix_removal_keeps_prefix() {
        let trie = PromptMembershipTrie::default();
        let worker = worker(1, 0);

        trie.store_path(worker, &[1, 2, 3, 4, 5], 0);
        trie.remove_path(worker, &[1, 2, 3, 4, 5], 2);

        assert_eq!(
            trie.compute_overlap_depths(Some(&[1, 2, 3, 4, 5])),
            FxHashMap::from_iter([(worker, 2)]),
        );
    }

    #[test]
    fn remove_worker_preserves_other_workers() {
        let trie = PromptMembershipTrie::default();
        let worker_a = worker(1, 0);
        let worker_b = worker(2, 0);

        trie.store_path(worker_a, &[1, 2, 3], 0);
        trie.store_path(worker_b, &[1, 2, 3], 0);

        trie.remove_worker(worker_a);

        assert_eq!(
            trie.compute_overlap_depths(Some(&[1, 2, 3])),
            FxHashMap::from_iter([(worker_b, 3)]),
        );
    }

    #[test]
    fn clear_worker_state_then_reuse_starts_empty() {
        let trie = PromptMembershipTrie::default();
        let worker = worker(1, 0);

        trie.store_path(worker, &[1, 2, 3], 0);
        trie.remove_worker(worker);
        assert!(trie.compute_overlap_depths(Some(&[1, 2, 3])).is_empty());

        trie.store_path(worker, &[1, 2], 0);
        assert_eq!(
            trie.compute_overlap_depths(Some(&[1, 2, 3])),
            FxHashMap::from_iter([(worker, 2)]),
        );
    }

    #[test]
    fn redundant_batched_remove_is_idempotent() {
        let trie = PromptMembershipTrie::default();
        let worker = worker(1, 0);

        trie.store_path(worker, &[1, 2, 3, 4], 0);
        trie.remove_path(worker, &[1, 2, 3, 4], 1);
        trie.remove_path(worker, &[1, 2, 3, 4], 1);

        assert_eq!(
            trie.compute_overlap_depths(Some(&[1, 2, 3, 4])),
            FxHashMap::from_iter([(worker, 1)]),
        );
    }

    #[test]
    fn path_ending_inside_another_workers_edge_uses_a_cutoff() {
        let trie = PromptMembershipTrie::default();
        let worker_a = worker(1, 0);
        let worker_b = worker(2, 0);

        trie.store_path(worker_a, &[1, 2, 3, 4], 0);
        trie.store_path(worker_b, &[1, 2], 0);

        assert_eq!(
            trie.compute_overlap_depths(Some(&[1, 2, 3, 4])),
            FxHashMap::from_iter([(worker_a, 4), (worker_b, 2)]),
        );
    }

    #[test]
    fn full_path_mutation_follows_suffix_after_a_split() {
        let trie = PromptMembershipTrie::default();
        let worker_a = worker(1, 0);
        let worker_b = worker(2, 0);

        trie.store_path(worker_a, &[1, 2, 3, 4], 0);
        trie.store_path(worker_b, &[1, 2, 5], 0);
        trie.remove_path(worker_a, &[1, 2, 3, 4], 2);
        assert_eq!(
            trie.compute_overlap_depths(Some(&[1, 2, 3, 4])),
            FxHashMap::from_iter([(worker_a, 2), (worker_b, 2)]),
        );

        trie.store_path(worker_a, &[1, 2, 3, 4], 2);
        assert_eq!(
            trie.compute_overlap_depths(Some(&[1, 2, 3, 4])),
            FxHashMap::from_iter([(worker_a, 4), (worker_b, 2)]),
        );
    }

    #[test]
    fn split_translates_worker_cutoffs_before_at_and_after_boundary() {
        let before = worker(1, 0);
        let at = worker(2, 0);
        let after = worker(3, 0);
        let full = worker(4, 0);
        let mut node = PromptTrieNode {
            edge: vec![1, 2, 3, 4],
            worker_cutoffs: FxHashMap::from_iter([(before, 1), (at, 2), (after, 3)]),
            full_edge_workers: PromptTrieNode::full_edge_workers_for(full),
            children: FxHashMap::default(),
        };

        PromptMembershipTrie::split_node(&mut node, 2);
        assert_eq!(node.current_cutoff(before), 1);
        assert_eq!(node.current_cutoff(at), 2);
        assert_eq!(node.current_cutoff(after), 2);
        assert_eq!(node.current_cutoff(full), 2);

        let suffix = node.children.get(&3).expect("split suffix").read();
        assert_eq!(suffix.current_cutoff(before), 0);
        assert_eq!(suffix.current_cutoff(at), 0);
        assert_eq!(suffix.current_cutoff(after), 1);
        assert_eq!(suffix.current_cutoff(full), 2);
    }

    #[test]
    fn randomized_prefix_union_matches_naive_model() {
        let trie = PromptMembershipTrie::default();
        let workers = [worker(1, 0), worker(2, 0), worker(2, 1)];
        // Every hash denotes exactly one lineage position. Shared prefixes
        // reuse hashes; branches and unrelated roots use distinct hashes.
        // Prompts that end inside another prompt's edge leave partial coverage.
        let prompts = [
            vec![1, 2, 3, 4],
            vec![1, 2, 3, 5],
            vec![1, 2, 6],
            vec![1, 7],
            vec![1, 2],
            vec![8, 9, 10],
            vec![8, 9, 11],
            vec![8],
            vec![12],
        ];
        let mut active: FxHashMap<WorkerWithDpRank, Vec<Vec<SequenceHash>>> = FxHashMap::default();
        let mut counts: FxHashMap<WorkerWithDpRank, FxHashMap<SequenceHash, usize>> =
            FxHashMap::default();
        let mut seed = 42_u64;

        for step in 0..5_000 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let worker = workers[(seed as usize) % workers.len()];
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);

            if step % 211 == 0 {
                trie.remove_worker(worker);
                active.remove(&worker);
                counts.remove(&worker);
            } else if seed & 1 == 0
                || active
                    .get(&worker)
                    .is_none_or(|requests| requests.is_empty())
            {
                let prompt = prompts[((seed >> 8) as usize) % prompts.len()].clone();
                let worker_counts = counts.entry(worker).or_default();
                let new_suffix_start = prompt
                    .iter()
                    .position(|hash| !worker_counts.contains_key(hash));
                for &hash in &prompt {
                    *worker_counts.entry(hash).or_default() += 1;
                }
                active.entry(worker).or_default().push(prompt.clone());
                if let Some(new_suffix_start) = new_suffix_start {
                    trie.store_path(worker, &prompt, new_suffix_start);
                }
            } else {
                let requests = active.get_mut(&worker).expect("worker has active prompts");
                let request_idx = ((seed >> 8) as usize) % requests.len();
                let prompt = requests.swap_remove(request_idx);
                let worker_counts = counts.get_mut(&worker).expect("worker has counts");
                let remove_from = prompt
                    .iter()
                    .position(|hash| worker_counts.get(hash) == Some(&1));
                for &hash in &prompt {
                    let count = worker_counts
                        .get_mut(&hash)
                        .expect("active hash has a count");
                    *count -= 1;
                    if *count == 0 {
                        worker_counts.remove(&hash);
                    }
                }
                if let Some(remove_from) = remove_from {
                    trie.remove_path(worker, &prompt, remove_from);
                }
            }

            let expected_hashes: FxHashMap<_, _> = counts
                .iter()
                .filter_map(|(&worker, counts)| {
                    (!counts.is_empty()).then_some((worker, counts.keys().copied().collect()))
                })
                .collect();
            assert_eq!(trie.worker_hashes(), expected_hashes, "step {step}");
            for query in &prompts {
                let expected = expected_depths(&active, query);
                assert_eq!(
                    trie.compute_overlap_depths(Some(query)),
                    expected,
                    "step {step}, query {query:?}"
                );
                let path = trie.overlap_path(query);
                for worker in workers {
                    let expected = expected.get(&worker).copied().unwrap_or(0);
                    assert_eq!(
                        (
                            trie.overlap_depth_for(query, worker),
                            path.depth_for(worker)
                        ),
                        (expected, expected),
                        "step {step}, query {query:?}, {worker:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn concurrent_cross_worker_splits_preserve_both_paths() {
        for _ in 0..128 {
            let trie = Arc::new(PromptMembershipTrie::default());
            let worker_a = worker(1, 0);
            let worker_b = worker(2, 0);
            let worker_c = worker(3, 0);
            trie.store_path(worker_a, &[1, 2, 3, 4, 5, 6], 0);

            let barrier = Arc::new(std::sync::Barrier::new(3));
            let left = {
                let trie = Arc::clone(&trie);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    trie.store_path(worker_b, &[1, 2, 7, 8], 0);
                })
            };
            let right = {
                let trie = Arc::clone(&trie);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    trie.store_path(worker_c, &[1, 2, 3, 9], 0);
                })
            };
            barrier.wait();
            left.join().unwrap();
            right.join().unwrap();

            assert_eq!(
                trie.compute_overlap_depths(Some(&[1, 2, 7, 8])),
                FxHashMap::from_iter([(worker_a, 2), (worker_b, 4), (worker_c, 2)])
            );
            assert_eq!(
                trie.compute_overlap_depths(Some(&[1, 2, 3, 9])),
                FxHashMap::from_iter([(worker_a, 3), (worker_b, 2), (worker_c, 4)])
            );
        }
    }

    #[test]
    fn concurrent_first_root_insertion_preserves_both_workers() {
        for _ in 0..128 {
            let trie = Arc::new(PromptMembershipTrie::default());
            let worker_a = worker(1, 0);
            let worker_b = worker(2, 0);
            let barrier = Arc::new(std::sync::Barrier::new(3));

            let left = {
                let trie = Arc::clone(&trie);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    trie.store_path(worker_a, &[1, 2, 3], 0);
                })
            };
            let right = {
                let trie = Arc::clone(&trie);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    trie.store_path(worker_b, &[1, 2, 3], 0);
                })
            };
            barrier.wait();
            left.join().unwrap();
            right.join().unwrap();

            assert_eq!(
                trie.compute_overlap_depths(Some(&[1, 2, 3])),
                FxHashMap::from_iter([(worker_a, 3), (worker_b, 3)])
            );
        }
    }

    #[test]
    fn cleanup_does_not_unlink_a_pinned_child() {
        let trie = PromptMembershipTrie::default();
        let worker = worker(1, 0);
        trie.store_path(worker, &[1, 2, 3], 0);
        let pinned = trie
            .root
            .read()
            .children
            .get(&1)
            .cloned()
            .expect("root child");

        trie.remove_worker(worker);
        cleanup::sweep_stale_children(&trie.root);
        assert!(trie.root.read().children.contains_key(&1));

        drop(pinned);
        cleanup::sweep_stale_children(&trie.root);
        assert!(!trie.root.read().children.contains_key(&1));
    }

    const WATCHDOG: std::time::Duration = std::time::Duration::from_secs(5);

    fn wait_until(mut done: impl FnMut() -> bool) -> bool {
        let deadline = std::time::Instant::now() + WATCHDOG;
        while !done() {
            if std::time::Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        true
    }

    /// Builds the shared node [1, 2] with a live child [3] and a stale child [4].
    fn trie_with_stale_child() -> (PromptMembershipTrie, SharedNode) {
        let trie = PromptMembershipTrie::default();
        trie.store_path(worker(1, 0), &[1, 2, 3], 0);
        trie.store_path(worker(2, 0), &[1, 2, 4], 0);
        trie.remove_worker(worker(2, 0));
        let shared = trie.root_child(1).expect("shared prefix node");
        assert!(shared.read().has_child(4));
        (trie, shared)
    }

    /// Holds a read guard on `node` until the returned sender is used or dropped.
    fn hold_read(node: &SharedNode) -> (std::sync::mpsc::Sender<()>, std::thread::JoinHandle<()>) {
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let node = Arc::clone(node);
        let holder = std::thread::spawn(move || {
            let _guard = node.read();
            held_tx.send(()).unwrap();
            let _ = release_rx.recv();
        });
        held_rx.recv_timeout(WATCHDOG).expect("read guard taken");
        (release_tx, holder)
    }

    fn sweeper_thread(trie: &PromptMembershipTrie) -> Option<std::thread::ThreadId> {
        trie.sweeper
            .lock()
            .as_ref()
            .map(|handle| handle.thread().id())
    }

    fn join_sweeper(trie: &PromptMembershipTrie) {
        let handle = trie.sweeper.lock().take().expect("a sweep was started");
        assert!(
            wait_until(|| handle.is_finished()),
            "the sweep did not finish"
        );
        handle.join().expect("the sweep did not panic");
    }

    /// Triggers a due sweep that blocks on the held node, failing instead of hanging if the
    /// trigger itself runs the sweep.
    fn start_blocked_sweep(
        trie: &PromptMembershipTrie,
        shared: &SharedNode,
        release: &std::sync::mpsc::Sender<()>,
    ) {
        std::thread::scope(|scope| {
            let (returned_tx, returned_rx) = std::sync::mpsc::channel();
            scope.spawn(move || {
                trie.maybe_cleanup();
                let _ = returned_tx.send(());
            });
            if returned_rx.recv_timeout(WATCHDOG).is_err() {
                // Unblock the inline sweep so the scope can join it, then fail.
                let _ = release.send(());
                panic!("maybe_cleanup waited for the sweep");
            }
        });
        // parking_lot reports a writer waiting for readers to leave as exclusively locked.
        assert!(
            wait_until(|| shared.is_locked_exclusive()),
            "the sweep never reached the held node"
        );
    }

    /// Drops the trie while its sweep is blocked and checks that drop returns only after the sweep.
    fn assert_drop_waits_for_sweep(
        trie: PromptMembershipTrie,
        release: std::sync::mpsc::Sender<()>,
        holder: std::thread::JoinHandle<()>,
    ) {
        let (dropped_tx, dropped_rx) = std::sync::mpsc::channel();
        let dropper = std::thread::spawn(move || {
            drop(trie);
            dropped_tx.send(()).unwrap();
        });
        let early = dropped_rx.recv_timeout(std::time::Duration::from_millis(200));
        release.send(()).unwrap();
        holder.join().unwrap();
        assert_eq!(
            early,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout),
            "drop returned while the sweep was still running"
        );
        dropped_rx
            .recv_timeout(WATCHDOG)
            .expect("drop finished after the sweep");
        dropper.join().unwrap();
    }

    #[test]
    fn background_sweep_is_single_flight_and_runs_again_after_the_interval() {
        let (mut trie, shared) = trie_with_stale_child();
        let (release, holder) = hold_read(&shared);
        trie.make_cleanup_due();

        start_blocked_sweep(&trie, &shared, &release);
        let first = sweeper_thread(&trie).expect("first sweep handle");
        for _ in 0..8 {
            trie.maybe_cleanup();
        }
        assert_eq!(sweeper_thread(&trie), Some(first));

        release.send(()).unwrap();
        holder.join().unwrap();
        // Leave the finished handle installed so the next sweep has to replace it.
        assert!(
            wait_until(|| trie
                .sweeper
                .lock()
                .as_ref()
                .is_some_and(|h| h.is_finished())),
            "the first sweep did not finish"
        );
        assert!(!shared.read().has_child(4));
        // A completed sweep restarts the interval.
        assert!(!trie.cleanup.try_schedule());

        trie.store_path(worker(2, 0), &[1, 2, 5], 0);
        trie.remove_worker(worker(2, 0));
        let (release, holder) = hold_read(&shared);
        trie.make_cleanup_due();
        start_blocked_sweep(&trie, &shared, &release);
        let second = sweeper_thread(&trie).expect("second sweep handle");
        assert_ne!(second, first);

        // Drop must wait for the replacement sweep, not the finished first one.
        assert_drop_waits_for_sweep(trie, release, holder);
        assert!(!shared.read().has_child(5));
    }

    #[test]
    fn failed_sweep_spawn_releases_the_schedule_and_waits_an_interval() {
        let (mut trie, _shared) = trie_with_stale_child();
        trie.make_cleanup_due();
        assert!(trie.cleanup.try_schedule());

        let mut sweeper = None;
        trie.record_sweep_spawn(&mut sweeper, Err(std::io::Error::other("no threads")));
        assert!(sweeper.is_none());
        // The failed attempt counts as a run, so writes do not retry the spawn immediately.
        assert!(!trie.cleanup.try_schedule());

        // Once the interval passes again, the schedule is free and the next sweep starts.
        trie.make_cleanup_due();
        trie.maybe_cleanup();
        join_sweeper(&trie);
        assert!(!trie.root_child(1).unwrap().read().has_child(4));
    }

    #[test]
    fn drop_waits_for_a_running_sweep() {
        let (mut trie, shared) = trie_with_stale_child();
        let (release, holder) = hold_read(&shared);
        trie.make_cleanup_due();
        start_blocked_sweep(&trie, &shared, &release);

        assert_drop_waits_for_sweep(trie, release, holder);
        let shared = {
            let weak = Arc::downgrade(&shared);
            drop(shared);
            weak
        };
        assert!(
            shared.upgrade().is_none(),
            "the drained trie still owns the node"
        );
    }
}
