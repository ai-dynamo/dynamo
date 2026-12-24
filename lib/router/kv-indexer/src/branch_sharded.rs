// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Branch-based prefix sharding over [`AsyncShardHandle`] implementations.
//!
//! [`BranchShardedIndexer`] owns a bounded routing prefix tree.  It can answer
//! shallow drained reads and route depth-boundary suffixes through explicit
//! backend anchors, while keeping the public branch-sharded indexer API.
//!
//! The indexer is generic over `S: AsyncShardHandle` so it can dispatch to
//! either in-process `ThreadPoolIndexer<T>` shards (the default single-host
//! case) or remote velo-backed `VeloShardClient` shards (the multi-process
//! case, feature-gated behind `velo-runtime`).

use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

#[cfg(feature = "bench")]
use std::time::Instant;

use async_trait::async_trait;
use dashmap::{DashMap, DashSet};
use parking_lot::RwLock;
use rustc_hash::{FxBuildHasher, FxHashSet};

#[cfg(feature = "bench")]
use super::metrics::ShardedIndexerMetrics;
use super::shard_handle::AsyncShardHandle;
use super::{
    AnchorRef, AnchorTask, KvIndexerInterface, KvRouterError, ShardSizeSnapshot, ThreadPoolIndexer,
};
use crate::prelude::*;

type WorkerRoutingLookup = DashMap<ExternalSequenceBlockHash, BlockRoutingEntry, FxBuildHasher>;
type DumpedBlockSet = FxHashSet<(WorkerWithDpRank, ExternalSequenceBlockHash)>;

const SMALL_CHILDREN_CAP: usize = 8;

/// Compact child table for routing nodes.
///
/// Most shallow routing nodes hold 0 or 1 child (`Empty`/`Single`, zero heap
/// allocation) or a small fan-out (`Small`, linear scan). High-fanout nodes
/// (such as a busy root) promote past [`SMALL_CHILDREN_CAP`] to a sharded
/// `DashMap`, after which both reads and new child insertions proceed under a
/// shared read lock on `RoutingNode::children` without blocking concurrent
/// readers.
#[derive(Default)]
enum RoutingChildren {
    #[default]
    Empty,
    Single(LocalBlockHash, Arc<RoutingNode>),
    Small(Vec<(LocalBlockHash, Arc<RoutingNode>)>),
    Sharded(Box<DashMap<LocalBlockHash, Arc<RoutingNode>, FxBuildHasher>>),
}

impl RoutingChildren {
    #[inline]
    fn get(&self, key: &LocalBlockHash) -> Option<Arc<RoutingNode>> {
        match self {
            Self::Empty => None,
            Self::Single(k, v) => (k == key).then(|| Arc::clone(v)),
            Self::Small(entries) => entries
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| Arc::clone(v)),
            Self::Sharded(map) => map.get(key).map(|v| Arc::clone(v.value())),
        }
    }

    /// Inserts a child whose key is not yet present (callers check absence
    /// under the same exclusive lock before calling `insert`).
    fn insert(&mut self, key: LocalBlockHash, value: Arc<RoutingNode>) {
        match self {
            Self::Empty => {
                *self = Self::Single(key, value);
            }
            Self::Single(existing_key, _) => {
                debug_assert_ne!(*existing_key, key, "caller must check key absence first");
                let Self::Single(prev_key, prev_val) = std::mem::take(self) else {
                    unreachable!();
                };
                *self = Self::Small(vec![(prev_key, prev_val), (key, value)]);
            }
            Self::Small(entries) => {
                debug_assert!(
                    entries.iter().all(|(k, _)| *k != key),
                    "caller must check key absence first"
                );
                if entries.len() < SMALL_CHILDREN_CAP {
                    entries.push((key, value));
                } else {
                    let map = DashMap::with_capacity_and_hasher_and_shard_amount(
                        entries.len() + 1,
                        FxBuildHasher,
                        16,
                    );
                    for (k, v) in entries.drain(..) {
                        map.insert(k, v);
                    }
                    map.insert(key, value);
                    *self = Self::Sharded(Box::new(map));
                }
            }
            Self::Sharded(map) => {
                map.insert(key, value);
            }
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            Self::Empty => true,
            Self::Single(_, _) => false,
            Self::Small(entries) => entries.is_empty(),
            Self::Sharded(map) => map.is_empty(),
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Single(_, _) => 1,
            Self::Small(entries) => entries.len(),
            Self::Sharded(map) => map.len(),
        }
    }

    fn snapshot_values(&self) -> Vec<Arc<RoutingNode>> {
        match self {
            Self::Empty => Vec::new(),
            Self::Single(_, v) => vec![Arc::clone(v)],
            Self::Small(entries) => entries.iter().map(|(_, v)| Arc::clone(v)).collect(),
            Self::Sharded(map) => map.iter().map(|entry| Arc::clone(entry.value())).collect(),
        }
    }
}

struct RoutingNode {
    key: Option<LocalBlockHash>,
    external_hash: Option<ExternalSequenceBlockHash>,
    depth: usize,
    shard: AtomicUsize,
    children: RwLock<RoutingChildren>,
    live_workers: RwLock<FxHashSet<WorkerWithDpRank>>,
}

const _: () = assert!(std::mem::size_of::<RoutingChildren>() <= 32);
const _: () = assert!(std::mem::size_of::<RoutingNode>() <= 128);

impl RoutingNode {
    fn root() -> Self {
        Self {
            key: None,
            external_hash: None,
            depth: 0,
            shard: AtomicUsize::new(0),
            children: RwLock::new(RoutingChildren::Empty),
            live_workers: RwLock::new(FxHashSet::default()),
        }
    }

    fn new(
        key: LocalBlockHash,
        external_hash: ExternalSequenceBlockHash,
        depth: usize,
        shard: usize,
    ) -> Self {
        Self {
            key: Some(key),
            external_hash: Some(external_hash),
            depth,
            shard: AtomicUsize::new(shard),
            children: RwLock::new(RoutingChildren::Empty),
            live_workers: RwLock::new(FxHashSet::default()),
        }
    }

    fn shard(&self) -> usize {
        self.shard.load(Ordering::Relaxed)
    }
}

#[derive(Clone)]
struct BlockRoutingEntry {
    shard_idx: usize,
    routing_node: Arc<RoutingNode>,
    sequence_depth: usize,
    affects_router_node: bool,
}

enum StoreRouteDecision {
    RouterOnly,
    Direct {
        shard_idx: usize,
    },
    Anchored {
        shard_idx: usize,
        anchor: AnchorRef,
        block_offset: usize,
    },
}

/// Branch-sharded wrapper over N `AsyncShardHandle` shard backends.
///
/// For the common in-process case use `BranchShardedIndexer<ThreadPoolIndexer<T>>`
/// (constructed via [`BranchShardedIndexer::new`]).  For the multi-process
/// velo-backed case use `BranchShardedIndexer<VeloShardClient>` (feature-gated
/// behind `velo-runtime`).
pub struct BranchShardedIndexer<S: AsyncShardHandle> {
    shards: Vec<Arc<S>>,
    num_shards: usize,
    max_routing_depth: usize,
    kv_block_size: u32,
    root: Arc<RoutingNode>,
    worker_block_index: DashMap<WorkerWithDpRank, WorkerRoutingLookup, FxBuildHasher>,
    /// Single-owner anchor dedup map: worker → set of (shard_idx, anchor_id).
    /// Sole source of truth for installed anchors for each worker.
    worker_anchor_index:
        DashMap<WorkerWithDpRank, DashSet<(usize, u64), FxBuildHasher>, FxBuildHasher>,
    // Keep aliases above the split: routing-prefix blocks never reach a shard,
    // and alias-only removals have no canonical block to dispatch by.
    native_block_ids: crate::native_block_ids::NativeBlockIds,
    #[cfg(feature = "bench")]
    metrics: ShardedIndexerMetrics,
}

/// Compatibility alias for the previous implementation name.
#[deprecated(note = "use BranchShardedIndexer<ThreadPoolIndexer<T>> instead")]
pub type AnchorAwareBranchShardedIndexer<T> = BranchShardedIndexer<ThreadPoolIndexer<T>>;

impl<S: AsyncShardHandle> BranchShardedIndexer<S> {
    /// Create a branch-sharded indexer from pre-built shard handles.
    pub fn new(shards: Vec<S>, prefix_depth: usize, kv_block_size: u32) -> Self {
        assert!(!shards.is_empty(), "Must provide at least one shard");
        let num_shards = shards.len();
        let shards = shards.into_iter().map(Arc::new).collect();

        Self {
            shards,
            num_shards,
            max_routing_depth: prefix_depth.max(1),
            kv_block_size,
            root: Arc::new(RoutingNode::root()),
            worker_block_index: DashMap::with_hasher(FxBuildHasher),
            worker_anchor_index: DashMap::with_hasher(FxBuildHasher),
            native_block_ids: Default::default(),
            #[cfg(feature = "bench")]
            metrics: ShardedIndexerMetrics::new(),
        }
    }

    fn static_divergent_shard(
        &self,
        parent_shard: usize,
        parent: &RoutingNode,
        block: &KvCacheStoredBlockData,
    ) -> usize {
        if self.num_shards == 1 {
            return 0;
        }

        // TODO: Static hashing still cannot split one very hot branch after it
        // lands on a shard. If real traces remain imbalanced, add adaptive or
        // deeper hot-branch splitting on top of this deterministic baseline.
        let parent_seq_hash = parent.external_hash.map(|hash| hash.0).unwrap_or(0);
        let hash = compute_next_seq_hash(parent_seq_hash, block.tokens_hash);
        let slot = (hash as usize) % (self.num_shards - 1);
        if slot >= parent_shard { slot + 1 } else { slot }
    }

    fn anchor_for_parent(&self, parent: &RoutingNode) -> AnchorRef {
        let anchor_id = parent
            .external_hash
            .expect("non-root routing node must have an external hash");
        AnchorRef {
            anchor_id,
            anchor_local_hash: parent
                .key
                .expect("non-root routing node must have a local hash"),
            anchor_depth: parent.depth,
        }
    }

    fn get_or_create_child(
        &self,
        parent: &Arc<RoutingNode>,
        block: &KvCacheStoredBlockData,
    ) -> Arc<RoutingNode> {
        {
            let children = parent.children.read();
            if let Some(child) = children.get(&block.tokens_hash) {
                return child;
            }
            // High-fanout nodes already promoted to `Sharded` are never empty,
            // so concurrent sibling creation proceeds directly under the shared
            // read lock using `DashMap`'s shard-level synchronization.
            if let RoutingChildren::Sharded(map) = &*children {
                return Arc::clone(
                    map.entry(block.tokens_hash)
                        .or_insert_with(|| {
                            let shard = self.static_divergent_shard(parent.shard(), parent, block);
                            Arc::new(RoutingNode::new(
                                block.tokens_hash,
                                block.block_hash,
                                parent.depth + 1,
                                shard,
                            ))
                        })
                        .value(),
                );
            }
        }

        let mut children = parent.children.write();

        if let Some(child) = children.get(&block.tokens_hash) {
            return child;
        }

        let parent_shard = parent.shard();
        // `static_divergent_shard` reads only immutable/atomic fields on `parent`
        // and must never lock `parent.children`.
        let shard = if children.is_empty() {
            parent_shard
        } else {
            self.static_divergent_shard(parent_shard, parent, block)
        };

        let child = Arc::new(RoutingNode::new(
            block.tokens_hash,
            block.block_hash,
            parent.depth + 1,
            shard,
        ));
        children.insert(block.tokens_hash, Arc::clone(&child));
        child
    }

    fn worker_lookup(
        &self,
        worker: WorkerWithDpRank,
    ) -> dashmap::mapref::one::RefMut<'_, WorkerWithDpRank, WorkerRoutingLookup> {
        self.worker_block_index
            .entry(worker)
            .or_insert_with(|| DashMap::with_hasher(FxBuildHasher))
    }

    fn route_stored(
        &self,
        worker: WorkerWithDpRank,
        store_data: &KvCacheStoreData,
    ) -> Result<StoreRouteDecision, KvRouterError> {
        let (mut node, start_depth) = match store_data.parent_hash {
            Some(parent_hash) => {
                let entry = self
                    .worker_block_index
                    .get(&worker)
                    .and_then(|lookup| lookup.get(&parent_hash).map(|entry| entry.clone()))
                    .ok_or(KvRouterError::BlockNotFound)?;
                (entry.routing_node, entry.sequence_depth)
            }
            None => (self.root.clone(), 0),
        };

        let lookup = self.worker_lookup(worker);

        for (offset, block) in store_data.blocks.iter().enumerate() {
            let sequence_depth = start_depth + offset + 1;
            if node.depth < self.max_routing_depth {
                node = self.get_or_create_child(&node, block);
                if !node.live_workers.read().contains(&worker) {
                    node.live_workers.write().insert(worker);
                }
                lookup.entry(block.block_hash).or_insert(BlockRoutingEntry {
                    shard_idx: node.shard(),
                    routing_node: node.clone(),
                    sequence_depth,
                    affects_router_node: true,
                });
            } else {
                lookup.entry(block.block_hash).or_insert(BlockRoutingEntry {
                    shard_idx: node.shard(),
                    routing_node: node.clone(),
                    sequence_depth,
                    affects_router_node: false,
                });
            }
        }
        drop(lookup);

        let shard_idx = node.shard();
        let router_owned_blocks = self
            .max_routing_depth
            .saturating_sub(start_depth)
            .min(store_data.blocks.len());
        let needs_boundary_anchor =
            start_depth <= self.max_routing_depth && router_owned_blocks < store_data.blocks.len();
        let skip_backend =
            start_depth <= self.max_routing_depth && router_owned_blocks >= store_data.blocks.len();

        if skip_backend {
            return Ok(StoreRouteDecision::RouterOnly);
        }
        if needs_boundary_anchor {
            let anchor = self.anchor_for_parent(&node);
            return Ok(StoreRouteDecision::Anchored {
                shard_idx,
                anchor,
                block_offset: router_owned_blocks,
            });
        }
        Ok(StoreRouteDecision::Direct { shard_idx })
    }

    fn add_active_scores(
        scores: &mut OverlapScores,
        active: &FxHashSet<WorkerWithDpRank>,
        depth: usize,
    ) {
        let score = depth as u32;
        scores.scores.reserve(active.len());
        for &worker in active {
            let entry = scores.scores.entry(worker).or_insert(0);
            *entry = (*entry).max(score);
        }
    }

    fn collect_live_workers(node: &RoutingNode) -> FxHashSet<WorkerWithDpRank> {
        let live = node.live_workers.read();
        let mut snapshot = FxHashSet::with_capacity_and_hasher(live.len(), FxBuildHasher);
        snapshot.extend(live.iter().copied());
        snapshot
    }

    fn reconcile_active_workers(
        scores: &mut OverlapScores,
        active: &mut FxHashSet<WorkerWithDpRank>,
        node: &RoutingNode,
        drop_depth: usize,
    ) {
        let mut dropped = Vec::new();
        {
            let live = node.live_workers.read();
            for &worker in active.iter() {
                if !live.contains(&worker) {
                    dropped.push(worker);
                }
            }
        }
        if dropped.is_empty() {
            return;
        }
        let score = drop_depth as u32;
        scores.scores.reserve(dropped.len());
        for worker in dropped {
            active.remove(&worker);
            let entry = scores.scores.entry(worker).or_insert(0);
            *entry = (*entry).max(score);
        }
    }

    async fn dispatch_read(
        &self,
        node: Arc<RoutingNode>,
        sequence: &[LocalBlockHash],
        mut scores: OverlapScores,
        active: FxHashSet<WorkerWithDpRank>,
    ) -> Result<OverlapScores, KvRouterError> {
        if active.is_empty() {
            return Ok(scores);
        }
        let shard_idx = node.shard();
        #[cfg(feature = "bench")]
        self.metrics
            .counters
            .find_match_dispatches
            .fetch_add(1, Ordering::Relaxed);
        let anchor = self.anchor_for_parent(&node);
        let suffix = &sequence[anchor.anchor_depth..];
        let shard = Arc::clone(&self.shards[shard_idx]);
        let mut shard_scores = shard
            .as_ref()
            .find_matches_from_anchor(anchor, suffix)
            .await?;
        for (worker, shard_score) in shard_scores.scores.drain() {
            if !active.contains(&worker) {
                continue;
            }
            let entry = scores.scores.entry(worker).or_insert(0);
            *entry = (*entry).max(shard_score);
        }
        Ok(scores)
    }

    fn ensure_worker_anchor(
        &self,
        shard_idx: usize,
        worker: WorkerWithDpRank,
        anchor: AnchorRef,
    ) -> bool {
        let anchor_key = (shard_idx, anchor.anchor_id.0);

        // Fast-path dedup: read lock only, no write.
        if self
            .worker_anchor_index
            .get(&worker)
            .is_some_and(|set| set.contains(&anchor_key))
        {
            #[cfg(feature = "bench")]
            self.metrics
                .counters
                .anchor_reuses
                .fetch_add(1, Ordering::Relaxed);
            return true;
        }

        let task = AnchorTask {
            anchor_id: anchor.anchor_id,
            anchor_local_hash: anchor.anchor_local_hash,
            anchor_depth: anchor.anchor_depth,
        };
        // Anchor installs are deduped per worker queue, not globally. Each
        // dependent worker carries its own Anchor-before-Stored FIFO edge,
        // while backend anchor application is idempotent by anchor_id.
        match self.shards[shard_idx].enqueue_anchor(worker, task) {
            Ok(()) => {
                let newly_inserted = self
                    .worker_anchor_index
                    .entry(worker)
                    .or_insert_with(|| DashSet::with_hasher(FxBuildHasher))
                    .insert(anchor_key);
                #[cfg(feature = "bench")]
                if newly_inserted {
                    self.metrics
                        .counters
                        .anchor_installs
                        .fetch_add(1, Ordering::Relaxed);
                } else {
                    self.metrics
                        .counters
                        .anchor_reuses
                        .fetch_add(1, Ordering::Relaxed);
                }
                #[cfg(not(feature = "bench"))]
                let _ = newly_inserted;
                true
            }
            Err(error) => {
                tracing::warn!(?error, shard_idx, ?worker, "Failed to enqueue anchor");
                false
            }
        }
    }

    fn remove_worker_anchor_entries(&self, worker: WorkerWithDpRank) {
        self.worker_anchor_index.remove(&worker);
    }

    fn tracked_workers_for_worker_id(&self, worker_id: WorkerId) -> FxHashSet<WorkerWithDpRank> {
        let mut workers: FxHashSet<_> = self
            .worker_block_index
            .iter()
            .filter_map(|entry| {
                let worker = *entry.key();
                (worker.worker_id == worker_id).then_some(worker)
            })
            .collect();
        workers.extend(self.worker_anchor_index.iter().filter_map(|entry| {
            let worker = *entry.key();
            (worker.worker_id == worker_id).then_some(worker)
        }));
        workers
    }

    fn rewritten_store_event(
        mut event: RouterEvent,
        anchor: AnchorRef,
        block_offset: usize,
    ) -> RouterEvent {
        let KvCacheEventData::Stored(store_data) = &mut event.event.data else {
            unreachable!("only stored events are routed through the store path");
        };
        assert!(
            block_offset < store_data.blocks.len(),
            "anchored store must retain a non-empty backend suffix"
        );
        let blocks = store_data.blocks.split_off(block_offset);
        store_data.parent_hash = Some(anchor.anchor_id);
        store_data.blocks = blocks;
        event
    }

    fn remove_worker_entries(&self, worker: WorkerWithDpRank) {
        self.remove_worker_anchor_entries(worker);
        let Some((_, lookup)) = self.worker_block_index.remove(&worker) else {
            return;
        };
        let mut seen_nodes = FxHashSet::default();
        for (_, entry) in lookup {
            if entry.affects_router_node {
                let ptr = Arc::as_ptr(&entry.routing_node) as usize;
                if seen_nodes.insert(ptr) {
                    entry.routing_node.live_workers.write().remove(&worker);
                }
            }
        }
    }

    fn dump_router_events(&self) -> (Vec<RouterEvent>, DumpedBlockSet) {
        // TODO: Static shard routing treats the first structural child under a
        // parent as special. This dump is replayable, but it does not yet make
        // sibling traversal canonical by original creation order, so byte-stable
        // dump -> replay -> dump comparisons are not guaranteed for siblings.
        let mut events = Vec::new();
        let mut dumped_blocks = FxHashSet::default();
        let mut event_id = 0u64;
        let mut queue = VecDeque::new();

        let root_children = self.root.children.read().snapshot_values();
        for child in root_children {
            queue.push_back((child, None, None::<FxHashSet<WorkerWithDpRank>>));
        }

        while let Some((node, parent_hash, parent_live_workers)) = queue.pop_front() {
            let node_workers = Self::collect_live_workers(&node);
            let live_workers = match parent_live_workers {
                Some(parent_workers) => node_workers
                    .intersection(&parent_workers)
                    .copied()
                    .collect::<FxHashSet<_>>(),
                None => node_workers,
            };
            if live_workers.is_empty() {
                continue;
            }

            let tokens_hash = node.key.expect("non-root routing node must have key");
            let block_hash = node
                .external_hash
                .expect("non-root routing node must have external hash");
            let block = KvCacheStoredBlockData {
                tokens_hash,
                block_hash,
                mm_extra_info: None,
            };

            for worker in &live_workers {
                events.push(RouterEvent::new(
                    worker.worker_id,
                    KvCacheEvent {
                        event_id,
                        data: KvCacheEventData::Stored(KvCacheStoreData {
                            parent_hash,
                            start_position: None,
                            blocks: vec![block.clone()],
                        }),
                        dp_rank: worker.dp_rank,
                    },
                ));
                dumped_blocks.insert((*worker, block_hash));
                event_id += 1;
            }

            let node_children = node.children.read().snapshot_values();
            for child in node_children {
                queue.push_back((child, Some(block_hash), Some(live_workers.clone())));
            }
        }

        (events, dumped_blocks)
    }

    fn append_reachable_shard_events(
        all_events: &mut Vec<RouterEvent>,
        dumped_blocks: &mut DumpedBlockSet,
        shard_events: Vec<RouterEvent>,
    ) {
        for event in shard_events {
            let KvCacheEventData::Stored(store_data) = &event.event.data else {
                all_events.push(event);
                continue;
            };
            let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
            let missing_parent = match store_data.parent_hash {
                Some(parent_hash) => !dumped_blocks.contains(&(worker, parent_hash)),
                None => false,
            };
            if missing_parent {
                continue;
            }
            for block in &store_data.blocks {
                dumped_blocks.insert((worker, block.block_hash));
            }
            all_events.push(event);
        }
    }

    async fn apply_stored(&self, event: RouterEvent) {
        let KvCacheEventData::Stored(store_data) = &event.event.data else {
            return;
        };
        let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
        let decision = match self.route_stored(worker, store_data) {
            Ok(decision) => decision,
            Err(error) => {
                tracing::warn!(
                    ?error,
                    worker_id = ?worker.worker_id,
                    dp_rank = worker.dp_rank,
                    event_id = event.event.event_id,
                    parent_hash = ?store_data.parent_hash,
                    "Failed to route stored event"
                );
                return;
            }
        };

        match decision {
            StoreRouteDecision::RouterOnly => {}
            StoreRouteDecision::Direct { shard_idx } => {
                self.shards[shard_idx].apply_event(event).await;
            }
            StoreRouteDecision::Anchored {
                shard_idx,
                anchor,
                block_offset,
            } => {
                if self.ensure_worker_anchor(shard_idx, worker, anchor) {
                    let rewritten = Self::rewritten_store_event(event, anchor, block_offset);
                    self.shards[shard_idx].apply_event(rewritten).await;
                }
            }
        }
    }

    async fn apply_removed(&self, event: RouterEvent) {
        let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
        let KvCacheEventData::Removed(remove_data) = &event.event.data else {
            return;
        };

        let mut shard_blocks = vec![Vec::new(); self.num_shards];
        let mut broadcast_blocks = Vec::new();

        if let Some(lookup) = self.worker_block_index.get(&worker) {
            for &block_hash in &remove_data.block_hashes {
                let Some(entry) = lookup.get(&block_hash).map(|entry| entry.clone()) else {
                    #[cfg(feature = "bench")]
                    self.metrics
                        .counters
                        .remove_broadcasts
                        .fetch_add(1, Ordering::Relaxed);
                    broadcast_blocks.push(block_hash);
                    continue;
                };

                if entry.affects_router_node {
                    entry.routing_node.live_workers.write().remove(&worker);
                    lookup.remove(&block_hash);
                } else {
                    shard_blocks[entry.shard_idx].push(block_hash);
                    lookup.remove(&block_hash);
                }
            }
        } else {
            for &block_hash in &remove_data.block_hashes {
                #[cfg(feature = "bench")]
                self.metrics
                    .counters
                    .remove_broadcasts
                    .fetch_add(1, Ordering::Relaxed);
                broadcast_blocks.push(block_hash);
            }
        }

        for (shard_idx, blocks) in shard_blocks.into_iter().enumerate() {
            if blocks.is_empty() {
                continue;
            }
            let shard_event = RouterEvent {
                worker_id: event.worker_id,
                state_source: event.state_source,
                session_id: event.session_id.clone(),
                block_id_mapping: None,
                kv_cache_group: event.kv_cache_group,
                storage_tier: event.storage_tier,
                residency_domain: event.residency_domain.clone(),
                event: KvCacheEvent {
                    event_id: event.event.event_id,
                    dp_rank: event.event.dp_rank,
                    data: KvCacheEventData::Removed(KvCacheRemoveData {
                        block_hashes: blocks,
                    }),
                },
            };
            self.shards[shard_idx]
                .as_ref()
                .apply_event(shard_event)
                .await;
        }

        if !broadcast_blocks.is_empty() {
            for shard in &self.shards {
                let broadcast_event = RouterEvent {
                    worker_id: event.worker_id,
                    state_source: event.state_source,
                    session_id: event.session_id.clone(),
                    block_id_mapping: None,
                    kv_cache_group: event.kv_cache_group,
                    storage_tier: event.storage_tier,
                    residency_domain: event.residency_domain.clone(),
                    event: KvCacheEvent {
                        event_id: event.event.event_id,
                        dp_rank: event.event.dp_rank,
                        data: KvCacheEventData::Removed(KvCacheRemoveData {
                            block_hashes: broadcast_blocks.clone(),
                        }),
                    },
                };
                shard.as_ref().apply_event(broadcast_event).await;
            }
        }
    }
}

#[async_trait]
impl<S: AsyncShardHandle> KvIndexerInterface for BranchShardedIndexer<S> {
    async fn find_matches(
        &self,
        sequence: Vec<LocalBlockHash>,
    ) -> Result<OverlapScores, KvRouterError> {
        #[cfg(feature = "bench")]
        let t_routing = Instant::now();

        let mut node = self.root.clone();
        let mut depth = 0usize;
        let mut router_scores = OverlapScores::new();
        let mut active = FxHashSet::default();

        for hash in &sequence {
            if depth == self.max_routing_depth {
                Self::add_active_scores(&mut router_scores, &active, depth);
                #[cfg(feature = "bench")]
                let routing_ns = t_routing.elapsed().as_nanos() as u64;
                #[cfg(feature = "bench")]
                let t_shard = Instant::now();
                let result = self
                    .dispatch_read(node, &sequence, router_scores, active)
                    .await;
                #[cfg(feature = "bench")]
                {
                    self.metrics.timing.calls.fetch_add(1, Ordering::Relaxed);
                    self.metrics
                        .timing
                        .routing_ns
                        .fetch_add(routing_ns, Ordering::Relaxed);
                    self.metrics
                        .timing
                        .shard_ns
                        .fetch_add(t_shard.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                return result;
            }

            let child = node.children.read().get(hash);
            match child {
                Some(child) => {
                    node = child;
                    depth += 1;
                    if depth == 1 {
                        active = Self::collect_live_workers(&node);
                    } else {
                        Self::reconcile_active_workers(
                            &mut router_scores,
                            &mut active,
                            &node,
                            depth - 1,
                        );
                    }
                    if active.is_empty() {
                        #[cfg(feature = "bench")]
                        self.metrics
                            .counters
                            .find_match_early_returns
                            .fetch_add(1, Ordering::Relaxed);
                        return Ok(router_scores);
                    }
                }
                None => {
                    #[cfg(feature = "bench")]
                    self.metrics
                        .counters
                        .find_match_early_returns
                        .fetch_add(1, Ordering::Relaxed);
                    Self::add_active_scores(&mut router_scores, &active, depth);
                    return Ok(router_scores);
                }
            }
        }

        #[cfg(feature = "bench")]
        self.metrics
            .counters
            .find_match_early_returns
            .fetch_add(1, Ordering::Relaxed);
        Self::add_active_scores(&mut router_scores, &active, depth);
        Ok(router_scores)
    }

    async fn find_matches_for_request(
        &self,
        tokens: &[u32],
        lora_name: Option<&str>,
        cache_namespace: Option<&str>,
        lookahead_tokens: Option<u32>,
    ) -> Result<OverlapScores, KvRouterError> {
        let sequence = compute_block_hash_for_seq(
            tokens,
            self.kv_block_size,
            BlockHashOptions {
                lora_name,
                cache_namespace,
                lookahead_tokens,
                block_mm_infos: None,
            },
        );
        self.find_matches(sequence).await
    }

    async fn apply_event(&self, mut event: RouterEvent) {
        self.native_block_ids.observe(&event);
        // The wrapper owns the complete mapping; shard suffixes must not retain
        // duplicate, partial copies that miss wrapper-only updates.
        event.block_id_mapping = None;
        match &event.event.data {
            KvCacheEventData::Stored(_) => self.apply_stored(event).await,
            KvCacheEventData::Removed(_) => self.apply_removed(event).await,
            KvCacheEventData::Cleared => {
                self.remove_worker_entries(WorkerWithDpRank::new(
                    event.worker_id,
                    event.event.dp_rank,
                ));
                for shard in &self.shards {
                    shard.as_ref().apply_event(event.clone()).await;
                }
            }
        }
    }

    async fn remove_worker(&self, worker_id: WorkerId) {
        self.native_block_ids.remove_worker(worker_id);
        for worker in self.tracked_workers_for_worker_id(worker_id) {
            self.remove_worker_entries(worker);
        }
        for shard in &self.shards {
            shard.as_ref().remove_worker(worker_id).await;
        }
    }

    async fn remove_worker_dp_rank(&self, worker_id: WorkerId, dp_rank: DpRank) {
        self.native_block_ids
            .remove_rank(WorkerWithDpRank::new(worker_id, dp_rank));
        self.remove_worker_entries(WorkerWithDpRank::new(worker_id, dp_rank));
        for shard in &self.shards {
            shard
                .as_ref()
                .remove_worker_dp_rank(worker_id, dp_rank)
                .await;
        }
    }

    fn shutdown(&self) {
        for shard in &self.shards {
            shard.as_ref().shutdown();
        }
    }

    async fn dump_events(&self) -> Result<Vec<RouterEvent>, KvRouterError> {
        let (mut all_events, mut dumped_blocks) = self.dump_router_events();
        for shard in &self.shards {
            Self::append_reachable_shard_events(
                &mut all_events,
                &mut dumped_blocks,
                shard.as_ref().dump_events().await?,
            );
        }
        for (idx, event) in all_events.iter_mut().enumerate() {
            event.event.event_id = idx as u64;
        }
        self.native_block_ids.attach_to_dump(&mut all_events);
        Ok(all_events)
    }

    async fn process_routing_decision_for_request(
        &self,
        _tokens_with_hashes: &mut TokensWithHashes,
        _worker: WorkerWithDpRank,
    ) -> Result<(), KvRouterError> {
        Ok(())
    }

    async fn flush(&self) -> usize {
        let mut set = tokio::task::JoinSet::new();
        for shard in &self.shards {
            let shard = Arc::clone(shard);
            set.spawn(async move { shard.as_ref().flush().await });
        }
        let mut total = 0;
        while let Some(result) = set.join_next().await {
            match result {
                Ok(n) => total += n,
                Err(e) => tracing::warn!("shard flush task panicked: {e}"),
            }
        }
        total
    }

    async fn shard_sizes(&self) -> Vec<ShardSizeSnapshot> {
        let mut set: tokio::task::JoinSet<(usize, ShardSizeSnapshot)> = tokio::task::JoinSet::new();
        for (idx, shard) in self.shards.iter().enumerate() {
            let shard = Arc::clone(shard);
            set.spawn(async move { (idx, shard.as_ref().shard_sizes().await) });
        }
        let mut sizes = Vec::with_capacity(self.shards.len());
        while let Some(result) = set.join_next().await {
            match result {
                Ok((idx, mut snapshot)) => {
                    snapshot.shard_idx = idx;
                    sizes.push(snapshot);
                }
                Err(e) => tracing::warn!("shard_sizes task panicked: {e}"),
            }
        }
        sizes.sort_by_key(|s| s.shard_idx);
        sizes
    }

    fn timing_report(&self) -> String {
        #[cfg(not(feature = "bench"))]
        {
            String::new()
        }

        #[cfg(feature = "bench")]
        {
            let dispatched = self
                .metrics
                .counters
                .find_match_dispatches
                .load(Ordering::Relaxed);
            let shallow = self
                .metrics
                .counters
                .find_match_early_returns
                .load(Ordering::Relaxed);
            let total_calls = dispatched + shallow;
            if total_calls == 0 {
                return String::new();
            }
            let broadcasts = self
                .metrics
                .counters
                .remove_broadcasts
                .load(Ordering::Relaxed);
            let anchor_installs = self
                .metrics
                .counters
                .anchor_installs
                .load(Ordering::Relaxed);
            let anchor_reuses = self.metrics.counters.anchor_reuses.load(Ordering::Relaxed);

            let timing = {
                let calls = self.metrics.timing.calls.load(Ordering::Relaxed);
                let avg_routing_ns = self
                    .metrics
                    .timing
                    .routing_ns
                    .load(Ordering::Relaxed)
                    .checked_div(calls)
                    .unwrap_or(0);
                let avg_shard_us = self
                    .metrics
                    .timing
                    .shard_ns
                    .load(Ordering::Relaxed)
                    .checked_div(calls)
                    .unwrap_or(0)
                    / 1000;
                format!("\n  avg routing = {avg_routing_ns}ns\n  avg shard = {avg_shard_us}µs")
            };

            format!(
                "BranchShardedIndexer find_matches ({total_calls} total: {dispatched} dispatched, \
             {shallow} shallow):{timing}\n  \
             remove broadcasts = {broadcasts}\n  \
             anchors = {anchor_installs} installs / {anchor_reuses} reuses"
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};

    use super::*;
    use crate::testing::{remove_event, router_event, stored_blocks_with_sequence_hashes};
    use crate::{
        ThreadPoolIndexer, concurrent_radix_tree_compressed::ConcurrentRadixTreeCompressed,
    };
    use tokio::sync::Barrier as AsyncBarrier;

    // Convenience alias for tests: the standard in-process BSI backed by CRTC.
    type TestBSI = BranchShardedIndexer<ThreadPoolIndexer<ConcurrentRadixTreeCompressed>>;

    fn make_indexer(num_shards: usize, depth: usize) -> TestBSI {
        let shards = (0..num_shards)
            .map(|_| ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 2, 32))
            .collect();
        BranchShardedIndexer::new(shards, depth, 32)
    }

    fn local_hashes(values: &[u64]) -> Vec<LocalBlockHash> {
        values.iter().copied().map(LocalBlockHash).collect()
    }

    fn stored_blocks(values: &[u64]) -> Vec<KvCacheStoredBlockData> {
        let locals = local_hashes(values);
        let seq_hashes = compute_seq_hash_for_block(&locals);
        stored_blocks_with_sequence_hashes(&locals, &seq_hashes)
    }

    fn store_event(worker_id: u64, values: &[u64]) -> RouterEvent {
        store_event_with_dp_rank(worker_id, 0, values)
    }

    fn store_event_with_dp_rank(worker_id: u64, dp_rank: u32, values: &[u64]) -> RouterEvent {
        router_event(
            worker_id,
            0,
            dp_rank,
            KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks: stored_blocks(values),
            }),
        )
    }

    fn store_event_with_parent(
        worker_id: u64,
        parent_values: &[u64],
        suffix_values: &[u64],
    ) -> RouterEvent {
        let parent_hashes = compute_seq_hash_for_block(&local_hashes(parent_values));
        let parent_hash = parent_hashes.last().copied().map(ExternalSequenceBlockHash);
        let mut full_values = parent_values.to_vec();
        full_values.extend_from_slice(suffix_values);
        let full_hashes = local_hashes(&full_values);
        let seq_hashes = compute_seq_hash_for_block(&full_hashes);
        let suffix_hashes = local_hashes(suffix_values);
        let suffix_seq_hashes = &seq_hashes[parent_values.len()..];

        router_event(
            worker_id,
            0,
            0,
            KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash,
                start_position: None,
                blocks: stored_blocks_with_sequence_hashes(&suffix_hashes, suffix_seq_hashes),
            }),
        )
    }

    fn remove_hash_event(
        worker_id: u64,
        dp_rank: u32,
        full_sequence: &[u64],
        removed_idx: usize,
    ) -> RouterEvent {
        let locals = local_hashes(full_sequence);
        let seq_hashes = compute_seq_hash_for_block(&locals);
        remove_event(
            worker_id,
            0,
            dp_rank,
            vec![ExternalSequenceBlockHash(seq_hashes[removed_idx])],
        )
    }

    fn clear_event(worker_id: u64, dp_rank: u32) -> RouterEvent {
        router_event(worker_id, 0, dp_rank, KvCacheEventData::Cleared)
    }

    fn child(parent: &Arc<RoutingNode>, key: u64) -> Arc<RoutingNode> {
        parent
            .children
            .read()
            .get(&LocalBlockHash(key))
            .expect("expected routing child")
    }

    fn worker(worker_id: u64) -> WorkerWithDpRank {
        WorkerWithDpRank::new(worker_id, 0)
    }

    fn score(scores: &OverlapScores, worker: WorkerWithDpRank) -> Option<u32> {
        scores.scores.get(&worker).copied()
    }

    fn has_anchor_for_worker(index: &TestBSI, worker: WorkerWithDpRank) -> bool {
        index
            .worker_anchor_index
            .get(&worker)
            .is_some_and(|set| !set.is_empty())
    }

    async fn normalized_scores(index: &TestBSI, query: &[u64]) -> Vec<(WorkerWithDpRank, u32)> {
        let mut scores: Vec<_> = index
            .find_matches(local_hashes(query))
            .await
            .unwrap()
            .scores
            .into_iter()
            .collect();
        scores.sort_by_key(|(worker, score)| (worker.worker_id, worker.dp_rank, *score));
        scores
    }

    #[tokio::test]
    async fn linear_chain_inherits_parent_and_caps_construction() {
        let index = make_indexer(2, 4);
        index.apply_event(store_event(0, &[1, 2, 3, 4, 5, 6])).await;

        let a = child(&index.root, 1);
        let b = child(&a, 2);
        let c = child(&b, 3);
        let d = child(&c, 4);

        assert_eq!(a.shard(), 0);
        assert_eq!(b.shard(), 0);
        assert_eq!(c.shard(), 0);
        assert_eq!(d.shard(), 0);
        assert!(d.children.read().get(&LocalBlockHash(5)).is_none());

        let lookup = index.worker_block_index.get(&worker(0)).unwrap();
        let seq_hashes = compute_seq_hash_for_block(&local_hashes(&[1, 2, 3, 4, 5, 6]));
        let suffix_entry = lookup
            .get(&ExternalSequenceBlockHash(seq_hashes[5]))
            .expect("suffix block should be reverse-indexed");
        assert_eq!(suffix_entry.shard_idx, 0);
        assert!(!suffix_entry.affects_router_node);
        assert!(Arc::ptr_eq(&suffix_entry.routing_node, &d));
    }

    #[tokio::test]
    async fn structural_divergence_and_zombie_history_are_sticky() {
        let index = make_indexer(2, 4);
        index.apply_event(store_event(0, &[1, 2, 3])).await;

        let a = child(&index.root, 1);
        let b = child(&a, 2);
        let c = child(&b, 3);
        assert_eq!(c.shard(), 0);

        index
            .apply_event(remove_hash_event(0, 0, &[1, 2, 3], 2))
            .await;
        assert!(c.live_workers.read().is_empty());
        assert!(b.children.read().get(&LocalBlockHash(3)).is_some());

        index.apply_event(store_event(1, &[1, 2, 5])).await;
        let e = child(&b, 5);
        assert_eq!(e.shard(), 1);

        index.apply_event(store_event(2, &[1, 2, 6])).await;
        let f = child(&b, 6);
        assert_eq!(f.shard(), 1);
        assert_eq!(b.children.read().len(), 3);
    }

    #[tokio::test]
    async fn static_divergent_assignment_excludes_parent_shard() {
        let index = make_indexer(4, 4);
        index.apply_event(store_event(0, &[1, 2, 3])).await;

        let b = child(&child(&index.root, 1), 2);
        let block = stored_blocks(&[1, 2, 5]).remove(2);
        let expected = index.static_divergent_shard(b.shard(), &b, &block);
        assert_ne!(expected, b.shard());

        index.apply_event(store_event(1, &[1, 2, 5])).await;
        let e = child(&b, 5);
        assert_eq!(e.shard(), expected);
    }

    #[test]
    fn concurrent_sibling_creation_under_hot_prefix_has_one_first_child() {
        let index = Arc::new(make_indexer(2, 4));
        let ab_blocks = stored_blocks(&[1, 2]);
        let a = index.get_or_create_child(&index.root, &ab_blocks[0]);
        let b = index.get_or_create_child(&a, &ab_blocks[1]);

        let sibling_count = 4;
        let barrier = Arc::new(Barrier::new(sibling_count));
        let mut handles = Vec::new();

        for key in 10..(10 + sibling_count as u64) {
            let index = index.clone();
            let barrier = barrier.clone();
            let parent = b.clone();
            handles.push(std::thread::spawn(move || {
                let block = stored_blocks(&[1, 2, key]).remove(2);
                barrier.wait();
                index.get_or_create_child(&parent, &block)
            }));
        }

        let children: Vec<_> = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect();
        let inherited_children = children
            .iter()
            .filter(|node| node.shard() == b.shard())
            .count();

        assert_eq!(inherited_children, 1);
        assert_eq!(b.children.read().len(), sibling_count);
    }

    #[tokio::test]
    async fn drained_read_returns_router_scores_for_all_live_branch_workers() {
        let index = make_indexer(2, 4);
        index.apply_event(store_event(0, &[1, 2, 3, 4])).await;
        index.apply_event(store_event(1, &[1, 2, 5, 6])).await;

        let scores = index
            .find_matches(local_hashes(&[1, 2, 9, 10]))
            .await
            .unwrap();

        assert_eq!(score(&scores, worker(0)), Some(2));
        assert_eq!(score(&scores, worker(1)), Some(2));
        #[cfg(feature = "bench")]
        {
            assert_eq!(
                index
                    .metrics
                    .counters
                    .find_match_dispatches
                    .load(Ordering::Relaxed),
                0
            );
        }
    }

    #[tokio::test]
    async fn prefix_only_parent_continuations_stay_router_only() {
        let index = make_indexer(2, 3);
        index.apply_event(store_event(0, &[1])).await;
        index
            .apply_event(store_event_with_parent(0, &[1], &[2]))
            .await;
        index
            .apply_event(store_event_with_parent(0, &[1, 2], &[3]))
            .await;
        index.flush().await;

        let scores = index.find_matches(local_hashes(&[1, 2, 3])).await.unwrap();
        let backend_blocks: usize = index
            .shard_sizes()
            .await
            .iter()
            .map(|snapshot| snapshot.block_count)
            .sum();

        assert_eq!(score(&scores, worker(0)), Some(3));
        #[cfg(feature = "bench")]
        {
            assert_eq!(
                index
                    .metrics
                    .counters
                    .anchor_installs
                    .load(Ordering::Relaxed),
                0
            );
        }
        assert_eq!(backend_blocks, 0);
    }

    #[tokio::test]
    async fn depth_dispatch_uses_boundary_anchor_for_divergent_suffix() {
        let index = make_indexer(2, 3);
        index.apply_event(store_event(0, &[1, 2, 3, 4])).await;
        index.apply_event(store_event(1, &[1, 2, 5, 6])).await;
        index.flush().await;

        let scores = index
            .find_matches(local_hashes(&[1, 2, 5, 6]))
            .await
            .unwrap();

        assert_eq!(score(&scores, worker(1)), Some(4));
        #[cfg(feature = "bench")]
        {
            assert_eq!(
                index
                    .metrics
                    .counters
                    .anchor_installs
                    .load(Ordering::Relaxed),
                2
            );
            assert_eq!(
                index
                    .metrics
                    .counters
                    .find_match_dispatches
                    .load(Ordering::Relaxed),
                1
            );
        }

        index
            .apply_event(remove_hash_event(1, 0, &[1, 2, 5, 6], 2))
            .await;
        index.flush().await;

        let scores_after_remove = index
            .find_matches(local_hashes(&[1, 2, 5, 6]))
            .await
            .unwrap();
        assert_eq!(score(&scores_after_remove, worker(0)), Some(2));
        assert_eq!(score(&scores_after_remove, worker(1)), Some(2));
    }

    #[tokio::test]
    async fn anchor_installed_by_one_worker_is_visible_to_another_worker_queue() {
        let index = make_indexer(2, 3);
        index.apply_event(store_event(0, &[1, 2, 3, 4])).await;
        index.apply_event(store_event(1, &[1, 2, 5, 6])).await;
        index.flush().await;

        let b = child(&child(&index.root, 1), 2);
        let e = child(&b, 5);
        let anchor = index.anchor_for_parent(&e);
        let shard_idx = e.shard();

        let full = local_hashes(&[1, 2, 5, 7]);
        let seq_hashes = compute_seq_hash_for_block(&full);
        let suffix_blocks = stored_blocks_with_sequence_hashes(&full[3..], &seq_hashes[3..]);
        let direct_worker_event = router_event(
            2,
            0,
            0,
            KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: Some(anchor.anchor_id),
                start_position: None,
                blocks: suffix_blocks,
            }),
        );

        let shard = index.shards[shard_idx].as_ref();
        KvIndexerInterface::apply_event(shard, direct_worker_event).await;
        index.flush().await;

        let suffix = local_hashes(&[7]);
        let scores = index.shards[shard_idx]
            .find_matches_from_anchor(anchor, &suffix)
            .await
            .unwrap();
        assert_eq!(score(&scores, worker(2)), Some(4));
    }

    #[tokio::test]
    async fn many_workers_inducing_same_anchor_divergence_all_carry_idempotent_anchor() {
        let index = Arc::new(make_indexer(2, 3));
        index.apply_event(store_event(0, &[1, 2, 3, 4])).await;

        let worker_count = 4usize;
        let barrier = Arc::new(AsyncBarrier::new(worker_count));
        let mut tasks = Vec::with_capacity(worker_count);

        for worker_id in 1..=worker_count as u64 {
            let index = index.clone();
            let barrier = barrier.clone();
            tasks.push(tokio::spawn(async move {
                barrier.wait().await;
                index
                    .apply_event(store_event(worker_id, &[1, 2, 5, 6]))
                    .await;
            }));
        }

        for task in tasks {
            task.await.unwrap();
        }
        index.flush().await;

        let b = child(&child(&index.root, 1), 2);
        let e = child(&b, 5);
        assert_eq!(b.children.read().len(), 2);
        assert_eq!(e.shard(), 1);
        assert_eq!(e.live_workers.read().len(), worker_count);
        let total_anchors: usize = index
            .worker_anchor_index
            .iter()
            .map(|e| e.value().len())
            .sum();
        assert_eq!(total_anchors, worker_count + 1);
        #[cfg(feature = "bench")]
        {
            assert_eq!(
                index
                    .metrics
                    .counters
                    .anchor_installs
                    .load(Ordering::Relaxed),
                worker_count as u64 + 1
            );
        }

        let scores = index
            .find_matches(local_hashes(&[1, 2, 5, 6]))
            .await
            .unwrap();
        for worker_id in 1..=worker_count as u64 {
            assert_eq!(score(&scores, worker(worker_id)), Some(4));
        }
    }

    #[tokio::test]
    async fn removing_anchor_parent_prefix_does_not_leak_suffix_scores() {
        let index = make_indexer(2, 3);
        index.apply_event(store_event(0, &[1, 2, 3, 4])).await;
        index.apply_event(store_event(1, &[1, 2, 5, 6])).await;
        index.flush().await;

        index
            .apply_event(remove_hash_event(1, 0, &[1, 2, 5, 6], 1))
            .await;
        index.flush().await;

        let full = index
            .find_matches(local_hashes(&[1, 2, 5, 6]))
            .await
            .unwrap();
        assert_eq!(score(&full, worker(0)), Some(2));
        assert_eq!(score(&full, worker(1)), Some(1));

        let drained = index.find_matches(local_hashes(&[1, 2, 9])).await.unwrap();
        assert_eq!(score(&drained, worker(0)), Some(2));
        assert_eq!(score(&drained, worker(1)), Some(1));
    }

    #[tokio::test]
    async fn read_stops_at_dead_router_node_before_walking_zombie_descendants() {
        let index = make_indexer(2, 4);
        index.apply_event(store_event(0, &[1, 2, 3, 4])).await;
        index
            .apply_event(remove_hash_event(0, 0, &[1, 2, 3, 4], 2))
            .await;
        index.flush().await;

        let scores = index
            .find_matches(local_hashes(&[1, 2, 3, 4, 5]))
            .await
            .unwrap();

        assert_eq!(score(&scores, worker(0)), Some(2));
        #[cfg(feature = "bench")]
        {
            assert_eq!(
                index
                    .metrics
                    .counters
                    .find_match_early_returns
                    .load(Ordering::Relaxed),
                1
            );
            assert_eq!(
                index
                    .metrics
                    .counters
                    .find_match_dispatches
                    .load(Ordering::Relaxed),
                0
            );
        }
    }

    #[tokio::test]
    async fn suffix_beyond_cap_remove_routes_without_clearing_prefix_liveness() {
        let index = make_indexer(2, 2);
        index.apply_event(store_event(0, &[1, 2, 3, 4, 5])).await;
        index.flush().await;

        let b = child(&child(&index.root, 1), 2);
        assert!(b.live_workers.read().contains(&worker(0)));

        index
            .apply_event(remove_hash_event(0, 0, &[1, 2, 3, 4, 5], 4))
            .await;
        index.flush().await;

        assert!(b.live_workers.read().contains(&worker(0)));
        #[cfg(feature = "bench")]
        {
            assert_eq!(
                index
                    .metrics
                    .counters
                    .remove_broadcasts
                    .load(Ordering::Relaxed),
                0
            );
        }

        let prefix = index.find_matches(local_hashes(&[1, 2])).await.unwrap();
        assert_eq!(score(&prefix, worker(0)), Some(2));

        let full = index
            .find_matches(local_hashes(&[1, 2, 3, 4, 5]))
            .await
            .unwrap();
        assert_eq!(score(&full, worker(0)), Some(4));
    }

    #[tokio::test]
    async fn parent_hash_continuation_past_depth_cap_matches_from_prefix_anchor() {
        let index = make_indexer(2, 2);
        index.apply_event(store_event(0, &[1, 2])).await;
        index
            .apply_event(store_event_with_parent(0, &[1, 2], &[3, 4, 5]))
            .await;
        index.flush().await;

        let scores = index
            .find_matches(local_hashes(&[1, 2, 3, 4, 5]))
            .await
            .unwrap();

        assert_eq!(score(&scores, worker(0)), Some(5));
    }

    #[tokio::test]
    async fn per_worker_reverse_index_removes_only_one_owner_of_shared_hash() {
        let index = make_indexer(2, 4);
        index.apply_event(store_event(0, &[7, 8, 9])).await;
        index.apply_event(store_event(1, &[7, 8, 9])).await;

        index
            .apply_event(remove_hash_event(0, 0, &[7, 8, 9], 2))
            .await;

        let full = index.find_matches(local_hashes(&[7, 8, 9])).await.unwrap();
        assert_eq!(score(&full, worker(0)), Some(2));
        assert_eq!(score(&full, worker(1)), Some(3));

        let prefix = index.find_matches(local_hashes(&[7, 8])).await.unwrap();
        assert_eq!(score(&prefix, worker(0)), Some(2));
        assert_eq!(score(&prefix, worker(1)), Some(2));
    }

    #[tokio::test]
    async fn duplicate_store_keeps_one_live_worker_entry() {
        let index = make_indexer(2, 4);
        index.apply_event(store_event(0, &[1, 2, 3])).await;
        index.apply_event(store_event(0, &[1, 2, 3])).await;

        let c = child(&child(&child(&index.root, 1), 2), 3);
        assert_eq!(c.live_workers.read().len(), 1);
    }

    #[tokio::test]
    async fn worker_wide_cleanup_scans_block_and_anchor_worker_keys() {
        let index = make_indexer(2, 3);
        let dp0 = WorkerWithDpRank::new(7, 0);
        let dp1 = WorkerWithDpRank::new(7, 1);

        index
            .apply_event(store_event_with_dp_rank(7, 0, &[1, 2, 3, 4]))
            .await;
        index
            .apply_event(store_event_with_dp_rank(7, 1, &[1, 2, 5, 6]))
            .await;
        index.flush().await;

        let before = index.tracked_workers_for_worker_id(7);
        assert!(before.contains(&dp0));
        assert!(before.contains(&dp1));
        assert!(has_anchor_for_worker(&index, dp0));
        assert!(has_anchor_for_worker(&index, dp1));

        index.remove_worker(7).await;
        assert!(index.tracked_workers_for_worker_id(7).is_empty());
        assert!(!has_anchor_for_worker(&index, dp0));
        assert!(!has_anchor_for_worker(&index, dp1));
    }

    #[tokio::test]
    async fn cleanup_removes_installed_worker_anchors_for_returning_worker() {
        let index = make_indexer(2, 3);
        let dp0 = WorkerWithDpRank::new(0, 0);
        let dp1 = WorkerWithDpRank::new(0, 1);

        index
            .apply_event(store_event_with_dp_rank(0, 0, &[1, 2, 3, 4]))
            .await;
        index
            .apply_event(store_event_with_dp_rank(0, 1, &[1, 2, 5, 6]))
            .await;
        index.flush().await;

        assert!(has_anchor_for_worker(&index, dp0));
        assert!(has_anchor_for_worker(&index, dp1));

        index.remove_worker_dp_rank(0, 0).await;
        assert!(!has_anchor_for_worker(&index, dp0));
        assert!(has_anchor_for_worker(&index, dp1));

        index.apply_event(clear_event(0, 0)).await;
        assert!(!has_anchor_for_worker(&index, dp0));
        assert!(has_anchor_for_worker(&index, dp1));
        let sibling_scores = index
            .find_matches(local_hashes(&[1, 2, 5, 6]))
            .await
            .unwrap();
        assert_eq!(score(&sibling_scores, dp1), Some(4));

        index
            .apply_event(store_event_with_dp_rank(0, 0, &[1, 2, 3, 4]))
            .await;
        index.flush().await;

        assert!(has_anchor_for_worker(&index, dp0));
        let scores = index
            .find_matches(local_hashes(&[1, 2, 3, 4]))
            .await
            .unwrap();
        assert_eq!(score(&scores, dp0), Some(4));
    }

    /// Regression: `remove_worker_dp_rank` must call
    /// `shard.remove_worker_dp_rank(worker_id, dp_rank)` — not the broader
    /// `shard.remove_worker(worker_id)` — so that sibling dp_ranks that share
    /// the same worker_id are preserved in the backend shards.
    ///
    /// This test uses a depth cap that forces suffix blocks into the backend
    /// shards (depth=2, sequence length=4), so the bug manifests as missing
    /// scores for the surviving dp_rank when querying the shard.
    #[tokio::test]
    async fn remove_worker_dp_rank_does_not_remove_sibling_dp_ranks_from_shards() {
        // depth cap = 2 → first 2 blocks live in the routing trie; blocks 3+
        // are forwarded to a backend shard.
        let index = make_indexer(2, 2);

        index
            .apply_event(store_event_with_dp_rank(0, 0, &[1, 2, 3, 4]))
            .await;
        index
            .apply_event(store_event_with_dp_rank(0, 1, &[1, 2, 5, 6]))
            .await;
        index.flush().await;

        let dp0 = WorkerWithDpRank::new(0, 0);
        let dp1 = WorkerWithDpRank::new(0, 1);

        // Both dp_ranks should be reachable before removal.
        let before0 = normalized_scores(&index, &[1, 2, 3, 4]).await;
        let before1 = normalized_scores(&index, &[1, 2, 5, 6]).await;
        assert!(
            before0.iter().any(|(w, _)| *w == dp0),
            "dp0 should score before removal: {before0:?}"
        );
        assert!(
            before1.iter().any(|(w, _)| *w == dp1),
            "dp1 should score before removal: {before1:?}"
        );

        // Remove only dp_rank=0.
        index.remove_worker_dp_rank(0, 0).await;
        index.flush().await;

        // dp_rank=0 must be gone.
        let after0 = normalized_scores(&index, &[1, 2, 3, 4]).await;
        assert!(
            !after0.iter().any(|(w, _)| *w == dp0),
            "dp0 should have no score after remove_worker_dp_rank(0, 0): {after0:?}"
        );

        // dp_rank=1 must still be reachable at full depth (not just router
        // depth).  If the shard bug is present dp1 will have a max score of
        // 2 (router only); the correct answer is 4.
        let after1 = normalized_scores(&index, &[1, 2, 5, 6]).await;
        let dp1_score = after1.iter().find(|(w, _)| *w == dp1).map(|(_, s)| *s);
        assert_eq!(
            dp1_score,
            Some(4),
            "dp1 should still score 4 (full depth) after removing dp0 only: {after1:?}"
        );
    }

    #[tokio::test]
    async fn dump_replay_preserves_query_scores() {
        let index = make_indexer(2, 3);
        index.apply_event(store_event(0, &[1, 2, 3, 4])).await;
        index.apply_event(store_event(1, &[1, 2, 5, 6])).await;
        index.apply_event(store_event(2, &[7, 8])).await;
        index
            .apply_event(remove_hash_event(1, 0, &[1, 2, 5, 6], 3))
            .await;
        index.flush().await;

        let queries = [
            &[1, 2, 3, 4][..],
            &[1, 2, 5, 6],
            &[1, 2, 9],
            &[7, 8],
            &[7, 8, 9],
        ];
        let mut expected = Vec::with_capacity(queries.len());
        for query in &queries {
            expected.push(normalized_scores(&index, query).await);
        }

        let dumped = index.dump_events().await.unwrap();
        assert!(!dumped.is_empty());

        let restored = make_indexer(2, 3);
        for event in dumped {
            restored.apply_event(event).await;
        }
        restored.flush().await;

        for (query, expected_scores) in queries.iter().zip(expected.iter()) {
            assert_eq!(
                normalized_scores(&restored, query).await,
                *expected_scores,
                "dump replay changed scores for query {query:?}"
            );
        }
    }

    #[tokio::test]
    async fn routing_children_transitions_empty_single_small_sharded_and_preserves_dump_replay() {
        let index = make_indexer(4, 3);
        let a = {
            index.apply_event(store_event(0, &[1, 100, 200])).await;
            child(&index.root, 1)
        };
        assert!(matches!(*a.children.read(), RoutingChildren::Single(_, _)));

        for sibling in 1..SMALL_CHILDREN_CAP as u64 {
            index
                .apply_event(store_event(sibling % 4, &[1, 100 + sibling, 200 + sibling]))
                .await;
        }
        assert_eq!(a.children.read().len(), SMALL_CHILDREN_CAP);
        assert!(matches!(*a.children.read(), RoutingChildren::Small(_)));

        let ninth = SMALL_CHILDREN_CAP as u64;
        index
            .apply_event(store_event(ninth % 4, &[1, 100 + ninth, 200 + ninth]))
            .await;
        assert_eq!(a.children.read().len(), SMALL_CHILDREN_CAP + 1);
        assert!(matches!(*a.children.read(), RoutingChildren::Sharded(_)));

        let total_siblings = (SMALL_CHILDREN_CAP + 4) as u64;
        for sibling in (SMALL_CHILDREN_CAP + 1) as u64..total_siblings {
            index
                .apply_event(store_event(sibling % 4, &[1, 100 + sibling, 200 + sibling]))
                .await;
        }
        index.flush().await;
        assert_eq!(a.children.read().len(), total_siblings as usize);
        assert!(matches!(*a.children.read(), RoutingChildren::Sharded(_)));

        let dumped = index.dump_events().await.unwrap();
        let restored = make_indexer(4, 3);
        for event in dumped {
            restored.apply_event(event).await;
        }
        restored.flush().await;

        for sibling in 0..total_siblings {
            let query = [1, 100 + sibling, 200 + sibling];
            let expected = normalized_scores(&index, &query).await;
            assert!(expected.contains(&(worker(sibling % 4), 3)));
            assert_eq!(normalized_scores(&restored, &query).await, expected);
        }
    }

    #[tokio::test]
    async fn reconcile_active_workers_handles_equal_size_different_member_sets() {
        let index = make_indexer(2, 5);
        // Depth 2 holds {0, 1}; depth 3 holds {0, 2} (same size 2, different members).
        index.apply_event(store_event(0, &[1, 2, 3])).await;
        index.apply_event(store_event(1, &[1, 2])).await;
        index.apply_event(store_event(2, &[1, 2, 3])).await;
        index
            .apply_event(remove_hash_event(2, 0, &[1, 2, 3], 1))
            .await;

        let scores = index.find_matches(local_hashes(&[1, 2, 3])).await.unwrap();
        assert_eq!(score(&scores, worker(0)), Some(3));
        assert_eq!(score(&scores, worker(1)), Some(2));
        assert_eq!(score(&scores, worker(2)), Some(1));
    }

    #[test]
    fn concurrent_high_fanout_child_creation_across_sharded_promotion() {
        let index = Arc::new(make_indexer(4, 3));
        let parent_node = index.get_or_create_child(&index.root, &stored_blocks(&[1])[0]);

        let threads = 8usize;
        let unique_per_thread = 16u64;
        let shared_keys = [500u64, 501, 502, 503];
        let barrier = Arc::new(Barrier::new(threads));
        let mut handles = Vec::new();

        for t in 0..threads as u64 {
            let idx = Arc::clone(&index);
            let bar = Arc::clone(&barrier);
            let parent = Arc::clone(&parent_node);
            handles.push(std::thread::spawn(move || {
                bar.wait();
                let mut shared_nodes = Vec::with_capacity(shared_keys.len());
                for &key in &shared_keys {
                    let block = stored_blocks(&[1, key]).remove(1);
                    shared_nodes.push(idx.get_or_create_child(&parent, &block));
                }
                for k in 0..unique_per_thread {
                    let key = 1_000 + t * 100 + k;
                    let block = stored_blocks(&[1, key]).remove(1);
                    let child = idx.get_or_create_child(&parent, &block);
                    assert_eq!(child.key, Some(LocalBlockHash(key)));
                }
                // Re-contend on a shared key after Sharded promotion
                let post_shared =
                    idx.get_or_create_child(&parent, &stored_blocks(&[1, 999]).remove(1));
                (shared_nodes, post_shared)
            }));
        }

        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for (i, _) in shared_keys.iter().enumerate() {
            let first = &results[0].0[i];
            for (nodes, _) in &results[1..] {
                assert!(Arc::ptr_eq(first, &nodes[i]));
            }
        }
        for (_, post_shared) in &results[1..] {
            assert!(Arc::ptr_eq(&results[0].1, post_shared));
        }

        assert!(matches!(
            *parent_node.children.read(),
            RoutingChildren::Sharded(_)
        ));
        assert_eq!(
            parent_node.children.read().len(),
            threads * unique_per_thread as usize + shared_keys.len() + 1
        );
    }
}
