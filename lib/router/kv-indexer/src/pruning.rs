// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pruning and TTL utilities for KV Indexers
//!
//! This module provides utilities for managing TTL-based expiration of
//! approximate-mode blocks in the radix tree.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, VecDeque, hash_map::Entry};
use std::hash::Hash;
use std::sync::{Arc, Mutex};

use dashmap::DashMap;
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};
use tokio::sync::{oneshot, watch};
use tokio::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

use crate::prelude::{
    ExternalSequenceBlockHash, KvCacheEvent, KvCacheEventData, KvCacheRemoveData, RouterEvent,
    WorkerId, WorkerWithDpRank,
};

const WORKER_EXPIRY_HEAP_REBUILD_THRESHOLD: usize = 10;
/// Approximate TTL expirations are rounded up to this interval. A non-zero TTL
/// can remain routable for up to one extra bucket interval.
const EXPIRY_BUCKET: Duration = Duration::from_millis(100);

/// Block entry tracked by [`PruneManager`] until its TTL bucket expires.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub struct BlockEntry {
    /// The key of the block entry.
    pub key: ExternalSequenceBlockHash,
    /// The worker (with dp_rank) that stored this block.
    pub worker: WorkerWithDpRank,
    /// The position of this block in the sequence (0-indexed).
    pub seq_position: usize,
}

impl PartialOrd for BlockEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BlockEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Break ties by sequence position, then by key, then by worker.
        self.seq_position
            .cmp(&other.seq_position)
            .then_with(|| self.key.cmp(&other.key))
            .then_with(|| self.worker.cmp(&other.worker))
    }
}

#[derive(Debug, Clone)]
pub struct PruneConfig {
    /// Time-to-live duration for blocks before they expire.
    pub ttl: Duration,
}

impl Default for PruneConfig {
    fn default() -> Self {
        Self {
            ttl: Duration::from_secs(120), // 120 seconds
        }
    }
}

/// A data structure to manage a collection of timers, addressable by a key.
/// Expiration times are rounded up to fixed buckets so high-churn approximate
/// routing does not push one priority-queue entry per block.
#[derive(Debug)]
pub struct PruneManager<K: Clone + Hash + Eq + Ord> {
    /// The source of truth. Maps a key to its current expiration instant.
    timers: FxHashMap<K, Instant>,

    /// Bucketed keys by expiration instant. The map key is the bucket boundary,
    /// rounded up from the precise TTL expiry.
    expirations: BTreeMap<Instant, FxHashSet<K>>,

    /// The expiration duration of the timers.
    ttl: Duration,

    /// Local origin used to make bucket boundaries stable within this manager.
    bucket_origin: Instant,
}

impl<K: Clone + Hash + Eq + Ord> PruneManager<K> {
    /// Creates a new, empty PruneManager.
    pub fn new(prune_config: PruneConfig) -> Self {
        Self::with_bucket_origin(prune_config, Instant::now())
    }

    /// Creates a new, empty PruneManager whose expiry buckets start at
    /// `bucket_origin`. A caller that drives its own clock, such as offline
    /// replay's virtual time, passes the current time on that clock, as
    /// [`PruneManager::new`] does with the wall clock.
    pub fn with_bucket_origin(prune_config: PruneConfig, bucket_origin: Instant) -> Self {
        PruneManager {
            timers: FxHashMap::default(),
            expirations: BTreeMap::new(),
            ttl: prune_config.ttl,
            bucket_origin,
        }
    }

    fn bucket_expiry(&self, expiry: Instant) -> Instant {
        let elapsed = expiry.saturating_duration_since(self.bucket_origin);
        self.bucket_origin + round_up_duration(elapsed, EXPIRY_BUCKET)
    }

    fn remove_from_bucket(&mut self, expiry: &Instant, key: &K) {
        let should_remove_bucket = if let Some(bucket) = self.expirations.get_mut(expiry) {
            bucket.remove(key);
            bucket.is_empty()
        } else {
            false
        };
        if should_remove_bucket {
            self.expirations.remove(expiry);
        }
    }

    /// Inserts a new timer or updates an existing one for the given key.
    ///
    /// # Arguments
    /// * `key` - The unique key for the timer.
    /// * `duration` - The duration from now when the timer should expire.
    pub fn insert(&mut self, keys: Vec<K>) {
        self.insert_at(keys, Instant::now());
    }

    /// Inserts timers using a caller-provided timestamp.
    pub fn insert_at(&mut self, keys: Vec<K>, now: Instant) {
        let len = keys.len();
        let expiry_time = if self.ttl.is_zero() {
            now
        } else {
            self.bucket_expiry(now + self.ttl)
        };
        let mut bucket_inserts: Option<Vec<K>> = None;

        self.timers.reserve(len);
        for key in keys {
            match self.timers.entry(key.clone()) {
                Entry::Occupied(entry) if *entry.get() == expiry_time => {
                    continue;
                }
                Entry::Occupied(mut entry) => {
                    let old_expiry = *entry.get();
                    entry.insert(expiry_time);
                    self.remove_from_bucket(&old_expiry, &key);
                }
                Entry::Vacant(entry) => {
                    entry.insert(expiry_time);
                }
            }
            bucket_inserts
                .get_or_insert_with(|| Vec::with_capacity(len))
                .push(key);
        }

        if let Some(bucket_inserts) = bucket_inserts {
            let bucket = self.expirations.entry(expiry_time).or_default();
            bucket.reserve(bucket_inserts.len());
            bucket.extend(bucket_inserts);
        }
    }

    /// Removes a timer for the given key.
    pub fn remove(&mut self, key: &K) -> bool {
        let Some(expiry) = self.timers.remove(key) else {
            return false;
        };
        self.remove_from_bucket(&expiry, key);
        true
    }

    /// Polls for expired timers and returns a list of keys for all timers
    /// that have expired up to `now`.
    pub fn pop_expired(&mut self, now: Instant) -> Vec<K> {
        let mut expired_keys = Vec::new();

        while let Some((&expiry_time, _)) = self.expirations.first_key_value() {
            if expiry_time > now {
                break;
            }

            let (_, bucket) = self.expirations.pop_first().unwrap();
            expired_keys.reserve(bucket.len());
            for key in bucket {
                if self.timers.get(&key) == Some(&expiry_time) {
                    self.timers.remove(&key);
                    expired_keys.push(key);
                }
            }
        }

        expired_keys
    }

    /// Returns the next non-stale expiry time, if it exists.
    pub fn peek_next_valid_expiry(&mut self) -> Option<Instant> {
        self.expirations
            .first_key_value()
            .map(|(&expiry, _)| expiry)
    }

    pub fn len(&self) -> usize {
        self.timers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.timers.is_empty()
    }
}

fn round_up_duration(duration: Duration, bucket: Duration) -> Duration {
    debug_assert!(!bucket.is_zero());
    let duration_ns = duration.as_nanos();
    let bucket_ns = bucket.as_nanos();
    let rounded_ns = if duration_ns == 0 {
        0
    } else {
        ((duration_ns - 1) / bucket_ns + 1) * bucket_ns
    };
    Duration::from_nanos(u64::try_from(rounded_ns).unwrap_or(u64::MAX))
}

#[derive(Debug)]
struct WorkerPruneState {
    timers: PruneManager<BlockEntry>,
    // Expiration authorizes a removal until a refresh or explicit reset revokes
    // it. Keep this separate from the delivery queue: a removal may already be
    // queued on an indexer worker when the same block is refreshed.
    pending_expirations: FxHashSet<BlockEntry>,
}

impl WorkerPruneState {
    fn new(config: PruneConfig) -> Self {
        Self {
            timers: PruneManager::new(config),
            pending_expirations: FxHashSet::default(),
        }
    }

    fn insert_block_entries(&mut self, entries: Vec<BlockEntry>, now: Instant) {
        if !self.pending_expirations.is_empty() {
            for entry in &entries {
                self.pending_expirations.remove(entry);
            }
        }
        self.timers.insert_at(entries, now);
    }

    fn remove_block_entry(&mut self, entry: &BlockEntry) {
        self.timers.remove(entry);
        self.pending_expirations.remove(entry);
    }

    fn peek_next_valid_expiry(&mut self) -> Option<Instant> {
        self.timers.peek_next_valid_expiry()
    }
}

#[derive(Clone)]
pub struct WorkerPruneManager {
    inner: Arc<WorkerPruneManagerInner>,
}

struct WorkerPruneManagerInner {
    config: PruneConfig,
    // Indexers deliver expired entries to a separate mutation lane and acknowledge
    // them there. Standalone users finish ownership when they drain the entries.
    fence_removes: bool,
    workers: DashMap<WorkerWithDpRank, Mutex<WorkerPruneState>, FxBuildHasher>,
    next_expiries: Mutex<BinaryHeap<(Reverse<Instant>, WorkerWithDpRank)>>,
    pending_removes: Mutex<VecDeque<BlockEntry>>,
    ready_tx: watch::Sender<u64>,
    schedule_tx: watch::Sender<u64>,
    cancel: CancellationToken,
}

impl Drop for WorkerPruneManagerInner {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

impl WorkerPruneManager {
    /// How long an entry lives before it is pruned.
    pub fn ttl(&self) -> Duration {
        self.inner.config.ttl
    }

    pub fn new(config: PruneConfig) -> Self {
        Self::build(config, false)
    }

    pub(crate) fn for_indexer(config: PruneConfig) -> Self {
        Self::build(config, true)
    }

    fn build(config: PruneConfig, fence_removes: bool) -> Self {
        let (ready_tx, _) = watch::channel(0);
        let (schedule_tx, schedule_rx) = watch::channel(0);
        let inner = Arc::new(WorkerPruneManagerInner {
            config,
            fence_removes,
            workers: DashMap::with_hasher(FxBuildHasher),
            next_expiries: Mutex::new(BinaryHeap::new()),
            pending_removes: Mutex::new(VecDeque::new()),
            ready_tx,
            schedule_tx,
            cancel: CancellationToken::new(),
        });

        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(Self::ttl_task(Arc::clone(&inner), schedule_rx));
        }

        Self { inner }
    }

    async fn ttl_task(inner: Arc<WorkerPruneManagerInner>, mut schedule_rx: watch::Receiver<u64>) {
        loop {
            let Some(next_expiry) = inner.next_global_expiry() else {
                tokio::select! {
                    _ = inner.cancel.cancelled() => break,
                    changed = schedule_rx.changed() => {
                        if changed.is_err() {
                            break;
                        }
                    }
                }
                continue;
            };

            tokio::select! {
                _ = inner.cancel.cancelled() => break,
                _ = tokio::time::sleep_until(next_expiry) => {
                    inner.queue_due(Instant::now());
                }
                changed = schedule_rx.changed() => {
                    if changed.is_err() {
                        break;
                    }
                }
            }
        }
    }

    pub fn insert_block_entries(&self, entries: Vec<BlockEntry>) {
        if entries.is_empty() {
            return;
        }

        let now = Instant::now();
        let mut by_worker: FxHashMap<WorkerWithDpRank, Vec<BlockEntry>> =
            FxHashMap::with_capacity_and_hasher(entries.len(), FxBuildHasher);
        for entry in entries {
            by_worker.entry(entry.worker).or_default().push(entry);
        }

        let mut should_bump_schedule = false;
        for (worker, worker_entries) in by_worker {
            should_bump_schedule |=
                self.insert_worker_block_entries_at(worker, worker_entries, now);
        }

        if should_bump_schedule {
            self.inner.bump_schedule();
        }
    }

    pub fn insert_worker_block_entries(&self, worker: WorkerWithDpRank, entries: Vec<BlockEntry>) {
        if entries.is_empty() {
            return;
        }

        if self.insert_worker_block_entries_at(worker, entries, Instant::now()) {
            self.inner.bump_schedule();
        }
    }

    fn insert_worker_block_entries_at(
        &self,
        worker: WorkerWithDpRank,
        entries: Vec<BlockEntry>,
        now: Instant,
    ) -> bool {
        let (old_next, new_next) = {
            let state =
                self.inner.workers.entry(worker).or_insert_with(|| {
                    Mutex::new(WorkerPruneState::new(self.inner.config.clone()))
                });
            let mut state = state.lock().expect("worker prune state mutex poisoned");
            let old_next = state.peek_next_valid_expiry();
            state.insert_block_entries(entries, now);
            let new_next = state.peek_next_valid_expiry();
            (old_next, new_next)
        };

        match (old_next, new_next) {
            (None, Some(next_expiry)) => {
                self.inner.push_worker_expiry(worker, next_expiry);
                true
            }
            (Some(old_next), Some(new_next)) if new_next < old_next => {
                tracing::warn!(
                    worker_id = worker.worker_id,
                    dp_rank = worker.dp_rank,
                    ?old_next,
                    ?new_next,
                    "Approximate prune expiry moved earlier during insert; rescheduling"
                );
                debug_assert!(
                    new_next >= old_next,
                    "approximate prune expiry moved earlier during insert"
                );
                self.inner.push_worker_expiry(worker, new_next);
                true
            }
            _ => false,
        }
    }

    pub fn remove_block_entries(&self, entries: &[BlockEntry]) {
        if entries.is_empty() {
            return;
        }

        let removed_entries: FxHashSet<_> = entries.iter().copied().collect();
        let mut by_worker: FxHashMap<WorkerWithDpRank, Vec<BlockEntry>> =
            FxHashMap::with_capacity_and_hasher(entries.len(), FxBuildHasher);
        for entry in entries {
            by_worker.entry(entry.worker).or_default().push(*entry);
        }

        for (worker, worker_entries) in by_worker {
            let next_expiry = {
                let Some(state) = self.inner.workers.get(&worker) else {
                    continue;
                };
                let mut state = state.lock().expect("worker prune state mutex poisoned");
                for entry in &worker_entries {
                    state.remove_block_entry(entry);
                }
                state.peek_next_valid_expiry()
            };
            if let Some(next_expiry) = next_expiry {
                self.inner.push_worker_expiry(worker, next_expiry);
            }
        }

        self.inner
            .pending_removes
            .lock()
            .expect("pending prune remove queue mutex poisoned")
            .retain(|entry| !removed_entries.contains(entry));
        self.inner.bump_schedule();
    }

    pub fn remove_worker(&self, worker_id: WorkerId) {
        let workers: Vec<_> = self
            .inner
            .workers
            .iter()
            .filter_map(|entry| {
                let worker = *entry.key();
                (worker.worker_id == worker_id).then_some(worker)
            })
            .collect();
        for worker in workers {
            self.inner.workers.remove(&worker);
        }
        self.inner
            .pending_removes
            .lock()
            .expect("pending prune remove queue mutex poisoned")
            .retain(|entry| entry.worker.worker_id != worker_id);
        self.inner.bump_schedule();
    }

    pub fn remove_worker_dp_rank(&self, worker: WorkerWithDpRank) {
        self.inner.workers.remove(&worker);
        self.inner
            .pending_removes
            .lock()
            .expect("pending prune remove queue mutex poisoned")
            .retain(|entry| entry.worker != worker);
        self.inner.bump_schedule();
    }

    pub fn drain_due_and_pending(&self, now: Instant) -> Vec<BlockEntry> {
        self.inner.queue_due(now);
        self.drain_pending_removes()
    }

    pub fn drain_pending_removes(&self) -> Vec<BlockEntry> {
        self.inner
            .pending_removes
            .lock()
            .expect("pending prune remove queue mutex poisoned")
            .drain(..)
            .collect()
    }

    /// Consume still-current expiration ownership immediately before applying
    /// a remove. The caller must serialize this check and backend application
    /// with successful stores and retention changes for the same worker. An old
    /// delivery may consume a newer authorization only after the current copy
    /// has independently expired again; that copy is then eligible for removal.
    pub(crate) fn take_pending_expirations(
        &self,
        worker: WorkerWithDpRank,
        mut entries: Vec<BlockEntry>,
    ) -> Vec<BlockEntry> {
        let Some(state) = self.inner.workers.get(&worker) else {
            return Vec::new();
        };
        let mut state = state.lock().expect("worker prune state mutex poisoned");
        entries.retain(|entry| state.pending_expirations.remove(entry));
        entries
    }

    pub fn subscribe_ready(&self) -> watch::Receiver<u64> {
        self.inner.ready_tx.subscribe()
    }

    pub fn shutdown(&self) {
        self.inner.cancel.cancel();
    }
}

/// TTL mutations applied on the same FIFO as the worker's backend events.
/// Registration follows successful application even if the caller drops its
/// acknowledgement; expiration is revalidated only when removal reaches the lane.
pub(crate) struct ApproximateTtlTask {
    manager: WorkerPruneManager,
    entries: Vec<BlockEntry>,
    operation: ApproximateTtlOperation,
}

enum ApproximateTtlOperation {
    Store {
        event: RouterEvent,
        response: oneshot::Sender<bool>,
    },
    Remove {
        worker: WorkerWithDpRank,
        event_id: u64,
    },
}

pub(crate) struct PendingTtlStore {
    manager: WorkerPruneManager,
    worker: WorkerWithDpRank,
    entries: Vec<BlockEntry>,
    response: oneshot::Sender<bool>,
}

pub(crate) enum PreparedTtlTask {
    Store(RouterEvent, PendingTtlStore),
    Remove(ApproximateTtlTask),
}

impl PendingTtlStore {
    pub(crate) fn complete(self, applied: bool) {
        if applied {
            self.manager
                .insert_worker_block_entries(self.worker, self.entries);
        }
        let _ = self.response.send(applied);
    }
}

impl ApproximateTtlTask {
    pub(crate) fn store(
        manager: WorkerPruneManager,
        event: RouterEvent,
        entries: Vec<BlockEntry>,
        response: oneshot::Sender<bool>,
    ) -> Self {
        Self {
            manager,
            entries,
            operation: ApproximateTtlOperation::Store { event, response },
        }
    }

    pub(crate) fn remove(
        manager: WorkerPruneManager,
        worker: WorkerWithDpRank,
        entries: Vec<BlockEntry>,
        event_id: u64,
    ) -> Self {
        Self {
            manager,
            entries,
            operation: ApproximateTtlOperation::Remove { worker, event_id },
        }
    }

    pub(crate) fn prepare(self) -> PreparedTtlTask {
        if !matches!(self.operation, ApproximateTtlOperation::Store { .. }) {
            return PreparedTtlTask::Remove(self);
        }
        let ApproximateTtlOperation::Store { event, response } = self.operation else {
            unreachable!()
        };
        let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
        PreparedTtlTask::Store(
            event,
            PendingTtlStore {
                manager: self.manager,
                worker,
                entries: self.entries,
                response,
            },
        )
    }

    pub(crate) fn into_remove_event(self) -> Option<RouterEvent> {
        let ApproximateTtlOperation::Remove { worker, event_id } = self.operation else {
            unreachable!("store must be extracted before removal")
        };
        let mut entries = self.manager.take_pending_expirations(worker, self.entries);
        if entries.is_empty() {
            return None;
        }
        entries.sort_unstable_by_key(|entry| entry.key);
        entries.dedup_by_key(|entry| entry.key);
        Some(RouterEvent::new(
            worker.worker_id,
            KvCacheEvent {
                event_id,
                data: KvCacheEventData::Removed(KvCacheRemoveData {
                    block_hashes: entries.into_iter().map(|entry| entry.key).collect(),
                }),
                dp_rank: worker.dp_rank,
            },
        ))
    }
}

impl WorkerPruneManagerInner {
    fn bump_sender(sender: &watch::Sender<u64>) {
        let next = sender.borrow().wrapping_add(1);
        let _ = sender.send(next);
    }

    fn bump_schedule(&self) {
        Self::bump_sender(&self.schedule_tx);
    }

    fn bump_ready(&self) {
        Self::bump_sender(&self.ready_tx);
    }

    fn push_worker_expiry(&self, worker: WorkerWithDpRank, expiry: Instant) {
        self.next_expiries
            .lock()
            .expect("worker expiry index mutex poisoned")
            .push((Reverse(expiry), worker));
        self.rebuild_worker_expiry_heap_if_needed();
    }

    fn rebuild_worker_expiry_heap_if_needed(&self) {
        let workers_len = self.workers.len();
        if workers_len == 0 {
            return;
        }

        let should_rebuild = {
            let expiries = self
                .next_expiries
                .lock()
                .expect("worker expiry index mutex poisoned");
            expiries.len() > workers_len * WORKER_EXPIRY_HEAP_REBUILD_THRESHOLD
        };
        if !should_rebuild {
            return;
        }

        let mut rebuilt = BinaryHeap::new();
        for entry in self.workers.iter() {
            let worker = *entry.key();
            let next_expiry = entry
                .value()
                .lock()
                .expect("worker prune state mutex poisoned")
                .peek_next_valid_expiry();
            if let Some(next_expiry) = next_expiry {
                rebuilt.push((Reverse(next_expiry), worker));
            }
        }

        *self
            .next_expiries
            .lock()
            .expect("worker expiry index mutex poisoned") = rebuilt;
    }

    fn next_global_expiry(&self) -> Option<Instant> {
        loop {
            let candidate = self
                .next_expiries
                .lock()
                .expect("worker expiry index mutex poisoned")
                .peek()
                .copied();
            let (Reverse(expiry), worker) = candidate?;

            let next_valid = self.workers.get(&worker).and_then(|state| {
                state
                    .lock()
                    .expect("worker prune state mutex poisoned")
                    .peek_next_valid_expiry()
            });

            if next_valid == Some(expiry) {
                return Some(expiry);
            }

            let mut expiries = self
                .next_expiries
                .lock()
                .expect("worker expiry index mutex poisoned");
            if expiries.peek().copied() != candidate {
                continue;
            }
            expiries.pop();
            if let Some(next_valid) = next_valid {
                expiries.push((Reverse(next_valid), worker));
            }
        }
    }

    fn queue_due(&self, now: Instant) {
        let mut expired = Vec::new();

        loop {
            let mut expiries = self
                .next_expiries
                .lock()
                .expect("worker expiry index mutex poisoned");
            let Some((Reverse(expiry), _)) = expiries.peek().copied() else {
                break;
            };
            if expiry > now {
                break;
            }
            let Some((Reverse(expiry), worker)) = ({ expiries.pop() }) else {
                break;
            };
            drop(expiries);

            let (mut worker_expired, next_expiry) = {
                let Some(state) = self.workers.get(&worker) else {
                    continue;
                };
                let mut state = state.lock().expect("worker prune state mutex poisoned");
                let next_valid = state.peek_next_valid_expiry();
                if next_valid != Some(expiry) {
                    (Vec::new(), next_valid)
                } else {
                    let expired = state.timers.pop_expired(now);
                    if self.fence_removes {
                        state.pending_expirations.extend(expired.iter().copied());
                    }
                    let next_expiry = state.peek_next_valid_expiry();
                    (expired, next_expiry)
                }
            };

            if let Some(next_expiry) = next_expiry {
                self.push_worker_expiry(worker, next_expiry);
            }
            expired.append(&mut worker_expired);
        }

        if expired.is_empty() {
            return;
        }

        self.pending_removes
            .lock()
            .expect("pending prune remove queue mutex poisoned")
            .extend(expired);
        self.bump_ready();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::WorkerWithDpRank;
    use tokio::time::{self, Duration, Instant};

    impl<T: Clone + Hash + Eq + Ord> PruneManager<T> {
        pub fn get_expiry(&self, key: &T) -> Option<&Instant> {
            self.timers.get(key)
        }
    }

    impl WorkerPruneManager {
        fn worker_expiry_heap_len(&self) -> usize {
            self.inner
                .next_expiries
                .lock()
                .expect("worker expiry index mutex poisoned")
                .len()
        }
    }

    fn test_block(worker: WorkerWithDpRank, key: u64, seq_position: usize) -> BlockEntry {
        BlockEntry {
            key: ExternalSequenceBlockHash(key),
            worker,
            seq_position,
        }
    }

    #[rstest::rstest]
    #[case::refresh("refresh")]
    #[case::forget("forget")]
    #[case::rank_reset("rank")]
    #[case::worker_removal("worker")]
    #[tokio::test(start_paused = true)]
    async fn pending_expiration_is_revoked_after_dequeue(#[case] change: &str) {
        let ttl = Duration::from_secs(10);
        let manager = WorkerPruneManager::for_indexer(PruneConfig { ttl });
        let worker = WorkerWithDpRank::new(7, 0);
        let block = test_block(worker, 42, 0);
        manager.insert_block_entries(vec![block]);
        time::advance(ttl).await;
        let expired = manager.drain_due_and_pending(Instant::now());
        assert_eq!(expired, vec![block]);

        match change {
            "refresh" => manager.insert_block_entries(vec![block]),
            "forget" => manager.remove_block_entries(&[block]),
            "rank" => manager.remove_worker_dp_rank(worker),
            "worker" => manager.remove_worker(worker.worker_id),
            _ => unreachable!(),
        }
        assert!(manager.take_pending_expirations(worker, expired).is_empty());

        // Revocation must not prevent a later, independently authorized expiry.
        manager.insert_block_entries(vec![block]);
        time::advance(ttl).await;
        let expired = manager.drain_due_and_pending(Instant::now());
        assert_eq!(
            manager.take_pending_expirations(worker, expired.clone()),
            vec![block]
        );
        assert!(manager.take_pending_expirations(worker, expired).is_empty());
        manager.shutdown();
    }

    #[tokio::test(start_paused = true)]
    async fn delayed_delivery_can_consume_a_later_legitimate_expiration_once() {
        let ttl = Duration::from_secs(10);
        let manager = WorkerPruneManager::for_indexer(PruneConfig { ttl });
        let worker = WorkerWithDpRank::new(7, 0);
        let block = test_block(worker, 42, 0);
        manager.insert_block_entries(vec![block]);
        time::advance(ttl).await;
        let old_delivery = manager.drain_due_and_pending(Instant::now());
        manager.insert_block_entries(vec![block]);
        time::advance(ttl).await;
        let new_delivery = manager.drain_due_and_pending(Instant::now());
        assert_eq!(old_delivery, vec![block]);
        assert_eq!(new_delivery, vec![block]);
        assert_eq!(
            manager.take_pending_expirations(worker, old_delivery),
            vec![block]
        );
        assert!(
            manager
                .take_pending_expirations(worker, new_delivery)
                .is_empty()
        );
        manager.shutdown();
    }

    #[tokio::test(start_paused = true)]
    async fn public_worker_prune_drain_releases_expired_block_keys() {
        let manager = WorkerPruneManager::new(PruneConfig {
            ttl: Duration::ZERO,
        });
        let worker = WorkerWithDpRank::new(7, 0);
        for batch in 0..4 {
            let entries = (0..32)
                .map(|i| test_block(worker, batch * 32 + i, 0))
                .collect();
            manager.insert_worker_block_entries(worker, entries);
            let expired = manager.drain_due_and_pending(Instant::now());
            assert_eq!(expired.len(), 32);
            assert!(
                manager.take_pending_expirations(worker, expired).is_empty(),
                "a public drain must not retain authorization for already delivered blocks",
            );
        }
        manager.shutdown();
    }

    /// Validate basic insert / expiry behaviour of [`PruneManager`].
    #[test]
    fn test_prune_manager_expiry() {
        const TTL: Duration = Duration::from_millis(50);
        let prune_config = PruneConfig { ttl: TTL };
        let mut pm: PruneManager<u32> = PruneManager::new(prune_config);

        let now = pm.bucket_origin + Duration::from_millis(1);
        pm.insert_at(vec![1, 2, 3], now);
        let expiry = *pm.get_expiry(&1).expect("expiry missing after insert");
        assert_eq!(pm.get_expiry(&2), Some(&expiry));
        assert_eq!(pm.get_expiry(&3), Some(&expiry));
        assert!(expiry >= now + TTL);

        let expired = pm.pop_expired(expiry);
        assert_eq!(expired.len(), 3);
        assert!(pm.get_expiry(&1).is_none());
        assert!(pm.get_expiry(&2).is_none());
        assert!(pm.get_expiry(&3).is_none());
    }

    #[test]
    fn test_prune_manager_buckets_nearby_expiries() {
        const TTL: Duration = Duration::from_millis(50);
        let prune_config = PruneConfig { ttl: TTL };
        let mut pm: PruneManager<u32> = PruneManager::new(prune_config);

        let now = pm.bucket_origin + Duration::from_millis(1);
        pm.insert_at(vec![1], now);
        pm.insert_at(vec![2], now + Duration::from_millis(20));

        let expiry = *pm.get_expiry(&1).expect("expiry missing for key 1");
        assert_eq!(pm.get_expiry(&2), Some(&expiry));
        assert_eq!(pm.expirations.len(), 1);

        assert!(pm.remove(&1));
        assert_eq!(pm.expirations.len(), 1);
        assert!(pm.remove(&2));
        assert!(pm.expirations.is_empty());
    }

    #[test]
    fn test_prune_manager_same_bucket_update_dedupes() {
        const TTL: Duration = Duration::from_millis(50);
        let prune_config = PruneConfig { ttl: TTL };
        let mut pm: PruneManager<u32> = PruneManager::new(prune_config);

        let now = pm.bucket_origin + Duration::from_millis(1);
        pm.insert_at(vec![42], now);
        let expiry = *pm.get_expiry(&42).expect("expiry missing for key 42");

        pm.insert_at(vec![42], now + Duration::from_millis(20));

        assert_eq!(pm.get_expiry(&42), Some(&expiry));
        assert_eq!(pm.expirations.len(), 1);
        assert_eq!(pm.expirations.get(&expiry).map(FxHashSet::len), Some(1));
        assert_eq!(pm.pop_expired(expiry), vec![42]);
        assert!(pm.is_empty());
    }

    #[test]
    fn test_prune_manager_zero_ttl_expires_immediately() {
        let prune_config = PruneConfig {
            ttl: Duration::ZERO,
        };
        let mut pm: PruneManager<u32> = PruneManager::new(prune_config);

        let now = pm.bucket_origin + Duration::from_millis(1);
        pm.insert_at(vec![7], now);

        assert_eq!(pm.get_expiry(&7), Some(&now));
        assert_eq!(pm.pop_expired(now), vec![7]);
        assert!(pm.is_empty());
    }

    /// Validate that reinserting an existing key extends its TTL and prevents premature expiry.
    #[test]
    fn test_prune_manager_update_resets_ttl() {
        const TTL: Duration = Duration::from_millis(50);
        let prune_config = PruneConfig { ttl: TTL };
        let mut pm: PruneManager<u32> = PruneManager::new(prune_config);

        let now = pm.bucket_origin + Duration::from_millis(1);
        pm.insert_at(vec![42], now);
        let first_expiry = *pm
            .get_expiry(&42)
            .expect("expiry missing after first insert");

        pm.insert_at(vec![42], now + EXPIRY_BUCKET);
        let second_expiry = *pm
            .get_expiry(&42)
            .expect("expiry missing after reinsertion");

        assert!(second_expiry > first_expiry);

        let expired = pm.pop_expired(first_expiry);
        assert!(expired.is_empty());

        let expired_after = pm.pop_expired(second_expiry);
        assert_eq!(expired_after, vec![42]);
    }

    #[test]
    fn repeated_inserts_for_one_rank_keep_one_heap_entry() {
        let manager = WorkerPruneManager::new(PruneConfig {
            ttl: Duration::from_secs(60),
        });
        let worker = WorkerWithDpRank::from_worker_id(7);

        for idx in 0..=WORKER_EXPIRY_HEAP_REBUILD_THRESHOLD {
            manager.insert_block_entries(vec![test_block(worker, 100 + idx as u64, idx)]);
        }

        assert_eq!(manager.worker_expiry_heap_len(), 1);
        manager.shutdown();
    }

    #[tokio::test(start_paused = true)]
    async fn test_worker_expiry_queue_drains_staggered_workers() {
        const TTL: Duration = Duration::from_secs(10);
        let manager = WorkerPruneManager::new(PruneConfig { ttl: TTL });
        let first_worker = WorkerWithDpRank::from_worker_id(1);
        let second_worker = WorkerWithDpRank::from_worker_id(2);

        let first = test_block(first_worker, 101, 0);
        let second = test_block(second_worker, 202, 0);

        manager.insert_block_entries(vec![first]);
        time::advance(Duration::from_secs(5)).await;
        manager.insert_block_entries(vec![second]);

        time::advance(Duration::from_secs(5)).await;
        assert_eq!(manager.drain_due_and_pending(Instant::now()), vec![first]);

        time::advance(Duration::from_secs(5)).await;
        assert_eq!(manager.drain_due_and_pending(Instant::now()), vec![second]);
        manager.shutdown();
    }

    #[tokio::test(start_paused = true)]
    async fn test_worker_expiry_queue_ignores_stale_global_entries() {
        const TTL: Duration = Duration::from_secs(10);
        let manager = WorkerPruneManager::new(PruneConfig { ttl: TTL });
        let worker = WorkerWithDpRank::from_worker_id(7);
        let block = test_block(worker, 707, 0);

        manager.insert_block_entries(vec![block]);
        time::advance(Duration::from_secs(5)).await;
        manager.insert_block_entries(vec![block]);

        time::advance(Duration::from_secs(5)).await;
        assert!(manager.drain_due_and_pending(Instant::now()).is_empty());

        time::advance(Duration::from_secs(5)).await;
        assert_eq!(manager.drain_due_and_pending(Instant::now()), vec![block]);
        manager.shutdown();
    }
}
