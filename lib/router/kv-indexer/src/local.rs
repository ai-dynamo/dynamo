// SPDX-FileCopyrightText: Copyright (c) 2024-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex, OnceLock},
};

use async_trait::async_trait;
use tokio::sync::futures::OwnedNotified;
use tokio::sync::{Notify, mpsc};
use tokio_util::sync::CancellationToken;

use super::{
    GetWorkersRequest, KvCacheGroupResidency, KvEventSender, KvIndexer, KvIndexerInterface,
    KvIndexerMetrics, KvRouterError, LowerTierIndexer, ThreadPoolIndexer, WorkerKvQueryResponse,
    record_unsupported_residency_event,
};
use crate::prelude::*;

type LowerTierRegistry = Arc<Mutex<HashMap<StorageTier, Arc<ThreadPoolIndexer<LowerTierIndexer>>>>>;

#[cfg(test)]
use super::DumpRequest;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(test)]
use tokio::time::Duration;

// -------------------------------------------------
// Decentralized router: LocalKvIndexer for workers
// -------------------------------------------------

/// Full tree dump taken when `base_event_id` was the newest buffered event.
///
/// A cache hit returns this dump followed by the buffered events after `base_event_id`.
/// The dump itself is never modified, so a hit clones only the `Arc` under the state lock.
struct CachedRecoverySnapshot {
    events: Arc<Vec<RouterEvent>>,
    base_event_id: u64,
}

/// Recent-event buffer and the recovery snapshot cache built on top of it.
///
/// They share one lock so that recording an invalidating event, and checking that the
/// buffered tail still extends the cached snapshot, are each atomic.
struct RecoveryState {
    /// Circular buffer of recent events.
    ///
    /// NOTE: One `LocalKvIndexer` belongs to one rank publisher, so its sequence and any latest
    /// `Cleared` event are rank-local. Do not merge independent rank streams into this buffer.
    buffer: VecDeque<RouterEvent>,
    /// Maximum number of events to keep in buffer
    max_buffer_size: usize, // Router sets this to WORKER_KV_INDEXER_BUFFER_SIZE
    /// Bumped by `Cleared` events and event-id gaps. A dump started under an older
    /// generation is still returned to its own requester but is never cached.
    generation: u64,
    cached: Option<CachedRecoverySnapshot>,
    /// Single-flight dump build. Requesters that find it wait, then re-check the cache
    /// instead of taking the builder's response: they may have observed events newer than
    /// the build's base, and their response must cover those.
    building: Option<Arc<Notify>>,
}

impl RecoveryState {
    fn new(max_buffer_size: usize) -> Self {
        Self {
            buffer: VecDeque::with_capacity(max_buffer_size),
            max_buffer_size,
            generation: 0,
            cached: None,
            building: None,
        }
    }

    fn last_event_id(&self) -> Option<u64> {
        self.buffer.back().map(|event| event.event.event_id)
    }

    /// Record an applied event and return any snapshot it made unusable, so the caller
    /// can free it outside the lock.
    fn record(&mut self, event: RouterEvent) -> Option<CachedRecoverySnapshot> {
        let mut invalidates = matches!(event.event.data, KvCacheEventData::Cleared);

        // Check that event id is consecutive to last one
        if let Some(last_event_id) = self.last_event_id()
            && event.event.event_id != last_event_id + 1
        {
            invalidates = true;
            tracing::error!(
                worker_id = event.worker_id,
                expected = last_event_id + 1,
                got = event.event.event_id,
                "Non-consecutive KV event id; buffer may have gaps"
            );
        }
        tracing::debug!(
            "Recorded event {:?} in buffer, now size is {}",
            event,
            self.buffer.len()
        );

        self.buffer.push_back(event);
        while self.buffer.len() > self.max_buffer_size {
            self.buffer.pop_front();
        }

        if invalidates {
            self.generation = self.generation.wrapping_add(1);
            return self.cached.take();
        }
        // An expired snapshot can never be served again; free it now rather than on the
        // next recovery query, which may never come.
        if self
            .cached
            .as_ref()
            .is_some_and(|cached| self.snapshot_expired(cached.base_event_id))
        {
            return self.cached.take();
        }
        None
    }

    /// Whether more events were appended after `base_event_id` than a cached snapshot may
    /// carry as a tail. The budget is half the buffer, so an unexpired tail is always buffered.
    fn snapshot_expired(&self, base_event_id: u64) -> bool {
        let appended = self
            .last_event_id()
            .unwrap_or(0)
            .saturating_sub(base_event_id);
        appended > (self.max_buffer_size / 2) as u64
    }

    /// Buffered events after the snapshot's base, or `None` if they cannot extend it.
    fn snapshot_tail(&self, cached: &CachedRecoverySnapshot) -> Option<Vec<RouterEvent>> {
        if self.snapshot_expired(cached.base_event_id) {
            return None;
        }
        let tail_len = self
            .last_event_id()
            .unwrap_or(0)
            .checked_sub(cached.base_event_id)?;
        // Every event after the base was recorded while this snapshot was current, and any
        // gap would have invalidated it, so the tail is exactly the newest `tail_len` events.
        let tail_len = usize::try_from(tail_len)
            .ok()
            .filter(|&tail_len| tail_len <= self.buffer.len())?;
        let tail = self.buffer.range(self.buffer.len() - tail_len..);
        debug_assert!(
            tail.clone()
                .next()
                .is_none_or(|event| event.event.event_id == cached.base_event_id + 1)
        );
        tail.clone()
            .all(|event| {
                matches!(
                    event.event.data,
                    KvCacheEventData::Stored(_) | KvCacheEventData::Removed(_)
                )
            })
            .then(|| tail.cloned().collect())
    }
}

enum DumpPlan {
    Immediate(WorkerKvQueryResponse),
    RequiresDump,
}

enum DumpDecision {
    Cached {
        snapshot: Arc<Vec<RouterEvent>>,
        tail: Vec<RouterEvent>,
        last_event_id: u64,
    },
    Wait(OwnedNotified),
    Build(DumpBuild),
}

/// Ownership of the single in-flight dump build.
///
/// Dropping it releases the build slot and wakes waiters, including when the build task
/// panics or is cancelled, so waiters never hang on an abandoned build.
struct DumpBuild {
    state: Arc<parking_lot::Mutex<RecoveryState>>,
    notify: Arc<Notify>,
    generation: u64,
    base_event_id: u64,
}

impl DumpBuild {
    /// Return the dump to the requester that started the build, caching it unless the
    /// build raced an invalidation or has already expired.
    fn finish(self, dump: Result<Vec<RouterEvent>, KvRouterError>) -> WorkerKvQueryResponse {
        let last_event_id = self.base_event_id;
        let events = match dump {
            Ok(events) => events,
            Err(error) => {
                tracing::warn!("Failed to build recovery dump: {error}");
                return WorkerKvQueryResponse::TreeDumpFailed {
                    last_event_id,
                    message: error.to_string(),
                };
            }
        };
        let represented_blocks = events
            .iter()
            .map(|event| match &event.event.data {
                KvCacheEventData::Stored(store) => store.blocks.len(),
                _ => 0,
            })
            .sum::<usize>();
        tracing::info!(
            event_count = events.len(),
            represented_block_count = represented_blocks,
            last_event_id,
            "Built compressed radix recovery dump"
        );

        let events = Arc::new(events);
        self.release(Some(&events));
        let events = Arc::try_unwrap(events).unwrap_or_else(|events| events.as_ref().clone());
        WorkerKvQueryResponse::TreeDump {
            events,
            last_event_id,
            reset_scope: ResetScope::All,
        }
    }

    /// Clear the build slot if this build still holds it, cache `events` when still valid,
    /// and wake waiters. Idempotent.
    fn release(&self, events: Option<&Arc<Vec<RouterEvent>>>) {
        {
            let mut state = self.state.lock();
            if !state
                .building
                .as_ref()
                .is_some_and(|building| Arc::ptr_eq(building, &self.notify))
            {
                return;
            }
            state.building = None;
            if let Some(events) = events
                && state.generation == self.generation
                && !state.snapshot_expired(self.base_event_id)
            {
                state.cached = Some(CachedRecoverySnapshot {
                    events: events.clone(),
                    base_event_id: self.base_event_id,
                });
            }
        }
        self.notify.notify_waiters();
    }
}

impl Drop for DumpBuild {
    fn drop(&mut self) {
        self.release(None);
    }
}

/// A thin wrapper around KvIndexer that buffers recent events
/// (e.g. which may be queued by router upon startup)
///
pub struct LocalKvIndexer {
    /// The underlying indexer
    indexer: KvIndexer,
    /// Lazily-created exact lower-tier indexes partitioned by storage tier.
    lower_tier_indexers: LowerTierRegistry,
    group_residency: Arc<KvCacheGroupResidency>,
    partial_tails: Arc<OnceLock<super::PartialTailIndex>>,
    /// Recent-event buffer, cached recovery snapshot, and single-flight dump state.
    /// Never held across `.await`.
    recovery: Arc<parking_lot::Mutex<RecoveryState>>,
    /// Shared metrics handle, also wired into lazily created lower-tier
    /// indexers so HostPinned/Disk/External traffic is counted too.
    metrics: Arc<KvIndexerMetrics>,
    #[cfg(test)]
    dump_build_count: AtomicUsize,
    #[cfg(test)]
    dump_build_delay: Mutex<Option<Duration>>,
}

impl LocalKvIndexer {
    /// create a new LocalKvIndexer pointing to a KvIndexer.
    pub fn new(
        token: CancellationToken,
        kv_block_size: u32,
        metrics: Arc<KvIndexerMetrics>,
        max_buffer_size: usize,
    ) -> Self {
        Self::from_primary(
            KvIndexer::new(token, kv_block_size, metrics.clone()),
            metrics,
            max_buffer_size,
        )
    }

    fn from_primary(
        indexer: KvIndexer,
        metrics: Arc<KvIndexerMetrics>,
        max_buffer_size: usize,
    ) -> Self {
        Self {
            indexer,
            metrics,
            lower_tier_indexers: Arc::new(Mutex::new(HashMap::new())),
            // Only dumps read a worker's own checkpoints.
            group_residency: Arc::new(KvCacheGroupResidency::for_dumps()),
            partial_tails: Arc::new(OnceLock::new()),
            recovery: Arc::new(parking_lot::Mutex::new(RecoveryState::new(max_buffer_size))),
            #[cfg(test)]
            dump_build_count: AtomicUsize::new(0),
            #[cfg(test)]
            dump_build_delay: Mutex::new(None),
        }
    }

    /// See [`KvCacheGroupResidency::declare_layout`].
    pub fn declare_recurrent_layout(&self, worker: WorkerWithDpRank) {
        self.group_residency
            .declare_layout(ResidencyOwner::worker(worker));
    }

    #[cfg(test)]
    pub fn get_all_events_in_buffer(&self) -> Vec<RouterEvent> {
        self.recovery.lock().buffer.iter().cloned().collect()
    }

    /// Query events by ID range, returning a recovery-equivalent suffix for `[start_id, end_id]`.
    ///
    /// ### Arguments
    ///
    /// * `start_id` - Starting event ID (inclusive). If `None`, dumps entire tree.
    /// * `end_id` - Ending event ID (inclusive). Used for validation and
    ///   `TooNew` responses; successful buffer-backed responses may still
    ///   return through the newest buffered event.
    ///
    /// ### Returns
    ///
    /// - `Events`: Buffered events with original IDs through the current buffered tail,
    ///   plus the buffered `last_event_id`. If the buffered suffix contains an all-domain
    ///   `Cleared` event, events before the last such clear may be omitted because it supersedes
    ///   every residency owned by this rank publisher.
    /// - `TreeDump`: Full tree dump with synthetic IDs and the worker's latest real event ID (when range is too old or unspecified)
    /// - `TooNew`: Error when requested range is newer than available data
    /// - `InvalidRange`: Error when end_id < start_id
    pub async fn get_events_in_id_range(
        &self,
        start_id: Option<u64>,
        end_id: Option<u64>,
    ) -> WorkerKvQueryResponse {
        match self.classify_query(start_id, end_id) {
            DumpPlan::Immediate(response) => response,
            DumpPlan::RequiresDump => self.get_cached_or_fresh_dump().await,
        }
    }

    /// Check if a query can likely be served from the buffer (fast path).
    /// Returns true if:
    /// - start_id is Some (not a full dump request)
    /// - buffer is not empty
    /// - start_id is within or after the buffer range
    ///
    /// Note: This is a heuristic - the buffer state may change between this check
    /// and the actual query, so a tree dump may still occur even if this returns true.
    pub fn likely_served_from_buffer(&self, start_id: Option<u64>) -> bool {
        let Some(start_id) = start_id else {
            return false;
        };
        self.recovery
            .lock()
            .buffer
            .front()
            .is_some_and(|first| start_id >= first.event.event_id)
    }

    /// Newest locally applied outbound event cursor.
    pub fn current_event_id(&self) -> u64 {
        self.recovery.lock().last_event_id().unwrap_or(0)
    }

    /// Record an event in the buffer
    fn record_event(&self, event: RouterEvent) {
        let unusable_snapshot = self.recovery.lock().record(event);
        drop(unusable_snapshot);
    }

    /// Wait until every admitted event has been applied on every tier; event errors stay logged.
    pub async fn flush_and_wait(&self) -> Result<(), KvRouterError> {
        self.indexer.flush_and_wait().await?;
        for indexer in self.all_lower_tier_indexers() {
            indexer.flush_and_wait().await?;
        }
        Ok(())
    }

    /// Apply event with buffering.
    ///
    /// Stored and Removed events are recorded after successful queue admission; this does not
    /// wait for the physical mutation to complete. Cleared is intentionally a stronger ordering
    /// barrier and waits for every affected physical indexer before it is recorded.
    pub async fn apply_event_with_buffer(&self, event: RouterEvent) -> Result<(), KvRouterError> {
        self.apply_event_by_tier(&event).await?;
        self.record_event(event);
        Ok(())
    }

    #[cfg(test)]
    pub fn buffer_len(&self) -> usize {
        self.recovery.lock().buffer.len()
    }

    #[cfg(test)]
    pub(crate) fn has_cached_recovery_snapshot(&self) -> bool {
        self.recovery.lock().cached.is_some()
    }

    fn classify_query(&self, start_id: Option<u64>, end_id: Option<u64>) -> DumpPlan {
        if let (Some(s), Some(e)) = (start_id, end_id)
            && e < s
        {
            tracing::warn!(start_id = s, end_id = e, "Invalid range: end_id < start_id");
            return DumpPlan::Immediate(WorkerKvQueryResponse::InvalidRange {
                start_id: s,
                end_id: e,
            });
        }

        // NOTE: KV RECOVERY CONTRACT: Decide Events versus TreeDump here, against history
        // retained when the query is handled. A client's ordinary range request does not
        // guarantee buffered replay: expired/unavailable history falls back to a snapshot.
        // See test_local_indexer_get_events_in_id_range_all_cases and
        // test_local_indexer_buffer_response_starts_at_last_all_domain_clear.
        let state = self.recovery.lock();
        let buffer = &state.buffer;
        let (first_id, last_id) = if buffer.is_empty() {
            (None, None)
        } else {
            (
                Some(buffer.front().unwrap().event.event_id),
                Some(buffer.back().unwrap().event.event_id),
            )
        };

        if start_id.is_none() {
            tracing::debug!("No start_id specified, dumping entire tree");
            return DumpPlan::RequiresDump;
        }

        let start_id = start_id.expect("checked above");
        let end_id = end_id.unwrap_or_else(|| last_id.unwrap_or(start_id));

        let Some(first_buffered) = first_id else {
            tracing::debug!("Buffer empty, dumping entire tree");
            return DumpPlan::RequiresDump;
        };
        let last_buffered = last_id.expect("buffer non-empty");

        if start_id > last_buffered {
            tracing::warn!(
                start_id,
                last_buffered,
                "Requested start_id is newer than buffer"
            );
            return DumpPlan::Immediate(WorkerKvQueryResponse::TooNew {
                requested_start: Some(start_id),
                requested_end: Some(end_id),
                newest_available: last_buffered,
            });
        }

        if start_id < first_buffered {
            tracing::info!(
                start_id,
                first_buffered,
                "Requested start_id is older than buffer, dumping entire tree"
            );
            return DumpPlan::RequiresDump;
        }

        let start_idx = match buffer.binary_search_by_key(&start_id, |event| event.event.event_id) {
            Ok(idx) => idx,
            Err(insertion_point) => insertion_point,
        };
        let response_start_idx = Self::buffer_response_start_idx(buffer, start_idx);
        let events = buffer.iter().skip(response_start_idx).cloned().collect();

        DumpPlan::Immediate(WorkerKvQueryResponse::Events {
            events,
            last_event_id: last_buffered,
        })
    }

    fn buffer_response_start_idx(buffer: &VecDeque<RouterEvent>, start_idx: usize) -> usize {
        buffer
            .iter()
            .skip(start_idx)
            .rposition(|event| {
                matches!(
                    event.reset_scope(),
                    Ok(Some(crate::prelude::ResetScope::All))
                )
            })
            .map_or(start_idx, |idx| start_idx + idx)
    }

    async fn get_cached_or_fresh_dump(&self) -> WorkerKvQueryResponse {
        loop {
            match self.decide_dump() {
                DumpDecision::Cached {
                    snapshot,
                    tail,
                    last_event_id,
                } => {
                    let mut events = Vec::with_capacity(snapshot.len() + tail.len());
                    events.extend_from_slice(&snapshot);
                    events.extend(tail);
                    return WorkerKvQueryResponse::TreeDump {
                        events,
                        last_event_id,
                        reset_scope: ResetScope::All,
                    };
                }
                DumpDecision::Wait(waiter) => waiter.await,
                DumpDecision::Build(build) => return self.run_dump_build(build).await,
            }
        }
    }

    fn decide_dump(&self) -> DumpDecision {
        // Declared before the guard so an unusable snapshot is freed after unlocking.
        let _unusable_snapshot;
        let mut state = self.recovery.lock();

        if let Some(cached) = &state.cached {
            if let Some(tail) = state.snapshot_tail(cached) {
                return DumpDecision::Cached {
                    snapshot: cached.events.clone(),
                    last_event_id: cached.base_event_id + tail.len() as u64,
                    tail,
                };
            }
            _unusable_snapshot = state.cached.take();
        }

        if let Some(building) = &state.building {
            return DumpDecision::Wait(building.clone().notified_owned());
        }

        let notify = Arc::new(Notify::new());
        state.building = Some(notify.clone());
        DumpDecision::Build(DumpBuild {
            state: self.recovery.clone(),
            notify,
            generation: state.generation,
            base_event_id: state.last_event_id().unwrap_or(0),
        })
    }

    async fn run_dump_build(&self, build: DumpBuild) -> WorkerKvQueryResponse {
        let last_event_id = build.base_event_id;
        let indexer = self.indexer.clone();
        let lower_tier_indexers = self.lower_tier_indexers.clone();
        let group_residency = self.group_residency.clone();
        let partial_tails = self.partial_tails.clone();
        #[cfg(test)]
        let build_delay = *self.dump_build_delay.lock().unwrap();
        #[cfg(test)]
        self.dump_build_count.fetch_add(1, Ordering::Relaxed);

        // Spawned so that a cancelled requester does not abort a build others are waiting on.
        let build_task = tokio::spawn(async move {
            #[cfg(test)]
            if let Some(delay) = build_delay {
                tokio::time::sleep(delay).await;
            }

            let dump = Self::dump_all_tiers(
                &indexer,
                &lower_tier_indexers,
                &group_residency,
                &partial_tails,
            )
            .await;
            build.finish(dump)
        });
        build_task.await.unwrap_or_else(|error| {
            tracing::warn!("Recovery dump build task failed: {error}");
            WorkerKvQueryResponse::TreeDumpFailed {
                last_event_id,
                message: format!("recovery dump task failed: {error}"),
            }
        })
    }

    async fn dump_all_tiers(
        indexer: &KvIndexer,
        lower_tier_indexers: &LowerTierRegistry,
        group_residency: &KvCacheGroupResidency,
        partial_tails: &OnceLock<super::PartialTailIndex>,
    ) -> Result<Vec<RouterEvent>, KvRouterError> {
        let lower_tiers: Vec<_> = {
            let indexers = lower_tier_indexers.lock().unwrap();
            indexers
                .iter()
                .map(|(&tier, indexer)| (tier, indexer.clone()))
                .collect()
        };

        // NOTE: This is intentionally not an atomic cross-tier snapshot. Watermark N is captured
        // only after events through N have been enqueued. The primary drains its accepted mutation
        // channels before dumping; each lower tier handles its dump request behind prior mutations
        // on every FIFO lane. Every returned tier is therefore at least N but may include a
        // different suffix after N. Recovery replays the complete tail after N, and ownership
        // mutations converge under duplicate replay. A duplicate remove may report BlockNotFound;
        // any ownership it encounters from ahead of that remove was created by a later tail store,
        // which ordered replay reapplies. Do not add a global application lock merely to align
        // snapshot times. Any tier dump failure fails this complete response; the recovery cursor
        // must not advance.
        let mut events = indexer.dump_events().await?;
        for (tier, lower_tier) in lower_tiers {
            let tier_events = lower_tier.dump_events().await?;
            events.extend(tier_events.into_iter().map(|mut event| {
                event.storage_tier = tier;
                event
            }));
        }
        if let Some(tails) = partial_tails.get() {
            events.extend(tails.dump_events());
        }
        events.extend(group_residency.dump_events());
        Ok(events)
    }

    #[cfg(test)]
    pub(crate) fn dump_build_count(&self) -> usize {
        self.dump_build_count.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn set_dump_build_delay(&self, delay: Option<Duration>) {
        *self.dump_build_delay.lock().unwrap() = delay;
    }

    // Delegation methods to underlying KvIndexer
    /// Get a sender for `RouterEvent`s.
    pub fn event_sender(&self) -> KvEventSender {
        self.indexer.event_sender()
    }

    #[cfg(test)]
    pub fn snapshot_event_sender(&self) -> mpsc::Sender<DumpRequest> {
        self.indexer.snapshot_event_sender()
    }

    /// Get a sender for get workers requests.
    pub fn get_workers_sender(&self) -> mpsc::Sender<GetWorkersRequest> {
        self.indexer.get_workers_sender()
    }

    /// Get the KV block size.
    pub fn block_size(&self) -> u32 {
        self.indexer.block_size()
    }

    async fn apply_event_to_primary(&self, event: RouterEvent) -> Result<(), KvRouterError> {
        self.indexer
            .event_sender()
            .send(event)
            .await
            .map_err(|_| KvRouterError::IndexerOffline)
    }

    async fn apply_event_to_lower_tier(&self, event: RouterEvent) -> Result<(), KvRouterError> {
        self.get_or_create_lower_tier_indexer(event.storage_tier)
            .enqueue_event(event)
    }

    async fn apply_event_by_tier(&self, event: &RouterEvent) -> Result<(), KvRouterError> {
        if event.partial_tail_unit.is_some() {
            self.partial_tails.get_or_init(super::PartialTailIndex::new);
        }
        if self
            .partial_tails
            .get()
            .is_some_and(|tails| tails.apply_event(event) == super::TailDisposition::Consumed)
        {
            return Ok(());
        }
        // Checked before the checkpoint table takes a tagged event, so that
        // one whose domain does not resolve is counted and not dropped there.
        let targets_primary = match event.targets_primary() {
            Ok(targets_primary) => targets_primary,
            Err(_) => {
                record_unsupported_residency_event(Some(&self.metrics), event);
                return Ok(());
            }
        };
        if self.group_residency.apply(event) {
            return Ok(());
        }
        self.group_residency.clear_event(event);
        if matches!(&event.event.data, KvCacheEventData::Cleared) {
            if targets_primary {
                self.indexer.apply_event_and_wait(event.clone()).await?;
            }
            for indexer in self.all_lower_tier_indexers() {
                indexer.apply_event_and_wait(event.clone()).await?;
            }
            Ok(())
        } else if targets_primary {
            self.apply_event_to_primary(event.clone()).await
        } else {
            self.apply_event_to_lower_tier(event.clone()).await
        }
    }

    fn get_or_create_lower_tier_indexer(
        &self,
        storage_tier: StorageTier,
    ) -> Arc<ThreadPoolIndexer<LowerTierIndexer>> {
        debug_assert!(!storage_tier.is_gpu());
        let mut indexers = self.lower_tier_indexers.lock().unwrap();
        indexers
            .entry(storage_tier)
            .or_insert_with(|| {
                Arc::new(ThreadPoolIndexer::new_with_metrics(
                    LowerTierIndexer::new(),
                    1,
                    self.block_size(),
                    Some(self.metrics.clone()),
                ))
            })
            .clone()
    }

    fn all_lower_tier_indexers(&self) -> Vec<Arc<ThreadPoolIndexer<LowerTierIndexer>>> {
        let indexers = self.lower_tier_indexers.lock().unwrap();
        indexers.values().cloned().collect()
    }
}

// Implement KvIndexerInterface by delegating to the underlying indexer
#[async_trait]
impl KvIndexerInterface for LocalKvIndexer {
    async fn find_matches(
        &self,
        sequence: Vec<LocalBlockHash>,
    ) -> Result<OverlapScores, KvRouterError> {
        self.indexer.find_matches(sequence).await
    }

    async fn find_matches_for_request(
        &self,
        tokens: &[u32],
        lora_name: Option<&str>,
        cache_namespace: Option<&str>,
        lookahead_tokens: Option<u32>,
    ) -> Result<OverlapScores, KvRouterError> {
        self.indexer
            .find_matches_for_request(tokens, lora_name, cache_namespace, lookahead_tokens)
            .await
    }

    async fn apply_event(&self, event: RouterEvent) {
        // Use the buffering version
        let _ = self.apply_event_with_buffer(event).await;
    }

    async fn remove_worker(&self, worker: WorkerId) {
        if let Some(tails) = self.partial_tails.get() {
            tails.remove_worker(worker);
        }
        self.group_residency.remove_worker(worker);
        for indexer in self.all_lower_tier_indexers() {
            indexer.remove_worker(worker).await;
        }
        self.indexer.remove_worker(worker).await;
    }

    async fn remove_worker_dp_rank(&self, worker: WorkerId, dp_rank: DpRank) {
        if let Some(tails) = self.partial_tails.get() {
            tails.remove_rank(WorkerWithDpRank::new(worker, dp_rank));
        }
        self.group_residency
            .remove_worker_rank(WorkerWithDpRank::new(worker, dp_rank));
        for indexer in self.all_lower_tier_indexers() {
            KvIndexerInterface::remove_worker_dp_rank(&*indexer, worker, dp_rank).await;
        }
        KvIndexerInterface::remove_worker_dp_rank(&self.indexer, worker, dp_rank).await;
    }

    fn shutdown(&self) {
        self.indexer.shutdown();
    }

    async fn dump_events(&self) -> Result<Vec<RouterEvent>, KvRouterError> {
        Self::dump_all_tiers(
            &self.indexer,
            &self.lower_tier_indexers,
            &self.group_residency,
            &self.partial_tails,
        )
        .await
    }

    async fn process_routing_decision_for_request(
        &self,
        tokens_with_hashes: &mut TokensWithHashes,
        worker: WorkerWithDpRank,
    ) -> Result<(), KvRouterError> {
        // TODO I guess the local kvindexers have little use for this method?
        // Keeping it here now to implement the trait fully
        self.indexer
            .process_routing_decision_for_request(tokens_with_hashes, worker)
            .await
    }

    async fn flush(&self) -> usize {
        let queued = self.indexer.flush().await;
        for indexer in self.all_lower_tier_indexers() {
            let _ = indexer.flush_and_wait().await;
        }
        queued
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rustc_hash::FxHashMap;
    use tokio_util::sync::CancellationToken;

    use super::LocalKvIndexer;
    use crate::prelude::{
        ExternalSequenceBlockHash, KvCacheEvent, KvCacheEventData, KvCacheRemoveData,
        KvCacheStoreData, KvCacheStoredBlockData, LocalBlockHash, ResetScope, ResidencyDomain,
        ResidencyProjection, RouterEvent, StorageTier, WorkerWithDpRank,
    };
    use crate::{
        KvIndexerInterface, KvIndexerMetrics, LowerTierContinuation, WorkerKvQueryResponse,
    };
    use dynamo_router_protocol::identity::{
        CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
        RoutingScopeId, StableDpSlotId,
    };

    #[tokio::test]
    async fn recurrent_dump_round_trip_preserves_checkpoints_and_owner_scoped_clear() {
        use crate::KvCacheGroupResidency;
        use crate::prelude::{KvCacheGroupKind, KvCacheGroupTag, ResidencyOwner};
        let worker = WorkerWithDpRank::new(7, 0);
        let other = WorkerWithDpRank::new(8, 0);
        let local = LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            16,
        );
        // A declared worker that holds no checkpoint must come back as hybrid.
        local.declare_recurrent_layout(other);
        local.declare_recurrent_layout(worker);
        let mut event = lower_tier_store_event(7, 0, 1, 0, 0, 333, StorageTier::HostPinned)
            .with_kv_cache_group(KvCacheGroupTag {
                kind: KvCacheGroupKind::RecurrentCheckpoint,
            });
        local.apply_event_with_buffer(event.clone()).await.unwrap();
        event.residency_domain =
            crate::prelude::WireResidencyDomain::KnownTagged(ResidencyDomain::CacheOwner);
        event.state_source = Some(cache_owner_id());
        event.event.event_id = 2;
        local.apply_event_with_buffer(event).await.unwrap();
        let restored = KvCacheGroupResidency::new();
        for event in local.dump_events().await.unwrap() {
            restored.apply(&event);
        }
        assert!(restored.is_hybrid(other));
        let worker_owner = ResidencyOwner::worker(worker);
        let cache_owner = ResidencyOwner::cache_owner(cache_owner_id());
        let owners = |table: &KvCacheGroupResidency| {
            let mut owners = Vec::new();
            table.read_view().visit_owners(
                ExternalSequenceBlockHash(333),
                StorageTier::HostPinned,
                |current| owners.extend(current.iter().copied()),
            );
            // The worker before the cache owner.
            owners.sort_by_key(|owner| owner.as_worker().is_none());
            owners
        };
        assert_eq!(owners(&restored), vec![worker_owner, cache_owner]);
        let clear = RouterEvent::with_cache_owner(
            0,
            KvCacheEvent {
                event_id: 3,
                dp_rank: 0,
                data: KvCacheEventData::Cleared,
            },
            StorageTier::Device,
            cache_owner_id(),
        );
        restored.clear_event(&clear);
        assert_eq!(owners(&restored), vec![worker_owner]);
        assert!(restored.is_hybrid(other));
    }

    fn cache_owner_id() -> CacheOwnerId {
        CacheOwnerId::new(
            PoolId::new(
                IndexerDomainId::new(
                    CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                    RoutingScopeId::new([2; 16], IdentitySource::Explicit),
                ),
                ClusterId::new(3),
            ),
            StableDpSlotId::new([4; 16], IdentitySource::Explicit),
        )
    }

    fn lower_tier_store_event(
        worker_id: u64,
        dp_rank: u32,
        event_id: u64,
        parent_hash: u64,
        tokens_hash: u64,
        block_hash: u64,
        storage_tier: StorageTier,
    ) -> RouterEvent {
        RouterEvent::with_storage_tier(
            worker_id,
            KvCacheEvent {
                event_id,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: Some(ExternalSequenceBlockHash(parent_hash)),
                    start_position: None,
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(block_hash),
                        tokens_hash: LocalBlockHash(tokens_hash),
                        mm_extra_info: None,
                    }],
                }),
                dp_rank,
            },
            storage_tier,
        )
    }

    fn lower_tier_store_event_in_domain(
        worker_id: u64,
        event_id: u64,
        parent_hash: u64,
        tokens_hash: u64,
        block_hash: u64,
        residency_domain: ResidencyDomain,
    ) -> RouterEvent {
        let event = KvCacheEvent {
            event_id,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: Some(ExternalSequenceBlockHash(parent_hash)),
                start_position: None,
                blocks: vec![KvCacheStoredBlockData {
                    block_hash: ExternalSequenceBlockHash(block_hash),
                    tokens_hash: LocalBlockHash(tokens_hash),
                    mm_extra_info: None,
                }],
            }),
            dp_rank: 0,
        };
        match residency_domain {
            ResidencyDomain::Worker => RouterEvent::with_residency_domain(
                worker_id,
                event,
                StorageTier::HostPinned,
                ResidencyDomain::Worker,
            ),
            ResidencyDomain::CacheOwner => RouterEvent::with_cache_owner(
                worker_id,
                event,
                StorageTier::HostPinned,
                cache_owner_id(),
            ),
        }
    }

    fn lower_tier_hits(
        indexer: &LocalKvIndexer,
        storage_tier: StorageTier,
        worker_id: u64,
        dp_rank: u32,
        parent_hash: u64,
        tokens_hash: u64,
    ) -> usize {
        let lower_tier_indexer = {
            let indexers = indexer.lower_tier_indexers.lock().unwrap();
            indexers.get(&storage_tier).cloned()
        };

        let Some(lower_tier_indexer) = lower_tier_indexer else {
            return 0;
        };

        let mut continuations = FxHashMap::default();
        continuations.insert(
            WorkerWithDpRank::new(worker_id, dp_rank),
            LowerTierContinuation::new(0, ExternalSequenceBlockHash(parent_hash)),
        );

        let projection = ResidencyProjection::new([(
            cache_owner_id(),
            WorkerWithDpRank::new(worker_id, dp_rank),
        )])
        .unwrap();
        lower_tier_indexer
            .backend()
            .query_match_details_with_options_and_projection(
                &[LocalBlockHash(tokens_hash)],
                &continuations,
                false,
                &projection,
            )
            .hits
            .get(&WorkerWithDpRank::new(worker_id, dp_rank))
            .copied()
            .unwrap_or(0)
    }

    #[tokio::test]
    async fn lower_tier_events_are_buffered_without_touching_primary_index() {
        let indexer = LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            16,
        );
        let event = lower_tier_store_event(7, 0, 1, 900, 11, 101, StorageTier::HostPinned);

        indexer
            .apply_event_with_buffer(event.clone())
            .await
            .unwrap();
        let _ = indexer.flush().await;

        assert_eq!(indexer.get_all_events_in_buffer(), vec![event]);
        assert_eq!(indexer.lower_tier_indexers.lock().unwrap().len(), 1);
        assert_eq!(
            lower_tier_hits(&indexer, StorageTier::HostPinned, 7, 0, 900, 11),
            1
        );

        let overlap = indexer
            .find_matches(vec![LocalBlockHash(11)])
            .await
            .unwrap();
        assert!(overlap.scores.is_empty());
    }

    /// Recovery includes tails without treating them as full-block matches.
    #[tokio::test]
    async fn partial_tail_stores_survive_recovery_without_full_block_matches() {
        let indexer = LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            16,
        );
        let tail = lower_tier_store_event(7, 0, 1, 900, 11, 101, StorageTier::Device)
            .with_partial_tail_unit(std::num::NonZeroU32::new(2).unwrap());

        indexer.apply_event_with_buffer(tail.clone()).await.unwrap();
        let _ = indexer.flush().await;

        assert_eq!(indexer.get_all_events_in_buffer(), vec![tail.clone()]);
        assert!(indexer.lower_tier_indexers.lock().unwrap().is_empty());
        let overlap = indexer
            .find_matches(vec![LocalBlockHash(11)])
            .await
            .unwrap();
        assert!(overlap.scores.is_empty());
        let dump = indexer.dump_events().await.unwrap();
        assert_eq!(dump.len(), 1);
        assert_eq!(dump[0].partial_tail_unit, tail.partial_tail_unit);
        assert_eq!(dump[0].event.data, tail.event.data);

        // Push the tail store out of the replay buffer, then request a full snapshot.
        for event_id in 2..=18 {
            let event = RouterEvent::new(
                7,
                KvCacheEvent {
                    event_id,
                    dp_rank: 0,
                    data: KvCacheEventData::Removed(KvCacheRemoveData {
                        block_hashes: vec![],
                    }),
                },
            );
            indexer.apply_event_with_buffer(event).await.unwrap();
        }
        assert!(
            indexer
                .get_all_events_in_buffer()
                .iter()
                .all(|event| event.partial_tail_unit.is_none())
        );
        let WorkerKvQueryResponse::TreeDump {
            events,
            last_event_id,
            ..
        } = indexer.get_events_in_id_range(None, None).await
        else {
            panic!("expected full recovery snapshot");
        };
        assert_eq!(last_event_id, 18);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].partial_tail_unit, tail.partial_tail_unit);

        let remove = RouterEvent::new(
            7,
            KvCacheEvent {
                event_id: 19,
                dp_rank: 0,
                data: KvCacheEventData::Removed(KvCacheRemoveData {
                    block_hashes: vec![ExternalSequenceBlockHash(101)],
                }),
            },
        );
        indexer.apply_event_with_buffer(remove).await.unwrap();
        assert!(indexer.dump_events().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn lower_tier_events_are_partitioned_by_storage_tier() {
        let indexer = LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            16,
        );

        assert_eq!(indexer.lower_tier_indexers.lock().unwrap().len(), 0);

        indexer
            .apply_event_with_buffer(lower_tier_store_event(
                19,
                0,
                1,
                1000,
                31,
                301,
                StorageTier::HostPinned,
            ))
            .await
            .unwrap();
        let _ = indexer.flush().await;
        assert_eq!(indexer.lower_tier_indexers.lock().unwrap().len(), 1);

        indexer
            .apply_event_with_buffer(lower_tier_store_event(
                19,
                0,
                2,
                2000,
                31,
                302,
                StorageTier::Disk,
            ))
            .await
            .unwrap();
        let _ = indexer.flush().await;
        assert_eq!(indexer.lower_tier_indexers.lock().unwrap().len(), 2);

        assert_eq!(
            lower_tier_hits(&indexer, StorageTier::HostPinned, 19, 0, 1000, 31),
            1
        );
        assert_eq!(
            lower_tier_hits(&indexer, StorageTier::Disk, 19, 0, 2000, 31),
            1
        );
        assert_eq!(
            lower_tier_hits(&indexer, StorageTier::HostPinned, 19, 0, 2000, 31),
            0
        );
        assert_eq!(
            lower_tier_hits(&indexer, StorageTier::Disk, 19, 0, 1000, 31),
            0
        );
    }

    #[tokio::test]
    async fn scoped_clear_history_and_all_tier_snapshot_preserve_cache_owner() {
        let make_indexer = || {
            LocalKvIndexer::new(
                CancellationToken::new(),
                4,
                Arc::new(KvIndexerMetrics::new_unregistered()),
                16,
            )
        };
        let indexer = make_indexer();
        let worker = WorkerWithDpRank::new(19, 0);

        indexer
            .apply_event_with_buffer(lower_tier_store_event_in_domain(
                19,
                1,
                900,
                11,
                101,
                ResidencyDomain::CacheOwner,
            ))
            .await
            .unwrap();
        indexer
            .apply_event_with_buffer(lower_tier_store_event_in_domain(
                19,
                2,
                900,
                11,
                101,
                ResidencyDomain::Worker,
            ))
            .await
            .unwrap();
        indexer
            .apply_event_with_buffer(RouterEvent::with_residency_domain(
                19,
                KvCacheEvent {
                    event_id: 3,
                    data: KvCacheEventData::Cleared,
                    dp_rank: 0,
                },
                StorageTier::Device,
                ResidencyDomain::Worker,
            ))
            .await
            .unwrap();
        indexer
            .apply_event_with_buffer(lower_tier_store_event_in_domain(
                19,
                4,
                101,
                12,
                102,
                ResidencyDomain::CacheOwner,
            ))
            .await
            .unwrap();

        let WorkerKvQueryResponse::Events { events, .. } =
            indexer.get_events_in_id_range(Some(1), Some(4)).await
        else {
            panic!("history should be served from the recovery buffer");
        };
        assert_eq!(
            events
                .iter()
                .map(|event| event.event.event_id)
                .collect::<Vec<_>>(),
            vec![1, 2, 3, 4]
        );

        let WorkerKvQueryResponse::TreeDump {
            events,
            last_event_id,
            reset_scope,
        } = indexer.get_events_in_id_range(None, None).await
        else {
            panic!("full recovery should return a tree dump");
        };
        assert_eq!(last_event_id, 4);
        assert_eq!(reset_scope, ResetScope::All);
        assert_eq!(events.len(), 2);
        assert!(events.iter().all(|event| {
            event.storage_tier == StorageTier::HostPinned
                && event.resolved_residency_domain() == Ok(ResidencyDomain::CacheOwner)
        }));

        let restored = make_indexer();
        for event in events {
            restored.apply_event_with_buffer(event).await.unwrap();
        }
        let _ = restored.flush().await;
        let continuations = FxHashMap::from_iter([(
            worker,
            LowerTierContinuation::new(0, ExternalSequenceBlockHash(900)),
        )]);
        for candidate in [&indexer, &restored] {
            let tier = candidate
                .lower_tier_indexers
                .lock()
                .unwrap()
                .get(&StorageTier::HostPinned)
                .cloned()
                .unwrap();
            assert_eq!(
                tier.backend()
                    .query_match_details_with_options_and_projection(
                        &[LocalBlockHash(11), LocalBlockHash(12)],
                        &continuations,
                        false,
                        &ResidencyProjection::new([(cache_owner_id(), worker)]).unwrap(),
                    )
                    .hits
                    .get(&worker),
                Some(&2)
            );
        }
    }

    #[tokio::test]
    async fn cleared_event_only_clears_target_rank_across_lower_tiers() {
        let indexer = LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            16,
        );

        indexer
            .apply_event_with_buffer(lower_tier_store_event(
                11,
                0,
                1,
                1000,
                21,
                201,
                StorageTier::HostPinned,
            ))
            .await
            .unwrap();
        indexer
            .apply_event_with_buffer(lower_tier_store_event(
                11,
                1,
                2,
                2000,
                22,
                202,
                StorageTier::HostPinned,
            ))
            .await
            .unwrap();

        indexer
            .apply_event_with_buffer(RouterEvent::with_storage_tier(
                11,
                KvCacheEvent {
                    event_id: 3,
                    data: KvCacheEventData::Cleared,
                    dp_rank: 0,
                },
                StorageTier::HostPinned,
            ))
            .await
            .unwrap();
        let _ = indexer.flush().await;

        assert_eq!(
            lower_tier_hits(&indexer, StorageTier::HostPinned, 11, 0, 1000, 21),
            0
        );
        assert_eq!(
            lower_tier_hits(&indexer, StorageTier::HostPinned, 11, 1, 2000, 22),
            1
        );
    }
}
