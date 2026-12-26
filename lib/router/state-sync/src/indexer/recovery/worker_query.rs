// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use dashmap::DashMap;
use dynamo_kv_events::cursor::CursorState;
use dynamo_kv_events::event::RouterEvent;
use dynamo_kv_events::residency::ResetScope;
use dynamo_kv_indexer::host::WorkerKvQueryResponse;
use dynamo_runtime::component::{Component, Instance};
use rand::Rng;
use tokio::sync::{Mutex, Semaphore, watch};
use tokio_util::sync::CancellationToken;

use super::recovery_lane::{RECOVERY_CONCURRENCY_LIMIT, RecoveryLane};
#[cfg(test)]
use super::target::IndexerRecoveryTarget;
use super::target::{RecoveryResetReason, RecoveryTarget};
use super::worker_query_state::{LiveEventAction, RankState, RecoveryKey};
use super::worker_query_transport::{RuntimeWorkerQueryTransport, WorkerQueryTransport};
use crate::membership::{
    KvEventSource, KvSourceId, KvSourceMembershipView, KvSourceMembershipWatch, KvSourceStatus,
    PublisherId,
};

const RECOVERY_MAX_RETRIES: u32 = 8;
const RECOVERY_INITIAL_BACKOFF_MS: u64 = 200;
pub const DEFAULT_RECOVERY_ATTEMPT_TIMEOUT: Duration = Duration::from_secs(30);
#[cfg(test)]
const KV_EVENT_TOPIC: &str = dynamo_kv_events::event::KV_EVENT_SUBJECT;

#[derive(Debug, thiserror::Error)]
#[error("{message}")]
struct NonAuthoritativeRecoveryError {
    message: String,
}

#[derive(Debug)]
struct SourceBinding {
    source: KvEventSource,
    source_id: KvSourceId,
    lifetime: CancellationToken,
}

#[derive(Debug, Clone)]
struct ActivePublisherBinding {
    binding: Arc<SourceBinding>,
    slot: Arc<Mutex<SourceSlot>>,
}

impl SourceBinding {
    fn recovery_target(&self) -> Option<&Instance> {
        self.source.recovery_target.as_ref()
    }
}

#[derive(Debug, Default)]
struct SourceSlot {
    active: Option<Arc<SourceBinding>>,
    rank: RankState,
    /// The exact source whose acknowledged reset must complete before activation.
    pending_reset: Option<KvSourceId>,
    /// A protocol-faulted source remains ineligible until its exact identity changes.
    rejected_source: Option<KvSourceId>,
}

/// What the recovery task does after one response has been handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RecoveryOutcome {
    /// Nothing was applied: the task is stale, or the snapshot failed and a
    /// later live event has to start the recovery again.
    Deferred,
    /// The response was handled: applied, degraded to live events, or fenced.
    Settled,
    /// The response was applied, but live events were seen past a missing ID:
    /// ask the worker again from `start_event_id`.
    Requery { start_event_id: u64 },
}

/// Which query of a recovery task a response answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RecoveryRound {
    /// The query that started the recovery, with up to `RECOVERY_MAX_RETRIES` attempts.
    First,
    /// The one re-query from the first ID still missing after `First`, with one attempt.
    Requery,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetFaultDisposition {
    Recovering,
    ResetLiveOnly,
    Fenced,
    Stale,
}

#[cfg(feature = "ckf-diagnostics")]
#[derive(Debug, Clone, Copy, Default)]
pub struct WorkerQueryHealthSnapshot {
    pub worker_count: usize,
    pub rank_count: usize,
    pub recovering_rank_count: usize,
    pub pending_live_event_count: usize,
    pub discovered_endpoint_count: usize,
}

impl SourceSlot {
    fn fence_for_reset(&mut self, source_id: KvSourceId) {
        self.pending_reset = Some(source_id);
        self.rank.finish_failed_recovery();
    }
}

/// Coordinates KV recovery for sources advertised under one exact KV-state endpoint.
///
/// The discovery advertisement is the sole authority for the relationship between a logical
/// rank, its event publisher incarnation, and its optional callable recovery target. Runtime
/// configs only constrain which logical ranks are currently expected by the serving endpoint.
pub struct WorkerQueryClient<T> {
    transport: Arc<dyn WorkerQueryTransport>,
    target: T,
    membership_rx: watch::Receiver<KvSourceMembershipView>,
    _membership_guard: Option<KvSourceMembershipWatch>,
    membership_sync: Mutex<()>,
    slots: DashMap<RecoveryKey, Arc<Mutex<SourceSlot>>>,
    /// Immutable publisher binding and rank slot lookup performed once per event envelope.
    publisher_bindings: DashMap<PublisherId, ActivePublisherBinding>,
    recovery_lane: RecoveryLane<RecoveryKey>,
    gap_semaphore: Arc<Semaphore>,
    recovery_attempt_timeout: Duration,
    cancellation_token: CancellationToken,
    /// Batches dropped per publisher with no active binding; throttles that publisher's warning.
    unbound_batches_dropped: DashMap<PublisherId, u64>,
}

impl<T: RecoveryTarget> WorkerQueryClient<T> {
    pub(crate) async fn spawn(
        component: Component,
        target: T,
        membership_watch: KvSourceMembershipWatch,
        cancellation_token: CancellationToken,
    ) -> Result<Arc<Self>> {
        Self::spawn_with_recovery_limits(
            component,
            target,
            membership_watch,
            Arc::new(Semaphore::new(RECOVERY_CONCURRENCY_LIMIT)),
            Arc::new(Semaphore::new(RECOVERY_CONCURRENCY_LIMIT)),
            DEFAULT_RECOVERY_ATTEMPT_TIMEOUT,
            cancellation_token,
        )
        .await
    }

    pub(crate) async fn spawn_with_recovery_limits(
        component: Component,
        target: T,
        membership_watch: KvSourceMembershipWatch,
        initial_semaphore: Arc<Semaphore>,
        gap_semaphore: Arc<Semaphore>,
        recovery_attempt_timeout: Duration,
        cancellation_token: CancellationToken,
    ) -> Result<Arc<Self>> {
        let transport = Arc::new(RuntimeWorkerQueryTransport::new(&component).await?);
        let membership_rx = watch::Receiver::clone(&membership_watch);
        let client = Arc::new(Self {
            transport,
            target,
            membership_rx,
            _membership_guard: Some(membership_watch),
            membership_sync: Mutex::new(()),
            slots: DashMap::new(),
            publisher_bindings: DashMap::new(),
            recovery_lane: RecoveryLane::with_semaphore(initial_semaphore),
            gap_semaphore,
            recovery_attempt_timeout,
            cancellation_token,
            unbound_batches_dropped: DashMap::new(),
        });

        Ok(client)
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn new_target_for_test(
        target: T,
        membership_rx: watch::Receiver<KvSourceMembershipView>,
        transport: Arc<dyn WorkerQueryTransport>,
    ) -> Arc<Self> {
        Self::new_target_for_test_with_recovery(
            target,
            membership_rx,
            transport,
            Arc::new(Semaphore::new(RECOVERY_CONCURRENCY_LIMIT)),
            Arc::new(Semaphore::new(RECOVERY_CONCURRENCY_LIMIT)),
            DEFAULT_RECOVERY_ATTEMPT_TIMEOUT,
        )
    }

    #[cfg(any(test, feature = "testing"))]
    fn new_target_for_test_with_recovery(
        target: T,
        membership_rx: watch::Receiver<KvSourceMembershipView>,
        transport: Arc<dyn WorkerQueryTransport>,
        recovery_semaphore: Arc<Semaphore>,
        gap_semaphore: Arc<Semaphore>,
        recovery_attempt_timeout: Duration,
    ) -> Arc<Self> {
        Arc::new(Self {
            transport,
            target,
            membership_rx,
            _membership_guard: None,
            membership_sync: Mutex::new(()),
            slots: DashMap::new(),
            publisher_bindings: DashMap::new(),
            recovery_lane: RecoveryLane::with_semaphore(recovery_semaphore),
            gap_semaphore,
            recovery_attempt_timeout,
            cancellation_token: CancellationToken::new(),
            unbound_batches_dropped: DashMap::new(),
        })
    }

    /// Apply the latest shared membership snapshot before the event subscriber consumes its
    /// corresponding scope. Re-reading after acquiring the lock prevents a delayed reconciler
    /// from applying an older watch value after a newer one.
    pub async fn sync_membership(self: &Arc<Self>) -> KvSourceMembershipView {
        let _sync = self.membership_sync.lock().await;
        let view = self.membership_rx.borrow().clone();
        self.reconcile_view(view.clone()).await;
        view
    }

    /// Apply membership only for source incarnations whose direct transport is preconnected.
    ///
    /// The semantic membership watch remains authoritative. Transport readiness can only
    /// suppress an otherwise active source; it can never introduce one.
    pub(crate) async fn sync_membership_with_ready_sources(
        self: &Arc<Self>,
        ready_sources: &HashSet<KvSourceId>,
    ) -> KvSourceMembershipView {
        let _sync = self.membership_sync.lock().await;
        let view = self.membership_rx.borrow().clone();
        let mut effective = view.clone();
        for status in effective.sources.values_mut() {
            let Some(source) = status.active_source() else {
                continue;
            };
            let ready = source.source_id();
            if !ready_sources.contains(&ready) {
                *status = KvSourceStatus::Missing;
            }
        }
        self.reconcile_view(effective).await;
        view
    }

    async fn reconcile_view(self: &Arc<Self>, view: KvSourceMembershipView) {
        let mut expected: HashMap<RecoveryKey, KvSourceStatus> = view
            .sources
            .into_iter()
            .map(|(worker, status)| ((worker.worker_id, worker.dp_rank), status))
            .collect();
        let existing: Vec<_> = self.slots.iter().map(|entry| *entry.key()).collect();
        for key in existing {
            if !expected.contains_key(&key) {
                self.remove_unexpected_key(key).await;
            }
        }

        for (key, status) in expected.drain() {
            self.reconcile_key(key, status).await;
        }
    }

    async fn reconcile_key(self: &Arc<Self>, key: RecoveryKey, status: KvSourceStatus) {
        let slot_handle = self
            .slots
            .entry(key)
            .or_insert_with(|| Arc::new(Mutex::new(SourceSlot::default())))
            .clone();
        let mut slot = slot_handle.lock().await;

        if matches!(status, KvSourceStatus::Suppressed) {
            let deactivated = self.deactivate_locked(key, &mut slot).await;
            let reset_source = slot.pending_reset.take().or(deactivated);
            if let Some(source_id) = reset_source
                && let Err(error) = self.reset_rank_or_fence(key, &source_id, &mut slot).await
            {
                tracing::error!(%error, worker_id = key.0, dp_rank = key.1, "Failed to clear legacy KV state while suppressing its source; reset remains pending");
                return;
            }
            slot.rank = RankState::default();
            return;
        }

        let selected = status.active_source().cloned();
        if let (Some(active), Some(selected)) = (&slot.active, &selected)
            && active.source_id == selected.source_id()
            && slot.pending_reset.is_none()
        {
            return;
        }

        let deactivated = self.deactivate_locked(key, &mut slot).await;
        let reset_source = slot.pending_reset.take().or(deactivated);
        if let Some(source_id) = reset_source
            && let Err(error) = self.reset_rank_or_fence(key, &source_id, &mut slot).await
        {
            tracing::error!(%error, worker_id = key.0, dp_rank = key.1, "Failed to clear inactive KV source state; reset remains pending");
            return;
        }
        slot.rank = RankState::default();

        let Some(source) = selected else {
            return;
        };
        let source_id = source.source_id();
        if slot.rejected_source.as_ref() == Some(&source_id) {
            return;
        }
        slot.rejected_source = None;
        let binding = Arc::new(SourceBinding {
            lifetime: self.cancellation_token.child_token(),
            source,
            source_id,
        });
        slot.rank.activate(binding.recovery_target().is_some());
        slot.active = Some(binding.clone());
        self.publisher_bindings.insert(
            binding.source_id.publisher_id,
            ActivePublisherBinding {
                binding: binding.clone(),
                slot: slot_handle.clone(),
            },
        );
        self.unbound_batches_dropped
            .remove(&binding.source_id.publisher_id);
        tracing::info!(
            worker_id = key.0,
            dp_rank = key.1,
            publisher_id = binding.source_id.publisher_id,
            recoverable = binding.recovery_target().is_some(),
            "Activated KV event source"
        );
        if binding.recovery_target().is_some() {
            self.spawn_recovery(key, binding, None, None).await;
        } else {
            tracing::warn!(
                kv_state_endpoint = %binding.source.kv_state_endpoint,
                worker_id = key.0,
                dp_rank = key.1,
                publisher_id = binding.source_id.publisher_id,
                "KV source is live-only; serving and best-effort KV routing continue without recovery"
            );
        }
    }

    async fn deactivate_locked(
        &self,
        key: RecoveryKey,
        slot: &mut SourceSlot,
    ) -> Option<KvSourceId> {
        let binding = slot.active.take()?;
        self.publisher_bindings
            .remove_if(&binding.source_id.publisher_id, |_, current| {
                Arc::ptr_eq(&current.binding, &binding)
            });
        if !self.cancellation_token.is_cancelled() {
            tracing::info!(
                worker_id = key.0,
                dp_rank = key.1,
                publisher_id = binding.source_id.publisher_id,
                "Deactivated KV event source"
            );
        }
        binding.lifetime.cancel();
        self.cancel_recovery(key).await;
        Some(binding.source_id.clone())
    }

    async fn deactivate_all(self: &Arc<Self>) {
        let keys: Vec<_> = self.slots.iter().map(|entry| *entry.key()).collect();
        for key in keys {
            self.remove_unexpected_key(key).await;
        }
    }

    async fn remove_unexpected_key(&self, key: RecoveryKey) {
        let Some(slot_handle) = self.slots.get(&key).map(|entry| entry.clone()) else {
            return;
        };
        let mut slot = slot_handle.lock().await;
        let deactivated = self.deactivate_locked(key, &mut slot).await;
        let reset_source = slot.pending_reset.take().or(deactivated);
        if let Some(source_id) = reset_source
            && let Err(error) = self.reset_rank_or_fence(key, &source_id, &mut slot).await
        {
            tracing::error!(%error, worker_id = key.0, dp_rank = key.1, "Failed to clear KV state for a worker removed from serving membership; retaining reset-pending slot");
            return;
        }
        drop(slot);
        self.slots
            .remove_if(&key, |_, current| Arc::ptr_eq(current, &slot_handle));
    }

    async fn reset_rank(
        &self,
        key: RecoveryKey,
        source_id: &KvSourceId,
        reason: RecoveryResetReason,
    ) -> Result<()> {
        // NOTE: This completion barrier is intentional. Rank reset is an infallible lane operation
        // whose removal must be visible before activation or clearing the pending reset.
        self.target
            .reset_rank(source_id.publisher_id, key.0, key.1, reason)
            .await
            .with_context(|| {
                format!(
                    "failed to reset KV state for worker {} dp_rank {}",
                    key.0, key.1
                )
            })
    }

    async fn reset_rank_or_fence(
        &self,
        key: RecoveryKey,
        source_id: &KvSourceId,
        slot: &mut SourceSlot,
    ) -> Result<()> {
        self.reset_rank_for_reason_or_fence(key, source_id, slot, RecoveryResetReason::Lifecycle)
            .await
    }

    async fn reset_rank_for_reason_or_fence(
        &self,
        key: RecoveryKey,
        source_id: &KvSourceId,
        slot: &mut SourceSlot,
        reason: RecoveryResetReason,
    ) -> Result<()> {
        match self.reset_rank(key, source_id, reason).await {
            Ok(()) => Ok(()),
            Err(error) => {
                slot.fence_for_reset(source_id.clone());
                Err(error)
            }
        }
    }

    pub(crate) async fn shutdown(self: &Arc<Self>) {
        self.cancellation_token.cancel();
        self.deactivate_all().await;
    }

    #[cfg(feature = "ckf-diagnostics")]
    pub async fn health_snapshot(&self) -> WorkerQueryHealthSnapshot {
        let slots: Vec<_> = self.slots.iter().map(|entry| entry.clone()).collect();
        let mut workers = std::collections::HashSet::new();
        let mut recovering_rank_count = 0;
        let mut pending_live_event_count = 0;
        let mut endpoints = std::collections::HashSet::new();
        for slot in &slots {
            let slot = slot.lock().await;
            if slot.rank.recovery_inflight {
                recovering_rank_count += 1;
            }
            pending_live_event_count += slot.rank.pending_live_event_count();
            if let Some(active) = &slot.active {
                workers.insert(active.source.worker.worker_id);
                endpoints.insert(active.source.kv_state_endpoint.clone());
            }
        }
        WorkerQueryHealthSnapshot {
            worker_count: workers.len(),
            rank_count: slots.len(),
            recovering_rank_count,
            pending_live_event_count,
            discovered_endpoint_count: endpoints.len(),
        }
    }

    pub async fn handle_target_fault(
        self: &Arc<Self>,
        worker_id: u64,
        dp_rank: u32,
        publisher_id: PublisherId,
        barrier_failed: bool,
    ) -> TargetFaultDisposition {
        let key = (worker_id, dp_rank);
        let Some(slot_handle) = self.slots.get(&key).map(|entry| entry.clone()) else {
            return TargetFaultDisposition::Stale;
        };
        let mut slot = slot_handle.lock().await;
        let Some(binding) = slot.active.clone() else {
            return TargetFaultDisposition::Stale;
        };
        if binding.source_id.publisher_id != publisher_id {
            return TargetFaultDisposition::Stale;
        }
        if barrier_failed {
            return TargetFaultDisposition::Fenced;
        }
        if slot.pending_reset.is_some() {
            return TargetFaultDisposition::Fenced;
        }
        if binding.recovery_target().is_some() {
            slot.rank.recovery_inflight = true;
            drop(slot);
            self.spawn_recovery(key, binding, None, None).await;
            return TargetFaultDisposition::Recovering;
        }
        if let Err(error) = self
            .reset_rank_for_reason_or_fence(
                key,
                &binding.source_id,
                &mut slot,
                RecoveryResetReason::TargetFault,
            )
            .await
        {
            tracing::error!(%error, worker_id, dp_rank, "Failed to reset live-only rank after asynchronous target failure");
            return TargetFaultDisposition::Fenced;
        }
        slot.rank.activate(false);
        TargetFaultDisposition::ResetLiveOnly
    }

    pub async fn reject_source(
        &self,
        worker_id: u64,
        dp_rank: u32,
        publisher_id: PublisherId,
    ) -> TargetFaultDisposition {
        let key = (worker_id, dp_rank);
        let Some(slot_handle) = self.slots.get(&key).map(|entry| entry.clone()) else {
            return TargetFaultDisposition::Stale;
        };
        let mut slot = slot_handle.lock().await;
        let Some(binding) = slot.active.clone() else {
            return TargetFaultDisposition::Stale;
        };
        if binding.source_id.publisher_id != publisher_id {
            return TargetFaultDisposition::Stale;
        }
        let source_id = binding.source_id.clone();
        self.deactivate_locked(key, &mut slot).await;
        if let Err(error) = self
            .reset_rank_for_reason_or_fence(
                key,
                &source_id,
                &mut slot,
                RecoveryResetReason::TargetFault,
            )
            .await
        {
            tracing::error!(%error, worker_id, dp_rank, "Failed to clear a protocol-faulted KV source");
        }
        slot.rank = RankState::default();
        slot.rejected_source = Some(source_id);
        TargetFaultDisposition::Fenced
    }

    /// Fence one active publisher after a direct transport discontinuity.
    ///
    /// Unlike a protocol rejection, the same source may reactivate after a replacement socket is
    /// preconnected. The reset barrier makes any already-enqueued old event visible first.
    pub(crate) async fn fence_transport(self: &Arc<Self>, publisher_id: PublisherId) -> bool {
        let _sync = self.membership_sync.lock().await;
        let Some(active) = self
            .publisher_bindings
            .get(&publisher_id)
            .map(|entry| entry.clone())
        else {
            return false;
        };
        let binding = active.binding;
        let key = (
            binding.source.worker.worker_id,
            binding.source.worker.dp_rank,
        );
        let mut slot = active.slot.lock().await;
        if !slot
            .active
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, &binding))
        {
            return false;
        }

        self.deactivate_locked(key, &mut slot).await;
        if let Err(error) = self
            .reset_rank_for_reason_or_fence(
                key,
                &binding.source_id,
                &mut slot,
                RecoveryResetReason::Lifecycle,
            )
            .await
        {
            tracing::error!(
                %error,
                publisher_id,
                worker_id = key.0,
                dp_rank = key.1,
                "Failed to reset KV state after direct-ZMQ transport discontinuity"
            );
        }
        slot.rank = RankState::default();
        true
    }

    /// Handle one event envelope after a single immutable publisher lookup.
    pub async fn handle_live_batch(
        self: &Arc<Self>,
        publisher_id: PublisherId,
        events: Vec<RouterEvent>,
    ) {
        let Some(active) = self
            .publisher_bindings
            .get(&publisher_id)
            .map(|entry| entry.clone())
        else {
            // Logs the 1st, 2nd, 4th, ... drop so a source that never activates stays visible.
            let dropped = {
                let mut count = self
                    .unbound_batches_dropped
                    .entry(publisher_id)
                    .or_insert(0);
                *count += 1;
                *count
            };
            if dropped.is_power_of_two() {
                tracing::warn!(
                    publisher_id,
                    dropped,
                    "Dropping KV event batch from an inactive or ambiguous source"
                );
            } else {
                tracing::debug!(
                    publisher_id,
                    dropped,
                    "Dropping KV event batch from an inactive or ambiguous source"
                );
            }
            return;
        };
        let binding = active.binding;
        let expected = binding.source.worker;
        if matches!(
            self.membership_rx.borrow().status(&expected),
            Some(KvSourceStatus::Suppressed)
        ) {
            tracing::debug!(
                publisher_id,
                worker_id = expected.worker_id,
                dp_rank = expected.dp_rank,
                "Dropping legacy KV events for a rank owned by the state-agent source mode"
            );
            return;
        }
        if let Some(event) = events.iter().find(|event| {
            event.worker_id != expected.worker_id || event.event.dp_rank != expected.dp_rank
        }) {
            tracing::error!(
                publisher_id,
                expected_worker_id = expected.worker_id,
                expected_dp_rank = expected.dp_rank,
                event_worker_id = event.worker_id,
                event_dp_rank = event.event.dp_rank,
                "Dropping KV event batch whose payload disagrees with its source advertisement"
            );
            return;
        }

        if events.is_empty() {
            return;
        }
        let key = (expected.worker_id, expected.dp_rank);
        let mut slot = active.slot.lock().await;
        if !slot
            .active
            .as_ref()
            .is_some_and(|active| Arc::ptr_eq(active, &binding))
            || slot.pending_reset.is_some()
        {
            return;
        }

        for event in events {
            let recoverable = binding.recovery_target().is_some();
            match slot.rank.observe_live_event(event, recoverable) {
                LiveEventAction::Ignore => {}
                LiveEventAction::Apply { event_id, event } => {
                    if let Err(error) = self
                        .target
                        .admit_event(binding.source_id.publisher_id, event)
                        .await
                    {
                        slot.fence_for_reset(binding.source_id.clone());
                        tracing::error!(%error, worker_id = key.0, dp_rank = key.1, event_id, "KV event queue rejected a live event; rank remains fenced pending reset");
                        return;
                    }
                    slot.rank.commit_live_admission(event_id);
                }
                LiveEventAction::Clear { event_id, event } => {
                    // NOTE: A clear is ordered only in this publisher's rank stream. It may
                    // supersede this rank's gap recovery, but it has no causal cutoff for sibling
                    // ranks and must never scan, lock, cancel, or mutate their slots.
                    self.cancel_recovery(key).await;
                    slot.rank.discard_recovery_before_clear();
                    if let Err(error) = self
                        .target
                        .admit_event(binding.source_id.publisher_id, event)
                        .await
                    {
                        slot.fence_for_reset(binding.source_id.clone());
                        tracing::error!(%error, worker_id = key.0, dp_rank = key.1, event_id, "KV event queue rejected a rank clear; rank remains fenced pending reset");
                        return;
                    }
                    slot.rank.commit_live_admission(event_id);
                }
                LiveEventAction::Recover {
                    start_event_id,
                    end_event_id,
                } => {
                    self.spawn_recovery(key, binding.clone(), start_event_id, end_event_id)
                        .await
                }
                LiveEventAction::ResetDegraded { event } => {
                    self.cancel_recovery(key).await;
                    if let Err(error) = self
                        .reset_rank_or_fence(key, &binding.source_id, &mut slot)
                        .await
                    {
                        tracing::error!(%error, worker_id = key.0, dp_rank = key.1, "Failed to clear KV state after an event sequence gap; rank remains fenced");
                        return;
                    }
                    let event_id = event.event.event_id;
                    if let Err(error) = self
                        .admit_events(binding.source_id.publisher_id, [event])
                        .await
                    {
                        slot.fence_for_reset(binding.source_id.clone());
                        tracing::error!(%error, worker_id = key.0, dp_rank = key.1, event_id, "KV indexer rejected degraded gap event; rank remains fenced");
                        return;
                    }
                    slot.rank.commit_live_admission(event_id);
                }
            }
        }
    }

    async fn admit_events(
        &self,
        publisher_id: PublisherId,
        events: impl IntoIterator<Item = RouterEvent>,
    ) -> Result<()> {
        for event in events {
            self.target
                .admit_event(publisher_id, event)
                .await
                .context("KV indexer rejected event queue admission")?;
        }
        Ok(())
    }

    async fn cancel_recovery(&self, key: RecoveryKey) {
        if let Some(error) = self.recovery_lane.cancel(key).await
            && !error.is_cancelled()
        {
            tracing::warn!(%error, worker_id = key.0, dp_rank = key.1, "KV recovery task failed while joining cancellation");
        }
    }

    async fn spawn_recovery(
        self: &Arc<Self>,
        key: RecoveryKey,
        binding: Arc<SourceBinding>,
        start_event_id: Option<u64>,
        end_event_id: Option<u64>,
    ) {
        let Some(target) = binding.recovery_target().cloned() else {
            return;
        };
        self.cancel_recovery(key).await;
        if binding.lifetime.is_cancelled() {
            return;
        }
        self.launch_recovery(key, binding, target, start_event_id, end_event_id);
    }

    fn launch_recovery(
        self: &Arc<Self>,
        key: RecoveryKey,
        binding: Arc<SourceBinding>,
        target: Instance,
        start_event_id: Option<u64>,
        end_event_id: Option<u64>,
    ) {
        let cancel = binding.lifetime.child_token();
        let task_cancel = cancel.clone();
        let client = self.clone();
        let initial_recovery = start_event_id.is_none();
        let handle = tokio::spawn(async move {
            if start_event_id.is_none() {
                let jitter_us = rand::rng().random_range(0..3000u64);
                tokio::time::sleep(Duration::from_micros(jitter_us)).await;
            }
            let Some(outcome) = client
                .recovery_round(
                    key,
                    &binding,
                    &target,
                    &task_cancel,
                    (start_event_id, end_event_id),
                    RecoveryRound::First,
                )
                .await
            else {
                return;
            };
            let complete = match outcome {
                RecoveryOutcome::Deferred => false,
                RecoveryOutcome::Settled => true,
                // NOTE: KV RECOVERY CONTRACT: One re-query per recovery, issued from this
                // task (spawn_recovery would cancel the task that calls it). Without a new
                // loss it covers every ID seen so far; the cap also keeps a pending-buffer
                // overflow to one extra snapshot. Initial recovery completes only after it,
                // whatever its outcome short of cancellation: never before the missing IDs
                // are admitted, and never left waiting on a failed re-query.
                RecoveryOutcome::Requery { start_event_id } => client
                    .recovery_round(
                        key,
                        &binding,
                        &target,
                        &task_cancel,
                        (Some(start_event_id), None),
                        RecoveryRound::Requery,
                    )
                    .await
                    .is_some(),
            };
            if initial_recovery && complete {
                client.target.complete_initial_recovery(key.0, key.1).await;
            }
        });
        self.recovery_lane.insert(key, cancel, handle);
    }

    /// Send one recovery query and apply its answer. `None` means the task was cancelled.
    async fn recovery_round(
        self: &Arc<Self>,
        key: RecoveryKey,
        binding: &Arc<SourceBinding>,
        target: &Instance,
        cancel: &CancellationToken,
        (start_event_id, end_event_id): (Option<u64>, Option<u64>),
        round: RecoveryRound,
    ) -> Option<RecoveryOutcome> {
        // The worker answered the first query moments before the re-query, so the re-query
        // gets one attempt: retrying it would hold every live event for the rank behind up to
        // RECOVERY_MAX_RETRIES timeouts.
        let max_attempts = match round {
            RecoveryRound::First => RECOVERY_MAX_RETRIES,
            RecoveryRound::Requery => 1,
        };
        let recovery = self.fetch_recovery_response(
            key,
            target.clone(),
            start_event_id,
            end_event_id,
            max_attempts,
        );
        let result = tokio::select! {
            biased;
            _ = cancel.cancelled() => return None,
            result = recovery => result,
        };
        if cancel.is_cancelled() {
            return None;
        }
        Some(
            self.clone()
                .finish_recovery(key, binding.clone(), cancel.clone(), round, result)
                .await,
        )
    }

    async fn finish_recovery(
        self: Arc<Self>,
        key: RecoveryKey,
        binding: Arc<SourceBinding>,
        cancel: CancellationToken,
        round: RecoveryRound,
        result: Result<WorkerKvQueryResponse>,
    ) -> RecoveryOutcome {
        if cancel.is_cancelled() {
            return RecoveryOutcome::Deferred;
        }
        let Some(slot) = self.slots.get(&key).map(|entry| entry.clone()) else {
            return RecoveryOutcome::Deferred;
        };
        let mut slot = slot.lock().await;
        if cancel.is_cancelled()
            || !slot
                .active
                .as_ref()
                .is_some_and(|active| Arc::ptr_eq(active, &binding))
        {
            return RecoveryOutcome::Deferred;
        }

        // NOTE: KV RECOVERY CONTRACT: The server selects the response. Events updates the
        // existing index; only a successful TreeDump replaces the rank. Do not move a reset
        // ahead of this decision. See retained_gap_replays_without_reset and
        // expired_gap_uses_server_selected_snapshot in worker_query/tests.rs.
        let applicable = matches!(
            result,
            Ok(WorkerKvQueryResponse::Events { .. }
                | WorkerKvQueryResponse::TreeDump {
                    reset_scope: ResetScope::All,
                    ..
                })
        );
        let (recovered_events, recovered_cursor) = match result {
            // NOTE: KV RECOVERY CONTRACT: A re-query that fails or returns nothing applicable
            // gives up on the missing IDs: the advisory catch-up below names each one it skips.
            // See failed_requery_completes_recovery_without_fencing.
            result if round == RecoveryRound::Requery && !applicable => {
                match result {
                    Err(error) => {
                        tracing::warn!(%error, worker_id = key.0, dp_rank = key.1, publisher_id = binding.source.publisher_id, "KV recovery re-query failed; catching up without the missing event IDs");
                    }
                    Ok(_) => {
                        tracing::warn!(
                            worker_id = key.0,
                            dp_rank = key.1,
                            publisher_id = binding.source.publisher_id,
                            "KV recovery re-query returned no applicable state; catching up without the missing event IDs"
                        );
                    }
                }
                (Vec::new(), slot.rank.cursor)
            }
            Ok(WorkerKvQueryResponse::Events {
                events,
                last_event_id,
            }) => {
                if !recovery_events_match_source(key, &events) {
                    tracing::error!(
                        worker_id = key.0,
                        dp_rank = key.1,
                        publisher_id = binding.source.publisher_id,
                        "Discarding recovery events for another logical source"
                    );
                    self.fence_corrupt_recovery_locked(key, &binding.source_id, &mut slot)
                        .await;
                    return RecoveryOutcome::Settled;
                }
                (
                    events,
                    slot.rank
                        .cursor
                        .advance_to(slot.rank.last_admitted_id().unwrap_or(0).max(last_event_id)),
                )
            }
            Ok(WorkerKvQueryResponse::TreeDump {
                events,
                last_event_id,
                reset_scope,
            }) => {
                if reset_scope != ResetScope::All {
                    tracing::error!(
                        worker_id = key.0,
                        dp_rank = key.1,
                        ?reset_scope,
                        "Ignoring unsupported domain-scoped recovery snapshot"
                    );
                    slot.rank.retry_after_failed_snapshot();
                    return RecoveryOutcome::Deferred;
                }
                if !recovery_events_match_source(key, &events) {
                    tracing::error!(
                        worker_id = key.0,
                        dp_rank = key.1,
                        publisher_id = binding.source.publisher_id,
                        "Discarding recovery tree dump for another logical source"
                    );
                    self.fence_corrupt_recovery_locked(key, &binding.source_id, &mut slot)
                        .await;
                    return RecoveryOutcome::Settled;
                }
                if let Err(error) = self
                    .target
                    .replace_rank(binding.source_id.publisher_id, key.0, key.1, events)
                    .await
                {
                    slot.fence_for_reset(binding.source_id.clone());
                    tracing::error!(%error, worker_id = key.0, dp_rank = key.1, "Failed to transactionally replace rank from recovery tree dump; rank remains fenced");
                    return RecoveryOutcome::Settled;
                }
                (Vec::new(), CursorState::Initial.advance_to(last_event_id))
            }
            Ok(WorkerKvQueryResponse::TreeDumpFailed {
                last_event_id,
                message,
            }) => {
                tracing::warn!(
                    worker_id = key.0,
                    dp_rank = key.1,
                    last_event_id,
                    %message,
                    "Worker tree dump failed; leaving authoritative state and cursor unchanged"
                );
                slot.rank.retry_after_failed_snapshot();
                return RecoveryOutcome::Deferred;
            }
            Ok(response) => {
                tracing::warn!(
                    worker_id = key.0,
                    dp_rank = key.1,
                    ?response,
                    "KV recovery returned no applicable state"
                );
                self.finish_degraded_locked(key, &binding.source_id, &mut slot)
                    .await;
                return RecoveryOutcome::Settled;
            }
            Err(error) if error.is::<NonAuthoritativeRecoveryError>() => {
                tracing::warn!(%error, worker_id = key.0, dp_rank = key.1, publisher_id = binding.source.publisher_id, "Authoritative KV recovery snapshot remained unavailable after bounded retries; leaving state and cursor unchanged");
                slot.rank.retry_after_failed_snapshot();
                return RecoveryOutcome::Deferred;
            }
            Err(error) => {
                tracing::warn!(%error, worker_id = key.0, dp_rank = key.1, publisher_id = binding.source.publisher_id, "KV recovery failed; continuing with degraded live events");
                self.finish_degraded_locked(key, &binding.source_id, &mut slot)
                    .await;
                return RecoveryOutcome::Settled;
            }
        };

        // NOTE: KV RECOVERY CONTRACT: Catch up from the local pending buffer. While the
        // re-query is unspent, admit only the events contiguous with the response and ask the
        // worker again from the first missing ID: it still holds an event the router lost.
        // After that, warn and continue through missing IDs, including buffer overflow. This
        // permits stale/missing advisory hints without relaxing source fencing or clear
        // ordering. See event_lost_during_recovery_is_requeried and
        // second_loss_during_requery_warns_and_continues.
        // Plan against a clone so the cursor advances only after the entire group's admission
        // (see RankState::cursor). The state-agent also uses the advisory drain independently.
        let mut rank_after_admission = slot.rank.clone();
        let recovered_through = recovered_cursor.last_applied_id().unwrap_or(0);
        let (buffered_tail, requery_from) = if round == RecoveryRound::First {
            rank_after_admission.drain_contiguous_tail_after(recovered_through)
        } else {
            let tail_watermark = rank_after_admission
                .pending_live_watermark()
                .unwrap_or(recovered_through)
                .max(recovered_through);
            let buffered_tail = rank_after_admission.drain_advisory_tail_after(recovered_through);
            let mut last_available = recovered_through;
            for event in &buffered_tail {
                self.warn_skipped_recovery_ids(
                    &binding.source_id,
                    last_available,
                    event.event.event_id - 1,
                );
                last_available = event.event.event_id;
            }
            // Arrival-order eviction can drop the highest observed ID before an older suffix.
            self.warn_skipped_recovery_ids(&binding.source_id, last_available, tail_watermark);
            (buffered_tail, None)
        };

        if let Err(error) = self
            .admit_events(
                binding.source_id.publisher_id,
                recovered_events.into_iter().chain(buffered_tail),
            )
            .await
        {
            slot.fence_for_reset(binding.source_id.clone());
            tracing::error!(%error, worker_id = key.0, dp_rank = key.1, "KV indexer rejected a recovery event; rank remains fenced");
            return RecoveryOutcome::Settled;
        }
        slot.rank = rank_after_admission;
        match requery_from {
            Some(start_event_id) => RecoveryOutcome::Requery { start_event_id },
            None => RecoveryOutcome::Settled,
        }
    }

    fn warn_skipped_recovery_ids(&self, source: &KvSourceId, after: u64, through: u64) {
        if through > after {
            tracing::warn!(
                ?source,
                skipped_start = after + 1,
                skipped_end = through,
                skipped_count = through - after,
                "KV recovery local catch-up skipped event IDs; continuing with advisory hints"
            );
        }
    }

    async fn finish_degraded_locked(
        &self,
        key: RecoveryKey,
        source_id: &KvSourceId,
        slot: &mut SourceSlot,
    ) {
        let pending = slot.rank.take_failed_recovery_degraded();
        let last_event_id = pending.last().map(|event| event.event.event_id);
        if !pending.is_empty()
            && let Err(error) = self.admit_events(source_id.publisher_id, pending).await
        {
            slot.fence_for_reset(source_id.clone());
            tracing::error!(%error, worker_id = key.0, dp_rank = key.1, "KV indexer rejected degraded live events; rank remains fenced");
            return;
        }
        slot.rank.commit_failed_recovery_degraded(last_event_id);
    }

    async fn fence_corrupt_recovery_locked(
        &self,
        key: RecoveryKey,
        source_id: &KvSourceId,
        slot: &mut SourceSlot,
    ) {
        // NOTE: A foreign/corrupt response is not a recoverable transport failure. Do not replay
        // buffered live events around untrusted history; clear the rank and keep KV handling
        // fenced while ordinary serving continues.
        if let Err(error) = self.reset_rank_or_fence(key, source_id, slot).await {
            tracing::error!(%error, worker_id = key.0, dp_rank = key.1, "Failed to reset rank after corrupt recovery response");
        }
        slot.fence_for_reset(source_id.clone());
    }

    async fn fetch_recovery_response(
        &self,
        key: RecoveryKey,
        target: Instance,
        start_event_id: Option<u64>,
        end_event_id: Option<u64>,
        max_attempts: u32,
    ) -> Result<WorkerKvQueryResponse> {
        let started = Instant::now();
        let mut last_error = None;
        let mut saw_non_authoritative_failure = false;
        let permits = if start_event_id.is_some() {
            self.gap_semaphore.clone()
        } else {
            self.recovery_lane.semaphore()
        };
        for attempt in 0..max_attempts {
            let result = {
                // Limit only the in-flight RPC. The shared permit is deliberately released
                // before retry backoff so unresponsive targets cannot starve unrelated pools.
                let _permit = permits
                    .acquire()
                    .await
                    .context("recovery semaphore closed")?;
                tokio::time::timeout(
                    self.recovery_attempt_timeout,
                    self.transport.query_worker(
                        key.0,
                        key.1,
                        target.clone(),
                        start_event_id,
                        end_event_id,
                    ),
                )
                .await
                .map_err(|_| {
                    anyhow::anyhow!(
                        "KV recovery attempt timed out after {:?}",
                        self.recovery_attempt_timeout
                    )
                })
                .and_then(|result| result)
            };
            match result {
                Ok(WorkerKvQueryResponse::TreeDumpFailed {
                    last_event_id,
                    message,
                }) => {
                    last_error = Some(anyhow::anyhow!(
                        "worker tree dump failed at event {last_event_id}: {message}"
                    ));
                    saw_non_authoritative_failure = true;
                }
                Ok(WorkerKvQueryResponse::TreeDump { reset_scope, .. })
                    if reset_scope != ResetScope::All =>
                {
                    last_error = Some(anyhow::anyhow!(
                        "worker returned unsupported recovery snapshot scope {reset_scope:?}"
                    ));
                    saw_non_authoritative_failure = true;
                }
                Ok(response) => {
                    tracing::info!(
                        worker_id = key.0,
                        dp_rank = key.1,
                        attempts = attempt + 1,
                        elapsed_ms = started.elapsed().as_millis() as u64,
                        "KV recovery query answered"
                    );
                    return Ok(response);
                }
                Err(error) => {
                    last_error = Some(error);
                }
            }
            if let Some(error) = &last_error {
                tracing::warn!(
                    %error,
                    worker_id = key.0,
                    dp_rank = key.1,
                    attempt = attempt + 1,
                    max_attempts,
                    "KV recovery attempt failed"
                );
            }
            if attempt + 1 < max_attempts {
                let backoff_ms = RECOVERY_INITIAL_BACKOFF_MS * 2_u64.pow(attempt);
                tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
            }
        }
        let error =
            last_error.unwrap_or_else(|| anyhow::anyhow!("KV recovery returned no response"));
        if saw_non_authoritative_failure {
            return Err(NonAuthoritativeRecoveryError {
                message: error.to_string(),
            }
            .into());
        }
        Err(error)
    }
}

#[cfg(test)]
impl WorkerQueryClient<IndexerRecoveryTarget> {
    fn new_for_test(
        indexer: crate::indexer::Indexer,
        membership_rx: watch::Receiver<KvSourceMembershipView>,
        transport: Arc<dyn WorkerQueryTransport>,
    ) -> Arc<Self> {
        Self::new_target_for_test(
            IndexerRecoveryTarget::new(indexer),
            membership_rx,
            transport,
        )
    }
}

fn recovery_events_match_source(key: RecoveryKey, events: &[RouterEvent]) -> bool {
    events
        .iter()
        .all(|event| event.worker_id == key.0 && event.event.dp_rank == key.1)
}

#[cfg(test)]
mod tests;
