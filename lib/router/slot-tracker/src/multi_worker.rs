// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Multi-worker extension of `ActiveSequences` with per-worker `parking_lot::RwLock` for
//! fine-grained concurrent access, with pluggable event publishing and metric observation via
//! traits.
//!
//! The two traits [`SequencePublisher`] and [`SequenceSubscriber`] abstract the runtime-specific
//! transport (e.g., NATS EventPublisher, Prometheus gauges) so that all business logic lives in
//! this crate while the runtime glue stays in `lib/frontend/llm`.

use dynamo_tokens::SequenceHash;
use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use std::collections::{HashMap, HashSet};
use std::env;
use std::future::Future;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};
use tokio::sync::watch;
use tokio::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

use super::prompt_registry::{PromptRegistry, WorkerLoadReader, WorkerLoadSnapshot};
use super::replica_sync::PendingWorkerEvents;
use super::request_maps::{RequestBooking, RequestIndex};
use super::sharded_lock::ShardedRwLock;
use super::single::{
    ActiveSequences, DEFAULT_ACTIVE_REQUEST_EXPIRY_DURATION, PrefillCompletion,
    PromptMembershipDelta, RequestId,
};
use super::topology::{WorkerDpRange, WorkerTable, WorkerTopologyChange, WorkerTopologyError};
use super::{PotentialLoadMaps, PrefillTokenDeltas, WorkerLoadProjection};
use crate::booking::SchedulerBookingDescriptor;
use crate::busy::FullRankCounts;
use crate::decode_progress::{DecodeProgress, DecodeProgressUpdate, PartialDecodeProgress};
use crate::wire::{ActiveSequenceEvent, ActiveSequenceEventData, PrefillLoadHint};
use dynamo_router_protocol::attempt::AttemptId;
use dynamo_router_protocol::worker::{WorkerCapacity, WorkerId, WorkerWithDpRank};

// How often we force expire stale requests across all workers. See the comment
// in ActiveSequencesMultiWorker::force_expire_requests_across_all_workers for
// more details.
const FORCE_EXPIRE_REQUESTS_ACROSS_ALL_WORKERS_INTERVAL: Duration = Duration::from_secs(60);

/// Minimum interval between repeated logs for a saturated or unexpectedly closed publish queue.
const SEQUENCE_PUBLISH_FAILURE_LOG_INTERVAL: Duration = Duration::from_secs(30);

/// Environment override for the stale active-request cleanup guard.
const DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS: &str = "DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS";

/// Returns the configured active-request expiry duration.
///
/// Legacy standalone slot trackers use this as an absolute-age threshold. The
/// embedded `KvRouter` uses it as the scan interval for its second-chance CLOCK.
pub fn active_request_expiry_duration() -> Duration {
    active_request_expiry_duration_from_lookup(|key| env::var(key).ok())
}

/// Parses the cleanup guard from an environment lookup, falling back on invalid input.
fn active_request_expiry_duration_from_lookup(
    get_env: impl Fn(&str) -> Option<String>,
) -> Duration {
    let Some(raw) = get_env(DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS) else {
        return DEFAULT_ACTIVE_REQUEST_EXPIRY_DURATION;
    };

    let Ok(seconds) = raw.parse::<u64>() else {
        tracing::warn!(
            env = DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS,
            value = %raw,
            default_secs = DEFAULT_ACTIVE_REQUEST_EXPIRY_DURATION.as_secs(),
            "invalid active request expiry override, falling back to default"
        );
        return DEFAULT_ACTIVE_REQUEST_EXPIRY_DURATION;
    };

    if seconds == 0 {
        tracing::warn!(
            env = DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS,
            default_secs = DEFAULT_ACTIVE_REQUEST_EXPIRY_DURATION.as_secs(),
            "active request expiry override must be greater than zero, falling back to default"
        );
        return DEFAULT_ACTIVE_REQUEST_EXPIRY_DURATION;
    }

    Duration::from_secs(seconds)
}

// ---------------------------------------------------------------------------
// Traits
// ---------------------------------------------------------------------------

/// Complete scheduler-owned load for one worker rank.
///
/// This is an in-process snapshot rather than the event-plane `ActiveLoad` message
/// (`dynamo_state_sync::load::ActiveLoad`). Scheduler publishers always own both active-load fields,
/// while remote wire updates may contain only a subset of fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerLoadSnapshot {
    pub worker: WorkerWithDpRank,
    pub active_decode_blocks: u64,
    pub active_prefill_tokens: u64,
}

/// Per-worker load after any local mutation, for host metrics. Unlike
/// [`SchedulerLoadSnapshot`], it includes replica-local output blocks and request
/// counts, which are never published as shared scheduler load.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LocalWorkerLoad {
    pub active_blocks: usize,
    pub active_tokens: usize,
    /// Requests booked on the worker, in either phase.
    pub active_requests: usize,
    /// The booked requests not yet marked prefill-complete; the rest are decoding.
    pub prefill_requests: usize,
}

/// Abstraction over event publishing and metrics observation.
///
/// Implementations provide the runtime-specific transport (e.g., NATS EventPublisher,
/// Prometheus gauges) while the business logic in [`ActiveSequencesMultiWorker`] stays
/// runtime-agnostic. Implementations enqueue accepted replica-sync events synchronously so
/// lifecycle callers never await transport I/O, and publish successful enqueues in FIFO order.
pub trait SequencePublisher: Send + Sync {
    /// Enqueue a replica-sync event for publication to peer routers.
    ///
    /// Queue-backed implementations must preserve [`SequencePublishQueueError`] as the error
    /// source for admission failures so callers can classify queue saturation and closure.
    fn enqueue_event(&self, event: ActiveSequenceEvent) -> anyhow::Result<()>;

    /// Publish one complete scheduler-owned load snapshot without blocking the caller.
    fn publish_scheduler_load(&self, snapshot: SchedulerLoadSnapshot);

    /// Publish a batch of complete scheduler-owned load snapshots without blocking the caller.
    fn publish_scheduler_load_batch(&self, snapshots: Vec<SchedulerLoadSnapshot>) {
        for snapshot in snapshots {
            self.publish_scheduler_load(snapshot);
        }
    }

    /// Record per-worker load in Prometheus gauges.
    fn observe_load(&self, worker: &WorkerWithDpRank, worker_type: &str, load: LocalWorkerLoad);

    /// Observe that a worker/dp_rank is currently registered in the router.
    fn observe_worker_registered(&self, _worker: &WorkerWithDpRank, _worker_type: &str) {}

    /// Observe that a worker/dp_rank was removed from the router.
    fn observe_worker_removed(&self, _worker: &WorkerWithDpRank, _worker_type: &str) {}
}

/// Admission failures reported by bounded active-sequence publisher queues.
#[derive(Debug, thiserror::Error)]
pub enum SequencePublishQueueError {
    #[error(
        "active-sequence publish queue full; dropping newest event \
         (request_id={request_id}, worker={worker:?}, capacity={capacity})"
    )]
    Full {
        request_id: String,
        worker: WorkerWithDpRank,
        capacity: usize,
    },
    #[error(
        "active-sequence publish queue closed; dropping event \
         (request_id={request_id}, worker={worker:?}, capacity={capacity})"
    )]
    Closed {
        request_id: String,
        worker: WorkerWithDpRank,
        capacity: usize,
        during_shutdown: bool,
    },
}

impl SequencePublishQueueError {
    pub fn full(event: ActiveSequenceEvent, capacity: usize) -> Self {
        Self::Full {
            request_id: event.request_id,
            worker: event.worker,
            capacity,
        }
    }

    pub fn closed(event: ActiveSequenceEvent, capacity: usize, during_shutdown: bool) -> Self {
        Self::Closed {
            request_id: event.request_id,
            worker: event.worker,
            capacity,
            during_shutdown,
        }
    }
}

/// Throttles repeated failure logs to one per interval, counting what it suppressed.
#[derive(Default)]
pub struct RateLimitedFailureLog {
    last_logged_at: Option<Instant>,
    suppressed_since_last_log: u64,
}

impl RateLimitedFailureLog {
    /// Record one failure; returns the failures since the last log when this one should log.
    pub fn record(&mut self, now: Instant) -> Option<u64> {
        let should_log = self.last_logged_at.is_none_or(|last_logged_at| {
            now.saturating_duration_since(last_logged_at) >= SEQUENCE_PUBLISH_FAILURE_LOG_INTERVAL
        });
        if should_log {
            let failures_since_last_log = self.suppressed_since_last_log.saturating_add(1);
            self.last_logged_at = Some(now);
            self.suppressed_since_last_log = 0;
            Some(failures_since_last_log)
        } else {
            self.suppressed_since_last_log = self.suppressed_since_last_log.saturating_add(1);
            None
        }
    }
}

#[derive(Default)]
struct SequencePublishFailureLogState {
    full: RateLimitedFailureLog,
    unexpected_closed: RateLimitedFailureLog,
    shutdown_closed_logged: bool,
}

#[derive(Default)]
struct SequencePublishFailureLogLimiter {
    state: Mutex<SequencePublishFailureLogState>,
}

impl SequencePublishFailureLogLimiter {
    fn record_full(&self, now: Instant) -> Option<u64> {
        self.state.lock().full.record(now)
    }

    fn record_unexpected_closed(&self, now: Instant) -> Option<u64> {
        self.state.lock().unexpected_closed.record(now)
    }

    fn record_shutdown_closed(&self) -> bool {
        let mut state = self.state.lock();
        if state.shutdown_closed_logged {
            false
        } else {
            state.shutdown_closed_logged = true;
            true
        }
    }
}

/// No-op publisher for callers that do not need active-sequence event transport.
pub struct NoopSequencePublisher;

impl SequencePublisher for NoopSequencePublisher {
    fn enqueue_event(&self, _event: ActiveSequenceEvent) -> anyhow::Result<()> {
        Ok(())
    }

    fn publish_scheduler_load(&self, _snapshot: SchedulerLoadSnapshot) {}

    fn observe_load(&self, _: &WorkerWithDpRank, _: &str, _: LocalWorkerLoad) {}
}

/// Abstraction over event subscription for replica sync.
///
/// The apply loop does not yield between events. A subscriber that can stay
/// ready indefinitely must spend tokio's cooperative budget on each receive,
/// as a tokio channel does.
pub trait SequenceSubscriber: Send {
    /// Receive the next replica-sync event, or `None` if the stream is closed.
    fn next_event(
        &mut self,
    ) -> impl Future<Output = Option<anyhow::Result<ActiveSequenceEvent>>> + Send;

    /// Poll for an event that is already ready without waiting.
    fn poll_next_event(
        &mut self,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<anyhow::Result<ActiveSequenceEvent>>> {
        Poll::Pending
    }

    /// Called once after each drain batch is applied and flushed, with the
    /// number of events in the batch. Implementations may sample their own
    /// backlog here; the default records nothing.
    fn record_drain(&mut self, _applied: usize) {}
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Controls how replica-sync events handle workers missing from local topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplicaWorkerPolicy {
    /// Preserve the legacy router behavior by creating the exact missing worker rank.
    LazyRegister,
    /// Drop replica events until the worker rank has been registered locally.
    RequireRegistered,
}

/// Construction options for [`ActiveSequencesMultiWorker`].
#[derive(Debug, Clone, Copy)]
pub struct SequenceTrackerOptions {
    /// How this tracker treats replicated bookings.
    pub replica_worker_policy: ReplicaWorkerPolicy,
    /// Override for the active-request expiry; `None` keeps the default.
    pub expiry_duration: Option<Duration>,
}

/// Errors that can occur during sequence management operations.
#[derive(Debug, thiserror::Error)]
pub enum SequenceError {
    #[error("Worker {worker:?} not found")]
    WorkerNotFound { worker: WorkerWithDpRank },

    #[error("Request {request_id} already exists (assigned to worker {worker:?})")]
    DuplicateRequest {
        request_id: String,
        worker: WorkerWithDpRank,
    },

    #[error("Request {request_id} not found")]
    RequestNotFound { request_id: String },
}

/// Bundled parameters for adding a request to the sequence tracker.
pub struct SequenceRequest {
    pub request_id: RequestId,
    pub token_sequence: Option<Vec<SequenceHash>>,
    pub track_prefill_tokens: bool,
    pub expected_output_tokens: Option<u32>,
    pub prefill_load_hint: Option<PrefillLoadHint>,
    pub worker: WorkerWithDpRank,
}

/// Whether a lifecycle operation changed the tracked request state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LifecycleMutationOutcome {
    Applied,
    NoChange,
}

#[derive(Clone, Copy)]
enum BookingReleaseVisibility {
    Publish,
    LocalOnly,
}

/// Observes request attempts mirrored from another router so their local
/// scheduler state can share the router's request-liveness reaper.
pub trait ReplicaRequestLeaseObserver: Send + Sync {
    fn admitted(&self, booking: SchedulerBookingDescriptor);
    fn progressed(&self, booking: &SchedulerBookingDescriptor);
    fn completed(&self, booking: &SchedulerBookingDescriptor);
}

impl LifecycleMutationOutcome {
    pub fn is_applied(self) -> bool {
        matches!(self, Self::Applied)
    }
}

/// Multi-worker extension of `ActiveSequences` with per-worker `parking_lot::RwLock` for
/// fine-grained concurrent access.
///
/// The outer reader-sharded `WorkerTable` lock is held only during sync blocks (never across
/// `.await`), while each worker slot has its own `RwLock<ActiveSequences>` for per-worker
/// fine-grained locking with cache-friendly Vec layout.
///
/// Generic over `P: SequencePublisher` to decouple from runtime-specific event transport
/// and metrics infrastructure.
pub struct ActiveSequencesMultiWorker<P: SequencePublisher> {
    pub(super) workers: ShardedRwLock<WorkerTable>,
    pub(super) request_index: RequestIndex,
    pub(super) prompt_registry: PromptRegistry,
    block_size: usize,
    pub(super) router_id: u64,
    pub(super) publisher: Arc<P>,
    publish_failure_logs: SequencePublishFailureLogLimiter,
    remote_state_updates: watch::Sender<()>,
    #[cfg(test)]
    remote_state_update_count: AtomicUsize,
    pub(super) replica_sync: bool,
    pub(super) replica_worker_policy: ReplicaWorkerPolicy,
    replica_request_lease_observer: OnceLock<Arc<dyn ReplicaRequestLeaseObserver>>,
    pub(super) pending_worker_events: Mutex<PendingWorkerEvents>,
    worker_type: &'static str,
    /// Requests the absolute-age expiry guard removed. Lease expiry is not counted.
    expired_requests: AtomicU64,
}

impl<P: SequencePublisher + 'static> ActiveSequencesMultiWorker<P> {
    /// Create a new multi-worker sequence tracker.
    ///
    /// `dp_sizes` maps worker IDs to their data-parallel size (number of dp_ranks).
    pub fn new(
        publisher: P,
        block_size: usize,
        dp_range: HashMap<u64, (u32, u32)>,
        replica_sync: bool,
        router_id: u64,
        worker_type: &'static str,
    ) -> Self {
        Self::new_with_options(
            publisher,
            block_size,
            dp_range,
            replica_sync,
            router_id,
            worker_type,
            SequenceTrackerOptions {
                replica_worker_policy: ReplicaWorkerPolicy::LazyRegister,
                expiry_duration: Some(active_request_expiry_duration()),
            },
        )
    }

    /// Create a tracker that relies exclusively on explicit request lifecycle events.
    pub fn new_without_expiry(
        publisher: P,
        block_size: usize,
        dp_range: HashMap<u64, (u32, u32)>,
        replica_sync: bool,
        router_id: u64,
        worker_type: &'static str,
    ) -> Self {
        Self::new_with_options(
            publisher,
            block_size,
            dp_range,
            replica_sync,
            router_id,
            worker_type,
            SequenceTrackerOptions {
                replica_worker_policy: ReplicaWorkerPolicy::LazyRegister,
                expiry_duration: None,
            },
        )
    }

    /// Create a tracker with an explicit worker-admission policy for replica events.
    pub fn new_with_replica_worker_policy(
        publisher: P,
        block_size: usize,
        dp_range: HashMap<u64, (u32, u32)>,
        replica_sync: bool,
        router_id: u64,
        worker_type: &'static str,
        replica_worker_policy: ReplicaWorkerPolicy,
    ) -> Self {
        Self::new_with_options(
            publisher,
            block_size,
            dp_range,
            replica_sync,
            router_id,
            worker_type,
            SequenceTrackerOptions {
                replica_worker_policy,
                expiry_duration: Some(active_request_expiry_duration()),
            },
        )
    }

    /// Builds a tracker from resolved replica-admission and expiry policies.
    pub fn new_with_options(
        publisher: P,
        block_size: usize,
        dp_range: HashMap<u64, (u32, u32)>,
        replica_sync: bool,
        router_id: u64,
        worker_type: &'static str,
        options: SequenceTrackerOptions,
    ) -> Self {
        assert!(block_size > 0, "block_size must be greater than 0");
        let (remote_state_updates, _) = watch::channel(());
        let workers = WorkerTable::new_with_expiry(block_size, &dp_range, options.expiry_duration);
        let initial_workers: Vec<_> = workers.workers().collect();
        let prompt_registry = PromptRegistry::new(initial_workers.iter().copied());
        let publisher = Arc::new(publisher);
        for worker in &initial_workers {
            publisher.observe_worker_registered(worker, worker_type);
        }

        Self {
            workers: ShardedRwLock::new(workers),
            request_index: RequestIndex::default(),
            prompt_registry,
            block_size,
            router_id,
            publisher,
            publish_failure_logs: SequencePublishFailureLogLimiter::default(),
            remote_state_updates,
            #[cfg(test)]
            remote_state_update_count: AtomicUsize::new(0),
            replica_sync,
            replica_worker_policy: options.replica_worker_policy,
            replica_request_lease_observer: OnceLock::new(),
            pending_worker_events: Mutex::default(),
            expired_requests: AtomicU64::new(0),
            worker_type,
        }
    }

    /// Test hook: panics unless every tracked request and block has been released.
    #[cfg(any(test, feature = "testing"))]
    pub fn assert_completely_drained(&self, decay_now: Instant) {
        let active_blocks = self.active_blocks();
        assert!(
            active_blocks.values().all(|&count| count == 0),
            "expected all workers to have zero active blocks, got {active_blocks:?}",
        );

        let active_tokens = self.active_tokens(decay_now);
        assert!(
            active_tokens.values().all(|&count| count == 0),
            "expected all workers to have zero active tokens, got {active_tokens:?}",
        );

        let active_requests = self.active_request_counts();
        assert!(
            active_requests.values().all(|&count| count == 0),
            "expected all workers to have zero active requests, got {active_requests:?}",
        );

        assert!(
            self.request_index.is_empty(),
            "expected no active request-to-worker mappings, found {}",
            self.request_index.worker_len(),
        );
        assert!(
            self.prompt_registry.is_block_index_empty(),
            "expected reverse block index to be empty after drain",
        );
    }

    fn publish_worker_load_snapshot(
        &self,
        worker: WorkerWithDpRank,
        load: WorkerLoadSnapshot,
        decay_now: Instant,
    ) {
        let snapshot = self.observe_worker_load_snapshot(worker, load, decay_now);
        self.publisher.publish_scheduler_load(snapshot);
    }

    pub(super) fn observe_worker_load_snapshot(
        &self,
        worker: WorkerWithDpRank,
        load: WorkerLoadSnapshot,
        decay_now: Instant,
    ) -> SchedulerLoadSnapshot {
        let active_blocks = load.active_blocks;
        let active_tokens = load.active_tokens(decay_now);

        self.publisher.observe_load(
            &worker,
            self.worker_type,
            LocalWorkerLoad {
                active_blocks,
                active_tokens,
                active_requests: load.active_requests,
                prefill_requests: load.prefill_requests,
            },
        );

        SchedulerLoadSnapshot {
            worker,
            active_decode_blocks: active_blocks as u64,
            active_prefill_tokens: active_tokens as u64,
        }
    }

    fn enqueue_publish_event(&self, event: impl FnOnce() -> ActiveSequenceEvent) {
        if !self.replica_sync {
            return;
        }
        let event = event();

        // TODO: Publish explicit prompt-load decay timestamps with these events so peer routers
        // can mirror the same oldest-prefill anchor instead of approximating from receive time.
        // FIFO begins at this enqueue boundary. Local mutation completes first, so overlapping
        // lifecycle calls can enqueue in a different order from their local mutations; replica
        // sync is best-effort and peer expiry reconciles stale state.
        let request_id = event.request_id.clone();
        let worker = event.worker;
        if let Err(error) = self.publisher.enqueue_event(event) {
            match error.downcast_ref::<SequencePublishQueueError>() {
                Some(SequencePublishQueueError::Full { capacity, .. }) => {
                    if let Some(dropped_events) =
                        self.publish_failure_logs.record_full(Instant::now())
                    {
                        tracing::error!(
                            request_id = %request_id,
                            worker = ?worker,
                            capacity,
                            dropped_events_since_last_log = dropped_events,
                            error = %format!("{error:#}"),
                            "active-sequence publish queue full; dropping newest event"
                        );
                    }
                }
                Some(SequencePublishQueueError::Closed {
                    capacity,
                    during_shutdown: true,
                    ..
                }) => {
                    if self.publish_failure_logs.record_shutdown_closed() {
                        tracing::debug!(
                            request_id = %request_id,
                            worker = ?worker,
                            capacity,
                            error = %format!("{error:#}"),
                            "active-sequence publish queue closed during shutdown"
                        );
                    }
                }
                Some(SequencePublishQueueError::Closed {
                    capacity,
                    during_shutdown: false,
                    ..
                }) => {
                    if let Some(dropped_events) = self
                        .publish_failure_logs
                        .record_unexpected_closed(Instant::now())
                    {
                        tracing::error!(
                            request_id = %request_id,
                            worker = ?worker,
                            capacity,
                            dropped_events_since_last_log = dropped_events,
                            error = %format!("{error:#}"),
                            "active-sequence publish queue closed unexpectedly; dropping event"
                        );
                    }
                }
                None => {
                    tracing::error!(
                        request_id = %request_id,
                        worker = ?worker,
                        error = %error,
                        "failed to enqueue active-sequence event"
                    );
                }
            }
        }
    }

    /// Subscribe to remote lifecycle updates that were applied through replica sync.
    ///
    /// The queue uses this to react immediately when a peer router frees prompt
    /// capacity locally.
    pub fn subscribe_remote_state_changes(&self) -> watch::Receiver<()> {
        self.remote_state_updates.subscribe()
    }

    /// Install the one router-owned observer for mirrored request attempts.
    pub fn set_replica_request_lease_observer(
        &self,
        observer: Arc<dyn ReplicaRequestLeaseObserver>,
    ) -> bool {
        self.replica_request_lease_observer.set(observer).is_ok()
    }

    pub(super) fn replica_request_lease_observer(
        &self,
    ) -> Option<&Arc<dyn ReplicaRequestLeaseObserver>> {
        self.replica_request_lease_observer.get()
    }

    pub(super) fn notify_remote_state_update(&self) {
        #[cfg(test)]
        self.remote_state_update_count
            .fetch_add(1, Ordering::Relaxed);
        let _ = self.remote_state_updates.send(());
    }

    #[cfg(test)]
    fn remote_state_update_count(&self) -> usize {
        self.remote_state_update_count.load(Ordering::Relaxed)
    }

    /// Register one worker and reject duplicate worker IDs.
    pub fn register_worker(&self, range: WorkerDpRange) -> Result<(), WorkerTopologyError> {
        let change = {
            let mut table = self.workers.write();
            table.register_worker(self.block_size, range)?
        };

        for worker in &change.added {
            tracing::debug!("Registering worker {:?}", worker);
        }
        self.apply_worker_topology_change(&change);
        self.finish_worker_topology_change(&change);
        Ok(())
    }

    /// Add or update one worker without changing unrelated workers.
    ///
    /// This supports external routing calls that provide different worker
    /// subsets over time. Updating a worker replaces only that worker's DP
    /// ranks and preserves unrelated lazily-created slots.
    pub fn upsert_worker(&self, range: WorkerDpRange) -> Result<(), WorkerTopologyError> {
        let change = {
            let mut table = self.workers.write();
            table.upsert_worker(self.block_size, range)?
        };

        for removed in &change.removed {
            tracing::debug!("Removing external worker rank {:?}", removed.worker);
        }
        for worker in &change.added {
            tracing::debug!("Registering external worker rank {:?}", worker);
        }
        self.apply_worker_topology_change(&change);
        self.finish_worker_topology_change(&change);
        Ok(())
    }

    /// Unregister one worker and all of its DP ranks.
    pub fn unregister_worker(&self, worker_id: WorkerId) -> Result<(), WorkerTopologyError> {
        let change = {
            let mut table = self.workers.write();
            table.unregister_worker(self.block_size, worker_id)?
        };

        for removed in &change.removed {
            tracing::warn!("Removing worker {:?}", removed.worker);
        }
        self.apply_worker_topology_change(&change);
        self.finish_worker_topology_change(&change);
        Ok(())
    }

    /// Replace the complete authoritative worker topology.
    ///
    /// Workers absent from `ranges`, including lazily-created slots, are removed.
    pub fn reconcile_workers(
        &self,
        ranges: impl IntoIterator<Item = WorkerDpRange>,
    ) -> Result<(), WorkerTopologyError> {
        let change = {
            let mut table = self.workers.write();
            table.reconcile(self.block_size, ranges.into_iter().collect())?
        };

        for removed in &change.removed {
            tracing::warn!("Removing worker {:?}", removed.worker);
        }
        for worker in &change.added {
            tracing::warn!("Adding worker {:?}", worker);
        }

        self.apply_worker_topology_change(&change);
        self.finish_worker_topology_change(&change);
        Ok(())
    }

    /// Return the authoritative worker ranges, sorted by worker ID.
    pub fn worker_ranges(&self) -> Vec<WorkerDpRange> {
        self.workers.read().worker_ranges()
    }

    /// Return whether the authoritative topology contains any workers.
    pub fn has_registered_workers(&self) -> bool {
        self.workers.read().has_registered_workers()
    }

    /// Maintains the same topology-change invariant as the prior implementation:
    /// mutate `WorkerTable` under `workers.write()`, then clean up derived state
    /// after releasing the table lock.
    fn apply_worker_topology_change(&self, change: &WorkerTopologyChange) {
        for removed in &change.removed {
            self.request_index.remove_worker_requests(removed.worker);
        }
        self.prompt_registry
            .apply_topology_change_without_cleanup(change);
    }

    fn finish_worker_topology_change(&self, change: &WorkerTopologyChange) {
        for removed in &change.removed {
            self.publisher
                .observe_worker_removed(&removed.worker, self.worker_type);
        }
        for worker in &change.added {
            self.publisher
                .observe_worker_registered(worker, self.worker_type);
        }
        self.prompt_registry.maybe_cleanup();
    }

    pub fn add_request(
        &self,
        req: SequenceRequest,
        decay_now: Instant,
    ) -> Result<(), SequenceError> {
        self.add_request_admitted(req, decay_now).map(|_| ())
    }

    /// Book an admitted request on its worker and return the attempt id minted for it.
    pub fn add_request_admitted(
        &self,
        req: SequenceRequest,
        decay_now: Instant,
    ) -> Result<AttemptId, SequenceError> {
        self.add_request_impl(req, decay_now, true)
    }

    /// Add a request only when its worker is already registered.
    ///
    /// External control planes use this stricter variant so a request racing
    /// worker removal cannot lazily recreate the removed worker.
    pub fn add_request_if_registered(
        &self,
        req: SequenceRequest,
        decay_now: Instant,
    ) -> Result<(), SequenceError> {
        self.add_request_if_registered_admitted(req, decay_now)
            .map(|_| ())
    }

    pub fn add_request_if_registered_admitted(
        &self,
        req: SequenceRequest,
        decay_now: Instant,
    ) -> Result<AttemptId, SequenceError> {
        self.add_request_impl(req, decay_now, false)
    }

    fn add_request_impl(
        &self,
        req: SequenceRequest,
        decay_now: Instant,
        lazily_register_worker: bool,
    ) -> Result<AttemptId, SequenceError> {
        let event = self.replica_sync.then(|| ActiveSequenceEvent {
            request_id: req.request_id.clone(),
            worker: req.worker,
            data: ActiveSequenceEventData::AddRequest {
                token_sequence: req.token_sequence.clone(),
                track_prefill_tokens: req.track_prefill_tokens,
                expected_output_tokens: req.expected_output_tokens,
                prefill_load_hint: req.prefill_load_hint,
            },
            router_id: self.router_id,
            origin: Default::default(),
        });
        let attempt_id = self.add_request_local(req, decay_now, lazily_register_worker)?;
        if let Some(event) = event {
            self.enqueue_publish_event(|| event);
        }
        Ok(attempt_id)
    }

    /// The worker rank `request_id` is booked on, if any.
    pub fn request_worker(&self, request_id: &str) -> Option<WorkerWithDpRank> {
        self.request_index.worker_for(request_id)
    }

    /// Return the live booking for `request_id`, so callers can fence later
    /// lifecycle steps to this attempt.
    pub fn request_booking(&self, request_id: &str) -> Option<SchedulerBookingDescriptor> {
        let booking = self.request_index.booking_for(request_id)?;
        Some(SchedulerBookingDescriptor {
            request_id: request_id.to_string(),
            worker: booking.worker,
            attempt_id: booking.attempt_id,
        })
    }

    /// Whether `booking` still names the live attempt for its request on its worker.
    pub fn has_booking(&self, booking: &SchedulerBookingDescriptor) -> bool {
        self.request_index.booking_for(&booking.request_id)
            == Some(RequestBooking {
                worker: booking.worker,
                attempt_id: booking.attempt_id,
            })
    }

    /// Republish the ordered completion event for `booking` while it is still
    /// the live booking; serialized with free/rebook through the worker's
    /// sequence lock.
    pub fn publish_prefill_completed_if_booking(
        &self,
        booking: &SchedulerBookingDescriptor,
    ) -> bool {
        let table = self.workers.read();
        let Some(&idx) = table.index.get(&booking.worker) else {
            return false;
        };
        let _seq = table.slots[idx].sequences.write();
        if !self.has_booking(booking) {
            return false;
        }
        self.enqueue_prefill_completed(booking);
        true
    }

    /// Re-send the idempotent completion event for `booking` so peer routers keep
    /// its mirrored lease alive. Skips a booking that is gone, that mirrors a peer's,
    /// or that is still in prefill (the mark would move it to decode on peers).
    pub fn publish_prefill_keepalive_if_booking(&self, booking: &SchedulerBookingDescriptor) {
        let table = self.workers.read();
        let Some(&idx) = table.index.get(&booking.worker) else {
            return;
        };
        let seq = table.slots[idx].sequences.read();
        let own_booking = RequestBooking {
            worker: booking.worker,
            attempt_id: booking.attempt_id,
        };
        if self
            .request_index
            .booking_and_replica_router(&booking.request_id)
            != Some((own_booking, None))
            || !seq.is_prefill_completed(&booking.request_id)
        {
            return;
        }
        // Enqueued under the sequence lock: the mark carries no attempt id, so it must
        // not follow this booking's `Free` onto a later attempt of the same request.
        self.enqueue_prefill_completed(booking);
    }

    fn enqueue_prefill_completed(&self, booking: &SchedulerBookingDescriptor) {
        self.enqueue_publish_event(|| ActiveSequenceEvent {
            request_id: booking.request_id.clone(),
            worker: booking.worker,
            data: ActiveSequenceEventData::MarkPrefillCompleted,
            router_id: self.router_id,
            origin: Default::default(),
        });
    }

    /// Free all blocks associated with a request.
    ///
    /// Note: This operation is idempotent. Calling it multiple times for the same request
    /// is a silent no-op (double free is allowed).
    ///
    /// This also performs the underlying prefill-complete cleanup via
    /// `ActiveSequences::free`, so callers do not need to call
    /// [`Self::mark_prefill_completed`] before freeing a completed request.
    pub fn free(
        &self,
        request_id: &RequestId,
        decay_now: Instant,
    ) -> Result<LifecycleMutationOutcome, SequenceError> {
        let Some(worker) = self.request_index.worker_for(request_id) else {
            return Ok(LifecycleMutationOutcome::NoChange);
        };
        self.free_on_worker(request_id, worker, decay_now)
    }

    fn free_on_worker(
        &self,
        request_id: &RequestId,
        worker: WorkerWithDpRank,
        decay_now: Instant,
    ) -> Result<LifecycleMutationOutcome, SequenceError> {
        let state_changed = match self.mutate_request_worker_prompt_state_local(
            worker,
            request_id,
            decay_now,
            |seqs, rid, decay_now| seqs.free(rid, decay_now),
        ) {
            Ok(outcome) => outcome,
            Err(SequenceError::RequestNotFound { .. }) => {
                return Ok(LifecycleMutationOutcome::Applied);
            }
            Err(error) => return Err(error),
        };
        let Some(()) = self
            .request_index
            .remove_request_if_worker(request_id, worker)
        else {
            return Ok(state_changed);
        };
        self.enqueue_publish_event(|| ActiveSequenceEvent {
            request_id: request_id.clone(),
            worker,
            data: ActiveSequenceEventData::Free,
            router_id: self.router_id,
            origin: Default::default(),
        });
        Ok(LifecycleMutationOutcome::Applied)
    }

    /// Release `request_id`'s booking only if it is still on `worker`.
    ///
    /// This is safe for delayed cleanup that captured a worker when it acquired
    /// the booking. An ownership mismatch or already-freed request is a no-op.
    pub fn free_if_worker(
        &self,
        request_id: &RequestId,
        worker: WorkerWithDpRank,
        decay_now: Instant,
    ) -> Result<LifecycleMutationOutcome, SequenceError> {
        if self.request_index.worker_for(request_id) != Some(worker) {
            return Ok(LifecycleMutationOutcome::NoChange);
        }
        self.free_on_worker(request_id, worker, decay_now)
    }

    /// Release only the scheduler booking owned by one request attempt.
    pub fn free_if_booking(
        &self,
        request_id: &RequestId,
        worker: WorkerWithDpRank,
        attempt_id: AttemptId,
        decay_now: Instant,
    ) -> Result<LifecycleMutationOutcome, SequenceError> {
        self.release_if_booking(
            request_id,
            worker,
            attempt_id,
            decay_now,
            BookingReleaseVisibility::Publish,
        )
    }

    /// Expire one request attempt locally without publishing a replica `Free` event.
    pub fn expire_if_booking(
        &self,
        request_id: &RequestId,
        worker: WorkerWithDpRank,
        attempt_id: AttemptId,
        decay_now: Instant,
    ) -> Result<LifecycleMutationOutcome, SequenceError> {
        self.release_if_booking(
            request_id,
            worker,
            attempt_id,
            decay_now,
            BookingReleaseVisibility::LocalOnly,
        )
    }

    fn release_if_booking(
        &self,
        request_id: &RequestId,
        worker: WorkerWithDpRank,
        attempt_id: AttemptId,
        decay_now: Instant,
        visibility: BookingReleaseVisibility,
    ) -> Result<LifecycleMutationOutcome, SequenceError> {
        let expected = RequestBooking { worker, attempt_id };
        let (state_changed, removed, load) = {
            let table = self.workers.read();
            let Some(&idx) = table.index.get(&worker) else {
                drop(table);
                let removed = self
                    .request_index
                    .remove_request_if_booking(request_id, worker, attempt_id)
                    .is_some();
                return Ok(if removed {
                    LifecycleMutationOutcome::Applied
                } else {
                    LifecycleMutationOutcome::NoChange
                });
            };
            let slot = &table.slots[idx];
            let mut seq = slot.sequences.write();
            // Recheck after taking the sequence lock. A replacement attempt may
            // install its booking before it can update this same worker state.
            if self.request_index.booking_for(request_id) != Some(expected) {
                return Ok(LifecycleMutationOutcome::NoChange);
            }
            let delta = seq.free(request_id, decay_now);
            let state_changed = delta.is_some();
            let load = delta.map(|delta| {
                let load = seq.worker_load_snapshot();
                self.prompt_registry
                    .apply_membership_delta_and_load(worker, delta, load);
                load
            });
            let removed = self
                .request_index
                .remove_request_if_booking(request_id, worker, attempt_id);
            (state_changed, removed, load)
        };
        if let Some(load) = load {
            self.publish_worker_load_snapshot(worker, load, decay_now);
        }
        let booking_removed = removed.is_some();
        if let Some(()) = removed
            && matches!(visibility, BookingReleaseVisibility::Publish)
        {
            self.enqueue_publish_event(|| ActiveSequenceEvent {
                request_id: request_id.clone(),
                worker,
                data: ActiveSequenceEventData::Free,
                router_id: self.router_id,
                origin: Default::default(),
            });
        }
        Ok(if state_changed || booking_removed {
            LifecycleMutationOutcome::Applied
        } else {
            LifecycleMutationOutcome::NoChange
        })
    }

    /// Mark prefill as completed for a request.
    ///
    /// Note: Calling this multiple times for the same request is allowed and will be a no-op
    /// after the first call (idempotent).
    pub fn mark_prefill_completed(
        &self,
        request_id: &RequestId,
        decay_now: Instant,
    ) -> Result<LifecycleMutationOutcome, SequenceError> {
        let Some(worker) = self.request_index.worker_for(request_id) else {
            return Ok(LifecycleMutationOutcome::NoChange);
        };
        let (completion, load) = {
            let table = self.workers.read();
            let Some(&idx) = table.index.get(&worker) else {
                drop(table);
                return Err(self.stale_request_not_found(
                    request_id,
                    worker,
                    "mark_prefill_completed",
                ));
            };
            let mut seq = table.slots[idx].sequences.write();
            let completion = seq.mark_prefill_completed(request_id, decay_now);
            if completion == PrefillCompletion::Unchanged {
                return Ok(LifecycleMutationOutcome::NoChange);
            }
            let load = seq.worker_load_snapshot();
            self.prompt_registry.replace_worker_load_state(worker, load);
            (completion, load)
        };
        self.settle_prefill_completion(worker, completion, load, decay_now);
        Ok(if completion == PrefillCompletion::LoadReleased {
            LifecycleMutationOutcome::Applied
        } else {
            LifecycleMutationOutcome::NoChange
        })
    }

    /// Publish load released by a prefill completion. A completion that released no
    /// prompt load changes no scheduler state, so it only refreshes the load gauges.
    fn settle_prefill_completion(
        &self,
        worker: WorkerWithDpRank,
        completion: PrefillCompletion,
        load: WorkerLoadSnapshot,
        decay_now: Instant,
    ) {
        if completion == PrefillCompletion::LoadReleased {
            self.publish_worker_load_snapshot(worker, load, decay_now);
        } else {
            let _ = self.observe_worker_load_snapshot(worker, load, decay_now);
        }
    }

    /// Mark prefill complete if `attempt_id` still owns the booking, and publish the
    /// ordered completion event for every phase change, so peer routers move the
    /// request to decode even when it held no prompt load.
    pub fn mark_prefill_completed_if_booking(
        &self,
        request_id: &RequestId,
        worker: WorkerWithDpRank,
        attempt_id: AttemptId,
        decay_now: Instant,
    ) -> Result<PrefillCompletion, SequenceError> {
        let expected = RequestBooking { worker, attempt_id };
        let (completion, load) = {
            let table = self.workers.read();
            let Some(&idx) = table.index.get(&worker) else {
                drop(table);
                self.request_index
                    .remove_request_if_booking(request_id, worker, attempt_id);
                return Ok(PrefillCompletion::Unchanged);
            };
            let mut seq = table.slots[idx].sequences.write();
            if self.request_index.booking_for(request_id) != Some(expected) {
                return Ok(PrefillCompletion::Unchanged);
            }
            let completion = seq.mark_prefill_completed(request_id, decay_now);
            if completion == PrefillCompletion::Unchanged {
                return Ok(completion);
            }
            let load = seq.worker_load_snapshot();
            self.prompt_registry.replace_worker_load_state(worker, load);
            (completion, load)
        };

        self.settle_prefill_completion(worker, completion, load, decay_now);
        self.enqueue_publish_event(|| ActiveSequenceEvent {
            request_id: request_id.clone(),
            worker,
            data: ActiveSequenceEventData::MarkPrefillCompleted,
            router_id: self.router_id,
            origin: Default::default(),
        });
        Ok(completion)
    }

    /// Publish the router's ordered completion fallback independently of the local mutation.
    /// This is a no-op when the request no longer has a live worker booking.
    pub fn publish_prefill_completed(&self, request_id: &RequestId) {
        if !self.replica_sync {
            return;
        }
        let Some(worker) = self.request_index.worker_for(request_id) else {
            return;
        };
        self.enqueue_publish_event(|| ActiveSequenceEvent {
            request_id: request_id.clone(),
            worker,
            data: ActiveSequenceEventData::MarkPrefillCompleted,
            router_id: self.router_id,
            origin: Default::default(),
        });
    }

    /// Add an output block with optional fractional decay weight.
    ///
    /// This is used during generation to track output blocks as they are created.
    /// The decay_fraction represents how "temporary" the block is based on generation progress.
    // NOTE: Output blocks remain local and are intentionally not replicated because their
    // frequency would consume disproportionate replica-sync network bandwidth. Keep their load
    // observation local too: a full snapshot containing replica-local output state must not
    // overwrite shared worker load reported by another router.
    pub fn add_output_block(
        &self,
        request_id: &RequestId,
        decay_fraction: Option<f64>,
    ) -> Result<(), SequenceError> {
        let worker = self.request_index.worker_for(request_id).ok_or_else(|| {
            SequenceError::RequestNotFound {
                request_id: request_id.clone(),
            }
        })?;

        let load = {
            let table = self.workers.read();
            let Some(&idx) = table.index.get(&worker) else {
                drop(table);
                return Err(self.stale_request_not_found(request_id, worker, "add_output_block"));
            };
            let mut seq = table.slots[idx].sequences.write();
            if !seq.add_output_blocks(request_id, 1, decay_fraction) {
                return Err(SequenceError::RequestNotFound {
                    request_id: request_id.clone(),
                });
            }
            let load = seq.worker_load_snapshot();
            self.prompt_registry.replace_worker_load_state(worker, load);
            load
        };

        let _ = self.observe_worker_load_snapshot(worker, load, Instant::now());

        Ok(())
    }

    /// Add `num_blocks` output blocks to the request only if `attempt_id` is still its live
    /// booking on `worker`.
    pub fn add_output_blocks_if_booking(
        &self,
        request_id: &RequestId,
        worker: WorkerWithDpRank,
        attempt_id: AttemptId,
        num_blocks: usize,
        decay_fraction: Option<f64>,
    ) -> Result<LifecycleMutationOutcome, SequenceError> {
        self.update_output_if_booking(
            request_id,
            worker,
            attempt_id,
            num_blocks,
            decay_fraction,
            None,
        )
    }

    /// Apply native block accounting and optional raw progress under the same booking fence.
    pub fn update_output_if_booking(
        &self,
        request_id: &RequestId,
        worker: WorkerWithDpRank,
        attempt_id: AttemptId,
        num_blocks: usize,
        decay_fraction: Option<f64>,
        progress: Option<DecodeProgressUpdate>,
    ) -> Result<LifecycleMutationOutcome, SequenceError> {
        if num_blocks == 0 && progress.is_none() {
            return Ok(LifecycleMutationOutcome::NoChange);
        }
        let expected = RequestBooking { worker, attempt_id };
        let load = {
            let table = self.workers.read();
            let Some(&idx) = table.index.get(&worker) else {
                drop(table);
                self.request_index
                    .remove_request_if_booking(request_id, worker, attempt_id);
                return Ok(LifecycleMutationOutcome::NoChange);
            };
            let mut seq = table.slots[idx].sequences.write();
            if self.request_index.booking_for(request_id) != Some(expected) {
                return Ok(LifecycleMutationOutcome::NoChange);
            }
            let blocks_changed = seq.add_output_blocks(request_id, num_blocks, decay_fraction);
            let progress_changed =
                progress.is_some_and(|update| seq.observe_decode_progress(request_id, update));
            if !blocks_changed && !progress_changed {
                return Ok(LifecycleMutationOutcome::NoChange);
            }
            if !blocks_changed {
                return Ok(LifecycleMutationOutcome::Applied);
            }
            let load = seq.worker_load_snapshot();
            self.prompt_registry.replace_worker_load_state(worker, load);
            load
        };

        let _ = self.observe_worker_load_snapshot(worker, load, Instant::now());
        Ok(LifecycleMutationOutcome::Applied)
    }

    /// Read this rank's complete decoding-owner summary on demand.
    pub fn decode_progress_for(&self, worker: WorkerWithDpRank) -> Option<DecodeProgress> {
        self.read_decode_progress(worker, ActiveSequences::decode_progress_summary)
    }

    /// Read this rank's observed subset on demand.
    pub fn partial_decode_progress_for(
        &self,
        worker: WorkerWithDpRank,
    ) -> Option<PartialDecodeProgress> {
        self.read_decode_progress(worker, ActiveSequences::partial_decode_progress_summary)
    }

    fn read_decode_progress<T>(
        &self,
        worker: WorkerWithDpRank,
        read: impl FnOnce(&ActiveSequences) -> Option<T>,
    ) -> Option<T> {
        let table = self.workers.read();
        let &index = table.index.get(&worker)?;
        read(&table.slots.get(index)?.sequences.read())
    }

    /// Get the number of workers.
    #[cfg(test)]
    pub fn num_workers(&self) -> usize {
        self.workers.read().slots.len()
    }

    pub fn potential_blocks_and_tokens_at<const INCLUDE_ACTIVE_REQUESTS: bool>(
        &self,
        token_sequence: Option<&[SequenceHash]>,
        prefill_token_deltas: &PrefillTokenDeltas,
        decay_now: Instant,
    ) -> PotentialLoadMaps {
        self.prompt_registry
            .potential_blocks_and_tokens::<INCLUDE_ACTIVE_REQUESTS>(
                token_sequence,
                prefill_token_deltas,
                decay_now,
            )
    }

    pub fn project_worker_loads(
        &self,
        token_sequence: Option<&[SequenceHash]>,
        decay_now: Instant,
    ) -> FxHashMap<WorkerWithDpRank, WorkerLoadProjection> {
        let mut projections = FxHashMap::default();
        self.project_worker_loads_into(token_sequence, decay_now, &mut projections, None);
        projections
    }

    /// Project every registered rank's load for one request into `projections`. With
    /// `full_ranks`, the pass also counts the ranks past its busy thresholds per worker.
    /// Returns the load table's version, which changes whenever a rank is added or removed,
    /// or reports another capacity.
    pub fn project_worker_loads_into(
        &self,
        token_sequence: Option<&[SequenceHash]>,
        decay_now: Instant,
        projections: &mut FxHashMap<WorkerWithDpRank, WorkerLoadProjection>,
        full_ranks: Option<&mut FullRankCounts>,
    ) -> u64 {
        self.prompt_registry.project_worker_loads_into(
            token_sequence,
            decay_now,
            projections,
            full_ranks,
        )
    }

    /// Overwrite each of `workers`' entries in `projections` with its entry in
    /// [`Self::project_worker_loads_into`], and judge it again in the `full_ranks` that pass
    /// counted. `version` is what that pass returned: false, with nothing overwritten, when
    /// a rank was added or removed since, or reported another capacity.
    pub fn reproject_worker_loads(
        &self,
        token_sequence: Option<&[SequenceHash]>,
        decay_now: Instant,
        workers: &[WorkerWithDpRank],
        version: u64,
        projections: &mut FxHashMap<WorkerWithDpRank, WorkerLoadProjection>,
        full_ranks: Option<&mut FullRankCounts>,
    ) -> bool {
        self.prompt_registry.reproject_worker_loads(
            token_sequence,
            decay_now,
            workers,
            version,
            projections,
            full_ranks,
        )
    }

    /// Count full ranks from derived snapshots without materializing request load rows.
    pub fn record_full_worker_ranks_at(&self, decay_now: Instant, full_ranks: &mut FullRankCounts) {
        self.prompt_registry
            .record_full_worker_ranks_at(decay_now, full_ranks);
    }

    /// `worker`'s `additional_active_blocks` in a projection of `token_sequence`, computed
    /// for that rank alone.
    pub fn additional_active_blocks(
        &self,
        token_sequence: &[SequenceHash],
        worker: WorkerWithDpRank,
    ) -> usize {
        self.prompt_registry
            .additional_active_blocks(token_sequence, worker)
    }

    /// Read ranks' loads one at a time at `decay_now`, without projecting every rank.
    pub fn worker_load_reader(&self, decay_now: Instant) -> WorkerLoadReader<'_> {
        self.prompt_registry.worker_load_reader(decay_now)
    }

    /// Record the capacity each worker's ranks report, so the projection pass can judge a
    /// rank's load against it. Ranks outside the registered topology are ignored; a worker
    /// that reports nothing keeps unreported capacity.
    pub fn set_worker_capacities(
        &self,
        capacities: impl IntoIterator<Item = (WorkerDpRange, WorkerCapacity)>,
    ) {
        for (range, capacity) in capacities {
            let end = range.dp_start.saturating_add(range.dp_size);
            for dp_rank in range.dp_start..end {
                self.prompt_registry
                    .set_worker_capacity(WorkerWithDpRank::new(range.worker_id, dp_rank), capacity);
            }
        }
    }

    /// Query all workers for their current number of active blocks.
    pub fn active_blocks(&self) -> HashMap<WorkerWithDpRank, usize> {
        self.prompt_registry.active_blocks()
    }

    /// Query all workers for their current number of active tokens.
    pub fn active_tokens(&self, decay_now: Instant) -> HashMap<WorkerWithDpRank, usize> {
        self.prompt_registry.active_tokens(decay_now)
    }

    /// Test hook: true if any worker satisfies `predicate` on its active token count.
    #[cfg(any(test, feature = "testing"))]
    pub fn any_worker_matches_active_tokens(
        &self,
        decay_now: Instant,
        predicate: impl FnMut(WorkerWithDpRank, usize) -> bool,
    ) -> bool {
        self.prompt_registry
            .any_worker_matches_active_tokens(decay_now, predicate)
    }

    pub fn active_request_counts(&self) -> HashMap<WorkerWithDpRank, usize> {
        self.prompt_registry.active_request_counts()
    }

    /// Age of the oldest request still counted on `worker`, if it has one.
    ///
    /// Scans that worker's active requests under its lock: for inspection endpoints, not the
    /// selection path or a periodic publisher.
    pub fn oldest_request_age(&self, worker: WorkerWithDpRank, now: Instant) -> Option<Duration> {
        let table = self.workers.read();
        let &index = table.index.get(&worker)?;
        let started_at = table
            .slots
            .get(index)?
            .sequences
            .read()
            .oldest_request_started_at()?;
        Some(now.saturating_duration_since(started_at))
    }

    /// Requests the absolute-age expiry guard has removed since this tracker started.
    ///
    /// Lease expiry ([`Self::expire_if_booking`]) is not counted, so a tracker built without
    /// an expiry duration always reports `0`.
    pub fn expired_requests(&self) -> u64 {
        self.expired_requests.load(Ordering::Relaxed)
    }

    /// Count the requests the expiry guard removed and drop them from the request index.
    /// Every path that drains `expired_request_ids` ends here, so none can skip the count.
    pub(super) fn forget_expired_requests(&self, expired: &HashSet<RequestId>) {
        if expired.is_empty() {
            return;
        }
        self.expired_requests
            .fetch_add(expired.len() as u64, Ordering::Relaxed);
        self.request_index.remove_requests(expired);
    }

    /// Force expire stale requests across all workers (one-shot).
    ///
    /// This is necessary because worker expiration otherwise only runs as a side-effect
    /// of `add_request`. If a worker has many expired active sequences and no new
    /// requests are added, expiration never runs. This method forces it on all workers.
    ///
    /// To run this periodically, use start_periodic_force_expiry_across_all_workers.
    pub fn force_expire_requests_across_all_workers(&self) {
        let now = Instant::now();
        let table = self.workers.read();
        let mut removed_request_count = 0;
        for slot in &table.slots {
            let mut seq = slot.sequences.write();
            let outcome = seq.force_expiry();
            if !outcome.expired_request_ids.is_empty() {
                let load = seq.worker_load_snapshot();
                self.prompt_registry.apply_membership_delta_and_load(
                    slot.worker,
                    outcome.membership_delta,
                    load,
                );
                removed_request_count += outcome.expired_request_ids.len();
                self.forget_expired_requests(&outcome.expired_request_ids);
                self.publish_worker_load_snapshot(slot.worker, load, now);
            }
        }
        drop(table);
        let duration = now.elapsed();
        tracing::debug!(
            duration = duration.as_secs_f64(),
            removed_request_count,
            "Force expired stale requests across all workers"
        );
    }

    /// Spawn a background task that calls `force_expire_requests_across_all_workers`
    /// at the given interval until `cancel_token` is cancelled.
    ///
    /// **Concurrency note:** This type is always used as `Arc<ActiveSequencesMultiWorker>`. All
    /// mutation is via interior mutability (`ShardedRwLock<WorkerTable>`, `DashMap`), so the
    /// periodic task only needs `&self` and does not block other callers.
    pub fn start_periodic_force_expiry_across_all_workers(
        self: &Arc<Self>,
        cancel_token: CancellationToken,
    ) {
        let this = Arc::clone(self);
        tokio::spawn(async move {
            let mut expiry_interval =
                tokio::time::interval(FORCE_EXPIRE_REQUESTS_ACROSS_ALL_WORKERS_INTERVAL);
            expiry_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    _ = expiry_interval.tick() => {
                        this.force_expire_requests_across_all_workers();
                    }
                    _ = cancel_token.cancelled() => {
                        break;
                    }
                }
            }
        });
    }

    pub(super) fn ensure_worker_registered(&self, worker: WorkerWithDpRank) {
        {
            let table = self.workers.read();
            if table.index.contains_key(&worker) {
                return;
            }
        }

        self.ensure_worker_registered_after_miss(worker);
    }

    fn ensure_worker_registered_after_miss(&self, worker: WorkerWithDpRank) {
        // Called only after any read guard has been dropped.
        let mut table = self.workers.write();
        if table.index.contains_key(&worker) {
            return;
        }

        tracing::debug!(?worker, "Lazily registering worker in slot tracker");
        let change = table.ensure_worker(self.block_size, worker);
        drop(table);

        self.apply_worker_topology_change(&change);
        self.finish_worker_topology_change(&change);
    }

    fn add_request_local(
        &self,
        req: SequenceRequest,
        decay_now: Instant,
        lazily_register_worker: bool,
    ) -> Result<AttemptId, SequenceError> {
        let SequenceRequest {
            request_id,
            token_sequence,
            track_prefill_tokens,
            expected_output_tokens,
            prefill_load_hint,
            worker,
        } = req;

        let mut attempted_lazy_registration = false;

        let (expired_request_ids, load, attempt_id) = loop {
            let table = self.workers.read();
            let Some(&idx) = table.index.get(&worker) else {
                drop(table);
                if !lazily_register_worker || attempted_lazy_registration {
                    return Err(SequenceError::WorkerNotFound { worker });
                }
                attempted_lazy_registration = true;
                self.ensure_worker_registered_after_miss(worker);
                continue;
            };
            let attempt_id = self
                .request_index
                .try_insert_request(request_id.clone(), worker, None)
                .map_err(|existing_worker| SequenceError::DuplicateRequest {
                    request_id: request_id.clone(),
                    worker: existing_worker,
                })?;
            let slot = &table.slots[idx];
            let mut seq = slot.sequences.write();
            let outcome = seq.add_request_with_prefill_tracking(
                request_id,
                token_sequence,
                expected_output_tokens,
                track_prefill_tokens,
                prefill_load_hint,
                decay_now,
            );
            let load = seq.worker_load_snapshot();
            self.prompt_registry.apply_membership_delta_and_load(
                worker,
                outcome.membership_delta,
                load,
            );
            break (outcome.expired_request_ids, load, attempt_id);
        };

        self.forget_expired_requests(&expired_request_ids);

        self.publish_worker_load_snapshot(worker, load, decay_now);

        Ok(attempt_id)
    }

    fn stale_request_not_found(
        &self,
        request_id: &RequestId,
        worker: WorkerWithDpRank,
        operation: &'static str,
    ) -> SequenceError {
        if self.request_index.worker_for(request_id) == Some(worker) {
            self.request_index.remove_request(request_id);
            tracing::warn!(
                %request_id,
                ?worker,
                operation,
                "request index referenced a missing worker slot; removed stale mapping"
            );
        } else {
            tracing::warn!(
                %request_id,
                ?worker,
                operation,
                "request worker slot disappeared before the mutation ran"
            );
        }

        SequenceError::RequestNotFound {
            request_id: request_id.clone(),
        }
    }

    fn mutate_request_worker_prompt_state_local(
        &self,
        worker: WorkerWithDpRank,
        request_id: &RequestId,
        decay_now: Instant,
        mutate_fn: impl FnOnce(
            &mut ActiveSequences,
            &RequestId,
            Instant,
        ) -> Option<PromptMembershipDelta>,
    ) -> Result<LifecycleMutationOutcome, SequenceError> {
        let load = {
            let table = self.workers.read();
            let Some(&idx) = table.index.get(&worker) else {
                drop(table);
                return Err(self.stale_request_not_found(request_id, worker, "free_or_mutate"));
            };
            let slot = &table.slots[idx];
            let mut seq = slot.sequences.write();
            let Some(delta) = mutate_fn(&mut seq, request_id, decay_now) else {
                return Ok(LifecycleMutationOutcome::NoChange);
            };
            let load = seq.worker_load_snapshot();
            self.prompt_registry
                .apply_membership_delta_and_load(worker, delta, load);
            load
        };

        self.publish_worker_load_snapshot(worker, load, decay_now);

        Ok(LifecycleMutationOutcome::Applied)
    }
}

#[cfg(test)]
mod tests;
