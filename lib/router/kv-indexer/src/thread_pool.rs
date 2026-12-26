// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::prelude::ResidencyOwnerKeyExt;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, AtomicUsize},
    },
    thread::JoinHandle,
};

use async_trait::async_trait;
use dashmap::DashMap;
use rustc_hash::FxBuildHasher;
use tokio::sync::oneshot;

use super::approximate_lru::{ApproximateLruCommandSink, await_lane_reply};
use super::concurrent_radix_tree_compressed::ConcurrentRadixTreeCompressed;
use super::{
    ApproximateLruClient, ApproximateLruIncarnation, ApproximateLruLease, ApproximateLruStats,
    ApproximateLruTask, ApproximateRetentionConfig, KvIndexerInterface, KvIndexerMetrics,
    KvRouterError, ResidentBlockCountsHandle, ShardSizeSnapshot, SyncIndexer, WorkerLookupStats,
    WorkerTask, panic_payload_message,
};
#[cfg(feature = "bench")]
use super::{
    EventCompletionBuffer, EventCompletionWriter, ObservationError, ObservationSeal,
    ObservedEnqueueReceipt, ThreadPoolObservationPlan, ThreadPoolObservationSnapshot,
};
use crate::prelude::*;
use crate::pruning::{BlockEntry, PruneConfig, WorkerPruneManager};
use dynamo_router_protocol::attempt::AttemptId;
use dynamo_tokens::SequenceHash;
#[cfg(feature = "bench")]
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

/// Generic wrapper that provides [`KvIndexerInterface`] for any [`SyncIndexer`] backend.
///
/// Spawns N OS threads for processing write events (sticky-routed by `(WorkerId, dp_rank)`).
/// Read operations (find_matches) are executed inline on the caller's thread,
/// avoiding channel overhead and allowing reads to scale with callers.
///
/// # Architecture
///
/// ```text
///                                       +------------------------------------+
///                                       |     N Worker Threads (OS threads)  |
///                                       |                                    |
///  worker_event_channels[0] ----------> |   Thread 0: blocking recv loop     |
///  worker_event_channels[1] ----------> |   Thread 1: blocking recv loop     |
///  worker_event_channels[N] ----------> |   Thread N: blocking recv loop     |
///                                       |                                    |
///  find_matches() ---(inline)---------> |   Arc<T: SyncIndexer>              |
///                                       |   (shared, thread-safe)            |
///                                       +------------------------------------+
/// ```
pub struct ThreadPoolIndexer<T: SyncIndexer> {
    /// Shared backend - thread-safe via internal locking.
    backend: Arc<T>,

    /// Maps `(WorkerId, dp_rank)` to a worker thread for indexer-lifetime sticky routing.
    ///
    /// This is not a live-worker registry: entries intentionally remain for the
    /// indexer's lifetime. Producers read this assignment before enqueueing, so
    /// removing an entry without a generation-aware handoff could let later work
    /// overtake tasks already queued on the old thread.
    worker_assignments: Arc<DashMap<WorkerWithDpRank, usize, FxBuildHasher>>,
    /// Monotonic round-robin reservation sequence for new rank streams.
    ///
    /// This is not an active-worker count: cold rank removals also reserve a slot
    /// so the removal and any subsequent rank restore share one FIFO.
    worker_assignment_count: Arc<AtomicUsize>,

    /// Channels to send tasks to worker threads (one per thread).
    /// Sending `WorkerTask::Terminate` signals the thread to shut down.
    worker_event_channels: Vec<flume::Sender<WorkerTask>>,

    /// Number of worker threads.
    num_workers: usize,
    /// Block size for KV cache.
    kv_block_size: u32,

    /// Handles to worker threads for joining on shutdown.
    thread_handles: Mutex<Vec<JoinHandle<()>>>,

    /// Cancelled when the matching worker thread exits, including by panic.
    thread_exited: Vec<tokio_util::sync::CancellationToken>,

    /// Live per-rank block counts, once a policy reads them.
    resident_blocks: std::sync::OnceLock<ResidentBlockCountsHandle>,

    /// Approximate-mode TTL pruning manager. None for normal event-driven mode.
    prune_manager: Option<WorkerPruneManager>,

    /// Cancellation token for the threaded prune pump.
    prune_pump_cancel: Option<tokio_util::sync::CancellationToken>,

    /// Synthetic event IDs for approximate store/remove events.
    synthetic_event_id: Arc<AtomicU64>,

    /// Whether approximate routing decisions use request-scoped LRU leases.
    approximate_lru_enabled: bool,

    #[cfg(feature = "bench")]
    observation_active: AtomicBool,

    /// The backend's maintenance thread, if it asked for one and it hasn't been stopped.
    maintenance: Mutex<Option<MaintenanceThread>>,
}

/// A thread that runs the backend's maintenance off the event lanes. `shutdown` and
/// `Drop` stop and join it before the lanes.
struct MaintenanceThread {
    /// Dropping this stops the thread.
    stop: flume::Sender<()>,
    handle: JoinHandle<()>,
}

impl MaintenanceThread {
    fn spawn<T: SyncIndexer>(backend: &Arc<T>) -> Option<Self> {
        let interval = backend.background_maintenance_interval()?;
        let (stop, stopped) = flume::bounded::<()>(0);
        // Weak, so the thread never keeps the backend alive.
        let backend = Arc::downgrade(backend);
        let handle = std::thread::Builder::new()
            .name("kv-maint".to_string())
            .spawn(move || {
                while let Err(flume::RecvTimeoutError::Timeout) = stopped.recv_timeout(interval) {
                    let Some(backend) = backend.upgrade() else {
                        return;
                    };
                    backend.run_background_maintenance();
                }
            })
            .expect("failed to spawn kv-maint thread");
        Some(Self { stop, handle })
    }

    fn stop_and_join(self) {
        drop(self.stop);
        let _ = self.handle.join();
    }
}

struct ThreadPoolLruSink {
    sender: flume::Sender<WorkerTask>,
    fallback_prune_manager: WorkerPruneManager,
    /// The owning lane's `thread_exited` token.
    lane_exited: tokio_util::sync::CancellationToken,
}

impl ApproximateLruCommandSink for ThreadPoolLruSink {
    fn send(&self, mut task: ApproximateLruTask) -> Result<(), KvRouterError> {
        task.observe_enqueue_depth(self.sender.len());
        task.set_fallback_prune_manager(self.fallback_prune_manager.clone());
        self.sender
            .send(WorkerTask::ApproximateLru(task))
            .map_err(|_| KvRouterError::IndexerOffline)
    }

    fn lane_exited(&self) -> &tokio_util::sync::CancellationToken {
        &self.lane_exited
    }
}

#[cfg(feature = "bench")]
struct ObservationLease<'a> {
    active: &'a AtomicBool,
}

#[cfg(feature = "bench")]
impl Drop for ObservationLease<'_> {
    fn drop(&mut self) {
        self.active.store(false, AtomicOrdering::Release);
    }
}

#[cfg(feature = "bench")]
pub struct ThreadPoolObservationSession<'a, T: SyncIndexer> {
    indexer: &'a ThreadPoolIndexer<T>,
    epoch: std::time::Instant,
    seal_tasks: Vec<Option<WorkerTask>>,
    seal_receivers: Vec<oneshot::Receiver<Option<ObservationSeal>>>,
    harvest_tasks: Vec<Option<WorkerTask>>,
    harvest_receivers: Vec<oneshot::Receiver<EventCompletionBuffer>>,
    queue_depth_at_stop: Vec<usize>,
    lease: ObservationLease<'a>,
}

#[cfg(feature = "bench")]
pub struct ThreadPoolObservationDrain<'a, T: SyncIndexer> {
    indexer: &'a ThreadPoolIndexer<T>,
    seal_tasks: Vec<Option<WorkerTask>>,
    seal_receivers: Vec<oneshot::Receiver<Option<ObservationSeal>>>,
    harvest_tasks: Vec<Option<WorkerTask>>,
    harvest_receivers: Vec<oneshot::Receiver<EventCompletionBuffer>>,
    queue_depth_at_stop: Vec<usize>,
    lease: ObservationLease<'a>,
}

#[cfg(feature = "bench")]
pub struct ThreadPoolSealedObservation<'a, T: SyncIndexer> {
    indexer: &'a ThreadPoolIndexer<T>,
    seals: Vec<ObservationSeal>,
    harvest_tasks: Vec<Option<WorkerTask>>,
    harvest_receivers: Vec<oneshot::Receiver<EventCompletionBuffer>>,
    queue_depth_at_stop: Vec<usize>,
    lease: ObservationLease<'a>,
}

impl<T: SyncIndexer> ThreadPoolIndexer<T> {
    pub fn num_workers(&self) -> usize {
        self.num_workers
    }

    pub fn approximate_lru_enabled(&self) -> bool {
        self.approximate_lru_enabled
    }

    /// How long a recorded routing decision stays in this index: the TTL of
    /// approximate mode, or the fallback TTL under LRU retention.
    pub fn approximate_ttl(&self) -> Option<std::time::Duration> {
        self.prune_manager.as_ref().map(WorkerPruneManager::ttl)
    }

    /// Create a new `ThreadPoolIndexer` wrapping the given backend.
    ///
    /// Spawns `num_workers` OS threads, each running a blocking recv loop
    /// that processes events by calling `backend.apply_event()`.
    ///
    /// # Arguments
    ///
    /// * `backend` - The thread-safe data structure to wrap
    /// * `num_workers` - Number of worker threads for event processing
    /// * `kv_block_size` - Block size for KV cache
    ///
    /// # Panics
    ///
    /// Panics if `num_workers` is 0.
    pub fn new(backend: T, num_workers: usize, kv_block_size: u32) -> Self {
        Self::new_with_metrics(backend, num_workers, kv_block_size, None)
    }

    /// Create a new `ThreadPoolIndexer` with optional metrics.
    ///
    /// Same as [`new`](Self::new) but allows passing `KvIndexerMetrics` so that
    /// each worker thread records `kv_cache_events_applied` counters, matching
    /// the observability of the single-threaded `KvIndexer` path.
    ///
    /// # Arguments
    ///
    /// * `backend` - The thread-safe data structure to wrap
    /// * `num_workers` - Number of worker threads for event processing
    /// * `kv_block_size` - Block size for KV cache
    /// * `metrics` - Optional metrics to record event application counts
    ///
    /// # Panics
    ///
    /// Panics if `num_workers` is 0.
    pub fn new_with_metrics(
        backend: T,
        num_workers: usize,
        kv_block_size: u32,
        metrics: Option<Arc<KvIndexerMetrics>>,
    ) -> Self {
        Self::new_with_metrics_and_approximate_retention(
            backend,
            num_workers,
            kv_block_size,
            metrics,
            None,
        )
    }

    pub fn new_with_pruning(
        backend: T,
        num_workers: usize,
        kv_block_size: u32,
        prune_config: PruneConfig,
    ) -> Self {
        Self::new_with_metrics_and_pruning(
            backend,
            num_workers,
            kv_block_size,
            None,
            Some(prune_config),
        )
    }

    pub fn new_with_metrics_and_pruning(
        backend: T,
        num_workers: usize,
        kv_block_size: u32,
        metrics: Option<Arc<KvIndexerMetrics>>,
        prune_config: Option<PruneConfig>,
    ) -> Self {
        Self::new_with_metrics_and_approximate_retention(
            backend,
            num_workers,
            kv_block_size,
            metrics,
            prune_config.map(ApproximateRetentionConfig::Ttl),
        )
    }

    pub fn new_with_metrics_and_approximate_retention(
        backend: T,
        num_workers: usize,
        kv_block_size: u32,
        metrics: Option<Arc<KvIndexerMetrics>>,
        retention: Option<ApproximateRetentionConfig>,
    ) -> Self {
        let (prune_config, approximate_lru_enabled) = match retention {
            Some(ApproximateRetentionConfig::Ttl(config)) => (Some(config), false),
            Some(ApproximateRetentionConfig::Lru { fallback_ttl }) => (Some(fallback_ttl), true),
            None => (None, false),
        };
        assert!(num_workers > 0, "Number of workers must be greater than 0");
        super::warn_on_unit_block_size("thread_pool", kv_block_size);

        let backend = Arc::new(backend);
        let mut worker_event_senders = Vec::new();
        let mut thread_handles = Vec::new();
        let mut thread_exited = Vec::new();
        let worker_assignments = Arc::new(DashMap::with_hasher(FxBuildHasher));
        let worker_assignment_count = Arc::new(AtomicUsize::new(0));
        let synthetic_event_id = Arc::new(AtomicU64::new(0));
        for worker_idx in 0..num_workers {
            let (event_sender, event_receiver) = flume::unbounded::<WorkerTask>();
            worker_event_senders.push(event_sender);
            let exited = tokio_util::sync::CancellationToken::new();
            thread_exited.push(exited.clone());

            let backend = Arc::clone(&backend);
            let metrics = metrics.clone();

            let handle = std::thread::spawn(move || {
                let _exited = exited.drop_guard();
                // This is observability, not recovery: if the worker panics, log
                // through tracing and then preserve the panic for join().
                let panic_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if let Err(error) = backend.lane_worker(worker_idx, event_receiver, metrics) {
                        tracing::error!(
                            worker_thread_index = worker_idx,
                            ?error,
                            "Thread pool worker exited with an error; worker thread is now dead"
                        );
                    }
                }));

                if let Err(panic_payload) = panic_result {
                    let panic_msg = panic_payload_message(&*panic_payload);
                    tracing::error!(
                        target: "dynamo_kv_router::thread_pool_worker_panic",
                        worker_thread_index = worker_idx,
                        panic_message = %panic_msg,
                        "Thread pool worker panicked; worker thread is now dead"
                    );
                    std::panic::resume_unwind(panic_payload);
                }
            });
            thread_handles.push(handle);
        }

        let prune_manager = prune_config.map(WorkerPruneManager::new);
        let prune_pump_cancel = prune_manager.as_ref().map(|prune_manager| {
            let cancel = tokio_util::sync::CancellationToken::new();
            Self::spawn_prune_pump(
                prune_manager.clone(),
                worker_event_senders.clone(),
                Arc::clone(&worker_assignments),
                Arc::clone(&worker_assignment_count),
                num_workers,
                Arc::clone(&synthetic_event_id),
                cancel.clone(),
            );
            cancel
        });

        let maintenance = MaintenanceThread::spawn(&backend);

        Self {
            backend,
            worker_assignments,
            worker_assignment_count,
            worker_event_channels: worker_event_senders,
            num_workers,
            kv_block_size,
            thread_handles: Mutex::new(thread_handles),
            thread_exited,
            resident_blocks: std::sync::OnceLock::new(),
            prune_manager,
            prune_pump_cancel,
            synthetic_event_id,
            approximate_lru_enabled,
            #[cfg(feature = "bench")]
            observation_active: AtomicBool::new(false),
            maintenance: Mutex::new(maintenance),
        }
    }

    fn approximate_lru_client_for_worker(
        &self,
        worker: WorkerWithDpRank,
    ) -> Option<ApproximateLruClient> {
        if !self.approximate_lru_enabled {
            return None;
        }
        let thread_idx = Self::get_or_assign_thread_idx(
            &self.worker_assignments,
            &self.worker_assignment_count,
            worker,
            self.num_workers,
        );
        Some(ApproximateLruClient::new(Arc::new(ThreadPoolLruSink {
            sender: self.worker_event_channels[thread_idx].clone(),
            fallback_prune_manager: self
                .prune_manager
                .as_ref()
                .expect("LRU fallback TTL requires a prune manager")
                .clone(),
            lane_exited: self.thread_exited[thread_idx].clone(),
        })))
    }

    pub fn begin_approximate_lru_request(
        &self,
        worker: WorkerWithDpRank,
        incarnation: ApproximateLruIncarnation,
        attempt_id: AttemptId,
    ) -> Option<ApproximateLruLease> {
        let client = self.approximate_lru_client_for_worker(worker)?;
        Some(client.begin_request(worker, incarnation, attempt_id))
    }

    pub async fn set_approximate_lru_capacity(
        &self,
        worker: WorkerWithDpRank,
        incarnation: ApproximateLruIncarnation,
        capacity: Option<usize>,
    ) -> Result<(), KvRouterError> {
        let Some(client) = self.approximate_lru_client_for_worker(worker) else {
            return Ok(());
        };
        client.set_capacity(worker, incarnation, capacity).await
    }

    pub fn set_approximate_lru_capacity_now(
        &self,
        worker: WorkerWithDpRank,
        incarnation: ApproximateLruIncarnation,
        capacity: Option<usize>,
    ) -> Result<(), KvRouterError> {
        let Some(client) = self.approximate_lru_client_for_worker(worker) else {
            return Ok(());
        };
        client.set_capacity_now(worker, incarnation, capacity)
    }

    pub async fn approximate_lru_stats(&self) -> Result<ApproximateLruStats, KvRouterError> {
        if !self.approximate_lru_enabled {
            return Ok(ApproximateLruStats::default());
        }
        let mut total = ApproximateLruStats::default();
        for (sender, exited) in self.worker_event_channels.iter().zip(&self.thread_exited) {
            let client = ApproximateLruClient::new(Arc::new(ThreadPoolLruSink {
                sender: sender.clone(),
                fallback_prune_manager: self
                    .prune_manager
                    .as_ref()
                    .expect("LRU fallback TTL requires a prune manager")
                    .clone(),
                lane_exited: exited.clone(),
            }));
            let stats = client.stats().await?;
            total.ranks += stats.ranks;
            total.fallback_ranks += stats.fallback_ranks;
            total.resident_blocks += stats.resident_blocks;
            total.active_blocks += stats.active_blocks;
            total.inactive_blocks += stats.inactive_blocks;
            total.private_blocks += stats.private_blocks;
            total.leases += stats.leases;
            total.overcapacity_blocks += stats.overcapacity_blocks;
            total.requests = total.requests.saturating_add(stats.requests);
            total.request_messages = total
                .request_messages
                .saturating_add(stats.request_messages);
            total.output_batches = total.output_batches.saturating_add(stats.output_batches);
            total.fallback_activations = total
                .fallback_activations
                .saturating_add(stats.fallback_activations);
            total.eviction_batches = total
                .eviction_batches
                .saturating_add(stats.eviction_batches);
            total.evicted_blocks = total.evicted_blocks.saturating_add(stats.evicted_blocks);
            total.mutation_queue_depth += stats.mutation_queue_depth;
            total.mutation_wait_ns = total
                .mutation_wait_ns
                .saturating_add(stats.mutation_wait_ns);
            total.mutation_wait_samples = total
                .mutation_wait_samples
                .saturating_add(stats.mutation_wait_samples);
        }
        Ok(total)
    }

    /// Get a reference to the underlying backend.
    pub fn backend(&self) -> &T {
        &self.backend
    }

    /// Get a cloned `Arc` to the underlying backend.
    ///
    /// Useful when a caller needs to hand off an owned `Arc<T>` to a blocking
    /// task (e.g. `tokio::task::spawn_blocking`) without cloning the backend
    /// itself.
    pub fn backend_arc(&self) -> Arc<T> {
        Arc::clone(&self.backend)
    }

    fn stop_maintenance(&self) {
        let maintenance = self
            .maintenance
            .lock()
            .expect("maintenance mutex poisoned")
            .take();
        if let Some(maintenance) = maintenance {
            maintenance.stop_and_join();
        }
    }

    #[cfg(feature = "bench")]
    pub async fn begin_observation(
        &self,
        plan: ThreadPoolObservationPlan,
    ) -> Result<ThreadPoolObservationSession<'_, T>, ObservationError> {
        if plan.expected_events_by_worker.is_empty() {
            return Err(ObservationError::EmptyPlan);
        }
        if self
            .observation_active
            .compare_exchange(false, true, AtomicOrdering::AcqRel, AtomicOrdering::Acquire)
            .is_err()
        {
            return Err(ObservationError::AlreadyActive);
        }
        let lease = ObservationLease {
            active: &self.observation_active,
        };

        let mut seen = BTreeSet::new();
        let mut expected_events_per_queue = vec![0usize; self.num_workers];
        for &(worker_id, expected_events) in &plan.expected_events_by_worker {
            if !seen.insert(worker_id) {
                return Err(ObservationError::DuplicateWorker(worker_id));
            }
            // The current observation corpus models one rank-zero stream per worker.
            // Production routing below uses the event's actual rank.
            let worker = WorkerWithDpRank::from_worker_id(worker_id);
            let worker_idx = Self::get_or_assign_thread_idx(
                &self.worker_assignments,
                &self.worker_assignment_count,
                worker,
                self.num_workers,
            );
            expected_events_per_queue[worker_idx] = expected_events_per_queue[worker_idx]
                .checked_add(expected_events)
                .ok_or(ObservationError::CapacityOverflow(worker_idx))?;
        }

        let mut install_receivers = Vec::with_capacity(self.num_workers);
        let mut seal_tasks = Vec::with_capacity(self.num_workers);
        let mut seal_receivers = Vec::with_capacity(self.num_workers);
        let mut harvest_tasks = Vec::with_capacity(self.num_workers);
        let mut harvest_receivers = Vec::with_capacity(self.num_workers);

        for (worker_idx, &capacity) in expected_events_per_queue.iter().enumerate() {
            let (install_tx, install_rx) = oneshot::channel();
            self.worker_event_channels[worker_idx]
                .send(WorkerTask::InstallObservation {
                    writer: EventCompletionWriter::new(plan.epoch, capacity),
                    resp: install_tx,
                })
                .map_err(|_| ObservationError::WorkerOffline(worker_idx))?;
            install_receivers.push(install_rx);

            let (seal_tx, seal_rx) = oneshot::channel();
            seal_tasks.push(Some(WorkerTask::SealObservation(seal_tx)));
            seal_receivers.push(seal_rx);

            let (harvest_tx, harvest_rx) = oneshot::channel();
            harvest_tasks.push(Some(WorkerTask::HarvestObservation(harvest_tx)));
            harvest_receivers.push(harvest_rx);
        }

        for (worker_idx, receiver) in install_receivers.into_iter().enumerate() {
            let accepted = await_observation_reply(
                receiver,
                &self.thread_exited[worker_idx],
                worker_idx,
                ObservationError::InstallCanceled,
            )
            .await?;
            if !accepted {
                return Err(ObservationError::InstallRejected(worker_idx));
            }
        }

        Ok(ThreadPoolObservationSession {
            indexer: self,
            epoch: plan.epoch,
            seal_tasks,
            seal_receivers,
            harvest_tasks,
            harvest_receivers,
            queue_depth_at_stop: vec![0; self.num_workers],
            lease,
        })
    }

    /// Bench hook: enqueue one owned event on its worker's lane as an observed event; the
    /// receipt carries `correlation_id` and is timed against `epoch`.
    #[cfg(feature = "bench")]
    pub fn enqueue_active_observation_owned(
        &self,
        event: RouterEvent,
        correlation_id: u32,
        epoch: std::time::Instant,
    ) -> Result<ObservedEnqueueReceipt, ObservationError> {
        if !self.observation_active.load(AtomicOrdering::Acquire) {
            return Err(ObservationError::ProducerClosed);
        }
        let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
        let worker_idx = self
            .worker_assignments
            .get(&worker)
            .map(|entry| *entry)
            .ok_or(ObservationError::UnknownWorker(worker.worker_id))?;

        self.worker_event_channels[worker_idx]
            .send(WorkerTask::ObservedEvent {
                event,
                correlation_id,
            })
            .map_err(|_| ObservationError::WorkerOffline(worker_idx))?;
        let accepted_ns = epoch.elapsed().as_nanos().min(u64::MAX as u128) as u64;

        Ok(ObservedEnqueueReceipt {
            accepted_ns,
            event_worker: worker_idx,
        })
    }

    #[cfg(feature = "bench")]
    fn capture_queue_depths(&self, depths: &mut [usize]) {
        for (depth, channel) in depths.iter_mut().zip(&self.worker_event_channels) {
            *depth = channel.len();
        }
    }

    /// Each worker thread's per-rank block counts, or `None` for a thread that has exited.
    async fn lane_lookup_stats(&self) -> Vec<Option<WorkerLookupStats>> {
        if self.backend.stats_span_every_lane() {
            let _ = self.flush_and_wait().await;
        }
        // Every request goes out before the first wait, so the threads answer in parallel and
        // the wait is the slowest lane's, not their sum.
        let pending: Vec<_> = self
            .worker_event_channels
            .iter()
            .zip(&self.thread_exited)
            .map(|(channel, exited)| {
                let (resp_tx, resp_rx) = oneshot::channel();
                channel
                    .send(WorkerTask::Stats(resp_tx))
                    .ok()
                    .map(|()| (resp_rx, exited))
            })
            .collect();
        let mut stats = Vec::with_capacity(pending.len());
        for lane in pending {
            let Some((resp_rx, exited)) = lane else {
                stats.push(None);
                continue;
            };
            stats.push(await_lane_reply(resp_rx, exited).await.ok());
        }
        stats
    }

    pub(crate) async fn worker_lookup_stats(&self) -> WorkerLookupStats {
        let mut worker_blocks = BTreeMap::new();
        for stats in self.lane_lookup_stats().await.into_iter().flatten() {
            for (worker, block_count) in stats.worker_blocks {
                *worker_blocks.entry(worker).or_insert(0usize) += block_count;
            }
        }
        WorkerLookupStats::from_worker_block_counts(worker_blocks)
    }

    /// [`Self::track_resident_blocks`], for benchmarking the event threads' cost of tracking.
    #[cfg(feature = "bench")]
    pub fn bench_track_resident_blocks(&self) -> ResidentBlockCountsHandle {
        self.track_resident_blocks()
    }

    /// Live per-rank block counts, which every worker thread starts keeping on the first call.
    pub(crate) fn track_resident_blocks(&self) -> ResidentBlockCountsHandle {
        self.resident_blocks
            .get_or_init(|| {
                let counts = ResidentBlockCountsHandle::default();
                for channel in &self.worker_event_channels {
                    // An exited thread never sees this, and its ranks read None.
                    let _ = channel.send(WorkerTask::TrackResidentBlocks(counts.clone()));
                }
                counts
            })
            .clone()
    }

    pub async fn get_workers(&self) -> Vec<WorkerId> {
        self.worker_lookup_stats()
            .await
            .worker_blocks
            .into_iter()
            .map(|(worker, _)| worker.worker_id)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// Enqueue a structural anchor on the same rank queue used by normal
    /// events for this source. Branch-sharded routing uses this to preserve
    /// Anchor-before-Stored ordering for the dependent suffix on that queue.
    pub(crate) fn enqueue_anchor(
        &self,
        worker: WorkerWithDpRank,
        anchor: super::AnchorTask,
    ) -> Result<(), KvRouterError> {
        let thread_idx = Self::get_or_assign_thread_idx(
            &self.worker_assignments,
            &self.worker_assignment_count,
            worker,
            self.num_workers,
        );
        self.worker_event_channels[thread_idx]
            .send(WorkerTask::Anchor { worker, anchor })
            .map_err(|_| KvRouterError::IndexerOffline)?;
        Ok(())
    }

    fn event_thread_indices(&self, event: &RouterEvent) -> (usize, Option<usize>) {
        let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
        let domain = event.resolved_residency_domain();
        let reset_scope = event.reset_scope();
        let state_source = event.state_source;

        if domain == Ok(ResidencyDomain::CacheOwner)
            && let Some(state_source) = state_source
        {
            return (self.cache_owner_thread_idx(state_source), None);
        }

        let worker_idx = Self::get_or_assign_thread_idx(
            &self.worker_assignments,
            &self.worker_assignment_count,
            worker,
            self.num_workers,
        );
        if reset_scope != Ok(Some(ResetScope::All)) {
            return (worker_idx, None);
        }
        let Some(state_source) = state_source else {
            return (worker_idx, None);
        };
        let cache_idx = self.cache_owner_thread_idx(state_source);
        (worker_idx, (cache_idx != worker_idx).then_some(cache_idx))
    }

    fn cache_owner_thread_idx(
        &self,
        state_source: dynamo_router_protocol::identity::CacheOwnerId,
    ) -> usize {
        let owner_key = ResidencyOwner::cache_owner(state_source)
            .compact_key()
            .digest();
        (u64::from_be_bytes(
            owner_key[..8]
                .try_into()
                .expect("residency owner digest is 16 bytes"),
        ) % self.num_workers as u64) as usize
    }

    /// Enqueue an event and report whether the worker queue accepted it.
    pub fn enqueue_event(&self, event: RouterEvent) -> Result<(), KvRouterError> {
        let (thread_idx, second_idx) = self.event_thread_indices(&event);
        if let Some(second_idx) = second_idx {
            self.worker_event_channels[thread_idx]
                .send(WorkerTask::Event(event.clone()))
                .map_err(|_| KvRouterError::IndexerOffline)?;
            self.worker_event_channels[second_idx]
                .send(WorkerTask::Event(event))
                .map_err(|_| KvRouterError::IndexerOffline)?;
            return Ok(());
        }
        self.worker_event_channels[thread_idx]
            .send(WorkerTask::Event(event))
            .map_err(|_| KvRouterError::IndexerOffline)?;
        Ok(())
    }

    /// Apply one event on its worker lane and wait for the backend result.
    pub async fn apply_event_and_wait(&self, event: RouterEvent) -> Result<(), KvRouterError> {
        let (thread_idx, second_idx) = self.event_thread_indices(&event);
        let enqueue = |idx: usize, event: RouterEvent| {
            let (resp_tx, resp_rx) = oneshot::channel();
            self.worker_event_channels[idx]
                .send(WorkerTask::EventWithAck {
                    event,
                    resp: resp_tx,
                })
                .map_err(|_| KvRouterError::IndexerOffline)?;
            Ok::<_, KvRouterError>((idx, resp_rx))
        };
        let receivers = if let Some(second_idx) = second_idx {
            vec![
                enqueue(thread_idx, event.clone())?,
                enqueue(second_idx, event)?,
            ]
        } else {
            vec![enqueue(thread_idx, event)?]
        };
        for (idx, receiver) in receivers {
            let applied = await_lane_reply(receiver, &self.thread_exited[idx]).await?;
            if !applied {
                return Err(KvRouterError::IndexerDroppedRequest);
            }
        }
        Ok(())
    }

    /// Wait until every worker queue has completed tasks accepted before this call.
    ///
    /// This is a FIFO progress barrier, not an event-result acknowledgement. Ordinary
    /// `WorkerTask::Event` application errors are logged by the worker and are not returned here.
    pub async fn flush_and_wait(&self) -> Result<(), KvRouterError> {
        let mut receivers = Vec::with_capacity(self.worker_event_channels.len());
        for (channel, exited) in self.worker_event_channels.iter().zip(&self.thread_exited) {
            let (resp_tx, resp_rx) = oneshot::channel();
            channel
                .send(WorkerTask::Flush(resp_tx))
                .map_err(|_| KvRouterError::IndexerOffline)?;
            receivers.push((resp_rx, exited));
        }
        for (receiver, exited) in receivers {
            await_lane_reply(receiver, exited).await?;
        }
        Ok(())
    }

    /// Wait until the FIFO lane for `worker` has completed tasks accepted before this call.
    ///
    /// NOTE: Rank-to-queue assignment is stable for the indexer's lifetime. Replacement reset
    /// depends on removal and acknowledgement using that same FIFO lane before activation. This
    /// proves queue progress only; ordinary event errors are logged by the worker.
    pub(crate) async fn flush_worker_lane_and_wait(
        &self,
        worker: WorkerWithDpRank,
    ) -> Result<(), KvRouterError> {
        let thread_idx = Self::get_or_assign_thread_idx(
            &self.worker_assignments,
            &self.worker_assignment_count,
            worker,
            self.num_workers,
        );
        let (resp_tx, resp_rx) = oneshot::channel();
        self.worker_event_channels[thread_idx]
            .send(WorkerTask::Flush(resp_tx))
            .map_err(|_| KvRouterError::IndexerOffline)?;
        await_lane_reply(resp_rx, &self.thread_exited[thread_idx]).await
    }

    /// Wait until all previously queued worker tasks have completed.
    ///
    /// Used primarily for testing and benchmarking to stop at a stable queue boundary before
    /// checking results. Individual event-application errors are observable only through logs and
    /// metrics, not this barrier.
    pub async fn flush(&self) {
        if let Err(error) = self.flush_and_wait().await {
            tracing::error!(%error, "Failed to flush thread-pool indexer");
        }
    }

    fn get_or_assign_thread_idx(
        worker_assignments: &DashMap<WorkerWithDpRank, usize, FxBuildHasher>,
        worker_assignment_count: &AtomicUsize,
        worker: WorkerWithDpRank,
        num_workers: usize,
    ) -> usize {
        if let Some(thread_idx) = worker_assignments.get(&worker).map(|entry| *entry) {
            return thread_idx;
        }

        *worker_assignments.entry(worker).or_insert_with(|| {
            let idx = worker_assignment_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            idx % num_workers
        })
    }

    async fn remove_worker_across_lanes_and_wait(
        &self,
        worker_id: WorkerId,
    ) -> Result<(), KvRouterError> {
        let mut lane_receivers = Vec::with_capacity(self.worker_event_channels.len());
        for (channel, exited) in self.worker_event_channels.iter().zip(&self.thread_exited) {
            let (resp_tx, resp_rx) = oneshot::channel();
            channel
                .send(WorkerTask::RemoveWorker {
                    worker_id,
                    sweep_tree: false,
                    resp: resp_tx,
                })
                .map_err(|_| KvRouterError::IndexerOffline)?;
            lane_receivers.push((resp_rx, exited));
        }
        for (receiver, exited) in lane_receivers {
            await_lane_reply(receiver, exited).await?;
        }

        // NOTE: The lifecycle caller stops this worker's source before removal. Broadcasting
        // keeps all admission bookkeeping off the event hot path; events concurrently admitted
        // before this barrier completes belong to the retiring source and may be removed.
        let (resp_tx, resp_rx) = oneshot::channel();
        self.worker_event_channels[0]
            .send(WorkerTask::RemoveWorker {
                worker_id,
                sweep_tree: true,
                resp: resp_tx,
            })
            .map_err(|_| KvRouterError::IndexerOffline)?;
        await_lane_reply(resp_rx, &self.thread_exited[0]).await?;
        Ok(())
    }

    fn next_synthetic_event_id(synthetic_event_id: &AtomicU64) -> u64 {
        synthetic_event_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    fn block_entries_for_hashes(
        worker: WorkerWithDpRank,
        sequence_hashes: &[SequenceHash],
    ) -> Vec<BlockEntry> {
        sequence_hashes
            .iter()
            .enumerate()
            .map(|(idx, h)| BlockEntry {
                key: ExternalSequenceBlockHash(*h),
                worker,
                seq_position: idx,
            })
            .collect()
    }

    fn stored_event_for_hashes(
        worker: WorkerWithDpRank,
        local_hashes: &[LocalBlockHash],
        sequence_hashes: &[SequenceHash],
        event_id: u64,
    ) -> RouterEvent {
        let blocks = local_hashes
            .iter()
            .zip(sequence_hashes.iter())
            .map(|(local_hash, sequence_hash)| KvCacheStoredBlockData {
                tokens_hash: *local_hash,
                block_hash: ExternalSequenceBlockHash(*sequence_hash),
                mm_extra_info: None,
            })
            .collect();

        RouterEvent::new(
            worker.worker_id,
            KvCacheEvent {
                event_id,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: None,
                    start_position: None,
                    blocks,
                }),
                dp_rank: worker.dp_rank,
            },
        )
    }

    fn enqueue_prune_removes(
        worker_event_channels: &[flume::Sender<WorkerTask>],
        worker_assignments: &DashMap<WorkerWithDpRank, usize, FxBuildHasher>,
        worker_assignment_count: &AtomicUsize,
        num_workers: usize,
        synthetic_event_id: &AtomicU64,
        entries: Vec<BlockEntry>,
    ) {
        let mut by_worker: BTreeMap<WorkerWithDpRank, BTreeSet<ExternalSequenceBlockHash>> =
            BTreeMap::new();
        for entry in entries {
            by_worker.entry(entry.worker).or_default().insert(entry.key);
        }

        for (worker, hashes) in by_worker {
            let event_id = Self::next_synthetic_event_id(synthetic_event_id);
            let event = RouterEvent::new(
                worker.worker_id,
                KvCacheEvent {
                    event_id,
                    data: KvCacheEventData::Removed(KvCacheRemoveData {
                        block_hashes: hashes.into_iter().collect(),
                    }),
                    dp_rank: worker.dp_rank,
                },
            );
            let thread_idx = Self::get_or_assign_thread_idx(
                worker_assignments,
                worker_assignment_count,
                worker,
                num_workers,
            );
            if let Err(error) = worker_event_channels[thread_idx].send(WorkerTask::Event(event)) {
                tracing::warn!(
                    thread_idx,
                    ?error,
                    "Failed to enqueue approximate TTL remove event"
                );
            }
        }
    }

    fn spawn_prune_pump(
        prune_manager: WorkerPruneManager,
        worker_event_channels: Vec<flume::Sender<WorkerTask>>,
        worker_assignments: Arc<DashMap<WorkerWithDpRank, usize, FxBuildHasher>>,
        worker_assignment_count: Arc<AtomicUsize>,
        num_workers: usize,
        synthetic_event_id: Arc<AtomicU64>,
        cancel: tokio_util::sync::CancellationToken,
    ) {
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let mut ready_rx = prune_manager.subscribe_ready();
                loop {
                    tokio::select! {
                        _ = cancel.cancelled() => break,
                        changed = ready_rx.changed() => {
                            if changed.is_err() {
                                break;
                            }
                            loop {
                                let entries = prune_manager.drain_pending_removes();
                                if entries.is_empty() {
                                    break;
                                }
                                Self::enqueue_prune_removes(
                                    &worker_event_channels,
                                    &worker_assignments,
                                    &worker_assignment_count,
                                    num_workers,
                                    &synthetic_event_id,
                                    entries,
                                );
                            }
                        }
                    }
                }
            });
        }
    }

    async fn record_routing_decision_hashes(
        &self,
        worker: WorkerWithDpRank,
        local_hashes: &[LocalBlockHash],
        sequence_hashes: &[SequenceHash],
    ) -> Result<(), KvRouterError> {
        if local_hashes.len() != sequence_hashes.len() {
            tracing::warn!(
                local_len = local_hashes.len(),
                sequence_len = sequence_hashes.len(),
                "Mismatched routing-decision hash lengths"
            );
            return Err(KvRouterError::IndexerDroppedRequest);
        }

        if self.approximate_lru_enabled {
            return Err(KvRouterError::Unsupported(
                "approximate LRU routing decisions require an admitted request attempt".to_string(),
            ));
        }

        self.record_ttl_fallback_hashes(worker, local_hashes, sequence_hashes)
            .await
    }

    pub async fn record_ttl_fallback_hashes(
        &self,
        worker: WorkerWithDpRank,
        local_hashes: &[LocalBlockHash],
        sequence_hashes: &[SequenceHash],
    ) -> Result<(), KvRouterError> {
        let Some(prune_manager) = &self.prune_manager else {
            // Approximate routing decisions are only recorded when explicitly enabled.
            return Ok(());
        };

        let event_id = Self::next_synthetic_event_id(&self.synthetic_event_id);
        let event = Self::stored_event_for_hashes(worker, local_hashes, sequence_hashes, event_id);
        let prune_entries = Self::block_entries_for_hashes(worker, sequence_hashes);
        let thread_idx = Self::get_or_assign_thread_idx(
            &self.worker_assignments,
            &self.worker_assignment_count,
            worker,
            self.num_workers,
        );

        let (resp_tx, resp_rx) = oneshot::channel();
        self.worker_event_channels[thread_idx]
            .send(WorkerTask::EventWithAck {
                event,
                resp: resp_tx,
            })
            .map_err(|_| KvRouterError::IndexerOffline)?;

        let applied = await_lane_reply(resp_rx, &self.thread_exited[thread_idx]).await?;
        if applied {
            prune_manager.insert_worker_block_entries(worker, prune_entries);
        }
        Ok(())
    }

    pub async fn process_routing_decision_with_hashes(
        &self,
        worker: WorkerWithDpRank,
        local_hashes: Vec<LocalBlockHash>,
        sequence_hashes: Vec<SequenceHash>,
    ) -> Result<(), KvRouterError> {
        self.record_routing_decision_hashes(worker, &local_hashes, &sequence_hashes)
            .await
    }

    pub async fn process_routing_decision_hash_slices(
        &self,
        worker: WorkerWithDpRank,
        local_hashes: &[LocalBlockHash],
        sequence_hashes: &[SequenceHash],
    ) -> Result<(), KvRouterError> {
        self.record_routing_decision_hashes(worker, local_hashes, sequence_hashes)
            .await
    }
}

impl ThreadPoolIndexer<ConcurrentRadixTreeCompressed> {
    pub async fn contains_worker_block(
        &self,
        worker: WorkerWithDpRank,
        block_hash: ExternalSequenceBlockHash,
    ) -> Result<bool, KvRouterError> {
        self.lane_contains_worker_block(worker, block_hash).await
    }
}

impl ThreadPoolIndexer<crate::rattle::RattleIndexer> {
    pub async fn contains_worker_block(
        &self,
        worker: WorkerWithDpRank,
        block_hash: ExternalSequenceBlockHash,
    ) -> Result<bool, KvRouterError> {
        self.lane_contains_worker_block(worker, block_hash).await
    }
}

impl<T: SyncIndexer> ThreadPoolIndexer<T> {
    /// Asks the worker's lane, after its queued events, whether the worker holds the block.
    async fn lane_contains_worker_block(
        &self,
        worker: WorkerWithDpRank,
        block_hash: ExternalSequenceBlockHash,
    ) -> Result<bool, KvRouterError> {
        let thread_idx = Self::get_or_assign_thread_idx(
            &self.worker_assignments,
            &self.worker_assignment_count,
            worker,
            self.num_workers,
        );
        let (resp_tx, resp_rx) = oneshot::channel();
        self.worker_event_channels[thread_idx]
            .send(WorkerTask::ContainsWorkerBlock {
                worker,
                block_hash,
                resp: resp_tx,
            })
            .map_err(|_| KvRouterError::IndexerOffline)?;
        await_lane_reply(resp_rx, &self.thread_exited[thread_idx]).await
    }
}

#[cfg(feature = "bench")]
impl<'a, T: SyncIndexer> ThreadPoolObservationSession<'a, T> {
    pub fn enqueue_observed_owned(
        &mut self,
        event: RouterEvent,
        correlation_id: u32,
    ) -> Result<ObservedEnqueueReceipt, ObservationError> {
        self.indexer
            .enqueue_active_observation_owned(event, correlation_id, self.epoch)
    }

    pub fn close_observed_producers(mut self) -> ThreadPoolObservationDrain<'a, T> {
        self.indexer
            .capture_queue_depths(&mut self.queue_depth_at_stop);

        ThreadPoolObservationDrain {
            indexer: self.indexer,
            seal_tasks: self.seal_tasks,
            seal_receivers: self.seal_receivers,
            harvest_tasks: self.harvest_tasks,
            harvest_receivers: self.harvest_receivers,
            queue_depth_at_stop: self.queue_depth_at_stop,
            lease: self.lease,
        }
    }
}

#[cfg(feature = "bench")]
async fn await_observation_reply<R>(
    reply: oneshot::Receiver<R>,
    lane_exited: &tokio_util::sync::CancellationToken,
    worker_idx: usize,
    canceled: fn(usize) -> ObservationError,
) -> Result<R, ObservationError> {
    await_lane_reply(reply, lane_exited)
        .await
        .map_err(|error| match error {
            KvRouterError::IndexerOffline => ObservationError::WorkerOffline(worker_idx),
            _ => canceled(worker_idx),
        })
}

#[cfg(feature = "bench")]
impl<'a, T: SyncIndexer> ThreadPoolObservationDrain<'a, T> {
    pub async fn seal(mut self) -> Result<ThreadPoolSealedObservation<'a, T>, ObservationError> {
        for worker_idx in 0..self.indexer.num_workers {
            let Some(task) = self.seal_tasks[worker_idx].take() else {
                return Err(ObservationError::SealTaskConsumed(worker_idx));
            };
            self.indexer.worker_event_channels[worker_idx]
                .send(task)
                .map_err(|_| ObservationError::WorkerOffline(worker_idx))?;
        }

        let mut seals = Vec::with_capacity(self.indexer.num_workers);
        for (worker_idx, receiver) in self.seal_receivers.into_iter().enumerate() {
            let seal = await_observation_reply(
                receiver,
                &self.indexer.thread_exited[worker_idx],
                worker_idx,
                ObservationError::SealCanceled,
            )
            .await?
            .ok_or(ObservationError::SealRejected(worker_idx))?;
            seals.push(seal);
        }

        Ok(ThreadPoolSealedObservation {
            indexer: self.indexer,
            seals,
            harvest_tasks: self.harvest_tasks,
            harvest_receivers: self.harvest_receivers,
            queue_depth_at_stop: self.queue_depth_at_stop,
            lease: self.lease,
        })
    }
}

#[cfg(feature = "bench")]
impl<T: SyncIndexer> ThreadPoolSealedObservation<'_, T> {
    pub fn latest_seal_ns(&self) -> u64 {
        self.seals
            .iter()
            .map(|seal| seal.sealed_ns)
            .max()
            .unwrap_or_default()
    }

    pub async fn harvest(mut self) -> Result<ThreadPoolObservationSnapshot, ObservationError> {
        for worker_idx in 0..self.indexer.num_workers {
            let Some(task) = self.harvest_tasks[worker_idx].take() else {
                return Err(ObservationError::HarvestTaskConsumed(worker_idx));
            };
            self.indexer.worker_event_channels[worker_idx]
                .send(task)
                .map_err(|_| ObservationError::WorkerOffline(worker_idx))?;
        }

        let mut buffers = Vec::with_capacity(self.indexer.num_workers);
        for (worker_idx, receiver) in self.harvest_receivers.into_iter().enumerate() {
            buffers.push(
                await_observation_reply(
                    receiver,
                    &self.indexer.thread_exited[worker_idx],
                    worker_idx,
                    ObservationError::HarvestCanceled,
                )
                .await?,
            );
        }

        let snapshot = ThreadPoolObservationSnapshot {
            seals: self.seals,
            buffers,
            queue_depth_at_stop: self.queue_depth_at_stop,
        };
        drop(self.lease);
        Ok(snapshot)
    }
}

impl<T: SyncIndexer> Drop for ThreadPoolIndexer<T> {
    fn drop(&mut self) {
        if let Some(cancel) = &self.prune_pump_cancel {
            cancel.cancel();
        }
        if let Some(prune_manager) = &self.prune_manager {
            prune_manager.shutdown();
        }

        self.stop_maintenance();

        // Send Terminate to all worker threads so they exit their recv loops
        // and drop their Arc<T> clones. Then join the threads to ensure the
        // clones are actually dropped before the compiler drops `self.backend`.
        // Without this, worker threads may still be alive when `backend` drops,
        // keeping the Arc refcount > 0 and preventing T::drop() from running.
        for channel in self.worker_event_channels.iter() {
            let _ = channel.send(WorkerTask::Terminate);
        }
        let handles = std::mem::take(
            &mut *self
                .thread_handles
                .lock()
                .expect("thread_handles mutex poisoned"),
        );
        for handle in handles {
            let _ = handle.join();
        }
    }
}

#[async_trait]
impl<T: SyncIndexer> KvIndexerInterface for ThreadPoolIndexer<T> {
    async fn find_matches(
        &self,
        sequence: Vec<LocalBlockHash>,
    ) -> Result<OverlapScores, KvRouterError> {
        // Execute inline on caller's thread - no channel dispatch
        Ok(self.backend.find_matches(&sequence, false))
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
                ..Default::default()
            },
        );
        Ok(self.backend.find_matches(&sequence, false))
    }

    async fn apply_event(&self, event: RouterEvent) {
        if let Err(error) = self.enqueue_event(event) {
            tracing::error!(%error, "Failed to enqueue event to thread-pool indexer");
        }
    }

    async fn remove_worker(&self, worker_id: WorkerId) {
        if let Some(prune_manager) = &self.prune_manager {
            prune_manager.remove_worker(worker_id);
        }

        if let Err(error) = self.remove_worker_across_lanes_and_wait(worker_id).await {
            tracing::error!(worker_id, %error, "Failed to remove worker across mutation lanes");
        }
    }

    // Waits like `remove_worker`: lookups read the tree inline, not through the lane.
    async fn remove_worker_dp_rank(&self, worker_id: WorkerId, dp_rank: DpRank) {
        if let Err(error) = self.reset_worker_dp_rank_and_wait(worker_id, dp_rank).await {
            tracing::error!(worker_id, dp_rank, %error, "Failed to remove worker rank");
        }
    }

    async fn reset_worker_dp_rank_and_wait(
        &self,
        worker_id: WorkerId,
        dp_rank: DpRank,
    ) -> Result<(), KvRouterError> {
        if self.approximate_lru_enabled {
            return self
                .approximate_lru_client_for_worker(WorkerWithDpRank::new(worker_id, dp_rank))
                .expect("LRU client is available when LRU is enabled")
                .reset_rank(WorkerWithDpRank::new(worker_id, dp_rank))
                .await;
        }

        if let Some(prune_manager) = &self.prune_manager {
            prune_manager.remove_worker_dp_rank(WorkerWithDpRank::new(worker_id, dp_rank));
        }

        let worker = WorkerWithDpRank::new(worker_id, dp_rank);
        // All mutations for one rank stream use this indexer-lifetime assignment,
        // so the removal and any subsequent rank restore share one FIFO.
        let thread_idx = Self::get_or_assign_thread_idx(
            &self.worker_assignments,
            &self.worker_assignment_count,
            worker,
            self.num_workers,
        );
        self.worker_event_channels[thread_idx]
            .send(WorkerTask::RemoveWorkerDpRank {
                worker_id,
                dp_rank,
                sweep_tree: true,
            })
            .map_err(|_| KvRouterError::IndexerOffline)?;

        self.flush_worker_lane_and_wait(worker).await
    }

    fn shutdown(&self) {
        if let Some(cancel) = &self.prune_pump_cancel {
            cancel.cancel();
        }
        if let Some(prune_manager) = &self.prune_manager {
            prune_manager.shutdown();
        }

        self.stop_maintenance();

        // Send shutdown signal to all worker threads
        for channel in self.worker_event_channels.iter() {
            let _ = channel.send(WorkerTask::Terminate);
        }

        // Take ownership of thread handles and join them
        let handles = std::mem::take(
            &mut *self
                .thread_handles
                .lock()
                .expect("thread_handles mutex poisoned"),
        );
        for handle in handles {
            if let Err(e) = handle.join() {
                tracing::error!("Worker thread panicked during shutdown: {:?}", e);
            }
        }
    }

    async fn dump_events(&self) -> Result<Vec<RouterEvent>, KvRouterError> {
        // Send DumpEvents to every worker as a FIFO barrier: each worker must
        // finish processing all previously queued Events before it handles
        // DumpEvents, so by the time all workers respond we know the shared
        // tree (if any) reflects every event that was enqueued before this call.
        let mut receivers = Vec::new();

        for (channel, exited) in self.worker_event_channels.iter().zip(&self.thread_exited) {
            let (resp_tx, resp_rx) = oneshot::channel::<anyhow::Result<Vec<RouterEvent>>>();
            let dump_req = WorkerTask::DumpEvents(resp_tx);

            channel
                .send(dump_req)
                .map_err(|_| KvRouterError::IndexerOffline)?;
            receivers.push((resp_rx, exited));
        }

        let mut all_events = Vec::new();
        let mut event_id_counter = 0u64;

        for (resp_rx, exited) in receivers {
            let mut events = await_lane_reply(resp_rx, exited)
                .await?
                .map_err(|_| KvRouterError::IndexerOffline)?;
            for event in &mut events {
                event.event.event_id = event_id_counter;
                event_id_counter += 1;
            }
            all_events.extend(events);
        }

        // Shared-state backends keep their tree in concurrent structures
        // readable from any thread. Now that the barrier above guarantees
        // all queued writes have landed, dump directly.
        if let Some(events) = self.backend.dump_events() {
            return Ok(events);
        }

        // Per-thread-state backends returned their events through the DumpEvents
        // responses collected above.
        Ok(all_events)
    }

    async fn process_routing_decision_for_request(
        &self,
        tokens_with_hashes: &mut TokensWithHashes,
        worker: WorkerWithDpRank,
    ) -> Result<(), KvRouterError> {
        tokens_with_hashes.get_or_compute_seq_hashes();
        let local_hashes = tokens_with_hashes
            .block_hashes()
            .expect("block hashes missing after computing sequence hashes");
        let sequence_hashes = tokens_with_hashes
            .seq_hashes()
            .expect("sequence hashes missing after computing sequence hashes");
        self.record_routing_decision_hashes(worker, local_hashes, sequence_hashes)
            .await
    }

    async fn flush(&self) -> usize {
        let curr_size: usize = self.worker_event_channels.iter().map(|ch| ch.len()).sum();
        self.flush().await;

        if let Some(prune_manager) = &self.prune_manager {
            let entries = prune_manager.drain_due_and_pending(tokio::time::Instant::now());
            Self::enqueue_prune_removes(
                &self.worker_event_channels,
                &self.worker_assignments,
                &self.worker_assignment_count,
                self.num_workers,
                &self.synthetic_event_id,
                entries,
            );
            self.flush().await;

            let entries = prune_manager.drain_pending_removes();
            let has_entries = !entries.is_empty();
            Self::enqueue_prune_removes(
                &self.worker_event_channels,
                &self.worker_assignments,
                &self.worker_assignment_count,
                self.num_workers,
                &self.synthetic_event_id,
                entries,
            );
            if has_entries {
                self.flush().await;
            }
        }
        curr_size
    }

    fn timing_report(&self) -> String {
        self.backend.timing_report()
    }

    async fn shard_sizes(&self) -> Vec<ShardSizeSnapshot> {
        let stats = self.worker_lookup_stats().await;
        vec![ShardSizeSnapshot {
            shard_idx: 0,
            worker_count: stats.worker_count(),
            block_count: stats.block_count(),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ConcurrentRadixTreeCompressed,
        testing::{
            assert_no_scores, assert_score, make_store_event, make_store_event_with_dp_rank,
        },
    };

    fn assigned_thread(
        indexer: &ThreadPoolIndexer<ConcurrentRadixTreeCompressed>,
        worker: WorkerWithDpRank,
    ) -> Option<usize> {
        indexer.worker_assignments.get(&worker).map(|entry| *entry)
    }

    #[derive(Clone, Copy)]
    enum ColdRemoval {
        Worker,
        DpRank,
    }

    async fn assert_cold_removal_assignment(removal: ColdRemoval) {
        let indexer = ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 2, 16);
        indexer.apply_event(make_store_event(1, &[1])).await;
        let first = WorkerWithDpRank::new(1, 0);
        let removed = WorkerWithDpRank::new(2, 0);
        assert_eq!(assigned_thread(&indexer, first), Some(0));

        match removal {
            ColdRemoval::Worker => indexer.remove_worker(2).await,
            ColdRemoval::DpRank => indexer.remove_worker_dp_rank(2, 0).await,
        }

        let expected_before_store = match removal {
            ColdRemoval::Worker => None,
            ColdRemoval::DpRank => Some(1),
        };
        assert_eq!(assigned_thread(&indexer, removed), expected_before_store);
        indexer.apply_event(make_store_event(2, &[2])).await;
        indexer.flush().await;
        assert_eq!(assigned_thread(&indexer, removed), Some(1));
        assert_score(&indexer, &[2], removed, 1).await;
    }

    #[tokio::test]
    async fn cold_worker_remove_does_not_reserve_rank_queue() {
        assert_cold_removal_assignment(ColdRemoval::Worker).await;
    }

    #[tokio::test]
    async fn cold_rank_remove_reserves_sticky_queue() {
        assert_cold_removal_assignment(ColdRemoval::DpRank).await;
    }

    #[tokio::test]
    async fn sibling_ranks_use_independent_sticky_queues() {
        let indexer = ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 2, 16);
        let rank0 = WorkerWithDpRank::new(7, 0);
        let rank1 = WorkerWithDpRank::new(7, 1);

        indexer
            .apply_event(make_store_event_with_dp_rank(7, &[10], 0))
            .await;
        indexer
            .apply_event(make_store_event_with_dp_rank(7, &[20], 1))
            .await;

        assert_eq!(assigned_thread(&indexer, rank0), Some(0));
        assert_eq!(assigned_thread(&indexer, rank1), Some(1));
        indexer.flush().await;
        assert_score(&indexer, &[10], rank0, 1).await;
        assert_score(&indexer, &[20], rank1, 1).await;
    }

    /// Runs `inner` on a thread of its own and forwards it the lane's tasks, holding each
    /// `RemoveWorkerDpRank` until the gate's sender drops.
    struct HoldableLane<T> {
        inner: Arc<T>,
        gate: flume::Receiver<()>,
    }

    impl<T: SyncIndexer> SyncIndexer for HoldableLane<T> {
        fn worker(
            &self,
            tasks: flume::Receiver<WorkerTask>,
            metrics: Option<Arc<KvIndexerMetrics>>,
        ) -> anyhow::Result<()> {
            let (forward, inner_tasks) = flume::unbounded();
            let inner = self.inner.clone();
            let handle = std::thread::spawn(move || inner.worker(inner_tasks, metrics));
            while let Ok(task) = tasks.recv() {
                if matches!(task, WorkerTask::RemoveWorkerDpRank { .. }) {
                    let _ = self.gate.recv();
                }
                let terminate = matches!(task, WorkerTask::Terminate);
                if forward.send(task).is_err() || terminate {
                    break;
                }
            }
            drop(forward);
            handle.join().expect("inner lane panicked")
        }

        fn find_matches(&self, sequence: &[LocalBlockHash], early_exit: bool) -> OverlapScores {
            self.inner.find_matches(sequence, early_exit)
        }
    }

    fn poll_once<F: Future>(future: std::pin::Pin<&mut F>) -> std::task::Poll<F::Output> {
        future.poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
    }

    #[tokio::test]
    async fn rank_removal_returns_after_its_lane_applies_it() {
        let (release, gate) = flume::bounded::<()>(0);
        let indexer = ThreadPoolIndexer::new(
            HoldableLane {
                inner: Arc::new(ConcurrentRadixTreeCompressed::new()),
                gate,
            },
            1,
            16,
        );
        // Moved below `indexer` so a failed assertion drops it first: the indexer's drop
        // joins the lane, which would otherwise wait on the gate forever.
        let release = release;
        let rank = WorkerWithDpRank::new(7, 0);
        indexer
            .apply_event(make_store_event_with_dp_rank(7, &[10], 0))
            .await;
        indexer.flush().await;
        assert_score(&indexer, &[10], rank, 1).await;

        let removal = indexer.remove_worker_dp_rank(7, 0);
        tokio::pin!(removal);
        assert!(
            poll_once(removal.as_mut()).is_pending(),
            "rank removal returned before its lane applied it"
        );

        drop(release);
        tokio::time::timeout(std::time::Duration::from_secs(5), removal)
            .await
            .expect("rank removal did not finish");
        assert_no_scores(&indexer, &[10]).await;
    }

    /// Holds each worker thread until the gate's sender drops, so a test can queue tasks behind
    /// `Terminate`.
    struct GatedBackend(flume::Receiver<()>);

    impl SyncIndexer for GatedBackend {
        fn worker(
            &self,
            tasks: flume::Receiver<WorkerTask>,
            _metrics: Option<Arc<KvIndexerMetrics>>,
        ) -> anyhow::Result<()> {
            let _ = self.0.recv();
            while let Ok(task) = tasks.recv() {
                if let WorkerTask::Terminate = task {
                    break;
                }
            }
            Ok(())
        }

        fn find_matches(&self, _sequence: &[LocalBlockHash], _early_exit: bool) -> OverlapScores {
            OverlapScores::default()
        }
    }

    #[tokio::test]
    async fn stats_read_skips_a_thread_that_exits_with_it_queued() {
        let (open_gate, gate) = flume::bounded::<()>(1);
        let indexer = ThreadPoolIndexer::new(GatedBackend(gate), 1, 16);
        indexer.worker_event_channels[0]
            .send(WorkerTask::Terminate)
            .unwrap();
        // The request queues behind Terminate before the gate opens, so it is never answered.
        let (read, ()) = tokio::join!(
            tokio::time::timeout(
                std::time::Duration::from_secs(5),
                indexer.worker_lookup_stats()
            ),
            async {
                tokio::task::yield_now().await;
                drop(open_gate);
            },
        );
        assert_eq!(read.expect("stats read hung").worker_count(), 0);
    }

    #[derive(Clone, Copy, Debug)]
    enum AckedWait {
        ApplyEvent,
        Flush,
        FlushWorkerLane,
        RemoveWorker,
        DumpEvents,
        TtlRoutingDecision,
        LruStats,
        LruRelease,
    }

    /// Queues one acknowledged wait behind `Terminate` on a single gated lane, then opens the
    /// gate so the lane exits without answering or dropping it.
    async fn acknowledged_wait_after_lane_exit(wait: AckedWait) -> Result<(), KvRouterError> {
        let (open_gate, gate) = flume::bounded::<()>(1);
        let fallback_ttl = PruneConfig {
            ttl: std::time::Duration::from_secs(120),
        };
        let retention = match wait {
            AckedWait::TtlRoutingDecision => Some(ApproximateRetentionConfig::Ttl(fallback_ttl)),
            AckedWait::LruStats | AckedWait::LruRelease => {
                Some(ApproximateRetentionConfig::Lru { fallback_ttl })
            }
            _ => None,
        };
        let indexer = ThreadPoolIndexer::new_with_metrics_and_approximate_retention(
            GatedBackend(gate),
            1,
            16,
            None,
            retention,
        );
        indexer.worker_event_channels[0]
            .send(WorkerTask::Terminate)
            .unwrap();
        let worker = WorkerWithDpRank::new(1, 0);
        // Created before the wait so its drop-time release does not race the assertion.
        let lease = indexer.begin_approximate_lru_request(worker, 1, AttemptId::for_testing(1));
        let wait = async {
            match wait {
                AckedWait::ApplyEvent => {
                    indexer
                        .apply_event_and_wait(make_store_event(1, &[1]))
                        .await
                }
                AckedWait::Flush => indexer.flush_and_wait().await,
                AckedWait::FlushWorkerLane => indexer.flush_worker_lane_and_wait(worker).await,
                AckedWait::RemoveWorker => indexer.remove_worker_across_lanes_and_wait(1).await,
                AckedWait::DumpEvents => indexer.dump_events().await.map(drop),
                AckedWait::TtlRoutingDecision => {
                    indexer
                        .record_ttl_fallback_hashes(worker, &[LocalBlockHash(1)], &[1])
                        .await
                }
                AckedWait::LruStats => indexer.approximate_lru_stats().await.map(drop),
                AckedWait::LruRelease => {
                    let ack = lease
                        .as_ref()
                        .expect("LRU retention is enabled")
                        .begin_finish()?
                        .expect("lease is not yet released");
                    ack.wait().await
                }
            }
        };
        let (result, ()) = tokio::join!(
            tokio::time::timeout(std::time::Duration::from_secs(5), wait),
            async {
                tokio::task::yield_now().await;
                drop(open_gate);
            },
        );
        result.expect("acknowledged wait hung after its lane exited")
    }

    #[rstest::rstest]
    #[case::apply_event(AckedWait::ApplyEvent)]
    #[case::flush(AckedWait::Flush)]
    #[case::flush_worker_lane(AckedWait::FlushWorkerLane)]
    #[case::remove_worker(AckedWait::RemoveWorker)]
    #[case::dump_events(AckedWait::DumpEvents)]
    #[case::ttl_routing_decision(AckedWait::TtlRoutingDecision)]
    #[case::lru_stats(AckedWait::LruStats)]
    #[case::lru_release(AckedWait::LruRelease)]
    #[tokio::test]
    async fn acknowledged_wait_fails_when_its_lane_exits_with_it_queued(#[case] wait: AckedWait) {
        let result = acknowledged_wait_after_lane_exit(wait).await;
        assert!(
            matches!(result, Err(KvRouterError::IndexerOffline)),
            "{wait:?} returned {result:?}"
        );
    }

    #[tokio::test]
    async fn whole_worker_remove_barriers_every_rank_lane_before_returning() {
        let indexer = ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 2, 16);
        let rank1 = WorkerWithDpRank::new(7, 1);

        indexer
            .apply_event(make_store_event_with_dp_rank(7, &[10], 0))
            .await;
        indexer
            .apply_event(make_store_event_with_dp_rank(7, &[20], 1))
            .await;
        indexer.remove_worker(7).await;

        assert_no_scores(&indexer, &[10]).await;
        assert_no_scores(&indexer, &[20]).await;

        indexer
            .apply_event(make_store_event_with_dp_rank(7, &[30], 1))
            .await;
        indexer.flush().await;
        assert_score(&indexer, &[30], rank1, 1).await;
    }

    #[cfg(feature = "bench")]
    #[tokio::test]
    async fn observed_events_use_fixed_worker_buffers_and_fifo_seals() {
        let indexer = ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 2, 16);
        let epoch = std::time::Instant::now();
        let mut observation = indexer
            .begin_observation(ThreadPoolObservationPlan {
                epoch,
                expected_events_by_worker: vec![(1, 1), (2, 1)],
            })
            .await
            .unwrap();

        let first = observation
            .enqueue_observed_owned(make_store_event(1, &[11]), 10)
            .unwrap();
        let second = observation
            .enqueue_observed_owned(make_store_event(2, &[22]), 20)
            .unwrap();
        assert_ne!(first.event_worker, second.event_worker);

        let sealed = observation.close_observed_producers().seal().await.unwrap();
        assert!(sealed.latest_seal_ns() >= first.accepted_ns);
        let snapshot = sealed.harvest().await.unwrap();
        assert_eq!(snapshot.buffers.len(), 2);
        assert!(snapshot.buffers.iter().all(|buffer| !buffer.overflowed()));
        let mut ids = snapshot
            .buffers
            .iter()
            .flat_map(|buffer| buffer.records().iter())
            .map(|record| record.correlation_id)
            .collect::<Vec<_>>();
        ids.sort_unstable();
        assert_eq!(ids, [10, 20]);
    }
}
