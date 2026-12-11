// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use anyhow::{Result, bail};
use dashmap::DashMap;
use dashmap::mapref::entry::Entry;
use dashmap::mapref::one::Ref;
use parking_lot::Mutex;
use serde::Serialize;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use dynamo_kv_events::residency::ResidencyOwner;
use dynamo_kv_indexer::KvIndexerMetrics;
use dynamo_router_protocol::identity::RoutingPartitionId;
use dynamo_router_protocol::worker::WorkerId;
use dynamo_router_protocol::worker::WorkerWithDpRank;

use super::backend::Indexer;
#[cfg(test)]
use super::listener::BatchGate;
use super::listener::{ListenerIngestState, spawn_zmq_listener};
use super::snapshot::ListenerSnapshot as RecoveredListenerSnapshot;

pub use dynamo_kv_indexer::{IndexClaimError, IndexRegistry, IndexerEntry, LifecycleGuard};

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ListenerStatus {
    Pending,
    Buffering,
    CatchingUp,
    Active,
    Paused,
    Failed,
}

impl ListenerStatus {
    pub const ALL: [Self; 6] = [
        Self::Pending,
        Self::Buffering,
        Self::CatchingUp,
        Self::Active,
        Self::Paused,
        Self::Failed,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Buffering => "buffering",
            Self::CatchingUp => "catching_up",
            Self::Active => "active",
            Self::Paused => "paused",
            Self::Failed => "failed",
        }
    }

    pub fn metric_index(self) -> usize {
        match self {
            Self::Pending => 0,
            Self::Buffering => 1,
            Self::CatchingUp => 2,
            Self::Active => 3,
            Self::Paused => 4,
            Self::Failed => 5,
        }
    }

    pub fn aggregate(statuses: impl IntoIterator<Item = Self>) -> Self {
        let mut saw_pending = false;
        let mut saw_buffering = false;
        let mut saw_catching_up = false;
        let mut saw_active = false;

        for status in statuses {
            match status {
                Self::Failed => return Self::Failed,
                Self::Pending => saw_pending = true,
                Self::Buffering => saw_buffering = true,
                Self::CatchingUp => saw_catching_up = true,
                Self::Active => saw_active = true,
                Self::Paused => {}
            }
        }

        if saw_pending {
            Self::Pending
        } else if saw_buffering {
            Self::Buffering
        } else if saw_catching_up {
            Self::CatchingUp
        } else if saw_active {
            Self::Active
        } else {
            Self::Paused
        }
    }
}

impl fmt::Display for ListenerStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WorkerSource {
    Zmq,
}

#[derive(Debug, Clone, Serialize)]
pub struct ListenerInfo {
    endpoint: String,
    engine_owned_mm_identity: bool,
    mm_request_cache_scope: bool,
    idempotent_stores: bool,
    status: ListenerStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkerInfo {
    instance_id: WorkerId,
    source: WorkerSource,
    status: ListenerStatus,
    model_name: String,
    routing_group: String,
    block_size: u32,
    endpoints: HashMap<u32, String>,
    listeners: HashMap<u32, ListenerInfo>,
}

#[derive(Debug, thiserror::Error)]
pub enum ListenerControlError {
    #[error("instance {instance_id} not found")]
    WorkerNotFound { instance_id: WorkerId },

    #[error("instance {instance_id} dp_rank {dp_rank} not found")]
    ListenerNotFound { instance_id: WorkerId, dp_rank: u32 },

    #[error("instance {instance_id} dp_rank {dp_rank} cannot be paused from status {status}")]
    InvalidPauseState {
        instance_id: WorkerId,
        dp_rank: u32,
        status: ListenerStatus,
    },

    #[error("instance {instance_id} dp_rank {dp_rank} cannot be resumed from status {status}")]
    InvalidResumeState {
        instance_id: WorkerId,
        dp_rank: u32,
        status: ListenerStatus,
    },
}

struct ListenerRuntime {
    status: ListenerStatus,
    last_error: Option<String>,
    cancel_token: Option<CancellationToken>,
    generation: u64,
    /// The newest attempt's task. Each attempt waits for the one before it, so joining
    /// this joins them all. Kept while paused or failed: a cancelled task may not have
    /// exited yet.
    task: Option<JoinHandle<()>>,
}

pub struct ListenerRecord {
    pub(super) endpoint: String,
    replay_endpoint: Option<String>,
    pub(super) engine_owned_mm_identity: bool,
    pub(super) mm_request_cache_scope: bool,
    pub(super) checkpoint_block_ids: AtomicBool,
    pub(super) idempotent_stores: bool,
    pub(super) block_size: u32,
    indexer: Indexer,
    pub(super) watermark: Arc<AtomicU64>,
    snapshot_bootstrap_first_batch: Arc<std::sync::atomic::AtomicBool>,
    pub(super) ingest: Arc<tokio::sync::Mutex<ListenerIngestState>>,
    runtime: Mutex<ListenerRuntime>,
    /// Cancelled by deregistration, which drops every attempt at its next await point.
    /// Pausing cancels only the attempt's own token, which lets a batch finish. Read and
    /// cancelled under `runtime`, so a resume never starts after the retirement.
    retired: CancellationToken,
    /// Test hook: handed to the first listener attempt that reaches its receive loop.
    #[cfg(test)]
    batch_gate: Mutex<Option<BatchGate>>,
}

struct ListenerSnapshotEntry {
    partition: RoutingPartitionId,
    worker: WorkerWithDpRank,
    generation: u64,
    record: Arc<ListenerRecord>,
}

pub(super) struct ListenerSnapshot {
    entries: Vec<ListenerSnapshotEntry>,
}

impl ListenerSnapshot {
    pub(super) fn mark_snapshot_bootstrapped(
        self,
        covered: impl Fn(&RoutingPartitionId, WorkerWithDpRank) -> bool,
    ) {
        for entry in self.entries {
            if covered(&entry.partition, entry.worker) {
                entry.record.mark_snapshot_bootstrapped(entry.generation);
            }
        }
    }
}

impl ListenerRecord {
    #[expect(clippy::too_many_arguments)]
    fn new(
        endpoint: String,
        replay_endpoint: Option<String>,
        engine_owned_mm_identity: bool,
        mm_request_cache_scope: bool,
        idempotent_stores: bool,
        block_size: u32,
        indexer: Indexer,
        watermark: Arc<AtomicU64>,
    ) -> Self {
        Self {
            endpoint,
            replay_endpoint,
            engine_owned_mm_identity,
            mm_request_cache_scope,
            checkpoint_block_ids: AtomicBool::new(mm_request_cache_scope),
            idempotent_stores,
            block_size,
            indexer,
            watermark,
            snapshot_bootstrap_first_batch: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            ingest: Arc::new(tokio::sync::Mutex::new(ListenerIngestState::new(
                block_size,
                engine_owned_mm_identity,
                mm_request_cache_scope,
            ))),
            runtime: Mutex::new(ListenerRuntime {
                status: ListenerStatus::Pending,
                last_error: None,
                cancel_token: None,
                generation: 0,
                task: None,
            }),
            retired: CancellationToken::new(),
            #[cfg(test)]
            batch_gate: Mutex::new(None),
        }
    }

    #[cfg(test)]
    pub(super) fn take_batch_gate(&self) -> Option<BatchGate> {
        self.batch_gate.lock().take()
    }

    pub(super) fn endpoint(&self) -> &str {
        &self.endpoint
    }

    pub(super) fn replay_endpoint(&self) -> Option<&str> {
        self.replay_endpoint.as_deref()
    }

    pub(super) fn idempotent_stores(&self) -> bool {
        self.idempotent_stores
    }

    pub(super) fn ingest(&self) -> Arc<tokio::sync::Mutex<ListenerIngestState>> {
        self.ingest.clone()
    }

    pub(super) fn indexer(&self) -> Indexer {
        self.indexer.clone()
    }

    pub(super) fn watermark(&self) -> Arc<AtomicU64> {
        self.watermark.clone()
    }

    pub(super) fn snapshot_bootstrap_first_batch(&self) -> Arc<std::sync::atomic::AtomicBool> {
        self.snapshot_bootstrap_first_batch.clone()
    }

    pub(super) fn retired(&self) -> &CancellationToken {
        &self.retired
    }

    /// Start every listener through here, with the runtime lock held: a listener whose
    /// handle is not yet in the record cannot be joined by a deregistration.
    fn spawn_attempt_locked(
        self: &Arc<Self>,
        runtime: &mut ListenerRuntime,
        worker_id: WorkerId,
        dp_rank: u32,
        root_cancel_token: &CancellationToken,
        ready: watch::Receiver<bool>,
    ) {
        runtime.generation += 1;
        let cancel_token = root_cancel_token.child_token();
        runtime.status = ListenerStatus::Pending;
        runtime.last_error = None;
        runtime.cancel_token = Some(cancel_token.clone());
        self.snapshot_bootstrap_first_batch
            .store(false, std::sync::atomic::Ordering::Release);
        let previous = runtime.task.take();
        runtime.task = Some(spawn_zmq_listener(
            worker_id,
            dp_rank,
            self.clone(),
            ready,
            runtime.generation,
            cancel_token.child_token(),
            previous,
        ));
    }

    pub(super) fn start(
        self: &Arc<Self>,
        worker_id: WorkerId,
        dp_rank: u32,
        root_cancel_token: &CancellationToken,
        ready: watch::Receiver<bool>,
    ) {
        let mut runtime = self.runtime.lock();
        self.spawn_attempt_locked(&mut runtime, worker_id, dp_rank, root_cancel_token, ready);
    }

    /// Stops the attempt once its current batch is applied, so the watermark covers what
    /// it indexed.
    pub(super) fn pause(
        &self,
        instance_id: WorkerId,
        dp_rank: u32,
    ) -> std::result::Result<(), ListenerControlError> {
        let mut runtime = self.runtime.lock();
        if self.retired.is_cancelled() {
            return Err(ListenerControlError::ListenerNotFound {
                instance_id,
                dp_rank,
            });
        }
        match runtime.status {
            ListenerStatus::Pending
            | ListenerStatus::Buffering
            | ListenerStatus::CatchingUp
            | ListenerStatus::Active => {
                let cancel_token =
                    runtime
                        .cancel_token
                        .take()
                        .ok_or(ListenerControlError::InvalidPauseState {
                            instance_id,
                            dp_rank,
                            status: runtime.status,
                        })?;
                cancel_token.cancel();
                runtime.status = ListenerStatus::Paused;
                runtime.last_error = None;
                Ok(())
            }
            status => Err(ListenerControlError::InvalidPauseState {
                instance_id,
                dp_rank,
                status,
            }),
        }
    }

    pub(super) fn resume(
        self: &Arc<Self>,
        instance_id: WorkerId,
        dp_rank: u32,
        root_cancel_token: &CancellationToken,
        ready: watch::Receiver<bool>,
    ) -> std::result::Result<(), ListenerControlError> {
        let mut runtime = self.runtime.lock();
        if self.retired.is_cancelled() {
            // The caller cloned this record out of the map before it was deregistered.
            return Err(ListenerControlError::ListenerNotFound {
                instance_id,
                dp_rank,
            });
        }
        match runtime.status {
            ListenerStatus::Paused | ListenerStatus::Failed => {
                self.spawn_attempt_locked(
                    &mut runtime,
                    instance_id,
                    dp_rank,
                    root_cancel_token,
                    ready,
                );
                Ok(())
            }
            status => Err(ListenerControlError::InvalidResumeState {
                instance_id,
                dp_rank,
                status,
            }),
        }
    }

    pub(super) fn is_current_attempt(&self, generation: u64) -> bool {
        let runtime = self.runtime.lock();
        runtime.generation == generation && runtime.cancel_token.is_some()
    }

    pub(super) fn try_mark_active(&self, generation: u64) -> bool {
        let mut runtime = self.runtime.lock();
        if runtime.generation != generation || runtime.cancel_token.is_none() {
            return false;
        }
        runtime.status = ListenerStatus::Active;
        runtime.last_error = None;
        true
    }

    pub(super) fn try_mark_buffering(&self, generation: u64) -> bool {
        let mut runtime = self.runtime.lock();
        if runtime.generation != generation || runtime.cancel_token.is_none() {
            return false;
        }
        runtime.status = ListenerStatus::Buffering;
        runtime.last_error = None;
        true
    }

    pub(super) fn try_mark_catching_up(&self, generation: u64) -> bool {
        let mut runtime = self.runtime.lock();
        if runtime.generation != generation || runtime.cancel_token.is_none() {
            return false;
        }
        runtime.status = ListenerStatus::CatchingUp;
        runtime.last_error = None;
        true
    }

    pub(super) fn mark_snapshot_bootstrapped(&self, generation: u64) -> bool {
        let runtime = self.runtime.lock();
        if runtime.generation != generation || runtime.cancel_token.is_none() {
            return false;
        }
        self.snapshot_bootstrap_first_batch
            .store(true, std::sync::atomic::Ordering::Release);
        true
    }

    pub(super) fn try_mark_failed(&self, generation: u64, error: impl Into<String>) {
        let mut runtime = self.runtime.lock();
        if runtime.generation != generation || runtime.cancel_token.is_none() {
            return;
        }
        runtime.status = ListenerStatus::Failed;
        runtime.last_error = Some(error.into());
        runtime.cancel_token = None;
    }

    /// Stops this record for good and returns its task for the caller to join. A retired
    /// record cannot be paused or resumed, and `try_mark_*` refuse once the token is gone.
    fn retire(&self) -> Option<JoinHandle<()>> {
        let mut runtime = self.runtime.lock();
        self.retired.cancel();
        if let Some(cancel_token) = runtime.cancel_token.take() {
            cancel_token.cancel();
        }
        runtime.task.take()
    }

    fn snapshot(&self) -> ListenerInfo {
        let runtime = self.runtime.lock();
        ListenerInfo {
            endpoint: self.endpoint.clone(),
            engine_owned_mm_identity: self.engine_owned_mm_identity,
            mm_request_cache_scope: self.mm_request_cache_scope,
            idempotent_stores: self.idempotent_stores,
            status: runtime.status,
            last_error: runtime.last_error.clone(),
        }
    }

    fn status(&self) -> ListenerStatus {
        self.runtime.lock().status
    }
}

pub struct WorkerEntry {
    pub(super) key: RoutingPartitionId,
    pub(super) listeners: HashMap<u32, Arc<ListenerRecord>>,
}

#[derive(Default)]
struct WorkerGate {
    lock: Arc<tokio::sync::Mutex<()>>,
    retiring_partition: Mutex<Option<RoutingPartitionId>>,
}

type WorkerOperations = DashMap<WorkerId, Arc<WorkerGate>>;

/// Keep same-worker registration behind queued removals without blocking other
/// workers. The map entry lives only while operations hold or await its gate.
struct WorkerOperation {
    operations: Arc<WorkerOperations>,
    worker_id: WorkerId,
    gate: Arc<WorkerGate>,
    guard: Option<tokio::sync::OwnedMutexGuard<()>>,
}

impl Drop for WorkerOperation {
    fn drop(&mut self) {
        if self.guard.is_some() {
            self.gate.retiring_partition.lock().take();
        }
        drop(self.guard.take());
        self.operations.remove_if(&self.worker_id, |_, gate| {
            Arc::ptr_eq(gate, &self.gate) && Arc::strong_count(gate) == 2
        });
    }
}

/// A retired listener's task, by dp_rank.
type ListenerTask = (u32, JoinHandle<()>);

enum Removal {
    Worker,
    DpRank(u32),
}

/// Wait for retired listeners to finish, then remove the blocks they published.
/// The task owns the worker's lock through removal, even if the caller disconnects.
/// A replacement can start publishing after the old residency and aliases are cleared.
async fn join_then_remove(
    worker_lock: WorkerOperation,
    worker_id: WorkerId,
    tasks: Vec<ListenerTask>,
    indexer: Option<Indexer>,
    removal: Removal,
) {
    let task = tokio::spawn(async move {
        let _worker_lock = worker_lock;
        for (dp_rank, task) in tasks {
            if let Err(error) = task.await {
                tracing::error!(worker_id, dp_rank, %error, "ZMQ listener task ended abnormally");
            }
        }
        let Some(indexer) = indexer else {
            return;
        };
        let result = match removal {
            Removal::Worker => indexer.remove_worker_and_wait(worker_id).await,
            Removal::DpRank(dp_rank) => {
                indexer
                    .remove_worker_dp_rank_and_wait(worker_id, dp_rank)
                    .await
            }
        };
        if let Err(error) = result {
            tracing::error!(worker_id, %error, "Failed to retire KV source");
        }
    });
    if let Err(error) = task.await {
        tracing::error!(worker_id, %error, "Worker removal task ended abnormally");
    }
}

pub struct WorkerRegistry {
    pub(super) workers: DashMap<WorkerId, WorkerEntry>,
    worker_operations: Arc<WorkerOperations>,
    watermarks: DashMap<(WorkerId, u32), Arc<AtomicU64>>,
    peers: DashMap<String, ()>,
    root_cancel_token: CancellationToken,
    /// The per-partition indexers these listeners feed; shared with whoever reads them.
    pub(super) index: Arc<IndexRegistry>,
    pub(super) recovered:
        Mutex<HashMap<(RoutingPartitionId, WorkerWithDpRank), Arc<RecoveredListenerSnapshot>>>,
    // Sources recovered without a listener checkpoint, and whether their dump used routing IDs.
    pub(super) legacy_recovered: Mutex<HashMap<(RoutingPartitionId, ResidencyOwner), bool>>,
}

impl WorkerRegistry {
    pub fn new(num_threads: usize) -> Self {
        Self::new_with_cancel_token(num_threads, CancellationToken::new())
    }

    pub fn new_with_cancel_token(num_threads: usize, root_cancel_token: CancellationToken) -> Self {
        Self::new_inner(
            num_threads,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            root_cancel_token,
        )
    }

    #[cfg(all(feature = "metrics", feature = "http"))]
    pub(super) fn new_with_indexer_metrics_and_cancel_token(
        num_threads: usize,
        indexer_metrics: Arc<KvIndexerMetrics>,
        root_cancel_token: CancellationToken,
    ) -> Self {
        Self::new_inner(num_threads, indexer_metrics, root_cancel_token)
    }

    fn new_inner(
        num_threads: usize,
        indexer_metrics: Arc<KvIndexerMetrics>,
        root_cancel_token: CancellationToken,
    ) -> Self {
        Self::with_index(
            Arc::new(IndexRegistry::new(num_threads, indexer_metrics)),
            root_cancel_token,
        )
    }

    /// Listeners over an index registry someone else owns too (the selection core's).
    pub fn with_index(index: Arc<IndexRegistry>, root_cancel_token: CancellationToken) -> Self {
        Self {
            workers: DashMap::new(),
            worker_operations: Arc::new(DashMap::new()),
            watermarks: DashMap::new(),
            peers: DashMap::new(),
            root_cancel_token,
            index,
            recovered: Mutex::new(HashMap::new()),
            legacy_recovered: Mutex::new(HashMap::new()),
        }
    }

    pub fn index(&self) -> &Arc<IndexRegistry> {
        &self.index
    }

    async fn lock_worker_operation(&self, worker_id: WorkerId) -> WorkerOperation {
        let gate = self.worker_operations.entry(worker_id).or_default().clone();
        // Construct before awaiting so cancellation also cleans up the map.
        let mut operation = WorkerOperation {
            operations: self.worker_operations.clone(),
            worker_id,
            gate,
            guard: None,
        };
        operation.guard = Some(operation.gate.lock.clone().lock_owned().await);
        operation
    }

    #[cfg(feature = "peer-recovery")]
    pub(super) fn has_worker_operations(&self) -> bool {
        !self.worker_operations.is_empty()
    }

    /// Native listeners that have not admitted a batch can adopt canonical IDs
    /// together. Lock them between batches so the first native store cannot race the switch.
    pub(super) async fn prepare_scoped_partition(
        &self,
        key: &RoutingPartitionId,
        indexer: &Indexer,
        incoming: WorkerWithDpRank,
    ) -> Result<()> {
        let already_native = || {
            anyhow::anyhow!(
                "cannot enable scoped SGLang block IDs for model={} routing_group={} while native sources share the index. Drain them or use a separate routing_group",
                key.model_name,
                key.routing_group
            )
        };
        // Deregistration unpublishes its listener before joining it. Its last
        // native batch can still reach this index until retirement is acknowledged.
        if self
            .worker_operations
            .iter()
            .any(|gate| gate.retiring_partition.lock().as_ref() == Some(key))
        {
            return Err(already_native());
        }
        let mut recovered_native: Vec<_> = self
            .legacy_recovered
            .lock()
            .iter()
            .filter(|((partition, _), translated)| partition == key && !**translated)
            // Independent cache owners have no raw listener to retire.
            .map(|((_, owner), _)| owner.as_worker().ok_or_else(already_native))
            .collect::<Result<_>>()?;
        if recovered_native.iter().any(|worker| {
            self.workers.get(&worker.worker_id).is_some_and(|entry| {
                &entry.key == key && entry.listeners.contains_key(&worker.dp_rank)
            })
        }) {
            return Err(already_native());
        }
        let mut native = Vec::new();
        for entry in self.workers.iter().filter(|entry| &entry.key == key) {
            for record in entry.listeners.values() {
                if !record.checkpoint_block_ids.load(Ordering::Acquire) {
                    native.push(record.clone());
                }
            }
        }
        let mut guards = Vec::with_capacity(native.len());
        for record in &native {
            let guard = record.ingest.clone().lock_owned().await;
            if record.watermark.load(Ordering::Acquire) != u64::MAX {
                return Err(already_native());
            }
            guards.push(guard);
        }
        // A fresh scoped listener also retires any incarnation left by a cancelled removal.
        if !recovered_native.contains(&incoming) {
            recovered_native.push(incoming);
        }
        // Registration holds lifecycle. Keep each marker until every tier
        // acknowledges its removal before admitting canonical stores.
        for worker in recovered_native {
            indexer
                .remove_worker_dp_rank_and_wait(worker.worker_id, worker.dp_rank)
                .await?;
            self.legacy_recovered
                .lock()
                .remove(&(key.clone(), ResidencyOwner::Worker(worker)));
        }
        if !indexer.enable_routing_block_ids_after_retirement() {
            return Err(already_native());
        }
        for (record, mut guard) in native.iter().zip(guards) {
            guard.normalizer.translate_native_block_ids();
            record.checkpoint_block_ids.store(true, Ordering::Release);
        }
        Ok(())
    }

    pub fn start_listeners(&self) {
        self.index.signal_ready();
    }

    pub fn signal_ready(&self) {
        self.start_listeners();
    }

    pub fn listeners_started(&self) -> bool {
        *self.ready_rx().borrow()
    }

    pub(super) fn snapshot_buffering_listeners(&self) -> ListenerSnapshot {
        let mut entries = Vec::new();
        for worker_entry in self.workers.iter() {
            for (&dp_rank, record) in &worker_entry.listeners {
                let runtime = record.runtime.lock();
                if matches!(
                    runtime.status,
                    ListenerStatus::Buffering | ListenerStatus::CatchingUp | ListenerStatus::Active
                ) && runtime.cancel_token.is_some()
                {
                    entries.push(ListenerSnapshotEntry {
                        partition: worker_entry.key.clone(),
                        worker: WorkerWithDpRank::new(*worker_entry.key(), dp_rank),
                        generation: runtime.generation,
                        record: record.clone(),
                    });
                }
            }
        }
        ListenerSnapshot { entries }
    }

    pub async fn wait_for_listeners_buffering(&self) -> Result<()> {
        self.wait_for_listener_status("buffering", |status| {
            matches!(
                status,
                ListenerStatus::Buffering | ListenerStatus::CatchingUp | ListenerStatus::Active
            )
        })
        .await
    }

    pub async fn wait_for_listeners_active(&self) -> Result<()> {
        self.wait_for_listener_status("active", |status| matches!(status, ListenerStatus::Active))
            .await
    }

    async fn wait_for_listener_status<F>(&self, target: &str, ready: F) -> Result<()>
    where
        F: Fn(ListenerStatus) -> bool,
    {
        loop {
            if self.root_cancel_token.is_cancelled() {
                bail!("indexer listener startup cancelled while waiting for {target}");
            }

            let mut all_ready = true;
            for worker in self.workers.iter() {
                for (dp_rank, record) in &worker.listeners {
                    let status = record.status();
                    if status == ListenerStatus::Failed {
                        bail!(
                            "ZMQ listener for worker {} dp_rank {} failed while waiting for {target}",
                            worker.key(),
                            dp_rank
                        );
                    }
                    if !ready(status) {
                        all_ready = false;
                    }
                }
            }

            if all_ready {
                return Ok(());
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }

    pub fn ready_rx(&self) -> watch::Receiver<bool> {
        self.index.ready_rx()
    }

    pub fn register_peer(&self, url: String) {
        self.peers.entry(url).or_insert(());
    }

    pub fn deregister_peer(&self, url: &str) -> bool {
        self.peers.remove(url).is_some()
    }

    pub fn list_peers(&self) -> Vec<String> {
        self.peers.iter().map(|entry| entry.key().clone()).collect()
    }

    #[cfg(all(feature = "metrics", feature = "http"))]
    pub fn refresh_metrics(&self) {
        let models = self.index.len();
        let workers = self.workers.len();

        let mut listener_counts = [0_i64; 6];
        for entry in self.workers.iter() {
            for record in entry.value().listeners.values() {
                listener_counts[record.status().metric_index()] += 1;
            }
        }

        super::metrics::set_worker_state(models, workers, listener_counts);
    }

    #[expect(clippy::too_many_arguments)]
    pub async fn register(
        &self,
        instance_id: WorkerId,
        endpoint: String,
        dp_rank: u32,
        model_name: String,
        routing_group: String,
        block_size: u32,
        replay_endpoint: Option<String>,
        engine_owned_mm_identity: bool,
        mm_request_cache_scope: bool,
        idempotent_stores: bool,
    ) -> Result<()> {
        let _worker = self.lock_worker_operation(instance_id).await;
        let key = RoutingPartitionId::new(model_name, routing_group);
        let registration = self.index.lock_lifecycle().await;

        if let Some(entry) = self.workers.get(&instance_id) {
            if entry.key != key {
                bail!(
                    "instance {instance_id} is already registered for model={} routing_group={}",
                    entry.key.model_name,
                    entry.key.routing_group
                );
            }

            if entry.listeners.contains_key(&dp_rank) {
                bail!("instance {instance_id} dp_rank {dp_rank} already registered");
            }
        }

        let indexer = self.index.claim(&registration, &key, block_size)?;
        let record = Arc::new(ListenerRecord::new(
            endpoint,
            replay_endpoint,
            engine_owned_mm_identity,
            mm_request_cache_scope,
            idempotent_stores,
            block_size,
            indexer,
            Arc::new(AtomicU64::new(u64::MAX)),
        ));
        self.restore_listener(&key, instance_id, dp_rank, &record)
            .await?;
        self.watermarks
            .insert((instance_id, dp_rank), record.watermark());
        // Start before the record is visible in the map, so a deregistration that finds the
        // record also finds its task.
        record.start(
            instance_id,
            dp_rank,
            &self.root_cancel_token,
            self.ready_rx(),
        );

        {
            let mut entry = self
                .workers
                .entry(instance_id)
                .or_insert_with(|| WorkerEntry {
                    key: key.clone(),
                    listeners: HashMap::new(),
                });
            entry.listeners.insert(dp_rank, record);
        }

        drop(registration);
        Ok(())
    }

    pub async fn deregister(
        &self,
        instance_id: WorkerId,
        model_name: &str,
        routing_group: &str,
    ) -> Result<()> {
        let worker_lock = self.lock_worker_operation(instance_id).await;
        let lifecycle = self.index.lock_lifecycle().await;
        let key = RoutingPartitionId::new(model_name, routing_group);

        let entry = match self.workers.entry(instance_id) {
            Entry::Occupied(entry) if entry.get().key == key => entry.remove(),
            Entry::Occupied(entry) => {
                let key = &entry.get().key;
                bail!(
                    "instance {instance_id} is registered for model={} routing_group={}",
                    key.model_name,
                    key.routing_group
                );
            }
            Entry::Vacant(_) => bail!("instance {instance_id} not found"),
        };

        self.remove_worker_entry(worker_lock, lifecycle, instance_id, entry)
            .await;
        Ok(())
    }

    /// Joins the listeners of a worker just taken out of the registry, then removes it
    /// from the indexer. The maps change before the first await.
    async fn remove_worker_entry(
        &self,
        worker_lock: WorkerOperation,
        lifecycle: LifecycleGuard<'_>,
        instance_id: WorkerId,
        entry: WorkerEntry,
    ) {
        let WorkerEntry { key, listeners } = entry;
        *worker_lock.gate.retiring_partition.lock() = Some(key.clone());
        for &dp_rank in listeners.keys() {
            self.watermarks.remove(&(instance_id, dp_rank));
        }
        // The listeners' own indexer: while they are joined, the partition may be
        // released or created again.
        let indexer = listeners.values().next().map(|record| record.indexer());
        let tasks = listeners
            .into_iter()
            .filter_map(|(dp_rank, record)| record.retire().map(|task| (dp_rank, task)))
            .collect();
        self.forget_recovered_source(&key, instance_id, None);
        drop(lifecycle);
        join_then_remove(worker_lock, instance_id, tasks, indexer, Removal::Worker).await;
        self.release_indexer_if_unused(&key).await;
    }

    pub async fn deregister_dp_rank(
        &self,
        instance_id: WorkerId,
        dp_rank: u32,
        model_name: &str,
        routing_group: &str,
    ) -> Result<()> {
        let worker_lock = self.lock_worker_operation(instance_id).await;
        let lifecycle = self.index.lock_lifecycle().await;
        let key = RoutingPartitionId::new(model_name, routing_group);

        let (record, is_last_rank) = {
            let mut entry = self
                .workers
                .get_mut(&instance_id)
                .ok_or_else(|| anyhow::anyhow!("instance {instance_id} not found"))?;

            if entry.key != key {
                bail!(
                    "instance {instance_id} is registered for model={} routing_group={}",
                    entry.key.model_name,
                    entry.key.routing_group
                );
            }

            let record = entry.listeners.remove(&dp_rank).ok_or_else(|| {
                anyhow::anyhow!("instance {instance_id} dp_rank {dp_rank} not found")
            })?;
            let is_last_rank = entry.listeners.is_empty();
            (record, is_last_rank)
        };

        // Everything that changes the maps stays before the first await.
        let tasks = record
            .retire()
            .map(|task| (dp_rank, task))
            .into_iter()
            .collect();
        self.watermarks.remove(&(instance_id, dp_rank));
        let remove_whole_worker = is_last_rank
            && self
                .workers
                .remove_if(&instance_id, |_, entry| entry.listeners.is_empty())
                .is_some();

        self.forget_recovered_source(
            &key,
            instance_id,
            if remove_whole_worker {
                None
            } else {
                Some(dp_rank)
            },
        );
        *worker_lock.gate.retiring_partition.lock() = Some(key.clone());
        drop(lifecycle);

        let removal = if remove_whole_worker {
            Removal::Worker
        } else {
            Removal::DpRank(dp_rank)
        };
        join_then_remove(
            worker_lock,
            instance_id,
            tasks,
            Some(record.indexer()),
            removal,
        )
        .await;
        if remove_whole_worker {
            self.release_indexer_if_unused(&key).await;
        }

        Ok(())
    }

    pub async fn deregister_all_routing_groups(
        &self,
        instance_id: WorkerId,
        model_name: &str,
    ) -> Result<()> {
        let worker_lock = self.lock_worker_operation(instance_id).await;
        let lifecycle = self.index.lock_lifecycle().await;
        let entry = match self.workers.entry(instance_id) {
            Entry::Occupied(entry) if entry.get().key.model_name == model_name => entry.remove(),
            Entry::Occupied(entry) => {
                let key = &entry.get().key;
                bail!(
                    "instance {instance_id} is registered for model={} routing_group={}",
                    key.model_name,
                    key.routing_group
                );
            }
            Entry::Vacant(_) => bail!("instance {instance_id} not found"),
        };

        self.remove_worker_entry(worker_lock, lifecycle, instance_id, entry)
            .await;
        Ok(())
    }

    pub fn pause_listener(
        &self,
        instance_id: WorkerId,
        dp_rank: u32,
    ) -> std::result::Result<(), ListenerControlError> {
        let record = if let Some(entry) = self.workers.get(&instance_id) {
            entry.listeners.get(&dp_rank).cloned().ok_or(
                ListenerControlError::ListenerNotFound {
                    instance_id,
                    dp_rank,
                },
            )?
        } else {
            return Err(ListenerControlError::WorkerNotFound { instance_id });
        };

        record.pause(instance_id, dp_rank)?;
        tracing::info!(instance_id, dp_rank, "Paused ZMQ listener");
        Ok(())
    }

    pub async fn resume_listener(
        &self,
        instance_id: WorkerId,
        dp_rank: u32,
    ) -> std::result::Result<(), ListenerControlError> {
        let _worker = self.lock_worker_operation(instance_id).await;
        let record = if let Some(entry) = self.workers.get(&instance_id) {
            entry.listeners.get(&dp_rank).cloned().ok_or(
                ListenerControlError::ListenerNotFound {
                    instance_id,
                    dp_rank,
                },
            )?
        } else {
            return Err(ListenerControlError::WorkerNotFound { instance_id });
        };

        record.resume(
            instance_id,
            dp_rank,
            &self.root_cancel_token,
            self.ready_rx(),
        )?;
        tracing::info!(instance_id, dp_rank, "Resumed ZMQ listener");
        Ok(())
    }

    /// Whether `worker_id` has listeners registered here.
    pub fn has_worker(&self, worker_id: WorkerId) -> bool {
        self.workers.contains_key(&worker_id)
    }

    pub fn has_listener(&self, worker_id: WorkerId, dp_rank: u32) -> bool {
        self.workers
            .get(&worker_id)
            .is_some_and(|entry| entry.listeners.contains_key(&dp_rank))
    }

    /// Drop what a rank's listener fed into the index after the listener itself
    /// is gone (its deregistration was cancelled before reaching this step).
    /// Waits for a removal of this worker still in flight, whose listener could
    /// otherwise add blocks after this removal.
    pub async fn remove_dp_rank_blocks(
        &self,
        worker_id: WorkerId,
        dp_rank: u32,
        key: &RoutingPartitionId,
    ) {
        let worker = self.lock_worker_operation(worker_id).await;
        let lifecycle = self.index.lock_lifecycle().await;
        // A replacement listener can register before a cancelled removal is
        // retried. Its state must not be erased by that older cleanup.
        if self.has_listener(worker_id, dp_rank) {
            return;
        }
        self.forget_recovered_source(key, worker_id, Some(dp_rank));
        *worker.gate.retiring_partition.lock() = Some(key.clone());
        let indexer = self.index.indexer(key);
        drop(lifecycle);
        join_then_remove(worker, worker_id, vec![], indexer, Removal::DpRank(dp_rank)).await;
    }

    /// Drop what a worker with no listener here fed into the index, after a removal
    /// of this worker still in flight.
    pub async fn remove_worker_blocks(&self, worker_id: WorkerId, key: &RoutingPartitionId) {
        let worker = self.lock_worker_operation(worker_id).await;
        let lifecycle = self.index.lock_lifecycle().await;
        if self.has_worker(worker_id) {
            return;
        }
        self.forget_recovered_source(key, worker_id, None);
        *worker.gate.retiring_partition.lock() = Some(key.clone());
        let indexer = self.index.indexer(key);
        drop(lifecycle);
        join_then_remove(worker, worker_id, vec![], indexer, Removal::Worker).await;
    }

    pub fn list(&self) -> Vec<WorkerInfo> {
        self.list_filtered(None, None)
    }

    /// Return registered workers, optionally filtered by `model_name` and/or
    /// `routing_group`.  Pass `None` for a field to skip that filter.
    ///
    /// Workers that are mid-deregistration (listener map temporarily empty
    /// before the worker entry is removed) are silently omitted to avoid
    /// exposing `block_size = 0` in the response.
    pub fn list_filtered(
        &self,
        model_name: Option<&str>,
        routing_group: Option<&str>,
    ) -> Vec<WorkerInfo> {
        self.workers
            .iter()
            .filter_map(|entry| {
                let worker = entry.value();
                let key = &worker.key;

                // Apply caller-supplied filters.
                if model_name.is_some_and(|m| key.model_name != m)
                    || routing_group.is_some_and(|t| key.routing_group != t)
                {
                    return None;
                }

                // Skip workers that are mid-deregistration.  deregister_dp_rank
                // removes the last listener from the HashMap *before* calling
                // workers.remove(), so a concurrent list() can observe an empty
                // listener set.  Omit these entries rather than serializing
                // block_size = 0.
                if worker.listeners.is_empty() {
                    return None;
                }

                // block_size is authoritative on IndexerEntry (validated on
                // every register() call), not on individual listener records.
                // Read it from there to avoid the same TOCTOU.
                let block_size = self.index.block_size(key).unwrap_or(0);

                let listeners: HashMap<u32, ListenerInfo> = worker
                    .listeners
                    .iter()
                    .map(|(dp_rank, record)| (*dp_rank, record.snapshot()))
                    .collect();
                let endpoints: HashMap<u32, String> = listeners
                    .iter()
                    .map(|(dp_rank, info)| (*dp_rank, info.endpoint.clone()))
                    .collect();
                let status = ListenerStatus::aggregate(listeners.values().map(|info| info.status));
                Some(WorkerInfo {
                    instance_id: *entry.key(),
                    source: WorkerSource::Zmq,
                    status,
                    model_name: key.model_name.clone(),
                    routing_group: key.routing_group.clone(),
                    block_size,
                    endpoints,
                    listeners,
                })
            })
            .collect()
    }

    pub fn get_indexer(
        &self,
        key: &RoutingPartitionId,
    ) -> Option<Ref<'_, RoutingPartitionId, IndexerEntry>> {
        self.index.get_indexer(key)
    }

    pub fn get_or_create_indexer(&self, key: RoutingPartitionId, block_size: u32) -> Indexer {
        self.index.get_or_create_indexer(key, block_size)
    }

    pub fn all_indexers_with_block_size(&self) -> Vec<(RoutingPartitionId, Indexer, u32)> {
        self.index.all_indexers_with_block_size()
    }

    #[cfg(test)]
    pub(crate) fn forget_listener(&self, instance_id: WorkerId, dp_rank: u32) {
        if let Some(mut entry) = self.workers.get_mut(&instance_id) {
            entry.listeners.remove(&dp_rank);
        }
    }

    #[cfg(test)]
    pub(crate) fn record_for_test(
        &self,
        instance_id: WorkerId,
        dp_rank: u32,
    ) -> Option<Arc<ListenerRecord>> {
        self.workers
            .get(&instance_id)
            .and_then(|entry| entry.listeners.get(&dp_rank).cloned())
    }

    #[cfg(test)]
    pub(crate) fn listener_cancelled(&self, instance_id: WorkerId, dp_rank: u32) -> Option<bool> {
        self.workers.get(&instance_id).and_then(|entry| {
            entry.listeners.get(&dp_rank).and_then(|record| {
                record
                    .runtime
                    .lock()
                    .cancel_token
                    .as_ref()
                    .map(|t| t.is_cancelled())
            })
        })
    }

    /// Drop the partition's indexer once no registered or recovered source names it.
    async fn release_indexer_if_unused(&self, key: &RoutingPartitionId) {
        self.index
            .release_if_unused(key, || {
                self.workers.iter().any(|entry| entry.value().key == *key)
                    || self
                        .recovered
                        .lock()
                        .keys()
                        .any(|(recovered_key, _)| recovered_key == key)
                    || self
                        .legacy_recovered
                        .lock()
                        .keys()
                        .any(|(recovered_key, _)| recovered_key == key)
            })
            .await;
    }
}

/// A test registration: rank 0 of `model:default`, block size 4, idempotent stores.
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct TestSource {
    pub(crate) worker_id: WorkerId,
    pub(crate) dp_rank: u32,
    pub(crate) model: &'static str,
    pub(crate) group: &'static str,
    pub(crate) block_size: u32,
    pub(crate) engine_owned: bool,
    pub(crate) translated: bool,
}

#[cfg(test)]
impl TestSource {
    /// `translated` sets both the engine-owned and request-scoped MM identity flags.
    pub(crate) fn new(worker_id: WorkerId, translated: bool) -> Self {
        Self {
            worker_id,
            dp_rank: 0,
            model: "model",
            group: "default",
            block_size: 4,
            engine_owned: translated,
            translated,
        }
    }
}

#[cfg(test)]
impl WorkerRegistry {
    pub(crate) async fn register_test_source(
        &self,
        endpoint: &str,
        source: TestSource,
    ) -> Result<()> {
        self.register(
            source.worker_id,
            endpoint.into(),
            source.dp_rank,
            source.model.into(),
            source.group.into(),
            source.block_size,
            None,
            source.engine_owned,
            source.translated,
            true,
        )
        .await
    }
}

/// Polls `future` once with a no-op waker.
#[cfg(test)]
pub(crate) fn poll_once<F: std::future::Future>(
    future: std::pin::Pin<&mut F>,
) -> std::task::Poll<F::Output> {
    future.poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_kv_events::residency::StorageTier;
    use dynamo_kv_hashing::LocalBlockHash;
    use dynamo_kv_indexer::testing::store_event;
    use dynamo_router_protocol::worker::WorkerWithDpRank;
    use std::sync::atomic::Ordering;
    use std::time::Duration;
    use tokio::sync::oneshot;

    fn test_registry() -> WorkerRegistry {
        WorkerRegistry::new(1)
    }

    async fn register_test_listener(
        registry: &WorkerRegistry,
        instance_id: WorkerId,
        dp_rank: u32,
    ) {
        registry
            .register(
                instance_id,
                format!(
                    "tcp://127.0.0.1:{}",
                    20_000 + instance_id as u16 * 10 + dp_rank as u16
                ),
                dp_rank,
                "test-model".to_string(),
                "default".to_string(),
                1,
                None,
                false,
                false,
                false,
            )
            .await
            .unwrap();
    }

    fn listener_status(
        registry: &WorkerRegistry,
        instance_id: WorkerId,
        dp_rank: u32,
    ) -> ListenerStatus {
        registry
            .workers
            .get(&instance_id)
            .and_then(|worker| worker.listeners.get(&dp_rank).map(|record| record.status()))
            .expect("test listener should be registered")
    }

    #[tokio::test]
    async fn listener_enters_buffering_before_gate_opens() {
        let registry = test_registry();
        register_test_listener(&registry, 1, 0).await;

        tokio::time::timeout(
            std::time::Duration::from_secs(1),
            registry.wait_for_listeners_buffering(),
        )
        .await
        .expect("listener should enter buffering")
        .unwrap();
        assert_eq!(listener_status(&registry, 1, 0), ListenerStatus::Buffering);
        assert!(!registry.listeners_started());
        registry.root_cancel_token.cancel();
    }

    #[tokio::test]
    async fn wait_for_listeners_buffering_requires_every_worker_and_dp_rank() {
        let registry = test_registry();
        register_test_listener(&registry, 2, 0).await;
        register_test_listener(&registry, 2, 1).await;

        tokio::time::timeout(
            std::time::Duration::from_secs(1),
            registry.wait_for_listeners_buffering(),
        )
        .await
        .expect("all listeners should enter buffering")
        .unwrap();
        assert_eq!(listener_status(&registry, 2, 0), ListenerStatus::Buffering);
        assert_eq!(listener_status(&registry, 2, 1), ListenerStatus::Buffering);
        registry.root_cancel_token.cancel();
    }

    #[tokio::test]
    async fn wait_for_listeners_buffering_returns_for_empty_registry() {
        let registry = test_registry();
        tokio::time::timeout(
            std::time::Duration::from_millis(100),
            registry.wait_for_listeners_buffering(),
        )
        .await
        .expect("empty registry should satisfy the barrier")
        .unwrap();
    }

    #[tokio::test]
    async fn wait_for_listeners_buffering_fails_on_listener_error_or_cancellation() {
        let registry = test_registry();
        registry
            .register(
                3,
                "not-a-zmq-endpoint".to_string(),
                0,
                "test-model".to_string(),
                "default".to_string(),
                1,
                None,
                false,
                false,
                false,
            )
            .await
            .unwrap();
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            registry.wait_for_listeners_buffering(),
        )
        .await
        .expect("listener failure should stop the barrier");
        assert!(result.is_err());

        let cancelled = test_registry();
        cancelled.root_cancel_token.cancel();
        assert!(cancelled.wait_for_listeners_buffering().await.is_err());
    }

    #[tokio::test]
    async fn wait_for_listeners_active_requires_every_initial_stream() {
        let registry = test_registry();
        register_test_listener(&registry, 4, 0).await;
        register_test_listener(&registry, 4, 1).await;
        registry.wait_for_listeners_buffering().await.unwrap();
        registry.start_listeners();
        tokio::time::timeout(
            std::time::Duration::from_secs(1),
            registry.wait_for_listeners_active(),
        )
        .await
        .expect("all listeners should become active")
        .unwrap();
        assert_eq!(listener_status(&registry, 4, 0), ListenerStatus::Active);
        assert_eq!(listener_status(&registry, 4, 1), ListenerStatus::Active);
        registry.root_cancel_token.cancel();
    }

    #[tokio::test]
    async fn snapshot_bootstrap_marks_only_captured_listener_generations() {
        let registry = test_registry();
        register_test_listener(&registry, 5, 0).await;
        register_test_listener(&registry, 7, 0).await;
        register_test_listener(&registry, 8, 0).await;
        registry.wait_for_listeners_buffering().await.unwrap();

        let record = registry
            .workers
            .get(&5)
            .and_then(|worker| worker.listeners.get(&0).cloned())
            .expect("test listener should be registered");
        assert!(
            !record
                .snapshot_bootstrap_first_batch()
                .load(Ordering::Acquire)
        );

        let snapshot = registry.snapshot_buffering_listeners();
        registry.pause_listener(7, 0).unwrap();
        registry.resume_listener(7, 0).await.unwrap();
        register_test_listener(&registry, 6, 0).await;
        registry.wait_for_listeners_buffering().await.unwrap();
        let later_record = registry
            .workers
            .get(&6)
            .and_then(|worker| worker.listeners.get(&0).cloned())
            .expect("later test listener should be registered");
        let restarted_record = registry
            .workers
            .get(&7)
            .and_then(|worker| worker.listeners.get(&0).cloned())
            .expect("restarted test listener should be registered");
        let uncovered_record = registry
            .workers
            .get(&8)
            .and_then(|worker| worker.listeners.get(&0).cloned())
            .expect("uncovered test listener should be registered");

        snapshot.mark_snapshot_bootstrapped(|_, worker| worker.worker_id != 8);
        assert!(
            record
                .snapshot_bootstrap_first_batch()
                .load(Ordering::Acquire)
        );
        assert!(
            !later_record
                .snapshot_bootstrap_first_batch()
                .load(Ordering::Acquire),
            "a listener registered after the dump snapshot must keep normal gap recovery"
        );
        assert!(
            !restarted_record
                .snapshot_bootstrap_first_batch()
                .load(Ordering::Acquire),
            "a restarted listener generation must keep normal gap recovery"
        );
        assert!(
            !uncovered_record
                .snapshot_bootstrap_first_batch()
                .load(Ordering::Acquire),
            "a listener not covered by the peer dump must keep normal gap recovery"
        );
        registry.root_cancel_token.cancel();
    }

    #[rstest::rstest]
    #[case("worker")]
    #[case("all_groups")]
    #[case("last_rank")]
    #[tokio::test]
    async fn registration_progresses_while_removal_is_backpressured(#[case] removal: &str) {
        let registry = test_registry();
        let key = RoutingPartitionId::new("test-model", "default");
        registry
            .register(
                1,
                "tcp://127.0.0.1:15557".into(),
                0,
                "test-model".into(),
                "default".into(),
                1,
                None,
                false,
                false,
                false,
            )
            .await
            .unwrap();
        let indexer = registry.index().indexer(&key).unwrap();
        let Indexer::Single { primary, .. } = indexer else {
            unreachable!();
        };
        // Reserve the entire queue so removal must yield without blocking the executor.
        let permits = primary.saturate_mutation_queue_for_test().await;
        let removal = async {
            match removal {
                "worker" => registry.deregister(1, "test-model", "default").await,
                "all_groups" => {
                    registry
                        .deregister_all_routing_groups(1, "test-model")
                        .await
                }
                "last_rank" => {
                    registry
                        .deregister_dp_rank(1, 0, "test-model", "default")
                        .await
                }
                _ => unreachable!(),
            }
        };
        tokio::pin!(removal);
        assert!(poll_once(removal.as_mut()).is_pending());
        // A nonblocking probe makes the regression fail instead of deadlocking the test.
        assert!(registry.index().contains(&key));
        assert!(registry.index().shard_is_writable(&key));
        registry
            .register(
                2,
                "tcp://127.0.0.1:15558".into(),
                0,
                "test-model".into(),
                "default".into(),
                1,
                None,
                false,
                false,
                false,
            )
            .await
            .unwrap();
        drop(permits);
        tokio::time::timeout(Duration::from_secs(5), removal)
            .await
            .expect("removal should finish after queue capacity is released")
            .unwrap();
        assert!(registry.workers.contains_key(&2));
        assert!(registry.index().contains(&key));
        registry.root_cancel_token.cancel();
    }

    #[rstest::rstest]
    #[case("worker")]
    #[case("all_groups")]
    #[case("last_rank")]
    #[tokio::test]
    async fn empty_indexer_removal_waits_for_registration(#[case] removal: &str) {
        let registry = test_registry();
        let key = RoutingPartitionId::new("test-model", "default");
        registry
            .register(
                1,
                "tcp://127.0.0.1:15557".into(),
                0,
                "test-model".into(),
                "default".into(),
                1,
                None,
                false,
                false,
                false,
            )
            .await
            .unwrap();

        // Queue registration ahead of pruning, without timing or thread scheduling assumptions.
        let lifecycle = registry.index().lock_lifecycle().await;
        let registration = registry.register(
            2,
            "tcp://127.0.0.1:15558".into(),
            0,
            "test-model".into(),
            "default".into(),
            1,
            None,
            false,
            false,
            false,
        );
        tokio::pin!(registration);
        assert!(poll_once(registration.as_mut()).is_pending());

        let removal = async {
            match removal {
                "worker" => registry.deregister(1, "test-model", "default").await,
                "all_groups" => {
                    registry
                        .deregister_all_routing_groups(1, "test-model")
                        .await
                }
                "last_rank" => {
                    registry
                        .deregister_dp_rank(1, 0, "test-model", "default")
                        .await
                }
                _ => unreachable!(),
            }
        };
        tokio::pin!(removal);
        assert!(poll_once(removal.as_mut()).is_pending());
        assert!(registry.workers.contains_key(&1));
        assert!(registry.watermarks.contains_key(&(1, 0)));
        assert!(registry.get_indexer(&key).is_some());
        drop(lifecycle);
        registration.await.unwrap();
        removal.await.unwrap();

        // Events written by the new listener must remain visible through the query registry.
        let listener_indexer = registry.workers.get(&2).unwrap().listeners[&0]
            .indexer
            .clone();
        listener_indexer
            .apply_event_routed(store_event(2, 0, 0, &[], &[11], StorageTier::Device))
            .await
            .unwrap();
        listener_indexer.dump_events().await.unwrap();
        let query_indexer = registry
            .get_indexer(&key)
            .expect("registered indexer")
            .indexer
            .clone();
        let scores = query_indexer
            .find_matches(vec![LocalBlockHash(11)])
            .await
            .unwrap();
        assert_eq!(scores.scores.get(&WorkerWithDpRank::new(2, 0)), Some(&1));
        registry.root_cancel_token.cancel();
    }

    #[tokio::test]
    async fn register_records_engine_owned_mm_identity_per_listener() {
        let registry = test_registry();
        for (dp_rank, engine_owned, scoped) in
            [(0, false, false), (1, true, false), (2, true, true)]
        {
            registry
                .register(
                    1,
                    format!("tcp://127.0.0.1:{}", 15570 + dp_rank),
                    dp_rank,
                    "test-model".to_string(),
                    "default".to_string(),
                    1,
                    None,
                    engine_owned,
                    scoped,
                    false,
                )
                .await
                .unwrap();
        }

        let entry = registry.workers.get(&1).unwrap();
        assert!(!entry.listeners[&0].engine_owned_mm_identity);
        assert!(entry.listeners[&1].engine_owned_mm_identity);
        assert!(!entry.listeners[&1].mm_request_cache_scope);
        assert!(entry.listeners[&2].mm_request_cache_scope);
        drop(entry);
        let listed = serde_json::to_value(registry.list()).unwrap();
        assert_eq!(
            listed[0]["listeners"]["1"]["engine_owned_mm_identity"],
            true
        );
        registry.root_cancel_token.cancel();
    }

    #[tokio::test]
    async fn register_records_idempotent_stores_per_listener() {
        let registry = test_registry();
        for (dp_rank, idempotent_stores) in [(0, false), (1, true)] {
            registry
                .register(
                    1,
                    format!("tcp://127.0.0.1:{}", 15580 + dp_rank),
                    dp_rank,
                    "test-model".to_string(),
                    "default".to_string(),
                    1,
                    None,
                    false,
                    false,
                    idempotent_stores,
                )
                .await
                .unwrap();
        }

        let entry = registry.workers.get(&1).unwrap();
        assert!(!entry.listeners[&0].idempotent_stores());
        assert!(entry.listeners[&1].idempotent_stores());
        assert!(!entry.listeners[&1].engine_owned_mm_identity);
        drop(entry);
        let listed = serde_json::to_value(registry.list()).unwrap();
        assert_eq!(listed[0]["listeners"]["0"]["idempotent_stores"], false);
        assert_eq!(listed[0]["listeners"]["1"]["idempotent_stores"], true);
        registry.root_cancel_token.cancel();
    }

    #[tokio::test]
    async fn deregister_dp_rank_removes_watermark() {
        let registry = test_registry();
        registry.signal_ready();

        registry
            .register(
                1,
                "tcp://127.0.0.1:15558".to_string(),
                0,
                "test-model".to_string(),
                "default".to_string(),
                1,
                None,
                false,
                false,
                false,
            )
            .await
            .unwrap();

        registry
            .register(
                1,
                "tcp://127.0.0.1:15559".to_string(),
                1,
                "test-model".to_string(),
                "default".to_string(),
                1,
                None,
                false,
                false,
                false,
            )
            .await
            .unwrap();

        assert!(registry.watermarks.contains_key(&(1, 0)));
        assert!(registry.watermarks.contains_key(&(1, 1)));

        registry
            .deregister_dp_rank(1, 1, "test-model", "default")
            .await
            .unwrap();

        assert!(
            registry.watermarks.contains_key(&(1, 0)),
            "watermark for dp_rank 0 should remain"
        );
        assert!(
            !registry.watermarks.contains_key(&(1, 1)),
            "watermark for dp_rank 1 should be removed"
        );
    }

    #[tokio::test]
    async fn listener_cancelled_by_root() {
        let root = CancellationToken::new();
        let registry = WorkerRegistry::new_with_cancel_token(1, root.clone());

        registry
            .register(
                1,
                "tcp://127.0.0.1:15560".to_string(),
                0,
                "test-model".to_string(),
                "default".to_string(),
                1,
                None,
                false,
                false,
                false,
            )
            .await
            .unwrap();
        assert_eq!(registry.listener_cancelled(1, 0), Some(false));

        root.cancel();
        assert_eq!(registry.listener_cancelled(1, 0), Some(true));
    }

    #[tokio::test]
    async fn re_register_gets_fresh_watermark() {
        let registry = test_registry();
        registry.signal_ready();

        registry
            .register(
                1,
                "tcp://127.0.0.1:15560".to_string(),
                0,
                "test-model".to_string(),
                "default".to_string(),
                1,
                None,
                false,
                false,
                false,
            )
            .await
            .unwrap();

        // Simulate that the listener advanced the watermark.
        registry
            .watermarks
            .get(&(1, 0))
            .unwrap()
            .store(42, Ordering::Release);

        registry
            .deregister(1, "test-model", "default")
            .await
            .unwrap();

        assert!(
            registry
                .get_indexer(&RoutingPartitionId::new("test-model", "default"))
                .is_none()
        );

        registry
            .register(
                1,
                "tcp://127.0.0.1:15561".to_string(),
                0,
                "test-model".to_string(),
                "default".to_string(),
                1,
                None,
                false,
                false,
                false,
            )
            .await
            .unwrap();

        let wm = registry
            .watermarks
            .get(&(1, 0))
            .expect("watermark should exist after re-register");
        assert_eq!(
            wm.load(Ordering::Acquire),
            u64::MAX,
            "re-registered watermark should be fresh (u64::MAX)"
        );
    }

    // ── list_filtered tests ───────────────────────────────────────────────────

    #[tokio::test]
    async fn list_filtered_returns_metadata_and_applies_filters() {
        let registry = test_registry();
        registry.signal_ready();

        registry
            .register(
                10,
                "tcp://127.0.0.1:15570".to_string(),
                0,
                "llama3".to_string(),
                "acme".to_string(),
                4,
                None,
                false,
                false,
                false,
            )
            .await
            .unwrap();

        registry
            .register(
                11,
                "tcp://127.0.0.1:15571".to_string(),
                0,
                "mistral".to_string(),
                "other-group".to_string(),
                8,
                None,
                false,
                false,
                false,
            )
            .await
            .unwrap();

        let workers = registry.list();
        assert_eq!(workers.len(), 2);

        let llama = workers.iter().find(|w| w.model_name == "llama3").unwrap();
        assert_eq!(llama.block_size, 4);
        assert_eq!(llama.routing_group, "acme");

        let mistral = workers.iter().find(|w| w.model_name == "mistral").unwrap();
        assert_eq!(mistral.block_size, 8);
        assert_eq!(mistral.routing_group, "other-group");

        let filtered = registry.list_filtered(Some("llama3"), None);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].model_name, "llama3");

        let acme = registry.list_filtered(None, Some("acme"));
        assert_eq!(acme.len(), 1);
        assert_eq!(acme[0].routing_group, "acme");

        let other = registry.list_filtered(None, Some("other-group"));
        assert_eq!(other.len(), 1);
        assert_eq!(other[0].routing_group, "other-group");

        assert!(
            registry
                .list_filtered(Some("llama3"), Some("other-group"))
                .is_empty()
        );
        assert!(registry.list_filtered(Some("nonexistent"), None).is_empty());
    }

    #[test]
    fn list_filtered_skips_empty_listener_workers() {
        // Directly inject a WorkerEntry with an empty listener map into the
        // registry's workers DashMap.  This is the exact state that exists in
        // the TOCTOU window inside deregister_dp_rank: the last listener has
        // been removed from the HashMap (inside the shard lock at line ~525)
        // but workers.remove() has not yet been called (line ~538, outside the
        // lock).  Calling list() on this state must not return the entry.
        //
        // The previous approach (register + deregister both dp_ranks) was
        // vacuous: after the second deregister_dp_rank returns, the worker is
        // already gone, so workers.iter() is empty and the assertion held
        // trivially without exercising the filter.
        let registry = test_registry();

        let key = RoutingPartitionId::new("llama3", "acme");

        // Inject the empty-listener WorkerEntry directly.
        registry.workers.insert(
            99u64,
            WorkerEntry {
                key,
                listeners: HashMap::new(),
            },
        );

        let workers = registry.list();
        assert!(
            workers.is_empty(),
            "worker with empty listener map must be omitted from list(); \
             got {} entries",
            workers.len()
        );
    }

    // ── deregistration vs an in-flight listener batch ────────────────
    //
    // Timeouts below are watchdogs against a deadlock; ordering comes from the batch gate.

    const WATCHDOG: Duration = Duration::from_secs(10);

    /// A PUB socket standing in for an engine's KV event publisher.
    struct TestPublisher {
        socket: zmq::Socket,
        endpoint: String,
    }

    fn test_zmq_context() -> &'static zmq::Context {
        static CONTEXT: std::sync::LazyLock<zmq::Context> =
            std::sync::LazyLock::new(zmq::Context::new);
        &CONTEXT
    }

    impl TestPublisher {
        fn bind() -> Self {
            let socket = test_zmq_context().socket(zmq::PUB).unwrap();
            socket.set_linger(0).unwrap();
            socket.bind("tcp://127.0.0.1:*").unwrap();
            let endpoint = socket.get_last_endpoint().unwrap().unwrap();
            Self { socket, endpoint }
        }

        fn publish(&self, seq: u64, payload: Vec<u8>) {
            self.socket
                .send_multipart(
                    [b"kv-events".to_vec(), seq.to_be_bytes().to_vec(), payload],
                    0,
                )
                .unwrap();
        }
    }

    /// One `BlockStored` per hash, each a root block with its own tokens, so a block is
    /// accepted whether or not the ones before it in the batch were indexed.
    fn root_batch(dp_rank: i32, hashes: &[u64]) -> Vec<u8> {
        let events: Vec<_> = hashes
            .iter()
            .map(|&hash| {
                (
                    "BlockStored",
                    vec![hash],
                    Option::<u64>::None,
                    vec![hash as u32; 4],
                    4_usize,
                    Option::<u64>::None,
                    "GPU",
                )
            })
            .collect();
        rmp_serde::to_vec(&(0.0_f64, events, Some(dp_rank))).unwrap()
    }

    /// The test's side of a [`BatchGate`].
    struct GateHandle {
        reached: oneshot::Receiver<()>,
        resume: oneshot::Sender<()>,
        /// Resolves with `Err` once the listener loop holding the gate is dropped.
        exited: oneshot::Receiver<()>,
        exit_seen: bool,
    }

    impl GateHandle {
        fn listener_exited(&mut self) -> bool {
            self.exit_seen = self.exit_seen
                || matches!(
                    self.exited.try_recv(),
                    Err(oneshot::error::TryRecvError::Closed)
                );
            self.exit_seen
        }

        async fn release_and_wait_for_exit(&mut self) {
            // The listener may already be gone, which closes the receiver.
            let (spare, _) = oneshot::channel();
            let _ = std::mem::replace(&mut self.resume, spare).send(());
            if !self.exit_seen {
                tokio::time::timeout(WATCHDOG, &mut self.exited)
                    .await
                    .expect("listener did not exit")
                    .unwrap_err();
                self.exit_seen = true;
            }
        }
    }

    /// Parks the listener of `(instance_id, dp_rank)` after the first event of batch `seq`.
    /// Install it before `signal_ready`: the listener takes it when its receive loop starts.
    fn install_gate(
        registry: &WorkerRegistry,
        instance_id: WorkerId,
        dp_rank: u32,
        seq: u64,
    ) -> GateHandle {
        let (reached_tx, reached) = oneshot::channel();
        let (resume, resume_rx) = oneshot::channel();
        let (alive, exited) = oneshot::channel();
        let record = registry.record_for_test(instance_id, dp_rank).unwrap();
        *record.batch_gate.lock() = Some(BatchGate {
            seq,
            reached: Some(reached_tx),
            resume: Some(resume_rx),
            _alive: alive,
        });
        GateHandle {
            reached,
            resume,
            exited,
            exit_seen: false,
        }
    }

    async fn register_for_test(
        registry: &WorkerRegistry,
        instance_id: WorkerId,
        dp_rank: u32,
        endpoint: &str,
        replay_endpoint: Option<String>,
    ) {
        registry
            .register(
                instance_id,
                endpoint.to_string(),
                dp_rank,
                "test-model".into(),
                "default".into(),
                4,
                replay_endpoint,
                false,
                false,
                false,
            )
            .await
            .unwrap();
    }

    /// Events of `worker_id`'s `dp_rank` the indexer holds, after everything queued so far.
    async fn indexed_events(indexer: &Indexer, worker_id: WorkerId, dp_rank: u32) -> usize {
        indexer
            .dump_events()
            .await
            .unwrap()
            .iter()
            .filter(|e| e.worker_id == worker_id && e.event.dp_rank == dp_rank)
            .count()
    }

    /// Publishes batch `seq = 0` until the listener, whose SUB socket may still be
    /// connecting, has indexed it.
    async fn publish_probe(publisher: &TestPublisher, indexer: &Indexer, worker_id: WorkerId) {
        tokio::time::timeout(WATCHDOG, async {
            loop {
                publisher.publish(0, root_batch(0, &[1]));
                tokio::time::sleep(Duration::from_millis(10)).await;
                if indexed_events(indexer, worker_id, 0).await > 0 {
                    return;
                }
            }
        })
        .await
        .expect("listener never indexed the probe batch");
    }

    /// A registry with worker 1 (rank 0) listening to `rank0` and worker 2 (so the partition
    /// survives). With `sibling_rank`, worker 1 also has rank 1, which holds a seeded block.
    /// The rank 0 listener is parked after the first event of batch 1, with the probe indexed.
    async fn registry_with_parked_listener(
        threads: usize,
        sibling_rank: bool,
        rank0: &TestPublisher,
        replay_endpoint: Option<String>,
    ) -> (WorkerRegistry, Indexer, GateHandle, Vec<TestPublisher>) {
        let registry = WorkerRegistry::new(threads);
        let key = RoutingPartitionId::new("test-model", "default");
        let mut others = vec![TestPublisher::bind()];
        register_for_test(&registry, 1, 0, &rank0.endpoint, replay_endpoint).await;
        register_for_test(&registry, 2, 0, &others[0].endpoint, None).await;
        if sibling_rank {
            others.push(TestPublisher::bind());
            register_for_test(&registry, 1, 1, &others[1].endpoint, None).await;
        }
        let indexer = registry.index().indexer(&key).unwrap();
        indexer
            .apply_event_routed(store_event(2, 0, 0, &[], &[21], StorageTier::Device))
            .await
            .unwrap();
        if sibling_rank {
            indexer
                .apply_event_routed(store_event(1, 1, 0, &[], &[11], StorageTier::Device))
                .await
                .unwrap();
        }

        let mut gate = install_gate(&registry, 1, 0, 1);
        registry.signal_ready();
        publish_probe(rank0, &indexer, 1).await;
        rank0.publish(1, root_batch(0, &[100, 101, 102]));
        tokio::time::timeout(WATCHDOG, &mut gate.reached)
            .await
            .expect("listener never reached the batch gate")
            .unwrap();
        (registry, indexer, gate, others)
    }

    async fn assert_rank_gone(indexer: &Indexer, sibling_rank: bool) {
        assert_eq!(
            indexed_events(indexer, 1, 0).await,
            0,
            "deregistered rank came back from its in-flight batch"
        );
        assert!(
            indexed_events(indexer, 2, 0).await > 0,
            "unrelated worker was removed"
        );
        if sibling_rank {
            assert!(
                indexed_events(indexer, 1, 1).await > 0,
                "sibling rank was removed"
            );
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Deregistration {
        Worker,
        LastRank,
        OtherRank,
    }

    /// What happens to the parked listener before it is deregistered.
    #[derive(Clone, Copy, Debug)]
    enum Before {
        Nothing,
        /// The paused attempt stays parked, so deregistration must join it.
        Pause,
        /// The new attempt waits for the parked one, so joining it must join both.
        PauseResume,
    }

    #[rstest::rstest]
    #[case::single_worker(1, Deregistration::Worker, Before::Nothing)]
    #[case::single_last_rank(1, Deregistration::LastRank, Before::Nothing)]
    #[case::single_other_rank(1, Deregistration::OtherRank, Before::Nothing)]
    #[case::concurrent_worker(2, Deregistration::Worker, Before::Nothing)]
    #[case::paused(1, Deregistration::Worker, Before::Pause)]
    #[case::paused_and_resumed(1, Deregistration::Worker, Before::PauseResume)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn deregister_stops_listener_mid_batch(
        #[case] threads: usize,
        #[case] removal: Deregistration,
        #[case] before: Before,
    ) {
        let sibling_rank = matches!(removal, Deregistration::OtherRank);
        let rank0 = TestPublisher::bind();
        let (registry, indexer, mut gate, _others) =
            registry_with_parked_listener(threads, sibling_rank, &rank0, None).await;
        // The retired source's recurrent layout must disappear with its attention rows.
        indexer.declare_recurrent_layout(WorkerWithDpRank::new(1, 0));
        if matches!(before, Before::Pause | Before::PauseResume) {
            registry.pause_listener(1, 0).unwrap();
        }
        if matches!(before, Before::PauseResume) {
            registry.resume_listener(1, 0).await.unwrap();
        }

        let deregistration = tokio::time::timeout(WATCHDOG, async {
            match removal {
                Deregistration::Worker => registry.deregister(1, "test-model", "default").await,
                Deregistration::LastRank | Deregistration::OtherRank => {
                    registry
                        .deregister_dp_rank(1, 0, "test-model", "default")
                        .await
                }
            }
        })
        .await
        .expect("deregistration did not finish");
        deregistration.unwrap();
        let stopped_before_return = gate.listener_exited();

        gate.release_and_wait_for_exit().await;

        assert_rank_gone(&indexer, sibling_rank).await;
        assert!(
            stopped_before_return,
            "deregistration returned while the listener was still running"
        );
        registry.root_cancel_token.cancel();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn pause_finishes_in_flight_batch() {
        let rank0 = TestPublisher::bind();
        let (registry, indexer, mut gate, _others) =
            registry_with_parked_listener(1, false, &rank0, None).await;

        registry.pause_listener(1, 0).unwrap();
        gate.release_and_wait_for_exit().await;

        assert_eq!(
            indexed_events(&indexer, 1, 0).await,
            4,
            "pause dropped the rest of the batch (expected the probe and blocks 100-102)"
        );
        let watermark = registry.watermarks.get(&(1, 0)).unwrap().clone();
        assert_eq!(watermark.load(Ordering::Acquire), 1);
        registry.root_cancel_token.cancel();
    }

    /// A gap makes the listener request a replay from an engine that never answers;
    /// deregistering must still stop it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn deregister_returns_when_replay_hangs() {
        let replay = test_zmq_context().socket(zmq::ROUTER).unwrap();
        replay.set_linger(0).unwrap();
        replay.bind("tcp://127.0.0.1:*").unwrap();
        let replay_endpoint = replay.get_last_endpoint().unwrap().unwrap();
        let rank0 = TestPublisher::bind();
        let other = TestPublisher::bind();
        let registry = WorkerRegistry::new(1);
        register_for_test(&registry, 1, 0, &rank0.endpoint, Some(replay_endpoint)).await;
        register_for_test(&registry, 2, 0, &other.endpoint, None).await;
        // Never reached: the gate is only here to tell when the listener loop is dropped.
        let mut gate = install_gate(&registry, 1, 0, u64::MAX);
        registry.signal_ready();

        // The first batch seen is seq 5, so the listener requests a replay of 0..5. Publish
        // until the request arrives: the SUB socket may still be connecting.
        tokio::time::timeout(WATCHDOG, async {
            loop {
                rank0.publish(5, root_batch(0, &[100]));
                tokio::time::sleep(Duration::from_millis(10)).await;
                if replay.recv_multipart(zmq::DONTWAIT).is_ok() {
                    return;
                }
            }
        })
        .await
        .expect("listener never requested a replay");

        tokio::time::timeout(WATCHDOG, registry.deregister(1, "test-model", "default"))
            .await
            .expect("deregistration hung behind the replay request")
            .unwrap();
        assert!(
            gate.listener_exited(),
            "deregistration returned while the listener was still waiting on the replay"
        );
        registry.root_cancel_token.cancel();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropped_deregister_still_removes_worker() {
        let rank0 = TestPublisher::bind();
        let (registry, indexer, mut gate, _others) =
            registry_with_parked_listener(1, false, &rank0, None).await;

        {
            let deregistration = registry.deregister(1, "test-model", "default");
            tokio::pin!(deregistration);
            let _ = poll_once(deregistration.as_mut());
        }
        gate.release_and_wait_for_exit().await;

        tokio::time::timeout(WATCHDOG, async {
            while indexed_events(&indexer, 1, 0).await > 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("worker stayed indexed after its deregistration was dropped");
        assert!(!registry.has_worker(1));
        registry.root_cancel_token.cancel();
    }

    /// A re-registration of the worker waits until its removal call returns, so the removal
    /// cannot delete what the new listener indexes. Other workers register meanwhile.
    #[tokio::test]
    async fn reregistration_waits_for_removal() {
        let registry = test_registry();
        let key = RoutingPartitionId::new("test-model", "default");
        register_for_test(&registry, 1, 0, "tcp://127.0.0.1:15557", None).await;
        let Indexer::Single { primary, .. } = registry.index().indexer(&key).unwrap() else {
            unreachable!();
        };
        let permits = primary.saturate_mutation_queue_for_test().await;

        let removal = registry.deregister(1, "test-model", "default");
        tokio::pin!(removal);
        assert!(poll_once(removal.as_mut()).is_pending());
        let reregistration = register_for_test(&registry, 1, 0, "tcp://127.0.0.1:15558", None);
        tokio::pin!(reregistration);
        assert!(
            poll_once(reregistration.as_mut()).is_pending(),
            "the worker registered again before its removal was queued"
        );
        tokio::time::timeout(
            WATCHDOG,
            register_for_test(&registry, 2, 0, "tcp://127.0.0.1:15559", None),
        )
        .await
        .expect("another worker's registration waited for the removal");

        drop(permits);
        tokio::time::timeout(WATCHDOG, removal)
            .await
            .expect("removal did not finish")
            .unwrap();
        tokio::time::timeout(WATCHDOG, reregistration)
            .await
            .expect("re-registration did not finish");
        assert!(registry.has_listener(1, 0));
        registry.root_cancel_token.cancel();
    }

    /// Removing the whole worker waits for a rank removal in flight, which no longer has
    /// that rank in the worker's entry to join.
    #[tokio::test]
    async fn worker_removal_waits_for_rank_removal() {
        let registry = test_registry();
        let key = RoutingPartitionId::new("test-model", "default");
        register_for_test(&registry, 1, 0, "tcp://127.0.0.1:15557", None).await;
        register_for_test(&registry, 1, 1, "tcp://127.0.0.1:15558", None).await;
        let Indexer::Single { primary, .. } = registry.index().indexer(&key).unwrap() else {
            unreachable!();
        };
        let permits = primary.saturate_mutation_queue_for_test().await;

        let rank_removal = registry.deregister_dp_rank(1, 0, "test-model", "default");
        tokio::pin!(rank_removal);
        assert!(poll_once(rank_removal.as_mut()).is_pending());
        let worker_removal = registry.deregister(1, "test-model", "default");
        tokio::pin!(worker_removal);
        assert!(poll_once(worker_removal.as_mut()).is_pending());
        assert!(
            registry.has_listener(1, 1),
            "the worker was removed while a rank removal was in flight"
        );

        drop(permits);
        tokio::time::timeout(WATCHDOG, rank_removal)
            .await
            .expect("rank removal did not finish")
            .unwrap();
        tokio::time::timeout(WATCHDOG, worker_removal)
            .await
            .expect("worker removal did not finish")
            .unwrap();
        assert!(!registry.has_worker(1));
        registry.root_cancel_token.cancel();
    }
}
