// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The scheduler queue: [`SchedulerQueue`] is the handle callers hold, and its actor admits
//! their requests in order. The actor's loop is in `actor`, arrivals in `arrival`, dispatch in
//! `dispatch` and `refresh`, admission in `admit`, caller-prepared work in `prepared`, and
//! booking cleanup in `cleanup`.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use arc_swap::ArcSwapOption;
use crossbeam_queue::{ArrayQueue, SegQueue};
use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::time::Instant;

use self::actor_slots::ActorSlots;
use self::capacity::CapacityUpdates;
use self::cleanup::{AdmissionCleanup, AdmissionLifecycleTransfer, DirectBookingRelease, Release};
pub use self::cleanup::{
    BookingHandle, RequestLifecycleLease, SchedulerBookingCleanup, SchedulerCleanupAck,
};
use self::prepared::{LOAD_MAPS, LoadMapPool, PreparedAdmission, TurnPrepared};
use self::refresh::{HeadRefresh, HeadRefresher};
use super::filter::{RoutingEligibility, worker_config_for_rank};
use super::overlap::SelectedWorkerTierSnapshot;
use super::overlap_refresh::{
    NoopOverlapScoresRefresh, OVERLAP_REFRESH_TIMEOUT, OverlapScoresRefresh, RefreshedOverlap,
    read_overlap_refresh_after,
};
use super::prefill_load::{PrefillLoadEstimator, effective_prefill_tokens};
use super::selector::{
    CandidatePreparer, CandidatePreparerExt, PreparedCandidates, WorkerLoadInputExt,
    WorkerSelectionInput, WorkerSelector, request_info_of, worker_input_rows,
};
use super::types::{
    AdmissionAttempt, AdmittedSchedulingResponse, AdvisorySchedulingResponse, AdvisoryWorkerLoad,
    AttemptId, AvailableWorkerIds, KvSchedulerError, NonMaxOverlapSelection,
    NonMaxOverlapSelectionObserver, OverloadedWorkerProvider, SchedulingContext, SchedulingRequest,
    SchedulingResponse, WorkerAvailabilityProvider, WorkerIdSet,
};
use crate::protocols::{WorkerConfigLike, WorkerSelectionResult};
use crate::selector::WorkerCapacityExt;
use crate::types::RejectThresholdsProvider;
use dynamo_admission::QueueLane;
use dynamo_admission::host::{ClassifyRequestHostExt, dispatch_head};
use dynamo_admission::{
    BlockReason, ClassificationOverrides, ClassifyRequest, DispatchDecision, DispatchGate,
    DispatchHead, DispatchRecheck, LaneCheck, LaneKey, RecheckScope,
};
use dynamo_admission::{PolicyClassConfig, PolicyProfile};
use dynamo_admission::{PolicyQueue, QueueMetadata, QueueSnapshot, SharedQueueStats};
use dynamo_kv_hashing::LocalBlockHash;
use dynamo_kv_indexer::ResidentBlockCountsHandle;
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};
use dynamo_session_affinity::WorkerAffinityTarget;
use dynamo_slot_tracker::PrefillLoadHint;
pub use dynamo_slot_tracker::SchedulerBookingDescriptor;
use dynamo_slot_tracker::host::BusyThresholdsHostExt;
use dynamo_slot_tracker::{
    ActiveSequencesMultiWorker, SequenceError, SequencePublisher, SequenceRequest,
    WorkerLoadProjection, WorkerLoadReader,
};
use dynamo_slot_tracker::{BusyThresholds, FullRankCounts};
use dynamo_worker_selection::WorkerInputs;
use dynamo_worker_selection::{RuntimePolicyConfig, RuntimePolicyError, RuntimePolicyUpdate};
use dynamo_worker_selection::{SelectionTrace, SelectionTraceSpec};
use dynamo_worker_selection::{WorkerCapacity, WorkerInputRows, WorkerLoadInput};

mod actor;
mod actor_slots;
mod admit;
mod arrival;
mod capacity;
mod cleanup;
mod dispatch;
mod prepared;
mod refresh;

/// Callers build an Enqueue's prepared rows only once they hold a slot, so this also
/// bounds the rows in flight: ranks x ~120 B each, about 8 MiB at 2048 ranks, and nearly
/// as much again for the load each projects with them (ranks x ~100 B). A backlog past
/// it waits, in order, for a slot.
///
/// It also keeps prepared loads adoptable. At most the rest of a full channel and one
/// taken batch (39 commands) are ahead of a caller when it sends. Their bookings, any
/// made while it projected, and any releases the actor applies itself are the writes
/// the actor re-reads; past ranks / `PREPARED_LOAD_MAX_STALE` of them (128 at 2048
/// ranks) it projects every rank itself for each booking.
const ADMISSION_CHANNEL_CAPACITY: usize = 32;

/// Commands the actor takes from the channel in one receive. A receive spends one unit of
/// the task's cooperative budget whatever it returns, so a backlog costs the actor a yield
/// to the runtime every 128 batches, not every 128 commands. The size also sets how long the
/// actor holds its thread under a backlog: at 32 its longest polls reached 0.33 to 0.66 s.
/// A taken batch has freed its channel slots, so its rows add to those the capacity bounds.
const ADMISSION_BATCH: usize = 8;

/// What the actor received and rejected for one class. What is parked in the class's queue
/// is counted by the queue itself; see `SchedulerQueue::pending_stats`.
#[derive(Default)]
struct ClassQueueCounters {
    received_total: AtomicU64,
    rejected_due_time_passed_total: AtomicU64,
    rejected_queue_size_exceeded_total: AtomicU64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassQueueStats {
    pub pending_count: usize,
    pub pending_isl_tokens: usize,
    pub pending_cached_tokens: usize,
    /// Attempts received by the admission actor; includes retries, excludes advisory probes.
    pub received_total: u64,
    /// Attempts rejected because their due time passed, counted once at rejection. An attempt
    /// whose response receiver was already closed at the rejection check is not counted.
    pub rejected_due_time_passed_total: u64,
    /// Attempts rejected by a class queue request or token limit, counted once at rejection. An
    /// attempt whose response receiver was already closed at the rejection check is not counted.
    pub rejected_queue_size_exceeded_total: u64,
}

struct QueuedRequest {
    ingress_priority: Option<i32>,
    request: SchedulingRequest,
    eligibility_refresh: Option<crate::types::RequestEligibilityRefresh>,
    attempt_tx: Option<oneshot::Sender<AttemptId>>,
    lifecycle_transfer: Option<Arc<AdmissionLifecycleTransfer>>,
    enqueue_at: Instant,
    /// When the request expires: its explicit deadline, else its class due time when the
    /// class expires them. It stays fixed through refresh and admission.
    due_at: Option<Instant>,
    /// The request's overlap refresh, for a queue that refreshes after a long wait.
    refresh: RefCell<HeadRefresh>,
    /// Actor turn that received the request. Its prepared rows last only that turn.
    enqueue_turn: u64,
    /// The dispatch gate's last `Go` target for this head, written by the dispatch predicate
    /// and taken when the head leaves the queue. Only the actor touches it.
    gate_target: Cell<Option<WorkerWithDpRank>>,
    /// Optional dispatch-time backend priority from the dispatch gate's last `Go` answer.
    gate_backend_priority: Cell<Option<i32>>,
}

impl QueuedRequest {
    fn dispatch_head<'a>(&'a self, policy_class: &'a str) -> DispatchHead<'a> {
        dispatch_head_of(&self.request, policy_class, self.enqueue_at)
    }

    /// The affinity target admission selects under: the dispatch gate's last `Go` target
    /// unless the caller pinned a worker, else the request's own.
    fn affinity_target(&self) -> Option<WorkerAffinityTarget> {
        self.gate_target
            .get()
            .filter(|_| self.request.pinned_worker.is_none())
            .map(Into::into)
            .or(self.request.affinity_target)
    }
}

/// The view a dispatch gate is shown of `request` at the head of the `policy_class` queue,
/// queued at `queued_at`. The queue builds each head through it. `host` exports it for one
/// caller outside this crate, the `plugins::testing` harness of `dynamo-kv-router`, so that
/// a gate's test sees the head the queue builds; [`classify_inputs`] is exported for the
/// same harness. A routing host builds no head.
pub fn dispatch_head_of<'a>(
    request: &'a SchedulingRequest,
    policy_class: &'a str,
    queued_at: Instant,
) -> DispatchHead<'a> {
    dispatch_head(
        request_info_of(request, request.pinned_worker),
        policy_class,
        queued_at,
    )
}

/// The channel a capacity change wakes the actor on: the capacity channel when a class queues
/// on capacity, else the actor's wake channel once a dispatch gate is installed, since a held
/// gate head may be waiting for room. `None` when nothing waits on capacity.
fn capacity_wake<'a>(
    capacity_updates: &'a Option<Arc<CapacityUpdates>>,
    actor_wake: &'a Arc<CapacityUpdates>,
    dispatch_gate: &OnceLock<Arc<dyn DispatchGate>>,
) -> Option<&'a Arc<CapacityUpdates>> {
    capacity_updates
        .as_ref()
        .or_else(|| dispatch_gate.get().map(|_| actor_wake))
}

// Bounds the recheck delay before soft affinity can fall back after its target
// becomes overloaded, unavailable, or host-full; admission still needs capacity.
const AFFINITY_RECHECK_INTERVAL: Duration = Duration::from_millis(100);

/// Ranks the actor counted every write of, by its own bookings and releases, so a prepared
/// load can be brought up to date with them.
const ACTOR_WRITE_LOG: usize = 1024;

/// The ranks the actor's own bookings and releases changed, in order. Only the actor
/// writes or reads the ranks; callers read the count.
struct ActorWriteLog {
    /// Writes so far. Stored after each write's load and prompt updates, so a reader that
    /// loads it first sees every write it counts.
    count: Arc<AtomicU64>,
    ranks: Box<[Cell<WorkerWithDpRank>]>,
}

impl ActorWriteLog {
    fn new(count: Arc<AtomicU64>) -> Self {
        Self {
            count,
            ranks: (0..ACTOR_WRITE_LOG)
                .map(|_| Cell::new(WorkerWithDpRank::new(0, 0)))
                .collect(),
        }
    }

    /// Count a write to `worker`, once its load and prompt updates are done.
    fn record(&self, worker: WorkerWithDpRank) {
        let count = self.count.load(AtomicOrdering::Relaxed);
        self.ranks[count as usize % ACTOR_WRITE_LOG].set(worker);
        self.count.store(count + 1, AtomicOrdering::Release);
    }

    /// The rank of each write after the first `since`, or None when the log no longer
    /// holds them all.
    fn written_since(
        &self,
        since: u64,
    ) -> Option<impl ExactSizeIterator<Item = WorkerWithDpRank> + '_> {
        let count = self.count.load(AtomicOrdering::Relaxed);
        let written = usize::try_from(count.checked_sub(since)?).ok()?;
        (written <= ACTOR_WRITE_LOG).then(|| {
            (0..written)
                .map(move |write| self.ranks[(since as usize + write) % ACTOR_WRITE_LOG].get())
        })
    }
}

#[derive(Clone)]
struct QueueEligibility {
    overloaded: Option<OverloadedWorkerProvider>,
    available: Option<Arc<AvailableWorkerIds>>,
    exclusive: bool,
}

impl QueueEligibility {
    /// `affinity_target` is the one `request` selects under: its own, or for a queued head
    /// the dispatch gate's.
    #[allow(clippy::too_many_arguments)]
    fn with_refresh<C: WorkerConfigLike, R>(
        &self,
        request: &SchedulingRequest,
        affinity_target: Option<WorkerAffinityTarget>,
        workers: &watch::Receiver<HashMap<WorkerId, C>>,
        full_ranks: &FullRankCounts,
        selection: bool,
        refresh: Option<&crate::types::RequestEligibilityRefresh>,
        handle: impl FnOnce(
            &watch::Ref<'_, HashMap<WorkerId, C>>,
            RoutingEligibility<'_>,
            RoutingEligibility<'_>,
            Option<&Arc<WorkerIdSet>>,
            Option<&Arc<HashSet<WorkerId>>>,
        ) -> R,
    ) -> R {
        let available = match (refresh, self.available.as_ref()) {
            (None, provider) => provider.and_then(|ids| ids.get()),
            (Some(refresh), Some(provider)) => provider.refreshed(refresh),
            (Some(refresh), None) => crate::types::narrow_available_workers(None, refresh),
        };
        let exclusive = self.exclusive && affinity_target.is_some();
        let overloaded = if selection || exclusive {
            self.overloaded.as_ref().and_then(|provider| provider())
        } else {
            None
        };
        let workers = workers.borrow();
        let base = request
            .eligibility()
            .with_available_workers(available.as_deref());
        let mut eligibility = request
            .eligibility_with_overloaded(overloaded.as_deref())
            .with_available_workers(available.as_deref());
        if selection || exclusive {
            eligibility = eligibility.with_full_worker_ranks(full_ranks);
        }
        if self.exclusive
            && let Some(target) = affinity_target
            && eligibility.affinity_target_is_eligible(&workers, target)
        {
            eligibility = eligibility.with_affinity_target(target);
        }
        handle(
            &workers,
            eligibility,
            base,
            available.as_ref(),
            overloaded.as_ref(),
        )
    }

    fn lane(&self, request: &SchedulingRequest, lane_key: Option<LaneKey>) -> QueueLane {
        // The classifier's lane key wins, pinned or not: ThunderAgent keys by session, so a head
        // its gate holds, or a session bound to a full worker, blocks only that session.
        // Without a key the request takes its pinned or exclusively targeted worker's lane, or
        // the shared heap.
        if let Some(key) = lane_key {
            QueueLane::Keyed(key)
        } else if let Some(worker) = request.pinned_worker {
            QueueLane::Exact(worker)
        } else if self.exclusive
            && let Some(target) = request.affinity_target
        {
            QueueLane::Affinity(target)
        } else {
            QueueLane::Shared
        }
    }
}

/// What admission needs besides the request, for the direct and queued paths alike.
struct AdmissionContext {
    class_index: usize,
    /// When the request expires: checked again before selection and before booking or
    /// delivery.
    due_at: Option<Instant>,
    attempt_tx: Option<oneshot::Sender<AttemptId>>,
    lifecycle_transfer: Option<Arc<AdmissionLifecycleTransfer>>,
    eligibility_refresh: Option<crate::types::RequestEligibilityRefresh>,
    backend_priority: Option<i32>,
}

/// The host's reject thresholds as its provider reports them now, when any is configured.
fn reject_limits(provider: Option<&RejectThresholdsProvider>) -> Option<BusyThresholds> {
    provider
        .map(|provider| provider())
        .filter(BusyThresholds::is_configured)
}

/// Starts a pass over the ranks judged against `limits`: the counts to record full ranks
/// into, or None with the counts emptied when there is nothing to judge.
fn reset_full_ranks(
    counts: &mut FullRankCounts,
    limits: Option<BusyThresholds>,
) -> Option<&mut FullRankCounts> {
    match limits {
        Some(limits) => {
            counts.reset(limits);
            Some(counts)
        }
        None => {
            counts.clear();
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EngineMember {
    worker_id: WorkerId,
    dp_start: u32,
    dp_end: u32,
}

impl EngineMember {
    #[inline]
    fn covers(self, dp_rank: u32) -> bool {
        (self.dp_start..self.dp_end).contains(&dp_rank)
    }
}

/// Cached backend-engine membership derived from `workers_with_configs`.
///
/// Rebuilt when the worker configuration watch changes so admission fullness checks,
/// per-worker queue limits, and sibling capacity wakeups avoid rescanning the fleet or
/// allocating per call. Remains empty with zero heap allocations when no worker sets
/// [`WorkerConfigLike::engine_id`].
#[derive(Debug, Default)]
pub(super) struct EngineIndex {
    effective_engine_count: usize,
    worker_to_engine: FxHashMap<WorkerId, usize>,
    engines: Vec<Vec<EngineMember>>,
}

impl EngineIndex {
    pub(super) fn from_configs<C: WorkerConfigLike>(configs: &HashMap<WorkerId, C>) -> Self {
        let mut index = Self::default();
        index.rebuild(configs);
        index
    }

    pub(super) fn rebuild<C: WorkerConfigLike>(&mut self, configs: &HashMap<WorkerId, C>) {
        self.worker_to_engine.clear();
        self.engines.clear();
        let mut standalone = 0usize;
        let mut engine_ids: Option<FxHashMap<&str, usize>> = None;
        for (&worker_id, config) in configs {
            let Some(engine_id) = config.engine_id() else {
                standalone += 1;
                continue;
            };
            let ids = engine_ids.get_or_insert_with(FxHashMap::default);
            let engine_idx = *ids.entry(engine_id).or_insert_with(|| {
                let idx = self.engines.len();
                self.engines.push(Vec::new());
                idx
            });
            let dp_start = config.data_parallel_start_rank();
            let dp_end = dp_start.saturating_add(config.data_parallel_size());
            self.engines[engine_idx].push(EngineMember {
                worker_id,
                dp_start,
                dp_end,
            });
            self.worker_to_engine.insert(worker_id, engine_idx);
        }
        self.effective_engine_count = standalone + self.engines.len();
    }

    /// Number of distinct backend engines represented by the indexed configs.
    ///
    /// Discovered instances sharing the same [`WorkerConfigLike::engine_id`] (e.g. SGLang
    /// gateway children fronting one engine) count once; instances without an engine id
    /// each count individually.
    #[inline]
    pub(super) fn effective_engine_count(&self) -> usize {
        self.effective_engine_count
    }

    #[inline]
    fn members_for_worker(&self, worker_id: WorkerId) -> Option<&[EngineMember]> {
        if self.worker_to_engine.is_empty() {
            return None;
        }
        let &engine_idx = self.worker_to_engine.get(&worker_id)?;
        Some(&self.engines[engine_idx])
    }

    /// Sibling instances sharing `worker`'s backend engine and covering `worker.dp_rank`,
    /// excluding `worker` itself.
    #[inline]
    pub(super) fn siblings_for_rank(
        &self,
        worker: WorkerWithDpRank,
    ) -> impl Iterator<Item = WorkerWithDpRank> + '_ {
        self.members_for_worker(worker.worker_id)
            .into_iter()
            .flatten()
            .filter(move |member| {
                member.worker_id != worker.worker_id && member.covers(worker.dp_rank)
            })
            .map(move |member| WorkerWithDpRank::new(member.worker_id, worker.dp_rank))
    }
}

/// Sums booked load across all discovered instances that front the same `(engine_id, dp_rank)`.
///
/// Aggregates only the cached engine siblings when `engine_index` matches `configs`
/// (`Some`), falling back to scanning `configs` only when a concurrent config update
/// landed after the actor's last index refresh (`None`).
fn engine_rank_load<C: WorkerConfigLike>(
    worker_loads: &WorkerLoadReader<'_>,
    configs: &HashMap<WorkerId, C>,
    engine_index: Option<&EngineIndex>,
    worker: WorkerWithDpRank,
    engine_id: &str,
) -> WorkerLoadProjection {
    let mut total = WorkerLoadProjection::default();
    let accumulate = |total: &mut WorkerLoadProjection, worker_id: WorkerId| {
        if let Some(load) = worker_loads.get(WorkerWithDpRank::new(worker_id, worker.dp_rank)) {
            total.active_prefill_tokens = total
                .active_prefill_tokens
                .saturating_add(load.active_prefill_tokens);
            total.active_decode_blocks = total
                .active_decode_blocks
                .saturating_add(load.active_decode_blocks);
            total.active_requests = total.active_requests.saturating_add(load.active_requests);
            total.additional_active_blocks = total
                .additional_active_blocks
                .saturating_add(load.additional_active_blocks);
        }
    };

    if let Some(members) = engine_index.and_then(|index| index.members_for_worker(worker.worker_id))
    {
        for &member in members {
            if member.covers(worker.dp_rank) {
                accumulate(&mut total, member.worker_id);
            }
        }
        return total;
    }

    for (&worker_id, config) in configs {
        if config.engine_id() != Some(engine_id) {
            continue;
        }
        let dp_start = config.data_parallel_start_rank();
        let dp_end = dp_start.saturating_add(config.data_parallel_size());
        if (dp_start..dp_end).contains(&worker.dp_rank) {
            accumulate(&mut total, worker_id);
        }
    }
    total
}

/// Whether every eligible rank is past `limits`, judged on the same `LOAD` row worker
/// selection reads.
///
/// For instances sharing a [`WorkerConfigLike::engine_id`], booked load is summed across
/// every discovered instance of that `(engine_id, dp_rank)` and compared against one
/// engine's capacity.
fn all_eligible_workers_full<C: WorkerConfigLike>(
    worker_loads: &WorkerLoadReader<'_>,
    configs: &HashMap<WorkerId, C>,
    engine_index: Option<&EngineIndex>,
    limits: BusyThresholds,
    eligibility: RoutingEligibility<'_>,
) -> bool {
    let mut checked_any = false;
    let has_available = eligibility.any_eligible_worker_rank(configs, |worker, config| {
        checked_any = true;
        let capacity = WorkerCapacity::of(config);
        match config.engine_id() {
            Some(engine_id) => {
                let load = engine_rank_load(worker_loads, configs, engine_index, worker, engine_id);
                limits.has_room(&load, capacity)
            }
            None => {
                let load = WorkerLoadInput::from_observed(
                    worker_loads.get(worker),
                    WorkerLoadProjection::default,
                );
                limits.has_room(&load, capacity)
            }
        }
    });

    checked_any && !has_available
}

/// How [`SchedulerQueueActor::admit_one`] ended. Only an admitted request spends its DRR
/// charge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Admission {
    /// Booked, and the response was delivered.
    Booked,
    /// An untracked request's selection was delivered.
    Selected,
    /// Not admitted: the due time passed, the response was abandoned, or selection,
    /// booking, or delivery failed.
    Refused,
}

#[allow(clippy::large_enum_variant)]
enum AdmissionCommand {
    PolicyConfig {
        update: Option<RuntimePolicyUpdate>,
        response: oneshot::Sender<Result<RuntimePolicyConfig, RuntimePolicyError>>,
    },
    Enqueue {
        ingress_priority: Option<i32>,
        request: SchedulingRequest,
        eligibility_refresh: Option<crate::types::RequestEligibilityRefresh>,
        attempt_tx: Option<oneshot::Sender<AttemptId>>,
        block_hashes: Option<Vec<LocalBlockHash>>,
        prepared: Option<Box<PreparedAdmission>>,
        queue_metadata: QueueMetadata,
        lease: Option<Box<RequestLifecycleLease>>,
        ack_tx: oneshot::Sender<Option<Box<RequestLifecycleLease>>>,
    },
    SelectWithoutAdmission {
        request: SchedulingRequest,
        eligibility_refresh: Option<crate::types::RequestEligibilityRefresh>,
        resp_tx: oneshot::Sender<Result<AdvisorySchedulingResponse, KvSchedulerError>>,
    },
    Update {
        ack_tx: oneshot::Sender<()>,
    },
    Cleanup,
}

/// Control handle for the policy owned by one scheduler actor. Updates do not replace the
/// scheduler, its queued requests, or active bookings. A stopped actor rejects further operations.
pub struct RuntimePolicyControl {
    tx: mpsc::WeakSender<AdmissionCommand>,
}

impl RuntimePolicyControl {
    pub async fn get(&self) -> Result<RuntimePolicyConfig, RuntimePolicyError> {
        self.request(None).await
    }

    pub async fn update(
        &self,
        update: RuntimePolicyUpdate,
    ) -> Result<RuntimePolicyConfig, RuntimePolicyError> {
        self.request(Some(update)).await
    }

    async fn request(
        &self,
        update: Option<RuntimePolicyUpdate>,
    ) -> Result<RuntimePolicyConfig, RuntimePolicyError> {
        let (response, receiver) = oneshot::channel();
        let sender = self.tx.upgrade().ok_or(RuntimePolicyError::Unavailable)?;
        sender
            .send(AdmissionCommand::PolicyConfig { update, response })
            .await
            .map_err(|_| RuntimePolicyError::Unavailable)?;
        drop(sender);
        receiver
            .await
            .map_err(|_| RuntimePolicyError::Unavailable)?
    }
}

/// The actor's end of the admission channel. Commands leave the channel a batch at a time
/// and are handed out in arrival order.
struct CommandInbox {
    rx: mpsc::Receiver<AdmissionCommand>,
    /// Taken from `rx` and not yet handed out, newest first.
    batch: Vec<AdmissionCommand>,
}

impl CommandInbox {
    fn new(rx: mpsc::Receiver<AdmissionCommand>) -> Self {
        Self {
            rx,
            batch: Vec::with_capacity(ADMISSION_BATCH),
        }
    }

    /// `None` once the channel is closed and drained. Cancel safe: a batch is only taken by
    /// a receive that completes.
    async fn next(&mut self) -> Option<AdmissionCommand> {
        if self.batch.is_empty() {
            self.rx.recv_many(&mut self.batch, ADMISSION_BATCH).await;
            self.batch.reverse();
        }
        self.batch.pop()
    }

    /// No command is waiting, taken or still in the channel.
    fn is_empty(&self) -> bool {
        self.batch.is_empty() && self.rx.is_empty()
    }
}

struct SchedulerQueueActor<P: SequencePublisher, C: WorkerConfigLike, Sel: WorkerSelector<C>> {
    commands: CommandInbox,
    pending: PolicyQueue<QueuedRequest>,
    cleanup: Arc<AdmissionCleanup>,
    capacity_updates: Arc<CapacityUpdates>,
    capacity_workers: FxHashSet<WorkerWithDpRank>,
    profile: Arc<PolicyProfile>,
    class_counters: Arc<Vec<ClassQueueCounters>>,
    slots: ActorSlots<P>,
    workers_with_configs: watch::Receiver<HashMap<WorkerId, C>>,
    /// Cached backend-engine membership derived from `workers_with_configs`; rebuilt
    /// alongside `workers_generation` whenever the configuration watch updates.
    engine_index: EngineIndex,
    /// Advanced when the actor observes a configuration change; see `PreparedAdmission`.
    workers_generation: Arc<AtomicU64>,
    /// Current preparer, republished after a runtime policy update.
    candidate_preparer: Arc<ArcSwapOption<CandidatePreparer>>,
    /// The current turn and the rows prepared for the request enqueued in it.
    turn_prepared: TurnPrepared,
    projected_loads: FxHashMap<WorkerWithDpRank, WorkerLoadProjection>,
    /// Ranks the current request's load projection found past the host's reject thresholds,
    /// counted per worker. Refilled by `with_projected_loads`; empty while nothing is full.
    full_ranks: FullRankCounts,
    gate_full_ranks: FullRankCounts,
    /// Per class, within one dispatch pass: whether an unconstrained head, one with no pin,
    /// allowed set, LoRA, or exclusive target, has an eligible rank with room. Every such head
    /// in a class gets the same answer, so a capacity change walks the ranks once per class
    /// rather than once per blocked lane.
    class_room: Vec<Option<bool>>,
    /// Scratch for the ranks re-read in a prepared load.
    reread_ranks: Vec<WorkerWithDpRank>,
    block_size: u32,
    selector: Sel,
    prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
    /// Refreshes the overlap scores of heads that waited long; `None` when the queue has no
    /// refresher or the refresh is disabled.
    head_refresher: Option<HeadRefresher>,
    eligibility: QueueEligibility,
    non_max_overlap_selection_observer: Arc<OnceLock<NonMaxOverlapSelectionObserver>>,
    /// Per-candidate cost capture for admitted selections, installed once by the host.
    selection_trace: Arc<OnceLock<SelectionTraceSpec>>,
    /// The partition's live resident block counts, installed once by the host for a policy
    /// that declared RESIDENT_BLOCKS.
    resident_blocks: Arc<OnceLock<ResidentBlockCountsHandle>>,
    reject_thresholds: Option<RejectThresholdsProvider>,
    /// The request classifier's dispatch gate, installed once by the host.
    dispatch_gate: Arc<OnceLock<Arc<dyn DispatchGate>>>,
    /// Earliest recheck a held head asked for; cleared when its timer fires.
    gate_recheck_at: Option<Instant>,
}

/// Queue that gates scheduling requests behind a capacity check.
/// When all workers exceed `threshold_frac` utilisation the request is parked in `pending`.
/// When capacity frees up (`update()`), pending requests are scheduled in priority order.
/// If queueing is disabled (threshold_frac is None), requests are scheduled immediately.
pub struct SchedulerQueue<
    P: SequencePublisher,
    C: WorkerConfigLike,
    Sel: WorkerSelector<C> = super::selector::WorkerSelectionPolicy,
    RF: OverlapScoresRefresh = NoopOverlapScoresRefresh,
> {
    admission_tx: mpsc::Sender<AdmissionCommand>,
    runtime_policy: Arc<RuntimePolicyControl>,
    cleanup: Arc<AdmissionCleanup>,
    capacity_updates: Option<Arc<CapacityUpdates>>,
    direct_release: DirectBookingRelease,
    /// Per class, what the actor received and rejected.
    class_counters: Arc<Vec<ClassQueueCounters>>,
    /// Per class, what is parked in the pending queue, published by the queue itself.
    pending_stats: Box<[Arc<SharedQueueStats>]>,
    workers_with_configs: watch::Receiver<HashMap<WorkerId, C>>,
    workers_generation: Arc<AtomicU64>,
    candidate_preparer: Arc<ArcSwapOption<CandidatePreparer>>,
    block_size: u32,
    profile: Arc<PolicyProfile>,
    start_time: Instant,
    eligibility: QueueEligibility,
    supports_overlap_refresh: bool,
    non_max_overlap_selection_observer: Arc<OnceLock<NonMaxOverlapSelectionObserver>>,
    /// Per-candidate cost capture for admitted selections, installed once by the host.
    selection_trace: Arc<OnceLock<SelectionTraceSpec>>,
    /// The partition's live resident block counts, installed once by the host for a policy
    /// that declared RESIDENT_BLOCKS.
    resident_blocks: Arc<OnceLock<ResidentBlockCountsHandle>>,
    reject_thresholds: Option<RejectThresholdsProvider>,
    /// Read by callers to project their request's load before the actor selects.
    slots: Arc<ActiveSequencesMultiWorker<P>>,
    /// The actor's write count; see `ActorWriteLog`.
    actor_writes: Arc<AtomicU64>,
    load_maps: Arc<LoadMapPool>,
    dispatch_gate: Arc<OnceLock<Arc<dyn DispatchGate>>>,
    /// The handle the dispatch gate wakes this queue through. Owned here so that the wake
    /// ends with the queue.
    dispatch_recheck: OnceLock<DispatchRecheck>,
    /// Wakes the actor for a full lane recheck, whether or not any class queues.
    actor_wake: Arc<CapacityUpdates>,
    #[allow(clippy::type_complexity)]
    // Covariant type markers, without ownership or auto-trait bounds.
    // TODO(1.10): `RF` is only a marker since the actor holds the refresher as a trait
    // object. Drop the parameter when `dynamo_kv_router::compat` stops re-exporting this type.
    _marker: PhantomData<fn() -> (P, C, Sel, RF)>,
}

impl<
    P: SequencePublisher + 'static,
    C: WorkerConfigLike + Send + Sync + 'static,
    Sel: WorkerSelector<C> + Send + 'static,
    RF: OverlapScoresRefresh + Send + Sync + 'static,
> SchedulerQueue<P, C, Sel, RF>
{
    /// The policy profile this queue admits under, for tests.
    #[cfg(any(test, feature = "testing"))]
    pub fn profile(&self) -> &PolicyProfile {
        &self.profile
    }

    /// Hold every admission permit until the returned guard drops, for tests that prove
    /// capacity progress needs no space in the command channel.
    #[cfg(any(test, feature = "testing"))]
    pub async fn hold_admission_permits(&self) -> impl Drop + '_ {
        self.admission_tx
            .reserve_many(self.admission_tx.max_capacity())
            .await
            .expect("admission channel open")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        slots: Arc<ActiveSequencesMultiWorker<P>>,
        workers_with_configs: watch::Receiver<HashMap<WorkerId, C>>,
        profile: PolicyProfile,
        block_size: u32,
        selector: Sel,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        overlap_scores_refresh: Option<Arc<RF>>,
        overloaded_worker_provider: Option<OverloadedWorkerProvider>,
        available_worker_provider: Option<WorkerAvailabilityProvider>,
        reject_thresholds: Option<RejectThresholdsProvider>,
    ) -> Self {
        Self::new_with_capacity(
            slots,
            workers_with_configs,
            profile,
            block_size,
            selector,
            prefill_load_estimator,
            overlap_scores_refresh,
            overloaded_worker_provider,
            available_worker_provider,
            reject_thresholds,
            ADMISSION_CHANNEL_CAPACITY,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_capacity(
        slots: Arc<ActiveSequencesMultiWorker<P>>,
        workers_with_configs: watch::Receiver<HashMap<WorkerId, C>>,
        profile: PolicyProfile,
        block_size: u32,
        selector: Sel,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        overlap_scores_refresh: Option<Arc<RF>>,
        overloaded_worker_provider: Option<OverloadedWorkerProvider>,
        available_worker_provider: Option<WorkerAvailabilityProvider>,
        reject_thresholds: Option<RejectThresholdsProvider>,
        admission_channel_capacity: usize,
    ) -> Self {
        let profile = Arc::new(profile);
        let pending = PolicyQueue::with_class_budget_expiry(&profile);
        let pending_stats = pending.shared_stats();
        let queueing_enabled = profile
            .classes()
            .iter()
            .any(PolicyClassConfig::queueing_enabled);
        for class in profile.classes() {
            tracing::info!(
                policy_class = class.name,
                queue_policy = %class.queue_policy,
                quantum = class.quantum,
                prefill_busy_threshold = ?class.busy_thresholds.prefill_busy_threshold(),
                prefill_busy_threshold_frac = ?class.busy_thresholds.prefill_busy_threshold_frac(),
                "Router policy class configured"
            );
        }
        let overlap_refresh_after = if overlap_scores_refresh.is_some() {
            let configured = read_overlap_refresh_after();
            match configured {
                Some(d) => tracing::info!(
                    "Router queue overlap-score refresh enabled after {:.1}s wait",
                    d.as_secs_f64()
                ),
                None => tracing::info!(
                    "Router queue overlap-score refresh disabled via DYN_ROUTER_OVERLAP_REFRESH_AFTER_SECS"
                ),
            }
            configured
        } else {
            None
        };
        let class_counters = Arc::new(
            profile
                .classes()
                .iter()
                .map(|_| ClassQueueCounters::default())
                .collect(),
        );
        let (admission_tx, admission_rx) = mpsc::channel(admission_channel_capacity);
        let runtime_policy = Arc::new(RuntimePolicyControl {
            tx: admission_tx.downgrade(),
        });
        let cleanup = Arc::new(AdmissionCleanup::default());
        let non_max_overlap_selection_observer = Arc::new(OnceLock::new());
        let selection_trace = Arc::new(OnceLock::new());
        let resident_blocks = Arc::new(OnceLock::new());
        let dispatch_gate = Arc::new(OnceLock::new());
        let start_time = Instant::now();
        // The actor always listens for wakes: a dispatch gate installed later holds heads even
        // when no class queues on capacity, and its rechecks arrive here. Capacity changes
        // wake it when a class queues on them or a gate is installed.
        let actor_wake = Arc::new(CapacityUpdates::new());
        let capacity_updates = queueing_enabled.then(|| Arc::clone(&actor_wake));
        let direct_release: DirectBookingRelease = {
            let slots = Arc::clone(&slots);
            let capacity_updates = capacity_updates.clone();
            let actor_wake = Arc::clone(&actor_wake);
            let dispatch_gate = Arc::clone(&dispatch_gate);
            Arc::new(move |booking, release| {
                let SchedulerBookingDescriptor {
                    request_id,
                    worker,
                    attempt_id,
                } = booking;
                let now = Instant::now();
                let outcome = match release {
                    Release::Free => {
                        slots.free_if_booking(request_id, *worker, *attempt_id, now)?
                    }
                    Release::Expire => {
                        slots.expire_if_booking(request_id, *worker, *attempt_id, now)?
                    }
                };
                if outcome.is_applied()
                    && let Some(updates) =
                        capacity_wake(&capacity_updates, &actor_wake, &dispatch_gate)
                {
                    updates.record(Some(*worker));
                }
                Ok(())
            })
        };
        let eligibility = QueueEligibility {
            overloaded: overloaded_worker_provider,
            available: available_worker_provider
                .map(|provider| Arc::new(AvailableWorkerIds::new(provider))),
            exclusive: selector.uses_exclusive_affinity_target(),
        };
        let workers_generation = Arc::new(AtomicU64::new(0));
        let candidate_preparer = Arc::new(ArcSwapOption::from(
            selector.candidate_preparer().map(Arc::new),
        ));
        let actor_writes = Arc::new(AtomicU64::new(0));
        let load_maps = Arc::new(LoadMapPool::new(LOAD_MAPS));
        let caller_slots = Arc::clone(&slots);
        let actor_workers = workers_with_configs.clone();
        let engine_index = EngineIndex::from_configs(&actor_workers.borrow());
        let actor = SchedulerQueueActor {
            commands: CommandInbox::new(admission_rx),
            pending,
            cleanup: Arc::clone(&cleanup),
            capacity_updates: Arc::clone(&actor_wake),
            capacity_workers: FxHashSet::default(),
            profile: Arc::clone(&profile),
            class_counters: Arc::clone(&class_counters),
            slots: ActorSlots::new(slots, Arc::clone(&actor_writes)),
            workers_with_configs: actor_workers,
            engine_index,
            workers_generation: Arc::clone(&workers_generation),
            candidate_preparer: Arc::clone(&candidate_preparer),
            turn_prepared: TurnPrepared::default(),
            projected_loads: FxHashMap::default(),
            full_ranks: FullRankCounts::default(),
            gate_full_ranks: FullRankCounts::default(),
            class_room: Vec::new(),
            reread_ranks: Vec::new(),
            block_size,
            selector,
            prefill_load_estimator,
            head_refresher: overlap_scores_refresh.zip(overlap_refresh_after).map(
                |(refresher, after)| {
                    HeadRefresher::new(refresher, after, Arc::clone(&actor_wake), block_size)
                },
            ),
            eligibility: eligibility.clone(),
            non_max_overlap_selection_observer: Arc::clone(&non_max_overlap_selection_observer),
            selection_trace: Arc::clone(&selection_trace),
            resident_blocks: Arc::clone(&resident_blocks),
            reject_thresholds: reject_thresholds.clone(),
            dispatch_gate: Arc::clone(&dispatch_gate),
            gate_recheck_at: None,
        };
        tokio::spawn(actor.run());
        Self {
            admission_tx,
            runtime_policy,
            cleanup,
            capacity_updates,
            direct_release,
            class_counters,
            pending_stats,
            workers_with_configs,
            workers_generation,
            candidate_preparer,
            block_size,
            profile,
            start_time,
            eligibility,
            supports_overlap_refresh: overlap_refresh_after.is_some(),
            non_max_overlap_selection_observer,
            selection_trace,
            resident_blocks,
            reject_thresholds,
            slots: caller_slots,
            actor_writes,
            load_maps,
            dispatch_gate,
            dispatch_recheck: OnceLock::new(),
            actor_wake,
            _marker: PhantomData,
        }
    }

    /// Install the observer for admitted selections that sacrifice KV overlap.
    ///
    /// Returns `false` when an observer is already installed.
    pub fn set_non_max_overlap_selection_observer(
        &self,
        observer: NonMaxOverlapSelectionObserver,
    ) -> bool {
        self.non_max_overlap_selection_observer
            .set(observer)
            .is_ok()
    }

    /// Install the request classifier's dispatch gate. Returns `None` when one is already
    /// installed. The gate is asked about every queued head. The returned recheck handle wakes
    /// the actor to re-ask every blocked lane, the ones the gate holds included; the caller
    /// connects it to the gate. A class with a zero queue limit never queues, so its requests
    /// are admitted without asking the gate; the classifier sees them at `Sent`.
    pub(crate) fn install_dispatch_gate(
        &self,
        gate: Arc<dyn DispatchGate>,
    ) -> Option<&DispatchRecheck> {
        if self.dispatch_gate.set(gate).is_err() {
            return None;
        }
        let wake = Arc::clone(&self.actor_wake);
        Some(
            self.dispatch_recheck
                .get_or_init(|| DispatchRecheck::new(Arc::new(move || wake.record_gate()))),
        )
    }

    /// Install per-candidate cost capture for admitted selections.
    ///
    /// Returns `false` when a spec is already installed.
    pub fn set_selection_trace(&self, spec: SelectionTraceSpec) -> bool {
        self.selection_trace.set(spec).is_ok()
    }

    /// Lend the partition's live resident block counts to every selection, for a policy that
    /// declared `WorkerInputs::RESIDENT_BLOCKS`.
    ///
    /// Returns `false` when counts are already installed.
    pub fn set_resident_block_counts(&self, counts: ResidentBlockCountsHandle) -> bool {
        self.resident_blocks.set(counts).is_ok()
    }

    /// Enqueue a new request through the router-owned policy queue.
    ///
    /// Every request enters the policy queue and the actor drains the ready
    /// backlog in the same turn, so an uncontended request is admitted before
    /// the enqueue acknowledgement returns. Two direct-admission carve-outs
    /// bypass the queue: classes with any zero per-worker limit (which can
    /// never hold a queued entry) and windows with zero discovered workers
    /// (so selection reports `NoEndpoints` instead of a scaled-to-zero
    /// queue-limit rejection).
    pub async fn enqueue(&self, request: SchedulingRequest) {
        self.enqueue_with_block_hashes(request, None).await;
    }

    pub async fn enqueue_with_block_hashes(
        &self,
        request: SchedulingRequest,
        block_hashes: Option<Vec<LocalBlockHash>>,
    ) {
        let _ = self
            .enqueue_with_block_hashes_and_lease(request, block_hashes, None)
            .await;
    }

    pub(crate) async fn enqueue_with_block_hashes_and_lease(
        &self,
        request: SchedulingRequest,
        block_hashes: Option<Vec<LocalBlockHash>>,
        lease: Option<Box<RequestLifecycleLease>>,
    ) -> Option<Box<RequestLifecycleLease>> {
        self.enqueue_admitted_with_block_hashes_and_lease(
            request,
            block_hashes,
            lease,
            None,
            None,
            Instant::now(),
        )
        .await
    }

    pub async fn enqueue_admitted_with_block_hashes_and_lease(
        &self,
        request: SchedulingRequest,
        block_hashes: Option<Vec<LocalBlockHash>>,
        lease: Option<Box<RequestLifecycleLease>>,
        attempt_tx: Option<oneshot::Sender<AttemptId>>,
        classified_request: Option<ClassifyRequest>,
        ingress_at: Instant,
    ) -> Option<Box<RequestLifecycleLease>> {
        self.enqueue_with_refresh(
            request,
            block_hashes,
            lease,
            attempt_tx,
            classified_request,
            ingress_at,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn enqueue_with_refresh(
        &self,
        mut request: SchedulingRequest,
        block_hashes: Option<Vec<LocalBlockHash>>,
        lease: Option<Box<RequestLifecycleLease>>,
        attempt_tx: Option<oneshot::Sender<AttemptId>>,
        classified_request: Option<ClassifyRequest>,
        ingress_at: Instant,
        eligibility_refresh: Option<crate::types::RequestEligibilityRefresh>,
    ) -> Option<Box<RequestLifecycleLease>> {
        if self.capacity_updates.is_some()
            && lease.is_none()
            && request.mode.lifecycle_request_id().is_some()
        {
            request.respond(Err(KvSchedulerError::BookingFailed(
                "admission-managed requests must be scheduled through LocalScheduler".to_string(),
            )));
            return None;
        }

        let ingress_priority = classified_request
            .as_ref()
            .and_then(ClassifyRequest::backend_priority);
        let queue_metadata = match classified_request {
            Some(classified) => self.validate_classification_with_refresh(
                &mut request,
                classified,
                ingress_at,
                eligibility_refresh.as_ref(),
            ),
            None => self.default_queue_metadata_with_refresh(
                &request,
                ingress_at,
                eligibility_refresh.as_ref(),
            ),
        };
        let queue_metadata = match queue_metadata {
            Ok(metadata) => metadata,
            Err(error) => {
                request.respond(Err(error));
                return None;
            }
        };

        let eligibility = request.eligibility();

        if let Err(error) = eligibility.validate_pinned_worker_allowed() {
            request.respond(Err(error));
            return None;
        }

        let Ok(slot) = self.admission_tx.reserve().await else {
            request.respond(Err(KvSchedulerError::SubscriberShutdown));
            return None;
        };
        let prepared = self.prepare_candidates(&request, eligibility_refresh.as_ref());
        let (ack_tx, ack_rx) = oneshot::channel();
        slot.send(AdmissionCommand::Enqueue {
            ingress_priority,
            request,
            eligibility_refresh,
            attempt_tx,
            // Kept only by a queue that refreshes overlap after a long wait.
            block_hashes: block_hashes
                .filter(|hashes| self.supports_overlap_refresh && !hashes.is_empty()),
            prepared,
            queue_metadata,
            lease,
            ack_tx,
        });

        match ack_rx.await {
            Ok(lease) => lease,
            Err(_) => {
                tracing::warn!("scheduler queue actor dropped enqueue acknowledgement");
                None
            }
        }
    }

    /// Build the classifier's input and the rows for its declared worker inputs, through
    /// [`classify_inputs`], over the workers this queue's eligibility admits.
    pub fn build_classify_request(
        &self,
        request: &SchedulingRequest,
        ingress_at: Instant,
        worker_inputs: WorkerInputs,
    ) -> (ClassifyRequest, WorkerInputRows) {
        self.build_classify_request_with_refresh(request, ingress_at, worker_inputs, None)
    }

    pub(crate) fn build_classify_request_with_refresh(
        &self,
        request: &SchedulingRequest,
        ingress_at: Instant,
        worker_inputs: WorkerInputs,
        eligibility_refresh: Option<&crate::types::RequestEligibilityRefresh>,
    ) -> (ClassifyRequest, WorkerInputRows) {
        self.with_queue_eligibility(
            request,
            eligibility_refresh,
            |workers, eligibility, base| {
                let reject_thresholds = self
                    .reject_thresholds
                    .as_ref()
                    .map(|provider| provider())
                    .unwrap_or_default();
                classify_inputs(
                    workers,
                    request,
                    eligibility,
                    base,
                    ingress_at,
                    reject_thresholds,
                    worker_inputs,
                )
            },
        )
    }

    fn with_queue_eligibility<R>(
        &self,
        request: &SchedulingRequest,
        eligibility_refresh: Option<&crate::types::RequestEligibilityRefresh>,
        handle: impl FnOnce(&HashMap<WorkerId, C>, RoutingEligibility<'_>, RoutingEligibility<'_>) -> R,
    ) -> R {
        let mut full_ranks = FullRankCounts::default();
        if self.eligibility.exclusive
            && request.affinity_target.is_some()
            && !request.overlap.effective_cached_tokens.is_empty()
            && let Some(limits) = reject_limits(self.reject_thresholds.as_ref())
        {
            full_ranks.reset(limits);
            self.slots
                .record_full_worker_ranks_at(Instant::now(), &mut full_ranks);
        }
        self.eligibility.with_refresh(
            request,
            request.affinity_target,
            &self.workers_with_configs,
            &full_ranks,
            false,
            eligibility_refresh,
            |workers, eligibility, base, _, _| handle(workers, eligibility, base),
        )
    }

    fn default_queue_metadata_with_refresh(
        &self,
        request: &SchedulingRequest,
        ingress_at: Instant,
        eligibility_refresh: Option<&crate::types::RequestEligibilityRefresh>,
    ) -> Result<QueueMetadata, KvSchedulerError> {
        let class_index = self
            .profile
            .resolve_class_index(request.policy_class.as_deref())?;
        Ok(self.queue_metadata(request, class_index, ingress_at, eligibility_refresh))
    }

    fn queue_metadata(
        &self,
        request: &SchedulingRequest,
        class_index: usize,
        ingress_at: Instant,
        eligibility_refresh: Option<&crate::types::RequestEligibilityRefresh>,
    ) -> QueueMetadata {
        let cached_tokens =
            self.with_queue_eligibility(request, eligibility_refresh, |workers, eligibility, _| {
                SchedulingContext::new(request, workers)
                    .with_eligibility(eligibility)
                    .best_cached_tokens()
            });
        let snapshot = QueueSnapshot::new(request.isl_tokens, cached_tokens);
        QueueMetadata {
            class_index,
            snapshot,
            due_at: None,
            // The final class's budget counts from the original router ingress, so classifier
            // and channel waits spend it; an explicit deadline set later takes precedence.
            class_due_at: self.profile.class(class_index).slo_ttft_due_at(ingress_at),
            // "Arrival" is the router ingress time, stamped before the
            // admission channel — one basis for classified and unclassified
            // requests alike, so time spent in a classifier does not reorder
            // FCFS/LCFS. Two racing callers can still enqueue in the opposite
            // order of their offsets; `enqueue_seq` stays the authoritative
            // FCFS tiebreak for same-score entries.
            arrival_offset_secs: ingress_at
                .saturating_duration_since(self.start_time)
                .as_secs_f64(),
            // The classifier's lane key, applied by `validate_classification`.
            lane_key: None,
        }
    }

    pub fn validate_classification(
        &self,
        request: &mut SchedulingRequest,
        classified_request: ClassifyRequest,
        ingress_at: Instant,
    ) -> Result<QueueMetadata, KvSchedulerError> {
        self.validate_classification_with_refresh(request, classified_request, ingress_at, None)
    }

    fn validate_classification_with_refresh(
        &self,
        request: &mut SchedulingRequest,
        classified_request: ClassifyRequest,
        ingress_at: Instant,
        eligibility_refresh: Option<&crate::types::RequestEligibilityRefresh>,
    ) -> Result<QueueMetadata, KvSchedulerError> {
        let ClassificationOverrides {
            policy_class,
            lane_key,
            due_at,
            scheduling_cost_tokens,
            worker_selection_target,
            // Carried into admission separately from queue placement.
            backend_priority: _,
        } = classified_request.into_queue_inputs();

        if scheduling_cost_tokens == Some(0) {
            return Err(KvSchedulerError::InvalidClassificationMetadata(
                "scheduling cost must be greater than zero".to_string(),
            ));
        }
        // An already-expired `due_at` is not validated here: the actor is the
        // single deadline authority and rejects it at enqueue on its own clock.

        // Hard pins must not acquire a conflicting soft target. Apply a permitted
        // override before recomputing cache eligibility for the resulting target.
        if request.pinned_worker.is_none()
            && let Some(target) = worker_selection_target
        {
            request.affinity_target = target;
        }

        // Queue inputs are recomputed from the current workers, exactly as the
        // default path computes them: worker state may have changed while the
        // classification was pending, and only explicit overrides survive. The
        // class entering the queue is the classifier's override, if it set one,
        // otherwise the request's own class.
        let class_index = match policy_class {
            Some(policy_class) => self
                .profile
                .resolve_class_index_strict(&policy_class)
                .ok_or_else(|| {
                    KvSchedulerError::InvalidClassificationMetadata(format!(
                        "unknown policy class {policy_class:?}"
                    ))
                })?,
            None => self
                .profile
                .resolve_class_index(request.policy_class.as_deref())?,
        };
        let mut metadata =
            self.queue_metadata(request, class_index, ingress_at, eligibility_refresh);
        if let Some(cost) = scheduling_cost_tokens {
            metadata.snapshot.scheduling_cost_tokens = cost;
        }
        metadata.due_at = due_at;
        metadata.lane_key = lane_key;
        Ok(metadata)
    }

    /// Select a worker from current scheduler state without entering admission.
    ///
    /// Both probes and selections used to route without tracking can bypass the
    /// queue and leave scheduler capacity unchanged.
    pub async fn select_without_admission(
        &self,
        request: SchedulingRequest,
    ) -> Result<AdvisorySchedulingResponse, KvSchedulerError> {
        self.select_without_admission_with_refresh(request, None)
            .await
    }

    pub(crate) async fn select_without_admission_with_refresh(
        &self,
        request: SchedulingRequest,
        eligibility_refresh: Option<crate::types::RequestEligibilityRefresh>,
    ) -> Result<AdvisorySchedulingResponse, KvSchedulerError> {
        request.eligibility().validate_pinned_worker_allowed()?;

        let (resp_tx, resp_rx) = oneshot::channel();
        let command = AdmissionCommand::SelectWithoutAdmission {
            request,
            eligibility_refresh,
            resp_tx,
        };
        if self.admission_tx.send(command).await.is_err() {
            return Err(KvSchedulerError::SubscriberShutdown);
        }

        resp_rx
            .await
            .map_err(|_| KvSchedulerError::SubscriberShutdown)?
    }

    /// Wait for a full admission recheck when a class queues on capacity or a dispatch gate is
    /// installed, and the actor is running. Otherwise nothing can be held: return immediately
    /// without an admission barrier.
    pub async fn update(&self) {
        if self.capacity_updates.is_none() && self.dispatch_gate.get().is_none() {
            return;
        }

        let _ = self.admission_barrier().await;
    }

    /// Process previously submitted admission commands and recheck ready work.
    ///
    /// Unlike [`Self::update`], this waits for the actor even when queueing is
    /// disabled. It does not wait for capacity-blocked requests to be admitted,
    /// for ready work behind an overlap refresh that is still running, or
    /// submit scheduling futures that the caller has not polled yet.
    /// Returns an error if the actor stops before acknowledging the barrier.
    pub async fn admission_barrier(&self) -> Result<(), KvSchedulerError> {
        let (ack_tx, ack_rx) = oneshot::channel();
        self.admission_tx
            .send(AdmissionCommand::Update { ack_tx })
            .await
            .map_err(|_| KvSchedulerError::SubscriberShutdown)?;
        ack_rx
            .await
            .map_err(|_| KvSchedulerError::SubscriberShutdown)
    }

    pub fn policy_control(&self) -> &Arc<RuntimePolicyControl> {
        &self.runtime_policy
    }

    /// Notify pending admission after the authoritative mutation is complete.
    pub fn capacity_changed(&self, worker: Option<WorkerWithDpRank>) {
        if let Some(updates) = capacity_wake(
            &self.capacity_updates,
            &self.actor_wake,
            &self.dispatch_gate,
        ) {
            updates.record(worker);
        }
    }

    pub(crate) fn ensure_running(&self) -> Result<(), KvSchedulerError> {
        if self.admission_tx.is_closed() {
            Err(KvSchedulerError::SubscriberShutdown)
        } else {
            Ok(())
        }
    }

    /// Number of requests currently parked in the pending queue (lock-free).
    pub fn pending_count(&self) -> usize {
        self.pending_stats
            .iter()
            .map(|stats| stats.requests())
            .sum()
    }

    /// Sum of `isl_tokens` for requests currently parked in the pending queue (lock-free).
    pub fn pending_isl_tokens(&self) -> usize {
        self.pending_stats
            .iter()
            .map(|stats| stats.raw_isl_tokens())
            .sum()
    }

    pub fn class_queue_stats(&self, class_index: usize) -> Option<ClassQueueStats> {
        let counters = self.class_counters.get(class_index)?;
        let pending = self.pending_stats.get(class_index)?.load();
        Some(ClassQueueStats {
            pending_count: pending.requests,
            pending_isl_tokens: pending.raw_isl_tokens,
            pending_cached_tokens: pending.cached_tokens,
            received_total: counters.received_total.load(AtomicOrdering::Relaxed),
            rejected_due_time_passed_total: counters
                .rejected_due_time_passed_total
                .load(AtomicOrdering::Relaxed),
            rejected_queue_size_exceeded_total: counters
                .rejected_queue_size_exceeded_total
                .load(AtomicOrdering::Relaxed),
        })
    }
}

/// Build the request a classifier reads and the rows for its declared worker inputs from one
/// scheduling request, so the two agree: the request's pin is the pin that narrows the rows,
/// and its cached tokens are the best that an eligible worker holds. Uses
/// `request.isl_tokens`, the routing-token basis the queue's bucketing, limits, and DRR cost
/// already use, so a pass-through classifier is behavior-identical to no classifier.
///
/// `eligibility` decides which workers count toward the cached tokens; `base` decides which
/// ranks the rows hold. The queue passes its own two views; a caller with one view passes it
/// twice.
pub fn classify_inputs<C: WorkerConfigLike>(
    workers: &HashMap<WorkerId, C>,
    request: &SchedulingRequest,
    eligibility: RoutingEligibility<'_>,
    base: RoutingEligibility<'_>,
    ingress_at: Instant,
    reject_thresholds: BusyThresholds,
    worker_inputs: WorkerInputs,
) -> (ClassifyRequest, WorkerInputRows) {
    let cached_tokens = SchedulingContext::new(request, workers)
        .with_eligibility(eligibility)
        .best_cached_tokens();
    let mut classification =
        ClassifyRequest::with_timing(request.isl_tokens, cached_tokens, ingress_at)
            .with_pinned_worker(request.pinned_worker)
            .with_caller_hints(request.caller_hints)
            .with_sequence_hashes(request.token_seq.as_deref())
            .with_busy_thresholds(reject_thresholds);
    if let Some(request_id) = request.mode.request_id() {
        classification = classification.with_request_id(request_id);
    }
    if let Some(policy_class) = request.policy_class.as_deref() {
        classification = classification.with_initial_policy_class(policy_class);
    }
    if let Some(session_context) = request.session_context.clone() {
        classification = classification.with_session_context(session_context);
    }
    let rows = if worker_inputs == WorkerInputs::NONE {
        WorkerInputRows::empty()
    } else {
        worker_input_rows(workers, request, base, worker_inputs)
    };
    (classification, rows)
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use std::sync::{Arc, Condvar, Mutex as StdMutex};

    use std::time::Duration;

    use async_trait::async_trait;

    use rustc_hash::FxHashMap;

    use tokio::sync::{Barrier, watch};

    use super::admit::non_max_overlap_selection;
    use super::capacity::Drained;
    use super::cleanup::AdmissionLifecycleState;
    use super::*;

    use crate::OverlapSignals;

    use crate::kv_hints::KvTransferCandidates;

    use crate::protocols::WorkerSelectionResult;
    use dynamo_kv_hashing::ExternalSequenceBlockHash;
    use dynamo_router_protocol::worker::WorkerWithDpRank;
    use dynamo_slot_tracker::ActiveSequenceEvent;

    use crate::selector::{DefaultWorkerSelector, WorkerSelector};
    use dynamo_worker_selection::WorkerInputs;

    use crate::test_utils::{NoopSequencePublisher, SimpleWorkerConfig};

    use crate::types::{KvSchedulerError, ScheduleMode};

    use crate::RefreshedOverlap;

    use dynamo_admission::{PolicyClassConfig, RouterQueuePolicy};
    use dynamo_slot_tracker::BusyThresholds;
    use dynamo_worker_selection::WorkerCandidates;
    use std::num::NonZeroU32;

    use dynamo_slot_tracker::WorkerDpRange;

    use dynamo_slot_tracker::{ActiveSequencesMultiWorker, SequencePublisher};

    fn decay_now() -> Instant {
        Instant::now()
    }

    /// A configured class as the router's policy file resolves it: EDF order, no budget, no
    /// limits. Tests set the fields the file would.
    fn class(name: &str, quantum: usize) -> PolicyClassConfig {
        PolicyClassConfig {
            name: name.to_string(),
            queue_policy: RouterQueuePolicy::Edf,
            quantum,
            slo_ttft_ms: None,
            controlled_delay: false,
            busy_thresholds: BusyThresholds::default(),
            request_queue_limit_per_worker: None,
            raw_isl_token_queue_limit_per_worker: None,
            cached_token_queue_limit_per_worker: None,
        }
    }

    /// A profile of configured classes, as the composed router's YAML resolver hands it to the
    /// kernel; the file format itself is tested beside that resolver.
    fn policy_profile(
        default_policy_class: Option<&str>,
        classes: Vec<PolicyClassConfig>,
    ) -> PolicyProfile {
        PolicyProfile::from_classes(classes, default_policy_class).unwrap()
    }

    /// Moves the paused test clock forward by `by` from synchronous code, as slow synchronous
    /// admission work would. `advance` moves the clock on its first poll and then only yields,
    /// so dropping it keeps the move and runs no timer.
    fn advance_paused_clock(by: Duration) {
        let before = Instant::now();
        let _ = futures_util::FutureExt::now_or_never(tokio::time::advance(by));
        assert_eq!(Instant::now(), before + by);
    }

    /// Moves the paused clock by `by` the first time it is woken.
    struct AdvanceClockOnWake {
        by: Duration,
        fired: AtomicBool,
    }

    impl std::task::Wake for AdvanceClockOnWake {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            if !self.fired.swap(true, Ordering::Relaxed) {
                advance_paused_clock(self.by);
            }
        }
    }

    /// Sending this receiver's response wakes it, and that moves the paused clock by `by`: the
    /// actor work that responds then takes that long.
    fn advance_clock_on_response(response_rx: &mut SchedulingResponseReceiver, by: Duration) {
        let waker = std::task::Waker::from(Arc::new(AdvanceClockOnWake {
            by,
            fired: AtomicBool::new(false),
        }));
        let mut cx = std::task::Context::from_waker(&waker);
        assert!(std::future::Future::poll(std::pin::Pin::new(response_rx), &mut cx).is_pending());
    }

    struct FixedPrefillLoadEstimator {
        duration: Duration,
    }

    impl PrefillLoadEstimator for FixedPrefillLoadEstimator {
        fn predict_prefill_duration(
            &self,
            _batch_size: usize,
            _effective_isl: usize,
            _prefix: usize,
        ) -> anyhow::Result<Duration> {
            Ok(self.duration)
        }
    }

    type SchedulingResponseReceiver =
        tokio::sync::oneshot::Receiver<Result<AdmittedSchedulingResponse, KvSchedulerError>>;

    fn book_directly<P: SequencePublisher + 'static>(
        slots: &ActiveSequencesMultiWorker<P>,
        request_id: &str,
    ) -> SchedulerBookingDescriptor {
        let worker = WorkerWithDpRank::new(0, 0);
        let attempt_id = slots
            .add_request_admitted(
                dynamo_slot_tracker::SequenceRequest {
                    request_id: request_id.to_string(),
                    token_sequence: None,
                    track_prefill_tokens: true,
                    expected_output_tokens: None,
                    prefill_load_hint: None,
                    worker,
                },
                Instant::now(),
            )
            .expect("worker 0 is registered");
        SchedulerBookingDescriptor {
            request_id: request_id.to_string(),
            worker,
            attempt_id,
        }
    }

    struct DropResponseOnLoadPublisher {
        response_rx: Arc<StdMutex<Option<SchedulingResponseReceiver>>>,
    }

    impl SequencePublisher for DropResponseOnLoadPublisher {
        fn enqueue_event(&self, _event: ActiveSequenceEvent) -> anyhow::Result<()> {
            Ok(())
        }

        fn publish_scheduler_load(&self, _load: dynamo_slot_tracker::SchedulerLoadSnapshot) {
            self.response_rx.lock().unwrap().take();
        }

        fn observe_load(
            &self,
            _: &WorkerWithDpRank,
            _: &str,
            _: dynamo_slot_tracker::LocalWorkerLoad,
        ) {
        }
    }

    #[derive(Default)]
    struct SelectorRendezvous {
        arrivals: StdMutex<usize>,
        cv: Condvar,
    }

    impl SelectorRendezvous {
        fn wait_for_peer(&self) {
            let mut arrivals = self.arrivals.lock().unwrap();
            *arrivals += 1;

            if *arrivals == 1 {
                let _ = self
                    .cv
                    .wait_timeout(arrivals, Duration::from_millis(100))
                    .unwrap();
                return;
            }

            self.cv.notify_all();
        }
    }

    #[derive(Clone)]
    struct MinDecodeSelector {
        rendezvous: Option<Arc<SelectorRendezvous>>,
    }

    impl WorkerSelector<SimpleWorkerConfig> for MinDecodeSelector {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::CACHE | WorkerInputs::LOAD
        }

        fn select_worker(
            &self,
            input: WorkerSelectionInput<'_, SimpleWorkerConfig>,
        ) -> Result<WorkerSelectionResult, KvSchedulerError> {
            let (workers, request, eligibility, block_size) = input.into_configured();
            if let Some(rendezvous) = &self.rendezvous {
                rendezvous.wait_for_peer();
            }

            let mut best_worker = None;
            eligibility.for_each_eligible_worker_rank(workers, |worker, _| {
                let load = request.worker_load_for(worker);
                let potential_prefill_tokens = if request.track_prefill_tokens {
                    load.active_prefill_tokens
                        .saturating_add(effective_prefill_tokens(
                            request.isl_tokens,
                            request.effective_cached_tokens_for(worker),
                        ))
                } else {
                    0
                };
                let potential_decode_blocks = load.potential_decode_blocks();
                let key = (
                    potential_prefill_tokens,
                    potential_decode_blocks,
                    worker.worker_id,
                    worker.dp_rank,
                );
                if best_worker.is_none_or(|(_, best_key)| key < best_key) {
                    best_worker = Some((worker, key));
                }
            });

            let Some((worker, _)) = best_worker else {
                return Err(KvSchedulerError::NoEndpoints);
            };

            Ok(WorkerSelectionResult {
                worker,
                required_blocks: request.request_blocks(block_size),
                effective_overlap_blocks: request.effective_overlap_blocks_for(worker),
                cached_tokens: request.effective_cached_tokens_for(worker),
                max_raw_cached_tokens: None,
                selected_raw_cached_tokens: None,
                potential_decode_blocks: request
                    .potential_decode_blocks_after_admission(worker, block_size),
                kv_transfer_source: None,
                log_fields: None,
            })
        }
    }

    /// The default selector behind a hook that first sees the ID of each request it selects.
    /// The hook can fail the selection, or take time as a slow selection would.
    struct HookedSelector<F> {
        inner: DefaultWorkerSelector,
        hook: F,
    }

    impl<F> HookedSelector<F> {
        fn new(hook: F) -> Self {
            Self {
                inner: DefaultWorkerSelector::new(None, "test"),
                hook,
            }
        }
    }

    impl<F> WorkerSelector<SimpleWorkerConfig> for HookedSelector<F>
    where
        F: Fn(Option<&str>) -> Result<(), KvSchedulerError>,
    {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerSelector::<SimpleWorkerConfig>::required_worker_inputs(&self.inner)
        }

        fn uses_exclusive_affinity_target(&self) -> bool {
            WorkerSelector::<SimpleWorkerConfig>::uses_exclusive_affinity_target(&self.inner)
        }

        fn select_worker(
            &self,
            input: WorkerSelectionInput<'_, SimpleWorkerConfig>,
        ) -> Result<WorkerSelectionResult, KvSchedulerError> {
            let WorkerSelectionInput::Configured { request, .. } = &input;
            (self.hook)(request.mode.request_id())?;
            self.inner.select_worker(input)
        }
    }

    #[allow(clippy::type_complexity)]
    fn make_queue(
        num_workers: usize,
        block_size: u32,
        isl: usize,
        threshold_frac: Option<f64>,
    ) -> (
        Arc<SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>>,
        Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
    ) {
        let (queue, slots, _tx) =
            make_queue_with_sender(num_workers, block_size, isl, threshold_frac, None);
        (queue, slots)
    }

    #[allow(clippy::type_complexity)]
    fn make_queue_with_custom_selector<Sel: WorkerSelector<SimpleWorkerConfig> + Send + 'static>(
        num_workers: usize,
        block_size: u32,
        isl: usize,
        threshold_frac: Option<f64>,
        selector: Sel,
    ) -> (
        Arc<SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, Sel>>,
        Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
    ) {
        let dp_range: HashMap<u64, (u32, u32)> =
            (0..num_workers as u64).map(|id| (id, (0, 1))).collect();
        let slots = Arc::new(ActiveSequencesMultiWorker::new(
            NoopSequencePublisher,
            block_size as usize,
            dp_range,
            false,
            0,
            "test",
        ));

        let mut configs: HashMap<u64, SimpleWorkerConfig> = HashMap::new();
        for id in 0..num_workers as u64 {
            configs.insert(
                id,
                SimpleWorkerConfig {
                    max_num_batched_tokens: Some(isl as u64),
                    ..Default::default()
                },
            );
        }
        let (_cfg_tx, cfg_rx) = watch::channel(configs);

        let queue = Arc::new(SchedulerQueue::new(
            Arc::clone(&slots),
            cfg_rx,
            PolicyProfile::synthetic(threshold_frac, RouterQueuePolicy::Fcfs),
            block_size,
            selector,
            None,
            None,
            None,
            None,
            None,
        ));

        (queue, slots)
    }

    #[allow(clippy::type_complexity)]
    fn make_queue_with_sender(
        num_workers: usize,
        block_size: u32,
        isl: usize,
        threshold_frac: Option<f64>,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
    ) -> (
        Arc<SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>>,
        Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
        watch::Sender<HashMap<u64, SimpleWorkerConfig>>,
    ) {
        let dp_range: HashMap<u64, (u32, u32)> =
            (0..num_workers as u64).map(|id| (id, (0, 1))).collect();
        let slots = Arc::new(ActiveSequencesMultiWorker::new(
            NoopSequencePublisher,
            block_size as usize,
            dp_range,
            false,
            0,
            "test",
        ));

        let mut configs: HashMap<u64, SimpleWorkerConfig> = HashMap::new();
        for id in 0..num_workers as u64 {
            configs.insert(
                id,
                SimpleWorkerConfig {
                    max_num_batched_tokens: Some(isl as u64),
                    ..Default::default()
                },
            );
        }
        let (cfg_tx, cfg_rx) = watch::channel(configs);

        let selector = DefaultWorkerSelector::new(None, "test");
        let queue = Arc::new(SchedulerQueue::new(
            Arc::clone(&slots),
            cfg_rx,
            PolicyProfile::synthetic(threshold_frac, RouterQueuePolicy::Fcfs),
            block_size,
            selector,
            prefill_load_estimator,
            None,
            None,
            None,
            None,
        ));

        (queue, slots, cfg_tx)
    }

    #[allow(clippy::type_complexity)]
    fn make_queue_with_profile(
        num_workers: usize,
        block_size: u32,
        max_num_batched_tokens: usize,
        profile: PolicyProfile,
    ) -> (
        Arc<SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>>,
        Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
    ) {
        let (queue, slots, _cfg_tx) = make_queue_with_profile_and_sender(
            num_workers,
            block_size,
            max_num_batched_tokens,
            profile,
        );
        (queue, slots)
    }

    #[allow(clippy::type_complexity)]
    fn make_queue_with_profile_and_sender(
        num_workers: usize,
        block_size: u32,
        max_num_batched_tokens: usize,
        profile: PolicyProfile,
    ) -> (
        Arc<SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>>,
        Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
        watch::Sender<HashMap<u64, SimpleWorkerConfig>>,
    ) {
        make_queue_with_profile_sender_and_reject(
            num_workers,
            block_size,
            max_num_batched_tokens,
            profile,
            None,
        )
    }

    #[allow(clippy::type_complexity)]
    fn make_queue_with_profile_sender_and_reject(
        num_workers: usize,
        block_size: u32,
        max_num_batched_tokens: usize,
        profile: PolicyProfile,
        reject_thresholds: Option<RejectThresholdsProvider>,
    ) -> (
        Arc<SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>>,
        Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
        watch::Sender<HashMap<u64, SimpleWorkerConfig>>,
    ) {
        let dp_range: HashMap<u64, (u32, u32)> =
            (0..num_workers as u64).map(|id| (id, (0, 1))).collect();
        let slots = Arc::new(ActiveSequencesMultiWorker::new(
            NoopSequencePublisher,
            block_size as usize,
            dp_range,
            false,
            0,
            "test",
        ));
        let configs = (0..num_workers as u64)
            .map(|id| {
                (
                    id,
                    SimpleWorkerConfig {
                        max_num_batched_tokens: Some(max_num_batched_tokens as u64),
                        ..Default::default()
                    },
                )
            })
            .collect();
        let (cfg_tx, cfg_rx) = watch::channel(configs);
        set_worker_capacities_from_configs(&slots, &cfg_rx.borrow());
        let queue = Arc::new(SchedulerQueue::new(
            Arc::clone(&slots),
            cfg_rx,
            profile,
            block_size,
            DefaultWorkerSelector::new(None, "test"),
            None,
            None,
            None,
            None,
            reject_thresholds,
        ));
        (queue, slots, cfg_tx)
    }

    /// What `LocalScheduler::reconcile_worker_configs` does after a config publish: the
    /// registry learns each rank's reported capacity so the projection pass can judge it.
    fn set_worker_capacities_from_configs(
        slots: &ActiveSequencesMultiWorker<NoopSequencePublisher>,
        configs: &HashMap<u64, SimpleWorkerConfig>,
    ) {
        slots.set_worker_capacities(configs.iter().map(|(&id, cfg)| {
            (
                dynamo_slot_tracker::WorkerDpRange::new(
                    id,
                    cfg.data_parallel_start_rank(),
                    cfg.data_parallel_size(),
                ),
                WorkerCapacity::of(cfg),
            )
        }));
    }

    #[allow(clippy::type_complexity)]
    fn make_queue_with_providers(
        num_workers: usize,
        block_size: u32,
        isl: usize,
        overloaded_worker_provider: Option<OverloadedWorkerProvider>,
        available_worker_provider: Option<WorkerAvailabilityProvider>,
    ) -> (
        Arc<SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>>,
        Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
    ) {
        let dp_range: HashMap<u64, (u32, u32)> =
            (0..num_workers as u64).map(|id| (id, (0, 1))).collect();
        let slots = Arc::new(ActiveSequencesMultiWorker::new(
            NoopSequencePublisher,
            block_size as usize,
            dp_range,
            false,
            0,
            "test",
        ));

        let mut configs: HashMap<u64, SimpleWorkerConfig> = HashMap::new();
        for id in 0..num_workers as u64 {
            configs.insert(
                id,
                SimpleWorkerConfig {
                    max_num_batched_tokens: Some(isl as u64),
                    ..Default::default()
                },
            );
        }
        let (_cfg_tx, cfg_rx) = watch::channel(configs);

        let selector = DefaultWorkerSelector::new(None, "test");
        let queue = Arc::new(SchedulerQueue::new(
            Arc::clone(&slots),
            cfg_rx,
            PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs),
            block_size,
            selector,
            None,
            None,
            overloaded_worker_provider,
            available_worker_provider,
            None,
        ));

        (queue, slots)
    }

    /// One worker that holds one 64-token request, scheduled under `profile` by `selector`.
    /// The actor asks `available_workers` for each request's available workers.
    #[allow(clippy::type_complexity)]
    fn make_queue_with_selector_and_availability<Sel>(
        profile: PolicyProfile,
        selector: Sel,
        available_workers: WorkerAvailabilityProvider,
    ) -> (
        Arc<SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, Sel>>,
        Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
    )
    where
        Sel: WorkerSelector<SimpleWorkerConfig> + Send + 'static,
    {
        let slots = Arc::new(ActiveSequencesMultiWorker::new(
            NoopSequencePublisher,
            16,
            HashMap::from([(0, (0, 1))]),
            false,
            0,
            "test",
        ));
        let configs = HashMap::from([(
            0,
            SimpleWorkerConfig {
                max_num_batched_tokens: Some(64),
                ..Default::default()
            },
        )]);
        let (_cfg_tx, cfg_rx) = watch::channel(configs);
        set_worker_capacities_from_configs(&slots, &cfg_rx.borrow());
        let queue = Arc::new(SchedulerQueue::new(
            Arc::clone(&slots),
            cfg_rx,
            profile,
            16,
            selector,
            None,
            None,
            None,
            Some(available_workers),
            None,
        ));
        (queue, slots)
    }

    struct CountingRefresher {
        calls: AtomicUsize,
        last_retain_kv_transfer_chain: AtomicBool,
        response: RefreshedOverlap,
    }

    #[async_trait]
    impl OverlapScoresRefresh for CountingRefresher {
        async fn refresh(
            &self,
            _block_hashes: &[LocalBlockHash],
            retain_kv_transfer_chain: bool,
        ) -> Option<RefreshedOverlap> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.last_retain_kv_transfer_chain
                .store(retain_kv_transfer_chain, Ordering::Relaxed);
            Some(self.response.clone())
        }
    }

    struct BlockingRefresher {
        calls: AtomicUsize,
        started: tokio::sync::Notify,
        release: tokio::sync::Notify,
        response: RefreshedOverlap,
    }

    impl BlockingRefresher {
        fn new(response: RefreshedOverlap) -> Self {
            Self {
                calls: AtomicUsize::new(0),
                started: tokio::sync::Notify::new(),
                release: tokio::sync::Notify::new(),
                response,
            }
        }

        async fn wait_for_calls(&self, target: usize) {
            while self.calls.load(Ordering::Relaxed) < target {
                self.started.notified().await;
            }
        }

        fn release_one(&self) {
            self.release.notify_one();
        }
    }

    #[async_trait]
    impl OverlapScoresRefresh for BlockingRefresher {
        async fn refresh(
            &self,
            _block_hashes: &[LocalBlockHash],
            _retain_kv_transfer_chain: bool,
        ) -> Option<RefreshedOverlap> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.started.notify_one();
            self.release.notified().await;
            Some(self.response.clone())
        }
    }

    #[allow(clippy::type_complexity)]
    fn make_queue_with_refresher(
        num_workers: usize,
        block_size: u32,
        isl: usize,
        threshold_frac: Option<f64>,
        refresher: Arc<CountingRefresher>,
    ) -> (
        Arc<
            SchedulerQueue<
                NoopSequencePublisher,
                SimpleWorkerConfig,
                DefaultWorkerSelector,
                CountingRefresher,
            >,
        >,
        Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
    ) {
        let dp_range: HashMap<u64, (u32, u32)> =
            (0..num_workers as u64).map(|id| (id, (0, 1))).collect();
        let slots = Arc::new(ActiveSequencesMultiWorker::new(
            NoopSequencePublisher,
            block_size as usize,
            dp_range,
            false,
            0,
            "test",
        ));

        let mut configs: HashMap<u64, SimpleWorkerConfig> = HashMap::new();
        for id in 0..num_workers as u64 {
            configs.insert(
                id,
                SimpleWorkerConfig {
                    max_num_batched_tokens: Some(isl as u64),
                    ..Default::default()
                },
            );
        }
        let (_cfg_tx, cfg_rx) = watch::channel(configs);

        let queue = Arc::new(SchedulerQueue::new(
            Arc::clone(&slots),
            cfg_rx,
            PolicyProfile::synthetic(threshold_frac, RouterQueuePolicy::Fcfs),
            block_size,
            DefaultWorkerSelector::new(None, "test"),
            None,
            Some(refresher),
            None,
            None,
            None,
        ));

        (queue, slots)
    }

    #[allow(clippy::type_complexity)]
    fn make_queue_with_blocking_refresher(
        num_workers: usize,
        block_size: u32,
        isl: usize,
        threshold_frac: Option<f64>,
        refresher: Arc<BlockingRefresher>,
        admission_channel_capacity: usize,
    ) -> (
        Arc<
            SchedulerQueue<
                NoopSequencePublisher,
                SimpleWorkerConfig,
                DefaultWorkerSelector,
                BlockingRefresher,
            >,
        >,
        Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
    ) {
        make_queue_with_profile_and_blocking_refresher(
            num_workers,
            block_size,
            isl,
            PolicyProfile::synthetic(threshold_frac, RouterQueuePolicy::Fcfs),
            refresher,
            admission_channel_capacity,
        )
    }

    #[allow(clippy::type_complexity)]
    fn make_queue_with_profile_and_blocking_refresher(
        num_workers: usize,
        block_size: u32,
        isl: usize,
        profile: PolicyProfile,
        refresher: Arc<BlockingRefresher>,
        admission_channel_capacity: usize,
    ) -> (
        Arc<
            SchedulerQueue<
                NoopSequencePublisher,
                SimpleWorkerConfig,
                DefaultWorkerSelector,
                BlockingRefresher,
            >,
        >,
        Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
    ) {
        let dp_range: HashMap<u64, (u32, u32)> =
            (0..num_workers as u64).map(|id| (id, (0, 1))).collect();
        let slots = Arc::new(ActiveSequencesMultiWorker::new(
            NoopSequencePublisher,
            block_size as usize,
            dp_range,
            false,
            0,
            "test",
        ));

        let mut configs: HashMap<u64, SimpleWorkerConfig> = HashMap::new();
        for id in 0..num_workers as u64 {
            configs.insert(
                id,
                SimpleWorkerConfig {
                    max_num_batched_tokens: Some(isl as u64),
                    ..Default::default()
                },
            );
        }
        let (_cfg_tx, cfg_rx) = watch::channel(configs);

        let queue = Arc::new(SchedulerQueue::new_with_capacity(
            Arc::clone(&slots),
            cfg_rx,
            profile,
            block_size,
            DefaultWorkerSelector::new(None, "test"),
            None,
            Some(refresher),
            None,
            None,
            None,
            admission_channel_capacity,
        ));

        (queue, slots)
    }

    fn make_request(
        request_id: &str,
        isl_tokens: usize,
    ) -> (SchedulingRequest, SchedulingResponseReceiver) {
        let (tx, rx) = tokio::sync::oneshot::channel();
        let req = SchedulingRequest {
            mode: ScheduleMode::Tracked {
                request_id: request_id.to_string(),
            },
            token_seq: None,
            isl_tokens,
            overlap: OverlapSignals::default(),
            kv_transfer_candidates: None,
            retain_kv_transfer_chain: false,
            worker_loads: FxHashMap::default(),
            track_prefill_tokens: true,
            router_config_override: None,
            caller_hints: Default::default(),
            policy_class: None,
            session_context: None,
            affinity_target: None,
            pinned_worker: None,
            allowed_worker_ids: None,
            routing_constraints: crate::protocols::RoutingConstraints::default(),
            shared_cache_hits: None,
            resp_tx: Some(tx),
        };
        (req, rx)
    }

    struct CountingPreparedPolicy {
        inner: dynamo_worker_selection::WorkerSelectionPolicy,
        prepared_selections: Arc<AtomicUsize>,
    }

    impl WorkerSelector<SimpleWorkerConfig> for CountingPreparedPolicy {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerSelector::<SimpleWorkerConfig>::required_worker_inputs(&self.inner)
        }

        fn uses_exclusive_affinity_target(&self) -> bool {
            WorkerSelector::<SimpleWorkerConfig>::uses_exclusive_affinity_target(&self.inner)
        }

        fn select_worker(
            &self,
            input: WorkerSelectionInput<'_, SimpleWorkerConfig>,
        ) -> Result<WorkerSelectionResult, KvSchedulerError> {
            self.inner.select_worker(input)
        }

        fn candidate_preparer(&self) -> Option<CandidatePreparer> {
            WorkerSelector::<SimpleWorkerConfig>::candidate_preparer(&self.inner)
        }

        fn select_worker_prepared(
            &self,
            input: WorkerSelectionInput<'_, SimpleWorkerConfig>,
            prepared: Option<PreparedCandidates>,
            trace: Option<SelectionTraceSpec>,
        ) -> Result<(WorkerSelectionResult, Option<SelectionTrace>), KvSchedulerError> {
            if prepared.is_some() {
                self.prepared_selections.fetch_add(1, Ordering::Relaxed);
            }
            self.inner.select_worker_prepared(input, prepared, trace)
        }
    }

    /// Picks the least-loaded worker; ties go to the lowest worker.
    struct LeastLoaded;

    impl dynamo_worker_selection::WorkerPicker for LeastLoaded {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::LOAD
        }

        fn pick(
            &self,
            _request: &dynamo_worker_selection::WorkerSelectionRequest<'_>,
            input: dynamo_worker_selection::WorkerInputView<'_>,
        ) -> Result<usize, dynamo_worker_selection::WorkerSelectionPolicyError> {
            let (candidates, loads) = (input.candidates(), input.load().unwrap());
            Ok((0..candidates.len())
                .min_by_key(|&i| {
                    let load = loads[i].active_requests() + loads[i].active_prefill_tokens();
                    (load, candidates[i].worker())
                })
                .unwrap())
        }
    }

    struct PickWorker {
        inputs: WorkerInputs,
        target: WorkerWithDpRank,
    }

    impl dynamo_worker_selection::WorkerPicker for PickWorker {
        fn required_worker_inputs(&self) -> WorkerInputs {
            self.inputs
        }

        fn pick(
            &self,
            _request: &dynamo_worker_selection::WorkerSelectionRequest<'_>,
            input: dynamo_worker_selection::WorkerInputView<'_>,
        ) -> Result<usize, dynamo_worker_selection::WorkerSelectionPolicyError> {
            Ok(input
                .candidates()
                .iter()
                .position(|candidate| candidate.worker() == self.target)
                .unwrap())
        }
    }

    /// Records whether each selection reaches the policy as a preview.
    struct RecordPreview(Arc<std::sync::Mutex<Vec<bool>>>);

    impl dynamo_worker_selection::WorkerPicker for RecordPreview {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::NONE
        }

        fn pick(
            &self,
            request: &dynamo_worker_selection::WorkerSelectionRequest<'_>,
            _input: dynamo_worker_selection::WorkerInputView<'_>,
        ) -> Result<usize, dynamo_worker_selection::WorkerSelectionPolicyError> {
            self.0.lock().unwrap().push(request.is_preview());
            Ok(0)
        }
    }

    /// Probes are previews. Selections used for routing can update policy state with or
    /// without admission.
    #[tokio::test]
    async fn only_explicit_previews_reach_the_policy_as_previews() {
        let previews = Arc::new(std::sync::Mutex::new(Vec::new()));
        let policy = dynamo_worker_selection::WorkerSelectionPolicy::new(
            "test",
            vec![],
            Box::new(RecordPreview(Arc::clone(&previews))),
        );
        let (queue, _slots) = make_queue_with_custom_selector(2, 16, 64, None, policy);
        let (mut probe, _probe_rx) = make_request("probe", 64);
        probe.mode = ScheduleMode::Preview { request_id: None };
        queue.select_without_admission(probe).await.unwrap();
        let (mut unbooked, _unbooked_rx) = make_request("unbooked", 64);
        unbooked.mode = ScheduleMode::QueryOnly { request_id: None };
        queue.select_without_admission(unbooked).await.unwrap();
        let (admitted, admitted_rx) = make_request("admitted", 64);
        queue.enqueue(admitted).await;
        admitted_rx.await.unwrap().unwrap();
        assert_eq!(*previews.lock().unwrap(), [true, false, false]);
    }

    /// Picks the worker with the fewest active requests, read as the picker's own input;
    /// ties go to the lowest worker.
    struct FewestActiveRequests;

    impl dynamo_worker_selection::WorkerPicker for FewestActiveRequests {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::ACTIVE_REQUESTS
        }

        fn pick(
            &self,
            _request: &dynamo_worker_selection::WorkerSelectionRequest<'_>,
            input: dynamo_worker_selection::WorkerInputView<'_>,
        ) -> Result<usize, dynamo_worker_selection::WorkerSelectionPolicyError> {
            let candidates = input.candidates();
            Ok((0..candidates.len())
                .min_by_key(|&i| (input.active_requests(i).unwrap(), candidates[i].worker()))
                .unwrap())
        }
    }

    #[tokio::test]
    async fn selected_worker_decode_blocks_count_active_overlap_without_load_rows() {
        let block_size = 16;
        let target = WorkerWithDpRank::new(0, 0);
        let mut decode_blocks = Vec::new();
        for inputs in [WorkerInputs::LOAD, WorkerInputs::ACTIVE_REQUESTS] {
            let policy = dynamo_worker_selection::WorkerSelectionPolicy::new(
                "test",
                vec![],
                Box::new(PickWorker { inputs, target }),
            );
            let (queue, slots) = make_queue_with_custom_selector(2, block_size, 64, None, policy);
            // Four active blocks on the target, the first three shared with the probe.
            slots
                .add_request(
                    dynamo_slot_tracker::SequenceRequest {
                        request_id: "active".to_string(),
                        token_sequence: Some(vec![1, 2, 3, 9]),
                        track_prefill_tokens: true,
                        expected_output_tokens: None,
                        prefill_load_hint: None,
                        worker: target,
                    },
                    decay_now(),
                )
                .unwrap();
            let (mut probe, _rx) = make_request("probe", 4 * block_size as usize);
            probe.token_seq = Some(vec![1, 2, 3, 4]);
            let response = queue
                .select_without_admission(probe)
                .await
                .unwrap()
                .response;
            assert_eq!(response.best_worker, target);
            decode_blocks.push(response.potential_decode_blocks);
        }
        // Four active blocks plus the probe's one block not active on the target.
        assert_eq!(decode_blocks, [5, 5]);
    }

    fn counting_policy(
        prepared_selections: &Arc<AtomicUsize>,
        exclusive_affinity: bool,
        picker: Box<dyn dynamo_worker_selection::WorkerPicker>,
    ) -> CountingPreparedPolicy {
        CountingPreparedPolicy {
            inner: dynamo_worker_selection::WorkerSelectionPolicy::new("test", vec![], picker)
                .with_exclusive_affinity(exclusive_affinity),
            prepared_selections: Arc::clone(prepared_selections),
        }
    }

    /// Two workers behind a counting policy, with availability, overload, and reject
    /// thresholds the test can change.
    struct PreparedQueue {
        queue:
            Arc<SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, CountingPreparedPolicy>>,
        slots: Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
        cfg_tx: watch::Sender<HashMap<u64, SimpleWorkerConfig>>,
        available: Arc<StdMutex<Option<Arc<HashSet<WorkerId>>>>>,
        overloaded: Arc<StdMutex<Option<Arc<HashSet<WorkerId>>>>>,
        reject: Arc<StdMutex<BusyThresholds>>,
        prepared_selections: Arc<AtomicUsize>,
    }

    impl PreparedQueue {
        fn prepared_selections(&self) -> usize {
            self.prepared_selections.load(Ordering::Relaxed)
        }
    }

    fn make_prepared_queue() -> PreparedQueue {
        make_prepared_queue_with(2, 1, false, Box::new(LeastLoaded))
    }

    /// `workers` workers of `dp_size` ranks, each rank with a 64-token prefill budget.
    fn make_prepared_queue_with(
        workers: u64,
        dp_size: u32,
        exclusive_affinity: bool,
        picker: Box<dyn dynamo_worker_selection::WorkerPicker>,
    ) -> PreparedQueue {
        let slots = Arc::new(ActiveSequencesMultiWorker::new(
            NoopSequencePublisher,
            16,
            (0..workers).map(|id| (id, (0, dp_size))).collect(),
            false,
            0,
            "test",
        ));
        let configs = (0..workers)
            .map(|id| {
                let config = SimpleWorkerConfig {
                    max_num_batched_tokens: Some(64),
                    data_parallel_size: dp_size,
                    ..Default::default()
                };
                (id, config)
            })
            .collect();
        let (cfg_tx, cfg_rx) = watch::channel(configs);
        set_worker_capacities_from_configs(&slots, &cfg_rx.borrow());
        let available = Arc::new(StdMutex::new(None));
        let available_provider: WorkerAvailabilityProvider = {
            let available = Arc::clone(&available);
            Arc::new(move || available.lock().unwrap().clone())
        };
        let overloaded = Arc::new(StdMutex::new(None));
        let overloaded_provider: OverloadedWorkerProvider = {
            let overloaded = Arc::clone(&overloaded);
            Arc::new(move || overloaded.lock().unwrap().clone())
        };
        let reject = Arc::new(StdMutex::new(BusyThresholds::default()));
        let reject_provider: RejectThresholdsProvider = {
            let reject = Arc::clone(&reject);
            Arc::new(move || *reject.lock().unwrap())
        };
        let prepared_selections = Arc::new(AtomicUsize::new(0));
        let queue = Arc::new(SchedulerQueue::new(
            Arc::clone(&slots),
            cfg_rx,
            PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs),
            16,
            counting_policy(&prepared_selections, exclusive_affinity, picker),
            None,
            None,
            Some(overloaded_provider),
            Some(available_provider),
            Some(reject_provider),
        ));
        PreparedQueue {
            queue,
            slots,
            cfg_tx,
            available,
            overloaded,
            reject,
            prepared_selections,
        }
    }

    #[test]
    fn admission_lifecycle_cleanup_upgrades_to_the_exact_booking() {
        let transfer = AdmissionLifecycleTransfer::new("retryable-request".to_string());
        transfer.arm_pending();
        let booking = SchedulerBookingDescriptor {
            request_id: "retryable-request".to_string(),
            worker: WorkerWithDpRank::new(7, 3),
            attempt_id: AttemptId::for_testing(41),
        };
        transfer.arm_booking(booking.clone());

        let AdmissionLifecycleState::Booking(cleanup) = transfer.take_state() else {
            panic!("admitted cleanup must carry the exact booking");
        };
        assert_eq!(cleanup, booking);
    }

    /// The handle frees its booking exactly when it is dropped armed; `commit`
    /// hands the booking over untouched and `release` frees it and returns the result.
    #[tokio::test]
    async fn booking_handle_frees_only_while_armed() {
        let (queue, slots) = make_queue(1, 16, 512, Some(0.0));

        let armed = book_directly(&slots, "armed");
        drop(queue.booking_handle(armed.clone()));
        assert!(!slots.has_booking(&armed), "a drop frees before it returns");

        let committed = book_directly(&slots, "committed");
        let handle = queue.booking_handle(committed.clone());
        let request_id_ptr = handle.booking.request_id.as_ptr();
        let descriptor = handle.commit();
        assert_eq!(descriptor, committed);
        assert_eq!(descriptor.request_id.as_ptr(), request_id_ptr);

        let released = book_directly(&slots, "released");
        queue
            .booking_handle(released.clone())
            .release()
            .await
            .expect("the release succeeds");
        assert!(
            !slots.has_booking(&released),
            "release frees before it returns"
        );
        assert!(
            slots.has_booking(&committed),
            "a committed handle leaves the booking to its new owner"
        );
        slots.free(&committed.request_id, decay_now()).unwrap();
        slots.assert_completely_drained(decay_now());
    }

    /// A release needs no actor, and neither a handle nor a cleanup keeps the actor running:
    /// each still frees its booking once the queue is gone.
    #[tokio::test]
    async fn bookings_release_after_the_actor_has_stopped() {
        let (queue, slots) = make_queue(1, 16, 512, Some(0.0));
        let cleanup = queue.booking_cleanup();
        let freed = book_directly(&slots, "freed");
        let expired = book_directly(&slots, "expired");
        let dropped = book_directly(&slots, "dropped");
        let handle = queue.booking_handle(dropped.clone());
        // One request fills the worker, so the next waits, and the stopping actor answers it.
        let (active, active_rx) = make_request("active", 512);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();
        let (waiting, waiting_rx) = make_request("waiting", 512);
        queue.enqueue(waiting).await;
        assert_eq!(queue.pending_count(), 1);

        drop(queue);
        let stopped = tokio::time::timeout(Duration::from_secs(1), waiting_rx)
            .await
            .expect("the actor stops with a handle and a cleanup outstanding")
            .unwrap();
        assert!(matches!(stopped, Err(KvSchedulerError::SubscriberShutdown)));

        cleanup.enqueue(freed.clone());
        cleanup.enqueue_expired(expired.clone());
        drop(handle);
        for booking in [&freed, &expired, &dropped] {
            assert!(!slots.has_booking(booking), "{}", booking.request_id);
        }
        slots.free(&"active".to_string(), decay_now()).unwrap();
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test]
    async fn exclusive_affinity_queue_cost_uses_target_cache() {
        let (queue, _slots, configs) = make_queue_with_sender(2, 16, 64, None, None);
        configs.send_modify(|workers| {
            let config = workers.get_mut(&1).unwrap();
            config.data_parallel_start_rank = 3;
            config.data_parallel_size = 2;
        });
        let a = WorkerWithDpRank::new(0, 0);
        let b = WorkerWithDpRank::new(1, 4);
        let (mut request, _rx) = make_request("affinity-cost", 48);
        request.overlap.effective_cached_tokens.insert(a, 32);
        request
            .overlap
            .effective_cached_tokens
            .insert(WorkerWithDpRank::new(1, 3), 48);
        let now = Instant::now();

        // Only an eligible exclusive target removes A's otherwise reusable cache.
        for (target, cached) in [
            (None, 48),
            (Some(a.into()), 32),
            (Some(b.into()), 0),
            (Some(WorkerWithDpRank::new(1, 3).into()), 48),
            (
                Some(dynamo_session_affinity::WorkerAffinityTarget::new(1, None)),
                48,
            ),
            (Some(WorkerWithDpRank::new(1, 9).into()), 48),
            (Some(WorkerWithDpRank::new(9, 0).into()), 48),
        ] {
            request.affinity_target = target;
            let metadata = queue
                .default_queue_metadata_with_refresh(&request, now, None)
                .unwrap();
            assert_eq!(metadata.snapshot.cached_tokens, cached, "{target:?}");
            assert_eq!(
                metadata.snapshot.scheduling_cost_tokens,
                (48 - cached).max(1)
            );
            assert_eq!(
                queue
                    .build_classify_request(&request, now, WorkerInputs::NONE)
                    .0
                    .scheduling_cost_tokens(),
                (48 - cached).max(1),
            );
        }

        request.affinity_target = Some(a.into());
        let (mut classified, _) = queue.build_classify_request(&request, now, WorkerInputs::NONE);
        classified.set_worker_selection_target(b);
        let metadata = queue
            .validate_classification(&mut request, classified, now)
            .unwrap();
        assert_eq!(metadata.snapshot.cached_tokens, 0);
        assert_eq!(metadata.snapshot.scheduling_cost_tokens, 48);
    }

    #[tokio::test(start_paused = true)]
    async fn exclusive_affinity_queue_waits_for_target_capacity() {
        let a = WorkerWithDpRank::new(0, 0);
        let b = WorkerWithDpRank::new(1, 0);
        for dp_rank in [Some(0), None] {
            let (queue, slots) = make_queue(2, 16, 64, Some(0.5));
            for (id, worker) in [("busy-a", a), ("busy-b", b)] {
                let (mut request, rx) = make_request(id, 64);
                request.pinned_worker = Some(worker);
                queue.enqueue(request).await;
                assert_eq!(rx.await.unwrap().unwrap().response.best_worker, worker);
            }
            let (mut subject, mut rx) = make_request("affinity-subject", 48);
            subject.affinity_target = Some(dynamo_session_affinity::WorkerAffinityTarget::new(
                1, dp_rank,
            ));
            subject.overlap.effective_cached_tokens.insert(a, 32);
            queue.enqueue(subject).await;
            assert_eq!(queue.pending_count(), 1);

            slots.free(&"busy-a".to_string(), decay_now()).unwrap();
            queue.update().await;
            assert!(matches!(
                rx.try_recv(),
                Err(oneshot::error::TryRecvError::Empty)
            ));
            assert_eq!(queue.pending_count(), 1);

            let (plain, mut plain_rx) = make_request("plain", 48);
            queue.enqueue(plain).await;
            assert_eq!(
                plain_rx
                    .try_recv()
                    .expect("idle A must admit plain traffic")
                    .unwrap()
                    .response
                    .best_worker,
                a
            );
            assert!(matches!(
                rx.try_recv(),
                Err(oneshot::error::TryRecvError::Empty)
            ));
            assert_eq!(queue.pending_count(), 1);
            slots.free(&"plain".to_owned(), decay_now()).unwrap();

            slots.free(&"busy-b".to_string(), decay_now()).unwrap();
            queue.update().await;
            let response = rx.try_recv().unwrap().unwrap().response;
            assert_eq!(response.best_worker, b);
            assert_eq!(response.cached_tokens, 0);
            slots
                .free(&"affinity-subject".to_string(), decay_now())
                .unwrap();
            slots.assert_completely_drained(decay_now());
            assert_eq!(queue.pending_count(), 0);
        }
    }

    #[tokio::test]
    async fn exclusive_affinity_queue_cost_preserves_target_fallback() {
        let a = WorkerWithDpRank::new(0, 0);
        let b = WorkerWithDpRank::new(1, 0);
        let overload: OverloadedWorkerProvider = Arc::new(|| Some(HashSet::from([1]).into()));
        let available: WorkerAvailabilityProvider = Arc::new(|| Some(HashSet::from([0]).into()));
        for (overload, available) in [(Some(overload), None), (None, Some(available))] {
            let (queue, slots) = make_queue_with_providers(2, 16, 64, overload, available);
            let (mut request, _rx) = make_request("excluded-affinity", 48);
            request.affinity_target = Some(b.into());
            request.overlap.effective_cached_tokens.insert(a, 32);
            request.overlap.effective_cached_tokens.insert(b, 48);
            let metadata = queue
                .default_queue_metadata_with_refresh(&request, Instant::now(), None)
                .unwrap();
            assert_eq!(metadata.snapshot.cached_tokens, 32);
            let selection = queue.select_without_admission(request).await.unwrap();
            assert_eq!(selection.response.best_worker, a);
            slots.assert_completely_drained(decay_now());
        }
    }

    #[tokio::test]
    async fn exclusive_affinity_queue_zero_limit_rejects_busy_target() {
        let mut capped = class("capped", 1);
        capped.queue_policy = RouterQueuePolicy::Fcfs;
        capped.busy_thresholds = capped.busy_thresholds.with_prefill_busy_threshold(Some(32));
        capped.request_queue_limit_per_worker = Some(0);
        let profile = policy_profile(Some("capped"), vec![capped]);
        let (queue, slots) = make_queue_with_profile(2, 16, 64, profile);
        let b = WorkerWithDpRank::new(1, 0);
        let (mut active, active_rx) = make_request("busy-b", 64);
        active.pinned_worker = Some(b);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();
        let (mut subject, subject_rx) = make_request("zero-limit-affinity", 48);
        subject.affinity_target = Some(b.into());
        queue.enqueue(subject).await;
        let response = subject_rx.await.unwrap();
        assert!(matches!(response, Err(KvSchedulerError::QueueRejected(_))));
        slots.free(&"busy-b".to_string(), decay_now()).unwrap();
        slots.assert_completely_drained(decay_now());
        assert_eq!(queue.pending_count(), 0);
    }

    #[tokio::test]
    async fn nonexclusive_affinity_queue_keeps_other_candidates() {
        let (queue, slots) = make_queue_with_custom_selector(
            2,
            16,
            64,
            None,
            MinDecodeSelector { rendezvous: None },
        );
        let a = WorkerWithDpRank::new(0, 0);
        let b = WorkerWithDpRank::new(1, 0);
        let (mut request, _rx) = make_request("advisory-target", 48);
        request.affinity_target = Some(b.into());
        request.overlap.effective_cached_tokens.insert(a, 32);
        let metadata = queue
            .default_queue_metadata_with_refresh(&request, Instant::now(), None)
            .unwrap();
        assert_eq!(metadata.snapshot.cached_tokens, 32);
        assert_eq!(metadata.snapshot.scheduling_cost_tokens, 16);
        let selection = queue.select_without_admission(request).await.unwrap();
        assert_eq!(selection.response.best_worker, a);
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(start_paused = true)]
    async fn exclusive_affinity_timer_falls_back_when_target_becomes_ineligible() {
        let a = WorkerWithDpRank::new(0, 0);
        let b = WorkerWithDpRank::new(1, 0);
        for source in ["overloaded", "unavailable", "host-full"] {
            let changed = Arc::new(AtomicBool::new(false));
            let limits = Arc::new(Mutex::new(
                BusyThresholds::default().with_prefill_busy_threshold(Some(96)),
            ));
            let provider = Arc::clone(&limits);
            let (queue, slots, _configs) = make_queue_with_profile_sender_and_reject(
                2,
                16,
                64,
                PolicyProfile::synthetic(Some(0.5), RouterQueuePolicy::Fcfs),
                Some(Arc::new(move || *provider.lock())),
            );
            let mut actor = actor_for_test(&queue, &slots);
            match source {
                "overloaded" => {
                    let changed = Arc::clone(&changed);
                    actor.eligibility.overloaded = Some(Arc::new(move || {
                        changed
                            .load(Ordering::Relaxed)
                            .then(|| HashSet::from([1]).into())
                    }));
                }
                "unavailable" => {
                    let changed = Arc::clone(&changed);
                    actor.eligibility.available =
                        Some(Arc::new(AvailableWorkerIds::new(Arc::new(move || {
                            Some(if changed.load(Ordering::Relaxed) {
                                HashSet::from([0]).into()
                            } else {
                                HashSet::from([0, 1]).into()
                            })
                        }))));
                }
                _ => {}
            }
            let (mut active, mut active_rx) = make_request("held-b", 64);
            active.pinned_worker = Some(b);
            assert!(enqueue_request_into_actor(
                &queue, &mut actor, active, None, None
            ));
            actor.handle_update(None);
            assert_eq!(
                active_rx.try_recv().unwrap().unwrap().response.best_worker,
                b
            );

            let (mut soft, mut soft_rx) = make_request("soft-b", 48);
            soft.affinity_target = Some(b.into());
            soft.overlap.effective_cached_tokens.insert(a, 32);
            let (mut hard, mut hard_rx) = make_request("hard-b", 48);
            hard.pinned_worker = Some(b);
            let (mut ordinary, mut ordinary_rx) = make_request("ordinary-b", 48);
            ordinary.allowed_worker_ids = Some(HashSet::from([1]));
            for request in [soft, hard, ordinary] {
                assert!(enqueue_request_into_actor(
                    &queue, &mut actor, request, None, None
                ));
                actor.handle_update(None);
            }
            for rx in [&mut soft_rx, &mut hard_rx, &mut ordinary_rx] {
                assert!(matches!(
                    rx.try_recv(),
                    Err(oneshot::error::TryRecvError::Empty)
                ));
            }
            assert_eq!(actor.pending.pending_count(), 3);
            let (commands, rx) = mpsc::channel(1);
            actor.commands = CommandInbox::new(rx);
            // The spawned actor owns its queue; its published stats stay readable here.
            let pending = actor.pending.shared_stats();
            let pending_count = || pending.iter().map(|stats| stats.requests()).sum::<usize>();
            let task = tokio::spawn(actor.run());
            tokio::task::yield_now().await;

            // No enqueue or capacity notification accompanies this snapshot change.
            if source == "host-full" {
                *limits.lock() = BusyThresholds::default().with_prefill_busy_threshold(Some(32));
                let (mut probe, _rx) = make_request("cost-probe", 48);
                probe.affinity_target = Some(b.into());
                probe.overlap.effective_cached_tokens.insert(a, 32);
                assert_eq!(
                    queue
                        .default_queue_metadata_with_refresh(&probe, Instant::now(), None)
                        .unwrap()
                        .snapshot
                        .cached_tokens,
                    32
                );
            } else {
                changed.store(true, Ordering::Relaxed);
            }
            tokio::time::advance(AFFINITY_RECHECK_INTERVAL).await;
            let response = tokio::time::timeout(Duration::from_millis(1), &mut soft_rx)
                .await
                .expect("affinity timer must notice changed eligibility")
                .unwrap()
                .unwrap()
                .response;
            assert_eq!(response.best_worker, a, "{source}");
            assert_eq!(response.cached_tokens, 32);
            assert!(matches!(
                hard_rx.try_recv(),
                Err(oneshot::error::TryRecvError::Empty)
            ));
            if source == "unavailable" {
                // No available allowed worker preserves the ordinary NoEndpoints path.
                assert!(matches!(
                    ordinary_rx.try_recv(),
                    Ok(Err(KvSchedulerError::NoEndpoints))
                ));
                assert_eq!(pending_count(), 1);
            } else {
                assert!(matches!(
                    ordinary_rx.try_recv(),
                    Err(oneshot::error::TryRecvError::Empty)
                ));
                assert_eq!(pending_count(), 2);
            }

            drop(commands);
            tokio::time::timeout(Duration::from_secs(1), task)
                .await
                .unwrap()
                .unwrap();
            slots.free(&"held-b".to_owned(), Instant::now()).unwrap();
            slots.free(&"soft-b".to_owned(), Instant::now()).unwrap();
            slots.assert_completely_drained(Instant::now());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn exclusive_affinity_fallback_claims_other_worker_capacity_before_later_plain() {
        let a = WorkerWithDpRank::new(0, 0);
        let b = WorkerWithDpRank::new(1, 0);
        let (queue, slots) = make_queue(2, 16, 64, Some(0.5));
        let mut actor = actor_for_test(&queue, &slots);
        let overloaded = Arc::new(AtomicBool::new(false));
        actor.eligibility.overloaded = Some({
            let overloaded = Arc::clone(&overloaded);
            Arc::new(move || {
                overloaded
                    .load(Ordering::Relaxed)
                    .then(|| HashSet::from([1]).into())
            })
        });
        for (id, worker) in [("held-a", a), ("held-b", b)] {
            let (mut active, mut active_rx) = make_request(id, 64);
            active.pinned_worker = Some(worker);
            assert!(enqueue_request_into_actor(
                &queue, &mut actor, active, None, None
            ));
            actor.handle_update(None);
            assert_eq!(
                active_rx.try_recv().unwrap().unwrap().response.best_worker,
                worker
            );
        }

        let (mut older, mut older_rx) = make_request("older-soft", 48);
        older.affinity_target = Some(b.into());
        assert!(enqueue_request_into_actor(
            &queue, &mut actor, older, None, None
        ));
        actor.handle_update(None);
        assert!(matches!(
            older_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));

        // A timer observes fallback eligibility while every fallback worker is still full.
        overloaded.store(true, Ordering::Relaxed);
        actor.pending.recheck_affinity_lanes();
        actor.handle_update(None);
        assert!(matches!(
            older_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));

        let updates = Arc::new(CapacityUpdates::new());
        actor.capacity_updates = Arc::clone(&updates);
        slots.free(&"held-a".to_owned(), Instant::now()).unwrap();
        updates.record(Some(a));
        actor.handle_update(None);
        assert_eq!(
            older_rx
                .try_recv()
                .expect("fallback lane must observe A's capacity update")
                .unwrap()
                .response
                .best_worker,
            a,
        );

        let (plain, mut plain_rx) = make_request("later-plain", 48);
        assert!(enqueue_request_into_actor(
            &queue, &mut actor, plain, None, None
        ));
        actor.handle_update(None);
        assert!(matches!(
            plain_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        assert_eq!(actor.pending.pending_count(), 1);

        slots
            .free(&"older-soft".to_owned(), Instant::now())
            .unwrap();
        updates.record(Some(a));
        actor.handle_update(None);
        assert_eq!(
            plain_rx.try_recv().unwrap().unwrap().response.best_worker,
            a
        );
        assert_eq!(actor.pending.pending_count(), 0);
        slots
            .free(&"later-plain".to_owned(), Instant::now())
            .unwrap();
        slots.free(&"held-b".to_owned(), Instant::now()).unwrap();
        slots.assert_completely_drained(Instant::now());
    }

    #[tokio::test]
    async fn classifier_sequence_hashes_preserve_absence_empty_and_order() {
        use dynamo_admission::{RequestClassifier, RequestClassifierError};

        struct InspectHashes(Option<Vec<u64>>, WorkerWithDpRank);
        impl RequestClassifier for InspectHashes {
            fn classify(
                &mut self,
                request: ClassifyRequest,
                _workers: WorkerCandidates<'_>,
            ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
                assert_eq!(request.sequence_hashes(), self.0.as_deref());
                assert_eq!(request.info().pinned_worker(), Some(self.1));
                Ok(request)
            }
        }

        let profile = PolicyProfile::synthetic(None, dynamo_admission::RouterQueuePolicy::Fcfs);
        let (queue, _slots) = make_queue_with_profile(1, 64, 256, profile);
        let pin = WorkerWithDpRank::new(0, 0);
        for hashes in [None, Some(vec![]), Some(vec![11, 7, 11])] {
            let (mut request, _rx) = make_request("prefix-input", 193);
            request.token_seq = hashes.clone();
            request.pinned_worker = Some(pin);
            let (classified, workers) =
                queue.build_classify_request(&request, Instant::now(), WorkerInputs::NONE);
            assert_eq!(request.token_seq, hashes);
            let mut classifier = InspectHashes(hashes, pin);
            // The classification input owns its copy of the hashes and the pin.
            request.token_seq = Some(vec![99]);
            request.pinned_worker = None;
            workers
                .read(|workers| classifier.classify(classified, workers))
                .unwrap();
            drop(request);
        }
    }

    #[tokio::test]
    async fn classifier_targets_preserve_pins_and_caller_eligibility() {
        let (queue, _slots) = make_queue(2, 16, 64, None);
        let (mut request, _rx) = make_request("targeted", 48);
        let worker = WorkerWithDpRank::new(1, 0);
        let pin = WorkerWithDpRank::new(0, 0);
        let now = Instant::now();

        let mut classified = queue
            .build_classify_request(&request, now, WorkerInputs::NONE)
            .0;
        classified.set_worker_selection_target(worker);
        queue
            .validate_classification(&mut request, classified, now)
            .unwrap();
        assert_eq!(request.affinity_target, Some(worker.into()));

        let mut classified = queue
            .build_classify_request(&request, now, WorkerInputs::NONE)
            .0;
        classified.clear_worker_selection_target();
        queue
            .validate_classification(&mut request, classified, now)
            .unwrap();
        assert!(request.affinity_target.is_none());

        request.pinned_worker = Some(pin);
        let mut classified = queue
            .build_classify_request(&request, now, WorkerInputs::NONE)
            .0;
        assert_eq!(classified.info().pinned_worker(), Some(pin));
        classified.set_worker_selection_target(worker);
        queue
            .validate_classification(&mut request, classified, now)
            .unwrap();
        assert_eq!(request.pinned_worker, Some(pin));
        assert!(request.affinity_target.is_none());
        request.pinned_worker = None;
        request.allowed_worker_ids = Some(HashSet::from([0]));
        let mut classified = queue
            .build_classify_request(&request, now, WorkerInputs::NONE)
            .0;
        classified.set_worker_selection_target(worker);
        queue
            .validate_classification(&mut request, classified, now)
            .unwrap();
        assert_eq!(request.allowed_worker_ids, Some(HashSet::from([0])));
        // The selector still applies the allowlist after a classifier supplies a target.
        let result = queue.select_without_admission(request).await.unwrap();
        assert_eq!(result.response.best_worker, pin);
    }

    #[tokio::test]
    async fn expired_deadline_is_rejected_at_enqueue() {
        let (queue, _slots) = make_queue(1, 16, 64, Some(0.0));
        let (probe, _probe_rx) = make_request("advisory", 64);
        queue.select_without_admission(probe).await.unwrap();
        let (request, response_rx) = make_request("expired-on-arrival", 64);
        queue
            .enqueue_with_due_at_for_test(request, Instant::now())
            .await;
        assert!(matches!(
            response_rx.await.unwrap(),
            Err(KvSchedulerError::DeadlineExceeded)
        ));
        assert_eq!(queue.pending_count(), 0);
        queue.update().await;
        let stats = queue.class_queue_stats(0).unwrap();
        assert_eq!(stats.received_total, 1);
        assert_eq!(stats.rejected_due_time_passed_total, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn parked_request_expires_via_actor_timer() {
        let (queue, _slots) = make_queue(1, 16, 64, Some(0.0));
        let (active, active_rx) = make_request("active", 64);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();

        // The worker is busy, so the deadline-bearing request parks; the actor
        // timer must fire at due_at and reject it without any further command.
        let (parked, parked_rx) = make_request("parked-deadline", 64);
        queue
            .enqueue_with_due_at_for_test(parked, Instant::now() + Duration::from_secs(5))
            .await;
        assert_eq!(queue.pending_count(), 1);

        assert!(matches!(
            parked_rx.await.unwrap(),
            Err(KvSchedulerError::DeadlineExceeded)
        ));
        assert_eq!(queue.pending_count(), 0);
        queue.update().await;
        let stats = queue.class_queue_stats(0).unwrap();
        assert_eq!(stats.received_total, 2);
        assert_eq!(stats.rejected_due_time_passed_total, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn deadline_expiry_during_refresh_is_counted_once() {
        let refresher = Arc::new(BlockingRefresher::new(RefreshedOverlap::default()));
        let (queue, slots) = make_queue_with_blocking_refresher(
            1,
            16,
            64,
            Some(0.0),
            Arc::clone(&refresher),
            ADMISSION_CHANNEL_CAPACITY,
        );
        let (active, active_rx) = make_request("active", 64);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();

        let (request, response_rx) = make_request("expires-during-refresh", 64);
        let mut queue_metadata = queue
            .default_queue_metadata_with_refresh(&request, Instant::now(), None)
            .unwrap();
        queue_metadata.due_at = Some(Instant::now() + Duration::from_secs(30));
        let (ack_tx, ack_rx) = oneshot::channel();
        queue
            .admission_tx
            .send(AdmissionCommand::Enqueue {
                ingress_priority: None,
                request,
                eligibility_refresh: None,
                attempt_tx: None,
                block_hashes: Some(vec![LocalBlockHash(42)]),
                prepared: None,
                queue_metadata,
                lease: None,
                ack_tx,
            })
            .await
            .unwrap();
        ack_rx.await.unwrap();
        slots
            .mark_prefill_completed(&"active".to_string(), decay_now())
            .unwrap();
        slots.free(&"active".to_string(), decay_now()).unwrap();
        tokio::time::advance(Duration::from_secs(11)).await;
        let updating_queue = Arc::clone(&queue);
        let update = tokio::spawn(async move { updating_queue.update().await });
        refresher.wait_for_calls(1).await;
        tokio::time::advance(Duration::from_secs(20)).await;
        refresher.release_one();
        update.await.unwrap();
        assert!(matches!(
            response_rx.await.unwrap(),
            Err(KvSchedulerError::DeadlineExceeded)
        ));
        queue.update().await;
        assert_eq!(queue.pending_count(), 0);
        let stats = queue.class_queue_stats(0).unwrap();
        assert_eq!(stats.received_total, 2);
        assert_eq!(stats.rejected_due_time_passed_total, 1);
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn stalled_refresh_sweeps_expired_entries_without_refreshing_them() {
        let block_size = 16;
        let isl = 64;
        let refresher = Arc::new(BlockingRefresher::new(RefreshedOverlap::default()));
        let (queue, slots) = make_queue_with_blocking_refresher(
            1,
            block_size,
            isl,
            Some(0.0),
            Arc::clone(&refresher),
            ADMISSION_CHANNEL_CAPACITY,
        );

        let (active, active_rx) = make_request("active", isl);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();

        // Two deadline-bearing entries with the same due time: the first is held
        // for a refresh that stalls past both deadlines.
        let ingress_at = Instant::now();
        let due_at = ingress_at + Duration::from_secs(12);
        let mut receivers = Vec::new();
        for (name, hash) in [("stalled", 41), ("swept", 42)] {
            let (queued, queued_rx) = make_request(name, isl);
            let mut classified = queue
                .build_classify_request(&queued, ingress_at, WorkerInputs::NONE)
                .0;
            classified.set_due_at(due_at);
            queue
                .enqueue_admitted_with_block_hashes_and_lease(
                    queued,
                    Some(vec![LocalBlockHash(hash)]),
                    None,
                    None,
                    Some(classified),
                    ingress_at,
                )
                .await;
            receivers.push(queued_rx);
        }
        assert_eq!(queue.pending_count(), 2);

        slots
            .mark_prefill_completed(&"active".to_string(), decay_now())
            .unwrap();
        slots.free(&"active".to_string(), decay_now()).unwrap();
        tokio::time::advance(Duration::from_secs(11)).await;

        let update = {
            let queue = Arc::clone(&queue);
            tokio::spawn(async move { queue.update().await })
        };
        refresher.wait_for_calls(1).await;
        tokio::time::advance(Duration::from_secs(2)).await;
        refresher.release_one();
        // Pre-arm a second release so a regression (refreshing the expired
        // entry) fails the call-count assertion below instead
        // of hanging the test.
        refresher.release_one();
        update.await.unwrap();

        for queued_rx in receivers {
            assert!(matches!(
                queued_rx.await.unwrap(),
                Err(KvSchedulerError::DeadlineExceeded)
            ));
        }
        assert_eq!(queue.pending_count(), 0);
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        slots.assert_completely_drained(decay_now());
    }

    /// The lane key a classifier that keys by session, such as ThunderAgent, would set.
    fn keyed_by_session(request: &SchedulingRequest) -> Option<LaneKey> {
        request
            .session_context
            .as_ref()
            .map(|session| LaneKey::new(session.session_id()))
    }

    impl AdmissionContext {
        /// A request of `class_index` with no attempt sender or lifecycle transfer.
        fn untracked(class_index: usize, due_at: Option<Instant>) -> Self {
            Self {
                class_index,
                due_at,
                attempt_tx: None,
                lifecycle_transfer: None,
                eligibility_refresh: None,
                backend_priority: None,
            }
        }
    }

    impl<
        P: SequencePublisher + 'static,
        C: WorkerConfigLike + Send + Sync + 'static,
        Sel: WorkerSelector<C> + Send + 'static,
        RF: OverlapScoresRefresh + Send + Sync + 'static,
    > SchedulerQueue<P, C, Sel, RF>
    {
        /// Send the actor an `Enqueue` for `request` with `prepared` rows and its default queue
        /// metadata changed by `adjust`. Returns whether the actor acknowledged it.
        async fn enqueue_with(
            &self,
            request: SchedulingRequest,
            prepared: Option<Box<PreparedAdmission>>,
            adjust: impl FnOnce(&mut QueueMetadata, &SchedulingRequest),
        ) -> bool {
            let mut queue_metadata = self
                .default_queue_metadata_with_refresh(&request, Instant::now(), None)
                .expect("test request names a configured policy class");
            adjust(&mut queue_metadata, &request);
            let (ack_tx, ack_rx) = oneshot::channel();
            let command = AdmissionCommand::Enqueue {
                ingress_priority: None,
                request,
                eligibility_refresh: None,
                attempt_tx: None,
                block_hashes: None,
                prepared,
                queue_metadata,
                lease: None,
                ack_tx,
            };
            self.admission_tx
                .send(command)
                .await
                .expect("scheduler queue actor gone");
            ack_rx.await.is_ok()
        }

        /// Enqueue a request in the lane keyed by its session id, as a classifier such as
        /// ThunderAgent keys it.
        async fn enqueue_keyed_by_session_for_test(&self, request: SchedulingRequest) {
            let keyed = |metadata: &mut QueueMetadata, request: &SchedulingRequest| {
                metadata.lane_key = keyed_by_session(request)
            };
            self.enqueue_with(request, None, keyed).await;
        }

        /// Enqueue a request that expires at `due_at`.
        async fn enqueue_with_due_at_for_test(&self, request: SchedulingRequest, due_at: Instant) {
            self.enqueue_with(request, None, |metadata, _| metadata.due_at = Some(due_at))
                .await;
        }
    }

    fn in_session(request: &mut SchedulingRequest, session_id: &str) {
        request.session_context = Some(dynamo_router_protocol::session::SessionContext::new(
            session_id.into(),
            None,
            None,
            None,
        ));
    }

    #[tokio::test]
    async fn keyed_exclusive_affinity_head_falls_back_from_a_target_past_reject_thresholds() {
        let a = WorkerWithDpRank::new(0, 0);
        let b = WorkerWithDpRank::new(1, 0);
        // A rank past 32 tokens, half its prefill budget, is over the class limit and over
        // the host's reject threshold.
        let (queue, _slots, _configs) = make_queue_with_profile_sender_and_reject(
            2,
            16,
            64,
            PolicyProfile::synthetic(Some(0.5), RouterQueuePolicy::Fcfs),
            Some(Arc::new(half_budget_reject)),
        );
        let (mut held, held_rx) = make_request("held-a", 48);
        held.pinned_worker = Some(a);
        queue.enqueue(held).await;
        assert_eq!(held_rx.await.unwrap().unwrap().response.best_worker, a);

        // The classifier's lane key takes the head out of the affinity lanes. Its target
        // is host-full, so it may go to the idle worker.
        let (mut keyed, mut keyed_rx) = make_request("keyed", 16);
        keyed.affinity_target = Some(a.into());
        in_session(&mut keyed, "session");
        queue.enqueue_keyed_by_session_for_test(keyed).await;
        assert_eq!(
            keyed_rx.try_recv().unwrap().unwrap().response.best_worker,
            b
        );
        assert_eq!(queue.pending_count(), 0);
    }

    /// A gate that sends every head to one worker.
    struct TargetGate(WorkerWithDpRank);

    impl DispatchGate for TargetGate {
        fn check(&self, _head: &DispatchHead<'_>) -> DispatchDecision {
            DispatchDecision::Go {
                target: Some(self.0),
                backend_priority: None,
            }
        }
    }

    #[tokio::test]
    async fn exclusive_affinity_head_queues_on_the_gate_target_not_its_own() {
        let a = WorkerWithDpRank::new(0, 0);
        let b = WorkerWithDpRank::new(1, 0);
        // The request's own target is `a` and the gate names `b`. A rank past 32 tokens,
        // half its prefill budget, is over the class limit.
        for full in [a, b] {
            let (queue, _slots, _configs) = make_queue_with_profile_sender_and_reject(
                2,
                16,
                64,
                PolicyProfile::synthetic(Some(0.5), RouterQueuePolicy::Fcfs),
                None,
            );
            assert!(
                queue
                    .install_dispatch_gate(Arc::new(TargetGate(b)))
                    .is_some()
            );
            let (mut held, held_rx) = make_request("held", 48);
            held.pinned_worker = Some(full);
            queue.enqueue(held).await;
            assert_eq!(held_rx.await.unwrap().unwrap().response.best_worker, full);

            let (mut request, mut rx) = make_request("request", 16);
            request.affinity_target = Some(a.into());
            queue.enqueue(request).await;
            if full == a {
                assert_eq!(rx.try_recv().unwrap().unwrap().response.best_worker, b);
            } else {
                assert!(matches!(
                    rx.try_recv(),
                    Err(oneshot::error::TryRecvError::Empty)
                ));
                assert_eq!(queue.pending_count(), 1);
            }
        }
    }

    /// A gate that holds every head without a deadline and counts how often it is asked.
    struct CountingHoldGate {
        checks: AtomicUsize,
        recheck: OnceLock<DispatchRecheck>,
    }

    impl DispatchGate for CountingHoldGate {
        fn check(&self, _head: &DispatchHead<'_>) -> DispatchDecision {
            self.checks.fetch_add(1, Ordering::SeqCst);
            DispatchDecision::Hold { until: None }
        }

        fn attach(&self, recheck: DispatchRecheck) {
            let _ = self.recheck.set(recheck);
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn capacity_change_does_not_re_ask_gate_held_lanes() {
        let (queue, _slots) = make_queue(1, 16, 256, Some(0.0));
        let gate = Arc::new(CountingHoldGate {
            checks: AtomicUsize::new(0),
            recheck: OnceLock::new(),
        });
        let recheck = queue
            .install_dispatch_gate(Arc::clone(&gate) as Arc<dyn DispatchGate>)
            .expect("no gate is installed yet");
        gate.attach(recheck.clone());
        for (request_id, session) in [("a1", "a"), ("b1", "b")] {
            let (mut request, _rx) = make_request(request_id, 256);
            in_session(&mut request, session);
            queue.enqueue_keyed_by_session_for_test(request).await;
        }
        assert_eq!(queue.pending_count(), 2);
        let held = gate.checks.load(Ordering::SeqCst);
        assert!(held >= 2, "each head was asked once on arrival");

        // A freed worker cannot release a head the gate holds: the gate is not asked again.
        queue.capacity_changed(Some(WorkerWithDpRank::new(0, 0)));
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(gate.checks.load(Ordering::SeqCst), held);

        // The gate's own wake re-asks both held lanes.
        gate.recheck.get().expect("gate attached").notify();
        let deadline = Instant::now() + Duration::from_secs(2);
        while gate.checks.load(Ordering::SeqCst) < held + 2 {
            assert!(
                Instant::now() < deadline,
                "gate wake should re-ask held lanes"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(gate.checks.load(Ordering::SeqCst), held + 2);
        assert_eq!(queue.pending_count(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn readiness_probe_preserves_a_nominated_lanes_hold_until_dispatch() {
        #[derive(Default)]
        struct Gate {
            open: AtomicBool,
            nominated: AtomicBool,
        }
        impl DispatchGate for Gate {
            fn prepare(
                &self,
                _is_lane_head: &dyn Fn(LaneKey, &str) -> bool,
                can_dispatch: &mut dyn FnMut(LaneKey, &str, Option<WorkerWithDpRank>) -> bool,
            ) {
                let fits = self.open.load(Ordering::Relaxed)
                    && can_dispatch(LaneKey::new("tenant"), "request", None);
                self.nominated.store(fits, Ordering::Relaxed);
            }

            fn check(&self, _: &DispatchHead<'_>) -> DispatchDecision {
                if self.nominated.load(Ordering::Relaxed) {
                    DispatchDecision::go(None)
                } else {
                    DispatchDecision::Hold { until: None }
                }
            }
        }

        let (queue, slots) = make_queue(1, 16, 256, Some(0.5));
        let gate = Arc::new(Gate::default());
        assert!(
            queue
                .install_dispatch_gate(Arc::clone(&gate) as Arc<dyn DispatchGate>)
                .is_some()
        );
        let mut actor = actor_for_test(&queue, &slots);
        let (request, mut rx) = make_request("request", 16);
        let mut metadata = queue
            .default_queue_metadata_with_refresh(&request, Instant::now(), None)
            .unwrap();
        let key = LaneKey::new("tenant");
        metadata.lane_key = Some(key);
        actor.handle_enqueue(request, None, None, None, None, None, metadata, None);
        actor.handle_update(None);
        let lane = QueueLane::Keyed(key);
        assert_eq!(
            actor.pending.class_lane_block_reason(0, lane),
            Some(BlockReason::Gate)
        );

        gate.open.store(true, Ordering::Relaxed);
        assert!(actor.has_dispatchable_ready_head());
        assert_eq!(
            actor.pending.class_lane_block_reason(0, lane),
            Some(BlockReason::Gate)
        );

        actor.handle_update(None);
        assert_eq!(
            rx.try_recv().unwrap().unwrap().response.best_worker,
            WorkerWithDpRank::new(0, 0)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn prepare_reports_the_lane_head_the_queue_would_dispatch() {
        /// Holds every head and records, on each pass, which of the two requests heads the lane.
        #[derive(Default)]
        struct Gate(parking_lot::Mutex<Vec<(bool, bool, bool)>>);
        impl DispatchGate for Gate {
            fn prepare(
                &self,
                is_lane_head: &dyn Fn(LaneKey, &str) -> bool,
                _can_dispatch: &mut dyn FnMut(LaneKey, &str, Option<WorkerWithDpRank>) -> bool,
            ) {
                let lane = LaneKey::new("session");
                self.0.lock().push((
                    is_lane_head(lane, "older"),
                    is_lane_head(lane, "urgent"),
                    is_lane_head(LaneKey::new("other"), "older"),
                ));
            }

            fn check(&self, _: &DispatchHead<'_>) -> DispatchDecision {
                DispatchDecision::Hold { until: None }
            }
        }

        let (queue, slots) = make_queue(1, 16, 256, Some(0.5));
        let gate = Arc::new(Gate::default());
        assert!(
            queue
                .install_dispatch_gate(Arc::clone(&gate) as Arc<dyn DispatchGate>)
                .is_some()
        );
        let mut actor = actor_for_test(&queue, &slots);
        let mut receivers = Vec::new();
        for (request_id, strict_priority) in [("older", 0), ("urgent", 1)] {
            let (mut request, rx) = make_request(request_id, 16);
            request.caller_hints.strict_priority = strict_priority;
            receivers.push(rx);
            let mut metadata = queue
                .default_queue_metadata_with_refresh(&request, Instant::now(), None)
                .unwrap();
            metadata.lane_key = Some(LaneKey::new("session"));
            actor.handle_enqueue(request, None, None, None, None, None, metadata, None);
            actor.handle_update(None);
        }

        let passes = gate.0.lock();
        // Alone in the lane, the older request heads it.
        assert_eq!(passes.first(), Some(&(true, false, false)));
        // The newer request outranks it, so only the newer one heads the lane now.
        assert_eq!(passes.last(), Some(&(false, true, false)));
        drop(passes);
        assert_eq!(actor.pending.pending_count(), 2);
    }

    /// A gate that holds every head until a test-set instant; `None` holds with no deadline.
    struct DeadlineGate(parking_lot::Mutex<Option<Instant>>);

    impl DispatchGate for DeadlineGate {
        fn check(&self, _head: &DispatchHead<'_>) -> DispatchDecision {
            DispatchDecision::Hold {
                until: *self.0.lock(),
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn cleanup_that_exposes_a_held_root_arms_its_gate_deadline() {
        let (queue, slots) = make_queue(1, 16, 256, Some(0.5));
        let gate = Arc::new(DeadlineGate(parking_lot::Mutex::new(None)));
        assert!(
            queue
                .install_dispatch_gate(Arc::clone(&gate) as Arc<dyn DispatchGate>)
                .is_some()
        );
        let mut actor = actor_for_test(&queue, &slots);
        let metadata = |request: &SchedulingRequest| {
            queue
                .default_queue_metadata_with_refresh(request, Instant::now(), None)
                .unwrap()
        };

        // Session a's lane is held with no deadline: nothing is armed.
        let head_transfer = Arc::new(AdmissionLifecycleTransfer::new("head".to_string()));
        let (mut head, _head_rx) = make_request("head", 64);
        in_session(&mut head, "a");
        let mut head_metadata = metadata(&head);
        head_metadata.lane_key = keyed_by_session(&head);
        actor.handle_enqueue(
            head,
            None,
            None,
            Some(Arc::clone(&head_transfer)),
            None,
            None,
            head_metadata,
            None,
        );
        let (mut next, _next_rx) = make_request("next", 64);
        in_session(&mut next, "a");
        let mut next_metadata = metadata(&next);
        next_metadata.lane_key = keyed_by_session(&next);
        actor.handle_enqueue(next, None, None, None, None, None, next_metadata, None);
        actor.handle_update(Some(RecheckScope::All));
        assert_eq!(actor.gate_recheck_at, None);

        // Cancelling the head exposes `next`, which the gate now holds until a deadline.
        let until = Instant::now() + Duration::from_secs(5);
        *gate.0.lock() = Some(until);
        actor.cleanup.enqueue(head_transfer);
        assert!(!actor.drain_cleanup());
        assert_eq!(actor.gate_recheck_at, Some(until));
    }

    impl<P: SequencePublisher, C: WorkerConfigLike, Sel: WorkerSelector<C>>
        SchedulerQueueActor<P, C, Sel>
    {
        fn due_times(&self) -> Vec<Option<Instant>> {
            (0..self.pending.class_count())
                .map(|class_index| self.pending.next_due_at(class_index))
                .collect()
        }
    }

    // The caller drives this actor directly. Its hints are separate from the
    // idle actor spawned by make_queue, so tests control notification ordering.
    fn actor_for_test(
        queue: &SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>,
        slots: &Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
    ) -> SchedulerQueueActor<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector> {
        actor_with_selector_for_test(queue, slots, DefaultWorkerSelector::new(None, "test"))
    }

    fn actor_with_selector_for_test<
        QueueSel: WorkerSelector<SimpleWorkerConfig>,
        Sel: WorkerSelector<SimpleWorkerConfig>,
    >(
        queue: &SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, QueueSel>,
        slots: &Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
        selector: Sel,
    ) -> SchedulerQueueActor<NoopSequencePublisher, SimpleWorkerConfig, Sel> {
        SchedulerQueueActor {
            // Commands go to the queue's own actor; this one sees a closed channel.
            commands: CommandInbox::new(mpsc::channel(1).1),
            pending: PolicyQueue::with_class_budget_expiry(&queue.profile),
            cleanup: Arc::clone(&queue.cleanup),
            capacity_updates: Arc::new(CapacityUpdates::new()),
            capacity_workers: FxHashSet::default(),
            profile: Arc::clone(&queue.profile),
            class_counters: Arc::clone(&queue.class_counters),
            slots: ActorSlots::new(Arc::clone(slots), Arc::clone(&queue.actor_writes)),
            workers_with_configs: queue.workers_with_configs.clone(),
            engine_index: EngineIndex::from_configs(&queue.workers_with_configs.borrow()),
            workers_generation: Arc::clone(&queue.workers_generation),
            candidate_preparer: Arc::clone(&queue.candidate_preparer),
            turn_prepared: TurnPrepared::default(),
            projected_loads: FxHashMap::with_capacity_and_hasher(8, Default::default()),
            full_ranks: FullRankCounts::default(),
            gate_full_ranks: FullRankCounts::default(),
            class_room: Vec::new(),
            reread_ranks: Vec::new(),
            block_size: 16,
            selector,
            prefill_load_estimator: None,
            head_refresher: None,
            eligibility: queue.eligibility.clone(),
            non_max_overlap_selection_observer: Arc::clone(
                &queue.non_max_overlap_selection_observer,
            ),
            selection_trace: Arc::clone(&queue.selection_trace),
            resident_blocks: Arc::clone(&queue.resident_blocks),
            reject_thresholds: queue.reject_thresholds.clone(),
            dispatch_gate: Arc::clone(&queue.dispatch_gate),
            gate_recheck_at: None,
        }
    }

    async fn enqueue_prepared(
        queue: &SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, CountingPreparedPolicy>,
        request: SchedulingRequest,
        prepared: Option<Box<PreparedAdmission>>,
    ) {
        assert!(queue.enqueue_with(request, prepared, |_, _| {}).await);
    }

    #[test]
    fn actor_write_log_holds_the_latest_writes() {
        let log = ActorWriteLog::new(Arc::new(AtomicU64::new(0)));
        let rank = |id| WorkerWithDpRank::new(id, 0);
        log.record(rank(100));
        log.record(rank(101));
        let ranks = log.written_since(1).unwrap();
        assert_eq!(ranks.collect::<Vec<_>>(), vec![rank(101)]);

        for id in 0..ACTOR_WRITE_LOG as u64 {
            log.record(rank(id));
        }
        // The log wrapped: it still holds every write after the second, not the second.
        assert!(log.written_since(1).is_none());
        let ranks = log.written_since(2).unwrap();
        assert_eq!(ranks.len(), ACTOR_WRITE_LOG);
        assert!(ranks.eq((0..ACTOR_WRITE_LOG as u64).map(rank)));
    }

    #[tokio::test]
    async fn prepared_rows_see_bookings_made_after_preparation() {
        // With two workers the actor projects again; with 32 it re-reads only the rank it
        // booked since the caller projected. The picker reads `LOAD` rows, or the active
        // request counts the rows carry.
        for (workers, counts_only) in [(2, false), (32, false), (2, true), (32, true)] {
            let picker: Box<dyn dynamo_worker_selection::WorkerPicker> = if counts_only {
                Box::new(FewestActiveRequests)
            } else {
                Box::new(LeastLoaded)
            };
            let prepared_queue = make_prepared_queue_with(workers, 1, false, picker);
            let queue = &prepared_queue.queue;
            let (later, later_rx) = make_request("later", 64);
            let prepared = queue.prepare_candidates(&later, None);
            assert!(prepared.is_some());

            let (earlier, earlier_rx) = make_request("earlier", 64);
            queue.enqueue(earlier).await;
            let earlier = earlier_rx.await.unwrap().unwrap().response.best_worker;
            assert_eq!(earlier, WorkerWithDpRank::new(0, 0));

            // The earlier booking moves this request, though its load was read before it.
            enqueue_prepared(queue, later, prepared).await;
            let later = later_rx.await.unwrap().unwrap().response.best_worker;
            assert_eq!(
                later,
                WorkerWithDpRank::new(1, 0),
                "{workers} workers, counts only: {counts_only}"
            );
            assert_eq!(prepared_queue.prepared_selections(), 2);
        }
    }

    #[tokio::test]
    async fn prepared_rows_see_a_release_the_actor_applied_after_preparation() {
        // 32 workers, so the actor re-reads only the rank it wrote since the caller's pass.
        let prepared_queue = make_prepared_queue_with(32, 1, false, Box::new(LeastLoaded));
        let mut actor = actor_with_selector_for_test(
            &prepared_queue.queue,
            &prepared_queue.slots,
            counting_policy(
                &prepared_queue.prepared_selections,
                false,
                Box::new(LeastLoaded),
            ),
        );
        // The caller reads worker 0 while it holds a booking.
        let held = book_directly(&prepared_queue.slots, "held");
        let (request, mut rx) = make_request("request", 64);
        let prepared = prepared_queue.queue.prepare_candidates(&request, None);
        assert!(prepared.is_some());

        // A lease dropped after the actor booked its request is the release the actor applies.
        let transfer = Arc::new(AdmissionLifecycleTransfer::new("held".to_string()));
        transfer.arm_booking(held);
        actor.cleanup.enqueue(transfer);
        actor.drain_cleanup();

        // The release makes worker 0 the least loaded again, though its load was read
        // before it.
        let context = AdmissionContext::untracked(0, None);
        assert_eq!(
            actor.admit_one(context, request, Instant::now(), prepared),
            Admission::Booked
        );
        assert_eq!(
            rx.try_recv().unwrap().unwrap().response.best_worker,
            WorkerWithDpRank::new(0, 0)
        );
        assert_eq!(prepared_queue.prepared_selections(), 1);
    }

    #[tokio::test]
    async fn turn_prepared_rows_last_one_turn_and_no_refresh() {
        let prepared_queue = make_prepared_queue();
        let (request, _rx) = make_request("request", 64);
        let prepare = || prepared_queue.queue.prepare_candidates(&request, None);
        let mut turn_prepared = TurnPrepared::default();

        // The turn that received the request takes its rows, once.
        turn_prepared.begin_turn();
        let arrival = turn_prepared.turn();
        turn_prepared.stash(prepare());
        assert!(turn_prepared.take_for(arrival, false).is_some());
        assert!(turn_prepared.take_for(arrival, false).is_none());

        // A refresh replaced the overlap the rows were built from.
        turn_prepared.stash(prepare());
        assert!(turn_prepared.take_for(arrival, true).is_none());

        // The next turn drops them.
        turn_prepared.begin_turn();
        let next = turn_prepared.turn();
        assert!(turn_prepared.take_for(next, false).is_none());

        // A request that arrived in an earlier turn does not take this turn's rows.
        turn_prepared.stash(prepare());
        assert!(turn_prepared.take_for(arrival, false).is_none());
    }

    #[rstest::rstest]
    #[case::decoders_only(false)]
    #[case::prefilling_sibling(true)]
    #[tokio::test]
    async fn prepared_rows_read_decode_progress_at_actor_selection(
        #[case] prefilling_sibling: bool,
    ) {
        use dynamo_slot_tracker::host::{DecodeProgressUpdate, SequenceRequest};
        use dynamo_worker_selection::{
            WorkerInputView, WorkerPicker, WorkerSelectionPolicy, WorkerSelectionRequest,
        };

        struct ProgressPicker {
            prefilling_sibling: bool,
        }
        impl WorkerPicker for ProgressPicker {
            fn required_worker_inputs(&self) -> WorkerInputs {
                WorkerInputs::DECODE_PROGRESS
            }

            fn pick(
                &self,
                _request: &WorkerSelectionRequest<'_>,
                input: WorkerInputView<'_>,
            ) -> Result<usize, dynamo_worker_selection::host::WorkerSelectionPolicyError>
            {
                use dynamo_worker_selection::experimental::decode_progress::DecodeProgressByRow;
                let row = input
                    .candidates()
                    .iter()
                    .position(|row| row.worker().worker_id == 0)
                    .unwrap();
                let expected_budget = 7 * 120 + 48;
                let complete = input.decode_progress(row);
                if self.prefilling_sibling {
                    assert!(complete.is_none());
                } else {
                    assert_eq!(complete.unwrap().remaining_token_budget(), expected_budget);
                }
                let partial = input.partial_decode_progress(row).unwrap();
                assert_eq!(partial.observed_requests(), 8);
                assert_eq!(
                    partial.unknown_requests(),
                    usize::from(self.prefilling_sibling)
                );
                assert_eq!(partial.observed_remaining_token_budget(), expected_budget);
                Ok(input
                    .candidates()
                    .iter()
                    .position(|row| row.worker().worker_id == 1)
                    .unwrap())
            }
        }
        let prepared_selections = Arc::new(AtomicUsize::new(0));
        let policy = || CountingPreparedPolicy {
            inner: WorkerSelectionPolicy::new(
                "test",
                vec![],
                Box::new(ProgressPicker { prefilling_sibling }),
            ),
            prepared_selections: Arc::clone(&prepared_selections),
        };
        let (queue, slots) = make_queue_with_custom_selector(2, 16, 64, None, policy());
        let mut actor = actor_with_selector_for_test(&queue, &slots, policy());
        let worker = WorkerWithDpRank::new(0, 0);
        let book = |request_id: &str| {
            slots
                .add_request_if_registered_admitted(
                    SequenceRequest {
                        request_id: request_id.to_owned(),
                        token_sequence: None,
                        expected_output_tokens: Some(128),
                        track_prefill_tokens: false,
                        prefill_load_hint: None,
                        worker,
                    },
                    Instant::now(),
                )
                .unwrap()
        };
        let add_decoder = |index| {
            let request_id = format!("background-{index}");
            let attempt = book(&request_id);
            slots
                .mark_prefill_completed(&request_id, Instant::now())
                .unwrap();
            slots
                .update_output_if_booking(
                    &request_id,
                    worker,
                    attempt,
                    0,
                    None,
                    Some(DecodeProgressUpdate::observed(128, 8)),
                )
                .unwrap();
            (request_id, attempt)
        };
        let (request_id, attempt) = add_decoder(0);
        for index in 1..8 {
            add_decoder(index);
        }
        let (request, mut rx) = make_request("prepared-progress", 16);
        let prepared = queue.prepare_candidates(&request, None);
        assert!(prepared.is_some());
        if prefilling_sibling {
            book("prefilling-sibling");
        }
        slots
            .update_output_if_booking(
                &request_id,
                worker,
                attempt,
                0,
                None,
                Some(DecodeProgressUpdate::observed(128, 80)),
            )
            .unwrap();
        actor.refresh_workers_generation();
        assert_eq!(
            actor.with_projected_loads(
                request,
                Instant::now(),
                prepared,
                |actor, request, prepared| {
                    actor.admit_one_projected(
                        AdmissionContext::untracked(0, None),
                        request,
                        prepared,
                    )
                }
            ),
            Admission::Booked
        );
        assert_eq!(
            rx.try_recv().unwrap().unwrap().response.best_worker,
            WorkerWithDpRank::new(1, 0)
        );
        assert_eq!(prepared_selections.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn prepared_load_is_adopted_behind_a_full_channel() {
        let prepared_queue = make_prepared_queue_with(2048, 1, false, Box::new(LeastLoaded));
        let mut actor = actor_with_selector_for_test(
            &prepared_queue.queue,
            &prepared_queue.slots,
            counting_policy(
                &prepared_queue.prepared_selections,
                false,
                Box::new(LeastLoaded),
            ),
        );
        let (last, _last_rx) = make_request("last", 64);
        let mut prepared = prepared_queue
            .queue
            .prepare_candidates(&last, None)
            .unwrap();

        // The most commands ahead of a caller when it sends: the rest of a full channel and
        // the batch the actor took. Each books, which is one actor write.
        for index in 0..ADMISSION_CHANNEL_CAPACITY + ADMISSION_BATCH - 1 {
            let (request, _rx) = make_request(&format!("ahead-{index}"), 64);
            let admission = actor.with_projected_loads(
                request,
                Instant::now(),
                None,
                |actor, request, prepared| {
                    actor.admit_one_projected(
                        AdmissionContext::untracked(0, None),
                        request,
                        prepared,
                    )
                },
            );
            assert_eq!(admission, Admission::Booked);
        }

        // Otherwise the actor projects all 2048 ranks itself, for every booking in a backlog.
        let overlap = actor.projects_overlap();
        assert!(
            actor
                .adopt_prepared_load(&mut prepared, &last, overlap, None)
                .is_some()
        );
    }

    #[tokio::test]
    async fn prepared_rows_are_rebuilt_when_selection_inputs_change() {
        for change in ["configuration", "availability", "overload"] {
            let prepared_queue = make_prepared_queue();
            let (request, rx) = make_request("request", 64);
            let prepared = prepared_queue.queue.prepare_candidates(&request, None);
            // Each change rules worker 0 out after the rows were prepared.
            match change {
                "configuration" => prepared_queue.cfg_tx.send_modify(|configs| {
                    configs.remove(&0);
                }),
                "availability" => {
                    *prepared_queue.available.lock().unwrap() = Some(Arc::new(HashSet::from([1])))
                }
                _ => {
                    *prepared_queue.overloaded.lock().unwrap() = Some(Arc::new(HashSet::from([0])))
                }
            }

            enqueue_prepared(&prepared_queue.queue, request, prepared).await;
            let selected = rx.await.unwrap().unwrap().response.best_worker;
            assert_eq!(selected, WorkerWithDpRank::new(1, 0), "{change}");
            assert_eq!(prepared_queue.prepared_selections(), 0, "{change}");
        }
    }

    /// Reject thresholds under which a rank past 32 tokens, half its prefill budget, is full.
    fn half_budget_reject() -> BusyThresholds {
        BusyThresholds::default().with_prefill_busy_threshold_frac(Some(0.5))
    }

    /// Book `tokens` of prefill on `worker`, as a pinned request.
    async fn hold_prefill(
        queue: &SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, CountingPreparedPolicy>,
        request_id: &str,
        worker: WorkerWithDpRank,
        tokens: usize,
    ) {
        let (mut held, held_rx) = make_request(request_id, tokens);
        held.pinned_worker = Some(worker);
        queue.enqueue(held).await;
        held_rx.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn prepared_rows_drop_only_workers_whose_every_rank_is_full() {
        let prepared_queue = make_prepared_queue_with(2, 2, false, Box::new(LeastLoaded));
        let queue = &prepared_queue.queue;
        *prepared_queue.reject.lock().unwrap() = half_budget_reject();
        let select = |request_id: &'static str| async move {
            let (request, rx) = make_request(request_id, 16);
            let prepared = queue.prepare_candidates(&request, None);
            enqueue_prepared(queue, request, prepared).await;
            rx.await.unwrap()
        };

        // One full rank leaves worker 0 eligible: its other rank is the least loaded.
        hold_prefill(queue, "held-0-0", WorkerWithDpRank::new(0, 0), 48).await;
        let selected = select("one-rank-full").await.unwrap().response.best_worker;
        assert_eq!(selected, WorkerWithDpRank::new(0, 1));

        // Both ranks full: worker 0's rows are dropped.
        hold_prefill(queue, "held-0-1", WorkerWithDpRank::new(0, 1), 48).await;
        let selected = select("worker-full").await.unwrap().response.best_worker;
        assert_eq!(selected, WorkerWithDpRank::new(1, 0));

        hold_prefill(queue, "held-1-0", WorkerWithDpRank::new(1, 0), 48).await;
        hold_prefill(queue, "held-1-1", WorkerWithDpRank::new(1, 1), 48).await;
        assert!(matches!(
            select("all-full").await,
            Err(KvSchedulerError::AllEligibleWorkersOverloaded)
        ));
        assert_eq!(prepared_queue.prepared_selections(), 3);
    }

    #[tokio::test]
    async fn prepared_full_ranks_count_a_rank_the_actor_filled_after_preparation() {
        let prepared_queue = make_prepared_queue_with(32, 1, false, Box::new(LeastLoaded));
        *prepared_queue.reject.lock().unwrap() = half_budget_reject();
        let mut actor = actor_with_selector_for_test(
            &prepared_queue.queue,
            &prepared_queue.slots,
            counting_policy(&Arc::default(), false, Box::new(LeastLoaded)),
        );
        let admit = |actor: &mut SchedulerQueueActor<_, _, _>, request, prepared| {
            let context = AdmissionContext::untracked(0, None);
            actor.admit_one(context, request, Instant::now(), prepared)
        };
        // Fill a rank past its limit with a booking of this actor's.
        let mut held = Vec::new();
        let mut fill = |actor: &mut SchedulerQueueActor<_, _, _>, worker_id| {
            let (mut request, rx) = make_request(&format!("held-{worker_id}"), 48);
            request.pinned_worker = Some(WorkerWithDpRank::new(worker_id, 0));
            assert_eq!(admit(actor, request, None), Admission::Booked);
            held.push(rx);
        };

        // The caller's pass finds room on worker 0 alone; the actor fills it before it
        // admits the request.
        for worker_id in 1..32 {
            fill(&mut actor, worker_id);
        }
        let (request, mut rx) = make_request("request", 16);
        let prepared = prepared_queue.queue.prepare_candidates(&request, None);
        fill(&mut actor, 0);

        // The actor judges again the rank it wrote, in the caller's load: a pass of its
        // own would have projected worker 0's new load.
        let own_pass = actor.projected_loads.clone();
        assert_eq!(admit(&mut actor, request, prepared), Admission::Refused);
        assert!(matches!(
            rx.try_recv().unwrap(),
            Err(KvSchedulerError::AllEligibleWorkersOverloaded)
        ));
        assert_eq!(actor.projected_loads, own_pass);
    }

    #[tokio::test]
    async fn prepared_rows_are_rebuilt_for_an_exclusive_affinity_target_once_a_rank_is_full() {
        let prepared_queue = make_prepared_queue_with(2, 1, true, Box::new(LeastLoaded));
        let queue = &prepared_queue.queue;
        *prepared_queue.reject.lock().unwrap() = half_budget_reject();
        hold_prefill(queue, "held", WorkerWithDpRank::new(0, 0), 48).await;

        // Preparation held only the full target's rows; selection, which sees the target
        // full, routes like any request.
        let (mut request, rx) = make_request("request", 16);
        request.affinity_target = Some(dynamo_session_affinity::WorkerAffinityTarget::new(0, None));
        let prepared = queue.prepare_candidates(&request, None);
        assert!(prepared.is_some());
        enqueue_prepared(queue, request, prepared).await;
        assert_eq!(
            rx.await.unwrap().unwrap().response.best_worker,
            WorkerWithDpRank::new(1, 0)
        );
        assert_eq!(prepared_queue.prepared_selections(), 0);
    }

    /// A soft target whose named rank is full stops restricting selection, though its worker
    /// still has an idle rank.
    #[tokio::test]
    async fn exclusive_affinity_target_rank_is_released_once_that_rank_is_full() {
        let prepared_queue = make_prepared_queue_with(2, 2, true, Box::new(LeastLoaded));
        let queue = &prepared_queue.queue;
        *prepared_queue.reject.lock().unwrap() = half_budget_reject();
        let target = WorkerWithDpRank::new(0, 0);
        hold_prefill(queue, "held", target, 48).await;

        let (mut request, rx) = make_request("request", 16);
        request.affinity_target = Some(dynamo_session_affinity::WorkerAffinityTarget::new(
            target.worker_id,
            Some(target.dp_rank),
        ));
        queue.enqueue(request).await;
        let selected = tokio::time::timeout(Duration::from_secs(1), rx)
            .await
            .expect("selection must not wait on the full target rank")
            .unwrap()
            .unwrap()
            .response
            .best_worker;
        assert_ne!(
            selected, target,
            "the full target rank must not restrict selection"
        );
    }

    #[tokio::test]
    async fn prepared_rows_are_rebuilt_when_the_gate_changes_an_exclusive_affinity_target() {
        let prepared_queue = make_prepared_queue_with(2, 1, true, Box::new(LeastLoaded));
        let queue = &prepared_queue.queue;
        let gate_target = WorkerWithDpRank::new(1, 0);
        assert!(
            queue
                .install_dispatch_gate(Arc::new(TargetGate(gate_target)))
                .is_some()
        );

        // Preparation held only worker 0's rows. Both workers are idle, and the gate sends
        // the request to worker 1 in the turn it arrives.
        let (mut request, rx) = make_request("request", 16);
        request.affinity_target = Some(dynamo_session_affinity::WorkerAffinityTarget::new(0, None));
        let prepared = queue.prepare_candidates(&request, None);
        assert!(prepared.is_some());
        enqueue_prepared(queue, request, prepared).await;
        assert_eq!(rx.await.unwrap().unwrap().response.best_worker, gate_target);
        assert_eq!(prepared_queue.prepared_selections(), 0);
    }

    #[tokio::test]
    async fn prepared_rows_recount_the_best_cached_prefix_without_full_workers() {
        let prepared_queue = make_prepared_queue();
        let queue = &prepared_queue.queue;
        *prepared_queue.reject.lock().unwrap() = half_budget_reject();
        hold_prefill(queue, "held", WorkerWithDpRank::new(0, 0), 48).await;

        // Worker 0 caches the longest prefix but is full, so only worker 1's prefix counts.
        let (mut request, rx) = make_request("request", 64);
        request.overlap.tier_overlap_blocks.device = FxHashMap::from_iter([
            (WorkerWithDpRank::new(0, 0), 3),
            (WorkerWithDpRank::new(1, 0), 1),
        ]);
        let prepared = queue.prepare_candidates(&request, None);
        enqueue_prepared(queue, request, prepared).await;
        let response = rx.await.unwrap().unwrap().response;
        assert_eq!(response.best_worker, WorkerWithDpRank::new(1, 0));
        assert_eq!(response.max_raw_cached_tokens, Some(16));
        assert_eq!(prepared_queue.prepared_selections(), 1);
    }

    #[tokio::test]
    async fn prepared_rows_recheck_config_under_selection_borrow() {
        let prepared_queue = make_prepared_queue();
        let mut actor = actor_with_selector_for_test(
            &prepared_queue.queue,
            &prepared_queue.slots,
            counting_policy(
                &prepared_queue.prepared_selections,
                false,
                Box::new(LeastLoaded),
            ),
        );
        let (request, mut rx) = make_request("request", 64);
        let prepared = prepared_queue.queue.prepare_candidates(&request, None);
        assert!(prepared.is_some());

        // Worker 0 leaves after the actor last advanced the generation.
        actor.refresh_workers_generation();
        prepared_queue.cfg_tx.send_modify(|configs| {
            configs.remove(&0);
        });
        assert!(actor.with_projected_loads(
            request,
            Instant::now(),
            prepared,
            |actor, request, prepared| {
                actor.admit_one_projected(AdmissionContext::untracked(0, None), request, prepared)
                    == Admission::Booked
            }
        ));
        let selected = rx.try_recv().unwrap().unwrap().response.best_worker;
        assert_eq!(selected, WorkerWithDpRank::new(1, 0));
        assert_eq!(prepared_queue.prepared_selections(), 0);
    }

    #[tokio::test]
    async fn prepared_rows_are_built_after_a_channel_slot() {
        let prepared_queue = make_prepared_queue();
        let queue = &prepared_queue.queue;
        // Hold every slot, so the enqueue below waits before preparing.
        let held = queue
            .admission_tx
            .reserve_many(queue.admission_tx.max_capacity())
            .await
            .unwrap();
        let (request, rx) = make_request("request", 64);
        let enqueue = tokio::spawn({
            let queue = Arc::clone(queue);
            async move { queue.enqueue(request).await }
        });
        tokio::task::yield_now().await;

        // Worker 0 leaves while the caller waits; rows built after the wait see it.
        *prepared_queue.available.lock().unwrap() = Some(Arc::new(HashSet::from([1])));
        drop(held);
        enqueue.await.unwrap();
        let selected = rx.await.unwrap().unwrap().response.best_worker;
        assert_eq!(selected, WorkerWithDpRank::new(1, 0));
        assert_eq!(prepared_queue.prepared_selections(), 1);
    }

    #[tokio::test]
    async fn enqueue_rechecks_capacity_before_later_shared_admission() {
        for overflow in [false, true] {
            let (queue, slots) = make_queue(1, 16, 64, Some(0.0));
            let mut actor = actor_for_test(&queue, &slots);
            let updates = Arc::new(CapacityUpdates::new());
            actor.capacity_updates = Arc::clone(&updates);
            let worker = WorkerWithDpRank::new(0, 0);

            let (active, mut active_rx) = make_request("active", 64);
            let metadata = queue
                .default_queue_metadata_with_refresh(&active, Instant::now(), None)
                .unwrap();
            assert!(actor.handle_enqueue(active, None, None, None, None, None, metadata, None));
            actor.handle_update(None);
            assert_eq!(
                active_rx.try_recv().unwrap().unwrap().response.best_worker,
                worker
            );

            let (mut older, mut older_rx) = make_request("older-pinned", 64);
            older.pinned_worker = Some(worker);
            let metadata = queue
                .default_queue_metadata_with_refresh(&older, Instant::now(), None)
                .unwrap();
            assert!(actor.handle_enqueue(older, None, None, None, None, None, metadata, None));
            actor.handle_update(None);
            assert!(older_rx.try_recv().is_err());

            slots.free(&"active".to_owned(), Instant::now()).unwrap();
            for _ in 0..if overflow { 257 } else { 1 } {
                updates.record(Some(worker));
            }
            let (later, mut later_rx) = make_request("later-shared", 64);
            let metadata = queue
                .default_queue_metadata_with_refresh(&later, Instant::now(), None)
                .unwrap();
            assert!(actor.handle_enqueue(later, None, None, None, None, None, metadata, None));
            // Force enqueue processing before the capacity select branch.
            actor.handle_update(None);
            assert_eq!(
                older_rx.try_recv().unwrap().unwrap().response.best_worker,
                worker
            );
            assert!(later_rx.try_recv().is_err());
            assert_eq!(actor.pending.pending_count(), 1);

            slots
                .free(&"older-pinned".to_owned(), Instant::now())
                .unwrap();
            updates.record(Some(worker));
            actor.handle_update(None);
            assert_eq!(
                later_rx.try_recv().unwrap().unwrap().response.best_worker,
                worker
            );
            slots
                .free(&"later-shared".to_owned(), Instant::now())
                .unwrap();
            slots.assert_completely_drained(Instant::now());
        }
    }

    #[tokio::test]
    async fn cleanup_progresses_with_admission_commands_and_capacity_wakes() {
        let isl = 64;
        let (queue, slots) = make_queue(1, 16, isl, Some(0.0));
        let (first, first_rx) = make_request("first", isl);
        queue.enqueue(first).await;
        first_rx.await.unwrap().unwrap();
        let (abandoned, abandoned_rx) = make_request("abandoned", isl);
        let lease = queue
            .new_request_lifecycle_lease(Some("abandoned"))
            .unwrap();
        let lease = queue
            .enqueue_with_block_hashes_and_lease(abandoned, None, Some(lease))
            .await
            .unwrap();
        assert_eq!(queue.pending_count(), 1);
        let mut permits = queue
            .admission_tx
            .reserve_many(queue.admission_tx.max_capacity())
            .await
            .unwrap();
        // No permit is available for the dropped lease's Cleanup command.
        drop(abandoned_rx);
        drop(lease);
        assert_eq!(queue.pending_count(), 1);
        let mut responses = Vec::new();
        for _ in 0..ADMISSION_CHANNEL_CAPACITY {
            let (request, _rx) = make_request("probe", isl);
            let (resp_tx, resp_rx) = oneshot::channel();
            permits
                .next()
                .unwrap()
                .send(AdmissionCommand::SelectWithoutAdmission {
                    request,
                    eligibility_refresh: None,
                    resp_tx,
                });
            responses.push(resp_rx);
            queue.capacity_changed(Some(WorkerWithDpRank::new(0, 0)));
        }
        tokio::time::timeout(Duration::from_secs(2), async {
            for response in responses {
                response.await.unwrap().unwrap();
            }
        })
        .await
        .expect("admission commands must progress with capacity wakes");
        assert_eq!(queue.pending_count(), 0);
        drop(permits);
        slots.free(&"first".to_owned(), decay_now()).unwrap();
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test]
    async fn runtime_control_drains_cleanup_when_the_command_channel_was_full() {
        let isl = 64;
        let (queue, slots) = make_queue(1, 16, isl, Some(0.0));
        let request_id = "abandoned";
        let (mut request, response_rx) = make_request(request_id, isl);
        request.mode = ScheduleMode::TrackedWithLifecycle {
            request_id: request_id.to_string(),
        };
        let lease = queue.new_request_lifecycle_lease(Some(request_id)).unwrap();
        let lease = queue
            .enqueue_with_block_hashes_and_lease(request, None, Some(lease))
            .await
            .unwrap();
        response_rx.await.unwrap().unwrap();
        let booked =
            || slots.any_worker_matches_active_tokens(Instant::now(), |_, tokens| tokens != 0);
        let mut permits = queue
            .admission_tx
            .reserve_many(queue.admission_tx.max_capacity())
            .await
            .unwrap();
        // The actor booked the request, so the dropped lease's release is the actor's, and no
        // permit is available for its Cleanup command.
        drop(lease);
        assert!(booked());
        let (response, receiver) = oneshot::channel();
        permits
            .next()
            .unwrap()
            .send(AdmissionCommand::PolicyConfig {
                update: None,
                response,
            });
        let result = tokio::time::timeout(Duration::from_secs(2), receiver)
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(result, Err(RuntimePolicyError::Unsupported)));
        assert!(!booked());
        drop(permits);
        slots.assert_completely_drained(Instant::now());
    }

    #[tokio::test]
    async fn dropped_handle_frees_with_every_admission_permit_held() {
        let isl = 64;
        let (queue, slots) = make_queue(1, 16, isl, Some(0.0));
        let (mut held, held_rx) = make_request("held", isl);
        held.mode = ScheduleMode::TrackedWithLifecycle {
            request_id: "held".to_string(),
        };
        let lease = queue.new_request_lifecycle_lease(Some("held")).unwrap();
        let lease = queue
            .enqueue_with_block_hashes_and_lease(held, None, Some(lease))
            .await
            .unwrap();
        held_rx.await.unwrap().unwrap();
        let booking = lease.commit().expect("the admitted request is booked");
        let (waiting, waiting_rx) = make_request("waiting", isl);
        queue.enqueue(waiting).await;
        assert_eq!(queue.pending_count(), 1);
        let permits = queue
            .admission_tx
            .reserve_many(queue.admission_tx.max_capacity())
            .await
            .unwrap();

        // The drop releases on this task: it needs no command permit and is done on return.
        drop(queue.booking_handle(booking.clone()));
        assert!(!slots.has_booking(&booking));
        // Its capacity wake reaches the actor without a permit and admits the waiting request.
        tokio::time::timeout(Duration::from_secs(2), waiting_rx)
            .await
            .expect("the release must wake the capacity-blocked head")
            .unwrap()
            .unwrap();
        drop(permits);
        slots.free(&"waiting".to_owned(), decay_now()).unwrap();
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test]
    async fn projection_storage_survives_admission_and_errors_without_stale_entries() {
        let (queue, slots) = make_queue(1, 16, 64, None);
        let mut actor = actor_for_test(&queue, &slots);
        let worker = WorkerWithDpRank::new(0, 0);
        let stale = WorkerWithDpRank::new(999, 0);
        let capacity = actor.projected_loads.capacity();
        // The second admission refreshes load after the first booking. The
        // duplicate then exercises booking failure with the same allocation.
        for (id, succeeds) in [("first", true), ("second", true), ("first", false)] {
            actor
                .projected_loads
                .insert(stale, WorkerLoadProjection::default());
            let now = Instant::now();
            let expected = slots.project_worker_loads(None, now);
            let (request, mut rx) = make_request(id, 64);
            let storage = actor.with_projected_loads(request, now, None, |actor, request, _| {
                assert_eq!(request.worker_loads, expected);
                assert!(!request.worker_loads.contains_key(&stale));
                let storage = request.worker_loads.get(&worker).unwrap() as *const _;
                assert_eq!(
                    actor.admit_one_projected(AdmissionContext::untracked(0, None), request, None)
                        == Admission::Booked,
                    succeeds
                );
                assert_eq!(rx.try_recv().unwrap().is_ok(), succeeds);
                assert_eq!(request.worker_loads, expected);
                storage
            });
            assert_eq!(actor.projected_loads.capacity(), capacity);
            assert_eq!(
                actor.projected_loads.get(&worker).unwrap() as *const _,
                storage
            );
        }
        let (mut request, _rx) = make_request("missing-worker", 64);
        request.pinned_worker = Some(stale);
        assert!(
            actor
                .select_without_admission_inner_with_refresh(request, Instant::now(), None)
                .is_err()
        );
        assert_eq!(actor.projected_loads.capacity(), capacity);
        for id in ["first", "second"] {
            slots.free(&id.to_owned(), Instant::now()).unwrap();
        }
        slots.assert_completely_drained(Instant::now());
    }

    #[test]
    fn non_max_overlap_selection_ignores_ties_pins_and_ineligible_workers() {
        let workers = HashMap::from([
            (0, SimpleWorkerConfig::default()),
            (1, SimpleWorkerConfig::default()),
        ]);
        let worker0 = WorkerWithDpRank::new(0, 0);
        let worker1 = WorkerWithDpRank::new(1, 0);
        let (mut request, _rx) = make_request("locality-exclusions", 64);
        request
            .overlap
            .effective_overlap_blocks
            .extend([(worker0, 8.0), (worker1, 8.0)]);
        assert!(
            non_max_overlap_selection(&workers, &request, request.eligibility(), worker1, 8.0)
                .is_none()
        );

        request
            .overlap
            .effective_overlap_blocks
            .insert(worker1, 2.0);
        request.pinned_worker = Some(worker1);
        assert!(
            non_max_overlap_selection(&workers, &request, request.eligibility(), worker1, 2.0)
                .is_none()
        );

        request.pinned_worker = None;
        request.allowed_worker_ids = Some(HashSet::from([worker1.worker_id]));
        assert!(
            non_max_overlap_selection(&workers, &request, request.eligibility(), worker1, 2.0)
                .is_none()
        );
    }

    #[tokio::test]
    async fn scheduler_observer_receives_non_max_overlap_selection() {
        let (queue, _slots) = make_queue_with_custom_selector(
            2,
            16,
            64,
            None,
            MinDecodeSelector { rendezvous: None },
        );
        let worker0 = WorkerWithDpRank::new(0, 0);
        let worker1 = WorkerWithDpRank::new(1, 0);
        let (observer_tx, mut observer_rx) = tokio::sync::mpsc::unbounded_channel();
        assert!(queue.set_non_max_overlap_selection_observer(Arc::new(
            move |request_id, event| {
                observer_tx
                    .send((request_id.to_string(), event))
                    .expect("observer receiver should remain open");
            }
        )));
        let (mut request, response_rx) = make_request("locality-response", 64);
        request
            .overlap
            .effective_overlap_blocks
            .extend([(worker0, 1.0), (worker1, 4.0)]);

        queue.enqueue(request).await;
        let response = response_rx.await.unwrap().unwrap().response;

        assert_eq!(response.best_worker, worker0);
        let event = tokio::time::timeout(Duration::from_secs(1), observer_rx.recv())
            .await
            .expect("observer did not run")
            .expect("observer channel closed");
        assert_eq!(event.1.overlap_blocks_lost(), 3.0);
        assert_eq!(
            event,
            (
                "locality-response".to_string(),
                NonMaxOverlapSelection {
                    selected_worker: worker0,
                    highest_overlap_worker: worker1,
                    highest_overlap_blocks: 4.0,
                    selected_overlap_blocks: 1.0,
                },
            )
        );
    }

    #[tokio::test]
    async fn affinity_pinned_selection_reports_non_max_overlap() {
        let (queue, _slots) = make_queue(2, 16, 64, None);
        let worker0 = WorkerWithDpRank::new(0, 0);
        let worker1 = WorkerWithDpRank::new(1, 0);
        let (observer_tx, mut observer_rx) = tokio::sync::mpsc::unbounded_channel();
        assert!(queue.set_non_max_overlap_selection_observer(Arc::new(
            move |request_id, event| {
                observer_tx
                    .send((request_id.to_string(), event))
                    .expect("observer receiver should remain open");
            }
        )));
        let pinned_request = |request_id: &str, affinity: bool| {
            let (mut request, response_rx) = make_request(request_id, 64);
            request
                .overlap
                .effective_overlap_blocks
                .extend([(worker0, 8.0), (worker1, 2.0)]);
            request.pinned_worker = Some(worker1);
            request.affinity_target = affinity.then(|| worker1.into());
            (request, response_rx)
        };

        // An explicit pin is the caller's choice, not a router decision: no event.
        let (request, response_rx) = pinned_request("explicit-pin", false);
        queue.enqueue(request).await;
        assert_eq!(
            response_rx.await.unwrap().unwrap().response.best_worker,
            worker1
        );

        let (request, response_rx) = pinned_request("affinity-pin", true);
        queue.enqueue(request).await;
        assert_eq!(
            response_rx.await.unwrap().unwrap().response.best_worker,
            worker1
        );

        let event = tokio::time::timeout(Duration::from_secs(1), observer_rx.recv())
            .await
            .expect("observer did not run")
            .expect("observer channel closed");
        assert_eq!(event.1.overlap_blocks_lost(), 6.0);
        assert_eq!(
            event,
            (
                "affinity-pin".to_string(),
                NonMaxOverlapSelection {
                    selected_worker: worker1,
                    highest_overlap_worker: worker0,
                    highest_overlap_blocks: 8.0,
                    selected_overlap_blocks: 2.0,
                },
            )
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(200), observer_rx.recv())
                .await
                .is_err(),
            "explicit pin must not report a non-max-overlap selection"
        );
    }

    #[tokio::test]
    async fn affinity_pinned_selection_reports_best_eligible_raw_cache() {
        let (queue, _slots) = make_queue(2, 16, 64, None);
        let worker0 = WorkerWithDpRank::new(0, 0);
        let worker1 = WorkerWithDpRank::new(1, 0);
        let select = |request_id: &str, affinity: bool, allowed: Option<HashSet<WorkerId>>| {
            let (mut request, response_rx) = make_request(request_id, 64);
            request
                .overlap
                .tier_overlap_blocks
                .device
                .extend([(worker0, 4), (worker1, 1)]);
            request.pinned_worker = Some(worker1);
            request.affinity_target = affinity.then(|| worker1.into());
            request.allowed_worker_ids = allowed;
            let queue = Arc::clone(&queue);
            async move {
                queue.enqueue(request).await;
                response_rx.await.unwrap().unwrap().response
            }
        };

        let response = select("affinity-pin", true, None).await;
        assert_eq!(response.best_worker, worker1);
        assert_eq!(response.selected_raw_cached_tokens, Some(16));
        assert_eq!(response.max_raw_cached_tokens, Some(64));

        // Explicit pins keep measuring against the pinned worker only.
        let response = select("explicit-pin", false, None).await;
        assert_eq!(response.selected_raw_cached_tokens, Some(16));
        assert_eq!(response.max_raw_cached_tokens, Some(16));

        // Routing eligibility still applies: a disallowed worker is not "best eligible".
        let response = select(
            "affinity-pin-disallowed-best",
            true,
            Some(HashSet::from([worker1.worker_id])),
        )
        .await;
        assert_eq!(response.selected_raw_cached_tokens, Some(16));
        assert_eq!(response.max_raw_cached_tokens, Some(16));
    }

    #[tokio::test]
    async fn affinity_selection_is_not_widened_for_filtering_selectors() {
        // A custom selector may reject workers through its own filters, so the host must not
        // count a worker it never saw as the best eligible alternative.
        let (queue, _slots) = make_queue_with_custom_selector(
            2,
            16,
            64,
            None,
            MinDecodeSelector { rendezvous: None },
        );
        let worker0 = WorkerWithDpRank::new(0, 0);
        let worker1 = WorkerWithDpRank::new(1, 0);
        let (observer_tx, mut observer_rx) = tokio::sync::mpsc::unbounded_channel();
        assert!(queue.set_non_max_overlap_selection_observer(Arc::new(
            move |request_id, event| {
                observer_tx
                    .send((request_id.to_string(), event))
                    .expect("observer receiver should remain open");
            }
        )));
        let (mut request, response_rx) = make_request("affinity-pin-custom", 64);
        request
            .overlap
            .effective_overlap_blocks
            .extend([(worker0, 8.0), (worker1, 2.0)]);
        request.pinned_worker = Some(worker1);
        request.affinity_target = Some(worker1.into());

        queue.enqueue(request).await;
        assert_eq!(
            response_rx.await.unwrap().unwrap().response.best_worker,
            worker1
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(200), observer_rx.recv())
                .await
                .is_err(),
            "a filtering selector's affinity pin must not report a non-max-overlap selection"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn scheduler_observer_does_not_block_actor() {
        let (queue, _slots) = make_queue_with_custom_selector(
            2,
            16,
            64,
            None,
            MinDecodeSelector { rendezvous: None },
        );
        let observer_gate = Arc::new((StdMutex::new(false), Condvar::new()));
        let callback_gate = Arc::clone(&observer_gate);
        let (started_tx, mut started_rx) = tokio::sync::mpsc::unbounded_channel();
        let (finished_tx, mut finished_rx) = tokio::sync::mpsc::unbounded_channel();
        assert!(queue.set_non_max_overlap_selection_observer(Arc::new(
            move |_request_id, _event| {
                started_tx.send(()).unwrap();
                let (released, wake) = &*callback_gate;
                let mut released = released.lock().unwrap();
                while !*released {
                    released = wake.wait(released).unwrap();
                }
                finished_tx.send(()).unwrap();
            }
        )));

        let worker0 = WorkerWithDpRank::new(0, 0);
        let worker1 = WorkerWithDpRank::new(1, 0);
        let (mut first, first_rx) = make_request("blocking-observer", 64);
        first
            .overlap
            .effective_overlap_blocks
            .extend([(worker0, 1.0), (worker1, 4.0)]);
        let first_queue = Arc::clone(&queue);
        let first_enqueue = tokio::spawn(async move {
            first_queue.enqueue(first).await;
        });

        tokio::time::timeout(Duration::from_secs(1), started_rx.recv())
            .await
            .expect("observer did not start")
            .expect("observer start channel closed");

        let (second, second_rx) = make_request("actor-remains-responsive", 64);
        tokio::time::timeout(Duration::from_secs(1), queue.enqueue(second))
            .await
            .expect("observer blocked the scheduler actor");

        let (released, wake) = &*observer_gate;
        *released.lock().unwrap() = true;
        wake.notify_one();

        first_enqueue.await.unwrap();
        first_rx.await.unwrap().unwrap();
        second_rx.await.unwrap().unwrap();
        tokio::time::timeout(Duration::from_secs(1), finished_rx.recv())
            .await
            .expect("observer did not finish")
            .expect("observer finish channel closed");
    }

    #[tokio::test]
    async fn scheduler_observer_ignores_advisory_and_abandoned_requests() {
        let (queue, _slots) = make_queue_with_custom_selector(
            2,
            16,
            64,
            None,
            MinDecodeSelector { rendezvous: None },
        );
        let worker0 = WorkerWithDpRank::new(0, 0);
        let worker1 = WorkerWithDpRank::new(1, 0);
        let observed = Arc::new(StdMutex::new(Vec::new()));
        let observer_events = Arc::clone(&observed);
        assert!(queue.set_non_max_overlap_selection_observer(Arc::new(
            move |request_id, event| {
                observer_events
                    .lock()
                    .unwrap()
                    .push((request_id.to_string(), event));
            }
        )));

        let (mut advisory, _advisory_rx) = make_request("locality-advisory", 64);
        advisory
            .overlap
            .effective_overlap_blocks
            .extend([(worker0, 1.0), (worker1, 4.0)]);
        let response = queue.select_without_admission(advisory).await.unwrap();
        assert_eq!(response.response.best_worker, worker0);

        let (mut abandoned, abandoned_rx) = make_request("locality-abandoned", 64);
        abandoned
            .overlap
            .effective_overlap_blocks
            .extend([(worker0, 1.0), (worker1, 4.0)]);
        drop(abandoned_rx);
        queue.enqueue(abandoned).await;

        assert!(observed.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn disabled_queueing_lifecycle_lease_releases_an_admitted_booking_on_cancellation() {
        let isl = 512;
        let (queue, slots) = make_queue(1, 16, isl, None);
        let request_id = "default-path-cancelled";
        let (mut request, response_rx) = make_request(request_id, isl);
        request.mode = ScheduleMode::TrackedWithLifecycle {
            request_id: request_id.to_string(),
        };

        let lease = queue
            .new_request_lifecycle_lease(Some(request_id))
            .expect("lifecycle-tracked request must receive a cancellation lease");
        let lease = queue
            .enqueue_with_block_hashes_and_lease(request, None, Some(lease))
            .await
            .expect("scheduler must return the admitted request lease");
        response_rx
            .await
            .expect("scheduler response sender dropped")
            .expect("request should be admitted before cancellation");

        drop(lease);
        tokio::time::timeout(Duration::from_secs(1), async {
            while slots.any_worker_matches_active_tokens(Instant::now(), |_, tokens| tokens != 0) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("cancellation lease cleanup did not release the admitted booking");
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_cancelled_pending_request_is_not_booked() {
        let isl = 512;
        let (queue, slots) = make_queue(1, 16, isl, Some(0.0));

        let (first, first_rx) = make_request("first", isl);
        queue.enqueue(first).await;
        first_rx
            .await
            .expect("first response sender dropped")
            .expect("first request should be scheduled");

        let (cancelled, cancelled_rx) = make_request("cancelled", isl);
        queue.enqueue(cancelled).await;
        assert_eq!(queue.pending_count(), 1);
        drop(cancelled_rx);

        slots.free(&"first".to_string(), decay_now()).unwrap();
        queue.update().await;

        assert_eq!(queue.pending_count(), 0);
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test]
    async fn dropped_legacy_lease_retracts_pending_request_immediately() {
        let isl = 512;
        let (queue, slots) = make_queue(1, 16, isl, Some(0.0));

        let (first, first_rx) = make_request("legacy-first", isl);
        queue.enqueue(first).await;
        first_rx.await.unwrap().unwrap();

        let (cancelled, cancelled_rx) = make_request("legacy-cancelled", isl);
        let lease = queue
            .new_request_lifecycle_lease(Some("legacy-cancelled"))
            .unwrap();
        let lease = queue
            .enqueue_with_block_hashes_and_lease(cancelled, None, Some(lease))
            .await
            .unwrap();
        assert_eq!(queue.pending_count(), 1);

        drop(cancelled_rx);
        drop(lease);
        tokio::time::timeout(Duration::from_secs(1), async {
            while queue.pending_count() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("legacy lease did not retract pending request");

        slots.free(&"legacy-first".to_owned(), decay_now()).unwrap();
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_strict_priority_drains_before_policy_score() {
        let isl = 512;
        let (queue, slots) = make_queue(1, 16, isl, Some(0.0));

        let (first, first_rx) = make_request("first", isl);
        queue.enqueue(first).await;
        first_rx.await.unwrap().unwrap();

        let (mut low, mut low_rx) = make_request("low", isl);
        low.caller_hints.priority_jump = 10_000.0;
        queue.enqueue(low).await;

        let (mut high, high_rx) = make_request("high", isl);
        high.caller_hints.strict_priority = 1;
        queue.enqueue(high).await;
        assert_eq!(queue.pending_count(), 2);

        slots.free(&"first".to_string(), decay_now()).unwrap();
        queue.update().await;

        let high_response = high_rx.await.unwrap().unwrap();
        assert_eq!(
            high_response.response.best_worker,
            WorkerWithDpRank::new(0, 0)
        );
        assert!(
            low_rx.try_recv().is_err(),
            "lower strict priority should remain queued"
        );

        slots.free(&"high".to_string(), decay_now()).unwrap();
        queue.update().await;
        low_rx.await.unwrap().unwrap();
        assert_eq!(queue.pending_count(), 0);

        slots.free(&"low".to_string(), decay_now()).unwrap();
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_failed_response_delivery_rolls_back_booking() {
        let isl = 512;
        let response_rx = Arc::new(StdMutex::new(None));
        let publisher = DropResponseOnLoadPublisher {
            response_rx: Arc::clone(&response_rx),
        };
        let slots = Arc::new(ActiveSequencesMultiWorker::new(
            publisher,
            16,
            HashMap::from([(0, (0, 1))]),
            false,
            0,
            "test",
        ));
        let (_cfg_tx, cfg_rx) = watch::channel(HashMap::from([(
            0,
            SimpleWorkerConfig {
                max_num_batched_tokens: Some(isl as u64),
                ..Default::default()
            },
        )]));
        let queue = SchedulerQueue::new(
            Arc::clone(&slots),
            cfg_rx,
            PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs),
            16,
            DefaultWorkerSelector::new(None, "test"),
            None,
            None::<Arc<NoopOverlapScoresRefresh>>,
            None,
            None,
            None,
        );

        let (request, receiver) = make_request("delivery-race", isl);
        *response_rx.lock().unwrap() = Some(receiver);
        queue.enqueue(request).await;

        assert!(response_rx.lock().unwrap().is_none());
        slots.assert_completely_drained(decay_now());
    }

    /// Records the replica-sync events the tracker publishes.
    #[derive(Clone, Default)]
    struct RecordingPublisher(Arc<StdMutex<Vec<ActiveSequenceEvent>>>);

    impl SequencePublisher for RecordingPublisher {
        fn enqueue_event(&self, event: ActiveSequenceEvent) -> anyhow::Result<()> {
            self.0.lock().unwrap().push(event);
            Ok(())
        }

        fn publish_scheduler_load(&self, _: dynamo_slot_tracker::SchedulerLoadSnapshot) {}

        fn observe_load(
            &self,
            _: &WorkerWithDpRank,
            _: &str,
            _: dynamo_slot_tracker::LocalWorkerLoad,
        ) {
        }
    }

    #[tokio::test]
    async fn an_expired_release_publishes_no_replica_free() {
        for expired in [false, true] {
            let publisher = RecordingPublisher::default();
            let slots = Arc::new(ActiveSequencesMultiWorker::new(
                publisher.clone(),
                16,
                HashMap::from([(0, (0, 1))]),
                true,
                0,
                "test",
            ));
            let (_cfg_tx, cfg_rx) =
                watch::channel(HashMap::from([(0, SimpleWorkerConfig::default())]));
            let queue = SchedulerQueue::new(
                Arc::clone(&slots),
                cfg_rx,
                PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs),
                16,
                DefaultWorkerSelector::new(None, "test"),
                None,
                None::<Arc<NoopOverlapScoresRefresh>>,
                None,
                None,
                None,
            );
            let booking = book_directly(&slots, "held");

            let cleanup = queue.booking_cleanup();
            if expired {
                cleanup.enqueue_expired(booking.clone());
            } else {
                cleanup.enqueue(booking.clone());
            }
            // The release is applied before the call returns.
            assert!(!slots.has_booking(&booking), "expired: {expired}");
            let frees = publisher
                .0
                .lock()
                .unwrap()
                .iter()
                .filter(|event| {
                    matches!(
                        event.data,
                        dynamo_slot_tracker::ActiveSequenceEventData::Free
                    )
                })
                .count();
            // The tracker applies an expiry locally and publishes no `Free` for it.
            assert_eq!(frees, usize::from(!expired), "expired: {expired}");
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_concurrent_flood() {
        let block_size = 16;
        let isl = 512;
        let num_workers = 4;
        let num_tasks = 25;

        let (queue, slots) = make_queue(num_workers, block_size, isl, None);

        let mut handles = Vec::new();
        for i in 0..num_tasks {
            let queue = Arc::clone(&queue);
            let slots = Arc::clone(&slots);
            handles.push(tokio::spawn(async move {
                let req_id = format!("req-{i}");
                let (req, rx) = make_request(&req_id, isl);
                queue.enqueue(req).await;
                let resp = rx.await.expect("oneshot dropped");
                let resp = resp.expect("scheduling failed");
                assert!(resp.response.best_worker.worker_id < num_workers as u64);

                slots.mark_prefill_completed(&req_id, decay_now()).unwrap();
                slots.free(&req_id, decay_now()).unwrap();
                queue.update().await;
            }));
        }

        for h in handles {
            h.await.expect("task panicked");
        }

        let active = slots.active_tokens(decay_now());
        for (worker, tokens) in &active {
            assert_eq!(
                *tokens, 0,
                "worker {worker:?} still has {tokens} active tokens"
            );
        }
    }

    /// A backlog comes out in arrival order within one poll. A receive spends one unit of the
    /// task's cooperative budget, which runs out after 128: one command per receive would yield.
    #[tokio::test]
    async fn inbox_hands_out_a_backlog_in_order_without_yielding() {
        const BACKLOG: usize = 200;
        let (tx, rx) = mpsc::channel(BACKLOG);
        let mut acks = Vec::new();
        for _ in 0..BACKLOG {
            let (ack_tx, ack_rx) = oneshot::channel();
            tx.try_send(AdmissionCommand::Update { ack_tx }).unwrap();
            acks.push(ack_rx);
        }
        let mut inbox = CommandInbox::new(rx);
        let drain = std::pin::pin!(async {
            for ack in &mut acks {
                let Some(AdmissionCommand::Update { ack_tx }) = inbox.next().await else {
                    panic!("expected a queued update");
                };
                ack_tx.send(()).unwrap();
                ack.try_recv().unwrap();
            }
        });
        assert!(futures_util::poll!(drain).is_ready());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_concurrent_immediate_admissions_see_prior_booking() {
        let selector = MinDecodeSelector {
            rendezvous: Some(Arc::new(SelectorRendezvous::default())),
        };
        let (queue, slots) = make_queue_with_custom_selector(2, 16, 512, None, selector);
        let barrier = Arc::new(Barrier::new(3));

        let (req1, rx1) = make_request("req-1", 512);
        let queue1 = Arc::clone(&queue);
        let barrier1 = Arc::clone(&barrier);
        let handle1 = tokio::spawn(async move {
            barrier1.wait().await;
            queue1.enqueue(req1).await;
        });

        let (req2, rx2) = make_request("req-2", 512);
        let queue2 = Arc::clone(&queue);
        let barrier2 = Arc::clone(&barrier);
        let handle2 = tokio::spawn(async move {
            barrier2.wait().await;
            queue2.enqueue(req2).await;
        });

        barrier.wait().await;
        handle1.await.unwrap();
        handle2.await.unwrap();

        let resp1 = rx1.await.unwrap().unwrap();
        let resp2 = rx2.await.unwrap().unwrap();
        assert_ne!(
            resp1.response.best_worker, resp2.response.best_worker,
            "second admission should see the first booking and choose the other idle worker"
        );

        for request_id in ["req-1", "req-2"] {
            slots
                .mark_prefill_completed(&request_id.to_string(), decay_now())
                .unwrap();
            slots.free(&request_id.to_string(), decay_now()).unwrap();
        }
    }

    #[tokio::test]
    async fn reject_thresholds_shed_full_workers_and_reject_when_none_remain() {
        let profile = PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs);
        let (queue, slots, cfg_tx) = make_queue_with_profile_sender_and_reject(
            2,
            16,
            1_000_000,
            profile,
            Some(Arc::new(|| {
                dynamo_slot_tracker::BusyThresholds::default()
                    .with_decode_busy_threshold_frac(Some(0.5))
            })),
        );
        let worker_config = SimpleWorkerConfig {
            max_num_batched_tokens: Some(1_000_000),
            total_kv_blocks: Some(8),
            ..Default::default()
        };
        cfg_tx
            .send(HashMap::from([
                (0, worker_config.clone()),
                (1, worker_config),
            ]))
            .unwrap();
        set_worker_capacities_from_configs(&slots, &cfg_tx.borrow());
        // Hold 6 of 8 KV blocks on `worker` with a decoding request.
        let hold = |request_id: &'static str, worker: WorkerWithDpRank| {
            let (mut held, held_rx) = make_request(request_id, 96);
            held.token_seq = Some((0..6).collect());
            held.pinned_worker = Some(worker);
            (held, held_rx)
        };
        let first = WorkerWithDpRank::new(0, 0);
        let second = WorkerWithDpRank::new(1, 0);
        let (held, held_rx) = hold("held-0", first);
        queue.enqueue(held).await;
        held_rx.await.unwrap().unwrap();
        slots
            .mark_prefill_completed(&"held-0".to_string(), decay_now())
            .unwrap();

        let (next, next_rx) = make_request("next", 16);
        queue.enqueue(next).await;
        assert_eq!(
            next_rx.await.unwrap().unwrap().response.best_worker,
            second,
            "a worker past the reject thresholds must be skipped"
        );
        slots.free(&"next".to_string(), decay_now()).unwrap();

        // The scan, not the picker's preference, keeps `first` out: pinning to it fails.
        let (mut pinned, pinned_rx) = make_request("pinned-full", 16);
        pinned.pinned_worker = Some(first);
        queue.enqueue(pinned).await;
        assert!(matches!(
            pinned_rx.await.unwrap(),
            Err(KvSchedulerError::PinnedWorkerOverloaded { worker_id: 0 })
        ));

        let (held, held_rx) = hold("held-1", second);
        queue.enqueue(held).await;
        held_rx.await.unwrap().unwrap();
        slots
            .mark_prefill_completed(&"held-1".to_string(), decay_now())
            .unwrap();

        let (rejected, rejected_rx) = make_request("rejected", 16);
        queue.enqueue(rejected).await;
        assert!(matches!(
            rejected_rx.await.unwrap(),
            Err(KvSchedulerError::AllEligibleWorkersOverloaded)
        ));
    }

    #[tokio::test]
    async fn reject_thresholds_skip_a_worker_only_when_every_rank_is_full() {
        let profile = PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs);
        let (queue, slots, cfg_tx) = make_queue_with_profile_sender_and_reject(
            1,
            16,
            100,
            profile,
            Some(Arc::new(|| {
                dynamo_slot_tracker::BusyThresholds::default()
                    .with_prefill_busy_threshold_frac(Some(0.5))
            })),
        );
        // Worker 0 grows to two ranks with a 100-token prefill budget each.
        let worker_config = SimpleWorkerConfig {
            max_num_batched_tokens: Some(100),
            data_parallel_size: 2,
            ..Default::default()
        };
        cfg_tx.send(HashMap::from([(0, worker_config)])).unwrap();
        slots
            .reconcile_workers([dynamo_slot_tracker::WorkerDpRange::new(0, 0, 2)])
            .unwrap();
        set_worker_capacities_from_configs(&slots, &cfg_tx.borrow());
        let rank0 = WorkerWithDpRank::new(0, 0);
        let rank1 = WorkerWithDpRank::new(0, 1);

        let (mut held, held_rx) = make_request("held-rank0", 96);
        held.pinned_worker = Some(rank0);
        queue.enqueue(held).await;
        held_rx.await.unwrap().unwrap();

        // One full rank: the worker stays eligible and the request lands on the other rank.
        let (next, next_rx) = make_request("next", 16);
        queue.enqueue(next).await;
        assert_eq!(next_rx.await.unwrap().unwrap().response.best_worker, rank1);
        slots.free(&"next".to_string(), decay_now()).unwrap();

        let (mut held, held_rx) = make_request("held-rank1", 96);
        held.pinned_worker = Some(rank1);
        queue.enqueue(held).await;
        held_rx.await.unwrap().unwrap();

        // Both ranks full: the worker is skipped and nothing remains.
        let (rejected, rejected_rx) = make_request("rejected", 16);
        queue.enqueue(rejected).await;
        assert!(matches!(
            rejected_rx.await.unwrap(),
            Err(KvSchedulerError::AllEligibleWorkersOverloaded)
        ));
    }

    #[tokio::test]
    async fn reject_thresholds_follow_the_live_provider_on_prefill_tokens() {
        let live = Arc::new(Mutex::new(
            dynamo_slot_tracker::BusyThresholds::default()
                .with_prefill_busy_threshold_frac(Some(0.5)),
        ));
        let provider = Arc::clone(&live);
        let profile = PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs);
        let (queue, slots, _cfg_tx) = make_queue_with_profile_sender_and_reject(
            2,
            16,
            100,
            profile,
            Some(Arc::new(move || *provider.lock())),
        );
        let first = WorkerWithDpRank::new(0, 0);
        let second = WorkerWithDpRank::new(1, 0);

        // 96 booked prefill tokens on `first` is past half of its 100-token budget.
        let (mut held, held_rx) = make_request("held", 96);
        held.pinned_worker = Some(first);
        queue.enqueue(held).await;
        held_rx.await.unwrap().unwrap();

        let (mut next, next_rx) = make_request("next", 16);
        next.pinned_worker = Some(first);
        queue.enqueue(next).await;
        assert!(matches!(
            next_rx.await.unwrap(),
            Err(KvSchedulerError::PinnedWorkerOverloaded { worker_id: 0 })
        ));
        let (free, free_rx) = make_request("free", 16);
        queue.enqueue(free).await;
        assert_eq!(
            free_rx.await.unwrap().unwrap().response.best_worker,
            second,
            "an unpinned request goes to the worker with room"
        );
        slots.free(&"free".to_string(), decay_now()).unwrap();

        // Lifting the thresholds through the live provider takes effect at the next selection.
        *live.lock() = dynamo_slot_tracker::BusyThresholds::default();
        let (mut again, again_rx) = make_request("again", 16);
        again.pinned_worker = Some(first);
        queue.enqueue(again).await;
        assert_eq!(again_rx.await.unwrap().unwrap().response.best_worker, first);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_queueing_under_pressure() {
        let block_size = 16;
        let isl = 512;
        let num_workers = 2;
        let num_requests = 10;

        let (queue, slots) = make_queue(num_workers, block_size, isl, Some(0.0));

        let mut receivers = Vec::new();
        let mut req_ids = Vec::new();

        for i in 0..num_requests {
            let req_id = format!("pressure-{i}");
            let (req, rx) = make_request(&req_id, isl);
            queue.enqueue(req).await;
            receivers.push(rx);
            req_ids.push(req_id);
        }

        // Drain pending by cycling mark_prefill_completed + free + update
        // on already-scheduled requests until all receivers have a response.
        for _ in 0..num_requests {
            queue.update().await;
            for rid in &req_ids {
                let _ = slots.mark_prefill_completed(rid, decay_now());
                let _ = slots.free(rid, decay_now());
            }
        }
        queue.update().await;

        let mut ok_count = 0;
        for mut rx in receivers {
            if let Ok(result) = rx.try_recv() {
                result.expect("scheduling returned error");
                ok_count += 1;
            }
        }
        assert_eq!(ok_count, num_requests, "not all requests were scheduled");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_pending_requests_receive_shutdown_on_queue_drop() {
        let block_size = 16;
        let isl = 512;
        let (queue, _slots) = make_queue(1, block_size, isl, Some(0.0));

        let (req1, rx1) = make_request("req-1", isl);
        queue.enqueue(req1).await;
        rx1.await
            .expect("first response sender dropped")
            .expect("first request should be scheduled");

        let (req2, rx2) = make_request("req-2", isl);
        queue.enqueue(req2).await;
        assert_eq!(queue.pending_count(), 1);

        drop(queue);

        let response = tokio::time::timeout(Duration::from_secs(1), rx2)
            .await
            .expect("shutdown response timed out")
            .expect("pending response sender dropped");
        assert!(matches!(
            response,
            Err(KvSchedulerError::SubscriberShutdown)
        ));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_pending_count() {
        let block_size = 16;
        let isl = 512;
        let num_workers = 1;

        // threshold_frac=0.0 means any active tokens trigger queueing
        let (queue, slots) = make_queue(num_workers, block_size, isl, Some(0.0));
        assert_eq!(queue.pending_count(), 0);

        // First request goes through (worker is idle)
        let (req1, rx1) = make_request("req-1", isl);
        queue.enqueue(req1).await;
        let _resp1 = rx1.await.unwrap().unwrap();
        assert_eq!(queue.pending_count(), 0); // scheduled immediately

        // Second and third requests should be queued (worker is now prefill-busy)
        let (req2, _rx2) = make_request("req-2", isl);
        queue.enqueue(req2).await;
        assert_eq!(queue.pending_count(), 1);

        let (req3, _rx3) = make_request("req-3", isl);
        queue.enqueue(req3).await;
        assert_eq!(queue.pending_count(), 2);

        // Free the first request and update — should drain one from pending
        slots
            .mark_prefill_completed(&"req-1".to_string(), decay_now())
            .unwrap();
        slots.free(&"req-1".to_string(), decay_now()).unwrap();
        queue.update().await;

        // After update, one pending request should have been scheduled
        assert!(
            queue.pending_count() < 2,
            "pending_count should decrease after free+update, got {}",
            queue.pending_count()
        );

        // Free req-2 and update to drain remaining
        let _ = slots.mark_prefill_completed(&"req-2".to_string(), decay_now());
        let _ = slots.free(&"req-2".to_string(), decay_now());
        queue.update().await;
        let _ = slots.mark_prefill_completed(&"req-3".to_string(), decay_now());
        let _ = slots.free(&"req-3".to_string(), decay_now());
        queue.update().await;

        assert_eq!(queue.pending_count(), 0, "all requests should be drained");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn class_names_select_queues_independent_of_cache_state() {
        let profile = policy_profile(
            Some("standard"),
            vec![
                PolicyClassConfig {
                    busy_thresholds: BusyThresholds::default().with_prefill_busy_threshold(Some(0)),
                    ..class("standard", 1)
                },
                PolicyClassConfig {
                    busy_thresholds: BusyThresholds::default().with_prefill_busy_threshold(Some(0)),
                    ..class("latency", 1)
                },
                PolicyClassConfig {
                    busy_thresholds: BusyThresholds::default().with_prefill_busy_threshold(Some(0)),
                    ..class("custom_priority", 1)
                },
            ],
        );
        let (queue, _slots) = make_queue_with_profile(1, 16, 64, profile);
        let worker = WorkerWithDpRank::new(0, 0);

        // Cache state changes a request's token snapshot and cost, never its class.
        let (mut probe, _probe_rx) = make_request("probe", 64);
        probe.policy_class = Some("latency".to_string());
        let uncached = queue
            .default_queue_metadata_with_refresh(&probe, Instant::now(), None)
            .unwrap();
        probe.overlap.effective_cached_tokens.insert(worker, 48);
        let cached = queue
            .default_queue_metadata_with_refresh(&probe, Instant::now(), None)
            .unwrap();
        assert_eq!((uncached.class_index, cached.class_index), (1, 1));
        assert_eq!(uncached.snapshot, QueueSnapshot::new(64, 0));
        assert_eq!(cached.snapshot, QueueSnapshot::new(64, 48));

        let (active, active_rx) = make_request("active", 64);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();

        let (mut latency_cached, _latency_cached_rx) = make_request("latency-cached", 64);
        latency_cached.policy_class = Some("latency".to_string());
        latency_cached
            .overlap
            .effective_cached_tokens
            .insert(worker, 64);
        queue.enqueue(latency_cached).await;

        let (mut latency_uncached, _latency_uncached_rx) = make_request("latency-uncached", 64);
        latency_uncached.policy_class = Some("latency".to_string());
        queue.enqueue(latency_uncached).await;

        // An unknown name fails before it is queued, cached or not.
        let (mut unknown_cached, unknown_cached_rx) = make_request("unknown-cached", 64);
        unknown_cached.policy_class = Some("unknown".to_string());
        unknown_cached
            .overlap
            .effective_cached_tokens
            .insert(worker, 64);
        queue.enqueue(unknown_cached).await;
        assert!(matches!(
            unknown_cached_rx.await.unwrap(),
            Err(KvSchedulerError::UnknownPolicyClass(name)) if name == "unknown"
        ));

        // Missing names use the default class, cached or not.
        let (mut missing_cached, _missing_cached_rx) = make_request("missing-cached", 64);
        missing_cached
            .overlap
            .effective_cached_tokens
            .insert(worker, 64);
        queue.enqueue(missing_cached).await;

        let (missing, _missing_rx) = make_request("missing", 64);
        queue.enqueue(missing).await;

        let (mut custom, _custom_rx) = make_request("custom", 64);
        custom.policy_class = Some("custom_priority".to_string());
        queue.enqueue(custom).await;

        assert_eq!(
            queue.class_queue_stats(0),
            Some(ClassQueueStats {
                received_total: 3,
                rejected_due_time_passed_total: 0,
                rejected_queue_size_exceeded_total: 0,
                pending_count: 2,
                pending_isl_tokens: 128,
                pending_cached_tokens: 64,
            })
        );
        assert_eq!(
            queue.class_queue_stats(1),
            Some(ClassQueueStats {
                received_total: 2,
                rejected_due_time_passed_total: 0,
                rejected_queue_size_exceeded_total: 0,
                pending_count: 2,
                pending_isl_tokens: 128,
                pending_cached_tokens: 64,
            })
        );
        assert_eq!(
            queue.class_queue_stats(2),
            Some(ClassQueueStats {
                received_total: 1,
                rejected_due_time_passed_total: 0,
                rejected_queue_size_exceeded_total: 0,
                pending_count: 1,
                pending_isl_tokens: 64,
                pending_cached_tokens: 0,
            })
        );
        assert_eq!(
            (queue.pending_count(), queue.pending_isl_tokens()),
            (5, 320)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn wspt_class_budget_neither_reorders_nor_expires_queued_requests() {
        let profile = policy_profile(
            None,
            vec![PolicyClassConfig {
                queue_policy: RouterQueuePolicy::Wspt,
                slo_ttft_ms: NonZeroU32::new(1),
                busy_thresholds: BusyThresholds::default()
                    .with_prefill_busy_threshold_frac(Some(0.0)),
                ..class("standard", 1)
            }],
        );
        let (queue, slots) = make_queue_with_profile(1, 16, 64, profile);
        let (active, active_rx) = make_request("active", 64);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();

        let (long, mut long_rx) = make_request("long", 64);
        let ingress_at = Instant::now();
        let metadata = queue
            .default_queue_metadata_with_refresh(&long, ingress_at, None)
            .unwrap();
        // The class due time is resolved for every class, but only EDF orders by it.
        assert_eq!(metadata.due_at, None);
        assert_eq!(
            metadata.class_due_at,
            Some(ingress_at + Duration::from_millis(1))
        );
        queue.enqueue(long).await;
        let (short, mut short_rx) = make_request("short", 16);
        queue.enqueue(short).await;
        let (explicit, explicit_rx) = make_request("explicit", 64);
        queue
            .enqueue_with_due_at_for_test(explicit, Instant::now() + Duration::from_secs(30))
            .await;
        assert_eq!(queue.pending_count(), 3);

        // Far past the 1 ms class budget, only the explicit deadline expires, at its own time.
        tokio::time::advance(Duration::from_secs(29)).await;
        queue.update().await;
        assert_eq!(queue.pending_count(), 3);
        tokio::time::advance(Duration::from_secs(2)).await;
        assert!(matches!(
            explicit_rx.await.unwrap(),
            Err(KvSchedulerError::DeadlineExceeded)
        ));
        assert_eq!(queue.pending_count(), 2);

        // WSPT still orders the class, not arrival plus the budget: the later, shorter
        // request is admitted first.
        slots
            .mark_prefill_completed(&"active".to_string(), decay_now())
            .unwrap();
        slots.free(&"active".to_string(), decay_now()).unwrap();
        queue.update().await;
        short_rx.try_recv().unwrap().unwrap();
        assert!(matches!(
            long_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));

        slots
            .mark_prefill_completed(&"short".to_string(), decay_now())
            .unwrap();
        slots.free(&"short".to_string(), decay_now()).unwrap();
        queue.update().await;
        long_rx.try_recv().unwrap().unwrap();
        assert_eq!(queue.pending_count(), 0);
        let stats = queue.class_queue_stats(0).unwrap();
        assert_eq!(stats.received_total, 4);
        assert_eq!(stats.rejected_due_time_passed_total, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn class_due_time_counts_from_original_ingress_for_the_final_class() {
        let profile = policy_profile(
            Some("slow"),
            vec![
                PolicyClassConfig {
                    slo_ttft_ms: NonZeroU32::new(100),
                    ..class("fast", 1)
                },
                PolicyClassConfig {
                    slo_ttft_ms: NonZeroU32::new(10000),
                    ..class("slow", 1)
                },
                class("unbudgeted", 1),
            ],
        );
        let (queue, _slots) = make_queue_with_profile(1, 16, 64, profile);
        let ingress_at = Instant::now();
        // A slow classifier and channel wait spend the budget instead of restarting it.
        tokio::time::advance(Duration::from_secs(5)).await;

        let (mut request, _rx) = make_request("timed", 16);
        let class_due_at = |request: &SchedulingRequest| {
            queue
                .default_queue_metadata_with_refresh(request, ingress_at, None)
                .unwrap()
                .class_due_at
        };
        assert_eq!(
            class_due_at(&request),
            Some(ingress_at + Duration::from_secs(10))
        );
        request.policy_class = Some("fast".to_string());
        assert_eq!(
            class_due_at(&request),
            Some(ingress_at + Duration::from_millis(100))
        );

        // A classifier's class replaces the requested one before the budget applies.
        for (selected, expected) in [
            ("slow", Some(ingress_at + Duration::from_secs(10))),
            ("unbudgeted", None),
        ] {
            let mut classified = queue
                .build_classify_request(&request, ingress_at, WorkerInputs::NONE)
                .0;
            classified.set_policy_class(selected);
            let metadata = queue
                .validate_classification(&mut request, classified, ingress_at)
                .unwrap();
            assert_eq!(metadata.class_due_at, expected, "{selected}");
        }

        // An explicit deadline stays separate; it takes precedence when the queue orders.
        let due_at = ingress_at + Duration::from_secs(60);
        let mut classified = queue
            .build_classify_request(&request, ingress_at, WorkerInputs::NONE)
            .0;
        classified.set_due_at(due_at);
        let metadata = queue
            .validate_classification(&mut request, classified, ingress_at)
            .unwrap();
        assert_eq!(metadata.due_at, Some(due_at));
        assert_eq!(
            metadata.class_due_at,
            Some(ingress_at + Duration::from_millis(100))
        );
    }

    #[tokio::test(start_paused = true)]
    async fn edf_class_budget_orders_by_original_ingress_and_explicit_deadlines_override() {
        let profile = policy_profile(
            None,
            vec![PolicyClassConfig {
                slo_ttft_ms: NonZeroU32::new(1000),
                busy_thresholds: BusyThresholds::default()
                    .with_prefill_busy_threshold_frac(Some(0.0)),
                ..class("standard", 1)
            }],
        );
        let (queue, slots) = make_queue_with_profile(1, 16, 64, profile);
        assert_eq!(queue.profile.class(0).queue_policy, RouterQueuePolicy::Edf);
        let start = Instant::now();
        let (active, active_rx) = make_request("active", 64);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();

        // Enqueue order differs from ingress order, as after slow classification. Strict
        // priority and priority jumps do not reorder EDF.
        tokio::time::advance(Duration::from_millis(30)).await;
        let mut receivers = Vec::new();
        for (request_id, ingress_ms, explicit_due_ms, strict_priority) in [
            ("late-ingress", 20, None, 9),
            ("explicit-late", 0, Some(30_000), 0),
            ("early-ingress", 10, None, 0),
            ("explicit-early", 25, Some(900), 0),
        ] {
            let (mut request, response_rx) = make_request(request_id, 64);
            request.caller_hints.strict_priority = strict_priority;
            request.caller_hints.priority_jump = f64::from(strict_priority) * 100.0;
            let ingress_at = start + Duration::from_millis(ingress_ms);
            let classified = explicit_due_ms.map(|due_ms| {
                let mut classified = queue
                    .build_classify_request(&request, ingress_at, WorkerInputs::NONE)
                    .0;
                classified.set_due_at(start + Duration::from_millis(due_ms));
                classified
            });
            queue
                .enqueue_admitted_with_block_hashes_and_lease(
                    request, None, None, None, classified, ingress_at,
                )
                .await;
            receivers.push((request_id, response_rx));
        }
        assert_eq!(queue.pending_count(), 4);

        let mut admitted = Vec::new();
        let mut running = "active".to_string();
        while !receivers.is_empty() {
            slots.mark_prefill_completed(&running, decay_now()).unwrap();
            slots.free(&running, decay_now()).unwrap();
            queue.update().await;
            let ready = receivers
                .iter_mut()
                .position(|(_, response_rx)| response_rx.try_recv().is_ok())
                .expect("freed capacity admits the next request");
            running = receivers.remove(ready).0.to_string();
            admitted.push(running.clone());
        }
        assert_eq!(
            admitted,
            [
                "explicit-early",
                "early-ingress",
                "late-ingress",
                "explicit-late"
            ]
        );
        assert_eq!(
            queue
                .class_queue_stats(0)
                .unwrap()
                .rejected_due_time_passed_total,
            0
        );
    }

    #[tokio::test(start_paused = true)]
    async fn edf_class_budget_passing_neither_rejects_nor_blocks_admission() {
        let profile = policy_profile(
            None,
            vec![PolicyClassConfig {
                slo_ttft_ms: NonZeroU32::new(1),
                busy_thresholds: BusyThresholds::default()
                    .with_prefill_busy_threshold_frac(Some(0.0)),
                ..class("standard", 1)
            }],
        );
        let (queue, slots) = make_queue_with_profile(1, 16, 64, profile);
        let (active, active_rx) = make_request("active", 64);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();
        let (first, mut first_rx) = make_request("first", 64);
        queue.enqueue(first).await;
        let (second, mut second_rx) = make_request("second", 64);
        queue.enqueue(second).await;

        // No timer, enqueue check, or refresh check rejects a passed class budget.
        tokio::time::advance(Duration::from_secs(10)).await;
        queue.update().await;
        assert_eq!(queue.pending_count(), 2);

        for (finished, admitted_rx) in [("active", &mut first_rx), ("first", &mut second_rx)] {
            slots
                .mark_prefill_completed(&finished.to_string(), decay_now())
                .unwrap();
            slots.free(&finished.to_string(), decay_now()).unwrap();
            queue.update().await;
            admitted_rx.try_recv().unwrap().unwrap();
        }
        assert_eq!(queue.pending_count(), 0);
        let stats = queue.class_queue_stats(0).unwrap();
        assert_eq!(stats.received_total, 3);
        assert_eq!(stats.rejected_due_time_passed_total, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn edf_class_budget_expires_a_queued_request_at_its_due_time() {
        let profile = policy_profile(
            None,
            vec![PolicyClassConfig {
                slo_ttft_ms: NonZeroU32::new(100),
                controlled_delay: true,
                busy_thresholds: BusyThresholds::default()
                    .with_prefill_busy_threshold_frac(Some(0.0)),
                ..class("standard", 1)
            }],
        );
        let (queue, slots) = make_queue_with_profile(1, 16, 64, profile);
        let start = Instant::now();
        // Under capacity, an arrival is admitted without any load notification.
        let (active, active_rx) = make_request("active", 64);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();

        // The worker stays busy until 300 ms. The request arriving at 10 ms is rejected at
        // its 110 ms due time, which the actor sleeps until: nothing else wakes it.
        tokio::time::advance(Duration::from_millis(10)).await;
        let (expires, expires_rx) = make_request("expires", 64);
        queue.enqueue(expires).await;
        assert!(matches!(
            expires_rx.await.unwrap(),
            Err(KvSchedulerError::DeadlineExceeded)
        ));
        assert_eq!(Instant::now() - start, Duration::from_millis(110));
        assert_eq!(queue.pending_count(), 0);

        // A fresh request arriving at 250 ms is admitted at 300 ms, before its 350 ms due.
        tokio::time::advance(Duration::from_millis(140)).await;
        let (fresh, mut fresh_rx) = make_request("fresh", 64);
        queue.enqueue(fresh).await;
        tokio::time::advance(Duration::from_millis(50)).await;
        assert!(fresh_rx.try_recv().is_err());
        slots
            .mark_prefill_completed(&"active".to_string(), decay_now())
            .unwrap();
        slots.free(&"active".to_string(), decay_now()).unwrap();
        queue.update().await;
        assert_eq!(Instant::now() - start, Duration::from_millis(300));
        fresh_rx.try_recv().unwrap().unwrap();

        let stats = queue.class_queue_stats(0).unwrap();
        assert_eq!(stats.received_total, 3);
        assert_eq!(stats.rejected_due_time_passed_total, 1);
        assert_eq!(stats.pending_count, 0);
        slots.free(&"fresh".to_string(), decay_now()).unwrap();
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn edf_blocked_session_lane_does_not_block_other_worker() {
        let profile = policy_profile(
            None,
            vec![PolicyClassConfig {
                slo_ttft_ms: NonZeroU32::new(1000),
                busy_thresholds: BusyThresholds::default()
                    .with_prefill_busy_threshold_frac(Some(0.0)),
                ..class("standard", 1)
            }],
        );
        let (queue, slots) = make_queue_with_profile(2, 16, 256, profile);
        assert_eq!(queue.profile.class(0).queue_policy, RouterQueuePolicy::Edf);

        let (mut first, first_rx) = make_request("pinned-1", 256);
        first.pinned_worker = Some(WorkerWithDpRank::new(1, 0));
        in_session(&mut first, "a");
        queue.enqueue_keyed_by_session_for_test(first).await;
        let first_resp = first_rx.await.unwrap().unwrap();
        assert_eq!(first_resp.response.best_worker, WorkerWithDpRank::new(1, 0));

        // The earliest-due request waits in its session's lane for its full pinned worker.
        let (mut second, mut second_rx) = make_request("pinned-2", 256);
        second.pinned_worker = Some(WorkerWithDpRank::new(1, 0));
        in_session(&mut second, "b");
        queue.enqueue_keyed_by_session_for_test(second).await;
        assert_eq!(queue.pending_count(), 1);
        assert!(
            second_rx.try_recv().is_err(),
            "request should remain queued"
        );

        // A later session pinned to the idle worker does not wait behind it.
        let (mut other_worker, mut other_worker_rx) = make_request("pinned-0", 256);
        other_worker.pinned_worker = Some(WorkerWithDpRank::new(0, 0));
        in_session(&mut other_worker, "c");
        queue.enqueue_keyed_by_session_for_test(other_worker).await;
        assert_eq!(queue.pending_count(), 1);
        let other_worker_resp = other_worker_rx
            .try_recv()
            .expect("other worker request should have been scheduled")
            .expect("scheduling returned error");
        assert_eq!(
            other_worker_resp.response.best_worker,
            WorkerWithDpRank::new(0, 0)
        );
        assert!(
            second_rx.try_recv().is_err(),
            "pinned request should still be queued"
        );

        slots
            .mark_prefill_completed(&"pinned-1".to_string(), decay_now())
            .unwrap();
        slots.free(&"pinned-1".to_string(), decay_now()).unwrap();
        queue.capacity_changed(Some(WorkerWithDpRank::new(1, 0)));

        let second_resp = tokio::time::timeout(Duration::from_secs(1), second_rx)
            .await
            .expect("capacity notification should schedule the pinned request")
            .expect("response channel should remain open");
        let second_resp = second_resp.expect("scheduling returned error");
        assert_eq!(
            second_resp.response.best_worker,
            WorkerWithDpRank::new(1, 0)
        );
        assert_eq!(queue.pending_count(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn test_queue_update_uses_decayed_oldest_prefill_load() {
        let estimator: Arc<dyn PrefillLoadEstimator> = Arc::new(FixedPrefillLoadEstimator {
            duration: Duration::from_secs(10),
        });
        let (queue, _slots, _cfg_tx) =
            make_queue_with_sender(1, 16, 100, Some(0.5), Some(estimator));

        let (req1, rx1) = make_request("req-1", 100);
        queue.enqueue(req1).await;
        let _ = rx1.await.unwrap().unwrap();

        let (req2, mut rx2) = make_request("req-2", 100);
        queue.enqueue(req2).await;
        assert_eq!(queue.pending_count(), 1);

        tokio::time::advance(Duration::from_secs(6)).await;
        queue.update().await;

        let scheduled = rx2
            .try_recv()
            .expect("queued request should have been scheduled");
        let response = scheduled.expect("scheduling returned error").response;
        assert_eq!(response.best_worker.worker_id, 0);
        assert_eq!(queue.pending_count(), 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_overloaded_provider_filters_at_admission() {
        let overloaded_worker_provider: OverloadedWorkerProvider =
            Arc::new(|| Some(Arc::new(HashSet::from([0]))));
        let (queue, _slots) =
            make_queue_with_providers(1, 16, 256, Some(overloaded_worker_provider), None);

        let (req, rx) = make_request("overloaded", 256);
        queue.enqueue(req).await;

        let resp = rx.await.expect("oneshot dropped");
        assert!(matches!(
            resp,
            Err(KvSchedulerError::AllEligibleWorkersOverloaded)
        ));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn hard_availability_provider_filters_unpinned_and_pinned_selection() {
        let available_worker_provider: WorkerAvailabilityProvider =
            Arc::new(|| Some(Arc::new(HashSet::from([1]))));
        let (queue, slots) =
            make_queue_with_providers(2, 16, 256, None, Some(available_worker_provider));

        let request_id = "available".to_string();
        let (request, response_rx) = make_request(&request_id, 256);
        queue.enqueue(request).await;
        let response = response_rx.await.unwrap().unwrap().response;
        assert_eq!(response.best_worker.worker_id, 1);
        slots
            .mark_prefill_completed(&request_id, decay_now())
            .unwrap();
        slots.free(&request_id, decay_now()).unwrap();

        let (mut pinned, pinned_rx) = make_request("unavailable-pin", 256);
        pinned.pinned_worker = Some(WorkerWithDpRank::from_worker_id(0));
        queue.enqueue(pinned).await;
        assert!(matches!(
            pinned_rx.await.unwrap(),
            Err(KvSchedulerError::NoEndpoints)
        ));
    }

    #[tokio::test]
    async fn request_refresh_cannot_widen_live_availability_caller_allow_list_or_pin() {
        tokio::time::timeout(Duration::from_secs(30), async {
            let provider: WorkerAvailabilityProvider =
                Arc::new(|| Some(Arc::new(HashSet::from([1]))));
            let (queue, slots) = make_queue_with_providers(2, 16, 256, None, Some(provider));
            for (allowed, pinned, empty, succeeds) in [
                (None, None, false, true),
                (Some(HashSet::from([0])), None, false, false),
                (None, Some(WorkerWithDpRank::new(0, 0)), false, false),
                (None, None, true, false),
            ] {
                let (mut request, _) = make_request("refresh-probe", 256);
                request.allowed_worker_ids = allowed;
                request.pinned_worker = pinned;
                let refresh: crate::types::RequestEligibilityRefresh = Arc::new(move |_| {
                    Some(Arc::new(if empty {
                        HashSet::new()
                    } else {
                        HashSet::from([0, 1, 99])
                    }))
                });
                let result = queue
                    .select_without_admission_with_refresh(request, Some(refresh))
                    .await;
                if succeeds {
                    assert_eq!(result.unwrap().response.best_worker.worker_id, 1);
                } else {
                    assert!(matches!(result, Err(KvSchedulerError::NoEndpoints)));
                }
                slots.assert_completely_drained(decay_now());
            }
        })
        .await
        .expect("eligibility selection must finish");
    }

    #[tokio::test]
    async fn queued_request_refresh_observes_withdrawn_eligibility_before_booking() {
        tokio::time::timeout(Duration::from_secs(30), async {
            let (queue, slots) = make_queue(1, 16, 64, Some(0.0));
            let (active, active_rx) = make_request("busy", 64);
            queue.enqueue(active).await;
            active_rx.await.unwrap().unwrap();
            let eligible = Arc::new(AtomicBool::new(true));
            let refresh: crate::types::RequestEligibilityRefresh = {
                let eligible = Arc::clone(&eligible);
                Arc::new(move |_| {
                    Some(Arc::new(if eligible.load(Ordering::SeqCst) {
                        HashSet::from([0])
                    } else {
                        HashSet::new()
                    }))
                })
            };
            let (request, response_rx) = make_request("withdrawn", 64);
            queue
                .enqueue_with_refresh(
                    request,
                    None,
                    None,
                    None,
                    None,
                    Instant::now(),
                    Some(refresh),
                )
                .await;
            assert_eq!(queue.pending_count(), 1);
            eligible.store(false, Ordering::SeqCst);
            slots
                .mark_prefill_completed(&"busy".to_string(), decay_now())
                .unwrap();
            slots.free(&"busy".to_string(), decay_now()).unwrap();
            queue.update().await;
            assert!(matches!(
                response_rx.await.unwrap(),
                Err(KvSchedulerError::NoEndpoints)
            ));
            assert_eq!(queue.pending_count(), 0);
            slots.assert_completely_drained(decay_now());
        })
        .await
        .expect("withdrawn eligibility must reject");
    }

    #[tokio::test]
    async fn request_refresh_keeps_caller_prepared_rows_when_eligibility_matches() {
        tokio::time::timeout(Duration::from_secs(30), async {
            let prepared = make_prepared_queue();
            let refresh: crate::types::RequestEligibilityRefresh =
                Arc::new(|_| Some(Arc::new(HashSet::from([1]))));
            let (request, rx) = make_request("refreshed", 16);
            prepared
                .queue
                .enqueue_with_refresh(
                    request,
                    None,
                    None,
                    None,
                    None,
                    Instant::now(),
                    Some(refresh),
                )
                .await;
            assert_eq!(rx.await.unwrap().unwrap().response.best_worker.worker_id, 1);
            assert_eq!(prepared.prepared_selections(), 1);
            prepared
                .slots
                .free(&"refreshed".to_string(), decay_now())
                .unwrap();
            let (request, rx) = make_request("base", 16);
            prepared.queue.enqueue(request).await;
            rx.await.unwrap().unwrap();
            assert_eq!(prepared.prepared_selections(), 2);
            prepared
                .slots
                .free(&"base".to_string(), decay_now())
                .unwrap();
            prepared.slots.assert_completely_drained(decay_now());
        })
        .await
        .expect("prepared eligibility selections must finish");
    }

    #[tokio::test]
    async fn request_refresh_discards_rows_with_stale_eligibility() {
        let prepared_queue = make_prepared_queue();
        let mut actor = actor_with_selector_for_test(
            &prepared_queue.queue,
            &prepared_queue.slots,
            counting_policy(
                &prepared_queue.prepared_selections,
                false,
                Box::new(LeastLoaded),
            ),
        );
        let eligible = Arc::new(AtomicU64::new(0));
        let refresh: crate::types::RequestEligibilityRefresh = {
            let eligible = Arc::clone(&eligible);
            Arc::new(move |_| Some(Arc::new(HashSet::from([eligible.load(Ordering::Relaxed)]))))
        };
        let (request, mut rx) = make_request("refreshed", 16);
        let prepared = prepared_queue
            .queue
            .prepare_candidates(&request, Some(&refresh));
        assert!(prepared.is_some());
        eligible.store(1, Ordering::Relaxed);
        let context = AdmissionContext {
            eligibility_refresh: Some(refresh),
            ..AdmissionContext::untracked(0, None)
        };
        assert_eq!(
            actor.admit_one(context, request, Instant::now(), prepared),
            Admission::Booked
        );
        assert_eq!(
            rx.try_recv()
                .unwrap()
                .unwrap()
                .response
                .best_worker
                .worker_id,
            1
        );
        assert_eq!(prepared_queue.prepared_selections(), 0);
    }

    #[tokio::test]
    async fn request_refresh_does_not_reuse_another_heads_class_room_answer() {
        tokio::time::timeout(Duration::from_secs(30), async {
            let (queue, slots) = make_queue(2, 16, 64, Some(0.0));
            let only = |id| -> crate::types::RequestEligibilityRefresh {
                Arc::new(move |_| Some(Arc::new(HashSet::from([id]))))
            };
            let (mut busy, rx) = make_request("busy", 64);
            busy.pinned_worker = Some(WorkerWithDpRank::new(1, 0));
            queue.enqueue(busy).await;
            rx.await.unwrap().unwrap();
            let (waiting, mut waiting_rx) = make_request("waiting", 64);
            let mut waiting_class = queue
                .build_classify_request(&waiting, Instant::now(), WorkerInputs::NONE)
                .0;
            waiting_class.set_lane_key("waiting");
            queue
                .enqueue_with_refresh(
                    waiting,
                    None,
                    None,
                    None,
                    Some(waiting_class),
                    Instant::now(),
                    Some(only(1)),
                )
                .await;
            assert_eq!(queue.pending_count(), 1);
            let (ready, ready_rx) = make_request("ready", 64);
            let mut ready_class = queue
                .build_classify_request(&ready, Instant::now(), WorkerInputs::NONE)
                .0;
            ready_class.set_lane_key("ready");
            queue
                .enqueue_with_refresh(
                    ready,
                    None,
                    None,
                    None,
                    Some(ready_class),
                    Instant::now(),
                    Some(only(0)),
                )
                .await;
            assert_eq!(
                ready_rx
                    .await
                    .unwrap()
                    .unwrap()
                    .response
                    .best_worker
                    .worker_id,
                0
            );
            assert!(matches!(
                waiting_rx.try_recv(),
                Err(oneshot::error::TryRecvError::Empty)
            ));
            slots
                .mark_prefill_completed(&"busy".to_string(), decay_now())
                .unwrap();
            slots.free(&"busy".to_string(), decay_now()).unwrap();
            queue.update().await;
            assert_eq!(
                waiting_rx
                    .await
                    .unwrap()
                    .unwrap()
                    .response
                    .best_worker
                    .worker_id,
                1
            );
            free_requests(&slots, &["ready", "waiting"]);
            slots.assert_completely_drained(decay_now());
        })
        .await
        .expect("eligible lane must not remain blocked");
    }

    #[tokio::test(start_paused = true)]
    async fn request_refresh_rechecks_eligibility_after_held_overlap_refresh() {
        tokio::time::timeout(Duration::from_secs(30), async {
            let refresher = Arc::new(BlockingRefresher::new(RefreshedOverlap::default()));
            let (queue, slots) = make_queue_with_blocking_refresher(
                1,
                16,
                64,
                Some(0.0),
                Arc::clone(&refresher),
                ADMISSION_CHANNEL_CAPACITY,
            );
            let (busy, busy_rx) = make_request("busy", 64);
            queue.enqueue(busy).await;
            busy_rx.await.unwrap().unwrap();
            let allowed = Arc::new(AtomicBool::new(true));
            let refresh: crate::types::RequestEligibilityRefresh = {
                let allowed = Arc::clone(&allowed);
                Arc::new(move |_| {
                    Some(Arc::new(if allowed.load(Ordering::SeqCst) {
                        HashSet::from([0])
                    } else {
                        HashSet::new()
                    }))
                })
            };
            let (waiting, waiting_rx) = make_request("waiting", 64);
            queue
                .enqueue_with_refresh(
                    waiting,
                    Some(vec![LocalBlockHash(42)]),
                    None,
                    None,
                    None,
                    Instant::now(),
                    Some(refresh),
                )
                .await;
            assert_eq!(queue.pending_count(), 1);
            tokio::time::advance(Duration::from_secs(11)).await;
            slots
                .mark_prefill_completed(&"busy".to_string(), decay_now())
                .unwrap();
            slots.free(&"busy".to_string(), decay_now()).unwrap();
            queue.update().await;
            refresher.wait_for_calls(1).await;
            assert_eq!(queue.pending_count(), 1);
            allowed.store(false, Ordering::SeqCst);
            refresher.release_one();
            assert!(matches!(
                waiting_rx.await.unwrap(),
                Err(KvSchedulerError::NoEndpoints)
            ));
            slots.assert_completely_drained(decay_now());
        })
        .await
        .expect("post-refresh eligibility must finish");
    }

    #[tokio::test]
    async fn queue_snapshot_uses_request_eligibility_refresh() {
        let refresh: crate::types::RequestEligibilityRefresh =
            Arc::new(|_| Some(Arc::new(HashSet::from([1]))));
        let (queue, _slots) = make_queue_with_providers(2, 16, 256, None, None);
        let (mut request, _response) = make_request("adapter-request", 256);
        request.overlap.effective_cached_tokens = FxHashMap::from_iter([
            (WorkerWithDpRank::from_worker_id(0), 224),
            (WorkerWithDpRank::from_worker_id(1), 32),
        ]);
        assert_eq!(
            queue
                .default_queue_metadata_with_refresh(&request, Instant::now(), Some(&refresh))
                .unwrap()
                .snapshot
                .cached_tokens,
            32
        );
        assert_eq!(
            queue
                .build_classify_request_with_refresh(
                    &request,
                    Instant::now(),
                    WorkerInputs::NONE,
                    Some(&refresh)
                )
                .0
                .scheduling_cost_tokens(),
            224
        );

        request.pinned_worker = Some(WorkerWithDpRank::from_worker_id(0));
        assert_eq!(
            queue
                .default_queue_metadata_with_refresh(&request, Instant::now(), Some(&refresh))
                .unwrap()
                .snapshot
                .cached_tokens,
            0
        );
        assert_eq!(
            queue
                .build_classify_request_with_refresh(
                    &request,
                    Instant::now(),
                    WorkerInputs::NONE,
                    Some(&refresh)
                )
                .0
                .scheduling_cost_tokens(),
            256
        );
    }

    /// A queue starting with zero workers can route after slots and configs arrive.
    #[tokio::test(flavor = "multi_thread")]
    async fn test_worker_updates_after_empty_start() {
        let block_size = 16;
        let isl = 512;

        // Start with zero workers (mimics skip_initial_worker_wait=true)
        let (queue, slots, cfg_tx) = make_queue_with_sender(0, block_size, isl, None, None);

        // Routing with no workers must fail
        let (req_fail, rx_fail) = make_request("before-register", isl);
        queue.enqueue(req_fail).await;
        let resp = rx_fail.await.expect("oneshot dropped");
        assert!(
            matches!(resp, Err(crate::types::KvSchedulerError::NoEndpoints)),
            "expected NoEndpoints before worker updates, got {resp:?}"
        );

        // Add two workers to the slot tracker, then publish their configs.
        slots.upsert_worker(WorkerDpRange::new(100, 0, 1)).unwrap();
        slots.upsert_worker(WorkerDpRange::new(200, 0, 1)).unwrap();

        // Also update the config watch so the selector can see these workers
        let mut configs = HashMap::new();
        for &id in &[100_u64, 200_u64] {
            configs.insert(
                id,
                SimpleWorkerConfig {
                    max_num_batched_tokens: Some(isl as u64),
                    ..Default::default()
                },
            );
        }
        cfg_tx.send(configs).unwrap();

        // Routing after registration must succeed and pick one of the registered workers
        let (req_ok, rx_ok) = make_request("after-register", isl);
        queue.enqueue(req_ok).await;
        let resp = rx_ok
            .await
            .expect("oneshot dropped")
            .expect("scheduling failed");
        assert!(
            resp.response.best_worker.worker_id == 100
                || resp.response.best_worker.worker_id == 200,
            "expected worker 100 or 200, got {}",
            resp.response.best_worker.worker_id
        );

        // Clean up
        slots
            .mark_prefill_completed(&"after-register".to_string(), decay_now())
            .unwrap();
        slots
            .free(&"after-register".to_string(), decay_now())
            .unwrap();
    }

    /// Upserting a new worker preserves existing workers.
    #[tokio::test(flavor = "multi_thread")]
    async fn test_worker_updates_are_additive() {
        let block_size = 16;
        let isl = 256;

        let (queue, slots, cfg_tx) = make_queue_with_sender(0, block_size, isl, None, None);

        // Register worker 10 in slots and config
        slots.upsert_worker(WorkerDpRange::new(10, 0, 1)).unwrap();

        let mut configs = HashMap::new();
        configs.insert(
            10_u64,
            SimpleWorkerConfig {
                max_num_batched_tokens: Some(isl as u64),
                ..Default::default()
            },
        );
        cfg_tx.send(configs.clone()).unwrap();

        // Register worker 20 (worker 10 must NOT be evicted)
        slots.upsert_worker(WorkerDpRange::new(20, 0, 1)).unwrap();

        configs.insert(
            20_u64,
            SimpleWorkerConfig {
                max_num_batched_tokens: Some(isl as u64),
                ..Default::default()
            },
        );
        cfg_tx.send(configs).unwrap();

        // Send enough requests to statistically prove both workers are available
        let mut seen = std::collections::HashSet::new();
        for i in 0..20 {
            let req_id = format!("add-{i}");
            let (req, rx) = make_request(&req_id, isl);
            queue.enqueue(req).await;
            let resp = rx
                .await
                .expect("oneshot dropped")
                .expect("scheduling failed");
            seen.insert(resp.response.best_worker.worker_id);
            slots.mark_prefill_completed(&req_id, decay_now()).unwrap();
            slots.free(&req_id, decay_now()).unwrap();
        }

        assert!(
            seen.contains(&10) && seen.contains(&20),
            "both workers should be reachable after additive registration, saw: {seen:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn allowed_worker_request_joins_backlog_and_dispatches_within_allow_list() {
        let block_size = 16;
        let isl = 256;
        let (queue, slots) = make_queue(2, block_size, isl, Some(0.0));

        let (active_a, active_a_rx) = make_request("active-a", isl);
        queue.enqueue(active_a).await;
        let active_a_worker = active_a_rx
            .await
            .unwrap()
            .unwrap()
            .response
            .best_worker
            .worker_id;

        let (active_b, active_b_rx) = make_request("active-b", isl);
        queue.enqueue(active_b).await;
        active_b_rx.await.unwrap().unwrap();

        let (backlog_head, mut backlog_head_rx) = make_request("backlog-head", isl);
        queue.enqueue(backlog_head).await;
        assert_eq!(queue.pending_count(), 1);

        slots
            .mark_prefill_completed(&"active-a".to_string(), decay_now())
            .unwrap();
        slots.free(&"active-a".to_string(), decay_now()).unwrap();

        let (mut allowed, mut allowed_rx) = make_request("allowed", isl);
        allowed.allowed_worker_ids = Some(HashSet::from([active_a_worker]));
        queue.enqueue(allowed).await;
        assert_eq!(
            queue.pending_count(),
            1,
            "enqueue should dispatch the existing head before the allow-list request"
        );
        assert!(allowed_rx.try_recv().is_err());

        let backlog_head_worker = backlog_head_rx
            .try_recv()
            .expect("existing backlog head should be admitted")
            .expect("backlog head failed")
            .response
            .best_worker
            .worker_id;
        assert!(allowed_rx.try_recv().is_err());

        slots
            .mark_prefill_completed(&"backlog-head".to_string(), decay_now())
            .unwrap();
        slots
            .free(&"backlog-head".to_string(), decay_now())
            .unwrap();
        queue.update().await;

        let allowed_worker = allowed_rx
            .await
            .unwrap()
            .unwrap()
            .response
            .best_worker
            .worker_id;
        assert_eq!(allowed_worker, active_a_worker);

        for request_id in ["active-b", "allowed"] {
            slots
                .mark_prefill_completed(&request_id.to_string(), decay_now())
                .unwrap();
            slots.free(&request_id.to_string(), decay_now()).unwrap();
        }
        assert_eq!(backlog_head_worker, active_a_worker);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_pinned_worker_conflict_with_allowed_ids_fails_early() {
        let (queue, _slots) = make_queue(1, 16, 256, Some(0.0));
        let (mut req, rx) = make_request("conflict", 256);
        req.pinned_worker = Some(WorkerWithDpRank::new(0, 0));
        req.allowed_worker_ids = Some(HashSet::from([1]));

        queue.enqueue(req).await;

        let resp = rx.await.expect("oneshot dropped");
        assert!(matches!(
            resp,
            Err(KvSchedulerError::PinnedWorkerNotAllowed { worker_id: 0 })
        ));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_disallowed_worker_ids_fail_without_queueing() {
        let (queue, _slots) = make_queue(1, 16, 256, Some(0.0));
        let (mut req, rx) = make_request("disallowed", 256);
        req.allowed_worker_ids = Some(HashSet::from([999]));

        queue.enqueue(req).await;

        let resp = rx.await.expect("oneshot dropped");
        assert!(matches!(resp, Err(KvSchedulerError::NoEndpoints)));
        assert_eq!(queue.pending_count(), 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_incompatible_required_taints_fail_without_queueing() {
        let (queue, _slots, cfg_tx) = make_queue_with_sender(1, 16, 256, Some(0.0), None);
        let mut configs = HashMap::new();
        configs.insert(
            0_u64,
            SimpleWorkerConfig {
                max_num_batched_tokens: Some(256),
                taints: HashSet::from(["mdc-a".to_string()]),
                ..Default::default()
            },
        );
        cfg_tx.send(configs).unwrap();

        let (mut req, rx) = make_request("tainted", 256);
        req.routing_constraints = crate::protocols::RoutingConstraints {
            required_taints: HashSet::from(["mdc-b".to_string()]),
            preferred_taints: HashMap::new(),
        };

        queue.enqueue(req).await;

        let resp = rx.await.expect("oneshot dropped");
        assert!(matches!(resp, Err(KvSchedulerError::NoEndpoints)));
        assert_eq!(queue.pending_count(), 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn blocked_session_lane_does_not_block_other_worker() {
        let (queue, slots) = make_queue(2, 16, 256, Some(0.0));

        let (mut first, first_rx) = make_request("pinned-1", 256);
        first.pinned_worker = Some(WorkerWithDpRank::new(1, 0));
        in_session(&mut first, "a");
        queue.enqueue_keyed_by_session_for_test(first).await;
        let first_resp = first_rx.await.unwrap().unwrap();
        assert_eq!(first_resp.response.best_worker, WorkerWithDpRank::new(1, 0));

        let (mut second, mut second_rx) = make_request("pinned-2", 256);
        second.pinned_worker = Some(WorkerWithDpRank::new(1, 0));
        in_session(&mut second, "b");
        queue.enqueue_keyed_by_session_for_test(second).await;
        assert_eq!(queue.pending_count(), 1);
        assert!(
            second_rx.try_recv().is_err(),
            "request should remain queued"
        );

        let (mut other_worker, mut other_worker_rx) = make_request("pinned-0", 256);
        other_worker.pinned_worker = Some(WorkerWithDpRank::new(0, 0));
        in_session(&mut other_worker, "c");
        queue.enqueue_keyed_by_session_for_test(other_worker).await;
        assert_eq!(queue.pending_count(), 1);
        let other_worker_resp = other_worker_rx
            .try_recv()
            .expect("other worker request should have been scheduled")
            .expect("scheduling returned error");
        assert_eq!(
            other_worker_resp.response.best_worker,
            WorkerWithDpRank::new(0, 0)
        );
        assert!(
            second_rx.try_recv().is_err(),
            "pinned request should still be queued"
        );

        slots
            .mark_prefill_completed(&"pinned-1".to_string(), decay_now())
            .unwrap();
        slots.free(&"pinned-1".to_string(), decay_now()).unwrap();
        queue.capacity_changed(Some(WorkerWithDpRank::new(1, 0)));

        let second_resp = tokio::time::timeout(Duration::from_secs(1), second_rx)
            .await
            .expect("capacity notification should schedule the pinned request")
            .expect("response channel should remain open");
        let second_resp = second_resp.expect("scheduling returned error");
        assert_eq!(
            second_resp.response.best_worker,
            WorkerWithDpRank::new(1, 0)
        );
        assert_eq!(queue.pending_count(), 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_queue_prefill_busy_check_ignores_untracked_prefill_tokens() {
        let (queue, slots) = make_queue(1, 16, 256, Some(0.0));

        let (mut req1, rx1) = make_request("req-1", 256);
        req1.track_prefill_tokens = false;
        queue.enqueue(req1).await;
        let _resp1 = rx1.await.unwrap().unwrap();
        assert_eq!(
            slots
                .active_tokens(decay_now())
                .get(&WorkerWithDpRank::new(0, 0))
                .copied(),
            Some(0)
        );

        let (req2, rx2) = make_request("req-2", 256);
        queue.enqueue(req2).await;
        let _resp2 = rx2.await.unwrap().unwrap();
        assert_eq!(queue.pending_count(), 0);

        let _ = slots.mark_prefill_completed(&"req-1".to_string(), decay_now());
        let _ = slots.free(&"req-1".to_string(), decay_now());
        let _ = slots.mark_prefill_completed(&"req-2".to_string(), decay_now());
        let _ = slots.free(&"req-2".to_string(), decay_now());
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn update_refresh_can_change_selected_worker_after_queue_wait() {
        let block_size = 16u32;
        let isl = 64usize;
        let refresher = Arc::new(CountingRefresher {
            calls: AtomicUsize::new(0),
            last_retain_kv_transfer_chain: AtomicBool::new(false),
            response: RefreshedOverlap {
                kv_transfer_candidates: Some(KvTransferCandidates {
                    block_hashes: vec![
                        ExternalSequenceBlockHash(101),
                        ExternalSequenceBlockHash(102),
                    ],
                    owner_prefix_blocks: vec![(WorkerWithDpRank::new(1, 0).into(), 2)],
                    source_intervals: Vec::new(),
                    routing_snapshot: None,
                }),
                overlap: OverlapSignals {
                    tier_overlap_blocks: Default::default(),
                    effective_overlap_blocks: FxHashMap::from_iter([
                        (WorkerWithDpRank::new(0, 0), 1.0),
                        (WorkerWithDpRank::new(1, 0), 9.0),
                    ]),
                    effective_cached_tokens: FxHashMap::from_iter([
                        (WorkerWithDpRank::new(0, 0), 16),
                        (WorkerWithDpRank::new(1, 0), 144),
                    ]),
                },
            },
        });
        let (queue, slots) =
            make_queue_with_refresher(2, block_size, isl, Some(0.0), refresher.clone());

        let (mut req1, rx1) = make_request("req-1", isl);
        req1.overlap
            .effective_overlap_blocks
            .insert(WorkerWithDpRank::new(0, 0), 3.0);
        req1.overlap
            .effective_cached_tokens
            .insert(WorkerWithDpRank::new(0, 0), 48);
        queue.enqueue(req1).await;
        let resp1 = rx1.await.expect("rx1 dropped").expect("req-1 failed");
        assert_eq!(resp1.response.best_worker, WorkerWithDpRank::new(0, 0));

        let (mut req2, rx2) = make_request("req-2", isl);
        req2.overlap
            .effective_overlap_blocks
            .insert(WorkerWithDpRank::new(1, 0), 3.0);
        req2.overlap
            .effective_cached_tokens
            .insert(WorkerWithDpRank::new(1, 0), 48);
        queue.enqueue(req2).await;
        let resp2 = rx2.await.expect("rx2 dropped").expect("req-2 failed");
        assert_eq!(resp2.response.best_worker, WorkerWithDpRank::new(1, 0));

        let (mut req3, rx3) = make_request("req-3", isl);
        req3.retain_kv_transfer_chain = true;
        req3.overlap
            .effective_overlap_blocks
            .insert(WorkerWithDpRank::new(0, 0), 8.0);
        req3.overlap
            .effective_overlap_blocks
            .insert(WorkerWithDpRank::new(1, 0), 2.0);
        req3.overlap
            .effective_cached_tokens
            .insert(WorkerWithDpRank::new(0, 0), 128);
        req3.overlap
            .effective_cached_tokens
            .insert(WorkerWithDpRank::new(1, 0), 32);
        queue
            .enqueue_with_block_hashes(req3, Some(vec![LocalBlockHash(42)]))
            .await;
        assert_eq!(queue.pending_count(), 1);
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 0);

        tokio::time::advance(Duration::from_secs(11)).await;

        slots.free(&"req-1".to_string(), decay_now()).unwrap();
        slots.free(&"req-2".to_string(), decay_now()).unwrap();
        queue.update().await;

        let resp3 = rx3.await.expect("rx3 dropped").expect("req-3 failed");
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        assert!(
            refresher
                .last_retain_kv_transfer_chain
                .load(Ordering::Relaxed)
        );
        assert_eq!(resp3.response.best_worker, WorkerWithDpRank::new(1, 0));
        assert_eq!(resp3.response.effective_overlap_blocks, 9.0);
        assert_eq!(resp3.response.cached_tokens, 144);
        assert_eq!(
            resp3
                .response
                .kv_transfer_candidates
                .as_ref()
                .map(|candidates| candidates.owner_prefix_blocks.as_slice()),
            Some(&[(WorkerWithDpRank::new(1, 0).into(), 2)][..])
        );
        assert_eq!(queue.pending_count(), 0);
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn update_refresh_drops_kv_transfer_candidates_when_retention_disabled() {
        let block_size = 16u32;
        let isl = 64usize;
        let worker = WorkerWithDpRank::new(0, 0);
        let refresher = Arc::new(CountingRefresher {
            calls: AtomicUsize::new(0),
            last_retain_kv_transfer_chain: AtomicBool::new(true),
            response: RefreshedOverlap {
                kv_transfer_candidates: Some(KvTransferCandidates {
                    block_hashes: vec![ExternalSequenceBlockHash(101)],
                    owner_prefix_blocks: vec![(worker.into(), 1)],
                    source_intervals: Vec::new(),
                    routing_snapshot: None,
                }),
                overlap: OverlapSignals {
                    tier_overlap_blocks: Default::default(),
                    effective_overlap_blocks: FxHashMap::from_iter([(worker, 5.0)]),
                    effective_cached_tokens: FxHashMap::from_iter([(worker, 80)]),
                },
            },
        });
        let (queue, slots) =
            make_queue_with_refresher(1, block_size, isl, Some(0.0), refresher.clone());

        let (req1, rx1) = make_request("req-1", isl);
        queue.enqueue(req1).await;
        let _ = rx1.await.expect("rx1 dropped").expect("req-1 failed");

        let (req2, rx2) = make_request("req-2", isl);
        queue
            .enqueue_with_block_hashes(req2, Some(vec![LocalBlockHash(42)]))
            .await;
        assert_eq!(queue.pending_count(), 1);

        tokio::time::advance(Duration::from_secs(11)).await;
        slots.free(&"req-1".to_string(), decay_now()).unwrap();
        queue.update().await;

        let resp2 = rx2.await.expect("rx2 dropped").expect("req-2 failed");
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        assert!(
            !refresher
                .last_retain_kv_transfer_chain
                .load(Ordering::Relaxed)
        );
        assert_eq!(resp2.response.best_worker, worker);
        assert_eq!(resp2.response.effective_overlap_blocks, 5.0);
        assert_eq!(resp2.response.cached_tokens, 80);
        assert!(resp2.response.kv_transfer_candidates.is_none());
        assert_eq!(queue.pending_count(), 0);
    }

    /// Books a request with `isl` prefill tokens on `worker` from outside the queue.
    fn occupy_worker(
        slots: &ActiveSequencesMultiWorker<NoopSequencePublisher>,
        request_id: &str,
        worker: WorkerWithDpRank,
        isl: usize,
    ) {
        slots
            .add_request(
                SequenceRequest {
                    request_id: request_id.to_string(),
                    token_sequence: None,
                    track_prefill_tokens: true,
                    expected_output_tokens: None,
                    prefill_load_hint: Some(PrefillLoadHint {
                        initial_effective_prefill_tokens: isl,
                        expected_prefill_duration: None,
                    }),
                    worker,
                },
                decay_now(),
            )
            .unwrap();
    }

    /// A head that lost its room during a refresh and waits past the threshold again
    /// refreshes again. When that refresh times out, the request keeps the scores of the
    /// one before, not those it was queued with.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn a_refresh_without_scores_leaves_those_of_the_refresh_before() {
        let worker = WorkerWithDpRank::new(0, 0);
        let refresher = Arc::new(BlockingRefresher::new(RefreshedOverlap {
            overlap: OverlapSignals {
                tier_overlap_blocks: Default::default(),
                effective_overlap_blocks: FxHashMap::from_iter([(worker, 3.0)]),
                effective_cached_tokens: FxHashMap::from_iter([(worker, 48)]),
            },
            kv_transfer_candidates: None,
        }));
        let (queue, slots) = make_queue_with_blocking_refresher(
            1,
            16,
            64,
            Some(0.0),
            Arc::clone(&refresher),
            ADMISSION_CHANNEL_CAPACITY,
        );
        let (active, active_rx) = make_request("active", 64);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();
        let (waiting, mut waiting_rx) = make_request("waiting", 64);
        queue
            .enqueue_with_block_hashes(waiting, Some(vec![LocalBlockHash(42)]))
            .await;
        tokio::time::advance(Duration::from_secs(11)).await;
        free_requests(&slots, &["active"]);
        queue.update().await;
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);

        // Another request takes the worker during the first refresh, so the head waits.
        occupy_worker(&slots, "occupier", worker, 64);
        refresher.release_one();
        queue.update().await;
        queue.update().await;
        assert!(matches!(
            waiting_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));

        // The worker frees once the first result is past the threshold, so a second refresh
        // starts. It is never released: at its timeout the head goes on the first result.
        tokio::time::advance(Duration::from_secs(11)).await;
        free_requests(&slots, &["occupier"]);
        queue.update().await;
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 2);
        let response = waiting_rx.await.unwrap().unwrap().response;
        assert_eq!(response.cached_tokens, 48);
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 2);
        free_requests(&slots, &["waiting"]);
        slots.assert_completely_drained(decay_now());
    }

    /// A lane's heap holds its entries inline, and a `Vec` starts with room for four elements
    /// only while one is at most 1,024 bytes; past that it starts with one and reallocates
    /// on a lane's second and third requests.
    #[test]
    fn a_queued_entry_fits_four_to_a_lanes_first_allocation() {
        let entry = std::mem::size_of::<dynamo_admission::PolicyQueueEntry<QueuedRequest>>();
        assert!(entry <= 1024, "a queued entry is {entry} bytes");
    }

    /// Panics on one call, counted from 1, and answers `response` on the others.
    struct PanicsOnCall {
        calls: AtomicUsize,
        panics_on: usize,
        response: RefreshedOverlap,
    }

    #[async_trait]
    impl OverlapScoresRefresh for PanicsOnCall {
        async fn refresh(
            &self,
            _block_hashes: &[LocalBlockHash],
            _retain_kv_transfer_chain: bool,
        ) -> Option<RefreshedOverlap> {
            if self.calls.fetch_add(1, Ordering::Relaxed) + 1 == self.panics_on {
                panic!("the refresher failed");
            }
            Some(self.response.clone())
        }
    }

    /// A refresh that panics still ends: its head goes on the scores it has, and the drain
    /// goes on to the next stale head's refresh.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn a_refresher_that_panics_does_not_strand_its_head() {
        let (queue, slots) = make_queue(2, 16, 64, Some(0.0));
        let (mut actor, _) = full_actor_with_refresher(&queue, &slots, 2, Duration::from_secs(10));
        let refresher = Arc::new(PanicsOnCall {
            calls: AtomicUsize::new(0),
            panics_on: 1,
            response: RefreshedOverlap::default(),
        });
        actor.head_refresher = Some(HeadRefresher::new(
            Arc::clone(&refresher) as Arc<dyn OverlapScoresRefresh>,
            Duration::from_secs(10),
            Arc::clone(&actor.capacity_updates),
            actor.block_size,
        ));
        let mut responses = Vec::new();
        for session in ["first", "second"] {
            let (mut request, response_rx) = make_request(session, 64);
            in_session(&mut request, session);
            enqueue_refreshable(&queue, &mut actor, request);
            responses.push(response_rx);
        }
        tokio::time::advance(Duration::from_secs(11)).await;
        free_requests(&slots, &["active-0", "active-1"]);
        actor.handle_update(Some(RecheckScope::Capacity));

        for (calls, response_rx) in responses.iter_mut().enumerate() {
            tokio::task::yield_now().await;
            assert_eq!(refresher.calls.load(Ordering::Relaxed), calls + 1);
            actor.handle_update(None);
            response_rx.try_recv().unwrap().unwrap();
        }
        assert_eq!(actor.pending.pending_count(), 0);
        free_requests(&slots, &["first", "second"]);
        slots.assert_completely_drained(decay_now());
    }

    /// A head whose second refresh panics keeps the scores of its first: they stay with the
    /// queued request, not on the task that unwinds.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn a_refresh_that_panics_leaves_the_scores_of_the_refresh_before() {
        let worker = WorkerWithDpRank::new(0, 0);
        let (queue, slots) = make_queue(1, 16, 64, Some(0.0));
        let (mut actor, _) = full_actor_with_refresher(&queue, &slots, 1, Duration::from_secs(10));
        let refresher = Arc::new(PanicsOnCall {
            calls: AtomicUsize::new(0),
            panics_on: 2,
            response: RefreshedOverlap {
                overlap: OverlapSignals {
                    tier_overlap_blocks: Default::default(),
                    effective_overlap_blocks: FxHashMap::from_iter([(worker, 3.0)]),
                    effective_cached_tokens: FxHashMap::from_iter([(worker, 48)]),
                },
                kv_transfer_candidates: None,
            },
        });
        actor.head_refresher = Some(HeadRefresher::new(
            Arc::clone(&refresher) as Arc<dyn OverlapScoresRefresh>,
            Duration::from_secs(10),
            Arc::clone(&actor.capacity_updates),
            actor.block_size,
        ));
        let (waiting, mut waiting_rx) = make_request("waiting", 64);
        enqueue_refreshable(&queue, &mut actor, waiting);
        tokio::time::advance(Duration::from_secs(11)).await;
        free_requests(&slots, &["active-0"]);
        actor.handle_update(Some(RecheckScope::Capacity));

        // Another request takes the worker during the first refresh, so the head waits.
        occupy_worker(&slots, "occupier", worker, 64);
        tokio::task::yield_now().await;
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        actor.handle_update(None);
        assert!(matches!(
            waiting_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));

        // The worker frees once the first result is past the threshold, and the second
        // refresh panics.
        tokio::time::advance(Duration::from_secs(11)).await;
        free_requests(&slots, &["occupier"]);
        actor.handle_update(Some(RecheckScope::Capacity));
        tokio::task::yield_now().await;
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 2);
        actor.handle_update(None);
        let response = waiting_rx.try_recv().unwrap().unwrap().response;
        assert_eq!(response.cached_tokens, 48);
        free_requests(&slots, &["waiting"]);
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn a_refreshed_request_waits_when_its_worker_filled_during_the_refresh() {
        let block_size = 16u32;
        let isl = 64usize;
        let worker = WorkerWithDpRank::new(0, 0);
        let refresher = Arc::new(BlockingRefresher::new(RefreshedOverlap {
            overlap: OverlapSignals {
                tier_overlap_blocks: Default::default(),
                effective_overlap_blocks: FxHashMap::from_iter([(worker, 7.0)]),
                effective_cached_tokens: FxHashMap::from_iter([(worker, 56)]),
            },
            kv_transfer_candidates: None,
        }));
        let (queue, slots) = make_queue_with_blocking_refresher(
            1,
            block_size,
            isl,
            Some(0.0),
            refresher.clone(),
            ADMISSION_CHANNEL_CAPACITY,
        );

        let (req1, rx1) = make_request("req-1", isl);
        queue.enqueue(req1).await;
        let _ = rx1.await.expect("rx1 dropped").expect("req-1 failed");

        let (mut req2, mut rx2) = make_request("req-2", isl);
        req2.overlap
            .effective_overlap_blocks
            .insert(WorkerWithDpRank::new(0, 0), 4.0);
        req2.overlap
            .effective_cached_tokens
            .insert(WorkerWithDpRank::new(0, 0), 64);
        queue
            .enqueue_with_block_hashes(req2, Some(vec![LocalBlockHash(42)]))
            .await;
        assert_eq!(queue.pending_count(), 1);
        assert_eq!(
            queue.class_queue_stats(0).unwrap().pending_cached_tokens,
            64
        );

        slots
            .mark_prefill_completed(&"req-1".to_string(), decay_now())
            .unwrap();
        slots.free(&"req-1".to_string(), decay_now()).unwrap();

        tokio::time::advance(Duration::from_secs(11)).await;

        let update = {
            let queue = Arc::clone(&queue);
            tokio::spawn(async move {
                queue.update().await;
            })
        };
        refresher.wait_for_calls(1).await;
        // The request stays queued, and counted, while its scores refresh, and the update is
        // answered meanwhile.
        update.await.unwrap();
        assert_eq!(queue.pending_count(), 1);
        assert_eq!(
            queue.class_queue_stats(0).unwrap().pending_cached_tokens,
            64
        );

        occupy_worker(&slots, "occupy-during-refresh", worker, isl);

        // Another request took the worker during the refresh. The refreshed request is asked
        // again, finds no room, and waits.
        refresher.release_one();
        queue.update().await;
        queue.update().await;
        assert!(matches!(
            rx2.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        assert_eq!(queue.pending_count(), 1);

        // The worker frees within the refresh threshold: the request is admitted on the
        // scores its refresh read, with no second refresh.
        slots
            .mark_prefill_completed(&"occupy-during-refresh".to_string(), decay_now())
            .unwrap();
        slots
            .free(&"occupy-during-refresh".to_string(), decay_now())
            .unwrap();
        queue.update().await;
        let resp2 = rx2.await.expect("rx2 dropped").expect("req-2 failed");
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        assert_eq!(resp2.response.best_worker, worker);
        assert_eq!(resp2.response.effective_overlap_blocks, 7.0);
        assert_eq!(resp2.response.cached_tokens, 56);
        assert_eq!(queue.pending_count(), 0);

        slots
            .mark_prefill_completed(&"req-2".to_string(), decay_now())
            .unwrap();
        slots.free(&"req-2".to_string(), decay_now()).unwrap();
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn cancelled_enqueue_wait_keeps_cleanup_behind_command() {
        let block_size = 16u32;
        let isl = 64usize;
        let refresher = Arc::new(BlockingRefresher::new(RefreshedOverlap::default()));
        let (queue, slots) =
            make_queue_with_blocking_refresher(1, block_size, isl, Some(0.0), refresher.clone(), 1);

        let (active, active_rx) = make_request("active", isl);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();

        let (queued, queued_rx) = make_request("queued", isl);
        queue
            .enqueue_with_block_hashes(queued, Some(vec![LocalBlockHash(42)]))
            .await;
        slots.free(&"active".to_owned(), decay_now()).unwrap();
        tokio::time::advance(Duration::from_secs(11)).await;

        let update = {
            let queue = Arc::clone(&queue);
            tokio::spawn(async move { queue.update().await })
        };
        refresher.wait_for_calls(1).await;

        // The waiter is cancelled as soon as its command is accepted: the lease travels
        // inside the command until the actor establishes request ownership.
        let (cancelled, cancelled_rx) = make_request("cancelled", isl);
        let lease = queue.new_request_lifecycle_lease(Some("cancelled"));
        let queue_metadata = queue
            .default_queue_metadata_with_refresh(&cancelled, Instant::now(), None)
            .unwrap();
        let (ack_tx, ack_rx) = oneshot::channel();
        queue
            .admission_tx
            .send(AdmissionCommand::Enqueue {
                ingress_priority: None,
                request: cancelled,
                eligibility_refresh: None,
                attempt_tx: None,
                block_hashes: None,
                prepared: None,
                queue_metadata,
                lease,
                ack_tx,
            })
            .await
            .unwrap();
        drop(ack_rx);
        drop(cancelled_rx);

        // The command is applied during the refresh, which keeps running. The failed
        // acknowledgement returns the lease, whose cleanup follows the command: the waiter
        // entered the queue and leaves it before the update behind it is answered. Only the
        // refreshing request still waits.
        update.await.unwrap();
        queue.update().await;
        assert_eq!(queue.pending_count(), 1);
        assert_eq!(class_outcomes(&queue, 0), (3, 0, 0));
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);

        // Released, the refresh lets its request go; the cleaned-up waiter never books.
        refresher.release_one();
        queued_rx.await.unwrap().unwrap();
        queue.update().await;
        assert_eq!(queue.pending_count(), 0);
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);

        slots.free(&"queued".to_owned(), decay_now()).unwrap();
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn continuation_drain_does_not_self_send_into_saturated_actor_channel() {
        let block_size = 16u32;
        let isl = 64usize;
        let refresher = Arc::new(BlockingRefresher::new(RefreshedOverlap::default()));
        let (queue, slots) =
            make_queue_with_blocking_refresher(2, block_size, isl, Some(0.0), refresher.clone(), 1);

        for id in ["active-0", "active-1"] {
            let (active, active_rx) = make_request(id, isl);
            queue.enqueue(active).await;
            active_rx.await.unwrap().unwrap();
        }
        let (queued, queued_rx) = make_request("queued", isl);
        queue
            .enqueue_with_block_hashes(queued, Some(vec![LocalBlockHash(42)]))
            .await;
        let (following, following_rx) = make_request("following", isl);
        queue.enqueue(following).await;
        for id in ["active-0", "active-1"] {
            slots
                .mark_prefill_completed(&id.to_string(), decay_now())
                .unwrap();
            slots.free(&id.to_string(), decay_now()).unwrap();
        }
        tokio::time::advance(Duration::from_secs(11)).await;

        let update = {
            let queue = Arc::clone(&queue);
            tokio::spawn(async move { queue.update().await })
        };
        refresher.wait_for_calls(1).await;
        // Hold every command permit while the head is held for its refresh.
        let permits = queue
            .admission_tx
            .reserve_many(queue.admission_tx.max_capacity())
            .await
            .unwrap();
        assert_eq!(
            queue.admission_tx.capacity(),
            0,
            "test must saturate the actor command channel"
        );

        refresher.release_one();
        for response_rx in [queued_rx, following_rx] {
            tokio::time::timeout(Duration::from_secs(1), response_rx)
                .await
                .expect("the drain deadlocked with a full actor command channel")
                .unwrap()
                .unwrap();
        }
        update.await.unwrap();
        drop(permits);

        for id in ["queued", "following"] {
            slots
                .mark_prefill_completed(&id.to_string(), decay_now())
                .unwrap();
            slots.free(&id.to_string(), decay_now()).unwrap();
        }
        slots.assert_completely_drained(decay_now());
    }

    /// Enqueues request `id` into `policy_class` through the classifier path, with an
    /// explicit deadline when `due_at` is set, and router ingress now.
    async fn enqueue_to_class<Sel, RF>(
        queue: &SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, Sel, RF>,
        id: &str,
        policy_class: &str,
        due_at: Option<Instant>,
        block_hashes: Option<Vec<LocalBlockHash>>,
    ) -> SchedulingResponseReceiver
    where
        Sel: WorkerSelector<SimpleWorkerConfig> + Send + 'static,
        RF: OverlapScoresRefresh + Send + Sync + 'static,
    {
        enqueue_to_class_with_refresh(queue, id, policy_class, due_at, block_hashes, None).await
    }

    async fn enqueue_to_class_with_refresh<Sel, RF>(
        queue: &SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, Sel, RF>,
        id: &str,
        policy_class: &str,
        due_at: Option<Instant>,
        block_hashes: Option<Vec<LocalBlockHash>>,
        eligibility_refresh: Option<crate::types::RequestEligibilityRefresh>,
    ) -> SchedulingResponseReceiver
    where
        Sel: WorkerSelector<SimpleWorkerConfig> + Send + 'static,
        RF: OverlapScoresRefresh + Send + Sync + 'static,
    {
        let (mut request, response_rx) = make_request(id, 64);
        request.policy_class = Some(policy_class.to_string());
        let ingress_at = Instant::now();
        let classified = due_at.map(|due_at| {
            let mut classified = queue
                .build_classify_request_with_refresh(
                    &request,
                    ingress_at,
                    WorkerInputs::NONE,
                    eligibility_refresh.as_ref(),
                )
                .0;
            classified.set_due_at(due_at);
            classified
        });
        queue
            .enqueue_with_refresh(
                request,
                block_hashes,
                None,
                None,
                classified,
                ingress_at,
                eligibility_refresh,
            )
            .await;
        response_rx
    }

    /// Enqueues a 64-token request of `policy_class` that may run on `worker_id` only.
    async fn enqueue_on_worker<Sel, RF>(
        queue: &SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, Sel, RF>,
        id: &str,
        policy_class: &str,
        worker_id: u64,
        block_hashes: Option<Vec<LocalBlockHash>>,
    ) -> SchedulingResponseReceiver
    where
        Sel: WorkerSelector<SimpleWorkerConfig> + Send + 'static,
        RF: OverlapScoresRefresh + Send + Sync + 'static,
    {
        let (mut request, response_rx) = make_request(id, 64);
        request.policy_class = Some(policy_class.to_string());
        request.allowed_worker_ids = Some(HashSet::from([worker_id]));
        queue
            .enqueue_admitted_with_block_hashes_and_lease(
                request,
                block_hashes,
                None,
                None,
                None,
                Instant::now(),
            )
            .await;
        response_rx
    }

    /// Waits for a deadline rejection and returns its arrival time, counted from `start`.
    async fn rejected_after(response_rx: SchedulingResponseReceiver, start: Instant) -> Duration {
        assert!(matches!(
            response_rx.await.unwrap(),
            Err(KvSchedulerError::DeadlineExceeded)
        ));
        Instant::now() - start
    }

    /// The class's received total and its two rejection totals: due time passed, then queue
    /// size exceeded.
    fn class_outcomes<Sel, RF>(
        queue: &SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, Sel, RF>,
        class_index: usize,
    ) -> (u64, u64, u64)
    where
        Sel: WorkerSelector<SimpleWorkerConfig> + Send + 'static,
        RF: OverlapScoresRefresh + Send + Sync + 'static,
    {
        let stats = queue.class_queue_stats(class_index).unwrap();
        (
            stats.received_total,
            stats.rejected_due_time_passed_total,
            stats.rejected_queue_size_exceeded_total,
        )
    }

    fn free_requests(slots: &ActiveSequencesMultiWorker<NoopSequencePublisher>, ids: &[&str]) {
        for id in ids {
            slots.free(&id.to_string(), decay_now()).unwrap();
        }
    }

    /// Enqueues request `id` straight into a test actor, with an explicit deadline when
    /// `due_at` is set. Returns what `handle_enqueue` reports: whether ready work may have
    /// changed, as when the request entered the queue.
    fn enqueue_into_actor(
        queue: &SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>,
        actor: &mut SchedulerQueueActor<
            NoopSequencePublisher,
            SimpleWorkerConfig,
            DefaultWorkerSelector,
        >,
        id: &str,
        due_at: Option<Instant>,
    ) -> (bool, SchedulingResponseReceiver) {
        let (request, response_rx) = make_request(id, 64);
        let queued = enqueue_request_into_actor(queue, actor, request, None, due_at);
        (queued, response_rx)
    }

    /// Enqueues `request` straight into a test actor, with an optional lifecycle transfer and
    /// explicit deadline. Returns what `handle_enqueue` reports, as [`enqueue_into_actor`] does.
    fn enqueue_request_into_actor(
        queue: &SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>,
        actor: &mut SchedulerQueueActor<
            NoopSequencePublisher,
            SimpleWorkerConfig,
            DefaultWorkerSelector,
        >,
        request: SchedulingRequest,
        lifecycle_transfer: Option<Arc<AdmissionLifecycleTransfer>>,
        due_at: Option<Instant>,
    ) -> bool {
        let now = Instant::now();
        let mut metadata = queue
            .default_queue_metadata_with_refresh(&request, now, None)
            .unwrap();
        metadata.due_at = due_at;
        metadata.lane_key = keyed_by_session(&request);
        actor.handle_enqueue(
            request,
            None,
            None,
            lifecycle_transfer,
            None,
            None,
            metadata,
            None,
        )
    }

    struct BlockedSharedHead {
        queue:
            Arc<SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>>,
        slots: Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
        actor:
            SchedulerQueueActor<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>,
        start: Instant,
        head_rx: SchedulingResponseReceiver,
        successor_rx: SchedulingResponseReceiver,
        overdue_rx: Option<SchedulingResponseReceiver>,
    }

    /// Two workers. Busy worker 0 blocks the head of class `a`'s shared queue, which may run only
    /// there and is due at `head_due_ms`. Behind it waits a `successor_isl`-token successor that
    /// idle worker 1 could serve: a shared queue does not search past its blocked head. Rejecting
    /// the head takes `head_rejection` of the paused clock. With `overdue`, class `b` holds an
    /// entry for worker 0, due at 99 ms, whose rejection takes 2 ms. Returns at 100 ms.
    async fn blocked_shared_head(
        profile: PolicyProfile,
        head_due_ms: u64,
        head_rejection: Duration,
        successor_isl: usize,
        overdue: bool,
    ) -> BlockedSharedHead {
        let (queue, slots) = make_queue_with_profile(2, 16, 64, profile);
        let mut actor = actor_for_test(&queue, &slots);
        let start = Instant::now();
        let at = |millis| Some(start + Duration::from_millis(millis));
        let pinned = |id: &str, class: &str| {
            let (mut request, response_rx) = make_request(id, 16);
            request.pinned_worker = Some(WorkerWithDpRank::new(0, 0));
            request.policy_class = Some(class.to_string());
            (request, response_rx)
        };
        let (active, mut active_rx) = pinned("active", "a");
        assert!(enqueue_request_into_actor(
            &queue, &mut actor, active, None, None
        ));
        actor.handle_update(Some(RecheckScope::All));
        active_rx.try_recv().unwrap().unwrap();

        let (mut head, mut head_rx) = make_request("head", 16);
        head.allowed_worker_ids = Some(HashSet::from([0]));
        head.policy_class = Some("a".to_string());
        assert!(enqueue_request_into_actor(
            &queue,
            &mut actor,
            head,
            None,
            at(head_due_ms)
        ));
        if !head_rejection.is_zero() {
            advance_clock_on_response(&mut head_rx, head_rejection);
        }
        let (mut successor, mut successor_rx) = make_request("successor", successor_isl);
        successor.policy_class = Some("a".to_string());
        assert!(enqueue_request_into_actor(
            &queue, &mut actor, successor, None, None
        ));
        let mut overdue_rx = None;
        if overdue {
            let (request, mut response_rx) = pinned("overdue", "b");
            assert!(enqueue_request_into_actor(
                &queue,
                &mut actor,
                request,
                None,
                at(99)
            ));
            advance_clock_on_response(&mut response_rx, Duration::from_millis(2));
            overdue_rx = Some(response_rx);
        }
        actor.handle_update(Some(RecheckScope::All));
        assert!(matches!(
            successor_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        tokio::time::advance(Duration::from_millis(100)).await;
        BlockedSharedHead {
            queue,
            slots,
            actor,
            start,
            head_rx,
            successor_rx,
            overdue_rx,
        }
    }

    /// Classes `first` and `second`, each with a 100-token quantum and no queueing threshold.
    fn two_class_profile() -> PolicyProfile {
        policy_profile(
            Some("first"),
            vec![
                PolicyClassConfig {
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    ..class("first", 100)
                },
                PolicyClassConfig {
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    ..class("second", 100)
                },
            ],
        )
    }

    #[tokio::test(start_paused = true)]
    async fn class_queues_expire_at_their_own_due_times() {
        let profile = policy_profile(
            Some("fast"),
            vec![
                PolicyClassConfig {
                    slo_ttft_ms: NonZeroU32::new(100),
                    controlled_delay: true,
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    ..class("fast", 1)
                },
                PolicyClassConfig {
                    slo_ttft_ms: NonZeroU32::new(200),
                    controlled_delay: true,
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    ..class("medium", 1)
                },
                PolicyClassConfig {
                    slo_ttft_ms: NonZeroU32::new(300),
                    controlled_delay: true,
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    ..class("slow", 1)
                },
            ],
        );
        let (queue, slots) = make_queue_with_profile(1, 16, 64, profile);
        let start = Instant::now();
        let millis = Duration::from_millis;
        let active = enqueue_to_class(&queue, "active", "fast", None, None).await;
        active.await.unwrap().unwrap();
        // The worker stays busy, so only the classes' due times wake the actor.
        let fast = enqueue_to_class(&queue, "fast", "fast", None, None).await;
        let medium = enqueue_to_class(&queue, "medium", "medium", None, None).await;
        let slow = enqueue_to_class(&queue, "slow", "slow", None, None).await;
        tokio::time::advance(millis(10)).await;
        // An earlier deadline moves only the slow queue's due time.
        let slow_explicit = enqueue_to_class(
            &queue,
            "slow-explicit",
            "slow",
            Some(start + millis(150)),
            None,
        )
        .await;
        tokio::time::advance(millis(10)).await;
        let medium_later = enqueue_to_class(&queue, "medium-later", "medium", None, None).await;

        assert_eq!(rejected_after(fast, start).await, millis(100));
        tokio::time::advance(millis(20)).await;
        let fast_later = enqueue_to_class(&queue, "fast-later", "fast", None, None).await;
        assert_eq!(rejected_after(slow_explicit, start).await, millis(150));
        assert_eq!(rejected_after(medium, start).await, millis(200));
        // Two queues due at the same instant both expire on that wake.
        assert_eq!(rejected_after(medium_later, start).await, millis(220));
        assert_eq!(rejected_after(fast_later, start).await, millis(220));
        assert_eq!(rejected_after(slow, start).await, millis(300));
        // An emptied queue has a due time again when an arrival refills it.
        let refill = enqueue_to_class(&queue, "refill", "fast", None, None).await;
        assert_eq!(rejected_after(refill, start).await, millis(400));

        assert_eq!(queue.pending_count(), 0);
        for (class_index, outcomes) in [(0, (4, 3, 0)), (1, (2, 2, 0)), (2, (2, 2, 0))] {
            assert_eq!(class_outcomes(&queue, class_index), outcomes);
        }
        free_requests(&slots, &["active"]);
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(start_paused = true)]
    async fn next_due_time_follows_its_queue_head_through_cancellation_and_refill() {
        let profile = policy_profile(
            None,
            vec![PolicyClassConfig {
                slo_ttft_ms: NonZeroU32::new(100),
                controlled_delay: true,
                busy_thresholds: BusyThresholds::default()
                    .with_prefill_busy_threshold_frac(Some(0.0)),
                ..class("standard", 1)
            }],
        );
        let (queue, slots) = make_queue_with_profile(1, 16, 64, profile);
        let mut actor = actor_for_test(&queue, &slots);
        let start = Instant::now();
        let at = |millis| Some(start + Duration::from_millis(millis));
        let metadata = |request: &SchedulingRequest| {
            queue
                .default_queue_metadata_with_refresh(request, Instant::now(), None)
                .unwrap()
        };

        let (active, mut active_rx) = make_request("active", 64);
        let active_metadata = metadata(&active);
        assert!(actor.handle_enqueue(active, None, None, None, None, None, active_metadata, None));
        actor.handle_update(Some(RecheckScope::All));
        active_rx.try_recv().unwrap().unwrap();
        assert_eq!(actor.pending.next_due_at(0), None);

        let head_transfer = Arc::new(AdmissionLifecycleTransfer::new("head".to_string()));
        let (head, mut head_rx) = make_request("head", 64);
        let head_metadata = metadata(&head);
        assert!(actor.handle_enqueue(
            head,
            None,
            None,
            Some(Arc::clone(&head_transfer)),
            None,
            None,
            head_metadata,
            None,
        ));
        assert_eq!(actor.pending.next_due_at(0), at(100));
        tokio::time::advance(Duration::from_millis(50)).await;
        let (later, mut later_rx) = make_request("later", 64);
        let later_metadata = metadata(&later);
        assert!(actor.handle_enqueue(later, None, None, None, None, None, later_metadata, None));
        assert_eq!(actor.pending.next_due_at(0), at(100));

        // Cancelling the head moves the class's due time to its successor's.
        actor.cleanup.enqueue(head_transfer);
        actor.drain_cleanup();
        assert!(matches!(
            head_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Closed)
        ));
        assert_eq!(actor.pending.next_due_at(0), at(150));
        // The head's old due time passes without a rejection.
        tokio::time::advance(Duration::from_millis(50)).await;
        actor.handle_update(Some(RecheckScope::All));
        assert!(matches!(
            later_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        tokio::time::advance(Duration::from_millis(50)).await;
        actor.handle_update(Some(RecheckScope::All));
        assert!(matches!(
            later_rx.try_recv(),
            Ok(Err(KvSchedulerError::DeadlineExceeded))
        ));
        assert_eq!(actor.pending.next_due_at(0), None);

        let (refill, _refill_rx) = make_request("refill", 64);
        let refill_metadata = metadata(&refill);
        assert!(actor.handle_enqueue(refill, None, None, None, None, None, refill_metadata, None));
        assert_eq!(actor.pending.next_due_at(0), at(250));
        // The cancelled head was never counted as a rejection.
        assert_eq!(class_outcomes(&queue, 0), (4, 1, 0));
        slots.free(&"active".to_string(), decay_now()).unwrap();
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn a_refreshing_head_expires_in_the_queue_while_the_drain_waits() {
        let profile = two_class_profile();
        let refresher = Arc::new(BlockingRefresher::new(RefreshedOverlap::default()));
        let (queue, slots) = make_queue_with_profile_and_blocking_refresher(
            1,
            16,
            64,
            profile,
            Arc::clone(&refresher),
            ADMISSION_CHANNEL_CAPACITY,
        );
        let start = Instant::now();
        // Admitting the busy request from the second queue starts the next DRR ring at the
        // first.
        let active = enqueue_to_class(&queue, "active", "second", None, None).await;
        active.await.unwrap().unwrap();
        let expiring = enqueue_to_class(
            &queue,
            "expiring",
            "first",
            Some(start + Duration::from_millis(11_100)),
            Some(vec![LocalBlockHash(41)]),
        )
        .await;
        let mut successor = enqueue_to_class(&queue, "successor", "first", None, None).await;
        let mut other = enqueue_to_class(&queue, "other", "second", None, None).await;
        tokio::time::advance(Duration::from_secs(11)).await;
        slots
            .mark_prefill_completed(&"active".to_string(), decay_now())
            .unwrap();
        slots.free(&"active".to_string(), decay_now()).unwrap();
        queue.update().await;
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        // The first class's head is the one DRR chose, and its refresh is never released.
        // The drain waits for it, so the second class does not take the freed worker.
        assert!(matches!(
            other.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));

        // Still queued, the refreshing head expires at its due time as any queued request
        // does, before the refresh timeout. Its refresh ends with it and the drain resumes
        // in class order.
        assert_eq!(
            rejected_after(expiring, start).await,
            Duration::from_millis(11_100)
        );
        queue.update().await;
        successor.try_recv().unwrap().unwrap();
        assert!(matches!(
            other.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        assert_eq!(class_outcomes(&queue, 0), (2, 1, 0));
        assert_eq!(class_outcomes(&queue, 1), (2, 0, 0));

        free_requests(&slots, &["successor"]);
        queue.update().await;
        other.try_recv().unwrap().unwrap();
        free_requests(&slots, &["other"]);
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn another_class_expires_while_a_head_refresh_stalls() {
        let profile = policy_profile(
            Some("refreshing"),
            vec![
                PolicyClassConfig {
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    ..class("refreshing", 100)
                },
                PolicyClassConfig {
                    slo_ttft_ms: NonZeroU32::new(11100),
                    controlled_delay: true,
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    ..class("budgeted", 100)
                },
            ],
        );
        let worker = WorkerWithDpRank::new(0, 0);
        let refreshed = RefreshedOverlap {
            overlap: OverlapSignals {
                tier_overlap_blocks: Default::default(),
                effective_overlap_blocks: FxHashMap::from_iter([(worker, 3.0)]),
                effective_cached_tokens: FxHashMap::from_iter([(worker, 48)]),
            },
            kv_transfer_candidates: None,
        };
        let refresher = Arc::new(BlockingRefresher::new(refreshed));
        let (queue, slots) = make_queue_with_profile_and_blocking_refresher(
            2,
            16,
            64,
            profile,
            Arc::clone(&refresher),
            ADMISSION_CHANNEL_CAPACITY,
        );
        let start = Instant::now();
        // Each request may run on one worker only, so the two classes wait on different
        // workers.
        for (id, worker_id) in [("active-0", 0), ("active-1", 1)] {
            let active = enqueue_on_worker(&queue, id, "budgeted", worker_id, None).await;
            active.await.unwrap().unwrap();
        }
        let mut candidate = enqueue_on_worker(
            &queue,
            "candidate",
            "refreshing",
            0,
            Some(vec![LocalBlockHash(42)]),
        )
        .await;
        let budgeted = enqueue_on_worker(&queue, "budgeted", "budgeted", 1, None).await;
        tokio::time::advance(Duration::from_secs(11)).await;
        // Only the candidate's worker frees.
        slots
            .mark_prefill_completed(&"active-0".to_string(), decay_now())
            .unwrap();
        slots.free(&"active-0".to_string(), decay_now()).unwrap();
        queue.update().await;
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);

        // The other class's due time passes during the stalled refresh, before the refresh
        // timeout. That class rejects its own overdue request on time, and the candidate, which
        // has no due time, is neither expired nor admitted.
        assert_eq!(
            rejected_after(budgeted, start).await,
            Duration::from_millis(11_100)
        );
        assert!(matches!(
            candidate.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        // The refresh, once released, lets the candidate go with the refreshed scores.
        refresher.release_one();
        assert_eq!(candidate.await.unwrap().unwrap().response.cached_tokens, 48);
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        assert_eq!(class_outcomes(&queue, 0), (1, 0, 0));
        assert_eq!(class_outcomes(&queue, 1), (3, 1, 0));
        free_requests(&slots, &["candidate", "active-1"]);
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn commands_during_a_refresh_are_answered_without_abandoning_it() {
        let refresher = Arc::new(BlockingRefresher::new(RefreshedOverlap::default()));
        let (queue, slots) = make_queue_with_blocking_refresher(
            3,
            16,
            64,
            Some(0.0),
            Arc::clone(&refresher),
            ADMISSION_CHANNEL_CAPACITY,
        );
        let busy = ["active-0", "active-1", "active-2"];
        for id in busy {
            let (active, active_rx) = make_request(id, 64);
            queue.enqueue(active).await;
            active_rx.await.unwrap().unwrap();
        }
        let mut receivers = Vec::new();
        for (id, hash) in [("first", 1), ("second", 2)] {
            let (request, response_rx) = make_request(id, 64);
            queue
                .enqueue_with_block_hashes(request, Some(vec![LocalBlockHash(hash)]))
                .await;
            receivers.push(response_rx);
        }
        tokio::time::advance(Duration::from_secs(11)).await;
        free_requests(&slots, &busy);
        tokio::time::timeout(Duration::from_secs(1), queue.update())
            .await
            .expect("the update reply waited for a stalled refresh");
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);

        // A lifecycle-tracked arrival is applied during the first refresh and answered at once,
        // and the refresh keeps running.
        let (arrival, arrival_rx) = make_request("arrival", 64);
        let lease = queue.new_request_lifecycle_lease(Some("arrival"));
        let lease = tokio::time::timeout(
            Duration::from_secs(1),
            queue.enqueue_with_block_hashes_and_lease(arrival, None, lease),
        )
        .await
        .expect("the arrival's reply waited for the refresh")
        .expect("the actor returns the arrival's lease");
        // The refreshing head is still queued, with the second request and the arrival.
        assert_eq!(queue.pending_count(), 3);

        // Cancelling the arrival is handled during the same refresh: its cleanup removes it from
        // the queue before the update behind it is answered.
        drop(arrival_rx);
        drop(lease);
        tokio::time::timeout(Duration::from_secs(1), queue.update())
            .await
            .expect("the update reply waited for the refresh");
        assert_eq!(queue.pending_count(), 2);
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        let mut receivers = receivers.into_iter();
        let mut first_rx = receivers.next().unwrap();
        assert!(matches!(
            first_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));

        // Released, the first refresh lets its request go, and the drain refreshes the second.
        refresher.release_one();
        first_rx.await.unwrap().unwrap();
        refresher.wait_for_calls(2).await;
        refresher.release_one();
        receivers.next().unwrap().await.unwrap().unwrap();
        queue.update().await;
        assert_eq!(queue.pending_count(), 0);
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 2);
        assert_eq!(class_outcomes(&queue, 0), (6, 0, 0));
        free_requests(&slots, &["first", "second"]);
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn a_pending_refresh_completes_under_ordinary_command_traffic() {
        let worker = WorkerWithDpRank::new(0, 0);
        let refreshed = RefreshedOverlap {
            overlap: OverlapSignals {
                tier_overlap_blocks: Default::default(),
                effective_overlap_blocks: FxHashMap::from_iter([(worker, 3.0)]),
                effective_cached_tokens: FxHashMap::from_iter([(worker, 48)]),
            },
            kv_transfer_candidates: None,
        };
        let refresher = Arc::new(BlockingRefresher::new(refreshed));
        let (queue, slots) = make_queue_with_blocking_refresher(
            1,
            16,
            64,
            Some(0.0),
            Arc::clone(&refresher),
            ADMISSION_CHANNEL_CAPACITY,
        );
        let (active, active_rx) = make_request("active", 64);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();
        let (candidate, mut candidate_rx) = make_request("candidate", 64);
        queue
            .enqueue_with_block_hashes(candidate, Some(vec![LocalBlockHash(42)]))
            .await;
        tokio::time::advance(Duration::from_secs(11)).await;
        free_requests(&slots, &["active"]);
        queue.update().await;
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);

        // While the lookup is pending, every kind of ordinary command and a capacity wake arrive
        // in each round. Each command is answered while the refresh runs; none abandons it.
        let mut arrivals = Vec::new();
        for round in 0..8 {
            let id = format!("arrival-{round}");
            let (arrival, arrival_rx) = make_request(&id, 64);
            tokio::time::timeout(Duration::from_secs(1), queue.enqueue(arrival))
                .await
                .expect("an arrival waited for the refresh");
            arrivals.push((id, arrival_rx));
            let (advisory, _advisory_rx) = make_request(&format!("advisory-{round}"), 64);
            tokio::time::timeout(
                Duration::from_secs(1),
                queue.select_without_admission(advisory),
            )
            .await
            .expect("a selection without admission waited for the refresh")
            .unwrap();
            // The default selector has no runtime policy: the read is answered as unsupported.
            assert!(
                tokio::time::timeout(Duration::from_secs(1), queue.policy_control().get())
                    .await
                    .expect("a policy read waited for the refresh")
                    .is_err()
            );
            queue.capacity_changed(Some(worker));
            tokio::time::timeout(Duration::from_secs(1), queue.update())
                .await
                .expect("an update waited for the refresh");
        }
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        assert!(matches!(
            candidate_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        // The candidate is still queued, with the eight arrivals behind it.
        assert_eq!(queue.pending_count(), 9);

        // Released, the refresh that ran through all of that traffic admits the candidate with
        // the refreshed scores rather than the queued ones.
        refresher.release_one();
        assert_eq!(
            candidate_rx.await.unwrap().unwrap().response.cached_tokens,
            48
        );
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);

        // The arrivals queued behind the candidate run in order as the worker frees.
        let mut previous = "candidate".to_string();
        for (id, arrival_rx) in arrivals {
            free_requests(&slots, &[&previous]);
            queue.update().await;
            arrival_rx.await.unwrap().unwrap();
            previous = id;
        }
        free_requests(&slots, &[&previous]);
        assert_eq!(queue.pending_count(), 0);
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        assert_eq!(class_outcomes(&queue, 0), (10, 0, 0));
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn a_refresh_timeout_runs_from_the_refresh_start_through_scheduler_traffic() {
        let worker = WorkerWithDpRank::new(0, 0);
        let refreshed = RefreshedOverlap {
            overlap: OverlapSignals {
                tier_overlap_blocks: Default::default(),
                effective_overlap_blocks: FxHashMap::from_iter([(worker, 3.0)]),
                effective_cached_tokens: FxHashMap::from_iter([(worker, 48)]),
            },
            kv_transfer_candidates: None,
        };
        // A lookup released before the timeout supplies its scores. One never released is
        // dropped at the timeout, counted from the refresh start, and the candidate keeps its
        // queued scores.
        for (release, admitted_after, cached_tokens) in [
            (true, Duration::from_millis(200), 48),
            (false, OVERLAP_REFRESH_TIMEOUT, 0),
        ] {
            let profile = two_class_profile();
            let refresher = Arc::new(BlockingRefresher::new(refreshed.clone()));
            let (queue, slots) = make_queue_with_profile_and_blocking_refresher(
                2,
                16,
                64,
                profile,
                Arc::clone(&refresher),
                ADMISSION_CHANNEL_CAPACITY,
            );
            // Each request may run on one worker only: the candidate on the worker its
            // refreshed scores name, the other class's request on the other.
            for (id, worker_id) in [("active-0", 0), ("active-1", 1)] {
                let active = enqueue_on_worker(&queue, id, "second", worker_id, None).await;
                active.await.unwrap().unwrap();
            }
            // Neither queued request has a due time, so only the timeout bounds the refresh.
            let mut candidate = enqueue_on_worker(
                &queue,
                "candidate",
                "first",
                0,
                Some(vec![LocalBlockHash(42)]),
            )
            .await;
            let mut other = enqueue_on_worker(&queue, "other", "second", 1, None).await;
            tokio::time::advance(Duration::from_secs(11)).await;
            free_requests(&slots, &["active-0"]);
            queue.update().await;
            let refresh_start = Instant::now();
            assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);

            // The other worker frees, and an update arrives every 100 ms. Each is answered
            // while the candidate waits for its refresh, and the drain waits with it: the
            // other class's request stays queued although its worker is free.
            free_requests(&slots, &["active-1"]);
            for _ in 0..2 {
                tokio::time::sleep(Duration::from_millis(100)).await;
                queue.update().await;
                for response_rx in [&mut candidate, &mut other] {
                    assert!(matches!(
                        response_rx.try_recv(),
                        Err(oneshot::error::TryRecvError::Empty)
                    ));
                }
            }
            if release {
                refresher.release_one();
            }
            // A candidate still held past the timeout fails here rather than waiting on.
            let bound = refresh_start + OVERLAP_REFRESH_TIMEOUT + Duration::from_millis(1);
            let admitted = tokio::time::timeout_at(bound, candidate)
                .await
                .expect("the candidate was not dispatched by the refresh timeout");
            assert_eq!(
                admitted.unwrap().unwrap().response.cached_tokens,
                cached_tokens
            );
            assert_eq!(Instant::now() - refresh_start, admitted_after);
            assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
            // The drain that the refresh's end resumed also dispatched the other request.
            other.try_recv().unwrap().unwrap();
            free_requests(&slots, &["candidate", "other"]);
            assert_eq!(queue.pending_count(), 0);
            slots.assert_completely_drained(decay_now());
        }
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn one_refresh_runs_at_a_time() {
        let refresher = Arc::new(BlockingRefresher::new(RefreshedOverlap::default()));
        let (queue, slots) = make_queue_with_blocking_refresher(
            4,
            16,
            64,
            Some(0.0),
            Arc::clone(&refresher),
            ADMISSION_CHANNEL_CAPACITY,
        );
        // Each worker holds one request, and one refreshable request is pinned to each: four
        // lanes of one class.
        let pin = |id: String, worker_id: u64| {
            let (mut request, response_rx) = make_request(&id, 64);
            request.pinned_worker = Some(WorkerWithDpRank::new(worker_id, 0));
            (request, response_rx)
        };
        for worker_id in 0..4 {
            let (active, active_rx) = pin(format!("active-{worker_id}"), worker_id);
            queue.enqueue(active).await;
            active_rx.await.unwrap().unwrap();
        }
        let mut pinned = Vec::new();
        for worker_id in 0..4 {
            let (request, response_rx) = pin(format!("pinned-{worker_id}"), worker_id);
            queue
                .enqueue_with_block_hashes(request, Some(vec![LocalBlockHash(worker_id)]))
                .await;
            pinned.push(response_rx);
        }
        assert_eq!(queue.pending_count(), 4);
        tokio::time::advance(Duration::from_secs(11)).await;

        // Every worker frees at once, so each of the four stale heads has room. The head
        // DRR chose starts its refresh and the drain waits: a second update starts no
        // other while that one runs.
        free_requests(&slots, &["active-0", "active-1", "active-2", "active-3"]);
        queue.update().await;
        queue.update().await;
        tokio::task::yield_now().await;
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        assert_eq!(queue.pending_count(), 4);

        // Each refresh that ends resumes the drain: its head goes and the next one starts.
        for calls in 1..=4 {
            refresher.wait_for_calls(calls).await;
            assert_eq!(refresher.calls.load(Ordering::Relaxed), calls);
            refresher.release_one();
        }
        for response_rx in pinned {
            response_rx.await.unwrap().unwrap();
        }
        free_requests(&slots, &["pinned-0", "pinned-1", "pinned-2", "pinned-3"]);
        slots.assert_completely_drained(decay_now());
    }

    /// A hand-driven actor that refreshes scores older than `after` through a refresher that
    /// answers at once, with every worker held by one request.
    fn full_actor_with_refresher(
        queue: &SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>,
        slots: &Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
        workers: usize,
        after: Duration,
    ) -> (
        SchedulerQueueActor<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>,
        Arc<CountingRefresher>,
    ) {
        let mut actor = actor_for_test(queue, slots);
        let refresher = Arc::new(CountingRefresher {
            calls: AtomicUsize::new(0),
            last_retain_kv_transfer_chain: AtomicBool::new(false),
            response: RefreshedOverlap::default(),
        });
        actor.head_refresher = Some(HeadRefresher::new(
            Arc::clone(&refresher) as Arc<dyn OverlapScoresRefresh>,
            after,
            Arc::clone(&actor.capacity_updates),
            actor.block_size,
        ));
        for worker in 0..workers {
            let (active, mut active_rx) = make_request(&format!("active-{worker}"), 64);
            assert!(enqueue_request_into_actor(
                queue, &mut actor, active, None, None
            ));
            actor.handle_update(None);
            active_rx.try_recv().unwrap().unwrap();
        }
        (actor, refresher)
    }

    /// Enqueues a refreshable request into a hand-driven actor, in its session's lane if it
    /// has a session.
    fn enqueue_refreshable(
        queue: &SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>,
        actor: &mut SchedulerQueueActor<
            NoopSequencePublisher,
            SimpleWorkerConfig,
            DefaultWorkerSelector,
        >,
        request: SchedulingRequest,
    ) {
        let mut metadata = queue
            .default_queue_metadata_with_refresh(&request, Instant::now(), None)
            .unwrap();
        metadata.lane_key = keyed_by_session(&request);
        let block_hashes = Some(vec![LocalBlockHash(42)]);
        assert!(actor.handle_enqueue(
            request,
            None,
            None,
            None,
            block_hashes,
            None,
            metadata,
            None
        ));
        actor.handle_update(None);
    }

    /// A refresh that ended gets one chance to dispatch whatever its age. With a threshold
    /// shorter than the actor's own delay, testing the age again at once would refresh the
    /// head forever on an idle worker.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn a_refresh_result_is_used_before_it_can_go_stale() {
        let (queue, slots) = make_queue(1, 16, 64, Some(0.0));
        let (mut actor, refresher) =
            full_actor_with_refresher(&queue, &slots, 1, Duration::from_nanos(1));
        let (waiting, mut waiting_rx) = make_request("waiting", 64);
        enqueue_refreshable(&queue, &mut actor, waiting);
        tokio::time::advance(Duration::from_millis(1)).await;

        // The worker frees: the head would dispatch on stale scores, so its refresh starts.
        free_requests(&slots, &["active-0"]);
        actor.handle_update(Some(RecheckScope::Capacity));
        tokio::task::yield_now().await;
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        assert_eq!(actor.pending.pending_count(), 1);

        // The result is older than the threshold by the actor's next turn, and is used.
        tokio::time::advance(Duration::from_millis(1)).await;
        actor.handle_update(None);
        waiting_rx.try_recv().unwrap().unwrap();
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        free_requests(&slots, &["waiting"]);
        slots.assert_completely_drained(decay_now());
    }

    /// A refresh carries the engine's reusable-block limit for the request's prompt, so a
    /// hybrid worker's refreshed score is capped as its first one was.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn a_refresh_carries_the_request_s_reusable_block_limit() {
        struct LimitRecorder(std::sync::Mutex<Vec<Option<usize>>>);

        #[async_trait]
        impl OverlapScoresRefresh for LimitRecorder {
            async fn refresh(
                &self,
                _block_hashes: &[LocalBlockHash],
                _retain_kv_transfer_chain: bool,
            ) -> Option<RefreshedOverlap> {
                self.0.lock().unwrap().push(None);
                Some(RefreshedOverlap::default())
            }

            async fn refresh_with_limit(
                &self,
                _block_hashes: &[LocalBlockHash],
                _retain_kv_transfer_chain: bool,
                max_reusable_blocks: Option<usize>,
            ) -> Option<RefreshedOverlap> {
                self.0.lock().unwrap().push(max_reusable_blocks);
                Some(RefreshedOverlap::default())
            }
        }

        let (queue, slots) = make_queue(1, 16, 64, Some(0.0));
        let (mut actor, _) = full_actor_with_refresher(&queue, &slots, 1, Duration::from_nanos(1));
        let recorder = Arc::new(LimitRecorder(Default::default()));
        actor.head_refresher = Some(HeadRefresher::new(
            Arc::clone(&recorder) as Arc<dyn OverlapScoresRefresh>,
            Duration::from_nanos(1),
            Arc::clone(&actor.capacity_updates),
            actor.block_size,
        ));
        let (waiting, mut waiting_rx) = make_request("waiting", 64);
        enqueue_refreshable(&queue, &mut actor, waiting);
        tokio::time::advance(Duration::from_millis(1)).await;

        free_requests(&slots, &["active-0"]);
        actor.handle_update(Some(RecheckScope::Capacity));
        tokio::task::yield_now().await;
        // 64 prompt tokens in 16-token blocks: the engine computes the last token itself, so
        // it can reuse three blocks.
        assert_eq!(*recorder.0.lock().unwrap(), [Some(3)]);

        tokio::time::advance(Duration::from_millis(1)).await;
        actor.handle_update(None);
        waiting_rx.try_recv().unwrap().unwrap();
        free_requests(&slots, &["waiting"]);
        slots.assert_completely_drained(decay_now());
    }

    /// Two stale heads in session lanes have room at once. The second is not asked while
    /// the first refreshes, and no capacity change follows: the end of the running refresh
    /// alone must resume the drain that dispatches the first and starts the second's.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn the_next_stale_head_refreshes_when_the_running_refresh_ends() {
        let (queue, slots) = make_queue(2, 16, 64, Some(0.0));
        let (mut actor, refresher) =
            full_actor_with_refresher(&queue, &slots, 2, Duration::from_secs(10));
        let mut responses = Vec::new();
        for session in ["first", "second"] {
            let (mut request, response_rx) = make_request(session, 64);
            in_session(&mut request, session);
            enqueue_refreshable(&queue, &mut actor, request);
            responses.push(response_rx);
        }
        tokio::time::advance(Duration::from_secs(11)).await;

        // Both workers free at once. The first head's refresh starts and the second waits.
        free_requests(&slots, &["active-0", "active-1"]);
        actor.handle_update(Some(RecheckScope::Capacity));
        tokio::task::yield_now().await;
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        assert_eq!(actor.pending.pending_count(), 2);

        // Each refresh that ends dispatches its head and starts the next head's refresh.
        for response_rx in &mut responses {
            actor.handle_update(None);
            response_rx.try_recv().unwrap().unwrap();
            tokio::task::yield_now().await;
            assert_eq!(refresher.calls.load(Ordering::Relaxed), 2);
        }
        assert_eq!(actor.pending.pending_count(), 0);
        free_requests(&slots, &["first", "second"]);
        slots.assert_completely_drained(decay_now());
    }

    /// Nothing leaves the queue while a refresh runs, as when the actor awaited it: a request
    /// that arrives meanwhile and outranks the refreshing head waits, although its worker is
    /// free.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn an_arrival_that_outranks_a_refreshing_head_waits_for_the_refresh() {
        let refresher = Arc::new(BlockingRefresher::new(RefreshedOverlap::default()));
        let (queue, slots) = make_queue_with_blocking_refresher(
            2,
            16,
            64,
            Some(0.0),
            Arc::clone(&refresher),
            ADMISSION_CHANNEL_CAPACITY,
        );
        let pin = |id: &str, worker_id: u64| {
            let (mut request, response_rx) = make_request(id, 64);
            request.pinned_worker = Some(WorkerWithDpRank::new(worker_id, 0));
            (request, response_rx)
        };
        for worker_id in 0..2 {
            let (active, active_rx) = pin(&format!("active-{worker_id}"), worker_id);
            queue.enqueue(active).await;
            active_rx.await.unwrap().unwrap();
        }
        let (refreshing, refreshing_rx) = pin("refreshing", 0);
        queue
            .enqueue_with_block_hashes(refreshing, Some(vec![LocalBlockHash(42)]))
            .await;
        tokio::time::advance(Duration::from_secs(11)).await;
        free_requests(&slots, &["active-0", "active-1"]);
        queue.update().await;
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);

        let (mut urgent, mut urgent_rx) = pin("urgent", 1);
        urgent.caller_hints.priority_jump = 3600.0;
        queue.enqueue(urgent).await;
        queue.update().await;
        assert!(matches!(
            urgent_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));

        refresher.release_one();
        urgent_rx.await.unwrap().unwrap();
        refreshing_rx.await.unwrap().unwrap();
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        free_requests(&slots, &["refreshing", "urgent"]);
        slots.assert_completely_drained(decay_now());
    }

    /// Class credit decides which stale head refreshes, so weighted classes keep their shares
    /// while every head has waited past the threshold. One worker frees at a time, and each
    /// request costs many quanta, so only the credit tells the classes apart.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn weighted_classes_keep_their_shares_while_heads_refresh() {
        let queueing = BusyThresholds::default().with_prefill_busy_threshold_frac(Some(0.0));
        let profile = policy_profile(
            Some("heavy"),
            vec![
                PolicyClassConfig {
                    busy_thresholds: queueing,
                    ..class("heavy", 3)
                },
                PolicyClassConfig {
                    busy_thresholds: queueing,
                    ..class("light", 1)
                },
            ],
        );
        let (queue, slots) = make_queue_with_profile(1, 16, 64, profile);
        let (mut actor, _refresher) =
            full_actor_with_refresher(&queue, &slots, 1, Duration::from_secs(10));
        let mut waiting = Vec::new();
        for index in 0..8 {
            for policy_class in ["heavy", "light"] {
                let id = format!("{policy_class}-{index}");
                let (mut request, response_rx) = make_request(&id, 64);
                request.policy_class = Some(policy_class.to_string());
                enqueue_refreshable(&queue, &mut actor, request);
                waiting.push((policy_class, id, response_rx));
            }
        }
        tokio::time::advance(Duration::from_secs(11)).await;

        let mut running = "active-0".to_string();
        let mut order = Vec::new();
        while order.len() < 8 {
            free_requests(&slots, &[&running]);
            actor.handle_update(Some(RecheckScope::Capacity));
            let mut turns = 0;
            let dispatched = loop {
                let answered = waiting
                    .iter_mut()
                    .position(|(_, _, response_rx)| response_rx.try_recv().is_ok());
                if let Some(answered) = answered {
                    break waiting.remove(answered);
                }
                turns += 1;
                assert!(turns < 16, "no request dispatched after {order:?}");
                tokio::task::yield_now().await;
                actor.handle_update(None);
            };
            order.push(dispatched.0);
            running = dispatched.1;
        }
        let heavy = order.iter().filter(|class| **class == "heavy").count();
        assert_eq!(heavy, 6, "3:1 credit gives six of eight: {order:?}");
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn capacity_wake_during_a_refresh_is_consumed_once_without_abandoning_it() {
        let refresher = Arc::new(BlockingRefresher::new(RefreshedOverlap::default()));
        let (queue, slots) = make_queue_with_blocking_refresher(
            1,
            16,
            64,
            Some(0.0),
            Arc::clone(&refresher),
            ADMISSION_CHANNEL_CAPACITY,
        );
        let (active, active_rx) = make_request("active", 64);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();
        let (queued, mut queued_rx) = make_request("queued", 64);
        queue
            .enqueue_with_block_hashes(queued, Some(vec![LocalBlockHash(42)]))
            .await;
        tokio::time::advance(Duration::from_secs(11)).await;
        free_requests(&slots, &["active"]);
        queue.update().await;
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);

        // The wake is handled during the refresh, ahead of the update behind it, and consumes its
        // hint: none is left for a second wake. The refresh keeps running.
        let worker = WorkerWithDpRank::new(0, 0);
        queue.capacity_changed(Some(worker));
        queue.update().await;
        let mut workers = FxHashSet::default();
        assert_eq!(
            queue
                .capacity_updates
                .as_ref()
                .unwrap()
                .drain_into(&mut workers),
            Drained::default()
        );
        assert!(workers.is_empty());
        assert!(matches!(
            queued_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));

        refresher.release_one();
        queued_rx.await.unwrap().unwrap();
        queue.update().await;
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        free_requests(&slots, &["queued"]);
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn a_closed_response_is_dropped_unbooked_once_its_refresh_ends() {
        let refresher = Arc::new(BlockingRefresher::new(RefreshedOverlap::default()));
        let (queue, slots) = make_queue_with_blocking_refresher(
            1,
            16,
            64,
            Some(0.0),
            Arc::clone(&refresher),
            ADMISSION_CHANNEL_CAPACITY,
        );
        let (active, active_rx) = make_request("active", 64);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();
        let (abandoned, abandoned_rx) = make_request("abandoned", 64);
        queue
            .enqueue_with_block_hashes(abandoned, Some(vec![LocalBlockHash(42)]))
            .await;
        let (next, next_rx) = make_request("next", 64);
        queue.enqueue(next).await;
        tokio::time::advance(Duration::from_secs(11)).await;
        free_requests(&slots, &["active"]);
        queue.update().await;
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);

        // The refresh is never released. At its timeout the head leaves the queue, where
        // its closed response is found before booking: `next` gets the worker.
        drop(abandoned_rx);
        next_rx.await.unwrap().unwrap();
        assert_eq!(queue.pending_count(), 0);
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        free_requests(&slots, &["next"]);
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn a_released_lifecycle_removes_a_refreshing_request_unbooked_and_uncounted() {
        let refresher = Arc::new(BlockingRefresher::new(RefreshedOverlap::default()));
        let (queue, slots) = make_queue_with_blocking_refresher(
            1,
            16,
            64,
            Some(0.0),
            Arc::clone(&refresher),
            ADMISSION_CHANNEL_CAPACITY,
        );
        let (active, active_rx) = make_request("active", 64);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();
        let (candidate, candidate_rx) = make_request("candidate", 64);
        let lease = queue.new_request_lifecycle_lease(Some("candidate"));
        let lease = queue
            .enqueue_with_block_hashes_and_lease(candidate, Some(vec![LocalBlockHash(42)]), lease)
            .await
            .expect("the actor returns the candidate's lease");
        let (next, next_rx) = make_request("next", 64);
        queue.enqueue(next).await;
        tokio::time::advance(Duration::from_secs(11)).await;
        free_requests(&slots, &["active"]);
        queue.update().await;
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);

        // The caller releases the candidate's lifecycle but keeps its receiver open. The cleanup
        // removes the candidate from the queue while its refresh runs: a booking made later
        // would have no owner. The candidate leaves unanswered and uncounted, and the free
        // worker goes to `next`.
        // `next` goes at once: the refresh ends with its request, not at its timeout.
        let released_at = Instant::now();
        drop(lease);
        next_rx.await.unwrap().unwrap();
        assert_eq!(Instant::now(), released_at);
        assert!(candidate_rx.await.is_err());
        assert_eq!(queue.pending_count(), 0);
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        assert_eq!(class_outcomes(&queue, 0), (3, 0, 0));
        free_requests(&slots, &["next"]);
        slots.assert_completely_drained(decay_now());
    }

    /// Dropping the queue during a refresh answers the refreshing request with the shutdown
    /// error at once, not at the refresh's timeout.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn a_queue_dropped_during_a_refresh_answers_its_request_with_shutdown() {
        let refresher = Arc::new(BlockingRefresher::new(RefreshedOverlap::default()));
        let (queue, slots) = make_queue_with_blocking_refresher(
            1,
            16,
            64,
            Some(0.0),
            Arc::clone(&refresher),
            ADMISSION_CHANNEL_CAPACITY,
        );
        let (active, active_rx) = make_request("active", 64);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();
        let (refreshing, refreshing_rx) = make_request("refreshing", 64);
        queue
            .enqueue_with_block_hashes(refreshing, Some(vec![LocalBlockHash(42)]))
            .await;
        tokio::time::advance(Duration::from_secs(11)).await;
        free_requests(&slots, &["active"]);
        queue.update().await;
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);

        let dropped_at = Instant::now();
        drop(queue);
        assert!(matches!(
            refreshing_rx.await.unwrap(),
            Err(KvSchedulerError::SubscriberShutdown)
        ));
        assert_eq!(Instant::now(), dropped_at);
    }

    /// A lease cleanup during a refresh asks for no recheck, though the refreshing head has
    /// room: the drain waits for the refresh, and the pass that follows it asks the heads.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn a_cleanup_during_a_refresh_asks_for_no_recheck() {
        let (queue, slots) = make_queue(2, 16, 64, Some(0.0));
        let (mut actor, _) = full_actor_with_refresher(&queue, &slots, 2, Duration::from_secs(10));
        let (mut first, mut first_rx) = make_request("first", 64);
        in_session(&mut first, "first");
        enqueue_refreshable(&queue, &mut actor, first);
        let cancelled_transfer = Arc::new(AdmissionLifecycleTransfer::new("cancelled".to_string()));
        let (mut cancelled, _cancelled_rx) = make_request("cancelled", 64);
        in_session(&mut cancelled, "cancelled");
        let mut metadata = queue
            .default_queue_metadata_with_refresh(&cancelled, Instant::now(), None)
            .unwrap();
        metadata.lane_key = keyed_by_session(&cancelled);
        assert!(actor.handle_enqueue(
            cancelled,
            None,
            None,
            Some(Arc::clone(&cancelled_transfer)),
            None,
            None,
            metadata,
            None,
        ));
        tokio::time::advance(Duration::from_secs(11)).await;
        free_requests(&slots, &["active-0", "active-1"]);
        actor.handle_update(Some(RecheckScope::Capacity));
        assert_eq!(actor.pending.pending_count(), 2);

        actor.cleanup.enqueue(cancelled_transfer);
        assert!(!actor.drain_cleanup());
        assert_eq!(actor.pending.pending_count(), 1);

        tokio::task::yield_now().await;
        actor.handle_update(None);
        first_rx.try_recv().unwrap().unwrap();
        free_requests(&slots, &["first"]);
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(start_paused = true)]
    async fn expiry_precedes_queue_limits_and_each_rejection_counts_once() {
        let profile = policy_profile(
            None,
            vec![PolicyClassConfig {
                slo_ttft_ms: NonZeroU32::new(100),
                controlled_delay: true,
                busy_thresholds: BusyThresholds::default()
                    .with_prefill_busy_threshold_frac(Some(0.0)),
                request_queue_limit_per_worker: Some(1),
                ..class("capped", 1)
            }],
        );
        let (queue, slots) = make_queue_with_profile(1, 16, 64, profile);
        let mut actor = actor_for_test(&queue, &slots);
        let start = Instant::now();
        let (_, mut active_rx) = enqueue_into_actor(&queue, &mut actor, "active", None);
        actor.handle_update(Some(RecheckScope::All));
        active_rx.try_recv().unwrap().unwrap();
        let (queued, _expires_rx) = enqueue_into_actor(&queue, &mut actor, "expires", None);
        assert!(queued);

        tokio::time::advance(Duration::from_millis(10)).await;
        let (queued, mut limited_rx) = enqueue_into_actor(&queue, &mut actor, "limited", None);
        assert!(!queued);
        let Ok(Err(KvSchedulerError::QueueRejected(rejection))) = limited_rx.try_recv() else {
            panic!("a full class queue rejects with its limit");
        };
        assert_eq!(
            rejection.limit_kind,
            dynamo_admission::QueueLimitKind::Requests
        );
        // An expired arrival is a deadline rejection even though the queue is full.
        let (queued, mut expired_rx) =
            enqueue_into_actor(&queue, &mut actor, "expired", Some(start));
        assert!(!queued);
        assert!(matches!(
            expired_rx.try_recv(),
            Ok(Err(KvSchedulerError::DeadlineExceeded))
        ));

        // At 100 ms the queued request expires before the arrival's limit check, so the
        // arrival takes its place instead of being rejected for it.
        tokio::time::advance(Duration::from_millis(90)).await;
        let (queued, _accepted_rx) = enqueue_into_actor(&queue, &mut actor, "accepted", None);
        assert!(queued);
        assert_eq!(actor.pending.pending_count(), 1);
        assert_eq!(class_outcomes(&queue, 0), (5, 2, 1));
        slots.free(&"active".to_string(), decay_now()).unwrap();
    }

    #[tokio::test]
    async fn every_queue_limit_kind_counts_as_queue_size_exceeded() {
        let profile = policy_profile(
            Some("requests"),
            vec![
                PolicyClassConfig {
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    request_queue_limit_per_worker: Some(1),
                    ..class("requests", 1)
                },
                PolicyClassConfig {
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    raw_isl_token_queue_limit_per_worker: Some(1),
                    ..class("raw_tokens", 1)
                },
                PolicyClassConfig {
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    cached_token_queue_limit_per_worker: Some(1),
                    ..class("cached_tokens", 1)
                },
            ],
        );
        let (queue, slots) = make_queue_with_profile(1, 16, 64, profile);
        let worker = WorkerWithDpRank::new(0, 0);
        let (active, active_rx) = make_request("active", 64);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();
        for (class_index, class, limit_kind) in [
            (0, "requests", dynamo_admission::QueueLimitKind::Requests),
            (
                1,
                "raw_tokens",
                dynamo_admission::QueueLimitKind::RawIslTokens,
            ),
            (
                2,
                "cached_tokens",
                dynamo_admission::QueueLimitKind::CachedTokens,
            ),
        ] {
            let mut receivers = Vec::new();
            for attempt in ["queued", "rejected"] {
                let (mut request, response_rx) = make_request(&format!("{class}-{attempt}"), 64);
                request.policy_class = Some(class.to_string());
                request.overlap.effective_cached_tokens.insert(worker, 32);
                queue.enqueue(request).await;
                receivers.push(response_rx);
            }
            let Ok(Err(KvSchedulerError::QueueRejected(rejection))) = receivers[1].try_recv()
            else {
                panic!("{class} rejects its second queued request");
            };
            assert_eq!(rejection.limit_kind, limit_kind);
            // The busy request also passed through the first class.
            let received = if class_index == 0 { 3 } else { 2 };
            assert_eq!(
                class_outcomes(&queue, class_index),
                (received, 0, 1),
                "{class}"
            );
        }
        slots.free(&"active".to_string(), decay_now()).unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn deadline_rejections_count_against_the_final_class() {
        let profile = policy_profile(
            Some("standard"),
            vec![
                PolicyClassConfig {
                    slo_ttft_ms: NonZeroU32::new(300),
                    controlled_delay: true,
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    ..class("standard", 1)
                },
                PolicyClassConfig {
                    slo_ttft_ms: NonZeroU32::new(50),
                    controlled_delay: true,
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    ..class("latency", 1)
                },
            ],
        );
        let (queue, slots) = make_queue_with_profile(1, 16, 64, profile);
        let start = Instant::now();
        let active = enqueue_to_class(&queue, "active", "standard", None, None).await;
        active.await.unwrap().unwrap();

        // The request asks for the default class, and the classifier moves it to latency.
        let (mut overridden, overridden_rx) = make_request("overridden", 64);
        overridden.policy_class = Some("standard".to_string());
        let mut classified = queue
            .build_classify_request(&overridden, start, WorkerInputs::NONE)
            .0;
        classified.set_policy_class("latency");
        queue
            .enqueue_admitted_with_block_hashes_and_lease(
                overridden,
                None,
                None,
                None,
                Some(classified),
                start,
            )
            .await;
        // An omitted class uses the default class. A name that matches no class is refused
        // before the queue, so no class counts it.
        let (omitted, omitted_rx) = make_request("omitted", 64);
        queue.enqueue(omitted).await;
        let unknown = enqueue_to_class(&queue, "unknown", "missing", None, None).await;
        assert!(matches!(
            unknown.await.unwrap(),
            Err(KvSchedulerError::UnknownPolicyClass(name)) if name == "missing"
        ));

        assert_eq!(
            rejected_after(overridden_rx, start).await,
            Duration::from_millis(50)
        );
        assert_eq!(
            rejected_after(omitted_rx, start).await,
            Duration::from_millis(300)
        );
        assert_eq!(class_outcomes(&queue, 0), (2, 1, 0));
        assert_eq!(class_outcomes(&queue, 1), (1, 1, 0));
        free_requests(&slots, &["active"]);
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(start_paused = true)]
    async fn controlled_delay_applies_per_class_within_one_profile() {
        let profile = policy_profile(
            Some("omitted"),
            vec![
                PolicyClassConfig {
                    slo_ttft_ms: NonZeroU32::new(100),
                    controlled_delay: true,
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    ..class("enabled", 1)
                },
                PolicyClassConfig {
                    slo_ttft_ms: NonZeroU32::new(100),
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    ..class("omitted", 1)
                },
                PolicyClassConfig {
                    slo_ttft_ms: NonZeroU32::new(100),
                    controlled_delay: false,
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    ..class("disabled", 1)
                },
            ],
        );
        let (queue, slots) = make_queue_with_profile(1, 16, 64, profile);
        let mut actor = actor_for_test(&queue, &slots);
        let start = Instant::now();
        let at = |millis| Some(start + Duration::from_millis(millis));
        let request = |id: &str, class: &str| {
            let (mut request, response_rx) = make_request(id, 64);
            request.policy_class = Some(class.to_string());
            (request, response_rx)
        };
        let (_, mut active_rx) = enqueue_into_actor(&queue, &mut actor, "active", None);
        actor.handle_update(Some(RecheckScope::All));
        active_rx.try_recv().unwrap().unwrap();

        // Each class queues a head with only a class due time. A later explicit deadline
        // waits behind the disabled class's head, and the omitted class holds one whose
        // caller leaves first.
        let mut heads = Vec::new();
        for class in ["enabled", "omitted", "disabled"] {
            let (head, head_rx) = request(&format!("{class}-head"), class);
            assert!(enqueue_request_into_actor(
                &queue, &mut actor, head, None, None
            ));
            heads.push(head_rx);
        }
        let (hidden, mut hidden_rx) = request("hidden", "disabled");
        assert!(enqueue_request_into_actor(
            &queue,
            &mut actor,
            hidden,
            None,
            at(200)
        ));
        let leaving_transfer = Arc::new(AdmissionLifecycleTransfer::new("leaving".to_string()));
        let (leaving, mut leaving_rx) = request("leaving", "omitted");
        assert!(enqueue_request_into_actor(
            &queue,
            &mut actor,
            leaving,
            Some(Arc::clone(&leaving_transfer)),
            at(150)
        ));
        // A class reports a due time only when it enforces one.
        assert_eq!(actor.due_times(), [at(100), at(150), at(200)]);

        actor.cleanup.enqueue(leaving_transfer);
        actor.drain_cleanup();
        assert!(matches!(
            leaving_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Closed)
        ));
        assert_eq!(actor.due_times(), [at(100), None, at(200)]);

        // At the class budget, only the opted-in class rejects its waiting head.
        tokio::time::advance(Duration::from_millis(100)).await;
        actor.handle_update(Some(RecheckScope::All));
        assert!(matches!(
            heads[0].try_recv(),
            Ok(Err(KvSchedulerError::DeadlineExceeded))
        ));
        for head in &mut heads[1..] {
            assert!(matches!(
                head.try_recv(),
                Err(oneshot::error::TryRecvError::Empty)
            ));
        }
        // The explicit deadline still expires behind the disabled class's ordering-only head.
        tokio::time::advance(Duration::from_millis(100)).await;
        actor.handle_update(Some(RecheckScope::All));
        assert!(matches!(
            hidden_rx.try_recv(),
            Ok(Err(KvSchedulerError::DeadlineExceeded))
        ));
        assert_eq!(actor.due_times(), [None, None, None]);
        assert_eq!(actor.pending.pending_count(), 2);
        // Each class counts its own rejections, and none for the caller that left.
        assert_eq!(class_outcomes(&queue, 0), (1, 1, 0));
        assert_eq!(class_outcomes(&queue, 1), (3, 0, 0));
        assert_eq!(class_outcomes(&queue, 2), (2, 1, 0));

        // Freed capacity admits both heads whose class budgets only ordered them.
        free_requests(&slots, &["active"]);
        for _ in 0..2 {
            actor.handle_update(Some(RecheckScope::All));
            let admitted = match heads[1].try_recv() {
                Ok(response) => {
                    response.unwrap();
                    "omitted-head"
                }
                Err(_) => {
                    heads[2].try_recv().unwrap().unwrap();
                    "disabled-head"
                }
            };
            free_requests(&slots, &[admitted]);
        }
        assert_eq!(actor.pending.pending_count(), 0);
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(start_paused = true)]
    async fn the_final_class_decides_controlled_delay() {
        let profile = policy_profile(
            Some("ordered"),
            vec![
                PolicyClassConfig {
                    slo_ttft_ms: NonZeroU32::new(100),
                    controlled_delay: true,
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    ..class("enforced", 1)
                },
                PolicyClassConfig {
                    slo_ttft_ms: NonZeroU32::new(100),
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    ..class("ordered", 1)
                },
            ],
        );
        let (queue, slots) = make_queue_with_profile(1, 16, 64, profile);
        let start = Instant::now();
        let active = enqueue_to_class(&queue, "active", "ordered", None, None).await;
        active.await.unwrap().unwrap();

        // The classifier moves each request to the other class.
        let mut moved = Vec::new();
        for (id, requested, selected) in [
            ("to-enforced", "ordered", "enforced"),
            ("to-ordered", "enforced", "ordered"),
        ] {
            let (mut request, response_rx) = make_request(id, 64);
            request.policy_class = Some(requested.to_string());
            let mut classified = queue
                .build_classify_request(&request, start, WorkerInputs::NONE)
                .0;
            classified.set_policy_class(selected);
            queue
                .enqueue_admitted_with_block_hashes_and_lease(
                    request,
                    None,
                    None,
                    None,
                    Some(classified),
                    start,
                )
                .await;
            moved.push(response_rx);
        }
        let mut to_ordered = moved.pop().unwrap();
        let to_enforced = moved.pop().unwrap();
        assert_eq!(
            rejected_after(to_enforced, start).await,
            Duration::from_millis(100)
        );
        // Long past its budget, the request moved to the ordering-only class still waits.
        tokio::time::advance(Duration::from_secs(1)).await;
        assert!(matches!(
            to_ordered.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        assert_eq!(class_outcomes(&queue, 0), (1, 1, 0));
        assert_eq!(class_outcomes(&queue, 1), (2, 0, 0));

        free_requests(&slots, &["active"]);
        queue.update().await;
        to_ordered.await.unwrap().unwrap();
        free_requests(&slots, &["to-ordered"]);
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(start_paused = true)]
    async fn class_entries_due_during_the_limit_sweep_leave_before_its_limit_rejects() {
        // "index": the held entry's explicit deadline, found through the class's deadline index.
        // "head": the class enables controlled delay, and the held entry's class budget is found
        // at the class head.
        for (mode, head_budget) in [("index", false), ("head", true)] {
            let profile = policy_profile(
                Some("limited"),
                vec![
                    PolicyClassConfig {
                        slo_ttft_ms: head_budget.then(|| NonZeroU32::new(100).unwrap()),
                        controlled_delay: head_budget,
                        busy_thresholds: BusyThresholds::default()
                            .with_prefill_busy_threshold_frac(Some(0.0)),
                        request_queue_limit_per_worker: Some(1),
                        ..class("limited", 1)
                    },
                    PolicyClassConfig {
                        busy_thresholds: BusyThresholds::default()
                            .with_prefill_busy_threshold_frac(Some(0.0)),
                        ..class("other", 1)
                    },
                ],
            );
            for (case, arrival_due_ms, caller_left) in [
                ("takes-the-freed-slot", 199, false),
                ("own-deadline-first", 100, false),
                ("caller-left", 199, true),
            ] {
                let (queue, slots) = make_queue_with_profile(1, 16, 64, profile.clone());
                let mut actor = actor_for_test(&queue, &slots);
                let start = Instant::now();
                let at = |millis| Some(start + Duration::from_millis(millis));
                let request = |id: &str, class: &str| {
                    let (mut request, response_rx) = make_request(id, 64);
                    request.policy_class = Some(class.to_string());
                    (request, response_rx)
                };
                let (_, mut active_rx) = enqueue_into_actor(&queue, &mut actor, "active", None);
                actor.handle_update(Some(RecheckScope::All));
                active_rx.try_recv().unwrap().unwrap();

                // The limited class is full with an entry due at 100 ms. The other class's entry is
                // due at 99 ms, and rejecting it takes 2 ms.
                let held_deadline = if head_budget { None } else { at(100) };
                let (held, mut held_rx) = request("held", "limited");
                assert!(enqueue_request_into_actor(
                    &queue,
                    &mut actor,
                    held,
                    None,
                    held_deadline
                ));
                let (overdue, mut overdue_rx) = request("overdue", "other");
                assert!(enqueue_request_into_actor(
                    &queue,
                    &mut actor,
                    overdue,
                    None,
                    at(99)
                ));
                advance_clock_on_response(&mut overdue_rx, Duration::from_millis(2));
                tokio::time::advance(Duration::from_millis(99)).await;

                let (arrival, arrival_rx) = request("arrival", "limited");
                let mut arrival_rx = (!caller_left).then_some(arrival_rx);
                let queued = enqueue_request_into_actor(
                    &queue,
                    &mut actor,
                    arrival,
                    None,
                    at(arrival_due_ms),
                );
                // The sweep at 99 ms rejected the other class's entry and crossed the held entry's
                // due time.
                assert_eq!(
                    Instant::now(),
                    start + Duration::from_millis(101),
                    "{mode} {case}"
                );
                assert!(
                    matches!(
                        overdue_rx.try_recv(),
                        Ok(Err(KvSchedulerError::DeadlineExceeded))
                    ),
                    "{mode} {case}"
                );
                assert_eq!(class_outcomes(&queue, 1), (1, 1, 0), "{mode} {case}");
                match case {
                    "takes-the-freed-slot" => {
                        // The held entry leaves first, and the arrival takes its slot.
                        assert!(queued);
                        assert!(matches!(
                            held_rx.try_recv(),
                            Ok(Err(KvSchedulerError::DeadlineExceeded))
                        ));
                        assert!(matches!(
                            arrival_rx.as_mut().unwrap().try_recv(),
                            Err(oneshot::error::TryRecvError::Empty)
                        ));
                        assert_eq!(actor.due_times(), [at(199), None]);
                        assert_eq!(class_outcomes(&queue, 0), (3, 1, 0));
                    }
                    "own-deadline-first" => {
                        // The arrival's own due time passed too: a deadline rejection, before any
                        // class cleanup.
                        assert!(!queued);
                        assert!(matches!(
                            arrival_rx.as_mut().unwrap().try_recv(),
                            Ok(Err(KvSchedulerError::DeadlineExceeded))
                        ));
                        assert!(matches!(
                            held_rx.try_recv(),
                            Err(oneshot::error::TryRecvError::Empty)
                        ));
                        assert_eq!(class_outcomes(&queue, 0), (3, 1, 0));
                    }
                    _ => {
                        // A caller that left is dropped uncounted, without class cleanup.
                        assert!(!queued);
                        assert!(matches!(
                            held_rx.try_recv(),
                            Err(oneshot::error::TryRecvError::Empty)
                        ));
                        assert_eq!(class_outcomes(&queue, 0), (3, 0, 0));
                    }
                }
                if case != "takes-the-freed-slot" {
                    // Its due time still rejects the held entry.
                    assert_eq!(actor.due_times(), [at(100), None]);
                    actor.handle_update(Some(RecheckScope::All));
                    assert!(matches!(
                        held_rx.try_recv(),
                        Ok(Err(KvSchedulerError::DeadlineExceeded))
                    ));
                    assert_eq!(actor.due_times(), [None, None]);
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn limit_cleanup_repeats_while_class_entries_become_due() {
        // A token limit: removing the small held entry alone leaves the class over it.
        let profile = policy_profile(
            Some("limited"),
            vec![
                PolicyClassConfig {
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    raw_isl_token_queue_limit_per_worker: Some(100),
                    ..class("limited", 1)
                },
                PolicyClassConfig {
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    ..class("other", 1)
                },
            ],
        );
        for (large_due_ms, arrival_queued) in [(102, true), (500, false)] {
            let (queue, slots) = make_queue_with_profile(1, 16, 64, profile.clone());
            let mut actor = actor_for_test(&queue, &slots);
            let start = Instant::now();
            let at = |millis| Some(start + Duration::from_millis(millis));
            let request = |id: &str, class: &str, isl_tokens| {
                let (mut request, response_rx) = make_request(id, isl_tokens);
                request.policy_class = Some(class.to_string());
                (request, response_rx)
            };
            let (_, mut active_rx) = enqueue_into_actor(&queue, &mut actor, "active", None);
            actor.handle_update(Some(RecheckScope::All));
            active_rx.try_recv().unwrap().unwrap();

            // 16 + 112 tokens fill the 100-token limit. Rejecting the other class's entry at
            // 99 ms takes 2 ms; rejecting the small entry, due at 100 ms, takes 2 more.
            let (small, mut small_rx) = request("small", "limited", 16);
            assert!(enqueue_request_into_actor(
                &queue,
                &mut actor,
                small,
                None,
                at(100)
            ));
            let (large, mut large_rx) = request("large", "limited", 112);
            assert!(enqueue_request_into_actor(
                &queue,
                &mut actor,
                large,
                None,
                at(large_due_ms)
            ));
            let (overdue, mut overdue_rx) = request("overdue", "other", 16);
            assert!(enqueue_request_into_actor(
                &queue,
                &mut actor,
                overdue,
                None,
                at(99)
            ));
            advance_clock_on_response(&mut overdue_rx, Duration::from_millis(2));
            advance_clock_on_response(&mut small_rx, Duration::from_millis(2));
            tokio::time::advance(Duration::from_millis(99)).await;

            let (arrival, mut arrival_rx) = request("arrival", "limited", 64);
            // Ready work changed either way: the arrival entered the queue, or the cleanup left
            // the large entry at the class head.
            assert!(enqueue_request_into_actor(
                &queue,
                &mut actor,
                arrival,
                None,
                at(1000)
            ));
            assert_eq!(Instant::now(), start + Duration::from_millis(103));
            assert!(matches!(
                small_rx.try_recv(),
                Ok(Err(KvSchedulerError::DeadlineExceeded))
            ));
            if arrival_queued {
                // The large entry became due during the first cleanup; the next pass removed it.
                assert!(matches!(
                    large_rx.try_recv(),
                    Ok(Err(KvSchedulerError::DeadlineExceeded))
                ));
                assert!(matches!(
                    arrival_rx.try_recv(),
                    Err(oneshot::error::TryRecvError::Empty)
                ));
                assert_eq!(actor.due_times(), [at(1000), None]);
                assert_eq!(class_outcomes(&queue, 0), (4, 2, 0));
            } else {
                // Nothing else of the class was due when the limit judged again: it stands.
                assert!(matches!(
                    large_rx.try_recv(),
                    Err(oneshot::error::TryRecvError::Empty)
                ));
                assert!(matches!(
                    arrival_rx.try_recv(),
                    Ok(Err(KvSchedulerError::QueueRejected(_)))
                ));
                assert_eq!(actor.due_times(), [at(500), None]);
                assert_eq!(class_outcomes(&queue, 0), (4, 1, 1));
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_refused_arrival_drains_the_head_its_expiry_exposed() {
        // Class `a` has no class budget or controlled delay; its two workers give it a 64-token
        // limit, which the 64-token successor alone fills once the head leaves.
        let profile = policy_profile(
            Some("a"),
            vec![
                PolicyClassConfig {
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    raw_isl_token_queue_limit_per_worker: Some(32),
                    ..class("a", 1)
                },
                PolicyClassConfig {
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    ..class("b", 1)
                },
            ],
        );
        // Each arrival is refused after expiry removed the blocked head of its class:
        // "sweep": the expiry sweep at 100 ms removes the head, and the limit still refuses.
        // "retry": the head is due at 101 ms. The sweep only empties class `b`, and rejecting its
        // entry takes 2 ms, so the limit's cleanup removes the head; the limit still refuses.
        // "arrival-expired": rejecting the head takes 2 ms, past the arrival's own deadline.
        // "arrival-cancelled": the arrival's caller has left.
        for case in ["sweep", "retry", "arrival-expired", "arrival-cancelled"] {
            let head_rejection = if case == "arrival-expired" {
                Duration::from_millis(2)
            } else {
                Duration::ZERO
            };
            let BlockedSharedHead {
                queue,
                slots,
                mut actor,
                start,
                mut head_rx,
                mut successor_rx,
                overdue_rx,
            } = blocked_shared_head(
                profile.clone(),
                if case == "retry" { 101 } else { 100 },
                head_rejection,
                64,
                case == "retry",
            )
            .await;
            let at = |millis| Some(start + Duration::from_millis(millis));
            let (arrival, arrival_rx) = make_request("arrival", 16);
            let mut arrival_rx = (case != "arrival-cancelled").then_some(arrival_rx);
            let arrival_due = if case == "arrival-expired" {
                at(101)
            } else {
                None
            };
            let ready = enqueue_request_into_actor(&queue, &mut actor, arrival, None, arrival_due);
            let clock_ms = if matches!(case, "retry" | "arrival-expired") {
                102
            } else {
                100
            };
            assert_eq!(Instant::now(), start + Duration::from_millis(clock_ms));
            assert!(
                matches!(
                    head_rx.try_recv(),
                    Ok(Err(KvSchedulerError::DeadlineExceeded))
                ),
                "{case}"
            );
            if let Some(arrival_rx) = arrival_rx.as_mut() {
                let response = arrival_rx.try_recv().unwrap();
                if case == "arrival-expired" {
                    assert!(matches!(response, Err(KvSchedulerError::DeadlineExceeded)));
                } else {
                    assert!(matches!(response, Err(KvSchedulerError::QueueRejected(_))));
                }
            }
            // Refused, the arrival still reports the ready work its expiry exposed. The drain the
            // actor loop runs for that report, with no capacity event or update, admits the
            // successor.
            assert!(ready, "{case}");
            actor.handle_update(None);
            assert_eq!(
                successor_rx
                    .try_recv()
                    .unwrap()
                    .unwrap()
                    .response
                    .best_worker,
                WorkerWithDpRank::new(1, 0),
                "{case}"
            );
            assert_eq!(actor.pending.pending_count(), 0);
            assert_eq!(actor.due_times(), [None, None], "{case}");
            let outcomes = match case {
                "arrival-expired" => (4, 2, 0),
                "arrival-cancelled" => (4, 1, 0),
                _ => (4, 1, 1),
            };
            assert_eq!(class_outcomes(&queue, 0), outcomes, "{case}");
            if let Some(mut overdue_rx) = overdue_rx {
                assert!(matches!(
                    overdue_rx.try_recv(),
                    Ok(Err(KvSchedulerError::DeadlineExceeded))
                ));
                assert_eq!(class_outcomes(&queue, 1), (1, 1, 0));
            }
            free_requests(&slots, &["active", "successor"]);
            slots.assert_completely_drained(decay_now());
        }
    }

    /// An arrival whose enqueue expires the root of a blocked session lane drains that lane's
    /// next head, though no capacity change was recorded and the expiry left the class no
    /// due time. Otherwise the successor would wait for a capacity change or for a full recheck,
    /// which the scheduler's periodic queue update runs.
    #[tokio::test(start_paused = true)]
    async fn an_arrival_drains_the_session_lane_its_expiry_unblocked() {
        // One worker: a 64-token limit refuses the arrival once the successor alone fills it, and
        // a 128-token limit admits it to the lane behind the successor.
        for (case, queue_limit) in [("refused", 64), ("accepted", 128)] {
            let arrival_queued = case == "accepted";
            let profile = policy_profile(
                None,
                vec![PolicyClassConfig {
                    queue_policy: RouterQueuePolicy::Fcfs,
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    raw_isl_token_queue_limit_per_worker: Some(queue_limit),
                    ..class("a", 1)
                }],
            );
            let (queue, slots) = make_queue_with_profile(1, 16, 64, profile);
            let mut actor = actor_for_test(&queue, &slots);
            let start = Instant::now();
            let worker = WorkerWithDpRank::new(0, 0);
            // One session: its turns share a lane, pinned to the only worker.
            let pinned = |id: &str, isl_tokens| {
                let (mut request, response_rx) = make_request(id, isl_tokens);
                request.pinned_worker = Some(worker);
                in_session(&mut request, "s");
                (request, response_rx)
            };
            let (active, mut active_rx) = pinned("active", 16);
            assert!(enqueue_request_into_actor(
                &queue, &mut actor, active, None, None
            ));
            actor.handle_update(Some(RecheckScope::All));
            active_rx.try_recv().unwrap().unwrap();

            // The busy worker blocks the session's lane at the head, due at 100 ms. The
            // successor, with no due time, waits behind it.
            let (head, mut head_rx) = pinned("head", 16);
            let head_due = start + Duration::from_millis(100);
            assert!(enqueue_request_into_actor(
                &queue,
                &mut actor,
                head,
                None,
                Some(head_due)
            ));
            let (successor, mut successor_rx) = pinned("successor", 64);
            assert!(enqueue_request_into_actor(
                &queue, &mut actor, successor, None, None
            ));
            actor.handle_update(Some(RecheckScope::All));
            assert!(matches!(
                successor_rx.try_recv(),
                Err(oneshot::error::TryRecvError::Empty)
            ));

            // The worker gains room with no recorded capacity change, as decaying prefill load
            // gives it, and the head's due time passes before the actor's timer branch runs.
            slots.free(&"active".to_string(), decay_now()).unwrap();
            tokio::time::advance(Duration::from_millis(100)).await;

            // Applied as the actor loop applies a command, the arrival's expiry sweep removes the
            // head and leaves the class with no due time to arm.
            let (arrival, mut arrival_rx) = if arrival_queued {
                pinned("arrival", 16)
            } else {
                make_request("arrival", 16)
            };
            let ready = enqueue_request_into_actor(&queue, &mut actor, arrival, None, None);
            assert!(
                matches!(
                    head_rx.try_recv(),
                    Ok(Err(KvSchedulerError::DeadlineExceeded))
                ),
                "{case}"
            );
            assert_eq!(actor.due_times(), [None], "{case}");
            assert!(ready, "{case}");

            // The drain the actor loop runs for the arrival, with no capacity event or update,
            // dispatches the successor to the worker that gained room.
            actor.handle_update(None);
            assert_eq!(
                successor_rx
                    .try_recv()
                    .unwrap()
                    .unwrap()
                    .response
                    .best_worker,
                worker,
                "{case}"
            );
            if arrival_queued {
                // The successor's booking fills the worker, so the arrival waits on the lane.
                assert!(matches!(
                    arrival_rx.try_recv(),
                    Err(oneshot::error::TryRecvError::Empty)
                ));
                assert_eq!(actor.pending.pending_count(), 1);
                free_requests(&slots, &["successor"]);
                actor.handle_update(Some(RecheckScope::All));
                assert_eq!(
                    arrival_rx.try_recv().unwrap().unwrap().response.best_worker,
                    worker
                );
                free_requests(&slots, &["arrival"]);
            } else {
                assert!(matches!(
                    arrival_rx.try_recv(),
                    Ok(Err(KvSchedulerError::QueueRejected(_)))
                ));
                assert_eq!(actor.pending.pending_count(), 0);
                free_requests(&slots, &["successor"]);
            }
            slots.assert_completely_drained(decay_now());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_arrival_due_by_its_insertion_attempt_never_enters_the_queue() {
        // Class `a` has no class budget or controlled delay; its two workers give it a 2-request
        // limit, which the head and the successor fill.
        let profile = policy_profile(
            Some("a"),
            vec![
                PolicyClassConfig {
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    request_queue_limit_per_worker: Some(1),
                    ..class("a", 1)
                },
                PolicyClassConfig {
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    ..class("b", 1)
                },
            ],
        );
        // Expiry removes the blocked head of class `a`, which makes room for the arrival, and takes
        // 2 ms, past the arrival's deadline:
        // "sweep": the sweep at 100 ms removes the head; the arrival is due at 101 ms.
        // "retry": the head is due at 101 ms and the arrival at 103 ms. The sweep at 100 ms only
        // empties class `b`, which takes 2 ms; the limit refuses the arrival, and its cleanup
        // removes the head.
        // "caller-left": as "sweep", but the arrival's caller has left.
        for case in ["sweep", "retry", "caller-left"] {
            let BlockedSharedHead {
                queue,
                slots,
                mut actor,
                start,
                mut head_rx,
                mut successor_rx,
                overdue_rx,
            } = blocked_shared_head(
                profile.clone(),
                if case == "retry" { 101 } else { 100 },
                Duration::from_millis(2),
                16,
                case == "retry",
            )
            .await;
            let (arrival, arrival_rx) = make_request("arrival", 16);
            let mut arrival_rx = (case != "caller-left").then_some(arrival_rx);
            let arrival_due_ms = if case == "retry" { 103 } else { 101 };
            let ready = enqueue_request_into_actor(
                &queue,
                &mut actor,
                arrival,
                None,
                Some(start + Duration::from_millis(arrival_due_ms)),
            );
            let clock_ms = if case == "retry" { 104 } else { 102 };
            assert_eq!(
                Instant::now(),
                start + Duration::from_millis(clock_ms),
                "{case}"
            );
            assert!(
                matches!(
                    head_rx.try_recv(),
                    Ok(Err(KvSchedulerError::DeadlineExceeded))
                ),
                "{case}"
            );
            // Before any drain, the arrival is rejected (uncounted when its caller left) and never
            // entered the queue, its pending counts or its due times: only the successor waits.
            if let Some(arrival_rx) = arrival_rx.as_mut() {
                assert!(
                    matches!(
                        arrival_rx.try_recv(),
                        Ok(Err(KvSchedulerError::DeadlineExceeded))
                    ),
                    "{case}"
                );
            }
            assert_eq!(actor.pending.pending_count(), 1, "{case}");
            let stats = actor.pending.class_stats(0);
            assert_eq!((stats.requests, stats.raw_isl_tokens), (1, 16), "{case}");
            assert_eq!(actor.due_times(), [None, None], "{case}");
            let due_time_passed = if case == "caller-left" { 1 } else { 2 };
            assert_eq!(class_outcomes(&queue, 0), (4, due_time_passed, 0), "{case}");
            // The rejection still reports the head that expiry exposed, and the drain the actor
            // loop runs for that report admits the successor.
            assert!(ready, "{case}");
            actor.handle_update(None);
            assert_eq!(
                successor_rx
                    .try_recv()
                    .unwrap()
                    .unwrap()
                    .response
                    .best_worker,
                WorkerWithDpRank::new(1, 0),
                "{case}"
            );
            assert_eq!(actor.pending.pending_count(), 0);
            if let Some(mut overdue_rx) = overdue_rx {
                assert!(matches!(
                    overdue_rx.try_recv(),
                    Ok(Err(KvSchedulerError::DeadlineExceeded))
                ));
                assert_eq!(class_outcomes(&queue, 1), (1, 1, 0));
            }
            free_requests(&slots, &["active", "successor"]);
            slots.assert_completely_drained(decay_now());
        }
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn due_time_passing_before_selection_is_rejected_without_selecting() {
        let profile = two_class_profile();
        // The dispatch gate asks for the available workers after the drain reads the clock.
        // Once armed, that call for "crossing" takes 10 ms of the clock, as slow gate work or
        // preemption would. Selecting "crossing" would fail.
        let slow_gate = Arc::new(AtomicBool::new(false));
        let refresh: crate::types::RequestEligibilityRefresh = {
            let slow_gate = Arc::clone(&slow_gate);
            Arc::new(move |_| {
                if slow_gate.swap(false, Ordering::Relaxed) {
                    advance_paused_clock(Duration::from_millis(10));
                }
                None
            })
        };
        let crossing_selections = Arc::new(AtomicUsize::new(0));
        let selector = HookedSelector::new({
            let crossing_selections = Arc::clone(&crossing_selections);
            move |request_id: Option<&str>| {
                if request_id == Some("crossing") {
                    crossing_selections.fetch_add(1, Ordering::Relaxed);
                    return Err(KvSchedulerError::NoEndpoints);
                }
                Ok(())
            }
        });
        let (queue, slots) =
            make_queue_with_selector_and_availability(profile, selector, Arc::new(|| None));
        let start = Instant::now();
        // Admitting the busy request from the second queue starts the next DRR ring at the
        // first.
        let active = enqueue_to_class(&queue, "active", "second", None, None).await;
        active.await.unwrap().unwrap();
        let crossing = enqueue_to_class_with_refresh(
            &queue,
            "crossing",
            "first",
            Some(start + Duration::from_secs(12)),
            None,
            Some(refresh),
        )
        .await;
        let mut successor = enqueue_to_class(&queue, "successor", "first", None, None).await;
        let mut other = enqueue_to_class(&queue, "other", "second", None, None).await;

        // The worker frees 5 ms before the due time, and the gate passes it.
        tokio::time::advance(Duration::from_secs(12) - Duration::from_millis(5)).await;
        slow_gate.store(true, Ordering::Relaxed);
        slots
            .mark_prefill_completed(&"active".to_string(), decay_now())
            .unwrap();
        slots.free(&"active".to_string(), decay_now()).unwrap();
        queue.update().await;
        assert!(!slow_gate.load(Ordering::Relaxed));
        assert!(matches!(
            crossing.await.unwrap(),
            Err(KvSchedulerError::DeadlineExceeded)
        ));
        assert_eq!(crossing_selections.load(Ordering::Relaxed), 0);
        // The rejected request reserved nothing and spent none of its class's credit, so its
        // successor takes the worker ahead of the other class.
        successor.try_recv().unwrap().unwrap();
        assert!(matches!(
            other.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        assert_eq!(class_outcomes(&queue, 0), (2, 1, 0));
        assert_eq!(class_outcomes(&queue, 1), (2, 0, 0));

        slots.free(&"successor".to_string(), decay_now()).unwrap();
        queue.update().await;
        other.try_recv().unwrap().unwrap();
        free_requests(&slots, &["other"]);
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(start_paused = true)]
    async fn final_admission_check_rejects_a_due_time_passed_during_selection() {
        let (queue, slots) = make_queue(1, 16, 64, None);
        // Each selection takes 10 ms of the clock, as a slow selector would.
        let selections = Arc::new(AtomicUsize::new(0));
        let selector = HookedSelector::new({
            let selections = Arc::clone(&selections);
            move |_: Option<&str>| {
                selections.fetch_add(1, Ordering::Relaxed);
                advance_paused_clock(Duration::from_millis(10));
                Ok(())
            }
        });
        let mut actor = actor_with_selector_for_test(&queue, &slots, selector);
        // The due time is still ahead at the check before selection and has passed at the
        // check right before booking or delivery, which rejects.
        for mode in [
            ScheduleMode::Tracked {
                request_id: "tracked".to_string(),
            },
            ScheduleMode::QueryOnly { request_id: None },
        ] {
            let (mut request, mut response_rx) = make_request("expired", 64);
            request.mode = mode;
            let now = Instant::now();
            let due_at = now + Duration::from_millis(5);
            assert_eq!(
                actor.admit_one(
                    AdmissionContext::untracked(0, Some(due_at)),
                    request,
                    now,
                    None
                ),
                Admission::Refused
            );
            assert!(matches!(
                response_rx.try_recv(),
                Ok(Err(KvSchedulerError::DeadlineExceeded))
            ));
        }
        assert_eq!(selections.load(Ordering::Relaxed), 2);
        slots.assert_completely_drained(decay_now());

        // A due time that outlasts selection admits.
        let (request, mut response_rx) = make_request("in-time", 64);
        let now = Instant::now();
        assert_eq!(
            actor.admit_one(
                AdmissionContext::untracked(0, Some(now + Duration::from_secs(60))),
                request,
                now,
                None
            ),
            Admission::Booked
        );
        response_rx.try_recv().unwrap().unwrap();
        assert_eq!(selections.load(Ordering::Relaxed), 3);
        assert_eq!(class_outcomes(&queue, 0), (0, 2, 0));
        free_requests(&slots, &["in-time"]);
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(start_paused = true)]
    async fn due_times_passing_during_a_blocked_direct_enqueue_are_judged_before_its_limit() {
        let profile = policy_profile(
            Some("direct"),
            vec![
                PolicyClassConfig {
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    request_queue_limit_per_worker: Some(0),
                    ..class("direct", 1)
                },
                PolicyClassConfig {
                    slo_ttft_ms: NonZeroU32::new(100),
                    controlled_delay: true,
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.0)),
                    ..class("queued", 1)
                },
            ],
        );
        let (queue, slots) = make_queue_with_profile(1, 16, 64, profile);
        let mut actor = actor_for_test(&queue, &slots);
        // The direct class never queues, so a free worker admits directly.
        let (admitted, mut active_rx) = enqueue_into_actor(&queue, &mut actor, "active", None);
        assert!(admitted);
        active_rx.try_recv().unwrap().unwrap();
        // The worker is now full, so the direct path falls through to the zero limit. Once
        // armed, the availability check takes 200 ms of the clock.
        let slow_check = Arc::new(AtomicBool::new(false));
        let available_workers: WorkerAvailabilityProvider = {
            let slow_check = Arc::clone(&slow_check);
            Arc::new(move || {
                if slow_check.swap(false, Ordering::Relaxed) {
                    advance_paused_clock(Duration::from_millis(200));
                }
                None
            })
        };
        actor.eligibility.available = Some(Arc::new(AvailableWorkerIds::new(available_workers)));

        // A request still in time is rejected by the zero limit.
        let in_time_due = Instant::now() + Duration::from_millis(300);
        let (queued, mut in_time_rx) =
            enqueue_into_actor(&queue, &mut actor, "in-time", Some(in_time_due));
        assert!(!queued);
        assert!(matches!(
            in_time_rx.try_recv(),
            Ok(Err(KvSchedulerError::QueueRejected(_)))
        ));
        assert_eq!(class_outcomes(&queue, 0), (2, 0, 1));

        // The arrival's deadline passes during the availability check: a deadline rejection.
        slow_check.store(true, Ordering::Relaxed);
        let crossing_due = Instant::now() + Duration::from_millis(100);
        let (queued, mut crossing_rx) =
            enqueue_into_actor(&queue, &mut actor, "crossing", Some(crossing_due));
        assert!(!queued);
        assert!(!slow_check.load(Ordering::Relaxed));
        assert!(matches!(
            crossing_rx.try_recv(),
            Ok(Err(KvSchedulerError::DeadlineExceeded))
        ));
        assert_eq!(class_outcomes(&queue, 0), (3, 1, 1));

        // A queued request of the other class reaches its due time during the check. It
        // leaves, rejected, before the zero limit rejects the arrival.
        let (mut waiting, mut waiting_rx) = make_request("waiting", 64);
        waiting.policy_class = Some("queued".to_string());
        assert!(enqueue_request_into_actor(
            &queue, &mut actor, waiting, None, None
        ));
        slow_check.store(true, Ordering::Relaxed);
        let (queued, mut limited_rx) = enqueue_into_actor(&queue, &mut actor, "limited", None);
        assert!(!queued);
        assert!(matches!(
            waiting_rx.try_recv(),
            Ok(Err(KvSchedulerError::DeadlineExceeded))
        ));
        assert!(matches!(
            limited_rx.try_recv(),
            Ok(Err(KvSchedulerError::QueueRejected(_)))
        ));
        assert_eq!(actor.pending.pending_count(), 0);
        assert_eq!(class_outcomes(&queue, 0), (4, 1, 2));
        assert_eq!(class_outcomes(&queue, 1), (1, 1, 0));

        // A caller that already left is counted under neither reason.
        slow_check.store(true, Ordering::Relaxed);
        let (request, response_rx) = make_request("left", 64);
        drop(response_rx);
        let left_due = Instant::now() + Duration::from_millis(100);
        assert!(!enqueue_request_into_actor(
            &queue,
            &mut actor,
            request,
            None,
            Some(left_due)
        ));
        assert!(!slow_check.load(Ordering::Relaxed));
        assert_eq!(class_outcomes(&queue, 0), (5, 1, 2));

        free_requests(&slots, &["active"]);
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(start_paused = true)]
    async fn rejections_skip_callers_that_already_left() {
        let profile = policy_profile(
            None,
            vec![PolicyClassConfig {
                slo_ttft_ms: NonZeroU32::new(100),
                controlled_delay: true,
                busy_thresholds: BusyThresholds::default()
                    .with_prefill_busy_threshold_frac(Some(0.0)),
                request_queue_limit_per_worker: Some(2),
                ..class("capped", 1)
            }],
        );
        let (queue, slots) = make_queue_with_profile(1, 16, 64, profile);
        let mut actor = actor_for_test(&queue, &slots);
        let start = Instant::now();
        let left_caller = |id| {
            let (request, response_rx) = make_request(id, 64);
            drop(response_rx);
            request
        };
        let (_, mut active_rx) = enqueue_into_actor(&queue, &mut actor, "active", None);
        actor.handle_update(Some(RecheckScope::All));
        active_rx.try_recv().unwrap().unwrap();

        // Two queued requests fill the limit. One receiver is closed, and its lease cleanup is
        // still waiting when the due time passes; the other receiver stays open.
        let transfer = Arc::new(AdmissionLifecycleTransfer::new("left-queued".to_string()));
        let left = left_caller("left-queued");
        assert!(enqueue_request_into_actor(
            &queue,
            &mut actor,
            left,
            Some(Arc::clone(&transfer)),
            None
        ));
        actor.cleanup.enqueue(transfer);
        let (queued, mut live_queued_rx) =
            enqueue_into_actor(&queue, &mut actor, "live-queued", None);
        assert!(queued);

        // A limit rejection and an already-expired arrival are counted only when the receiver is
        // still open at the rejection check.
        let left = left_caller("left-limited");
        assert!(!enqueue_request_into_actor(
            &queue, &mut actor, left, None, None
        ));
        let (queued, mut live_limited_rx) =
            enqueue_into_actor(&queue, &mut actor, "live-limited", None);
        assert!(!queued);
        assert!(matches!(
            live_limited_rx.try_recv(),
            Ok(Err(KvSchedulerError::QueueRejected(_)))
        ));
        let left = left_caller("left-expired");
        assert!(!enqueue_request_into_actor(
            &queue,
            &mut actor,
            left,
            None,
            Some(start)
        ));
        let (queued, mut live_expired_rx) =
            enqueue_into_actor(&queue, &mut actor, "live-expired", Some(start));
        assert!(!queued);
        assert!(matches!(
            live_expired_rx.try_recv(),
            Ok(Err(KvSchedulerError::DeadlineExceeded))
        ));
        assert_eq!(class_outcomes(&queue, 0), (7, 1, 1));

        // At the due time the sweep removes both queued requests and counts only the one whose
        // receiver is open. The waiting cleanup then finds nothing left to remove.
        tokio::time::advance(Duration::from_millis(100)).await;
        actor.handle_update(Some(RecheckScope::All));
        assert!(matches!(
            live_queued_rx.try_recv(),
            Ok(Err(KvSchedulerError::DeadlineExceeded))
        ));
        assert_eq!(actor.pending.pending_count(), 0);
        assert_eq!(class_outcomes(&queue, 0), (7, 2, 1));
        actor.drain_cleanup();
        assert_eq!(actor.pending.pending_count(), 0);
        assert_eq!(class_outcomes(&queue, 0), (7, 2, 1));
        slots.free(&"active".to_string(), decay_now()).unwrap();
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn caller_leaving_as_the_due_time_passes_during_a_refresh_is_not_a_rejection() {
        let refresher = Arc::new(BlockingRefresher::new(RefreshedOverlap::default()));
        let (queue, slots) = make_queue_with_blocking_refresher(
            1,
            16,
            64,
            Some(0.0),
            Arc::clone(&refresher),
            ADMISSION_CHANNEL_CAPACITY,
        );
        let start = Instant::now();
        let (active, active_rx) = make_request("active", 64);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();
        let candidate_rx = enqueue_to_class(
            &queue,
            "candidate",
            "default",
            Some(start + Duration::from_secs(12)),
            Some(vec![LocalBlockHash(42)]),
        )
        .await;
        tokio::time::advance(Duration::from_secs(11)).await;
        slots
            .mark_prefill_completed(&"active".to_string(), decay_now())
            .unwrap();
        slots.free(&"active".to_string(), decay_now()).unwrap();
        queue.update().await;
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);

        // The receiver closes and the due time passes before the actor runs again, while the
        // refresh is never released. The candidate expires in the queue, and its receiver is
        // already closed at the due-time check, so the rejection is not counted.
        drop(candidate_rx);
        tokio::time::advance(Duration::from_secs(2)).await;
        queue.update().await;
        assert_eq!(queue.pending_count(), 0);
        assert_eq!(class_outcomes(&queue, 0), (2, 0, 0));
        assert_eq!(refresher.calls.load(Ordering::Relaxed), 1);
        slots.assert_completely_drained(decay_now());
    }

    #[derive(Debug, Clone)]
    struct GatewayWorkerConfig {
        data_parallel_start_rank: u32,
        data_parallel_size: u32,
        max_num_batched_tokens: Option<u64>,
        total_kv_blocks: Option<u64>,
        engine_id: Option<String>,
    }

    impl GatewayWorkerConfig {
        fn new(engine_id: Option<&str>, max_num_batched_tokens: u64, dp_size: u32) -> Self {
            Self {
                data_parallel_start_rank: 0,
                data_parallel_size: dp_size,
                max_num_batched_tokens: Some(max_num_batched_tokens),
                total_kv_blocks: Some(100),
                engine_id: engine_id.map(str::to_string),
            }
        }
    }

    impl WorkerConfigLike for GatewayWorkerConfig {
        fn data_parallel_start_rank(&self) -> u32 {
            self.data_parallel_start_rank
        }

        fn data_parallel_size(&self) -> u32 {
            self.data_parallel_size
        }

        fn max_num_batched_tokens(&self) -> Option<u64> {
            self.max_num_batched_tokens
        }

        fn total_kv_blocks(&self) -> Option<u64> {
            self.total_kv_blocks
        }

        fn engine_id(&self) -> Option<&str> {
            self.engine_id.as_deref()
        }
    }

    #[test]
    fn effective_engine_count_deduplicates_gateway_instances() {
        let empty: HashMap<WorkerId, GatewayWorkerConfig> = HashMap::new();
        assert_eq!(
            EngineIndex::from_configs(&empty).effective_engine_count(),
            0
        );

        let one_gateway_engine: HashMap<WorkerId, GatewayWorkerConfig> = (0..8)
            .map(|id| (id, GatewayWorkerConfig::new(Some("eng-a"), 1000, 1)))
            .collect();
        assert_eq!(
            EngineIndex::from_configs(&one_gateway_engine).effective_engine_count(),
            1
        );

        let mixed = HashMap::from([
            (0, GatewayWorkerConfig::new(Some("eng-a"), 1000, 1)),
            (1, GatewayWorkerConfig::new(Some("eng-a"), 1000, 1)),
            (2, GatewayWorkerConfig::new(Some("eng-b"), 1000, 1)),
            (3, GatewayWorkerConfig::new(Some("eng-b"), 1000, 1)),
            (4, GatewayWorkerConfig::new(None, 1000, 1)),
        ]);
        assert_eq!(
            EngineIndex::from_configs(&mixed).effective_engine_count(),
            3
        );
    }

    #[test]
    fn engine_index_rebuild_updates_counts_and_dp_filtered_siblings() {
        let mut index = EngineIndex::default();
        assert_eq!(index.effective_engine_count(), 0);
        assert_eq!(
            index.siblings_for_rank(WorkerWithDpRank::new(0, 0)).count(),
            0
        );

        let mut rank1_only = GatewayWorkerConfig::new(Some("eng-a"), 1000, 1);
        rank1_only.data_parallel_start_rank = 1;
        let initial = HashMap::from([
            (0, GatewayWorkerConfig::new(Some("eng-a"), 1000, 2)),
            (1, GatewayWorkerConfig::new(Some("eng-a"), 1000, 1)),
            (2, rank1_only),
            (3, GatewayWorkerConfig::new(None, 1000, 2)),
        ]);
        index.rebuild(&initial);
        assert_eq!(index.effective_engine_count(), 2);

        let mut rank0_siblings: Vec<_> = index
            .siblings_for_rank(WorkerWithDpRank::new(0, 0))
            .collect();
        rank0_siblings.sort_unstable();
        assert_eq!(rank0_siblings, vec![WorkerWithDpRank::new(1, 0)]);

        let mut rank1_siblings: Vec<_> = index
            .siblings_for_rank(WorkerWithDpRank::new(0, 1))
            .collect();
        rank1_siblings.sort_unstable();
        assert_eq!(rank1_siblings, vec![WorkerWithDpRank::new(2, 1)]);

        assert_eq!(
            index.siblings_for_rank(WorkerWithDpRank::new(3, 0)).count(),
            0
        );

        // Rebuilding to standalone workers clears gateway membership cleanly.
        let standalone = HashMap::from([
            (10, GatewayWorkerConfig::new(None, 1000, 1)),
            (11, GatewayWorkerConfig::new(None, 1000, 1)),
        ]);
        index.rebuild(&standalone);
        assert_eq!(index.effective_engine_count(), 2);
        assert_eq!(
            index.siblings_for_rank(WorkerWithDpRank::new(0, 0)).count(),
            0
        );
        assert_eq!(
            index
                .siblings_for_rank(WorkerWithDpRank::new(10, 0))
                .count(),
            0
        );
    }

    #[test]
    fn gateway_instances_share_engine_busy_threshold_and_dp_isolation() {
        let configs = HashMap::from([
            (0, GatewayWorkerConfig::new(Some("eng-a"), 100, 2)),
            (1, GatewayWorkerConfig::new(Some("eng-a"), 100, 2)),
        ]);
        let engine_index = EngineIndex::from_configs(&configs);
        let dp_range: HashMap<u64, (u32, u32)> = configs
            .iter()
            .map(|(&id, cfg)| (id, (cfg.data_parallel_start_rank, cfg.data_parallel_size)))
            .collect();
        let slots =
            ActiveSequencesMultiWorker::new(NoopSequencePublisher, 16, dp_range, false, 0, "test");
        let now = decay_now();
        let limits = BusyThresholds::default().with_prefill_busy_threshold_frac(Some(0.5));
        let constraints = crate::RoutingConstraints::default();
        let eligibility = RoutingEligibility::new(None, None, None, &constraints);

        let book_tokens = |req_id: &str, worker: WorkerWithDpRank, tokens: usize| {
            slots
                .add_request(
                    SequenceRequest {
                        request_id: req_id.to_string(),
                        token_sequence: None,
                        track_prefill_tokens: true,
                        expected_output_tokens: None,
                        prefill_load_hint: Some(dynamo_slot_tracker::PrefillLoadHint {
                            initial_effective_prefill_tokens: tokens,
                            expected_prefill_duration: None,
                        }),
                        worker,
                    },
                    now,
                )
                .unwrap();
        };

        // Book 30 tokens on each sibling instance at dp_rank 0: neither alone crosses 50,
        // but together ("eng-a", 0) has 60 > 50.
        book_tokens("r0", WorkerWithDpRank::new(0, 0), 30);
        book_tokens("r1", WorkerWithDpRank::new(1, 0), 30);

        let reader = slots.worker_load_reader(now);
        // dp_rank 1 still has room, so the engine is not completely full yet.
        assert!(!all_eligible_workers_full(
            &reader,
            &configs,
            Some(&engine_index),
            limits,
            eligibility
        ));
        // A request pinned to sibling 0 at dp_rank 0 sees the aggregated load (60 > 50).
        let pinned_rank0 =
            RoutingEligibility::new(None, None, Some(WorkerWithDpRank::new(0, 0)), &constraints);
        assert!(all_eligible_workers_full(
            &reader,
            &configs,
            Some(&engine_index),
            limits,
            pinned_rank0
        ));
        // Uncached fallback (`None` when a concurrent config change outdates the index)
        // produces the same result.
        assert!(all_eligible_workers_full(
            &reader,
            &configs,
            None,
            limits,
            pinned_rank0
        ));

        // Now fill dp_rank 1 across the two sibling instances (30 + 30 = 60 > 50).
        book_tokens("r2", WorkerWithDpRank::new(0, 1), 30);
        book_tokens("r3", WorkerWithDpRank::new(1, 1), 30);
        let reader = slots.worker_load_reader(now);
        assert!(all_eligible_workers_full(
            &reader,
            &configs,
            Some(&engine_index),
            limits,
            eligibility
        ));
        assert!(all_eligible_workers_full(
            &reader,
            &configs,
            None,
            limits,
            eligibility
        ));

        // A second engine with room prevents the whole pool from being marked full.
        let mut two_engines = configs.clone();
        two_engines.insert(2, GatewayWorkerConfig::new(Some("eng-b"), 100, 1));
        two_engines.insert(3, GatewayWorkerConfig::new(Some("eng-b"), 100, 1));
        let two_engine_index = EngineIndex::from_configs(&two_engines);
        assert!(!all_eligible_workers_full(
            &reader,
            &two_engines,
            Some(&two_engine_index),
            limits,
            eligibility
        ));
        assert!(!all_eligible_workers_full(
            &reader,
            &two_engines,
            None,
            limits,
            eligibility
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn gateway_queue_limit_counts_engine_once_and_wakes_pinned_sibling() {
        let profile = policy_profile(
            None,
            vec![PolicyClassConfig {
                busy_thresholds: BusyThresholds::default()
                    .with_prefill_busy_threshold_frac(Some(0.5)),
                request_queue_limit_per_worker: Some(1),
                ..class("capped", 1)
            }],
        );
        let configs = HashMap::from([
            (0, GatewayWorkerConfig::new(Some("eng-a"), 100, 1)),
            (1, GatewayWorkerConfig::new(Some("eng-a"), 100, 1)),
            (2, GatewayWorkerConfig::new(Some("eng-a"), 100, 1)),
            (3, GatewayWorkerConfig::new(Some("eng-a"), 100, 1)),
        ]);
        let dp_range: HashMap<u64, (u32, u32)> = configs.keys().map(|&id| (id, (0, 1))).collect();
        let slots = Arc::new(ActiveSequencesMultiWorker::new(
            NoopSequencePublisher,
            16,
            dp_range,
            false,
            0,
            "test",
        ));
        slots.set_worker_capacities(configs.iter().map(|(&id, cfg)| {
            (
                dynamo_slot_tracker::WorkerDpRange::new(id, 0, 1),
                WorkerCapacity::of(cfg),
            )
        }));
        let (_cfg_tx, cfg_rx) = watch::channel(configs);
        let queue = Arc::new(SchedulerQueue::<_, _, _, NoopOverlapScoresRefresh>::new(
            Arc::clone(&slots),
            cfg_rx,
            profile,
            16,
            DefaultWorkerSelector::new(None, "test"),
            None,
            None,
            None,
            None,
            None,
        ));

        // Book 30 tokens on worker 0 and 30 tokens on worker 1 -> engine total 60 > 50.
        let (r0, rx0) = make_request("r0", 30);
        let mut r0 = r0;
        r0.pinned_worker = Some(WorkerWithDpRank::new(0, 0));
        queue.enqueue(r0).await;
        rx0.await.unwrap().unwrap();

        let (r1, rx1) = make_request("r1", 30);
        let mut r1 = r1;
        r1.pinned_worker = Some(WorkerWithDpRank::new(1, 0));
        queue.enqueue(r1).await;
        rx1.await.unwrap().unwrap();

        // Worker 2 has 0 local load, but its shared engine is full (60 > 50), so a
        // request pinned to worker 2 must queue rather than dispatch immediately.
        let (r2, mut rx2) = make_request("r2", 30);
        let mut r2 = r2;
        r2.pinned_worker = Some(WorkerWithDpRank::new(2, 0));
        queue.enqueue(r2).await;
        assert_eq!(queue.pending_count(), 1);
        assert!(rx2.try_recv().is_err());

        // With 4 gateway instances fronting 1 engine and limit_per_worker = 1, the
        // effective queue limit is 1 (not 4), so the next arrival is rejected.
        let (r3, rx3) = make_request("r3", 30);
        queue.enqueue(r3).await;
        match rx3.await.unwrap() {
            Err(KvSchedulerError::QueueRejected(rej)) => {
                assert_eq!(rej.limit, 1);
                assert_eq!(rej.current, 1);
            }
            other => panic!("expected QueueRejected with limit=1, got {other:?}"),
        }

        // Freeing r0 on sibling worker 0 drops engine load to 30 <= 50 and must wake
        // the queued request pinned to sibling worker 2.
        slots
            .mark_prefill_completed(&"r0".to_string(), decay_now())
            .unwrap();
        slots.free(&"r0".to_string(), decay_now()).unwrap();
        queue.capacity_changed(Some(WorkerWithDpRank::new(0, 0)));
        tokio::task::yield_now().await;
        let selected = rx2.await.unwrap().unwrap();
        assert_eq!(selected.best_worker.worker_id, 2);

        for req_id in ["r1", "r2"] {
            slots
                .mark_prefill_completed(&req_id.to_string(), decay_now())
                .unwrap();
            slots.free(&req_id.to_string(), decay_now()).unwrap();
        }
        slots.assert_completely_drained(decay_now());
    }

    #[tokio::test(start_paused = true)]
    async fn gateway_config_updates_refresh_engine_index_limits_and_sibling_wake() {
        let profile = policy_profile(
            Some("capped"),
            vec![
                PolicyClassConfig {
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.5)),
                    request_queue_limit_per_worker: Some(1),
                    ..class("capped", 1)
                },
                PolicyClassConfig {
                    busy_thresholds: BusyThresholds::default()
                        .with_prefill_busy_threshold_frac(Some(0.5)),
                    ..class("unlimited", 1)
                },
            ],
        );
        let initial_configs = HashMap::from([
            (0, GatewayWorkerConfig::new(Some("eng-a"), 100, 1)),
            (1, GatewayWorkerConfig::new(Some("eng-a"), 100, 1)),
        ]);
        let dp_range: HashMap<u64, (u32, u32)> = (0..5).map(|id| (id, (0, 1))).collect();
        let slots = Arc::new(ActiveSequencesMultiWorker::new(
            NoopSequencePublisher,
            16,
            dp_range,
            false,
            0,
            "test",
        ));
        let set_caps = |configs: &HashMap<WorkerId, GatewayWorkerConfig>| {
            slots.set_worker_capacities(configs.iter().map(|(&id, cfg)| {
                (
                    dynamo_slot_tracker::WorkerDpRange::new(id, 0, 1),
                    WorkerCapacity::of(cfg),
                )
            }));
        };
        set_caps(&initial_configs);
        let (cfg_tx, cfg_rx) = watch::channel(initial_configs);
        let queue = Arc::new(SchedulerQueue::<_, _, _, NoopOverlapScoresRefresh>::new(
            Arc::clone(&slots),
            cfg_rx,
            profile,
            16,
            DefaultWorkerSelector::new(None, "test"),
            None,
            None,
            None,
            None,
            None,
        ));

        let make_pinned = |req_id: &str, worker_id: WorkerId, class_name: &str, tokens: usize| {
            let (mut req, rx) = make_request(req_id, tokens);
            req.pinned_worker = Some(WorkerWithDpRank::new(worker_id, 0));
            req.policy_class = Some(class_name.to_string());
            (req, rx)
        };

        // Fill eng-a across workers 0 and 1 (30 + 30 = 60 > 50).
        let (a0, a0_rx) = make_pinned("a0", 0, "capped", 30);
        queue.enqueue(a0).await;
        a0_rx.await.unwrap().unwrap();
        let (a1, a1_rx) = make_pinned("a1", 1, "capped", 30);
        queue.enqueue(a1).await;
        a1_rx.await.unwrap().unwrap();

        // Update configs live: add sibling 2 to eng-a and add second engine eng-b (3, 4).
        let updated_configs = HashMap::from([
            (0, GatewayWorkerConfig::new(Some("eng-a"), 100, 1)),
            (1, GatewayWorkerConfig::new(Some("eng-a"), 100, 1)),
            (2, GatewayWorkerConfig::new(Some("eng-a"), 100, 1)),
            (3, GatewayWorkerConfig::new(Some("eng-b"), 100, 1)),
            (4, GatewayWorkerConfig::new(Some("eng-b"), 100, 1)),
        ]);
        set_caps(&updated_configs);
        cfg_tx.send(updated_configs).unwrap();

        // Fill eng-b across workers 3 and 4 (30 + 30 = 60 > 50).
        let (b0, b0_rx) = make_pinned("b0", 3, "capped", 30);
        queue.enqueue(b0).await;
        b0_rx.await.unwrap().unwrap();
        let (b1, b1_rx) = make_pinned("b1", 4, "capped", 30);
        queue.enqueue(b1).await;
        b1_rx.await.unwrap().unwrap();

        // Both engines are full; effective engine count is now 2 (not 1 and not 5), so
        // capped accepts 2 queued entries (including one pinned to newly-added sibling 2)
        // and rejects the 3rd with limit=2.
        let (q0, mut pinned_sib2_rx) = make_pinned("q0", 2, "capped", 30);
        queue.enqueue(q0).await;
        let (q1, q1_rx) = make_pinned("q1", 3, "capped", 30);
        queue.enqueue(q1).await;
        assert_eq!(queue.pending_count(), 2);
        assert!(pinned_sib2_rx.try_recv().is_err());

        let (q2, q2_rx) = make_pinned("q2", 0, "capped", 30);
        queue.enqueue(q2).await;
        match q2_rx.await.unwrap() {
            Err(KvSchedulerError::QueueRejected(rej)) => {
                assert_eq!(rej.limit, 2);
                assert_eq!(rej.current, 2);
            }
            other => panic!("expected QueueRejected with limit=2, got {other:?}"),
        }

        // The unlimited class has no per-worker limits and queues beyond engine count.
        // Pin to eng-b (worker 3) so they do not compete with q0 when eng-a frees.
        let (u0, u0_rx) = make_pinned("u0", 3, "unlimited", 30);
        queue.enqueue(u0).await;
        let (u1, u1_rx) = make_pinned("u1", 3, "unlimited", 30);
        queue.enqueue(u1).await;
        let (u2, u2_rx) = make_pinned("u2", 3, "unlimited", 30);
        queue.enqueue(u2).await;
        assert_eq!(queue.pending_count(), 5);

        // Freeing a0 on worker 0 must wake newly-added sibling worker 2 via the refreshed
        // EngineIndex.
        slots
            .mark_prefill_completed(&"a0".to_string(), decay_now())
            .unwrap();
        slots.free(&"a0".to_string(), decay_now()).unwrap();
        queue.capacity_changed(Some(WorkerWithDpRank::new(0, 0)));
        tokio::task::yield_now().await;
        let selected = pinned_sib2_rx.await.unwrap().unwrap();
        assert_eq!(selected.best_worker, WorkerWithDpRank::new(2, 0));

        drop((q1_rx, u0_rx, u1_rx, u2_rx));
        for req_id in ["a1", "b0", "b1", "q0"] {
            slots
                .mark_prefill_completed(&req_id.to_string(), decay_now())
                .unwrap();
            slots.free(&req_id.to_string(), decay_now()).unwrap();
        }
        slots.assert_completely_drained(decay_now());
    }
}
