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

/// Whether every eligible rank is past `limits`, judged on the same `LOAD` row worker
/// selection reads.
fn all_eligible_workers_full<C: WorkerConfigLike>(
    worker_loads: &WorkerLoadReader<'_>,
    configs: &HashMap<WorkerId, C>,
    limits: BusyThresholds,
    eligibility: RoutingEligibility<'_>,
) -> bool {
    let has_room = |worker: WorkerWithDpRank, config: &C| {
        let load =
            WorkerLoadInput::from_observed(worker_loads.get(worker), WorkerLoadProjection::default);
        limits.has_room(&load, WorkerCapacity::of(config))
    };

    if let Some(worker) = eligibility.pinned_worker() {
        let Ok(config) = eligibility.validate_worker_rank(configs, worker) else {
            return false;
        };
        return !has_room(worker, config);
    }

    let mut checked_any = false;
    let has_available = eligibility.any_eligible_worker_rank(configs, |worker, config| {
        checked_any = true;
        has_room(worker, config)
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
        let actor = SchedulerQueueActor {
            commands: CommandInbox::new(admission_rx),
            pending,
            cleanup: Arc::clone(&cleanup),
            capacity_updates: Arc::clone(&actor_wake),
            capacity_workers: FxHashSet::default(),
            profile: Arc::clone(&profile),
            class_counters: Arc::clone(&class_counters),
            slots: ActorSlots::new(slots, Arc::clone(&actor_writes)),
            workers_with_configs: workers_with_configs.clone(),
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
mod tests;
