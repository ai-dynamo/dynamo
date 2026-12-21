// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arc_swap::ArcSwapOption;
use dynamo_tokens::SequenceHash;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use super::config::RouterConfigOverride;
use super::filter::RoutingEligibility;
use super::overlap::{OverlapSignals, SelectedWorkerTierSnapshot};
use crate::kv_hints::{KvCopySource, KvTransferCandidates, KvTransferSourceChoice};
pub use crate::protocols::PotentialLoad;
use crate::protocols::{RoutingConstraints, SelectionLogFields, WorkerConfigLike};
use dynamo_admission::QueueRejection;
use dynamo_kv_hashing::LocalBlockHash;
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};
use dynamo_session_affinity::WorkerAffinityTarget;
use dynamo_slot_tracker::WorkerLoadProjection;
use dynamo_worker_selection::host::CallerHints;
use dynamo_worker_selection::{SelectionTrace, SharedCacheHits};

pub use dynamo_router_protocol::attempt::AttemptId;
pub use dynamo_router_protocol::session::{SessionContext, WorkerSelectionInputTrigger};

pub type OverloadedWorkerProvider =
    Arc<dyn Fn() -> Option<Arc<HashSet<WorkerId>>> + Send + Sync + 'static>;

/// Supplies the authoritative set of workers currently available for selection.
///
/// This is an inclusion set, unlike [`OverloadedWorkerProvider`]'s exclusion
/// set. `None` means no hard-availability source is attached; `Some` is
/// authoritative, so an empty set rejects every candidate.
pub type WorkerAvailabilityProvider =
    Arc<dyn Fn() -> Option<Arc<HashSet<WorkerId>>> + Send + Sync + 'static>;

/// Host-owned eligibility refreshed against live worker availability at admission.
/// Answers are intersected with live availability and the caller's constraints.
/// `None` adds no restriction; `Some(empty)` rejects every worker. The scheduler
/// may call this synchronous hook repeatedly, including after a queue refresh.
pub type RequestEligibilityRefresh = Arc<
    dyn Fn(Option<Arc<HashSet<WorkerId>>>) -> Option<Arc<HashSet<WorkerId>>>
        + Send
        + Sync
        + 'static,
>;

pub use dynamo_worker_selection::WorkerSelectionPolicyError;

/// Worker IDs hashed with Fx: eligibility probes the available set once per worker on
/// every admission.
pub type WorkerIdSet = FxHashSet<WorkerId>;

/// A [`WorkerAvailabilityProvider`] whose sets are converted to [`WorkerIdSet`]s once per
/// set. Providers retain the same `Arc` until membership changes.
pub(crate) struct AvailableWorkerIds {
    provider: WorkerAvailabilityProvider,
    /// The last source set and its conversion. Holding the source keeps its address from
    /// being reused, so a pointer match means the same set.
    last: ArcSwapOption<(Arc<HashSet<WorkerId>>, Arc<WorkerIdSet>)>,
}

impl AvailableWorkerIds {
    pub(crate) fn new(provider: WorkerAvailabilityProvider) -> Self {
        Self {
            provider,
            last: ArcSwapOption::empty(),
        }
    }

    pub(crate) fn get(&self) -> Option<Arc<WorkerIdSet>> {
        let source = (self.provider)()?;
        if let Some(last) = self.last.load().as_deref()
            && Arc::ptr_eq(&last.0, &source)
        {
            return Some(Arc::clone(&last.1));
        }
        let converted = Arc::new(source.iter().copied().collect::<WorkerIdSet>());
        self.last
            .store(Some(Arc::new((source, Arc::clone(&converted)))));
        Some(converted)
    }

    pub(crate) fn refreshed(
        &self,
        refresh: &RequestEligibilityRefresh,
    ) -> Option<Arc<WorkerIdSet>> {
        narrow_available_workers((self.provider)(), refresh)
    }
}

pub(crate) fn narrow_available_workers(
    available: Option<Arc<HashSet<WorkerId>>>,
    refresh: &RequestEligibilityRefresh,
) -> Option<Arc<WorkerIdSet>> {
    let narrowed = refresh(available.clone());
    match (available, narrowed) {
        (Some(available), Some(narrowed)) => Some(Arc::new(
            narrowed.intersection(&available).copied().collect(),
        )),
        (Some(ids), None) | (None, Some(ids)) => Some(Arc::new(ids.iter().copied().collect())),
        (None, None) => None,
    }
}

/// Builds a partition's worker-selection policy from its context: the selection slice, the
/// worker type this router serves, and the partition the policy is for. The composed router's
/// plugin registry supplies it; the kernel calls it once per partition.
pub type WorkerSelectionPolicyFactory = std::sync::Arc<
    dyn for<'a> Fn(
            dynamo_worker_selection::WorkerSelectionPolicyContext<'a>,
        ) -> dynamo_worker_selection::WorkerSelectionPolicy
        + Send
        + Sync,
>;

/// Supplies the busy thresholds the gate applies when it checks whether a worker has room,
/// re-read on every check so a host can retune them without rebuilding the scheduler.
pub type RejectThresholdsProvider =
    std::sync::Arc<dyn Fn() -> dynamo_slot_tracker::BusyThresholds + Send + Sync + 'static>;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TierOverlapBlocks {
    #[serde(default)]
    pub device: FxHashMap<WorkerWithDpRank, usize>,
    #[serde(default)]
    pub host_pinned: FxHashMap<WorkerWithDpRank, usize>,
    #[serde(default)]
    pub disk: FxHashMap<WorkerWithDpRank, usize>,
}

/// Downstream matches must include a wildcard arm because this enum is non-exhaustive.
#[derive(Debug, thiserror::Error)]
pub enum KvSchedulerError {
    #[error("no endpoints available to route work")]
    NoEndpoints,

    #[error(transparent)]
    QueueRejected(#[from] QueueRejection),

    #[error("all eligible workers are overloaded")]
    AllEligibleWorkersOverloaded,

    #[error("all eligible workers were rejected by policy filters")]
    AllEligibleWorkersFiltered,

    #[error("pinned worker {worker_id} is overloaded")]
    PinnedWorkerOverloaded { worker_id: WorkerId },

    #[error("pinned worker {worker_id} is not in allowed worker set")]
    PinnedWorkerNotAllowed { worker_id: WorkerId },

    #[error("unknown policy class {0:?}")]
    UnknownPolicyClass(String),

    #[error("endpoint subscriber shutdown")]
    SubscriberShutdown,

    #[error("failed to book scheduler state: {0}")]
    BookingFailed(String),

    #[error("request classifier panicked: {0}")]
    RequestClassifierPanicked(String),

    #[error("request classifier failed: {0}")]
    RequestClassifierFailed(Arc<dynamo_admission::RequestClassifierError>),

    #[error("request classifier is already tracking request ID {0:?}")]
    DuplicateClassificationRequestId(String),

    #[error("invalid request classification metadata: {0}")]
    InvalidClassificationMetadata(String),

    #[error("request lifecycle for request ID {0:?} ended before classification completed")]
    ClassificationLifecycleEnded(String),

    #[error("request deadline exceeded")]
    DeadlineExceeded,

    #[error(transparent)]
    WorkerSelectionPolicy(#[from] WorkerSelectionPolicyError),
}

impl KvSchedulerError {
    pub fn is_overload(&self) -> bool {
        matches!(
            self,
            Self::AllEligibleWorkersOverloaded | Self::PinnedWorkerOverloaded { .. }
        )
    }
}

#[derive(Debug)]
pub struct SchedulingResponse {
    pub best_worker: WorkerWithDpRank,
    pub effective_overlap_blocks: f64,
    pub cached_tokens: usize,
    /// Greatest raw router-visible overlap among eligible workers, in tokens,
    /// for tracked requests.
    pub max_raw_cached_tokens: Option<usize>,
    /// Raw prefix overlap for the selected worker and DP rank, in tokens.
    pub selected_raw_cached_tokens: Option<usize>,
    pub selected_worker_tiers: SelectedWorkerTierSnapshot,
    /// The copy source of `best_worker`: the source selection chose (see
    /// [`crate::protocols::WorkerSelectionResult::kv_transfer_source`]) with `best_worker`'s
    /// local prefix.
    pub kv_copy_source: Option<KvCopySource>,
    pub kv_transfer_candidates: Option<KvTransferCandidates>,
    pub potential_decode_blocks: usize,
    /// Per-candidate costs, present only when the scheduler has a selection
    /// trace spec installed and this selection was admitted.
    pub selection_trace: Option<SelectionTrace>,
    /// Fields the routing task logs the selection with; see
    /// [`crate::protocols::WorkerSelectionResult::log_fields`].
    pub log_fields: Option<SelectionLogFields>,
}

/// A scheduling response paired with its admission attempt. Hosts that track request
/// lifecycles keep the attempt and hand the response on.
#[derive(Debug)]
pub struct AdmittedSchedulingResponse {
    pub response: SchedulingResponse,
    pub attempt: AdmissionAttempt,
    /// Priority for the engine, including any override from the dispatch gate.
    pub backend_priority: Option<i32>,
    /// Policy class resolved by the request classifier, when overridden.
    pub policy_class: Option<String>,
}

/// Whether an admitted scheduling response owns tracked request state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmissionAttempt {
    Untracked,
    Tracked(AttemptId),
}

impl AdmittedSchedulingResponse {
    pub fn into_response(self) -> SchedulingResponse {
        self.response
    }
}

/// A routing decision that selected less KV overlap than another eligible worker.
///
/// This records the observable locality tradeoff without attributing its cause. The
/// final selection may differ because of worker load, routing preferences, or
/// temperature-based sampling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonMaxOverlapSelection {
    /// Worker selected by the scheduler's complete scoring policy.
    pub selected_worker: WorkerWithDpRank,
    /// Eligible worker with the greatest effective KV overlap.
    pub highest_overlap_worker: WorkerWithDpRank,
    /// Effective overlap available on `highest_overlap_worker`.
    pub highest_overlap_blocks: f64,
    /// Effective overlap available on `selected_worker`.
    pub selected_overlap_blocks: f64,
}

/// Callback dispatched off the scheduler actor after an admitted non-max-overlap selection is
/// delivered.
pub type NonMaxOverlapSelectionObserver =
    Arc<dyn Fn(&str, NonMaxOverlapSelection) + Send + Sync + 'static>;

impl NonMaxOverlapSelection {
    /// Return the effective overlap blocks sacrificed by the final selection.
    pub fn overlap_blocks_lost(self) -> f64 {
        self.highest_overlap_blocks - self.selected_overlap_blocks
    }
}

#[derive(Debug)]
pub struct AdvisorySchedulingResponse {
    pub response: SchedulingResponse,
    pub selected_worker_load: AdvisoryWorkerLoad,
}

#[derive(Debug, Clone, Copy)]
pub struct AdvisoryWorkerLoad {
    pub active_prefill_tokens: usize,
    pub prefill_token_capacity: usize,
    pub total_kv_blocks: Option<usize>,
}

impl AdvisoryWorkerLoad {
    pub fn prefill_load_exceeds(&self, threshold: f64) -> bool {
        load_exceeds(
            self.active_prefill_tokens as u64,
            threshold,
            self.prefill_token_capacity as u64,
        )
    }

    pub fn decode_load_exceeds(
        &self,
        potential_decode_blocks: u64,
        threshold: f64,
    ) -> Option<bool> {
        let total_kv_blocks = self.total_kv_blocks?;
        Some(load_exceeds(
            potential_decode_blocks,
            threshold,
            total_kv_blocks as u64,
        ))
    }
}

/// `used as f64 > threshold * capacity as f64`: whether a load is past its busy line.
#[cfg(not(feature = "rattle"))]
fn load_exceeds(used: u64, threshold: f64, capacity: u64) -> bool {
    used as f64 > threshold * capacity as f64
}

/// The busy line of `lib/router/rattle/conditional_disagg`.
#[cfg(feature = "rattle")]
fn load_exceeds(used: u64, threshold: f64, capacity: u64) -> bool {
    unsafe extern "C" {
        fn rattle_load_exceeds(used: u64, threshold: f64, capacity: u64) -> bool;
    }
    // SAFETY: a pure function of its arguments.
    unsafe { rattle_load_exceeds(used, threshold, capacity) }
}

#[cfg(all(test, feature = "rattle"))]
#[test]
fn rattle_load_exceeds_matches_rust() {
    let sizes = [0, 1, 2, 3, 100, 4096, 1 << 53, (1 << 53) + 1, u64::MAX];
    let thresholds = [
        f64::NAN,
        f64::NEG_INFINITY,
        -1.0,
        -0.0,
        0.0,
        0.5,
        0.85,
        1.0,
        2.0,
        f64::INFINITY,
    ];
    for &used in &sizes {
        for &capacity in &sizes {
            for &threshold in &thresholds {
                assert_eq!(
                    load_exceeds(used, threshold, capacity),
                    used as f64 > threshold * capacity as f64,
                    "used {used} threshold {threshold} capacity {capacity}"
                );
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum ScheduleMode {
    QueryOnly {
        request_id: Option<String>,
    },
    /// Probe a worker without routing on the result or updating picker state.
    Preview {
        request_id: Option<String>,
    },
    /// Tracks worker state; the caller releases it with `free`.
    Tracked {
        request_id: String,
    },
    TrackedWithLifecycle {
        request_id: String,
    },
}

impl ScheduleMode {
    pub fn request_id(&self) -> Option<&str> {
        match self {
            Self::QueryOnly { request_id } | Self::Preview { request_id } => request_id.as_deref(),
            Self::Tracked { request_id } | Self::TrackedWithLifecycle { request_id } => {
                Some(request_id)
            }
        }
    }

    pub fn is_tracked(&self) -> bool {
        matches!(
            self,
            Self::Tracked { .. } | Self::TrackedWithLifecycle { .. }
        )
    }

    pub(crate) fn lifecycle_request_id(&self) -> Option<&str> {
        match self {
            Self::TrackedWithLifecycle { request_id } => Some(request_id),
            Self::QueryOnly { .. } | Self::Preview { .. } | Self::Tracked { .. } => None,
        }
    }

    pub fn tracked_request_id(&self) -> Option<&str> {
        match self {
            Self::QueryOnly { .. } | Self::Preview { .. } => None,
            Self::Tracked { request_id } | Self::TrackedWithLifecycle { request_id } => {
                Some(request_id)
            }
        }
    }
}

/// Validated request accepted by [`LocalScheduler`](super::LocalScheduler).
pub struct ScheduleRequest {
    pub mode: ScheduleMode,
    pub token_seq: Option<Vec<SequenceHash>>,
    pub block_hashes: Option<Vec<LocalBlockHash>>,
    pub isl_tokens: usize,
    pub expected_output_tokens: Option<u32>,
    /// A session-affinity target resolved by the request host.
    ///
    /// The default selector treats an eligible target as exclusive. Custom policies receive the
    /// target as advisory context and may select another eligible worker.
    pub affinity_target: Option<WorkerAffinityTarget>,
    pub pinned_worker: Option<WorkerWithDpRank>,
    pub allowed_worker_ids: Option<HashSet<WorkerId>>,
    pub routing_constraints: RoutingConstraints,
    pub router_config_override: Option<RouterConfigOverride>,
    pub priority_jump: f64,
    pub strict_priority: u32,
    pub policy_class: Option<String>,
    pub session_context: Option<SessionContext>,
    pub overlap: OverlapSignals,
    pub kv_transfer_candidates: Option<KvTransferCandidates>,
    pub retain_kv_transfer_chain: bool,
    pub shared_cache_hits: Option<SharedCacheHits>,
}

/// Actor-owned admission request.
///
/// After enqueue, the caller retains only the response receiver while the
/// scheduler owns this request and its sender. Dropping the caller's selection
/// future closes that receiver, but cannot retract the request from the actor.
pub struct SchedulingRequest {
    // Request identity and payload.
    pub mode: ScheduleMode,
    pub token_seq: Option<Vec<SequenceHash>>,
    pub isl_tokens: usize,
    /// What the caller sent with the request: its expected output length and its two
    /// priorities. One value, so the [`RequestInfo`](dynamo_worker_selection::RequestInfo)
    /// of the selection request and of a dispatch head borrows it, and building either
    /// reads none of the three. The classifier's request holds a copy.
    pub caller_hints: CallerHints,

    // Routing constraints and request-level config.
    /// Affinity target with the same default-versus-custom policy semantics as
    /// [`ScheduleRequest::affinity_target`].
    pub affinity_target: Option<WorkerAffinityTarget>,
    pub pinned_worker: Option<WorkerWithDpRank>,
    pub allowed_worker_ids: Option<HashSet<WorkerId>>,
    pub routing_constraints: RoutingConstraints,
    pub router_config_override: Option<RouterConfigOverride>,
    pub track_prefill_tokens: bool,
    pub policy_class: Option<String>,
    pub session_context: Option<SessionContext>,

    // Overlap and cache signals.
    pub overlap: OverlapSignals,
    pub kv_transfer_candidates: Option<KvTransferCandidates>,
    pub retain_kv_transfer_chain: bool,
    pub shared_cache_hits: Option<SharedCacheHits>,

    // Load state computed during admission.
    pub worker_loads: FxHashMap<WorkerWithDpRank, WorkerLoadProjection>,

    /// Sender half of the admission ownership handoff. For tracked requests,
    /// the actor must book before sending and undo the booking if delivery fails.
    pub resp_tx:
        Option<tokio::sync::oneshot::Sender<Result<AdmittedSchedulingResponse, KvSchedulerError>>>,
}

#[derive(Clone, Copy)]
pub struct SchedulingContext<'a, C> {
    request: &'a SchedulingRequest,
    eligibility: RoutingEligibility<'a>,
    workers: &'a HashMap<WorkerId, C>,
}

impl<'a, C: WorkerConfigLike> SchedulingContext<'a, C> {
    pub fn new(request: &'a SchedulingRequest, workers: &'a HashMap<WorkerId, C>) -> Self {
        Self {
            request,
            eligibility: request.eligibility(),
            workers,
        }
    }

    pub(crate) fn with_eligibility(mut self, eligibility: RoutingEligibility<'a>) -> Self {
        self.eligibility = eligibility;
        self
    }

    pub fn best_cached_tokens(&self) -> usize {
        match self.eligibility.pinned_worker() {
            Some(worker) => self
                .eligibility
                .validate_worker_rank(self.workers, worker)
                .map_or(0, |_| self.request.effective_cached_tokens_for(worker)),
            None => self
                .request
                .overlap
                .effective_cached_tokens
                .iter()
                .filter(|(worker, _)| {
                    self.eligibility
                        .validate_worker_rank(self.workers, **worker)
                        .is_ok()
                })
                .map(|(_, cached_tokens)| *cached_tokens)
                .max()
                .unwrap_or(0),
        }
    }
}

impl SchedulingRequest {
    /// `worker`'s copy from `source`, with the local prefix the source was chosen against.
    pub(crate) fn kv_copy_source(
        &self,
        worker: WorkerWithDpRank,
        source: Option<KvTransferSourceChoice>,
    ) -> Option<KvCopySource> {
        source.map(|choice| {
            KvCopySource::new(
                worker,
                choice,
                self.transfer_local_prefix_blocks_for(worker),
            )
        })
    }

    #[inline]
    pub fn eligibility(&self) -> RoutingEligibility<'_> {
        self.eligibility_with_overloaded(None)
    }

    #[inline]
    pub fn eligibility_with_overloaded<'a>(
        &'a self,
        overloaded_worker_ids: Option<&'a HashSet<WorkerId>>,
    ) -> RoutingEligibility<'a> {
        RoutingEligibility::new(
            self.allowed_worker_ids.as_ref(),
            overloaded_worker_ids,
            self.pinned_worker,
            &self.routing_constraints,
        )
    }

    pub(crate) fn effective_cached_tokens_for(&self, worker: WorkerWithDpRank) -> usize {
        self.overlap
            .effective_cached_tokens
            .get(&worker)
            .copied()
            .unwrap_or(0)
    }

    pub(crate) fn raw_cached_tokens_for(&self, worker: WorkerWithDpRank, block_size: u32) -> usize {
        let tiers = &self.overlap.tier_overlap_blocks;
        let blocks = tiers
            .device
            .get(&worker)
            .copied()
            .unwrap_or(0)
            .saturating_add(tiers.host_pinned.get(&worker).copied().unwrap_or(0))
            .saturating_add(tiers.disk.get(&worker).copied().unwrap_or(0));
        blocks.saturating_mul(block_size as usize)
    }

    /// The prefix a KV fetch would extend on `worker`: its device and
    /// host-pinned overlap. Disk is not counted.
    pub(crate) fn transfer_local_prefix_blocks_for(&self, worker: WorkerWithDpRank) -> usize {
        let tiers = &self.overlap.tier_overlap_blocks;
        let device = tiers.device.get(&worker).copied().unwrap_or(0);
        let host_pinned = tiers.host_pinned.get(&worker).copied().unwrap_or(0);
        device.saturating_add(host_pinned)
    }

    /// Whether any rank reported per-tier overlap, so device overlap is read from the
    /// tier blocks rather than the effective estimate.
    pub(crate) fn has_tier_matches(&self) -> bool {
        let tiers = &self.overlap.tier_overlap_blocks;
        !tiers.device.is_empty() || !tiers.host_pinned.is_empty() || !tiers.disk.is_empty()
    }

    pub(crate) fn effective_overlap_blocks_for(&self, worker: WorkerWithDpRank) -> f64 {
        self.overlap
            .effective_overlap_blocks
            .get(&worker)
            .copied()
            .unwrap_or(0.0)
    }

    pub fn worker_load_for(&self, worker: WorkerWithDpRank) -> WorkerLoadProjection {
        self.worker_loads
            .get(&worker)
            .copied()
            .unwrap_or_else(|| self.unobserved_worker_load())
    }

    /// Load assumed for a configured worker that precedes its load projection. With no
    /// active-prefix evidence, count the full tracked request rather than treating its
    /// blocks as already present on that worker.
    pub(crate) fn unobserved_worker_load(&self) -> WorkerLoadProjection {
        WorkerLoadProjection {
            additional_active_blocks: self.token_seq.as_ref().map_or(0, Vec::len),
            ..Default::default()
        }
    }

    pub(crate) fn request_blocks(&self, block_size: u32) -> u64 {
        self.isl_tokens.div_ceil(block_size as usize) as u64
    }

    pub(crate) fn potential_decode_blocks_after_admission(
        &self,
        worker: WorkerWithDpRank,
        block_size: u32,
    ) -> usize {
        let request_blocks = self.request_blocks(block_size) as usize;
        let tracked_request_blocks = self.token_seq.as_ref().map_or(0, Vec::len);
        let untracked_request_blocks = request_blocks.saturating_sub(tracked_request_blocks);

        self.worker_load_for(worker)
            .potential_decode_blocks()
            .saturating_add(untracked_request_blocks)
    }

    pub(crate) fn response_is_closed(&self) -> bool {
        self.resp_tx.as_ref().is_none_or(|tx| tx.is_closed())
    }

    pub fn respond(
        &mut self,
        result: Result<AdmittedSchedulingResponse, KvSchedulerError>,
    ) -> bool {
        let Some(tx) = self.resp_tx.take() else {
            tracing::error!("respond called multiple times on same request");
            return false;
        };
        if tx.send(result).is_err() {
            tracing::debug!("requestor dropped scheduling response");
            return false;
        }
        true
    }
}

impl From<dynamo_worker_selection::SelectionFailure> for KvSchedulerError {
    fn from(failure: dynamo_worker_selection::SelectionFailure) -> Self {
        use dynamo_worker_selection::SelectionFailure;
        match failure {
            SelectionFailure::NoCandidates => Self::NoEndpoints,
            SelectionFailure::AllFiltered => Self::AllEligibleWorkersFiltered,
            SelectionFailure::Policy(error) => Self::WorkerSelectionPolicy(error),
        }
    }
}

impl From<dynamo_admission::UnknownPolicyClassError> for KvSchedulerError {
    fn from(error: dynamo_admission::UnknownPolicyClassError) -> Self {
        Self::UnknownPolicyClass(error.0)
    }
}

impl From<dynamo_admission::ClassificationError> for KvSchedulerError {
    fn from(error: dynamo_admission::ClassificationError) -> Self {
        use dynamo_admission::ClassificationError;
        match error {
            ClassificationError::Panicked(message) => Self::RequestClassifierPanicked(message),
            ClassificationError::Failed(error) => Self::RequestClassifierFailed(error),
            ClassificationError::DuplicateRequestId(id) => {
                Self::DuplicateClassificationRequestId(id)
            }
            ClassificationError::InvalidMetadata(message) => {
                Self::InvalidClassificationMetadata(message)
            }
            ClassificationError::LifecycleEnded(id) => Self::ClassificationLifecycleEnded(id),
            ClassificationError::Shutdown => Self::SubscriberShutdown,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request_with_decode_load(
        isl_tokens: usize,
        token_seq_blocks: Option<usize>,
        active_decode_blocks: usize,
        additional_active_blocks: usize,
        worker: WorkerWithDpRank,
    ) -> SchedulingRequest {
        let token_seq = token_seq_blocks.map(|blocks| (0..blocks as SequenceHash).collect());
        let mut worker_loads = FxHashMap::default();
        worker_loads.insert(
            worker,
            WorkerLoadProjection {
                active_decode_blocks,
                additional_active_blocks,
                ..Default::default()
            },
        );

        SchedulingRequest {
            mode: ScheduleMode::QueryOnly {
                request_id: Some("test".into()),
            },
            token_seq,
            isl_tokens,
            caller_hints: Default::default(),
            affinity_target: None,
            pinned_worker: None,
            allowed_worker_ids: None,
            routing_constraints: RoutingConstraints::default(),
            router_config_override: None,
            track_prefill_tokens: false,
            policy_class: None,
            session_context: None,
            overlap: OverlapSignals {
                tier_overlap_blocks: Default::default(),
                effective_overlap_blocks: Default::default(),
                effective_cached_tokens: Default::default(),
            },
            kv_transfer_candidates: None,
            retain_kv_transfer_chain: false,
            shared_cache_hits: None,
            worker_loads,
            resp_tx: None,
        }
    }

    #[test]
    fn potential_decode_blocks_after_admission_counts_only_untracked_request_blocks() {
        let worker = WorkerWithDpRank::new(0, 0);

        for (name, isl_tokens, token_seq_blocks, additional_active_blocks, expected) in [
            ("untracked", 32, None, 0, 102),
            ("tracked_no_overlap", 32, Some(2), 2, 102),
            ("tracked_full_active_overlap", 32, Some(2), 0, 100),
            ("tracked_partial_tail", 33, Some(2), 2, 103),
        ] {
            let request = request_with_decode_load(
                isl_tokens,
                token_seq_blocks,
                100,
                additional_active_blocks,
                worker,
            );

            assert_eq!(
                request.potential_decode_blocks_after_admission(worker, 16),
                expected,
                "{name}"
            );
        }
    }

    #[test]
    fn missing_worker_projection_counts_the_full_request() {
        let projected_worker = WorkerWithDpRank::new(0, 0);
        let new_worker = WorkerWithDpRank::new(1, 0);
        for (isl, tracked_blocks, expected) in [(32, None, 2), (32, Some(2), 2), (33, Some(2), 3)] {
            let request = request_with_decode_load(isl, tracked_blocks, 100, 0, projected_worker);
            assert_eq!(
                request.potential_decode_blocks_after_admission(new_worker, 16),
                expected
            );
        }
    }

    #[test]
    fn available_worker_ids_convert_each_set_once() {
        let source = Arc::new(ArcSwapOption::from_pointee(HashSet::from([1, 2])));
        let ids = AvailableWorkerIds::new({
            let source = Arc::clone(&source);
            Arc::new(move || source.load_full())
        });
        let first = ids.get().unwrap();
        assert_eq!(*first, WorkerIdSet::from_iter([1, 2]));
        assert!(Arc::ptr_eq(&first, &ids.get().unwrap()));

        source.store(Some(Arc::new(HashSet::from([3]))));
        assert_eq!(*ids.get().unwrap(), WorkerIdSet::from_iter([3]));

        source.store(None);
        assert!(ids.get().is_none());
    }

    #[test]
    fn request_eligibility_cannot_widen_availability_or_open_an_empty_answer() {
        let refresh: RequestEligibilityRefresh = Arc::new(|available| {
            assert_eq!(available.as_deref(), Some(&HashSet::from([1, 2])));
            Some(Arc::new(HashSet::from([2, 3])))
        });
        assert_eq!(
            *narrow_available_workers(Some(Arc::new(HashSet::from([1, 2]))), &refresh).unwrap(),
            WorkerIdSet::from_iter([2]),
        );
        let empty: RequestEligibilityRefresh = Arc::new(|_| Some(Arc::new(HashSet::new())));
        assert!(narrow_available_workers(None, &empty).unwrap().is_empty());
        let unchanged: RequestEligibilityRefresh = Arc::new(|_| None);
        assert_eq!(
            *narrow_available_workers(Some(Arc::new(HashSet::from([1]))), &unchanged).unwrap(),
            WorkerIdSet::from_iter([1]),
        );
    }
}
