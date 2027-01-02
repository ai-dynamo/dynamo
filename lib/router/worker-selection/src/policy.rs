// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::cell::RefCell;
use std::sync::Arc;

use crossbeam_queue::ArrayQueue;
use rustc_hash::FxHashSet;

use dynamo_router_protocol::WorkerType;
use dynamo_router_protocol::identity::RoutingPartitionRef;
use dynamo_router_protocol::worker::WorkerWithDpRank;

#[cfg(any(test, feature = "testing", feature = "bench"))]
use crate::DefaultWorkerPicker;
use crate::{
    HostedWorkerPicker, SelectionConfig, SelectionTrace, SelectionTraceRow, SelectionTraceSpec,
    WorkerSelectionPolicyError,
};

use crate::inputs::resolve_metric_rows;
use crate::runtime::RuntimePolicyState;
use crate::{
    CacheSnapshot, CandidateData, ScoredWorkerCandidate, WorkerCacheData, WorkerCacheInputs,
    WorkerCandidate, WorkerCandidates, WorkerCapacity, WorkerFilter, WorkerInfo, WorkerInputView,
    WorkerInputs, WorkerLoadInput, WorkerPicker, WorkerScorer, WorkerSelectionRequest,
};
use crate::{RuntimePolicyBuilder, RuntimePolicyConfig, RuntimePolicyError, RuntimePolicyUpdate};

/// What the kernel supplies for one selection: a walk over the eligible ranks, each
/// yielding its input columns on request.
///
/// A policy pulls rows through this rather than receiving a built table, so a policy with
/// filters asks a rank for its scorer columns only once its filters kept it, and the kernel
/// never needs to know which ranks a policy rejected. Everything is statically dispatched:
/// the walk, the rank, and the row it builds inline into the policy's scratch.
pub trait CandidateRowSource {
    /// Visit every eligible rank in turn, stopping when the visitor says so.
    fn visit_ranks<V: RankVisitor>(&self, visitor: &mut V);

    /// A rank's configured capacity, when a scorer or picker asks for its `WorkerInfo`
    /// after the walk.
    fn capacity(&self, worker: WorkerWithDpRank) -> WorkerCapacity;

    /// A rank's load after the actor's bookings, for prepared rows whose load was not
    /// filled or no longer holds.
    fn load(&self, worker: WorkerWithDpRank) -> WorkerLoadInput;
}

/// Receives each rank of a [`CandidateRowSource`] walk. The method is generic over the
/// rank so that the walk, the rank, and the rows it builds are monomorphized together.
pub trait RankVisitor {
    /// Visit one rank; return `true` to stop the walk.
    fn visit<R: CandidateRank>(&mut self, rank: &R) -> bool;
}

/// One eligible rank during a [`CandidateRowSource`] walk.
pub trait CandidateRank {
    fn worker(&self) -> WorkerWithDpRank;

    /// The rank's configured capacity.
    fn capacity(&self) -> WorkerCapacity;

    /// The rank's row holding exactly `inputs`. The preferred-taint and fetch columns are
    /// derived by the kernel from the request; the fetch column is `Some` only when the
    /// request carries transfer candidates.
    fn row(&self, inputs: WorkerInputs) -> CandidateData;
}

/// The row a policy picked, and what it learned about the rows that reached its picker.
#[derive(Debug)]
pub struct RowPick {
    pub worker: WorkerWithDpRank,
    /// The picked row's total cost.
    pub cost: f64,
    /// Highest `raw_cached_tokens` over the rows every filter kept.
    pub max_raw_cached_tokens: u32,
    /// The retained per-candidate costs, when a trace was requested.
    pub trace: Option<SelectionTrace>,
}

/// Why a policy picked no row. The kernel maps it onto its own error; a hosted picker
/// reports it directly.
#[derive(Debug, thiserror::Error)]
pub enum SelectionFailure {
    /// The source yielded no row.
    #[error("no candidate workers")]
    NoCandidates,
    /// Every row the source yielded was rejected by a policy filter.
    #[error("every eligible worker was rejected by a policy filter")]
    AllFiltered,
    /// A filter, scorer, or picker failed.
    #[error(transparent)]
    Policy(WorkerSelectionPolicyError),
}

impl From<WorkerSelectionPolicyError> for SelectionFailure {
    fn from(error: WorkerSelectionPolicyError) -> Self {
        Self::Policy(error)
    }
}

enum WorkerSelectionPolicyState {
    #[cfg(any(test, feature = "testing", feature = "bench"))]
    Reference(Box<SelectionConfig>, DefaultWorkerPicker),
    /// Policy-local state owned and called serially by one scheduler queue actor.
    Composed(RefCell<ComposedPolicyState>),
}

struct ComposedPolicyState {
    filters: Vec<(WorkerInputs, Box<dyn WorkerFilter>)>,
    scorers: Vec<(WorkerInputs, Box<dyn WorkerScorer>)>,
    picker: Box<dyn WorkerPicker>,
    filter_inputs: WorkerInputs,
    /// The scorers' declarations alone; a selection trace carries only these inputs.
    scorer_inputs: WorkerInputs,
    scorer_picker_inputs: WorkerInputs,
    picker_inputs: WorkerInputs,
    /// The picker's declaration before any stripping, which decides whether it can run hosted.
    picker_declared_inputs: WorkerInputs,
    unscored_candidates: Vec<CandidateData>,
    score_contributions: Vec<f64>,
    candidates: Vec<ScoredWorkerCandidate>,
    cache_inputs: Vec<WorkerCacheData>,
    load_inputs: Vec<WorkerLoadInput>,
    /// Each picker row's active request count, for adopted rows. Empty otherwise, and the
    /// picker's counts come from the source.
    active_request_inputs: Vec<u64>,
    /// Highest `raw_cached_tokens` over the rows pushed this selection.
    max_raw_cached_tokens: u32,
    /// Each candidate row's position in the lent pool snapshot, for scorers and a picker that
    /// declared WORKER_METRICS. Filled once per selection; empty until then.
    metric_rows: Vec<u32>,
    /// Row buffers selection is done with, for callers to prepare into next.
    row_buffers: Arc<ArrayQueue<Vec<CandidateData>>>,
}

/// Enough for the buffers in flight between callers and the actor to come back
/// without allocating, while bounding what an idle policy keeps.
const ROW_BUFFERS: usize = 64;

/// What a policy factory receives when the router builds a policy for one routing partition.
///
/// It describes the partition, not a request: the value filters, scorers, and pickers read
/// for each request is [`WorkerSelectionRequest`].
#[derive(Clone, Copy, Debug)]
pub struct WorkerSelectionPolicyContext<'a> {
    selection_config: &'a SelectionConfig,
    worker_type: WorkerType,
    partition: RoutingPartitionRef<'a>,
    pub(crate) pool_state: Option<&'a crate::host::PoolStateLink>,
}

impl<'a> WorkerSelectionPolicyContext<'a> {
    pub fn new(
        selection_config: &'a SelectionConfig,
        worker_type: WorkerType,
        partition: RoutingPartitionRef<'a>,
    ) -> Self {
        Self {
            selection_config,
            worker_type,
            partition,
            pool_state: None,
        }
    }

    /// The scoring and sampling settings of the model this partition serves. They can differ
    /// per model, because a worker's model card can replace the frontend's settings.
    pub fn selection_config(&self) -> &'a SelectionConfig {
        self.selection_config
    }

    /// The role of the workers the policy selects among.
    pub fn worker_type(&self) -> WorkerType {
        self.worker_type
    }

    /// The partition the policy is built for.
    pub fn partition(&self) -> RoutingPartitionRef<'a> {
        self.partition
    }
}

/// Native scorer/picker composition behind the kernel's `WorkerSelector`.
///
/// Routing hosts supply a policy factory. Both builtin and external policies compose
/// scorers and a picker through [`Self::new`], with optional filters through [`Self::new_with_filters`].
/// The kernel drives a policy through
/// [`WorkerSelectionPolicyHostExt::select_rows`](crate::host::WorkerSelectionPolicyHostExt::select_rows)
/// over the rows its
/// [`CandidateRowSource`] yields.
pub struct WorkerSelectionPolicy {
    worker_label: &'static str,
    state: WorkerSelectionPolicyState,
    exclusive_affinity: bool,
    runtime: Option<Box<RuntimePolicyState>>,
}

impl WorkerSelectionPolicy {
    /// Build a policy with no filters.
    ///
    /// `worker_label` identifies the worker pool in routing logs. A typed policy factory normally
    /// passes [`dynamo_router_protocol::WorkerType::as_str`]. Policy parameters belong to the
    /// supplied scorers and picker.
    pub fn new(
        worker_label: &'static str,
        scorers: Vec<Box<dyn WorkerScorer>>,
        picker: Box<dyn WorkerPicker>,
    ) -> Self {
        Self::new_with_filters(worker_label, Vec::new(), scorers, picker)
    }

    /// Build a policy from ordered filters, additive scorers, and one picker.
    ///
    /// `worker_label` identifies the worker pool in routing logs. A typed policy factory normally
    /// passes [`dynamo_router_protocol::WorkerType::as_str`]. Policy parameters belong to the
    /// supplied scorers and picker.
    pub fn new_with_filters(
        worker_label: &'static str,
        filters: Vec<Box<dyn WorkerFilter>>,
        scorers: Vec<Box<dyn WorkerScorer>>,
        picker: Box<dyn WorkerPicker>,
    ) -> Self {
        let picker_declared_inputs = picker.required_worker_inputs();
        // Fetch inputs are filled once every row is built, so only scorers receive them.
        let picker_inputs = picker_declared_inputs.without(WorkerInputs::KV_COPY);
        // Freeze each declaration once; callbacks must not inherit another component's access.
        // Active-request counts are a picker lookup, so filters and scorers never receive them.
        let filters: Vec<_> = filters
            .into_iter()
            .map(|filter| {
                (
                    filter.required_worker_inputs().without(
                        WorkerInputs::KV_COPY
                            | WorkerInputs::ACTIVE_REQUESTS
                            | WorkerInputs::DECODE_PROGRESS,
                    ),
                    filter,
                )
            })
            .collect();
        let scorers: Vec<_> = scorers
            .into_iter()
            .map(|scorer| {
                (
                    scorer
                        .required_worker_inputs()
                        .without(WorkerInputs::ACTIVE_REQUESTS | WorkerInputs::DECODE_PROGRESS),
                    scorer,
                )
            })
            .collect();
        let filter_inputs = filters
            .iter()
            .fold(WorkerInputs::NONE, |inputs, (required, _)| {
                inputs | *required
            });
        let scorer_inputs = scorers
            .iter()
            .fold(WorkerInputs::NONE, |inputs, (required, _)| {
                inputs | *required
            });
        let scorer_picker_inputs = scorer_inputs | picker_inputs;
        Self {
            worker_label,
            exclusive_affinity: false,
            runtime: None,
            state: WorkerSelectionPolicyState::Composed(RefCell::new(ComposedPolicyState {
                filters,
                scorers,
                picker,
                filter_inputs,
                scorer_inputs,
                scorer_picker_inputs,
                picker_inputs,
                picker_declared_inputs,
                unscored_candidates: Vec::new(),
                score_contributions: Vec::new(),
                candidates: Vec::new(),
                cache_inputs: Vec::new(),
                load_inputs: Vec::new(),
                active_request_inputs: Vec::new(),
                max_raw_cached_tokens: 0,
                metric_rows: Vec::new(),
                row_buffers: Arc::new(ArrayQueue::new(ROW_BUFFERS)),
            })),
        }
    }

    /// Ask the host to constrain selection to an eligible affinity target.
    /// Explicit request pins remain mandatory regardless of this option.
    pub fn with_exclusive_affinity(mut self, exclusive: bool) -> Self {
        self.exclusive_affinity = exclusive;
        self
    }

    /// Opt in to runtime parameter updates with a pure replacement builder.
    /// The initial parameters define the patchable keys and reset values. Replacements must
    /// require no new worker-input groups and preserve affinity behavior; queue and tracking state are retained.
    pub fn with_runtime_config(
        mut self,
        parameters: serde_json::Map<String, serde_json::Value>,
        builder: RuntimePolicyBuilder,
    ) -> Self {
        self.runtime = Some(Box::new(RuntimePolicyState::new(
            parameters,
            builder,
            self.required_worker_inputs(),
        )));
        self
    }

    /// Return the current complete parameters for this policy instance.
    pub fn runtime_config(&self) -> Result<RuntimePolicyConfig, RuntimePolicyError> {
        self.runtime
            .as_deref()
            .map(RuntimePolicyState::config)
            .ok_or(RuntimePolicyError::Unsupported)
    }

    /// Validate and replace the policy. Hosts must serialize this with selection.
    pub fn update_runtime_config(
        &mut self,
        update: RuntimePolicyUpdate,
    ) -> Result<RuntimePolicyConfig, RuntimePolicyError> {
        let runtime = self
            .runtime
            .as_ref()
            .ok_or(RuntimePolicyError::Unsupported)?;
        let (mut replacement, state) = runtime.prepare(update)?;
        // Hosts freeze these requirements when constructing their routing pipeline.
        if !runtime
            .available_inputs
            .contains(replacement.required_worker_inputs())
            || self.exclusive_affinity != replacement.exclusive_affinity
            || self.worker_label != replacement.worker_label
        {
            return Err(RuntimePolicyError::InvalidParameters(
                "replacement changes routing requirements".into(),
            ));
        }
        let response = state.config();
        replacement.runtime = Some(Box::new(state));
        *self = replacement;
        Ok(response)
    }

    /// The worker pool this policy names in routing logs.
    pub fn worker_label(&self) -> &'static str {
        self.worker_label
    }

    /// Optional worker data the policy's filters, scorers, and picker declared.
    pub fn required_worker_inputs(&self) -> WorkerInputs {
        match &self.state {
            #[cfg(any(test, feature = "testing", feature = "bench"))]
            WorkerSelectionPolicyState::Reference(..) => WorkerInputs::CACHE | WorkerInputs::LOAD,
            WorkerSelectionPolicyState::Composed(state) => {
                let state = state.borrow();
                state.filter_inputs | state.scorer_picker_inputs
            }
        }
    }

    /// Whether an eligible affinity target exclusively constrains worker selection.
    pub fn uses_exclusive_affinity_target(&self) -> bool {
        #[cfg(any(test, feature = "testing", feature = "bench"))]
        if matches!(&self.state, WorkerSelectionPolicyState::Reference(..)) {
            return true;
        }
        self.exclusive_affinity
    }

    /// Whether the policy can reject workers that routing eligibility accepts.
    ///
    /// The host measures affinity selections against the best eligible worker only when
    /// this is `false`, so cache metrics never count a worker the policy would reject.
    pub fn applies_worker_filters(&self) -> bool {
        match &self.state {
            #[cfg(any(test, feature = "testing", feature = "bench"))]
            WorkerSelectionPolicyState::Reference(..) => false,
            WorkerSelectionPolicyState::Composed(state) => !state.borrow().filters.is_empty(),
        }
    }

    fn can_run_hosted(&self) -> bool {
        if self.runtime.is_some() {
            return false;
        }
        match &self.state {
            #[cfg(any(test, feature = "testing", feature = "bench"))]
            WorkerSelectionPolicyState::Reference(..) => false,
            WorkerSelectionPolicyState::Composed(state) => {
                let state = state.borrow();
                state.filters.is_empty()
                    && state.scorers.is_empty()
                    && (WorkerInputs::ACTIVE_REQUESTS | WorkerInputs::DEVICE)
                        .contains(state.picker_declared_inputs)
            }
        }
    }

    /// Construct the native reference implementation for parity tests and benchmarks.
    ///
    /// `worker_label` selects the built-in scoring and logging contract. Typed hosts use
    /// [`dynamo_router_protocol::WorkerType::default_selector_label`] to preserve Dynamo's historical behavior.
    /// The kernel selects for it directly; `select_rows` reports a policy failure.
    #[cfg(any(test, feature = "testing", feature = "bench"))]
    pub fn reference(kv_router_config: SelectionConfig, worker_label: &'static str) -> Self {
        let picker = DefaultWorkerPicker::new();
        Self {
            worker_label,
            exclusive_affinity: false,
            runtime: None,
            state: WorkerSelectionPolicyState::Reference(Box::new(kv_router_config), picker),
        }
    }

    /// The reference implementation's config and picker, for the kernel to select with.
    #[cfg(any(test, feature = "testing", feature = "bench"))]
    pub fn reference_parts(&self) -> Option<(&SelectionConfig, &DefaultWorkerPicker)> {
        match &self.state {
            WorkerSelectionPolicyState::Reference(config, picker) => Some((config, picker)),
            WorkerSelectionPolicyState::Composed(_) => None,
        }
    }
}

impl crate::host::WorkerSelectionPolicyHostExt for WorkerSelectionPolicy {
    fn candidate_preparer(&self) -> Option<CandidatePreparer> {
        match &self.state {
            #[cfg(any(test, feature = "testing", feature = "bench"))]
            WorkerSelectionPolicyState::Reference(..) => None,
            WorkerSelectionPolicyState::Composed(state) => {
                let state = state.borrow();
                state.filters.is_empty().then(|| CandidatePreparer {
                    inputs: state.scorer_picker_inputs,
                    row_buffers: Arc::clone(&state.row_buffers),
                })
            }
        }
    }

    fn accepts_prepared(&self, prepared: &PreparedRows) -> bool {
        match &self.state {
            #[cfg(any(test, feature = "testing", feature = "bench"))]
            WorkerSelectionPolicyState::Reference(..) => false,
            WorkerSelectionPolicyState::Composed(state) => state.borrow().accepts(prepared),
        }
    }

    fn select_rows<S: CandidateRowSource>(
        &self,
        request: &WorkerSelectionRequest<'_>,
        source: &S,
        prepared: Option<PreparedRows>,
        trace: Option<SelectionTraceSpec>,
    ) -> Result<RowPick, SelectionFailure> {
        // With the reference policy compiled out the match has one arm; clippy then asks for a
        // `let`, which would not compile with it in.
        #[cfg_attr(
            not(any(test, feature = "testing", feature = "bench")),
            allow(clippy::infallible_destructuring_match)
        )]
        let state = match &self.state {
            #[cfg(any(test, feature = "testing", feature = "bench"))]
            WorkerSelectionPolicyState::Reference(..) => {
                return Err(WorkerSelectionPolicyError::failed(
                    "the reference policy selects through the kernel",
                )
                .into());
            }
            WorkerSelectionPolicyState::Composed(state) => state,
        };
        let mut state = state.borrow_mut();
        let cache_snapshot = request.cache_snapshot();
        let has_eligible_worker = match prepared {
            Some(prepared) => {
                // Whether any row is left once the kernel dropped full workers' rows.
                let has_eligible_worker = !prepared.rows.is_empty();
                state.adopt_prepared(request, &cache_snapshot, source, prepared)?;
                has_eligible_worker
            }
            None => state.collect_rows(request, &cache_snapshot, source)?,
        };
        state.pick(
            request,
            &cache_snapshot,
            source,
            self.worker_label,
            has_eligible_worker,
            trace,
        )
    }

    fn into_hosted_picker(self) -> Result<HostedWorkerPicker, Self> {
        if !self.can_run_hosted() {
            return Err(self);
        }
        #[cfg_attr(
            not(any(test, feature = "testing", feature = "bench")),
            allow(clippy::infallible_destructuring_match)
        )]
        let state = match self.state {
            #[cfg(any(test, feature = "testing", feature = "bench"))]
            WorkerSelectionPolicyState::Reference(..) => {
                unreachable!("can_run_hosted rejects the reference selector")
            }
            WorkerSelectionPolicyState::Composed(state) => state,
        };
        let ComposedPolicyState {
            picker,
            picker_inputs,
            ..
        } = state.into_inner();
        Ok(HostedWorkerPicker::new(picker, picker_inputs))
    }
}

#[inline(always)]
fn push_picker_candidate(
    candidate: &CandidateData,
    cost: f64,
    picker_inputs: WorkerInputs,
    candidates: &mut Vec<ScoredWorkerCandidate>,
    cache_inputs: &mut Vec<WorkerCacheData>,
    load_inputs: &mut Vec<WorkerLoadInput>,
) {
    candidates.push(ScoredWorkerCandidate {
        worker: candidate.worker,
        cost,
        preferred_taint_multiplier: if picker_inputs.contains(WorkerInputs::PREFERRED_TAINT) {
            candidate.preferred_taint_multiplier
        } else {
            None
        },
    });
    if picker_inputs.contains(WorkerInputs::CACHE) {
        cache_inputs.push(candidate.cache);
    }
    if picker_inputs.contains(WorkerInputs::LOAD) {
        load_inputs.push(candidate.load);
    }
}

impl ComposedPolicyState {
    fn accepts(&self, prepared: &PreparedRows) -> bool {
        self.filters.is_empty() && self.scorer_picker_inputs == prepared.inputs
    }

    fn clear(&mut self) {
        self.unscored_candidates.clear();
        self.candidates.clear();
        self.cache_inputs.clear();
        self.load_inputs.clear();
        self.active_request_inputs.clear();
        self.metric_rows.clear();
        self.max_raw_cached_tokens = 0;
    }

    // Keep row construction and storage together to avoid passing a full row through a call.
    #[inline(always)]
    fn push_candidate(&mut self, candidate: CandidateData) {
        // Build the picker's rows alongside the input snapshot. The scoring loop then only
        // writes costs, without growing vectors or copying optional columns across trait calls.
        push_picker_candidate(
            &candidate,
            0.0,
            self.picker_inputs,
            &mut self.candidates,
            &mut self.cache_inputs,
            &mut self.load_inputs,
        );
        // Count a rank toward the best eligible cached prefix once every filter has kept it.
        self.max_raw_cached_tokens = self.max_raw_cached_tokens.max(candidate.raw_cached_tokens);
        if !self.scorers.is_empty() {
            // Picker-only policies do not need a second copy of the worker inputs.
            self.unscored_candidates.push(candidate);
        }
    }

    /// Pull every eligible row, filter it, and score what the filters kept. Returns whether
    /// the source yielded any row, so an empty table is attributed to the filters or the source.
    fn collect_rows<S: CandidateRowSource>(
        &mut self,
        request: &WorkerSelectionRequest<'_>,
        cache_snapshot: &CacheSnapshot<'_>,
        source: &S,
    ) -> Result<bool, SelectionFailure> {
        self.clear();
        if self.filters.is_empty() {
            let inputs = self.scorer_picker_inputs;
            source.visit_ranks(&mut PushRows {
                state: self,
                inputs,
            });
            self.score_candidates(request, cache_snapshot, source)?;
            return Ok(!self.candidates.is_empty());
        }

        let filter_inputs = self.filter_inputs;
        let scorer_picker_inputs = self.scorer_picker_inputs;
        let mut visitor = FilterRows {
            state: self,
            request,
            cache_snapshot,
            filter_inputs,
            scorer_picker_inputs,
            additional_inputs: scorer_picker_inputs.without(filter_inputs),
            has_eligible_worker: false,
            error: None,
        };
        source.visit_ranks(&mut visitor);
        let FilterRows {
            has_eligible_worker,
            error,
            ..
        } = visitor;
        if let Some(error) = error {
            return Err(error.into());
        }
        self.score_candidates(request, cache_snapshot, source)?;
        Ok(has_eligible_worker)
    }

    /// Adopt prepared rows as the scorer rows, filling the loads that preparation left
    /// to selection, and score them.
    fn adopt_prepared<S: CandidateRowSource>(
        &mut self,
        request: &WorkerSelectionRequest<'_>,
        cache_snapshot: &CacheSnapshot<'_>,
        source: &S,
        mut prepared: PreparedRows,
    ) -> Result<(), SelectionFailure> {
        debug_assert!(self.accepts(&prepared));
        self.clear();
        // Adopt the prepared rows rather than copying them; the outgoing buffer goes back
        // to the pool when `prepared` drops.
        std::mem::swap(&mut self.unscored_candidates, &mut prepared.rows);
        let picker_counts = self.picker_inputs.contains(WorkerInputs::ACTIVE_REQUESTS);
        let needs_load = self.scorer_picker_inputs.contains(WorkerInputs::LOAD) || picker_counts;
        // Kept loads need only the ranks whose load changed since; otherwise every row.
        let fill_every_row = needs_load && prepared.stale_loads.is_none();
        let stale = prepared
            .stale_loads
            .as_ref()
            .filter(|stale| needs_load && !stale.is_empty());
        let Self {
            scorers,
            picker_inputs,
            unscored_candidates,
            candidates,
            cache_inputs,
            load_inputs,
            active_request_inputs,
            max_raw_cached_tokens,
            ..
        } = self;
        for row in unscored_candidates.iter_mut() {
            row.inputs = prepared.inputs;
            if fill_every_row || stale.is_some_and(|stale| stale.contains(&row.worker)) {
                row.load = source.load(row.worker);
            }
            *max_raw_cached_tokens = (*max_raw_cached_tokens).max(row.raw_cached_tokens);
            push_picker_candidate(
                row,
                0.0,
                *picker_inputs,
                candidates,
                cache_inputs,
                load_inputs,
            );
            if picker_counts {
                active_request_inputs.push(row.load.active_requests() as u64);
            }
        }
        if scorers.is_empty() {
            // Picker-only policies keep no scorer rows.
            unscored_candidates.clear();
        }
        self.score_candidates(request, cache_snapshot, source)
    }

    fn score_candidates<S: CandidateRowSource>(
        &mut self,
        request: &WorkerSelectionRequest<'_>,
        cache_snapshot: &CacheSnapshot<'_>,
        source: &S,
    ) -> Result<(), SelectionFailure> {
        let Self {
            scorers,
            unscored_candidates,
            score_contributions,
            candidates,
            scorer_picker_inputs,
            metric_rows,
            ..
        } = self;
        if unscored_candidates.is_empty() {
            return Ok(());
        }
        // Find each candidate's snapshot row once, so a scorer's metric read in the row loop
        // is an index. The picker reads the same rows.
        let cache_snapshot = &CacheSnapshot {
            shared_hits: cache_snapshot.shared_hits,
            has_tier_matches: cache_snapshot.has_tier_matches,
            resident_blocks: cache_snapshot.resident_blocks,
            pool_snapshot: cache_snapshot.pool_snapshot,
            metric_rows: match cache_snapshot.pool_snapshot {
                Some(pool) if scorer_picker_inputs.contains(WorkerInputs::WORKER_METRICS) => {
                    resolve_metric_rows(
                        metric_rows,
                        candidates.iter().map(|candidate| candidate.worker),
                        pool,
                    );
                    Some(metric_rows.as_slice())
                }
                _ => None,
            },
        };
        let unscored_candidates: &[CandidateData] = unscored_candidates;
        let info = |row: usize| {
            let worker = unscored_candidates[row].worker;
            WorkerInfo::new(worker, source.capacity(worker))
        };
        debug_assert_eq!(unscored_candidates.len(), candidates.len());
        score_contributions.resize(candidates.len(), f64::NAN);
        for (scorer_index, (inputs, scorer)) in scorers.iter().enumerate() {
            score_contributions.fill(f64::NAN);
            scorer.score(
                request,
                WorkerCandidates::new(unscored_candidates, *inputs, cache_snapshot, &info),
                score_contributions,
            )?;
            for (row, (contribution, scored)) in score_contributions
                .iter()
                .zip(candidates.iter_mut())
                .enumerate()
            {
                let cost = scored.cost + contribution;
                if !contribution.is_finite() || !cost.is_finite() {
                    return Err(
                        WorkerSelectionPolicyError::NonFiniteCost { scorer_index, row }.into(),
                    );
                }
                scored.cost = cost;
            }
        }
        Ok(())
    }

    fn pick<S: CandidateRowSource>(
        &mut self,
        request: &WorkerSelectionRequest<'_>,
        cache_snapshot: &CacheSnapshot<'_>,
        source: &S,
        worker_label: &'static str,
        has_eligible_worker: bool,
        trace: Option<SelectionTraceSpec>,
    ) -> Result<RowPick, SelectionFailure> {
        let Self {
            picker,
            scorer_inputs,
            picker_inputs,
            unscored_candidates: scored_rows,
            candidates,
            cache_inputs,
            load_inputs,
            active_request_inputs,
            max_raw_cached_tokens,
            metric_rows,
            ..
        } = self;
        let scored_rows: &[CandidateData] = scored_rows;
        if candidates.is_empty() {
            return Err(if has_eligible_worker {
                SelectionFailure::AllFiltered
            } else {
                SelectionFailure::NoCandidates
            });
        }
        debug_assert!(
            !picker_inputs.contains(WorkerInputs::CACHE) || cache_inputs.len() == candidates.len()
        );
        debug_assert!(
            !picker_inputs.contains(WorkerInputs::LOAD) || load_inputs.len() == candidates.len()
        );
        let candidates: &[ScoredWorkerCandidate] = candidates;
        let info = |row: usize| {
            let worker = candidates[row].worker;
            WorkerInfo::new(worker, source.capacity(worker))
        };
        debug_assert!(
            active_request_inputs.is_empty() || active_request_inputs.len() == candidates.len()
        );
        let active_request_inputs: &[u64] = active_request_inputs;
        // Adopted rows hold each count; otherwise the same projection and fallback as the
        // row's LOAD input, so the two agree.
        let active_requests = |row: usize| {
            active_request_inputs
                .get(row)
                .copied()
                .unwrap_or_else(|| source.load(candidates[row].worker).active_requests() as u64)
        };
        let picker_input = WorkerInputView::materialized(
            candidates,
            picker_inputs
                .contains(WorkerInputs::CACHE)
                .then_some(WorkerCacheInputs {
                    rows: cache_inputs,
                    snapshot: cache_snapshot,
                }),
            picker_inputs
                .contains(WorkerInputs::LOAD)
                .then_some(load_inputs.as_slice()),
            picker_inputs
                .contains(WorkerInputs::ACTIVE_REQUESTS)
                .then_some(&active_requests),
            &info,
            picker_inputs
                .contains(WorkerInputs::RESIDENT_BLOCKS)
                .then_some(cache_snapshot.resident_blocks)
                .flatten(),
        );
        let pool_snapshot = picker_inputs
            .contains(WorkerInputs::WORKER_METRICS)
            .then_some(cache_snapshot.pool_snapshot)
            .flatten();
        if let Some(pool) = pool_snapshot
            && metric_rows.len() != candidates.len()
        {
            // No scorer ran to resolve the rows.
            resolve_metric_rows(
                metric_rows,
                candidates.iter().map(|candidate| candidate.worker),
                pool,
            );
        }
        let picker_input = picker_input
            .with_decode_progress(
                picker_inputs
                    .contains(WorkerInputs::DECODE_PROGRESS)
                    .then_some(request.decode_progress)
                    .flatten(),
            )
            .with_pool_snapshot(pool_snapshot, pool_snapshot.map(|_| metric_rows.as_slice()));
        let row = picker.pick(request, picker_input)?;
        let Some(candidate) = candidates.get(row) else {
            return Err(WorkerSelectionPolicyError::InvalidPickerRow {
                row,
                candidate_count: candidates.len(),
            }
            .into());
        };
        let info = request.info();
        log_scored_candidates(info.request_id(), worker_label, candidates, row);
        let trace = trace.map(|spec| {
            build_selection_trace(
                candidates,
                scored_rows,
                *scorer_inputs,
                request.tracks_prefill_tokens(),
                row,
                info.pinned_worker().is_some(),
                spec,
            )
        });
        Ok(RowPick {
            worker: candidate.worker,
            cost: candidate.cost,
            max_raw_cached_tokens: *max_raw_cached_tokens,
            trace,
        })
    }
}

/// Pushes every rank's row at the scorer and picker inputs: the filter-less walk.
struct PushRows<'s> {
    state: &'s mut ComposedPolicyState,
    inputs: WorkerInputs,
}

impl RankVisitor for PushRows<'_> {
    #[inline(always)]
    fn visit<R: CandidateRank>(&mut self, rank: &R) -> bool {
        self.state.push_candidate(rank.row(self.inputs));
        false
    }
}

/// Runs the filters on each rank and pushes the kept ranks' rows. A rank yields only
/// what the filters asked for until the filters keep it, so a rejected rank never
/// materializes scorer inputs.
struct FilterRows<'s, 'c> {
    state: &'s mut ComposedPolicyState,
    request: &'s WorkerSelectionRequest<'c>,
    cache_snapshot: &'s CacheSnapshot<'c>,
    filter_inputs: WorkerInputs,
    scorer_picker_inputs: WorkerInputs,
    additional_inputs: WorkerInputs,
    has_eligible_worker: bool,
    error: Option<WorkerSelectionPolicyError>,
}

impl RankVisitor for FilterRows<'_, '_> {
    #[inline(always)]
    fn visit<R: CandidateRank>(&mut self, rank: &R) -> bool {
        self.has_eligible_worker = true;
        let filter_candidate = rank.row(self.filter_inputs);
        let info = |_: usize| WorkerInfo::new(filter_candidate.worker, rank.capacity());
        for (inputs, filter) in &self.state.filters {
            match filter.keep(
                self.request,
                WorkerCandidate::new(&filter_candidate, *inputs, self.cache_snapshot, &info),
            ) {
                Ok(true) => {}
                Ok(false) => return false,
                Err(policy_error) => {
                    self.error = Some(policy_error);
                    return true;
                }
            }
        }
        let additional = rank.row(self.additional_inputs);
        let candidate = filter_candidate.with_inputs_from(&additional, self.scorer_picker_inputs);
        self.state.push_candidate(candidate);
        false
    }
}

/// Builds a [`WorkerSelectionPolicy`]'s candidate rows before the request reaches
/// the scheduler actor.
///
/// Rows hold every eligible rank's cache, preferred-taint, and fetch inputs, which
/// depend only on the request and worker configuration. Load inputs depend on the
/// actor's earlier bookings: the caller may fill them from its own projection
/// ([`PreparedRows::fill_loads`]), and selection fills every row that does not hold for.
#[derive(Clone)]
pub struct CandidatePreparer {
    inputs: WorkerInputs,
    row_buffers: Arc<ArrayQueue<Vec<CandidateData>>>,
}

/// Rows a [`CandidatePreparer`] built, in a buffer that returns to the policy's pool.
pub struct PreparedRows {
    inputs: WorkerInputs,
    rows: Vec<CandidateData>,
    row_buffers: Arc<ArrayQueue<Vec<CandidateData>>>,
    /// The ranks whose filled load selection reads again. `None` until
    /// [`Self::keep_filled_loads`], and selection fills every row.
    stale_loads: Option<FxHashSet<WorkerWithDpRank>>,
}

impl Drop for PreparedRows {
    fn drop(&mut self) {
        // Back to the pool for the next preparation; a full pool drops it instead.
        if self.rows.capacity() > 0 {
            let _ = self.row_buffers.push(std::mem::take(&mut self.rows));
        }
    }
}

impl CandidatePreparer {
    /// The columns the policy reads. Rows are built without `LOAD`.
    pub fn inputs(&self) -> WorkerInputs {
        self.inputs
    }

    /// Build rows into a pooled buffer. `build` receives the columns to fill now, every
    /// declared input but `LOAD`, and pushes one row per eligible rank. `capacity_hint`
    /// sizes a fresh buffer when the pool is empty. Returns `None` when no row was built,
    /// so that selection reports why.
    pub fn prepare_with(
        &self,
        capacity_hint: usize,
        build: impl FnOnce(WorkerInputs, &mut Vec<CandidateData>),
    ) -> Option<PreparedRows> {
        let mut rows = self
            .row_buffers
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(capacity_hint));
        rows.clear();
        build(self.inputs.without(WorkerInputs::LOAD), &mut rows);
        if rows.is_empty() {
            return None;
        }
        Some(PreparedRows {
            inputs: self.inputs,
            rows,
            row_buffers: Arc::clone(&self.row_buffers),
            stale_loads: None,
        })
    }
}

impl PreparedRows {
    /// The columns the rows will hold once `LOAD` is filled.
    pub fn inputs(&self) -> WorkerInputs {
        self.inputs
    }

    /// The rows, holding every declared column; `LOAD` only after [`Self::fill_loads`].
    pub fn rows(&self) -> &[CandidateData] {
        &self.rows
    }

    /// Fill each row's load from `load` ahead of selection, for a policy that reads `LOAD`
    /// rows or active request counts. Selection reads the fills only after
    /// [`Self::keep_filled_loads`]; otherwise it fills every row from its source.
    pub fn fill_loads(&mut self, mut load: impl FnMut(WorkerWithDpRank) -> WorkerLoadInput) {
        if !self.inputs.contains(WorkerInputs::LOAD)
            && !self.inputs.contains(WorkerInputs::ACTIVE_REQUESTS)
        {
            return;
        }
        for row in &mut self.rows {
            row.load = load(row.worker);
        }
    }

    /// The selection source's loads are those [`Self::fill_loads`] read, with the `stale`
    /// ranks read again since: selection fills only their rows.
    pub fn keep_filled_loads(&mut self, stale: &[WorkerWithDpRank]) {
        self.stale_loads = Some(stale.iter().copied().collect());
    }

    /// Drop the rows `keep` refuses, keeping the rest in order: the kernel removes the rows of
    /// workers whose every rank is past the reject thresholds at selection, after the rows
    /// were built. A policy recounts the best eligible cached prefix from the rows it adopts.
    pub fn retain(&mut self, keep: impl FnMut(&CandidateData) -> bool) {
        self.rows.retain(keep);
    }
}

/// Copy the retained candidate costs out of the policy's scratch rows in one pass.
///
/// Keeps every candidate when `spec.top_k` is zero or not below the candidate count;
/// otherwise the `top_k` lowest-cost rows plus the selected row when it is not among
/// them. Rows are unordered: this runs on the scheduler actor, so sorting is left to
/// the trace emitter on the routing task.
///
/// `scored_rows` are the scorer rows in candidate order; a picker-only policy keeps none,
/// and its trace rows carry no cache or load inputs. A row carries an input only when
/// `scorer_inputs` holds it: the rows also hold the picker's inputs, which the trace omits.
/// Prefill tokens are recorded only for a request that tracks them: without that (the
/// decode pass of disaggregated serving), the default scorer reads decode load instead.
fn build_selection_trace(
    candidates: &[ScoredWorkerCandidate],
    scored_rows: &[CandidateData],
    scorer_inputs: WorkerInputs,
    tracks_prefill_tokens: bool,
    selected_row: usize,
    pinned: bool,
    spec: SelectionTraceSpec,
) -> SelectionTrace {
    let candidate_count = candidates.len();
    let aligned = scored_rows.len() == candidate_count;
    let reads_cache = aligned && scorer_inputs.contains(WorkerInputs::CACHE);
    let reads_prefill =
        aligned && tracks_prefill_tokens && scorer_inputs.contains(WorkerInputs::LOAD);
    let row_of = |index: usize| {
        let candidate = &candidates[index];
        SelectionTraceRow {
            worker: candidate.worker,
            cost: candidate.cost,
            overlap_blocks: reads_cache.then(|| scored_rows[index].cache.effective_overlap_blocks),
            active_prefill_tokens: (reads_prefill && scored_rows[index].load.available)
                .then(|| scored_rows[index].load.active_prefill_tokens as u64),
        }
    };
    let rows = if spec.top_k == 0 || spec.top_k >= candidate_count {
        (0..candidate_count).map(row_of).collect()
    } else {
        let mut rows: Vec<SelectionTraceRow> = Vec::with_capacity(spec.top_k + 1);
        // Index into `rows` of the costliest retained row.
        let mut costliest = 0;
        for (candidate_index, candidate) in candidates.iter().enumerate() {
            if rows.len() < spec.top_k {
                if rows.is_empty() || candidate.cost > rows[costliest].cost {
                    costliest = rows.len();
                }
                rows.push(row_of(candidate_index));
            } else if candidate.cost < rows[costliest].cost {
                rows[costliest] = row_of(candidate_index);
                for (index, row) in rows.iter().enumerate() {
                    if row.cost > rows[costliest].cost {
                        costliest = index;
                    }
                }
            }
        }
        let selected = &candidates[selected_row];
        if !rows.iter().any(|row| row.worker == selected.worker) {
            rows.push(row_of(selected_row));
        }
        rows
    };
    SelectionTrace {
        candidate_count,
        pinned,
        rows,
    }
}

/// Log every scored candidate at TRACE, one row per worker and rank, stamped with
/// `request_id` and `worker_type` because the scheduler actor task has no request span.
fn log_scored_candidates(
    request_id: Option<&str>,
    worker_type: &'static str,
    candidates: &[ScoredWorkerCandidate],
    selected_row: usize,
) {
    if !tracing::enabled!(tracing::Level::TRACE) {
        return;
    }
    let request_id = request_id.unwrap_or("-");
    for (row, candidate) in candidates.iter().enumerate() {
        tracing::trace!(
            request_id,
            worker_type,
            worker_id = candidate.worker.worker_id,
            dp_rank = candidate.worker.dp_rank,
            cost = candidate.cost,
            selected = row == selected_row,
            "Scored worker candidate"
        );
    }
}

#[cfg(test)]
mod selection_trace_tests {
    use super::*;

    fn candidates(costs: &[f64]) -> Vec<ScoredWorkerCandidate> {
        costs
            .iter()
            .enumerate()
            .map(|(id, cost)| ScoredWorkerCandidate {
                worker: WorkerWithDpRank::from_worker_id(id as u64),
                cost: *cost,
                preferred_taint_multiplier: None,
            })
            .collect()
    }

    fn cost_only_trace(
        rows: &[ScoredWorkerCandidate],
        selected_row: usize,
        pinned: bool,
        top_k: usize,
    ) -> SelectionTrace {
        let spec = SelectionTraceSpec { top_k };
        build_selection_trace(
            rows,
            &[],
            WorkerInputs::NONE,
            true,
            selected_row,
            pinned,
            spec,
        )
    }

    fn worker_ids_by_cost(trace: &SelectionTrace) -> Vec<u64> {
        let mut rows = trace.rows.clone();
        rows.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        rows.iter().map(|row| row.worker.worker_id).collect()
    }

    #[test]
    fn zero_top_k_keeps_every_candidate() {
        let rows = candidates(&[3.0, 1.0, 2.0]);
        let trace = cost_only_trace(&rows, 2, false, 0);
        assert_eq!(trace.candidate_count, 3);
        assert_eq!(worker_ids_by_cost(&trace), vec![1, 2, 0]);
        assert!(!trace.pinned);
    }

    #[test]
    fn top_k_keeps_lowest_costs_and_appends_selected_row() {
        let rows = candidates(&[5.0, 1.0, 4.0, 2.0, 3.0, 0.5]);
        // Selected row 0 costs 5.0, the worst candidate: it is appended after the three cheapest.
        let trace = cost_only_trace(&rows, 0, true, 3);
        assert_eq!(trace.candidate_count, 6);
        assert_eq!(worker_ids_by_cost(&trace), vec![5, 1, 3, 0]);
        assert!(trace.pinned);

        // Selected row already among the cheapest: nothing is appended.
        let trace = cost_only_trace(&rows, 1, false, 3);
        assert_eq!(worker_ids_by_cost(&trace), vec![5, 1, 3]);
    }

    #[test]
    fn top_k_at_or_above_candidate_count_keeps_everything() {
        let rows = candidates(&[2.0, 1.0]);
        let trace = cost_only_trace(&rows, 0, false, 8);
        assert_eq!(worker_ids_by_cost(&trace), vec![1, 0]);
    }

    /// `prefill` is `None` when the host had no load projection for the worker.
    fn scored_row(worker_id: u64, overlap: f64, prefill: Option<usize>) -> CandidateData {
        CandidateData {
            worker: WorkerWithDpRank::from_worker_id(worker_id),
            inputs: WorkerInputs::CACHE | WorkerInputs::LOAD,
            raw_cached_tokens: 0,
            cache: WorkerCacheData {
                effective_overlap_blocks: overlap,
                ..Default::default()
            },
            load: WorkerLoadInput {
                available: prefill.is_some(),
                active_prefill_tokens: prefill.unwrap_or_default(),
                ..Default::default()
            },
            transfer: None,
            preferred_taint_multiplier: None,
            dp_size: 0,
        }
    }

    #[test]
    fn retained_rows_carry_the_inputs_the_scorers_read() {
        let rows = candidates(&[3.0, 1.0, 2.0]);
        let inputs = WorkerInputs::CACHE | WorkerInputs::LOAD;
        let scored = [
            scored_row(0, 7.0, Some(100)),
            scored_row(1, 0.0, Some(0)),
            scored_row(2, 4.5, None),
        ];
        // Keep the cheapest row plus the selected row 0, the one with the most overlap.
        let trace = build_selection_trace(
            &rows,
            &scored,
            inputs,
            true,
            0,
            false,
            SelectionTraceSpec { top_k: 1 },
        );
        let mut retained = trace.rows.clone();
        retained.sort_by_key(|row| row.worker.worker_id);
        assert_eq!(
            retained
                .iter()
                .map(|row| (
                    row.worker.worker_id,
                    row.overlap_blocks,
                    row.active_prefill_tokens
                ))
                .collect::<Vec<_>>(),
            vec![(0, Some(7.0), Some(100)), (1, Some(0.0), Some(0))]
        );

        let trace = build_selection_trace(
            &rows,
            &scored,
            inputs,
            true,
            1,
            false,
            SelectionTraceSpec { top_k: 0 },
        );
        let row_2 = trace
            .rows
            .iter()
            .find(|row| row.worker.worker_id == 2)
            .unwrap();
        // Row 2's load was not observed, which is not zero load.
        assert_eq!(
            (row_2.overlap_blocks, row_2.active_prefill_tokens),
            (Some(4.5), None)
        );
    }

    #[test]
    fn requests_without_prefill_tracking_omit_prefill_tokens() {
        let rows = candidates(&[2.0, 1.0]);
        let scored = [scored_row(0, 7.0, Some(100)), scored_row(1, 0.0, Some(0))];
        let trace = build_selection_trace(
            &rows,
            &scored,
            WorkerInputs::CACHE | WorkerInputs::LOAD,
            false,
            1,
            false,
            SelectionTraceSpec { top_k: 0 },
        );
        assert!(
            trace
                .rows
                .iter()
                .all(|row| row.overlap_blocks.is_some() && row.active_prefill_tokens.is_none())
        );
    }

    #[test]
    fn picker_only_policies_trace_costs_without_inputs() {
        let rows = candidates(&[2.0, 1.0]);
        let trace = cost_only_trace(&rows, 1, false, 0);
        assert!(
            trace
                .rows
                .iter()
                .all(|row| row.overlap_blocks.is_none() && row.active_prefill_tokens.is_none())
        );
    }

    #[test]
    fn top_k_pass_tracks_the_costliest_retained_row() {
        // Descending costs force a replacement on every candidate after the first k.
        let rows = candidates(&[9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0]);
        let trace = cost_only_trace(&rows, 6, false, 2);
        assert_eq!(worker_ids_by_cost(&trace), vec![6, 5]);
    }
}

/// The stage over a table that stands in for the kernel: no request, eligibility, or
/// worker configuration in sight.
#[cfg(test)]
mod row_source_tests {
    use super::*;
    use crate::host::{
        CallerHints, WorkerSelectionPolicyHostExt, WorkerSelectionRequestHostExt, request_info,
    };
    use crate::{WorkerCacheData, WorkerCapacity};
    use rustc_hash::FxHashMap;
    use std::cell::Cell;

    struct Rank {
        worker: WorkerWithDpRank,
        raw_cached_tokens: u32,
        device_overlap_blocks: f64,
        capacity: WorkerCapacity,
    }

    struct Table {
        ranks: Vec<Rank>,
        loads: FxHashMap<WorkerWithDpRank, WorkerLoadInput>,
        rows_built: Cell<usize>,
    }

    impl Table {
        fn new(ranks: Vec<Rank>) -> Self {
            Self {
                ranks,
                loads: FxHashMap::default(),
                rows_built: Cell::new(0),
            }
        }

        fn row_of(&self, rank: &Rank, inputs: WorkerInputs) -> CandidateData {
            self.rows_built.set(self.rows_built.get() + 1);
            CandidateData {
                worker: rank.worker,
                inputs,
                raw_cached_tokens: rank.raw_cached_tokens,
                cache: if inputs.contains(WorkerInputs::CACHE) {
                    WorkerCacheData {
                        device_overlap_blocks: rank.device_overlap_blocks,
                        ..Default::default()
                    }
                } else {
                    WorkerCacheData::default()
                },
                load: if inputs.contains(WorkerInputs::LOAD) {
                    self.load(rank.worker)
                } else {
                    WorkerLoadInput::default()
                },
                transfer: None,
                preferred_taint_multiplier: None,
                dp_size: 0,
            }
        }
    }

    struct TableRank<'r> {
        table: &'r Table,
        rank: &'r Rank,
    }

    impl CandidateRank for TableRank<'_> {
        fn worker(&self) -> WorkerWithDpRank {
            self.rank.worker
        }

        fn capacity(&self) -> WorkerCapacity {
            self.rank.capacity
        }

        fn row(&self, inputs: WorkerInputs) -> CandidateData {
            self.table.row_of(self.rank, inputs)
        }
    }

    impl CandidateRowSource for Table {
        fn visit_ranks<V: RankVisitor>(&self, visitor: &mut V) {
            for rank in &self.ranks {
                if visitor.visit(&TableRank { table: self, rank }) {
                    return;
                }
            }
        }

        fn capacity(&self, worker: WorkerWithDpRank) -> WorkerCapacity {
            self.ranks
                .iter()
                .find(|rank| rank.worker == worker)
                .map_or_else(WorkerCapacity::default, |rank| rank.capacity)
        }

        fn load(&self, worker: WorkerWithDpRank) -> WorkerLoadInput {
            self.loads.get(&worker).copied().unwrap_or_default()
        }
    }

    /// Collects every rank's row at `inputs`, as the kernel's preparer does.
    struct CollectRows<'v> {
        inputs: WorkerInputs,
        rows: &'v mut Vec<CandidateData>,
    }

    impl RankVisitor for CollectRows<'_> {
        fn visit<R: CandidateRank>(&mut self, rank: &R) -> bool {
            self.rows.push(rank.row(self.inputs));
            false
        }
    }

    fn request() -> WorkerSelectionRequest<'static> {
        request_tracking_prefill(true)
    }

    fn request_tracking_prefill(tracks_prefill_tokens: bool) -> WorkerSelectionRequest<'static> {
        let request = WorkerSelectionRequest::new(
            request_info(Some("stage"), 64, None, None, &CallerHints::NONE),
            16,
        )
        .with_prefill_tracking(tracks_prefill_tokens)
        .with_tier_matches(true);
        assert_eq!(request.request_blocks(), 4);
        request
    }

    fn rank(worker_id: u64, raw_cached_tokens: u32, device_overlap_blocks: f64) -> Rank {
        Rank {
            worker: WorkerWithDpRank::from_worker_id(worker_id),
            raw_cached_tokens,
            device_overlap_blocks,
            capacity: WorkerCapacity::new(Some(8192), Some(1024 + worker_id)),
        }
    }

    struct RejectWorker(WorkerWithDpRank);

    impl WorkerFilter for RejectWorker {
        fn keep(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            candidate: WorkerCandidate<'_>,
        ) -> Result<bool, WorkerSelectionPolicyError> {
            // A filter that declared nothing sees no columns.
            assert!(candidate.cache().is_none());
            assert!(candidate.load().is_none());
            Ok(candidate.worker() != self.0)
        }
    }

    struct DeviceOverlapScorer;

    impl WorkerScorer for DeviceOverlapScorer {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::CACHE
        }

        fn score(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            candidates: WorkerCandidates<'_>,
            costs: &mut [f64],
        ) -> Result<(), WorkerSelectionPolicyError> {
            for (candidate, cost) in candidates.iter().zip(costs) {
                *cost = -candidate.cache().unwrap().device_overlap_blocks();
            }
            Ok(())
        }
    }

    struct LowestCostPicker;

    impl WorkerPicker for LowestCostPicker {
        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            input
                .candidates()
                .iter()
                .enumerate()
                .min_by(|(_, left), (_, right)| left.cost().total_cmp(&right.cost()))
                .map(|(row, _)| row)
                .ok_or_else(|| WorkerSelectionPolicyError::failed("no candidates"))
        }
    }

    #[test]
    fn empty_and_filtered_tables_are_distinct_failures() {
        let policy = WorkerSelectionPolicy::new_with_filters(
            "test",
            vec![Box::new(RejectWorker(WorkerWithDpRank::from_worker_id(0)))],
            vec![Box::new(DeviceOverlapScorer)],
            Box::new(LowestCostPicker),
        );

        let empty = Table::new(Vec::new());
        assert!(matches!(
            policy.select_rows(&request(), &empty, None, None),
            Err(SelectionFailure::NoCandidates)
        ));

        let rejected = Table::new(vec![rank(0, 96, 6.0)]);
        assert!(matches!(
            policy.select_rows(&request(), &rejected, None, None),
            Err(SelectionFailure::AllFiltered)
        ));
        // The rejected rank was built once, at the filter's inputs, and never again.
        assert_eq!(rejected.rows_built.get(), 1);
    }

    #[test]
    fn kept_rows_alone_reach_scorers_and_the_reuse_maximum() {
        let rejected = WorkerWithDpRank::from_worker_id(0);
        let policy = WorkerSelectionPolicy::new_with_filters(
            "test",
            vec![Box::new(RejectWorker(rejected))],
            vec![Box::new(DeviceOverlapScorer)],
            Box::new(LowestCostPicker),
        );
        let table = Table::new(vec![rank(0, 96, 6.0), rank(1, 16, 1.0), rank(2, 32, 2.0)]);

        let pick = policy
            .select_rows(
                &request(),
                &table,
                None,
                Some(SelectionTraceSpec { top_k: 0 }),
            )
            .unwrap();

        assert_eq!(pick.worker, WorkerWithDpRank::from_worker_id(2));
        assert_eq!(pick.cost, -2.0);
        // The rejected rank's 96 tokens do not count as available reuse.
        assert_eq!(pick.max_raw_cached_tokens, 32);
        let trace = pick.trace.unwrap();
        assert_eq!(trace.candidate_count, 2);
        assert!(!trace.pinned);
        // Three filter rows plus one additional row per kept rank.
        assert_eq!(table.rows_built.get(), 5);
    }

    #[test]
    fn prepared_rows_take_their_load_from_the_source_at_selection() {
        struct LeastLoaded;

        impl WorkerPicker for LeastLoaded {
            fn required_worker_inputs(&self) -> WorkerInputs {
                WorkerInputs::LOAD
            }

            fn pick(
                &self,
                _request: &WorkerSelectionRequest<'_>,
                input: WorkerInputView<'_>,
            ) -> Result<usize, WorkerSelectionPolicyError> {
                let loads = input.load().expect("declared load inputs");
                Ok(loads
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, load)| load.active_decode_blocks())
                    .map(|(row, _)| row)
                    .unwrap())
            }
        }

        let policy = WorkerSelectionPolicy::new(
            "test",
            vec![Box::new(DeviceOverlapScorer)],
            Box::new(LeastLoaded),
        );
        let preparer = policy
            .candidate_preparer()
            .expect("filter-less policies prepare");
        assert_eq!(preparer.inputs(), WorkerInputs::CACHE | WorkerInputs::LOAD);
        let mut table = Table::new(vec![rank(0, 0, 1.0), rank(1, 0, 1.0)]);
        let prepared = preparer
            .prepare_with(table.ranks.len(), |inputs, rows| {
                assert_eq!(inputs, WorkerInputs::CACHE);
                table.visit_ranks(&mut CollectRows { inputs, rows });
            })
            .unwrap();
        assert!(policy.accepts_prepared(&prepared));
        assert_eq!(prepared.rows().len(), 2);
        // Bookings land after preparation; selection must read them.
        table.loads.insert(
            WorkerWithDpRank::from_worker_id(0),
            WorkerLoadInput {
                available: true,
                active_decode_blocks: 9,
                ..Default::default()
            },
        );
        table.loads.insert(
            WorkerWithDpRank::from_worker_id(1),
            WorkerLoadInput {
                available: true,
                active_decode_blocks: 2,
                ..Default::default()
            },
        );
        let rows_before = table.rows_built.get();

        let pick = policy
            .select_rows(&request(), &table, Some(prepared), None)
            .unwrap();

        assert_eq!(pick.worker, WorkerWithDpRank::from_worker_id(1));
        // Prepared rows are adopted, not rebuilt.
        assert_eq!(table.rows_built.get(), rows_before);

        let filtered = WorkerSelectionPolicy::new_with_filters(
            "test",
            vec![Box::new(RejectWorker(WorkerWithDpRank::from_worker_id(0)))],
            Vec::new(),
            Box::new(LeastLoaded),
        );
        assert!(filtered.candidate_preparer().is_none());
    }

    #[test]
    fn decode_progress_reads_are_lazy_and_scoped_to_the_declaring_picker() {
        use crate::experimental::decode_progress::{
            DECODE_PROGRESS, DecodeProgress, DecodeProgressByRow, PartialDecodeProgress,
        };
        use crate::host::DecodeProgressSource;

        #[derive(Default)]
        struct RecordingSource {
            calls: RefCell<Vec<(&'static str, WorkerWithDpRank)>>,
        }

        impl DecodeProgressSource for RecordingSource {
            fn complete(&self, worker: WorkerWithDpRank) -> Option<DecodeProgress> {
                self.calls.borrow_mut().push(("complete", worker));
                None
            }

            fn partial(&self, worker: WorkerWithDpRank) -> Option<PartialDecodeProgress> {
                self.calls.borrow_mut().push(("partial", worker));
                None
            }
        }

        struct DeclaresProgress;
        impl WorkerFilter for DeclaresProgress {
            fn required_worker_inputs(&self) -> WorkerInputs {
                DECODE_PROGRESS
            }

            fn keep(
                &self,
                _request: &WorkerSelectionRequest<'_>,
                _candidate: WorkerCandidate<'_>,
            ) -> Result<bool, WorkerSelectionPolicyError> {
                Ok(true)
            }
        }
        impl WorkerScorer for DeclaresProgress {
            fn required_worker_inputs(&self) -> WorkerInputs {
                DECODE_PROGRESS
            }

            fn score(
                &self,
                _request: &WorkerSelectionRequest<'_>,
                _candidates: WorkerCandidates<'_>,
                costs: &mut [f64],
            ) -> Result<(), WorkerSelectionPolicyError> {
                costs.fill(0.0);
                Ok(())
            }
        }

        struct ProgressPicker {
            inputs: WorkerInputs,
            reads: usize,
        }
        impl WorkerPicker for ProgressPicker {
            fn required_worker_inputs(&self) -> WorkerInputs {
                self.inputs
            }

            fn pick(
                &self,
                _request: &WorkerSelectionRequest<'_>,
                input: WorkerInputView<'_>,
            ) -> Result<usize, WorkerSelectionPolicyError> {
                assert!(input.decode_progress(input.len()).is_none());
                assert!(input.partial_decode_progress(input.len()).is_none());
                for _ in 0..self.reads {
                    assert!(input.decode_progress(1).is_none());
                    assert!(input.partial_decode_progress(1).is_none());
                }
                Ok(1)
            }
        }

        let mut first = rank(41, 0, 0.0);
        first.worker = WorkerWithDpRank::new(41, 3);
        let mut second = rank(73, 0, 0.0);
        second.worker = WorkerWithDpRank::new(73, 7);
        let expected_worker = second.worker;
        let table = Table::new(vec![first, second]);
        for (case, inputs, has_source, reads, expected_calls) in [
            ("undeclared", WorkerInputs::NONE, true, 1, 0),
            (
                "other input bits",
                WorkerInputs::CACHE | WorkerInputs::RESIDENT_BLOCKS,
                true,
                1,
                0,
            ),
            ("declared but unread", DECODE_PROGRESS, true, 0, 0),
            ("one live read", DECODE_PROGRESS, true, 1, 1),
            ("repeated live reads", DECODE_PROGRESS, true, 2, 2),
            ("missing source", DECODE_PROGRESS, false, 1, 0),
        ] {
            let provider = RecordingSource::default();
            let request = WorkerSelectionRequest::new(
                request_info(None, 64, None, None, &CallerHints::NONE),
                16,
            )
            .with_decode_progress(has_source.then_some(&provider));
            let policy = WorkerSelectionPolicy::new_with_filters(
                "test",
                vec![Box::new(DeclaresProgress)],
                vec![Box::new(DeclaresProgress)],
                Box::new(ProgressPicker { inputs, reads }),
            );
            assert_eq!(policy.required_worker_inputs(), inputs, "{case}");
            let pick = policy.select_rows(&request, &table, None, None).unwrap();
            assert_eq!(pick.worker, expected_worker, "{case}");
            assert_eq!(
                *provider.calls.borrow(),
                [("complete", expected_worker), ("partial", expected_worker)]
                    .repeat(expected_calls),
                "{case}"
            );
        }
    }

    #[test]
    fn trace_rows_carry_only_the_inputs_the_scorers_declared() {
        struct Declares(WorkerInputs);

        impl WorkerScorer for Declares {
            fn required_worker_inputs(&self) -> WorkerInputs {
                self.0
            }

            fn score(
                &self,
                _request: &WorkerSelectionRequest<'_>,
                _candidates: WorkerCandidates<'_>,
                costs: &mut [f64],
            ) -> Result<(), WorkerSelectionPolicyError> {
                costs.fill(0.0);
                Ok(())
            }
        }

        impl WorkerPicker for Declares {
            fn required_worker_inputs(&self) -> WorkerInputs {
                self.0
            }

            fn pick(
                &self,
                _request: &WorkerSelectionRequest<'_>,
                _input: WorkerInputView<'_>,
            ) -> Result<usize, WorkerSelectionPolicyError> {
                Ok(0)
            }
        }

        let mut table = Table::new(vec![rank(0, 32, 2.0), rank(1, 16, 1.0)]);
        for worker_id in 0..2 {
            table.loads.insert(
                WorkerWithDpRank::from_worker_id(worker_id),
                WorkerLoadInput {
                    available: true,
                    active_prefill_tokens: 64,
                    ..Default::default()
                },
            );
        }
        // Rows hold the scorers' and the picker's inputs; the trace keeps the scorers' alone,
        // and prefill tokens only for a request that tracks them.
        for (scorer, picker, tracks_prefill) in [
            (WorkerInputs::CACHE, WorkerInputs::LOAD, true),
            (WorkerInputs::LOAD, WorkerInputs::CACHE, true),
            (WorkerInputs::LOAD, WorkerInputs::CACHE, false),
        ] {
            let policy = WorkerSelectionPolicy::new(
                "test",
                vec![Box::new(Declares(scorer))],
                Box::new(Declares(picker)),
            );
            let prepared = policy
                .candidate_preparer()
                .unwrap()
                .prepare_with(table.ranks.len(), |inputs, rows| {
                    table.visit_ranks(&mut CollectRows { inputs, rows });
                })
                .unwrap();
            for prepared in [None, Some(prepared)] {
                let adopted = prepared.is_some();
                let trace = policy
                    .select_rows(
                        &request_tracking_prefill(tracks_prefill),
                        &table,
                        prepared,
                        Some(SelectionTraceSpec { top_k: 0 }),
                    )
                    .unwrap()
                    .trace
                    .unwrap();
                assert_eq!(trace.rows.len(), 2);
                for row in &trace.rows {
                    assert_eq!(
                        (
                            row.overlap_blocks.is_some(),
                            row.active_prefill_tokens.is_some()
                        ),
                        (
                            scorer == WorkerInputs::CACHE,
                            scorer == WorkerInputs::LOAD && tracks_prefill
                        ),
                        "scorer {scorer:?}, picker {picker:?}, tracks prefill {tracks_prefill}, \
                         adopted {adopted}"
                    );
                }
            }
        }
    }

    #[test]
    fn picker_rows_are_bounds_checked() {
        struct OutOfRange;

        impl WorkerPicker for OutOfRange {
            fn pick(
                &self,
                _request: &WorkerSelectionRequest<'_>,
                input: WorkerInputView<'_>,
            ) -> Result<usize, WorkerSelectionPolicyError> {
                Ok(input.candidates().len())
            }
        }

        let policy = WorkerSelectionPolicy::new("test", Vec::new(), Box::new(OutOfRange));
        let table = Table::new(vec![rank(0, 0, 0.0)]);

        assert!(matches!(
            policy.select_rows(&request(), &table, None, None),
            Err(SelectionFailure::Policy(
                WorkerSelectionPolicyError::InvalidPickerRow {
                    row: 1,
                    candidate_count: 1,
                }
            ))
        ));
    }
}
