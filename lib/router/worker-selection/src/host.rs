// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What an in-tree host names from the worker-selection stage beyond the plugin contract it
//! reaches through `dynamo_kv_router::plugins::worker_selection`: the configuration slices, the
//! conditional-disaggregation decision inputs, the LoRA filter, the trace types it renders, and
//! the host half of the plugin contract types: how the kernel builds the request view, the
//! selection config, and the candidate rows a policy reads, and how it runs a policy. Those are extension traits and
//! functions here, not methods on the contract types, so a plugin, which does not name this
//! module, cannot call them. This list is the host contract.

use std::sync::Arc;

use dynamo_router_protocol::session::SessionContext;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_session_affinity::WorkerAffinityTarget;
use dynamo_slot_tracker::WorkerLoadProjection;
use dynamo_slot_tracker::host::{DecodeProgress, PartialDecodeProgress};
use parking_lot::Mutex;

use crate::inputs::{ResidentBlockSource, WorkerCopyInput, WorkerLoadInput};
use crate::policy::{
    CandidatePreparer, CandidateRowSource, PreparedRows, RowPick, SelectionFailure,
};
use crate::request::{RequestInfo, WorkerSelectionRequest};
use crate::softmax_picker::SoftmaxPicker;

pub use crate::request::CallerHints;

pub use crate::conditional_disagg::{
    ConditionalDisaggConfig, ConditionalDisaggDecisionInput, ConditionalDisaggPolicyKind,
};
pub use crate::error::WorkerSelectionPolicyError;
pub use crate::hosted::{HostedSelectionRequest, HostedWorkerPicker};
pub use crate::policy::WorkerSelectionPolicy;
pub use crate::runtime::RuntimePolicyError;
pub use crate::selection_config::{SelectionConfig, SharedCacheType};
pub use crate::shared_cache::SharedCacheHits;
pub use crate::trace::{SelectionTrace, SelectionTraceSpec};

// What the frontend host (lib/frontend/llm) names beyond the lists above.
pub use crate::conditional_disagg::{ConditionalDisaggPolicy, make_conditional_disagg_policy};

/// A live lookup lent by the scheduler for one selection. Pickers reach it through
/// `experimental::decode_progress`; the returned summary belongs to this frontend.
pub trait DecodeProgressSource {
    /// Read progress only when every active request has finished prefill and is observed.
    fn complete(&self, worker: WorkerWithDpRank) -> Option<DecodeProgress>;

    /// Read the observed subset and the number of active requests without an observation.
    fn partial(&self, worker: WorkerWithDpRank) -> Option<PartialDecodeProgress>;
}

mod sealed {
    /// Keeps the host traits implementable only here, so a method can be added to one.
    pub trait Sealed {}
}

impl sealed::Sealed for WorkerSelectionRequest<'_> {}
impl sealed::Sealed for WorkerSelectionPolicy {}
impl sealed::Sealed for SelectionConfig {}
impl sealed::Sealed for SoftmaxPicker {}
impl sealed::Sealed for crate::WorkerSelectionPolicyContext<'_> {}

/// The pool state a host lends to one policy-factory call: the partition's DataLayer, and a
/// record of whether the policy took a handle to it through `experimental::pool_state`.
///
/// The kernel lends a new link to each factory call and keeps the pool it holds afterwards. A
/// host that builds a policy before its partition exists, as the frontend does to read the
/// inputs the policy declares, lends a link of its own to that early call and keeps it. When
/// the kernel then asks for that partition's policy, the host hands the kept link to the
/// kernel's with [`Self::adopt`], so the policy and the partition share one pool.
pub struct PoolStateLink {
    state: Mutex<PoolStateLinkState>,
}

struct PoolStateLinkState {
    writer: dynamo_router_data_layer::DataLayerWriter,
    taken: bool,
}

impl PoolStateLink {
    /// A link to a new, empty pool.
    pub fn new() -> Self {
        let (writer, _) = dynamo_router_data_layer::channel();
        Self {
            state: Mutex::new(PoolStateLinkState {
                writer,
                taken: false,
            }),
        }
    }

    /// Make this link stand for the pool of `prepared`, the link a host lent when it built the
    /// policy it is about to return. Whether that policy took a handle carries over.
    pub fn adopt(&self, prepared: PoolStateLink) {
        *self.state.lock() = prepared.state.into_inner();
    }

    /// The pool's writer, and whether the policy took a handle to the pool when it was built.
    pub fn into_parts(self) -> (dynamo_router_data_layer::DataLayerWriter, bool) {
        let state = self.state.into_inner();
        (state.writer, state.taken)
    }

    /// The id of a custom metric the policy reads from candidate rows. Resolving an id takes no
    /// handle, so it does not make the host sample loads.
    pub(crate) fn metric_id(
        &self,
        name: &str,
    ) -> Result<dynamo_router_data_layer::MetricId, dynamo_router_data_layer::MetricRegistryFull>
    {
        self.state.lock().writer.register_metric(name)
    }

    /// A handle for the policy, recording that it took one.
    pub(crate) fn take_handle(&self) -> dynamo_router_data_layer::PoolStateHandle {
        let mut state = self.state.lock();
        state.taken = true;
        state.writer.subscribe()
    }
}

impl Default for PoolStateLink {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for PoolStateLink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolStateLink")
            .field("taken", &self.state.lock().taken)
            .finish_non_exhaustive()
    }
}

/// How a host lends a partition's pool state to the policy factory.
pub trait WorkerSelectionPolicyContextHostExt<'a>: sealed::Sealed + Sized {
    /// Lend `link` to the factory this context is passed to.
    fn with_pool_state(self, link: &'a PoolStateLink) -> Self;

    /// The link the host lent, for a wrapper that builds a new context for the factory it
    /// wraps, or that returns a policy it built earlier (see [`PoolStateLink::adopt`]).
    fn pool_state_link(&self) -> Option<&'a PoolStateLink>;
}

impl<'a> WorkerSelectionPolicyContextHostExt<'a> for crate::WorkerSelectionPolicyContext<'a> {
    #[inline]
    fn with_pool_state(mut self, link: &'a PoolStateLink) -> Self {
        self.pool_state = Some(link);
        self
    }

    #[inline]
    fn pool_state_link(&self) -> Option<&'a PoolStateLink> {
        self.pool_state
    }
}

/// How hosts and replay runners attach a shared seeded RNG handle to a [`SoftmaxPicker`].
pub trait SoftmaxPickerHostExt: sealed::Sealed + Sized {
    /// Construct a [`SoftmaxPicker`] backed by `rng` when `Some`, so replay and parity tests can
    /// share one deterministic stream across runtime rebuilds. `None` matches [`SoftmaxPicker::new`].
    fn with_rng(temperature: f64, rng: Option<Arc<Mutex<fastrand::Rng>>>) -> Self;
}

impl SoftmaxPickerHostExt for SoftmaxPicker {
    fn with_rng(temperature: f64, rng: Option<Arc<Mutex<fastrand::Rng>>>) -> Self {
        Self::from_rng(temperature, rng)
    }
}

/// How the kernel builds the request view a policy reads. A plugin only reads a
/// [`WorkerSelectionRequest`]; its tests get one through `dynamo_kv_router::plugins::testing`.
pub trait WorkerSelectionRequestHostExt<'a>: sealed::Sealed + Sized {
    /// A view of the request `info` describes, routed in blocks of `block_size`, with every
    /// other field at its default. A `block_size` of 0, as hosted selection without the KV
    /// path supplies, reads as zero request blocks.
    fn new(info: RequestInfo<'a>, block_size: u32) -> Self;

    /// Whether this selection only previews a worker, as a peek does.
    fn with_preview(self, preview: bool) -> Self;

    fn with_prefill_tracking(self, track_prefill_tokens: bool) -> Self;

    fn with_router_temperature_override(self, temperature: Option<f64>) -> Self;

    fn with_affinity_target(self, affinity_target: Option<WorkerAffinityTarget>) -> Self;

    fn with_shared_cache_hits(self, shared_cache_hits: Option<&'a SharedCacheHits>) -> Self;

    /// Whether any rank reported per-tier overlap, so cache columns read device overlap
    /// from the tier blocks rather than the effective estimate.
    fn with_tier_matches(self, has_tier_matches: bool) -> Self;

    /// Per-rank resident block counts the host lends to this selection, read only by
    /// components that declared `WorkerInputs::RESIDENT_BLOCKS`.
    fn with_resident_blocks(self, resident_blocks: Option<&'a dyn ResidentBlockSource>) -> Self;

    /// Lend a live worker lookup to pickers declaring the experimental decode-progress input.
    /// The lookup is called only when the picker reads a candidate's progress.
    fn with_decode_progress(self, progress: Option<&'a dyn DecodeProgressSource>) -> Self;

    /// Lend a DataLayer [`PoolSnapshot`](dynamo_router_data_layer::PoolSnapshot) to components
    /// declaring `WorkerInputs::WORKER_METRICS`.
    fn with_pool_snapshot(
        self,
        pool_snapshot: Option<&'a dynamo_router_data_layer::PoolSnapshot>,
    ) -> Self;
}

/// How the kernel runs a [`WorkerSelectionPolicy`] a plugin built: selection over candidate
/// rows, row preparation, and the hosted picker.
pub trait WorkerSelectionPolicyHostExt: sealed::Sealed + Sized {
    /// A preparer for this policy's rows, when its rows depend only on the request and
    /// worker configuration until load inputs are filled. Filters are policy callbacks, so a
    /// policy with filters builds its rows at selection.
    fn candidate_preparer(&self) -> Option<CandidatePreparer>;

    /// Whether `prepared` rows are usable by this policy: built by one that would build the
    /// same rows, with the same inputs and without filters, which run as policy callbacks.
    fn accepts_prepared(&self, prepared: &PreparedRows) -> bool;

    /// Filter, score, and pick over the rows `source` yields.
    ///
    /// `prepared` rows, which must satisfy [`Self::accepts_prepared`], stand in for the
    /// source's rows. Their load column is filled from `source` here, on the actor, so it
    /// reflects bookings since preparation; after [`PreparedRows::keep_filled_loads`]
    /// only the ranks it named are read from `source`. When `trace` is set, the pick
    /// carries the retained per-candidate costs.
    fn select_rows<S: CandidateRowSource>(
        &self,
        request: &WorkerSelectionRequest<'_>,
        source: &S,
        prepared: Option<PreparedRows>,
        trace: Option<SelectionTraceSpec>,
    ) -> Result<RowPick, SelectionFailure>;

    /// Take out this policy's picker for hosted selection, when the policy can run there:
    /// it has no filters, no scorers and no runtime config, and its picker declares at
    /// most [`WorkerInputs::ACTIVE_REQUESTS`](crate::WorkerInputs::ACTIVE_REQUESTS). Any
    /// other policy comes back unchanged.
    ///
    /// Passing this check doesn't make a policy run hosted: for now the hosts call it only
    /// for the `--router-mode` types (random, round-robin, least-loaded), in the routing
    /// host and as `PushRouter`'s instance selectors. A picker-only type named in a policy
    /// file still runs on the KV path.
    ///
    /// The picker then serves every request for its role, so each factory call must build
    /// a fresh one. Pins and session affinity are applied by the host before selection, so
    /// [`WorkerSelectionPolicy::with_exclusive_affinity`] has no effect there.
    fn into_hosted_picker(self) -> Result<HostedWorkerPicker, Self>;
}

/// How a host sets the values a policy reads from a [`SelectionConfig`], starting from
/// `SelectionConfig::default()`. Each builder sets the value the accessor of the same name
/// returns. A plugin only reads a [`SelectionConfig`].
pub trait SelectionConfigHostExt: sealed::Sealed + Sized {
    fn with_overlap_score_credit(self, overlap_score_credit: f64) -> Self;

    fn with_overlap_score_credit_decay(self, overlap_score_credit_decay: f64) -> Self;

    fn with_prefill_load_scale(self, prefill_load_scale: f64) -> Self;

    fn with_decode_active_request_weight(self, decode_active_request_weight: f64) -> Self;

    fn with_host_cache_hit_weight(self, host_cache_hit_weight: f64) -> Self;

    fn with_disk_cache_hit_weight(self, disk_cache_hit_weight: f64) -> Self;

    fn with_router_temperature(self, router_temperature: f64) -> Self;

    fn with_shared_cache_multiplier(self, shared_cache_multiplier: Option<f64>) -> Self;

    fn with_shared_cache_type(self, shared_cache_type: SharedCacheType) -> Self;

    fn with_conditional_disagg_enabled(self, conditional_disagg_enabled: bool) -> Self;
}

/// The facts about a request that every stage reads. It takes every value, so a place that
/// builds a [`RequestInfo`] fails to compile until it supplies an argument added later. The
/// caller's hints are one argument, so that check does not cover a hint added to
/// [`CallerHints`]: it fails to compile only where a host names every field of one, as the
/// kernel does where it builds its scheduling request, and not at a site that lends
/// [`CallerHints::NONE`].
/// `pinned_worker` is the exact worker and rank the request's host requires, the same value
/// at every stage. An affinity target is not a pin, even when the selector treats it as
/// exclusive. `caller_hints` is borrowed, so this reads none of its values. A host with no
/// hints to pass lends [`CallerHints::NONE`]: a test, or the hosted path, whose request
/// carries only the input length, so a hosted picker reads no hint even when the caller
/// sent one.
#[inline]
pub fn request_info<'a>(
    request_id: Option<&'a str>,
    isl_tokens: usize,
    session_context: Option<&'a SessionContext>,
    pinned_worker: Option<WorkerWithDpRank>,
    caller_hints: &'a CallerHints,
) -> RequestInfo<'a> {
    RequestInfo::new(
        request_id,
        isl_tokens,
        session_context,
        pinned_worker,
        caller_hints,
    )
}

/// The `LOAD` row for one rank from its load projection. `observed` is false for a rank
/// the host has no projection for, which a policy reads through
/// [`WorkerLoadInput::is_available`].
#[inline]
pub fn worker_load_input(load: WorkerLoadProjection, observed: bool) -> WorkerLoadInput {
    WorkerLoadInput {
        available: observed,
        active_prefill_tokens: load.active_prefill_tokens,
        active_decode_blocks: load.active_decode_blocks,
        decode_cost_blocks: load.potential_decode_blocks() as f64,
        active_requests: load.active_requests,
    }
}

/// The `KV_COPY` offer for one rank: the prefix, in blocks, the copy source chosen for it
/// holds, or `None` when no source was chosen.
#[inline]
pub fn worker_copy_input(source_prefix_blocks: Option<u32>) -> WorkerCopyInput {
    WorkerCopyInput {
        source_prefix_blocks,
    }
}
