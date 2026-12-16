// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Candidate rows in, a pick out: the Dynamo router's worker selection stage.
//!
//! The kernel walks its eligible ranks as a [`CandidateRowSource`]; a
//! [`WorkerSelectionPolicy`] pulls each rank's row at the columns its filters, scorers,
//! and picker declared, and returns a [`RowPick`] or a [`SelectionFailure`]. Everything a
//! plugin names lives here: the [`WorkerFilter`], [`WorkerScorer`], and [`WorkerPicker`]
//! traits, the [`WorkerSelectionRequest`] view of the request and the [`RequestInfo`] every
//! stage reads from it, the
//! [`WorkerSelectionPolicyContext`] a policy factory receives, the candidate rows and
//! their views, runtime parameter updates, the selection slice of the router config, the
//! conditional-disaggregation policies, and the LoRA narrowing filter. The kv-transfer source
//! summary a policy credits fetches with lives in `dynamo-kv-hints`; the kernel builds the
//! [`WorkerCopyInput`] column from it. The kernel's `WorkerSelector`, its request-to-row
//! materialization, and the config- and projection-derived columns stay in `lib/router/kv-router`.

mod conditional_disagg;
mod error;
pub mod experimental;
pub mod host;
mod hosted;
mod inputs;
mod policy;
#[cfg(any(test, feature = "testing", feature = "bench"))]
mod reference_picker;
mod request;
mod runtime;
/// The selection slice of the router config, with the defaults and validators the flat
/// router config in `lib/router/kv-router` shares.
mod selection_config;
mod shared_cache;
mod trace;

pub use conditional_disagg::{
    ConditionalDisaggConfig, ConditionalDisaggDecisionInput, ConditionalDisaggPolicy,
    ConditionalDisaggPolicyKind, DEFAULT_CONDITIONAL_DISAGG_EFF_ISL_RATIO_THRESHOLD,
    DEFAULT_CONDITIONAL_DISAGG_EFF_ISL_THRESHOLD, IslBoundingPolicy, IslOrLoadPolicy,
    PrefillLoadPolicy, default_conditional_disagg_eff_isl_ratio_threshold,
    default_conditional_disagg_eff_isl_threshold, make_conditional_disagg_policy,
    policy_needs_prefill_worker_busy,
};
pub use error::WorkerSelectionPolicyError;
pub use hosted::{HostedSelectionRequest, HostedWorkerPicker};
pub use inputs::{
    CacheSnapshot, CandidateData, ResidentBlockSource, ScoredWorkerCandidate, WorkerCacheData,
    WorkerCacheInput, WorkerCacheInputs, WorkerCandidate, WorkerCandidates, WorkerCapacity,
    WorkerCopyInput, WorkerDevice, WorkerInfo, WorkerInputRows, WorkerInputView, WorkerInputs,
    WorkerLoadInput,
};
pub use policy::{
    CandidatePreparer, CandidateRank, CandidateRowSource, PreparedRows, RankVisitor, RowPick,
    SelectionFailure, WorkerSelectionPolicy, WorkerSelectionPolicyContext,
};
#[cfg(any(test, feature = "testing", feature = "bench"))]
pub use reference_picker::{DefaultPick, DefaultWorkerPicker};
pub use request::{RequestInfo, WorkerSelectionRequest};
pub use runtime::{
    RuntimePolicyBuilder, RuntimePolicyConfig, RuntimePolicyError, RuntimePolicyUpdate,
};
pub use selection_config::{
    SelectionConfig, SharedCacheType, default_decode_active_request_weight,
    default_disk_cache_hit_weight, default_host_cache_hit_weight,
    default_overlap_score_credit_decay, default_prefill_load_scale, validate_finite_non_negative,
    validate_overlap_score_credit, validate_range,
};
pub use shared_cache::SharedCacheHits;
pub use trace::{SelectionTrace, SelectionTraceRow, SelectionTraceSpec};

/// Adds one finite cost contribution to each eligible worker.
///
/// One instance may be called from several threads at once, and successive calls may run on
/// different threads. Keep any state that changes between calls thread-safe.
pub trait WorkerScorer: Send + Sync {
    /// Declare the worker-signal groups needed by this scorer.
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::NONE
    }

    /// Score every candidate that survived host eligibility and policy filters in one call.
    /// The borrowed snapshot and its row order remain fixed for this selection. Each scorer
    /// can access only its own declared optional inputs, even when other components request more. Empty candidate
    /// sets skip scoring. Scorers run in declaration order; an error stops before picking.
    ///
    /// `costs` has the same length as `candidates` and is initialized to NaN before each call.
    /// Write one finite, lower-is-better contribution to every slot. The host validates and adds
    /// each contribution to that row's total. The candidate view and cost slice may not be retained after this call.
    fn score(
        &self,
        request: &WorkerSelectionRequest<'_>,
        candidates: WorkerCandidates<'_>,
        costs: &mut [f64],
    ) -> Result<(), WorkerSelectionPolicyError>;
}

/// Filters run in declaration order for each candidate. Callback order across different
/// candidates and scorers is unspecified; implementations must not depend on filters and scorers
/// being interleaved.
///
/// One instance may be called from several threads at once, and successive calls may run on
/// different threads. Keep any state that changes between calls thread-safe.
pub trait WorkerFilter: Send + Sync {
    /// Declare the worker-signal groups needed by this filter.
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::NONE
    }

    /// Return `true` to keep an eligible worker in the policy candidate set.
    fn keep(
        &self,
        request: &WorkerSelectionRequest<'_>,
        candidate: WorkerCandidate<'_>,
    ) -> Result<bool, WorkerSelectionPolicyError>;
}

/// Selects one row after all filters and scorers run.
///
/// One instance may be called from several threads at once, and successive calls may run on
/// different threads. Keep any state that changes between calls thread-safe.
pub trait WorkerPicker: Send + Sync {
    /// Declare the optional worker-signal columns needed by this picker.
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::NONE
    }

    /// Return one row index from the host-owned eligible candidate table. Row order is
    /// unspecified unless [`WorkerInputView`] says otherwise; inspect candidate data instead
    /// of relying on a stable position.
    fn pick(
        &self,
        request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError>;

    /// [`Self::pick`], with the hints the attached rules decided. Only a picker from
    /// [`experimental::hint::AttachHint::attach_hint`] returns any. The token keeps this to this crate: a
    /// plugin can neither call nor override it.
    #[doc(hidden)]
    fn pick_with_hints(
        &self,
        request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
        _: sealed::PickerToken,
    ) -> Result<(usize, experimental::hint::Hints), WorkerSelectionPolicyError> {
        Ok((
            self.pick(request, input)?,
            experimental::hint::Hints::default(),
        ))
    }

    /// The action types of the attached hint rules, in attach order.
    #[doc(hidden)]
    fn hint_types(&self, _: sealed::PickerToken) -> Vec<&'static str> {
        Vec::new()
    }

    /// The worker inputs the attached hints' payloads read.
    #[doc(hidden)]
    fn hint_inputs(&self, _: sealed::PickerToken) -> WorkerInputs {
        WorkerInputs::NONE
    }
}

mod sealed {
    /// Only this crate constructs one, so only it calls the [`super::WorkerPicker`] methods that
    /// take it, and a plugin can't write their signature to override them.
    #[derive(Clone, Copy)]
    pub struct PickerToken(pub(crate) ());
}
pub(crate) use sealed::PickerToken;
