// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_router_protocol::session::SessionContext;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_session_affinity::WorkerAffinityTarget;

use super::inputs::{CacheSnapshot, ResidentBlockSource, WorkerLoadInput};
use super::shared_cache::SharedCacheHits;

/// What is true about a request at every stage, read by a request classifier, a dispatch
/// gate, and a worker-selection policy alike through `info()` on the request each receives.
///
/// It holds what identifies the request and what its caller sent with it. A value that
/// exists only at one stage stays on that stage's type: a classifier's overrides and timing
/// on `ClassifyRequest`, the affinity target on [`WorkerSelectionRequest`].
#[derive(Clone, Copy, Debug)]
pub struct RequestInfo<'a> {
    request_id: Option<&'a str>,
    isl_tokens: usize,
    session_context: Option<&'a SessionContext>,
    pinned_worker: Option<WorkerWithDpRank>,
    caller_hints: &'a CallerHints,
}

/// What a caller sends with a request: the output length it expects and its two priorities.
/// A host keeps one with the request and lends it to `host::request_info`, so building a
/// [`RequestInfo`] reads none of the three; a plugin reads the values through
/// [`RequestInfo`]. The default, [`CallerHints::NONE`], is a request whose caller sent none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CallerHints {
    pub expected_output_tokens: Option<u32>,
    pub priority_jump: f64,
    pub strict_priority: u32,
}

impl CallerHints {
    /// The hints of a request whose caller sent none.
    pub const NONE: Self = Self {
        expected_output_tokens: None,
        priority_jump: 0.0,
        strict_priority: 0,
    };
}

impl Default for CallerHints {
    fn default() -> Self {
        Self::NONE
    }
}

impl<'a> RequestInfo<'a> {
    #[inline]
    pub(crate) fn new(
        request_id: Option<&'a str>,
        isl_tokens: usize,
        session_context: Option<&'a SessionContext>,
        pinned_worker: Option<WorkerWithDpRank>,
        caller_hints: &'a CallerHints,
    ) -> Self {
        Self {
            request_id,
            isl_tokens,
            session_context,
            pinned_worker,
            caller_hints,
        }
    }

    /// The request id for tracked requests; `None` for query-only selections.
    #[inline]
    pub fn request_id(&self) -> Option<&'a str> {
        self.request_id
    }

    /// Input sequence length in tokens, the size the scheduler uses. No rounding or cache
    /// weighting is applied. Zero when the request carries no prompt token IDs, such as
    /// embeddings-only input.
    #[inline]
    pub fn isl_tokens(&self) -> usize {
        self.isl_tokens
    }

    /// Return the session metadata of the request, when it carries any.
    #[inline]
    pub fn session_context(&self) -> Option<&'a SessionContext> {
        self.session_context
    }

    /// The exact worker/rank the request's host requires, if any, the same value at every
    /// stage, such as an explicit target on the request, a session binding the host resolved
    /// to one rank before selection, or the worker a route preview chose. At worker selection
    /// the policy is offered only this worker. This is read-only routing metadata, not
    /// permission to change eligibility; a classifier's soft selection target and a dispatch
    /// gate's `Go` target cannot override it. A session-affinity target the host passes
    /// without pinning is not a pin, even when the selector treats it as exclusive: a policy
    /// reads it through [`WorkerSelectionRequest::affinity_target`].
    #[inline]
    pub fn pinned_worker(&self) -> Option<WorkerWithDpRank> {
        self.pinned_worker
    }

    /// The output length expected for the request, in tokens, if the frontend that received
    /// it supplies one. The source depends on the endpoint: the OpenAI-compatible endpoints
    /// pass the caller's estimate (`nvext.agent_hints.osl`); vLLM's `/inference/v1/generate`
    /// passes the request's `max_tokens`, which is a cap and not an estimate; the Decision
    /// APIs pass the zero or one token their scoring request generates.
    #[inline]
    pub fn expected_output_tokens(&self) -> Option<u32> {
        self.caller_hints.expected_output_tokens
    }

    /// The caller's priority within its strict tier of the router queue. A larger value is
    /// served sooner under the `fcfs`, `lcfs`, and `wspt` queue policies (under `fcfs` it is
    /// a head start in seconds); `edf` does not use it. Zero when the caller sent none, and
    /// the queue treats a negative value as zero.
    #[inline]
    pub fn priority_jump(&self) -> f64 {
        self.caller_hints.priority_jump
    }

    /// The caller's strict priority tier. A queue with the `fcfs`, `lcfs`, or `wspt` policy
    /// serves a higher tier before a lower one; `edf`, the default for a policy class in
    /// the policy file, does not use it. Zero when the caller sent none.
    #[inline]
    pub fn strict_priority(&self) -> u32 {
        self.caller_hints.strict_priority
    }
}

/// The view of one scheduling request that filters, scorers, and pickers may read.
///
/// Holds values, not the request: the kernel builds it once per selection from the
/// request it owns, so a policy sees exactly the fields the accessors expose.
pub struct WorkerSelectionRequest<'a> {
    pub(crate) decode_progress: Option<&'a dyn super::host::DecodeProgressSource>,
    pub(crate) info: RequestInfo<'a>,
    pub(crate) request_blocks: u64,
    pub(crate) untracked_request_blocks: u64,
    pub(crate) block_size: u32,
    pub(crate) track_prefill_tokens: bool,
    pub(crate) router_temperature_override: Option<f64>,
    pub(crate) affinity_target: Option<WorkerAffinityTarget>,
    pub(crate) shared_cache_hits: Option<&'a SharedCacheHits>,
    pub(crate) has_tier_matches: bool,
    pub(crate) resident_blocks: Option<&'a dyn ResidentBlockSource>,
    pub(crate) preview: bool,
}

impl<'a> WorkerSelectionRequest<'a> {
    /// Request-wide cache facts shared by every candidate row.
    #[inline]
    pub(crate) fn cache_snapshot(&self) -> CacheSnapshot<'a> {
        CacheSnapshot {
            shared_hits: self.shared_cache_hits,
            has_tier_matches: self.has_tier_matches,
            resident_blocks: self.resident_blocks,
        }
    }

    /// The request facts every stage reads: the request id, the input length, the session,
    /// the pinned worker, and the caller's expected output length and priorities.
    #[inline]
    pub fn info(&self) -> RequestInfo<'a> {
        self.info
    }

    /// Return the input size in KV blocks. Zero when
    /// [`isl_tokens`](RequestInfo::isl_tokens) is zero.
    #[inline]
    pub fn request_blocks(&self) -> u64 {
        self.request_blocks
    }

    /// Return the projected post-admission active decode footprint for `load`, in KV blocks.
    ///
    /// Combines `load`'s slot-tracker decode projection (`active_decode_blocks` plus this
    /// request's tracked prompt blocks not already active on the rank) with any blocks of
    /// [`request_blocks`](Self::request_blocks) the slot tracker did not hash — such as a
    /// trailing partial prompt block, blocks excluded by a lookahead window, or all blocks of
    /// an untracked request. Matches the scheduler's post-admission `potential_decode_blocks`
    /// accounting in integer arithmetic: unweighted, saturating, and not clamped to
    /// `total_kv_blocks()`.
    ///
    /// Snapshot freshness matches [`WorkerLoadInput`]. For an unobserved rank
    /// (`!load.is_available()`), the host populates `load` with the request's tracked blocks,
    /// so this returns [`request_blocks`](Self::request_blocks) (or the tracked count if
    /// larger). When [`block_size`](Self::block_size) is `0`, `request_blocks` is `0`, so this
    /// returns `load`'s decode projection (`0` for an unobserved rank).
    #[inline]
    pub fn potential_decode_blocks(&self, load: &WorkerLoadInput) -> u64 {
        (load.decode_cost_blocks as u64).saturating_add(self.untracked_request_blocks)
    }

    /// Return the number of tokens in one KV block.
    #[inline]
    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    /// Return whether this request contributes to prefill-load tracking.
    #[inline]
    pub fn tracks_prefill_tokens(&self) -> bool {
        self.track_prefill_tokens
    }

    /// Return the session-affinity target resolved by the request host.
    ///
    /// The default selector treats an eligible target as exclusive. Custom policies receive it as
    /// advisory context; it may be absent from their candidate set when unavailable or filtered.
    #[inline]
    pub fn affinity_target(&self) -> Option<WorkerAffinityTarget> {
        self.affinity_target
    }

    /// Return the request-level router temperature override, if present.
    #[inline]
    pub fn router_temperature_override(&self) -> Option<f64> {
        self.router_temperature_override
    }

    /// Whether this selection only previews a worker, as a peek does, without routing the
    /// request to it. A picker that keeps state between selections, such as a rotation
    /// cursor or a session binding, should read that state without advancing it. The hosted
    /// path sets it for a peek, and the KV router sets it for probes such as conditional
    /// disaggregation's prefill-load check. Selections used to route without booking can
    /// still update picker state.
    #[inline]
    pub fn is_preview(&self) -> bool {
        self.preview
    }
}

impl<'a> crate::host::WorkerSelectionRequestHostExt<'a> for WorkerSelectionRequest<'a> {
    #[inline]
    fn new(info: RequestInfo<'a>, block_size: u32) -> Self {
        let request_blocks = match block_size {
            0 => 0,
            block_size => info.isl_tokens().div_ceil(block_size as usize) as u64,
        };
        Self {
            decode_progress: None,
            info,
            request_blocks,
            untracked_request_blocks: request_blocks,
            block_size,
            track_prefill_tokens: false,
            router_temperature_override: None,
            affinity_target: None,
            shared_cache_hits: None,
            has_tier_matches: false,
            resident_blocks: None,
            preview: false,
        }
    }

    #[inline]
    fn with_tracked_request_blocks(mut self, tracked_request_blocks: usize) -> Self {
        self.untracked_request_blocks = self
            .request_blocks
            .saturating_sub(tracked_request_blocks as u64);
        self
    }

    #[inline]
    fn with_preview(mut self, preview: bool) -> Self {
        self.preview = preview;
        self
    }

    #[inline]
    fn with_prefill_tracking(mut self, track_prefill_tokens: bool) -> Self {
        self.track_prefill_tokens = track_prefill_tokens;
        self
    }

    #[inline]
    fn with_router_temperature_override(mut self, temperature: Option<f64>) -> Self {
        self.router_temperature_override = temperature;
        self
    }

    #[inline]
    fn with_affinity_target(mut self, affinity_target: Option<WorkerAffinityTarget>) -> Self {
        self.affinity_target = affinity_target;
        self
    }

    #[inline]
    fn with_shared_cache_hits(mut self, shared_cache_hits: Option<&'a SharedCacheHits>) -> Self {
        self.shared_cache_hits = shared_cache_hits;
        self
    }

    #[inline]
    fn with_tier_matches(mut self, has_tier_matches: bool) -> Self {
        self.has_tier_matches = has_tier_matches;
        self
    }

    #[inline]
    fn with_resident_blocks(
        mut self,
        resident_blocks: Option<&'a dyn ResidentBlockSource>,
    ) -> Self {
        self.resident_blocks = resident_blocks;
        self
    }

    #[inline]
    fn with_decode_progress(
        mut self,
        progress: Option<&'a dyn super::host::DecodeProgressSource>,
    ) -> Self {
        self.decode_progress = progress;
        self
    }
}

#[cfg(test)]
mod tests {
    use dynamo_slot_tracker::WorkerLoadProjection;

    use crate::host::{
        CallerHints, WorkerSelectionRequestHostExt, request_info, worker_load_input,
    };
    use crate::request::WorkerSelectionRequest;

    #[test]
    fn potential_decode_blocks_adds_untracked_blocks_exactly() {
        let info = request_info(None, 32, None, None, &CallerHints::NONE);
        let load = worker_load_input(
            WorkerLoadProjection {
                active_decode_blocks: 100,
                additional_active_blocks: 1,
                ..Default::default()
            },
            true,
        );
        // Untracked by default (2 blocks), lookahead (1 tracked -> 1 untracked), fully tracked (0).
        assert_eq!(
            WorkerSelectionRequest::new(info, 16).potential_decode_blocks(&load),
            103
        );
        assert_eq!(
            WorkerSelectionRequest::new(info, 16)
                .with_tracked_request_blocks(1)
                .potential_decode_blocks(&load),
            102
        );
        assert_eq!(
            WorkerSelectionRequest::new(info, 16)
                .with_tracked_request_blocks(2)
                .potential_decode_blocks(&load),
            101
        );
        // Block size 0 (hosted path) yields 0 request blocks and no panic.
        assert_eq!(
            WorkerSelectionRequest::new(info, 0)
                .with_tracked_request_blocks(1)
                .potential_decode_blocks(&load),
            101
        );
        // Exact precision above 2^53 and saturating addition near u64::MAX.
        let high = worker_load_input(
            WorkerLoadProjection {
                active_decode_blocks: (1usize << 53) + 1,
                ..Default::default()
            },
            true,
        );
        assert_eq!(
            WorkerSelectionRequest::new(info, 16)
                .with_tracked_request_blocks(2)
                .potential_decode_blocks(&high),
            (1u64 << 53) + 1
        );
        let saturated_stage_one = worker_load_input(
            WorkerLoadProjection {
                active_decode_blocks: usize::MAX,
                additional_active_blocks: 1,
                ..Default::default()
            },
            true,
        );
        assert_eq!(
            WorkerSelectionRequest::new(info, 16)
                .with_tracked_request_blocks(2)
                .potential_decode_blocks(&saturated_stage_one),
            u64::MAX
        );
        let saturated_stage_two = worker_load_input(
            WorkerLoadProjection {
                active_decode_blocks: usize::MAX,
                additional_active_blocks: 0,
                ..Default::default()
            },
            true,
        );
        assert_eq!(
            WorkerSelectionRequest::new(info, 16).potential_decode_blocks(&saturated_stage_two),
            u64::MAX
        );
        let saturated_both = worker_load_input(
            WorkerLoadProjection {
                active_decode_blocks: usize::MAX,
                additional_active_blocks: 5,
                ..Default::default()
            },
            true,
        );
        assert_eq!(
            WorkerSelectionRequest::new(info, 16).potential_decode_blocks(&saturated_both),
            u64::MAX
        );
    }
}
