// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental router plugin APIs.
//!
//! Items here have no compatibility guarantee: Dynamo can change or remove one in any release,
//! without a deprecation period. Each API has its own submodule and is imported by name, so
//! that a plugin's dependence on it is visible where it is used:
//!
//! ```
//! use dynamo_kv_router::plugins::experimental::dispatch_gate::{DispatchDecision, DispatchGate};
//! ```
//!
//! An experimental API's names move into the module for its kind of plugin,
//! [`super::worker_selection`] or [`super::request_classifier`], when it is ready.

/// How a request classifier holds a queued request back from dispatch.
pub mod dispatch_gate {
    pub use dynamo_admission::{
        DispatchDecision, DispatchGate, DispatchHead, DispatchRecheck, LaneKey,
    };
}

/// Per-rank resident block counts and cache-owner capacity, read by a worker-selection policy.
pub use dynamo_worker_selection::experimental::resident_blocks;

/// Live frontend-local decode progress, read by a worker-selection picker.
pub use dynamo_worker_selection::experimental::decode_progress;

/// Hints a worker-selection picker attaches to its pick: KV actions the router sends to the
/// booked worker's engine, such as KVCR's `kv.fetch`.
///
/// [`AttachHint::attach_hint`](hint::AttachHint::attach_hint) wraps a picker with a rule that
/// decides, for each pick, which hint to send. After the router books the picked worker, it builds
/// the hint's payload with [`SelectionHint::payload`](hint::SelectionHint::payload). Only workers
/// that advertise `router_hint` receive hints, and an engine ignores an action type it has no
/// handler for.
///
/// [`KvFetch`](hint::KvFetch) sends a fetch only when the router keeps a KV index, which needs a
/// component that reads [`WorkerInputs::CACHE`](super::worker_selection::WorkerInputs::CACHE),
/// and only when another worker holds a longer prefix of the prompt than the booked worker.
///
/// ```
/// use dynamo_kv_router::plugins::experimental::hint::{
///     AttachHint, BookedWorkerHintContext, KvFetch, SelectionHint,
/// };
/// use dynamo_kv_router::plugins::worker_selection::{
///     WorkerInputView, WorkerInputs, WorkerPicker, WorkerSelectionPolicy,
///     WorkerSelectionPolicyError, WorkerSelectionRequest,
/// };
///
/// struct FirstRow;
///
/// impl WorkerPicker for FirstRow {
///     // Reading cache hits makes the router keep the KV index that `KvFetch` needs.
///     fn required_worker_inputs(&self) -> WorkerInputs {
///         WorkerInputs::CACHE
///     }
///
///     fn pick(
///         &self,
///         _: &WorkerSelectionRequest<'_>,
///         _: WorkerInputView<'_>,
///     ) -> Result<usize, WorkerSelectionPolicyError> {
///         Ok(0)
///     }
/// }
///
/// // A custom hint: ask the booked worker's engine to keep the prompt's blocks.
/// struct RetainPrompt;
///
/// #[derive(serde::Serialize)]
/// struct RetainPayload {
///     blocks: usize,
/// }
///
/// impl SelectionHint for RetainPrompt {
///     const TYPE: &'static str = "acme.kv_retain";
///     const VERSION: &'static str = "1";
///     type Payload = RetainPayload;
///
///     fn payload(&self, context: &BookedWorkerHintContext<'_>) -> Option<RetainPayload> {
///         let blocks = context.isl_tokens() / context.block_size() as usize;
///         (blocks > 0).then_some(RetainPayload { blocks })
///     }
/// }
///
/// // Send KVCR's fetch with every pick, and the custom hint too.
/// let picker = FirstRow
///     .attach_hint(WorkerInputs::NONE, |_, _, _| Some(KvFetch))
///     .attach_hint(WorkerInputs::NONE, |_, _, _| Some(RetainPrompt));
/// let _policy = WorkerSelectionPolicy::new("decode", Vec::new(), Box::new(picker));
/// ```
pub mod hint {
    pub use crate::plugins::kv_fetch::KvFetch;
    pub use dynamo_worker_selection::experimental::hint::{
        AttachHint, BookedWorkerHintContext, HintedPicker, KvCopyLocations, SelectionHint,
    };
}
