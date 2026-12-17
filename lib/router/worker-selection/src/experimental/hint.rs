// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hints a worker-selection policy sends with its pick: KV actions for the booked worker's
//! engine.
//!
//! A hint rule is attached to a picker with [`AttachHint::attach_hint`]. The returned picker runs
//! the inner picker, then the rule, in the same call: the rule reads the request, the rows the
//! picker read, and the picked row, and returns the hint to send, if any. The picker stays one
//! stage, so `pick` itself never adds a hint.
//!
//! The rule only decides. After the router books the picked worker, it calls the hint's
//! [`SelectionHint::payload`] with what it knows about the booked worker
//! ([`BookedWorkerHintContext`]), and puts every payload into one `KvHint` with the request.
//! A preview never builds a payload. A booking can still fail after its payloads are built, for
//! example when its session moved to another worker; the router then sends none of them.
//!
//! Only workers that advertise `router_hint` receive hints, and the engine can ignore any action.
//! This module is experimental: names and signatures can change without a deprecation period.

use std::borrow::Cow;
use std::marker::PhantomData;

use dynamo_kv_hashing::ExternalSequenceBlockHash;
use dynamo_router_protocol::session::SessionContext;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use serde::Serialize;

use crate::{
    PickerToken, WorkerInputView, WorkerInputs, WorkerPicker, WorkerSelectionPolicyError,
    WorkerSelectionRequest,
};

/// One kind of KV action a selection can send to the booked worker.
///
/// A value of the type is one decided hint: an attached rule returns it, and the router builds
/// its payload after booking. A `/select` preview keeps its hints until a reservation replays it,
/// and the pending-selection byte budget does not count them, so a hint value holds only its
/// decision, never a buffer.
pub trait SelectionHint: Send + Sync + 'static {
    /// The action type the engine dispatches on, for example `kv.fetch`.
    const TYPE: &'static str;
    /// The payload version of [`Self::TYPE`] this hint sends.
    const VERSION: &'static str;
    /// The worker inputs [`Self::payload`] reads. A payload can read only
    /// [`WorkerInputs::KV_COPY`], through [`BookedWorkerHintContext::kv_copy_locations`]; the
    /// router rejects a hint that declares any other group. Each hint reads only its own declared
    /// inputs, even when another attached hint declares more.
    const INPUTS: WorkerInputs = WorkerInputs::NONE;
    /// The action payload. It must serialize to a JSON object.
    type Payload: Serialize;

    // TODO: a hint that carries data its rule decided returns `Some(self.clone())` here. That is
    // one clone per booking, small next to the JSON serialization that follows. If it ever
    // matters, a borrowed payload (`type Payload<'a>`) avoids it.
    /// The payload for the booked worker, or `None` to send nothing. Called once per booking,
    /// never for a preview. It runs on shared router tasks, so it must be bounded: no I/O, no
    /// awaits.
    fn payload(&self, context: &BookedWorkerHintContext<'_>) -> Option<Self::Payload>;
}

/// What the router knows after it books the picked worker, for
/// [`SelectionHint::payload`].
pub struct BookedWorkerHintContext<'a> {
    request_id: &'a str,
    worker: WorkerWithDpRank,
    isl_tokens: usize,
    block_size: u32,
    session_context: Option<&'a SessionContext>,
    kv_copy: Option<&'a KvCopyLocations<'a>>,
}

impl<'a> BookedWorkerHintContext<'a> {
    /// The router builds the context at booking.
    #[doc(hidden)]
    pub fn new(
        request_id: &'a str,
        worker: WorkerWithDpRank,
        isl_tokens: usize,
        block_size: u32,
        session_context: Option<&'a SessionContext>,
        kv_copy: Option<&'a KvCopyLocations<'a>>,
    ) -> Self {
        Self {
            request_id,
            worker,
            isl_tokens,
            block_size,
            session_context,
            kv_copy,
        }
    }

    /// The routing request ID, which the composed hint also uses as its message ID.
    pub fn request_id(&self) -> &'a str {
        self.request_id
    }

    /// The booked worker and rank every action targets.
    pub fn worker(&self) -> WorkerWithDpRank {
        self.worker
    }

    /// Exact incoming prompt length in tokens.
    pub fn isl_tokens(&self) -> usize {
        self.isl_tokens
    }

    /// Tokens per KV block in this partition.
    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    /// The request's agent session, with its harness headers. `None` for a request without a
    /// recognized agent session.
    pub fn session_context(&self) -> Option<&'a SessionContext> {
        self.session_context
    }

    /// The booked worker's KV copy: a peer or cache owner that holds a longer prefix of the
    /// request than the booked worker. When a scorer or rule reads [`WorkerInputs::KV_COPY`],
    /// this is the copy the selection scored for the booked worker. Otherwise the router finds it
    /// for the booked worker after the pick, when an attached hint declares `KV_COPY` in
    /// [`SelectionHint::INPUTS`].
    ///
    /// `None` when there is no such copy, when the copy's source no longer advertises a control
    /// endpoint, when the partition's KV index can't keep the request's block chain, or when this
    /// hint does not declare `KV_COPY`.
    pub fn kv_copy_locations(&self) -> Option<&'a KvCopyLocations<'a>> {
        self.kv_copy
    }

    /// This context as one hint sees it: each value behind an input group the hint did not
    /// declare is left out.
    fn restricted_to(&self, inputs: WorkerInputs) -> Self {
        Self {
            kv_copy: self
                .kv_copy
                .filter(|_| inputs.contains(WorkerInputs::KV_COPY)),
            ..*self
        }
    }
}

/// Where one copy's blocks are, for the booking that sends it. The source address is copied out of
/// the router's snapshots, so payloads are built without holding them. The chain is borrowed: the
/// hint that sends the copy picks the range of [`Self::chain`] its action carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvCopyLocations<'a> {
    source_address: String,
    chain: Cow<'a, [ExternalSequenceBlockHash]>,
    local_prefix_blocks: usize,
    source_prefix_blocks: usize,
}

impl<'a> KvCopyLocations<'a> {
    /// The router resolves the locations from its snapshots.
    #[doc(hidden)]
    pub fn new(
        source_address: String,
        chain: &'a [ExternalSequenceBlockHash],
        local_prefix_blocks: usize,
        source_prefix_blocks: usize,
    ) -> Self {
        Self {
            source_address,
            chain: Cow::Borrowed(chain),
            local_prefix_blocks,
            source_prefix_blocks,
        }
    }

    /// The source's KV control endpoint, from the router's current worker and cache-owner
    /// snapshots. Never empty.
    pub fn source_address(&self) -> &str {
        &self.source_address
    }

    /// The request's root-aligned block hashes: `chain()[i]` is request block `i`. It covers at
    /// least the source's prefix.
    pub fn chain(&self) -> &[ExternalSequenceBlockHash] {
        &self.chain
    }

    /// The target's device and host-pinned prefix, in blocks, when the router found the source.
    pub fn local_prefix_blocks(&self) -> usize {
        self.local_prefix_blocks
    }

    /// The root-aligned prefix, in blocks, the source holds: at least one, and at most
    /// `chain().len()`.
    pub fn source_prefix_blocks(&self) -> usize {
        self.source_prefix_blocks
    }

    /// The router replaces the chain with the hashes the source's engine uses.
    #[doc(hidden)]
    pub fn with_native_chain(mut self, chain: Cow<'a, [ExternalSequenceBlockHash]>) -> Self {
        self.chain = chain;
        self
    }
}

/// Attaches a hint rule to a picker.
pub trait AttachHint: WorkerPicker + Sized {
    /// A picker that runs `self`, then `rule` on the picked row, in one call.
    ///
    /// `inputs` are the worker inputs `rule` reads from the rows. The returned picker declares
    /// them together with `self`'s, so the rows carry both. As for any picker,
    /// [`WorkerInputs::KV_COPY`] is not available to the rows a rule reads; the booked worker's
    /// copy reaches the payload through [`BookedWorkerHintContext::kv_copy_locations`].
    ///
    /// The wrapped picker and its rules read one view of the rows, which carries the inputs all of
    /// them declare. So, unlike other components, each can read a group that only another one
    /// declared. Declare every group a component reads anyway: a group that only another rule
    /// declares is gone when that rule is removed.
    ///
    /// A rule runs for previews too, but the router builds payloads only for bookings. It runs on
    /// shared router tasks, so it must be bounded: no I/O, no awaits.
    fn attach_hint<H, R>(self, inputs: WorkerInputs, rule: R) -> HintedPicker<Self, H, R>
    where
        H: SelectionHint,
        R: Fn(&WorkerSelectionRequest<'_>, WorkerInputView<'_>, usize) -> Option<H>
            + Send
            + Sync
            + 'static,
    {
        HintedPicker {
            inner: self,
            inputs,
            rule,
            hint: PhantomData,
        }
    }
}

impl<P: WorkerPicker> AttachHint for P {}

/// A picker with a hint rule attached; see [`AttachHint::attach_hint`].
pub struct HintedPicker<P, H, R> {
    inner: P,
    inputs: WorkerInputs,
    rule: R,
    hint: PhantomData<fn() -> H>,
}

impl<P, H, R> WorkerPicker for HintedPicker<P, H, R>
where
    P: WorkerPicker,
    H: SelectionHint,
    R: Fn(&WorkerSelectionRequest<'_>, WorkerInputView<'_>, usize) -> Option<H>
        + Send
        + Sync
        + 'static,
{
    fn required_worker_inputs(&self) -> WorkerInputs {
        self.inner.required_worker_inputs() | self.inputs
    }

    fn pick(
        &self,
        request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        self.inner.pick(request, input)
    }

    fn pick_with_hints(
        &self,
        request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
        token: PickerToken,
    ) -> Result<(usize, Hints), WorkerSelectionPolicyError> {
        let (row, mut hints) = self.inner.pick_with_hints(request, input, token)?;
        // The router rejects an out-of-range row after the pick; don't hand it to the rule.
        if row >= input.len() {
            return Ok((row, hints));
        }
        if let Some(hint) = (self.rule)(request, input, row) {
            hints.push(hint);
        }
        Ok((row, hints))
    }

    fn hint_types(&self, token: PickerToken) -> Vec<&'static str> {
        let mut types = self.inner.hint_types(token);
        types.push(H::TYPE);
        types
    }

    fn hint_inputs(&self, token: PickerToken) -> WorkerInputs {
        self.inner.hint_inputs(token) | H::INPUTS
    }
}

/// The hints the attached rules decided for one pick, in attach order. The router builds their
/// payloads after booking.
#[doc(hidden)]
#[derive(Default)]
pub struct Hints(Vec<Box<dyn ErasedHint>>);

impl Hints {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn push<H: SelectionHint>(&mut self, hint: H) {
        self.0.push(Box::new(hint));
    }

    /// Each hint's action for the booked worker, in attach order. A hint whose payload is `None`
    /// yields nothing.
    pub fn build<'h>(
        &'h self,
        context: &'h BookedWorkerHintContext<'_>,
    ) -> impl Iterator<Item = BuiltHint> + 'h {
        self.0.iter().filter_map(|hint| hint.build(context))
    }
}

impl std::fmt::Debug for Hints {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_list()
            .entries(self.0.iter().map(|hint| hint.action_type()))
            .finish()
    }
}

/// One hint's action for the booked worker, before the router numbers it.
#[doc(hidden)]
pub struct BuiltHint {
    pub action_type: &'static str,
    pub action_version: &'static str,
    /// The payload object, or why it couldn't be serialized as one.
    pub payload: Result<serde_json::Map<String, serde_json::Value>, String>,
}

/// A decided hint of any type, so one list holds hints of different types.
trait ErasedHint: Send + Sync {
    fn action_type(&self) -> &'static str;
    fn build(&self, context: &BookedWorkerHintContext<'_>) -> Option<BuiltHint>;
}

impl<H: SelectionHint> ErasedHint for H {
    fn action_type(&self) -> &'static str {
        H::TYPE
    }

    fn build(&self, context: &BookedWorkerHintContext<'_>) -> Option<BuiltHint> {
        let payload = self.payload(&context.restricted_to(H::INPUTS))?;
        let payload = match serde_json::to_value(payload) {
            Ok(serde_json::Value::Object(object)) => Ok(object),
            Ok(_) => Err("the payload is not a JSON object".to_string()),
            Err(error) => Err(error.to_string()),
        };
        Some(BuiltHint {
            action_type: H::TYPE,
            action_version: H::VERSION,
            payload,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FirstRow;

    impl WorkerPicker for FirstRow {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::CACHE
        }

        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            _input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            Ok(0)
        }
    }

    /// Sends `self.0` as its payload, which need not be a JSON object.
    struct Json(serde_json::Value);

    impl SelectionHint for Json {
        const TYPE: &'static str = "test.json";
        const VERSION: &'static str = "1";
        type Payload = serde_json::Value;

        fn payload(&self, _context: &BookedWorkerHintContext<'_>) -> Option<serde_json::Value> {
            (!self.0.is_null()).then(|| self.0.clone())
        }
    }

    struct Other;

    impl SelectionHint for Other {
        const TYPE: &'static str = "test.other";
        const VERSION: &'static str = "2";
        type Payload = serde_json::Value;

        fn payload(&self, _context: &BookedWorkerHintContext<'_>) -> Option<serde_json::Value> {
            Some(serde_json::json!({}))
        }
    }

    #[test]
    fn an_attached_picker_declares_both_inputs_and_lists_types_in_attach_order() {
        let picker = FirstRow
            .attach_hint(WorkerInputs::LOAD, |_, _, _| Some(Other))
            .attach_hint(WorkerInputs::NONE, |_, _, _| {
                Some(Json(serde_json::Value::Null))
            });
        assert_eq!(
            picker.required_worker_inputs(),
            WorkerInputs::CACHE | WorkerInputs::LOAD
        );
        assert_eq!(
            picker.hint_types(PickerToken(())),
            ["test.other", "test.json"]
        );
        assert!(FirstRow.hint_types(PickerToken(())).is_empty());
    }

    #[test]
    fn hints_build_in_order_skip_none_and_reject_a_payload_that_is_not_an_object() {
        let mut hints = Hints::default();
        hints.push(Json(serde_json::json!({"blocks": 2})));
        hints.push(Json(serde_json::Value::Null));
        hints.push(Other);
        hints.push(Json(serde_json::json!([1, 2])));
        let context =
            BookedWorkerHintContext::new("request", WorkerWithDpRank::new(1, 0), 8, 4, None, None);
        let built: Vec<_> = hints
            .build(&context)
            .map(|hint| (hint.action_type, hint.action_version, hint.payload))
            .collect();
        assert_eq!(
            built,
            [
                (
                    "test.json",
                    "1",
                    Ok(serde_json::json!({"blocks": 2})
                        .as_object()
                        .unwrap()
                        .clone())
                ),
                ("test.other", "2", Ok(serde_json::Map::new())),
                (
                    "test.json",
                    "1",
                    Err("the payload is not a JSON object".to_string())
                ),
            ]
        );
    }
}
