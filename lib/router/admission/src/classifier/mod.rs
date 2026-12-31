// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public request-classifier contract and startup configuration.

mod forward_pass;
mod inputs;
mod pool;
mod progress;
mod runtime;

pub use forward_pass::{ForwardPass, KvLoad, PrefillProgress, RequestDetail};
pub use inputs::RequestClassifierContext;
pub use pool::PoolWorker;
pub use progress::{RequestProgress, RequestProgressUpdater};
pub use runtime::{ClassificationError, RequestClassifierRuntime, RequestLifecycle};

use std::collections::BTreeMap;
use std::error::Error;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use tokio::time::Instant;

use dynamo_router_protocol::columns::WorkerInputs;
use dynamo_router_protocol::session::SessionContext;
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};
use dynamo_session_affinity::WorkerAffinityTarget;
use dynamo_slot_tracker::BusyThresholds;
use dynamo_tokens::SequenceHash;
use dynamo_worker_selection::host::{CallerHints, request_info};
use dynamo_worker_selection::{RequestInfo, WorkerCandidates};

use crate::lane_key::LaneKey;
use crate::queue::QueueSnapshot;

#[derive(Debug)]
pub struct ClassifyRequest {
    classification_id: u64,
    request_id: Option<String>,
    policy_class: Option<String>,
    overrides: ClassificationOverrides,
    ingress_at: Instant,
    input_tokens: usize,
    initial_cached_tokens: usize,
    sequence_hashes: Option<Vec<SequenceHash>>,
    progress: RequestProgress,
    session_context: Option<SessionContext>,
    pinned_worker: Option<WorkerWithDpRank>,
    caller_hints: CallerHints,
    reject_thresholds: BusyThresholds,
}

#[derive(Clone, Debug, Default)]
pub struct ClassificationOverrides {
    pub policy_class: Option<String>,
    /// The lane the request waits in within its class, when the classifier chose one.
    pub lane_key: Option<LaneKey>,
    pub due_at: Option<Instant>,
    pub expiry_at: Option<Instant>,
    pub scheduling_cost_tokens: Option<usize>,
    pub worker_selection_target: Option<Option<WorkerAffinityTarget>>,
    pub backend_priority: Option<i32>,
}

impl ClassifyRequest {
    /// Router-wide busy thresholds, read when classification started. Selection skips a
    /// worker past them and rejects the request when none remains.
    pub fn reject_thresholds(&self) -> BusyThresholds {
        self.reject_thresholds
    }

    /// The request facts every stage reads: the request id, the input length, the session,
    /// the pinned worker, and the caller's expected output length and priorities. A view over
    /// this request's own fields; nothing is copied.
    #[inline]
    pub fn info(&self) -> RequestInfo<'_> {
        request_info(
            self.request_id.as_deref(),
            self.input_tokens,
            self.session_context.as_ref(),
            self.pinned_worker,
            &self.caller_hints,
        )
    }

    pub fn policy_class(&self) -> Option<&str> {
        self.overrides
            .policy_class
            .as_deref()
            .or(self.policy_class.as_deref())
    }

    pub fn set_policy_class(&mut self, policy_class: impl Into<String>) {
        self.overrides.policy_class = Some(policy_class.into());
    }

    /// Return the request's ordered active-tracking sequence hashes.
    ///
    /// This is an owned snapshot of the host's existing scheduling input, taken
    /// before classification. Each entry represents a complete tracking block;
    /// use the factory's [`RequestClassifierContext::block_size`] for its token
    /// unit. A partial trailing block is not covered. `None` preserves missing
    /// tracking data; `Some(&[])` preserves a present, empty sequence.
    ///
    /// Values retain the host's public/keyed hashing and reuse configuration.
    /// With KV reuse disabled they are randomized tracking identities, not
    /// reusable content hashes. Compare only within the same tracking domain
    /// and configuration. These are not physical block IDs, cache-hit evidence,
    /// or a guarantee that requests share resident KV.
    ///
    /// The slice lives with this request, including while its classification
    /// future is pending. It is not extended by generation progress. Reading it
    /// neither computes hashes nor changes scheduling cost or worker selection.
    /// Building the snapshot copies eight bytes per supplied hash; retaining
    /// multiple classification inputs retains each copy independently.
    pub fn sequence_hashes(&self) -> Option<&[SequenceHash]> {
        self.sequence_hashes.as_deref()
    }

    /// Live context high-water mark, initialized from `input_tokens()` and raised
    /// by host observations of prompt plus generated tokens. This is not physical
    /// KV occupancy. The host alone updates this request's counter. The same handle later
    /// reports how the reply ended ([`RequestProgress::reply_tool_call`] and
    /// [`RequestProgress::reply_single_choice_stop`]).
    pub fn progress(&self) -> &RequestProgress {
        &self.progress
    }

    /// Return the original router ingress time on the monotonic clock.
    pub fn ingress_at(&self) -> Instant {
        self.ingress_at
    }

    pub fn due_at(&self) -> Option<Instant> {
        self.overrides.due_at
    }

    /// Order the request by `due_at` in its class, ahead of the requests without a due time, and
    /// refuse it if it is still queued then. With [`Self::set_expiry_at`] as well, it only orders.
    pub fn set_due_at(&mut self, due_at: Instant) {
        self.overrides.due_at = Some(due_at);
    }

    pub fn expiry_at(&self) -> Option<Instant> {
        self.overrides.expiry_at
    }

    /// Refuse the request if it is still queued at `expiry_at`, without ordering it by that
    /// time: it keeps the place its class gives it. For a wait limit, which as a due time would
    /// put the request behind every other request of the class due before the limit. With
    /// [`Self::set_due_at`] as well, that time orders the request and this one refuses it. A
    /// class with controlled delay still refuses it at the time that orders it.
    pub fn set_expiry_at(&mut self, expiry_at: Instant) {
        self.overrides.expiry_at = Some(expiry_at);
    }

    pub fn scheduling_cost_tokens(&self) -> usize {
        self.overrides.scheduling_cost_tokens.unwrap_or_else(|| {
            QueueSnapshot::new(self.input_tokens, self.initial_cached_tokens).scheduling_cost_tokens
        })
    }

    pub fn set_scheduling_cost_tokens(&mut self, scheduling_cost_tokens: usize) {
        self.overrides.scheduling_cost_tokens = Some(scheduling_cost_tokens);
    }

    pub fn backend_priority(&self) -> Option<i32> {
        self.overrides.backend_priority
    }

    /// Replace the soft `priority` the host forwards to the backend engine, where higher is
    /// served first. The router's own queue order does not change.
    pub fn set_backend_priority(&mut self, priority: i32) {
        self.overrides.backend_priority = Some(priority);
    }

    /// Prefer a worker/rank for this request, replacing its soft affinity target.
    /// Hard pins and caller eligibility constraints remain authoritative. A custom
    /// selector can fall back if the target is ineligible; `Sent` reports the result.
    pub fn set_worker_selection_target(&mut self, worker: WorkerWithDpRank) {
        self.overrides.worker_selection_target = Some(Some(worker.into()));
    }

    /// Clear this request's soft affinity preference without changing hard pins.
    pub fn clear_worker_selection_target(&mut self) {
        self.overrides.worker_selection_target = Some(None);
    }

    /// Queue the request in the lane keyed by `key` within its class, rather than in the
    /// class's shared heap or its worker's lane. Requests that share a key share a lane: one
    /// order, and a head that cannot dispatch holds only that lane. A classifier that returns a
    /// dispatch gate should key every request the gate may hold, by its session id, say, or a
    /// held head in the shared heap holds the whole class behind it. The key is hashed with a
    /// per-process seed, so a client cannot pick a value that lands in another's lane.
    pub fn set_lane_key(&mut self, key: &str) {
        self.overrides.lane_key = Some(LaneKey::new(key));
    }
}

impl crate::host::ClassifyRequestHostExt for ClassifyRequest {
    fn with_timing(input_tokens: usize, initial_cached_tokens: usize, ingress_at: Instant) -> Self {
        Self {
            classification_id: 0,
            request_id: None,
            policy_class: None,
            overrides: ClassificationOverrides::default(),
            ingress_at,
            input_tokens,
            initial_cached_tokens,
            sequence_hashes: None,
            progress: RequestProgress::new(input_tokens).0,
            session_context: None,
            pinned_worker: None,
            caller_hints: CallerHints::default(),
            reject_thresholds: BusyThresholds::default(),
        }
    }

    fn with_request_id(mut self, request_id: impl Into<String>) -> Self {
        self.request_id = Some(request_id.into());
        self
    }

    fn with_initial_policy_class(mut self, policy_class: impl Into<String>) -> Self {
        self.policy_class = Some(policy_class.into());
        self
    }

    fn with_session_context(mut self, session_context: SessionContext) -> Self {
        self.session_context = Some(session_context);
        self
    }

    fn with_pinned_worker(mut self, pinned_worker: Option<WorkerWithDpRank>) -> Self {
        self.pinned_worker = pinned_worker;
        self
    }

    fn with_caller_hints(mut self, caller_hints: CallerHints) -> Self {
        self.caller_hints = caller_hints;
        self
    }

    fn with_sequence_hashes(mut self, hashes: Option<&[SequenceHash]>) -> Self {
        self.sequence_hashes = hashes.map(<[SequenceHash]>::to_vec);
        self
    }

    fn with_metadata(self, metadata: &BTreeMap<String, String>) -> Self {
        let (request, progress) = self.with_progress(RequestInputs::METADATA);
        progress.observe_metadata(metadata);
        request
    }

    fn with_progress(mut self, inputs: RequestInputs) -> (Self, RequestProgressUpdater) {
        let (progress, updater) =
            RequestProgress::new_with_inputs(self.progress.context_tokens(), inputs);
        self.progress = progress;
        (self, updater)
    }

    fn with_busy_thresholds(mut self, reject: BusyThresholds) -> Self {
        self.reject_thresholds = reject;
        self
    }

    fn policy_class_override(&self) -> Option<&str> {
        self.overrides.policy_class.as_deref()
    }

    fn lane_key(&self) -> Option<LaneKey> {
        self.overrides.lane_key
    }

    fn into_queue_inputs(self) -> ClassificationOverrides {
        self.overrides
    }
}

/// Error returned by [`RequestClassifier::classify`].
pub type RequestClassifierError = dyn Error + Send + Sync + 'static;

/// Cause delivered to the classifier when a request aborts. Produced by the
/// router or the worker path, not by the classifier.
pub type AbortCause = dyn Error + Send + Sync + 'static;

/// Request lifecycle events, delivered to [`RequestClassifier::on_event`] one
/// at a time in lifecycle order. A terminal event can arrive without a prior
/// `Sent`: an attempt that recorded a worker via selection but was never
/// dispatched still ends with `Completed`.
///
/// Delivery is asynchronous, but a re-registered request id is not classified
/// until the previous lifecycle's terminal event has been delivered, so a
/// plugin keying state by request id observes each lifecycle's `classify` and
/// events in order and never receives a stale terminal event after the id's
/// next `classify`.
///
/// Every event carries `at`, when the router saw the transition, on the clock of
/// [`ClassifyRequest::ingress_at`]. Delivery lags under load, so measure a latency from `at`
/// and not from when the event arrives: time to first token is `Responding`'s `at` minus
/// `ingress_at`.
///
/// Within one attempt the order is `Sent`; in disaggregated serving `DecodeSent` and
/// `PrefillDone`, in either order; `Responding`; then one terminal event. A retry after a
/// migratable failure stays in the same lifecycle and starts again at `Sent`.
#[derive(Debug)]
#[non_exhaustive]
pub enum ClassifyEvent {
    /// The request was dispatched to `worker`, which runs all of it, or, when
    /// `disaggregated`, only its prefill; `DecodeSent` then names the decode worker.
    Sent {
        request_id: String,
        worker: WorkerWithDpRank,
        disaggregated: bool,
        at: Instant,
    },
    /// Disaggregated serving only: the prefill `worker` finished the prompt.
    /// `engine_cached_tokens` is how much of the prompt its engine reused, when it says. An
    /// engine that starts decode before prefill ends is reported here with the first output,
    /// and `at` is then the earlier time at which prefill ended.
    PrefillDone {
        request_id: String,
        worker: WorkerWithDpRank,
        engine_cached_tokens: Option<usize>,
        at: Instant,
    },
    /// Disaggregated serving only: decode was dispatched to `worker_id`. `dp_rank` is `None`
    /// when the engine, not the router, picks the rank. A request that ends in prefill has no
    /// `DecodeSent`.
    DecodeSent {
        request_id: String,
        worker_id: WorkerId,
        dp_rank: Option<u32>,
        at: Instant,
    },
    /// The first output reached the router. `worker` is the `Sent` worker.
    Responding {
        request_id: String,
        worker: WorkerWithDpRank,
        at: Instant,
    },
    Completed {
        request_id: String,
        worker: WorkerWithDpRank,
        /// Final context token count of the completed attempt (expanded replay prompt plus
        /// output tokens generated on that attempt). Resets on retry so discarded tokens
        /// from an earlier attempt are not counted; use this for logical work accounting
        /// rather than [`RequestProgress::context_tokens`], which is a monotonic high-water
        /// mark across attempts.
        context_tokens: Option<usize>,
        /// Why the engine stopped, when it said. A tool call reads as
        /// [`FinishReason::Stop`]: the frontend parses it out of the reply, see
        /// [`RequestProgress::reply_tool_call`].
        finish_reason: Option<FinishReason>,
        at: Instant,
    },
    Aborted {
        request_id: String,
        worker: Option<WorkerWithDpRank>,
        error: Option<Arc<AbortCause>>,
        reason: AbortReason,
        at: Instant,
    },
}

impl ClassifyEvent {
    /// When the router saw the transition, on the clock of [`ClassifyRequest::ingress_at`].
    pub fn at(&self) -> Instant {
        match self {
            Self::Sent { at, .. }
            | Self::PrefillDone { at, .. }
            | Self::DecodeSent { at, .. }
            | Self::Responding { at, .. }
            | Self::Completed { at, .. }
            | Self::Aborted { at, .. } => *at,
        }
    }
}

/// Why the engine stopped a completed reply. A reply the engine cancelled or failed ends with
/// [`ClassifyEvent::Aborted`] instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FinishReason {
    /// End of sequence, a stop token, or a stop string.
    Stop,
    /// The output-length limit.
    Length,
    /// A content filter.
    ContentFilter,
}

/// Why a request ended without completing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AbortReason {
    /// The client cancelled the request or went away, or the engine reported it cancelled.
    Cancelled,
    /// The router refused the request: its queue deadline passed before it was dispatched.
    QueueDeadline,
    /// An error ended the request, in classification, dispatch, or the reply.
    Error,
    /// The router dropped the request without an outcome, as at shutdown.
    Dropped,
}

impl AbortReason {
    pub(crate) fn from_error(error: Option<&AbortCause>) -> Self {
        match error {
            None => Self::Dropped,
            Some(error) if dynamo_error::request_was_cancelled(error) => Self::Cancelled,
            Some(error) if dynamo_error::request_deadline_exceeded(error) => Self::QueueDeadline,
            Some(_) => Self::Error,
        }
    }
}

/// Opt-in request-signal groups a [`RequestClassifier`] can declare through
/// [`RequestClassifier::required_request_inputs`].
///
/// The host reads this once at install and records each group only when requested, so
/// classifiers that do not opt in pay no per-request storage or streaming overhead.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct RequestInputs(u8);

impl RequestInputs {
    /// No optional request inputs.
    pub const NONE: Self = Self(0);
    /// Prompt token IDs, readable through [`RequestProgress::prompt_tokens`].
    pub const PROMPT_TOKENS: Self = Self(1 << 0);
    /// Streamed primary-choice output token IDs, readable through
    /// [`RequestProgress::output_tokens`].
    pub const OUTPUT_TOKENS: Self = Self(1 << 1);
    /// Unpadded multimodal routing tokens and per-block media identities.
    /// See [`RequestProgress::mm_routing_tokens`] and [`RequestProgress::mm_block_hashes`].
    pub const MM_ROUTING_INFO: Self = Self(1 << 2);
    /// The request's metadata, readable through [`RequestProgress::metadata`].
    pub const METADATA: Self = Self(1 << 3);

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

impl std::ops::BitOr for RequestInputs {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

/// User-provided request classifier.
///
/// [`Self::classify`] is synchronous and runs under the router-wide classifier lock: it reads
/// the request and the worker rows, writes its overrides, and returns. It must not wait. A
/// policy that has to hold a request until something else happens (a turn finishes, a worker
/// gets room, a session resumes) returns a [`DispatchGate`] from [`Self::dispatch_gate`]; the
/// router queues the request at once and asks the gate before each dispatch, so the queue
/// keeps the order, the class budget, the expiry, and the wakeups.
///
/// [`Self::on_event`] is `async fn`. A dedicated router task delivers events one at a time in
/// lifecycle order and awaits each callback, so `on_event` may await freely. A slow `on_event`
/// delays classification of new requests because both share the classifier lock. Terminal
/// events arrive asynchronously, shortly after the request ends; events still queued at router
/// shutdown are dropped.
#[async_trait]
pub trait RequestClassifier: Send + 'static {
    /// Declare the worker-signal groups the `workers` view passed to [`Self::classify`]
    /// carries. The host reads this once at install and builds rows only when it is not
    /// [`WorkerInputs::NONE`].
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::NONE
    }

    /// Declare optional per-request signal groups the host records on [`RequestProgress`].
    /// The host reads this once at install and records each group only when requested.
    fn required_request_inputs(&self) -> RequestInputs {
        RequestInputs::NONE
    }

    /// `workers` covers every worker rank eligible for this request under its pin, allowed
    /// workers, availability, and routing constraints, in unspecified order, with the groups
    /// [`Self::required_worker_inputs`] declares; it is empty when that is
    /// [`WorkerInputs::NONE`]. Overloaded workers are included. It is the same view of the same
    /// rows that a worker-selection filter or scorer reads, so a value added to an input group
    /// is readable here as well. A group that only a selection supplies (`KV_COPY`, resident
    /// block counts) reads as `None`.
    ///
    /// The view is a snapshot taken for this call and is lent only for its duration: the host
    /// frees the rows when `classify` returns. Worker selection takes its own snapshot when it
    /// later picks a worker, so it can pick a different worker.
    ///
    /// Return `Ok(request)` to queue the request, with any overrides set on it, or an error to
    /// reject it.
    fn classify(
        &mut self,
        request: ClassifyRequest,
        _workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        Ok(request)
    }

    async fn on_event(&mut self, _event: ClassifyEvent) {}

    /// The longest time the host lets pass between two [`Self::tick`] calls, read once at
    /// install. `None`, the default, means the classifier has no work of its own: the host then
    /// calls neither `tick` nor [`Self::next_wakeup`].
    fn tick_interval(&self) -> Option<Duration> {
        None
    }

    /// Do the work that no request brings, such as letting a hold expire, sweeping idle state,
    /// or moving a limit. It runs under the same lock as [`Self::classify`], so it must not
    /// wait. The time is [`RequestClassifierContext::now`]. A tick that frees a held request
    /// wakes the queue through [`DispatchRecheck::notify`].
    fn tick(&mut self) {}

    /// When the next [`Self::tick`] is needed, if before [`Self::tick_interval`] runs out. The
    /// host asks after every `classify`, `on_event` and `tick`, so this must be cheap. A time
    /// that is not after the last tick is ignored: that tick was the wake-up.
    fn next_wakeup(&self) -> Option<Instant> {
        None
    }

    /// The classifier's dispatch gate, read once at install. With a gate installed, the router
    /// asks it about each queue head before dispatch and keeps a held head queued. Key the lane
    /// of every request the gate may hold ([`ClassifyRequest::set_lane_key`]), so a hold blocks
    /// only that lane; a held lane is asked again when the gate's recheck handle fires or its
    /// hold deadline passes, not on every worker free. `None` dispatches every head the host's
    /// own capacity checks allow. Experimental, as [`DispatchGate`] is.
    fn dispatch_gate(&self) -> Option<Arc<dyn DispatchGate>> {
        None
    }
}

/// One queue head the dispatch gate is asked about. Experimental, with [`DispatchGate`]; read
/// it through its accessors, which may grow.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct DispatchHead<'a> {
    info: RequestInfo<'a>,
    policy_class: &'a str,
    queued_at: Instant,
}

impl<'a> DispatchHead<'a> {
    /// Builds a head view for a plugin's tests, with no expected output length and no
    /// priority from the caller. To set them, build the head from a described request with
    /// `SelectionCase::dispatch_head` in `dynamo_kv_router::plugins::testing`. The router
    /// builds each head from the queued request through `host::dispatch_head`.
    pub fn new(
        request_id: Option<&'a str>,
        session_context: Option<&'a SessionContext>,
        isl_tokens: usize,
        pinned_worker: Option<WorkerWithDpRank>,
        policy_class: &'a str,
        queued_at: Instant,
    ) -> Self {
        Self {
            info: request_info(
                request_id,
                isl_tokens,
                session_context,
                pinned_worker,
                &CallerHints::NONE,
            ),
            policy_class,
            queued_at,
        }
    }

    pub(crate) fn from_info(
        info: RequestInfo<'a>,
        policy_class: &'a str,
        queued_at: Instant,
    ) -> Self {
        Self {
            info,
            policy_class,
            queued_at,
        }
    }

    /// The request facts every stage reads: the request id, the input length, the session,
    /// the pinned worker, which a `Go` target cannot override, and the caller's expected
    /// output length and priorities.
    #[inline]
    pub fn info(&self) -> RequestInfo<'a> {
        self.info
    }

    /// Name of the policy class whose queue holds this head.
    pub fn policy_class(&self) -> &'a str {
        self.policy_class
    }

    /// When the head entered the router queue, after classification.
    pub fn queued_at(&self) -> Instant {
        self.queued_at
    }
}

/// Answer of [`DispatchGate::check`] for one queue head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchDecision {
    /// Dispatch now. `target` replaces the request's soft affinity target unless the request
    /// carries a hard pin; a custom selector may still pick another eligible worker, and
    /// `Sent` reports the result. `backend_priority`, when `Some`, overrides the request's
    /// engine-facing priority at dispatch time (after queue wait).
    Go {
        target: Option<WorkerWithDpRank>,
        backend_priority: Option<i32>,
    },
    /// Keep the head queued. The host asks again when [`DispatchRecheck::notify`] is called,
    /// when the worker set changes, and no later than `until` when it is set. A worker freeing
    /// capacity does not re-ask a held head: the gate knows what it waits for and must `notify`
    /// when that happens. An `until` that is not in the future arms no timer: the head waits for
    /// a `notify`.
    Hold { until: Option<Instant> },
}

impl DispatchDecision {
    /// Convenience constructor for a `Go` decision without a dispatch-time backend priority.
    pub const fn go(target: Option<WorkerWithDpRank>) -> Self {
        Self::Go {
            target,
            backend_priority: None,
        }
    }
}

/// Wakes the router queue to ask the gate about its held heads again. Cheap to clone and to
/// call from any thread; calls coalesce into one recheck.
#[derive(Clone)]
pub struct DispatchRecheck(Arc<dyn Fn() + Send + Sync>);

impl DispatchRecheck {
    /// Wraps the wake function the host (or a test) wants `notify` to call.
    pub fn new(wake: Arc<dyn Fn() + Send + Sync>) -> Self {
        Self(wake)
    }

    pub fn notify(&self) {
        (self.0)();
    }

    pub(crate) fn downgrade(&self) -> std::sync::Weak<dyn Fn() + Send + Sync> {
        Arc::downgrade(&self.0)
    }
}

impl std::fmt::Debug for DispatchRecheck {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("DispatchRecheck")
    }
}

/// Per-head admission decision consulted by the router queue at dispatch time.
///
/// Experimental: this contract, [`DispatchDecision`], and [`DispatchHead`] may change in a
/// minor release while the gate has one in-tree user. Classifying without a gate is stable.
///
/// The gate is the place for a policy that must hold a request after it is queued: a session
/// admission controller, a wait for a preferred worker, a per-request fit check. The queue
/// keeps the request, its order, its class budget, and its expiry; the gate only answers
/// whether the head at the front of a lane may go now.
///
/// [`Self::check`] runs on the scheduler's actor thread, inside its dispatch loop, and may be
/// asked more than once about the same head within one drain. It must not block and must not
/// change what later answers depend on: treat it as a read. The host's own capacity checks run
/// after a `Go`, so a `Go` is a permission, not a dispatch. [`Self::dispatched`] runs once, when
/// the host takes the head out of the queue to admit it; admission can still fail, and the
/// request's lifecycle then ends with [`ClassifyEvent::Aborted`] as for any other failure.
pub trait DispatchGate: Send + Sync + 'static {
    /// Before a dispatch pass, a gate that ranks keyed lanes can probe candidates in
    /// preference order. The host accepts only the current head with room on its target.
    /// Pass the key used to classify the request and stop at the first accepted candidate.
    /// A readiness probe can run this hook too. Only a dispatch pass wakes the chosen lane.
    ///
    /// `is_lane_head(key, request_id)` says whether the request heads its lane now. The queue
    /// orders each lane, so only its head can dispatch; a request behind it waits even when it
    /// would fit. Ask it before letting a queued request shape a decision, such as holding
    /// room for it. The answer can change between passes, so do not cache it.
    fn prepare(
        &self,
        _is_lane_head: &dyn Fn(LaneKey, &str) -> bool,
        _can_dispatch: &mut dyn FnMut(LaneKey, &str, Option<WorkerWithDpRank>) -> bool,
    ) {
    }

    fn check(&self, head: &DispatchHead<'_>) -> DispatchDecision;

    /// The host took `head` out of the queue for admission with `target`, the `Go` target
    /// after the request's hard pin, if any, replaced it.
    fn dispatched(&self, _head: &DispatchHead<'_>, _target: Option<WorkerWithDpRank>) {}

    /// Handed the recheck handle once, when the classifier is installed. Keep it to wake the
    /// queue when a hold's reason goes away. The handle outlives a router rebuild: it wakes
    /// every queue that still asks this gate.
    fn attach(&self, _recheck: DispatchRecheck) {}
}
