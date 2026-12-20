// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::error::Error as StdError;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Poll, ready};
use std::time::Instant;

use anyhow::{Error, Result};
use futures::{Stream, stream::StreamExt};

use crate::session_affinity::explicit_target;
use dynamo_frontend_protocols::{
    TokenIdType,
    nvext::{SESSION_AFFINITY_CONTEXT_KEY, SessionAffinityId},
    request_state::{migration::MigrationState, tracker::RequestPhase},
    worker::{
        llm_backend::{BackendOutput, DecoderCheckpoint, LLMEngineOutput, PreprocessedRequest},
        preprocessor::{MultimodalData, MultimodalDataMap},
    },
};
use dynamo_metrics::request::Metrics;
use dynamo_model_card::model_card::ModelDeploymentCard;

use dynamo_admission::host::AbortCause;
use dynamo_protocols::types::CompletionUsage;
use dynamo_runtime::engine::Data;
use dynamo_runtime::error::{self, DynamoError, ErrorReason, ErrorType};
use dynamo_runtime::metrics::prometheus_names::frontend_service;
use dynamo_runtime::pipeline::{
    AsyncEngineContext, AsyncEngineContextProvider, Context, ManyOut, Operator, PipelineOperator,
    ResponseStream, ServerStreamingEngine, SingleIn, async_trait, attach_first_response_guard,
    network::egress::route_span::{RouteTraceContext, attach_route_trace_context, error_type_name},
};
use dynamo_runtime::protocols::annotated::Annotated;

pub mod realtime;

/// Accessors the migration RetryManager needs from a response chunk.
/// `token_ids` lets it replay already-delivered tokens; `worker_trace_link`
/// lets it stamp the failed worker's span onto the next attempt's
/// `migration_link`; `decoder_checkpoint` carries the Backend's in-process incremental
/// decoder state so a retry can restore withheld text and buffered token IDs;
/// `completion_usage_mut` lets it take the replayed tokens back out of a retried
/// attempt's reported prompt.
pub trait HasTokenIds {
    fn token_ids(&self) -> &[TokenIdType];
    fn worker_trace_link(
        &self,
    ) -> Option<&dynamo_frontend_protocols::worker::preprocessor::TraceLink>;
    fn decoder_checkpoint(&self) -> Option<&DecoderCheckpoint>;
    fn completion_usage_mut(&mut self) -> Option<&mut CompletionUsage>;
}

impl HasTokenIds for BackendOutput {
    fn token_ids(&self) -> &[TokenIdType] {
        &self.token_ids
    }
    fn worker_trace_link(
        &self,
    ) -> Option<&dynamo_frontend_protocols::worker::preprocessor::TraceLink> {
        self.worker_trace_link.as_deref()
    }
    fn decoder_checkpoint(&self) -> Option<&DecoderCheckpoint> {
        self.jailed_text.as_ref()
    }
    fn completion_usage_mut(&mut self) -> Option<&mut CompletionUsage> {
        self.completion_usage.as_mut()
    }
}

impl HasTokenIds for LLMEngineOutput {
    fn token_ids(&self) -> &[TokenIdType] {
        &self.token_ids
    }
    fn worker_trace_link(
        &self,
    ) -> Option<&dynamo_frontend_protocols::worker::preprocessor::TraceLink> {
        self.worker_trace_link.as_deref()
    }
    fn decoder_checkpoint(&self) -> Option<&DecoderCheckpoint> {
        self.jailed_text.as_ref()
    }
    fn completion_usage_mut(&mut self) -> Option<&mut CompletionUsage> {
        self.completion_usage.as_mut()
    }
}

/// A classifier decision is terminal even when its client-visible error type
/// would normally identify a retryable worker failure.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub(crate) struct ClassifierRejection(#[source] pub(crate) DynamoError);

const MIGRATION_BLOCKING_REASONS: &[&str] = &[
    "request.cancelled",
    "request.deadline_exceeded",
    "backend.cancelled",
    "capacity.exhausted",
    "capacity.pool_exhausted",
];

fn blocks_migration(reason: &ErrorReason) -> bool {
    MIGRATION_BLOCKING_REASONS.contains(&reason.as_str())
}

fn is_migration_eligible(reason: &ErrorReason) -> bool {
    matches!(
        reason.as_str(),
        "transport.cannot_connect"
            | "transport.disconnected"
            | "transport.connection_timeout"
            | "backend.cannot_connect"
            | "backend.disconnected"
            | "backend.connection_timeout"
            | "backend.response_timeout"
            | "backend.engine_shutdown"
            | "backend.stream_incomplete"
            | "backend.worker_unavailable"
            | "backend.dispatch_cancelled"
            | "capacity.worker_overloaded"
    )
}

fn has_generation_artifact(request: &PreprocessedRequest) -> bool {
    request
        .extra_args
        .as_ref()
        .and_then(|extra| extra.pointer("/nvext/metadata_upload/kind"))
        .and_then(serde_json::Value::as_str)
        == Some("generation_artifact")
}

fn migratable_error_in_chain<'a>(err: &'a (dyn StdError + 'static)) -> Option<&'a DynamoError> {
    let mut migratable = None;
    let mut current = Some(err);
    while let Some(source) = current {
        if source.is::<ClassifierRejection>() {
            return None;
        }
        if let Some(error) = source.downcast_ref::<DynamoError>() {
            if blocks_migration(error.reason()) {
                return None;
            }
            if is_migration_eligible(error.reason()) {
                migratable.get_or_insert(error);
            }
        }
        current = source.source();
    }
    migratable
}

/// Check if an error chain indicates the request should be migrated.
pub fn is_migratable(err: &(dyn StdError + 'static)) -> bool {
    migratable_error_in_chain(err).is_some()
}

/// Whether a worker-scoped failure can be retried without violating an explicit route.
///
/// The phase is read after the failed attempt because disaggregated routing updates the
/// shared request tracker as it moves from prefill to decode. Session affinity does not
/// populate these explicit routing fields, so an invalidated affinity binding remains
/// eligible for migration.
fn is_migratable_for_request(
    request: &PreprocessedRequest,
    err: &(dyn StdError + 'static),
) -> bool {
    if !is_migratable(err) {
        return false;
    }

    let allows_phase = |phase| match explicit_target(request, phase) {
        Ok(None) => true,
        Ok(Some(target)) => {
            tracing::debug!(
                ?phase,
                worker_id = target.worker_id,
                dp_rank = ?target.dp_rank,
                "Migration disabled for explicitly pinned worker"
            );
            false
        }
        Err(error) => {
            tracing::warn!(?phase, %error, "Migration disabled for invalid explicit worker target");
            false
        }
    };

    let Some(tracker) = request.tracker.as_ref() else {
        // Without a tracker there is no authoritative current phase. Any explicit
        // phase target may be the hard pin that just failed, so do not guess.
        return [
            RequestPhase::Prefill,
            RequestPhase::Decode,
            RequestPhase::Aggregated,
        ]
        .into_iter()
        .all(allows_phase);
    };

    let phase = tracker.phase();
    allows_phase(phase)
}

// Includes the initial dispatch; a migration limit of zero still permits one worker.
struct AttemptBudget {
    remaining: u64,
    next: u64,
}

impl AttemptBudget {
    fn new(migration_limit: u32) -> Self {
        Self {
            remaining: u64::from(migration_limit) + 1,
            next: 0,
        }
    }

    fn take(&mut self) -> Option<u32> {
        let remaining = self.remaining.checked_sub(1)?;
        let attempt = u32::try_from(self.next).ok()?;
        self.remaining = remaining;
        self.next += 1;
        Some(attempt)
    }

    fn has_remaining(&self) -> bool {
        self.remaining > 0
    }

    fn disable(&mut self) {
        self.remaining = 0;
    }

    fn next(&self) -> u64 {
        self.next
    }

    fn last(&self) -> u32 {
        // A dispatched attempt always fits in u32, including at the maximum limit.
        self.next.saturating_sub(1) as u32
    }
}

pub struct Migration {
    migration_limit: u32,
    max_seq_len: Option<u32>,
    model_name: Arc<String>,
    metrics: Arc<Metrics>,
    /// A request migrates only when it carries a [`RequestContinuation`](dynamo_frontend_protocols::request_state::migration::RequestContinuation).
    requires_continuation: bool,
}

impl Migration {
    pub fn new(
        migration_limit: u32,
        max_seq_len: Option<u32>,
        model_name: String,
        metrics: Arc<Metrics>,
    ) -> Arc<Self> {
        tracing::debug!(
            "model {} migration limit {} max_seq_len {:?}",
            model_name,
            migration_limit,
            max_seq_len
        );
        Arc::new(Self {
            migration_limit,
            max_seq_len,
            model_name: Arc::new(model_name),
            metrics,
            requires_continuation: false,
        })
    }

    /// For a pipeline whose requests carry engine-native state that canonical
    /// replay does not rebuild: a request migrates only when its format
    /// supplies a [`RequestContinuation`](dynamo_frontend_protocols::request_state::migration::RequestContinuation).
    pub fn requiring_continuation(
        mdc: &ModelDeploymentCard,
        migration_limit: u32,
        max_seq_len: Option<u32>,
        metrics: Arc<Metrics>,
    ) -> Arc<Self> {
        Arc::new(Self {
            migration_limit,
            max_seq_len,
            model_name: Arc::new(mdc.display_name.clone()),
            metrics,
            requires_continuation: true,
        })
    }

    /// The retries `request` may make on this pipeline.
    fn retry_limit(&self, request: &PreprocessedRequest) -> u32 {
        if self.requires_continuation && request.continuation.is_none() {
            0
        } else {
            self.migration_limit
        }
    }

    pub fn from_mdc(
        mdc: &ModelDeploymentCard,
        migration_limit: u32,
        max_seq_len: Option<u32>,
        metrics: Arc<Metrics>,
    ) -> Arc<Self> {
        Self::new(
            migration_limit,
            max_seq_len,
            mdc.display_name.clone(),
            metrics,
        )
    }

    /// Wrap as a `PipelineOperator` over the given response type to
    /// disambiguate between the `Operator` impls on `Migration` since
    /// the response type doesn't appear in the struct.
    #[allow(clippy::type_complexity)]
    pub fn into_operator_for<Resp>(
        self: &Arc<Self>,
    ) -> Arc<
        PipelineOperator<
            SingleIn<PreprocessedRequest>,
            ManyOut<Annotated<Resp>>,
            SingleIn<PreprocessedRequest>,
            ManyOut<Annotated<Resp>>,
        >,
    >
    where
        Resp: Data + HasTokenIds,
    {
        Operator::into_operator(self)
    }
}

#[async_trait]
impl<Resp>
    Operator<
        SingleIn<PreprocessedRequest>,
        ManyOut<Annotated<Resp>>,
        SingleIn<PreprocessedRequest>,
        ManyOut<Annotated<Resp>>,
    > for Migration
where
    Resp: Data + HasTokenIds,
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
        next: ServerStreamingEngine<PreprocessedRequest, Annotated<Resp>>,
    ) -> Result<ManyOut<Annotated<Resp>>> {
        // NOTE: Keep the migration operator in the request path at limit zero. The limit controls
        // replacement attempts; RetryManager continues to own the initial attempt uniformly.
        let (preprocessed_request, context) = request.transfer(());
        let engine_ctx = context.context();
        let engine_ctx_ = engine_ctx.clone();
        let session_affinity = context
            .get_optional::<SessionAffinityId>(SESSION_AFFINITY_CONTEXT_KEY)
            .map_err(Error::msg)?
            .map(|session_id| session_id.as_ref().clone());
        let retries = self.retry_limit(&preprocessed_request);
        let retry_manager = RetryManager::build(
            engine_ctx,
            context.metadata().clone(),
            preprocessed_request,
            next,
            retries,
            self.max_seq_len,
            self.model_name.clone(),
            self.metrics.clone(),
            session_affinity,
        )
        .await?;
        Ok(ResponseStream::new(
            Box::pin(Migrated::Streaming(retry_manager)),
            engine_ctx_,
        ))
    }
}

/// Migration's response stream.
///
/// It reads each item of the active attempt where the attempt's stream returned it. Only a
/// migration, which awaits the next attempt's dispatch, runs as a future, and that future owns
/// the manager until it ends.
// The large variant is the one every item is read through. Boxing the manager to shrink the
// enum would cost an allocation per request and an indirection per item, for the sake of the
// rare variants.
#[allow(clippy::large_enum_variant)]
enum Migrated<Resp>
where
    Resp: Data + HasTokenIds,
{
    /// Reading the active attempt.
    Streaming(RetryManager<Resp>),
    /// Migrating on a failure of the active attempt: [`RetryManager::migrate_on`] in a future.
    /// Its output gives the manager back, with the failure when no next attempt started.
    Migrating(MigrationFuture<Resp>),
    /// Ended. The manager, and with it the attempt's stream, drops when the stream ends.
    Ended,
}

/// The future of [`Migrated::Migrating`].
type MigrationFuture<Resp> =
    Pin<Box<dyn Future<Output = (RetryManager<Resp>, Option<Annotated<Resp>>)> + Send>>;

impl<Resp> Stream for Migrated<Resp>
where
    Resp: Data + HasTokenIds,
{
    type Item = Annotated<Resp>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Option<Annotated<Resp>>> {
        let this = &mut *self;
        loop {
            match this {
                Migrated::Streaming(manager) => {
                    let Some(stream) = manager.next_stream.as_mut() else {
                        // `RetryManager::build` starts an attempt, and nothing clears it.
                        tracing::error!("Migration has no active attempt");
                        *this = Migrated::Ended;
                        return Poll::Ready(Some(Annotated::from_error("next_stream is None")));
                    };
                    // Edit the item inside the `Poll` the attempt's stream returned, and
                    // return that same value: taking it out and wrapping it again would
                    // move it twice more.
                    let mut poll = stream.poll_next_unpin(cx);
                    match &mut poll {
                        Poll::Pending => return poll,
                        Poll::Ready(None) => {
                            *this = Migrated::Ended;
                            return poll;
                        }
                        Poll::Ready(Some(response)) => {
                            if manager.accept(response) {
                                return poll;
                            }
                        }
                    }
                    let Poll::Ready(Some(response)) = poll else {
                        unreachable!("only a failure to migrate on gets here");
                    };
                    let Migrated::Streaming(mut manager) = std::mem::replace(this, Migrated::Ended)
                    else {
                        unreachable!("matched above");
                    };
                    *this = Migrated::Migrating(Box::pin(async move {
                        let failure = manager.migrate_on(response).await;
                        (manager, failure)
                    }));
                }
                Migrated::Migrating(future) => {
                    let (manager, failure) = ready!(future.as_mut().poll(cx));
                    *this = Migrated::Streaming(manager);
                    if failure.is_some() {
                        return Poll::Ready(failure);
                    }
                    // Read the next attempt's items in place, from the top.
                }
                Migrated::Ended => return Poll::Ready(None),
            }
        }
    }
}

struct MigrationEvent {
    migration_type: &'static str,
    started_at: Instant,
}

impl MigrationEvent {
    fn new(migration_type: &'static str) -> Self {
        Self {
            migration_type,
            started_at: Instant::now(),
        }
    }
}

struct RetryManager<Resp>
where
    Resp: Data + HasTokenIds,
{
    context: Arc<dyn AsyncEngineContext>,
    metadata: BTreeMap<String, String>,
    request: PreprocessedRequest,
    session_affinity: Option<SessionAffinityId>,
    next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<Resp>>,
    next_stream: Option<ManyOut<Annotated<Resp>>>,
    attempts: AttemptBudget,
    max_seq_len: Option<u32>,
    model_name: Arc<String>,
    metrics: Arc<Metrics>,
    /// Latest worker span pointer seen on the active stream; stamped as
    /// `migration_link` on the next retry. Populated by `track_response`.
    last_worker_link: Option<dynamo_frontend_protocols::worker::preprocessor::TraceLink>,
    /// Router-owned metadata for the active attempt. The router fills in its
    /// selected worker ID so a later migration can identify the failed worker.
    active_route_trace: Option<Arc<RouteTraceContext>>,
    /// Number of generated tokens delivered before the next migration.
    completed_tokens: usize,
    /// Failure that caused the next physical dispatch to be a migration retry.
    pending_migration: Option<MigrationCause>,
    /// Length of the client's prompt, before any delivered tokens were replayed onto it.
    prompt_len: usize,
    /// Incoming routing phase captured before any stage mutates the shared tracker.
    initial_phase: RequestPhase,
    /// Delivered tokens replayed in the active attempt's prompt. The worker counts them in its
    /// `prompt_tokens` although the client received them as completion.
    replayed_tokens: u32,
}

#[derive(Debug, Clone, Copy)]
struct MigrationCause {
    reason: ErrorType,
    /// `migration_type` label for the retry: which kind of failure caused it.
    migration_type: &'static str,
    from_worker_id: Option<u64>,
    /// The attempt that *failed*, not the retry it may schedule. `attempts.next()`
    /// has already been incremented past this by the time a failure surfaces,
    /// so recording that instead would name an attempt with no route span.
    attempt: u32,
}

impl<Resp> RetryManager<Resp>
where
    Resp: Data + HasTokenIds,
{
    #[allow(clippy::too_many_arguments)]
    pub async fn build(
        context: Arc<dyn AsyncEngineContext>,
        metadata: BTreeMap<String, String>,
        mut preprocessed_request: PreprocessedRequest,
        next: ServerStreamingEngine<PreprocessedRequest, Annotated<Resp>>,
        mut retries_left: u32,
        max_seq_len: Option<u32>,
        model_name: Arc<String>,
        metrics: Arc<Metrics>,
        session_affinity: Option<SessionAffinityId>,
    ) -> Result<Self> {
        // TODO: prompt_embeds take precedence over replayed token_ids. Disable migration for
        // embedding prompts until a retry can represent an embedding-based continuation.

        // TODO: Define a replay-capability contract for attempt-local decoder and sampler state.
        // A withheld hidden-stop-sequence prefix is now checkpointed across workers (see
        // `jail_seed` / `track_response`), but generated-token penalties and thinking-token
        // budgets are not.

        // Disable migration for structured-output (guided-decoding) requests.
        // Inference backends initialize the guided-decoding FSM (finite state machine) fresh
        // for every new request and only advance it on newly-generated tokens, not on
        // context/prompt tokens. Migrating a partial structured-output response would replay
        // already-generated tokens as context, causing the FSM to restart from the schema
        // root and producing duplicated or nested JSON. This applies to all backends
        // (vLLM, SGLang, TRT-LLM) equally. Propagate the error cleanly instead.
        if preprocessed_request
            .sampling_options
            .guided_decoding
            .is_some()
        {
            if retries_left > 0 {
                tracing::warn!(
                    "Guided-decoding request: migration disabled — FSM state is not transferable (applies to all backends)"
                );
            }
            retries_left = 0;
        }

        if preprocessed_request.sampling_options.n.unwrap_or(1) > 1 {
            if retries_left > 0 {
                tracing::warn!(
                    "n>1 request: migration disabled - per-choice generation state is not transferable"
                );
            }
            retries_left = 0;
        }
        if has_generation_artifact(&preprocessed_request) {
            if retries_left > 0 {
                tracing::warn!(
                    "Generation-artifact request: migration disabled because capture state cannot be replayed"
                );
            }
            retries_left = 0;
        }
        if !crate::lora_routing::allows_replay(&preprocessed_request) {
            retries_left = 0;
            preprocessed_request.migration_state = None;
        }
        if retries_left > 0 {
            preprocessed_request.migration_state = Some(Default::default());
        }
        let prompt_len = preprocessed_request.token_ids.len();
        let initial_phase = preprocessed_request.phase();
        let mut slf = Self {
            context,
            metadata,
            request: preprocessed_request,
            session_affinity,
            next_generate: next,
            next_stream: None,
            attempts: AttemptBudget::new(retries_left),
            max_seq_len,
            model_name,
            metrics,
            last_worker_link: None,
            active_route_trace: None,
            completed_tokens: 0,
            pending_migration: None,
            prompt_len,
            initial_phase,
            replayed_tokens: 0,
        };
        slf.new_stream(None).await?;
        if slf.attempts.has_remaining() {
            slf.exceed_max_seq_len(0); // disable migration if prompt len > max_seq_len
        }
        slf.release_replay_state_if_final();
        Ok(slf)
    }

    /// The next response, read as [`Migrated`] reads it: the tests drive the manager through
    /// this.
    #[cfg(test)]
    async fn next(&mut self) -> Option<Annotated<Resp>> {
        loop {
            let response_stream = match self.next_stream.as_mut() {
                Some(stream) => stream,
                None => {
                    tracing::error!("next() called with next_stream is None - should not happen");
                    return Some(Annotated::from_error("next_stream is None"));
                }
            };
            let mut response = response_stream.next().await?;
            if self.accept(&mut response) {
                return Some(response);
            }
            if let Some(response) = self.migrate_on(response).await {
                return Some(response);
            }
        }
    }

    /// Take `response` from the active attempt as it is, unless it is a failure to migrate
    /// on: then return `false` and leave it to [`migrate_on`](Self::migrate_on).
    ///
    /// Edits `response` in place, so the response stream returns the item where the attempt's
    /// stream put it.
    fn accept(&mut self, response: &mut Annotated<Resp>) -> bool {
        if let Some(err) = response.error.as_ref() {
            if is_migratable_for_request(&self.request, err) {
                return false;
            }
            // The stream host parks the classifier lifecycle on any
            // type-migratable failure, but an explicit worker pin can
            // veto the retry here. Nothing will claim the parked
            // lifecycle, so abort it with the cause now rather than
            // letting Drop emit a late, cause-less event.
            self.abort_request_lifecycle(err);
        }
        self.track_response(response);
        self.rebase_usage(response);
        true
    }

    /// Migrate on `response`, a migratable failure of the active attempt: start the next
    /// attempt and return `None`, so the caller reads on from it. When no attempt can start,
    /// return `response` to the client.
    async fn migrate_on(&mut self, mut response: Annotated<Resp>) -> Option<Annotated<Resp>> {
        let Some(err) = response.error.as_ref() else {
            return Some(response);
        };
        // Check if this is a migratable error that should trigger stream recreation.
        let Some(migration_error) = migratable_error_in_chain(err) else {
            tracing::warn!(class = %err.class(), reason = %err.reason(), "Migration eligibility had no semantic error");
            return None;
        };
        if !self.attempts.has_remaining() {
            let route_trace = self.active_route_trace.clone();
            self.record_migration_exhausted(MigrationCause {
                reason: migration_error.error_type(),
                migration_type: frontend_service::migration_type::ONGOING_REQUEST,
                from_worker_id: route_trace
                    .as_deref()
                    .and_then(RouteTraceContext::selected_worker_id),
                attempt: self.failed_attempt(route_trace.as_deref()),
            });
            // The stream host parked the lifecycle on this
            // failure. The client receives this worker error
            // (below), so the classifier's abort cause must be
            // the same error, not the synthetic exhaustion
            // error `new_stream` would otherwise abort with.
            self.abort_request_lifecycle(err);
        } else {
            self.queue_migration(
                migration_error.error_type(),
                frontend_service::migration_type::ONGOING_REQUEST,
                self.active_route_trace.clone(),
            );
        }
        tracing::warn!(class = %err.class(), reason = %err.reason(), "Stream disconnected, recreating stream");
        let migration_event =
            MigrationEvent::new(frontend_service::migration_type::ONGOING_REQUEST);
        // NOTE: Delegate exhaustion to new_stream so retry accounting has one owner.
        // When no replacement is established, preserve the triggering stream error.
        if let Err(err) = self.new_stream(Some(migration_event)).await {
            let error = DynamoError::from(err.as_ref());
            tracing::warn!(class = %error.class(), reason = %error.reason(), "Cannot recreate stream");
        } else {
            self.release_replay_state_if_final();
            return None;
        }
        self.track_response(&response);
        self.rebase_usage(&mut response);
        Some(response)
    }

    /// Abort any classifier lifecycle parked for a retry this request will not
    /// make. No-op when nothing is parked.
    fn abort_request_lifecycle(&self, error: &AbortCause) {
        if let Some(state) = self.request.migration_state.as_ref() {
            state.abort_request_lifecycle(Some(error));
        }
    }

    /// Dispatch the initial request or a replacement and record the migration outcome.
    async fn new_stream(&mut self, mut migration_event: Option<MigrationEvent>) -> Result<()> {
        if !self.attempts.has_remaining() {
            if let Some(cause) = self.pending_migration.take() {
                self.record_migration_exhausted(cause);
            }
            self.record_migration_outcome(
                migration_event.as_ref(),
                frontend_service::migration_outcome::FAILURE,
            );
            let error = Error::msg("Migration limit exhausted");
            self.abort_request_lifecycle(error.as_ref());
            return Err(error);
        }
        while let Some(attempt) = self.attempts.take() {
            // A cancelled request skips the hook and takes the cancel path below.
            if attempt > 0
                && !(self.context.is_stopped() || self.context.is_killed())
                && let Some(continuation) = self.request.continuation.clone()
                && let Err(reason) =
                    continuation.next_attempt(self.completed_tokens, &mut self.request)
            {
                // Fail with the queued cause's type, as the client sees it.
                let error_type = self
                    .pending_migration
                    .take()
                    .map_or(ErrorType::Internal, |cause| cause.reason);
                self.record_migration_outcome(
                    migration_event.as_ref(),
                    frontend_service::migration_outcome::FAILURE,
                );
                let error = DynamoError::builder()
                    .error_type(error_type)
                    .message(format!("request cannot migrate: {reason}"))
                    .build();
                self.abort_request_lifecycle(&error);
                return Err(error.into());
            }
            let migration = self.pending_migration.take();
            if let Some(cause) = migration {
                self.metrics
                    .inc_migration(&self.model_name, cause.migration_type);
            }
            // Once any chunks have arrived from a previous attempt, stamp
            // that worker's span as `migration_link` so the next worker's
            // span renders an OTel Link back to it. Guarded so the initial
            // attempt doesn't clobber a `migration_link` set upstream.
            if let Some(link) = self.last_worker_link.as_ref() {
                self.request.migration_link = Some(link.clone());
            }
            // Attempts share the retained media. The final one takes it: inline media can be
            // megabytes per request, and nothing replays it once no attempt remains.
            let final_media = self.take_media_if_final();
            let mut attempt_request =
                replay_request(&self.request, (attempt > 0).then_some(self.prompt_len));
            if final_media.is_some() {
                attempt_request.multi_modal_data = final_media;
            }
            let mut request = Context::with_id_and_metadata(
                attempt_request,
                self.context.id().to_string(),
                self.metadata.clone(),
            );
            let route_trace = attach_route_trace_context(
                &mut request,
                RouteTraceContext::new(
                    attempt,
                    migration.map(|migration| migration.reason),
                    migration.and_then(|migration| migration.from_worker_id),
                    self.completed_tokens,
                ),
            );
            if let Some(session_affinity) = self.session_affinity.as_ref() {
                request.insert(SESSION_AFFINITY_CONTEXT_KEY, session_affinity.clone());
            }
            let attempt_context = request.context();
            self.context.link_child(attempt_context.clone());
            if self.context.is_stopped() || self.context.is_killed() {
                if let Some(cause) = migration {
                    tracing::info!(
                        target: "request_span",
                        {
                            { "request.attempt" } = attempt,
                            { "migration.is_retry" } = true,
                            { "migration.reason" } = error_type_name(cause.reason),
                            { "migration.from_worker_id" } = cause.from_worker_id,
                            { "migration.tokens_completed" } = self.completed_tokens
                        },
                        "migration cancelled before worker dispatch"
                    );
                } else {
                    tracing::info!(
                        target: "request_span",
                        {
                            { "request.attempt" } = attempt,
                            { "migration.is_retry" } = false
                        },
                        "request cancelled before worker dispatch"
                    );
                }
                self.record_migration_outcome(
                    migration_event.as_ref(),
                    frontend_service::migration_outcome::CANCELLED,
                );
                let error = DynamoError::builder()
                    .error_type(ErrorType::Cancelled)
                    .message(format!(
                        "Context id {} is stopped or killed",
                        self.context.id()
                    ))
                    .build();
                self.abort_request_lifecycle(&error);
                return Err(error.into());
            }
            let source_guards = self
                .request
                .multi_modal_data
                .as_ref()
                .into_iter()
                .flat_map(|media| media.values())
                .flatten()
                .filter_map(|item| match item {
                    MultimodalData::Decoded(descriptor) => descriptor.source_storage.clone(),
                    _ => None,
                })
                .collect::<Vec<_>>();
            if !source_guards.is_empty() {
                attach_first_response_guard(&mut request, Arc::new(source_guards));
            }
            let replayed_tokens = self.replayed_prompt_tokens();
            // This dispatch is a committed retry; it re-books the request ID.
            if let Some(release) = self
                .request
                .migration_state
                .as_ref()
                .and_then(MigrationState::take_prefill_release)
            {
                release.release().await;
            }
            if attempt > 0
                && let Some(tracker) = self.request.tracker.as_ref()
            {
                tracker.begin_retry();
                let _permit = tracker.set_phase(self.initial_phase).await;
            }
            let response_stream = self.next_generate.generate(request).await;
            match response_stream {
                Ok(next_stream) => {
                    // A dispatch cancelled before its response prologue returns `Ok` empty,
                    // so a stopped context here means the client left during the handshake.
                    // The parent stops its children before itself, so check the attempt too.
                    let outcome = if self.context.is_stopped()
                        || self.context.is_killed()
                        || attempt_context.is_stopped()
                        || attempt_context.is_killed()
                    {
                        frontend_service::migration_outcome::CANCELLED
                    } else {
                        frontend_service::migration_outcome::SUCCESS
                    };
                    self.record_migration_outcome(migration_event.as_ref(), outcome);
                    self.active_route_trace = Some(route_trace);
                    self.next_stream = Some(next_stream);
                    self.replayed_tokens = replayed_tokens;
                    return Ok(());
                }
                Err(err) if is_migratable_for_request(&self.request, err.as_ref()) => {
                    let Some(migration_error) = migratable_error_in_chain(err.as_ref()) else {
                        let error = DynamoError::from(err.as_ref());
                        tracing::warn!(class = %error.class(), reason = %error.reason(), "Migration eligibility had no semantic error");
                        return Err(err);
                    };
                    let reason = migration_error.error_type();
                    if migration_event.is_none() {
                        migration_event = Some(MigrationEvent::new(
                            frontend_service::migration_type::NEW_REQUEST,
                        ));
                    }
                    if !self.attempts.has_remaining() {
                        let cause = MigrationCause {
                            reason,
                            migration_type: frontend_service::migration_type::NEW_REQUEST,
                            from_worker_id: route_trace.selected_worker_id(),
                            attempt: route_trace.attempt(),
                        };
                        self.record_migration_exhausted(cause);
                        self.record_migration_outcome(
                            migration_event.as_ref(),
                            frontend_service::migration_outcome::FAILURE,
                        );
                        self.abort_request_lifecycle(err.as_ref());
                        return Err(err);
                    }
                    self.queue_migration(
                        reason,
                        frontend_service::migration_type::NEW_REQUEST,
                        Some(route_trace),
                    );
                    tracing::warn!(class = %migration_error.class(), reason = %migration_error.reason(), "Creating new stream, retrying");
                }
                Err(err) => {
                    let outcome =
                        if error::match_error_chain(err.as_ref(), &[ErrorType::Cancelled], &[]) {
                            frontend_service::migration_outcome::CANCELLED
                        } else {
                            frontend_service::migration_outcome::FAILURE
                        };
                    self.record_migration_outcome(migration_event.as_ref(), outcome);
                    self.abort_request_lifecycle(err.as_ref());
                    return Err(err);
                }
            }
        }
        self.record_migration_outcome(
            migration_event.as_ref(),
            frontend_service::migration_outcome::FAILURE,
        );
        let error = Error::msg("Migration limit exhausted");
        self.abort_request_lifecycle(error.as_ref());
        Err(error)
    }

    /// The attempt a failure belongs to. Prefers the attempt's own trace
    /// context; falls back to the last dispatched attempt when there is none.
    fn failed_attempt(&self, route_trace: Option<&RouteTraceContext>) -> u32 {
        route_trace.map_or_else(|| self.attempts.last(), RouteTraceContext::attempt)
    }

    /// Save the failed attempt and its metric label for the next retry.
    fn queue_migration(
        &mut self,
        reason: ErrorType,
        migration_type: &'static str,
        route_trace: Option<Arc<RouteTraceContext>>,
    ) {
        let from_worker_id = route_trace
            .as_deref()
            .and_then(RouteTraceContext::selected_worker_id);
        self.pending_migration = Some(MigrationCause {
            reason,
            migration_type,
            from_worker_id,
            attempt: self.failed_attempt(route_trace.as_deref()),
        });
        tracing::info!(
            target: "request_span",
            {
                { "request.attempt" } = self.attempts.next(),
                { "migration.is_retry" } = true,
                { "migration.reason" } = error_type_name(reason),
                { "migration.from_worker_id" } = from_worker_id,
                { "migration.tokens_completed" } = self.completed_tokens
            },
            "migration retry scheduled"
        );
    }

    fn record_migration_exhausted(&self, cause: MigrationCause) {
        tracing::warn!(
            target: "request_span",
            {
                { "request.attempt" } = cause.attempt,
                { "migration.is_retry" } = true,
                { "migration.reason" } = error_type_name(cause.reason),
                { "migration.from_worker_id" } = cause.from_worker_id,
                { "migration.tokens_completed" } = self.completed_tokens
            },
            "migration retries exhausted"
        );
    }

    fn record_migration_outcome(&self, migration_event: Option<&MigrationEvent>, outcome: &str) {
        if let Some(event) = migration_event {
            self.metrics.observe_migration_duration(
                &self.model_name,
                event.migration_type,
                outcome,
                event.started_at.elapsed(),
            );
        }
    }

    fn track_response(&mut self, response: &Annotated<Resp>) {
        let llm_engine_output = match response.data.as_ref() {
            Some(output) => output,
            None => return,
        };
        let token_ids = llm_engine_output.token_ids();
        // Pure telemetry for the migration lifecycle events, so it has to count
        // the final allowed attempt as well. `new_stream` consumes
        // the attempt budget *before* dispatching, so that attempt runs with the
        // counter already at zero; keeping this behind the replay guard below
        // would drop its tokens from `migration retries exhausted`.
        self.completed_tokens += token_ids.len();

        // Everything past this point rebuilds replay state for a *future*
        // attempt. Once no retry can happen there is nothing to replay onto,
        // so leave the request untouched.
        if !self.attempts.has_remaining() {
            return;
        }
        // Capture the worker's engine.generate span pointer so a future
        // migration retry can render an OTel Link back to it. The adapter
        // stamps this on the first non-empty chunk; subsequent chunks may
        // also carry it. Keep the most-recently-seen value.
        if let Some(link) = llm_engine_output.worker_trace_link() {
            self.last_worker_link = Some(link.clone());
        }
        // Snapshot the Backend's complete in-process decoder checkpoint. Overwrite it on
        // every chunk (`None` once fully resolved) so a future retry replays exactly the
        // last known-good buffered IDs and stop-filter text, never stale state.
        self.request.jail_seed = llm_engine_output.decoder_checkpoint().cloned();
        let output_len = u32::try_from(token_ids.len()).unwrap_or(u32::MAX);
        if self.exceed_max_seq_len(output_len) {
            return;
        }
        // NOTE: A zero remaining token budget is not retry-budget exhaustion. Backends remain
        // authoritative for deciding how generation terminates at max_tokens.
        if let Some(max_tokens) = self.request.stop_conditions.max_tokens {
            self.request.stop_conditions.max_tokens = Some(max_tokens.saturating_sub(output_len));
        }
        if let Some(min_tokens) = self.request.stop_conditions.min_tokens {
            self.request.stop_conditions.min_tokens = Some(min_tokens.saturating_sub(output_len));
        }
        if !token_ids.is_empty() {
            Arc::make_mut(&mut self.request.token_ids).extend(token_ids.iter().copied());
        }
    }

    /// Once no further attempt can be dispatched, the prompt and any URL or inline media are
    /// only replay state: the dispatched attempt holds what it needs for as long as it needs
    /// it. Release both so a long prompt or a large inline payload is not pinned for the rest
    /// of the response stream.
    fn release_replay_state_if_final(&mut self) {
        if !self.attempts.has_remaining() && !self.request.token_ids.is_empty() {
            self.request.token_ids = Arc::default();
        }
        drop(self.take_media_if_final());
    }

    /// Once no further attempt can be dispatched, URL and inline `data:` media is only replay
    /// state, like the prompt. Hand it to the caller so a multi-megabyte inline video is not
    /// pinned for the rest of the response stream. Frontend-decoded media stays: its
    /// descriptors own registered memory, and this change does not alter that lifetime.
    fn take_media_if_final(&mut self) -> Option<Arc<MultimodalDataMap>> {
        if self.attempts.has_remaining() {
            return None;
        }
        let holds_decoded = self.request.multi_modal_data.as_ref().is_some_and(|media| {
            media
                .values()
                .flatten()
                .any(|item| matches!(item, MultimodalData::Decoded(_)))
        });
        if holds_decoded {
            return None;
        }
        self.request.multi_modal_data.take()
    }

    /// Delivered tokens the next dispatch carries in its prompt. A prompt-embedding request is
    /// sized by its embeddings, which take precedence over the replayed token IDs.
    fn replayed_prompt_tokens(&self) -> u32 {
        if self.request.prompt_embeds.is_some() {
            return 0;
        }
        let replayed = self.request.token_ids.len().saturating_sub(self.prompt_len);
        u32::try_from(replayed).unwrap_or(u32::MAX)
    }

    /// Moves the replayed tokens in a retried attempt's usage from prompt to completion: the
    /// worker counts them as prompt, and its completion count covers only its own attempt. The
    /// total is unchanged. Prefix-cache hits are prefixes and the client's prompt is a prefix of
    /// the replayed one, so the cached count is capped at the client's prompt. The worker's
    /// completion details cover only its own attempt, so they are dropped; the frontend's
    /// reasoning estimate, which sees every delivered token, fills `reasoning_tokens` instead.
    fn rebase_usage(&self, response: &mut Annotated<Resp>) {
        if self.replayed_tokens == 0 {
            return;
        }
        let Some(usage) = response
            .data
            .as_mut()
            .and_then(HasTokenIds::completion_usage_mut)
        else {
            return;
        };
        usage.prompt_tokens = usage.prompt_tokens.saturating_sub(self.replayed_tokens);
        usage.completion_tokens = usage.completion_tokens.saturating_add(self.replayed_tokens);
        if let Some(cached) = usage
            .prompt_tokens_details
            .as_mut()
            .and_then(|details| details.cached_tokens.as_mut())
        {
            *cached = (*cached).min(usage.prompt_tokens);
        }
        usage.completion_tokens_details = None;
    }

    /// Returns `true` if the tracked request token length plus `new_output_len`
    /// exceeds the configured max_seq_len, in which case migration is disabled.
    fn exceed_max_seq_len(&mut self, new_output_len: u32) -> bool {
        if let Some(max_seq_len) = self.max_seq_len {
            let total_len = self.request.token_ids.len() as u32 + new_output_len;
            if total_len > max_seq_len {
                tracing::warn!(
                    "Sequence length {} exceeds migration max_seq_len {}, \
                     disabling migration",
                    total_len,
                    max_seq_len
                );
                self.metrics
                    .inc_migration_max_seq_len_exceeded(&self.model_name);
                self.attempts.disable();
                self.release_replay_state_if_final();
                return true;
            }
        }
        false
    }
}

/// Reconstruct the logical multimodal prefix on the outgoing attempt. The stored
/// routing prompt remains the original, even across multiple retries.
fn replay_request(
    request: &PreprocessedRequest,
    original_prompt_len: Option<usize>,
) -> PreprocessedRequest {
    let mut attempt_request = request.clone();
    if let Some(prompt_len) = original_prompt_len
        && let Some(mm) = attempt_request.mm_routing_info.as_mut()
        && !mm.routing_token_ids.is_empty()
        && let Some(replayed) = attempt_request.token_ids.get(prompt_len..)
        && !replayed.is_empty()
    {
        if mm.expanded_prompt_len > 0 {
            mm.routing_token_ids.truncate(mm.expanded_prompt_len);
        }
        mm.routing_token_ids.extend_from_slice(replayed);
        mm.expanded_prompt_len = mm.routing_token_ids.len();
    }
    attempt_request
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_frontend_protocols::{
        request_state::tracker::RequestTracker,
        worker::{
            GuidedDecodingOptions, OutputOptions, SamplingOptions, StopConditions,
            preprocessor::RoutingHints,
        },
    };
    use dynamo_metrics::request::Metrics;
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};
    use dynamo_runtime::pipeline::AsyncEngine;
    use dynamo_runtime::pipeline::context::Controller;
    use dynamo_runtime::protocols::maybe_error::MaybeError;
    use futures::stream;
    use std::sync::atomic::{AtomicU32, Ordering};
    use tokio::sync::mpsc;

    const TEST_MODEL: &str = "test-model";

    #[tokio::test]
    async fn migration_warnings_keep_worker_diagnostics_private() {
        use std::{fmt::Write as _, sync::Mutex};
        use tracing::field::{Field, Visit};
        use tracing_subscriber::layer::{Context as LayerContext, Layer, SubscriberExt};

        const SECRET: &str = "opaque:///private?token=migration-secret";
        struct Fields(String);
        impl Visit for Fields {
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                write!(self.0, "{}={value:?} ", field.name()).unwrap();
            }
        }
        struct Capture(Arc<Mutex<Vec<String>>>);
        impl<S: tracing::Subscriber> Layer<S> for Capture {
            fn on_event(&self, event: &tracing::Event<'_>, _: LayerContext<'_, S>) {
                if *event.metadata().level() == tracing::Level::WARN {
                    let mut fields = Fields(String::new());
                    event.record(&mut fields);
                    self.0.lock().unwrap().push(fields.0);
                }
            }
        }
        struct FailingWorker {
            dispatch: bool,
            calls: Arc<AtomicU32>,
        }
        #[async_trait]
        impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>
            for FailingWorker
        {
            async fn generate(
                &self,
                request: SingleIn<PreprocessedRequest>,
            ) -> Result<ManyOut<Annotated<BackendOutput>>> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let error = DynamoError::builder()
                    .error_type(ErrorType::Disconnected)
                    .diagnostic(SECRET)
                    .build();
                if self.dispatch {
                    return Err(error.into());
                }
                Ok(ResponseStream::new(
                    Box::pin(stream::iter(vec![Annotated::from_err(error)])),
                    request.context(),
                ))
            }
        }
        let captured = Arc::new(Mutex::new(Vec::new()));
        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let subscriber = tracing_subscriber::registry().with(Capture(captured.clone()));
        tracing::subscriber::with_default(subscriber, || {
            futures::executor::block_on(async {
                for (runtime, dispatch) in [(true, false), (false, true)] {
                    let mut request = create_mock_request(1);
                    if runtime {
                        request.routing_mut().runtime_lora.lora_resolution_version =
                            Some(dynamo_lora::runtime::RUNTIME_LORA_PROTOCOL_VERSION);
                    }
                    let calls = Arc::new(AtomicU32::new(0));
                    let result = RetryManager::build(
                        Arc::new(Controller::new(uuid::Uuid::new_v4().to_string())),
                        BTreeMap::new(),
                        request,
                        Arc::new(FailingWorker {
                            dispatch,
                            calls: calls.clone(),
                        }),
                        1,
                        None,
                        Arc::new(TEST_MODEL.into()),
                        Arc::new(Metrics::new()),
                        None,
                    )
                    .await;
                    if dispatch {
                        assert!(result.is_err());
                        assert_eq!(calls.load(Ordering::SeqCst), 2);
                    } else {
                        assert!(result.unwrap().next().await.unwrap().is_error());
                        assert_eq!(calls.load(Ordering::SeqCst), 1);
                    }
                }
            })
        });
        let warnings = captured.lock().unwrap().join("\n");
        assert!(warnings.contains("Stream disconnected, recreating stream"));
        assert!(warnings.contains("Creating new stream, retrying"));
        assert!(!warnings.contains(SECRET), "{warnings}");
    }

    fn migration_duration_count(metrics: &Metrics, migration_type: &str, outcome: &str) -> u64 {
        metrics.get_migration_duration_sample_count(TEST_MODEL, migration_type, outcome)
    }

    // a stalled/frozen worker's stream-inactivity timeout surfaces as
    // ErrorType::ResponseTimeout (push_router fault detection). It must be
    // migratable so the request fails over instead of hanging to the stream
    // timeout. A StreamIncomplete backend error (a truncated stream from a
    // departed worker) is likewise migratable.
    #[test]
    fn stall_and_incomplete_stream_errors_are_migratable() {
        let response_timeout = DynamoError::builder()
            .error_type(ErrorType::ResponseTimeout)
            .message("backend response inactivity timeout")
            .build();
        assert!(
            is_migratable(&response_timeout),
            "ResponseTimeout (stalled worker) must be migratable"
        );

        let stream_incomplete = DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::StreamIncomplete))
            .message("stream ended before completion")
            .build();
        assert!(
            is_migratable(&stream_incomplete),
            "StreamIncomplete (truncated stream from departed worker) must be migratable"
        );
    }

    // Migration short-circuits on any blocking semantic reason in the chain, so
    // pre_stream_failure_error must withhold those reasons before attaching a cause.
    #[test]
    fn pre_stream_failure_with_migration_sensitive_cause_is_still_migratable() {
        use dynamo_runtime::pipeline::network::StreamPrologueError;
        use dynamo_runtime::pipeline::network::egress::addressed_router::pre_stream_failure_error;

        for &(error_type, reason) in &[
            (ErrorType::Cancelled, "request.cancelled"),
            (ErrorType::DeadlineExceeded, "request.deadline_exceeded"),
            (
                ErrorType::Backend(BackendError::Cancelled),
                "backend.cancelled",
            ),
            (ErrorType::ResourceExhausted, "capacity.pool_exhausted"),
            (ErrorType::CapacityExhausted, "capacity.exhausted"),
        ] {
            let worker_error = DynamoError::builder()
                .error_type(error_type)
                .reason(ErrorReason::new(reason).unwrap())
                .message("no capacity on the downstream worker")
                .build();

            assert!(!is_migratable(&worker_error), "{reason} setup");

            let err = pre_stream_failure_error(StreamPrologueError::new(
                format!("Generate Error: {worker_error}"),
                worker_error,
            ));
            assert!(
                is_migratable(&err),
                "a {reason} worker error must not make a pre-stream failure stop migrating"
            );
            assert!(
                std::error::Error::source(&err).is_none(),
                "a {reason} cause must be withheld"
            );
            if reason == "backend.cancelled" {
                assert_eq!(err.error_type(), ErrorType::Unavailable);
                assert_eq!(err.reason().as_str(), "backend.dispatch_cancelled");
                assert!(!error::match_error_chain(
                    &err,
                    &[ErrorType::CannotConnect],
                    &[]
                ));
            }
        }

        let nested = DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::InvalidArgument))
            .message("downstream worker rejected the request")
            .cause(
                DynamoError::builder()
                    .error_type(ErrorType::ResourceExhausted)
                    .message("no capacity on the downstream worker")
                    .build(),
            )
            .build();
        let err = pre_stream_failure_error(StreamPrologueError::new(
            "Generate Error: downstream worker rejected the request",
            nested,
        ));
        assert!(is_migratable(&err));
        assert!(std::error::Error::source(&err).is_none());

        let worker_error = DynamoError::builder()
            .error_type(ErrorType::WorkerOverloaded)
            .reason(ErrorReason::new("capacity.worker_overloaded").unwrap())
            .message("selected worker is full")
            .build();
        let err = pre_stream_failure_error(StreamPrologueError::new(
            "Generate Error: selected worker is full",
            worker_error,
        ));
        assert!(is_migratable(&err));
        let source = std::error::Error::source(&err)
            .and_then(|source| source.downcast_ref::<DynamoError>())
            .expect("worker-scoped cause must remain attached");
        assert_eq!(source.reason().as_str(), "capacity.worker_overloaded");
    }

    #[test]
    fn pre_stream_validation_refusal_is_not_a_transport_failure() {
        use dynamo_runtime::pipeline::network::StreamPrologueError;
        use dynamo_runtime::pipeline::network::egress::addressed_router::pre_stream_failure_error;

        for error_type in [
            ErrorType::InvalidArgument,
            ErrorType::Backend(BackendError::InvalidArgument),
            ErrorType::InvalidRequest,
            ErrorType::NotImplemented,
        ] {
            let worker_error = DynamoError::builder()
                .error_type(error_type)
                .message("missing kwargs_data")
                .build();
            let err = pre_stream_failure_error(StreamPrologueError::new(
                format!("Generate Error: {worker_error}"),
                worker_error,
            ));
            assert_eq!(
                err.class(),
                if error_type == ErrorType::NotImplemented {
                    ErrorType::NotImplemented
                } else {
                    ErrorType::InvalidRequest
                },
                "{error_type:?}"
            );
            assert!(
                !error::match_error_chain(&err, &[ErrorType::CannotConnect], &[]),
                "{error_type:?} must not carry a CannotConnect ancestor"
            );
            assert!(!is_migratable(&err), "{error_type:?} must not migrate");
        }

        let mut failures = vec![StreamPrologueError::from_message(
            "Generate Error: legacy worker",
        )];
        for error_type in [
            ErrorType::Backend(BackendError::EngineShutdown),
            ErrorType::Internal,
            ErrorType::Backend(BackendError::Unknown),
            ErrorType::Conflict,
        ] {
            failures.push(StreamPrologueError::new(
                "Generate Error: worker failure",
                DynamoError::builder()
                    .error_type(error_type)
                    .message("worker failure")
                    .build(),
            ));
        }
        for prologue in failures {
            let err = pre_stream_failure_error(prologue);
            assert_eq!(err.error_type(), ErrorType::CannotConnect, "{err}");
            assert!(is_migratable(&err), "{err}");
        }
    }

    // dynamo-runtime cannot import this module, so the addressed router keeps a copy.
    #[test]
    fn migration_sensitive_reasons_match_the_blocking_set() {
        use dynamo_runtime::pipeline::network::egress::addressed_router::testing::migration_sensitive_error_reasons;

        let router_reasons = migration_sensitive_error_reasons();
        let missing_from_router: Vec<_> = MIGRATION_BLOCKING_REASONS
            .iter()
            .filter(|reason| !router_reasons.contains(reason))
            .collect();
        let missing_from_here: Vec<_> = router_reasons
            .iter()
            .filter(|reason| !MIGRATION_BLOCKING_REASONS.contains(reason))
            .collect();

        assert!(
            missing_from_router.is_empty() && missing_from_here.is_empty(),
            "MIGRATION_BLOCKING_REASONS and MIGRATION_SENSITIVE_ERROR_REASONS must match: \
             missing from addressed_router.rs: {missing_from_router:?}; \
             missing from migration.rs: {missing_from_here:?}"
        );
    }

    // A worker's size rejection fails identically on every worker, so neither its
    // ACK form nor its pre-stream form, after the prologue's wire round trip, may
    // resend the unchanged request.
    #[test]
    fn worker_size_rejection_is_not_migratable() {
        use dynamo_runtime::pipeline::network::egress::addressed_router::pre_stream_failure_error;
        use dynamo_runtime::pipeline::network::egress::tcp_client::max_message_size_error;
        use dynamo_runtime::pipeline::network::{ResponseStreamPrologue, StreamPrologueError};

        let rejection = max_message_size_error(std::io::Error::other("7315 bytes"));
        assert!(!is_migratable(&rejection));

        let prologue = ResponseStreamPrologue {
            error: Some(rejection.to_string()),
            typed_error: Some(rejection),
        };
        let delivered: ResponseStreamPrologue =
            serde_json::from_slice(&serde_json::to_vec(&prologue).unwrap()).unwrap();
        let err = pre_stream_failure_error(StreamPrologueError::new(
            "Generate Error",
            delivered.typed_error.unwrap(),
        ));
        assert_eq!(err.class(), ErrorType::PayloadTooLarge, "{err}");
        assert!(!is_migratable(&err), "{err}");
    }

    #[test]
    fn worker_unavailable_is_migratable_but_pool_unavailable_is_not() {
        assert!(is_migratable(&migratable_error(
            ErrorType::WorkerUnavailable
        )));
        assert!(!is_migratable(&migratable_error(ErrorType::Unavailable)));
    }

    // Guard: genuinely non-migratable errors stay non-migratable.
    #[test]
    fn terminal_error_types_are_not_migratable() {
        for et in [
            ErrorType::Cancelled,
            ErrorType::DeadlineExceeded,
            ErrorType::ResourceExhausted,
        ] {
            let err = DynamoError::builder().error_type(et).message("x").build();
            assert!(!is_migratable(&err), "{et:?} must not be migratable");
            let wrapped = DynamoError::builder()
                .error_type(ErrorType::CannotConnect)
                .message("outer transport error")
                .cause(err)
                .build();
            assert!(
                !is_migratable(&wrapped),
                "{et:?} must block migration through a retryable outer error"
            );
        }
    }

    fn migratable_error(error_type: ErrorType) -> DynamoError {
        DynamoError::builder()
            .error_type(error_type)
            .message("worker failed")
            .build()
    }

    #[tokio::test]
    async fn explicit_worker_pin_blocks_migration_for_worker_failures() {
        let tracker = Arc::new(RequestTracker::new());
        let mut request = create_mock_request(1);
        request.tracker = Some(tracker.clone());
        request.routing = Some(RoutingHints {
            backend_instance_id: Some(7),
            ..Default::default()
        });

        for phase in [
            RequestPhase::Aggregated,
            RequestPhase::Prefill,
            RequestPhase::Decode,
        ] {
            let permit = tracker.set_phase(phase).await;
            for error_type in [ErrorType::Disconnected, ErrorType::WorkerOverloaded] {
                let error = migratable_error(error_type);
                assert!(
                    !is_migratable_for_request(&request, &error),
                    "backend pin must block {error_type:?} migration during {phase:?}"
                );
            }
            drop(permit);
        }
    }

    #[tokio::test]
    async fn phase_specific_pin_only_blocks_its_matching_phase() {
        let error = migratable_error(ErrorType::WorkerOverloaded);

        let prefill_tracker = Arc::new(RequestTracker::new());
        let mut prefill_pinned = create_mock_request(1);
        prefill_pinned.tracker = Some(prefill_tracker.clone());
        prefill_pinned.routing = Some(RoutingHints {
            prefill_worker_id: Some(11),
            ..Default::default()
        });
        let permit = prefill_tracker.set_phase(RequestPhase::Prefill).await;
        assert!(!is_migratable_for_request(&prefill_pinned, &error));
        drop(permit);
        let permit = prefill_tracker.set_phase(RequestPhase::Decode).await;
        assert!(is_migratable_for_request(&prefill_pinned, &error));
        drop(permit);

        let decode_tracker = Arc::new(RequestTracker::new());
        let mut decode_pinned = create_mock_request(1);
        decode_pinned.tracker = Some(decode_tracker.clone());
        decode_pinned.routing = Some(RoutingHints {
            decode_worker_id: Some(22),
            ..Default::default()
        });
        let permit = decode_tracker.set_phase(RequestPhase::Prefill).await;
        assert!(is_migratable_for_request(&decode_pinned, &error));
        drop(permit);
        let permit = decode_tracker.set_phase(RequestPhase::Decode).await;
        assert!(!is_migratable_for_request(&decode_pinned, &error));
        drop(permit);
    }

    #[test]
    fn trackerless_request_treats_any_explicit_worker_as_pinned() {
        let error = migratable_error(ErrorType::WorkerOverloaded);
        for routing in [
            RoutingHints {
                backend_instance_id: Some(7),
                ..Default::default()
            },
            RoutingHints {
                prefill_worker_id: Some(11),
                ..Default::default()
            },
            RoutingHints {
                decode_worker_id: Some(22),
                ..Default::default()
            },
        ] {
            let mut request = create_mock_request(1);
            assert!(request.tracker.is_none());
            request.routing = Some(routing);
            assert!(!is_migratable_for_request(&request, &error));
        }

        let unpinned = create_mock_request(1);
        assert!(is_migratable_for_request(&unpinned, &error));
    }

    // Helper to create a mock preprocessed request
    fn create_mock_request(max_tokens: u32) -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("mock".to_string())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(StopConditions {
                max_tokens: Some(max_tokens),
                ..Default::default()
            })
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .eos_token_ids(vec![])
            .annotations(vec![])
            .build()
            .unwrap()
    }

    struct RefusingContinuation;

    impl dynamo_frontend_protocols::request_state::migration::RequestContinuation
        for RefusingContinuation
    {
        fn next_attempt(&self, _: usize, _: &mut PreprocessedRequest) -> Result<(), String> {
            Err("the test format refuses".to_string())
        }
    }

    #[test]
    fn continuation_required_without_one_disables_migration() {
        let migration = Migration {
            migration_limit: 3,
            max_seq_len: None,
            model_name: Arc::new(TEST_MODEL.to_string()),
            metrics: Arc::new(Metrics::new()),
            requires_continuation: true,
        };
        let mut request = create_mock_request(1);
        assert_eq!(migration.retry_limit(&request), 0);
        request.continuation = Some(Arc::new(RefusingContinuation));
        assert_eq!(migration.retry_limit(&request), 3);
    }

    #[tokio::test]
    async fn refused_continuation_fails_with_the_queued_cause() {
        let context_id = uuid::Uuid::new_v4().to_string();
        let mut request = create_mock_request(1);
        request.continuation = Some(Arc::new(RefusingContinuation));
        let engine: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> = Arc::new(
            MockEngine::new(MockBehavior::FailThenSuccess, 1, 100, context_id.clone()),
        );
        let Err(error) = RetryManager::build(
            Arc::new(Controller::new(context_id)),
            BTreeMap::new(),
            request,
            engine,
            3,
            None,
            Arc::new(TEST_MODEL.to_string()),
            Arc::new(Metrics::new()),
            None,
        )
        .await
        else {
            panic!("a refused continuation must fail the request");
        };
        let error = error.downcast_ref::<DynamoError>().unwrap();
        assert!(
            error.to_string().contains("request cannot migrate"),
            "{error}"
        );
        assert_ne!(error.error_type(), ErrorType::Internal);
    }

    #[tokio::test]
    async fn generation_artifact_disables_request_migration() {
        let context_id = uuid::Uuid::new_v4().to_string();
        let mut request = create_mock_request(1);
        request.extra_args = Some(serde_json::json!({
            "nvext": {"metadata_upload": {"kind": "generation_artifact", "mode": "inline_base64", "contents": []}}
        }));
        let engine: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> = Arc::new(
            MockEngine::new(MockBehavior::Success, 1, 100, context_id.clone()),
        );
        let manager = RetryManager::build(
            Arc::new(Controller::new(context_id)),
            BTreeMap::new(),
            request,
            engine,
            3,
            None,
            Arc::new(TEST_MODEL.to_string()),
            Arc::new(Metrics::new()),
            None,
        )
        .await
        .unwrap();
        assert!(!manager.attempts.has_remaining());
        assert!(manager.request.migration_state.is_none());

        let mut legacy = create_mock_request(1);
        legacy.extra_args =
            Some(serde_json::json!({"nvext": {"metadata_upload": {"url": "s3://bucket/key"}}}));
        assert!(!has_generation_artifact(&legacy));
    }

    // Helper to create mock LLM engine output
    fn create_mock_output(token_id: u32) -> Annotated<BackendOutput> {
        Annotated::from_data(BackendOutput {
            token_ids: vec![token_id],
            tokens: vec![],
            text: Some(format!("token_{token_id}")),
            cum_log_probs: None,
            log_probs: None,
            top_logprobs: None,
            finish_reason: None,
            stop_reason: None,
            index: None,
            disaggregated_params: None,
            encoder_result: None,
            worker_trace_link: None,
            completion_usage: None,
            engine_data: None,
            routing_data: None,
            jailed_text: None,
        })
    }

    #[derive(Debug, Clone)]
    enum MockBehavior {
        /// Always succeeds with all responses
        Success,
        /// Fails on first call with NoResponders error, then succeeds on subsequent calls
        FailThenSuccess,
        FailThenSuccessWithAffinity,
        /// Fails on the first call and cancels the request before the retry
        FailThenCancel {
            context: Arc<Controller>,
        },
        /// Fails on the first call, then generate returns a cancellation error
        FailThenGenerateCancelled,
        /// Models the addressed router returning an `Ok` empty stream when the
        /// client cancels before the replacement's response prologue
        FailThenCancelDuringHandshake {
            mid_stream: bool,
            fail_after: usize,
            dispatched: Arc<tokio::sync::Notify>,
            /// Stop only the attempt context, as a parent does before stopping itself
            stop_attempt_only: bool,
        },
        /// One addressed worker rejects admission, then a replacement succeeds.
        WorkerOverloadSequence {
            worker_ids: Vec<u64>,
        },
        /// Succeeds initially, fails mid-stream with specific error, then succeeds on retry
        MidStreamFail {
            fail_after: usize,
        },
        /// Succeeds initially, fails mid-stream with specific error, then always fails on retry attempts
        MidStreamFailAlways {
            fail_after: usize,
        },
        /// Succeeds initially, fails mid-stream, then always fails with stream error on retry attempts
        MidStreamFailAlwaysStreamError {
            fail_after: usize,
        },
        /// Always fails with NoResponders error (same as FailThenSuccess first call)
        AlwaysFail,
    }

    // Unified mock server streaming engine that can simulate different scenarios
    struct MockEngine {
        behavior: MockBehavior,
        num_responses: usize,
        token_offset: u32,
        call_count: Arc<AtomicU32>,
        context_id: String,
        initial_min_tokens: Option<u32>,
    }

    impl MockEngine {
        fn new(
            behavior: MockBehavior,
            num_responses: usize,
            token_offset: u32,
            context_id: String,
        ) -> Self {
            Self {
                behavior,
                num_responses,
                token_offset,
                call_count: Arc::new(AtomicU32::new(0)),
                context_id,
                initial_min_tokens: None,
            }
        }

        fn with_min_tokens(mut self, min_tokens: u32) -> Self {
            self.initial_min_tokens = Some(min_tokens);
            self
        }
    }

    #[async_trait]
    impl
        AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, anyhow::Error>
        for MockEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<BackendOutput>>> {
            let call_num = self.call_count.fetch_add(1, Ordering::SeqCst);
            if matches!(self.behavior, MockBehavior::FailThenSuccessWithAffinity) {
                let actual = request
                    .get::<SessionAffinityId>(SESSION_AFFINITY_CONTEXT_KEY)
                    .expect("session affinity context missing after migration wrapper");
                assert_eq!(actual.as_str(), "session-123");
            }
            let (preprocessed_request, context) = request.transfer(());

            // Assert that the context_id matches the expected one
            assert_eq!(
                context.id().to_string(),
                self.context_id,
                "Context ID mismatch"
            );

            // Calculate how many responses we've already generated based on request token_ids
            // Initial request has [1, 2, 3], so anything beyond that are generated responses
            let initial_tokens = 3; // [1, 2, 3]
            let responses_already_generated = preprocessed_request
                .token_ids
                .len()
                .saturating_sub(initial_tokens);

            // Assert that max_tokens reflects the expected remaining tokens
            let expected_max_tokens =
                self.num_responses
                    .saturating_sub(responses_already_generated) as u32;
            assert_eq!(
                preprocessed_request.stop_conditions.max_tokens,
                Some(expected_max_tokens),
                "max_tokens should be {} but got {:?}",
                expected_max_tokens,
                preprocessed_request.stop_conditions.max_tokens
            );
            if let Some(initial_min_tokens) = self.initial_min_tokens {
                let expected_min_tokens =
                    initial_min_tokens.saturating_sub(responses_already_generated as u32);
                assert_eq!(
                    preprocessed_request.stop_conditions.min_tokens,
                    Some(expected_min_tokens),
                    "min_tokens should be rebased for each replacement request"
                );
            }

            match &self.behavior {
                MockBehavior::Success => {
                    // Always succeed with remaining responses
                    self.send_responses(responses_already_generated, self.num_responses)
                        .await
                }
                MockBehavior::FailThenSuccess | MockBehavior::FailThenSuccessWithAffinity => {
                    if call_num == 0 {
                        // First call - return "No responders available" error to trigger retry
                        return Err(anyhow::anyhow!(
                            DynamoError::builder()
                                .error_type(ErrorType::CannotConnect)
                                .message("no responders")
                                .build()
                        ));
                    } else {
                        // Subsequent calls - succeed with remaining responses
                        self.send_responses(responses_already_generated, self.num_responses)
                            .await
                    }
                }
                MockBehavior::FailThenCancel { context } => {
                    assert_eq!(call_num, 0, "cancelled retry must not reach the engine");
                    context.stop_generating();
                    Err(anyhow::anyhow!(
                        DynamoError::builder()
                            .error_type(ErrorType::CannotConnect)
                            .message("no responders")
                            .build()
                    ))
                }
                MockBehavior::FailThenGenerateCancelled => {
                    let error_type = if call_num == 0 {
                        ErrorType::CannotConnect
                    } else {
                        ErrorType::Cancelled
                    };
                    Err(anyhow::anyhow!(
                        DynamoError::builder()
                            .error_type(error_type)
                            .message("request cancelled")
                            .build()
                    ))
                }
                MockBehavior::FailThenCancelDuringHandshake {
                    mid_stream,
                    fail_after,
                    dispatched,
                    stop_attempt_only,
                } => {
                    if call_num > 0 {
                        dispatched.notify_one();
                        let request_context = context.context();
                        if *stop_attempt_only {
                            request_context.stop_generating();
                        }
                        request_context.stopped().await;
                        return Ok(dynamo_runtime::pipeline::ResponseStream::new(
                            Box::pin(stream::empty()),
                            request_context,
                        ));
                    }
                    let error = DynamoError::builder()
                        .error_type(if *mid_stream {
                            ErrorType::Disconnected
                        } else {
                            ErrorType::CannotConnect
                        })
                        .message("worker failed")
                        .build();
                    if !*mid_stream {
                        return Err(anyhow::anyhow!(error));
                    }
                    let (tx, rx) = mpsc::channel(1);
                    let token_offset = self.token_offset;
                    let fail_after = *fail_after;
                    tokio::spawn(async move {
                        for i in 0..fail_after {
                            if tx
                                .send(create_mock_output(token_offset + 1 + i as u32))
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                        let _ = tx.send(Annotated::from_err(error)).await;
                    });
                    Ok(dynamo_runtime::pipeline::ResponseStream::new(
                        Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)),
                        Arc::new(Controller::new(self.context_id.clone())),
                    ))
                }
                MockBehavior::WorkerOverloadSequence { worker_ids } => {
                    let excluded = preprocessed_request
                        .migration_state
                        .as_ref()
                        .expect("migration state missing")
                        .excluded_worker_ids();
                    assert_eq!(
                        excluded,
                        worker_ids[..call_num as usize],
                        "each retry must retain every previously rejected worker"
                    );
                    if let Some(&worker_id) = worker_ids.get(call_num as usize) {
                        let error = DynamoError::builder()
                            .error_type(ErrorType::WorkerOverloaded)
                            .message("selected worker is overloaded")
                            .build();
                        preprocessed_request
                            .migration_state
                            .as_ref()
                            .unwrap()
                            .record_failure(worker_id, Some(error.clone()));
                        return Err(anyhow::anyhow!(error));
                    }
                    self.send_responses(responses_already_generated, self.num_responses)
                        .await
                }
                MockBehavior::MidStreamFail { fail_after } => {
                    let (tx, rx) = mpsc::channel(1);
                    let token_offset = self.token_offset;
                    let fail_after = *fail_after;
                    let num_responses = self.num_responses;

                    if call_num == 0 {
                        // First call - send some responses then an error to simulate disconnection
                        tokio::spawn(async move {
                            // Send responses from current position to fail_after
                            for i in responses_already_generated..fail_after.min(num_responses) {
                                let response = create_mock_output(token_offset + 1 + i as u32);
                                if tx.send(response).await.is_err() {
                                    break;
                                }
                            }
                            // Send the specific error that triggers retry logic
                            let error_response = Annotated::from_err(
                                DynamoError::builder()
                                    .error_type(ErrorType::Disconnected)
                                    .message("Stream ended before generation completed")
                                    .build(),
                            );
                            let _ = tx.send(error_response).await;
                        });
                    } else {
                        // Second call - send remaining responses from where we left off
                        tokio::spawn(async move {
                            for i in responses_already_generated..num_responses {
                                let response = create_mock_output(token_offset + 1 + i as u32);
                                if tx.send(response).await.is_err() {
                                    break;
                                }
                            }
                        });
                    }

                    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
                    let ctx = Arc::new(Controller::new(self.context_id.clone()));
                    Ok(dynamo_runtime::pipeline::ResponseStream::new(
                        Box::pin(stream),
                        ctx,
                    ))
                }
                MockBehavior::MidStreamFailAlways { fail_after } => {
                    if call_num == 0 {
                        // First call - send some responses then an error to simulate disconnection
                        let (tx, rx) = mpsc::channel(1);
                        let token_offset = self.token_offset;
                        let fail_after = *fail_after;
                        let num_responses = self.num_responses;

                        tokio::spawn(async move {
                            // Send responses from current position to fail_after
                            for i in responses_already_generated..fail_after.min(num_responses) {
                                let response = create_mock_output(token_offset + 1 + i as u32);
                                if tx.send(response).await.is_err() {
                                    break;
                                }
                            }
                            // Send the specific error that triggers retry logic
                            let error_response = Annotated::from_err(
                                DynamoError::builder()
                                    .error_type(ErrorType::Disconnected)
                                    .message("Stream ended before generation completed")
                                    .build(),
                            );
                            let _ = tx.send(error_response).await;
                        });

                        let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
                        let ctx = Arc::new(Controller::new(self.context_id.clone()));
                        Ok(dynamo_runtime::pipeline::ResponseStream::new(
                            Box::pin(stream),
                            ctx,
                        ))
                    } else {
                        // Subsequent calls - always fail with NoResponders error (same as AlwaysFail)
                        Err(anyhow::anyhow!(
                            DynamoError::builder()
                                .error_type(ErrorType::CannotConnect)
                                .message("no responders")
                                .build()
                        ))
                    }
                }
                MockBehavior::MidStreamFailAlwaysStreamError { fail_after } => {
                    let (tx, rx) = mpsc::channel(1);
                    let token_offset = self.token_offset;
                    let fail_after = *fail_after;
                    let num_responses = self.num_responses;

                    if call_num == 0 {
                        // First call - send some responses then an error to simulate disconnection
                        tokio::spawn(async move {
                            // Send responses from current position to fail_after
                            for i in responses_already_generated..fail_after.min(num_responses) {
                                let response = create_mock_output(token_offset + 1 + i as u32);
                                if tx.send(response).await.is_err() {
                                    break;
                                }
                            }
                            // Send the specific error that triggers retry logic
                            let error_response = Annotated::from_err(
                                DynamoError::builder()
                                    .error_type(ErrorType::Disconnected)
                                    .message("Stream ended before generation completed")
                                    .build(),
                            );
                            let _ = tx.send(error_response).await;
                        });

                        let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
                        let ctx = Arc::new(Controller::new(self.context_id.clone()));
                        Ok(dynamo_runtime::pipeline::ResponseStream::new(
                            Box::pin(stream),
                            ctx,
                        ))
                    } else {
                        // Subsequent calls - immediately send stream error (no successful responses)
                        tokio::spawn(async move {
                            // Send the stream error immediately
                            let error_response = Annotated::from_err(
                                DynamoError::builder()
                                    .error_type(ErrorType::Disconnected)
                                    .message("Stream ended before generation completed")
                                    .build(),
                            );
                            let _ = tx.send(error_response).await;
                        });

                        let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
                        let ctx = Arc::new(Controller::new(self.context_id.clone()));
                        Ok(dynamo_runtime::pipeline::ResponseStream::new(
                            Box::pin(stream),
                            ctx,
                        ))
                    }
                }
                MockBehavior::AlwaysFail => {
                    // Always fail with NoResponders error (same as FailThenSuccess first call)
                    Err(anyhow::anyhow!(
                        DynamoError::builder()
                            .error_type(ErrorType::CannotConnect)
                            .message("no responders")
                            .build()
                    ))
                }
            }
        }
    }

    impl MockEngine {
        async fn send_responses(
            &self,
            start: usize,
            end: usize,
        ) -> Result<ManyOut<Annotated<BackendOutput>>> {
            let (tx, rx) = mpsc::channel(1);
            let token_offset = self.token_offset;

            tokio::spawn(async move {
                for i in start..end {
                    let response = create_mock_output(token_offset + 1 + i as u32);
                    if tx.send(response).await.is_err() {
                        break;
                    }
                }
            });

            let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
            let ctx = Arc::new(Controller::new(self.context_id.clone()));
            Ok(dynamo_runtime::pipeline::ResponseStream::new(
                Box::pin(stream),
                ctx,
            ))
        }
    }

    /// Test case 1: No migration needed
    /// The two overload cases must migrate differently: one busy worker can be
    /// retried elsewhere, a pool with no free worker cannot.
    ///
    /// Collapsing them — as a single `ResourceExhausted` did — either strands a
    /// request that had a healthy worker available, or bounces a pool-wide
    /// rejection around until retries run out.
    #[test]
    fn semantic_reasons_preserve_worker_scoped_migration() {
        use dynamo_runtime::error::{ErrorClass, ErrorReason};

        let cases = [
            (
                ErrorClass::CapacityExhausted,
                "capacity.worker_overloaded",
                true,
            ),
            (
                ErrorClass::CapacityExhausted,
                "capacity.pool_exhausted",
                false,
            ),
            (ErrorClass::Unavailable, "transport.disconnected", true),
            (ErrorClass::Unavailable, "backend.unavailable", false),
        ];

        for (class, reason, expected) in cases {
            let error = DynamoError::builder()
                .class(class)
                .reason(ErrorReason::new(reason).unwrap())
                .diagnostic("worker failure")
                .build();
            assert_eq!(is_migratable(&error), expected, "reason: {reason}");
        }
    }

    #[test]
    fn migration_uses_inner_semantic_cause_and_preserves_exclusions() {
        use dynamo_runtime::error::{ErrorClass, ErrorReason};

        let disconnected = DynamoError::builder()
            .class(ErrorClass::Unavailable)
            .reason(ErrorReason::new("transport.disconnected").unwrap())
            .build();
        let wrapped = DynamoError::builder()
            .error_type(ErrorType::Unknown)
            .cause(disconnected)
            .build();
        assert_eq!(
            migratable_error_in_chain(&wrapped).map(DynamoError::error_type),
            Some(ErrorClass::Unavailable)
        );

        let cancelled = DynamoError::builder()
            .class(ErrorClass::Cancelled)
            .reason(ErrorReason::new("request.cancelled").unwrap())
            .build();
        let conflicted = DynamoError::builder()
            .class(ErrorClass::Unavailable)
            .reason(ErrorReason::new("transport.disconnected").unwrap())
            .cause(cancelled)
            .build();
        assert!(!is_migratable(&conflicted));

        let exhausted = DynamoError::builder()
            .class(ErrorClass::CapacityExhausted)
            .reason(ErrorReason::new("capacity.exhausted").unwrap())
            .cause(
                DynamoError::builder()
                    .class(ErrorClass::Unavailable)
                    .reason(ErrorReason::new("transport.disconnected").unwrap())
                    .build(),
            )
            .build();
        assert!(!is_migratable(&exhausted));
    }

    /// Tests the normal case where the RetryManager successfully processes all responses
    /// from a single stream without any failures or need for retries/migration.
    /// Expected behavior: All 10 responses should be received successfully.
    #[tokio::test]
    async fn test_retry_manager_no_migration() {
        dynamo_runtime::logging::init();
        let context_id = uuid::Uuid::new_v4().to_string();
        let request = create_mock_request(10);
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::Success,
            10,
            100,
            context_id.clone(),
        ));
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            mock_engine;

        let ctx = Arc::new(Controller::new(context_id.clone()));
        let metrics = Arc::new(Metrics::new());
        let mut retry_manager = RetryManager::build(
            ctx,
            BTreeMap::new(),
            request,
            next_generate,
            0,
            None,
            Arc::new(TEST_MODEL.to_string()),
            metrics.clone(),
            None,
        )
        .await
        .expect("Failed to build RetryManager");

        let mut responses = Vec::new();
        while let Some(response) = retry_manager.next().await {
            responses.push(response);
        }

        assert_eq!(responses.len(), 10);
        for (i, response) in responses.iter().enumerate() {
            assert!(response.err().is_none());
            if let Some(output) = &response.data {
                assert_eq!(output.token_ids, vec![101 + i as u32]); // 101, 102, 103, ..., 110
            }
        }

        assert_eq!(metrics.get_migration_new_request_count(TEST_MODEL), 0);
        assert_eq!(metrics.get_migration_ongoing_request_count(TEST_MODEL), 0);
    }

    /// With migration limit 0 a mid-stream failure reaches the client and no
    /// replacement is dispatched, so the migration counter must not move.
    #[tokio::test]
    async fn test_retry_manager_no_migration_limit_zero_mid_stream_failure() {
        dynamo_runtime::logging::init();
        let context_id = uuid::Uuid::new_v4().to_string();
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::MidStreamFailAlwaysStreamError { fail_after: 3 },
            10,
            100,
            context_id.clone(),
        ));
        let calls = mock_engine.call_count.clone();
        let metrics = Arc::new(Metrics::new());
        let mut retry_manager = RetryManager::build(
            Arc::new(Controller::new(context_id)),
            BTreeMap::new(),
            create_mock_request(10),
            mock_engine,
            0,
            None,
            Arc::new(TEST_MODEL.to_string()),
            metrics.clone(),
            None,
        )
        .await
        .expect("Failed to build RetryManager");

        let mut responses = Vec::new();
        while let Some(response) = retry_manager.next().await {
            responses.push(response);
        }

        assert_eq!(responses.len(), 4);
        let err = responses[3].err().expect("expected error response");
        assert_eq!(err.error_type(), ErrorType::Disconnected);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(metrics.get_migration_new_request_count(TEST_MODEL), 0);
        assert_eq!(metrics.get_migration_ongoing_request_count(TEST_MODEL), 0);
    }

    /// With migration limit 0 a failed first dispatch fails the request and no
    /// replacement is dispatched, so the migration counter must not move.
    #[tokio::test]
    async fn test_retry_manager_no_migration_limit_zero_dispatch_failure() {
        dynamo_runtime::logging::init();
        let context_id = uuid::Uuid::new_v4().to_string();
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::AlwaysFail,
            10,
            100,
            context_id.clone(),
        ));
        let calls = mock_engine.call_count.clone();
        let metrics = Arc::new(Metrics::new());
        let result = RetryManager::build(
            Arc::new(Controller::new(context_id)),
            BTreeMap::new(),
            create_mock_request(10),
            mock_engine,
            0,
            None,
            Arc::new(TEST_MODEL.to_string()),
            metrics.clone(),
            None,
        )
        .await;

        assert!(result.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(metrics.get_migration_new_request_count(TEST_MODEL), 0);
        assert_eq!(metrics.get_migration_ongoing_request_count(TEST_MODEL), 0);
    }

    #[tokio::test]
    async fn pre_stream_backend_cancelled_respects_migration_budget() {
        use dynamo_runtime::pipeline::network::StreamPrologueError;
        use dynamo_runtime::pipeline::network::egress::addressed_router::pre_stream_failure_error;

        struct CancelOnceEngine {
            calls: Arc<AtomicU32>,
        }

        #[async_trait]
        impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>
            for CancelOnceEngine
        {
            async fn generate(
                &self,
                request: SingleIn<PreprocessedRequest>,
            ) -> Result<ManyOut<Annotated<BackendOutput>>> {
                let ctx = request.context();
                if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    let prologue = StreamPrologueError::new(
                        "Generate Error: Cancelled: Generate: CANCELLED (Cancelled)",
                        DynamoError::builder()
                            .error_type(ErrorType::Backend(BackendError::Cancelled))
                            .message("Generate: CANCELLED (Cancelled)")
                            .build(),
                    );
                    return Err(pre_stream_failure_error(prologue).into());
                }
                Ok(ResponseStream::new(
                    Box::pin(futures::stream::iter(vec![create_mock_output(42)])),
                    ctx,
                ))
            }
        }

        // Budget 0: surfaces retryable Unavailable (HTTP 503) without dispatching a retry.
        let calls = Arc::new(AtomicU32::new(0));
        let engine = Arc::new(CancelOnceEngine {
            calls: calls.clone(),
        });
        let err = match RetryManager::build(
            Arc::new(Controller::new(uuid::Uuid::new_v4().to_string())),
            BTreeMap::new(),
            create_mock_request(10),
            engine,
            0,
            None,
            Arc::new(TEST_MODEL.to_string()),
            Arc::new(Metrics::new()),
            None,
        )
        .await
        {
            Ok(_) => panic!("budget 0 must fail"),
            Err(err) => err,
        };
        let dynamo_err = err.downcast_ref::<DynamoError>().expect("DynamoError");
        assert_eq!(dynamo_err.error_type(), ErrorType::Unavailable);
        assert_eq!(dynamo_err.reason().as_str(), "backend.dispatch_cancelled");
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        let calls = Arc::new(AtomicU32::new(0));
        let engine = Arc::new(CancelOnceEngine {
            calls: calls.clone(),
        });
        let metrics = Arc::new(Metrics::new());
        let mut manager = RetryManager::build(
            Arc::new(Controller::new(uuid::Uuid::new_v4().to_string())),
            BTreeMap::new(),
            create_mock_request(10),
            engine,
            1,
            None,
            Arc::new(TEST_MODEL.to_string()),
            metrics.clone(),
            None,
        )
        .await
        .expect("budget 1 must migrate past pre-stream backend cancellation");
        let first = manager.next().await.expect("expected token");
        assert_eq!(first.data.unwrap().token_ids, vec![42]);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(metrics.get_migration_new_request_count(TEST_MODEL), 1);
    }

    #[tokio::test]
    async fn retry_restores_initial_phase_for_untargeted_fallback_exclusion_bucket() {
        struct DisaggThenUntargetedEngine {
            calls: Arc<AtomicU32>,
        }

        #[async_trait]
        impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>
            for DisaggThenUntargetedEngine
        {
            async fn generate(
                &self,
                request: SingleIn<PreprocessedRequest>,
            ) -> Result<ManyOut<Annotated<BackendOutput>>> {
                let ctx = request.context();
                let tracker = request.tracker.as_ref().expect("tracker").clone();
                let state = request.migration_state.as_ref().expect("migration state");
                let err = DynamoError::builder()
                    .error_type(ErrorType::Unavailable)
                    .reason(ErrorReason::new("backend.dispatch_cancelled").unwrap())
                    .message("cancelled")
                    .build();
                match self.calls.fetch_add(1, Ordering::SeqCst) {
                    0 => {
                        assert_eq!(request.phase(), RequestPhase::Aggregated);
                        let _permit = tracker.set_phase(RequestPhase::Decode).await;
                        state.record_failure_for_phase(
                            RequestPhase::Decode,
                            101,
                            Some(err.clone()),
                        );
                        Err(err.into())
                    }
                    1 => {
                        assert_eq!(request.phase(), RequestPhase::Aggregated);
                        let _permit = tracker.set_phase(RequestPhase::Prefill).await;
                        state.record_failure_for_phase(
                            RequestPhase::Prefill,
                            201,
                            Some(err.clone()),
                        );
                        Err(err.into())
                    }
                    2 => {
                        assert_eq!(request.phase(), RequestPhase::Aggregated);
                        assert_eq!(
                            state.excluded_worker_ids_for_phase(request.phase()),
                            vec![101]
                        );
                        Ok(ResponseStream::new(
                            Box::pin(futures::stream::iter(vec![create_mock_output(42)])),
                            ctx,
                        ))
                    }
                    n => panic!("unexpected attempt {n}"),
                }
            }
        }

        let mut request = create_mock_request(10);
        request.tracker = Some(Arc::new(RequestTracker::new()));
        let calls = Arc::new(AtomicU32::new(0));
        let engine = Arc::new(DisaggThenUntargetedEngine {
            calls: calls.clone(),
        });
        let mut manager = RetryManager::build(
            Arc::new(Controller::new(uuid::Uuid::new_v4().to_string())),
            BTreeMap::new(),
            request,
            engine,
            2,
            None,
            Arc::new(TEST_MODEL.to_string()),
            Arc::new(Metrics::new()),
            None,
        )
        .await
        .expect("retry after prefill failure must restore incoming phase");
        let first = manager.next().await.expect("expected token");
        assert_eq!(first.data.unwrap().token_ids, vec![42]);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn retry_rejected_before_dispatch_counts_permitted_attempts() {
        struct NoWorkers;

        #[async_trait]
        impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>
            for NoWorkers
        {
            async fn generate(
                &self,
                _request: SingleIn<PreprocessedRequest>,
            ) -> Result<ManyOut<Annotated<BackendOutput>>> {
                Err(DynamoError::builder()
                    .error_type(ErrorType::CannotConnect)
                    .message("no replacement workers available")
                    .build()
                    .into())
            }
        }

        let metrics = Arc::new(Metrics::new());
        let result = RetryManager::build(
            Arc::new(Controller::new("no-workers".to_string())),
            BTreeMap::new(),
            create_mock_request(10),
            Arc::new(NoWorkers),
            3,
            None,
            Arc::new(TEST_MODEL.to_string()),
            metrics.clone(),
            None,
        )
        .await;

        assert!(result.is_err());
        assert_eq!(metrics.get_migration_new_request_count(TEST_MODEL), 3);
        assert_eq!(metrics.get_migration_ongoing_request_count(TEST_MODEL), 0);
    }

    async fn build_and_observe_prompt(
        behavior: MockBehavior,
        migration_limit: u32,
    ) -> (
        RetryManager<BackendOutput>,
        std::sync::Weak<Vec<TokenIdType>>,
    ) {
        let context_id = uuid::Uuid::new_v4().to_string();
        let request = create_mock_request(10);
        let prompt = Arc::downgrade(&request.token_ids);
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            Arc::new(MockEngine::new(behavior, 10, 100, context_id.clone()));
        let retry_manager = RetryManager::build(
            Arc::new(Controller::new(context_id)),
            BTreeMap::new(),
            request,
            next_generate,
            migration_limit,
            None,
            Arc::new(TEST_MODEL.to_string()),
            Arc::new(Metrics::new()),
            None,
        )
        .await
        .expect("Failed to build RetryManager");
        (retry_manager, prompt)
    }

    /// Without retries left, the RetryManager must not pin the prompt for the whole stream:
    /// once the final attempt is dispatched, only the downstream attempt may hold it.
    #[tokio::test]
    async fn test_retry_manager_releases_prompt_after_final_dispatch() {
        let (mut retry_manager, prompt) = build_and_observe_prompt(MockBehavior::Success, 0).await;
        assert!(
            prompt.upgrade().is_none(),
            "prompt pinned with no retries left"
        );
        let mut responses = 0;
        while let Some(response) = retry_manager.next().await {
            assert!(response.err().is_none());
            responses += 1;
        }
        assert_eq!(responses, 10);
    }

    #[tokio::test]
    async fn test_retry_manager_keeps_prompt_while_retries_remain() {
        let (_retry_manager, prompt) = build_and_observe_prompt(MockBehavior::Success, 1).await;
        let prompt = prompt
            .upgrade()
            .expect("prompt released while a retry is possible");
        assert_eq!(*prompt, vec![1, 2, 3]);
    }

    #[tokio::test]
    async fn test_retry_manager_releases_prompt_after_last_retry() {
        let (mut retry_manager, prompt) =
            build_and_observe_prompt(MockBehavior::FailThenSuccess, 1).await;
        assert!(
            prompt.upgrade().is_none(),
            "prompt pinned after the last retry"
        );
        let mut responses = 0;
        while let Some(response) = retry_manager.next().await {
            assert!(response.err().is_none());
            responses += 1;
        }
        assert_eq!(responses, 10);
    }

    const INLINE_VIDEO: &str = "data:video/mp4;base64,AAAAIGZ0eXBpc29t";

    struct MediaRecordingEngine {
        inner: MockEngine,
        seen: Arc<std::sync::Mutex<Vec<Option<Arc<MultimodalDataMap>>>>>,
    }

    #[async_trait]
    impl
        AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, anyhow::Error>
        for MediaRecordingEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<BackendOutput>>> {
            self.seen
                .lock()
                .unwrap()
                .push(request.multi_modal_data.clone());
            self.inner.generate(request).await
        }
    }

    fn inline_video_media() -> MultimodalDataMap {
        MultimodalDataMap::from([(
            "video_url".to_string(),
            vec![MultimodalData::RawUrl(INLINE_VIDEO.to_string())],
        )])
    }

    fn assert_inline_video(media: &Option<Arc<MultimodalDataMap>>, what: &str) {
        let items = media
            .as_ref()
            .and_then(|media| media.get("video_url"))
            .unwrap_or_else(|| panic!("{what} carried no video"));
        assert!(
            matches!(items.as_slice(), [MultimodalData::RawUrl(url)] if url == INLINE_VIDEO),
            "{what} carried unexpected media: {items:?}"
        );
    }

    async fn build_with_media(
        behavior: MockBehavior,
        migration_limit: u32,
        media: MultimodalDataMap,
    ) -> (
        RetryManager<BackendOutput>,
        Arc<std::sync::Mutex<Vec<Option<Arc<MultimodalDataMap>>>>>,
    ) {
        let context_id = uuid::Uuid::new_v4().to_string();
        let mut request = create_mock_request(10);
        request.multi_modal_data = Some(Arc::new(media));
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            Arc::new(MediaRecordingEngine {
                inner: MockEngine::new(behavior, 10, 100, context_id.clone()),
                seen: seen.clone(),
            });
        let retry_manager = RetryManager::build(
            Arc::new(Controller::new(context_id)),
            BTreeMap::new(),
            request,
            next_generate,
            migration_limit,
            None,
            Arc::new(TEST_MODEL.to_string()),
            Arc::new(Metrics::new()),
            None,
        )
        .await
        .expect("Failed to build RetryManager");
        (retry_manager, seen)
    }

    /// Without retries left, the RetryManager must not pin inline media for the whole stream:
    /// the final attempt carries it and the RetryManager keeps no copy.
    #[tokio::test]
    async fn test_retry_manager_releases_media_after_final_dispatch() {
        let (mut retry_manager, seen) =
            build_with_media(MockBehavior::Success, 0, inline_video_media()).await;
        assert!(
            retry_manager.request.multi_modal_data.is_none(),
            "media pinned with no retries left"
        );
        {
            let seen = seen.lock().unwrap();
            assert_eq!(seen.len(), 1);
            assert_inline_video(&seen[0], "the only attempt");
        }
        let mut responses = 0;
        while let Some(response) = retry_manager.next().await {
            assert!(response.err().is_none());
            responses += 1;
        }
        assert_eq!(responses, 10);
    }

    #[tokio::test]
    async fn test_retry_manager_keeps_media_while_retries_remain() {
        let (retry_manager, seen) =
            build_with_media(MockBehavior::Success, 1, inline_video_media()).await;
        assert_inline_video(
            &retry_manager.request.multi_modal_data,
            "the retained request",
        );
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_inline_video(&seen[0], "the first attempt");
        // The attempt shares the retained media; a second copy would double a queued
        // request's footprint.
        assert!(Arc::ptr_eq(
            retry_manager.request.multi_modal_data.as_ref().unwrap(),
            seen[0].as_ref().unwrap(),
        ));
    }

    #[tokio::test]
    async fn test_retry_manager_replays_media_then_releases_after_last_retry() {
        let (mut retry_manager, seen) =
            build_with_media(MockBehavior::FailThenSuccess, 1, inline_video_media()).await;
        assert!(
            retry_manager.request.multi_modal_data.is_none(),
            "media pinned after the last retry"
        );
        {
            let seen = seen.lock().unwrap();
            assert_eq!(seen.len(), 2);
            assert_inline_video(&seen[0], "the failed attempt");
            assert_inline_video(&seen[1], "the retry");
        }
        let mut responses = 0;
        while let Some(response) = retry_manager.next().await {
            assert!(response.err().is_none());
            responses += 1;
        }
        assert_eq!(responses, 10);
    }

    /// Frontend-decoded media keeps its current lifetime: the descriptor owns registered
    /// memory, so the RetryManager does not give it up early.
    #[tokio::test]
    async fn test_retry_manager_keeps_decoded_media_after_final_dispatch() {
        let descriptor: dynamo_frontend_protocols::worker::decoded_media::DecodedMediaDescriptor =
            serde_json::from_value(serde_json::json!({
                "nixl_metadata": "",
                "nixl_descriptor": {"addr": 0, "size": 1, "mem_type": "Dram", "device_id": 0},
                "shape": [1],
                "dtype": "UINT8",
                "metadata": null,
            }))
            .expect("descriptor");
        let media = MultimodalDataMap::from([(
            "image_url".to_string(),
            vec![MultimodalData::Decoded(descriptor)],
        )]);
        let (retry_manager, seen) = build_with_media(MockBehavior::Success, 0, media).await;
        let is_decoded = |media: &Option<Arc<MultimodalDataMap>>| {
            media
                .as_ref()
                .and_then(|media| media.get("image_url"))
                .is_some_and(|items| matches!(items.as_slice(), [MultimodalData::Decoded(_)]))
        };
        assert!(
            is_decoded(&retry_manager.request.multi_modal_data),
            "decoded media released early"
        );
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert!(is_decoded(&seen[0]), "the attempt lost its decoded media");
    }

    #[tokio::test]
    async fn maximum_migration_limit_does_not_overflow() {
        let context_id = uuid::Uuid::new_v4().to_string();
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::Success,
            1,
            100,
            context_id.clone(),
        ));
        let calls = mock_engine.call_count.clone();
        let request =
            Context::with_id_and_metadata(create_mock_request(1), context_id, BTreeMap::new());
        let migration = Migration::new(
            u32::MAX,
            None,
            TEST_MODEL.to_string(),
            Arc::new(Metrics::new()),
        );

        let responses = migration
            .generate(request, mock_engine)
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;

        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(responses.len(), 1);
        assert!(responses[0].error.is_none());
    }

    #[tokio::test]
    async fn runtime_lora_request_does_not_retry_on_another_worker() {
        let context_id = uuid::Uuid::new_v4().to_string();
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::FailThenSuccess,
            1,
            100,
            context_id.clone(),
        ));
        let calls = mock_engine.call_count.clone();
        let mut request = create_mock_request(1);
        request.routing = Some(RoutingHints {
            lora_name: Some("dyn-lora-0123456789abcdef0123456789abcdef".to_string()),
            runtime_lora: dynamo_frontend_protocols::worker::lora::RuntimeLoraHints {
                lora_resolution_version: Some(dynamo_lora::runtime::RUNTIME_LORA_PROTOCOL_VERSION),
                ..Default::default()
            },
            ..Default::default()
        });
        let context = Arc::new(Controller::new(context_id));

        let result = RetryManager::build(
            context,
            BTreeMap::new(),
            request,
            mock_engine,
            3,
            None,
            Arc::new(TEST_MODEL.to_string()),
            Arc::new(Metrics::new()),
            None,
        )
        .await;

        assert!(result.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_migration_preserves_session_affinity_across_retry() {
        let context_id = uuid::Uuid::new_v4().to_string();
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::FailThenSuccessWithAffinity,
            1,
            100,
            context_id.clone(),
        ));
        let calls = mock_engine.call_count.clone();
        let mut request =
            Context::with_id_and_metadata(create_mock_request(1), context_id, BTreeMap::new());
        request.insert(
            SESSION_AFFINITY_CONTEXT_KEY,
            SessionAffinityId::new("session-123"),
        );

        let migration = Migration::new(1, None, TEST_MODEL.to_string(), Arc::new(Metrics::new()));
        let mut stream = migration.generate(request, mock_engine).await.unwrap();
        while stream.next().await.is_some() {}

        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    /// The engine's stream, which records when it is dropped.
    struct DropFlagStream {
        inner: Pin<Box<dyn futures::Stream<Item = Annotated<BackendOutput>> + Send>>,
        dropped: Arc<std::sync::atomic::AtomicBool>,
    }

    impl futures::Stream for DropFlagStream {
        type Item = Annotated<BackendOutput>;

        fn poll_next(
            mut self: Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Self::Item>> {
            self.inner.as_mut().poll_next(cx)
        }
    }

    impl Drop for DropFlagStream {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    /// Sends two outputs, then ends, through a [`DropFlagStream`].
    struct DropFlagEngine {
        dropped: Arc<std::sync::atomic::AtomicBool>,
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>
        for DropFlagEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<BackendOutput>>> {
            let stream = DropFlagStream {
                inner: Box::pin(futures::stream::iter([
                    create_mock_output(101),
                    create_mock_output(102),
                ])),
                dropped: self.dropped.clone(),
            };
            Ok(ResponseStream::new(Box::pin(stream), request.context()))
        }
    }

    /// Migration lets go of the attempt's stream when its own stream ends, not when its caller
    /// drops it, and it stays ended. A caller may hold an ended stream for a while; the stages
    /// below must see their stream end at once.
    #[tokio::test]
    async fn migration_drops_the_attempt_stream_when_its_stream_ends() {
        let context_id = uuid::Uuid::new_v4().to_string();
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let engine = Arc::new(DropFlagEngine {
            dropped: dropped.clone(),
        });
        let request =
            Context::with_id_and_metadata(create_mock_request(2), context_id, BTreeMap::new());
        let migration = Migration::new(1, None, TEST_MODEL.to_string(), Arc::new(Metrics::new()));
        let mut stream = migration.generate(request, engine).await.unwrap();

        assert!(stream.next().await.is_some());
        assert!(stream.next().await.is_some());
        assert!(!dropped.load(Ordering::SeqCst));
        assert!(stream.next().await.is_none());
        assert!(
            dropped.load(Ordering::SeqCst),
            "the attempt's stream must be dropped when Migration's stream ends"
        );
        assert!(stream.next().await.is_none(), "an ended stream stays ended");
    }

    /// `inner`, with each response stream returning `Pending` once before each item.
    struct PendingEngine {
        inner: Arc<MockEngine>,
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>
        for PendingEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<BackendOutput>>> {
            let stream = self.inner.generate(request).await?;
            let context = stream.context();
            let stream = stream.then(|response| async move {
                tokio::task::yield_now().await;
                response
            });
            Ok(ResponseStream::new(Box::pin(stream), context))
        }
    }

    /// A mid-stream migration gives the same responses when the attempts' streams are pending
    /// before each item as when they are always ready.
    #[tokio::test]
    async fn migration_output_is_the_same_when_the_attempt_is_pending_between_items() {
        async fn tokens(pending: bool) -> (Vec<Vec<u32>>, u32) {
            let context_id = uuid::Uuid::new_v4().to_string();
            let mock = Arc::new(MockEngine::new(
                MockBehavior::MidStreamFail { fail_after: 5 },
                10,
                100,
                context_id.clone(),
            ));
            let calls = mock.call_count.clone();
            let engine: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
                if pending {
                    Arc::new(PendingEngine { inner: mock })
                } else {
                    mock
                };
            let request =
                Context::with_id_and_metadata(create_mock_request(10), context_id, BTreeMap::new());
            let migration =
                Migration::new(3, None, TEST_MODEL.to_string(), Arc::new(Metrics::new()));
            let tokens = migration
                .generate(request, engine)
                .await
                .unwrap()
                .map(|response| {
                    assert!(response.err().is_none(), "{response:?}");
                    response.data.map(|data| data.token_ids).unwrap_or_default()
                })
                .collect()
                .await;
            (tokens, calls.load(Ordering::SeqCst))
        }

        let ready = tokens(false).await;
        assert_eq!(
            ready.0,
            (101..=110).map(|token| vec![token]).collect::<Vec<_>>()
        );
        assert_eq!(ready.1, 2, "one migration");
        assert_eq!(tokens(true).await, ready);
    }

    #[tokio::test]
    async fn explicit_backend_pin_does_not_retry_the_same_worker() {
        let context_id = uuid::Uuid::new_v4().to_string();
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::FailThenSuccess,
            1,
            100,
            context_id.clone(),
        ));
        let calls = mock_engine.call_count.clone();
        let mut content = create_mock_request(1);
        content.routing = Some(RoutingHints {
            backend_instance_id: Some(7),
            ..Default::default()
        });
        let request = Context::with_id_and_metadata(content, context_id, BTreeMap::new());

        let migration = Migration::new(3, None, TEST_MODEL.to_string(), Arc::new(Metrics::new()));
        let result = migration.generate(request, mock_engine).await;

        assert!(result.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn worker_overload_excludes_the_rejected_worker_on_retry() {
        let context_id = uuid::Uuid::new_v4().to_string();
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::WorkerOverloadSequence {
                worker_ids: vec![7, 8],
            },
            1,
            100,
            context_id.clone(),
        ));
        let calls = mock_engine.call_count.clone();
        let request =
            Context::with_id_and_metadata(create_mock_request(1), context_id, BTreeMap::new());

        let migration = Migration::new(2, None, TEST_MODEL.to_string(), Arc::new(Metrics::new()));
        let mut stream = migration.generate(request, mock_engine).await.unwrap();
        let responses = stream.by_ref().collect::<Vec<_>>().await;

        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert_eq!(responses.len(), 1);
        assert!(responses[0].error.is_none());
    }

    /// Test case 2: New request migration
    /// Tests the scenario where a worker becomes unreachable for new requests initially,
    /// triggering the RetryManager to retry the request. The MockEngine with FailThenSuccess
    /// fails on the first call with a "No responders available" error, then succeeds
    /// on subsequent calls, simulating a worker becoming available after initial failure.
    /// Expected behavior: All 10 responses should be received successfully after retry.
    #[tokio::test]
    async fn test_retry_manager_new_request_migration() {
        dynamo_runtime::logging::init();
        let context_id = uuid::Uuid::new_v4().to_string();
        let request = create_mock_request(10);
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::FailThenSuccess,
            10,
            100,
            context_id.clone(),
        ));
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            mock_engine;

        let ctx = Arc::new(Controller::new(context_id.clone()));
        let metrics = Arc::new(Metrics::new());
        let mut retry_manager = RetryManager::build(
            ctx,
            BTreeMap::new(),
            request,
            next_generate,
            3,
            None,
            Arc::new(TEST_MODEL.to_string()),
            metrics.clone(),
            None,
        )
        .await
        .expect("Failed to build RetryManager");

        let mut responses = Vec::new();
        while let Some(response) = retry_manager.next().await {
            responses.push(response);
        }

        assert_eq!(responses.len(), 10);
        for (i, response) in responses.iter().enumerate() {
            assert!(response.err().is_none());
            if let Some(output) = &response.data {
                assert_eq!(output.token_ids, vec![101 + i as u32]); // 101, 102, 103, ..., 110
            }
        }

        assert_eq!(metrics.get_migration_new_request_count(TEST_MODEL), 1);
        assert_eq!(metrics.get_migration_ongoing_request_count(TEST_MODEL), 0);
        assert_eq!(
            migration_duration_count(
                &metrics,
                frontend_service::migration_type::NEW_REQUEST,
                frontend_service::migration_outcome::SUCCESS,
            ),
            1
        );
    }

    #[test]
    fn multimodal_retry_replaces_padding_with_replayed_tokens() {
        use dynamo_frontend_protocols::worker::preprocessor::MmRoutingInfo;
        let mut request = create_mock_request(8);
        let prompt_len = request.token_ids.len();
        request.mm_routing_info = Some(MmRoutingInfo {
            routing_token_ids: vec![1, 2, 3, 4, 5, 6, 0, 0],
            expanded_prompt_len: 6,
            block_mm_infos: vec![None, None],
        });
        assert_eq!(
            request
                .mm_routing_info
                .as_ref()
                .unwrap()
                .expanded_prompt_len,
            6
        );
        for token in [7, 8, 9] {
            Arc::make_mut(&mut request.token_ids).push(token);
            let attempt = replay_request(&request, Some(prompt_len));
            assert_eq!(
                attempt
                    .mm_routing_info
                    .as_ref()
                    .unwrap()
                    .expanded_prompt_len,
                token as usize
            );
            let (tokens, infos) = attempt.block_mm_routing_info();
            assert_eq!(tokens, (1..=token).collect::<Vec<_>>());
            assert_eq!(infos.unwrap().len(), 2);
        }
        assert_eq!(
            request
                .mm_routing_info
                .as_ref()
                .unwrap()
                .expanded_prompt_len,
            6
        );
    }

    /// Test case 3: Ongoing request migration
    /// Tests the scenario where a worker fails mid-stream during an ongoing request.
    /// This simulates a connection being lost after partial response delivery, requiring
    /// the RetryManager to detect the failure (via "Stream ended before generation completed" error),
    /// create a new stream, and continue from where it left off.
    /// Expected behavior: 5 responses from first stream + 5 responses from retry stream = 10 total.
    #[tokio::test]
    async fn test_retry_manager_ongoing_request_migration() {
        dynamo_runtime::logging::init();

        let context_id = uuid::Uuid::new_v4().to_string();
        let request = create_mock_request(10);
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::MidStreamFail { fail_after: 5 },
            10,
            100,
            context_id.clone(),
        ));
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            mock_engine;

        let ctx = Arc::new(Controller::new(context_id.clone()));
        let metrics = Arc::new(Metrics::new());
        let mut retry_manager = RetryManager::build(
            ctx,
            BTreeMap::new(),
            request,
            next_generate,
            3,
            None,
            Arc::new(TEST_MODEL.to_string()),
            metrics.clone(),
            None,
        )
        .await
        .expect("Failed to build RetryManager");

        let mut responses = Vec::new();
        while let Some(response) = retry_manager.next().await {
            responses.push(response);
        }

        // Should have received all 10 responses (5 from first stream + 5 from second stream)
        assert_eq!(responses.len(), 10);

        // Check that we received responses from both streams
        for (i, response) in responses.iter().enumerate() {
            assert!(response.err().is_none());
            if let Some(output) = &response.data {
                assert_eq!(output.token_ids, vec![101 + i as u32]); // 101, 102, 103, ..., 110
            }
        }

        assert_eq!(metrics.get_migration_new_request_count(TEST_MODEL), 0);
        assert_eq!(metrics.get_migration_ongoing_request_count(TEST_MODEL), 1);
        assert_eq!(
            migration_duration_count(
                &metrics,
                frontend_service::migration_type::ONGOING_REQUEST,
                frontend_service::migration_outcome::SUCCESS,
            ),
            1
        );
    }

    #[tokio::test]
    async fn retry_rebases_min_tokens_from_the_delivered_prefix() {
        let context_id = uuid::Uuid::new_v4().to_string();
        let mut request = create_mock_request(10);
        request.stop_conditions.min_tokens = Some(7);
        let mock_engine = Arc::new(
            MockEngine::new(
                MockBehavior::MidStreamFail { fail_after: 3 },
                10,
                100,
                context_id.clone(),
            )
            .with_min_tokens(7),
        );
        let calls = mock_engine.call_count.clone();
        let request = Context::with_id_and_metadata(request, context_id, BTreeMap::new());
        let migration = Migration::new(1, None, TEST_MODEL.to_string(), Arc::new(Metrics::new()));

        let responses = migration
            .generate(request, mock_engine)
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;

        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(responses.len(), 10);
        assert!(responses.iter().all(|response| response.error.is_none()));
    }

    /// Test case 4: New request migration - indefinite failure
    /// Tests the scenario where a worker becomes unreachable for new requests indefinitely.
    /// The RetryManager should exhaust all retries and return the original error from the first attempt.
    /// Expected behavior: Should receive an error after all retries are exhausted, with the original error.
    #[tokio::test]
    async fn test_retry_manager_new_request_migration_indefinite_failure() {
        dynamo_runtime::logging::init();
        let context_id = uuid::Uuid::new_v4().to_string();
        let request = create_mock_request(0);
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::AlwaysFail,
            0,
            100,
            context_id.clone(),
        ));
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            mock_engine;

        // Should fail to build due to initial stream creation failure after exhausting all 3 retries
        let ctx = Arc::new(Controller::new(context_id.clone()));
        let metrics = Arc::new(Metrics::new());
        let retry_manager_result = RetryManager::build(
            ctx,
            BTreeMap::new(),
            request,
            next_generate,
            3,
            None,
            Arc::new(TEST_MODEL.to_string()),
            metrics.clone(),
            None,
        )
        .await;

        assert!(retry_manager_result.is_err());
        if let Err(error) = retry_manager_result {
            assert!(error.to_string().contains("no responders"));
        }

        // Three retries start; the initial request is not a migration.
        assert_eq!(metrics.get_migration_new_request_count(TEST_MODEL), 3);
        assert_eq!(metrics.get_migration_ongoing_request_count(TEST_MODEL), 0);
        assert_eq!(
            migration_duration_count(
                &metrics,
                frontend_service::migration_type::NEW_REQUEST,
                frontend_service::migration_outcome::FAILURE,
            ),
            1
        );
    }

    /// Test case 5: Ongoing request migration - indefinite failure
    /// Tests the scenario where a worker fails mid-stream indefinitely during ongoing requests.
    /// The RetryManager should exhaust all retries and return the original stream disconnection error.
    /// Expected behavior: Should receive some responses from first stream, then error after retries exhausted.
    #[tokio::test]
    async fn test_retry_manager_ongoing_request_migration_indefinite_failure() {
        dynamo_runtime::logging::init();
        let context_id = uuid::Uuid::new_v4().to_string();
        let request = create_mock_request(10);
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::MidStreamFailAlways { fail_after: 3 },
            10,
            100,
            context_id.clone(),
        ));
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            mock_engine;

        let ctx = Arc::new(Controller::new(context_id.clone()));
        let metrics = Arc::new(Metrics::new());
        let mut retry_manager = RetryManager::build(
            ctx,
            BTreeMap::new(),
            request,
            next_generate,
            3,
            None,
            Arc::new(TEST_MODEL.to_string()),
            metrics.clone(),
            None,
        ) // 3 retries
        .await
        .expect("Failed to build RetryManager");

        let mut responses = Vec::new();

        // Collect all responses (both successful and error responses)
        while let Some(response) = retry_manager.next().await {
            responses.push(response);
        }

        // Should have received 4 total responses: 3 successful + 1 error
        assert_eq!(responses.len(), 4);

        // First 3 responses should be successful with tokens 101, 102, 103
        for (i, response) in responses[0..3].iter().enumerate() {
            assert!(response.err().is_none());
            if let Some(output) = &response.data {
                assert_eq!(output.token_ids, vec![101 + i as u32]); // 101, 102, 103
            }
        }

        // 4th response should be a Disconnected error after retries are exhausted
        let error_response = &responses[3];
        let err = error_response.err().expect("expected error response");
        assert_eq!(err.error_type(), ErrorType::Disconnected);

        // The stream failure starts one retry; its connection failure starts two more.
        assert_eq!(metrics.get_migration_new_request_count(TEST_MODEL), 2);
        assert_eq!(metrics.get_migration_ongoing_request_count(TEST_MODEL), 1);
        assert_eq!(
            migration_duration_count(
                &metrics,
                frontend_service::migration_type::ONGOING_REQUEST,
                frontend_service::migration_outcome::FAILURE,
            ),
            1
        );
    }

    /// Test case 6: Ongoing request migration - indefinite failure with stream errors
    /// Tests the scenario where a worker fails mid-stream indefinitely during ongoing requests,
    /// and all retry attempts also fail with stream errors instead of NATS errors.
    /// Expected behavior: Should receive some responses from first stream, then error after retries exhausted.
    #[tokio::test]
    async fn test_retry_manager_ongoing_request_migration_indefinite_failure_stream_error() {
        dynamo_runtime::logging::init();
        let context_id = uuid::Uuid::new_v4().to_string();
        let request = create_mock_request(10);
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::MidStreamFailAlwaysStreamError { fail_after: 3 },
            10,
            100,
            context_id.clone(),
        ));
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            mock_engine;

        let ctx = Arc::new(Controller::new(context_id.clone()));
        let metrics = Arc::new(Metrics::new());
        let mut retry_manager = RetryManager::build(
            ctx,
            BTreeMap::new(),
            request,
            next_generate,
            3,
            None,
            Arc::new(TEST_MODEL.to_string()),
            metrics.clone(),
            None,
        ) // 3 retries
        .await
        .expect("Failed to build RetryManager");

        let mut responses = Vec::new();

        // Collect all responses (both successful and error responses)
        while let Some(response) = retry_manager.next().await {
            responses.push(response);
        }

        // Should have received 4 total responses: 3 successful + 1 error
        assert_eq!(responses.len(), 4);

        // First 3 responses should be successful with tokens 101, 102, 103
        for (i, response) in responses[0..3].iter().enumerate() {
            assert!(response.err().is_none());
            if let Some(output) = &response.data {
                assert_eq!(output.token_ids, vec![101 + i as u32]); // 101, 102, 103
            }
        }

        // 4th response should be a Disconnected error after retries are exhausted
        let error_response = &responses[3];
        let err = error_response.err().expect("expected error response");
        assert_eq!(err.error_type(), ErrorType::Disconnected);

        assert_eq!(metrics.get_migration_new_request_count(TEST_MODEL), 0);
        assert_eq!(metrics.get_migration_ongoing_request_count(TEST_MODEL), 3); // 3 permitted retries
        assert_eq!(
            migration_duration_count(
                &metrics,
                frontend_service::migration_type::ONGOING_REQUEST,
                frontend_service::migration_outcome::SUCCESS,
            ),
            3
        );
        assert_eq!(
            migration_duration_count(
                &metrics,
                frontend_service::migration_type::ONGOING_REQUEST,
                frontend_service::migration_outcome::FAILURE,
            ),
            1
        );
    }

    /// Test case 7: Request cancelled when creating new stream
    /// Tests the scenario where context.stop_generating() is called when creating a new stream.
    /// The RetryManager should detect that the context is stopped and abort creating new streams.
    /// Expected behavior: Should fail to build RetryManager with "Context is stopped or killed" error.
    #[tokio::test]
    async fn test_retry_manager_context_stopped_before_stream() {
        dynamo_runtime::logging::init();
        let context_id = uuid::Uuid::new_v4().to_string();
        let request = create_mock_request(10);
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::Success,
            10,
            100,
            context_id.clone(),
        ));
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            mock_engine;

        let ctx = Arc::new(Controller::new(context_id.clone()));

        // Stop the context before building RetryManager
        ctx.stop_generating();

        // Should fail to build due to stopped context
        let metrics = Arc::new(Metrics::new());
        let retry_manager_result = RetryManager::build(
            ctx,
            BTreeMap::new(),
            request,
            next_generate,
            3,
            None,
            Arc::new(TEST_MODEL.to_string()),
            metrics.clone(),
            None,
        )
        .await;

        assert!(retry_manager_result.is_err());
        if let Err(error) = retry_manager_result {
            assert!(
                error
                    .to_string()
                    .contains(&format!("Context id {} is stopped or killed", context_id))
            );
            // Verify the error is a typed DynamoError with Cancelled type
            let dynamo_err = error
                .downcast_ref::<DynamoError>()
                .expect("Error should be a DynamoError");
            assert_eq!(
                dynamo_err.error_type(),
                ErrorType::Cancelled,
                "Stopped/killed context should produce a Cancelled error"
            );
        }

        assert_eq!(metrics.get_migration_new_request_count(TEST_MODEL), 0);
        assert_eq!(metrics.get_migration_ongoing_request_count(TEST_MODEL), 0);
    }

    /// A retry that starts before cancellation is checked counts once.
    #[tokio::test]
    async fn test_retry_manager_cancelled_during_migration() {
        dynamo_runtime::logging::init();
        let context_id = uuid::Uuid::new_v4().to_string();
        let request = create_mock_request(10);
        let ctx = Arc::new(Controller::new(context_id.clone()));
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::FailThenCancel {
                context: ctx.clone(),
            },
            10,
            100,
            context_id,
        ));
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            mock_engine;
        let metrics = Arc::new(Metrics::new());

        let result = RetryManager::build(
            ctx,
            BTreeMap::new(),
            request,
            next_generate,
            3,
            None,
            Arc::new(TEST_MODEL.to_string()),
            metrics.clone(),
            None,
        )
        .await;

        let error = match result {
            Ok(_) => panic!("cancelled migration must fail"),
            Err(error) => error,
        };
        let dynamo_error = error
            .downcast_ref::<DynamoError>()
            .expect("error should be a DynamoError");
        assert_eq!(dynamo_error.error_type(), ErrorType::Cancelled);
        assert_eq!(metrics.get_migration_new_request_count(TEST_MODEL), 1);
        assert_eq!(
            migration_duration_count(
                &metrics,
                frontend_service::migration_type::NEW_REQUEST,
                frontend_service::migration_outcome::CANCELLED,
            ),
            1
        );
        assert_eq!(
            migration_duration_count(
                &metrics,
                frontend_service::migration_type::NEW_REQUEST,
                frontend_service::migration_outcome::FAILURE,
            ),
            0
        );
    }

    #[tokio::test]
    async fn test_retry_manager_generate_cancelled_during_migration() {
        dynamo_runtime::logging::init();
        let context_id = uuid::Uuid::new_v4().to_string();
        let request = create_mock_request(10);
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::FailThenGenerateCancelled,
            10,
            100,
            context_id.clone(),
        ));
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            mock_engine;
        let metrics = Arc::new(Metrics::new());

        let result = RetryManager::build(
            Arc::new(Controller::new(context_id)),
            BTreeMap::new(),
            request,
            next_generate,
            3,
            None,
            Arc::new(TEST_MODEL.to_string()),
            metrics.clone(),
            None,
        )
        .await;

        let error = match result {
            Ok(_) => panic!("cancelled migration must fail"),
            Err(error) => error,
        };
        let dynamo_error = error
            .downcast_ref::<DynamoError>()
            .expect("error should be a DynamoError");
        assert_eq!(dynamo_error.error_type(), ErrorType::Cancelled);
        assert_eq!(metrics.get_migration_new_request_count(TEST_MODEL), 1);
        assert_eq!(
            migration_duration_count(
                &metrics,
                frontend_service::migration_type::NEW_REQUEST,
                frontend_service::migration_outcome::CANCELLED,
            ),
            1
        );
        assert_eq!(
            migration_duration_count(
                &metrics,
                frontend_service::migration_type::NEW_REQUEST,
                frontend_service::migration_outcome::FAILURE,
            ),
            0
        );
    }

    /// The client disconnects while the replacement worker is still in its
    /// response handshake. The addressed router turns that into an `Ok` empty
    /// stream, which must be recorded as `cancelled`, not `success`.
    /// With `stop_attempt_only`, the router returns while only the attempt
    /// context is stopped and the parent is stopped afterwards.
    async fn run_cancel_during_handshake(mid_stream: bool, stop_attempt_only: bool) {
        dynamo_runtime::logging::init();
        let fail_after = 3;
        let migration_type = if mid_stream {
            frontend_service::migration_type::ONGOING_REQUEST
        } else {
            frontend_service::migration_type::NEW_REQUEST
        };
        let context_id = uuid::Uuid::new_v4().to_string();
        let dispatched = Arc::new(tokio::sync::Notify::new());
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::FailThenCancelDuringHandshake {
                mid_stream,
                fail_after,
                dispatched: dispatched.clone(),
                stop_attempt_only,
            },
            10,
            100,
            context_id.clone(),
        ));
        let calls = mock_engine.call_count.clone();
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            mock_engine;
        let ctx = Arc::new(Controller::new(context_id));
        let metrics = Arc::new(Metrics::new());
        let duration_counts = |metrics: &Metrics| {
            [
                frontend_service::migration_outcome::SUCCESS,
                frontend_service::migration_outcome::FAILURE,
                frontend_service::migration_outcome::CANCELLED,
            ]
            .map(|outcome| migration_duration_count(metrics, migration_type, outcome))
        };

        let consume = async {
            let mut retry_manager = RetryManager::build(
                ctx.clone(),
                BTreeMap::new(),
                create_mock_request(10),
                next_generate,
                3,
                None,
                Arc::new(TEST_MODEL.to_string()),
                metrics.clone(),
                None,
            )
            .await
            .expect("a handshake cancelled by the client closes cleanly");
            let mut responses = Vec::new();
            while let Some(response) = retry_manager.next().await {
                responses.push(response);
            }
            if stop_attempt_only {
                assert!(!ctx.is_stopped());
                ctx.stop_generating();
            }
            responses
        };
        let disconnect = async {
            if stop_attempt_only {
                return;
            }
            dispatched.notified().await;
            assert_eq!(
                metrics.get_migration_new_request_count(TEST_MODEL),
                u64::from(!mid_stream)
            );
            assert_eq!(
                metrics.get_migration_ongoing_request_count(TEST_MODEL),
                u64::from(mid_stream)
            );
            assert_eq!(
                duration_counts(&metrics),
                [0, 0, 0],
                "no outcome may be recorded while the handshake is pending"
            );
            ctx.stop_generating();
        };
        let (responses, ()) = tokio::time::timeout(std::time::Duration::from_secs(10), async {
            tokio::join!(consume, disconnect)
        })
        .await
        .expect("handshake cancellation must not hang");

        assert_eq!(calls.load(Ordering::SeqCst), 2);
        let expected_tokens = if mid_stream { fail_after } else { 0 };
        assert_eq!(responses.len(), expected_tokens);
        for (i, response) in responses.iter().enumerate() {
            assert!(
                response.err().is_none(),
                "the stream must end without an error item"
            );
            assert_eq!(
                response.data.as_ref().unwrap().token_ids,
                vec![101 + i as u32]
            );
        }
        // [success, failure, cancelled]: exactly one terminal outcome.
        assert_eq!(duration_counts(&metrics), [0, 0, 1]);
        assert_eq!(
            metrics.get_migration_new_request_count(TEST_MODEL),
            u64::from(!mid_stream)
        );
        assert_eq!(
            metrics.get_migration_ongoing_request_count(TEST_MODEL),
            u64::from(mid_stream)
        );
    }

    #[tokio::test]
    async fn test_retry_manager_new_request_cancelled_during_handshake() {
        run_cancel_during_handshake(false, false).await;
    }

    #[tokio::test]
    async fn test_retry_manager_ongoing_request_cancelled_during_handshake() {
        run_cancel_during_handshake(true, false).await;
    }

    #[tokio::test]
    async fn test_retry_manager_new_request_attempt_cancelled_before_parent() {
        run_cancel_during_handshake(false, true).await;
    }

    /// Test case 8: No migration for guided-decoding (structured-output) requests
    ///
    /// Bug (#7634): When a worker crashes mid-stream during a structured-output
    /// (json_schema) request, migration appends already-generated token IDs back onto
    /// token_ids and replays the request to a new worker. However, backends initialize
    /// the guided-decoding FSM fresh for every new request and only advance it on newly-
    /// generated tokens — not on context/prompt tokens. This causes the FSM to restart
    /// from the schema root while treating already-generated tokens as context, producing
    /// duplicated or nested JSON in the final response.
    ///
    /// Fix: Disable migration for structured-output requests by zeroing retries_left in
    /// RetryManager::build() when guided_decoding is set, propagating the error cleanly.
    ///
    /// Expected behavior BEFORE fix: All 10 responses received (migration happened — wrong)
    /// Expected behavior AFTER fix: 3 successful + 1 error (migration blocked — correct)
    #[tokio::test]
    async fn test_retry_manager_no_migration_for_guided_decoding() {
        dynamo_runtime::logging::init();

        let context_id = uuid::Uuid::new_v4().to_string();
        let mut request = create_mock_request(10);
        // Set guided decoding (json_schema structured output) on the request
        request.sampling_options.guided_decoding = Some(GuidedDecodingOptions::new(
            Some(serde_json::json!({"type": "object", "properties": {"name": {"type": "string"}}})),
            None,
            None,
            None,
            None,
            None,
            None,
        ));

        // MidStreamFail after 3 tokens: without the fix, migration would succeed and
        // deliver all 10 responses; with the fix, migration is blocked and an error
        // is returned after the 3 partial responses.
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::MidStreamFail { fail_after: 3 },
            10,
            100,
            context_id.clone(),
        ));
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            mock_engine;

        let ctx = Arc::new(Controller::new(context_id.clone()));
        let metrics = Arc::new(Metrics::new());
        let mut retry_manager = RetryManager::build(
            ctx,
            BTreeMap::new(),
            request,
            next_generate,
            3, // migration_limit=3 — should be ignored for guided-decoding requests
            None,
            Arc::new(TEST_MODEL.to_string()),
            metrics.clone(),
            None,
        )
        .await
        .expect("Failed to build RetryManager");

        let mut responses = Vec::new();
        while let Some(response) = retry_manager.next().await {
            responses.push(response);
        }

        // Must receive 3 successful tokens + 1 Disconnected error, NOT all 10.
        // Before the fix this assertion fails because migration proceeds and returns 10.
        assert_eq!(
            responses.len(),
            4,
            "Expected 3 successful + 1 error response (migration must be blocked for \
             guided-decoding), but got {} responses",
            responses.len()
        );

        // First 3 responses should be successful
        for (i, response) in responses[0..3].iter().enumerate() {
            assert!(
                response.err().is_none(),
                "Response {} should be successful",
                i
            );
        }

        // Last response must be the stream-disconnection error
        let last = responses.last().unwrap();
        let err = last
            .err()
            .expect("Last response should be a Disconnected error");
        assert_eq!(
            err.error_type(),
            ErrorType::Disconnected,
            "Error type should be Disconnected"
        );
    }

    /// Test case 9: max_seq_len exceeded limit + 1 disables migration
    ///
    /// Boundary test: prompt has 3 tokens, max_seq_len = 5. After 2 generated tokens the
    /// total is 5 (== max_seq_len) — still migratable. The 3rd generated token would push
    /// the total to 6 (> max_seq_len), which disables migration and stops caching.
    /// The failure is placed right at that point (fail_after: 3) so we see the error
    /// propagated instead of retried.
    #[tokio::test]
    async fn test_retry_manager_max_seq_len_exceeded() {
        dynamo_runtime::logging::init();

        let context_id = uuid::Uuid::new_v4().to_string();
        // Prompt = [1, 2, 3] (len 3). max_seq_len = 5.
        // Token 101 → total 4 ≤ 5: tracked.
        // Token 102 → total 5 ≤ 5: tracked.
        // Token 103 → would-be 6 > 5: NOT tracked, migration disabled.
        // Error follows immediately (fail_after: 3) → not retried.
        let request = create_mock_request(10);
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::MidStreamFail { fail_after: 3 },
            10,
            100,
            context_id.clone(),
        ));
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            mock_engine;

        let ctx = Arc::new(Controller::new(context_id.clone()));
        let metrics = Arc::new(Metrics::new());
        let mut retry_manager = RetryManager::build(
            ctx,
            BTreeMap::new(),
            request,
            next_generate,
            3,
            Some(5), // prompt(3) + 3 generated = 6 > 5 → disables migration
            Arc::new(TEST_MODEL.to_string()),
            metrics.clone(),
            None,
        )
        .await
        .expect("Failed to build RetryManager");

        let mut responses = Vec::new();
        while let Some(response) = retry_manager.next().await {
            responses.push(response);
        }

        // 3 successful tokens + 1 Disconnected error (migration disabled at token 103).
        assert_eq!(
            responses.len(),
            4,
            "Expected 3 successful + 1 error (migration disabled by max_seq_len)"
        );

        for (i, response) in responses[0..3].iter().enumerate() {
            assert!(response.err().is_none(), "Response {} should be OK", i);
        }

        let err = responses[3]
            .err()
            .expect("Last response should be Disconnected error");
        assert_eq!(err.error_type(), ErrorType::Disconnected);

        // max_seq_len disabled further attempts, so no replacement was dispatched.
        assert_eq!(metrics.get_migration_new_request_count(TEST_MODEL), 0);
        assert_eq!(metrics.get_migration_ongoing_request_count(TEST_MODEL), 0);
        // max_seq_len limit was triggered once (at token 103).
        assert_eq!(
            metrics.get_migration_max_seq_len_exceeded_count(TEST_MODEL),
            1
        );
    }

    /// Test case 10: Migration succeeds when sequence length is at max_seq_len
    ///
    /// Boundary test: prompt has 3 tokens, max_seq_len = 5. After 2 generated tokens
    /// the total is exactly 5 (== max_seq_len). The failure occurs at that point
    /// (fail_after: 2). Because we use strict inequality (> not >=), the request is
    /// still migratable and the retry succeeds.
    #[tokio::test]
    async fn test_retry_manager_max_seq_len_at_limit() {
        dynamo_runtime::logging::init();

        let context_id = uuid::Uuid::new_v4().to_string();
        // Prompt = [1, 2, 3] (len 3). max_seq_len = 5.
        // Token 101 → total 4 ≤ 5: tracked.
        // Token 102 → total 5 == 5: tracked (still migratable — strict >).
        // Error (fail_after: 2) → migration succeeds, retry delivers remaining tokens.
        let request = create_mock_request(10);
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::MidStreamFail { fail_after: 2 },
            10,
            100,
            context_id.clone(),
        ));
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            mock_engine;

        let ctx = Arc::new(Controller::new(context_id.clone()));
        let metrics = Arc::new(Metrics::new());
        let mut retry_manager = RetryManager::build(
            ctx,
            BTreeMap::new(),
            request,
            next_generate,
            3,
            Some(5), // prompt(3) + 2 generated = 5 == max_seq_len → still migratable
            Arc::new(TEST_MODEL.to_string()),
            metrics.clone(),
            None,
        )
        .await
        .expect("Failed to build RetryManager");

        let mut responses = Vec::new();
        while let Some(response) = retry_manager.next().await {
            responses.push(response);
        }

        // Migration succeeds — all 10 responses delivered
        assert_eq!(responses.len(), 10);
        for response in &responses {
            assert!(response.err().is_none());
        }

        assert_eq!(metrics.get_migration_ongoing_request_count(TEST_MODEL), 1);

        // The 2 tokens from the first stream were tracked (prompt 3 + gen 2 = 5). The first
        // token of the retry stream pushes the sequence to 6 > 5, which disables migration,
        // so no retry remains and the replay prompt is released.
        assert!(
            retry_manager.request.token_ids.is_empty(),
            "replay prompt pinned after max_seq_len disabled migration"
        );

        // The limit was triggered once (first token of the retry stream exceeded 5).
        assert_eq!(
            metrics.get_migration_max_seq_len_exceeded_count(TEST_MODEL),
            1
        );
    }

    /// Test case 11: Prompt length alone exceeds max_seq_len
    ///
    /// When the prompt tokens already exceed max_seq_len, migration is disabled
    /// in RetryManager::build before any tokens are generated. A mid-stream
    /// failure should propagate the error without attempting migration.
    #[tokio::test]
    async fn test_retry_manager_max_seq_len_exceeded_by_prompt() {
        dynamo_runtime::logging::init();

        let context_id = uuid::Uuid::new_v4().to_string();
        // Prompt = [1, 2, 3] (len 3). max_seq_len = 2, so prompt alone exceeds the limit.
        let request = create_mock_request(10);
        let mock_engine = Arc::new(MockEngine::new(
            MockBehavior::MidStreamFail { fail_after: 3 },
            10,
            100,
            context_id.clone(),
        ));
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            mock_engine;

        let ctx = Arc::new(Controller::new(context_id.clone()));
        let metrics = Arc::new(Metrics::new());
        let mut retry_manager = RetryManager::build(
            ctx,
            BTreeMap::new(),
            request,
            next_generate,
            3,
            Some(2), // prompt(3) > max_seq_len(2) → migration disabled at build time
            Arc::new(TEST_MODEL.to_string()),
            metrics.clone(),
            None,
        )
        .await
        .expect("Failed to build RetryManager");

        let mut responses = Vec::new();
        while let Some(response) = retry_manager.next().await {
            responses.push(response);
        }

        // 3 successful tokens + 1 Disconnected error (migration disabled from the start).
        assert_eq!(
            responses.len(),
            4,
            "Expected 3 successful + 1 error (migration disabled by prompt exceeding max_seq_len)"
        );

        for (i, response) in responses[0..3].iter().enumerate() {
            assert!(response.err().is_none(), "Response {} should be OK", i);
        }

        let err = responses[3]
            .err()
            .expect("Last response should be Disconnected error");
        assert_eq!(err.error_type(), ErrorType::Disconnected);

        // max_seq_len was exceeded at build time (prompt len 3 > 2).
        assert_eq!(
            metrics.get_migration_max_seq_len_exceeded_count(TEST_MODEL),
            1
        );
        // No attempts remained, so no replacement was dispatched.
        assert_eq!(metrics.get_migration_ongoing_request_count(TEST_MODEL), 0);
    }

    /// Smoke test for the byo-preprocessor response shape.
    #[tokio::test]
    async fn test_retry_manager_generic_over_llm_engine_output() {
        dynamo_runtime::logging::init();
        let context_id = uuid::Uuid::new_v4().to_string();

        struct LlmEngineMock(String);

        #[async_trait]
        impl
            AsyncEngine<
                SingleIn<PreprocessedRequest>,
                ManyOut<Annotated<LLMEngineOutput>>,
                anyhow::Error,
            > for LlmEngineMock
        {
            async fn generate(
                &self,
                _request: SingleIn<PreprocessedRequest>,
            ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
                let responses = stream::iter((0..3u32).map(|i| {
                    Annotated::from_data(LLMEngineOutput {
                        token_ids: vec![200 + i],
                        ..Default::default()
                    })
                }));
                let ctx = Arc::new(Controller::new(self.0.clone()));
                Ok(ResponseStream::new(Box::pin(responses), ctx))
            }
        }

        let request = create_mock_request(3);
        let original_request = request.clone();
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
            Arc::new(LlmEngineMock(context_id.clone()));

        let ctx = Arc::new(Controller::new(context_id.clone()));
        let metrics = Arc::new(Metrics::new());
        let mut retry_manager = RetryManager::build(
            ctx,
            BTreeMap::new(),
            request,
            next_generate,
            1,
            None,
            Arc::new(TEST_MODEL.to_string()),
            metrics,
            None,
        )
        .await
        .expect("Failed to build RetryManager");

        // Metadata-only chunks must not copy the shared prompt.
        retry_manager.track_response(&Annotated::from_data(LLMEngineOutput::default()));
        assert!(Arc::ptr_eq(
            &original_request.token_ids,
            &retry_manager.request.token_ids
        ));

        let mut responses = Vec::new();
        while let Some(r) = retry_manager.next().await {
            responses.push(r);
        }
        assert_eq!(responses.len(), 3);
        assert_eq!(
            retry_manager.request.token_ids.as_slice(),
            &[1, 2, 3, 200, 201, 202]
        );
        assert_eq!(original_request.token_ids.as_slice(), &[1, 2, 3]);
        assert!(!Arc::ptr_eq(
            &original_request.token_ids,
            &retry_manager.request.token_ids
        ));
    }

    /// Regression test for the migration-discards-withheld-text bug: a chunk delivered
    /// before a migratable error carries `jailed_text` (whatever the `Backend` decoder was
    /// withholding as a possible hidden-stop-sequence prefix), and the retried attempt's
    /// request must be reseeded from it via `jail_seed` rather than starting the new
    /// decoder unseeded and silently losing that withheld text.
    #[tokio::test]
    async fn test_retry_manager_carries_jail_seed_across_migration() {
        dynamo_runtime::logging::init();
        let context_id = uuid::Uuid::new_v4().to_string();

        struct JailSeedMockEngine {
            calls: Arc<AtomicU32>,
            context_id: String,
        }

        #[async_trait]
        impl
            AsyncEngine<
                SingleIn<PreprocessedRequest>,
                ManyOut<Annotated<BackendOutput>>,
                anyhow::Error,
            > for JailSeedMockEngine
        {
            async fn generate(
                &self,
                request: SingleIn<PreprocessedRequest>,
            ) -> Result<ManyOut<Annotated<BackendOutput>>> {
                let call = self.calls.fetch_add(1, Ordering::SeqCst);
                let (preprocessed_request, _context) = request.transfer(());

                if call == 0 {
                    // First attempt: deliver one good chunk that leaves "STOP" withheld as
                    // a partial hidden-stop-sequence match, then disconnect mid-stream.
                    assert_eq!(
                        preprocessed_request.jail_seed, None,
                        "a first attempt must not start pre-seeded"
                    );
                    let responses = stream::iter(vec![
                        Annotated::from_data(BackendOutput {
                            jailed_text: Some("STOP".to_string().into()),
                            ..create_mock_output(10).data.unwrap()
                        }),
                        Annotated::from_err(
                            DynamoError::builder()
                                .error_type(ErrorType::Disconnected)
                                .message("worker disconnected mid-stream")
                                .build(),
                        ),
                    ]);
                    let ctx = Arc::new(Controller::new(self.context_id.clone()));
                    Ok(ResponseStream::new(Box::pin(responses), ctx))
                } else {
                    // Retry attempt: the withheld text from the abandoned attempt's last
                    // known-good chunk must have been carried onto this request.
                    assert_eq!(
                        preprocessed_request.jail_seed.as_deref(),
                        Some("STOP"),
                        "retry request must be reseeded with the withheld jail text"
                    );
                    let responses = stream::iter(vec![Annotated::from_data(BackendOutput {
                        jailed_text: None,
                        ..create_mock_output(11).data.unwrap()
                    })]);
                    let ctx = Arc::new(Controller::new(self.context_id.clone()));
                    Ok(ResponseStream::new(Box::pin(responses), ctx))
                }
            }
        }

        let request = create_mock_request(5);
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            Arc::new(JailSeedMockEngine {
                calls: Arc::new(AtomicU32::new(0)),
                context_id: context_id.clone(),
            });

        let ctx = Arc::new(Controller::new(context_id.clone()));
        let metrics = Arc::new(Metrics::new());
        let mut retry_manager = RetryManager::build(
            ctx,
            BTreeMap::new(),
            request,
            next_generate,
            1,
            None,
            Arc::new(TEST_MODEL.to_string()),
            metrics,
            None,
        )
        .await
        .expect("Failed to build RetryManager");

        let mut responses = Vec::new();
        while let Some(r) = retry_manager.next().await {
            responses.push(r);
        }

        // One good chunk from the first attempt, one from the retry -- the in-stream
        // error itself is consumed internally to drive the migration, not surfaced.
        assert_eq!(responses.len(), 2);
        assert!(responses.iter().all(|r| r.error.is_none()));
    }

    /// Reports usage the way a worker does: against the prompt it was sent, counting only the
    /// tokens this attempt generated, with every prompt token a prefix-cache hit and every
    /// generated token reported as reasoning. The first `failing_attempts` attempts disconnect
    /// after `fail_after` tokens.
    struct UsageMockEngine {
        calls: Arc<AtomicU32>,
        prompts: Arc<std::sync::Mutex<Vec<Vec<TokenIdType>>>>,
        fail_after: usize,
        failing_attempts: u32,
        context_id: String,
    }

    #[async_trait]
    impl
        AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, anyhow::Error>
        for UsageMockEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<BackendOutput>>> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            let (request, _context) = request.transfer(());
            let prompt = request.token_ids.to_vec();
            self.prompts.lock().unwrap().push(prompt.clone());
            let remaining = request.stop_conditions.max_tokens.unwrap_or(0) as usize;
            let fails = call < self.failing_attempts;
            let generated = if fails {
                self.fail_after.min(remaining)
            } else {
                remaining
            };
            let prompt_tokens = prompt.len() as u32;
            let mut responses: Vec<_> = (0..generated)
                .map(|i| create_mock_output(100 + prompt.len() as u32 + i as u32))
                .collect();
            if fails {
                responses.push(Annotated::from_err(
                    DynamoError::builder()
                        .error_type(ErrorType::Disconnected)
                        .message("worker disconnected mid-stream")
                        .build(),
                ));
            } else if let Some(last) = responses.last_mut().and_then(|r| r.data.as_mut()) {
                last.completion_usage = Some(CompletionUsage {
                    prompt_tokens,
                    completion_tokens: generated as u32,
                    total_tokens: prompt_tokens + generated as u32,
                    prompt_tokens_details: Some(dynamo_protocols::types::PromptTokensDetails {
                        cached_tokens: Some(prompt_tokens),
                        ..Default::default()
                    }),
                    completion_tokens_details: Some(
                        dynamo_protocols::types::CompletionTokensDetails {
                            reasoning_tokens: Some(generated as u32),
                            ..Default::default()
                        },
                    ),
                });
            }
            let ctx = Arc::new(Controller::new(self.context_id.clone()));
            Ok(ResponseStream::new(Box::pin(stream::iter(responses)), ctx))
        }
    }

    async fn run_usage_request(
        request: PreprocessedRequest,
        fail_after: usize,
        failing_attempts: u32,
    ) -> (Vec<Vec<TokenIdType>>, CompletionUsage) {
        dynamo_runtime::logging::init();
        let context_id = uuid::Uuid::new_v4().to_string();
        let prompts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            Arc::new(UsageMockEngine {
                calls: Arc::new(AtomicU32::new(0)),
                prompts: prompts.clone(),
                fail_after,
                failing_attempts,
                context_id: context_id.clone(),
            });
        let mut retry_manager = RetryManager::build(
            Arc::new(Controller::new(context_id)),
            BTreeMap::new(),
            request,
            next_generate,
            failing_attempts.max(1),
            None,
            Arc::new(TEST_MODEL.to_string()),
            Arc::new(Metrics::new()),
            None,
        )
        .await
        .expect("Failed to build RetryManager");

        let mut usage = None;
        while let Some(response) = retry_manager.next().await {
            assert!(response.error.is_none());
            if let Some(reported) = response.data.and_then(|data| data.completion_usage) {
                usage = Some(reported);
            }
        }
        let prompts = prompts.lock().unwrap().clone();
        (prompts, usage.expect("the final attempt reports usage"))
    }

    fn cached_tokens(usage: &CompletionUsage) -> Option<u32> {
        usage
            .prompt_tokens_details
            .as_ref()
            .and_then(|details| details.cached_tokens)
    }

    fn reasoning_tokens(usage: &CompletionUsage) -> Option<u32> {
        usage
            .completion_tokens_details
            .as_ref()
            .and_then(|details| details.reasoning_tokens)
    }

    /// Regression test for #15255: the retried worker counts the replayed tokens as prompt, and
    /// its completion count covers only its own attempt, so the replayed tokens must move from
    /// prompt to completion.
    #[tokio::test]
    async fn test_retry_manager_reports_client_prompt_usage_after_migration() {
        let (prompts, usage) = run_usage_request(create_mock_request(4), 2, 1).await;

        assert_eq!(prompts.len(), 2);
        assert_eq!(
            prompts[1],
            vec![1, 2, 3, 103, 104],
            "retry replays two tokens"
        );
        assert_eq!(usage.prompt_tokens, 3);
        assert_eq!(usage.completion_tokens, 4, "2 delivered before, 2 after");
        assert_eq!(usage.total_tokens, 7);
        assert_eq!(
            cached_tokens(&usage),
            Some(3),
            "the replayed prompt's cache hit, capped at the client's prompt"
        );
        assert!(
            usage.completion_tokens_details.is_none(),
            "the retried attempt's details cover only its own tokens"
        );
    }

    #[tokio::test]
    async fn test_retry_manager_rebases_usage_across_two_migrations() {
        let (prompts, usage) = run_usage_request(create_mock_request(6), 2, 2).await;

        assert_eq!(prompts.len(), 3);
        assert_eq!(prompts[2].len(), 7, "the last retry replays four tokens");
        assert_eq!(usage.prompt_tokens, 3);
        assert_eq!(usage.completion_tokens, 6);
        assert_eq!(usage.total_tokens, 9);
        assert_eq!(cached_tokens(&usage), Some(3));
        assert!(usage.completion_tokens_details.is_none());
    }

    #[tokio::test]
    async fn test_retry_manager_leaves_usage_alone_without_migration() {
        let (prompts, usage) = run_usage_request(create_mock_request(4), 0, 0).await;

        assert_eq!(prompts.len(), 1);
        assert_eq!(usage.prompt_tokens, 3);
        assert_eq!(usage.completion_tokens, 4);
        assert_eq!(usage.total_tokens, 7);
        assert_eq!(cached_tokens(&usage), Some(3));
        assert_eq!(reasoning_tokens(&usage), Some(4));
    }

    /// Records its worker on the shared tracker as routing does. The first attempt fails,
    /// either at dispatch or after one token.
    struct RoutedWorkerEngine {
        calls: AtomicU32,
        fail_at_dispatch: bool,
    }

    #[async_trait]
    impl
        AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, anyhow::Error>
        for RoutedWorkerEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<BackendOutput>>> {
            let first = self.calls.fetch_add(1, Ordering::SeqCst) == 0;
            // The replacement has no rank, so the failed worker's rank must not carry over.
            let (worker, rank) = if first { (1, Some(3)) } else { (2, None) };
            let tracker = request.tracker.as_ref().unwrap();
            tracker.record_worker(worker, rank, "decode");

            let failure = DynamoError::builder()
                .error_type(ErrorType::Disconnected)
                .message("worker died")
                .build();
            if first && self.fail_at_dispatch {
                return Err(failure.into());
            }
            let mut responses = vec![create_mock_output(worker as u32)];
            if first {
                responses.push(Annotated::from_err(failure));
            }
            Ok(ResponseStream::new(
                Box::pin(stream::iter(responses)),
                request.context(),
            ))
        }
    }

    #[tokio::test]
    async fn migration_attributes_each_chunk_to_the_worker_that_produced_it() {
        for fail_at_dispatch in [false, true] {
            let tracker = Arc::new(RequestTracker::new());
            let mut request = create_mock_request(4);
            request.tracker = Some(tracker.clone());
            let mut manager = RetryManager::build(
                Arc::new(Controller::default()),
                BTreeMap::new(),
                request,
                Arc::new(RoutedWorkerEngine {
                    calls: AtomicU32::new(0),
                    fail_at_dispatch,
                }),
                1,
                None,
                Arc::new(TEST_MODEL.to_string()),
                Arc::new(Metrics::new()),
                None,
            )
            .await
            .unwrap();

            let mut seen = Vec::new();
            while let Some(response) = manager.next().await {
                let produced_by = u64::from(response.data.unwrap().token_ids[0]);
                let info = tracker.get_worker_info().unwrap();
                assert_eq!(info.decode_worker_id, Some(produced_by));
                assert_eq!(info.prefill_worker_id, Some(produced_by));
                let rank = (produced_by == 1).then_some(3);
                assert_eq!(info.decode_dp_rank, rank);
                assert_eq!(info.prefill_dp_rank, rank);
                seen.push(produced_by);
            }
            let expected: &[u64] = if fail_at_dispatch { &[2] } else { &[1, 2] };
            assert_eq!(seen, expected);
        }
    }

    #[tokio::test]
    async fn test_retry_manager_cancellation_during_migration_skips_retry_dispatch() {
        dynamo_runtime::logging::init();

        struct CancelBeforeRetryEngine {
            calls: Arc<AtomicU32>,
            root: Arc<Controller>,
            context_id: String,
        }

        #[async_trait]
        impl
            AsyncEngine<
                SingleIn<PreprocessedRequest>,
                ManyOut<Annotated<BackendOutput>>,
                anyhow::Error,
            > for CancelBeforeRetryEngine
        {
            async fn generate(
                &self,
                _request: SingleIn<PreprocessedRequest>,
            ) -> Result<ManyOut<Annotated<BackendOutput>>> {
                let call = self.calls.fetch_add(1, Ordering::SeqCst);
                assert_eq!(call, 0, "cancelled migration must not dispatch a retry");
                let root = self.root.clone();
                let responses = async_stream::stream! {
                    yield create_mock_output(101);
                    root.stop();
                    yield Annotated::from_err(
                        DynamoError::builder()
                            .error_type(ErrorType::Disconnected)
                            .message("worker disconnected")
                            .build(),
                    );
                };
                Ok(ResponseStream::new(
                    Box::pin(responses),
                    Arc::new(Controller::new(self.context_id.clone())),
                ))
            }
        }

        let context_id = uuid::Uuid::new_v4().to_string();
        let root = Arc::new(Controller::new(context_id.clone()));
        let calls = Arc::new(AtomicU32::new(0));
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            Arc::new(CancelBeforeRetryEngine {
                calls: calls.clone(),
                root: root.clone(),
                context_id,
            });
        let mut retry_manager = RetryManager::build(
            root,
            BTreeMap::new(),
            create_mock_request(5),
            next_generate,
            2,
            None,
            Arc::new(TEST_MODEL.to_string()),
            Arc::new(Metrics::new()),
            None,
        )
        .await
        .expect("initial stream should be created");

        assert!(retry_manager.next().await.unwrap().err().is_none());
        let failure = retry_manager
            .next()
            .await
            .expect("disconnect should be returned when retry is cancelled")
            .err()
            .expect("second response should be the original disconnect");

        assert_eq!(failure.error_type(), ErrorType::Disconnected);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(retry_manager.completed_tokens, 1);
        assert_eq!(retry_manager.attempts.next(), 2);
        assert!(retry_manager.pending_migration.is_none());
    }

    /// 2-hop migration: A → fail → B → fail → C. Each retry's
    /// `migration_link` must point at the *latest* failed worker, not the
    /// original.
    #[tokio::test]
    async fn test_retry_manager_propagates_migration_link_over_two_hops() {
        use dynamo_frontend_protocols::worker::preprocessor::TraceLink;
        use dynamo_runtime::pipeline::network::egress::route_span::get_route_trace_context;
        use std::sync::Mutex;

        dynamo_runtime::logging::init();

        type CapturedRoute = (u32, Option<ErrorType>, Option<u64>, usize);

        struct LinkingMockEngine {
            captured_links: Arc<Mutex<Vec<Option<TraceLink>>>>,
            captured_routes: Arc<Mutex<Vec<CapturedRoute>>>,
            worker_links: Vec<TraceLink>,
            context_id: String,
            call_count: Arc<AtomicU32>,
        }

        #[async_trait]
        impl
            AsyncEngine<
                SingleIn<PreprocessedRequest>,
                ManyOut<Annotated<BackendOutput>>,
                anyhow::Error,
            > for LinkingMockEngine
        {
            async fn generate(
                &self,
                request: SingleIn<PreprocessedRequest>,
            ) -> Result<ManyOut<Annotated<BackendOutput>>> {
                let call_num = self.call_count.fetch_add(1, Ordering::SeqCst) as usize;
                let route_trace = get_route_trace_context(&request)
                    .expect("migration wrapper must attach route trace context");
                route_trace.set_selected_worker_id(100 + call_num as u64);
                self.captured_routes.lock().unwrap().push((
                    route_trace.attempt(),
                    route_trace.migration_reason(),
                    route_trace.from_worker_id(),
                    route_trace.tokens_completed(),
                ));
                let (preprocessed_request, _ctx) = request.transfer(());
                self.captured_links
                    .lock()
                    .unwrap()
                    .push(preprocessed_request.migration_link.clone());

                let (tx, rx) = mpsc::channel(1);
                let context_id = self.context_id.clone();
                let fail_this_call = call_num < 2;
                let link = self.worker_links.get(call_num).cloned();
                let responses_already_generated =
                    preprocessed_request.token_ids.len().saturating_sub(3);
                let total_chunks: usize = 6;

                tokio::spawn(async move {
                    let start = responses_already_generated;
                    let end = if fail_this_call {
                        (start + 2).min(total_chunks)
                    } else {
                        total_chunks
                    };
                    for i in start..end {
                        let mut out = create_mock_output(100 + 1 + i as u32);
                        if i == start
                            && let (Some(link), Some(data)) = (&link, out.data.as_mut())
                        {
                            data.worker_trace_link = Some(Box::new(link.clone()));
                        }
                        if tx.send(out).await.is_err() {
                            return;
                        }
                    }
                    if fail_this_call {
                        let err = Annotated::from_err(
                            DynamoError::builder()
                                .error_type(ErrorType::Disconnected)
                                .message("Stream ended before generation completed")
                                .build(),
                        );
                        let _ = tx.send(err).await;
                    }
                });

                let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
                let ctx = Arc::new(Controller::new(context_id));
                Ok(dynamo_runtime::pipeline::ResponseStream::new(
                    Box::pin(stream),
                    ctx,
                ))
            }
        }

        let context_id = uuid::Uuid::new_v4().to_string();
        let request = create_mock_request(6);
        let captured = Arc::new(Mutex::new(Vec::<Option<TraceLink>>::new()));
        let captured_routes = Arc::new(Mutex::new(Vec::new()));
        let link_a = TraceLink {
            trace_id: "0123456789abcdef0123456789abcdef".to_string(),
            span_id: "aaaaaaaaaaaaaaaa".to_string(),
        };
        let link_b = TraceLink {
            trace_id: "0123456789abcdef0123456789abcdef".to_string(),
            span_id: "bbbbbbbbbbbbbbbb".to_string(),
        };

        let engine = Arc::new(LinkingMockEngine {
            captured_links: captured.clone(),
            captured_routes: captured_routes.clone(),
            worker_links: vec![link_a.clone(), link_b.clone()],
            context_id: context_id.clone(),
            call_count: Arc::new(AtomicU32::new(0)),
        });
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            engine;

        let ctx = Arc::new(Controller::new(context_id));
        let metrics = Arc::new(Metrics::new());
        let mut retry_manager = RetryManager::build(
            ctx,
            BTreeMap::new(),
            request,
            next_generate,
            3,
            None,
            Arc::new(TEST_MODEL.to_string()),
            metrics.clone(),
            None,
        )
        .await
        .expect("Failed to build RetryManager");

        let mut responses = Vec::new();
        while let Some(response) = retry_manager.next().await {
            responses.push(response);
        }

        assert_eq!(responses.len(), 6, "expected all 6 chunks across 2 hops");
        for response in &responses {
            assert!(response.err().is_none(), "no chunk should be an error");
        }

        let links = captured.lock().unwrap();
        assert_eq!(
            links.len(),
            3,
            "engine.generate must be called 3 times for a 2-hop migration"
        );
        assert!(
            links[0].is_none(),
            "first attempt has no predecessor — migration_link must be None"
        );
        assert_eq!(
            links[1].as_ref(),
            Some(&link_a),
            "second attempt must link back to worker A"
        );
        assert_eq!(
            links[2].as_ref(),
            Some(&link_b),
            "third attempt must link back to worker B (latest worker, not original)"
        );
        drop(links);

        assert_eq!(
            *captured_routes.lock().unwrap(),
            vec![
                (0, None, None, 0),
                (1, Some(ErrorType::Disconnected), Some(100), 2),
                (2, Some(ErrorType::Disconnected), Some(101), 4),
            ],
            "each retry must carry the failed worker, reason, and delivered-token count"
        );

        assert_eq!(metrics.get_migration_ongoing_request_count(TEST_MODEL), 2);
    }

    /// The `migration retries exhausted` event must name the attempt that
    /// *failed*, not the retry that will never happen.
    ///
    /// `attempts.next()` is incremented at dispatch, so after attempt 0 is
    /// dispatched it already reads 1. Recording that would emit
    /// `request.attempt=1` for a run whose only route span is attempt 0,
    /// so consumers joining lifecycle events to `router.route_request` spans by
    /// `request.attempt` could never correlate the exhaustion event.
    ///
    /// This asserts on the emitted field rather than on struct state, because
    /// struct state is exactly what does *not* catch the off-by-one.
    #[tokio::test]
    async fn test_migration_exhausted_reports_the_attempt_that_failed() {
        use std::sync::Mutex;
        use tracing::field::{Field, Visit};
        use tracing_subscriber::layer::{Context as LayerContext, Layer, SubscriberExt};

        #[derive(Default)]
        struct Captured {
            exhausted_attempt: Option<u64>,
            exhausted_tokens: Option<u64>,
            scheduled_attempts: Vec<u64>,
        }

        struct AttemptVisitor {
            message: Option<String>,
            attempt: Option<u64>,
            tokens: Option<u64>,
        }

        impl Visit for AttemptVisitor {
            fn record_u64(&mut self, field: &Field, value: u64) {
                match field.name() {
                    "request.attempt" => self.attempt = Some(value),
                    "migration.tokens_completed" => self.tokens = Some(value),
                    _ => {}
                }
            }
            fn record_i64(&mut self, field: &Field, value: i64) {
                match field.name() {
                    "request.attempt" => self.attempt = Some(value as u64),
                    "migration.tokens_completed" => self.tokens = Some(value as u64),
                    _ => {}
                }
            }
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                if field.name() == "message" {
                    self.message = Some(format!("{value:?}"));
                }
            }
        }

        struct CaptureLayer(Arc<Mutex<Captured>>);

        impl<S: tracing::Subscriber> Layer<S> for CaptureLayer {
            fn on_event(&self, event: &tracing::Event<'_>, _ctx: LayerContext<'_, S>) {
                let mut visitor = AttemptVisitor {
                    message: None,
                    attempt: None,
                    tokens: None,
                };
                event.record(&mut visitor);
                let (Some(message), Some(attempt)) = (visitor.message, visitor.attempt) else {
                    return;
                };
                let mut captured = self.0.lock().unwrap();
                if message.contains("migration retries exhausted") {
                    captured.exhausted_attempt = Some(attempt);
                    captured.exhausted_tokens = visitor.tokens;
                } else if message.contains("migration retry scheduled") {
                    captured.scheduled_attempts.push(attempt);
                }
            }
        }

        /// Fails mid-stream on every attempt, so retries run out.
        struct AlwaysDisconnectEngine {
            context_id: String,
        }

        #[async_trait]
        impl
            AsyncEngine<
                SingleIn<PreprocessedRequest>,
                ManyOut<Annotated<BackendOutput>>,
                anyhow::Error,
            > for AlwaysDisconnectEngine
        {
            async fn generate(
                &self,
                _request: SingleIn<PreprocessedRequest>,
            ) -> Result<ManyOut<Annotated<BackendOutput>>> {
                let responses = async_stream::stream! {
                    yield create_mock_output(101);
                    yield Annotated::from_err(
                        DynamoError::builder()
                            .error_type(ErrorType::Disconnected)
                            .message("worker disconnected")
                            .build(),
                    );
                };
                Ok(ResponseStream::new(
                    Box::pin(responses),
                    Arc::new(Controller::new(self.context_id.clone())),
                ))
            }
        }

        let captured = Arc::new(Mutex::new(Captured::default()));
        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let subscriber = tracing_subscriber::registry().with(CaptureLayer(Arc::clone(&captured)));

        let context_id = uuid::Uuid::new_v4().to_string();
        let root = Arc::new(Controller::new(context_id.clone()));
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            Arc::new(AlwaysDisconnectEngine {
                context_id: context_id.clone(),
            });

        // One retry: attempt 0 dispatches, fails, schedules attempt 1; attempt 1
        // dispatches, fails, and exhausts.
        let retries = 1;
        let manager = tracing::subscriber::with_default(subscriber, || {
            futures::executor::block_on(async {
                let mut manager = RetryManager::build(
                    root,
                    BTreeMap::new(),
                    create_mock_request(50),
                    next_generate,
                    retries,
                    None,
                    Arc::new(TEST_MODEL.to_string()),
                    Arc::new(Metrics::new()),
                    None,
                )
                .await
                .expect("initial stream should be created");
                while let Some(response) = manager.next().await {
                    if response.err().is_some() {
                        break;
                    }
                }
                manager
            })
        });

        let captured = captured.lock().unwrap();
        let last_dispatched = manager.attempts.last();
        assert_eq!(
            captured.exhausted_attempt,
            Some(u64::from(last_dispatched)),
            "exhaustion must name the attempt that failed ({last_dispatched}), \
             not the retry that never ran; scheduled={:?}",
            captured.scheduled_attempts
        );
        // The tally must include the final allowed attempt. `new_stream`
        // consumes the attempt budget before dispatching, so that attempt runs
        // with the counter already at zero; when the tally sat behind the
        // replay guard in `track_response`, the token it delivered was dropped
        // and this reported 1 instead of 2.
        assert_eq!(
            captured.exhausted_tokens,
            Some(2),
            "exhaustion must count the token from the final allowed attempt, \
             not just the attempts that had retries left"
        );
        // The forward-looking event keeps naming the retry it schedules, and that
        // attempt really is dispatched.
        assert_eq!(
            captured.scheduled_attempts,
            vec![u64::from(last_dispatched)],
            "retry scheduled must name the upcoming attempt"
        );
    }

    // --- Real-Backend migration integration tests -------------------------------------
    //
    // `create_mock_output` above fabricates already-decoded `BackendOutput` text directly,
    // so `test_retry_manager_carries_jail_seed_across_migration` only proves the
    // `jail_seed` field gets copied between hand-built mocks -- removing the real `Backend`
    // seed consumption entirely would not fail it. The tests below instead run raw
    // (undetokenized) token ids through a real `dynamo_preprocessor::backend::Backend` wrapping a real
    // `Decoder`, so a migration retry re-creates an actual fresh decoder the way the
    // production pipeline does, and prove the checkpoint is consumed correctly by it.

    /// Token 1 decodes to "o", 2 to "there", 3 to "zzy" -- letters chosen so a hidden stop
    /// of "ozzy" can complete across a migration boundary (token 1 on the first attempt,
    /// the remainder on the retry), and so an ordinary continuation ("o" then "there") is
    /// legible as "othere".
    struct LetterTokenizer;

    impl dynamo_tokenizers::traits::Encoder for LetterTokenizer {
        fn encode(&self, _input: &str) -> anyhow::Result<dynamo_tokenizers::Encoding> {
            Ok(dynamo_tokenizers::Encoding::Sp(vec![]))
        }
        fn encode_batch(
            &self,
            _inputs: &[&str],
        ) -> anyhow::Result<Vec<dynamo_tokenizers::Encoding>> {
            Ok(vec![])
        }
    }

    impl dynamo_tokenizers::traits::Decoder for LetterTokenizer {
        fn decode(
            &self,
            token_ids: &[TokenIdType],
            _skip_special_tokens: bool,
        ) -> anyhow::Result<dynamo_tokenizers::traits::DecodeResult> {
            let text: String = token_ids
                .iter()
                .map(|&id| match id {
                    1 => "o",
                    2 => "there",
                    3 => "zzy",
                    other => panic!("unexpected token id in LetterTokenizer: {other}"),
                })
                .collect();
            Ok(dynamo_tokenizers::traits::DecodeResult::Complete(text))
        }
    }

    impl dynamo_tokenizers::traits::Tokenizer for LetterTokenizer {}

    fn letter_backend() -> Arc<dynamo_preprocessor::backend::Backend> {
        let tokenizer: Arc<dyn dynamo_tokenizers::traits::Tokenizer> = Arc::new(LetterTokenizer);
        dynamo_preprocessor::backend::Backend::from_tokenizer(dynamo_tokenizers::Tokenizer::from(
            tokenizer,
        ))
    }

    fn jail_request(stop: Option<Vec<String>>) -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model(TEST_MODEL.to_string())
            .token_ids(vec![])
            .stop_conditions(StopConditions {
                stop,
                ..Default::default()
            })
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .build()
            .expect("valid preprocessed request")
    }

    /// Emits raw token ids for a real `Backend`/`Decoder` to detokenize: `first_attempt_tokens`
    /// then a migratable disconnect on the first call, `retry_tokens` to completion on the
    /// second.
    struct RawTokenMigrationEngine {
        calls: Arc<AtomicU32>,
        first_attempt_tokens: Vec<u32>,
        retry_tokens: Vec<u32>,
        context_id: String,
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for RawTokenMigrationEngine
    {
        async fn generate(
            &self,
            _request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            let ctx = Arc::new(Controller::new(self.context_id.clone()));
            let tokens = if call == 0 {
                &self.first_attempt_tokens
            } else {
                &self.retry_tokens
            };
            let mut chunks: Vec<_> = tokens
                .iter()
                .map(|&id| {
                    Annotated::from_data(LLMEngineOutput {
                        token_ids: vec![id],
                        log_probs: Some(vec![f64::from(id)]),
                        index: Some(0),
                        ..Default::default()
                    })
                })
                .collect();
            if call == 0 {
                chunks.push(Annotated::from_err(
                    DynamoError::builder()
                        .error_type(ErrorType::Disconnected)
                        .message("worker disconnected mid-stream")
                        .build(),
                ));
            }
            Ok(ResponseStream::new(Box::pin(stream::iter(chunks)), ctx))
        }
    }

    /// Wraps a raw-token engine with a real `Backend`, so `RetryManager`'s `next_generate`
    /// re-creates an actual fresh `Decoder` on every retry, exactly as the production
    /// pipeline does (migration sits outside `Backend` from the response's perspective; see
    /// `lib/frontend/discovery/src/pipeline.rs`).
    struct BackendWrappedEngine {
        backend: Arc<dynamo_preprocessor::backend::Backend>,
        raw_engine: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>>,
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>
        for BackendWrappedEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<BackendOutput>>> {
            Operator::generate(self.backend.as_ref(), request, self.raw_engine.clone()).await
        }
    }

    /// Drives a `RetryManager` wrapping a real `Backend` over a scripted raw-token engine
    /// and returns every data-bearing response for content and accounting assertions.
    async fn run_raw_token_migration_outputs(
        backend: Arc<dynamo_preprocessor::backend::Backend>,
        stop: Option<Vec<String>>,
        first_attempt_tokens: Vec<u32>,
        retry_tokens: Vec<u32>,
    ) -> Vec<BackendOutput> {
        let context_id = uuid::Uuid::new_v4().to_string();
        let raw_engine: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
            Arc::new(RawTokenMigrationEngine {
                calls: Arc::new(AtomicU32::new(0)),
                first_attempt_tokens,
                retry_tokens,
                context_id: context_id.clone(),
            });
        let next_generate: ServerStreamingEngine<PreprocessedRequest, Annotated<BackendOutput>> =
            Arc::new(BackendWrappedEngine {
                backend,
                raw_engine,
            });

        let ctx = Arc::new(Controller::new(context_id.clone()));
        let metrics = Arc::new(Metrics::new());
        let mut retry_manager = RetryManager::build(
            ctx,
            BTreeMap::new(),
            jail_request(stop),
            next_generate,
            1,
            None,
            Arc::new(TEST_MODEL.to_string()),
            metrics,
            None,
        )
        .await
        .expect("Failed to build RetryManager");

        let mut outputs = Vec::new();
        while let Some(response) = retry_manager.next().await {
            if let Some(data) = response.data {
                outputs.push(data);
            }
        }
        outputs
    }

    /// Runs the letter-tokenizer fixture and concatenates its caller-visible text.
    async fn run_raw_token_migration(
        stop: Option<Vec<String>>,
        first_attempt_tokens: Vec<u32>,
        retry_tokens: Vec<u32>,
    ) -> String {
        run_raw_token_migration_outputs(letter_backend(), stop, first_attempt_tokens, retry_tokens)
            .await
            .into_iter()
            .filter_map(|data| data.text)
            .collect()
    }

    /// End-to-end regression for the migration-discards-withheld-text bug, through a real
    /// `Backend`/`Decoder`: a hidden stop "ozzy" withholds "o" on the first attempt, the
    /// worker disconnects, and the retried attempt's fresh decoder must be reseeded from
    /// the checkpoint so "o" plus the retry's "there" reaches the caller as "othere" --
    /// not "there" alone.
    #[tokio::test]
    async fn migration_preserves_withheld_text_through_real_backend_retry() {
        let text = run_raw_token_migration(Some(vec!["ozzy".to_string()]), vec![1], vec![2]).await;
        assert_eq!(text, "othere");
    }

    /// Same setup, but the retry's tokens complete the hidden stop instead of abandoning
    /// it: "o" (withheld, first attempt) plus "zzy" (retry) makes "ozzy", which must stay
    /// fully hidden -- proving the checkpoint doesn't just prevent loss, it still
    /// participates correctly in stop-sequence matching across the migration boundary.
    #[tokio::test]
    async fn migration_hides_stop_sequence_completed_across_real_backend_retry() {
        let text = run_raw_token_migration(Some(vec!["ozzy".to_string()]), vec![1], vec![3]).await;
        assert_eq!(text, "", "the completed hidden stop must not leak any text");
    }

    /// Real byte-fallback tokenizer used to prove migration replays incremental decoder
    /// state rather than treating buffered generated IDs as already-consumed prompt.
    fn byte_fallback_backend() -> Arc<dynamo_preprocessor::backend::Backend> {
        let mut vocab: serde_json::Map<String, serde_json::Value> = (0..256u32)
            .map(|byte| (format!("<0x{byte:02X}>"), byte.into()))
            .collect();
        vocab.insert("!".to_string(), BANG.into());
        let config = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [], "normalizer": null, "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {"type": "Sequence", "decoders": [
                {"type": "ByteFallback"}, {"type": "Fuse"}]},
            "model": {"type": "BPE", "vocab": vocab, "merges": [], "byte_fallback": true}
        });
        let tokenizer: Arc<dyn dynamo_tokenizers::traits::Tokenizer> =
            Arc::new(dynamo_tokenizers::HuggingFaceTokenizer::from_json(config).unwrap());
        dynamo_preprocessor::backend::Backend::from_tokenizer(dynamo_tokenizers::Tokenizer::from(
            tokenizer,
        ))
    }

    // Ids in `byte_fallback_backend`'s vocabulary. `<0xNN>` is id NN: the Hugging Face reader
    // requires every byte token of a byte-fallback vocabulary.
    const BYTE_A: u32 = 0x61;
    const BYTE_LEAD: u32 = 0xC3;
    const BYTE_TAIL: u32 = 0xA9;
    const BANG: u32 = 256;

    /// A buffered ASCII byte from the failed attempt must be released with the retry's
    /// boundary token, while token IDs, per-token strings, and logprobs remain aligned.
    #[tokio::test]
    async fn migration_replays_ascii_byte_fallback_decoder_state() {
        let outputs = run_raw_token_migration_outputs(
            byte_fallback_backend(),
            None,
            vec![BYTE_A],
            vec![BANG],
        )
        .await;
        let text: String = outputs
            .iter()
            .filter_map(|data| data.text.as_deref())
            .collect();
        assert_eq!(text, "a!");

        let accounting: Vec<_> = outputs
            .iter()
            .flat_map(|data| {
                data.token_ids
                    .iter()
                    .copied()
                    .zip(data.tokens.iter().map(|token| token.as_deref()))
                    .zip(data.log_probs.iter().flatten().copied())
                    .map(|((id, token), logprob)| (id, token, logprob))
            })
            .collect();
        assert_eq!(
            accounting,
            vec![
                (BYTE_A, Some("a"), BYTE_A as f64),
                (BANG, Some("!"), BANG as f64)
            ]
        );
    }

    /// Split UTF-8 bytes must combine across attempts; neither byte may be dropped or
    /// double-counted when the retry reconstructs the incremental decoder.
    #[tokio::test]
    async fn migration_replays_multibyte_fallback_decoder_state() {
        let outputs = run_raw_token_migration_outputs(
            byte_fallback_backend(),
            None,
            vec![BYTE_LEAD],
            vec![BYTE_TAIL, BANG],
        )
        .await;
        let text: String = outputs
            .iter()
            .filter_map(|data| data.text.as_deref())
            .collect();
        assert_eq!(text, "é!");

        let accounted: Vec<_> = outputs
            .iter()
            .flat_map(|data| {
                data.token_ids
                    .iter()
                    .copied()
                    .zip(data.tokens.iter().map(|token| token.as_deref()))
                    .zip(data.log_probs.iter().flatten().copied())
                    .map(|((id, token), logprob)| (id, token, logprob))
            })
            .collect();
        assert_eq!(
            accounted,
            vec![
                (BYTE_LEAD, Some("�"), BYTE_LEAD as f64),
                (BYTE_TAIL, Some("�"), BYTE_TAIL as f64),
                (BANG, Some("!"), BANG as f64)
            ]
        );
    }
}
