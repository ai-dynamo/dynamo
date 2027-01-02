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
mod tests;
