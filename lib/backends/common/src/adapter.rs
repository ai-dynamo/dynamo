// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bridges [`LLMEngine`] (the author-facing trait) to [`AsyncEngine`]
//! (the trait `Ingress::for_engine` consumes).
//!
//! Decode-mode disagg defers `engine.abort()` until the first chunk to
//! avoid orphaning the prefill peer's NIXL KV transfer.

use std::pin::Pin;
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput;
use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
use dynamo_runtime::engine::AsyncEngineContext;
use dynamo_runtime::pipeline::{
    AsyncEngine, AsyncEngineContextProvider, Error, ManyOut, ResponseStream, SingleIn,
};
use dynamo_runtime::protocols::annotated::Annotated;
use dynamo_runtime::protocols::maybe_error::MaybeError;
use futures::{Stream, StreamExt, stream::BoxStream};
use opentelemetry::trace::{SpanContext, SpanId, Status, TraceFlags, TraceId, TraceState};
use tokio::sync::{oneshot, watch};
use tokio_util::sync::CancellationToken;
use tracing::Instrument;
use tracing_opentelemetry::OpenTelemetrySpanExt;

use crate::disagg::DisaggregationMode;
use crate::engine::{FinishReason, FirstTokenNotifier, GenerateContext, LLMEngine, RawEngine};
use crate::error::{BackendError, DynamoError, ErrorType};
use crate::first_token::FirstTokenSource;
use crate::nvtx_stages::StagesOwner;

const ABORT_TIMEOUT: Duration = Duration::from_secs(5);

/// Test-only override count. Compiled out of release builds — tests acquire
/// an `OtlpExportOverride` RAII guard to force-enable the recording
/// fast-path without initializing logging with an OTLP trace exporter.
/// Multiple guards stack; the default is restored when the last drops.
#[cfg(test)]
static OTLP_EXPORT_OVERRIDES: AtomicUsize = AtomicUsize::new(0);

/// Check if OTLP trace-export is enabled.
fn is_otlp_export_enabled() -> bool {
    #[cfg(test)]
    if OTLP_EXPORT_OVERRIDES.load(Ordering::Relaxed) > 0 {
        return true;
    }
    dynamo_runtime::logging::otlp_traces_export_installed()
}

/// On drop, marks the `engine.generate` span as cancelled unless
/// `mark_completed` was called first — distinguishes abandoned streams
/// from clean terminations in trace output.
struct StreamSpanFinalizer {
    span: tracing::Span,
    completed: std::cell::Cell<bool>,
}

impl StreamSpanFinalizer {
    fn new(span: tracing::Span) -> Self {
        Self {
            span,
            completed: std::cell::Cell::new(false),
        }
    }

    fn mark_completed(&self) {
        self.completed.set(true);
    }
}

impl Drop for StreamSpanFinalizer {
    fn drop(&mut self) {
        if !self.completed.get() {
            self.span.record("cancelled", true);
            // Synthetic value outside `FinishReason` — the engine never
            // emits this, only the framework when a stream is abandoned.
            self.span.record("finish_reason", "Dropped");
            self.span
                .set_status(Status::error("stream dropped before terminal"));
        }
    }
}

/// Record ITL percentile attrs on the span. No-op on fewer than 2 token
/// chunks (no sample available). Mutates `samples` in place (sort) so we
/// don't pay for a second allocation; caller doesn't reuse after.
///
/// Percentile method: **nearest-rank** (`idx = round((n-1) * frac)`). For
/// small streams (3–4 samples) the reported p50 is the closest-rank value,
/// not the linear-interpolated median — expect ~1-sample jitter relative to
/// "textbook" definitions. The choice keeps the math cheap and is stable
/// against off-by-one comparisons across consecutive requests.
fn record_itl_distribution(span: &tracing::Span, samples: &mut [f64]) {
    if samples.is_empty() {
        return;
    }
    let avg = samples.iter().sum::<f64>() / samples.len() as f64;
    span.record("avg_itl_ms", format!("{avg:.2}").as_str());
    // partial_cmp can yield None only for NaN; Instant deltas never NaN, so
    // unwrap_or(Equal) is a safe fallback that keeps order stable.
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p = |frac: f64| -> f64 {
        let idx = ((samples.len() - 1) as f64 * frac).round() as usize;
        samples[idx]
    };
    span.record("itl_p50_ms", format!("{:.2}", p(0.50)).as_str());
    span.record("itl_p99_ms", format!("{:.2}", p(0.99)).as_str());
    span.record(
        "itl_max_ms",
        format!("{:.2}", samples[samples.len() - 1]).as_str(),
    );
}

/// Holds a dropped engine stream until abort completes or its deadline expires.
struct CancelMonitorGuard<T> {
    stream: Option<BoxStream<'static, T>>,
    drop_tx: Option<oneshot::Sender<BoxStream<'static, T>>>,
}

impl<T> Stream for CancelMonitorGuard<T> {
    type Item = T;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<T>> {
        match self.stream.as_mut() {
            Some(stream) => stream.as_mut().poll_next(cx),
            None => Poll::Ready(None),
        }
    }
}

impl<T> Drop for CancelMonitorGuard<T> {
    fn drop(&mut self) {
        if let (Some(drop_tx), Some(stream)) = (self.drop_tx.take(), self.stream.take()) {
            let _ = drop_tx.send(stream);
        }
    }
}

pub(crate) struct EngineAdapter {
    engine: Arc<dyn LLMEngine>,
    mode: DisaggregationMode,
    first_token_source: Option<FirstTokenSource>,
    engine_cleanup: CancellationToken,
}

impl EngineAdapter {
    pub(crate) fn new(engine: Arc<dyn LLMEngine>, mode: DisaggregationMode) -> Self {
        Self {
            engine,
            mode,
            first_token_source: None,
            engine_cleanup: CancellationToken::new(),
        }
    }

    pub(crate) fn with_first_token_source(mut self, source: FirstTokenSource) -> Self {
        self.first_token_source = Some(source);
        self
    }

    /// `token` is cancelled when the worker starts `engine.cleanup()`. A
    /// request the engine then ends as cancelled (a `Cancelled` terminal or a
    /// cancellation error), while its client is still waiting, becomes
    /// `EngineShutdown`, which the frontend migrates to another worker.
    pub(crate) fn with_engine_cleanup(mut self, token: CancellationToken) -> Self {
        self.engine_cleanup = token;
        self
    }
}

fn ended_by_engine_cleanup(
    item: &Result<LLMEngineOutput, DynamoError>,
    engine_cleanup: &CancellationToken,
    ctx: &dyn AsyncEngineContext,
) -> bool {
    let is_cancelled = match item {
        Ok(chunk) => matches!(chunk.finish_reason, Some(FinishReason::Cancelled)),
        Err(error) => matches!(
            error.error_type(),
            ErrorType::Cancelled | ErrorType::Backend(BackendError::Cancelled)
        ),
    };
    is_cancelled && engine_cleanup.is_cancelled() && !ctx.is_stopped() && !ctx.is_killed()
}

fn engine_shutdown_error() -> DynamoError {
    DynamoError::builder()
        .error_type(ErrorType::Backend(BackendError::EngineShutdown))
        .message("worker shut down before the request finished")
        .build()
}

/// JSON-shaped wrapper around [`EngineAdapter`] for the `local_endpoint_registry`.
///
/// The runtime's `HealthCheckManager` fires canary requests as
/// `SingleIn<serde_json::Value>` against whatever engine is registered for
/// the endpoint name. The unified backend's network ingress operates on the
/// typed `PreprocessedRequest`, so we register this adapter alongside the
/// network handler: it deserializes the JSON canary into `PreprocessedRequest`,
/// hands it to the same `EngineAdapter`, and re-serializes the response.
pub(crate) struct JsonProbeAdapter {
    inner: Arc<EngineAdapter>,
}

impl JsonProbeAdapter {
    pub(crate) fn new(inner: Arc<EngineAdapter>) -> Self {
        Self { inner }
    }
}

#[async_trait]
impl AsyncEngine<SingleIn<serde_json::Value>, ManyOut<Annotated<serde_json::Value>>, Error>
    for JsonProbeAdapter
{
    async fn generate(
        &self,
        input: SingleIn<serde_json::Value>,
    ) -> Result<ManyOut<Annotated<serde_json::Value>>, Error> {
        let (json, handle) = input.into_parts();
        let request: PreprocessedRequest = serde_json::from_value(json)
            .map_err(|e| anyhow::anyhow!("probe payload deserialization failed: {e}"))?;
        let typed_input = handle.map(|_| request);

        let typed_out = self.inner.generate(typed_input).await?;
        let ctx = typed_out.context();
        let mut inner_stream = typed_out;
        let mapped = async_stream::stream! {
            while let Some(ann) = inner_stream.next().await {
                // HealthCheckManager only inspects `response.err()`; a chunk with
                // `FinishReason::Error` would otherwise serialize as healthy data
                // and mark the endpoint Ready on an engine failure.
                if let Some(err) = ann.data.as_ref().and_then(|chunk| chunk.err()) {
                    yield Annotated::<serde_json::Value>::from_err(err);
                    continue;
                }
                yield ann.map_data(|chunk| serde_json::to_value(&chunk).map_err(|e| e.to_string()));
            }
        };
        Ok(ResponseStream::new(Box::pin(mapped), ctx))
    }
}

#[async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
    for EngineAdapter
{
    async fn generate(
        &self,
        input: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        let (request, handle) = input.into_parts();
        let ctx: Arc<dyn AsyncEngineContext> = handle.context();
        let is_release = request
            .extra_args
            .as_ref()
            .and_then(|args| {
                args.get(dynamo_frontend_protocols::worker::preprocessor::RELEASE_ENCODER_RESULT)
            })
            .and_then(serde_json::Value::as_bool)
            == Some(true);
        if is_release
            && (!self.mode.is_encode()
                || !request.is_encoder_result_release()
                || !self.engine.is_cleanup_request(&request))
        {
            return Err(DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                .message("unsupported or malformed encoder result release")
                .build()
                .into());
        }
        // NVTX `worker.handler.prepare:<role>` opens here. It ends when the engine marks its
        // submit, or when `engine.generate` returns, and `first_output` then runs until the
        // first chunk with tokens, the terminal chunk or an error. An engine whose stream
        // submits on its first poll ends prepare itself, and `first_output` opens at that
        // poll. Dropping `stages` (setup error, stream end or drop) closes both. Empty while
        // `DYN_NVTX` is off.
        let stages = StagesOwner::begin(self.mode, ctx.id());

        // Per-request worker-side span. Nests under `handle_payload` (set up
        // by the runtime's NATS ingress) so the trace tree has a contiguous
        // worker layer. Attributes get filled in across the stream lifecycle:
        // - `model`, `input_tokens`, `disagg_role` on entry,
        // - `migration_trace_id` / `migration_span_id` on entry when the
        //   request carries a predecessor link (prefill→decode handoff or
        //   migration retry),
        // - `ttft_ms` on first non-empty chunk,
        // - `output_tokens`, `finish_reason`, `cancelled`, `itl_*_ms` on
        //   terminal.
        let span = tracing::info_span!(
            target: "request_span",
            "engine.generate",
            model = %request.model,
            input_tokens = request.token_ids.len(),
            disagg_role = self.mode.as_str(),
            migration_trace_id = tracing::field::Empty,
            migration_span_id = tracing::field::Empty,
            ttft_ms = tracing::field::Empty,
            output_tokens = tracing::field::Empty,
            finish_reason = tracing::field::Empty,
            cancelled = tracing::field::Empty,
            error_kind = tracing::field::Empty,
            avg_itl_ms = tracing::field::Empty,
            itl_p50_ms = tracing::field::Empty,
            itl_p99_ms = tracing::field::Empty,
            itl_max_ms = tracing::field::Empty,
        );

        // If this request was migrated (either prefill→decode handoff or a
        // retry from a previous attempt), attach a real OTel Link from
        // engine.generate to the predecessor's span. Tempo / Jaeger render
        // this as a directional pointer — operators can trace the
        // request's path through any number of hops without copy-pasting
        // span IDs. Attribute fallback (`migration_trace_id` /
        // `migration_span_id`) covers JSONL log readers.
        if let Some(link) = request.migration_link.as_ref() {
            span.record("migration_trace_id", link.trace_id.as_str());
            span.record("migration_span_id", link.span_id.as_str());
            if let (Ok(trace_id), Ok(span_id)) = (
                TraceId::from_hex(&link.trace_id),
                SpanId::from_hex(&link.span_id),
            ) {
                span.add_link(SpanContext::new(
                    trace_id,
                    span_id,
                    TraceFlags::SAMPLED,
                    true, // is_remote
                    TraceState::default(),
                ));
            }
        }

        // Capture this worker's trace identity once, for stamping on the
        // first non-empty chunk. Yields None when `DistributedTraceIdLayer`
        // is not installed.
        let worker_trace_link: Option<dynamo_frontend_protocols::worker::preprocessor::TraceLink> = {
            let link = span.in_scope(|| {
                dynamo_runtime::logging::get_distributed_tracing_context().map(|tc| {
                    dynamo_frontend_protocols::worker::preprocessor::TraceLink {
                        trace_id: tc.trace_id,
                        span_id: tc.span_id,
                    }
                })
            });
            if link.is_none() {
                tracing::trace!(
                    "worker_trace_link inactive — no DistributedTraceContext on \
                     engine.generate (enable OTLP export or JSONL trace context)"
                );
            }
            link
        };

        let is_encoder_control = self.mode.is_encode() && (request.is_probe || is_release);
        // Decode must receive staged KV before it can be aborted.
        let (ft_tx, mut ft_rx) = if self.mode.is_decode() {
            let (tx, rx) = watch::channel(false);
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };

        let dp_rank = request.routing.as_ref().and_then(|routing| routing.dp_rank);
        let first_token = FirstTokenNotifier::for_request(
            ft_tx.clone(),
            self.first_token_source.as_ref(),
            ctx.id(),
            dp_rank,
        );
        let gen_ctx = GenerateContext::with_first_token_notifier(
            ctx.clone(),
            first_token.clone(),
            handle.metadata().clone(),
        )
        .with_nvtx_stages(stages.stages().clone());
        // `.instrument()` the setup call so a setup-time error lands on the
        // same span as the streaming body.
        let chunks = self
            .engine
            .generate(request, gen_ctx)
            .instrument(span.clone())
            .await
            .map_err(|e| {
                span.record("error_kind", "setup_failed");
                span.set_status(Status::error("setup_failed"));
                tracing::debug!(
                    request_id = ctx.id(),
                    error = %e,
                    error_type = ?e.error_type(),
                    "engine.generate setup failed",
                );
                Error::from(e)
            })?;
        // Opens first_output unless the engine marked its submit, or deferred it to the
        // stream's first poll.
        stages.stages().generate_returned();
        let request_start = Instant::now();

        let (drop_tx, mut drop_rx) = oneshot::channel();
        let abort_engine = self.engine.clone();
        let abort_ctx = ctx.clone();
        tokio::spawn(async move {
            let mut dropped_stream = None;
            // Stream teardown may race with cancellation.
            let cancelled = tokio::select! {
                _ = abort_ctx.stopped() => {
                    tracing::debug!(request_id = abort_ctx.id(), "cancellation observed (stopped)");
                    true
                }
                _ = abort_ctx.killed() => {
                    tracing::debug!(request_id = abort_ctx.id(), "cancellation observed (killed)");
                    true
                }
                stream = &mut drop_rx => {
                    dropped_stream = Some(stream);
                    abort_ctx.is_stopped() || abort_ctx.is_killed()
                },
            };
            if !cancelled {
                return;
            }
            // `biased`: if first-token AND drop both fire in the same cycle,
            // prefer first-token — the request reached the abortable state.
            // `wait_for` `Err(Closed)` (all senders dropped) means the
            // request was torn down before first-token; treat as drop.
            if let Some(rx) = &mut ft_rx
                && !*rx.borrow()
            {
                if dropped_stream.is_some() {
                    return;
                }
                tracing::debug!(
                    request_id = abort_ctx.id(),
                    "deferring engine.abort() until first-token observed"
                );
                tokio::select! {
                    biased;
                    res = rx.wait_for(|v| *v) => {
                        if res.is_err() {
                            return;
                        }
                    }
                    _ = &mut drop_rx => return,
                }
            }
            if tokio::time::timeout(ABORT_TIMEOUT, abort_engine.abort(abort_ctx.clone()))
                .await
                .is_err()
            {
                tracing::warn!(
                    request_id = abort_ctx.id(),
                    timeout_secs = ABORT_TIMEOUT.as_secs(),
                    "engine abort timed out; releasing cancelled stream"
                );
            }
            drop((dropped_stream, drop_rx));
        });

        #[cfg(debug_assertions)]
        let chunks = crate::validate::wrap(
            chunks,
            if is_encoder_control {
                // Probes and releases acknowledge completion without exporting a handoff.
                DisaggregationMode::Aggregated
            } else {
                self.mode
            },
        );
        let guard = CancelMonitorGuard {
            stream: Some(chunks),
            drop_tx: Some(drop_tx),
        };

        let stream_ctx = ctx.clone();
        let stream_span = span.clone();
        let should_record_attrs = is_otlp_export_enabled();
        // Prefill and Encode both produce empty-token terminals carrying
        // their handoff payload (disaggregated_params and encoder_result
        // respectively), so both need the worker_trace_link stamped on
        // the terminal even when the chunk has no tokens.
        let is_handoff_terminal_mode =
            self.mode.is_prefill() || (self.mode.is_encode() && !is_encoder_control);
        let finalizer_span = span.clone();
        let engine_cleanup = self.engine_cleanup.clone();
        let mapped = async_stream::stream! {
            let finalizer = StreamSpanFinalizer::new(finalizer_span);
            let stages = stages;
            // First poll: a lazy stream submits now. No-op if first_output already opened.
            stages.stages().engine_start(None);
            let mut inner = guard;
            let mut chunk_count: usize = 0;
            let mut output_token_count: usize = 0;
            let mut signalled = false;
            // ITL samples (ms) — millisecond gap between successive non-empty
            // token chunks. Aggregate; we only render percentiles at terminal
            // so the per-chunk overhead is one timestamp + one Vec push.
            let mut itl_samples_ms: Vec<f64> = Vec::new();
            let mut last_token_at: Option<Instant> = None;
            // Moving an item is a ~1 KB copy: defer the error as a flag and
            // edit `item` in place. The flag is never cleared: the `Err` arm
            // always ends the loop.
            let mut needs_shutdown_error = false;
            loop {
                let mut item = if needs_shutdown_error {
                    Err(engine_shutdown_error())
                } else {
                    match inner.next().await {
                        Some(item) => item,
                        None => break,
                    }
                };
                chunk_count += 1;
                if ended_by_engine_cleanup(&item, &engine_cleanup, &*stream_ctx) {
                    match &mut item {
                        // Forward the chunk's tokens first: the migrated
                        // continuation resumes from the tokens it has seen.
                        Ok(chunk) if !chunk.token_ids.is_empty() => {
                            chunk.finish_reason = None;
                            needs_shutdown_error = true;
                        }
                        _ => item = Err(engine_shutdown_error()),
                    }
                }
                match item {
                    Ok(mut chunk) => {
                        // First non-empty chunk: release deferred abort, record
                        // ttft, and stamp this worker's trace link on the chunk
                        // so downstream consumers (PrefillRouter on disagg,
                        // migration RetryManager on retries) can propagate it.
                        // Token-less chunks (SGLang's bootstrap handshake) don't count.
                        if !signalled && !chunk.token_ids.is_empty() {
                            if should_record_attrs {
                                let ttft_ms = request_start.elapsed().as_secs_f64() * 1000.0;
                                stream_span.record("ttft_ms", format!("{:.2}", ttft_ms).as_str());
                                last_token_at = Some(Instant::now());
                            }
                            if let Some(notifier) = &first_token {
                                notifier.notify();
                            }
                            stages.stages().finish();
                            if let Some(link) = &worker_trace_link {
                                chunk.worker_trace_link = Some(Box::new(link.clone()));
                            }
                            signalled = true;
                        } else if should_record_attrs
                            && !chunk.token_ids.is_empty()
                            && let Some(prev) = last_token_at
                        {
                            // Subsequent non-empty chunks contribute one ITL sample.
                            let now = Instant::now();
                            itl_samples_ms.push(now.duration_since(prev).as_secs_f64() * 1000.0);
                            last_token_at = Some(now);
                        }
                        if should_record_attrs {
                            output_token_count += chunk.token_ids.len();
                        }
                        let is_terminal = chunk.finish_reason.is_some();
                        if is_terminal {
                            // A prefill or encode terminal carries no tokens.
                            stages.stages().finish();
                        }
                        if should_record_attrs && is_terminal {
                            stream_span.record("output_tokens", output_token_count);
                            if let Some(reason) = chunk.finish_reason.as_ref() {
                                stream_span.record("finish_reason", format!("{:?}", reason).as_str());
                            }
                            stream_span.record("cancelled", stream_ctx.is_stopped());
                            record_itl_distribution(&stream_span, &mut itl_samples_ms);
                        }
                        // Prefill / Encode handoff terminals: also stamp
                        // on the terminal chunk (which may be the FIRST
                        // chunk for these modes, with token_ids empty
                        // when the handoff is via disaggregated_params or
                        // encoder_result). Belt-and-suspenders so the
                        // downstream peer always sees the link even when
                        // the terminal has no tokens.
                        if is_handoff_terminal_mode
                            && is_terminal
                            && chunk.worker_trace_link.is_none()
                            && let Some(link) = &worker_trace_link
                        {
                            chunk.worker_trace_link = Some(Box::new(link.clone()));
                        }
                        yield Annotated::from_data(chunk);
                        if is_terminal {
                            finalizer.mark_completed();
                            break;
                        }
                    }
                    Err(dynamo_err) => {
                        tracing::debug!(
                            request_id = stream_ctx.id(),
                            error = %dynamo_err,
                            "engine stream yielded typed error",
                        );
                        if should_record_attrs {
                            let error_kind = format!("{:?}", dynamo_err.error_type());
                            stream_span.record("error_kind", error_kind.as_str());
                            stream_span.record("output_tokens", output_token_count);
                            stream_span.record("cancelled", stream_ctx.is_stopped());
                            record_itl_distribution(&stream_span, &mut itl_samples_ms);
                            // Surface as OTel status so Tempo / Jaeger render
                            // the span as errored (red, counts in error-rate
                            // dashboards). Use the variant name as a short,
                            // machine-correlatable description — full error
                            // message is available via the trace_id-
                            // correlated log stream.
                            stream_span.set_status(Status::error(error_kind));
                        }
                        stages.stages().finish();
                        yield Annotated::from_err(dynamo_err);
                        finalizer.mark_completed();
                        break;
                    }
                }
            }
            tracing::debug!(
                request_id = stream_ctx.id(),
                chunks = chunk_count,
                cancelled = stream_ctx.is_stopped(),
                "stream complete"
            );
        };
        // `stream_span.record(...)` from the closure mutates the same span
        // we just dropped — `Span` is a cheap handle, clones share storage.

        Ok(ResponseStream::new(Box::pin(mapped), ctx))
    }
}

/// Bridges a [`RawEngine`] to [`AsyncEngine`] — the non-token sibling of
/// [`EngineAdapter`]. Request/response pass through as [`serde_json::Value`]:
/// no `PreprocessedRequest`, no token telemetry (TTFT/ITL), no disagg
/// first-token logic (media generation is aggregated-only). Since the wire
/// shape is already JSON, this doubles as its own health-check probe — no
/// `JsonProbeAdapter` wrapper needed.
pub(crate) struct RawEngineAdapter {
    engine: Arc<dyn RawEngine>,
}

impl RawEngineAdapter {
    pub(crate) fn new(engine: Arc<dyn RawEngine>) -> Self {
        Self { engine }
    }
}

#[async_trait]
impl AsyncEngine<SingleIn<serde_json::Value>, ManyOut<Annotated<serde_json::Value>>, Error>
    for RawEngineAdapter
{
    async fn generate(
        &self,
        input: SingleIn<serde_json::Value>,
    ) -> Result<ManyOut<Annotated<serde_json::Value>>, Error> {
        let (request, handle) = input.into_parts();
        let ctx: Arc<dyn AsyncEngineContext> = handle.context();

        // Per-request span (nests under the runtime's `handle_payload`). No
        // token-level attributes here — just the request id.
        let span = tracing::info_span!(
            target: "request_span",
            "engine.generate",
            request_id = %ctx.id(),
            error_kind = tracing::field::Empty,
        );

        // No first-token signal: raw media engines are aggregated-only, never
        // a disagg decode peer.
        let gen_ctx = GenerateContext::with_metadata(ctx.clone(), None, handle.metadata().clone());
        let chunks = self
            .engine
            .generate(request, gen_ctx)
            .instrument(span.clone())
            .await
            .map_err(|e| {
                span.record("error_kind", "setup_failed");
                span.set_status(Status::error("setup_failed"));
                tracing::debug!(
                    request_id = ctx.id(),
                    error = %e,
                    error_type = ?e.error_type(),
                    "raw engine.generate setup failed",
                );
                Error::from(e)
            })?;

        // Cancellation monitor: call engine.abort() on stop/kill. No
        // first-token deferral (no disagg decode peer to protect).
        let (drop_tx, mut drop_rx) = oneshot::channel();
        let abort_engine = self.engine.clone();
        let abort_ctx = ctx.clone();
        tokio::spawn(async move {
            let mut dropped_stream = None;
            let cancelled = tokio::select! {
                _ = abort_ctx.stopped() => {
                    tracing::debug!(request_id = abort_ctx.id(), "cancellation observed (stopped)");
                    true
                }
                _ = abort_ctx.killed() => {
                    tracing::debug!(request_id = abort_ctx.id(), "cancellation observed (killed)");
                    true
                }
                stream = &mut drop_rx => {
                    dropped_stream = Some(stream);
                    abort_ctx.is_stopped() || abort_ctx.is_killed()
                },
            };
            if cancelled
                && tokio::time::timeout(ABORT_TIMEOUT, abort_engine.abort(abort_ctx.clone()))
                    .await
                    .is_err()
            {
                tracing::warn!(
                    request_id = abort_ctx.id(),
                    timeout_secs = ABORT_TIMEOUT.as_secs(),
                    "engine abort timed out; releasing cancelled stream"
                );
            }
            drop((dropped_stream, drop_rx));
        });
        let guard = CancelMonitorGuard {
            stream: Some(chunks),
            drop_tx: Some(drop_tx),
        };

        let stream_ctx = ctx.clone();
        let finalizer_span = span.clone();
        let mapped = async_stream::stream! {
            let finalizer = StreamSpanFinalizer::new(finalizer_span);
            let mut inner = guard;
            let mut chunk_count: usize = 0;
            while let Some(item) = inner.next().await {
                chunk_count += 1;
                match item {
                    Ok(value) => yield Annotated::from_data(value),
                    Err(dynamo_err) => {
                        tracing::debug!(
                            request_id = stream_ctx.id(),
                            error = %dynamo_err,
                            "raw engine stream yielded typed error",
                        );
                        finalizer.mark_completed();
                        yield Annotated::from_err(dynamo_err);
                        return;
                    }
                }
            }
            // A raw stream has no terminal-chunk marker (the JSON carries no
            // finish_reason); natural end of the generator IS the terminal.
            finalizer.mark_completed();
            tracing::debug!(
                request_id = stream_ctx.id(),
                chunks = chunk_count,
                cancelled = stream_ctx.is_stopped(),
                "raw stream complete"
            );
        };
        Ok(ResponseStream::new(Box::pin(mapped), ctx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{EngineConfig, FinishReason, LLMEngineOutputExt, chunk, usage};
    use crate::error::{BackendError, DynamoError, ErrorType};
    use dynamo_frontend_protocols::worker::{OutputOptions, SamplingOptions, StopConditions};
    use dynamo_runtime::pipeline::Context;
    use futures::StreamExt;
    use futures::stream::BoxStream;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct StreamDropTracker {
        abort_calls: Arc<AtomicUsize>,
        abort_calls_at_drop: Arc<AtomicUsize>,
    }

    impl Drop for StreamDropTracker {
        fn drop(&mut self) {
            self.abort_calls_at_drop
                .store(self.abort_calls.load(Ordering::SeqCst), Ordering::SeqCst);
        }
    }

    /// Mock engine: yields a canned list of chunks with a per-chunk delay, and
    /// records how many times `abort` is called.
    struct MockEngine {
        chunks: Vec<LLMEngineOutput>,
        per_chunk_delay_ms: u64,
        abort_calls: Arc<AtomicUsize>,
        abort_calls_at_stream_drop: Arc<AtomicUsize>,
        pending_abort: Option<Arc<Notify>>,
        setup_err: Option<fn() -> DynamoError>,
    }

    impl MockEngine {
        fn new(chunks: Vec<LLMEngineOutput>) -> (Arc<Self>, Arc<AtomicUsize>) {
            let counter = Arc::new(AtomicUsize::new(0));
            let eng = Arc::new(Self {
                chunks,
                per_chunk_delay_ms: 0,
                abort_calls: counter.clone(),
                abort_calls_at_stream_drop: Arc::new(AtomicUsize::new(usize::MAX)),
                pending_abort: None,
                setup_err: None,
            });
            (eng, counter)
        }
    }

    #[async_trait]
    impl LLMEngine for MockEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            Ok(EngineConfig::default())
        }

        fn is_cleanup_request(&self, request: &PreprocessedRequest) -> bool {
            // The adapter must validate shape even when an engine only checks intent.
            request
                .extra_args
                .as_ref()
                .and_then(|args| args.get("release_encoder_result"))
                == Some(&serde_json::Value::Bool(true))
        }

        async fn generate(
            &self,
            _request: PreprocessedRequest,
            context: GenerateContext,
        ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
            if let Some(make_err) = self.setup_err {
                return Err(make_err());
            }
            let chunks = self.chunks.clone();
            let delay_ms = self.per_chunk_delay_ms;
            let ctx = context.inner_arc();
            let guard = StreamDropTracker {
                abort_calls: self.abort_calls.clone(),
                abort_calls_at_drop: self.abort_calls_at_stream_drop.clone(),
            };
            Ok(Box::pin(async_stream::stream! {
                let _guard = guard;
                for c in chunks {
                    if delay_ms > 0 {
                        tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                    }
                    if ctx.is_stopped() { break; }
                    yield Ok(c);
                }
            }))
        }

        async fn abort(&self, _context: Arc<dyn AsyncEngineContext>) {
            if let Some(started) = &self.pending_abort {
                started.notify_one();
                std::future::pending::<()>().await;
            }
            tokio::task::yield_now().await;
            self.abort_calls.fetch_add(1, Ordering::SeqCst);
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            Ok(())
        }
    }

    fn make_request(token_ids: Vec<u32>) -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("mock".to_string())
            .token_ids(token_ids)
            .stop_conditions(StopConditions::default())
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .build()
            .unwrap()
    }

    #[tokio::test]
    async fn adapter_maps_chunks_to_outputs() {
        let (engine, abort_ct) = MockEngine::new(vec![
            chunk::token(11),
            LLMEngineOutput::length()
                .with_tokens(vec![22])
                .with_usage(usage(3, 2)),
        ]);
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Aggregated);

        let input = Context::new(make_request(vec![1, 2, 3]));
        let stream = adapter.generate(input).await.unwrap();
        let collected: Vec<_> = stream.collect().await;

        assert_eq!(collected.len(), 2);
        let first = collected[0].data.as_ref().unwrap();
        assert_eq!(first.token_ids, vec![11]);
        assert!(first.finish_reason.is_none());

        let second = collected[1].data.as_ref().unwrap();
        assert_eq!(second.token_ids, vec![22]);
        assert!(matches!(second.finish_reason, Some(FinishReason::Length)));
        assert_eq!(
            abort_ct.load(Ordering::SeqCst),
            0,
            "clean completion must not call engine.abort"
        );
    }

    #[tokio::test]
    async fn adapter_cancellation_triggers_engine_abort() {
        for is_kill in [false, true] {
            // Exercise different select orders with cancellation and drop both ready.
            for _ in 0..32 {
                let (engine, abort_ct) = MockEngine::new(vec![chunk::token(1), chunk::token(2)]);
                let abort_calls_at_drop = engine.abort_calls_at_stream_drop.clone();
                let adapter = EngineAdapter::new(engine, DisaggregationMode::Aggregated);
                let input = Context::new(make_request(vec![1]));
                let ctrl = input.context();
                let mut stream = adapter.generate(input).await.unwrap();

                let _first = stream.next().await.expect("at least one chunk");
                if is_kill {
                    ctrl.kill();
                } else {
                    ctrl.stop_generating();
                }
                drop(stream);

                tokio::time::timeout(std::time::Duration::from_secs(1), async {
                    while abort_calls_at_drop.load(Ordering::SeqCst) == usize::MAX {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .expect("engine stream was not released after cancellation");
                assert_eq!(
                    abort_calls_at_drop.load(Ordering::SeqCst),
                    1,
                    "engine stream dropped before abort completed"
                );
                assert_eq!(abort_ct.load(Ordering::SeqCst), 1);
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn adapter_releases_stream_when_abort_stalls() {
        for has_started_abort in [false, true] {
            let (mut engine, _) = MockEngine::new(vec![chunk::token(1)]);
            let started = Arc::new(Notify::new());
            Arc::get_mut(&mut engine).unwrap().pending_abort = Some(started.clone());
            let abort_calls_at_drop = engine.abort_calls_at_stream_drop.clone();
            let adapter = EngineAdapter::new(engine, DisaggregationMode::Aggregated);
            let input = Context::new(make_request(vec![1]));
            let ctrl = input.context();
            let mut stream = adapter.generate(input).await.unwrap();
            stream.next().await.expect("first chunk");
            ctrl.stop_generating();

            if has_started_abort {
                started.notified().await;
                drop(stream);
            } else {
                drop(stream);
                started.notified().await;
            }
            tokio::time::advance(ABORT_TIMEOUT - Duration::from_millis(1)).await;
            assert_eq!(abort_calls_at_drop.load(Ordering::SeqCst), usize::MAX);

            tokio::time::advance(Duration::from_millis(1)).await;
            tokio::task::yield_now().await;
            assert_eq!(
                abort_calls_at_drop.load(Ordering::SeqCst),
                0,
                "engine stream must be released when abort exceeds its deadline"
            );
        }
    }

    #[tokio::test]
    async fn adapter_engine_setup_error_propagates() {
        let engine = Arc::new(MockEngine {
            chunks: vec![],
            per_chunk_delay_ms: 0,
            abort_calls: Arc::new(AtomicUsize::new(0)),
            abort_calls_at_stream_drop: Arc::new(AtomicUsize::new(usize::MAX)),
            pending_abort: None,
            setup_err: Some(|| {
                DynamoError::builder()
                    .error_type(ErrorType::Backend(BackendError::Unknown))
                    .message("init failed")
                    .build()
            }),
        });
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Aggregated);

        let input = Context::new(make_request(vec![1]));
        let err = adapter.generate(input).await.unwrap_err();
        assert!(err.to_string().contains("init failed"));
    }

    /// Engine that yields one regular chunk, then a terminal cancel chunk when
    /// `ctx.is_stopped()` becomes true. Verifies the adapter forwards the
    /// terminal to downstream rather than dropping it on the break.
    struct TerminalOnCancelEngine;

    #[async_trait]
    impl LLMEngine for TerminalOnCancelEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            Ok(EngineConfig::default())
        }
        async fn generate(
            &self,
            _request: PreprocessedRequest,
            ctx: GenerateContext,
        ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
            let ctx = ctx.inner_arc();
            Ok(Box::pin(async_stream::stream! {
                yield Ok(chunk::token(1));
                loop {
                    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                    if ctx.is_stopped() {
                        yield Ok(LLMEngineOutput::cancelled().with_usage(usage(3, 1)));
                        break;
                    }
                }
            }))
        }
        async fn cleanup(&self) -> Result<(), DynamoError> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn adapter_forwards_terminal_cancel_chunk_to_downstream() {
        let adapter = EngineAdapter::new(
            Arc::new(TerminalOnCancelEngine),
            DisaggregationMode::Aggregated,
        );
        let input: Context<PreprocessedRequest> = Context::new(make_request(vec![1]));
        let ctrl = input.context();
        let mut stream = adapter.generate(input).await.unwrap();

        let _first = stream.next().await.expect("first chunk");
        ctrl.stop_generating();

        let rest: Vec<_> = stream.collect().await;
        assert_eq!(
            rest.len(),
            1,
            "downstream must receive the engine's terminal cancel chunk"
        );
        let terminal = rest[0].data.as_ref().unwrap();
        assert!(matches!(
            terminal.finish_reason,
            Some(FinishReason::Cancelled)
        ));
    }

    #[tokio::test]
    async fn adapter_surfaces_typed_invalid_argument_error() {
        let engine = Arc::new(MockEngine {
            chunks: vec![],
            per_chunk_delay_ms: 0,
            abort_calls: Arc::new(AtomicUsize::new(0)),
            abort_calls_at_stream_drop: Arc::new(AtomicUsize::new(usize::MAX)),
            pending_abort: None,
            setup_err: Some(|| {
                DynamoError::builder()
                    .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                    .message("bad param")
                    .build()
            }),
        });
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Aggregated);

        let input = Context::new(make_request(vec![1]));
        let err = adapter.generate(input).await.unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("InvalidRequest"), "got: {msg}");
        assert!(msg.contains("bad param"), "got: {msg}");
    }

    /// Engine that yields one chunk and then a typed `Err(DynamoError)`,
    /// proving the adapter forwards a mid-stream typed error as
    /// `Annotated::error` with the `BackendError` variant intact.
    struct TypedMidStreamErrEngine;

    #[async_trait]
    impl LLMEngine for TypedMidStreamErrEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            Ok(EngineConfig::default())
        }
        async fn generate(
            &self,
            _request: PreprocessedRequest,
            _ctx: GenerateContext,
        ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
            Ok(Box::pin(async_stream::stream! {
                yield Ok(chunk::token(1));
                yield Err(DynamoError::builder()
                    .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                    .message("bad mid-stream")
                    .build());
            }))
        }
        async fn cleanup(&self) -> Result<(), DynamoError> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn adapter_forwards_typed_mid_stream_error_as_annotated_error() {
        let adapter = EngineAdapter::new(
            Arc::new(TypedMidStreamErrEngine),
            DisaggregationMode::Aggregated,
        );
        let input = Context::new(make_request(vec![1]));
        let mut stream = adapter.generate(input).await.unwrap();

        let first = stream.next().await.expect("first chunk");
        assert!(first.data.is_some(), "first item carries data");

        let err_item = stream.next().await.expect("typed error item");
        assert!(err_item.is_error(), "second item must be Annotated::error");
        let err = err_item.error.expect("typed DynamoError carried through");
        assert_eq!(
            err.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument),
            "typed BackendError variant must survive end-to-end"
        );
        assert!(err.to_string().contains("bad mid-stream"));

        // No items after the typed error.
        assert!(stream.next().await.is_none());
    }

    /// Ends every request as cancelled after one token, as a sidecar engine
    /// does when `cleanup()` tears down its native streams: with a `Cancelled`
    /// terminal (with or without a final token), or with a cancellation error
    /// as SGLang's native HTTP path does.
    struct CancelledAfterTokenEngine {
        as_error: bool,
        terminal_token: bool,
    }

    #[async_trait]
    impl LLMEngine for CancelledAfterTokenEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            Ok(EngineConfig::default())
        }

        async fn generate(
            &self,
            _request: PreprocessedRequest,
            _context: GenerateContext,
        ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
            let terminal = if self.as_error {
                Err(DynamoError::builder()
                    .error_type(ErrorType::Backend(BackendError::Cancelled))
                    .message("native request cancelled")
                    .build())
            } else if self.terminal_token {
                Ok(LLMEngineOutput::cancelled().with_tokens(vec![12]))
            } else {
                Ok(LLMEngineOutput::cancelled())
            };
            Ok(Box::pin(futures::stream::iter([
                Ok(chunk::token(11)),
                terminal,
            ])))
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            Ok(())
        }
    }

    /// A request the engine ends as cancelled after the worker starts
    /// `engine.cleanup()` reaches the frontend as `EngineShutdown`, which it
    /// migrates, unless the client has already gone.
    #[tokio::test]
    async fn adapter_reports_cleanup_cancellation_as_engine_shutdown() {
        for (as_error, cleanup_started, client_stopped, is_engine_shutdown) in [
            (false, true, false, true),
            (true, true, false, true),
            (false, true, true, false),
            (true, true, true, false),
            (false, false, false, false),
        ] {
            let cleanup = CancellationToken::new();
            let adapter = EngineAdapter::new(
                Arc::new(CancelledAfterTokenEngine {
                    as_error,
                    terminal_token: false,
                }),
                DisaggregationMode::Aggregated,
            )
            .with_engine_cleanup(cleanup.clone());
            let input: Context<PreprocessedRequest> = Context::new(make_request(vec![1]));
            let ctrl = input.context();
            let mut stream = adapter.generate(input).await.unwrap();
            let first = stream.next().await.expect("first chunk");
            assert_eq!(first.data.expect("token").token_ids, vec![11]);

            if cleanup_started {
                cleanup.cancel();
            }
            if client_stopped {
                ctrl.stop_generating();
            }
            let terminal = stream.next().await.expect("terminal");
            if is_engine_shutdown {
                let err = terminal.error.expect("EngineShutdown error");
                assert_eq!(
                    err.error_type(),
                    ErrorType::Backend(BackendError::EngineShutdown)
                );
            } else if as_error {
                let err = terminal.error.expect("cancellation error");
                assert_eq!(
                    err.error_type(),
                    ErrorType::Backend(BackendError::Cancelled)
                );
            } else {
                let chunk = terminal.data.expect("cancelled terminal");
                assert!(matches!(chunk.finish_reason, Some(FinishReason::Cancelled)));
            }
            assert!(stream.next().await.is_none());
        }
    }

    /// A cleanup-cancelled terminal that carries tokens forwards them before
    /// `EngineShutdown`, so the migrated continuation does not lose them.
    #[tokio::test]
    async fn adapter_forwards_tokens_of_cleanup_cancelled_terminal() {
        let cleanup = CancellationToken::new();
        let adapter = EngineAdapter::new(
            Arc::new(CancelledAfterTokenEngine {
                as_error: false,
                terminal_token: true,
            }),
            DisaggregationMode::Aggregated,
        )
        .with_engine_cleanup(cleanup.clone());
        let mut stream = adapter
            .generate(Context::new(make_request(vec![1])))
            .await
            .unwrap();
        let first = stream.next().await.expect("first chunk");
        assert_eq!(first.data.expect("token").token_ids, vec![11]);

        cleanup.cancel();
        let last_tokens = stream.next().await.expect("final tokens");
        let chunk = last_tokens.data.expect("final tokens chunk");
        assert_eq!(chunk.token_ids, vec![12]);
        assert!(chunk.finish_reason.is_none());
        let terminal = stream.next().await.expect("terminal");
        let err = terminal.error.expect("EngineShutdown error");
        assert_eq!(
            err.error_type(),
            ErrorType::Backend(BackendError::EngineShutdown)
        );
        assert!(stream.next().await.is_none());
    }

    // -------------------------------------------------------------------
    // Deferred-abort behaviour for decode-mode workers.
    // -------------------------------------------------------------------

    use tokio::sync::Notify;

    /// Engine whose `generate` parks on a barrier until the test releases
    /// it. Records how many times `abort()` was called so we can assert
    /// on timing.
    struct ParkedEngine {
        release: Arc<Notify>,
        abort_calls: Arc<AtomicUsize>,
    }

    impl ParkedEngine {
        fn new() -> (Arc<Self>, Arc<Notify>, Arc<AtomicUsize>) {
            let release = Arc::new(Notify::new());
            let abort_calls = Arc::new(AtomicUsize::new(0));
            (
                Arc::new(Self {
                    release: release.clone(),
                    abort_calls: abort_calls.clone(),
                }),
                release,
                abort_calls,
            )
        }
    }

    #[async_trait]
    impl LLMEngine for ParkedEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            Ok(EngineConfig::default())
        }
        async fn generate(
            &self,
            _request: PreprocessedRequest,
            _ctx: GenerateContext,
        ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
            let release = self.release.clone();
            Ok(Box::pin(async_stream::stream! {
                release.notified().await;
                yield Ok(chunk::token(42));
                yield Ok(LLMEngineOutput::length().with_usage(usage(1, 1)));
            }))
        }
        async fn abort(&self, _ctx: Arc<dyn AsyncEngineContext>) {
            self.abort_calls.fetch_add(1, Ordering::SeqCst);
        }
        async fn cleanup(&self) -> Result<(), DynamoError> {
            Ok(())
        }
    }

    /// Cancellation before the first chunk must NOT fire `engine.abort()`
    /// until the first chunk lands — early aborts orphan the prefill peer's
    /// NIXL transfer.
    #[tokio::test(start_paused = true)]
    async fn decode_defers_abort_until_first_chunk() {
        let (engine, release, abort_calls) = ParkedEngine::new();
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Decode);

        let input: Context<PreprocessedRequest> = Context::new(make_request(vec![1]));
        let ctrl = input.context();
        let mut stream = adapter.generate(input).await.unwrap();

        ctrl.stop_generating();
        tokio::time::advance(std::time::Duration::from_millis(100)).await;
        assert_eq!(
            abort_calls.load(Ordering::SeqCst),
            0,
            "decode worker must not call engine.abort before first-token"
        );

        release.notify_one();
        let _ = stream.next().await;
        while stream.next().await.is_some() {}

        tokio::time::advance(std::time::Duration::from_millis(100)).await;
        assert_eq!(
            abort_calls.load(Ordering::SeqCst),
            1,
            "abort must fire exactly once after first-token observed"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn non_decode_modes_abort_immediately() {
        for mode in [DisaggregationMode::Aggregated, DisaggregationMode::Prefill] {
            let (engine, release, abort_calls) = ParkedEngine::new();
            let adapter = EngineAdapter::new(engine, mode);
            let input = Context::new(make_request(vec![1]));
            let ctrl = input.context();
            let mut stream = adapter.generate(input).await.unwrap();

            ctrl.stop_generating();
            tokio::time::advance(Duration::from_millis(100)).await;
            assert_eq!(abort_calls.load(Ordering::SeqCst), 1, "{mode:?}");
            release.notify_one();
            while stream.next().await.is_some() {}
            tokio::time::advance(Duration::from_millis(100)).await;
            assert_eq!(abort_calls.load(Ordering::SeqCst), 1, "{mode:?}");
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn cancellation_followed_by_stream_drop_still_aborts() {
        for mode in [DisaggregationMode::Aggregated, DisaggregationMode::Encode] {
            const REQUESTS: usize = 64;
            let (engine, _release, abort_calls) = ParkedEngine::new();
            let engine_lifetime = Arc::downgrade(&engine);
            let adapter = EngineAdapter::new(engine, mode);

            // Exercise the monitor's randomized select order with both signals ready.
            for _ in 0..REQUESTS {
                let input = Context::new(make_request(vec![1]));
                let ctrl = input.context();
                let mut stream = adapter.generate(input).await.unwrap();
                assert!(futures::poll!(stream.next()).is_pending());
                tokio::task::yield_now().await;

                ctrl.stop_generating();
                drop(stream);
            }
            drop(adapter);

            tokio::time::timeout(std::time::Duration::from_secs(2), async {
                while engine_lifetime.strong_count() != 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("cancellation monitors did not finish");
            assert_eq!(
                abort_calls.load(Ordering::SeqCst),
                REQUESTS,
                "every cancelled request must call engine.abort despite stream teardown"
            );
        }
    }

    /// Engine that fires the side-channel first-token notify on entry and
    /// then parks, modelling an engine (e.g. TRT-LLM reading an aqueue) that
    /// observes first-token before the main `generate` stream yields anything.
    struct SideChannelEngine {
        release: Arc<Notify>,
        abort_calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl LLMEngine for SideChannelEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            Ok(EngineConfig::default())
        }
        async fn generate(
            &self,
            _request: PreprocessedRequest,
            ctx: GenerateContext,
        ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
            ctx.notify_first_token();
            let release = self.release.clone();
            Ok(Box::pin(async_stream::stream! {
                release.notified().await;
                yield Ok(LLMEngineOutput::length().with_usage(usage(1, 0)));
            }))
        }
        async fn abort(&self, _ctx: Arc<dyn AsyncEngineContext>) {
            self.abort_calls.fetch_add(1, Ordering::SeqCst);
        }
        async fn cleanup(&self) -> Result<(), DynamoError> {
            Ok(())
        }
    }

    /// Engine firing `ctx.notify_first_token()` from a side channel
    /// releases the deferred abort even when no chunk has flowed.
    #[tokio::test(start_paused = true)]
    async fn decode_side_channel_hook_releases_deferred_abort() {
        let release = Arc::new(Notify::new());
        let abort_calls = Arc::new(AtomicUsize::new(0));
        let engine = Arc::new(SideChannelEngine {
            release: release.clone(),
            abort_calls: abort_calls.clone(),
        });
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Decode);

        let input: Context<PreprocessedRequest> = Context::new(make_request(vec![1]));
        let ctrl = input.context();
        let mut stream = adapter.generate(input).await.unwrap();

        ctrl.stop_generating();
        tokio::time::advance(std::time::Duration::from_millis(100)).await;
        assert_eq!(
            abort_calls.load(Ordering::SeqCst),
            1,
            "side-channel notify must release the deferred abort"
        );

        release.notify_one();
        while stream.next().await.is_some() {}
    }

    /// Engine `FinishReason::Error` terminals must surface through the probe
    /// adapter as `Annotated::error` so `HealthCheckManager::response.err()`
    /// detects them; otherwise the canary marks the endpoint Ready on a
    /// failed run.
    #[tokio::test]
    async fn probe_surfaces_engine_error_terminal_as_annotated_error() {
        let (engine, _) = MockEngine::new(vec![LLMEngineOutput::error("boom".to_string())]);
        let inner = Arc::new(EngineAdapter::new(engine, DisaggregationMode::Aggregated));
        let probe = JsonProbeAdapter::new(inner);

        let payload = serde_json::json!({"token_ids": [1], "_HEALTH_CHECK": true});
        let stream = probe.generate(Context::new(payload)).await.unwrap();
        let collected: Vec<_> = stream.collect().await;

        assert_eq!(collected.len(), 1);
        assert!(
            collected[0].is_error(),
            "error terminal must surface as Annotated::error"
        );
        assert!(
            collected[0]
                .err()
                .expect("typed err")
                .to_string()
                .contains("boom")
        );
    }

    /// Stream drop before first-token must NOT fire abort. The monitor's
    /// `drop_token` arm exits the deferred wait without calling abort.
    #[tokio::test(start_paused = true)]
    async fn decode_stream_drop_without_first_token_does_not_abort() {
        let (engine, _release, abort_calls) = ParkedEngine::new();
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Decode);

        let input: Context<PreprocessedRequest> = Context::new(make_request(vec![1]));
        let ctrl = input.context();
        let stream = adapter.generate(input).await.unwrap();

        ctrl.stop_generating();
        drop(stream);

        tokio::time::advance(std::time::Duration::from_millis(100)).await;
        assert_eq!(
            abort_calls.load(Ordering::SeqCst),
            0,
            "stream drop before first-token must not fire engine.abort"
        );
    }

    /// Stream drop before terminal marks the span `cancelled=true` with
    /// `finish_reason="Dropped"`.
    #[tokio::test(start_paused = true)]
    async fn stream_drop_records_cancellation_on_span() {
        let (captured, _guard) = install_capture();
        let (engine, _release, _abort) = ParkedEngine::new();
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Decode);

        let input: Context<PreprocessedRequest> = Context::new(make_request(vec![1]));
        let mut stream = adapter.generate(input).await.unwrap();

        // Poll once with a timeout so the async-stream closure starts (and
        // constructs the SpanFinalizer); ParkedEngine then pends forever.
        let _ = tokio::time::timeout(std::time::Duration::from_millis(5), stream.next()).await;
        drop(stream);
        tokio::time::advance(std::time::Duration::from_millis(100)).await;
        tokio::task::yield_now().await;

        let fields = captured.0.lock().unwrap().clone();
        assert_eq!(
            fields.get("cancelled").map(String::as_str),
            Some("true"),
            "dropped stream must record cancelled=true; got fields {fields:?}"
        );
        assert_eq!(
            fields.get("finish_reason").map(String::as_str),
            Some("Dropped"),
            "dropped stream must record finish_reason=Dropped; got fields {fields:?}"
        );
    }

    // -------------------------------------------------------------------
    // Auto-span observation. Uses a custom tracing layer that records field
    // values on `engine.generate` spans into a shared map, then asserts on
    // the values the adapter recorded across the stream lifecycle.
    // -------------------------------------------------------------------

    use std::collections::HashMap;
    use std::sync::Mutex;
    use tracing::field::{Field, Visit};
    use tracing::span;
    use tracing_subscriber::Layer;
    use tracing_subscriber::layer::{Context as TraceCtx, SubscriberExt};
    use tracing_subscriber::registry::LookupSpan;
    use tracing_subscriber::util::SubscriberInitExt;

    #[derive(Default, Clone)]
    struct CapturedFields(Arc<Mutex<HashMap<String, String>>>);

    struct FieldRecorder<'a>(&'a mut HashMap<String, String>);

    impl<'a> Visit for FieldRecorder<'a> {
        fn record_str(&mut self, field: &Field, value: &str) {
            self.0.insert(field.name().to_string(), value.to_string());
        }
        fn record_i64(&mut self, field: &Field, value: i64) {
            self.0.insert(field.name().to_string(), value.to_string());
        }
        fn record_u64(&mut self, field: &Field, value: u64) {
            self.0.insert(field.name().to_string(), value.to_string());
        }
        fn record_bool(&mut self, field: &Field, value: bool) {
            self.0.insert(field.name().to_string(), value.to_string());
        }
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            self.0
                .insert(field.name().to_string(), format!("{value:?}"));
        }
    }

    struct CaptureLayer {
        out: CapturedFields,
        span_name: &'static str,
    }

    impl<S> Layer<S> for CaptureLayer
    where
        S: tracing::Subscriber + for<'a> LookupSpan<'a>,
    {
        fn on_new_span(&self, attrs: &span::Attributes<'_>, _id: &span::Id, _ctx: TraceCtx<'_, S>) {
            if attrs.metadata().name() != self.span_name {
                return;
            }
            let mut out = self.out.0.lock().unwrap();
            attrs.record(&mut FieldRecorder(&mut out));
        }

        fn on_record(&self, id: &span::Id, values: &span::Record<'_>, ctx: TraceCtx<'_, S>) {
            if ctx.span(id).is_none_or(|s| s.name() != self.span_name) {
                return;
            }
            let mut out = self.out.0.lock().unwrap();
            values.record(&mut FieldRecorder(&mut out));
        }
    }

    /// RAII counter on `OTLP_EXPORT_OVERRIDES`. Concurrent test guards stack;
    /// the default OTLP-off behavior is restored when the last guard drops.
    /// No env-var mutation, no `unsafe`.
    struct OtlpExportOverride;

    impl OtlpExportOverride {
        fn enable() -> Self {
            OTLP_EXPORT_OVERRIDES.fetch_add(1, Ordering::Relaxed);
            Self
        }
    }

    impl Drop for OtlpExportOverride {
        fn drop(&mut self) {
            OTLP_EXPORT_OVERRIDES.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// Bundle: OTLP override + tracing-subscriber dispatch guard. Tests hold
    /// this for the duration of the captured assertions.
    struct CaptureGuard {
        _otlp: OtlpExportOverride,
        _dispatch: tracing::dispatcher::DefaultGuard,
    }

    /// Force-enable the recording fast-path and install a fresh subscriber
    /// that captures every `engine.generate` field write into a shared map.
    /// Pin a global default `tracing` subscriber for the whole test binary.
    ///
    /// `tracing` caches "is this span enabled?" per callsite in one global
    /// table. With tests installing and dropping subscribers in parallel, the
    /// `engine.generate` callsite can briefly be cached as disabled, so the
    /// trace-context tests miss their span and flake. An always-present global
    /// default keeps it enabled; per-test `set_default` subscribers still take
    /// over on their own thread, so what the tests assert on is unchanged.
    fn ensure_global_test_subscriber() {
        use std::sync::Once;
        static INIT: Once = Once::new();
        INIT.call_once(|| {
            // Ignore the error if a global default was already set elsewhere;
            // any real subscriber is enough to keep the callsite enabled.
            let _ = tracing::subscriber::set_global_default(tracing_subscriber::registry());
        });
    }

    fn install_capture() -> (CapturedFields, CaptureGuard) {
        ensure_global_test_subscriber();
        let otlp = OtlpExportOverride::enable();
        let captured = CapturedFields::default();
        let layer = CaptureLayer {
            out: captured.clone(),
            span_name: "engine.generate",
        };
        let dispatch = tracing_subscriber::registry().with(layer).set_default();
        (
            captured,
            CaptureGuard {
                _otlp: otlp,
                _dispatch: dispatch,
            },
        )
    }

    #[tokio::test]
    async fn auto_span_records_initial_attrs() {
        let (captured, _guard) = install_capture();
        let (engine, _abort) = MockEngine::new(vec![]);
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Aggregated);
        let input = Context::new(make_request(vec![1, 2, 3, 4, 5]));
        let _stream = adapter.generate(input).await.unwrap();

        let fields = captured.0.lock().unwrap().clone();
        assert_eq!(fields.get("model").map(String::as_str), Some("mock"));
        assert_eq!(fields.get("input_tokens").map(String::as_str), Some("5"));
        assert_eq!(fields.get("disagg_role").map(String::as_str), Some("agg"));
    }

    #[tokio::test]
    async fn auto_span_records_terminal_attrs_on_clean_stream() {
        let (captured, _guard) = install_capture();
        let (engine, _abort) = MockEngine::new(vec![
            chunk::token(11),
            chunk::token(22),
            LLMEngineOutput::length()
                .with_tokens(vec![33])
                .with_usage(usage(3, 3)),
        ]);
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Aggregated);
        let input = Context::new(make_request(vec![1, 2, 3]));
        let stream = adapter.generate(input).await.unwrap();
        let _: Vec<_> = stream.collect().await;

        let fields = captured.0.lock().unwrap().clone();
        // 3 chunks, 1 token each → 3 total. Sum-not-count is the contract.
        assert_eq!(fields.get("output_tokens").map(String::as_str), Some("3"));
        assert!(
            fields
                .get("finish_reason")
                .is_some_and(|v| v.contains("Length")),
            "got: {:?}",
            fields.get("finish_reason")
        );
        assert_eq!(fields.get("cancelled").map(String::as_str), Some("false"));
        assert!(
            fields.contains_key("ttft_ms"),
            "ttft_ms missing; got fields: {fields:?}"
        );
        // 3 token chunks → 2 ITL samples → all four ITL attrs populated.
        for key in ["avg_itl_ms", "itl_p50_ms", "itl_p99_ms", "itl_max_ms"] {
            assert!(
                fields.contains_key(key),
                "{key} missing; got fields: {fields:?}"
            );
        }
    }

    #[tokio::test]
    async fn auto_span_marks_cancelled_when_stream_stopped() {
        let (captured, _guard) = install_capture();
        let adapter = EngineAdapter::new(
            Arc::new(TerminalOnCancelEngine),
            DisaggregationMode::Aggregated,
        );
        let input: Context<PreprocessedRequest> = Context::new(make_request(vec![1, 2, 3]));
        let ctrl = input.context();
        let mut stream = adapter.generate(input).await.unwrap();
        let _ = stream.next().await;
        ctrl.stop_generating();
        let _: Vec<_> = stream.collect().await;

        let fields = captured.0.lock().unwrap().clone();
        assert_eq!(fields.get("cancelled").map(String::as_str), Some("true"));
    }

    #[tokio::test]
    async fn auto_span_records_error_kind_on_typed_error() {
        let (captured, _guard) = install_capture();
        let adapter = EngineAdapter::new(
            Arc::new(TypedMidStreamErrEngine),
            DisaggregationMode::Aggregated,
        );
        let input = Context::new(make_request(vec![1]));
        let stream = adapter.generate(input).await.unwrap();
        let _: Vec<_> = stream.collect().await;

        let fields = captured.0.lock().unwrap().clone();
        let err_kind = fields.get("error_kind").cloned().unwrap_or_default();
        assert!(
            err_kind.contains("InvalidArgument"),
            "expected error_kind to contain InvalidArgument, got: {err_kind:?}"
        );
    }

    /// Regression guard: the `engine.generate` span must be created
    /// unconditionally — never gated on `is_otlp_export_enabled()`.
    /// Companion to `auto_span_records_initial_attrs`, which runs WITH
    /// the OTLP override and so wouldn't catch a future refactor that
    /// gates the `info_span!` itself on the fast-path flag.
    #[tokio::test]
    async fn auto_span_fires_without_otlp_override() {
        // Install ONLY the capture layer — no `OtlpExportOverride::enable()`.
        ensure_global_test_subscriber();
        let captured = CapturedFields::default();
        let layer = CaptureLayer {
            out: captured.clone(),
            span_name: "engine.generate",
        };
        let _dispatch = tracing_subscriber::registry().with(layer).set_default();

        let (engine, _abort) = MockEngine::new(vec![chunk::token(7), LLMEngineOutput::length()]);
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Aggregated);
        let input = Context::new(make_request(vec![1, 2, 3]));
        let stream = adapter.generate(input).await.unwrap();
        let _: Vec<_> = stream.collect().await;

        let fields = captured.0.lock().unwrap().clone();
        assert_eq!(
            fields.get("model").map(String::as_str),
            Some("mock"),
            "engine.generate span must be created with `model` attr even when OTLP export is off"
        );
        assert_eq!(
            fields.get("input_tokens").map(String::as_str),
            Some("3"),
            "engine.generate span must record input_tokens at entry"
        );
        assert_eq!(
            fields.get("disagg_role").map(String::as_str),
            Some("agg"),
            "engine.generate span must record disagg_role at entry"
        );
    }

    /// Pure unit test of the percentile helper. Five evenly-spaced samples;
    /// median is the middle, p99 lands on max for n=5.
    #[test]
    fn record_itl_distribution_computes_percentiles() {
        let (captured, _guard) = install_capture();
        let span = tracing::info_span!(
            target: "request_span",
            "engine.generate",
            avg_itl_ms = tracing::field::Empty,
            itl_p50_ms = tracing::field::Empty,
            itl_p99_ms = tracing::field::Empty,
            itl_max_ms = tracing::field::Empty,
        );
        let mut samples = vec![10.0, 20.0, 30.0, 40.0, 50.0];
        record_itl_distribution(&span, &mut samples);

        let fields = captured.0.lock().unwrap().clone();
        assert_eq!(fields.get("avg_itl_ms").map(String::as_str), Some("30.00"));
        assert_eq!(fields.get("itl_p50_ms").map(String::as_str), Some("30.00"));
        assert_eq!(fields.get("itl_p99_ms").map(String::as_str), Some("50.00"));
        assert_eq!(fields.get("itl_max_ms").map(String::as_str), Some("50.00"));
    }

    /// Empty sample set — no-op, no panic, no fields recorded.
    #[test]
    fn record_itl_distribution_no_op_when_empty() {
        let (captured, _guard) = install_capture();
        let span = tracing::info_span!(
            target: "request_span",
            "engine.generate",
            avg_itl_ms = tracing::field::Empty,
        );
        let mut samples: Vec<f64> = vec![];
        record_itl_distribution(&span, &mut samples);
        assert!(!captured.0.lock().unwrap().contains_key("avg_itl_ms"));
    }

    /// Decode-side: `prefill_result` exists but carries no `dynamo_trace`
    /// payload — the link branch must skip cleanly without recording attrs
    /// or panicking.
    #[tokio::test]
    async fn auto_span_no_link_when_migration_link_missing() {
        let (captured, _guard) = install_capture();
        let (engine, _abort) = MockEngine::new(vec![chunk::token(1), LLMEngineOutput::length()]);
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Decode);

        let request = make_request(vec![1, 2, 3]);
        // No migration_link set — link branch must be a no-op.
        let input = Context::new(request);
        let stream = adapter.generate(input).await.unwrap();
        let _: Vec<_> = stream.collect().await;

        let fields = captured.0.lock().unwrap().clone();
        assert!(!fields.contains_key("migration_trace_id"));
        assert!(!fields.contains_key("migration_span_id"));
    }

    /// Decode-side: `migration_link` is set but the hex IDs are
    /// malformed — the link branch records the raw strings as attrs but
    /// skips the OTel Link construction (TraceId::from_hex rejects bad hex).
    /// The test asserts the attrs are still recorded so operators get the
    /// fallback path; if `add_link` ever panics on bad input the test catches
    /// the regression.
    #[tokio::test]
    async fn auto_span_handles_malformed_hex_gracefully() {
        use dynamo_frontend_protocols::worker::preprocessor::TraceLink;

        let (captured, _guard) = install_capture();
        let (engine, _abort) = MockEngine::new(vec![chunk::token(1), LLMEngineOutput::length()]);
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Decode);

        let mut request = make_request(vec![1, 2, 3]);
        request.migration_link = Some(TraceLink {
            trace_id: "not-valid-hex".to_string(),
            span_id: "ALSO-INVALID".to_string(),
        });
        let input = Context::new(request);
        let stream = adapter.generate(input).await.unwrap();
        let _: Vec<_> = stream.collect().await;

        let fields = captured.0.lock().unwrap().clone();
        // Attrs still set (fallback for log analysis).
        assert_eq!(
            fields.get("migration_trace_id").map(String::as_str),
            Some("not-valid-hex")
        );
        assert_eq!(
            fields.get("migration_span_id").map(String::as_str),
            Some("ALSO-INVALID")
        );
        // No panic — Link branch must have skipped via `if let Ok(...)`.
    }

    /// Decode-side: when the upstream request carries a
    /// `migration_link`, the adapter must record `migration_trace_id` and
    /// `migration_span_id` on its `engine.generate` span so operators can
    /// trace the request's migration path.
    #[tokio::test]
    async fn auto_span_records_migration_link() {
        use dynamo_frontend_protocols::worker::preprocessor::TraceLink;

        let (captured, _guard) = install_capture();
        let (engine, _abort) = MockEngine::new(vec![chunk::token(1), LLMEngineOutput::length()]);
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Decode);

        let mut request = make_request(vec![1, 2, 3]);
        request.migration_link = Some(TraceLink {
            trace_id: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string(),
            span_id: "bbbbbbbbbbbbbbbb".to_string(),
        });
        let input = Context::new(request);
        let stream = adapter.generate(input).await.unwrap();
        let _: Vec<_> = stream.collect().await;

        let fields = captured.0.lock().unwrap().clone();
        assert_eq!(
            fields.get("migration_trace_id").map(String::as_str),
            Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        );
        assert_eq!(
            fields.get("migration_span_id").map(String::as_str),
            Some("bbbbbbbbbbbbbbbb")
        );
    }

    // -------------------------------------------------------------------
    // Tests for the writing side of `worker_trace_link` — the adapter
    // stamps the predecessor pointer on outgoing chunks so PrefillRouter
    // (disagg handoff) and RetryManager (migration retry) can propagate it
    // to the next worker. The reading side is covered by
    // `auto_span_records_migration_link` et al. above.
    // -------------------------------------------------------------------

    /// Layer that injects a fixed `DistributedTraceContext` into every
    /// `engine.generate` span. `DistributedTraceIdLayer.on_enter` then
    /// short-circuits instead of panicking on missing `OtelData` (the OTel
    /// SDK is not installed in unit tests). Bootstrapped from a parent
    /// span because `DistributedTraceContext` has private fields.
    struct InjectingTraceContext {
        template: Arc<std::sync::OnceLock<dynamo_runtime::logging::DistributedTraceContext>>,
    }

    impl<S> Layer<S> for InjectingTraceContext
    where
        S: tracing::Subscriber + for<'a> LookupSpan<'a>,
    {
        fn on_new_span(&self, attrs: &span::Attributes<'_>, id: &span::Id, ctx: TraceCtx<'_, S>) {
            if attrs.metadata().name() != "engine.generate" {
                return;
            }
            let Some(tmpl) = self.template.get() else {
                return;
            };
            if let Some(span) = ctx.span(id) {
                span.extensions_mut().insert(tmpl.clone());
            }
        }
    }

    fn install_trace_context_injection() -> (
        tracing::dispatcher::DefaultGuard,
        &'static str, // trace_id
        &'static str, // span_id
    ) {
        const TRACE_ID: &str = "11111111111111111111111111111111";
        const SPAN_ID: &str = "2222222222222222";

        ensure_global_test_subscriber();
        let template = Arc::new(std::sync::OnceLock::new());
        let inject = InjectingTraceContext {
            template: template.clone(),
        };

        let dispatch = tracing_subscriber::registry()
            .with(inject)
            .with(dynamo_runtime::logging::DistributedTraceIdLayer)
            .set_default();

        let bootstrap = tracing::info_span!("test_parent", trace_id = TRACE_ID, span_id = SPAN_ID);
        bootstrap.in_scope(|| {
            let ctx = dynamo_runtime::logging::get_distributed_tracing_context()
                .expect("bootstrap span must yield a DistributedTraceContext");
            template.set(ctx).expect("template should only be set once");
        });

        (dispatch, TRACE_ID, SPAN_ID)
    }

    /// Without `DistributedTraceIdLayer`, chunks must come out unstamped.
    #[tokio::test]
    async fn adapter_does_not_stamp_worker_trace_link_without_trace_context() {
        let (_captured, _guard) = install_capture();

        let (engine, _abort) = MockEngine::new(vec![
            chunk::token(11),
            chunk::token(22),
            LLMEngineOutput::length().with_tokens(vec![33]),
        ]);
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Aggregated);
        let input = Context::new(make_request(vec![1, 2, 3]));
        let stream = adapter.generate(input).await.unwrap();
        let chunks: Vec<_> = stream.collect().await;

        assert_eq!(chunks.len(), 3);
        for (i, item) in chunks.iter().enumerate() {
            let data = item.data.as_ref().expect("chunk should have data");
            assert!(
                data.worker_trace_link.is_none(),
                "chunk {i} must not be stamped when no DistributedTraceContext is available, got {:?}",
                data.worker_trace_link,
            );
        }
    }

    /// Adapter stamps the first non-empty chunk only; subsequent chunks
    /// (including the terminal in Aggregated mode) are left untouched.
    #[tokio::test]
    async fn adapter_stamps_worker_trace_link_on_first_non_empty_chunk() {
        let (_guard, trace_id, span_id) = install_trace_context_injection();

        let (engine, _abort) = MockEngine::new(vec![
            chunk::token(11),
            chunk::token(22),
            LLMEngineOutput::length().with_tokens(vec![33]),
        ]);
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Aggregated);
        let input = Context::new(make_request(vec![1, 2, 3]));
        let stream = adapter.generate(input).await.unwrap();
        let chunks: Vec<_> = stream.collect().await;

        let datas: Vec<_> = chunks.iter().filter_map(|c| c.data.as_ref()).collect();
        assert_eq!(datas.len(), 3);

        let first_link = datas[0]
            .worker_trace_link
            .as_ref()
            .expect("first non-empty chunk must carry worker_trace_link");
        assert_eq!(first_link.trace_id, trace_id);
        assert_eq!(first_link.span_id, span_id);

        assert!(
            datas[1].worker_trace_link.is_none(),
            "second non-empty chunk must not be re-stamped (engine owns the field after first)"
        );
        assert!(
            datas[2].worker_trace_link.is_none(),
            "terminal chunk must not be stamped in Aggregated mode (no prefill→decode handoff)"
        );
    }

    /// Prefill terminal with no token chunks (disagg handoff via
    /// `disaggregated_params`) must still get stamped via the prefill-only
    /// fallback so the decode peer sees the link.
    #[tokio::test]
    async fn prefill_mode_stamps_worker_trace_link_on_terminal_when_no_token_chunks() {
        let (_guard, trace_id, span_id) = install_trace_context_injection();

        let (engine, _abort) = MockEngine::new(vec![LLMEngineOutput::length()]);
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Prefill);
        let input = Context::new(make_request(vec![1, 2, 3]));
        let stream = adapter.generate(input).await.unwrap();
        let chunks: Vec<_> = stream.collect().await;

        assert_eq!(chunks.len(), 1);
        let data = chunks[0]
            .data
            .as_ref()
            .expect("terminal chunk should have data");
        assert!(
            data.token_ids.is_empty(),
            "test precondition: terminal should have no tokens"
        );
        let link = data
            .worker_trace_link
            .as_ref()
            .expect("prefill terminal with no tokens must be stamped via fallback");
        assert_eq!(link.trace_id, trace_id);
        assert_eq!(link.span_id, span_id);
    }

    #[tokio::test]
    async fn encode_release_acknowledges_without_a_handoff_or_trace_link() {
        let (_guard, _, _) = install_trace_context_injection();
        let (engine, _) = MockEngine::new(vec![LLMEngineOutput::stop()]);
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Encode);
        let mut request = make_request(Vec::new());
        request.encoder_result = Some(serde_json::json!({"opaque": "encoder-cache"}));
        request.extra_args = Some(serde_json::json!({"release_encoder_result": true}));
        let stream = adapter.generate(Context::new(request)).await.unwrap();
        let chunks: Vec<_> = stream.collect().await;

        assert_eq!(chunks.len(), 1);
        let ack = chunks[0]
            .data
            .as_ref()
            .expect("successful release acknowledgement");
        assert_eq!(ack.finish_reason, Some(FinishReason::Stop));
        assert!(ack.token_ids.is_empty());
        assert!(ack.encoder_result.is_none());
        assert!(ack.worker_trace_link.is_none());
    }

    #[tokio::test]
    async fn malformed_encoder_release_cannot_run_as_inference() {
        let (engine, _) = MockEngine::new(Vec::new());
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Encode);
        let mut request = make_request(vec![1]);
        request.encoder_result = Some(serde_json::json!({"ref": "original"}));
        request.extra_args = Some(serde_json::json!({"release_encoder_result": true}));
        let error = adapter.generate(Context::new(request)).await.err().unwrap();
        assert_eq!(
            error.downcast_ref::<DynamoError>().unwrap().error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
    }

    #[tokio::test]
    async fn encoder_release_is_rejected_by_backends_without_cleanup_support() {
        let (engine, _, _) = ParkedEngine::new();
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Encode);
        let mut request = make_request(Vec::new());
        request.encoder_result = Some(serde_json::json!({"ref": "original"}));
        request.extra_args = Some(serde_json::json!({"release_encoder_result": true}));
        let error = adapter.generate(Context::new(request)).await.err().unwrap();
        assert_eq!(
            error.downcast_ref::<DynamoError>().unwrap().error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
    }

    #[tokio::test]
    async fn encode_health_probe_acknowledges_without_a_handoff_or_trace_link() {
        let (_guard, _, _) = install_trace_context_injection();
        let (engine, _) = MockEngine::new(vec![LLMEngineOutput::stop()]);
        let adapter = Arc::new(EngineAdapter::new(engine, DisaggregationMode::Encode));
        let probe = JsonProbeAdapter::new(adapter);
        let stream = probe
            .generate(Context::new(serde_json::json!({
                "token_ids": [1], "_HEALTH_CHECK": true,
                "multi_modal_data": {"image": [{"Url": "https://example.com/image.png"}]}
            })))
            .await
            .unwrap();
        let chunks: Vec<_> = stream.collect().await;
        assert_eq!(chunks.len(), 1);
        assert!(!chunks[0].is_error());
        let ack: LLMEngineOutput = serde_json::from_value(chunks[0].data.clone().unwrap()).unwrap();
        assert_eq!(ack.finish_reason, Some(FinishReason::Stop));
        assert!(ack.encoder_result.is_none());
        assert!(ack.worker_trace_link.is_none());
    }

    /// Encode terminal with no token chunks (handoff via
    /// `encoder_result`) must also get stamped via the handoff-mode
    /// fallback so the downstream Prefill/Aggregated peer sees the
    /// link. Mirrors the prefill test above with
    /// `DisaggregationMode::Encode` and an `encode_terminal` chunk.
    #[tokio::test]
    async fn encode_mode_terminal_stamps_worker_trace_link() {
        let (_guard, trace_id, span_id) = install_trace_context_injection();

        let mut map = serde_json::Map::new();
        map.insert("uri".into(), serde_json::Value::String("nixl://e/0".into()));
        let (engine, _abort) = MockEngine::new(vec![LLMEngineOutput::encode_terminal(map)]);
        let adapter = EngineAdapter::new(engine, DisaggregationMode::Encode);
        let input = Context::new(make_request(vec![1, 2, 3]));
        let stream = adapter.generate(input).await.unwrap();
        let chunks: Vec<_> = stream.collect().await;

        assert_eq!(chunks.len(), 1);
        let data = chunks[0]
            .data
            .as_ref()
            .expect("terminal chunk should have data");
        assert!(
            data.token_ids.is_empty(),
            "test precondition: encode terminal has no tokens"
        );
        assert!(
            data.encoder_result.as_ref().is_some_and(|v| v.is_object()),
            "encode terminal must carry encoder_result: Some(Object(_))"
        );
        let link = data
            .worker_trace_link
            .as_ref()
            .expect("encode terminal with no tokens must be stamped via fallback");
        assert_eq!(link.trace_id, trace_id);
        assert_eq!(link.span_id, span_id);
    }

    // -------------------------------------------------------------------
    // RawEngineAdapter (image/video/audio JSON passthrough).
    // -------------------------------------------------------------------

    /// Raw media mock: yields a canned list of JSON values (or a typed
    /// mid-stream error after `err_after` items), and counts `abort` calls.
    struct RawMockEngine {
        chunks: Vec<serde_json::Value>,
        per_chunk_delay_ms: u64,
        err_after: Option<usize>,
        setup_err: Option<fn() -> DynamoError>,
        abort_calls: Arc<AtomicUsize>,
        abort_calls_at_stream_drop: Arc<AtomicUsize>,
        pending_abort: Option<Arc<Notify>>,
    }

    impl RawMockEngine {
        fn new(chunks: Vec<serde_json::Value>) -> Arc<Self> {
            Arc::new(Self {
                chunks,
                per_chunk_delay_ms: 0,
                err_after: None,
                setup_err: None,
                abort_calls: Arc::new(AtomicUsize::new(0)),
                abort_calls_at_stream_drop: Arc::new(AtomicUsize::new(usize::MAX)),
                pending_abort: None,
            })
        }
    }

    #[async_trait]
    impl RawEngine for RawMockEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            Ok(EngineConfig::default())
        }

        async fn generate(
            &self,
            _request: serde_json::Value,
            context: GenerateContext,
        ) -> Result<BoxStream<'static, Result<serde_json::Value, DynamoError>>, DynamoError>
        {
            if let Some(make_err) = self.setup_err {
                return Err(make_err());
            }
            let chunks = self.chunks.clone();
            let delay_ms = self.per_chunk_delay_ms;
            let err_after = self.err_after;
            let ctx = context.inner_arc();
            let guard = StreamDropTracker {
                abort_calls: self.abort_calls.clone(),
                abort_calls_at_drop: self.abort_calls_at_stream_drop.clone(),
            };
            Ok(Box::pin(async_stream::stream! {
                let _guard = guard;
                for (i, c) in chunks.into_iter().enumerate() {
                    if Some(i) == err_after {
                        yield Err(DynamoError::builder()
                            .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                            .message("bad raw mid-stream")
                            .build());
                        return;
                    }
                    if delay_ms > 0 {
                        tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                    }
                    if ctx.is_stopped() { break; }
                    yield Ok(c);
                }
            }))
        }

        async fn abort(&self, _ctx: Arc<dyn AsyncEngineContext>) {
            if let Some(started) = &self.pending_abort {
                started.notify_one();
                std::future::pending::<()>().await;
            }
            tokio::task::yield_now().await;
            self.abort_calls.fetch_add(1, Ordering::SeqCst);
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn raw_adapter_passes_json_chunks_through() {
        let engine = RawMockEngine::new(vec![
            serde_json::json!({"progress": 50}),
            serde_json::json!({"created": 1, "data": [{"url": "http://x/img.png"}]}),
        ]);
        let abort_ct = engine.abort_calls.clone();
        let adapter = RawEngineAdapter::new(engine);

        let input = Context::new(serde_json::json!({"prompt": "a cat"}));
        let stream = adapter.generate(input).await.unwrap();
        let collected: Vec<_> = stream.collect().await;

        assert_eq!(collected.len(), 2);
        assert_eq!(collected[0].data.as_ref().unwrap()["progress"], 50);
        assert_eq!(
            collected[1].data.as_ref().unwrap()["data"][0]["url"],
            "http://x/img.png"
        );
        assert_eq!(
            abort_ct.load(Ordering::SeqCst),
            0,
            "clean completion must not call engine.abort"
        );
    }

    #[tokio::test]
    async fn raw_adapter_setup_error_propagates() {
        let engine = Arc::new(RawMockEngine {
            chunks: vec![],
            per_chunk_delay_ms: 0,
            err_after: None,
            setup_err: Some(|| {
                DynamoError::builder()
                    .error_type(ErrorType::Backend(BackendError::Unknown))
                    .message("raw init failed")
                    .build()
            }),
            abort_calls: Arc::new(AtomicUsize::new(0)),
            abort_calls_at_stream_drop: Arc::new(AtomicUsize::new(usize::MAX)),
            pending_abort: None,
        });
        let adapter = RawEngineAdapter::new(engine);
        let input = Context::new(serde_json::json!({"prompt": "x"}));
        let err = adapter.generate(input).await.unwrap_err();
        assert!(err.to_string().contains("raw init failed"));
    }

    #[tokio::test]
    async fn raw_adapter_forwards_typed_mid_stream_error() {
        let engine = Arc::new(RawMockEngine {
            chunks: vec![serde_json::json!({"progress": 10}), serde_json::json!({})],
            per_chunk_delay_ms: 0,
            err_after: Some(1),
            setup_err: None,
            abort_calls: Arc::new(AtomicUsize::new(0)),
            abort_calls_at_stream_drop: Arc::new(AtomicUsize::new(usize::MAX)),
            pending_abort: None,
        });
        let adapter = RawEngineAdapter::new(engine);
        let input = Context::new(serde_json::json!({"prompt": "x"}));
        let mut stream = adapter.generate(input).await.unwrap();

        let first = stream.next().await.expect("first chunk");
        assert!(first.data.is_some());

        let err_item = stream.next().await.expect("typed error item");
        assert!(err_item.is_error(), "second item must be Annotated::error");
        let err = err_item.error.expect("typed DynamoError carried through");
        assert_eq!(
            err.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(stream.next().await.is_none(), "no items after typed error");
    }

    #[tokio::test(start_paused = true)]
    async fn raw_adapter_releases_stream_when_abort_stalls() {
        for has_started_abort in [false, true] {
            let mut engine = RawMockEngine::new(vec![serde_json::json!({"progress": 1})]);
            let started = Arc::new(Notify::new());
            Arc::get_mut(&mut engine).unwrap().pending_abort = Some(started.clone());
            let abort_calls_at_drop = engine.abort_calls_at_stream_drop.clone();
            let adapter = RawEngineAdapter::new(engine);
            let input = Context::new(serde_json::json!({"prompt": "x"}));
            let ctrl = input.context();
            let mut stream = adapter.generate(input).await.unwrap();
            stream.next().await.expect("first chunk");
            ctrl.stop_generating();

            if has_started_abort {
                started.notified().await;
                drop(stream);
            } else {
                drop(stream);
                started.notified().await;
            }
            tokio::time::advance(ABORT_TIMEOUT - Duration::from_millis(1)).await;
            assert_eq!(abort_calls_at_drop.load(Ordering::SeqCst), usize::MAX);

            tokio::time::advance(Duration::from_millis(1)).await;
            tokio::task::yield_now().await;
            assert_eq!(
                abort_calls_at_drop.load(Ordering::SeqCst),
                0,
                "engine stream must be released when abort exceeds its deadline"
            );
        }
    }

    #[tokio::test]
    async fn raw_adapter_cancellation_triggers_engine_abort() {
        for is_kill in [false, true] {
            for _ in 0..32 {
                let engine = RawMockEngine::new(vec![serde_json::json!({"progress": 1})]);
                let abort_ct = engine.abort_calls.clone();
                let abort_calls_at_drop = engine.abort_calls_at_stream_drop.clone();
                let adapter = RawEngineAdapter::new(engine);
                let input = Context::new(serde_json::json!({"prompt": "x"}));
                let ctrl = input.context();
                let mut stream = adapter.generate(input).await.unwrap();

                let _first = stream.next().await.expect("at least one chunk");
                if is_kill {
                    ctrl.kill();
                } else {
                    ctrl.stop_generating();
                }
                drop(stream);

                tokio::time::timeout(std::time::Duration::from_secs(1), async {
                    while abort_calls_at_drop.load(Ordering::SeqCst) == usize::MAX {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .expect("engine stream was not released after cancellation");
                assert_eq!(
                    abort_calls_at_drop.load(Ordering::SeqCst),
                    1,
                    "engine stream dropped before abort completed"
                );
                assert_eq!(abort_ct.load(Ordering::SeqCst), 1);
            }
        }
    }

    mod nvtx_stages {
        use super::*;
        use crate::engine::HandlerStages;
        use crate::nvtx_stages::ForceStages;
        use tokio::sync::mpsc;

        /// What the probe engine does with its stages inside `generate`.
        #[derive(Clone, Copy)]
        enum Marks {
            /// Nothing: the adapter's fallback places the boundary.
            None,
            /// `engine_start` with this engine id, as an engine that submits in `generate`.
            EngineStart(&'static str),
            /// `end_prepare` with this engine id, as an engine whose stream submits lazily.
            EndPrepare(&'static str),
            /// Fail setup after touching nothing.
            SetupError,
        }

        type Snapshot = Option<(bool, bool, Option<String>)>;
        type EngineItem = Result<LLMEngineOutput, DynamoError>;

        /// Captures the request's stages and their state on entry and on return from
        /// `generate`, then streams whatever the test sends.
        struct ProbeEngine {
            marks: Marks,
            chunks: parking_lot::Mutex<Option<mpsc::UnboundedReceiver<EngineItem>>>,
            stages: parking_lot::Mutex<Option<HandlerStages>>,
            on_entry: parking_lot::Mutex<Snapshot>,
            on_return: parking_lot::Mutex<Snapshot>,
        }

        impl ProbeEngine {
            fn new(marks: Marks) -> (Arc<Self>, mpsc::UnboundedSender<EngineItem>) {
                let (tx, rx) = mpsc::unbounded_channel();
                let engine = Arc::new(Self {
                    marks,
                    chunks: parking_lot::Mutex::new(Some(rx)),
                    stages: parking_lot::Mutex::new(None),
                    on_entry: parking_lot::Mutex::new(None),
                    on_return: parking_lot::Mutex::new(None),
                });
                (engine, tx)
            }

            fn now(&self) -> Snapshot {
                self.stages
                    .lock()
                    .as_ref()
                    .and_then(HandlerStages::snapshot)
            }
        }

        #[async_trait]
        impl LLMEngine for ProbeEngine {
            async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
                Ok(EngineConfig::default())
            }

            async fn generate(
                &self,
                _request: PreprocessedRequest,
                ctx: GenerateContext,
            ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError>
            {
                let stages = ctx.nvtx_stages().clone();
                *self.on_entry.lock() = stages.snapshot();
                *self.stages.lock() = Some(stages.clone());
                match self.marks {
                    Marks::None => {}
                    Marks::EngineStart(engine_rid) => stages.engine_start(Some(engine_rid)),
                    Marks::EndPrepare(engine_rid) => stages.end_prepare(Some(engine_rid)),
                    Marks::SetupError => {
                        return Err(DynamoError::builder()
                            .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                            .message("probe setup error")
                            .build());
                    }
                }
                *self.on_return.lock() = stages.snapshot();
                let mut rx = self.chunks.lock().take().expect("one request per probe");
                Ok(Box::pin(async_stream::stream! {
                    while let Some(item) = rx.recv().await {
                        yield item;
                    }
                }))
            }

            async fn cleanup(&self) -> Result<(), DynamoError> {
                Ok(())
            }
        }

        /// Stages after `generate` returns, and after the stream's first poll.
        struct Boundaries {
            after_generate: Snapshot,
            after_first_poll: Snapshot,
        }

        /// Run one request through the adapter, checking the stages at each boundary.
        async fn run(marks: Marks, mode: DisaggregationMode) -> (Arc<ProbeEngine>, Boundaries) {
            let _force = ForceStages::new();
            let (engine, tx) = ProbeEngine::new(marks);
            let adapter = EngineAdapter::new(engine.clone(), mode);
            let mut stream = adapter
                .generate(Context::new(make_request(vec![1, 2, 3])))
                .await
                .unwrap();
            let after_generate = engine.now();

            // A token-less chunk (SGLang's bootstrap handshake) is not the first output.
            tx.send(Ok(LLMEngineOutput::default())).unwrap();
            stream.next().await.unwrap();
            let after_first_poll = engine.now();
            assert_eq!(after_first_poll.as_ref().map(|(_, f, _)| *f), Some(true));

            tx.send(Ok(chunk::token(7))).unwrap();
            stream.next().await.unwrap();
            assert_eq!(engine.now().map(|(p, f, _)| (p, f)), Some((false, false)));

            tx.send(Ok(LLMEngineOutput::length().with_tokens(vec![8])))
                .unwrap();
            assert!(stream.next().await.unwrap().data.is_some());
            assert!(stream.next().await.is_none());
            (
                engine,
                Boundaries {
                    after_generate,
                    after_first_poll,
                },
            )
        }

        #[tokio::test]
        async fn adapter_opens_first_output_when_generate_returns() {
            let (engine, at) = run(Marks::None, DisaggregationMode::Aggregated).await;
            assert_eq!(*engine.on_entry.lock(), Some((true, false, None)));
            assert_eq!(*engine.on_return.lock(), Some((true, false, None)));
            assert_eq!(at.after_generate, Some((false, true, None)));
            assert_eq!(at.after_first_poll, at.after_generate);
        }

        #[tokio::test]
        async fn engine_start_in_generate_moves_the_boundary_and_names_the_engine_rid() {
            let (engine, at) =
                run(Marks::EngineStart("engine-7"), DisaggregationMode::Decode).await;
            let named = Some("engine-7".to_owned());
            assert_eq!(*engine.on_return.lock(), Some((false, true, named.clone())));
            // The adapter's own calls after `generate` keep the engine's range.
            assert_eq!(at.after_generate, Some((false, true, named)));
            assert_eq!(at.after_first_poll, at.after_generate);
        }

        #[tokio::test]
        async fn end_prepare_defers_first_output_to_the_first_poll_and_names_the_engine_rid() {
            let (engine, at) = run(Marks::EndPrepare("rid-1f"), DisaggregationMode::Prefill).await;
            let named = Some("rid-1f".to_owned());
            assert_eq!(
                *engine.on_return.lock(),
                Some((false, false, named.clone()))
            );
            // Between `generate` returning and the first poll (the ingress's prologue send),
            // neither range is open.
            assert_eq!(at.after_generate, Some((false, false, named.clone())));
            assert_eq!(at.after_first_poll, Some((false, true, named)));
        }

        /// Start a request and poll its stream once, so first_output is open.
        async fn started(
            mode: DisaggregationMode,
        ) -> (
            Arc<ProbeEngine>,
            mpsc::UnboundedSender<EngineItem>,
            ManyOut<Annotated<LLMEngineOutput>>,
        ) {
            let (engine, tx) = ProbeEngine::new(Marks::None);
            let adapter = EngineAdapter::new(engine.clone(), mode);
            let mut stream = adapter
                .generate(Context::new(make_request(vec![1])))
                .await
                .unwrap();
            tx.send(Ok(LLMEngineOutput::default())).unwrap();
            stream.next().await.unwrap();
            assert_eq!(engine.now(), Some((false, true, None)));
            (engine, tx, stream)
        }

        #[tokio::test]
        async fn a_token_less_terminal_ends_first_output() {
            let _force = ForceStages::new();
            // A prefill terminal carries its handoff, not tokens.
            let (engine, tx, mut stream) = started(DisaggregationMode::Prefill).await;
            tx.send(Ok(LLMEngineOutput::length())).unwrap();
            assert!(stream.next().await.unwrap().data.is_some());
            // Closed before the consumer polls again, not when the stream is dropped.
            assert_eq!(engine.now(), Some((false, false, None)));
        }

        #[tokio::test]
        async fn an_error_ends_first_output_before_it_is_yielded() {
            let _force = ForceStages::new();
            let (engine, tx, mut stream) = started(DisaggregationMode::Decode).await;
            tx.send(Err(DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                .message("probe stream error")
                .build()))
                .unwrap();
            assert!(stream.next().await.unwrap().is_error());
            assert_eq!(engine.now(), Some((false, false, None)));
        }

        #[tokio::test]
        async fn setup_error_closes_prepare() {
            let _force = ForceStages::new();
            let (engine, _tx) = ProbeEngine::new(Marks::SetupError);
            let adapter = EngineAdapter::new(engine.clone(), DisaggregationMode::Aggregated);
            assert!(
                adapter
                    .generate(Context::new(make_request(vec![1])))
                    .await
                    .is_err()
            );
            assert_eq!(*engine.on_entry.lock(), Some((true, false, None)));
            assert_eq!(engine.now(), Some((false, false, None)));
        }

        #[tokio::test]
        async fn dropping_the_stream_closes_first_output() {
            let _force = ForceStages::new();
            let (engine, _tx) = ProbeEngine::new(Marks::None);
            let adapter = EngineAdapter::new(engine.clone(), DisaggregationMode::Decode);
            let stream = adapter
                .generate(Context::new(make_request(vec![1])))
                .await
                .unwrap();
            assert_eq!(engine.now(), Some((false, true, None)));
            drop(stream);
            // The probe still holds a clone; the adapter's owner closed the ranges.
            assert_eq!(engine.now(), Some((false, false, None)));
        }
    }
}
