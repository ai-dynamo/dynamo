// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

use crate::engine::AsyncEngineContext;
use crate::error::DynamoError;
use crate::metrics::prometheus_names::work_handler;
use crate::metrics::work_handler_perf::{
    WORK_HANDLER_NETWORK_TRANSIT_SECONDS, WORK_HANDLER_TIME_TO_FIRST_RESPONSE_SECONDS,
};
use crate::pipeline::network::egress::route_span::error_type_name;
use crate::pipeline::network::{StreamPrologueError, velo_response};
use crate::pipeline::{ManyIn, RequestStream};
use crate::telemetry::{LifecycleStage, LifecycleTrace};
use crate::{dynamo_nvtx_keyed_range, dynamo_nvtx_request_mark, dynamo_nvtx_request_range};
use futures::StreamExt;
use prometheus::{Histogram, IntCounter, IntCounterVec, IntGauge};
use serde::Deserialize;
use std::sync::Arc;
use std::time::Instant;
use tracing::Instrument;
use velo::streaming::ByteItemBuilder;

/// Metrics configuration for profiling work handlers
#[derive(Clone, Debug)]
pub struct WorkHandlerMetrics {
    pub request_counter: IntCounter,
    pub request_duration: Histogram,
    pub inflight_requests: IntGauge,
    pub request_bytes: IntCounter,
    pub response_bytes: IntCounter,
    pub error_counter: IntCounterVec,
    pub cancellation_total: IntCounter,
}

impl WorkHandlerMetrics {
    pub fn new(
        request_counter: IntCounter,
        request_duration: Histogram,
        inflight_requests: IntGauge,
        request_bytes: IntCounter,
        response_bytes: IntCounter,
        error_counter: IntCounterVec,
        cancellation_total: IntCounter,
    ) -> Self {
        Self {
            request_counter,
            request_duration,
            inflight_requests,
            request_bytes,
            response_bytes,
            error_counter,
            cancellation_total,
        }
    }

    /// Create WorkHandlerMetrics from an endpoint using its built-in labeling
    pub fn from_endpoint(
        endpoint: &crate::component::Endpoint,
        metrics_labels: Option<&[(&str, &str)]>,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let metrics_labels = metrics_labels.unwrap_or(&[]);
        let metrics = endpoint.metrics();
        let request_counter = metrics.create_intcounter(
            work_handler::REQUESTS_TOTAL,
            "Total number of requests processed by work handler",
            metrics_labels,
        )?;

        // Custom buckets for inference workloads: retain sub-second resolution for
        // fast operations, extend well beyond the default 10s ceiling to capture
        // long-running generation requests that can last minutes.
        let request_duration_buckets = vec![
            0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0,
            300.0, 600.0,
        ];
        let request_duration = metrics.create_histogram(
            work_handler::REQUEST_DURATION_SECONDS,
            "Time spent processing requests by work handler",
            metrics_labels,
            Some(request_duration_buckets),
        )?;

        let inflight_requests = metrics.create_intgauge(
            work_handler::INFLIGHT_REQUESTS,
            "Number of requests currently being processed by work handler",
            metrics_labels,
        )?;

        let request_bytes = metrics.create_intcounter(
            work_handler::REQUEST_BYTES_TOTAL,
            "Total number of bytes received in requests by work handler",
            metrics_labels,
        )?;

        let response_bytes = metrics.create_intcounter(
            work_handler::RESPONSE_BYTES_TOTAL,
            "Total number of bytes sent in responses by work handler",
            metrics_labels,
        )?;

        let error_counter = metrics.create_intcountervec(
            work_handler::ERRORS_TOTAL,
            "Total number of errors in work handler processing",
            &[work_handler::ERROR_TYPE_LABEL],
            metrics_labels,
        )?;

        let cancellation_total = metrics.create_intcounter(
            work_handler::CANCELLATION_TOTAL,
            "Total number of requests cancelled by work handler",
            metrics_labels,
        )?;

        Ok(Self::new(
            request_counter,
            request_duration,
            inflight_requests,
            request_bytes,
            response_bytes,
            error_counter,
            cancellation_total,
        ))
    }
}

// RAII guard to ensure inflight gauge is decremented, request duration is observed,
// and lifecycle logs are emitted on all code paths.
struct RequestMetricsGuard {
    inflight_requests: prometheus::IntGauge,
    request_duration: prometheus::Histogram,
    start_time: Instant,
    request_id: Option<String>,
}

impl Drop for RequestMetricsGuard {
    fn drop(&mut self) {
        self.inflight_requests.dec();
        self.request_duration
            .observe(self.start_time.elapsed().as_secs_f64());
        if let Some(request_id) = &self.request_id {
            tracing::info!(request_id = %request_id, "request completed");
        }
    }
}

trait ResponsePublisher {
    async fn send(&self, payload: Bytes) -> anyhow::Result<()>;

    /// An empty item to encode the next frame into, when this publisher sends
    /// one as it is ([`Self::send_item`]) rather than copying the bytes given
    /// to [`Self::send`] into a frame of its own.
    fn new_item(&self) -> Option<ByteItemBuilder> {
        None
    }
    async fn send_item(&self, _item: ByteItemBuilder) -> anyhow::Result<()> {
        anyhow::bail!("this response transport does not take prebuilt items")
    }

    async fn send_prologue(&mut self, error: Option<String>) -> anyhow::Result<()>;

    /// Send a failure prologue keeping the worker's [`crate::error::ErrorType`]
    /// where the transport can carry it.
    ///
    /// The default drops the type and sends the text alone. TCP and QUIC
    /// override this so a typed refusal survives the response plane.
    async fn send_prologue_typed(
        &mut self,
        error: Option<StreamPrologueError>,
    ) -> anyhow::Result<()> {
        self.send_prologue(error.map(|error| error.message)).await
    }
    async fn finish(&mut self) -> anyhow::Result<()>;
    async fn abort(&mut self) -> anyhow::Result<()>;

    fn reset_on_stop(&self) -> bool {
        false
    }

    fn strict_prologue(&self) -> bool {
        false
    }
}

/// One encoded response frame, in the form its publisher sends.
enum ResponsePayload {
    Bytes(Bytes),
    Item(ByteItemBuilder),
}

impl ResponsePayload {
    fn len(&self) -> usize {
        match self {
            Self::Bytes(bytes) => bytes.len(),
            Self::Item(item) => item.payload().len(),
        }
    }

    async fn publish(self, publisher: &impl ResponsePublisher) -> anyhow::Result<()> {
        match self {
            Self::Bytes(bytes) => publisher.send(bytes).await,
            Self::Item(item) => publisher.send_item(item).await,
        }
    }
}

impl ResponsePublisher for velo_response::VeloResponseSender {
    async fn send(&self, payload: Bytes) -> anyhow::Result<()> {
        velo_response::VeloResponseSender::send(self, payload).await
    }
    fn new_item(&self) -> Option<ByteItemBuilder> {
        Some(velo_response::VeloResponseSender::new_item(self))
    }
    async fn send_item(&self, item: ByteItemBuilder) -> anyhow::Result<()> {
        velo_response::VeloResponseSender::send_item(self, item).await
    }
    async fn send_prologue(&mut self, error: Option<String>) -> anyhow::Result<()> {
        velo_response::VeloResponseSender::send_prologue(
            self,
            error.map(StreamPrologueError::from_message),
        )
        .await
    }
    async fn send_prologue_typed(
        &mut self,
        error: Option<StreamPrologueError>,
    ) -> anyhow::Result<()> {
        velo_response::VeloResponseSender::send_prologue(self, error).await
    }
    async fn finish(&mut self) -> anyhow::Result<()> {
        velo_response::VeloResponseSender::finish(self).await
    }
    async fn abort(&mut self) -> anyhow::Result<()> {
        velo_response::VeloResponseSender::abort(self).await
    }
    // `reset_on_stop` stays false on purpose. `stop_generating` does not
    // invalidate results already in the stream, so after a graceful Stop the
    // frontend still gets what the engine yields, final chunk included. TCP
    // and QUIC instead end the stream at the worker.
    fn strict_prologue(&self) -> bool {
        true
    }
}

impl ResponsePublisher for quic_response::QuicResponseSender {
    async fn send(&self, payload: Bytes) -> anyhow::Result<()> {
        quic_response::QuicResponseSender::send(self, payload).await
    }

    async fn send_prologue(&mut self, error: Option<String>) -> anyhow::Result<()> {
        quic_response::QuicResponseSender::send_prologue(self, error)
            .await
            .map_err(anyhow::Error::msg)
    }

    async fn send_prologue_typed(
        &mut self,
        error: Option<StreamPrologueError>,
    ) -> anyhow::Result<()> {
        quic_response::QuicResponseSender::send_prologue_typed(self, error)
            .await
            .map_err(anyhow::Error::msg)
    }

    async fn finish(&mut self) -> anyhow::Result<()> {
        quic_response::QuicResponseSender::finish(self).await
    }

    async fn abort(&mut self) -> anyhow::Result<()> {
        quic_response::QuicResponseSender::abort(self).await
    }

    fn reset_on_stop(&self) -> bool {
        true
    }

    fn strict_prologue(&self) -> bool {
        true
    }
}

impl ResponsePublisher for StreamSender {
    async fn send(&self, payload: Bytes) -> anyhow::Result<()> {
        StreamSender::send(self, payload).await
    }

    async fn send_prologue(&mut self, error: Option<String>) -> anyhow::Result<()> {
        StreamSender::send_prologue(self, error)
            .await
            .map_err(anyhow::Error::msg)
    }

    async fn send_prologue_typed(
        &mut self,
        error: Option<StreamPrologueError>,
    ) -> anyhow::Result<()> {
        StreamSender::send_prologue_typed(self, error)
            .await
            .map_err(anyhow::Error::msg)
    }

    async fn finish(&mut self) -> anyhow::Result<()> {
        Ok(())
    }

    async fn abort(&mut self) -> anyhow::Result<()> {
        Ok(())
    }
}

impl<Req, Resp, Adapter> Ingress<Req, Resp, Adapter>
where
    Req: PipelineIO + Sync,
    Resp: PipelineIO,
    Adapter: Send + Sync + 'static,
{
    /// Encode the complete-final frame for `publisher`: into an item it sends
    /// as it is, when it takes one, or else as bytes.
    ///
    /// [`Self::pump_response_stream`] encodes each response chunk inline the
    /// same way. A helper's future would first move each ~1 KB response into
    /// itself.
    async fn encode_final_frame<U>(
        &self,
        publisher: &impl ResponsePublisher,
        payload_codec: RequestPlanePayloadCodec,
    ) -> Result<EncodedResponseFrame<ResponsePayload>, PipelineError>
    where
        U: Data,
        Adapter: IngressResponseEncoder<U>,
    {
        if let Some(mut item) = publisher.new_item() {
            let frame = self
                .payload_adapter
                .encode_response_into(payload_codec, None::<U>, true, item.buffer())
                .await?;
            return Ok(frame.map(|()| ResponsePayload::Item(item)));
        }
        let frame = self
            .payload_adapter
            .encode_response(payload_codec, None::<U>, true)
            .await?;
        Ok(frame.map(ResponsePayload::Bytes))
    }

    /// Pump every chunk from the engine's response stream out to the
    /// upstream response transport, plus the terminal complete-final
    /// frame. Captures the per-frame metrics, the publish-failure error
    /// classification (client-side disconnect vs. real failure), and the
    /// health-check notifier policy (notify only on non-error chunks and
    /// at clean stream end, while the request is live).
    async fn pump_response_stream<U>(
        &self,
        mut stream: ManyOut<U>,
        publisher: &impl ResponsePublisher,
        payload_codec: RequestPlanePayloadCodec,
    ) where
        U: Data + std::fmt::Debug,
        Adapter: IngressResponseEncoder<U>,
    {
        let context = stream.context();
        let nvtx_key = crate::nvtx::request_key(context.id());

        // TODO: Detect end-of-stream using Server-Sent Events (SSE)
        let mut send_complete_final = true;
        let mut saw_error_response = false;
        let mut first_chunk_published = false;
        while let Some(resp) = stream.next().await {
            // Everything inside this range is Dynamo-side egress work for one
            // chunk. The gaps *between* consecutive `worker.egress.chunk` ranges
            // are the engine producing the next token — that split is the whole
            // point of the worker annotations. (Frontend-side receive/decode is
            // a separate, currently unannotated cost; do not attribute it here.)
            let _nvtx_chunk = dynamo_nvtx_keyed_range!("worker.egress.chunk", nvtx_key);
            tracing::trace!("Sending response: {:?}", resp);
            let nvtx_encode = dynamo_nvtx_keyed_range!("worker.egress.encode", nvtx_key);
            // Inline, not a helper: its future would first move each ~1 KB response into itself.
            let frame = match publisher.new_item() {
                Some(mut item) => self
                    .payload_adapter
                    .encode_response_into(payload_codec, Some(resp), false, item.buffer())
                    .await
                    .map(|frame| frame.map(|()| ResponsePayload::Item(item))),
                None => self
                    .payload_adapter
                    .encode_response(payload_codec, Some(resp), false)
                    .await
                    .map(|frame| frame.map(ResponsePayload::Bytes)),
            };
            let encoded = match frame {
                Ok(encoded) => encoded,
                Err(err) => {
                    tracing::error!(%err, "failed to encode request-plane response");
                    saw_error_response = true;
                    send_complete_final = false;
                    if let Some(m) = self.metrics() {
                        m.error_counter
                            .with_label_values(&[work_handler::error_types::SERIALIZATION])
                            .inc();
                    }
                    break;
                }
            };
            drop(nvtx_encode);
            let is_error = encoded.is_error;
            saw_error_response |= is_error;
            // Notify before the publish: engine progress counts even if the send fails.
            // Error chunks do not prove health, so they never reset the canary.
            // Neither do chunks of a stopped or killed request: the backend answers
            // the cancel with an abort frame even when its engine is stuck.
            if !is_error
                && let Some(notifier) = self.endpoint_health_check_notifier.get()
                && !context.is_stopped()
            {
                notifier.notify_one();
            }
            let payload = encoded.bytes;
            if let Some(m) = self.metrics() {
                m.response_bytes.inc_by(payload.len() as u64);
            }
            let nvtx_publish = dynamo_nvtx_keyed_range!("worker.egress.publish", nvtx_key);
            let publish_result = payload.publish(publisher).await;
            drop(nvtx_publish);
            if let Err(send_err) = publish_result {
                send_complete_final = false;
                if context.is_stopped() {
                    // Say there are 2 threads accessing `context`, the sequence can be either:
                    // 1. context.stop_generating (other) -> publisher.send failure (this)
                    //    -> context.is_stopped (this)
                    // 2. publisher.send failure (this) -> context.stop_generating (other)
                    //    -> context.is_stopped (this)
                    // Case 1 can happen when client closed the connection after receiving the
                    // complete response from frontend. Hence, send failure can be expected in this
                    // case.
                    tracing::warn!(
                        error = %send_err,
                        "Failed to publish response for stream {}",
                        context.id()
                    );
                } else {
                    // Otherwise, this is an error.
                    tracing::error!(
                        error = %send_err,
                        "Failed to publish response for stream {}",
                        context.id()
                    );
                    context.stop_generating();
                }
                // Account errors in all cases, including cancellation. Therefore this metric can be
                // inflated.
                if let Some(m) = self.metrics() {
                    m.error_counter
                        .with_label_values(&[work_handler::error_types::PUBLISH_RESPONSE])
                        .inc();
                }
                break;
            }
            if !first_chunk_published {
                first_chunk_published = true;
                dynamo_nvtx_request_mark!("worker.egress.first_chunk", context.id());
            }
            if encoded.stop_stream {
                // Dropping the engine stream after the terminal frame is sent
                // propagates cancellation to a producer that is still running.
                // Stopping the context here can close the response transport
                // before the queued error and clean terminal frames are read.
                break;
            }
        }
        // The TCP response writer exits without its clean sentinel when the
        // worker context is stopped. Preserve that behavior on QUIC: the
        // caller sends a logical reset instead of a clean terminal frame.
        if publisher.reset_on_stop() && context.is_stopped() && !context.is_killed() {
            send_complete_final = false;
        }
        if send_complete_final {
            let encoded = match self.encode_final_frame::<U>(publisher, payload_codec).await {
                Ok(encoded) => encoded,
                Err(err) => {
                    tracing::error!(%err, "failed to encode request-plane final response");
                    if let Some(m) = self.metrics() {
                        m.error_counter
                            .with_label_values(&[work_handler::error_types::PUBLISH_FINAL])
                            .inc();
                    }
                    return;
                }
            };
            let payload = encoded.bytes;
            if let Some(m) = self.metrics() {
                m.response_bytes.inc_by(payload.len() as u64);
            }
            if payload.publish(publisher).await.is_err() {
                // `is_stopped()` is `state != Live`, so it is also true after
                // `kill()` — which the response-stream reader does on a TCP read
                // error. Excluding killed narrows this to `state == Stopped` so
                // real connection failures stay counted. `&&` reads `is_killed()`
                // last, so a Stopped -> Killed upgrade between the two reads
                // falls to the error path.
                //
                // Reachable only with a peer-sent `Stop`: the local
                // `stop_generating()` above clears `send_complete_final` and
                // breaks first. That invariant is load-bearing.
                if context.is_stopped() && !context.is_killed() {
                    // The peer asked us to stop, so a failed marker write is
                    // attributable to that teardown, not to a fault here. Unlike
                    // the per-frame branch, this also skips the counter.
                    tracing::debug!(
                        "Failed to publish complete final for stream {}; client already torn down",
                        context.id()
                    );
                } else {
                    // Still attached, or killed (hard cancel, protocol violation,
                    // connection error): the client sees a stream with no
                    // end-of-stream marker, so this stays a counted error.
                    tracing::error!(
                        "Failed to publish complete final for stream {}",
                        context.id()
                    );
                    if let Some(m) = self.metrics() {
                        m.error_counter
                            .with_label_values(&[work_handler::error_types::PUBLISH_FINAL])
                            .inc();
                    }
                }
            }
            // Only notify on clean completion of a live request with no error responses.
            if !saw_error_response
                && let Some(notifier) = self.endpoint_health_check_notifier.get()
                && !context.is_stopped()
            {
                notifier.notify_one();
            }
        }
    }

    /// Decode the wire envelope into its [`RequestControlMessage`] and the
    /// optional data payload, shared by every [`IngressDispatch`] shape:
    ///   - `HeaderAndData` → `(control, Some(data))` — the unary wire shape,
    ///     where the request body travels in the data half.
    ///   - `HeaderOnly` → `(control, None)` — the bidirectional wire shape,
    ///     where request frames flow on the request-stream socket instead.
    ///
    /// The caller decides whether its path expects the data payload. The
    /// deserialization and invalid-message error counters are incremented
    /// here so every shape reports them consistently.
    fn decode_control_message(
        &self,
        payload: Bytes,
    ) -> Result<(RequestControlMessage, Option<Bytes>), PipelineError> {
        let msg = TwoPartCodec::default()
            .decode_message(payload)?
            .into_message_type();

        let (header, data) = match msg {
            TwoPartMessageType::HeaderAndData(header, data) => (header, Some(data)),
            TwoPartMessageType::HeaderOnly(header) => (header, None),
            _ => {
                if let Some(m) = self.metrics() {
                    m.error_counter
                        .with_label_values(&[work_handler::error_types::INVALID_MESSAGE])
                        .inc();
                }
                return Err(PipelineError::Generic(String::from(
                    "Unexpected message from work queue; expected a header-only or header-and-data TwoPartMessage",
                )));
            }
        };

        let control_msg: RequestControlMessage =
            serde_json::from_slice(&header).map_err(|err| {
                if let Some(m) = self.metrics() {
                    m.error_counter
                        .with_label_values(&[work_handler::error_types::DESERIALIZATION])
                        .inc();
                }
                let json_str = String::from_utf8_lossy(&header);
                PipelineError::DeserializationError(format!(
                    "Failed deserializing to RequestControlMessage. err={err}, json_str={json_str}, header_len={}",
                    header.len(),
                ))
            })?;

        Ok((control_msg, data))
    }
}
/// The output of [`IngressDispatch::parse_and_build_request`]: the typed
/// request the engine consumes, plus the bits of the on-wire control
/// message the shared handler needs after parsing (the response-stream
/// connection info and the frontend send timestamp).
struct ParsedRequest<Req> {
    request: Req,
    response_connection_info: ConnectionInfo,
    frontend_send_ts_ns: Option<u64>,
    payload_codec: RequestPlanePayloadCodec,
}

/// Per-shape strategy for turning a raw payload into a typed engine
/// request. Captures the wire-shape divergence between the unary
/// (`HeaderAndData`) and bidirectional (`HeaderOnly` + dial-in for the
/// request stream) paths; everything else — metrics-guard, response stream
/// open, `segment.generate`, prologue, pump — lives in
/// [`Ingress::handle_payload_shared`] below.
#[async_trait]
trait IngressDispatch<T> {
    type Request: PipelineIO;

    async fn parse_and_build_request(
        &self,
        control_msg: RequestControlMessage,
        data: Option<Bytes>,
    ) -> Result<ParsedRequest<Self::Request>, PipelineError>;
}

#[async_trait]
impl<T, U, Adapter> IngressDispatch<T> for Ingress<SingleIn<T>, ManyOut<U>, Adapter>
where
    T: Data + for<'de> Deserialize<'de> + std::fmt::Debug,
    U: Data + std::fmt::Debug,
    Adapter: IngressRequestDecoder<T> + Send + Sync + 'static,
{
    type Request = SingleIn<T>;

    async fn parse_and_build_request(
        &self,
        control_msg: RequestControlMessage,
        data: Option<Bytes>,
    ) -> Result<ParsedRequest<SingleIn<T>>, PipelineError> {
        // The unary path carries the request body in the data half; a
        // header-only envelope means the sender used the bidirectional shape.
        let data = data.ok_or_else(|| {
            if let Some(m) = self.metrics() {
                m.error_counter
                    .with_label_values(&[work_handler::error_types::INVALID_MESSAGE])
                    .inc();
            }
            PipelineError::Generic(String::from(
                "unary engine received a header-only envelope; expected a request payload",
            ))
        })?;
        let payload_codec = control_msg.payload_codec;
        let request_t: T = self
            .payload_adapter
            .decode_request(payload_codec, data)
            .await
            .inspect_err(|_| {
                if let Some(m) = self.metrics() {
                    m.error_counter
                        .with_label_values(&[work_handler::error_types::DESERIALIZATION])
                        .inc();
                }
            })?;

        tracing::trace!(
            request_id = %control_msg.id,
            metadata_entries = control_msg.metadata.len(),
            "received control message"
        );
        tracing::trace!("received request: {:?}", request_t);

        let request: context::Context<T> =
            Context::with_id_and_metadata(request_t, control_msg.id, control_msg.metadata);

        Ok(ParsedRequest {
            request,
            response_connection_info: control_msg.connection_info,
            frontend_send_ts_ns: control_msg.frontend_send_ts_ns,
            payload_codec,
        })
    }
}

#[async_trait]
impl<T, U, Adapter> IngressDispatch<T> for Ingress<ManyIn<T>, ManyOut<U>, Adapter>
where
    T: Data + for<'de> Deserialize<'de> + std::fmt::Debug,
    U: Data + std::fmt::Debug,
    Adapter: IngressRequestDecoder<T> + Send + Sync + 'static,
{
    type Request = ManyIn<T>;

    async fn parse_and_build_request(
        &self,
        control_msg: RequestControlMessage,
        data: Option<Bytes>,
    ) -> Result<ParsedRequest<ManyIn<T>>, PipelineError> {
        // Bidirectional envelopes are header-only — all request frames
        // (including the first) flow on the request-stream socket once it's
        // dialed in. A data payload means the sender used the unary wire
        // shape; reject it.
        if data.is_some() {
            if let Some(m) = self.metrics() {
                m.error_counter
                    .with_label_values(&[work_handler::error_types::INVALID_MESSAGE])
                    .inc();
            }
            return Err(PipelineError::Generic(String::from(
                "bidirectional engine received a non-header-only envelope",
            )));
        }

        if !matches!(control_msg.request_type, RequestType::ManyIn) {
            if let Some(m) = self.metrics() {
                m.error_counter
                    .with_label_values(&[work_handler::error_types::INVALID_MESSAGE])
                    .inc();
            }
            return Err(PipelineError::Generic(String::from(
                "bidirectional engine received a non-ManyIn request envelope",
            )));
        }

        let req_stream_conn_info = control_msg
            .request_stream_connection_info
            .clone()
            .ok_or_else(|| {
                PipelineError::Generic(String::from(
                    "bidirectional control message missing request_stream_connection_info",
                ))
            })?;

        let request_context: context::Context<()> = context::Context::with_id_and_metadata(
            (),
            control_msg.id.clone(),
            control_msg.metadata.clone(),
        );
        let payload_codec = control_msg.payload_codec;
        let context_arc: Arc<dyn AsyncEngineContext> = request_context.context();

        // Open the request stream (upstream → worker) up front. The shared
        // handler opens the response stream uniformly after we return. If
        // response-stream open subsequently fails, the forwarder task
        // spawned below exits cleanly when `frame_tx.send` observes the
        // dropped `frame_rx`.
        let request_stream_recv = tcp::client::TcpClient::create_request_stream(
            context_arc.clone(),
            req_stream_conn_info,
            None,
        )
        .await
        .map_err(|e| {
            if let Some(m) = self.metrics() {
                m.error_counter
                    .with_label_values(&[work_handler::error_types::RESPONSE_STREAM])
                    .inc();
            }
            PipelineError::Generic(format!("Failed to create request stream: {e}"))
        })?;

        // Forwarder: deserialize raw bytes off the request socket into `T`
        // and feed the engine's `ManyIn<T>` input. Every request frame
        // (including the first) flows over this socket — the envelope is
        // header-only.
        let (frame_tx, frame_rx) = tokio::sync::mpsc::channel::<T>(8);
        let forwarder_ctx = context_arc.clone();
        let payload_adapter = self.payload_adapter.clone();
        tokio::spawn(async move {
            let mut rx = request_stream_recv.rx;
            while let Some(bytes) = rx.recv().await {
                // Stop forwarding on either kill or soft-stop, matching the
                // send-side `spawn_request_stream_forwarder`. Without the
                // `stopped()` check, a `stop_generating()` would leave this
                // task pumping frames into a channel the engine has abandoned.
                if forwarder_ctx.is_killed() || forwarder_ctx.is_stopped() {
                    break;
                }
                match payload_adapter.decode_request(payload_codec, bytes).await {
                    Ok(item) => {
                        if frame_tx.send(item).await.is_err() {
                            tracing::debug!(
                                "engine consumer dropped; bidirectional input forwarder exiting"
                            );
                            break;
                        }
                    }
                    Err(e) => {
                        tracing::error!(
                            error = %e,
                            codec = payload_codec.name(),
                            "failed to deserialize bidirectional request frame; killing context"
                        );
                        forwarder_ctx.kill();
                        break;
                    }
                }
            }
        });

        let input_stream: crate::engine::DataStream<T> =
            Box::pin(tokio_stream::wrappers::ReceiverStream::new(frame_rx));
        let request: ManyIn<T> = request_context.map(|_| RequestStream::new(input_stream));

        Ok(ParsedRequest {
            request,
            response_connection_info: control_msg.connection_info,
            frontend_send_ts_ns: control_msg.frontend_send_ts_ns,
            payload_codec,
        })
    }
}

impl<Req, U, Adapter> Ingress<Req, ManyOut<U>, Adapter>
where
    Req: PipelineIO + Sync,
    U: Data + std::fmt::Debug,
    Adapter: IngressResponseEncoder<U> + Send + Sync + 'static,
{
    async fn generate_and_publish<P>(
        &self,
        request: Req,
        payload_codec: RequestPlanePayloadCodec,
        start_time: Instant,
        plane: ResponsePlaneMode,
        lifecycle: &LifecycleTrace,
        mut publisher: P,
    ) -> Result<(), PipelineError>
    where
        Req: crate::pipeline::RequestInput,
        Self: IngressDispatch<Req::Item, Request = Req>,
        P: ResponsePublisher,
    {
        let request_context = request.context();
        tracing::trace!("calling generate");
        let worker_operation = lifecycle.start_worker_operation();
        // Dispatch into the engine. For a Python worker this covers the pyo3
        // bridge crossing that builds the response generator, not token
        // generation itself.
        let nvtx_generate =
            dynamo_nvtx_request_range!("worker.ingress.generate", request_context.id());
        let stream = async {
            let engine = self
                .engine
                .get()
                .ok_or_else(|| anyhow::anyhow!("Ingress has no engine"))?;
            // Enter only for the claim, so stream tasks cannot retain dispatch.
            let request_dispatch = lifecycle.start(LifecycleStage::RequestDispatch);
            // Held until the engine returns its stream, so the engine never
            // sees a second call with this id at once.
            let _claim =
                request_dispatch.in_scope(|| self.in_flight_ids.claim(request_context.id()))?;
            let stream = engine.generate(request).await;
            drop(request_dispatch);
            stream
        }
        .instrument(worker_operation.clone())
        .await
        .map_err(|error| {
            if let Some(metrics) = self.metrics() {
                metrics
                    .error_counter
                    .with_label_values(&[work_handler::error_types::GENERATE])
                    .inc();
            }
            PipelineError::GenerateError(error)
        });
        drop(nvtx_generate);

        let stream = match stream {
            Ok(stream) => {
                tracing::trace!("Successfully generated response stream; sending prologue");
                let result = publisher.send_prologue(None).await;
                // Marked only on a successful send: the prologue is what tells the
                // frontend the stream is live, so a marker on the failure path would
                // put an acknowledgement on the timeline that the frontend never got.
                let prologue_sent = result.is_ok();
                if publisher.strict_prologue() {
                    result.map_err(|error| {
                        if let Some(metrics) = self.metrics() {
                            metrics
                                .error_counter
                                .with_label_values(&[work_handler::error_types::RESPONSE_STREAM])
                                .inc();
                        }
                        PipelineError::Generic(format!(
                            "Failed to open {} response stream: {error}",
                            plane.name()
                        ))
                    })?;
                }
                if prologue_sent {
                    dynamo_nvtx_request_mark!("worker.ingress.prologue_sent", request_context.id());
                }
                WORK_HANDLER_TIME_TO_FIRST_RESPONSE_SECONDS
                    .observe(start_time.elapsed().as_secs_f64());
                stream
            }
            Err(error) => {
                let error_string = error.to_string();
                let typed_error = typed_error_from_pipeline_error(&error);
                let error_type = typed_error.error_type();
                let error_type_name = error_type_name(error_type);

                #[cfg(debug_assertions)]
                let detail = format!("{error:?}");
                #[cfg(not(debug_assertions))]
                let detail = &error_string;

                // Admission rejections and cancellations are expected per-request
                // outcomes; keep ERROR for worker faults.
                match dynamo_metrics::request::error_log_level(typed_error.class()) {
                    tracing::Level::DEBUG => tracing::debug!(
                        class = %typed_error.class(),
                        reason = %typed_error.reason(),
                        failure_scope = "attempt",
                        error_type = error_type_name,
                        error = %detail,
                        "Failed to generate response stream"
                    ),
                    tracing::Level::WARN => tracing::warn!(
                        class = %typed_error.class(),
                        reason = %typed_error.reason(),
                        failure_scope = "attempt",
                        error_type = error_type_name,
                        error = %detail,
                        "Failed to generate response stream"
                    ),
                    _ => tracing::error!(
                        class = %typed_error.class(),
                        reason = %typed_error.reason(),
                        failure_scope = "attempt",
                        error_type = error_type_name,
                        error = %detail,
                        "Failed to generate response stream"
                    ),
                }

                if publisher.reset_on_stop()
                    && request_context.is_stopped()
                    && !request_context.is_killed()
                {
                    let _ = publisher.abort().await;
                } else {
                    // Send the worker's error type with the display text, so a
                    // frontend can tell a request the backend cannot serve from
                    // a transport failure.
                    let prologue_error = StreamPrologueError::new(error_string, typed_error);
                    let _ = publisher.send_prologue_typed(Some(prologue_error)).await;
                }
                return Err(error);
            }
        };

        async {
            self.pump_response_stream(stream, &publisher, payload_codec)
                .instrument(lifecycle.start_worker_response_streaming())
                .await
        }
        .instrument(worker_operation)
        .await;
        let finish = if publisher.reset_on_stop()
            && request_context.is_stopped()
            && !request_context.is_killed()
        {
            publisher.abort().await
        } else {
            publisher.finish().await
        };
        finish.map_err(|error| {
            PipelineError::Generic(format!(
                "Failed to finish {} response stream: {error}",
                plane.name()
            ))
        })
    }

    /// Shared body of `PushWorkHandler::handle_payload` for every
    /// `Ingress<Req, ManyOut<U>>` shape that has an [`IngressDispatch`]
    /// impl. Sets up the inflight metrics guard, calls
    /// `parse_and_build_request` for the wire-shape-specific request
    /// building, opens the response stream uniformly, dispatches via
    /// the engine, sends the prologue, and pumps the response through
    /// [`Self::pump_response_stream`].
    async fn handle_payload_shared(
        &self,
        payload: Bytes,
        request_id: Option<String>,
    ) -> Result<(), PipelineError>
    where
        Req: crate::pipeline::RequestInput,
        Self: IngressDispatch<Req::Item, Request = Req>,
    {
        // Outer band for one request's entire time inside the worker, from wire
        // arrival to terminal frame. Held across awaits, hence a start/end range.
        // Keyed from the transport's `request-id` header, which is known before the body
        // is parsed; without one these ranges carry no key.
        let nvtx_key = request_id.as_deref().and_then(crate::nvtx::request_key);
        let _nvtx_request = dynamo_nvtx_keyed_range!("worker.ingress.request", nvtx_key);

        let t2_wallclock_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64;
        let start_time = std::time::Instant::now();
        // Increment inflight and ensure it's decremented on all exits via RAII guard
        let mut inflight_guard = self.metrics().map(|m| {
            m.request_counter.inc();
            m.inflight_requests.inc();
            m.request_bytes.inc_by(payload.len() as u64);
            if let Some(rid) = &request_id {
                tracing::info!(request_id = %rid, "request received");
            }
            RequestMetricsGuard {
                inflight_requests: m.inflight_requests.clone(),
                request_duration: m.request_duration.clone(),
                start_time,
                request_id: request_id.clone(),
            }
        });

        let (control_msg, data) = self.decode_control_message(payload)?;
        let lifecycle = match self.registered_lifecycle_role() {
            Some(role)
                if control_msg
                    .metadata
                    .get(crate::telemetry::LIFECYCLE_ROOT_METADATA_KEY)
                    .is_some_and(|version| version == "v1") =>
            {
                LifecycleTrace::from_request_id_with_role(control_msg.id.clone(), role)
            }
            _ => LifecycleTrace::new(false),
        };

        // Admission begins after the envelope selects capture, before payload
        // decoding and response setup. Hold without entering it: response
        // readers capture the current span and live until the request ends.
        // They must inherit handle_payload, not prolong worker.admission.
        let worker_admission = lifecycle.start(LifecycleStage::WorkerAdmission);
        let nvtx_parse = dynamo_nvtx_keyed_range!("worker.ingress.parse_request", nvtx_key);
        let ParsedRequest {
            request,
            response_connection_info,
            frontend_send_ts_ns,
            payload_codec,
        } = self.parse_and_build_request(control_msg, data).await?;
        drop(nvtx_parse);

        // Compute network transit time (T2 - T1) using cross-process wall-clock timestamps
        if let Some(t1_ns) = frontend_send_ts_ns {
            let transit_ns = t2_wallclock_ns.saturating_sub(t1_ns);
            WORK_HANDLER_NETWORK_TRANSIT_SECONDS.observe(transit_ns as f64 / 1_000_000_000.0);
        }

        let advertised_mode =
            ResponsePlaneMode::from_transport_name(&response_connection_info.transport)
                .map_err(|error| PipelineError::Generic(error.to_string()))?;
        let configured_mode = match self.response_plane.get() {
            Some(mode) => *mode,
            None => ResponsePlaneMode::configured()
                .map_err(|error| PipelineError::Generic(error.to_string()))?,
        };
        // Answer on the frontend's plane, so a frontend and a worker with
        // different defaults still interoperate, as during a rolling upgrade.
        if configured_mode != advertised_mode {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    "response plane mismatch: frontend requested {}, worker configured {}; \
                     answering on {}",
                    advertised_mode.name(),
                    configured_mode.name(),
                    advertised_mode.name()
                );
            });
        }
        let cancellation_counter = self
            .metrics()
            .map(|metrics| metrics.cancellation_total.clone());

        match advertised_mode {
            ResponsePlaneMode::Tcp => {
                tracing::trace!("creating tcp response stream");
                let nvtx_open =
                    dynamo_nvtx_keyed_range!("worker.ingress.open_response_stream", nvtx_key);
                // The writer can outlive the publisher or fail before ingress returns.
                // Keep the same metric guard alive until both are done.
                let writer_guard = if self.track_response_completion.get() == Some(&true) {
                    inflight_guard.take().map(Arc::new)
                } else {
                    None
                };
                let publisher = tcp::client::TcpClient::create_response_stream_with_guard(
                    request.context(),
                    response_connection_info,
                    cancellation_counter,
                    writer_guard
                        .clone()
                        .map(|guard| guard as Arc<dyn Send + Sync>),
                )
                .await
                .map_err(|error| {
                    if let Some(metrics) = self.metrics() {
                        metrics
                            .error_counter
                            .with_label_values(&[work_handler::error_types::RESPONSE_STREAM])
                            .inc();
                    }
                    PipelineError::Generic(format!("Failed to create response stream: {error}"))
                })?;
                drop(nvtx_open);
                drop(worker_admission);
                self.generate_and_publish(
                    request,
                    payload_codec,
                    start_time,
                    advertised_mode,
                    &lifecycle,
                    publisher,
                )
                .await?;
            }
            ResponsePlaneMode::Velo => {
                let context = request.context();
                let publisher = async {
                    let service = self.velo_response_service().await?;
                    service
                        .sender(
                            context.clone(),
                            response_connection_info,
                            cancellation_counter,
                        )
                        .await
                }
                .await
                .map_err(|error| {
                    if let Some(metrics) = self.metrics() {
                        metrics
                            .error_counter
                            .with_label_values(&[work_handler::error_types::RESPONSE_STREAM])
                            .inc();
                    }
                    PipelineError::Generic(format!(
                        "Failed to create Velo response stream: {error}"
                    ))
                })?;
                drop(worker_admission);
                tokio::select! {
                    biased;
                    _ = context.killed() => return Ok(()),
                    result = self.generate_and_publish(request, payload_codec, start_time, advertised_mode, &lifecycle, publisher) => result?,
                }
            }
            ResponsePlaneMode::Quic => {
                tracing::trace!("creating QUIC response sender");
                let nvtx_open =
                    dynamo_nvtx_keyed_range!("worker.ingress.open_response_stream", nvtx_key);
                let response_pool = self.quic_response_client_pool()?;
                let publisher = response_pool
                    .sender_with_cancellation_metric(
                        request.context(),
                        response_connection_info,
                        cancellation_counter,
                    )
                    .await
                    .map_err(|error| {
                        if let Some(metrics) = self.metrics() {
                            metrics
                                .error_counter
                                .with_label_values(&[work_handler::error_types::RESPONSE_STREAM])
                                .inc();
                        }
                        PipelineError::Generic(format!(
                            "Failed to create QUIC response stream: {error}"
                        ))
                    })?;
                drop(nvtx_open);
                drop(worker_admission);
                self.generate_and_publish(
                    request,
                    payload_codec,
                    start_time,
                    advertised_mode,
                    &lifecycle,
                    publisher,
                )
                .await?;
            }
        }

        // Ensure the metrics guard is not dropped until the end of the function.
        // Drop fires "request completed" log via RAII.
        drop(inflight_guard);

        Ok(())
    }
}

#[async_trait]
impl<Req, U, Adapter> PushWorkHandler for Ingress<Req, ManyOut<U>, Adapter>
where
    Req: PipelineIO + Sync + crate::pipeline::RequestInput,
    U: Data + std::fmt::Debug,
    Adapter: IngressPayloadAdapter<Req::Item, U> + Send + Sync + 'static,
    Self: IngressDispatch<Req::Item, Request = Req>,
{
    fn bind_endpoint(&self, endpoint: &crate::component::Endpoint) {
        self.bind_endpoint_config(endpoint);
    }

    fn add_metrics(
        &self,
        endpoint: &crate::component::Endpoint,
        metrics_labels: Option<&[(&str, &str)]>,
    ) -> Result<()> {
        // Call the inherent `Ingress::add_metrics`, not this trait method.
        Ingress::add_metrics(self, endpoint, metrics_labels)
    }

    fn set_endpoint_health_check_notifier(&self, notifier: Arc<tokio::sync::Notify>) -> Result<()> {
        self.endpoint_health_check_notifier
            .set(notifier)
            .map_err(|_| anyhow::anyhow!("Endpoint health check notifier already set"))?;
        Ok(())
    }

    async fn handle_payload(
        &self,
        payload: Bytes,
        request_id: Option<String>,
    ) -> Result<(), PipelineError> {
        self.handle_payload_shared(payload, request_id).await
    }
}

/// Recover the worker's typed error from a pipeline failure, for the prologue.
///
/// `GenerateError` must unwrap its `anyhow::Error` payload first. `anyhow::Error`
/// does not implement `std::error::Error`, so that variant exposes no `source()`
/// and converting the enclosing `PipelineError` yields a bare
/// `ErrorType::Unknown`, losing the worker error type. Any other variant carries
/// no worker error and converts to `ErrorType::Unknown`.
///
/// A [`PipelineError::DuplicateRequestId`] refusal is typed
/// [`crate::error::ErrorType::Conflict`]: the worker is healthy and still serving
/// the earlier request with that id, so fault detection must not quarantine it.
pub(crate) fn typed_error_from_pipeline_error(e: &PipelineError) -> DynamoError {
    let source: &(dyn std::error::Error + 'static) = match e {
        PipelineError::GenerateError(inner) => inner.as_ref(),
        other => other,
    };
    let is_duplicate_id = std::iter::successors(Some(source), |e| e.source()).any(|e| {
        matches!(
            e.downcast_ref::<PipelineError>(),
            Some(PipelineError::DuplicateRequestId(_))
        )
    });
    if is_duplicate_id {
        return DynamoError::builder()
            .error_type(crate::error::ErrorType::Conflict)
            .message(source.to_string())
            .build();
    }
    DynamoError::from(source)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::network::{Ingress, RequestPlanePayloadCodec, StreamSender};
    use crate::pipeline::{Context, ManyOut, ResponseStream, SingleIn};
    use crate::protocols::annotated::Annotated;
    use futures::{FutureExt, Stream, stream};
    use prometheus::{Histogram, HistogramOpts, IntCounter, IntCounterVec, IntGauge, Opts};
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::error::{BackendError, ErrorType};

    type TestRequest = serde_json::Value;
    type TestResponse = Annotated<serde_json::Value>;
    type TestIngress = Ingress<SingleIn<TestRequest>, ManyOut<TestResponse>>;

    /// The positive half of the recovery hop: a worker's typed refusal, boxed
    /// into the `anyhow::Error` payload of `PipelineError::GenerateError`,
    /// comes back out with its type intact.
    #[test]
    fn generate_error_payload_keeps_the_workers_error_type() {
        let e = PipelineError::GenerateError(anyhow::Error::new(
            DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                .message("multimodal input is not supported by this backend")
                .build(),
        ));

        assert_eq!(
            typed_error_from_pipeline_error(&e).error_type(),
            ErrorType::Backend(BackendError::InvalidArgument),
            "the worker's type must survive the anyhow payload"
        );
    }

    /// The negative half: a failure that is not a worker's `generate()` error
    /// has no worker classification and uses the canonical internal fallback.
    #[test]
    fn non_generate_pipeline_error_is_internal_unclassified() {
        let e = PipelineError::DeserializationError("bad request payload".to_string());
        let error = typed_error_from_pipeline_error(&e);

        assert_eq!(error.class(), ErrorType::Internal);
        assert_eq!(error.reason().as_str(), "runtime.unclassified");
    }

    #[test]
    fn duplicate_request_id_is_a_conflict() {
        let e = PipelineError::GenerateError(anyhow::Error::new(
            PipelineError::DuplicateRequestId("same-id".to_string()),
        ));
        let error = typed_error_from_pipeline_error(&e);

        assert_eq!(error.class(), ErrorType::Conflict);
        assert_eq!(error.reason().as_str(), "request.conflict");
    }

    #[derive(Clone, Default)]
    struct AdmissionCapture {
        started: Arc<AtomicBool>,
        closed: Arc<AtomicBool>,
        dispatch_closed: Arc<AtomicBool>,
        dispatch_entered: Arc<AtomicBool>,
        // Stands in for a response stream task that outlives generate().
        stream_span: Arc<std::sync::Mutex<Option<tracing::Span>>>,
    }

    impl<S> tracing_subscriber::Layer<S> for AdmissionCapture
    where
        S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
    {
        fn on_new_span(
            &self,
            attrs: &tracing::span::Attributes<'_>,
            _id: &tracing::span::Id,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            if attrs.metadata().name() == "worker.admission" {
                self.started.store(true, Ordering::SeqCst);
            }
        }

        fn on_enter(&self, id: &tracing::span::Id, ctx: tracing_subscriber::layer::Context<'_, S>) {
            if ctx.span(id).unwrap().metadata().name() == "request.dispatch" {
                self.dispatch_entered.store(true, Ordering::SeqCst);
            }
        }

        fn on_close(&self, id: tracing::span::Id, ctx: tracing_subscriber::layer::Context<'_, S>) {
            match ctx.span(&id).unwrap().metadata().name() {
                "worker.admission" => self.closed.store(true, Ordering::SeqCst),
                "request.dispatch" => self.dispatch_closed.store(true, Ordering::SeqCst),
                _ => {}
            }
        }
    }

    struct AdmissionProbe(AdmissionCapture, bool);

    #[async_trait]
    impl crate::engine::AsyncEngine<SingleIn<TestRequest>, ManyOut<TestResponse>, anyhow::Error>
        for AdmissionProbe
    {
        async fn generate(
            &self,
            _request: SingleIn<TestRequest>,
        ) -> anyhow::Result<ManyOut<TestResponse>> {
            assert_eq!(self.0.started.load(Ordering::SeqCst), self.1);
            assert_eq!(
                self.0.closed.load(Ordering::SeqCst),
                self.1,
                "admission must close before generation, while the TCP reader is still alive"
            );
            if self.1 {
                assert_eq!(
                    tracing::Span::current()
                        .metadata()
                        .map(|metadata| metadata.name()),
                    Some("worker.operation"),
                    "generation must not retain request.dispatch"
                );
            }
            *self.0.stream_span.lock().unwrap() = Some(tracing::Span::current());
            anyhow::bail!("admission probe finished")
        }
    }

    #[tokio::test]
    async fn lifecycle_admission_closes_before_generation_and_skips_control_calls() {
        use tracing::instrument::WithSubscriber;
        use tracing_subscriber::prelude::*;

        // Configuration is process-scoped. Isolate this enabled-mode test from
        // other tests which may have initialized the disabled default already.
        const CHILD: &str = "DYNAMO_LIFECYCLE_ADMISSION_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "pipeline::network::ingress::push_handler::tests::lifecycle_admission_closes_before_generation_and_skips_control_calls",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("DYN_LIFECYCLE_TRACE_ENABLED", "true")
                .status()
                .unwrap();
            assert!(status.success(), "isolated admission regression failed");
            return;
        }

        temp_env::async_with_vars(
            [
                ("DYN_LIFECYCLE_TRACE_ENABLED", Some("true")),
                ("DYN_RESPONSE_PLANE", Some("tcp")),
            ],
            async {
                for (inference, rooted) in
                    [(true, true), (true, false), (false, true), (false, false)]
                {
                    let capture = AdmissionCapture::default();
                    let _interest_guard = crate::test_utils::tracing_interest_guard();
                    let subscriber = tracing_subscriber::registry().with(capture.clone());
                    async {
                        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                        let address = listener.local_addr().unwrap().to_string();
                        let peer = tokio::spawn(async move {
                            let (mut socket, _) = listener.accept().await.unwrap();
                            let _ = tokio::io::copy(&mut socket, &mut tokio::io::sink()).await;
                        });
                        let engine = Arc::new(AdmissionProbe(capture.clone(), inference && rooted));
                        let ingress = if inference {
                            TestIngress::for_engine_with_lifecycle_role(
                                engine,
                                crate::telemetry::LifecycleOperationRole::Worker,
                            )
                        } else {
                            TestIngress::for_engine(engine)
                        }
                        .unwrap();
                        let connection: ConnectionInfo = tcp::TcpStreamConnectionInfo {
                            address,
                            subject: "admission-probe".to_string(),
                            context: "admission-probe".to_string(),
                            stream_type: crate::pipeline::network::StreamType::Response,
                        }
                        .into();
                        let metadata = if rooted {
                            std::collections::BTreeMap::from([(
                                crate::telemetry::LIFECYCLE_ROOT_METADATA_KEY,
                                "v1",
                            )])
                        } else {
                            std::collections::BTreeMap::new()
                        };
                        let header = serde_json::to_vec(&serde_json::json!({
                            "id": "admission-probe",
                            "request_type": "single_in",
                            "response_type": "many_out",
                            "connection_info": connection,
                            "metadata": metadata,
                        }))
                        .unwrap();
                        let payload = TwoPartCodec::default()
                            .encode_message(TwoPartMessage::from_parts(
                                header.into(),
                                Bytes::from_static(b"{}"),
                            ))
                            .unwrap();
                        let error = tokio::time::timeout(
                            std::time::Duration::from_secs(10),
                            ingress
                                .handle_payload_shared(payload, Some("admission-probe".to_string()))
                                .instrument(tracing::info_span!("handle_payload")),
                        )
                        .await
                        .expect("local admission probe timed out")
                        .unwrap_err();
                        assert!(error.to_string().contains("admission probe finished"));
                        assert!(capture.stream_span.lock().unwrap().is_some());
                        assert_eq!(
                            capture.dispatch_entered.load(Ordering::SeqCst),
                            inference && rooted,
                            "dispatch must enter before generation initializes its trace context"
                        );
                        assert_eq!(
                            capture.dispatch_closed.load(Ordering::SeqCst),
                            inference && rooted,
                            "dispatch must close when generate() returns, while a stream task \
                             still holds the span current inside it"
                        );
                        peer.abort();
                        let _ = peer.await;
                    }
                    .with_subscriber(subscriber)
                    .await;
                }
            },
        )
        .await;
    }

    struct OneChunk;

    #[async_trait]
    impl crate::engine::AsyncEngine<SingleIn<TestRequest>, ManyOut<TestResponse>, anyhow::Error>
        for OneChunk
    {
        async fn generate(
            &self,
            request: SingleIn<TestRequest>,
        ) -> anyhow::Result<ManyOut<TestResponse>> {
            let chunk = Annotated::from_data(serde_json::json!({ "token": 0 }));
            Ok(ResponseStream::new(
                Box::pin(stream::iter([chunk])),
                request.context(),
            ))
        }
    }

    /// A worker answers on the frontend's plane even when it is configured
    /// for another one, so mixed defaults interoperate during an upgrade.
    #[tokio::test]
    async fn velo_worker_answers_a_tcp_frontend() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap().to_string();
        // Read until the engine's chunk arrives; the writer may keep the
        // connection open for the frontend's reply.
        let peer = tokio::spawn(async move {
            use tokio::io::AsyncReadExt;
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut received = Vec::new();
            while !String::from_utf8_lossy(&received).contains("\"token\":0") {
                let mut buf = [0u8; 4096];
                let n = socket.read(&mut buf).await.unwrap();
                assert!(n > 0, "tcp response stream closed before the chunk");
                received.extend_from_slice(&buf[..n]);
            }
        });
        let ingress = TestIngress::for_engine(Arc::new(OneChunk)).unwrap();
        ingress.response_plane.set(ResponsePlaneMode::Velo).unwrap();
        let connection: ConnectionInfo = tcp::TcpStreamConnectionInfo {
            address,
            subject: "mixed-plane".to_string(),
            context: "mixed-plane".to_string(),
            stream_type: crate::pipeline::network::StreamType::Response,
        }
        .into();
        let header = serde_json::to_vec(&serde_json::json!({
            "id": "mixed-plane",
            "request_type": "single_in",
            "response_type": "many_out",
            "connection_info": connection,
        }))
        .unwrap();
        let payload = TwoPartCodec::default()
            .encode_message(TwoPartMessage::from_parts(
                header.into(),
                Bytes::from_static(b"{}"),
            ))
            .unwrap();

        ingress
            .handle_payload_shared(payload, Some("mixed-plane".to_string()))
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(10), peer)
            .await
            .expect("the worker sent no chunk over tcp")
            .unwrap();
    }

    struct FailingEngine(ErrorType);

    #[async_trait]
    impl crate::engine::AsyncEngine<SingleIn<TestRequest>, ManyOut<TestResponse>, anyhow::Error>
        for FailingEngine
    {
        async fn generate(
            &self,
            _request: SingleIn<TestRequest>,
        ) -> anyhow::Result<ManyOut<TestResponse>> {
            Err(DynamoError::builder()
                .error_type(self.0)
                .message("generate refused")
                .build()
                .into())
        }
    }

    #[derive(Clone, Default)]
    struct GenerateFailureLevels(Arc<std::sync::Mutex<Vec<tracing::Level>>>);

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for GenerateFailureLevels {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            struct Message(String);
            impl tracing::field::Visit for Message {
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    if field.name() == "message" {
                        self.0 = format!("{value:?}");
                    }
                }
            }
            let mut message = Message(String::new());
            event.record(&mut message);
            if message.0.starts_with("Failed to generate response stream") {
                self.0.lock().unwrap().push(*event.metadata().level());
            }
        }
    }

    /// Admission rejections and cancellations are expected per-request
    /// outcomes and must not log at ERROR; worker faults still do.
    #[tokio::test]
    async fn generate_failure_log_level_follows_error_type() {
        use tracing::instrument::WithSubscriber;
        use tracing_subscriber::prelude::*;

        for (error_type, expected) in [
            (ErrorType::WorkerOverloaded, tracing::Level::WARN),
            (ErrorType::InvalidArgument, tracing::Level::DEBUG),
            (ErrorType::Cancelled, tracing::Level::DEBUG),
            (ErrorType::DeadlineExceeded, tracing::Level::DEBUG),
            (ErrorType::Internal, tracing::Level::ERROR),
        ] {
            let levels = GenerateFailureLevels::default();
            let _interest_guard = crate::test_utils::tracing_interest_guard();
            let subscriber = tracing_subscriber::registry().with(levels.clone());
            async {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let address = listener.local_addr().unwrap().to_string();
                let peer = tokio::spawn(async move {
                    let (mut socket, _) = listener.accept().await.unwrap();
                    let _ = tokio::io::copy(&mut socket, &mut tokio::io::sink()).await;
                });
                let ingress = TestIngress::for_engine(Arc::new(FailingEngine(error_type))).unwrap();
                ingress.response_plane.set(ResponsePlaneMode::Tcp).unwrap();
                let connection: ConnectionInfo = tcp::TcpStreamConnectionInfo {
                    address,
                    subject: "generate-failure".to_string(),
                    context: "generate-failure".to_string(),
                    stream_type: crate::pipeline::network::StreamType::Response,
                }
                .into();
                let header = serde_json::to_vec(&serde_json::json!({
                    "id": "generate-failure",
                    "request_type": "single_in",
                    "response_type": "many_out",
                    "connection_info": connection,
                }))
                .unwrap();
                let payload = TwoPartCodec::default()
                    .encode_message(TwoPartMessage::from_parts(
                        header.into(),
                        Bytes::from_static(b"{}"),
                    ))
                    .unwrap();
                tokio::time::timeout(
                    std::time::Duration::from_secs(10),
                    ingress.handle_payload_shared(payload, Some("generate-failure".to_string())),
                )
                .await
                .expect("generate failure timed out")
                .unwrap_err();
                peer.abort();
                let _ = peer.await;
            }
            .with_subscriber(subscriber)
            .await;
            assert_eq!(
                *levels.0.lock().unwrap(),
                vec![expected],
                "{error_type:?} logged at the wrong level"
            );
        }
    }

    /// Standalone metrics, not bound to an `Endpoint`, so the test needs no DRT.
    fn test_metrics() -> WorkHandlerMetrics {
        WorkHandlerMetrics::new(
            IntCounter::with_opts(Opts::new("requests_total", "t")).unwrap(),
            Histogram::with_opts(HistogramOpts::new("request_duration_seconds", "t")).unwrap(),
            IntGauge::with_opts(Opts::new("inflight_requests", "t")).unwrap(),
            IntCounter::with_opts(Opts::new("request_bytes_total", "t")).unwrap(),
            IntCounter::with_opts(Opts::new("response_bytes_total", "t")).unwrap(),
            IntCounterVec::new(
                Opts::new(work_handler::ERRORS_TOTAL, "t"),
                &[work_handler::ERROR_TYPE_LABEL],
            )
            .unwrap(),
            IntCounter::with_opts(Opts::new("cancellation_total", "t")).unwrap(),
        )
    }

    #[tokio::test]
    async fn velo_setup_failures_count_response_stream_errors() {
        // An ingress not bound to a runtime endpoint has no Velo service.
        let ingress = TestIngress::new();
        let metrics = Arc::new(test_metrics());
        ingress.metrics.set(metrics.clone()).unwrap();
        ingress.response_plane.set(ResponsePlaneMode::Velo).unwrap();
        let control = RequestControlMessage {
            id: "test".into(),
            request_type: RequestType::SingleIn,
            response_type: ResponseType::ManyOut,
            payload_codec: RequestPlanePayloadCodec::Json,
            connection_info: ConnectionInfo {
                transport: velo_response::TRANSPORT_NAME.into(),
                info: "{}".into(),
            },
            metadata: Default::default(),
            frontend_send_ts_ns: None,
            request_stream_connection_info: None,
        };
        let payload = TwoPartCodec::default()
            .encode_message(TwoPartMessage::from_parts(
                serde_json::to_vec(&control).unwrap().into(),
                Bytes::from_static(b"{}"),
            ))
            .unwrap();
        let error = ingress
            .handle_payload_shared(payload, None)
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("live runtime endpoint"),
            "{error}"
        );
        assert_eq!(
            metrics
                .error_counter
                .with_label_values(&[work_handler::error_types::RESPONSE_STREAM])
                .get(),
            1
        );
    }

    #[test]
    fn test_quic_client_pool_initializes_without_add_metrics() {
        let ingress = TestIngress::new();
        assert!(ingress.metrics().is_none());

        let first = ingress.quic_response_client_pool().unwrap();
        let second = ingress.quic_response_client_pool().unwrap();
        assert!(Arc::ptr_eq(&first, &second));
    }

    /// Which half of the teardown race a given run exercises.
    #[derive(Clone, Copy, Debug)]
    enum Teardown {
        /// Frontend sent `ControlMessage::Stop`; the control reader called
        /// `context.stop()` (see `tcp/client.rs`).
        Stop,
        /// Frontend sent `ControlMessage::Kill` (or TCP read error killed the context).
        Kill,
        /// The transport died with the client still attached and the context
        /// live — a genuine failure that must stay classified as an error.
        TransportOnly,
    }

    /// Drive `pump_response_stream` through the client-teardown ordering:
    /// the engine emits `content_frames` chunks, then the upstream reader goes
    /// away (mirroring `handle_writer` exiting on `context.stopped()`) while the
    /// trailing `complete_final` frame is still unsent.
    ///
    /// Returns (publish_final count, publish_response count).
    async fn run_teardown_race(content_frames: usize, teardown: Teardown) -> (u64, u64) {
        let ingress = TestIngress::new();
        let metrics = Arc::new(test_metrics());
        ingress
            .metrics
            .set(metrics.clone())
            .expect("metrics already set");

        // Capacity covers every content frame, so a send only fails once the
        // receiver is gone — never merely because the channel is full.
        let (tx, mut rx) = tokio::sync::mpsc::channel(content_frames + 8);
        let publisher = StreamSender::for_request(tx);

        let ctx = Context::new(serde_json::json!({}));
        let engine_ctx = ctx.context();

        // The stream yields its content, then parks until the test has torn the
        // receiver down. Ending after the gate (rather than on a timer) is what
        // makes the race deterministic.
        let (gate_tx, gate_rx) = tokio::sync::oneshot::channel::<()>();
        let content: Vec<TestResponse> = (0..content_frames)
            .map(|i| Annotated::from_data(serde_json::json!({ "token": i })))
            .collect();
        let tail = stream::unfold(Some(gate_rx), |state| async move {
            // Awaiting then yielding `None` ends the stream, so
            // `send_complete_final` stays true and the final frame is attempted.
            let gate = state?;
            let _ = gate.await;
            None
        });
        let response_stream: ManyOut<TestResponse> = ResponseStream::new(
            Box::pin(stream::iter(content).chain(tail)),
            engine_ctx.clone(),
        );

        let pump = tokio::spawn({
            let ingress = ingress.clone();
            async move {
                ingress
                    .pump_response_stream(
                        response_stream,
                        &publisher,
                        RequestPlanePayloadCodec::Json,
                    )
                    .await;
            }
        });

        // Drain the content frames so the pump is past the per-frame branch.
        for _ in 0..content_frames {
            rx.recv().await.expect("content frame");
        }

        // Now reproduce the teardown: the frontend has everything it needs and
        // drops the request, which kills the worker's writer task.
        match teardown {
            Teardown::Stop => engine_ctx.stop(),
            Teardown::Kill => engine_ctx.kill(),
            Teardown::TransportOnly => {}
        }
        drop(rx);
        let _ = gate_tx.send(());

        pump.await.expect("pump task panicked");

        let errors = &metrics.error_counter;
        (
            errors
                .with_label_values(&[work_handler::error_types::PUBLISH_FINAL])
                .get(),
            errors
                .with_label_values(&[work_handler::error_types::PUBLISH_RESPONSE])
                .get(),
        )
    }

    /// Losing the `complete_final` send to a client that has already
    /// torn down is not a worker error. The per-frame branch already makes this
    /// distinction; the final-marker branch must make it too.
    #[tokio::test]
    async fn test_publish_final_race_with_stopped_context_is_not_an_error() {
        let (publish_final, publish_response) = run_teardown_race(3, Teardown::Stop).await;
        assert_eq!(
            publish_final, 0,
            "complete_final lost to a stopped context must not count as an error"
        );
        assert_eq!(
            publish_response, 0,
            "content frames were all delivered before teardown"
        );
    }

    /// A killed context must stay a counted error. `is_stopped()` is
    /// `state != Live`, so it is true after `kill()` as well — but the
    /// response-stream reader kills the context on a TCP read error, so
    /// suppressing on `is_stopped()` alone would hide real connection
    /// failures from the very counter meant to surface them.
    #[tokio::test]
    async fn test_publish_final_with_killed_context_is_still_an_error() {
        let (publish_final, _) = run_teardown_race(3, Teardown::Kill).await;
        assert_eq!(
            publish_final, 1,
            "a killed context is not a graceful teardown and must still be counted"
        );
    }

    /// Guards against suppressing too much: with the context still live, a failed
    /// `complete_final` is a real transport failure and must still be counted.
    #[tokio::test]
    async fn test_publish_final_failure_without_stop_is_still_an_error() {
        let (publish_final, _) = run_teardown_race(3, Teardown::TransportOnly).await;
        assert_eq!(
            publish_final, 1,
            "a genuine complete_final failure must still be counted"
        );
    }

    /// The marker itself is the transport-level end-of-stream signal that
    /// non-chat consumers (KV-router worker index queries, disaggregated
    /// prefill→decode) rely on to tell a clean end from a truncated one. The
    /// classification change must not disturb the clean path: every content
    /// frame plus a `complete_final: true` frame still goes out, and nothing is
    /// counted as an error.
    #[tokio::test]
    async fn test_complete_final_marker_still_sent_on_clean_stream() {
        let ingress = TestIngress::new();
        let metrics = Arc::new(test_metrics());
        ingress.metrics.set(metrics.clone()).unwrap();

        let content_frames = 3;
        let (tx, mut rx) = tokio::sync::mpsc::channel(content_frames + 8);
        let publisher = StreamSender::for_request(tx);

        let ctx = Context::new(serde_json::json!({}));
        let content: Vec<TestResponse> = (0..content_frames)
            .map(|i| Annotated::from_data(serde_json::json!({ "token": i })))
            .collect();
        let response_stream: ManyOut<TestResponse> =
            ResponseStream::new(Box::pin(stream::iter(content)), ctx.context());

        ingress
            .pump_response_stream(response_stream, &publisher, RequestPlanePayloadCodec::Json)
            .await;
        drop(publisher);

        let mut frames = Vec::new();
        while let Some(msg) = rx.recv().await {
            let (_header, data) = msg.into_parts();
            frames.push(serde_json::from_slice::<serde_json::Value>(&data).unwrap());
        }

        assert_eq!(
            frames.len(),
            content_frames + 1,
            "expected every content frame plus the trailing marker"
        );
        for (i, frame) in frames.iter().take(content_frames).enumerate() {
            assert_eq!(frame["complete_final"], false, "content frame {i}");
        }
        assert_eq!(
            frames[content_frames]["complete_final"], true,
            "trailing frame must carry the end-of-stream marker"
        );

        let errors = &metrics.error_counter;
        assert_eq!(
            errors
                .with_label_values(&[work_handler::error_types::PUBLISH_FINAL])
                .get(),
            0
        );
        assert_eq!(
            errors
                .with_label_values(&[work_handler::error_types::PUBLISH_RESPONSE])
                .get(),
            0
        );
    }

    /// Run the pump with a health-check notifier set, after `teardown` stops or
    /// kills the request context (`TransportOnly` leaves it live). With
    /// `receiver_alive` false every `send` fails, as when the client has left.
    /// Returns whether the pump left a notification permit for the canary.
    async fn pump_resets_canary(
        engine: impl Stream<Item = TestResponse> + Send + 'static,
        teardown: Teardown,
        receiver_alive: bool,
    ) -> bool {
        let ingress = TestIngress::new();
        let notifier = Arc::new(tokio::sync::Notify::new());
        ingress
            .set_endpoint_health_check_notifier(notifier.clone())
            .unwrap();

        let (tx, rx) = tokio::sync::mpsc::channel(8);
        let _rx = receiver_alive.then_some(rx);
        let publisher = StreamSender::for_request(tx);

        let ctx = Context::new(serde_json::json!({}));
        let engine_ctx = ctx.context();
        match teardown {
            Teardown::Stop => engine_ctx.stop(),
            Teardown::Kill => engine_ctx.kill(),
            Teardown::TransportOnly => {}
        }
        let response_stream: ManyOut<TestResponse> =
            ResponseStream::new(Box::pin(engine), engine_ctx);
        ingress
            .pump_response_stream(response_stream, &publisher, RequestPlanePayloadCodec::Json)
            .await;

        // `notify_one` stores a permit when no task is waiting, so a pending
        // notification resolves immediately here.
        notifier.notified().now_or_never().is_some()
    }

    /// Issue #15707: under overload the client often leaves before the engine
    /// sends its first chunk, so every publish fails. The engine is still
    /// making progress, so the canary timer must be reset.
    #[tokio::test]
    async fn publish_failure_with_engine_progress_still_resets_canary() {
        let chunk = TestResponse::from_data(serde_json::json!({ "token": 0 }));
        assert!(
            pump_resets_canary(stream::iter([chunk]), Teardown::TransportOnly, false).await,
            "a produced non-error chunk must reset the canary even when the publish fails"
        );
    }

    /// Error chunks do not prove the engine is healthy, so they must not reset
    /// the canary timer even though they are engine output.
    #[tokio::test]
    async fn error_only_output_does_not_reset_canary() {
        assert!(
            !pump_resets_canary(
                stream::iter(vec![TestResponse::from_error("boom")]),
                Teardown::TransportOnly,
                false,
            )
            .await,
            "an error-only chunk must not reset the canary"
        );
    }

    /// A client timeout kills the request, and the backend answers
    /// with a token-less `cancelled` frame even when its engine is frozen.
    /// Neither that frame (dead receiver: the per-frame site) nor the clean end
    /// of the cancelled stream (live receiver: the end-of-stream site) may
    /// reset the canary. The clean end of a live stream, even an empty one,
    /// still does.
    #[tokio::test]
    async fn cancelled_request_does_not_reset_canary() {
        let cancelled = || {
            stream::iter([TestResponse::from_data(
                serde_json::json!({ "token_ids": [], "finish_reason": "cancelled" }),
            )])
        };
        for teardown in [Teardown::Stop, Teardown::Kill] {
            for receiver_alive in [false, true] {
                assert!(
                    !pump_resets_canary(cancelled(), teardown, receiver_alive).await,
                    "{teardown:?} (receiver_alive={receiver_alive}): a cancelled request must not reset the canary"
                );
            }
        }
        assert!(
            pump_resets_canary(stream::empty(), Teardown::TransportOnly, true).await,
            "the clean end of a live stream must reset the canary"
        );
    }
}
