// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::future::Future;
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

use super::unified_client::RequestPlaneClient;
use super::*;
use crate::component::Instance;
use crate::discovery::EndpointInstanceId;
use crate::dynamo_nvtx_request_range;
use crate::engine::{AsyncEngine, AsyncEngineContextProvider, Data, EngineContextGuard};
use crate::error::{DynamoError, ErrorClass, ErrorType};
use crate::logging::inject_trace_headers_into_map;
use crate::metrics::frontend_perf::STAGE_DURATION_SECONDS;
use crate::metrics::request_plane::{
    REQUEST_PLANE_INFLIGHT, REQUEST_PLANE_QUEUE_SECONDS, REQUEST_PLANE_ROUNDTRIP_TTFT_SECONDS,
    REQUEST_PLANE_SEND_SECONDS,
};
use crate::pipeline::network::ConnectionInfo;
use crate::pipeline::network::NetworkStreamWrapper;
use crate::pipeline::network::PendingConnections;
use crate::pipeline::network::RegisteredResponsePlane;
use crate::pipeline::network::RegisteredStream;
use crate::pipeline::network::RequestControlMessage;
use crate::pipeline::network::RequestPlanePayloadCodec;
use crate::pipeline::network::RequestType;
use crate::pipeline::network::ResponsePlaneMode;
use crate::pipeline::network::ResponseService;
use crate::pipeline::network::ResponseType;
use crate::pipeline::network::StreamOptions;
use crate::pipeline::network::StreamPrologueError;
use crate::pipeline::network::StreamProvider;
use crate::pipeline::network::StreamReceiver;
use crate::pipeline::network::StreamSender;
use crate::pipeline::network::TwoPartCodec;
use crate::pipeline::network::quic_response;
use crate::pipeline::network::tcp;
use crate::pipeline::{ManyIn, ManyOut, PipelineError, ResponseStream, SingleIn};
use crate::protocols::maybe_error::MaybeError;
use crate::traits::DistributedRuntimeProvider;

use anyhow::{Error, Result};
use futures::stream::Stream;
use parking_lot::Mutex;
use std::pin::Pin;
use std::task::{Context, Poll};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio_stream::{StreamExt, StreamNotifyClose};
use tracing::Instrument;

/// Error reasons that must never be attached as the cause of a pre-stream
/// failure, because migration classification walks the whole cause chain.
///
/// This must match `MIGRATION_BLOCKING_REASONS` in `lib/router/host/src/migration.rs`.
pub(crate) const MIGRATION_SENSITIVE_ERROR_REASONS: &[&str] = &[
    "request.cancelled",
    "request.deadline_exceeded",
    "backend.cancelled",
    "capacity.exhausted",
    "capacity.pool_exhausted",
];

/// Whether any link of `err`'s chain carries a migration-sensitive reason.
fn is_migration_sensitive(err: &DynamoError) -> bool {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(source) = current {
        if let Some(error) = source.downcast_ref::<DynamoError>()
            && MIGRATION_SENSITIVE_ERROR_REASONS.contains(&error.reason().as_str())
        {
            return true;
        }
        current = source.source();
    }
    false
}

/// Build the error returned when the worker fails before any response bytes.
/// Public for a [`StreamingDispatch`] that reaches its workers another way and
/// must report such a failure as the request plane does.
///
/// A typed [`ErrorClass::InvalidRequest`], [`ErrorClass::NotImplemented`] or
/// [`ErrorClass::PayloadTooLarge`] refusal from the worker's prologue is returned
/// as the worker's own error.
/// The worker is reachable and refused the request itself, so a
/// [`ErrorType::CannotConnect`] ancestor would make fault detection quarantine
/// a healthy worker and make migration resend a request every worker would
/// refuse.
///
/// Every other failure keeps the outer [`ErrorType::CannotConnect`], so retry
/// classification of the outer error is unchanged. A typed error from the
/// worker's prologue is attached as the cause, which consumers reach with the
/// semantic migration classifier.
///
/// Because that walk covers the whole chain, an attached cause is as visible as
/// the outer type, so causes typed one of [`MIGRATION_SENSITIVE_ERROR_REASONS`]
/// are withheld rather than attached. The worker's text stays in the message
/// either way; only the machine-readable type is withheld.
pub fn pre_stream_failure_error(error: StreamPrologueError) -> DynamoError {
    let builder = DynamoError::builder()
        .error_type(ErrorType::CannotConnect)
        .message(format!(
            "Worker generate() failed before response stream: {error}"
        ));

    match error.typed_error {
        Some(typed)
            if !is_migration_sensitive(&typed) && is_worker_request_rejection(typed.class()) =>
        {
            typed
        }
        Some(typed) if !is_migration_sensitive(&typed) => builder.cause(typed).build(),
        _ => builder.build(),
    }
}

/// Worker prologue statuses that reject only this request rather than indicate
/// a worker or transport fault.
fn is_worker_request_rejection(class: ErrorClass) -> bool {
    matches!(
        class,
        ErrorClass::InvalidRequest | ErrorClass::NotImplemented | ErrorClass::PayloadTooLarge
    )
}

/// White-box handles for the cross-crate tests in `dynamo-llm`. Gated so a
/// normal build of this crate exposes no public API for them.
#[cfg(any(test, feature = "testing"))]
#[doc(hidden)]
pub mod testing {
    /// The semantic reason set is pinned by a cross-crate test in `lib/router/host/src/migration.rs`.
    pub fn migration_sensitive_error_reasons() -> &'static [&'static str] {
        super::MIGRATION_SENSITIVE_ERROR_REASONS
    }
}

const DEFER_CANCELLATION_KEY: &str = "dynamo.request_plane.defer_cancellation_until_prologue";

struct DeferCancellationUntilPrologue;

/// Defer TCP and Velo stop or kill until the worker returns its prologue.
/// The caller can still drop the pending dispatch at its deadline. QUIC
/// handles cancellation separately.
pub fn defer_cancellation_until_prologue<T: Data>(context: &mut context::Context<T>) {
    context.insert(DEFER_CANCELLATION_KEY, DeferCancellationUntilPrologue);
}

const FIRST_RESPONSE_GUARD_CONTEXT_KEY: &str = "dynamo.request_plane.first_response_guard";
// A timeout cannot safely release registered memory while a remote read may
// still be active. Bound the detached pre-first-response phase process-wide.
const MAX_RETAINED_FIRST_RESPONSE_DISPATCHES: usize = 1024;
static RETAINED_FIRST_RESPONSE_DISPATCH_PERMITS: LazyLock<Arc<Semaphore>> =
    LazyLock::new(|| Arc::new(Semaphore::new(MAX_RETAINED_FIRST_RESPONSE_DISPATCHES)));

#[derive(Clone)]
struct FirstResponseGuard {
    guard: Arc<Mutex<Option<EngineContextGuard>>>,
}

impl FirstResponseGuard {
    fn new(guard: EngineContextGuard) -> Self {
        Self {
            guard: Arc::new(Mutex::new(Some(guard))),
        }
    }

    fn take(&self) -> Option<EngineContextGuard> {
        self.guard.lock().take()
    }
}

/// Keep a frontend-owned resource alive until the addressed worker produces
/// its first response item or closes the response stream.
pub fn attach_first_response_guard<T: Data>(
    context: &mut context::Context<T>,
    guard: EngineContextGuard,
) {
    context.insert(
        FIRST_RESPONSE_GUARD_CONTEXT_KEY,
        FirstResponseGuard::new(guard),
    );
}

/// Share a take-once first-response guard with a derived request context.
pub fn propagate_first_response_guard<S: Data, T: Data>(
    source: &context::Context<S>,
    target: &mut context::Context<T>,
) -> Result<(), Error> {
    if let Some(guard) = source
        .get_optional::<FirstResponseGuard>(FIRST_RESPONSE_GUARD_CONTEXT_KEY)
        .map_err(Error::msg)?
    {
        target.insert(FIRST_RESPONSE_GUARD_CONTEXT_KEY, guard.as_ref().clone());
    }
    Ok(())
}

fn try_acquire_retained_dispatch_permit(
    permits: &Arc<Semaphore>,
) -> Result<OwnedSemaphorePermit, Error> {
    permits.clone().try_acquire_owned().map_err(|_| {
        DynamoError::builder()
            .error_type(ErrorType::ResourceExhausted)
            .message("retained request dispatch limit reached")
            .build()
            .into()
    })
}

// Only dispatch and the first response are detached from the caller. The tail
// is handed back so normal stream polling and cancellation stay on the caller.
//
// With `establish`, the caller stops waiting once the worker has ACKed and not
// established its response stream within the timeout. The detached task keeps
// the guard, permit, and response registration until the worker responds or
// the stream closes, since a remote read of guarded memory may be active.
async fn dispatch_with_first_response_guard<F, U>(
    dispatch: F,
    guard: EngineContextGuard,
    permit: OwnedSemaphorePermit,
    establish: Option<(Duration, tokio::sync::oneshot::Receiver<()>)>,
) -> Result<ManyOut<U>, Error>
where
    F: Future<Output = Result<ManyOut<U>, Error>> + Send + 'static,
    U: Data + MaybeError,
{
    let (dispatch_tx, mut dispatch_rx) = tokio::sync::oneshot::channel();

    tokio::spawn(
        async move {
            let mut response = match dispatch.await {
                Ok(response) => response,
                Err(error) => {
                    let _ = dispatch_tx.send(Err(error));
                    return;
                }
            };

            let response_context = response.context();
            let (first_tx, first_rx) = tokio::sync::oneshot::channel::<(Option<U>, ManyOut<U>)>();
            let stream = async_stream::stream! {
                match first_rx.await {
                    Ok((first, mut tail)) => {
                        if let Some(first) = first {
                            yield first;
                        }
                        while let Some(item) = tail.next().await {
                            yield item;
                        }
                    }
                    Err(_) => {
                        yield U::from_err(DynamoError::msg(
                            "retained request dispatch ended before first response handoff",
                        ));
                    }
                }
            };
            let handoff: ManyOut<U> = ResponseStream::new(Box::pin(stream), response_context);
            let _ = dispatch_tx.send(Ok(handoff));

            let first = response.next().await;
            drop(guard);
            drop(permit);
            let _ = first_tx.send((first, response));
        }
        .in_current_span(),
    );

    let setup_ended = || anyhow::anyhow!("retained request dispatch ended before setup completed");
    let Some((timeout, acked)) = establish else {
        return dispatch_rx.await.map_err(|_| setup_ended())?;
    };
    // A dispatch that fails before the ACK drops `acked`; its error still
    // arrives on `dispatch_rx`.
    let expired = async move {
        if acked.await.is_err() {
            std::future::pending::<()>().await;
        }
        tokio::time::sleep(timeout).await;
    };
    tokio::select! {
        biased;
        result = &mut dispatch_rx => result.map_err(|_| setup_ended())?,
        () = expired => {
            tracing::warn!(
                timeout_secs = timeout.as_secs_f64(),
                "worker accepted the request but did not establish its response stream before the timeout"
            );
            Err(establish_timeout_error(timeout))
        }
    }
}

/// How `dispatch_and_finalize` waits for the worker's response stream after
/// the worker ACKs the request.
enum PrologueWait {
    /// Wait until the stream is established, fails, or the request is cancelled.
    Unbounded,
    /// Fail with `ResponseTimeout` if the stream is not established within this
    /// long after the ACK. Expiry drops the response registration.
    Deadline(Duration),
    /// First-response-guarded dispatch: cancellation is deferred until the
    /// prologue and the wait is unbounded here. `acked` fires after the ACK so
    /// the caller can bound its own wait.
    Retained {
        acked: Option<tokio::sync::oneshot::Sender<()>>,
    },
}

fn establish_timeout_error(timeout: Duration) -> Error {
    DynamoError::builder()
        .error_type(ErrorType::ResponseTimeout)
        .message(format!(
            "worker did not establish its response stream within {timeout:?} of accepting the request"
        ))
        .build()
        .into()
}

/// Stream transformation helper that:
/// - decodes a response byte stream from network into the fully-shaped `ManyOut<U>`
/// - emits TTFT and transport-roundtrip metrics on first response
/// - hands off the `InflightGuard` to a stream-lifetime `InflightDecStream` so
///   the inflight gauge stays accurate for the whole response lifetime.
fn decode_response_stream<U>(
    response_rx: super::super::ByteReceiver,
    engine_ctx: Arc<dyn crate::engine::AsyncEngineContext>,
    queue_start: Instant,
    tx_start: Instant,
    inflight_guard: InflightGuard,
    payload_codec: RequestPlanePayloadCodec,
) -> ManyOut<U>
where
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    let engine_ctx_for_stream = engine_ctx.clone();
    let mut is_complete_final = false;
    let mut first_response = true;
    let stream = StreamNotifyClose::new(response_rx).filter_map(move |res| {
        if let Some(res_bytes) = res {
            let res_bytes = match res_bytes {
                Ok(bytes) => bytes,
                Err(error) => {
                    if is_complete_final || engine_ctx_for_stream.is_stopped() {
                        return None;
                    }
                    is_complete_final = true; // Emit the transport error exactly once.
                    return Some(U::from_err(error));
                }
            };
            if first_response {
                first_response = false;
                REQUEST_PLANE_ROUNDTRIP_TTFT_SECONDS.observe(tx_start.elapsed().as_secs_f64());
                STAGE_DURATION_SECONDS
                    .with_label_values(&["transport_roundtrip"])
                    .observe(queue_start.elapsed().as_secs_f64());
            }
            if is_complete_final {
                let err = DynamoError::msg(
                    "Response received after generation ended - this should never happen",
                );
                return Some(U::from_err(err));
            }
            match payload_codec.decode::<NetworkStreamWrapper<U>>(&res_bytes) {
                Ok(item) => {
                    is_complete_final = item.complete_final;
                    if let Some(data) = item.data {
                        Some(data)
                    } else if is_complete_final {
                        None
                    } else {
                        let err =
                            DynamoError::msg("Empty response received - this should never happen");
                        Some(U::from_err(err))
                    }
                }
                Err(err) => {
                    let response_bytes_len = res_bytes.len();
                    tracing::warn!(
                        %err,
                        codec = payload_codec.name(),
                        response_bytes_len,
                        "failed deserializing request-plane response"
                    );
                    Some(U::from_err(
                        DynamoError::builder()
                            .class(ErrorClass::BackendProtocol)
                            .message(err.to_string())
                            .build(),
                    ))
                }
            }
        } else if is_complete_final {
            None
        } else if engine_ctx_for_stream.is_stopped() {
            tracing::debug!("Request cancelled and then trying to read a response");
            None
        } else {
            let err = DynamoError::builder()
                .error_type(ErrorType::Disconnected)
                .message("Stream ended before generation completed")
                .build();
            tracing::debug!("{err}");
            Some(U::from_err(err))
        }
    });

    inflight_guard.disarm();
    let stream = InflightDecStream { inner: stream };
    ResponseStream::new(Box::pin(stream), engine_ctx)
}

const CONTROL_MESSAGE_MAX_BYTES: usize = 128 * 1024;

fn serialize_control_message(control_message: &RequestControlMessage) -> Result<Vec<u8>, Error> {
    let ctrl = serde_json::to_vec(control_message)?;
    if ctrl.len() > CONTROL_MESSAGE_MAX_BYTES {
        return Err(PipelineError::Generic(format!(
            "request control message too large: {} bytes exceeds limit {}",
            ctrl.len(),
            CONTROL_MESSAGE_MAX_BYTES
        ))
        .into());
    }
    Ok(ctrl)
}

/// Build the request control message, and serialize for transfer.
///
/// `request` provides the optional unary request payload. Should set for
/// SingleIn generation.
/// `send_conn_info` provides the connection info for the request stream.
/// Should set for ManyIn generation.
fn build_request_envelope<T>(
    context: &context::Context<()>,
    recv_conn_info: ConnectionInfo,
    send_conn_info: Option<ConnectionInfo>,
    request: Option<&T>,
    payload_codec: RequestPlanePayloadCodec,
) -> Result<bytes::Bytes, Error>
where
    T: serde::Serialize,
{
    let request_id = context.id();
    let request_type = if send_conn_info.is_some() {
        RequestType::ManyIn
    } else {
        RequestType::SingleIn
    };
    let control_message = RequestControlMessage {
        id: request_id.to_string(),
        request_type,
        response_type: ResponseType::ManyOut,
        payload_codec,
        connection_info: recv_conn_info,
        metadata: context.metadata().clone(),
        frontend_send_ts_ns: None,
        request_stream_connection_info: send_conn_info,
    };

    let ctrl = serialize_control_message(&control_message)?;
    let frame = TwoPartCodec::encode_unbounded_with_body(&ctrl, |frame| {
        if let Some(request) = request {
            payload_codec.encode_into(request, frame)?;
        }
        Ok::<_, Error>(())
    })?;
    tracing::trace!(
        request_id,
        control_bytes = ctrl.len(),
        frame_bytes = frame.len(),
        "packaged request envelope",
    );
    Ok(frame)
}

fn payload_codec_for_worker(instance: Option<&Instance>) -> RequestPlanePayloadCodec {
    instance
        .and_then(|instance| instance.request_plane_codec)
        .unwrap_or(RequestPlanePayloadCodec::Json)
}

/// Await the network request-stream dial-in (if `request_stream_provider` is `Some`)
/// and spawn a detached task that forwards every item from `input_stream` onto
/// the request stream. Returns once the forwarder is spawned; `Err` if request-stream
/// dial-in fails.
async fn spawn_request_stream_forwarder<T>(
    request_stream_provider: Option<StreamProvider<StreamSender>>,
    mut input_stream: crate::engine::DataStream<T>,
    engine_ctx: Arc<dyn crate::engine::AsyncEngineContext>,
    payload_codec: RequestPlanePayloadCodec,
) -> Result<(), Error>
where
    T: serde::Serialize + Send + 'static,
{
    let Some(provider) = request_stream_provider else {
        return Ok(());
    };

    let request_sender = match provider.await {
        Ok(Ok(sender)) => sender,
        Ok(Err(e)) => {
            return Err(anyhow::anyhow!(
                DynamoError::builder()
                    .error_type(ErrorType::CannotConnect)
                    .message(format!("Worker dial-in failed for request stream: {e}"))
                    .build()
            ));
        }
        Err(_) => {
            return Err(anyhow::anyhow!(
                DynamoError::builder()
                    .error_type(ErrorType::Disconnected)
                    .message("Worker disconnected before request stream was established")
                    .build()
            ));
        }
    };

    // The task exits on stream end, context kill/stop, send error (worker
    // dropped its receiver), or local serialize failure. On any exit
    // `request_sender` drops and triggers transport shutdown (see server.rs for details)
    // which closes the upstream mpsc, triggering the server-side handler to emit
    // `Sentinel`, which signals the worker's reader to end cleanly.
    tokio::spawn(async move {
        loop {
            let item = tokio::select! {
                biased;
                _ = engine_ctx.killed() => break,
                _ = engine_ctx.stopped() => break,
                item = input_stream.next() => match item {
                    Some(item) => item,
                    None => break,
                },
            };
            let bytes = match payload_codec.encode(&item) {
                Ok(b) => b,
                Err(e) => {
                    // Stream-side framing failure: the engine sees a
                    // partial input, so kill the context to abort both
                    // directions consistently rather than silently
                    // dropping frames.
                    tracing::error!(
                        error = %e,
                        codec = payload_codec.name(),
                        "failed to serialize bidirectional request frame; killing context"
                    );
                    engine_ctx.kill();
                    break;
                }
            };
            if request_sender.send(bytes.into()).await.is_err() {
                tracing::debug!("worker request-stream receiver dropped; forwarder exiting");
                break;
            }
        }
    });

    Ok(())
}

/// RAII guard that decrements REQUEST_PLANE_INFLIGHT on drop unless disarmed.
/// Protects against gauge leaks when `?` operators cause early returns between
/// the increment and `InflightDecStream` construction.
struct InflightGuard {
    armed: bool,
}

impl InflightGuard {
    fn new() -> Self {
        Self { armed: true }
    }

    /// Consume the guard without decrementing. Call this when `InflightDecStream`
    /// takes over responsibility for the decrement.
    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        if self.armed {
            REQUEST_PLANE_INFLIGHT.dec();
        }
    }
}

/// Wrapper that decrements request-plane inflight gauge when the stream is dropped.
struct InflightDecStream<S> {
    inner: S,
}

impl<S, T> Stream for InflightDecStream<S>
where
    S: Stream<Item = T> + Unpin,
{
    type Item = T;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.inner).poll_next(cx)
    }
}

impl<S> Drop for InflightDecStream<S> {
    fn drop(&mut self) {
        REQUEST_PLANE_INFLIGHT.dec();
    }
}

fn tcp_subject_of(conn_info: &ConnectionInfo) -> Option<String> {
    serde_json::from_str::<tcp::TcpStreamConnectionInfo>(&conn_info.info)
        .ok()
        .map(|ci| ci.subject)
}

pub struct AddressedRequest<T> {
    request: T,
    address: String,
    /// Carries endpoint name + instance_id so cancellation is scoped to the
    /// exact (endpoint, instance) pair, not all endpoints on the same runtime.
    instance: Option<Instance>,
    /// Bound on the wait for the worker's response stream, measured from the
    /// worker's request-plane ACK. See [`Self::with_establish_timeout`].
    establish_timeout: Option<Duration>,
}

impl<T> AddressedRequest<T> {
    pub fn new(request: T, address: String) -> Self {
        Self {
            request,
            address,
            instance: None,
            establish_timeout: None,
        }
    }

    pub fn with_instance(request: T, address: String, instance: Instance) -> Self {
        Self {
            request,
            address,
            instance: Some(instance),
            establish_timeout: None,
        }
    }

    /// Fail a unary dispatch with `ResponseTimeout` when the worker ACKs the
    /// request but does not establish its response stream within `timeout`.
    /// The deadline starts at the ACK, so time spent on local admission,
    /// connection setup, and the send does not count against it.
    pub fn with_establish_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.establish_timeout = timeout;
        self
    }

    pub fn establish_timeout(&self) -> Option<Duration> {
        self.establish_timeout
    }

    pub fn for_instance(request: T, instance: Instance) -> Self {
        let address = instance.transport.address().to_string();
        Self::with_instance(request, address, instance)
    }

    /// The worker this request was routed to, when the router knows it.
    pub fn instance(&self) -> Option<&Instance> {
        self.instance.as_ref()
    }

    /// `(request, address, instance)` — public so an external [`StreamingDispatch`]
    /// impl can read the routed address + instance.
    pub fn into_parts(self) -> (T, String, Option<Instance>) {
        (self.request, self.address, self.instance)
    }
}

#[derive(Clone)]
pub struct AddressedPushRouter {
    // Request transport (unified trait object - works with all transports)
    req_client: Arc<dyn RequestPlaneClient>,

    request_callbacks: Arc<tcp::server::TcpStreamServer>,
    responses: ResponseServer,
}

#[derive(Clone)]
enum ResponseServer {
    Tcp(Arc<tcp::server::TcpStreamServer>),
    /// QUIC or Velo. Request streams still use `request_callbacks`.
    Registered(Arc<dyn RegisteredResponsePlane>),
}

impl AddressedPushRouter {
    /// Create a new router with a request plane client
    ///
    /// This is the unified constructor that works with any transport type.
    /// The client is provided as a trait object, hiding the specific implementation.
    pub fn new(
        req_client: Arc<dyn RequestPlaneClient>,
        responses: Arc<tcp::server::TcpStreamServer>,
    ) -> Result<Arc<Self>> {
        Ok(Arc::new(Self {
            req_client,
            request_callbacks: responses.clone(),
            responses: ResponseServer::Tcp(responses),
        }))
    }

    fn new_quic(
        req_client: Arc<dyn RequestPlaneClient>,
        request_callbacks: Arc<tcp::server::TcpStreamServer>,
        responses: Arc<quic_response::QuicResponseServer>,
    ) -> Arc<Self> {
        Arc::new(Self {
            req_client,
            request_callbacks,
            responses: ResponseServer::Registered(responses),
        })
    }

    pub async fn from_runtime_provider(
        provider: &impl DistributedRuntimeProvider,
    ) -> Result<Arc<Self>> {
        let manager = provider.drt().network_manager();
        let req_client = manager.create_client()?;
        let request_callbacks = provider.drt().tcp_server().await?;

        tracing::debug!(
            transport = req_client.transport_name(),
            "Creating AddressedPushRouter with request plane client"
        );

        match provider.drt().response_plane() {
            ResponsePlaneMode::Tcp => Self::new(req_client, request_callbacks),
            ResponsePlaneMode::Velo => {
                let responses = provider.drt().velo_response_service().await?;
                Ok(Arc::new(Self {
                    req_client,
                    request_callbacks,
                    responses: ResponseServer::Registered(responses),
                }))
            }
            ResponsePlaneMode::Quic => {
                let responses = provider.drt().quic_response_server().await?;
                Ok(Self::new_quic(req_client, request_callbacks, responses))
            }
        }
    }

    /// Cancel stream registrations for an instance. The TCP and Velo response
    /// planes cancel pending handshakes and let established response streams
    /// drain; the QUIC response plane also cancels active streams.
    pub async fn cancel_instance_streams(&self, instance_id: &EndpointInstanceId) -> usize {
        match &self.responses {
            ResponseServer::Tcp(responses) => responses.cancel_instance_streams(instance_id).await,
            ResponseServer::Registered(responses) => {
                let response_count = responses.cancel_instance_streams(instance_id).await;
                response_count
                    + self
                        .request_callbacks
                        .cancel_instance_streams(instance_id)
                        .await
            }
        }
    }

    /// Clear the tombstone after an instance reappears in discovery.
    pub async fn clear_instance_tombstone(&self, instance_id: &EndpointInstanceId) {
        match &self.responses {
            ResponseServer::Tcp(responses) => {
                responses.clear_instance_tombstone(instance_id).await;
            }
            ResponseServer::Registered(responses) => {
                responses.clear_instance_tombstone(instance_id).await;
                self.request_callbacks
                    .clear_instance_tombstone(instance_id)
                    .await;
            }
        }
    }

    /// Bidirectional generation. Note that it doesn't implement the AsyncEngine trait directly
    /// because there is no trivial way to wrap (instance and address) into ManyIn style.
    /// May wrap as `SingleIn<AddressedStreamRequest<T>>` and unwrap here but really just syntax
    /// sugar, so we just do it inline here. Will consider only if we do want to call this from
    /// typed erased AsyncEngine impls.
    pub async fn dispatch_bidirectional<T, U>(
        &self,
        instance: Instance,
        address: String,
        input: ManyIn<T>,
    ) -> Result<ManyOut<U>, Error>
    where
        T: Data + Serialize,
        U: Data + for<'de> Deserialize<'de> + MaybeError,
    {
        let (request_stream, context) = input.into_parts();
        let input_stream = request_stream.take().ok_or_else(|| {
            anyhow::anyhow!("RequestStream::take called twice on bidirectional dispatch input")
        })?;

        self.dispatch_and_finalize::<T, U>(
            &context,
            address,
            Some(&instance),
            None,
            Some(input_stream),
            PrologueWait::Unbounded,
        )
        .await
    }

    /// Shared dispatch core for both unary and bidirectional requests. Wire
    /// shape is inferred from the inputs:
    ///   - `input_stream = Some(_)` + `request = None` → bidirectional,
    ///     header-only envelope. The worker opens the optional TCP request
    ///     callback and sends responses over QUIC.
    ///   - `input_stream = None` + `request = Some(_)` → unary, two-part
    ///     `[ctrl, data]` envelope. The payload travels in the data part.
    async fn dispatch_and_finalize<T, U>(
        &self,
        context: &context::Context<()>,
        address: String,
        instance: Option<&Instance>,
        request: Option<T>,
        input_stream: Option<crate::engine::DataStream<T>>,
        prologue_wait: PrologueWait,
    ) -> Result<ManyOut<U>, Error>
    where
        T: Data + Serialize,
        U: Data + for<'de> Deserialize<'de> + MaybeError,
    {
        let engine_ctx = context.context();
        let defer_cancellation_until_prologue =
            matches!(prologue_wait, PrologueWait::Retained { .. })
                || context
                    .get_optional::<DeferCancellationUntilPrologue>(DEFER_CANCELLATION_KEY)
                    .map_err(Error::msg)?
                    .is_some();

        let queue_start = Instant::now();
        REQUEST_PLANE_INFLIGHT.inc();
        let inflight_guard = InflightGuard::new();

        let enable_request_stream = input_stream.is_some();
        let payload_codec = payload_codec_for_worker(instance);

        // Keep registration cleanup armed through dispatch errors. The response
        // registration also stays armed while waiting for the response prologue;
        // the request-stream registration is handed off to its forwarder below.
        let (send_registered, recv_registered) = self
            .register_streams(
                engine_ctx.clone(),
                enable_request_stream,
                defer_cancellation_until_prologue,
            )
            .await?;

        // Tombstone check: if discovery already removed the worker, fail fast
        // with a migratable error rather than writing to the request plane.
        // Dropping the held registrations on this return runs their cleanup.
        let response_registration = recv_registered.registration_id();
        let response_subject = tcp_subject_of(&recv_registered.connection_info);
        let send_subject = send_registered
            .as_ref()
            .and_then(|r| tcp_subject_of(&r.connection_info));
        if let Some(inst) = instance {
            let instance_id = inst.endpoint_instance_id();
            let associated = match &self.responses {
                ResponseServer::Tcp(responses) => match response_subject.as_deref() {
                    Some(subject) => {
                        responses
                            .associate_instance(subject, send_subject.as_deref(), &instance_id)
                            .await
                    }
                    None => false,
                },
                ResponseServer::Registered(responses) => {
                    let response_ok = match response_registration {
                        Some(registration_id) => {
                            responses
                                .associate_instance(registration_id, &instance_id)
                                .await
                        }
                        None => false,
                    };
                    let request_ok = match send_subject.as_deref() {
                        Some(subject) => {
                            self.request_callbacks
                                .associate_request_instance(subject, &instance_id)
                                .await
                        }
                        None => true,
                    };
                    if !request_ok && let Some(registration_id) = response_registration {
                        responses.cancel_response(registration_id).await;
                    }
                    response_ok && request_ok
                }
            };
            if !associated {
                return Err(anyhow::anyhow!(
                    DynamoError::builder()
                        .error_type(ErrorType::Disconnected)
                        .message(
                            "Worker removed before request could be sent (tombstoned instance)"
                        )
                        .build()
                ));
            }
        }

        let buffer = build_request_envelope(
            context,
            recv_registered.connection_info.clone(),
            send_registered.as_ref().map(|r| r.connection_info.clone()),
            request.as_ref(),
            payload_codec,
        )?;
        // The frame carries the payload from here on, so don't hold a second copy through the
        // send and the wait for the worker's prologue. Memory a worker reads later is kept by
        // the first-response guard, not by this request.
        drop(request);
        REQUEST_PLANE_QUEUE_SECONDS.observe(queue_start.elapsed().as_secs_f64());

        let tx_start = Instant::now();
        let request_plane_response = self.dispatch_buffer(address, buffer, context.id()).await?;
        REQUEST_PLANE_SEND_SECONDS.observe(tx_start.elapsed().as_secs_f64());

        // A worker rejection surfaces on the request-plane ACK, not the response
        // stream. Short-circuit before waiting on a response-plane connection the
        // worker will never open; returning early drops `recv_registered` and
        // `inflight_guard` (their Drop cleans up).
        if let Some(err) = detect_worker_rejection_response(&request_plane_response) {
            tracing::warn!(
                request_id = context.id(),
                worker_response = %err.to_string(),
                "Request rejected by worker"
            );
            return Err(err.into());
        }

        let establish_timeout = match prologue_wait {
            PrologueWait::Unbounded => None,
            PrologueWait::Deadline(timeout) => Some(timeout),
            PrologueWait::Retained { acked } => {
                if let Some(acked) = acked {
                    let _ = acked.send(());
                }
                None
            }
        };

        // Spawn the forwarder before awaiting the response prologue so request
        // frames pre-load into the worker's input buffer while the engine
        // initialises in parallel. The response provider only resolves after
        // `engine.generate()` returns; awaiting it second avoids stalling the
        // request-side handshake on engine setup latency.
        if let Some(stream) = input_stream {
            let request_stream_provider = send_registered.map(|r| {
                let (_conn_info, provider) = r.into_parts();
                provider
            });
            spawn_request_stream_forwarder(
                request_stream_provider,
                stream,
                engine_ctx.clone(),
                payload_codec,
            )
            .await?;
        }

        let _nvtx_wait =
            dynamo_nvtx_request_range!("transport.response.wait_backend", context.id());
        tracing::trace!(request_id = context.id(), "awaiting transport handshake");

        // Dropping the pending wait on expiry removes the response registration.
        let prologue = recv_registered.wait();
        let prologue = match establish_timeout {
            Some(timeout) => match tokio::time::timeout(timeout, prologue).await {
                Ok(prologue) => prologue,
                Err(_) => {
                    tracing::warn!(
                        request_id = context.id(),
                        instance_id = ?instance.map(|inst| inst.id()),
                        timeout_secs = timeout.as_secs_f64(),
                        "worker accepted the request but did not establish its response stream before the timeout"
                    );
                    return Err(establish_timeout_error(timeout));
                }
            },
            None => prologue.await,
        };

        // RecvError → migratable Disconnected (watcher cancelled the subject
        // or the worker died before establishing the response stream).
        let response_stream = match prologue {
            Ok(Ok(stream)) => stream,
            Err(_) | Ok(Err(_)) if engine_ctx.is_stopped() || engine_ctx.is_killed() => {
                return Ok(ResponseStream::new(
                    Box::pin(futures::stream::empty()),
                    engine_ctx,
                ));
            }
            Ok(Err(e)) => {
                return Err(anyhow::anyhow!(pre_stream_failure_error(e)));
            }
            Err(_recv_err) => {
                // oneshot dropped: either the discovery watcher cancelled
                // this subject or the worker died mid-handshake.
                return Err(anyhow::anyhow!(
                    DynamoError::builder()
                        .error_type(ErrorType::Disconnected)
                        .message("Worker disconnected before response stream was established")
                        .build()
                ));
            }
        };
        drop(_nvtx_wait);

        Ok(decode_response_stream(
            response_stream.rx,
            engine_ctx,
            queue_start,
            tx_start,
            inflight_guard,
            payload_codec,
        ))
    }

    /// Register the optional TCP request callback and selected response stream.
    async fn register_streams(
        &self,
        engine_ctx: Arc<dyn crate::engine::AsyncEngineContext>,
        enable_request_stream: bool,
        defer_cancellation_until_prologue: bool,
    ) -> Result<(
        Option<RegisteredStream<StreamSender>>,
        RegisteredStream<StreamReceiver>,
    )> {
        let (send_stream, recv_stream) = match &self.responses {
            ResponseServer::Tcp(responses) => {
                let options = StreamOptions::builder()
                    .context(engine_ctx)
                    .enable_request_stream(enable_request_stream)
                    .enable_response_stream(true)
                    .defer_cancellation_until_prologue(defer_cancellation_until_prologue)
                    .build()?;
                let pending: PendingConnections = responses.register(options).await;
                pending.into_parts()
            }
            ResponseServer::Registered(responses) => {
                let send_stream = if enable_request_stream {
                    let options = StreamOptions::builder()
                        .context(engine_ctx.clone())
                        .enable_request_stream(true)
                        .enable_response_stream(false)
                        .build()?;
                    let pending: PendingConnections =
                        self.request_callbacks.register(options).await;
                    pending.send_stream
                } else {
                    None
                };
                (
                    send_stream,
                    Some(
                        responses
                            .clone()
                            .register_stream(engine_ctx, defer_cancellation_until_prologue)?,
                    ),
                )
            }
        };
        let recv_stream = recv_stream.ok_or_else(|| {
            anyhow::anyhow!("response stream registration missing despite response being enabled")
        })?;

        // Transport-layer invariant: the data plane produces exactly the halves
        // we requested. A mismatch is a bug in the transport, not a runtime
        // error path, so assert only in debug builds rather than panicking prod.
        debug_assert_eq!(
            send_stream.is_some(),
            enable_request_stream,
            "data-plane registration: request-stream presence does not match request"
        );
        Ok((send_stream, recv_stream))
    }

    /// Build standard request-plane headers (trace propagation, request-id,
    /// frontend send-timestamp) and write the encoded buffer through the
    /// request-plane client.
    ///
    /// Returns the request-plane ACK bytes (empty `TcpResponseMessage` on the
    /// success path; a rejection-marker payload when the worker rejects the
    /// request — see [`detect_worker_rejection_response`]).
    async fn dispatch_buffer(
        &self,
        address: String,
        buffer: bytes::Bytes,
        request_id: &str,
    ) -> Result<bytes::Bytes, Error> {
        let mut headers = std::collections::HashMap::new();
        inject_trace_headers_into_map(&mut headers);
        headers.insert("request-id".to_string(), request_id.to_string());
        let send_ts_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64;
        headers.insert("x-frontend-send-ts-ns".to_string(), send_ts_ns.to_string());

        let _nvtx_send = dynamo_nvtx_request_range!("transport.tcp.send", request_id);
        let ack = self
            .req_client
            .send_request(address, buffer, headers)
            .await?;
        drop(_nvtx_send);
        Ok(ack)
    }
}

/// Only an empty ACK means the worker will open a response stream.
fn detect_worker_rejection_response(res_bytes: &[u8]) -> Option<DynamoError> {
    use crate::pipeline::network::ACK_REQUEST_TOO_LARGE_PREFIX;

    if res_bytes.is_empty() {
        return None;
    }
    // Bound diagnostic text from unrecognized workers.
    let detail = String::from_utf8_lossy(&res_bytes[..res_bytes.len().min(256)]).into_owned();
    if res_bytes.starts_with(ACK_REQUEST_TOO_LARGE_PREFIX.as_bytes())
        // Compatibility with v1.8 and older workers during v1.9 rolling upgrades.
        // TODO(v1.11): Remove when v1.8 falls outside the N-2 compatibility window.
        || res_bytes.starts_with(b"Read error: message too large:")
    {
        return Some(super::tcp_client::max_message_size_error(
            std::io::Error::other(detail),
        ));
    }

    // A rejection describes only the addressed worker. Other workers may still serve it.
    let error_type = if res_bytes.starts_with(b"Server overloaded:") {
        ErrorType::WorkerOverloaded
    } else {
        ErrorType::WorkerUnavailable
    };
    Some(
        DynamoError::builder()
            .error_type(error_type)
            .message(detail)
            .build(),
    )
}

#[cfg(test)]
mod rejection_detection_tests {
    use super::*;
    use crate::pipeline::network::ACK_REQUEST_TOO_LARGE_PREFIX;

    #[test]
    fn overload_payload_maps_to_worker_overloaded() {
        let err = detect_worker_rejection_response(b"Server overloaded: worker at capacity")
            .expect("should detect overload");
        assert_eq!(err.error_type(), ErrorType::WorkerOverloaded);
    }

    #[test]
    fn unavailable_payload_maps_to_worker_unavailable() {
        let err = detect_worker_rejection_response(b"Server unavailable: unknown endpoint x")
            .expect("should detect unavailable");
        assert_eq!(err.error_type(), ErrorType::WorkerUnavailable);
    }

    #[test]
    fn only_empty_ack_is_success() {
        assert!(detect_worker_rejection_response(b"").is_none());
        for reply in [
            b"Unknown endpoint: x".as_slice(),
            b"Invalid endpoint path",
            b"Read error: bad record",
            br#"{"data":"chunk"}"#,
            b"\xff",
        ] {
            let err = detect_worker_rejection_response(reply).unwrap();
            assert_eq!(err.error_type(), ErrorType::WorkerUnavailable);
        }
    }

    #[test]
    fn current_and_legacy_size_rejections_are_payload_too_large() {
        for prefix in [ACK_REQUEST_TOO_LARGE_PREFIX, "Read error:"] {
            let reply = format!("{prefix} message too large: 7315 bytes (max: 4096 bytes)");
            let err = detect_worker_rejection_response(reply.as_bytes()).unwrap();
            assert_eq!(err.error_type(), ErrorType::PayloadTooLarge);
            assert_eq!(
                err.public_message(),
                Some(crate::pipeline::network::egress::tcp_client::MAX_MESSAGE_SIZE_USER_MESSAGE)
            );
            assert!(
                anyhow::Error::new(err)
                    .chain()
                    .any(|cause| cause.to_string().contains("7315"))
            );
        }
    }

    /// The ACK parser shipped in v1.7 and v1.8, without its comments.
    /// It accepts any reply without a known prefix as success.
    fn released_detect_worker_rejection_response(res_bytes: &[u8]) -> Option<DynamoError> {
        const OVERLOAD_PREFIX: &[u8] = b"Server overloaded:";
        let unavailable_prefix = crate::pipeline::network::ACK_UNAVAILABLE_PREFIX.as_bytes();

        let error_type = if res_bytes.starts_with(OVERLOAD_PREFIX) {
            ErrorType::WorkerOverloaded
        } else if res_bytes.starts_with(unavailable_prefix) {
            ErrorType::WorkerUnavailable
        } else {
            return None;
        };

        let msg = String::from_utf8_lossy(res_bytes).into_owned();
        Some(
            DynamoError::builder()
                .error_type(error_type)
                .message(msg)
                .build(),
        )
    }

    /// An older frontend must see a size rejection as an overload, not a successful
    /// ACK, or it waits for a response stream the worker never opens. Overload also
    /// keeps it from quarantining the healthy worker, as unavailable would.
    #[test]
    fn released_parser_does_not_mistake_size_rejection_for_success() {
        let reply = format!("{ACK_REQUEST_TOO_LARGE_PREFIX} message too large: 7315 bytes");
        let err = released_detect_worker_rejection_response(reply.as_bytes())
            .expect("an older frontend must detect the rejection");
        assert_eq!(err.error_type(), ErrorType::WorkerOverloaded);
    }

    #[test]
    fn detected_overload_preserves_worker_scope() {
        let err =
            detect_worker_rejection_response(b"Server overloaded: test").expect("should detect");
        let any_err: anyhow::Error = err.into();
        assert!(crate::error::match_error_chain(
            any_err.as_ref(),
            &[ErrorType::WorkerOverloaded],
            &[]
        ));
    }
}

#[async_trait::async_trait]
impl<T, U> AsyncEngine<SingleIn<AddressedRequest<T>>, ManyOut<U>, Error> for AddressedPushRouter
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    async fn generate(&self, request: SingleIn<AddressedRequest<T>>) -> Result<ManyOut<U>, Error> {
        let (addressed_request, context) = request.transfer(());
        let establish_timeout = addressed_request.establish_timeout();
        let (request, address, instance_info) = addressed_request.into_parts();

        let first_response_guard = context
            .get_optional::<FirstResponseGuard>(FIRST_RESPONSE_GUARD_CONTEXT_KEY)
            .map_err(Error::msg)?;

        if let Some(guard) = first_response_guard.and_then(|guard| guard.take()) {
            let permit =
                try_acquire_retained_dispatch_permit(&RETAINED_FIRST_RESPONSE_DISPATCH_PERMITS)?;
            let (acked, establish) = match establish_timeout {
                Some(timeout) => {
                    let (acked_tx, acked_rx) = tokio::sync::oneshot::channel();
                    (Some(acked_tx), Some((timeout, acked_rx)))
                }
                None => (None, None),
            };
            let router = self.clone();
            let dispatch = async move {
                router
                    .dispatch_and_finalize::<T, U>(
                        &context,
                        address,
                        instance_info.as_ref(),
                        Some(request),
                        None,
                        PrologueWait::Retained { acked },
                    )
                    .await
            };
            return dispatch_with_first_response_guard(dispatch, guard, permit, establish).await;
        }

        let prologue_wait = match establish_timeout {
            Some(timeout) => PrologueWait::Deadline(timeout),
            None => PrologueWait::Unbounded,
        };
        self.dispatch_and_finalize::<T, U>(
            &context,
            address,
            instance_info.as_ref(),
            Some(request),
            None,
            prologue_wait,
        )
        .await
    }
}

/// Transport seam beneath `PushRouter`: given an already-selected worker (typed
/// request + resolved address), dispatch the final hop and return a typed stream.
/// Selection, occupancy, fault detection, and migration stay in `PushRouter`
/// above the seam; only the transport below it changes. By default a router
/// reaches `TransportType::Direct` instances through the runtime's registered
/// direct dispatch and all others through [`AddressedPushRouter`] (the request
/// plane).
///
/// Impls MUST surface faults as top-level [`crate::error::ErrorType`] variants
/// (`CannotConnect` / `Disconnected` / `ConnectionTimeout` / `ResponseTimeout` /
/// `WorkerOverloaded` / `ResourceExhausted` / `Cancelled`), or
/// `wrap_with_fault_detection`'s
/// report-down / overload / migration won't fire.
///
/// The removal watcher behind `on_instance_removed` / `on_instance_added` is
/// one-per-endpoint, so only one dispatch per endpoint receives them; an impl
/// holding per-instance state must share it per endpoint (the default cleans up
/// shared per-runtime state and notifies every registered direct dispatch, so
/// it is unaffected).
#[async_trait::async_trait]
pub trait StreamingDispatch<T, U>: Send + Sync
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    /// Unary final hop: typed request in, typed response stream out.
    async fn generate(&self, request: SingleIn<AddressedRequest<T>>) -> Result<ManyOut<U>, Error>;

    /// Bidirectional final hop (streaming input).
    async fn generate_bidirectional(
        &self,
        instance: Instance,
        address: String,
        input: ManyIn<T>,
    ) -> Result<ManyOut<U>, Error>;

    /// Release per-instance transport state when discovery removes an instance.
    async fn on_instance_removed(&self, _id: &EndpointInstanceId) {}

    /// Discovery-driven notification when an instance (re)appears — the request
    /// plane clears its tombstone.
    async fn on_instance_added(&self, _id: &EndpointInstanceId) {}
}

// A router built without a dispatch does not call `generate` or
// `generate_bidirectional` here: to save a boxed future per request, its
// default dispatch (`TransportDispatch` in push_router/transport.rs) calls what they
// forward to. Keep them forwarding only: logic added to them would not run
// for those routers. The lifecycle hooks are the ones it calls.
#[async_trait::async_trait]
impl<T, U> StreamingDispatch<T, U> for AddressedPushRouter
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    async fn generate(&self, request: SingleIn<AddressedRequest<T>>) -> Result<ManyOut<U>, Error> {
        // Delegate to the existing `AsyncEngine` impl (still used directly by the
        // KV recovery worker-query path); behavior unchanged.
        <Self as AsyncEngine<SingleIn<AddressedRequest<T>>, ManyOut<U>, Error>>::generate(
            self, request,
        )
        .await
    }

    async fn generate_bidirectional(
        &self,
        instance: Instance,
        address: String,
        input: ManyIn<T>,
    ) -> Result<ManyOut<U>, Error> {
        self.dispatch_bidirectional(instance, address, input).await
    }

    async fn on_instance_removed(&self, id: &EndpointInstanceId) {
        let n = self.cancel_instance_streams(id).await;
        if n > 0 {
            tracing::warn!(
                namespace = %id.namespace,
                component = %id.component,
                endpoint = %id.endpoint,
                instance_id = id.instance_id,
                cancelled = n,
                "Cancelled stream registrations for removed instance (discovery-driven cleanup)"
            );
        }
    }

    async fn on_instance_added(&self, id: &EndpointInstanceId) {
        self.clear_instance_tombstone(id).await;
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AddressedPushRouter, AddressedRequest, CONTROL_MESSAGE_MAX_BYTES, ConnectionInfo,
        FIRST_RESPONSE_GUARD_CONTEXT_KEY, FirstResponseGuard, RequestControlMessage,
        RequestPlaneClient, RequestPlanePayloadCodec, RequestType, ResponseType, TwoPartCodec,
        attach_first_response_guard, build_request_envelope, dispatch_with_first_response_guard,
        payload_codec_for_worker, propagate_first_response_guard, serialize_control_message,
        try_acquire_retained_dispatch_permit,
    };
    use crate::{
        component::{Instance, TransportType},
        engine::AsyncEngine,
        error::{ErrorType, match_error_chain},
        pipeline::{
            AsyncEngineContextProvider, Context, ManyOut, ResponseStream,
            network::{
                egress::unified_client::Headers,
                tcp::{client::TcpClient, server::TcpStreamServer},
            },
        },
        protocols::annotated::Annotated,
    };
    use serde::{Deserialize, Serialize};
    use std::{collections::BTreeMap, sync::Arc, time::Duration};
    use tokio::sync::{Semaphore, oneshot, oneshot::error::TryRecvError};
    use tokio_stream::{StreamExt, wrappers::ReceiverStream};

    struct DropSignal(Option<oneshot::Sender<()>>);

    impl Drop for DropSignal {
        fn drop(&mut self) {
            if let Some(sender) = self.0.take() {
                let _ = sender.send(());
            }
        }
    }

    fn base_control_message(metadata: BTreeMap<String, String>) -> RequestControlMessage {
        RequestControlMessage {
            id: "request-123".to_string(),
            request_type: RequestType::SingleIn,
            response_type: ResponseType::ManyOut,
            payload_codec: RequestPlanePayloadCodec::Json,
            connection_info: ConnectionInfo {
                transport: "tcp".to_string(),
                info: "{}".to_string(),
            },
            metadata,
            frontend_send_ts_ns: None,
            request_stream_connection_info: None,
        }
    }

    #[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
    struct TestRequest {
        value: u64,
    }

    #[tokio::test]
    async fn quic_router_delivers_data_after_successful_wait() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::quic_router_delivers_data_after_successful_wait"
            ),
            &[],
        ) {
            return;
        }

        use super::{
            AddressedPushRouter, AddressedRequest, RequestPlaneClient, quic_response, tcp,
        };
        use crate::pipeline::{AsyncEngine, SingleIn};
        use bytes::Bytes;
        use tokio::sync::mpsc;
        use tokio_util::sync::CancellationToken;

        // Capture the request envelope, but exercise the real router and QUIC response plane.
        struct CaptureRequest(mpsc::Sender<RequestControlMessage>);

        #[async_trait::async_trait]
        impl RequestPlaneClient for CaptureRequest {
            async fn send_request(
                &self,
                _address: String,
                payload: Bytes,
                _headers: super::super::unified_client::Headers,
            ) -> anyhow::Result<Bytes> {
                let message = TwoPartCodec::default().decode_message(payload)?;
                let control = serde_json::from_slice(&message.header)?;
                self.0.send(control).await?;
                Ok(Bytes::new())
            }

            fn transport_name(&self) -> &'static str {
                "test"
            }

            fn is_healthy(&self) -> bool {
                true
            }
        }

        let shutdown = CancellationToken::new();
        let _shutdown_guard = shutdown.clone().drop_guard();
        tokio::time::timeout(Duration::from_secs(10), async {
            let address = "127.0.0.1:0".parse().unwrap();
            let responses =
                quic_response::QuicResponseServer::new(address, address, shutdown).unwrap();
            // The router also needs a TCP request-callback server. Isolate its TLS
            // configuration from tests that change the process-wide environment.
            let callbacks = temp_env::async_with_vars(
                [
                    ("DYN_TCP_TLS_CERT_PATH", None::<&str>),
                    ("DYN_TCP_TLS_KEY_PATH", None),
                    ("DYN_TCP_TLS_CLIENT_CA_CERT_PATH", None),
                ],
                tcp::server::TcpStreamServer::new(
                    tcp::server::ServerOptions::builder()
                        .interface(Some("127.0.0.1".to_string()))
                        .build()
                        .unwrap(),
                ),
            )
            .await
            .unwrap();
            let (request_tx, mut request_rx) = mpsc::channel(1);
            let router = AddressedPushRouter::new_quic(
                Arc::new(CaptureRequest(request_tx)),
                callbacks,
                responses,
            );
            let removed = Instance {
                component: "worker".to_string(),
                endpoint: "generate".to_string(),
                namespace: "default".to_string(),
                instance_id: 42,
                transport: TransportType::Nats("worker.generate".to_string()),
                device_type: None,
                request_plane_codec: None,
            };
            router
                .cancel_instance_streams(&removed.endpoint_instance_id())
                .await;
            let rejected = SingleIn::new(AddressedRequest::with_instance(
                42_u64,
                "test".to_string(),
                removed,
            ));
            let result: anyhow::Result<ManyOut<Annotated<u64>>> = router.generate(rejected).await;
            let error = result.expect_err("tombstoned worker must reject before sending");
            assert!(match_error_chain(
                error.as_ref(),
                &[ErrorType::Disconnected],
                &[]
            ));
            assert!(matches!(
                request_rx.try_recv(),
                Err(mpsc::error::TryRecvError::Empty)
            ));

            let request = SingleIn::new(AddressedRequest::new(42_u64, "test".to_string()));
            let pool = quic_response::QuicResponseClientPool::from_env().unwrap();
            let (response, (mut sender, payload_codec)) =
                tokio::join!(router.generate(request), async {
                    let control = request_rx.recv().await.unwrap();
                    let worker_context =
                        Context::with_id_and_metadata((), control.id, control.metadata);
                    let mut sender = pool
                        .sender(worker_context.context(), control.connection_info)
                        .await
                        .unwrap();
                    sender.send_prologue(None).await.unwrap();
                    (sender, control.payload_codec)
                });

            // Send data only after generate() returns through wait(), so cleanup on
            // success cannot be hidden by data buffered before the handshake finishes.
            let mut response: ManyOut<Annotated<u64>> = response.unwrap();
            // The first item uses QUIC's priority lane; the second uses its bulk lane.
            for value in [1_u64, 2] {
                sender
                    .send(
                        payload_codec
                            .encode(&super::NetworkStreamWrapper {
                                data: Some(Annotated::from_data(value)),
                                complete_final: value == 2,
                            })
                            .unwrap()
                            .into(),
                    )
                    .await
                    .unwrap();
                let item = response
                    .next()
                    .await
                    .expect("QUIC stream ended before delivering data");
                assert!(
                    item.error.is_none(),
                    "unexpected QUIC response error: {:?}",
                    item.error
                );
                assert_eq!(item.data, Some(value));
            }
            sender.finish().await.unwrap();
            assert!(
                response.next().await.is_none(),
                "QUIC stream must end after all data"
            );
        })
        .await
        .expect("QUIC router did not deliver the established response stream");
    }

    #[tokio::test]
    async fn malformed_response_payload_has_backend_protocol_class() {
        for codec in [
            RequestPlanePayloadCodec::Json,
            RequestPlanePayloadCodec::Msgpack,
        ] {
            let (tx, rx) = tokio::sync::mpsc::channel(2);
            let malformed = super::NetworkStreamWrapper {
                data: Some(Annotated::from_data(
                    serde_json::json!({"unexpected": "shape"}),
                )),
                complete_final: false,
            };
            tx.send(codec.encode(&malformed).unwrap().into())
                .await
                .unwrap();
            let complete = super::NetworkStreamWrapper::<Annotated<u64>> {
                data: None,
                complete_final: true,
            };
            tx.send(codec.encode(&complete).unwrap().into())
                .await
                .unwrap();
            drop(tx);

            super::REQUEST_PLANE_INFLIGHT.inc();
            let mut response = super::decode_response_stream::<Annotated<u64>>(
                rx.into(),
                Context::new(()).context(),
                std::time::Instant::now(),
                std::time::Instant::now(),
                super::InflightGuard::new(),
                codec,
            );
            tokio::time::timeout(Duration::from_secs(1), async {
                let error = response.next().await.unwrap().error.unwrap();
                assert_eq!(error.class(), super::ErrorClass::BackendProtocol);
                assert!(response.next().await.is_none());
            })
            .await
            .expect("malformed response and completion must be delivered");
        }
    }

    #[tokio::test]
    async fn velo_transport_error_is_reported_only_for_active_requests() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::velo_transport_error_is_reported_only_for_active_requests"
            ),
            &[("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")],
        ) {
            return;
        }
        let runtime = crate::Runtime::from_current().unwrap();
        let service = runtime.velo_response_service().service().await.unwrap();
        for state in ["active", "stopped", "killed", "complete"] {
            let context = Context::new(()).context();
            let registered = service.register_response(context.clone(), false).unwrap();
            let mut sender = service
                .sender(
                    Context::new(()).context(),
                    registered.connection_info.clone(),
                    None,
                )
                .await
                .unwrap();
            sender.send_prologue(None).await.unwrap();
            let receiver = registered.wait().await.unwrap().unwrap();
            if state == "complete" {
                sender
                    .send(
                        RequestPlanePayloadCodec::Json
                            .encode(&super::NetworkStreamWrapper::<Annotated<u64>> {
                                data: None,
                                complete_final: true,
                            })
                            .unwrap()
                            .into(),
                    )
                    .await
                    .unwrap();
            }
            sender.abort().await.unwrap();
            match state {
                "stopped" => context.stop_generating(),
                "killed" => context.kill(),
                _ => {}
            }
            super::REQUEST_PLANE_INFLIGHT.inc();
            let mut response = super::decode_response_stream::<Annotated<u64>>(
                receiver.rx,
                context,
                std::time::Instant::now(),
                std::time::Instant::now(),
                super::InflightGuard::new(),
                RequestPlanePayloadCodec::Json,
            );
            if state == "active" {
                assert_eq!(
                    response.next().await.unwrap().error.unwrap().error_type(),
                    ErrorType::Disconnected
                );
            }
            assert!(
                response.next().await.is_none(),
                "unexpected error after {state}"
            );
        }
        runtime.velo_response_service().shutdown().await;
    }

    #[test]
    fn legacy_worker_without_codec_metadata_receives_json() {
        let worker = Instance {
            component: "worker".to_string(),
            endpoint: "generate".to_string(),
            namespace: "default".to_string(),
            instance_id: 42,
            transport: TransportType::Nats("worker.generate".to_string()),
            device_type: None,
            request_plane_codec: None,
        };
        let payload_codec = payload_codec_for_worker(Some(&worker));
        assert_eq!(payload_codec, RequestPlanePayloadCodec::Json);

        let request = TestRequest { value: 123 };
        let buffer = build_request_envelope(
            &Context::new(()),
            ConnectionInfo {
                transport: "tcp".to_string(),
                info: "{}".to_string(),
            },
            None,
            Some(&request),
            payload_codec,
        )
        .expect("legacy-worker request envelope should encode");
        let message = TwoPartCodec::default()
            .decode_message(buffer)
            .expect("request envelope should decode");

        let control: RequestControlMessage = serde_json::from_slice(&message.header).unwrap();
        assert_eq!(control.payload_codec, RequestPlanePayloadCodec::Json);
        assert_eq!(
            serde_json::from_slice::<TestRequest>(&message.data).unwrap(),
            request
        );
    }

    #[test]
    fn request_envelope_matches_two_part_wire_bytes() {
        let context = Context::new(());
        let payload = "x".repeat(1024 * 1024);
        let conn = || ConnectionInfo {
            transport: "tcp".to_string(),
            info: "{}".to_string(),
        };
        for codec in [
            RequestPlanePayloadCodec::Json,
            RequestPlanePayloadCodec::Msgpack,
        ] {
            for request in [Some(&payload), None] {
                let many_in = request.is_none();
                let frame =
                    build_request_envelope(&context, conn(), many_in.then(conn), request, codec)
                        .unwrap();
                let mut control = base_control_message(context.metadata().clone());
                control.id = context.id().to_string();
                control.connection_info = conn();
                control.payload_codec = codec;
                if many_in {
                    control.request_type = RequestType::ManyIn;
                    control.request_stream_connection_info = Some(conn());
                }
                let header = serialize_control_message(&control).unwrap();
                let body = request
                    .map(|r| codec.encode(r).unwrap())
                    .unwrap_or_default();
                // Both encoders share the prefix writer, so check the wire layout independently.
                assert_eq!(&frame[..8], &(header.len() as u64).to_be_bytes());
                assert_eq!(&frame[8..16], &(body.len() as u64).to_be_bytes());
                let (wire_header, wire_body) = frame[24..].split_at(header.len());
                assert_eq!(wire_header, header.as_slice());
                assert_eq!(wire_body, body.as_slice());
                let checksum = if cfg!(debug_assertions) {
                    xxhash_rust::xxh3::xxh3_64(&frame[24..])
                } else {
                    0
                };
                assert_eq!(&frame[16..24], &checksum.to_be_bytes());
            }
        }
    }

    #[test]
    fn serialize_control_message_succeeds_under_limit() {
        let mut metadata = BTreeMap::new();
        metadata.insert("x-tiny-blob".to_string(), "alpha".to_string());

        let ctrl = serialize_control_message(&base_control_message(metadata))
            .expect("control message should serialize under the limit");
        assert!(ctrl.len() <= CONTROL_MESSAGE_MAX_BYTES);
    }

    #[test]
    fn serialize_control_message_errors_over_limit() {
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "x-large-blob".to_string(),
            "x".repeat(CONTROL_MESSAGE_MAX_BYTES),
        );

        let err = serialize_control_message(&base_control_message(metadata))
            .expect_err("oversized control message should fail")
            .to_string();
        assert!(err.contains("request control message too large"));
        assert!(err.contains(&CONTROL_MESSAGE_MAX_BYTES.to_string()));
    }

    #[test]
    fn propagated_first_response_guard_is_taken_once() {
        let (guard_dropped_tx, mut guard_dropped_rx) = oneshot::channel();
        let mut source_context = Context::new(());
        attach_first_response_guard(
            &mut source_context,
            Arc::new(DropSignal(Some(guard_dropped_tx))),
        );
        let mut derived_context = Context::new(());
        propagate_first_response_guard(&source_context, &mut derived_context).unwrap();

        let source_guard = source_context
            .get::<FirstResponseGuard>(FIRST_RESPONSE_GUARD_CONTEXT_KEY)
            .unwrap();
        let derived_guard = derived_context
            .get::<FirstResponseGuard>(FIRST_RESPONSE_GUARD_CONTEXT_KEY)
            .unwrap();
        let retained = derived_guard.take().expect("derived context should win");
        assert!(source_guard.take().is_none());

        drop(retained);
        assert_eq!(guard_dropped_rx.try_recv(), Ok(()));
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Dispatch {
        Ordinary,
        Deferred,
        Retained,
    }

    #[rstest::rstest]
    #[case::ordinary(Dispatch::Ordinary)]
    #[case::caller_owned(Dispatch::Deferred)]
    #[case::retained(Dispatch::Retained)]
    #[tokio::test]
    async fn cancellation_during_response_setup(#[case] dispatch: Dispatch) {
        #[derive(Serialize)]
        struct SignalsDrop {
            value: u64,
            #[serde(skip)]
            _dropped: DropSignal,
        }

        struct CapturingClient(tokio::sync::mpsc::Sender<ConnectionInfo>);

        #[async_trait::async_trait]
        impl RequestPlaneClient for CapturingClient {
            async fn send_request(
                &self,
                _address: String,
                payload: bytes::Bytes,
                _headers: Headers,
            ) -> anyhow::Result<bytes::Bytes> {
                let message = TwoPartCodec::default().decode_message(payload)?;
                let control: RequestControlMessage = serde_json::from_slice(&message.header)?;
                self.0.send(control.connection_info).await?;
                Ok(bytes::Bytes::new())
            }

            fn transport_name(&self) -> &'static str {
                "capturing"
            }

            fn is_healthy(&self) -> bool {
                true
            }
        }

        temp_env::async_with_vars(
            [
                ("DYN_TCP_RESPONSE_STREAM_HOST", Some("127.0.0.1")),
                ("DYN_VELO_RESPONSE_TRANSPORT", Some("tcp")),
                ("DYN_TCP_TLS_CERT_PATH", None::<&str>),
                ("DYN_TCP_TLS_KEY_PATH", None),
                ("DYN_TCP_TLS_CLIENT_CA_CERT_PATH", None),
                ("DYN_TCP_TLS_CA_CERT_PATH", None),
                ("DYN_TCP_TLS_INSECURE", None),
                ("DYN_TCP_TLS_CLIENT_CERT_PATH", None),
                ("DYN_TCP_TLS_CLIENT_KEY_PATH", None),
            ],
            async {
                tokio::time::timeout(Duration::from_secs(5), async {
                    let runtime = crate::Runtime::from_current().unwrap();
                    for velo in [false, true] {
                        let service = if velo {
                            Some(runtime.velo_response_service().service().await.unwrap())
                        } else {
                            None
                        };
                        let server = TcpStreamServer::new(
                            TcpStreamServer::options_builder()
                                .interface(Some("127.0.0.1".to_string()))
                                .build()
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                        let (connection_tx, mut connection_rx) = tokio::sync::mpsc::channel(1);
                        let client = Arc::new(CapturingClient(connection_tx));
                        let router = if let Some(service) = &service {
                            Arc::new(AddressedPushRouter {
                                req_client: client,
                                request_callbacks: server,
                                responses: super::ResponseServer::Registered(service.clone()),
                            })
                        } else {
                            AddressedPushRouter::new(client, server).unwrap()
                        };
                        let (request_dropped_tx, mut request_dropped_rx) = oneshot::channel();
                        let mut request = Context::new(AddressedRequest::new(
                            SignalsDrop {
                                value: 1,
                                _dropped: DropSignal(Some(request_dropped_tx)),
                            },
                            "worker".into(),
                        ));
                        let mut guard_dropped = if dispatch == Dispatch::Retained {
                            let (tx, rx) = oneshot::channel();
                            attach_first_response_guard(
                                &mut request,
                                Arc::new(DropSignal(Some(tx))),
                            );
                            Some(rx)
                        } else {
                            if dispatch == Dispatch::Deferred {
                                super::defer_cancellation_until_prologue(&mut request);
                            }
                            None
                        };
                        let context = request.context();
                        let generation = tokio::spawn(async move {
                            let response: ManyOut<Annotated<u64>> =
                                router.generate(request).await?;
                            Ok::<_, anyhow::Error>(response)
                        });
                        let connection_info = connection_rx.recv().await.unwrap();
                        // The frame is sent: the typed request is gone, the guard is not.
                        assert_eq!(request_dropped_rx.try_recv(), Ok(()));
                        if let Some(rx) = &mut guard_dropped {
                            assert_eq!(rx.try_recv(), Err(TryRecvError::Empty));
                        }
                        let worker_context = Context::with_id_and_metadata(
                            (),
                            context.id().to_string(),
                            Default::default(),
                        )
                        .context();
                        let (mut tcp_sender, mut velo_sender) = if let Some(service) = service {
                            (
                                None,
                                Some(
                                    service
                                        .sender(worker_context.clone(), connection_info, None)
                                        .await
                                        .unwrap(),
                                ),
                            )
                        } else {
                            (
                                Some(
                                    TcpClient::create_response_stream(
                                        worker_context.clone(),
                                        connection_info,
                                        None,
                                    )
                                    .await
                                    .unwrap(),
                                ),
                                None,
                            )
                        };

                        if dispatch == Dispatch::Ordinary {
                            context.kill();
                            worker_context.killed().await;
                            let mut response = generation.await.unwrap().unwrap();
                            assert!(response.next().await.is_none());
                            continue;
                        }

                        for kill in [false, true] {
                            if kill {
                                context.kill();
                            } else {
                                context.stop_generating();
                            }
                            tokio::time::pause();
                            tokio::time::advance(Duration::from_millis(100)).await;
                            tokio::time::resume();
                            assert!(!worker_context.is_stopped());
                            if let Some(rx) = &mut guard_dropped {
                                assert_eq!(rx.try_recv(), Err(TryRecvError::Empty));
                            }
                            assert!(!generation.is_finished());
                        }

                        let Some(guard_dropped_rx) = guard_dropped else {
                            // Expiring the caller's budget must tear down a pending
                            // registration even while the worker withholds its prologue.
                            generation.abort();
                            assert!(generation.await.unwrap_err().is_cancelled());
                            worker_context.killed().await;
                            continue;
                        };

                        if let Some(sender) = &mut tcp_sender {
                            sender
                                .send_prologue(Some("worker setup failed".into()))
                                .await
                                .unwrap();
                        } else {
                            velo_sender
                                .as_mut()
                                .unwrap()
                                .send_prologue(Some(
                                    crate::pipeline::network::StreamPrologueError::from_message(
                                        "worker setup failed",
                                    ),
                                ))
                                .await
                                .unwrap();
                        }
                        let mut response = generation.await.unwrap().unwrap();
                        assert!(response.context().is_killed());
                        assert!(response.next().await.is_none());
                        guard_dropped_rx.await.unwrap();
                    }
                    runtime.velo_response_service().shutdown().await;
                })
                .await
                .expect("dispatch did not release its response registration");
            },
        )
        .await;
    }

    #[tokio::test]
    async fn first_response_guard_outlives_cancelled_dispatch_waiter() {
        let (raw_tx, raw_rx) = tokio::sync::mpsc::channel(1);
        let response_context = Context::new(()).context();
        let (dispatch_started_tx, dispatch_started_rx) = oneshot::channel();
        let (release_dispatch_tx, release_dispatch_rx) = oneshot::channel();
        let (guard_dropped_tx, mut guard_dropped_rx) = oneshot::channel();
        let mut source_context = Context::new(());
        attach_first_response_guard(
            &mut source_context,
            Arc::new(DropSignal(Some(guard_dropped_tx))),
        );
        let mut derived_context = Context::new(());
        propagate_first_response_guard(&source_context, &mut derived_context).unwrap();
        let guard = derived_context
            .get::<FirstResponseGuard>(FIRST_RESPONSE_GUARD_CONTEXT_KEY)
            .unwrap()
            .take()
            .unwrap();
        drop(source_context);
        drop(derived_context);
        let permits = Arc::new(Semaphore::new(1));
        let permit = try_acquire_retained_dispatch_permit(&permits).unwrap();

        let waiter = tokio::spawn(dispatch_with_first_response_guard(
            async move {
                let _ = dispatch_started_tx.send(());
                let _ = release_dispatch_rx.await;
                let response: ManyOut<Annotated<u64>> =
                    ResponseStream::new(Box::pin(ReceiverStream::new(raw_rx)), response_context);
                Ok(response)
            },
            guard,
            permit,
            None,
        ));

        dispatch_started_rx.await.unwrap();
        waiter.abort();
        let _ = waiter.await;
        assert_eq!(guard_dropped_rx.try_recv(), Err(TryRecvError::Empty));
        let error = try_acquire_retained_dispatch_permit(&permits).unwrap_err();
        assert!(match_error_chain(
            error.as_ref(),
            &[ErrorType::ResourceExhausted],
            &[],
        ));

        release_dispatch_tx.send(()).unwrap();
        raw_tx.send(Annotated::from_data(1_u64)).await.unwrap();
        tokio::time::timeout(Duration::from_secs(1), guard_dropped_rx)
            .await
            .expect("source guard was not released after the first worker response")
            .unwrap();
        let released_permit = tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if let Ok(permit) = try_acquire_retained_dispatch_permit(&permits) {
                    break permit;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("retained dispatch permit was not released");
        drop(released_permit);
    }

    /// The retained deadline starts at the ACK. On expiry the caller gets a
    /// `ResponseTimeout` while the detached dispatch keeps its guard and permit
    /// until the worker's first response.
    #[tokio::test]
    async fn retained_establish_timeout_starts_at_ack_and_keeps_guard() {
        let (raw_tx, raw_rx) = tokio::sync::mpsc::channel(1);
        let response_context = Context::new(()).context();
        let (acked_tx, acked_rx) = oneshot::channel();
        let (ack_tx, ack_rx) = oneshot::channel::<()>();
        let (release_dispatch_tx, release_dispatch_rx) = oneshot::channel::<()>();
        let (guard_dropped_tx, mut guard_dropped_rx) = oneshot::channel();
        let permits = Arc::new(Semaphore::new(1));
        let permit = try_acquire_retained_dispatch_permit(&permits).unwrap();
        let timeout = Duration::from_millis(100);

        let mut waiter = tokio::spawn(dispatch_with_first_response_guard(
            async move {
                let _ = ack_rx.await;
                let _ = acked_tx.send(());
                let _ = release_dispatch_rx.await;
                let response: ManyOut<Annotated<u64>> =
                    ResponseStream::new(Box::pin(ReceiverStream::new(raw_rx)), response_context);
                Ok(response)
            },
            Arc::new(DropSignal(Some(guard_dropped_tx))),
            permit,
            Some((timeout, acked_rx)),
        ));

        assert!(
            tokio::time::timeout(timeout * 3, &mut waiter)
                .await
                .is_err(),
            "time before the ACK must not count against the establish timeout"
        );

        ack_tx.send(()).unwrap();
        let error = tokio::time::timeout(Duration::from_secs(5), waiter)
            .await
            .expect("waiter did not time out after the ACK")
            .unwrap()
            .expect_err("dispatch without a response stream must time out");
        assert!(
            match_error_chain(error.as_ref(), &[ErrorType::ResponseTimeout], &[]),
            "expected ResponseTimeout, got: {error}"
        );
        assert_eq!(guard_dropped_rx.try_recv(), Err(TryRecvError::Empty));
        assert!(try_acquire_retained_dispatch_permit(&permits).is_err());

        release_dispatch_tx.send(()).unwrap();
        raw_tx.send(Annotated::from_data(1_u64)).await.unwrap();
        tokio::time::timeout(Duration::from_secs(1), guard_dropped_rx)
            .await
            .expect("guard was not released after the first worker response")
            .unwrap();
    }

    /// A retained dispatch that fails before the ACK reports its own error,
    /// not a response timeout.
    #[tokio::test]
    async fn retained_establish_timeout_passes_through_pre_ack_error() {
        let (acked_tx, acked_rx) = oneshot::channel::<()>();
        let permits = Arc::new(Semaphore::new(1));
        let permit = try_acquire_retained_dispatch_permit(&permits).unwrap();
        let (guard_dropped_tx, _guard_dropped_rx) = oneshot::channel();

        let error = tokio::time::timeout(
            Duration::from_secs(5),
            dispatch_with_first_response_guard::<_, Annotated<u64>>(
                async move {
                    drop(acked_tx);
                    Err(anyhow::anyhow!(
                        crate::error::DynamoError::builder()
                            .error_type(ErrorType::ConnectionTimeout)
                            .message("request plane send timed out")
                            .build()
                    ))
                },
                Arc::new(DropSignal(Some(guard_dropped_tx))),
                permit,
                Some((Duration::from_millis(50), acked_rx)),
            ),
        )
        .await
        .expect("waiter must resolve with the dispatch error")
        .expect_err("dispatch error must propagate");
        assert!(
            match_error_chain(error.as_ref(), &[ErrorType::ConnectionTimeout], &[]),
            "expected the dispatch error, got: {error}"
        );
        assert!(
            !match_error_chain(error.as_ref(), &[ErrorType::ResponseTimeout], &[]),
            "a pre-ACK failure must not be reported as a response timeout"
        );
    }

    #[tokio::test]
    async fn dropping_handed_off_tail_closes_upstream() {
        let (raw_tx, raw_rx) = tokio::sync::mpsc::channel(1);
        let response_context = Context::new(()).context();
        let (guard_dropped_tx, guard_dropped_rx) = oneshot::channel();
        let permits = Arc::new(Semaphore::new(1));
        let permit = try_acquire_retained_dispatch_permit(&permits).unwrap();
        let mut response = dispatch_with_first_response_guard(
            async move {
                let response: ManyOut<Annotated<u64>> =
                    ResponseStream::new(Box::pin(ReceiverStream::new(raw_rx)), response_context);
                Ok(response)
            },
            Arc::new(DropSignal(Some(guard_dropped_tx))),
            permit,
            None,
        )
        .await
        .unwrap();

        raw_tx.send(Annotated::from_data(1_u64)).await.unwrap();
        assert_eq!(response.next().await.unwrap().data, Some(1));
        tokio::time::timeout(Duration::from_secs(1), guard_dropped_rx)
            .await
            .expect("source guard was not released after the first worker response")
            .unwrap();

        drop(response);
        tokio::time::timeout(Duration::from_secs(1), raw_tx.closed())
            .await
            .expect("dropping the caller stream did not close the upstream tail");
    }
}
