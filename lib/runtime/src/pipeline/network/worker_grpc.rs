// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Internal server-streaming transport for already-addressed worker calls.

use std::{collections::HashMap, pin::Pin, sync::Arc, time::Duration};

use anyhow::{Context as _, Result, ensure};
use dynamo_transports::config::env_config::{DEFAULT_MAX_MESSAGE_SIZE, max_request_size};
use futures::{Stream, StreamExt};
use parking_lot::Mutex;
use serde::{Serialize, de::DeserializeOwned};
use tokio::{net::TcpListener, sync::mpsc};
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tokio_util::sync::CancellationToken;
use tonic::{
    Code, Request, Response, Status,
    metadata::{MetadataMap, MetadataValue},
    transport::{Channel, ClientTlsConfig, Endpoint, Server},
};
use tracing::Instrument;

use crate::{
    component::Instance,
    discovery::EndpointInstanceId,
    engine::{AsyncEngineContext, AsyncEngineContextProvider, Data},
    error::{BackendError, DynamoError, ErrorType},
    logging::{inject_trace_headers_into_map, make_handle_payload_span_from_tcp_headers},
    pipeline::{Context, ManyIn, ManyOut, ResponseStream, ServiceEngine, SingleIn},
    protocols::{annotated::Annotated, maybe_error::MaybeError},
};

use super::{
    IngressPayloadAdapter, NetworkStreamWrapper, RequestPlanePayloadCodec,
    egress::addressed_router::{
        AddressedRequest, StreamingDispatch, dispatch_retaining_first_response,
        take_first_response_guard,
    },
};

mod proto {
    tonic::include_proto!("dynamo.worker.v1");
}

use proto::{
    GenerateRequest, GenerateResponse,
    worker_client::WorkerClient,
    worker_server::{Worker, WorkerServer},
};

/// Carries the frontend-selected endpoint, including its runtime namespace and instance ID.
pub const WORKER_TARGET_HEADER: &str = "x-dynamo-worker-target";
const WORKER_ERROR_TRAILER: &str = "x-dynamo-worker-error-bin";
const TRACE_HEADERS: [&str; 3] = ["traceparent", "tracestate", "x-request-id"];

/// gRPC dispatch through a gateway. Every request names exactly one previously selected worker.
#[derive(Clone, Debug)]
pub struct GatewayGrpcDispatch {
    client: WorkerClient<Channel>,
    active_calls: ActiveCalls,
}

impl GatewayGrpcDispatch {
    /// Create a lazy connection to the gateway. Call this inside a Tokio runtime.
    pub fn new(url: String) -> Result<Self> {
        let url = url::Url::parse(&url).context("invalid worker gateway URL")?;
        ensure!(
            matches!(url.scheme(), "http" | "https")
                && url.host().is_some()
                && url.username().is_empty()
                && url.password().is_none()
                && url.path() == "/"
                && url.query().is_none()
                && url.fragment().is_none(),
            "worker gateway URL must be an HTTP(S) origin"
        );
        let mut endpoint =
            Endpoint::from_shared(url.to_string())?.connect_timeout(Duration::from_secs(10));
        if url.scheme() == "https" {
            endpoint = endpoint.tls_config(ClientTlsConfig::new().with_native_roots())?;
        }
        let max_size = max_request_size().map_or(DEFAULT_MAX_MESSAGE_SIZE, |limit| limit.get());
        let client = WorkerClient::new(endpoint.connect_lazy())
            .max_decoding_message_size(max_size)
            .max_encoding_message_size(max_size);
        Ok(Self {
            client,
            active_calls: ActiveCalls::default(),
        })
    }

    async fn dispatch<U>(
        mut self,
        request: Request<GenerateRequest>,
        context: Arc<dyn AsyncEngineContext>,
        active_call: ActiveCall,
        retain_until_first: bool,
    ) -> Result<ManyOut<U>>
    where
        U: Data + DeserializeOwned + MaybeError,
    {
        let call = self.client.generate(request);
        let response = if retain_until_first {
            call.await
        } else {
            tokio::select! {
                biased;
                _ = active_call.removed.cancelled() => return Err(worker_removed().into()),
                result = call => result,
                _ = context.stopped() => return Err(cancelled().into()),
            }
        };
        let incoming = response
            .map_err(|status| {
                if active_call.removed.is_cancelled() {
                    worker_removed()
                } else {
                    dispatch_error(status)
                }
            })?
            .into_inner();
        let (sender, receiver) = mpsc::channel(1);
        tokio::spawn(
            forward_responses(
                incoming,
                sender,
                context.clone(),
                active_call,
                retain_until_first,
            )
            .in_current_span(),
        );

        Ok(ResponseStream::new(
            Box::pin(ReceiverStream::new(receiver)),
            context,
        ))
    }
}

async fn forward_responses<U: Data + DeserializeOwned + MaybeError>(
    mut incoming: tonic::Streaming<GenerateResponse>,
    sender: mpsc::Sender<U>,
    context: Arc<dyn AsyncEngineContext>,
    active_call: ActiveCall,
    retain_until_first: bool,
) {
    let result = async {
        if retain_until_first {
            // A local cancellation cannot release the first-response guard
            // while the peer can still read its retained data.
            let first = read_frame(&mut incoming).await;
            if active_call.removed.is_cancelled() {
                return Err(worker_removed());
            }
            let Some(frame) = first? else {
                return Ok(());
            };
            if sender.send(frame).await.is_err() {
                return Ok(());
            }
        }

        tokio::select! {
            biased;
            _ = sender.closed() => Ok(()),
            _ = context.stopped() => Ok(()),
            _ = active_call.removed.cancelled() => Err(worker_removed()),
            result = async {
                // Reserve capacity before reading so slow consumers backpressure the peer.
                while let Ok(permit) = sender.reserve().await {
                    let Some(frame) = read_frame(&mut incoming).await? else {
                        break;
                    };
                    permit.send(frame);
                }
                Ok(())
            } => result,
        }
    }
    .await;

    // Close the wire stream even when the consumer is blocked on a buffered frame.
    drop(incoming);
    drop(active_call);
    if let Err(error) = result {
        let _ = sender.send(U::from_err(error)).await;
    }
}

async fn read_frame<U: DeserializeOwned>(
    incoming: &mut tonic::Streaming<GenerateResponse>,
) -> Result<Option<U>, DynamoError> {
    incoming
        .message()
        .await
        .map_err(dispatch_error)?
        .map(|frame| {
            let decoded: NetworkStreamWrapper<U> = serde_json::from_slice(&frame.payload)
                .map_err(|error| DynamoError::msg(format!("decode worker gRPC output: {error}")))?;
            decoded
                .data
                .ok_or_else(|| DynamoError::msg("worker gRPC response is missing its payload"))
        })
        .transpose()
}

#[derive(Clone, Debug, Default)]
struct ActiveCalls {
    endpoints: Arc<Mutex<HashMap<EndpointInstanceId, CallGroup>>>,
}

#[derive(Debug, Default)]
struct CallGroup {
    removed: Arc<CancellationToken>,
    count: usize,
}

impl ActiveCalls {
    fn register(&self, id: EndpointInstanceId) -> ActiveCall {
        let mut endpoints = self.endpoints.lock();
        let group = endpoints.entry(id.clone()).or_default();
        group.count += 1;
        ActiveCall {
            registry: self.clone(),
            id,
            removed: group.removed.clone(),
        }
    }

    fn remove(&self, id: &EndpointInstanceId) {
        let group = self.endpoints.lock().remove(id);
        if let Some(group) = group {
            group.removed.cancel();
        }
    }
}

struct ActiveCall {
    registry: ActiveCalls,
    id: EndpointInstanceId,
    removed: Arc<CancellationToken>,
}

impl Drop for ActiveCall {
    fn drop(&mut self) {
        let mut endpoints = self.registry.endpoints.lock();
        let Some(group) = endpoints.get_mut(&self.id) else {
            return;
        };
        // A new call on the same ID may have registered since the old group was removed.
        if !Arc::ptr_eq(&group.removed, &self.removed) {
            return;
        }
        group.count -= 1;
        if group.count == 0 {
            endpoints.remove(&self.id);
        }
    }
}

#[async_trait::async_trait]
impl<T, U> StreamingDispatch<T, U> for GatewayGrpcDispatch
where
    T: Data + Serialize,
    U: Data + DeserializeOwned + MaybeError,
{
    async fn generate(&self, request: SingleIn<AddressedRequest<T>>) -> Result<ManyOut<U>> {
        let (addressed, context) = request.into_parts();
        let (payload, _, instance) = addressed.into_parts();
        let instance = instance
            .context("gateway gRPC dispatch requires an endpoint instance")?
            .endpoint_instance_id();
        let mut request = Request::new(GenerateRequest {
            request_id: context.id().to_owned(),
            context_metadata: context.metadata().clone(),
            payload: serde_json::to_vec(&payload)?.into(),
        });
        request
            .metadata_mut()
            .insert(WORKER_TARGET_HEADER, instance.to_path().parse()?);

        let mut trace_headers = HashMap::new();
        inject_trace_headers_into_map(&mut trace_headers);
        for key in TRACE_HEADERS {
            if let Some(value) = trace_headers.get(key).and_then(|value| value.parse().ok()) {
                request.metadata_mut().insert(key, value);
            }
        }

        let engine_context = context.context();
        let active_call = self.active_calls.register(instance);
        if let Some(guard) = take_first_response_guard(&context)? {
            let dispatch = self
                .clone()
                .dispatch(request, engine_context, active_call, true);
            return dispatch_retaining_first_response(dispatch, guard).await;
        }
        self.clone()
            .dispatch(request, engine_context, active_call, false)
            .await
    }

    async fn generate_bidirectional(
        &self,
        _instance: Instance,
        _address: String,
        _input: ManyIn<T>,
    ) -> Result<ManyOut<U>> {
        Err(DynamoError::builder()
            .error_type(ErrorType::InvalidArgument)
            .message("gateway gRPC dispatch supports unary worker input only")
            .build()
            .into())
    }

    fn attribute_inactivity_timeout_to_worker(&self) -> bool {
        false
    }

    async fn on_instance_removed(&self, id: &EndpointInstanceId) {
        self.active_calls.remove(id);
    }
}

struct WorkerIngress<T: Data, U: Data, A> {
    instance: EndpointInstanceId,
    target: String,
    engine: ServiceEngine<SingleIn<T>, ManyOut<U>>,
    adapter: Arc<A>,
}

#[tonic::async_trait]
impl<T, U, A> Worker for WorkerIngress<T, U, A>
where
    T: Data,
    U: Data,
    A: IngressPayloadAdapter<T, U>,
{
    type GenerateStream = Pin<Box<dyn Stream<Item = Result<GenerateResponse, Status>> + Send>>;

    async fn generate(
        &self,
        request: Request<GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        let values = request.metadata().get_all(WORKER_TARGET_HEADER);
        let mut targets = values.iter();
        let target = targets.next().and_then(|value| value.to_str().ok());
        if target != Some(self.target.as_str()) || targets.next().is_some() {
            return Err(Status::failed_precondition(
                "worker target did not match this endpoint",
            ));
        }

        let mut trace_headers = HashMap::new();
        for key in TRACE_HEADERS {
            if let Some(value) = request
                .metadata()
                .get(key)
                .and_then(|value| value.to_str().ok())
            {
                trace_headers.insert(key.to_owned(), value.to_owned());
            }
        }
        let request = request.into_inner();
        trace_headers.insert("request-id".to_owned(), request.request_id.clone());
        let span = make_handle_payload_span_from_tcp_headers(
            &trace_headers,
            &self.instance.component,
            &self.instance.endpoint,
            &self.instance.namespace,
            self.instance.instance_id,
        );

        if request.request_id.is_empty() {
            return Err(Status::invalid_argument("worker request ID is missing"));
        }
        let payload = self
            .adapter
            .decode_request(RequestPlanePayloadCodec::Json, request.payload)
            .await
            .map_err(|error| {
                Status::invalid_argument(format!("invalid worker request: {error}"))
            })?;
        let context =
            Context::with_id_and_metadata(payload, request.request_id, request.context_metadata);
        let stop_on_drop = StopOnDrop(Some(context.context()));
        let mut output = self
            .engine
            .generate(context)
            .instrument(span.clone())
            .await
            .map_err(|error| {
                let error = error
                    .chain()
                    .find_map(|cause| cause.downcast_ref::<DynamoError>())
                    .cloned()
                    .unwrap_or_else(|| DynamoError::from(error.as_ref()));
                worker_status(&error)
            })?;

        let adapter = self.adapter.clone();
        let frames = async_stream::try_stream! {
            let mut stop_on_drop = stop_on_drop;
            while let Some(item) = output.next().instrument(span.clone()).await {
                let frame = adapter.encode_response(RequestPlanePayloadCodec::Json, Some(item), false)
                    .await
                    .map_err(|error| Status::internal(format!("encode worker output: {error}")))?;
                if frame.is_error {
                    let decoded: NetworkStreamWrapper<Annotated<serde_json::Value>> =
                        serde_json::from_slice(&frame.bytes)
                            .map_err(|error| Status::internal(format!("decode worker error: {error}")))?;
                    if let Some(error) = decoded.data.and_then(|item| item.err()) {
                        Err(worker_status(&error))?;
                    }
                }
                yield GenerateResponse { payload: frame.bytes };
                if frame.stop_stream {
                    break;
                }
            }
            stop_on_drop.0.take();
        };
        Ok(Response::new(Box::pin(frames)))
    }
}

/// Signal the worker context when an RPC is dropped during setup or response streaming.
struct StopOnDrop(Option<Arc<dyn AsyncEngineContext>>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        if let Some(context) = self.0.take() {
            context.stop_generating();
        }
    }
}

/// Serve the already-registered engine on an explicitly enabled internal worker listener.
pub async fn serve_worker_grpc<T, U, A>(
    listener: TcpListener,
    instance: EndpointInstanceId,
    engine: ServiceEngine<SingleIn<T>, ManyOut<U>>,
    adapter: A,
    shutdown: CancellationToken,
) -> Result<()>
where
    T: Data,
    U: Data,
    A: IngressPayloadAdapter<T, U>,
{
    let target = instance.to_path();
    let max_size = max_request_size().map_or(DEFAULT_MAX_MESSAGE_SIZE, |limit| limit.get());
    let service = WorkerServer::new(WorkerIngress {
        instance,
        target,
        engine,
        adapter: Arc::new(adapter),
    })
    .max_decoding_message_size(max_size)
    .max_encoding_message_size(max_size);
    Server::builder()
        .add_service(service)
        .serve_with_incoming_shutdown(TcpListenerStream::new(listener), shutdown.cancelled_owned())
        .await?;
    Ok(())
}

fn cancelled() -> DynamoError {
    DynamoError::builder()
        .error_type(ErrorType::Cancelled)
        .message("worker gRPC call cancelled")
        .build()
}

fn worker_removed() -> DynamoError {
    DynamoError::builder()
        .error_type(ErrorType::Disconnected)
        .message("worker endpoint was removed from discovery during gRPC dispatch")
        .build()
}

fn worker_status(error: &DynamoError) -> Status {
    let code = match error.error_type() {
        ErrorType::InvalidArgument | ErrorType::Backend(BackendError::InvalidArgument) => {
            Code::InvalidArgument
        }
        ErrorType::WorkerOverloaded | ErrorType::ResourceExhausted => Code::ResourceExhausted,
        ErrorType::Cancelled | ErrorType::Backend(BackendError::Cancelled) => Code::Cancelled,
        ErrorType::ConnectionTimeout | ErrorType::ResponseTimeout => Code::DeadlineExceeded,
        ErrorType::CannotConnect | ErrorType::Disconnected | ErrorType::Unavailable => {
            Code::Unavailable
        }
        _ => Code::Internal,
    };
    let mut metadata = MetadataMap::new();
    if let Ok(bytes) = serde_json::to_vec(error) {
        metadata.insert_bin(WORKER_ERROR_TRAILER, MetadataValue::from_bytes(&bytes));
    }
    Status::with_metadata(code, error.message(), metadata)
}

fn dispatch_error(status: Status) -> DynamoError {
    if let Some(error) = status
        .metadata()
        .get_bin(WORKER_ERROR_TRAILER)
        .and_then(|value| value.to_bytes().ok())
        .and_then(|bytes| serde_json::from_slice::<DynamoError>(&bytes).ok())
    {
        return error;
    }
    // A bare gRPC status can originate in the gateway or EPP. It is not
    // evidence against the selected worker and must not quarantine it.
    DynamoError::builder()
        .error_type(ErrorType::Unavailable)
        .message(format!("worker gRPC transport returned {status}"))
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{component::TransportType, engine::AsyncEngine};
    use serde_json::{Value, json};
    use std::{
        collections::BTreeMap,
        sync::atomic::{AtomicUsize, Ordering},
    };
    use tokio::{sync::Notify, task::JoinHandle, time::timeout};

    #[derive(Default)]
    struct MockEngine {
        calls: AtomicUsize,
        stopped: Arc<Notify>,
    }

    #[async_trait::async_trait]
    impl AsyncEngine<SingleIn<Value>, ManyOut<Annotated<Value>>, anyhow::Error> for MockEngine {
        async fn generate(&self, request: SingleIn<Value>) -> Result<ManyOut<Annotated<Value>>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let mode = request.content()["mode"]
                .as_str()
                .unwrap_or_default()
                .to_owned();
            if mode == "reject" {
                return Err(DynamoError::builder()
                    .error_type(ErrorType::WorkerOverloaded)
                    .message("engine busy")
                    .build()
                    .into());
            }

            let first = json!({
                "request_id": request.id(),
                "tenant": request.metadata().get("tenant"),
                "payload": request.content(),
            });
            let context = request.context();
            if mode == "wait" {
                let context = context.clone();
                let stopped = self.stopped.clone();
                tokio::spawn(async move {
                    context.stopped().await;
                    stopped.notify_one();
                });
            }
            let output = async_stream::stream! {
                yield Annotated::from_data(first);
                match mode.as_str() {
                    "wait" => std::future::pending::<()>().await,
                    "late-error" => yield Annotated::from_err(
                        DynamoError::builder()
                            .error_type(ErrorType::Backend(BackendError::Disconnected))
                            .message("engine disconnected")
                            .build(),
                    ),
                    _ => yield Annotated::from_data(json!("finished")),
                }
            };
            Ok(ResponseStream::new(Box::pin(output), context))
        }
    }

    struct WorkerFixture {
        instance: Instance,
        dispatch: GatewayGrpcDispatch,
        engine: Arc<MockEngine>,
        shutdown: CancellationToken,
        server: JoinHandle<Result<()>>,
    }

    impl WorkerFixture {
        async fn start() -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let instance = Instance {
                namespace: "revision-1".to_owned(),
                component: "prefill".to_owned(),
                endpoint: "generate".to_owned(),
                instance_id: 0x11,
                transport: TransportType::Tcp("unused-native-address".to_owned()),
                device_type: None,
                request_plane_codec: None,
            };
            let engine = Arc::new(MockEngine::default());
            let shutdown = CancellationToken::new();
            let server = tokio::spawn(serve_worker_grpc(
                listener,
                instance.endpoint_instance_id(),
                engine.clone(),
                super::super::SerdeIngressPayloadAdapter,
                shutdown.clone(),
            ));

            Self {
                instance,
                dispatch: GatewayGrpcDispatch::new(format!("http://{address}")).unwrap(),
                engine,
                shutdown,
                server,
            }
        }

        async fn generate(
            &self,
            instance: Instance,
            mode: &str,
        ) -> Result<ManyOut<Annotated<Value>>> {
            let request = AddressedRequest::for_instance(json!({"mode": mode}), instance);
            let request = Context::with_id_and_metadata(
                request,
                "abc-123".to_owned(),
                BTreeMap::from([("tenant".to_owned(), "test".to_owned())]),
            );
            timeout(Duration::from_secs(5), self.dispatch.generate(request)).await?
        }

        async fn shutdown(self) {
            self.shutdown.cancel();
            timeout(Duration::from_secs(5), self.server)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
        }
    }

    #[tokio::test]
    async fn dispatches_only_to_the_selected_endpoint_and_preserves_context() {
        let worker = WorkerFixture::start().await;
        let mut wrong = worker.instance.clone();
        wrong.instance_id += 1;
        let error = worker.generate(wrong, "").await.unwrap_err();
        assert_eq!(
            error.downcast_ref::<DynamoError>().unwrap().error_type(),
            ErrorType::Unavailable
        );
        assert_eq!(worker.engine.calls.load(Ordering::Relaxed), 0);

        let mut output = worker
            .generate(worker.instance.clone(), "ok")
            .await
            .unwrap();
        assert_eq!(output.context().id(), "abc-123");
        let first = timeout(Duration::from_secs(5), output.next())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            first.data.unwrap(),
            json!({
                "request_id": "abc-123",
                "tenant": "test",
                "payload": {"mode": "ok"},
            })
        );
        let second = timeout(Duration::from_secs(5), output.next())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(second.data.unwrap(), json!("finished"));
        assert!(
            timeout(Duration::from_secs(5), output.next())
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(worker.engine.calls.load(Ordering::Relaxed), 1);
        drop(output);
        worker.shutdown().await;
    }

    #[tokio::test]
    async fn preserves_worker_error_provenance_before_and_after_first_frame() {
        let worker = WorkerFixture::start().await;
        let error = worker
            .generate(worker.instance.clone(), "reject")
            .await
            .unwrap_err();
        let error = error.downcast_ref::<DynamoError>().unwrap();
        assert_eq!(error.error_type(), ErrorType::WorkerOverloaded);
        assert_eq!(error.message(), "engine busy");

        let mut output = worker
            .generate(worker.instance.clone(), "late-error")
            .await
            .unwrap();
        let first = timeout(Duration::from_secs(5), output.next())
            .await
            .unwrap()
            .unwrap();
        assert!(first.data.is_some());
        let last = timeout(Duration::from_secs(5), output.next())
            .await
            .unwrap()
            .unwrap();
        let error = last.err().unwrap();
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::Disconnected)
        );
        assert_eq!(error.message(), "engine disconnected");
        assert!(
            timeout(Duration::from_secs(5), output.next())
                .await
                .unwrap()
                .is_none()
        );
        drop(output);
        worker.shutdown().await;
    }

    #[tokio::test]
    async fn dropping_the_rpc_stream_stops_the_worker_context() {
        let worker = WorkerFixture::start().await;
        let mut output = worker
            .generate(worker.instance.clone(), "wait")
            .await
            .unwrap();
        assert!(
            timeout(Duration::from_secs(5), output.next())
                .await
                .unwrap()
                .is_some()
        );
        drop(output);
        timeout(Duration::from_secs(5), worker.engine.stopped.notified())
            .await
            .unwrap();
        worker.shutdown().await;
    }

    #[tokio::test]
    async fn discovery_removal_interrupts_only_calls_to_the_removed_endpoint() {
        let worker = WorkerFixture::start().await;
        let instance = worker.instance.endpoint_instance_id();
        let sibling = EndpointInstanceId {
            endpoint: "decode".to_owned(),
            ..instance.clone()
        };
        let dispatch = worker.dispatch.clone();
        let sibling_call = dispatch.active_calls.register(sibling.clone());
        let mut output = worker
            .generate(worker.instance.clone(), "wait")
            .await
            .unwrap();
        assert!(
            timeout(Duration::from_secs(5), output.next())
                .await
                .unwrap()
                .is_some()
        );

        <GatewayGrpcDispatch as StreamingDispatch<Value, Annotated<Value>>>::on_instance_removed(
            &dispatch, &instance,
        )
        .await;
        let replacement = dispatch.active_calls.register(instance.clone());

        // The worker is stopped even while the frontend is not polling the output.
        timeout(Duration::from_secs(5), worker.engine.stopped.notified())
            .await
            .unwrap();
        let last = timeout(Duration::from_secs(5), output.next())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(last.err().unwrap().error_type(), ErrorType::Disconnected);
        assert!(
            timeout(Duration::from_secs(5), output.next())
                .await
                .unwrap()
                .is_none()
        );
        drop(output);

        assert!(!sibling_call.removed.is_cancelled());
        assert!(!replacement.removed.is_cancelled());
        assert_eq!(dispatch.active_calls.endpoints.lock().len(), 2);
        drop(replacement);
        drop(sibling_call);
        assert!(dispatch.active_calls.endpoints.lock().is_empty());
        worker.shutdown().await;
    }
}
