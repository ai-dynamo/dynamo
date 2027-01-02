// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::pin::Pin;
use std::sync::Arc;

use crate::frontend_input::{FrontendHandle, InputLifecycle};
use crate::grpc::service::kserve::inference::DataType;
use crate::grpc::service::kserve::inference::ModelInput;
use crate::grpc::service::kserve::inference::ModelOutput;
use crate::http::service::service_v2 as http_service;
use dynamo_http_server::lifecycle::{InflightPermit, ServiceObserver};
use dynamo_metrics::request::Metrics;

use anyhow::Result;
use derive_builder::Builder;
use dynamo_discovery::{
    CommittedCatalog, Model, ModelManager, ModelReadiness, WorkerSet, WorkerSetReadiness,
};
use dynamo_frontend_protocols::tensor::NvCreateTensorRequest;
use dynamo_model_card::request_template::{RequestTemplate, resolve_request_model};
use dynamo_model_card::tensor_model::TensorModelConfig;
use dynamo_runtime::config::environment_names::llm::metrics as env_metrics;
use futures::pin_mut;
use tokio::task::JoinHandle;
use tokio_stream::{Stream, StreamExt};
use tokio_util::sync::CancellationToken;

/// Optional HTTP/2 window size configuration from environment variables.
///
/// # Environment Variables
///
/// - `DYN_GRPC_INITIAL_CONNECTION_WINDOW_SIZE`: HTTP/2 connection window size in bytes
/// - `DYN_GRPC_INITIAL_STREAM_WINDOW_SIZE`: HTTP/2 per-stream window size in bytes
///
/// If set, these override tonic defaults. If not set, tonic defaults are used.
#[derive(Debug, Clone, Default)]
pub struct GrpcTuningConfig {
    /// HTTP/2 connection-level flow control window size in bytes.
    /// If None, uses tonic default.
    pub initial_connection_window_size: Option<u32>,

    /// HTTP/2 stream-level flow control window size in bytes.
    /// If None, uses tonic default.
    pub initial_stream_window_size: Option<u32>,
}

impl GrpcTuningConfig {
    /// Create configuration from environment variables.
    ///
    /// Reads `DYN_GRPC_INITIAL_CONNECTION_WINDOW_SIZE` and `DYN_GRPC_INITIAL_STREAM_WINDOW_SIZE`.
    /// If not set, the values remain None and tonic defaults are used.
    pub fn from_env() -> Self {
        let mut config = Self::default();

        if let Ok(val) = std::env::var("DYN_GRPC_INITIAL_CONNECTION_WINDOW_SIZE")
            && let Ok(size) = val.parse::<u32>()
        {
            config.initial_connection_window_size = Some(size);
        }

        if let Ok(val) = std::env::var("DYN_GRPC_INITIAL_STREAM_WINDOW_SIZE")
            && let Ok(size) = val.parse::<u32>()
        {
            config.initial_stream_window_size = Some(size);
        }

        config
    }
}

use crate::grpc::service::openai::completion_response_stream;
use crate::grpc::service::tensor::{
    ExtendedNvCreateTensorResponse, data_type_to_kserve, kserve_metadata_shape,
    tensor_response_stream, tensor_unary_response,
};
use crate::grpc::service::{dispatch_error_status, log_fold_error};
use std::convert::{TryFrom, TryInto};
use tonic::{Request, Response, Status, transport::Server};

use dynamo_frontend_protocols::openai::completions::{
    NvCreateCompletionRequest, NvCreateCompletionResponse,
};

pub mod inference {
    tonic::include_proto!("inference");
}
use inference::grpc_inference_service_server::{GrpcInferenceService, GrpcInferenceServiceServer};
use inference::{
    ModelConfig, ModelConfigRequest, ModelConfigResponse, ModelInferRequest, ModelInferResponse,
    ModelMetadataRequest, ModelMetadataResponse, ModelStreamInferResponse, RepositoryIndexRequest,
    RepositoryIndexResponse,
};

use prost::Message;

/// gRPC service state - shares metrics with HTTP service for unified metrics collection
pub struct State {
    metrics: Arc<Metrics>,
    manager: Arc<ModelManager>,
}

#[derive(Default, Builder)]
#[builder(
    pattern = "owned",
    build_fn(private, name = "build_internal"),
    name = "StateBuilder",
    vis = "pub"
)]
pub(crate) struct StateConfig {
    #[builder(default, setter(strip_option))]
    metrics: Option<Arc<Metrics>>,
    #[builder(default, setter(strip_option))]
    manager: Option<Arc<ModelManager>>,
}

impl State {
    pub fn builder() -> StateBuilder {
        StateBuilder::default()
    }

    /// Get the Prometheus [`Metrics`] object which tracks request counts and inflight requests
    pub fn metrics_clone(&self) -> Arc<Metrics> {
        self.metrics.clone()
    }

    pub fn manager(&self) -> &ModelManager {
        Arc::as_ref(&self.manager)
    }

    pub fn manager_clone(&self) -> Arc<ModelManager> {
        self.manager.clone()
    }

    fn is_tensor_model(&self, model: &String) -> bool {
        self.manager.list_tensor_models().contains(model)
    }

    fn is_completions_model(&self, model: &String) -> bool {
        self.manager.list_completions_models().contains(model)
    }
}

impl StateBuilder {
    pub fn build(self) -> Result<State, anyhow::Error> {
        let config = self.build_internal()?;
        // A state built through this public builder may have no frontend core,
        // which is what installs the hook for every other path.
        crate::frontend_input::metrics_reg::install_nvtx_first_token_hook();

        Ok(State {
            manager: config
                .manager
                .unwrap_or_else(|| Arc::new(ModelManager::new())),
            metrics: config
                .metrics
                .unwrap_or_else(|| Arc::new(Metrics::default())),
        })
    }
}

/// Where a transport's stage and in-flight permits come from.
#[derive(Clone)]
enum TransportLifecycle {
    /// A frontend host runs the transport and drives its two-phase drain.
    Hosted {
        lifecycle: InputLifecycle,
        /// Fires when the host starts draining.
        drain: CancellationToken,
        /// Fires when the drain is over: in-flight RPCs are done, or the graceful
        /// shutdown timeout has passed.
        stop: CancellationToken,
    },
    /// The standalone [`KserveService`]. Its stage follows the embedded HTTP
    /// service. It has no drain or stop token: an idle stream stays open, and a
    /// stream ends only at its next message once that service drains.
    Standalone(Arc<ServiceObserver>),
}

impl TransportLifecycle {
    fn hosted(lifecycle: &InputLifecycle) -> Self {
        Self::Hosted {
            lifecycle: lifecycle.clone(),
            drain: lifecycle.drain_token(),
            stop: lifecycle.shutdown_token(),
        }
    }

    fn observer(&self) -> &Arc<ServiceObserver> {
        match self {
            Self::Hosted { lifecycle, .. } => lifecycle.observer(),
            Self::Standalone(observer) => observer,
        }
    }

    fn is_ready(&self) -> bool {
        self.observer().is_ready()
    }

    fn acquire_inflight(&self) -> InflightPermit {
        match self {
            Self::Hosted { lifecycle, .. } => lifecycle.acquire_inflight(),
            Self::Standalone(observer) => observer.acquire_inflight(),
        }
    }

    /// A token for one RPC that fires when the host starts draining. It is a child
    /// token: creating it and dropping it each lock the shared token once, and
    /// polling it takes no lock another RPC shares.
    fn drain_started(&self) -> Option<CancellationToken> {
        match self {
            Self::Hosted { drain, .. } => Some(drain.child_token()),
            Self::Standalone(_) => None,
        }
    }

    /// A token for one RPC that fires when the host's drain is over. A child token,
    /// as [`Self::drain_started`] returns.
    fn drain_ended(&self) -> Option<CancellationToken> {
        match self {
            Self::Hosted { stop, .. } => Some(stop.child_token()),
            Self::Standalone(_) => None,
        }
    }
}

/// Run `work` to completion, unless `stopped` completes first. The host fires its
/// shutdown token only after it has waited for in-flight RPCs as long as the
/// graceful shutdown timeout allows, so an RPC still running then is cancelled.
async fn until_stopped<T>(
    work: impl Future<Output = T>,
    stopped: impl Future<Output = ()>,
) -> Result<T, Status> {
    tokio::select! {
        biased;
        output = work => Ok(output),
        _ = stopped => Err(Status::unavailable("Service is shutting down")),
    }
}

/// Completes when `token` fires. A transport with no host has no token, so this
/// never completes for it.
async fn fired(token: Option<CancellationToken>) {
    match token {
        Some(token) => token.cancelled_owned().await,
        None => std::future::pending().await,
    }
}

/// Pure KServe gRPC transport backed by a frontend host's catalog, metrics,
/// and two-phase lifecycle (no embedded HTTP service).
#[derive(Clone)]
pub(crate) struct KserveTransport {
    state: Arc<State>,
    lifecycle: TransportLifecycle,
    port: u16,
    host: String,
    request_template: Option<RequestTemplate>,
    grpc_tuning: GrpcTuningConfig,
}

impl KserveTransport {
    pub(crate) fn new(
        frontend: &FrontendHandle,
        host: String,
        port: u16,
        request_template: Option<RequestTemplate>,
        grpc_tuning: GrpcTuningConfig,
    ) -> Self {
        let state = Arc::new(State {
            manager: frontend.catalog().clone(),
            metrics: frontend.request_metrics().clone(),
        });
        Self {
            state,
            lifecycle: TransportLifecycle::hosted(frontend.lifecycle()),
            port,
            host,
            request_template,
            grpc_tuning,
        }
    }

    pub(crate) async fn run(&self, stop_token: CancellationToken) -> Result<()> {
        let address = format!("{}:{}", self.host, self.port);
        tracing::info!(address, "Starting KServe gRPC service on: {address}");

        let tuning = &self.grpc_tuning;

        // Log tuning settings if configured via environment variables
        if tuning.initial_connection_window_size.is_some()
            || tuning.initial_stream_window_size.is_some()
        {
            tracing::info!(
                "gRPC tuning: connection_window={:?}, stream_window={:?}",
                tuning.initial_connection_window_size,
                tuning.initial_stream_window_size
            );
        }

        let observer = stop_token.child_token();

        // Build server - only override window sizes if set via env vars
        let mut builder = Server::builder();

        if let Some(size) = tuning.initial_connection_window_size {
            builder = builder.initial_connection_window_size(size);
        }
        if let Some(size) = tuning.initial_stream_window_size {
            builder = builder.initial_stream_window_size(size);
        }

        use dynamo_runtime::config::env_config::{DEFAULT_MAX_MESSAGE_SIZE, max_request_size};
        let mut service = GrpcInferenceServiceServer::new(self.clone())
            .max_decoding_message_size(DEFAULT_MAX_MESSAGE_SIZE);
        if let Some(limit) = max_request_size() {
            service = service
                .max_decoding_message_size(limit.get())
                .max_encoding_message_size(limit.get());
        }
        builder
            .add_service(service)
            .serve_with_shutdown(address.parse()?, observer.cancelled_owned())
            .await
            .inspect_err(|_| stop_token.cancel())?;

        Ok(())
    }
}

#[derive(Clone)]
pub struct KserveService {
    transport: KserveTransport,

    // HTTP service for metrics endpoint
    http_service: http_service::HttpService,
}

#[derive(Clone, Builder)]
#[builder(pattern = "owned", build_fn(private, name = "build_internal"))]
pub struct KserveServiceConfig {
    #[builder(default = "8787")]
    port: u16,

    #[builder(setter(into), default = "String::from(\"0.0.0.0\")")]
    host: String,

    #[builder(default = "None")]
    request_template: Option<RequestTemplate>,

    #[builder(default = "8788")]
    http_metrics_port: u16,

    #[builder(default = "std::env::var(env_metrics::DYN_METRICS_PREFIX).ok()")]
    metrics_prefix: Option<String>,

    #[builder(setter(into), default = "String::from(\"0.0.0.0\")")]
    http_metrics_host: String,

    #[builder(default = "None")]
    http_cancel_token: Option<CancellationToken>,

    /// Distributed runtime. Used to publish frontend load to the Pool Relay,
    /// and to attach the metrics HTTP service's registry to the DRT tree, so
    /// `/metrics` serves the whole tree and OTLP exports the frontend families.
    #[builder(default = "None")]
    runtime: Option<dynamo_runtime::DistributedRuntime>,

    /// Exact Dynamo namespace the frontend was configured with (`--namespace`).
    #[builder(default = "None")]
    namespace: Option<String>,

    /// gRPC server tuning configuration.
    /// Default: GrpcTuningConfig::from_env() - reads from environment variables with fallback to defaults.
    #[builder(default = "GrpcTuningConfig::from_env()")]
    grpc_tuning: GrpcTuningConfig,
}

impl KserveService {
    pub fn builder() -> KserveServiceConfigBuilder {
        KserveServiceConfigBuilder::default()
    }

    pub fn state_clone(&self) -> Arc<State> {
        self.transport.state.clone()
    }

    pub fn state(&self) -> &State {
        Arc::as_ref(&self.transport.state)
    }

    pub fn model_manager(&self) -> &ModelManager {
        self.state().manager()
    }

    pub fn http_service(&self) -> &http_service::HttpService {
        &self.http_service
    }

    pub async fn spawn(&self, cancel_token: CancellationToken) -> JoinHandle<Result<()>> {
        let this = self.clone();
        tokio::spawn(async move { this.run(cancel_token).await })
    }

    pub async fn run(&self, cancel_token: CancellationToken) -> Result<()> {
        self.transport.run(cancel_token).await
    }
}

impl KserveServiceConfigBuilder {
    pub fn build(self) -> Result<KserveService, anyhow::Error> {
        let config: KserveServiceConfig = self.build_internal()?;
        anyhow::ensure!(
            !dynamo_runtime::config::env_is_truthy("DYN_ENABLE_RL"),
            "RL worker discovery is not supported by the KServe gRPC frontend"
        );

        // Create HTTP service with only non-inference endpoints (metrics, health, models list)
        // This provides the metrics endpoint, the shared metrics object, and the
        // frontend load publisher.
        // With a runtime, attach the HTTP service's registry to the DRT tree,
        // as the HTTP frontend does, so OTLP exports the frontend families
        // that /metrics serves.
        let drt_metrics = config.runtime.as_ref().map(|drt| {
            dynamo_runtime::metrics::MetricsHierarchy::get_metrics_registry(drt).clone()
        });
        let http_service = http_service::HttpService::builder()
            .port(config.http_metrics_port)
            .host(config.http_metrics_host.clone())
            .metrics_prefix(config.metrics_prefix)
            .cancel_token(config.http_cancel_token)
            .drt_metrics(drt_metrics)
            .runtime(config.runtime)
            .namespace(config.namespace)
            // Disable all inference endpoints - only use for metrics/health
            .enable_chat_endpoints(false)
            .enable_cmpl_endpoints(false)
            .enable_embeddings_endpoints(false)
            .enable_responses_endpoints(false)
            .enable_anthropic_endpoints(false)
            .kserve_model_readiness(config.request_template.clone())
            .build()?;

        // Share the HTTP service's model manager, metrics, and lifecycle observer with gRPC state
        let state = Arc::new(
            State::builder()
                .manager(http_service.state().manager_clone())
                .metrics(http_service.state().metrics_clone())
                .build()?,
        );
        let transport = KserveTransport {
            state,
            lifecycle: TransportLifecycle::Standalone(http_service.state().service_observer()),
            port: config.port,
            host: config.host,
            request_template: config.request_template,
            grpc_tuning: config.grpc_tuning,
        };

        Ok(KserveService {
            transport,
            http_service,
        })
    }

    pub fn with_request_template(mut self, request_template: Option<RequestTemplate>) -> Self {
        self.request_template = Some(request_template);
        self
    }
}

#[allow(clippy::large_enum_variant)]
enum Config {
    Dynamo(TensorModelConfig),
    Triton(ModelConfig),
}

impl Config {
    fn from_tensor_model_config(
        tensor_model_config: Option<&TensorModelConfig>,
    ) -> Result<Config, anyhow::Error> {
        if let Some(tensor_model_config) = tensor_model_config {
            if let Some(triton_model_config) = tensor_model_config.triton_model_config.as_ref() {
                let model_config = ModelConfig::decode(triton_model_config.as_slice())?;
                Ok(Config::Triton(model_config))
            } else {
                Ok(Config::Dynamo(tensor_model_config.clone()))
            }
        } else {
            Err(anyhow::anyhow!("no model config is provided"))
        }
    }
}

/// Apply a request template's defaults to a completions request, filling in the
/// model, temperature, and max-tokens fields only when the request leaves them
/// unset. Shared by the unary and streaming inference handlers so the merge
/// stays consistent between them.
fn apply_request_template(
    completion_request: &mut NvCreateCompletionRequest,
    template: Option<&RequestTemplate>,
) {
    if let Some(template) = template {
        if completion_request.inner.model.is_empty() {
            completion_request.inner.model = template.model.clone();
        }
        // Only fill truly-unset (`None`) fields: an explicit `temperature = 0.0`
        // (deterministic decoding) or `max_tokens = 0` is a deliberate caller
        // choice and must not be clobbered by the template. Mirrors the
        // `is_none()` checks used elsewhere (e.g. the Responses API handler).
        if completion_request.inner.temperature.is_none() {
            completion_request.inner.temperature = Some(template.temperature);
        }
        if completion_request.inner.max_tokens.is_none() {
            completion_request.inner.max_tokens = Some(template.max_completion_tokens);
        }
    }
}

struct KserveReadinessTarget<'a> {
    workers: WorkerSetReadiness<'a>,
    uses_tensor: bool,
}

impl<'a> KserveReadinessTarget<'a> {
    fn named(model: &'a Model) -> Self {
        let workers = model.worker_set_readiness();
        let uses_tensor = workers.has_registered_engine(WorkerSet::has_tensor_engine);
        Self {
            workers,
            uses_tensor,
        }
    }

    fn engine(&self) -> fn(&WorkerSet) -> bool {
        if self.uses_tensor {
            WorkerSet::has_tensor_engine
        } else {
            WorkerSet::has_completions_engine
        }
    }

    fn is_ready(&self) -> bool {
        self.workers.is_ready(self.engine())
    }
}

fn kserve_readiness_target<'catalog, 'name>(
    catalog: &'catalog CommittedCatalog,
    name: &'name str,
    template: Option<&'name RequestTemplate>,
) -> Option<(&'name str, KserveReadinessTarget<'catalog>)> {
    let exact = catalog
        .get_model_exact(name)
        .map(KserveReadinessTarget::named);
    let target = resolve_request_model(name, template);
    // An empty-name tensor registration takes precedence over the template even
    // when all of its tensor workers are unavailable.
    if target == name || exact.as_ref().is_some_and(|route| route.uses_tensor) {
        return exact.map(|route| (name, route));
    }

    // Template redirection dispatches directly to completions.
    let workers = catalog.get_model_exact(target)?.worker_set_readiness();
    Some((
        target,
        KserveReadinessTarget {
            workers,
            uses_tensor: false,
        },
    ))
}

pub(crate) fn is_named_kserve_model_ready(model: &Model) -> bool {
    KserveReadinessTarget::named(model).is_ready()
}

/// Return the actual model reached by this request name if its dispatch path is ready.
pub(crate) fn kserve_ready_model_name<'a>(
    catalog: &CommittedCatalog,
    name: &'a str,
    template: Option<&'a RequestTemplate>,
) -> Option<&'a str> {
    let (target, route) = kserve_readiness_target(catalog, name, template)?;
    route.is_ready().then_some(target)
}

pub(crate) fn kserve_model_readiness(
    catalog: &CommittedCatalog,
    model: &Model,
    template: Option<&RequestTemplate>,
) -> ModelReadiness {
    const REASON: &str = "model KServe inference routes are not ready";
    let Some((target, route)) = kserve_readiness_target(catalog, model.name(), template) else {
        return model.readiness(|_| false, REASON);
    };
    let mut readiness = route.workers.describe(route.engine(), REASON);
    if target != model.name() {
        readiness.model = model.name().to_owned();
    }
    readiness
}

pub(crate) fn is_kserve_model_ready(
    catalog: &CommittedCatalog,
    name: &str,
    template: Option<&RequestTemplate>,
) -> bool {
    kserve_ready_model_name(catalog, name, template).is_some()
}

pub(crate) fn has_kserve_ready_model(
    catalog: &CommittedCatalog,
    template: Option<&RequestTemplate>,
) -> bool {
    catalog
        .request_models()
        .any(|(name, model)| !name.is_empty() && is_named_kserve_model_ready(model))
        || is_kserve_model_ready(catalog, "", template)
}

/// A `ModelInferRequest` resolved to the concrete inference flavor it targets.
///
/// Centralises the tensor-vs-completions dispatch that both `model_infer` and
/// `model_stream_infer` need. Constructing an [`InferRequest`] also performs the
/// model-existence check up front (see [`InferRequest::from_model_infer`]) so a
/// missing model surfaces as a clear `not_found` status instead of being masked
/// by a downstream "Failed to parse request" parse error.
#[allow(clippy::large_enum_variant)]
enum InferRequest {
    /// Tensor model request. The boolean records whether the response should
    /// populate `raw_output_contents` (mirrors the input's `raw_input_contents`).
    Tensor {
        request: NvCreateTensorRequest,
        set_raw_output_contents: bool,
    },
    /// OpenAI Completions model request, with any request-template defaults applied.
    Completions(NvCreateCompletionRequest),
}

impl InferRequest {
    /// Dispatch a raw `ModelInferRequest` to the correct inference flavor.
    ///
    /// Tensor models are routed to [`InferRequest::Tensor`]. Otherwise the model
    /// must be a registered completions model: the existence check uses the
    /// template-resolved model name (so an empty request model that a template
    /// fills in is validated against the resolved name) and returns
    /// [`Status::not_found`] before any `try_into` parse step. This avoids
    /// masking a missing model behind a misleading parse error.
    #[allow(clippy::result_large_err)]
    fn from_model_infer(
        state: &State,
        request: ModelInferRequest,
        template: Option<&RequestTemplate>,
    ) -> Result<Self, Status> {
        let model = request.model_name.clone();

        if state.is_tensor_model(&model) {
            let set_raw_output_contents = !request.raw_input_contents.is_empty();
            let request = NvCreateTensorRequest::try_from(request)
                .map_err(|e| Status::invalid_argument(format!("Failed to parse request: {}", e)))?;
            return Ok(InferRequest::Tensor {
                request,
                set_raw_output_contents,
            });
        }

        // Not a tensor model: must be a registered completions model. Check
        // existence against the template-resolved model name *before* the
        // try_into parse below, otherwise a missing model is masked by a
        // misleading "Failed to parse request" error.
        let resolved_model = resolve_request_model(&model, template);
        if !state.is_completions_model(&resolved_model.to_string()) {
            return Err(Status::not_found(format!(
                "Model '{}' not found",
                resolved_model
            )));
        }

        let mut completion_request = NvCreateCompletionRequest::try_from(request)
            .map_err(|e| Status::invalid_argument(format!("Failed to parse request: {}", e)))?;
        apply_request_template(&mut completion_request, template);

        Ok(InferRequest::Completions(completion_request))
    }

    /// Run the request to completion and fold the stream into a single unary
    /// [`ModelInferResponse`]. Streaming completion requests are rejected here,
    /// matching the unary endpoint's contract.
    async fn unary_response(
        self,
        state: Arc<State>,
        metadata: &tonic::metadata::MetadataMap,
        request_id: String,
    ) -> Result<ModelInferResponse, Status> {
        let mut reply: ModelInferResponse = match self {
            InferRequest::Tensor {
                request,
                set_raw_output_contents,
            } => tensor_unary_response(state, request, set_raw_output_contents, metadata).await?,
            InferRequest::Completions(completion_request) => {
                if completion_request.inner.stream.unwrap_or(false) {
                    return Err(Status::invalid_argument(
                        "Streaming is not supported for this endpoint",
                    ));
                }
                let (stream, parsing_options) =
                    completion_response_stream(state, completion_request, metadata).await?;
                let completion_response =
                    NvCreateCompletionResponse::from_annotated_stream(stream, parsing_options)
                        .await
                        .map_err(|e| {
                            log_fold_error(&e);
                            dispatch_error_status(&e, "Failed to fold completions stream")
                        })?;
                completion_response.try_into().map_err(|e| {
                    Status::invalid_argument(format!("Failed to parse response: {}", e))
                })?
            }
        };
        reply.id = request_id;
        Ok(reply)
    }

    /// Produce a stream of [`ModelStreamInferResponse`] for the streaming
    /// endpoint. Non-streaming completion requests are folded into a single
    /// response; streaming ones are forwarded delta-by-delta.
    async fn stream_response<'a>(
        self,
        state: Arc<State>,
        metadata: &'a tonic::metadata::MetadataMap,
        request_id: String,
    ) -> Result<
        Pin<Box<dyn Stream<Item = Result<ModelStreamInferResponse, Status>> + Send + 'a>>,
        Status,
    > {
        match self {
            InferRequest::Tensor {
                request,
                set_raw_output_contents,
            } => {
                let stream = tensor_response_stream(state, request, true, metadata).await?;
                let output = async_stream::try_stream! {
                    pin_mut!(stream);
                    while let Some(delta) = stream.next().await {
                        let response = match delta.ok() {
                            Err(e) => {
                                yield ModelStreamInferResponse {
                                    error_message: e.to_string(),
                                    infer_response: None
                                };
                                continue;
                            }
                            Ok(response) => response,
                        };
                        match response.data {
                            Some(data) => {
                                let data = ExtendedNvCreateTensorResponse {
                                    response: data,
                                    set_raw_output_contents,
                                };
                                let mut reply = ModelStreamInferResponse::try_from(data).map_err(|e| {
                                    Status::invalid_argument(format!("Failed to parse response: {}", e))
                                })?;
                                if let Some(infer_response) = reply.infer_response.as_mut() {
                                    infer_response.id = request_id.clone();
                                }
                                yield reply;
                            },
                            None => {
                                // Skip if no data is present, the response is for annotation
                            },
                        }
                    }
                };
                Ok(Box::pin(output))
            }
            InferRequest::Completions(completion_request) => {
                let streaming = completion_request.inner.stream.unwrap_or(false);
                let (stream, parsing_options) =
                    completion_response_stream(state, completion_request, metadata).await?;
                let output = async_stream::try_stream! {
                    if streaming {
                        pin_mut!(stream);
                        while let Some(delta) = stream.next().await {
                            let response = match delta.ok() {
                                Err(e) => {
                                    yield ModelStreamInferResponse {
                                        error_message: e.to_string(),
                                        infer_response: None
                                    };
                                    continue;
                                }
                                Ok(response) => response,
                            };
                            match response.data {
                                Some(data) => {
                                    let mut reply = ModelStreamInferResponse::try_from(data).map_err(|e| {
                                        Status::invalid_argument(format!("Failed to parse response: {}", e))
                                    })?;
                                    if let Some(infer_response) = reply.infer_response.as_mut() {
                                        infer_response.id = request_id.clone();
                                    }
                                    yield reply;
                                },
                                None => {
                                    // Skip if no data is present, the response is for annotation
                                },
                            }
                        }
                    } else {
                        let completion_response = NvCreateCompletionResponse::from_annotated_stream(stream, parsing_options)
                            .await
                            .map_err(|e| {
                                log_fold_error(&e);
                                dispatch_error_status(&e, "Failed to fold completions stream")
                            })?;

                        let mut response: ModelStreamInferResponse = completion_response.try_into().map_err(|e| {
                            Status::invalid_argument(format!("Failed to parse response: {}", e))
                        })?;
                        if let Some(infer_response) = response.infer_response.as_mut() {
                            infer_response.id = request_id.clone();
                        }
                        yield response;
                    }
                };
                Ok(Box::pin(output))
            }
        }
    }
}

#[tonic::async_trait]
impl GrpcInferenceService for KserveTransport {
    async fn model_infer(
        &self,
        request: Request<ModelInferRequest>,
    ) -> Result<Response<ModelInferResponse>, Status> {
        if !self.lifecycle.is_ready() {
            return Err(Status::unavailable("Service is not ready"));
        }
        let _permit = self.lifecycle.acquire_inflight();
        if !self.lifecycle.is_ready() {
            return Err(Status::unavailable("Service is not ready"));
        }

        let (metadata, _extensions, request) = request.into_parts();
        let request_id = request.id.clone();

        let infer_request = InferRequest::from_model_infer(
            Arc::as_ref(&self.state),
            request,
            self.request_template.as_ref(),
        )?;
        let reply = until_stopped(
            infer_request.unary_response(self.state.clone(), &metadata, request_id),
            fired(self.lifecycle.drain_ended()),
        )
        .await??;

        Ok(Response::new(reply))
    }

    type ModelStreamInferStream =
        Pin<Box<dyn Stream<Item = Result<ModelStreamInferResponse, Status>> + Send + 'static>>;

    async fn model_stream_infer(
        &self,
        request: Request<tonic::Streaming<ModelInferRequest>>,
    ) -> Result<Response<Self::ModelStreamInferStream>, Status> {
        if !self.lifecycle.is_ready() {
            return Err(Status::unavailable("Service is not ready"));
        }
        let permit = self.lifecycle.acquire_inflight();
        if !self.lifecycle.is_ready() {
            return Err(Status::unavailable("Service is not ready"));
        }

        let (metadata, _extensions, request_stream) = request.into_parts();
        let mut request_stream = request_stream;
        let state = self.state.clone();
        let template = self.request_template.clone();
        let drain = self.lifecycle.drain_started();
        let stop = self.lifecycle.drain_ended();
        let output = async_stream::try_stream! {
            // Held until the stream ends, and asked for the stage before each message.
            let permit = permit;
            // Built once for the stream: creating and dropping these futures each
            // lock their token.
            let drained = fired(drain);
            let stopped = fired(stop);
            tokio::pin!(drained, stopped);
            // [gluo FIXME] should be able to demux request / response streaming
            // await requests in a separate task until cancellation / completion,
            // and passing AsyncEngineStream for each request to the response stream
            // which will be collectively polling.
            loop {
                // A stream that waits for its next message runs no inference. It ends
                // when the drain starts, so its permit does not hold the drain until
                // the timeout. A stream in the middle of a response finishes it first.
                let request = tokio::select! {
                    biased;
                    request = request_stream.next() => Ok(request),
                    _ = &mut drained => Err(Status::unavailable("Service is not ready")),
                }?;
                let Some(request) = request else {
                    break;
                };
                // A decode error can leave the rejected body unread. Polling again
                // would interpret those bytes as the next gRPC frame header.
                let request = request?;

                // Each message is a new inference. A draining frontend takes none:
                // the stream holds an in-flight permit, so serving on would keep
                // the drain waiting until its timeout.
                if !permit.is_ready() {
                    Err::<(), Status>(Status::unavailable("Service is not ready"))?;
                }

                // Must keep track of 'request_id' which will be returned in corresponding response
                let request_id = request.id.clone();

                let infer_request = InferRequest::from_model_infer(
                    state.as_ref(),
                    request,
                    template.as_ref(),
                )?;

                let response_stream = until_stopped(
                    infer_request.stream_response(state.clone(), &metadata, request_id),
                    stopped.as_mut(),
                )
                .await??;
                pin_mut!(response_stream);
                while let Some(response) =
                    until_stopped(response_stream.next(), stopped.as_mut()).await?
                {
                    yield response?;
                }
            }
        };

        Ok(Response::new(
            Box::pin(output) as Self::ModelStreamInferStream
        ))
    }

    async fn model_metadata(
        &self,
        request: Request<ModelMetadataRequest>,
    ) -> Result<Response<ModelMetadataResponse>, Status> {
        let cards = self.state.manager().get_model_cards();
        let request_model_name = &request.into_inner().name;
        if let Some(card) = cards
            .into_iter()
            .find(|card| request_model_name == &card.display_name)
        {
            if card.model_type.supports_tensor() {
                let config = Config::from_tensor_model_config(card.tensor_model_config.as_ref())
                    .map_err(|e| {
                        Status::invalid_argument(format!(
                            "Model '{}' has type Tensor but: {}",
                            request_model_name, e
                        ))
                    })?;
                match config {
                    Config::Triton(model_config) => {
                        return Ok(Response::new(ModelMetadataResponse {
                            name: model_config.name,
                            versions: vec!["1".to_string()],
                            platform: model_config.platform,
                            inputs: model_config
                                .input
                                .iter()
                                .map(|input| inference::model_metadata_response::TensorMetadata {
                                    name: input.name.clone(),
                                    datatype: inference::DataType::try_from(input.data_type)
                                        .ok()
                                        .and_then(|dt| dt.oip_name())
                                        .unwrap_or("TYPE_INVALID")
                                        .to_string(),
                                    shape: kserve_metadata_shape(
                                        &input.dims,
                                        model_config.max_batch_size,
                                    ),
                                })
                                .collect(),
                            outputs: model_config
                                .output
                                .iter()
                                .map(
                                    |output| inference::model_metadata_response::TensorMetadata {
                                        name: output.name.clone(),
                                        datatype: inference::DataType::try_from(output.data_type)
                                            .ok()
                                            .and_then(|dt| dt.oip_name())
                                            .unwrap_or("TYPE_INVALID")
                                            .to_string(),
                                        shape: kserve_metadata_shape(
                                            &output.dims,
                                            model_config.max_batch_size,
                                        ),
                                    },
                                )
                                .collect(),
                        }));
                    }
                    Config::Dynamo(model_config) => {
                        return Ok(Response::new(ModelMetadataResponse {
                            name: model_config.name.clone(),
                            versions: vec!["1".to_string()],
                            platform: "dynamo".to_string(),
                            inputs: model_config
                                .inputs
                                .iter()
                                .map(|input| inference::model_metadata_response::TensorMetadata {
                                    name: input.name.clone(),
                                    datatype: input.data_type.to_string(),
                                    shape: input.shape.clone(),
                                })
                                .collect(),
                            outputs: model_config
                                .outputs
                                .iter()
                                .map(
                                    |output| inference::model_metadata_response::TensorMetadata {
                                        name: output.name.clone(),
                                        datatype: output.data_type.to_string(),
                                        shape: output.shape.clone(),
                                    },
                                )
                                .collect(),
                        }));
                    }
                }
            } else if card.model_type.supports_completions() {
                return Ok(Response::new(ModelMetadataResponse {
                    name: card.display_name,
                    versions: vec!["1".to_string()],
                    platform: "dynamo".to_string(),
                    inputs: vec![
                        inference::model_metadata_response::TensorMetadata {
                            name: "text_input".to_string(),
                            datatype: "BYTES".to_string(),
                            shape: vec![1],
                        },
                        inference::model_metadata_response::TensorMetadata {
                            name: "streaming".to_string(),
                            datatype: "BOOL".to_string(),
                            shape: vec![1],
                        },
                    ],
                    outputs: vec![
                        inference::model_metadata_response::TensorMetadata {
                            name: "text_output".to_string(),
                            datatype: "BYTES".to_string(),
                            shape: vec![-1],
                        },
                        inference::model_metadata_response::TensorMetadata {
                            name: "finish_reason".to_string(),
                            datatype: "BYTES".to_string(),
                            shape: vec![-1],
                        },
                    ],
                }));
            }
        }
        Err(Status::not_found(format!(
            "Model '{}' not found",
            request_model_name
        )))
    }

    async fn repository_index(
        &self,
        _request: Request<RepositoryIndexRequest>,
    ) -> Result<Response<RepositoryIndexResponse>, Status> {
        Err(Status::unimplemented(
            "RepositoryIndex is a Triton extension and is not served by Dynamo",
        ))
    }

    async fn model_config(
        &self,
        request: Request<ModelConfigRequest>,
    ) -> Result<Response<ModelConfigResponse>, Status> {
        let cards = self.state.manager().get_model_cards();
        let request_model_name = &request.into_inner().name;
        if let Some(card) = cards
            .into_iter()
            .find(|card| request_model_name == &card.display_name)
        {
            if card.model_type.supports_tensor() {
                let config = Config::from_tensor_model_config(card.tensor_model_config.as_ref())
                    .map_err(|e| {
                        Status::invalid_argument(format!(
                            "Model '{}' has type Tensor but: {}",
                            request_model_name, e
                        ))
                    })?;
                match config {
                    Config::Triton(model_config) => {
                        return Ok(Response::new(ModelConfigResponse {
                            config: Some(model_config),
                        }));
                    }
                    Config::Dynamo(tensor_model_config) => {
                        let model_config = ModelConfig {
                            name: tensor_model_config.name.clone(),
                            platform: "dynamo".to_string(),
                            backend: "dynamo".to_string(),
                            input: tensor_model_config
                                .inputs
                                .iter()
                                .map(|input| ModelInput {
                                    name: input.name.clone(),
                                    data_type: data_type_to_kserve(&input.data_type),
                                    dims: input.shape.clone(),
                                    ..Default::default()
                                })
                                .collect(),
                            output: tensor_model_config
                                .outputs
                                .iter()
                                .map(|output| ModelOutput {
                                    name: output.name.clone(),
                                    data_type: data_type_to_kserve(&output.data_type),
                                    dims: output.shape.clone(),
                                    ..Default::default()
                                })
                                .collect(),
                            ..Default::default()
                        };
                        return Ok(Response::new(ModelConfigResponse {
                            config: Some(model_config.clone()),
                        }));
                    }
                }
            } else if card.model_type.supports_completions() {
                let config = ModelConfig {
                    name: card.display_name,
                    platform: "dynamo".to_string(),
                    backend: "dynamo".to_string(),
                    input: vec![
                        ModelInput {
                            name: "text_input".to_string(),
                            data_type: DataType::TypeString as i32,
                            dims: vec![1],
                            ..Default::default()
                        },
                        ModelInput {
                            name: "streaming".to_string(),
                            data_type: DataType::TypeBool as i32,
                            dims: vec![1],
                            optional: true,
                            ..Default::default()
                        },
                    ],
                    output: vec![
                        ModelOutput {
                            name: "text_output".to_string(),
                            data_type: DataType::TypeString as i32,
                            dims: vec![-1],
                            ..Default::default()
                        },
                        ModelOutput {
                            name: "finish_reason".to_string(),
                            data_type: DataType::TypeString as i32,
                            dims: vec![-1],
                            ..Default::default()
                        },
                    ],
                    ..Default::default()
                };
                return Ok(Response::new(ModelConfigResponse {
                    config: Some(config),
                }));
            }
        }
        Err(Status::not_found(format!(
            "Model '{}' not found",
            request_model_name
        )))
    }

    async fn server_live(
        &self,
        _request: Request<inference::ServerLiveRequest>,
    ) -> Result<Response<inference::ServerLiveResponse>, Status> {
        // server is live if we can respond
        Ok(Response::new(inference::ServerLiveResponse { live: true }))
    }

    async fn server_ready(
        &self,
        _request: Request<inference::ServerReadyRequest>,
    ) -> Result<Response<inference::ServerReadyResponse>, Status> {
        // Only report ready when the frontend is admitting traffic and at least
        // one model has a WorkerSet that can actually serve an inference request.
        Ok(Response::new(inference::ServerReadyResponse {
            ready: self.lifecycle.is_ready()
                && has_kserve_ready_model(
                    &self.state.manager().catalog_snapshot(),
                    self.request_template.as_ref(),
                ),
        }))
    }

    async fn model_ready(
        &self,
        request: Request<inference::ModelReadyRequest>,
    ) -> Result<Response<inference::ModelReadyResponse>, Status> {
        let request_model_name = &request.into_inner().name;
        // A draining frontend admits no inference, so no model on it is ready.
        Ok(Response::new(inference::ModelReadyResponse {
            ready: self.lifecycle.is_ready()
                && is_kserve_model_ready(
                    &self.state.manager().catalog_snapshot(),
                    request_model_name,
                    self.request_template.as_ref(),
                ),
        }))
    }
}

// Kept for callers that invoke a handler on `KserveService` directly. The server
// registers the `KserveTransport`, so nothing added here runs for a served RPC.
#[tonic::async_trait]
impl GrpcInferenceService for KserveService {
    async fn model_infer(
        &self,
        request: Request<ModelInferRequest>,
    ) -> Result<Response<ModelInferResponse>, Status> {
        self.transport.model_infer(request).await
    }

    type ModelStreamInferStream =
        Pin<Box<dyn Stream<Item = Result<ModelStreamInferResponse, Status>> + Send + 'static>>;

    async fn model_stream_infer(
        &self,
        request: Request<tonic::Streaming<ModelInferRequest>>,
    ) -> Result<Response<Self::ModelStreamInferStream>, Status> {
        self.transport.model_stream_infer(request).await
    }

    async fn model_metadata(
        &self,
        request: Request<ModelMetadataRequest>,
    ) -> Result<Response<ModelMetadataResponse>, Status> {
        self.transport.model_metadata(request).await
    }

    async fn repository_index(
        &self,
        request: Request<RepositoryIndexRequest>,
    ) -> Result<Response<RepositoryIndexResponse>, Status> {
        self.transport.repository_index(request).await
    }

    async fn model_config(
        &self,
        request: Request<ModelConfigRequest>,
    ) -> Result<Response<ModelConfigResponse>, Status> {
        self.transport.model_config(request).await
    }

    async fn server_live(
        &self,
        request: Request<inference::ServerLiveRequest>,
    ) -> Result<Response<inference::ServerLiveResponse>, Status> {
        self.transport.server_live(request).await
    }

    async fn server_ready(
        &self,
        request: Request<inference::ServerReadyRequest>,
    ) -> Result<Response<inference::ServerReadyResponse>, Status> {
        self.transport.server_ready(request).await
    }

    async fn model_ready(
        &self,
        request: Request<inference::ModelReadyRequest>,
    ) -> Result<Response<inference::ModelReadyResponse>, Status> {
        self.transport.model_ready(request).await
    }
}

#[cfg(test)]
mod readiness_gate_tests {
    use super::inference::grpc_inference_service_server::GrpcInferenceService;
    use super::inference::{ModelReadyRequest, ServerReadyRequest};
    use super::*;
    use dynamo_model_card::model_card::ModelDeploymentCard;
    use dynamo_router_protocol::worker_type::WorkerType;
    use tonic::Request;

    /// A WorkerSet with an explicit role/needs, a live worker, and a completions engine
    /// attached. `namespace` is the WorkerSet's own namespace (sets sharing it
    /// form one deployment); the caller passes a distinct DashMap key.
    fn completions_ws_with_role(
        namespace: &str,
        mdcsum: &str,
        worker_type: WorkerType,
        needs: Vec<Vec<WorkerType>>,
    ) -> WorkerSet {
        let mut card = ModelDeploymentCard::default();
        card.worker_type = Some(worker_type);
        card.needs = needs;
        let mut ws = WorkerSet::new(namespace.to_string(), mdcsum.to_string(), card);
        ws.set_completions_engine(Arc::new(
            dynamo_discovery::engines::StreamingEngineAdapter::new(
                dynamo_discovery::engines::make_echo_engine(),
            ),
        ));
        ws
    }

    fn model_ready_req(name: &str) -> Request<ModelReadyRequest> {
        Request::new(ModelReadyRequest {
            name: name.to_string(),
            version: String::new(),
        })
    }

    #[tokio::test]
    async fn hosted_transport_rejects_inference_and_reports_not_ready_while_draining() {
        let core = crate::frontend_input::FrontendCore::new(Default::default()).unwrap();
        let transport = KserveTransport::new(
            core.handle(),
            "127.0.0.1".to_string(),
            0,
            None,
            GrpcTuningConfig::default(),
        );
        // A servable model, so only the lifecycle stage can make readiness false.
        core.catalog().add_worker_set(
            "llama",
            "dep1",
            completions_ws_with_role("dep1", "mdc", WorkerType::Aggregated, vec![]),
        );
        let server_ready = || async {
            transport
                .server_ready(Request::new(ServerReadyRequest {}))
                .await
                .unwrap()
                .into_inner()
                .ready
        };
        let model_ready = || async {
            transport
                .model_ready(model_ready_req("llama"))
                .await
                .unwrap()
                .into_inner()
                .ready
        };
        assert!(server_ready().await, "server_ready before draining");
        assert!(model_ready().await, "model_ready before draining");

        core.lifecycle_controller().start_draining();

        assert!(
            !server_ready().await,
            "server_ready must be false while draining"
        );
        assert!(
            !model_ready().await,
            "model_ready must be false while draining"
        );

        let status = transport
            .model_infer(Request::new(ModelInferRequest {
                model_name: "any".to_string(),
                ..Default::default()
            }))
            .await
            .unwrap_err();
        assert_eq!(status.code(), tonic::Code::Unavailable);
    }

    /// KServe `ModelReady` / `ServerReady` must reflect the namespace
    /// completeness gate: a live decode-only WorkerSet with a completions engine but no
    /// prefill peer reports NOT ready (even though an engine is attached), and
    /// flips to ready once the prefill peer joins the same namespace.
    #[tokio::test]
    async fn model_ready_reflects_worker_set_completeness() {
        let svc = KserveService::builder().build().unwrap();
        let mm = svc.model_manager();

        // Incomplete deployment: decode-only (needs a prefill peer), live + completions engine.
        mm.add_worker_set(
            "llama",
            "dep1",
            completions_ws_with_role(
                "dep1",
                "mdc-d",
                WorkerType::Decode,
                vec![vec![WorkerType::Prefill]],
            ),
        );

        assert!(
            !svc.model_ready(model_ready_req("llama"))
                .await
                .unwrap()
                .get_ref()
                .ready,
            "decode-only (missing prefill) must report KServe ModelReady=false"
        );
        assert!(
            !svc.server_ready(Request::new(ServerReadyRequest {}))
                .await
                .unwrap()
                .get_ref()
                .ready,
            "no complete worker set → ServerReady=false"
        );

        // Prefill peer joins the SAME namespace (distinct DashMap key) → complete.
        mm.add_worker_set(
            "llama",
            "dep1:prefill",
            completions_ws_with_role(
                "dep1",
                "mdc-p",
                WorkerType::Prefill,
                vec![vec![WorkerType::Decode]],
            ),
        );

        assert!(
            svc.model_ready(model_ready_req("llama"))
                .await
                .unwrap()
                .get_ref()
                .ready,
            "completing the worker set must flip KServe ModelReady=true"
        );
        assert!(
            svc.server_ready(Request::new(ServerReadyRequest {}))
                .await
                .unwrap()
                .get_ref()
                .ready,
            "a complete worker set → ServerReady=true"
        );
    }
}

#[cfg(test)]
mod unary_tensor_metrics_tests {
    use super::{KserveService, has_kserve_ready_model, inference};
    use dynamo_discovery::engines::{StreamingEngineAdapter, make_echo_engine};
    use dynamo_discovery::{ModelManager, WorkerSet};
    use dynamo_frontend_protocols::{
        Annotated,
        tensor::{FlattenTensor, NvCreateTensorRequest, NvCreateTensorResponse, Tensor},
    };
    use dynamo_metrics::request::{Endpoint, ErrorType, RequestType, Status as RequestStatus};
    use dynamo_model_card::{
        model_card::ModelDeploymentCard, request_template::RequestTemplate,
        tensor_model::TensorMetadata,
    };
    use dynamo_router_protocol::worker_type::WorkerType;
    use dynamo_runtime::{
        engine::AsyncEngine,
        pipeline::{AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn},
    };
    use inference::grpc_inference_service_server::GrpcInferenceService;
    use std::{sync::Arc, time::Duration};

    struct TensorEngine(FlattenTensor, Vec<i64>);

    #[async_trait::async_trait]
    impl
        AsyncEngine<
            SingleIn<NvCreateTensorRequest>,
            ManyOut<Annotated<NvCreateTensorResponse>>,
            anyhow::Error,
        > for TensorEngine
    {
        async fn generate(
            &self,
            request: SingleIn<NvCreateTensorRequest>,
        ) -> anyhow::Result<ManyOut<Annotated<NvCreateTensorResponse>>> {
            let (request, context) = request.transfer(());
            let response = NvCreateTensorResponse {
                id: request.id,
                model: request.model,
                tensors: vec![Tensor {
                    metadata: TensorMetadata {
                        name: "output".to_string(),
                        data_type: self.0.data_type(),
                        shape: self.1.clone(),
                        parameters: Default::default(),
                    },
                    data: self.0.clone(),
                }],
                parameters: Default::default(),
            };
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter([Annotated::from_data(response)])),
                context.context(),
            ))
        }
    }

    struct UnavailableTensorEngine(bool);

    #[async_trait::async_trait]
    impl
        AsyncEngine<
            SingleIn<NvCreateTensorRequest>,
            ManyOut<Annotated<NvCreateTensorResponse>>,
            anyhow::Error,
        > for UnavailableTensorEngine
    {
        async fn generate(
            &self,
            request: SingleIn<NvCreateTensorRequest>,
        ) -> anyhow::Result<ManyOut<Annotated<NvCreateTensorResponse>>> {
            let error = dynamo_error::DynamoError::builder()
                .class(dynamo_error::ErrorClass::WorkerUnavailable)
                .build();
            if !self.0 {
                return Err(error.into());
            }
            let (_, context) = request.transfer(());
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter([Annotated {
                    data: None,
                    id: None,
                    event: Some("error".into()),
                    comment: None,
                    error: Some(error),
                }])),
                context.context(),
            ))
        }
    }

    #[tokio::test]
    async fn unary_tensor_unavailability_keeps_completion_classification() {
        use std::io::{Read, Seek, SeekFrom};
        use tracing::instrument::WithSubscriber;
        const MODEL: &str = "unavailable-tensor";
        for mid_stream in [false, true] {
            let svc = KserveService::builder().build().unwrap();
            svc.state()
                .manager()
                .add_tensor_model(MODEL, "test", Arc::new(UnavailableTensorEngine(mid_stream)))
                .unwrap();
            let request = inference::ModelInferRequest {
                model_name: MODEL.to_string(),
                inputs: vec![inference::model_infer_request::InferInputTensor {
                    name: "input".to_string(),
                    datatype: "FP32".to_string(),
                    shape: vec![1],
                    contents: Some(inference::InferTensorContents {
                        fp32_contents: vec![1.0],
                        ..Default::default()
                    }),
                    ..Default::default()
                }],
                ..Default::default()
            };
            let _interest_guard = crate::test_utils::tracing_interest_guard();
            let mut output = tempfile::tempfile().unwrap();
            let subscriber = tracing_subscriber::fmt()
                .json()
                .with_writer(output.try_clone().unwrap())
                .finish();
            let result = tokio::time::timeout(
                Duration::from_secs(5),
                svc.model_infer(tonic::Request::new(request))
                    .with_subscriber(subscriber),
            )
            .await
            .unwrap();
            assert_eq!(result.unwrap_err().code(), tonic::Code::Unavailable);
            let metrics = svc.state().metrics_clone();
            assert_eq!(metrics.get_inflight_count(MODEL), 0);
            assert_eq!(
                metrics.get_request_counter(
                    MODEL,
                    &Endpoint::Tensor,
                    &RequestType::Unary,
                    &RequestStatus::Error,
                    &ErrorType::Unavailable
                ),
                1
            );
            assert_eq!(
                metrics.get_request_counter(
                    MODEL,
                    &Endpoint::Tensor,
                    &RequestType::Unary,
                    &RequestStatus::Error,
                    &ErrorType::Internal
                ),
                0
            );
            output.seek(SeekFrom::Start(0)).unwrap();
            let mut logs = String::new();
            output.read_to_string(&mut logs).unwrap();
            let records: Vec<serde_json::Value> = logs
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            assert!(
                !records.iter().any(|record| record["level"] == "ERROR"),
                "{logs}"
            );
            let completion = records
                .iter()
                .find(|record| record["fields"]["message"] == "request completed")
                .unwrap();
            assert_eq!(completion["level"], "WARN");
            assert_eq!(completion["fields"]["error_type"], "unavailable");
            assert_eq!(completion["fields"]["class"], "Unavailable");
            assert_eq!(completion["fields"]["reason"], "backend.worker_unavailable");
        }
    }

    #[test]
    fn kserve_readiness_uses_one_catalog_generation_during_model_handoff() {
        let manager = ModelManager::new();
        let completions = Arc::new(StreamingEngineAdapter::new(make_echo_engine()));
        let template = RequestTemplate {
            model: "mixed".into(),
            temperature: 0.0,
            max_completion_tokens: 32,
        };
        manager
            .add_completions_model("mixed", "completions-card", completions.clone())
            .unwrap();

        let mut card = ModelDeploymentCard::with_name_only("mixed");
        card.worker_type = Some(WorkerType::Aggregated);
        let mut tensor = WorkerSet::new("tensor".into(), "tensor-card".into(), card);
        let (_worker_ids, watcher) = tokio::sync::watch::channel(Vec::new());
        tensor.set_instance_watcher(watcher);
        tensor.set_tensor_engine(Arc::new(TensorEngine(
            FlattenTensor::Int32(vec![0]),
            vec![1],
        )));
        assert!(manager.add_worker_set("mixed", "tensor", tensor));

        // A probe starts when only the template can reach completions.
        let before = manager.catalog_snapshot();
        assert!(!has_kserve_ready_model(&before, None));

        // A completions-only alias remains routable while the primary name dispatches to tensor.
        let completions_workers = manager
            .get_model("mixed")
            .unwrap()
            .get_worker_set("__local_completions_mixed")
            .unwrap();
        assert!(manager.register_alias("mixed-completions", "mixed"));
        assert!(manager.add_worker_set_arc(
            "mixed-completions",
            "completions",
            completions_workers
        ));
        assert!(has_kserve_ready_model(&manager.catalog_snapshot(), None));

        manager
            .add_completions_model("replacement", "replacement-card", completions)
            .unwrap();
        manager.remove_completions_model("mixed").unwrap();

        assert!(has_kserve_ready_model(&before, Some(&template)));
        assert!(has_kserve_ready_model(&manager.catalog_snapshot(), None));
    }

    #[tokio::test]
    async fn unary_tensor_metrics_include_response_conversion() {
        const MODEL: &str = "unary-tensor-metrics";
        for (output, datatype, bytes, shape) in [
            (
                FlattenTensor::Float16(vec![half::f16::from_f32(1.0)]),
                "FP16",
                vec![0, 0x3c],
                vec![1],
            ),
            (
                FlattenTensor::BFloat16(vec![half::bf16::from_f32(1.0)]),
                "BF16",
                vec![0x80, 0x3f],
                vec![1],
            ),
            (
                FlattenTensor::Float32(vec![1.0]),
                "FP32",
                1.0_f32.to_le_bytes().to_vec(),
                vec![1],
            ),
            (FlattenTensor::Float32(vec![1.0]), "FP32", vec![], vec![2]),
        ] {
            for is_raw in [false, true] {
                let svc = KserveService::builder().build().expect("build service");
                svc.state()
                    .manager()
                    .add_tensor_model(
                        MODEL,
                        "test",
                        Arc::new(TensorEngine(output.clone(), shape.clone())),
                    )
                    .expect("register tensor engine");
                let request = inference::ModelInferRequest {
                    model_name: MODEL.to_string(),
                    inputs: vec![inference::model_infer_request::InferInputTensor {
                        name: "input".to_string(),
                        datatype: "FP32".to_string(),
                        shape: vec![1],
                        contents: if is_raw {
                            None
                        } else {
                            Some(inference::InferTensorContents {
                                fp32_contents: vec![1.0],
                                ..Default::default()
                            })
                        },
                        ..Default::default()
                    }],
                    raw_input_contents: if is_raw {
                        vec![1.0_f32.to_le_bytes().to_vec()]
                    } else {
                        vec![]
                    },
                    ..Default::default()
                };
                let result = tokio::time::timeout(
                    Duration::from_secs(1),
                    svc.model_infer(tonic::Request::new(request)),
                )
                .await
                .expect("unary request timed out");
                let is_success = shape == [1];
                if is_success {
                    let response = result.expect("valid output").into_inner();
                    assert_eq!(response.outputs[0].datatype, datatype);
                    if is_raw || datatype != "FP32" {
                        assert!(response.outputs[0].contents.is_none());
                        assert_eq!(response.raw_output_contents, vec![bytes.clone()]);
                    } else {
                        assert_eq!(
                            response.outputs[0]
                                .contents
                                .as_ref()
                                .expect("typed contents")
                                .fp32_contents,
                            [1.0]
                        );
                    }
                } else {
                    let error = result.expect_err("malformed worker output must be rejected");
                    assert_eq!(error.code(), tonic::Code::Internal);
                    assert!(error.message().contains("Invalid NvCreateTensorResponse"));
                }
                let metrics = svc.state().metrics_clone();
                assert_eq!(metrics.get_inflight_count(MODEL), 0);
                assert_eq!(
                    metrics.get_request_counter(
                        MODEL,
                        &Endpoint::Tensor,
                        &RequestType::Unary,
                        &RequestStatus::Success,
                        &ErrorType::None
                    ),
                    u64::from(is_success)
                );
                assert_eq!(
                    metrics.get_request_counter(
                        MODEL,
                        &Endpoint::Tensor,
                        &RequestType::Unary,
                        &RequestStatus::Error,
                        &ErrorType::Internal
                    ),
                    u64::from(!is_success)
                );
                assert_eq!(
                    metrics.get_request_counter(
                        MODEL,
                        &Endpoint::Tensor,
                        &RequestType::Unary,
                        &RequestStatus::Error,
                        &ErrorType::Validation
                    ),
                    0
                );
            }
        }
    }
}

#[cfg(test)]
mod drain_tests {
    use super::inference::grpc_inference_service_client::GrpcInferenceServiceClient;
    use super::inference::model_infer_request::InferInputTensor;
    use super::*;
    use crate::frontend_input::FrontendCore;
    use dynamo_frontend_protocols::tensor::{
        FlattenTensor, NvCreateTensorRequest, NvCreateTensorResponse,
    };
    use dynamo_runtime::pipeline::{
        AsyncEngine, AsyncEngineContextProvider, Error, ManyOut, ResponseStream, SingleIn,
    };
    use dynamo_runtime::protocols::annotated::Annotated;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;
    use tokio::sync::Semaphore;
    use tonic::transport::Channel;

    const MODEL: &str = "gated";

    /// A completions engine that answers a request once `release` has a permit for
    /// it. `started` gets a permit for each request that reaches the engine, and
    /// `dropped_unanswered` is set when a request is dropped before its answer.
    struct GatedEngine {
        started: Arc<Semaphore>,
        release: Arc<Semaphore>,
        dropped_unanswered: Arc<AtomicBool>,
    }

    struct Unanswered {
        dropped: Arc<AtomicBool>,
        answered: bool,
    }

    impl Unanswered {
        fn answer(&mut self) {
            self.answered = true;
        }
    }

    impl Drop for Unanswered {
        fn drop(&mut self) {
            if !self.answered {
                self.dropped.store(true, Ordering::SeqCst);
            }
        }
    }

    #[async_trait::async_trait]
    impl
        AsyncEngine<
            SingleIn<NvCreateCompletionRequest>,
            ManyOut<Annotated<NvCreateCompletionResponse>>,
            Error,
        > for GatedEngine
    {
        async fn generate(
            &self,
            request: SingleIn<NvCreateCompletionRequest>,
        ) -> Result<ManyOut<Annotated<NvCreateCompletionResponse>>, Error> {
            let context = request.context();
            let response: NvCreateCompletionResponse = serde_json::from_value(serde_json::json!({
                "id": "test-completion", "created": 0, "object": "text_completion",
                "model": MODEL,
                "choices": [{"index": 0, "text": "ok", "finish_reason": "stop", "logprobs": null}],
            }))
            .unwrap();
            let release = self.release.clone();
            let mut unanswered = Unanswered {
                dropped: self.dropped_unanswered.clone(),
                answered: false,
            };
            self.started.add_permits(1);
            let stream = async_stream::stream! {
                release.acquire().await.unwrap().forget();
                unanswered.answer();
                yield Annotated::from_data(response);
            };
            Ok(ResponseStream::new(Box::pin(stream), context))
        }
    }

    /// A core whose catalog serves [`MODEL`] from a [`GatedEngine`].
    fn core_with_gated_model() -> (FrontendCore, Arc<GatedEngine>) {
        let core = FrontendCore::new(Default::default()).unwrap();
        let engine = Arc::new(GatedEngine {
            started: Arc::new(Semaphore::new(0)),
            release: Arc::new(Semaphore::new(0)),
            dropped_unanswered: Arc::default(),
        });
        core.catalog()
            .add_completions_model(MODEL, "mdc", engine.clone())
            .unwrap();
        (core, engine)
    }

    fn transport(core: &FrontendCore, port: u16) -> KserveTransport {
        KserveTransport::new(
            core.handle(),
            "127.0.0.1".to_string(),
            port,
            None,
            GrpcTuningConfig::default(),
        )
    }

    fn infer_request() -> ModelInferRequest {
        ModelInferRequest {
            model_name: MODEL.to_string(),
            inputs: vec![InferInputTensor {
                name: "text_input".to_string(),
                datatype: "BYTES".to_string(),
                shape: vec![1],
                contents: Some(inference::InferTensorContents {
                    bytes_contents: vec![b"hello".to_vec()],
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    /// Serve a hosted transport on a free loopback port until the host's shutdown
    /// token fires, and connect a client to it.
    async fn serve(
        core: &FrontendCore,
    ) -> (GrpcInferenceServiceClient<Channel>, JoinHandle<Result<()>>) {
        // Released just before the transport binds it.
        let port = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let hosted = transport(core, port);
        let stop = core.handle().lifecycle().shutdown_token();
        let server = tokio::spawn(async move { hosted.run(stop).await });
        let address = format!("http://127.0.0.1:{port}");
        let client = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                match GrpcInferenceServiceClient::connect(address.clone()).await {
                    Ok(client) => break client,
                    Err(_) => tokio::time::sleep(Duration::from_millis(10)).await,
                }
            }
        })
        .await
        .expect("the transport must accept connections");
        (client, server)
    }

    /// Wait until a request has reached the engine.
    async fn started(engine: &GatedEngine) {
        tokio::time::timeout(Duration::from_secs(5), engine.started.acquire())
            .await
            .expect("the request must reach the engine")
            .unwrap()
            .forget();
    }

    // Exercise TCP frame validation after KServe has decoded the raw tensor.
    struct TcpTensorEngine;

    #[async_trait::async_trait]
    impl
        AsyncEngine<
            SingleIn<NvCreateTensorRequest>,
            ManyOut<Annotated<NvCreateTensorResponse>>,
            Error,
        > for TcpTensorEngine
    {
        async fn generate(
            &self,
            request: SingleIn<NvCreateTensorRequest>,
        ) -> Result<ManyOut<Annotated<NvCreateTensorResponse>>, Error> {
            use dynamo_runtime::pipeline::network::egress::{
                tcp_client::TcpRequestClient, unified_client::RequestPlaneClient,
            };
            let (mut request, _) = request.transfer(());
            let FlattenTensor::Uint8(data) = request.tensors.remove(0).data else {
                panic!("expected UINT8");
            };
            TcpRequestClient::new()?
                .send_request(
                    "127.0.0.1:0/generate".into(),
                    data.into(),
                    Default::default(),
                )
                .await?;
            unreachable!("oversized frame should fail before connecting")
        }
    }

    #[tokio::test]
    async fn kserve_accepts_large_requests_unless_configured_lower() {
        use dynamo_runtime::config::environment_names::request_plane::{
            DYN_MAX_REQUEST_SIZE_MB, DYN_TCP_MAX_MESSAGE_SIZE,
        };
        // Isolate process-wide configuration from concurrent tests.
        if std::env::var_os("TEST_KSERVE_LIMIT").is_none() {
            for limit in [None, Some("1"), Some("8")] {
                let mut child = std::process::Command::new(std::env::current_exe().unwrap());
                child.env_remove(DYN_MAX_REQUEST_SIZE_MB);
                child.env(DYN_TCP_MAX_MESSAGE_SIZE, "1024");
                if let Some(mb) = limit {
                    child.env(DYN_MAX_REQUEST_SIZE_MB, mb);
                }
                assert!(
                    child
                        .env("TEST_KSERVE_LIMIT", "1")
                        .args(["--exact", std::thread::current().name().unwrap()])
                        .status()
                        .unwrap()
                        .success()
                );
            }
            return;
        }
        let (core, engine) = core_with_gated_model();
        engine.release.add_permits(1);
        core.catalog()
            .add_tensor_model("tcp", "test", Arc::new(TcpTensorEngine))
            .unwrap();
        let (mut client, server) = serve(&core).await;
        let tensor = ModelInferRequest {
            model_name: "tcp".into(),
            inputs: vec![InferInputTensor {
                name: "input".into(),
                datatype: "UINT8".into(),
                shape: vec![2048],
                ..Default::default()
            }],
            raw_input_contents: vec![vec![0; 2048]],
            ..Default::default()
        };
        let status = tokio::time::timeout(Duration::from_secs(5), client.model_infer(tensor))
            .await
            .expect("TCP rejection timed out")
            .unwrap_err();
        assert_eq!(status.code(), tonic::Code::OutOfRange, "{status}");
        let mut request = infer_request();
        request.inputs[0].contents.as_mut().unwrap().bytes_contents[0] =
            vec![b'a'; 5 * 1024 * 1024];
        let result = tokio::time::timeout(Duration::from_secs(5), client.model_infer(request))
            .await
            .expect("KServe request timed out");
        if std::env::var(DYN_MAX_REQUEST_SIZE_MB).as_deref() != Ok("1") {
            result.expect("large request should reach the engine");
        } else {
            assert_eq!(result.unwrap_err().code(), tonic::Code::OutOfRange);
        }
        if std::env::var(DYN_MAX_REQUEST_SIZE_MB).as_deref() == Ok("1") {
            let mut oversized = infer_request();
            oversized.inputs[0]
                .contents
                .as_mut()
                .unwrap()
                .bytes_contents[0] = vec![b'a'; 2 * 1024 * 1024];
            tokio::time::timeout(Duration::from_secs(5), async {
                let mut replies = client
                    .model_stream_infer(tokio_stream::iter([oversized, infer_request()]))
                    .await
                    .unwrap()
                    .into_inner();
                let status = replies.message().await.unwrap_err();
                assert_eq!(status.code(), tonic::Code::OutOfRange);
                assert!(replies.message().await.unwrap().is_none());
                assert_eq!(engine.started.available_permits(), 0);
            })
            .await
            .expect("oversized stream must terminate after one rejection");
        }
        core.handle().lifecycle().shutdown_token().cancel();
        tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn an_rpc_in_flight_when_the_drain_starts_completes() {
        let (core, engine) = core_with_gated_model();
        let hosted = transport(&core, 0);
        let controller = core.lifecycle_controller();
        let rpc = tokio::spawn({
            let hosted = hosted.clone();
            async move { hosted.model_infer(Request::new(infer_request())).await }
        });
        started(&engine).await;

        controller.start_draining();
        assert_eq!(
            controller.inflight_count(),
            1,
            "the host's drain must see the RPC"
        );
        let refused = hosted
            .model_infer(Request::new(infer_request()))
            .await
            .unwrap_err();
        assert_eq!(refused.code(), tonic::Code::Unavailable);

        engine.release.add_permits(1);
        let reply = tokio::time::timeout(Duration::from_secs(5), rpc)
            .await
            .expect("the RPC in flight must complete")
            .unwrap();
        assert!(reply.is_ok(), "{reply:?}");
        assert!(
            controller
                .wait_inflight_zero_or_timeout(Duration::from_secs(5))
                .await
        );
    }

    #[tokio::test]
    async fn an_rpc_still_running_when_the_drain_ends_is_cancelled() {
        let (core, engine) = core_with_gated_model();
        let hosted = transport(&core, 0);
        let controller = core.lifecycle_controller();
        let rpc =
            tokio::spawn(async move { hosted.model_infer(Request::new(infer_request())).await });
        started(&engine).await;

        // The host's drain sequence, with a timeout the RPC outlasts.
        controller.start_draining();
        assert!(
            !controller
                .wait_inflight_zero_or_timeout(Duration::from_millis(50))
                .await,
            "the RPC must hold the drain until the timeout"
        );
        controller.finish_drain(Duration::ZERO);

        let status = tokio::time::timeout(Duration::from_secs(5), rpc)
            .await
            .expect("the RPC must be cancelled when the drain ends")
            .unwrap()
            .unwrap_err();
        assert_eq!(status.code(), tonic::Code::Unavailable);
        assert!(
            engine.dropped_unanswered.load(Ordering::SeqCst),
            "the engine's request must be dropped"
        );
        assert_eq!(controller.inflight_count(), 0);
    }

    #[tokio::test]
    async fn a_stream_still_answering_when_the_drain_ends_is_cancelled_and_the_transport_stops() {
        let (core, engine) = core_with_gated_model();
        let (mut client, server) = serve(&core).await;
        let (requests, outbound) = tokio::sync::mpsc::channel(1);
        requests.send(infer_request()).await.unwrap();
        let mut inbound = client
            .model_stream_infer(Request::new(tokio_stream::wrappers::ReceiverStream::new(
                outbound,
            )))
            .await
            .unwrap()
            .into_inner();
        started(&engine).await;

        let controller = core.lifecycle_controller();
        controller.start_draining();
        assert!(
            !controller
                .wait_inflight_zero_or_timeout(Duration::from_millis(50))
                .await,
            "a stream in the middle of a response must hold the drain"
        );
        controller.finish_drain(Duration::ZERO);

        let status = tokio::time::timeout(Duration::from_secs(5), inbound.message())
            .await
            .expect("the stream must be cancelled when the drain ends")
            .expect_err("the stream must end with a status");
        assert_eq!(status.code(), tonic::Code::Unavailable);
        tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .expect("the transport must stop once the drain is over")
            .unwrap()
            .unwrap();
        drop(requests);
    }

    #[tokio::test]
    async fn an_idle_open_stream_ends_when_the_drain_starts() {
        let (core, engine) = core_with_gated_model();
        engine.release.add_permits(1);
        let (mut client, server) = serve(&core).await;

        let (requests, outbound) = tokio::sync::mpsc::channel(1);
        requests.send(infer_request()).await.unwrap();
        let mut inbound = client
            .model_stream_infer(Request::new(tokio_stream::wrappers::ReceiverStream::new(
                outbound,
            )))
            .await
            .unwrap()
            .into_inner();
        let first = tokio::time::timeout(Duration::from_secs(5), inbound.message())
            .await
            .expect("the first message must be answered")
            .unwrap()
            .expect("a response to the first message");
        assert!(first.error_message.is_empty(), "{}", first.error_message);

        // The client keeps the stream open and sends nothing more.
        let controller = core.lifecycle_controller();
        controller.start_draining();
        let status = tokio::time::timeout(Duration::from_secs(5), inbound.message())
            .await
            .expect("an idle stream must end when the drain starts")
            .expect_err("the stream must end with a status");
        assert_eq!(status.code(), tonic::Code::Unavailable);
        assert!(
            controller
                .wait_inflight_zero_or_timeout(Duration::from_secs(5))
                .await,
            "the ended stream must release its in-flight permit"
        );

        controller.finish_drain(Duration::ZERO);
        tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .expect("the transport must stop once the drain is over")
            .unwrap()
            .unwrap();
        drop(requests);
    }
}

#[cfg(test)]
mod infer_dispatch_tests {
    use super::*;
    use dynamo_frontend_protocols::openai::completions::NvCreateCompletionRequest;
    use inference::ModelInferRequest;
    use inference::model_infer_request::InferInputTensor;

    fn template(model: &str, temperature: f32, max_completion_tokens: u32) -> RequestTemplate {
        RequestTemplate {
            model: model.to_string(),
            temperature,
            max_completion_tokens,
        }
    }

    /// Build a minimal, valid Completions-shaped `ModelInferRequest` carrying a
    /// single `text_input` BYTES tensor for the given model name.
    fn completion_infer_request(model_name: &str) -> ModelInferRequest {
        ModelInferRequest {
            model_name: model_name.to_string(),
            inputs: vec![InferInputTensor {
                name: "text_input".to_string(),
                datatype: "BYTES".to_string(),
                shape: vec![1],
                contents: Some(inference::InferTensorContents {
                    bytes_contents: vec![b"hello".to_vec()],
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    /// An "empty" completions request (model unset, no temperature/max_tokens),
    /// built through the real `ModelInferRequest` conversion so every other
    /// field holds a valid default. `NvCreateCompletionRequest` itself does not
    /// implement `Default`.
    fn empty_completion_request() -> NvCreateCompletionRequest {
        NvCreateCompletionRequest::try_from(completion_infer_request(""))
            .expect("build empty completion request")
    }

    /// Register a no-op Completions engine for `model` so it shows up in
    /// `list_completions_models()`.
    fn register_completions_model(state: &State, model: &str) {
        let engine = Arc::new(dynamo_discovery::engines::StreamingEngineAdapter::new(
            dynamo_discovery::engines::make_echo_engine(),
        ));
        state
            .manager()
            .add_completions_model(model, "mdc-test", engine)
            .expect("register completions model");
    }

    /// (a) Template application: defaults fill only the fields the request left
    /// unset; explicitly-provided values are preserved.
    #[test]
    fn apply_request_template_fills_only_unset_fields() {
        let t = template("template-model", 0.7, 128);

        // Empty/zeroed request picks up all template defaults.
        let mut req = empty_completion_request();
        apply_request_template(&mut req, Some(&t));
        assert_eq!(req.inner.model, "template-model");
        assert_eq!(req.inner.temperature, Some(0.7));
        assert_eq!(req.inner.max_tokens, Some(128));

        // Caller-supplied values win over the template.
        let mut req = empty_completion_request();
        req.inner.model = "user-model".to_string();
        req.inner.temperature = Some(0.1);
        req.inner.max_tokens = Some(42);
        apply_request_template(&mut req, Some(&t));
        assert_eq!(req.inner.model, "user-model");
        assert_eq!(req.inner.temperature, Some(0.1));
        assert_eq!(req.inner.max_tokens, Some(42));

        // Explicit zero values are deliberate (deterministic decoding /
        // zero-length) and must be preserved, not treated as "unset".
        let mut req = empty_completion_request();
        req.inner.temperature = Some(0.0);
        req.inner.max_tokens = Some(0);
        apply_request_template(&mut req, Some(&t));
        assert_eq!(req.inner.temperature, Some(0.0));
        assert_eq!(req.inner.max_tokens, Some(0));

        // No template is a no-op.
        let mut req = empty_completion_request();
        apply_request_template(&mut req, None);
        assert_eq!(req.inner.model, "");
    }

    /// (b) Not-found error: an unregistered model surfaces as a clear
    /// `not_found` status naming the model, instead of a masked
    /// "Failed to parse request" parse error.
    #[test]
    fn unregistered_model_returns_not_found() {
        let svc = KserveService::builder().build().unwrap();
        let request = completion_infer_request("missing-model");

        let err = InferRequest::from_model_infer(svc.state(), request, None)
            .err()
            .expect("expected not_found error");
        assert_eq!(err.code(), tonic::Code::NotFound);
        assert!(
            err.message().contains("missing-model"),
            "error message should name the missing model, got: {}",
            err.message()
        );
    }

    /// (c) Template-resolved name edge case: with an empty request model the
    /// existence check (and any resulting error) must use the
    /// template-resolved model name.
    #[test]
    fn empty_model_resolves_via_template() {
        let svc = KserveService::builder().build().unwrap();

        // Template points at a registered completions model: empty request
        // model resolves to it and dispatches as a Completions request.
        register_completions_model(svc.state(), "template-model");
        let t = template("template-model", 0.0, 0);
        let request = completion_infer_request("");
        let infer = InferRequest::from_model_infer(svc.state(), request, Some(&t))
            .expect("template-resolved model should dispatch");
        assert!(matches!(infer, InferRequest::Completions(_)));

        // Template points at an *unregistered* model: the not-found error names
        // the resolved template model, not the empty request model.
        let t = template("template-missing", 0.0, 0);
        let request = completion_infer_request("");
        let err = InferRequest::from_model_infer(svc.state(), request, Some(&t))
            .err()
            .expect("expected not_found error");
        assert_eq!(err.code(), tonic::Code::NotFound);
        assert!(
            err.message().contains("template-missing"),
            "error message should name the template-resolved model, got: {}",
            err.message()
        );
    }
}
