// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Standalone KServe compatibility for callers that register engines directly.

use super::*;
use crate::entrypoint::ingress::{
    Annotated, NvCreateCompletionRequest, NvCreateCompletionResponse, NvCreateTensorResponse,
    ParsingOptions,
};
use crate::http::service::service_v2 as http_service;
use derive_builder::Builder;
use dynamo_discovery::ModelManager;
use dynamo_metrics::request::Metrics;
use dynamo_runtime::config::environment_names::llm::metrics as env_metrics;
use std::sync::Arc;
use tokio::task::JoinHandle;
use tonic::metadata::MetadataMap;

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

    pub(super) fn inference(&self) -> IngressClient {
        IngressClient::new(self.manager.clone(), self.metrics.clone())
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

#[derive(Clone)]
pub struct KserveService {
    transport: KserveTransport,
    state: Arc<State>,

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
        self.state.clone()
    }

    pub fn state(&self) -> &State {
        Arc::as_ref(&self.state)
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
            inference: Arc::new(http_service.ingress_client()),
            lifecycle: TransportLifecycle::Standalone(http_service.ingress_admission()),
            port: config.port,
            host: config.host,
            request_template: config.request_template,
            grpc_tuning: config.grpc_tuning,
        };

        Ok(KserveService {
            transport,
            http_service,
            state,
        })
    }

    pub fn with_request_template(mut self, request_template: Option<RequestTemplate>) -> Self {
        self.request_template = Some(request_template);
        self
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

/// OpenAI Completions Request Handler
///
/// This method will handle the incoming request for the `/v1/completions endpoint`. The endpoint is a "source"
/// for an `OpenAICompletionsStreamingEngine` and will return a stream of
/// responses which will be forward to the client.
///
/// Note: For all requests, streaming or non-streaming, we always call the engine with streaming enabled. For
/// non-streaming requests, we will fold the stream into a single response as part of this handler.
pub async fn completion_response_stream(
    state: Arc<State>,
    request: NvCreateCompletionRequest,
    metadata: &MetadataMap,
) -> Result<
    (
        impl Stream<Item = Annotated<NvCreateCompletionResponse>>,
        ParsingOptions,
    ),
    Status,
> {
    super::super::openai::completion_ingress_stream(&state.inference(), request, metadata).await
}

/// Tensor Request Handler
///
/// This method will handle the incoming request for model type tensor. The endpoint is a "source"
/// for an `OpenAICompletionsStreamingEngine` and will return a stream of
/// responses which will be forward to the client.
///
/// Note: For all requests, streaming or non-streaming, we always call the engine with streaming enabled. For
/// non-streaming requests, we will fold the stream into a single response as part of this handler.
pub async fn tensor_response_stream(
    state: Arc<State>,
    request: NvCreateTensorRequest,
    streaming: bool,
    metadata: &MetadataMap,
) -> Result<impl Stream<Item = Annotated<NvCreateTensorResponse>>, Status> {
    super::super::tensor::tensor_ingress_stream(&state.inference(), request, streaming, metadata)
        .await
}
