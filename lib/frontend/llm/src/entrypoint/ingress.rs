// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental API for hosting a caller-owned ingress on the Dynamo frontend.

use std::{
    collections::BTreeMap, future::Future, net::SocketAddr, pin::Pin, sync::Arc, time::Duration,
};

use async_trait::async_trait;
use axum::Router;
use dynamo_discovery::{CommittedCatalog, ModelManager, engines::make_echo_engine};
use dynamo_http_server::lifecycle::{InflightPermit, ServiceObserver};
use dynamo_kv_router::plugins::host::RouterPlugins;
use dynamo_metrics::request::{HttpQueueGuard, InflightGuard, ResponseMetricCollector};
use dynamo_model_card::local_model::{LocalModel, LocalModelBuilder};
use dynamo_runtime::{
    DistributedRuntime, Runtime,
    distributed::DistributedConfig,
    pipeline::{AsyncEngineContextProvider, Context, Data, ServerStreamingEngine},
};
use futures::{Stream, StreamExt};
use tokio_rustls::rustls::ServerConfig;
use uuid::Uuid;

pub use dynamo_decisions::Capabilities as IngressDecisionCapabilities;
pub use dynamo_discovery::ModelReadiness as IngressReadinessReport;
pub use dynamo_discovery::SystemOneSelectionError as IngressDecisionError;
pub use dynamo_discovery::chat_input::ChatInputPolicy;
pub use dynamo_discovery::types::Annotated;
pub use dynamo_discovery::{EngineKind, EngineRequirements};
pub use dynamo_frontend_protocols::types::{
    experimental::frames::{Frame, FrameKind, FrameResponse},
    generic::realtime::{DynamoRealtimeClientEvent, RealtimeServerEvent},
};
pub use dynamo_frontend_protocols::{
    openai::{
        ParsingOptions,
        audios::{NvAudioSpeechResponse, NvCreateAudioSpeechRequest},
        chat_completions::{NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse},
        classify::{NvCreateClassifyRequest, NvCreateClassifyResponse},
        completions::{NvCreateCompletionRequest, NvCreateCompletionResponse},
        embeddings::{NvCreateEmbeddingRequest, NvCreateEmbeddingResponse},
        images::{NvCreateImageRequest, NvImagesResponse},
        pooling::{NvCreatePoolingRequest, NvCreatePoolingResponse},
        rerank::{NvCreateRerankRequest, NvCreateRerankResponse},
        transcriptions::{NvAudioTranscriptionResponse, NvCreateAudioTranscriptionRequest},
        videos::{NvCreateVideoRequest, NvVideosResponse},
    },
    tensor::{NvCreateTensorRequest, NvCreateTensorResponse},
    worker::{llm_backend::LLMEngineOutput, preprocessor::PreprocessedRequest},
};
pub use dynamo_metrics::request::{
    CancellationLabels, Endpoint, ErrorType, RequestType, record_failure,
};
pub use dynamo_model_card::{
    model_type::ModelType,
    request_template::{RequestTemplate, resolve_request_model},
    tensor_model::TensorModelConfig,
};
pub use dynamo_preprocessor::GenerateImageRouting;
pub use dynamo_runtime::CancellationToken;
pub use dynamo_runtime::pipeline::{
    AsyncEngineContext, AsyncEngineContextProvider as EngineContextProvider,
    Context as RequestContext, ManyOut as EngineOutput, RequestStream,
};

pub use crate::frontend_input::extension::{
    FrontendExtensionContext, FrontendRouteExtension, FrontendRouteSet,
};
pub use crate::http::service::RouteDoc;

use super::EngineConfig;
use crate::frontend_input::{
    FrontendHandle, FrontendInput, InProcessModelName, InputHost, InputSetup, SystemRoutes,
    admit_inference, run_frontend_input,
};

/// A transport that owns its listeners and wire protocol, not discovery or routing.
pub trait IngressTransport: Send + 'static {
    fn name(&self) -> &'static str;

    /// Select the catalog engines the host should build for this transport.
    fn engine_requirements(&self) -> EngineRequirements {
        EngineRequirements::standard()
    }

    /// Configure the host services this transport needs before discovery starts.
    fn requirements(&self) -> anyhow::Result<IngressRequirements> {
        Ok(IngressRequirements::new(self.engine_requirements()))
    }

    /// Serve until the transport exits or the host signals stop. Use the context
    /// to admit requests, and keep admitted responses alive through delivery.
    fn run(self, context: IngressContext) -> impl Future<Output = anyhow::Result<()>> + Send;
}

/// Host features selected by a transport.
#[non_exhaustive]
pub struct IngressRequirements {
    pub engines: EngineRequirements,
    pub system_routes: IngressSystemRoutes,
    pub model_name: IngressModelName,
    pub enable_rl_worker_discovery: bool,
    pub enable_chat_engine_factory: bool,
    pub enable_graceful_shutdown: bool,
    pub enable_frontend_load_publishing: bool,
}

impl IngressRequirements {
    pub fn new(engines: EngineRequirements) -> Self {
        Self {
            engines,
            system_routes: IngressSystemRoutes::None,
            model_name: IngressModelName::Display,
            enable_rl_worker_discovery: true,
            enable_chat_engine_factory: true,
            enable_graceful_shutdown: true,
            enable_frontend_load_publishing: true,
        }
    }
}

/// Name used for in-process model registration; discovery names are unaffected.
#[derive(Clone, Copy)]
pub enum IngressModelName {
    Display,
    Service,
}

/// A point-in-time model readiness view without access to the catalog or engines.
pub struct IngressReadiness<'a>(&'a CommittedCatalog);

impl IngressReadiness<'_> {
    /// Model names that have a ready worker set for the requested engine.
    pub fn ready_models(&self, kind: EngineKind) -> impl Iterator<Item = &str> {
        self.0.request_models().filter_map(move |(name, model)| {
            model
                .has_ready_worker_set(|workers| engine_matches(kind, workers))
                .then_some(name)
        })
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.0.request_models().map(|(name, _)| name)
    }

    /// Registered request names (including aliases) and their serving readiness.
    pub fn models(&self) -> impl Iterator<Item = (&str, bool)> {
        self.0
            .request_models()
            .map(|(name, model)| (name, model.is_ready_to_serve()))
    }

    /// Evaluate an engine against a single model membership snapshot.
    pub fn model(&self, name: &str) -> Option<IngressModelReadiness<'_>> {
        self.0
            .get_model_exact(name)
            .map(|model| IngressModelReadiness(model.worker_set_readiness()))
    }
}

#[cfg(test)]
impl<'a> IngressReadiness<'a> {
    pub(crate) fn new(catalog: &'a CommittedCatalog) -> Self {
        Self(catalog)
    }
}

/// The registered engines and worker availability for one model.
pub struct IngressModelReadiness<'a>(dynamo_discovery::WorkerSetReadiness<'a>);

/// Read-only engine availability in a single worker set.
pub struct IngressWorkerSet<'a>(&'a dynamo_discovery::WorkerSet);

impl IngressWorkerSet<'_> {
    pub fn model_types(&self) -> ModelType {
        self.0.engine_model_types()
    }

    pub fn has_engine(&self, kind: EngineKind) -> bool {
        engine_matches(kind, self.0)
    }

    pub fn has_serving_engine(&self) -> bool {
        self.0.has_any_serving_engine()
    }
}

impl IngressModelReadiness<'_> {
    #[cfg(test)]
    pub(crate) fn from_test_model(model: &dynamo_discovery::Model) -> IngressModelReadiness<'_> {
        IngressModelReadiness(model.worker_set_readiness())
    }

    pub fn has_engine(&self, kind: EngineKind) -> bool {
        self.0
            .has_registered_engine(|workers| engine_matches(kind, workers))
    }

    pub fn is_ready(&self, kind: EngineKind) -> bool {
        self.0.is_ready(|workers| engine_matches(kind, workers))
    }

    pub fn is_ready_with(&self, matches: impl Fn(IngressWorkerSet<'_>) -> bool) -> bool {
        self.0
            .is_ready(|workers| matches(IngressWorkerSet(workers)))
    }

    pub fn describe(
        &self,
        matches: impl Fn(IngressWorkerSet<'_>) -> bool,
        not_ready_reason: &str,
    ) -> IngressReadinessReport {
        self.0.describe(
            |workers| matches(IngressWorkerSet(workers)),
            not_ready_reason,
        )
    }
}

fn engine_matches(kind: EngineKind, workers: &dynamo_discovery::WorkerSet) -> bool {
    use EngineKind::*;
    match kind {
        Chat => workers.has_chat_engine(),
        Completions => workers.has_completions_engine(),
        Embeddings => workers.has_embeddings_engine(),
        Classify => workers.has_classify_engine(),
        Pooling => workers.has_pooling_engine(),
        Rerank => workers.has_rerank_engine(),
        Images => workers.has_images_engine(),
        Videos => workers.has_videos_engine(),
        Audios => workers.has_audios_engine(),
        Transcriptions => workers.has_transcriptions_engine(),
        Realtime => workers.has_realtime_engine(),
        Actions => workers.has_action_engine(),
        Tensor => workers.has_tensor_engine(),
        Decision => workers.has_decision_engine(),
        Generate(capability) => {
            workers.has_generate_engine() && workers.supports_runtime_capability(capability)
        }
        _ => false,
    }
}

pub type IngressReadinessPredicate = Arc<dyn Fn(IngressReadiness<'_>) -> bool + Send + Sync>;

/// Placement of the host's HTTP system routes and optional route extensions.
#[non_exhaustive]
pub enum IngressSystemRoutes {
    None,
    /// Serve a plaintext companion on this address; by default any ready model suffices.
    HostServed {
        address: SocketAddr,
        readiness: Option<IngressReadinessPredicate>,
    },
    /// Let the transport merge the routes into its own HTTP listener.
    Embedded,
}

/// Run a custom transport. The optional plaintext companion listener serves
/// host health, liveness and metrics, overriding the transport's route placement.
/// Exiting the runner shuts down the supplied runtime.
pub async fn run_ingress(
    transport: impl IngressTransport,
    runtime: DistributedRuntime,
    engine: EngineConfig,
    system_listener: Option<SocketAddr>,
) -> anyhow::Result<()> {
    run_ingress_with_extensions(transport, runtime, engine, system_listener, Vec::new()).await
}

/// Run a custom transport with additional routes on its system listener.
pub async fn run_ingress_with_extensions(
    transport: impl IngressTransport,
    runtime: DistributedRuntime,
    engine: EngineConfig,
    system_listener: Option<SocketAddr>,
    route_extensions: Vec<FrontendRouteExtension>,
) -> anyhow::Result<()> {
    dynamo_frontend_protocols::parser_version::validate_parser_environment()?;
    run_ingress_with_plugins(
        transport,
        runtime,
        engine,
        system_listener,
        RouterPlugins::default(),
        route_extensions,
    )
    .await
}

pub async fn run_ingress_with_plugins(
    transport: impl IngressTransport,
    runtime: DistributedRuntime,
    engine: EngineConfig,
    system_listener: Option<SocketAddr>,
    plugins: RouterPlugins,
    route_extensions: Vec<FrontendRouteExtension>,
) -> anyhow::Result<()> {
    run_frontend_input(
        Adapter {
            transport,
            system_listener,
        },
        runtime,
        engine,
        plugins,
        route_extensions,
        Default::default(),
    )
    .await
}

pub use dynamo_kv_router::plugins::host::RouterPlugins as IngressRouterPlugins;

/// Run a custom transport with an in-process echo model for local development.
///
/// Run this on a Tokio runtime. Discovery stays in memory and the echo model
/// serves chat and completions. When `shutdown` resolves, the host stops admitting
/// requests and drains active streams before returning any shutdown signal error.
pub async fn run_local_echo_ingress(
    transport: impl IngressTransport,
    model_name: &str,
    system_listener: Option<SocketAddr>,
    shutdown: impl Future<Output = anyhow::Result<()>> + Send,
) -> anyhow::Result<()> {
    let model = LocalModelBuilder::default()
        .model_name(Some(model_name.to_owned()))
        .build()
        .await?;
    let runtime =
        DistributedRuntime::new(Runtime::from_current()?, DistributedConfig::process_local())
            .await?;
    let runtime_shutdown = runtime.runtime().clone();
    let ingress = run_ingress(
        transport,
        runtime,
        EngineConfig::InProcessText {
            engine: make_echo_engine(),
            model: Box::new(model),
        },
        system_listener,
    );
    tokio::pin!(ingress);
    tokio::select! {
        result = &mut ingress => result,
        result = shutdown => {
            runtime_shutdown.shutdown();
            result.and(ingress.await)
        }
    }
}

struct Adapter<T> {
    transport: T,
    system_listener: Option<SocketAddr>,
}

#[async_trait]
impl<T: IngressTransport> FrontendInput for Adapter<T> {
    fn name(&self) -> &'static str {
        self.transport.name()
    }

    fn configure(&self, _config: &LocalModel, setup: &mut InputSetup) -> anyhow::Result<()> {
        let requirements = self.transport.requirements()?;
        setup
            .require_engines(requirements.engines)
            .in_process_model_name(match requirements.model_name {
                IngressModelName::Display => InProcessModelName::Display,
                IngressModelName::Service => InProcessModelName::Service,
            });
        if requirements.enable_chat_engine_factory {
            setup.enable_chat_engine_factory();
        }
        if !requirements.enable_rl_worker_discovery {
            setup.disable_rl_worker_discovery();
        }
        if !requirements.enable_graceful_shutdown {
            setup.disable_graceful_shutdown();
        }
        if !requirements.enable_frontend_load_publishing {
            setup.disable_frontend_load_publishing();
        }
        let system_routes = self
            .system_listener
            .map_or(requirements.system_routes, |address| {
                IngressSystemRoutes::HostServed {
                    address,
                    readiness: None,
                }
            });
        match system_routes {
            IngressSystemRoutes::None => {}
            IngressSystemRoutes::HostServed { address, readiness } => {
                setup.host_system_routes(
                    address.ip().to_string(),
                    address.port(),
                    move |catalog| {
                        let view = IngressReadiness(catalog);
                        match &readiness {
                            Some(predicate) => predicate(view),
                            None => view.models().any(|(_, ready)| ready),
                        }
                    },
                );
            }
            IngressSystemRoutes::Embedded => {
                setup.embed_system_routes();
            }
        }
        Ok(())
    }

    async fn run(self: Box<Self>, mut host: InputHost) -> anyhow::Result<()> {
        self.transport
            .run(IngressContext {
                frontend: host.frontend(),
                requirements: Arc::new(host.engine_requirements().clone()),
                tls: host.tls_config(),
                system_routes: host.take_system_routes().map(Arc::new),
                request_template: host.request_template(),
                in_process_model_name: host.in_process_model_name(),
            })
            .await
    }
}

/// Read-only model and request services for the hosted transport.
#[derive(Clone)]
pub struct IngressContext {
    frontend: Arc<FrontendHandle>,
    requirements: Arc<EngineRequirements>,
    tls: Option<Arc<ServerConfig>>,
    system_routes: Option<Arc<SystemRoutes>>,
    request_template: Option<RequestTemplate>,
    in_process_model_name: Option<String>,
}

/// The host's embedded system routes, with their route documentation.
#[derive(Clone)]
pub struct IngressSystemRouter {
    routes: Arc<SystemRoutes>,
}

impl IngressSystemRouter {
    pub(crate) fn new(routes: SystemRoutes) -> Self {
        Self {
            routes: Arc::new(routes),
        }
    }

    pub fn route_docs(&self) -> &[RouteDoc] {
        &self.routes.docs
    }

    /// Bind the transport's model readiness check before merging these routes.
    /// The host still checks service-stage readiness independently.
    pub fn router(&self, models_ready: impl Fn() -> bool + Send + Sync + 'static) -> Router {
        self.routes
            .router
            .clone()
            .with_state(Arc::new(models_ready))
    }
}

/// A subscription to changes to the committed model catalog.
pub struct IngressModelChanges(tokio::sync::watch::Receiver<u64>);

impl IngressModelChanges {
    /// Wait for the next catalog update; returns false if the host is gone.
    pub async fn changed(&mut self) -> bool {
        self.0.changed().await.is_ok()
    }
}

/// Create a request context with a server-generated ID and transport metadata.
pub fn new_request_context<Q: Data>(
    request: Q,
    metadata: BTreeMap<String, String>,
) -> RequestContext<Q> {
    Context::with_id_and_metadata(request, Uuid::new_v4().to_string(), metadata)
}

/// The deployment metadata a wire transport can advertise.
#[non_exhaustive]
pub struct IngressDeployment {
    pub name: String,
    pub tensor_config: Option<TensorModelConfig>,
    pub serves_tensor: bool,
    pub serves_completions: bool,
}

/// Read-only client for the model catalog and request accounting.
#[derive(Clone)]
pub struct IngressClient {
    catalog: Arc<ModelManager>,
    metrics: Arc<dynamo_metrics::request::Metrics>,
}

macro_rules! ingress_engines {
    ($($method:ident: $lookup:ident($request:ty) -> $response:ty),* $(,)?) => {
        $(
            pub fn $method(
                &self,
                model: &str,
            ) -> Result<IngressEngine<$request, $response>, IngressLookupError> {
                self.catalog.$lookup(model).map(IngressEngine).map_err(Into::into)
            }
        )*
    };
}

impl IngressClient {
    pub(crate) fn new(
        catalog: Arc<ModelManager>,
        metrics: Arc<dynamo_metrics::request::Metrics>,
    ) -> Self {
        Self { catalog, metrics }
    }

    pub fn inspect_models<T>(&self, inspect: impl FnOnce(IngressReadiness<'_>) -> T) -> T {
        let catalog = self.catalog.catalog_snapshot();
        inspect(IngressReadiness(&catalog))
    }

    /// Resolve a request alias using the current catalog.
    pub fn canonical_model_name(&self, model: &str) -> String {
        self.catalog.resolve_canonical_name(model)
    }

    /// Resolve the bounded metric label for a request model.
    pub fn metric_model_name<'a>(&self, model: &'a str) -> &'a str {
        self.catalog.metric_model_for(model)
    }

    /// Whether a committed model has a complete topology for routing requests.
    /// Returns `None` if the model is not in the committed catalog.
    pub fn model_has_ready_workers(&self, model: &str) -> Option<bool> {
        self.catalog
            .get_committed_model(model)
            .map(|model| model.has_request_ready_workers())
    }

    pub fn ready_model_names(&self) -> std::collections::HashSet<String> {
        self.catalog.serving_ready_display_names()
    }

    pub fn realtime(&self, model: &str) -> Result<IngressRealtime, IngressLookupError> {
        self.catalog
            .get_realtime_engine(model)
            .map(IngressDuplex)
            .map_err(Into::into)
    }

    pub fn action(&self, model: Option<&str>) -> Result<IngressAction, IngressLookupError> {
        self.catalog
            .select_action_engine(model)
            .map(IngressDuplex)
            .map_err(Into::into)
    }

    pub fn generate_model_names(&self, capability: &str) -> Vec<String> {
        self.catalog.list_generate_models_for_capability(capability)
    }

    /// Select the native engine and the routing metadata advertised by its deployment.
    pub fn native_generate(
        &self,
        model: &str,
        capability: &str,
    ) -> Result<IngressGenerate, IngressLookupError> {
        let selected = self
            .catalog
            .get_generate_engine_for_capability_with_routing(model, capability)?;
        Ok(IngressGenerate {
            engine: IngressEngine(selected.engine),
            kv_cache_block_size: selected.kv_cache_block_size,
            lora_name: selected.lora_name,
            tower_connector_lora_enabled: selected.tower_connector_lora_enabled,
            supports_content_parts: selected.supports_content_parts,
            requires_encoder_result: selected.requires_encoder_result,
            image_routing: selected.image_routing,
            engine_info: selected.engine_info,
        })
    }

    /// Largest supported log-probability count for a model.
    pub fn max_logprobs(&self, model: &str) -> u8 {
        self.catalog.max_logprobs(model)
    }

    /// Capabilities built for the models in the current catalog.
    pub fn served_model_types(&self) -> ModelType {
        self.catalog.served_model_types()
    }

    pub fn deployment(&self, name: &str) -> Option<IngressDeployment> {
        let catalog = self.catalog.catalog_snapshot();
        let card = catalog
            .model_cards()
            .find(|card| card.display_name == name)?;
        Some(IngressDeployment {
            name: card.display_name.clone(),
            tensor_config: card.tensor_model_config.clone(),
            serves_tensor: card.model_type.supports_tensor(),
            serves_completions: card.model_type.supports_completions(),
        })
    }

    ingress_engines! {
        tensor: get_tensor_engine(NvCreateTensorRequest) -> NvCreateTensorResponse,
        images: get_images_engine(NvCreateImageRequest) -> NvImagesResponse,
        embeddings: get_embeddings_engine(NvCreateEmbeddingRequest) -> NvCreateEmbeddingResponse,
        classify: get_classify_engine(NvCreateClassifyRequest) -> NvCreateClassifyResponse,
        pooling: get_pooling_engine(NvCreatePoolingRequest) -> NvCreatePoolingResponse,
        rerank: get_rerank_engine(NvCreateRerankRequest) -> NvCreateRerankResponse,
        audio: get_audios_engine(NvCreateAudioSpeechRequest) -> NvAudioSpeechResponse,
        transcriptions: get_transcriptions_engine(NvCreateAudioTranscriptionRequest) -> NvAudioTranscriptionResponse,
        videos: get_videos_engine(NvCreateVideoRequest) -> NvVideosResponse,
    }

    /// Select an image edit engine and bind its admission snapshot to the request.
    pub fn image_edit(
        &self,
        model: &str,
        count: usize,
        request: &mut RequestContext<NvCreateImageRequest>,
    ) -> Result<Option<IngressEngine<NvCreateImageRequest, NvImagesResponse>>, IngressLookupError>
    {
        let selected = self.catalog.select_image_edit_engine(model, count)?;
        Ok(selected.map(|selection| {
            if let Some(snapshot) = selection.snapshot {
                request.insert(dynamo_discovery::image_edits::SNAPSHOT_KEY, snapshot);
            }
            IngressEngine(selection.engine)
        }))
    }

    pub fn completions(
        &self,
        model: &str,
    ) -> Result<
        (
            IngressEngine<NvCreateCompletionRequest, NvCreateCompletionResponse>,
            ParsingOptions,
        ),
        IngressLookupError,
    > {
        let (engine, options) = self.catalog.get_completions_engine_with_parsing(model)?;
        Ok((IngressEngine(engine), options))
    }

    /// Look up a chat engine by its exact catalog name.
    pub fn chat_engine(
        &self,
        name: &str,
    ) -> Result<
        IngressEngine<NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse>,
        IngressLookupError,
    > {
        self.catalog
            .get_chat_completions_engine(name)
            .map(IngressEngine)
            .map_err(Into::into)
    }

    /// Resolve a chat model or alias and select an engine and its input policy.
    pub fn chat(&self, model: &str) -> Result<(String, IngressChat), IngressLookupError> {
        self.catalog
            .get_chat_completions_selection(model)
            .map(|(name, selection)| (name, IngressChat::from_selection(selection)))
            .map_err(Into::into)
    }

    /// Select only a chat engine that supports the advertised input capability.
    pub fn chat_with_capability(
        &self,
        model: &str,
        capability: &str,
    ) -> Result<Option<(String, IngressChat)>, IngressLookupError> {
        self.catalog
            .get_chat_completions_selection_for_capability(model, capability)
            .map(|selection| {
                selection.map(|(name, selection)| (name, IngressChat::from_selection(selection)))
            })
            .map_err(Into::into)
    }

    /// Pin a catalog generation across runtime adapter resolution and dispatch.
    pub fn snapshot(&self) -> IngressCatalog {
        IngressCatalog(self.catalog.catalog_snapshot())
    }

    pub fn track_request(
        &self,
        model: &str,
        endpoint: Endpoint,
        streaming: bool,
        request_id: &str,
    ) -> IngressRequestMetrics {
        let queue = Some(self.begin_queue(model));
        let outcome = self.begin_request(model, endpoint, streaming, request_id);
        let collector = outcome.response_collector();
        IngressRequestMetrics {
            outcome,
            collector,
            queue,
        }
    }

    pub fn begin_request(
        &self,
        model: &str,
        endpoint: Endpoint,
        streaming: bool,
        request_id: &str,
    ) -> IngressRequestOutcome {
        IngressRequestOutcome(
            self.metrics
                .clone()
                .create_inflight_guard(model, endpoint, streaming, request_id),
        )
    }

    pub fn begin_queue(&self, model: &str) -> IngressQueue {
        IngressQueue {
            _guard: self.metrics.clone().create_http_queue_guard(model),
        }
    }

    pub fn record_rejection(&self, model: &str, endpoint: Endpoint) {
        self.metrics.inc_rejection(model, endpoint);
    }

    pub fn observe_embedding_latency(&self, model: &str, seconds: f64) {
        self.metrics.observe_embedding_latency(model, seconds);
    }

    pub fn decision_metrics(&self) -> IngressDecisionMetrics {
        IngressDecisionMetrics(self.metrics.clone())
    }

    pub fn decision(
        &self,
        model: &str,
        supports: impl Fn(&IngressDecisionCapabilities) -> bool,
    ) -> Result<IngressDecision, IngressDecisionError> {
        self.catalog
            .get_systemone_execution_selection(model, supports)
            .map(IngressDecision)
    }

    pub async fn watch_disconnect(
        &self,
        context: Arc<dyn AsyncEngineContext>,
        model: &str,
        endpoint_label: &str,
        streaming: bool,
    ) -> (IngressDisconnect, IngressDisconnect) {
        self.watch_disconnect_with_labels(
            context,
            model,
            endpoint_label,
            if streaming { "stream" } else { "unary" },
        )
        .await
    }

    pub async fn watch_disconnect_with_labels(
        &self,
        context: Arc<dyn AsyncEngineContext>,
        model: &str,
        endpoint_label: &str,
        request_type: &str,
    ) -> (IngressDisconnect, IngressDisconnect) {
        self.monitor_disconnect(
            context,
            CancellationLabels {
                model: model.to_owned(),
                endpoint: endpoint_label.to_owned(),
                request_type: request_type.to_owned(),
            },
        )
        .await
    }

    pub async fn monitor_disconnect(
        &self,
        context: Arc<dyn AsyncEngineContext>,
        labels: CancellationLabels,
    ) -> (IngressDisconnect, IngressDisconnect) {
        let (handler, stream) = dynamo_http_server::disconnect::create_connection_monitor(
            context,
            Some(self.metrics.clone()),
            labels,
        )
        .await;
        (IngressDisconnect(handler), IngressDisconnect(stream))
    }
}

pub use dynamo_metrics::request::SystemOnePhase;

pub use dynamo_frontend_protocols::worker::decision::{
    DecisionWorkerRequest, DecisionWorkerResponse,
};
pub use dynamo_model_card::model_card::ScoringBackend;

/// A decision engine and its settings, selected from one committed worker revision.
#[derive(Clone)]
pub struct IngressDecision(dynamo_discovery::SystemOneExecutionSelection);

impl IngressDecision {
    pub fn canonical_model(&self) -> &str {
        &self.0.canonical_model
    }
    pub fn capabilities(&self) -> &IngressDecisionCapabilities {
        &self.0.capabilities
    }
    pub fn decision_capabilities(&self) -> IngressDecisionCapabilities {
        self.0.decision_capabilities()
    }
    pub fn context_length(&self) -> usize {
        self.0.card.effective_context_length() as usize
    }
    pub fn kv_cache_block_size(&self) -> u32 {
        self.0.card.kv_cache_block_size
    }
    pub fn data_parallel_range(&self) -> (u32, u32) {
        (
            self.0.card.runtime_config.data_parallel_start_rank,
            self.0.card.runtime_config.data_parallel_size,
        )
    }

    pub fn scoring_backend(&self) -> Option<ScoringBackend> {
        self.0.execution().scoring_backend()
    }

    pub fn render_question(
        &self,
        content: &str,
        chat_template_kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
        labels: &[String],
        limits: (usize, usize),
    ) -> anyhow::Result<(Vec<u32>, Vec<u32>, usize)> {
        let dynamo_discovery::DecisionEngine::DynamoFrontend { preprocessor, .. } = &self.0.engine
        else {
            anyhow::bail!("incorrect frontend execution mode");
        };
        preprocessor.render_systemone_question(
            self.canonical_model(),
            content,
            chat_template_kwargs,
            labels,
            limits,
        )
    }

    pub fn worker_engine(
        &self,
    ) -> Option<IngressEngineRef<'_, DecisionWorkerRequest, DecisionWorkerResponse>> {
        match &self.0.engine {
            dynamo_discovery::DecisionEngine::WorkerCanonicalV1(engine) => {
                Some(IngressEngineRef(engine))
            }
            _ => None,
        }
    }

    pub fn frontend_engine(
        &self,
    ) -> Option<IngressEngineRef<'_, PreprocessedRequest, LLMEngineOutput>> {
        match &self.0.engine {
            dynamo_discovery::DecisionEngine::DynamoFrontend { engine, .. } => {
                Some(IngressEngineRef(engine))
            }
            _ => None,
        }
    }

    pub fn validate_dispatch(
        &self,
        pinned_worker: Option<u64>,
    ) -> Result<(), IngressDecisionError> {
        self.0.validate_dispatch(pinned_worker)
    }

    #[cfg(test)]
    pub(crate) fn for_test(selection: dynamo_discovery::SystemOneExecutionSelection) -> Self {
        Self(selection)
    }
}

/// Accounting for the branches and phases of a decision request.
#[derive(Clone)]
pub struct IngressDecisionMetrics(Arc<dynamo_metrics::request::Metrics>);

impl IngressDecisionMetrics {
    pub fn observe_systemone_work(
        &self,
        model: &str,
        questions: usize,
        input_tokens: usize,
        candidate_ids: usize,
    ) {
        self.0
            .observe_systemone_work(model, questions, input_tokens, candidate_ids);
    }

    pub fn observe_systemone_admission(&self, model: &str, questions: usize) {
        self.0.observe_systemone_admission(model, questions);
    }

    pub fn observe_systemone_tokens(
        &self,
        model: &str,
        input_tokens: usize,
        candidate_ids: Option<usize>,
    ) {
        self.0
            .observe_systemone_tokens(model, input_tokens, candidate_ids);
    }

    pub fn observe_systemone_branch(&self, model: &str, cached_tokens: usize) {
        self.0.observe_systemone_branch(model, cached_tokens);
    }

    pub fn observe_systemone_phase(&self, model: &str, phase: SystemOnePhase, seconds: f64) {
        self.0.observe_systemone_phase(model, phase, seconds);
    }

    #[cfg(test)]
    pub(crate) fn for_test(metrics: Arc<dynamo_metrics::request::Metrics>) -> Self {
        Self(metrics)
    }
}

/// A read-only handle to a committed catalog generation.
pub struct IngressCatalog(Arc<CommittedCatalog>);

pub use dynamo_lora::runtime::{RuntimeLoraConfig, RuntimeLoraError, RuntimeLoraSelection};

impl IngressCatalog {
    pub fn readiness(&self) -> IngressReadiness<'_> {
        IngressReadiness(&self.0)
    }
    pub fn model_readiness(&self, name: &str) -> Option<IngressModelReadiness<'_>> {
        self.0
            .get_model_exact(name)
            .map(|model| IngressModelReadiness(model.worker_set_readiness()))
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.0.request_models().map(|(name, _)| name)
    }

    pub fn canonical_name<'a>(&'a self, name: &'a str) -> &'a str {
        self.0.canonical_name(name)
    }

    pub fn context_lengths(&self) -> impl Iterator<Item = (&str, u32)> {
        self.0
            .model_cards()
            .map(|card| (card.display_name.as_str(), card.effective_context_length()))
    }

    /// Resolve an adapter for the supplied model and request family.
    pub fn resolve_runtime_lora(
        &self,
        config: &RuntimeLoraConfig,
        model: &str,
        family: RuntimeLoraFamily,
    ) -> Result<Option<RuntimeLoraSelection>, RuntimeLoraError> {
        use dynamo_discovery::lora::catalog;
        let supports = match family {
            RuntimeLoraFamily::Chat => catalog::has_chat_surface,
            RuntimeLoraFamily::Completions => dynamo_discovery::WorkerSet::has_completions_engine,
        };
        catalog::resolve_model(&self.0, config, model, supports)
    }

    pub fn runtime_lora_chat(
        &self,
        model: &str,
        capability: Option<&str>,
    ) -> Result<Option<(String, IngressChat)>, IngressLookupError> {
        dynamo_discovery::lora::catalog::chat_selection(&self.0, model, capability)
            .map(|selection| {
                selection.map(|(name, selection)| (name, IngressChat::from_selection(selection)))
            })
            .map_err(Into::into)
    }

    pub fn runtime_lora_completions(
        &self,
        model: &str,
    ) -> Result<
        (
            IngressEngine<NvCreateCompletionRequest, NvCreateCompletionResponse>,
            ParsingOptions,
        ),
        IngressLookupError,
    > {
        let (engine, options) =
            dynamo_discovery::lora::catalog::completions_selection(&self.0, model)?;
        Ok((IngressEngine(engine), options))
    }
}

#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum RuntimeLoraFamily {
    Chat,
    Completions,
}

/// A chat engine and the protocol policies of the same selected deployment.
#[non_exhaustive]
pub struct IngressChat {
    pub engine: IngressEngine<NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse>,
    pub parsing_options: ParsingOptions,
    pub input_policy: ChatInputPolicy,
    pub omit_images: bool,
}

#[non_exhaustive]
pub struct IngressGenerate {
    pub engine: IngressEngine<PreprocessedRequest, LLMEngineOutput>,
    pub kv_cache_block_size: u32,
    pub lora_name: Option<String>,
    pub tower_connector_lora_enabled: bool,
    pub supports_content_parts: bool,
    pub requires_encoder_result: bool,
    pub image_routing: Option<Arc<GenerateImageRouting>>,
    pub engine_info: serde_json::Value,
}

impl IngressChat {
    fn from_selection(selection: dynamo_discovery::ChatEngineSelection) -> Self {
        Self {
            engine: IngressEngine(selection.engine),
            parsing_options: selection.parsing_options,
            input_policy: selection.input_policy,
            omit_images: selection.omit_images,
        }
    }
}

/// A selected streaming engine; its routing and worker state remain private.
pub struct IngressEngine<Q: Data, R: Data>(ServerStreamingEngine<Q, Annotated<R>>);

/// A streaming engine borrowed from a selected deployment.
pub struct IngressEngineRef<'a, Q: Data, R: Data>(&'a ServerStreamingEngine<Q, Annotated<R>>);

impl<Q: Data, R: Data> IngressEngineRef<'_, Q, R> {
    pub async fn generate(
        &self,
        request: RequestContext<Q>,
    ) -> anyhow::Result<EngineOutput<Annotated<R>>> {
        self.0.generate(request).await
    }
}

pub type IngressRealtime = IngressDuplex<DynamoRealtimeClientEvent, Annotated<RealtimeServerEvent>>;
pub type IngressAction = IngressDuplex<Frame, FrameResponse>;

/// A selected engine for bidirectional streaming.
pub struct IngressDuplex<Q: Data, R: Data>(
    dynamo_runtime::pipeline::BidirectionalStreamingEngine<Q, R>,
);

impl<Q: Data, R: Data> IngressDuplex<Q, R> {
    pub async fn generate(
        &self,
        request: RequestContext<RequestStream<Q>>,
    ) -> anyhow::Result<EngineOutput<R>> {
        self.0.generate(request).await
    }

    #[cfg(test)]
    pub(crate) fn from_test_engine(
        engine: dynamo_runtime::pipeline::BidirectionalStreamingEngine<Q, R>,
    ) -> Self {
        Self(engine)
    }
}

impl<Q: Data, R: Data> IngressEngine<Q, R> {
    pub async fn generate(
        &self,
        request: Context<Q>,
    ) -> anyhow::Result<EngineOutput<Annotated<R>>> {
        self.0.generate(request).await
    }
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum IngressLookupError {
    #[error("Model unavailable: {0}")]
    Unavailable(String),
    #[error("Model not found: {0}")]
    NotFound(String),
    #[error("No model is registered that can serve the request")]
    NoModelRegistered,
    #[error("Model name required: several models can serve the request")]
    ModelNameRequired,
    #[error("Model already exists: {0}")]
    AlreadyExists(String),
}

impl From<dynamo_discovery::ModelManagerError> for IngressLookupError {
    fn from(error: dynamo_discovery::ModelManagerError) -> Self {
        match error {
            dynamo_discovery::ModelManagerError::ModelUnavailable(model) => {
                Self::Unavailable(model)
            }
            dynamo_discovery::ModelManagerError::ModelNotFound(model) => Self::NotFound(model),
            dynamo_discovery::ModelManagerError::NoModelRegistered => Self::NoModelRegistered,
            dynamo_discovery::ModelManagerError::ModelNameRequired => Self::ModelNameRequired,
            dynamo_discovery::ModelManagerError::ModelAlreadyExists(model) => {
                Self::AlreadyExists(model)
            }
        }
    }
}

/// Per-request accounting, including the queue lifetime up to the first token.
pub struct IngressRequestMetrics {
    outcome: IngressRequestOutcome,
    collector: IngressResponseCollector,
    queue: Option<IngressQueue>,
}

impl IngressRequestMetrics {
    pub fn attach<Q: Data>(&self, request: &mut Context<Q>) {
        dynamo_preprocessor::request_metrics::attach(self.outcome.0.request_metrics(), request);
    }

    pub fn into_parts(self) -> (IngressRequestOutcome, IngressResponseMetrics) {
        (
            self.outcome,
            IngressResponseMetrics {
                collector: self.collector,
                queue: self.queue,
            },
        )
    }
}

/// Request lifetime and its final status.
pub struct IngressRequestOutcome(InflightGuard);

impl IngressRequestOutcome {
    pub fn succeed(&mut self) {
        self.0.mark_ok();
    }

    pub fn fail(&mut self, error: ErrorType) {
        self.0.mark_error(error);
    }

    pub fn attach<Q: Data>(&self, request: &mut Context<Q>) {
        dynamo_preprocessor::request_metrics::attach(self.0.request_metrics(), request);
    }

    pub fn add_input_tokens(&self, input_tokens: usize) {
        self.0.request_metrics().add_input_tokens(input_tokens);
    }

    pub fn request_id(&self) -> &str {
        self.0.request_id()
    }
    pub fn model(&self) -> &str {
        self.0.model()
    }
    pub fn endpoint(&self) -> &Endpoint {
        self.0.endpoint()
    }
    pub fn request_type(&self) -> &RequestType {
        self.0.request_type()
    }
    pub fn error_type(&self) -> &ErrorType {
        self.0.error_type()
    }
    pub fn elapsed_ms(&self) -> u128 {
        self.0.elapsed_ms()
    }

    #[cfg(test)]
    pub(crate) fn from_test_guard(guard: InflightGuard) -> Self {
        Self(guard)
    }

    pub fn response_collector(&self) -> IngressResponseCollector {
        IngressResponseCollector(self.0.response_collector())
    }
}

/// Holds the request's queue accounting until dropped.
pub struct IngressQueue {
    _guard: HttpQueueGuard,
}

impl IngressQueue {
    #[cfg(test)]
    pub(crate) fn from_test_guard(guard: HttpQueueGuard) -> Self {
        Self { _guard: guard }
    }
}

/// Collects response observations independently of request completion.
pub struct IngressResponseCollector(ResponseMetricCollector);

impl IngressResponseCollector {
    pub fn observe_finish_reason(&mut self, reason: &'static str) {
        self.0.observe_finish_reason(reason);
    }

    pub fn observe_current_osl(&mut self, tokens: usize) {
        self.0.observe_current_osl(tokens);
    }

    pub fn observe_cached_tokens(&mut self, tokens: Option<usize>) {
        self.0.observe_cached_tokens(tokens);
    }

    pub fn observe_multimodal_metrics(
        &mut self,
        images: usize,
        videos: usize,
        audio: usize,
        image_tokens: Option<usize>,
    ) {
        self.0
            .observe_multimodal_metrics(images, videos, audio, image_tokens);
    }

    pub fn observe_tokenize_latencies(
        &mut self,
        tokenize: Option<std::time::Duration>,
        detokenize: Option<std::time::Duration>,
        count: Option<u64>,
    ) {
        self.0
            .observe_tokenize_latencies(tokenize, detokenize, count);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_worker_info_from_parts(
        &mut self,
        prefill_id: Option<u64>,
        prefill_rank: Option<u32>,
        prefill_type: Option<&str>,
        decode_id: Option<u64>,
        decode_rank: Option<u32>,
        decode_type: Option<&str>,
    ) {
        self.0.set_worker_info_from_parts(
            prefill_id,
            prefill_rank,
            prefill_type,
            decode_id,
            decode_rank,
            decode_type,
        );
    }

    pub fn is_first_token(&self) -> bool {
        self.0.is_first_token()
    }

    pub fn observe_response(&mut self, input_tokens: usize, chunk_tokens: usize) {
        self.0.observe_response(input_tokens, chunk_tokens);
    }

    #[cfg(test)]
    pub(crate) fn from_test_collector(collector: ResponseMetricCollector) -> Self {
        Self(collector)
    }
}

/// Response observations up to the end of the engine stream.
pub struct IngressResponseMetrics {
    collector: IngressResponseCollector,
    queue: Option<IngressQueue>,
}

impl IngressResponseMetrics {
    pub fn observe<R>(&mut self, response: &Annotated<R>) {
        crate::http::service::metrics::process_response_and_observe_metrics(
            response,
            &mut self.collector,
            &mut self.queue,
        );
    }

    pub fn observe_completion(&mut self, response: &Annotated<NvCreateCompletionResponse>) {
        crate::http::service::metrics::observe_completion_finish_reason(
            response,
            &mut self.collector,
        );
        self.observe(response);
    }
}

/// Deliver a response while retaining its accounting and monitoring for disconnects.
pub fn monitor_response<R>(
    stream: impl Stream<Item = Annotated<R>>,
    context: Arc<dyn AsyncEngineContext>,
    mut metrics: impl std::borrow::BorrowMut<IngressRequestOutcome> + Send,
    mut disconnect: IngressDisconnect,
) -> impl Stream<Item = Annotated<R>> {
    disconnect.arm();
    async_stream::stream! {
        tokio::pin!(stream);
        loop {
            tokio::select! {
                item = stream.next() => match item {
                    Some(response) => yield response,
                    None => {
                        metrics.borrow_mut().succeed();
                        disconnect.disarm();
                        break;
                    }
                },
                _ = context.stopped() => {
                    tracing::trace!("Context stopped; breaking stream");
                    break;
                }
            }
        }
    }
}

/// A disconnect monitor for the handler or response-delivery phase of a request.
pub struct IngressDisconnect(dynamo_http_server::disconnect::ConnectionHandle);

impl IngressDisconnect {
    #[cfg(test)]
    pub(crate) fn from_test_handle(
        handle: dynamo_http_server::disconnect::ConnectionHandle,
    ) -> Self {
        Self(handle)
    }
    pub fn arm(&mut self) {
        self.0.arm();
    }

    pub fn disarm(&mut self) {
        self.0.disarm();
    }
}

/// A family-independent in-flight permit.
pub struct IngressPermit(InflightPermit);

impl IngressPermit {
    pub fn is_accepting(&self) -> bool {
        self.0.is_ready()
    }

    /// Keep an admission alive until the HTTP response body is delivered or dropped.
    pub fn track_http_response(
        self,
        response: axum::response::Response,
    ) -> axum::response::Response {
        dynamo_http_server::lifecycle::track_inflight_response(response, self.0)
    }
}

#[derive(Clone)]
pub struct IngressAdmission(Arc<ServiceObserver>);

impl IngressAdmission {
    pub(crate) fn new(observer: Arc<ServiceObserver>) -> Self {
        Self(observer)
    }

    pub fn is_accepting(&self) -> bool {
        self.0.is_ready()
    }

    pub fn stage(&self) -> IngressStage {
        use dynamo_http_server::lifecycle::ServiceStage;
        match self.0.stage() {
            ServiceStage::Ready => IngressStage::Ready,
            ServiceStage::Draining => IngressStage::Draining,
            ServiceStage::Stopping => IngressStage::Stopping,
        }
    }

    pub fn admit(&self) -> Result<IngressPermit, IngressError> {
        admit_inference(&self.0)
            .map(IngressPermit)
            .ok_or(IngressError::Draining)
    }
}

/// The host's current admission and shutdown stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum IngressStage {
    Ready,
    Draining,
    Stopping,
}

impl std::fmt::Display for IngressStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Ready => "ready",
            Self::Draining => "draining",
            Self::Stopping => "stopping",
        })
    }
}

impl IngressContext {
    /// Registration name for an in-process engine, or none for discovered models.
    pub fn in_process_model_name(&self) -> Option<&str> {
        self.in_process_model_name.as_deref()
    }

    /// Request defaults from the host configuration, if supplied.
    pub fn request_template(&self) -> Option<&RequestTemplate> {
        self.request_template.as_ref()
    }

    /// Wait until a chat model has a servable engine, and return its name and
    /// that engine. Host drain or shutdown cancels the wait.
    ///
    /// There is no limit on how long the first matching model takes to appear: a
    /// worker can take many minutes to load. `servable_timeout` bounds only the
    /// time a model is listed but not yet servable.
    pub async fn wait_for_chat_model(
        &self,
        servable_timeout: Duration,
    ) -> anyhow::Result<(
        String,
        IngressEngine<NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse>,
    )> {
        let mut model_changes = self.model_changes();
        let drain = self.drain_signal();
        // In a disaggregated deployment a model is listed before its prefill router
        // is active, and that activation changes no catalog entry, so no change is
        // signalled for it. Poll while waiting.
        let poll_interval = Duration::from_millis(250);
        let mut listed_since: Option<tokio::time::Instant> = None;

        loop {
            let catalog = self.frontend.catalog();
            let listed = catalog.list_chat_completions_models();
            // Return the engine from this lookup: the model can leave the catalog
            // before the caller looks it up again.
            if let Some(found) = listed.iter().find_map(|name| {
                let engine = catalog.get_chat_completions_engine(name).ok()?;
                Some((name.clone(), IngressEngine(engine)))
            }) {
                return Ok(found);
            }
            let now = tokio::time::Instant::now();
            if !listed.is_empty() {
                let since = *listed_since.get_or_insert(now);
                if now.duration_since(since) >= servable_timeout {
                    anyhow::bail!(
                        "a model is listed but did not become servable within {servable_timeout:?}"
                    );
                }
            } else {
                listed_since = None;
            }
            tokio::select! {
                changed = model_changes.changed() => {
                    if !changed {
                        anyhow::bail!("model catalog closed before a ready model appeared");
                    }
                }
                _ = tokio::time::sleep(poll_interval) => {}
                _ = drain.cancelled() => {
                    anyhow::bail!("shut down before a ready model appeared");
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test(core: &crate::frontend_input::FrontendCore) -> Self {
        Self {
            frontend: core.handle().clone(),
            requirements: Arc::new(EngineRequirements::standard()),
            tls: None,
            system_routes: None,
            request_template: None,
            in_process_model_name: None,
        }
    }
    pub fn client(&self) -> IngressClient {
        IngressClient::new(
            self.frontend.catalog().clone(),
            self.frontend.request_metrics().clone(),
        )
    }

    pub fn admission(&self) -> IngressAdmission {
        IngressAdmission::new(self.frontend.lifecycle().observer().clone())
    }
    /// Evaluate readiness using the current committed catalog.
    pub fn model_readiness<T>(&self, inspect: impl FnOnce(IngressReadiness<'_>) -> T) -> T {
        let catalog = self.frontend.catalog().catalog_snapshot();
        inspect(IngressReadiness(&catalog))
    }

    /// Whether the service is accepting new work (independent of model readiness).
    pub fn is_accepting(&self) -> bool {
        self.frontend.lifecycle().observer().is_ready()
    }

    /// A child token cancelled when the host first stops accepting requests.
    pub fn drain_signal(&self) -> CancellationToken {
        self.frontend.lifecycle().drain_token().child_token()
    }

    /// A child token cancelled when the drain completes or times out.
    pub fn stop_signal(&self) -> CancellationToken {
        self.frontend.lifecycle().shutdown_token().child_token()
    }

    /// Observe runtime shutdown without being able to initiate it.
    pub fn runtime_shutdown_signal(&self) -> CancellationToken {
        self.frontend.cancel_token().child_token()
    }

    /// Wait for drain and return the remaining grace for closing connections.
    pub async fn connection_close_grace(&self) -> Duration {
        self.frontend.lifecycle().wait_for_drain_complete().await
    }
    pub fn model_changes(&self) -> IngressModelChanges {
        IngressModelChanges(self.frontend.model_changes())
    }
    pub fn embedded_system_routes(&self) -> Option<IngressSystemRouter> {
        self.system_routes
            .clone()
            .map(|routes| IngressSystemRouter { routes })
    }

    /// TLS configuration for an embedded listener, if configured by the host.
    pub fn tls_config(&self) -> Option<Arc<ServerConfig>> {
        self.tls.clone()
    }

    /// Host system routes and route extensions when embedded. Readiness uses the
    /// host's lifecycle and whether any model can serve a request.
    pub fn system_router(&self) -> Option<Router> {
        let routes = self.embedded_system_routes()?;
        let catalog = self.frontend.catalog().clone();
        Some(routes.router(move || catalog.has_any_ready_model()))
    }

    /// Primary model names and current transport-independent availability, sorted by name.
    pub fn models(&self) -> Vec<(String, bool)> {
        self.frontend.catalog().registered_model_readiness()
    }

    /// Whether new requests can be admitted and at least one model can serve.
    pub fn is_ready(&self) -> bool {
        self.frontend.lifecycle().observer().is_ready()
            && self.frontend.catalog().has_any_ready_model()
    }

    /// Wait until the host stops admitting new work.
    pub async fn draining(&self) {
        self.frontend.lifecycle().drain_token().cancelled().await;
    }

    /// Wait until admitted work drains or the configured deadline expires.
    pub async fn stopped(&self) {
        self.frontend.lifecycle().shutdown_token().cancelled().await;
    }

    /// Admit one request independent of its protocol or request family.
    /// Hold the guard through response delivery, or pass it to [`Admission::generate`].
    pub fn admit(&self) -> Result<Admission, IngressError> {
        let lifecycle = self.frontend.lifecycle();
        let permit = admit_inference(lifecycle.observer()).ok_or(IngressError::Draining)?;
        Ok(Admission {
            frontend: self.frontend.clone(),
            requirements: self.requirements.clone(),
            permit,
        })
    }
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum IngressError {
    #[error("frontend is draining")]
    Draining,
    #[error("request cancelled")]
    Cancelled,
    #[error(transparent)]
    Engine(#[from] anyhow::Error),
}

/// An admitted request. Dropping this guard releases the host's in-flight permit.
pub struct Admission {
    frontend: Arc<FrontendHandle>,
    requirements: Arc<EngineRequirements>,
    permit: InflightPermit,
}

/// A hosted inference stream. Dropping it early cancels the engine request.
pub type IngressStream<R> = Pin<Box<dyn Stream<Item = Result<Annotated<R>, IngressError>> + Send>>;

impl Admission {
    /// Whether another request can start on a connection holding this admission.
    pub fn is_accepting(&self) -> bool {
        self.permit.is_ready()
    }

    /// Find the model's engine by request type and submit the request.
    ///
    /// The transport owns wire validation and conversion. A missing request ID
    /// is generated. Cancel the token on client cancellation; the host also
    /// cancels active work at its stop deadline. Keep the stream alive through
    /// delivery of the response items so drain can account for them.
    pub async fn generate<Q: IngressRequest>(
        self,
        model: &str,
        request: Q,
        request_id: Option<String>,
        cancellation: CancellationToken,
    ) -> Result<IngressStream<Q::Response>, IngressError> {
        let stop = self.frontend.lifecycle().shutdown_token();
        let catalog = self.frontend.catalog();
        let (endpoint, engine, request) =
            request.lookup(catalog::ACCESS, catalog, model, &self.requirements)?;
        let request_id = request_id.unwrap_or_else(|| Uuid::new_v4().to_string());
        let mut context = Context::with_id_and_metadata(request, request_id, Default::default());
        let mut metrics = self
            .frontend
            .request_metrics()
            .clone()
            .create_inflight_guard(
                &catalog.resolve_canonical_name(model),
                endpoint,
                true,
                context.id(),
            );
        dynamo_preprocessor::request_metrics::attach(metrics.request_metrics(), &mut context);
        metrics.mark_error(ErrorType::Cancelled);
        let mut state = ActiveRequest {
            context: context.context(),
            metrics,
            _permit: self.permit,
            finished: false,
        };
        let mut engine_output = tokio::select! {
            biased;
            _ = stop.cancelled() => return Err(IngressError::Cancelled),
            _ = cancellation.cancelled() => return Err(IngressError::Cancelled),
            result = engine.generate(context) => match result {
                Ok(output) => output,
                Err(error) => {
                    state.metrics.mark_error(ErrorType::Internal);
                    return Err(error.into());
                }
            }
        };
        Ok(Box::pin(async_stream::stream! {
            loop {
                tokio::select! {
                    biased;
                    _ = stop.cancelled() => {
                        state.context.stop_generating();
                        yield Err(IngressError::Cancelled);
                        break;
                    }
                    _ = cancellation.cancelled() => {
                        state.context.stop_generating();
                        yield Err(IngressError::Cancelled);
                        break;
                    }
                    item = engine_output.next() => match item {
                        None => {
                            state.finish();
                            break;
                        }
                        Some(item) => {
                            if item.is_error() {
                                state.metrics.mark_error(ErrorType::Internal);
                                yield Ok(item);
                                break;
                            }
                            yield Ok(item);
                        }
                    }
                }
            }
        }))
    }
}

struct ActiveRequest {
    context: Arc<dyn AsyncEngineContext>,
    metrics: InflightGuard,
    _permit: InflightPermit,
    finished: bool,
}

impl ActiveRequest {
    fn finish(&mut self) {
        self.metrics.mark_ok();
        self.finished = true;
    }
}

impl Drop for ActiveRequest {
    fn drop(&mut self) {
        if !self.finished {
            self.context.stop_generating();
        }
    }
}

/// A registered typed request with a server-streaming engine in the hosted catalog.
/// Dynamo implements this trait for supported protocol types; transports do not.
pub trait IngressRequest: Data + catalog::Lookup<Self::Response> {
    type Response: Data;
}

/// An already-preprocessed request for a declared native generate format.
pub struct NativeGenerateRequest {
    pub capability: &'static str,
    pub request: PreprocessedRequest,
}

mod catalog {
    use super::*;

    pub struct Access(());
    pub(super) const ACCESS: Access = Access(());

    pub type Dispatch<Q, R> = (Endpoint, ServerStreamingEngine<Q, Annotated<R>>, Q);

    pub trait Lookup<R: Data>: Data + Sized {
        type Input: Data;

        fn lookup(
            self,
            access: Access,
            catalog: &ModelManager,
            model: &str,
            requirements: &EngineRequirements,
        ) -> anyhow::Result<Dispatch<Self::Input, R>>;
    }

    macro_rules! registered {
        ($request:ty, $response:ty, $endpoint:ident, $getter:ident) => {
            impl IngressRequest for $request {
                type Response = $response;
            }

            impl Lookup<$response> for $request {
                type Input = Self;

                fn lookup(
                    self,
                    _: Access,
                    catalog: &ModelManager,
                    model: &str,
                    _: &EngineRequirements,
                ) -> anyhow::Result<Dispatch<Self, $response>> {
                    Ok((Endpoint::$endpoint, catalog.$getter(model)?, self))
                }
            }
        };
    }

    registered!(
        NvCreateChatCompletionRequest,
        NvCreateChatCompletionStreamResponse,
        ChatCompletions,
        get_chat_completions_engine
    );
    registered!(
        NvCreateCompletionRequest,
        NvCreateCompletionResponse,
        Completions,
        get_completions_engine
    );
    registered!(
        NvCreateEmbeddingRequest,
        NvCreateEmbeddingResponse,
        Embeddings,
        get_embeddings_engine
    );
    registered!(
        NvCreateTensorRequest,
        NvCreateTensorResponse,
        Tensor,
        get_tensor_engine
    );

    impl IngressRequest for NativeGenerateRequest {
        type Response = LLMEngineOutput;
    }

    impl Lookup<LLMEngineOutput> for NativeGenerateRequest {
        type Input = PreprocessedRequest;

        fn lookup(
            self,
            _: Access,
            catalog: &ModelManager,
            model: &str,
            requirements: &EngineRequirements,
        ) -> anyhow::Result<Dispatch<PreprocessedRequest, LLMEngineOutput>> {
            anyhow::ensure!(
                requirements.contains(EngineKind::Generate(self.capability)),
                "undeclared native generate capability '{}'",
                self.capability
            );
            let engine = catalog.get_generate_engine_for_capability(model, self.capability)?;
            Ok((Endpoint::Generate, engine, self.request))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend_input::{FrontendCore, FrontendCoreConfig};
    use axum::{body::Body, http::Request};
    use dynamo_discovery::engines::StreamingEngineAdapter;
    use serde_json::json;
    use tower::ServiceExt;

    #[tokio::test]
    async fn local_echo_runner_registers_model_and_honors_shutdown() {
        struct Probe(CancellationToken);

        impl IngressTransport for Probe {
            fn name(&self) -> &'static str {
                "local-echo-probe"
            }

            fn engine_requirements(&self) -> EngineRequirements {
                [EngineKind::Completions].into_iter().collect()
            }

            fn requirements(&self) -> anyhow::Result<IngressRequirements> {
                let mut requirements = IngressRequirements::new(self.engine_requirements());
                requirements.system_routes = IngressSystemRoutes::Embedded;
                Ok(requirements)
            }

            async fn run(self, context: IngressContext) -> anyhow::Result<()> {
                assert_eq!(context.models(), vec![("probe-model".to_owned(), true)]);
                assert!(context.is_ready());
                let router = context.system_router().expect("embedded system routes");
                let health = || {
                    Request::get(format!(
                        "{}?require_model=true",
                        crate::http::service::health::configured_health_path()
                    ))
                    .body(Body::empty())
                    .unwrap()
                };
                assert_eq!(
                    router.clone().oneshot(health()).await.unwrap().status(),
                    axum::http::StatusCode::OK,
                );
                self.0.cancel();
                context.draining().await;
                assert!(matches!(context.admit(), Err(IngressError::Draining)));
                assert_eq!(
                    router.oneshot(health()).await.unwrap().status(),
                    axum::http::StatusCode::SERVICE_UNAVAILABLE,
                );
                context.stopped().await;
                Ok(())
            }
        }

        let shutdown = CancellationToken::new();
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            run_local_echo_ingress(Probe(shutdown.clone()), "probe-model", None, async {
                shutdown.cancelled().await;
                Ok(())
            }),
        )
        .await
        .unwrap()
        .unwrap();
    }

    #[tokio::test]
    async fn admitted_stream_outlives_drain_and_cancellation_releases_its_permit() {
        let core = FrontendCore::new(FrontendCoreConfig {
            metrics_prefix: None,
            cancel_token: None,
            discovery: None,
            runtime_metrics: None,
            router_id: None,
        })
        .unwrap();
        core.catalog()
            .add_completions_model(
                "echo",
                "echo",
                Arc::new(StreamingEngineAdapter::new(make_echo_engine())),
            )
            .unwrap();
        let context = IngressContext {
            frontend: core.handle().clone(),
            requirements: Arc::new([EngineKind::Completions].into_iter().collect()),
            tls: None,
            system_routes: None,
            request_template: None,
            in_process_model_name: None,
        };
        let admission = context.admit().unwrap();
        let controller = core.lifecycle_controller();
        controller.start_draining();
        assert!(matches!(context.admit(), Err(IngressError::Draining)));

        let request: NvCreateCompletionRequest =
            serde_json::from_value(json!({"model":"echo","prompt":"test","stream":true})).unwrap();
        let cancel = CancellationToken::new();
        let mut output = admission
            .generate("echo", request, None, cancel.clone())
            .await
            .unwrap();
        assert!(matches!(output.next().await, Some(Ok(_))));
        assert_eq!(controller.inflight_count(), 1);
        cancel.cancel();
        assert!(matches!(
            output.next().await,
            Some(Err(IngressError::Cancelled))
        ));
        drop(output);
        assert_eq!(controller.inflight_count(), 0);
    }
}
