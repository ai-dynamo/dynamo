// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental API for hosting a caller-owned ingress on the Dynamo frontend.

use std::{future::Future, net::SocketAddr, pin::Pin, sync::Arc};

use async_trait::async_trait;
use axum::Router;
use dynamo_discovery::{CommittedCatalog, ModelManager, engines::make_echo_engine};
use dynamo_http_server::lifecycle::InflightPermit;
use dynamo_kv_router::plugins::host::RouterPlugins;
use dynamo_metrics::request::{Endpoint, ErrorType, InflightGuard};
use dynamo_model_card::local_model::{LocalModel, LocalModelBuilder};
use dynamo_runtime::{
    DistributedRuntime, Runtime,
    distributed::DistributedConfig,
    pipeline::{
        AsyncEngineContext, AsyncEngineContextProvider, Context, Data, ServerStreamingEngine,
    },
};
use futures::{Stream, StreamExt};
use tokio_rustls::rustls::ServerConfig;
use uuid::Uuid;

pub use dynamo_discovery::types::Annotated;
pub use dynamo_discovery::{EngineKind, EngineRequirements};
pub use dynamo_frontend_protocols::{
    openai::{
        chat_completions::{NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse},
        completions::{NvCreateCompletionRequest, NvCreateCompletionResponse},
        embeddings::{NvCreateEmbeddingRequest, NvCreateEmbeddingResponse},
    },
    tensor::{NvCreateTensorRequest, NvCreateTensorResponse},
    worker::{llm_backend::LLMEngineOutput, preprocessor::PreprocessedRequest},
};
pub use dynamo_runtime::CancellationToken;

pub use crate::frontend_input::extension::{
    FrontendExtensionContext, FrontendRouteExtension, FrontendRouteSet,
};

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
    pub(crate) enable_chat_engine_factory: bool,
}

impl IngressRequirements {
    pub fn new(engines: EngineRequirements) -> Self {
        Self {
            engines,
            system_routes: IngressSystemRoutes::None,
            model_name: IngressModelName::Display,
            enable_rl_worker_discovery: true,
            enable_chat_engine_factory: true,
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
pub struct IngressReadiness<'a>(pub(crate) &'a CommittedCatalog);

impl IngressReadiness<'_> {
    /// Registered request names (including aliases) and their serving readiness.
    pub fn models(&self) -> impl Iterator<Item = (&str, bool)> {
        self.0
            .request_models()
            .map(|(name, model)| (name, model.is_ready_to_serve()))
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

pub(crate) async fn run_ingress_with_plugins(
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
}

impl IngressContext {
    pub(crate) fn frontend(&self) -> &Arc<FrontendHandle> {
        &self.frontend
    }

    pub(crate) fn take_embedded_system_routes(&mut self) -> Option<SystemRoutes> {
        self.system_routes.take().map(Arc::unwrap_or_clone)
    }

    /// TLS configuration for an embedded listener, if configured by the host.
    pub fn tls_config(&self) -> Option<Arc<ServerConfig>> {
        self.tls.clone()
    }

    /// Host system routes and route extensions when embedded. Readiness uses the
    /// host's lifecycle and whether any model can serve a request.
    pub fn system_router(&self) -> Option<Router> {
        let routes = self.system_routes.as_ref()?;
        let catalog = self.frontend.catalog().clone();
        Some(
            routes
                .router
                .clone()
                .with_state(Arc::new(move || catalog.has_any_ready_model())),
        )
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
