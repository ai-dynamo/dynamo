// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental API for hosting a caller-owned ingress on the Dynamo frontend.

use std::{future::Future, net::SocketAddr, pin::Pin, sync::Arc};

use async_trait::async_trait;
use dynamo_discovery::{ModelManager, engines::make_echo_engine};
use dynamo_http_server::lifecycle::InflightPermit;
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

use super::EngineConfig;
use crate::frontend_input::{
    FrontendHandle, FrontendInput, InputHost, InputSetup, admit_inference, run_frontend_input,
};

/// A transport that owns its listeners and wire protocol, not discovery or routing.
pub trait IngressTransport: Send + 'static {
    fn name(&self) -> &'static str;

    /// Select the catalog engines the host should build for this transport.
    fn engine_requirements(&self) -> EngineRequirements;

    /// Serve until the transport exits or the host signals stop. Use the context
    /// to admit requests, and keep admitted responses alive through delivery.
    fn run(self, context: IngressContext) -> impl Future<Output = anyhow::Result<()>> + Send;
}

/// Run a custom transport. The optional plaintext companion listener serves
/// host health, liveness and metrics. Exiting the runner shuts down the supplied runtime.
pub async fn run_ingress(
    transport: impl IngressTransport,
    runtime: DistributedRuntime,
    engine: EngineConfig,
    system_listener: Option<SocketAddr>,
) -> anyhow::Result<()> {
    dynamo_frontend_protocols::parser_version::validate_parser_environment()?;
    let requirements = transport.engine_requirements();
    run_frontend_input(
        Adapter {
            transport,
            requirements,
            system_listener,
        },
        runtime,
        engine,
        Default::default(),
        Vec::new(),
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
    requirements: EngineRequirements,
    system_listener: Option<SocketAddr>,
}

#[async_trait]
impl<T: IngressTransport> FrontendInput for Adapter<T> {
    fn name(&self) -> &'static str {
        self.transport.name()
    }

    fn configure(&self, _config: &LocalModel, setup: &mut InputSetup) -> anyhow::Result<()> {
        setup
            .require_engines(self.requirements.clone())
            .enable_chat_engine_factory();
        if let Some(address) = self.system_listener {
            setup.host_system_routes(address.ip().to_string(), address.port(), |catalog| {
                catalog
                    .request_models()
                    .any(|(_, model)| model.is_ready_to_serve())
            });
        }
        Ok(())
    }

    async fn run(self: Box<Self>, host: InputHost) -> anyhow::Result<()> {
        self.transport
            .run(IngressContext {
                frontend: host.frontend(),
                requirements: Arc::new(self.requirements),
            })
            .await
    }
}

/// Read-only model and request services for the hosted transport.
#[derive(Clone)]
pub struct IngressContext {
    frontend: Arc<FrontendHandle>,
    requirements: Arc<EngineRequirements>,
}

impl IngressContext {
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
    use dynamo_discovery::engines::StreamingEngineAdapter;
    use serde_json::json;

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

            async fn run(self, context: IngressContext) -> anyhow::Result<()> {
                assert_eq!(context.models(), vec![("probe-model".to_owned(), true)]);
                assert!(context.is_ready());
                self.0.cancel();
                context.draining().await;
                assert!(matches!(context.admit(), Err(IngressError::Draining)));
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
