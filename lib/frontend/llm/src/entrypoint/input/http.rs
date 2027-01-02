// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_kv_router::plugins::host::RouterPlugins;
use dynamo_kv_router::plugins::request_classifier::RequestClassifierFactory;
use dynamo_runtime::DistributedRuntime;

use crate::{
    entrypoint::{
        EngineConfig,
        ingress::{
            EngineKind, EngineRequirements, FrontendRouteExtension, IngressContext,
            IngressRequirements, IngressSystemRoutes, IngressTransport, ModelType,
            run_ingress_with_plugins,
        },
    },
    http::service::service_v2::{self, HttpServiceConfigBuilder},
};

/// Dynamo's complete discovery-backed HTTP frontend.
///
/// The default frontend resolves worker selection from its configuration.
/// Statically linked plugins install together through [`Self::plugins`].
#[derive(Default)]
pub struct HttpFrontend {
    frontend_route_extensions: Vec<FrontendRouteExtension>,
    plugins: RouterPlugins,
}

impl HttpFrontend {
    /// Install a resolved plugin bundle for all routers created by this frontend.
    ///
    /// This replaces all previously configured plugins. Call this before
    /// [`Self::request_classifier_factory`] to retain the override made by that setter.
    pub fn plugins(mut self, plugins: RouterPlugins) -> Self {
        self.plugins = plugins;
        self
    }

    /// Add system route extensions to the frontend.
    pub fn frontend_route_extensions(
        mut self,
        frontend_route_extensions: Vec<FrontendRouteExtension>,
    ) -> Self {
        self.frontend_route_extensions = frontend_route_extensions;
        self
    }

    /// Install one catalog-created request classifier per routed decode or aggregated model.
    pub fn request_classifier_factory(mut self, factory: RequestClassifierFactory) -> Self {
        self.plugins = self.plugins.with_request_classifier(factory);
        self
    }

    /// Run the frontend until it exits.
    pub async fn run(
        self,
        distributed_runtime: DistributedRuntime,
        engine_config: EngineConfig,
    ) -> anyhow::Result<()> {
        run_ingress_with_plugins(
            HttpInput::new(&engine_config),
            distributed_runtime,
            engine_config,
            None,
            self.plugins,
            self.frontend_route_extensions,
        )
        .await
    }
}

/// Whether the engine-native generate routes are on regardless of their
/// environment switches. `requirements` reads it to tell the model watcher which
/// capabilities to ask workers for, and the service builder to mount the
/// routes, so the two cannot disagree.
const ENABLE_ENGINE_APIS: bool = false;

/// The OpenAI compatible HTTP server as a frontend input.
struct HttpInput {
    builder: HttpServiceConfigBuilder,
    systemone_enabled: bool,
    models_are_discovered: bool,
}

impl HttpInput {
    fn new(engine: &EngineConfig) -> Self {
        let model = engine.local_model();
        let mut builder = HttpServiceConfigBuilder::default().port(model.http_port());
        if let Some(http_host) = model.http_host() {
            builder = builder.host(http_host);
        }
        Self {
            builder: builder
                .with_request_template(model.request_template())
                .migration_limit(model.migration_limit())
                .batch_gateway_url(model.batch_gateway_url().map(str::to_owned))
                .frontend_api_config(model.frontend_api_config().clone())
                .enable_engine_apis(ENABLE_ENGINE_APIS),
            systemone_enabled: model.frontend_api_config().systemone_enabled(),
            models_are_discovered: matches!(engine, EngineConfig::Dynamic { .. }),
        }
    }
}

impl IngressTransport for HttpInput {
    fn name(&self) -> &'static str {
        "http"
    }

    fn requirements(&self) -> anyhow::Result<IngressRequirements> {
        let mut engines = EngineRequirements::standard();
        if self.systemone_enabled {
            engines.insert(EngineKind::Decision);
        }
        for kind in service_v2::generate_engine_requirements(ENABLE_ENGINE_APIS)? {
            engines.insert(kind);
        }
        let mut requirements = IngressRequirements::new(engines);
        requirements.system_routes = IngressSystemRoutes::Embedded;
        Ok(requirements)
    }

    async fn run(self, context: IngressContext) -> anyhow::Result<()> {
        let system_routes = context
            .embedded_system_routes()
            .ok_or_else(|| anyhow::anyhow!("HTTP input requires embedded system routes"))?;
        let http_service = self.builder.build_hosted(&context, system_routes)?;
        if self.models_are_discovered {
            // Enable and disable routes as models come and go. Subscribe before the
            // first look at the catalog, so no change between the two is missed.
            let mut model_changes = context.model_changes();
            let service = http_service.clone();
            let _endpoint_enabler_task = tokio::spawn(async move {
                let mut served = ModelType::empty();
                loop {
                    if let Err(error) = service.sync_model_endpoints(&mut served) {
                        tracing::error!(%error, "failed to update HTTP endpoints");
                    }
                    if !model_changes.changed().await {
                        break;
                    }
                }
            });
        } else {
            http_service.enable_in_process_model_endpoints()?;
        }
        tracing::debug!(
            "Supported routes: {:?}",
            http_service
                .route_docs()
                .iter()
                .map(|rd| rd.to_string())
                .collect::<Vec<String>>()
        );

        http_service.run(context.connection_close_grace()).await
    }
}

/// Build and run an HTTP service
pub async fn run(
    distributed_runtime: DistributedRuntime,
    engine_config: EngineConfig,
) -> anyhow::Result<()> {
    HttpFrontend::default()
        .run(distributed_runtime, engine_config)
        .await
}

/// Build and run an HTTP service with additional system route extensions.
pub async fn run_with_frontend_route_extensions(
    distributed_runtime: DistributedRuntime,
    engine_config: EngineConfig,
    frontend_route_extensions: Vec<FrontendRouteExtension>,
) -> anyhow::Result<()> {
    HttpFrontend::default()
        .frontend_route_extensions(frontend_route_extensions)
        .run(distributed_runtime, engine_config)
        .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::service::service_v2::HttpService;
    use dynamo_discovery::engines::{StreamingEngineAdapter, make_echo_engine};
    use dynamo_discovery::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine;
    use dynamo_kv_router::config::KvRouterConfig;
    use dynamo_model_card::endpoint_type::EndpointType;
    use dynamo_model_card::router_config::RouterConfig;
    use std::sync::Arc;

    #[tokio::test]
    async fn configured_classifier_requires_installed_plugin() {
        use dynamo_model_card::local_model::LocalModelBuilder;
        use dynamo_runtime::{Runtime, distributed::DistributedConfig, pipeline::RouterMode};

        let policy_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(policy_file.path(), "request_classifier:\n  type: test\n").unwrap();
        let model = LocalModelBuilder::default()
            .router_config(Some(RouterConfig::new(
                RouterMode::KV,
                KvRouterConfig {
                    router_policy_config: Some(policy_file.path().display().to_string()),
                    ..Default::default()
                },
            )))
            .build()
            .await
            .unwrap();
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let error = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            HttpFrontend::default().run(
                drt.clone(),
                EngineConfig::Dynamic {
                    model: Box::new(model.clone()),
                    chat_engine_factory: None,
                    prefill_load_estimator: None,
                },
            ),
        )
        .await
        .expect("must reject missing classifier before serving")
        .unwrap_err();
        assert!(error.to_string().contains("configured but not installed"));
        let error = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            super::super::grpc::run(
                drt,
                EngineConfig::Dynamic {
                    model: Box::new(model),
                    chat_engine_factory: None,
                    prefill_load_estimator: None,
                },
            ),
        )
        .await
        .expect("gRPC must also reject the missing classifier before serving")
        .unwrap_err();
        assert!(error.to_string().contains("configured but not installed"));
        runtime.shutdown();
    }

    #[tokio::test]
    #[serial_test::serial(request_trace_lifecycle)]
    async fn http_bind_failure_shuts_down_dynamic_and_in_process_runtimes() {
        use dynamo_model_card::local_model::LocalModelBuilder;
        use dynamo_runtime::{Runtime, distributed::DistributedConfig};
        use std::time::Duration;

        for dynamic in [true, false] {
            let occupied = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let model = Box::new(
                LocalModelBuilder::default()
                    .model_name(Some("bind-failure".to_string()))
                    .http_host(Some("127.0.0.1".to_string()))
                    .http_port(occupied.local_addr().unwrap().port())
                    .build()
                    .await
                    .unwrap(),
            );
            let engine_config = if dynamic {
                EngineConfig::Dynamic {
                    model,
                    chat_engine_factory: None,
                    prefill_load_estimator: None,
                }
            } else {
                EngineConfig::InProcessText {
                    engine: make_echo_engine(),
                    model,
                }
            };
            let drt = DistributedRuntime::new(
                Runtime::from_current().unwrap(),
                DistributedConfig::process_local(),
            )
            .await
            .unwrap();
            let shutdown = drt.primary_token();

            let error = tokio::time::timeout(Duration::from_secs(5), run(drt, engine_config))
                .await
                .expect("HTTP run must return after an occupied-port bind failure")
                .expect_err("the occupied HTTP port must prevent server startup");
            assert!(
                error.to_string().contains("already in use"),
                "expected an HTTP bind error (dynamic={dynamic}), got {error:#}"
            );
            tokio::time::timeout(Duration::from_secs(5), shutdown.cancelled())
                .await
                .expect("HTTP bind failure must initiate runtime shutdown");
        }
    }

    #[tokio::test]
    #[serial_test::serial(request_trace_lifecycle)]
    async fn an_in_process_engine_is_served_through_the_host() {
        use dynamo_model_card::local_model::LocalModelBuilder;
        use dynamo_runtime::{Runtime, distributed::DistributedConfig};
        use std::time::Duration;

        let port = {
            let free = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            free.local_addr().unwrap().port()
        };
        let model = Box::new(
            LocalModelBuilder::default()
                .model_name(Some("in-process-model".to_string()))
                .http_host(Some("127.0.0.1".to_string()))
                .http_port(port)
                .build()
                .await
                .unwrap(),
        );
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let frontend = tokio::spawn(run(
            drt.clone(),
            EngineConfig::InProcessText {
                engine: make_echo_engine(),
                model,
            },
        ));

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://127.0.0.1:{port}");
        let health_url = format!(
            "{base}{}?require_model=true",
            crate::http::service::health::configured_health_path()
        );
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                match client.get(&health_url).send().await {
                    Ok(response) if response.status().is_success() => break,
                    _ => tokio::time::sleep(Duration::from_millis(50)).await,
                }
            }
        })
        .await
        .expect("the frontend must become healthy");

        let response = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&serde_json::json!({
                "model": "in-process-model",
                "messages": [{"role": "user", "content": "hello"}],
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let body: serde_json::Value = response.json().await.unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], "hello");

        let metrics = client
            .get(format!("{base}/metrics"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(
            metrics.contains("dynamo_frontend_requests_total"),
            "the host's registry is served on the input's listener"
        );
        assert!(metrics.lines().any(|line| {
            line.starts_with("dynamo_frontend_requests_total{")
                && line.contains("model=\"in-process-model\"")
                && line.contains("endpoint=\"chat_completions\"")
                && line.contains("request_type=\"unary\"")
                && line.contains("status=\"success\"")
                && line.contains("error_type=\"\"")
                && line.ends_with(" 1")
        }));

        drt.shutdown();
        tokio::time::timeout(Duration::from_secs(10), frontend)
            .await
            .expect("the frontend must stop when the runtime shuts down")
            .unwrap()
            .unwrap();
    }

    fn chat_engine() -> OpenAIChatCompletionsStreamingEngine {
        Arc::new(StreamingEngineAdapter::new(make_echo_engine()))
    }

    #[test]
    fn unloading_one_adapter_keeps_chat_enabled_for_the_base_model() {
        let service = Arc::new(HttpService::builder().build().unwrap());
        let manager = service.model_manager();
        manager
            .add_chat_completions_model("base-model", "ck-base", chat_engine())
            .unwrap();
        manager
            .add_chat_completions_model("base-model-adapter", "ck-adapter", chat_engine())
            .unwrap();

        let mut served = ModelType::empty();
        service.sync_model_endpoints(&mut served).unwrap();
        assert!(service.model_endpoint_enabled(EndpointType::Chat));
        assert!(service.model_endpoint_enabled(EndpointType::Responses));
        assert!(service.model_endpoint_enabled(EndpointType::AnthropicMessages));

        manager.remove_model("base-model-adapter");
        service.sync_model_endpoints(&mut served).unwrap();
        assert!(
            service.model_endpoint_enabled(EndpointType::Chat),
            "unloading one adapter must leave /v1/chat/completions serving the base model"
        );
        assert!(
            service.model_endpoint_enabled(EndpointType::Responses),
            "unloading one adapter must leave /v1/responses serving the base model"
        );
        assert!(
            service.model_endpoint_enabled(EndpointType::AnthropicMessages),
            "unloading one adapter must leave /v1/messages serving the base model"
        );

        manager.remove_model("base-model");
        service.sync_model_endpoints(&mut served).unwrap();
        assert!(
            !service.model_endpoint_enabled(EndpointType::Chat),
            "removing the last chat model must disable /v1/chat/completions"
        );
        assert!(
            !service.model_endpoint_enabled(EndpointType::Responses),
            "removing the last chat model must disable /v1/responses"
        );
        assert!(
            !service.model_endpoint_enabled(EndpointType::AnthropicMessages),
            "removing the last chat model must disable /v1/messages"
        );
    }
}
