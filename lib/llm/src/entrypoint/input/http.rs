// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_kv_router::plugins::host::RouterPlugins;
use dynamo_kv_router::plugins::request_classifier::RequestClassifierFactory;
use std::path::Path;

use async_trait::async_trait;

use crate::{
    entrypoint::EngineConfig,
    frontend_input::{
        FrontendInput, InProcessModelName, InputHost, InputRequirements, run_frontend_input,
    },
    http::service::{
        FrontendRouteExtension,
        service_v2::{self, HostedHttpService},
    },
};
use dynamo_model_card::{local_model::LocalModel, model_type::ModelType};
use dynamo_runtime::DistributedRuntime;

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
        run_frontend_input(
            HttpInput {
                frontend_route_extensions: self.frontend_route_extensions,
            },
            distributed_runtime,
            engine_config,
            self.plugins,
        )
        .await
    }
}

/// The OpenAI compatible HTTP server as a frontend input.
struct HttpInput {
    frontend_route_extensions: Vec<FrontendRouteExtension>,
}

#[async_trait]
impl FrontendInput for HttpInput {
    fn name(&self) -> &'static str {
        "http"
    }

    fn requirements(&self, config: &LocalModel) -> anyhow::Result<InputRequirements> {
        Ok(InputRequirements {
            generate_engine_capabilities: service_v2::generate_engine_capabilities(false)?,
            systemone_enabled: config.frontend_api_config().systemone_enabled(),
            // This server puts the system routes on its own listener.
            system_routes: None,
            chat_engine_factory: true,
            graceful_shutdown: true,
            publish_frontend_load: true,
            rl_worker_discovery: true,
            in_process_model_name: InProcessModelName::Display,
        })
    }

    async fn run(self: Box<Self>, host: InputHost) -> anyhow::Result<()> {
        let http_service = build_http_service(&host, self.frontend_route_extensions)?;
        if host.models_are_discovered() {
            // Enable and disable routes as models come and go. Subscribe before the
            // first look at the catalog, so no change between the two is missed.
            let mut model_changes = host.frontend().model_changes();
            let service = http_service.clone();
            let _endpoint_enabler_task = tokio::spawn(async move {
                let mut served = ModelType::empty();
                loop {
                    if let Err(error) = service.sync_model_endpoints(&mut served) {
                        tracing::error!(%error, "failed to update HTTP endpoints");
                    }
                    if model_changes.changed().await.is_err() {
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

        http_service.run(host.shutdown_token()).await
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

fn build_http_service(
    host: &InputHost,
    frontend_route_extensions: Vec<FrontendRouteExtension>,
) -> anyhow::Result<HostedHttpService> {
    let local_model = host.config();
    let mut http_service_builder = match (
        local_model.tls_cert_path(),
        local_model.tls_key_path(),
        local_model.tls_client_ca_cert_path(),
    ) {
        (Some(tls_cert_path), Some(tls_key_path), tls_client_ca_cert_path) => {
            if !tls_cert_path.exists() {
                anyhow::bail!("TLS certificate not found: {}", tls_cert_path.display());
            }
            if !tls_key_path.exists() {
                anyhow::bail!("TLS key not found: {}", tls_key_path.display());
            }
            if let Some(client_ca_cert_path) = tls_client_ca_cert_path
                && !client_ca_cert_path.exists()
            {
                anyhow::bail!(
                    "TLS client CA certificate not found: {}",
                    client_ca_cert_path.display()
                );
            }
            service_v2::HttpService::builder()
                .enable_tls(true)
                .tls_cert_path(Some(tls_cert_path.to_path_buf()))
                .tls_key_path(Some(tls_key_path.to_path_buf()))
                .tls_client_ca_cert_path(tls_client_ca_cert_path.map(Path::to_path_buf))
                .port(local_model.http_port())
        }
        (None, None, None) => service_v2::HttpService::builder().port(local_model.http_port()),
        (None, None, Some(_)) => {
            anyhow::bail!("--tls-client-ca-cert-path requires --tls-cert-path and --tls-key-path");
        }
        (_, _, _) => {
            // CLI should prevent us ever getting here
            anyhow::bail!(
                "Both --tls-cert-path and --tls-key-path must be provided together to enable TLS"
            );
        }
    };
    if let Some(http_host) = local_model.http_host() {
        http_service_builder = http_service_builder.host(http_host);
    }
    http_service_builder =
        http_service_builder.with_request_template(local_model.request_template());
    http_service_builder = http_service_builder
        .migration_limit(local_model.migration_limit())
        .batch_gateway_url(local_model.batch_gateway_url().map(str::to_owned))
        .frontend_api_config(local_model.frontend_api_config().clone());
    for extension in frontend_route_extensions {
        http_service_builder = http_service_builder.add_frontend_route_extension_arc(extension);
    }
    // The host owns the model catalog, the request metrics and the system routes;
    // this server serves from them.
    http_service_builder.build_hosted(host.frontend())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::{StreamingEngineAdapter, make_echo_engine};
    use crate::http::service::service_v2::HttpService;
    use dynamo_frontend_protocols::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine;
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

    // `run` takes a `request_trace::ActiveInput` registration, which is
    // process-wide, so this shares a serialization group with the request-trace
    // lifecycle test rather than racing it for the last release.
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

    /// The whole path through the frontend host, with no worker: the host fills
    /// the catalog with the in-process engine, the HTTP input turns its routes on,
    /// and a request reaches the engine. The system routes are on the same
    /// listener.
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

        let client = reqwest::Client::new();
        let base = format!("http://127.0.0.1:{port}");
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                match client.get(format!("{base}/health")).send().await {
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

    /// Endpoint flags are process-wide, and an adapter serves the same routes as
    /// its base model. Disabling chat when one adapter unloads would answer `404`
    /// on `/v1/chat/completions` for the base model and every sibling adapter that
    /// is still registered, so the retraction follows the live catalog.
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

        // The host changes the catalog before it signals the change, so the
        // frontend observes the post-removal catalog.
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
    }
}
