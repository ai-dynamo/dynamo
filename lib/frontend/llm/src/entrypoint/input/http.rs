// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_kv_router::plugins::host::RouterPlugins;
use dynamo_kv_router::plugins::request_classifier::RequestClassifierFactory;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::{
    entrypoint::{EngineConfig, input::common},
    http::service::{
        FrontendRouteExtension,
        service_v2::{self, HttpService},
    },
};
use dynamo_discovery::types::openai::chat_completions::{
    NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
};
use dynamo_discovery::{
    ChatEngineFactoryCallback, ModelManager, ModelUpdate, ModelWatcher,
    engines::StreamingEngineAdapter,
};
use dynamo_model_card::{
    endpoint_type::EndpointType,
    local_model::{NativeParserOverrides, runtime_config::TokenizerBackend},
    model_type::ModelType,
    router_config::RouterConfig,
};
use dynamo_router_host::plugins::RouterPluginBuilder;
use dynamo_runtime::DistributedRuntime;
use dynamo_runtime::metrics::MetricsHierarchy;
use dynamo_runtime::namespace::NamespaceFilter;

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
        if self.plugins.request_classifier().is_some()
            && !engine_config
                .local_model()
                .router_config()
                .router_mode
                .is_kv_routing()
        {
            anyhow::bail!("request classifiers require --router-mode kv");
        }
        if self.plugins.has_custom_plugins()
            && !matches!(&engine_config, EngineConfig::Dynamic { .. })
        {
            anyhow::bail!("custom router plugins require a dynamic engine");
        }

        // Hosts that pass no resolved plugins resolve the policy file later, so read its
        // selection from the config as well.
        let router_config = engine_config.local_model().router_config();
        if router_config.router_mode.is_kv_routing()
            && !self.plugins.has_custom_worker_selection()
            && matches!(
                router_config
                    .kv_router_config
                    .selected_worker_selection_policy_instance(),
                Ok(None)
            )
        {
            tracing::warn!(
                "Starting with Dynamo 1.8, --router-mode kv will default to the two-tier cost \
                 function (dynamo-two-tier-cost-fn). To keep the current cost function, select a \
                 dynamo-default-cost-fn instance in --router-policy-config."
            );
        }

        let plugins = RouterPluginBuilder::new(self.plugins);
        let router_config = engine_config.local_model().router_config();
        plugins.validate_config(&router_config.kv_router_config)?;
        dynamo_router_host::check_hint_policies_route_on_kv_path(
            router_config.router_mode,
            &router_config.kv_router_config,
            &dynamo_router_host::EVERY_ROLE,
        )?;

        // Callers that reach the frontend without going through `run_input`
        // still have to drain the trace sinks before the process exits. The
        // registration is reference counted, so arriving through `run_input`
        // simply nests inside its guard and drains once, at the outer one. It
        // is taken before initialization because `spawn_workers` reads the
        // registration count to decide whether the process-wide sinks follow
        // this runtime's token.
        let active_input = dynamo_telemetry::request_trace::ActiveInput::register();

        super::initialize_input(&distributed_runtime, &engine_config).await;

        let result = run_with_router_plugins(
            distributed_runtime,
            engine_config,
            self.frontend_route_extensions,
            plugins,
        )
        .await;

        active_input.release_and_drain().await;

        result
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

async fn run_with_router_plugins(
    distributed_runtime: DistributedRuntime,
    engine_config: EngineConfig,
    frontend_route_extensions: Vec<FrontendRouteExtension>,
    plugins: RouterPluginBuilder,
) -> anyhow::Result<()> {
    let local_model = engine_config.local_model();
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
        http_service_builder.cancel_token(Some(distributed_runtime.primary_token()));
    http_service_builder =
        http_service_builder.with_request_template(engine_config.local_model().request_template());
    http_service_builder = http_service_builder
        .metrics_config(local_model.metrics_config().clone())
        .migration_limit(local_model.migration_limit())
        .batch_gateway_url(local_model.batch_gateway_url().map(str::to_owned))
        .frontend_api_config(local_model.frontend_api_config().clone());
    // Share the DRT's metrics registry: the HTTP service attaches its own
    // registry to it, so the DRT's OTLP export includes the frontend's metrics,
    // and /metrics (default port 8000) serves the merged tree, including
    // component-scoped metrics such as KvIndexerMetrics.
    http_service_builder =
        http_service_builder.drt_metrics(Some(distributed_runtime.get_metrics_registry().clone()));

    // Wire DRT discovery so that router metrics (dynamo_router_*) are registered
    // with the instance_id as the router_id label.
    http_service_builder =
        http_service_builder.drt_discovery(Some(distributed_runtime.discovery()));
    http_service_builder = http_service_builder
        .runtime(Some(distributed_runtime.clone()))
        .namespace(local_model.namespace().map(str::to_owned));
    for extension in frontend_route_extensions {
        http_service_builder = http_service_builder.add_frontend_route_extension_arc(extension);
    }

    let http_service = match engine_config {
        EngineConfig::Dynamic {
            ref model,
            ref chat_engine_factory,
            ref prefill_load_estimator,
        } => {
            // Pass the discovery client so the /health endpoint can query active instances
            http_service_builder =
                http_service_builder.discovery(Some(distributed_runtime.discovery()));
            let http_service = http_service_builder.build()?;

            let router_config = model.router_config();
            let migration_limit = model.migration_limit();
            let migration_max_seq_len = model.migration_max_seq_len();
            // Listen for models registering themselves, add them to HTTP service
            // Create namespace filter from model configuration
            let namespace_filter = NamespaceFilter::from_namespace_and_prefix(
                model.namespace(),
                model.namespace_prefix(),
            );
            let local_model_path =
                (!model.path().as_os_str().is_empty()).then(|| model.path().to_path_buf());
            let generate_engine_capabilities = http_service.generate_engine_capabilities();
            let systemone_enabled = http_service.state().systemone_enabled();
            run_watcher(
                distributed_runtime.clone(),
                http_service.state().manager_clone(),
                router_config.clone(),
                migration_limit,
                migration_max_seq_len,
                namespace_filter,
                Arc::new(http_service.clone()),
                http_service.state().metrics_clone(),
                chat_engine_factory.clone(),
                prefill_load_estimator.clone(),
                local_model_path,
                model.runtime_config().tokenizer_backend,
                model.runtime_config().tokenizer_fallback_enabled,
                model.native_parser_overrides().clone(),
                generate_engine_capabilities,
                systemone_enabled,
                plugins,
            )
            .await?;
            http_service
        }
        EngineConfig::InProcessText { engine, model, .. } => {
            let http_service = http_service_builder.build()?;
            let engine = Arc::new(StreamingEngineAdapter::new(engine));
            let manager = http_service.model_manager();
            let checksum = model.card().mdcsum();
            manager.add_model(
                dynamo_discovery::engine_kind::Completions,
                model.display_name(),
                checksum,
                engine.clone(),
            )?;
            manager.add_model(
                dynamo_discovery::engine_kind::Chat,
                model.display_name(),
                checksum,
                engine,
            )?;

            enable_in_process_model_endpoints(&http_service)?;
            http_service
        }
        EngineConfig::InProcessTokens {
            engine: inner_engine,
            model,
            ..
        } => {
            let http_service = http_service_builder.build()?;
            let manager = http_service.model_manager();
            let checksum = model.card().mdcsum();

            let tokenizer = model.card().tokenizer()?;
            let chat_pipeline = common::build_pipeline::<
                NvCreateChatCompletionRequest,
                NvCreateChatCompletionStreamResponse,
            >(model.card(), inner_engine.clone(), tokenizer.clone())
            .await?;
            manager.add_model(
                dynamo_discovery::engine_kind::Chat,
                model.display_name(),
                checksum,
                chat_pipeline,
            )?;

            let cmpl_pipeline =
                common::build_completions_pipeline(model.card(), inner_engine, tokenizer)?;
            manager.add_model(
                dynamo_discovery::engine_kind::Completions,
                model.display_name(),
                checksum,
                cmpl_pipeline,
            )?;
            enable_in_process_model_endpoints(&http_service)?;
            http_service
        }
    };
    tracing::debug!(
        "Supported routes: {:?}",
        http_service
            .route_docs()
            .iter()
            .map(|rd| rd.to_string())
            .collect::<Vec<String>>()
    );

    let _graceful_task = distributed_runtime.register_graceful_task();
    let run_result = http_service.run(distributed_runtime.child_token()).await;

    // Initiate runtime shutdown whenever the server exits, including bind
    // failures, for both discovery-backed and in-process engines.
    distributed_runtime.shutdown();

    run_result?;
    Ok(())
}

fn enable_in_process_model_endpoints(http_service: &HttpService) -> anyhow::Result<()> {
    for endpoint_type in EndpointType::all() {
        if !matches!(endpoint_type, EndpointType::Batch | EndpointType::SystemOne) {
            http_service.enable_model_endpoint(endpoint_type, true)?;
        }
    }
    Ok(())
}

/// Spawns a task that watches for new models in store,
/// and registers them with the ModelManager so that the HTTP service can use them.
#[allow(clippy::too_many_arguments)]
async fn run_watcher(
    runtime: DistributedRuntime,
    model_manager: Arc<ModelManager>,
    router_config: RouterConfig,
    migration_limit: u32,
    migration_max_seq_len: Option<u32>,
    namespace_filter: NamespaceFilter,
    http_service: Arc<HttpService>,
    metrics: Arc<dynamo_metrics::request::Metrics>,
    chat_engine_factory: Option<ChatEngineFactoryCallback>,
    prefill_load_estimator: Option<Arc<dyn dynamo_scheduler::host::PrefillLoadEstimator>>,
    local_model_path: Option<PathBuf>,
    tokenizer_backend: Option<TokenizerBackend>,
    tokenizer_fallback_enabled: Option<bool>,
    native_parser_overrides: NativeParserOverrides,
    generate_engine_capabilities: Vec<&'static str>,
    systemone_enabled: bool,
    plugins: RouterPluginBuilder,
) -> anyhow::Result<()> {
    // Start the LoRA allocation controller when LoRA serving is enabled. The
    // controller itself is additionally gated on the allocation config
    // (DYN_LORA_ALLOCATION_ENABLED) inside `start_lora_controller`.
    if dynamo_lora::lora_serving_enabled() {
        let cancel_token = runtime.primary_token();
        let _controller_handle = model_manager.start_lora_controller(cancel_token);
    }

    let mut watch_obj = ModelWatcher::new_with_plugins(
        runtime.clone(),
        model_manager,
        router_config,
        migration_limit,
        migration_max_seq_len,
        chat_engine_factory,
        prefill_load_estimator,
        metrics.clone(),
        plugins,
    );
    watch_obj.set_local_model_path(local_model_path);
    watch_obj.set_tokenizer_backend(tokenizer_backend);
    watch_obj.set_tokenizer_fallback_enabled(tokenizer_fallback_enabled);
    watch_obj.set_native_parser_overrides(native_parser_overrides);
    watch_obj.set_generate_engine_capabilities(generate_engine_capabilities);
    watch_obj.set_systemone_enabled(systemone_enabled);
    tracing::debug!("Waiting for remote model");
    let discovery = runtime.discovery();
    let discovery_stream = discovery
        .list_and_watch(
            namespace_filter.model_query(),
            Some(runtime.primary_token()),
        )
        .await?;

    // Create a channel to receive model type updates
    let (tx, mut rx) = tokio::sync::mpsc::channel(32);
    watch_obj.set_notify_on_model_update(tx);
    let watch_obj = Arc::new(watch_obj);

    // Spawn a task to watch for model type changes and update HTTP service endpoints and metrics
    let _endpoint_enabler_task = tokio::spawn(async move {
        while let Some(model_update) = rx.recv().await {
            if let Err(error) = update_http_endpoints(http_service.clone(), model_update.clone()) {
                tracing::error!(%error, "failed to update HTTP endpoints");
            }
            update_model_metrics(model_update, metrics.clone(), migration_limit);
        }
    });

    // Pass the discovery stream to the watcher
    let _watcher_task = tokio::spawn(async move {
        watch_obj.watch(discovery_stream, namespace_filter).await;
    });

    Ok(())
}

/// Updates HTTP service endpoints based on available model types
fn update_http_endpoints(service: Arc<HttpService>, model_type: ModelUpdate) -> anyhow::Result<()> {
    tracing::debug!(
        "Updating HTTP service endpoints for model type: {:?}",
        model_type
    );
    match model_type {
        ModelUpdate::Added(card) => {
            // Handle all supported endpoint types, not just the first one
            for endpoint_type in card.model_type.as_endpoint_types() {
                service.enable_model_endpoint(endpoint_type, true)?;
            }
        }
        ModelUpdate::Removed(card) => {
            // Endpoint flags are process-wide and a LoRA adapter card carries its base
            // model's `model_type`, so only retract units the live catalog has vacated.
            let manager = service.model_manager();
            let vacated = card
                .model_type
                .units()
                .into_iter()
                .filter(|unit| !manager.has_models_of_type(*unit))
                .fold(ModelType::empty(), |vacated, unit| vacated | unit);
            for endpoint_type in vacated.as_endpoint_types() {
                service.enable_model_endpoint(endpoint_type, false)?;
            }
        }
    }
    Ok(())
}

/// Updates metrics for model type changes
fn update_model_metrics(
    model_type: ModelUpdate,
    metrics: Arc<dynamo_metrics::request::Metrics>,
    migration_limit: u32,
) {
    match model_type {
        ModelUpdate::Added(card) => {
            tracing::debug!("Updating metrics for added model: {}", card.display_name);
            crate::http::service::metrics::update_metrics_from_mdc(
                &metrics,
                &card,
                migration_limit,
            );
        }
        ModelUpdate::Removed(card) => {
            tracing::debug!(model_name = card.display_name, "Model removed");
            // Note: Metrics are typically not removed to preserve historical data
            // This matches the behavior in the polling task
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_discovery::engines::make_echo_engine;
    use dynamo_discovery::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine;
    use dynamo_kv_router::config::KvRouterConfig;
    use dynamo_model_card::model_card::{LoraInfo, ModelDeploymentCard};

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

    fn chat_engine() -> OpenAIChatCompletionsStreamingEngine {
        Arc::new(StreamingEngineAdapter::new(make_echo_engine()))
    }

    fn chat_card(name: &str) -> ModelDeploymentCard {
        let mut card = ModelDeploymentCard::with_name_only(name);
        card.model_type = ModelType::Chat;
        card
    }

    /// A LoRA adapter card is a clone of its base model's card, so it carries
    /// `ModelType::Chat` for a chat model. Because endpoint flags are process-wide,
    /// treating that removal as "disable chat" answers `404` on
    /// `/v1/chat/completions` for the base model and every sibling adapter that is
    /// still registered. The retraction must instead follow the live catalog.
    #[test]
    fn unloading_one_adapter_keeps_chat_enabled_for_the_base_model() {
        let service = Arc::new(HttpService::builder().build().unwrap());
        let manager = service.model_manager();
        manager
            .add_model(
                dynamo_discovery::engine_kind::Chat,
                "base-model",
                "ck-base",
                chat_engine(),
            )
            .unwrap();
        manager
            .add_model(
                dynamo_discovery::engine_kind::Chat,
                "base-model-adapter",
                "ck-adapter",
                chat_engine(),
            )
            .unwrap();

        let base_card = chat_card("base-model");
        let mut adapter_card = chat_card("base-model-adapter");
        adapter_card.lora = Some(LoraInfo {
            name: "base-model-adapter".to_string(),
            max_gpu_lora_count: None,
        });

        update_http_endpoints(service.clone(), ModelUpdate::Added(base_card.clone())).unwrap();
        update_http_endpoints(service.clone(), ModelUpdate::Added(adapter_card.clone())).unwrap();
        assert!(service.model_endpoint_enabled(EndpointType::Chat));
        assert!(service.model_endpoint_enabled(EndpointType::Responses));
        assert!(service.model_endpoint_enabled(EndpointType::AnthropicMessages));

        // The watcher drops the model from the manager before it emits the removal,
        // so the frontend observes the post-removal catalog.
        manager
            .remove_model(dynamo_discovery::engine_kind::Chat, "base-model-adapter")
            .unwrap();
        update_http_endpoints(service.clone(), ModelUpdate::Removed(adapter_card)).unwrap();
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

        manager
            .remove_model(dynamo_discovery::engine_kind::Chat, "base-model")
            .unwrap();
        update_http_endpoints(service.clone(), ModelUpdate::Removed(base_card)).unwrap();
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
