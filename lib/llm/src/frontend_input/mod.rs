// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! How a frontend takes requests in.
//!
//! A [`FrontendInput`] is the transport of a frontend: it receives requests and
//! sends responses, and owns the loop that does so. Everything else is the same
//! for every transport and belongs to the host, [`run_frontend_input`]: the model
//! catalog and the discovery that fills it, router construction, the request
//! metrics, the system routes (`/health`, `/live`, `/metrics`), the trace sinks,
//! and shutdown.
//!
//! ```text
//!   run_frontend_input(input, runtime, engine_config, plugins)
//!        |
//!        |  validate the router config, start the trace sinks
//!        |  create the FrontendCore: the catalog, and the FrontendHandle on it
//!        |  input.requirements()  ->  start discovery, fill the catalog
//!        |  publish the frontend load, serve the RL worker discovery routes
//!        |
//!        +-- input.run(host)            the input owns this loop
//!        |      frontend.models()           look an engine up, per request
//!        |      frontend.request_metrics()  record the request
//!        |      frontend.model_changes()    learn that the catalog changed
//!        |
//!        +-- serve the system routes, if the input has no HTTP listener for them
//!        |
//!        |  shut the runtime down, drain the trace sinks
//! ```
//!
//! The catalog is the boundary. The host writes it and keeps the runtime; an
//! input gets a [`FrontendHandle`], reads the catalog through [`Models`], and never
//! sees the discovery or the routers behind it.
//!
//! This interface is private to the crate. The HTTP, gRPC and text frontends
//! implement it.

mod frontend_core;
mod models;

pub(crate) use self::frontend_core::{FrontendCore, FrontendCoreConfig, FrontendHandle};
pub(crate) use self::models::Models;

use std::sync::Arc;

use async_trait::async_trait;
use dynamo_frontend_protocols::types::openai::chat_completions::{
    NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
};
use dynamo_kv_router::plugins::host::RouterPlugins;
use dynamo_model_card::local_model::LocalModel;
use dynamo_runtime::config::env_is_truthy;
use dynamo_runtime::metrics::MetricsHierarchy;
use dynamo_runtime::{CancellationToken, DistributedRuntime};
use tokio::sync::mpsc;

use crate::{
    discovery::{ModelUpdate, ModelWatcher},
    engines::StreamingEngineAdapter,
    entrypoint::{EngineConfig, input::common},
    http::service::{metrics::update_metrics_from_mdc, service_v2},
    kv_router::plugins::RouterPluginBuilder,
    namespace::NamespaceFilter,
};

/// A way of taking requests into the frontend.
#[async_trait]
pub(crate) trait FrontendInput: Send + 'static {
    /// A short name for logs, such as `http`.
    fn name(&self) -> &'static str;

    /// What this input needs from the host. The host reads this once, before it
    /// starts discovery.
    fn requirements(&self, config: &LocalModel) -> anyhow::Result<InputRequirements>;

    /// Serve requests until the input stops or `host.shutdown_token()` is cancelled.
    /// The catalog is already being filled when this is called.
    async fn run(self: Box<Self>, host: InputHost) -> anyhow::Result<()>;
}

/// What an input needs from the host.
#[derive(Default)]
pub(crate) struct InputRequirements {
    /// Engine-native generate capabilities this input can serve.
    pub(crate) generate_engine_capabilities: Vec<&'static str>,
    /// Whether this input serves SystemOne requests.
    pub(crate) systemone_enabled: bool,
    /// Where the host serves the system routes. `None` means the host does not
    /// serve them: the input puts the routes of [`InputHost::frontend`] on its own
    /// HTTP listener, or has none.
    pub(crate) system_routes: Option<SystemRoutesAddr>,
    /// Whether chat engines are built by the caller's chat engine factory, when it
    /// gave one, in place of the frontend's own preprocessor.
    pub(crate) chat_engine_factory: bool,
    /// Whether the runtime waits for this input before it tears down, so requests
    /// in flight can finish. An input that blocks on a terminal must not hold the
    /// runtime up.
    pub(crate) graceful_shutdown: bool,
    /// Whether the host publishes this frontend's load to the Pool Relay.
    pub(crate) publish_frontend_load: bool,
    /// Whether the host serves the RL worker discovery routes, when they are
    /// enabled.
    pub(crate) rl_worker_discovery: bool,
    /// The name an in-process engine is registered under.
    pub(crate) in_process_model_name: InProcessModelName,
}

/// The listener the host serves the system routes on.
pub(crate) struct SystemRoutesAddr {
    pub(crate) host: String,
    pub(crate) port: u16,
}

/// The name an in-process engine is registered under.
#[derive(Default, Clone, Copy)]
pub(crate) enum InProcessModelName {
    /// The model's display name.
    #[default]
    Display,
    /// The slug of the model's name.
    Service,
}

/// The services a frontend gives to its input.
pub(crate) struct InputHost {
    frontend: Arc<FrontendHandle>,
    config: Box<LocalModel>,
    shutdown: CancellationToken,
    models_are_discovered: bool,
}

impl InputHost {
    /// What the input serves from: the models, the request metrics, the system and
    /// admin routes, and the service lifecycle.
    pub(crate) fn frontend(&self) -> Arc<FrontendHandle> {
        self.frontend.clone()
    }

    /// The frontend configuration: listen address, TLS, API options.
    pub(crate) fn config(&self) -> &LocalModel {
        &self.config
    }

    /// Cancelled when the frontend shuts down.
    pub(crate) fn shutdown_token(&self) -> CancellationToken {
        self.shutdown.clone()
    }

    /// Whether workers register the models at runtime. When `false`, the engine
    /// runs in this process: its models are already in the catalog and never
    /// change.
    pub(crate) fn models_are_discovered(&self) -> bool {
        self.models_are_discovered
    }
}

/// Fill the catalog of `core`, and keep it current for discovered models.
/// Returns whether the models are discovered.
async fn start_models(
    core: &FrontendCore,
    runtime: &DistributedRuntime,
    engine_config: &EngineConfig,
    plugins: RouterPluginBuilder,
    requirements: &InputRequirements,
) -> anyhow::Result<bool> {
    let catalog = core.catalog();
    let in_process_name = |model: &LocalModel| match requirements.in_process_model_name {
        InProcessModelName::Display => model.display_name().to_string(),
        InProcessModelName::Service => model.service_name().to_string(),
    };
    match engine_config {
        EngineConfig::Dynamic {
            model,
            chat_engine_factory,
            prefill_load_estimator,
        } => {
            // Start the LoRA allocation controller when LoRA serving is enabled. The
            // controller itself is additionally gated on the allocation config
            // (DYN_LORA_ALLOCATION_ENABLED) inside `start_lora_controller`.
            if crate::lora::lora_serving_enabled() {
                let _controller_handle = catalog.start_lora_controller(runtime.primary_token());
            }

            let namespace_filter = NamespaceFilter::from_namespace_and_prefix(
                model.namespace(),
                model.namespace_prefix(),
            );
            let mut watch_obj = ModelWatcher::new_with_plugins(
                runtime.clone(),
                catalog.clone(),
                model.router_config().clone(),
                model.migration_limit(),
                model.migration_max_seq_len(),
                requirements
                    .chat_engine_factory
                    .then(|| chat_engine_factory.clone())
                    .flatten(),
                prefill_load_estimator.clone(),
                core.handle().request_metrics().clone(),
                plugins,
            );
            watch_obj.set_local_model_path(
                (!model.path().as_os_str().is_empty()).then(|| model.path().to_path_buf()),
            );
            watch_obj.set_tokenizer_backend(model.runtime_config().tokenizer_backend);
            watch_obj
                .set_tokenizer_fallback_enabled(model.runtime_config().tokenizer_fallback_enabled);
            watch_obj.set_generate_engine_capabilities(
                requirements.generate_engine_capabilities.clone(),
            );
            watch_obj.set_systemone_enabled(requirements.systemone_enabled);
            tracing::debug!("Waiting for remote model");
            let discovery_stream = runtime
                .discovery()
                .list_and_watch(
                    namespace_filter.model_query(),
                    Some(runtime.primary_token()),
                )
                .await?;

            // The watcher reports each change after it has changed the catalog. The
            // host records the model's metrics, then tells the input to read the
            // catalog again.
            let (tx, mut rx) = mpsc::channel(32);
            watch_obj.set_notify_on_model_update(tx);
            let frontend = core.handle().clone();
            let model_changes = core.model_change_signal();
            let migration_limit = model.migration_limit();
            let _model_update_task = tokio::spawn(async move {
                while let Some(update) = rx.recv().await {
                    match update {
                        ModelUpdate::Added(card) => {
                            tracing::debug!(model_name = card.display_name, "Model added");
                            update_metrics_from_mdc(
                                frontend.request_metrics(),
                                &card,
                                migration_limit,
                            );
                        }
                        // Metrics are not removed, to preserve historical data.
                        ModelUpdate::Removed(card) => {
                            tracing::debug!(model_name = card.display_name, "Model removed");
                        }
                    }
                    model_changes.send_modify(|version| *version += 1);
                }
            });

            let watch_obj = Arc::new(watch_obj);
            let _watcher_task = tokio::spawn(async move {
                watch_obj.watch(discovery_stream, namespace_filter).await;
            });
            Ok(true)
        }
        EngineConfig::InProcessText { engine, model } => {
            let engine = Arc::new(StreamingEngineAdapter::new(engine.clone()));
            let name = in_process_name(model);
            let checksum = model.card().mdcsum();
            catalog.add_completions_model(&name, checksum, engine.clone())?;
            catalog.add_chat_completions_model(&name, checksum, engine)?;
            Ok(false)
        }
        EngineConfig::InProcessTokens { engine, model, .. } => {
            let name = in_process_name(model);
            let checksum = model.card().mdcsum();
            let tokenizer = model.card().tokenizer()?;
            let chat_pipeline = common::build_pipeline::<
                NvCreateChatCompletionRequest,
                NvCreateChatCompletionStreamResponse,
            >(model.card(), engine.clone(), tokenizer.clone())
            .await?;
            catalog.add_chat_completions_model(&name, checksum, chat_pipeline)?;
            let cmpl_pipeline =
                common::build_completions_pipeline(model.card(), engine.clone(), tokenizer)?;
            catalog.add_completions_model(&name, checksum, cmpl_pipeline)?;
            Ok(false)
        }
    }
}

/// Run `input` as this process's frontend until it exits.
///
/// `plugins` are the statically linked router plugins every router of this frontend
/// is built with.
pub(crate) async fn run_frontend_input(
    input: impl FrontendInput,
    runtime: DistributedRuntime,
    engine_config: EngineConfig,
    plugins: RouterPlugins,
) -> anyhow::Result<()> {
    let router_config = engine_config.local_model().router_config();
    if plugins.request_classifier().is_some() && !router_config.router_mode.is_kv_routing() {
        anyhow::bail!("request classifiers require --router-mode kv");
    }
    if plugins.has_custom_plugins() && !matches!(&engine_config, EngineConfig::Dynamic { .. }) {
        anyhow::bail!("custom router plugins require a dynamic engine");
    }

    // Hosts that pass no resolved plugins resolve the policy file later, so read its
    // selection from the config as well.
    if router_config.router_mode.is_kv_routing()
        && !plugins.has_custom_worker_selection()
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

    let plugins = RouterPluginBuilder::new(plugins);
    plugins.validate_config(&router_config.kv_router_config)?;
    crate::kv_router::check_hint_policies_route_on_kv_path(
        router_config.router_mode,
        &router_config.kv_router_config,
        &crate::kv_router::EVERY_ROLE,
    )?;

    // Callers that reach the frontend without going through `run_input` still have
    // to drain the trace sinks before the process exits. The registration is
    // reference counted, so arriving through `run_input` simply nests inside its
    // guard and drains once, at the outer one. It is taken before initialization
    // because `spawn_workers` reads the registration count to decide whether the
    // process-wide sinks follow this runtime's token.
    let active_input = crate::request_trace::ActiveInput::register();
    crate::entrypoint::input::initialize_input(&runtime, &engine_config).await;

    let result = host_and_run(Box::new(input), &runtime, engine_config, plugins).await;

    // Initiate runtime shutdown whenever the input exits, including startup
    // failures, for both discovery-backed and in-process engines.
    runtime.shutdown();

    active_input.release_and_drain().await;

    result
}

async fn host_and_run(
    input: Box<dyn FrontendInput>,
    runtime: &DistributedRuntime,
    engine_config: EngineConfig,
    plugins: RouterPluginBuilder,
) -> anyhow::Result<()> {
    let model = engine_config.local_model();
    let dynamic = matches!(&engine_config, EngineConfig::Dynamic { .. });
    let core = FrontendCore::new(FrontendCoreConfig {
        metrics_prefix: model.metrics_config().prefix(),
        cancel_token: Some(runtime.primary_token()),
        // `/health?instances=true` lists the live instances of a discovery-backed
        // frontend. An in-process engine has none to list.
        discovery: dynamic.then(|| runtime.discovery()),
        // `/metrics` and the OTLP export serve the runtime's registry tree with the
        // frontend's own, including component-scoped metrics such as
        // KvIndexerMetrics.
        runtime_metrics: Some(runtime.get_metrics_registry().clone()),
        // Router metrics (dynamo_router_*) carry the instance id as `router_id`.
        router_id: Some(runtime.discovery().instance_id()),
    })?;
    let frontend = core.handle().clone();

    let requirements = input.requirements(model)?;
    let _graceful_task = requirements
        .graceful_shutdown
        .then(|| runtime.register_graceful_task());
    let models_are_discovered =
        start_models(&core, runtime, &engine_config, plugins, &requirements).await?;

    // Telemetry continues during drain and stops on every exit path.
    let publisher_cancel = CancellationToken::new();
    let _publisher_guard = publisher_cancel.clone().drop_guard();
    if requirements.publish_frontend_load && crate::pool_relay::serving_load_publishing_enabled() {
        let lifecycle = frontend.lifecycle().clone();
        crate::frontend_load::start_frontend_load_publisher(
            runtime.clone(),
            crate::frontend_load::frontend_load_namespace(model.namespace().map(str::to_owned)),
            core.catalog().clone(),
            frontend.request_metrics().clone(),
            move || lifecycle.is_ready(),
            publisher_cancel.child_token(),
        );
    }

    let shutdown = runtime.child_token();
    if requirements.rl_worker_discovery && env_is_truthy("DYN_ENABLE_RL") {
        let rl_port = service_v2::default_rl_port();
        tracing::info!(rl_port, "RL worker discovery enabled at /v1/rl/workers");
        service_v2::spawn_rl_listener(
            service_v2::rl_routes(runtime)?,
            model.http_host().as_deref().unwrap_or("0.0.0.0"),
            rl_port,
            &shutdown,
        )
        .await?;
    }

    let name = input.name();
    tracing::debug!(input = name, "Starting frontend input");
    let host = InputHost {
        frontend: frontend.clone(),
        config: Box::new(model.clone()),
        shutdown: shutdown.clone(),
        models_are_discovered,
    };
    let Some(system_routes) = requirements.system_routes else {
        return input.run(host).await;
    };
    // Both run until the shutdown token is cancelled; the first error stops the
    // frontend.
    tokio::try_join!(
        input.run(host),
        frontend.serve_system_routes(system_routes.host, system_routes.port, shutdown),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::make_echo_engine;
    use dynamo_model_card::local_model::LocalModelBuilder;
    use dynamo_runtime::{Runtime, distributed::DistributedConfig};

    /// An input with no transport: it reports what the catalog holds when the
    /// host runs it.
    struct ProbeInput {
        seen: tokio::sync::oneshot::Sender<std::collections::HashSet<String>>,
    }

    #[async_trait]
    impl FrontendInput for ProbeInput {
        fn name(&self) -> &'static str {
            "probe"
        }

        fn requirements(&self, _model: &LocalModel) -> anyhow::Result<InputRequirements> {
            Ok(InputRequirements::default())
        }

        async fn run(self: Box<Self>, host: InputHost) -> anyhow::Result<()> {
            assert!(!host.models_are_discovered());
            let _ = self
                .seen
                .send(host.frontend().models().model_display_names());
            Ok(())
        }
    }

    // `run_frontend_input` takes a `request_trace::ActiveInput` registration, which
    // is process-wide, so this shares a serialization group with the request-trace
    // lifecycle test.
    #[tokio::test]
    #[serial_test::serial(request_trace_lifecycle)]
    async fn an_input_without_a_server_gets_its_models_from_the_host() {
        let model = LocalModelBuilder::default()
            .model_name(Some("probe-model".to_string()))
            .build()
            .await
            .unwrap();
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let shutdown = drt.primary_token();
        let (seen, models) = tokio::sync::oneshot::channel();

        run_frontend_input(
            ProbeInput { seen },
            drt,
            EngineConfig::InProcessText {
                engine: make_echo_engine(),
                model: Box::new(model),
            },
            RouterPlugins::default(),
        )
        .await
        .unwrap();

        assert_eq!(
            models.await.unwrap(),
            std::collections::HashSet::from(["probe-model".to_string()])
        );
        tokio::time::timeout(std::time::Duration::from_secs(5), shutdown.cancelled())
            .await
            .expect("the host shuts the runtime down when the input exits");
    }
}
