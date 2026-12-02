// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Crate-private frontend host and transport input contract.
//!
//! A [`FrontendInput`] owns only the transport loop (receiving requests and
//! sending responses). The host ([`run_frontend_input`]) owns everything shared
//! across transports: router-plugin and TLS validation, the model catalog
//! ([`ModelManager`]) and [`ModelWatcher`], Prometheus metric registration,
//! frontend load publishing, host-owned system/admin/RL listeners, two-phase
//! graceful drain, trace sink lifecycle, and runtime shutdown.
//!
//! Dependency direction is strictly one-way: `http::service` and `grpc::service`
//! depend on `frontend_input`, never the reverse.

pub(crate) mod busy_threshold;
pub(crate) mod extension;
mod frontend_core;
pub(crate) mod health;
pub(crate) mod metrics_reg;
pub(crate) mod route_doc;
pub(crate) mod router_policy;
pub(crate) mod worker_metrics;

pub(crate) use self::extension::FrontendRouteExtension;
pub(crate) use self::frontend_core::{
    FrontendCore, FrontendCoreConfig, FrontendHandle, InputLifecycle, SystemRoutes,
    admin_api_enabled_from_env, default_admin_host, default_admin_port, default_rl_port,
    log_http_response, rl_routes, spawn_admin_listener, spawn_rl_listener, system_trace_layer,
};
pub(crate) use self::route_doc::RouteDoc;

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::Router;
use dynamo_discovery::{ModelManager, ModelUpdate, ModelWatcher, engines::StreamingEngineAdapter};
use dynamo_frontend_protocols::types::openai::chat_completions::{
    NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
};
use dynamo_http_server::server::{HttpServer, listen_socket_addr};
use dynamo_kv_router::plugins::host::RouterPlugins;
use dynamo_metrics::request::Metrics;
use dynamo_model_card::local_model::LocalModel;
use dynamo_router_host::plugins::RouterPluginBuilder;
use dynamo_runtime::config::env_is_truthy;
use dynamo_runtime::metrics::MetricsHierarchy;
use dynamo_runtime::metrics::tokio_perf::tokio_metrics_and_canary_loop;
use dynamo_runtime::namespace::NamespaceFilter;
use dynamo_runtime::{CancellationToken, DistributedRuntime};
use tokio::sync::mpsc;
use tokio_rustls::TlsAcceptor;

use crate::entrypoint::{EngineConfig, input::common};

/// A frontend transport hosted by [`run_frontend_input`].
#[async_trait]
pub(crate) trait FrontendInput: Send + 'static {
    /// Short name for logs (e.g., `http`, `grpc`, `text`).
    fn name(&self) -> &'static str;

    /// Declare what this input needs from the host before discovery and
    /// listeners start.
    fn configure(&self, _config: &LocalModel, _setup: &mut InputSetup) -> anyhow::Result<()> {
        Ok(())
    }

    /// Run the input transport loop until it exits or the host's two-phase
    /// lifecycle drains and stops it.
    async fn run(self: Box<Self>, host: InputHost) -> anyhow::Result<()>;
}

/// How the host handles `/health`, `/live`, `/metrics`, and route extensions.
#[derive(Default)]
pub(crate) enum SystemRoutesMode {
    /// No HTTP system listener (e.g., interactive text/stdin).
    #[default]
    None,
    /// The host binds and serves the system HTTP server (with host TLS when
    /// configured) on this address.
    HostServed(SystemRoutesAddr),
    /// The input serves the system routes on its own HTTP listener via
    /// [`InputHost::take_system_routes`].
    Embedded,
}

/// Bind address for the host-owned system HTTP server.
pub(crate) struct SystemRoutesAddr {
    pub(crate) host: String,
    pub(crate) port: u16,
}

/// The name an in-process engine is registered under in the catalog.
#[derive(Default, Clone, Copy)]
pub(crate) enum InProcessModelName {
    /// The model's display name (used by HTTP).
    #[default]
    Display,
    /// The slug of the model's name (used by gRPC and text).
    Service,
}

/// What a [`FrontendInput`] declares to the host during [`FrontendInput::configure`].
pub(crate) struct InputSetup {
    generate_engine_capabilities: Vec<&'static str>,
    systemone_enabled: bool,
    chat_engine_factory: bool,
    graceful_shutdown: bool,
    publish_frontend_load: bool,
    rl_worker_discovery: bool,
    start_unready: bool,
    enable_admin_api: bool,
    in_process_model_name: InProcessModelName,
    system_routes: SystemRoutesMode,
    system_route_extensions: Vec<FrontendRouteExtension>,
}

impl Default for InputSetup {
    fn default() -> Self {
        Self {
            generate_engine_capabilities: Vec::new(),
            systemone_enabled: false,
            chat_engine_factory: false,
            graceful_shutdown: true,
            publish_frontend_load: true,
            rl_worker_discovery: true,
            start_unready: false,
            enable_admin_api: false,
            in_process_model_name: InProcessModelName::Display,
            system_routes: SystemRoutesMode::None,
            system_route_extensions: Vec::new(),
        }
    }
}

impl InputSetup {
    pub(crate) fn require_generate_capabilities(
        &mut self,
        capabilities: Vec<&'static str>,
    ) -> &mut Self {
        self.generate_engine_capabilities.extend(capabilities);
        self
    }

    pub(crate) fn enable_systemone(&mut self, enabled: bool) -> &mut Self {
        self.systemone_enabled = enabled;
        self
    }

    pub(crate) fn enable_chat_engine_factory(&mut self) -> &mut Self {
        self.chat_engine_factory = true;
        self
    }

    pub(crate) fn disable_graceful_shutdown(&mut self) -> &mut Self {
        self.graceful_shutdown = false;
        self
    }

    pub(crate) fn disable_frontend_load_publishing(&mut self) -> &mut Self {
        self.publish_frontend_load = false;
        self
    }

    pub(crate) fn disable_rl_worker_discovery(&mut self) -> &mut Self {
        self.rl_worker_discovery = false;
        self
    }

    #[allow(dead_code)]
    pub(crate) fn start_unready(&mut self) -> &mut Self {
        self.start_unready = true;
        self
    }

    #[allow(dead_code)]
    pub(crate) fn enable_admin_api(&mut self) -> &mut Self {
        self.enable_admin_api = true;
        self
    }

    pub(crate) fn in_process_model_name(&mut self, name: InProcessModelName) -> &mut Self {
        self.in_process_model_name = name;
        self
    }

    pub(crate) fn host_system_routes(&mut self, host: impl Into<String>, port: u16) -> &mut Self {
        self.system_routes = SystemRoutesMode::HostServed(SystemRoutesAddr {
            host: host.into(),
            port,
        });
        self
    }

    pub(crate) fn embed_system_routes(&mut self) -> &mut Self {
        self.system_routes = SystemRoutesMode::Embedded;
        self
    }

    #[allow(dead_code)]
    pub(crate) fn add_system_routes(&mut self, extension: FrontendRouteExtension) -> &mut Self {
        self.system_route_extensions.push(extension);
        self
    }
}

/// Query used by [`InputHost::wait_for_ready_model`].
#[allow(dead_code)]
pub(crate) enum ModelReadyQuery<'a> {
    /// Any chat-capable model with a servable chat engine.
    AnyChat,
    /// Any model exposing a servable generate engine for this capability.
    GenerateCapability(&'a str),
}

/// Host services handed to [`FrontendInput::run`].
pub(crate) struct InputHost {
    frontend: Arc<FrontendHandle>,
    config: Box<LocalModel>,
    tls: Option<TlsAcceptor>,
    embedded_system_routes: Option<SystemRoutes>,
    models_are_discovered: bool,
}

impl InputHost {
    pub(crate) fn frontend(&self) -> Arc<FrontendHandle> {
        self.frontend.clone()
    }

    pub(crate) fn catalog(&self) -> &Arc<ModelManager> {
        self.frontend.catalog()
    }

    #[allow(dead_code)]
    pub(crate) fn request_metrics(&self) -> &Arc<Metrics> {
        self.frontend.request_metrics()
    }

    pub(crate) fn lifecycle(&self) -> &InputLifecycle {
        self.frontend.lifecycle()
    }

    pub(crate) fn tls_acceptor(&self) -> Option<TlsAcceptor> {
        self.tls.clone()
    }

    pub(crate) fn take_system_routes(&mut self) -> Option<SystemRoutes> {
        self.embedded_system_routes.take()
    }

    pub(crate) fn config(&self) -> &LocalModel {
        &self.config
    }

    pub(crate) fn models_are_discovered(&self) -> bool {
        self.models_are_discovered
    }

    /// Wait until a model matching `query` has a servable engine, reacting to
    /// catalog-change notifications and bounded by `timeout` (and cancelled by
    /// host drain/shutdown).
    pub(crate) async fn wait_for_ready_model(
        &self,
        query: ModelReadyQuery<'_>,
        timeout: Duration,
    ) -> anyhow::Result<String> {
        let mut model_changes = self.frontend.model_changes();
        let drain = self.lifecycle().drain_token();
        let deadline = tokio::time::Instant::now() + timeout;
        let poll_interval = Duration::from_millis(250);

        loop {
            if let Some(name) = self.find_ready_model(&query) {
                return Ok(name);
            }
            let now = tokio::time::Instant::now();
            if now >= deadline {
                anyhow::bail!("timed out waiting for a ready model after {timeout:?}");
            }
            let step = (deadline - now).min(poll_interval);
            tokio::select! {
                changed = model_changes.changed() => {
                    if changed.is_err() {
                        anyhow::bail!("model catalog closed before a ready model appeared");
                    }
                }
                _ = tokio::time::sleep(step) => {}
                _ = drain.cancelled() => {
                    anyhow::bail!("shut down before a ready model appeared");
                }
            }
        }
    }

    fn find_ready_model(&self, query: &ModelReadyQuery<'_>) -> Option<String> {
        let catalog = self.catalog();
        match query {
            ModelReadyQuery::AnyChat => catalog
                .list_chat_completions_models()
                .into_iter()
                .find(|name| catalog.get_chat_completions_engine(name).is_ok()),
            ModelReadyQuery::GenerateCapability(cap) => catalog
                .list_generate_models_for_capability(cap)
                .into_iter()
                .find(|name| {
                    catalog
                        .get_generate_engine_for_capability(name, cap)
                        .is_ok()
                }),
        }
    }
}

async fn start_models(
    core: &FrontendCore,
    runtime: &DistributedRuntime,
    engine_config: &EngineConfig,
    plugins: RouterPluginBuilder,
    setup: &InputSetup,
) -> anyhow::Result<bool> {
    let catalog = core.catalog();
    let in_process_name = |model: &LocalModel| match setup.in_process_model_name {
        InProcessModelName::Display => model.display_name().to_string(),
        InProcessModelName::Service => model.service_name().to_string(),
    };
    match engine_config {
        EngineConfig::Dynamic {
            model,
            chat_engine_factory,
            prefill_load_estimator,
        } => {
            if dynamo_lora::lora_serving_enabled() {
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
                setup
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
            watch_obj.set_generate_engine_capabilities(setup.generate_engine_capabilities.clone());
            watch_obj.set_systemone_enabled(setup.systemone_enabled);
            tracing::debug!("Waiting for remote model");
            let discovery_stream = runtime
                .discovery()
                .list_and_watch(
                    namespace_filter.model_query(),
                    Some(runtime.primary_token()),
                )
                .await?;

            // The watcher reports each change after mutating the catalog. The
            // host records MDC metrics first, then notifies the input.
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
                            metrics_reg::update_metrics_from_mdc(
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
/// `plugins` are the statically linked router plugins installed on every router
/// built by this host. `route_extensions` are caller-supplied system routes
/// mounted alongside `/health`, `/live`, and `/metrics`.
pub(crate) async fn run_frontend_input(
    input: impl FrontendInput,
    runtime: DistributedRuntime,
    engine_config: EngineConfig,
    plugins: RouterPlugins,
    route_extensions: Vec<FrontendRouteExtension>,
) -> anyhow::Result<()> {
    let model = engine_config.local_model();
    let router_config = model.router_config();
    if plugins.request_classifier().is_some() && !router_config.router_mode.is_kv_routing() {
        anyhow::bail!("request classifiers require --router-mode kv");
    }
    if plugins.has_custom_plugins() && !matches!(&engine_config, EngineConfig::Dynamic { .. }) {
        anyhow::bail!("custom router plugins require a dynamic engine");
    }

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
    dynamo_router_host::check_hint_policies_route_on_kv_path(
        router_config.router_mode,
        &router_config.kv_router_config,
        &dynamo_router_host::EVERY_ROLE,
    )?;

    // Fail-fast TLS validation before trace sinks, discovery, or listeners start.
    let tls = self::frontend_core::build_host_tls(model)?;

    let active_input = dynamo_telemetry::request_trace::ActiveInput::register();
    crate::entrypoint::input::initialize_input(&runtime, &engine_config).await;

    let result = host_and_run(
        Box::new(input),
        &runtime,
        engine_config,
        plugins,
        tls,
        route_extensions,
    )
    .await;

    runtime.shutdown();
    active_input.release_and_drain().await;

    result
}

async fn host_and_run(
    input: Box<dyn FrontendInput>,
    runtime: &DistributedRuntime,
    engine_config: EngineConfig,
    plugins: RouterPluginBuilder,
    tls: Option<TlsAcceptor>,
    caller_route_extensions: Vec<FrontendRouteExtension>,
) -> anyhow::Result<()> {
    let model = engine_config.local_model();
    let mut setup = InputSetup::default();
    input.configure(model, &mut setup)?;

    let mut all_extensions = caller_route_extensions;
    all_extensions.extend(std::mem::take(&mut setup.system_route_extensions));
    if matches!(setup.system_routes, SystemRoutesMode::None) && !all_extensions.is_empty() {
        anyhow::bail!(
            "frontend route extensions are not supported by input '{}'",
            input.name()
        );
    }

    let dynamic = matches!(&engine_config, EngineConfig::Dynamic { .. });
    let core = FrontendCore::new(FrontendCoreConfig {
        metrics_prefix: model.metrics_config().prefix(),
        cancel_token: Some(runtime.primary_token()),
        discovery: dynamic.then(|| runtime.discovery()),
        runtime_metrics: Some(runtime.get_metrics_registry().clone()),
        router_id: Some(runtime.discovery().instance_id()),
        start_unready: setup.start_unready,
    })?;
    let frontend = core.handle().clone();

    // Prepare host-owned system/admin/RL listeners eagerly before starting
    // background tasks or attaching metrics to the runtime.
    let (host_system_server, embedded_system_routes) = match &setup.system_routes {
        SystemRoutesMode::None => (None, None),
        SystemRoutesMode::Embedded => (None, Some(frontend.build_system_routes(&all_extensions)?)),
        SystemRoutesMode::HostServed(addr) => {
            let system = frontend.build_system_routes(&all_extensions)?;
            let router = system_trace_layer(system.router);
            let server =
                HttpServer::prepare_with_tls(router, &addr.host, addr.port, tls.clone(), None)
                    .await?;
            (Some(server), None)
        }
    };

    let background_cancel = CancellationToken::new();
    let _background_guard = background_cancel.clone().drop_guard();

    let admin_enabled = setup.enable_admin_api || admin_api_enabled_from_env();
    let has_http_listener = !matches!(setup.system_routes, SystemRoutesMode::None);
    if admin_enabled && has_http_listener {
        let mut admin_router = Router::new();
        for (_, route) in frontend.admin_routes() {
            admin_router = admin_router.merge(route);
        }
        spawn_admin_listener(
            system_trace_layer(admin_router),
            listen_socket_addr(&default_admin_host(), default_admin_port())?,
            tls.clone(),
            &background_cancel,
        )?;
    }

    if setup.rl_worker_discovery && env_is_truthy("DYN_ENABLE_RL") {
        let rl_port = default_rl_port();
        tracing::info!(rl_port, "RL worker discovery enabled at /v1/rl/workers");
        spawn_rl_listener(
            rl_routes(runtime)?,
            model.http_host().as_deref().unwrap_or("0.0.0.0"),
            rl_port,
            &background_cancel,
        )
        .await?;
    }

    let _graceful_task = setup
        .graceful_shutdown
        .then(|| runtime.register_graceful_task());
    let models_are_discovered =
        start_models(&core, runtime, &engine_config, plugins, &setup).await?;

    if setup.publish_frontend_load && dynamo_state_sync::load::serving_load_publishing_enabled() {
        let observer = frontend.lifecycle().observer().clone();
        crate::frontend_load::start_frontend_load_publisher(
            runtime.clone(),
            crate::frontend_load::frontend_load_namespace(model.namespace().map(str::to_owned)),
            core.catalog().clone(),
            frontend.request_metrics().clone(),
            move || observer.is_ready(),
            background_cancel.child_token(),
        );
    }

    // Attach metrics to the DRT and start the tokio canary once after all
    // host-owned fallible startup has succeeded.
    frontend.attach_to_runtime_metrics();
    if has_http_listener {
        tokio::spawn(tokio_metrics_and_canary_loop(
            background_cancel.child_token(),
        ));
    }

    // Host-owned two-phase graceful drain coordinator.
    let drain_trigger = runtime.child_token();
    let drain_abort = CancellationToken::new();
    let _drain_abort_guard = drain_abort.clone().drop_guard();
    let drain_ctrl = core.lifecycle_controller().clone();
    let graceful_shutdown = setup.graceful_shutdown;
    let input_name = input.name();
    let abort_for_task = drain_abort.clone();
    tokio::spawn(async move {
        tokio::select! {
            _ = abort_for_task.cancelled() => return,
            _ = drain_trigger.cancelled() => {}
        }
        drain_ctrl.start_draining();
        tracing::info!(input = input_name, "Frontend shutdown requested");
        let remaining = if graceful_shutdown {
            let shutdown_timeout = dynamo_runtime::config::http_graceful_shutdown_timeout();
            let drain_started = tokio::time::Instant::now();
            if !drain_ctrl
                .wait_inflight_zero_or_timeout(shutdown_timeout)
                .await
            {
                tracing::warn!(
                    input = input_name,
                    inflight_requests = drain_ctrl.inflight_count(),
                    "Timed out waiting for inflight inference requests to drain"
                );
            }
            shutdown_timeout.saturating_sub(drain_started.elapsed())
        } else {
            Duration::ZERO
        };
        drain_ctrl.finish_drain(remaining);
    });

    tracing::debug!(input = input_name, "Starting frontend input");
    let host = InputHost {
        frontend: frontend.clone(),
        config: Box::new(model.clone()),
        tls,
        embedded_system_routes,
        models_are_discovered,
    };

    let finish_ctrl = core.lifecycle_controller().clone();
    let result = match host_system_server {
        None => input.run(host).await,
        Some(server) => {
            let system_lifecycle = frontend.lifecycle().clone();
            let input_ctrl = finish_ctrl.clone();
            let input_fut = async move {
                let res = input.run(host).await;
                // If the input exits on its own, stop the companion system server too.
                input_ctrl.finish_drain(Duration::ZERO);
                res
            };
            let system_fut = server.serve_with_shutdown(system_lifecycle.wait_for_drain_complete());
            tokio::try_join!(input_fut, system_fut).map(|((), ())| ())
        }
    };

    finish_ctrl.start_stopping();
    frontend.cancel_token().cancel();
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;
    use dynamo_discovery::engines::make_echo_engine;
    use dynamo_http_server::lifecycle::ServiceStage;
    use dynamo_model_card::local_model::LocalModelBuilder;
    use dynamo_runtime::{Runtime, distributed::DistributedConfig};
    use extension::FrontendRouteSet;

    struct ProbeInput {
        seen: tokio::sync::oneshot::Sender<std::collections::HashSet<String>>,
    }

    #[async_trait]
    impl FrontendInput for ProbeInput {
        fn name(&self) -> &'static str {
            "probe"
        }

        fn configure(&self, _config: &LocalModel, setup: &mut InputSetup) -> anyhow::Result<()> {
            setup
                .disable_graceful_shutdown()
                .disable_frontend_load_publishing()
                .disable_rl_worker_discovery();
            Ok(())
        }

        async fn run(self: Box<Self>, host: InputHost) -> anyhow::Result<()> {
            assert!(!host.models_are_discovered());
            let _ = self.seen.send(host.catalog().model_display_names());
            Ok(())
        }
    }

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
            Vec::new(),
        )
        .await
        .unwrap();

        assert_eq!(
            models.await.unwrap(),
            std::collections::HashSet::from(["probe-model".to_string()])
        );
        tokio::time::timeout(Duration::from_secs(5), shutdown.cancelled())
            .await
            .expect("host exit must initiate runtime shutdown");
    }

    struct PullInputWithCustomRoute {
        port: u16,
        ready_tx: tokio::sync::oneshot::Sender<()>,
        release_permit: tokio::sync::oneshot::Receiver<()>,
        drain_observed: tokio::sync::oneshot::Sender<(ServiceStage, bool)>,
    }

    #[async_trait]
    impl FrontendInput for PullInputWithCustomRoute {
        fn name(&self) -> &'static str {
            "pull-test"
        }

        fn configure(&self, _config: &LocalModel, setup: &mut InputSetup) -> anyhow::Result<()> {
            let ext: FrontendRouteExtension = Arc::new(|ctx| {
                Ok(FrontendRouteSet::builder()
                    .get("/capacity", move || {
                        let ready = ctx.is_ready();
                        async move { (StatusCode::OK, format!("ready={ready}")) }
                    })?
                    .build())
            });
            setup
                .host_system_routes("127.0.0.1", self.port)
                .add_system_routes(ext)
                .start_unready()
                .disable_frontend_load_publishing()
                .disable_rl_worker_discovery();
            Ok(())
        }

        async fn run(self: Box<Self>, host: InputHost) -> anyhow::Result<()> {
            assert_eq!(host.lifecycle().stage(), ServiceStage::Starting);
            assert!(!host.lifecycle().is_draining());
            assert!(host.lifecycle().mark_ready());
            assert!(host.lifecycle().is_ready());
            let permit = host.lifecycle().acquire_inflight();
            let _ = self.ready_tx.send(());

            host.lifecycle().drain_token().cancelled().await;
            assert!(host.lifecycle().is_draining());
            // Cannot move back to Ready once draining has begun.
            assert!(!host.lifecycle().mark_ready());
            let stage_during_drain = host.lifecycle().stage();
            let stop_cancelled_yet = host.lifecycle().shutdown_token().is_cancelled();
            let _ = self
                .drain_observed
                .send((stage_during_drain, stop_cancelled_yet));

            let _ = self.release_permit.await;
            drop(permit);
            host.lifecycle().shutdown_token().cancelled().await;
            Ok(())
        }
    }

    #[tokio::test]
    #[serial_test::serial(request_trace_lifecycle)]
    async fn host_system_server_serves_custom_routes_and_two_phase_drains_pull_input() {
        let port = {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            listener.local_addr().unwrap().port()
        };
        let model = LocalModelBuilder::default()
            .model_name(Some("pull-model".to_string()))
            .build()
            .await
            .unwrap();
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel();
        let (drain_tx, drain_rx) = tokio::sync::oneshot::channel();

        let task = tokio::spawn(run_frontend_input(
            PullInputWithCustomRoute {
                port,
                ready_tx,
                release_permit: release_rx,
                drain_observed: drain_tx,
            },
            drt.clone(),
            EngineConfig::InProcessText {
                engine: make_echo_engine(),
                model: Box::new(model),
            },
            RouterPlugins::default(),
            Vec::new(),
        ));

        tokio::time::timeout(Duration::from_secs(5), ready_rx)
            .await
            .unwrap()
            .unwrap();

        let client = reqwest::Client::new();
        let base = format!("http://127.0.0.1:{port}");
        let cap = client.get(format!("{base}/capacity")).send().await.unwrap();
        assert_eq!(cap.status(), reqwest::StatusCode::OK);
        assert_eq!(cap.text().await.unwrap(), "ready=true");

        let health = client.get(format!("{base}/health")).send().await.unwrap();
        assert_eq!(health.status(), reqwest::StatusCode::OK);

        // Trigger phase 1 drain while inflight permit is held.
        drt.shutdown();
        let (stage_during_drain, stop_cancelled_yet) =
            tokio::time::timeout(Duration::from_secs(5), drain_rx)
                .await
                .unwrap()
                .unwrap();
        assert_eq!(stage_during_drain, ServiceStage::Draining);
        assert!(
            !stop_cancelled_yet,
            "shutdown_token must not fire before inflight permits drain"
        );

        let health_draining = client.get(format!("{base}/health")).send().await.unwrap();
        assert_eq!(
            health_draining.status(),
            reqwest::StatusCode::SERVICE_UNAVAILABLE
        );
        let live_draining = client.get(format!("{base}/live")).send().await.unwrap();
        assert_eq!(live_draining.status(), reqwest::StatusCode::OK);

        // Release the permit so phase 2 completes cleanly.
        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn missing_tls_files_fail_fast_before_starting_input() {
        let model = LocalModelBuilder::default()
            .model_name(Some("tls-fail-fast".to_string()))
            .tls_cert_path(Some(std::path::PathBuf::from("/nonexistent/cert.pem")))
            .tls_key_path(Some(std::path::PathBuf::from("/nonexistent/key.pem")))
            .build()
            .await
            .unwrap();
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let (seen, _rx) = tokio::sync::oneshot::channel();
        let err = run_frontend_input(
            ProbeInput { seen },
            drt.clone(),
            EngineConfig::InProcessText {
                engine: make_echo_engine(),
                model: Box::new(model),
            },
            RouterPlugins::default(),
            Vec::new(),
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("TLS certificate not found"),
            "{err:#}"
        );
        drt.shutdown();
    }
}
