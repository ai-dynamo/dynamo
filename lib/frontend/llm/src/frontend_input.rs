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
mod engine_config;
pub(crate) mod extension;
mod frontend_core;
pub(crate) mod frontend_load;
pub(crate) mod health;
pub(crate) mod metrics_reg;
mod pipeline;
pub(crate) mod route_doc;
pub(crate) mod router_policy;
pub(crate) mod worker_metrics;

pub use self::engine_config::EngineConfig;
pub(crate) use self::extension::FrontendRouteExtension;
pub(crate) use self::frontend_core::{
    FrontendCore, FrontendCoreConfig, FrontendHandle, InputLifecycle, SystemRoutes,
    admin_api_enabled_from_env, default_admin_host, default_admin_port, default_rl_port,
    log_http_response, rl_routes, spawn_admin_listener, spawn_admin_on_listener, spawn_rl_listener,
    system_trace_layer,
};
pub(crate) use self::route_doc::RouteDoc;

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::Router;
use dynamo_discovery::types::openai::chat_completions::{
    NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
    OpenAIChatCompletionsStreamingEngine,
};
use dynamo_discovery::{ModelManager, ModelUpdate, ModelWatcher, engines::StreamingEngineAdapter};
use dynamo_http_server::lifecycle::echo_request_id_header;
use dynamo_http_server::server::{HttpServer, listen_socket_addr};
use dynamo_kv_router::plugins::host::RouterPlugins;
use dynamo_model_card::local_model::LocalModel;
use dynamo_router_host::plugins::RouterPluginBuilder;
use dynamo_runtime::config::env_is_truthy;
use dynamo_runtime::metrics::MetricsHierarchy;
use dynamo_runtime::metrics::tokio_perf::tokio_metrics_and_canary_loop;
use dynamo_runtime::namespace::NamespaceFilter;
use dynamo_runtime::{CancellationToken, DistributedRuntime};
use tokio::sync::mpsc;
use tokio_rustls::TlsAcceptor;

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
pub(crate) enum SystemRoutesMode {
    /// No HTTP system listener (e.g., interactive text/stdin).
    None,
    /// The host binds and serves the system HTTP server on this address, in
    /// plaintext: the TLS flags cover only a listener an input serves itself.
    HostServed {
        host: String,
        port: u16,
        model_ready: Arc<dyn Fn(&ModelManager) -> bool + Send + Sync>,
    },
    /// The input serves the system routes on its own HTTP listener via
    /// [`InputHost::take_system_routes`].
    Embedded,
}

/// The name an in-process engine is registered under in the catalog.
#[derive(Clone, Copy)]
pub(crate) enum InProcessModelName {
    /// The model's display name (used by HTTP).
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
    propagation_delay: Duration,
    publish_frontend_load: bool,
    rl_worker_discovery: bool,
    in_process_model_name: InProcessModelName,
    system_routes: SystemRoutesMode,
}

impl Default for InputSetup {
    fn default() -> Self {
        Self {
            generate_engine_capabilities: Vec::new(),
            systemone_enabled: false,
            chat_engine_factory: false,
            graceful_shutdown: true,
            propagation_delay: Duration::ZERO,
            publish_frontend_load: true,
            rl_worker_discovery: true,
            in_process_model_name: InProcessModelName::Display,
            system_routes: SystemRoutesMode::None,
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

    pub(crate) fn propagation_delay(&mut self, delay: Duration) -> &mut Self {
        self.propagation_delay = delay;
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

    pub(crate) fn in_process_model_name(&mut self, name: InProcessModelName) -> &mut Self {
        self.in_process_model_name = name;
        self
    }

    pub(crate) fn host_system_routes(
        &mut self,
        host: impl Into<String>,
        port: u16,
        model_ready: impl Fn(&ModelManager) -> bool + Send + Sync + 'static,
    ) -> &mut Self {
        self.system_routes = SystemRoutesMode::HostServed {
            host: host.into(),
            port,
            model_ready: Arc::new(model_ready),
        };
        self
    }

    pub(crate) fn embed_system_routes(&mut self) -> &mut Self {
        self.system_routes = SystemRoutesMode::Embedded;
        self
    }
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

    /// Wait until a chat model has a servable engine, and return its name and
    /// that engine. Host drain or shutdown cancels the wait.
    ///
    /// There is no limit on how long the first matching model takes to appear: a
    /// worker can take many minutes to load. `servable_timeout` bounds only the
    /// time a model is listed but not yet servable.
    pub(crate) async fn wait_for_chat_model(
        &self,
        servable_timeout: Duration,
    ) -> anyhow::Result<(String, OpenAIChatCompletionsStreamingEngine)> {
        let mut model_changes = self.frontend.model_changes();
        let drain = self.lifecycle().drain_token();
        // In a disaggregated deployment a model is listed before its prefill router
        // is active, and that activation changes no catalog entry, so no change is
        // signalled for it. Poll while waiting.
        let poll_interval = Duration::from_millis(250);
        let mut listed_since: Option<tokio::time::Instant> = None;

        loop {
            let catalog = self.catalog();
            let listed = catalog.list_chat_completions_models();
            // Return the engine from this lookup: the model can leave the catalog
            // before the caller looks it up again.
            if let Some(found) = listed.iter().find_map(|name| {
                let engine = catalog.get_chat_completions_engine(name).ok()?;
                Some((name.clone(), engine))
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
                    if changed.is_err() {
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
}

async fn start_models(
    core: &FrontendCore,
    runtime: &DistributedRuntime,
    engine_config: &EngineConfig,
    plugins: RouterPluginBuilder,
    setup: &InputSetup,
) -> anyhow::Result<()> {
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
            watch_obj.set_native_parser_overrides(model.native_parser_overrides().clone());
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
            // Only the request metrics: a clone of the handle would keep the whole
            // frontend, and its registry on the runtime's metrics tree, alive until
            // this detached task ends.
            let request_metrics = core.handle().request_metrics().clone();
            let model_changes = core.model_change_signal();
            let migration_limit = model.migration_limit();
            let _model_update_task = tokio::spawn(async move {
                while let Some(update) = rx.recv().await {
                    match update {
                        ModelUpdate::Added(card) => {
                            tracing::debug!(model_name = card.display_name, "Model added");
                            metrics_reg::update_metrics_from_mdc(
                                &request_metrics,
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
        }
        EngineConfig::InProcessText { engine, model } => {
            let engine = Arc::new(StreamingEngineAdapter::new(engine.clone()));
            let name = in_process_name(model);
            let checksum = model.card().mdcsum();
            catalog.add_completions_model(&name, checksum, engine.clone())?;
            catalog.add_chat_completions_model(&name, checksum, engine)?;
        }
        EngineConfig::InProcessTokens { engine, model, .. } => {
            let name = in_process_name(model);
            let checksum = model.card().mdcsum();
            let tokenizer = model.card().tokenizer()?;
            let chat_pipeline = pipeline::build_pipeline::<
                NvCreateChatCompletionRequest,
                NvCreateChatCompletionStreamResponse,
            >(model.card(), engine.clone(), tokenizer.clone())
            .await?;
            catalog.add_chat_completions_model(&name, checksum, chat_pipeline)?;
            let cmpl_pipeline =
                pipeline::build_completions_pipeline(model.card(), engine.clone(), tokenizer)?;
            catalog.add_completions_model(&name, checksum, cmpl_pipeline)?;
        }
    }
    Ok(())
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

    let mut setup = InputSetup::default();
    input.configure(model, &mut setup)?;

    // Checked here, like TLS below, so a bad call fails before the trace sinks start.
    if matches!(setup.system_routes, SystemRoutesMode::None) && !route_extensions.is_empty() {
        anyhow::bail!(
            "frontend route extensions are not supported by input '{}'",
            input.name()
        );
    }

    // Fail-fast TLS validation before trace sinks, discovery, or listeners start.
    // Only an input that serves the system routes on its own listener uses the
    // TLS flags. Every other input ignores them, so their files are not read.
    let tls = if matches!(setup.system_routes, SystemRoutesMode::Embedded) {
        self::frontend_core::build_host_tls(model)?
    } else {
        None
    };

    let active_input = dynamo_telemetry::request_trace::ActiveInput::register();
    initialize_trace_sinks(&runtime, &engine_config).await;

    let result = host_and_run(
        Box::new(input),
        setup,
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

/// Host the frontend input and its companion system routes under one shutdown lifecycle.
///
/// Runtime shutdown withdraws readiness before the graceful drain. A forced
/// shutdown drops the serving futures and cancels the drain task.
async fn host_and_run(
    input: Box<dyn FrontendInput>,
    setup: InputSetup,
    runtime: &DistributedRuntime,
    engine_config: EngineConfig,
    plugins: RouterPluginBuilder,
    tls: Option<TlsAcceptor>,
    route_extensions: Vec<FrontendRouteExtension>,
) -> anyhow::Result<()> {
    let model = engine_config.local_model();
    let models_are_discovered = matches!(&engine_config, EngineConfig::Dynamic { .. });

    // `/health?instances=true` lists the discovered instances only on an input's own
    // listener. A system listener the host serves beside an input lists none, as
    // the KServe gRPC metrics port never has.
    let lists_instances =
        models_are_discovered && matches!(setup.system_routes, SystemRoutesMode::Embedded);
    let core = FrontendCore::new(FrontendCoreConfig {
        metrics_prefix: model.metrics_config().prefix(),
        cancel_token: Some(runtime.primary_token()),
        discovery: lists_instances.then(|| runtime.discovery()),
        runtime_metrics: Some(runtime.get_metrics_registry().clone()),
        router_id: Some(runtime.discovery().instance_id()),
    })?;
    let frontend = core.handle().clone();

    // Prepare host-owned system/admin/RL listeners eagerly before starting
    // background tasks or attaching metrics to the runtime.
    let (host_system_server, embedded_system_routes) = match &setup.system_routes {
        SystemRoutesMode::None => (None, None),
        SystemRoutesMode::Embedded => {
            (None, Some(frontend.build_system_routes(&route_extensions)?))
        }
        SystemRoutesMode::HostServed {
            host,
            port,
            model_ready,
        } => {
            let model_ready = model_ready.clone();
            let system = frontend.build_system_routes(&route_extensions)?;
            // Echo x-request-id, as an input does on the listener it embeds these on.
            let catalog = core.catalog().clone();
            let router = system_trace_layer(
                system
                    .router
                    .with_state(Arc::new(move || model_ready(&catalog))),
            )
            .layer(axum::middleware::from_fn(echo_request_id_header));
            // The TLS flags cover an input's own listener. A system listener the
            // host serves beside an input stays plaintext, as the KServe gRPC
            // frontend's metrics port always has: probes and scrapes use plain HTTP.
            let server = HttpServer::prepare_with_tls(router, host, *port, None, None).await?;
            (Some(server), None)
        }
    };

    let background_cancel = CancellationToken::new();
    let _background_guard = background_cancel.clone().drop_guard();

    let admin_enabled = admin_api_enabled_from_env();
    let has_http_listener = !matches!(setup.system_routes, SystemRoutesMode::None);
    if admin_enabled && has_http_listener {
        let mut admin_router = Router::new();
        for (_, route) in frontend.admin_routes() {
            admin_router = admin_router.merge(route);
        }
        // The admin listener shares the TLS of the listener the system routes are
        // on: the input's own when it embeds them, none when the host serves them
        // (`tls` is set only for an input that embeds them).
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
    start_models(&core, runtime, &engine_config, plugins, &setup).await?;

    if setup.publish_frontend_load && dynamo_state_sync::load::serving_load_publishing_enabled() {
        let observer = frontend.lifecycle().observer().clone();
        frontend_load::start_frontend_load_publisher(
            runtime.clone(),
            frontend_load::frontend_load_namespace(model.namespace().map(str::to_owned)),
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
    let propagation_delay = setup.propagation_delay;
    let input_name = input.name();
    let abort_for_task = drain_abort.clone();
    tokio::spawn(async move {
        abort_for_task
            .run_until_cancelled(async {
                drain_trigger.cancelled().await;
                if graceful_shutdown && !propagation_delay.is_zero() {
                    drain_ctrl.start_propagating();
                    tracing::info!(input = input_name, delay = ?propagation_delay, "Waiting for frontend endpoint propagation");
                    tokio::time::sleep(propagation_delay).await;
                }
                drain_ctrl.start_draining();
                tracing::info!(input = input_name, "Frontend shutdown requested");
                let remaining = if graceful_shutdown {
                    let shutdown_timeout = dynamo_runtime::config::http_graceful_shutdown_timeout();
                    let drain_started = tokio::time::Instant::now();
                    if !drain_ctrl.wait_inflight_zero_or_timeout(shutdown_timeout).await {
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
            })
            .await;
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
    let serving = async {
        match host_system_server {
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
                let system_fut =
                    server.serve_with_shutdown(system_lifecycle.wait_for_drain_complete());
                tokio::try_join!(input_fut, system_fut).map(|((), ())| ())
            }
        }
    };
    let force = runtime.force_shutdown_token();
    let result = tokio::select! {
        biased;
        _ = force.cancelled() => {
            tracing::warn!(input = input_name, "Forcing frontend shutdown");
            Ok(())
        }
        result = serving => result,
    };

    drain_abort.cancel();
    finish_ctrl.start_stopping();
    frontend.cancel_token().cancel();
    result
}

/// Starts the request trace sinks and tool event ingest. A failure is logged,
/// not returned: a frontend serves without them.
pub(crate) async fn initialize_trace_sinks(
    drt: &dynamo_runtime::DistributedRuntime,
    engine_config: &EngineConfig,
) {
    if let Err(e) =
        dynamo_telemetry::request_trace::init_from_env_with_shutdown(drt.child_token()).await
    {
        tracing::warn!(error = %e, "Request trace initialization failed; continuing without trace sink");
    }
    if let Err(e) = dynamo_telemetry::request_trace::start_tool_event_ingest_from_policy(
        drt.clone(),
        engine_config.local_model(),
    )
    .await
    {
        tracing::warn!(error = %e, "Request trace tool event ingest initialization failed; continuing without request trace tool events");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_discovery::engines::make_echo_engine;
    use dynamo_model_card::local_model::LocalModelBuilder;
    use dynamo_runtime::{Runtime, distributed::DistributedConfig};

    struct ProbeInput {
        seen: tokio::sync::oneshot::Sender<std::collections::HashSet<String>>,
        /// Serve the system routes on the input's own listener, which is what
        /// makes the host apply the TLS flags.
        embeds_system_routes: bool,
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
            if self.embeds_system_routes {
                setup.embed_system_routes();
            }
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
            ProbeInput {
                seen,
                embeds_system_routes: false,
            },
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

    /// An input with no HTTP listener of its own, so the host serves the system
    /// routes beside it. It runs until the host stops it or `exit` fires.
    struct HostServedInput {
        port: mpsc::UnboundedSender<u16>,
        catalog: tokio::sync::oneshot::Sender<Arc<ModelManager>>,
        exit: tokio::sync::oneshot::Receiver<()>,
    }

    #[async_trait]
    impl FrontendInput for HostServedInput {
        fn name(&self) -> &'static str {
            "host-served"
        }

        fn configure(&self, _config: &LocalModel, setup: &mut InputSetup) -> anyhow::Result<()> {
            // Picked here, not in the test body, because the host binds it soon after.
            let port = std::net::TcpListener::bind("127.0.0.1:0")?
                .local_addr()?
                .port();
            let _ = self.port.send(port);
            setup
                .host_system_routes("127.0.0.1", port, |manager| {
                    crate::grpc::service::kserve::has_kserve_ready_model(
                        &manager.catalog_snapshot(),
                        None,
                    )
                })
                .disable_frontend_load_publishing()
                .disable_rl_worker_discovery();
            Ok(())
        }

        async fn run(self: Box<Self>, host: InputHost) -> anyhow::Result<()> {
            let _ = self.catalog.send(host.frontend().catalog().clone());
            let stop = host.lifecycle().shutdown_token();
            tokio::select! {
                _ = stop.cancelled() => {}
                _ = self.exit => {}
            }
            Ok(())
        }
    }

    /// Start a [`HostServedInput`] with one route extension and wait until the
    /// host's system listener answers. Returns the host task, the runtime, the
    /// listener's base URL, the sender that makes the input exit, and the catalog.
    ///
    /// With `discovered_models`, the engine is discovery-backed and the runtime's
    /// discovery holds one endpoint instance.
    async fn start_host_served_input(
        discovered_models: bool,
    ) -> (
        tokio::task::JoinHandle<anyhow::Result<()>>,
        DistributedRuntime,
        String,
        tokio::sync::oneshot::Sender<()>,
        Arc<ModelManager>,
    ) {
        let model = Box::new(
            LocalModelBuilder::default()
                .model_name(Some("host-served".to_string()))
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
        let engine_config = if discovered_models {
            drt.discovery()
                .register(dynamo_runtime::discovery::DiscoverySpec::Endpoint {
                    namespace: "ns".to_string(),
                    component: "worker".to_string(),
                    endpoint: "generate".to_string(),
                    transport: dynamo_runtime::component::TransportType::Direct(
                        "http://engine:30001".to_string(),
                    ),
                    device_type: None,
                    request_plane_codec: None,
                })
                .await
                .unwrap();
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
        let (port, mut ports) = mpsc::unbounded_channel();
        let (stop_input, exit) = tokio::sync::oneshot::channel();
        let (catalog, input_catalog) = tokio::sync::oneshot::channel();
        let hello: FrontendRouteExtension = Arc::new(|_| {
            Ok(extension::FrontendRouteSet::builder()
                .get("/hello", || async { "hello" })?
                .build())
        });
        let frontend = tokio::spawn(run_frontend_input(
            HostServedInput {
                port,
                catalog,
                exit,
            },
            drt.clone(),
            engine_config,
            RouterPlugins::default(),
            vec![hello],
        ));

        let port = ports.recv().await.expect("the input reports its port");
        let base = format!("http://127.0.0.1:{port}");
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let health_url = format!("{base}{}", health::configured_health_path());
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                match client.get(&health_url).send().await {
                    Ok(response) if response.status().is_success() => break,
                    _ => tokio::time::sleep(Duration::from_millis(50)).await,
                }
            }
        })
        .await
        .unwrap_or_else(|_| panic!("the host-served system listener must answer {health_url}"));
        let catalog = tokio::time::timeout(Duration::from_secs(10), input_catalog)
            .await
            .expect("the hosted input must start")
            .expect("the hosted input reports its catalog");
        (frontend, drt, base, stop_input, catalog)
    }

    #[tokio::test]
    #[serial_test::serial(request_trace_lifecycle)]
    async fn the_host_serves_the_system_routes_beside_an_input_until_shutdown() {
        let (frontend, drt, base, _stop_input, catalog) = start_host_served_input(false).await;
        let client = reqwest::Client::builder().no_proxy().build().unwrap();

        let live = client
            .get(format!("{base}/live"))
            .header("x-request-id", "probe-1")
            .send()
            .await
            .unwrap();
        assert_eq!(live.status(), reqwest::StatusCode::OK);
        assert_eq!(
            live.headers().get("x-request-id").map(|id| id.as_bytes()),
            Some("probe-1".as_bytes()),
            "the system listener echoes x-request-id"
        );
        let metrics = client
            .get(format!("{base}/metrics"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(
            metrics.contains("dynamo_frontend_metrics_start_time_seconds"),
            "the host's registry is served on its system listener"
        );
        let hello = client
            .get(format!("{base}/hello"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert_eq!(
            hello, "hello",
            "route extensions are on the system listener"
        );

        let health_url = format!(
            "{base}{}?require_model=true",
            health::configured_health_path()
        );
        let probe = || async { client.get(&health_url).send().await.unwrap().status() };
        assert_eq!(probe().await, reqwest::StatusCode::OK);
        catalog.remove_completions_model("host-served").unwrap();
        // The in-process fixture still has a chat engine after completions disappears.
        assert_eq!(probe().await, reqwest::StatusCode::SERVICE_UNAVAILABLE);

        drt.shutdown();
        tokio::time::timeout(Duration::from_secs(10), frontend)
            .await
            .expect("a runtime shutdown must stop the input and the system listener")
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    #[serial_test::serial(request_trace_lifecycle)]
    async fn the_host_served_listener_lists_no_discovery_instances() {
        let (frontend, drt, base, _stop_input, _) = start_host_served_input(true).await;
        assert_eq!(
            dynamo_runtime::instances::list_all_instances(drt.discovery())
                .await
                .unwrap()
                .len(),
            1,
            "the runtime's discovery holds an instance the route could list"
        );

        let health: serde_json::Value = reqwest::Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(format!("{base}/health?instances=true"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(health["status"], "healthy", "{health}");
        assert_eq!(health["instances"], serde_json::json!([]), "{health}");
        assert_eq!(health["endpoints"], serde_json::json!([]), "{health}");

        drt.shutdown();
        tokio::time::timeout(Duration::from_secs(10), frontend)
            .await
            .expect("a runtime shutdown must stop the input and the system listener")
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    #[serial_test::serial(request_trace_lifecycle)]
    async fn an_input_exit_stops_the_host_served_system_listener() {
        let (frontend, drt, _base, stop_input, _) = start_host_served_input(false).await;

        stop_input.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(10), frontend)
            .await
            .expect("the input's exit must stop the system listener")
            .unwrap()
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), drt.primary_token().cancelled())
            .await
            .expect("host exit must initiate runtime shutdown");
    }

    /// An input that holds one in-flight permit until `release` fires, then waits
    /// for the host to stop it. It hands the host's lifecycle to the test.
    struct BusyInput {
        lifecycle: tokio::sync::oneshot::Sender<InputLifecycle>,
        release: tokio::sync::oneshot::Receiver<()>,
        propagation_delay: Duration,
    }

    #[async_trait]
    impl FrontendInput for BusyInput {
        fn name(&self) -> &'static str {
            "busy"
        }

        fn configure(&self, _config: &LocalModel, setup: &mut InputSetup) -> anyhow::Result<()> {
            setup
                .disable_frontend_load_publishing()
                .disable_rl_worker_discovery()
                .propagation_delay(self.propagation_delay);
            Ok(())
        }

        async fn run(self: Box<Self>, host: InputHost) -> anyhow::Result<()> {
            let lifecycle = host.lifecycle();
            let permit = lifecycle.acquire_inflight();
            let stop = lifecycle.shutdown_token();
            let _ = self.lifecycle.send(lifecycle.clone());
            let _ = self.release.await;
            drop(permit);
            stop.cancelled().await;
            Ok(())
        }
    }

    #[tokio::test]
    #[serial_test::serial(request_trace_lifecycle)]
    async fn the_host_holds_the_shutdown_token_until_an_in_flight_permit_is_dropped() {
        use dynamo_runtime::config::environment_names::llm::DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS;
        // The host reads its drain timeout from the environment. Pin it well above
        // the time this test holds the permit, whatever the runner has set.
        temp_env::async_with_vars(
            [(DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS, Some("5"))],
            async {
                let model = LocalModelBuilder::default()
                    .model_name(Some("busy".to_string()))
                    .build()
                    .await
                    .unwrap();
                let drt = DistributedRuntime::new(
                    Runtime::from_current().unwrap(),
                    DistributedConfig::process_local(),
                )
                .await
                .unwrap();
                let (lifecycle, started) = tokio::sync::oneshot::channel();
                let (release, released) = tokio::sync::oneshot::channel();
                let frontend = tokio::spawn(run_frontend_input(
                    BusyInput {
                        lifecycle,
                        release: released,
                        propagation_delay: Duration::ZERO,
                    },
                    drt.clone(),
                    EngineConfig::InProcessText {
                        engine: make_echo_engine(),
                        model: Box::new(model),
                    },
                    RouterPlugins::default(),
                    Vec::new(),
                ));
                let lifecycle = tokio::time::timeout(Duration::from_secs(5), started)
                    .await
                    .expect("the input must start")
                    .unwrap();
                let drain = lifecycle.drain_token();
                let stop = lifecycle.shutdown_token();

                drt.shutdown();
                tokio::time::timeout(Duration::from_secs(5), drain.cancelled())
                    .await
                    .expect("a runtime shutdown must start the drain");
                assert!(
                    tokio::time::timeout(Duration::from_millis(300), stop.cancelled())
                        .await
                        .is_err(),
                    "the shutdown token must wait for the in-flight permit"
                );

                release.send(()).unwrap();
                // Well inside the graceful shutdown timeout, so it is the dropped permit
                // that ends the wait.
                tokio::time::timeout(Duration::from_secs(2), stop.cancelled())
                    .await
                    .expect("the shutdown token must fire once the permit is dropped");
                tokio::time::timeout(Duration::from_secs(10), frontend)
                    .await
                    .expect("the host must return once the input stops")
                    .unwrap()
                    .unwrap();
            },
        )
        .await;
    }

    #[tokio::test]
    #[serial_test::serial(request_trace_lifecycle)]
    async fn hosted_frontend_can_force_shutdown_during_propagation() {
        use dynamo_http_server::lifecycle::ServiceStage;

        let model = LocalModelBuilder::default()
            .model_name(Some("busy".to_string()))
            .build()
            .await
            .unwrap();
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let (lifecycle, started) = tokio::sync::oneshot::channel();
        let (_release, released) = tokio::sync::oneshot::channel();
        let frontend = tokio::spawn(run_frontend_input(
            BusyInput {
                lifecycle,
                release: released,
                propagation_delay: Duration::from_secs(60),
            },
            drt.clone(),
            EngineConfig::InProcessText {
                engine: make_echo_engine(),
                model: Box::new(model),
            },
            RouterPlugins::default(),
            Vec::new(),
        ));
        let lifecycle = tokio::time::timeout(Duration::from_secs(5), started)
            .await
            .unwrap()
            .unwrap();

        drt.shutdown();
        tokio::time::timeout(Duration::from_secs(5), async {
            while lifecycle.observer().stage() != ServiceStage::Propagating {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("runtime shutdown must enter propagation");
        assert!(!lifecycle.observer().is_ready());
        assert!(lifecycle.observer().accepts_inference());
        assert!(!lifecycle.drain_token().is_cancelled());

        drt.force_shutdown();
        tokio::time::timeout(Duration::from_secs(5), frontend)
            .await
            .expect("force must interrupt the propagation delay and held permit")
            .unwrap()
            .unwrap();
        assert_eq!(lifecycle.observer().stage(), ServiceStage::Stopping);
        assert!(lifecycle.shutdown_token().is_cancelled());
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
        let (seen, mut input_ran) = tokio::sync::oneshot::channel();
        let err = run_frontend_input(
            ProbeInput {
                seen,
                embeds_system_routes: true,
            },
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
        assert_eq!(
            input_ran.try_recv(),
            Err(tokio::sync::oneshot::error::TryRecvError::Closed),
            "the input must not run when TLS validation fails"
        );
        drt.shutdown();
    }

    #[tokio::test]
    #[serial_test::serial(request_trace_lifecycle)]
    async fn an_input_without_its_own_listener_ignores_the_tls_flags() {
        let model = LocalModelBuilder::default()
            .model_name(Some("tls-ignored".to_string()))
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
        let (seen, models) = tokio::sync::oneshot::channel();

        run_frontend_input(
            ProbeInput {
                seen,
                embeds_system_routes: false,
            },
            drt,
            EngineConfig::InProcessText {
                engine: make_echo_engine(),
                model: Box::new(model),
            },
            RouterPlugins::default(),
            Vec::new(),
        )
        .await
        .expect("TLS files are read only for an input that serves TLS");

        assert_eq!(
            models.await.unwrap(),
            std::collections::HashSet::from(["tls-ignored".to_string()])
        );
    }
}
