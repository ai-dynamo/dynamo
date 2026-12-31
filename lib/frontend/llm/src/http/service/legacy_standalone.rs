// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Standalone HTTP compatibility for callers that register engines directly.

use super::*;
use crate::frontend_input::{
    FrontendCore, FrontendCoreConfig, FrontendHandle, admin_api_enabled_from_env, rl_routes,
    spawn_admin_listener, spawn_admin_on_listener, spawn_rl_listener,
};
use axum::Router;
use dynamo_discovery::ModelManager;
use dynamo_http_server::{
    lifecycle::{InflightPermit, ServiceObserver, ServiceStage},
    server::{HttpServerConfig, listen_socket_addr},
};
use dynamo_metrics::request::Metrics;
use dynamo_runtime::metrics::tokio_perf::tokio_metrics_and_canary_loop;
use std::net::SocketAddr;
use tokio::task::JoinHandle;

pub fn health_check_router(state: Arc<State>, path: Option<String>) -> (Vec<RouteDoc>, Router) {
    let (docs, router) = crate::frontend_input::health::health_check_router(
        state.service_observer(),
        state.discovery(),
        path,
    );
    (
        docs,
        router.with_state(Arc::new(move || state.has_any_serving_ready_model())),
    )
}

pub fn live_check_router(state: Arc<State>, path: Option<String>) -> (Vec<RouteDoc>, Router) {
    crate::frontend_input::health::live_check_router(state.cancel_token().clone(), path)
}

pub fn busy_threshold_router(state: Arc<State>, path: Option<String>) -> (Vec<RouteDoc>, Router) {
    crate::frontend_input::busy_threshold::router(
        state.manager_clone(),
        path.as_deref().unwrap_or("/busy_threshold"),
    )
}

pub(super) struct StandaloneState {
    metrics: Arc<Metrics>,
    manager: Arc<ModelManager>,
    discovery_client: Arc<dyn Discovery>,
    service_observer: Arc<ServiceObserver>,
}

impl State {
    pub(super) fn from_frontend(frontend: &FrontendHandle, config: StateConfig) -> Self {
        let standalone = StandaloneState {
            manager: frontend.catalog().clone(),
            metrics: frontend.request_metrics().clone(),
            discovery_client: frontend.discovery().clone(),
            service_observer: frontend.lifecycle().observer().clone(),
        };
        Self::new(
            IngressClient::new(standalone.manager.clone(), standalone.metrics.clone()),
            IngressAdmission::new(standalone.service_observer.clone()),
            frontend.cancel_token().clone(),
            Some(standalone),
            config,
        )
    }

    /// Get the Prometheus [`Metrics`] object which tracks request counts and inflight requests
    pub fn metrics_clone(&self) -> Arc<Metrics> {
        self.standalone().metrics.clone()
    }

    pub fn manager(&self) -> &ModelManager {
        &self.standalone().manager
    }

    pub fn manager_clone(&self) -> Arc<ModelManager> {
        self.standalone().manager.clone()
    }

    fn standalone(&self) -> &StandaloneState {
        self.standalone.as_ref().expect("standalone HTTP service")
    }

    pub fn discovery(&self) -> Arc<dyn Discovery> {
        self.standalone().discovery_client.clone()
    }

    pub fn service_observer(&self) -> Arc<ServiceObserver> {
        self.standalone().service_observer.clone()
    }

    pub fn service_stage(&self) -> ServiceStage {
        self.standalone().service_observer.stage()
    }

    pub fn start_draining(&self) {
        self.standalone().service_observer.start_draining();
    }

    pub fn start_stopping(&self) {
        self.standalone().service_observer.start_stopping();
    }

    pub fn acquire_inflight(&self) -> InflightPermit {
        self.standalone().service_observer.acquire_inflight()
    }

    pub fn inflight_count(&self) -> u64 {
        self.standalone().service_observer.inflight_count()
    }

    pub async fn wait_inflight_zero_or_timeout(&self, timeout: Duration) -> bool {
        self.standalone()
            .service_observer
            .wait_inflight_zero_or_timeout(timeout)
            .await
    }
}

#[derive(Clone)]
pub struct HttpService {
    // The state we share with every request handler
    pub(super) state: Arc<State>,

    pub(super) router: axum::Router,
    port: u16,
    host: String,
    enable_tls: bool,
    tls_cert_path: Option<PathBuf>,
    tls_key_path: Option<PathBuf>,
    tls_client_ca_cert_path: Option<PathBuf>,
    route_docs: Vec<RouteDoc>,
    /// RL worker discovery router, served on a dedicated port when enabled.
    rl_router: Option<axum::Router>,
    rl_port: u16,
    /// Admin routes, served on their own listener when enabled.
    pub(super) admin: Option<AdminListener>,
    frontend_load_target: Option<FrontendLoadTarget>,
    /// Shared frontend state (metrics registry, DRT metrics attachment,
    /// lifecycle, and catalog) created for standalone use.
    frontend: Arc<FrontendHandle>,
}

/// Admin routes and the address they are served on.
#[derive(Clone)]
pub(super) struct AdminListener {
    router: axum::Router,
    pub(super) addr: SocketAddr,
}

/// Where this service publishes frontend load.
#[derive(Clone)]
struct FrontendLoadTarget {
    runtime: DistributedRuntime,
    namespace: String,
}

impl HttpService {
    pub fn builder() -> HttpServiceConfigBuilder {
        HttpServiceConfigBuilder::default()
    }

    /// Access the standalone service's catalog and request accounting.
    pub fn ingress_client(&self) -> IngressClient {
        self.state.inference().clone()
    }

    /// Share the standalone service's admission lifecycle with another transport.
    pub fn ingress_admission(&self) -> IngressAdmission {
        self.state.admission.clone()
    }

    /// The registry this service's own metrics (`dynamo_frontend_*` and the
    /// rest) are registered into. Public only for the integration tests in
    /// `tests/http_metrics.rs`.
    #[doc(hidden)]
    pub fn prometheus_registry(&self) -> &prometheus::Registry {
        self.frontend.registry()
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

    #[cfg(test)]
    pub(crate) fn sync_model_endpoints(&self, served: &mut ModelType) -> Result<()> {
        sync_model_endpoints_for_state(&self.state, served)
    }

    pub async fn spawn(&self, cancel_token: CancellationToken) -> JoinHandle<Result<()>> {
        let this = self.clone();
        tokio::spawn(async move { this.run(cancel_token).await })
    }

    pub async fn run(&self, cancel_token: CancellationToken) -> Result<()> {
        self.run_inner(cancel_token, None, None).await
    }

    /// Like [`spawn`], but uses a caller-provided pre-bound listener. Closes the TOCTOU
    /// port-allocation gap for tests that need to know the bound port up front.
    ///
    /// [`spawn`]: HttpService::spawn
    pub async fn spawn_with_listener(
        &self,
        cancel_token: CancellationToken,
        listener: tokio::net::TcpListener,
    ) -> JoinHandle<Result<()>> {
        let this = self.clone();
        tokio::spawn(async move { this.run_with_listener(cancel_token, listener).await })
    }

    /// Like [`run`], but serves on a caller-provided pre-bound listener instead of
    /// binding `{host}:{port}` internally.
    ///
    /// [`run`]: HttpService::run
    pub async fn run_with_listener(
        &self,
        cancel_token: CancellationToken,
        listener: tokio::net::TcpListener,
    ) -> Result<()> {
        self.run_inner(cancel_token, Some(listener), None).await
    }

    pub(super) async fn run_inner(
        &self,
        cancel_token: CancellationToken,
        listener: Option<tokio::net::TcpListener>,
        admin_listener: Option<tokio::net::TcpListener>,
    ) -> Result<()> {
        if self.tls_client_ca_cert_path.is_some() && !self.enable_tls {
            anyhow::bail!("TLS must be enabled when a client CA certificate is configured");
        }

        let server = HttpServer::prepare(
            self.router.clone(),
            HttpServerConfig {
                host: self.host.clone(),
                port: self.port,
                enable_tls: self.enable_tls,
                tls_cert_path: self.tls_cert_path.clone(),
                tls_key_path: self.tls_key_path.clone(),
                tls_client_ca_cert_path: self.tls_client_ca_cert_path.clone(),
            },
            listener,
        )
        .await?;
        // Telemetry continues during drain and stops on every service exit path.
        let publisher_cancel = CancellationToken::new();
        let _publisher_guard = publisher_cancel.clone().drop_guard();

        self.spawn_admin_listener_if_configured(
            &cancel_token,
            server.tls_acceptor(),
            admin_listener,
        )?;
        self.spawn_rl_listener_if_configured(&cancel_token).await?;

        // Spawn canary after all fallible startup so it won't leak on early errors
        tokio::spawn(tokio_metrics_and_canary_loop(cancel_token.clone()));
        self.start_frontend_load_publisher(&publisher_cancel);

        server
            .serve(
                self.state.service_observer(),
                self.state.cancel_token().clone(),
                cancel_token,
            )
            .await?;
        Ok(())
    }

    fn start_frontend_load_publisher(&self, cancel_token: &CancellationToken) {
        if !dynamo_state_sync::load::serving_load_publishing_enabled() {
            return;
        }
        let Some(target) = &self.frontend_load_target else {
            return;
        };
        let observer = self.state.service_observer();
        crate::frontend_input::frontend_load::start_frontend_load_publisher(
            target.runtime.clone(),
            target.namespace.clone(),
            self.state.manager_clone(),
            self.state.metrics_clone(),
            move || observer.is_ready(),
            cancel_token.child_token(),
        );
    }

    /// Serves the admin routes on their own listener, with the same TLS settings as
    /// the HTTP service.
    fn spawn_admin_listener_if_configured(
        &self,
        cancel_token: &CancellationToken,
        tls: Option<tokio_rustls::TlsAcceptor>,
        listener: Option<tokio::net::TcpListener>,
    ) -> Result<()> {
        let Some(admin) = &self.admin else {
            return Ok(());
        };
        match listener {
            Some(listener) => {
                spawn_admin_on_listener(admin.router.clone(), listener, tls, cancel_token)
            }
            None => spawn_admin_listener(admin.router.clone(), admin.addr, tls, cancel_token),
        }
    }

    async fn spawn_rl_listener_if_configured(
        &self,
        cancel_token: &CancellationToken,
    ) -> Result<()> {
        let Some(rl_router) = self.rl_router.clone() else {
            return Ok(());
        };
        spawn_rl_listener(rl_router, &self.host, self.rl_port, cancel_token).await
    }

    /// Documentation of exposed HTTP endpoints
    pub fn route_docs(&self) -> &[RouteDoc] {
        &self.route_docs
    }

    /// Updates runtime availability for model-backed endpoints.
    ///
    /// Batch API availability is configured when the service is built and cannot be changed here.
    pub fn enable_model_endpoint(&self, endpoint_type: EndpointType, enable: bool) -> Result<()> {
        enable_endpoint_for_state(&self.state, endpoint_type, enable)
    }

    #[cfg(test)]
    pub(crate) fn model_endpoint_enabled(&self, endpoint_type: EndpointType) -> bool {
        self.state.flags.get(&endpoint_type)
    }
}

impl HttpServiceConfigBuilder {
    pub fn build(self) -> Result<HttpService, anyhow::Error> {
        let config: HttpServiceConfig = self.build_internal()?;
        let core = FrontendCore::new(FrontendCoreConfig {
            metrics_prefix: config.metrics_config.prefix(),
            cancel_token: config.cancel_token.clone(),
            discovery: config.discovery.clone(),
            runtime_metrics: config.drt_metrics.clone(),
            router_id: config
                .drt_discovery
                .as_ref()
                .map(|discovery| discovery.instance_id()),
        })?;
        let frontend = core.handle().clone();
        let system_routes = frontend.build_system_routes(&config.frontend_route_extensions)?;
        let mut built =
            Self::build_transport(&config, IngressSystemRouter::new(system_routes), |config| {
                State::from_frontend(&frontend, config)
            })?;

        // Admin routes are served on their own listener, so they are documented after the
        // inference port's `/openapi.json` is built: `route_docs()` lists them, that spec does not.
        // TODO: Add authentication to the admin listener.
        let admin_api_enabled = config.enable_admin_api || admin_api_enabled_from_env();
        let admin = if admin_api_enabled {
            let mut admin_router = axum::Router::new();
            for (route_docs, route) in frontend.admin_routes() {
                append_route_docs(&mut built.all_docs, &mut built.seen_route_docs, route_docs)?;
                admin_router = admin_router.merge(route);
            }
            Some(AdminListener {
                router: system_trace_layer(admin_router),
                addr: listen_socket_addr(&config.admin_host, config.admin_port)?,
            })
        } else {
            None
        };

        let enable_rl_router = config.enable_rl || env_is_truthy("DYN_ENABLE_RL");
        let rl_router = if enable_rl_router {
            let Some(drt) = config.runtime.as_ref() else {
                return Err(anyhow::anyhow!(
                    "RL worker discovery was requested (DYN_ENABLE_RL=true \
                     or enable_rl) but HttpServiceConfig.runtime is not set."
                ));
            };
            let router = rl_routes(drt)?;
            tracing::info!(
                rl_port = config.rl_port,
                "RL worker discovery enabled at /v1/rl/workers"
            );
            Some(router)
        } else {
            None
        };

        // Attach only once nothing above can fail, so a failed build leaves no
        // registry behind on the DRT.
        frontend.attach_to_runtime_metrics();

        Ok(HttpService {
            state: built.state,
            router: built.router,
            port: config.port,
            host: config.host,
            enable_tls: config.enable_tls,
            tls_cert_path: config.tls_cert_path,
            tls_key_path: config.tls_key_path,
            tls_client_ca_cert_path: config.tls_client_ca_cert_path,
            route_docs: built.all_docs,
            rl_router,
            rl_port: config.rl_port,
            admin,
            frontend_load_target: config.runtime.map(|runtime| FrontendLoadTarget {
                runtime,
                namespace: crate::frontend_input::frontend_load::frontend_load_namespace(
                    config.namespace,
                ),
            }),
            frontend,
        })
    }
}
