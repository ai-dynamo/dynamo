// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The state of a frontend that does not depend on its transport, and the handle
//! an input gets to it.

use std::sync::{Arc, OnceLock};

use axum::Router;
use dynamo_http_server::lifecycle::ServiceObserver;
use dynamo_http_server::server::{HttpServer, HttpServerConfig, listen_socket_addr};
use dynamo_metrics::request::{Metrics, Registry};
use dynamo_runtime::discovery::{Discovery, KVStoreDiscovery};
use dynamo_runtime::logging::make_system_request_span;
use dynamo_runtime::metrics::{
    AttachedPrometheusRegistry, MetricsRegistry,
    frontend_perf::ensure_frontend_perf_metrics_registered_prometheus,
    request_plane::ensure_request_plane_metrics_registered_prometheus,
    tokio_perf::{ensure_tokio_perf_metrics_registered_prometheus, tokio_metrics_and_canary_loop},
    transport_metrics::ensure_transport_metrics_registered_prometheus,
};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use tower_http::trace::TraceLayer;

use super::Models;
use crate::discovery::ModelManager;
use crate::http::service::{
    RouteDoc, busy_threshold, health, metrics, router_policy, service_v2, worker_metrics,
};
use crate::kv_router::metrics::{RoutingOverheadMetrics, register_router_queue_metrics};

/// How to build a [`FrontendCore`].
#[derive(Default)]
pub(crate) struct FrontendCoreConfig {
    pub(crate) metrics_prefix: Option<String>,
    /// The core stops when this token is cancelled.
    pub(crate) cancel_token: Option<CancellationToken>,
    /// Lists the live instances for `/health?instances=true`. An in-memory one that
    /// lists nothing is used when this is unset.
    pub(crate) discovery: Option<Arc<dyn Discovery>>,
    /// The runtime's registry tree, which `/metrics` also serves.
    pub(crate) runtime_metrics: Option<MetricsRegistry>,
    /// The `router_id` label of the routing overhead metrics.
    pub(crate) router_id: Option<u64>,
}

/// What a frontend owns once, for every input: the model catalog, and the
/// [`FrontendHandle`] its input serves from.
///
/// The host of a frontend creates one, keeps it, and gives the handle to its
/// input. A service that runs with no host creates its own, and whoever built that
/// service is then the one that fills the catalog.
pub(crate) struct FrontendCore {
    catalog: Arc<ModelManager>,
    handle: Arc<FrontendHandle>,
    /// Bumped after each change to the catalog.
    model_changes: watch::Sender<u64>,
}

/// The part of a frontend an input serves from: the models to serve, the request
/// metrics and their registry, the service lifecycle, and the routes built from
/// them (`/health`, `/live`, `/metrics` and the admin routes).
///
/// It gives no way to add or remove a model, and no way to reach discovery or a
/// worker.
pub(crate) struct FrontendHandle {
    models: Models,
    /// Changes after each change to the catalog.
    model_changes: watch::Receiver<u64>,
    admin_routes: [(Vec<RouteDoc>, Router); 2],
    request_metrics: Arc<Metrics>,
    registry: Registry,
    lifecycle: Arc<ServiceObserver>,
    discovery: Arc<dyn Discovery>,
    cancel_token: CancellationToken,
    runtime_metrics: Option<MetricsRegistry>,
    runtime_metrics_attachment: OnceLock<Option<Arc<AttachedPrometheusRegistry>>>,
}

impl FrontendCore {
    pub(crate) fn new(config: FrontendCoreConfig) -> anyhow::Result<Self> {
        let catalog = Arc::new(ModelManager::new());
        let cancel_token = config.cancel_token.unwrap_or_default().child_token();
        let discovery = config.discovery.unwrap_or_else(|| {
            Arc::new(KVStoreDiscovery::new(
                dynamo_runtime::storage::kv::Manager::memory(),
                cancel_token.child_token(),
            )) as Arc<dyn Discovery>
        });
        let request_metrics = Arc::new(Metrics::new_with_prefix(config.metrics_prefix.clone()));

        let registry = Registry::new();
        metrics::register_frontend_metrics_start_time_metric(&registry)?;
        metrics::register_with_model_manager(&request_metrics, &registry, catalog.clone())?;
        // Readiness is evaluated from the live routing catalog at scrape time.
        metrics::register_model_ready_metric(&registry, catalog.clone(), config.metrics_prefix)?;
        worker_metrics::register_worker_metrics(&registry, catalog.clone())?;
        // Router queue metrics (pending requests per worker_type) are updated by
        // KvScheduler on enqueue/update/free.
        if let Err(e) = register_router_queue_metrics(&registry) {
            tracing::warn!("Failed to register router queue metrics: {}", e);
        }
        if let Some(router_id) = config.router_id
            && let Err(e) = RoutingOverheadMetrics::register(&registry, router_id)
        {
            tracing::warn!("Failed to register routing overhead metrics: {}", e);
        }
        if let Err(e) = ensure_request_plane_metrics_registered_prometheus(&registry) {
            tracing::warn!("Failed to register request-plane metrics: {}", e);
        }
        if let Err(e) = ensure_frontend_perf_metrics_registered_prometheus(&registry) {
            tracing::warn!("Failed to register frontend perf metrics: {}", e);
        }
        if let Err(e) = ensure_tokio_perf_metrics_registered_prometheus(&registry) {
            tracing::warn!("Failed to register tokio perf metrics: {}", e);
        }
        if let Err(e) = ensure_transport_metrics_registered_prometheus(&registry) {
            tracing::warn!("Failed to register transport metrics: {}", e);
        }
        if let Err(e) = metrics::register_lora_allocation_metrics(&registry) {
            tracing::warn!("Failed to register LoRA allocation metrics: {}", e);
        }

        let (model_changes, model_changes_rx) = watch::channel(0);
        let handle = Arc::new(FrontendHandle {
            models: Models::new(catalog.clone()),
            model_changes: model_changes_rx,
            // The admin routes change routing configuration, so the owner of the
            // catalog builds them. An input only mounts them.
            admin_routes: [
                router_policy::router_policy_router(catalog.clone()),
                busy_threshold::busy_threshold_router(catalog.clone(), None),
            ],
            request_metrics,
            registry,
            lifecycle: Arc::new(ServiceObserver::default()),
            discovery,
            cancel_token,
            runtime_metrics: config.runtime_metrics,
            runtime_metrics_attachment: OnceLock::new(),
        });
        Ok(Self {
            catalog,
            handle,
            model_changes,
        })
    }

    /// The catalog. Only the owner of this core fills it: the host of a frontend,
    /// or whoever built a service that runs without one.
    pub(crate) fn catalog(&self) -> &Arc<ModelManager> {
        &self.catalog
    }

    /// What an input serves from.
    pub(crate) fn handle(&self) -> &Arc<FrontendHandle> {
        &self.handle
    }

    /// Signals a change of the catalog to the input. The owner sends on it after
    /// it has changed the catalog.
    pub(crate) fn model_change_signal(&self) -> watch::Sender<u64> {
        self.model_changes.clone()
    }
}

impl FrontendHandle {
    /// The read-only catalog an input serves from.
    pub(crate) fn models(&self) -> &Models {
        &self.models
    }

    /// Changes each time the host has changed the catalog. An input that depends
    /// on which models exist reads [`Self::models`] again when this changes; the
    /// catalog already holds the change by then.
    ///
    /// The receiver reports every change since the frontend started as not yet
    /// seen, so an input that subscribes late misses none.
    pub(crate) fn model_changes(&self) -> watch::Receiver<u64> {
        self.model_changes.clone()
    }

    /// The routes that change routing configuration: the router policy and the
    /// busy thresholds. They belong on an admin listener.
    pub(crate) fn admin_routes(&self) -> [(Vec<RouteDoc>, Router); 2] {
        self.admin_routes.clone()
    }

    pub(crate) fn request_metrics(&self) -> &Arc<Metrics> {
        &self.request_metrics
    }

    pub(crate) fn registry(&self) -> &Registry {
        &self.registry
    }

    /// The stage of the service: an input moves it to draining and stopping, and
    /// `/health` reports it.
    pub(crate) fn lifecycle(&self) -> &Arc<ServiceObserver> {
        &self.lifecycle
    }

    pub(crate) fn discovery(&self) -> &Arc<dyn Discovery> {
        &self.discovery
    }

    pub(crate) fn cancel_token(&self) -> &CancellationToken {
        &self.cancel_token
    }

    /// The `/metrics` route.
    pub(crate) fn metrics_route(&self) -> (Vec<RouteDoc>, Router) {
        metrics::router(
            self.registry.clone(),
            std::env::var(HTTP_SVC_METRICS_PATH_ENV).ok(),
            self.runtime_metrics.clone(),
        )
    }

    /// The `/health` and `/live` routes.
    pub(crate) fn health_routes(self: &Arc<Self>) -> [(Vec<RouteDoc>, Router); 2] {
        [
            health::health_check_router(self.clone(), std::env::var(HTTP_SVC_HEALTH_PATH_ENV).ok()),
            health::live_check_router(self.clone(), std::env::var(HTTP_SVC_LIVE_PATH_ENV).ok()),
        ]
    }

    /// Make the runtime's OTLP export include the frontend's metrics. Call this
    /// once nothing else can fail, so a failed start leaves no registry behind on
    /// the runtime.
    pub(crate) fn attach_to_runtime_metrics(&self) {
        self.runtime_metrics_attachment.get_or_init(|| {
            self.runtime_metrics
                .as_ref()
                .map(|runtime| Arc::new(runtime.add_prometheus_registry(self.registry.clone())))
        });
    }

    /// Serve the system routes on their own listener, and the admin routes on
    /// theirs when they are enabled, for an input that has no HTTP listener to
    /// put them on.
    pub(crate) async fn serve_system_routes(
        self: &Arc<Self>,
        host: String,
        port: u16,
        shutdown: CancellationToken,
    ) -> anyhow::Result<()> {
        let mut router = Router::new();
        let (_, metrics_route) = self.metrics_route();
        router = router.merge(metrics_route);
        for (_, route) in self.health_routes() {
            router = router.merge(route);
        }
        let router =
            router.layer(TraceLayer::new_for_http().make_span_with(make_system_request_span));
        let server = HttpServer::prepare(
            router,
            HttpServerConfig {
                host,
                port,
                enable_tls: false,
                tls_cert_path: None,
                tls_key_path: None,
                tls_client_ca_cert_path: None,
            },
            None,
        )
        .await?;
        // The admin routes get their own listener, as they do beside an HTTP
        // frontend.
        if service_v2::admin_api_enabled_from_env() {
            let mut admin_router = Router::new();
            for (_, route) in self.admin_routes() {
                admin_router = admin_router.merge(route);
            }
            service_v2::spawn_admin_listener(
                service_v2::admin_layer(admin_router),
                listen_socket_addr(
                    &service_v2::default_admin_host(),
                    service_v2::default_admin_port(),
                )?,
                None,
                &shutdown,
            )?;
        }
        self.attach_to_runtime_metrics();
        tokio::spawn(tokio_metrics_and_canary_loop(shutdown.clone()));
        server
            .serve(self.lifecycle.clone(), self.cancel_token.clone(), shutdown)
            .await?;
        Ok(())
    }
}

static HTTP_SVC_METRICS_PATH_ENV: &str = "DYN_HTTP_SVC_METRICS_PATH";
static HTTP_SVC_HEALTH_PATH_ENV: &str = "DYN_HTTP_SVC_HEALTH_PATH";
static HTTP_SVC_LIVE_PATH_ENV: &str = "DYN_HTTP_SVC_LIVE_PATH";
