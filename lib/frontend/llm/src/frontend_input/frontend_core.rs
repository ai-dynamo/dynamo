// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host-owned frontend state (`FrontendCore`), the handle inputs serve from
//! (`FrontendHandle`), two-phase lifecycle control (`InputLifecycle`), and
//! shared TLS/admin/RL listener helpers.

use std::collections::HashSet;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Response, StatusCode};
use dynamo_discovery::ModelManager;
use dynamo_discovery::lora::register_lora_allocation_metrics;
use dynamo_http_server::lifecycle::{InflightPermit, ServiceObserver};
use dynamo_http_server::server::{build_tls_acceptor, listen_socket_addr};
use dynamo_metrics::frontend_perf::ensure_frontend_perf_metrics_registered_prometheus;
use dynamo_metrics::request::{Metrics, Registry};
use dynamo_model_card::local_model::LocalModel;
use dynamo_router_host::metrics::{RoutingOverheadMetrics, register_router_queue_metrics};
use dynamo_runtime::DistributedRuntime;
use dynamo_runtime::config::env_is_truthy;
use dynamo_runtime::config::environment_names::llm as env_llm;
use dynamo_runtime::discovery::{Discovery, KVStoreDiscovery};
use dynamo_runtime::logging::make_system_request_span;
use dynamo_runtime::metrics::{
    AttachedPrometheusRegistry, MetricsRegistry,
    request_plane::ensure_request_plane_metrics_registered_prometheus,
    tokio_perf::ensure_tokio_perf_metrics_registered_prometheus,
    transport_metrics::ensure_transport_metrics_registered_prometheus,
};
use tokio::sync::watch;
use tokio_rustls::TlsAcceptor;
use tokio_util::sync::CancellationToken;
use tower_http::classify::ServerErrorsFailureClass;
use tower_http::trace::TraceLayer;

use super::busy_threshold;
use super::extension::{FrontendExtensionContext, FrontendRouteExtension};
use super::health;
use super::metrics_reg;
use super::route_doc::RouteDoc;
use super::router_policy;
use super::worker_metrics;

static HTTP_SVC_METRICS_PATH_ENV: &str = "DYN_HTTP_SVC_METRICS_PATH";
static HTTP_SVC_LIVE_PATH_ENV: &str = "DYN_HTTP_SVC_LIVE_PATH";

/// Assembled system routes (`/health`, `/live`, `/metrics`, plus extensions)
/// ready to be served by the host or embedded onto an HTTP input's listener.
pub(crate) struct SystemRoutes {
    pub(crate) docs: Vec<RouteDoc>,
    pub(crate) router: Router<health::ModelReadiness>,
}

/// Host-driven two-phase lifecycle handle shared with every frontend input.
///
/// An input that keeps graceful shutdown on (HTTP, KServe gRPC) follows one drain
/// contract:
///
/// 1. Drain: [`Self::drain_token`] fires and the shared [`ServiceObserver`] stage
///    becomes `Draining`. The input stops taking new work: it stops admitting
///    requests, or stops claiming them.
/// 2. The host waits until every in-flight permit is dropped, or until the
///    graceful shutdown timeout. The input takes a permit on the shared observer
///    for each request ([`Self::acquire_inflight`], or the HTTP readiness
///    middleware), so the wait covers its requests.
/// 3. Stop: [`Self::wait_for_drain_complete`] resolves with the remaining
///    connection-close grace period and [`Self::shutdown_token`] fires. The input
///    cancels whatever is still running.
///
/// An input that calls `disable_graceful_shutdown` (text) takes no permit: the
/// host skips step 2 and fires the shutdown token as soon as the drain starts.
#[derive(Clone)]
pub(crate) struct InputLifecycle {
    observer: Arc<ServiceObserver>,
    drain_token: CancellationToken,
    stop_token: CancellationToken,
    drain_done: watch::Receiver<Option<Duration>>,
}

#[derive(Clone)]
pub(crate) struct LifecycleController {
    observer: Arc<ServiceObserver>,
    drain_token: CancellationToken,
    stop_token: CancellationToken,
    drain_done: watch::Sender<Option<Duration>>,
}

impl InputLifecycle {
    pub(crate) fn new_pair() -> (Self, LifecycleController) {
        let observer = Arc::new(ServiceObserver::default());
        let drain_token = CancellationToken::new();
        let stop_token = CancellationToken::new();
        let (drain_done_tx, drain_done_rx) = watch::channel(None);
        (
            Self {
                observer: observer.clone(),
                drain_token: drain_token.clone(),
                stop_token: stop_token.clone(),
                drain_done: drain_done_rx,
            },
            LifecycleController {
                observer,
                drain_token,
                stop_token,
                drain_done: drain_done_tx,
            },
        )
    }

    pub(crate) fn observer(&self) -> &Arc<ServiceObserver> {
        &self.observer
    }

    /// Take the in-flight permit for one request, and hold it until the request is
    /// done. The host's drain waits for every permit; a request that holds none is
    /// invisible to that wait and is cut as soon as the drain starts.
    pub(crate) fn acquire_inflight(&self) -> InflightPermit {
        self.observer.acquire_inflight()
    }

    /// Cancelled as soon as graceful shutdown begins (phase 1).
    pub(crate) fn drain_token(&self) -> CancellationToken {
        self.drain_token.clone()
    }

    /// Cancelled only after inflight work drains or the shutdown timeout
    /// expires (phase 2).
    pub(crate) fn shutdown_token(&self) -> CancellationToken {
        self.stop_token.clone()
    }

    /// Resolves with the remaining connection-close grace period once phase 1
    /// drain has finished.
    pub(crate) async fn wait_for_drain_complete(&self) -> Duration {
        let mut rx = self.drain_done.clone();
        loop {
            if let Some(remaining) = *rx.borrow_and_update() {
                return remaining;
            }
            if rx.changed().await.is_err() {
                return Duration::ZERO;
            }
        }
    }
}

impl LifecycleController {
    pub(crate) fn start_draining(&self) {
        self.observer.start_draining();
        self.drain_token.cancel();
    }

    pub(crate) async fn wait_inflight_zero_or_timeout(&self, timeout: Duration) -> bool {
        self.observer.wait_inflight_zero_or_timeout(timeout).await
    }

    pub(crate) fn inflight_count(&self) -> u64 {
        self.observer.inflight_count()
    }

    /// End phase 1 with the grace period open connections get to close. The
    /// first call sets it: an input that exits once the drain has finished calls
    /// this with zero, and must not replace the coordinator's remaining grace.
    pub(crate) fn finish_drain(&self, remaining_grace: Duration) {
        self.drain_done.send_if_modified(|grace| {
            if grace.is_some() {
                return false;
            }
            *grace = Some(remaining_grace);
            true
        });
        self.stop_token.cancel();
    }

    pub(crate) fn start_stopping(&self) {
        self.observer.start_stopping();
        let _ = self.drain_done.send(Some(Duration::ZERO));
        self.drain_token.cancel();
        self.stop_token.cancel();
    }
}

#[derive(Default)]
pub(crate) struct FrontendCoreConfig {
    pub(crate) metrics_prefix: Option<String>,
    /// The core's liveness token follows this parent token.
    pub(crate) cancel_token: Option<CancellationToken>,
    /// Lists the live instances for `/health?instances=true`. When this is unset, an
    /// in-memory one that lists nothing is used. The host leaves it unset for an
    /// in-process engine and for a system listener it serves itself.
    pub(crate) discovery: Option<Arc<dyn Discovery>>,
    /// The runtime's registry tree, which `/metrics` also serves.
    pub(crate) runtime_metrics: Option<MetricsRegistry>,
    /// The `router_id` label of the routing overhead metrics.
    pub(crate) router_id: Option<u64>,
}

/// What a frontend owns once, for every input: the model catalog, the request
/// metrics and Prometheus registry, discovery for `/health`, and the lifecycle
/// controller.
pub(crate) struct FrontendCore {
    handle: Arc<FrontendHandle>,
    lifecycle_controller: LifecycleController,
    model_changes: watch::Sender<u64>,
}

/// Shared handle handed to inputs and services.
pub(crate) struct FrontendHandle {
    catalog: Arc<ModelManager>,
    model_changes: watch::Receiver<u64>,
    request_metrics: Arc<Metrics>,
    registry: Registry,
    lifecycle: InputLifecycle,
    discovery: Arc<dyn Discovery>,
    cancel_token: CancellationToken,
    runtime_metrics: Option<MetricsRegistry>,
    runtime_metrics_attachment: OnceLock<Option<AttachedPrometheusRegistry>>,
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
        // Installed here, once for every transport, so that no input has to
        // remember it: the hook belongs to the request metrics this core owns.
        metrics_reg::install_nvtx_first_token_hook();

        let registry = Registry::new();
        metrics_reg::register_frontend_metrics_start_time_metric(&registry)?;
        metrics_reg::register_with_model_manager(&request_metrics, &registry, catalog.clone())?;
        // Readiness is evaluated from the live routing catalog at scrape time.
        metrics_reg::register_model_ready_metric(
            &registry,
            catalog.clone(),
            config.metrics_prefix,
        )?;
        worker_metrics::register_worker_metrics(&registry, catalog.clone())?;
        // A failure to register one of the families below is logged and does not
        // stop the frontend.
        let router_overhead = config
            .router_id
            .map(|router_id| RoutingOverheadMetrics::register(&registry, router_id));
        let optional: [(&str, Result<(), String>); 7] = [
            // Updated by KvScheduler on enqueue, update and free.
            (
                "router queue",
                register_router_queue_metrics(&registry).map_err(|e| e.to_string()),
            ),
            (
                "routing overhead",
                router_overhead.unwrap_or(Ok(())).map_err(|e| e.to_string()),
            ),
            (
                "request plane",
                ensure_request_plane_metrics_registered_prometheus(&registry)
                    .map_err(|e| e.to_string()),
            ),
            (
                "frontend perf",
                ensure_frontend_perf_metrics_registered_prometheus(&registry)
                    .map_err(|e| e.to_string()),
            ),
            (
                "tokio perf",
                ensure_tokio_perf_metrics_registered_prometheus(&registry)
                    .map_err(|e| e.to_string()),
            ),
            (
                "transport",
                ensure_transport_metrics_registered_prometheus(&registry)
                    .map_err(|e| e.to_string()),
            ),
            (
                "LoRA allocation",
                register_lora_allocation_metrics(&registry).map_err(|e| e.to_string()),
            ),
        ];
        for (metrics, result) in optional {
            if let Err(error) = result {
                tracing::warn!(metrics, %error, "Failed to register frontend metrics");
            }
        }

        let (lifecycle, lifecycle_controller) = InputLifecycle::new_pair();
        let (model_changes, model_changes_rx) = watch::channel(0);
        let handle = Arc::new(FrontendHandle {
            catalog,
            model_changes: model_changes_rx,
            request_metrics,
            registry,
            lifecycle,
            discovery,
            cancel_token,
            runtime_metrics: config.runtime_metrics,
            runtime_metrics_attachment: OnceLock::new(),
        });
        Ok(Self {
            handle,
            lifecycle_controller,
            model_changes,
        })
    }

    pub(crate) fn catalog(&self) -> &Arc<ModelManager> {
        self.handle.catalog()
    }

    pub(crate) fn handle(&self) -> &Arc<FrontendHandle> {
        &self.handle
    }

    pub(crate) fn lifecycle_controller(&self) -> &LifecycleController {
        &self.lifecycle_controller
    }

    pub(crate) fn model_change_signal(&self) -> watch::Sender<u64> {
        self.model_changes.clone()
    }
}

impl FrontendHandle {
    pub(crate) fn catalog(&self) -> &Arc<ModelManager> {
        &self.catalog
    }

    pub(crate) fn model_changes(&self) -> watch::Receiver<u64> {
        self.model_changes.clone()
    }

    pub(crate) fn request_metrics(&self) -> &Arc<Metrics> {
        &self.request_metrics
    }

    pub(crate) fn registry(&self) -> &Registry {
        &self.registry
    }

    pub(crate) fn lifecycle(&self) -> &InputLifecycle {
        &self.lifecycle
    }

    pub(crate) fn discovery(&self) -> &Arc<dyn Discovery> {
        &self.discovery
    }

    pub(crate) fn cancel_token(&self) -> &CancellationToken {
        &self.cancel_token
    }

    pub(crate) fn admin_routes(&self) -> [(Vec<RouteDoc>, Router); 2] {
        [
            router_policy::router_policy_router(self.catalog.clone()),
            busy_threshold::router(self.catalog.clone(), "/busy_threshold"),
        ]
    }

    /// Assemble `/metrics`, `/health`, `/live`, and all configured route
    /// extensions into one [`SystemRoutes`] bundle, rejecting duplicate
    /// `(method, path)` registrations.
    pub(crate) fn build_system_routes(
        &self,
        extensions: &[FrontendRouteExtension],
    ) -> anyhow::Result<SystemRoutes> {
        let observer = self.lifecycle.observer();
        let (metrics_docs, metrics_router) = metrics_reg::router(
            self.registry.clone(),
            std::env::var(HTTP_SVC_METRICS_PATH_ENV).ok(),
            self.runtime_metrics.clone(),
        );
        let (live_docs, live_router) = health::live_check_router(
            self.cancel_token.clone(),
            std::env::var(HTTP_SVC_LIVE_PATH_ENV).ok(),
        );
        let mut parts = vec![
            (metrics_docs, metrics_router.with_state(())),
            health::health_check_router(
                observer.clone(),
                self.discovery.clone(),
                Some(health::configured_health_path()),
            ),
            (live_docs, live_router.with_state(())),
        ];
        for extension in extensions {
            let context = FrontendExtensionContext::new(
                self.catalog.clone(),
                observer.clone(),
                self.cancel_token.clone(),
            );
            let (docs, router) = extension(context)?.into_parts();
            parts.push((docs, router.with_state(())));
        }
        let mut docs = Vec::new();
        let mut seen = HashSet::new();
        let mut router = Router::new();
        for (route_docs, route) in parts {
            for doc in route_docs {
                if !seen.insert((doc.method().clone(), doc.path().to_owned())) {
                    anyhow::bail!("duplicate HTTP route registered: {doc}");
                }
                docs.push(doc);
            }
            router = router.merge(route);
        }
        Ok(SystemRoutes { docs, router })
    }

    /// Attach the frontend's Prometheus registry to the runtime's OTLP export
    /// tree. Call once fallible startup (config validation and listener binds)
    /// has succeeded so a failed start leaves no registry attached.
    pub(crate) fn attach_to_runtime_metrics(&self) {
        self.runtime_metrics_attachment.get_or_init(|| {
            self.runtime_metrics
                .as_ref()
                .map(|runtime| runtime.add_prometheus_registry(self.registry.clone()))
        });
    }
}

/// Validate TLS configuration from `LocalModel` fail-fast (before discovery
/// starts) and build one shared [`TlsAcceptor`] for the listeners of an input
/// that serves TLS. The host does not call this for any other input.
pub(crate) fn build_host_tls(model: &LocalModel) -> anyhow::Result<Option<TlsAcceptor>> {
    match (
        model.tls_cert_path(),
        model.tls_key_path(),
        model.tls_client_ca_cert_path(),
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
            Ok(Some(build_tls_acceptor(
                Path::new(tls_cert_path),
                Path::new(tls_key_path),
                tls_client_ca_cert_path,
            )?))
        }
        (None, None, None) => Ok(None),
        (None, None, Some(_)) => {
            anyhow::bail!("--tls-client-ca-cert-path requires --tls-cert-path and --tls-key-path");
        }
        (_, _, _) => {
            anyhow::bail!(
                "Both --tls-cert-path and --tls-key-path must be provided together to enable TLS"
            );
        }
    }
}

/// Logs each response of the system, admin, RL, and inference routes.
pub(crate) fn log_http_response(
    response: &Response<Body>,
    latency: Duration,
    _span: &tracing::Span,
) {
    let status = response.status();
    let latency_ms = latency.as_millis();
    let class = response
        .extensions()
        .get::<dynamo_metrics::request::RequestFailure>()
        .map(dynamo_metrics::request::RequestFailure::class)
        .or_else(|| {
            use dynamo_error::ErrorClass;
            if status.as_u16() == 499 {
                Some(ErrorClass::Cancelled)
            } else if status.is_success() || status.is_redirection() || status.is_informational() {
                None
            } else if status == dynamo_error::http::overload_status_code()
                || status == StatusCode::TOO_MANY_REQUESTS
            {
                Some(ErrorClass::CapacityExhausted)
            } else if status == StatusCode::SERVICE_UNAVAILABLE {
                Some(ErrorClass::Unavailable)
            } else if status.is_client_error() {
                Some(ErrorClass::InvalidRequest)
            } else {
                Some(ErrorClass::Internal)
            }
        });
    let Some(class) = class else {
        tracing::info!(status = %status.as_u16(), latency_ms = %latency_ms, "http response sent");
        return;
    };
    match dynamo_metrics::request::error_log_level(class) {
        tracing::Level::DEBUG => {
            tracing::debug!(status = %status.as_u16(), latency_ms = %latency_ms, "http response sent")
        }
        tracing::Level::WARN => {
            tracing::warn!(status = %status.as_u16(), latency_ms = %latency_ms, "http response sent")
        }
        _ => {
            tracing::error!(status = %status.as_u16(), latency_ms = %latency_ms, "http response sent")
        }
    }
}

/// Logs body and stream failures. A 5xx status is already on the
/// [`log_http_response`] line, so the default `response failed` ERROR line for
/// it would be a duplicate.
pub(crate) fn log_http_failure(
    failure: ServerErrorsFailureClass,
    latency: Duration,
    _span: &tracing::Span,
) {
    if let ServerErrorsFailureClass::Error(error) = failure {
        tracing::error!(latency_ms = %latency.as_millis(), error = %error, "response failed");
    }
}

pub(crate) fn system_trace_layer(router: Router) -> Router {
    router.layer(
        TraceLayer::new_for_http()
            .make_span_with(make_system_request_span)
            .on_response(log_http_response)
            .on_failure(log_http_failure),
    )
}

pub(crate) fn admin_api_enabled_from_env() -> bool {
    env_is_truthy(env_llm::DYN_ENABLE_FRONTEND_ADMIN_API)
}

pub(crate) fn default_admin_host() -> String {
    std::env::var(env_llm::DYN_FRONTEND_ADMIN_HOST).unwrap_or_else(|_| "127.0.0.1".to_string())
}

pub(crate) fn default_admin_port() -> u16 {
    std::env::var(env_llm::DYN_FRONTEND_ADMIN_PORT)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8002)
}

pub(crate) fn default_rl_port() -> u16 {
    std::env::var("DYN_RL_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8001)
}

pub(crate) fn rl_routes(runtime: &DistributedRuntime) -> anyhow::Result<Router> {
    let config = dynamo_rl::RlDiscoveryConfig::from_env(Arc::new(runtime.clone()));
    let state = dynamo_rl::RlDiscoveryState::new_from_env(config);
    Ok(system_trace_layer(dynamo_rl::rl_router(state)))
}

/// Bind eagerly and spawn the admin listener until `cancel_token` fires.
pub(crate) fn spawn_admin_listener(
    admin_router: Router,
    addr: SocketAddr,
    tls: Option<TlsAcceptor>,
    cancel_token: &CancellationToken,
) -> anyhow::Result<()> {
    let listener = dynamo_http_server::server::bind_listener(addr)
        .map_err(|e| anyhow::anyhow!("Failed to bind admin listener on {addr}: {e}"))?;
    spawn_admin_on_listener(admin_router, listener, tls, cancel_token)
}

pub(crate) fn spawn_admin_on_listener(
    admin_router: Router,
    listener: tokio::net::TcpListener,
    tls: Option<TlsAcceptor>,
    cancel_token: &CancellationToken,
) -> anyhow::Result<()> {
    tracing::info!(address = %listener.local_addr()?, "Admin listener started");
    let admin_cancel = cancel_token.child_token();
    tokio::spawn(dynamo_http_server::server::serve(
        listener,
        tls,
        admin_router,
        dynamo_http_server::server::write_idle_timeout(),
        async move {
            admin_cancel.cancelled_owned().await;
            Duration::ZERO
        },
    ));
    Ok(())
}

/// Bind eagerly and spawn the RL worker discovery listener until
/// `cancel_token` fires.
pub(crate) async fn spawn_rl_listener(
    rl_router: Router,
    host: &str,
    rl_port: u16,
    cancel_token: &CancellationToken,
) -> anyhow::Result<()> {
    let rl_addr = listen_socket_addr(host, rl_port)?;
    let listener = tokio::net::TcpListener::bind(rl_addr).await.map_err(|e| {
        tracing::error!(
            address = %rl_addr,
            error = %e,
            "Failed to bind RL worker discovery listener"
        );
        anyhow::anyhow!("Failed to bind RL worker discovery listener on {rl_addr}: {e}")
    })?;
    tracing::info!(address = %rl_addr, "RL worker discovery listener started");
    let rl_cancel = cancel_token.child_token();
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, rl_router)
            .with_graceful_shutdown(async move {
                rl_cancel.cancelled_owned().await;
            })
            .await
        {
            tracing::error!("RL worker discovery listener error: {e}");
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn an_input_exit_after_the_drain_keeps_the_remaining_grace() {
        let (lifecycle, controller) = InputLifecycle::new_pair();
        controller.finish_drain(Duration::from_secs(5));
        // The input sees the stop token, exits, and reports that it is done.
        controller.finish_drain(Duration::ZERO);

        assert_eq!(
            lifecycle.wait_for_drain_complete().await,
            Duration::from_secs(5)
        );
        assert!(lifecycle.shutdown_token().is_cancelled());
    }
}
