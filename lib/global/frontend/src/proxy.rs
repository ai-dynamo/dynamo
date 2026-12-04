// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Global Frontend's HTTP server. Each `POST /v1/...` request goes, as
//! received, to the same route on the pool frontend its selector picks, and
//! the pool's response comes back as sent. When a [`ModelSelector`] is
//! configured and handles the request's `model`, it selects the target
//! concrete model first and rewrites the top-level JSON `model` field when
//! needed before pool selection runs.

use std::collections::BTreeMap;
use std::io;
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use dynamo_frontend_protocols::agents::session_affinity_header_value;
use dynamo_global_router::affinity::tenant_id;
use dynamo_global_router::{
    InFlightTracker, PoolSelector, PoolSignals, RoutingRequest, SelectionCoreSelector,
};
use dynamo_model_selector::{
    ModelSelectionError, ModelSelectionOutcome, ModelSelectionRequest, ModelSelector,
    SelectorInputs, SessionInfo, rewrite_request_model,
};
use dynamo_runtime::config::environment_names::llm::DYN_HTTP_BODY_LIMIT_MB;
use dynamo_runtime::metrics::prometheus_names::frontend_service::error_type;
use futures::Stream;
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder;
use hyper_util::service::TowerToHyperService;
use serde::Deserialize;
use serde_json::json;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use tracing::Instrument;
use url::Url;

use crate::metrics::{Metrics, ResponseMetrics};
use crate::{PoolCatalogView, PoolSnapshot};

/// The request body limit when `DYN_HTTP_BODY_LIMIT_MB` is unset, as for
/// Dynamo's HTTP service: enough for 500k-token prompts.
const DEFAULT_BODY_LIMIT_MB: usize = 45;
/// How long open requests may run after shutdown starts.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(30);

/// Optional extensions wired into the Global Frontend HTTP server.
#[derive(Clone, Default)]
pub struct ProxyOptions {
    pub model_selector: Option<Arc<dyn ModelSelector>>,
    pub signals: Option<Arc<PoolSignals>>,
}

impl ProxyOptions {
    pub fn with_model_selector(mut self, selector: Arc<dyn ModelSelector>) -> Self {
        self.model_selector = Some(selector);
        self
    }

    pub fn with_signals(mut self, signals: Arc<PoolSignals>) -> Self {
        self.signals = Some(signals);
        self
    }
}

struct Proxy {
    pools: watch::Receiver<Arc<PoolSnapshot>>,
    selector: Selector,
    model_selector: Option<Arc<dyn ModelSelector>>,
    signals: Option<Arc<PoolSignals>>,
    in_flight: Arc<InFlightTracker>,
    http: reqwest::Client,
    metrics: Metrics,
}

/// A pool selector, or the router core.
enum Selector {
    Pool(Arc<dyn PoolSelector>),
    SelectionCore(Arc<SelectionCoreSelector>),
}

/// The Global Frontend's routes over the pools `pools` publishes.
///
/// Each request counts in `in_flight` from its pool choice until its
/// response ends; selectors and signals that weigh this process's own
/// requests must read the same tracker. `http` must not set a total request
/// timeout, because a response streams for as long as the pool generates.
/// `/metrics` serves `metrics`.
pub fn app(
    pools: watch::Receiver<Arc<PoolSnapshot>>,
    selector: Arc<dyn PoolSelector>,
    in_flight: Arc<InFlightTracker>,
    http: reqwest::Client,
    metrics: Metrics,
) -> Router {
    app_with_options(
        pools,
        selector,
        in_flight,
        http,
        metrics,
        ProxyOptions::default(),
    )
}

/// [`app`], with optional extensions such as a pre-routing [`ModelSelector`].
pub fn app_with_options(
    pools: watch::Receiver<Arc<PoolSnapshot>>,
    selector: Arc<dyn PoolSelector>,
    in_flight: Arc<InFlightTracker>,
    http: reqwest::Client,
    metrics: Metrics,
    options: ProxyOptions,
) -> Router {
    build_router(Proxy {
        pools,
        selector: Selector::Pool(selector),
        model_selector: options.model_selector,
        signals: options.signals,
        in_flight,
        http,
        metrics,
    })
}

/// [`app`], selecting through `selection_core`, which must count in `in_flight`.
/// `pools` is the receiver its `reconcile_catalog` returns.
pub fn app_with_selection_core(
    pools: watch::Receiver<Arc<PoolSnapshot>>,
    selection_core: Arc<SelectionCoreSelector>,
    in_flight: Arc<InFlightTracker>,
    http: reqwest::Client,
    metrics: Metrics,
) -> Router {
    app_with_selection_core_options(
        pools,
        selection_core,
        in_flight,
        http,
        metrics,
        ProxyOptions::default(),
    )
}

/// [`app_with_selection_core`], with optional extensions such as a pre-routing
/// [`ModelSelector`].
pub fn app_with_selection_core_options(
    pools: watch::Receiver<Arc<PoolSnapshot>>,
    selection_core: Arc<SelectionCoreSelector>,
    in_flight: Arc<InFlightTracker>,
    http: reqwest::Client,
    metrics: Metrics,
    options: ProxyOptions,
) -> Router {
    build_router(Proxy {
        pools,
        selector: Selector::SelectionCore(selection_core),
        model_selector: options.model_selector,
        signals: options.signals,
        in_flight,
        http,
        metrics,
    })
}

fn build_router(proxy: Proxy) -> Router {
    let proxy = Arc::new(proxy);
    Router::new()
        .route("/v1/models", get(models))
        .route("/v1/{*route}", post(forward))
        .route("/metrics", get(scrape))
        .route("/health", get(health))
        .route("/live", get(|| async { Json(json!({"status": "live"})) }))
        .fallback(|| async { error(StatusCode::NOT_FOUND, "no such route".to_owned()) })
        .layer(DefaultBodyLimit::max(body_limit()))
        .with_state(proxy)
}

/// Serves `app` on `listener` until `shutdown` fires. Then it stops accepting
/// connections and lets open ones finish their requests; any still open after
/// a grace period are closed, dropping their response bodies.
pub async fn serve(listener: TcpListener, app: Router, shutdown: CancellationToken) {
    // A connection task is polled on every wakeup, i.e. for every forwarded
    // response chunk, and each poll also polls its shutdown signal. Each
    // connection waits on its own child token, whose lock no other connection
    // touches; `axum::serve` has every connection poll one shared `Notify`,
    // which locks its waiter list on every poll of a pending waiter. This
    // mirrors lib/http-server/src/server.rs.
    //
    // Build each route's handler once, as `Router::into_make_service` does,
    // not per request.
    let app = app.with_state(());
    let graceful = CancellationToken::new();
    let hard = CancellationToken::new();
    let _close_connections = hard.clone().drop_guard();
    let connections = TaskTracker::new();
    let mut shutdown = pin!(shutdown.cancelled());
    loop {
        let stream = tokio::select! {
            biased;
            _ = &mut shutdown => break,
            stream = accept(&listener) => stream,
        };
        let connection = serve_connection(stream, app.clone(), graceful.child_token());
        connections.spawn(hard.child_token().run_until_cancelled_owned(connection));
    }

    // Refuse new connections at once instead of leaving them in the backlog.
    drop(listener);
    graceful.cancel();
    connections.close();
    let _ = tokio::time::timeout(SHUTDOWN_GRACE, connections.wait()).await;
}

async fn accept(listener: &TcpListener) -> TcpStream {
    loop {
        match listener.accept().await {
            Ok((stream, _)) => {
                // Streamed tokens are small writes, which Nagle's algorithm
                // would hold for the client's delayed ACK.
                if let Err(error) = stream.set_nodelay(true) {
                    tracing::debug!(%error, "failed to set TCP_NODELAY");
                }
                return stream;
            }
            // Errors such as EMFILE are transient: back off and retry.
            Err(error) => {
                tracing::debug!(%error, "failed to accept a connection");
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    }
}

async fn serve_connection(stream: TcpStream, app: Router, graceful: CancellationToken) {
    let builder = Builder::new(TokioExecutor::new());
    let service = TowerToHyperService::new(app);
    let mut connection = pin!(builder.serve_connection(TokioIo::new(stream), service));
    if graceful
        .run_until_cancelled(connection.as_mut())
        .await
        .is_none()
    {
        connection.as_mut().graceful_shutdown();
        let _ = connection.await;
    }
}

fn body_limit() -> usize {
    std::env::var(DYN_HTTP_BODY_LIMIT_MB)
        .ok()
        .and_then(|mb| mb.parse::<usize>().ok())
        .unwrap_or(DEFAULT_BODY_LIMIT_MB)
        * 1024
        * 1024
}

/// The one field read from a request.
#[derive(Deserialize)]
struct Model {
    model: String,
}

/// Fires `ModelSelector::on_outcome` asynchronously when a handled request ends.
struct OutcomeGuard {
    selector: Arc<dyn ModelSelector>,
    requested_model: String,
    selected_model: String,
    decision_id: Option<String>,
    received: Instant,
    status: Option<u16>,
    completed: bool,
}

impl OutcomeGuard {
    fn set_status(&mut self, status: StatusCode) {
        self.status = Some(status.as_u16());
    }

    fn mark_completed(&mut self) {
        self.completed = true;
    }
}

impl Drop for OutcomeGuard {
    fn drop(&mut self) {
        let selector = self.selector.clone();
        let outcome = ModelSelectionOutcome::new(
            std::mem::take(&mut self.requested_model),
            std::mem::take(&mut self.selected_model),
            self.received.elapsed(),
        )
        .with_decision_id(self.decision_id.take())
        .with_status(self.status)
        .with_cancelled(!self.completed);
        tokio::spawn(
            async move {
                selector.on_outcome(outcome).await;
            }
            .in_current_span(),
        );
    }
}

/// Wraps the upstream response byte stream to hold the in-flight guard, record
/// chunk timings, and mark [`OutcomeGuard`] completed on clean EOF (including
/// fixed `Content-Length` responses where hyper stops polling once all expected
/// bytes have been read).
struct TrackedResponseStream<S, G> {
    inner: Pin<Box<S>>,
    _in_flight: G,
    timing: Option<ResponseMetrics>,
    outcome: Option<OutcomeGuard>,
    expected_bytes: Option<u64>,
    bytes_sent: u64,
}

impl<S, G, E> Stream for TrackedResponseStream<S, G>
where
    S: Stream<Item = Result<Bytes, E>>,
    G: Unpin,
{
    type Item = Result<Bytes, E>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match this.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(chunk)) => {
                if let Some(timing) = &mut this.timing {
                    timing.chunk(&chunk);
                }
                if let Ok(bytes) = &chunk {
                    this.bytes_sent = this.bytes_sent.saturating_add(bytes.len() as u64);
                    if let Some(expected) = this.expected_bytes
                        && this.bytes_sent >= expected
                        && let Some(outcome) = &mut this.outcome
                    {
                        outcome.mark_completed();
                    }
                }
                Poll::Ready(Some(chunk))
            }
            Poll::Ready(None) => {
                if let Some(outcome) = &mut this.outcome {
                    outcome.mark_completed();
                }
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

async fn forward(
    State(proxy): State<Arc<Proxy>>,
    method: Method,
    uri: Uri,
    mut headers: HeaderMap,
    mut body: Bytes,
) -> Response {
    let received = Instant::now();
    let metrics = &proxy.metrics;
    let Ok(Model { model }) = serde_json::from_slice(&body) else {
        metrics.rejected(error_type::VALIDATION);
        let message = "the request body must be a JSON object with a string `model`";
        return error(StatusCode::BAD_REQUEST, message.to_owned());
    };
    let mut model = model;
    let snapshot = proxy.pools.borrow().clone();
    let session = session_affinity_header_value(&headers);
    // Selection happens before the pool authorizes the request, so a session
    // binding is not an admission decision and the Global Frontend does not
    // validate the credential. Keying on a digest of it is what keeps two
    // tenants that reuse one session ID off each other's bindings; the pool
    // still rejects a request whose `authorization` it does not accept.
    let tenant = tenant_id(
        headers
            .get(header::AUTHORIZATION)
            .and_then(|credential| credential.to_str().ok()),
    );

    let mut selector_response_headers: Vec<(HeaderName, HeaderValue)> = Vec::new();
    let mut outcome_guard: Option<OutcomeGuard> = None;

    if let Some(model_selector) = &proxy.model_selector
        && model_selector.handles_model(&model)
    {
        let inputs = model_selector.required_inputs();
        let raw_body = inputs
            .contains(SelectorInputs::BODY)
            .then_some(body.as_ref());
        let sel_request = ModelSelectionRequest::new(&model, uri.path(), &headers)
            .with_tenant(&tenant)
            .with_session(session.as_deref().map(SessionInfo::new))
            .with_raw_body(raw_body);
        let catalog = PoolCatalogView::new(&snapshot, proxy.signals.as_deref());
        let started = Instant::now();
        let decision = match model_selector.select(&sel_request, &catalog).await {
            Ok(decision) => {
                metrics.model_selected(started);
                decision
            }
            Err(sel_error) => {
                metrics.model_selected(started);
                return model_selector_error_response(metrics, sel_error);
            }
        };
        let requested_model_for_outcome = inputs
            .contains(SelectorInputs::OUTCOME)
            .then(|| model.clone());
        if decision.selected_model != model {
            match rewrite_request_model(&body, &decision.selected_model) {
                Ok(rewritten) => {
                    body = rewritten;
                    model = decision.selected_model;
                }
                Err(rewrite_error) => {
                    tracing::warn!(error = %rewrite_error, "failed to rewrite selected model in request body");
                    metrics.rejected(error_type::VALIDATION);
                    return error(
                        StatusCode::BAD_REQUEST,
                        format!("failed to rewrite request model: {rewrite_error}"),
                    );
                }
            }
        }
        selector_response_headers = decision.response_headers;
        if let Some(requested_model) = requested_model_for_outcome {
            outcome_guard = Some(OutcomeGuard {
                selector: model_selector.clone(),
                requested_model,
                selected_model: model.clone(),
                decision_id: decision.decision_id,
                received,
                status: None,
                completed: false,
            });
        }
    }

    let candidates = snapshot.pools_for(&model).collect::<Vec<_>>();
    if candidates.is_empty() {
        if let Some(outcome) = &mut outcome_guard {
            outcome.set_status(StatusCode::NOT_FOUND);
            outcome.mark_completed();
        }
        metrics.rejected(error_type::NOT_FOUND);
        return error(
            StatusCode::NOT_FOUND,
            format!("model {model} is not served"),
        );
    }
    remove_hop_headers(&mut headers);
    headers.remove(header::HOST);
    headers.insert(header::CONTENT_LENGTH, body.len().into());
    let request = RoutingRequest::new(&model)
        .with_session(session.as_deref())
        .with_tenant(&tenant);
    let selecting = Instant::now();
    let selected = match &proxy.selector {
        Selector::Pool(selector) => selector
            .select(&request, &candidates)
            .await
            .map(|target| (target, proxy.in_flight.start(&target.pool.id))),
        Selector::SelectionCore(selection_core) => {
            selection_core.select(&request, &candidates).await
        }
    };
    metrics.selected(selecting);
    let Some((target, in_flight)) = selected else {
        if let Some(outcome) = &mut outcome_guard {
            outcome.set_status(StatusCode::SERVICE_UNAVAILABLE);
            outcome.mark_completed();
        }
        metrics.rejected(error_type::UNAVAILABLE);
        let message = format!("no pool can serve model {model}");
        return error(StatusCode::SERVICE_UNAVAILABLE, message);
    };
    let pool = target.pool;
    let Some(url) = route_url(target.frontend, &uri) else {
        if let Some(outcome) = &mut outcome_guard {
            outcome.set_status(StatusCode::BAD_REQUEST);
            outcome.mark_completed();
        }
        metrics.rejected(error_type::VALIDATION);
        return error(StatusCode::BAD_REQUEST, "invalid route".to_owned());
    };
    tracing::debug!(pool = %pool.id, %url, "forwarding request");
    // A stream body cannot be copied, so reqwest keeps none for redirects,
    // and the bytes are freed once written to the pool.
    let upload = reqwest::Body::wrap_stream(futures::stream::once(futures::future::ready(Ok::<
        _,
        io::Error,
    >(
        body
    ))));
    // If the client leaves while the pool queues the request, this handler
    // is dropped, which drops the send and closes the pool connection,
    // cancelling the request there, and counts it as cancelled.
    let sending = metrics.sending(pool);
    let upstream = match proxy
        .http
        .request(method, url.clone())
        .headers(headers)
        .body(upload)
        .send()
        .await
    {
        Ok(upstream) => upstream,
        Err(failure) => {
            sending.answered(None);
            if let Some(outcome) = &mut outcome_guard {
                outcome.set_status(StatusCode::SERVICE_UNAVAILABLE);
                outcome.mark_completed();
            }
            // reqwest names only the outermost failure ("error sending
            // request"); the cause, such as a refused or reset connection,
            // is in its sources.
            let failure = anyhow::Error::new(failure);
            tracing::warn!(
                pool = %pool.id,
                %url,
                error = format!("{failure:#}"),
                "pool frontend failed"
            );
            let message = format!("pool frontend {url} failed: {failure}");
            return error(StatusCode::SERVICE_UNAVAILABLE, message);
        }
    };

    let status = upstream.status();
    sending.answered(Some(status));
    if let Some(outcome) = &mut outcome_guard {
        outcome.set_status(status);
    }
    let timing = status
        .is_success()
        .then(|| metrics.response(pool, received));
    let mut headers = upstream.headers().clone();
    remove_hop_headers(&mut headers);
    for (name, value) in selector_response_headers {
        if is_disallowed_selector_response_header(&name) {
            continue;
        }
        headers.append(name, value);
    }
    let expected_bytes = outcome_guard
        .is_some()
        .then(|| {
            headers
                .get(header::CONTENT_LENGTH)
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.parse::<u64>().ok())
        })
        .flatten();
    if expected_bytes == Some(0)
        && let Some(outcome) = &mut outcome_guard
    {
        outcome.mark_completed();
    }
    // The stream keeps the request counted in flight, times it, and reports
    // completion/cancellation until it ends or the client drops it; dropping
    // it closes the pool connection.
    let body = TrackedResponseStream {
        inner: Box::pin(upstream.bytes_stream()),
        _in_flight: in_flight,
        timing,
        outcome: outcome_guard,
        expected_bytes,
        bytes_sent: 0,
    };
    let mut response = Response::new(Body::from_stream(body));
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    response
}

fn is_disallowed_selector_response_header(name: &HeaderName) -> bool {
    name == header::CONTENT_LENGTH
        || name == header::TRANSFER_ENCODING
        || name == header::CONNECTION
        || name == header::TE
        || name == header::TRAILER
        || name == header::UPGRADE
        || name == header::PROXY_AUTHENTICATE
        || name == header::PROXY_AUTHORIZATION
        || name.as_str().eq_ignore_ascii_case("keep-alive")
}

fn model_selector_error_response(metrics: &Metrics, failure: ModelSelectionError) -> Response {
    match failure {
        ModelSelectionError::Rejected { status, message } => {
            metrics.rejected(error_type::VALIDATION);
            let status = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST);
            error(status, message)
        }
        ModelSelectionError::MissingInput(message) => {
            metrics.rejected(error_type::VALIDATION);
            error(StatusCode::BAD_REQUEST, message)
        }
        ModelSelectionError::BodyTooLarge { size, limit } => {
            metrics.rejected(error_type::VALIDATION);
            error(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!("request body size {size} bytes exceeds model selector limit {limit}"),
            )
        }
        other => {
            tracing::warn!(error = %other, "model selector failed");
            metrics.rejected(error_type::UNAVAILABLE);
            error(StatusCode::SERVICE_UNAVAILABLE, other.to_string())
        }
    }
}

/// `uri`'s path and query below `frontend`, keeping any path the frontend
/// URL has. `None` if the path would leave it, for example through `..`.
fn route_url(frontend: &Url, uri: &Uri) -> Option<Url> {
    let path = format!("{}{}", frontend.path().trim_end_matches('/'), uri.path());
    let mut url = frontend.clone();
    url.set_path(&path);
    url.set_query(uri.query());
    (url.path() == path).then_some(url)
}

async fn models(State(proxy): State<Arc<Proxy>>) -> Json<serde_json::Value> {
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs());
    let snapshot = proxy.pools.borrow().clone();
    let mut listed: BTreeMap<&str, &str> = snapshot
        .models()
        .into_iter()
        .map(|model| (model, "nvidia"))
        .collect();
    if let Some(selector) = &proxy.model_selector {
        for virtual_model in selector.virtual_models() {
            listed
                .entry(virtual_model.id.as_str())
                .or_insert(virtual_model.owned_by.as_str());
        }
    }
    let data = listed
        .into_iter()
        .map(|(model, owned_by)| {
            json!({"id": model, "object": "model", "created": created, "owned_by": owned_by})
        })
        .collect::<Vec<_>>();
    Json(json!({"object": "list", "data": data}))
}

async fn scrape(State(proxy): State<Arc<Proxy>>) -> Response {
    let pools = proxy.pools.borrow().clone();
    match proxy.metrics.render(&pools) {
        Ok(text) => ([(header::CONTENT_TYPE, prometheus::TEXT_FORMAT)], text).into_response(),
        Err(failure) => {
            tracing::warn!(error = %failure, "failed to encode metrics");
            let message = "failed to encode metrics".to_owned();
            error(StatusCode::INTERNAL_SERVER_ERROR, message)
        }
    }
}

/// Healthy while some pool has a frontend to send to.
async fn health(State(proxy): State<Arc<Proxy>>) -> Response {
    let reachable = proxy
        .pools
        .borrow()
        .pools()
        .iter()
        .any(|pool| !pool.frontends.is_empty());
    if reachable {
        Json(json!({"status": "healthy"})).into_response()
    } else {
        let body = Json(json!({"status": "unhealthy", "message": "no pool has a frontend"}));
        (StatusCode::SERVICE_UNAVAILABLE, body).into_response()
    }
}

/// An error in the OpenAI shape.
fn error(status: StatusCode, message: String) -> Response {
    let kind = if status.is_client_error() {
        "invalid_request_error"
    } else {
        "server_error"
    };
    let body = json!({"error": {"message": message, "type": kind, "code": status.as_u16()}});
    (status, Json(body)).into_response()
}

/// Removes hop-by-hop headers, which apply to one connection only: the fixed
/// ones, and any the `Connection` header names (RFC 9110).
fn remove_hop_headers(headers: &mut HeaderMap) {
    let named = headers
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .filter_map(|name| HeaderName::from_bytes(name.trim().as_bytes()).ok())
        .collect::<Vec<_>>();
    for name in named {
        headers.remove(name);
    }
    for name in [
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    ] {
        headers.remove(name);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn accepted_connections_turn_nagle_off() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let _client = TcpStream::connect(address).await.unwrap();
        let stream = accept(&listener).await;
        assert!(stream.nodelay().unwrap());
    }

    #[test]
    fn hop_by_hop_headers_stay_on_their_connection() {
        let mut headers = HeaderMap::new();
        for (name, value) in [
            ("connection", "keep-alive, x-private"),
            ("x-private", "1"),
            ("transfer-encoding", "chunked"),
            ("keep-alive", "timeout=5"),
            ("x-dynamo-session-id", "s"),
            ("content-type", "application/json"),
        ] {
            headers.insert(HeaderName::from_static(name), value.parse().unwrap());
        }
        remove_hop_headers(&mut headers);
        let mut left = headers.keys().map(HeaderName::as_str).collect::<Vec<_>>();
        left.sort();
        assert_eq!(left, ["content-type", "x-dynamo-session-id"]);
    }

    #[test]
    fn routes_stay_below_the_frontend_url() {
        let route = |frontend: &str, uri: &str| {
            route_url(&frontend.parse().unwrap(), &uri.parse().unwrap()).map(String::from)
        };
        assert_eq!(
            route("http://pool:8000", "/v1/chat/completions?x=1").as_deref(),
            Some("http://pool:8000/v1/chat/completions?x=1")
        );
        assert_eq!(
            route("http://gateway:8080/ohio/", "/v1/responses").as_deref(),
            Some("http://gateway:8080/ohio/v1/responses")
        );
        assert_eq!(route("http://pool:8000", "/v1/../metrics"), None);
    }

    #[test]
    fn only_the_model_is_read() {
        let model = |body: &str| {
            serde_json::from_slice::<Model>(body.as_bytes())
                .ok()
                .map(|Model { model }| model)
        };
        assert_eq!(
            model(r#"{"messages":[{"role":"user","content":"hi"}],"model":"qwen","stream":true}"#)
                .as_deref(),
            Some("qwen")
        );
        for body in [r#"{"messages":[]}"#, r#"{"model":7}"#, "[]", "not json"] {
            assert_eq!(model(body), None, "{body}");
        }
    }
}
