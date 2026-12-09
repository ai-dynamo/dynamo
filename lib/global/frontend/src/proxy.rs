// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Global Frontend's HTTP server. Each `POST /v1/...` request goes, as
//! received, to the same route on the pool frontend its selector picks, and
//! the pool's response comes back as sent. Only the request's `model` is
//! read; the pool frontend validates, preprocesses, and formats everything
//! else exactly as for a request sent to it directly.

use std::io;
use std::pin::pin;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, HeaderName, Method, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use dynamo_frontend_protocols::agents::HEADER_DYNAMO_SESSION_ID;
use dynamo_global_common::{PolicyVersion, ReplicaPolicyStatus, RouterReplicaId};
use dynamo_global_router::affinity::{ANONYMOUS_TENANT, tenant_id};
use dynamo_global_router::{
    InFlightTracker, Pool, PoolSelector, RoutingRequest, SelectionCoreSelector,
};
use dynamo_runtime::config::environment_names::llm::DYN_HTTP_BODY_LIMIT_MB;
use dynamo_runtime::metrics::prometheus_names::frontend_service::error_type;
use futures::StreamExt;
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder;
use hyper_util::service::TowerToHyperService;
use serde::Deserialize;
use serde_json::json;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use url::Url;

use crate::PoolSnapshot;
use crate::metrics::{FailoverReason, Metrics};
use crate::policy::{PolicyController, extract_arrival_context};

/// The request body limit when `DYN_HTTP_BODY_LIMIT_MB` is unset, as for
/// Dynamo's HTTP service: enough for 500k-token prompts.
const DEFAULT_BODY_LIMIT_MB: usize = 45;
/// How long open requests may run after shutdown starts.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(30);

struct Proxy {
    pools: watch::Receiver<Arc<PoolSnapshot>>,
    selector: Selector,
    in_flight: Arc<InFlightTracker>,
    http: reqwest::Client,
    metrics: Metrics,
    failover: Failover,
    policy: Option<Arc<PolicyController>>,
}

/// How many other pools a request may try, and which status besides 503
/// sends it to one.
#[derive(Clone, Copy, Debug)]
pub struct Failover {
    /// How many other pools a request may be sent to; 0 turns failover off.
    pub max: usize,
    /// The status the pools answer when overloaded, their
    /// `DYN_HTTP_OVERLOAD_STATUS_CODE`. It fails over, as 503 does.
    pub overload: StatusCode,
}

impl Default for Failover {
    /// One other pool, and the pools' default overload status, 529.
    fn default() -> Self {
        Self {
            max: 1,
            overload: StatusCode::from_u16(529).expect("a valid status"),
        }
    }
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
/// `/metrics` serves `metrics`. A request whose pool cannot take it goes to
/// other pools as `failover` says, as long as nothing has reached the client.
pub fn app(
    pools: watch::Receiver<Arc<PoolSnapshot>>,
    selector: Arc<dyn PoolSelector>,
    in_flight: Arc<InFlightTracker>,
    http: reqwest::Client,
    metrics: Metrics,
    failover: Failover,
) -> Router {
    build_router(Proxy {
        pools,
        selector: Selector::Pool(selector),
        in_flight,
        http,
        metrics,
        failover,
        policy: None,
    })
}

/// [`app`], wired with a live [`PolicyController`] for `GET /admin/policy-status`
/// and `POST /admin/policy-refresh`.
pub fn app_with_policy(
    pools: watch::Receiver<Arc<PoolSnapshot>>,
    selector: Arc<dyn PoolSelector>,
    in_flight: Arc<InFlightTracker>,
    http: reqwest::Client,
    metrics: Metrics,
    failover: Failover,
    policy: Arc<PolicyController>,
) -> Router {
    build_router(Proxy {
        pools,
        selector: Selector::Pool(selector),
        in_flight,
        http,
        metrics,
        failover,
        policy: Some(policy),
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
    failover: Failover,
) -> Router {
    build_router(Proxy {
        pools,
        selector: Selector::SelectionCore(selection_core),
        in_flight,
        http,
        metrics,
        failover,
        policy: None,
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
        .route("/admin/policy-status", get(policy_status))
        .route("/admin/policy-refresh", post(policy_refresh))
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
    let snapshot = proxy.pools.borrow().clone();
    let mut candidates = snapshot.pools_for(&model).collect::<Vec<_>>();
    if candidates.is_empty() {
        metrics.rejected(error_type::NOT_FOUND);
        return error(
            StatusCode::NOT_FOUND,
            format!("model {model} is not served"),
        );
    }
    remove_hop_headers(&mut headers);
    headers.remove(header::HOST);
    headers.insert(header::CONTENT_LENGTH, body.len().into());
    // Cloned, because the last attempt moves `headers` into its send.
    let session = headers.get(HEADER_DYNAMO_SESSION_ID).cloned();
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
    let fallback_org = (tenant != ANONYMOUS_TENANT).then_some(tenant.as_str());
    let arrival = proxy
        .policy
        .is_some()
        .then(|| extract_arrival_context(&model, &body, &headers, fallback_org, session.is_some()));
    let request = RoutingRequest::new(&model)
        .with_session(session.as_ref().and_then(|session| session.to_str().ok()))
        .with_tenant(&tenant)
        .with_arrival(arrival.as_ref());
    let mut failovers = 0;
    // The previous attempt's failure, passed through if no other pool is
    // chosen.
    let mut failed = None;
    let (pool, upstream, in_flight) = loop {
        // A retry is selected without the session, so that a failover does
        // not move the session to the pool it falls back to, and as a retry,
        // so that it does not take round robin's turn.
        let request = match failed {
            None => request,
            Some(_) => request.with_session(None).with_retry(true),
        };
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
            match failed {
                None => {
                    metrics.rejected(error_type::UNAVAILABLE);
                    let message = format!("no pool can serve model {model}");
                    return error(StatusCode::SERVICE_UNAVAILABLE, message);
                }
                Some(Failed::Answered(pool, upstream, _)) => {
                    break (pool, upstream, proxy.in_flight.start(&pool.id));
                }
                Some(Failed::NoResponse(message)) => {
                    return error(StatusCode::SERVICE_UNAVAILABLE, message);
                }
            }
        };
        if let Some(failed) = failed.take() {
            failovers += 1;
            metrics.failover(failed.reason());
        }
        let pool = target.pool;
        let Some(url) = route_url(target.frontend, &uri) else {
            metrics.rejected(error_type::VALIDATION);
            return error(StatusCode::BAD_REQUEST, "invalid route".to_owned());
        };
        let last = failovers == proxy.failover.max
            || !candidates
                .iter()
                .any(|other| other.id != pool.id && !other.frontends.is_empty());
        let (headers, body) = if last {
            (std::mem::take(&mut headers), std::mem::take(&mut body))
        } else {
            (headers.clone(), body.clone())
        };
        tracing::debug!(pool = %pool.id, %url, "forwarding request");
        // A stream body cannot be copied, so reqwest keeps none for redirects.
        // The last attempt's bytes are freed once written to the pool; an
        // earlier attempt shares them with the next, until its pool answers.
        let upload =
            reqwest::Body::wrap_stream(futures::stream::once(futures::future::ready(Ok::<
                _,
                io::Error,
            >(
                body
            ))));
        // If the client leaves while the pool queues the request, this handler
        // is dropped, which drops the send and closes the pool connection,
        // cancelling the request there, and counts it as cancelled.
        let sending = metrics.sending(pool);
        match proxy
            .http
            .request(method.clone(), url.clone())
            .headers(headers)
            .body(upload)
            .send()
            .await
        {
            Ok(upstream) => {
                let status = upstream.status();
                sending.answered(Some(status));
                match failover_reason(status, proxy.failover.overload) {
                    Some(reason) if !last => {
                        tracing::debug!(
                            pool = %pool.id,
                            %url,
                            %status,
                            "pool cannot take the request"
                        );
                        failed = Some(Failed::Answered(pool, upstream, reason));
                    }
                    _ => break (pool, upstream, in_flight),
                }
            }
            Err(failure) => {
                sending.answered(None);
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
                if last {
                    return error(StatusCode::SERVICE_UNAVAILABLE, message);
                }
                failed = Some(Failed::NoResponse(message));
            }
        }
        // The next selection must not count this request against its pool.
        drop(in_flight);
        candidates.retain(|candidate| candidate.id != pool.id);
    };

    let status = upstream.status();
    let mut timing = status
        .is_success()
        .then(|| metrics.response(pool, received));
    let mut headers = upstream.headers().clone();
    remove_hop_headers(&mut headers);
    // The stream keeps the request counted in flight, and times it, until it
    // ends or the client drops it; dropping it closes the pool connection.
    let body = upstream.bytes_stream().map(move |chunk| {
        let _in_flight = &in_flight;
        if let Some(timing) = &mut timing {
            timing.chunk(&chunk);
        }
        chunk
    });
    let mut response = Response::new(Body::from_stream(body));
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    response
}

/// A pool's failure to take a request, held until another pool is chosen.
enum Failed<'a> {
    /// The pool answered with a status that sends the request elsewhere.
    Answered(&'a Pool, reqwest::Response, FailoverReason),
    /// The pool sent no response; the message the client gets if no other
    /// pool is chosen.
    NoResponse(String),
}

impl Failed<'_> {
    fn reason(&self) -> FailoverReason {
        match self {
            Self::Answered(.., reason) => *reason,
            Self::NoResponse(_) => FailoverReason::NoResponse,
        }
    }
}

/// Why a pool's answer sends the request to another pool, if it does: 503,
/// or `overload`, the overload status, even where a status such as 429
/// would otherwise pass through.
fn failover_reason(status: StatusCode, overload: StatusCode) -> Option<FailoverReason> {
    if status == StatusCode::SERVICE_UNAVAILABLE {
        Some(FailoverReason::Unavailable)
    } else if status == overload {
        Some(FailoverReason::Overloaded)
    } else {
        None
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
    let data = snapshot
        .models()
        .into_iter()
        .map(|model| json!({"id": model, "object": "model", "created": created, "owned_by": "nvidia"}))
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

/// Returns this replica's active routing-policy convergence status.
async fn policy_status(State(proxy): State<Arc<Proxy>>) -> Response {
    let status = match &proxy.policy {
        Some(controller) => controller.status(),
        None => ReplicaPolicyStatus {
            replica: RouterReplicaId("local/global-frontend".to_owned()),
            policy_version: Some(PolicyVersion::INITIAL),
            policy_digest: None,
            applied_at_ms: None,
            last_error: None,
        },
    };
    Json(status).into_response()
}

/// Triggers an immediate reload of the active routing policy from GDS.
async fn policy_refresh(State(proxy): State<Arc<Proxy>>) -> Response {
    let Some(controller) = &proxy.policy else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            Json(json!({"error": "routing policy controller is not configured"})),
        )
            .into_response();
    };
    if !controller.has_gds_source() {
        return (
            StatusCode::NOT_IMPLEMENTED,
            Json(json!({"error": "routing policy refresh requires GDS discovery"})),
        )
            .into_response();
    }
    match controller.refresh_now().await {
        Ok(status) => Json(status).into_response(),
        Err(status) => (StatusCode::SERVICE_UNAVAILABLE, Json(status)).into_response(),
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
    fn only_503_and_the_overload_status_fail_over() {
        let status = |code| StatusCode::from_u16(code).unwrap();
        let overload = status(529);
        assert_eq!(
            failover_reason(status(503), overload),
            Some(FailoverReason::Unavailable)
        );
        assert_eq!(
            failover_reason(overload, overload),
            Some(FailoverReason::Overloaded)
        );
        for code in [200, 400, 429, 500, 502, 504] {
            assert_eq!(failover_reason(status(code), overload), None, "{code}");
        }
        // A configured overload status fails over even where it would
        // otherwise pass through; 503 keeps its own reason.
        assert_eq!(
            failover_reason(status(429), status(429)),
            Some(FailoverReason::Overloaded)
        );
        assert_eq!(
            failover_reason(status(503), status(503)),
            Some(FailoverReason::Unavailable)
        );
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
