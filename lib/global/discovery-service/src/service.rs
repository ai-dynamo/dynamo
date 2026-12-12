// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Global Discovery Service's HTTP API. Its JSON types are in
//! `dynamo_global_common`, shared with the service's clients.
//!
//! - `POST /pools`: a PoolRelay registers its pool. It calls this on a timer,
//!   and each call is also the pool's heartbeat.
//! - `GET /routers`: the Global Router replicas a PoolRelay connects to.
//! - `POST /routers`: register or renew one router incarnation when explicitly
//!   enabled. Static and MCS router directories answer `501`.
//! - `GET /pools`: the pools a Global Router routes to. `complete` is false
//!   while the list may be missing pools: for one lease after the service
//!   starts, while PoolRelays may not have registered yet; with MCS, also
//!   while the MCS watch keeps failing; and with DynamoDB, also while the
//!   table cannot be reached and for one lease after, and while a pool from
//!   another region of a Global Table is listed past its lease, in case
//!   replication is late. A caller that keeps
//!   its own list replaces it with a complete list, but merges a partial
//!   one: it adds new pools and updates changed ones, keeps known pools that
//!   are missing, and waits for a complete list to remove any. A caller that
//!   knows no pools yet still uses a partial list.
//! - `GET /healthz`: readiness. OK once the backend has answered, which with
//!   DynamoDB follows the startup check of the table. A later failure of the
//!   backend shows in the answers to requests, not here, so that an outage
//!   of a store every replica shares does not take them all out of the
//!   Service at once. Liveness needs only the TCP port. Ready does not mean
//!   the pool list is complete: `GET /pools` says that in `complete`.
//!
//! The service reads and writes only through the [`crate::pool_discovery`]
//! traits. It runs on `dynamo-http-server`, so it gets TLS the way the Dynamo
//! frontend does. mTLS waits until `dynamo-global-discovery-client` can
//! present a client certificate.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::pool_discovery::{
    Completeness, DiscoveryError, PoolDirectory, PoolRegistrar, PoolRegistration, ReplicaDirectory,
    RouterRegistrar, RoutingPolicyStore, RoutingPolicyStoreError,
};
use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use dynamo_global_common::{
    PoolsResponse, PutRoutingPolicyRequest, RouterRegistration, RoutersResponse,
};
use dynamo_http_server::lifecycle::ServiceObserver;
use dynamo_http_server::server::{HttpServer, HttpServerConfig};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

/// The backend behind the API: where the pool and router lists come from,
/// and where registrations go.
pub struct PoolDiscoveryBackend {
    pub pools: Arc<PoolDirectory>,
    pub routers: Arc<ReplicaDirectory>,
    /// `None` when the backend takes no registrations: `POST /pools` then
    /// answers `501`.
    pub registrar: Option<Arc<dyn PoolRegistrar>>,
    /// Enabled explicitly for trusted-network router self-registration.
    pub router_registrar: Option<Arc<dyn RouterRegistrar>>,
    /// Active runtime routing-policy store (`GET/PUT /routing-policy`). `None`
    /// answers `501`.
    pub routing_policy: Option<Arc<dyn RoutingPolicyStore>>,
}

impl fmt::Debug for PoolDiscoveryBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PoolDiscoveryBackend")
            .field("takes_registrations", &self.registrar.is_some())
            .field("has_routing_policy", &self.routing_policy.is_some())
            .finish_non_exhaustive()
    }
}

/// TLS for the listener.
#[derive(Clone, Debug)]
pub struct Tls {
    pub cert: PathBuf,
    pub key: PathBuf,
}

/// The largest request body for pool and router registrations. A registration
/// is a few hundred bytes, and the backend keeps each one for its lease.
const MAX_BODY_BYTES: usize = 64 * 1024;
/// The largest request body for `PUT /routing-policy`.
const MAX_POLICY_BODY_BYTES: usize = 256 * 1024;

/// What the handlers share.
struct Shared {
    backend: PoolDiscoveryBackend,
    /// Both directories have answered `GET /healthz` once.
    answered: AtomicBool,
}

/// The service's HTTP routes.
pub fn routes(backend: PoolDiscoveryBackend) -> Router {
    Router::new()
        .route("/pools", get(list_pools).post(register_pool))
        .route("/routers", get(list_routers).post(register_router))
        .route(
            "/routing-policy",
            get(get_routing_policy)
                .put(put_routing_policy)
                .layer(DefaultBodyLimit::max(MAX_POLICY_BODY_BYTES)),
        )
        .route("/healthz", get(healthz))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(Arc::new(Shared {
            backend,
            answered: AtomicBool::new(false),
        }))
}

/// Serves until `shutdown` is cancelled. Then it stops taking connections and
/// gives requests in flight up to `DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS`
/// (5 s by default) to finish.
pub async fn serve(
    listener: TcpListener,
    backend: PoolDiscoveryBackend,
    tls: Option<Tls>,
    shutdown: CancellationToken,
) -> anyhow::Result<()> {
    let address = listener.local_addr()?;
    let config = HttpServerConfig {
        host: address.ip().to_string(),
        port: address.port(),
        enable_tls: tls.is_some(),
        tls_cert_path: tls.as_ref().map(|tls| tls.cert.clone()),
        tls_key_path: tls.map(|tls| tls.key),
        tls_client_ca_cert_path: None,
    };
    // The observer counts inference requests, and this service has none, so
    // shutdown goes straight to letting open requests finish.
    let observer = Arc::new(ServiceObserver::default());
    HttpServer::prepare(routes(backend), config, Some(listener))
        .await?
        .serve(observer, CancellationToken::new(), shutdown)
        .await
}

/// The body is checked after the registrar, so that a backend without one
/// answers `501` whatever the body is.
async fn register_pool(
    State(shared): State<Arc<Shared>>,
    registration: Result<Json<PoolRegistration>, JsonRejection>,
) -> Response {
    let Some(registrar) = &shared.backend.registrar else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            "this service takes no registrations",
        )
            .into_response();
    };
    let Json(registration) = match registration {
        Ok(registration) => registration,
        Err(rejection) => return rejection.into_response(),
    };
    match registrar.register(registration).await {
        Ok(lease) => Json(lease).into_response(),
        Err(error) => error_response(error),
    }
}

async fn list_pools(State(shared): State<Arc<Shared>>) -> Response {
    match shared.backend.pools.list().await {
        Ok(snapshot) => Json(PoolsResponse {
            complete: snapshot.completeness == Completeness::Exact,
            pools: snapshot.items,
        })
        .into_response(),
        Err(error) => error_response(error),
    }
}

async fn list_routers(State(shared): State<Arc<Shared>>) -> Response {
    match shared.backend.routers.list().await {
        Ok(snapshot) => Json(RoutersResponse {
            routers: snapshot.items,
            complete: snapshot.completeness == Completeness::Exact,
        })
        .into_response(),
        Err(error) => error_response(error),
    }
}

async fn register_router(
    State(shared): State<Arc<Shared>>,
    registration: Result<Json<RouterRegistration>, JsonRejection>,
) -> Response {
    let Some(registrar) = &shared.backend.router_registrar else {
        return (StatusCode::NOT_IMPLEMENTED, "router registration is disabled; router replicas come from configuration or EndpointSlices").into_response();
    };
    let Json(registration) = match registration {
        Ok(registration) => registration,
        Err(rejection) => return rejection.into_response(),
    };
    match registrar.register_router(registration).await {
        Ok(lease) => Json(lease).into_response(),
        Err(error) => error_response(error),
    }
}

async fn get_routing_policy(State(shared): State<Arc<Shared>>) -> Response {
    let Some(store) = &shared.backend.routing_policy else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            "routing policy storage is not configured",
        )
            .into_response();
    };
    match store.get_routing_policy().await {
        Ok(response) => Json(response).into_response(),
        Err(error) => policy_error_response(error),
    }
}

async fn put_routing_policy(
    State(shared): State<Arc<Shared>>,
    request: Result<Json<PutRoutingPolicyRequest>, JsonRejection>,
) -> Response {
    let Some(store) = &shared.backend.routing_policy else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            "routing policy storage is not configured",
        )
            .into_response();
    };
    let Json(request) = match request {
        Ok(request) => request,
        Err(rejection @ (JsonRejection::JsonDataError(_) | JsonRejection::JsonSyntaxError(_))) => {
            return (StatusCode::BAD_REQUEST, rejection.body_text()).into_response();
        }
        Err(rejection) => return rejection.into_response(),
    };
    match store.put_routing_policy(request).await {
        Ok(response) => Json(response).into_response(),
        Err(error) => policy_error_response(error),
    }
}

fn policy_error_response(error: RoutingPolicyStoreError) -> Response {
    match error {
        RoutingPolicyStoreError::Invalid(err) => {
            tracing::warn!(%err, "routing policy rejected");
            (StatusCode::BAD_REQUEST, err.to_string()).into_response()
        }
        RoutingPolicyStoreError::Conflict(conflict) => {
            tracing::debug!(
                expected = conflict.expected_version.as_u64(),
                current = conflict.current_version.as_u64(),
                "routing policy CAS conflict"
            );
            (StatusCode::CONFLICT, Json(conflict)).into_response()
        }
        RoutingPolicyStoreError::Unavailable(err) => {
            tracing::warn!(?err, "routing policy store is unavailable");
            (
                StatusCode::SERVICE_UNAVAILABLE,
                "routing policy store is unavailable",
            )
                .into_response()
        }
    }
}

/// Until both directories have answered once, lists what `GET /pools` and
/// `GET /routers` would serve, which also starts the MCS watches. After that
/// it answers OK without calling the backend: a backend that fails later
/// shows that in the answers to requests (503, or `complete: false`). With a
/// store every replica shares, such as DynamoDB, readiness that followed the
/// store would take every replica out of the Service at once during an
/// outage, and PoolRelays could not register until all were ready again. The
/// DynamoDB store checks at startup that it can read and write its table.
async fn healthz(State(shared): State<Arc<Shared>>) -> StatusCode {
    if shared.answered.load(Ordering::Acquire) {
        return StatusCode::OK;
    }
    let backend = &shared.backend;
    let (pools, routers) = tokio::join!(backend.pools.list(), backend.routers.list());
    match pools.and(routers) {
        Ok(_) => {
            shared.answered.store(true, Ordering::Release);
            StatusCode::OK
        }
        Err(error) => {
            tracing::warn!(?error, "discovery backend is unreachable");
            StatusCode::SERVICE_UNAVAILABLE
        }
    }
}

/// Maps a backend error to a status. An outage's cause is logged, not
/// returned; a rejected registration says why.
fn error_response(error: DiscoveryError) -> Response {
    let status = match &error {
        DiscoveryError::Unavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        DiscoveryError::Rejected(_) => StatusCode::UNPROCESSABLE_ENTITY,
    };
    tracing::warn!(?error, %status, "discovery request failed");
    (status, error.to_string()).into_response()
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use crate::pool_discovery::{Directory, RouterReplica, RouterReplicaId, Snapshot, WatchStream};
    use async_trait::async_trait;
    use dynamo_global_common::Lease;
    use dynamo_global_discovery_client::GlobalDiscoveryClient;
    use serde_json::{Value, json};
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpStream;
    use url::Url;

    use super::*;
    use crate::backends::memory::{MemoryPoolStore, StaticReplicaDirectory};

    /// The body `dynamo-global-discovery-client` sends.
    fn registration() -> Value {
        json!({
            "key": {"cluster_id": "aws-west", "namespace": "dynamo", "dgd_name": "mocker-west-1"},
            "location": {
                "region": "us-west-2",
                "availability_zone": null,
                "datacenter": null
            },
            "model": "Qwen/Qwen3-0.6B",
            "capabilities": ["aggregated"],
            "frontends": ["http://10.43.1.2:8000/"],
            "capacity": [{"sku": "H100", "workers": 8}]
        })
    }

    fn router_replica() -> RouterReplica {
        RouterReplica {
            replica: RouterReplicaId("aws-ohio/global-router-0".to_owned()),
            url: Url::parse("http://10.42.0.5:50051").unwrap(),
        }
    }

    fn registrations_backend() -> PoolDiscoveryBackend {
        let pools = Arc::new(MemoryPoolStore::new(Lease::new(5, 15).unwrap()));
        PoolDiscoveryBackend {
            pools: pools.clone(),
            routers: Arc::new(StaticReplicaDirectory::new(vec![router_replica()])),
            registrar: Some(pools),
            router_registrar: None,
            routing_policy: Some(Arc::new(
                crate::backends::routing_policy::MemoryRoutingPolicyStore::new(),
            )),
        }
    }

    /// Serves `backend` on a free local port and returns its base URL.
    async fn start(backend: PoolDiscoveryBackend) -> (String, CancellationToken) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let shutdown = CancellationToken::new();
        tokio::spawn(serve(listener, backend, None, shutdown.clone()));
        (base, shutdown)
    }

    async fn get_json(base: &str, path: &str) -> (reqwest::StatusCode, Value) {
        let response = reqwest::get(format!("{base}{path}")).await.unwrap();
        let status = response.status();
        let body = response.bytes().await.unwrap();
        (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
    }

    async fn post_pool(base: &str, body: &Value) -> (reqwest::StatusCode, Value) {
        let response = reqwest::Client::new()
            .post(format!("{base}/pools"))
            .header("content-type", "application/json")
            .body(body.to_string())
            .send()
            .await
            .unwrap();
        let status = response.status();
        let body = response.bytes().await.unwrap();
        (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
    }

    #[tokio::test]
    async fn register_then_list_pools() {
        let (base, shutdown) = start(registrations_backend()).await;
        let (status, lease) = post_pool(&base, &registration()).await;
        assert_eq!(status, reqwest::StatusCode::OK);
        assert_eq!(
            lease,
            json!({"heartbeat_interval_s": 5, "lease_duration_s": 15})
        );

        let (status, pools) = get_json(&base, "/pools").await;
        assert_eq!(status, reqwest::StatusCode::OK);
        assert_eq!(
            pools,
            json!({
                "pools": [{
                    "key": {"cluster_id": "aws-west", "namespace": "dynamo", "dgd_name": "mocker-west-1"},
                    "location": {
                        "region": "us-west-2",
                        "availability_zone": null,
                        "datacenter": null
                    },
                    "model": "Qwen/Qwen3-0.6B",
                    "capabilities": ["aggregated"],
                    "frontends": ["http://10.43.1.2:8000/"],
                    "capacity": [{"sku": "H100", "workers": 8}],
                    "relay_identities": []
                }],
                "complete": false
            })
        );
        shutdown.cancel();
    }

    /// The real client against the real routes, so that the two cannot
    /// drift apart while both test suites pass.
    #[tokio::test]
    async fn the_discovery_client_registers_and_lists_routers() {
        let (base, shutdown) = start(registrations_backend()).await;
        let client =
            GlobalDiscoveryClient::new(Url::parse(&base).unwrap(), Duration::from_secs(5)).unwrap();
        let pool: PoolRegistration = serde_json::from_value(registration()).unwrap();
        let lease = client.register_pool(&pool).await.unwrap();
        assert_eq!(lease, Lease::new(5, 15).unwrap());
        assert_eq!(client.routers().await.unwrap(), vec![router_replica()]);
        let (_, pools) = get_json(&base, "/pools").await;
        assert_eq!(pools["pools"][0]["key"], registration()["key"]);
        shutdown.cancel();
    }

    #[tokio::test]
    async fn routers_use_the_client_shape() {
        let (base, shutdown) = start(registrations_backend()).await;
        let (status, routers) = get_json(&base, "/routers").await;
        assert_eq!(status, reqwest::StatusCode::OK);
        assert_eq!(
            routers,
            json!({"routers": [{"replica": "aws-ohio/global-router-0", "url": "http://10.42.0.5:50051/"}], "complete": true})
        );
        shutdown.cancel();
    }

    #[tokio::test]
    async fn invalid_key_is_rejected() {
        let (base, shutdown) = start(registrations_backend()).await;
        let mut body = registration();
        body["key"]["cluster_id"] = json!(" ");
        let (status, _) = post_pool(&base, &body).await;
        assert_eq!(status, reqwest::StatusCode::UNPROCESSABLE_ENTITY);
        let (_, pools) = get_json(&base, "/pools").await;
        assert_eq!(pools["pools"], json!([]));
        shutdown.cancel();
    }

    #[tokio::test]
    async fn routers_cannot_register_and_the_answer_says_why() {
        let (base, shutdown) = start(registrations_backend()).await;
        let registration =
            json!({"replica": "aws-west/global-router-0", "url": "http://10.43.0.5:50051"});
        for body in [String::new(), registration.to_string()] {
            let response = reqwest::Client::new()
                .post(format!("{base}/routers"))
                .body(body.clone())
                .send()
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                reqwest::StatusCode::NOT_IMPLEMENTED,
                "{body}"
            );
            let reason = response.text().await.unwrap();
            // The reason names no flags: the binary's flags are not this layer's.
            assert!(
                reason.starts_with("router registration is disabled")
                    && reason.contains("EndpointSlices")
                    && !reason.contains("--"),
                "{reason}"
            );
        }
        shutdown.cancel();
    }

    #[tokio::test]
    async fn backend_without_registrar_refuses_registrations() {
        let mut backend = registrations_backend();
        backend.registrar = None;
        let (base, shutdown) = start(backend).await;
        let (status, _) = post_pool(&base, &registration()).await;
        assert_eq!(status, reqwest::StatusCode::NOT_IMPLEMENTED);
        // Whatever the body is.
        let (status, _) = post_pool(&base, &json!({})).await;
        assert_eq!(status, reqwest::StatusCode::NOT_IMPLEMENTED);
        let response = reqwest::Client::new()
            .post(format!("{base}/pools"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::NOT_IMPLEMENTED);
        shutdown.cancel();
    }

    #[tokio::test]
    async fn a_registration_must_be_json() {
        let (base, shutdown) = start(registrations_backend()).await;
        let response = reqwest::Client::new()
            .post(format!("{base}/pools"))
            .body(registration().to_string())
            .send()
            .await
            .unwrap();
        assert_eq!(
            response.status(),
            reqwest::StatusCode::UNSUPPORTED_MEDIA_TYPE
        );
        shutdown.cancel();
    }

    #[tokio::test]
    async fn a_registration_over_the_body_limit_is_refused() {
        // A registration of exactly `size` bytes: a capability fills the rest.
        let registration_of = |size: usize| {
            let mut body = registration();
            body["capabilities"] = json!([""]);
            let padding = size - body.to_string().len();
            body["capabilities"] = json!(["c".repeat(padding)]);
            body
        };
        let (base, shutdown) = start(registrations_backend()).await;
        let (status, _) = post_pool(&base, &registration_of(MAX_BODY_BYTES + 1)).await;
        assert_eq!(status, reqwest::StatusCode::PAYLOAD_TOO_LARGE);
        let (_, pools) = get_json(&base, "/pools").await;
        assert_eq!(pools["pools"], json!([]));

        let (status, _) = post_pool(&base, &registration_of(MAX_BODY_BYTES)).await;
        assert_eq!(status, reqwest::StatusCode::OK);
        shutdown.cancel();
    }

    /// A registrar that cannot keep any registration.
    struct Refuses;

    #[async_trait]
    impl PoolRegistrar for Refuses {
        async fn register(&self, _registration: PoolRegistration) -> Result<Lease, DiscoveryError> {
            Err(DiscoveryError::Rejected(
                "the pool key is too long".to_owned(),
            ))
        }
    }

    #[tokio::test]
    async fn a_rejected_registration_is_unprocessable_and_says_why() {
        let mut backend = registrations_backend();
        backend.registrar = Some(Arc::new(Refuses));
        let (base, shutdown) = start(backend).await;
        let response = reqwest::Client::new()
            .post(format!("{base}/pools"))
            .header("content-type", "application/json")
            .body(registration().to_string())
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::UNPROCESSABLE_ENTITY);
        // Sending it again cannot help, so the PoolRelay is told why.
        let reason = response.text().await.unwrap();
        assert!(reason.contains("the pool key is too long"), "{reason}");
        shutdown.cancel();
    }

    /// A directory that is down.
    struct Down;

    #[async_trait]
    impl<T: Send + 'static, K: Send + Sync + 'static> Directory<T, K> for Down {
        async fn list(&self) -> Result<Snapshot<T>, DiscoveryError> {
            Err(DiscoveryError::Unavailable(anyhow::anyhow!("down")))
        }

        async fn list_and_watch(
            &self,
            _cancel_token: Option<CancellationToken>,
        ) -> Result<WatchStream<T, K>, DiscoveryError> {
            Err(DiscoveryError::Unavailable(anyhow::anyhow!("down")))
        }
    }

    #[tokio::test]
    async fn unreachable_backend_is_unavailable() {
        let (base, shutdown) = start(PoolDiscoveryBackend {
            pools: Arc::new(Down),
            routers: Arc::new(Down),
            registrar: None,
            router_registrar: None,
            routing_policy: None,
        })
        .await;
        for path in ["/pools", "/routers", "/healthz"] {
            let response = reqwest::get(format!("{base}{path}")).await.unwrap();
            assert_eq!(
                response.status(),
                reqwest::StatusCode::SERVICE_UNAVAILABLE,
                "{path}"
            );
            // The cause stays in the log.
            assert!(!response.text().await.unwrap().contains("down"), "{path}");
        }
        shutdown.cancel();
    }

    /// A directory that answers once, then is down.
    struct DownAfterFirst(AtomicBool);

    #[async_trait]
    impl<T: Send + 'static, K: Send + Sync + 'static> Directory<T, K> for DownAfterFirst {
        async fn list(&self) -> Result<Snapshot<T>, DiscoveryError> {
            if self.0.swap(true, Ordering::SeqCst) {
                return Err(DiscoveryError::Unavailable(anyhow::anyhow!("down")));
            }
            Ok(Snapshot {
                items: Vec::new(),
                completeness: Completeness::Exact,
            })
        }

        async fn list_and_watch(
            &self,
            _cancel_token: Option<CancellationToken>,
        ) -> Result<WatchStream<T, K>, DiscoveryError> {
            Err(DiscoveryError::Unavailable(anyhow::anyhow!("down")))
        }
    }

    /// Once the backend has answered, an outage of a store that every
    /// replica shares shows in the answers to requests, and the replica stays
    /// in the Service.
    #[tokio::test]
    async fn once_ready_an_outage_shows_in_requests_not_in_readiness() {
        let mut backend = registrations_backend();
        backend.pools = Arc::new(DownAfterFirst(AtomicBool::new(false)));
        let (base, shutdown) = start(backend).await;
        let healthz = format!("{base}/healthz");
        let response = reqwest::get(&healthz).await.unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK);

        // The store is down from now on.
        let (status, _) = get_json(&base, "/pools").await;
        assert_eq!(status, reqwest::StatusCode::SERVICE_UNAVAILABLE);
        let response = reqwest::get(&healthz).await.unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        shutdown.cancel();
    }

    #[tokio::test]
    async fn stops_when_shut_down() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let shutdown = CancellationToken::new();
        let server = tokio::spawn(serve(
            listener,
            registrations_backend(),
            None,
            shutdown.clone(),
        ));

        tokio::time::timeout(Duration::from_secs(10), async {
            let mut stream = TcpStream::connect(address).await.unwrap();
            stream
                .write_all(format!("GET /healthz HTTP/1.1\r\nHost: {address}\r\n\r\n").as_bytes())
                .await
                .unwrap();
            let mut stream = BufReader::new(stream);
            let mut status = String::new();
            stream.read_line(&mut status).await.unwrap();
            assert_eq!(status, "HTTP/1.1 200 OK\r\n");

            shutdown.cancel();
            server.await.unwrap().unwrap();

            // Check the original connection, since the listening port can be reused.
            tokio::io::copy(&mut stream, &mut tokio::io::sink())
                .await
                .unwrap();
        })
        .await
        .expect("discovery service did not respond and shut down in time");
    }

    fn policy_payload(expected_version: u64, dgd_name: &str) -> Value {
        json!({
            "expected_version": expected_version,
            "updated_by": "test-suite",
            "document": {
                "policy": {
                    "rules": [],
                    "fallback_virtual_pool": "fast-interactive",
                    "default_cost_function": {
                        "load_weight": 0.4,
                        "kv_utilization_weight": 0.25,
                        "prefill_queue_weight": 0.15,
                        "region_rtt_weight": 0.2,
                        "session_affinity_bonus": 0.15,
                        "headroom_factor": 2.0,
                        "spillover_threshold": 0.9
                    }
                },
                "virtual_pool_bindings": [{
                    "virtual_pool_id": "fast-interactive",
                    "physical_pool": {
                        "cluster_id": "us-east",
                        "namespace": "dynamo",
                        "dgd_name": dgd_name
                    },
                    "phase": "active",
                    "weight": 1.0,
                    "preserve_sticky_sessions": true
                }]
            }
        })
    }

    async fn put_policy(base: &str, body: &Value) -> (reqwest::StatusCode, Value) {
        let response = reqwest::Client::new()
            .put(format!("{base}/routing-policy"))
            .header("content-type", "application/json")
            .body(body.to_string())
            .send()
            .await
            .unwrap();
        let status = response.status();
        let body = response.bytes().await.unwrap();
        (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
    }

    #[tokio::test]
    async fn routing_policy_get_put_cas_and_validation() {
        let (base, shutdown) = start(registrations_backend()).await;

        // Empty initial state: version 0, no document.
        let (status, empty) = get_json(&base, "/routing-policy").await;
        assert_eq!(status, reqwest::StatusCode::OK);
        assert_eq!(empty["version"], json!(0));
        assert!(empty["document"].is_null());

        // Valid PUT from version 0 -> 1.
        let (status, v1) = put_policy(&base, &policy_payload(0, "dgd-v1")).await;
        assert_eq!(status, reqwest::StatusCode::OK);
        assert_eq!(v1["version"], json!(1));
        assert_eq!(v1["updated_by"], json!("test-suite"));
        assert!(!v1["digest"].as_str().unwrap().is_empty());

        // GET returns version 1.
        let (status, fetched) = get_json(&base, "/routing-policy").await;
        assert_eq!(status, reqwest::StatusCode::OK);
        assert_eq!(fetched, v1);

        // Stale CAS at version 0 returns 409 Conflict with PolicyCasConflict JSON.
        let (status, conflict) = put_policy(&base, &policy_payload(0, "dgd-v2")).await;
        assert_eq!(status, reqwest::StatusCode::CONFLICT);
        assert_eq!(
            conflict,
            json!({"expected_version": 0, "current_version": 1})
        );

        // Invalid document (unbound virtual pool / bad weights) returns 400 Bad Request.
        let mut invalid = policy_payload(1, "dgd-v2");
        invalid["document"]["virtual_pool_bindings"][0]["weight"] = json!(0.5);
        let (status, _) = put_policy(&base, &invalid).await;
        assert_eq!(status, reqwest::StatusCode::BAD_REQUEST);

        // Valid PUT from version 1 -> 2.
        let (status, v2) = put_policy(&base, &policy_payload(1, "dgd-v2")).await;
        assert_eq!(status, reqwest::StatusCode::OK);
        assert_eq!(v2["version"], json!(2));
        assert_ne!(v2["digest"], v1["digest"]);

        shutdown.cancel();
    }

    #[tokio::test]
    async fn routing_policy_returns_501_when_unconfigured() {
        let mut backend = registrations_backend();
        backend.routing_policy = None;
        let (base, shutdown) = start(backend).await;

        let (status, _) = get_json(&base, "/routing-policy").await;
        assert_eq!(status, reqwest::StatusCode::NOT_IMPLEMENTED);

        let (status, _) = put_policy(&base, &policy_payload(0, "dgd-v1")).await;
        assert_eq!(status, reqwest::StatusCode::NOT_IMPLEMENTED);

        shutdown.cancel();
    }

    #[tokio::test]
    async fn discovery_client_round_trips_routing_policy_and_cas_conflict() {
        use dynamo_global_common::{PolicyVersion, PutRoutingPolicyRequest};
        use dynamo_global_discovery_client::{DiscoveryClientError, RoutingPolicyCache};

        let (base, shutdown) = start(registrations_backend()).await;
        let client =
            GlobalDiscoveryClient::new(Url::parse(&base).unwrap(), Duration::from_secs(5)).unwrap();

        let empty = client.routing_policy().await.unwrap();
        assert_eq!(empty.version, PolicyVersion::INITIAL);
        assert!(empty.document.is_none());

        let req1: PutRoutingPolicyRequest =
            serde_json::from_value(policy_payload(0, "dgd-v1")).unwrap();
        let committed = client.put_routing_policy(&req1).await.unwrap();
        assert_eq!(committed.version, PolicyVersion(1));

        let err = client.put_routing_policy(&req1).await.unwrap_err();
        match err {
            DiscoveryClientError::PolicyConflict { conflict, .. } => {
                assert_eq!(conflict.expected_version, PolicyVersion(0));
                assert_eq!(conflict.current_version, PolicyVersion(1));
            }
            other => panic!("expected PolicyConflict, got {other}"),
        }

        let cache = RoutingPolicyCache::spawn(
            client.clone(),
            Duration::from_secs(30),
            shutdown.child_token(),
        );
        let loaded = cache.refresh_now().await.unwrap();
        assert_eq!(loaded, committed);

        shutdown.cancel();
    }
}
