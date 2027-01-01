// SPDX-FileCopyrightText: Copyright (c) 2025-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
#[cfg(feature = "metrics")]
use prometheus::Encoder;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use dynamo_kv_hashing::LocalBlockHash;
use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
#[cfg(feature = "metrics")]
use dynamo_kv_indexer::KvIndexerMetrics;
use dynamo_kv_indexer::{LowerTierQueryOptions, TieredMatchDetails, max_reusable_blocks};
use dynamo_router_protocol::identity::RoutingPartitionId;
use dynamo_router_protocol::worker::WorkerId;
use dynamo_scheduler::default_routing_group;
use dynamo_scheduler::{MooncakeOverlapSummary, build_mooncake_overlap_summaries};

use super::backend::Indexer;
use super::registry::{IndexRegistry, ListenerControlError, WorkerRegistry};

/// We need to fit one million tokens as JSON text, this should do it.
const QUERY_REQUEST_BODY_LIMIT_BYTES: usize = 8 * 1024 * 1024;

/// Gates the listener-control test endpoints; unset in production, set by the
/// e2e harness. Accepts `1`/`true`/`yes`/`on`.
const DYN_KV_INDEXER_TEST_ENDPOINTS: &str = "DYN_KV_INDEXER_TEST_ENDPOINTS";

fn test_endpoints_enabled() -> bool {
    dynamo_truthy::env_is_truthy(DYN_KV_INDEXER_TEST_ENDPOINTS)
}

use super::logging::{AccessLogModel, AccessLogSink};

pub struct AppState {
    pub registry: Arc<WorkerRegistry>,
    pub access_log_sink: Option<Arc<AccessLogSink>>,
    #[cfg(feature = "metrics")]
    pub prom_registry: prometheus::Registry,
}

impl AppState {
    pub fn new(indexer_threads: usize) -> anyhow::Result<Self> {
        Self::new_with_cancel_token(indexer_threads, CancellationToken::new())
    }

    pub(super) fn new_with_cancel_token(
        indexer_threads: usize,
        root_cancel_token: CancellationToken,
    ) -> anyhow::Result<Self> {
        #[cfg(feature = "metrics")]
        {
            let prom_registry = prometheus::Registry::new();
            super::metrics::register(&prom_registry)?;
            let indexer_metrics = KvIndexerMetrics::new_registered(&prom_registry)?;
            Ok(Self {
                registry: Arc::new(WorkerRegistry::new_with_indexer_metrics_and_cancel_token(
                    indexer_threads,
                    indexer_metrics,
                    root_cancel_token,
                )),
                access_log_sink: None,
                prom_registry,
            })
        }

        #[cfg(not(feature = "metrics"))]
        Ok(Self {
            registry: Arc::new(WorkerRegistry::new_with_cancel_token(
                indexer_threads,
                root_cancel_token,
            )),
            access_log_sink: None,
        })
    }
}

#[derive(Deserialize)]
struct RegisterRequest {
    instance_id: WorkerId,
    endpoint: String,
    model_name: String,
    #[serde(default = "default_routing_group")]
    routing_group: String,
    #[serde(default = "default_routing_group", rename = "tenant_id")]
    _tenant_id: String,
    block_size: u32,
    dp_rank: Option<u32>,
    hash_lookahead_tokens: Option<u32>,
    replay_endpoint: Option<String>,
    /// The source derives multimodal pad values from engine identities (SGLang
    /// after sgl-project/sglang#43043): exclude every event token at or above
    /// `MM_PAD_SHIFT_VALUE`. Otherwise only values that do not fit in `u32`
    /// are excluded.
    #[serde(default)]
    engine_owned_mm_identity: bool,
    #[serde(default)]
    mm_request_cache_scope: bool,
    /// The source sends one remove per block however many times it stored the block
    /// (SGLang), so repeated stores are not counted. Otherwise each store needs its own
    /// remove before the block leaves the index (vLLM).
    #[serde(default)]
    idempotent_stores: bool,
    /// Optional per-tenant salt (Mooncake RFC #1403 `additionalsalt`).
    /// Currently accepted but not yet mixed into hashes — engines apply
    /// their own salt internally. Plumbed for forward compatibility.
    #[serde(default, alias = "additionalsalt", rename = "additional_salt")]
    _additional_salt: Option<String>,
}

#[derive(Deserialize)]
struct UnregisterRequest {
    instance_id: WorkerId,
    model_name: String,
    routing_group: Option<String>,
    #[serde(default, rename = "tenant_id")]
    _tenant_id: Option<String>,
    dp_rank: Option<u32>,
}

#[derive(Deserialize)]
struct QueryRequest {
    token_ids: Vec<u32>,
    model_name: String,
    #[serde(default = "default_routing_group")]
    routing_group: String,
    #[serde(default = "default_routing_group", rename = "tenant_id")]
    _tenant_id: String,
    lora_name: Option<String>,
    /// Optional per-request cache salt (Mooncake RFC #1403), mixed into `/query` hashes.
    cache_salt: Option<String>,
}

#[derive(Deserialize)]
struct QueryByHashRequest {
    block_hashes: Vec<i64>,
    model_name: String,
    #[serde(default = "default_routing_group")]
    routing_group: String,
    #[serde(default = "default_routing_group", rename = "tenant_id")]
    _tenant_id: String,
    /// Invalid for `/query_by_hash`. Callers must precompute `block_hashes` with the intended
    /// cache salt and omit this field; a non-null value is rejected.
    cache_salt: Option<String>,
}

/// Response shape for `/query` and `/query_by_hash`.
///
/// The flat `scores`/`frequencies` fields are kept for backward compatibility
/// with existing callers. New callers should consume the `instances` map,
/// which mirrors the per-instance, per-tier breakdown proposed in Mooncake
/// RFC #1403 (kvcache-ai/Mooncake#1403):
/// `{instance_id: {longest_matched, gpu, dp: {rank: count}, cpu, disk}}`.
#[derive(Serialize)]
struct ScoreResponse {
    scores: HashMap<String, HashMap<String, u32>>,
    frequencies: Vec<usize>,
    /// Per-instance tier breakdown (Mooncake RFC #1403 alignment).
    instances: HashMap<String, MooncakeOverlapSummary>,
}

async fn register(
    State(state): State<Arc<AppState>>,
    Json(req): Json<RegisterRequest>,
) -> Response {
    let model = req.model_name.clone();
    if let Err(error) =
        super::validate_listener_endpoints(&req.endpoint, req.replay_endpoint.as_deref())
    {
        let mut resp = (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": error.to_string()})),
        )
            .into_response();
        resp.extensions_mut().insert(AccessLogModel(model));
        return resp;
    }

    let resp = match state
        .registry
        .register_with_hash_lookahead(
            req.instance_id,
            req.endpoint,
            req.dp_rank.unwrap_or(0),
            req.model_name,
            req.routing_group,
            req.block_size,
            req.replay_endpoint,
            req.engine_owned_mm_identity,
            req.mm_request_cache_scope,
            req.idempotent_stores,
            req.hash_lookahead_tokens,
        )
        .await
    {
        Ok(()) => (
            StatusCode::CREATED,
            Json(serde_json::json!({"status": "ok"})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::CONFLICT,
            Json(serde_json::json!({"error": e.to_string()})),
        )
            .into_response(),
    };
    let mut resp = resp;
    resp.extensions_mut().insert(AccessLogModel(model));
    resp
}

async fn unregister(
    State(state): State<Arc<AppState>>,
    Json(req): Json<UnregisterRequest>,
) -> Response {
    let model = req.model_name.clone();
    let result = match req.routing_group {
        Some(routing_group) => match req.dp_rank {
            Some(dp_rank) => {
                state
                    .registry
                    .deregister_dp_rank(req.instance_id, dp_rank, &req.model_name, &routing_group)
                    .await
            }
            None => {
                state
                    .registry
                    .deregister(req.instance_id, &req.model_name, &routing_group)
                    .await
            }
        },
        None => {
            state
                .registry
                .deregister_all_routing_groups(req.instance_id, &req.model_name)
                .await
        }
    };
    let mut resp = match result {
        Ok(()) => (StatusCode::OK, Json(serde_json::json!({"status": "ok"}))).into_response(),
        Err(e) => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": e.to_string()})),
        )
            .into_response(),
    };
    resp.extensions_mut().insert(AccessLogModel(model));
    resp
}

/// Optional query parameters for `GET /workers`.
///
/// Both fields are independent filters; omitting one skips that dimension.
/// Example: `GET /workers?model_name=llama3&routing_group=acme`
#[derive(Deserialize)]
struct WorkersQuery {
    model_name: Option<String>,
    routing_group: Option<String>,
    #[serde(default, rename = "tenant_id")]
    _tenant_id: Option<String>,
}

async fn list_workers(
    State(state): State<Arc<AppState>>,
    Query(params): Query<WorkersQuery>,
) -> impl IntoResponse {
    Json(state.registry.list_filtered(
        params.model_name.as_deref(),
        params.routing_group.as_deref(),
    ))
}

/// Build the [`ScoreResponse`] in both the flat (legacy) and per-instance
/// (Mooncake RFC #1403) shapes from a tiered match result.
///
/// All token counts are scaled from blocks → tokens via `block_size`.
fn build_score_response(tiered: &TieredMatchDetails, block_size: u32) -> ScoreResponse {
    // Flat fields (unchanged) come from the device-tier overlap.
    let device = &tiered.device.overlap_scores;

    let mut scores: HashMap<String, HashMap<String, u32>> = HashMap::new();
    for (k, v) in &device.scores {
        scores
            .entry(k.worker_id.to_string())
            .or_default()
            .insert(k.dp_rank.to_string(), v * block_size);
    }

    let instances = build_mooncake_overlap_summaries(tiered, block_size, [])
        .into_iter()
        .map(|(worker_id, summary)| (worker_id.to_string(), summary))
        .collect();

    ScoreResponse {
        scores,
        frequencies: tiered.device.overlap_scores.frequencies.clone(),
        instances,
    }
}

/// Run a tiered query and serialize the result, returning the appropriate
/// HTTP status. Shared between `/query` and `/query_by_hash`.
///
/// `max_reusable_blocks` is the most blocks the engine can reuse for the
/// prompt, for a caller that knows the prompt's length. It caps hybrid
/// workers only.
async fn run_tiered_query(
    indexer: &Indexer,
    block_hashes: Vec<LocalBlockHash>,
    block_size: u32,
    max_reusable_blocks: Option<usize>,
) -> (StatusCode, Json<serde_json::Value>) {
    match indexer
        .find_tiered_matches_with_limit(
            block_hashes,
            LowerTierQueryOptions::default(),
            max_reusable_blocks,
        )
        .await
    {
        Ok(tiered) => (
            StatusCode::OK,
            Json(serde_json::json!(build_score_response(&tiered, block_size))),
        ),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": e.to_string()})),
        ),
    }
}

async fn query(State(state): State<Arc<AppState>>, Json(req): Json<QueryRequest>) -> Response {
    let model = req.model_name.clone();
    let key = RoutingPartitionId::new(req.model_name, req.routing_group);
    let Some(ie) = state.registry.get_indexer(&key) else {
        let mut resp = (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({
                "error": format!(
                    "no indexer for model={} routing_group={}",
                    key.model_name, key.routing_group
                )
            })),
        )
            .into_response();
        resp.extensions_mut().insert(AccessLogModel(model));
        return resp;
    };
    let block_size = ie.block_size;
    let hash_lookahead_tokens = ie.hash_lookahead_tokens.unwrap_or(0);
    let indexer = ie.indexer.clone();
    drop(ie);
    let block_hashes = compute_block_hash_for_seq(
        &req.token_ids,
        block_size,
        BlockHashOptions {
            lora_name: req.lora_name.as_deref(),
            cache_namespace: req.cache_salt.as_deref(),
            lookahead_tokens: Some(hash_lookahead_tokens),
            ..Default::default()
        },
    );
    // The engine computes the prompt's final token, so it reuses no block
    // that holds it.
    let reusable_limit = max_reusable_blocks(req.token_ids.len(), block_size);
    let (status, json) =
        run_tiered_query(&indexer, block_hashes, block_size, Some(reusable_limit)).await;
    let mut resp = (status, json).into_response();
    resp.extensions_mut().insert(AccessLogModel(model));
    resp
}

async fn query_by_hash(
    State(state): State<Arc<AppState>>,
    Json(req): Json<QueryByHashRequest>,
) -> Response {
    let model = req.model_name.clone();
    if req.cache_salt.is_some() {
        let mut resp = (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": "cache_salt is not accepted by /query_by_hash; block_hashes must already include the intended cache salt"
            })),
        )
            .into_response();
        resp.extensions_mut().insert(AccessLogModel(model));
        return resp;
    }

    let key = RoutingPartitionId::new(req.model_name, req.routing_group);
    let Some(ie) = state.registry.get_indexer(&key) else {
        let mut resp = (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({
                "error": format!(
                    "no indexer for model={} routing_group={}",
                    key.model_name, key.routing_group
                )
            })),
        )
            .into_response();
        resp.extensions_mut().insert(AccessLogModel(model));
        return resp;
    };
    let block_size = ie.block_size;
    let indexer = ie.indexer.clone();
    drop(ie);

    let block_hashes: Vec<LocalBlockHash> = req
        .block_hashes
        .iter()
        .map(|h| LocalBlockHash(*h as u64))
        .collect();
    // Block hashes do not give the prompt's length, so there is no limit.
    let (status, json) = run_tiered_query(&indexer, block_hashes, block_size, None).await;
    let mut resp = (status, json).into_response();
    resp.extensions_mut().insert(AccessLogModel(model));
    resp
}

#[derive(Deserialize)]
struct ListenerControlRequest {
    instance_id: WorkerId,
    dp_rank: Option<u32>,
}

async fn test_pause_listener(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ListenerControlRequest>,
) -> impl IntoResponse {
    match state
        .registry
        .pause_listener(req.instance_id, req.dp_rank.unwrap_or(0))
    {
        Ok(()) => (StatusCode::OK, Json(serde_json::json!({"status": "ok"}))),
        Err(error) => listener_control_error_response(error),
    }
}

async fn test_resume_listener(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ListenerControlRequest>,
) -> impl IntoResponse {
    match state
        .registry
        .resume_listener(req.instance_id, req.dp_rank.unwrap_or(0))
        .await
    {
        Ok(()) => (StatusCode::OK, Json(serde_json::json!({"status": "ok"}))),
        Err(error) => listener_control_error_response(error),
    }
}

fn listener_control_error_response(
    error: ListenerControlError,
) -> (StatusCode, Json<serde_json::Value>) {
    let status = match &error {
        ListenerControlError::WorkerNotFound { .. }
        | ListenerControlError::ListenerNotFound { .. } => StatusCode::NOT_FOUND,
        ListenerControlError::InvalidPauseState { .. }
        | ListenerControlError::InvalidResumeState { .. } => StatusCode::CONFLICT,
    };
    (
        status,
        Json(serde_json::json!({"error": error.to_string()})),
    )
}

#[derive(Deserialize)]
struct PeerRequest {
    url: String,
}

async fn register_peer(
    State(state): State<Arc<AppState>>,
    Json(req): Json<PeerRequest>,
) -> impl IntoResponse {
    state.registry.register_peer(req.url);
    (
        StatusCode::CREATED,
        Json(serde_json::json!({"status": "ok"})),
    )
}

async fn deregister_peer(
    State(state): State<Arc<AppState>>,
    Json(req): Json<PeerRequest>,
) -> impl IntoResponse {
    if state.registry.deregister_peer(&req.url) {
        (StatusCode::OK, Json(serde_json::json!({"status": "ok"})))
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": "peer not found"})),
        )
    }
}

async fn list_peers(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.registry.list_peers())
}

async fn dump_events(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match state.registry.dump_with_normalization().await {
        Ok(dump) => (StatusCode::OK, Json(dump)),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": error.to_string()})),
        ),
    }
}

#[derive(Serialize)]
#[serde(untagged)]
pub(crate) enum PartitionDump {
    Events {
        block_size: u32,
        hash_lookahead_tokens: u32,
        events: Vec<dynamo_kv_events::event::RouterEvent>,
    },
    Error {
        error: String,
    },
}

pub(crate) async fn capture_partition(
    indexer: &Indexer,
    block_size: u32,
    hash_lookahead_tokens: u32,
) -> PartitionDump {
    match indexer.dump_events().await {
        Ok(events) => PartitionDump::Events {
            block_size,
            hash_lookahead_tokens,
            events,
        },
        Err(error) => PartitionDump::Error {
            error: error.to_string(),
        },
    }
}

pub(crate) async fn dump_registry(registry: &IndexRegistry) -> serde_json::Value {
    let mut handles = Vec::new();
    for (key, indexer, block_size, lookahead) in registry.all_indexers_with_geometry() {
        handles.push(tokio::spawn(async move {
            (
                key,
                capture_partition(&indexer, block_size, lookahead).await,
            )
        }));
    }
    let mut result = HashMap::new();
    for handle in handles {
        match handle.await {
            Ok((key, partition)) => {
                result.insert(
                    format!("{}:{}", key.model_name, key.routing_group),
                    partition,
                );
            }
            Err(error) => tracing::warn!("dump task join error: {error}"),
        }
    }
    serde_json::json!(result)
}

async fn handle_health() -> StatusCode {
    StatusCode::OK
}

async fn reopen_logs(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    if let Some(ref sink) = state.access_log_sink {
        match sink.reopen() {
            Ok(()) => (StatusCode::OK, Json(serde_json::json!({"status": "ok"}))),
            Err(e) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": e.to_string()})),
            ),
        }
    } else {
        (StatusCode::OK, Json(serde_json::json!({"status": "ok"})))
    }
}

#[cfg(feature = "metrics")]
async fn handle_metrics(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    state.registry.refresh_metrics();
    let encoder = prometheus::TextEncoder::new();
    let mut buf = Vec::new();
    encoder
        .encode(&state.prom_registry.gather(), &mut buf)
        .unwrap();
    (
        StatusCode::OK,
        [(
            axum::http::header::CONTENT_TYPE,
            prometheus::TEXT_FORMAT.to_string(),
        )],
        buf,
    )
}

pub fn create_router(state: Arc<AppState>) -> Router {
    build_router(state, test_endpoints_enabled())
}

/// Mounts the listener-control test endpoints only when `test_endpoints` is
/// true; the explicit parameter lets tests exercise both states.
fn build_router(state: Arc<AppState>, test_endpoints: bool) -> Router {
    let access_log_sink = state.access_log_sink.clone();

    let router = Router::new()
        .route("/register", post(register))
        .route("/unregister", post(unregister))
        .route("/workers", get(list_workers))
        .route(
            "/query",
            post(query).layer(DefaultBodyLimit::max(QUERY_REQUEST_BODY_LIMIT_BYTES)),
        )
        .route(
            "/query_by_hash",
            post(query_by_hash).layer(DefaultBodyLimit::max(QUERY_REQUEST_BODY_LIMIT_BYTES)),
        )
        .route("/dump", get(dump_events))
        .route("/register_peer", post(register_peer))
        .route("/deregister_peer", post(deregister_peer))
        .route("/peers", get(list_peers))
        .route("/health", get(handle_health))
        .route("/reopen_logs", post(reopen_logs));

    let mut router = router;
    if test_endpoints {
        tracing::warn!(
            "Mounting listener-control test endpoints (/test/pause_listener, \
             /test/resume_listener). These manipulate worker listener state and must never be \
             enabled in production."
        );
        router = router
            .route("/test/pause_listener", post(test_pause_listener))
            .route("/test/resume_listener", post(test_resume_listener));
    }
    let router = router.with_state(state.clone());

    let router = router.layer(axum::middleware::from_fn_with_state(
        access_log_sink,
        super::logging::access_log_middleware,
    ));

    #[cfg(feature = "metrics")]
    let router = {
        let metrics_route = Router::new()
            .route("/metrics", get(handle_metrics))
            .with_state(state);
        router
            .layer(axum::middleware::from_fn(
                super::metrics::metrics_middleware,
            ))
            .merge(metrics_route)
    };

    router
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request, StatusCode, header};
    use tower::ServiceExt;

    fn oversized_query_body() -> String {
        let mut body = String::from(r#"{"token_ids":["#);
        let mut first = true;

        while body.len() <= QUERY_REQUEST_BODY_LIMIT_BYTES {
            if !first {
                body.push(',');
            }
            first = false;
            body.push('0');
        }

        body.push_str(r#"],"model_name":"model"}"#);
        body
    }

    #[tokio::test]
    async fn query_rejects_request_bodies_over_limit() {
        let app = create_router(Arc::new(AppState {
            registry: Arc::new(WorkerRegistry::new(1)),
            access_log_sink: None,
            #[cfg(feature = "metrics")]
            prom_registry: prometheus::Registry::new(),
        }));

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/query")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(oversized_query_body()))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    fn empty_indexer_router(test_endpoints: bool) -> Router {
        build_router(
            Arc::new(AppState {
                registry: Arc::new(WorkerRegistry::new(1)),
                access_log_sink: None,
                #[cfg(feature = "metrics")]
                prom_registry: prometheus::Registry::new(),
            }),
            test_endpoints,
        )
    }

    /// Malformed body so the states are distinguishable: an unmounted route
    /// 404s before parsing, a mounted handler rejects it with a non-404. (A
    /// valid body would 404 via `WorkerNotFound` either way.)
    async fn post_malformed(app: &Router, uri: &str) -> StatusCode {
        app.clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from("not json"))
                    .unwrap(),
            )
            .await
            .unwrap()
            .status()
    }

    const LISTENER_CONTROL_ROUTES: [&str; 2] = ["/test/pause_listener", "/test/resume_listener"];

    #[tokio::test]
    async fn listener_control_endpoints_are_not_mounted_by_default() {
        let app = empty_indexer_router(false);
        for uri in LISTENER_CONTROL_ROUTES {
            assert_eq!(
                post_malformed(&app, uri).await,
                StatusCode::NOT_FOUND,
                "{uri} must not be mounted unless test endpoints are explicitly enabled"
            );
        }
    }

    #[tokio::test]
    async fn listener_control_endpoints_are_mounted_when_enabled() {
        let app = empty_indexer_router(true);
        for uri in LISTENER_CONTROL_ROUTES {
            let status = post_malformed(&app, uri).await;
            assert_ne!(
                status,
                StatusCode::NOT_FOUND,
                "{uri} should be mounted and reject the malformed body, not 404"
            );
            assert!(
                status.is_client_error(),
                "{uri} should reject the malformed body with a 4xx, got {status}"
            );
        }
    }

    // ── /workers endpoint tests ───────────────────────────────────────────────

    #[tokio::test]
    async fn get_workers_returns_registered_workers_with_metadata() {
        let registry = Arc::new(WorkerRegistry::new(1));
        registry.signal_ready();

        // Worker 20: llama3 / acme, block_size=4
        registry
            .register(
                20,
                "tcp://127.0.0.1:15590".to_string(),
                0,
                "llama3".to_string(),
                "acme".to_string(),
                4,
                None,
                false,
                false,
                false,
            )
            .await
            .unwrap();

        // Worker 21: mistral / other, block_size=8
        registry
            .register(
                21,
                "tcp://127.0.0.1:15591".to_string(),
                0,
                "mistral".to_string(),
                "other".to_string(),
                8,
                None,
                false,
                false,
                false,
            )
            .await
            .unwrap();

        let app = create_router(Arc::new(AppState {
            registry,
            access_log_sink: None,
            #[cfg(feature = "metrics")]
            prom_registry: prometheus::Registry::new(),
        }));

        // Unfiltered: both workers
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/workers")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let workers: Vec<serde_json::Value> = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(workers.len(), 2);

        let mut model_names: Vec<_> = workers
            .iter()
            .filter_map(|w| w["model_name"].as_str())
            .collect();
        model_names.sort();
        assert_eq!(model_names, ["llama3", "mistral"]);

        let llama = workers
            .iter()
            .find(|w| w["model_name"] == "llama3")
            .unwrap();
        assert_eq!(llama["block_size"], 4);
        assert_eq!(llama["routing_group"], "acme");
        assert!(llama.get("tenant_id").is_none());

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/workers?tenant_id=acme")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let legacy_filtered: Vec<serde_json::Value> = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(legacy_filtered.len(), 2);

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/workers?routing_group=acme")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let filtered_by_group: Vec<serde_json::Value> = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(filtered_by_group.len(), 1);
        assert_eq!(filtered_by_group[0]["routing_group"], "acme");

        // Filtered by model_name=llama3: only one result
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/workers?model_name=llama3")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let filtered: Vec<serde_json::Value> = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0]["model_name"], "llama3");

        // Filtered by nonexistent model: empty array, not a 404
        let response = app
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/workers?model_name=nonexistent")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let empty: Vec<serde_json::Value> = serde_json::from_slice(&bytes).unwrap();
        assert!(empty.is_empty());
    }

    #[cfg(feature = "peer-recovery")]
    #[tokio::test]
    async fn recovered_partition_queries_keep_the_hash_lookahead_without_listeners() {
        use dynamo_kv_events::residency::StorageTier;
        use dynamo_kv_indexer::testing::store_event;

        let key = RoutingPartitionId::new("model", "default");
        let peer = WorkerRegistry::new(1);
        peer.get_or_create_indexer(key.clone(), 4);
        let lifecycle = peer.index().lock_lifecycle().await;
        let indexer = peer
            .index()
            .claim_with_hash_lookahead(&lifecycle, &key, 4, 3)
            .unwrap();
        drop(lifecycle);
        let tokens = (1..=13).collect::<Vec<u32>>();
        let hashes = compute_block_hash_for_seq(
            &tokens,
            4,
            BlockHashOptions {
                lookahead_tokens: Some(3),
                ..Default::default()
            },
        )
        .iter()
        .map(|hash| hash.0)
        .collect::<Vec<_>>();
        indexer
            .apply_event_routed(store_event(7, 0, 1, &[], &hashes, StorageTier::Device))
            .await
            .unwrap();
        let dump = peer.dump_with_normalization().await.unwrap();
        assert_eq!(dump["model:default"]["hash_lookahead_tokens"], 3);
        let registry = Arc::new(WorkerRegistry::new(1));
        super::super::recovery::apply_dump_json(dump, &registry)
            .await
            .unwrap();
        assert!(registry.list_filtered(None, None).is_empty());
        registry.signal_ready();
        let app = create_router(Arc::new(AppState {
            registry: registry.clone(),
            access_log_sink: None,
            #[cfg(feature = "metrics")]
            prom_registry: prometheus::Registry::new(),
        }));
        let body = serde_json::json!({"token_ids": tokens, "model_name": "model"});
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/query")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["scores"]["7"]["0"], (hashes.len() * 4) as u64);
        let lifecycle = registry.index().lock_lifecycle().await;
        assert!(
            registry
                .index()
                .claim_with_hash_lookahead(&lifecycle, &key, 4, 0)
                .is_err()
        );
    }

    #[tokio::test]
    async fn register_passes_idempotent_stores_to_the_listener() {
        let registry = Arc::new(WorkerRegistry::new(1));
        registry.signal_ready();
        let app = create_router(Arc::new(AppState {
            registry,
            access_log_sink: None,
            #[cfg(feature = "metrics")]
            prom_registry: prometheus::Registry::new(),
        }));

        let body = serde_json::json!({
            "instance_id": 30,
            "endpoint": "tcp://127.0.0.1:15593",
            "model_name": "sglang-model",
            "block_size": 4,
            "idempotent_stores": true,
        });
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/register")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CREATED);

        let response = app
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/workers")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let workers: Vec<serde_json::Value> = serde_json::from_slice(&bytes).unwrap();
        let listener = &workers[0]["listeners"]["0"];
        assert_eq!(listener["idempotent_stores"], true);
        assert_eq!(listener["engine_owned_mm_identity"], false);
    }

    #[tokio::test]
    async fn reopen_logs_returns_ok_without_writers() {
        let app = empty_indexer_router(false);
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/reopen_logs")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["status"], "ok");
    }

    #[tokio::test]
    async fn access_log_middleware_records_fields_end_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("access.log");
        let sink = Arc::new(
            super::super::logging::AccessLogSink::new(
                &log_path,
                axum::http::header::HeaderName::from_static("x-trace-id"),
                false,
            )
            .unwrap(),
        );

        let registry = Arc::new(WorkerRegistry::new(1));
        registry.signal_ready();
        registry
            .register(
                1,
                "tcp://127.0.0.1:5557".to_string(),
                0,
                "test-model".to_string(),
                "default".to_string(),
                4,
                None,
                false,
                false,
                false,
            )
            .await
            .unwrap();

        let state = Arc::new(AppState {
            registry,
            access_log_sink: Some(sink),
            #[cfg(feature = "metrics")]
            prom_registry: prometheus::Registry::new(),
        });
        let app = create_router(state);

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/query")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header("x-trace-id", "test-trace-123")
                    .body(Body::from(
                        r#"{"token_ids":[1,2,3,4],"model_name":"test-model"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);

        std::thread::sleep(std::time::Duration::from_millis(200));

        let content = std::fs::read_to_string(&log_path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 1, "expected exactly one access log entry");

        let entry: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(entry["trace_id"], "test-trace-123");
        assert_eq!(entry["method"], "POST");
        assert_eq!(entry["path"], "/query");
        assert_eq!(entry["model"], "test-model");
        assert_eq!(entry["status"], 200);
        assert!(entry["ts"].as_str().unwrap().contains("Z"));
        assert!(entry["duration_ms"].as_f64().unwrap() >= 0.0);
    }
}
