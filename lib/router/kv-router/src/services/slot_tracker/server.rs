// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;
use std::sync::Arc;

use axum::extract::rejection::JsonRejection;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use dynamo_tokens::SequenceHash;
use serde::de::{SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};

use crate::services::common::http::{json_error, json_ok, json_rejection};
use crate::services::common::replica_sync::PeerManager;
use crate::services::common::replica_sync_http;
use dynamo_router_protocol::identity::RoutingPartitionId;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_scheduler::default_routing_group;
use dynamo_slot_tracker::SequenceError;

use super::registry::{RegistryError, ServiceError, SlotTrackerRegistry};

pub struct AppState {
    pub registry: Arc<SlotTrackerRegistry>,
}

#[derive(Deserialize)]
struct RegisterRequest {
    worker_id: u64,
    model_name: String,
    #[serde(default = "default_routing_group")]
    routing_group: String,
    block_size: u32,
    dp_start: u32,
    dp_size: u32,
}

#[derive(Deserialize)]
struct UnregisterRequest {
    worker_id: u64,
    model_name: String,
    #[serde(default = "default_routing_group")]
    routing_group: String,
}

#[derive(Deserialize)]
struct AddRequest {
    model_name: String,
    #[serde(default = "default_routing_group")]
    routing_group: String,
    request_id: String,
    worker_id: u64,
    dp_rank: u32,
    #[serde(deserialize_with = "deserialize_sequence_hashes")]
    sequence_hashes: Vec<SequenceHash>,
    #[serde(default)]
    new_isl_tokens: usize,
}

#[derive(Deserialize)]
struct LifecycleRequest {
    model_name: String,
    #[serde(default = "default_routing_group")]
    routing_group: String,
    request_id: String,
}

#[derive(Deserialize)]
struct PotentialLoadsRequest {
    model_name: String,
    #[serde(default = "default_routing_group")]
    routing_group: String,
    #[serde(deserialize_with = "deserialize_sequence_hashes")]
    sequence_hashes: Vec<SequenceHash>,
    #[serde(default)]
    new_isl_tokens: usize,
}

#[derive(Deserialize)]
struct FilterQuery {
    model_name: Option<String>,
    routing_group: Option<String>,
}

fn deserialize_sequence_hashes<'de, D>(deserializer: D) -> Result<Vec<SequenceHash>, D::Error>
where
    D: Deserializer<'de>,
{
    struct SequenceHashesVisitor;

    impl<'de> Visitor<'de> for SequenceHashesVisitor {
        type Value = Vec<SequenceHash>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("an array of signed 64-bit sequence hashes")
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let mut hashes = Vec::with_capacity(seq.size_hint().unwrap_or(0));
            while let Some(hash) = seq.next_element::<i64>()? {
                hashes.push(hash as u64);
            }
            Ok(hashes)
        }
    }

    deserializer.deserialize_seq(SequenceHashesVisitor)
}

async fn register(
    State(state): State<Arc<AppState>>,
    payload: Result<Json<RegisterRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(payload) => payload,
        Err(error) => return json_rejection(error),
    };
    let key = RoutingPartitionId::new(req.model_name, req.routing_group);
    match state.registry.register(
        key,
        req.worker_id,
        req.block_size,
        req.dp_start,
        req.dp_size,
    ) {
        Ok(()) => json_ok(StatusCode::CREATED),
        Err(error) => registry_error(error),
    }
}

async fn unregister(
    State(state): State<Arc<AppState>>,
    payload: Result<Json<UnregisterRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(payload) => payload,
        Err(error) => return json_rejection(error),
    };
    let key = RoutingPartitionId::new(req.model_name, req.routing_group);
    match state.registry.unregister(&key, req.worker_id) {
        Ok(()) => json_ok(StatusCode::OK),
        Err(error) => registry_error(error),
    }
}

async fn list_workers(
    State(state): State<Arc<AppState>>,
    Query(params): Query<FilterQuery>,
) -> Response {
    Json(state.registry.list_workers(
        params.model_name.as_deref(),
        params.routing_group.as_deref(),
    ))
    .into_response()
}

async fn add(
    State(state): State<Arc<AppState>>,
    payload: Result<Json<AddRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(payload) => payload,
        Err(error) => return json_rejection(error),
    };
    let key = RoutingPartitionId::new(req.model_name, req.routing_group);

    // Lifecycle delivery is intentionally arrival-ordered. Consumers should
    // normally await /add before sending /prefill_complete or /free.
    match state.registry.add_request(
        &key,
        req.request_id,
        WorkerWithDpRank::new(req.worker_id, req.dp_rank),
        req.sequence_hashes,
        req.new_isl_tokens,
    ) {
        Ok(()) => json_ok(StatusCode::CREATED),
        Err(error) => service_error(error),
    }
}

async fn prefill_complete(
    State(state): State<Arc<AppState>>,
    payload: Result<Json<LifecycleRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(payload) => payload,
        Err(error) => return json_rejection(error),
    };
    let key = RoutingPartitionId::new(req.model_name, req.routing_group);
    match state.registry.mark_prefill_completed(&key, &req.request_id) {
        Ok(()) => json_ok(StatusCode::OK),
        Err(error) => service_error(error),
    }
}

async fn free(
    State(state): State<Arc<AppState>>,
    payload: Result<Json<LifecycleRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(payload) => payload,
        Err(error) => return json_rejection(error),
    };
    let key = RoutingPartitionId::new(req.model_name, req.routing_group);
    match state.registry.free(&key, &req.request_id) {
        Ok(()) => json_ok(StatusCode::OK),
        Err(error) => service_error(error),
    }
}

async fn list_loads(
    State(state): State<Arc<AppState>>,
    Query(params): Query<FilterQuery>,
) -> Response {
    // The age scan walks every active request and the body grows with the rank count: build
    // the response off the async workers, so a poll at fleet scale does not occupy one.
    let response = tokio::task::spawn_blocking(move || {
        Json(state.registry.list_loads(
            params.model_name.as_deref(),
            params.routing_group.as_deref(),
        ))
        .into_response()
    })
    .await;
    match response {
        Ok(response) => response,
        // The scan panicked, or the runtime is shutting down.
        Err(error) => {
            tracing::error!(error = %error, "load inspection task failed");
            json_error(StatusCode::INTERNAL_SERVER_ERROR, "load inspection failed")
        }
    }
}

async fn potential_loads(
    State(state): State<Arc<AppState>>,
    payload: Result<Json<PotentialLoadsRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(payload) => payload,
        Err(error) => return json_rejection(error),
    };
    let key = RoutingPartitionId::new(req.model_name, req.routing_group);
    match state
        .registry
        .potential_loads(&key, &req.sequence_hashes, req.new_isl_tokens)
    {
        Ok(loads) => Json(loads).into_response(),
        Err(error) => registry_error(error),
    }
}

async fn health() -> StatusCode {
    StatusCode::OK
}

async fn not_found() -> Response {
    json_error(StatusCode::NOT_FOUND, "route not found")
}

async fn method_not_allowed() -> Response {
    json_error(StatusCode::METHOD_NOT_ALLOWED, "method not allowed")
}

fn registry_error(error: RegistryError) -> Response {
    let status = match &error {
        RegistryError::InvalidBlockSize
        | RegistryError::InvalidDpSize
        | RegistryError::DpSizeTooLarge { .. }
        | RegistryError::InvalidDpRange { .. } => StatusCode::BAD_REQUEST,
        RegistryError::BlockSizeMismatch { .. } | RegistryError::DuplicateWorker { .. } => {
            StatusCode::CONFLICT
        }
        RegistryError::WorkerNotFound { .. } | RegistryError::TrackerNotFound { .. } => {
            StatusCode::NOT_FOUND
        }
    };
    json_error(status, error)
}

fn service_error(error: ServiceError) -> Response {
    match error {
        ServiceError::Registry(error) => registry_error(error),
        ServiceError::Sequence(SequenceError::WorkerNotFound { .. })
        | ServiceError::Sequence(SequenceError::RequestNotFound { .. }) => {
            json_error(StatusCode::NOT_FOUND, error)
        }
        ServiceError::Sequence(SequenceError::DuplicateRequest { .. }) => {
            json_error(StatusCode::CONFLICT, error)
        }
    }
}

pub(crate) fn create_router(
    state: Arc<AppState>,
    peer_manager: Option<Arc<PeerManager>>,
) -> Router {
    Router::new()
        .route("/register", post(register))
        .route("/unregister", post(unregister))
        .route("/workers", get(list_workers))
        .route("/add", post(add))
        .route("/prefill_complete", post(prefill_complete))
        .route("/free", post(free))
        .route("/loads", get(list_loads))
        .route("/potential_loads", post(potential_loads))
        .route("/health", get(health))
        .merge(replica_sync_http::router(peer_manager))
        .fallback(not_found)
        .method_not_allowed_fallback(method_not_allowed)
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use axum::body::{Body, to_bytes};
    use axum::http::{Request, header};
    use tokio_util::sync::CancellationToken;
    use tower::ServiceExt;

    use super::*;

    fn app() -> Router {
        create_router(
            Arc::new(AppState {
                registry: Arc::new(SlotTrackerRegistry::new(CancellationToken::new())),
            }),
            None,
        )
    }

    async fn response_json(response: Response) -> serde_json::Value {
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("read response body");
        serde_json::from_slice(&body).expect("response JSON")
    }

    #[tokio::test]
    async fn malformed_json_returns_json_error() {
        let response = app()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/register")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from("{"))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(response_json(response).await["error"].is_string());
    }

    #[tokio::test]
    async fn unknown_route_and_method_return_json_errors() {
        let route_response = app()
            .oneshot(
                Request::builder()
                    .uri("/missing")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(route_response.status(), StatusCode::NOT_FOUND);
        assert!(response_json(route_response).await["error"].is_string());

        for uri in ["/register", "/replica_sync/register_peer"] {
            let method_response = app()
                .oneshot(
                    Request::builder()
                        .method("GET")
                        .uri(uri)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(method_response.status(), StatusCode::METHOD_NOT_ALLOWED);
            assert!(response_json(method_response).await["error"].is_string());
        }
    }

    #[tokio::test]
    async fn signed_hashes_are_reinterpreted_bit_for_bit() {
        let app = app();
        let register_response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/register")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"worker_id":1,"model_name":"model","block_size":16,"dp_start":0,"dp_size":1}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(register_response.status(), StatusCode::CREATED);

        let add_response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/add")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model_name":"model","request_id":"req","worker_id":1,"dp_rank":0,"sequence_hashes":[-1],"new_isl_tokens":4}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(add_response.status(), StatusCode::CREATED);

        let loads_response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/potential_loads")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model_name":"model","sequence_hashes":[-1],"new_isl_tokens":0}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(loads_response.status(), StatusCode::OK);
        let loads = response_json(loads_response).await;
        assert_eq!(loads[0]["potential_decode_blocks"], 1);
    }

    #[tokio::test]
    async fn loads_reports_request_age_only_while_a_request_is_active() {
        let app = app();
        let post = |uri: &str, body: &'static str| {
            Request::builder()
                .method("POST")
                .uri(uri)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body))
                .unwrap()
        };
        let loads = |app: Router| async move {
            let response = app
                .oneshot(
                    Request::builder()
                        .uri("/loads")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            response_json(response).await[0].clone()
        };

        let response = app
            .clone()
            .oneshot(post(
                "/register",
                r#"{"worker_id":1,"model_name":"model","block_size":16,"dp_start":0,"dp_size":1}"#,
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CREATED);
        let idle = loads(app.clone()).await;
        assert!(idle.get("oldest_request_age_secs").is_none());
        assert_eq!(idle["expired_requests"], 0);

        let response = app
            .clone()
            .oneshot(post(
                "/add",
                r#"{"model_name":"model","request_id":"req","worker_id":1,"dp_rank":0,"sequence_hashes":[1],"new_isl_tokens":4}"#,
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CREATED);
        assert!(loads(app.clone()).await["oldest_request_age_secs"].is_u64());

        let response = app
            .clone()
            .oneshot(post(
                "/free",
                r#"{"model_name":"model","request_id":"req"}"#,
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert!(loads(app).await.get("oldest_request_age_secs").is_none());
    }
}
