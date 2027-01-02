// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::rejection::JsonRejection;
use axum::extract::{FromRequest, Path, Query, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, patch, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use tokio::net::TcpListener;

use crate::services::common::http::{json_error, json_ok, json_rejection};
use crate::services::common::replica_sync_http;
use dynamo_router_protocol::worker::WorkerId;
use dynamo_scheduler::KvSchedulerError;

use super::service::SelectionService;
use dynamo_scheduler::REQUEST_BODY_LIMIT_BYTES;
use dynamo_scheduler::host::SelectionError;
use dynamo_scheduler::host::{
    OutputBlockRequest, OverlapScoresRequest, PotentialLoadsRequest, ReservationRequest,
    SelectAndReserveRequest, SelectRequest, WorkerPatchRequest, WorkerRequest,
};

#[derive(Debug, Deserialize)]
struct FilterQuery {
    model_name: Option<String>,
    routing_group: Option<String>,
}

pub struct AppState {
    pub service: Arc<SelectionService>,
}

/// The HTTP response for a selection error: its status class, and a JSON body
/// that keeps plugin-produced detail server-side.
fn selection_error_response(error: SelectionError) -> Response {
    let status = error.status();
    if matches!(
        &error,
        SelectionError::Scheduler(
            KvSchedulerError::RequestClassifierPanicked(_)
                | KvSchedulerError::RequestClassifierFailed(_)
                | KvSchedulerError::InvalidClassificationMetadata(_)
        )
    ) {
        // Plugin-produced detail (its error text, or the metadata it
        // returned) stays server-side: log it and return a fixed body.
        tracing::warn!(error = %error, "request classifier failure sanitized from response");
        return (
            status,
            Json(serde_json::json!({"error": "request classifier failed"})),
        )
            .into_response();
    }
    if let SelectionError::Scheduler(KvSchedulerError::QueueRejected(rejection)) = &error {
        return (
            status,
            Json(serde_json::json!({
                "error": error.to_string(),
                "details": rejection,
            })),
        )
            .into_response();
    }

    (
        status,
        Json(serde_json::json!({"error": error.to_string()})),
    )
        .into_response()
}

async fn create_worker(
    State(state): State<Arc<AppState>>,
    payload: Result<Json<WorkerRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(payload) => payload,
        Err(error) => return json_rejection(error),
    };
    match state.service.upsert_worker(req).await {
        Ok(worker) => (StatusCode::CREATED, Json(worker)).into_response(),
        Err(error) => selection_error_response(error),
    }
}

async fn patch_worker(
    State(state): State<Arc<AppState>>,
    Path(worker_id): Path<WorkerId>,
    payload: Result<Json<WorkerPatchRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(payload) => payload,
        Err(error) => return json_rejection(error),
    };
    match state.service.patch_worker(worker_id, req).await {
        Ok(worker) => Json(worker).into_response(),
        Err(error) => selection_error_response(error),
    }
}

async fn delete_worker(
    State(state): State<Arc<AppState>>,
    Path(worker_id): Path<WorkerId>,
) -> Response {
    match state.service.delete_worker(worker_id).await {
        Ok(worker) => Json(worker).into_response(),
        Err(error) => selection_error_response(error),
    }
}

async fn list_workers(
    State(state): State<Arc<AppState>>,
    Query(params): Query<FilterQuery>,
) -> Response {
    Json(state.service.list_workers(
        params.model_name.as_deref(),
        params.routing_group.as_deref(),
    ))
    .into_response()
}

async fn select(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    PromptJson(req): PromptJson<SelectRequest>,
) -> Response {
    match state
        .service
        .select_with_policy_class(req, policy_class_from_headers(&headers))
        .await
    {
        Ok(response) => Json(response).into_response(),
        Err(error) => selection_error_response(error),
    }
}

async fn select_and_reserve(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    PromptJson(req): PromptJson<SelectAndReserveRequest>,
) -> Response {
    match state
        .service
        .select_and_reserve_with_policy_class(req, policy_class_from_headers(&headers))
        .await
    {
        Ok(response) => Json(response).into_response(),
        Err(error) => selection_error_response(error),
    }
}

async fn create_reservation(
    State(state): State<Arc<AppState>>,
    PromptJson(req): PromptJson<ReservationRequest>,
) -> Response {
    match state.service.create_reservation(req).await {
        Ok(response) => (StatusCode::CREATED, Json(response)).into_response(),
        Err(error) => selection_error_response(error),
    }
}

async fn prefill_complete(
    State(state): State<Arc<AppState>>,
    Path(selection_id): Path<String>,
) -> Response {
    match state.service.prefill_complete(&selection_id).await {
        Ok(()) => json_ok(StatusCode::OK),
        Err(error) => selection_error_response(error),
    }
}

async fn delete_reservation(
    State(state): State<Arc<AppState>>,
    Path(selection_id): Path<String>,
) -> Response {
    match state.service.free_reservation(&selection_id).await {
        Ok(()) => json_ok(StatusCode::OK),
        Err(error) => selection_error_response(error),
    }
}

async fn add_output_block(
    State(state): State<Arc<AppState>>,
    Path(selection_id): Path<String>,
    payload: Result<Json<OutputBlockRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(payload) => payload,
        Err(error) => return json_rejection(error),
    };
    match state
        .service
        .add_output_block(&selection_id, req.decay_fraction)
    {
        Ok(()) => json_ok(StatusCode::OK),
        Err(error) => selection_error_response(error),
    }
}

async fn health() -> Response {
    json_ok(StatusCode::OK)
}

async fn ready(State(state): State<Arc<AppState>>) -> Response {
    let response = state.service.ready();
    if response.ready {
        Json(response).into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, Json(response)).into_response()
    }
}

async fn loads(State(state): State<Arc<AppState>>, Query(params): Query<FilterQuery>) -> Response {
    // The age scan walks every active request and the body grows with the rank count: build
    // the response off the async workers, so a poll at fleet scale does not occupy one. The
    // scan still takes each active rank's request lock in turn.
    let response = tokio::task::spawn_blocking(move || {
        Json(state.service.inspect_loads(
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
    PromptJson(req): PromptJson<PotentialLoadsRequest>,
) -> Response {
    match state.service.potential_loads(req).await {
        Ok(response) => Json(response).into_response(),
        Err(error) => selection_error_response(error),
    }
}

async fn overlap_scores(
    State(state): State<Arc<AppState>>,
    PromptJson(req): PromptJson<OverlapScoresRequest>,
) -> Response {
    match state.service.overlap_scores(req).await {
        Ok(response) => Json(response).into_response(),
        Err(error) => selection_error_response(error),
    }
}

async fn dump_events(
    State(state): State<Arc<AppState>>,
    query: Result<
        Query<crate::services::indexer::snapshot::DumpQuery>,
        axum::extract::rejection::QueryRejection,
    >,
) -> Response {
    let encoding = match query {
        Ok(Query(query)) => match query.snapshot_encoding() {
            Ok(encoding) => encoding,
            Err(error) => return json_error(StatusCode::BAD_REQUEST, error),
        },
        Err(rejection) => return json_error(StatusCode::BAD_REQUEST, rejection.body_text()),
    };
    Json(state.service.indexer_snapshot_with_encoding(encoding).await).into_response()
}

/// axum's `Json` for prompt-carrying bodies, without `serde_path_to_error`: `Json`
/// tracks the path of every element it deserializes, which dominates parsing a large
/// `token_ids` array. Rejections keep `Json`'s statuses: 415 for a missing or non-JSON
/// `Content-Type`, 400 for malformed JSON, 422 for a body of the wrong shape.
struct PromptJson<T>(T);

impl<S: Send + Sync, T: DeserializeOwned> FromRequest<S> for PromptJson<T> {
    type Rejection = Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        if !has_json_content_type(req.headers()) {
            return Err(json_error(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "Expected request with `Content-Type: application/json`",
            ));
        }
        let body = Bytes::from_request(req, state)
            .await
            .map_err(|rejection| json_error(rejection.status(), rejection.body_text()))?;
        serde_json::from_slice(&body).map(Self).map_err(|error| {
            if error.is_data() {
                json_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    format!("Failed to deserialize the JSON body into the target type: {error}"),
                )
            } else {
                json_error(
                    StatusCode::BAD_REQUEST,
                    format!("Failed to parse the request body as JSON: {error}"),
                )
            }
        })
    }
}

/// `application/json` or an `application/*+json` subtype, as axum's `Json` accepts.
fn has_json_content_type(headers: &HeaderMap) -> bool {
    let essence = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .unwrap_or_default()
        .trim();
    let Some((kind, subtype)) = essence.split_once('/') else {
        return false;
    };
    let suffix = subtype
        .rsplit_once('+')
        .map_or(subtype, |(_, suffix)| suffix);
    kind.eq_ignore_ascii_case("application") && suffix.eq_ignore_ascii_case("json")
}

async fn not_found() -> Response {
    json_error(StatusCode::NOT_FOUND, "route not found")
}

async fn method_not_allowed() -> Response {
    json_error(StatusCode::METHOD_NOT_ALLOWED, "method not allowed")
}

fn policy_class_from_headers(headers: &HeaderMap) -> Option<String> {
    headers
        .get("x-dynamo-meta-policy-class")
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

pub(crate) fn create_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/select", post(select))
        .route("/select_and_reserve", post(select_and_reserve))
        .route("/reservations", post(create_reservation))
        .route(
            "/reservations/{selection_id}/prefill_complete",
            post(prefill_complete),
        )
        .route(
            "/reservations/{selection_id}/output_block",
            post(add_output_block),
        )
        .route("/reservations/{selection_id}", delete(delete_reservation))
        .route("/workers", post(create_worker).get(list_workers))
        .route(
            "/workers/{worker_id}",
            patch(patch_worker).delete(delete_worker),
        )
        .route("/health", get(health))
        .route("/ready", get(ready))
        .route("/loads", get(loads))
        .route("/potential_loads", post(potential_loads))
        .route("/overlap_scores", post(overlap_scores))
        .route("/dump", get(dump_events))
        .merge(replica_sync_http::router(state.service.peer_manager()))
        .fallback(not_found)
        .method_not_allowed_fallback(method_not_allowed)
        .layer(axum::extract::DefaultBodyLimit::max(
            REQUEST_BODY_LIMIT_BYTES,
        ))
        .with_state(state)
}

/// Serve a caller-built selection service until shutdown.
pub async fn run_server(port: u16, service: SelectionService) -> anyhow::Result<()> {
    tracing::info!(port, "Starting Dynamo selection service");
    let listener = TcpListener::bind(("0.0.0.0", port)).await?;
    let service = Arc::new(service);
    let app = create_router(Arc::new(AppState {
        service: Arc::clone(&service),
    }));
    let shutdown_service = Arc::clone(&service);
    let result = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            tokio::signal::ctrl_c().await.ok();
            tracing::info!("received shutdown signal");
            shutdown_service.shutdown().await;
        })
        .await;
    service.shutdown().await;
    result?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, thiserror::Error)]
    #[error("private plugin detail")]
    struct PrivateClassifierError;

    #[tokio::test]
    async fn unknown_policy_class_is_a_client_error() {
        let response = selection_error_response(SelectionError::Scheduler(
            KvSchedulerError::UnknownPolicyClass("missing".to_string()),
        ));

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            body.as_ref(),
            br#"{"error":"unknown policy class \"missing\""}"#
        );
    }

    #[tokio::test]
    async fn classifier_error_response_is_sanitized() {
        let response = selection_error_response(SelectionError::Scheduler(
            KvSchedulerError::RequestClassifierFailed(std::sync::Arc::new(PrivateClassifierError)),
        ));

        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(body.as_ref(), br#"{"error":"request classifier failed"}"#);
    }

    #[tokio::test]
    async fn invalid_classification_metadata_response_is_sanitized() {
        let response = selection_error_response(SelectionError::Scheduler(
            KvSchedulerError::InvalidClassificationMetadata(
                "unknown policy class \"plugin-private-class\"".to_string(),
            ),
        ));

        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(body.as_ref(), br#"{"error":"request classifier failed"}"#);
    }
}
