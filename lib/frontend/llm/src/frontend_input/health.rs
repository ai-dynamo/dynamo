// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use axum::{Json, Router, http::Method, http::StatusCode, response::IntoResponse, routing::get};
use dynamo_http_server::lifecycle::ServiceObserver;
use dynamo_runtime::discovery::Discovery;
use dynamo_runtime::instances::list_all_instances;
use serde::Deserialize;
use serde_json::json;
use tokio_util::sync::CancellationToken;

use super::route_doc::RouteDoc;

const DEFAULT_HEALTH_PATH: &str = "/health";

pub fn configured_health_path() -> String {
    std::env::var("DYN_HTTP_SVC_HEALTH_PATH").unwrap_or_else(|_| DEFAULT_HEALTH_PATH.to_owned())
}

pub(crate) type ModelReadiness = Arc<dyn Fn() -> bool + Send + Sync>;

struct HealthState {
    lifecycle: Arc<ServiceObserver>,
    discovery: Arc<dyn Discovery>,
}

pub(crate) fn health_check_router(
    lifecycle: Arc<ServiceObserver>,
    discovery: Arc<dyn Discovery>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router<ModelReadiness>) {
    let health_path = path.unwrap_or_else(|| DEFAULT_HEALTH_PATH.to_owned());
    let docs = vec![RouteDoc::new(Method::GET, &health_path)];
    let state = Arc::new(HealthState {
        lifecycle,
        discovery,
    });
    let router = Router::new().route(
        &health_path,
        get(move |axum::extract::State(model_ready), query| {
            health_handler(state.clone(), model_ready, query)
        }),
    );
    (docs, router)
}

pub(crate) fn live_check_router(
    cancel_token: CancellationToken,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let live_path = path.unwrap_or_else(|| "/live".to_string());
    let docs = vec![RouteDoc::new(Method::GET, &live_path)];
    // Shared through an `Arc`: axum clones the state for each probe, and a token
    // clone and its drop each lock the token's mutex.
    let router = Router::new()
        .route(&live_path, get(live_handler))
        .with_state(Arc::new(cancel_token));
    (docs, router)
}

async fn live_handler(
    axum::extract::State(cancel_token): axum::extract::State<Arc<CancellationToken>>,
) -> impl IntoResponse {
    if cancel_token.is_cancelled() {
        tracing::warn!(status = %StatusCode::SERVICE_UNAVAILABLE.as_u16(), "Service is shutting down");
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "shutting_down",
                "message": "Service is shutting down"
            })),
        );
    }

    (
        StatusCode::OK,
        Json(json!({
            "status": "live",
            "message": "Service is live"
        })),
    )
}

#[derive(Debug, Deserialize)]
struct HealthQuery {
    #[serde(default)]
    instances: bool,
    #[serde(default)]
    require_model: bool,
}

async fn health_handler(
    state: Arc<HealthState>,
    model_ready: ModelReadiness,
    axum::extract::Query(query): axum::extract::Query<HealthQuery>,
) -> impl IntoResponse {
    if !state.lifecycle.is_ready() {
        let stage = state.lifecycle.stage().to_string();
        tracing::warn!(status = %StatusCode::SERVICE_UNAVAILABLE.as_u16(), %stage, "Service is not ready");
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "not_ready",
                "stage": stage,
                "message": "Service is not ready"
            })),
        );
    }

    let stage = state.lifecycle.stage().to_string();
    if query.require_model && !model_ready() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "not_ready",
                "stage": stage,
                "message": "No model is ready to serve"
            })),
        );
    }

    // Opt-in: listing serializes every discovered instance on the async runtime, which costs
    // tens of milliseconds per probe on large deployments.
    if !query.instances {
        return (
            StatusCode::OK,
            Json(json!({
                "status": "healthy",
                "stage": stage
            })),
        );
    }

    let instances = match list_all_instances(state.discovery.clone()).await {
        Ok(instances) => instances,
        Err(err) => {
            tracing::warn!(%err, "Failed to fetch instances from discovery");
            vec![]
        }
    };
    let mut endpoints: Vec<String> = instances
        .iter()
        .map(|instance| instance.endpoint_id().as_url())
        .collect();
    endpoints.sort();
    endpoints.dedup();
    (
        StatusCode::OK,
        Json(json!({
            "status": "healthy",
            "stage": stage,
            "endpoints": endpoints,
            "instances": instances
        })),
    )
}
