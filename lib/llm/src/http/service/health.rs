// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::RouteDoc;
use crate::frontend_input::FrontendHandle;
use axum::{Json, Router, http::Method, http::StatusCode, response::IntoResponse, routing::get};
use dynamo_runtime::instances::list_all_instances;
use serde::Deserialize;
use serde_json::json;
use std::sync::Arc;

pub(crate) fn health_check_router(
    core: Arc<FrontendHandle>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let health_path = path.unwrap_or_else(|| "/health".to_string());

    let docs: Vec<RouteDoc> = vec![RouteDoc::new(Method::GET, &health_path)];

    let router = Router::new()
        .route(&health_path, get(health_handler))
        .with_state(core);

    (docs, router)
}

pub(crate) fn live_check_router(
    core: Arc<FrontendHandle>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let live_path = path.unwrap_or_else(|| "/live".to_string());

    let docs: Vec<RouteDoc> = vec![RouteDoc::new(Method::GET, &live_path)];

    let router = Router::new()
        .route(&live_path, get(live_handler))
        .with_state(core);

    (docs, router)
}

async fn live_handler(
    axum::extract::State(core): axum::extract::State<Arc<FrontendHandle>>,
) -> impl IntoResponse {
    // Check if the http service is being cancelled/shutdown
    if core.cancel_token().is_cancelled() {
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
}

async fn health_handler(
    axum::extract::State(core): axum::extract::State<Arc<FrontendHandle>>,
    axum::extract::Query(query): axum::extract::Query<HealthQuery>,
) -> impl IntoResponse {
    if !core.lifecycle().is_ready() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "not_ready",
                "stage": core.lifecycle().stage().to_string(),
                "message": "Service is not ready"
            })),
        );
    }

    let stage = core.lifecycle().stage().to_string();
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

    let instances = match list_all_instances(core.discovery().clone()).await {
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
