// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use axum::{Json, Router, http::Method, http::StatusCode, response::IntoResponse, routing::get};
use dynamo_discovery::ModelManager;
use dynamo_http_server::lifecycle::ServiceObserver;
use dynamo_runtime::discovery::Discovery;
use dynamo_runtime::instances::list_all_instances;
use serde::Deserialize;
use serde_json::json;
use tokio_util::sync::CancellationToken;

use super::route_doc::RouteDoc;

#[derive(Clone)]
struct HealthState {
    lifecycle: Arc<ServiceObserver>,
    discovery: Arc<dyn Discovery>,
    catalog: Arc<ModelManager>,
}

pub(crate) fn health_check_router(
    lifecycle: Arc<ServiceObserver>,
    discovery: Arc<dyn Discovery>,
    catalog: Arc<ModelManager>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let health_path = path.unwrap_or_else(|| "/health".to_string());
    let docs = vec![RouteDoc::new(Method::GET, &health_path)];
    let router = Router::new()
        .route(&health_path, get(health_handler))
        .with_state(HealthState {
            lifecycle,
            discovery,
            catalog,
        });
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
    axum::extract::State(state): axum::extract::State<HealthState>,
    axum::extract::Query(query): axum::extract::Query<HealthQuery>,
) -> impl IntoResponse {
    if !state.lifecycle.is_ready() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "not_ready",
                "stage": state.lifecycle.stage().to_string(),
                "message": "Service is not ready"
            })),
        );
    }

    let stage = state.lifecycle.stage().to_string();
    if query.require_model && !state.catalog.has_any_ready_model() {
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

#[cfg(test)]
pub(crate) fn test_health_path() -> String {
    std::env::var("DYN_HTTP_SVC_HEALTH_PATH").unwrap_or_else(|_| "/health".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend_input::FrontendCore;
    use axum::{body::Body, http::Request};
    use dynamo_discovery::{
        WorkerSet,
        engines::{StreamingEngineAdapter, make_echo_engine},
    };
    use dynamo_model_card::model_card::ModelDeploymentCard;
    use dynamo_router_protocol::worker_type::WorkerType;
    use tower::ServiceExt;

    #[tokio::test]
    async fn health_require_model_tracks_worker_set_readiness_and_drain() {
        let core = FrontendCore::new(Default::default()).unwrap();
        let router = core.handle().build_system_routes(&[]).unwrap().router;
        let probe = |path: &str| {
            let router = router.clone();
            let request = Request::builder().uri(path).body(Body::empty()).unwrap();
            async move { router.oneshot(request).await.unwrap().status() }
        };
        let health_path = test_health_path();
        let require_model = format!("{health_path}?require_model=true");
        let ignore_model = format!("{health_path}?require_model=false");

        assert_eq!(probe(&health_path).await, StatusCode::OK);
        assert_eq!(probe(&require_model).await, StatusCode::SERVICE_UNAVAILABLE);

        let add_worker_set = |key: &str, role, peer| {
            let mut card = ModelDeploymentCard::default();
            card.worker_type = Some(role);
            card.needs = vec![vec![peer]];
            let mut worker_set = WorkerSet::new("dep".to_string(), key.to_string(), card);
            let (_tx, rx) = tokio::sync::watch::channel(vec![1u64]);
            worker_set.set_instance_watcher(rx);
            worker_set.set_chat_engine(Arc::new(StreamingEngineAdapter::new(make_echo_engine())));
            core.catalog().add_worker_set("llama", key, worker_set);
        };

        add_worker_set("decode", WorkerType::Decode, WorkerType::Prefill);
        assert_eq!(probe(&require_model).await, StatusCode::SERVICE_UNAVAILABLE);

        add_worker_set("prefill", WorkerType::Prefill, WorkerType::Decode);
        assert_eq!(probe(&require_model).await, StatusCode::OK);

        core.catalog().remove_worker_set("llama", "prefill");
        assert_eq!(probe(&require_model).await, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(probe(&ignore_model).await, StatusCode::OK);

        add_worker_set("prefill", WorkerType::Prefill, WorkerType::Decode);
        assert_eq!(probe(&require_model).await, StatusCode::OK);
        core.lifecycle_controller().start_draining();
        assert_eq!(probe(&require_model).await, StatusCode::SERVICE_UNAVAILABLE);
    }
}
