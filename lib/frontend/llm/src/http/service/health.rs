// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{OpenApiRouteKind, RouteDoc, service_v2};
use axum::{Json, Router, http::Method, http::StatusCode, response::IntoResponse, routing::get};
use dynamo_runtime::instances::list_all_instances;
use serde::Deserialize;
use serde_json::json;
use std::sync::Arc;

pub fn health_check_router(
    state: Arc<service_v2::State>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let health_path = path.unwrap_or_else(|| "/health".to_string());

    let docs: Vec<RouteDoc> = vec![RouteDoc::new(Method::GET, &health_path)];

    let router = Router::new()
        .route(&health_path, get(health_handler))
        .with_state(state);

    (docs, router)
}

pub(super) const WORKER_READINESS_PATH: &str = "/v1/worker-readiness/{instance_id}";

pub(super) fn worker_readiness_router(state: Arc<service_v2::State>) -> (Vec<RouteDoc>, Router) {
    let docs = vec![
        RouteDoc::new(Method::GET, WORKER_READINESS_PATH)
            .with_openapi_kind(OpenApiRouteKind::WorkerReadiness),
    ];
    let router = Router::new()
        .route(WORKER_READINESS_PATH, get(worker_readiness_handler))
        .with_state(state);
    (docs, router)
}

async fn worker_readiness_handler(
    axum::extract::State(state): axum::extract::State<Arc<service_v2::State>>,
    axum::extract::Path(instance_id): axum::extract::Path<u64>,
) -> impl IntoResponse {
    let status = if state.is_ready() && state.manager().is_worker_prepared(instance_id) {
        StatusCode::NO_CONTENT
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        status,
        [(axum::http::header::CACHE_CONTROL, "no-store")],
        (),
    )
}

pub fn live_check_router(
    state: Arc<service_v2::State>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let live_path = path.unwrap_or_else(|| "/live".to_string());

    let docs: Vec<RouteDoc> = vec![RouteDoc::new(Method::GET, &live_path)];

    let router = Router::new()
        .route(&live_path, get(live_handler))
        .with_state(state);

    (docs, router)
}

async fn live_handler(
    axum::extract::State(state): axum::extract::State<Arc<service_v2::State>>,
) -> impl IntoResponse {
    // Check if the http service is being cancelled/shutdown
    if state.is_cancelled() {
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
    axum::extract::State(state): axum::extract::State<Arc<service_v2::State>>,
    axum::extract::Query(query): axum::extract::Query<HealthQuery>,
) -> impl IntoResponse {
    if !state.is_ready() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "not_ready",
                "stage": state.service_stage().to_string(),
                "message": "Service is not ready"
            })),
        );
    }

    let stage = state.service_stage().to_string();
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

    let instances = match list_all_instances(state.discovery()).await {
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
mod tests {
    use super::*;
    use crate::{
        discovery::{
            CommittedWorkerSetTarget, ModelManager, WorkerSet,
            worker_inventory::{WorkerGroupObservation, WorkerGroupState},
        },
        engines::{StreamingEngineAdapter, make_echo_engine},
        kv_router::{PrefillRouter, SelectionPolicySource},
        session_affinity::SessionAffinityMode,
        worker_type::WorkerType,
    };
    use axum::{body::Body, http::Request};
    use dynamo_model_card::{model_card::ModelDeploymentCard, model_type::ModelType};
    use dynamo_runtime::{
        DistributedRuntime, Runtime,
        component::{DispatchableInstances, Endpoint, TransportType},
        discovery::DiscoverySpec,
        distributed::DistributedConfig,
        pipeline::RouterMode,
    };
    use dynamo_state_sync::load::LoadThresholdHandle;
    use std::time::Duration;
    use tokio::sync::watch;
    use tower::ServiceExt;

    struct WorkerWatches {
        admitted: watch::Sender<Vec<u64>>,
        dispatchable: watch::Sender<DispatchableInstances>,
    }

    fn commit_worker(
        manager: &ModelManager,
        endpoint: Endpoint,
        role: WorkerType,
        id: u64,
        prefill_router: Option<Arc<PrefillRouter>>,
    ) -> WorkerWatches {
        let endpoint_id = endpoint.id();
        let key = endpoint_id.to_string();
        let mut card = ModelDeploymentCard::with_name_only("test-model");
        card.worker_type = Some(role);
        card.model_type = if role == WorkerType::Prefill {
            ModelType::Prefill
        } else {
            ModelType::Completions
        };
        card.needs = match role {
            WorkerType::Prefill => vec![vec![WorkerType::Decode]],
            WorkerType::Decode => vec![vec![WorkerType::Prefill]],
            _ => Vec::new(),
        };
        let mut set = WorkerSet::new(
            endpoint_id.namespace,
            card.mdcsum().to_string(),
            card.clone(),
        );
        if role != WorkerType::Prefill {
            set.completions_engine =
                Some(Arc::new(StreamingEngineAdapter::new(make_echo_engine())));
        }
        if let Some(router) = prefill_router {
            set.prefill_router = Some(router);
        }
        let (admitted, admitted_ids) = watch::channel(vec![id]);
        let (dispatchable, dispatch_rx) =
            watch::channel(DispatchableInstances::new(vec![id], vec![id]));
        set.set_topology_target(CommittedWorkerSetTarget {
            endpoint,
            group: key.clone(),
            generation: 1,
            card: Arc::new(card.clone()),
            admitted_ids,
            excludes_images: false,
        });
        set.set_dispatch_watcher(dispatch_rx);
        manager
            .commit_discovery_group(&key, &key, set, vec![(key.clone(), card)], vec![])
            .unwrap();
        WorkerWatches {
            admitted,
            dispatchable,
        }
    }

    async fn probe(router: &Router, path_id: impl std::fmt::Display) -> StatusCode {
        let response = router
            .clone()
            .oneshot(
                Request::get(format!("/v1/worker-readiness/{path_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        response.status()
    }

    #[tokio::test]
    async fn worker_readiness_is_exact_and_stops_when_admission_is_removed() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("aggregated")
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("generate");
        let endpoint_id = endpoint.id();
        let service = service_v2::HttpService::builder().build().unwrap();
        let worker = commit_worker(
            service.model_manager(),
            endpoint,
            WorkerType::Aggregated,
            7,
            None,
        );
        let state = service.state_clone();
        let (_, router) = worker_readiness_router(state.clone());
        assert_eq!(probe(&router, 7).await, StatusCode::NO_CONTENT);
        assert_eq!(probe(&router, 8).await, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(probe(&router, "bad-id").await, StatusCode::BAD_REQUEST);

        let manager = state.manager();
        manager.publish_worker_group_observation(
            "another-model".into(),
            Some(WorkerGroupObservation {
                model: "another-model".into(),
                endpoint: endpoint_id,
                worker_type: "aggregated",
                model_type: ModelType::Completions,
                workers: [(7, Default::default())].into(),
                committed: Default::default(),
                checksum_mismatches: Default::default(),
                state: WorkerGroupState::Pending,
            }),
        );
        assert_eq!(probe(&router, 7).await, StatusCode::SERVICE_UNAVAILABLE);
        manager.publish_worker_group_observation("another-model".into(), None);

        worker.admitted.send_replace(Vec::new());
        assert_eq!(probe(&router, 7).await, StatusCode::SERVICE_UNAVAILABLE);
        worker.admitted.send_replace(vec![7]);
        state.start_draining();
        assert_eq!(probe(&router, 7).await, StatusCode::SERVICE_UNAVAILABLE);
        runtime.shutdown();
    }

    #[tokio::test]
    async fn worker_readiness_waits_for_the_prefill_binding_to_the_same_revision() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let generation = drt.namespace("new-revision").unwrap();
        let prefill = generation
            .component("prefill")
            .unwrap()
            .endpoint("generate");
        let decode = generation.component("decode").unwrap().endpoint("generate");
        let old_prefill = drt
            .namespace("old-revision")
            .unwrap()
            .component("prefill")
            .unwrap()
            .endpoint("generate");
        let id = prefill.id();
        let prefill_instance = drt
            .discovery()
            .register(DiscoverySpec::Endpoint {
                namespace: id.namespace.clone(),
                component: id.component,
                endpoint: id.name,
                transport: TransportType::Tcp("127.0.0.1:8000".into()),
                device_type: None,
                request_plane_codec: None,
                ready: false,
            })
            .await
            .unwrap()
            .instance_id();

        let service = service_v2::HttpService::builder().build().unwrap();
        let state = service.state_clone();
        let prefill_router = PrefillRouter::new_with_selection_policy(
            None,
            state.manager_clone(),
            RouterMode::RoundRobin,
            false,
            16,
            None,
            SelectionPolicySource::Registry,
            None,
            None,
            SessionAffinityMode::Hard,
            "test-model".into(),
            id.namespace,
            LoadThresholdHandle::new(Default::default()),
            drt.child_token(),
            None,
        );
        let manager = state.manager_clone();
        let (_, router) = worker_readiness_router(state);
        let _old = commit_worker(&manager, old_prefill, WorkerType::Prefill, 5, None);
        let _decode = commit_worker(
            &manager,
            decode,
            WorkerType::Decode,
            6,
            Some(prefill_router),
        );
        assert_eq!(probe(&router, 6).await, StatusCode::SERVICE_UNAVAILABLE);

        let prefill_worker = commit_worker(
            &manager,
            prefill,
            WorkerType::Prefill,
            prefill_instance,
            None,
        );
        tokio::time::timeout(Duration::from_secs(5), async {
            while probe(&router, prefill_instance).await != StatusCode::NO_CONTENT {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the prefill hop must activate while both peers are gated");
        assert_eq!(probe(&router, 6).await, StatusCode::NO_CONTENT);
        assert_eq!(probe(&router, 5).await, StatusCode::SERVICE_UNAVAILABLE);

        // The WorkerSet client has caught up with membership while the hop's client
        // still sees the withdrawn peer. Neither can vouch for the other's worker.
        let successor = prefill_instance.wrapping_add(1);
        prefill_worker.admitted.send_replace(vec![successor]);
        prefill_worker
            .dispatchable
            .send_replace(DispatchableInstances::new(vec![successor], vec![successor]));
        assert_eq!(
            probe(&router, prefill_instance).await,
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(probe(&router, 6).await, StatusCode::SERVICE_UNAVAILABLE);
        runtime.shutdown();
    }
}
