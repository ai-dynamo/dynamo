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

const WORKER_ADMISSION_PATH: &str = "/v1/workers/{instance_id}/admitted";

pub(super) fn worker_admission_router(state: Arc<service_v2::State>) -> (Vec<RouteDoc>, Router) {
    let docs = vec![
        RouteDoc::new(Method::GET, WORKER_ADMISSION_PATH)
            .with_openapi_kind(OpenApiRouteKind::WorkerAdmission),
    ];
    let router = Router::new()
        .route(WORKER_ADMISSION_PATH, get(worker_admission_handler))
        .with_state(state);
    (docs, router)
}

/// Reports whether this frontend replica has completed admission of one worker instance.
///
/// The answer comes from the frontend's own committed state, and the handler sends nothing to
/// the worker. A `204` does not mean that automatic routing selects the worker: the frontend
/// also admits an unready worker. It does not cover a worker of another role that a request
/// needs as well, so each worker is checked on its own.
async fn worker_admission_handler(
    axum::extract::State(state): axum::extract::State<Arc<service_v2::State>>,
    axum::extract::Path(instance_id): axum::extract::Path<u64>,
) -> impl IntoResponse {
    let admitted = state.is_ready()
        && state
            .manager()
            .is_worker_admitted(instance_id, |set| state.worker_set_http_routes_enabled(set));
    let status = if admitted {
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
    use axum::{body::Body, http::Request};
    use dynamo_discovery::{
        ModelManager, WorkerSet,
        engines::{StreamingEngineAdapter, make_echo_engine},
        worker_inventory::{WorkerGroupObservation, WorkerGroupState},
    };
    use dynamo_model_card::{
        endpoint_type::EndpointType, model_card::ModelDeploymentCard, model_type::ModelType,
    };
    use dynamo_router_host::worker_set_target::CommittedWorkerSetTarget;
    use dynamo_router_protocol::worker_type::WorkerType;
    use dynamo_runtime::{
        DistributedRuntime, Runtime,
        component::{DispatchableInstances, Endpoint},
        distributed::DistributedConfig,
    };
    use dynamo_state_sync::load::RouterLoadSource;
    use tokio::sync::watch;
    use tokio_util::sync::CancellationToken;
    use tower::ServiceExt;

    const MODEL: &str = "test-model";

    struct WorkerWatches {
        admitted: watch::Sender<Vec<u64>>,
        dispatchable: watch::Sender<DispatchableInstances>,
        routable: watch::Sender<Vec<u64>>,
    }

    impl WorkerWatches {
        /// The worker turns ready, so automatic routing may select it.
        fn mark_ready(&self, id: u64) {
            self.dispatchable
                .send_replace(DispatchableInstances::new(vec![id], Vec::new()));
            self.routable.send_replace(vec![id]);
        }
    }

    /// What discovery reports for the group of one worker.
    fn observation(
        endpoint: &Endpoint,
        role: WorkerType,
        model_type: ModelType,
        id: u64,
        committed: bool,
    ) -> WorkerGroupObservation {
        WorkerGroupObservation {
            model: MODEL.into(),
            endpoint: endpoint.id(),
            worker_type: RouterLoadSource::from_worker_type(role).metric_label(),
            model_type,
            workers: [(id, Default::default())].into(),
            committed: committed.then_some(id).into_iter().collect(),
            checksum_mismatches: Default::default(),
            state: if committed {
                WorkerGroupState::Ready
            } else {
                WorkerGroupState::Pending
            },
        }
    }

    /// Commit a WorkerSet with one unready worker, as discovery does once it has built the
    /// set: the worker is admitted and dispatchable, and automatic routing does not select it.
    /// A Prefill set and an Encode set get no public engine. Every other set serves completions.
    fn commit_worker(
        manager: &ModelManager,
        endpoint: Endpoint,
        role: WorkerType,
        needs: Vec<Vec<WorkerType>>,
        id: u64,
    ) -> WorkerWatches {
        let endpoint_id = endpoint.id();
        let key = endpoint_id.to_string();
        let mut card = ModelDeploymentCard::with_name_only(MODEL);
        card.worker_type = Some(role);
        card.model_type = match role {
            WorkerType::Prefill => ModelType::Prefill,
            WorkerType::Encode => ModelType::empty(),
            _ => ModelType::Completions,
        };
        card.needs = needs;
        let mut set = WorkerSet::new(
            endpoint_id.namespace,
            card.mdcsum().to_string(),
            card.clone(),
        );
        if card.model_type.supports_completions() {
            set.set_completions_engine(Arc::new(StreamingEngineAdapter::new(make_echo_engine())));
        }
        let (admitted, admitted_ids) = watch::channel(vec![id]);
        let (dispatchable, dispatch_rx) =
            watch::channel(DispatchableInstances::new(vec![id], vec![id]));
        let (routable, routable_rx) = watch::channel(Vec::new());
        let committed = observation(&endpoint, role, card.model_type, id, true);
        set.set_topology_target(CommittedWorkerSetTarget {
            endpoint,
            group: key.clone(),
            generation: 1,
            card: Arc::new(card.clone()),
            admitted_ids,
            excludes_images: false,
        });
        set.set_dispatch_watcher(dispatch_rx);
        set.set_instance_watcher(routable_rx);
        set.set_lifecycle_cancellation(CancellationToken::new());
        manager
            .commit_discovery_group(&key, &key, set, vec![(key.clone(), card)], vec![])
            .unwrap();
        manager.publish_worker_group_observation(key, Some(committed));
        WorkerWatches {
            admitted,
            dispatchable,
            routable,
        }
    }

    /// Discovery has observed a worker and has not committed it yet. `commit_worker` for the
    /// same endpoint replaces the observation.
    fn observe_uncommitted(manager: &ModelManager, group: String, endpoint: &Endpoint, id: u64) {
        manager.publish_worker_group_observation(
            group,
            Some(observation(
                endpoint,
                WorkerType::Aggregated,
                ModelType::Completions,
                id,
                false,
            )),
        );
    }

    async fn probe(router: &Router, path_id: impl std::fmt::Display) -> StatusCode {
        let response = router
            .clone()
            .oneshot(
                Request::get(format!("/v1/workers/{path_id}/admitted"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        if status != StatusCode::BAD_REQUEST {
            assert_eq!(
                response.headers()[axum::http::header::CACHE_CONTROL],
                "no-store"
            );
        }
        status
    }

    struct Fixture {
        runtime: Runtime,
        drt: DistributedRuntime,
        service: service_v2::HttpService,
        router: Router,
    }

    impl Fixture {
        async fn new() -> Self {
            let runtime = Runtime::from_current().unwrap();
            let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
                .await
                .unwrap();
            let service = service_v2::HttpService::builder().build().unwrap();
            let (_, router) = worker_admission_router(service.state_clone());
            Self {
                runtime,
                drt,
                service,
                router,
            }
        }

        fn endpoint(&self, component: &str) -> Endpoint {
            self.drt
                .namespace("revision")
                .unwrap()
                .component(component)
                .unwrap()
                .endpoint("generate")
        }

        fn manager(&self) -> &ModelManager {
            self.service.model_manager()
        }
    }

    #[tokio::test]
    async fn worker_admission_is_exact_and_follows_the_frontend_state() {
        let fixture = Fixture::new().await;
        let endpoint = fixture.endpoint("workers");
        let worker = commit_worker(
            fixture.manager(),
            endpoint.clone(),
            WorkerType::Aggregated,
            Vec::new(),
            7,
        );
        let router = &fixture.router;

        // The WorkerSet is committed before the frontend enables the route of its engine.
        assert_eq!(probe(router, 7).await, StatusCode::SERVICE_UNAVAILABLE);
        fixture
            .service
            .enable_model_endpoint(EndpointType::Completion, true)
            .unwrap();
        assert_eq!(probe(router, 7).await, StatusCode::NO_CONTENT);
        assert_eq!(probe(router, 8).await, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(probe(router, "bad-id").await, StatusCode::BAD_REQUEST);

        // A second registration of the same worker that is not committed holds the answer back.
        observe_uncommitted(fixture.manager(), "another-group".into(), &endpoint, 7);
        assert_eq!(probe(router, 7).await, StatusCode::SERVICE_UNAVAILABLE);
        fixture
            .manager()
            .publish_worker_group_observation("another-group".into(), None);
        assert_eq!(probe(router, 7).await, StatusCode::NO_CONTENT);

        // The worker turns ready. The frontend had admitted it before, and still has.
        worker.mark_ready(7);
        assert_eq!(probe(router, 7).await, StatusCode::NO_CONTENT);

        // The frontend stops dispatching to the worker, for example after a transport error.
        worker.dispatchable.send_replace(Default::default());
        assert_eq!(probe(router, 7).await, StatusCode::SERVICE_UNAVAILABLE);
        worker.mark_ready(7);
        worker.admitted.send_replace(Vec::new());
        assert_eq!(probe(router, 7).await, StatusCode::SERVICE_UNAVAILABLE);
        worker.admitted.send_replace(vec![7]);
        assert_eq!(probe(router, 7).await, StatusCode::NO_CONTENT);

        fixture.service.state_clone().start_draining();
        assert_eq!(probe(router, 7).await, StatusCode::SERVICE_UNAVAILABLE);
        fixture.runtime.shutdown();
    }

    /// A rollout that waits for the Encode Pod to become ready before it starts the Aggregated
    /// Pod can only proceed when the frontend admits the Encode worker on its own.
    #[tokio::test]
    async fn an_encode_worker_is_admitted_before_the_aggregated_worker_that_needs_it() {
        const ENCODE: u64 = 5;
        const AGGREGATED: u64 = 6;
        let fixture = Fixture::new().await;
        let router = &fixture.router;
        let aggregated_endpoint = fixture.endpoint("aggregated");

        assert_eq!(probe(router, ENCODE).await, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            probe(router, AGGREGATED).await,
            StatusCode::SERVICE_UNAVAILABLE
        );

        // The Encode worker has no public engine and no HTTP route, and no worker consumes it.
        let _encode = commit_worker(
            fixture.manager(),
            fixture.endpoint("encode"),
            WorkerType::Encode,
            vec![vec![WorkerType::Aggregated]],
            ENCODE,
        );
        assert_eq!(probe(router, ENCODE).await, StatusCode::NO_CONTENT);
        assert_eq!(
            probe(router, AGGREGATED).await,
            StatusCode::SERVICE_UNAVAILABLE
        );

        // The frontend has observed the Aggregated worker and is still building its pipeline.
        observe_uncommitted(
            fixture.manager(),
            aggregated_endpoint.id().to_string(),
            &aggregated_endpoint,
            AGGREGATED,
        );
        assert_eq!(probe(router, ENCODE).await, StatusCode::NO_CONTENT);
        assert_eq!(
            probe(router, AGGREGATED).await,
            StatusCode::SERVICE_UNAVAILABLE
        );

        // The Aggregated set is committed and its route is not enabled yet. The Encode
        // worker does not wait for the route of another worker's set.
        let aggregated = commit_worker(
            fixture.manager(),
            aggregated_endpoint,
            WorkerType::Aggregated,
            vec![vec![WorkerType::Encode]],
            AGGREGATED,
        );
        assert_eq!(probe(router, ENCODE).await, StatusCode::NO_CONTENT);
        assert_eq!(
            probe(router, AGGREGATED).await,
            StatusCode::SERVICE_UNAVAILABLE
        );

        // Both workers are admitted while both are still unready.
        fixture
            .service
            .enable_model_endpoint(EndpointType::Completion, true)
            .unwrap();
        assert_eq!(probe(router, ENCODE).await, StatusCode::NO_CONTENT);
        assert_eq!(probe(router, AGGREGATED).await, StatusCode::NO_CONTENT);

        aggregated.mark_ready(AGGREGATED);
        assert_eq!(probe(router, ENCODE).await, StatusCode::NO_CONTENT);
        assert_eq!(probe(router, AGGREGATED).await, StatusCode::NO_CONTENT);
        fixture.runtime.shutdown();
    }

    #[tokio::test]
    async fn prefill_and_decode_workers_are_admitted_independently() {
        const PREFILL: u64 = 5;
        const DECODE: u64 = 6;
        let fixture = Fixture::new().await;
        let router = &fixture.router;

        // A Prefill set has no HTTP engine, so it waits for no route.
        let prefill = commit_worker(
            fixture.manager(),
            fixture.endpoint("prefill"),
            WorkerType::Prefill,
            vec![vec![WorkerType::Decode]],
            PREFILL,
        );
        assert_eq!(probe(router, PREFILL).await, StatusCode::NO_CONTENT);
        assert_eq!(probe(router, DECODE).await, StatusCode::SERVICE_UNAVAILABLE);

        fixture
            .service
            .enable_model_endpoint(EndpointType::Completion, true)
            .unwrap();
        let _decode = commit_worker(
            fixture.manager(),
            fixture.endpoint("decode"),
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            DECODE,
        );
        assert_eq!(probe(router, PREFILL).await, StatusCode::NO_CONTENT);
        assert_eq!(probe(router, DECODE).await, StatusCode::NO_CONTENT);

        // The Decode worker stays admitted when the frontend withdraws its Prefill peer.
        prefill.admitted.send_replace(Vec::new());
        assert_eq!(
            probe(router, PREFILL).await,
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(probe(router, DECODE).await, StatusCode::NO_CONTENT);
        fixture.runtime.shutdown();
    }
}
