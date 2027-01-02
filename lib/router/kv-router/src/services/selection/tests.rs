// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode, header};
use axum::response::Response;
use std::io::Write;
use std::net::TcpListener as StdTcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;
use tower::ServiceExt;

use super::server::create_router;
use super::*;
use crate::plugins::RouterPluginRegistry;
use crate::plugins::host::RouterPluginRegistryHostExt;
use crate::plugins::worker_selection::WorkerSelectionPolicyProviderError;
use crate::tracking_hash::tracking_hash_context;
use dynamo_kv_events::residency::StorageTier;
use dynamo_kv_hashing::multimodal::{BlockExtraInfo, BlockMmObjectInfo};
use dynamo_kv_hashing::routing::{
    BlockHashOptions, compute_block_hash_for_seq, compute_seq_hash_for_block,
};
use dynamo_kv_indexer::OverlapScores;
use dynamo_kv_indexer::{LowerTierMatchDetails, MatchDetails, TieredMatchDetails};
use dynamo_router_protocol::identity::RoutingPartitionRef;
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};
use dynamo_scheduler::build_overlap_scores_response;
use dynamo_scheduler::host::{
    DEFAULT_MODEL_NAME, OverlapScoresRequest, PotentialLoadsRequest, PromptRequest,
    ReservationRequest, SelectAndReserveRequest, SelectRequest, SelectionCacheConfig,
    SelectionError, WorkerRequest,
};
use dynamo_scheduler::{MmRoutingInfoRequest, NormalizedPrompt, TrackingHashInput};
use dynamo_scheduler::{TrackingHashContext, TrackingHashScope};
use dynamo_worker_selection::{
    WorkerCandidate, WorkerCandidates, WorkerFilter, WorkerInputView, WorkerPicker, WorkerScorer,
    WorkerSelectionPolicy, WorkerSelectionPolicyContext, WorkerSelectionPolicyError,
    WorkerSelectionRequest,
};
use tempfile::NamedTempFile;

fn test_config() -> crate::config::KvRouterConfig {
    crate::config::KvRouterConfig {
        use_kv_events: false,
        router_queue_threshold: None,
        ..Default::default()
    }
}

fn app() -> Router {
    let service = Arc::new(SelectionService::new_local_for_test(test_config(), 1));
    create_router(Arc::new(AppState { service }))
}

#[tokio::test]
async fn binding_stream_rejects_invalid_config() {
    let builder = || {
        SelectionServiceBuilder::new(
            test_config(),
            dynamo_router_protocol::WorkerType::Aggregated,
            RouterPluginRegistry::default(),
        )
        .session_binding_replication(11)
    };
    let error = builder().build().await.err().expect("affinity disabled");
    assert!(error.to_string().contains("requires session affinity"));
    let error = builder()
        .session_affinity(Duration::from_secs(10))
        .replica_sync(0, Vec::new())
        .build()
        .await
        .err()
        .expect("mesh enabled");
    assert!(error.to_string().contains("cannot be combined"));
}

struct WorkerIdScorer;

impl WorkerScorer for WorkerIdScorer {
    fn score(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        candidates: WorkerCandidates<'_>,
        costs: &mut [f64],
    ) -> Result<(), WorkerSelectionPolicyError> {
        for (candidate, cost) in candidates.iter().zip(costs) {
            *cost = candidate.worker().worker_id as f64;
        }
        Ok(())
    }
}

struct LowestCostPicker;

impl WorkerPicker for LowestCostPicker {
    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        let candidates = input.candidates();
        Ok(candidates
            .iter()
            .enumerate()
            .min_by(|(_, left), (_, right)| left.cost().total_cmp(&right.cost()))
            .map(|(row, _)| row)
            .expect("eligible candidate"))
    }
}

struct NonFiniteScorer;

impl WorkerScorer for NonFiniteScorer {
    fn score(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        candidates: WorkerCandidates<'_>,
        costs: &mut [f64],
    ) -> Result<(), WorkerSelectionPolicyError> {
        for (_candidate, cost) in candidates.iter().zip(costs) {
            *cost = f64::NAN;
        }
        Ok(())
    }
}

struct RejectAllFilter;

impl WorkerFilter for RejectAllFilter {
    fn keep(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        _candidate: WorkerCandidate<'_>,
    ) -> Result<bool, WorkerSelectionPolicyError> {
        Ok(false)
    }
}

struct RejectWorker(WorkerId);

impl WorkerFilter for RejectWorker {
    fn keep(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        candidate: WorkerCandidate<'_>,
    ) -> Result<bool, WorkerSelectionPolicyError> {
        Ok(candidate.worker().worker_id != self.0)
    }
}

/// Block size 4, partition `model/default`, hashes tracked through `context`.
fn normalize_with(
    request: &PromptRequest,
    context: &TrackingHashContext,
    assume_kv_reuse: bool,
) -> Result<NormalizedPrompt, SelectionError> {
    request.view().normalize_for_selection(
        4,
        0,
        Some(TrackingHashInput {
            context,
            scope: TrackingHashScope {
                partition: RoutingPartitionRef::new("model", "default"),
                block_size: 4,
            },
            assume_kv_reuse,
        }),
    )
}

fn normalize_prompt(request: &PromptRequest) -> NormalizedPrompt {
    let config = test_config();
    let context = tracking_hash_context(&config).unwrap();
    normalize_with(request, &context, true).expect("normalize prompt")
}

async fn response_json(response: Response) -> serde_json::Value {
    let body = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("read response body");
    serde_json::from_slice(&body).expect("response JSON")
}

#[tokio::test]
async fn replica_sync_routes_are_mounted() {
    let response = app()
        .oneshot(
            Request::builder()
                .uri("/replica_sync/peers")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);

    // The shared peer routes must be merged before the JSON fallbacks.
    let wrong_method = app()
        .oneshot(
            Request::builder()
                .uri("/replica_sync/register_peer")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(wrong_method.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert!(response_json(wrong_method).await["error"].is_string());
}

async fn post(app: Router, uri: &str, body: &str) -> Response {
    post_with_policy_class(app, uri, body, None).await
}

async fn post_with_policy_class(
    app: Router,
    uri: &str,
    body: &str,
    policy_class: Option<&str>,
) -> Response {
    let mut request = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json");
    if let Some(policy_class) = policy_class {
        request = request.header("x-dynamo-meta-policy-class", policy_class);
    }
    app.oneshot(request.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap()
}

async fn patch(app: Router, uri: &str, body: &str) -> Response {
    app.oneshot(
        Request::builder()
            .method("PATCH")
            .uri(uri)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
    .unwrap()
}

async fn register_worker(app: Router, max_tokens: Option<u64>) -> Response {
    register_worker_id(app, 1, max_tokens).await
}

async fn register_worker_id(app: Router, worker_id: u64, max_tokens: Option<u64>) -> Response {
    let mut body = serde_json::json!({
        "worker_id": worker_id,
        "model_name": "model",
        "endpoint": format!("http://worker-{worker_id}:8000"),
        "block_size": 4
    });
    if let Some(max_tokens) = max_tokens {
        body["max_num_batched_tokens"] = serde_json::json!(max_tokens);
    }
    post(app, "/workers", &body.to_string()).await
}

#[derive(Default)]
struct FactoryRendezvous {
    arrivals: Mutex<usize>,
    ready: Condvar,
}

impl FactoryRendezvous {
    fn wait_for_peer(&self) {
        let mut arrivals = self.arrivals.lock().unwrap();
        *arrivals += 1;
        if *arrivals == 2 {
            self.ready.notify_all();
            return;
        }

        let (arrivals, _) = self
            .ready
            .wait_timeout_while(arrivals, Duration::from_secs(2), |arrivals| *arrivals < 2)
            .unwrap();
        assert_eq!(*arrivals, 2, "selector factories did not run concurrently");
    }
}

async fn native_policy_app<F>(worker_type: dynamo_router_protocol::WorkerType, factory: F) -> Router
where
    F: for<'a> Fn(WorkerSelectionPolicyContext<'a>) -> WorkerSelectionPolicy
        + Send
        + Sync
        + 'static,
{
    let mut policy_file = NamedTempFile::new().expect("create worker-selection policy config");
    write!(
        policy_file,
        "\nworker_selection:\n  {}: test\n",
        worker_type.as_str(),
    )
    .expect("write worker-selection policy config");
    let config = crate::config::KvRouterConfig {
        router_policy_config: Some(policy_file.path().display().to_string()),
        ..test_config()
    };
    let factory: dynamo_scheduler::WorkerSelectionPolicyFactory = Arc::new(factory);
    let mut registry = RouterPluginRegistry::default();
    registry
        .register_worker_selection(
            "test",
            Arc::new(move |_| -> Result<_, WorkerSelectionPolicyProviderError> {
                Ok(Arc::clone(&factory))
            }),
        )
        .expect("register test worker-selection policy");

    let service = SelectionServiceBuilder::new(config, worker_type, registry)
        .indexer_threads(1)
        .build()
        .await
        .expect("build selection service");
    create_router(Arc::new(AppState {
        service: Arc::new(service),
    }))
}

async fn active_requests(app: Router, worker_id: WorkerId) -> u64 {
    let loads = app
        .oneshot(
            Request::builder()
                .uri("/loads?model_name=model")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    response_json(loads).await[0]["loads"]
        .as_array()
        .unwrap()
        .iter()
        .find(|load| load["worker_id"] == worker_id)
        .unwrap()["active_requests"]
        .as_u64()
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn custom_worker_selection_policy_is_per_partition_composes_filter_scorer_picker_and_books() {
    let factory_calls = Arc::new(AtomicUsize::new(0));
    let factory_partitions = Arc::new(Mutex::new(Vec::new()));
    let factory_worker_types = Arc::new(Mutex::new(Vec::new()));
    let factory_rendezvous = Arc::new(FactoryRendezvous::default());
    let calls = Arc::clone(&factory_calls);
    let partitions = Arc::clone(&factory_partitions);
    let worker_types = Arc::clone(&factory_worker_types);
    let rendezvous = Arc::clone(&factory_rendezvous);
    let app = native_policy_app(
        dynamo_router_protocol::WorkerType::Prefill,
        move |context| {
            calls.fetch_add(1, Ordering::Relaxed);
            partitions
                .lock()
                .unwrap()
                .push(context.partition().into_owned());
            worker_types.lock().unwrap().push(context.worker_type());
            rendezvous.wait_for_peer();
            WorkerSelectionPolicy::new_with_filters(
                context.worker_type().as_str(),
                vec![Box::new(RejectWorker(1))],
                vec![Box::new(WorkerIdScorer)],
                Box::new(LowestCostPicker),
            )
        },
    )
    .await;

    let model_registration = tokio::spawn(register_worker_id(app.clone(), 1, None));
    let other_app = app.clone();
    let other_registration = tokio::spawn(async move {
        let body = serde_json::json!({
            "worker_id": 4,
            "model_name": "other-model",
            "endpoint": "http://worker-4:8000",
            "block_size": 4
        });
        post(other_app, "/workers", &body.to_string()).await
    });
    assert_eq!(
        model_registration.await.unwrap().status(),
        StatusCode::CREATED
    );
    assert_eq!(
        other_registration.await.unwrap().status(),
        StatusCode::CREATED
    );
    assert_eq!(
        register_worker_id(app.clone(), 2, None).await.status(),
        StatusCode::CREATED
    );
    assert_eq!(
        register_worker_id(app.clone(), 3, None).await.status(),
        StatusCode::CREATED
    );
    assert_eq!(factory_calls.load(Ordering::Relaxed), 2);
    let mut partitions = factory_partitions.lock().unwrap().clone();
    partitions.sort_by(|left, right| left.model_name.cmp(&right.model_name));
    assert_eq!(
        partitions,
        [
            RoutingPartitionRef::new("model", "default").into_owned(),
            RoutingPartitionRef::new("other-model", "default").into_owned(),
        ]
    );

    let reserved = post(
        app.clone(),
        "/select_and_reserve",
        r#"{"model_name":"model","token_ids":[1,2,3,4],"selection_id":"custom-selector"}"#,
    )
    .await;
    assert_eq!(reserved.status(), StatusCode::OK);
    let reserved = response_json(reserved).await;
    assert_eq!(reserved["worker_id"], 2);
    assert_eq!(reserved["effective_prefill_tokens"], 4);

    assert_eq!(active_requests(app.clone(), 2).await, 1);

    assert_eq!(factory_calls.load(Ordering::Relaxed), 2);
    assert_eq!(
        *factory_worker_types.lock().unwrap(),
        vec![dynamo_router_protocol::WorkerType::Prefill; 2]
    );
}

#[tokio::test]
async fn native_worker_selection_policy_rejects_non_finite_costs_before_booking() {
    let app = native_policy_app(dynamo_router_protocol::WorkerType::Aggregated, |context| {
        WorkerSelectionPolicy::new(
            context.worker_type().as_str(),
            vec![Box::new(NonFiniteScorer)],
            Box::new(LowestCostPicker),
        )
    })
    .await;
    assert_eq!(
        register_worker_id(app.clone(), 1, None).await.status(),
        StatusCode::CREATED
    );

    let rejected = post(
        app.clone(),
        "/select_and_reserve",
        r#"{"model_name":"model","token_ids":[1,2,3,4],"selection_id":"non-finite"}"#,
    )
    .await;
    assert_eq!(rejected.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert!(
        response_json(rejected).await["error"]
            .as_str()
            .unwrap()
            .contains("non-finite")
    );
    assert_eq!(active_requests(app, 1).await, 0);
}

#[tokio::test]
async fn worker_selection_filter_returns_unavailable_without_booking() {
    let app = native_policy_app(dynamo_router_protocol::WorkerType::Aggregated, |context| {
        WorkerSelectionPolicy::new_with_filters(
            context.worker_type().as_str(),
            vec![Box::new(RejectAllFilter)],
            Vec::new(),
            Box::new(LowestCostPicker),
        )
    })
    .await;
    assert_eq!(
        register_worker_id(app.clone(), 1, None).await.status(),
        StatusCode::CREATED
    );

    let rejected = post(
        app.clone(),
        "/select_and_reserve",
        r#"{"model_name":"model","token_ids":[1,2,3,4],"selection_id":"filtered"}"#,
    )
    .await;
    assert_eq!(rejected.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(active_requests(app, 1).await, 0);
}

#[test]
fn prompt_normalization_uses_mm_routing_info_and_eagle_hashing() {
    let mm_infos = vec![Some(BlockExtraInfo {
        mm_objects: vec![BlockMmObjectInfo {
            mm_hash: 42,
            offsets: vec![(0, 2)],
        }],
    })];
    let request = PromptRequest {
        token_ids: Some(vec![1, 2, 3, 4]),
        mm_routing_info: Some(MmRoutingInfoRequest {
            routing_token_ids: vec![10, 11, 12, 13, 14, 15, 16, 17],
            block_mm_infos: mm_infos.clone(),
        }),
        block_mm_infos: None,
        block_hashes: None,
        sequence_hashes: None,
        isl_tokens: None,
        lora_name: Some("adapter".to_string()),
        cache_namespace: Some("tenant-a".to_string()),
        lookahead_tokens: Some(1),
    };

    let normalized = normalize_prompt(&request);
    let expected_block_hashes = compute_block_hash_for_seq(
        &[10, 11, 12, 13, 14, 15, 16, 17],
        4,
        BlockHashOptions {
            block_mm_infos: Some(&mm_infos),
            lora_name: Some("adapter"),
            cache_namespace: Some("tenant-a"),
            lookahead_tokens: Some(1),
        },
    );
    assert_eq!(normalized.block_hashes, expected_block_hashes);
    assert_eq!(
        normalized.sequence_hashes,
        compute_seq_hash_for_block(&expected_block_hashes)
    );
    assert_eq!(normalized.isl_tokens, 8);
}

#[test]
fn prompt_carrying_requests_read_top_level_prompt_fields() {
    let body = serde_json::json!({
        "selection_id": "sel-1",
        "worker_id": 7,
        "token_ids": [1, 2, 3],
        "cache_salt": "tenant-a",
        "is_eagle": 1,
    });
    let assert_prompt = |prompt: &PromptRequest| {
        assert_eq!(prompt.token_ids.as_deref(), Some(&[1, 2, 3][..]));
        assert_eq!(prompt.cache_namespace.as_deref(), Some("tenant-a"));
        assert_eq!(prompt.lookahead_tokens, Some(1));
    };

    let select: SelectRequest = serde_json::from_value(body.clone()).unwrap();
    assert_prompt(&select.prompt);
    assert_eq!(select.selection_id.as_deref(), Some("sel-1"));
    assert_eq!(select.model_name, DEFAULT_MODEL_NAME);
    let reserve: SelectAndReserveRequest = serde_json::from_value(body.clone()).unwrap();
    assert_prompt(&reserve.prompt);
    let booking: ReservationRequest = serde_json::from_value(body.clone()).unwrap();
    assert_prompt(&booking.prompt);
    assert_eq!(booking.worker_id, Some(7));
    let loads: PotentialLoadsRequest = serde_json::from_value(body.clone()).unwrap();
    assert_prompt(&loads.prompt);
    let scores: OverlapScoresRequest = serde_json::from_value(body).unwrap();
    assert_prompt(&scores.prompt);
}

#[tokio::test]
async fn prompt_routes_keep_json_rejection_statuses() {
    let untyped = app()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/select")
                .body(Body::from(r#"{"token_ids":[1]}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(untyped.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);

    let malformed = post(app(), "/select", "{").await;
    assert_eq!(malformed.status(), StatusCode::BAD_REQUEST);

    let wrong_shape = post(app(), "/select", r#"{"token_ids":"oops"}"#).await;
    assert_eq!(wrong_shape.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert!(response_json(wrong_shape).await["error"].is_string());
}

#[test]
fn keyed_prompt_tracking_leaves_indexer_hashes_public() {
    let mut key_file = NamedTempFile::new().unwrap();
    key_file.write_all(&[0x35; 32]).unwrap();
    let config = crate::config::KvRouterConfig {
        router_tracking_hash: dynamo_scheduler::TrackingHashAlgorithm::KeyedXxh3V1,
        router_tracking_key_file: Some(key_file.path().to_path_buf()),
        router_tracking_key_id: Some("2026-01".to_string()),
        ..test_config()
    };
    let context = tracking_hash_context(&config).unwrap();
    let request: PromptRequest = serde_json::from_value(serde_json::json!({
        "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
        "cache_salt": "tenant-a"
    }))
    .unwrap();

    let normalized = normalize_with(&request, &context, true).unwrap();
    let public_blocks = compute_block_hash_for_seq(
        &[1, 2, 3, 4, 5, 6, 7, 8],
        4,
        BlockHashOptions {
            cache_namespace: Some("tenant-a"),
            ..Default::default()
        },
    );

    assert_eq!(normalized.block_hashes, public_blocks);
    assert_ne!(
        normalized.sequence_hashes,
        compute_seq_hash_for_block(&public_blocks)
    );
}

#[test]
fn disabled_kv_reuse_keeps_public_indexer_hashes_and_randomizes_tracking() {
    let config = test_config();
    let context = tracking_hash_context(&config).unwrap();
    let request: PromptRequest = serde_json::from_value(serde_json::json!({
        "token_ids": [1, 2, 3, 4, 5, 6, 7, 8]
    }))
    .unwrap();
    let normalize = || normalize_with(&request, &context, false).unwrap();

    let first = normalize();
    let second = normalize();
    let public_blocks =
        compute_block_hash_for_seq(&[1, 2, 3, 4, 5, 6, 7, 8], 4, BlockHashOptions::default());

    assert_eq!(first.block_hashes, public_blocks);
    assert_eq!(second.block_hashes, public_blocks);
    assert_ne!(first.sequence_hashes, second.sequence_hashes);
}

#[test]
fn keyed_reservation_hashes_directly_from_tokens() {
    let mut key_file = NamedTempFile::new().unwrap();
    key_file.write_all(&[0x47; 32]).unwrap();
    let config = crate::config::KvRouterConfig {
        router_tracking_hash: dynamo_scheduler::TrackingHashAlgorithm::KeyedXxh3V1,
        router_tracking_key_file: Some(key_file.path().to_path_buf()),
        router_tracking_key_id: Some("2026-01".to_string()),
        ..test_config()
    };
    let context = tracking_hash_context(&config).unwrap();
    let request: PromptRequest = serde_json::from_value(serde_json::json!({
        "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
        "cache_salt": "tenant-a"
    }))
    .unwrap();
    let scope = TrackingHashScope {
        partition: RoutingPartitionRef::new("model", "default"),
        block_size: 4,
    };

    let normalized = request
        .view()
        .normalize_for_reservation(
            0,
            TrackingHashInput {
                context: &context,
                scope,
                assume_kv_reuse: true,
            },
        )
        .unwrap();
    let expected = context.compute_sequence_hashes_for_tracking(
        scope,
        &[1, 2, 3, 4, 5, 6, 7, 8],
        BlockHashOptions {
            cache_namespace: Some("tenant-a"),
            ..Default::default()
        },
        true,
        None,
    );

    assert_eq!(normalized.sequence_hashes, expected);
    assert_eq!(normalized.isl_tokens, 8);
}

#[test]
fn keyed_hash_only_inputs_remain_trusted_for_selection_and_reservation() {
    let mut key_file = NamedTempFile::new().unwrap();
    key_file.write_all(&[0x59; 32]).unwrap();
    let config = crate::config::KvRouterConfig {
        router_tracking_hash: dynamo_scheduler::TrackingHashAlgorithm::KeyedXxh3V1,
        router_tracking_key_file: Some(key_file.path().to_path_buf()),
        router_tracking_key_id: Some("2026-01".to_string()),
        ..test_config()
    };
    let context = tracking_hash_context(&config).unwrap();
    let request: PromptRequest = serde_json::from_value(serde_json::json!({
        "block_hashes": [11, 29],
        "sequence_hashes": [-1, 7],
        "isl_tokens": 8
    }))
    .unwrap();
    let scope = TrackingHashScope {
        partition: RoutingPartitionRef::new("model", "default"),
        block_size: 4,
    };

    let selection = normalize_with(&request, &context, true).unwrap();
    let reservation = request
        .view()
        .normalize_for_reservation(
            0,
            TrackingHashInput {
                context: &context,
                scope,
                assume_kv_reuse: true,
            },
        )
        .unwrap();

    assert_eq!(
        selection.block_hashes,
        vec![
            dynamo_kv_hashing::LocalBlockHash(11),
            dynamo_kv_hashing::LocalBlockHash(29)
        ]
    );
    assert_eq!(selection.sequence_hashes, vec![u64::MAX, 7]);
    assert_eq!(reservation.sequence_hashes, vec![u64::MAX, 7]);
    assert_eq!(reservation.isl_tokens, 8);
}

#[test]
fn randomized_reservation_uses_canonical_complete_block_count() {
    let config = test_config();
    let context = tracking_hash_context(&config).unwrap();
    let cases = [
        (Vec::new(), 0, 0),
        (vec![1, 2, 3], 0, 0),
        (vec![1, 2, 3, 4], 0, 1),
        (vec![1, 2, 3, 4], 1, 0),
        (vec![1, 2, 3, 4, 5], 1, 1),
        (vec![1, 2, 3, 4, 5, 6, 7, 8], 1, 1),
        (vec![1, 2, 3, 4, 5, 6, 7, 8, 9], 1, 2),
        (vec![1, 2, 3, 4, 5], 2, 0),
        (vec![1, 2, 3, 4, 5, 6], 2, 1),
        (vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 2, 2),
    ];

    for (token_ids, lookahead_tokens, expected_blocks) in cases {
        let request: PromptRequest = serde_json::from_value(serde_json::json!({
            "token_ids": token_ids,
            "lookahead_tokens": lookahead_tokens
        }))
        .unwrap();
        let normalized = request
            .view()
            .normalize_for_reservation(
                0,
                TrackingHashInput {
                    context: &context,
                    scope: TrackingHashScope {
                        partition: RoutingPartitionRef::new("model", "default"),
                        block_size: 4,
                    },
                    assume_kv_reuse: false,
                },
            )
            .unwrap();

        assert_eq!(normalized.sequence_hashes.len(), expected_blocks);
    }
}

#[test]
fn overlap_scores_response_includes_raw_tier_fields() {
    let worker = WorkerWithDpRank::new(1, 0);
    let idle_worker = WorkerWithDpRank::new(2, 0);
    let mut device_scores = OverlapScores::new();
    device_scores.scores.insert(worker, 2);
    device_scores.frequencies = vec![1, 1];
    let mut host = LowerTierMatchDetails::default();
    host.hits.insert(worker, 1);
    let mut tiered = TieredMatchDetails {
        device: MatchDetails {
            overlap_scores: device_scores,
            last_matched_hashes: Default::default(),
            kv_transfer_candidates: None,
        },
        lower_tier: Default::default(),
    };
    tiered.lower_tier.insert(StorageTier::HostPinned, host);

    let response =
        build_overlap_scores_response(&tiered, 4, 2, [worker, idle_worker], false, None, None);

    assert_eq!(response.workers.len(), 2);
    let selected = response
        .workers
        .iter()
        .find(|row| row.worker_id == 1)
        .expect("worker row");
    assert_eq!(selected.device_blocks, 2);
    assert_eq!(selected.host_pinned_blocks, 3);
    assert_eq!(selected.disk_blocks, 3);
    assert_eq!(selected.host_pinned_extension_blocks, 1);
    assert_eq!(selected.shared_beyond_device_blocks, None);
    assert!(!response.shared_cache.enabled);
}

#[tokio::test]
async fn ready_and_select_report_not_ready_without_schedulable_workers() {
    let app = app();
    let ready_response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/ready")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ready_response.status(), StatusCode::SERVICE_UNAVAILABLE);

    let select_response = post(
        app,
        "/select",
        r#"{"model_name":"model","token_ids":[1,2,3,4],"selection_id":"s1"}"#,
    )
    .await;
    assert_eq!(select_response.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn incomplete_worker_is_accepted_but_not_schedulable() {
    let mut config = test_config();
    config.router_queue_threshold = Some(1.0);
    let service = Arc::new(SelectionService::new_local_for_test(config, 1));
    let app = create_router(Arc::new(AppState { service }));

    let response = post(
        app.clone(),
        "/workers",
        r#"{"worker_id":1,"model_name":"model","endpoint":"http://worker-1:8000","block_size":4}"#,
    )
    .await;
    assert_eq!(response.status(), StatusCode::CREATED);
    let body = response_json(response).await;
    assert_eq!(body["lifecycle"], "incomplete");
    assert!(
        body["not_schedulable_reasons"][0]
            .as_str()
            .unwrap()
            .contains("max_num_batched_tokens")
    );

    let select_response = post(
        app,
        "/select",
        r#"{"model_name":"model","token_ids":[1,2,3,4]}"#,
    )
    .await;
    assert_eq!(select_response.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn threshold_free_policy_does_not_require_max_num_batched_tokens() {
    let policy_file = tempfile::NamedTempFile::new().expect("create policy file");
    std::fs::write(
        policy_file.path(),
        r#"
policy_classes:
  - name: standard
    quantum: 1
"#,
    )
    .expect("write policy file");

    let mut config = test_config();
    config.router_policy_config = Some(policy_file.path().to_string_lossy().into_owned());
    let service = Arc::new(SelectionService::new_local_for_test(config, 1));
    let app = create_router(Arc::new(AppState { service }));

    let response = register_worker(app, None).await;
    assert_eq!(response.status(), StatusCode::CREATED);
    assert_eq!(response_json(response).await["lifecycle"], "schedulable");
}

#[tokio::test]
async fn select_echoes_selection_id_and_does_not_book_load() {
    let app = app();
    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );

    let response = post(
        app.clone(),
        "/select",
        r#"{"model_name":"model","token_ids":[1,2,3,4],"selection_id":"sel-a"}"#,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["selection_id"], "sel-a");
    assert_eq!(body["routing_group"], "default");
    assert!(body.get("tenant_id").is_none());
    assert_eq!(body["worker_id"], 1);
    assert_eq!(body["effective_prefill_tokens"], 4);
    assert_eq!(body["overlap"]["longest_matched"], 0);
    assert_eq!(body["overlap"]["dp"]["0"], 0);
    assert!(body.get("cached_tokens").is_none());
    assert!(body.get("effective_overlap_blocks").is_none());
    assert!(body.get("sequence_hashes").is_none());
    assert!(body.get("isl_tokens").is_none());
    assert!(body.get("track_prefill_tokens").is_none());

    let loads_response = app
        .oneshot(
            Request::builder()
                .uri("/loads")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(loads_response.status(), StatusCode::OK);
    let loads = response_json(loads_response).await;
    assert_eq!(loads[0]["loads"][0]["active_requests"], 0);
}

#[tokio::test]
async fn loads_reports_request_age_only_while_a_request_is_active() {
    async fn loads(app: Router) -> serde_json::Value {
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
        response_json(response).await
    }
    let app = app();
    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );
    let idle = loads(app.clone()).await;
    assert_eq!(idle[0]["expired_requests"], 0);
    assert!(idle[0]["loads"][0].get("oldest_request_age_secs").is_none());

    let reserved = post(
        app.clone(),
        "/select_and_reserve",
        r#"{"model_name":"model","token_ids":[1,2,3,4],"selection_id":"req-1"}"#,
    )
    .await;
    assert_eq!(reserved.status(), StatusCode::OK);
    let active = loads(app.clone()).await;
    assert_eq!(active[0]["loads"][0]["active_requests"], 1);
    assert!(active[0]["loads"][0]["oldest_request_age_secs"].is_u64());

    let freed = app
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/reservations/req-1")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(freed.status(), StatusCode::OK);
    let idle = loads(app).await;
    assert_eq!(idle[0]["loads"][0]["active_requests"], 0);
    assert!(idle[0]["loads"][0].get("oldest_request_age_secs").is_none());
}

#[tokio::test]
async fn overlap_scores_returns_all_schedulable_worker_ranks() {
    let app = app();
    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );
    let response = post(
        app.clone(),
        "/workers",
        r#"{
            "worker_id": 2,
            "model_name": "model",
            "endpoint": "http://worker-2:8000",
            "block_size": 4,
            "data_parallel_start_rank": 2,
            "data_parallel_size": 2
        }"#,
    )
    .await;
    assert_eq!(response.status(), StatusCode::CREATED);

    let response = post(
        app,
        "/overlap_scores",
        r#"{"model_name":"model","token_ids":[1,2,3,4]}"#,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["num_blocks"], 1);
    let workers = body["workers"].as_array().expect("workers array");
    let ids: Vec<_> = workers
        .iter()
        .map(|row| {
            (
                row["worker_id"].as_u64().unwrap(),
                row["dp_rank"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(ids, vec![(1, 0), (2, 2), (2, 3)]);
    assert_eq!(workers[0]["host_pinned_blocks"], 0);
    assert_eq!(workers[0]["disk_blocks"], 0);
    assert_eq!(body["shared_cache"]["enabled"], false);
}

#[tokio::test]
async fn select_and_reserve_books_and_duplicate_reservation_conflicts() {
    let app = app();
    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );

    let response = post(
        app.clone(),
        "/select_and_reserve",
        r#"{"model_name":"model","token_ids":[1,2,3,4],"selection_id":"res-a"}"#,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["selection_id"], "res-a");
    assert_eq!(body["effective_prefill_tokens"], 4);
    assert_eq!(body["isl_tokens"], 4);
    assert_eq!(body["track_prefill_tokens"], true);
    let block_hashes = compute_block_hash_for_seq(&[1, 2, 3, 4], 4, BlockHashOptions::default());
    let expected_sequence_hashes: Vec<i64> = compute_seq_hash_for_block(&block_hashes)
        .iter()
        .map(|hash| *hash as i64)
        .collect();
    assert_eq!(
        body["sequence_hashes"],
        serde_json::json!(expected_sequence_hashes)
    );

    let loads_response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/loads")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let loads = response_json(loads_response).await;
    assert_eq!(loads[0]["loads"][0]["potential_prefill_tokens"], 4);

    let duplicate = post(
        app.clone(),
        "/select_and_reserve",
        r#"{"model_name":"model","token_ids":[1,2,3,4],"selection_id":"res-a"}"#,
    )
    .await;
    assert_eq!(duplicate.status(), StatusCode::CONFLICT);

    let free = app
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/reservations/res-a")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(free.status(), StatusCode::OK);
}

#[tokio::test]
async fn explicit_replay_preserves_disabled_prefill_tracking() {
    let source = app();
    let peer = app();
    for app in [source.clone(), peer.clone()] {
        assert_eq!(
            register_worker(app, None).await.status(),
            StatusCode::CREATED
        );
    }

    let response = post(
        source.clone(),
        "/select_and_reserve",
        r#"{"model_name":"model","token_ids":[1,2,3,4],"selection_id":"replicated","router_config_override":{"track_prefill_tokens":false}}"#,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let selected = response_json(response).await;
    assert_eq!(selected["track_prefill_tokens"], false);

    let reservation = serde_json::json!({
        "model_name": "model",
        "selection_id": "replicated",
        "worker_id": selected["worker_id"],
        "dp_rank": selected["dp_rank"],
        "sequence_hashes": selected["sequence_hashes"],
        "isl_tokens": selected["isl_tokens"],
        "effective_prefill_tokens": selected["effective_prefill_tokens"],
        "track_prefill_tokens": selected["track_prefill_tokens"]
    });
    let response = post(peer.clone(), "/reservations", &reservation.to_string()).await;
    assert_eq!(response.status(), StatusCode::CREATED);

    for app in [source, peer] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/loads")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let loads = response_json(response).await;
        assert_eq!(loads[0]["loads"][0]["active_requests"], 1);
        assert_eq!(loads[0]["loads"][0]["potential_prefill_tokens"], 0);
        assert_eq!(loads[0]["loads"][0]["potential_decode_blocks"], 1);

        let response = post(
            app,
            "/potential_loads",
            r#"{"model_name":"model","token_ids":[1,2,3,4],"router_config_override":{"track_prefill_tokens":false}}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let potential = response_json(response).await;
        assert_eq!(potential[0]["potential_decode_blocks"], 1);
    }
}

#[tokio::test]
async fn standalone_policy_classes_apply_header_thresholds_and_structured_rejection() {
    let policy_file = tempfile::NamedTempFile::new().expect("create policy file");
    std::fs::write(
        policy_file.path(),
        r#"
default_policy_class: latency
policy_classes:
  - name: latency
    queue_policy: fcfs
    quantum: 1
    prefill_busy_threshold: 0
    request_queue_limit_per_worker: 0
  - name: batch
    queue_policy: wspt
    quantum: 4
    prefill_busy_threshold: 1024
"#,
    )
    .expect("write policy file");

    let mut config = test_config();
    config.router_policy_config = Some(policy_file.path().to_string_lossy().into_owned());
    let service = Arc::new(SelectionService::new_local_for_test(config, 1));
    let app = create_router(Arc::new(AppState { service }));

    assert_eq!(
        register_worker(app.clone(), Some(4)).await.status(),
        StatusCode::CREATED
    );

    let reserved = post_with_policy_class(
        app.clone(),
        "/select_and_reserve",
        r#"{"model_name":"model","token_ids":[1,2,3,4],"selection_id":"latency-active"}"#,
        Some("latency"),
    )
    .await;
    assert_eq!(reserved.status(), StatusCode::OK);

    let batch = post_with_policy_class(
        app.clone(),
        "/select",
        r#"{"model_name":"model","token_ids":[5,6,7,8]}"#,
        Some("batch"),
    )
    .await;
    assert_eq!(batch.status(), StatusCode::OK);

    let rejected = post_with_policy_class(
        app,
        "/select",
        r#"{"model_name":"model","token_ids":[9,10,11,12]}"#,
        Some("latency"),
    )
    .await;
    assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
    let body = response_json(rejected).await;
    assert_eq!(body["details"]["policy_class"], "latency");
    assert_eq!(body["details"]["limit_kind"], "requests");
    assert_eq!(body["details"]["current"], 0);
    assert_eq!(body["details"]["limit"], 0);
}

#[tokio::test]
async fn output_block_endpoint_updates_reserved_load() {
    let app = app();
    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );

    let response = post(
        app.clone(),
        "/select_and_reserve",
        r#"{"model_name":"model","token_ids":[1,2,3,4],"selection_id":"res-output"}"#,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);

    let loads_before = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/loads")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let before = response_json(loads_before).await;
    let before_blocks = before[0]["loads"][0]["potential_decode_blocks"]
        .as_u64()
        .unwrap();

    let response = post(
        app.clone(),
        "/reservations/res-output/output_block",
        r#"{}"#,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);

    let invalid = post(
        app.clone(),
        "/reservations/res-output/output_block",
        r#"{"decay_fraction":1.5}"#,
    )
    .await;
    assert_eq!(invalid.status(), StatusCode::BAD_REQUEST);

    let loads_after = app
        .oneshot(
            Request::builder()
                .uri("/loads")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let after = response_json(loads_after).await;
    let after_blocks = after[0]["loads"][0]["potential_decode_blocks"]
        .as_u64()
        .unwrap();
    assert_eq!(after_blocks, before_blocks + 1);
}

#[tokio::test]
async fn explicit_reservation_books_after_select() {
    let app = app();
    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );

    let select_response = post(
        app.clone(),
        "/select",
        r#"{"model_name":"model","token_ids":[1,2,3,4]}"#,
    )
    .await;
    assert_eq!(select_response.status(), StatusCode::OK);
    let selected = response_json(select_response).await;

    let reservation = serde_json::json!({
        "model_name": "model",
        "selection_id": "res-b",
        "worker_id": selected["worker_id"],
        "dp_rank": selected["dp_rank"],
        "sequence_hashes": [1],
        "isl_tokens": 4,
        "effective_prefill_tokens": selected["effective_prefill_tokens"]
    });
    let reserve_response = post(app.clone(), "/reservations", &reservation.to_string()).await;
    assert_eq!(reserve_response.status(), StatusCode::CREATED);

    let loads_response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/loads")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let loads = response_json(loads_response).await;
    assert_eq!(loads[0]["loads"][0]["potential_prefill_tokens"], 4);

    let prefill_response = post(app, "/reservations/res-b/prefill_complete", "{}").await;
    assert_eq!(prefill_response.status(), StatusCode::OK);
}

#[tokio::test]
async fn explicit_reservation_rejects_effective_prefill_above_isl() {
    let app = app();
    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );
    let reservation = serde_json::json!({
        "model_name": "model",
        "selection_id": "res-too-large",
        "worker_id": 1,
        "sequence_hashes": [1],
        "isl_tokens": 4,
        "effective_prefill_tokens": 5
    });

    let response = post(app, "/reservations", &reservation.to_string()).await;

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(
        response_json(response).await["error"]
            .as_str()
            .unwrap()
            .contains("must not exceed isl_tokens")
    );
}

#[tokio::test]
async fn explicit_reservation_rejects_unschedulable_worker() {
    let app = app();
    let incomplete = post(
        app.clone(),
        "/workers",
        r#"{"worker_id":1,"model_name":"model","block_size":4}"#,
    )
    .await;
    assert_eq!(incomplete.status(), StatusCode::CREATED);
    assert_eq!(response_json(incomplete).await["lifecycle"], "incomplete");
    assert_eq!(
        register_worker_id(app.clone(), 2, None).await.status(),
        StatusCode::CREATED
    );

    let reservation = serde_json::json!({
        "model_name": "model",
        "selection_id": "res-unschedulable",
        "worker_id": 1,
        "sequence_hashes": [1],
        "isl_tokens": 4
    });
    let reserve_response = post(app, "/reservations", &reservation.to_string()).await;
    assert_eq!(reserve_response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn cached_reservation_books_from_select() {
    let app = app();
    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );

    // `select` records the chosen worker + normalized prompt under selection_id.
    let select_response = post(
        app.clone(),
        "/select",
        r#"{"model_name":"model","selection_id":"sel-1","token_ids":[1,2,3,4]}"#,
    )
    .await;
    assert_eq!(select_response.status(), StatusCode::OK);
    let selected = response_json(select_response).await;
    assert_eq!(selected["effective_prefill_tokens"], 4);

    // `create_reservation` replays and books under selection_id: no worker_id,
    // no token_ids.
    let reserve_response = post(
        app.clone(),
        "/reservations",
        r#"{"model_name":"model","selection_id":"sel-1"}"#,
    )
    .await;
    assert_eq!(reserve_response.status(), StatusCode::CREATED);
    let reservation = response_json(reserve_response).await;
    assert_eq!(reservation["selection_id"], "sel-1");
    assert_eq!(reservation["worker_id"], selected["worker_id"]);
    assert_eq!(reservation["dp_rank"], selected["dp_rank"]);

    // The booking actually landed: potential prefill load reflects the prompt.
    let loads_response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/loads")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let loads = response_json(loads_response).await;
    assert_eq!(loads[0]["loads"][0]["potential_prefill_tokens"], 4);

    // Lifecycle endpoints work for a cache-booked reservation.
    let prefill_response = post(app.clone(), "/reservations/sel-1/prefill_complete", "{}").await;
    assert_eq!(prefill_response.status(), StatusCode::OK);

    // The cached entry is single-use: a second replay finds nothing.
    let replay = post(
        app,
        "/reservations",
        r#"{"model_name":"model","selection_id":"sel-1"}"#,
    )
    .await;
    assert_eq!(replay.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn reservation_requires_selection_id() {
    let app = app();
    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );

    // selection_id is the single booking id and is always required, even for
    // the explicit worker_id form.
    let response = post(
        app,
        "/reservations",
        r#"{"model_name":"model","worker_id":1}"#,
    )
    .await;
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert!(
        response_json(response).await["error"]
            .as_str()
            .unwrap()
            .contains("selection_id")
    );
}

#[tokio::test]
async fn cached_reservation_ignores_request_overrides() {
    let app = app();
    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );
    let select_response = post(
        app.clone(),
        "/select",
        r#"{"model_name":"model","selection_id":"req-1","token_ids":[1,2,3,4]}"#,
    )
    .await;
    assert_eq!(select_response.status(), StatusCode::OK);

    // A request-side effective_prefill_tokens override is
    // ignored in favor of the value captured by `select`.
    let response = post(
        app.clone(),
        "/reservations",
        r#"{"model_name":"model","selection_id":"req-1","effective_prefill_tokens":5}"#,
    )
    .await;
    assert_eq!(response.status(), StatusCode::CREATED);

    let loads_response = app
        .oneshot(
            Request::builder()
                .uri("/loads")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let loads = response_json(loads_response).await;
    assert_eq!(loads[0]["loads"][0]["potential_prefill_tokens"], 4);
}

#[tokio::test]
async fn cached_reservation_needs_matching_model() {
    let app = app();
    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );
    let select_response = post(
        app.clone(),
        "/select",
        r#"{"model_name":"model","selection_id":"req-1","token_ids":[1,2,3,4]}"#,
    )
    .await;
    assert_eq!(select_response.status(), StatusCode::OK);

    // A different model is a plain miss...
    let mismatch = post(
        app.clone(),
        "/reservations",
        r#"{"model_name":"other","selection_id":"req-1"}"#,
    )
    .await;
    assert_eq!(mismatch.status(), StatusCode::NOT_FOUND);

    // ...and does not consume the entry: the matching model still books.
    let matched = post(
        app,
        "/reservations",
        r#"{"model_name":"model","selection_id":"req-1"}"#,
    )
    .await;
    assert_eq!(matched.status(), StatusCode::CREATED);
}

#[tokio::test]
async fn failed_cached_booking_is_retryable() {
    let app = app();
    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );
    let select_response = post(
        app.clone(),
        "/select",
        r#"{"model_name":"model","selection_id":"req-1","token_ids":[1,2,3,4]}"#,
    )
    .await;
    assert_eq!(select_response.status(), StatusCode::OK);

    // The only worker goes away before the booking.
    let deleted = app
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/workers/1")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(deleted.status().is_success());

    // The booking fails with the real error, not a missing-selection 404...
    let failed = post(
        app.clone(),
        "/reservations",
        r#"{"model_name":"model","selection_id":"req-1"}"#,
    )
    .await;
    assert_eq!(failed.status(), StatusCode::SERVICE_UNAVAILABLE);

    // ...and preserves the pending selection: once a worker is back, the same
    // minimal call books without re-sending the prompt.
    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );
    let retried = post(
        app,
        "/reservations",
        r#"{"model_name":"model","selection_id":"req-1"}"#,
    )
    .await;
    assert_eq!(retried.status(), StatusCode::CREATED);
}

#[tokio::test]
async fn cached_booking_retryable_after_scheduler_conflict() {
    let app = app();
    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );
    let select_response = post(
        app.clone(),
        "/select",
        r#"{"model_name":"model","selection_id":"sel-1","token_ids":[1,2,3,4]}"#,
    )
    .await;
    assert_eq!(select_response.status(), StatusCode::OK);

    // Occupy the scheduler id "sel-1" with an atomic select_and_reserve, which
    // does not touch the cache, so replaying the cached "sel-1" collides there.
    let occupy = post(
        app.clone(),
        "/select_and_reserve",
        r#"{"model_name":"model","selection_id":"sel-1","token_ids":[1,2,3,4]}"#,
    )
    .await;
    assert_eq!(occupy.status(), StatusCode::OK);

    // Replaying "sel-1" fails at the scheduler with a duplicate conflict.
    let conflict = post(
        app.clone(),
        "/reservations",
        r#"{"model_name":"model","selection_id":"sel-1"}"#,
    )
    .await;
    assert_eq!(conflict.status(), StatusCode::CONFLICT);

    // The booking never landed, so the selection survives. Freeing the occupant
    // lets the same replay book without re-sending the prompt.
    let free = app
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/reservations/sel-1")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(free.status().is_success());

    let retried = post(
        app,
        "/reservations",
        r#"{"model_name":"model","selection_id":"sel-1"}"#,
    )
    .await;
    assert_eq!(retried.status(), StatusCode::CREATED);
}

#[tokio::test]
async fn cached_reservation_rejects_stale_dp_rank() {
    let app = app();
    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );
    // `select` caches (worker 1, dp_rank 0).
    let select_response = post(
        app.clone(),
        "/select",
        r#"{"model_name":"model","selection_id":"req-1","token_ids":[1,2,3,4]}"#,
    )
    .await;
    assert_eq!(select_response.status(), StatusCode::OK);

    // Move the worker's DP range so the cached rank 0 is no longer valid.
    assert!(
        patch(
            app.clone(),
            "/workers/1",
            r#"{"data_parallel_start_rank":1,"data_parallel_size":1}"#,
        )
        .await
        .status()
        .is_success()
    );
    // The stale rank is rejected, not silently booked against a recreated rank.
    let stale = post(
        app.clone(),
        "/reservations",
        r#"{"model_name":"model","selection_id":"req-1"}"#,
    )
    .await;
    assert_eq!(stale.status(), StatusCode::NOT_FOUND);

    // Restoring the rank re-inserts the pending selection: the same replay books.
    assert!(
        patch(
            app.clone(),
            "/workers/1",
            r#"{"data_parallel_start_rank":0,"data_parallel_size":1}"#,
        )
        .await
        .status()
        .is_success()
    );
    let retried = post(
        app,
        "/reservations",
        r#"{"model_name":"model","selection_id":"req-1"}"#,
    )
    .await;
    assert_eq!(retried.status(), StatusCode::CREATED);
}

#[tokio::test]
async fn explicit_reservation_discards_cached_selection() {
    let app = app();
    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );
    let select_response = post(
        app.clone(),
        "/select",
        r#"{"model_name":"model","selection_id":"req-1","token_ids":[1,2,3,4]}"#,
    )
    .await;
    assert_eq!(select_response.status(), StatusCode::OK);

    // An explicit booking (worker_id) for the same selection_id supersedes the
    // cached selection...
    let explicit = post(
        app.clone(),
        "/reservations",
        r#"{"model_name":"model","selection_id":"req-1","worker_id":1,"sequence_hashes":[1],"isl_tokens":4}"#,
    )
    .await;
    assert_eq!(explicit.status(), StatusCode::CREATED);

    // ...and discards it: a later replay cannot book stale state.
    let replay = post(
        app,
        "/reservations",
        r#"{"model_name":"model","selection_id":"req-1"}"#,
    )
    .await;
    assert_eq!(replay.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn cached_booking_honors_prefill_tracking() {
    let config = crate::config::KvRouterConfig {
        router_track_prefill_tokens: false,
        ..test_config()
    };
    let service = Arc::new(SelectionService::new_local_for_test(config, 1));
    let app = create_router(Arc::new(AppState { service }));

    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );
    let select_response = post(
        app.clone(),
        "/select",
        r#"{"model_name":"model","selection_id":"req-1","token_ids":[1,2,3,4]}"#,
    )
    .await;
    assert_eq!(select_response.status(), StatusCode::OK);

    let reserve_response = post(
        app.clone(),
        "/reservations",
        r#"{"model_name":"model","selection_id":"req-1"}"#,
    )
    .await;
    assert_eq!(reserve_response.status(), StatusCode::CREATED);

    // With tracking disabled, the cached booking adds no prefill load,
    // matching explicit and select-booked reservations under this config.
    let loads_response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/loads")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let loads = response_json(loads_response).await;
    assert_eq!(loads[0]["loads"][0]["potential_prefill_tokens"], 0);

    // A select-time override is captured and replayed: this booking tracks
    // prefill load despite the config default. A distinct prompt keeps the
    // approximate indexer (populated by req-1's booking) from crediting it.
    let select_response = post(
        app.clone(),
        "/select",
        r#"{"model_name":"model","selection_id":"req-2","token_ids":[5,6,7,8],"router_config_override":{"track_prefill_tokens":true}}"#,
    )
    .await;
    assert_eq!(select_response.status(), StatusCode::OK);
    let reserve_response = post(
        app.clone(),
        "/reservations",
        r#"{"model_name":"model","selection_id":"req-2"}"#,
    )
    .await;
    assert_eq!(reserve_response.status(), StatusCode::CREATED);

    let loads_response = app
        .oneshot(
            Request::builder()
                .uri("/loads")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let loads = response_json(loads_response).await;
    assert_eq!(loads[0]["loads"][0]["potential_prefill_tokens"], 4);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn selector_replica_sync_propagates_request_lifecycle() {
    let port_a = reserve_tcp_port();
    let port_b = reserve_tcp_port();
    let config_a = SelectionServiceConfig {
        port: 8092,
        threads: 1,
        indexer_peers: Vec::new(),
        session_affinity_ttl: None,
        replica_sync_port: Some(port_a),
        replica_sync_peers: Vec::new(),
        kv_router_config: test_config(),
        selection_cache: SelectionCacheConfig::default(),
    };
    let service_a = Arc::new(
        config_a
            .service_builder(
                dynamo_router_protocol::WorkerType::Aggregated,
                RouterPluginRegistry::default().with_default_factory(Arc::new(|context| {
                    dynamo_worker_selection::WorkerSelectionPolicy::reference(
                        context.selection_config().clone(),
                        context.worker_type().default_selector_label(),
                    )
                })),
            )
            .build()
            .await
            .unwrap(),
    );
    let service_b = Arc::new(
        SelectionServiceBuilder::new(
            test_config(),
            dynamo_router_protocol::WorkerType::Aggregated,
            RouterPluginRegistry::default().with_default_factory(Arc::new(|context| {
                dynamo_worker_selection::WorkerSelectionPolicy::reference(
                    context.selection_config().clone(),
                    context.worker_type().default_selector_label(),
                )
            })),
        )
        .indexer_threads(1)
        .replica_sync(port_b, Vec::new())
        .build()
        .await
        .unwrap(),
    );
    service_b
        .register_replica_peer(format!("tcp://127.0.0.1:{port_a}"))
        .await
        .unwrap();

    let app_a = create_router(Arc::new(AppState {
        service: Arc::clone(&service_a),
    }));
    assert_eq!(
        register_worker(app_a.clone(), None).await.status(),
        StatusCode::CREATED
    );
    let worker: WorkerRequest = serde_json::from_value(serde_json::json!({
        "worker_id": 1,
        "model_name": "model",
        "endpoint": "http://worker-1:8000",
        "block_size": 4
    }))
    .unwrap();
    service_b.upsert_worker(worker).await.unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;

    let response = post(
        app_a.clone(),
        "/select_and_reserve",
        r#"{"model_name":"model","token_ids":[1,2,3,4],"selection_id":"replicated"}"#,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    wait_for_service_load(&service_b, 1, 1, 4).await;

    let response = post(
        app_a.clone(),
        "/reservations/replicated/prefill_complete",
        "{}",
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    wait_for_service_load(&service_b, 1, 1, 0).await;

    let response = app_a
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/reservations/replicated")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    wait_for_service_load(&service_b, 0, 0, 0).await;

    service_a.shutdown().await;
    service_b.shutdown().await;
}

async fn mesh_service(port: u16) -> SelectionService {
    SelectionServiceBuilder::new(
        test_config(),
        dynamo_router_protocol::WorkerType::Aggregated,
        RouterPluginRegistry::default().with_default_factory(Arc::new(|context| {
            dynamo_worker_selection::WorkerSelectionPolicy::reference(
                context.selection_config().clone(),
                context.worker_type().default_selector_label(),
            )
        })),
    )
    .indexer_threads(1)
    .replica_sync(port, Vec::new())
    .build()
    .await
    .unwrap()
}

fn service_load(service: &SelectionService) -> (usize, usize, usize) {
    let loads = service.loads(Some("model"), Some("default"));
    let load = &loads[0].loads[0];
    (
        load.active_requests,
        load.potential_decode_blocks,
        load.potential_prefill_tokens,
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn worker_events_release_peer_load_after_router_shutdown() {
    let port_a = reserve_tcp_port();
    let service_a = mesh_service(port_a).await;
    let service_b = mesh_service(reserve_tcp_port()).await;
    service_b
        .register_replica_peer(format!("tcp://127.0.0.1:{port_a}"))
        .await
        .unwrap();
    let worker_id = 1;
    let mut worker = WorkerSequenceEventPublisher::new(
        "tcp://127.0.0.1:*",
        "model".to_string(),
        "default".to_string(),
        WorkerWithDpRank::new(worker_id, 0),
    )
    .unwrap();
    for service in [&service_a, &service_b] {
        let worker_record: WorkerRequest = serde_json::from_value(serde_json::json!({
            "worker_id": worker_id,
            "model_name": "model",
            "endpoint": "http://worker-1:8000",
            "block_size": 4
        }))
        .unwrap();
        service.upsert_worker(worker_record).await.unwrap();
        assert!(
            service
                .register_worker_publisher(worker.endpoint().to_string())
                .await
                .unwrap()
        );
    }
    // Distinct prompts, so neither reuses a recorded routing decision.
    let reserve = |selection_id: &str, token_ids: [u32; 4]| -> SelectAndReserveRequest {
        serde_json::from_value(serde_json::json!({
            "model_name": "model",
            "token_ids": token_ids,
            "selection_id": selection_id,
        }))
        .unwrap()
    };

    // Subscriptions connect asynchronously: resend the free until both apply it.
    service_a
        .select_and_reserve(reserve("warmup", [1, 2, 3, 4]))
        .await
        .unwrap();
    wait_for_service_load(&service_b, 1, 1, 4).await;
    tokio::time::timeout(Duration::from_secs(5), async {
        while service_load(&service_a) != (0, 0, 0) || service_load(&service_b) != (0, 0, 0) {
            worker.free("warmup").unwrap();
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("worker free never reached both selectors");

    service_a
        .select_and_reserve(reserve("target", [5, 6, 7, 8]))
        .await
        .unwrap();
    wait_for_service_load(&service_b, 1, 1, 4).await;
    service_a.shutdown().await;
    drop(service_a);

    worker.mark_prefill_completed("target").unwrap();
    wait_for_service_load(&service_b, 1, 1, 0).await;
    worker.free("target").unwrap();
    wait_for_service_load(&service_b, 0, 0, 0).await;
    service_b.shutdown().await;
}

async fn wait_for_service_load(
    service: &SelectionService,
    expected_requests: usize,
    expected_blocks: usize,
    expected_tokens: usize,
) {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let loads = service.loads(Some("model"), Some("default"));
            if let Some(load) = loads.first().and_then(|model| model.loads.first())
                && load.active_requests == expected_requests
                && load.potential_decode_blocks == expected_blocks
                && load.potential_prefill_tokens == expected_tokens
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
}

fn reserve_tcp_port() -> u16 {
    StdTcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

#[tokio::test]
async fn dump_exposes_compatible_indexer_snapshot() {
    let mut config = test_config();
    config.use_kv_events = true;
    let service = Arc::new(SelectionService::new_local_for_test(config, 1));
    let app = create_router(Arc::new(AppState { service }));

    let zmq_ctx = zmq::Context::new();
    let publisher = zmq_ctx.socket(zmq::PUB).unwrap();
    publisher.set_linger(0).unwrap();
    publisher.bind("tcp://127.0.0.1:*").unwrap();
    let zmq_endpoint = publisher.get_last_endpoint().unwrap().unwrap();

    let register = post(
        app.clone(),
        "/workers",
        &serde_json::json!({
            "worker_id": 7,
            "model_name": "model",
            "endpoint": "http://worker-7:8000",
            "block_size": 4,
            "kv_events_endpoints": { "0": zmq_endpoint },
            "engine_owned_mm_identity": true,
            "mm_request_cache_scope": true,
            "idempotent_stores": false,
        })
        .to_string(),
    )
    .await;
    assert_eq!(register.status(), StatusCode::CREATED);

    // Plain `/dump` and `?snapshot_encoding=bytes` emit `[u8]` integer arrays.
    for array_uri in ["/dump", "/dump?snapshot_encoding=bytes"] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(array_uri)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = response_json(response).await;
        assert_eq!(body["model:default"]["block_size"], 4);
        assert!(body["model:default"]["events"].is_array());
        let snap = &body["model:default"]["normalization_state"][0];
        assert_eq!(snap["worker_id"], 7);
        assert_eq!(snap["normalizer"]["version"], 2);
        assert!(snap["normalizer"]["state"].is_array());
        assert!(snap["dedup"].is_array());
    }

    // Opt-in `?snapshot_encoding=base64` emits compact base64 strings for both buffers.
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/dump?snapshot_encoding=base64")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = response_json(response).await;
    let snap = &body["model:default"]["normalization_state"][0];
    assert_eq!(snap["worker_id"], 7);
    assert_eq!(snap["normalizer"]["version"], 2);
    assert!(snap["normalizer"]["state"].is_string());
    assert!(snap["dedup"].is_string());

    let invalid = app
        .oneshot(
            Request::builder()
                .uri("/dump?snapshot_encoding=invalid")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(invalid.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn reconcile_rolls_back_partial_listener_registration() {
    let mut config = test_config();
    config.use_kv_events = true;
    let service = Arc::new(SelectionService::new_local_for_test(config, 1));
    let app = create_router(Arc::new(AppState { service }));

    let response = post(
        app.clone(),
        "/workers",
        r#"{
            "worker_id": 7,
            "model_name": "model",
            "endpoint": "http://worker-7:8000",
            "block_size": 4,
            "data_parallel_size": 2,
            "kv_events_endpoints": {
                "0": "tcp://127.0.0.1:5557",
                "1": "not-a-zmq-endpoint"
            }
        }"#,
    )
    .await;
    assert_eq!(response.status(), StatusCode::CREATED);
    let body = response_json(response).await;
    assert_eq!(body["lifecycle"], "incomplete");
    assert!(
        body["not_schedulable_reasons"][0]
            .as_str()
            .unwrap()
            .contains("reconciliation failed")
    );

    let response = app
        .oneshot(
            Request::builder()
                .method("PATCH")
                .uri("/workers/7")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{
                        "kv_events_endpoints": {
                            "0": "tcp://127.0.0.1:5557",
                            "1": "tcp://127.0.0.1:5558"
                        }
                    }"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = response_json(response).await;
    assert_eq!(body["lifecycle"], "schedulable");
}

#[tokio::test]
async fn hash_path_validation_returns_bad_request() {
    let app = app();
    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );

    let response = post(
        app,
        "/select",
        r#"{"model_name":"model","block_hashes":[1],"sequence_hashes":[1,2],"isl_tokens":4}"#,
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[test]
fn empty_raw_tokens_win_over_supplied_hashes() {
    let request: PromptRequest = serde_json::from_value(serde_json::json!({
        "token_ids": [],
        "block_hashes": [11, 12],
        "sequence_hashes": [21, 22],
        "isl_tokens": 8
    }))
    .unwrap();
    let normalized = normalize_prompt(&request);
    assert!(normalized.block_hashes.is_empty());
    assert_eq!(normalized.isl_tokens, 0);
}

#[tokio::test]
async fn select_accepts_empty_token_ids() {
    let app = app();
    assert_eq!(
        register_worker(app.clone(), None).await.status(),
        StatusCode::CREATED
    );

    for _ in 0..2 {
        let response = post(
            app.clone(),
            "/select",
            r#"{"model_name":"model","token_ids":[]}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
    }
}

#[tokio::test]
async fn register_rejects_oversized_dp_range() {
    let response = post(
        app(),
        "/workers",
        &serde_json::json!({
            "worker_id": 1,
            "model_name": "model",
            "endpoint": "http://worker-1:8000",
            "block_size": 4,
            "data_parallel_size": dynamo_slot_tracker::MAX_DATA_PARALLEL_RANKS_PER_WORKER + 1,
        })
        .to_string(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}
