// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end tests for live routing-policy reload, `GET /admin/policy-status`,
//! `POST /admin/policy-refresh`, Prometheus `policy_version` gauge, arrival
//! rule routing, sticky drain, and instant rollback on Global Frontend.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use dynamo_global_common::{
    CostFunctionConfig, NumericOp, PolicyCasConflict, PolicyVersion, PoolKey, Predicate,
    PutRoutingPolicyRequest, ReplicaPolicyStatus, RolloutId, RolloutPhase, RouterReplicaId,
    RoutingPolicy, RoutingPolicyDocument, RoutingPolicyResponse, RoutingRule, VirtualPoolBinding,
    VirtualPoolId,
};
use dynamo_global_discovery_client::GlobalDiscoveryClient;
use dynamo_global_frontend::{
    Failover, Metrics, PolicyController, PoolSnapshot, app_with_policy, serve,
};
use dynamo_global_router::affinity::{
    AffinityConfig, InMemoryAffinityStore, StoreBackedSessionAffinity,
};
use dynamo_global_router::{
    InFlightTracker, PolicySelector, Pool, PoolSignals, RoundRobinSelector,
};
use serde_json::json;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use url::Url;

/// Lightweight in-memory GDS `/routing-policy` endpoint for testing live
/// frontend policy convergence without extra crate dependencies.
struct TestGdsPolicyState {
    current: Mutex<RoutingPolicyResponse>,
}

impl Default for TestGdsPolicyState {
    fn default() -> Self {
        Self {
            current: Mutex::new(RoutingPolicyResponse::empty()),
        }
    }
}

async fn start_test_gds(
    state: Arc<TestGdsPolicyState>,
    shutdown: CancellationToken,
) -> GlobalDiscoveryClient {
    let router = Router::new()
        .route(
            "/routing-policy",
            get(|State(state): State<Arc<TestGdsPolicyState>>| async move {
                let resp = state.current.lock().unwrap().clone();
                Json(resp)
            })
            .put(
                |State(state): State<Arc<TestGdsPolicyState>>,
                 Json(req): Json<PutRoutingPolicyRequest>| async move {
                    if let Err(err) = req.validate() {
                        return (StatusCode::BAD_REQUEST, err.to_string()).into_response();
                    }
                    let mut guard = state.current.lock().unwrap();
                    if req.expected_version != guard.version {
                        let conflict = PolicyCasConflict {
                            expected_version: req.expected_version,
                            current_version: guard.version,
                        };
                        return (StatusCode::CONFLICT, Json(conflict)).into_response();
                    }
                    let next = guard.version.next().unwrap();
                    let resp = RoutingPolicyResponse {
                        version: next,
                        digest: Some(req.document.digest()),
                        document: Some(req.document),
                        updated_at_ms: Some(1_765_000_000_000 + next.as_u64() * 1000),
                        updated_by: req.updated_by,
                    };
                    *guard = resp.clone();
                    Json(resp).into_response()
                },
            ),
        )
        .with_state(state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(serve(listener, router, shutdown));
    GlobalDiscoveryClient::new(
        Url::parse(&format!("http://{addr}")).unwrap(),
        Duration::from_secs(5),
    )
    .unwrap()
}

/// Mock physical DGD backend that echoes its own `pool_label` in the JSON body.
async fn start_mock_dgd(label: &'static str, shutdown: CancellationToken) -> Url {
    let router = Router::new().route(
        "/v1/chat/completions",
        post(move || async move { Json(json!({ "served_by": label })) }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(serve(listener, router, shutdown));
    Url::parse(&format!("http://{addr}")).unwrap()
}

struct TestReplica {
    base_url: String,
}

async fn start_frontend_replica(
    replica_id: &str,
    gds: GlobalDiscoveryClient,
    pools: Vec<Pool>,
    shutdown: CancellationToken,
) -> TestReplica {
    let in_flight = Arc::new(InFlightTracker::new());
    let signals = Arc::new(PoolSignals::new(in_flight.clone()));
    let metrics = Metrics::new(Some("us-east-1".into()), in_flight.clone());
    let controller = Arc::new(PolicyController::from_gds(
        RouterReplicaId(replica_id.to_owned()),
        gds,
        Duration::from_secs(30),
        Some(metrics.policy_version_gauge()),
        shutdown.child_token(),
    ));
    controller.load_initial().await;

    let affinity_store = Arc::new(InMemoryAffinityStore::default());
    let affinity = Arc::new(
        StoreBackedSessionAffinity::new(affinity_store, Duration::from_secs(300)).unwrap(),
    );
    let selector = Arc::new(
        PolicySelector::new(
            controller.subscribe_document(),
            signals,
            Some("us-east-1".into()),
            Arc::new(RoundRobinSelector::new()),
        )
        .with_affinity(affinity, AffinityConfig::default()),
    );

    let (_tx, pools_rx) = watch::channel(Arc::new(PoolSnapshot::new(pools)));
    let http = reqwest::Client::new();
    let router = app_with_policy(
        pools_rx,
        selector,
        in_flight,
        http,
        metrics,
        Failover::default(),
        controller,
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(serve(listener, router, shutdown));
    TestReplica { base_url }
}

fn vp(name: &str) -> VirtualPoolId {
    VirtualPoolId::new(name).unwrap()
}

fn pk(dgd: &str) -> PoolKey {
    PoolKey::new("us-east-1", "dynamo", dgd).unwrap()
}

fn rid(name: &str) -> RolloutId {
    RolloutId::new(name).unwrap()
}

fn rollout_doc(b1: VirtualPoolBinding, b2: VirtualPoolBinding) -> RoutingPolicyDocument {
    RoutingPolicyDocument {
        policy: RoutingPolicy {
            org_lists: BTreeMap::new(),
            app_lists: BTreeMap::new(),
            rules: vec![RoutingRule {
                id: "long-prompt".into(),
                description: None,
                predicate: Predicate::InputTokens {
                    cmp: NumericOp::Ge,
                    value: 4096,
                },
                target_virtual_pool: vp("long"),
                spillover_virtual_pools: Vec::new(),
                cost_function_override: None,
            }],
            fallback_virtual_pool: vp("fast"),
            fallback_spillover_virtual_pools: Vec::new(),
            default_cost_function: CostFunctionConfig::default(),
        },
        virtual_pool_bindings: vec![
            b1,
            b2,
            VirtualPoolBinding {
                virtual_pool_id: vp("long"),
                physical_pool: pk("dgd-v2"),
                rollout_id: None,
                phase: RolloutPhase::Active,
                weight: 1.0,
                preserve_sticky_sessions: true,
            },
        ],
    }
}

#[tokio::test]
async fn live_policy_reload_convergence_drain_rollback_and_metrics() {
    let shutdown = CancellationToken::new();
    let gds_state = Arc::new(TestGdsPolicyState::default());
    let gds = start_test_gds(gds_state, shutdown.child_token()).await;

    let v1_url = start_mock_dgd("dgd-v1", shutdown.child_token()).await;
    let v2_url = start_mock_dgd("dgd-v2", shutdown.child_token()).await;
    let pools = vec![
        Pool::new(&pk("dgd-v1"), "qwen", "us-east-1", vec![v1_url]),
        Pool::new(&pk("dgd-v2"), "qwen", "us-east-1", vec![v2_url]),
    ];

    // Commit v1 before starting replica-a: 100% dgd-v1 on `fast`, dgd-v2 on `long`.
    let doc_v1 = rollout_doc(
        VirtualPoolBinding {
            virtual_pool_id: vp("fast"),
            physical_pool: pk("dgd-v1"),
            rollout_id: Some(rid("rollout-1")),
            phase: RolloutPhase::Active,
            weight: 1.0,
            preserve_sticky_sessions: true,
        },
        VirtualPoolBinding {
            virtual_pool_id: vp("fast"),
            physical_pool: pk("dgd-v2"),
            rollout_id: Some(rid("rollout-1")),
            phase: RolloutPhase::Canary,
            weight: 0.0,
            preserve_sticky_sessions: true,
        },
    );
    let committed_v1 = gds
        .put_routing_policy(&PutRoutingPolicyRequest {
            expected_version: PolicyVersion::INITIAL,
            document: doc_v1,
            updated_by: Some("gp-rollout".into()),
        })
        .await
        .unwrap();
    assert_eq!(committed_v1.version, PolicyVersion(1));

    let replica_a = start_frontend_replica(
        "us-east-1/router-a",
        gds.clone(),
        pools.clone(),
        shutdown.child_token(),
    )
    .await;
    let http = reqwest::Client::new();

    // 1. Startup load converged replica-a immediately to version 1 + Prometheus gauge.
    let status: ReplicaPolicyStatus = http
        .get(format!("{}/admin/policy-status", replica_a.base_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(status.is_converged(PolicyVersion(1)));
    assert_eq!(status.policy_digest, committed_v1.digest);

    let metrics_text = http
        .get(format!("{}/metrics", replica_a.base_url))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        metrics_text.contains("dynamo_global_frontend_policy_version 1"),
        "{metrics_text}"
    );

    // 2. Arrival-time header rule: input_tokens >= 4096 routes to `long` (dgd-v2),
    // while normal sticky session pins onto `fast` (dgd-v1).
    let long_resp: serde_json::Value = http
        .post(format!("{}/v1/chat/completions", replica_a.base_url))
        .header("x-dynamo-input-tokens", "8192")
        .json(&json!({ "model": "qwen" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(long_resp["served_by"], "dgd-v2");

    let sticky_resp: serde_json::Value = http
        .post(format!("{}/v1/chat/completions", replica_a.base_url))
        .header("x-dynamo-session-id", "sticky-sess-1")
        .json(&json!({ "model": "qwen" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(sticky_resp["served_by"], "dgd-v1");

    // 3. Commit v2: dgd-v1 enters Draining (preserve_sticky_sessions = true, w = 0.0),
    // dgd-v2 Active (w = 1.0). Trigger immediate reload via POST /admin/policy-refresh.
    let doc_v2 = rollout_doc(
        VirtualPoolBinding {
            virtual_pool_id: vp("fast"),
            physical_pool: pk("dgd-v1"),
            rollout_id: Some(rid("rollout-1")),
            phase: RolloutPhase::Draining,
            weight: 0.0,
            preserve_sticky_sessions: true,
        },
        VirtualPoolBinding {
            virtual_pool_id: vp("fast"),
            physical_pool: pk("dgd-v2"),
            rollout_id: Some(rid("rollout-1")),
            phase: RolloutPhase::Active,
            weight: 1.0,
            preserve_sticky_sessions: true,
        },
    );
    let committed_v2 = gds
        .put_routing_policy(&PutRoutingPolicyRequest {
            expected_version: PolicyVersion(1),
            document: doc_v2,
            updated_by: Some("gp-rollout".into()),
        })
        .await
        .unwrap();
    assert_eq!(committed_v2.version, PolicyVersion(2));

    let refreshed: ReplicaPolicyStatus = http
        .post(format!("{}/admin/policy-refresh", replica_a.base_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(refreshed.is_converged(PolicyVersion(2)));
    assert_eq!(refreshed.policy_digest, committed_v2.digest);

    let metrics_text = http
        .get(format!("{}/metrics", replica_a.base_url))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        metrics_text.contains("dynamo_global_frontend_policy_version 2"),
        "{metrics_text}"
    );

    // Sticky session stays on Draining dgd-v1; new sessions route 100% to dgd-v2.
    let still_v1: serde_json::Value = http
        .post(format!("{}/v1/chat/completions", replica_a.base_url))
        .header("x-dynamo-session-id", "sticky-sess-1")
        .json(&json!({ "model": "qwen" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(still_v1["served_by"], "dgd-v1");

    for i in 0..10 {
        let new_resp: serde_json::Value = http
            .post(format!("{}/v1/chat/completions", replica_a.base_url))
            .header("x-dynamo-session-id", format!("brand-new-{i}"))
            .json(&json!({ "model": "qwen" }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(new_resp["served_by"], "dgd-v2");
    }

    // 4. Commit v3 (instant rollback: dgd-v1 Active 1.0, dgd-v2 Canary 0.0).
    let doc_v3 = rollout_doc(
        VirtualPoolBinding {
            virtual_pool_id: vp("fast"),
            physical_pool: pk("dgd-v1"),
            rollout_id: Some(rid("rollout-1")),
            phase: RolloutPhase::Active,
            weight: 1.0,
            preserve_sticky_sessions: true,
        },
        VirtualPoolBinding {
            virtual_pool_id: vp("fast"),
            physical_pool: pk("dgd-v2"),
            rollout_id: Some(rid("rollout-1")),
            phase: RolloutPhase::Canary,
            weight: 0.0,
            preserve_sticky_sessions: true,
        },
    );
    let committed_v3 = gds
        .put_routing_policy(&PutRoutingPolicyRequest {
            expected_version: PolicyVersion(2),
            document: doc_v3,
            updated_by: Some("gp-rollout".into()),
        })
        .await
        .unwrap();
    assert_eq!(committed_v3.version, PolicyVersion(3));

    let refreshed_v3: ReplicaPolicyStatus = http
        .post(format!("{}/admin/policy-refresh", replica_a.base_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(refreshed_v3.is_converged(PolicyVersion(3)));

    // New sessions immediately route back to dgd-v1.
    for i in 0..10 {
        let post_rb: serde_json::Value = http
            .post(format!("{}/v1/chat/completions", replica_a.base_url))
            .header("x-dynamo-session-id", format!("rollback-sess-{i}"))
            .json(&json!({ "model": "qwen" }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(post_rb["served_by"], "dgd-v1");
    }

    // 5. Newly started replica-b loads current version 3 on startup.
    let replica_b =
        start_frontend_replica("us-east-1/router-b", gds, pools, shutdown.child_token()).await;
    let status_b: ReplicaPolicyStatus = http
        .get(format!("{}/admin/policy-status", replica_b.base_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(status_b.is_converged(PolicyVersion(3)));
    assert_eq!(status_b.policy_digest, committed_v3.digest);

    shutdown.cancel();
}
