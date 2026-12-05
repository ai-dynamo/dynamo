// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end integration tests for `gp-rollout` running against a REAL
//! in-process Global Discovery Service (`dynamo-global-discovery-service`) and
//! multiple REAL in-process Global Frontend replicas (`dynamo-global-frontend`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::routing::post;
use dynamo_global_common::{
    CostFunctionConfig, PolicyVersion, PoolKey, PutRoutingPolicyRequest, RolloutId, RolloutPhase,
    RouterRegistration, RouterReplicaId, RoutingPolicy, RoutingPolicyDocument, VirtualPoolBinding,
    VirtualPoolId,
};
use dynamo_global_discovery_client::GlobalDiscoveryClient;
use dynamo_global_discovery_service::backends::memory::MemoryPoolStore;
use dynamo_global_discovery_service::backends::routers::RouterStore;
use dynamo_global_discovery_service::pool_discovery::Lease;
use dynamo_global_discovery_service::{
    ManualClock, MemoryRoutingPolicyStore, PoolDiscoveryBackend, routes as gds_routes,
};
use dynamo_global_frontend::{Metrics, PolicyController, PoolSnapshot, app_with_policy, serve};
use dynamo_global_router::{
    InFlightTracker, PolicySelector, Pool, PoolSignals, RoundRobinSelector,
};
use gp_rollout::{
    AlwaysHealthyGate, CanaryHealthDecision, CanaryTelemetry, CasRetryPolicy, ConvergenceConfig,
    ConvergenceReport, ConvergenceVerifier, DeploymentDriver, DgdDeploymentSpec,
    DryRunK8sDeploymentDriver, DynamoDgdManifestBuilder, MockDeploymentDriver, MockDriverAction,
    ReplaceDgdRequest, RolloutConfig, RolloutError, RolloutOrchestrator, RolloutOutcome,
    RolloutReport, RolloutStepKind, SequenceTelemetrySource, ThresholdHealthGate,
    ThresholdHealthThresholds,
};
use gp_schema::{
    GpuSku, LatencyPercentiles, PoolSpec, PoolTopology, ServingBackend, WorkerGroupSpec,
};
use prometheus::IntGauge;
use schemars::schema_for;
use serde_json::json;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use url::Url;

const GDS_HEARTBEAT_SECS: u64 = 10;
const GDS_LEASE_SECS: u64 = 60;
const MODEL: &str = "meta-llama/Llama-3.1-70B-Instruct";

struct TestCluster {
    gds_client: GlobalDiscoveryClient,
    clock: Arc<ManualClock>,
    shutdown: CancellationToken,
}

impl TestCluster {
    async fn start(make_routers_complete: bool) -> Self {
        let shutdown = CancellationToken::new();
        let clock = Arc::new(ManualClock::new(1_765_000_000_000));
        let lease = Lease::new(GDS_HEARTBEAT_SECS, GDS_LEASE_SECS).unwrap();

        let pools = Arc::new(MemoryPoolStore::new(lease));
        let routers = Arc::new(RouterStore::memory_with_clock(lease, clock.clone()));
        let routing_policy = Arc::new(MemoryRoutingPolicyStore::with_clock(clock.clone()));

        if make_routers_complete {
            clock.advance(Duration::from_secs(GDS_LEASE_SECS + 1));
        }

        let backend = PoolDiscoveryBackend {
            pools: pools.clone(),
            routers: routers.clone(),
            registrar: Some(pools),
            router_registrar: Some(routers),
            routing_policy: Some(routing_policy),
        };
        let app = gds_routes(backend);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(serve(listener, app, shutdown.clone()));

        let gds_client = GlobalDiscoveryClient::new(
            Url::parse(&format!("http://{addr}")).unwrap(),
            Duration::from_secs(5),
        )
        .unwrap();

        Self {
            gds_client,
            clock,
            shutdown,
        }
    }

    async fn start_mock_dgd(&self, label: &'static str) -> Url {
        let router = Router::new().route(
            "/v1/chat/completions",
            post(move || async move { axum::Json(json!({ "served_by": label })) }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(serve(listener, router, self.shutdown.clone()));
        Url::parse(&format!("http://{addr}")).unwrap()
    }

    async fn start_frontend_replica(
        &self,
        replica_id: &str,
        region: &str,
        pools: Vec<Pool>,
    ) -> StartedReplica {
        let replica = RouterReplicaId(replica_id.to_owned());
        let in_flight = Arc::new(InFlightTracker::new());
        let signals = Arc::new(PoolSignals::new(in_flight.clone()));
        let metrics = Metrics::new(Some(region.to_owned()), in_flight.clone());
        let policy_version_gauge = metrics.policy_version_gauge();

        let controller = Arc::new(PolicyController::from_gds(
            replica.clone(),
            self.gds_client.clone(),
            Duration::from_secs(60),
            Some(policy_version_gauge.clone()),
            self.shutdown.child_token(),
        ));
        controller.load_initial().await;

        let selector = Arc::new(PolicySelector::new(
            controller.subscribe_document(),
            signals,
            Some(region.to_owned()),
            Arc::new(RoundRobinSelector::new()),
        ));

        let (_pool_tx, pool_rx) = watch::channel(Arc::new(PoolSnapshot::new(pools)));
        let app = app_with_policy(
            pool_rx,
            selector,
            in_flight,
            reqwest::Client::new(),
            metrics,
            controller,
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(serve(listener, app, self.shutdown.clone()));

        let url = Url::parse(&format!("http://{addr}")).unwrap();
        let registration = RouterRegistration {
            replica: replica.0,
            url,
        };
        let _ = self
            .gds_client
            .register_router(&registration)
            .await
            .unwrap();

        StartedReplica {
            registration,
            policy_version_gauge,
        }
    }
}

struct StartedReplica {
    registration: RouterRegistration,
    policy_version_gauge: IntGauge,
}

impl StartedReplica {
    fn policy_version(&self) -> i64 {
        self.policy_version_gauge.get()
    }
}

fn sample_pool_spec(virtual_pool_id: &str, backend: ServingBackend) -> PoolSpec {
    PoolSpec {
        virtual_pool_id: VirtualPoolId::new(virtual_pool_id).unwrap(),
        model: MODEL.to_string(),
        region: Some("us-east-1".to_string()),
        backend,
        topology: PoolTopology::Aggregated {
            sku: GpuSku::new("h100-80gb").unwrap(),
            workers: WorkerGroupSpec {
                replicas: 4,
                tensor_parallel_size: 4,
                pipeline_parallel_size: 1,
                data_parallel_size: 1,
                expert_parallel_size: None,
                max_num_seqs: Some(128),
                max_num_batched_tokens: Some(8192),
                kv_block_size: Some(64),
                gpu_memory_utilization: Some(0.9),
                enable_prefix_caching: true,
                precision: Some("fp8".to_string()),
            },
        },
        description: Some("Latency-optimized interactive serving pool".to_string()),
        capabilities: BTreeSet::from(["prefix_caching".to_string()]),
    }
}

fn initial_policy_doc(
    vpid: &VirtualPoolId,
    dgd_v1: &PoolKey,
    other_vpid: &VirtualPoolId,
    other_dgd: &PoolKey,
) -> RoutingPolicyDocument {
    RoutingPolicyDocument {
        policy: RoutingPolicy {
            rules: vec![],
            fallback_virtual_pool: vpid.clone(),
            fallback_spillover_virtual_pools: vec![other_vpid.clone()],
            default_cost_function: CostFunctionConfig::default(),
            app_lists: BTreeMap::new(),
            org_lists: BTreeMap::new(),
        },
        virtual_pool_bindings: vec![
            VirtualPoolBinding {
                virtual_pool_id: vpid.clone(),
                physical_pool: dgd_v1.clone(),
                rollout_id: None,
                phase: RolloutPhase::Active,
                weight: 1.0,
                preserve_sticky_sessions: true,
            },
            VirtualPoolBinding {
                virtual_pool_id: other_vpid.clone(),
                physical_pool: other_dgd.clone(),
                rollout_id: None,
                phase: RolloutPhase::Active,
                weight: 1.0,
                preserve_sticky_sessions: true,
            },
        ],
    }
}

fn fast_rollout_config(canary_weights: Vec<f64>) -> RolloutConfig {
    RolloutConfig {
        canary_weights,
        wait_ready_timeout_ms: 5_000,
        drain_timeout_ms: 5_000,
        drain_poll_interval_ms: 10,
        canary_bake_ms: 0,
        cas_retry: CasRetryPolicy::Retry {
            max_retries: 3,
            backoff_ms: 10,
        },
        updated_by: Some("gp-rollout-e2e".to_string()),
        convergence: ConvergenceConfig {
            timeout_ms: 5_000,
            poll_interval_ms: 25,
            request_timeout_ms: 2_000,
            nudge_refresh: true,
            min_replicas: 2,
            require_digest_match: true,
        },
    }
}

fn healthy_telemetry() -> CanaryTelemetry {
    CanaryTelemetry {
        sample_requests: 500,
        goodrate: 0.992,
        ttft: LatencyPercentiles {
            p90_ms: 120.0,
            p95_ms: 180.0,
        },
        tpot: LatencyPercentiles {
            p90_ms: 18.0,
            p95_ms: 24.0,
        },
        error_rate: 0.001,
    }
}

fn default_thresholds() -> ThresholdHealthThresholds {
    ThresholdHealthThresholds {
        min_sample_requests: 100,
        min_goodrate: 0.95,
        max_ttft_p90_ms: Some(250.0),
        max_ttft_p95_ms: Some(350.0),
        max_tpot_p90_ms: Some(35.0),
        max_tpot_p95_ms: Some(50.0),
        max_error_rate: Some(0.01),
    }
}

/// Test 1: Full end-to-end `replace_dgd` rollout against REAL GDS + 2 REAL
/// Global Frontend replicas (`deploy` -> canary ramp `[0.2, 0.5]` ->
/// cutover/drain -> binding removal -> teardown), proving monotonic GDS CAS
/// versions, 100% multi-replica convergence at every commit, session-safe
/// drain before teardown, and preservation of unrelated virtual pool bindings.
#[tokio::test]
async fn e2e_replace_dgd_full_rollout_multi_replica_convergence() {
    let cluster = TestCluster::start(true).await;

    let dgd_v1_url = cluster.start_mock_dgd("dgd-v1").await;
    let dgd_v2_url = cluster.start_mock_dgd("dgd-v2").await;
    let other_url = cluster.start_mock_dgd("other-pool").await;

    let vpid = VirtualPoolId::new("interactive-pool").unwrap();
    let other_vpid = VirtualPoolId::new("batch-pool").unwrap();
    let dgd_v1 = PoolKey::new("us-east", "prod", "dgd-v1").unwrap();
    let dgd_v2 = PoolKey::new("us-east", "prod", "dgd-v2").unwrap();
    let other_dgd = PoolKey::new("us-east", "prod", "batch-v1").unwrap();

    let pools = vec![
        Pool::new(&dgd_v1, MODEL, "us-east", vec![dgd_v1_url]),
        Pool::new(&dgd_v2, MODEL, "us-east", vec![dgd_v2_url]),
        Pool::new(&other_dgd, MODEL, "us-east", vec![other_url]),
    ];

    let replica_a = cluster
        .start_frontend_replica("router-a", "us-east", pools.clone())
        .await;
    let replica_b = cluster
        .start_frontend_replica("router-b", "us-east", pools)
        .await;

    let driver = MockDeploymentDriver::new();
    driver.register_existing_pool(dgd_v1.clone());
    // Simulate active sticky sessions draining smoothly: 3 -> 1 -> 0.
    driver.set_session_drain_sequence(dgd_v1.clone(), [3, 1, 0]);

    let gate = ThresholdHealthGate::new(
        default_thresholds(),
        SequenceTelemetrySource::new([healthy_telemetry(), healthy_telemetry()]),
    )
    .unwrap();

    let orchestrator = RolloutOrchestrator::new(
        cluster.gds_client.clone(),
        driver.clone(),
        gate,
        fast_rollout_config(vec![0.2, 0.5]),
    )
    .unwrap();

    // Commit initial policy (v0 -> v1) and verify 100% convergence across both replicas.
    let initial_doc = initial_policy_doc(&vpid, &dgd_v1, &other_vpid, &other_dgd);
    let apply_report = orchestrator
        .apply_policy(initial_doc, Some(PolicyVersion::INITIAL), None)
        .await
        .unwrap();
    assert_eq!(apply_report.committed_version, PolicyVersion(1));
    assert!(apply_report.convergence.converged);
    assert!(apply_report.convergence.gds_list_complete);
    assert_eq!(apply_report.convergence.total_replicas, 2);
    assert_eq!(apply_report.convergence.converged_replicas, 2);
    assert_eq!(replica_a.policy_version(), 1);
    assert_eq!(replica_b.policy_version(), 1);

    // Run full rolling DGD replacement: v1 -> v2 (w=0.2) -> v3 (w=0.5) -> v4 (cutover/drain) -> v5 (remove v1).
    let request = ReplaceDgdRequest {
        rollout_id: RolloutId::new("rollout-2026-001").unwrap(),
        virtual_pool_id: vpid.clone(),
        outgoing_pool: dgd_v1.clone(),
        replacement_spec: DgdDeploymentSpec {
            pool_spec: sample_pool_spec("interactive-pool", ServingBackend::Vllm),
            cluster_id: "us-east".to_string(),
            namespace: "prod".to_string(),
            dgd_name: "dgd-v2".to_string(),
            image: None,
            extra_labels: BTreeMap::new(),
            extra_annotations: BTreeMap::new(),
        },
        updated_by: Some("agp-orchestrator".to_string()),
    };

    let report = orchestrator.replace_dgd(request).await.unwrap();
    assert_eq!(report.initial_version, PolicyVersion(1));
    assert_eq!(report.final_version, PolicyVersion(5));
    assert_eq!(
        report.outcome,
        RolloutOutcome::Completed {
            active_pool: dgd_v2.clone(),
            decommissioned_pool: dgd_v1.clone(),
        }
    );

    // Every policy commit step achieved 100% convergence across both real replicas.
    let converged_versions: Vec<PolicyVersion> = report
        .steps
        .iter()
        .filter_map(|s| {
            s.convergence.as_ref().map(|c| {
                assert!(c.converged);
                assert!(c.gds_list_complete);
                assert_eq!(c.total_replicas, 2);
                assert_eq!(c.converged_replicas, 2);
                c.target_version
            })
        })
        .collect();
    assert_eq!(
        converged_versions,
        vec![
            PolicyVersion(2),
            PolicyVersion(3),
            PolicyVersion(4),
            PolicyVersion(5),
        ]
    );

    // Verify drain observed 3 -> 1 -> 0 sessions BEFORE teardown.
    assert!(report.steps.iter().any(|s| matches!(
        &s.kind,
        RolloutStepKind::DrainSessions {
            pool,
            polls: 3,
            final_active_sessions: 0,
        } if pool == &dgd_v1
    )));
    assert!(driver.is_torn_down(&dgd_v1));
    assert!(!driver.is_torn_down(&dgd_v2));

    let actions = driver.actions();
    let last_drain_pos = actions
        .iter()
        .rposition(
            |a| matches!(a, MockDriverAction::ActiveSessionCount { pool, .. } if pool == &dgd_v1),
        )
        .unwrap();
    let teardown_pos = actions
        .iter()
        .position(|a| matches!(a, MockDriverAction::Teardown(pool) if pool == &dgd_v1))
        .unwrap();
    assert!(
        last_drain_pos < teardown_pos,
        "teardown must occur strictly after sticky sessions reach 0"
    );

    // Verify final GDS state and Prometheus gauges on both real frontend replicas.
    let final_gds = cluster.gds_client.routing_policy().await.unwrap();
    assert_eq!(final_gds.version, PolicyVersion(5));
    let final_doc = final_gds.document.unwrap();
    let vpid_bindings: Vec<_> = final_doc.bindings_for(&vpid).collect();
    assert_eq!(vpid_bindings.len(), 1);
    assert_eq!(vpid_bindings[0].physical_pool, dgd_v2);
    assert_eq!(vpid_bindings[0].phase, RolloutPhase::Active);
    assert_eq!(vpid_bindings[0].weight, 1.0);
    assert_eq!(vpid_bindings[0].rollout_id, None);
    // Unrelated virtual pool bindings remained untouched.
    let other_bindings: Vec<_> = final_doc.bindings_for(&other_vpid).collect();
    assert_eq!(other_bindings.len(), 1);
    assert_eq!(other_bindings[0].physical_pool, other_dgd);

    assert_eq!(replica_a.policy_version(), 5);
    assert_eq!(replica_b.policy_version(), 5);

    // Verify serde round-trip and JSON Schema generation for RolloutReport and ConvergenceReport.
    let round_trip: RolloutReport =
        serde_json::from_str(&serde_json::to_string(&report).unwrap()).unwrap();
    assert_eq!(round_trip, report);
    let _rollout_schema = schema_for!(RolloutReport);
    let _convergence_schema = schema_for!(ConvergenceReport);

    cluster.shutdown.cancel();
}

/// Test 2: Canary health gate failure triggers automatic instant rollback
/// (`w = 0.0`), 100% convergence across 2 real frontend replicas back to
/// `dgd-v1`, canary session drain, binding cleanup, and safe `dgd-v2` teardown.
#[tokio::test]
async fn e2e_canary_health_failure_triggers_instant_rollback() {
    let cluster = TestCluster::start(true).await;

    let dgd_v1_url = cluster.start_mock_dgd("dgd-v1").await;
    let dgd_v2_url = cluster.start_mock_dgd("dgd-v2").await;
    let other_url = cluster.start_mock_dgd("other").await;

    let vpid = VirtualPoolId::new("realtime-pool").unwrap();
    let other_vpid = VirtualPoolId::new("spillover-pool").unwrap();
    let dgd_v1 = PoolKey::new("us-west", "prod", "dgd-v1").unwrap();
    let dgd_v2 = PoolKey::new("us-west", "prod", "dgd-v2").unwrap();
    let other_dgd = PoolKey::new("us-west", "prod", "spillover-v1").unwrap();

    let pools = vec![
        Pool::new(&dgd_v1, MODEL, "us-west", vec![dgd_v1_url]),
        Pool::new(&dgd_v2, MODEL, "us-west", vec![dgd_v2_url]),
        Pool::new(&other_dgd, MODEL, "us-west", vec![other_url]),
    ];

    let replica_a = cluster
        .start_frontend_replica("router-1", "us-west", pools.clone())
        .await;
    let replica_b = cluster
        .start_frontend_replica("router-2", "us-west", pools)
        .await;

    let driver = MockDeploymentDriver::new();
    driver.register_existing_pool(dgd_v1.clone());
    // Canary accrued 2 sticky sessions before rollback; verify they drain before teardown.
    driver.set_session_drain_sequence(dgd_v2.clone(), [2, 0]);

    let unhealthy_telemetry = CanaryTelemetry {
        sample_requests: 300,
        goodrate: 0.81, // breaches min_goodrate 0.95
        ttft: LatencyPercentiles {
            p90_ms: 420.0, // breaches max_ttft_p90_ms 250.0
            p95_ms: 610.0, // breaches max_ttft_p95_ms 350.0
        },
        tpot: LatencyPercentiles {
            p90_ms: 22.0,
            p95_ms: 30.0,
        },
        error_rate: 0.002,
    };

    let gate = ThresholdHealthGate::new(
        default_thresholds(),
        SequenceTelemetrySource::new([healthy_telemetry(), unhealthy_telemetry]),
    )
    .unwrap();

    let orchestrator = RolloutOrchestrator::new(
        cluster.gds_client.clone(),
        driver.clone(),
        gate,
        fast_rollout_config(vec![0.1, 0.25, 0.5]),
    )
    .unwrap();

    // Commit initial policy v1.
    orchestrator
        .apply_policy(
            initial_policy_doc(&vpid, &dgd_v1, &other_vpid, &other_dgd),
            Some(PolicyVersion::INITIAL),
            None,
        )
        .await
        .unwrap();

    let request = ReplaceDgdRequest {
        rollout_id: RolloutId::new("rollout-rollback-002").unwrap(),
        virtual_pool_id: vpid.clone(),
        outgoing_pool: dgd_v1.clone(),
        replacement_spec: DgdDeploymentSpec {
            pool_spec: sample_pool_spec("realtime-pool", ServingBackend::Sglang),
            cluster_id: "us-west".to_string(),
            namespace: "prod".to_string(),
            dgd_name: "dgd-v2".to_string(),
            image: None,
            extra_labels: BTreeMap::new(),
            extra_annotations: BTreeMap::new(),
        },
        updated_by: None,
    };

    // v1 (initial) -> v2 (w=0.1 healthy) -> v3 (w=0.25 unhealthy) -> v4 (rollback w=0.0) -> v5 (remove v2).
    let report = orchestrator.replace_dgd(request).await.unwrap();
    assert_eq!(report.initial_version, PolicyVersion(1));
    assert_eq!(report.final_version, PolicyVersion(5));

    match &report.outcome {
        RolloutOutcome::RolledBack {
            active_pool,
            aborted_pool,
            reason,
        } => {
            assert_eq!(active_pool, &dgd_v1);
            assert_eq!(aborted_pool, &dgd_v2);
            assert!(reason.contains("goodrate"), "unexpected reason: {reason}");
            assert!(
                reason.contains("ttft_p95_ms"),
                "unexpected reason: {reason}"
            );
        }
        other => panic!("expected RolledBack, got {other:?}"),
    }

    // Must never have advanced to w=0.5 after w=0.25 failed.
    assert!(!report.steps.iter().any(|s| matches!(
        s.kind,
        RolloutStepKind::CanaryWeightCommit { weight, .. } if (weight - 0.5).abs() < 1e-9
    )));

    // Must have recorded the failed health check, instant rollback commit, canary drain, binding removal, and teardown.
    assert!(report.steps.iter().any(|s| matches!(
        &s.kind,
        RolloutStepKind::CanaryHealthCheck {
            decision: CanaryHealthDecision::Unhealthy { .. },
            ..
        }
    )));
    assert!(report.steps.iter().any(|s| matches!(
        &s.kind,
        RolloutStepKind::InstantRollbackCommit { active_pool, canary_pool }
        if active_pool == &dgd_v1 && canary_pool == &dgd_v2
    )));
    assert!(driver.is_torn_down(&dgd_v2));
    assert!(!driver.is_torn_down(&dgd_v1));

    // Final GDS policy restored cleanly to dgd-v1 at v5, and both real replicas converged.
    let final_gds = cluster.gds_client.routing_policy().await.unwrap();
    assert_eq!(final_gds.version, PolicyVersion(5));
    let final_doc = final_gds.document.unwrap();
    let vpid_bindings: Vec<_> = final_doc.bindings_for(&vpid).collect();
    assert_eq!(vpid_bindings.len(), 1);
    assert_eq!(vpid_bindings[0].physical_pool, dgd_v1);
    assert_eq!(vpid_bindings[0].phase, RolloutPhase::Active);
    assert_eq!(vpid_bindings[0].weight, 1.0);
    assert_eq!(vpid_bindings[0].rollout_id, None);
    assert_eq!(replica_a.policy_version(), 5);
    assert_eq!(replica_b.policy_version(), 5);

    cluster.shutdown.cancel();
}

/// Test 3: `GET /routers` returning `complete: false` strictly refuses to
/// declare convergence; advancing GDS completeness allows convergence to pass;
/// CAS `409 Conflict` is returned cleanly on FailFast / explicit expected_version
/// and recovered cleanly when using automatic version fetch.
#[tokio::test]
async fn e2e_incomplete_router_list_refused_and_cas_conflict_handled() {
    // Start GDS with `complete == false` (lease not yet elapsed on ManualClock).
    let cluster = TestCluster::start(false).await;

    let dgd_v1_url = cluster.start_mock_dgd("dgd-v1").await;
    let other_url = cluster.start_mock_dgd("other").await;
    let vpid = VirtualPoolId::new("primary-pool").unwrap();
    let other_vpid = VirtualPoolId::new("fallback-pool").unwrap();
    let dgd_v1 = PoolKey::new("eu-west", "prod", "dgd-v1").unwrap();
    let other_dgd = PoolKey::new("eu-west", "prod", "fallback-v1").unwrap();

    let pools = vec![
        Pool::new(&dgd_v1, MODEL, "eu-west", vec![dgd_v1_url]),
        Pool::new(&other_dgd, MODEL, "eu-west", vec![other_url]),
    ];

    let replica_a = cluster
        .start_frontend_replica("router-x", "eu-west", pools.clone())
        .await;
    let replica_b = cluster
        .start_frontend_replica("router-y", "eu-west", pools)
        .await;

    // Confirm GDS actually reports `complete == false` even though both replicas are registered.
    let listing = cluster.gds_client.router_listing().await.unwrap();
    assert!(!listing.complete);
    assert_eq!(listing.routers.len(), 2);

    // Commit v1 directly to GDS so both replicas CAN converge if queried, then
    // prove ConvergenceVerifier STILL refuses while `complete == false`.
    let doc_v1 = initial_policy_doc(&vpid, &dgd_v1, &other_vpid, &other_dgd);
    let committed_v1 = cluster
        .gds_client
        .put_routing_policy(&PutRoutingPolicyRequest {
            expected_version: PolicyVersion::INITIAL,
            document: doc_v1.clone(),
            updated_by: Some("test-seed".to_string()),
        })
        .await
        .unwrap();
    assert_eq!(committed_v1.version, PolicyVersion(1));

    let verifier = ConvergenceVerifier::new(
        cluster.gds_client.clone(),
        ConvergenceConfig {
            timeout_ms: 150,
            poll_interval_ms: 25,
            request_timeout_ms: 1_000,
            nudge_refresh: true,
            min_replicas: 2,
            require_digest_match: true,
        },
    )
    .unwrap();

    let err = verifier
        .verify(committed_v1.version, committed_v1.digest.as_deref())
        .await
        .unwrap_err();
    assert!(
        matches!(err, RolloutError::IncompleteReplicaList { .. }),
        "expected IncompleteReplicaList, got {err:?}"
    );

    // Now advance ManualClock past the GDS lease and renew router heartbeats so
    // GDS reports `complete == true`; convergence now succeeds immediately.
    cluster
        .clock
        .advance(Duration::from_secs(GDS_LEASE_SECS + 1));
    let _ = cluster
        .gds_client
        .register_router(&replica_a.registration)
        .await
        .unwrap();
    let _ = cluster
        .gds_client
        .register_router(&replica_b.registration)
        .await
        .unwrap();

    let report = verifier
        .verify(committed_v1.version, committed_v1.digest.as_deref())
        .await
        .unwrap();
    assert!(report.converged);
    assert!(report.gds_list_complete);
    assert_eq!(report.total_replicas, 2);
    assert_eq!(report.converged_replicas, 2);

    // Verify CAS 409 Conflict handling when caller passes stale expected_version=0 while GDS is at v1.
    let mut config = fast_rollout_config(vec![0.25]);
    config.cas_retry = CasRetryPolicy::FailFast;
    let orchestrator = RolloutOrchestrator::new(
        cluster.gds_client.clone(),
        MockDeploymentDriver::new(),
        AlwaysHealthyGate,
        config,
    )
    .unwrap();

    let cas_err = orchestrator
        .apply_policy(doc_v1.clone(), Some(PolicyVersion::INITIAL), None)
        .await
        .unwrap_err();
    match cas_err {
        RolloutError::CasConflict(conflict) => {
            assert_eq!(conflict.expected_version, PolicyVersion(0));
            assert_eq!(conflict.current_version, PolicyVersion(1));
        }
        other => panic!("expected RolloutError::CasConflict, got {other:?}"),
    }

    // Applying with expected_version=None automatically reads v1 and commits v2 cleanly.
    let v2_report = orchestrator
        .apply_policy(doc_v1, None, Some("operator".to_string()))
        .await
        .unwrap();
    assert_eq!(v2_report.previous_version, PolicyVersion(1));
    assert_eq!(v2_report.committed_version, PolicyVersion(2));
    assert!(v2_report.convergence.converged);
    assert_eq!(replica_a.policy_version(), 2);
    assert_eq!(replica_b.policy_version(), 2);

    cluster.shutdown.cancel();
}

/// Test 4: Engine-neutral `DynamoDgdManifestBuilder` + `DryRunK8sDeploymentDriver`
/// render valid `DynamoGraphDeployment` manifests for both aggregated and
/// disaggregated `gp_schema::PoolSpec` topologies without a live cluster.
#[tokio::test]
async fn dry_run_k8s_driver_renders_aggregated_and_disaggregated_manifests() {
    let driver = DryRunK8sDeploymentDriver::new();

    // Aggregated vLLM pool.
    let agg_spec = DgdDeploymentSpec {
        pool_spec: sample_pool_spec("agg-pool", ServingBackend::Vllm),
        cluster_id: "us-east".to_string(),
        namespace: "dynamo".to_string(),
        dgd_name: "llama70b-agg-v2".to_string(),
        image: None,
        extra_labels: BTreeMap::from([("tier".to_string(), "interactive".to_string())]),
        extra_annotations: BTreeMap::new(),
    };
    let agg_key = driver.deploy_dgd(&agg_spec).await.unwrap();
    driver
        .wait_ready(&agg_key, Duration::from_secs(5))
        .await
        .unwrap();

    let agg_manifest = driver.manifest_for(&agg_key).unwrap();
    assert_eq!(agg_manifest["apiVersion"], "nvidia.com/v1alpha1");
    assert_eq!(agg_manifest["kind"], "DynamoGraphDeployment");
    assert_eq!(agg_manifest["metadata"]["name"], "llama70b-agg-v2");
    assert_eq!(agg_manifest["spec"]["backendFramework"], "vllm");
    assert_eq!(agg_manifest["spec"]["services"]["Worker"]["replicas"], 4);
    assert_eq!(
        agg_manifest["spec"]["services"]["Worker"]["resources"]["limits"]["nvidia.com/gpu"],
        "4"
    );

    // Disaggregated heterogeneous-SKU pool (H200 prefill + B200 decode, TRT-LLM).
    let disagg_spec = DgdDeploymentSpec {
        pool_spec: PoolSpec {
            virtual_pool_id: VirtualPoolId::new("disagg-longctx").unwrap(),
            model: MODEL.to_string(),
            region: Some("us-west-2".to_string()),
            backend: ServingBackend::Trtllm,
            topology: PoolTopology::Disaggregated {
                prefill_sku: GpuSku::new("h200-141gb").unwrap(),
                prefill: WorkerGroupSpec {
                    replicas: 2,
                    tensor_parallel_size: 4,
                    pipeline_parallel_size: 1,
                    data_parallel_size: 1,
                    expert_parallel_size: None,
                    max_num_seqs: Some(64),
                    max_num_batched_tokens: Some(32768),
                    kv_block_size: Some(64),
                    gpu_memory_utilization: Some(0.9),
                    enable_prefix_caching: true,
                    precision: Some("fp8".to_string()),
                },
                decode_sku: GpuSku::new("b200-192gb").unwrap(),
                decode: WorkerGroupSpec {
                    replicas: 4,
                    tensor_parallel_size: 2,
                    pipeline_parallel_size: 1,
                    data_parallel_size: 1,
                    expert_parallel_size: None,
                    max_num_seqs: Some(256),
                    max_num_batched_tokens: Some(4096),
                    kv_block_size: Some(64),
                    gpu_memory_utilization: Some(0.92),
                    enable_prefix_caching: true,
                    precision: Some("fp4".to_string()),
                },
                kv_transfer_bandwidth_gbps: Some(400.0),
            },
            description: Some("Disaggregated long-context pool".to_string()),
            capabilities: BTreeSet::from(["disagg".to_string()]),
        },
        cluster_id: "us-west".to_string(),
        namespace: "dynamo".to_string(),
        dgd_name: "llama70b-disagg-v1".to_string(),
        image: Some("nvcr.io/nvidia/ai-dynamo/trtllm-runtime:1.9.0".to_string()),
        extra_labels: BTreeMap::new(),
        extra_annotations: BTreeMap::new(),
    };
    let disagg_manifest = DynamoDgdManifestBuilder::build(&disagg_spec).unwrap();
    assert_eq!(disagg_manifest["spec"]["backendFramework"], "trtllm");
    assert_eq!(
        disagg_manifest["spec"]["services"]["PrefillWorker"]["extraPodSpec"]["nodeSelector"]["nvidia.com/gpu.product"],
        "h200-141gb"
    );
    assert_eq!(
        disagg_manifest["spec"]["services"]["DecodeWorker"]["extraPodSpec"]["nodeSelector"]["nvidia.com/gpu.product"],
        "b200-192gb"
    );
    assert_eq!(
        disagg_manifest["spec"]["services"]["PrefillWorker"]["kvTransferBandwidthGbps"],
        400.0
    );

    let disagg_key = driver.deploy_dgd(&disagg_spec).await.unwrap();
    driver.set_session_drain_sequence(disagg_key.clone(), [4, 0]);
    assert_eq!(driver.active_session_count(&disagg_key).await.unwrap(), 4);
    assert_eq!(driver.active_session_count(&disagg_key).await.unwrap(), 0);
    driver.teardown_dgd(&disagg_key).await.unwrap();
    assert!(driver.is_torn_down(&disagg_key));
}

/// Test 5: Standalone operator/agent-triggered `rollback_dgd` instantly shifts
/// canary weight back to `0.0`, converges all replicas, drains canary sticky
/// sessions, removes the canary binding, and tears down `dgd-v2`.
#[tokio::test]
async fn e2e_explicit_rollback_dgd_converges_and_cleans_up() {
    let cluster = TestCluster::start(true).await;
    let dgd_v1_url = cluster.start_mock_dgd("dgd-v1").await;
    let dgd_v2_url = cluster.start_mock_dgd("dgd-v2").await;
    let other_url = cluster.start_mock_dgd("other").await;

    let vpid = VirtualPoolId::new("chat-pool").unwrap();
    let other_vpid = VirtualPoolId::new("backup-pool").unwrap();
    let dgd_v1 = PoolKey::new("us-east", "prod", "dgd-v1").unwrap();
    let dgd_v2 = PoolKey::new("us-east", "prod", "dgd-v2").unwrap();
    let other_dgd = PoolKey::new("us-east", "prod", "backup-v1").unwrap();
    let rollout_id = RolloutId::new("manual-rollback-003").unwrap();

    let pools = vec![
        Pool::new(&dgd_v1, MODEL, "us-east", vec![dgd_v1_url]),
        Pool::new(&dgd_v2, MODEL, "us-east", vec![dgd_v2_url]),
        Pool::new(&other_dgd, MODEL, "us-east", vec![other_url]),
    ];
    let replica_a = cluster
        .start_frontend_replica("router-m1", "us-east", pools.clone())
        .await;
    let replica_b = cluster
        .start_frontend_replica("router-m2", "us-east", pools)
        .await;

    let driver = MockDeploymentDriver::new();
    driver.register_existing_pool(dgd_v1.clone());
    driver.register_existing_pool(dgd_v2.clone());
    driver.set_session_drain_sequence(dgd_v2.clone(), [1, 0]);

    let orchestrator = RolloutOrchestrator::new(
        cluster.gds_client.clone(),
        driver.clone(),
        AlwaysHealthyGate,
        fast_rollout_config(vec![0.2]),
    )
    .unwrap();

    // Seed GDS in mid-canary state (dgd-v1 0.8 Active, dgd-v2 0.2 Canary).
    let mut mid_canary = initial_policy_doc(&vpid, &dgd_v1, &other_vpid, &other_dgd);
    mid_canary
        .virtual_pool_bindings
        .retain(|b| b.virtual_pool_id != vpid);
    mid_canary.virtual_pool_bindings.push(VirtualPoolBinding {
        virtual_pool_id: vpid.clone(),
        physical_pool: dgd_v1.clone(),
        rollout_id: Some(rollout_id.clone()),
        phase: RolloutPhase::Active,
        weight: 0.8,
        preserve_sticky_sessions: true,
    });
    mid_canary.virtual_pool_bindings.push(VirtualPoolBinding {
        virtual_pool_id: vpid.clone(),
        physical_pool: dgd_v2.clone(),
        rollout_id: Some(rollout_id.clone()),
        phase: RolloutPhase::Canary,
        weight: 0.2,
        preserve_sticky_sessions: true,
    });
    orchestrator
        .apply_policy(mid_canary, Some(PolicyVersion::INITIAL), None)
        .await
        .unwrap();

    let report = orchestrator
        .rollback_dgd(
            vpid.clone(),
            rollout_id,
            dgd_v1.clone(),
            dgd_v2.clone(),
            "operator requested abort",
            Some("ops-user".to_string()),
        )
        .await
        .unwrap();
    assert_eq!(report.initial_version, PolicyVersion(1));
    assert_eq!(report.final_version, PolicyVersion(3));
    assert_eq!(
        report.outcome,
        RolloutOutcome::RolledBack {
            active_pool: dgd_v1.clone(),
            aborted_pool: dgd_v2.clone(),
            reason: "operator requested abort".to_string(),
        }
    );
    assert!(driver.is_torn_down(&dgd_v2));
    assert!(!driver.is_torn_down(&dgd_v1));
    assert_eq!(replica_a.policy_version(), 3);
    assert_eq!(replica_b.policy_version(), 3);

    cluster.shutdown.cancel();
}
