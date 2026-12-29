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
    AlwaysHealthyGate, CanaryHealthDecision, CanaryHealthGate, CanaryStepContext, CanaryTelemetry,
    CapacityStepConfig, CasRetryPolicy, ComparativeHealthGate, ComparativeHealthPolicy,
    ConvergenceConfig, ConvergenceReport, ConvergenceVerifier, DeploymentDriver, DgdDeploymentSpec,
    DryRunK8sDeploymentDriver, DynamoDgdManifestBuilder, HoldConfig, HoldTimeoutAction,
    MockDeploymentDriver, MockDriverAction, PoolCapacity, PoolWindowTelemetry, ReplaceDgdRequest,
    ReplicaBound, RolloutConfig, RolloutError, RolloutOrchestrator, RolloutOutcome, RolloutReport,
    RolloutStepKind, ScriptedPoolTelemetrySource, SequenceTelemetrySource, ThresholdHealthGate,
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
        hold: HoldConfig::default(),
        capacity: None,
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

// ---------------------------------------------------------------------------
// Shared fixture for the hold, comparative-gate and capacity tests below.
// ---------------------------------------------------------------------------

struct RolloutFixture {
    cluster: TestCluster,
    vpid: VirtualPoolId,
    v1: PoolKey,
    v2: PoolKey,
    other: PoolKey,
    _replicas: Vec<StartedReplica>,
}

impl RolloutFixture {
    async fn start() -> Self {
        let cluster = TestCluster::start(true).await;
        let v1_url = cluster.start_mock_dgd("model-a-v1").await;
        let v2_url = cluster.start_mock_dgd("model-a-v2").await;
        let other_url = cluster.start_mock_dgd("model-b").await;
        let vpid = VirtualPoolId::new("model-a").unwrap();
        let other_vpid = VirtualPoolId::new("model-b").unwrap();
        let v1 = PoolKey::new("cluster-1", "ns", "model-a-v1").unwrap();
        let v2 = PoolKey::new("cluster-1", "ns", "model-a-v2").unwrap();
        let other = PoolKey::new("cluster-1", "ns", "model-b").unwrap();
        let pools = vec![
            Pool::new(&v1, "model-a", "cluster-1", vec![v1_url]),
            Pool::new(&v2, "model-a", "cluster-1", vec![v2_url]),
            Pool::new(&other, "model-b", "cluster-1", vec![other_url]),
        ];
        let replicas = vec![
            cluster
                .start_frontend_replica("router-a", "cluster-1", pools.clone())
                .await,
            cluster
                .start_frontend_replica("router-b", "cluster-1", pools)
                .await,
        ];
        let put = PutRoutingPolicyRequest {
            expected_version: PolicyVersion::INITIAL,
            document: initial_policy_doc(&vpid, &v1, &other_vpid, &other),
            updated_by: None,
        };
        cluster.gds_client.put_routing_policy(&put).await.unwrap();
        Self {
            cluster,
            vpid,
            v1,
            v2,
            other,
            _replicas: replicas,
        }
    }

    fn request(&self) -> ReplaceDgdRequest {
        let mut pool_spec = sample_pool_spec("model-a", ServingBackend::Vllm);
        pool_spec.model = "model-a".to_string();
        ReplaceDgdRequest {
            rollout_id: RolloutId::new("rollout-model-a").unwrap(),
            virtual_pool_id: self.vpid.clone(),
            outgoing_pool: self.v1.clone(),
            replacement_spec: DgdDeploymentSpec {
                pool_spec,
                cluster_id: "cluster-1".to_string(),
                namespace: "ns".to_string(),
                dgd_name: "model-a-v2".to_string(),
                image: None,
                extra_labels: BTreeMap::new(),
                extra_annotations: BTreeMap::new(),
            },
            updated_by: None,
        }
    }

    /// Canary weights committed to GDS over the rollout, in order.
    fn canary_weights(report: &RolloutReport) -> Vec<f64> {
        report
            .steps
            .iter()
            .filter_map(|s| match &s.kind {
                RolloutStepKind::CanaryWeightCommit { weight, .. } => Some(*weight),
                _ => None,
            })
            .collect()
    }
}

fn pool_window(error_rate: f64, ttft_p95_ms: f64) -> PoolWindowTelemetry {
    PoolWindowTelemetry {
        telemetry: CanaryTelemetry {
            sample_requests: 500,
            goodrate: 0.99,
            ttft: LatencyPercentiles {
                p90_ms: ttft_p95_ms * 0.8,
                p95_ms: ttft_p95_ms,
            },
            tpot: LatencyPercentiles {
                p90_ms: 18.0,
                p95_ms: 24.0,
            },
            error_rate,
        },
        queued_per_replica: None,
    }
}

fn comparative_policy() -> ComparativeHealthPolicy {
    ComparativeHealthPolicy {
        ttft_p95_slo_ms: Some(2_000.0),
        ..ComparativeHealthPolicy::default()
    }
}

fn hold_config(timeout_ms: u64, on_timeout: HoldTimeoutAction) -> HoldConfig {
    HoldConfig {
        timeout_ms,
        recheck_interval_ms: 20,
        max_window_ms: 1_000,
        on_timeout,
    }
}

fn health_decisions(report: &RolloutReport) -> Vec<CanaryHealthDecision> {
    report
        .steps
        .iter()
        .filter_map(|s| match &s.kind {
            RolloutStepKind::CanaryHealthCheck { decision, .. } => Some(decision.clone()),
            _ => None,
        })
        .collect()
}

/// A demand spike degrades both versions during the first step. The
/// comparative gate holds (re-evaluating on a fresh window) instead of
/// rolling back, and the rollout completes once the spike passes.
#[tokio::test]
async fn e2e_comparative_gate_holds_through_a_spike_then_completes() {
    let fx = RolloutFixture::start().await;
    let driver = MockDeploymentDriver::new();
    driver.register_existing_pool(fx.v1.clone());

    let spike = pool_window(0.08, 4_000.0);
    let calm = pool_window(0.001, 300.0);
    let source = ScriptedPoolTelemetrySource::new();
    source.push(fx.v2.clone(), [Some(spike.clone()), Some(calm.clone())]);
    source.push(fx.v1.clone(), [Some(spike), Some(calm)]);
    let gate = ComparativeHealthGate::new(comparative_policy(), source).unwrap();

    // The same spike through the absolute threshold gate rolls back.
    let threshold = ThresholdHealthThresholds {
        max_ttft_p95_ms: Some(2_000.0),
        ..default_thresholds()
    };
    assert!(
        !threshold
            .check(&pool_window(0.08, 4_000.0).telemetry)
            .is_healthy()
    );

    let config = RolloutConfig {
        hold: hold_config(5_000, HoldTimeoutAction::Fail),
        ..fast_rollout_config(vec![0.2, 0.5])
    };
    let orchestrator =
        RolloutOrchestrator::new(fx.cluster.gds_client.clone(), driver.clone(), gate, config)
            .unwrap();
    let report = orchestrator.replace_dgd(fx.request()).await.unwrap();

    assert_eq!(
        report.outcome,
        RolloutOutcome::Completed {
            active_pool: fx.v2.clone(),
            decommissioned_pool: fx.v1.clone(),
        }
    );
    let decisions = health_decisions(&report);
    assert_eq!(decisions.len(), 3, "{decisions:?}");
    assert_eq!(
        decisions[0],
        CanaryHealthDecision::Hold {
            reason: "both versions degraded together".to_string(),
            more_samples: false,
            cold_start: false,
        }
    );
    assert!(decisions[1].is_healthy() && decisions[2].is_healthy());
    // One weight commit per step: a hold never re-commits or lowers the weight.
    assert_eq!(RolloutFixture::canary_weights(&report), vec![0.2, 0.5]);
}

/// A cold canary is slow near its SLO for its first windows, then warms up.
/// With a cold-start grace the step holds through it, longer than the hold
/// timeout, and completes; without one the first window rolls back.
#[tokio::test]
async fn e2e_cold_start_grace_holds_a_warming_canary_then_completes() {
    let run = |cold_start_grace_ms: u64| async move {
        let fx = RolloutFixture::start().await;
        let driver = MockDeploymentDriver::new();
        driver.register_existing_pool(fx.v1.clone());
        let cold = pool_window(0.0, 1_900.0);
        let warm = pool_window(0.001, 300.0);
        let source = ScriptedPoolTelemetrySource::new();
        source.push(
            fx.v2.clone(),
            [
                Some(cold.clone()),
                Some(cold.clone()),
                Some(cold),
                Some(warm.clone()),
            ],
        );
        source.push(fx.v1.clone(), [Some(warm)]);
        let policy = ComparativeHealthPolicy {
            cold_start_grace_ms,
            ..comparative_policy()
        };
        let gate = ComparativeHealthGate::new(policy, source).unwrap();
        let config = RolloutConfig {
            hold: hold_config(30, HoldTimeoutAction::Rollback),
            ..fast_rollout_config(vec![0.2])
        };
        let orchestrator =
            RolloutOrchestrator::new(fx.cluster.gds_client.clone(), driver, gate, config).unwrap();
        let report = orchestrator.replace_dgd(fx.request()).await.unwrap();
        (fx, report)
    };

    let (fx, report) = run(10_000).await;
    assert_eq!(
        report.outcome,
        RolloutOutcome::Completed {
            active_pool: fx.v2.clone(),
            decommissioned_pool: fx.v1.clone(),
        }
    );
    let decisions = health_decisions(&report);
    assert_eq!(decisions.len(), 4, "{decisions:?}");
    assert!(decisions[..3].iter().all(|d| matches!(
        d,
        CanaryHealthDecision::Hold {
            cold_start: true,
            ..
        }
    )));
    assert!(decisions[3].is_healthy());

    let (_fx, report) = run(0).await;
    match &report.outcome {
        RolloutOutcome::RolledBack { reason, .. } => assert!(reason.contains("ttft"), "{reason}"),
        other => panic!("expected rollback, got {other:?}"),
    }
}

/// Missing baseline telemetry holds the step. When the hold outlasts its
/// timeout with `on_timeout: fail`, the rollout stops without rolling back:
/// the canary keeps its committed weight for an operator to decide.
#[tokio::test]
async fn e2e_hold_timeout_stops_without_rolling_back() {
    let fx = RolloutFixture::start().await;
    let driver = MockDeploymentDriver::new();
    driver.register_existing_pool(fx.v1.clone());
    let source = ScriptedPoolTelemetrySource::new();
    source.push(fx.v2.clone(), [Some(pool_window(0.0, 300.0))]);
    source.push(fx.v1.clone(), [None]);
    let gate = ComparativeHealthGate::new(comparative_policy(), source).unwrap();
    let config = RolloutConfig {
        hold: hold_config(150, HoldTimeoutAction::Fail),
        ..fast_rollout_config(vec![0.2, 0.5])
    };
    let orchestrator =
        RolloutOrchestrator::new(fx.cluster.gds_client.clone(), driver.clone(), gate, config)
            .unwrap();

    let err = orchestrator.replace_dgd(fx.request()).await.unwrap_err();
    match err {
        RolloutError::HoldTimeout {
            canary_pool,
            canary_weight,
            held_ms,
            reason,
        } => {
            assert_eq!(canary_pool, fx.v2);
            assert_eq!(canary_weight, 0.2);
            assert!(held_ms >= 150);
            assert_eq!(reason, "telemetry missing or stale");
        }
        other => panic!("expected HoldTimeout, got {other:?}"),
    }
    let doc = fx
        .cluster
        .gds_client
        .routing_policy()
        .await
        .unwrap()
        .document
        .unwrap();
    let canary = doc
        .bindings_for(&fx.vpid)
        .find(|b| b.physical_pool == fx.v2)
        .expect("canary binding kept");
    assert_eq!(canary.weight, 0.2);
    assert!(!driver.is_torn_down(&fx.v2));
}

/// Telemetry whose request count grows with the window: each pool serves a
/// fixed number of requests per millisecond, healthy otherwise. Records the
/// canary windows it was asked for.
#[derive(Clone)]
struct RateTelemetrySource {
    canary: PoolKey,
    canary_per_ms: f64,
    outgoing_per_ms: f64,
    canary_windows: Arc<std::sync::Mutex<Vec<u64>>>,
}

#[async_trait::async_trait]
impl gp_rollout::CanaryTelemetrySource for RateTelemetrySource {
    async fn fetch_telemetry(
        &self,
        _ctx: &CanaryStepContext,
    ) -> Result<CanaryTelemetry, RolloutError> {
        Ok(healthy_telemetry())
    }

    async fn fetch_pool_window(
        &self,
        ctx: &CanaryStepContext,
        pool: &PoolKey,
    ) -> Result<Option<PoolWindowTelemetry>, RolloutError> {
        let rate = if pool == &self.canary {
            self.canary_windows
                .lock()
                .unwrap()
                .push(ctx.observation_window_ms);
            self.canary_per_ms
        } else {
            self.outgoing_per_ms
        };
        let mut window = pool_window(0.0, 300.0);
        window.telemetry.sample_requests = (rate * ctx.observation_window_ms as f64) as u64;
        Ok(Some(window))
    }
}

/// A low-rate canary collects too few requests in the bake. Each recheck
/// widens the window from the step start, so the requests add up and the
/// rollout completes; with fresh recheck windows it would hold until timeout.
#[tokio::test]
async fn e2e_thin_sample_hold_widens_the_window_and_completes() {
    let run = |max_window_ms: u64| async move {
        let fx = RolloutFixture::start().await;
        let driver = MockDeploymentDriver::new();
        driver.register_existing_pool(fx.v1.clone());
        let source = RateTelemetrySource {
            canary: fx.v2.clone(),
            // 40 requests in the 200 ms bake, 10 in each 50 ms recheck.
            canary_per_ms: 0.2,
            outgoing_per_ms: 5.0,
            canary_windows: Arc::default(),
        };
        let windows = Arc::clone(&source.canary_windows);
        let gate = ComparativeHealthGate::new(comparative_policy(), source).unwrap();
        let config = RolloutConfig {
            canary_bake_ms: 200,
            hold: HoldConfig {
                timeout_ms: 1_500,
                recheck_interval_ms: 50,
                max_window_ms,
                on_timeout: HoldTimeoutAction::Fail,
            },
            ..fast_rollout_config(vec![0.1])
        };
        let orchestrator =
            RolloutOrchestrator::new(fx.cluster.gds_client.clone(), driver, gate, config).unwrap();
        let result = orchestrator.replace_dgd(fx.request()).await;
        let windows = windows.lock().unwrap().clone();
        (result, windows)
    };

    let (result, windows) = run(1_000).await;
    let report = result.expect("widened windows collect enough requests");
    assert!(matches!(report.outcome, RolloutOutcome::Completed { .. }));
    let decisions = health_decisions(&report);
    assert!(decisions.len() >= 2, "{decisions:?}");
    assert!(matches!(
        &decisions[0],
        CanaryHealthDecision::Hold {
            more_samples: true,
            ..
        }
    ));
    assert!(decisions.last().unwrap().is_healthy());
    assert_eq!(windows[0], 200);
    assert!(
        windows[1] >= 250,
        "window widened from the step start: {windows:?}"
    );

    // Fresh recheck windows never reach the minimum sample.
    let (result, windows) = run(0).await;
    assert!(matches!(result, Err(RolloutError::HoldTimeout { .. })));
    assert!(windows[1..].iter().all(|w| *w <= 50), "{windows:?}");
}

/// With `on_timeout: rollback`, an expired hold rolls back.
#[tokio::test]
async fn e2e_hold_timeout_can_roll_back() {
    let fx = RolloutFixture::start().await;
    let driver = MockDeploymentDriver::new();
    driver.register_existing_pool(fx.v1.clone());
    let source = ScriptedPoolTelemetrySource::new();
    source.push(fx.v2.clone(), [None]);
    source.push(fx.v1.clone(), [None]);
    let gate = ComparativeHealthGate::new(comparative_policy(), source).unwrap();
    let config = RolloutConfig {
        hold: hold_config(100, HoldTimeoutAction::Rollback),
        ..fast_rollout_config(vec![0.2])
    };
    let orchestrator =
        RolloutOrchestrator::new(fx.cluster.gds_client.clone(), driver.clone(), gate, config)
            .unwrap();
    let report = orchestrator.replace_dgd(fx.request()).await.unwrap();
    match &report.outcome {
        RolloutOutcome::RolledBack { reason, .. } => {
            assert!(reason.starts_with("held for "), "{reason}");
            assert!(reason.ends_with("telemetry missing or stale"), "{reason}");
        }
        other => panic!("expected rollback, got {other:?}"),
    }
    assert!(driver.is_torn_down(&fx.v2));
}

// ---------------------------------------------------------------------------
// Capacity-aware steps against a fixed GPU budget.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SimPool {
    target: u32,
    min: u32,
    max: Option<u32>,
    demand: u32,
    bound: Option<ReplicaBound>,
    blocked: bool,
    ready: u32,
    /// Reconciles spent waiting for granted replicas to start.
    warming: u32,
}

#[derive(Debug)]
struct AllocatorState {
    budget_gpus: u32,
    pools: BTreeMap<PoolKey, SimPool>,
    /// Replicas of load for the model under rollout, split by router weight.
    model_load: u32,
    /// `(canary weight, new load)`: once GDS shows the canary at or above the
    /// weight, the model's load changes (for example, a demand rise).
    load_changes: Vec<(f64, u32)>,
    bounds_applied: Vec<(PoolKey, Option<ReplicaBound>)>,
    min_free_seen: u32,
    /// Reconciles a granted replica takes to become ready (0: at once).
    startup_reconciles: u32,
    /// The outgoing pool's demand stays at its initial value instead of
    /// following the weights.
    demand_frozen: bool,
    /// `(granted, ready)` replicas of the model's two pools after each reconcile.
    model_history: Vec<(u32, u32)>,
    /// Demand the outgoing pool reports, when it differs from what sizes it.
    reported_outgoing_demand: Option<u32>,
}

/// Test driver that owns a fixed GPU budget (one GPU per replica), sizes each
/// pool from its demand and rollout bound, and never takes GPUs from a pool
/// to grow another (no lower-priority donors). Replicas are ready as soon as
/// they are granted. Pool demand follows the router weights in GDS.
#[derive(Clone)]
struct AllocatorDriver {
    inner: MockDeploymentDriver,
    gds: GlobalDiscoveryClient,
    vpid: VirtualPoolId,
    model_pools: (PoolKey, PoolKey),
    state: Arc<std::sync::Mutex<AllocatorState>>,
}

impl AllocatorDriver {
    fn new(
        fx: &RolloutFixture,
        budget_gpus: u32,
        old_replicas: u32,
        other_replicas: u32,
        model_load: u32,
    ) -> Self {
        let inner = MockDeploymentDriver::new();
        inner.register_existing_pool(fx.v1.clone());
        let mut pools = BTreeMap::new();
        let fixed = |n: u32| SimPool {
            target: n,
            min: 1,
            max: None,
            demand: n,
            bound: None,
            blocked: false,
            ready: n,
            warming: 0,
        };
        pools.insert(fx.v1.clone(), fixed(old_replicas));
        pools.insert(fx.other.clone(), fixed(other_replicas));
        Self {
            inner,
            gds: fx.cluster.gds_client.clone(),
            vpid: fx.vpid.clone(),
            model_pools: (fx.v1.clone(), fx.v2.clone()),
            state: Arc::new(std::sync::Mutex::new(AllocatorState {
                budget_gpus,
                pools,
                model_load,
                load_changes: Vec::new(),
                bounds_applied: Vec::new(),
                min_free_seen: u32::MAX,
                startup_reconciles: 0,
                demand_frozen: false,
                model_history: Vec::new(),
                reported_outgoing_demand: None,
            })),
        }
    }

    fn change_load_at(&self, canary_weight: f64, load: u32) {
        self.state
            .lock()
            .unwrap()
            .load_changes
            .push((canary_weight, load));
    }

    fn set_canary_max(&self, max: u32) {
        let mut s = self.state.lock().unwrap();
        s.pools
            .entry(self.model_pools.1.clone())
            .or_insert_with(|| SimPool {
                target: 0,
                min: 0,
                max: None,
                demand: 0,
                bound: None,
                blocked: false,
                ready: 0,
                warming: 0,
            })
            .max = Some(max);
    }

    fn set_max(&self, pool: &PoolKey, max: u32) {
        if let Some(p) = self.state.lock().unwrap().pools.get_mut(pool) {
            p.max = Some(max);
        }
    }

    fn target(&self, pool: &PoolKey) -> u32 {
        self.state
            .lock()
            .unwrap()
            .pools
            .get(pool)
            .map_or(0, |p| p.target)
    }

    fn bounds_applied(&self) -> Vec<(PoolKey, Option<ReplicaBound>)> {
        self.state.lock().unwrap().bounds_applied.clone()
    }

    /// Granted replicas take `reconciles` capacity reads to become ready.
    fn set_startup_reconciles(&self, reconciles: u32) {
        self.state.lock().unwrap().startup_reconciles = reconciles;
    }

    /// The outgoing pool keeps its initial demand (it does not scale down as
    /// traffic leaves), so only rollout bounds shrink it.
    fn freeze_outgoing_demand(&self) {
        self.state.lock().unwrap().demand_frozen = true;
    }

    /// The outgoing pool reports `demand` replicas while still sized by its
    /// frozen demand.
    fn report_outgoing_demand(&self, demand: u32) {
        self.state.lock().unwrap().reported_outgoing_demand = Some(demand);
    }

    fn model_history(&self) -> Vec<(u32, u32)> {
        self.state.lock().unwrap().model_history.clone()
    }

    /// Reads the router weights from GDS and recomputes demand and grants.
    async fn reconcile(&self) {
        let doc = self.gds.routing_policy().await.unwrap().document;
        let weight_of = |pool: &PoolKey| -> f64 {
            doc.as_ref()
                .map(|d| {
                    d.bindings_for(&self.vpid)
                        .filter(|b| &b.physical_pool == pool)
                        .filter(|b| matches!(b.phase, RolloutPhase::Active | RolloutPhase::Canary))
                        .map(|b| b.weight)
                        .sum()
                })
                .unwrap_or(0.0)
        };
        let (old, new) = self.model_pools.clone();
        let (w_old, w_new) = (weight_of(&old), weight_of(&new));
        let mut s = self.state.lock().unwrap();
        let changes: Vec<(f64, u32)> = s.load_changes.clone();
        for (at, load) in changes {
            if w_new + 1e-9 >= at {
                s.model_load = load;
            }
        }
        let load = f64::from(s.model_load);
        let frozen = s.demand_frozen;
        for (pool, w) in [(&old, w_old), (&new, w_new)] {
            if frozen && pool == &old {
                continue;
            }
            if let Some(p) = s.pools.get_mut(pool) {
                p.demand = (load * w).ceil() as u32;
            }
        }
        // Shrink first, then grow into free GPUs; never reclaim.
        let desired: BTreeMap<PoolKey, u32> = s
            .pools
            .iter()
            .map(|(k, p)| {
                let mut d = p.demand;
                match p.bound {
                    Some(ReplicaBound::Floor { replicas }) => d = d.max(replicas),
                    Some(ReplicaBound::Cap { replicas }) => d = d.min(replicas),
                    None => {}
                }
                d = d.max(p.min);
                if let Some(max) = p.max {
                    d = d.min(max);
                }
                (k.clone(), d)
            })
            .collect();
        for (k, d) in &desired {
            let p = s.pools.get_mut(k).unwrap();
            if *d < p.target {
                p.target = *d;
            }
        }
        for (k, d) in &desired {
            let used: u32 = s.pools.values().map(|p| p.target).sum();
            let free = s.budget_gpus.saturating_sub(used);
            let p = s.pools.get_mut(k).unwrap();
            if *d > p.target {
                let grant = (*d - p.target).min(free);
                p.target += grant;
                p.blocked = p.target < *d;
            } else {
                p.blocked = false;
            }
        }
        let used: u32 = s.pools.values().map(|p| p.target).sum();
        s.min_free_seen = s.min_free_seen.min(s.budget_gpus - used);
        let startup = s.startup_reconciles;
        for p in s.pools.values_mut() {
            if p.target <= p.ready {
                p.ready = p.target;
                p.warming = 0;
            } else {
                p.warming += 1;
                if p.warming > startup {
                    p.ready = p.target;
                    p.warming = 0;
                }
            }
        }
        let (granted, ready) = [&old, &new]
            .iter()
            .filter_map(|k| s.pools.get(*k))
            .fold((0, 0), |(g, r), p| (g + p.target, r + p.ready));
        s.model_history.push((granted, ready));
    }
}

#[async_trait::async_trait]
impl DeploymentDriver for AllocatorDriver {
    async fn deploy_dgd(&self, spec: &DgdDeploymentSpec) -> Result<PoolKey, RolloutError> {
        let pool = self.inner.deploy_dgd(spec).await?;
        let mut s = self.state.lock().unwrap();
        s.pools.entry(pool.clone()).or_insert(SimPool {
            target: 0,
            min: 0,
            max: None,
            demand: 0,
            bound: None,
            blocked: false,
            ready: 0,
            warming: 0,
        });
        Ok(pool)
    }

    async fn wait_ready(&self, pool: &PoolKey, timeout: Duration) -> Result<(), RolloutError> {
        self.inner.wait_ready(pool, timeout).await
    }

    async fn active_session_count(&self, pool: &PoolKey) -> Result<u64, RolloutError> {
        self.inner.active_session_count(pool).await
    }

    async fn teardown_dgd(&self, pool: &PoolKey) -> Result<(), RolloutError> {
        self.state.lock().unwrap().pools.remove(pool);
        self.inner.teardown_dgd(pool).await
    }

    async fn pool_capacity(&self, pool: &PoolKey) -> Result<Option<PoolCapacity>, RolloutError> {
        self.reconcile().await;
        let s = self.state.lock().unwrap();
        let reported = s
            .reported_outgoing_demand
            .filter(|_| pool == &self.model_pools.0);
        Ok(s.pools.get(pool).map(|p| PoolCapacity {
            gpus_per_replica: 1,
            target_replicas: p.target,
            ready_replicas: p.ready,
            min_replicas: p.min,
            max_replicas: p.max,
            demand_replicas: Some(reported.unwrap_or(p.demand)),
            capacity_blocked: p.blocked,
        }))
    }

    async fn set_replica_bound(
        &self,
        pool: &PoolKey,
        bound: Option<ReplicaBound>,
    ) -> Result<(), RolloutError> {
        {
            let mut s = self.state.lock().unwrap();
            s.bounds_applied.push((pool.clone(), bound));
            if let Some(p) = s.pools.get_mut(pool) {
                p.bound = bound;
            }
        }
        self.reconcile().await;
        Ok(())
    }
}

fn capacity_config(canary_weights: Vec<f64>) -> RolloutConfig {
    RolloutConfig {
        capacity: Some(CapacityStepConfig {
            surge_timeout_ms: 60,
            poll_interval_ms: 10,
            swap_settle_ms: 60,
            raise_weight_while_held: false,
            max_surge_replicas: None,
        }),
        hold: HoldConfig {
            timeout_ms: 400,
            recheck_interval_ms: 20,
            max_window_ms: 1_000,
            on_timeout: HoldTimeoutAction::Fail,
        },
        ..fast_rollout_config(canary_weights)
    }
}

fn capacity_records(report: &RolloutReport) -> (Vec<bool>, Vec<String>) {
    let mut secured = Vec::new();
    let mut holds = Vec::new();
    for s in &report.steps {
        match &s.kind {
            RolloutStepKind::CapacitySecured { swapped, .. } => secured.push(*swapped),
            RolloutStepKind::CapacityHold { reason, .. } => holds.push(reason.clone()),
            _ => {}
        }
    }
    (secured, holds)
}

/// The cluster is full (8 GPUs: the model's 6 plus 2 for another model) and
/// nothing can be reclaimed. Without capacity-aware steps the replacement
/// never gets GPUs. With them, each step's surge is refused, so after the
/// surge timeout the step swaps GPUs from the outgoing pool, and the
/// rollout completes without touching the other model.
#[tokio::test]
async fn e2e_capacity_shortage_swaps_instead_of_rolling_back() {
    let fx = RolloutFixture::start().await;
    let driver = AllocatorDriver::new(&fx, 8, 6, 2, 6);
    let orchestrator = RolloutOrchestrator::new(
        fx.cluster.gds_client.clone(),
        driver.clone(),
        AlwaysHealthyGate,
        capacity_config(vec![0.5]),
    )
    .unwrap();
    let report = orchestrator.replace_dgd(fx.request()).await.unwrap();

    assert_eq!(
        report.outcome,
        RolloutOutcome::Completed {
            active_pool: fx.v2.clone(),
            decommissioned_pool: fx.v1.clone(),
        }
    );
    let (secured, holds) = capacity_records(&report);
    assert_eq!(secured, vec![true, true], "both steps swapped");
    assert!(holds.is_empty(), "{holds:?}");
    assert_eq!(RolloutFixture::canary_weights(&report), vec![0.5]);
    // The other model kept its GPUs. The replacement holds the model's GPUs
    // except the outgoing pool's minimum replica, kept until teardown.
    assert_eq!(driver.target(&fx.other), 2);
    assert_eq!(driver.target(&fx.v2), 5);
    // Bounds are sent only when they change, so a standing refusal is never
    // reset by an unchanged re-request.
    let applied = driver.bounds_applied();
    assert_eq!(
        applied,
        vec![
            (fx.v2.clone(), Some(ReplicaBound::Floor { replicas: 3 })),
            (fx.v1.clone(), Some(ReplicaBound::Cap { replicas: 3 })),
            // A new step starts from a surge; the last step's cap is released.
            (fx.v2.clone(), Some(ReplicaBound::Floor { replicas: 6 })),
            (fx.v1.clone(), None),
            (fx.v2.clone(), Some(ReplicaBound::Floor { replicas: 5 })),
            (fx.v1.clone(), Some(ReplicaBound::Cap { replicas: 1 })),
            (fx.v1.clone(), None),
            (fx.v2.clone(), None),
        ]
    );
}

/// Spare GPUs: the surge is granted and no swap happens.
#[tokio::test]
async fn e2e_capacity_surge_uses_spare_gpus() {
    let fx = RolloutFixture::start().await;
    let driver = AllocatorDriver::new(&fx, 12, 6, 2, 6);
    let orchestrator = RolloutOrchestrator::new(
        fx.cluster.gds_client.clone(),
        driver.clone(),
        AlwaysHealthyGate,
        capacity_config(vec![0.25, 0.5]),
    )
    .unwrap();
    let report = orchestrator.replace_dgd(fx.request()).await.unwrap();
    assert!(matches!(report.outcome, RolloutOutcome::Completed { .. }));
    let (secured, _) = capacity_records(&report);
    assert_eq!(secured, vec![false, false, false]);
    assert!(
        driver
            .bounds_applied()
            .iter()
            .all(|(_, b)| !matches!(b, Some(ReplicaBound::Cap { .. })))
    );
    assert_eq!(RolloutFixture::canary_weights(&report), vec![0.25, 0.5]);
}

/// The model is short of GPUs (its load needs 9 replicas, it holds 6) and
/// the cluster is full. Swapping would cut the outgoing pool below its own
/// demand, so the step holds with a reason instead; it never rolls back and
/// never caps the outgoing pool. The hold is bounded by `hold.timeout_ms`.
#[tokio::test]
async fn e2e_capacity_holds_when_the_model_is_short() {
    let fx = RolloutFixture::start().await;
    let driver = AllocatorDriver::new(&fx, 8, 6, 2, 9);
    let orchestrator = RolloutOrchestrator::new(
        fx.cluster.gds_client.clone(),
        driver.clone(),
        AlwaysHealthyGate,
        capacity_config(vec![0.5]),
    )
    .unwrap();
    let err = orchestrator.replace_dgd(fx.request()).await.unwrap_err();
    match err {
        RolloutError::HoldTimeout {
            canary_weight,
            reason,
            ..
        } => {
            assert_eq!(canary_weight, 0.0);
            assert_eq!(reason, gp_rollout::HOLD_NO_SWAP);
        }
        other => panic!("expected HoldTimeout, got {other:?}"),
    }
    assert_eq!(driver.target(&fx.v1), 6, "outgoing pool never cut");
    assert!(
        driver
            .bounds_applied()
            .iter()
            .all(|(_, b)| !matches!(b, Some(ReplicaBound::Cap { .. })))
    );
}

/// A driver without capacity reporting cannot run capacity-aware steps.
#[tokio::test]
async fn e2e_capacity_steps_require_a_capacity_driver() {
    let fx = RolloutFixture::start().await;
    let driver = MockDeploymentDriver::new();
    driver.register_existing_pool(fx.v1.clone());
    let orchestrator = RolloutOrchestrator::new(
        fx.cluster.gds_client.clone(),
        driver,
        AlwaysHealthyGate,
        capacity_config(vec![0.5]),
    )
    .unwrap();
    let err = orchestrator.replace_dgd(fx.request()).await.unwrap_err();
    assert!(matches!(err, RolloutError::InvalidConfig { .. }), "{err:?}");
}

/// Gate that passes and records whether the model was short of GPUs.
#[derive(Clone, Default)]
struct RecordingGate {
    model_short: Arc<std::sync::Mutex<Vec<bool>>>,
}

#[async_trait::async_trait]
impl CanaryHealthGate for RecordingGate {
    async fn evaluate(
        &self,
        ctx: &CanaryStepContext,
    ) -> Result<CanaryHealthDecision, RolloutError> {
        self.model_short.lock().unwrap().push(ctx.model_short);
        Ok(CanaryHealthDecision::Healthy)
    }
}

/// Demand rises after the first step, so the outgoing pool wants more GPUs
/// than the full cluster can give. The gate is told the model is short
/// (which turns a latency regression into a hold), and the last step holds
/// instead of cutting the outgoing pool below its demand.
#[tokio::test]
async fn e2e_capacity_reports_model_shortage_to_the_gate() {
    let fx = RolloutFixture::start().await;
    let driver = AllocatorDriver::new(&fx, 10, 6, 2, 6);
    driver.change_load_at(0.25, 16);
    let gate = RecordingGate::default();
    let orchestrator = RolloutOrchestrator::new(
        fx.cluster.gds_client.clone(),
        driver.clone(),
        gate.clone(),
        capacity_config(vec![0.25]),
    )
    .unwrap();
    let err = orchestrator.replace_dgd(fx.request()).await.unwrap_err();
    assert_eq!(*gate.model_short.lock().unwrap(), vec![true]);
    match err {
        RolloutError::HoldTimeout {
            canary_weight,
            reason,
            ..
        } => {
            assert_eq!(canary_weight, 0.25);
            assert_eq!(reason, gp_rollout::HOLD_NO_SWAP);
        }
        other => panic!("expected HoldTimeout, got {other:?}"),
    }
}

/// After the first step the model's demand quadruples and the outgoing pool
/// grows to serve it, while the replacement is capped at 2 replicas. Its ready
/// share of the model falls to 2/13, below the 0.25 it already serves. The
/// committed weight stays at 0.25: sessions that moved never move back.
#[tokio::test]
async fn e2e_canary_weight_never_lowered_when_the_outgoing_pool_grows() {
    let fx = RolloutFixture::start().await;
    let driver = AllocatorDriver::new(&fx, 20, 4, 2, 4);
    driver.set_canary_max(2);
    driver.change_load_at(0.25, 16);
    let orchestrator = RolloutOrchestrator::new(
        fx.cluster.gds_client.clone(),
        driver.clone(),
        AlwaysHealthyGate,
        capacity_config(vec![0.25, 0.5]),
    )
    .unwrap();
    let report = orchestrator.replace_dgd(fx.request()).await.unwrap();
    assert!(matches!(report.outcome, RolloutOutcome::Completed { .. }));
    let weights = RolloutFixture::canary_weights(&report);
    assert_eq!(weights, vec![0.25, 0.25]);
    assert!(weights.windows(2).all(|w| w[1] >= w[0]));
}

/// Runs a rollout whose second step holds on a GPU shortage: the first step
/// (0.1) gets the one free GPU, then the model's load grows to 9 replicas
/// while it holds 7, so the 0.5 step can neither surge nor swap. The hold
/// times out and rolls back.
async fn held_rollout(raise: bool) -> (RolloutFixture, AllocatorDriver, RolloutReport) {
    let fx = RolloutFixture::start().await;
    let driver = AllocatorDriver::new(&fx, 9, 6, 2, 6);
    driver.change_load_at(0.1, 9);
    let mut config = capacity_config(vec![0.1, 0.5]);
    config.hold.on_timeout = HoldTimeoutAction::Rollback;
    if let Some(capacity) = config.capacity.as_mut() {
        capacity.raise_weight_while_held = raise;
    }
    let orchestrator = RolloutOrchestrator::new(
        fx.cluster.gds_client.clone(),
        driver.clone(),
        AlwaysHealthyGate,
        config,
    )
    .unwrap();
    let report = orchestrator.replace_dgd(fx.request()).await.unwrap();
    (fx, driver, report)
}

/// With `raise_weight_while_held`, a step held on a GPU shortage raises the
/// committed weight from the judged 0.1 to the canary's ready share (1 of 7
/// GPUs), never to the held step's 0.5. Off (the default), the weight stays
/// at 0.1. Either way the rollback returns all traffic to the outgoing pool
/// and the outgoing pool is never capped.
#[tokio::test]
async fn e2e_held_step_raises_the_weight_to_the_ready_share_only_when_enabled() {
    for raise in [false, true] {
        let (fx, driver, report) = held_rollout(raise).await;
        match &report.outcome {
            RolloutOutcome::RolledBack { reason, .. } => {
                assert!(reason.ends_with(gp_rollout::HOLD_NO_SWAP), "{reason}");
            }
            other => panic!("expected rollback, got {other:?}"),
        }
        let weights = RolloutFixture::canary_weights(&report);
        if raise {
            assert_eq!(weights, vec![0.1, 1.0 / 7.0]);
        } else {
            assert_eq!(weights, vec![0.1]);
        }
        let doc = fx
            .cluster
            .gds_client
            .routing_policy()
            .await
            .unwrap()
            .document
            .unwrap();
        let bindings: Vec<_> = doc.bindings_for(&fx.vpid).collect();
        assert_eq!(bindings.len(), 1, "{bindings:?}");
        assert_eq!(bindings[0].physical_pool, fx.v1);
        assert_eq!(bindings[0].weight, 1.0);
        assert!(
            driver
                .bounds_applied()
                .iter()
                .all(|(_, b)| !matches!(b, Some(ReplicaBound::Cap { .. })))
        );
    }
}

/// The first step is never raised: with nothing judged yet, a held first
/// step keeps the canary at weight 0.
#[tokio::test]
async fn e2e_held_first_step_is_not_raised() {
    let fx = RolloutFixture::start().await;
    // Load 9 on 6 replicas (the outgoing pool's maximum), one free GPU: the
    // canary gets it, ready share 1/6, but the model is short, so the 0.5
    // step holds before any weight is committed.
    let driver = AllocatorDriver::new(&fx, 9, 6, 2, 9);
    driver.set_max(&fx.v1, 6);
    let mut config = capacity_config(vec![0.5]);
    if let Some(capacity) = config.capacity.as_mut() {
        capacity.raise_weight_while_held = true;
    }
    let orchestrator = RolloutOrchestrator::new(
        fx.cluster.gds_client.clone(),
        driver.clone(),
        AlwaysHealthyGate,
        config,
    )
    .unwrap();
    let err = orchestrator.replace_dgd(fx.request()).await.unwrap_err();
    match err {
        RolloutError::HoldTimeout { canary_weight, .. } => assert_eq!(canary_weight, 0.0),
        other => panic!("expected HoldTimeout, got {other:?}"),
    }
    assert_eq!(driver.target(&fx.v2), 1, "the canary had a ready replica");
}

// ---------------------------------------------------------------------------
// Capacity-neutral steps.
// ---------------------------------------------------------------------------

fn neutral_config(max_surge: u32) -> RolloutConfig {
    let mut config = capacity_config(vec![0.1]);
    if let Some(capacity) = config.capacity.as_mut() {
        capacity.max_surge_replicas = Some(max_surge);
    }
    config
}

/// Old pool of 16 replicas, 40 GPUs (spare room for a full second copy), an
/// outgoing pool that never shrinks on its own and replicas that take three
/// capacity reads to start.
fn neutral_driver(fx: &RolloutFixture) -> AllocatorDriver {
    let driver = AllocatorDriver::new(fx, 40, 16, 2, 16);
    driver.freeze_outgoing_demand();
    driver.set_startup_reconciles(2);
    driver
}

/// Granted replicas never exceed `max_granted`; ready never drop below `n`.
fn assert_capacity_neutral(driver: &AllocatorDriver, n: u32, max_granted: u32) {
    let history = driver.model_history();
    let peak = history.iter().map(|(g, _)| *g).max().unwrap();
    let min_ready = history.iter().map(|(_, r)| *r).min().unwrap();
    assert!(
        peak <= max_granted,
        "granted {peak} > {max_granted}: {history:?}"
    );
    assert!(min_ready >= n, "ready {min_ready} < {n}: {history:?}");
}

/// With spare GPUs for a full second copy, capacity-neutral steps still grow
/// the replacement 4 replicas at a time and cap the outgoing pool after each
/// judged step. Each weight is the replacement's share of both pools' ready
/// replicas (4 of 20, then 4 of 16 once the outgoing pool is down to 12, then
/// 8 of 20, ...), so a replica of either version carries the same load. The
/// model never holds more than N + k replicas and never fewer than N ready.
#[tokio::test]
async fn e2e_capacity_neutral_rollout_stays_within_n_plus_surge() {
    let fx = RolloutFixture::start().await;
    let driver = neutral_driver(&fx);
    let orchestrator = RolloutOrchestrator::new(
        fx.cluster.gds_client.clone(),
        driver.clone(),
        AlwaysHealthyGate,
        neutral_config(4),
    )
    .unwrap();
    let report = orchestrator.replace_dgd(fx.request()).await.unwrap();

    assert_eq!(
        report.outcome,
        RolloutOutcome::Completed {
            active_pool: fx.v2.clone(),
            decommissioned_pool: fx.v1.clone(),
        }
    );
    // `canary_weights` ([0.1]) is ignored.
    assert_eq!(
        RolloutFixture::canary_weights(&report),
        vec![0.2, 0.25, 0.4, 0.5, 0.6, 0.75]
    );
    let floor = |replicas| Some(ReplicaBound::Floor { replicas });
    let cap = |replicas| Some(ReplicaBound::Cap { replicas });
    assert_eq!(
        driver.bounds_applied(),
        vec![
            (fx.v2.clone(), floor(4)),
            (fx.v1.clone(), cap(16)),
            (fx.v1.clone(), cap(12)),
            (fx.v2.clone(), floor(8)),
            (fx.v1.clone(), cap(8)),
            (fx.v2.clone(), floor(12)),
            (fx.v1.clone(), cap(4)),
            (fx.v2.clone(), floor(16)),
            // Cutover releases the replacement's floor; the outgoing pool
            // stays capped until teardown.
            (fx.v2.clone(), None),
        ]
    );
    // Each cap follows the judged weight commit of its step.
    let order: Vec<String> = report
        .steps
        .iter()
        .filter_map(|s| match &s.kind {
            RolloutStepKind::CanaryWeightCommit { weight, .. } => Some(format!("w{weight}")),
            RolloutStepKind::CanaryHealthCheck { .. } => Some("gate".to_string()),
            RolloutStepKind::CapacityBound {
                bound: Some(ReplicaBound::Cap { replicas }),
                ..
            } => Some(format!("cap{replicas}")),
            _ => None,
        })
        .collect();
    assert_eq!(
        order,
        [
            "cap16", "w0.2", "gate", "cap12", "w0.25", "w0.4", "gate", "cap8", "w0.5", "w0.6",
            "gate", "cap4", "w0.75"
        ]
    );
    assert_capacity_neutral(&driver, 16, 16 + 4);
    assert_eq!(driver.target(&fx.v2), 16);
    assert!(driver.inner.is_torn_down(&fx.v1));
}

/// Five replicas with a surge of two: 2 of 7, 2 of 5, 4 of 7, 4 of 5, then
/// cutover.
#[tokio::test]
async fn e2e_capacity_neutral_uneven_steps() {
    let fx = RolloutFixture::start().await;
    let driver = AllocatorDriver::new(&fx, 20, 5, 2, 5);
    driver.freeze_outgoing_demand();
    driver.set_startup_reconciles(1);
    let orchestrator = RolloutOrchestrator::new(
        fx.cluster.gds_client.clone(),
        driver.clone(),
        AlwaysHealthyGate,
        neutral_config(2),
    )
    .unwrap();
    let report = orchestrator.replace_dgd(fx.request()).await.unwrap();
    assert!(matches!(report.outcome, RolloutOutcome::Completed { .. }));
    assert_eq!(
        RolloutFixture::canary_weights(&report),
        vec![2.0 / 7.0, 0.4, 4.0 / 7.0, 0.8]
    );
    assert_capacity_neutral(&driver, 5, 5 + 2);
    assert_eq!(driver.target(&fx.v2), 5);
}

/// Rolls back a 16-replica rollout with a surge of 4 at its second step: the
/// outgoing pool is capped at 12 and the replacement has 8 ready at weight
/// 0.4 when `second` fails the health check.
async fn neutral_rollback_at_step_two(
    fx: &RolloutFixture,
    driver: &AllocatorDriver,
    second: CanaryTelemetry,
) -> RolloutReport {
    let gate = ThresholdHealthGate::new(
        default_thresholds(),
        SequenceTelemetrySource::new([healthy_telemetry(), second]),
    )
    .unwrap();
    let orchestrator = RolloutOrchestrator::new(
        fx.cluster.gds_client.clone(),
        driver.clone(),
        gate,
        neutral_config(4),
    )
    .unwrap();
    let report = orchestrator.replace_dgd(fx.request()).await.unwrap();
    assert!(
        matches!(report.outcome, RolloutOutcome::RolledBack { .. }),
        "{:?}",
        report.outcome
    );
    report
}

fn step_position(report: &RolloutReport, pred: &dyn Fn(&RolloutStepKind) -> bool) -> usize {
    report.steps.iter().position(|s| pred(&s.kind)).unwrap()
}

/// Only the outgoing pool remains bound, the replacement is torn down and
/// the outgoing pool is back at 16.
async fn assert_rolled_back_to_16(fx: &RolloutFixture, driver: &AllocatorDriver) {
    assert_eq!(driver.target(&fx.v1), 16);
    assert!(driver.inner.is_torn_down(&fx.v2));
    let doc = fx
        .cluster
        .gds_client
        .routing_policy()
        .await
        .unwrap()
        .document
        .unwrap();
    let bindings: Vec<_> = doc.bindings_for(&fx.vpid).collect();
    assert_eq!(bindings.len(), 1);
    assert_eq!(bindings[0].physical_pool, fx.v1);
}

fn degraded() -> CanaryTelemetry {
    CanaryTelemetry {
        goodrate: 0.5,
        ..healthy_telemetry()
    }
}

/// The cluster has exactly N + k GPUs for the model (16 + 4, plus 2 for
/// another model) and the second step fails on latency. The rollback runs the
/// steps in reverse: the replacement shrinks from 8 to 4 (its traffic moving
/// first, to 4 of 16), the freed GPUs grow the outgoing pool back to 16, and
/// only then does the rest of the traffic return and the replacement go. The
/// model never holds more than 20 replicas and never fewer than 16 ready: on
/// a full cluster a replacement replica must stop before an outgoing one can
/// start, so the 20 ready at the rollback's start dip to N, never below.
#[tokio::test]
async fn e2e_capacity_neutral_rollback_on_a_full_cluster_restores_the_outgoing_pool() {
    let fx = RolloutFixture::start().await;
    let driver = AllocatorDriver::new(&fx, 16 + 4 + 2, 16, 2, 16);
    driver.freeze_outgoing_demand();
    driver.set_startup_reconciles(2);
    let report = neutral_rollback_at_step_two(&fx, &driver, degraded()).await;

    assert_eq!(
        RolloutFixture::canary_weights(&report),
        vec![0.2, 0.25, 0.4, 0.25]
    );
    let restored = step_position(&report, &|k| {
        matches!(
            k,
            RolloutStepKind::OutgoingRestored {
                replicas: 16,
                ready_replicas: 16,
                ..
            }
        )
    });
    let weight_back = step_position(&report, &|k| {
        matches!(k, RolloutStepKind::InstantRollbackCommit { .. })
    });
    assert!(restored < weight_back, "{:?}", report.steps);

    let floor = |replicas| Some(ReplicaBound::Floor { replicas });
    let cap = |replicas| Some(ReplicaBound::Cap { replicas });
    let applied = driver.bounds_applied();
    let reverse = applied
        .iter()
        .rposition(|b| b == &(fx.v1.clone(), cap(12)))
        .unwrap();
    assert_eq!(
        applied[reverse + 1..],
        [
            (fx.v2.clone(), floor(8)),
            (fx.v1.clone(), floor(12)),
            (fx.v2.clone(), cap(4)),
            (fx.v1.clone(), floor(16)),
            (fx.v1.clone(), None),
            (fx.v2.clone(), None),
        ]
    );
    assert_capacity_neutral(&driver, 16, 16 + 4);
    assert_rolled_back_to_16(&fx, &driver).await;
}

/// On a cluster with room for a second copy the reverse still moves 4
/// replicas at a time and keeps at least 16 ready.
#[tokio::test]
async fn e2e_capacity_neutral_rollback_with_spare_gpus() {
    let fx = RolloutFixture::start().await;
    let driver = neutral_driver(&fx);
    let report = neutral_rollback_at_step_two(&fx, &driver, degraded()).await;
    assert_eq!(
        RolloutFixture::canary_weights(&report),
        vec![0.2, 0.25, 0.4, 0.25]
    );
    // The outgoing pool's own demand (16) may take spare GPUs beyond its
    // rollout floor, so only the ready level is capacity-neutral here.
    assert_capacity_neutral(&driver, 16, 16 + 8);
    assert_rolled_back_to_16(&fx, &driver).await;
}

/// A replacement that fails requests leaves at once when the outgoing pool's
/// ready replicas can carry all traffic: its 12 serve 0.6 of the load with a
/// demand of 6, so all of it needs 10. The outgoing pool regrows to 16 after
/// the replacement's teardown frees its GPUs.
#[tokio::test]
async fn e2e_capacity_neutral_error_rollback_returns_traffic_at_once() {
    let fx = RolloutFixture::start().await;
    let driver = AllocatorDriver::new(&fx, 16 + 4 + 2, 16, 2, 16);
    driver.freeze_outgoing_demand();
    driver.set_startup_reconciles(2);
    driver.report_outgoing_demand(6);
    let erroring = CanaryTelemetry {
        error_rate: 0.5,
        ..healthy_telemetry()
    };
    let report = neutral_rollback_at_step_two(&fx, &driver, erroring).await;

    assert_eq!(
        RolloutFixture::canary_weights(&report),
        vec![0.2, 0.25, 0.4]
    );
    let teardown = step_position(&report, &|k| {
        matches!(k, RolloutStepKind::TeardownPool { .. })
    });
    let restored = step_position(&report, &|k| {
        matches!(
            k,
            RolloutStepKind::OutgoingRestored {
                replicas: 16,
                ready_replicas: 16,
                ..
            }
        )
    });
    assert!(teardown < restored, "{:?}", report.steps);
    assert_rolled_back_to_16(&fx, &driver).await;
}

/// A driver that cannot report capacity is refused before anything is
/// deployed.
#[tokio::test]
async fn e2e_capacity_neutral_requires_a_capacity_driver() {
    let fx = RolloutFixture::start().await;
    let driver = MockDeploymentDriver::new();
    driver.register_existing_pool(fx.v1.clone());
    let orchestrator = RolloutOrchestrator::new(
        fx.cluster.gds_client.clone(),
        driver.clone(),
        AlwaysHealthyGate,
        neutral_config(4),
    )
    .unwrap();
    let err = orchestrator.replace_dgd(fx.request()).await.unwrap_err();
    assert!(matches!(err, RolloutError::InvalidConfig { .. }), "{err:?}");
    assert!(!driver.is_deployed(&fx.v2));
}
