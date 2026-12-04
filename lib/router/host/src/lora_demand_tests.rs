// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real scheduler bookings and endpoint demand sockets, without worker inference.

use super::*;
use crate::{lora_demand::LoraDemand, lora_routing::LoraKvPolicy};
use dynamo_frontend_protocols::request_state::tracker::WORKER_TYPE_DECODE;
use dynamo_lora::{
    LoadEstimator, LoraFilter, LoraInfo, LoraRoutingTable, LoraStateTracker,
    state_tracker::LoraWorkerProjection,
};
use dynamo_runtime::{
    DistributedRuntime, Runtime, config::environment_names::zmq_broker as broker,
    distributed::DistributedConfig,
};
use std::time::Duration;
use tokio::sync::watch;

const ALPHA: &str = "dyn-lora-registered-legacy-alias";
const BETA: &str = "legacy-beta";
const PROBES: [&str; 2] = ["socket-probe-a", "socket-probe-b"];

struct TestFrontend {
    router: KvRouter,
    demand: Arc<LoraDemand>,
}

impl TestFrontend {
    async fn new(endpoint: &Endpoint) -> Self {
        let demand = LoraDemand::new(Arc::new(LoadEstimator::new()));
        let state_tracker = LoraStateTracker::new();
        let adapters: Vec<_> = [ALPHA, BETA, PROBES[0], PROBES[1]]
            .into_iter()
            .map(|name| LoraInfo {
                name: name.into(),
                max_gpu_lora_count: Some(8),
            })
            .collect();
        state_tracker.replace_endpoint_projection(
            (0..3)
                .map(|id| {
                    (
                        WorkerWithDpRank::new(id, 0),
                        LoraWorkerProjection {
                            capacity: 8,
                            loras: adapters.clone(),
                            is_registration_required: false,
                        },
                    )
                })
                .collect(),
        );
        let filter = Arc::new(LoraFilter::new(LoraRoutingTable::new(), state_tracker));
        // Synthetic workers have no endpoint records to reconcile against.
        let monitor = CancellationToken::new();
        monitor.cancel();
        let client = endpoint.client_with_cancellation(monitor).await.unwrap();
        client.override_discovered_instances(vec![0, 1, 2]);
        client.override_instance_avail(vec![0, 1, 2]);
        let (_workers_tx, workers) = watch::channel(
            (0..3)
                .map(|id| (id, ModelRuntimeConfig::default()))
                .collect(),
        );
        let config = KvRouterConfig {
            router_replica_sync: false,
            router_track_prefill_tokens: false,
            use_kv_events: false,
            skip_initial_worker_wait: true,
            ..Default::default()
        };
        let mut router = KvRouter::new_with_worker_role(
            endpoint.clone(),
            client,
            workers,
            None,
            2,
            SelectionPolicySource::Registry,
            Some(config),
            None,
            Some(WorkerType::Decode),
            WORKER_TYPE_DECODE,
            Some("two-router-demand".into()),
            false,
            None,
            Some(filter.clone()),
        )
        .await
        .unwrap();
        assert_eq!(
            router.client().available_instance_ids().as_deref(),
            Some(&HashSet::from([0, 1, 2]))
        );
        assert!(router.admission_policy.as_ref().unwrap().demand().is_none());
        router.admission_policy = Some(LoraKvPolicy::kv(filter, Some(demand.clone())));
        Self { router, demand }
    }
}

async fn select(
    router: &KvRouter,
    id: &str,
    name: &str,
    tracked: bool,
) -> AdmittedFindBestMatchOutcome {
    router
        .find_best_match_details_with_policy_class_admitted(
            Some(id),
            &[1, 2],
            None,
            None,
            tracked,
            false,
            Some(name.into()),
            None,
            0.0,
            0,
            None,
            None,
            None,
            None,
            None,
            RoutingConstraints::default(),
        )
        .await
        .unwrap_or_else(|error| {
            panic!(
                "selection failed for request {id}, adapter {name}, available {:?}: {error}",
                router.client().available_instance_ids()
            )
        })
}

async fn enroll(router: &KvRouter, id: &str, name: &str) {
    let (_, booking) = select(router, id, name, true).await.into_parts();
    router
        .enroll_public_request_attempt(booking.expect("tracked selection owns a booking"), None)
        .await
        .unwrap();
}

fn counts(frontend: &TestFrontend, name: &str) -> (u64, usize) {
    let estimator = &frontend.demand.estimator;
    (
        estimator
            .get_raw_arrival_counts()
            .get(name)
            .copied()
            .unwrap_or_default(),
        estimator
            .get_inflight_counts()
            .get(name)
            .copied()
            .unwrap_or_default(),
    )
}

async fn wait_for_counts(frontends: &[TestFrontend; 2], name: &str, expected: (u64, usize)) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while !frontends
            .iter()
            .all(|frontend| counts(frontend, name) == expected)
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap_or_else(|_| {
        panic!(
            "demand for {name} did not converge to {expected:?}: {:?}",
            frontends
                .iter()
                .map(|frontend| counts(frontend, name))
                .collect::<Vec<_>>()
        )
    });
}

async fn native_bookings(router: &KvRouter) -> usize {
    router
        .get_potential_loads(&[1, 2], None, None, None, None)
        .await
        .unwrap()
        .iter()
        .map(|worker| worker.active_requests)
        .sum()
}

async fn warm_sockets(frontends: &[TestFrontend; 2]) {
    let mut probes = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), async {
        for round in 0.. {
            let ids = [format!("probe-a-{round}"), format!("probe-b-{round}")];
            for (index, frontend) in frontends.iter().enumerate() {
                enroll(&frontend.router, &ids[index], PROBES[index]).await;
            }
            probes.push(ids);
            tokio::time::sleep(Duration::from_millis(100)).await;
            let ready =
                counts(&frontends[0], PROBES[1]).0 > 0 && counts(&frontends[1], PROBES[0]).0 > 0;
            if ready {
                break;
            }
        }
    })
    .await
    .expect("both real demand subscriptions must observe peer probe bookings");
    // With all accepts preceding all releases, zero also drains earlier accepts.
    for ids in probes {
        for (index, frontend) in frontends.iter().enumerate() {
            frontend.router.free(&ids[index]).await.unwrap();
        }
    }
    tokio::time::timeout(Duration::from_secs(5), async {
        while frontends
            .iter()
            .any(|frontend| !frontend.demand.estimator.get_inflight_counts().is_empty())
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("probe frees must propagate before the measured bookings");
}

async fn exercise_exclusions(frontends: &[TestFrontend; 2]) {
    let runtime_key = dynamo_lora::runtime::adapter_key("base", "custom:///opaque");
    for frontend in frontends {
        let query = select(&frontend.router, "query", ALPHA, false).await;
        assert!(query.booking.is_none());
        for name in ["unregistered", runtime_key.as_str()] {
            enroll(&frontend.router, name, name).await;
            frontend.router.free(name).await.unwrap();
            assert_eq!(counts(frontend, name), (0, 0));
        }
        assert_eq!(counts(frontend, ALPHA), (0, 0));
        assert_eq!(native_bookings(&frontend.router).await, 0);
    }
}

async fn exercise_accepted_lifecycle(frontends: &[TestFrontend; 2]) {
    let left = &frontends[0].router;
    let right = &frontends[1].router;
    let admitted = select(left, "held", ALPHA, true).await;
    wait_for_counts(frontends, ALPHA, (1, 1)).await;
    let (_, booking) = admitted.into_parts();
    left.enroll_public_request_attempt(booking.unwrap(), None)
        .await
        .unwrap();
    wait_for_counts(frontends, ALPHA, (1, 1)).await;
    for id in ["alpha-2", "alpha-3"] {
        enroll(left, id, ALPHA).await;
    }
    right
        .add_request(
            "beta-1".into(),
            &[1, 2],
            None,
            0,
            None,
            WorkerWithDpRank::new(0, 0),
            Some(BETA.into()),
            None,
            None,
        )
        .await;
    wait_for_counts(frontends, ALPHA, (3, 3)).await;
    wait_for_counts(frontends, BETA, (1, 1)).await;
    assert_eq!(native_bookings(left).await, 3);
    assert_eq!(native_bookings(right).await, 1);

    left.free("held").await.unwrap();
    wait_for_counts(frontends, ALPHA, (3, 2)).await;
    for id in ["alpha-2", "alpha-3"] {
        left.free(id).await.unwrap();
    }
    right.free("beta-1").await.unwrap();
    wait_for_counts(frontends, ALPHA, (3, 0)).await;
    wait_for_counts(frontends, BETA, (1, 0)).await;

    let abandoned = select(left, "abandoned", ALPHA, true).await;
    wait_for_counts(frontends, ALPHA, (4, 1)).await;
    drop(abandoned);
    wait_for_counts(frontends, ALPHA, (4, 0)).await;
    enroll(right, "held", ALPHA).await;
    wait_for_counts(frontends, ALPHA, (5, 1)).await;
    right.free("held").await.unwrap();
    wait_for_counts(frontends, ALPHA, (5, 0)).await;
}

#[tokio::test]
#[serial_test::serial]
async fn two_kv_routers_share_accepted_demand_without_replica_sync() {
    temp_env::async_with_vars(
        [
            (broker::DYN_ZMQ_BROKER_URL, None),
            (broker::DYN_ZMQ_BROKER_ENABLED, None),
            ("DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS", Some("300")),
        ],
        async {
            let drt = DistributedRuntime::new(
                Runtime::from_current().unwrap(),
                DistributedConfig::process_local(),
            )
            .await
            .unwrap();
            let endpoint = drt
                .namespace(format!("kv-lora-demand-{}", uuid::Uuid::new_v4()))
                .unwrap()
                .component("workers")
                .unwrap()
                .endpoint("generate");
            let frontends = [
                TestFrontend::new(&endpoint).await,
                TestFrontend::new(&endpoint).await,
            ];
            assert_eq!(
                frontends[0].router.client().endpoint.id(),
                frontends[1].router.client().endpoint.id()
            );
            for frontend in &frontends {
                assert!(!frontend.router.kv_router_config.router_replica_sync);
                frontend.demand.start(endpoint.clone());
            }
            warm_sockets(&frontends).await;
            exercise_exclusions(&frontends).await;
            exercise_accepted_lifecycle(&frontends).await;
            for frontend in &frontends {
                assert!(frontend.demand.estimator.get_inflight_counts().is_empty());
                assert_eq!(native_bookings(&frontend.router).await, 0);
            }
            drop(frontends);
            drt.shutdown();
        },
    )
    .await;
}
