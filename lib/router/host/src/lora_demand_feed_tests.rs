// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::collections::HashMap;

fn event(attempt: u64, kind: DemandKind) -> DemandEvent {
    DemandEvent {
        incarnation: 7,
        attempt,
        adapter: "adapter".into(),
        kind,
    }
}

#[test]
fn local_leases_count_bookings_and_release_on_drop() {
    let demand = LoraDemand::new(Arc::new(LoadEstimator::new()));
    let first = demand.begin("adapter".into());
    let retry = demand.begin("adapter".into());
    assert_eq!(demand.estimator.get_raw_arrival_counts()["adapter"], 2);
    assert_eq!(demand.estimator.get_inflight_counts()["adapter"], 2);
    drop(first);
    assert_eq!(demand.estimator.get_inflight_counts()["adapter"], 1);
    drop(retry);
    assert!(demand.estimator.get_inflight_counts().is_empty());
}

#[test]
fn local_only_demand_does_not_queue_unpublished_events() {
    let demand = LoraDemand::new(Arc::new(LoadEstimator::new()));
    for _ in 0..=CAPACITY / 2 {
        drop(demand.begin("adapter".into()));
    }
    assert!(!demand.queue_failed.load(Ordering::Relaxed));
    assert!(demand.estimator.get_inflight_counts().is_empty());
    assert_eq!(
        demand.estimator.get_raw_arrival_counts()["adapter"],
        (CAPACITY / 2 + 1) as u64,
    );
}

#[test]
fn reconnect_backoff_ignores_flapping_and_resets_after_stable_uptime() {
    let mut backoff = Backoff::new(INITIAL_BACKOFF, MAX_BACKOFF);
    let mut failures = FailureStreak::default();
    for _ in 0..10 {
        backoff.next_delay();
    }
    assert!(failures.fail());
    reset_reconnect_after_uptime(INITIAL_BACKOFF, &mut backoff, &mut failures);
    assert_eq!(backoff.next_delay(), MAX_BACKOFF);
    assert_eq!(failures.failures(), 1);
    reset_reconnect_after_uptime(MAX_BACKOFF, &mut backoff, &mut failures);
    assert_eq!(backoff.next_delay(), INITIAL_BACKOFF);
    assert_eq!(failures.failures(), 0);
    assert!(failures.fail());
}

#[tokio::test]
async fn peer_demand_expires_while_connection_or_backoff_is_waiting() {
    tokio::time::pause();
    let estimator = Arc::new(LoadEstimator::new());
    let expiry = Duration::from_secs(10);
    let mut peers = PeerDemand::new(estimator.clone(), 4, expiry);
    peers.apply(event(1, DemandKind::Accepted), Instant::now());
    peers.expire_while(tokio::time::sleep(expiry * 2)).await;
    assert!(estimator.get_inflight_counts().is_empty());
    assert_eq!(estimator.get_raw_arrival_counts()["adapter"], 1);
}

#[test]
fn renewals_restore_inflight_without_inventing_arrivals() {
    let estimator = Arc::new(LoadEstimator::new());
    let expiry = Duration::from_secs(10);
    let mut peers = PeerDemand::new(estimator.clone(), 4, expiry);
    let now = Instant::now();
    peers.apply(event(1, DemandKind::Renewed), now);
    assert_eq!(estimator.get_inflight_counts()["adapter"], 1);
    assert!(estimator.get_raw_arrival_counts().is_empty());
    peers.apply(event(1, DemandKind::Accepted), now);
    peers.apply(event(1, DemandKind::Accepted), now);
    assert_eq!(estimator.get_inflight_counts()["adapter"], 1);
    assert_eq!(estimator.get_raw_arrival_counts()["adapter"], 1);
    peers.expire(now + expiry);
    assert!(estimator.get_inflight_counts().is_empty());
    peers.apply(event(1, DemandKind::Renewed), now + expiry * 2);
    assert_eq!(estimator.get_inflight_counts()["adapter"], 1);
    assert_eq!(estimator.get_raw_arrival_counts()["adapter"], 1);
    peers.apply(event(1, DemandKind::Released), now + expiry * 2);
    peers.expire(now + expiry * 20);
    peers.apply(event(1, DemandKind::Renewed), now + expiry * 21);
    peers.apply(event(1, DemandKind::Accepted), now + expiry * 21);
    assert!(estimator.get_inflight_counts().is_empty());
    assert_eq!(estimator.get_raw_arrival_counts()["adapter"], 1);
}

#[test]
fn dropping_peer_state_releases_only_its_inflight_counts() {
    let estimator = Arc::new(LoadEstimator::new());
    estimator.increment_load("local");
    {
        let mut peers = PeerDemand::new(estimator.clone(), 4, Duration::from_secs(10));
        peers.apply(event(1, DemandKind::Accepted), Instant::now());
        assert_eq!(estimator.get_inflight_counts()["adapter"], 1);
    }
    assert_eq!(
        estimator.get_inflight_counts(),
        HashMap::from([("local".into(), 1)])
    );
    assert_eq!(estimator.get_raw_arrival_counts()["adapter"], 1);
}

#[test]
fn renewing_an_evicted_attempt_does_not_add_an_arrival() {
    let estimator = Arc::new(LoadEstimator::new());
    let mut peers = PeerDemand::new(estimator.clone(), 1, Duration::from_secs(10));
    let now = Instant::now();
    peers.apply(event(1, DemandKind::Accepted), now);
    peers.apply(event(2, DemandKind::Accepted), now);
    peers.apply(event(1, DemandKind::Renewed), now);
    assert_eq!(estimator.get_inflight_counts()["adapter"], 1);
    assert_eq!(estimator.get_raw_arrival_counts()["adapter"], 2);
}

#[test]
fn peer_events_deduplicate_and_release_before_accept_cannot_resurrect() {
    let estimator = Arc::new(LoadEstimator::new());
    let mut peers = PeerDemand::new(estimator.clone(), 4, Duration::from_secs(10));
    let now = Instant::now();
    for kind in [
        DemandKind::Accepted,
        DemandKind::Accepted,
        DemandKind::Released,
        DemandKind::Released,
        DemandKind::Accepted,
    ] {
        peers.apply(event(1, kind), now);
    }
    peers.apply(event(2, DemandKind::Released), now);
    peers.apply(event(2, DemandKind::Renewed), now);
    peers.apply(event(2, DemandKind::Accepted), now);
    assert_eq!(estimator.get_raw_arrival_counts()["adapter"], 1);
    assert!(estimator.get_inflight_counts().is_empty());
}

#[test]
fn peer_keepalive_expiry_and_capacity_are_bounded() {
    let estimator = Arc::new(LoadEstimator::new());
    let expiry = Duration::from_secs(10);
    let mut peers = PeerDemand::new(estimator.clone(), 2, expiry);
    let now = Instant::now();
    peers.apply(event(1, DemandKind::Accepted), now);
    peers.apply(event(1, DemandKind::Renewed), now + expiry / 2);
    peers.expire(now + expiry);
    assert_eq!(estimator.get_inflight_counts()["adapter"], 1);
    peers.expire(now + expiry * 2);
    assert!(estimator.get_inflight_counts().is_empty());
    assert_eq!(estimator.get_raw_arrival_counts()["adapter"], 1);
    for attempt in 2..20 {
        peers.apply(event(attempt, DemandKind::Accepted), now + expiry * 2);
        assert!(peers.attempts.len() <= 2);
        assert!(estimator.get_inflight_counts()["adapter"] <= 2);
    }
    peers.clear();
    assert!(estimator.get_inflight_counts().is_empty());
}

#[tokio::test]
async fn persistent_publication_failure_requests_reconnect_without_losing_pending_event() {
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};
    let drt = DistributedRuntime::new(
        Runtime::from_current().unwrap(),
        DistributedConfig::process_local(),
    )
    .await
    .unwrap();
    let endpoint = drt
        .namespace(format!("lora-retry-{}", uuid::Uuid::new_v4()))
        .unwrap()
        .component("worker")
        .unwrap()
        .endpoint("generate");
    let publisher = EventPublisher::for_endpoint(&endpoint, SUBJECT)
        .await
        .unwrap();
    let demand = LoraDemand::new(Arc::new(LoadEstimator::new()));
    demand.fail_all_publishes.store(true, Ordering::Relaxed);
    let (tx, mut receiver) = mpsc::channel(CAPACITY);
    demand.tx.set(tx).unwrap();
    let lease = demand.begin("adapter".into());
    let mut pending = None;
    let cancel = CancellationToken::new();
    tokio::time::pause();
    let result = tokio::time::timeout(
        Duration::from_secs(60),
        publish_demand(
            &Arc::downgrade(&demand),
            publisher,
            &mut receiver,
            &mut pending,
            Duration::from_secs(300),
            &cancel,
        ),
    )
    .await
    .expect("permanent publisher failure must trigger reconnection within bounded retry");
    assert!(result.is_err());
    assert!(matches!(pending.unwrap().kind, DemandKind::Accepted));
    drop(lease);
    drt.shutdown();
}

#[tokio::test]
async fn actual_event_plane_shares_skewed_demand_without_replica_sync() {
    use dynamo_runtime::config::environment_names::zmq_broker as broker;
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};
    temp_env::async_with_vars(
        [
            (broker::DYN_ZMQ_BROKER_URL, None::<&str>),
            (broker::DYN_ZMQ_BROKER_ENABLED, None::<&str>),
        ],
        async {
            let runtime = Runtime::from_current().unwrap();
            let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
                .await
                .unwrap();
            let endpoint = drt
                .namespace(format!("lora-demand-{}", uuid::Uuid::new_v4()))
                .unwrap()
                .component("worker")
                .unwrap()
                .endpoint("generate");
            let a = LoraDemand::new(Arc::new(LoadEstimator::new()));
            let b = LoraDemand::new(Arc::new(LoadEstimator::new()));
            let isolated = LoraDemand::new(Arc::new(LoadEstimator::new()));
            let expiry = Duration::from_millis(500);
            let tasks = [
                a.start_with_expiry(endpoint.clone(), expiry),
                b.start_with_expiry(endpoint.clone(), expiry),
                isolated.start_with_expiry(endpoint.component().endpoint("other"), expiry),
            ];
            // Establish both socket subscriptions before asserting arrival delivery.
            let probes = [a.begin("probe-a".into()), b.begin("probe-b".into())];
            tokio::time::timeout(Duration::from_secs(10), async {
                while a.estimator.get_inflight_counts().len() != 2
                    || b.estimator.get_inflight_counts().len() != 2
                {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("both demand subscriptions are live");
            drop(probes);
            tokio::time::timeout(Duration::from_secs(5), async {
                while !a.estimator.get_inflight_counts().is_empty()
                    || !b.estimator.get_inflight_counts().is_empty()
                {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .unwrap();
            for demand in [&a, &b] {
                demand.estimator.clear_rate_counter("probe-a");
                demand.estimator.clear_rate_counter("probe-b");
            }
            let mut observer = EventSubscriber::for_endpoint(&endpoint, SUBJECT)
                .await
                .unwrap()
                .typed::<DemandEvent>();
            let leases = [
                a.begin("alpha".into()),
                a.begin("alpha".into()),
                a.begin("alpha".into()),
                b.begin("beta".into()),
            ];
            let expected = HashMap::from([("alpha".into(), 3), ("beta".into(), 1)]);
            let expected_inflight = HashMap::from([("alpha".into(), 3), ("beta".into(), 1)]);
            tokio::time::timeout(Duration::from_secs(10), async {
                loop {
                    if a.estimator.get_raw_arrival_counts() == expected
                        && b.estimator.get_raw_arrival_counts() == expected
                    {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("peer demand converges over actual event sockets");
            assert_eq!(
                a.estimator.get_inflight_counts(),
                HashMap::from([("alpha".into(), 3), ("beta".into(), 1)])
            );
            assert_eq!(
                a.estimator.get_inflight_counts(),
                b.estimator.get_inflight_counts()
            );
            assert!(isolated.estimator.get_raw_arrival_counts().is_empty());

            // Make sends span multiple inbound events. An implementation that drops
            // its send future whenever subscriber.next() wins cannot renew or release.
            a.publish_delay_millis.store(10, Ordering::Relaxed);
            let flood_publisher = EventPublisher::for_endpoint(&endpoint, SUBJECT)
                .await
                .unwrap();
            let flood = tokio::spawn(async move {
                loop {
                    flood_publisher
                        .publish(&event(99, DemandKind::Unknown))
                        .await
                        .unwrap();
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            });
            let held_until = Instant::now() + expiry * 3 + expiry / 2;
            while Instant::now() < held_until {
                assert_eq!(a.estimator.get_inflight_counts(), expected_inflight);
                assert_eq!(b.estimator.get_inflight_counts(), expected_inflight);
                assert_eq!(a.estimator.get_raw_arrival_counts(), expected);
                assert_eq!(b.estimator.get_raw_arrival_counts(), expected);
                tokio::time::sleep(Duration::from_millis(10)).await;
            }

            let late = LoraDemand::new(Arc::new(LoadEstimator::new()));
            let late_task = late.start_with_expiry(endpoint.clone(), expiry);
            tokio::time::timeout(Duration::from_secs(5), async {
                while late.estimator.get_inflight_counts() != expected_inflight {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("late join learns live peer attempts from renewals");
            assert!(late.estimator.get_raw_arrival_counts().is_empty());
            late_task.abort();
            assert!(late_task.await.unwrap_err().is_cancelled());
            assert!(late.estimator.get_inflight_counts().is_empty());

            // The observer proves the failed Release is actually retried, not merely
            // hidden by peer expiry eventually decrementing the in-flight gauge.
            let failed_attempt = leases[0].attempt;
            a.fail_next_publish.store(true, Ordering::Relaxed);
            drop(leases);
            tokio::time::timeout(Duration::from_secs(10), async {
                loop {
                    let (_, event) = observer.next().await.unwrap().unwrap();
                    if event.incarnation == a.incarnation
                        && event.attempt == failed_attempt
                        && matches!(event.kind, DemandKind::Released)
                    {
                        break;
                    }
                }
            })
            .await
            .expect("failed Release is delivered after reconnect");
            assert!(!a.fail_next_publish.load(Ordering::Relaxed));
            tokio::time::timeout(Duration::from_secs(5), async {
                while !a.estimator.get_inflight_counts().is_empty()
                    || !b.estimator.get_inflight_counts().is_empty()
                {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("all local and peer leases release");
            assert_eq!(a.estimator.get_raw_arrival_counts(), expected);
            assert_eq!(
                a.estimator.get_raw_arrival_counts(),
                b.estimator.get_raw_arrival_counts()
            );
            flood.abort();
            assert!(flood.await.unwrap_err().is_cancelled());
            for task in tasks {
                task.abort();
            }
            drt.shutdown();
        },
    )
    .await;
}
