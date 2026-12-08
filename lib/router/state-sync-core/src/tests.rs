// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use super::*;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct TestRecord {
    key: String,
    value: u64,
    version: HlcVersion,
    deleted: bool,
}

#[test]
fn topic_namespacing_validates_segments() {
    let topic = StateSyncTopic::plugin("thunderagent", "programs.v1").unwrap();
    assert_eq!(topic.as_str(), "plugin.thunderagent.programs.v1");

    assert!(matches!(
        StateSyncTopic::plugin("", "programs"),
        Err(ReplicaBusError::InvalidTopic(_))
    ));
    assert!(matches!(
        StateSyncTopic::plugin("bad name", "programs"),
        Err(ReplicaBusError::InvalidTopic(_))
    ));
}

#[test]
fn hlc_clock_is_monotonic_idempotent_and_clamps_extreme_future_drift() {
    let time = Arc::new(ManualTimeSource::new(1_000));
    let clock =
        HlcClock::with_time_source_and_max_drift(42, Arc::clone(&time) as Arc<dyn TimeSource>, 500);

    let v1 = clock.tick();
    let v2 = clock.tick();
    assert!(v2 > v1);
    assert_eq!((v1.physical_ms, v1.logical), (1_000, 1));
    assert_eq!((v2.physical_ms, v2.logical), (1_000, 2));

    // Within max_drift (1_000 + 500): accepted and idempotent on duplicates.
    let remote = HlcTimestamp {
        physical_ms: 1_400,
        logical: 7,
    };
    assert!(clock.observe(remote));
    assert_eq!(clock.current(), remote);
    assert!(clock.observe(remote));
    assert_eq!(clock.current(), remote);

    // Beyond max_drift (1_000 + 500): rejected without poisoning local clock.
    let skewed = HlcTimestamp {
        physical_ms: 9_999_999,
        logical: 0,
    };
    assert!(!clock.observe(skewed));
    assert_eq!(clock.current(), remote);

    time.set_ms(2_000);
    let v3 = clock.tick();
    assert_eq!((v3.physical_ms, v3.logical), (2_000, 0));
}

#[test]
fn open_without_tokio_runtime_returns_no_runtime_without_leaking_registration() {
    let cluster = InMemoryReplicaCluster::new();
    let bus = cluster.new_replica_with_id(1);
    let topic = StateSyncTopic::plugin("demo", "no_rt").unwrap();

    let err =
        StateSyncHandle::<TestRecord>::open(bus.as_ref(), topic.clone(), None, Arc::new(|_, _| {}))
            .err()
            .expect("open outside Tokio runtime must return NoRuntime");
    assert_eq!(err, ReplicaBusError::NoRuntime);
    assert!(cluster.registered_replicas(topic.as_str()).is_empty());
}

#[test]
fn state_sync_handle_preserves_keyed_ops_for_kv_backends_and_recovers_gaps() {
    let cluster = InMemoryReplicaCluster::manual();
    let bus_a = cluster.new_replica_with_id(1);
    let bus_b = cluster.new_replica_with_id(2);
    let time = Arc::new(ManualTimeSource::new(10_000));
    let topic = StateSyncTopic::plugin("demo", "sessions.v1").unwrap();

    let store_a: Arc<Mutex<HashMap<String, TestRecord>>> = Arc::new(Mutex::new(HashMap::new()));
    let store_b: Arc<Mutex<HashMap<String, TestRecord>>> = Arc::new(Mutex::new(HashMap::new()));

    let snap_a = Arc::clone(&store_a);
    let (handle_a, mut drv_a) = StateSyncHandle::<TestRecord>::open_with_driver(
        bus_a.as_ref(),
        topic.clone(),
        Some(Arc::new(move || snap_a.lock().values().cloned().collect())),
        Arc::new(|_, _| {}),
        Arc::clone(&time) as Arc<dyn TimeSource>,
    )
    .unwrap();

    let apply_b = Arc::clone(&store_b);
    let (handle_b, mut drv_b) = StateSyncHandle::<TestRecord>::open_with_driver(
        bus_b.as_ref(),
        topic.clone(),
        None,
        Arc::new(move |ctx, event| match event {
            StateSyncEvent::Delta { item, .. } => {
                ctx.observe_version(item.version);
                let mut map = apply_b.lock();
                if map
                    .get(&item.key)
                    .is_none_or(|cur| item.version > cur.version)
                {
                    map.insert(item.key.clone(), item);
                }
            }
            StateSyncEvent::Snapshot { items, .. } => {
                let mut map = apply_b.lock();
                for item in items {
                    ctx.observe_version(item.version);
                    if map
                        .get(&item.key)
                        .is_none_or(|cur| item.version > cur.version)
                    {
                        map.insert(item.key.clone(), item);
                    }
                }
            }
            StateSyncEvent::SequenceGap { .. } => {}
        }),
        Arc::clone(&time) as Arc<dyn TimeSource>,
    )
    .unwrap();

    let ver1 = handle_a.next_version();
    let rec1 = TestRecord {
        key: "s1".to_string(),
        value: 42,
        version: ver1,
        deleted: false,
    };
    store_a.lock().insert("s1".to_string(), rec1.clone());
    handle_a
        .try_upsert("s1", &rec1, Some(Duration::from_secs(60)))
        .unwrap();

    let ops = cluster.recorded_ops();
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].2.key(), Some(b"s1".as_slice()));
    assert_eq!(ops[0].2.ttl_ms(), Some(60_000));

    // Drop the delta, then inject a SequenceGap on B -> B recovers via snapshot.
    assert!(cluster.drop_index(0));
    assert!(store_b.lock().is_empty());

    cluster.inject_gap(topic.as_str(), 2, 1, 1);
    drv_b.drain_pending();
    cluster.deliver_all();
    drv_b.drain_pending();
    assert_eq!(store_b.lock().get("s1"), Some(&rec1));
    assert_eq!(handle_b.clock(), ver1.timestamp());

    let ver2 = handle_a.next_version();
    let tomb = TestRecord {
        key: "s1".to_string(),
        value: 0,
        version: ver2,
        deleted: true,
    };
    store_a.lock().insert("s1".to_string(), tomb.clone());
    handle_a
        .try_delete("s1", &tomb, Some(Duration::from_secs(60)))
        .unwrap();
    assert!(matches!(
        cluster.recorded_ops().last().unwrap().2,
        ReplicaOp::Delete { .. }
    ));

    cluster.deliver_all();
    drv_a.drain_pending();
    drv_b.drain_pending();
    assert_eq!(store_b.lock().get("s1"), Some(&tomb));

    handle_a.shutdown_now();
    handle_b.shutdown_now();
    assert!(cluster.registered_replicas(topic.as_str()).is_empty());
}

#[test]
fn explicit_close_unregisters_topic_and_rejects_further_publishes() {
    let cluster = InMemoryReplicaCluster::new();
    let bus = cluster.new_replica_with_id(7);
    let ch = bus.open_channel(ChannelSpec::new("test.close")).unwrap();
    let (pub1, _sub) = ch.into_parts();
    let pub2 = pub1.clone();
    assert_eq!(cluster.registered_replicas("test.close"), vec![7]);

    pub1.close();
    assert!(cluster.registered_replicas("test.close").is_empty());
    assert_eq!(
        pub2.try_publish(vec![1, 2, 3]),
        Err(ReplicaPublishError::Closed)
    );
    assert_eq!(pub2.request_snapshot(), Err(ReplicaPublishError::Closed));
}

#[tokio::test]
async fn dropping_state_sync_handle_tears_down_task_without_reference_cycle() {
    let cluster = InMemoryReplicaCluster::new();
    let bus = cluster.new_replica_with_id(11);
    let topic = StateSyncTopic::plugin("demo", "drop_clean").unwrap();

    let handle = StateSyncHandle::<TestRecord>::open(
        bus.as_ref(),
        topic.clone(),
        None,
        Arc::new(|ctx, event| {
            if let StateSyncEvent::Delta { item, .. } = event {
                ctx.observe_version(item.version);
            }
        }),
    )
    .unwrap();
    assert_eq!(cluster.registered_replicas(topic.as_str()), vec![11]);

    // Dropping the handle (without calling shutdown_now explicitly) must unregister cleanly.
    drop(handle);
    assert!(cluster.registered_replicas(topic.as_str()).is_empty());
}
