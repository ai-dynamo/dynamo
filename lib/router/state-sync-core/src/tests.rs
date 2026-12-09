// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use super::*;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct TestRecord {
    key: String,
    value: u64,
}

#[derive(Serialize)]
struct TestRecordRef<'a> {
    key: &'a str,
    value: u64,
}

#[tokio::test]
async fn state_sync_handle_delivers_deltas_filters_self_and_forwards_gaps() {
    let cluster = InMemoryReplicaCluster::new();
    let bus_a = cluster.add_replica();
    let bus_b = cluster.add_replica();
    let topic = "test_events";

    let received_a: Arc<Mutex<Vec<StateSyncEvent<TestRecord>>>> = Arc::new(Mutex::new(Vec::new()));
    let received_b: Arc<Mutex<Vec<StateSyncEvent<TestRecord>>>> = Arc::new(Mutex::new(Vec::new()));

    let handle_a = StateSyncHandle::open(bus_a.as_ref(), topic, {
        let received_a = Arc::clone(&received_a);
        move |event| received_a.lock().push(event)
    })
    .unwrap();
    let handle_b = StateSyncHandle::open(bus_b.as_ref(), topic, {
        let received_b = Arc::clone(&received_b);
        move |event| received_b.lock().push(event)
    })
    .unwrap();

    handle_a
        .try_emit(&TestRecord {
            key: "s1".to_string(),
            value: 10,
        })
        .unwrap();
    handle_a
        .try_emit_ref(&TestRecordRef {
            key: "s2",
            value: 20,
        })
        .unwrap();
    cluster.inject_gap(topic, bus_a.replica_id(), 3);

    tokio::time::timeout(Duration::from_secs(2), async {
        while received_b.lock().len() < 3 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("replica B should receive both deltas and gap notice");

    assert_eq!(
        *received_b.lock(),
        vec![
            StateSyncEvent::Delta {
                source_id: bus_a.replica_id(),
                item: TestRecord {
                    key: "s1".to_string(),
                    value: 10,
                },
            },
            StateSyncEvent::Delta {
                source_id: bus_a.replica_id(),
                item: TestRecord {
                    key: "s2".to_string(),
                    value: 20,
                },
            },
            StateSyncEvent::SequenceGap {
                source_id: bus_a.replica_id(),
                missing: 3,
            },
        ]
    );
    assert!(received_a.lock().is_empty());

    drop(handle_a);
    drop(handle_b);
    assert_eq!(cluster.topic_registrations(topic), 0);
}

#[test]
fn open_without_tokio_runtime_returns_no_runtime_without_leaking_registration() {
    let cluster = InMemoryReplicaCluster::new();
    let bus = cluster.add_replica();
    let topic = "no_runtime";

    let err = StateSyncHandle::<TestRecord>::open(bus.as_ref(), topic, |_| {})
        .err()
        .expect("opening without a Tokio runtime must fail");
    assert!(matches!(err, ReplicaBusError::NoRuntime));
    assert_eq!(cluster.topic_registrations(topic), 0);
}

#[tokio::test]
async fn explicit_close_unregisters_topic_and_rejects_further_publishes() {
    let cluster = InMemoryReplicaCluster::new();
    let bus = cluster.add_replica();
    let topic = "close_test";

    let channel = bus.open_channel(topic).unwrap();
    let cloned_pub = channel.publisher.clone();
    assert_eq!(cluster.topic_registrations(topic), 1);

    channel.publisher.close();
    assert_eq!(cluster.topic_registrations(topic), 0);
    assert!(matches!(
        cloned_pub.try_publish(Bytes::from_static(b"after-close")),
        Err(ReplicaPublishError::Closed)
    ));
}

#[tokio::test]
async fn dropping_raw_channel_and_double_close_preserve_reopened_registration() {
    let cluster = InMemoryReplicaCluster::new();
    let bus = cluster.add_replica();
    let topic = "reopen_test";

    let raw_channel = bus.open_channel(topic).unwrap();
    assert_eq!(cluster.topic_registrations(topic), 1);
    drop(raw_channel);
    assert_eq!(cluster.topic_registrations(topic), 0);

    let handle_a = StateSyncHandle::<TestRecord>::open(bus.as_ref(), topic, |_| {}).unwrap();
    handle_a.shutdown_now();
    assert_eq!(cluster.topic_registrations(topic), 0);

    let handle_b = StateSyncHandle::<TestRecord>::open(bus.as_ref(), topic, |_| {}).unwrap();
    assert_eq!(cluster.topic_registrations(topic), 1);

    drop(handle_a);
    assert_eq!(cluster.topic_registrations(topic), 1);

    drop(handle_b);
    assert_eq!(cluster.topic_registrations(topic), 0);
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct TestBatch {
    events: Vec<TestRecord>,
}

#[derive(Serialize)]
struct TestBatchRef<'a> {
    events: &'a [TestRecord],
}

#[tokio::test]
async fn batched_state_sync_handle_coalesces_burst_and_rejects_post_close_enqueue() {
    let cluster = InMemoryReplicaCluster::new();
    let bus_a = cluster.add_replica();
    let bus_b = cluster.add_replica();
    let topic = "batched_events";
    let policy = BatchPolicy::new(64, Duration::from_millis(2), 1024);

    let received: Arc<Mutex<Vec<TestRecord>>> = Arc::new(Mutex::new(Vec::new()));
    let encode = |events: &[TestRecord], buf: &mut Vec<u8>| {
        rmp_serde::encode::write_named(buf, &TestBatchRef { events })
    };
    let handle_a = BatchedStateSyncHandle::<TestRecord, TestBatch>::open(
        bus_a.as_ref(),
        topic,
        policy,
        true,
        encode,
        |_| {},
    )
    .unwrap();
    let handle_b = BatchedStateSyncHandle::<TestRecord, TestBatch>::open(
        bus_b.as_ref(),
        topic,
        policy,
        false,
        encode,
        {
            let received = Arc::clone(&received);
            move |event| {
                if let BatchedStateSyncEvent::Batch { batch, .. } = event {
                    received.lock().extend(batch.events);
                }
            }
        },
    )
    .unwrap();

    for i in 0..200u64 {
        handle_a
            .try_enqueue(TestRecord {
                key: format!("k{i}"),
                value: i,
            })
            .unwrap();
    }

    tokio::time::timeout(Duration::from_secs(2), async {
        while received.lock().len() < 200 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("replica B should receive all 200 batched events");

    assert_eq!(received.lock().len(), 200);
    handle_a.shutdown_now();
    assert!(matches!(
        handle_a.try_enqueue(TestRecord {
            key: "after".to_string(),
            value: 1,
        }),
        Err(ReplicaPublishError::Closed)
    ));
    drop(handle_a);
    drop(handle_b);
    assert_eq!(cluster.topic_registrations(topic), 0);
}
