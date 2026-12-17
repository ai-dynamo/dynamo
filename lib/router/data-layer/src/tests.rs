// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::Duration;

use dynamo_router_protocol::worker::{WorkerCapacity, WorkerWithDpRank};
use dynamo_state_sync_core::InMemoryReplicaCluster;

use crate::{DataLayer, ModelLoadRow, PoolStateClosed, WorkerLoadTotals};

fn cap(max_seqs: u64, total_blocks: u64) -> WorkerCapacity {
    WorkerCapacity::new(Some(1024), Some(total_blocks)).with_max_num_seqs(Some(max_seqs))
}

#[test]
fn columnar_snapshot_reuses_unchanged_arcs_and_omits_unused_columns() {
    let (writer, handle) = DataLayer::channel();
    let w0 = WorkerWithDpRank::new(10, 0);
    let w1 = WorkerWithDpRank::new(20, 0);

    writer.set_workers(vec![(w0, cap(16, 512)), (w1, cap(16, 512))]);
    assert!(writer.flush());

    let snap1 = handle.latest();
    assert_eq!(snap1.len(), 2);
    assert!(snap1.loads.is_none());
    assert!(snap1.resident_blocks.is_none());
    assert!(snap1.kv_used_blocks.is_none());
    assert!(snap1.custom_metrics.is_empty());

    // Update only custom metric -> workers and capacities Arcs are zero-copy reused.
    let pen_id = handle.resolve_or_register_metric("qf_dummy_penalty_ms");
    writer.set_custom_metric(w0, pen_id, 5.0, 1000, false);
    writer.set_custom_metric(w1, pen_id, 250.0, 1000, false);
    assert!(writer.flush());

    let snap2 = handle.latest();
    assert!(Arc::ptr_eq(&snap1.workers, &snap2.workers));
    assert!(Arc::ptr_eq(&snap1.capacities, &snap2.capacities));
    assert_eq!(snap2.metric_value(w0, pen_id).unwrap().value, 5.0);
    assert_eq!(snap2.metric_value(w1, pen_id).unwrap().value, 250.0);

    // Update only loads -> custom metric column Arc is zero-copy reused.
    writer.update_loads(&[(
        w0,
        WorkerLoadTotals {
            active_requests: 3,
            active_prefill_tokens: 128,
            active_decode_blocks: 8,
        },
    )]);
    assert!(writer.flush());
    let snap3 = handle.latest();
    assert!(Arc::ptr_eq(&snap2.workers, &snap3.workers));
    assert!(Arc::ptr_eq(
        &snap2.custom_metrics[0],
        &snap3.custom_metrics[0]
    ));
    assert_eq!(snap3.get(w0).unwrap().load().unwrap().active_requests, 3);
    assert_eq!(snap3.get(w1).unwrap().load().unwrap().active_requests, 0);

    // No-op flush publishes nothing.
    assert!(!writer.flush());
}

#[test]
fn urgent_custom_metric_swaps_immediately() {
    let (writer, handle) = DataLayer::channel();
    let w0 = WorkerWithDpRank::new(1, 0);
    writer.upsert_worker(w0, cap(8, 256));

    let id = writer.register_metric("base_e2e_ms");
    writer.set_custom_metric(w0, id, 12.0, 100, true);
    assert_eq!(handle.latest().metric_value(w0, id).unwrap().value, 12.0);

    // Older timestamp is rejected (last-writer-wins).
    writer.set_custom_metric(w0, id, 999.0, 50, true);
    assert_eq!(handle.latest().metric_value(w0, id).unwrap().value, 12.0);

    // Newer urgent penalty swaps immediately.
    writer.set_custom_metric(w0, id, 500.0, 200, true);
    assert_eq!(handle.latest().metric_value(w0, id).unwrap().value, 500.0);
}

#[tokio::test]
async fn watch_stream_notifies_and_closes_cleanly_on_writer_drop() {
    let (writer, mut handle) = DataLayer::channel();
    let w0 = WorkerWithDpRank::new(1, 0);

    let task = tokio::spawn(async move {
        let snap = handle.changed().await.expect("should see worker upsert");
        assert_eq!(snap.len(), 1);
        let closed = handle.changed().await;
        assert_eq!(closed.unwrap_err(), PoolStateClosed);
    });

    writer.upsert_worker(w0, cap(4, 128));
    drop(writer);

    tokio::time::timeout(Duration::from_secs(2), task)
        .await
        .expect("watcher should exit promptly on writer drop")
        .expect("task should succeed");
}

#[tokio::test]
async fn replica_bus_syncs_custom_metrics_across_router_replicas() {
    let cluster = InMemoryReplicaCluster::new();
    let bus_a = cluster.add_replica();
    let bus_b = cluster.add_replica();

    let (writer_a, handle_a) = DataLayer::channel();
    let (writer_b, mut handle_b) = DataLayer::channel();

    let w0 = WorkerWithDpRank::new(100, 0);
    let w1 = WorkerWithDpRank::new(200, 0);
    writer_a.set_workers(vec![(w0, cap(4, 512)), (w1, cap(4, 512))]);
    writer_b.set_workers(vec![(w0, cap(4, 512)), (w1, cap(4, 512))]);
    writer_a.flush();
    writer_b.flush();

    let _rep_a = writer_a
        .attach_replica_bus(bus_a.as_ref(), "data-layer-poc")
        .expect("attach replica A");
    let _rep_b = writer_b
        .attach_replica_bus(bus_b.as_ref(), "data-layer-poc")
        .expect("attach replica B");

    let metric_id_a = writer_a.register_metric("qf_dummy_penalty_ms");
    let metric_id_b = handle_b.resolve_or_register_metric("qf_dummy_penalty_ms");
    assert_eq!(metric_id_a, metric_id_b);

    // Write on replica A -> replica B receives delta and updates its PoolSnapshot.
    writer_a.set_custom_metric(w0, metric_id_a, 42.5, 5_000, true);
    writer_a.set_model_load(
        ModelLoadRow {
            waiting_for_first_token: 7,
            generating: 3,
        },
        5_001,
    );

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        let snap = handle_b.latest();
        if snap.metric_value(w0, metric_id_b).map(|s| s.value) == Some(42.5)
            && snap.model_load.map(|m| m.waiting_for_first_token) == Some(7)
        {
            break;
        }
        tokio::time::timeout_at(deadline, handle_b.changed())
            .await
            .expect("timed out waiting for replica B convergence")
            .expect("handle B open");
    }

    assert_eq!(
        handle_a
            .latest()
            .metric_value(w0, metric_id_a)
            .unwrap()
            .value,
        42.5
    );
    assert_eq!(
        handle_b
            .latest()
            .metric_value(w0, metric_id_b)
            .unwrap()
            .value,
        42.5
    );
}
