// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::Duration;

use dynamo_router_protocol::worker::{WorkerCapacity, WorkerWithDpRank};
use dynamo_state_sync_core::InMemoryReplicaCluster;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    ChannelMetricSource, MetricIngestManager, PoolStateClosed, WorkerLoadTotals, WorkerMetricBatch,
    channel,
};

fn cap(max_seqs: u64, total_blocks: u64) -> WorkerCapacity {
    WorkerCapacity::new(Some(1024), Some(total_blocks)).with_max_num_seqs(Some(max_seqs))
}

#[test]
fn columnar_snapshot_reuses_unchanged_arcs_and_omits_unused_columns() {
    let (writer, handle) = channel();
    let w0 = WorkerWithDpRank::new(10, 0);
    let w1 = WorkerWithDpRank::new(20, 0);

    writer.set_workers(vec![(w0, cap(16, 512)), (w1, cap(16, 512))]);
    assert!(writer.flush());

    let snap1 = handle.latest();
    assert_eq!(snap1.len(), 2);
    assert!(snap1.loads.is_none());
    assert!(snap1.kv_used_blocks.is_none());
    assert!(snap1.custom_metrics.is_empty());

    // Update only custom metric -> workers and capacities Arcs are zero-copy reused.
    let pen_id = handle
        .resolve_or_register_metric("qf_dummy_penalty_ms")
        .unwrap();
    writer.set_custom_metric(w0, pen_id, 5.0, 1000, false);
    writer.set_custom_metric(w1, pen_id, 250.0, 1000, false);
    assert!(writer.flush());

    let snap2 = handle.latest();
    assert!(Arc::ptr_eq(&snap1.workers, &snap2.workers));
    assert!(Arc::ptr_eq(&snap1.capacities, &snap2.capacities));
    assert_eq!(snap2.metric_value(w0, pen_id).unwrap().value, 5.0);
    assert_eq!(snap2.metric_value(w1, pen_id).unwrap().value, 250.0);

    // Update only loads -> custom metric column Arc is zero-copy reused.
    writer.replace_loads(&[(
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

/// A membership change keeps every column's cells with their ranks: a rank that stays keeps its
/// samples, a rank that leaves loses them, and it comes back empty.
#[test]
fn membership_change_keeps_surviving_ranks_and_clears_returning_ones() {
    let (writer, handle) = channel();
    let ranks: Vec<_> = (0..6).map(|id| WorkerWithDpRank::new(id * 10, 0)).collect();
    let all = |keep: &dyn Fn(usize) -> bool| -> Vec<_> {
        ranks
            .iter()
            .enumerate()
            .filter(|(index, _)| keep(*index))
            .map(|(_, &worker)| (worker, cap(8, 256)))
            .collect()
    };
    writer.set_workers(all(&|_| true));
    let id = writer.register_metric("est_wait_ms").unwrap();
    for (index, &worker) in ranks.iter().enumerate() {
        writer.set_custom_metric(worker, id, index as f64, 100, false);
        writer.set_kv_used_blocks(worker, index as u64 + 1, 100);
    }
    writer.replace_loads(
        &ranks
            .iter()
            .enumerate()
            .map(|(index, &worker)| (worker, WorkerLoadTotals::new(index as u64 + 1, 0, 0)))
            .collect::<Vec<_>>(),
    );
    writer.flush();

    // Ranks 1 and 4 leave; a new rank sorts in between the survivors.
    let newcomer = WorkerWithDpRank::new(25, 0);
    let mut next = all(&|index| index != 1 && index != 4);
    next.push((newcomer, cap(8, 256)));
    writer.set_workers(next);
    writer.flush();
    let snapshot = handle.latest();
    assert_eq!(snapshot.len(), 5);
    for index in [0, 2, 3, 5] {
        let row = snapshot.get(ranks[index]).unwrap();
        assert_eq!(row.metric(id).unwrap().value, index as f64);
        assert_eq!(row.kv_used_blocks(), Some(index as u64 + 1));
        assert_eq!(row.load().unwrap().active_requests, index as u64 + 1);
    }
    let row = snapshot.get(newcomer).unwrap();
    assert!(row.metric(id).is_none());
    assert_eq!(row.kv_used_blocks(), None);
    assert_eq!(row.load(), Some(WorkerLoadTotals::default()));
    assert!(snapshot.get(ranks[1]).is_none());

    // Rank 1 returns: it reads empty, not its old samples.
    writer.set_workers(all(&|index| index != 4));
    writer.flush();
    let snapshot = handle.latest();
    let row = snapshot.get(ranks[1]).unwrap();
    assert!(row.metric(id).is_none());
    assert_eq!(row.kv_used_blocks(), None);
    assert_eq!(row.load(), Some(WorkerLoadTotals::default()));
    // An old timestamp for the returned rank is accepted: its cell is new.
    writer.set_custom_metric(ranks[1], id, 9.0, 50, true);
    assert_eq!(
        handle.latest().metric_value(ranks[1], id).unwrap().value,
        9.0
    );
}

/// A metric source learns from `ingest_batch` whether its batch was kept, and from the rank's
/// registration epoch whether the rank was cleared since the source's snapshot.
#[test]
fn ingest_reports_dropped_batches_and_a_rank_registered_again() {
    let (writer, _handle) = channel();
    let stays = WorkerWithDpRank::new(1, 0);
    let returns = WorkerWithDpRank::new(2, 0);
    let batch = |worker| WorkerMetricBatch::new(worker, 100).push_metric("est_wait_ms", 1.0);

    assert_eq!(writer.ingest_batch(&batch(returns)), None);
    assert_eq!(writer.worker_epoch(returns), None);

    writer.set_workers(vec![(stays, cap(8, 256)), (returns, cap(8, 256))]);
    let first = writer.ingest_batch(&batch(returns)).expect("registered");
    assert_eq!(writer.worker_epoch(returns), Some(first));
    let stays_epoch = writer.worker_epoch(stays).unwrap();

    writer.set_workers(vec![(stays, cap(8, 256))]);
    assert_eq!(writer.ingest_batch(&batch(returns)), None);
    writer.set_workers(vec![(stays, cap(8, 256)), (returns, cap(8, 256))]);
    let second = writer
        .ingest_batch(&batch(returns))
        .expect("registered again");
    assert_ne!(first, second);
    // A rank that stayed keeps its epoch through other ranks' changes.
    assert_eq!(writer.worker_epoch(stays), Some(stays_epoch));
}

/// `replace_loads` writes the whole column: in place when the caller passes every rank in
/// snapshot order, by lookup otherwise, and a rank left out reads as zero.
#[test]
fn replace_loads_replaces_the_whole_column() {
    let (writer, handle) = channel();
    let w0 = WorkerWithDpRank::new(10, 0);
    let w1 = WorkerWithDpRank::new(20, 0);
    writer.set_workers(vec![(w0, cap(16, 512)), (w1, cap(16, 512))]);
    let busy = WorkerLoadTotals::new(3, 128, 8);
    let idle = WorkerLoadTotals::default();
    let load = |worker| handle.latest().get(worker).unwrap().load();

    // Every rank, in snapshot order.
    writer.replace_loads(&[(w0, busy), (w1, busy)]);
    assert!(writer.flush());
    assert_eq!((load(w0), load(w1)), (Some(busy), Some(busy)));
    // The same sample again changes nothing, so nothing is published.
    writer.replace_loads(&[(w0, busy), (w1, busy)]);
    assert!(!writer.flush());
    writer.replace_loads(&[(w0, busy), (w1, idle)]);
    assert!(writer.flush());
    assert_eq!((load(w0), load(w1)), (Some(busy), Some(idle)));

    // Out of order, with an unknown rank and without w0: w0 reads as zero.
    writer.replace_loads(&[(WorkerWithDpRank::new(30, 0), busy), (w1, busy)]);
    assert!(writer.flush());
    assert_eq!((load(w0), load(w1)), (Some(idle), Some(busy)));
}

#[test]
fn urgent_custom_metric_swaps_immediately() {
    let (writer, handle) = channel();
    let w0 = WorkerWithDpRank::new(1, 0);
    writer.upsert_worker(w0, cap(8, 256));

    let id = writer.register_metric("base_e2e_ms").unwrap();
    writer.set_custom_metric(w0, id, 12.0, 100, true);
    assert_eq!(handle.latest().metric_value(w0, id).unwrap().value, 12.0);

    // Older timestamp is rejected (last-writer-wins).
    writer.set_custom_metric(w0, id, 999.0, 50, true);
    assert_eq!(handle.latest().metric_value(w0, id).unwrap().value, 12.0);

    // Newer urgent penalty swaps immediately.
    writer.set_custom_metric(w0, id, 500.0, 200, true);
    assert_eq!(handle.latest().metric_value(w0, id).unwrap().value, 500.0);
}

/// Each writer owns one rank. Once its urgent write returns, `latest` holds that value: a
/// flush that lost the race to publish must not put an older snapshot back.
#[test]
fn concurrent_urgent_writers_never_publish_an_older_snapshot() {
    const WRITERS: u64 = 16;
    const WRITES: u64 = 4_000;

    let (writer, handle) = channel();
    writer.set_workers(
        (0..WRITERS)
            .map(|id| (WorkerWithDpRank::new(id, 0), cap(8, 256)))
            .collect(),
    );
    writer.flush();
    let id = writer.register_metric("est_wait_ms").unwrap();

    std::thread::scope(|scope| {
        for worker_id in 0..WRITERS {
            let writer = writer.clone();
            let handle = handle.clone();
            scope.spawn(move || {
                let worker = WorkerWithDpRank::new(worker_id, 0);
                let mut last_sequence = 0;
                for step in 1..=WRITES {
                    writer.set_custom_metric(worker, id, step as f64, step, true);
                    let snapshot = handle.latest();
                    assert_eq!(
                        snapshot.metric_value(worker, id).map(|sample| sample.value),
                        Some(step as f64),
                        "latest lost this writer's urgent sample"
                    );
                    assert!(
                        snapshot.sequence >= last_sequence,
                        "snapshot sequence went backwards"
                    );
                    last_sequence = snapshot.sequence;
                }
            });
        }
    });
}

#[test]
fn non_finite_custom_metric_values_are_dropped() {
    let (writer, handle) = channel();
    let w0 = WorkerWithDpRank::new(1, 0);
    writer.upsert_worker(w0, cap(8, 256));
    let id = writer.register_metric("est_wait_ms").unwrap();

    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        writer.set_custom_metric(w0, id, value, 100, true);
        assert!(handle.latest().metric_value(w0, id).is_none());
    }
    writer.set_custom_metric(w0, id, 3.0, 100, true);
    writer.set_custom_metric(w0, id, f64::NAN, 200, true);
    assert_eq!(handle.latest().metric_value(w0, id).unwrap().value, 3.0);
}

/// A publish copies only the chunk a sample touched and shares the others with the snapshot
/// before it, and cells read back across chunk boundaries.
#[test]
fn publish_copies_only_the_chunks_a_sample_touched() {
    use crate::snapshot::CHUNK_RANKS;

    let ranks = CHUNK_RANKS as u64 * 3 + 8;
    let (writer, handle) = channel();
    writer.set_workers(
        (0..ranks)
            .map(|id| (WorkerWithDpRank::new(id, 0), cap(8, 256)))
            .collect(),
    );
    let id = writer.register_metric("est_wait_ms").unwrap();
    for worker_id in 0..ranks {
        let worker = WorkerWithDpRank::new(worker_id, 0);
        writer.set_custom_metric(worker, id, worker_id as f64, 100, false);
    }
    writer.flush();
    let before = handle.latest();
    assert_eq!(before.custom_metrics[0].chunks.len(), 4);
    let chunk = CHUNK_RANKS as u64;
    for worker_id in [0, chunk - 1, chunk, 2 * chunk - 1, 2 * chunk, ranks - 1] {
        let worker = WorkerWithDpRank::new(worker_id, 0);
        assert_eq!(
            before.metric_value(worker, id).unwrap().value,
            worker_id as f64
        );
    }

    // One sample in the second chunk.
    let touched = WorkerWithDpRank::new(CHUNK_RANKS as u64 + 1, 0);
    writer.set_custom_metric(touched, id, -1.0, 200, true);
    let after = handle.latest();
    let (old, new) = (&before.custom_metrics[0], &after.custom_metrics[0]);
    for chunk in [0, 2, 3] {
        assert!(Arc::ptr_eq(&old.chunks[chunk], &new.chunks[chunk]));
    }
    assert!(!Arc::ptr_eq(&old.chunks[1], &new.chunks[1]));
    assert_eq!(after.metric_value(touched, id).unwrap().value, -1.0);
    assert_eq!(
        before.metric_value(touched, id).unwrap().value,
        (CHUNK_RANKS + 1) as f64
    );

    // A membership change moves rows, so every chunk is rebuilt and still reads back.
    writer.remove_worker(WorkerWithDpRank::new(0, 0));
    let shrunk = handle.latest();
    assert_eq!(shrunk.metric_value(touched, id).unwrap().value, -1.0);
    assert!(
        shrunk
            .metric_value(WorkerWithDpRank::new(0, 0), id)
            .is_none()
    );
    assert_eq!(
        shrunk
            .metric_value(WorkerWithDpRank::new(ranks - 1, 0), id)
            .unwrap()
            .value,
        (ranks - 1) as f64
    );
}

/// A sample that repeats the stored value must not publish, even when urgent: the periodic
/// flush carries its timestamp. A changed value still publishes at once.
#[test]
fn urgent_sample_with_an_unchanged_value_does_not_publish() {
    let (writer, handle) = channel();
    let w0 = WorkerWithDpRank::new(1, 0);
    writer.upsert_worker(w0, cap(8, 256));
    let id = writer.register_metric("est_wait_ms").unwrap();

    writer.set_custom_metric(w0, id, 12.0, 100, true);
    let published = handle.latest();
    assert_eq!(published.metric_value(w0, id).unwrap().observed_at_ms, 100);

    writer.set_custom_metric(w0, id, 12.0, 200, true);
    writer.ingest_batch(
        &WorkerMetricBatch::new(w0, 300)
            .with_urgent(true)
            .push_metric("est_wait_ms", 12.0),
    );
    assert_eq!(handle.latest().sequence, published.sequence);

    assert!(writer.flush(), "the refreshed timestamp is still pending");
    let refreshed = handle.latest().metric_value(w0, id).unwrap();
    assert_eq!((refreshed.value, refreshed.observed_at_ms), (12.0, 300));

    // A value changed without urgency is published by the next urgent sample that repeats it.
    writer.set_custom_metric(w0, id, 13.0, 400, false);
    writer.set_custom_metric(w0, id, 13.0, 500, true);
    assert_eq!(handle.latest().metric_value(w0, id).unwrap().value, 13.0);
}

/// A batch for a rank the pool does not hold is dropped before its names are registered.
#[test]
fn batch_for_an_unknown_rank_registers_no_metric() {
    let (writer, handle) = channel();
    let known = WorkerWithDpRank::new(1, 0);
    writer.upsert_worker(known, cap(8, 256));
    let before = handle.latest();

    writer.ingest_batch(
        &WorkerMetricBatch::new(WorkerWithDpRank::new(2, 0), 100)
            .with_urgent(true)
            .with_kv_used_blocks(Some(4))
            .push_metric("from_unknown_rank", 1.0),
    );
    assert_eq!(writer.metric_id("from_unknown_rank"), None);
    assert!(!writer.flush());
    assert_eq!(handle.latest().sequence, before.sequence);
}

/// Metric names come from workers and replica peers. Past the bound a new name is refused and
/// its samples dropped, and metrics registered earlier keep working.
#[test]
fn metric_registry_refuses_names_past_the_bound() {
    use crate::{MAX_CUSTOM_METRICS, MetricRegistryFull};

    let (writer, handle) = channel();
    let w0 = WorkerWithDpRank::new(1, 0);
    writer.upsert_worker(w0, cap(8, 256));
    for index in 0..MAX_CUSTOM_METRICS {
        writer.register_metric(&format!("metric_{index}")).unwrap();
    }
    assert_eq!(
        writer.register_metric("one_too_many"),
        Err(MetricRegistryFull)
    );
    assert_eq!(
        handle.resolve_or_register_metric("one_too_many"),
        Err(MetricRegistryFull)
    );
    // A registered name still resolves.
    let known = handle.resolve_or_register_metric("metric_0").unwrap();

    writer.ingest_batch(
        &WorkerMetricBatch::new(w0, 100)
            .with_urgent(true)
            .push_metric("another_new_name", 1.0)
            .push_metric("metric_0", 2.0),
    );
    let snapshot = handle.latest();
    assert_eq!(snapshot.custom_metrics.len(), MAX_CUSTOM_METRICS);
    assert_eq!(snapshot.metric_value(w0, known).unwrap().value, 2.0);
    assert!(snapshot.metric_column_by_name("another_new_name").is_none());
}

/// A sample stamped ahead of this router's clock is stored at the router's time, so the samples
/// that follow still win and the sample ages out.
#[test]
fn a_future_timestamp_neither_blocks_later_samples_nor_stays_fresh() {
    use crate::now_epoch_ms;

    let (writer, handle) = channel();
    let w0 = WorkerWithDpRank::new(1, 0);
    writer.upsert_worker(w0, cap(8, 256));
    let id = writer.register_metric("est_wait_ms").unwrap();

    writer.set_custom_metric(w0, id, 1.0, u64::MAX, true);
    writer.set_kv_used_blocks(w0, 10, u64::MAX);
    let stored = handle.latest().metric_value(w0, id).unwrap();
    let now_ms = now_epoch_ms();
    assert!(stored.observed_at_ms <= now_ms);
    assert!(!stored.is_fresh(now_ms + 60_000, 1_000));

    writer.set_custom_metric(w0, id, 2.0, now_epoch_ms(), true);
    writer.set_kv_used_blocks(w0, 20, now_epoch_ms());
    writer.flush();
    let row = handle.latest();
    assert_eq!(row.metric_value(w0, id).unwrap().value, 2.0);
    assert_eq!(row.get(w0).unwrap().kv_used_blocks(), Some(20));
}

#[tokio::test]
async fn watch_stream_notifies_and_closes_cleanly_on_writer_drop() {
    let (writer, mut handle) = channel();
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

/// The pool holds its bus handle, so the bus handler must not hold the pool: once every writer
/// is gone the watch stream closes, whether the replica guard was dropped first or is still held.
#[tokio::test]
async fn watch_stream_closes_on_writer_drop_with_a_replica_bus_attached() {
    for drop_guard_first in [false, true] {
        let cluster = InMemoryReplicaCluster::new();
        let bus = cluster.add_replica();
        let (writer, mut handle) = channel();
        let guard = writer
            .attach_replica_bus(bus.as_ref(), "data-layer-poc")
            .expect("attach replica");
        writer.upsert_worker(WorkerWithDpRank::new(1, 0), cap(4, 128));
        handle.changed().await.expect("worker upsert");

        let held = (!drop_guard_first).then_some(guard);
        drop(writer);
        let closed = tokio::time::timeout(Duration::from_secs(2), handle.changed())
            .await
            .expect("the watch stream should close once the last writer is dropped");
        assert_eq!(closed.unwrap_err(), PoolStateClosed);
        drop(held);
    }
}

#[tokio::test]
async fn replica_bus_syncs_custom_metrics_across_router_replicas() {
    let cluster = InMemoryReplicaCluster::new();
    let bus_a = cluster.add_replica();
    let bus_b = cluster.add_replica();

    let (writer_a, handle_a) = channel();
    let (writer_b, handle_b) = channel();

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

    let metric_id_a = writer_a.register_metric("qf_dummy_penalty_ms").unwrap();
    let metric_id_b = handle_b
        .resolve_or_register_metric("qf_dummy_penalty_ms")
        .unwrap();
    assert_eq!(metric_id_a, metric_id_b);

    // Write on replica A -> replica B receives deltas and updates its PoolSnapshot.
    writer_a.set_custom_metric(w0, metric_id_a, 42.5, 5_000, true);
    writer_a.set_kv_used_blocks(w0, 96, 5_001);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        let snap = handle_b.latest();
        if snap.metric_value(w0, metric_id_b).map(|s| s.value) == Some(42.5)
            && snap.get(w0).and_then(|r| r.kv_used_blocks()) == Some(96)
        {
            break;
        }
        // A peer's delta only marks B dirty; B's own flush publishes it.
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for replica B"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
        writer_b.flush();
    }

    // A peer cannot push a value that is not finite into this replica either. The same peer
    // sends a gauge afterwards, so seeing the gauge means the bad sample was handled.
    let bus_c = cluster.add_replica();
    let peer = dynamo_state_sync_core::StateSyncHandle::<crate::DataLayerDelta>::open(
        bus_c.as_ref(),
        "data-layer-poc",
        |_| {},
    )
    .expect("open raw peer");
    peer.try_emit(&crate::DataLayerDelta::CustomMetric {
        worker: w1,
        name: "qf_dummy_penalty_ms".to_string(),
        value: f64::NAN,
        observed_at_ms: 6_000,
    })
    .expect("emit sample");
    peer.try_emit(&crate::DataLayerDelta::KvUsedBlocks {
        worker: w1,
        blocks: 77,
        observed_at_ms: 6_001,
    })
    .expect("emit gauge");
    loop {
        if handle_b.latest().get(w1).and_then(|r| r.kv_used_blocks()) == Some(77) {
            break;
        }
        // A peer's delta only marks B dirty; B's own flush publishes it.
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for replica B"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
        writer_b.flush();
    }
    assert!(handle_b.latest().metric_value(w1, metric_id_b).is_none());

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

#[tokio::test]
async fn channel_metric_source_ingests_into_data_layer() {
    let (writer, mut handle) = channel();
    let w1 = WorkerWithDpRank::new(1, 0);
    writer.set_workers(vec![(w1, cap(8, 1024))]);
    writer.flush();

    let cancel = CancellationToken::new();
    let (tx, rx) = mpsc::channel(8);
    let mut ingest = MetricIngestManager::new(writer.clone(), cancel.clone());
    ingest.spawn(ChannelMetricSource::new("push-test", rx));

    tx.send(
        WorkerMetricBatch::new(w1, 9_500)
            .with_kv_used_blocks(Some(12))
            .with_urgent(true)
            .push_metric("push_metric", 77.0),
    )
    .await
    .unwrap();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        let snap = handle.latest();
        if snap.get(w1).and_then(|r| r.kv_used_blocks()) == Some(12)
            && snap
                .get(w1)
                .and_then(|r| r.metric_by_name("push_metric"))
                .map(|s| s.value)
                == Some(77.0)
        {
            break;
        }
        tokio::time::timeout_at(deadline, handle.changed())
            .await
            .expect("timed out waiting for channel source")
            .expect("handle open");
    }

    ingest.shutdown().await;
    cancel.cancel();
}

#[cfg(feature = "grpc")]
#[test]
fn grpc_metric_batch_converts_and_ingests_into_data_layer() {
    use crate::{MetricBatch, MetricEntry};

    let (writer, handle) = channel();
    let w1 = WorkerWithDpRank::new(1, 0);
    writer.set_workers(vec![(w1, cap(8, 1024))]);
    writer.flush();

    let proto_batch = MetricBatch {
        sequence_number: 1,
        timestamp_unix_millis: 12_345,
        data_parallel_rank: None,
        used_kv_blocks: Some(42),
        total_kv_blocks: Some(1024),
        running_requests: 2,
        queued_requests: 0,
        metrics: vec![
            MetricEntry {
                name: "est_wait_ms".to_string(),
                value: 11.5,
            },
            MetricEntry {
                name: "bad_nan".to_string(),
                value: f64::NAN,
            },
        ],
        urgent: true,
        worker_label: "gpu1".to_string(),
    };

    // A worker's clock does not reach the stored sample.
    let ahead = MetricBatch {
        timestamp_unix_millis: u64::MAX,
        ..proto_batch.clone()
    };
    assert!(ahead.into_worker_batch(1, 0).observed_at_ms <= crate::now_epoch_ms());

    writer.ingest_batch(&proto_batch.into_worker_batch(1, 0));

    let snap = handle.latest();
    let row = snap.get(w1).unwrap();
    assert_eq!(row.kv_used_blocks(), Some(42));
    assert_eq!(row.metric_by_name("est_wait_ms").unwrap().value, 11.5);
    assert!(row.metric_by_name("bad_nan").is_none());
}
