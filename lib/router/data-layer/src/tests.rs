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

#[tokio::test]
async fn prometheus_http_and_channel_sources_ingest_into_data_layer() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    use crate::ingest::{
        ChannelMetricSource, HttpJsonMetricSource, MetricIngestManager, PrometheusMetricSource,
        WorkerMetricBatch, parse_prometheus_text,
    };

    // 1. Pure parser unit check.
    let parsed = parse_prometheus_text(
        "# HELP vllm_kv_used Used KV blocks\n\
         # TYPE vllm_kv_used gauge\n\
         vllm_kv_used{model=\"qwen4\",rank=\"0\"} 128 1700000000\n\
         engine_est_wait_ms{pool=\"a\"} 14.25\n\
         bad_nan NaN\n",
    );
    assert_eq!(
        parsed,
        vec![
            ("vllm_kv_used".to_string(), 128.0),
            ("engine_est_wait_ms".to_string(), 14.25),
        ]
    );

    // 2. Ephemeral HTTP server serving BOTH /metrics (Prometheus) and /v1/custom_metrics (JSON).
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let cancel = CancellationToken::new();
    let srv_cancel = cancel.child_token();
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = srv_cancel.cancelled() => break,
                accepted = listener.accept() => {
                    let Ok((mut stream, _)) = accepted else { break };
                    tokio::spawn(async move {
                        let mut buf = [0u8; 2048];
                        let n = stream.read(&mut buf).await.unwrap_or(0);
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let path = req.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("");
                        let (ct, body) = if path == "/metrics" {
                            (
                                "text/plain; version=0.0.4",
                                "# TYPE qf_kv_used gauge\nqf_kv_used{dp=\"0\"} 64\nqf_prom_latency_ms 9.5\n",
                            )
                        } else {
                            (
                                "application/json",
                                r#"{"observed_at_ms":9000,"engine_load":{"used_kv_blocks":32},"metrics":{"qf_json_penalty":3.25}}"#,
                            )
                        };
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes()).await;
                    });
                }
            }
        }
    });

    let (writer, mut handle) = DataLayer::channel();
    let w1 = WorkerWithDpRank::new(1, 0);
    let w2 = WorkerWithDpRank::new(2, 0);
    let w3 = WorkerWithDpRank::new(3, 0);
    writer.set_workers(vec![
        (w1, cap(8, 1024)),
        (w2, cap(8, 1024)),
        (w3, cap(8, 1024)),
    ]);
    writer.flush();

    let (tx, rx) = mpsc::channel(8);
    let mut ingest = MetricIngestManager::new(writer.clone(), cancel.clone());
    ingest.spawn(
        PrometheusMetricSource::new(w1, addr.clone(), "/metrics", Duration::from_millis(20))
            .with_kv_used_blocks_metric("qf_kv_used")
            .with_metric_mapping("qf_prom_latency_ms", "est_latency_ms")
            .with_urgent(true),
    );
    ingest.spawn(HttpJsonMetricSource::new(
        w2,
        addr.clone(),
        "/v1/custom_metrics",
        Duration::from_millis(20),
    ));
    ingest.spawn(ChannelMetricSource::new("push-test", rx));

    tx.send(
        WorkerMetricBatch::new(w3, 9_500)
            .with_kv_used_blocks(Some(12))
            .with_urgent(true)
            .push_metric("push_metric", 77.0),
    )
    .await
    .unwrap();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        let snap = handle.latest();
        let ok_prom = snap.get(w1).and_then(|r| r.kv_used_blocks()) == Some(64)
            && snap
                .get(w1)
                .and_then(|r| r.metric_by_name("est_latency_ms"))
                .map(|s| s.value)
                == Some(9.5);
        let ok_json = snap.get(w2).and_then(|r| r.kv_used_blocks()) == Some(32)
            && snap
                .get(w2)
                .and_then(|r| r.metric_by_name("qf_json_penalty"))
                .map(|s| s.value)
                == Some(3.25);
        let ok_push = snap.get(w3).and_then(|r| r.kv_used_blocks()) == Some(12)
            && snap
                .get(w3)
                .and_then(|r| r.metric_by_name("push_metric"))
                .map(|s| s.value)
                == Some(77.0);
        if ok_prom && ok_json && ok_push {
            break;
        }
        tokio::time::timeout_at(deadline, handle.changed())
            .await
            .expect("timed out waiting for Prometheus, HTTP JSON, and Channel sources")
            .expect("handle open");
    }

    ingest.shutdown().await;
    cancel.cancel();
}
