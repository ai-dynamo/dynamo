// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(target_os = "linux")]

use dynamo_router_policies::duru::{
    events::{Event, EventData, Identity, monotonic_seconds},
    runtime::{Config, Runtime},
    transport::channel_path,
};
use std::{os::unix::fs::PermissionsExt, time::Duration};
use tokio::io::AsyncWriteExt;

fn config(dir: &tempfile::TempDir) -> Config {
    let calibration = dir.path().join("calibration.json");
    std::fs::write(&calibration, include_str!("fixtures/duru-calibration.json")).unwrap();
    let trace = dir.path().join("trace.jsonl");
    Config {
        ipc_dir: dir.path().into(),
        ledgers: vec![dir.path().join("worker")],
        scores: dir.path().join("scores"),
        calibration,
        runtime_contract: serde_json::json!({"model":"test"}),
        capacity: 1,
        dispatch_ack_timeout_seconds: None,
        score_wait_timeout_seconds: 30.0,
        record_events: Some(trace),
        record_snapshot_interval_seconds: 0.0,
    }
}

async fn connected_runtime(
    ack_timeout: Option<f64>,
    score_timeout: f64,
) -> (
    tempfile::TempDir,
    std::sync::Arc<Runtime>,
    tokio::net::UnixStream,
) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    let ledger = dir.path().join("worker");
    let listener =
        tokio::net::UnixListener::bind(channel_path(dir.path(), &ledger).unwrap()).unwrap();
    let mut config = config(&dir);
    config.dispatch_ack_timeout_seconds = ack_timeout;
    config.score_wait_timeout_seconds = score_timeout;
    let runtime = Runtime::start(config).unwrap();
    let (mut producer, _) = tokio::time::timeout(Duration::from_secs(1), listener.accept())
        .await
        .unwrap()
        .unwrap();
    let header = serde_json::to_vec(&Event {
        sequence: 1,
        time: monotonic_seconds(),
        data: EventData::Header { schema: 1 },
    })
    .unwrap();
    producer.write_u32(header.len() as u32).await.unwrap();
    producer.write_all(&header).await.unwrap();
    (dir, runtime, producer)
}

#[tokio::test]
async fn worker_disconnect_marks_router_accounting_unavailable() {
    let (_dir, runtime, producer) = connected_runtime(None, 30.0).await;
    drop(producer);
    let error = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if let Err(error) = runtime.check() {
                return error;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert!(error.to_string().contains("disconnected"));
    assert!(runtime.close().await.is_err());
}

#[tokio::test]
async fn cancelled_and_concurrent_close_wait_for_the_same_worker_stream_end() {
    let (dir, runtime, mut producer) = connected_runtime(None, 30.0).await;
    let trace = dir.path().join("trace.jsonl");
    // Cancelling the first close future must not erase the drain's completion barrier.
    assert!(
        tokio::time::timeout(Duration::from_millis(40), runtime.close())
            .await
            .is_err()
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(40), runtime.close())
            .await
            .is_err()
    );
    let stream_end = serde_json::to_vec(&Event {
        sequence: 2,
        time: monotonic_seconds(),
        data: EventData::StreamEnd,
    })
    .unwrap();
    producer.write_u32(stream_end.len() as u32).await.unwrap();
    producer.write_all(&stream_end).await.unwrap();
    tokio::time::timeout(Duration::from_secs(1), runtime.close())
        .await
        .unwrap()
        .unwrap();
    let last: serde_json::Value = serde_json::from_str(
        std::fs::read_to_string(trace)
            .unwrap()
            .lines()
            .last()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(last["stream_end"]["complete"], true);
}

#[tokio::test]
async fn missing_worker_bounds_wait_from_first_arrival() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    let mut config = config(&dir);
    config.score_wait_timeout_seconds = 0.15;
    let runtime = Runtime::start(config).unwrap();

    tokio::time::sleep(Duration::from_millis(250)).await;
    runtime
        .check()
        .expect("idle startup has no waiting request");
    let mut next_id = 0;
    let error = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if let Err(error) = runtime.check() {
                break error;
            }
            let id = format!("session-{next_id}");
            next_id += 1;
            let _ = runtime.emit(EventData::RequestArrived {
                request_id: id.clone(),
                root: id.clone(),
                program_id: id.clone(),
                agent: id,
                prompt_tokens: 1,
                standalone_cached_tokens: 0,
            });
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("new arrivals must not extend the original wait");
    assert!(error.to_string().contains("slowest worker ledger"));
    assert!(
        error
            .to_string()
            .contains(dir.path().join("worker").to_str().unwrap())
    );
    assert!(runtime.close().await.is_err());
}

#[tokio::test]
async fn missing_ack_does_not_block_another_session_or_discard_late_ack() {
    let (_dir, runtime, mut worker) = connected_runtime(Some(0.05), 30.0).await;
    let mut sequence = 1;
    async fn send(worker: &mut tokio::net::UnixStream, sequence: &mut u64, data: EventData) {
        *sequence += 1;
        let bytes = serde_json::to_vec(&Event {
            sequence: *sequence,
            time: monotonic_seconds(),
            data,
        })
        .unwrap();
        worker.write_u32(bytes.len() as u32).await.unwrap();
        worker.write_all(&bytes).await.unwrap();
    }
    for id in ["ambiguous", "rejected"] {
        runtime
            .emit(EventData::RequestArrived {
                request_id: id.into(),
                root: id.into(),
                program_id: id.into(),
                agent: id.into(),
                prompt_tokens: 1,
                standalone_cached_tokens: 0,
            })
            .unwrap();
        runtime
            .emit(EventData::RequestDispatched {
                request_id: id.into(),
            })
            .unwrap();
        if id == "rejected" {
            runtime
                .emit(EventData::RequestDispatchRejected {
                    request_id: id.into(),
                })
                .unwrap();
        }
        runtime
            .emit(EventData::RequestFailed {
                request_id: id.into(),
            })
            .unwrap();
        runtime
            .emit(EventData::AgentGroupEnd { root: id.into() })
            .unwrap();
        // Keep the feed healthy while withholding the worker acknowledgement.
        for _ in 0..5 {
            send(&mut worker, &mut sequence, EventData::Watermark).await;
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
        runtime.check().unwrap();
    }
    let snapshot = runtime.snapshot();
    assert!(snapshot.entitlement.contains_key("ambiguous"));
    assert!(!snapshot.entitlement.contains_key("rejected"));
    send(
        &mut worker,
        &mut sequence,
        EventData::WorkerRequestFinished {
            requests: vec![Identity {
                client_request_id: "ambiguous".into(),
                root: None,
                agent: None,
            }],
        },
    )
    .await;
    send(&mut worker, &mut sequence, EventData::StreamEnd).await;
    runtime.close().await.unwrap();
    assert!(!runtime.snapshot().entitlement.contains_key("ambiguous"));
}

#[tokio::test]
async fn connected_worker_that_stops_publishing_exhausts_its_grace_period() {
    let (_dir, runtime, _connected) = connected_runtime(None, 0.15).await;
    tokio::time::timeout(Duration::from_secs(1), async {
        while !runtime.snapshot().fresh(monotonic_seconds()) {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    let error = tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            if let Err(error) = runtime.check() {
                break error;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .unwrap();
    assert!(error.to_string().contains("no fresh accounting snapshot"));
    assert!(runtime.close().await.is_err());
}
