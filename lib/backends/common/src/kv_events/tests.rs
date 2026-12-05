// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use dynamo_kv_events::zmq_wire::RawKvEvent;
use dynamo_runtime::distributed::DistributedConfig;
use dynamo_runtime::{DistributedRuntime, Runtime};
use futures::stream;
use tokio::sync::mpsc;
use tokio::time::Instant;

use super::*;

/// An engine that predates `GetKvSnapshot`.
fn no_snapshot() -> GetSnapshot {
    Box::new(|| Box::pin(future::ready(Err(tonic::Status::unimplemented("")))))
}

#[tokio::test]
async fn subscription_failures_select_fallback_or_no_feed() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let failing = |code| {
        let attempts = attempts.clone();
        (0..2).map(move |rank| {
            let attempts = attempts.clone();
            let subscribe: Subscribe = Box::new(move || {
                attempts.fetch_add(1, Ordering::SeqCst);
                Box::pin(future::ready(Err(tonic::Status::new(code, "injected"))))
            });
            (
                rank,
                KvEventCalls {
                    subscribe,
                    snapshot: no_snapshot(),
                },
            )
        })
    };

    // An engine without the KvEvents service: None signals ZMQ fallback.
    let sources = grpc_kv_event_sources(
        failing(tonic::Code::Unimplemented),
        None,
        CancellationToken::new(),
    )
    .await
    .unwrap();
    assert!(sources.is_none());

    // A stream it lists but cannot serve: one attempt, no ZMQ fallback, no publisher.
    attempts.store(0, Ordering::SeqCst);
    let sources = grpc_kv_event_sources(
        failing(tonic::Code::FailedPrecondition),
        None,
        CancellationToken::new(),
    )
    .await
    .unwrap();
    assert!(sources.unwrap().is_empty());
    assert_eq!(attempts.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_stream_opened_before_its_snapshot_drops_the_batches_the_snapshot_holds() {
    let batch = |sequence| -> KvBatch {
        let batch = KvEventBatch {
            ts: 0.0,
            events: Vec::new(),
            data_parallel_rank: Some(0),
        };
        Ok((sequence, batch))
    };
    let is_subscribed = Arc::new(AtomicBool::new(false));
    let subscribed = is_subscribed.clone();
    let mut calls = KvEventCalls {
        subscribe: Box::new(move || {
            subscribed.store(true, Ordering::SeqCst);
            let undecodable = Err(anyhow::anyhow!("undecodable"));
            let batches = [batch(5), undecodable, batch(6), batch(7), batch(8)];
            Box::pin(future::ready(Ok(stream::iter(batches).boxed())))
        }),
        // The engine's snapshot holds the batches it sent a subscriber before the call.
        snapshot: Box::new(move || {
            assert!(is_subscribed.load(Ordering::SeqCst));
            Box::pin(future::ready(Ok(KvSnapshot {
                stores: Vec::new(),
                next_sequence: 7,
                is_complete: true,
            })))
        }),
    };

    let (_, batches) = open(&mut calls, 0).await.unwrap();
    let sequences = batches.filter_map(|batch| future::ready(batch.ok().map(|batch| batch.0)));
    assert_eq!(sequences.collect::<Vec<_>>().await, [7, 8]);
}

#[tokio::test(start_paused = true)]
async fn an_ended_stream_is_reopened_at_once_unless_it_delivered_nothing() {
    let drt = DistributedRuntime::new(
        Runtime::from_current().unwrap(),
        DistributedConfig::process_local(),
    )
    .await
    .unwrap();
    let endpoint = drt.namespace("kv-resubscribe").unwrap();
    let endpoint = endpoint.component("worker").unwrap().endpoint("generate");
    let publisher = Arc::new(
        KvEventPublisher::new_with_local_indexer(endpoint, 4, None, false, 0, None).unwrap(),
    );

    let batch = |sequence| -> KvBatchStream {
        let batch = KvEventBatch {
            ts: 0.0,
            events: vec![RawKvEvent::AllBlocksCleared { ownership: None }],
            data_parallel_rank: Some(0),
        };
        stream::iter([Ok((sequence, batch))]).boxed()
    };
    // Initial stream yields one batch, then reopened streams yield: one batch, empty, pending.
    let mut streams = [
        batch(0),
        batch(1),
        stream::empty().boxed(),
        stream::pending().boxed(),
    ]
    .into_iter();
    let (opened, mut opened_at) = mpsc::unbounded_channel();
    let calls = KvEventCalls {
        subscribe: Box::new(move || {
            opened.send(Instant::now()).unwrap();
            Box::pin(future::ready(Ok(streams.next().unwrap())))
        }),
        snapshot: no_snapshot(),
    };

    let cancel = CancellationToken::new();
    let mut sources = grpc_kv_event_sources([(0, calls)], None, cancel.clone())
        .await
        .unwrap()
        .unwrap();
    let KvEventSource::Push { on_ready, .. } = sources.remove(0) else {
        unreachable!("gRPC sources are push sources");
    };
    on_ready(publisher.clone()).unwrap();

    let mut next_open = async || {
        tokio::time::timeout(Duration::from_secs(60), opened_at.recv())
            .await
            .expect("the stream was not reopened")
            .unwrap()
    };
    let _initial = next_open().await;
    let first_reopen = next_open().await;
    let second_reopen = next_open().await;
    let third_reopen = next_open().await;
    // Each stream that delivered a batch is reopened at once; the empty one after the delay.
    assert_eq!(second_reopen - first_reopen, Duration::ZERO);
    assert_eq!(third_reopen - second_reopen, RESUBSCRIBE_DELAY);
    // Both batches were translated: the initial stream's and the first reopened stream's.
    assert_eq!(publisher.next_event_id(), 2);
    cancel.cancel();
    drt.shutdown();
}

#[tokio::test(start_paused = true)]
async fn a_transient_snapshot_failure_still_recovers_on_a_later_gap() {
    let drt = DistributedRuntime::new(
        Runtime::from_current().unwrap(),
        DistributedConfig::process_local(),
    )
    .await
    .unwrap();
    let endpoint = drt.namespace("kv-transient-snapshot").unwrap();
    let endpoint = endpoint.component("worker").unwrap().endpoint("generate");
    let publisher = Arc::new(
        KvEventPublisher::new_with_local_indexer(endpoint, 4, None, false, 0, None).unwrap(),
    );

    let clear_batch = |sequence| -> KvBatch {
        Ok((
            sequence,
            KvEventBatch {
                ts: 0.0,
                events: vec![RawKvEvent::AllBlocksCleared { ownership: None }],
                data_parallel_rank: Some(0),
            },
        ))
    };
    let initial = stream::iter([clear_batch(0), clear_batch(2)])
        .chain(stream::pending())
        .boxed();
    let mut streams = [initial, stream::pending().boxed()].into_iter();
    let (reloaded, mut reloaded_rx) = mpsc::unbounded_channel();
    let snapshot_attempts = Arc::new(AtomicUsize::new(0));
    let attempts = snapshot_attempts.clone();
    let calls = KvEventCalls {
        subscribe: Box::new(move || Box::pin(future::ready(Ok(streams.next().unwrap())))),
        snapshot: Box::new(move || {
            let attempt = attempts.fetch_add(1, Ordering::SeqCst);
            if attempt == 0 {
                Box::pin(future::ready(Err(tonic::Status::unavailable("transient"))))
            } else {
                reloaded.send(()).unwrap();
                Box::pin(future::ready(Ok(KvSnapshot {
                    stores: Vec::new(),
                    next_sequence: 3,
                    is_complete: true,
                })))
            }
        }),
    };

    let cancel = CancellationToken::new();
    let mut sources = grpc_kv_event_sources([(0, calls)], None, cancel.clone())
        .await
        .unwrap()
        .unwrap();
    let KvEventSource::Push { on_ready, .. } = sources.remove(0) else {
        unreachable!("gRPC sources are push sources");
    };
    on_ready(publisher.clone()).unwrap();

    tokio::time::timeout(Duration::from_secs(60), reloaded_rx.recv())
        .await
        .expect("a sequence gap after a transient snapshot failure must trigger reload")
        .unwrap();
    assert_eq!(snapshot_attempts.load(Ordering::SeqCst), 2);
    cancel.cancel();
    drt.shutdown();
}
