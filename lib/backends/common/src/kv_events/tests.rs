// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicUsize, Ordering};

use dynamo_kv_events::zmq_wire::RawKvEvent;
use dynamo_runtime::distributed::DistributedConfig;
use dynamo_runtime::{DistributedRuntime, Runtime};
use futures::stream;
use tokio::sync::mpsc;
use tokio::time::Instant;

use super::*;

fn live_batch(sequence: u64, events: Vec<RawKvEvent>) -> KvBatch {
    Ok(SequencedKvBatch {
        sequence,
        batch: KvEventBatch {
            ts: 0.0,
            events,
            data_parallel_rank: Some(0),
        },
    })
}

#[tokio::test]
async fn subscription_failures_select_fallback_or_no_feed() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let failing = |code| {
        let attempts = attempts.clone();
        (0..2).map(move |rank| {
            let attempts = attempts.clone();
            let subscribe: Subscribe = Box::new(move |_with_snapshot| {
                attempts.fetch_add(1, Ordering::SeqCst);
                Box::pin(future::ready(Err(tonic::Status::new(code, "injected"))))
            });
            (
                rank,
                KvEventSubscription {
                    subscribe,
                    has_snapshot: false,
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
async fn snapshot_precondition_failure_falls_back_to_live_stream() {
    let saw_snapshot_request = Arc::new(AtomicUsize::new(0));
    let flag = saw_snapshot_request.clone();
    let mut sub = KvEventSubscription {
        subscribe: Box::new(move |with_snapshot| {
            if with_snapshot {
                flag.fetch_add(1, Ordering::SeqCst);
                Box::pin(future::ready(Err(tonic::Status::failed_precondition(
                    "no snapshot endpoint",
                ))))
            } else {
                Box::pin(future::ready(Ok((
                    None,
                    stream::iter([live_batch(7, vec![])]).boxed(),
                ))))
            }
        }),
        has_snapshot: true,
    };

    let (outcome, batches) = open(&mut sub, 0, false).await.unwrap();
    assert!(matches!(outcome, SnapshotOutcome::Unavailable));
    assert!(!sub.has_snapshot);
    assert_eq!(saw_snapshot_request.load(Ordering::SeqCst), 1);
    let sequences: Vec<u64> = batches
        .filter_map(|batch| future::ready(batch.ok().map(|b| b.sequence)))
        .collect()
        .await;
    assert_eq!(sequences, [7]);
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

    let cleared = |sequence| -> KvBatchStream {
        stream::iter([live_batch(
            sequence,
            vec![RawKvEvent::AllBlocksCleared { ownership: None }],
        )])
        .boxed()
    };
    let mut streams = [
        cleared(0),
        cleared(1),
        stream::empty().boxed(),
        stream::pending().boxed(),
    ]
    .into_iter();
    let (opened, mut opened_at) = mpsc::unbounded_channel();
    let sub = KvEventSubscription {
        subscribe: Box::new(move |_with_snapshot| {
            opened.send(Instant::now()).unwrap();
            Box::pin(future::ready(Ok((None, streams.next().unwrap()))))
        }),
        has_snapshot: false,
    };

    let cancel = CancellationToken::new();
    let mut sources = grpc_kv_event_sources([(0, sub)], None, cancel.clone())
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
    assert_eq!(publisher.next_event_id(), 2);
    cancel.cancel();
    drt.shutdown();
}
