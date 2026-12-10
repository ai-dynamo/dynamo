// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use dynamo_kv_events::event::{KV_EVENT_SUBJECT, KvCacheEventData, RouterEvent};
use dynamo_kv_events::residency::StorageTier;
use dynamo_kv_events::zmq_wire::{BlockHashValue, Locality, RawKvEvent};
use dynamo_kv_indexer::host::{KvIndexerInterface, KvIndexerMetrics, LocalKvIndexer};
use dynamo_runtime::distributed::DistributedConfig;
use dynamo_runtime::transports::event_plane::EventSubscriber;
use dynamo_runtime::{DistributedRuntime, Runtime};
use futures::stream;
use tokio::sync::mpsc;
use tokio::time::Instant;

use super::*;

#[tokio::test]
async fn subscription_failures_select_fallback_or_no_feed() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let failing = |code| {
        let attempts = attempts.clone();
        (0..2).map(move |rank| {
            let attempts = attempts.clone();
            let subscribe: Subscribe = Box::new(move |_needs_snapshot| {
                attempts.fetch_add(1, Ordering::SeqCst);
                Box::pin(future::ready(Err(tonic::Status::new(code, "injected"))))
            });
            (
                rank,
                KvEventCalls {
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
async fn unified_snapshot_stream_reads_until_end_and_continues_with_live_batches() {
    let batch = |sequence| -> Result<KvEventStreamItem, KvStreamError> {
        Ok(KvEventStreamItem::Batch(
            sequence,
            KvEventBatch {
                ts: 0.0,
                events: Vec::new(),
                data_parallel_rank: Some(0),
            },
        ))
    };
    let asked_snapshot = Arc::new(AtomicBool::new(false));
    let asked = asked_snapshot.clone();
    let mut calls = KvEventCalls {
        subscribe: Box::new(move |needs_snapshot| {
            asked.store(needs_snapshot, Ordering::SeqCst);
            let items = vec![
                Ok(KvEventStreamItem::SnapshotEvents(Vec::new())),
                Ok(KvEventStreamItem::SnapshotEnd {
                    next_sequence: 7,
                    is_complete: true,
                }),
                batch(7),
                Err(KvStreamError::Decode(anyhow::anyhow!("undecodable"))),
                batch(8),
            ];
            Box::pin(future::ready(Ok(stream::iter(items).boxed())))
        }),
        has_snapshot: true,
    };

    let (outcome, remaining) = open(&mut calls, 0, true).await.unwrap();
    assert!(asked_snapshot.load(Ordering::SeqCst));
    let SnapshotOutcome::Loaded(snapshot) = outcome else {
        panic!("expected loaded snapshot");
    };
    assert_eq!(snapshot.next_sequence, 7);
    assert!(snapshot.is_complete);
    let sequences: Vec<u64> = remaining
        .filter_map(|item| {
            future::ready(match item {
                Ok(KvEventStreamItem::Batch(seq, _)) => Some(seq),
                _ => None,
            })
        })
        .collect()
        .await;
    assert_eq!(sequences, [7, 8]);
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

    let batch = |sequence| -> KvEventStream {
        let batch = KvEventBatch {
            ts: 0.0,
            events: vec![RawKvEvent::AllBlocksCleared { ownership: None }],
            data_parallel_rank: Some(0),
        };
        stream::iter([Ok(KvEventStreamItem::Batch(sequence, batch))]).boxed()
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
        subscribe: Box::new(move |needs_snapshot| {
            assert!(!needs_snapshot);
            opened.send(Instant::now()).unwrap();
            Box::pin(future::ready(Ok(streams.next().unwrap())))
        }),
        has_snapshot: false,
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

    let clear_batch = |sequence| -> Result<KvEventStreamItem, KvStreamError> {
        Ok(KvEventStreamItem::Batch(
            sequence,
            KvEventBatch {
                ts: 0.0,
                events: vec![RawKvEvent::AllBlocksCleared { ownership: None }],
                data_parallel_rank: Some(0),
            },
        ))
    };
    let live_with_gap = stream::iter([clear_batch(0), clear_batch(2)])
        .chain(stream::pending())
        .boxed();
    let mut live_streams = [live_with_gap].into_iter();
    let (reloaded, mut reloaded_rx) = mpsc::unbounded_channel();
    let snapshot_attempts = Arc::new(AtomicUsize::new(0));
    let attempts = snapshot_attempts.clone();
    let calls = KvEventCalls {
        subscribe: Box::new(move |needs_snapshot| {
            if !needs_snapshot {
                return Box::pin(future::ready(Ok(live_streams.next().unwrap())));
            }
            let attempt = attempts.fetch_add(1, Ordering::SeqCst);
            if attempt == 0 {
                Box::pin(future::ready(Err(tonic::Status::unavailable("transient"))))
            } else {
                reloaded.send(()).unwrap();
                let recovered = stream::iter([Ok(KvEventStreamItem::SnapshotEnd {
                    next_sequence: 3,
                    is_complete: true,
                })])
                .chain(stream::pending())
                .boxed();
                Box::pin(future::ready(Ok(recovered)))
            }
        }),
        has_snapshot: true,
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

#[tokio::test]
async fn tiered_snapshot_with_evicted_ancestors_populates_local_indexer_and_drops_remote() {
    let drt = DistributedRuntime::new(
        Runtime::from_current().unwrap(),
        DistributedConfig::process_local(),
    )
    .await
    .unwrap();
    let endpoint = drt.namespace("kv-tiered-snapshot").unwrap();
    let endpoint = endpoint.component("worker").unwrap().endpoint("generate");
    let mut subscriber = EventSubscriber::for_endpoint(&endpoint, KV_EVENT_SUBJECT)
        .await
        .unwrap()
        .typed::<Vec<RouterEvent>>();
    let publisher = Arc::new(
        KvEventPublisher::new_with_local_indexer(endpoint, 2, None, false, 0, None).unwrap(),
    );
    // The snapshot is published once, so wait for the event-plane subscription to connect first.
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            publisher
                .publish(dynamo_kv_events::event::KvCacheEvent {
                    event_id: publisher.next_event_id(),
                    data: KvCacheEventData::Cleared,
                    dp_rank: 0,
                })
                .unwrap();
            if let Ok(Some(batch)) =
                tokio::time::timeout(Duration::from_millis(50), subscriber.next()).await
            {
                batch.unwrap();
                break;
            }
        }
    })
    .await
    .expect("KV publisher did not connect to subscriber");

    let store = |hash: u64,
                 parent: Option<u64>,
                 tokens: Vec<u32>,
                 medium: &str,
                 locality: Option<Locality>| RawKvEvent::BlockStored {
        block_hashes: vec![BlockHashValue::Unsigned(hash)],
        parent_block_hash: parent.map(BlockHashValue::Unsigned),
        token_ids: tokens,
        block_size: 2,
        medium: Some(medium.to_string()),
        lora_name: None,
        cache_namespace: None,
        block_mm_infos: None,
        is_eagle: Some(false),
        group_idx: Some(0),
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality,
        ownership: None,
        session_id: None,
    };
    let remove = |hash: u64, medium: &str| RawKvEvent::BlockRemoved {
        block_hashes: vec![BlockHashValue::Unsigned(hash)],
        medium: Some(medium.to_string()),
        group_idx: Some(0),
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
    };

    // Pass 1a: live GPU block 10, taught evicted GPU ancestor 20, CPU child 21, STORAGE child 22,
    // and REMOTE block 30 (dropped by normalizer). Pass 2: remove taught GPU ancestor 20.
    // Then live batch 5 stores GPU block 11 under 10.
    let snapshot_events = vec![
        store(10, None, vec![1, 2], "GPU", None),
        store(20, None, vec![3, 4], "GPU", None),
        store(21, Some(20), vec![5, 6], "CPU", Some(Locality::Local)),
        store(22, Some(21), vec![7, 8], "STORAGE", Some(Locality::Local)),
        store(30, None, vec![9, 10], "STORAGE", Some(Locality::Remote)),
        remove(20, "GPU"),
    ];
    let live_event = store(11, Some(10), vec![11, 12], "GPU", None);
    let calls = KvEventCalls {
        subscribe: Box::new(move |needs_snapshot| {
            assert!(needs_snapshot);
            let live_batch = KvEventBatch {
                ts: 1.0,
                events: vec![live_event.clone()],
                data_parallel_rank: Some(0),
            };
            let items = vec![
                Ok(KvEventStreamItem::SnapshotEvents(snapshot_events.clone())),
                Ok(KvEventStreamItem::SnapshotEnd {
                    next_sequence: 5,
                    is_complete: true,
                }),
                Ok(KvEventStreamItem::Batch(5, live_batch)),
            ];
            Box::pin(future::ready(Ok(stream::iter(items)
                .chain(stream::pending())
                .boxed())))
        }),
        has_snapshot: true,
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

    let indexer = LocalKvIndexer::new(
        cancel.child_token(),
        2,
        Arc::new(KvIndexerMetrics::new_unregistered()),
        64,
    );

    // Drain published events until live GPU block 11 has landed in the indexer.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let mut saw_live_block = false;
    while !saw_live_block && tokio::time::Instant::now() < deadline {
        let (_envelope, batch) = tokio::time::timeout(Duration::from_secs(2), subscriber.next())
            .await
            .expect("timed out waiting for router events")
            .expect("subscriber closed")
            .expect("decode router events");
        for event in batch {
            if let KvCacheEventData::Stored(ref data) = event.event.data
                && data.blocks.iter().any(|b| b.block_hash.0 == 11)
            {
                saw_live_block = true;
            }
            indexer.apply_event_with_buffer(event).await.unwrap();
        }
    }
    assert!(saw_live_block, "live post-snapshot batch was not delivered");
    indexer.flush().await;

    let dumped = indexer.dump_events().await.unwrap();
    let mut by_tier: std::collections::HashMap<StorageTier, Vec<u64>> = Default::default();
    for event in dumped {
        if let KvCacheEventData::Stored(data) = event.event.data {
            let hashes = by_tier.entry(event.storage_tier).or_default();
            hashes.extend(data.blocks.iter().map(|b| b.block_hash.0));
        }
    }
    for hashes in by_tier.values_mut() {
        hashes.sort_unstable();
    }
    assert_eq!(by_tier.get(&StorageTier::Device), Some(&vec![10, 11]));
    assert_eq!(by_tier.get(&StorageTier::HostPinned), Some(&vec![21]));
    assert_eq!(by_tier.get(&StorageTier::Disk), Some(&vec![22]));
    assert!(!by_tier.contains_key(&StorageTier::External));

    cancel.cancel();
    drt.shutdown();
}
