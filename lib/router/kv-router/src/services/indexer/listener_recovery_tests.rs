// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::services::indexer::registry::WorkerRegistry;
use crate::services::indexer::server::{AppState, create_router};
use dynamo_kv_events::event::KvCacheEventData;
use dynamo_kv_events::residency::StorageTier;
use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
use dynamo_router_protocol::identity::RoutingPartitionId;
use serde_json::json;
use std::future::Future;
use std::task::{Context, Poll, Waker};

#[path = "listener_replacement_tests.rs"]
mod replacement;

async fn register(registry: &WorkerRegistry, endpoint: &str, translated: bool) {
    register_worker(registry, 1, endpoint, translated).await;
}

async fn register_worker(
    registry: &WorkerRegistry,
    worker_id: u64,
    endpoint: &str,
    translated: bool,
) {
    register_source(registry, worker_id, 0, endpoint, translated).await;
}

async fn register_source(
    registry: &WorkerRegistry,
    worker_id: u64,
    dp_rank: u32,
    endpoint: &str,
    translated: bool,
) {
    registry
        .register(
            worker_id,
            endpoint.into(),
            dp_rank,
            "model".into(),
            "default".into(),
            4,
            None,
            translated,
            translated,
            true,
        )
        .await
        .unwrap();
}

fn registered_listener(registry: &WorkerRegistry, endpoint: &str) -> ListenerLoop {
    registered_worker_listener(registry, 1, endpoint)
}

fn registered_worker_listener(
    registry: &WorkerRegistry,
    worker_id: u64,
    endpoint: &str,
) -> ListenerLoop {
    registered_source_listener(registry, worker_id, 0, endpoint)
}

fn registered_source_listener(
    registry: &WorkerRegistry,
    worker_id: u64,
    dp_rank: u32,
    endpoint: &str,
) -> ListenerLoop {
    let record = registry.workers.get(&worker_id).unwrap().listeners[&dp_rank].clone();
    ListenerLoop::new(
        worker_id,
        dp_rank,
        record.ingest(),
        true,
        record.indexer(),
        CancellationToken::new(),
        connect_sub_socket(endpoint).unwrap(),
        None,
        record.watermark(),
    )
}

fn wire(event: serde_json::Value) -> Vec<u8> {
    wire_rank(event, 0)
}

fn wire_rank(event: serde_json::Value, dp_rank: u32) -> Vec<u8> {
    rmp_serde::to_vec_named(&(0.0_f64, vec![event], Some(dp_rank as i32))).unwrap()
}

async fn score(indexer: &Indexer, tokens: &[u32]) -> Option<u32> {
    worker_score(indexer, 1, tokens).await
}

async fn worker_score(indexer: &Indexer, worker_id: u64, tokens: &[u32]) -> Option<u32> {
    source_score(indexer, WorkerWithDpRank::new(worker_id, 0), tokens).await
}

async fn source_score(indexer: &Indexer, source: WorkerWithDpRank, tokens: &[u32]) -> Option<u32> {
    indexer.dump_events().await.unwrap();
    let hashes = compute_block_hash_for_seq(
        tokens,
        4,
        BlockHashOptions {
            cache_namespace: Some("tenant"),
            ..Default::default()
        },
    );
    indexer
        .find_matches(hashes)
        .await
        .unwrap()
        .scores
        .get(&source)
        .copied()
}

#[tokio::test]
async fn snapshot_releases_each_partition_before_waiting_for_another() {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let context = zmq::Context::new();
        let publisher = context.socket(zmq::PUB).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        let cancel = CancellationToken::new();
        let registry = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        register(&registry, &endpoint, true).await;
        registry
            .register(
                2,
                endpoint.clone(),
                0,
                "unrelated".into(),
                "default".into(),
                4,
                None,
                true,
                true,
                true,
            )
            .await
            .unwrap();
        let mut live = registered_listener(&registry, &endpoint);
        let first = wire(json!({
            "type": "BlockStored", "block_hashes": [100], "token_ids": [1, 1, 1, 1],
            "block_size": 4, "cache_salt": "tenant"
        }));
        live.apply_live_batch(0, &first).await.unwrap();
        let a = registry.workers.get(&1).unwrap().listeners[&0].clone();
        let b = registry.workers.get(&2).unwrap().listeners[&0].clone();
        let blocked = b.ingest.lock().await;
        let snapshot = registry.dump_with_normalization();
        tokio::pin!(snapshot);
        assert!(matches!(
            snapshot
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop())),
            Poll::Pending
        ));
        let next = wire(json!({
            "type": "BlockStored", "block_hashes": [101], "parent_block_hash": 100,
            "token_ids": [2, 2, 2, 2], "block_size": 4
        }));
        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            tokio::select! {
                result = live.apply_live_batch(1, &next) => result.unwrap(),
                _ = &mut snapshot => panic!("B is still locked"),
            }
        })
        .await
        .expect("A ingests while the unrelated partition is blocked");
        drop(blocked);
        let dump = snapshot.await.unwrap();
        let captured = &dump["model:default"];
        let watermark = captured["normalization_state"][0]["watermark"]
            .as_u64()
            .unwrap();
        let events: Vec<dynamo_kv_events::event::RouterEvent> =
            serde_json::from_value(captured["events"].clone()).unwrap();
        let blocks: usize = events
            .iter()
            .map(|event| match &event.event.data {
                KvCacheEventData::Stored(store) => store.blocks.len(),
                _ => 0,
            })
            .sum();
        assert_eq!(
            blocks as u64,
            watermark + 1,
            "index and listener captured the same batch"
        );
        assert_eq!(a.watermark.load(Ordering::Acquire), 1);
        cancel.cancel();
    })
    .await
    .expect("partition checkpoint completes");
}

#[rstest::rstest]
#[case::worker("worker")]
#[case::all_groups("all_groups")]
#[case::last_rank("last_rank")]
#[tokio::test]
async fn snapshot_finishes_before_source_removal(#[case] removal: &str) {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let context = zmq::Context::new();
        let publisher = context.socket(zmq::PUB).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        let cancel = CancellationToken::new();
        let registry = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        register(&registry, &endpoint, true).await;
        registered_listener(&registry, &endpoint)
            .apply_live_batch(
                0,
                &wire(json!({
                    "type": "BlockStored", "block_hashes": [100], "token_ids": [1, 1, 1, 1],
                    "block_size": 4, "cache_salt": "tenant"
                })),
            )
            .await
            .unwrap();
        let record = registry.workers.get(&1).unwrap().listeners[&0].clone();
        let ingest = record.ingest.lock().await;
        let snapshot = registry.dump_with_normalization();
        tokio::pin!(snapshot);
        assert!(matches!(
            snapshot
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop())),
            Poll::Pending
        ));
        let deregister = async {
            match removal {
                "worker" => registry.deregister(1, "model", "default").await,
                "all_groups" => registry.deregister_all_routing_groups(1, "model").await,
                "last_rank" => registry.deregister_dp_rank(1, 0, "model", "default").await,
                _ => unreachable!(),
            }
        };
        tokio::pin!(deregister);
        assert!(matches!(
            deregister
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop())),
            Poll::Pending
        ));
        assert!(registry.has_listener(1, 0));
        drop(ingest);
        let dump = snapshot.await.unwrap();
        deregister.await.unwrap();
        assert_eq!(
            dump["model:default"]["normalization_state"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        let events: Vec<dynamo_kv_events::event::RouterEvent> =
            serde_json::from_value(dump["model:default"]["events"].clone()).unwrap();
        assert!(events.iter().any(|event| matches!(
            &event.event.data,
            KvCacheEventData::Stored(data) if !data.blocks.is_empty()
        )));
        cancel.cancel();
    })
    .await
    .expect("snapshot and source removal complete");
}

#[rstest::rstest]
#[case::worker_same_rank("worker", 0)]
#[case::worker_other_rank("worker", 1)]
#[case::rank("rank", 0)]
#[case::all_groups("all_groups", 0)]
#[tokio::test]
async fn replacement_waits_for_queued_removal(
    #[case] removal: &str,
    #[case] replacement_rank: u32,
) {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let context = zmq::Context::new();
        let publisher = context.socket(zmq::PUB).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        let cancel = CancellationToken::new();
        let registry = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        register(&registry, &endpoint, true).await;
        let indexer = registry.workers.get(&1).unwrap().listeners[&0].indexer();
        let Indexer::Single { primary, .. } = &indexer else {
            unreachable!();
        };
        let permits = primary.saturate_mutation_queue_for_test().await;
        let deregister = async {
            match removal {
                "worker" => registry.deregister(1, "model", "default").await,
                "rank" => registry.deregister_dp_rank(1, 0, "model", "default").await,
                "all_groups" => registry.deregister_all_routing_groups(1, "model").await,
                _ => unreachable!(),
            }
        };
        tokio::pin!(deregister);
        assert!(matches!(
            deregister.as_mut().poll(&mut Context::from_waker(Waker::noop())),
            Poll::Pending
        ));
        let replacement = register_source(&registry, 1, replacement_rank, &endpoint, true);
        tokio::pin!(replacement);
        assert!(matches!(
            replacement.as_mut().poll(&mut Context::from_waker(Waker::noop())),
            Poll::Pending
        ));
        assert!(!registry.has_worker(1));
        // Another worker can register despite this worker's full mutation queue.
        register_worker(&registry, 2, &endpoint, false).await;
        drop(permits);
        deregister.await.unwrap();
        replacement.await;
        let mut live = registered_source_listener(&registry, 1, replacement_rank, &endpoint);
        live.apply_live_batch(
            0,
            &wire_rank(
                json!({
                    "type": "BlockStored", "block_hashes": [200], "token_ids": [1, 1, 1, 1],
                    "block_size": 4, "cache_salt": "tenant"
                }),
                replacement_rank,
            ),
        )
        .await
        .unwrap();
        let dump = registry.dump_with_normalization().await.unwrap();
        assert_eq!(
            source_score(&live.indexer, WorkerWithDpRank::new(1, replacement_rank), &[1; 4]).await,
            Some(1)
        );
        let events: Vec<dynamo_kv_events::event::RouterEvent> =
            serde_json::from_value(dump["model:default"]["events"].clone()).unwrap();
        assert!(events.iter().any(|event| {
            event.worker_id == 1
                && event.event.dp_rank == replacement_rank
                && matches!(&event.event.data, KvCacheEventData::Stored(data) if !data.blocks.is_empty())
        }));
        cancel.cancel();
    })
    .await
    .expect("replacement starts after cleanup without blocking unrelated registration");
}

#[rstest::rstest]
#[case::worker(true)]
#[case::rank(false)]
#[tokio::test]
async fn replacement_waits_for_detached_translated_removal(#[case] whole_worker: bool) {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let context = zmq::Context::new();
        let publisher = context.socket(zmq::PUB).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        let cancel = CancellationToken::new();
        let registry = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        register(&registry, &endpoint, true).await;
        let mut previous = registered_listener(&registry, &endpoint);
        previous
            .apply_live_batch(
                0,
                &wire(json!({
                    "type": "BlockStored", "block_hashes": [100], "token_ids": [1, 1, 1, 1],
                    "block_size": 4, "cache_salt": "tenant"
                })),
            )
            .await
            .unwrap();
        assert_eq!(score(&previous.indexer, &[1; 4]).await, Some(1));
        let Indexer::Single { primary, .. } = &previous.indexer else {
            unreachable!();
        };
        let permits = primary.saturate_mutation_queue_for_test().await;
        let mut removal = Box::pin(async {
            if whole_worker {
                registry.deregister(1, "model", "default").await
            } else {
                registry.deregister_dp_rank(1, 0, "model", "default").await
            }
        });
        assert!(matches!(
            removal
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop())),
            Poll::Pending
        ));
        assert!(!registry.has_listener(1, 0));
        // Drop the caller while cleanup still waits for reset queue capacity.
        drop(removal);
        let mut replacement = Box::pin(register(&registry, &endpoint, true));
        assert!(matches!(
            replacement
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop())),
            Poll::Pending
        ));
        drop(permits);
        replacement.await;
        let mut live = registered_listener(&registry, &endpoint);
        assert_eq!(score(&live.indexer, &[1; 4]).await, None);
        live.apply_live_batch(
            0,
            &wire(json!({
                "type": "BlockStored", "block_hashes": [200], "token_ids": [2, 2, 2, 2],
                "block_size": 4, "cache_salt": "tenant"
            })),
        )
        .await
        .unwrap();
        assert_eq!(score(&live.indexer, &[2; 4]).await, Some(1));
        let dump = registry.dump_with_normalization().await.unwrap();
        assert_eq!(
            dump["model:default"]["normalization_state"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        cancel.cancel();
    })
    .await
    .expect("replacement starts after detached removal finishes");
}

#[rstest::rstest]
#[case::active(false)]
#[case::cancelled(true)]
#[tokio::test]
async fn peer_recovery_rejects_inflight_source_removal(#[case] cancel_removal: bool) {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let context = zmq::Context::new();
        let publisher = context.socket(zmq::PUB).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        let cancel = CancellationToken::new();
        let registry = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        register(&registry, &endpoint, true).await;
        let mut previous = registered_listener(&registry, &endpoint);
        previous
            .apply_live_batch(
                0,
                &wire(json!({
                    "type": "BlockStored", "block_hashes": [100], "token_ids": [1, 1, 1, 1],
                    "block_size": 4, "cache_salt": "tenant"
                })),
            )
            .await
            .unwrap();
        let snapshot = registry.dump_with_normalization().await.unwrap();
        let app = axum::Router::new().route(
            "/dump",
            axum::routing::get(move || {
                let dump = snapshot.clone();
                async move { axum::Json(dump) }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server_cancel = cancel.clone();
        let server = tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(server_cancel.cancelled_owned())
                .await
                .unwrap();
        });
        registry.signal_ready();
        let Indexer::Single { primary, .. } = &previous.indexer else {
            unreachable!();
        };
        let permits = primary.saturate_mutation_queue_for_test().await;
        let mut removal = Some(Box::pin(registry.deregister(1, "model", "default")));
        assert!(matches!(
            removal
                .as_mut()
                .unwrap()
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop())),
            Poll::Pending
        ));
        assert!(!registry.has_worker(1));
        if cancel_removal {
            drop(removal.take());
        }
        let client = reqwest::Client::new();
        let error = crate::services::indexer::recovery::try_recover_from_peer(
            &client,
            &url,
            registry.index(),
            Some(&registry),
        )
        .await
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cannot overlap worker registration or removal")
        );
        assert!(registry.recovered.lock().is_empty());
        drop(permits);
        if let Some(removal) = removal {
            removal.await.unwrap();
        } else {
            while registry.has_worker_operations() {
                tokio::task::yield_now().await;
            }
        }
        crate::services::indexer::recovery::try_recover_from_peer(
            &client,
            &url,
            registry.index(),
            Some(&registry),
        )
        .await
        .unwrap();
        register(&registry, &endpoint, true).await;
        let live = registered_listener(&registry, &endpoint);
        assert_eq!(score(&live.indexer, &[1; 4]).await, Some(1));
        cancel.cancel();
        server.await.unwrap();
    })
    .await
    .expect("recovery waits for the source-removal boundary");
}

#[rstest::rstest]
#[case::other_worker(2, 0, "worker", true)]
#[case::other_rank(1, 1, "rank", true)]
#[case::last_rank(1, 1, "last_rank", false)]
#[case::unregistered_worker(1, 1, "unregistered_worker", false)]
#[tokio::test]
async fn source_removal_keeps_recovered_entries_and_metadata_aligned(
    #[case] worker_id: u64,
    #[case] dp_rank: u32,
    #[case] removal: &str,
    #[case] preserved: bool,
) {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let context = zmq::Context::new();
        let publisher = context.socket(zmq::PUB).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        let cancel = CancellationToken::new();
        let state = Arc::new(AppState::new_with_cancel_token(1, cancel.clone()).unwrap());
        for (source_worker, source_rank) in [(1, 0), (worker_id, dp_rank)] {
            register_source(&state.registry, source_worker, source_rank, &endpoint, true).await;
            registered_source_listener(&state.registry, source_worker, source_rank, &endpoint)
                .apply_live_batch(
                    0,
                    &wire_rank(
                        json!({
                            "type": "BlockStored", "block_hashes": [100], "token_ids": [1, 1, 1, 1],
                            "block_size": 4, "cache_salt": "tenant"
                        }),
                        source_rank,
                    ),
                )
                .await
                .unwrap();
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server_cancel = cancel.clone();
        let server = tokio::spawn(async move {
            axum::serve(listener, create_router(state))
                .with_graceful_shutdown(server_cancel.cancelled_owned())
                .await
                .unwrap();
        });
        let recovered = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        crate::services::indexer::recovery::try_recover_from_peer(
            &reqwest::Client::new(),
            &url,
            recovered.index(),
            Some(&recovered),
        )
        .await
        .unwrap();
        if removal == "unregistered_worker" {
            recovered
                .remove_worker_blocks(1, &RoutingPartitionId::new("model", "default"))
                .await;
        } else {
            register_worker(&recovered, 1, &endpoint, true).await;
            if removal == "rank" {
                register_source(&recovered, 1, 2, &endpoint, true).await;
            }
            if removal == "worker" {
                recovered.deregister(1, "model", "default").await.unwrap();
            } else {
                recovered
                    .deregister_dp_rank(1, 0, "model", "default")
                    .await
                    .unwrap();
            }
        }
        let dump = recovered.dump_with_normalization().await.unwrap();
        let has_snapshot = dump["model:default"]["normalization_state"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|snapshot| snapshot["worker_id"] == worker_id && snapshot["dp_rank"] == dp_rank);
        assert_eq!(has_snapshot, preserved);
        register_source(&recovered, worker_id, dp_rank, &endpoint, true).await;
        let mut live = registered_source_listener(&recovered, worker_id, dp_rank, &endpoint);
        let source = WorkerWithDpRank::new(worker_id, dp_rank);
        assert_eq!(
            source_score(&live.indexer, source, &[1; 4]).await,
            preserved.then_some(1)
        );
        live.apply_live_batch(
            1,
            &wire_rank(
                json!({
                    "type": "BlockStored", "block_hashes": [101], "parent_block_hash": 100,
                    "token_ids": [2, 2, 2, 2], "block_size": 4
                }),
                dp_rank,
            ),
        )
        .await
        .unwrap();
        assert_eq!(
            source_score(&live.indexer, source, &[1, 1, 1, 1, 2, 2, 2, 2]).await,
            preserved.then_some(2)
        );
        if !preserved {
            live.apply_live_batch(
                2,
                &wire_rank(
                    json!({
                        "type": "BlockStored", "block_hashes": [200], "token_ids": [1, 1, 1, 1],
                        "block_size": 4, "cache_salt": "tenant"
                    }),
                    dp_rank,
                ),
            )
            .await
            .unwrap();
            assert_eq!(source_score(&live.indexer, source, &[1; 4]).await, Some(1));
        }
        cancel.cancel();
        server.await.unwrap();
    })
    .await
    .expect("removal keeps the recovered index and normalizer together");
}

#[rstest::rstest]
#[case::raw(true)]
#[case::index_only(false)]
#[tokio::test]
async fn peer_block_size_mismatch_preserves_local_state(#[case] raw: bool) {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let context = zmq::Context::new();
        let publisher = context.socket(zmq::PUB).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        let cancel = CancellationToken::new();
        let donor = Arc::new(AppState::new_with_cancel_token(1, cancel.clone()).unwrap());
        register(&donor.registry, &endpoint, true).await;
        registered_listener(&donor.registry, &endpoint)
            .apply_live_batch(
                0,
                &wire(json!({
                    "type": "BlockStored", "block_hashes": [100], "token_ids": [1, 1, 1, 1],
                    "block_size": 4, "cache_salt": "tenant"
                })),
            )
            .await
            .unwrap();
        let local = Arc::new(AppState::new_with_cancel_token(1, cancel.clone()).unwrap());
        local
            .registry
            .register(
                2,
                endpoint.clone(),
                0,
                "model".into(),
                "default".into(),
                8,
                None,
                true,
                true,
                true,
            )
            .await
            .unwrap();
        let mut live = registered_worker_listener(&local.registry, 2, &endpoint);
        live.apply_live_batch(
            7,
            &wire(json!({
                "type": "BlockStored", "block_hashes": [200], "token_ids": vec![2; 8],
                "block_size": 8, "cache_salt": "tenant"
            })),
        )
        .await
        .unwrap();
        let hashes = compute_block_hash_for_seq(
            &[2; 8],
            8,
            BlockHashOptions {
                cache_namespace: Some("tenant"),
                ..Default::default()
            },
        );
        live.indexer.dump_events().await.unwrap();
        assert_eq!(
            live.indexer
                .find_matches(hashes.clone())
                .await
                .unwrap()
                .scores
                .get(&WorkerWithDpRank::new(2, 0)),
            Some(&1)
        );
        let before = local.registry.dump_with_normalization().await.unwrap();
        let mut urls = Vec::new();
        let mut servers = Vec::new();
        for state in [donor, local.clone()] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            urls.push(format!("http://{}", listener.local_addr().unwrap()));
            let server_cancel = cancel.clone();
            servers.push(tokio::spawn(async move {
                axum::serve(listener, create_router(state))
                    .with_graceful_shutdown(server_cancel.cancelled_owned())
                    .await
                    .unwrap();
            }));
        }
        let client = reqwest::Client::new();
        let error = crate::services::indexer::recovery::try_recover_from_peer(
            &client,
            &urls[0],
            local.registry.index(),
            raw.then_some(&local.registry),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("block size mismatch"), "{error}");
        assert_eq!(
            local.registry.dump_with_normalization().await.unwrap(),
            before
        );
        assert!(local.registry.recovered.lock().is_empty());
        assert!(local.registry.legacy_recovered.lock().is_empty());
        assert_eq!(live.watermark.load(Ordering::Acquire), 7);

        let next = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        crate::services::indexer::recovery::try_recover_from_peer(
            &client,
            &urls[1],
            next.index(),
            Some(&next),
        )
        .await
        .unwrap();
        assert_eq!(next.dump_with_normalization().await.unwrap(), before);
        live.apply_live_batch(8, &wire(json!(["BlockRemoved", [200], "GPU"])))
            .await
            .unwrap();
        live.indexer.dump_events().await.unwrap();
        assert!(
            live.indexer
                .find_matches(hashes)
                .await
                .unwrap()
                .scores
                .is_empty()
        );
        cancel.cancel();
        for server in servers {
            server.await.unwrap();
        }
    })
    .await
    .expect("incompatible recovery preserves a valid local snapshot");
}

#[rstest::rstest]
#[case::registered_before_snapshot(true)]
#[case::registered_after_snapshot(false)]
#[tokio::test]
async fn peer_snapshot_restores_native_aliases_before_live_events(#[case] register_before: bool) {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let context = zmq::Context::new();
        let publisher = context.socket(zmq::PUB).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        let cancel = CancellationToken::new();
        let state = Arc::new(AppState::new_with_cancel_token(1, cancel.clone()).unwrap());
        register(&state.registry, &endpoint, true).await;
        let mut donor = registered_listener(&state.registry, &endpoint);
        for (seq, native, medium) in [(0, 100, "GPU"), (1, 200, "GPU"), (2, 100, "CPU")] {
            donor
                .apply_live_batch(
                    seq,
                    &wire(json!({
                        "type": "BlockStored", "block_hashes": [native], "token_ids": [1, 1, 1, 1],
                        "block_size": 4, "medium": medium, "cache_salt": "tenant"
                    })),
                )
                .await
                .unwrap();
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server_cancel = cancel.clone();
        let server = tokio::spawn(async move {
            axum::serve(listener, create_router(state))
                .with_graceful_shutdown(server_cancel.cancelled_owned())
                .await
                .unwrap();
        });
        let recovered = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        if register_before {
            register(&recovered, &endpoint, true).await;
        }
        crate::services::indexer::recovery::try_recover_from_peer(
            &reqwest::Client::new(),
            &url,
            recovered.index(),
            Some(&recovered),
        )
        .await
        .unwrap();
        if !register_before {
            register(&recovered, &endpoint, true).await;
        }
        let mut live = registered_listener(&recovered, &endpoint);
        assert_eq!(live.watermark.load(Ordering::Acquire), 2);
        assert_eq!(score(&live.indexer, &[1; 4]).await, Some(1));

        // A buffered pre-snapshot removal must not consume a recovered alias.
        live.handle_message(vec![
            vec![],
            1_u64.to_be_bytes().to_vec(),
            wire(json!(["BlockRemoved", [200], "GPU"])),
        ])
        .await
        .unwrap();
        live.apply_live_batch(3, &wire(json!(["BlockRemoved", [100], "GPU"])))
            .await
            .unwrap();
        assert_eq!(score(&live.indexer, &[1; 4]).await, Some(1));
        live.apply_live_batch(4, &wire(json!(["BlockRemoved", [100], "CPU"])))
            .await
            .unwrap();
        assert!(
            live.indexer
                .dump_events()
                .await
                .unwrap()
                .iter()
                .all(|event| event.storage_tier != StorageTier::HostPinned)
        );

        live.apply_live_batch(
            5,
            &wire(json!({
                "type": "BlockStored", "block_hashes": [201], "parent_block_hash": 200,
                "token_ids": [2, 2, 2, 2], "block_size": 4, "medium": "GPU"
            })),
        )
        .await
        .unwrap();
        assert_eq!(
            score(&live.indexer, &[1, 1, 1, 1, 2, 2, 2, 2]).await,
            Some(2)
        );
        live.apply_live_batch(6, &wire(json!(["BlockRemoved", [201, 200], "GPU"])))
            .await
            .unwrap();
        assert_eq!(score(&live.indexer, &[1; 4]).await, None);
        cancel.cancel();
        server.await.unwrap();
    })
    .await
    .expect("peer recovery and live continuation complete");
}

#[rstest::rstest]
#[case::translated(true, true, None)]
#[case::native(false, false, Some(1))]
#[case::wide_exclusion_only(true, false, Some(1))]
#[tokio::test]
async fn legacy_peer_snapshot_keeps_only_native_sources(
    #[case] engine_owned: bool,
    #[case] translated: bool,
    #[case] expected: Option<u32>,
) {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let context = zmq::Context::new();
        let publisher = context.socket(zmq::PUB).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        let cancel = CancellationToken::new();
        let donor = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        donor
            .register(
                1,
                endpoint.clone(),
                0,
                "model".into(),
                "default".into(),
                4,
                None,
                engine_owned,
                translated,
                true,
            )
            .await
            .unwrap();
        registered_listener(&donor, &endpoint)
            .apply_live_batch(
                0,
                &wire(json!({
                    "type": "BlockStored", "block_hashes": [100], "token_ids": [1, 1, 1, 1],
                    "block_size": 4, "cache_salt": "tenant"
                })),
            )
            .await
            .unwrap();
        let mut legacy = donor.dump_with_normalization().await.unwrap();
        legacy["model:default"]
            .as_object_mut()
            .unwrap()
            .remove("normalization_state");
        let app = axum::Router::new().route(
            "/dump",
            axum::routing::get(move || {
                let dump = legacy.clone();
                async move { axum::Json(dump) }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server_cancel = cancel.clone();
        let server = tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(server_cancel.cancelled_owned())
                .await
                .unwrap();
        });
        let recovered = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        crate::services::indexer::recovery::try_recover_from_peer(
            &reqwest::Client::new(),
            &url,
            recovered.index(),
            Some(&recovered),
        )
        .await
        .unwrap();
        recovered
            .register(
                1,
                endpoint.clone(),
                0,
                "model".into(),
                "default".into(),
                4,
                None,
                engine_owned,
                translated,
                true,
            )
            .await
            .unwrap();
        let live = registered_listener(&recovered, &endpoint);
        assert_eq!(score(&live.indexer, &[1; 4]).await, expected);
        cancel.cancel();
        server.await.unwrap();
    })
    .await
    .expect("legacy recovery completes");
}

/// How long a peer snapshot stalls a translated listener under sustained
/// ingestion without replay, and whether that loses events. A measurement, not
/// a CI test; `DYN_PAUSE_BLOCKS` and `DYN_PAUSE_RATE` (events/s) size it. Keep
/// the total under the default indexer's capacity (~250k blocks), which drops
/// stores beyond it:
/// cargo test -p dynamo-kv-router --features http,ingest-zmq,peer-recovery --lib
///   snapshot_ingest_pause -- --ignored --nocapture
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "measurement"]
async fn snapshot_ingest_pause() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    let env = |name: &str, default: u64| {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(default)
            .max(1)
    };
    let prefill_blocks = env("DYN_PAUSE_BLOCKS", 200_000);
    let rate = env("DYN_PAUSE_RATE", 5_000);
    const CHAIN: u64 = 64;

    let context = zmq::Context::new();
    let publisher = context.socket(zmq::PUB).unwrap();
    publisher.bind("tcp://127.0.0.1:*").unwrap();
    let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
    let cancel = CancellationToken::new();
    let registry = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
    register(&registry, &endpoint, true).await;
    let watermark = registry.workers.get(&1).unwrap().listeners[&0].watermark();
    let listener = tokio::spawn(registered_listener(&registry, &endpoint).run());
    tokio::time::sleep(Duration::from_millis(300)).await;

    // One store per event: `blocks` root-chained blocks with unique tokens.
    let store = |first_block: u64, blocks: u64| {
        wire(json!({
            "type": "BlockStored",
            "block_hashes": (first_block..first_block + blocks).collect::<Vec<_>>(),
            "token_ids": (first_block * 4..(first_block + blocks) * 4).collect::<Vec<_>>(),
            "block_size": 4, "cache_salt": "tenant"
        }))
    };
    let send = |publisher: &zmq::Socket, seq: u64, payload: Vec<u8>| {
        publisher
            .send_multipart([Vec::new(), seq.to_be_bytes().to_vec(), payload], 0)
            .unwrap();
    };
    let wait_for = |seq: u64| {
        let watermark = watermark.clone();
        async move {
            let applied = || {
                let mark = watermark.load(Ordering::Acquire);
                mark != u64::MAX && mark >= seq
            };
            tokio::time::timeout(Duration::from_secs(60), async {
                while !applied() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .unwrap_or_else(|_| {
                panic!(
                    "listener stalled at {} waiting for {seq}",
                    watermark.load(Ordering::Acquire)
                )
            });
        }
    };

    let mut seq = 0;
    let mut next_block = 1;
    while next_block <= prefill_blocks {
        send(&publisher, seq, store(next_block, CHAIN));
        next_block += CHAIN;
        seq += 1;
        if seq % 500 == 0 {
            wait_for(seq - 1).await;
        }
    }
    wait_for(seq - 1).await;

    // Sustained single-block stores at `rate` while peers take snapshots.
    let stop = Arc::new(AtomicBool::new(false));
    let sender = {
        let stop = stop.clone();
        std::thread::spawn(move || {
            let period = Duration::from_secs_f64(1.0 / rate as f64);
            let start = Instant::now();
            let mut sent = 0u64;
            while !stop.load(Ordering::Relaxed) {
                send(&publisher, seq + sent, store(next_block + sent, 1));
                sent += 1;
                if let Some(wait) =
                    (start + period * sent as u32).checked_duration_since(Instant::now())
                {
                    std::thread::sleep(wait);
                }
            }
            (seq + sent - 1, next_block + sent)
        })
    };
    let probe = {
        let watermark = watermark.clone();
        let stop = stop.clone();
        tokio::spawn(async move {
            let (mut last, mut since, mut longest) = (0, Instant::now(), Duration::ZERO);
            while !stop.load(Ordering::Relaxed) {
                let now = watermark.load(Ordering::Acquire);
                if now != last {
                    longest = longest.max(since.elapsed());
                    (last, since) = (now, Instant::now());
                }
                tokio::time::sleep(Duration::from_micros(200)).await;
            }
            longest.max(since.elapsed())
        })
    };
    tokio::time::sleep(Duration::from_millis(500)).await;
    let mut dumps = Vec::new();
    for _ in 0..5 {
        let start = Instant::now();
        registry.dump_with_normalization().await.unwrap();
        dumps.push(start.elapsed());
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    stop.store(true, Ordering::Relaxed);
    let (last_seq, end_block) = sender.join().unwrap();
    let longest_stall = probe.await.unwrap();
    wait_for(last_seq).await;

    let events: Vec<dynamo_kv_events::event::RouterEvent> = serde_json::from_value(
        registry.dump_with_normalization().await.unwrap()["model:default"]["events"].clone(),
    )
    .unwrap();
    let indexed: usize = events
        .iter()
        .map(|event| match &event.event.data {
            KvCacheEventData::Stored(data) => data.blocks.len(),
            _ => 0,
        })
        .sum();
    eprintln!(
        "prefill_blocks={prefill_blocks} rate={rate}/s dumps_ms={:?} \
         longest_watermark_stall_ms={:.1} indexed={indexed} sent={}",
        dumps.iter().map(|d| d.as_millis()).collect::<Vec<_>>(),
        longest_stall.as_secs_f64() * 1e3,
        end_block - 1,
    );
    assert_eq!(
        indexed as u64,
        end_block - 1,
        "events lost: ZMQ queues overflowed or the subscriber joined late"
    );
    cancel.cancel();
    listener.abort();
}
