// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::services::indexer::registry::WorkerRegistry;
use crate::services::indexer::server::{AppState, create_router};
use dynamo_kv_events::residency::StorageTier;
use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
use dynamo_router_protocol::identity::RoutingPartitionId;
use serde_json::json;
use std::future::Future;
use std::task::{Context, Poll, Waker};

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

fn encode_compact_bytes_json(bytes: &[u8]) -> serde_json::Value {
    #[derive(serde::Serialize)]
    struct Wrapper<'a>(#[serde(with = "dynamo_kv_events::zmq_wire::compact_bytes")] &'a [u8]);
    serde_json::to_value(Wrapper(bytes)).unwrap()
}

fn decode_compact_bytes_json(value: &serde_json::Value) -> Vec<u8> {
    #[derive(serde::Deserialize)]
    struct Wrapper(#[serde(with = "dynamo_kv_events::zmq_wire::compact_bytes")] Vec<u8>);
    serde_json::from_value::<Wrapper>(value.clone()).unwrap().0
}

fn track_refcount(dedup: &mut EventDedupFilter, tier: StorageTier, hash: u64, count: usize) {
    let store = dynamo_kv_events::event::KvCacheStoreData {
        parent_hash: None,
        start_position: None,
        blocks: vec![dynamo_kv_events::event::KvCacheStoredBlockData {
            block_hash: dynamo_kv_hashing::ExternalSequenceBlockHash(hash),
            tokens_hash: dynamo_kv_hashing::LocalBlockHash(hash * 10),
            mm_extra_info: None,
        }],
    };
    for _ in 0..count {
        dedup.track_store_in_domain(
            0,
            tier,
            dynamo_kv_events::residency::ResidencyDomain::Worker,
            EventDedupPolicy::RefCounted,
            &store,
        );
    }
}

fn remove_refcount(dedup: &mut EventDedupFilter, tier: StorageTier, hash: u64) -> bool {
    dedup
        .filter_remove_in_domain(
            0,
            tier,
            dynamo_kv_events::residency::ResidencyDomain::Worker,
            EventDedupPolicy::RefCounted,
            dynamo_kv_events::event::KvCacheRemoveData {
                block_hashes: vec![dynamo_kv_hashing::ExternalSequenceBlockHash(hash)],
            },
        )
        .is_some()
}

async fn register_refcounted_translated(registry: &WorkerRegistry, worker_id: u64, endpoint: &str) {
    registry
        .register(
            worker_id,
            endpoint.into(),
            0,
            "model".into(),
            "default".into(),
            4,
            None,
            true,
            true,
            false,
        )
        .await
        .unwrap();
}

#[derive(Clone, Copy)]
enum UpgradeDirection {
    NewFromNew,
    NewFromOlder,
    OlderFromNew,
}

#[derive(serde::Deserialize)]
struct LegacyNormalizerWire {
    version: u32,
    #[serde(with = "serde_bytes")]
    state: Vec<u8>,
}

#[derive(serde::Deserialize)]
struct LegacyListenerWire {
    worker_id: WorkerId,
    dp_rank: u32,
    endpoint: String,
    block_size: u32,
    engine_owned_mm_identity: bool,
    #[serde(default)]
    mm_request_cache_scope: bool,
    idempotent_stores: bool,
    watermark: u64,
    normalizer: LegacyNormalizerWire,
    dedup: Vec<u8>,
}

#[derive(serde::Deserialize)]
struct LegacyDumpEntry {
    block_size: u32,
    events: Vec<dynamo_kv_events::event::RouterEvent>,
    #[serde(default)]
    normalization_state: Vec<LegacyListenerWire>,
}

#[rstest::rstest]
#[case::new_reader_new_server(UpgradeDirection::NewFromNew)]
#[case::new_reader_older_server(UpgradeDirection::NewFromOlder)]
#[case::older_reader_new_server(UpgradeDirection::OlderFromNew)]
#[tokio::test]
async fn rolling_upgrade_http_dump_recovers_stored_events_and_state(
    #[case] pair: UpgradeDirection,
) {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let context = zmq::Context::new();
        let publisher = context.socket(zmq::PUB).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        let cancel = CancellationToken::new();
        let state = Arc::new(AppState::new_with_cancel_token(1, cancel.clone()).unwrap());
        register_refcounted_translated(&state.registry, 1, &endpoint).await;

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
        {
            let record = state.registry.record_for_test(1, 0).unwrap();
            let mut ingest = record.ingest.lock().await;
            track_refcount(&mut ingest.dedup, StorageTier::Device, 9001, 2);
            track_refcount(&mut ingest.dedup, StorageTier::HostPinned, 9002, 1);
        }

        let base64_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hits_for_mw = base64_hits.clone();
        let router = create_router(state).layer(axum::middleware::from_fn(
            move |req: axum::extract::Request, next: axum::middleware::Next| {
                if req.uri().path() == "/dump"
                    && req.uri().query() == Some("snapshot_encoding=base64")
                {
                    hits_for_mw.fetch_add(1, Ordering::Relaxed);
                }
                next.run(req)
            },
        ));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let donor_url = format!("http://{}", listener.local_addr().unwrap());
        let server_cancel = cancel.clone();
        let donor_server = tokio::spawn(async move {
            axum::serve(listener, router)
                .with_graceful_shutdown(server_cancel.cancelled_owned())
                .await
                .unwrap();
        });

        let client = reqwest::Client::new();

        // Plain `GET /dump` and `?snapshot_encoding=bytes` emit legacy `[u8]` integer arrays;
        // `?snapshot_encoding=base64` emits compact base64 strings; unknown values return 400.
        let plain_dump: serde_json::Value = client
            .get(format!("{donor_url}/dump"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let plain_snap = &plain_dump["model:default"]["normalization_state"][0];
        assert_eq!(plain_snap["normalizer"]["version"], 2);
        assert!(plain_snap["normalizer"]["state"].is_array());
        assert!(plain_snap["dedup"].is_array());

        let bytes_dump: serde_json::Value = client
            .get(format!("{donor_url}/dump?snapshot_encoding=bytes"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let bytes_snap = &bytes_dump["model:default"]["normalization_state"][0];
        assert_eq!(bytes_snap["normalizer"]["version"], 2);
        assert!(bytes_snap["normalizer"]["state"].is_array());
        assert!(bytes_snap["dedup"].is_array());

        let base64_dump: serde_json::Value = client
            .get(format!("{donor_url}/dump?snapshot_encoding=base64"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let base64_snap = &base64_dump["model:default"]["normalization_state"][0];
        assert_eq!(base64_snap["normalizer"]["version"], 2);
        assert!(base64_snap["normalizer"]["state"].is_string());
        assert!(base64_snap["dedup"].is_string());

        for bad in ["invalid", "", "hex"] {
            let resp = client
                .get(format!("{donor_url}/dump?snapshot_encoding={bad}"))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), reqwest::StatusCode::BAD_REQUEST);
        }

        let recovered = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        let mut legacy_server = None;

        match pair {
            UpgradeDirection::NewFromNew => {
                let hits_before = base64_hits.load(Ordering::Acquire);
                crate::services::indexer::recovery::try_recover_from_peer(
                    &client,
                    &donor_url,
                    recovered.index(),
                    Some(&recovered),
                )
                .await
                .unwrap();
                assert_eq!(
                    base64_hits.load(Ordering::Acquire),
                    hits_before + 1,
                    "new recovery client must request ?snapshot_encoding=base64 from new server"
                );
                register_refcounted_translated(&recovered, 1, &endpoint).await;
            }
            UpgradeDirection::NewFromOlder => {
                // Simulate an older server that has no Query extractor: it ignores
                // `?snapshot_encoding=base64` and always serves legacy `[u8]` JSON arrays.
                let seen_base64_query = Arc::new(std::sync::atomic::AtomicBool::new(false));
                let seen_flag = seen_base64_query.clone();
                let legacy_body = plain_dump.clone();
                let app = axum::Router::new().route(
                    "/dump",
                    axum::routing::get(move |req: axum::extract::Request| {
                        if req.uri().query() == Some("snapshot_encoding=base64") {
                            seen_flag.store(true, Ordering::Release);
                        }
                        let body = legacy_body.clone();
                        async move { axum::Json(body) }
                    }),
                );
                let legacy_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let legacy_url = format!("http://{}", legacy_listener.local_addr().unwrap());
                let legacy_cancel = cancel.clone();
                legacy_server = Some(tokio::spawn(async move {
                    axum::serve(legacy_listener, app)
                        .with_graceful_shutdown(legacy_cancel.cancelled_owned())
                        .await
                        .unwrap();
                }));

                crate::services::indexer::recovery::try_recover_from_peer(
                    &client,
                    &legacy_url,
                    recovered.index(),
                    Some(&recovered),
                )
                .await
                .unwrap();
                assert!(
                    seen_base64_query.load(Ordering::Acquire),
                    "new recovery client must request ?snapshot_encoding=base64"
                );
                register_refcounted_translated(&recovered, 1, &endpoint).await;
            }
            UpgradeDirection::OlderFromNew => {
                // Simulate an older `#17082` reader issuing plain `GET /dump` and parsing
                // exclusively through `serde_bytes` + `Vec<u8>` (no base64 support).
                let raw_body = client
                    .get(format!("{donor_url}/dump"))
                    .send()
                    .await
                    .unwrap()
                    .bytes()
                    .await
                    .unwrap();
                let legacy_dump: std::collections::HashMap<String, LegacyDumpEntry> =
                    serde_json::from_slice(&raw_body)
                        .expect("older reader must parse plain GET /dump from new server");
                let entry = legacy_dump
                    .get("model:default")
                    .expect("partition present in dump");
                assert_eq!(entry.block_size, 4);
                assert!(
                    !entry.events.is_empty(),
                    "older reader must receive stored KV events"
                );
                assert_eq!(entry.normalization_state.len(), 1);
                let snap = &entry.normalization_state[0];
                assert_eq!((snap.worker_id, snap.dp_rank), (1, 0));
                assert_eq!(snap.normalizer.version, 2);
                assert_eq!(snap.endpoint, endpoint);
                assert!(snap.engine_owned_mm_identity && snap.mm_request_cache_scope);
                assert!(!snap.idempotent_stores);

                // Restore directly via MessagePack bytes (matching `#17082`'s decode path)
                // and associate the snapshot with the receiving listener by wire identity.
                let norm_snapshot: dynamo_kv_events::zmq_wire::ZmqNormalizerSnapshot =
                    serde_json::from_value(json!({
                        "version": snap.normalizer.version,
                        "state": snap.normalizer.state,
                    }))
                    .unwrap();
                let restored_normalizer = ZmqEventNormalizer::restore_snapshot(
                    &norm_snapshot,
                    snap.block_size,
                    snap.engine_owned_mm_identity,
                    snap.mm_request_cache_scope,
                )
                .expect("older reader must restore normalizer from plain GET /dump");
                let restored_dedup: EventDedupFilter = rmp_serde::from_slice(&snap.dedup)
                    .expect("older reader must restore dedup from plain GET /dump");

                recovered
                    .register(
                        snap.worker_id,
                        snap.endpoint.clone(),
                        snap.dp_rank,
                        "model".into(),
                        "default".into(),
                        snap.block_size,
                        None,
                        snap.engine_owned_mm_identity,
                        snap.mm_request_cache_scope,
                        snap.idempotent_stores,
                    )
                    .await
                    .unwrap();
                let key = RoutingPartitionId::new("model", "default");
                let indexer = recovered.get_or_create_indexer(key, entry.block_size);
                for event in &entry.events {
                    indexer.apply_event_routed(event.clone()).await.unwrap();
                }
                let record = recovered
                    .record_for_test(snap.worker_id, snap.dp_rank)
                    .unwrap();
                *record.ingest.lock().await = ListenerIngestState {
                    normalizer: restored_normalizer,
                    dedup: restored_dedup,
                };
                record.watermark.store(snap.watermark, Ordering::Release);
            }
        }

        let mut live = registered_listener(&recovered, &endpoint);
        assert_eq!(live.watermark.load(Ordering::Acquire), 2);
        assert_eq!(
            score(&live.indexer, &[1; 4]).await,
            Some(1),
            "recovered indexer must contain the stored KV event"
        );
        {
            let record = recovered.record_for_test(1, 0).unwrap();
            let mut ingest = record.ingest.lock().await;
            assert!(!remove_refcount(
                &mut ingest.dedup,
                StorageTier::Device,
                9001
            ));
            assert!(remove_refcount(
                &mut ingest.dedup,
                StorageTier::Device,
                9001
            ));
            assert!(remove_refcount(
                &mut ingest.dedup,
                StorageTier::HostPinned,
                9002
            ));
        }

        // Live duplicate alias + continuation store, then incremental & multi-tier evictions.
        live.apply_live_batch(
            3,
            &wire(json!({
                "type": "BlockStored", "block_hashes": [300], "token_ids": [1, 1, 1, 1],
                "block_size": 4, "medium": "GPU", "cache_salt": "tenant"
            })),
        )
        .await
        .unwrap();
        live.apply_live_batch(
            4,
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

        live.apply_live_batch(5, &wire(json!(["BlockRemoved", [100], "GPU"])))
            .await
            .unwrap();
        assert_eq!(score(&live.indexer, &[1; 4]).await, Some(1));
        live.apply_live_batch(6, &wire(json!(["BlockRemoved", [201, 200], "GPU"])))
            .await
            .unwrap();
        assert_eq!(
            score(&live.indexer, &[1, 1, 1, 1, 2, 2, 2, 2]).await,
            Some(1)
        );
        live.apply_live_batch(7, &wire(json!(["BlockRemoved", [300], "GPU"])))
            .await
            .unwrap();
        assert_eq!(score(&live.indexer, &[1; 4]).await, None);
        assert!(
            live.indexer
                .dump_events()
                .await
                .unwrap()
                .iter()
                .any(|e| e.storage_tier == StorageTier::HostPinned)
        );
        live.apply_live_batch(8, &wire(json!(["BlockRemoved", [100], "CPU"])))
            .await
            .unwrap();
        assert!(
            live.indexer
                .dump_events()
                .await
                .unwrap()
                .iter()
                .all(|e| e.storage_tier != StorageTier::HostPinned)
        );

        cancel.cancel();
        donor_server.await.unwrap();
        if let Some(server) = legacy_server {
            server.await.unwrap();
        }
    })
    .await
    .expect("rolling-upgrade HTTP recovery and live lifecycle complete");
}

fn corrupt_valid_dump_utf8(valid_dump: &serde_json::Value) -> Vec<u8> {
    const SENTINEL: &[u8] = b"NON_UTF8_SENTINEL";
    let mut dump = valid_dump.clone();
    dump["model:default"]["normalization_state"][0]["normalizer"]["state"] =
        json!(std::str::from_utf8(SENTINEL).unwrap());
    let mut bytes = serde_json::to_vec(&dump).unwrap();
    let pos = bytes
        .windows(SENTINEL.len())
        .position(|window| window == SENTINEL)
        .expect("sentinel present in serialized donor dump");
    bytes[pos] = 0xff;
    bytes[pos + 1] = 0xfe;
    bytes
}

#[tokio::test]
async fn peer_recovery_rejects_malformed_and_incompatible_dumps_without_modifying_live_state() {
    tokio::time::timeout(std::time::Duration::from_secs(15), async {
        let context = zmq::Context::new();
        let publisher = context.socket(zmq::PUB).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        let cancel = CancellationToken::new();

        let donor = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        register_worker(&donor, 2, &endpoint, true).await;
        registered_worker_listener(&donor, 2, &endpoint)
            .apply_live_batch(
                5,
                &wire(json!({
                    "type": "BlockStored", "block_hashes": [900], "token_ids": [9, 9, 9, 9],
                    "block_size": 4, "cache_salt": "tenant"
                })),
            )
            .await
            .unwrap();
        let valid_dump = donor
            .dump_with_normalization_encoding(
                dynamo_kv_events::zmq_wire::SnapshotByteEncoding::Base64,
            )
            .await
            .unwrap();
        let valid_norm_bytes = decode_compact_bytes_json(
            &valid_dump["model:default"]["normalization_state"][0]["normalizer"]["state"],
        );
        let valid_dedup_bytes = decode_compact_bytes_json(
            &valid_dump["model:default"]["normalization_state"][0]["dedup"],
        );

        let active_body = Arc::new(parking_lot::Mutex::new(
            serde_json::to_vec(&valid_dump).unwrap(),
        ));
        let route_body = active_body.clone();
        let app = axum::Router::new().route(
            "/dump",
            axum::routing::get(move || {
                let bytes = route_body.lock().clone();
                async move {
                    (
                        [(axum::http::header::CONTENT_TYPE, "application/json")],
                        bytes,
                    )
                }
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
        let client = reqwest::Client::new();

        // Positive control: the unmodified template dump recovers cleanly through this route.
        let control = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        crate::services::indexer::recovery::try_recover_from_peer(
            &client,
            &url,
            control.index(),
            Some(&control),
        )
        .await
        .expect("unmodified donor dump must succeed as positive control");
        register_worker(&control, 2, &endpoint, true).await;
        let control_live = registered_worker_listener(&control, 2, &endpoint);
        assert_eq!(
            worker_score(&control_live.indexer, 2, &[9; 4]).await,
            Some(1)
        );

        // Target registry with existing live worker 1 state (aliases, dedup refcount=2, watermark=7).
        let target = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        register_refcounted_translated(&target, 1, &endpoint).await;
        let mut live = registered_listener(&target, &endpoint);
        for (seq, native) in [(0, 100), (1, 200)] {
            live.apply_live_batch(
                seq,
                &wire(json!({
                    "type": "BlockStored", "block_hashes": [native], "token_ids": [1, 1, 1, 1],
                    "block_size": 4, "cache_salt": "tenant"
                })),
            )
            .await
            .unwrap();
        }
        {
            let record = target.record_for_test(1, 0).unwrap();
            record.watermark.store(7, Ordering::Release);
            track_refcount(
                &mut record.ingest.lock().await.dedup,
                StorageTier::Device,
                7777,
                2,
            );
        }

        let mutate = |f: &dyn Fn(&mut serde_json::Value)| -> Vec<u8> {
            let mut dump = valid_dump.clone();
            f(&mut dump["model:default"]["normalization_state"][0]);
            serde_json::to_vec(&dump).unwrap()
        };
        let bad_norm = |bs: u32, eo: bool, scope: bool| -> serde_json::Value {
            serde_json::to_value(
                ZmqEventNormalizer::new(bs)
                    .with_engine_owned_mm_identity(eo)
                    .with_mm_request_cache_scope(scope)
                    .snapshot()
                    .unwrap(),
            )
            .unwrap()
        };

        let trunc_norm =
            encode_compact_bytes_json(&valid_norm_bytes[..valid_norm_bytes.len().min(8)]);
        let trunc_dedup =
            encode_compact_bytes_json(&valid_dedup_bytes[..valid_dedup_bytes.len().min(2)]);
        let corrupt_mp = encode_compact_bytes_json(&[0xc1, 0xff, 0x00, 0x42]);

        let mut multi_fail = valid_dump.clone();
        let mut second = multi_fail["model:default"]["normalization_state"][0].clone();
        second["worker_id"] = json!(3);
        second["dedup"] = corrupt_mp.clone();
        multi_fail["model:default"]["normalization_state"]
            .as_array_mut()
            .unwrap()
            .push(second);

        let mut bad_key = valid_dump.clone();
        let entry = bad_key["model:default"].clone();
        bad_key
            .as_object_mut()
            .unwrap()
            .insert("no-colon".into(), entry);

        let cases: Vec<(&str, Vec<u8>, &str)> = vec![
            (
                "version_1",
                mutate(&|s| s["normalizer"]["version"] = json!(1)),
                "unsupported normalizer snapshot version",
            ),
            (
                "norm_invalid_b64",
                mutate(&|s| s["normalizer"]["state"] = json!("not!valid@base64")),
                "invalid base64 byte payload",
            ),
            (
                "dedup_bad_pad",
                mutate(&|s| s["dedup"] = json!("AQ=")),
                "invalid base64 byte payload",
            ),
            (
                "norm_arr_over_255",
                mutate(&|s| s["normalizer"]["state"] = json!([129, 256, 0])),
                "expected u8",
            ),
            (
                "dedup_arr_negative",
                mutate(&|s| s["dedup"] = json!([129, -5])),
                "expected u8",
            ),
            (
                "norm_wrong_type",
                mutate(&|s| s["normalizer"]["state"] = json!({})),
                "expected a standard base64 string or a byte array",
            ),
            (
                "norm_truncated_mp",
                mutate(&|s| s["normalizer"]["state"] = trunc_norm.clone()),
                "unexpected end of file",
            ),
            (
                "norm_corrupt_mp",
                mutate(&|s| s["normalizer"]["state"] = corrupt_mp.clone()),
                "wrong msgpack marker Reserved",
            ),
            (
                "dedup_truncated_mp",
                mutate(&|s| s["dedup"] = trunc_dedup.clone()),
                "invalid peer listener dedup state",
            ),
            (
                "outer_block_size",
                mutate(&|s| s["block_size"] = json!(8)),
                "listener snapshot block size does not match its partition",
            ),
            (
                "inner_source_mode",
                mutate(&|s| s["normalizer"] = bad_norm(4, true, false)),
                "normalizer snapshot does not match the registered source",
            ),
            (
                "multi_second_corrupt",
                serde_json::to_vec(&multi_fail).unwrap(),
                "invalid peer listener dedup state",
            ),
            (
                "invalid_partition_key",
                serde_json::to_vec(&bad_key).unwrap(),
                "invalid dump key format",
            ),
            (
                "non_utf8_body",
                corrupt_valid_dump_utf8(&valid_dump),
                "invalid unicode code point",
            ),
        ];

        for (name, body, expected_err) in cases {
            *active_body.lock() = body;
            let err = crate::services::indexer::recovery::try_recover_from_peer(
                &client,
                &url,
                target.index(),
                Some(&target),
            )
            .await
            .unwrap_err();
            assert!(
                format!("{err:#}").contains(expected_err),
                "case `{name}` error `{err:#}` did not contain `{expected_err}`"
            );
            assert!(
                target.recovered.lock().is_empty(),
                "`{name}` leaked recovered"
            );
            assert!(
                target.legacy_recovered.lock().is_empty(),
                "`{name}` leaked legacy"
            );
            assert_eq!(live.watermark.load(Ordering::Acquire), 7);
            assert_eq!(worker_score(&live.indexer, 2, &[9; 4]).await, None);
            assert_eq!(score(&live.indexer, &[1; 4]).await, Some(1));
        }

        // Live worker 1 aliases, namespace, and dedup refcount=2 remain intact after all failures.
        live.apply_live_batch(
            8,
            &wire(json!({
                "type": "BlockStored", "block_hashes": [101], "parent_block_hash": 100,
                "token_ids": [2, 2, 2, 2], "block_size": 4
            })),
        )
        .await
        .unwrap();
        assert_eq!(
            score(&live.indexer, &[1, 1, 1, 1, 2, 2, 2, 2]).await,
            Some(2)
        );
        live.apply_live_batch(9, &wire(json!(["BlockRemoved", [100], "GPU"])))
            .await
            .unwrap();
        assert_eq!(score(&live.indexer, &[1; 4]).await, Some(1));
        {
            let record = target.record_for_test(1, 0).unwrap();
            let mut ingest = record.ingest.lock().await;
            assert!(!remove_refcount(
                &mut ingest.dedup,
                StorageTier::Device,
                7777
            ));
            assert!(remove_refcount(
                &mut ingest.dedup,
                StorageTier::Device,
                7777
            ));
        }

        cancel.cancel();
        server.await.unwrap();
    })
    .await
    .expect("atomicity verification completes");
}
