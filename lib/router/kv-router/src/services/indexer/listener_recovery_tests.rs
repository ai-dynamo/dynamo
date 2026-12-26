// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::services::indexer::recovery::{apply_dump_json, try_recover_from_peer};
use crate::services::indexer::registry::{TestSource, WorkerRegistry, poll_once};
use crate::services::indexer::server::{AppState, create_router};
use dynamo_kv_events::event::{KvCacheEventData, RouterEvent};
use dynamo_kv_events::residency::StorageTier;
use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
use dynamo_router_protocol::identity::RoutingPartitionId;
use serde_json::json;

#[path = "listener_replacement_tests.rs"]
mod replacement;

/// A bound PUB socket for listeners to dial, its endpoint, and a fresh cancel token.
fn setup() -> (zmq::Socket, String, CancellationToken) {
    let publisher = zmq::Context::new().socket(zmq::PUB).unwrap();
    publisher.bind("tcp://127.0.0.1:*").unwrap();
    let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
    (publisher, endpoint, CancellationToken::new())
}

async fn register(registry: &WorkerRegistry, endpoint: &str, source: TestSource) {
    registry
        .register_test_source(endpoint, source)
        .await
        .unwrap();
}

fn registered_listener(
    registry: &WorkerRegistry,
    endpoint: &str,
    worker_id: u64,
    dp_rank: u32,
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

/// A store of `blocks` over `tokens`, chained under `parent`. Only roots carry the tenant salt.
fn stored_on(
    blocks: &[u64],
    parent: Option<u64>,
    tokens: &[u32],
    medium: Option<&str>,
) -> serde_json::Value {
    let mut event = json!({
        "type": "BlockStored", "block_hashes": blocks, "token_ids": tokens,
        "block_size": tokens.len() / blocks.len()
    });
    match parent {
        Some(parent) => event["parent_block_hash"] = parent.into(),
        None => event["cache_salt"] = "tenant".into(),
    }
    if let Some(medium) = medium {
        event["medium"] = medium.into();
    }
    event
}

/// A root store of `block` over tokens `[1; 4]`.
fn stored(block: u64) -> serde_json::Value {
    stored_on(&[block], None, &[1; 4], None)
}

fn wire(event: serde_json::Value) -> Vec<u8> {
    wire_rank(event, 0)
}

fn wire_rank(event: serde_json::Value, dp_rank: u32) -> Vec<u8> {
    rmp_serde::to_vec_named(&(0.0_f64, vec![event], Some(dp_rank as i32))).unwrap()
}

async fn score(indexer: &Indexer, worker_id: u64, dp_rank: u32, tokens: &[u32]) -> Option<u32> {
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
        .get(&WorkerWithDpRank::new(worker_id, dp_rank))
        .copied()
}

/// The events of `dump`'s `model:default` partition.
fn dump_events(dump: &serde_json::Value) -> Vec<RouterEvent> {
    serde_json::from_value(dump["model:default"]["events"].clone()).unwrap()
}

fn stores_blocks(event: &RouterEvent) -> bool {
    matches!(&event.event.data, KvCacheEventData::Stored(data) if !data.blocks.is_empty())
}

/// Recovers a fresh state from `donor`'s `/dump` body.
async fn recover(
    donor: Arc<AppState>,
    threads: usize,
    cancel: &CancellationToken,
) -> Arc<AppState> {
    let recipient = Arc::new(AppState::new_with_cancel_token(threads, cancel.clone()).unwrap());
    let dump = donor.registry.dump_with_normalization().await.unwrap();
    apply_dump_json(dump, &recipient.registry).await.unwrap();
    recipient
}

/// Exercise the HTTP endpoints with the registered listener's actual ingest
/// state. Feed it a wire batch directly so the test needs no ZMQ join delay.
#[rstest::rstest]
#[case::universal_source(false, 8)]
#[case::native_rows_restored_after_switch(true, 4)]
#[tokio::test]
async fn universal_image_query_by_hash(#[case] restore_native: bool, #[case] matched: u32) {
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use dynamo_kv_hashing::RequestMmObjectInfo;
    use tower::ServiceExt;

    let (_publisher, endpoint, cancel) = setup();
    let state = Arc::new(AppState::new_with_cancel_token(1, cancel.clone()).unwrap());
    let post = |uri: &str, body: serde_json::Value| {
        Request::post(uri)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    };
    let registration = json!({
        "instance_id": 7, "model_name": "model", "endpoint": endpoint,
        "block_size": 4, "universal_image_token_id": 999,
    });
    let mut initial = registration.clone();
    if restore_native {
        initial
            .as_object_mut()
            .unwrap()
            .remove("universal_image_token_id");
    }
    let response = create_router(state.clone())
        .oneshot(post("/register", initial))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::CREATED);

    let tokens = vec![1, 2, 3, 4, 5, 999, 999, 8];
    let mut event = stored_on(&[100, 101], None, &tokens, None);
    event["extra_keys"] = json!([null, [["a".repeat(64), 1]]]);
    let mut live = registered_listener(&state.registry, &endpoint, 7, 0);
    live.apply_live_batch(0, &wire(event)).await.unwrap();
    live.indexer.flush_residency_events().await.unwrap();

    let state = if restore_native {
        // A native dump has no listener checkpoint. The text prefix survives
        // the switch, but its placeholder-only image hash cannot match.
        let restored = recover(state, 1, &cancel).await;
        let response = create_router(restored.clone())
            .oneshot(post("/register", registration))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CREATED);
        let native = registered_listener(&restored.registry, &endpoint, 7, 0);
        assert_eq!(score(&native.indexer, 7, 0, &tokens).await, Some(2));
        restored
    } else {
        state
    };
    let hashes: Vec<_> = dynamo_kv_hashing::Request::builder()
        .tokens(tokens)
        .salt("tenant".to_string())
        .mm_info(vec![RequestMmObjectInfo {
            mm_hash: 0xaaaa_aaaa_aaaa_aaaa,
            offset: 5,
            length: 2,
        }])
        .build()
        .unwrap()
        .into_blocks(4)
        .unwrap()
        .into_iter()
        .map(|b| b.block_hash.cast_signed())
        .collect();
    let response = create_router(state)
        .oneshot(post(
            "/query_by_hash",
            json!({"model_name": "model", "block_hashes": hashes}),
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let result: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(result["scores"]["7"]["0"], matched);
    cancel.cancel();
}

#[tokio::test]
async fn translated_checkpoint_requires_the_same_image_placeholder() {
    let (_publisher, endpoint, cancel) = setup();
    let donor = Arc::new(AppState::new_with_cancel_token(1, cancel.clone()).unwrap());
    // A source in a translated partition needs a listener checkpoint even
    // when it publishes native IDs.
    register(&donor.registry, &endpoint, TestSource::new(1, true)).await;
    let source = TestSource {
        universal_image_token_id: Some(999),
        ..TestSource::new(7, false)
    };
    register(&donor.registry, &endpoint, source).await;
    registered_listener(&donor.registry, &endpoint, 7, 0)
        .apply_live_batch(0, &wire(stored(100)))
        .await
        .unwrap();
    for id in [Some(999), Some(998), None] {
        let recipient = recover(donor.clone(), 1, &cancel).await;
        let updated = TestSource {
            universal_image_token_id: id,
            ..source
        };
        register(&recipient.registry, &endpoint, updated).await;
        let live = registered_listener(&recipient.registry, &endpoint, 7, 0);
        assert_eq!(
            score(&live.indexer, 7, 0, &[1; 4]).await,
            (id == Some(999)).then_some(1),
            "registered with {id:?}"
        );
    }
    cancel.cancel();
}

#[tokio::test]
async fn snapshot_releases_each_partition_before_waiting_for_another() {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let (_publisher, endpoint, cancel) = setup();
        let registry = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        register(&registry, &endpoint, TestSource::new(1, true)).await;
        let unrelated = TestSource {
            model: "unrelated",
            ..TestSource::new(2, true)
        };
        register(&registry, &endpoint, unrelated).await;
        let mut live = registered_listener(&registry, &endpoint, 1, 0);
        live.apply_live_batch(0, &wire(stored(100))).await.unwrap();
        let a = registry.workers.get(&1).unwrap().listeners[&0].clone();
        let b = registry.workers.get(&2).unwrap().listeners[&0].clone();
        let blocked = b.ingest.lock().await;
        let snapshot = registry.dump_with_normalization();
        tokio::pin!(snapshot);
        assert!(poll_once(snapshot.as_mut()).is_pending());
        let next = wire(stored_on(&[101], Some(100), &[2; 4], None));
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
        let blocks: usize = dump_events(&dump)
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
        let (_publisher, endpoint, cancel) = setup();
        let registry = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        register(&registry, &endpoint, TestSource::new(1, true)).await;
        registered_listener(&registry, &endpoint, 1, 0)
            .apply_live_batch(0, &wire(stored(100)))
            .await
            .unwrap();
        let record = registry.workers.get(&1).unwrap().listeners[&0].clone();
        let ingest = record.ingest.lock().await;
        let snapshot = registry.dump_with_normalization();
        tokio::pin!(snapshot);
        assert!(poll_once(snapshot.as_mut()).is_pending());
        let deregister = async {
            match removal {
                "worker" => registry.deregister(1, "model", "default").await,
                "all_groups" => registry.deregister_all_routing_groups(1, "model").await,
                "last_rank" => registry.deregister_dp_rank(1, 0, "model", "default").await,
                _ => unreachable!(),
            }
        };
        tokio::pin!(deregister);
        assert!(poll_once(deregister.as_mut()).is_pending());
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
        assert!(dump_events(&dump).iter().any(stores_blocks));
        cancel.cancel();
    })
    .await
    .expect("snapshot and source removal complete");
}

/// `detach` drops the removal caller while cleanup still waits for queue capacity.
#[rstest::rstest]
#[case::worker_same_rank("worker", 0, false)]
#[case::worker_other_rank("worker", 1, false)]
#[case::rank("rank", 0, false)]
#[case::all_groups("all_groups", 0, false)]
#[case::detached_worker("worker", 0, true)]
#[case::detached_rank("rank", 0, true)]
#[tokio::test]
async fn replacement_waits_for_queued_removal(
    #[case] removal: &str,
    #[case] replacement_rank: u32,
    #[case] detach: bool,
) {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let (_publisher, endpoint, cancel) = setup();
        let registry = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        register(&registry, &endpoint, TestSource::new(1, true)).await;
        let mut previous = registered_listener(&registry, &endpoint, 1, 0);
        previous
            .apply_live_batch(0, &wire(stored(100)))
            .await
            .unwrap();
        assert_eq!(score(&previous.indexer, 1, 0, &[1; 4]).await, Some(1));
        let Indexer::Single { primary, .. } = &previous.indexer else {
            unreachable!();
        };
        let permits = primary.saturate_mutation_queue_for_test().await;
        let mut deregister = Some(Box::pin(async {
            match removal {
                "worker" => registry.deregister(1, "model", "default").await,
                "rank" => registry.deregister_dp_rank(1, 0, "model", "default").await,
                "all_groups" => registry.deregister_all_routing_groups(1, "model").await,
                _ => unreachable!(),
            }
        }));
        assert!(poll_once(deregister.as_mut().unwrap().as_mut()).is_pending());
        assert!(!registry.has_listener(1, 0));
        if detach {
            drop(deregister.take());
        }
        let source = TestSource {
            dp_rank: replacement_rank,
            ..TestSource::new(1, true)
        };
        let replacement = register(&registry, &endpoint, source);
        tokio::pin!(replacement);
        assert!(poll_once(replacement.as_mut()).is_pending());
        assert!(!registry.has_worker(1));
        // Another worker can register despite this worker's full mutation queue.
        register(&registry, &endpoint, TestSource::new(2, false)).await;
        drop(permits);
        if let Some(deregister) = deregister {
            deregister.await.unwrap();
        }
        replacement.await;
        let mut live = registered_listener(&registry, &endpoint, 1, replacement_rank);
        assert_eq!(score(&live.indexer, 1, 0, &[1; 4]).await, None);
        live.apply_live_batch(
            0,
            &wire_rank(stored_on(&[200], None, &[2; 4], None), replacement_rank),
        )
        .await
        .unwrap();
        assert_eq!(
            score(&live.indexer, 1, replacement_rank, &[2; 4]).await,
            Some(1)
        );
        let dump = registry.dump_with_normalization().await.unwrap();
        let ranks: Vec<_> = dump["model:default"]["normalization_state"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|snapshot| snapshot["worker_id"] == 1)
            .map(|snapshot| snapshot["dp_rank"].as_u64().unwrap())
            .collect();
        assert_eq!(ranks, [u64::from(replacement_rank)]);
        assert!(dump_events(&dump).iter().any(|event| {
            event.worker_id == 1 && event.event.dp_rank == replacement_rank && stores_blocks(event)
        }));
        cancel.cancel();
    })
    .await
    .expect("replacement starts after cleanup without blocking unrelated registration");
}

#[rstest::rstest]
#[case::active(false)]
#[case::cancelled(true)]
#[tokio::test]
async fn peer_recovery_rejects_inflight_source_removal(#[case] cancel_removal: bool) {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let (_publisher, endpoint, cancel) = setup();
        let registry = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        register(&registry, &endpoint, TestSource::new(1, true)).await;
        let mut previous = registered_listener(&registry, &endpoint, 1, 0);
        previous
            .apply_live_batch(0, &wire(stored(100)))
            .await
            .unwrap();
        let dump = registry.dump_with_normalization().await.unwrap();
        registry.signal_ready();
        let Indexer::Single { primary, .. } = &previous.indexer else {
            unreachable!();
        };
        let permits = primary.saturate_mutation_queue_for_test().await;
        let mut removal = Some(Box::pin(registry.deregister(1, "model", "default")));
        assert!(poll_once(removal.as_mut().unwrap().as_mut()).is_pending());
        assert!(!registry.has_worker(1));
        if cancel_removal {
            drop(removal.take());
        }
        let error = apply_dump_json(dump.clone(), &registry).await.unwrap_err();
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
        apply_dump_json(dump, &registry).await.unwrap();
        register(&registry, &endpoint, TestSource::new(1, true)).await;
        let live = registered_listener(&registry, &endpoint, 1, 0);
        assert_eq!(score(&live.indexer, 1, 0, &[1; 4]).await, Some(1));
        cancel.cancel();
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
        let (_publisher, endpoint, cancel) = setup();
        let donor = Arc::new(AppState::new_with_cancel_token(1, cancel.clone()).unwrap());
        for (source_worker, source_rank) in [(1, 0), (worker_id, dp_rank)] {
            let source = TestSource {
                dp_rank: source_rank,
                ..TestSource::new(source_worker, true)
            };
            register(&donor.registry, &endpoint, source).await;
            registered_listener(&donor.registry, &endpoint, source_worker, source_rank)
                .apply_live_batch(0, &wire_rank(stored(100), source_rank))
                .await
                .unwrap();
        }
        let state = recover(donor, 1, &cancel).await;
        let recovered = &state.registry;
        if removal == "unregistered_worker" {
            recovered
                .remove_worker_blocks(1, &RoutingPartitionId::new("model", "default"))
                .await;
        } else {
            register(recovered, &endpoint, TestSource::new(1, true)).await;
            if removal == "rank" {
                let rank = TestSource {
                    dp_rank: 2,
                    ..TestSource::new(1, true)
                };
                register(recovered, &endpoint, rank).await;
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
        let source = TestSource {
            dp_rank,
            ..TestSource::new(worker_id, true)
        };
        register(recovered, &endpoint, source).await;
        let mut live = registered_listener(recovered, &endpoint, worker_id, dp_rank);
        assert_eq!(
            score(&live.indexer, worker_id, dp_rank, &[1; 4]).await,
            preserved.then_some(1)
        );
        live.apply_live_batch(
            1,
            &wire_rank(stored_on(&[101], Some(100), &[2; 4], None), dp_rank),
        )
        .await
        .unwrap();
        assert_eq!(
            score(&live.indexer, worker_id, dp_rank, &[1, 1, 1, 1, 2, 2, 2, 2]).await,
            preserved.then_some(2)
        );
        if !preserved {
            live.apply_live_batch(2, &wire_rank(stored(200), dp_rank))
                .await
                .unwrap();
            assert_eq!(
                score(&live.indexer, worker_id, dp_rank, &[1; 4]).await,
                Some(1)
            );
        }
        cancel.cancel();
    })
    .await
    .expect("removal keeps the recovered index and normalizer together");
}

/// recovery.rs covers the block-size preflight; this checks a live listener survives it.
#[tokio::test]
async fn peer_block_size_mismatch_preserves_local_listener() {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let (_publisher, endpoint, cancel) = setup();
        let donor = Arc::new(AppState::new_with_cancel_token(1, cancel.clone()).unwrap());
        register(&donor.registry, &endpoint, TestSource::new(1, true)).await;
        registered_listener(&donor.registry, &endpoint, 1, 0)
            .apply_live_batch(0, &wire(stored(100)))
            .await
            .unwrap();
        let local = Arc::new(AppState::new_with_cancel_token(1, cancel.clone()).unwrap());
        let wide = TestSource {
            block_size: 8,
            ..TestSource::new(2, true)
        };
        register(&local.registry, &endpoint, wide).await;
        let mut live = registered_listener(&local.registry, &endpoint, 2, 0);
        live.apply_live_batch(7, &wire(stored_on(&[200], None, &[2; 8], None)))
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
        let scores = |indexer: &Indexer| {
            let (indexer, hashes) = (indexer.clone(), hashes.clone());
            async move {
                indexer.dump_events().await.unwrap();
                indexer.find_matches(hashes).await.unwrap().scores
            }
        };
        assert_eq!(
            scores(&live.indexer)
                .await
                .get(&WorkerWithDpRank::new(2, 0)),
            Some(&1)
        );
        let before = local.registry.dump_with_normalization().await.unwrap();
        let dump = donor.registry.dump_with_normalization().await.unwrap();
        let error = apply_dump_json(dump, &local.registry).await.unwrap_err();
        assert!(error.to_string().contains("block size mismatch"), "{error}");
        assert_eq!(
            local.registry.dump_with_normalization().await.unwrap(),
            before
        );
        assert!(local.registry.recovered.lock().is_empty());
        assert!(local.registry.legacy_recovered.lock().is_empty());
        assert_eq!(live.watermark.load(Ordering::Acquire), 7);
        // The preserved snapshot still round-trips and its aliases still resolve.
        let next = recover(local, 1, &cancel).await;
        assert_eq!(
            next.registry.dump_with_normalization().await.unwrap(),
            before
        );
        live.apply_live_batch(8, &wire(json!(["BlockRemoved", [200], "GPU"])))
            .await
            .unwrap();
        assert!(scores(&live.indexer).await.is_empty());
        cancel.cancel();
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
        let (_publisher, endpoint, cancel) = setup();
        let state = Arc::new(AppState::new_with_cancel_token(1, cancel.clone()).unwrap());
        register(&state.registry, &endpoint, TestSource::new(1, true)).await;
        let mut donor = registered_listener(&state.registry, &endpoint, 1, 0);
        for (seq, native, medium) in [(0, 100, "GPU"), (1, 200, "GPU"), (2, 100, "CPU")] {
            donor
                .apply_live_batch(
                    seq,
                    &wire(stored_on(&[native], None, &[1; 4], Some(medium))),
                )
                .await
                .unwrap();
        }
        // The one recovery that round-trips through the real `/dump` route.
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", socket.local_addr().unwrap());
        let server = axum::serve(socket, create_router(state))
            .with_graceful_shutdown(cancel.clone().cancelled_owned());
        tokio::spawn(server.into_future());
        let recovered = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        let source = TestSource::new(1, true);
        if register_before {
            register(&recovered, &endpoint, source).await;
        }
        let client = reqwest::Client::new();
        try_recover_from_peer(&client, &url, recovered.index(), Some(&recovered))
            .await
            .unwrap();
        if !register_before {
            register(&recovered, &endpoint, source).await;
        }
        let mut live = registered_listener(&recovered, &endpoint, 1, 0);
        assert_eq!(live.watermark.load(Ordering::Acquire), 2);
        assert_eq!(score(&live.indexer, 1, 0, &[1; 4]).await, Some(1));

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
        assert_eq!(score(&live.indexer, 1, 0, &[1; 4]).await, Some(1));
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

        live.apply_live_batch(5, &wire(stored_on(&[201], Some(200), &[2; 4], Some("GPU"))))
            .await
            .unwrap();
        assert_eq!(
            score(&live.indexer, 1, 0, &[1, 1, 1, 1, 2, 2, 2, 2]).await,
            Some(2)
        );
        live.apply_live_batch(6, &wire(json!(["BlockRemoved", [201, 200], "GPU"])))
            .await
            .unwrap();
        assert_eq!(score(&live.indexer, 1, 0, &[1; 4]).await, None);
        cancel.cancel();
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
        let (_publisher, endpoint, cancel) = setup();
        let source = TestSource {
            engine_owned,
            ..TestSource::new(1, translated)
        };
        let donor = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        register(&donor, &endpoint, source).await;
        registered_listener(&donor, &endpoint, 1, 0)
            .apply_live_batch(0, &wire(stored(100)))
            .await
            .unwrap();
        let mut legacy = donor.dump_with_normalization().await.unwrap();
        legacy["model:default"]
            .as_object_mut()
            .unwrap()
            .remove("normalization_state");
        let recovered = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        apply_dump_json(legacy, &recovered).await.unwrap();
        register(&recovered, &endpoint, source).await;
        let live = registered_listener(&recovered, &endpoint, 1, 0);
        assert_eq!(score(&live.indexer, 1, 0, &[1; 4]).await, expected);
        cancel.cancel();
    })
    .await
    .expect("legacy recovery completes");
}
