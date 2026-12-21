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
    events: Vec<RouterEvent>,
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
        let (_publisher, endpoint, cancel) = setup();
        let state = Arc::new(AppState::new_with_cancel_token(1, cancel.clone()).unwrap());
        register_refcounted_translated(&state.registry, 1, &endpoint).await;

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
                try_recover_from_peer(&client, &donor_url, recovered.index(), Some(&recovered))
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
                // Simulate an older server with no Query extractor: ignores `?snapshot_encoding=base64`
                // and serves legacy `[u8]` integer arrays.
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

                try_recover_from_peer(&client, &legacy_url, recovered.index(), Some(&recovered))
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

        let mut live = registered_listener(&recovered, &endpoint, 1, 0);
        assert_eq!(live.watermark.load(Ordering::Acquire), 2);
        assert_eq!(
            score(&live.indexer, 1, 0, &[1; 4]).await,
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
        live.apply_live_batch(3, &wire(stored_on(&[300], None, &[1; 4], Some("GPU"))))
            .await
            .unwrap();
        live.apply_live_batch(4, &wire(stored_on(&[201], Some(200), &[2; 4], Some("GPU"))))
            .await
            .unwrap();
        assert_eq!(
            score(&live.indexer, 1, 0, &[1, 1, 1, 1, 2, 2, 2, 2]).await,
            Some(2)
        );

        live.apply_live_batch(5, &wire(json!(["BlockRemoved", [100], "GPU"])))
            .await
            .unwrap();
        assert_eq!(score(&live.indexer, 1, 0, &[1; 4]).await, Some(1));
        live.apply_live_batch(6, &wire(json!(["BlockRemoved", [201, 200], "GPU"])))
            .await
            .unwrap();
        assert_eq!(
            score(&live.indexer, 1, 0, &[1, 1, 1, 1, 2, 2, 2, 2]).await,
            Some(1)
        );
        live.apply_live_batch(7, &wire(json!(["BlockRemoved", [300], "GPU"])))
            .await
            .unwrap();
        assert_eq!(score(&live.indexer, 1, 0, &[1; 4]).await, None);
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
        let (_publisher, endpoint, cancel) = setup();

        let donor = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        register(&donor, &endpoint, TestSource::new(2, true)).await;
        registered_listener(&donor, &endpoint, 2, 0)
            .apply_live_batch(5, &wire(stored_on(&[900], None, &[9; 4], None)))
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
        try_recover_from_peer(&client, &url, control.index(), Some(&control))
            .await
            .expect("unmodified donor dump must succeed as positive control");
        register(&control, &endpoint, TestSource::new(2, true)).await;
        let control_live = registered_listener(&control, &endpoint, 2, 0);
        assert_eq!(score(&control_live.indexer, 2, 0, &[9; 4]).await, Some(1));

        // Target registry with existing live worker 1 state (aliases, dedup refcount=2, watermark=7).
        let target = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        register_refcounted_translated(&target, 1, &endpoint).await;
        let mut live = registered_listener(&target, &endpoint, 1, 0);
        for (seq, native) in [(0, 100), (1, 200)] {
            live.apply_live_batch(seq, &wire(stored(native)))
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
            let err = try_recover_from_peer(&client, &url, target.index(), Some(&target))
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
            assert_eq!(score(&live.indexer, 2, 0, &[9; 4]).await, None);
            assert_eq!(score(&live.indexer, 1, 0, &[1; 4]).await, Some(1));
        }

        // Live worker 1 aliases, namespace, and dedup refcount=2 remain intact after all failures.
        live.apply_live_batch(8, &wire(stored_on(&[101], Some(100), &[2; 4], None)))
            .await
            .unwrap();
        assert_eq!(
            score(&live.indexer, 1, 0, &[1, 1, 1, 1, 2, 2, 2, 2]).await,
            Some(2)
        );
        live.apply_live_batch(9, &wire(json!(["BlockRemoved", [100], "GPU"])))
            .await
            .unwrap();
        assert_eq!(score(&live.indexer, 1, 0, &[1; 4]).await, Some(1));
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
