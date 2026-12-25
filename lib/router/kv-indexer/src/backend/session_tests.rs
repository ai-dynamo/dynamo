// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::test_util::store_event;
use super::*;
use crate::prelude::{KvCacheEvent, KvCacheRemoveData, StorageTier};
use crate::{SessionPrefixIndexer, SessionResidencyOwner};

fn make_session_test_indexer() -> (Indexer, Arc<SessionPrefixIndexer>) {
    let session_prefix_index = Arc::new(SessionPrefixIndexer::new());
    let primary = KvIndexer::new(
        CancellationToken::new(),
        4,
        Arc::new(KvIndexerMetrics::new_unregistered()),
    );
    let lower_tier = LowerTierIndexers::new(1, 4);
    let indexer = Indexer::Single {
        primary: primary.clone(),
        lower_tier: lower_tier.clone(),
        approx: None,
        primary_records_routing_decisions: false,
        session_updates: Some(SessionUpdateSender::for_legacy(
            Arc::clone(&session_prefix_index),
            primary,
            lower_tier,
        )),
    };
    (indexer, session_prefix_index)
}

fn make_concurrent_session_test_indexer() -> (Indexer, Arc<SessionPrefixIndexer>) {
    let session_prefix_index = Arc::new(SessionPrefixIndexer::new());
    let primary = Arc::new(ThreadPoolIndexer::new(
        ConcurrentRadixTreeCompressed::new(),
        2,
        4,
    ));
    let lower_tier = LowerTierIndexers::new(2, 4);
    let indexer = Indexer::Concurrent {
        primary: Arc::clone(&primary),
        lower_tier: lower_tier.clone(),
        approx: None,
        primary_records_routing_decisions: false,
        session_updates: Some(SessionUpdateSender::for_concurrent(
            Arc::clone(&session_prefix_index),
            primary,
            lower_tier,
        )),
    };
    (indexer, session_prefix_index)
}

fn session_update_sender(indexer: &Indexer) -> SessionUpdateSender {
    match indexer {
        Indexer::Single {
            session_updates: Some(sender),
            ..
        }
        | Indexer::Concurrent {
            session_updates: Some(sender),
            ..
        } => sender.clone(),
        _ => panic!("session updates are not configured"),
    }
}

pub fn remove_event(
    worker_id: u64,
    dp_rank: u32,
    event_id: u64,
    block_hashes: Vec<ExternalSequenceBlockHash>,
) -> RouterEvent {
    RouterEvent::new(
        worker_id,
        KvCacheEvent {
            event_id,
            data: KvCacheEventData::Removed(KvCacheRemoveData { block_hashes }),
            dp_rank,
        },
    )
}

pub fn clear_event(worker_id: u64, dp_rank: u32, event_id: u64) -> RouterEvent {
    RouterEvent::new(
        worker_id,
        KvCacheEvent {
            event_id,
            data: KvCacheEventData::Cleared,
            dp_rank,
        },
    )
}

#[tokio::test]
async fn only_attributed_stored_events_update_session_lineage() {
    let (indexer, session_prefix_index) = make_session_test_indexer();

    indexer
        .try_apply_event(
            store_event(7, 0, 1, &[], &[41], StorageTier::Device).with_session_id("session-1"),
        )
        .await
        .unwrap();
    indexer
        .try_apply_event(store_event(7, 0, 2, &[], &[51], StorageTier::HostPinned))
        .await
        .unwrap();
    indexer.flush_session_updates().await.unwrap();

    assert_eq!(
        session_prefix_index
            .get_session_block_lineage("session-1", WorkerWithDpRank::new(7, 0), None)
            .unwrap(),
        vec![vec![ExternalSequenceBlockHash(41)]]
    );
    assert_eq!(session_prefix_index.session_count(), 1);
    assert_eq!(session_prefix_index.node_count(), 1);
    assert!(
        session_prefix_index
            .get_node_from_hash(ExternalSequenceBlockHash(51))
            .is_none()
    );
}

#[tokio::test]
async fn physical_events_update_worker_local_session_frontiers_in_order() {
    let (indexer, session_prefix_index) = make_session_test_indexer();
    let first_worker = WorkerWithDpRank::new(7, 0);
    let second_worker = WorkerWithDpRank::new(8, 0);
    let first_store =
        store_event(7, 0, 1, &[], &[41, 42, 43], StorageTier::Device).with_session_id("session-1");
    let block_hashes = match &first_store.event.data {
        KvCacheEventData::Stored(stored) => stored
            .blocks
            .iter()
            .map(|block| block.block_hash)
            .collect::<Vec<_>>(),
        _ => unreachable!(),
    };
    let second_store =
        store_event(8, 0, 1, &[], &[41, 42, 43], StorageTier::Device).with_session_id("session-1");

    indexer.try_apply_event(first_store).await.unwrap();
    indexer.try_apply_event(second_store).await.unwrap();
    indexer
        .try_apply_event(remove_event(7, 0, 2, block_hashes[1..].to_vec()))
        .await
        .unwrap();
    indexer.flush_session_updates().await.unwrap();

    assert_eq!(
        session_prefix_index
            .get_session_block_lineage("session-1", first_worker, None)
            .unwrap(),
        vec![vec![block_hashes[0]]]
    );
    assert_eq!(
        session_prefix_index
            .get_session_block_lineage("session-1", second_worker, None)
            .unwrap(),
        vec![block_hashes.clone()]
    );

    indexer.try_apply_event(clear_event(8, 0, 2)).await.unwrap();
    indexer.flush_session_updates().await.unwrap();
    assert!(
        session_prefix_index
            .get_session_block_lineage("session-1", second_worker, None)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        session_prefix_index.node_count(),
        3,
        "physical removal preserves logical topology"
    );
}

#[tokio::test]
async fn lower_tier_events_track_session_residency_per_tier() {
    for (indexer, session_prefix_index) in [
        make_session_test_indexer(),
        make_concurrent_session_test_indexer(),
    ] {
        let worker = WorkerWithDpRank::new(7, 0);
        let device_store = store_event(7, 0, 1, &[], &[41, 42, 43], StorageTier::Device)
            .with_session_id("session-1");
        let block_hashes = match &device_store.event.data {
            KvCacheEventData::Stored(stored) => stored
                .blocks
                .iter()
                .map(|block| block.block_hash)
                .collect::<Vec<_>>(),
            _ => unreachable!(),
        };
        let lineage = |tier| {
            session_prefix_index
                .get_session_block_lineage_in_tier(
                    "session-1",
                    SessionResidencyOwner::Worker(worker),
                    tier,
                    None,
                )
                .unwrap()
        };

        // The engine offloads two blocks without naming the session, then evicts the
        // device copies of the last two.
        indexer.try_apply_event(device_store).await.unwrap();
        indexer
            .try_apply_event(store_event(
                7,
                0,
                2,
                &[],
                &[41, 42],
                StorageTier::HostPinned,
            ))
            .await
            .unwrap();
        indexer
            .try_apply_event(remove_event(7, 0, 3, block_hashes[1..].to_vec()))
            .await
            .unwrap();
        indexer.flush_session_updates().await.unwrap();
        assert_eq!(lineage(StorageTier::Device), vec![vec![block_hashes[0]]]);
        assert_eq!(
            lineage(StorageTier::HostPinned),
            vec![block_hashes[..2].to_vec()]
        );

        let host_remove = RouterEvent::with_storage_tier(
            7,
            KvCacheEvent {
                event_id: 4,
                data: KvCacheEventData::Removed(KvCacheRemoveData {
                    block_hashes: vec![block_hashes[1]],
                }),
                dp_rank: 0,
            },
            StorageTier::HostPinned,
        );
        indexer.try_apply_event(host_remove).await.unwrap();
        indexer.flush_session_updates().await.unwrap();
        assert_eq!(
            lineage(StorageTier::HostPinned),
            vec![vec![block_hashes[0]]]
        );
        assert_eq!(lineage(StorageTier::Device), vec![vec![block_hashes[0]]]);
    }
}

#[tokio::test]
async fn device_load_back_restores_session_device_residency() {
    for (indexer, session_prefix_index) in [
        make_session_test_indexer(),
        make_concurrent_session_test_indexer(),
    ] {
        let worker = WorkerWithDpRank::new(7, 0);
        let device_store = store_event(7, 0, 1, &[], &[41, 42, 43], StorageTier::Device)
            .with_session_id("session-1");
        let block_hashes = match &device_store.event.data {
            KvCacheEventData::Stored(stored) => stored
                .blocks
                .iter()
                .map(|block| block.block_hash)
                .collect::<Vec<_>>(),
            _ => unreachable!(),
        };
        let lineage = |tier| {
            session_prefix_index
                .get_session_block_lineage_in_tier(
                    "session-1",
                    SessionResidencyOwner::Worker(worker),
                    tier,
                    None,
                )
                .unwrap()
        };

        // Write-through to host, full device eviction, then the engine loads two
        // blocks back without naming the session.
        indexer.try_apply_event(device_store).await.unwrap();
        indexer
            .try_apply_event(store_event(
                7,
                0,
                2,
                &[],
                &[41, 42, 43],
                StorageTier::HostPinned,
            ))
            .await
            .unwrap();
        indexer
            .try_apply_event(remove_event(7, 0, 3, block_hashes.clone()))
            .await
            .unwrap();
        indexer.flush_session_updates().await.unwrap();
        assert!(lineage(StorageTier::Device).is_empty());

        indexer
            .try_apply_event(store_event(7, 0, 4, &[], &[41, 42], StorageTier::Device))
            .await
            .unwrap();
        indexer.flush_session_updates().await.unwrap();
        assert_eq!(
            lineage(StorageTier::Device),
            vec![block_hashes[..2].to_vec()]
        );
        assert_eq!(lineage(StorageTier::HostPinned), vec![block_hashes.clone()]);
    }
}

#[tokio::test]
async fn route_match_is_ordered_after_pending_remove_and_store() {
    let (indexer, session_prefix_index) = make_session_test_indexer();
    let worker = WorkerWithDpRank::new(7, 0);
    let initial_store =
        store_event(7, 0, 1, &[], &[41], StorageTier::Device).with_session_id("session-old");
    let block_hash = match &initial_store.event.data {
        KvCacheEventData::Stored(stored) => stored.blocks[0].block_hash,
        _ => unreachable!(),
    };

    indexer.try_apply_event(initial_store).await.unwrap();
    indexer.flush_session_updates().await.unwrap();

    indexer
        .try_apply_event(remove_event(7, 0, 2, vec![block_hash]))
        .await
        .unwrap();
    indexer
        .try_apply_event(
            store_event(7, 0, 3, &[], &[41], StorageTier::Device).with_session_id("session-a"),
        )
        .await
        .unwrap();
    let residency_version = indexer.session_residency_version(worker).unwrap();
    indexer
        .enqueue_session_match("session-b", worker, block_hash, residency_version)
        .unwrap();
    indexer.flush_session_updates().await.unwrap();

    for session in ["session-a", "session-b"] {
        assert_eq!(
            session_prefix_index
                .get_session_block_lineage(session, worker, None)
                .unwrap(),
            vec![vec![block_hash]]
        );
    }
}

#[tokio::test]
async fn stale_route_match_does_not_undo_removal() {
    let (indexer, session_prefix_index) = make_session_test_indexer();
    let worker = WorkerWithDpRank::new(7, 0);
    let store = store_event(7, 0, 1, &[], &[41], StorageTier::Device).with_session_id("session-b");
    let block_hash = match &store.event.data {
        KvCacheEventData::Stored(stored) => stored.blocks[0].block_hash,
        _ => unreachable!(),
    };

    indexer.try_apply_event(store).await.unwrap();
    indexer.flush_session_updates().await.unwrap();
    indexer
        .try_apply_event(remove_event(7, 0, 2, vec![block_hash]))
        .await
        .unwrap();
    // The physical removal is queued, but its ordered session mutation has
    // not run yet. A match observed in this window must still be invalidated.
    let stale_version = indexer.session_residency_version(worker).unwrap();
    indexer
        .enqueue_session_match("session-b", worker, block_hash, stale_version)
        .unwrap();
    indexer.flush_session_updates().await.unwrap();

    assert!(
        session_prefix_index
            .get_session_block_lineage("session-b", worker, None)
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn rank_reset_waits_for_session_frontier_clear() {
    let (indexer, session_prefix_index) = make_session_test_indexer();
    let reset_rank = WorkerWithDpRank::new(7, 0);
    let retained_rank = WorkerWithDpRank::new(7, 1);
    let block_hash = ExternalSequenceBlockHash(41);

    for rank in [reset_rank, retained_rank] {
        indexer
            .try_apply_event(
                store_event(
                    rank.worker_id,
                    rank.dp_rank,
                    1,
                    &[],
                    &[block_hash.0],
                    StorageTier::Device,
                )
                .with_session_id("session-1"),
            )
            .await
            .unwrap();
    }
    indexer.flush_session_updates().await.unwrap();

    indexer
        .reset_worker_dp_rank_and_wait(reset_rank.worker_id, reset_rank.dp_rank)
        .await
        .unwrap();

    assert!(
        session_prefix_index
            .get_session_block_lineage("session-1", reset_rank, None)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        session_prefix_index
            .get_session_block_lineage("session-1", retained_rank, None)
            .unwrap(),
        vec![vec![block_hash]]
    );
}

#[tokio::test]
async fn worker_removal_clears_frontiers_and_invalidates_stale_matches() {
    let (indexer, session_prefix_index) = make_session_test_indexer();
    let removed_rank = WorkerWithDpRank::new(7, 0);
    let retained_rank = WorkerWithDpRank::new(7, 1);
    let other_worker = WorkerWithDpRank::new(8, 0);
    let block_hash = ExternalSequenceBlockHash(41);

    for worker in [removed_rank, retained_rank, other_worker] {
        indexer
            .try_apply_event(
                store_event(
                    worker.worker_id,
                    worker.dp_rank,
                    1,
                    &[],
                    &[block_hash.0],
                    StorageTier::Device,
                )
                .with_session_id("session-1"),
            )
            .await
            .unwrap();
    }
    indexer.flush_session_updates().await.unwrap();

    indexer
        .remove_worker_dp_rank(removed_rank.worker_id, removed_rank.dp_rank)
        .await;
    assert!(
        session_prefix_index
            .get_session_block_lineage("session-1", removed_rank, None)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        session_prefix_index
            .get_session_block_lineage("session-1", retained_rank, None)
            .unwrap(),
        vec![vec![block_hash]]
    );

    indexer.remove_worker(retained_rank.worker_id).await;
    assert!(
        session_prefix_index
            .get_session_block_lineage("session-1", retained_rank, None)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        session_prefix_index
            .get_session_block_lineage("session-1", other_worker, None)
            .unwrap(),
        vec![vec![block_hash]]
    );

    let dead_worker = WorkerWithDpRank::new(9, 2);
    let stale_version = indexer.session_residency_version(dead_worker).unwrap();
    indexer
        .enqueue_session_match("queued", dead_worker, block_hash, stale_version)
        .unwrap();
    indexer.remove_worker(dead_worker.worker_id).await;
    assert!(
        session_prefix_index
            .get_session_block_lineage("queued", dead_worker, None)
            .unwrap()
            .is_empty()
    );

    indexer
        .enqueue_session_match("delayed", dead_worker, block_hash, stale_version)
        .unwrap();
    indexer.flush_session_updates().await.unwrap();
    assert!(
        session_prefix_index
            .get_session_block_lineage("delayed", dead_worker, None)
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn worker_removal_invalidates_delayed_store_mutations() {
    for (indexer, session_prefix_index) in [
        make_session_test_indexer(),
        make_concurrent_session_test_indexer(),
    ] {
        let worker = WorkerWithDpRank::new(7, 0);
        let sender = session_update_sender(&indexer);
        let tagged_store =
            store_event(7, 0, 1, &[], &[41], StorageTier::Device).with_session_id("session-1");
        let inherited_store = store_event(7, 0, 2, &[], &[41], StorageTier::HostPinned);
        let delayed_stored = sender.mutation_from_event(&tagged_store, true).unwrap();
        let delayed_inherited = sender.mutation_from_event(&inherited_store, false).unwrap();

        indexer.remove_worker(worker.worker_id).await;
        sender.enqueue(delayed_stored).unwrap();
        sender.enqueue(delayed_inherited).unwrap();
        sender.flush().await.unwrap();

        assert!(
            session_prefix_index
                .get_session_residency("session-1")
                .is_empty()
        );
    }
}

#[tokio::test]
async fn stores_ingested_after_a_clear_survive_the_clear() {
    for (indexer, session_prefix_index) in [
        make_session_test_indexer(),
        make_concurrent_session_test_indexer(),
    ] {
        let worker = WorkerWithDpRank::new(7, 0);
        indexer
            .try_apply_event(
                store_event(7, 0, 1, &[], &[11], StorageTier::Device).with_session_id("session-1"),
            )
            .await
            .unwrap();

        // The engine clears its cache and stores new blocks before the session
        // consumer has applied the clear.
        indexer.try_apply_event(clear_event(7, 0, 2)).await.unwrap();
        let device_store =
            store_event(7, 0, 3, &[], &[41, 42], StorageTier::Device).with_session_id("session-1");
        let block_hashes = match &device_store.event.data {
            KvCacheEventData::Stored(stored) => stored
                .blocks
                .iter()
                .map(|block| block.block_hash)
                .collect::<Vec<_>>(),
            _ => unreachable!(),
        };
        indexer.try_apply_event(device_store).await.unwrap();
        indexer
            .try_apply_event(store_event(
                7,
                0,
                4,
                &[],
                &[41, 42],
                StorageTier::HostPinned,
            ))
            .await
            .unwrap();
        indexer.flush_session_updates().await.unwrap();

        let lineage = |tier| {
            session_prefix_index
                .get_session_block_lineage_in_tier(
                    "session-1",
                    SessionResidencyOwner::Worker(worker),
                    tier,
                    None,
                )
                .unwrap()
        };
        assert_eq!(lineage(StorageTier::Device), vec![block_hashes.clone()]);
        assert_eq!(lineage(StorageTier::HostPinned), vec![block_hashes.clone()]);
    }
}

#[tokio::test]
async fn lower_tier_session_updates_follow_the_lower_tier_physical_apply() {
    let (indexer, session_prefix_index) = make_concurrent_session_test_indexer();
    let worker = WorkerWithDpRank::new(7, 0);

    // Fill the host lane with work the session consumer would otherwise outrun.
    for event_id in 1..=2000u64 {
        let local_hashes: Vec<u64> = (1..=32).map(|i| 100_000 + event_id * 64 + i).collect();
        indexer
            .try_apply_event(store_event(
                7,
                0,
                event_id,
                &[],
                &local_hashes,
                StorageTier::HostPinned,
            ))
            .await
            .unwrap();
    }
    indexer
        .try_apply_event(
            store_event(7, 0, 2001, &[], &[41], StorageTier::Device).with_session_id("session-1"),
        )
        .await
        .unwrap();
    indexer
        .try_apply_event(store_event(7, 0, 2002, &[], &[41], StorageTier::HostPinned))
        .await
        .unwrap();
    indexer.flush_session_updates().await.unwrap();

    assert_eq!(
        session_prefix_index
            .get_session_block_lineage_in_tier(
                "session-1",
                SessionResidencyOwner::Worker(worker),
                StorageTier::HostPinned,
                None
            )
            .unwrap()
            .len(),
        1
    );
    let Indexer::Concurrent { lower_tier, .. } = &indexer else {
        unreachable!()
    };
    let host = lower_tier
        .get(StorageTier::HostPinned)
        .expect("host tier allocated");
    assert_eq!(
        host.backend()
            .root_workers(LocalBlockHash(41), &ResidencyProjection::default()),
        vec![worker],
        "host residency was reported before the host index applied the store"
    );
}
