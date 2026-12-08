// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_kv_events::zmq_wire::{ZmqEventNormalizer, decode_event_batch};
use serde_json::{Value, json};

use crate::backend::create_indexer;
use crate::prelude::*;
use crate::{
    BranchShardedIndexer, ConcurrentRadixTreeCompressed, Indexer, KvIndexerInterface,
    KvTransferCandidateSource, LowerTierQueryOptions, ThreadPoolIndexer,
};

fn normalize(
    normalizer: &mut ZmqEventNormalizer,
    worker: WorkerWithDpRank,
    wire: Value,
) -> RouterEvent {
    let bytes = rmp_serde::to_vec_named(&(0.0, vec![wire], None::<i32>)).unwrap();
    let raw = decode_event_batch(&bytes).unwrap().events.remove(0);
    normalizer
        .normalize(raw, 1, worker)
        .unwrap()
        .into_router_event()
        .unwrap()
}

fn store(ids: &[u64], medium: &str) -> Value {
    json!({
        "type": "BlockStored", "block_hashes": ids, "parent_block_hash": null,
        "token_ids": [1, 2, 3, 4, 5, 6, 7, 8], "block_size": 4,
        "lora_id": null, "medium": medium,
    })
}

fn remove(ids: &[u64], medium: &str) -> Value {
    json!({"type": "BlockRemoved", "block_hashes": ids, "medium": medium})
}

async fn apply(indexer: &Indexer, event: RouterEvent) {
    indexer.try_apply_event(event).await.unwrap();
    // Primary writes are enqueue-only; dumping provides the FIFO barrier for
    // both the primary and lower-tier mutation lanes.
    indexer.dump_events().await.unwrap();
}

fn native(
    indexer: &Indexer,
    worker: WorkerWithDpRank,
    chain: &[ExternalSequenceBlockHash],
) -> Option<Vec<u64>> {
    indexer
        .transfer_block_hashes(KvTransferCandidateSource::Worker(worker), chain)
        .map(|ids| ids.iter().map(|id| id.0).collect())
}

#[tokio::test]
async fn native_aliases_follow_source_eviction_and_snapshot() {
    for threads in [1, 2] {
        let indexer = create_indexer(4, threads);
        let mut normalizer = ZmqEventNormalizer::new(4)
            .with_engine_owned_mm_identity(true)
            .with_mm_request_cache_scope(true);
        let a = WorkerWithDpRank::new(11, 0);
        let b = WorkerWithDpRank::new(11, 1);
        let ids_a = [(1 << 63) + 101, (1 << 63) + 102];
        let alias_a = [201, 202];
        let ids_b = [301, 302];
        let first = normalize(&mut normalizer, a, store(&ids_a, "GPU"));
        let KvCacheEventData::Stored(stored) = &first.event.data else {
            panic!("store")
        };
        let hashes: Vec<_> = stored
            .blocks
            .iter()
            .map(|block| block.tokens_hash)
            .collect();
        apply(&indexer, first).await;
        apply(
            &indexer,
            normalize(&mut normalizer, b, store(&ids_b, "GPU")),
        )
        .await;
        apply(
            &indexer,
            normalize(&mut normalizer, a, store(&alias_a, "GPU")),
        )
        .await;
        let details = indexer
            .find_tiered_matches_ref_with_options(
                &hashes,
                LowerTierQueryOptions {
                    retain_kv_transfer_chain: true,
                },
            )
            .await
            .unwrap();
        let chain = &details.kv_transfer_candidates().unwrap().block_hashes;
        assert_ne!(chain.iter().map(|hash| hash.0).collect::<Vec<_>>(), ids_a);
        assert_eq!(native(&indexer, a, chain).unwrap(), ids_a);
        assert_eq!(native(&indexer, b, chain).unwrap(), ids_b);

        apply(
            &indexer,
            normalize(&mut normalizer, a, remove(&ids_a, "GPU")),
        )
        .await;
        assert_eq!(native(&indexer, a, chain).unwrap(), alias_a);

        let restored = create_indexer(4, threads);
        for event in indexer.dump_events().await.unwrap() {
            apply(&restored, event).await;
        }
        assert_eq!(native(&restored, a, chain).unwrap(), alias_a);
        assert_eq!(native(&restored, b, chain).unwrap(), ids_b);
        apply(
            &restored,
            normalize(&mut normalizer, a, remove(&alias_a, "GPU")),
        )
        .await;
        assert!(native(&restored, a, chain).is_none());
        assert_eq!(native(&restored, b, chain).unwrap(), ids_b);
        restored
            .reset_worker_dp_rank_and_wait(b.worker_id, b.dp_rank)
            .await
            .unwrap();
        assert!(native(&restored, b, chain).is_none());

        // A source with no normalization metadata retains the legacy wire IDs.
        let legacy = create_indexer(4, threads);
        assert_eq!(
            legacy
                .transfer_block_hashes(a.into(), chain)
                .unwrap()
                .as_ref(),
            chain
        );
    }
}

#[tokio::test]
async fn native_aliases_survive_gpu_eviction_and_lower_tier_dump() {
    for threads in [1, 2] {
        let indexer = create_indexer(4, threads);
        let mut normalizer = ZmqEventNormalizer::new(4)
            .with_engine_owned_mm_identity(true)
            .with_mm_request_cache_scope(true);
        let worker = WorkerWithDpRank::new(13, 0);
        let ids = [501, 502];
        let first = normalize(&mut normalizer, worker, store(&ids, "GPU"));
        let KvCacheEventData::Stored(stored) = &first.event.data else {
            panic!("store")
        };
        let chain: Vec<_> = stored.blocks.iter().map(|block| block.block_hash).collect();
        apply(&indexer, first).await;
        apply(
            &indexer,
            normalize(&mut normalizer, worker, store(&ids, "CPU")),
        )
        .await;
        apply(
            &indexer,
            normalize(&mut normalizer, worker, remove(&ids, "GPU")),
        )
        .await;
        assert_eq!(native(&indexer, worker, &chain).unwrap(), ids);
        let restored = create_indexer(4, threads);
        for event in indexer.dump_events().await.unwrap() {
            assert_eq!(event.storage_tier, StorageTier::HostPinned);
            assert!(event.block_id_mapping.is_some());
            apply(&restored, event).await;
        }
        assert_eq!(native(&restored, worker, &chain).unwrap(), ids);
        apply(
            &restored,
            normalize(&mut normalizer, worker, json!({"type": "AllBlocksCleared"})),
        )
        .await;
        assert!(native(&restored, worker, &chain).is_none());
    }
}

#[tokio::test]
async fn native_cache_owner_aliases_survive_worker_reset_and_dump() {
    use dynamo_router_protocol::identity::{
        CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
        RoutingScopeId, StableDpSlotId,
    };

    let owner = CacheOwnerId::new(
        PoolId::new(
            IndexerDomainId::new(
                CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                RoutingScopeId::new([2; 16], IdentitySource::Explicit),
            ),
            ClusterId::new(3),
        ),
        StableDpSlotId::new([4; 16], IdentitySource::Explicit),
    );
    let source =
        KvTransferCandidateSource::CacheOwner(ResidencyOwner::CacheOwner(owner).compact_key());
    let indexer = create_indexer(4, 2);
    let worker = WorkerWithDpRank::new(13, 0);
    let mut normalizer = ZmqEventNormalizer::new(4)
        .with_engine_owned_mm_identity(true)
        .with_mm_request_cache_scope(true);
    let event = normalize(&mut normalizer, worker, store(&[501, 502], "CPU"));
    let KvCacheEventData::Stored(stored) = &event.event.data else {
        panic!("store")
    };
    let chain: Vec<_> = stored.blocks.iter().map(|block| block.block_hash).collect();
    let mut owner_event = event.clone();
    owner_event.residency_domain = WireResidencyDomain::explicit(ResidencyDomain::CacheOwner);
    owner_event.state_source = Some(owner);
    for mapping in &mut owner_event.block_id_mapping.as_mut().unwrap().stored {
        mapping.native.0 += 1000;
    }
    apply(&indexer, event).await;
    apply(&indexer, owner_event).await;
    indexer.reset_worker_dp_rank_and_wait(13, 0).await.unwrap();
    assert!(native(&indexer, worker, &chain).is_none());
    assert_eq!(
        indexer
            .transfer_block_hashes(source, &chain)
            .unwrap()
            .as_ref(),
        [
            ExternalSequenceBlockHash(1501),
            ExternalSequenceBlockHash(1502)
        ]
    );
    let restored = create_indexer(4, 2);
    for event in indexer.dump_events().await.unwrap() {
        assert_eq!(event.state_source, Some(owner));
        assert!(event.block_id_mapping.is_some());
        apply(&restored, event).await;
    }
    assert_eq!(
        restored
            .transfer_block_hashes(source, &chain)
            .unwrap()
            .as_ref(),
        [
            ExternalSequenceBlockHash(1501),
            ExternalSequenceBlockHash(1502)
        ]
    );

    let remote = WorkerWithDpRank::new(14, 0);
    apply(
        &restored,
        normalize(&mut normalizer, remote, store(&[901, 902], "CPU")),
    )
    .await;
    apply(
        &restored,
        normalize(&mut normalizer, remote, remove(&[901], "CPU")),
    )
    .await;
    assert_eq!(
        restored
            .transfer_block_hashes_with_local_prefix(remote.into(), &chain, 1, [source])
            .unwrap()
            .as_ref(),
        [
            ExternalSequenceBlockHash(1501),
            ExternalSequenceBlockHash(902)
        ]
    );
    assert!(
        restored
            .transfer_block_hashes_with_local_prefix(remote.into(), &chain, 3, [source])
            .is_none()
    );
    apply(
        &restored,
        normalize(&mut normalizer, remote, remove(&[902], "CPU")),
    )
    .await;
    // The target owner holds both blocks, but cannot substitute for a missing
    // selected-source suffix.
    assert!(
        restored
            .transfer_block_hashes_with_local_prefix(remote.into(), &chain, 1, [source])
            .is_none()
    );
}

#[tokio::test]
async fn branch_dump_preserves_remaining_native_aliases_across_routing_prefix() {
    // Exercise a chain split across wrapper/shard and one entirely in the wrapper.
    for depth in [1, 2] {
        let shards = (0..2)
            .map(|_| ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 2, 4))
            .collect();
        let branch = BranchShardedIndexer::new(shards, depth, 4);
        let worker = WorkerWithDpRank::new(17, 1);
        let mut normalizer = ZmqEventNormalizer::new(4)
            .with_engine_owned_mm_identity(true)
            .with_mm_request_cache_scope(true);
        let first = normalize(&mut normalizer, worker, store(&[701, 702], "GPU"));
        let KvCacheEventData::Stored(stored) = &first.event.data else {
            panic!("store")
        };
        let hashes: Vec<_> = stored
            .blocks
            .iter()
            .map(|block| block.tokens_hash)
            .collect();
        branch.apply_event(first).await;
        branch
            .apply_event(normalize(
                &mut normalizer,
                worker,
                store(&[801, 802], "GPU"),
            ))
            .await;
        let remove = normalize(&mut normalizer, worker, remove(&[701, 702], "GPU"));
        assert!(
            matches!(&remove.event.data, KvCacheEventData::Removed(data) if data.block_hashes.is_empty())
        );
        branch.apply_event(remove).await;

        let restored = create_indexer(4, 2);
        for event in branch.dump_events().await.unwrap() {
            assert!(event.block_id_mapping.is_some());
            apply(&restored, event).await;
        }
        let details = restored
            .find_tiered_matches_ref_with_options(
                &hashes,
                LowerTierQueryOptions {
                    retain_kv_transfer_chain: true,
                },
            )
            .await
            .unwrap();
        let chain = &details.kv_transfer_candidates().unwrap().block_hashes;
        assert_eq!(chain.len(), 2);
        assert_eq!(native(&restored, worker, chain).unwrap(), [801, 802]);
    }
}

#[rstest::rstest]
#[tokio::test]
async fn mixed_sources_never_send_an_unresolved_hint(
    #[values(1, 2)] threads: usize,
    #[values("GPU", "CPU")] medium: &str,
) {
    let index = create_indexer(4, threads);
    let canonical = WorkerWithDpRank::new(1, 0);
    let legacy = WorkerWithDpRank::new(2, 0);
    let mut translated = ZmqEventNormalizer::new(4)
        .with_engine_owned_mm_identity(true)
        .with_mm_request_cache_scope(true);
    let first = normalize(&mut translated, canonical, store(&[201, 202], medium));
    let KvCacheEventData::Stored(data) = &first.event.data else {
        panic!("store")
    };
    let hashes: Vec<_> = data.blocks.iter().map(|b| b.tokens_hash).collect();
    apply(&index, first).await;
    apply(
        &index,
        normalize(
            &mut ZmqEventNormalizer::new(4),
            legacy,
            store(&[601, 602], medium),
        ),
    )
    .await;

    let matched = index
        .find_tiered_matches_ref_with_options(
            &hashes,
            LowerTierQueryOptions {
                retain_kv_transfer_chain: true,
            },
        )
        .await
        .unwrap();
    let chain = &matched.kv_transfer_candidates().unwrap().block_hashes;
    assert_eq!(native(&index, canonical, chain), Some(vec![201, 202]));
    assert_eq!(native(&index, legacy, chain), None);

    // Even when the last translated owner leaves, the remaining owner's
    // dump can retain routing IDs for a shared edge. Preserve the fence.
    index
        .reset_worker_dp_rank_and_wait(canonical.worker_id, canonical.dp_rank)
        .await
        .unwrap();
    // Lower tiers may drop a second owner's conflicting ID for the same
    // prefix. Leave an independently owned native edge in that tier's dump.
    let mut independent = store(&[701, 702], medium);
    independent["token_ids"] = json!([9, 10, 11, 12, 13, 14, 15, 16]);
    apply(
        &index,
        normalize(&mut ZmqEventNormalizer::new(4), legacy, independent),
    )
    .await;
    let peer = create_indexer(4, threads);
    let dump = index.dump_events().await.unwrap();
    assert!(!dump.is_empty());
    for event in dump {
        apply(&peer, event).await;
    }
    assert_eq!(native(&peer, legacy, chain), None);
}
