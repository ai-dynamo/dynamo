// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_kv_events::zmq_wire::ZmqEventNormalizer;
use serde_json::Value;

use crate::backend::create_indexer;
use crate::mm_test_utils::*;
use crate::prelude::*;
use crate::{
    BranchShardedIndexer, ConcurrentRadixTreeCompressed, Indexer, KvIndexerInterface,
    KvTransferCandidateSource, LowerTierQueryOptions, ThreadPoolIndexer,
};

/// A two-block text chain on `medium`.
fn store(ids: &[u64], medium: &str) -> Value {
    on(
        stored(None, &[block(ids[0], text(100)), block(ids[1], text(200))]),
        medium,
    )
}

fn routing_chain(event: &RouterEvent) -> Vec<ExternalSequenceBlockHash> {
    let store = store_data(event).expect("store published");
    store.blocks.iter().map(|block| block.block_hash).collect()
}

/// The host-tier transfer chain for `hashes`, in routing ids.
async fn transfer_chain(
    indexer: &Indexer,
    hashes: &[LocalBlockHash],
) -> Vec<ExternalSequenceBlockHash> {
    let options = LowerTierQueryOptions {
        retain_kv_transfer_chain: true,
        ..Default::default()
    };
    let details = indexer.find_tiered_matches_ref_with_options(hashes, options);
    let details = details.await.unwrap();
    details
        .kv_transfer_candidates()
        .unwrap()
        .block_hashes
        .clone()
}

async fn apply(indexer: &Indexer, event: RouterEvent) {
    indexer.try_apply_event(event).await.unwrap();
    // Primary writes are enqueue-only; dumping provides the FIFO barrier for
    // both the primary and lower-tier mutation lanes.
    indexer.dump_events().await.unwrap();
}

fn native(
    indexer: &Indexer,
    source: impl Into<KvTransferCandidateSource>,
    chain: &[ExternalSequenceBlockHash],
) -> Option<Vec<u64>> {
    indexer
        .transfer_block_hashes(source.into(), chain)
        .map(|ids| ids.iter().map(|id| id.0).collect())
}

/// Replays `dump` into a fresh indexer, running `check` on each event first.
async fn replay(dump: Vec<RouterEvent>, threads: usize, check: impl Fn(&RouterEvent)) -> Indexer {
    let restored = create_indexer(BLOCK as u32, threads);
    for event in dump {
        check(&event);
        apply(&restored, event).await;
    }
    restored
}

#[tokio::test]
async fn native_aliases_follow_source_eviction_and_snapshot() {
    for threads in [1, 2] {
        let indexer = create_indexer(BLOCK as u32, threads);
        let mut normalizer = sglang_mm_normalizer();
        let a = WorkerWithDpRank::new(11, 0);
        let b = WorkerWithDpRank::new(11, 1);
        let ids_a = [(1 << 63) + 101, (1 << 63) + 102];
        let alias_a = [201, 202];
        let ids_b = [301, 302];
        let first = routed(&mut normalizer, a, store(&ids_a, "GPU"));
        let hashes = local_hashes(&first);
        apply(&indexer, first).await;
        apply(&indexer, routed(&mut normalizer, b, store(&ids_b, "GPU"))).await;
        apply(&indexer, routed(&mut normalizer, a, store(&alias_a, "GPU"))).await;
        let chain = &transfer_chain(&indexer, &hashes).await;
        let wire: Vec<u64> = chain.iter().map(|hash| hash.0).collect();
        assert_ne!(wire, ids_a);
        assert_eq!(native(&indexer, a, chain).unwrap(), ids_a);
        assert_eq!(native(&indexer, b, chain).unwrap(), ids_b);

        let event = routed(&mut normalizer, a, on(removed(&ids_a), "GPU"));
        apply(&indexer, event).await;
        assert_eq!(native(&indexer, a, chain).unwrap(), alias_a);

        let restored = replay(indexer.dump_events().await.unwrap(), threads, |_| {}).await;
        assert_eq!(native(&restored, a, chain).unwrap(), alias_a);
        assert_eq!(native(&restored, b, chain).unwrap(), ids_b);
        let event = routed(&mut normalizer, a, on(removed(&alias_a), "GPU"));
        apply(&restored, event).await;
        assert!(native(&restored, a, chain).is_none());
        assert_eq!(native(&restored, b, chain).unwrap(), ids_b);
        restored
            .reset_worker_dp_rank_and_wait(b.worker_id, b.dp_rank)
            .await
            .unwrap();
        assert!(native(&restored, b, chain).is_none());

        // A source with no normalization metadata retains the legacy wire IDs.
        let legacy = create_indexer(BLOCK as u32, threads);
        assert_eq!(native(&legacy, a, chain).unwrap(), wire);
    }
}

#[tokio::test]
async fn native_aliases_survive_gpu_eviction_and_lower_tier_dump() {
    for threads in [1, 2] {
        let indexer = create_indexer(BLOCK as u32, threads);
        let mut normalizer = sglang_mm_normalizer();
        let worker = WorkerWithDpRank::new(13, 0);
        let ids = [501, 502];
        let first = routed(&mut normalizer, worker, store(&ids, "GPU"));
        let chain = routing_chain(&first);
        apply(&indexer, first).await;
        let event = routed(&mut normalizer, worker, store(&ids, "CPU"));
        apply(&indexer, event).await;
        let event = routed(&mut normalizer, worker, on(removed(&ids), "GPU"));
        apply(&indexer, event).await;
        assert_eq!(native(&indexer, worker, &chain).unwrap(), ids);
        let restored = replay(indexer.dump_events().await.unwrap(), threads, |event| {
            assert_eq!(event.storage_tier, StorageTier::HostPinned);
            assert!(event.block_id_mapping.is_some());
        })
        .await;
        assert_eq!(native(&restored, worker, &chain).unwrap(), ids);
        apply(&restored, routed(&mut normalizer, worker, cleared())).await;
        assert!(native(&restored, worker, &chain).is_none());
    }
}

#[tokio::test]
async fn native_cache_owner_aliases_survive_worker_reset_and_dump() {
    let owner = crate::testing::cache_owner();
    let source =
        KvTransferCandidateSource::CacheOwner(ResidencyOwner::CacheOwner(owner).compact_key());
    let indexer = create_indexer(BLOCK as u32, 2);
    let worker = WorkerWithDpRank::new(13, 0);
    let mut normalizer = sglang_mm_normalizer();
    let event = routed(&mut normalizer, worker, store(&[501, 502], "CPU"));
    let chain = routing_chain(&event);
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
    assert_eq!(native(&indexer, source, &chain).unwrap(), [1501, 1502]);
    let restored = replay(indexer.dump_events().await.unwrap(), 2, |event| {
        assert_eq!(event.state_source, Some(owner));
        assert!(event.block_id_mapping.is_some());
    })
    .await;
    assert_eq!(native(&restored, source, &chain).unwrap(), [1501, 1502]);

    let remote = WorkerWithDpRank::new(14, 0);
    let event = routed(&mut normalizer, remote, store(&[901, 902], "CPU"));
    apply(&restored, event).await;
    let event = routed(&mut normalizer, remote, on(removed(&[901]), "CPU"));
    apply(&restored, event).await;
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
    let event = routed(&mut normalizer, remote, on(removed(&[902]), "CPU"));
    apply(&restored, event).await;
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
            .map(|_| ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 2, BLOCK as u32))
            .collect();
        let branch = BranchShardedIndexer::new(shards, depth, BLOCK as u32);
        let worker = WorkerWithDpRank::new(17, 1);
        let mut normalizer = sglang_mm_normalizer();
        let first = routed(&mut normalizer, worker, store(&[701, 702], "GPU"));
        let hashes = local_hashes(&first);
        branch.apply_event(first).await;
        branch
            .apply_event(routed(&mut normalizer, worker, store(&[801, 802], "GPU")))
            .await;
        let remove = routed(&mut normalizer, worker, on(removed(&[701, 702]), "GPU"));
        assert!(is_noop(&remove));
        branch.apply_event(remove).await;

        let restored = replay(branch.dump_events().await.unwrap(), 2, |event| {
            assert!(event.block_id_mapping.is_some());
        })
        .await;
        let chain = &transfer_chain(&restored, &hashes).await;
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
    let index = create_indexer(BLOCK as u32, threads);
    let canonical = WorkerWithDpRank::new(1, 0);
    let legacy = WorkerWithDpRank::new(2, 0);
    let mut translated = sglang_mm_normalizer();
    let first = routed(&mut translated, canonical, store(&[201, 202], medium));
    let hashes = local_hashes(&first);
    apply(&index, first).await;
    let event = routed(
        &mut ZmqEventNormalizer::new(BLOCK as u32),
        legacy,
        store(&[601, 602], medium),
    );
    apply(&index, event).await;

    let chain = &transfer_chain(&index, &hashes).await;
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
    let independent = on(
        stored(None, &[block(701, text(900)), block(702, text(1000))]),
        medium,
    );
    let event = routed(
        &mut ZmqEventNormalizer::new(BLOCK as u32),
        legacy,
        independent,
    );
    apply(&index, event).await;
    let dump = index.dump_events().await.unwrap();
    assert!(!dump.is_empty());
    let peer = replay(dump, threads, |_| {}).await;
    assert_eq!(native(&peer, legacy, chain), None);
}
