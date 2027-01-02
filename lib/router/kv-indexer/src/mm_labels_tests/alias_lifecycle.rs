// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native-to-canonical aliases across workers, storage tiers, evictions,
//! clears, mapping capacity and parent continuations.

use std::sync::Arc;

use tokio_util::sync::CancellationToken;

use super::*;
use crate::{
    BranchShardedIndexer, ConcurrentRadixTreeCompressed, KvIndexer, KvIndexerInterface,
    KvIndexerMetrics, LowerTierContinuation, LowerTierIndexer, ThreadPoolIndexer,
};
use dynamo_kv_events::zmq_wire::{EventDedupFilter, EventDedupPolicy};

#[test]
fn unmapped_removals_and_dropped_stores_are_not_admitted() {
    for policy in [EventDedupPolicy::RefCounted, EventDedupPolicy::SetLike] {
        let mut normalizer = sglang_mm_normalizer().with_engine_mm_id_capacity(0);
        let mut dedup = EventDedupFilter::new();
        let wires = [
            removed(&[E_T]),
            stored(Some(E_T), &[block(E_IX, text(100))]),
            stored(None, &[block(E_T, text(100))]),
            removed(&[E_T, E_IX, E_KX]),
        ];
        for (i, wire) in wires.into_iter().enumerate() {
            let event = run(&mut normalizer, A, i as u64 + 1, wire);
            assert!(is_noop(&event), "case {i}");
            assert!(event.block_id_mapping.is_none(), "case {i}");
            assert!(dedup.admit(policy, event).is_none(), "case {i}");
        }
    }
}

#[test]
fn removals_translate_only_aliases_resident_on_the_reported_tier() {
    let mut normalizer = sglang_mm_normalizer();
    let first = run(
        &mut normalizer,
        A,
        1,
        stored(None, &[block(E_T, text(100))]),
    );
    let canonical = store_data(&first).unwrap().blocks[0].block_hash.0;
    let wrong_tier = run(&mut normalizer, A, 2, on(removed(&[E_T]), "CPU"));
    assert!(is_noop(&wrong_tier));
    assert!(wrong_tier.block_id_mapping.is_none());

    // An unlabeled image and its descendants never reached the index.
    run(
        &mut normalizer,
        A,
        3,
        stored(None, &[block(E_IX, image(IMAGE_X, BLOCK))]),
    );
    let mixed = run(&mut normalizer, A, 4, removed(&[E_IX, E_T, E_KX]));
    assert_eq!(removed_ids(&mixed), [canonical]);
    assert_eq!(
        mixed
            .block_id_mapping
            .unwrap()
            .removed
            .iter()
            .map(|id| id.0)
            .collect::<Vec<_>>(),
        [E_T]
    );
    let repeated = run(&mut normalizer, A, 5, removed(&[E_T]));
    assert!(is_noop(&repeated));
    assert!(repeated.block_id_mapping.is_none());
}

/// Canonical ids of `request(label)`, which do not depend on the image content.
fn request_ids(label: u64) -> Vec<u64> {
    block_ids(&run(&mut sglang_mm_normalizer(), A, 1, store_x(label)))
}

/// The same URL label with different image content on two workers, stored
/// under `salt` (`None`: unsalted) and evicted step by step. Another namespace
/// never matches.
async fn assert_alias_across_workers(
    index: impl KvIndexerInterface,
    salt: Option<Option<&str>>,
    name: &str,
) {
    let mut normalizer = sglang_mm_normalizer();
    let salted = |wire| match salt {
        Some(ns) => with_sglang_salts(wire, ns, ns),
        None => wire,
    };
    let tokens = [text(100), routing_pad(LABEL_U, BLOCK), text(300)];
    let query = request_hashes_in_namespace(&tokens, salt.flatten());
    let other = request_hashes_in_namespace(&tokens, Some("tenant-b"));
    let steps = [
        vec![(A, salted(store_x(LABEL_U))), (B, salted(store_y(LABEL_U)))],
        vec![(B, removed(&[E_IY, E_KY]))],
        vec![(A, removed(&[E_KX, E_IX]))],
        vec![(B, removed(&[E_T]))],
        vec![(A, removed(&[E_T]))],
    ];
    let mut event_id = 0;
    let mut observed = Vec::new();
    for step in steps {
        for (worker_id, wire) in step {
            event_id += 1;
            let event = run(&mut normalizer, worker_id, event_id, wire);
            index.apply_event(router_event(worker_id, &event)).await;
        }
        let _ = index.flush().await;
        let scores = index.find_matches(query.clone()).await.expect("query");
        observed.push(vec![score(&scores, A), score(&scores, B)]);
        let scores = index.find_matches(other.clone()).await.expect("query");
        assert_eq!(
            [score(&scores, A), score(&scores, B)],
            [0, 0],
            "{name} {salt:?}"
        );
    }
    let expected = [[3, 3], [3, 1], [1, 1], [1, 0], [0, 0]];
    assert_eq!(observed, expected, "{name} {salt:?}");
}

#[tokio::test]
async fn alias_across_workers_is_clean_in_every_index_and_namespace() {
    let engine_namespace = Some(Some(ENGINE_SALT_X));
    for salt in [None, Some(None), Some(Some(CALLER)), engine_namespace] {
        for depth in [1, 2] {
            let shards = (0..2)
                .map(|_| {
                    ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 2, BLOCK as u32)
                })
                .collect();
            let index = BranchShardedIndexer::new(shards, depth, BLOCK as u32);
            assert_alias_across_workers(index, salt, &format!("branch-sharded {depth}")).await;
        }
        let lower = ThreadPoolIndexer::new(LowerTierIndexer::new(), 4, BLOCK as u32);
        assert_alias_across_workers(lower, salt, "lower tier").await;
        let crtc = ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 4, BLOCK as u32);
        assert_alias_across_workers(crtc, salt, "CRTC").await;
        let metrics = Arc::new(KvIndexerMetrics::new_unregistered());
        let radix = KvIndexer::new(CancellationToken::new(), BLOCK as u32, metrics);
        assert_alias_across_workers(radix, salt, "radix tree").await;
    }
}

#[tokio::test]
async fn alias_on_one_worker_is_reference_counted() {
    let mut normalizer = sglang_mm_normalizer();
    let mut indexes = Indexes::new();
    let query = request(LABEL_U);

    let first = run(&mut normalizer, A, 1, store_x(LABEL_U));
    indexes.apply(A, &first).await;

    // The URL now serves image Y. SGLang reuses the cached text prefix and
    // stores only the new suffix under it.
    let second = run(
        &mut normalizer,
        A,
        2,
        stored(
            Some(E_T),
            &[
                block(E_IY, image(IMAGE_Y, BLOCK)).label(LABEL_U),
                block(E_KY, text(300)),
            ],
        ),
    );
    assert!(is_noop(&second), "already indexed under the same ids");
    let aliases = &second.block_id_mapping.as_ref().unwrap().stored;
    assert_eq!(
        aliases
            .iter()
            .map(|mapping| mapping.native.0)
            .collect::<Vec<_>>(),
        [E_IY, E_KY]
    );
    indexes.apply(A, &second).await;

    // Evicting image X keeps the entry: A still holds image Y under it.
    let evict_x = run(&mut normalizer, A, 3, removed(&[E_IX, E_KX]));
    assert!(removed_ids(&evict_x).is_empty());
    assert_eq!(
        evict_x
            .block_id_mapping
            .as_ref()
            .unwrap()
            .removed
            .iter()
            .map(|hash| hash.0)
            .collect::<Vec<_>>(),
        [E_IX, E_KX]
    );
    indexes.apply(A, &evict_x).await;
    assert_eq!(indexes.scores(&query, &[A]).await, vec![3]);

    // Evicting image Y removes it.
    let evict_y = run(&mut normalizer, A, 4, removed(&[E_IY, E_KY]));
    assert_eq!(removed_ids(&evict_y).len(), 2);
    indexes.apply(A, &evict_y).await;
    assert_eq!(indexes.scores(&query, &[A]).await, vec![1]);
}

/// The id map never evicts a live mapping. When it is full, a new multimodal
/// chain is excluded like an unmapped one, an existing text prefix still routes, and
/// it is mapped once capacity frees up.
#[test]
fn full_id_map_falls_back_to_exclusion_without_evicting() {
    let mut normalizer = sglang_mm_normalizer()
        .with_engine_mm_excluded_capacity(1 << 10)
        .with_engine_mm_id_capacity(4);
    let (u, v) = (request_ids(LABEL_U), request_ids(LABEL_V));
    let prefix = run(
        &mut normalizer,
        B,
        1,
        stored(None, &[block(E_T, text(100))]),
    );
    assert_eq!(block_ids(&prefix), u[..1]);

    // A's three blocks plus B's existing text prefix fill the map.
    let a = run(&mut normalizer, A, 1, store_x(LABEL_U));
    assert_eq!(block_ids(&a), u);

    // Y under V needs two more mappings; nothing reaches the index.
    let b = run(&mut normalizer, B, 2, store_y(LABEL_V));
    assert!(is_noop(&b));

    // A evicts its image, which frees capacity. B evicts the excluded blocks
    // (nothing reaches the index) and stores Y again: now it is mapped.
    let a_evict = run(&mut normalizer, A, 2, removed(&[E_IX, E_KX]));
    assert_eq!(removed_ids(&a_evict), u[1..]);
    let b_evict = run(&mut normalizer, B, 3, removed(&[E_IY, E_KY]));
    assert!(is_noop(&b_evict));
    let b_again = run(&mut normalizer, B, 4, store_y(LABEL_V));
    // B's text prefix is still mapped, so only the suffix is stored under it.
    let b_again = (parent_id(&b_again), block_ids(&b_again));
    assert_eq!(b_again, (Some(v[0]), v[1..].to_vec()));
}

/// A cached block can be stored again with a different label, or, since
/// SGLang's label registry is bounded, none. It keeps its first mapping, so its
/// eviction still reaches the index.
#[test]
fn restored_engine_block_keeps_the_first_mapping() {
    for label in [Some(LABEL_V), None] {
        let mut normalizer = sglang_mm_normalizer();
        let first = run(&mut normalizer, A, 1, store_x(LABEL_U));
        let u = block_ids(&first);
        let mut image_block = block(E_IX, image(IMAGE_X, BLOCK));
        if let Some(label) = label {
            image_block = image_block.label(label);
        }
        let again = stored(Some(E_T), &[image_block, block(E_KX, text(300))]);
        assert!(is_noop(&run(&mut normalizer, A, 2, again)), "{label:?}");
        let evict = run(&mut normalizer, A, 3, removed(&[E_KX, E_IX]));
        assert_eq!(removed_ids(&evict), [u[2], u[1]], "{label:?}");
    }
}

#[test]
fn cleared_releases_mapping_capacity() {
    let mut normalizer = sglang_mm_normalizer().with_engine_mm_id_capacity(3);
    let initial = run(&mut normalizer, A, 1, store_x(LABEL_U));
    assert_eq!(store_data(&initial).unwrap().blocks.len(), 3);
    let cleared = run(&mut normalizer, A, 2, cleared());
    assert!(matches!(cleared.event.data, KvCacheEventData::Cleared));
    let restored = run(&mut normalizer, A, 3, store_x(LABEL_V));
    assert_eq!(store_data(&restored).unwrap().blocks.len(), 3);
    let other = run(&mut normalizer, B, 1, store_y(LABEL_U));
    assert!(
        is_noop(&other),
        "all mappings, including text, consume capacity"
    );
}

#[test]
fn a_tier_scoped_clear_keeps_the_other_tier_s_mappings() {
    let mut normalizer = sglang_mm_normalizer();
    let image_store = |medium| {
        on(
            stored(None, &[block(E_IX, image(IMAGE_X, BLOCK)).label(LABEL_U)]),
            medium,
        )
    };
    let gpu = run(&mut normalizer, A, 1, image_store("GPU"));
    let routing_id = store_data(&gpu).unwrap().blocks[0].block_hash.0;
    run(&mut normalizer, A, 2, image_store("CPU_PINNED"));
    run(&mut normalizer, A, 3, on(cleared(), "GPU"));
    let evict = run(&mut normalizer, A, 4, on(removed(&[E_IX]), "CPU_PINNED"));
    assert_eq!(removed_ids(&evict), vec![routing_id]);
}

#[test]
fn storage_tier_replays_and_evictions_preserve_mapping_capacity() {
    for (first, second) in [("GPU", "CPU_PINNED"), ("CPU_PINNED", "GPU")] {
        let mut normalizer = sglang_mm_normalizer()
            .with_engine_mm_excluded_capacity(16)
            .with_engine_mm_id_capacity(2);
        let image_store = |medium, id, label| {
            on(
                stored(None, &[block(id, image(IMAGE_X, BLOCK)).label(label)]),
                medium,
            )
        };
        let gpu = run(&mut normalizer, A, 1, image_store("GPU", E_IX, LABEL_U));
        let routing_id = store_data(&gpu).unwrap().blocks[0].block_hash.0;
        let cpu = run(
            &mut normalizer,
            A,
            2,
            image_store("CPU_PINNED", E_IX, LABEL_U),
        );
        assert_eq!(store_data(&cpu).unwrap().blocks[0].block_hash.0, routing_id);

        let replay = run(
            &mut normalizer,
            A,
            3,
            image_store("CPU_PINNED", E_IX, LABEL_U),
        );
        assert!(is_noop(&replay));
        let unknown = run(&mut normalizer, A, 4, on(removed(&[E_IX]), "DISK"));
        assert!(is_noop(&unknown));
        assert!(unknown.block_id_mapping.is_none());
        let full = run(&mut normalizer, B, 1, image_store("GPU", E_IY, LABEL_V));
        assert!(is_noop(&full));

        let evict = run(&mut normalizer, A, 5, on(removed(&[E_IX]), first));
        assert_eq!(removed_ids(&evict), vec![routing_id]);
        let admitted = run(&mut normalizer, B, 2, image_store("GPU", E_IY, LABEL_V));
        assert!(store_data(&admitted).is_some());
        let evict = run(&mut normalizer, A, 6, on(removed(&[E_IX]), second));
        assert_eq!(removed_ids(&evict), vec![routing_id]);
        run(&mut normalizer, B, 3, cleared());
        let fresh_gpu = run(&mut normalizer, A, 7, image_store("GPU", E_IX, LABEL_V));
        let fresh_cpu = run(
            &mut normalizer,
            A,
            8,
            image_store("CPU_PINNED", E_IX, LABEL_V),
        );
        assert!(store_data(&fresh_gpu).is_some());
        assert!(store_data(&fresh_cpu).is_some());
        let full = run(&mut normalizer, B, 4, image_store("GPU", E_IY, LABEL_U));
        assert!(is_noop(&full));
    }
}

#[test]
fn unusable_second_tier_store_preserves_the_original_mapping() {
    for spans in [vec![], vec![(0, BLOCK as u32, LABEL_V)]] {
        let mut normalizer = sglang_mm_normalizer();
        let image_block = || block(E_IX, image(IMAGE_X, BLOCK));
        let gpu = run(
            &mut normalizer,
            A,
            1,
            stored(None, &[image_block().label(LABEL_U)]),
        );
        let routing_id = store_data(&gpu).unwrap().blocks[0].block_hash.0;
        let cpu = on(stored(None, &[image_block().spans(spans)]), "CPU_PINNED");
        assert!(is_noop(&run(&mut normalizer, A, 2, cpu)));
        let cpu_evict = run(&mut normalizer, A, 3, on(removed(&[E_IX]), "CPU_PINNED"));
        assert!(is_noop(&cpu_evict));
        let gpu_evict = run(&mut normalizer, A, 4, removed(&[E_IX]));
        assert_eq!(removed_ids(&gpu_evict), vec![routing_id]);
    }
}

#[test]
fn mapped_suffix_with_a_forgotten_parent_keeps_its_eviction_identity() {
    let mut normalizer = sglang_mm_normalizer();
    let original = run(&mut normalizer, A, 1, store_x(LABEL_U));
    let suffix_id = store_data(&original).unwrap().blocks[2].block_hash.0;
    run(&mut normalizer, A, 2, removed(&[E_IX]));
    let replay = run(
        &mut normalizer,
        A,
        3,
        stored(Some(E_IX), &[block(E_KX, text(300))]),
    );
    assert!(is_noop(&replay));
    let evict = run(&mut normalizer, A, 4, removed(&[E_KX]));
    assert_eq!(removed_ids(&evict), vec![suffix_id]);
}

#[test]
fn unknown_parent_chain_is_excluded_until_replayed_from_root() {
    let mut normalizer = sglang_mm_normalizer();
    let child = || stored(Some(E_T), &[block(E_IX, text(300))]);
    for (i, wire) in [
        child(),
        stored(Some(E_IX), &[block(E_KX, text(500))]),
        removed(&[E_IX, E_KX]),
    ]
    .into_iter()
    .enumerate()
    {
        assert!(is_noop(&run(&mut normalizer, A, i as u64 + 1, wire)));
    }

    let root = run(
        &mut normalizer,
        A,
        4,
        stored(None, &[block(E_T, text(100))]),
    );
    let replay = run(&mut normalizer, A, 5, child());
    let ids = [block_ids(&root), block_ids(&replay)].concat();
    let query = request_hashes(&[text(100), text(300)]);
    assert_eq!([local_hashes(&root), local_hashes(&replay)].concat(), query);
    assert_eq!(parent_id(&replay), Some(ids[0]));
    let evict = run(&mut normalizer, A, 6, removed(&[E_IX, E_T]));
    assert_eq!(removed_ids(&evict), [ids[1], ids[0]]);
}

#[tokio::test]
async fn host_continuation_uses_the_gpu_parents_routing_identity() {
    let mut normalizer = sglang_mm_normalizer();
    let mut indexes = Indexes::new();
    let lower = ThreadPoolIndexer::new(LowerTierIndexer::new(), 2, BLOCK as u32);
    let gpu = run(
        &mut normalizer,
        A,
        1,
        stored(
            None,
            &[
                block(E_T, text(100)),
                block(E_IX, image(IMAGE_X, BLOCK)).label(LABEL_U),
            ],
        ),
    );
    let image_id = store_data(&gpu).unwrap().blocks[1].block_hash;
    indexes.apply(A, &gpu).await;
    let query = request(LABEL_U);
    assert_eq!(indexes.scores(&query, &[A]).await, vec![2]);

    // Write-back can put a text suffix on CPU without its image parent.
    let host = run(
        &mut normalizer,
        A,
        2,
        on(stored(Some(E_IX), &[block(E_KX, text(300))]), "CPU_PINNED"),
    );
    lower
        .apply_event_and_wait(RouterEvent::with_storage_tier(
            A,
            host.event,
            StorageTier::HostPinned,
        ))
        .await
        .unwrap();
    let continuations =
        std::collections::HashMap::from([(worker(A), LowerTierContinuation::new(2, image_id))]);
    assert_eq!(
        lower
            .backend()
            .query_contiguous_hits(&query, &continuations)
            .get(&worker(A)),
        Some(&1)
    );

    let evict = run(&mut normalizer, A, 3, on(removed(&[E_KX]), "CPU_PINNED"));
    lower
        .apply_event_and_wait(RouterEvent::with_storage_tier(
            A,
            evict.event,
            StorageTier::HostPinned,
        ))
        .await
        .unwrap();
    assert_eq!(
        lower
            .backend()
            .query_contiguous_hits(&query, &continuations)
            .get(&worker(A))
            .copied()
            .unwrap_or(0),
        0
    );
    assert_eq!(indexes.scores(&query, &[A]).await, vec![2]);
}

#[test]
fn text_only_events_preserve_hashes_and_translate_evictions() {
    let mut labeled = sglang_mm_normalizer();
    let mut plain = ZmqEventNormalizer::new(BLOCK as u32);
    let wire = || stored(None, &[block(E_T, text(100)), block(E_KX, text(300))]);
    let with_flag = run(&mut labeled, A, 1, wire());
    let mut without_flag = run(&mut plain, A, 1, wire());
    let mapped = store_data(&with_flag).unwrap();
    assert_eq!(block_ids(&without_flag), vec![E_T, E_KX]);
    let KvCacheEventData::Stored(native) = &mut without_flag.event.data else {
        panic!("text store");
    };
    for (native, mapped) in native.blocks.iter_mut().zip(&mapped.blocks) {
        assert_ne!(native.block_hash, mapped.block_hash);
        native.block_hash = mapped.block_hash;
    }
    assert_eq!(
        with_flag.event, without_flag.event,
        "only external ids change"
    );
    let evict = run(&mut labeled, A, 2, removed(&[E_T, E_KX]));
    assert_eq!(removed_ids(&evict), block_ids(&with_flag));
}

/// A block excluded while unlabeled and later stored with its label is mapped
/// from then on: descendants attach to it and its eviction reaches the index.
#[test]
fn readmitted_block_is_mapped() {
    let u = request_ids(LABEL_U);
    for evict_after in [false, true] {
        let mut normalizer = sglang_mm_normalizer();
        let image_block = || block(E_IX, image(IMAGE_X, BLOCK));
        let unlabeled = stored(None, &[block(E_T, text(100)), image_block()]);
        assert_eq!(block_ids(&run(&mut normalizer, A, 1, unlabeled)), u[..1]);
        let labeled = run(
            &mut normalizer,
            A,
            2,
            stored(Some(E_T), &[image_block().label(LABEL_U)]),
        );
        assert_eq!(
            (parent_id(&labeled), block_ids(&labeled)),
            (Some(u[0]), u[1..2].to_vec())
        );

        if evict_after {
            let evict = run(&mut normalizer, A, 3, removed(&[E_IX]));
            assert_eq!(removed_ids(&evict), u[1..2]);
        } else {
            let child = stored(Some(E_IX), &[block(E_KX, text(300))]);
            let child = run(&mut normalizer, A, 3, child);
            assert_eq!(
                (parent_id(&child), block_ids(&child)),
                (Some(u[1]), u[2..].to_vec())
            );
        }
    }
}
