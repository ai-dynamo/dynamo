// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native-to-canonical aliases across workers, storage tiers, evictions,
//! clears, mapping capacity and parent continuations.

use super::*;
use dynamo_kv_events::zmq_wire::{EventDedupFilter, EventDedupPolicy};

#[test]
fn unmapped_removals_and_dropped_stores_are_not_admitted() {
    for policy in [EventDedupPolicy::RefCounted, EventDedupPolicy::SetLike] {
        let mut normalizer = sglang_mm_normalizer().with_engine_mm_id_capacity(0);
        let mut dedup = EventDedupFilter::new();
        let wires = [
            removed(&[E_T]),
            stored(Some(E_T), &[block(E_IX, text(100), vec![])]),
            stored(None, &[block(E_T, text(100), vec![])]),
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
        stored(None, &[block(E_T, text(100), vec![])]),
    );
    let canonical = store_data(&first).unwrap().blocks[0].block_hash.0;
    let wrong_tier = run(&mut normalizer, A, 2, removed_on(&[E_T], Some("CPU")));
    assert!(is_noop(&wrong_tier));
    assert!(wrong_tier.block_id_mapping.is_none());

    // An unlabeled image and its descendants never reached the index.
    run(
        &mut normalizer,
        A,
        3,
        stored(None, &[block(E_IX, image(IMAGE_X, BLOCK), vec![])]),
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

/// Cross-worker alias scenario on any interface-driven index. Returns the
/// [A, B] scores after both stores, after B evicts, and after A evicts.
async fn alias_across_workers_scores<I: KvIndexerInterface>(index: &I) -> Vec<Vec<u32>> {
    let mut normalizer = sglang_mm_normalizer();
    let query = request(LABEL_U);
    let steps = [
        vec![
            (A, image_request_store(IMAGE_X, LABEL_U, [E_T, E_IX, E_KX])),
            (B, image_request_store(IMAGE_Y, LABEL_U, [E_T, E_IY, E_KY])),
        ],
        vec![(B, removed(&[E_IY, E_KY]))],
        vec![(A, removed(&[E_IX, E_KX]))],
    ];
    let mut event_id = 0;
    let mut observed = Vec::new();
    for step in steps {
        for (worker_id, wire) in step {
            event_id += 1;
            let event = run(&mut normalizer, worker_id, event_id, wire);
            KvIndexerInterface::apply_event(index, router_event(worker_id, &event)).await;
        }
        let _ = KvIndexerInterface::flush(index).await;
        let scores = KvIndexerInterface::find_matches(index, query.clone())
            .await
            .expect("query");
        observed.push(vec![score(&scores, A), score(&scores, B)]);
    }
    observed
}

#[tokio::test]
async fn alias_across_workers_is_clean_in_branch_sharded_and_lower_tier_indexes() {
    let expected = vec![vec![3, 3], vec![3, 1], vec![1, 1]];
    for depth in [1, 2] {
        let shards = (0..2)
            .map(|_| ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 2, BLOCK as u32))
            .collect();
        let index = BranchShardedIndexer::new(shards, depth, BLOCK as u32);
        assert_eq!(
            alias_across_workers_scores(&index).await,
            expected,
            "branch-sharded depth {depth}"
        );
    }
    let lower = ThreadPoolIndexer::new(LowerTierIndexer::new(), 4, BLOCK as u32);
    assert_eq!(
        alias_across_workers_scores(&lower).await,
        expected,
        "lower tier"
    );
}

#[tokio::test]
async fn alias_across_workers_leaves_no_stale_entries() {
    let mut normalizer = sglang_mm_normalizer();
    let mut indexes = Indexes::new();
    let query = request(LABEL_U);

    // Same URL label, different image content on two workers.
    let a = run(
        &mut normalizer,
        A,
        1,
        image_request_store(IMAGE_X, LABEL_U, [E_T, E_IX, E_KX]),
    );
    let b = run(
        &mut normalizer,
        B,
        1,
        image_request_store(IMAGE_Y, LABEL_U, [E_T, E_IY, E_KY]),
    );
    indexes.apply(A, &a).await;
    indexes.apply(B, &b).await;
    assert_eq!(indexes.scores(&query, &[A, B]).await, vec![3, 3]);

    // B evicts its image and the text after it.
    let b_evict = run(&mut normalizer, B, 2, removed(&[E_IY, E_KY]));
    indexes.apply(B, &b_evict).await;
    assert_eq!(indexes.scores(&query, &[A, B]).await, vec![3, 1]);

    // A evicts too; only the shared text prefix remains on both.
    let a_evict = run(&mut normalizer, A, 2, removed(&[E_IX, E_KX]));
    indexes.apply(A, &a_evict).await;
    assert_eq!(indexes.scores(&query, &[A, B]).await, vec![1, 1]);
}

#[tokio::test]
async fn alias_on_one_worker_is_reference_counted() {
    let mut normalizer = sglang_mm_normalizer();
    let mut indexes = Indexes::new();
    let query = request(LABEL_U);

    let first = run(
        &mut normalizer,
        A,
        1,
        image_request_store(IMAGE_X, LABEL_U, [E_T, E_IX, E_KX]),
    );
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
                block(
                    E_IY,
                    image(IMAGE_Y, BLOCK),
                    vec![(0, BLOCK as u32, LABEL_U)],
                ),
                block(E_KY, text(300), vec![]),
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
#[tokio::test]
async fn full_id_map_falls_back_to_exclusion_without_evicting() {
    let mut normalizer = sglang_mm_normalizer()
        .with_engine_mm_excluded_capacity(1 << 10)
        .with_engine_mm_id_capacity(4);
    let mut indexes = Indexes::new();

    let prefix = run(
        &mut normalizer,
        B,
        1,
        stored(None, &[block(E_T, text(100), vec![])]),
    );
    indexes.apply(B, &prefix).await;

    // A's three blocks plus B's existing text prefix fill the map.
    let a = run(
        &mut normalizer,
        A,
        1,
        image_request_store(IMAGE_X, LABEL_U, [E_T, E_IX, E_KX]),
    );
    indexes.apply(A, &a).await;

    // Y under V needs two more mappings; its existing prefix stays indexed.
    let b = run(
        &mut normalizer,
        B,
        2,
        image_request_store(IMAGE_Y, LABEL_V, [E_T, E_IY, E_KY]),
    );
    assert!(is_noop(&b));
    indexes.apply(B, &b).await;
    assert_eq!(indexes.scores(&request(LABEL_U), &[A, B]).await, vec![3, 1]);
    assert_eq!(indexes.scores(&request(LABEL_V), &[A, B]).await, vec![1, 1]);

    // A evicts its image, which frees capacity. B evicts the excluded blocks
    // (nothing reaches the index) and stores Y again: now it is mapped.
    let a_evict = run(&mut normalizer, A, 2, removed(&[E_IX, E_KX]));
    indexes.apply(A, &a_evict).await;
    let b_evict = run(&mut normalizer, B, 3, removed(&[E_IY, E_KY]));
    assert!(is_noop(&b_evict));
    indexes.apply(B, &b_evict).await;
    let b_again = run(
        &mut normalizer,
        B,
        4,
        image_request_store(IMAGE_Y, LABEL_V, [E_T, E_IY, E_KY]),
    );
    indexes.apply(B, &b_again).await;
    assert_eq!(indexes.scores(&request(LABEL_V), &[A, B]).await, vec![1, 3]);
}

#[tokio::test]
async fn relabeled_engine_block_keeps_the_first_mapping() {
    let mut normalizer = sglang_mm_normalizer();
    let mut indexes = Indexes::new();
    let first = run(
        &mut normalizer,
        A,
        1,
        image_request_store(IMAGE_X, LABEL_U, [E_T, E_IX, E_KX]),
    );
    indexes.apply(A, &first).await;

    // The same engine block arrives again with a different label.
    let relabeled = run(
        &mut normalizer,
        A,
        2,
        stored(
            Some(E_T),
            &[block(
                E_IX,
                image(IMAGE_X, BLOCK),
                vec![(0, BLOCK as u32, LABEL_V)],
            )],
        ),
    );
    assert!(is_noop(&relabeled));
    assert_eq!(indexes.scores(&request(LABEL_U), &[A]).await, vec![3]);
    assert_eq!(indexes.scores(&request(LABEL_V), &[A]).await, vec![1]);

    // The first mapping still owns the block, so its eviction reaches the index.
    let evict = run(&mut normalizer, A, 3, removed(&[E_KX, E_IX]));
    indexes.apply(A, &evict).await;
    assert_eq!(indexes.scores(&request(LABEL_U), &[A]).await, vec![1]);
}

#[test]
fn cleared_releases_mapping_capacity() {
    let mut normalizer = sglang_mm_normalizer().with_engine_mm_id_capacity(3);
    let initial = run(
        &mut normalizer,
        A,
        1,
        image_request_store(IMAGE_X, LABEL_U, [E_T, E_IX, E_KX]),
    );
    assert_eq!(store_data(&initial).unwrap().blocks.len(), 3);
    let cleared = run(
        &mut normalizer,
        A,
        2,
        Wire::Cleared(WireCleared {
            kind: "AllBlocksCleared",
        }),
    );
    assert!(matches!(cleared.event.data, KvCacheEventData::Cleared));
    let restored = run(
        &mut normalizer,
        A,
        3,
        image_request_store(IMAGE_X, LABEL_V, [E_T, E_IX, E_KX]),
    );
    assert_eq!(store_data(&restored).unwrap().blocks.len(), 3);
    let other = run(
        &mut normalizer,
        B,
        1,
        image_request_store(IMAGE_Y, LABEL_U, [E_T, E_IY, E_KY]),
    );
    assert!(
        is_noop(&other),
        "all mappings, including text, consume capacity"
    );
}

#[test]
fn storage_tier_replays_and_evictions_preserve_mapping_capacity() {
    for (first, second) in [("GPU", "CPU_PINNED"), ("CPU_PINNED", "GPU")] {
        let mut normalizer = sglang_mm_normalizer()
            .with_engine_mm_excluded_capacity(16)
            .with_engine_mm_id_capacity(2);
        let image_store = |medium, id, label| {
            stored_on(
                None,
                &[block(
                    id,
                    image(IMAGE_X, BLOCK),
                    vec![(0, BLOCK as u32, label)],
                )],
                Some(medium),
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
        let unknown = run(&mut normalizer, A, 4, removed_on(&[E_IX], Some("DISK")));
        assert!(is_noop(&unknown));
        assert!(unknown.block_id_mapping.is_none());
        let full = run(&mut normalizer, B, 1, image_store("GPU", E_IY, LABEL_V));
        assert!(is_noop(&full));

        let evict = run(&mut normalizer, A, 5, removed_on(&[E_IX], Some(first)));
        assert_eq!(removed_ids(&evict), vec![routing_id]);
        let admitted = run(&mut normalizer, B, 2, image_store("GPU", E_IY, LABEL_V));
        assert!(store_data(&admitted).is_some());
        let evict = run(&mut normalizer, A, 6, removed_on(&[E_IX], Some(second)));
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
        let gpu = run(
            &mut normalizer,
            A,
            1,
            stored(
                None,
                &[block(
                    E_IX,
                    image(IMAGE_X, BLOCK),
                    vec![(0, BLOCK as u32, LABEL_U)],
                )],
            ),
        );
        let routing_id = store_data(&gpu).unwrap().blocks[0].block_hash.0;
        let cpu = run(
            &mut normalizer,
            A,
            2,
            stored_on(
                None,
                &[block(E_IX, image(IMAGE_X, BLOCK), spans)],
                Some("CPU_PINNED"),
            ),
        );
        assert!(is_noop(&cpu));
        let cpu_evict = run(
            &mut normalizer,
            A,
            3,
            removed_on(&[E_IX], Some("CPU_PINNED")),
        );
        assert!(is_noop(&cpu_evict));
        let gpu_evict = run(&mut normalizer, A, 4, removed(&[E_IX]));
        assert_eq!(removed_ids(&gpu_evict), vec![routing_id]);
    }
}

#[test]
fn mapped_suffix_with_a_forgotten_parent_keeps_its_eviction_identity() {
    let mut normalizer = sglang_mm_normalizer();
    let original = run(
        &mut normalizer,
        A,
        1,
        image_request_store(IMAGE_X, LABEL_U, [E_T, E_IX, E_KX]),
    );
    let suffix_id = store_data(&original).unwrap().blocks[2].block_hash.0;
    run(&mut normalizer, A, 2, removed(&[E_IX]));
    let replay = run(
        &mut normalizer,
        A,
        3,
        stored(Some(E_IX), &[block(E_KX, text(300), vec![])]),
    );
    assert!(is_noop(&replay));
    let evict = run(&mut normalizer, A, 4, removed(&[E_KX]));
    assert_eq!(removed_ids(&evict), vec![suffix_id]);
}

#[tokio::test]
async fn unknown_parent_chain_is_excluded_until_replayed_from_root() {
    let mut normalizer = sglang_mm_normalizer();
    let mut indexes = Indexes::new();
    let child = || stored(Some(E_T), &[block(E_IX, text(300), vec![])]);
    let query = request_hashes(&[text(100), text(300)]);
    for (i, wire) in [
        child(),
        stored(Some(E_IX), &[block(E_KX, text(500), vec![])]),
        removed(&[E_IX, E_KX]),
    ]
    .into_iter()
    .enumerate()
    {
        let event = run(&mut normalizer, A, i as u64 + 1, wire);
        assert!(is_noop(&event));
        indexes.apply(A, &event).await;
    }
    assert_eq!(indexes.scores(&query, &[A]).await, vec![0]);

    let root = run(
        &mut normalizer,
        A,
        4,
        stored(None, &[block(E_T, text(100), vec![])]),
    );
    indexes.apply(A, &root).await;
    let replay = run(&mut normalizer, A, 5, child());
    indexes.apply(A, &replay).await;
    assert_eq!(indexes.scores(&query, &[A]).await, vec![2]);
    let evict = run(&mut normalizer, A, 6, removed(&[E_IX, E_T]));
    indexes.apply(A, &evict).await;
    assert_eq!(indexes.scores(&query, &[A]).await, vec![0]);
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
                block(E_T, text(100), vec![]),
                block(
                    E_IX,
                    image(IMAGE_X, BLOCK),
                    vec![(0, BLOCK as u32, LABEL_U)],
                ),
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
        stored_on(
            Some(E_IX),
            &[block(E_KX, text(300), vec![])],
            Some("CPU_PINNED"),
        ),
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

    let evict = run(
        &mut normalizer,
        A,
        3,
        removed_on(&[E_KX], Some("CPU_PINNED")),
    );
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
    let wire = || {
        stored(
            None,
            &[
                block(E_T, text(100), vec![]),
                block(E_KX, text(300), vec![]),
            ],
        )
    };
    let with_flag = run(&mut labeled, A, 1, wire());
    let mut without_flag = run(&mut plain, A, 1, wire());
    let mapped = store_data(&with_flag).unwrap();
    let KvCacheEventData::Stored(native) = &mut without_flag.event.data else {
        panic!("text store");
    };
    assert_eq!(
        native
            .blocks
            .iter()
            .map(|block| block.block_hash.0)
            .collect::<Vec<_>>(),
        vec![E_T, E_KX]
    );
    for (native, mapped) in native.blocks.iter_mut().zip(&mapped.blocks) {
        assert_ne!(native.block_hash, mapped.block_hash);
        native.block_hash = mapped.block_hash;
    }
    assert_eq!(
        with_flag.event, without_flag.event,
        "only external ids change"
    );
    let evict = run(&mut labeled, A, 2, removed(&[E_T, E_KX]));
    assert_eq!(
        removed_ids(&evict),
        mapped
            .blocks
            .iter()
            .map(|block| block.block_hash.0)
            .collect::<Vec<_>>()
    );
}

/// SGLang's label registry is bounded, so a later store of a cached block can
/// arrive without its span. The block keeps its mapping: its eviction still
/// reaches the index.
#[tokio::test]
async fn restore_without_label_keeps_the_mapping_for_eviction() {
    let mut normalizer = sglang_mm_normalizer();
    let mut indexes = Indexes::new();
    let first = run(
        &mut normalizer,
        A,
        1,
        image_request_store(IMAGE_X, LABEL_U, [E_T, E_IX, E_KX]),
    );
    indexes.apply(A, &first).await;
    let unlabeled = run(
        &mut normalizer,
        A,
        2,
        stored(
            Some(E_T),
            &[
                block(E_IX, image(IMAGE_X, BLOCK), vec![]),
                block(E_KX, text(300), vec![]),
            ],
        ),
    );
    indexes.apply(A, &unlabeled).await;

    let evict = run(&mut normalizer, A, 3, removed(&[E_KX, E_IX]));
    indexes.apply(A, &evict).await;
    assert_eq!(indexes.scores(&request(LABEL_U), &[A]).await, vec![1]);
}

/// A block excluded while unlabeled and later stored with its label is mapped
/// from then on: descendants attach to it and its eviction reaches the index.
#[tokio::test]
async fn readmitted_block_is_mapped() {
    for evict_after in [false, true] {
        let mut normalizer = sglang_mm_normalizer();
        let mut indexes = Indexes::new();
        let unlabeled = run(
            &mut normalizer,
            A,
            1,
            stored(
                None,
                &[
                    block(E_T, text(100), vec![]),
                    block(E_IX, image(IMAGE_X, BLOCK), vec![]),
                ],
            ),
        );
        indexes.apply(A, &unlabeled).await;
        let labeled = run(
            &mut normalizer,
            A,
            2,
            stored(
                Some(E_T),
                &[block(
                    E_IX,
                    image(IMAGE_X, BLOCK),
                    vec![(0, BLOCK as u32, LABEL_U)],
                )],
            ),
        );
        indexes.apply(A, &labeled).await;

        if evict_after {
            let evict = run(&mut normalizer, A, 3, removed(&[E_IX]));
            indexes.apply(A, &evict).await;
            assert_eq!(indexes.scores(&request(LABEL_U), &[A]).await, vec![1]);
        } else {
            let child = run(
                &mut normalizer,
                A,
                3,
                stored(Some(E_IX), &[block(E_KX, text(300), vec![])]),
            );
            indexes.apply(A, &child).await;
            assert_eq!(indexes.scores(&request(LABEL_U), &[A]).await, vec![3]);
        }
    }
}
