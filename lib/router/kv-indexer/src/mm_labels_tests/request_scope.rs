// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Caller-namespace scope: text shared across media sets, extended media
//! chains, and stores under SGLang's internal salt.

use super::*;

fn with_sglang_salts(wire: Wire, engine: Option<&str>, caller: Option<&str>) -> Wire {
    let Wire::Stored(mut store) = wire else {
        unreachable!("salts belong to stores");
    };
    store.cache_salt = engine.map(str::to_owned);
    store.request_cache_salt = Some(caller.map(str::to_owned));
    Wire::Stored(store)
}

/// The caller's salt; SGLang caches multimodal requests under it.
const CALLER: &str = "tenant-a";
/// Engine id of a third image block, following E_IX.
const E_D: u64 = 0x1a6e_0000_0000_00c1;

fn block_ids(event: &PlacementEvent) -> Vec<u64> {
    store_data(event)
        .expect("store published")
        .blocks
        .iter()
        .map(|block| block.block_hash.0)
        .collect()
}

fn salted(parent: Option<u64>, blocks: &[Block]) -> Wire {
    with_sglang_salts(stored(parent, blocks), Some(CALLER), Some(CALLER))
}

fn text_block(id: u64) -> Block {
    block(id, text(100), vec![])
}

fn image_block(id: u64, values: [u64; 4], label: u64) -> Block {
    block(id, image(values, BLOCK), vec![(0, BLOCK as u32, label)])
}

#[tokio::test]
async fn caller_namespace_shares_text_across_media_sets() {
    let mut normalizer = sglang_mm_normalizer();
    let mut indexes = Indexes::new();
    let with_u = run(
        &mut normalizer,
        A,
        1,
        salted(
            None,
            &[text_block(E_T), image_block(E_IX, IMAGE_X, LABEL_U)],
        ),
    );
    let with_v = run(
        &mut normalizer,
        B,
        1,
        salted(
            None,
            &[text_block(E_T), image_block(E_IY, IMAGE_Y, LABEL_V)],
        ),
    );
    let (ids_u, ids_v) = (block_ids(&with_u), block_ids(&with_v));
    assert_eq!(ids_u[0], ids_v[0], "text before media shares its id");
    assert_ne!(ids_u[1], ids_v[1], "different media get different ids");

    let query_u =
        request_hashes_in_namespace(&[text(100), routing_pad(LABEL_U, BLOCK)], Some(CALLER));
    let query_v =
        request_hashes_in_namespace(&[text(100), routing_pad(LABEL_V, BLOCK)], Some(CALLER));
    let local = |event: &PlacementEvent| -> Vec<LocalBlockHash> {
        store_data(event)
            .unwrap()
            .blocks
            .iter()
            .map(|block| block.tokens_hash)
            .collect()
    };
    assert_eq!(local(&with_u), query_u);
    assert_eq!(local(&with_v), query_v);
    assert_eq!(ids_u[1], compute_next_seq_hash(ids_u[0], query_u[1]));

    // One engine reports [T][B] after [T][A] as a continuation of T.
    let continuation = run(
        &mut normalizer,
        A,
        2,
        salted(Some(E_T), &[image_block(E_IY, IMAGE_Y, LABEL_V)]),
    );
    assert_eq!(
        store_data(&continuation)
            .unwrap()
            .parent_hash
            .map(|id| id.0),
        Some(ids_u[0])
    );
    assert_eq!(block_ids(&continuation), [ids_v[1]]);

    indexes.apply(A, &with_u).await;
    indexes.apply(B, &with_v).await;
    assert_eq!(indexes.scores(&query_u, &[A, B]).await, vec![2, 1]);
    assert_eq!(indexes.scores(&query_v, &[A, B]).await, vec![1, 2]);
    let other = request_hashes_in_namespace(&[text(100)], Some("tenant-b"));
    assert_eq!(indexes.scores(&other, &[A, B]).await, vec![0, 0]);
}

#[tokio::test]
async fn extended_media_chain_reuses_the_shorter_requests_ids() {
    let mut normalizer = sglang_mm_normalizer();
    let mut indexes = Indexes::new();
    let ta = run(
        &mut normalizer,
        A,
        1,
        salted(
            None,
            &[text_block(E_T), image_block(E_IX, IMAGE_X, LABEL_U)],
        ),
    );
    let ids_ta = block_ids(&ta);
    let tad_tokens = [
        text(100),
        routing_pad(LABEL_U, BLOCK),
        routing_pad(LABEL_V, BLOCK),
    ];
    let query_tad = request_hashes_in_namespace(&tad_tokens, Some(CALLER));
    let d_id = compute_next_seq_hash(ids_ta[1], query_tad[2]);

    // The engine reports D under the [T][A] chain it already holds.
    let d = run(
        &mut normalizer,
        A,
        2,
        salted(Some(E_IX), &[image_block(E_D, IMAGE_Y, LABEL_V)]),
    );
    assert_eq!(
        store_data(&d).unwrap().parent_hash.map(|id| id.0),
        Some(ids_ta[1])
    );
    assert_eq!(block_ids(&d), [d_id]);

    // Another worker stores the whole [T][A][D] chain from the root.
    let tad = run(
        &mut normalizer,
        B,
        1,
        salted(
            None,
            &[
                text_block(E_T),
                image_block(E_IX, IMAGE_X, LABEL_U),
                image_block(E_D, IMAGE_Y, LABEL_V),
            ],
        ),
    );
    assert_eq!(block_ids(&tad), [ids_ta[0], ids_ta[1], d_id]);

    for (worker_id, event) in [(A, &ta), (A, &d), (B, &tad)] {
        indexes.apply(worker_id, event).await;
    }
    assert_eq!(indexes.scores(&query_tad, &[A, B]).await, vec![3, 3]);
    let query_ta = request_hashes_in_namespace(&tad_tokens[..2], Some(CALLER));
    assert_eq!(indexes.scores(&query_ta, &[A, B]).await, vec![2, 2]);
}

#[tokio::test]
async fn sglang_internal_media_namespace_is_filtered() {
    let former_frontend_scope = format!("dynamo-sglang-mm-v1:{}", "1".repeat(64));
    let blocks = [text_block(E_T), image_block(E_IX, IMAGE_X, LABEL_U)];
    for caller in [None, Some(CALLER), Some(former_frontend_scope.as_str())] {
        for mut normalizer in [
            sglang_mm_normalizer(),
            ZmqEventNormalizer::new(BLOCK as u32).with_engine_owned_mm_identity(true),
        ] {
            let raw = decode_one(with_sglang_salts(
                stored(None, &blocks),
                Some(ENGINE_SALT_X),
                caller,
            ));
            assert!(
                matches!(
                    normalizer.preprocess_with_reason(raw, worker(A)),
                    Err(
                        dynamo_kv_events::zmq_wire::ZmqEventFilterReason::UnscopedMultimodalRequest
                    )
                ),
                "{caller:?}"
            );
        }
    }
    // A caller whose salt is that namespace still matches it.
    let mut normalizer = sglang_mm_normalizer();
    let mut indexes = Indexes::new();
    let event = run(
        &mut normalizer,
        A,
        1,
        with_sglang_salts(
            stored(None, &blocks),
            Some(ENGINE_SALT_X),
            Some(ENGINE_SALT_X),
        ),
    );
    indexes.apply(A, &event).await;
    let query = request_hashes_in_namespace(
        &[text(100), routing_pad(LABEL_U, BLOCK)],
        Some(ENGINE_SALT_X),
    );
    assert_eq!(indexes.scores(&query, &[A]).await, vec![2]);
}

#[tokio::test]
async fn caller_namespace_image_aliases_route_and_evict_across_workers() {
    for caller in [None, Some(CALLER)] {
        let mut normalizer = sglang_mm_normalizer();
        let mut indexes = Indexes::new();
        let tokens = [text(100), routing_pad(LABEL_U, BLOCK), text(300)];
        let query = request_hashes_in_namespace(&tokens, caller);
        let other_namespace = request_hashes_in_namespace(&tokens, Some("tenant-b"));
        let first = run(
            &mut normalizer,
            A,
            1,
            with_sglang_salts(
                image_request_store(IMAGE_X, LABEL_U, [E_T, E_IX, E_KX]),
                caller,
                caller,
            ),
        );
        let second = run(
            &mut normalizer,
            B,
            1,
            with_sglang_salts(
                image_request_store(IMAGE_Y, LABEL_U, [E_T, E_IY, E_KY]),
                caller,
                caller,
            ),
        );
        indexes.apply(A, &first).await;
        indexes.apply(B, &second).await;
        assert_eq!(indexes.scores(&query, &[A, B]).await, vec![3, 3]);
        assert_eq!(indexes.scores(&other_namespace, &[A, B]).await, vec![0, 0]);
        let evict = run(&mut normalizer, B, 2, removed(&[E_KY, E_IY, E_T]));
        indexes.apply(B, &evict).await;
        assert_eq!(indexes.scores(&query, &[A, B]).await, vec![3, 0]);
        let evict = run(&mut normalizer, A, 2, removed(&[E_KX, E_IX, E_T]));
        indexes.apply(A, &evict).await;
        assert_eq!(indexes.scores(&query, &[A, B]).await, vec![0, 0]);
    }
}
