// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Caller-namespace scope: text shared across media sets, extended media
//! chains, and stores under SGLang's internal salt.

use super::*;

/// Engine id of a third image block, following E_IX.
const E_D: u64 = 0x1a6e_0000_0000_00c1;

fn salted(parent: Option<u64>, blocks: &[Block]) -> Value {
    with_sglang_salts(stored(parent, blocks), Some(CALLER), Some(CALLER))
}

fn text_block(id: u64) -> Block {
    block(id, text(100))
}

fn image_block(id: u64, values: [u64; 4], label: u64) -> Block {
    block(id, image(values, BLOCK)).label(label)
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
    assert_eq!(local_hashes(&with_u), query_u);
    assert_eq!(local_hashes(&with_v), query_v);
    assert_eq!(ids_u[1], compute_next_seq_hash(ids_u[0], query_u[1]));

    // One engine reports [T][B] after [T][A] as a continuation of T.
    let continuation = run(
        &mut normalizer,
        A,
        2,
        salted(Some(E_T), &[image_block(E_IY, IMAGE_Y, LABEL_V)]),
    );
    assert_eq!(parent_id(&continuation), Some(ids_u[0]));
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
    assert_eq!(parent_id(&d), Some(ids_ta[1]));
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

/// kv-events covers the request-scoped source on every tier; an engine-owned
/// source without request scope filters the same stores.
#[test]
fn sglang_internal_media_namespace_is_filtered_without_request_scope() {
    let former_frontend_scope = format!("dynamo-sglang-mm-v1:{}", "1".repeat(64));
    let blocks = [text_block(E_T), image_block(E_IX, IMAGE_X, LABEL_U)];
    for caller in [None, Some(CALLER), Some(former_frontend_scope.as_str())] {
        let mut normalizer =
            ZmqEventNormalizer::new(BLOCK as u32).with_engine_owned_mm_identity(true);
        let wire = with_sglang_salts(stored(None, &blocks), Some(ENGINE_SALT_X), caller);
        assert!(
            matches!(
                normalizer.preprocess_with_reason(decode_one(wire), worker(A)),
                Err(dynamo_kv_events::zmq_wire::ZmqEventFilterReason::UnscopedMultimodalRequest)
            ),
            "{caller:?}"
        );
    }
}
