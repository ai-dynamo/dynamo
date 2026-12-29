// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Labeled spans become Dynamo's routing pads, and the indexed block hashes
//! match what the frontend computes for the same request.

use super::*;
use serde_json::json;

/// A named list of `(start, length, label)` spans for one block.
type SpanCase = (&'static str, Vec<(u32, u32, u64)>);

#[test]
fn engine_owned_unscoped_text_ignores_routing_spans() {
    for engine_owned in [false, true] {
        let mut normalizer =
            ZmqEventNormalizer::new(BLOCK as u32).with_engine_owned_mm_identity(engine_owned);
        let event = run(
            &mut normalizer,
            A,
            1,
            stored(
                None,
                &[block(E_T, text(100)).spans(vec![(0, BLOCK as u32, LABEL_U)])],
            ),
        );
        let actual = &store_data(&event).unwrap().blocks[0];
        assert_eq!(actual.block_hash.0, E_T);
        if engine_owned {
            assert_eq!(actual.tokens_hash, request_hashes(&[text(100)])[0]);
            assert!(actual.mm_extra_info.is_none());
        } else {
            assert!(
                actual.mm_extra_info.is_some(),
                "legacy metadata is retained"
            );
        }
    }
}

#[test]
fn single_span_matches_multiple_spans_across_block_sizes() {
    for size in [16, 128, 256] {
        for defect in [None, Some("text inside"), Some("uncovered media")] {
            let mut tokens = image(IMAGE_X, size);
            tokens[0] = 42;
            tokens[size - 1] = 43;
            match defect {
                Some("text inside") => tokens[3] = 44,
                Some("uncovered media") => tokens[0] = IMAGE_X[0],
                _ => {}
            }
            let spans = [
                json!([[1, size - 2, format!("{LABEL_U:016x}")]]),
                json!([
                    [1, size / 2 - 1, format!("{LABEL_U:016x}")],
                    [size / 2, size / 2 - 1, format!("{LABEL_U:016x}")]
                ]),
            ];
            let events = spans.map(|spans| {
                let mut normalizer = ZmqEventNormalizer::new(size as u32)
                    .with_engine_owned_mm_identity(true)
                    .with_mm_request_cache_scope(true);
                run(
                    &mut normalizer,
                    A,
                    1,
                    json!({
                        "type": "BlockStored", "block_hashes": [E_IX],
                        "parent_block_hash": null, "token_ids": tokens,
                        "block_size": size, "lora_id": null,
                        "mm_routing_spans": [spans],
                    }),
                )
            });
            assert_eq!(
                events[0].event.data, events[1].event.data,
                "{size}, {defect:?}"
            );
            assert_eq!(store_data(&events[0]).is_some(), defect.is_none());
        }
    }
}

#[test]
fn invalid_or_overflowing_labels_leave_media_unmapped() {
    for label in ["not-a-hash", "10000000000000000"] {
        let mut normalizer = sglang_mm_normalizer();
        let mut wire = store_x(LABEL_U);
        wire["mm_routing_spans"][1][0][2] = label.into();
        let event = run(&mut normalizer, A, 1, wire);
        let store = store_data(&event).expect("text prefix survives an unusable label");
        assert_eq!(store.blocks.len(), 1, "{label}");
        assert_eq!(store.blocks[0].tokens_hash, request(LABEL_U)[0]);
        let evict = run(&mut normalizer, A, 2, removed(&[E_IX, E_KX]));
        assert!(is_noop(&evict), "{label}");
    }
}

#[test]
fn labeled_image_block_hashes_match_the_request_side() {
    let mut normalizer = sglang_mm_normalizer();
    let event = run(&mut normalizer, A, 1, store_x(LABEL_U));
    let local = local_hashes(&event);
    assert_eq!(local, request(LABEL_U));

    // Text prefixes also need canonical ids: SGLang salts every native id.
    let ids = block_ids(&event);
    assert_ne!(ids[0], E_T);
    let d_image = compute_next_seq_hash(ids[0], local[1]);
    let d_after = compute_next_seq_hash(d_image, local[2]);
    assert_eq!(ids, vec![ids[0], d_image, d_after]);
    assert_eq!(store_data(&event).unwrap().parent_hash, None);
}

#[test]
fn same_label_on_different_images_gets_the_same_ids() {
    let mut normalizer = sglang_mm_normalizer();
    let on_a = run(&mut normalizer, A, 1, store_x(LABEL_U));
    let on_b = run(&mut normalizer, B, 1, store_y(LABEL_U));
    assert_eq!(block_ids(&on_a), block_ids(&on_b));
}

#[test]
fn partial_and_multiple_items_per_block_are_rewritten() {
    let mut normalizer = sglang_mm_normalizer();
    // Block 0: 10 text tokens, then the first 6 tokens of image U.
    // Block 1: the last 10 tokens of image U, then 6 tokens of image V.
    let mut block0 = text(100)[..10].to_vec();
    block0.extend(image(IMAGE_X, 6));
    let mut block1 = image(IMAGE_X, 16)[6..].to_vec();
    block1.extend(image(IMAGE_Y, 6));
    let event = run(
        &mut normalizer,
        A,
        1,
        stored(
            None,
            &[
                block(E_IX, block0).spans(vec![(10, 6, LABEL_U)]),
                block(E_KX, block1).spans(vec![(0, 10, LABEL_U), (10, 6, LABEL_V)]),
            ],
        ),
    );
    let mut routing0 = text(100)[..10].to_vec();
    routing0.extend(routing_pad(LABEL_U, 6));
    let mut routing1 = routing_pad(LABEL_U, 10);
    routing1.extend(routing_pad(LABEL_V, 6));
    assert_eq!(local_hashes(&event), request_hashes(&[routing0, routing1]));
}

#[test]
fn invalid_spans_fail_closed() {
    let cases: Vec<SpanCase> = vec![
        ("out of bounds", vec![(10, 10, LABEL_U)]),
        ("overlapping", vec![(0, 10, LABEL_U), (5, 11, LABEL_V)]),
        ("covers text", vec![(0, BLOCK as u32, LABEL_U)]),
    ];
    for (name, spans) in cases {
        let mut normalizer = sglang_mm_normalizer();
        let tokens = if name == "covers text" {
            let mut tokens = image(IMAGE_X, BLOCK);
            tokens[3] = 42;
            tokens
        } else {
            image(IMAGE_X, BLOCK)
        };
        let event = run(
            &mut normalizer,
            A,
            1,
            stored(
                None,
                &[block(E_T, text(100)), block(E_IX, tokens).spans(spans)],
            ),
        );
        assert_eq!(store_data(&event).unwrap().blocks.len(), 1, "{name}");
    }
}
