// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_kv_hashing::multimodal::hash_mm_identifier;
use dynamo_kv_hashing::routing::compute_seq_hash_for_block;
use dynamo_kv_hashing::{Request, RequestMmObjectInfo};
use serde::Deserialize;
use serde_json::json;

use super::*;

#[derive(Deserialize)]
struct Image {
    identity: String,
    offset: usize,
    length: usize,
}

#[derive(Deserialize)]
struct Vector {
    name: String,
    block_size: u32,
    tokens: Vec<u32>,
    media: Vec<Image>,
    salt: Option<String>,
    universal: Vec<(u64, u64)>,
}

/// vLLM reports the image's start relative to each block. Adjacent images
/// can have identical placeholder tokens and a continuation starts at a
/// negative offset, so counting token runs alone loses both boundaries.
#[test]
fn vllm_image_events_match_universal_requests() {
    let vectors: Vec<Vector> = serde_json::from_str(include_str!(
        "../../../../kv-hashing/tests/media_block_hashes.json"
    ))
    .unwrap();
    assert!(!vectors.is_empty());
    for v in vectors {
        let size = v.block_size as usize;
        let runs = v
            .media
            .iter()
            .map(|image| RequestMmObjectInfo {
                mm_hash: hash_mm_identifier(&image.identity).unwrap(),
                offset: image.offset,
                length: image.length,
            })
            .collect();
        let request = Request::builder()
            .tokens(v.tokens.as_slice())
            .salt(v.salt.clone())
            .mm_info(runs)
            .build()
            .unwrap();
        let blocks = request.into_blocks(v.block_size).unwrap();
        let pairs: Vec<_> = blocks
            .iter()
            .map(|b| (b.block_hash, b.sequence_hash()))
            .collect();
        assert_eq!(pairs, v.universal, "{} request", v.name);

        let mut extra_keys = Vec::new();
        for i in 0..blocks.len() {
            let start = i * size;
            let mut keys = Vec::new();
            for image in &v.media {
                if image.offset < start + size && image.offset + image.length > start {
                    keys.push(json!([image.identity, image.offset as i64 - start as i64]));
                }
            }
            if i == 0
                && let Some(salt) = &v.salt
            {
                keys.push(json!(format!("dynamo-cache-salt:{salt}")));
            }
            extra_keys.push((!keys.is_empty()).then_some(keys));
        }
        let ids: Vec<_> = (1..=blocks.len()).collect();
        let event = json!([
            "BlockStored",
            ids,
            null,
            &v.tokens[..blocks.len() * size],
            size,
            null,
            "GPU",
            null,
            extra_keys
        ]);
        let raw: RawKvEvent = from_slice(&to_vec(&event).unwrap()).unwrap();
        let event = ZmqEventNormalizer::new(v.block_size)
            .with_universal_image_token_id(Some(IMAGE))
            .normalize(raw, 1, WorkerWithDpRank::new(7, 0))
            .unwrap();
        let KvCacheEventData::Stored(stored) = event.event.data else {
            panic!("{} missing store", v.name)
        };
        let local: Vec<_> = stored.blocks.iter().map(|b| b.tokens_hash).collect();
        let chain = compute_seq_hash_for_block(&local);
        let pairs: Vec<_> = local.iter().map(|b| b.0).zip(chain).collect();
        assert_eq!(pairs, v.universal, "{} event", v.name);
    }
}

const ID: &str = "0123456789abcdef00112233445566778899aabbccddeeff1020304050607080";
const HASH: u64 = 0x0123_4567_89ab_cdef;
const IMAGE: u32 = 999;

/// A named map can contain only the middle or end of an image. No prior
/// event, model state or earlier block in this batch supplies the first row.
#[test]
fn continuation_can_start_a_store() {
    let raw = vllm_store(json!({
        "block_hashes": [73],
        "parent_block_hash": 72,
        "token_ids": [IMAGE, IMAGE, IMAGE, 9],
        "block_size": 4,
        "extra_keys": [[[ID, -4], [ID, 2]]],
        "lora_name": "adapter",
        "cache_salt": "tenant",
    }));
    let request = Request::builder()
        .tokens(vec![IMAGE, IMAGE, IMAGE, IMAGE, IMAGE, IMAGE, IMAGE, 9])
        .mm_info(vec![
            RequestMmObjectInfo {
                mm_hash: HASH,
                offset: 0,
                length: 6,
            },
            RequestMmObjectInfo {
                mm_hash: HASH,
                offset: 6,
                length: 1,
            },
        ])
        .salt("tenant".to_string())
        .lora_name("adapter".to_string())
        .build()
        .unwrap();
    let stored = store(raw, Some(IMAGE));
    assert_eq!(stored.parent_hash, Some(ExternalSequenceBlockHash(72)));
    assert_eq!(stored.blocks[0].block_hash, ExternalSequenceBlockHash(73));
    assert_eq!(
        stored.blocks[0].tokens_hash.0,
        request.block_hashes(4).unwrap()[1]
    );
}

fn store(raw: RawKvEvent, id: Option<u32>) -> crate::event::KvCacheStoreData {
    let event = ZmqEventNormalizer::new(4)
        .with_universal_image_token_id(id)
        .normalize(raw, 1, WorkerWithDpRank::new(7, 0))
        .unwrap();
    let KvCacheEventData::Stored(stored) = event.event.data else {
        panic!("expected store")
    };
    stored
}

fn image_store(keys: serde_json::Value) -> RawKvEvent {
    vllm_store(json!({
        "block_hashes": [70],
        "block_size": 4,
        "token_ids": [1, IMAGE, IMAGE, 4],
        "extra_keys": [keys],
    }))
}

#[test]
fn legacy_image_deployments_keep_the_padded_request_hash() {
    use dynamo_kv_hashing::multimodal::{mark_mm_hash_for_extra_key, pad_value_for_mm_hash};

    let pad = pad_value_for_mm_hash(HASH);
    let expected = compute_block_hash_for_seq(&[1, pad, pad, 4], 4, BlockHashOptions::default())[0];
    let marker = mark_mm_hash_for_extra_key(HASH);
    let wide = 1_u64 << 61;
    let sglang = vllm_store(json!({
        "block_hashes": [70], "block_size": 4,
        "token_ids": [1, wide, wide, 4],
        "mm_routing_spans": [[[1, 2, "0123456789abcdef"]]],
        "request_cache_salt": null,
    }));
    let trt = vllm_store(json!({
        "block_hashes": [70], "block_size": 4,
        "token_ids": [1, ID, 1001, 4],
        "mm_keys": [[{"hash": ID, "uuid": "dynamo-image-v1:0123456789abcdef"}]],
        "trtllm_image_routing": {"version": 1, "token_id_offset": 1000},
    }));
    for (name, mut normalizer, raw) in [
        (
            "vLLM",
            ZmqEventNormalizer::new(4).with_image_token_id(Some(IMAGE)),
            image_store(json!([[marker, 1]])),
        ),
        (
            "SGLang",
            ZmqEventNormalizer::new(4)
                .with_engine_owned_mm_identity(true)
                .with_mm_request_cache_scope(true),
            sglang,
        ),
        ("TensorRT-LLM", ZmqEventNormalizer::new(4), trt),
    ] {
        let event = normalizer
            .normalize(raw, 1, WorkerWithDpRank::new(7, 0))
            .unwrap();
        let KvCacheEventData::Stored(stored) = event.event.data else {
            panic!("{name}: expected store")
        };
        assert_eq!(stored.blocks[0].tokens_hash, expected, "{name}");
    }
}

#[test]
fn only_an_opted_in_source_with_all_unmarked_lowercase_pairs_changes_hashes() {
    use dynamo_kv_hashing::multimodal::mark_mm_hash_for_extra_key;

    let plain =
        compute_block_hash_for_seq(&[1, IMAGE, IMAGE, 4], 4, BlockHashOptions::default())[0];
    let paired = image_store(json!([[ID, 1]]));
    assert_eq!(store(paired.clone(), None).blocks[0].tokens_hash, plain);
    assert_ne!(store(paired, Some(IMAGE)).blocks[0].tokens_hash, plain);

    let marker = mark_mm_hash_for_extra_key(HASH);
    for keys in [
        json!([[marker, 1]]),
        json!([[format!("uuid:{marker}"), 1]]),
        json!([[format!("uuid:{ID}"), 1]]),
        json!([[format!("content:{ID}"), 1]]),
        json!([[ID.to_uppercase(), 1]]),
        json!([[&ID[..63], 1]]),
        json!([[format!("{}z", &ID[..63]), 1]]),
        json!([[ID, 1], ["unknown", 2]]),
        json!([[ID, 1], [marker, 2]]),
        json!([[ID, 1], "unknown-key"]),
        json!([[ID, 0], ["unknown", 2]]),
        json!([ID]),
    ] {
        let raw = image_store(keys.clone());
        let legacy = store(raw.clone(), None);
        let opted_in = store(raw, Some(IMAGE));
        assert_eq!(opted_in.blocks, legacy.blocks, "{keys}");
    }
}

/// A marker in one block must not change how the next block's pairs
/// are read. Only a block with an unmapped bare key folds.
#[test]
fn image_keys_are_classified_per_block_in_one_store() {
    use dynamo_kv_hashing::multimodal::mark_mm_hash_for_extra_key;

    let tokens = [1, IMAGE, IMAGE, 4];
    let marker = mark_mm_hash_for_extra_key(HASH);
    let raw = vllm_store(json!({
        "block_hashes": [70, 71, 72, 73],
        "block_size": 4,
        "token_ids": tokens.repeat(4),
        "extra_keys": [[[marker, 1]], [[ID, 1]], [["unknown", 1]], [[ID, 1], "unknown"]],
    }));
    let legacy = store(raw.clone(), None);
    let blocks = store(raw, Some(IMAGE)).blocks;
    let plain = compute_block_hash_for_seq(&tokens, 4, BlockHashOptions::default())[0];
    let universal = Request::builder()
        .tokens(tokens.as_slice())
        .mm_info(vec![RequestMmObjectInfo {
            mm_hash: HASH,
            offset: 1,
            length: 2,
        }])
        .build()
        .unwrap()
        .block_hashes(4)
        .unwrap()[0];
    assert_eq!(blocks[0], legacy.blocks[0]);
    assert_eq!(blocks[1].tokens_hash.0, universal);
    assert_eq!(blocks[2].tokens_hash, plain);
    assert_eq!(
        blocks[3].tokens_hash,
        extra_keys::fold_block_hash(plain, 73)
    );
}

#[test]
fn framing_and_eagle_fold_only_the_image_block() {
    for (offset, lookahead) in [(0, None), (1, Some(json!([[1], [5]])))] {
        let raw = vllm_store(json!({
            "block_hashes": [70, 71],
            "block_size": 4,
            "token_ids": [5, 6, 7, 8, 1, IMAGE, IMAGE, 4],
            "extra_keys": [null, [[ID, offset]]],
            "lookahead_token_ids": lookahead,
        }));
        let legacy = store(raw.clone(), None);
        let opted_in = store(raw, Some(IMAGE));
        assert_eq!(opted_in.blocks[0], legacy.blocks[0]);
        let expected = extra_keys::fold_block_hash(legacy.blocks[1].tokens_hash, 71);
        assert_eq!(opted_in.blocks[1].tokens_hash, expected);
    }
}

#[test]
fn invalid_image_runs_fold_without_narrowing_offsets_or_reordering() {
    for (first, keys) in [
        (IMAGE, json!([[ID, 4]])),
        (IMAGE, json!([[ID, 1], [ID, 1]])),
        (IMAGE, json!([[ID, 2], [ID, 1]])),
        (IMAGE, json!([[ID, -2], [ID, -1]])),
        (1, json!([[ID, -1]])),
        (IMAGE, json!([[ID, -(u32::MAX as i64)]])),
        (IMAGE, json!([[ID, i64::MIN]])),
        (IMAGE, json!([[ID, u64::MAX]])),
    ] {
        let raw = vllm_store(json!({
            "block_hashes": [70], "block_size": 4,
            "token_ids": [first, IMAGE, IMAGE, 4],
            "extra_keys": [keys],
        }));
        let plain = store(raw.clone(), None).blocks[0].tokens_hash;
        let expected = extra_keys::fold_block_hash(plain, 70);
        assert_eq!(
            store(raw, Some(IMAGE)).blocks[0].tokens_hash,
            expected,
            "{keys}"
        );
    }
}
