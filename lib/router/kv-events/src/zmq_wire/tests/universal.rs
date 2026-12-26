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
        let raw = from_slice(&to_vec(&event).unwrap()).unwrap();
        let event = ZmqEventNormalizer::new(v.block_size)
            .with_image_token_id(Some(999))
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
