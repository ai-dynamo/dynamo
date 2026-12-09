// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang routing-label spans with Dynamo-owned multimodal block ids.
//!
//! Events are encoded the way SGLang publishes them (tagged msgpack maps) and
//! decoded with the production decoder, so these tests cover decoding,
//! normalization and indexing together.

use serde::Serialize;

use dynamo_kv_events::event::{KvCacheEventData, RouterEvent};
use dynamo_kv_events::placement::PlacementEvent;
use dynamo_kv_events::residency::StorageTier;
use dynamo_kv_events::zmq_wire::ZmqEventNormalizer;
use dynamo_kv_hashing::LocalBlockHash;
use dynamo_kv_hashing::routing::{
    BlockHashOptions, compute_block_hash_for_seq, compute_next_seq_hash,
};

use crate::{
    BranchShardedIndexer, ConcurrentRadixTreeCompressed, KvIndexerInterface, LowerTierContinuation,
    LowerTierIndexer, ThreadPoolIndexer,
};

use crate::mm_test_utils::*;
const A: u64 = 1;
const B: u64 = 2;

/// Routing labels: Dynamo's per-item hash, e.g. of an image URL.
const LABEL_U: u64 = 0x9e37_79b9_7f4a_7c15;
const LABEL_V: u64 = 0x0123_4567_89ab_cdef;
/// SGLang's internal media namespace for special cases such as sessions.
const ENGINE_SALT_X: &str =
    "sglang-mm-v1:0000000000000000000000000000000000000000000000000000000000000001";

/// SGLang pad values for two different images (four 62-bit values each).
const IMAGE_X: [u64; 4] = [
    1_102_202_002_673_214_419,
    2_808_702_701_737_579_037,
    2_713_072_869_372_394_503,
    2_713_360_236_592_209_549,
];
const IMAGE_Y: [u64; 4] = [
    3_100_000_000_000_000_011,
    3_100_000_000_000_000_013,
    3_100_000_000_000_000_017,
    3_100_000_000_000_000_019,
];

// Engine (SGLang) block ids. Text blocks are shared; image blocks differ per image.
const E_T: u64 = 0x7e57_0000_0000_0001;
const E_IX: u64 = 0x1a6e_0000_0000_00a1;
const E_KX: u64 = 0x1a6e_0000_0000_00a2;
const E_IY: u64 = 0x1a6e_0000_0000_00b1;
const E_KY: u64 = 0x1a6e_0000_0000_00b2;

#[derive(Serialize)]
struct WireStored {
    #[serde(rename = "type")]
    kind: &'static str,
    block_hashes: Vec<i64>,
    parent_block_hash: Option<i64>,
    token_ids: Vec<u64>,
    block_size: usize,
    lora_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_salt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    request_cache_salt: Option<Option<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    medium: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mm_routing_spans: Option<Vec<Vec<(u32, u32, String)>>>,
}

#[derive(Serialize)]
struct WireRemoved {
    #[serde(rename = "type")]
    kind: &'static str,
    block_hashes: Vec<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    medium: Option<&'static str>,
}

#[derive(Serialize)]
struct WireCleared {
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Wire {
    Stored(WireStored),
    Removed(WireRemoved),
    Cleared(WireCleared),
}

struct Block {
    id: u64,
    tokens: Vec<u64>,
    /// `(start, length, label)` relative to the block.
    spans: Vec<(u32, u32, u64)>,
}

fn block(id: u64, tokens: Vec<u64>, spans: Vec<(u32, u32, u64)>) -> Block {
    assert_eq!(tokens.len(), BLOCK);
    Block { id, tokens, spans }
}

fn stored(parent: Option<u64>, blocks: &[Block]) -> Wire {
    stored_on(parent, blocks, None)
}

fn stored_on(parent: Option<u64>, blocks: &[Block], medium: Option<&'static str>) -> Wire {
    let any_spans = blocks.iter().any(|block| !block.spans.is_empty());
    Wire::Stored(WireStored {
        kind: "BlockStored",
        block_hashes: blocks.iter().map(|block| block.id as i64).collect(),
        parent_block_hash: parent.map(|parent| parent as i64),
        token_ids: blocks
            .iter()
            .flat_map(|block| block.tokens.iter().copied())
            .collect(),
        block_size: BLOCK,
        lora_id: None,
        cache_salt: None,
        request_cache_salt: None,
        medium,
        mm_routing_spans: any_spans.then(|| {
            blocks
                .iter()
                .map(|block| {
                    block
                        .spans
                        .iter()
                        .map(|&(start, len, label)| (start, len, format!("{label:016x}")))
                        .collect()
                })
                .collect()
        }),
    })
}

fn removed(ids: &[u64]) -> Wire {
    removed_on(ids, None)
}

fn removed_on(ids: &[u64], medium: Option<&'static str>) -> Wire {
    Wire::Removed(WireRemoved {
        kind: "BlockRemoved",
        block_hashes: ids.iter().map(|id| *id as i64).collect(),
        medium,
    })
}

fn cleared() -> Wire {
    Wire::Cleared(WireCleared {
        kind: "AllBlocksCleared",
    })
}

fn request_hashes(blocks: &[Vec<u64>]) -> Vec<LocalBlockHash> {
    request_hashes_in_namespace(blocks, None)
}

fn request_hashes_in_namespace(
    blocks: &[Vec<u64>],
    cache_namespace: Option<&str>,
) -> Vec<LocalBlockHash> {
    let tokens: Vec<u32> = blocks
        .concat()
        .into_iter()
        .map(|token| u32::try_from(token).expect("routing tokens fit in u32"))
        .collect();
    compute_block_hash_for_seq(
        &tokens,
        BLOCK as u32,
        BlockHashOptions {
            block_mm_infos: None,
            lora_name: None,
            is_eagle: None,
            cache_namespace,
        },
    )
}

/// Request: text, one image (labeled), text. Routing tokens use Dynamo's pad.
fn request(label: u64) -> Vec<LocalBlockHash> {
    request_hashes(&[text(100), routing_pad(label, BLOCK), text(300)])
}

/// SGLang store for that request: text block, image block, text block.
fn image_request_store(image_values: [u64; 4], label: u64, ids: [u64; 3]) -> Wire {
    stored(
        None,
        &[
            block(ids[0], text(100), vec![]),
            block(
                ids[1],
                image(image_values, BLOCK),
                vec![(0, BLOCK as u32, label)],
            ),
            block(ids[2], text(300), vec![]),
        ],
    )
}

mod alias_lifecycle;
mod request_scope;
mod span_parity;
