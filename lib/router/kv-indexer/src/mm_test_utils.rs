// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::Serialize;
use serde_json::{Value, json};

use dynamo_kv_events::placement::PlacementEvent;
use dynamo_kv_events::zmq_wire::{RawKvEvent, ZmqEventNormalizer, decode_event_batch};
use dynamo_kv_hashing::multimodal::pad_value_for_mm_hash;

use crate::prelude::*;
use crate::{ConcurrentRadixTreeCompressed, KvIndexerInterface, RadixTree, ThreadPoolIndexer};

pub(super) const BLOCK: usize = 16;

pub(super) fn worker(id: u64) -> WorkerWithDpRank {
    WorkerWithDpRank::new(id, 0)
}

pub(super) fn text(start: u64) -> Vec<u64> {
    (start..start + BLOCK as u64).collect()
}

pub(super) fn image(values: [u64; 4], len: usize) -> Vec<u64> {
    (0..len).map(|index| values[index % 4]).collect()
}

pub(super) fn routing_pad(label: u64, len: usize) -> Vec<u64> {
    vec![u64::from(pad_value_for_mm_hash(label)); len]
}

/// One engine block with `(start, length, label)` spans relative to it.
pub(super) struct Block {
    id: u64,
    tokens: Vec<u64>,
    spans: Vec<(u32, u32, u64)>,
}

pub(super) fn block(id: u64, tokens: Vec<u64>) -> Block {
    assert_eq!(tokens.len(), BLOCK);
    Block {
        id,
        tokens,
        spans: Vec::new(),
    }
}

impl Block {
    pub(super) fn spans(mut self, spans: Vec<(u32, u32, u64)>) -> Self {
        self.spans = spans;
        self
    }

    /// Labels the whole block as one media item.
    pub(super) fn label(self, label: u64) -> Self {
        self.spans(vec![(0, BLOCK as u32, label)])
    }
}

/// An SGLang `BlockStored`, with `mm_routing_spans` when any block has spans.
pub(super) fn stored(parent: Option<u64>, blocks: &[Block]) -> Value {
    let mut wire = json!({
        "type": "BlockStored",
        "block_hashes": blocks.iter().map(|block| block.id).collect::<Vec<_>>(),
        "parent_block_hash": parent,
        "token_ids": blocks.iter().flat_map(|block| block.tokens.iter().copied()).collect::<Vec<_>>(),
        "block_size": BLOCK,
    });
    if blocks.iter().any(|block| !block.spans.is_empty()) {
        let span =
            |&(start, len, label): &(u32, u32, u64)| json!([start, len, format!("{label:016x}")]);
        let spans: Vec<Vec<Value>> = blocks
            .iter()
            .map(|block| block.spans.iter().map(span).collect())
            .collect();
        wire["mm_routing_spans"] = json!(spans);
    }
    wire
}

pub(super) fn removed(ids: &[u64]) -> Value {
    json!({"type": "BlockRemoved", "block_hashes": ids})
}

pub(super) fn cleared() -> Value {
    json!({"type": "AllBlocksCleared"})
}

/// Puts a store or removal on an SGLang storage medium.
pub(super) fn on(mut wire: Value, medium: &str) -> Value {
    wire["medium"] = json!(medium);
    wire
}

pub(super) fn hashes(tokens: &[u64], options: BlockHashOptions) -> Vec<LocalBlockHash> {
    let tokens: Vec<u32> = tokens
        .iter()
        .map(|&token| u32::try_from(token).expect("routing tokens fit in u32"))
        .collect();
    compute_block_hash_for_seq(&tokens, BLOCK as u32, options)
}

pub(super) fn request_hashes_in_namespace(
    blocks: &[Vec<u64>],
    cache_namespace: Option<&str>,
) -> Vec<LocalBlockHash> {
    let options = BlockHashOptions {
        cache_namespace,
        ..Default::default()
    };
    hashes(&blocks.concat(), options)
}

pub(super) fn request_hashes(blocks: &[Vec<u64>]) -> Vec<LocalBlockHash> {
    request_hashes_in_namespace(blocks, None)
}

/// Request: text, one image, text. Routing tokens use Dynamo's pad.
pub(super) fn request(label: u64) -> Vec<LocalBlockHash> {
    request_hashes(&[text(100), routing_pad(label, BLOCK), text(300)])
}

/// Encodes one SGLang event the way SGLang publishes it and decodes it with the
/// production decoder.
pub(super) fn decode_one(wire: impl Serialize) -> RawKvEvent {
    let batch = (0.0f64, vec![wire], None::<i32>);
    let bytes = rmp_serde::to_vec_named(&batch).expect("encode");
    decode_event_batch(&bytes)
        .expect("SGLang-shaped batch decodes")
        .events
        .into_iter()
        .next()
        .expect("one event")
}

/// An SGLang source with wide pad values that echoes routing labels.
pub(super) fn sglang_mm_normalizer() -> ZmqEventNormalizer {
    ZmqEventNormalizer::new(BLOCK as u32)
        .with_engine_owned_mm_identity(true)
        .with_mm_request_cache_scope(true)
}

pub(super) fn run(
    normalizer: &mut ZmqEventNormalizer,
    worker_id: u64,
    event_id: u64,
    wire: impl Serialize,
) -> PlacementEvent {
    run_on(normalizer, worker(worker_id), event_id, wire)
}

pub(super) fn run_on(
    normalizer: &mut ZmqEventNormalizer,
    worker: WorkerWithDpRank,
    event_id: u64,
    wire: impl Serialize,
) -> PlacementEvent {
    normalizer
        .normalize(decode_one(wire), event_id, worker)
        .expect("accepted events always yield a placement event")
}

/// Normalizes one event for `worker` straight to its router event.
pub(super) fn routed(
    normalizer: &mut ZmqEventNormalizer,
    worker: WorkerWithDpRank,
    wire: impl Serialize,
) -> RouterEvent {
    run_on(normalizer, worker, 1, wire)
        .into_router_event()
        .expect("local worker event")
}

/// Event data of a normalized or a router event.
pub(super) trait CacheEvent {
    fn kv_data(&self) -> &KvCacheEventData;
}

impl CacheEvent for PlacementEvent {
    fn kv_data(&self) -> &KvCacheEventData {
        &self.event.data
    }
}

impl CacheEvent for RouterEvent {
    fn kv_data(&self) -> &KvCacheEventData {
        &self.event.data
    }
}

pub(super) fn store_data(event: &impl CacheEvent) -> Option<&KvCacheStoreData> {
    match event.kv_data() {
        KvCacheEventData::Stored(store) => Some(store),
        _ => None,
    }
}

pub(super) fn block_ids(event: &impl CacheEvent) -> Vec<u64> {
    let store = store_data(event).expect("store published");
    store
        .blocks
        .iter()
        .map(|block| block.block_hash.0)
        .collect()
}

pub(super) fn local_hashes(event: &impl CacheEvent) -> Vec<LocalBlockHash> {
    let store = store_data(event).expect("store published");
    store.blocks.iter().map(|block| block.tokens_hash).collect()
}

pub(super) fn removed_ids(event: &impl CacheEvent) -> Vec<u64> {
    match event.kv_data() {
        KvCacheEventData::Removed(remove) => {
            remove.block_hashes.iter().map(|hash| hash.0).collect()
        }
        other => panic!("expected a removal, got {other:?}"),
    }
}

pub(super) fn is_noop(event: &impl CacheEvent) -> bool {
    matches!(event.kv_data(), KvCacheEventData::Removed(remove) if remove.block_hashes.is_empty())
}

pub(super) fn router_event(worker_id: u64, event: &PlacementEvent) -> RouterEvent {
    let mut event = event
        .clone()
        .into_router_event()
        .expect("local worker event");
    event.worker_id = worker_id;
    event
}

pub(super) fn score(scores: &OverlapScores, worker_id: u64) -> u32 {
    scores.scores.get(&worker(worker_id)).copied().unwrap_or(0)
}

/// Both the router default (CRTC behind a thread pool) and the single-threaded
/// radix tree, driven with the same events.
pub(super) struct Indexes {
    pub(super) radix: RadixTree,
    pub(super) crtc: ThreadPoolIndexer<ConcurrentRadixTreeCompressed>,
}

impl Indexes {
    pub(super) fn new() -> Self {
        Self {
            radix: RadixTree::new(),
            crtc: ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 4, BLOCK as u32),
        }
    }

    pub(super) async fn apply(&mut self, worker_id: u64, event: &PlacementEvent) {
        let event = router_event(worker_id, event);
        self.radix
            .apply_event(event.clone())
            .expect("radix tree accepts event");
        self.crtc
            .apply_event_and_wait(event)
            .await
            .expect("CRTC accepts event");
    }

    /// Scores per worker as (radix tree, CRTC); the two must agree.
    pub(super) async fn scores(&self, query: &[LocalBlockHash], workers: &[u64]) -> Vec<u32> {
        let radix = self.radix.find_matches(query.to_vec(), false);
        let crtc = KvIndexerInterface::find_matches(&self.crtc, query.to_vec())
            .await
            .expect("CRTC query");
        workers
            .iter()
            .map(|&worker_id| {
                let (radix_score, crtc_score) = (score(&radix, worker_id), score(&crtc, worker_id));
                assert_eq!(
                    radix_score, crtc_score,
                    "indexers disagree for worker {worker_id}"
                );
                radix_score
            })
            .collect()
    }
}
