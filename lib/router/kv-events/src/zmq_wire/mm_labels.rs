// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine-owned multimodal identity for SGLang sources with wide pad values.
//!
//! Since sgl-project/sglang#43043, SGLang fills each multimodal item with pad
//! values derived from its own identity, so event tokens no longer equal
//! Dynamo's routing pads. SGLang echoes the caller's per-item routing label as
//! block-relative spans. With `mm_request_cache_scope` enabled, this module
//! rewrites those positions to `pad_value_for_mm_hash(label)` before hashing
//! and gives every block of the source, text-only chains included, a
//! Dynamo-owned id, `compute_next_seq_hash(parent, local)`, under the caller's
//! cache namespace.
//! Because those ids derive only from Dynamo's own hashes, the index sees one
//! id chain per local hash chain even when several engine blocks share a label,
//! for example two different images behind one URL. Engine ids are translated
//! through a per-worker map for parent links and removals, and a reference
//! count publishes a removal only when the last engine block leaves.
//!
//! A store is cut at the first block whose hashed tokens hold a multimodal
//! value no span maps. That block and every block chained after it are
//! excluded, including later stores under an excluded parent, and their
//! removals never reach the index. An engine id is never both mapped and
//! excluded on the same tier.
//!
//! Every source excludes values that did not fit in `u32`: they all narrow to
//! one sentinel, so indexing them would give different images one local hash.
//! Engine-owned sources also exclude values at or above `MM_PAD_SHIFT_VALUE`;
//! only `mm_request_cache_scope` sources map labeled spans. Legacy sources keep
//! those values, because their pads are Dynamo's own routing values.
//!
//! Raw extra keys take the same exclusion path. Decoding marks the first block
//! carrying a msgpack `bin`, such as vLLM's prompt-embeds digest, with the sentinel
//! so it and its descendants stay out of the index.

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use dynamo_kv_hashing::ExternalSequenceBlockHash;
use dynamo_kv_hashing::multimodal::{BlockExtraInfo, MM_PAD_SHIFT_VALUE, pad_value_for_mm_hash};
use dynamo_kv_hashing::routing::compute_next_seq_hash;
use dynamo_router_protocol::worker::WorkerWithDpRank;

use crate::event::{BlockIdMapping, BlockIdMappingUpdate, KvCacheEventData};
use crate::placement::PlacementEvent;
use crate::residency::StorageTier;

use super::convert::has_duplicate_block_hashes;
use super::types::{BlockHashValue, RawKvEvent, WIDE_TOKEN_SENTINEL};

/// Parent seed for a routing chain that starts at the root.
const MM_CHAIN_ROOT: u64 = 0x6d6d_5f72_6f6f_7421;

/// Bound on per-block exclusion state. Overflow switches the affected rank to
/// root stores until its cache is cleared, keeping unknown parents out of relays.
const DEFAULT_EXCLUDED_CAPACITY: usize = 1 << 20;

/// Bound on engine block residencies with a Dynamo-owned id. A live mapping is never
/// evicted: once full, new block residencies are excluded like unmapped ones.
const DEFAULT_ID_CAPACITY: usize = 1 << 22;

type Key = (WorkerWithDpRank, StorageTier, u64);

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MappedBlock {
    dynamo_id: u64,
    tiers: u8,
}

fn tier_bit(tier: StorageTier) -> u8 {
    match tier {
        StorageTier::Device => 1,
        StorageTier::HostPinned => 2,
        StorageTier::Disk => 4,
        StorageTier::External => 8,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct EngineMmState {
    pub(super) engine_owned: bool,
    pub(super) request_cache_scope: bool,
    // A replacement can report native IDs for a prefix that already has routing IDs.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) translate_native_ids: bool,
    ids: FxHashMap<(WorkerWithDpRank, u64), MappedBlock>,
    #[serde(skip)]
    mapped_residencies: usize,
    #[serde(skip)]
    refs: FxHashMap<Key, u32>,
    excluded: FxHashSet<Key>,
    pub(super) excluded_capacity: usize,
    pub(super) id_capacity: usize,
    /// One latch per affected source worker/rank, independent of its block count.
    overflowed_workers: FxHashSet<WorkerWithDpRank>,
}

/// A store cached under SGLang's internal `sglang-mm-v1:` namespace, which
/// no request reproduces, unless the caller's salt is that namespace.
pub(super) fn has_unscoped_media(raw: &RawKvEvent) -> bool {
    let RawKvEvent::BlockStored {
        cache_namespace: Some(engine_namespace),
        request_cache_salt: Some(request_namespace),
        ..
    } = raw
    else {
        return false;
    };
    engine_namespace.starts_with("sglang-mm-v1:")
        && request_namespace.as_ref() != Some(engine_namespace)
}

impl EngineMmState {
    pub(super) fn new(engine_owned: bool) -> Self {
        Self {
            engine_owned,
            request_cache_scope: false,
            translate_native_ids: false,
            ids: FxHashMap::default(),
            mapped_residencies: 0,
            refs: FxHashMap::default(),
            excluded: FxHashSet::default(),
            excluded_capacity: DEFAULT_EXCLUDED_CAPACITY,
            id_capacity: DEFAULT_ID_CAPACITY,
            overflowed_workers: FxHashSet::default(),
        }
    }

    pub(super) fn engine_owned(&self) -> bool {
        self.engine_owned
    }

    pub(super) fn restore_derived_state(&mut self) -> Result<(), String> {
        if self.id_capacity > DEFAULT_ID_CAPACITY
            || self.excluded_capacity > DEFAULT_EXCLUDED_CAPACITY
            || self.excluded.len() > self.excluded_capacity
        {
            return Err("normalizer snapshot exceeds its state limits".to_string());
        }
        self.refs.clear();
        self.mapped_residencies = 0;
        for (&(worker, native), mapping) in &self.ids {
            if mapping.tiers == 0 || mapping.tiers & !0xf != 0 {
                return Err("normalizer snapshot has invalid tier membership".to_string());
            }
            for tier in [
                StorageTier::Device,
                StorageTier::HostPinned,
                StorageTier::Disk,
                StorageTier::External,
            ] {
                if mapping.tiers & tier_bit(tier) == 0 {
                    continue;
                }
                if self.excluded.contains(&(worker, tier, native)) {
                    return Err("normalizer snapshot both maps and excludes a block".to_string());
                }
                self.mapped_residencies += 1;
                if self.mapped_residencies > self.id_capacity {
                    return Err("normalizer snapshot exceeds its mapping capacity".to_string());
                }
                *self
                    .refs
                    .entry((worker, tier, mapping.dynamo_id))
                    .or_default() += 1;
            }
        }
        Ok(())
    }

    fn is_multimodal(&self, token: u32) -> bool {
        if self.engine_owned || self.request_cache_scope {
            u64::from(token) >= MM_PAD_SHIFT_VALUE
        } else {
            token == WIDE_TOKEN_SENTINEL
        }
    }

    /// Rewrite labeled spans to Dynamo routing pads and cut the store at the
    /// first block whose hashed tokens hold a multimodal value that no span
    /// maps. Returns `false` when nothing in the store may be indexed.
    pub(super) fn prepare_store(
        &mut self,
        raw: &mut RawKvEvent,
        worker: WorkerWithDpRank,
        tier: StorageTier,
    ) -> bool {
        let RawKvEvent::BlockStored {
            block_hashes,
            parent_block_hash,
            token_ids,
            block_size,
            block_mm_infos,
            lookahead_tokens,
            ..
        } = raw
        else {
            return true;
        };

        if parent_block_hash.is_some() && self.overflowed_workers.contains(&worker) {
            // This may repeat a text store indexed before overflow. Do not mark
            // its ids excluded: its eventual removal must still reach the index.
            return false;
        }

        if !self.excluded.is_empty()
            && let Some(parent) = parent_block_hash.map(BlockHashValue::into_u64)
            && self.excluded.contains(&(worker, tier, parent))
        {
            if has_duplicate_block_hashes(block_hashes, *parent_block_hash) {
                return true;
            }
            for hash in block_hashes.iter() {
                self.exclude((worker, tier, hash.into_u64()));
            }
            return false;
        }

        // Spans are consumed here; leaving them would make conversion mix the
        // labels into the block hash, which the request side never does. Legacy
        // sources keep their multimodal infos.
        let spans = if self.engine_owned || self.request_cache_scope {
            block_mm_infos.take()
        } else {
            None
        };
        // Conversion hashes each block's tokens and, with lookahead, also the
        // tokens after it. Classify exactly those windows.
        let block_len = *block_size;
        let lookahead = lookahead_tokens.unwrap_or(0) as usize;
        let window = block_len + lookahead;
        let mut cut = None;

        for block_idx in 0..block_hashes.len() {
            let start = block_idx * block_len;
            let end = start + window;
            if end > token_ids.len() {
                // Conversion drops short blocks; nothing to classify here.
                break;
            }
            let valid = if self.request_cache_scope && lookahead == 0 {
                let block_spans = spans
                    .as_ref()
                    .and_then(|spans| spans.get(block_idx))
                    .and_then(Option::as_ref);
                rewrite_block(&mut token_ids[start..end], block_spans)
            } else {
                // Legacy sources and lookahead windows carry no usable labels.
                !token_ids[start..end]
                    .iter()
                    .any(|&token| self.is_multimodal(token))
            };
            if !valid {
                cut = Some(block_idx);
                break;
            }
        }

        if let Some(block_idx) = cut {
            // Validate before truncation can hide a repeated text id and mark
            // it excluded, which would suppress that text block's eviction.
            if has_duplicate_block_hashes(block_hashes, *parent_block_hash) {
                return true;
            }
            for hash in block_hashes.drain(block_idx..) {
                self.exclude((worker, tier, hash.into_u64()));
            }
            // Keep the lookahead tokens the last surviving block hashes.
            let kept_lookahead = if block_idx > 0 { lookahead } else { 0 };
            token_ids.truncate(block_idx * block_len + kept_lookahead);
        }

        !block_hashes.is_empty()
    }

    /// Replace engine ids with Dynamo-owned ids for span-translating sources.
    /// Leading blocks already indexed under the same Dynamo-owned id are
    /// dropped from the store. Returns `false` when nothing new remains.
    pub(super) fn translate_store(
        &mut self,
        event: &mut PlacementEvent,
        worker: WorkerWithDpRank,
        tier: StorageTier,
    ) -> bool {
        if !(self.request_cache_scope || self.translate_native_ids) {
            return true;
        }
        let KvCacheEventData::Stored(store) = &mut event.event.data else {
            return true;
        };

        let parent_engine = store.parent_hash.map(|hash| hash.0);
        let mapped_parent = parent_engine.and_then(|parent| self.ids.get(&(worker, parent)));
        if parent_engine.is_some() && mapped_parent.is_none() {
            // A late listener or an evicted parent cannot reconstruct this
            // chain. Never seed a routing id with an unknown native parent.
            for block in &store.blocks {
                self.exclude((worker, tier, block.block_hash.0));
            }
            return false;
        }
        let mut parent_effective = mapped_parent.map(|block| block.dynamo_id);
        let mut run_parent = parent_effective;
        // Session reuse reports must retain their already-resident prefix so
        // session tracking sees the complete stored lineage.
        let mut publishing = event.session_id.is_some();

        let blocks = std::mem::take(&mut store.blocks);
        let mut published = Vec::with_capacity(blocks.len());
        // Engine ids dropped with the rest of the store (relabel or full map).
        let mut dropped: Vec<u64> = Vec::new();
        let mut stored = Vec::new();
        let mut remaining = blocks.into_iter();
        let tier_bit = tier_bit(tier);

        while let Some(mut block) = remaining.next() {
            let engine_id = block.block_hash.0;
            let mut already_indexed;
            let key = (worker, engine_id);
            let dynamo_id =
                compute_next_seq_hash(parent_effective.unwrap_or(MM_CHAIN_ROOT), block.tokens_hash);
            match self.ids.get(&key) {
                Some(existing) if existing.dynamo_id != dynamo_id => {
                    // The engine re-stored a block with a different label.
                    // Keep the first mapping and drop the rest of the store:
                    // publishing it would give one external id two local
                    // hashes.
                    dropped.push(engine_id);
                    dropped.extend(remaining.by_ref().map(|rest| rest.block_hash.0));
                    break;
                }
                existing
                    if existing.is_none_or(|block| block.tiers & tier_bit == 0)
                        && self.mapped_residencies >= self.id_capacity =>
                {
                    // Never evict a live mapping; exclude this block and
                    // the rest of the store as if they were unmapped.
                    dropped.push(engine_id);
                    dropped.extend(remaining.by_ref().map(|rest| rest.block_hash.0));
                    break;
                }
                _ => {
                    let mapping = self.ids.entry(key).or_insert(MappedBlock {
                        dynamo_id,
                        tiers: 0,
                    });
                    already_indexed = mapping.tiers & tier_bit != 0;
                    if !already_indexed {
                        mapping.tiers |= tier_bit;
                        self.mapped_residencies += 1;
                        self.excluded.remove(&(worker, tier, engine_id));
                        let refs = self.refs.entry((worker, tier, dynamo_id)).or_insert(0);
                        *refs += 1;
                        if *refs > 1 {
                            already_indexed = true;
                        }
                    }
                }
            }
            stored.push(BlockIdMapping {
                native: block.block_hash,
                routing: ExternalSequenceBlockHash(dynamo_id),
            });
            block.block_hash = ExternalSequenceBlockHash(dynamo_id);
            parent_effective = Some(dynamo_id);

            if !publishing && already_indexed {
                run_parent = parent_effective;
                continue;
            }
            publishing = true;
            published.push(block);
        }

        for engine_id in dropped {
            self.exclude((worker, tier, engine_id));
        }

        if !stored.is_empty() {
            event.block_id_mapping = Some(Box::new(BlockIdMappingUpdate {
                stored,
                removed: Vec::new(),
            }));
        }
        if published.is_empty() {
            return false;
        }
        store.parent_hash = run_parent.map(ExternalSequenceBlockHash);
        store.blocks = published;
        true
    }

    /// Translate removed engine ids. Excluded ids never reached the index. A
    /// Dynamo-owned id is removed from the index only when the last engine
    /// block mapped to it is removed.
    pub(super) fn translate_remove(
        &mut self,
        event: &mut PlacementEvent,
        worker: WorkerWithDpRank,
        tier: StorageTier,
    ) {
        let translated = self.request_cache_scope || self.translate_native_ids;
        if !translated && self.ids.is_empty() && self.excluded.is_empty() {
            return;
        }
        let KvCacheEventData::Removed(remove) = &mut event.event.data else {
            return;
        };
        let mut removed = Vec::new();
        let count = remove.block_hashes.len();
        remove.block_hashes.retain_mut(|hash| {
            let key = (worker, tier, hash.0);
            if self.excluded.remove(&key) {
                return false;
            }
            match self.ids.get_mut(&(worker, hash.0)) {
                Some(mapping) if mapping.tiers & tier_bit(tier) != 0 => {
                    if translated {
                        if removed.is_empty() {
                            removed.reserve(count);
                        }
                        removed.push(*hash);
                    }
                    let dynamo_id = mapping.dynamo_id;
                    mapping.tiers &= !tier_bit(tier);
                    self.mapped_residencies -= 1;
                    if mapping.tiers == 0 {
                        self.ids.remove(&(worker, hash.0));
                    }
                    let refs_key = (worker, tier, dynamo_id);
                    if let Some(refs) = self.refs.get_mut(&refs_key) {
                        *refs -= 1;
                        if *refs == 0 {
                            self.refs.remove(&refs_key);
                            *hash = ExternalSequenceBlockHash(dynamo_id);
                            return true;
                        }
                    }
                    false
                }
                _ => !translated,
            }
        });
        if !removed.is_empty() {
            event.block_id_mapping = Some(Box::new(BlockIdMappingUpdate {
                stored: Vec::new(),
                removed,
            }));
        }
    }

    /// Forget all state for a worker after the engine cleared its cache.
    pub(super) fn clear(&mut self, worker: WorkerWithDpRank) {
        self.ids.retain(|(known, _), mapping| {
            if *known == worker {
                self.mapped_residencies -= mapping.tiers.count_ones() as usize;
                false
            } else {
                true
            }
        });
        self.refs.retain(|(known, _, _), _| *known != worker);
        self.excluded.retain(|(known, _, _)| *known != worker);
        self.overflowed_workers.remove(&worker);
    }

    /// Forget a worker's state in one tier after the engine cleared that tier alone.
    /// An overflow latch stays: the other tiers may hold blocks it kept out unrecorded.
    pub(super) fn clear_tier(&mut self, worker: WorkerWithDpRank, tier: StorageTier) {
        let bit = tier_bit(tier);
        self.ids.retain(|(known, _), mapping| {
            if *known != worker || mapping.tiers & bit == 0 {
                return true;
            }
            mapping.tiers &= !bit;
            self.mapped_residencies -= 1;
            mapping.tiers != 0
        });
        self.refs
            .retain(|(known, known_tier, _), _| *known != worker || *known_tier != tier);
        self.excluded
            .retain(|(known, known_tier, _)| *known != worker || *known_tier != tier);
    }

    /// Exclude an engine id from the index. A mapped id stays mapped: its
    /// removal must still reach the index through its Dynamo-owned id.
    fn exclude(&mut self, key: Key) {
        if self
            .ids
            .get(&(key.0, key.2))
            .is_some_and(|mapping| mapping.tiers & tier_bit(key.1) != 0)
        {
            return;
        }
        if self.excluded.len() < self.excluded_capacity {
            self.excluded.insert(key);
        } else if !self.excluded.contains(&key) && self.overflowed_workers.insert(key.0) {
            tracing::warn!(
                worker_id = key.0.worker_id,
                dp_rank = key.0.dp_rank,
                capacity = self.excluded_capacity,
                "Multimodal exclusion state is full (blocks with raw extra keys, such as \
                 prompt embeds, count too); accepting only root stores until cache clear"
            );
        }
    }
}

/// Rewrite labeled spans in one block, rejecting any unmapped media tokens.
fn rewrite_block(tokens: &mut [u32], info: Option<&BlockExtraInfo>) -> bool {
    let Some(info) = info else {
        return !tokens
            .iter()
            .any(|&token| u64::from(token) >= MM_PAD_SHIFT_VALUE);
    };
    // Most media blocks contain one span and need no coverage allocation.
    if let [object] = info.mm_objects.as_slice()
        && let [(start, end)] = object.offsets.as_slice()
    {
        let (start, end) = (*start, *end);
        if start >= end
            || end > tokens.len()
            || tokens[..start]
                .iter()
                .chain(&tokens[end..])
                .any(|&token| u64::from(token) >= MM_PAD_SHIFT_VALUE)
            || tokens[start..end]
                .iter()
                .any(|&token| u64::from(token) < MM_PAD_SHIFT_VALUE)
        {
            return false;
        }
        tokens[start..end].fill(pad_value_for_mm_hash(object.mm_hash));
        return true;
    }
    let mut covered = vec![false; tokens.len()];
    for object in &info.mm_objects {
        let pad = pad_value_for_mm_hash(object.mm_hash);
        for &(start, end) in &object.offsets {
            if start >= end || end > tokens.len() {
                return false;
            }
            for position in start..end {
                if covered[position] || u64::from(tokens[position]) < MM_PAD_SHIFT_VALUE {
                    return false;
                }
                tokens[position] = pad;
                covered[position] = true;
            }
        }
    }
    let unmapped = tokens
        .iter()
        .zip(&covered)
        .any(|(&token, &covered)| !covered && u64::from(token) >= MM_PAD_SHIFT_VALUE);
    !unmapped
}
