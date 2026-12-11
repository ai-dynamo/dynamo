// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Converts vLLM's `KvEvents` gRPC live batches and engine snapshots into
//! Dynamo's `RawKvEvent` / `KvEventBatch` types through the ZMQ decoder's own helpers.

use tonic_v14 as tonic;

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};

use anyhow::{Context as _, Result, bail};
use dynamo_backend_common::kv_events::{KvBatch, KvSnapshot, SequencedKvBatch};
use dynamo_kv_events::zmq_wire::{
    BlockHashValue, ExtraKeyItem, KvCacheSpecKind, KvEventBatch, Locality, RawKvEvent,
    extra_keys_to_block_mm_infos, extra_keys_to_cache_namespace, mark_first_raw_key_block,
    normalize_medium,
};
use dynamo_kv_hashing::multimodal::BlockExtraInfo;

use crate::proto as pb;

#[cfg(test)]
mod tests;

const MAX_BLOCKS_PER_SNAPSHOT_EVENT: usize = 1024;

/// Converts a streamed `KvEventBatch` into the internal wire batch type.
pub(crate) fn batch(batch: pb::KvEventBatch) -> KvBatch {
    let events = batch.events.into_iter().map(event).collect::<Result<_>>()?;
    Ok(SequencedKvBatch {
        sequence: batch.sequence_number,
        batch: KvEventBatch {
            ts: batch.ts,
            events,
            data_parallel_rank: batch.data_parallel_rank.map(u32::cast_signed),
        },
    })
}

/// Extracts a live `KvEventBatch` from a `SubscribeKvEventsResponse`.
pub(crate) fn live_batch(response: pb::SubscribeKvEventsResponse) -> Option<KvBatch> {
    use pb::subscribe_kv_events_response::Item;

    match response.item {
        Some(Item::Batch(b)) => Some(batch(b)),
        Some(Item::SnapshotBlocks(_)) | Some(Item::SnapshotEnd(_)) => Some(Err(anyhow::anyhow!(
            "unexpected snapshot item after snapshot end"
        ))),
        None => None,
    }
}

/// Reads `SnapshotBlocks`..`SnapshotEnd` from the head of a `SubscribeKvEvents(start.snapshot)`
/// stream and folds engine-format snapshot events into parents-first full-payload
/// `BlockStored` events per live scope.
pub(crate) async fn read_snapshot(
    responses: &mut tonic::Streaming<pb::SubscribeKvEventsResponse>,
) -> Result<KvSnapshot, tonic::Status> {
    use pb::subscribe_kv_events_response::Item;

    let mut decoder = SnapshotDecoder::default();
    while let Some(response) = responses.message().await? {
        match response.item {
            Some(Item::SnapshotBlocks(chunk)) => {
                for proto_event in chunk.events {
                    let raw = event(proto_event)
                        .map_err(|error| tonic::Status::internal(format!("{error:#}")))?;
                    decoder.apply(raw);
                }
            }
            Some(Item::SnapshotEnd(end)) => {
                return Ok(KvSnapshot {
                    events: decoder.into_events(),
                    next_sequence: end.next_sequence_number,
                    complete: end.complete,
                });
            }
            Some(Item::Batch(_)) => {
                return Err(tonic::Status::internal(
                    "received live KV batch before snapshot end",
                ));
            }
            None => {}
        }
    }
    Err(tonic::Status::internal("the KV snapshot stream had no end"))
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Scope {
    tier_rank: u8,
    medium: Option<String>,
    group_idx: Option<u32>,
    locality: Option<Locality>,
    ownership: Option<String>,
}

impl Scope {
    fn new(
        medium: Option<String>,
        group_idx: Option<u32>,
        locality: Option<Locality>,
        ownership: Option<String>,
    ) -> Self {
        let tier_rank = match medium.as_deref() {
            None | Some("GPU") => 0,
            Some("CPU") => 1,
            _ => 2,
        };
        Self {
            tier_rank,
            medium,
            group_idx,
            locality,
            ownership,
        }
    }
}

struct TaughtBlock {
    block_hash: BlockHashValue,
    parent_block_hash: Option<BlockHashValue>,
    token_ids: Vec<u32>,
    block_size: usize,
    lora_name: Option<String>,
    cache_namespace: Option<String>,
    block_mm_info: Option<BlockExtraInfo>,
    lookahead_tokens: Option<u32>,
}

/// Folds vLLM's 4-phase engine snapshot stream (teaching stores with tokens,
/// dead ancestor removals, token-less live residency stores per scope, and
/// teaching-store removals) into parents-first full-payload `BlockStored`
/// events for each live scope, preserving per-scope reference counts.
#[derive(Default)]
pub(crate) struct SnapshotDecoder {
    taught: HashMap<u64, TaughtBlock>,
    taught_order: Vec<u64>,
    live: HashMap<(Scope, u64), usize>,
    group_specs: HashMap<u32, (KvCacheSpecKind, Option<u32>)>,
}

impl SnapshotDecoder {
    pub(crate) fn apply(&mut self, raw: RawKvEvent) {
        match raw {
            RawKvEvent::BlockStored {
                block_hashes,
                parent_block_hash,
                token_ids,
                block_size,
                medium,
                lora_name,
                cache_namespace,
                block_mm_infos,
                lookahead_tokens,
                group_idx,
                kv_cache_spec_kind,
                kv_cache_spec_sliding_window,
                locality,
                ownership,
                ..
            } => {
                if let (Some(group), Some(kind)) = (group_idx, kv_cache_spec_kind) {
                    self.group_specs
                        .insert(group, (kind, kv_cache_spec_sliding_window));
                }
                if block_size > 0 && token_ids.len() == block_size * block_hashes.len() {
                    for (i, &block_hash) in block_hashes.iter().enumerate() {
                        let parent = if i == 0 {
                            parent_block_hash
                        } else {
                            Some(block_hashes[i - 1])
                        };
                        let resolved_namespace = cache_namespace.clone().or_else(|| {
                            parent.and_then(|p| {
                                self.taught
                                    .get(&p.into_u64())
                                    .and_then(|parent_block| parent_block.cache_namespace.clone())
                            })
                        });
                        let mm_info = block_mm_infos
                            .as_ref()
                            .and_then(|infos| infos.get(i))
                            .cloned()
                            .flatten();
                        let key = block_hash.into_u64();
                        if let Entry::Vacant(entry) = self.taught.entry(key) {
                            let start = i * block_size;
                            entry.insert(TaughtBlock {
                                block_hash,
                                parent_block_hash: parent,
                                token_ids: token_ids[start..start + block_size].to_vec(),
                                block_size,
                                lora_name: lora_name.clone(),
                                cache_namespace: resolved_namespace,
                                block_mm_info: mm_info,
                                lookahead_tokens,
                            });
                            self.taught_order.push(key);
                        }
                    }
                }
                let scope = Scope::new(medium, group_idx, locality, ownership);
                for h in block_hashes {
                    *self.live.entry((scope.clone(), h.into_u64())).or_insert(0) += 1;
                }
            }
            RawKvEvent::BlockRemoved {
                block_hashes,
                medium,
                group_idx,
                locality,
                ownership,
                ..
            } => {
                let scope = Scope::new(medium, group_idx, locality, ownership);
                for h in block_hashes {
                    let key = (scope.clone(), h.into_u64());
                    if let Some(count) = self.live.get_mut(&key) {
                        if *count <= 1 {
                            self.live.remove(&key);
                        } else {
                            *count -= 1;
                        }
                    }
                }
            }
            RawKvEvent::AllBlocksCleared { .. } => {
                self.live
                    .retain(|(scope, _), _| !matches!(scope.medium.as_deref(), None | Some("GPU")));
            }
            RawKvEvent::Ignored => {}
        }
    }

    pub(crate) fn into_events(self) -> Vec<RawKvEvent> {
        let mut by_scope: BTreeMap<Scope, HashMap<u64, usize>> = BTreeMap::new();
        for ((scope, hash), count) in self.live {
            if count > 0 {
                by_scope.entry(scope).or_default().insert(hash, count);
            }
        }

        let mut events = Vec::new();
        for (scope, counts) in by_scope {
            let (spec_kind, sliding_window) = scope
                .group_idx
                .and_then(|group| self.group_specs.get(&group).copied())
                .map_or((None, None), |(kind, window)| (Some(kind), window));

            let mut owed: Vec<(u64, usize)> = self
                .taught_order
                .iter()
                .filter_map(|&h| counts.get(&h).copied().map(|c| (h, c)))
                .collect();

            while !owed.is_empty() {
                emit_scope_round(
                    &owed,
                    &self.taught,
                    &scope,
                    spec_kind,
                    sliding_window,
                    &mut events,
                );
                owed.retain_mut(|(_, count)| {
                    *count -= 1;
                    *count > 0
                });
            }
        }
        events
    }
}

fn emit_scope_round(
    owed: &[(u64, usize)],
    taught: &HashMap<u64, TaughtBlock>,
    scope: &Scope,
    spec_kind: Option<KvCacheSpecKind>,
    sliding_window: Option<u32>,
    out: &mut Vec<RawKvEvent>,
) {
    let mut i = 0;
    while i < owed.len() {
        let first = &taught[&owed[i].0];
        let mut block_hashes = vec![first.block_hash];
        let mut token_ids = first.token_ids.clone();
        let mut mm_infos = vec![first.block_mm_info.clone()];
        let mut has_mm = first.block_mm_info.is_some();
        let mut prev_hash = first.block_hash;
        i += 1;

        while i < owed.len() && block_hashes.len() < MAX_BLOCKS_PER_SNAPSHOT_EVENT {
            let next = &taught[&owed[i].0];
            let can_chain = next.parent_block_hash == Some(prev_hash)
                && next.block_size == first.block_size
                && next.lora_name == first.lora_name
                && next.cache_namespace == first.cache_namespace
                && next.lookahead_tokens == first.lookahead_tokens;
            if !can_chain {
                break;
            }
            block_hashes.push(next.block_hash);
            token_ids.extend_from_slice(&next.token_ids);
            has_mm |= next.block_mm_info.is_some();
            mm_infos.push(next.block_mm_info.clone());
            prev_hash = next.block_hash;
            i += 1;
        }

        out.push(RawKvEvent::BlockStored {
            block_hashes,
            parent_block_hash: first.parent_block_hash,
            token_ids,
            block_size: first.block_size,
            medium: scope.medium.clone(),
            lora_name: first.lora_name.clone(),
            cache_namespace: first.cache_namespace.clone(),
            request_cache_salt: None,
            block_mm_infos: has_mm.then_some(mm_infos),
            lookahead_tokens: first.lookahead_tokens,
            group_idx: scope.group_idx,
            kv_cache_spec_kind: spec_kind,
            kv_cache_spec_sliding_window: sliding_window,
            locality: scope.locality,
            ownership: scope.ownership.clone(),
            session_id: None,
        });
    }
}

fn event(event: pb::KvCacheEvent) -> Result<RawKvEvent> {
    use pb::kv_cache_event::Event;
    Ok(
        match event.event.context("KV cache event without a type")? {
            Event::BlockStored(stored) => block_stored(stored)?,
            Event::BlockRemoved(removed) => RawKvEvent::BlockRemoved {
                block_hashes: hashes(removed.block_hashes)?,
                medium: normalize_medium(removed.medium),
                group_idx: removed.group_idx,
                kv_cache_spec_kind: None,
                kv_cache_spec_sliding_window: None,
                locality: removed.locality.as_deref().map(Locality::from_wire),
                ownership: removed.ownership,
            },
            Event::AllBlocksCleared(_) => RawKvEvent::AllBlocksCleared { ownership: None },
        },
    )
}

fn block_stored(stored: pb::BlockStored) -> Result<RawKvEvent> {
    let mut token_ids = stored.token_ids;
    let block_size = stored.block_size as usize;
    // The decoder's helpers read an empty entry as they read `None`.
    let extra_keys: Vec<Option<Vec<ExtraKeyItem>>> = stored
        .extra_keys
        .into_iter()
        .map(|block| {
            let keys = block.keys.into_iter().map(extra_key);
            keys.collect::<Result<_>>().map(Some)
        })
        .collect::<Result<_>>()?;
    mark_first_raw_key_block(&mut token_ids, block_size, Some(&extra_keys));
    let cache_namespace =
        extra_keys_to_cache_namespace(Some(&extra_keys), stored.lora_name.as_deref());
    Ok(RawKvEvent::BlockStored {
        block_hashes: hashes(stored.block_hashes)?,
        parent_block_hash: stored.parent_block_hash.map(hash).transpose()?,
        token_ids,
        block_size,
        medium: normalize_medium(stored.medium),
        lora_name: stored.lora_name,
        cache_namespace,
        request_cache_salt: None,
        block_mm_infos: extra_keys_to_block_mm_infos(Some(extra_keys)),
        lookahead_tokens: Some(0),
        group_idx: stored.group_idx,
        kv_cache_spec_kind: stored
            .kv_cache_spec_kind
            .as_deref()
            .map(KvCacheSpecKind::from_wire),
        kv_cache_spec_sliding_window: stored.kv_cache_spec_sliding_window,
        locality: stored.locality.as_deref().map(Locality::from_wire),
        ownership: stored.ownership,
        session_id: stored.session_id,
    })
}

fn hashes(hashes: Vec<pb::BlockHash>) -> Result<Vec<BlockHashValue>> {
    hashes.into_iter().map(hash).collect()
}

fn hash(hash: pb::BlockHash) -> Result<BlockHashValue> {
    use pb::block_hash::Value;
    match hash.value {
        Some(Value::UnsignedValue(value)) => Ok(BlockHashValue::Unsigned(value)),
        Some(Value::SignedValue(value)) => Ok(BlockHashValue::Signed(value)),
        // The ZMQ decoder rejects byte hashes as well.
        Some(Value::Digest(_)) => bail!("byte block hashes are not supported"),
        None => bail!("block hash without a value"),
    }
}

fn extra_key(key: pb::ExtraKeyValue) -> Result<ExtraKeyItem> {
    use pb::extra_key_value::Value;
    Ok(match key.value.context("extra key without a value")? {
        Value::Text(text) => ExtraKeyItem::Hash(text),
        Value::Data(data) => ExtraKeyItem::Bytes(data),
        Value::Integer(value) => ExtraKeyItem::Signed(value),
        Value::Tuple(tuple) => match <[pb::ExtraKeyValue; 2]>::try_from(tuple.items) {
            Ok(
                [
                    pb::ExtraKeyValue {
                        value: Some(Value::Text(hash)),
                    },
                    pb::ExtraKeyValue {
                        value: Some(Value::Integer(offset)),
                    },
                ],
            ) => ExtraKeyItem::HashWithSignedOffset((hash, offset)),
            _ => bail!("unsupported extra key tuple"),
        },
    })
}
