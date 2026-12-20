// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Index tokenless host-tier stores under the identity of the device-tier store of the same block.
//!
//! vLLM's `SimpleCPUOffloadConnector` with `lazy_offload` copies a GPU block to CPU just before the
//! GPU evicts it, and publishes the CPU `BlockStored` with the block hash only: no `token_ids`, no
//! parent and no `extra_keys`, because the request is gone by the time the copy completes.
//! Conversion hashes tokens, so it cannot index such a store, and the router loses each prefix as
//! soon as the GPU evicts it, although vLLM still serves it from CPU.
//!
//! The CPU copy keeps the GPU block's engine hash, and conversion has already computed what the
//! router indexes for the GPU block: its local hash (tokens and lookahead tokens, with the LoRA
//! name, the effective cache namespace and any extra-key fold mixed in) and its parent's engine
//! hash. The fill keeps those per worker rank and engine hash while the device holds the block,
//! one copy per device store until the last device removal, and converts a tokenless host-tier
//! store of a recorded hash from them, without tokens. vLLM publishes the CPU store before the
//! GPU removal of the block it copies (the copy completes before the GPU frees the block).
//!
//! An enabled fill records every device-tier store from a worker rank's first event, because a
//! host copy can only be filled from a store recorded before it: vLLM publishes the first host
//! copy only once the GPU cache has filled, and copies a whole GPU cache of blocks stored before
//! then. A source that never publishes a tokenless host-tier store still pays for the recording:
//! one table probe per device block stored or removed, and one entry per device-resident block.
//! Multimodal device blocks are not recorded. [`TokenlessFillConfig`] turns the fill off and
//! bounds the device blocks tracked per worker rank; a device block beyond the bound is not
//! tracked, and its host copy stays unindexed.

use std::collections::hash_map::Entry;

use dynamo_env_names::router::{
    DYN_KV_EVENTS_FILL_TOKENLESS_OFFLOAD_STORES, DYN_KV_EVENTS_TOKENLESS_FILL_CAPACITY,
};
use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use rustc_hash::FxHashMap;

use super::types::{BlockHashValue, RawKvEvent};
use crate::event::{KvCacheEvent, KvCacheEventData, KvCacheStoreData, KvCacheStoredBlockData};
use crate::placement::{Placement, PlacementEvent};
use crate::residency::StorageTier;

/// Host-tier stores between two debug reports of the counters.
const REPORT_EVERY: u64 = 1 << 16;
/// Tables up to this capacity are not shrunk after removals.
const SHRINK_MIN_CAPACITY: usize = 1 << 12;

/// Configuration of the tokenless host-tier store fill (see `tokenless_fill`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenlessFillConfig {
    /// Fill tokenless host-tier stores. On by default.
    pub enabled: bool,
    /// Most device-tier blocks tracked per worker rank.
    pub capacity: usize,
}

impl Default for TokenlessFillConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            capacity: Self::DEFAULT_CAPACITY,
        }
    }
}

impl TokenlessFillConfig {
    pub const DEFAULT_CAPACITY: usize = 4 << 20;

    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::default()
        }
    }

    /// Read `DYN_KV_EVENTS_FILL_TOKENLESS_OFFLOAD_STORES` and
    /// `DYN_KV_EVENTS_TOKENLESS_FILL_CAPACITY`, where a normalizer is built for an engine source.
    /// An empty value keeps the default, and an invalid one is ignored with a warning.
    pub fn from_env() -> Self {
        Self::from_values(
            std::env::var(DYN_KV_EVENTS_FILL_TOKENLESS_OFFLOAD_STORES)
                .ok()
                .as_deref(),
            std::env::var(DYN_KV_EVENTS_TOKENLESS_FILL_CAPACITY)
                .ok()
                .as_deref(),
        )
    }

    pub(super) fn from_values(enabled: Option<&str>, capacity: Option<&str>) -> Self {
        let mut config = Self::default();
        if let Some(value) = enabled.filter(|value| !value.trim().is_empty()) {
            match dynamo_truthy::parse_bool_opt(value) {
                Some(enabled) => config.enabled = enabled,
                None => tracing::warn!(
                    variable = DYN_KV_EVENTS_FILL_TOKENLESS_OFFLOAD_STORES,
                    value,
                    "Ignoring a non-boolean value; the tokenless offload store fill stays on"
                ),
            }
        }
        if let Some(value) = capacity.map(str::trim).filter(|value| !value.is_empty()) {
            match value.parse::<usize>() {
                Ok(capacity) if capacity > 0 => config.capacity = capacity,
                _ => tracing::warn!(
                    variable = DYN_KV_EVENTS_TOKENLESS_FILL_CAPACITY,
                    value,
                    default = Self::DEFAULT_CAPACITY,
                    "Ignoring a tokenless fill capacity that is not a positive integer"
                ),
            }
        }
        config
    }
}

/// What conversion gave one device-tier block, enough to convert a host copy of it.
#[derive(Debug, Clone, Copy)]
pub(super) struct DeviceBlock {
    /// The block's local hash, with its lookahead, LoRA name, namespace and fold.
    tokens_hash: LocalBlockHash,
    /// The parent's engine hash, when `has_parent`.
    parent: u64,
    has_parent: bool,
    /// Device copies of the hash: vLLM can cache one hash in several blocks and reports a store
    /// and a removal for each.
    copies: u32,
}

impl DeviceBlock {
    fn parent(&self) -> Option<u64> {
        self.has_parent.then_some(self.parent)
    }
}

/// The fill's state in one normalizer. It is derived from the event stream and left out of
/// snapshots, so a restored normalizer starts with empty tables and the default configuration.
#[derive(Debug, Default)]
pub(super) struct TokenlessFill {
    config: TokenlessFillConfig,
    /// One table per worker rank, so a clear drops it in one step.
    workers: FxHashMap<WorkerWithDpRank, FxHashMap<u64, DeviceBlock>>,
    host_stores: u64,
    filled: u64,
    missed: u64,
    skipped_full: u64,
    warned_full: bool,
}

/// A clone keeps the configuration and starts with empty tables, as a restored snapshot does. A
/// listener clones its normalizer to encode a snapshot outside its ingest lock, and copying the
/// tables there, which a snapshot leaves out, would cost up to hundreds of megabytes per worker
/// rank.
impl Clone for TokenlessFill {
    fn clone(&self) -> Self {
        Self::new(self.config)
    }
}

impl TokenlessFill {
    pub(super) fn new(config: TokenlessFillConfig) -> Self {
        Self {
            config,
            ..Self::default()
        }
    }

    /// Record what conversion gave each block of a device-tier store.
    pub(super) fn record_device_store(
        &mut self,
        worker: WorkerWithDpRank,
        store: &KvCacheStoreData,
    ) {
        if !self.config.enabled {
            return;
        }
        let blocks = self.workers.entry(worker).or_default();
        let mut parent = store.parent_hash.map(|hash| hash.0);
        for block in &store.blocks {
            let hash = block.block_hash.0;
            // A host copy could not carry a multimodal block's metadata.
            if block.mm_extra_info.is_none() {
                let tracked = blocks.len();
                match blocks.entry(hash) {
                    Entry::Occupied(mut entry) => {
                        let copies = &mut entry.get_mut().copies;
                        *copies = copies.saturating_add(1);
                    }
                    Entry::Vacant(entry) if tracked < self.config.capacity => {
                        entry.insert(DeviceBlock {
                            tokens_hash: block.tokens_hash,
                            parent: parent.unwrap_or_default(),
                            has_parent: parent.is_some(),
                            copies: 1,
                        });
                    }
                    Entry::Vacant(_) => {
                        self.skipped_full += 1;
                        if !self.warned_full {
                            self.warned_full = true;
                            tracing::warn!(
                                worker_id = worker.worker_id,
                                dp_rank = worker.dp_rank,
                                capacity = self.config.capacity,
                                variable = DYN_KV_EVENTS_TOKENLESS_FILL_CAPACITY,
                                "Tokenless offload store fill is full: host copies of device \
                                 blocks it cannot track stay unindexed"
                            );
                        }
                    }
                }
            }
            parent = Some(hash);
        }
    }

    /// Count a device-tier removal against the recorded copies of each hash.
    pub(super) fn forget_device_blocks(
        &mut self,
        worker: WorkerWithDpRank,
        hashes: &[BlockHashValue],
    ) {
        let Some(blocks) = self.workers.get_mut(&worker) else {
            return;
        };
        for hash in hashes {
            if let Entry::Occupied(mut entry) = blocks.entry(hash.into_u64()) {
                if entry.get().copies > 1 {
                    entry.get_mut().copies -= 1;
                } else {
                    entry.remove();
                }
            }
        }
        // A table keeps its peak allocation; return most of it once it is mostly empty.
        if blocks.capacity() > SHRINK_MIN_CAPACITY && blocks.len() < blocks.capacity() / 4 {
            blocks.shrink_to(blocks.len() * 2);
        }
    }

    /// Drop a worker rank's table: one deallocation, whatever its size.
    pub(super) fn clear(&mut self, worker: WorkerWithDpRank) {
        self.workers.remove(&worker);
    }

    /// Convert a tokenless host-tier store from what was recorded for its hashes. `None` leaves
    /// the store to conversion: it carries tokens, is not of the routed block size, or its first
    /// hash is not recorded. A store of several hashes is converted up to the first hash that is
    /// not recorded or does not continue the chain.
    pub(super) fn fill_host_store(
        &mut self,
        raw: &RawKvEvent,
        tier: StorageTier,
        event_id: u64,
        worker: WorkerWithDpRank,
        kv_block_size: u32,
    ) -> Option<PlacementEvent> {
        let RawKvEvent::BlockStored {
            block_hashes,
            parent_block_hash,
            token_ids,
            block_size,
            block_mm_infos,
            session_id,
            ..
        } = raw
        else {
            return None;
        };
        if !self.config.enabled
            || tier != StorageTier::HostPinned
            || !token_ids.is_empty()
            || *block_size != kv_block_size as usize
            || block_mm_infos.is_some()
            || block_hashes.is_empty()
        {
            return None;
        }
        let recorded = self.workers.get(&worker);
        let mut blocks = Vec::new();
        let mut parent_hash = None;
        let mut previous = None;
        for hash in block_hashes {
            let hash = hash.into_u64();
            let Some(block) = recorded.and_then(|blocks| blocks.get(&hash)) else {
                break;
            };
            let parent = block.parent();
            let continues = match previous {
                // A parent the store names itself must be the device block's.
                None => parent_block_hash.is_none_or(|named| Some(named.into_u64()) == parent),
                Some(previous) => parent == Some(previous),
            };
            if !continues {
                break;
            }
            if previous.is_none() {
                parent_hash = parent.map(ExternalSequenceBlockHash);
                blocks.reserve_exact(block_hashes.len());
            }
            blocks.push(KvCacheStoredBlockData {
                block_hash: ExternalSequenceBlockHash(hash),
                tokens_hash: block.tokens_hash,
                mm_extra_info: None,
            });
            previous = Some(hash);
        }
        self.host_stores += 1;
        self.filled += blocks.len() as u64;
        self.missed += (block_hashes.len() - blocks.len()) as u64;
        if self.host_stores.is_multiple_of(REPORT_EVERY) {
            tracing::debug!(
                host_stores = self.host_stores,
                filled = self.filled,
                missed = self.missed,
                skipped_full = self.skipped_full,
                tracked = self.tracked(),
                "Tokenless host-tier store fill"
            );
        }
        if blocks.is_empty() {
            return None;
        }
        let mut event = PlacementEvent::new(
            Placement::local_worker(worker.worker_id, worker.dp_rank, tier),
            KvCacheEvent {
                event_id,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash,
                    start_position: None,
                    blocks,
                }),
                dp_rank: worker.dp_rank,
            },
        );
        event.session_id.clone_from(session_id);
        Some(event)
    }

    /// Device-tier blocks recorded across worker ranks.
    pub(super) fn tracked(&self) -> usize {
        self.workers.values().map(FxHashMap::len).sum()
    }
}

#[cfg(test)]
impl TokenlessFill {
    /// Host-tier blocks filled and missed, and device-tier blocks not tracked for capacity.
    pub(super) fn counts(&self) -> (u64, u64, u64) {
        (self.filled, self.missed, self.skipped_full)
    }

    pub(super) fn table_capacity(&self, worker: WorkerWithDpRank) -> usize {
        self.workers.get(&worker).map_or(0, FxHashMap::capacity)
    }
}
