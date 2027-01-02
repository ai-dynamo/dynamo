// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Wire-format types for vLLM ZMQ KV event streams.
//!
//! These types mirror the Python `msgspec`-defined structures emitted by vLLM
//! engines over ZMQ PUB sockets. They are independent of the dynamo runtime
//! and can be used by any crate that needs to decode the raw ZMQ payloads.

use std::collections::hash_map::Entry;
use std::sync::Arc;
use std::sync::atomic::AtomicU32;

use rmp_serde as rmps;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::event::{KvCacheEvent, KvCacheEventData, KvCacheRemoveData};
use crate::placement::{Placement, PlacementEvent};
use crate::residency::{KvCacheGroupKind, KvCacheGroupTag, StorageTier};
use dynamo_router_protocol::worker::{DpRank, WorkerWithDpRank};

mod convert;
mod dedup;
#[cfg(test)]
mod dedup_tests;
mod deserialize;
mod extra_keys;
mod filter;
#[cfg(test)]
mod fold_tests;
mod mm_labels;
mod snapshot;
#[cfg(test)]
mod tests;
mod trtllm;
mod types;
mod window;
#[cfg(test)]
mod window_tests;

pub use convert::{
    StoredBlockOptions, convert_event, create_stored_block_from_parts, create_stored_blocks,
    normalize_mm_placeholder_runs, normalize_mm_token_runs,
};
pub use dedup::{EventDedupFilter, EventDedupPolicy};
pub use extra_keys::{
    DYNAMO_CACHE_SALT_PREFIX, extra_keys_to_block_mm_infos, extra_keys_to_cache_namespace,
};
pub use filter::KvCacheSpecKind;
pub use snapshot::ZmqNormalizerSnapshot;
pub use trtllm::IMAGE_ROUTING_UUID_PREFIX;
pub use types::{
    BlockHashValue, ExtraKeyItem, KvEventBatch, KvEventOwnership, KvTokenIds, Locality, RawKvEvent,
    WIDE_TOKEN_SENTINEL,
};

use filter::KvCacheEventMetadata;

pub fn decode_event_batch(payload: &[u8]) -> Result<KvEventBatch, rmps::decode::Error> {
    rmps::from_slice(payload)
}

fn storage_tier_of(raw: &RawKvEvent) -> Option<StorageTier> {
    match raw.medium() {
        None => Some(StorageTier::Device),
        Some(medium) => StorageTier::from_kv_medium(medium),
    }
}

/// A no-op placement event that keeps the event id sequence intact when a
/// store is dropped entirely.
fn empty_removal(event_id: u64, worker: WorkerWithDpRank, tier: StorageTier) -> PlacementEvent {
    PlacementEvent::new(
        Placement::local_worker(worker.worker_id, worker.dp_rank, tier),
        KvCacheEvent {
            event_id,
            data: KvCacheEventData::Removed(KvCacheRemoveData {
                block_hashes: Vec::new(),
            }),
            dp_rank: worker.dp_rank,
        },
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZmqEventNormalizer {
    kv_block_size: u32,
    /// Model's image placeholder token id, when MM-aware routing is active.
    /// Lets `convert_event` normalize vLLM BlockStored events to the canonical
    /// pad_value scheme. `None` for text-only models / non-MM deployments.
    image_token_id: Option<u32>,
    /// Model's video placeholder token id. When an event contains this token,
    /// image and video objects are normalized with modality-aware mapping.
    video_token_id: Option<u32>,
    #[serde(skip)]
    warning_count: Arc<AtomicU32>,
    group_metadata: FxHashMap<(DpRank, u32), KvCacheGroupMetadata>,
    cache_namespaces: FxHashMap<(WorkerWithDpRank, u64), CacheNamespaceState>,
    /// Exclusion of multimodal values the request side cannot reproduce. See
    /// `mm_labels` and [`Self::with_engine_owned_mm_identity`].
    engine_mm: mm_labels::EngineMmState,
    /// Workers that have published at least one full-size block. Once a worker
    /// has proven its block size matches, a smaller `BlockStored` event is a
    /// partial tail (vLLM `--prefix-match-unit` below the block size), not a
    /// misconfiguration, and is filtered quietly instead of warned about.
    full_block_workers: FxHashSet<WorkerWithDpRank>,
    /// Tokens after each block that the worker's registered block hashes
    /// cover. `None` when the source declares no lookahead; then every store
    /// passes. See [`Self::with_hash_lookahead_tokens`]. The registered
    /// source sets it, so a snapshot leaves it out.
    #[serde(skip)]
    hash_lookahead_tokens: Option<u32>,
    /// Workers already warned about a store with a different lookahead, so
    /// each worker warns once.
    #[serde(skip)]
    lookahead_mismatch_workers: FxHashSet<WorkerWithDpRank>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    recurrent_groups: Option<Vec<u32>>,
    /// Which recurrent groups hold their state at a checkpoint hash: one bit
    /// per group of `recurrent_groups`, per storage tier. The engine reports
    /// each group on its own; a checkpoint is published only while every
    /// group is resident in one tier. See [`Self::join_recurrent_groups`].
    #[serde(default, skip_serializing_if = "FxHashMap::is_empty")]
    recurrent_presence: FxHashMap<(WorkerWithDpRank, u64), [u32; STORAGE_TIERS]>,
    /// Stores of one group at one hash and tier beyond the first, keyed by
    /// worker, hash, tier slot and group position. vLLM can cache one hash in
    /// several physical blocks and reports a removal for each, so the group
    /// stays resident until its last copy is removed. Few hashes have an
    /// entry. Unused when `idempotent_stores` is set.
    #[serde(default, skip_serializing_if = "FxHashMap::is_empty")]
    recurrent_copies: FxHashMap<(WorkerWithDpRank, u64, u8, u8), u32>,
    /// The source reports one removal per block however often it stored it,
    /// so repeated stores of a recurrent group are not counted.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    idempotent_stores: bool,
    /// Blocks a declared sliding-window group must hold up to a block for
    /// the engine to resume there, per DP rank and group. Learned from the
    /// group's stores; a worker with none takes the plain join.
    #[serde(default, skip_serializing_if = "FxHashMap::is_empty")]
    window_blocks: FxHashMap<(DpRank, u32), u32>,
    /// Parents of the blocks declared window groups have stored, for the
    /// workers with window groups. See [`window`].
    #[serde(default, skip_serializing_if = "window::HashChain::is_empty")]
    hash_chain: window::HashChain,
    /// Tiers, one bit per tier slot, where a worker with window groups has a
    /// published checkpoint at a hash. Its checkpoints are derived from
    /// more than the event at hand, so the join keeps what it published to
    /// change exactly that.
    #[serde(default, skip_serializing_if = "FxHashMap::is_empty")]
    window_checkpoints: FxHashMap<(WorkerWithDpRank, u64), u8>,
}

const STORAGE_TIERS: usize = 4;

fn tier_slot(tier: StorageTier) -> usize {
    match tier {
        StorageTier::Device => 0,
        StorageTier::HostPinned => 1,
        StorageTier::Disk => 2,
        StorageTier::External => 3,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum CacheNamespaceState {
    Namespaced(Arc<str>),
    Ambiguous,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct KvCacheGroupMetadata {
    kind: KvCacheSpecKind,
    sliding_window: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZmqEventFilterReason {
    IgnoredEvent,
    NonLocalLocality,
    UnknownMedium,
    UnsupportedOwnership,
    UnknownOwnership,
    AmbiguousCacheNamespace,
    NonMainAttentionKind,
    UnknownKind,
    NonMainAttentionGroup,
    UnlearnedGroupIdx,
    PartialBlock,
    UnscopedMultimodalRequest,
    /// A recurrent group's store or removal that neither completed a
    /// checkpoint nor broke a complete one. This is the normal fate of all but
    /// one group's event per checkpoint, not a fault.
    CheckpointUnchanged,
    /// A declared recurrent group's store with no block geometry: the
    /// placeholder payload of a publisher without self-describing offload
    /// events. It names no checkpoint.
    RecurrentPlaceholder,
    /// A declared recurrent group's store whose block size is not the
    /// indexer's. A checkpoint is named by an indexer block hash, so this
    /// store names nothing a router can match.
    RecurrentBlockSize,
    /// A declared recurrent group's store that repeats a hash or names its
    /// own parent. It is malformed, and it changes no checkpoint.
    RecurrentDuplicateHash,
    /// A store whose block hashes cover a different lookahead than the
    /// worker registered. The router hashes requests with the registered
    /// lookahead, so this store names nothing a router can match.
    LookaheadMismatch,
    /// A declared sliding-window group's store that does not say, and was
    /// never told, the window size. Without it no block can be shown to be
    /// a resume point.
    SlidingWindowUnknown,
    /// A lower tier's group event of a worker with a declared window group.
    /// Its checkpoints are joined in the device tier only.
    SlidingWindowLowerTier,
}

impl ZmqEventFilterReason {
    pub fn as_label(self) -> &'static str {
        match self {
            Self::IgnoredEvent => "ignored_event",
            Self::NonLocalLocality => "non_local_locality",
            Self::UnknownMedium => "unknown_medium",
            Self::UnsupportedOwnership => "unsupported_ownership",
            Self::UnknownOwnership => "unknown_ownership",
            Self::AmbiguousCacheNamespace => "ambiguous_cache_namespace",
            Self::NonMainAttentionKind => "non_main_attention_kind",
            Self::UnknownKind => "unknown_kind",
            Self::NonMainAttentionGroup => "non_main_attention_group",
            Self::UnlearnedGroupIdx => "unlearned_group_idx",
            Self::PartialBlock => "partial_block",
            Self::UnscopedMultimodalRequest => "unscoped_multimodal_request",
            Self::CheckpointUnchanged => "checkpoint_unchanged",
            Self::RecurrentPlaceholder => "recurrent_placeholder",
            Self::RecurrentBlockSize => "recurrent_block_size",
            Self::RecurrentDuplicateHash => "recurrent_duplicate_hash",
            Self::LookaheadMismatch => "lookahead_mismatch",
            Self::SlidingWindowUnknown => "sliding_window_unknown",
            Self::SlidingWindowLowerTier => "sliding_window_lower_tier",
        }
    }
}

impl ZmqEventNormalizer {
    pub fn new(kv_block_size: u32) -> Self {
        Self {
            kv_block_size,
            image_token_id: None,
            video_token_id: None,
            warning_count: Arc::new(AtomicU32::new(0)),
            group_metadata: FxHashMap::default(),
            cache_namespaces: FxHashMap::default(),
            engine_mm: mm_labels::EngineMmState::new(false),
            full_block_workers: FxHashSet::default(),
            hash_lookahead_tokens: None,
            lookahead_mismatch_workers: FxHashSet::default(),
            recurrent_groups: None,
            recurrent_presence: FxHashMap::default(),
            recurrent_copies: FxHashMap::default(),
            idempotent_stores: false,
            window_blocks: FxHashMap::default(),
            hash_chain: window::HashChain::default(),
            window_checkpoints: FxHashMap::default(),
        }
    }

    pub fn with_warning_count(kv_block_size: u32, warning_count: Arc<AtomicU32>) -> Self {
        Self {
            kv_block_size,
            image_token_id: None,
            video_token_id: None,
            warning_count,
            group_metadata: FxHashMap::default(),
            cache_namespaces: FxHashMap::default(),
            engine_mm: mm_labels::EngineMmState::new(false),
            full_block_workers: FxHashSet::default(),
            hash_lookahead_tokens: None,
            lookahead_mismatch_workers: FxHashSet::default(),
            recurrent_groups: None,
            recurrent_presence: FxHashMap::default(),
            recurrent_copies: FxHashMap::default(),
            idempotent_stores: false,
            window_blocks: FxHashMap::default(),
            hash_chain: window::HashChain::default(),
            window_checkpoints: FxHashMap::default(),
        }
    }

    /// Opt in only when every downstream consumer supports recurrent checkpoints.
    /// The list must name every recurrent group of the engine: a checkpoint is
    /// published once all of them are resident, and the list also classifies
    /// removals received before stores. It may also name sliding-window
    /// groups: a block is then a checkpoint only where each of them also
    /// holds the window before it; see [`Self::join_window_groups`].
    pub fn with_recurrent_groups(mut self, groups: Option<Vec<u32>>) -> Self {
        self.recurrent_groups = groups.map(|mut groups| {
            groups.sort_unstable();
            groups.dedup();
            groups
        });
        self.recurrent_presence.clear();
        self.recurrent_copies.clear();
        self.window_blocks.clear();
        self.hash_chain.clear();
        self.window_checkpoints.clear();
        self
    }

    /// Mark the source as reporting one removal per block however often it
    /// stored it (SGLang). Repeated stores of a recurrent group are then not
    /// counted, as the publisher's `EventDedupPolicy::SetLike` does for
    /// attention blocks. The default counts them, because vLLM reports a
    /// removal per store.
    pub fn with_idempotent_stores(mut self, idempotent: bool) -> Self {
        self.idempotent_stores = idempotent;
        self.recurrent_copies.clear();
        self
    }

    /// Mark this source as deriving multimodal pad values from engine
    /// identities (sgl-project/sglang#43043). Unmapped multimodal values and
    /// their descendants are excluded. Unflagged sources exclude only values
    /// that did not fit in `u32`.
    pub fn with_engine_owned_mm_identity(mut self, enabled: bool) -> Self {
        self.engine_mm.engine_owned = enabled;
        self
    }

    /// Translate SGLang routing-label spans so every block of this source gets
    /// a Dynamo canonical ID.
    pub fn with_mm_request_cache_scope(mut self, enabled: bool) -> Self {
        self.engine_mm.request_cache_scope = enabled;
        self
    }

    /// Keep an existing index's routing IDs when this source now reports native
    /// block IDs. Media filtering and namespace handling still follow this engine.
    pub fn translate_native_block_ids(&mut self) {
        self.engine_mm.translate_native_ids = true;
    }

    pub fn uses_routing_block_ids(&self) -> bool {
        self.engine_mm.request_cache_scope || self.engine_mm.translate_native_ids
    }

    /// Bound the per-rank exclusion state. Past it a rank falls back to root stores until
    /// its cache is cleared; tests shrink it to exercise that path.
    pub fn with_engine_mm_excluded_capacity(mut self, excluded_capacity: usize) -> Self {
        self.engine_mm.excluded_capacity = excluded_capacity;
        self
    }

    /// Bound mapped engine block residencies across tiers. A live mapping is
    /// never evicted to admit another; new chains fall back to exclusion.
    pub fn with_engine_mm_id_capacity(mut self, id_capacity: usize) -> Self {
        self.engine_mm.id_capacity = id_capacity;
        self
    }

    /// Declare the lookahead the worker registered: the tokens after each
    /// block that its block hashes cover (0 for plain hashes). A store whose
    /// lookahead differs is filtered as
    /// [`ZmqEventFilterReason::LookaheadMismatch`], with one warning per
    /// worker, because no request the router hashes can match it. `None`
    /// checks nothing.
    pub fn with_hash_lookahead_tokens(mut self, lookahead_tokens: Option<u32>) -> Self {
        self.hash_lookahead_tokens = lookahead_tokens;
        self.lookahead_mismatch_workers.clear();
        self
    }

    /// Set the model's image placeholder token id so vLLM BlockStored events
    /// get normalized to the canonical pad_value scheme. No-op for text-only
    /// models (leave unset).
    pub fn with_image_token_id(mut self, image_token_id: Option<u32>) -> Self {
        self.image_token_id = image_token_id;
        self
    }

    pub fn with_video_token_id(mut self, video_token_id: Option<u32>) -> Self {
        self.video_token_id = video_token_id;
        self
    }

    pub fn preprocess(&mut self, raw: RawKvEvent, worker: WorkerWithDpRank) -> Option<RawKvEvent> {
        self.preprocess_with_reason(raw, worker).ok()
    }

    pub fn preprocess_with_reason(
        &mut self,
        raw: RawKvEvent,
        worker: WorkerWithDpRank,
    ) -> Result<RawKvEvent, ZmqEventFilterReason> {
        match raw.ownership() {
            Ok(KvEventOwnership::Framework) => {}
            Ok(KvEventOwnership::Kvcr) => {
                return Err(ZmqEventFilterReason::UnsupportedOwnership);
            }
            Err(_) => return Err(ZmqEventFilterReason::UnknownOwnership),
        }
        self.preprocess_residency_with_reason(raw, worker)
    }

    /// Normalize a version-gated state-agent stream which may contain both
    /// framework and vLLM-enriched KVCR transitions.
    pub fn preprocess_residency_with_reason(
        &mut self,
        mut raw: RawKvEvent,
        worker: WorkerWithDpRank,
    ) -> Result<RawKvEvent, ZmqEventFilterReason> {
        let Ok(ownership) = raw.ownership() else {
            return Err(ZmqEventFilterReason::UnknownOwnership);
        };
        if raw.is_ignored() {
            return Err(ZmqEventFilterReason::IgnoredEvent);
        }

        // Non-local events are dropped by policy (no shared-index consumer yet).
        // Classify them here, before the lower-tier bypass, so the gate covers
        // every tier (including Disk/External). Otherwise the listener would
        // accept the event, burn a next_event_id, and only drop it in
        // conversion, leaving an id gap the event processor mistakes for an
        // engine drop (engines_dropped_events).
        if matches!(raw.locality(), Some(Locality::Remote | Locality::Unknown)) {
            return Err(ZmqEventFilterReason::NonLocalLocality);
        }

        // The kind is resolved first, so that a recurrent event never takes
        // the lower-tier bypass below: it is classified with every other
        // event after the medium check. A store names its kind, and a removal
        // resolves through the group an earlier store taught.
        //
        // Other events are then classified by medium:
        //  - Device / HostPinned (GPU, CPU offload #10368) stay on the normalizer
        //    path so their salted namespaces still propagate.
        //  - Disk / External (STORAGE) framework events can be hash-only and
        //    must not mutate per-group metadata or the salted namespace chain. KVCR
        //    still needs group classification before the conversion bypass.
        //  - Unrecognized media (e.g. vLLM 0.26.0 FS/OBJ) fail closed here so the
        //    listener records an intentional filter. Bypassing to conversion,
        //    which drops them, would instead accept the event, burn a
        //    next_event_id, and leave an id gap the event processor mistakes for
        //    an engine drop -- the same trap the locality gate above avoids.
        let metadata = raw.metadata();
        let is_store = matches!(raw, RawKvEvent::BlockStored { .. });
        // Resolved once. A store's group is learned below, after the medium
        // check, and an event that names its kind does not resolve through
        // what is learned, so this stays the event's kind for the rest of
        // the call.
        let kind = self.resolved_kind(metadata, worker.dp_rank);
        let recurrent = self.reports_checkpoints(kind);
        let recurrent_group = match kind {
            Some((group_idx, _)) if recurrent => group_idx,
            _ => None,
        };
        let mut is_lower_tier = false;
        if let Some(m) = raw.medium() {
            match StorageTier::from_kv_medium(m) {
                Some(StorageTier::Device | StorageTier::HostPinned) => {}
                Some(_) if ownership == KvEventOwnership::Framework && !recurrent => {
                    self.check_mm_namespace(&raw)?;
                    return Ok(raw);
                }
                Some(_) => is_lower_tier = true,
                None => return Err(ZmqEventFilterReason::UnknownMedium),
            }
        }

        // An event of an unrecognized medium is rejected above and teaches
        // nothing.
        if is_store {
            self.learn_metadata(metadata, worker.dp_rank);
        }
        match self.filter_reason(kind, metadata) {
            // A removal names only its group, which a normalizer attached
            // after the store never learned. KVCR residency outlives the
            // attachment, so the removal goes through: hash-only, it applies
            // without a kind, and an owner with no such block is a no-op.
            Some(ZmqEventFilterReason::UnlearnedGroupIdx)
                if ownership == KvEventOwnership::Kvcr
                    && matches!(raw, RawKvEvent::BlockRemoved { .. }) => {}
            Some(reason) => return Err(reason),
            None => {}
        }
        if let Some(group_idx) = recurrent_group {
            if let RawKvEvent::BlockStored {
                block_size,
                block_hashes,
                parent_block_hash,
                ..
            } = &raw
            {
                // A store with no block geometry is the placeholder payload
                // of a publisher without self-describing offload events
                // (vLLM before vllm-project/vllm#62613). Its group is still
                // learned above, so a later removal is recognised as
                // recurrent and changes no checkpoint.
                if *block_size == 0 {
                    return Err(ZmqEventFilterReason::RecurrentPlaceholder);
                }
                // A declared group may be a sliding-window group, whose blocks
                // are resume points only with the window behind them. Until a
                // store names the group's kind, a sized store that does not
                // is filtered rather than taken as recurrent, which would
                // credit every block it names.
                if metadata.kv_cache_spec_kind.is_none()
                    && !self
                        .group_metadata
                        .contains_key(&(worker.dp_rank, group_idx))
                {
                    return Err(ZmqEventFilterReason::UnlearnedGroupIdx);
                }
                // Decided here, apart from the worker's full-block history:
                // that history is about the routed attention group, and a
                // recurrent store must neither prove it nor be judged by it.
                if *block_size != self.kv_block_size as usize {
                    return Err(ZmqEventFilterReason::RecurrentBlockSize);
                }
                // A store that repeats a hash, or names its own parent, is
                // malformed. It is filtered here, before the join, so its
                // group is not remembered as resident.
                if convert::has_duplicate_block_hashes(block_hashes.as_slice(), *parent_block_hash)
                {
                    return Err(ZmqEventFilterReason::RecurrentDuplicateHash);
                }
                if let Some((_, KvCacheSpecKind::SlidingWindow)) = kind {
                    self.learn_window_blocks(metadata, group_idx, worker.dp_rank)?;
                }
            }
            self.check_mm_namespace(&raw)?;
            // Recurrent-group events share positional hashes with the
            // attention group but are not part of its namespace chain: a
            // Mamba store or removal must not mark or delete attention
            // namespace state. Only normalise the empty-string namespace.
            if let RawKvEvent::BlockStored {
                cache_namespace, ..
            } = &mut raw
                && cache_namespace.as_deref() == Some("")
            {
                *cache_namespace = None;
            }
            if storage_tier_of(&raw) != Some(StorageTier::Device)
                && self.has_window_groups(worker.dp_rank)
            {
                return Err(ZmqEventFilterReason::SlidingWindowLowerTier);
            }
            // Decided here, before the caller takes an event id: all but one
            // group's event per checkpoint is filtered, and a filtered event
            // must not leave an id gap.
            return if self.join_recurrent_groups(&mut raw, group_idx, worker) {
                Ok(raw)
            } else {
                Err(ZmqEventFilterReason::CheckpointUnchanged)
            };
        }
        // Only blocks that survived group filtering count toward a worker's
        // full-block history, so a filtered (non-main-attention) group cannot
        // suppress a size-mismatch warning for the routed group. A clear resets
        // the history: the engine behind this worker may come back with a
        // different block size.
        match &raw {
            RawKvEvent::BlockStored {
                block_size,
                token_ids,
                lookahead_tokens,
                medium,
                ..
            } => {
                if let Some(reason) = self.filter_partial_block(*block_size, worker) {
                    return Err(reason);
                }
                // A store without tokens names hashes only and has no
                // lookahead to compare: lower-tier stores, and the
                // placeholders vLLM's CPU offload tier publishes.
                if !is_lower_tier
                    && !token_ids.is_empty()
                    && let Some(reason) =
                        self.filter_lookahead_mismatch(*lookahead_tokens, medium.as_deref(), worker)
                {
                    return Err(reason);
                }
            }
            RawKvEvent::AllBlocksCleared { .. } => {
                self.full_block_workers.remove(&worker);
                // A restarted engine warns again if its lookahead still differs.
                self.lookahead_mismatch_workers.remove(&worker);
                // The clear is published untagged and drops the worker's
                // checkpoints downstream too; the groups start over here.
                self.recurrent_presence
                    .retain(|(known_worker, _), _| *known_worker != worker);
                self.recurrent_copies
                    .retain(|(known_worker, ..), _| *known_worker != worker);
                if !self.window_blocks.is_empty() {
                    self.hash_chain.forget_worker(worker);
                    self.window_checkpoints
                        .retain(|(known_worker, _), _| *known_worker != worker);
                }
            }
            _ => {}
        }

        self.check_mm_namespace(&raw)?;
        if !is_lower_tier {
            self.propagate_cache_namespace(&mut raw, worker)?;
        }
        Ok(raw)
    }

    fn check_mm_namespace(&self, raw: &RawKvEvent) -> Result<(), ZmqEventFilterReason> {
        if (self.engine_mm.engine_owned() || self.engine_mm.request_cache_scope)
            && mm_labels::has_unscoped_media(raw)
        {
            return Err(ZmqEventFilterReason::UnscopedMultimodalRequest);
        }
        Ok(())
    }

    pub fn normalize_preprocessed(
        &mut self,
        raw: RawKvEvent,
        event_id: u64,
        worker: WorkerWithDpRank,
    ) -> Option<PlacementEvent> {
        // Tag before conversion consumes the raw event: what is left of a
        // recurrent group's event after the join names complete checkpoints
        // and is routed to the checkpoint presence table, not the attention
        // tree, whatever shape conversion gives it.
        let kv_cache_group = self.kv_cache_group_tag(raw.metadata(), worker.dp_rank);
        let mut event = if kv_cache_group.is_some() {
            convert::convert_recurrent_event(raw, event_id, worker)?
        } else {
            self.convert_preprocessed(raw, event_id, worker)?
        };
        event.placement.kv_cache_group = kv_cache_group;
        Some(event)
    }

    fn convert_preprocessed(
        &mut self,
        mut raw: RawKvEvent,
        event_id: u64,
        worker: WorkerWithDpRank,
    ) -> Option<PlacementEvent> {
        // Unknown media fail closed in conversion; keep that behavior.
        let Some(tier) = storage_tier_of(&raw) else {
            return convert_event(
                raw,
                event_id,
                self.kv_block_size,
                worker,
                &self.warning_count,
                self.image_token_id,
                self.video_token_id,
            );
        };
        // Engine-owned pads replace the placeholder tokens that vLLM-style
        // normalization rewrites, so only legacy sources use those ids.
        let (image_token_id, video_token_id) =
            if self.engine_mm.engine_owned() || self.engine_mm.request_cache_scope {
                (None, None)
            } else {
                (self.image_token_id, self.video_token_id)
            };
        let convert = |raw| {
            convert_event(
                raw,
                event_id,
                self.kv_block_size,
                worker,
                &self.warning_count,
                image_token_id,
                video_token_id,
            )
        };
        match raw {
            RawKvEvent::BlockStored { .. } => {
                // An excluded store still yields an event so the event id is
                // not mistaken for an engine-side drop.
                if !self.engine_mm.prepare_store(&mut raw, worker, tier) {
                    return Some(empty_removal(event_id, worker, tier));
                }
                let mut event = convert(raw)?;
                if !self.engine_mm.translate_store(&mut event, worker, tier) {
                    event.event.data = KvCacheEventData::Removed(KvCacheRemoveData {
                        block_hashes: Vec::new(),
                    });
                }
                Some(event)
            }
            RawKvEvent::BlockRemoved { .. } => {
                let mut event = convert(raw)?;
                self.engine_mm.translate_remove(&mut event, worker, tier);
                Some(event)
            }
            RawKvEvent::AllBlocksCleared { .. } => {
                self.engine_mm.clear(worker);
                convert(raw)
            }
            RawKvEvent::Ignored => None,
        }
    }

    pub fn normalize(
        &mut self,
        raw: RawKvEvent,
        event_id: u64,
        worker: WorkerWithDpRank,
    ) -> Option<PlacementEvent> {
        let raw = self.preprocess(raw, worker)?;
        self.normalize_preprocessed(raw, event_id, worker)
    }

    /// Filter partial-tail `BlockStored` events from engines whose hash unit is
    /// smaller than the KV block size (vLLM `--prefix-match-unit`).
    ///
    /// vLLM publishes full blocks at the engine block size and the trailing
    /// partial block of a prompt at the hash-unit size. The router can only
    /// index full blocks, so conversion drops the partial one, but it does so
    /// with a block-size-mismatch warning that users read as a misconfiguration.
    /// Once a worker has published a full-size block its block size is known to
    /// match, so a smaller event from that worker is a partial tail and is
    /// filtered here at debug level. A mismatch on the first event from a worker
    /// is left to conversion, which still warns, so a real block-size
    /// misconfiguration stays visible.
    fn filter_partial_block(
        &mut self,
        block_size: usize,
        worker: WorkerWithDpRank,
    ) -> Option<ZmqEventFilterReason> {
        let kv_block_size = self.kv_block_size as usize;
        if block_size == kv_block_size {
            self.full_block_workers.insert(worker);
            return None;
        }
        if block_size < kv_block_size && self.full_block_workers.contains(&worker) {
            tracing::debug!(
                block_size,
                kv_block_size,
                worker_id = worker.worker_id,
                dp_rank = worker.dp_rank,
                "Filtering partial-tail KV block event (hash unit smaller than block size)"
            );
            return Some(ZmqEventFilterReason::PartialBlock);
        }
        None
    }

    /// Filter a store whose lookahead differs from the registered one. vLLM
    /// hashes each block over its tokens and the next `L` tokens when EAGLE,
    /// EAGLE3 or MTP is on, and the router hashes requests with the registered
    /// `L`, so such a store would sit in the index without ever matching.
    /// Dropping it and warning makes the disagreement visible.
    fn filter_lookahead_mismatch(
        &mut self,
        lookahead_tokens: Option<u32>,
        medium: Option<&str>,
        worker: WorkerWithDpRank,
    ) -> Option<ZmqEventFilterReason> {
        let registered = self.hash_lookahead_tokens?;
        let event = lookahead_tokens.unwrap_or(0);
        if event == registered {
            return None;
        }
        if self.lookahead_mismatch_workers.insert(worker) {
            tracing::warn!(
                worker_id = worker.worker_id,
                dp_rank = worker.dp_rank,
                medium,
                event_lookahead_tokens = event,
                registered_lookahead_tokens = registered,
                "Dropping KV store events whose block hashes cover a different lookahead \
                 than the worker registered; the router cannot match these blocks"
            );
        }
        Some(ZmqEventFilterReason::LookaheadMismatch)
    }

    fn learn_metadata(&mut self, metadata: KvCacheEventMetadata, dp_rank: DpRank) {
        let (Some(group_idx), Some(kind)) = (metadata.group_idx, metadata.kv_cache_spec_kind)
        else {
            return;
        };

        // A store that names the kind but not the window keeps the window
        // learned for the group.
        let sliding_window = metadata.kv_cache_spec_sliding_window.or_else(|| {
            self.group_metadata
                .get(&(dp_rank, group_idx))
                .filter(|learned| learned.kind == kind)
                .and_then(|learned| learned.sliding_window)
        });
        self.group_metadata.insert(
            (dp_rank, group_idx),
            KvCacheGroupMetadata {
                kind,
                sliding_window,
            },
        );
    }

    /// Learn from a declared window group's store how many blocks the group
    /// must hold up to a block for the engine to resume there: the window
    /// rounded up to whole blocks. vLLM needs `ceil((W - 1) / B)` blocks and
    /// SGLang `ceil(W / B)`; the larger is used, so a worker is never
    /// credited a block its engine cannot resume from.
    fn learn_window_blocks(
        &mut self,
        metadata: KvCacheEventMetadata,
        group_idx: u32,
        dp_rank: DpRank,
    ) -> Result<(), ZmqEventFilterReason> {
        let window = metadata.kv_cache_spec_sliding_window.or_else(|| {
            self.group_metadata
                .get(&(dp_rank, group_idx))
                .and_then(|learned| learned.sliding_window)
        });
        let Some(window) = window.filter(|&window| window > 0) else {
            return Err(ZmqEventFilterReason::SlidingWindowUnknown);
        };
        let blocks = window.div_ceil(self.kv_block_size.max(1));
        self.window_blocks.insert((dp_rank, group_idx), blocks);
        Ok(())
    }

    /// Whether a declared group of the DP rank is a window group with a
    /// learned block count, so its checkpoints go through
    /// [`Self::join_window_groups`].
    fn has_window_groups(&self, dp_rank: DpRank) -> bool {
        !self.window_blocks.is_empty()
            && self.recurrent_groups.as_ref().is_some_and(|groups| {
                groups
                    .iter()
                    .any(|group| self.window_blocks.contains_key(&(dp_rank, *group)))
            })
    }

    fn propagate_cache_namespace(
        &mut self,
        raw: &mut RawKvEvent,
        worker: WorkerWithDpRank,
    ) -> Result<(), ZmqEventFilterReason> {
        // vLLM's CPU offload tier republishes device hashes without their salt
        // (#18052). Its stores and evictions refer to a lower-tier copy of the
        // device block, so they must not demote or drop the device namespace.
        // Limit the removal skip to Framework: KVCR events also reach this
        // function through the cache-owner normalizer, and every KVCR event is
        // HostPinned or lower, so that map never sees a device store. Skipping
        // a salted KVCR removal would leak the entry until AllBlocksCleared.
        let host_pinned = storage_tier_of(raw) == Some(StorageTier::HostPinned);
        let skip_host_pinned_removal =
            host_pinned && matches!(raw.ownership(), Ok(KvEventOwnership::Framework));
        match raw {
            RawKvEvent::BlockStored {
                block_hashes,
                parent_block_hash,
                cache_namespace,
                request_cache_salt,
                ..
            } => {
                let explicit_namespace = request_cache_salt.is_some();
                let cache_namespace = request_cache_salt.as_mut().unwrap_or(cache_namespace);
                if cache_namespace.as_deref() == Some("") {
                    *cache_namespace = None;
                }
                let namespace = if let Some(namespace) = cache_namespace.as_deref() {
                    parent_block_hash
                        .as_ref()
                        .and_then(|parent| {
                            self.cache_namespaces.get(&(worker, (*parent).into_u64()))
                        })
                        .and_then(|state| match state {
                            CacheNamespaceState::Namespaced(parent_namespace)
                                if parent_namespace.as_ref() == namespace =>
                            {
                                Some(Arc::clone(parent_namespace))
                            }
                            _ => None,
                        })
                        .or_else(|| Some(Arc::from(namespace)))
                } else if let Some(parent) =
                    parent_block_hash.as_ref().filter(|_| !explicit_namespace)
                {
                    match self.cache_namespaces.get(&(worker, (*parent).into_u64())) {
                        Some(CacheNamespaceState::Namespaced(namespace)) => {
                            *cache_namespace = Some(namespace.to_string());
                            Some(Arc::clone(namespace))
                        }
                        Some(CacheNamespaceState::Ambiguous) => {
                            return Err(ZmqEventFilterReason::AmbiguousCacheNamespace);
                        }
                        None => {
                            // Deliberately preserve the unsalted interpretation when a
                            // listener joins in the middle of a chain. The vLLM wire
                            // format cannot distinguish an unknown salted parent from a
                            // genuinely unsalted one, and retaining every unsalted block
                            // here would duplicate the index on the event hot path. The
                            // backend still enforces its own cache isolation; this narrow
                            // fail-open case can only pollute the router overlap score.
                            None
                        }
                    }
                } else {
                    None
                };

                if let Some(namespace) = namespace {
                    let state = CacheNamespaceState::Namespaced(namespace);
                    for block_hash in block_hashes.iter() {
                        self.cache_namespaces
                            .entry((worker, (*block_hash).into_u64()))
                            .and_modify(|existing| {
                                if *existing != state {
                                    *existing = CacheNamespaceState::Ambiguous;
                                }
                            })
                            .or_insert_with(|| state.clone());
                    }
                } else if !host_pinned {
                    // Do not retain every unsalted block. If this hash already
                    // belongs to a namespace, however, fail closed on future
                    // propagation because the external hash is now ambiguous.
                    for block_hash in block_hashes.iter() {
                        if let Some(existing) = self
                            .cache_namespaces
                            .get_mut(&(worker, (*block_hash).into_u64()))
                        {
                            *existing = CacheNamespaceState::Ambiguous;
                        }
                    }
                }
            }
            RawKvEvent::BlockRemoved { .. } if skip_host_pinned_removal => {}
            RawKvEvent::BlockRemoved { block_hashes, .. } => {
                for block_hash in block_hashes.iter() {
                    let key = (worker, (*block_hash).into_u64());
                    if !matches!(
                        self.cache_namespaces.get(&key),
                        Some(CacheNamespaceState::Ambiguous)
                    ) {
                        self.cache_namespaces.remove(&key);
                    }
                }
            }
            RawKvEvent::AllBlocksCleared { .. } => {
                self.cache_namespaces
                    .retain(|(known_worker, _), _| *known_worker != worker);
            }
            RawKvEvent::Ignored => {}
        }
        Ok(())
    }

    /// Resolve the event's KV cache group kind from the explicit field or the
    /// per-(dp_rank, group_idx) metadata learned from earlier stores.
    fn resolved_kind(
        &self,
        metadata: KvCacheEventMetadata,
        dp_rank: DpRank,
    ) -> Option<(Option<u32>, KvCacheSpecKind)> {
        if let Some(kind) = metadata.kv_cache_spec_kind {
            return Some((metadata.group_idx, kind));
        }
        let group_idx = metadata.group_idx?;
        self.group_metadata
            .get(&(dp_rank, group_idx))
            .map(|learned| (Some(group_idx), learned.kind))
            .or_else(|| {
                self.recurrent_groups
                    .as_ref()
                    .filter(|groups| groups.contains(&group_idx))
                    .map(|_| (Some(group_idx), KvCacheSpecKind::Mamba))
            })
    }

    /// Group index of an event that belongs to a recurrent state group. Only
    /// these non-main-attention groups are kept; see [`Self::filter_reason`].
    fn recurrent_group(&self, metadata: KvCacheEventMetadata, dp_rank: DpRank) -> Option<u32> {
        let kind = self.resolved_kind(metadata, dp_rank);
        if self.reports_checkpoints(kind) {
            kind?.0
        } else {
            None
        }
    }

    /// Whether events of `kind` name points the engine can resume from, and
    /// so go through [`Self::join_recurrent_groups`]. A recurrent group
    /// always does. A sliding-window group does only when the worker declared
    /// it, as it is otherwise only filtered: the join then decides from its
    /// per-block events where the whole window is cached.
    fn reports_checkpoints(&self, kind: Option<(Option<u32>, KvCacheSpecKind)>) -> bool {
        match kind {
            Some((_, KvCacheSpecKind::Mamba)) => true,
            Some((Some(group_idx), KvCacheSpecKind::SlidingWindow)) => self
                .recurrent_groups
                .as_ref()
                .is_some_and(|groups| groups.contains(&group_idx)),
            _ => false,
        }
    }

    /// Tag for the event that is left of a recurrent group's event after
    /// [`Self::join_recurrent_groups`]: it names complete checkpoints.
    pub(crate) fn kv_cache_group_tag(
        &self,
        metadata: KvCacheEventMetadata,
        dp_rank: DpRank,
    ) -> Option<KvCacheGroupTag> {
        // Without declared groups no recurrent event passes `preprocess`, so
        // nothing is tagged, and the group lookup is skipped.
        self.recurrent_groups.as_ref()?;
        self.recurrent_group(metadata, dp_rank)
            .map(|_| KvCacheGroupTag {
                kind: KvCacheGroupKind::RecurrentCheckpoint,
            })
    }

    /// Fold one recurrent group's store or removal into the worker's
    /// checkpoint presence, and keep in `raw` only the hashes whose checkpoint
    /// changed: on a store, those where this was the last group missing in
    /// the event's tier; on a removal, those that were complete until now.
    /// Returns false when no checkpoint changed.
    ///
    /// An engine can resume only where every recurrent group holds its state,
    /// and it reports each group on its own. Joining them here means one
    /// event per checkpoint on the event plane instead of one per group, and
    /// consumers keep no per-group state.
    ///
    /// A group's stores at one hash and tier are counted, as the publisher
    /// counts attention stores: vLLM can cache one hash in several physical
    /// blocks and reports a removal for each, so the group leaves only with
    /// its last copy. A source with idempotent stores is set-like instead.
    fn join_recurrent_groups(
        &mut self,
        raw: &mut RawKvEvent,
        group_idx: u32,
        worker: WorkerWithDpRank,
    ) -> bool {
        let (Some(tier), Some(groups)) = (storage_tier_of(raw), self.recurrent_groups.as_ref())
        else {
            return false;
        };
        // A group outside the list, or more groups than bits, can never be
        // shown complete: publish nothing rather than guess.
        let (Some(position), true) = (
            groups.iter().position(|&group| group == group_idx),
            groups.len() <= u32::BITS as usize,
        ) else {
            return false;
        };
        let slot = tier_slot(tier);
        let bit = 1u32 << position;
        let complete = u32::MAX >> (u32::BITS as usize - groups.len());
        // Window groups make a checkpoint depend on the blocks before it as
        // well; a worker without any keeps the per-hash join below.
        if !self.window_blocks.is_empty() {
            let windows: Vec<(u32, u32)> = groups
                .iter()
                .enumerate()
                .filter_map(|(position, group)| {
                    self.window_blocks
                        .get(&(worker.dp_rank, *group))
                        .map(|&blocks| (1u32 << position, blocks))
                })
                .collect();
            if !windows.is_empty() {
                return self.join_window_groups(raw, tier, position, complete, &windows, worker);
            }
        }
        let is_counted = !self.idempotent_stores;
        let presence = &mut self.recurrent_presence;
        let copies = &mut self.recurrent_copies;
        // `position` is below 32 and `slot` below `STORAGE_TIERS`.
        let copy_key = |hash: u64| (worker, hash, slot as u8, position as u8);
        match raw {
            // The caller has filtered a store that repeats a hash.
            RawKvEvent::BlockStored { block_hashes, .. } => {
                block_hashes.retain(|hash| {
                    let hash = (*hash).into_u64();
                    let resident = &mut presence.entry((worker, hash)).or_default()[slot];
                    if *resident & bit != 0 {
                        // Another physical block of a group that is already
                        // resident: no checkpoint changes.
                        if is_counted {
                            *copies.entry(copy_key(hash)).or_default() += 1;
                        }
                        return false;
                    }
                    *resident |= bit;
                    *resident == complete
                });
                !block_hashes.is_empty()
            }
            RawKvEvent::BlockRemoved { block_hashes, .. } => {
                block_hashes.retain(|hash| {
                    let hash = (*hash).into_u64();
                    // One probe: the entry is also what a last group removes.
                    let Entry::Occupied(mut entry) = presence.entry((worker, hash)) else {
                        return false;
                    };
                    let tiers = entry.get_mut();
                    if tiers[slot] & bit == 0 {
                        return false;
                    }
                    // Most hashes have one copy, and a source with idempotent
                    // stores counts none: skip the probe while no copy is
                    // counted.
                    if !copies.is_empty()
                        && let Entry::Occupied(mut extra) = copies.entry(copy_key(hash))
                    {
                        // The engine still holds this group's state in
                        // another block.
                        *extra.get_mut() -= 1;
                        if *extra.get() == 0 {
                            extra.remove();
                        }
                        return false;
                    }
                    let was_complete = tiers[slot] == complete;
                    tiers[slot] &= !bit;
                    if tiers.iter().all(|resident| *resident == 0) {
                        entry.remove();
                    }
                    was_complete
                });
                !block_hashes.is_empty()
            }
            RawKvEvent::AllBlocksCleared { .. } | RawKvEvent::Ignored => true,
        }
    }

    /// [`Self::join_recurrent_groups`] for a worker with sliding-window
    /// groups. `windows` holds each window group's bit and block count.
    ///
    /// A hash is a checkpoint in a tier when every declared group holds it
    /// there and each window group also holds the blocks before it, up to its
    /// block count or the start of the sequence (see [`window`]). A window
    /// group's store or removal at one block can so change the checkpoints of
    /// the blocks after it, up to one window further. Storing only adds
    /// blocks and parents and removing only takes blocks away, so a store
    /// only adds checkpoints and a removal only ends them: `raw` keeps its
    /// kind and is rewritten to name exactly the hashes whose checkpoint
    /// changed.
    ///
    /// Only the device tier is joined: a parent learned from a device store
    /// can make a lower tier's block a checkpoint, and an event can only
    /// publish checkpoints of its own tier. `preprocess` filters a window
    /// worker's lower-tier group events before they get here.
    ///
    /// Parents are learned from a window group's stores. A store names its first block's parent, and its blocks follow each
    /// other, unless the engine left out blocks it holds no state for (vLLM
    /// skips the blocks before the window). The event's tokens still cover
    /// them, so when the tokens are not exactly one block per hash, the first
    /// block's parent is left unknown.
    fn join_window_groups(
        &mut self,
        raw: &mut RawKvEvent,
        tier: StorageTier,
        position: usize,
        complete: u32,
        windows: &[(u32, u32)],
        worker: WorkerWithDpRank,
    ) -> bool {
        let slot = tier_slot(tier);
        let bit = 1u32 << position;
        let window_mask = windows.iter().fold(0, |mask, &(bit, _)| mask | bit);
        let widest = windows.iter().map(|&(_, blocks)| blocks).max().unwrap_or(1);
        // How far after a changed block checkpoints can change: a recurrent
        // group's block is only its own checkpoint.
        let reach_after = windows
            .iter()
            .find(|&&(window_bit, _)| window_bit == bit)
            .map_or(0, |&(_, blocks)| blocks.saturating_sub(1));
        let is_window = windows.iter().any(|&(window_bit, _)| window_bit == bit);
        let is_counted = !self.idempotent_stores;
        let copy_key = |hash: u64| (worker, hash, slot as u8, position as u8);
        // Blocks whose checkpoint may have changed, and how many blocks after
        // each can have changed with it.
        let mut changed: Vec<(u64, u32)> = Vec::new();
        let is_store = match raw {
            RawKvEvent::BlockStored {
                block_hashes,
                parent_block_hash,
                token_ids,
                block_size,
                lookahead_tokens,
                ..
            } => {
                // The caller has filtered a store that repeats a hash.
                debug_assert!(!convert::has_duplicate_block_hashes(
                    block_hashes.as_slice(),
                    *parent_block_hash
                ));
                let covered =
                    block_hashes.len() * *block_size + lookahead_tokens.unwrap_or(0) as usize;
                let mut parent = (is_window && token_ids.len() == covered).then(|| {
                    parent_block_hash.map_or(window::Parent::Root, |hash| {
                        window::Parent::Block(hash.into_u64())
                    })
                });
                for hash in block_hashes.iter() {
                    let hash = hash.into_u64();
                    // A new parent lengthens every chain through the block.
                    let linked =
                        parent.is_some_and(|parent| self.hash_chain.link(worker, hash, parent));
                    if is_window {
                        parent = Some(window::Parent::Block(hash));
                    }
                    let resident =
                        &mut self.recurrent_presence.entry((worker, hash)).or_default()[slot];
                    if *resident & bit == 0 {
                        *resident |= bit;
                        changed.push((hash, reach_after.max(u32::from(linked) * (widest - 1))));
                    } else {
                        if is_counted {
                            *self.recurrent_copies.entry(copy_key(hash)).or_default() += 1;
                        }
                        if linked {
                            changed.push((hash, widest - 1));
                        }
                    }
                }
                true
            }
            RawKvEvent::BlockRemoved { block_hashes, .. } => {
                for hash in block_hashes.iter() {
                    let hash = hash.into_u64();
                    let Entry::Occupied(mut entry) = self.recurrent_presence.entry((worker, hash))
                    else {
                        continue;
                    };
                    let tiers = entry.get_mut();
                    if tiers[slot] & bit == 0 {
                        continue;
                    }
                    if !self.recurrent_copies.is_empty()
                        && let Entry::Occupied(mut extra) =
                            self.recurrent_copies.entry(copy_key(hash))
                    {
                        *extra.get_mut() -= 1;
                        if *extra.get() == 0 {
                            extra.remove();
                        }
                        continue;
                    }
                    tiers[slot] &= !bit;
                    if tiers.iter().all(|resident| *resident == 0) {
                        entry.remove();
                        // No group holds the block any more: its parent is
                        // learned again if it comes back. Its children keep
                        // theirs.
                        self.hash_chain.unlink(worker, hash);
                    }
                    changed.push((hash, reach_after));
                }
                false
            }
            RawKvEvent::AllBlocksCleared { .. } | RawKvEvent::Ignored => return true,
        };

        // The changed blocks and the blocks after them that can be affected,
        // parents first. A group's window passes only through blocks that
        // hold the group, so the walk stops at blocks that hold no window
        // group. It does not stop at a block that lacks only some of them:
        // with windows of different widths, a wider group's window reaches
        // past the blocks a narrower group does not hold.
        let mut candidates: Vec<u64> = Vec::new();
        let mut farthest: FxHashMap<u64, u32> = FxHashMap::default();
        let mut queue: std::collections::VecDeque<(u64, u32)> = changed.into();
        while let Some((hash, after)) = queue.pop_front() {
            match farthest.entry(hash) {
                Entry::Occupied(mut seen) => {
                    if *seen.get() >= after {
                        continue;
                    }
                    seen.insert(after);
                }
                Entry::Vacant(seen) => {
                    seen.insert(after);
                    candidates.push(hash);
                }
            }
            if after == 0 {
                continue;
            }
            for &child in self.hash_chain.children(worker, hash) {
                let holds_a_window = self
                    .recurrent_presence
                    .get(&(worker, child))
                    .is_some_and(|tiers| tiers[slot] & window_mask != 0);
                if holds_a_window {
                    queue.push_back((child, after - 1));
                }
            }
        }

        let presence = &self.recurrent_presence;
        let chain = &self.hash_chain;
        let mut memos: Vec<FxHashMap<u64, u32>> = vec![FxHashMap::default(); windows.len()];
        let tier_bit = 1u8 << slot;
        let mut flipped: Vec<u64> = Vec::new();
        for hash in candidates {
            let resident = presence.get(&(worker, hash)).map_or(0, |tiers| tiers[slot]);
            let is_checkpoint = resident == complete
                && windows
                    .iter()
                    .zip(memos.iter_mut())
                    .all(|(&(window_bit, blocks), memo)| {
                        let present = |block: u64| {
                            presence
                                .get(&(worker, block))
                                .is_some_and(|tiers| tiers[slot] & window_bit != 0)
                        };
                        let parent = |block: u64| chain.parent(worker, block);
                        window::window_reach(blocks, hash, present, parent, memo) >= blocks
                    });
            // A store cannot end a checkpoint nor a removal add one; see
            // above.
            if is_checkpoint != is_store {
                continue;
            }
            match self.window_checkpoints.entry((worker, hash)) {
                Entry::Occupied(mut published) => {
                    let was_checkpoint = *published.get() & tier_bit != 0;
                    if was_checkpoint == is_checkpoint {
                        continue;
                    }
                    *published.get_mut() ^= tier_bit;
                    if *published.get() == 0 {
                        published.remove();
                    }
                }
                Entry::Vacant(published) => {
                    if !is_checkpoint {
                        continue;
                    }
                    published.insert(tier_bit);
                }
            }
            flipped.push(hash);
        }

        match raw {
            RawKvEvent::BlockStored {
                block_hashes,
                parent_block_hash,
                ..
            } => {
                // Checkpoints are published as single blocks.
                *parent_block_hash = None;
                *block_hashes = flipped.into_iter().map(BlockHashValue::Unsigned).collect();
                !block_hashes.is_empty()
            }
            RawKvEvent::BlockRemoved { block_hashes, .. } => {
                *block_hashes = flipped.into_iter().map(BlockHashValue::Unsigned).collect();
                !block_hashes.is_empty()
            }
            RawKvEvent::AllBlocksCleared { .. } | RawKvEvent::Ignored => true,
        }
    }

    fn filter_reason(
        &self,
        kind: Option<(Option<u32>, KvCacheSpecKind)>,
        metadata: KvCacheEventMetadata,
    ) -> Option<ZmqEventFilterReason> {
        match kind {
            // A recurrent group's events are kept only when the worker
            // declared the group: `join_recurrent_groups` then folds them
            // into checkpoint events. Every other recurrent event is filtered
            // like any group that is not main attention.
            Some((_, KvCacheSpecKind::Mamba)) => {
                if self.recurrent_groups.as_ref().is_some_and(|groups| {
                    metadata
                        .group_idx
                        .is_some_and(|group| groups.contains(&group))
                }) {
                    None
                } else if metadata.kv_cache_spec_kind.is_some() {
                    Some(ZmqEventFilterReason::NonMainAttentionKind)
                } else {
                    Some(ZmqEventFilterReason::NonMainAttentionGroup)
                }
            }
            // A declared window group names resume points, like a recurrent
            // group; see `reports_checkpoints`.
            kind @ Some((_, KvCacheSpecKind::SlidingWindow)) if self.reports_checkpoints(kind) => {
                None
            }
            Some((_, kind)) if kind.is_main_attention() => None,
            Some((_, KvCacheSpecKind::Unknown)) => Some(ZmqEventFilterReason::UnknownKind),
            // Named by the event, or learned from an earlier store of its group.
            Some(_) if metadata.kv_cache_spec_kind.is_some() => {
                Some(ZmqEventFilterReason::NonMainAttentionKind)
            }
            Some(_) => Some(ZmqEventFilterReason::NonMainAttentionGroup),
            None => {
                let group_idx = metadata.group_idx?;
                if group_idx == 0 && self.recurrent_groups.is_none() {
                    None
                } else {
                    Some(ZmqEventFilterReason::UnlearnedGroupIdx)
                }
            }
        }
    }
}
