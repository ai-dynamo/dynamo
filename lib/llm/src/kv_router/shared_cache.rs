// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared KV cache client for Mooncake-backed L3 caches (SGLang HiCache and vLLM
//! `MooncakeStoreConnector`).
//!
//! This client:
//! 1. Reads Mooncake cache layout metadata published by SGLang or vLLM workers in runtime config.
//! 2. Recomputes the logical block/page hashes from request tokens using the
//!    engine's exact token -> block-hash algorithm.
//! 3. Expands those logical hashes into concrete Mooncake object keys (or logical
//!    page keys for SGLang `linker` / vLLM `logical_page` layouts).
//! 4. Tracks object residency from the Mooncake master's KV event stream.

use std::borrow::Cow;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::time::Duration;

use arc_swap::ArcSwapOption;
use async_trait::async_trait;
use dashmap::{DashMap, DashSet};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio_util::sync::CancellationToken;

use crate::{
    kv_router::{
        metrics::RoutingOverheadMetrics,
        vllm_block_hash::{
            DEFAULT_NONE_HASH_SEED, VllmHashAlgo, block_hash_hex_to_external_u64, hash_vllm_blocks,
            init_none_hash,
        },
    },
    utils::zmq::{connect_sub_socket, multipart_message},
};
use dynamo_kv_events::{residency::StorageTier, zmq_wire::DYNAMO_CACHE_SALT_PREFIX};
use dynamo_kv_hashing::ExternalSequenceBlockHash;
use dynamo_kv_indexer::host::{
    KvRouterError, SessionPrefixIndexer, SessionResidencyOwner, SharedCacheBackend,
};
use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
use dynamo_router_protocol::worker::WorkerId;
use dynamo_scheduler::host::SharedKvCache;
use dynamo_state_sync::runtime_configs::RuntimeConfigWatch;
use dynamo_worker_selection::host::SharedCacheHits;

const SGLANG_HICACHE_MOONCAKE_RUNTIME_KEY: &str = "sglang_hicache_mooncake";
pub const VLLM_MOONCAKE_STORE_RUNTIME_KEY: &str = "vllm_mooncake_store";
const MOONCAKE_EVENT_RECONNECT_DELAY: Duration = Duration::from_secs(1);
const MAX_MOONCAKE_INDEX_ENTRIES: usize = 1_000_000;
/// Upper bound on expanded per-shard vLLM `PoolKey` prefixes per block.
const MAX_VLLM_LOOKUP_PREFIXES: usize = 16_384;
/// SGLang's default HiCache `prefetch_threshold`, in tokens.
const SGLANG_DEFAULT_PREFETCH_THRESHOLD: u32 = 256;

#[derive(Debug, Clone, Deserialize, Serialize)]
struct SglangHicacheMooncakeConfig {
    backend: String,
    #[serde(default)]
    tenant_id: String,
    page_size: u32,
    tp_size: u32,
    pp_size: u32,
    is_mla_model: bool,
    is_eagle: bool,
    #[serde(default)]
    tp_lcm_size: Option<u32>,
    should_split_heads: bool,
    #[serde(default)]
    extra_backend_tag: Option<String>,
    /// Full prefix SGLang's MooncakeStore prepends to stored keys (backend tag and model
    /// name). Absent from workers that predate it.
    #[serde(default)]
    key_prefix: Option<String>,
    #[serde(default)]
    kv_events_endpoint: Option<String>,
    /// `hicache` (default) or `linker` for SGLang's direct external linker.
    #[serde(default)]
    key_layout: Option<String>,
    /// Fewest tokens SGLang loads from Mooncake for one request; it skips shorter
    /// hits. Absent from workers that predate it.
    #[serde(default)]
    prefetch_threshold: Option<u32>,
}

impl SglangHicacheMooncakeConfig {
    fn has_same_layout(&self, other: &Self) -> bool {
        self.backend == other.backend
            && self.tenant_id() == other.tenant_id()
            && self.page_size == other.page_size
            && self.tp_size == other.tp_size
            && self.pp_size == other.pp_size
            && self.is_mla_model == other.is_mla_model
            && self.is_eagle == other.is_eagle
            && self.tp_lcm_size == other.tp_lcm_size
            && self.should_split_heads == other.should_split_heads
            && self.extra_backend_tag == other.extra_backend_tag
            && self.key_prefix == other.key_prefix
            && self.key_layout == other.key_layout
    }

    fn key_layout(&self) -> MooncakeKeyLayout {
        if self.key_layout.as_deref() == Some("linker") {
            MooncakeKeyLayout::Linker
        } else {
            MooncakeKeyLayout::Hicache
        }
    }

    fn tenant_id(&self) -> &str {
        tenant_or_default(&self.tenant_id)
    }

    /// Tokens SGLang must find in Mooncake before it loads any, or `None` for the linker
    /// layout, which publishes no threshold.
    fn effective_prefetch_threshold(&self) -> Option<u32> {
        match self.key_layout() {
            // Compatibility with workers before v1.8, which omit the field: assume
            // SGLang's default. TODO(v1.10): remove when v1.7 leaves the N-2 window.
            MooncakeKeyLayout::Hicache => Some(
                self.prefetch_threshold
                    .unwrap_or(SGLANG_DEFAULT_PREFETCH_THRESHOLD)
                    .max(self.page_size),
            ),
            MooncakeKeyLayout::Linker
            | MooncakeKeyLayout::VllmLogicalPage
            | MooncakeKeyLayout::VllmLogicalNamespace => self.prefetch_threshold,
        }
    }

    /// Prefix used for both physical keys and group IDs. Older workers publish only the
    /// backend tag, so fall back to it when `key_prefix` is absent.
    fn effective_key_prefix(&self) -> Option<&str> {
        self.key_prefix.as_deref().or_else(|| {
            self.extra_backend_tag
                .as_deref()
                .filter(|tag| !tag.is_empty())
        })
    }
}

fn tenant_or_default(id: &str) -> &str {
    if id.is_empty() { "default" } else { id }
}

fn default_vllm_hash_algo() -> String {
    "sha256".to_string()
}

fn default_one() -> u32 {
    1
}

fn default_true() -> bool {
    true
}

fn default_group_ids() -> Vec<u32> {
    vec![0]
}

/// Layout metadata advertised by vLLM workers running `MooncakeStoreConnector`
/// (directly or wrapped inside `MultiConnector` / `PdConnector`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct VllmMooncakeStoreConfig {
    pub model_name: String,
    pub block_size: u32,
    #[serde(default = "default_vllm_hash_algo")]
    pub hash_algo: String,
    #[serde(default)]
    pub none_hash_seed: Option<String>,
    #[serde(default)]
    pub tenant_id: String,
    #[serde(default = "default_one")]
    pub tp_size: u32,
    #[serde(default = "default_one")]
    pub pp_size: u32,
    #[serde(default = "default_one")]
    pub pcp_size: u32,
    #[serde(default = "default_one")]
    pub dcp_size: u32,
    #[serde(default)]
    pub is_mla_model: bool,
    #[serde(default)]
    pub tp_replication_factor: Option<u32>,
    #[serde(default = "default_group_ids")]
    pub group_ids: Vec<u32>,
    #[serde(default)]
    pub cache_prefix: String,
    #[serde(default)]
    pub store_namespace: String,
    /// Exact prefixes prepended before `@{chunk_hash}`. When non-empty in
    /// `rank_local` mode, used directly instead of deriving rank prefixes.
    #[serde(default)]
    pub key_prefixes: Option<Vec<String>>,
    /// `"rank_local"` (default) or `"logical_page"`.
    #[serde(default)]
    pub key_layout: Option<String>,
    /// Store objects per page for each pipeline stage and KV cache group under
    /// `logical_page` (vLLM's Store shard count); a page counts only once all are stored.
    #[serde(default)]
    pub store_shard_count: Option<u32>,
    #[serde(default)]
    pub kv_events_endpoint: Option<String>,
    #[serde(default)]
    pub prefetch_threshold: Option<u32>,
    /// Mirrors vLLM `MooncakeStoreConnector`'s `enable_lookup` setting (default `true`).
    #[serde(default = "default_true")]
    pub enable_lookup: bool,
    #[serde(default)]
    pub use_eagle: bool,
    #[serde(default)]
    pub num_hash_lookahead_tokens: u32,
}

impl VllmMooncakeStoreConfig {
    /// Validate layout and hashing settings before advertising or querying.
    pub fn validate(&self) -> Result<(), String> {
        if self.block_size == 0 {
            return Err("block_size must be greater than 0".to_string());
        }
        let algo = VllmHashAlgo::parse(&self.hash_algo).ok_or_else(|| {
            format!(
                "unsupported hash_algo {:?}, expected 'sha256' or 'sha256_cbor'",
                self.hash_algo
            )
        })?;
        if init_none_hash(algo, self.effective_none_hash_seed()).is_none() {
            return Err(
                "none_hash_seed cannot be encoded for the configured hash_algo".to_string(),
            );
        }
        if let Some(layout) = self.key_layout.as_deref()
            && layout != "rank_local"
            && layout != "logical_page"
        {
            return Err(format!(
                "unsupported key_layout {layout:?}, expected 'rank_local' or 'logical_page'"
            ));
        }
        if let Some(prefixes) = &self.key_prefixes {
            if prefixes.len() > MAX_VLLM_LOOKUP_PREFIXES {
                return Err(format!(
                    "key_prefixes length {} exceeds maximum {MAX_VLLM_LOOKUP_PREFIXES}",
                    prefixes.len()
                ));
            }
            if prefixes.iter().any(|prefix| prefix.trim().is_empty()) {
                return Err("key_prefixes entries must not be empty".to_string());
            }
        }
        let is_logical_page = self.key_layout.as_deref() == Some("logical_page");
        if self.model_name.trim().is_empty() && (is_logical_page || !self.has_explicit_prefixes()) {
            return Err("model_name must not be empty".to_string());
        }
        if self.tp_size == 0 || self.pp_size == 0 || self.pcp_size == 0 || self.dcp_size == 0 {
            return Err(
                "tp_size, pp_size, pcp_size, and dcp_size must be greater than 0".to_string(),
            );
        }
        if self.tp_replication_factor == Some(0) {
            return Err("tp_replication_factor must be greater than 0".to_string());
        }
        if self.group_ids.len() > MAX_VLLM_LOOKUP_PREFIXES {
            return Err(format!(
                "group_ids length {} exceeds maximum {MAX_VLLM_LOOKUP_PREFIXES}",
                self.group_ids.len()
            ));
        }
        if self.group_ids.is_empty() && !self.has_explicit_prefixes() {
            return Err("group_ids must not be empty".to_string());
        }
        if is_logical_page {
            if self.store_shard_count.unwrap_or(0) == 0 {
                return Err("logical_page requires store_shard_count greater than 0".to_string());
            }
            match self.logical_page_objects() {
                Some(objects) if objects <= MAX_VLLM_LOOKUP_PREFIXES => {}
                _ => {
                    return Err(format!(
                        "Store objects per logical page exceed maximum {MAX_VLLM_LOOKUP_PREFIXES}"
                    ));
                }
            }
        } else if !self.has_explicit_prefixes() {
            let expanded = self.derived_lookup_prefix_count()?;
            if expanded > MAX_VLLM_LOOKUP_PREFIXES {
                return Err(format!(
                    "derived lookup prefix count {expanded} exceeds maximum {MAX_VLLM_LOOKUP_PREFIXES}"
                ));
            }
        }
        Ok(())
    }

    /// Store objects that make up one `logical_page` page: every Store shard of every
    /// pipeline stage and KV cache group. `None` when unset or on overflow.
    fn logical_page_objects(&self) -> Option<usize> {
        usize::try_from(self.store_shard_count?)
            .ok()?
            .checked_mul(usize::try_from(self.pp_size).ok()?)?
            .checked_mul(self.group_ids.len().max(1))
    }

    fn derived_lookup_prefix_count(&self) -> Result<usize, String> {
        let tp_shards = if self.dcp_size > 1 {
            usize::try_from(self.tp_size)
        } else {
            let replication_factor = self
                .tp_replication_factor
                .unwrap_or(if self.is_mla_model { self.tp_size } else { 1 })
                .max(1);
            usize::try_from((self.tp_size / replication_factor).max(1))
        }
        .map_err(|_| "derived lookup prefix count overflow".to_string())?;
        let pp = usize::try_from(self.pp_size)
            .map_err(|_| "derived lookup prefix count overflow".to_string())?;
        let pcp = usize::try_from(self.pcp_size)
            .map_err(|_| "derived lookup prefix count overflow".to_string())?;
        let groups = self.group_ids.len().max(1);
        groups
            .checked_mul(pp)
            .and_then(|count| count.checked_mul(pcp))
            .and_then(|count| count.checked_mul(tp_shards))
            .ok_or_else(|| "derived lookup prefix count overflow".to_string())
    }

    fn has_explicit_prefixes(&self) -> bool {
        self.key_prefixes
            .as_ref()
            .is_some_and(|prefixes| !prefixes.is_empty())
    }

    fn tenant_id(&self) -> &str {
        tenant_or_default(&self.tenant_id)
    }

    fn effective_none_hash_seed(&self) -> &str {
        self.none_hash_seed
            .as_deref()
            .unwrap_or(DEFAULT_NONE_HASH_SEED)
    }

    fn key_layout(&self) -> MooncakeKeyLayout {
        if self.key_layout.as_deref() == Some("logical_page") {
            if self.store_namespace.is_empty() {
                MooncakeKeyLayout::VllmLogicalPage
            } else {
                MooncakeKeyLayout::VllmLogicalNamespace
            }
        } else {
            MooncakeKeyLayout::Hicache
        }
    }

    fn effective_prefetch_threshold(&self) -> Option<u32> {
        self.prefetch_threshold
    }

    fn has_same_layout(&self, other: &Self) -> bool {
        let common = self.model_name == other.model_name
            && self.block_size == other.block_size
            && self.hash_algo == other.hash_algo
            && self.effective_none_hash_seed() == other.effective_none_hash_seed()
            && self.tenant_id() == other.tenant_id()
            && self.cache_prefix == other.cache_prefix
            && self.store_namespace == other.store_namespace
            && self.key_layout() == other.key_layout()
            && self.enable_lookup == other.enable_lookup
            && self.use_eagle == other.use_eagle
            && self.num_hash_lookahead_tokens == other.num_hash_lookahead_tokens;
        if !common {
            return false;
        }
        if self.key_layout() == MooncakeKeyLayout::Hicache {
            canonical_vllm_lookup_key_prefixes(self) == canonical_vllm_lookup_key_prefixes(other)
        } else {
            self.store_shard_count == other.store_shard_count
                && self.pp_size == other.pp_size
                && self.group_ids == other.group_ids
        }
    }
}

#[derive(Debug, Clone)]
enum MooncakeSharedCacheConfig {
    Sglang(SglangHicacheMooncakeConfig),
    Vllm(VllmMooncakeStoreConfig),
}

impl MooncakeSharedCacheConfig {
    fn has_same_layout(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Sglang(lhs), Self::Sglang(rhs)) => lhs.has_same_layout(rhs),
            (Self::Vllm(lhs), Self::Vllm(rhs)) => lhs.has_same_layout(rhs),
            _ => false,
        }
    }

    fn tenant_id(&self) -> &str {
        match self {
            Self::Sglang(cfg) => cfg.tenant_id(),
            Self::Vllm(cfg) => cfg.tenant_id(),
        }
    }

    fn key_layout(&self) -> MooncakeKeyLayout {
        match self {
            Self::Sglang(cfg) => cfg.key_layout(),
            Self::Vllm(cfg) => cfg.key_layout(),
        }
    }

    fn kv_events_endpoint(&self) -> Option<&str> {
        match self {
            Self::Sglang(cfg) => cfg.kv_events_endpoint.as_deref(),
            Self::Vllm(cfg) => cfg.kv_events_endpoint.as_deref(),
        }
    }

    fn enable_lookup(&self) -> bool {
        match self {
            Self::Sglang(_) => true,
            Self::Vllm(cfg) => cfg.enable_lookup,
        }
    }

    fn effective_prefetch_threshold(&self) -> Option<u32> {
        match self {
            Self::Sglang(cfg) => cfg.effective_prefetch_threshold(),
            Self::Vllm(cfg) => cfg.effective_prefetch_threshold(),
        }
    }

    fn set_prefetch_threshold(&mut self, threshold: Option<u32>) {
        match self {
            Self::Sglang(cfg) => cfg.prefetch_threshold = threshold,
            Self::Vllm(cfg) => cfg.prefetch_threshold = threshold,
        }
    }
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct MooncakeObjectEvent {
    event_type: String,
    #[serde(default)]
    object_key: Option<String>,
    #[serde(default)]
    tenant_id: String,
    #[serde(default)]
    group_id: Option<String>,
    /// `cpu` or `disk`.
    #[serde(default)]
    medium: Option<String>,
    /// Session that wrote the object (Mooncake `ReplicateConfig.session_ids`), on `stored` only.
    #[serde(default)]
    session_id: Option<String>,
}

/// Session prefix index owner for Mooncake residency: the store is shared, not a worker rank.
const MOONCAKE_SESSION_OWNER: SessionResidencyOwner =
    SessionResidencyOwner::SharedCache(SharedCacheBackend::Mooncake);

/// Mooncake's `medium` is the store's own medium. The owner already says the copy is
/// shared, so `cpu` is host memory on the store, not a worker's host tier.
fn mooncake_session_tier(medium: Option<&str>) -> StorageTier {
    match medium {
        Some("disk") => StorageTier::Disk,
        _ => StorageTier::HostPinned,
    }
}

/// The page a Mooncake object key names, found in one scan of the key.
#[derive(Debug, Clone, PartialEq, Eq)]
struct MooncakePage<'a> {
    /// Logical page key without rank/component suffixes:
    /// - SGLang: `{prefix}_{page_hash}` (dropping e.g. `_cp0_pp0_deepseek_v4_c4`).
    /// - vLLM: `{scope}@{chunk_hash}` (dropping `@tp_rank:...` and, unless scoped
    ///   to an explicit `store_namespace`, `@store_...`).
    logical_key: Cow<'a, str>,
    /// 64-bit event block hash for the page:
    /// - SGLang: first 64 bits of the SHA-256 hex (`hash_str_to_int64`).
    /// - vLLM: last 64 bits of the SHA-256 hex (`maybe_convert_block_hash`).
    block_hash: ExternalSequenceBlockHash,
}

fn strip_vllm_store_namespace_suffix(mut scope: &str) -> &str {
    while let Some((head, tail)) = scope.rsplit_once('@') {
        if let Some(rest) = tail.strip_prefix("store_")
            && rest.contains(':')
        {
            scope = head;
        } else {
            break;
        }
    }
    scope
}

fn vllm_logical_scope(prefix: &str, include_store_namespace: bool) -> &str {
    let without_ranks = match prefix.rsplit_once("@tp_rank:") {
        Some((head, tail)) if tail.contains("@pp_rank:") && tail.contains("@group:") => head,
        _ => prefix,
    };
    if include_store_namespace {
        without_ranks
    } else {
        strip_vllm_store_namespace_suffix(without_ranks)
    }
}

#[cfg(test)]
fn mooncake_page(object_key: &str) -> Option<MooncakePage<'_>> {
    mooncake_page_with_namespace(object_key, false)
}

fn mooncake_page_with_namespace(
    object_key: &str,
    include_store_namespace: bool,
) -> Option<MooncakePage<'_>> {
    // vLLM PoolKey format: `{prefix}@{64-hex}`.
    if let Some((prefix, hash_hex)) = object_key.rsplit_once('@')
        && let Some(block_hash) = block_hash_hex_to_external_u64(hash_hex)
    {
        let scope = vllm_logical_scope(prefix, include_store_namespace);
        let logical_key = if scope.is_empty() {
            Cow::Borrowed(hash_hex)
        } else {
            Cow::Owned(format!("{scope}@{hash_hex}"))
        };
        return Some(MooncakePage {
            logical_key,
            block_hash: ExternalSequenceBlockHash(block_hash),
        });
    }

    // SGLang HiCache / Linker format: `[prefix_]{64-hex}_...`.
    let mut offset = 0;
    for part in object_key.split('_') {
        offset += part.len();
        if part.len() == 64 && part.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            let block_hash = u64::from_str_radix(&part[..16], 16).ok()?;
            return Some(MooncakePage {
                logical_key: Cow::Borrowed(&object_key[..offset]),
                block_hash: ExternalSequenceBlockHash(block_hash),
            });
        }
        offset += 1;
    }
    None
}

/// Identity of one stored object within its vLLM logical page.
fn object_key_hash(object_key: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    object_key.hash(&mut hasher);
    hasher.finish()
}

/// Which presence set a Mooncake config's object keys feed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MooncakeKeyLayout {
    /// Exact per-rank/shard object keys (SGLang HiCache and vLLM `rank_local`).
    Hicache,
    /// SGLang direct linker: a logical page counts once any component is stored.
    Linker,
    /// vLLM `logical_page`: a logical page counts once all its Store objects are stored.
    VllmLogicalPage,
    /// vLLM `logical_page` scoped to an explicit `store_namespace`.
    VllmLogicalNamespace,
}

/// Session prefix index updates from one Mooncake event batch, applied in event order as
/// runs of stores and removals so each run takes the index write lock once.
#[derive(Default)]
struct MooncakeSessionUpdates {
    pending_stores: Vec<(String, StorageTier, ExternalSequenceBlockHash)>,
    pending_removals: Vec<(StorageTier, ExternalSequenceBlockHash)>,
    stored: usize,
    advanced: usize,
    receded: usize,
}

impl MooncakeSessionUpdates {
    fn stored(
        &mut self,
        index: &SessionPrefixIndexer,
        session_id: &str,
        tier: StorageTier,
        block_hash: ExternalSequenceBlockHash,
    ) {
        self.flush_removals(index);
        self.stored += 1;
        self.pending_stores
            .push((session_id.to_string(), tier, block_hash));
    }

    fn removed(
        &mut self,
        index: &SessionPrefixIndexer,
        tier: StorageTier,
        block_hash: ExternalSequenceBlockHash,
    ) {
        self.flush_stores(index);
        self.pending_removals.push((tier, block_hash));
    }

    fn flush(&mut self, index: Option<&SessionPrefixIndexer>) {
        if let Some(index) = index {
            self.flush_stores(index);
            self.flush_removals(index);
        }
        self.pending_stores.clear();
        self.pending_removals.clear();
    }

    fn flush_stores(&mut self, index: &SessionPrefixIndexer) {
        if self.pending_stores.is_empty() {
            return;
        }
        // Mooncake events carry no lineage; the index attaches each block beneath the
        // parent its device events recorded, resolved under the same write lock.
        let stored: Vec<(&str, StorageTier, ExternalSequenceBlockHash)> = self
            .pending_stores
            .iter()
            .map(|(session_id, tier, block_hash)| (session_id.as_str(), *tier, *block_hash))
            .collect();
        self.advanced += index.update_sessions_from_stored_blocks_with_recorded_parents(
            MOONCAKE_SESSION_OWNER,
            &stored,
        );
        self.pending_stores.clear();
    }

    fn flush_removals(&mut self, index: &SessionPrefixIndexer) {
        if self.pending_removals.is_empty() {
            return;
        }
        let mut tiers: Vec<StorageTier> = self
            .pending_removals
            .iter()
            .map(|(tier, _)| *tier)
            .collect();
        tiers.sort_by_key(|tier| *tier as u8);
        tiers.dedup();
        for tier in tiers {
            let blocks: Vec<ExternalSequenceBlockHash> = self
                .pending_removals
                .iter()
                .filter(|(removed_tier, _)| *removed_tier == tier)
                .map(|(_, block_hash)| *block_hash)
                .collect();
            if !blocks.is_empty() {
                self.receded += index.update_session_from_removed_blocks_in_tier(
                    MOONCAKE_SESSION_OWNER,
                    tier,
                    &blocks,
                );
            }
        }
        self.pending_removals.clear();
    }
}

/// Mooncake KV publisher payload: `(timestamp_ms, events, dp_rank)` after the empty-topic and
/// big-endian sequence ZMQ frames.
type MooncakeEventBatch = (i64, Vec<MooncakeObjectEvent>, u32);

#[derive(Debug, Clone, Copy)]
enum QueryToken {
    Single(u32),
    Bigram(u32, u32),
}

type TenantKey = (Arc<str>, String);

/// Event-driven shared KV cache index for Mooncake-backed L3 state
/// (SGLang HiCache and vLLM `MooncakeStoreConnector`).
#[derive(Clone)]
pub struct HicacheSharedKvCache {
    runtime_configs: RuntimeConfigWatch,
    present_keys: Arc<DashSet<TenantKey>>,
    /// SGLang linker: logical page keys with at least one stored component.
    present_pages: Arc<DashSet<TenantKey>>,
    /// vLLM `logical_page`: hashes of the stored object keys of each logical page.
    page_objects: Arc<DashMap<TenantKey, Vec<u64>>>,
    group_states: Arc<DashMap<TenantKey, (u64, bool)>>,
    next_group_generation: Arc<AtomicU64>,
    last_sequence: Arc<AtomicU64>,
    has_sequence: Arc<AtomicBool>,
    last_layout: Arc<ArcSwapOption<MooncakeSharedCacheConfig>>,
    cancellation_token: CancellationToken,
    frontend_kv_events_endpoint: Option<String>,
    session_index: Arc<ArcSwapOption<SessionPrefixIndexer>>,
}

impl HicacheSharedKvCache {
    pub fn new(runtime_configs: RuntimeConfigWatch) -> Self {
        Self::new_with_cancellation_and_endpoint(runtime_configs, CancellationToken::new(), None)
    }

    pub fn new_with_cancellation(
        runtime_configs: RuntimeConfigWatch,
        cancellation_token: CancellationToken,
    ) -> Self {
        Self::new_with_cancellation_and_endpoint(runtime_configs, cancellation_token, None)
    }

    pub fn new_with_cancellation_and_endpoint(
        runtime_configs: RuntimeConfigWatch,
        cancellation_token: CancellationToken,
        frontend_kv_events_endpoint: Option<String>,
    ) -> Self {
        Self {
            runtime_configs,
            present_keys: Arc::new(DashSet::new()),
            present_pages: Arc::new(DashSet::new()),
            page_objects: Arc::new(DashMap::new()),
            group_states: Arc::new(DashMap::new()),
            next_group_generation: Arc::new(AtomicU64::new(0)),
            last_sequence: Arc::new(AtomicU64::new(0)),
            has_sequence: Arc::new(AtomicBool::new(false)),
            last_layout: Arc::new(ArcSwapOption::empty()),
            cancellation_token,
            frontend_kv_events_endpoint,
            session_index: Arc::new(ArcSwapOption::empty()),
        }
    }

    pub fn start_subscriber(&self) {
        let cache = self.clone();
        let cancellation_token = self.cancellation_token.clone();
        tokio::spawn(async move { cache.run_subscriber(cancellation_token).await });
    }

    pub fn shutdown(&self) {
        self.cancellation_token.cancel();
        self.clear();
    }

    fn clear_on_layout_change(&self, layout: &MooncakeSharedCacheConfig) {
        let last_layout = self.last_layout.load();
        if last_layout
            .as_ref()
            .is_some_and(|previous| previous.has_same_layout(layout))
        {
            return;
        }
        if last_layout.is_some() {
            self.clear();
            tracing::warn!("Mooncake shared-cache layout changed; cleared shared-cache state");
        }
        self.last_layout.store(Some(Arc::new(layout.clone())));
    }

    fn resolve_mooncake_config_and_endpoint(&self) -> Option<(MooncakeSharedCacheConfig, String)> {
        let workers = self.runtime_configs.borrow();
        let mut configs = Vec::new();

        for (worker_id, runtime_config) in workers.iter() {
            if let Some(config) = mooncake_config_from_runtime(*worker_id, runtime_config) {
                configs.push((*worker_id, config));
            }
        }

        let (_, first) = configs.first()?;

        if configs.iter().any(|(_, config)| !config.enable_lookup()) {
            tracing::debug!(
                workers = ?configs
                    .iter()
                    .filter(|(_, config)| !config.enable_lookup())
                    .map(|(worker_id, _)| *worker_id)
                    .collect::<Vec<_>>(),
                "Mooncake shared-cache lookup is disabled on one or more workers; skipping shared-cache lookup"
            );
            return None;
        }

        if configs
            .iter()
            .any(|(_, config)| !config.has_same_layout(first))
        {
            tracing::warn!(
                workers = ?configs.iter().map(|(worker_id, _)| *worker_id).collect::<Vec<_>>(),
                "Mooncake shared-cache runtime configs differ across workers; skipping shared-cache lookup"
            );
            return None;
        }

        self.clear_on_layout_change(first);

        // Credit a hit only if every worker would load it.
        let mut resolved = first.clone();
        resolved.set_prefetch_threshold(
            configs
                .iter()
                .filter_map(|(_, config)| config.effective_prefetch_threshold())
                .max(),
        );

        if let Some(endpoint) = &self.frontend_kv_events_endpoint {
            return Some((resolved, endpoint.clone()));
        }

        let mut endpoints = configs
            .iter()
            .filter_map(|(_, config)| config.kv_events_endpoint())
            .filter(|endpoint| !endpoint.is_empty());
        let endpoint = endpoints.next()?;
        if endpoints.any(|candidate| candidate != endpoint) {
            tracing::warn!(
                "Mooncake KV event endpoints differ across workers; skipping shared-cache lookup"
            );
            return None;
        }
        Some((resolved, endpoint.to_string()))
    }

    #[cfg(test)]
    fn kv_events_endpoint(&self) -> Option<String> {
        self.resolve_mooncake_config_and_endpoint()
            .map(|(_, endpoint)| endpoint)
    }

    fn apply_batch(
        &self,
        tenant: &Arc<str>,
        layout: MooncakeKeyLayout,
        sequence: u64,
        events: Vec<MooncakeObjectEvent>,
    ) {
        // SGLang's ZmqEventPublisher increments this sequence once per published batch, so a
        // non-consecutive value means one or more whole batches were missed.
        let has_previous = self.has_sequence.swap(true, Ordering::AcqRel);
        let previous = self.last_sequence.swap(sequence, Ordering::AcqRel);
        if has_previous && sequence == previous {
            return;
        }
        if has_previous && sequence != previous.wrapping_add(1) {
            self.clear_entries();
            tracing::warn!(
                previous,
                sequence,
                "Mooncake KV event sequence gap; cleared shared-cache state"
            );
        }

        let session_index = self.session_index.load_full();
        let mut session_updates = MooncakeSessionUpdates::default();
        for event in events {
            // Legacy publishers omit the tenant for default-tenant objects.
            if tenant_or_default(&event.tenant_id) != tenant.as_ref() {
                continue;
            }
            if event.event_type == "cleared" {
                // The store dropped every object; both views start over.
                session_updates.flush(session_index.as_deref());
                self.clear_entries();
                continue;
            }
            let Some(object_key) = event.object_key else {
                continue;
            };
            let include_store_namespace = layout == MooncakeKeyLayout::VllmLogicalNamespace;
            let page = mooncake_page_with_namespace(&object_key, include_store_namespace);
            if let (Some(index), Some(page)) = (&session_index, &page) {
                let tier = mooncake_session_tier(event.medium.as_deref());
                match (event.event_type.as_str(), event.session_id.as_deref()) {
                    ("stored", Some(session_id)) if !session_id.is_empty() => {
                        session_updates.stored(index, session_id, tier, page.block_hash);
                    }
                    ("removed", _) => session_updates.removed(index, tier, page.block_hash),
                    _ => {}
                }
            }
            // Only the set the active layout's lookup reads is filled, so unused entries
            // never count toward the size limit.
            match layout {
                MooncakeKeyLayout::Linker => {
                    // A page counts as present once its first component is stored, while
                    // SGLang's `batch_exists_v2` needs every component to restore it, so a
                    // page is over-credited for the rest of its write. A routing hint can
                    // tolerate that window.
                    if let Some(page) = page {
                        let page_key = (Arc::clone(tenant), page.logical_key.into_owned());
                        match event.event_type.as_str() {
                            "stored" => {
                                self.present_pages.insert(page_key);
                            }
                            "removed" => {
                                // Any missing component makes the page unrestorable.
                                self.present_pages.remove(&page_key);
                            }
                            _ => {}
                        }
                    }
                }
                MooncakeKeyLayout::VllmLogicalPage | MooncakeKeyLayout::VllmLogicalNamespace => {
                    if let Some(page) = page {
                        let page_key = (Arc::clone(tenant), page.logical_key.into_owned());
                        let object = object_key_hash(&object_key);
                        match event.event_type.as_str() {
                            "stored" => self.insert_page_object(page_key, object),
                            "removed" => self.remove_page_object(&page_key, object),
                            _ => {}
                        }
                    }
                }
                MooncakeKeyLayout::Hicache => {
                    // Keep the tenant in the key so a batch racing a runtime-config change
                    // cannot teach the successor tenant about its predecessor's objects.
                    let object_key = (Arc::clone(tenant), object_key);
                    match event.event_type.as_str() {
                        "stored" => {
                            self.present_keys.insert(object_key);
                        }
                        "removed" => {
                            self.present_keys.remove(&object_key);
                        }
                        _ => {}
                    }
                }
            }
            // Group verification is a fast path for both layouts.
            let group_id = event
                .group_id
                .filter(|id| !id.is_empty())
                .map(|id| (Arc::clone(tenant), id));
            match event.event_type.as_str() {
                "stored" => {
                    if let Some(group_id) = group_id {
                        let generation = self.next_group_generation.fetch_add(1, Ordering::Relaxed);
                        self.group_states.insert(group_id, (generation, false));
                    }
                }
                "removed" => {
                    if let Some(group_id) = group_id {
                        self.group_states.remove(&group_id);
                    } else {
                        // An older Mooncake publisher may omit `group_id` on removal. Clearing
                        // all verified groups is conservative and prevents a stale group
                        // fast-path hit.
                        self.group_states.clear();
                    }
                }
                _ => {}
            }
        }
        session_updates.flush(session_index.as_deref());

        if session_updates.stored > 0 || session_updates.receded > 0 {
            tracing::debug!(
                sequence,
                session_stored = session_updates.stored,
                session_advanced = session_updates.advanced,
                session_receded = session_updates.receded,
                "Mooncake session residency updated"
            );
        }

        self.clear_if_index_too_large(MAX_MOONCAKE_INDEX_ENTRIES);
    }

    /// Drops every object the cache knows about, including the session frontiers it
    /// vouched for, without touching the event sequence.
    fn clear_entries(&self) {
        self.present_keys.clear();
        self.present_pages.clear();
        self.page_objects.clear();
        self.group_states.clear();
        if let Some(index) = self.session_index.load_full() {
            index.clear_owner_frontiers(MOONCAKE_SESSION_OWNER);
        }
    }

    fn clear(&self) {
        self.clear_entries();
        self.last_sequence.store(0, Ordering::Release);
        self.has_sequence.store(false, Ordering::Release);
    }

    fn insert_page_object(&self, page_key: TenantKey, object: u64) {
        let mut objects = self.page_objects.entry(page_key).or_default();
        if objects.len() < MAX_VLLM_LOOKUP_PREFIXES && !objects.contains(&object) {
            objects.push(object);
        }
    }

    fn remove_page_object(&self, page_key: &TenantKey, object: u64) {
        let emptied = self
            .page_objects
            .get_mut(page_key)
            .is_some_and(|mut objects| {
                objects.retain(|stored| *stored != object);
                objects.is_empty()
            });
        if emptied {
            self.page_objects
                .remove_if(page_key, |_, objects| objects.is_empty());
        }
    }

    fn clear_if_index_too_large(&self, max_entries: usize) {
        let present_entries = self
            .present_keys
            .len()
            .saturating_add(self.present_pages.len())
            .saturating_add(self.page_objects.len());
        let group_states = self.group_states.len();
        if present_entries.saturating_add(group_states) > max_entries {
            self.clear();
            tracing::warn!(
                present_entries,
                group_states,
                max_entries,
                "Mooncake KV event index exceeded its size limit; cleared shared-cache state"
            );
        }
    }

    fn record_subscriber_error(&self) {
        if let Some(metrics) = RoutingOverheadMetrics::get() {
            metrics.inc_shared_cache_errors();
        }
    }

    async fn run_subscriber(mut self, cancellation_token: CancellationToken) {
        loop {
            let (config, endpoint) = loop {
                if let Some(resolved) = self.resolve_mooncake_config_and_endpoint() {
                    break resolved;
                }

                tokio::select! {
                    _ = cancellation_token.cancelled() => return,
                    result = self.runtime_configs.changed() => {
                        if result.is_err() {
                            self.clear();
                            return;
                        }
                    }
                }
            };

            let mut tenant: Arc<str> = config.tenant_id().into();
            let mut layout = config.key_layout();
            self.clear();
            let mut socket = match connect_sub_socket(&endpoint, None).await {
                Ok(socket) => socket,
                Err(error) => {
                    self.record_subscriber_error();
                    tracing::warn!(%endpoint, %error, "Failed to connect to Mooncake KV events; retrying");
                    tokio::select! {
                        _ = cancellation_token.cancelled() => return,
                        _ = tokio::time::sleep(MOONCAKE_EVENT_RECONNECT_DELAY) => continue,
                    }
                }
            };
            tracing::info!(%endpoint, "Connected to Mooncake KV events");

            loop {
                tokio::select! {
                    _ = cancellation_token.cancelled() => return,
                    result = self.runtime_configs.changed() => {
                        if result.is_err() {
                            self.clear();
                            return;
                        }
                        let Some((config, next_endpoint)) = self.resolve_mooncake_config_and_endpoint() else {
                            self.clear();
                            break;
                        };
                        tenant = config.tenant_id().into();
                        layout = config.key_layout();
                        if next_endpoint != endpoint {
                            self.clear();
                            tracing::info!(%endpoint, %next_endpoint, "Mooncake KV event endpoint changed; reconnecting");
                            break;
                        }
                    }
                    message = socket.next() => {
                        let frames = match message {
                            Some(Ok(frames)) => multipart_message(frames),
                            Some(Err(error)) => {
                                self.record_subscriber_error();
                                tracing::warn!(%endpoint, %error, "Mooncake KV event stream failed; reconnecting");
                                break;
                            }
                            None => {
                                self.record_subscriber_error();
                                tracing::warn!(%endpoint, "Mooncake KV event stream ended; reconnecting");
                                break;
                            }
                        };
                        match parse_mooncake_event_frames(&frames) {
                            Ok((sequence, events)) => {
                                self.apply_batch(&tenant, layout, sequence, events)
                            }
                            Err(error) => {
                                self.record_subscriber_error();
                                tracing::warn!(%error, "Dropping invalid Mooncake KV event frame");
                            }
                        }
                    }
                }
            }

            tokio::select! {
                _ = cancellation_token.cancelled() => return,
                _ = tokio::time::sleep(MOONCAKE_EVENT_RECONNECT_DELAY) => {}
            }
        }
    }
    fn check_sglang_blocks(
        &self,
        config: &SglangHicacheMooncakeConfig,
        tokens: &[u32],
        block_size: u32,
        cache_namespace: Option<&str>,
    ) -> SharedCacheHits {
        if cache_namespace
            .filter(|namespace| !namespace.is_empty())
            .is_some()
        {
            tracing::debug!("Skipping SGLang Mooncake HiCache lookup for cache-namespaced request");
            return SharedCacheHits::default();
        }

        if config.backend != "mooncake" {
            tracing::debug!(backend = %config.backend, "Skipping non-Mooncake HiCache config");
            return SharedCacheHits::default();
        }

        if config.page_size == 0 || block_size == 0 {
            tracing::warn!(
                worker_page_size = config.page_size,
                router_page_size = block_size,
                "Invalid HiCache page size; skipping shared-cache lookup"
            );
            return SharedCacheHits::default();
        }

        if config.page_size != block_size {
            tracing::warn!(
                worker_page_size = config.page_size,
                router_page_size = block_size,
                "HiCache page size mismatch; skipping shared-cache lookup"
            );
            return SharedCacheHits::default();
        }

        let page_hashes = logical_page_hashes(tokens, config.page_size, config.is_eagle);
        if page_hashes.is_empty() {
            return SharedCacheHits::default();
        }

        let tenant: Arc<str> = config.tenant_id().into();
        let page_hits = page_hashes
            .iter()
            .map(|page_hash| {
                let group_id = sglang_group_id(page_hash, config);
                self.check_block_presence(&tenant, Some(&group_id), || {
                    if config.key_layout() == MooncakeKeyLayout::Linker {
                        self.present_pages.contains(&(
                            Arc::clone(&tenant),
                            maybe_prefix_key(page_hash, config.effective_key_prefix()),
                        ))
                    } else {
                        expand_actual_query_keys(page_hash, config)
                            .into_iter()
                            .all(|key| self.present_keys.contains(&(Arc::clone(&tenant), key)))
                    }
                })
            })
            .collect::<Vec<_>>();

        let min_load_blocks = config
            .prefetch_threshold
            .map_or(0, |tokens| tokens.div_ceil(config.page_size));
        SharedCacheHits::from_hits(&page_hits).with_min_load_blocks(min_load_blocks)
    }

    fn check_vllm_blocks(
        &self,
        config: &VllmMooncakeStoreConfig,
        tokens: &[u32],
        block_size: u32,
        cache_namespace: Option<&str>,
    ) -> SharedCacheHits {
        if config.block_size == 0 || block_size == 0 {
            tracing::warn!(
                worker_block_size = config.block_size,
                router_block_size = block_size,
                "Invalid vLLM MooncakeStore block size; skipping shared-cache lookup"
            );
            return SharedCacheHits::default();
        }

        if !block_size.is_multiple_of(config.block_size) {
            tracing::warn!(
                worker_block_size = config.block_size,
                router_block_size = block_size,
                "vLLM MooncakeStore block size does not evenly divide router block size; skipping shared-cache lookup"
            );
            return SharedCacheHits::default();
        }

        let Some(algo) = VllmHashAlgo::parse(&config.hash_algo) else {
            tracing::warn!(
                hash_algo = %config.hash_algo,
                "Unsupported vLLM MooncakeStore hash_algo; skipping shared-cache lookup"
            );
            return SharedCacheHits::default();
        };

        // Dynamo's vLLM workers pass the namespace to vLLM with this tag.
        let cache_salt = cache_namespace
            .filter(|namespace| !namespace.is_empty())
            .map(|namespace| format!("{DYNAMO_CACHE_SALT_PREFIX}{namespace}"));
        let Some(block_hashes) = hash_vllm_blocks(
            tokens,
            config.block_size,
            algo,
            config.none_hash_seed.as_deref(),
            cache_salt.as_deref(),
            config.num_hash_lookahead_tokens,
        ) else {
            tracing::debug!("Failed to hash tokens for vLLM MooncakeStore lookup");
            return SharedCacheHits::default();
        };
        if block_hashes.is_empty() {
            return SharedCacheHits::default();
        }

        let tenant: Arc<str> = config.tenant_id().into();
        let layout = config.key_layout();
        let prefixes =
            (layout == MooncakeKeyLayout::Hicache).then(|| vllm_lookup_key_prefixes(config));
        let page_objects = config.logical_page_objects();
        let mut block_hits = block_hashes
            .iter()
            .map(|digest| {
                let hash_hex = hex_encode(digest);
                let group_id = vllm_group_id(&hash_hex, config);
                self.check_block_presence(&tenant, group_id.as_deref(), || match layout {
                    MooncakeKeyLayout::VllmLogicalPage
                    | MooncakeKeyLayout::VllmLogicalNamespace => self
                        .page_objects
                        .get(&(
                            Arc::clone(&tenant),
                            vllm_logical_page_key(&hash_hex, config),
                        ))
                        .is_some_and(|objects| Some(objects.len()) == page_objects),
                    MooncakeKeyLayout::Linker => false,
                    MooncakeKeyLayout::Hicache => {
                        let prefixes = prefixes.as_deref().unwrap_or(&[]);
                        !prefixes.is_empty()
                            && prefixes.iter().all(|prefix| {
                                self.present_keys.contains(&(
                                    Arc::clone(&tenant),
                                    format!("{prefix}@{hash_hex}"),
                                ))
                            })
                    }
                })
            })
            .collect::<Vec<_>>();

        if config.use_eagle && config.num_hash_lookahead_tokens == 0 {
            apply_vllm_eagle_block_drop(&mut block_hits);
        }

        // Mirrors vLLM's `align_lookup_length(num_tokens - 1)` cap: prefill must
        // compute at least one prompt token, so a fully block-aligned prompt cannot
        // load its final block from Mooncake.
        let max_usable_blocks = tokens.len().saturating_sub(1) / config.block_size as usize;
        for hit in block_hits.iter_mut().skip(max_usable_blocks) {
            *hit = false;
        }

        let blocks_per_router_block = (block_size / config.block_size) as usize;
        let router_block_hits = if blocks_per_router_block == 1 {
            block_hits
        } else {
            // A router block counts as a hit only when every underlying store block
            // covering it is present in Mooncake.
            block_hits
                .chunks_exact(blocks_per_router_block)
                .map(|chunk| chunk.iter().all(|&hit| hit))
                .collect()
        };

        let min_load_blocks = config
            .prefetch_threshold
            .map_or(0, |tokens| tokens.div_ceil(block_size));
        SharedCacheHits::from_hits(&router_block_hits).with_min_load_blocks(min_load_blocks)
    }

    fn check_block_presence(
        &self,
        tenant: &Arc<str>,
        group_id: Option<&str>,
        check_objects: impl FnOnce() -> bool,
    ) -> bool {
        let group_key = group_id.map(|id| (Arc::clone(tenant), id.to_string()));
        let generation = group_key
            .as_ref()
            .and_then(|key| self.group_states.get(key).map(|state| *state));
        if generation.is_some_and(|(_, verified)| verified) {
            return true;
        }

        let hit = check_objects();
        if hit
            && let (Some(group_key), Some((generation, _))) = (group_key, generation)
            && let Some(mut state) = self.group_states.get_mut(&group_key)
        {
            // A concurrent stored event invalidates verification, not the physical key
            // check that already proved this request is a hit.
            if state.0 == generation {
                state.1 = true;
            }
        }
        hit
    }
}

fn parse_mooncake_event_frames(
    frames: &[Vec<u8>],
) -> anyhow::Result<(u64, Vec<MooncakeObjectEvent>)> {
    let [_, sequence, payload] = frames else {
        anyhow::bail!("expected three frames, got {}", frames.len());
    };
    let sequence = u64::from_be_bytes(
        sequence
            .as_slice()
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected an 8-byte sequence frame"))?,
    );
    let (_, events, _) = rmp_serde::from_slice::<MooncakeEventBatch>(payload)?;
    Ok((sequence, events))
}

#[async_trait]
impl SharedKvCache for HicacheSharedKvCache {
    async fn check_blocks(
        &self,
        tokens: &[u32],
        block_size: u32,
        cache_namespace: Option<&str>,
    ) -> Result<SharedCacheHits, KvRouterError> {
        let Some((config, _endpoint)) = self.resolve_mooncake_config_and_endpoint() else {
            tracing::debug!("No Mooncake shared-cache runtime config available");
            return Ok(SharedCacheHits::default());
        };

        let hits = match &config {
            MooncakeSharedCacheConfig::Sglang(sglang) => {
                self.check_sglang_blocks(sglang, tokens, block_size, cache_namespace)
            }
            MooncakeSharedCacheConfig::Vllm(vllm) => {
                self.check_vllm_blocks(vllm, tokens, block_size, cache_namespace)
            }
        };
        Ok(hits)
    }

    fn attach_session_prefix_index(&self, index: Arc<SessionPrefixIndexer>) {
        self.session_index.store(Some(index));
    }
}

fn mooncake_config_from_runtime(
    worker_id: WorkerId,
    runtime_config: &ModelRuntimeConfig,
) -> Option<MooncakeSharedCacheConfig> {
    let sglang = match runtime_config
        .get_engine_specific::<SglangHicacheMooncakeConfig>(SGLANG_HICACHE_MOONCAKE_RUNTIME_KEY)
    {
        Ok(config) => config,
        Err(error) => {
            tracing::warn!(
                worker_id,
                runtime_key = SGLANG_HICACHE_MOONCAKE_RUNTIME_KEY,
                %error,
                "Failed to parse SGLang Mooncake HiCache runtime config"
            );
            None
        }
    };
    let vllm = match runtime_config
        .get_engine_specific::<VllmMooncakeStoreConfig>(VLLM_MOONCAKE_STORE_RUNTIME_KEY)
    {
        Ok(Some(config)) => match config.validate() {
            Ok(()) => Some(config),
            Err(error) => {
                tracing::warn!(
                    worker_id,
                    runtime_key = VLLM_MOONCAKE_STORE_RUNTIME_KEY,
                    %error,
                    "Invalid vLLM MooncakeStore runtime config"
                );
                None
            }
        },
        Ok(None) => None,
        Err(error) => {
            tracing::warn!(
                worker_id,
                runtime_key = VLLM_MOONCAKE_STORE_RUNTIME_KEY,
                %error,
                "Failed to parse vLLM MooncakeStore runtime config"
            );
            None
        }
    };

    match (sglang, vllm) {
        (Some(sglang), None) => Some(MooncakeSharedCacheConfig::Sglang(sglang)),
        (None, Some(vllm)) => Some(MooncakeSharedCacheConfig::Vllm(vllm)),
        (Some(_), Some(_)) => {
            tracing::warn!(
                worker_id,
                "Worker advertised both SGLang and vLLM Mooncake shared-cache configs; skipping"
            );
            None
        }
        (None, None) => None,
    }
}

fn logical_page_hashes(tokens: &[u32], page_size: u32, is_eagle: bool) -> Vec<String> {
    let page_size = page_size as usize;
    if page_size == 0 {
        return Vec::new();
    }

    let query_tokens = if is_eagle {
        tokens
            .windows(2)
            .map(|pair| QueryToken::Bigram(pair[0], pair[1]))
            .collect::<Vec<_>>()
    } else {
        tokens
            .iter()
            .copied()
            .map(QueryToken::Single)
            .collect::<Vec<_>>()
    };

    let aligned_len = (query_tokens.len() / page_size) * page_size;
    let aligned_tokens = &query_tokens[..aligned_len];

    let mut page_hashes = Vec::with_capacity(aligned_tokens.len() / page_size);
    let mut prior_hash = None;

    for page_tokens in aligned_tokens.chunks(page_size) {
        let digest = hash_query_tokens(page_tokens, prior_hash.as_ref());
        page_hashes.push(hex_encode(&digest));
        prior_hash = Some(digest);
    }

    page_hashes
}

fn hash_query_tokens(page_tokens: &[QueryToken], prior_hash: Option<&[u8; 32]>) -> [u8; 32] {
    let mut hasher = Sha256::new();

    if let Some(prior_hash) = prior_hash {
        hasher.update(prior_hash);
    }

    for token in page_tokens {
        match token {
            QueryToken::Single(token) => hasher.update(token.to_le_bytes()),
            QueryToken::Bigram(lhs, rhs) => {
                hasher.update(lhs.to_le_bytes());
                hasher.update(rhs.to_le_bytes());
            }
        }
    }

    hasher.finalize().into()
}

pub(super) fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";

    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 0x0f) as usize] as char);
    }
    output
}

fn sglang_group_id(logical_page_hash: &str, config: &SglangHicacheMooncakeConfig) -> String {
    let logical_key = maybe_prefix_key(logical_page_hash, config.effective_key_prefix());
    format!("sglang-hicache:{logical_key}")
}

fn expand_actual_query_keys(
    logical_page_hash: &str,
    config: &SglangHicacheMooncakeConfig,
) -> Vec<String> {
    let logical_key = maybe_prefix_key(logical_page_hash, config.effective_key_prefix());
    let pp_size = config.pp_size.max(1);

    if config.is_mla_model {
        return if pp_size > 1 {
            (0..pp_size)
                .map(|pp_rank| format!("{logical_key}_{pp_rank}_k"))
                .collect()
        } else {
            vec![format!("{logical_key}__k")]
        };
    }

    let rank_count = if config.should_split_heads {
        config
            .tp_lcm_size
            .unwrap_or(config.tp_size)
            .max(config.tp_size)
            .max(1)
    } else {
        config.tp_size.max(1)
    };

    let mut query_keys = Vec::with_capacity((pp_size * rank_count * 2) as usize);
    for pp_rank in 0..pp_size {
        for rank in 0..rank_count {
            let suffix = if pp_size > 1 {
                format!("{rank}_{pp_rank}")
            } else {
                rank.to_string()
            };

            query_keys.push(format!("{logical_key}_{suffix}_k"));
            query_keys.push(format!("{logical_key}_{suffix}_v"));
        }
    }

    query_keys
}

// SGLang prepends `{prefix}_` whenever the prefix is not None, even when it is empty.
fn maybe_prefix_key(logical_key: &str, prefix: Option<&str>) -> String {
    match prefix {
        Some(prefix) => format!("{prefix}_{logical_key}"),
        None => logical_key.to_string(),
    }
}

fn vllm_key_scope(config: &VllmMooncakeStoreConfig, include_store_namespace: bool) -> String {
    let ns = if include_store_namespace {
        config.store_namespace.as_str()
    } else {
        ""
    };
    if config.cache_prefix.is_empty() {
        format!("{}{ns}", config.model_name)
    } else {
        format!("{}@{}{ns}", config.cache_prefix, config.model_name)
    }
}

fn vllm_logical_page_key(block_hash_hex: &str, config: &VllmMooncakeStoreConfig) -> String {
    let scope = vllm_key_scope(config, !config.store_namespace.is_empty());
    if scope.is_empty() {
        block_hash_hex.to_string()
    } else {
        format!("{scope}@{block_hash_hex}")
    }
}

/// Mirrors vLLM's `_make_mooncake_group_id`.
fn vllm_group_id(block_hash_hex: &str, config: &VllmMooncakeStoreConfig) -> Option<String> {
    if config.model_name.is_empty() {
        return None;
    }
    let scope = vllm_key_scope(config, true);
    Some(format!("vllm-mooncake-store:{scope}@{block_hash_hex}"))
}

/// Mirrors vLLM's `MooncakeStoreWorker._init_lookup_key_prefixes` and `PoolKey.build_prefix`.
fn vllm_lookup_key_prefixes(config: &VllmMooncakeStoreConfig) -> Vec<String> {
    if let Some(prefixes) = &config.key_prefixes
        && !prefixes.is_empty()
    {
        return prefixes.clone();
    }

    let tp_size = config.tp_size.max(1);
    let pp_size = config.pp_size.max(1);
    let pcp_size = config.pcp_size.max(1);
    let dcp_size = config.dcp_size.max(1);
    let groups: &[u32] = if config.group_ids.is_empty() {
        &[0]
    } else {
        &config.group_ids
    };
    let base = vllm_key_scope(config, true);

    let mut prefixes = Vec::new();
    for &group_id in groups {
        for pp_rank in 0..pp_size {
            for pcp_rank in 0..pcp_size {
                if dcp_size > 1 {
                    for tp_rank in 0..tp_size {
                        let dcp_rank = tp_rank % dcp_size;
                        prefixes.push(format!(
                            "{base}@tp_rank:{tp_rank}@pcp{pcp_rank}@dcp{dcp_rank}@pp_rank:{pp_rank}@group:{group_id}"
                        ));
                    }
                } else {
                    let replication_factor = config
                        .tp_replication_factor
                        .unwrap_or(if config.is_mla_model { tp_size } else { 1 })
                        .max(1);
                    let shard_count = (tp_size / replication_factor).max(1);
                    for shard_rank in 0..shard_count {
                        prefixes.push(format!(
                            "{base}@tp_rank:{shard_rank}@pcp{pcp_rank}@dcp0@pp_rank:{pp_rank}@group:{group_id}"
                        ));
                    }
                }
            }
        }
    }
    prefixes
}

fn canonical_vllm_lookup_key_prefixes(config: &VllmMooncakeStoreConfig) -> Vec<String> {
    let mut prefixes = vllm_lookup_key_prefixes(config);
    prefixes.sort();
    prefixes.dedup();
    prefixes
}

/// vLLM drops the trailing matched block when EAGLE block-drop is active
/// (`use_eagle=true` with `num_hash_lookahead_tokens=0`) so the drafter
/// recomputes hidden states for the final prefix block.
fn apply_vllm_eagle_block_drop(hits: &mut [bool]) {
    let mut idx = 0;
    while idx < hits.len() {
        if hits[idx] {
            while idx < hits.len() && hits[idx] {
                idx += 1;
            }
            hits[idx - 1] = false;
        } else {
            idx += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, ops::Range};

    use super::*;
    use dynamo_router_protocol::worker::WorkerWithDpRank;
    use tokio::sync::watch;

    fn mooncake_config() -> SglangHicacheMooncakeConfig {
        SglangHicacheMooncakeConfig {
            backend: "mooncake".to_string(),
            tenant_id: String::new(),
            page_size: 4,
            tp_size: 1,
            pp_size: 1,
            is_mla_model: false,
            is_eagle: false,
            tp_lcm_size: None,
            should_split_heads: false,
            extra_backend_tag: None,
            key_prefix: None,
            kv_events_endpoint: Some("tcp://127.0.0.1:5557".to_string()),
            key_layout: None,
            prefetch_threshold: None,
        }
    }

    fn runtime_watch_with_config_and_sender(
        config: SglangHicacheMooncakeConfig,
    ) -> (
        RuntimeConfigWatch,
        watch::Sender<HashMap<WorkerId, ModelRuntimeConfig>>,
    ) {
        let mut runtime_config = ModelRuntimeConfig::new();
        runtime_config
            .set_engine_specific(SGLANG_HICACHE_MOONCAKE_RUNTIME_KEY, config)
            .unwrap();

        let mut workers = HashMap::new();
        workers.insert(1, runtime_config);

        let (tx, rx) = watch::channel(workers);
        (rx, tx)
    }

    fn runtime_watch_with_config(config: SglangHicacheMooncakeConfig) -> RuntimeConfigWatch {
        runtime_watch_with_config_and_sender(config).0
    }

    async fn hits(cache: &HicacheSharedKvCache) -> u32 {
        cache
            .check_blocks(&[1, 2, 3, 4], 4, None)
            .await
            .unwrap()
            .total_hits()
    }

    #[test]
    fn test_logical_page_hashes_match_sglang_for_normal_tokens() {
        let hashes = logical_page_hashes(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 4, false);
        assert_eq!(
            hashes,
            vec![
                "cf97adeedb59e05bfd73a2b4c2a8885708c4f4f70c84c64b27120e72ab733b72".to_string(),
                "4ebfa8a1f3c341517621838c6e1b9aa350307e3f00b3cbd1a07ef740f54396d6".to_string(),
            ]
        );
    }

    #[test]
    fn test_logical_page_hashes_match_sglang_for_eagle_tokens() {
        let hashes = logical_page_hashes(&[10, 11, 12, 13, 14], 2, true);
        assert_eq!(
            hashes,
            vec![
                "4bde82677ba8b6de843da1713b58a439678ec01b642bbdcffec4acfa81b0ec8e".to_string(),
                "75ab93a767bad1e254945d1a0ccfa1588d6ebb803303e412d984baedcbbf04b9".to_string(),
            ]
        );
    }

    #[test]
    fn test_expand_actual_query_keys_for_mha_tp_pp_layout() {
        let config = SglangHicacheMooncakeConfig {
            tp_size: 2,
            pp_size: 2,
            ..mooncake_config()
        };

        let query_keys = expand_actual_query_keys("hash", &config);
        assert_eq!(
            query_keys,
            vec![
                "hash_0_0_k",
                "hash_0_0_v",
                "hash_1_0_k",
                "hash_1_0_v",
                "hash_0_1_k",
                "hash_0_1_v",
                "hash_1_1_k",
                "hash_1_1_v",
            ]
        );
    }

    #[tokio::test]
    async fn test_check_blocks_counts_linker_pages_with_any_component() {
        let hash0 = "cf97adeedb59e05bfd73a2b4c2a8885708c4f4f70c84c64b27120e72ab733b72".to_string();
        let config = SglangHicacheMooncakeConfig {
            key_layout: Some("linker".to_string()),
            key_prefix: Some("Org-Model".to_string()),
            ..mooncake_config()
        };
        let cache = HicacheSharedKvCache::new(runtime_watch_with_config(config));
        let component = |name: &str| format!("Org-Model_{hash0}_cp0_pp0_{name}");
        let event = |event_type: &str, name: &str| MooncakeObjectEvent {
            event_type: event_type.to_string(),
            object_key: Some(component(name)),
            tenant_id: "default".to_string(),
            ..Default::default()
        };
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Linker,
            1,
            vec![event("stored", "deepseek_v4_c4"), event("stored", "swa")],
        );
        let hits = cache
            .check_blocks(&[1, 2, 3, 4, 5, 6, 7, 8], 4, None)
            .await
            .unwrap();
        assert_eq!(hits.ranges(), vec![Range { start: 0, end: 1 }]);

        // Losing any component makes the page unrestorable.
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Linker,
            2,
            vec![event("removed", "swa")],
        );
        let hits = cache
            .check_blocks(&[1, 2, 3, 4, 5, 6, 7, 8], 4, None)
            .await
            .unwrap();
        assert_eq!(hits.total_hits(), 0);
    }

    #[test]
    fn test_mooncake_page_drops_rank_and_component_suffix() {
        let hash = "ab".repeat(32);
        let key = format!("deepseek-ai-DeepSeek-V4-Flash_{hash}_cp0_pp0_deepseek_v4_c4_indexer");
        assert_eq!(
            mooncake_page(&key),
            Some(MooncakePage {
                logical_key: Cow::Owned(format!("deepseek-ai-DeepSeek-V4-Flash_{hash}")),
                block_hash: ExternalSequenceBlockHash(0xabab_abab_abab_abab),
            })
        );
        assert_eq!(mooncake_page("sglang_mooncake_store_warmup_key0"), None);
    }

    #[test]
    fn test_mooncake_session_event_after_device_chain_extends_shared_frontier() {
        let cache = HicacheSharedKvCache::new(runtime_watch_with_config(mooncake_config()));
        let index = Arc::new(SessionPrefixIndexer::new());
        cache.attach_session_prefix_index(Arc::clone(&index));
        let hashes = [0x1111_u64, 0x2222, 0x3333];
        let device = WorkerWithDpRank::new(7, 0);
        index
            .update_session_from_stored_blocks(
                "sess-b",
                device,
                None,
                &hashes.map(ExternalSequenceBlockHash),
            )
            .unwrap();

        let key = |hash: u64| format!("M_{hash:016x}{}_cp0_pp0_deepseek_v4_c4", "0".repeat(48));
        let stored = |hash: u64| MooncakeObjectEvent {
            event_type: "stored".to_string(),
            object_key: Some(key(hash)),
            tenant_id: "default".to_string(),
            group_id: None,
            medium: Some("cpu".to_string()),
            session_id: Some("sess-b".to_string()),
        };
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            vec![stored(0x1111), stored(0x3333)],
        );

        let shared: Vec<_> = index
            .get_session_residency("sess-b")
            .into_iter()
            .filter(|(owner, _, _)| *owner == MOONCAKE_SESSION_OWNER)
            .collect();
        assert_eq!(shared.len(), 1);
        let node = index.get_node(shared[0].2).unwrap();
        assert_eq!(node.block_hash(), ExternalSequenceBlockHash(0x3333));
    }

    #[test]
    fn test_clear_and_cleared_event_drop_mooncake_session_frontiers_and_pages() {
        let cache = HicacheSharedKvCache::new(runtime_watch_with_config(mooncake_config()));
        let index = Arc::new(SessionPrefixIndexer::new());
        cache.attach_session_prefix_index(Arc::clone(&index));
        let device = WorkerWithDpRank::new(3, 0);
        index
            .update_session_from_stored_blocks(
                "sess-c",
                device,
                None,
                &[ExternalSequenceBlockHash(0x77)],
            )
            .unwrap();
        let key = format!("Org-Model_{:016x}{}_cp0_pp0_k", 0x77_u64, "0".repeat(48));
        let stored = || MooncakeObjectEvent {
            event_type: "stored".to_string(),
            object_key: Some(key.clone()),
            tenant_id: "default".to_string(),
            medium: Some("cpu".to_string()),
            session_id: Some("sess-c".to_string()),
            ..Default::default()
        };
        let tenant: Arc<str> = "default".into();
        let mooncake_residency = |index: &SessionPrefixIndexer| {
            index
                .get_session_residency("sess-c")
                .into_iter()
                .filter(|(owner, _, _)| *owner == MOONCAKE_SESSION_OWNER)
                .count()
        };

        // Linker events fill only the page set the linker lookup reads.
        cache.apply_batch(&tenant, MooncakeKeyLayout::Linker, 1, vec![stored()]);
        assert_eq!(mooncake_residency(&index), 1);
        assert_eq!(cache.present_pages.len(), 1);
        assert!(cache.present_keys.is_empty());

        // `clear()` runs on reconnect, layout change, the size cap and shutdown; the
        // shared store's frontiers go with it while the worker's survive.
        cache.clear();
        assert_eq!(mooncake_residency(&index), 0);
        assert!(cache.present_pages.is_empty());
        assert_eq!(index.get_session_frontiers("sess-c").len(), 1);

        // A store-wide `cleared` event resets both views too.
        cache.apply_batch(&tenant, MooncakeKeyLayout::Linker, 1, vec![stored()]);
        assert_eq!(mooncake_residency(&index), 1);
        cache.apply_batch(
            &tenant,
            MooncakeKeyLayout::Linker,
            2,
            vec![MooncakeObjectEvent {
                event_type: "cleared".to_string(),
                tenant_id: "default".to_string(),
                ..Default::default()
            }],
        );
        assert_eq!(mooncake_residency(&index), 0);
        assert!(cache.present_pages.is_empty());
        assert_eq!(index.get_session_frontiers("sess-c").len(), 1);
    }

    #[test]
    fn test_mooncake_session_events_update_session_prefix_index() {
        let cache = HicacheSharedKvCache::new(runtime_watch_with_config(mooncake_config()));
        let index = Arc::new(SessionPrefixIndexer::new());
        cache.attach_session_prefix_index(Arc::clone(&index));

        let page_hash = format!("{:016x}{}", 0xfeed_beef_u64, "0".repeat(48));
        let key = format!("Org-Model_{page_hash}_tp0_cp0_pp0_k");
        let block_hash = ExternalSequenceBlockHash(0xfeed_beef);
        assert_eq!(
            mooncake_page(&key).map(|page| page.block_hash),
            Some(block_hash)
        );

        let event = |event_type: &str, session_id: Option<&str>| MooncakeObjectEvent {
            event_type: event_type.to_string(),
            object_key: Some(key.clone()),
            tenant_id: "default".to_string(),
            group_id: None,
            medium: Some("cpu".to_string()),
            session_id: session_id.map(str::to_string),
        };

        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            vec![event("stored", Some("sess-a"))],
        );
        let residency = index.get_session_residency("sess-a");
        assert_eq!(residency.len(), 1);
        let (owner, tier, node) = residency[0];
        assert_eq!(
            (owner, tier),
            (MOONCAKE_SESSION_OWNER, StorageTier::HostPinned)
        );
        assert_eq!(index.get_node(node).unwrap().block_hash(), block_hash);

        // A disk replica is the same owner in its own tier, and a removal recedes only
        // the medium it names.
        let tiers = |index: &SessionPrefixIndexer| {
            let mut tiers: Vec<_> = index
                .get_session_residency("sess-a")
                .into_iter()
                .map(|(owner, tier, _)| (owner, tier))
                .collect();
            tiers.sort_by_key(|(_, tier)| *tier as u8);
            tiers
        };
        let on_disk = |event_type: &str, session_id: Option<&str>| MooncakeObjectEvent {
            medium: Some("disk".to_string()),
            ..event(event_type, session_id)
        };
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            2,
            vec![on_disk("stored", Some("sess-a"))],
        );
        assert_eq!(
            tiers(&index),
            vec![
                (MOONCAKE_SESSION_OWNER, StorageTier::HostPinned),
                (MOONCAKE_SESSION_OWNER, StorageTier::Disk),
            ]
        );

        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            3,
            vec![event("removed", None)],
        );
        assert_eq!(
            tiers(&index),
            vec![(MOONCAKE_SESSION_OWNER, StorageTier::Disk)]
        );

        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            4,
            vec![on_disk("removed", None)],
        );
        assert!(index.get_session_residency("sess-a").is_empty());
    }

    #[test]
    fn test_expand_actual_query_keys_for_mla_without_pp_uses_double_underscore() {
        let config = SglangHicacheMooncakeConfig {
            is_mla_model: true,
            ..mooncake_config()
        };

        let query_keys = expand_actual_query_keys("hash", &config);
        assert_eq!(query_keys, vec!["hash__k"]);
    }

    #[test]
    fn test_expand_actual_query_keys_for_split_heads() {
        let config = SglangHicacheMooncakeConfig {
            tp_size: 2,
            tp_lcm_size: Some(4),
            should_split_heads: true,
            extra_backend_tag: Some("tag".to_string()),
            ..mooncake_config()
        };

        let query_keys = expand_actual_query_keys("hash", &config);
        assert_eq!(
            query_keys,
            vec![
                "tag_hash_0_k",
                "tag_hash_0_v",
                "tag_hash_1_k",
                "tag_hash_1_v",
                "tag_hash_2_k",
                "tag_hash_2_v",
                "tag_hash_3_k",
                "tag_hash_3_v",
            ]
        );
    }

    #[test]
    fn test_sglang_group_id_uses_extra_backend_tag() {
        let config = SglangHicacheMooncakeConfig {
            extra_backend_tag: Some("tag".to_string()),
            ..mooncake_config()
        };

        assert_eq!(sglang_group_id("hash", &config), "sglang-hicache:tag_hash");
    }

    #[test]
    fn test_key_prefix_takes_precedence_over_extra_backend_tag() {
        let config = SglangHicacheMooncakeConfig {
            extra_backend_tag: Some("tag".to_string()),
            key_prefix: Some("tag_Qwen-Qwen3-0.6B".to_string()),
            ..mooncake_config()
        };

        assert_eq!(
            sglang_group_id("hash", &config),
            "sglang-hicache:tag_Qwen-Qwen3-0.6B_hash"
        );
        assert_eq!(
            expand_actual_query_keys("hash", &config),
            vec![
                "tag_Qwen-Qwen3-0.6B_hash_0_k",
                "tag_Qwen-Qwen3-0.6B_hash_0_v"
            ]
        );
    }

    #[test]
    fn test_parse_mooncake_event_frames() {
        let payload = rmp_serde::to_vec(&(
            0_i64,
            vec![MooncakeObjectEvent {
                event_type: "stored".to_string(),
                object_key: Some("key-0".to_string()),
                tenant_id: "default".to_string(),
                group_id: Some("group-0".to_string()),
                ..Default::default()
            }],
            0_u32,
        ))
        .unwrap();

        let (sequence, events) =
            parse_mooncake_event_frames(&[Vec::new(), 7_u64.to_be_bytes().to_vec(), payload])
                .unwrap();

        assert_eq!(sequence, 7);
        assert_eq!(events[0].object_key.as_deref(), Some("key-0"));
        assert_eq!(events[0].group_id.as_deref(), Some("group-0"));
    }

    #[test]
    fn test_kv_events_endpoint_tracks_runtime_config_updates() {
        let (runtime_configs, tx) = runtime_watch_with_config_and_sender(mooncake_config());
        let cache = HicacheSharedKvCache::new(runtime_configs);
        assert_eq!(
            cache.kv_events_endpoint().as_deref(),
            Some("tcp://127.0.0.1:5557")
        );

        let mut updated = mooncake_config();
        updated.kv_events_endpoint = Some("tcp://127.0.0.1:5558".to_string());
        let mut runtime_config = ModelRuntimeConfig::new();
        runtime_config
            .set_engine_specific(SGLANG_HICACHE_MOONCAKE_RUNTIME_KEY, updated)
            .unwrap();
        tx.send(HashMap::from([(1, runtime_config)])).unwrap();

        assert_eq!(
            cache.kv_events_endpoint().as_deref(),
            Some("tcp://127.0.0.1:5558")
        );
    }

    #[test]
    fn test_kv_events_endpoint_tolerates_worker_metadata_omission() {
        let mut advertised = mooncake_config();
        advertised.kv_events_endpoint = Some("tcp://127.0.0.1:5557".to_string());
        let mut missing = advertised.clone();
        missing.kv_events_endpoint = None;
        let mut advertised_runtime = ModelRuntimeConfig::new();
        advertised_runtime
            .set_engine_specific(SGLANG_HICACHE_MOONCAKE_RUNTIME_KEY, advertised)
            .unwrap();
        let mut missing_runtime = ModelRuntimeConfig::new();
        missing_runtime
            .set_engine_specific(SGLANG_HICACHE_MOONCAKE_RUNTIME_KEY, missing)
            .unwrap();
        let (_tx, runtime_configs) = watch::channel(HashMap::from([
            (1, advertised_runtime),
            (2, missing_runtime),
        ]));
        let cache = HicacheSharedKvCache::new(runtime_configs);

        assert_eq!(
            cache.kv_events_endpoint().as_deref(),
            Some("tcp://127.0.0.1:5557")
        );
    }

    #[test]
    fn test_frontend_kv_events_endpoint_overrides_worker_metadata() {
        let mut worker_config = mooncake_config();
        worker_config.kv_events_endpoint = None;
        let cache = HicacheSharedKvCache::new_with_cancellation_and_endpoint(
            runtime_watch_with_config(worker_config),
            CancellationToken::new(),
            Some("tcp://frontend-config:5557".to_string()),
        );

        assert_eq!(
            cache.kv_events_endpoint().as_deref(),
            Some("tcp://frontend-config:5557")
        );
    }

    #[tokio::test]
    async fn test_layout_change_clears_cached_hits() {
        let config = mooncake_config();
        let (runtime_configs, tx) = runtime_watch_with_config_and_sender(config.clone());
        let cache = HicacheSharedKvCache::new(runtime_configs);
        let hash = logical_page_hashes(&[1, 2, 3, 4], config.page_size, config.is_eagle)
            .pop()
            .unwrap();
        let group_id = sglang_group_id(&hash, &config);
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            expand_actual_query_keys(&hash, &config)
                .into_iter()
                .map(|object_key| MooncakeObjectEvent {
                    event_type: "stored".to_string(),
                    object_key: Some(object_key),
                    tenant_id: "default".to_string(),
                    group_id: Some(group_id.clone()),
                    ..Default::default()
                })
                .collect(),
        );
        assert_eq!(
            cache
                .check_blocks(&[1, 2, 3, 4], config.page_size, None)
                .await
                .unwrap()
                .total_hits(),
            1
        );

        let mut new_layout = config;
        new_layout.tp_size = 2;
        let mut runtime_config = ModelRuntimeConfig::new();
        runtime_config
            .set_engine_specific(SGLANG_HICACHE_MOONCAKE_RUNTIME_KEY, new_layout)
            .unwrap();
        tx.send(HashMap::from([(1, runtime_config)])).unwrap();

        assert_eq!(
            cache
                .check_blocks(&[1, 2, 3, 4], 4, None)
                .await
                .unwrap()
                .total_hits(),
            0
        );
        assert!(cache.present_keys.is_empty());
        assert!(cache.group_states.is_empty());
    }

    #[tokio::test]
    async fn test_check_blocks_uses_mooncake_events() {
        let hash0 = "cf97adeedb59e05bfd73a2b4c2a8885708c4f4f70c84c64b27120e72ab733b72".to_string();
        let hash1 = "4ebfa8a1f3c341517621838c6e1b9aa350307e3f00b3cbd1a07ef740f54396d6".to_string();
        let cache = HicacheSharedKvCache::new(runtime_watch_with_config(mooncake_config()));
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            vec![
                MooncakeObjectEvent {
                    event_type: "stored".to_string(),
                    object_key: Some(format!("{hash0}_0_k")),
                    tenant_id: "default".to_string(),
                    group_id: None,
                    ..Default::default()
                },
                MooncakeObjectEvent {
                    event_type: "stored".to_string(),
                    object_key: Some(format!("{hash0}_0_v")),
                    tenant_id: "default".to_string(),
                    group_id: None,
                    ..Default::default()
                },
                MooncakeObjectEvent {
                    event_type: "stored".to_string(),
                    object_key: Some(format!("{hash1}_0_k")),
                    tenant_id: "default".to_string(),
                    group_id: None,
                    ..Default::default()
                },
            ],
        );
        let hits = cache
            .check_blocks(&[1, 2, 3, 4, 5, 6, 7, 8], 4, None)
            .await
            .unwrap();

        assert_eq!(hits.ranges(), vec![Range { start: 0, end: 1 }]);
        assert_eq!(hits.total_hits(), 1);

        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            2,
            vec![MooncakeObjectEvent {
                event_type: "removed".to_string(),
                object_key: Some(format!("{hash0}_0_v")),
                tenant_id: "default".to_string(),
                group_id: None,
                ..Default::default()
            }],
        );
        let hits = cache
            .check_blocks(&[1, 2, 3, 4, 5, 6, 7, 8], 4, None)
            .await
            .unwrap();
        assert_eq!(hits.total_hits(), 0);
    }

    #[test]
    fn test_omitted_prefetch_threshold_assumes_sglang_default() {
        assert_eq!(mooncake_config().effective_prefetch_threshold(), Some(256));
        // SGLang never loads less than one page.
        let tiny = SglangHicacheMooncakeConfig {
            prefetch_threshold: Some(1),
            ..mooncake_config()
        };
        assert_eq!(tiny.effective_prefetch_threshold(), Some(4));
        let linker = SglangHicacheMooncakeConfig {
            key_layout: Some("linker".to_string()),
            ..mooncake_config()
        };
        assert_eq!(linker.effective_prefetch_threshold(), None);
    }

    #[tokio::test]
    async fn test_check_blocks_skips_runs_below_strictest_prefetch_threshold() {
        let runtime = |prefetch_threshold| {
            let mut runtime_config = ModelRuntimeConfig::new();
            runtime_config
                .set_engine_specific(
                    SGLANG_HICACHE_MOONCAKE_RUNTIME_KEY,
                    SglangHicacheMooncakeConfig {
                        prefetch_threshold,
                        ..mooncake_config()
                    },
                )
                .unwrap();
            runtime_config
        };
        let (tx, runtime_configs) = watch::channel(HashMap::from([
            (1, runtime(Some(5))),
            (2, runtime(Some(4))),
        ]));
        let cache = HicacheSharedKvCache::new(runtime_configs);
        let config = mooncake_config();
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let hashes = logical_page_hashes(&tokens, config.page_size, false);
        for (sequence, hash) in (1..).zip(&hashes) {
            cache.apply_batch(
                &"default".into(),
                MooncakeKeyLayout::Hicache,
                sequence,
                stored_events(
                    &expand_actual_query_keys(hash, &config),
                    &sglang_group_id(hash, &config),
                ),
            );
            let hits = cache.check_blocks(&tokens, 4, None).await.unwrap();
            assert_eq!(hits.total_hits(), sequence as u32);
            // One 4-token page is under the 5-token threshold; two pages clear it.
            let expected = if sequence == 1 { 0 } else { 2 };
            assert_eq!(hits.loadable_beyond(0), expected);
        }

        // A worker from an earlier release omits the field and uses SGLang's 256 tokens.
        tx.send(HashMap::from([(1, runtime(Some(5))), (2, runtime(None))]))
            .unwrap();
        let hits = cache.check_blocks(&tokens, 4, None).await.unwrap();
        assert_eq!(hits.total_hits(), 2);
        assert_eq!(hits.loadable_beyond(0), 0);
    }

    fn stored_events(object_keys: &[String], group_id: &str) -> Vec<MooncakeObjectEvent> {
        object_keys
            .iter()
            .map(|object_key| MooncakeObjectEvent {
                event_type: "stored".to_string(),
                object_key: Some(object_key.clone()),
                tenant_id: "default".to_string(),
                group_id: Some(group_id.to_string()),
                ..Default::default()
            })
            .collect()
    }

    #[tokio::test]
    async fn test_mooncake_hits_and_removals_are_tenant_scoped() {
        let config = SglangHicacheMooncakeConfig {
            tenant_id: "tenant-a".into(),
            ..mooncake_config()
        };
        let cache = HicacheSharedKvCache::new(runtime_watch_with_config(config.clone()));
        let hash = logical_page_hashes(&[1, 2, 3, 4], 4, false).pop().unwrap();
        let keys = expand_actual_query_keys(&hash, &config);
        let group = sglang_group_id(&hash, &config);

        cache.apply_batch(
            &"tenant-a".into(),
            MooncakeKeyLayout::Hicache,
            1,
            stored_events(&keys, &group),
        );
        assert_eq!(hits(&cache).await, 0);

        let mut events = stored_events(&keys, &group);
        for event in &mut events {
            event.tenant_id = "tenant-a".into();
        }
        cache.apply_batch(&"tenant-a".into(), MooncakeKeyLayout::Hicache, 2, events);
        assert_eq!(hits(&cache).await, 1);

        let removal = MooncakeObjectEvent {
            event_type: "removed".into(),
            object_key: Some(keys[0].clone()),
            tenant_id: "default".to_string(),
            group_id: Some(group),
            ..Default::default()
        };
        cache.apply_batch(
            &"tenant-a".into(),
            MooncakeKeyLayout::Hicache,
            3,
            vec![removal],
        );
        assert_eq!(hits(&cache).await, 1);
        cache.apply_batch(
            &"tenant-a".into(),
            MooncakeKeyLayout::Hicache,
            4,
            vec![MooncakeObjectEvent {
                event_type: "removed".into(),
                object_key: Some(keys[0].clone()),
                tenant_id: "tenant-a".into(),
                group_id: None,
                ..Default::default()
            }],
        );
        assert_eq!(hits(&cache).await, 0);
    }

    #[tokio::test]
    async fn test_tenant_change_clears_hits_and_mixed_tenants_skip_lookup() {
        let config = mooncake_config();
        let (runtime_configs, tx) = runtime_watch_with_config_and_sender(config.clone());
        let cache = HicacheSharedKvCache::new(runtime_configs);
        let hash = logical_page_hashes(&[1, 2, 3, 4], 4, false).pop().unwrap();
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            stored_events(
                &expand_actual_query_keys(&hash, &config),
                &sglang_group_id(&hash, &config),
            ),
        );
        assert_eq!(hits(&cache).await, 1);

        let mut runtime = ModelRuntimeConfig::new();
        runtime
            .set_engine_specific(
                SGLANG_HICACHE_MOONCAKE_RUNTIME_KEY,
                SglangHicacheMooncakeConfig {
                    tenant_id: "tenant-a".into(),
                    ..config
                },
            )
            .unwrap();
        tx.send(HashMap::from([(1, runtime.clone())])).unwrap();
        assert_eq!(hits(&cache).await, 0);

        // Legacy metadata without tenant_id is compatible with an explicit default tenant.
        let mut legacy = serde_json::to_value(mooncake_config()).unwrap();
        legacy.as_object_mut().unwrap().remove("tenant_id");
        let mut default_runtime = ModelRuntimeConfig::new();
        default_runtime
            .set_engine_specific(SGLANG_HICACHE_MOONCAKE_RUNTIME_KEY, legacy)
            .unwrap();
        tx.send(HashMap::from([(1, runtime), (2, default_runtime.clone())]))
            .unwrap();
        assert!(cache.kv_events_endpoint().is_none());
        assert_eq!(hits(&cache).await, 0);

        let mut current_runtime = ModelRuntimeConfig::new();
        current_runtime
            .set_engine_specific(
                SGLANG_HICACHE_MOONCAKE_RUNTIME_KEY,
                SglangHicacheMooncakeConfig {
                    tenant_id: "default".to_string(),
                    ..mooncake_config()
                },
            )
            .unwrap();
        tx.send(HashMap::from([(1, current_runtime), (2, default_runtime)]))
            .unwrap();
        assert!(cache.kv_events_endpoint().is_some());
        assert_eq!(hits(&cache).await, 0);
    }

    // Key names as stored by an SGLang worker serving `Qwen/Qwen3-0.6B` with no
    // `extra_backend_tag`.
    #[tokio::test]
    async fn test_check_blocks_matches_sglang_model_prefixed_keys() {
        let hash = "cf97adeedb59e05bfd73a2b4c2a8885708c4f4f70c84c64b27120e72ab733b72";
        let config = SglangHicacheMooncakeConfig {
            key_prefix: Some("Qwen-Qwen3-0.6B".to_string()),
            ..mooncake_config()
        };
        let cache = HicacheSharedKvCache::new(runtime_watch_with_config(config));
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            stored_events(
                &[
                    format!("Qwen-Qwen3-0.6B_{hash}_0_k"),
                    format!("Qwen-Qwen3-0.6B_{hash}_0_v"),
                ],
                &format!("sglang-hicache:Qwen-Qwen3-0.6B_{hash}"),
            ),
        );

        let hits = cache.check_blocks(&[1, 2, 3, 4], 4, None).await.unwrap();
        assert_eq!(hits.total_hits(), 1);
        assert!(
            cache
                .group_states
                .get(&(
                    "default".into(),
                    format!("sglang-hicache:Qwen-Qwen3-0.6B_{hash}")
                ))
                .is_some_and(|v| v.1)
        );
    }

    #[tokio::test]
    async fn test_check_blocks_invalidates_group_on_unlabeled_removal() {
        let hash = "cf97adeedb59e05bfd73a2b4c2a8885708c4f4f70c84c64b27120e72ab733b72";
        let group_id = format!("sglang-hicache:{hash}");
        let cache = HicacheSharedKvCache::new(runtime_watch_with_config(mooncake_config()));
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            vec![
                MooncakeObjectEvent {
                    event_type: "stored".to_string(),
                    object_key: Some(format!("{hash}_0_k")),
                    tenant_id: "default".to_string(),
                    group_id: Some(group_id.clone()),
                    ..Default::default()
                },
                MooncakeObjectEvent {
                    event_type: "stored".to_string(),
                    object_key: Some(format!("{hash}_0_v")),
                    tenant_id: "default".to_string(),
                    group_id: Some(group_id.clone()),
                    ..Default::default()
                },
            ],
        );

        let hits = cache.check_blocks(&[1, 2, 3, 4], 4, None).await.unwrap();
        assert_eq!(hits.total_hits(), 1);
        assert!(
            cache
                .group_states
                .get(&("default".into(), group_id.clone()))
                .is_some_and(|v| v.1)
        );

        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            2,
            vec![MooncakeObjectEvent {
                event_type: "removed".to_string(),
                object_key: Some(format!("{hash}_0_v")),
                tenant_id: "default".to_string(),
                group_id: None,
                ..Default::default()
            }],
        );
        assert!(cache.group_states.is_empty());
        let hits = cache.check_blocks(&[1, 2, 3, 4], 4, None).await.unwrap();
        assert_eq!(hits.total_hits(), 0);
    }

    #[tokio::test]
    async fn test_labeled_removal_preserves_other_verified_groups() {
        let hash0 = "cf97adeedb59e05bfd73a2b4c2a8885708c4f4f70c84c64b27120e72ab733b72";
        let hash1 = "4ebfa8a1f3c341517621838c6e1b9aa350307e3f00b3cbd1a07ef740f54396d6";
        let group0 = format!("sglang-hicache:{hash0}");
        let group1 = format!("sglang-hicache:{hash1}");
        let cache = HicacheSharedKvCache::new(runtime_watch_with_config(mooncake_config()));
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            [(&hash0, &group0), (&hash1, &group1)]
                .into_iter()
                .flat_map(|(hash, group_id)| {
                    ["k", "v"].into_iter().map(move |kind| MooncakeObjectEvent {
                        event_type: "stored".to_string(),
                        object_key: Some(format!("{hash}_0_{kind}")),
                        tenant_id: "default".to_string(),
                        group_id: Some(group_id.clone()),
                        ..Default::default()
                    })
                })
                .collect(),
        );
        assert_eq!(
            cache
                .check_blocks(&[1, 2, 3, 4, 5, 6, 7, 8], 4, None)
                .await
                .unwrap()
                .total_hits(),
            2
        );

        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            2,
            vec![MooncakeObjectEvent {
                event_type: "removed".to_string(),
                object_key: Some(format!("{hash0}_0_k")),
                tenant_id: "default".to_string(),
                group_id: Some(group0.clone()),
                ..Default::default()
            }],
        );

        assert!(
            !cache
                .group_states
                .contains_key(&("default".into(), group0.clone()))
        );
        assert!(
            cache
                .group_states
                .get(&("default".into(), group1.clone()))
                .is_some_and(|state| state.1)
        );
    }

    #[test]
    fn test_duplicate_sequence_preserves_shared_cache_state() {
        let cache = HicacheSharedKvCache::new(runtime_watch_with_config(mooncake_config()));
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            0,
            vec![MooncakeObjectEvent {
                event_type: "stored".to_string(),
                object_key: Some("key-0".to_string()),
                tenant_id: "default".to_string(),
                group_id: None,
                ..Default::default()
            }],
        );
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            0,
            vec![MooncakeObjectEvent {
                event_type: "removed".to_string(),
                object_key: Some("key-0".to_string()),
                tenant_id: "default".to_string(),
                group_id: None,
                ..Default::default()
            }],
        );

        assert!(
            cache
                .present_keys
                .contains(&("default".into(), "key-0".to_string()))
        );
    }

    #[test]
    fn test_index_size_limit_clears_shared_cache_state() {
        let cache = HicacheSharedKvCache::new(runtime_watch_with_config(mooncake_config()));
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            vec![MooncakeObjectEvent {
                event_type: "stored".to_string(),
                object_key: Some("key-0".to_string()),
                tenant_id: "default".to_string(),
                group_id: Some("group-0".to_string()),
                ..Default::default()
            }],
        );

        cache.clear_if_index_too_large(1);

        assert!(cache.present_keys.is_empty());
        assert!(cache.group_states.is_empty());
    }

    #[tokio::test]
    async fn test_subscriber_updates_tenant_and_clears_unavailable_config() {
        use crate::utils::zmq::{bind_pub_socket, send_multipart};
        use tmq::AsZmqSocket;

        let publisher = bind_pub_socket("tcp://127.0.0.1:*").await.unwrap();
        let endpoint = publisher
            .lock()
            .await
            .get_socket()
            .get_last_endpoint()
            .unwrap()
            .unwrap();
        let config = SglangHicacheMooncakeConfig {
            kv_events_endpoint: Some(endpoint),
            ..mooncake_config()
        };
        let (runtime_configs, tx) = runtime_watch_with_config_and_sender(config.clone());
        let cache = HicacheSharedKvCache::new(runtime_configs);
        let cancellation = CancellationToken::new();
        let task = tokio::spawn(cache.clone().run_subscriber(cancellation.clone()));
        let hash = logical_page_hashes(&[1, 2, 3, 4], 4, false).pop().unwrap();
        let keys = expand_actual_query_keys(&hash, &config);
        let group = sglang_group_id(&hash, &config);
        let mut sequence = 0_u64;

        tokio::time::timeout(Duration::from_secs(5), async {
            for (step, tenant) in ["default", "tenant-a", "tenant-a"].into_iter().enumerate() {
                let mut runtime = ModelRuntimeConfig::new();
                runtime
                    .set_engine_specific(
                        SGLANG_HICACHE_MOONCAKE_RUNTIME_KEY,
                        SglangHicacheMooncakeConfig {
                            tenant_id: tenant.into(),
                            ..config.clone()
                        },
                    )
                    .unwrap();
                tx.send(HashMap::from([(1, runtime)])).unwrap();
                // A tenant change must take effect even when the endpoint is unchanged.
                assert_eq!(hits(&cache).await, 0);
                loop {
                    sequence += 1;
                    let mut events = stored_events(&keys, &group);
                    for event in &mut events {
                        event.tenant_id = tenant.into();
                    }
                    let payload = rmp_serde::to_vec(&(0_i64, events, 0_u32)).unwrap();
                    send_multipart(
                        &publisher,
                        vec![vec![], sequence.to_be_bytes().to_vec(), payload],
                    )
                    .await
                    .unwrap();
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    if hits(&cache).await == 1 {
                        break;
                    }
                }
                if step == 1 {
                    tx.send(HashMap::new()).unwrap();
                    // Cleanup must happen while config is unavailable, before any reconnect.
                    while !cache.present_keys.is_empty() || !cache.group_states.is_empty() {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                }
            }
        })
        .await
        .unwrap();
        cancellation.cancel();
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn test_subscriber_retries_failed_connection_until_cancelled() {
        let mut config = mooncake_config();
        config.kv_events_endpoint = Some("invalid://mooncake-events".to_string());
        let (runtime_configs, _tx) = runtime_watch_with_config_and_sender(config);
        let cache = HicacheSharedKvCache::new(runtime_configs);
        let cancellation_token = CancellationToken::new();
        let task = tokio::spawn(cache.run_subscriber(cancellation_token.clone()));

        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(!task.is_finished());
        cancellation_token.cancel();
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn test_subscriber_clears_state_when_runtime_config_watch_closes() {
        let (runtime_configs, tx) = runtime_watch_with_config_and_sender(mooncake_config());
        let cache = HicacheSharedKvCache::new(runtime_configs);
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            vec![MooncakeObjectEvent {
                event_type: "stored".to_string(),
                object_key: Some("key-0".to_string()),
                tenant_id: "default".to_string(),
                group_id: None,
                ..Default::default()
            }],
        );
        assert!(!cache.present_keys.is_empty());
        let task = tokio::spawn(cache.clone().run_subscriber(CancellationToken::new()));

        tx.send(HashMap::new()).unwrap();
        drop(tx);
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap();

        assert!(cache.present_keys.is_empty());
    }

    #[test]
    fn test_sequence_gap_clears_stale_keys() {
        let cache = HicacheSharedKvCache::new(runtime_watch_with_config(mooncake_config()));
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            vec![MooncakeObjectEvent {
                event_type: "stored".to_string(),
                object_key: Some("old_0_k".to_string()),
                tenant_id: "default".to_string(),
                group_id: Some("old-group".to_string()),
                ..Default::default()
            }],
        );
        assert!(
            cache
                .group_states
                .contains_key(&("default".into(), "old-group".to_string()))
        );
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            3,
            vec![MooncakeObjectEvent {
                event_type: "stored".to_string(),
                object_key: Some("new_0_k".to_string()),
                tenant_id: "default".to_string(),
                group_id: None,
                ..Default::default()
            }],
        );

        assert!(
            !cache
                .present_keys
                .contains(&("default".into(), "old_0_k".to_string()))
        );
        assert!(cache.group_states.is_empty());
        assert!(
            cache
                .present_keys
                .contains(&("default".into(), "new_0_k".to_string()))
        );
    }

    #[tokio::test]
    async fn test_check_blocks_skips_mooncake_for_cache_namespace() {
        let cache = HicacheSharedKvCache::new(runtime_watch_with_config(mooncake_config()));
        let hits = cache
            .check_blocks(&[1, 2, 3, 4, 5, 6, 7, 8], 4, Some("tenant-a"))
            .await
            .unwrap();

        assert!(hits.ranges().is_empty());
        assert_eq!(hits.total_hits(), 0);
    }

    fn vllm_mooncake_config() -> VllmMooncakeStoreConfig {
        VllmMooncakeStoreConfig {
            model_name: "Qwen3-0.6B".to_string(),
            block_size: 4,
            hash_algo: "sha256".to_string(),
            none_hash_seed: None,
            tenant_id: String::new(),
            tp_size: 1,
            pp_size: 1,
            pcp_size: 1,
            dcp_size: 1,
            is_mla_model: false,
            tp_replication_factor: None,
            group_ids: vec![0],
            cache_prefix: String::new(),
            store_namespace: String::new(),
            key_prefixes: None,
            key_layout: None,
            store_shard_count: None,
            kv_events_endpoint: Some("tcp://127.0.0.1:5557".to_string()),
            prefetch_threshold: None,
            enable_lookup: true,
            use_eagle: false,
            num_hash_lookahead_tokens: 0,
        }
    }

    fn runtime_watch_with_vllm_config(config: VllmMooncakeStoreConfig) -> RuntimeConfigWatch {
        let mut runtime_config = ModelRuntimeConfig::new();
        runtime_config
            .set_engine_specific(VLLM_MOONCAKE_STORE_RUNTIME_KEY, config)
            .unwrap();
        let (_tx, rx) = watch::channel(HashMap::from([(1, runtime_config)]));
        rx
    }

    fn vllm_block_hexes(
        tokens: &[u32],
        config: &VllmMooncakeStoreConfig,
        cache_salt: Option<&str>,
    ) -> Vec<String> {
        let algo = VllmHashAlgo::parse(&config.hash_algo).unwrap();
        hash_vllm_blocks(
            tokens,
            config.block_size,
            algo,
            config.none_hash_seed.as_deref(),
            cache_salt,
            config.num_hash_lookahead_tokens,
        )
        .unwrap()
        .iter()
        .map(|h| hex_encode(h))
        .collect()
    }

    #[test]
    fn test_vllm_lookup_key_prefixes_cover_tp_pp_pcp_dcp_mla_and_groups() {
        let mla = VllmMooncakeStoreConfig {
            tp_size: 8,
            is_mla_model: true,
            ..vllm_mooncake_config()
        };
        assert_eq!(
            vllm_lookup_key_prefixes(&mla),
            vec!["Qwen3-0.6B@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0"]
        );

        let gqa = VllmMooncakeStoreConfig {
            tp_size: 4,
            tp_replication_factor: Some(2),
            pp_size: 2,
            cache_prefix: "prod".to_string(),
            ..vllm_mooncake_config()
        };
        assert_eq!(
            vllm_lookup_key_prefixes(&gqa),
            vec![
                "prod@Qwen3-0.6B@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0",
                "prod@Qwen3-0.6B@tp_rank:1@pcp0@dcp0@pp_rank:0@group:0",
                "prod@Qwen3-0.6B@tp_rank:0@pcp0@dcp0@pp_rank:1@group:0",
                "prod@Qwen3-0.6B@tp_rank:1@pcp0@dcp0@pp_rank:1@group:0",
            ]
        );

        let dcp = VllmMooncakeStoreConfig {
            tp_size: 4,
            dcp_size: 2,
            ..vllm_mooncake_config()
        };
        assert_eq!(
            vllm_lookup_key_prefixes(&dcp),
            vec![
                "Qwen3-0.6B@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0",
                "Qwen3-0.6B@tp_rank:1@pcp0@dcp1@pp_rank:0@group:0",
                "Qwen3-0.6B@tp_rank:2@pcp0@dcp0@pp_rank:0@group:0",
                "Qwen3-0.6B@tp_rank:3@pcp0@dcp1@pp_rank:0@group:0",
            ]
        );

        let multi_group = VllmMooncakeStoreConfig {
            pcp_size: 2,
            group_ids: vec![0, 1],
            ..vllm_mooncake_config()
        };
        assert_eq!(
            vllm_lookup_key_prefixes(&multi_group),
            vec![
                "Qwen3-0.6B@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0",
                "Qwen3-0.6B@tp_rank:0@pcp1@dcp0@pp_rank:0@group:0",
                "Qwen3-0.6B@tp_rank:0@pcp0@dcp0@pp_rank:0@group:1",
                "Qwen3-0.6B@tp_rank:0@pcp1@dcp0@pp_rank:0@group:1",
            ]
        );

        let custom = VllmMooncakeStoreConfig {
            key_prefixes: Some(vec!["canon/shard0".to_string(), "canon/shard1".to_string()]),
            ..vllm_mooncake_config()
        };
        assert_eq!(
            vllm_lookup_key_prefixes(&custom),
            vec!["canon/shard0", "canon/shard1"]
        );
    }

    #[test]
    fn test_mooncake_page_parses_vllm_pool_keys() {
        let hash = format!("{}0123456789abcdef", "a".repeat(48));
        let key = format!(
            "prod@GLM-5.3@store_tp:4@store_pp:1@store_format:attention_head_major@store_schema:deadbeef01234567@tp_rank:2@pcp0@dcp0@pp_rank:0@group:0@{hash}"
        );
        assert_eq!(
            mooncake_page(&key),
            Some(MooncakePage {
                logical_key: Cow::Owned(format!("prod@GLM-5.3@{hash}")),
                block_hash: ExternalSequenceBlockHash(0x0123_4567_89ab_cdef),
            })
        );
        assert_eq!(
            mooncake_page_with_namespace(&key, true),
            Some(MooncakePage {
                logical_key: Cow::Owned(format!(
                    "prod@GLM-5.3@store_tp:4@store_pp:1@store_format:attention_head_major@store_schema:deadbeef01234567@{hash}"
                )),
                block_hash: ExternalSequenceBlockHash(0x0123_4567_89ab_cdef),
            })
        );
    }

    #[tokio::test]
    async fn test_vllm_rank_local_requires_all_shards_and_supports_group_fast_path() {
        let config = VllmMooncakeStoreConfig {
            tp_size: 2,
            cache_prefix: "prod".to_string(),
            ..vllm_mooncake_config()
        };
        let tokens = [10, 20, 30, 40, 50, 60, 70, 80];
        let hashes = vllm_block_hexes(&tokens, &config, None);
        let prefixes = vllm_lookup_key_prefixes(&config);
        let group0 = vllm_group_id(&hashes[0], &config).unwrap();

        let cache = HicacheSharedKvCache::new(runtime_watch_with_vllm_config(config));
        // Only shard 0 stored for block 0 -> must not count as a hit yet.
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            stored_events(&[format!("{}@{}", prefixes[0], hashes[0])], &group0),
        );
        assert_eq!(
            cache
                .check_blocks(&tokens, 4, None)
                .await
                .unwrap()
                .total_hits(),
            0
        );

        // Storing shard 1 completes block 0 and verifies the group.
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            2,
            stored_events(&[format!("{}@{}", prefixes[1], hashes[0])], &group0),
        );
        let hits = cache.check_blocks(&tokens, 4, None).await.unwrap();
        assert_eq!(hits.ranges(), vec![Range { start: 0, end: 1 }]);
        assert!(
            cache
                .group_states
                .get(&("default".into(), group0.clone()))
                .is_some_and(|v| v.1)
        );

        // Evicting one shard invalidates the group and drops the hit.
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            3,
            vec![MooncakeObjectEvent {
                event_type: "removed".to_string(),
                object_key: Some(format!("{}@{}", prefixes[0], hashes[0])),
                tenant_id: "default".to_string(),
                group_id: Some(group0),
                ..Default::default()
            }],
        );
        assert_eq!(
            cache
                .check_blocks(&tokens, 4, None)
                .await
                .unwrap()
                .total_hits(),
            0
        );
    }

    #[tokio::test]
    async fn test_vllm_logical_page_handles_heterogeneous_tp_and_store_namespace() {
        let worker_tp4 = VllmMooncakeStoreConfig {
            model_name: "GLM-5.3".to_string(),
            block_size: 4,
            tp_size: 4,
            cache_prefix: "cluster-a".to_string(),
            key_layout: Some("logical_page".to_string()),
            store_shard_count: Some(2),
            ..vllm_mooncake_config()
        };
        let worker_tp2 = VllmMooncakeStoreConfig {
            tp_size: 2,
            ..worker_tp4.clone()
        };
        let mut rt1 = ModelRuntimeConfig::new();
        rt1.set_engine_specific(VLLM_MOONCAKE_STORE_RUNTIME_KEY, worker_tp4.clone())
            .unwrap();
        let mut rt2 = ModelRuntimeConfig::new();
        rt2.set_engine_specific(VLLM_MOONCAKE_STORE_RUNTIME_KEY, worker_tp2)
            .unwrap();
        let (_tx, runtime_configs) = watch::channel(HashMap::from([(1, rt1), (2, rt2)]));
        let cache = HicacheSharedKvCache::new(runtime_configs);

        let tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        let hashes = vllm_block_hexes(&tokens, &worker_tp4, None);
        let key = |scope: &str, shard: u32, hash: &str| {
            format!(
                "{scope}@GLM-5.3@store_tp:4@store_pp:1@store_format:attention_head_major@store_schema:deadbeef01234567@tp_rank:{shard}@pcp0@dcp0@pp_rank:0@group:0@{hash}"
            )
        };
        let event = |event_type: &str, object_key: String| MooncakeObjectEvent {
            event_type: event_type.to_string(),
            object_key: Some(object_key),
            tenant_id: "default".to_string(),
            ..Default::default()
        };
        let apply = |sequence: u64, events: Vec<MooncakeObjectEvent>| {
            cache.apply_batch(
                &"default".into(),
                MooncakeKeyLayout::VllmLogicalPage,
                sequence,
                events,
            )
        };

        apply(
            1,
            vec![
                event("stored", key("cluster-a", 0, &hashes[0])),
                event("stored", key("cluster-b", 0, &hashes[1])),
                event("stored", key("cluster-b", 1, &hashes[1])),
            ],
        );
        let hits = cache.check_blocks(&tokens, 4, None).await.unwrap();
        assert_eq!(hits.total_hits(), 0);

        apply(2, vec![event("stored", key("cluster-a", 1, &hashes[0]))]);
        let hits = cache.check_blocks(&tokens, 4, None).await.unwrap();
        assert_eq!(hits.ranges(), vec![Range { start: 0, end: 1 }]);

        apply(3, vec![event("removed", key("cluster-a", 0, &hashes[0]))]);
        let hits = cache.check_blocks(&tokens, 4, None).await.unwrap();
        assert_eq!(hits.total_hits(), 0);

        apply(4, vec![event("stored", key("cluster-a", 0, &hashes[0]))]);
        let hits = cache.check_blocks(&tokens, 4, None).await.unwrap();
        assert_eq!(hits.ranges(), vec![Range { start: 0, end: 1 }]);
    }

    #[tokio::test]
    async fn test_vllm_logical_page_requires_every_group() {
        let config = VllmMooncakeStoreConfig {
            key_layout: Some("logical_page".to_string()),
            store_shard_count: Some(1),
            group_ids: vec![0, 1],
            ..vllm_mooncake_config()
        };
        let tokens = [1, 2, 3, 4, 5];
        let hash = vllm_block_hexes(&tokens, &config, None).remove(0);
        let cache = HicacheSharedKvCache::new(runtime_watch_with_vllm_config(config));
        let stored = |group: u32| MooncakeObjectEvent {
            event_type: "stored".to_string(),
            object_key: Some(format!(
                "Qwen3-0.6B@tp_rank:0@pcp0@dcp0@pp_rank:0@group:{group}@{hash}"
            )),
            tenant_id: "default".to_string(),
            ..Default::default()
        };

        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::VllmLogicalPage,
            1,
            vec![stored(0)],
        );
        let hits = cache.check_blocks(&tokens, 4, None).await.unwrap();
        assert_eq!(hits.total_hits(), 0);

        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::VllmLogicalPage,
            2,
            vec![stored(1)],
        );
        let hits = cache.check_blocks(&tokens, 4, None).await.unwrap();
        assert_eq!(hits.ranges(), vec![Range { start: 0, end: 1 }]);
    }

    #[tokio::test]
    async fn test_vllm_cbor_cache_salt_eagle_and_lookahead() {
        // sha256_cbor with cache_namespace mapped to vLLM cache_salt + EAGLE block drop.
        let eagle_cfg = VllmMooncakeStoreConfig {
            hash_algo: "sha256_cbor".to_string(),
            use_eagle: true,
            ..vllm_mooncake_config()
        };
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let hashes = vllm_block_hexes(&tokens, &eagle_cfg, Some("dynamo-cache-salt:salt-1"));
        let prefix = vllm_lookup_key_prefixes(&eagle_cfg).pop().unwrap();
        let cache = HicacheSharedKvCache::new(runtime_watch_with_vllm_config(eagle_cfg));
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            hashes
                .iter()
                .map(|h| MooncakeObjectEvent {
                    event_type: "stored".to_string(),
                    object_key: Some(format!("{prefix}@{h}")),
                    tenant_id: "default".to_string(),
                    ..Default::default()
                })
                .collect(),
        );

        // Unsalted lookup misses; salted lookup matches 3 blocks then drops 1 for EAGLE -> 2.
        assert_eq!(
            cache
                .check_blocks(&tokens, 4, None)
                .await
                .unwrap()
                .total_hits(),
            0
        );
        let hits = cache
            .check_blocks(&tokens, 4, Some("salt-1"))
            .await
            .unwrap();
        assert_eq!(hits.ranges(), vec![Range { start: 0, end: 2 }]);

        // With num_hash_lookahead_tokens > 0, lookahead hashing replaces trailing block drop.
        let lookahead_cfg = VllmMooncakeStoreConfig {
            hash_algo: "sha256".to_string(),
            use_eagle: true,
            num_hash_lookahead_tokens: 1,
            ..vllm_mooncake_config()
        };
        let la_tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        let la_hashes = vllm_block_hexes(&la_tokens, &lookahead_cfg, None);
        assert_eq!(la_hashes.len(), 2);
        let la_prefix = vllm_lookup_key_prefixes(&lookahead_cfg).pop().unwrap();
        let la_cache = HicacheSharedKvCache::new(runtime_watch_with_vllm_config(lookahead_cfg));
        la_cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            la_hashes
                .iter()
                .map(|h| MooncakeObjectEvent {
                    event_type: "stored".to_string(),
                    object_key: Some(format!("{la_prefix}@{h}")),
                    tenant_id: "default".to_string(),
                    ..Default::default()
                })
                .collect(),
        );
        let la_hits = la_cache.check_blocks(&la_tokens, 4, None).await.unwrap();
        assert_eq!(la_hits.ranges(), vec![Range { start: 0, end: 2 }]);
    }

    /// Digests from CPython hashing tokens 1..=8 as vLLM 0.34's engine core does for a
    /// request whose cache namespace is "cache_salt".
    #[tokio::test]
    async fn test_vllm_salted_lookup_matches_engine_core_digests() {
        let digests = [
            "2e5d142e578caeabda3007eb7c15d65b81cd6f2eaf1bce3bfdc9308c321cf790",
            "842128f5fa3549b7b917ef6967ae2da321436f2723f28eb42e9135ccd8d979a8",
        ];
        let config = vllm_mooncake_config();
        let prefix = vllm_lookup_key_prefixes(&config).pop().unwrap();
        let cache = HicacheSharedKvCache::new(runtime_watch_with_vllm_config(config));
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            digests
                .iter()
                .map(|digest| MooncakeObjectEvent {
                    event_type: "stored".to_string(),
                    object_key: Some(format!("{prefix}@{digest}")),
                    tenant_id: "default".to_string(),
                    ..Default::default()
                })
                .collect(),
        );

        let tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        let hits = cache
            .check_blocks(&tokens, 4, Some("cache_salt"))
            .await
            .unwrap();
        assert_eq!(hits.ranges(), vec![Range { start: 0, end: 2 }]);
        assert_eq!(
            cache
                .check_blocks(&tokens, 4, None)
                .await
                .unwrap()
                .total_hits(),
            0
        );
    }

    #[test]
    fn test_vllm_session_events_use_vllm_low_64_bit_block_hash() {
        let config = vllm_mooncake_config();
        let cache = HicacheSharedKvCache::new(runtime_watch_with_vllm_config(config.clone()));
        let index = Arc::new(SessionPrefixIndexer::new());
        cache.attach_session_prefix_index(Arc::clone(&index));

        let hashes = vllm_block_hexes(&[1, 2, 3, 4, 5, 6, 7, 8], &config, None);
        let ext0 = ExternalSequenceBlockHash(block_hash_hex_to_external_u64(&hashes[0]).unwrap());
        let ext1 = ExternalSequenceBlockHash(block_hash_hex_to_external_u64(&hashes[1]).unwrap());
        let device = WorkerWithDpRank::new(9, 0);
        index
            .update_session_from_stored_blocks("sess-vllm", device, None, &[ext0, ext1])
            .unwrap();

        let prefix = vllm_lookup_key_prefixes(&config).pop().unwrap();
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            vec![MooncakeObjectEvent {
                event_type: "stored".to_string(),
                object_key: Some(format!("{prefix}@{}", hashes[1])),
                tenant_id: "default".to_string(),
                medium: Some("cpu".to_string()),
                session_id: Some("sess-vllm".to_string()),
                ..Default::default()
            }],
        );

        let shared: Vec<_> = index
            .get_session_residency("sess-vllm")
            .into_iter()
            .filter(|(owner, _, _)| *owner == MOONCAKE_SESSION_OWNER)
            .collect();
        assert_eq!(shared.len(), 1);
        assert_eq!(index.get_node(shared[0].2).unwrap().block_hash(), ext1);
    }

    #[tokio::test]
    async fn test_mixed_sglang_and_vllm_workers_skip_shared_cache() {
        let mut sglang_rt = ModelRuntimeConfig::new();
        sglang_rt
            .set_engine_specific(SGLANG_HICACHE_MOONCAKE_RUNTIME_KEY, mooncake_config())
            .unwrap();
        let mut vllm_rt = ModelRuntimeConfig::new();
        vllm_rt
            .set_engine_specific(VLLM_MOONCAKE_STORE_RUNTIME_KEY, vllm_mooncake_config())
            .unwrap();
        let (_tx, runtime_configs) = watch::channel(HashMap::from([(1, sglang_rt), (2, vllm_rt)]));
        let cache = HicacheSharedKvCache::new(runtime_configs);
        assert!(cache.kv_events_endpoint().is_none());
        assert_eq!(
            cache
                .check_blocks(&[1, 2, 3, 4], 4, None)
                .await
                .unwrap()
                .total_hits(),
            0
        );
    }

    #[tokio::test]
    async fn test_vllm_logical_namespace_explicit_prefixes_seed_and_prefetch_threshold() {
        // Explicit store_namespace in logical_page mode isolates sibling namespaces.
        let ns_a = "@store_tp:4@store_pp:1@store_format:attention_head_major@store_schema:aaa";
        let ns_b = "@store_tp:4@store_pp:1@store_format:attention_head_major@store_schema:bbb";
        let ns_cfg = VllmMooncakeStoreConfig {
            store_namespace: ns_a.to_string(),
            key_layout: Some("logical_page".to_string()),
            store_shard_count: Some(1),
            none_hash_seed: Some("custom-seed".to_string()),
            prefetch_threshold: Some(5),
            ..vllm_mooncake_config()
        };
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        let hashes = vllm_block_hexes(&tokens, &ns_cfg, None);
        let cache = HicacheSharedKvCache::new(runtime_watch_with_vllm_config(ns_cfg));
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::VllmLogicalNamespace,
            1,
            vec![
                MooncakeObjectEvent {
                    event_type: "stored".to_string(),
                    object_key: Some(format!(
                        "Qwen3-0.6B{ns_a}@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0@{}",
                        hashes[0]
                    )),
                    tenant_id: "default".to_string(),
                    ..Default::default()
                },
                MooncakeObjectEvent {
                    event_type: "stored".to_string(),
                    object_key: Some(format!(
                        "Qwen3-0.6B{ns_b}@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0@{}",
                        hashes[1]
                    )),
                    tenant_id: "default".to_string(),
                    ..Default::default()
                },
            ],
        );
        // Only ns_a block 0 hits; 1 block (4 tokens) is below prefetch_threshold=5 -> loadable 0.
        let hits = cache.check_blocks(&tokens, 4, None).await.unwrap();
        assert_eq!(hits.ranges(), vec![Range { start: 0, end: 1 }]);
        assert_eq!(hits.loadable_beyond(0), 0);

        // Storing ns_a block 1 clears the 5-token threshold (2 blocks = 8 tokens).
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::VllmLogicalNamespace,
            2,
            vec![MooncakeObjectEvent {
                event_type: "stored".to_string(),
                object_key: Some(format!(
                    "Qwen3-0.6B{ns_a}@tp_rank:1@pcp0@dcp0@pp_rank:0@group:0@{}",
                    hashes[1]
                )),
                tenant_id: "default".to_string(),
                ..Default::default()
            }],
        );
        let hits = cache.check_blocks(&tokens, 4, None).await.unwrap();
        assert_eq!(hits.loadable_beyond(0), 2);

        // Explicit key_prefixes bypass rank expansion in rank_local mode.
        let custom_cfg = VllmMooncakeStoreConfig {
            key_prefixes: Some(vec!["canon/s0".to_string(), "canon/s1".to_string()]),
            ..vllm_mooncake_config()
        };
        let custom_hashes = vllm_block_hexes(&tokens, &custom_cfg, None);
        let custom_cache = HicacheSharedKvCache::new(runtime_watch_with_vllm_config(custom_cfg));
        custom_cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            vec![
                MooncakeObjectEvent {
                    event_type: "stored".to_string(),
                    object_key: Some(format!("canon/s0@{}", custom_hashes[0])),
                    tenant_id: "default".to_string(),
                    ..Default::default()
                },
                MooncakeObjectEvent {
                    event_type: "stored".to_string(),
                    object_key: Some(format!("canon/s1@{}", custom_hashes[0])),
                    tenant_id: "default".to_string(),
                    ..Default::default()
                },
            ],
        );
        let custom_hits = custom_cache.check_blocks(&tokens, 4, None).await.unwrap();
        assert_eq!(custom_hits.ranges(), vec![Range { start: 0, end: 1 }]);
    }

    #[test]
    fn test_vllm_validate_bounds_prefix_expansion_and_overflow() {
        let at_limit = VllmMooncakeStoreConfig {
            tp_size: 128,
            pp_size: 128,
            ..vllm_mooncake_config()
        };
        assert!(at_limit.validate().is_ok());

        let over_limit = VllmMooncakeStoreConfig {
            tp_size: 256,
            pp_size: 128,
            ..vllm_mooncake_config()
        };
        assert!(over_limit.validate().is_err());

        let overflow = VllmMooncakeStoreConfig {
            tp_size: u32::MAX,
            pp_size: u32::MAX,
            pcp_size: u32::MAX,
            ..vllm_mooncake_config()
        };
        assert!(overflow.validate().is_err());

        let too_many_explicit = VllmMooncakeStoreConfig {
            key_prefixes: Some(
                (0..=MAX_VLLM_LOOKUP_PREFIXES)
                    .map(|idx| format!("prefix-{idx}"))
                    .collect(),
            ),
            ..vllm_mooncake_config()
        };
        assert!(too_many_explicit.validate().is_err());

        let logical_page = |store_shard_count, pp_size| VllmMooncakeStoreConfig {
            key_layout: Some("logical_page".to_string()),
            store_shard_count,
            pp_size,
            ..vllm_mooncake_config()
        };
        assert!(logical_page(Some(128), 128).validate().is_ok());
        assert!(logical_page(None, 1).validate().is_err());
        assert!(logical_page(Some(0), 1).validate().is_err());
        assert!(logical_page(Some(256), 128).validate().is_err());
        assert!(logical_page(Some(u32::MAX), u32::MAX).validate().is_err());
    }

    #[test]
    fn test_vllm_has_same_layout_treats_key_prefixes_order_independently() {
        let cfg_ab = VllmMooncakeStoreConfig {
            key_prefixes: Some(vec!["prefix-a".to_string(), "prefix-b".to_string()]),
            ..vllm_mooncake_config()
        };
        let cfg_ba = VllmMooncakeStoreConfig {
            key_prefixes: Some(vec!["prefix-b".to_string(), "prefix-a".to_string()]),
            ..vllm_mooncake_config()
        };
        let cfg_ac = VllmMooncakeStoreConfig {
            key_prefixes: Some(vec!["prefix-a".to_string(), "prefix-c".to_string()]),
            ..vllm_mooncake_config()
        };
        assert!(cfg_ab.has_same_layout(&cfg_ba));
        assert!(!cfg_ab.has_same_layout(&cfg_ac));

        let logical_tp4 = VllmMooncakeStoreConfig {
            tp_size: 4,
            key_layout: Some("logical_page".to_string()),
            store_shard_count: Some(4),
            ..vllm_mooncake_config()
        };
        let logical_tp2 = VllmMooncakeStoreConfig {
            tp_size: 2,
            ..logical_tp4.clone()
        };
        let fewer_shards = VllmMooncakeStoreConfig {
            store_shard_count: Some(2),
            ..logical_tp4.clone()
        };
        assert!(logical_tp4.has_same_layout(&logical_tp2));
        assert!(!logical_tp4.has_same_layout(&fewer_shards));
    }

    #[test]
    fn test_mooncake_page_preserves_literal_store_token_in_cache_prefix() {
        let hash = format!("{}0123456789abcdef", "b".repeat(48));
        let plain_key =
            format!("prod@store_blue@GLM-5.3@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0@{hash}");
        assert_eq!(
            mooncake_page(&plain_key),
            Some(MooncakePage {
                logical_key: Cow::Owned(format!("prod@store_blue@GLM-5.3@{hash}")),
                block_hash: ExternalSequenceBlockHash(0x0123_4567_89ab_cdef),
            })
        );

        let canonical_key = format!(
            "prod@store_blue@GLM-5.3@store_tp:4@store_pp:1@store_format:attention_head_major@store_schema:deadbeef01234567@tp_rank:2@pcp0@dcp0@pp_rank:0@group:0@{hash}"
        );
        assert_eq!(
            mooncake_page(&canonical_key),
            Some(MooncakePage {
                logical_key: Cow::Owned(format!("prod@store_blue@GLM-5.3@{hash}")),
                block_hash: ExternalSequenceBlockHash(0x0123_4567_89ab_cdef),
            })
        );
        assert_eq!(
            mooncake_page_with_namespace(&canonical_key, true),
            Some(MooncakePage {
                logical_key: Cow::Owned(format!(
                    "prod@store_blue@GLM-5.3@store_tp:4@store_pp:1@store_format:attention_head_major@store_schema:deadbeef01234567@{hash}"
                )),
                block_hash: ExternalSequenceBlockHash(0x0123_4567_89ab_cdef),
            })
        );
    }

    #[tokio::test]
    async fn test_vllm_exact_block_aligned_prompt_caps_final_block() {
        let config = VllmMooncakeStoreConfig {
            block_size: 16,
            ..vllm_mooncake_config()
        };
        let tokens_33: Vec<u32> = (1..=33).collect();
        let tokens_32 = &tokens_33[..32];
        let tokens_16 = &tokens_33[..16];
        let hashes = vllm_block_hexes(&tokens_33, &config, None);
        assert_eq!(hashes.len(), 2);

        let prefix = vllm_lookup_key_prefixes(&config).pop().unwrap();
        let cache = HicacheSharedKvCache::new(runtime_watch_with_vllm_config(config));
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            hashes
                .iter()
                .map(|h| MooncakeObjectEvent {
                    event_type: "stored".to_string(),
                    object_key: Some(format!("{prefix}@{h}")),
                    tenant_id: "default".to_string(),
                    ..Default::default()
                })
                .collect(),
        );

        let hits_32 = cache.check_blocks(tokens_32, 16, None).await.unwrap();
        assert_eq!(hits_32.ranges(), vec![Range { start: 0, end: 1 }]);
        assert_eq!(hits_32.total_hits(), 1);

        let hits_33 = cache.check_blocks(&tokens_33, 16, None).await.unwrap();
        assert_eq!(hits_33.ranges(), vec![Range { start: 0, end: 2 }]);
        assert_eq!(hits_33.total_hits(), 2);

        let hits_16 = cache.check_blocks(tokens_16, 16, None).await.unwrap();
        assert_eq!(hits_16.total_hits(), 0);
    }

    #[tokio::test]
    async fn test_vllm_enable_lookup_false_skips_shared_cache_including_mixed_pools() {
        let enabled = vllm_mooncake_config();
        let disabled = VllmMooncakeStoreConfig {
            enable_lookup: false,
            ..enabled.clone()
        };
        let tokens = [1, 2, 3, 4, 5];
        let hash0 = vllm_block_hexes(&tokens, &enabled, None).pop().unwrap();
        let prefix = vllm_lookup_key_prefixes(&enabled).pop().unwrap();

        let mut rt_enabled = ModelRuntimeConfig::new();
        rt_enabled
            .set_engine_specific(VLLM_MOONCAKE_STORE_RUNTIME_KEY, enabled)
            .unwrap();
        let mut rt_disabled = ModelRuntimeConfig::new();
        rt_disabled
            .set_engine_specific(VLLM_MOONCAKE_STORE_RUNTIME_KEY, disabled)
            .unwrap();

        let (_tx_single, single_watch) = watch::channel(HashMap::from([(1, rt_disabled.clone())]));
        let single_cache = HicacheSharedKvCache::new(single_watch);
        assert!(single_cache.kv_events_endpoint().is_none());

        let (_tx_mixed, mixed_watch) =
            watch::channel(HashMap::from([(1, rt_enabled), (2, rt_disabled)]));
        let mixed_cache = HicacheSharedKvCache::new(mixed_watch);
        mixed_cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::Hicache,
            1,
            vec![MooncakeObjectEvent {
                event_type: "stored".to_string(),
                object_key: Some(format!("{prefix}@{hash0}")),
                tenant_id: "default".to_string(),
                ..Default::default()
            }],
        );
        assert!(mixed_cache.kv_events_endpoint().is_none());
        assert_eq!(
            mixed_cache
                .check_blocks(&tokens, 4, None)
                .await
                .unwrap()
                .total_hits(),
            0
        );
    }

    #[test]
    fn test_same_batch_store_remove_store_uses_distinct_group_generations() {
        let cache =
            HicacheSharedKvCache::new(runtime_watch_with_vllm_config(vllm_mooncake_config()));
        let tenant: Arc<str> = "default".into();
        let group_key = (Arc::clone(&tenant), "group-same-batch".to_string());

        cache.apply_batch(
            &tenant,
            MooncakeKeyLayout::Hicache,
            1,
            vec![MooncakeObjectEvent {
                event_type: "stored".to_string(),
                object_key: Some("k0".to_string()),
                tenant_id: "default".to_string(),
                group_id: Some("group-same-batch".to_string()),
                ..Default::default()
            }],
        );
        let first_gen = cache.group_states.get(&group_key).unwrap().0;

        cache.apply_batch(
            &tenant,
            MooncakeKeyLayout::Hicache,
            2,
            vec![
                MooncakeObjectEvent {
                    event_type: "stored".to_string(),
                    object_key: Some("k0".to_string()),
                    tenant_id: "default".to_string(),
                    group_id: Some("group-same-batch".to_string()),
                    ..Default::default()
                },
                MooncakeObjectEvent {
                    event_type: "removed".to_string(),
                    object_key: Some("k0".to_string()),
                    tenant_id: "default".to_string(),
                    group_id: Some("group-same-batch".to_string()),
                    ..Default::default()
                },
                MooncakeObjectEvent {
                    event_type: "stored".to_string(),
                    object_key: Some("k1".to_string()),
                    tenant_id: "default".to_string(),
                    group_id: Some("group-same-batch".to_string()),
                    ..Default::default()
                },
            ],
        );
        let after_same_batch = *cache.group_states.get(&group_key).unwrap();
        assert_eq!(after_same_batch.0, first_gen + 2);
        assert!(!after_same_batch.1);
    }

    #[tokio::test]
    async fn test_vllm_sub_block_aggregation_for_dcp_and_hybrid_router_block_sizes() {
        // DCP=8 / Hybrid scenario: store hashes at block_size=64, router indexes at 512.
        let dcp8_cfg = VllmMooncakeStoreConfig {
            block_size: 64,
            dcp_size: 8,
            tp_size: 8,
            key_layout: Some("logical_page".to_string()),
            store_shard_count: Some(1),
            prefetch_threshold: Some(1024),
            ..vllm_mooncake_config()
        };
        let tokens_1025: Vec<u32> = (1..=1025).collect();
        let hashes_64 = vllm_block_hexes(&tokens_1025, &dcp8_cfg, None);
        assert_eq!(hashes_64.len(), 16);

        let cache = HicacheSharedKvCache::new(runtime_watch_with_vllm_config(dcp8_cfg));
        // Store 15 of 16 sub-blocks (full router block 0 + 7/8 of router block 1).
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::VllmLogicalPage,
            1,
            hashes_64[..15]
                .iter()
                .map(|h| MooncakeObjectEvent {
                    event_type: "stored".to_string(),
                    object_key: Some(format!(
                        "Qwen3-0.6B@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0@{h}"
                    )),
                    tenant_id: "default".to_string(),
                    ..Default::default()
                })
                .collect(),
        );
        let partial_hits = cache.check_blocks(&tokens_1025, 512, None).await.unwrap();
        assert_eq!(partial_hits.ranges(), vec![Range { start: 0, end: 1 }]);
        // 1 router block (512 tokens) is below prefetch_threshold=1024 (2 router blocks).
        assert_eq!(partial_hits.loadable_beyond(0), 0);

        // Storing the 16th sub-block completes router block 1.
        cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::VllmLogicalPage,
            2,
            vec![MooncakeObjectEvent {
                event_type: "stored".to_string(),
                object_key: Some(format!(
                    "Qwen3-0.6B@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0@{}",
                    hashes_64[15]
                )),
                tenant_id: "default".to_string(),
                ..Default::default()
            }],
        );
        let full_hits = cache.check_blocks(&tokens_1025, 512, None).await.unwrap();
        assert_eq!(full_hits.ranges(), vec![Range { start: 0, end: 2 }]);
        assert_eq!(full_hits.loadable_beyond(0), 2);

        // Exact-aligned 1024-token prompt drops the last store block -> only 1 router block hits.
        let aligned_hits = cache
            .check_blocks(&tokens_1025[..1024], 512, None)
            .await
            .unwrap();
        assert_eq!(aligned_hits.ranges(), vec![Range { start: 0, end: 1 }]);

        // Non-divisible router block sizes (100 % 64 != 0, 32 % 64 != 0) skip cleanly.
        assert_eq!(
            cache
                .check_blocks(&tokens_1025, 100, None)
                .await
                .unwrap()
                .total_hits(),
            0
        );
        assert_eq!(
            cache
                .check_blocks(&tokens_1025, 32, None)
                .await
                .unwrap()
                .total_hits(),
            0
        );

        // DCP=4 with MTP lookahead: store hashes at block_size=256, router indexes at 1024.
        let dcp4_cfg = VllmMooncakeStoreConfig {
            block_size: 256,
            dcp_size: 4,
            tp_size: 4,
            key_layout: Some("logical_page".to_string()),
            store_shard_count: Some(1),
            num_hash_lookahead_tokens: 1,
            ..vllm_mooncake_config()
        };
        let tokens_2049: Vec<u32> = (1..=2049).collect();
        let hashes_256 = vllm_block_hexes(&tokens_2049, &dcp4_cfg, None);
        assert_eq!(hashes_256.len(), 8);

        let dcp4_cache = HicacheSharedKvCache::new(runtime_watch_with_vllm_config(dcp4_cfg));
        dcp4_cache.apply_batch(
            &"default".into(),
            MooncakeKeyLayout::VllmLogicalPage,
            1,
            hashes_256
                .iter()
                .map(|h| MooncakeObjectEvent {
                    event_type: "stored".to_string(),
                    object_key: Some(format!(
                        "Qwen3-0.6B@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0@{h}"
                    )),
                    tenant_id: "default".to_string(),
                    ..Default::default()
                })
                .collect(),
        );
        let dcp4_hits = dcp4_cache
            .check_blocks(&tokens_2049, 1024, None)
            .await
            .unwrap();
        assert_eq!(dcp4_hits.ranges(), vec![Range { start: 0, end: 2 }]);

        let dcp4_aligned = dcp4_cache
            .check_blocks(&tokens_2049[..2048], 1024, None)
            .await
            .unwrap();
        assert_eq!(dcp4_aligned.ranges(), vec![Range { start: 0, end: 1 }]);
    }
}
