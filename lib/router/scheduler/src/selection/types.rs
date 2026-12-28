// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use crate::config::RouterConfigOverride;
use crate::identity::{RoutingPartitionId, default_routing_group};
use crate::kv_hints::{
    KvHint, WorkerKvTransferKeys, WorkerKvTransferKeysCache, WorkerKvTransferKeysExt,
};
use crate::overlap_summary::MooncakeOverlapSummary;
use crate::protocols::{RoutingConstraints, WorkerConfigLike};
use crate::types::{PotentialLoad, SessionContext, WorkerSelectionInputTrigger};
pub use crate::{OverlapScoresResponse, SharedCacheOverlapScore, WorkerOverlapScore};
use dynamo_kv_hashing::multimodal::BlockExtraInfo;
use dynamo_kv_hints::{KvHintTransferWorkerMetadata, KvTransferEnforcement};
use dynamo_kv_indexer::RemoteFetchCapabilities;
use dynamo_router_protocol::worker::{DpRank, WorkerId, WorkerWithDpRank};
use dynamo_session_affinity::WorkerAffinityTarget;

use super::input::{MmRoutingInfoRequest, PromptRequest};

pub const DEFAULT_MODEL_NAME: &str = "default";

pub const REQUEST_BODY_LIMIT_BYTES: usize = 8 * 1024 * 1024;

fn default_model_name() -> String {
    DEFAULT_MODEL_NAME.to_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerLifecycle {
    Incomplete,
    Schedulable,
    Draining,
    Unschedulable,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SelectionWorkerConfig {
    pub endpoint: String,
    pub data_parallel_start_rank: u32,
    pub data_parallel_size: u32,
    pub max_num_batched_tokens: Option<u64>,
    pub total_kv_blocks: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_num_seqs: Option<u64>,
    /// Host-pinned capacity, in KV blocks, of each rank's attached cache owner (KVCR instance).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_owner_capacity_blocks: Option<u64>,
    pub stable_routing_id: Option<String>,
    pub lookahead_tokens: Option<u32>,
    #[serde(default)]
    pub taints: HashSet<String>,
    #[serde(default)]
    pub topology_domains: HashMap<String, String>,
    pub kv_transfer_domain: Option<String>,
    pub kv_transfer_enforcement: Option<KvTransferEnforcement>,
    pub kv_transfer_preferred_weight: Option<f32>,
    /// Backend role used to match router-hint sources to targets. Presence
    /// means the worker can consume router hints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router_hint_worker_type: Option<String>,
    /// Per-global-DP-rank KV control endpoints a hint target fetches from.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub router_hint_source_control_endpoints: HashMap<u32, String>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub router_hint_remote_fetch_capabilities: HashMap<u32, RemoteFetchCapabilities>,
    /// How the worker publishes KV events; a `state_agent_v2` worker is never
    /// a router-hint source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_event_source_mode: Option<String>,
    /// Derived from the fields above on first use; published configs are
    /// replaced, never mutated.
    #[serde(skip)]
    pub kv_transfer_keys: WorkerKvTransferKeysCache,
}

impl WorkerConfigLike for SelectionWorkerConfig {
    fn data_parallel_start_rank(&self) -> u32 {
        self.data_parallel_start_rank
    }

    fn data_parallel_size(&self) -> u32 {
        self.data_parallel_size
    }

    fn max_num_batched_tokens(&self) -> Option<u64> {
        self.max_num_batched_tokens
    }

    fn total_kv_blocks(&self) -> Option<u64> {
        self.total_kv_blocks
    }

    fn max_num_seqs(&self) -> Option<u64> {
        self.max_num_seqs
    }

    fn cache_owner_capacity_blocks(&self) -> Option<u64> {
        self.cache_owner_capacity_blocks
    }

    fn taints(&self) -> &HashSet<String> {
        &self.taints
    }

    fn topology_domains(&self) -> Option<&HashMap<String, String>> {
        Some(&self.topology_domains)
    }

    fn kv_transfer_domain(&self) -> Option<&str> {
        self.kv_transfer_domain.as_deref()
    }

    fn kv_transfer_enforcement(&self) -> Option<KvTransferEnforcement> {
        self.kv_transfer_enforcement
    }

    fn kv_hint_transfer_metadata_for_dp_rank(
        &self,
        dp_rank: DpRank,
    ) -> Option<KvHintTransferWorkerMetadata<'_>> {
        let worker_type = self.router_hint_worker_type.as_deref()?;
        if worker_type.is_empty() {
            return None;
        }
        // A state-agent worker's blocks are served by its cache owner.
        let is_source = self.kv_event_source_mode.as_deref() != Some("state_agent_v2");
        Some(KvHintTransferWorkerMetadata {
            worker_type,
            source_control_endpoint: self
                .router_hint_source_control_endpoints
                .get(&dp_rank)
                .map(String::as_str)
                .filter(|endpoint| is_source && !endpoint.is_empty()),
        })
    }

    fn remote_fetch_capabilities_for_dp_rank(
        &self,
        dp_rank: DpRank,
    ) -> Option<Cow<'_, RemoteFetchCapabilities>> {
        self.router_hint_remote_fetch_capabilities
            .get(&dp_rank)
            .map(Cow::Borrowed)
    }

    fn kv_transfer_keys(&self) -> Cow<'_, WorkerKvTransferKeys> {
        Cow::Borrowed(
            self.kv_transfer_keys
                .get_or_init(|| WorkerKvTransferKeys::of(self)),
        )
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkerCatalogRecord {
    pub worker_id: WorkerId,
    pub model_name: String,
    pub routing_group: String,
    pub lifecycle: WorkerLifecycle,
    pub endpoint: Option<String>,
    pub kv_events_endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub kv_events_endpoints: HashMap<u32, String>,
    pub replay_endpoint: Option<String>,
    pub block_size: Option<u32>,
    pub data_parallel_start_rank: Option<u32>,
    pub data_parallel_size: Option<u32>,
    pub max_num_batched_tokens: Option<u64>,
    pub total_kv_blocks: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_num_seqs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_owner_capacity_blocks: Option<u64>,
    pub stable_routing_id: Option<String>,
    pub lookahead_tokens: Option<u32>,
    #[serde(default)]
    pub taints: HashSet<String>,
    #[serde(default)]
    pub topology_domains: HashMap<String, String>,
    pub kv_transfer_domain: Option<String>,
    pub kv_transfer_enforcement: Option<KvTransferEnforcement>,
    pub kv_transfer_preferred_weight: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router_hint_worker_type: Option<String>,
    /// Role advertised only to selectors that resolve engine-native transfer IDs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router_hint_native_ids_worker_type: Option<String>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub router_hint_source_control_endpoints: HashMap<u32, String>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub router_hint_remote_fetch_capabilities: HashMap<u32, RemoteFetchCapabilities>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_event_source_mode: Option<String>,
    /// The KV event source derives multimodal pad values from engine identities
    /// (SGLang after sgl-project/sglang#43043). Unset means a legacy source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_owned_mm_identity: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mm_request_cache_scope: Option<bool>,
    /// The KV event source sends one remove per block however many times it stored
    /// the block (SGLang). Unset means a remove per store (vLLM).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idempotent_stores: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub not_schedulable_reasons: Vec<String>,
}

impl WorkerCatalogRecord {
    pub fn new(req: WorkerRequest) -> Self {
        Self {
            worker_id: req.worker_id,
            model_name: req.model_name,
            routing_group: req.routing_group,
            lifecycle: WorkerLifecycle::Incomplete,
            endpoint: req.endpoint,
            kv_events_endpoint: req.kv_events_endpoint,
            kv_events_endpoints: req.kv_events_endpoints,
            replay_endpoint: req.replay_endpoint,
            block_size: req.block_size,
            data_parallel_start_rank: req.data_parallel_start_rank,
            data_parallel_size: req.data_parallel_size,
            max_num_batched_tokens: req.max_num_batched_tokens,
            total_kv_blocks: req.total_kv_blocks,
            max_num_seqs: req.max_num_seqs,
            cache_owner_capacity_blocks: req.cache_owner_capacity_blocks,
            stable_routing_id: req.stable_routing_id,
            lookahead_tokens: req.lookahead_tokens,
            taints: req.taints,
            topology_domains: req.topology_domains,
            kv_transfer_domain: req.kv_transfer_domain,
            kv_transfer_enforcement: req.kv_transfer_enforcement,
            kv_transfer_preferred_weight: req.kv_transfer_preferred_weight,
            router_hint_worker_type: req.router_hint_worker_type,
            router_hint_native_ids_worker_type: req.router_hint_native_ids_worker_type,
            router_hint_source_control_endpoints: req.router_hint_source_control_endpoints,
            router_hint_remote_fetch_capabilities: req.router_hint_remote_fetch_capabilities,
            kv_event_source_mode: req.kv_event_source_mode,
            engine_owned_mm_identity: req.engine_owned_mm_identity,
            mm_request_cache_scope: req.mm_request_cache_scope,
            idempotent_stores: req.idempotent_stores,
            not_schedulable_reasons: Vec::new(),
        }
    }

    pub fn key(&self) -> RoutingPartitionId {
        RoutingPartitionId::new(self.model_name.clone(), self.routing_group.clone())
    }

    pub(super) fn dp_start(&self) -> u32 {
        self.data_parallel_start_rank.unwrap_or(0)
    }

    pub fn dp_size(&self) -> u32 {
        self.data_parallel_size.unwrap_or(1)
    }

    pub fn dp_ranks(&self) -> std::ops::Range<u32> {
        let start = self.dp_start();
        let size = self.dp_size();
        start..start.saturating_add(size)
    }

    pub(super) fn scheduler_config(&self) -> Option<SelectionWorkerConfig> {
        Some(SelectionWorkerConfig {
            endpoint: self.endpoint.clone()?,
            data_parallel_start_rank: self.dp_start(),
            data_parallel_size: self.dp_size(),
            max_num_batched_tokens: self.max_num_batched_tokens,
            total_kv_blocks: self.total_kv_blocks,
            max_num_seqs: self.max_num_seqs,
            cache_owner_capacity_blocks: self.cache_owner_capacity_blocks,
            stable_routing_id: self.stable_routing_id.clone(),
            lookahead_tokens: self.lookahead_tokens,
            taints: self.taints.clone(),
            topology_domains: self.topology_domains.clone(),
            kv_transfer_domain: self.kv_transfer_domain.clone(),
            kv_transfer_enforcement: self.kv_transfer_enforcement,
            kv_transfer_preferred_weight: self.kv_transfer_preferred_weight,
            router_hint_worker_type: self
                .router_hint_native_ids_worker_type
                .as_ref()
                .or(self.router_hint_worker_type.as_ref())
                .cloned(),
            router_hint_source_control_endpoints: self.router_hint_source_control_endpoints.clone(),
            router_hint_remote_fetch_capabilities: self
                .router_hint_remote_fetch_capabilities
                .clone(),
            kv_event_source_mode: self.kv_event_source_mode.clone(),
            kv_transfer_keys: Default::default(),
        })
    }

    pub fn listener_endpoints(&self) -> HashMap<u32, String> {
        if !self.kv_events_endpoints.is_empty() {
            return self.kv_events_endpoints.clone();
        }

        match (self.dp_size(), self.kv_events_endpoint.clone()) {
            (1, Some(endpoint)) => HashMap::from([(self.dp_start(), endpoint)]),
            _ => HashMap::new(),
        }
    }

    pub(super) fn missing_schedulable_metadata(&self, queueing_enabled: bool) -> Vec<String> {
        let mut missing = Vec::new();

        if self.endpoint.as_deref().is_none_or(str::is_empty) {
            missing.push("endpoint is required".to_string());
        }
        if self.block_size.is_none_or(|block_size| block_size == 0) {
            missing.push("block_size must be greater than 0".to_string());
        }
        if self.dp_size() == 0 {
            missing.push("data_parallel_size must be greater than 0".to_string());
        }
        if queueing_enabled && self.max_num_batched_tokens.is_none() {
            missing
                .push("max_num_batched_tokens is required while queueing is enabled".to_string());
        }
        missing
    }
}

// Implemented manually because `model_name` and `routing_group` have custom
// default values.
impl Default for WorkerRequest {
    fn default() -> Self {
        Self {
            worker_id: 0,
            model_name: default_model_name(),
            routing_group: default_routing_group(),
            endpoint: None,
            kv_events_endpoint: None,
            kv_events_endpoints: HashMap::new(),
            replay_endpoint: None,
            block_size: None,
            data_parallel_start_rank: None,
            data_parallel_size: None,
            max_num_batched_tokens: None,
            total_kv_blocks: None,
            max_num_seqs: None,
            cache_owner_capacity_blocks: None,
            stable_routing_id: None,
            lookahead_tokens: None,
            taints: HashSet::new(),
            topology_domains: HashMap::new(),
            kv_transfer_domain: None,
            kv_transfer_enforcement: None,
            kv_transfer_preferred_weight: None,
            router_hint_worker_type: None,
            router_hint_native_ids_worker_type: None,
            router_hint_source_control_endpoints: HashMap::new(),
            router_hint_remote_fetch_capabilities: HashMap::new(),
            kv_event_source_mode: None,
            engine_owned_mm_identity: None,
            mm_request_cache_scope: None,
            idempotent_stores: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct WorkerRequest {
    pub worker_id: WorkerId,
    #[serde(default = "default_model_name")]
    pub model_name: String,
    #[serde(default = "default_routing_group")]
    pub routing_group: String,
    pub endpoint: Option<String>,
    pub kv_events_endpoint: Option<String>,
    #[serde(default)]
    pub kv_events_endpoints: HashMap<u32, String>,
    pub replay_endpoint: Option<String>,
    pub block_size: Option<u32>,
    pub data_parallel_start_rank: Option<u32>,
    pub data_parallel_size: Option<u32>,
    pub max_num_batched_tokens: Option<u64>,
    pub total_kv_blocks: Option<u64>,
    pub max_num_seqs: Option<u64>,
    /// Host-pinned capacity, in KV blocks, of each rank's attached cache owner (KVCR instance).
    pub cache_owner_capacity_blocks: Option<u64>,
    pub stable_routing_id: Option<String>,
    #[serde(alias = "is_eagle")]
    pub lookahead_tokens: Option<u32>,
    #[serde(default)]
    pub taints: HashSet<String>,
    #[serde(default)]
    pub topology_domains: HashMap<String, String>,
    pub kv_transfer_domain: Option<String>,
    pub kv_transfer_enforcement: Option<KvTransferEnforcement>,
    pub kv_transfer_preferred_weight: Option<f32>,
    /// Backend role for router-hint source/target matching. Set it to mark the
    /// worker as able to consume router hints.
    #[serde(default)]
    pub router_hint_worker_type: Option<String>,
    /// Role advertised only to selectors that resolve engine-native transfer IDs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router_hint_native_ids_worker_type: Option<String>,
    /// Per-global-DP-rank KV control endpoints this worker can serve hints from.
    #[serde(default)]
    pub router_hint_source_control_endpoints: HashMap<u32, String>,
    #[serde(default)]
    pub router_hint_remote_fetch_capabilities: HashMap<u32, RemoteFetchCapabilities>,
    #[serde(default)]
    pub kv_event_source_mode: Option<String>,
    /// The KV event source derives multimodal pad values from engine identities
    /// (SGLang after sgl-project/sglang#43043). Unset means a legacy source.
    #[serde(default, deserialize_with = "strict_bool")]
    pub engine_owned_mm_identity: Option<bool>,
    #[serde(default, deserialize_with = "strict_bool")]
    pub mm_request_cache_scope: Option<bool>,
    /// The KV event source sends one remove per block however many times it stored
    /// the block (SGLang). Unset means a remove per store (vLLM).
    #[serde(default, deserialize_with = "strict_bool")]
    pub idempotent_stores: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct WorkerPatchRequest {
    pub endpoint: Option<String>,
    pub kv_events_endpoint: Option<String>,
    pub kv_events_endpoints: Option<HashMap<u32, String>>,
    pub replay_endpoint: Option<String>,
    pub block_size: Option<u32>,
    pub data_parallel_start_rank: Option<u32>,
    pub data_parallel_size: Option<u32>,
    pub max_num_batched_tokens: Option<u64>,
    pub total_kv_blocks: Option<u64>,
    pub max_num_seqs: Option<u64>,
    pub stable_routing_id: Option<String>,
    #[serde(alias = "is_eagle")]
    pub lookahead_tokens: Option<u32>,
    pub taints: Option<HashSet<String>>,
    pub topology_domains: Option<HashMap<String, String>>,
    pub kv_transfer_domain: Option<String>,
    pub kv_transfer_enforcement: Option<KvTransferEnforcement>,
    pub kv_transfer_preferred_weight: Option<f32>,
    #[serde(default)]
    pub router_hint_worker_type: Option<String>,
    /// Role advertised only to selectors that resolve engine-native transfer IDs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router_hint_native_ids_worker_type: Option<String>,
    #[serde(default)]
    pub router_hint_source_control_endpoints: Option<HashMap<u32, String>>,
    #[serde(default)]
    pub router_hint_remote_fetch_capabilities: Option<HashMap<u32, RemoteFetchCapabilities>>,
    #[serde(default)]
    pub kv_event_source_mode: Option<String>,
    #[serde(default, deserialize_with = "strict_bool")]
    pub engine_owned_mm_identity: Option<bool>,
    #[serde(default, deserialize_with = "strict_bool")]
    pub mm_request_cache_scope: Option<bool>,
    #[serde(default, deserialize_with = "strict_bool")]
    pub idempotent_stores: Option<bool>,
}

impl WorkerCatalogRecord {
    pub(super) fn apply_patch(&mut self, patch: WorkerPatchRequest) {
        // TODO(rank-aware-kv-capacity): when the rank map is added, treat rank range, map,
        // scalar fallback, and provenance as one replace-only snapshot. A legacy scalar/range
        // patch must clear stale exact data rather than leave it winning lookup precedence.
        if patch.endpoint.is_some() {
            self.endpoint = patch.endpoint;
        }
        if patch.kv_events_endpoint.is_some() {
            self.kv_events_endpoint = patch.kv_events_endpoint;
        }
        if let Some(endpoints) = patch.kv_events_endpoints {
            self.kv_events_endpoints = endpoints;
        }
        if patch.replay_endpoint.is_some() {
            self.replay_endpoint = patch.replay_endpoint;
        }
        if patch.block_size.is_some() {
            self.block_size = patch.block_size;
        }
        if patch
            .data_parallel_start_rank
            .is_some_and(|start| start != self.dp_start())
            || patch
                .data_parallel_size
                .is_some_and(|size| size != self.dp_size())
        {
            self.router_hint_remote_fetch_capabilities.clear();
        }
        if patch.data_parallel_start_rank.is_some() {
            self.data_parallel_start_rank = patch.data_parallel_start_rank;
        }
        if patch.data_parallel_size.is_some() {
            self.data_parallel_size = patch.data_parallel_size;
        }
        if patch.max_num_batched_tokens.is_some() {
            self.max_num_batched_tokens = patch.max_num_batched_tokens;
        }
        if patch.total_kv_blocks.is_some() {
            self.total_kv_blocks = patch.total_kv_blocks;
        }
        if patch.max_num_seqs.is_some() {
            self.max_num_seqs = patch.max_num_seqs;
        }
        if patch.stable_routing_id.is_some() {
            self.stable_routing_id = patch.stable_routing_id;
        }
        if patch.lookahead_tokens.is_some() {
            self.lookahead_tokens = patch.lookahead_tokens;
        }
        if let Some(taints) = patch.taints {
            self.taints = taints;
        }
        if let Some(topology_domains) = patch.topology_domains {
            self.topology_domains = topology_domains;
        }
        if patch.kv_transfer_domain.is_some() {
            self.kv_transfer_domain = patch.kv_transfer_domain;
        }
        if patch.kv_transfer_enforcement.is_some() {
            self.kv_transfer_enforcement = patch.kv_transfer_enforcement;
        }
        if patch.kv_transfer_preferred_weight.is_some() {
            self.kv_transfer_preferred_weight = patch.kv_transfer_preferred_weight;
        }
        if patch.router_hint_worker_type.is_some()
            || patch.router_hint_native_ids_worker_type.is_some()
        {
            self.router_hint_worker_type = patch.router_hint_worker_type;
            self.router_hint_native_ids_worker_type = patch.router_hint_native_ids_worker_type;
        }
        if let Some(endpoints) = patch.router_hint_source_control_endpoints {
            self.router_hint_source_control_endpoints = endpoints;
        }
        if let Some(capabilities) = patch.router_hint_remote_fetch_capabilities {
            self.router_hint_remote_fetch_capabilities = capabilities;
        }
        if patch.kv_event_source_mode.is_some() {
            self.kv_event_source_mode = patch.kv_event_source_mode;
        }
        if patch.engine_owned_mm_identity.is_some() {
            self.engine_owned_mm_identity = patch.engine_owned_mm_identity;
        }
        if patch.mm_request_cache_scope.is_some() {
            self.mm_request_cache_scope = patch.mm_request_cache_scope;
        }
        if patch.idempotent_stores.is_some() {
            self.idempotent_stores = patch.idempotent_stores;
        }
    }
}

/// Request bodies carry `PromptRequest`'s fields at the top level. `#[serde(flatten)]`
/// would buffer the whole body through serde's `Content` first: every token id becomes a
/// boxed `Content` value, and self-describing-only inputs (pythonize) fall back to untyped
/// integer extraction. Each request type instead deserializes through a flat wire struct
/// with the prompt fields inlined.
macro_rules! inline_prompt_wire {
    ($wire:ident => $target:ident {
        $($(#[$meta:meta])* $field:ident: $ty:ty,)*
    }) => {
        #[derive(Deserialize)]
        struct $wire {
            $($(#[$meta])* $field: $ty,)*
            token_ids: Option<Vec<u32>>,
            mm_routing_info: Option<MmRoutingInfoRequest>,
            block_mm_infos: Option<Vec<Option<BlockExtraInfo>>>,
            block_hashes: Option<Vec<i64>>,
            sequence_hashes: Option<Vec<i64>>,
            isl_tokens: Option<usize>,
            lora_name: Option<String>,
            #[serde(default, rename = "cache_salt")]
            cache_namespace: Option<String>,
            #[serde(alias = "is_eagle")]
            lookahead_tokens: Option<u32>,
        }

        impl From<$wire> for $target {
            fn from(wire: $wire) -> Self {
                Self {
                    $($field: wire.$field,)*
                    prompt: PromptRequest {
                        token_ids: wire.token_ids,
                        mm_routing_info: wire.mm_routing_info,
                        block_mm_infos: wire.block_mm_infos,
                        block_hashes: wire.block_hashes,
                        sequence_hashes: wire.sequence_hashes,
                        isl_tokens: wire.isl_tokens,
                        lora_name: wire.lora_name,
                        cache_namespace: wire.cache_namespace,
                        lookahead_tokens: wire.lookahead_tokens,
                    },
                }
            }
        }
    };
}

/// A boolean or null, nothing else. A typed `bool` field would let pythonize coerce any
/// truthy object, so `"idempotent_stores": "false"` would read as true.
fn strict_bool<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<bool>, D::Error> {
    struct StrictBool;

    impl Visitor<'_> for StrictBool {
        type Value = Option<bool>;

        fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
            formatter.write_str("a boolean or null")
        }

        fn visit_bool<E: de::Error>(self, value: bool) -> Result<Self::Value, E> {
            Ok(Some(value))
        }

        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
    }

    deserializer.deserialize_any(StrictBool)
}

#[derive(Debug, Deserialize)]
#[serde(from = "SelectRequestWire")]
pub struct SelectRequest {
    pub model_name: String,
    pub routing_group: String,
    pub selection_id: Option<String>,
    /// Inlined at the top level of the body.
    pub prompt: PromptRequest,
    pub router_config_override: Option<RouterConfigOverride>,
    pub expected_output_tokens: Option<u32>,
    pub priority_jump: Option<f64>,
    pub strict_priority: Option<u32>,
    /// Legacy session identity. Ignored when `session_context` is present.
    pub session_id: Option<String>,
    pub session_context: Option<SelectionSessionContext>,
    pub affinity_target: Option<WorkerAffinityTarget>,
    pub pinned_worker: Option<WorkerWithDpRank>,
    pub allowed_worker_ids: Option<HashSet<WorkerId>>,
    pub routing_constraints: RoutingConstraints,
    /// Select from current scheduler state without queue admission.
    ///
    /// The response then carries the chosen worker's `worker_load` snapshot
    /// and `prefill_busy` evaluation. The request never waits in the router
    /// queue and is not subject to its admission checks, so an advisory
    /// selection can succeed where an admitted one would have been rejected.
    /// A `selection_id` still caches the booking inputs for a follow-up
    /// `create_reservation`. Ignored on `select_and_reserve`, which always
    /// books.
    pub advisory: bool,
}

inline_prompt_wire!(SelectRequestWire => SelectRequest {
    #[serde(default = "default_model_name")]
    model_name: String,
    #[serde(default = "default_routing_group")]
    routing_group: String,
    selection_id: Option<String>,
    router_config_override: Option<RouterConfigOverride>,
    expected_output_tokens: Option<u32>,
    priority_jump: Option<f64>,
    strict_priority: Option<u32>,
    session_id: Option<String>,
    session_context: Option<SelectionSessionContext>,
    affinity_target: Option<WorkerAffinityTarget>,
    pinned_worker: Option<WorkerWithDpRank>,
    allowed_worker_ids: Option<HashSet<WorkerId>>,
    #[serde(default)]
    routing_constraints: RoutingConstraints,
    #[serde(default)]
    advisory: bool,
});

impl SelectRequest {
    pub(super) fn take_session_context(&mut self) -> Option<SessionContext> {
        resolve_session_context(self.session_context.take(), self.session_id.take())
    }
}

#[derive(Debug, Deserialize)]
#[serde(from = "SelectAndReserveRequestWire")]
pub struct SelectAndReserveRequest {
    pub model_name: String,
    pub routing_group: String,
    pub selection_id: Option<String>,
    /// Inlined at the top level of the body.
    pub prompt: PromptRequest,
    pub router_config_override: Option<RouterConfigOverride>,
    pub expected_output_tokens: Option<u32>,
    pub priority_jump: Option<f64>,
    pub strict_priority: Option<u32>,
    /// Legacy session identity. Ignored when `session_context` is present.
    pub session_id: Option<String>,
    pub session_context: Option<SelectionSessionContext>,
    pub affinity_target: Option<WorkerAffinityTarget>,
    pub pinned_worker: Option<WorkerWithDpRank>,
    pub allowed_worker_ids: Option<HashSet<WorkerId>>,
    pub routing_constraints: RoutingConstraints,
}

inline_prompt_wire!(SelectAndReserveRequestWire => SelectAndReserveRequest {
    #[serde(default = "default_model_name")]
    model_name: String,
    #[serde(default = "default_routing_group")]
    routing_group: String,
    selection_id: Option<String>,
    router_config_override: Option<RouterConfigOverride>,
    expected_output_tokens: Option<u32>,
    priority_jump: Option<f64>,
    strict_priority: Option<u32>,
    session_id: Option<String>,
    session_context: Option<SelectionSessionContext>,
    affinity_target: Option<WorkerAffinityTarget>,
    pinned_worker: Option<WorkerWithDpRank>,
    allowed_worker_ids: Option<HashSet<WorkerId>>,
    #[serde(default)]
    routing_constraints: RoutingConstraints,
});

impl SelectAndReserveRequest {
    pub(super) fn take_session_context(&mut self) -> Option<SessionContext> {
        resolve_session_context(self.session_context.take(), self.session_id.take())
    }
}

/// Session metadata handed to worker selection.
///
/// `session_context` supersedes the flat `session_id`: when both are present
/// the structured form wins.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct SelectionSessionContext {
    pub session_id: String,
    #[serde(default)]
    pub parent_session_id: Option<String>,
    #[serde(default)]
    pub session_final: Option<bool>,
    #[serde(default)]
    pub input_trigger: Option<SelectionInputTrigger>,
    /// Opaque agent headers supplied by the caller's ingress.
    #[serde(default)]
    pub agent_headers: Option<Arc<BTreeMap<String, Vec<String>>>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectionInputTrigger {
    UserMessage,
    ToolResult,
    Other,
}

impl From<SelectionSessionContext> for SessionContext {
    fn from(context: SelectionSessionContext) -> Self {
        // Exhaustive so a new wire field must be mapped here.
        let SelectionSessionContext {
            session_id,
            parent_session_id,
            session_final,
            input_trigger,
            agent_headers,
        } = context;
        let session = SessionContext::new(
            session_id,
            parent_session_id,
            session_final,
            input_trigger.map(|trigger| match trigger {
                SelectionInputTrigger::UserMessage => WorkerSelectionInputTrigger::UserMessage,
                SelectionInputTrigger::ToolResult => WorkerSelectionInputTrigger::ToolResult,
                SelectionInputTrigger::Other => WorkerSelectionInputTrigger::Other,
            }),
        );
        if let Some(headers) = agent_headers {
            session.with_agent_headers(headers)
        } else {
            session
        }
    }
}

fn resolve_session_context(
    session_context: Option<SelectionSessionContext>,
    session_id: Option<String>,
) -> Option<SessionContext> {
    session_context
        .map(SessionContext::from)
        .or_else(|| session_id.map(|session_id| SessionContext::new(session_id, None, None, None)))
}

/// Booking request: replay the selection cached under `selection_id`, or book
/// self-contained with `worker_id`. The replay books exactly what `select` captured;
/// request fields other than the ids and model/routing-group are ignored.
#[derive(Debug, Deserialize)]
#[serde(from = "ReservationRequestWire")]
pub struct ReservationRequest {
    pub model_name: String,
    pub routing_group: String,
    /// The single booking id: the cache key to replay and the scheduler request
    /// id the booking lands under (the `selection_id` from the matching `select`).
    pub selection_id: String,
    /// Explicit, self-contained form: books under `selection_id` on this worker
    /// without a cached select. Omit to replay the cached `selection_id`.
    pub worker_id: Option<WorkerId>,
    pub dp_rank: Option<DpRank>,
    /// Inlined at the top level of the body.
    pub prompt: PromptRequest,
    pub router_config_override: Option<RouterConfigOverride>,
    pub expected_output_tokens: Option<u32>,
    pub effective_prefill_tokens: Option<usize>,
    pub track_prefill_tokens: Option<bool>,
}

inline_prompt_wire!(ReservationRequestWire => ReservationRequest {
    #[serde(default = "default_model_name")]
    model_name: String,
    #[serde(default = "default_routing_group")]
    routing_group: String,
    selection_id: String,
    worker_id: Option<WorkerId>,
    dp_rank: Option<DpRank>,
    router_config_override: Option<RouterConfigOverride>,
    expected_output_tokens: Option<u32>,
    effective_prefill_tokens: Option<usize>,
    track_prefill_tokens: Option<bool>,
});

#[derive(Debug, Deserialize)]
pub struct OutputBlockRequest {
    pub decay_fraction: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(from = "PotentialLoadsRequestWire")]
pub struct PotentialLoadsRequest {
    pub model_name: String,
    pub routing_group: String,
    /// Inlined at the top level of the body.
    pub prompt: PromptRequest,
    pub router_config_override: Option<RouterConfigOverride>,
}

inline_prompt_wire!(PotentialLoadsRequestWire => PotentialLoadsRequest {
    #[serde(default = "default_model_name")]
    model_name: String,
    #[serde(default = "default_routing_group")]
    routing_group: String,
    router_config_override: Option<RouterConfigOverride>,
});

#[derive(Debug, Deserialize)]
#[serde(from = "OverlapScoresRequestWire")]
pub struct OverlapScoresRequest {
    pub model_name: String,
    pub routing_group: String,
    /// Inlined at the top level of the body.
    pub prompt: PromptRequest,
    pub router_config_override: Option<RouterConfigOverride>,
}

inline_prompt_wire!(OverlapScoresRequestWire => OverlapScoresRequest {
    #[serde(default = "default_model_name")]
    model_name: String,
    #[serde(default = "default_routing_group")]
    routing_group: String,
    router_config_override: Option<RouterConfigOverride>,
});

#[derive(Debug, Serialize)]
pub struct SelectResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selection_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sequence_hashes: Option<Vec<i64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub isl_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub track_prefill_tokens: Option<bool>,
    pub model_name: String,
    pub routing_group: String,
    pub worker_id: WorkerId,
    pub dp_rank: DpRank,
    pub endpoint: String,
    pub block_size: u32,
    pub overlap: MooncakeOverlapSummary,
    pub effective_prefill_tokens: usize,
    /// Projected KV blocks on the chosen worker once this request decodes,
    /// including its own blocks: the scheduler's `potential_decode_blocks`.
    pub potential_decode_blocks: u64,
    /// `potential_decode_blocks` against the chosen worker's `total_kv_blocks`
    /// at `conditional_disagg_decode_busy_threshold`. Absent when either the
    /// threshold or the worker's capacity is unknown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_busy: Option<bool>,
    /// Chosen worker's load at selection time. Present only for advisory
    /// selections (`SelectRequest::advisory`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worker_load: Option<SelectionWorkerLoad>,
    /// The KV hint for a booking: the role's hint policies' actions in the
    /// router's envelope. Present only for bookings to a worker that
    /// advertises `router_hint`, when some policy returned an action.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_hint: Option<KvHint>,
}

/// Load snapshot of the chosen worker, as the scheduler projected it for this
/// request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SelectionWorkerLoad {
    pub active_prefill_tokens: usize,
    pub prefill_token_capacity: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_kv_blocks: Option<u64>,
    /// `active_prefill_tokens` against `prefill_token_capacity` at
    /// `conditional_disagg_prefill_busy_threshold`. Absent when the threshold
    /// is unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_busy: Option<bool>,
}

#[derive(Debug, Serialize)]
pub struct ReservationResponse {
    pub selection_id: String,
    pub model_name: String,
    pub routing_group: String,
    pub worker_id: WorkerId,
    pub dp_rank: DpRank,
    pub endpoint: String,
    /// The KV hint composed for a reservation that replays a selection; omitted when its hint
    /// policies added no action.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_hint: Option<KvHint>,
}

#[derive(Debug, Serialize)]
pub struct ReadyResponse {
    pub ready: bool,
    pub schedulable_workers: usize,
    pub workers: Vec<WorkerCatalogRecord>,
}

/// One model and routing group's load, as `SelectionCore::loads` returns it to in-process
/// callers. `GET /loads` serializes [`ModelLoadInspection`] instead: a field that endpoint
/// should report goes there.
#[derive(Debug, Serialize)]
pub struct ModelLoadResponse {
    pub model_name: String,
    pub routing_group: String,
    pub loads: Vec<PotentialLoad>,
    pub pending_count: usize,
    pub pending_isl_tokens: usize,
}

/// One model and routing group of the load inspection response (`GET /loads`): what
/// [`ModelLoadResponse`] reports, plus the two fields that show leftover load.
#[derive(Debug, Serialize)]
pub struct ModelLoadInspection {
    pub model_name: String,
    pub routing_group: String,
    pub loads: Vec<WorkerLoadInspection>,
    pub pending_count: usize,
    pub pending_isl_tokens: usize,
    /// Requests the absolute-age expiry guard removed since the selector started. Lease
    /// expiry is not counted, so this stays `0` on a host that owns request expiry.
    pub expired_requests: u64,
}

/// One worker row of [`ModelLoadInspection`].
#[derive(Debug, Serialize)]
pub struct WorkerLoadInspection {
    #[serde(flatten)]
    pub load: PotentialLoad,
    /// Seconds since the oldest request still counted on this worker was admitted. Absent
    /// when the worker has no active request. It is read after `load`, so a request that
    /// finishes in between leaves a row with `active_requests` above 0 and no age.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oldest_request_age_secs: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versioned_hint_role_survives_worker_registration_upgrade_and_rollback() {
        let request: WorkerRequest = serde_json::from_value(serde_json::json!({
            "worker_id": 42,
            "endpoint": "http://worker:8000",
            "router_hint_worker_type": "decode",
            "router_hint_source_control_endpoints": {"0": "tcp://worker:5600"}
        }))
        .unwrap();
        let mut record = WorkerCatalogRecord::new(request);
        let assert_source = |record: &WorkerCatalogRecord| {
            let config = record.scheduler_config().unwrap();
            let source = config.kv_hint_transfer_metadata_for_dp_rank(0).unwrap();
            assert_eq!(source.worker_type, "decode");
            assert_eq!(source.source_control_endpoint, Some("tcp://worker:5600"));
        };
        assert_source(&record);

        let apply = |record: &mut WorkerCatalogRecord, patch| {
            record.apply_patch(serde_json::from_value(patch).unwrap());
        };
        // An old selector reads only router_hint_worker_type. An empty role
        // explicitly withdraws the previously advertised transfer capability.
        apply(
            &mut record,
            serde_json::json!({
                "router_hint_worker_type": "",
                "router_hint_native_ids_worker_type": "decode"
            }),
        );
        assert_source(&record);
        let wire = serde_json::to_value(&record).unwrap();
        assert_eq!(wire["router_hint_worker_type"], "");
        assert_eq!(wire["router_hint_native_ids_worker_type"], "decode");

        apply(
            &mut record,
            serde_json::json!({"router_hint_worker_type": "decode"}),
        );
        assert_source(&record);
        let wire = serde_json::to_value(&record).unwrap();
        assert_eq!(wire["router_hint_worker_type"], "decode");
        assert!(wire.get("router_hint_native_ids_worker_type").is_none());
    }

    #[test]
    fn remote_fetch_protocols_are_rank_specific_and_reset_by_catalog_updates() {
        use dynamo_kv_indexer::{
            DiskHintSourceIdentity, ResolvedDiskHintSource, RouterHintSourceMetadata,
        };
        use dynamo_router_protocol::identity::{
            CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
            RoutingScopeId, StableDpSlotId,
        };
        use serde_json::{from_value, json};

        let owner = CacheOwnerId::new(
            PoolId::new(
                IndexerDomainId::new(
                    CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                    RoutingScopeId::new([2; 16], IdentitySource::Explicit),
                ),
                ClusterId::new(3),
            ),
            StableDpSlotId::new([4; 16], IdentitySource::Explicit),
        );
        let source_identity = DiskHintSourceIdentity {
            cache_owner_id: owner,
            publisher_id: 1,
            attachment_generation: 2,
            readiness_epoch: 3,
        };
        let metadata = |capabilities| {
            from_value::<RouterHintSourceMetadata>(json!({
                "source_control_endpoint": "tcp://owner:23280",
                "worker_type": "prefill",
                "remote_fetch_capabilities": capabilities,
            }))
            .unwrap()
        };
        let source = ResolvedDiskHintSource::new(
            source_identity,
            WorkerWithDpRank::new(11, 4),
            metadata(json!({"disk": ["storage.v1"]})),
        )
        .unwrap();
        assert!(
            ResolvedDiskHintSource::new(
                source_identity,
                source.worker,
                metadata(json!({"future_tier": ["storage.v1"]})),
            )
            .is_none()
        );

        let old_advertisement: WorkerRequest = from_value(json!({
            "worker_id": 12,
            "endpoint": "dyn://12",
            "data_parallel_start_rank": 4,
            "data_parallel_size": 3,
            "router_hint_worker_type": "prefill",
        }))
        .unwrap();
        let mut catalog = WorkerCatalogRecord::new(old_advertisement);
        let old = catalog.scheduler_config().unwrap();
        assert!(
            !old.kv_transfer_keys()
                .supports_disk_protocol_from(4, &source)
        );
        assert!(old.kv_transfer_keys().target().is_some());

        catalog.apply_patch(
            from_value(json!({
                "router_hint_remote_fetch_capabilities": {
                    "4": {"disk": ["storage.v1"]},
                    "5": {"disk": ["storage.V1"]},
                    "6": {"future_tier": ["storage.v1"]},
                    "7": {"disk": ["storage.v1"]}
                }
            }))
            .unwrap(),
        );
        let upgraded = catalog.scheduler_config().unwrap();
        let keys = upgraded.kv_transfer_keys();
        assert!(keys.supports_disk_protocol_from(4, &source));
        assert!(!keys.supports_disk_protocol_from(5, &source));
        assert!(!keys.supports_disk_protocol_from(6, &source));
        assert!(!keys.supports_disk_protocol_from(7, &source));
        assert_ne!(old, upgraded);

        catalog.apply_patch(
            from_value(json!({
                "router_hint_remote_fetch_capabilities": {}
            }))
            .unwrap(),
        );
        let downgraded = catalog.scheduler_config().unwrap();
        assert_eq!(old, downgraded);
        assert!(
            !downgraded
                .kv_transfer_keys()
                .supports_disk_protocol_from(4, &source)
        );
        assert!(keys.supports_disk_protocol_from(4, &source));
    }

    #[test]
    fn select_request_deserializes_structured_session_context() {
        let mut request: SelectRequest = serde_json::from_value(serde_json::json!({
            "token_ids": [1, 2, 3, 4],
            "session_id": "legacy",
            "session_context": {
                "session_id": "child",
                "parent_session_id": "root",
                "session_final": false,
                "input_trigger": "user_message"
            }
        }))
        .expect("valid select request");

        let context = request
            .take_session_context()
            .expect("structured context wins over legacy session_id");
        assert_eq!(context.session_id(), "child");
        assert_eq!(context.parent_session_id(), Some("root"));
        assert_eq!(context.session_final(), Some(false));
        assert_eq!(
            context.input_trigger(),
            Some(WorkerSelectionInputTrigger::UserMessage)
        );
        assert!(context.agent_headers().is_empty());
    }

    #[test]
    fn selection_requests_preserve_agent_headers() {
        let payload = serde_json::json!({
            "token_ids": [1, 2, 3, 4],
            "session_context": {
                "session_id": "child",
                "agent_headers": {
                    "x-claude-code-request-class": ["subagent", "future-class"],
                    "x-codex-future": ["{invalid json", ""]
                }
            }
        });
        let mut select: SelectRequest =
            serde_json::from_value(payload.clone()).expect("valid select request");
        let mut reserve: SelectAndReserveRequest =
            serde_json::from_value(payload).expect("valid reserve request");
        for context in [
            select.take_session_context(),
            reserve.take_session_context(),
        ] {
            let context = context.expect("structured session context");
            assert_eq!(
                context.agent_headers()["x-claude-code-request-class"],
                ["subagent", "future-class"]
            );
            assert_eq!(
                context.agent_headers()["x-codex-future"],
                ["{invalid json", ""]
            );
        }
    }

    #[test]
    fn select_request_falls_back_to_legacy_session_id() {
        let mut request: SelectRequest = serde_json::from_value(serde_json::json!({
            "token_ids": [1, 2, 3, 4],
            "session_id": "legacy"
        }))
        .expect("valid select request");
        let context = request.take_session_context().expect("legacy context");
        assert_eq!(context.session_id(), "legacy");
        assert_eq!(context.parent_session_id(), None);
        assert!(context.agent_headers().is_empty());

        let mut request: SelectAndReserveRequest =
            serde_json::from_value(serde_json::json!({ "token_ids": [1, 2, 3, 4] }))
                .expect("valid reserve request");
        assert!(request.take_session_context().is_none());
    }
}
