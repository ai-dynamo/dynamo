// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Mooncake Store layout a vLLM worker publishes for the router's shared KV cache.

use serde::{Deserialize, Serialize};

/// Runtime-data key under which a vLLM worker running `MooncakeStoreConnector`
/// publishes its [`VllmMooncakeStoreConfig`].
pub const VLLM_MOONCAKE_STORE_RUNTIME_KEY: &str = "vllm_mooncake_store";

/// Upper bound on expanded per-shard vLLM `PoolKey` prefixes per block, and on
/// the Store objects of one logical page.
pub const MAX_VLLM_LOOKUP_PREFIXES: usize = 16_384;

/// Prefix-caching hash algorithm used by a vLLM engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VllmHashAlgo {
    /// vLLM default: `pickle.dumps(obj, protocol=5)` hashed with SHA-256.
    #[default]
    Sha256,
    /// `cbor2.dumps(obj, canonical=True)` hashed with SHA-256.
    Sha256Cbor,
}

impl VllmHashAlgo {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "sha256" => Some(Self::Sha256),
            "sha256_cbor" => Some(Self::Sha256Cbor),
            _ => None,
        }
    }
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
        if VllmHashAlgo::parse(&self.hash_algo).is_none() {
            return Err(format!(
                "unsupported hash_algo {:?}, expected 'sha256' or 'sha256_cbor'",
                self.hash_algo
            ));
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
    pub fn logical_page_objects(&self) -> Option<usize> {
        usize::try_from(self.store_shard_count?)
            .ok()?
            .checked_mul(usize::try_from(self.pp_size).ok()?)?
            .checked_mul(self.group_ids.len().max(1))
    }

    /// Whether `key_prefixes` replaces the derived rank prefixes.
    pub fn has_explicit_prefixes(&self) -> bool {
        self.key_prefixes
            .as_ref()
            .is_some_and(|prefixes| !prefixes.is_empty())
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
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> VllmMooncakeStoreConfig {
        serde_json::from_str(r#"{"model_name":"Qwen3-0.6B","block_size":4}"#).unwrap()
    }

    #[test]
    fn test_omitted_fields_take_vllm_defaults_and_round_trip() {
        let config = config();
        assert_eq!(config.hash_algo, "sha256");
        assert_eq!(
            (
                config.tp_size,
                config.pp_size,
                config.pcp_size,
                config.dcp_size
            ),
            (1, 1, 1, 1)
        );
        assert_eq!(config.group_ids, vec![0]);
        assert!(config.enable_lookup);
        assert_eq!(config.key_layout, None);
        assert_eq!(config.store_shard_count, None);

        let encoded = serde_json::to_value(&config).unwrap();
        assert_eq!(
            serde_json::from_value::<VllmMooncakeStoreConfig>(encoded).unwrap(),
            config
        );
    }

    #[test]
    fn test_validate_bounds_prefix_expansion_and_overflow() {
        assert!(config().validate().is_ok());
        let unknown_algo = VllmMooncakeStoreConfig {
            hash_algo: "xxhash".to_string(),
            ..config()
        };
        assert!(unknown_algo.validate().is_err());

        let at_limit = VllmMooncakeStoreConfig {
            tp_size: 128,
            pp_size: 128,
            ..config()
        };
        assert!(at_limit.validate().is_ok());

        let over_limit = VllmMooncakeStoreConfig {
            tp_size: 256,
            pp_size: 128,
            ..config()
        };
        assert!(over_limit.validate().is_err());

        let overflow = VllmMooncakeStoreConfig {
            tp_size: u32::MAX,
            pp_size: u32::MAX,
            pcp_size: u32::MAX,
            ..config()
        };
        assert!(overflow.validate().is_err());

        let too_many_explicit = VllmMooncakeStoreConfig {
            key_prefixes: Some(
                (0..=MAX_VLLM_LOOKUP_PREFIXES)
                    .map(|idx| format!("prefix-{idx}"))
                    .collect(),
            ),
            ..config()
        };
        assert!(too_many_explicit.validate().is_err());

        let logical_page = |store_shard_count, pp_size| VllmMooncakeStoreConfig {
            key_layout: Some("logical_page".to_string()),
            store_shard_count,
            pp_size,
            ..config()
        };
        assert!(logical_page(Some(128), 128).validate().is_ok());
        assert!(logical_page(None, 1).validate().is_err());
        assert!(logical_page(Some(0), 1).validate().is_err());
        assert!(logical_page(Some(256), 128).validate().is_err());
        assert!(logical_page(Some(u32::MAX), u32::MAX).validate().is_err());
    }
}
