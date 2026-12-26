// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::Deserialize;
use serde::Serialize;
use serde::de::IgnoredAny;

use dynamo_kv_hashing::multimodal::BlockExtraInfo;

use super::filter::{KvCacheEventMetadata, KvCacheSpecKind};
use crate::residency::StorageTier;

#[derive(Debug, Serialize)]
pub struct KvEventBatch {
    pub ts: f64,
    pub events: Vec<RawKvEvent>,
    #[serde(alias = "dp_rank")]
    pub data_parallel_rank: Option<i32>,
}

impl<'de> Deserialize<'de> for KvEventBatch {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        // Deserialize from array format: [timestamp, [events], data_parallel_rank]
        let arr: (f64, Vec<RawKvEvent>, Option<i32>) = Deserialize::deserialize(deserializer)?;
        Ok(KvEventBatch {
            ts: arr.0,
            events: arr.1,
            data_parallel_rank: arr.2,
        })
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, Copy)]
#[serde(untagged)]
pub enum BlockHashValue {
    Signed(i64),
    Unsigned(u64),
}

impl BlockHashValue {
    pub fn into_u64(self) -> u64 {
        match self {
            BlockHashValue::Signed(v) => v.cast_unsigned(),
            BlockHashValue::Unsigned(v) => v,
        }
    }
}

/// Event token ids are decoded as `u64`: SGLang's wide multimodal pad values
/// (sgl-project/sglang#43043) do not fit in `u32`, and failing to decode them
/// would drop the whole batch. They are narrowed to `u32` right after decoding.
#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(untagged)]
pub enum KvTokenIds {
    Single(Vec<u64>),
    Bigram(Vec<(u64, u64)>),
}

/// Stand-in for a decoded token id that does not fit in `u32`, and the mark on a
/// block with a raw binary key. No vocabulary reaches it, and it is above
/// `MM_PAD_SHIFT_VALUE`, so it always classifies as an unmapped multimodal value
/// and fails closed.
pub const WIDE_TOKEN_SENTINEL: u32 = u32::MAX;

/// One `[start, length, label]` entry of SGLang's `mm_routing_spans`: a run of
/// multimodal positions inside one block, labeled with the caller's routing
/// label (16 hex digits of Dynamo's per-item hash).
pub(super) type MmRoutingSpanWire = (u32, u32, String);

/// Per-event storage locality emitted by vLLM alongside `medium`. Absent on
/// legacy events; vLLM never infers it. `Unknown` captures any future value so
/// deserialization stays forward-compatible and unrecognized values fail closed
/// downstream.
#[derive(Debug, Serialize, Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "UPPERCASE")]
pub enum Locality {
    Local,
    Remote,
    #[serde(other)]
    Unknown,
}

/// Ownership domain of one vLLM-enriched placement event.
///
/// Missing on the wire is deliberately interpreted as `Framework`; an
/// explicit unrecognized value remains distinguishable at the state-agent
/// boundary so CacheOwner routing can fail closed without failing the batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvEventOwnership {
    Framework,
    Kvcr,
}

impl KvEventOwnership {
    pub fn from_wire(value: Option<&str>) -> Result<Self, &str> {
        match value {
            None => Ok(Self::Framework),
            Some("kvcr") => Ok(Self::Kvcr),
            Some(unknown) => Err(unknown),
        }
    }
}

#[derive(Debug, Serialize, Clone)]
#[serde(tag = "type")] // msgspec encodes variant tag as a string when `tag=True`
pub enum RawKvEvent {
    BlockStored {
        /// Block hashes may be emitted as either signed or unsigned 64-bit values.
        /// We normalize them to `u64` while deserializing to support both producers.
        block_hashes: Vec<BlockHashValue>,
        parent_block_hash: Option<BlockHashValue>,
        token_ids: Vec<u32>,
        block_size: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        medium: Option<String>,
        /// LoRA adapter name for adapter-aware block hashing
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lora_name: Option<String>,
        /// Cache namespace for salted block hashing. The wire field remains `cache_salt`
        /// to match backend event schemas.
        #[serde(
            default,
            rename = "cache_salt",
            skip_serializing_if = "Option::is_none"
        )]
        cache_namespace: Option<String>,
        /// Supplied request namespace on SGLang events. Some(None) explicitly
        /// selects unsalted routing; None retains legacy namespace inference.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        request_cache_salt: Option<Option<String>>,
        /// Multimodal extra info for each block (length should match block_hashes)
        #[serde(default, skip_serializing_if = "Option::is_none")]
        block_mm_infos: Option<Vec<Option<BlockExtraInfo>>>,
        /// Tokens after each block covered by its hash (`1` is the Eagle window).
        #[serde(skip_serializing_if = "Option::is_none")]
        lookahead_tokens: Option<u32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        group_idx: Option<u32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        kv_cache_spec_kind: Option<KvCacheSpecKind>,
        #[serde(skip_serializing_if = "Option::is_none")]
        kv_cache_spec_sliding_window: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        locality: Option<Locality>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ownership: Option<String>,
        /// Session that triggered this store or reuse report.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
        /// Per block, aligned with `block_hashes`: whether its `extra_keys` hold a key a
        /// request cannot reproduce, which folds its hash. Derived while decoding, never
        /// on the wire.
        #[serde(skip)]
        extra_key_folds: Option<Vec<bool>>,
    },
    BlockRemoved {
        block_hashes: Vec<BlockHashValue>,
        #[serde(skip_serializing_if = "Option::is_none")]
        medium: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        group_idx: Option<u32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        kv_cache_spec_kind: Option<KvCacheSpecKind>,
        #[serde(skip_serializing_if = "Option::is_none")]
        kv_cache_spec_sliding_window: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        locality: Option<Locality>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ownership: Option<String>,
    },
    AllBlocksCleared {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ownership: Option<String>,
        /// The one medium the clear resets. Map form only; absent, every tier is reset.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        medium: Option<String>,
        /// Map form only. Narrows a clear that names a medium.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        locality: Option<Locality>,
    },
    Ignored,
}

impl RawKvEvent {
    pub fn event_type_label(&self) -> &'static str {
        match self {
            Self::BlockStored { .. } => "stored",
            Self::BlockRemoved { .. } => "removed",
            Self::AllBlocksCleared { .. } => "cleared",
            Self::Ignored => "ignored",
        }
    }

    pub fn is_ignored(&self) -> bool {
        matches!(self, Self::Ignored)
    }

    /// Wire `medium` string for store/remove events, if present. Lets the
    /// normalizer gate on the storage tier without re-matching every variant.
    pub fn medium(&self) -> Option<&str> {
        match self {
            Self::BlockStored { medium, .. } | Self::BlockRemoved { medium, .. } => {
                medium.as_deref()
            }
            Self::AllBlocksCleared { .. } | Self::Ignored => None,
        }
    }

    /// The tier a clear is scoped to. A clear with no medium, or with one this consumer does
    /// not index, resets every tier as it did before clears carried a medium.
    pub fn clear_tier(&self) -> Option<StorageTier> {
        match self {
            Self::AllBlocksCleared { medium, .. } => {
                medium.as_deref().and_then(StorageTier::from_kv_medium)
            }
            _ => None,
        }
    }

    /// Per-event locality, if present. Absent or `Local` is worker-local;
    /// `Remote` or an unrecognized value is treated as non-local. A clear with
    /// no medium resets every block, so its locality is not read.
    pub fn locality(&self) -> Option<Locality> {
        match self {
            Self::BlockStored { locality, .. } | Self::BlockRemoved { locality, .. } => *locality,
            Self::AllBlocksCleared {
                medium: Some(_),
                locality,
                ..
            } => *locality,
            Self::AllBlocksCleared { .. } | Self::Ignored => None,
        }
    }

    pub fn ownership(&self) -> Result<KvEventOwnership, &str> {
        KvEventOwnership::from_wire(self.ownership_wire())
    }

    pub fn ownership_wire(&self) -> Option<&str> {
        match self {
            Self::BlockStored { ownership, .. }
            | Self::BlockRemoved { ownership, .. }
            | Self::AllBlocksCleared { ownership, .. } => ownership.as_deref(),
            Self::Ignored => None,
        }
    }

    pub fn block_size(&self) -> Option<usize> {
        match self {
            Self::BlockStored { block_size, .. } => Some(*block_size),
            Self::BlockRemoved { .. } | Self::AllBlocksCleared { .. } | Self::Ignored => None,
        }
    }

    pub(crate) fn metadata(&self) -> KvCacheEventMetadata {
        match self {
            Self::BlockStored {
                group_idx,
                kv_cache_spec_kind,
                kv_cache_spec_sliding_window,
                ..
            }
            | Self::BlockRemoved {
                group_idx,
                kv_cache_spec_kind,
                kv_cache_spec_sliding_window,
                ..
            } => KvCacheEventMetadata {
                group_idx: *group_idx,
                kv_cache_spec_kind: *kv_cache_spec_kind,
                kv_cache_spec_sliding_window: *kv_cache_spec_sliding_window,
            },
            Self::AllBlocksCleared { .. } | Self::Ignored => KvCacheEventMetadata::default(),
        }
    }
}

#[derive(Debug, Deserialize, Clone)]
#[serde(untagged)]
pub enum ExtraKeyItem {
    /// Only a msgpack `str`. serde would also read a `bin` that happens to be
    /// valid UTF-8 as a `String`, and that raw key must reach `Bytes`.
    Hash(#[serde(deserialize_with = "deserialize_text")] String),
    HashWithSignedOffset((String, i64)),
    HashWithUnsignedOffset((String, u64)),
    /// Raw keys, such as vLLM's prompt-embeds SHA-256 digest, arrive as msgpack `bin`.
    Bytes(#[serde(deserialize_with = "serde_bytes::deserialize")] Vec<u8>),
    Signed(i64),
    Unsigned(u64),
    Float(f64),
    Bool(bool),
    /// Any shape no other variant decodes: `nil`, a map, another list, or a
    /// msgpack extension. It decodes so one such key does not drop the batch, and
    /// its block folds.
    Opaque(IgnoredAny),
}

fn deserialize_text<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct TextVisitor;

    impl serde::de::Visitor<'_> for TextVisitor {
        type Value = String;

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("a string")
        }

        fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<String, E> {
            Ok(value.to_owned())
        }

        fn visit_string<E: serde::de::Error>(self, value: String) -> Result<String, E> {
            Ok(value)
        }
    }

    deserializer.deserialize_string(TextVisitor)
}
