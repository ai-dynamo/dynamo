// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::marker::PhantomData;

use serde::Deserialize;
use serde::Serialize;
use serde::de::{self, DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};

use dynamo_kv_hashing::compute_hash_v2;
use dynamo_kv_hashing::multimodal::BlockExtraInfo;

use super::filter::{KvCacheEventMetadata, KvCacheSpecKind};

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
        /// Per-block digests of the `extra_keys` a request cannot reproduce, aligned with
        /// `block_hashes`; 0 means nothing to fold. Derived while decoding, never on the wire.
        #[serde(skip)]
        extra_key_folds: Option<Vec<u64>>,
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

    /// Per-event locality, if present. Absent or `Local` is worker-local;
    /// `Remote` or an unrecognized value is treated as non-local.
    pub fn locality(&self) -> Option<Locality> {
        match self {
            Self::BlockStored { locality, .. } | Self::BlockRemoved { locality, .. } => *locality,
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
            | Self::AllBlocksCleared { ownership } => ownership.as_deref(),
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
    /// vLLM's tagged form of a key. Events publish the untagged forms above until
    /// consumers decode these.
    Tagged(TaggedExtraKey),
    /// Any other shape, such as `nil`, a map or a tagged tuple vLLM adds later. It
    /// decodes so that one such key does not drop the whole batch, and the block
    /// that carries it is folded.
    Opaque(OpaqueExtraKey),
}

/// The keys vLLM hashes into a block (`generate_block_hash_extra_keys`), as tagged
/// tuples. Each is checked for its exact arity and types; anything else is
/// [`ExtraKeyItem::Opaque`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaggedExtraKey {
    /// `("cache_salt", salt)`
    CacheSalt(String),
    /// `("mm", identifier, offset)`, with the offset relative to the block start.
    Mm(String, i64),
    /// `("lora", name, path)`
    Lora { name: String, path: String },
    /// `("prompt_embeds", digest)`
    PromptEmbeds(Vec<u8>),
}

impl<'de> Deserialize<'de> for TaggedExtraKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct TaggedVisitor;

        impl<'de> Visitor<'de> for TaggedVisitor {
            type Value = TaggedExtraKey;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a tagged vLLM extra key")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let tag = next_field(&mut seq, 0, Text)?;
                let (key, arity) = match tag.as_str() {
                    "cache_salt" => (TaggedExtraKey::CacheSalt(next_field(&mut seq, 1, Text)?), 2),
                    "mm" => (
                        TaggedExtraKey::Mm(
                            next_field(&mut seq, 1, Text)?,
                            next_field(&mut seq, 2, PhantomData)?,
                        ),
                        3,
                    ),
                    "lora" => (
                        TaggedExtraKey::Lora {
                            name: next_field(&mut seq, 1, Text)?,
                            path: next_field(&mut seq, 2, Text)?,
                        },
                        3,
                    ),
                    "prompt_embeds" => {
                        let digest: serde_bytes::ByteBuf = next_field(&mut seq, 1, PhantomData)?;
                        (TaggedExtraKey::PromptEmbeds(digest.into_vec()), 2)
                    }
                    other => {
                        return Err(de::Error::unknown_variant(
                            other,
                            &["cache_salt", "mm", "lora", "prompt_embeds"],
                        ));
                    }
                };
                if seq.next_element::<IgnoredAny>()?.is_some() {
                    return Err(de::Error::invalid_length(arity + 1, &self));
                }
                Ok(key)
            }
        }

        deserializer.deserialize_seq(TaggedVisitor)
    }
}

fn next_field<'de, A, S>(seq: &mut A, index: usize, seed: S) -> Result<S::Value, A::Error>
where
    A: SeqAccess<'de>,
    S: DeserializeSeed<'de>,
{
    seq.next_element_seed(seed)?
        .ok_or_else(|| de::Error::invalid_length(index, &"a tagged vLLM extra key"))
}

/// A string field that must be a msgpack `str`, like [`ExtraKeyItem::Hash`].
struct Text;

impl<'de> DeserializeSeed<'de> for Text {
    type Value = String;

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<String, D::Error> {
        deserialize_text(deserializer)
    }
}

/// An extra key of a shape no other variant decodes, kept as a digest of its
/// type-tagged encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpaqueExtraKey {
    pub(super) digest: u64,
    /// The first element of a sequence when it is a string, as in vLLM's tagged keys;
    /// otherwise the kind of value. Logged with the count of these keys.
    pub(super) tag: String,
}

/// Longest tag kept for logging; longer tags are cut at a character boundary.
const MAX_OPAQUE_TAG_LEN: usize = 64;

impl<'de> Deserialize<'de> for OpaqueExtraKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let mut encoded = Vec::new();
        let first_text = deserializer.deserialize_any(OpaqueEncoder {
            out: &mut encoded,
            top_level: true,
            want_text: false,
        })?;
        let mut tag = first_text.unwrap_or_else(|| {
            match encoded.first().copied() {
                Some(OPAQUE_SEQ) => "seq",
                Some(OPAQUE_MAP) => "map",
                Some(OPAQUE_NIL) => "nil",
                _ => "other",
            }
            .to_owned()
        });
        tag.truncate(tag.floor_char_boundary(MAX_OPAQUE_TAG_LEN));
        Ok(Self {
            digest: compute_hash_v2(&encoded, OPAQUE_KEY_SEED),
            tag,
        })
    }
}

const OPAQUE_KEY_SEED: u64 = u64::from_le_bytes(*b"dyn-opqk");

// Type tags of the opaque-key encoding. Changing them changes folded block hashes.
const OPAQUE_NIL: u8 = 0;
const OPAQUE_BOOL: u8 = 1;
const OPAQUE_NEGATIVE: u8 = 2;
const OPAQUE_UNSIGNED: u8 = 3;
const OPAQUE_FLOAT: u8 = 4;
const OPAQUE_STR: u8 = 5;
const OPAQUE_BYTES: u8 = 6;
const OPAQUE_SEQ: u8 = 7;
const OPAQUE_MAP: u8 = 8;

/// Writes a value as type-tagged, length-prefixed bytes. Integers are encoded by
/// value, so a producer's choice of msgpack integer width does not matter.
struct OpaqueEncoder<'a> {
    out: &'a mut Vec<u8>,
    /// A top-level sequence returns its first element's text as the key's tag.
    top_level: bool,
    /// Return this value's text if it is a string.
    want_text: bool,
}

impl OpaqueEncoder<'_> {
    fn write_len_prefixed(&mut self, tag: u8, bytes: &[u8]) {
        self.out.push(tag);
        self.out
            .extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        self.out.extend_from_slice(bytes);
    }

    fn nested(&mut self, want_text: bool) -> OpaqueEncoder<'_> {
        OpaqueEncoder {
            out: self.out,
            top_level: false,
            want_text,
        }
    }

    /// Write `tag` and a count placeholder; returns where to patch the count.
    fn begin_container(&mut self, tag: u8) -> usize {
        self.out.push(tag);
        let at = self.out.len();
        self.out.extend_from_slice(&0u64.to_le_bytes());
        at
    }

    fn end_container(&mut self, at: usize, count: u64) {
        self.out[at..at + 8].copy_from_slice(&count.to_le_bytes());
    }
}

impl<'de> DeserializeSeed<'de> for OpaqueEncoder<'_> {
    type Value = Option<String>;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for OpaqueEncoder<'_> {
    type Value = Option<String>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("any msgpack value")
    }

    fn visit_bool<E: de::Error>(self, value: bool) -> Result<Self::Value, E> {
        self.out.extend_from_slice(&[OPAQUE_BOOL, u8::from(value)]);
        Ok(None)
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Self::Value, E> {
        if value >= 0 {
            return self.visit_u64(value.cast_unsigned());
        }
        self.out.push(OPAQUE_NEGATIVE);
        self.out.extend_from_slice(&value.to_le_bytes());
        Ok(None)
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Self::Value, E> {
        self.out.push(OPAQUE_UNSIGNED);
        self.out.extend_from_slice(&value.to_le_bytes());
        Ok(None)
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Self::Value, E> {
        self.out.push(OPAQUE_FLOAT);
        self.out.extend_from_slice(&value.to_bits().to_le_bytes());
        Ok(None)
    }

    fn visit_str<E: de::Error>(mut self, value: &str) -> Result<Self::Value, E> {
        self.write_len_prefixed(OPAQUE_STR, value.as_bytes());
        Ok(self.want_text.then(|| value.to_owned()))
    }

    fn visit_bytes<E: de::Error>(mut self, value: &[u8]) -> Result<Self::Value, E> {
        self.write_len_prefixed(OPAQUE_BYTES, value);
        Ok(None)
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        self.out.push(OPAQUE_NIL);
        Ok(None)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        self.visit_none()
    }

    fn visit_some<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }

    fn visit_newtype_struct<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }

    fn visit_seq<A: SeqAccess<'de>>(mut self, mut seq: A) -> Result<Self::Value, A::Error> {
        let at = self.begin_container(OPAQUE_SEQ);
        let mut count = 0u64;
        let mut first_text = None;
        while let Some(text) = seq.next_element_seed(self.nested(self.top_level && count == 0))? {
            if count == 0 {
                first_text = text;
            }
            count += 1;
        }
        self.end_container(at, count);
        Ok(first_text)
    }

    fn visit_map<A: MapAccess<'de>>(mut self, mut map: A) -> Result<Self::Value, A::Error> {
        let at = self.begin_container(OPAQUE_MAP);
        let mut count = 0u64;
        while map.next_key_seed(self.nested(false))?.is_some() {
            map.next_value_seed(self.nested(false))?;
            count += 1;
        }
        self.end_container(at, count);
        Ok(None)
    }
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
