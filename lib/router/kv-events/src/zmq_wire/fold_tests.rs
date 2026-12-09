// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Folding the extra keys a request cannot reproduce into stored-block hashes,
//! from the wire, in vLLM's named-map form and the positional form.

use rmp_serde::{from_slice, to_vec, to_vec_named};
use serde::{Deserialize, Serialize};
use serde_bytes::ByteBuf;
use serde_json::{Value, json};

use crate::event::KvCacheEventData;
use crate::residency::StorageTier;
use dynamo_kv_hashing::multimodal::{
    MM_PAD_SHIFT_VALUE, mark_mm_hash_for_extra_key, parse_mm_hash_from_extra_key,
};
use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};
use dynamo_router_protocol::worker::WorkerWithDpRank;

use super::mm_exclusion::EngineMmState;
use super::*;

const BLOCK: usize = 4;
/// A multimodal identifier as vLLM computes it, without Dynamo's routing marker.
const NATIVE_MM_ID: &str = "0123456789abcdef00112233445566778899aabbccddeefffedcba9876543210";

#[derive(Clone, Copy, Debug)]
enum Form {
    /// vLLM 0.34's msgspec tagged map.
    Map,
    /// The positional form of older vLLM and SGLang.
    Tuple,
}

const FORMS: [Form; 2] = [Form::Map, Form::Tuple];

fn worker() -> WorkerWithDpRank {
    WorkerWithDpRank::new(7, 0)
}

/// One extra key as a producer encodes it.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
enum Key {
    Value(Value),
    Bin(ByteBuf),
    /// A tagged key with a `bin` payload, such as `("prompt_embeds", digest)`.
    TaggedBin(&'static str, ByteBuf),
}

type BlockKeys = Option<Vec<Key>>;

fn block(keys: impl IntoIterator<Item = Value>) -> BlockKeys {
    Some(keys.into_iter().map(Key::Value).collect())
}

fn salt_tag(namespace: &str) -> Value {
    json!(format!("{DYNAMO_CACHE_SALT_PREFIX}{namespace}"))
}

/// vLLM publishes a prompt-embeds key as a raw SHA-256 digest.
fn prompt_embeds_digest() -> ByteBuf {
    ByteBuf::from(vec![0xff; 32])
}

fn marker() -> String {
    mark_mm_hash_for_extra_key(0x0123_4567_89ab_cdef)
}

/// A `BlockStored` event as vLLM 0.34 publishes it.
#[derive(Clone, Debug)]
struct Store {
    hashes: Vec<u64>,
    parent: Option<u64>,
    tokens: Vec<u32>,
    lora_name: Option<&'static str>,
    /// Top-level salt, as SGLang sends it.
    cache_salt: Option<&'static str>,
    extra_keys: Option<Vec<BlockKeys>>,
    lookahead: Option<Vec<Vec<u32>>>,
}

impl Store {
    /// Three full blocks with engine hashes 100 to 102.
    fn root() -> Self {
        Self::with_blocks(100, None, 3)
    }

    /// `count` full blocks chained under the last block of `parent`.
    fn child_of(parent: &Store, count: usize) -> Self {
        let last = *parent.hashes.last().unwrap();
        Self::with_blocks(last + 1, Some(last), count)
    }

    fn with_blocks(first_hash: u64, parent: Option<u64>, count: usize) -> Self {
        let hashes: Vec<u64> = (first_hash..first_hash + count as u64).collect();
        let tokens = hashes
            .iter()
            .flat_map(|&hash| (0..BLOCK as u32).map(move |offset| hash as u32 * 10 + offset))
            .collect();
        Self {
            hashes,
            parent,
            tokens,
            lora_name: None,
            cache_salt: None,
            extra_keys: None,
            lookahead: None,
        }
    }

    fn lora(mut self, name: &'static str) -> Self {
        self.lora_name = Some(name);
        self
    }

    fn salt(mut self, salt: &'static str) -> Self {
        self.cache_salt = Some(salt);
        self
    }

    fn keys(mut self, keys: Vec<BlockKeys>) -> Self {
        self.extra_keys = Some(keys);
        self
    }

    /// One lookahead token per block, as vLLM sends for EAGLE or MTP workers.
    fn lookahead(mut self) -> Self {
        self.lookahead = Some(
            self.hashes
                .iter()
                .map(|&hash| vec![hash as u32 * 10 + 9])
                .collect(),
        );
        self
    }

    /// The positional form has no slot for lookahead tokens, nor for both a LoRA
    /// name and a salt.
    fn map_only(&self) -> bool {
        self.lookahead.is_some() || (self.lora_name.is_some() && self.cache_salt.is_some())
    }

    fn encode(&self, form: Form) -> Vec<u8> {
        let lora_id = self.lora_name.map(|_| 1_u64);
        match form {
            Form::Map => {
                #[derive(Serialize)]
                struct MapStore<'a> {
                    #[serde(rename = "type")]
                    event_type: &'static str,
                    block_hashes: &'a [u64],
                    parent_block_hash: Option<u64>,
                    token_ids: &'a [u32],
                    block_size: usize,
                    lora_id: Option<u64>,
                    medium: Option<&'static str>,
                    lora_name: Option<&'static str>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    cache_salt: Option<&'static str>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    extra_keys: Option<&'a [BlockKeys]>,
                    group_idx: u32,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    lookahead_token_ids: Option<&'a [Vec<u32>]>,
                }
                to_vec_named(&MapStore {
                    event_type: "BlockStored",
                    block_hashes: &self.hashes,
                    parent_block_hash: self.parent,
                    token_ids: &self.tokens,
                    block_size: BLOCK,
                    lora_id,
                    medium: Some("GPU"),
                    lora_name: self.lora_name,
                    cache_salt: self.cache_salt,
                    extra_keys: self.extra_keys.as_deref(),
                    group_idx: 0,
                    lookahead_token_ids: self.lookahead.as_deref(),
                })
                .unwrap()
            }
            Form::Tuple => {
                assert!(!self.map_only(), "not expressible positionally: {self:?}");
                let namespace = match (self.lora_name, self.cache_salt) {
                    (Some(name), None) => Some(json!(name)),
                    (None, Some(salt)) => Some(json!({ "cache_salt": salt })),
                    _ => None,
                };
                to_vec(&(
                    "BlockStored",
                    &self.hashes,
                    self.parent,
                    &self.tokens,
                    BLOCK,
                    lora_id,
                    Some("GPU"),
                    namespace,
                    &self.extra_keys,
                ))
                .unwrap()
            }
        }
    }
}

fn form_unsupported(chain: &[Store], form: Form) -> bool {
    matches!(form, Form::Tuple) && chain.iter().any(Store::map_only)
}

fn decode(bytes: &[u8]) -> RawKvEvent {
    from_slice(bytes).expect("the event decodes")
}

fn folds(raw: &RawKvEvent) -> Option<&[u64]> {
    let RawKvEvent::BlockStored {
        extra_key_folds, ..
    } = raw
    else {
        panic!("expected BlockStored, got {raw:?}");
    };
    extra_key_folds.as_deref()
}

fn folded_blocks(store: &Store, form: Form) -> Option<Vec<bool>> {
    folds(&decode(&store.encode(form))).map(|folds| folds.iter().map(|&fold| fold != 0).collect())
}

/// Apply a chain of stores to one normalizer; returns the local hashes each store indexes.
fn index(chain: &[Store], form: Form) -> Vec<Vec<LocalBlockHash>> {
    let mut normalizer = ZmqEventNormalizer::new(BLOCK as u32);
    chain
        .iter()
        .enumerate()
        .map(|(event_id, store)| {
            let placement = normalizer
                .normalize(decode(&store.encode(form)), event_id as u64, worker())
                .expect("the store applies");
            match placement.event.data {
                KvCacheEventData::Stored(stored) => stored
                    .blocks
                    .iter()
                    .map(|block| block.tokens_hash)
                    .collect(),
                KvCacheEventData::Removed(removed) => {
                    assert!(removed.block_hashes.is_empty());
                    Vec::new()
                }
                KvCacheEventData::Cleared => panic!("no clear was sent"),
            }
        })
        .collect()
}

fn index_one(store: &Store, form: Form) -> Vec<LocalBlockHash> {
    index(std::slice::from_ref(store), form).remove(0)
}

fn request(
    tokens: &[u32],
    lora_name: Option<&str>,
    cache_namespace: Option<&str>,
) -> Vec<LocalBlockHash> {
    compute_block_hash_for_seq(
        tokens,
        BLOCK as u32,
        BlockHashOptions {
            lora_name,
            cache_namespace,
            ..Default::default()
        },
    )
}

const LORAS: [&str; 3] = ["adapter-a", "adapter-b", "tenant-a"];
const NAMESPACES: [&str; 6] = [
    "tenant-a",
    "adapter-a",
    "a",
    "b",
    "dynamo-cache-salt:tenant-a",
    NATIVE_MM_ID,
];

/// Plain, namespace, LoRA, and namespace plus LoRA requests over every name the corpus uses.
fn request_variants() -> impl Iterator<Item = (Option<&'static str>, Option<&'static str>)> {
    std::iter::once(None)
        .chain(LORAS.map(Some))
        .flat_map(|lora| {
            std::iter::once(None)
                .chain(NAMESPACES.map(Some))
                .map(move |namespace| (lora, namespace))
        })
}

/// How many leading blocks of a chain a request reaches. Every index reaches a
/// child only through its parent, so the walk stops at the first block whose
/// local hash the request does not reproduce, and where exclusion cut a store.
fn reach(
    chain: &[Store],
    indexed: &[Vec<LocalBlockHash>],
    lora_name: Option<&str>,
    cache_namespace: Option<&str>,
) -> usize {
    let tokens: Vec<u32> = chain
        .iter()
        .flat_map(|store| store.tokens.clone())
        .collect();
    let request = request(&tokens, lora_name, cache_namespace);
    let mut reached = 0;
    for (store, hashes) in chain.iter().zip(indexed) {
        let matched = hashes
            .iter()
            .zip(&request[reached..])
            .take_while(|(event, request)| event == request)
            .count();
        reached += matched;
        if matched < store.hashes.len() {
            break;
        }
    }
    reached
}

/// `extra_keys_are_text_only` from ai-dynamo/dynamo#16431 (38e37b679a3), verbatim.
/// For the vLLM 0.34 events here its other conditions hold, so it alone decides
/// that PR's `shared_cache_eligible` bit.
fn extra_keys_are_text_only(
    extra_keys: Option<&[Option<Vec<ExtraKeyItem>>]>,
    lora_name: Option<&str>,
    cache_namespace: Option<&str>,
) -> bool {
    extra_keys.is_none_or(|blocks| {
        blocks.iter().enumerate().all(|(index, keys)| {
            let mut unmatched_lora = lora_name.filter(|name| !name.is_empty());
            let mut unmatched_namespace = if index == 0 {
                cache_namespace.filter(|namespace| !namespace.is_empty())
            } else {
                None
            };
            keys.iter().flatten().all(|key| {
                let ExtraKeyItem::Hash(value) = key else {
                    return false;
                };
                if unmatched_lora == Some(value.as_str()) {
                    unmatched_lora = None;
                    return true;
                }
                if let Some(namespace) = value.strip_prefix(DYNAMO_CACHE_SALT_PREFIX)
                    && unmatched_namespace == Some(namespace)
                {
                    unmatched_namespace = None;
                    return true;
                }
                false
            })
        })
    })
}

fn decoded_keys(store: &Store) -> Option<Vec<Option<Vec<ExtraKeyItem>>>> {
    from_slice(&to_vec(&store.extra_keys).unwrap()).unwrap()
}

/// A store's keys in the untagged shapes vLLM 0.34 publishes (`to_event_extra_keys`),
/// which are the shapes #16431's oracle reads.
fn event_keys(store: &Store) -> Option<Vec<Option<Vec<ExtraKeyItem>>>> {
    let untagged = |key| match key {
        ExtraKeyItem::Tagged(TaggedExtraKey::CacheSalt(salt)) => ExtraKeyItem::Hash(salt),
        ExtraKeyItem::Tagged(TaggedExtraKey::Lora { name, .. }) => ExtraKeyItem::Hash(name),
        ExtraKeyItem::Tagged(TaggedExtraKey::Mm(id, offset)) => {
            ExtraKeyItem::HashWithSignedOffset((id, offset))
        }
        ExtraKeyItem::Tagged(TaggedExtraKey::PromptEmbeds(digest)) => ExtraKeyItem::Bytes(digest),
        key => key,
    };
    decoded_keys(store).map(|blocks| {
        blocks
            .into_iter()
            .map(|keys| keys.map(|keys| keys.into_iter().map(untagged).collect()))
            .collect()
    })
}

fn is_native_mm(key: &ExtraKeyItem) -> bool {
    matches!(
        key,
        ExtraKeyItem::HashWithSignedOffset((id, _)) | ExtraKeyItem::HashWithUnsignedOffset((id, _))
            if parse_mm_hash_from_extra_key(id).is_none()
    )
}

/// The blocks of a chain the oracle lets a request reach: every store it marks
/// eligible, then the text blocks before the first block it would not call
/// text-only. With `skip_native_mm`, native multimodal identifiers count as text,
/// as the fold leaves them.
fn oracle_text_prefix(chain: &[Store], skip_native_mm: bool) -> usize {
    let mut prefix = 0;
    for store in chain {
        let mut keys = event_keys(store);
        if skip_native_mm {
            for block in keys.iter_mut().flatten().flatten() {
                block.retain(|key| !is_native_mm(key));
            }
        }
        let namespace = store
            .cache_salt
            .map(str::to_owned)
            .or_else(|| extra_keys_to_cache_namespace(keys.as_deref(), store.lora_name));
        let blocks = store.hashes.len();
        let text_blocks = keys.as_deref().map_or(blocks, |keys| {
            (0..blocks.min(keys.len()))
                .find(|&block| {
                    !extra_keys_are_text_only(
                        Some(&keys[..=block]),
                        store.lora_name,
                        namespace.as_deref(),
                    )
                })
                .unwrap_or(blocks)
        });
        prefix += text_blocks;
        if text_blocks < blocks {
            break;
        }
    }
    prefix
}

/// vLLM 0.34 stores in the untagged shapes it publishes, and in the tagged shapes
/// it hashes, as chains from a root.
fn vllm_034_corpus() -> Vec<(&'static str, Vec<Store>)> {
    let lora_blocks = |first: BlockKeys| {
        vec![
            first,
            block([json!("adapter-a")]),
            block([json!("adapter-a")]),
        ]
    };
    let lora = || Store::root().lora("adapter-a");
    let keys = |keys: Vec<BlockKeys>| Store::root().keys(keys);
    let untagged_salt_root = keys(vec![block([json!("tenant-a")]), None, None]);
    let tagged_salt_root = keys(vec![block([salt_tag("tenant-a")]), None, None]);
    let one = |name, store: Store| (name, vec![store]);
    vec![
        one("text without extra keys", Store::root()),
        one("text with nil keys", keys(vec![None, None, None])),
        one(
            "LoRA name in every block",
            lora().keys(lora_blocks(block([json!("adapter-a")]))),
        ),
        one("Dynamo salt tag", tagged_salt_root.clone()),
        one(
            "LoRA and Dynamo salt tag",
            lora().keys(lora_blocks(block([
                json!("adapter-a"),
                salt_tag("tenant-a"),
            ]))),
        ),
        one(
            "salt equal to the LoRA name",
            lora().keys(lora_blocks(block([
                json!("adapter-a"),
                salt_tag("adapter-a"),
            ]))),
        ),
        one("untagged salt", untagged_salt_root.clone()),
        one(
            "LoRA and untagged salt",
            lora().keys(lora_blocks(block([json!("adapter-a"), json!("tenant-a")]))),
        ),
        one(
            "repeated LoRA name",
            lora().keys(lora_blocks(block([json!("adapter-a"), json!("adapter-a")]))),
        ),
        one(
            "LoRA-like string without a LoRA",
            keys(lora_blocks(block([json!("adapter-a")]))),
        ),
        one(
            "second salt tag",
            keys(vec![block([salt_tag("a"), salt_tag("b")]), None, None]),
        ),
        one(
            "empty salt tag",
            keys(vec![block([salt_tag("")]), None, None]),
        ),
        one(
            "salt tag in a later block",
            keys(vec![None, block([salt_tag("a")]), None]),
        ),
        one(
            "top-level salt and another tag",
            keys(vec![block([salt_tag("b")]), None, None]).salt("a"),
        ),
        one(
            "marked multimodal hash",
            keys(vec![
                None,
                block([json!([marker(), 1])]),
                block([json!([marker(), -3])]),
            ]),
        ),
        one(
            "native multimodal identifier",
            keys(vec![
                None,
                block([json!([NATIVE_MM_ID, 1])]),
                block([json!([NATIVE_MM_ID, -3])]),
            ]),
        ),
        one(
            "sidecar LoRA multimodal identifier",
            lora().keys(lora_blocks(block([
                json!("adapter-a"),
                json!(["adapter-a:abc", 0]),
            ]))),
        ),
        one(
            "bare unmarked multimodal hash",
            keys(vec![None, block([json!(NATIVE_MM_ID)]), None]),
        ),
        one("integer key", keys(vec![block([json!(7)]), None, None])),
        one(
            "negative integer key",
            keys(vec![None, block([json!(-7)]), None]),
        ),
        one(
            "unsigned key beyond i64",
            keys(vec![None, None, block([json!(u64::MAX)])]),
        ),
        one("float key", keys(vec![block([json!(1.5)]), None, None])),
        one("bool key", keys(vec![None, block([json!(true)]), None])),
        one("nil key", keys(vec![None, block([Value::Null]), None])),
        one(
            "map key",
            keys(vec![None, block([json!({"k": "v"})]), None]),
        ),
        one(
            "nested list key",
            keys(vec![None, block([json!([["a"], 1])]), None]),
        ),
        one(
            "prompt-embeds digest",
            keys(vec![
                None,
                Some(vec![Key::Bin(prompt_embeds_digest())]),
                None,
            ]),
        ),
        one("lookahead tokens", Store::root().lookahead()),
        one(
            "LoRA with lookahead tokens",
            lora()
                .keys(lora_blocks(block([json!("adapter-a")])))
                .lookahead(),
        ),
        one("fewer key lists than blocks", keys(vec![None, None])),
        one(
            "more key lists than blocks",
            keys(vec![None, None, None, None]),
        ),
        one(
            "tagged Dynamo salt",
            keys(vec![
                block([json!(["cache_salt", salt_tag("tenant-a")])]),
                None,
                None,
            ]),
        ),
        one(
            "tagged non-Dynamo salt",
            keys(vec![block([json!(["cache_salt", "tenant-a"])]), None, None]),
        ),
        one(
            "tagged LoRA",
            lora().keys(vec![
                block([json!(["lora", "adapter-a", "/adapters/a"])]);
                3
            ]),
        ),
        one(
            "tagged marked multimodal hash",
            keys(vec![
                None,
                block([json!(["mm", marker(), 1])]),
                block([json!(["mm", marker(), -3])]),
            ]),
        ),
        one(
            "tagged native multimodal identifier",
            keys(vec![
                None,
                block([json!(["mm", NATIVE_MM_ID, 1])]),
                block([json!(["mm", NATIVE_MM_ID, -3])]),
            ]),
        ),
        one(
            "tagged prompt-embeds digest",
            keys(vec![
                None,
                Some(vec![Key::TaggedBin(
                    "prompt_embeds",
                    prompt_embeds_digest(),
                )]),
                None,
            ]),
        ),
        one(
            "unknown tagged key",
            keys(vec![None, block([json!(["future_key", "x"])]), None]),
        ),
        (
            "keyless child of an untagged-salt root",
            vec![
                untagged_salt_root.clone(),
                Store::child_of(&untagged_salt_root, 2),
            ],
        ),
        (
            "keyless child of a tagged-salt root",
            vec![
                tagged_salt_root.clone(),
                Store::child_of(&tagged_salt_root, 2),
            ],
        ),
        (
            "native multimodal child of a text root",
            vec![
                Store::root(),
                Store::child_of(&Store::root(), 2)
                    .keys(vec![block([json!([NATIVE_MM_ID, 0])]), None]),
            ],
        ),
        (
            "integer-key child of a text root",
            vec![
                Store::root(),
                Store::child_of(&Store::root(), 2).keys(vec![None, block([json!(7)])]),
            ],
        ),
    ]
}

/// #16431 marked a store ineligible when its extra keys were not all mapped.
/// After the fold, a request reaches at most what that bit allowed plus the text
/// blocks before the first unmapped key, and reaches all of those. Native
/// multimodal identifiers are the documented exception: they keep their raw
/// placeholder hashes so token-only multimodal requests still match, and the
/// shared-cache consumer gates on media instead.
#[test]
fn reachable_blocks_are_text_prefixes_of_16431_eligibility() {
    for (name, chain) in vllm_034_corpus() {
        let native_mm = chain.iter().any(|store| {
            event_keys(store)
                .into_iter()
                .flatten()
                .flatten()
                .flatten()
                .any(|key| is_native_mm(&key))
        });
        let misaligned = chain.iter().any(|store| {
            store
                .extra_keys
                .as_ref()
                .is_some_and(|keys| keys.len() != store.hashes.len())
        });
        let strict = oracle_text_prefix(&chain, false);
        let allowed = oracle_text_prefix(&chain, true);
        assert_eq!(native_mm, allowed != strict, "{name}");
        for form in FORMS {
            if form_unsupported(&chain, form) {
                continue;
            }
            let indexed = index(&chain, form);
            let mut best = 0;
            for (lora_name, namespace) in request_variants() {
                let reached = reach(&chain, &indexed, lora_name, namespace);
                assert!(
                    reached <= allowed,
                    "{name} ({form:?}): lora={lora_name:?} namespace={namespace:?} reaches \
                     {reached} blocks; only {allowed} are text blocks the oracle allows"
                );
                best = best.max(reached);
            }
            // The fold trusts no block of a misaligned list, which the bit never saw.
            let expected = if misaligned { 0 } else { allowed };
            assert_eq!(best, expected, "{name} ({form:?})");
        }
    }
}

#[test]
fn decoded_folds_mark_the_blocks_with_unmapped_keys() {
    let keys = |keys: Vec<BlockKeys>| Store::root().keys(keys);
    let every_block = |keys: BlockKeys| vec![keys.clone(), keys.clone(), keys];
    let unchanged: Vec<(&str, Store)> = vec![
        ("text without extra keys", Store::root()),
        ("nil keys", keys(vec![None, None, None])),
        (
            "LoRA name in every block",
            keys(every_block(block([json!("adapter-a")]))).lora("adapter-a"),
        ),
        (
            "Dynamo salt tag",
            keys(vec![block([salt_tag("tenant-a")]), None, None]),
        ),
        (
            "top-level salt and its tag",
            keys(vec![block([salt_tag("tenant-a")]), None, None]).salt("tenant-a"),
        ),
        (
            "marked multimodal hash, bare and with an offset",
            keys(vec![
                None,
                block([json!(marker()), json!([marker(), 1])]),
                None,
            ]),
        ),
        (
            "native multimodal identifier",
            keys(vec![None, block([json!([NATIVE_MM_ID, -2])]), None]),
        ),
        (
            "prompt-embeds digest",
            keys(vec![
                None,
                Some(vec![Key::Bin(prompt_embeds_digest())]),
                None,
            ]),
        ),
        (
            "tagged Dynamo salt",
            keys(vec![
                block([json!(["cache_salt", salt_tag("tenant-a")])]),
                None,
                None,
            ]),
        ),
        (
            "tagged LoRA",
            keys(every_block(block([json!(["lora", "adapter-a", "/a"])]))).lora("adapter-a"),
        ),
        (
            "tagged multimodal keys",
            keys(vec![
                None,
                block([json!(["mm", marker(), 1]), json!(["mm", NATIVE_MM_ID, 0])]),
                None,
            ]),
        ),
        (
            "tagged prompt-embeds digest",
            keys(vec![
                None,
                Some(vec![Key::TaggedBin(
                    "prompt_embeds",
                    prompt_embeds_digest(),
                )]),
                None,
            ]),
        ),
        ("lookahead tokens", Store::root().lookahead()),
    ];
    let folded: Vec<(&str, Store, [bool; 3])> = vec![
        (
            "untagged salt",
            keys(vec![block([json!("tenant-a")]), None, None]),
            [true, false, false],
        ),
        (
            "second salt tag",
            keys(vec![block([salt_tag("a"), salt_tag("b")]), None, None]),
            [true, false, false],
        ),
        (
            "empty salt tag",
            keys(vec![block([salt_tag("")]), None, None]),
            [true, false, false],
        ),
        (
            "salt tag in a later block",
            keys(vec![None, block([salt_tag("a")]), None]),
            [false, true, false],
        ),
        (
            "top-level salt and another tag",
            keys(vec![block([salt_tag("b")]), None, None]).salt("a"),
            [true, false, false],
        ),
        (
            "repeated LoRA name",
            keys(vec![
                block([json!("adapter-a"), json!("adapter-a")]),
                block([json!("adapter-a")]),
                block([json!("adapter-a")]),
            ])
            .lora("adapter-a"),
            [true, false, false],
        ),
        (
            "LoRA-like string without a LoRA",
            keys(every_block(block([json!("adapter-a")]))),
            [true, true, true],
        ),
        (
            "bare unmarked multimodal hash",
            keys(vec![None, block([json!(NATIVE_MM_ID)]), None]),
            [false, true, false],
        ),
        (
            "integers",
            keys(vec![block([json!(7)]), None, block([json!(-7)])]),
            [true, false, true],
        ),
        (
            "unsigned beyond i64",
            keys(vec![block([json!(u64::MAX)]), None, None]),
            [true, false, false],
        ),
        (
            "float",
            keys(vec![None, block([json!(1.5)]), None]),
            [false, true, false],
        ),
        (
            "bool",
            keys(vec![None, None, block([json!(false)])]),
            [false, false, true],
        ),
        (
            "nil key",
            keys(vec![block([Value::Null]), None, None]),
            [true, false, false],
        ),
        (
            "map key",
            keys(vec![block([json!({"k": "v"})]), None, None]),
            [true, false, false],
        ),
        (
            "nested list key",
            keys(vec![block([json!([["a"], 1])]), None, None]),
            [true, false, false],
        ),
        (
            "unknown tagged key",
            keys(vec![block([json!(["future_key", "x"])]), None, None]),
            [true, false, false],
        ),
        (
            "tagged non-Dynamo salt",
            keys(vec![block([json!(["cache_salt", "tenant-a"])]), None, None]),
            [true, false, false],
        ),
        (
            "tagged LoRA without the event's LoRA name",
            keys(every_block(block([json!(["lora", "adapter-a", "/a"])]))),
            [true, true, true],
        ),
        (
            "fewer key lists than blocks",
            keys(vec![None, None]),
            [true, true, true],
        ),
        (
            "more key lists than blocks",
            keys(vec![None, None, None, None]),
            [true, true, true],
        ),
    ];
    for form in FORMS {
        for (name, store) in &unchanged {
            if !form_unsupported(std::slice::from_ref(store), form) {
                assert_eq!(folded_blocks(store, form), None, "{name} ({form:?})");
            }
        }
        for (name, store, expected) in &folded {
            assert_eq!(
                folded_blocks(store, form),
                Some(expected.to_vec()),
                "{name} ({form:?})"
            );
        }
    }
}

#[test]
fn untagged_salt_folds_only_its_block() {
    for form in FORMS {
        let salted = Store::root().keys(vec![block([json!("tenant-a")]), None, None]);
        let indexed = index_one(&salted, form);
        for (lora_name, namespace) in request_variants() {
            assert_ne!(
                indexed[0],
                request(&salted.tokens, lora_name, namespace)[0],
                "{form:?}: lora={lora_name:?} namespace={namespace:?}"
            );
        }
        // The blocks after it keep plain hashes, reachable only through block 0.
        let plain = request(&salted.tokens, None, None);
        assert_eq!(indexed[1..], plain[1..]);
        assert_eq!(index_one(&Store::root(), form), plain);
    }
}

#[test]
fn mapped_keys_hash_as_requests_do() {
    for form in FORMS {
        let tagged = Store::root().keys(vec![block([salt_tag("tenant-a")]), None, None]);
        assert_eq!(
            index_one(&tagged, form),
            request(&tagged.tokens, None, Some("tenant-a"))
        );
        let lora = Store::root().lora("adapter-a").keys(vec![
            block([json!("adapter-a"), salt_tag("adapter-a")]),
            block([json!("adapter-a")]),
            block([json!("adapter-a")]),
        ]);
        assert_eq!(
            index_one(&lora, form),
            request(&lora.tokens, Some("adapter-a"), Some("adapter-a"))
        );
    }
}

/// vLLM will publish its tagged keys once consumers decode them. They map as
/// their untagged forms do today.
#[test]
fn tagged_keys_hash_like_their_untagged_forms() {
    let same_blocks_both_ways = |tagged: Vec<BlockKeys>, untagged: Vec<BlockKeys>| {
        for form in FORMS {
            let tagged = Store::root().keys(tagged.clone());
            let untagged = Store::root().keys(untagged.clone());
            assert_eq!(folded_blocks(&tagged, form), folded_blocks(&untagged, form));
            assert_eq!(
                index_one(&tagged, form),
                index_one(&untagged, form),
                "{form:?}"
            );
        }
    };
    same_blocks_both_ways(
        vec![
            block([json!(["cache_salt", salt_tag("tenant-a")])]),
            None,
            None,
        ],
        vec![block([salt_tag("tenant-a")]), None, None],
    );
    let marker = marker();
    for id in [marker.as_str(), NATIVE_MM_ID] {
        same_blocks_both_ways(
            vec![
                None,
                block([json!(["mm", id, 2])]),
                block([json!(["mm", id, -2])]),
            ],
            vec![None, block([json!([id, 2])]), block([json!([id, -2])])],
        );
    }
    same_blocks_both_ways(
        vec![
            None,
            Some(vec![Key::TaggedBin(
                "prompt_embeds",
                prompt_embeds_digest(),
            )]),
            None,
        ],
        vec![None, Some(vec![Key::Bin(prompt_embeds_digest())]), None],
    );

    let tagged_salt = Store::root().keys(vec![
        block([json!(["cache_salt", salt_tag("tenant-a")])]),
        None,
        None,
    ]);
    for form in FORMS {
        let RawKvEvent::BlockStored {
            cache_namespace, ..
        } = decode(&tagged_salt.encode(form))
        else {
            unreachable!()
        };
        assert_eq!(cache_namespace.as_deref(), Some("tenant-a"));
    }
}

/// vLLM hashes a LoRA adapter's path, which requests do not carry and untagged
/// events drop. A tagged LoRA key maps by its name, as the untagged key does.
#[test]
fn tagged_lora_keys_map_by_name() {
    let tagged = |name: &str, path: &str| {
        Store::root()
            .lora("adapter-a")
            .keys(vec![block([json!(["lora", name, path])]); 3])
    };
    let untagged = Store::root()
        .lora("adapter-a")
        .keys(vec![block([json!("adapter-a")]); 3]);
    let tokens = Store::root().tokens;
    let expected = request(&tokens, Some("adapter-a"), None);
    for form in FORMS {
        assert_eq!(index_one(&untagged, form), expected, "{form:?}");
        for path in ["/adapters/a/v1", "/adapters/a/v2"] {
            let indexed = index_one(&tagged("adapter-a", path), form);
            assert_eq!(indexed, expected, "{path} ({form:?})");
        }
        let other_name = index_one(&tagged("adapter-b", "/adapters/a/v1"), form);
        for (lora_name, namespace) in request_variants() {
            let hashes = request(&tokens, lora_name, namespace);
            for (indexed, requested) in other_name.iter().zip(&hashes) {
                assert_ne!(indexed, requested, "{lora_name:?} {namespace:?} ({form:?})");
            }
        }
    }
}

/// `ExtraKeyItem` before this change: a key of any other shape failed to decode,
/// and with it the whole batch, removals included.
#[derive(Deserialize)]
#[serde(untagged)]
#[allow(dead_code)]
enum PreFoldExtraKeyItem {
    Hash(String),
    HashWithSignedOffset((String, i64)),
    HashWithUnsignedOffset((String, u64)),
    Bytes(#[serde(deserialize_with = "serde_bytes::deserialize")] Vec<u8>),
    Signed(i64),
    Unsigned(u64),
    Float(f64),
    Bool(bool),
}

/// A `[ts, events, dp_rank]` batch of already-encoded events.
fn batch(events: &[Vec<u8>]) -> Vec<u8> {
    assert!(events.len() < 16);
    let mut out = vec![0x93];
    out.extend(to_vec(&0.0_f64).unwrap());
    out.push(0x90 | events.len() as u8);
    for event in events {
        out.extend_from_slice(event);
    }
    out.extend(to_vec(&0_i32).unwrap());
    out
}

#[test]
fn unknown_key_shapes_decode_and_keep_the_batch() {
    let removal = to_vec_named(&json!({"type": "BlockRemoved", "block_hashes": [90]})).unwrap();
    for shape in [
        Value::Null,
        json!({"k": "v"}),
        json!([["nested"], 1]),
        json!(["future_key", "x"]),
        json!(["mm", "id", "not-an-offset"]),
        json!(["lora", "adapter-a"]),
        json!(["cache_salt", "tenant-a", "extra"]),
    ] {
        assert!(
            from_slice::<Vec<PreFoldExtraKeyItem>>(&to_vec(&[&shape]).unwrap()).is_err(),
            "{shape} decoded before this change"
        );
        for form in FORMS {
            let store = Store::root().keys(vec![None, block([shape.clone()]), None]);
            let decoded = decode_event_batch(&batch(&[store.encode(form), removal.clone()]))
                .unwrap_or_else(|error| panic!("{shape} ({form:?}): {error}"));
            let [stored, removed] = <[RawKvEvent; 2]>::try_from(decoded.events).unwrap();
            assert_eq!(
                folds(&stored).map(|folds| folds.iter().map(|&fold| fold != 0).collect()),
                Some(vec![false, true, false]),
                "{shape} ({form:?})"
            );

            let mut normalizer = ZmqEventNormalizer::new(BLOCK as u32);
            let stored = normalizer.normalize(stored, 0, worker()).unwrap();
            let KvCacheEventData::Stored(stored) = stored.event.data else {
                panic!("expected a store");
            };
            assert_eq!(stored.blocks.len(), 3);
            let removed = normalizer.normalize(removed, 1, worker()).unwrap();
            let KvCacheEventData::Removed(removed) = removed.event.data else {
                panic!("expected a removal");
            };
            assert_eq!(removed.block_hashes, [ExternalSequenceBlockHash(90)]);
        }
    }
}

/// A list of integers from 0 to 255, or an empty list, decodes as a raw `bin`
/// key, as before this change, so it excludes its block rather than folding it.
#[test]
fn byte_lists_decode_as_raw_keys() {
    for shape in [json!([1, 2, 3]), json!([])] {
        let bytes = to_vec(&shape).unwrap();
        assert!(
            matches!(from_slice(&bytes).unwrap(), ExtraKeyItem::Bytes(_)),
            "{shape}"
        );
        assert!(
            matches!(from_slice(&bytes).unwrap(), PreFoldExtraKeyItem::Bytes(_)),
            "{shape}"
        );
    }
    let wide = to_vec(&json!([1, 256])).unwrap();
    assert!(matches!(
        from_slice(&wide).unwrap(),
        ExtraKeyItem::Opaque(_)
    ));
}

#[test]
fn opaque_keys_hash_by_value_and_report_their_tag() {
    fn opaque(bytes: &[u8]) -> OpaqueExtraKey {
        match from_slice::<ExtraKeyItem>(bytes).unwrap() {
            ExtraKeyItem::Opaque(key) => key,
            other => panic!("expected an opaque key, got {other:?}"),
        }
    }
    // `[nil, 5]` and `[nil, -1]`, each integer in its shortest and in a 64-bit encoding.
    let five = [
        opaque(&[0x92, 0xc0, 0x05]),
        opaque(&[0x92, 0xc0, 0xcf, 0, 0, 0, 0, 0, 0, 0, 5]),
        opaque(&[0x92, 0xc0, 0xd3, 0, 0, 0, 0, 0, 0, 0, 5]),
    ];
    assert!(five.iter().all(|key| *key == five[0]));
    let minus_one = [
        opaque(&[0x92, 0xc0, 0xff]),
        opaque(&[
            0x92, 0xc0, 0xd3, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        ]),
    ];
    assert_eq!(minus_one[0], minus_one[1]);
    assert_ne!(five[0].digest, minus_one[0].digest);

    let encode = |value: Value| to_vec(&value).unwrap();
    assert_eq!(
        opaque(&encode(json!(["future_key", 1, 2]))).tag,
        "future_key"
    );
    assert_eq!(opaque(&encode(Value::Null)).tag, "nil");
    assert_eq!(opaque(&encode(json!({"k": "v"}))).tag, "map");
    assert_eq!(opaque(&encode(json!([["nested"], 1]))).tag, "seq");
    let long_tag = opaque(&encode(json!(["é".repeat(40), 1, 2]))).tag;
    assert_eq!(long_tag, "é".repeat(32));
    assert_ne!(
        opaque(&encode(json!({"k": "v"}))).digest,
        opaque(&encode(json!({"k": "w"}))).digest
    );
    // Changing this changes the hashes workers publish.
    assert_eq!(
        opaque(&encode(json!({"k": "v"}))).digest,
        0x4c13_b001_5255_f9cc
    );
}

#[test]
fn lookahead_tokens_are_left_as_before() {
    let lookahead = Store::root().lookahead();
    assert_eq!(folded_blocks(&lookahead, Form::Map), None);
    assert_eq!(
        index_one(&lookahead, Form::Map),
        request(&lookahead.tokens, None, None)
    );
    let lora = Store::root()
        .lora("adapter-a")
        .keys(vec![block([json!("adapter-a")]); 3]);
    assert_eq!(
        index_one(&lora.clone().lookahead(), Form::Map),
        index_one(&lora, Form::Map)
    );
}

#[test]
fn folds_stay_aligned_when_exclusion_cuts_a_store() {
    let prepare = |raw: &mut RawKvEvent, engine_owned: bool| {
        let kept =
            EngineMmState::new(engine_owned).prepare_store(raw, worker(), StorageTier::Device);
        let RawKvEvent::BlockStored {
            block_hashes,
            extra_key_folds,
            ..
        } = raw
        else {
            unreachable!()
        };
        (kept, block_hashes.len(), extra_key_folds.clone())
    };
    for form in FORMS {
        // A raw key on block 2 cuts the store there; block 0 stays folded.
        let store = Store::root().keys(vec![
            block([json!("tenant-a")]),
            None,
            Some(vec![Key::Bin(prompt_embeds_digest())]),
        ]);
        let (kept, blocks, block_folds) = prepare(&mut decode(&store.encode(form)), false);
        assert!(kept);
        assert_eq!(blocks, 2);
        assert!(matches!(block_folds.as_deref(), Some([fold, 0]) if *fold != 0));
        let indexed = index_one(&store, form);
        let plain = request(&store.tokens, None, None);
        assert_eq!(indexed.len(), 2);
        assert_ne!(indexed[0], plain[0]);
        assert_eq!(indexed[1], plain[1]);
    }

    // A token too wide for u32 on block 1, between two folded blocks.
    let mut tokens: Vec<u64> = (1..=12).collect();
    tokens[5] = u64::from(u32::MAX) + 1;
    let mut event = json!({
        "type": "BlockStored", "block_hashes": [100, 101, 102], "parent_block_hash": null,
        "token_ids": tokens, "block_size": BLOCK, "lora_id": null, "medium": null,
        "lora_name": null, "extra_keys": [[7], null, [8]],
    });
    let (kept, blocks, block_folds) = prepare(&mut decode(&to_vec_named(&event).unwrap()), false);
    assert!(kept);
    assert_eq!(blocks, 1);
    assert!(matches!(block_folds.as_deref(), Some([fold]) if *fold != 0));

    // An engine-owned multimodal pad on block 0 leaves nothing to index.
    event["token_ids"] = json!(vec![MM_PAD_SHIFT_VALUE; 12]);
    let (kept, blocks, block_folds) = prepare(&mut decode(&to_vec_named(&event).unwrap()), true);
    assert!(!kept);
    assert_eq!(blocks, 0);
    assert_eq!(block_folds, Some(Vec::new()));
}

/// A folded block's seed mixes the fold digest with the event's salt seed, so the
/// namespace and LoRA still separate folded blocks.
#[test]
fn folded_hashes_keep_the_salt_seed() {
    for form in FORMS {
        let block0 = |store: Store| index_one(&store, form)[0];
        let root_keys = |first: BlockKeys| Store::root().keys(vec![first, None, None]);
        let tagged_and_seven = block0(root_keys(block([salt_tag("tenant-a"), json!(7)])));
        let tagged_b_and_seven = block0(root_keys(block([salt_tag("tenant-b"), json!(7)])));
        let seven = block0(root_keys(block([json!(7)])));
        let tagged = block0(root_keys(block([salt_tag("tenant-a")])));
        assert_ne!(tagged_and_seven, seven);
        assert_ne!(tagged_and_seven, tagged);
        assert_ne!(tagged_and_seven, tagged_b_and_seven);

        let lora_only = block0(root_keys(block([json!("adapter-a")])).lora("adapter-a"));
        let lora_and_salt =
            block0(root_keys(block([json!("adapter-a"), json!("tenant-a")])).lora("adapter-a"));
        let salt_only = block0(root_keys(block([json!("tenant-a")])));
        assert_ne!(lora_and_salt, lora_only);
        assert_ne!(lora_and_salt, salt_only);

        // A child inherits its root's namespace, and its own fold applies on top.
        let salted_root = root_keys(block([salt_tag("tenant-a")]));
        let child = |root: &Store| Store::child_of(root, 2).keys(vec![block([json!(7)]), None]);
        let salted = index(&[salted_root.clone(), child(&salted_root)], form);
        let plain = index(&[Store::root(), child(&Store::root())], form);
        assert_ne!(salted[1][0], plain[1][0]);
        assert_eq!(
            salted[1][1],
            request(&child(&salted_root).tokens, None, Some("tenant-a"))[1]
        );
    }
}

#[test]
fn folded_block_hash_is_pinned() {
    // Changing this changes the hashes workers publish.
    for form in FORMS {
        let store = Store::root().keys(vec![block([json!("tenant-a")]), None, None]);
        assert_eq!(
            index_one(&store, form)[0],
            LocalBlockHash(0xf952_76b8_fb45_c13d),
            "{form:?}"
        );
    }
}

/// SGLang, TRT-LLM and the mocker send no extra keys: their stores hash as before.
#[test]
fn other_producers_are_unchanged() {
    let tokens = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let events = [
        (
            "SGLang named map",
            to_vec_named(&json!({
                "type": "BlockStored", "block_hashes": [100, 101], "parent_block_hash": null,
                "token_ids": tokens, "block_size": BLOCK, "medium": "GPU",
                "lora_name": "adapter-a", "cache_salt": "tenant-a",
            }))
            .unwrap(),
            request(&tokens, Some("adapter-a"), Some("tenant-a")),
        ),
        (
            "SGLang positional",
            to_vec(&json!([
                "BlockStored", [100, 101], null, tokens, BLOCK, null, "GPU",
                {"cache_salt": "tenant-a"},
            ]))
            .unwrap(),
            request(&tokens, None, Some("tenant-a")),
        ),
        (
            "mocker",
            to_vec_named(&json!({
                "type": "BlockStored", "block_hashes": [100, 101], "parent_block_hash": null,
                "token_ids": tokens, "block_size": BLOCK, "medium": "GPU", "group_idx": 0,
            }))
            .unwrap(),
            request(&tokens, None, None),
        ),
    ];
    for (name, bytes, expected) in events {
        let raw = decode(&bytes);
        assert_eq!(folds(&raw), None, "{name}");
        let placement = ZmqEventNormalizer::new(BLOCK as u32)
            .normalize(raw, 0, worker())
            .unwrap();
        let KvCacheEventData::Stored(stored) = placement.event.data else {
            panic!("{name}: expected a store");
        };
        let hashes: Vec<_> = stored
            .blocks
            .iter()
            .map(|block| block.tokens_hash)
            .collect();
        assert_eq!(hashes, expected, "{name}");
    }

    let digest = "a".repeat(64);
    let trtllm = json!({
        "type": "BlockStored", "block_hashes": [100], "parent_block_hash": null,
        "token_ids": [1, digest, 1001, 1002], "block_size": BLOCK,
        "mm_keys": [[{"hash": digest, "uuid": "dynamo-image-v1:0123456789abcdef", "start_offset": 0}]],
        "trtllm_image_routing": {"version": 1, "token_id_offset": 1000},
    });
    assert_eq!(folds(&decode(&to_vec_named(&trtllm).unwrap())), None);
}

/// vLLM's Mooncake store connector reports its own puts with a lowercase
/// `medium="cpu"`, no extra keys and no LoRA name. They stay out of the index:
/// nothing in them tells a salted, multimodal or LoRA block from a plain one.
#[test]
fn mooncake_store_connector_cpu_stores_stay_filtered() {
    let event = json!({
        "type": "BlockStored", "block_hashes": [100], "parent_block_hash": null,
        "token_ids": [1, 2, 3, 4], "block_size": BLOCK, "lora_id": null, "medium": "cpu",
        "lora_name": null, "group_idx": 0, "lookahead_token_ids": [[5]],
    });
    let decoded = decode_event_batch(&batch(&[to_vec_named(&event).unwrap()])).unwrap();
    let raw = decoded.events.into_iter().next().unwrap();
    assert_eq!(folds(&raw), None);
    let mut normalizer = ZmqEventNormalizer::new(BLOCK as u32);
    assert_eq!(
        normalizer
            .preprocess_with_reason(raw.clone(), worker())
            .unwrap_err(),
        ZmqEventFilterReason::UnknownMedium
    );
    assert!(normalizer.normalize(raw, 0, worker()).is_none());
}
