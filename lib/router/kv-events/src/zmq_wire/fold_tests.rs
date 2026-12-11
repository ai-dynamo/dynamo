// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Folding the extra keys a request cannot reproduce into stored-block hashes,
//! from the wire, in vLLM's named-map form and the positional form.

use rmp_serde::{from_slice, to_vec, to_vec_named};
use serde::Serialize;
use serde_bytes::ByteBuf;
use serde_json::{Value, json};

use crate::event::KvCacheEventData;
use dynamo_kv_hashing::multimodal::mark_mm_hash_for_extra_key;
use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};
use dynamo_router_protocol::worker::WorkerWithDpRank;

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

fn folds(raw: &RawKvEvent) -> Option<&[bool]> {
    let RawKvEvent::BlockStored {
        extra_key_folds, ..
    } = raw
    else {
        panic!("expected BlockStored, got {raw:?}");
    };
    extra_key_folds.as_deref()
}

fn folded_blocks(store: &Store, form: Form) -> Option<Vec<bool>> {
    folds(&decode(&store.encode(form))).map(<[bool]>::to_vec)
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
        json!(["lora", "adapter-a", "/adapters/a"]),
    ] {
        for form in FORMS {
            let store = Store::root().keys(vec![None, block([shape.clone()]), None]);
            let decoded = decode_event_batch(&batch(&[store.encode(form), removal.clone()]))
                .unwrap_or_else(|error| panic!("{shape} ({form:?}): {error}"));
            let [stored, removed] = <[RawKvEvent; 2]>::try_from(decoded.events).unwrap();
            assert_eq!(
                folds(&stored),
                Some(&[false, true, false][..]),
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
    }
    let wide = to_vec(&json!([1, 256])).unwrap();
    assert!(matches!(
        from_slice(&wide).unwrap(),
        ExtraKeyItem::Opaque(_)
    ));
}

#[test]
fn opaque_keys_report_their_tag() {
    fn tag(bytes: &[u8]) -> String {
        match from_slice::<ExtraKeyItem>(bytes).unwrap() {
            ExtraKeyItem::Opaque(key) => key.tag,
            other => panic!("expected an opaque key, got {other:?}"),
        }
    }
    let encode = |value: Value| to_vec(&value).unwrap();
    assert_eq!(tag(&encode(json!(["future_key", 1, 2]))), "future_key");
    assert_eq!(tag(&encode(Value::Null)), "nil");
    assert_eq!(tag(&encode(json!({"k": "v"}))), "map");
    assert_eq!(tag(&encode(json!([["nested"], 1]))), "seq");
    assert_eq!(tag(&encode(json!(["é".repeat(40), 1, 2]))), "é".repeat(32));
    // A msgpack extension: `fixext1` of type 1.
    assert_eq!(tag(&[0xd4, 0x01, 0x00]), "ext");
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

/// Exclusion cuts a store at its first raw key, and the blocks before the cut
/// keep their folds.
#[test]
fn folds_stay_aligned_when_exclusion_cuts_a_store() {
    for form in FORMS {
        let store = Store::root().keys(vec![
            block([json!("tenant-a")]),
            None,
            Some(vec![Key::Bin(prompt_embeds_digest())]),
        ]);
        let indexed = index_one(&store, form);
        let plain = request(&store.tokens, None, None);
        assert_eq!(indexed.len(), 2, "{form:?}");
        assert_ne!(indexed[0], plain[0], "{form:?}");
        assert_eq!(indexed[1], plain[1], "{form:?}");
    }
}

/// A folded hash mixes in the block's engine hash, so blocks that differ only in
/// a folded key, which the engine hashes apart, take separate index positions.
/// The blocks after them keep plain hashes.
#[test]
fn folded_hashes_mix_in_the_engine_hash() {
    for form in FORMS {
        let store = Store::root().keys(vec![block([json!("tenant-a")]), None, None]);
        let mut rehashed = store.clone();
        rehashed.hashes = vec![200, 201, 202];
        let (indexed, reindexed) = (index_one(&store, form), index_one(&rehashed, form));
        assert_ne!(indexed[0], reindexed[0], "{form:?}");
        assert_eq!(indexed[1..], reindexed[1..], "{form:?}");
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
