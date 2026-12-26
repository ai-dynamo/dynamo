// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Folding stored blocks whose extra keys a request cannot reproduce, from the
//! wire, in vLLM's named-map form and the positional form.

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
    /// vLLM's msgspec tagged map.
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

/// A `BlockStored` event as vLLM publishes it.
#[derive(Clone, Debug)]
struct Store {
    hashes: Vec<u64>,
    tokens: Vec<u32>,
    lora_name: Option<&'static str>,
    /// Top-level salt, as SGLang sends it.
    cache_salt: Option<&'static str>,
    extra_keys: Option<Vec<BlockKeys>>,
}

impl Store {
    /// Three full blocks with engine hashes 100 to 102.
    fn root() -> Self {
        let hashes = vec![100, 101, 102];
        let tokens = hashes
            .iter()
            .flat_map(|&hash| (0..BLOCK as u32).map(move |offset| hash as u32 * 10 + offset))
            .collect();
        Self {
            hashes,
            tokens,
            lora_name: None,
            cache_salt: None,
            extra_keys: None,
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
                }
                to_vec_named(&MapStore {
                    event_type: "BlockStored",
                    block_hashes: &self.hashes,
                    parent_block_hash: None,
                    token_ids: &self.tokens,
                    block_size: BLOCK,
                    lora_id,
                    medium: Some("GPU"),
                    lora_name: self.lora_name,
                    cache_salt: self.cache_salt,
                    extra_keys: self.extra_keys.as_deref(),
                    group_idx: 0,
                })
                .unwrap()
            }
            Form::Tuple => {
                let namespace = match (self.lora_name, self.cache_salt) {
                    (Some(name), None) => Some(json!(name)),
                    (None, Some(salt)) => Some(json!({ "cache_salt": salt })),
                    (None, None) => None,
                    (Some(_), Some(_)) => panic!("the positional form has one namespace slot"),
                };
                to_vec(&(
                    "BlockStored",
                    &self.hashes,
                    None::<u64>,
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

fn decode(bytes: &[u8]) -> RawKvEvent {
    from_slice(bytes).expect("the event decodes")
}

fn folds(raw: &RawKvEvent) -> Option<Vec<bool>> {
    let RawKvEvent::BlockStored {
        vllm_extra_keys, ..
    } = raw
    else {
        panic!("expected BlockStored, got {raw:?}");
    };
    let flags: Vec<_> = vllm_extra_keys
        .as_ref()?
        .iter()
        .map(|key| matches!(key, BlockExtraKeys::Fold))
        .collect();
    flags.iter().any(|&fold| fold).then_some(flags)
}

fn folded_blocks(store: &Store, form: Form) -> Option<Vec<bool>> {
    folds(&decode(&store.encode(form)))
}

/// The local hashes a store indexes.
fn index(store: &Store, form: Form) -> Vec<LocalBlockHash> {
    let placement = ZmqEventNormalizer::new(BLOCK as u32)
        .normalize(decode(&store.encode(form)), 0, worker())
        .expect("the store applies");
    let KvCacheEventData::Stored(stored) = placement.event.data else {
        panic!("expected a store");
    };
    stored
        .blocks
        .iter()
        .map(|block| block.tokens_hash)
        .collect()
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
            "LoRA name and a salt tag of the same name",
            keys(vec![
                block([json!("adapter-a"), salt_tag("adapter-a")]),
                block([json!("adapter-a")]),
                block([json!("adapter-a")]),
            ])
            .lora("adapter-a"),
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
            "native multimodal identifier with an offset",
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
            "bare unmarked multimodal identifier",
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
            assert_eq!(folded_blocks(store, form), None, "{name} ({form:?})");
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

/// A folded block's hash matches no request, and the blocks around it keep the
/// hashes requests compute; the ones after it are reachable only through it.
#[test]
fn a_fold_changes_only_its_block() {
    for form in FORMS {
        let salted = Store::root().keys(vec![block([json!("tenant-a")]), None, None]);
        let indexed = index(&salted, form);
        for (lora_name, namespace) in [
            (None, None),
            (None, Some("tenant-a")),
            (Some("tenant-a"), None),
        ] {
            assert_ne!(
                indexed[0],
                request(&salted.tokens, lora_name, namespace)[0],
                "{form:?}: lora={lora_name:?} namespace={namespace:?}"
            );
        }
        let plain = request(&salted.tokens, None, None);
        assert_eq!(indexed[1..], plain[1..], "{form:?}");

        let numbered = Store::root().keys(vec![None, block([json!(7)]), None]);
        let indexed = index(&numbered, form);
        assert_eq!(indexed[0], plain[0], "{form:?}");
        assert_ne!(indexed[1], plain[1], "{form:?}");
        assert_eq!(indexed[2], plain[2], "{form:?}");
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
                folds(&stored).as_deref(),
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
        let indexed = index(&store, form);
        let plain = request(&store.tokens, None, None);
        assert_eq!(indexed.len(), 2, "{form:?}");
        assert_ne!(indexed[0], plain[0], "{form:?}");
        assert_eq!(indexed[1], plain[1], "{form:?}");
    }
}

/// A folded hash mixes in the block's engine hash, so blocks that differ only in
/// a folded key, which the engine hashes apart, take separate index positions.
#[test]
fn folded_hashes_mix_in_the_engine_hash() {
    for form in FORMS {
        let store = Store::root().keys(vec![block([json!("tenant-a")]), None, None]);
        let mut rehashed = store.clone();
        rehashed.hashes = vec![200, 201, 202];
        let (indexed, reindexed) = (index(&store, form), index(&rehashed, form));
        assert_ne!(indexed[0], reindexed[0], "{form:?}");
        assert_eq!(indexed[1..], reindexed[1..], "{form:?}");
    }
}
