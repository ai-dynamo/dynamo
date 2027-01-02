// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use rmp_serde::{from_slice, to_vec, to_vec_named};
use serde::Serialize;
use serde_bytes::ByteBuf;

use crate::event::KvCacheEventData;
use crate::placement::{PlacementEvent, PlacementOwner};
use crate::residency::{KvCacheGroupKind, KvCacheGroupTag, StorageTier};
use dynamo_kv_hashing::ExternalSequenceBlockHash;
use dynamo_kv_hashing::multimodal::{BlockExtraInfo, BlockMmObjectInfo};
use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
use dynamo_router_protocol::worker::WorkerWithDpRank;

use super::filter::KvCacheSpecKind;
use super::*;

#[test]
fn sglang_map_with_wide_tokens_and_spans_decodes() {
    let wide = 1_u64 << 61;
    let event = serde_json::json!({
        "type": "BlockStored", "block_hashes": [10, 11, 12], "block_size": 4,
        "token_ids": [1, 2, 3, 4, wide, wide + 1, wide + 2, wide + 3, 5, 6, 7, 8],
        "mm_routing_spans": [[], [[0, 4, "0123456789abcdef"]], []]
    });
    let mut batch = decode_event_batch(&to_vec_named(&(0.0, vec![event], 0)).unwrap()).unwrap();
    let RawKvEvent::BlockStored {
        token_ids,
        block_mm_infos,
        ..
    } = batch.events.remove(0)
    else {
        panic!("expected BlockStored");
    };
    assert!(
        token_ids[4..8]
            .iter()
            .all(|&token| token == WIDE_TOKEN_SENTINEL)
    );
    let infos = block_mm_infos.expect("spans become per-block multimodal info");
    assert!(infos[0].is_none() && infos[2].is_none());
    let image = infos[1].as_ref().expect("image block info");
    assert_eq!(image.mm_objects.len(), 1);
    assert_eq!(image.mm_objects[0].mm_hash, 0x0123456789abcdef);
    assert_eq!(image.mm_objects[0].offsets, vec![(0, 4)]);
}

#[test]
fn trtllm_digest_first_images_match_frontend_hashes_across_blocks() {
    let a = "a".repeat(64);
    let b = "b".repeat(64);
    let key_a = serde_json::json!({"hash": a, "uuid": "dynamo-image-v1:0123456789abcdef", "start_offset": 0});
    let key_b = serde_json::json!({"hash": b, "uuid": "dynamo-image-v1:fedcba9876543210", "start_offset": 0});
    let event = serde_json::json!({
        "type": "BlockStored", "block_hashes": [100, 101], "parent_block_hash": null,
        "token_ids": [1, a, 1001, 1002, 1003, 9, b, 1001], "block_size": 4,
        "mm_keys": [[key_a.clone()], [key_a, key_b]],
        "trtllm_image_routing": {"version": 1, "token_id_offset": 1000}
    });
    let raw: RawKvEvent = from_slice(&to_vec_named(&event).unwrap()).unwrap();
    let a = dynamo_kv_hashing::multimodal::pad_value_for_mm_hash(0x0123456789abcdef);
    let b = dynamo_kv_hashing::multimodal::pad_value_for_mm_hash(0xfedcba9876543210);
    let expected =
        compute_block_hash_for_seq(&[1, a, a, a, a, 9, b, b], 4, BlockHashOptions::default());
    let placement = ZmqEventNormalizer::new(4)
        .normalize(raw, 1, WorkerWithDpRank::new(7, 0))
        .unwrap();
    let KvCacheEventData::Stored(stored) = placement.event.data else {
        panic!("stored event expected")
    };
    assert_eq!(
        stored
            .blocks
            .iter()
            .map(|b| b.tokens_hash)
            .collect::<Vec<_>>(),
        expected
    );
}

#[test]
fn trtllm_invalid_image_metadata_fails_closed() {
    let digest = "a".repeat(64);
    let valid = serde_json::json!({
        "type": "BlockStored", "block_hashes": [100], "token_ids": [digest, 1001], "block_size": 2,
        "mm_keys": [[{"hash": digest, "uuid": "dynamo-image-v1:0123456789abcdef"}]],
        "trtllm_image_routing": {"version": 1, "token_id_offset": 1000}
    });
    for (pointer, replacement) in [
        ("/trtllm_image_routing/version", serde_json::json!(2)),
        (
            "/trtllm_image_routing",
            serde_json::json!({"version": 2, "future_payload": [1, 2]}),
        ),
        (
            "/trtllm_image_routing/token_id_offset",
            serde_json::json!("invalid"),
        ),
        (
            "/token_ids",
            serde_json::json!([u64::from(u32::MAX) + 1, 1001]),
        ),
        ("/mm_keys", serde_json::json!([])),
        ("/mm_keys", serde_json::json!(null)),
        ("/mm_keys", serde_json::json!(17)),
        ("/mm_keys", serde_json::json!([[{"hash": 17}]])),
        ("/mm_keys/0/0/hash", serde_json::json!("b".repeat(64))),
        ("/mm_keys/0/0/uuid", serde_json::json!("caller-identity")),
        (
            "/mm_keys/0/0/uuid",
            serde_json::json!("dynamo-image-v1:invalid"),
        ),
        (
            "/mm_keys/0/0/uuid",
            serde_json::json!("dynamo-image-v1:+123456789abcdef"),
        ),
    ] {
        let mut event = valid.clone();
        *event.pointer_mut(pointer).unwrap() = replacement;
        let raw: RawKvEvent = from_slice(&to_vec_named(&event).unwrap()).unwrap();
        assert!(matches!(raw, RawKvEvent::Ignored), "{pointer}");
        let batch = serde_json::json!([0.0, [event,
            {"type": "BlockRemoved", "block_hashes": [100]}
        ], 0]);
        let decoded = decode_event_batch(&to_vec_named(&batch).unwrap()).unwrap();
        assert!(matches!(decoded.events[1], RawKvEvent::BlockRemoved { .. }));
    }
}

#[test]
fn trtllm_unmapped_image_continuations_do_not_drop_subsequent_removals() {
    let event = serde_json::json!([0.0, [
        {"type":"BlockStored", "block_hashes":[100], "token_ids":[1003,1004], "block_size":2,
         "mm_keys":[[{"hash":"a".repeat(64),"start_offset":3,"uuid":null}]],
         "trtllm_image_routing":{"version":1,"token_id_offset":1000}},
        {"type":"BlockRemoved", "block_hashes":[100]}
    ], 0]);
    let batch = decode_event_batch(&to_vec_named(&event).unwrap()).unwrap();
    assert!(matches!(batch.events[0], RawKvEvent::Ignored));
    assert!(matches!(batch.events[1], RawKvEvent::BlockRemoved { .. }));
}

#[test]
fn trtllm_routing_requires_sibling_keys_and_preserves_other_producers() {
    for keys in [
        serde_json::json!(null),
        serde_json::json!(17),
        serde_json::json!([]),
    ] {
        let mut event = serde_json::json!({
            "type": "BlockStored", "block_hashes": [100],
            "token_ids": [1003, 1004], "block_size": 2, "mm_keys": keys,
        });
        // Without the extension, mm_keys remains an unrelated producer field.
        let raw: RawKvEvent = from_slice(&to_vec_named(&event).unwrap()).unwrap();
        assert!(matches!(raw, RawKvEvent::BlockStored { .. }));
        event["trtllm_image_routing"] = serde_json::json!({"version": 1, "token_id_offset": 1000});
        let raw: RawKvEvent = from_slice(&to_vec_named(&event).unwrap()).unwrap();
        assert!(matches!(raw, RawKvEvent::Ignored));
        event.as_object_mut().unwrap().remove("mm_keys");
        let raw: RawKvEvent = from_slice(&to_vec_named(&event).unwrap()).unwrap();
        assert!(matches!(raw, RawKvEvent::Ignored));
    }
}

#[test]
fn trtllm_mapped_integer_continuation_uses_sibling_keys() {
    let event = serde_json::json!({
        "type": "BlockStored", "block_hashes": [101], "parent_block_hash": 100,
        "token_ids": [1003, 1004], "block_size": 2,
        "mm_keys": [[{"hash": "a".repeat(64), "start_offset": 3,
            "uuid": "dynamo-image-v1:0123456789abcdef"}]],
        "trtllm_image_routing": {"version": 1, "token_id_offset": 1000},
    });
    let raw: RawKvEvent = from_slice(&to_vec_named(&event).unwrap()).unwrap();
    let RawKvEvent::BlockStored {
        token_ids,
        parent_block_hash,
        ..
    } = raw
    else {
        panic!("stored event expected");
    };
    assert!(parent_block_hash.is_some());
    assert_eq!(
        token_ids,
        vec![dynamo_kv_hashing::multimodal::pad_value_for_mm_hash(0x0123456789abcdef); 2]
    );
}

#[derive(Clone, Copy, Debug)]
enum TestEventKind {
    BlockStored,
    BlockRemoved,
}

#[test]
fn test_deserialize_sglang_cache_salt() {
    for salt in [None, Some(""), Some("tenant-a")] {
        let mut event = serde_json::json!(["BlockStored", [-123], null, [10, 11], 2, null, "GPU"]);
        if let Some(salt) = salt {
            event
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!({"cache_salt": salt}));
        }
        let raw: RawKvEvent = from_slice(&to_vec(&event).unwrap()).unwrap();
        let RawKvEvent::BlockStored {
            cache_namespace,
            lora_name,
            ..
        } = raw
        else {
            panic!("expected BlockStored");
        };
        assert_eq!(
            cache_namespace.as_deref(),
            salt.filter(|salt| !salt.is_empty())
        );
        assert_eq!(lora_name, None);
    }

    for metadata in [
        serde_json::json!({}),
        serde_json::json!({"cache_salt": 123}),
    ] {
        let event = serde_json::json!([
            "BlockStored",
            [-123],
            null,
            [10, 11],
            2,
            null,
            "GPU",
            metadata
        ]);
        assert!(from_slice::<RawKvEvent>(&to_vec(&event).unwrap()).is_err());
    }
}

#[test]
fn test_deserialize_bigram_block_stored() {
    let raw_event = (
        "BlockStored",
        vec![BlockHashValue::Unsigned(11), BlockHashValue::Unsigned(12)],
        Option::<BlockHashValue>::None,
        vec![(10u32, 11u32), (11, 12), (12, 13), (13, 14)],
        2usize,
        Option::<u64>::None,
        Option::<String>::None,
        Option::<String>::None,
    );
    let named_event = serde_json::json!({
        "type": "BlockStored", "block_hashes": [11, 12],
        "token_ids": [[10, 11], [11, 12], [12, 13], [13, 14]], "block_size": 2,
    });
    for encoded in [
        to_vec(&raw_event).unwrap(),
        to_vec_named(&named_event).unwrap(),
    ] {
        let event: RawKvEvent = from_slice(&encoded).unwrap();
        match event {
            RawKvEvent::BlockStored {
                token_ids,
                block_size,
                lookahead_tokens,
                ..
            } => {
                assert_eq!(token_ids, vec![10, 11, 12, 13, 14]);
                assert_eq!(block_size, 2);
                assert_eq!(lookahead_tokens, Some(1));
            }
            other => panic!("expected BlockStored, got {other:?}"),
        }
    }
}

/// A vLLM store of blocks [10,11] and [12,13], as vLLM's named map encodes it,
/// with `fields` added or replaced.
fn vllm_store(fields: serde_json::Value) -> RawKvEvent {
    let mut event = serde_json::json!({
        "type": "BlockStored",
        "block_hashes": [11, 12],
        "parent_block_hash": null,
        "token_ids": [10, 11, 12, 13],
        "block_size": 2,
    });
    let serde_json::Value::Object(fields) = fields else {
        panic!("fields must be a map");
    };
    event.as_object_mut().unwrap().extend(fields);
    serde_json::from_value(event).unwrap()
}

fn stored_window(fields: serde_json::Value) -> (Vec<u32>, Option<u32>) {
    match vllm_store(fields) {
        RawKvEvent::BlockStored {
            token_ids,
            lookahead_tokens,
            ..
        } => (token_ids, lookahead_tokens),
        other => panic!("expected BlockStored, got {other:?}"),
    }
}

fn decode_lookahead(lookahead: serde_json::Value) -> (Vec<u32>, Option<u32>) {
    stored_window(serde_json::json!({ "lookahead_token_ids": lookahead }))
}

#[test]
fn lookahead_one_maps_to_eagle_window() {
    // Blocks [10,11] and [12,13]; vLLM hashes them with lookahead 12 and 14.
    let (token_ids, lookahead_tokens) = decode_lookahead(serde_json::json!([[12], [14]]));
    assert_eq!(token_ids, vec![10, 11, 12, 13, 14]);
    assert_eq!(lookahead_tokens, Some(1));
}

#[test]
fn lookahead_of_any_width_extends_the_window() {
    // Block size 2, two blocks. L = 2: block 0 covers [10,11]+[12,13] and block 1
    // covers [12,13]+[14,15].
    let (token_ids, lookahead_tokens) = decode_lookahead(serde_json::json!([[12, 13], [14, 15]]));
    assert_eq!(token_ids, vec![10, 11, 12, 13, 14, 15]);
    assert_eq!(lookahead_tokens, Some(2));

    // L = 3 is wider than a block: block 0's lookahead reaches into the tail.
    let (token_ids, lookahead_tokens) =
        decode_lookahead(serde_json::json!([[12, 13, 14], [14, 15, 16]]));
    assert_eq!(token_ids, vec![10, 11, 12, 13, 14, 15, 16]);
    assert_eq!(lookahead_tokens, Some(3));
}

#[test]
fn lookahead_unsupported_layouts_fall_back_to_plain_hashing() {
    for lookahead in [
        serde_json::json!([[99], [14]]), // not contiguous with the next block
        serde_json::json!([[12]]),       // does not match the block count
        serde_json::json!([[12], [14, 15]]), // widths differ between blocks
        serde_json::json!([[12, 99], [14, 15]]), // wider lookahead disagrees with the next block
        serde_json::json!([[], []]),     // empty lookahead
    ] {
        let (token_ids, lookahead_tokens) = decode_lookahead(lookahead);
        assert_eq!(token_ids, vec![10, 11, 12, 13]);
        assert_eq!(lookahead_tokens, Some(0));
    }
}

#[test]
fn missing_or_null_lookahead_is_unchanged() {
    let (token_ids, lookahead_tokens) = decode_lookahead(serde_json::Value::Null);
    assert_eq!(token_ids, vec![10, 11, 12, 13]);
    assert_eq!(lookahead_tokens, Some(0));
}

/// vLLM 0.35 names each store's spec kind. A sliding-window or Mamba group
/// lists lookahead tokens only for the blocks it keeps (here only the last),
/// while `token_ids` covers every block. Their lookahead is not read; a
/// full-attention store's is.
#[test]
fn only_main_attention_stores_read_their_lookahead() {
    let decode = |kind: &str, block_hashes: serde_json::Value, lookahead: serde_json::Value| {
        stored_window(serde_json::json!({
            "kv_cache_spec_kind": kind,
            "block_hashes": block_hashes,
            "lookahead_token_ids": lookahead,
        }))
    };
    let kept_last = || (serde_json::json!([12]), serde_json::json!([[14]]));
    let kept_both = || (serde_json::json!([11, 12]), serde_json::json!([[12], [14]]));
    for kind in ["sliding_window", "mamba"] {
        for (block_hashes, lookahead) in [kept_last(), kept_both()] {
            assert_eq!(
                decode(kind, block_hashes, lookahead),
                (vec![10, 11, 12, 13], Some(0)),
                "{kind}"
            );
        }
    }
    let (block_hashes, lookahead) = kept_both();
    assert_eq!(
        decode("full_attention", block_hashes, lookahead),
        (vec![10, 11, 12, 13, 14], Some(1))
    );
}

/// The router hashes requests with the lookahead the worker registered, so a
/// store with another lookahead names no block a request can match. It is
/// filtered; a store with the registered lookahead passes.
#[test]
fn store_with_a_different_lookahead_than_registered_is_filtered() {
    let worker = WorkerWithDpRank::new(7, 0);
    let wide = || vllm_store(serde_json::json!({"lookahead_token_ids": [[12, 13], [14, 15]]})); // L = 2
    let plain = || vllm_store(serde_json::json!({})); // L = 0
    let mismatch = Some(ZmqEventFilterReason::LookaheadMismatch);

    let mut registered_two = ZmqEventNormalizer::new(2).with_hash_lookahead_tokens(Some(2));
    assert!(
        registered_two
            .preprocess_with_reason(wide(), worker)
            .is_ok()
    );
    assert_eq!(
        registered_two.preprocess_with_reason(plain(), worker).err(),
        mismatch
    );
    // Every later mismatched store is filtered too, not only the first.
    assert_eq!(
        registered_two.preprocess_with_reason(plain(), worker).err(),
        mismatch
    );
    assert!(
        registered_two
            .preprocess_with_reason(wide(), worker)
            .is_ok()
    );

    let mut registered_plain = ZmqEventNormalizer::new(2).with_hash_lookahead_tokens(Some(0));
    assert!(
        registered_plain
            .preprocess_with_reason(plain(), worker)
            .is_ok()
    );
    assert_eq!(
        registered_plain
            .preprocess_with_reason(wide(), worker)
            .err(),
        mismatch
    );

    // A source that declares no lookahead checks nothing.
    let mut undeclared = ZmqEventNormalizer::new(2);
    assert!(undeclared.preprocess_with_reason(wide(), worker).is_ok());
    assert!(undeclared.preprocess_with_reason(plain(), worker).is_ok());

    assert_eq!(
        ZmqEventFilterReason::LookaheadMismatch.as_label(),
        "lookahead_mismatch"
    );
}

/// vLLM's CPU offload tier stores come in two shapes. Its placeholder
/// names a hash with no tokens, so it has no lookahead to compare and
/// passes. A copy with tokens but no lookahead (LMCache, the simple CPU
/// offload) has plain token hashes the router cannot match, so it is filtered.
#[test]
fn cpu_offload_store_is_checked_only_when_it_carries_tokens() {
    let worker = WorkerWithDpRank::new(7, 0);
    let mut normalizer = ZmqEventNormalizer::new(2).with_hash_lookahead_tokens(Some(2));
    let cpu_store = |token_ids: &[u32], block_size: usize| {
        vllm_store(serde_json::json!({
            "block_hashes": [11],
            "token_ids": token_ids,
            "block_size": block_size,
            "medium": "CPU",
        }))
    };

    assert!(
        normalizer
            .preprocess_with_reason(cpu_store(&[], 0), worker)
            .is_ok()
    );
    assert_eq!(
        normalizer
            .preprocess_with_reason(cpu_store(&[10, 11], 2), worker)
            .err(),
        Some(ZmqEventFilterReason::LookaheadMismatch)
    );
}

#[test]
fn decodes_ownership_on_positional_events() {
    let stored = (
        "BlockStored",
        vec![BlockHashValue::Unsigned(11)],
        Option::<BlockHashValue>::None,
        vec![10u32, 11],
        2usize,
        Option::<u64>::None,
        Some("CPU_PINNED"),
        Option::<String>::None,
        Option::<u8>::None,
        Option::<u32>::None,
        Some("full_attention"),
        Option::<u32>::None,
        Some("LOCAL"),
        Some("kvcr"),
    );
    let stored: RawKvEvent = from_slice(&to_vec(&stored).unwrap()).unwrap();
    assert_eq!(stored.ownership(), Ok(KvEventOwnership::Kvcr));
    assert_eq!(stored.locality(), Some(Locality::Local));

    let cleared: RawKvEvent = from_slice(&to_vec(&("AllBlocksCleared", "kvcr")).unwrap()).unwrap();
    assert_eq!(cleared.ownership(), Ok(KvEventOwnership::Kvcr));
}

#[derive(Serialize)]
struct MapBlockStoredFixture {
    #[serde(rename = "type")]
    event_type: &'static str,
    block_hashes: Vec<BlockHashValue>,
    parent_block_hash: Option<BlockHashValue>,
    token_ids: Vec<u32>,
    block_size: usize,
    medium: Option<String>,
    lora_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_salt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    request_cache_salt: Option<Option<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    extra_keys: Option<Vec<Option<Vec<String>>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    locality: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ownership: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    session_id: Option<&'static str>,
}

impl Default for MapBlockStoredFixture {
    fn default() -> Self {
        Self {
            event_type: "BlockStored",
            block_hashes: vec![BlockHashValue::Unsigned(11)],
            parent_block_hash: None,
            token_ids: vec![10, 11],
            block_size: 2,
            medium: None,
            lora_name: None,
            cache_salt: None,
            request_cache_salt: None,
            extra_keys: None,
            locality: None,
            ownership: None,
            session_id: None,
        }
    }
}

#[derive(Serialize)]
struct MapBlockRemovedFixture {
    #[serde(rename = "type")]
    event_type: &'static str,
    block_hashes: Vec<BlockHashValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    locality: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ownership: Option<&'static str>,
}

#[test]
fn decodes_ownership_on_named_map_events() {
    let encoded = to_vec_named(&MapBlockStoredFixture {
        medium: Some("CPU_PINNED".to_string()),
        locality: Some("LOCAL"),
        ownership: Some("kvcr"),
        ..Default::default()
    })
    .unwrap();
    let event: RawKvEvent = from_slice(&encoded).unwrap();
    assert_eq!(event.ownership(), Ok(KvEventOwnership::Kvcr));
    assert_eq!(event.locality(), Some(Locality::Local));

    let encoded = to_vec_named(&MapBlockRemovedFixture {
        event_type: "BlockRemoved",
        block_hashes: vec![BlockHashValue::Unsigned(11)],
        locality: Some("LOCAL"),
        ownership: Some("kvcr"),
    })
    .unwrap();
    let event: RawKvEvent = from_slice(&encoded).unwrap();
    assert_eq!(event.ownership(), Ok(KvEventOwnership::Kvcr));
    assert_eq!(event.locality(), Some(Locality::Local));
}

#[test]
fn block_stored_session_id_reaches_canonical_router_event() {
    let encoded = to_vec_named(&MapBlockStoredFixture {
        session_id: Some("session-1"),
        ..Default::default()
    })
    .unwrap();
    let raw: RawKvEvent = from_slice(&encoded).unwrap();
    let placement = convert_event(
        raw,
        42,
        2,
        WorkerWithDpRank::new(7, 0),
        &Arc::new(AtomicU32::new(0)),
        None,
        None,
    )
    .unwrap();

    assert_eq!(placement.session_id.as_deref(), Some("session-1"));
    let event = placement.into_router_event().unwrap();
    assert_eq!(event.session_id.as_deref(), Some("session-1"));
}

#[test]
fn missing_block_stored_session_id_remains_absent() {
    let encoded = to_vec_named(&MapBlockStoredFixture::default()).unwrap();
    let raw: RawKvEvent = from_slice(&encoded).unwrap();
    let event = convert_event(
        raw,
        42,
        2,
        WorkerWithDpRank::new(7, 0),
        &Arc::new(AtomicU32::new(0)),
        None,
        None,
    )
    .unwrap()
    .into_router_event()
    .unwrap();

    assert_eq!(event.session_id, None);
}

#[test]
fn test_deserialize_map_block_stored_cache_salt() {
    let encoded = to_vec_named(&MapBlockStoredFixture {
        cache_salt: Some("tenant-a".to_string()),
        ..Default::default()
    })
    .unwrap();
    let event: RawKvEvent = from_slice(&encoded).unwrap();

    let RawKvEvent::BlockStored {
        cache_namespace, ..
    } = event
    else {
        panic!("expected BlockStored");
    };
    assert_eq!(cache_namespace.as_deref(), Some("tenant-a"));
}

#[test]
fn sglang_request_salt_overrides_internal_namespace_by_presence() {
    for (request_cache_salt, expected) in [
        (None, Some("sglang-mm-v1:internal")),
        (Some(None), None),
        (Some(Some("tenant-a")), Some("tenant-a")),
        (Some(Some("")), None),
    ] {
        for lora_name in [None, Some("adapter-a")] {
            let encoded = to_vec_named(&MapBlockStoredFixture {
                cache_salt: Some("sglang-mm-v1:internal".to_string()),
                request_cache_salt: request_cache_salt.map(|salt| salt.map(str::to_owned)),
                lora_name: lora_name.map(str::to_owned),
                ..Default::default()
            })
            .unwrap();
            let raw: RawKvEvent = from_slice(&encoded).unwrap();
            let event = ZmqEventNormalizer::new(2)
                .normalize(raw, 1, WorkerWithDpRank::new(7, 0))
                .unwrap();
            let KvCacheEventData::Stored(stored) = event.event.data else {
                panic!("expected BlockStored");
            };
            let request_hashes = compute_block_hash_for_seq(
                &[10, 11],
                2,
                BlockHashOptions {
                    cache_namespace: expected,
                    lora_name,
                    ..Default::default()
                },
            );
            assert_eq!(stored.blocks[0].tokens_hash, request_hashes[0]);
        }
    }
}

#[test]
fn explicit_unsalted_request_does_not_inherit_a_parent_namespace() {
    for ambiguous_parent in [false, true] {
        let worker = WorkerWithDpRank::new(7, 0);
        let mut normalizer = ZmqEventNormalizer::new(2);
        let decode = |value| from_slice::<RawKvEvent>(&to_vec_named(&value).unwrap()).unwrap();
        let mut parent = serde_json::json!({
            "type": "BlockStored", "block_hashes": [11], "token_ids": [10, 11],
            "block_size": 2, "cache_salt": "sglang-mm-v1:internal"
        });
        normalizer
            .preprocess(decode(parent.clone()), worker)
            .unwrap();
        if ambiguous_parent {
            parent["cache_salt"] = serde_json::json!("another-namespace");
            normalizer.preprocess(decode(parent), worker).unwrap();
        }
        let child = decode(serde_json::json!({
            "type": "BlockStored", "block_hashes": [12], "parent_block_hash": 11,
            "token_ids": [12, 13], "block_size": 2,
            "cache_salt": "sglang-mm-v1:internal", "request_cache_salt": null
        }));
        let event = normalizer.normalize(child, 2, worker).unwrap();
        let KvCacheEventData::Stored(stored) = event.event.data else {
            panic!("expected BlockStored");
        };
        assert_eq!(
            stored.blocks[0].tokens_hash,
            compute_block_hash_for_seq(&[12, 13], 2, BlockHashOptions::default())[0]
        );
    }
}

/// An empty-string `medium` is normalized to absent (like empty `cache_salt`),
/// so an unset medium stays on the device tier and is indexed rather than
/// failing closed as an unknown medium. Covers store and remove.
#[test]
fn test_deserialize_empty_medium_normalizes_to_absent_device() {
    let worker = WorkerWithDpRank::new(3, 0);

    let stored = to_vec_named(&MapBlockStoredFixture {
        medium: Some(String::new()),
        ..Default::default()
    })
    .unwrap();
    let stored: RawKvEvent = from_slice(&stored).unwrap();
    assert_eq!(
        stored.medium(),
        None,
        "empty medium must normalize to absent"
    );
    let placement =
        convert_placement(stored, worker).expect("empty-medium store must be indexed, not dropped");
    assert_eq!(placement.placement.tier, StorageTier::Device);

    let removed = to_vec_named(&MapBlockRemovedFixtureWithMedium {
        event_type: "BlockRemoved",
        block_hashes: vec![BlockHashValue::Unsigned(11)],
        medium: Some(String::new()),
    })
    .unwrap();
    let removed: RawKvEvent = from_slice(&removed).unwrap();
    assert_eq!(
        removed.medium(),
        None,
        "empty medium must normalize to absent"
    );
}

#[derive(Serialize)]
struct MapBlockRemovedFixtureWithMedium {
    #[serde(rename = "type")]
    event_type: &'static str,
    block_hashes: Vec<BlockHashValue>,
    medium: Option<String>,
}

/// The empty-medium normalization must also cover legacy positional (tuple)
/// events: an empty-string `medium` in the sequence slot decodes as absent and
/// stays on the device tier. Covers store and remove.
#[test]
fn test_deserialize_legacy_sequence_empty_medium_normalizes_to_absent_device() {
    let worker = WorkerWithDpRank::new(3, 0);

    let encoded_events = [
        to_vec(&(
            "BlockStored",
            vec![BlockHashValue::Unsigned(11)],
            Option::<BlockHashValue>::None,
            vec![10u32, 11],
            2usize,
            Option::<u64>::None,
            Some(String::new()),
        ))
        .unwrap(),
        to_vec(&(
            "BlockRemoved",
            vec![BlockHashValue::Unsigned(11)],
            Some(String::new()),
        ))
        .unwrap(),
    ];

    for encoded in encoded_events {
        let event: RawKvEvent = from_slice(&encoded).unwrap();
        assert_eq!(
            event.medium(),
            None,
            "empty sequence medium must normalize to absent"
        );
        let placement = convert_placement(event, worker)
            .expect("empty-medium legacy event must be indexed, not dropped");
        assert_eq!(placement.placement.tier, StorageTier::Device);
    }
}

#[test]
fn test_deserialize_extra_keys_cache_namespace_fallback() {
    let mm_hash = "0123456789abcdef00112233445566778899aabbccddeefffedcba9876543210";
    let encoded = to_vec_named(&MapBlockStoredFixture {
        lora_name: Some("adapter-a".to_string()),
        extra_keys: Some(vec![Some(vec![
            "adapter-a".to_string(),
            mm_hash.to_string(),
            "dynamo-cache-salt:tenant-a".to_string(),
        ])]),
        ..Default::default()
    })
    .unwrap();
    let event: RawKvEvent = from_slice(&encoded).unwrap();

    let RawKvEvent::BlockStored {
        cache_namespace, ..
    } = event
    else {
        panic!("expected BlockStored");
    };
    assert_eq!(cache_namespace.as_deref(), Some("tenant-a"));
}

#[test]
fn test_deserialize_hex_cache_namespace_is_not_multimodal() {
    let cache_namespace = "0123456789abcdef00112233445566778899aabbccddeefffedcba9876543210";
    let encoded = to_vec_named(&MapBlockStoredFixture {
        extra_keys: Some(vec![Some(vec![format!(
            "dynamo-cache-salt:{cache_namespace}"
        )])]),
        ..Default::default()
    })
    .unwrap();
    let event: RawKvEvent = from_slice(&encoded).unwrap();

    let RawKvEvent::BlockStored {
        cache_namespace: decoded_namespace,
        block_mm_infos,
        ..
    } = event
    else {
        panic!("expected BlockStored");
    };
    assert_eq!(decoded_namespace.as_deref(), Some(cache_namespace));
    assert!(block_mm_infos.is_none());
}

fn block_stored_sequence(
    group_idx: Option<u32>,
    kv_cache_spec_kind: Option<&'static str>,
) -> Vec<u8> {
    match (group_idx, kv_cache_spec_kind) {
        (Some(group_idx), Some(kv_cache_spec_kind)) => to_vec(&(
            "BlockStored",
            vec![BlockHashValue::Unsigned(11)],
            Option::<BlockHashValue>::None,
            vec![10u32, 11],
            2usize,
            Option::<u64>::None,
            Option::<String>::None,
            Option::<String>::None,
            Option::<u8>::None,
            group_idx,
            kv_cache_spec_kind,
        ))
        .unwrap(),
        (Some(group_idx), None) => to_vec(&(
            "BlockStored",
            vec![BlockHashValue::Unsigned(11)],
            Option::<BlockHashValue>::None,
            vec![10u32, 11],
            2usize,
            Option::<u64>::None,
            Option::<String>::None,
            Option::<String>::None,
            Option::<u8>::None,
            group_idx,
        ))
        .unwrap(),
        (None, Some(kv_cache_spec_kind)) => to_vec(&(
            "BlockStored",
            vec![BlockHashValue::Unsigned(11)],
            Option::<BlockHashValue>::None,
            vec![10u32, 11],
            2usize,
            Option::<u64>::None,
            Option::<String>::None,
            Option::<String>::None,
            Option::<u8>::None,
            Option::<u32>::None,
            kv_cache_spec_kind,
        ))
        .unwrap(),
        (None, None) => to_vec(&(
            "BlockStored",
            vec![BlockHashValue::Unsigned(11)],
            Option::<BlockHashValue>::None,
            vec![10u32, 11],
            2usize,
            Option::<u64>::None,
            Option::<String>::None,
            Option::<String>::None,
        ))
        .unwrap(),
    }
}

fn block_removed_sequence(
    group_idx: Option<u32>,
    kv_cache_spec_kind: Option<&'static str>,
) -> Vec<u8> {
    match (group_idx, kv_cache_spec_kind) {
        (Some(group_idx), Some(kv_cache_spec_kind)) => to_vec(&(
            "BlockRemoved",
            vec![BlockHashValue::Unsigned(11)],
            Option::<String>::None,
            group_idx,
            kv_cache_spec_kind,
        ))
        .unwrap(),
        (Some(group_idx), None) => to_vec(&(
            "BlockRemoved",
            vec![BlockHashValue::Unsigned(11)],
            Option::<String>::None,
            group_idx,
        ))
        .unwrap(),
        (None, Some(kv_cache_spec_kind)) => to_vec(&(
            "BlockRemoved",
            vec![BlockHashValue::Unsigned(11)],
            Option::<String>::None,
            Option::<u32>::None,
            kv_cache_spec_kind,
        ))
        .unwrap(),
        (None, None) => to_vec(&(
            "BlockRemoved",
            vec![BlockHashValue::Unsigned(11)],
            Option::<String>::None,
        ))
        .unwrap(),
    }
}

fn sequence_with_group_idx(event_kind: TestEventKind, group_idx: Option<u32>) -> Vec<u8> {
    match event_kind {
        TestEventKind::BlockStored => block_stored_sequence(group_idx, None),
        TestEventKind::BlockRemoved => block_removed_sequence(group_idx, None),
    }
}

fn sequence_with_cache_spec_kind(
    event_kind: TestEventKind,
    group_idx: Option<u32>,
    kv_cache_spec_kind: &'static str,
) -> Vec<u8> {
    match event_kind {
        TestEventKind::BlockStored => block_stored_sequence(group_idx, Some(kv_cache_spec_kind)),
        TestEventKind::BlockRemoved => block_removed_sequence(group_idx, Some(kv_cache_spec_kind)),
    }
}

fn sequence_with_cache_spec_kind_without_group_idx_slot(
    event_kind: TestEventKind,
    kv_cache_spec_kind: &'static str,
) -> Vec<u8> {
    match event_kind {
        TestEventKind::BlockStored => to_vec(&(
            "BlockStored",
            vec![BlockHashValue::Unsigned(11)],
            Option::<BlockHashValue>::None,
            vec![10u32, 11],
            2usize,
            Option::<u64>::None,
            Option::<String>::None,
            Option::<String>::None,
            Option::<u8>::None,
            kv_cache_spec_kind,
        ))
        .unwrap(),
        TestEventKind::BlockRemoved => to_vec(&(
            "BlockRemoved",
            vec![BlockHashValue::Unsigned(11)],
            Option::<String>::None,
            kv_cache_spec_kind,
        ))
        .unwrap(),
    }
}

fn assert_parsed_event_kind(event: RawKvEvent, expected_kind: TestEventKind) {
    match (event, expected_kind) {
        (RawKvEvent::BlockStored { .. }, TestEventKind::BlockStored)
        | (RawKvEvent::BlockRemoved { .. }, TestEventKind::BlockRemoved) => {}
        (event, expected_kind) => {
            panic!("expected {expected_kind:?}, got {event:?}");
        }
    }
}

fn assert_event_metadata(
    event: &RawKvEvent,
    expected_group_idx: Option<u32>,
    expected_kind: Option<KvCacheSpecKind>,
    expected_sliding_window: Option<u32>,
) {
    let metadata = event.metadata();
    assert_eq!(metadata.group_idx, expected_group_idx);
    assert_eq!(metadata.kv_cache_spec_kind, expected_kind);
    assert_eq!(
        metadata.kv_cache_spec_sliding_window,
        expected_sliding_window
    );
}

#[test]
fn test_deserialize_sequence_accepts_main_group_idx() {
    for event_kind in [TestEventKind::BlockStored, TestEventKind::BlockRemoved] {
        let event: RawKvEvent = from_slice(&sequence_with_group_idx(event_kind, Some(0))).unwrap();

        assert_event_metadata(&event, Some(0), None, None);
        assert_parsed_event_kind(event, event_kind);
    }
}

#[test]
fn test_deserialize_sequence_preserves_non_main_group_idx() {
    for event_kind in [TestEventKind::BlockStored, TestEventKind::BlockRemoved] {
        let event: RawKvEvent = from_slice(&sequence_with_group_idx(event_kind, Some(1))).unwrap();

        assert_event_metadata(&event, Some(1), None, None);
        assert_parsed_event_kind(event, event_kind);
    }
}

#[test]
fn test_deserialize_sequence_accepts_missing_group_idx() {
    for event_kind in [TestEventKind::BlockStored, TestEventKind::BlockRemoved] {
        let event: RawKvEvent = from_slice(&sequence_with_group_idx(event_kind, None)).unwrap();

        assert_event_metadata(&event, None, None, None);
        assert_parsed_event_kind(event, event_kind);
    }
}

#[test]
fn test_deserialize_sequence_accepts_main_attention_kind_with_nonzero_group_idx() {
    for event_kind in [TestEventKind::BlockStored, TestEventKind::BlockRemoved] {
        let event: RawKvEvent = from_slice(&sequence_with_cache_spec_kind(
            event_kind,
            Some(3),
            "full_attention",
        ))
        .unwrap();

        assert_event_metadata(&event, Some(3), Some(KvCacheSpecKind::FullAttention), None);
        assert_parsed_event_kind(event, event_kind);
    }
}

#[test]
fn test_deserialize_sequence_rejects_kind_in_group_idx_slot() {
    for event_kind in [TestEventKind::BlockStored, TestEventKind::BlockRemoved] {
        let encoded =
            sequence_with_cache_spec_kind_without_group_idx_slot(event_kind, "full_attention");

        assert!(from_slice::<RawKvEvent>(&encoded).is_err());
    }
}

#[test]
fn test_deserialize_block_stored_sequence_rejects_positional_block_mm_infos() {
    let block_mm_infos = vec![Some(BlockExtraInfo {
        mm_objects: vec![BlockMmObjectInfo {
            mm_hash: 99,
            offsets: vec![(0, 1)],
        }],
    })];
    let raw_event = (
        "BlockStored",
        vec![BlockHashValue::Unsigned(11)],
        Option::<BlockHashValue>::None,
        vec![10u32, 11],
        2usize,
        Option::<u64>::None,
        Option::<String>::None,
        Option::<String>::None,
        Option::<u8>::None,
        block_mm_infos,
        3u32,
        "full_attention",
    );

    assert!(from_slice::<RawKvEvent>(&to_vec(&raw_event).unwrap()).is_err());
}

#[test]
fn test_deserialize_sequence_rejects_legacy_nil_slot_and_tolerates_future_suffix() {
    // A nil block_mm_infos slot shifts group_idx into the kind slot.
    let stored = (
        "BlockStored",
        vec![BlockHashValue::Unsigned(11)],
        Option::<BlockHashValue>::None,
        vec![10u32, 11],
        2usize,
        Option::<u64>::None,
        Option::<String>::None,
        Option::<String>::None,
        Option::<u8>::None,
        Option::<Vec<Option<BlockExtraInfo>>>::None,
        3u32,
        "full_attention",
        true,
    );
    assert!(from_slice::<RawKvEvent>(&to_vec(&stored).unwrap()).is_err());

    let removed = (
        "BlockRemoved",
        vec![BlockHashValue::Unsigned(11)],
        Option::<String>::None,
        3u32,
        "full_attention",
        Option::<u32>::None,
        Option::<String>::None,
        Option::<String>::None,
        true,
    );
    let event: RawKvEvent = from_slice(&to_vec(&removed).unwrap()).unwrap();
    assert_event_metadata(&event, Some(3), Some(KvCacheSpecKind::FullAttention), None);
}

#[test]
fn test_deserialize_sequence_preserves_non_main_attention_kind_with_group_idx_zero() {
    for event_kind in [TestEventKind::BlockStored, TestEventKind::BlockRemoved] {
        let event: RawKvEvent =
            from_slice(&sequence_with_cache_spec_kind(event_kind, Some(0), "mamba")).unwrap();

        assert_event_metadata(&event, Some(0), Some(KvCacheSpecKind::Mamba), None);
        assert_parsed_event_kind(event, event_kind);
    }
}

#[test]
fn test_normalizer_ignores_non_main_group_idx_without_metadata() {
    let raw_event: RawKvEvent =
        from_slice(&block_removed_sequence(Some(1), None)).expect("valid raw event");
    let mut normalizer = ZmqEventNormalizer::new(2);

    assert_eq!(
        normalizer
            .preprocess_with_reason(raw_event, WorkerWithDpRank::new(3, 0))
            .unwrap_err(),
        ZmqEventFilterReason::UnlearnedGroupIdx
    );
}

#[test]
fn test_normalizer_ignores_map_serialized_non_main_attention_kind() {
    #[derive(serde::Serialize)]
    struct MapBlockStoredEvent {
        #[serde(rename = "type")]
        event_type: &'static str,
        block_hashes: Vec<u64>,
        parent_block_hash: Option<u64>,
        token_ids: Vec<u32>,
        block_size: usize,
        group_idx: Option<u32>,
        kv_cache_spec_kind: Option<&'static str>,
    }

    let event = MapBlockStoredEvent {
        event_type: "BlockStored",
        block_hashes: vec![11],
        parent_block_hash: None,
        token_ids: vec![10, 11],
        block_size: 2,
        group_idx: Some(1),
        kv_cache_spec_kind: Some("mamba"),
    };
    let encoded = rmp_serde::to_vec_named(&(0.0, vec![event], Some(0_i32)))
        .expect("serialize raw event batch");
    let mut batch = decode_event_batch(&encoded).expect("deserialize raw event batch");
    let decoded = batch.events.pop().expect("batch should contain event");
    let mut normalizer = ZmqEventNormalizer::new(2);

    assert_event_metadata(&decoded, Some(1), Some(KvCacheSpecKind::Mamba), None);
    assert_eq!(
        normalizer
            .preprocess_with_reason(decoded, WorkerWithDpRank::new(3, 0))
            .unwrap_err(),
        ZmqEventFilterReason::NonMainAttentionKind
    );
}

#[test]
fn test_normalizer_keeps_map_serialized_mamba_kind() {
    #[derive(serde::Serialize)]
    struct MapBlockStoredEvent {
        #[serde(rename = "type")]
        event_type: &'static str,
        block_hashes: Vec<u64>,
        parent_block_hash: Option<u64>,
        token_ids: Vec<u32>,
        block_size: usize,
        group_idx: Option<u32>,
        kv_cache_spec_kind: Option<&'static str>,
    }

    let event = MapBlockStoredEvent {
        event_type: "BlockStored",
        block_hashes: vec![11],
        parent_block_hash: None,
        token_ids: vec![10, 11],
        block_size: 2,
        group_idx: Some(1),
        kv_cache_spec_kind: Some("mamba"),
    };
    let encoded = rmp_serde::to_vec_named(&(0.0, vec![event], Some(0_i32)))
        .expect("serialize raw event batch");
    let mut batch = decode_event_batch(&encoded).expect("deserialize raw event batch");
    let decoded = batch.events.pop().expect("batch should contain event");
    // The engine has one recurrent group, so its store is a whole checkpoint.
    let mut normalizer = ZmqEventNormalizer::new(2).with_recurrent_groups(Some(vec![1]));

    assert_event_metadata(&decoded, Some(1), Some(KvCacheSpecKind::Mamba), None);
    let worker = WorkerWithDpRank::new(3, 0);
    let kept = normalizer
        .preprocess_with_reason(decoded, worker)
        .expect("a complete recurrent checkpoint is kept");
    let placement = normalizer
        .normalize_preprocessed(kept, 7, worker)
        .expect("converts")
        .placement;
    assert_eq!(
        placement.kv_cache_group,
        Some(KvCacheGroupTag {
            kind: KvCacheGroupKind::RecurrentCheckpoint,
        })
    );
}

fn recurrent_store(group_idx: u32, hashes: &[u64], medium: Option<&str>) -> RawKvEvent {
    RawKvEvent::BlockStored {
        block_hashes: hashes
            .iter()
            .map(|&hash| BlockHashValue::Unsigned(hash))
            .collect(),
        parent_block_hash: None,
        token_ids: Vec::new(),
        block_size: 2,
        medium: medium.map(str::to_string),
        lora_name: None,
        cache_namespace: None,
        request_cache_salt: None,
        block_mm_infos: None,
        lookahead_tokens: None,
        group_idx: Some(group_idx),
        kv_cache_spec_kind: Some(KvCacheSpecKind::Mamba),
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
        session_id: None,
        extra_key_folds: None,
    }
}

fn recurrent_removal(group_idx: u32, hashes: &[u64], medium: Option<&str>) -> RawKvEvent {
    RawKvEvent::BlockRemoved {
        block_hashes: hashes
            .iter()
            .map(|&hash| BlockHashValue::Unsigned(hash))
            .collect(),
        medium: medium.map(str::to_string),
        group_idx: Some(group_idx),
        kv_cache_spec_kind: Some(KvCacheSpecKind::Mamba),
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
    }
}

/// Hashes of the tagged event a recurrent group's event turns into, or the
/// reason it was filtered.
fn checkpoint_change(
    normalizer: &mut ZmqEventNormalizer,
    raw: RawKvEvent,
    worker: WorkerWithDpRank,
) -> Result<(bool, Vec<u64>, StorageTier), ZmqEventFilterReason> {
    let raw = normalizer.preprocess_with_reason(raw, worker)?;
    let event = normalizer
        .normalize_preprocessed(raw, 1, worker)
        .expect("converts");
    assert_eq!(
        event.placement.kv_cache_group,
        Some(KvCacheGroupTag {
            kind: KvCacheGroupKind::RecurrentCheckpoint,
        })
    );
    let tier = event.placement.tier;
    Ok(match event.event.data {
        KvCacheEventData::Stored(data) => (
            true,
            data.blocks.iter().map(|block| block.block_hash.0).collect(),
            tier,
        ),
        KvCacheEventData::Removed(data) => (
            false,
            data.block_hashes.iter().map(|hash| hash.0).collect(),
            tier,
        ),
        KvCacheEventData::Cleared => panic!("a group event is never a clear"),
    })
}

#[test]
fn an_unscoped_store_cannot_complete_a_recurrent_checkpoint() {
    let worker = WorkerWithDpRank::new(3, 0);
    for (medium, tier) in [
        (None, StorageTier::Device),
        (Some("DISK"), StorageTier::Disk),
    ] {
        let mut normalizer = ZmqEventNormalizer::new(2)
            .with_engine_owned_mm_identity(true)
            .with_recurrent_groups(Some(vec![0, 1]));
        let mut store = recurrent_store(0, &[41], medium);
        if let RawKvEvent::BlockStored {
            cache_namespace,
            request_cache_salt,
            ..
        } = &mut store
        {
            *cache_namespace = Some("sglang-mm-v1:engine".into());
            *request_cache_salt = Some(None);
        }
        assert_eq!(
            checkpoint_change(&mut normalizer, store, worker),
            Err(ZmqEventFilterReason::UnscopedMultimodalRequest)
        );
        assert_eq!(
            checkpoint_change(&mut normalizer, recurrent_store(1, &[41], medium), worker),
            Err(ZmqEventFilterReason::CheckpointUnchanged)
        );
        assert_eq!(
            checkpoint_change(&mut normalizer, recurrent_store(0, &[41], medium), worker),
            Ok((true, vec![41], tier))
        );
    }
}

/// The engine reports each recurrent group on its own. One event is published
/// when the last group arrives and one when the first leaves; the others change
/// no checkpoint and are filtered before they take an event id.
#[test]
fn recurrent_groups_are_joined_into_one_event_per_checkpoint() {
    let worker = WorkerWithDpRank::new(3, 0);
    let mut normalizer = ZmqEventNormalizer::new(2).with_recurrent_groups(Some(vec![0, 1, 2]));
    let unchanged = Err(ZmqEventFilterReason::CheckpointUnchanged);

    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_store(0, &[11], None), worker),
        unchanged
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_store(2, &[11], None), worker),
        unchanged
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_store(1, &[11], None), worker),
        Ok((true, vec![11], StorageTier::Device))
    );

    // The first group to leave ends the checkpoint; the rest change nothing.
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_removal(1, &[11], None), worker),
        Ok((false, vec![11], StorageTier::Device))
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_removal(0, &[11], None), worker),
        unchanged
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_removal(1, &[11], None), worker),
        unchanged
    );
    // Groups 0 and 1 come back; group 2 never left.
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_store(0, &[11], None), worker),
        unchanged
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_store(1, &[11], None), worker),
        Ok((true, vec![11], StorageTier::Device))
    );
}

/// One event of a group can name several hashes: only those whose checkpoint
/// changes are published, and the rest of the event is not lost.
#[test]
fn recurrent_join_keeps_only_the_hashes_whose_checkpoint_changed() {
    let worker = WorkerWithDpRank::new(3, 0);
    let mut normalizer = ZmqEventNormalizer::new(2).with_recurrent_groups(Some(vec![4, 9]));

    assert_eq!(
        checkpoint_change(
            &mut normalizer,
            recurrent_store(4, &[11, 12, 13], None),
            worker
        ),
        Err(ZmqEventFilterReason::CheckpointUnchanged)
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_store(9, &[12, 14], None), worker),
        Ok((true, vec![12], StorageTier::Device))
    );
    assert_eq!(
        checkpoint_change(
            &mut normalizer,
            recurrent_store(9, &[11, 12, 13], None),
            worker
        ),
        Ok((true, vec![11, 13], StorageTier::Device))
    );
    // 11 and 12 were complete, 14 never was, 99 is unknown.
    assert_eq!(
        checkpoint_change(
            &mut normalizer,
            recurrent_removal(4, &[11, 12, 14, 99], None),
            worker
        ),
        Ok((false, vec![11, 12], StorageTier::Device))
    );
    assert_eq!(normalizer.recurrent_presence.len(), 4);
    // Group 9 stored hash 12 twice, so it takes two removals to leave it.
    for (group, hashes) in [
        (9, vec![11, 12, 13, 14]),
        (9, vec![12]),
        (4, vec![11, 12, 13, 14]),
    ] {
        let _ = checkpoint_change(
            &mut normalizer,
            recurrent_removal(group, &hashes, None),
            worker,
        );
    }
    assert!(
        normalizer.recurrent_presence.is_empty() && normalizer.recurrent_copies.is_empty(),
        "a hash no group holds is forgotten"
    );
}

/// A declared recurrent group's store is judged by its own block size, apart
/// from the worker's full-block history, which is about the routed attention
/// group.
#[test]
fn recurrent_stores_have_their_own_size_checks_and_leave_the_block_history_alone() {
    let worker = WorkerWithDpRank::new(3, 0);
    let mut normalizer = ZmqEventNormalizer::new(2).with_recurrent_groups(Some(vec![0, 1]));
    let sized = |block_size: usize| {
        let mut store = recurrent_store(0, &[11], None);
        let RawKvEvent::BlockStored {
            block_size: size, ..
        } = &mut store
        else {
            unreachable!()
        };
        *size = block_size;
        store
    };

    // No block geometry: the placeholder of a publisher without
    // self-describing offload events.
    assert_eq!(
        normalizer.preprocess_with_reason(sized(0), worker).err(),
        Some(ZmqEventFilterReason::RecurrentPlaceholder)
    );
    // Another size than the indexer's block names no checkpoint, whether or
    // not the worker has stored a full attention block yet.
    for block_size in [1, 4] {
        assert_eq!(
            normalizer
                .preprocess_with_reason(sized(block_size), worker)
                .err(),
            Some(ZmqEventFilterReason::RecurrentBlockSize)
        );
    }
    // A full recurrent store does not prove the worker's attention block
    // size.
    assert_eq!(
        normalizer.preprocess_with_reason(sized(2), worker).err(),
        Some(ZmqEventFilterReason::CheckpointUnchanged)
    );
    assert!(normalizer.full_block_workers.is_empty());
    assert_eq!(
        ZmqEventFilterReason::RecurrentPlaceholder.as_label(),
        "recurrent_placeholder"
    );
    assert_eq!(
        ZmqEventFilterReason::RecurrentBlockSize.as_label(),
        "recurrent_block_size"
    );
}

/// vLLM can cache one hash in several physical blocks: two cold requests that
/// reach the same checkpoint each store it. It reports a removal for every
/// block it evicts, so the checkpoint ends with the last copy of a group, not
/// the first.
#[test]
fn recurrent_join_counts_the_stores_of_a_group() {
    let worker = WorkerWithDpRank::new(3, 0);
    let mut normalizer = ZmqEventNormalizer::new(2).with_recurrent_groups(Some(vec![0, 1]));
    let unchanged = Err(ZmqEventFilterReason::CheckpointUnchanged);

    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_store(0, &[11], None), worker),
        unchanged
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_store(1, &[11], None), worker),
        Ok((true, vec![11], StorageTier::Device))
    );
    // The second request stores both groups again: nothing new to publish.
    for group in [0, 1] {
        assert_eq!(
            checkpoint_change(&mut normalizer, recurrent_store(group, &[11], None), worker),
            unchanged
        );
    }
    // The spare copy is evicted. The engine still holds the checkpoint.
    for group in [0, 1] {
        assert_eq!(
            checkpoint_change(
                &mut normalizer,
                recurrent_removal(group, &[11], None),
                worker
            ),
            unchanged
        );
    }
    assert!(normalizer.recurrent_copies.is_empty());
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_removal(0, &[11], None), worker),
        Ok((false, vec![11], StorageTier::Device))
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_removal(1, &[11], None), worker),
        unchanged
    );
    assert!(normalizer.recurrent_presence.is_empty());

    // Copies are counted per tier, and a clear forgets them with the rest.
    for medium in [None, Some("CPU"), None] {
        for group in [0, 1] {
            let _ = checkpoint_change(
                &mut normalizer,
                recurrent_store(group, &[12], medium),
                worker,
            );
        }
    }
    assert_eq!(normalizer.recurrent_copies.len(), 2);
    assert_eq!(
        checkpoint_change(
            &mut normalizer,
            recurrent_removal(0, &[12], Some("CPU")),
            worker
        ),
        Ok((false, vec![12], StorageTier::HostPinned)),
        "host memory held one copy"
    );
    assert!(
        normalizer
            .preprocess(
                RawKvEvent::AllBlocksCleared {
                    ownership: None,
                    medium: None,
                    locality: None,
                },
                worker
            )
            .is_some()
    );
    assert!(normalizer.recurrent_presence.is_empty() && normalizer.recurrent_copies.is_empty());
}

/// A source with idempotent stores reports one removal however often it
/// stored a block, so the first removal of a group ends the checkpoint.
#[test]
fn recurrent_join_is_set_like_for_idempotent_stores() {
    let worker = WorkerWithDpRank::new(3, 0);
    let mut normalizer = ZmqEventNormalizer::new(2)
        .with_recurrent_groups(Some(vec![0, 1]))
        .with_idempotent_stores(true);
    for _ in 0..2 {
        for group in [0, 1] {
            let _ = checkpoint_change(&mut normalizer, recurrent_store(group, &[11], None), worker);
        }
    }
    assert!(normalizer.recurrent_copies.is_empty());
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_removal(1, &[11], None), worker),
        Ok((false, vec![11], StorageTier::Device))
    );
}

/// A checkpoint is complete in a tier only when every group is resident in
/// that tier, and workers and ranks do not complete each other's checkpoints.
#[test]
fn recurrent_join_is_per_tier_and_per_worker() {
    let worker = WorkerWithDpRank::new(3, 0);
    let other_rank = WorkerWithDpRank::new(3, 1);
    let mut normalizer = ZmqEventNormalizer::new(2).with_recurrent_groups(Some(vec![0, 1]));
    let unchanged = Err(ZmqEventFilterReason::CheckpointUnchanged);

    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_store(0, &[11], None), worker),
        unchanged
    );
    assert_eq!(
        checkpoint_change(
            &mut normalizer,
            recurrent_store(1, &[11], Some("CPU")),
            worker
        ),
        unchanged,
        "one group on the device and one in host memory is not a checkpoint"
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_store(1, &[11], None), other_rank),
        unchanged
    );
    assert_eq!(
        checkpoint_change(
            &mut normalizer,
            recurrent_store(0, &[11], Some("CPU")),
            worker
        ),
        Ok((true, vec![11], StorageTier::HostPinned))
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_store(1, &[11], None), worker),
        Ok((true, vec![11], StorageTier::Device))
    );
    // Leaving the device does not end the host-memory checkpoint.
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_removal(0, &[11], None), worker),
        Ok((false, vec![11], StorageTier::Device))
    );
    assert_eq!(
        checkpoint_change(
            &mut normalizer,
            recurrent_removal(0, &[11], Some("CPU")),
            worker
        ),
        Ok((false, vec![11], StorageTier::HostPinned))
    );
}

/// A clear is published untagged and drops the worker's checkpoints
/// downstream, so the groups must start over here as well. Otherwise the next
/// store of a group that "was already there" would publish nothing, for good.
#[test]
fn all_blocks_cleared_restarts_the_recurrent_join_for_that_worker() {
    let worker = WorkerWithDpRank::new(3, 0);
    let other = WorkerWithDpRank::new(4, 0);
    let mut normalizer = ZmqEventNormalizer::new(2).with_recurrent_groups(Some(vec![0, 1]));
    for target in [worker, other] {
        for group in [0, 1] {
            let _ = checkpoint_change(&mut normalizer, recurrent_store(group, &[11], None), target);
        }
    }
    assert!(
        normalizer
            .preprocess(
                RawKvEvent::AllBlocksCleared {
                    ownership: None,
                    medium: None,
                    locality: None,
                },
                worker
            )
            .is_some()
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_store(1, &[11], None), worker),
        Err(ZmqEventFilterReason::CheckpointUnchanged),
        "group 0 is gone with the clear"
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_store(0, &[11], None), worker),
        Ok((true, vec![11], StorageTier::Device))
    );
    // The other worker kept its checkpoint.
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_removal(0, &[11], None), other),
        Ok((false, vec![11], StorageTier::Device))
    );
}

#[test]
fn test_normalizer_metadata_is_dp_rank_scoped() {
    let store: RawKvEvent = from_slice(&sequence_with_cache_spec_kind(
        TestEventKind::BlockStored,
        Some(3),
        "full_attention",
    ))
    .expect("valid store event");
    let same_rank_remove: RawKvEvent =
        from_slice(&block_removed_sequence(Some(3), None)).expect("valid same-rank remove event");
    let different_rank_remove: RawKvEvent = from_slice(&block_removed_sequence(Some(3), None))
        .expect("valid different-rank remove event");
    let mut normalizer = ZmqEventNormalizer::new(2);

    assert!(
        normalizer
            .preprocess(store, WorkerWithDpRank::new(7, 0))
            .is_some()
    );
    assert!(
        normalizer
            .preprocess(same_rank_remove, WorkerWithDpRank::new(7, 0))
            .is_some()
    );
    assert!(
        normalizer
            .preprocess(different_rank_remove, WorkerWithDpRank::new(7, 1))
            .is_none()
    );
}

#[test]
fn test_normalizer_does_not_learn_metadata_from_remove_events() {
    let metadata_remove: RawKvEvent = from_slice(&sequence_with_cache_spec_kind(
        TestEventKind::BlockRemoved,
        Some(3),
        "full_attention",
    ))
    .expect("valid metadata remove event");
    let bare_remove: RawKvEvent =
        from_slice(&block_removed_sequence(Some(3), None)).expect("valid bare remove event");
    let mut normalizer = ZmqEventNormalizer::new(2);
    let worker = WorkerWithDpRank::new(7, 0);

    assert!(normalizer.preprocess(metadata_remove, worker).is_some());
    assert!(normalizer.preprocess(bare_remove, worker).is_none());
}

#[test]
fn test_normalizer_propagates_cache_namespace_from_parent() {
    let worker = WorkerWithDpRank::new(7, 0);
    let mut normalizer = ZmqEventNormalizer::new(2);
    let parent = RawKvEvent::BlockStored {
        block_hashes: vec![BlockHashValue::Unsigned(1)],
        parent_block_hash: None,
        token_ids: vec![10, 11],
        block_size: 2,
        medium: None,
        lora_name: None,
        cache_namespace: Some("tenant-a".to_string()),
        request_cache_salt: None,
        block_mm_infos: None,
        lookahead_tokens: Some(0),
        group_idx: None,
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
        session_id: None,
        extra_key_folds: None,
    };
    let child = RawKvEvent::BlockStored {
        block_hashes: vec![BlockHashValue::Unsigned(2)],
        parent_block_hash: Some(BlockHashValue::Unsigned(1)),
        token_ids: vec![12, 13],
        block_size: 2,
        medium: None,
        lora_name: None,
        cache_namespace: None,
        request_cache_salt: None,
        block_mm_infos: None,
        lookahead_tokens: Some(0),
        group_idx: None,
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
        session_id: None,
        extra_key_folds: None,
    };

    assert!(normalizer.preprocess(parent, worker).is_some());
    let child = normalizer.preprocess(child, worker).unwrap();

    let CacheNamespaceState::Namespaced(parent_namespace) =
        &normalizer.cache_namespaces[&(worker, 1)]
    else {
        panic!("expected namespaced parent");
    };
    let CacheNamespaceState::Namespaced(child_namespace) =
        &normalizer.cache_namespaces[&(worker, 2)]
    else {
        panic!("expected namespaced child");
    };
    assert!(Arc::ptr_eq(parent_namespace, child_namespace));

    let RawKvEvent::BlockStored {
        cache_namespace, ..
    } = child
    else {
        panic!("expected BlockStored");
    };
    assert_eq!(cache_namespace.as_deref(), Some("tenant-a"));
}

#[test]
fn test_normalizer_shares_cache_namespace_across_blocks() {
    let worker = WorkerWithDpRank::new(7, 0);
    let mut normalizer = ZmqEventNormalizer::new(2);
    let event = RawKvEvent::BlockStored {
        block_hashes: vec![BlockHashValue::Unsigned(1), BlockHashValue::Unsigned(2)],
        parent_block_hash: None,
        token_ids: vec![10, 11, 12, 13],
        block_size: 2,
        medium: None,
        lora_name: None,
        cache_namespace: Some("tenant-a".to_string()),
        request_cache_salt: None,
        block_mm_infos: None,
        lookahead_tokens: Some(0),
        group_idx: None,
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
        session_id: None,
        extra_key_folds: None,
    };

    assert!(normalizer.preprocess(event, worker).is_some());

    let CacheNamespaceState::Namespaced(first) = &normalizer.cache_namespaces[&(worker, 1)] else {
        panic!("expected first block namespace");
    };
    let CacheNamespaceState::Namespaced(second) = &normalizer.cache_namespaces[&(worker, 2)] else {
        panic!("expected second block namespace");
    };
    assert!(Arc::ptr_eq(first, second));
}

#[test]
fn test_normalizer_rejects_ambiguous_parent_cache_namespace() {
    let worker = WorkerWithDpRank::new(7, 0);
    let mut normalizer = ZmqEventNormalizer::new(2);
    let stored =
        |cache_namespace: Option<&str>, block_hashes, parent_block_hash| RawKvEvent::BlockStored {
            block_hashes,
            parent_block_hash,
            token_ids: vec![10, 11],
            block_size: 2,
            medium: None,
            lora_name: None,
            cache_namespace: cache_namespace.map(str::to_owned),
            request_cache_salt: None,
            block_mm_infos: None,
            lookahead_tokens: Some(0),
            group_idx: None,
            kv_cache_spec_kind: None,
            kv_cache_spec_sliding_window: None,
            locality: None,
            ownership: None,
            session_id: None,
            extra_key_folds: None,
        };

    let parent_a = stored(Some("tenant-a"), vec![BlockHashValue::Unsigned(1)], None);
    let parent_b = stored(Some("tenant-b"), vec![BlockHashValue::Unsigned(1)], None);
    let child = stored(
        None,
        vec![BlockHashValue::Unsigned(2)],
        Some(BlockHashValue::Unsigned(1)),
    );

    assert!(normalizer.preprocess(parent_a, worker).is_some());
    assert!(normalizer.preprocess(parent_b, worker).is_some());
    assert_eq!(
        normalizer
            .preprocess_with_reason(child, worker)
            .expect_err("ambiguous parent must be rejected"),
        ZmqEventFilterReason::AmbiguousCacheNamespace
    );
}

#[test]
fn test_normalizer_treats_empty_namespace_as_absent() {
    let worker = WorkerWithDpRank::new(7, 0);
    let mut normalizer = ZmqEventNormalizer::new(2);
    let parent = RawKvEvent::BlockStored {
        block_hashes: vec![BlockHashValue::Unsigned(1)],
        parent_block_hash: None,
        token_ids: vec![10, 11],
        block_size: 2,
        medium: None,
        lora_name: None,
        cache_namespace: Some("tenant-a".to_string()),
        request_cache_salt: None,
        block_mm_infos: None,
        lookahead_tokens: Some(0),
        group_idx: None,
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
        session_id: None,
        extra_key_folds: None,
    };
    let child = RawKvEvent::BlockStored {
        block_hashes: vec![BlockHashValue::Unsigned(2)],
        parent_block_hash: Some(BlockHashValue::Unsigned(1)),
        token_ids: vec![12, 13],
        block_size: 2,
        medium: None,
        lora_name: None,
        cache_namespace: Some(String::new()),
        request_cache_salt: None,
        block_mm_infos: None,
        lookahead_tokens: Some(0),
        group_idx: None,
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
        session_id: None,
        extra_key_folds: None,
    };

    assert!(normalizer.preprocess(parent, worker).is_some());
    let child = normalizer.preprocess(child, worker).unwrap();
    let RawKvEvent::BlockStored {
        cache_namespace, ..
    } = child
    else {
        panic!("expected BlockStored");
    };
    assert_eq!(cache_namespace.as_deref(), Some("tenant-a"));
}

#[test]
fn test_mamba_events_do_not_touch_attention_cache_namespaces() {
    let worker = WorkerWithDpRank::new(3, 0);
    let mut normalizer = ZmqEventNormalizer::new(2).with_recurrent_groups(Some(vec![1]));
    // Attention store in a namespace, then a Mamba store and removal at the
    // same positional hash: the attention namespace state must be unchanged.
    let attention = RawKvEvent::BlockStored {
        block_hashes: vec![BlockHashValue::Unsigned(21)],
        parent_block_hash: None,
        token_ids: vec![10, 11],
        block_size: 2,
        medium: None,
        lora_name: None,
        cache_namespace: Some("tenant-a".to_string()),
        request_cache_salt: None,
        block_mm_infos: None,
        lookahead_tokens: None,
        group_idx: Some(0),
        kv_cache_spec_kind: Some(KvCacheSpecKind::FullAttention),
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
        session_id: None,
        extra_key_folds: None,
    };
    assert!(normalizer.preprocess(attention, worker).is_some());
    let before = normalizer.cache_namespaces.clone();

    let mamba_store = RawKvEvent::BlockStored {
        block_hashes: vec![BlockHashValue::Unsigned(21)],
        parent_block_hash: None,
        token_ids: vec![10, 11],
        block_size: 2,
        medium: None,
        lora_name: None,
        cache_namespace: Some(String::new()),
        request_cache_salt: None,
        block_mm_infos: None,
        lookahead_tokens: None,
        group_idx: Some(1),
        kv_cache_spec_kind: Some(KvCacheSpecKind::Mamba),
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
        session_id: None,
        extra_key_folds: None,
    };
    let kept = normalizer.preprocess(mamba_store, worker).expect("kept");
    let RawKvEvent::BlockStored {
        cache_namespace, ..
    } = &kept
    else {
        panic!("expected BlockStored");
    };
    assert_eq!(
        cache_namespace, &None,
        "empty namespace is still normalised"
    );
    assert_eq!(normalizer.cache_namespaces, before);

    assert!(
        normalizer
            .preprocess(recurrent_removal(1, &[21], None), worker)
            .is_some()
    );
    assert_eq!(normalizer.cache_namespaces, before);
}

#[test]
fn test_normalizer_tags_mamba_group_store_and_learned_removal() {
    let raw_event: RawKvEvent = from_slice(&sequence_with_cache_spec_kind(
        TestEventKind::BlockStored,
        Some(0),
        "mamba",
    ))
    .expect("valid raw event");
    let remove: RawKvEvent =
        from_slice(&block_removed_sequence(Some(0), None)).expect("valid remove event");
    let mut normalizer = ZmqEventNormalizer::new(2).with_recurrent_groups(Some(vec![0]));
    let worker = WorkerWithDpRank::new(3, 0);
    let tag = Some(KvCacheGroupTag {
        kind: KvCacheGroupKind::RecurrentCheckpoint,
    });

    let stored = normalizer.preprocess(raw_event, worker).expect("kept");
    let stored = normalizer
        .normalize_preprocessed(stored, 1, worker)
        .expect("converts");
    assert_eq!(stored.placement.kv_cache_group, tag);
    assert_eq!(
        stored.into_router_event().unwrap().kv_cache_group,
        tag,
        "the tag must survive into the RouterEvent"
    );

    // The removal carries only group_idx; the kind was learned from the store.
    let removed = normalizer.preprocess(remove, worker).expect("kept");
    let removed = normalizer
        .normalize_preprocessed(removed, 2, worker)
        .expect("converts");
    assert_eq!(removed.placement.kv_cache_group, tag);
}

#[test]
fn test_normalizer_ignores_non_main_attention_kind_with_group_idx_zero() {
    let raw_event: RawKvEvent = from_slice(&sequence_with_cache_spec_kind(
        TestEventKind::BlockStored,
        Some(0),
        "mamba",
    ))
    .expect("valid raw event");
    let remove: RawKvEvent =
        from_slice(&block_removed_sequence(Some(0), None)).expect("valid remove event");
    let mut normalizer = ZmqEventNormalizer::new(2);
    let worker = WorkerWithDpRank::new(3, 0);

    assert!(normalizer.preprocess(raw_event, worker).is_none());
    assert!(normalizer.preprocess(remove, worker).is_none());
}

#[test]
fn test_normalizer_ignores_sliding_window_group_with_group_idx_zero() {
    let raw_event: RawKvEvent = from_slice(&sequence_with_cache_spec_kind(
        TestEventKind::BlockStored,
        Some(0),
        "sliding_window",
    ))
    .expect("valid raw event");
    let remove: RawKvEvent =
        from_slice(&block_removed_sequence(Some(0), None)).expect("valid remove event");
    let mut normalizer = ZmqEventNormalizer::new(2).with_recurrent_groups(Some(vec![0, 1, 2]));
    let worker = WorkerWithDpRank::new(3, 0);

    assert!(normalizer.preprocess(raw_event, worker).is_none());
    assert!(normalizer.preprocess(remove, worker).is_none());
}

#[test]
fn test_convert_event_bigram_emits_eagle_windows() {
    let raw_event = RawKvEvent::BlockStored {
        block_hashes: vec![BlockHashValue::Unsigned(21), BlockHashValue::Unsigned(22)],
        parent_block_hash: None,
        token_ids: vec![10, 11, 12, 13, 14],
        block_size: 2,
        medium: None,
        lora_name: None,
        cache_namespace: None,
        request_cache_salt: None,
        block_mm_infos: None,
        lookahead_tokens: Some(1),
        group_idx: None,
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
        session_id: None,
        extra_key_folds: None,
    };
    let warning_count = Arc::new(AtomicU32::new(0));
    let placement_event = convert_event(
        raw_event,
        7,
        2,
        WorkerWithDpRank::new(3, 0),
        &warning_count,
        None,
        None,
    );

    match placement_event.unwrap().event.data {
        KvCacheEventData::Stored(store_data) => {
            assert_eq!(store_data.blocks.len(), 2);
            assert_eq!(
                store_data.blocks[0].block_hash,
                ExternalSequenceBlockHash(21)
            );
            assert_eq!(
                store_data.blocks[1].block_hash,
                ExternalSequenceBlockHash(22)
            );

            let expected_first = compute_block_hash_for_seq(
                &[10, 11, 12],
                2,
                BlockHashOptions {
                    lookahead_tokens: Some(1),
                    ..Default::default()
                },
            );
            let expected_second = compute_block_hash_for_seq(
                &[12, 13, 14],
                2,
                BlockHashOptions {
                    lookahead_tokens: Some(1),
                    ..Default::default()
                },
            );

            assert_eq!(store_data.blocks[0].tokens_hash, expected_first[0]);
            assert_eq!(store_data.blocks[1].tokens_hash, expected_second[0]);
        }
        _ => panic!("expected Stored event"),
    }
}

struct CpuBlockStoredFixture<'a> {
    block_hashes: &'a [u64],
    token_ids: &'a [u32],
    block_size: usize,
    parent_block_hash: Option<u64>,
}

fn cpu_block_stored(fixture: CpuBlockStoredFixture<'_>) -> RawKvEvent {
    RawKvEvent::BlockStored {
        block_hashes: fixture
            .block_hashes
            .iter()
            .copied()
            .map(BlockHashValue::Unsigned)
            .collect(),
        parent_block_hash: fixture.parent_block_hash.map(BlockHashValue::Unsigned),
        token_ids: fixture.token_ids.to_vec(),
        block_size: fixture.block_size,
        medium: Some("CPU".to_string()),
        lora_name: None,
        cache_namespace: None,
        request_cache_salt: None,
        block_mm_infos: None,
        lookahead_tokens: None,
        group_idx: None,
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
        session_id: None,
        extra_key_folds: None,
    }
}

#[test]
fn cpu_event_with_placeholder_payload_is_dropped_safely() {
    let raw = cpu_block_stored(CpuBlockStoredFixture {
        block_hashes: &[201, 202, 203],
        token_ids: &[],
        block_size: 0,
        parent_block_hash: None,
    });
    let warning_count = Arc::new(AtomicU32::new(0));
    let placement = convert_event(
        raw,
        42,
        16,
        WorkerWithDpRank::new(7, 0),
        &warning_count,
        None,
        None,
    )
    .unwrap();

    assert_eq!(placement.placement.tier, StorageTier::HostPinned);
    match placement.event.data {
        KvCacheEventData::Stored(store_data) => {
            assert!(store_data.parent_hash.is_none());
            assert!(store_data.blocks.is_empty());
        }
        _ => panic!("expected Stored event"),
    }
    assert!(warning_count.load(Ordering::Relaxed) >= 1);
}

#[test]
fn cpu_event_with_full_payload_is_indexable() {
    let raw = cpu_block_stored(CpuBlockStoredFixture {
        block_hashes: &[201, 202],
        token_ids: &[10, 11, 12, 13, 14, 15, 16, 17],
        block_size: 4,
        parent_block_hash: Some(200),
    });
    let warning_count = Arc::new(AtomicU32::new(0));
    let placement = convert_event(
        raw,
        43,
        4,
        WorkerWithDpRank::new(7, 0),
        &warning_count,
        None,
        None,
    )
    .unwrap();

    assert_eq!(placement.placement.tier, StorageTier::HostPinned);
    match placement.event.data {
        KvCacheEventData::Stored(store_data) => {
            assert_eq!(store_data.parent_hash, Some(ExternalSequenceBlockHash(200)));
            assert_eq!(store_data.blocks.len(), 2);
            assert_eq!(
                store_data.blocks[0].block_hash,
                ExternalSequenceBlockHash(201)
            );
            assert_eq!(
                store_data.blocks[1].block_hash,
                ExternalSequenceBlockHash(202)
            );
        }
        _ => panic!("expected Stored event"),
    }
    assert_eq!(warning_count.load(Ordering::Relaxed), 0);
}

// ---- partial-tail block filtering (vLLM --prefix-match-unit) ----

fn gpu_block_stored(block_hashes: &[u64], token_ids: &[u32], block_size: usize) -> RawKvEvent {
    RawKvEvent::BlockStored {
        block_hashes: block_hashes
            .iter()
            .copied()
            .map(BlockHashValue::Unsigned)
            .collect(),
        parent_block_hash: None,
        token_ids: token_ids.to_vec(),
        block_size,
        medium: None,
        lora_name: None,
        cache_namespace: None,
        request_cache_salt: None,
        block_mm_infos: None,
        lookahead_tokens: None,
        group_idx: None,
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
        session_id: None,
        extra_key_folds: None,
    }
}

/// vLLM with `--prefix-match-unit` below the block size publishes full blocks
/// at the block size and the trailing partial block at the hash-unit size.
/// Once a worker has published a full block, the undersized event is a partial
/// tail and is filtered with its own reason instead of reaching conversion,
/// where it would trigger the block-size-mismatch warning.
#[test]
fn partial_tail_block_is_filtered_after_a_full_block_from_the_same_worker() {
    let mut normalizer = ZmqEventNormalizer::new(4);
    let worker = WorkerWithDpRank::new(7, 0);

    let full = gpu_block_stored(&[1], &[10, 11, 12, 13], 4);
    assert!(normalizer.preprocess_with_reason(full, worker).is_ok());

    let partial_tail = gpu_block_stored(&[2], &[14, 15], 2);
    assert_eq!(
        normalizer
            .preprocess_with_reason(partial_tail, worker)
            .err(),
        Some(ZmqEventFilterReason::PartialBlock)
    );

    let next_full = gpu_block_stored(&[3], &[16, 17, 18, 19], 4);
    assert!(normalizer.preprocess_with_reason(next_full, worker).is_ok());
}

/// An undersized block from a worker that has never published a full block is
/// not a partial tail: it may be a real block-size misconfiguration, so it still
/// reaches conversion and the existing warning fires.
#[test]
fn undersized_block_before_any_full_block_still_reaches_conversion_and_warns() {
    let mut normalizer = ZmqEventNormalizer::new(4);
    let worker = WorkerWithDpRank::new(7, 0);

    let undersized = gpu_block_stored(&[2], &[14, 15], 2);
    let raw = normalizer
        .preprocess_with_reason(undersized, worker)
        .expect("first undersized block must not be filtered as a partial tail");

    let warning_count = Arc::new(AtomicU32::new(0));
    let placement = convert_event(raw, 1, 4, worker, &warning_count, None, None).unwrap();
    match placement.event.data {
        KvCacheEventData::Stored(store_data) => assert!(store_data.blocks.is_empty()),
        other => panic!("expected Stored event, got {other:?}"),
    }
    assert_eq!(warning_count.load(Ordering::Relaxed), 1);
}

/// The full-block proof is per worker: another worker's undersized event is not
/// filtered just because a different worker has published full blocks.
#[test]
fn partial_tail_filter_is_tracked_per_worker() {
    let mut normalizer = ZmqEventNormalizer::new(4);
    let proven = WorkerWithDpRank::new(7, 0);
    let unproven = WorkerWithDpRank::new(8, 0);

    let full = gpu_block_stored(&[1], &[10, 11, 12, 13], 4);
    assert!(normalizer.preprocess_with_reason(full, proven).is_ok());

    let undersized = gpu_block_stored(&[2], &[14, 15], 2);
    assert!(
        normalizer
            .preprocess_with_reason(undersized, unproven)
            .is_ok()
    );
}

/// A full-size block from a group the router filters out (here a Mamba state
/// group) must not count as proof of the worker's block size: a later undersized
/// main-attention block still has to reach conversion and warn.
#[test]
fn filtered_group_does_not_prove_block_size_for_partial_tail_filter() {
    let mut normalizer = ZmqEventNormalizer::new(4);
    let worker = WorkerWithDpRank::new(7, 0);

    let mut full_non_main = gpu_block_stored(&[1], &[10, 11, 12, 13], 4);
    if let RawKvEvent::BlockStored {
        kv_cache_spec_kind,
        group_idx,
        ..
    } = &mut full_non_main
    {
        *kv_cache_spec_kind = Some(KvCacheSpecKind::Mamba);
        *group_idx = Some(1);
    }
    assert_eq!(
        normalizer
            .preprocess_with_reason(full_non_main, worker)
            .err(),
        Some(ZmqEventFilterReason::NonMainAttentionKind)
    );

    let undersized = gpu_block_stored(&[2], &[14, 15], 2);
    assert!(
        normalizer
            .preprocess_with_reason(undersized, worker)
            .is_ok()
    );
}

/// `AllBlocksCleared` resets the worker's full-block history, so an engine
/// that comes back with a different block size is not silently filtered.
#[test]
fn all_blocks_cleared_resets_partial_tail_filter_history() {
    let mut normalizer = ZmqEventNormalizer::new(4);
    let worker = WorkerWithDpRank::new(7, 0);

    let full = gpu_block_stored(&[1], &[10, 11, 12, 13], 4);
    assert!(normalizer.preprocess_with_reason(full, worker).is_ok());

    let cleared = RawKvEvent::AllBlocksCleared {
        ownership: None,
        medium: None,
        locality: None,
    };
    assert!(normalizer.preprocess_with_reason(cleared, worker).is_ok());

    let undersized = gpu_block_stored(&[2], &[14, 15], 2);
    assert!(
        normalizer
            .preprocess_with_reason(undersized, worker)
            .is_ok()
    );
}

// ---- locality decode + storage-tier gating (this PR) ----

/// LOCAL/REMOTE decode to their variants, any other string folds into
/// `Unknown`, and an absent field stays `None`. Store and remove behave
/// symmetrically.
#[test]
fn test_deserialize_map_block_events_locality_symmetrically() {
    for (wire_value, expected) in [
        (Some("LOCAL"), Some(Locality::Local)),
        (Some("REMOTE"), Some(Locality::Remote)),
        (Some("FUTURE_VALUE"), Some(Locality::Unknown)),
        (None, None),
    ] {
        let encoded_events = [
            to_vec_named(&MapBlockStoredFixture {
                locality: wire_value,
                ..Default::default()
            })
            .unwrap(),
            to_vec_named(&MapBlockRemovedFixture {
                event_type: "BlockRemoved",
                block_hashes: vec![BlockHashValue::Unsigned(11)],
                locality: wire_value,
                ownership: None,
            })
            .unwrap(),
        ];

        for encoded in encoded_events {
            let event: RawKvEvent = from_slice(&encoded).unwrap();
            let locality = match event {
                RawKvEvent::BlockStored { locality, .. }
                | RawKvEvent::BlockRemoved { locality, .. } => locality,
                other => panic!("expected block event, got {other:?}"),
            };
            assert_eq!(locality, expected);
        }
    }
}

/// Legacy positional (tuple) events predate the locality field, so they must
/// decode with `locality == None` (byte-compat lock).
#[test]
fn test_deserialize_legacy_sequences_have_unspecified_locality() {
    for event_kind in [TestEventKind::BlockStored, TestEventKind::BlockRemoved] {
        let event: RawKvEvent = from_slice(&sequence_with_group_idx(event_kind, None)).unwrap();
        let locality = match event {
            RawKvEvent::BlockStored { locality, .. }
            | RawKvEvent::BlockRemoved { locality, .. } => locality,
            other => panic!("expected block event, got {other:?}"),
        };
        assert_eq!(locality, None);
    }
}

/// An explicit msgpack nil `locality` must behave exactly like an absent field
/// (`None`), so nil-carrying events stay fail-open-to-local downstream.
#[test]
fn test_deserialize_map_block_events_nil_locality_as_absent() {
    #[derive(Serialize)]
    struct NilLocalityBlockStored {
        #[serde(rename = "type")]
        event_type: &'static str,
        block_hashes: Vec<BlockHashValue>,
        parent_block_hash: Option<BlockHashValue>,
        token_ids: Vec<u32>,
        block_size: usize,
        // No `skip_serializing_if`: `None` encodes an explicit msgpack nil.
        locality: Option<&'static str>,
    }

    let encoded = to_vec_named(&NilLocalityBlockStored {
        event_type: "BlockStored",
        block_hashes: vec![BlockHashValue::Unsigned(11)],
        parent_block_hash: None,
        token_ids: vec![10, 11],
        block_size: 2,
        locality: None,
    })
    .unwrap();

    let event: RawKvEvent = from_slice(&encoded).unwrap();
    let RawKvEvent::BlockStored { locality, .. } = event else {
        panic!("expected BlockStored");
    };
    assert_eq!(
        locality, None,
        "explicit nil must behave exactly like an absent field"
    );
}

fn raw_placement_event(
    event_kind: TestEventKind,
    medium: Option<&str>,
    locality: Option<Locality>,
) -> RawKvEvent {
    match event_kind {
        TestEventKind::BlockStored => RawKvEvent::BlockStored {
            block_hashes: vec![BlockHashValue::Unsigned(1)],
            parent_block_hash: None,
            token_ids: vec![10, 11],
            block_size: 2,
            medium: medium.map(str::to_owned),
            lora_name: None,
            cache_namespace: None,
            request_cache_salt: None,
            block_mm_infos: None,
            lookahead_tokens: Some(0),
            group_idx: None,
            kv_cache_spec_kind: None,
            kv_cache_spec_sliding_window: None,
            locality,
            ownership: None,
            session_id: None,
            extra_key_folds: None,
        },
        TestEventKind::BlockRemoved => RawKvEvent::BlockRemoved {
            block_hashes: vec![BlockHashValue::Unsigned(1)],
            medium: medium.map(str::to_owned),
            group_idx: None,
            kv_cache_spec_kind: None,
            kv_cache_spec_sliding_window: None,
            locality,
            ownership: None,
        },
    }
}

fn convert_placement(event: RawKvEvent, worker: WorkerWithDpRank) -> Option<PlacementEvent> {
    convert_event(
        event,
        1,
        2,
        worker,
        &Arc::new(AtomicU32::new(0)),
        None,
        None,
    )
}

/// Absent/LOCAL locality keeps events worker-local at their medium's tier
/// (STORAGE routes to Disk, this PR's core fix); REMOTE or any unknown locality
/// fails closed to a dropped event for both store and remove.
#[test]
fn test_convert_event_gates_on_locality_and_storage_tier() {
    let worker = WorkerWithDpRank::new(3, 1);

    let accepted = [
        (None, None, StorageTier::Device),
        (Some("GPU"), None, StorageTier::Device),
        (Some("CPU"), None, StorageTier::HostPinned),
        (Some("STORAGE"), None, StorageTier::Disk),
        (Some("STORAGE"), Some(Locality::Local), StorageTier::Disk),
        (Some("CPU"), Some(Locality::Local), StorageTier::HostPinned),
    ];
    let dropped = [
        (Some("STORAGE"), Some(Locality::Remote)),
        (Some("STORAGE"), Some(Locality::Unknown)),
        (Some("GPU"), Some(Locality::Remote)),
        (Some("GPU"), Some(Locality::Unknown)),
    ];

    for event_kind in [TestEventKind::BlockStored, TestEventKind::BlockRemoved] {
        for (medium, locality, expected_tier) in accepted {
            let raw = raw_placement_event(event_kind, medium, locality);
            let placement = convert_placement(raw, worker)
                .expect("local/unspecified events must produce a placement");
            assert_eq!(placement.placement.tier, expected_tier, "medium={medium:?}");
            assert_eq!(
                placement.placement.owner,
                PlacementOwner::LocalWorker(worker),
                "medium={medium:?} locality={locality:?} must stay worker-local"
            );
        }
        for (medium, locality) in dropped {
            let raw = raw_placement_event(event_kind, medium, locality);
            assert!(
                convert_placement(raw, worker).is_none(),
                "medium={medium:?} locality={locality:?} must be dropped"
            );
        }
    }
}

/// Non-local events must be classified as filtered in `preprocess_with_reason`
/// (so the listener never burns an event id on them). The gate runs before the
/// lower-tier bypass, so it fires for every tier — Disk/External (which would
/// otherwise bypass) and Device (GPU) alike.
#[test]
fn test_preprocess_rejects_non_local_locality_for_every_tier() {
    let worker = WorkerWithDpRank::new(3, 0);

    let rejected = [
        (Some("STORAGE"), Locality::Remote),
        (Some("STORAGE"), Locality::Unknown),
        (Some("GPU"), Locality::Remote),
        (None, Locality::Remote),
    ];
    for event_kind in [TestEventKind::BlockStored, TestEventKind::BlockRemoved] {
        for (medium, locality) in rejected {
            let mut normalizer = ZmqEventNormalizer::new(2);
            let raw = raw_placement_event(event_kind, medium, Some(locality));
            assert_eq!(
                normalizer.preprocess_with_reason(raw, worker).unwrap_err(),
                ZmqEventFilterReason::NonLocalLocality,
                "medium={medium:?} locality={locality:?} must filter as non-local"
            );
        }
    }

    // LOCAL / absent locality still pass preprocess (STORAGE takes the bypass).
    for locality in [Some(Locality::Local), None] {
        let mut normalizer = ZmqEventNormalizer::new(2);
        let raw = raw_placement_event(TestEventKind::BlockStored, Some("STORAGE"), locality);
        assert!(
            normalizer.preprocess_with_reason(raw, worker).is_ok(),
            "STORAGE locality={locality:?} must pass preprocess"
        );
    }
}

/// Unrecognized media must be classified as filtered in `preprocess_with_reason`
/// (reason `UnknownMedium`), so the listener records an intentional filter rather
/// than accepting the event, burning a next_event_id, and dropping it only in
/// conversion — an id gap the event processor misreads as an engine drop. This is
/// the same trap the locality gate avoids. Recognized tiers are never filtered
/// here: Device/HostPinned stay on the normalizer path and Disk/External bypass.
#[test]
fn test_preprocess_rejects_unknown_medium() {
    let worker = WorkerWithDpRank::new(3, 0);

    for event_kind in [TestEventKind::BlockStored, TestEventKind::BlockRemoved] {
        // vLLM's Mooncake store connector reports its own puts as "cpu".
        for medium in ["FS", "OBJ", "XYZ", "cpu"] {
            let mut normalizer = ZmqEventNormalizer::new(2);
            let raw = raw_placement_event(event_kind, Some(medium), Some(Locality::Local));
            assert_eq!(
                normalizer.preprocess_with_reason(raw, worker).unwrap_err(),
                ZmqEventFilterReason::UnknownMedium,
                "medium={medium} must filter as unknown_medium"
            );
        }
    }

    // Recognized media are never rejected as unknown: GPU/CPU stay on the
    // normalizer path and STORAGE takes the lower-tier bypass.
    for medium in ["GPU", "CPU", "STORAGE"] {
        let mut normalizer = ZmqEventNormalizer::new(2);
        let raw = raw_placement_event(
            TestEventKind::BlockStored,
            Some(medium),
            Some(Locality::Local),
        );
        assert!(
            normalizer.preprocess_with_reason(raw, worker).is_ok(),
            "recognized medium={medium} must pass preprocess"
        );
    }
}

/// Mixed-case locality (`"local"`, `"Remote"`) is not UPPERCASE, so it folds to
/// `Unknown` and the event is dropped — it never decodes to a local placement.
#[test]
fn test_deserialize_mixed_case_locality_is_unknown_and_dropped() {
    let worker = WorkerWithDpRank::new(3, 0);
    for wire_value in ["local", "Remote", "GLOBAL"] {
        let encoded = to_vec_named(&MapBlockStoredFixture {
            medium: Some("STORAGE".to_string()),
            locality: Some(wire_value),
            ..Default::default()
        })
        .unwrap();
        let event: RawKvEvent = from_slice(&encoded).unwrap();
        let RawKvEvent::BlockStored { locality, .. } = &event else {
            panic!("expected BlockStored");
        };
        assert_eq!(
            *locality,
            Some(Locality::Unknown),
            "`{wire_value}` must fold to Unknown"
        );
        assert!(
            convert_placement(event, worker).is_none(),
            "`{wire_value}` locality must be dropped"
        );
    }
}

/// A placeholder STORAGE store (block_size=0, empty tokens) still resolves to
/// the Disk tier but yields an empty block list — a harmless index no-op — via
/// the existing block-size validation in `create_stored_blocks`.
#[test]
fn test_storage_placeholder_store_is_indexed_as_disk_noop() {
    let raw = RawKvEvent::BlockStored {
        block_hashes: vec![BlockHashValue::Unsigned(301)],
        parent_block_hash: None,
        token_ids: vec![],
        block_size: 0,
        medium: Some("STORAGE".to_string()),
        lora_name: None,
        cache_namespace: None,
        request_cache_salt: None,
        block_mm_infos: None,
        lookahead_tokens: None,
        group_idx: None,
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
        session_id: None,
        extra_key_folds: None,
    };
    let warning_count = Arc::new(AtomicU32::new(0));
    let placement = convert_event(
        raw,
        44,
        16,
        WorkerWithDpRank::new(7, 0),
        &warning_count,
        None,
        None,
    )
    .expect("placeholder STORAGE store still produces a placement");

    assert_eq!(placement.placement.tier, StorageTier::Disk);
    assert_eq!(
        placement.placement.owner,
        PlacementOwner::LocalWorker(WorkerWithDpRank::new(7, 0))
    );
    match placement.event.data {
        KvCacheEventData::Stored(store_data) => assert!(store_data.blocks.is_empty()),
        _ => panic!("expected Stored event"),
    }
    assert!(warning_count.load(Ordering::Relaxed) >= 1);
}

fn namespaced_block_stored(
    block_hash: u64,
    parent_block_hash: Option<u64>,
    cache_namespace: Option<&str>,
    medium: &str,
) -> RawKvEvent {
    RawKvEvent::BlockStored {
        block_hashes: vec![BlockHashValue::Unsigned(block_hash)],
        parent_block_hash: parent_block_hash.map(BlockHashValue::Unsigned),
        token_ids: vec![10, 11],
        block_size: 2,
        medium: Some(medium.to_string()),
        lora_name: None,
        cache_namespace: cache_namespace.map(str::to_owned),
        request_cache_salt: None,
        block_mm_infos: None,
        lookahead_tokens: Some(0),
        group_idx: None,
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
        session_id: None,
        extra_key_folds: None,
    }
}

/// A lower-tier STORAGE event must not mutate normalizer state: it may not flip
/// a Namespaced GPU hash to Ambiguous, and a salted GPU chain continuation must
/// keep inheriting the parent namespace. This is the device-only preprocess
/// guard (§2.5) — the scenario called out in the original review.
#[test]
fn test_lower_tier_events_do_not_pollute_cache_namespace_state() {
    let worker = WorkerWithDpRank::new(7, 0);
    let mut normalizer = ZmqEventNormalizer::new(2);

    let salted_gpu = namespaced_block_stored(1, None, Some("tenant-a"), "GPU");
    assert!(normalizer.preprocess(salted_gpu, worker).is_some());

    // A STORAGE event reusing the same hash must skip the normalizer entirely.
    let storage_same_hash = namespaced_block_stored(1, None, None, "STORAGE");
    assert!(normalizer.preprocess(storage_same_hash, worker).is_some());
    assert!(matches!(
        &normalizer.cache_namespaces[&(worker, 1)],
        CacheNamespaceState::Namespaced(ns) if ns.as_ref() == "tenant-a"
    ));

    // The salted chain continuation still inherits the parent namespace.
    let gpu_child = namespaced_block_stored(2, Some(1), None, "GPU");
    let child = normalizer
        .preprocess(gpu_child, worker)
        .expect("STORAGE event must not make the parent ambiguous");
    let RawKvEvent::BlockStored {
        cache_namespace, ..
    } = child
    else {
        panic!("expected BlockStored");
    };
    assert_eq!(cache_namespace.as_deref(), Some("tenant-a"));
}

#[test]
fn sglang_internal_media_namespace_is_filtered_on_every_framework_tier() {
    let worker = WorkerWithDpRank::new(7, 0);
    let internal = "sglang-mm-v1:test";
    let former_frontend_scope = format!("dynamo-sglang-mm-v1:{}", "a".repeat(64));
    for (medium, tier) in [
        ("GPU", StorageTier::Device),
        ("CPU", StorageTier::HostPinned),
        ("STORAGE", StorageTier::Disk),
        ("EXTERNAL", StorageTier::External),
    ] {
        for (engine_salt, request_salt, accepted) in [
            (internal, None, false),
            (internal, Some("tenant-a"), false),
            (internal, Some(former_frontend_scope.as_str()), false),
            (internal, Some(internal), true),
            ("tenant-a", Some("tenant-a"), true),
        ] {
            let wire = serde_json::json!({
                "type": "BlockStored", "block_hashes": [101],
                "parent_block_hash": null, "token_ids": [1, 2], "block_size": 2,
                "medium": medium, "cache_salt": engine_salt,
                "request_cache_salt": request_salt,
            });
            let raw: RawKvEvent = from_slice(&to_vec_named(&wire).unwrap()).unwrap();
            let mut normalizer = ZmqEventNormalizer::new(2)
                .with_engine_owned_mm_identity(true)
                .with_mm_request_cache_scope(true);
            let result = normalizer.preprocess_with_reason(raw, worker);
            if accepted {
                let placement = normalizer
                    .normalize_preprocessed(result.unwrap(), 1, worker)
                    .unwrap();
                assert_eq!(placement.placement.tier, tier);
                assert!(
                    matches!(placement.event.data, KvCacheEventData::Stored(ref store) if !store.blocks.is_empty())
                );
            } else {
                assert!(
                    matches!(result, Err(ZmqEventFilterReason::UnscopedMultimodalRequest)),
                    "{medium} {request_salt:?}"
                );
            }
        }
    }
}

/// Unrecognized media (e.g. vLLM 0.26.0 `FS` / `OBJ`, or any future string) must
/// be dropped in conversion, never silently indexed on the device (G1) primary
/// tree — for both store and remove, and regardless of locality.
#[test]
fn test_convert_event_rejects_unknown_medium_instead_of_defaulting_to_device() {
    let worker = WorkerWithDpRank::new(3, 0);
    for event_kind in [TestEventKind::BlockStored, TestEventKind::BlockRemoved] {
        for medium in ["FS", "OBJ", "XYZ"] {
            for locality in [None, Some(Locality::Local)] {
                let raw = raw_placement_event(event_kind, Some(medium), locality);
                assert!(
                    convert_placement(raw, worker).is_none(),
                    "unrecognized medium {medium} must be dropped (locality {locality:?})"
                );
            }
        }
    }
}

/// Unrecognized media (vLLM 0.26.0 `FS` / `OBJ`) fail closed in preprocess, so
/// they never reach — let alone mutate — the salted-namespace state: a salted GPU
/// hash stays `Namespaced` and later salted GPU children keep inheriting it.
#[test]
fn test_unrecognized_media_do_not_pollute_cache_namespace_state() {
    let worker = WorkerWithDpRank::new(7, 0);
    let mut normalizer = ZmqEventNormalizer::new(2);

    let salted_gpu = namespaced_block_stored(1, None, Some("tenant-a"), "GPU");
    assert!(normalizer.preprocess(salted_gpu, worker).is_some());

    // An FS event reusing the same hash fails closed before any namespace work.
    let fs_same_hash = namespaced_block_stored(1, None, None, "FS");
    assert_eq!(
        normalizer
            .preprocess_with_reason(fs_same_hash, worker)
            .unwrap_err(),
        ZmqEventFilterReason::UnknownMedium
    );
    assert!(matches!(
        &normalizer.cache_namespaces[&(worker, 1)],
        CacheNamespaceState::Namespaced(ns) if ns.as_ref() == "tenant-a"
    ));

    // The salted chain continuation still inherits the parent namespace.
    let gpu_child = namespaced_block_stored(2, Some(1), None, "GPU");
    let child = normalizer
        .preprocess(gpu_child, worker)
        .expect("unrecognized-media event must not make the parent ambiguous");
    let RawKvEvent::BlockStored {
        cache_namespace, ..
    } = child
    else {
        panic!("expected BlockStored");
    };
    assert_eq!(cache_namespace.as_deref(), Some("tenant-a"));
}

/// A removal names only its group. The declared group list classifies it as
/// recurrent even before any store taught the group's kind, so it never
/// reaches the attention index; with no checkpoint to end, it is filtered.
#[test]
fn declared_mamba_group_zero_removal_before_first_store_is_not_an_attention_removal() {
    let remove: RawKvEvent = from_slice(&block_removed_sequence(Some(0), None)).unwrap();
    let worker = WorkerWithDpRank::new(7, 0);
    let mut normalizer = ZmqEventNormalizer::new(2).with_recurrent_groups(Some(vec![0, 1, 2]));
    assert_eq!(
        normalizer.preprocess_with_reason(remove, worker).err(),
        Some(ZmqEventFilterReason::CheckpointUnchanged)
    );
}

/// An unlearned group 0 falls back to main attention only on a normalizer
/// with no declared recurrent groups, as before the declaration existed.
/// With a declaration, a group it does not name is still learned from its
/// first store, so a removal ahead of that store is filtered.
#[test]
fn an_unlearned_group_zero_removal_is_admitted_only_without_a_declaration() {
    let worker = WorkerWithDpRank::new(7, 0);
    let removal = || -> RawKvEvent { from_slice(&block_removed_sequence(Some(0), None)).unwrap() };

    let mut undeclared = ZmqEventNormalizer::new(2);
    assert!(undeclared.preprocess_with_reason(removal(), worker).is_ok());

    let mut declared = ZmqEventNormalizer::new(2).with_recurrent_groups(Some(vec![1, 2]));
    assert_eq!(
        declared.preprocess_with_reason(removal(), worker).err(),
        Some(ZmqEventFilterReason::UnlearnedGroupIdx)
    );
}

#[test]
fn default_mode_filters_recurrent_groups_on_every_medium() {
    let worker = WorkerWithDpRank::new(7, 0);
    for medium in ["GPU", "STORAGE"] {
        let mut normalizer = ZmqEventNormalizer::new(4);
        for (payload, reason) in [
            (
                serde_json::json!({"type":"BlockStored", "block_hashes":[11], "token_ids":[], "block_size":4, "medium":medium, "group_idx":0, "kv_cache_spec_kind":"mamba"}),
                ZmqEventFilterReason::NonMainAttentionKind,
            ),
            (
                serde_json::json!({"type":"BlockRemoved", "block_hashes":[11], "medium":medium, "group_idx":0}),
                ZmqEventFilterReason::NonMainAttentionGroup,
            ),
        ] {
            let raw: RawKvEvent = from_slice(&rmp_serde::to_vec_named(&payload).unwrap()).unwrap();
            assert_eq!(
                normalizer.preprocess_with_reason(raw, worker).unwrap_err(),
                reason,
                "{medium}"
            );
        }
    }
    // On a medium the router does not know, a recurrent event is counted
    // under the label every other event gets there.
    let mut normalizer = ZmqEventNormalizer::new(4);
    let payload = serde_json::json!({"type":"BlockStored", "block_hashes":[11], "token_ids":[], "block_size":4, "medium":"FS", "group_idx":0, "kv_cache_spec_kind":"mamba"});
    let raw: RawKvEvent = from_slice(&rmp_serde::to_vec_named(&payload).unwrap()).unwrap();
    assert_eq!(
        normalizer.preprocess_with_reason(raw, worker).unwrap_err(),
        ZmqEventFilterReason::UnknownMedium
    );
}

/// A recurrent store that names its own parent, or repeats a hash, is
/// filtered with a reason of its own. The listener takes an event id only for
/// an event that passes this step, so the store leaves no id gap. A
/// well-formed store of the same hash still reaches the join.
#[test]
fn malformed_checkpoint_store_is_filtered_before_it_takes_an_event_id() {
    let worker = WorkerWithDpRank::new(7, 0);
    let mut normalizer = ZmqEventNormalizer::new(2).with_recurrent_groups(Some(vec![0]));
    let payload = serde_json::json!({"type":"BlockStored", "block_hashes":[11], "parent_block_hash":11, "token_ids":[], "block_size":2, "group_idx":0, "kv_cache_spec_kind":"mamba"});
    let own_parent: RawKvEvent = from_slice(&rmp_serde::to_vec_named(&payload).unwrap()).unwrap();
    for malformed in [own_parent, recurrent_store(0, &[11, 12, 11], None)] {
        assert_eq!(
            normalizer.preprocess_with_reason(malformed, worker).err(),
            Some(ZmqEventFilterReason::RecurrentDuplicateHash)
        );
    }
    assert_eq!(
        ZmqEventFilterReason::RecurrentDuplicateHash.as_label(),
        "recurrent_duplicate_hash"
    );
    // The malformed stores left no group resident, so the first well-formed
    // store of the one declared group completes the checkpoint.
    assert!(normalizer.recurrent_presence.is_empty());
    let event = normalizer
        .normalize(recurrent_store(0, &[11], None), 77, worker)
        .unwrap();
    assert_eq!(event.event.event_id, 77);
    let KvCacheEventData::Stored(data) = &event.event.data else {
        panic!("a well-formed store completes the checkpoint");
    };
    assert_eq!(data.blocks.len(), 1);
}

/// vLLM's CPU offload tier publishes a HostPinned placeholder with the same hash,
/// no parent and no salt (ai-dynamo/dynamo#18052). It is a lower-tier copy of
/// the salted GPU block, so the salted chain must keep inheriting the namespace.
#[test]
fn test_host_pinned_unsalted_copy_keeps_cache_namespace() {
    let worker = WorkerWithDpRank::new(7, 0);
    let mut normalizer = ZmqEventNormalizer::new(2);

    let salted_gpu = namespaced_block_stored(1, None, Some("tenant-a"), "GPU");
    assert!(normalizer.preprocess(salted_gpu, worker).is_some());

    let mut cpu_placeholder = namespaced_block_stored(1, None, None, "CPU");
    if let RawKvEvent::BlockStored { token_ids, .. } = &mut cpu_placeholder {
        token_ids.clear();
    }
    let cpu_placeholder = normalizer
        .preprocess(cpu_placeholder, worker)
        .expect("CPU placeholder must still be applied");
    let RawKvEvent::BlockStored {
        cache_namespace, ..
    } = cpu_placeholder
    else {
        panic!("expected BlockStored");
    };
    assert_eq!(cache_namespace, None);
    assert!(matches!(
        &normalizer.cache_namespaces[&(worker, 1)],
        CacheNamespaceState::Namespaced(ns) if ns.as_ref() == "tenant-a"
    ));

    let gpu_child = namespaced_block_stored(2, Some(1), None, "GPU");
    let child = normalizer
        .preprocess(gpu_child, worker)
        .expect("CPU copy must not make the salted parent ambiguous");
    let RawKvEvent::BlockStored {
        cache_namespace, ..
    } = child
    else {
        panic!("expected BlockStored");
    };
    assert_eq!(cache_namespace.as_deref(), Some("tenant-a"));
}

/// Evicting the CPU copy must not drop the namespace the resident GPU block owns.
#[test]
fn test_host_pinned_removal_keeps_cache_namespace() {
    let worker = WorkerWithDpRank::new(7, 0);
    let mut normalizer = ZmqEventNormalizer::new(2);

    let salted_gpu = namespaced_block_stored(1, None, Some("tenant-a"), "GPU");
    assert!(normalizer.preprocess(salted_gpu, worker).is_some());
    let cpu_copy = namespaced_block_stored(1, None, None, "CPU");
    assert!(normalizer.preprocess(cpu_copy, worker).is_some());

    let cpu_eviction = RawKvEvent::BlockRemoved {
        block_hashes: vec![BlockHashValue::Unsigned(1)],
        medium: Some("CPU".to_string()),
        group_idx: None,
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
    };
    assert!(normalizer.preprocess(cpu_eviction, worker).is_some());

    let gpu_child = namespaced_block_stored(2, Some(1), None, "GPU");
    let child = normalizer
        .preprocess(gpu_child, worker)
        .expect("salted GPU parent is still resident");
    let RawKvEvent::BlockStored {
        cache_namespace, ..
    } = child
    else {
        panic!("expected BlockStored");
    };
    assert_eq!(cache_namespace.as_deref(), Some("tenant-a"));
}

/// A salted KVCR HostPinned store inserts into the cache-owner normalizer's
/// map. Its own removal must clear that entry. The HostPinned skip is only
/// for framework CPU offload copies of a device block.
#[test]
fn test_kvcr_host_pinned_removal_clears_cache_namespace() {
    let worker = WorkerWithDpRank::new(7, 0);
    let mut normalizer = ZmqEventNormalizer::new(2);

    let mut salted = namespaced_block_stored(1, None, Some("tenant-a"), "CPU");
    if let RawKvEvent::BlockStored { ownership, .. } = &mut salted {
        *ownership = Some("kvcr".to_string());
    }
    assert!(
        normalizer
            .preprocess_residency_with_reason(salted, worker)
            .is_ok()
    );
    assert!(matches!(
        &normalizer.cache_namespaces[&(worker, 1)],
        CacheNamespaceState::Namespaced(ns) if ns.as_ref() == "tenant-a"
    ));

    let kvcr_eviction = RawKvEvent::BlockRemoved {
        block_hashes: vec![BlockHashValue::Unsigned(1)],
        medium: Some("CPU".to_string()),
        group_idx: None,
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: Some("kvcr".to_string()),
    };
    assert!(
        normalizer
            .preprocess_residency_with_reason(kvcr_eviction, worker)
            .is_ok()
    );
    assert!(!normalizer.cache_namespaces.contains_key(&(worker, 1)));

    let mut child = namespaced_block_stored(2, Some(1), None, "CPU");
    if let RawKvEvent::BlockStored { ownership, .. } = &mut child {
        *ownership = Some("kvcr".to_string());
    }
    let child = normalizer
        .preprocess_residency_with_reason(child, worker)
        .expect("KVCR removal must drop the salted parent entry");
    let RawKvEvent::BlockStored {
        cache_namespace, ..
    } = child
    else {
        panic!("expected BlockStored");
    };
    assert_eq!(cache_namespace, None);
}

/// A device-tier store without a salt reusing a salted hash is still ambiguous.
#[test]
fn test_device_unsalted_store_still_marks_cache_namespace_ambiguous() {
    let worker = WorkerWithDpRank::new(7, 0);
    let mut normalizer = ZmqEventNormalizer::new(2);

    let salted_gpu = namespaced_block_stored(1, None, Some("tenant-a"), "GPU");
    assert!(normalizer.preprocess(salted_gpu, worker).is_some());
    let unsalted_gpu = namespaced_block_stored(1, None, None, "GPU");
    assert!(normalizer.preprocess(unsalted_gpu, worker).is_some());

    let gpu_child = namespaced_block_stored(2, Some(1), None, "GPU");
    assert_eq!(
        normalizer
            .preprocess_with_reason(gpu_child, worker)
            .unwrap_err(),
        ZmqEventFilterReason::AmbiguousCacheNamespace
    );
}

#[derive(Serialize)]
struct BinaryKeyStored {
    #[serde(rename = "type")]
    event_type: &'static str,
    block_hashes: Vec<u64>,
    parent_block_hash: Option<u64>,
    token_ids: Vec<u32>,
    block_size: usize,
    extra_keys: Vec<Option<Vec<ByteBuf>>>,
}

fn binary_key_stored(hash: u64, parent: Option<u64>, key: Option<Vec<u8>>) -> BinaryKeyStored {
    BinaryKeyStored {
        event_type: "BlockStored",
        block_hashes: vec![hash],
        parent_block_hash: parent,
        token_ids: vec![0, 0],
        block_size: 2,
        extra_keys: vec![key.map(|key| vec![ByteBuf::from(key)])],
    }
}

// vLLM publishes a prompt-embeds block's key as a raw SHA-256 digest.
fn prompt_embeds_digest() -> Vec<u8> {
    let digest = vec![0xFF_u8; 32];
    assert!(std::str::from_utf8(&digest).is_err());
    digest
}

// A raw key can also be valid UTF-8; on the wire it is still `bin`.
fn utf8_raw_key() -> Vec<u8> {
    let key = vec![b'a'; 32];
    assert!(std::str::from_utf8(&key).is_ok());
    key
}

// Decodes one batch and returns the block hashes each event adds to the index.
fn indexed_block_hashes(events: &[BinaryKeyStored]) -> Vec<Vec<u64>> {
    let payload = to_vec_named(&(0.0_f64, events, Some(0_i32))).unwrap();
    let batch = decode_event_batch(&payload).unwrap();

    let mut normalizer = ZmqEventNormalizer::new(2);
    batch
        .events
        .into_iter()
        .enumerate()
        .map(|(event_id, event)| {
            let placement = normalizer
                .normalize(event, event_id as u64, WorkerWithDpRank::new(7, 0))
                .unwrap();
            match placement.event.data {
                KvCacheEventData::Stored(store) => store
                    .blocks
                    .iter()
                    .map(|block| block.block_hash.0)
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

#[test]
fn binary_extra_key_keeps_block_and_children_out_of_the_index() {
    for key in [prompt_embeds_digest(), utf8_raw_key()] {
        let events = [
            binary_key_stored(11, None, Some(key.clone())),
            binary_key_stored(12, Some(11), None),
            binary_key_stored(21, None, None),
        ];
        assert_eq!(
            indexed_block_hashes(&events),
            vec![vec![], vec![], vec![21]],
            "raw key {key:?}"
        );
    }
}

#[test]
fn binary_extra_key_on_a_later_block_keeps_the_earlier_blocks() {
    // The raw key is on block 1, so the store is cut at token 1 * block_size.
    let store = BinaryKeyStored {
        event_type: "BlockStored",
        block_hashes: vec![11, 12],
        parent_block_hash: None,
        token_ids: vec![0, 0, 0, 0],
        block_size: 2,
        extra_keys: vec![None, Some(vec![ByteBuf::from(prompt_embeds_digest())])],
    };
    assert_eq!(indexed_block_hashes(&[store]), vec![vec![11]]);
}

/// A list of integers from 0 to 255, or an empty list, decodes as a raw `bin`
/// key, so it excludes its block rather than folding it.
#[test]
fn byte_lists_decode_as_raw_keys() {
    for shape in [serde_json::json!([1, 2, 3]), serde_json::json!([])] {
        let bytes = to_vec(&shape).unwrap();
        assert!(
            matches!(from_slice(&bytes).unwrap(), ExtraKeyItem::Bytes(_)),
            "{shape}"
        );
    }
    let wide = to_vec(&serde_json::json!([1, 256])).unwrap();
    assert!(matches!(
        from_slice(&wide).unwrap(),
        ExtraKeyItem::Opaque(_)
    ));
}

/// rmp-serde reads a msgpack extension as a newtype, which decodes as an opaque key.
#[test]
fn msgpack_extensions_decode_as_opaque_keys() {
    // `fixext1` of type 1.
    assert!(matches!(
        from_slice(&[0xd4, 0x01, 0x00]).unwrap(),
        ExtraKeyItem::Opaque(_)
    ));
}

/// vLLM names the tier it reset on a map-form clear.
#[test]
fn all_blocks_cleared_medium_scopes_the_clear_to_one_tier() {
    let worker = WorkerWithDpRank::new(3, 0);
    for (medium, expected) in [
        (Some("GPU"), Some(StorageTier::Device)),
        (Some("CPU"), Some(StorageTier::HostPinned)),
        (None, None),
    ] {
        let mut fields = serde_json::json!({"type": "AllBlocksCleared"});
        if let Some(medium) = medium {
            fields["medium"] = medium.into();
        }
        let raw: RawKvEvent = from_slice(&to_vec_named(&fields).unwrap()).unwrap();
        let event = ZmqEventNormalizer::new(2)
            .normalize(raw, 1, worker)
            .expect("a clear is never filtered");
        assert!(matches!(event.event.data, KvCacheEventData::Cleared));
        assert_eq!(event.placement.tier, StorageTier::Device);
        assert_eq!(event.placement.clear_tier, expected, "medium {medium:?}");
        assert_eq!(
            event.into_router_event_for_worker(3).clear_tier,
            expected,
            "medium {medium:?}"
        );
    }

    let positional: RawKvEvent = from_slice(&to_vec(&("AllBlocksCleared",)).unwrap()).unwrap();
    assert_eq!(positional.clear_tier(), None);
}

/// The Mooncake connector in vllm-project/vllm#75917 resets its store with `medium="cpu"`.
#[test]
fn a_clear_of_an_unindexed_medium_is_filtered_and_keeps_every_tier() {
    let worker = WorkerWithDpRank::new(3, 0);
    for (medium, locality, reason) in [
        ("cpu", None, ZmqEventFilterReason::UnknownMedium),
        ("FS", Some("LOCAL"), ZmqEventFilterReason::UnknownMedium),
        ("FS", Some("REMOTE"), ZmqEventFilterReason::NonLocalLocality),
    ] {
        let mut normalizer = ZmqEventNormalizer::new(2);
        for store_medium in ["GPU", "CPU"] {
            let store = namespaced_block_stored(1, None, Some("ns"), store_medium);
            normalizer.preprocess_with_reason(store, worker).unwrap();
        }
        let mut fields = serde_json::json!({"type": "AllBlocksCleared", "medium": medium});
        if let Some(locality) = locality {
            fields["locality"] = locality.into();
        }
        let raw: RawKvEvent = from_slice(&to_vec_named(&fields).unwrap()).unwrap();
        assert_eq!(
            normalizer.preprocess_with_reason(raw, worker).unwrap_err(),
            reason,
            "medium {medium}, locality {locality:?}"
        );
        assert!(normalizer.cache_namespaces.contains_key(&(worker, 1)));
        assert_eq!(
            normalizer.cache_namespace_tiers[&(worker, 1)].count_ones(),
            2
        );
    }
}

#[test]
fn a_clear_scoped_to_a_medium_elsewhere_is_filtered() {
    let worker = WorkerWithDpRank::new(3, 0);
    for (medium, locality, filtered) in [
        (Some("CPU"), Some("REMOTE"), true),
        (Some("CPU"), Some("somewhere"), true),
        (Some("CPU"), Some("LOCAL"), false),
        (Some("CPU"), None, false),
        (None, Some("REMOTE"), false),
    ] {
        let mut fields = serde_json::json!({"type": "AllBlocksCleared"});
        if let Some(medium) = medium {
            fields["medium"] = medium.into();
        }
        if let Some(locality) = locality {
            fields["locality"] = locality.into();
        }
        let raw: RawKvEvent = from_slice(&to_vec_named(&fields).unwrap()).unwrap();
        let result = ZmqEventNormalizer::new(2).preprocess_with_reason(raw, worker);
        assert_eq!(
            result.err(),
            filtered.then_some(ZmqEventFilterReason::NonLocalLocality),
            "medium {medium:?}, locality {locality:?}"
        );
    }
}

#[test]
fn tier_scoped_clear_restarts_the_recurrent_join_in_that_tier_only() {
    let worker = WorkerWithDpRank::new(3, 0);
    let mut normalizer = ZmqEventNormalizer::new(2).with_recurrent_groups(Some(vec![0, 1]));
    for medium in [None, Some("CPU")] {
        for group in [0, 1] {
            let _ = checkpoint_change(
                &mut normalizer,
                recurrent_store(group, &[11], medium),
                worker,
            );
        }
    }
    assert!(
        normalizer
            .preprocess(
                RawKvEvent::AllBlocksCleared {
                    ownership: None,
                    medium: Some("GPU".to_string()),
                    locality: None,
                },
                worker
            )
            .is_some()
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_store(1, &[11], None), worker),
        Err(ZmqEventFilterReason::CheckpointUnchanged),
        "device group 0 is gone with the clear"
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_store(0, &[11], None), worker),
        Ok((true, vec![11], StorageTier::Device))
    );
    // Host memory kept both groups, so leaving it still ends that checkpoint.
    assert_eq!(
        checkpoint_change(
            &mut normalizer,
            recurrent_removal(0, &[11], Some("CPU")),
            worker
        ),
        Ok((false, vec![11], StorageTier::HostPinned))
    );
}

/// The namespace a child with no salt inherits from block 1, in `medium`.
fn inherited_namespace(
    normalizer: &mut ZmqEventNormalizer,
    worker: WorkerWithDpRank,
    ownership: Option<&str>,
    medium: &str,
) -> Option<String> {
    let child = owned_by(namespaced_block_stored(2, Some(1), None, medium), ownership);
    match normalizer.preprocess_residency_with_reason(child, worker) {
        Ok(RawKvEvent::BlockStored {
            cache_namespace, ..
        }) => cache_namespace,
        other => panic!("expected BlockStored, got {other:?}"),
    }
}

fn owned_by(mut event: RawKvEvent, owner: Option<&str>) -> RawKvEvent {
    if let RawKvEvent::BlockStored { ownership, .. } = &mut event {
        *ownership = owner.map(str::to_string);
    }
    event
}

fn namespace_removal(medium: &str) -> RawKvEvent {
    RawKvEvent::BlockRemoved {
        block_hashes: vec![BlockHashValue::Unsigned(1)],
        medium: Some(medium.to_string()),
        group_idx: None,
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
    }
}

#[test]
fn tier_scoped_clear_keeps_the_namespace_of_a_block_another_tier_holds() {
    let worker = WorkerWithDpRank::new(7, 0);
    // Each store is (medium, salted); the unsalted host store is vLLM's offload copy.
    for (ownership, stores, clear_medium, child_medium, kept) in [
        (None, &[("CPU", true)][..], "GPU", "CPU", true),
        (None, &[("GPU", true), ("CPU", true)], "GPU", "CPU", true),
        (None, &[("GPU", true), ("CPU", false)], "GPU", "CPU", true),
        (None, &[("GPU", true), ("CPU", false)], "CPU", "GPU", true),
        (None, &[("GPU", true)], "CPU", "GPU", true),
        (None, &[("GPU", true)], "GPU", "GPU", false),
        (None, &[("CPU", true)], "CPU", "CPU", false),
        (Some("kvcr"), &[("CPU", true)], "GPU", "CPU", true),
        (Some("kvcr"), &[("CPU", true)], "CPU", "CPU", false),
    ] {
        let case = format!("{ownership:?} stores {stores:?}, clear of {clear_medium}");
        let mut normalizer = ZmqEventNormalizer::new(2);
        let other_worker = WorkerWithDpRank::new(8, 0);
        for (medium, salted) in stores {
            let salt = salted.then_some("tenant-a");
            for worker in [worker, other_worker] {
                let store = owned_by(namespaced_block_stored(1, None, salt, medium), ownership);
                assert!(
                    normalizer
                        .preprocess_residency_with_reason(store, worker)
                        .is_ok(),
                    "{case}"
                );
            }
        }
        let clear = RawKvEvent::AllBlocksCleared {
            ownership: ownership.map(str::to_string),
            medium: Some(clear_medium.to_string()),
            locality: None,
        };
        assert!(
            normalizer
                .preprocess_residency_with_reason(clear, worker)
                .is_ok(),
            "{case}"
        );
        assert_eq!(
            normalizer.cache_namespaces.contains_key(&(worker, 1)),
            kept,
            "{case}"
        );
        assert_eq!(
            normalizer.cache_namespace_tiers.contains_key(&(worker, 1)),
            kept,
            "{case}"
        );
        assert_eq!(
            inherited_namespace(&mut normalizer, worker, ownership, child_medium).as_deref(),
            kept.then_some("tenant-a"),
            "{case}"
        );
        assert_eq!(
            inherited_namespace(&mut normalizer, other_worker, ownership, child_medium).as_deref(),
            Some("tenant-a"),
            "another worker, {case}"
        );
    }
}

#[test]
fn a_namespace_outlives_a_removal_while_another_tier_holds_the_block() {
    let worker = WorkerWithDpRank::new(7, 0);
    for (first, second) in [("GPU", "CPU"), ("CPU", "GPU")] {
        let mut normalizer = ZmqEventNormalizer::new(2);
        for store in [
            namespaced_block_stored(1, None, Some("tenant-a"), "GPU"),
            namespaced_block_stored(1, None, None, "CPU"),
        ] {
            assert!(normalizer.preprocess(store, worker).is_some());
        }
        assert!(
            normalizer
                .preprocess(namespace_removal(first), worker)
                .is_some()
        );
        assert_eq!(
            inherited_namespace(&mut normalizer, worker, None, second).as_deref(),
            Some("tenant-a"),
            "after the {first} removal"
        );
        // The child store put block 2 in the map; block 1 is the one under test.
        assert!(
            normalizer
                .preprocess(namespace_removal(second), worker)
                .is_some()
        );
        assert!(!normalizer.cache_namespaces.contains_key(&(worker, 1)));
        assert!(!normalizer.cache_namespace_tiers.contains_key(&(worker, 1)));
    }
}

/// An entry from a snapshot written before tiers were recorded follows the
/// device, as the map did then, whatever is stored on top of it.
#[test]
fn a_namespace_with_no_recorded_tiers_keeps_the_older_rules() {
    let worker = WorkerWithDpRank::new(7, 0);
    let mut normalizer = ZmqEventNormalizer::new(2);
    let salted = namespaced_block_stored(1, None, Some("tenant-a"), "GPU");
    assert!(normalizer.preprocess(salted, worker).is_some());
    let snapshot = normalizer.snapshot().unwrap();
    let restored = ZmqEventNormalizer::restore_snapshot(&snapshot, 2, false, false).unwrap();
    assert_eq!(
        restored.cache_namespace_tiers,
        normalizer.cache_namespace_tiers
    );

    normalizer.cache_namespace_tiers.clear();
    let clear = |medium: &str| RawKvEvent::AllBlocksCleared {
        ownership: None,
        medium: Some(medium.to_string()),
        locality: None,
    };
    for event in [
        namespaced_block_stored(1, None, None, "CPU"),
        namespace_removal("CPU"),
        clear("CPU"),
    ] {
        assert!(normalizer.preprocess(event, worker).is_some());
        assert!(normalizer.cache_namespaces.contains_key(&(worker, 1)));
        assert!(normalizer.cache_namespace_tiers.is_empty());
    }
    for event in [namespace_removal("GPU"), clear("GPU")] {
        let mut normalizer = normalizer.clone();
        assert!(normalizer.preprocess(event, worker).is_some());
        assert!(!normalizer.cache_namespaces.contains_key(&(worker, 1)));
    }
}

/// A removal cannot say which of the two blocks sharing the hash left, so the
/// marker stays until its tier is cleared.
#[test]
fn an_ambiguous_namespace_outlives_a_removal_and_a_clear_of_another_tier() {
    let worker = WorkerWithDpRank::new(7, 0);
    let mut normalizer = ZmqEventNormalizer::new(2);
    let clear = |medium: &str| RawKvEvent::AllBlocksCleared {
        ownership: None,
        medium: Some(medium.to_string()),
        locality: None,
    };
    for event in [
        namespaced_block_stored(1, None, Some("tenant-a"), "GPU"),
        namespaced_block_stored(1, None, None, "GPU"),
        namespaced_block_stored(1, None, None, "CPU"),
        namespace_removal("GPU"),
        clear("CPU"),
    ] {
        assert!(normalizer.preprocess(event, worker).is_some());
    }
    let child = namespaced_block_stored(2, Some(1), None, "GPU");
    assert_eq!(
        normalizer
            .preprocess_with_reason(child, worker)
            .unwrap_err(),
        ZmqEventFilterReason::AmbiguousCacheNamespace
    );
    assert!(normalizer.preprocess(clear("GPU"), worker).is_some());
    assert!(normalizer.cache_namespaces.is_empty());
    assert!(normalizer.cache_namespace_tiers.is_empty());
}

#[test]
fn an_ambiguous_namespace_waits_for_a_clear_of_each_recorded_tier() {
    let worker = WorkerWithDpRank::new(7, 0);
    let mut normalizer = ZmqEventNormalizer::new(2);
    let clear = |medium: &str| RawKvEvent::AllBlocksCleared {
        ownership: None,
        medium: Some(medium.to_string()),
        locality: None,
    };
    for event in [
        namespaced_block_stored(1, None, Some("tenant-a"), "GPU"),
        namespaced_block_stored(1, None, None, "GPU"),
        namespaced_block_stored(1, None, None, "CPU"),
        namespace_removal("CPU"),
        namespace_removal("GPU"),
        clear("GPU"),
    ] {
        assert!(normalizer.preprocess(event, worker).is_some());
    }
    assert!(normalizer.cache_namespaces.contains_key(&(worker, 1)));
    assert!(normalizer.preprocess(clear("CPU"), worker).is_some());
    assert!(normalizer.cache_namespaces.is_empty());
    assert!(normalizer.cache_namespace_tiers.is_empty());
}

#[test]
fn a_cache_owner_marker_with_no_recorded_tiers_leaves_on_a_host_memory_clear() {
    let worker = WorkerWithDpRank::new(7, 0);
    let mut normalizer = ZmqEventNormalizer::new(2);
    let clear = |medium: &str| RawKvEvent::AllBlocksCleared {
        ownership: Some("kvcr".to_string()),
        medium: Some(medium.to_string()),
        locality: None,
    };
    for event in [
        owned_by(
            namespaced_block_stored(1, None, Some("tenant-a"), "CPU"),
            Some("kvcr"),
        ),
        owned_by(
            namespaced_block_stored(1, None, Some("tenant-b"), "CPU"),
            Some("kvcr"),
        ),
    ] {
        assert!(
            normalizer
                .preprocess_residency_with_reason(event, worker)
                .is_ok()
        );
    }
    normalizer.cache_namespace_tiers.clear();
    assert!(
        normalizer
            .preprocess_residency_with_reason(clear("GPU"), worker)
            .is_ok()
    );
    assert!(normalizer.cache_namespaces.contains_key(&(worker, 1)));
    assert!(
        normalizer
            .preprocess_residency_with_reason(clear("CPU"), worker)
            .is_ok()
    );
    assert!(normalizer.cache_namespaces.is_empty());
}

/// A block reloaded onto the device without its salt, while only host memory
/// held it and its parent is gone, is as ambiguous as any unsalted device
/// store of a salted hash: its chain is dropped, not indexed unsalted.
#[test]
fn an_unsalted_device_reload_of_a_host_held_block_is_ambiguous() {
    let worker = WorkerWithDpRank::new(7, 0);
    let mut normalizer = ZmqEventNormalizer::new(2);
    let mut parent_host_removal = namespace_removal("CPU");
    let mut device_removal = namespace_removal("GPU");
    if let RawKvEvent::BlockRemoved { block_hashes, .. } = &mut device_removal {
        block_hashes.push(BlockHashValue::Unsigned(2));
    }
    for event in [
        namespaced_block_stored(1, None, Some("tenant-a"), "GPU"),
        namespaced_block_stored(2, Some(1), None, "GPU"),
        namespaced_block_stored(1, None, None, "CPU"),
        namespaced_block_stored(2, None, None, "CPU"),
        std::mem::replace(&mut device_removal, RawKvEvent::Ignored),
        std::mem::replace(&mut parent_host_removal, RawKvEvent::Ignored),
        namespaced_block_stored(2, Some(1), None, "GPU"),
    ] {
        assert!(normalizer.preprocess(event, worker).is_some());
    }
    let child = namespaced_block_stored(3, Some(2), None, "GPU");
    assert_eq!(
        normalizer
            .preprocess_with_reason(child, worker)
            .unwrap_err(),
        ZmqEventFilterReason::AmbiguousCacheNamespace
    );
}

#[test]
fn a_host_memory_clear_keeps_the_full_block_history() {
    let worker = WorkerWithDpRank::new(7, 0);
    let clear = |medium: &str| RawKvEvent::AllBlocksCleared {
        ownership: None,
        medium: Some(medium.to_string()),
        locality: None,
    };
    let mut normalizer = ZmqEventNormalizer::new(4);
    let store = gpu_block_stored(&[1], &[10, 11, 12, 13], 4);
    assert!(normalizer.preprocess_with_reason(store, worker).is_ok());
    assert!(
        normalizer
            .preprocess_with_reason(clear("CPU"), worker)
            .is_ok()
    );
    assert!(normalizer.full_block_workers.contains(&worker));
    assert!(
        normalizer
            .preprocess_with_reason(clear("GPU"), worker)
            .is_ok()
    );
    assert!(!normalizer.full_block_workers.contains(&worker));
}
