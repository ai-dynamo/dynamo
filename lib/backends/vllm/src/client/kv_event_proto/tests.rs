// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_kv_events::zmq_wire::decode_event_batch;
use serde_json::{Value, json};

use super::*;

/// What the ZMQ decoder returns for the engine's msgpack `[ts, events, rank]`.
fn decoded(batch: Value) -> Value {
    let payload = rmp_serde::to_vec(&batch).unwrap();
    serde_json::to_value(decode_event_batch(&payload).unwrap()).unwrap()
}

fn converted(batch: KvBatch) -> Value {
    let (sequence, batch) = batch.expect("a convertible batch");
    assert_eq!(sequence, 7);
    serde_json::to_value(batch).unwrap()
}

#[test]
fn vllm_proto_events_convert_to_the_zmq_decoders_batch() {
    let hash = |value| pb::BlockHash {
        value: Some(pb::block_hash::Value::UnsignedValue(value)),
    };
    let signed_hash = |value| pb::BlockHash {
        value: Some(pb::block_hash::Value::SignedValue(value)),
    };
    let key = |value| pb::ExtraKeyValue { value: Some(value) };
    let text = |text: &str| key(pb::extra_key_value::Value::Text(text.to_string()));
    // A frontend-padded multimodal identifier and its offset in the block.
    let mm_identifier = format!("{:016x}{}", 0x0123_4567_89ab_cdef_u64, "0".repeat(48));
    let mm = key(pb::extra_key_value::Value::Tuple(pb::ExtraKeyTuple {
        items: vec![
            text(&mm_identifier),
            key(pb::extra_key_value::Value::Integer(1)),
        ],
    }));
    let event = |event| pb::KvCacheEvent { event: Some(event) };
    let stored = |stored| event(pb::kv_cache_event::Event::BlockStored(stored));
    let removed = |removed| event(pb::kv_cache_event::Event::BlockRemoved(removed));
    let response = |events| pb::KvEventBatch {
        sequence_number: 7,
        ts: 1.5,
        data_parallel_rank: Some(0),
        events,
    };
    let image: u32 = 151_655;

    let msgpack = json!([1.5, [
        // LoRA, cache salt and an image, in the main attention group.
        {
            "type": "BlockStored", "block_hashes": [101, 102], "parent_block_hash": null,
            "token_ids": [1, image, image, 4, 5, 6, 7, 8], "block_size": 4, "lora_id": null,
            "medium": "GPU", "lora_name": "adapter-a",
            "extra_keys": [
                ["adapter-a", [mm_identifier, 1], "dynamo-cache-salt:tenant-a"],
                ["adapter-a"],
            ],
            "group_idx": 0, "kv_cache_spec_kind": "full_attention", "session_id": "session-a",
        },
        // A sliding-window group, which the normalizer filters.
        {
            "type": "BlockStored", "block_hashes": [201], "parent_block_hash": null,
            "token_ids": [1, 2, 3, 4], "block_size": 4, "lora_id": null, "medium": "GPU",
            "lora_name": null, "group_idx": 1, "kv_cache_spec_kind": "sliding_window",
            "kv_cache_spec_sliding_window": 128,
        },
        // The chain continues on the CPU tier, with a locality and a negative hash.
        {
            "type": "BlockStored", "block_hashes": [-103], "parent_block_hash": 102,
            "token_ids": [9, 10, 11, 12], "block_size": 4, "lora_id": null, "medium": "CPU",
            "lora_name": null, "group_idx": 0, "locality": "REMOTE",
        },
        {"type": "BlockRemoved", "block_hashes": [102], "medium": "GPU", "group_idx": 0},
        {"type": "AllBlocksCleared"},
    ], 0]);
    let proto = response(vec![
        stored(pb::BlockStored {
            block_hashes: vec![hash(101), hash(102)],
            token_ids: vec![1, image, image, 4, 5, 6, 7, 8],
            block_size: 4,
            medium: Some("GPU".to_string()),
            lora_name: Some("adapter-a".to_string()),
            extra_keys: vec![
                pb::BlockExtraKeys {
                    keys: vec![text("adapter-a"), mm, text("dynamo-cache-salt:tenant-a")],
                },
                pb::BlockExtraKeys {
                    keys: vec![text("adapter-a")],
                },
            ],
            group_idx: Some(0),
            kv_cache_spec_kind: Some("full_attention".to_string()),
            session_id: Some("session-a".to_string()),
            ..Default::default()
        }),
        stored(pb::BlockStored {
            block_hashes: vec![hash(201)],
            token_ids: vec![1, 2, 3, 4],
            block_size: 4,
            medium: Some("GPU".to_string()),
            group_idx: Some(1),
            kv_cache_spec_kind: Some("sliding_window".to_string()),
            kv_cache_spec_sliding_window: Some(128),
            ..Default::default()
        }),
        stored(pb::BlockStored {
            block_hashes: vec![signed_hash(-103)],
            parent_block_hash: Some(hash(102)),
            token_ids: vec![9, 10, 11, 12],
            block_size: 4,
            medium: Some("CPU".to_string()),
            group_idx: Some(0),
            locality: Some("REMOTE".to_string()),
            ..Default::default()
        }),
        removed(pb::BlockRemoved {
            block_hashes: vec![hash(102)],
            medium: Some("GPU".to_string()),
            group_idx: Some(0),
            ..Default::default()
        }),
        event(pb::kv_cache_event::Event::AllBlocksCleared(
            pb::AllBlocksCleared {
                medium: Some("GPU".to_string()),
            },
        )),
    ]);
    assert_eq!(converted(batch(proto)), decoded(msgpack));

    // A byte digest fails the batch in the ZMQ decoder, and here.
    let digest = serde_bytes::Bytes::new(&[7; 32]);
    let msgpack = rmp_serde::to_vec(&(1.5, [("BlockRemoved", [digest])], 0)).unwrap();
    assert!(decode_event_batch(&msgpack).is_err());
    let digest = pb::BlockHash {
        value: Some(pb::block_hash::Value::Digest(vec![7; 32])),
    };
    let proto = response(vec![removed(pb::BlockRemoved {
        block_hashes: vec![digest],
        ..Default::default()
    })]);
    assert!(batch(proto).is_err());
}

#[test]
fn stream_item_converts_tiered_snapshot_events_and_filters_reuse_and_non_gpu_clears() {
    use dynamo_backend_common::kv_events::KvEventStreamItem;
    use pb::subscribe_kv_events_response::Item;

    let hash = |value| pb::BlockHash {
        value: Some(pb::block_hash::Value::UnsignedValue(value)),
    };
    let ev = |event| pb::KvCacheEvent { event: Some(event) };

    let snap = pb::SubscribeKvEventsResponse {
        item: Some(Item::SnapshotBlocks(pb::KvSnapshotBlocks {
            events: vec![
                ev(pb::kv_cache_event::Event::BlockStored(pb::BlockStored {
                    block_hashes: vec![hash(1)],
                    token_ids: vec![10, 20],
                    block_size: 2,
                    medium: Some("CPU".to_string()),
                    locality: Some("LOCAL".to_string()),
                    ..Default::default()
                })),
                ev(pb::kv_cache_event::Event::BlockStored(pb::BlockStored {
                    block_hashes: vec![hash(2)],
                    token_ids: vec![30, 40],
                    block_size: 2,
                    medium: Some("GPU".to_string()),
                    reuse_report: true,
                    ..Default::default()
                })),
                ev(pb::kv_cache_event::Event::BlockRemoved(pb::BlockRemoved {
                    block_hashes: vec![hash(3)],
                    medium: Some("GPU".to_string()),
                    group_idx: Some(0),
                    ..Default::default()
                })),
                ev(pb::kv_cache_event::Event::AllBlocksCleared(
                    pb::AllBlocksCleared {
                        medium: Some("CPU".to_string()),
                    },
                )),
            ],
        })),
    };
    let KvEventStreamItem::SnapshotEvents(events) = stream_item(snap).unwrap().unwrap() else {
        panic!("expected SnapshotEvents");
    };
    assert_eq!(events.len(), 4);
    assert!(matches!(
        &events[0],
        RawKvEvent::BlockStored { medium: Some(m), .. } if m == "CPU"
    ));
    assert!(matches!(events[1], RawKvEvent::Ignored));
    assert!(matches!(
        &events[2],
        RawKvEvent::BlockRemoved { medium: Some(m), .. } if m == "GPU"
    ));
    assert!(matches!(events[3], RawKvEvent::Ignored));

    let end = pb::SubscribeKvEventsResponse {
        item: Some(Item::SnapshotEnd(pb::KvSnapshotEnd {
            next_sequence_number: 42,
            complete: false,
        })),
    };
    assert!(matches!(
        stream_item(end).unwrap().unwrap(),
        KvEventStreamItem::SnapshotEnd {
            next_sequence: 42,
            is_complete: false
        }
    ));
}
