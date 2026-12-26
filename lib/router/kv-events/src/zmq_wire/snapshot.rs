// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::ser::SerializeStruct;
use serde::{Deserialize, Serialize};

use super::compact_bytes::{self, EncodedBytes, SnapshotByteEncoding};
use super::{CacheNamespaceState, ZmqEventNormalizer};

/// A versioned named-MessagePack snapshot of [`ZmqEventNormalizer`], including
/// native ID aliases, namespace tracking, tier residencies, and exclusion state.
///
/// Default JSON serialization writes `state` as an integer byte array (`[u8]`)
/// so older readers remain compatible during rolling upgrades. Call
/// [`Self::encoded`] with [`SnapshotByteEncoding::Base64`] to emit a compact
/// standard RFC 4648 base64 string on opt-in JSON endpoints. Deserialization
/// accepts both base64 strings and `[u8]` integer arrays in human-readable
/// formats; binary serializers always preserve raw bytes.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ZmqNormalizerSnapshot {
    version: u32,
    #[serde(deserialize_with = "compact_bytes::deserialize")]
    state: Vec<u8>,
}

/// Borrowed serializer wrapper for [`ZmqNormalizerSnapshot`] with an explicit
/// [`SnapshotByteEncoding`].
pub struct EncodedZmqNormalizerSnapshot<'a> {
    snapshot: &'a ZmqNormalizerSnapshot,
    encoding: SnapshotByteEncoding,
}

impl ZmqNormalizerSnapshot {
    /// Returns a zero-copy serializer wrapper using `encoding` for human-readable
    /// serializers while keeping raw bytes for binary formats.
    pub fn encoded(&self, encoding: SnapshotByteEncoding) -> EncodedZmqNormalizerSnapshot<'_> {
        EncodedZmqNormalizerSnapshot {
            snapshot: self,
            encoding,
        }
    }
}

impl Serialize for EncodedZmqNormalizerSnapshot<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let mut state = serializer.serialize_struct("ZmqNormalizerSnapshot", 2)?;
        state.serialize_field("version", &self.snapshot.version)?;
        state.serialize_field(
            "state",
            &EncodedBytes::new(&self.snapshot.state, self.encoding),
        )?;
        state.end()
    }
}

impl Serialize for ZmqNormalizerSnapshot {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        self.encoded(SnapshotByteEncoding::Bytes)
            .serialize(serializer)
    }
}

impl ZmqEventNormalizer {
    pub fn snapshot(&self) -> Result<ZmqNormalizerSnapshot, rmp_serde::encode::Error> {
        // Older readers cannot resume a native source that translates block IDs.
        let version = if self.engine_mm.translate_native_ids {
            3
        } else {
            2
        };
        rmp_serde::to_vec_named(self).map(|state| ZmqNormalizerSnapshot { version, state })
    }

    pub fn restore_snapshot(
        snapshot: &ZmqNormalizerSnapshot,
        block_size: u32,
        engine_owned_mm_identity: bool,
        mm_request_cache_scope: bool,
    ) -> Result<Self, String> {
        if !matches!(snapshot.version, 2 | 3) {
            return Err("unsupported normalizer snapshot version".to_string());
        }
        let mut restored: Self =
            rmp_serde::from_slice(&snapshot.state).map_err(|error| error.to_string())?;
        if restored.kv_block_size != block_size
            || restored.engine_mm.engine_owned() != engine_owned_mm_identity
            || restored.engine_mm.request_cache_scope != mm_request_cache_scope
            || restored.engine_mm.translate_native_ids != (snapshot.version == 3)
        {
            return Err("normalizer snapshot does not match the registered source".to_string());
        }
        restored.engine_mm.restore_derived_state()?;
        // Serde recreates each Arc independently; preserve namespace sharing across blocks.
        let mut namespaces = rustc_hash::FxHashSet::<std::sync::Arc<str>>::default();
        for state in restored.cache_namespaces.values_mut() {
            if let CacheNamespaceState::Namespaced(namespace) = state {
                if let Some(shared) = namespaces.get(namespace.as_ref()) {
                    *namespace = std::sync::Arc::clone(shared);
                } else {
                    namespaces.insert(std::sync::Arc::clone(namespace));
                }
            }
        }
        Ok(restored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshots_without_recurrent_fields_restore_native_and_translated_sources() {
        for translate in [false, true] {
            let mut normalizer = ZmqEventNormalizer::new(4);
            if translate {
                normalizer.translate_native_block_ids();
            }
            let snapshot = normalizer.snapshot().unwrap();
            assert_eq!(snapshot.version, if translate { 3 } else { 2 });
            if translate {
                // A reader that cannot restore native aliases must reject it.
                let mut downgraded = snapshot.clone();
                downgraded.version = 2;
                assert!(
                    ZmqEventNormalizer::restore_snapshot(&downgraded, 4, false, false).is_err()
                );
            }
            let state: serde_json::Value = rmp_serde::from_slice(&snapshot.state).unwrap();
            for field in [
                "recurrent_groups",
                "recurrent_presence",
                "recurrent_copies",
                "idempotent_stores",
            ] {
                assert!(!state.as_object().unwrap().contains_key(field), "{field}");
            }
            let restored =
                ZmqEventNormalizer::restore_snapshot(&snapshot, 4, false, false).unwrap();
            assert_eq!(restored.uses_routing_block_ids(), translate);
            assert!(restored.recurrent_groups.is_none());
            assert!(restored.recurrent_presence.is_empty());
            assert!(restored.recurrent_copies.is_empty());
            assert!(!restored.idempotent_stores);
        }
    }

    #[test]
    fn snapshot_rejects_unknown_versions_and_source_changes() {
        let mut snapshot = ZmqEventNormalizer::new(4)
            .with_engine_owned_mm_identity(true)
            .with_mm_request_cache_scope(true)
            .snapshot()
            .unwrap();
        assert!(ZmqEventNormalizer::restore_snapshot(&snapshot, 8, true, true).is_err());
        assert!(ZmqEventNormalizer::restore_snapshot(&snapshot, 4, false, true).is_err());
        assert!(ZmqEventNormalizer::restore_snapshot(&snapshot, 4, true, false).is_err());
        for bad_version in [1_u32, 4] {
            snapshot.version = bad_version;
            assert!(ZmqEventNormalizer::restore_snapshot(&snapshot, 4, true, true).is_err());
        }
        let truncated = &snapshot.state[..snapshot.state.len().min(8)];
        for raw_mp in [truncated, &[0xc1, 0xff, 0x00], &[]] {
            let decoded: ZmqNormalizerSnapshot = serde_json::from_value(serde_json::json!({
                "version": 2,
                "state": base64::Engine::encode(
                    &base64::engine::general_purpose::STANDARD,
                    raw_mp,
                ),
            }))
            .unwrap();
            assert!(ZmqEventNormalizer::restore_snapshot(&decoded, 4, true, true).is_err());
        }
        let over_cap = ZmqEventNormalizer::new(4)
            .with_engine_owned_mm_identity(true)
            .with_mm_request_cache_scope(true)
            .with_engine_mm_id_capacity(usize::MAX)
            .snapshot()
            .unwrap();
        assert!(ZmqEventNormalizer::restore_snapshot(&over_cap, 4, true, true).is_err());
    }

    #[test]
    fn snapshot_round_trips_compact_json_integer_array_json_and_binary_msgpack() {
        use std::sync::Arc;

        use base64::{Engine as _, engine::general_purpose::STANDARD};
        use dynamo_kv_hashing::multimodal::MM_PAD_SHIFT_VALUE;
        use dynamo_router_protocol::worker::WorkerWithDpRank;
        use serde_json::json;

        use crate::event::KvCacheEventData;
        use crate::residency::StorageTier;
        use crate::zmq_wire::{RawKvEvent, ZmqEventFilterReason};

        #[derive(Debug, Clone, Serialize, Deserialize)]
        struct LegacyBytesSnapshot {
            version: u32,
            #[serde(with = "serde_bytes")]
            state: Vec<u8>,
        }

        let decode_event = |value: serde_json::Value| -> RawKvEvent {
            let bytes = rmp_serde::to_vec_named(&value).unwrap();
            rmp_serde::from_slice(&bytes).unwrap()
        };

        let worker = WorkerWithDpRank::new(7, 1);
        let mut normalizer = ZmqEventNormalizer::new(4)
            .with_engine_owned_mm_identity(true)
            .with_mm_request_cache_scope(true);

        let mm_pad = MM_PAD_SHIFT_VALUE as u32 + 99;
        let canonical_root = match normalizer
            .normalize(
                decode_event(json!({
                    "type": "BlockStored", "block_hashes": [100], "token_ids": [1, 2, 3, 4],
                    "block_size": 4, "medium": "GPU", "cache_salt": "tenant-a",
                    "group_idx": 1, "kv_cache_spec_kind": "full_attention"
                })),
                1,
                worker,
            )
            .unwrap()
            .event
            .data
        {
            KvCacheEventData::Stored(data) => data.blocks[0].block_hash.0,
            other => panic!("expected stored event, got {other:?}"),
        };
        let events = [
            json!({
                "type": "BlockStored", "block_hashes": [200], "token_ids": [1, 2, 3, 4],
                "block_size": 4, "medium": "GPU", "cache_salt": "tenant-a"
            }),
            json!({
                "type": "BlockStored", "block_hashes": [100], "token_ids": [1, 2, 3, 4],
                "block_size": 4, "medium": "CPU", "cache_salt": "tenant-a"
            }),
            json!({
                "type": "BlockStored", "block_hashes": [100], "token_ids": [1, 2, 3, 4],
                "block_size": 4, "medium": "DISK", "cache_salt": "tenant-a"
            }),
            json!({
                "type": "BlockStored", "block_hashes": [101], "parent_block_hash": 100,
                "token_ids": [mm_pad, mm_pad, 5, 6], "block_size": 4, "medium": "GPU",
                "mm_routing_spans": [[[0, 2, "0123456789abcdef"]]]
            }),
            json!({
                "type": "BlockStored", "block_hashes": [300], "token_ids": [mm_pad, 7, 8, 9],
                "block_size": 4, "medium": "GPU", "cache_salt": "tenant-b"
            }),
            json!({
                "type": "BlockStored", "block_hashes": [400], "token_ids": [10, 11, 12, 13],
                "block_size": 4, "medium": "GPU", "cache_salt": "tenant-a"
            }),
            json!({
                "type": "BlockStored", "block_hashes": [400], "token_ids": [10, 11, 12, 13],
                "block_size": 4, "medium": "GPU", "cache_salt": "tenant-b"
            }),
        ];
        for (idx, event) in events.into_iter().enumerate() {
            normalizer
                .normalize(decode_event(event), (idx + 2) as u64, worker)
                .unwrap();
        }

        let snapshot = normalizer.snapshot().unwrap();

        // 1. Default JSON serialization emits legacy `[u8]` integer arrays.
        let default_val = serde_json::to_value(&snapshot).unwrap();
        assert_eq!(default_val["version"], 2);
        assert!(default_val["state"].is_array());
        let default_json = serde_json::to_string(&snapshot).unwrap();
        assert_eq!(
            serde_json::from_str::<ZmqNormalizerSnapshot>(&default_json).unwrap(),
            snapshot
        );
        let old_reader_from_default: LegacyBytesSnapshot =
            serde_json::from_str(&default_json).unwrap();
        assert_eq!(old_reader_from_default.state, snapshot.state);

        // 2. Opt-in compact base64 JSON wire shape (tested for both v2 and v3 snapshots).
        let compact = snapshot.encoded(SnapshotByteEncoding::Base64);
        let json_val = serde_json::to_value(&compact).unwrap();
        assert_eq!(json_val["version"], 2);
        let state_b64 = json_val["state"].as_str().expect("base64 string");
        assert_eq!(STANDARD.decode(state_b64).unwrap(), snapshot.state);
        let json_str = serde_json::to_string(&compact).unwrap();
        assert_eq!(
            serde_json::from_str::<ZmqNormalizerSnapshot>(&json_str).unwrap(),
            snapshot
        );

        let mut v3_normalizer = ZmqEventNormalizer::new(4);
        v3_normalizer.translate_native_block_ids();
        let v3_snap = v3_normalizer.snapshot().unwrap();
        assert_eq!(v3_snap.version, 3);
        let v3_b64_json =
            serde_json::to_string(&v3_snap.encoded(SnapshotByteEncoding::Base64)).unwrap();
        let v3_roundtrip: ZmqNormalizerSnapshot = serde_json::from_str(&v3_b64_json).unwrap();
        assert_eq!(v3_roundtrip, v3_snap);
        assert!(
            ZmqEventNormalizer::restore_snapshot(&v3_roundtrip, 4, false, false)
                .unwrap()
                .uses_routing_block_ids()
        );

        // 3. Binary MessagePack embeds raw bytes verbatim without base64 expansion.
        for mp_bytes in [
            rmp_serde::to_vec_named(&snapshot).unwrap(),
            rmp_serde::to_vec(&snapshot).unwrap(),
            rmp_serde::to_vec_named(&compact).unwrap(),
        ] {
            assert!(mp_bytes.len() < snapshot.state.len() + 48);
            assert!(
                mp_bytes
                    .windows(snapshot.state.len())
                    .any(|w| w == snapshot.state.as_slice())
            );
            assert_eq!(
                rmp_serde::from_slice::<ZmqNormalizerSnapshot>(&mp_bytes).unwrap(),
                snapshot
            );
        }

        // 4. Pre-compact `serde_bytes` reader rejects opt-in base64 JSON at msgpack decode.
        let old_reader: LegacyBytesSnapshot = serde_json::from_str(&json_str).unwrap();
        assert_eq!(old_reader.state, state_b64.as_bytes());
        assert!(rmp_serde::from_slice::<ZmqEventNormalizer>(&old_reader.state).is_err());

        // 5. Restore once (all wire forms proved byte-identical above) and check live behavior.
        let mut restored = ZmqEventNormalizer::restore_snapshot(&snapshot, 4, true, true).unwrap();
        let CacheNamespaceState::Namespaced(ns_100) = &restored.cache_namespaces[&(worker, 100)]
        else {
            panic!("expected namespaced 100");
        };
        let CacheNamespaceState::Namespaced(ns_200) = &restored.cache_namespaces[&(worker, 200)]
        else {
            panic!("expected namespaced 200");
        };
        assert!(Arc::ptr_eq(ns_100, ns_200));

        let ambig_child = decode_event(json!({
            "type": "BlockStored", "block_hashes": [401], "parent_block_hash": 400,
            "token_ids": [20, 21, 22, 23], "block_size": 4, "medium": "GPU"
        }));
        assert_eq!(
            restored
                .preprocess_with_reason(ambig_child, worker)
                .unwrap_err(),
            ZmqEventFilterReason::AmbiguousCacheNamespace
        );

        let excluded_child = restored
            .normalize(
                decode_event(json!({
                    "type": "BlockStored", "block_hashes": [301], "parent_block_hash": 300,
                    "token_ids": [30, 31, 32, 33], "block_size": 4, "medium": "GPU"
                })),
                10,
                worker,
            )
            .unwrap();
        assert!(matches!(
            excluded_child.event.data,
            KvCacheEventData::Removed(ref r) if r.block_hashes.is_empty()
        ));

        let rem_100 = restored
            .normalize(
                decode_event(json!(["BlockRemoved", [100], "GPU"])),
                11,
                worker,
            )
            .unwrap();
        assert!(matches!(
            rem_100.event.data,
            KvCacheEventData::Removed(ref r) if r.block_hashes.is_empty()
        ));
        for (seq, native, medium, tier) in [
            (12, 200, "GPU", StorageTier::Device),
            (13, 100, "CPU", StorageTier::HostPinned),
            (14, 100, "DISK", StorageTier::Disk),
        ] {
            let rem = restored
                .normalize(
                    decode_event(json!(["BlockRemoved", [native], medium])),
                    seq,
                    worker,
                )
                .unwrap();
            assert_eq!(rem.placement.tier, tier);
            let KvCacheEventData::Removed(removed) = rem.event.data else {
                panic!("expected Removed for {medium}");
            };
            assert_eq!(removed.block_hashes.len(), 1);
            assert_eq!(removed.block_hashes[0].0, canonical_root);
        }
    }
}
