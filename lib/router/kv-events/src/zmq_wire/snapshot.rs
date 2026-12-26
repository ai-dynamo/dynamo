// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::{Deserialize, Serialize};

use super::{CacheNamespaceState, ZmqEventNormalizer};

/// A named MessagePack snapshot, including native ID aliases and namespace state.
/// Its bytes can be carried by JSON peer snapshots without encoding tuple map keys.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZmqNormalizerSnapshot {
    version: u32,
    #[serde(with = "serde_bytes")]
    state: Vec<u8>,
}

impl ZmqEventNormalizer {
    pub fn snapshot(&self) -> Result<ZmqNormalizerSnapshot, rmp_serde::encode::Error> {
        // Older readers cannot resume universal sources. They can translate
        // native IDs or keep them, so version 4 carries that choice in state.
        let version = if self.universal_image_token_id.is_some() {
            4
        } else if self.engine_mm.translate_native_ids {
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
        universal_image_token_id: Option<u32>,
    ) -> Result<Self, String> {
        if !matches!(snapshot.version, 2..=4) {
            return Err("unsupported normalizer snapshot version".to_string());
        }
        let mut restored: Self =
            rmp_serde::from_slice(&snapshot.state).map_err(|error| error.to_string())?;
        if restored.kv_block_size != block_size
            || restored.engine_mm.engine_owned() != engine_owned_mm_identity
            || restored.engine_mm.request_cache_scope != mm_request_cache_scope
            || restored.universal_image_token_id != universal_image_token_id
            || restored.universal_image_token_id.is_some() != (snapshot.version == 4)
            || (snapshot.version < 4
                && restored.engine_mm.translate_native_ids != (snapshot.version == 3))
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
                    ZmqEventNormalizer::restore_snapshot(&downgraded, 4, false, false, None)
                        .is_err()
                );
            }
            let state: serde_json::Value = rmp_serde::from_slice(&snapshot.state).unwrap();
            for field in [
                "universal_image_token_id",
                "recurrent_groups",
                "recurrent_presence",
                "recurrent_copies",
                "idempotent_stores",
            ] {
                assert!(!state.as_object().unwrap().contains_key(field), "{field}");
            }
            let restored =
                ZmqEventNormalizer::restore_snapshot(&snapshot, 4, false, false, None).unwrap();
            assert_eq!(restored.uses_routing_block_ids(), translate);
            assert!(restored.recurrent_groups.is_none());
            assert!(restored.recurrent_presence.is_empty());
            assert!(restored.recurrent_copies.is_empty());
            assert!(!restored.idempotent_stores);
        }
    }

    #[test]
    fn universal_image_source_round_trips_with_and_without_translated_ids() {
        for translate in [false, true] {
            let mut normalizer =
                ZmqEventNormalizer::new(4).with_universal_image_token_id(Some(999));
            if translate {
                normalizer.translate_native_block_ids();
            }
            let mut snapshot = normalizer.snapshot().unwrap();
            assert_eq!(snapshot.version, 4);
            let restore = |snapshot: &ZmqNormalizerSnapshot, id| {
                ZmqEventNormalizer::restore_snapshot(snapshot, 4, false, false, id)
            };
            let restored = restore(&snapshot, Some(999)).unwrap();
            assert_eq!(restored.uses_routing_block_ids(), translate);
            assert_eq!(restored.universal_image_token_id, Some(999));
            assert!(restore(&snapshot, Some(998)).is_err());
            assert!(restore(&snapshot, None).is_err());
            snapshot.version = if translate { 3 } else { 2 };
            assert!(restore(&snapshot, Some(999)).is_err());
        }
    }

    #[test]
    fn snapshot_rejects_unknown_versions_and_source_changes() {
        let mut snapshot = ZmqEventNormalizer::new(4)
            .with_engine_owned_mm_identity(true)
            .with_mm_request_cache_scope(true)
            .snapshot()
            .unwrap();
        assert!(ZmqEventNormalizer::restore_snapshot(&snapshot, 8, true, true, None).is_err());
        assert!(ZmqEventNormalizer::restore_snapshot(&snapshot, 4, false, true, None).is_err());
        assert!(ZmqEventNormalizer::restore_snapshot(&snapshot, 4, true, false, None).is_err());
        snapshot.version = 1;
        assert!(ZmqEventNormalizer::restore_snapshot(&snapshot, 4, true, true, None).is_err());
    }
}
