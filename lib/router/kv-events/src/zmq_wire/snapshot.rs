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
                "group_kinds",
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
            assert!(restored.group_kinds.is_none());
            assert!(restored.recurrent_presence.is_empty());
            assert!(restored.recurrent_copies.is_empty());
            assert!(!restored.idempotent_stores);
        }
    }

    /// A restored normalizer classifies an unlearned group as the one it was
    /// taken from does.
    #[test]
    fn snapshot_keeps_declared_group_kinds() {
        let normalizer = ZmqEventNormalizer::new(4).with_group_kinds(Some(vec![
            (3, "full_attention".to_string()),
            (0, "mamba".to_string()),
        ]));
        let snapshot = normalizer.snapshot().unwrap();
        let restored = ZmqEventNormalizer::restore_snapshot(&snapshot, 4, false, false).unwrap();
        assert_eq!(
            restored.group_kinds,
            Some(vec![
                (0, crate::zmq_wire::KvCacheSpecKind::Mamba),
                (3, crate::zmq_wire::KvCacheSpecKind::FullAttention),
            ])
        );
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
        snapshot.version = 1;
        assert!(ZmqEventNormalizer::restore_snapshot(&snapshot, 4, true, true).is_err());
    }
}
