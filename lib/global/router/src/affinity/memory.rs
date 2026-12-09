// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use async_trait::async_trait;
use dashmap::{DashMap, mapref::entry::Entry};

use crate::prefix_key::PrefixKey;

use super::{AffinityBinding, AffinityError, AffinityKey, AffinityStore, Expected, WriteOutcome};

/// Pins beyond which sessions derived from requests' input are not inserted,
/// since every request that names no session adds one. Counted at each sweep,
/// so the table may pass it by the pins added since.
const MAX_DERIVED_PINS: usize = 1 << 20;

#[derive(Debug)]
pub struct InMemoryAffinityStore {
    bindings: DashMap<AffinityKey, AffinityBinding>,
    max_derived_pins: usize,
    /// Pins left by the last sweep: counting the table locks every shard.
    swept_pins: AtomicUsize,
    /// Rate-limits the cap warning to at most once per sweep interval.
    cap_warned: AtomicBool,
}

impl Default for InMemoryAffinityStore {
    fn default() -> Self {
        Self::with_max_derived_pins(MAX_DERIVED_PINS)
    }
}

impl InMemoryAffinityStore {
    pub fn with_max_derived_pins(max_derived_pins: usize) -> Self {
        Self {
            bindings: DashMap::new(),
            max_derived_pins,
            swept_pins: AtomicUsize::new(0),
            cap_warned: AtomicBool::new(false),
        }
    }

    /// Includes expired records until the next sweep.
    pub fn len(&self) -> usize {
        self.bindings.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bindings.is_empty()
    }

    /// Off-request-path cleanup, with Unix seconds supplied by the host.
    pub fn sweep(&self, now: u64) {
        self.bindings.retain(|_, binding| binding.expires_at > now);
        self.swept_pins
            .store(self.bindings.len(), Ordering::Relaxed);
        self.cap_warned.store(false, Ordering::Relaxed);
    }

    fn derived_cap_reached(&self, key: &AffinityKey) -> bool {
        if !PrefixKey::is_derived(&key.session) {
            return false;
        }
        let pins = self.swept_pins.load(Ordering::Relaxed);
        if pins < self.max_derived_pins {
            return false;
        }
        if !self.cap_warned.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                pins,
                max_derived_pins = self.max_derived_pins,
                "in-memory affinity store reached derived-pin cap; skipping new derived pins until next sweep"
            );
        }
        true
    }
}

#[async_trait]
impl AffinityStore for InMemoryAffinityStore {
    async fn read(&self, key: &AffinityKey) -> Result<Option<AffinityBinding>, AffinityError> {
        Ok(self.bindings.get(key).map(|binding| binding.clone()))
    }

    async fn compare_exchange(
        &self,
        key: &AffinityKey,
        expected: &Expected,
        binding: &AffinityBinding,
    ) -> Result<WriteOutcome, AffinityError> {
        match (self.bindings.entry(key.clone()), expected) {
            (Entry::Occupied(mut entry), Expected::Revision(revision))
                if entry.get().revision == *revision =>
            {
                entry.insert(binding.clone());
                Ok(WriteOutcome::Applied)
            }
            (Entry::Occupied(mut entry), Expected::Unreadable | Expected::Any) => {
                entry.insert(binding.clone());
                Ok(WriteOutcome::Applied)
            }
            (Entry::Vacant(entry), Expected::Absent | Expected::Unreadable | Expected::Any) => {
                if !self.derived_cap_reached(key) {
                    entry.insert(binding.clone());
                }
                Ok(WriteOutcome::Applied)
            }
            _ => Ok(WriteOutcome::Conflict),
        }
    }
}

#[cfg(test)]
mod tests {
    use dynamo_global_common::{PoolIdDeriver, PoolKey, V1PoolIdDeriver};

    use super::*;

    fn key(session: &str) -> AffinityKey {
        AffinityKey {
            scope: "test".into(),
            tenant: "anonymous".into(),
            policy: "headroom-v1".into(),
            model: "qwen".into(),
            session: session.into(),
        }
    }

    fn binding(expires_at: u64) -> AffinityBinding {
        AffinityBinding {
            pool: V1PoolIdDeriver.derive(&PoolKey::new("east", "dynamo", "blue").unwrap()),
            revision: "rev-1".into(),
            updated_at: 1,
            expires_at,
        }
    }

    #[tokio::test]
    async fn derived_pin_cap_skips_new_derived_pins_after_sweep_but_keeps_named_sessions() {
        let store = InMemoryAffinityStore::with_max_derived_pins(2);
        let d1 = key(&PrefixKey(1).session_id());
        let d2 = key(&PrefixKey(2).session_id());
        let d3 = key(&PrefixKey(3).session_id());
        let named = key("session-1");

        store
            .compare_exchange(&d1, &Expected::Any, &binding(100))
            .await
            .unwrap();
        store
            .compare_exchange(&d2, &Expected::Any, &binding(100))
            .await
            .unwrap();
        store.sweep(50);
        assert_eq!(store.len(), 2);

        // At capacity after sweep: new derived pins are skipped, named pins still insert.
        assert_eq!(
            store
                .compare_exchange(&d3, &Expected::Any, &binding(100))
                .await
                .unwrap(),
            WriteOutcome::Applied
        );
        assert!(store.read(&d3).await.unwrap().is_none());
        store
            .compare_exchange(&named, &Expected::Absent, &binding(200))
            .await
            .unwrap();
        assert!(store.read(&named).await.unwrap().is_some());

        // After derived pins expire and sweep frees room, derived pins resume.
        store.sweep(150);
        assert_eq!(store.len(), 1);
        store
            .compare_exchange(&d3, &Expected::Any, &binding(300))
            .await
            .unwrap();
        assert!(store.read(&d3).await.unwrap().is_some());
    }
}
