// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use async_trait::async_trait;
use dashmap::{DashMap, mapref::entry::Entry};

use crate::prefix_key::PrefixKey;

use super::{AffinityBinding, AffinityError, AffinityKey, AffinityStore, Expected, WriteOutcome};

/// Pins of sessions derived from requests' input beyond which no more are
/// inserted, since every request that names no session adds one. Counted at
/// each sweep, so the table may pass it by the pins added since.
const MAX_DERIVED_PINS: usize = 1 << 20;

#[derive(Debug, Default)]
pub struct InMemoryAffinityStore {
    bindings: DashMap<AffinityKey, AffinityBinding>,
    /// Derived pins left by the last sweep: counting the table locks every
    /// shard.
    derived_pins: AtomicUsize,
    /// Rate-limits the cap warning to at most once per sweep interval.
    cap_warned: AtomicBool,
}

impl InMemoryAffinityStore {
    /// Includes expired records until the next sweep.
    pub fn len(&self) -> usize {
        self.bindings.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bindings.is_empty()
    }

    /// Off-request-path cleanup, with Unix seconds supplied by the host.
    pub fn sweep(&self, now: u64) {
        let mut derived_pins = 0;
        self.bindings.retain(|key, binding| {
            let live = binding.expires_at > now;
            derived_pins += usize::from(live && PrefixKey::is_derived(&key.session));
            live
        });
        self.derived_pins.store(derived_pins, Ordering::Relaxed);
        self.cap_warned.store(false, Ordering::Relaxed);
    }

    fn derived_cap_reached(&self, key: &AffinityKey) -> bool {
        if !PrefixKey::is_derived(&key.session) {
            return false;
        }
        let derived_pins = self.derived_pins.load(Ordering::Relaxed);
        if derived_pins < MAX_DERIVED_PINS {
            return false;
        }
        if !self.cap_warned.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                derived_pins,
                max_derived_pins = MAX_DERIVED_PINS,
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
    async fn the_cap_skips_new_derived_pins_but_not_named_sessions() {
        let store = InMemoryAffinityStore::default();
        let pinned = key(&PrefixKey(1).session_id());
        let skipped = key(&PrefixKey(2).session_id());
        let named = key("session-1");
        store
            .compare_exchange(&pinned, &Expected::Any, &binding(100))
            .await
            .unwrap();
        // What a sweep of a full table leaves.
        store
            .derived_pins
            .store(MAX_DERIVED_PINS, Ordering::Relaxed);
        for key in [&skipped, &named] {
            assert_eq!(
                store
                    .compare_exchange(key, &Expected::Any, &binding(100))
                    .await
                    .unwrap(),
                WriteOutcome::Applied
            );
        }
        assert!(store.read(&skipped).await.unwrap().is_none());
        assert!(store.read(&named).await.unwrap().is_some());

        // The next sweep counts one derived pin, so they are stored again.
        store.sweep(50);
        assert_eq!(store.derived_pins.load(Ordering::Relaxed), 1);
        store
            .compare_exchange(&skipped, &Expected::Any, &binding(100))
            .await
            .unwrap();
        assert!(store.read(&skipped).await.unwrap().is_some());
    }
}
