// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_kv_hashing::ExternalSequenceBlockHash;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::event::{KvCacheEventData, KvCacheRemoveData, KvCacheStoreData};
use crate::placement::PlacementEvent;
use crate::residency::{ResidencyDomain, StorageTier};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventDedupPolicy {
    RefCounted,
    SetLike,
}

/// Policy-driven deduplication filter for KV cache events.
///
/// vLLM can emit multiple store/remove events for the same block hash.
/// Refcounts are tracked **per DP rank** because identical block hashes
/// on different ranks represent independent blocks.
///
/// `RefCounted` Stores increment a refcount and Removes pass only when it
/// reaches zero. `SetLike` events bypass bookkeeping when their producer
/// guarantees at most one logical residency per owner, tier, and block hash.
/// Clears reset refcounts for the emitting rank, in the tier they name or across storage tiers.
#[derive(Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct EventDedupFilter {
    /// Per-(dp_rank, storage_tier, residency_domain) refcounts.
    per_rank_tier: FxHashMap<(u32, StorageTier, ResidencyDomain), RefCounts>,
}

/// A hash's refcount is one if it is in `stored`, plus its `extra` entry.
#[derive(Default, Clone)]
struct RefCounts {
    /// Hashes stored at least once.
    stored: FxHashSet<ExternalSequenceBlockHash>,
    /// Stores beyond the first. Repeated stores are rare, so counting only them keeps
    /// the per-block cost to a set entry instead of a `hash -> count` map entry.
    extra: FxHashMap<ExternalSequenceBlockHash, usize>,
}

// Keep the peer snapshot's hash-to-total-count wire representation.
impl Serialize for RefCounts {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.collect_map(
            self.stored
                .iter()
                .map(|hash| (hash, 1 + self.extra.get(hash).copied().unwrap_or(0))),
        )
    }
}

impl<'de> Deserialize<'de> for RefCounts {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let counts = FxHashMap::<ExternalSequenceBlockHash, usize>::deserialize(deserializer)?;
        let mut refcounts = Self::default();
        refcounts.stored.reserve(counts.len());
        for (hash, count) in counts {
            let extra = count
                .checked_sub(1)
                .ok_or_else(|| serde::de::Error::custom("dedup refcount must be positive"))?;
            refcounts.stored.insert(hash);
            if extra > 0 {
                refcounts.extra.insert(hash, extra);
            }
        }
        Ok(refcounts)
    }
}

impl EventDedupFilter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Admits one event to an index under `policy`, the policy of its residency
    /// domain. Returns `None` for a removal with nothing left to report.
    ///
    /// Recurrent-state events name checkpoints and skip the counts. Canonical events
    /// skip them too, since the normalizer counts their native copies, and pass even
    /// with no routing blocks left so every consumer sees their alias changes.
    pub fn admit(
        &mut self,
        policy: EventDedupPolicy,
        mut event: PlacementEvent,
    ) -> Option<PlacementEvent> {
        if event.placement.kv_cache_group.is_some() || event.block_id_mapping.is_some() {
            return Some(event);
        }
        let dp_rank = event.event.dp_rank;
        let tier = event.placement.tier;
        let domain = event.placement.residency_domain;
        event.event.data = match event.event.data {
            KvCacheEventData::Stored(data) => {
                self.track_store_in_domain(dp_rank, tier, domain, policy, &data);
                KvCacheEventData::Stored(data)
            }
            KvCacheEventData::Removed(data) => KvCacheEventData::Removed(
                self.filter_remove_in_domain(dp_rank, tier, domain, policy, data)?,
            ),
            KvCacheEventData::Cleared => {
                self.clear_rank_domain(dp_rank, domain, event.placement.clear_tier, policy);
                KvCacheEventData::Cleared
            }
        };
        Some(event)
    }

    /// Track a store event. Increments refcount for each block hash on the
    /// given (DP rank, storage tier). Stores always pass through — this only
    /// updates bookkeeping.
    pub fn track_store_in_domain(
        &mut self,
        dp_rank: u32,
        storage_tier: StorageTier,
        residency_domain: ResidencyDomain,
        policy: EventDedupPolicy,
        data: &KvCacheStoreData,
    ) {
        if policy == EventDedupPolicy::SetLike {
            return;
        }
        let refcounts = self
            .per_rank_tier
            .entry((dp_rank, storage_tier, residency_domain))
            .or_default();
        for block in &data.blocks {
            if !refcounts.stored.insert(block.block_hash) {
                *refcounts.extra.entry(block.block_hash).or_insert(0) += 1;
            }
        }
    }

    /// Filter a remove event. Retains only block hashes whose refcount on the
    /// given (DP rank, storage tier) decrements to 0 (removing them from the
    /// map). Returns `None` if no hashes survive filtering.
    pub fn filter_remove_in_domain(
        &mut self,
        dp_rank: u32,
        storage_tier: StorageTier,
        residency_domain: ResidencyDomain,
        policy: EventDedupPolicy,
        mut data: KvCacheRemoveData,
    ) -> Option<KvCacheRemoveData> {
        if policy == EventDedupPolicy::SetLike {
            return (!data.block_hashes.is_empty()).then_some(data);
        }
        let refcounts = self
            .per_rank_tier
            .entry((dp_rank, storage_tier, residency_domain))
            .or_default();
        data.block_hashes.retain(|hash| {
            let Some(extra) = refcounts.extra.get_mut(hash) else {
                // Refcount hit 0 -> pass through. A hash that was never tracked passes
                // through defensively.
                refcounts.stored.remove(hash);
                return true;
            };
            *extra -= 1;
            if *extra == 0 {
                refcounts.extra.remove(hash);
            }
            false // still has references -> filter out
        });
        if data.block_hashes.is_empty() {
            None
        } else {
            Some(data)
        }
    }

    /// Clear refcounts for one DP rank and residency domain, in `clear_tier` or, when it
    /// is `None`, across storage tiers.
    pub fn clear_rank_domain(
        &mut self,
        dp_rank: u32,
        domain: ResidencyDomain,
        clear_tier: Option<StorageTier>,
        policy: EventDedupPolicy,
    ) {
        if policy == EventDedupPolicy::SetLike {
            return;
        }
        self.per_rank_tier
            .retain(|(tracked_dp_rank, tracked_tier, tracked_domain), _| {
                *tracked_dp_rank != dp_rank
                    || *tracked_domain != domain
                    || clear_tier.is_some_and(|tier| tier != *tracked_tier)
            });
    }

    #[cfg(test)]
    pub(super) fn track_store(
        &mut self,
        dp_rank: u32,
        storage_tier: StorageTier,
        data: &KvCacheStoreData,
    ) {
        self.track_store_in_domain(
            dp_rank,
            storage_tier,
            ResidencyDomain::Worker,
            EventDedupPolicy::RefCounted,
            data,
        );
    }

    #[cfg(test)]
    pub(super) fn filter_remove(
        &mut self,
        dp_rank: u32,
        storage_tier: StorageTier,
        data: KvCacheRemoveData,
    ) -> Option<KvCacheRemoveData> {
        self.filter_remove_in_domain(
            dp_rank,
            storage_tier,
            ResidencyDomain::Worker,
            EventDedupPolicy::RefCounted,
            data,
        )
    }

    #[cfg(test)]
    pub(super) fn clear_rank(&mut self, dp_rank: u32) {
        self.per_rank_tier
            .retain(|(tracked_dp_rank, _, _), _| *tracked_dp_rank != dp_rank);
    }

    /// Hashes that hold a count beyond their first store.
    #[cfg(test)]
    pub(super) fn repeated_hashes(&self) -> usize {
        self.per_rank_tier
            .values()
            .map(|refcounts| refcounts.extra.len())
            .sum()
    }
}
