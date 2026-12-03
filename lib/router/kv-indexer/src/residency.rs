// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Residency owners projected onto workers: the compact owner key, the exact-owner
//! projection, and the per-lookup routing snapshot the lower tiers pin.

use std::collections::{BTreeSet, HashMap};

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use dynamo_kv_events::residency::ResidencyOwner;
use dynamo_router_protocol::identity::CacheOwnerId;
use dynamo_router_protocol::worker::WorkerWithDpRank;

use crate::kv_hints::CacheOwnerKvTransferKeys;

/// Compact mutation-path identity for an exact residency owner.
///
/// Lower-tier edges carry this fixed-size value instead of embedding the full
/// [`CacheOwnerId`] in every ownership entry. The full owner remains in the
/// reverse index once per logical owner so dumps can round-trip it exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResidencyOwnerKey([u8; 16]);

impl ResidencyOwnerKey {
    /// Wrap a 16-byte digest; [`ResidencyOwnerKeyExt::compact_key`] computes it.
    pub const fn from_digest(digest: [u8; 16]) -> Self {
        Self(digest)
    }

    pub const fn digest(self) -> [u8; 16] {
        self.0
    }
}

/// Compact BLAKE3 keying of a residency owner. Hashing is router logic, so it lives here and
/// not in the wire crate that owns [`ResidencyOwner`].
pub trait ResidencyOwnerKeyExt {
    fn compact_key(self) -> ResidencyOwnerKey;
}

impl ResidencyOwnerKeyExt for ResidencyOwner {
    fn compact_key(self) -> ResidencyOwnerKey {
        let mut hasher = blake3::Hasher::new();
        match self {
            Self::Worker(worker) => {
                hasher.update(b"dynamo/residency-owner/worker/v1");
                hasher.update(&worker.worker_id.to_be_bytes());
                hasher.update(&worker.dp_rank.to_be_bytes());
            }
            Self::CacheOwner(cache_owner) => {
                hasher.update(b"dynamo/residency-owner/cache-owner/v1");
                update_cache_owner_hash(&mut hasher, cache_owner);
            }
        }
        let digest = hasher.finalize();
        ResidencyOwnerKey::from_digest(
            digest.as_bytes()[..16]
                .try_into()
                .expect("BLAKE3 output is 32 bytes"),
        )
    }
}

fn update_cache_owner_hash(hasher: &mut blake3::Hasher, owner: CacheOwnerId) {
    let domain = owner.pool().indexer_domain();
    hasher.update(&domain.cache_semantics().digest());
    hasher.update(&[domain.cache_semantics().source() as u8]);
    hasher.update(&domain.routing_scope().digest());
    hasher.update(&[domain.routing_scope().source() as u8]);
    hasher.update(&owner.pool().cluster_id().get().to_be_bytes());
    hasher.update(&owner.slot().digest());
    hasher.update(&[owner.slot().source() as u8]);
}

/// Immutable control-plane projection from exact residency owners to workers
/// that may currently consume those blocks.
///
/// Router-core stores no discovery state. The lib/frontend/llm wrapper resolves and
/// swaps this snapshot when source, attachment, or readability membership
/// changes; one snapshot is pinned for each tiered lookup.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResidencyProjection {
    exact_owners: FxHashMap<ResidencyOwnerKey, WorkerWithDpRank>,
    /// Reverse of `exact_owners`. While a worker moves between owners it can
    /// briefly have two; the smaller key is kept so the map is deterministic.
    worker_owners: FxHashMap<WorkerWithDpRank, ResidencyOwnerKey>,
}

impl ResidencyProjection {
    pub fn new(
        cache_owners: impl IntoIterator<Item = (CacheOwnerId, WorkerWithDpRank)>,
    ) -> Result<Self, ResidencyProjectionError> {
        let mut projection = Self::default();
        for (cache_owner, worker) in cache_owners {
            let key = ResidencyOwner::cache_owner(cache_owner).compact_key();
            match projection.exact_owners.insert(key, worker) {
                Some(existing) if existing != worker => {
                    return Err(ResidencyProjectionError::ConflictingAttachment {
                        cache_owner,
                        existing,
                        proposed: worker,
                    });
                }
                Some(_) => {}
                None => {
                    let owner = projection.worker_owners.entry(worker).or_insert(key);
                    *owner = (*owner).min(key);
                }
            }
        }
        Ok(projection)
    }

    #[inline]
    pub fn project(&self, owner: ResidencyOwner) -> Option<WorkerWithDpRank> {
        match owner {
            ResidencyOwner::Worker(worker) => Some(worker),
            ResidencyOwner::CacheOwner(_) => self.project_key(owner.compact_key()),
        }
    }

    #[inline]
    pub fn project_key(&self, key: ResidencyOwnerKey) -> Option<WorkerWithDpRank> {
        self.exact_owners.get(&key).copied()
    }

    pub fn cache_owner_worker(&self, cache_owner: CacheOwnerId) -> Option<WorkerWithDpRank> {
        self.project(ResidencyOwner::cache_owner(cache_owner))
    }

    /// The cache owner currently projected to `worker`, if any.
    pub fn cache_owner_of(&self, worker: WorkerWithDpRank) -> Option<ResidencyOwnerKey> {
        self.worker_owners.get(&worker).copied()
    }

    pub fn is_empty(&self) -> bool {
        self.exact_owners.is_empty()
    }
}

/// Protocols an advertiser supports for remote fetch, in the role of the
/// enclosing source or receiver metadata. Future tier names are ignored.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteFetchCapabilities {
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub disk: BTreeSet<String>,
}

impl RemoteFetchCapabilities {
    pub fn is_empty(&self) -> bool {
        self.disk.is_empty()
    }

    pub fn has_common_disk_protocol(&self, other: &Self) -> bool {
        self.disk.intersection(&other.disk).any(|id| !id.is_empty())
    }
}

/// Persistent source metadata used to resolve a cache owner into a router hint.
///
/// This is advisory discovery metadata. Endpoint health and ownership takeover
/// are guaranteed by the persistent cache implementation, not probed by Dynamo.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouterHintSourceMetadata {
    pub source_control_endpoint: String,
    pub worker_type: String,
    /// Topology labels of the cache, like a worker's `topology_domains`. Hint
    /// targets with a `kv_transfer_domain` only fetch from the same island.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub topology_domains: HashMap<String, String>,
    #[serde(default, skip_serializing_if = "RemoteFetchCapabilities::is_empty")]
    pub remote_fetch_capabilities: RemoteFetchCapabilities,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedRouterHintSource {
    pub metadata: RouterHintSourceMetadata,
    pub attached_worker: Option<WorkerWithDpRank>,
    pub kv_transfer_keys: CacheOwnerKvTransferKeys,
}

/// Identity of one readable publication of an attached cache owner. A fresh
/// recovery that restores the same attachment still has a different epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskHintSourceIdentity {
    pub cache_owner_id: CacheOwnerId,
    pub publisher_id: u64,
    pub attachment_generation: u64,
    pub readiness_epoch: u64,
}

/// The endpoint and protocols come from the same live attachment generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedDiskHintSource {
    pub identity: DiskHintSourceIdentity,
    pub worker: WorkerWithDpRank,
    pub metadata: RouterHintSourceMetadata,
    pub kv_transfer_keys: CacheOwnerKvTransferKeys,
}

impl ResolvedDiskHintSource {
    pub fn new(
        identity: DiskHintSourceIdentity,
        worker: WorkerWithDpRank,
        metadata: RouterHintSourceMetadata,
    ) -> Option<Self> {
        let kv_transfer_keys = CacheOwnerKvTransferKeys::new(&metadata);
        (kv_transfer_keys.is_source && !metadata.remote_fetch_capabilities.is_empty()).then_some(
            Self {
                identity,
                worker,
                metadata,
                kv_transfer_keys,
            },
        )
    }
}

/// One immutable lookup snapshot for scheduling projection and persistent hint sources.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResidencyRoutingSnapshot {
    projection: ResidencyProjection,
    router_hint_sources: FxHashMap<ResidencyOwnerKey, ResolvedRouterHintSource>,
    disk_hint_sources: FxHashMap<ResidencyOwnerKey, ResolvedDiskHintSource>,
    disk_device_owners: FxHashMap<WorkerWithDpRank, ResidencyOwnerKey>,
}

impl ResidencyRoutingSnapshot {
    pub fn from_projection(projection: ResidencyProjection) -> Self {
        Self {
            projection,
            ..Self::default()
        }
    }

    pub fn new(
        projection: ResidencyProjection,
        router_hint_sources: impl IntoIterator<
            Item = (
                CacheOwnerId,
                RouterHintSourceMetadata,
                Option<WorkerWithDpRank>,
            ),
        >,
    ) -> Self {
        let router_hint_sources = router_hint_sources
            .into_iter()
            .map(|(owner, metadata, attached_worker)| {
                (
                    ResidencyOwner::cache_owner(owner).compact_key(),
                    ResolvedRouterHintSource {
                        kv_transfer_keys: CacheOwnerKvTransferKeys::new(&metadata),
                        metadata,
                        attached_worker,
                    },
                )
            })
            .collect();
        Self {
            projection,
            router_hint_sources,
            ..Self::default()
        }
    }

    pub fn with_disk_hint_sources(
        mut self,
        sources: impl IntoIterator<Item = ResolvedDiskHintSource>,
    ) -> Self {
        self.disk_hint_sources = sources
            .into_iter()
            .map(|source| {
                let owner = ResidencyOwner::cache_owner(source.identity.cache_owner_id);
                (owner.compact_key(), source)
            })
            .collect();
        self.disk_device_owners = if self.disk_hint_sources.is_empty() {
            FxHashMap::default()
        } else {
            // An exact owner may share a projected worker, but its Device
            // prefix can seed Disk coverage only with a unique live binding.
            let mut projected = FxHashMap::default();
            for (&owner, &worker) in &self.projection.exact_owners {
                let candidate = self
                    .disk_hint_source(owner)
                    .filter(|disk| disk.worker == worker)
                    .map(|_| owner);
                projected
                    .entry(worker)
                    .and_modify(|owner| *owner = None)
                    .or_insert(candidate);
            }
            projected
                .into_iter()
                .filter_map(|(worker, owner)| Some((worker, owner?)))
                .collect()
        };
        self
    }

    pub fn disk_hint_source(&self, owner: ResidencyOwnerKey) -> Option<&ResolvedDiskHintSource> {
        self.disk_hint_sources.get(&owner)
    }

    /// Read the current Disk publications when diagnosing a scored overlap.
    pub fn disk_hint_sources(&self) -> impl Iterator<Item = &ResolvedDiskHintSource> {
        self.disk_hint_sources.values()
    }

    pub(crate) fn has_disk_hint_sources(&self) -> bool {
        !self.disk_hint_sources.is_empty()
    }

    /// Associate Device coverage only with an unambiguous live attachment.
    /// The V2 recovery fence publishes the attachment after restoring its worker lane.
    pub(crate) fn disk_device_owner(&self, worker: WorkerWithDpRank) -> Option<ResidencyOwnerKey> {
        self.disk_device_owners.get(&worker).copied()
    }

    /// Targets whose exact local owners were withdrawn, moved, or republished.
    pub fn workers_with_changed_disk_owners<'a>(
        &'a self,
        live: &'a Self,
    ) -> impl Iterator<Item = WorkerWithDpRank> + 'a {
        self.projection
            .exact_owners
            .iter()
            .filter_map(|(&owner, &worker)| {
                let changed = live.projection.project_key(owner) != Some(worker)
                    || self.disk_hint_source(owner).is_some_and(|source| {
                        live.disk_hint_source(owner)
                            .is_none_or(|live| live.identity != source.identity)
                    });
                changed.then_some(worker)
            })
    }

    pub fn projection(&self) -> &ResidencyProjection {
        &self.projection
    }

    pub fn router_hint_source(
        &self,
        owner: ResidencyOwnerKey,
    ) -> Option<&ResolvedRouterHintSource> {
        self.router_hint_sources.get(&owner)
    }

    pub fn has_router_hint_source(&self, owner: ResidencyOwnerKey) -> bool {
        self.router_hint_sources.contains_key(&owner)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ResidencyProjectionError {
    #[error("cache owner {cache_owner} is projected to both {existing:?} and {proposed:?}")]
    ConflictingAttachment {
        cache_owner: CacheOwnerId,
        existing: WorkerWithDpRank,
        proposed: WorkerWithDpRank,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_fetch_and_topology_are_optional_on_the_wire() {
        let without_topology = serde_json::json!({
            "source_control_endpoint": "tcp://owner:23280",
            "worker_type": "prefill",
        });
        let metadata: RouterHintSourceMetadata =
            serde_json::from_value(without_topology.clone()).unwrap();
        assert!(metadata.topology_domains.is_empty());
        assert!(metadata.remote_fetch_capabilities.is_empty());
        assert_eq!(serde_json::to_value(&metadata).unwrap(), without_topology);
    }
}
