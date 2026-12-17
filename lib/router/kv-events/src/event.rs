// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! KV cache events: what an engine tells the router about its cache, and the router-side
//! envelope ([`RouterEvent`]) that carries one such event with its worker and residency owner.
//!
//! The engine-specific ZMQ encoding of these events is [`crate::zmq_wire`]; the replay cursor
//! that keeps a subscriber in step with a publisher is [`crate::cursor`].

use serde::{Deserialize, Serialize};

use crate::residency::{
    KvCacheGroupTag, ResetScope, ResidencyDomain, ResidencyOwner, StorageTier,
    UnsupportedResidencyDomain, WireResidencyDomain,
};
use dynamo_kv_hashing::multimodal::BlockExtraInfo;
use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};
use dynamo_router_protocol::identity::CacheOwnerId;
use dynamo_router_protocol::worker::{DpRank, WorkerId, WorkerWithDpRank};

/// The event subject that workers publish KV cache events on.
pub const KV_EVENT_SUBJECT: &str = "kv-events";

/// Represents a collection of cache events and a shutdown flag.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct KvCacheEvents {
    /// A list of cache events.
    pub events: Vec<KvCacheEvent>,
    /// A flag indicating whether the cache is shutting down.
    pub shutdown: bool,
}

/// Represents a single cache event with an ID and associated data.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct KvCacheEvent {
    /// The unique identifier of the event.
    pub event_id: u64,
    /// The data associated with the event.
    pub data: KvCacheEventData,
    /// The data parallel rank of the worker emitting this event (0 if DP not enabled).
    #[serde(default)]
    pub dp_rank: DpRank,
}

/// Represents the data associated with a cache event.
///
/// Data is either stored or removed.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum KvCacheEventData {
    Stored(KvCacheStoreData),
    Removed(KvCacheRemoveData),
    /// Remove all KV ownership for the emitting `(worker_id, dp_rank)`.
    ///
    /// This is ordered only within that rank publisher's event sequence. Worker-wide removal is
    /// a separate serving-membership lifecycle operation.
    Cleared,
}

impl KvCacheEventData {
    /// Stored blocks or removed hashes; a clear names none.
    pub fn block_count(&self) -> usize {
        match self {
            Self::Stored(data) => data.blocks.len(),
            Self::Removed(data) => data.block_hashes.len(),
            Self::Cleared => 0,
        }
    }
}

/// Routing blocks plus native alias entries: the unit of event batch limits.
pub(crate) fn event_block_count(
    data: &KvCacheEventData,
    mapping: Option<&BlockIdMappingUpdate>,
) -> usize {
    data.block_count()
        .saturating_add(mapping.map_or(0, |m| m.stored.len() + m.removed.len()))
}

/// Represents the data associated with a stored cache event.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct KvCacheStoreData {
    /// The optional hash of the parent block.
    pub parent_hash: Option<ExternalSequenceBlockHash>,
    /// Absolute position of the first block in this batch for positional replay.
    pub start_position: Option<u32>,
    /// A list of stored blocked data.
    pub blocks: Vec<KvCacheStoredBlockData>,
}

/// Represents data for a stored block.
///
/// On the wire, a block whose `tokens_hash` covers more than one lookahead token
/// carries [`Self::plain_tokens_hash`] in `tokens_hash`, and `tokens_hash` in an
/// extra `lookahead_tokens_hash` key. Frontends older than 1.8 know no lookahead
/// wider than one token and match the plain hash; decoding swaps the two back.
#[derive(Debug, Clone, PartialEq)]
pub struct KvCacheStoredBlockData {
    /// The hash of the block.
    pub block_hash: ExternalSequenceBlockHash,
    /// The hash of the tokens in the block.
    pub tokens_hash: LocalBlockHash,
    /// Extra multimodal metadata for this block
    /// Note: Do NOT use skip_serializing_if with bincode - it breaks deserialization
    /// because bincode is positional and expects all fields to be present.
    pub mm_extra_info: Option<BlockExtraInfo>,
    /// The hash of the block's tokens without the lookahead tokens, set only when
    /// `tokens_hash` covers more than one lookahead token.
    pub plain_tokens_hash: Option<LocalBlockHash>,
}

#[derive(Serialize)]
struct StoredBlockWireRef<'a> {
    block_hash: ExternalSequenceBlockHash,
    tokens_hash: LocalBlockHash,
    mm_extra_info: &'a Option<BlockExtraInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lookahead_tokens_hash: Option<LocalBlockHash>,
}

#[derive(Deserialize)]
struct StoredBlockWire {
    block_hash: ExternalSequenceBlockHash,
    tokens_hash: LocalBlockHash,
    mm_extra_info: Option<BlockExtraInfo>,
    #[serde(default)]
    lookahead_tokens_hash: Option<LocalBlockHash>,
}

impl Serialize for KvCacheStoredBlockData {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        StoredBlockWireRef {
            block_hash: self.block_hash,
            tokens_hash: self.plain_tokens_hash.unwrap_or(self.tokens_hash),
            mm_extra_info: &self.mm_extra_info,
            lookahead_tokens_hash: self.plain_tokens_hash.map(|_| self.tokens_hash),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for KvCacheStoredBlockData {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = StoredBlockWire::deserialize(deserializer)?;
        let (tokens_hash, plain_tokens_hash) = match wire.lookahead_tokens_hash {
            Some(lookahead) => (lookahead, Some(wire.tokens_hash)),
            None => (wire.tokens_hash, None),
        };
        Ok(Self {
            block_hash: wire.block_hash,
            tokens_hash,
            mm_extra_info: wire.mm_extra_info,
            plain_tokens_hash,
        })
    }
}

/// Represents the data associated with a removed cache event.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct KvCacheRemoveData {
    /// A list of block hashes to remove.
    pub block_hashes: Vec<ExternalSequenceBlockHash>,
}

// ------
// Router Event Types
// ------

/// A native engine block and the canonical ID used by the routing index.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct BlockIdMapping {
    pub native: ExternalSequenceBlockHash,
    pub routing: ExternalSequenceBlockHash,
}

/// Native alias changes for the event's owner and storage tier.
///
/// Presence identifies a translated source even when neither list changes.
/// Aliases must travel with no-op routing events: another native block can keep
/// a canonical block resident after this alias is removed.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct BlockIdMappingUpdate {
    pub stored: Vec<BlockIdMapping>,
    pub removed: Vec<ExternalSequenceBlockHash>,
}

/// Errors that can occur during KV Cache Event processing.
///
/// Indexer backends may introduce additional failure modes.
/// Downstream matches must include a wildcard arm because this enum is non-exhaustive.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum KvCacheEventError {
    #[error("Failed to find parent block")]
    ParentBlockNotFound,

    #[error("Failed to find block")]
    BlockNotFound,

    #[error("Invalid block sequence")]
    InvalidBlockSequence,

    /// A bounded physical-index omission; this does not prove the backing table is full.
    ///
    /// An indexer may still commit exact source lineage and ownership so removal and later
    /// re-admission remain correct.
    #[error("Indexer capacity exhausted")]
    CapacityExhausted,

    /// A pre-commit allocation or reservation failed; no lossy-capacity policy is implied.
    #[error("Indexer allocation failed")]
    AllocationFailed,

    /// An exact ownership degree overflowed before mutation.
    #[error("Indexer ownership degree overflow")]
    OwnershipDegreeOverflow,

    #[error("Indexer invariant violated")]
    IndexerInvariantViolation,

    #[error("Unsupported residency domain")]
    UnsupportedResidencyDomain,
}

/// A [`KvCacheEvent`] on a specific LLM worker denoted by [`WorkerId`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RouterEvent {
    /// The ID of the worker emitting the event.
    pub worker_id: WorkerId,
    /// The storage tier associated with the event.
    #[serde(default)]
    pub storage_tier: StorageTier,
    /// Optional logical residency owner. Absence is interpreted by event kind
    /// for compatibility with domainless publishers.
    #[serde(default, skip_serializing_if = "WireResidencyDomain::is_missing")]
    pub residency_domain: WireResidencyDomain,
    /// The cache event associated with the worker.
    pub event: KvCacheEvent,
    /// Stable state source that owns this event stream.
    ///
    /// This is absent on the legacy Worker-only wire. CacheOwner events are
    /// valid only on a versioned, residency-aware source where this field is
    /// present; they must never be sent to legacy consumers. MessagePack
    /// compatibility relies on `to_vec_named`; positional encoding is unsupported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_source: Option<CacheOwnerId>,
    /// Session that triggered this store or reuse report, if provided by the engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Native transfer identities, independent of the routing index's IDs.
    /// Boxed so native-only events do not carry the two alias vectors inline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_id_mapping: Option<Box<BlockIdMappingUpdate>>,
    /// Set when the event describes recurrent state rather than attention
    /// blocks: its hashes name complete recurrent checkpoints. Absent on the
    /// legacy wire and for attention-group events. Named MessagePack only, as
    /// for `state_source`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_cache_group: Option<KvCacheGroupTag>,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<RouterEvent>() <= 208);

impl RouterEvent {
    /// Routing blocks plus native alias entries: the unit of event batch limits.
    pub fn block_count(&self) -> usize {
        event_block_count(&self.event.data, self.block_id_mapping.as_deref())
    }

    /// Create a new `RouterEvent`.
    ///
    /// ### Arguments
    ///
    /// * `worker_id` - The ID of the worker emitting the event.
    /// * `event` - The cache event.
    ///
    /// ### Returns
    ///
    /// A new `RouterEvent`.
    pub fn new(worker_id: WorkerId, event: KvCacheEvent) -> Self {
        Self::with_storage_tier(worker_id, event, StorageTier::Device)
    }

    pub fn with_storage_tier(
        worker_id: WorkerId,
        event: KvCacheEvent,
        storage_tier: StorageTier,
    ) -> Self {
        // Canonical in-process events are worker-owned, including clears. A
        // missing domain is reserved for decoding legacy wire payloads.
        Self::with_residency_domain(worker_id, event, storage_tier, ResidencyDomain::Worker)
    }

    pub fn with_residency_domain(
        worker_id: WorkerId,
        event: KvCacheEvent,
        storage_tier: StorageTier,
        residency_domain: ResidencyDomain,
    ) -> Self {
        Self {
            worker_id,
            state_source: None,
            session_id: None,
            block_id_mapping: None,
            storage_tier,
            residency_domain: WireResidencyDomain::explicit(residency_domain),
            event,
            kv_cache_group: None,
        }
    }

    /// Tag the event as describing recurrent checkpoints instead of attention
    /// blocks. The wire residency domain becomes `<domain>+kv_cache_group`, so
    /// consumers that do not know the tag drop the event instead of indexing
    /// it as attention residency.
    pub fn with_kv_cache_group(mut self, kv_cache_group: KvCacheGroupTag) -> Self {
        self.kv_cache_group = Some(kv_cache_group);
        self.residency_domain = std::mem::take(&mut self.residency_domain).tagged();
        self
    }

    /// Create a CacheOwner event with its required stable state source.
    pub fn with_cache_owner(
        worker_id: WorkerId,
        event: KvCacheEvent,
        storage_tier: StorageTier,
        cache_owner: CacheOwnerId,
    ) -> Self {
        Self::with_residency_domain(worker_id, event, storage_tier, ResidencyDomain::CacheOwner)
            .with_state_source(cache_owner)
    }

    /// Attach an explicit stable source to a residency-aware event.
    pub fn with_state_source(mut self, state_source: CacheOwnerId) -> Self {
        self.state_source = Some(state_source);
        self
    }

    pub fn with_session_id(mut self, session_id: impl Into<String>) -> Self {
        self.session_id = Some(session_id.into());
        self
    }

    /// Resolve a storage mutation to its canonical logical domain.
    pub fn resolved_residency_domain(&self) -> Result<ResidencyDomain, UnsupportedResidencyDomain> {
        let domain = self.residency_domain.parse()?.unwrap_or_default();
        // A domain-scoped clear has no physical residency tier. Raw clears use Device
        // as a wire placeholder; allow that sentinel without permitting CacheOwner
        // stores or removes in Device.
        if domain == ResidencyDomain::CacheOwner
            && self.storage_tier.is_gpu()
            && !matches!(self.event.data, KvCacheEventData::Cleared)
        {
            return Err(UnsupportedResidencyDomain);
        }
        Ok(domain)
    }

    pub fn residency_owner(&self) -> Result<ResidencyOwner, UnsupportedResidencyDomain> {
        Ok(match self.resolved_residency_domain()? {
            ResidencyDomain::Worker => {
                let worker = WorkerWithDpRank::new(self.worker_id, self.event.dp_rank);
                ResidencyOwner::worker(worker)
            }
            ResidencyDomain::CacheOwner => {
                ResidencyOwner::cache_owner(self.state_source.ok_or(UnsupportedResidencyDomain)?)
            }
        })
    }

    /// Resolve `Cleared` semantics while preserving legacy all-domain clears.
    pub fn reset_scope(&self) -> Result<Option<ResetScope>, UnsupportedResidencyDomain> {
        if !matches!(self.event.data, KvCacheEventData::Cleared) {
            return Ok(None);
        }
        Ok(Some(match self.residency_domain.parse()? {
            Some(domain) => ResetScope::Domain(domain),
            None => ResetScope::All,
        }))
    }

    pub fn targets_primary(&self) -> Result<bool, UnsupportedResidencyDomain> {
        if matches!(self.residency_domain, WireResidencyDomain::KnownTagged(_))
            && self.kv_cache_group.is_none()
        {
            return Err(UnsupportedResidencyDomain);
        }
        if self.kv_cache_group.is_some() {
            // A tagged event never targets the attention indexes. One whose
            // domain does not resolve is unsupported like an untagged one.
            self.resolved_residency_domain()?;
            return Ok(false);
        }
        if let Some(scope) = self.reset_scope()? {
            return Ok(!matches!(
                scope,
                ResetScope::Domain(ResidencyDomain::CacheOwner)
            ));
        }
        self.resolved_residency_domain()?;
        Ok(self.storage_tier.is_gpu())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::residency::KvCacheGroupKind;
    use dynamo_kv_hashing::routing::compute_block_hash;

    #[test]
    fn alias_payload_preserves_named_wire_shape() {
        for mapping in [
            None,
            Some(serde_json::json!({"stored": [], "removed": []})),
            Some(serde_json::json!({
                "stored": [{"native": u64::MAX, "routing": 123}],
                "removed": [7]
            })),
        ] {
            let mut wire = serde_json::json!({
                "worker_id": 7,
                "storage_tier": "device",
                "residency_domain": "worker",
                "event": {
                    "event_id": 45,
                    "dp_rank": 0,
                    "data": {"removed": {"block_hashes": []}}
                }
            });
            if let Some(mapping) = mapping {
                wire["block_id_mapping"] = mapping;
            }
            let event: RouterEvent =
                rmp_serde::from_slice(&rmp_serde::to_vec_named(&wire).unwrap()).unwrap();
            assert_eq!(serde_json::to_value(&event).unwrap(), wire);
            let encoded = rmp_serde::to_vec_named(&event).unwrap();
            assert_eq!(
                rmp_serde::from_slice::<serde_json::Value>(&encoded).unwrap(),
                wire
            );
        }
    }

    mod residency_domain_compat {
        use super::*;

        #[derive(Serialize, Deserialize)]
        struct LegacyRouterEvent {
            worker_id: WorkerId,
            #[serde(default)]
            storage_tier: StorageTier,
            event: KvCacheEvent,
        }

        #[derive(Serialize)]
        struct ExplicitDomainEvent {
            worker_id: WorkerId,
            storage_tier: StorageTier,
            residency_domain: serde_json::Value,
            event: KvCacheEvent,
        }

        fn event(event_id: u64, data: KvCacheEventData) -> KvCacheEvent {
            KvCacheEvent {
                event_id,
                data,
                dp_rank: 0,
            }
        }

        fn stored(event_id: u64) -> KvCacheEvent {
            event(
                event_id,
                KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: None,
                    start_position: None,
                    blocks: Vec::new(),
                }),
            )
        }

        /// A consumer that predates `kv_cache_group` (modelled by a RouterEvent
        /// whose domain parser knows only `worker` / `cache_owner`) must not
        /// turn a recurrent-group store into an attention store.
        #[derive(Deserialize)]
        struct PreTagRouterEvent {
            #[allow(dead_code)]
            worker_id: WorkerId,
            #[serde(default)]
            residency_domain: Option<String>,
            #[allow(dead_code)]
            event: KvCacheEvent,
        }

        #[test]
        fn unknown_recurrent_kind_preserves_the_rest_of_a_wire_batch() {
            let dense = RouterEvent::new(
                7,
                KvCacheEvent {
                    event_id: 1,
                    dp_rank: 0,
                    data: KvCacheEventData::Cleared,
                },
            );
            let tagged = dense.clone().with_kv_cache_group(KvCacheGroupTag {
                kind: KvCacheGroupKind::RecurrentCheckpoint,
            });
            let mut wire = serde_json::to_value(vec![tagged, dense]).unwrap();
            assert_eq!(
                wire[0]["kv_cache_group"]["kind"],
                serde_json::json!("recurrent_checkpoint")
            );
            wire[0]["kv_cache_group"]["kind"] = serde_json::json!("future_recurrent_kind");
            let decoded: Vec<RouterEvent> = serde_json::from_value(wire).unwrap();
            assert_eq!(decoded.len(), 2);
            assert_eq!(
                decoded[0].kv_cache_group.unwrap().kind,
                KvCacheGroupKind::Unknown
            );
            assert!(!decoded[0].targets_primary().unwrap());
            assert!(decoded[1].targets_primary().unwrap());
            let mut malformed = decoded[0].clone();
            malformed.kv_cache_group = None;
            assert!(malformed.targets_primary().is_err());
        }

        #[test]
        fn tagging_names_a_missing_domain_as_worker() {
            let mut event = RouterEvent::new(
                7,
                KvCacheEvent {
                    event_id: 1,
                    dp_rank: 0,
                    data: KvCacheEventData::Cleared,
                },
            );
            event.residency_domain = WireResidencyDomain::Missing;
            let tagged = event.with_kv_cache_group(KvCacheGroupTag {
                kind: KvCacheGroupKind::RecurrentCheckpoint,
            });
            let wire = serde_json::to_value(&tagged).unwrap();
            assert_eq!(wire["residency_domain"], "worker+kv_cache_group");
        }

        #[test]
        fn tagged_events_are_unsupported_for_pre_tag_consumers_and_parsed_by_new_ones() {
            let tagged = RouterEvent::with_storage_tier(7, stored(1), StorageTier::HostPinned)
                .with_kv_cache_group(KvCacheGroupTag {
                    kind: KvCacheGroupKind::RecurrentCheckpoint,
                });
            let bytes = rmp_serde::to_vec_named(&tagged).unwrap();

            let old: PreTagRouterEvent = rmp_serde::from_slice(&bytes).unwrap();
            assert_eq!(
                old.residency_domain.as_deref(),
                Some("worker+kv_cache_group")
            );
            // The pre-tag parser maps that string to Unknown, i.e. unsupported.
            assert!(
                WireResidencyDomain::from_wire_str("worker").is_some()
                    && !matches!(
                        serde_json::from_value::<WireResidencyDomain>(serde_json::json!(
                            "worker+something_else"
                        ))
                        .unwrap(),
                        WireResidencyDomain::Known(_) | WireResidencyDomain::KnownTagged(_)
                    )
            );

            let new: RouterEvent = rmp_serde::from_slice(&bytes).unwrap();
            assert_eq!(
                new.resolved_residency_domain().unwrap(),
                ResidencyDomain::Worker
            );
            assert_eq!(new.kv_cache_group, tagged.kv_cache_group);
            assert!(!new.targets_primary().unwrap());

            let untagged = RouterEvent::with_storage_tier(7, stored(1), StorageTier::HostPinned);
            let bytes = rmp_serde::to_vec_named(&untagged).unwrap();
            let old: PreTagRouterEvent = rmp_serde::from_slice(&bytes).unwrap();
            assert_eq!(old.residency_domain.as_deref(), Some("worker"));
        }

        /// A tag keeps an event off the attention indexes; it does not make
        /// an event whose domain does not resolve a supported one.
        #[test]
        fn a_tagged_event_with_an_unresolved_domain_is_unsupported() {
            let tag = KvCacheGroupTag {
                kind: KvCacheGroupKind::RecurrentCheckpoint,
            };
            let tagged = RouterEvent::with_storage_tier(7, stored(1), StorageTier::HostPinned)
                .with_kv_cache_group(tag);
            assert!(!tagged.targets_primary().unwrap());

            for domain in [
                WireResidencyDomain::Unknown("future_domain+kv_cache_group".into()),
                WireResidencyDomain::Invalid,
            ] {
                let mut unresolved = tagged.clone();
                unresolved.residency_domain = domain;
                assert!(unresolved.targets_primary().is_err());
            }

            // A cache owner holds nothing on Device, tagged or not.
            let on_device = RouterEvent::with_residency_domain(
                7,
                stored(1),
                StorageTier::Device,
                ResidencyDomain::CacheOwner,
            )
            .with_kv_cache_group(tag);
            assert!(on_device.targets_primary().is_err());
        }

        #[test]
        fn named_messagepack_keeps_worker_only_mixed_versions_operational() {
            let legacy = vec![
                LegacyRouterEvent {
                    worker_id: 7,
                    storage_tier: StorageTier::HostPinned,
                    event: stored(1),
                },
                LegacyRouterEvent {
                    worker_id: 7,
                    storage_tier: StorageTier::Device,
                    event: event(2, KvCacheEventData::Cleared),
                },
            ];
            let decoded: Vec<RouterEvent> =
                rmp_serde::from_slice(&rmp_serde::to_vec_named(&legacy).unwrap()).unwrap();
            assert_eq!(decoded[0].session_id, None);
            assert_eq!(
                decoded[0].resolved_residency_domain(),
                Ok(ResidencyDomain::Worker)
            );
            assert_eq!(decoded[1].reset_scope(), Ok(Some(ResetScope::All)));

            let explicit_worker = RouterEvent::with_residency_domain(
                7,
                stored(3),
                StorageTier::Disk,
                ResidencyDomain::Worker,
            )
            .with_session_id("session-1");
            let old_reader: LegacyRouterEvent =
                rmp_serde::from_slice(&rmp_serde::to_vec_named(&explicit_worker).unwrap()).unwrap();
            assert_eq!(old_reader.event.event_id, 3);
            assert_eq!(old_reader.storage_tier, StorageTier::Disk);

            let round_trip: RouterEvent =
                rmp_serde::from_slice(&rmp_serde::to_vec_named(&explicit_worker).unwrap()).unwrap();
            assert_eq!(round_trip.session_id.as_deref(), Some("session-1"));

            let mixed = vec![
                ExplicitDomainEvent {
                    worker_id: 7,
                    storage_tier: StorageTier::HostPinned,
                    residency_domain: serde_json::json!("worker"),
                    event: stored(4),
                },
                ExplicitDomainEvent {
                    worker_id: 7,
                    storage_tier: StorageTier::HostPinned,
                    residency_domain: serde_json::json!("future_owner"),
                    event: stored(5),
                },
                ExplicitDomainEvent {
                    worker_id: 7,
                    storage_tier: StorageTier::HostPinned,
                    residency_domain: serde_json::Value::Null,
                    event: stored(6),
                },
                ExplicitDomainEvent {
                    worker_id: 7,
                    storage_tier: StorageTier::HostPinned,
                    residency_domain: serde_json::json!("worker"),
                    event: stored(7),
                },
            ];
            let decoded: Vec<RouterEvent> =
                rmp_serde::from_slice(&rmp_serde::to_vec_named(&mixed).unwrap()).unwrap();
            let applied_ids: Vec<_> = decoded
                .iter()
                .filter(|event| event.resolved_residency_domain().is_ok())
                .map(|event| event.event.event_id)
                .collect();
            assert_eq!(applied_ids, vec![4, 7]);
        }
    }

    #[test]
    fn test_router_event_new() {
        let worker_id = 0;
        let kv_cache_event = KvCacheEvent {
            event_id: 1,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks: vec![KvCacheStoredBlockData {
                    block_hash: ExternalSequenceBlockHash(0),
                    mm_extra_info: None,
                    tokens_hash: LocalBlockHash(13226331709069118873),
                    plain_tokens_hash: None,
                }],
            }),
            dp_rank: 0,
        };
        let router_event = RouterEvent::new(worker_id, kv_cache_event);

        assert_eq!(router_event.worker_id, worker_id);
        assert_eq!(router_event.event.event_id, 1);
        if let KvCacheEventData::Stored(store_op) = &router_event.event.data {
            assert_eq!(store_op.blocks.len(), 1);
            assert_eq!(
                store_op.blocks[0].tokens_hash,
                compute_block_hash(b"test data")
            );
            assert_eq!(store_op.blocks[0].block_hash, ExternalSequenceBlockHash(0));
        } else {
            panic!("Expected KvCacheEventData::Stored");
        }
    }

    /// `KvCacheStoredBlockData` as Dynamo 1.6 and 1.7 frontends define it.
    #[derive(Serialize, Deserialize, Debug, PartialEq)]
    struct StoredBlockBefore18 {
        block_hash: ExternalSequenceBlockHash,
        tokens_hash: LocalBlockHash,
        mm_extra_info: Option<BlockExtraInfo>,
    }

    #[test]
    fn stored_block_wire_shape_across_versions() {
        let exact = LocalBlockHash(2);
        let plain = LocalBlockHash(1);
        let block = |plain_tokens_hash| KvCacheStoredBlockData {
            block_hash: ExternalSequenceBlockHash(9),
            tokens_hash: exact,
            mm_extra_info: None,
            plain_tokens_hash,
        };
        let before = StoredBlockBefore18 {
            block_hash: ExternalSequenceBlockHash(9),
            tokens_hash: exact,
            mm_extra_info: None,
        };

        // Lookahead of at most one token: the bytes are the ones a 1.7 worker sends.
        let bytes = rmp_serde::to_vec_named(&block(None)).unwrap();
        assert_eq!(bytes, rmp_serde::to_vec_named(&before).unwrap());
        let decoded: KvCacheStoredBlockData = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(decoded, block(None));

        // Wider lookahead: an older frontend reads the plain hash, a current one the exact hash.
        let bytes = rmp_serde::to_vec_named(&block(Some(plain))).unwrap();
        let older: StoredBlockBefore18 = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(older.tokens_hash, plain);
        let decoded: KvCacheStoredBlockData = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(decoded, block(Some(plain)));
    }
}
