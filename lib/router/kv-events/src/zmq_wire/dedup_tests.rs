// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};
use rustc_hash::FxHashMap;

use crate::event::{
    BlockIdMappingUpdate, KvCacheEvent, KvCacheEventData, KvCacheRemoveData, KvCacheStoreData,
    KvCacheStoredBlockData,
};
use crate::placement::PlacementEvent;
use crate::residency::{KvCacheGroupKind, KvCacheGroupTag, ResidencyDomain, StorageTier};

use super::dedup::{EventDedupFilter, EventDedupPolicy};

fn store_data(hashes: &[u64]) -> KvCacheStoreData {
    KvCacheStoreData {
        parent_hash: None,
        start_position: None,
        blocks: hashes
            .iter()
            .map(|&h| KvCacheStoredBlockData {
                block_hash: ExternalSequenceBlockHash(h),
                tokens_hash: LocalBlockHash(h * 10),
                mm_extra_info: None,
            })
            .collect(),
    }
}

fn remove_data(hashes: &[u64]) -> KvCacheRemoveData {
    KvCacheRemoveData {
        block_hashes: hashes
            .iter()
            .map(|&h| ExternalSequenceBlockHash(h))
            .collect(),
    }
}

#[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
struct CountMapSnapshot {
    per_rank_tier:
        FxHashMap<(u32, StorageTier, ResidencyDomain), FxHashMap<ExternalSequenceBlockHash, usize>>,
}

#[test]
fn snapshot_preserves_count_map_wire_and_refcounts() {
    let mut filter = EventDedupFilter::new();
    filter.track_store(0, StorageTier::Device, &store_data(&[1, 2]));
    filter.track_store(0, StorageTier::Device, &store_data(&[2]));
    filter.track_store(0, StorageTier::Device, &store_data(&[2]));
    let snapshot = CountMapSnapshot {
        per_rank_tier: FxHashMap::from_iter([(
            (0, StorageTier::Device, ResidencyDomain::Worker),
            FxHashMap::from_iter([
                (ExternalSequenceBlockHash(1), 1),
                (ExternalSequenceBlockHash(2), 3),
            ]),
        )]),
    };
    let encoded = rmp_serde::to_vec_named(&filter).unwrap();
    assert_eq!(
        rmp_serde::from_slice::<CountMapSnapshot>(&encoded).unwrap(),
        snapshot
    );
    let restored: EventDedupFilter =
        rmp_serde::from_slice(&rmp_serde::to_vec_named(&snapshot).unwrap()).unwrap();

    for mut resumed in [filter.clone(), restored] {
        // A new store must recognize a restored single reference, not start at one.
        resumed.track_store(0, StorageTier::Device, &store_data(&[1]));
        assert!(
            resumed
                .filter_remove(0, StorageTier::Device, remove_data(&[1, 2]))
                .is_none()
        );
        assert_eq!(
            resumed
                .filter_remove(0, StorageTier::Device, remove_data(&[1, 2]))
                .unwrap()
                .block_hashes,
            vec![ExternalSequenceBlockHash(1)]
        );
        assert_eq!(
            resumed
                .filter_remove(0, StorageTier::Device, remove_data(&[2]))
                .unwrap()
                .block_hashes,
            vec![ExternalSequenceBlockHash(2)]
        );
    }
    assert_eq!(
        rmp_serde::from_slice::<CountMapSnapshot>(&rmp_serde::to_vec_named(&filter).unwrap())
            .unwrap(),
        snapshot,
        "consuming the clone must leave the original counts intact"
    );
}

#[test]
fn snapshot_rejects_zero_refcounts() {
    let snapshot = CountMapSnapshot {
        per_rank_tier: FxHashMap::from_iter([(
            (0, StorageTier::Device, ResidencyDomain::Worker),
            FxHashMap::from_iter([(ExternalSequenceBlockHash(1), 0)]),
        )]),
    };
    let encoded = rmp_serde::to_vec_named(&snapshot).unwrap();
    assert!(rmp_serde::from_slice::<EventDedupFilter>(&encoded).is_err());
}

#[test]
fn stores_track_refcounts_for_removes() {
    let mut filter = EventDedupFilter::new();
    let data = store_data(&[1, 2, 3]);

    // Store same hashes twice — refcount should be 2
    filter.track_store(0, StorageTier::Device, &data);
    filter.track_store(0, StorageTier::Device, &data);

    // First remove — refcounts 2→1, all filtered out
    let result = filter.filter_remove(0, StorageTier::Device, remove_data(&[1, 2, 3]));
    assert!(result.is_none());

    // Second remove — refcounts 1→0, all pass through
    let result = filter.filter_remove(0, StorageTier::Device, remove_data(&[1, 2, 3]));
    assert!(result.is_some());
    assert_eq!(result.unwrap().block_hashes.len(), 3);
}

#[test]
fn cache_owner_policy_controls_refcounting() {
    let mut filter = EventDedupFilter::new();
    let data = store_data(&[1, 2, 3]);

    filter.track_store_in_domain(
        0,
        StorageTier::HostPinned,
        ResidencyDomain::CacheOwner,
        EventDedupPolicy::SetLike,
        &data,
    );
    filter.track_store_in_domain(
        0,
        StorageTier::HostPinned,
        ResidencyDomain::CacheOwner,
        EventDedupPolicy::SetLike,
        &data,
    );

    let result = filter
        .filter_remove_in_domain(
            0,
            StorageTier::HostPinned,
            ResidencyDomain::CacheOwner,
            EventDedupPolicy::SetLike,
            remove_data(&[1, 2, 3]),
        )
        .expect("CacheOwner removes bypass Worker refcounting");
    assert_eq!(
        result.block_hashes,
        vec![
            ExternalSequenceBlockHash(1),
            ExternalSequenceBlockHash(2),
            ExternalSequenceBlockHash(3),
        ]
    );
    assert!(
        filter
            .filter_remove_in_domain(
                0,
                StorageTier::HostPinned,
                ResidencyDomain::CacheOwner,
                EventDedupPolicy::SetLike,
                remove_data(&[]),
            )
            .is_none()
    );

    let mut refcounted = EventDedupFilter::new();
    for _ in 0..2 {
        refcounted.track_store_in_domain(
            0,
            StorageTier::HostPinned,
            ResidencyDomain::CacheOwner,
            EventDedupPolicy::RefCounted,
            &data,
        );
    }
    assert!(
        refcounted
            .filter_remove_in_domain(
                0,
                StorageTier::HostPinned,
                ResidencyDomain::CacheOwner,
                EventDedupPolicy::RefCounted,
                remove_data(&[1, 2, 3]),
            )
            .is_none()
    );
    assert_eq!(
        refcounted
            .filter_remove_in_domain(
                0,
                StorageTier::HostPinned,
                ResidencyDomain::CacheOwner,
                EventDedupPolicy::RefCounted,
                remove_data(&[1, 2, 3]),
            )
            .expect("refcounted CacheOwner removes pass only at zero")
            .block_hashes,
        result.block_hashes
    );
}

#[test]
fn duplicate_removes_are_filtered() {
    let mut filter = EventDedupFilter::new();

    // Store same hash twice
    filter.track_store(0, StorageTier::Device, &store_data(&[1]));
    filter.track_store(0, StorageTier::Device, &store_data(&[1]));

    // First remove — refcount 2→1, filtered out
    let result = filter.filter_remove(0, StorageTier::Device, remove_data(&[1]));
    assert!(result.is_none());

    // Second remove — refcount 1→0, passes through
    let result = filter.filter_remove(0, StorageTier::Device, remove_data(&[1]));
    assert!(result.is_some());
    assert_eq!(result.unwrap().block_hashes.len(), 1);
}

#[test]
fn only_repeated_stores_keep_a_count() {
    let mut filter = EventDedupFilter::new();

    filter.track_store(0, StorageTier::Device, &store_data(&[1, 2, 3]));
    assert_eq!(filter.repeated_hashes(), 0);

    // Two repeats of hash 2 share one count entry.
    filter.track_store(0, StorageTier::Device, &store_data(&[2]));
    filter.track_store(0, StorageTier::Device, &store_data(&[2]));
    assert_eq!(filter.repeated_hashes(), 1);

    // The first two removes are filtered out; the second drops the count entry.
    let result = filter.filter_remove(0, StorageTier::Device, remove_data(&[2]));
    assert!(result.is_none());
    assert_eq!(filter.repeated_hashes(), 1);
    let result = filter.filter_remove(0, StorageTier::Device, remove_data(&[2]));
    assert!(result.is_none());
    assert_eq!(filter.repeated_hashes(), 0);

    // The third remove passes the hash through.
    let result = filter.filter_remove(0, StorageTier::Device, remove_data(&[2]));
    assert_eq!(
        result.unwrap().block_hashes,
        vec![ExternalSequenceBlockHash(2)]
    );
}

#[test]
fn store_remove_store_cycle() {
    let mut filter = EventDedupFilter::new();

    // Store hash 1
    filter.track_store(0, StorageTier::Device, &store_data(&[1]));

    // Remove hash 1 — refcount 1→0, passes through
    let result = filter.filter_remove(0, StorageTier::Device, remove_data(&[1]));
    assert!(result.is_some());

    // Store hash 1 again — refcount starts fresh at 1
    filter.track_store(0, StorageTier::Device, &store_data(&[1]));

    // Remove again — refcount 1→0, passes through
    let result = filter.filter_remove(0, StorageTier::Device, remove_data(&[1]));
    assert!(result.is_some());
}

#[test]
fn clear_resets_only_the_emitting_rank() {
    let mut filter = EventDedupFilter::new();

    // Store on rank 0 and rank 1
    filter.track_store(0, StorageTier::Device, &store_data(&[1, 2]));
    filter.track_store(0, StorageTier::Device, &store_data(&[1, 2]));
    filter.track_store(1, StorageTier::Device, &store_data(&[1, 2]));
    filter.track_store(1, StorageTier::Device, &store_data(&[1, 2]));

    filter.clear_rank(0);

    // The cleared rank passes through defensively because its refcounts are gone.
    let result = filter.filter_remove(0, StorageTier::Device, remove_data(&[1]));
    assert!(result.is_some());

    // The sibling rank still has two references and filters its first remove.
    let result = filter.filter_remove(1, StorageTier::Device, remove_data(&[1]));
    assert!(result.is_none());
}

#[test]
fn mixed_blocks_in_single_remove() {
    let mut filter = EventDedupFilter::new();

    // Hash 1: stored twice (refcount 2)
    filter.track_store(0, StorageTier::Device, &store_data(&[1]));
    filter.track_store(0, StorageTier::Device, &store_data(&[1]));

    // Hash 2: stored once (refcount 1)
    filter.track_store(0, StorageTier::Device, &store_data(&[2]));

    // Hash 3: stored twice (refcount 2)
    filter.track_store(0, StorageTier::Device, &store_data(&[3]));
    filter.track_store(0, StorageTier::Device, &store_data(&[3]));

    // Remove all three — only hash 2 (refcount 1→0) passes through
    let result = filter.filter_remove(0, StorageTier::Device, remove_data(&[1, 2, 3]));
    assert!(result.is_some());
    let result = result.unwrap();
    assert_eq!(result.block_hashes.len(), 1);
    assert_eq!(result.block_hashes[0], ExternalSequenceBlockHash(2));
}

#[test]
fn same_hash_on_different_ranks_are_independent() {
    let mut filter = EventDedupFilter::new();

    // Store hash 1 on rank 0 (twice) and rank 1 (once)
    filter.track_store(0, StorageTier::Device, &store_data(&[1]));
    filter.track_store(0, StorageTier::Device, &store_data(&[1]));
    filter.track_store(1, StorageTier::Device, &store_data(&[1]));

    // Remove hash 1 on rank 1 — refcount 1→0, passes through
    let result = filter.filter_remove(1, StorageTier::Device, remove_data(&[1]));
    assert!(result.is_some());

    // Remove hash 1 on rank 0 — refcount 2→1, filtered out
    let result = filter.filter_remove(0, StorageTier::Device, remove_data(&[1]));
    assert!(result.is_none());

    // Remove hash 1 on rank 0 again — refcount 1→0, passes through
    let result = filter.filter_remove(0, StorageTier::Device, remove_data(&[1]));
    assert!(result.is_some());
}

/// The publisher, direct listener and state agent all admit through `admit`.
#[test]
fn admit_keeps_canonical_and_recurrent_events_out_of_attention_counts() {
    let policy = EventDedupPolicy::RefCounted;
    let event = |data| {
        PlacementEvent::local_gpu(
            7,
            KvCacheEvent {
                event_id: 0,
                data,
                dp_rank: 0,
            },
        )
    };
    let mut filter = EventDedupFilter::new();
    filter
        .admit(policy, event(KvCacheEventData::Stored(store_data(&[1]))))
        .unwrap();

    // A recurrent checkpoint or a canonical store at that hash adds no reference.
    let mut recurrent = event(KvCacheEventData::Stored(store_data(&[1])));
    recurrent.placement.kv_cache_group = Some(KvCacheGroupTag {
        kind: KvCacheGroupKind::RecurrentCheckpoint,
    });
    assert!(filter.admit(policy, recurrent).is_some());
    let mut canonical = event(KvCacheEventData::Stored(store_data(&[1])));
    canonical.block_id_mapping = Some(Box::default());
    assert!(filter.admit(policy, canonical).is_some());
    let removed = filter
        .admit(policy, event(KvCacheEventData::Removed(remove_data(&[1]))))
        .unwrap();
    assert_eq!(
        removed.event.data,
        KvCacheEventData::Removed(remove_data(&[1]))
    );

    // A canonical removal with no routing blocks left still carries its aliases.
    let mut alias_only = event(KvCacheEventData::Removed(remove_data(&[])));
    alias_only.block_id_mapping = Some(Box::new(BlockIdMappingUpdate {
        stored: Vec::new(),
        removed: vec![ExternalSequenceBlockHash(9)],
    }));
    assert_eq!(filter.admit(policy, alias_only.clone()), Some(alias_only));
    assert_eq!(
        filter.admit(policy, event(KvCacheEventData::Removed(remove_data(&[])))),
        None
    );
}

#[test]
fn tier_scoped_clear_keeps_the_other_tiers_refcounts() {
    let mut filter = EventDedupFilter::new();
    for tier in [StorageTier::Device, StorageTier::HostPinned] {
        filter.track_store(0, tier, &store_data(&[1]));
        filter.track_store(0, tier, &store_data(&[1]));
    }

    filter.clear_rank_domain(
        0,
        ResidencyDomain::Worker,
        Some(StorageTier::Device),
        EventDedupPolicy::RefCounted,
    );

    // The device counts are gone, so its remove passes through defensively.
    assert!(
        filter
            .filter_remove(0, StorageTier::Device, remove_data(&[1]))
            .is_some()
    );
    // Host memory still holds two references and filters its first remove.
    assert!(
        filter
            .filter_remove(0, StorageTier::HostPinned, remove_data(&[1]))
            .is_none()
    );
}
