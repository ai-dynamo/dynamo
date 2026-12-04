// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Checkpoint residency for hybrid (attention + recurrent state) models.
//!
//! For the main-attention group a positional block hash names a reusable
//! block. For the recurrent (Mamba / GDN / linear-attention) groups it names
//! the state checkpoint at that boundary. A hybrid engine can resume a prefix
//! only at a boundary where every recurrent group holds its state, so an
//! attention-only match overestimates the reusable prefix and over-sizes KV
//! transfer hints (ai-dynamo/dynamo#16794).
//!
//! The worker joins the engine's per-group events and publishes one tagged
//! event per complete checkpoint (`ZmqEventNormalizer` in `dynamo-kv-events`).
//! This table records which owner holds which checkpoint in which tier.
//! Tagged events update that membership, never attention edges. An owner
//! with no resident checkpoint is still known as hybrid, and that survives
//! dumps.

use std::collections::hash_map::Entry;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use dashmap::DashMap;
use parking_lot::{Mutex, RwLock};
use rustc_hash::{FxBuildHasher, FxHashMap};

use crate::prelude::{
    ExternalSequenceBlockHash, KvCacheEvent, KvCacheEventData, KvCacheGroupKind, KvCacheGroupTag,
    KvCacheStoreData, KvCacheStoredBlockData, LocalBlockHash, ResetScope, ResidencyDomain,
    ResidencyOwner, RouterEvent, StorageTier, WorkerId, WorkerWithDpRank,
};

fn tier_index(tier: StorageTier) -> usize {
    match tier {
        StorageTier::Device => 0,
        StorageTier::HostPinned => 1,
        StorageTier::Disk => 2,
        StorageTier::External => 3,
    }
}

/// One bit per storage tier.
type TierMask = u8;

fn tier_bit(tier: StorageTier) -> TierMask {
    1 << tier_index(tier)
}

#[derive(Debug, Default)]
struct OwnerPresence {
    /// The owner's complete checkpoints: hash to the tiers that hold it.
    complete_checkpoints: FxHashMap<u64, TierMask>,
    /// Set by the owner's removal. An event that still reaches this
    /// registration is dropped, and a dump leaves the owner out.
    is_retired: bool,
}

// A bucket of `complete_checkpoints` is all the table stores per (checkpoint,
// owner), on routers and on workers: nine bytes of data, sixteen with
// padding.
const _: () = assert!(std::mem::size_of::<(u64, TierMask)>() == 16);

impl OwnerPresence {
    /// Record the checkpoint on the tier. A repeat changes nothing.
    fn store(&mut self, hash: u64, tier: StorageTier) {
        *self.complete_checkpoints.entry(hash).or_default() |= tier_bit(tier);
    }

    /// Drop the checkpoint from the tier, and its entry with its last tier.
    fn remove(&mut self, hash: u64, tier: StorageTier) {
        if let Entry::Occupied(mut entry) = self.complete_checkpoints.entry(hash) {
            *entry.get_mut() &= !tier_bit(tier);
            if *entry.get() == 0 {
                entry.remove();
            }
        }
    }

    /// Forget every checkpoint and give the map's memory back.
    fn clear(&mut self) {
        self.complete_checkpoints = FxHashMap::default();
    }
}

/// An owner a removal retired, with the registration it retired.
type RetiredOwner = (ResidencyOwner, Arc<RwLock<OwnerPresence>>);

/// The owners whose checkpoints a clear invalidates: at most one worker rank
/// and one cache owner.
pub(crate) fn cleared_owners(event: &RouterEvent) -> [Option<ResidencyOwner>; 2] {
    let Ok(Some(scope)) = event.reset_scope() else {
        return [None, None];
    };
    let worker = matches!(
        scope,
        ResetScope::All | ResetScope::Domain(ResidencyDomain::Worker)
    )
    .then(|| ResidencyOwner::worker(WorkerWithDpRank::new(event.worker_id, event.event.dp_rank)));
    let cache_owner = matches!(
        scope,
        ResetScope::All | ResetScope::Domain(ResidencyDomain::CacheOwner)
    )
    .then_some(event.state_source)
    .flatten()
    .map(ResidencyOwner::cache_owner);
    [worker, cache_owner]
}

#[derive(Debug, Default)]
pub struct KvCacheGroupResidency {
    /// The hybrid owners, each with its own checkpoints. The map is updated
    /// in place: a registration or a removal writes its own entry and copies
    /// nothing, and a reader holds an entry's shard for one lookup only,
    /// never while it takes another lock.
    owners: DashMap<ResidencyOwner, Arc<RwLock<OwnerPresence>>, FxBuildHasher>,
    /// Serializes registrations and unlistings, and counts the listed
    /// owners: the length of a `DashMap` locks every shard.
    registry_writer: Mutex<usize>,
    active: AtomicBool,
}

impl KvCacheGroupResidency {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    /// Whether the owner holds a complete checkpoint at `hash` on `tier`.
    #[cfg(test)]
    pub(crate) fn holds(
        &self,
        owner: ResidencyOwner,
        hash: ExternalSequenceBlockHash,
        tier: StorageTier,
    ) -> bool {
        self.owner(owner).is_some_and(|state| {
            state
                .read()
                .complete_checkpoints
                .get(&hash.0)
                .is_some_and(|mask| mask & tier_bit(tier) != 0)
        })
    }

    /// The owner's handle, copied out of the registry: the caller locks the
    /// owner, or writes the registry, with no registry shard held.
    fn owner(&self, owner: ResidencyOwner) -> Option<Arc<RwLock<OwnerPresence>>> {
        self.owners.get(&owner).map(|state| state.value().clone())
    }

    fn get_or_create(&self, owner: ResidencyOwner) -> Arc<RwLock<OwnerPresence>> {
        if let Some(state) = self.owner(owner) {
            return state;
        }
        // A removal unlists its owner under this lock, after it retired the
        // owner and cleared its checkpoints. An owner that is still listed
        // is returned as it is, so a replacement is created only once the
        // old registration takes no more events.
        let mut listed = self.registry_writer.lock();
        if let Some(state) = self.owner(owner) {
            return state;
        }
        let state = Arc::new(RwLock::new(OwnerPresence::default()));
        self.owners.insert(owner, state.clone());
        *listed += 1;
        self.active.store(true, Ordering::Relaxed);
        state
    }

    /// Declare that an owner publishes recurrent checkpoints, so that it is
    /// known as hybrid before its first one arrives. It stops being hybrid
    /// when it is removed.
    pub(crate) fn declare_layout(&self, owner: ResidencyOwner) {
        // An owner that is already declared takes one lookup: no registry
        // lock, and no reference count on its handle.
        if !self.owners.contains_key(&owner) {
            self.get_or_create(owner);
        }
    }

    /// Tagged events are consumed even if unsupported; never send them to attention.
    pub(crate) fn apply(&self, event: &RouterEvent) -> bool {
        let Some(tag) = event.kv_cache_group else {
            return false;
        };
        if tag.kind != KvCacheGroupKind::RecurrentCheckpoint {
            return true;
        }
        let Ok(owner) = event.residency_owner() else {
            return true;
        };
        match &event.event.data {
            KvCacheEventData::Stored(data) => {
                // Registers the owner as hybrid even when the event carries no
                // checkpoint, which is how a publisher announces itself.
                let state = self.get_or_create(owner);
                let mut state = state.write();
                if state.is_retired {
                    return true;
                }
                for block in &data.blocks {
                    state.store(block.block_hash.0, event.storage_tier);
                }
            }
            KvCacheEventData::Removed(data) => {
                if let Some(state) = self.owner(owner) {
                    let mut state = state.write();
                    if state.is_retired {
                        return true;
                    }
                    for hash in &data.block_hashes {
                        state.remove(hash.0, event.storage_tier);
                    }
                }
            }
            KvCacheEventData::Cleared => self.clear_event(event),
        }
        true
    }

    pub(crate) fn clear_event(&self, event: &RouterEvent) {
        for owner in cleared_owners(event).into_iter().flatten() {
            self.clear_checkpoints(owner);
        }
    }

    /// Forget an owner's checkpoints. The owner stays hybrid: a cache clear
    /// preserves the declared layout; it only invalidates checkpoints.
    pub(crate) fn clear_checkpoints(&self, owner: ResidencyOwner) {
        if let Some(state) = self.owner(owner) {
            state.write().clear();
        }
    }

    #[cfg(test)]
    pub(crate) fn clear_worker(&self, worker: WorkerWithDpRank) {
        self.clear_checkpoints(ResidencyOwner::worker(worker));
    }

    /// Retire one rank of a worker. The rank is its registry key, so it is
    /// looked up. Only the removal of a whole worker walks the registry, to
    /// find the worker's ranks.
    pub(crate) fn remove_worker_rank(&self, worker: WorkerWithDpRank) {
        let owner = ResidencyOwner::worker(worker);
        if let Some(state) = self.owner(owner) {
            let retired = [(owner, state)];
            self.retire(&retired);
            self.unlist(&retired);
        }
    }

    pub(crate) fn remove_worker(&self, worker_id: WorkerId) {
        let retired = self.retire_registered(|worker| worker.worker_id == worker_id);
        // Most removals name a worker this table never registered: a dense
        // fleet registers none. Nothing to lock then.
        if !retired.is_empty() {
            self.unlist(&retired);
        }
    }

    /// Retire the registered workers that match and clear their checkpoints,
    /// each under its own lock. The registry lock is not taken: the walk
    /// over a worker's checkpoints is the long part of a removal, and a
    /// registration or another removal does not wait for it.
    ///
    /// The workers stay listed until [`Self::unlist`]. A listed owner cannot
    /// be registered again, and an event for it finds it retired and is
    /// dropped.
    fn retire_registered(&self, matches: impl Fn(WorkerWithDpRank) -> bool) -> Vec<RetiredOwner> {
        // A table with no owner has none to retire, and a walk over the
        // registry locks each of its shards in turn, also when it is empty.
        if !self.is_active() {
            return Vec::new();
        }
        // The handles are copied out: no registry shard is held while an
        // owner is cleared.
        let retired: Vec<RetiredOwner> = self
            .owners
            .iter()
            .filter(
                |entry| matches!(entry.key(), ResidencyOwner::Worker(worker) if matches(*worker)),
            )
            .map(|entry| (*entry.key(), entry.value().clone()))
            .collect();
        self.retire(&retired);
        retired
    }

    /// Retire each owner and clear its checkpoints, under the owner's lock.
    fn retire(&self, owners: &[RetiredOwner]) {
        for (_, state) in owners {
            let mut state = state.write();
            // Another removal of the same worker may have got here first.
            if !state.is_retired {
                state.is_retired = true;
                state.clear();
            }
        }
    }

    /// Drop retired owners from the registry. Each is dropped only while
    /// the registry still lists the registration that was retired: when two
    /// removals of one worker overlap, the worker may have registered again
    /// by the time the second gets here.
    fn unlist(&self, retired: &[RetiredOwner]) {
        let mut listed = self.registry_writer.lock();
        for (owner, state) in retired {
            let unlisted = self
                .owners
                .remove_if(owner, |_, registered| Arc::ptr_eq(registered, state));
            if unlisted.is_some() {
                *listed -= 1;
            }
        }
        self.active.store(*listed != 0, Ordering::Relaxed);
    }

    /// One store per owner and tier. An owner's home tier is dumped even when
    /// empty: that an owner is hybrid and holds no checkpoint must survive
    /// recovery. An owner that a removal has retired and not yet unlisted is
    /// left out: where the dump is replayed, its empty store would register
    /// the removed worker again.
    pub fn dump_events(&self) -> Vec<RouterEvent> {
        const TIERS: [StorageTier; 4] = [
            StorageTier::Device,
            StorageTier::HostPinned,
            StorageTier::Disk,
            StorageTier::External,
        ];
        // The handles are copied out: no registry shard is held while an
        // owner's lock is taken.
        let owners: Vec<_> = self
            .owners
            .iter()
            .map(|entry| (*entry.key(), entry.value().clone()))
            .collect();
        let mut out = Vec::new();
        for (owner, state) in owners {
            // The owner's checkpoints are copied out under its lock, which
            // the owner's events wait for: one allocation, sized up front,
            // and sixteen bytes per checkpoint. The per-tier blocks and the
            // events are built once the lock is released.
            let checkpoints: Vec<(u64, TierMask)> = {
                let state = state.read();
                if state.is_retired {
                    continue;
                }
                state
                    .complete_checkpoints
                    .iter()
                    .map(|(&hash, &mask)| (hash, mask))
                    .collect()
            };
            let mut tier_blocks: [Vec<KvCacheStoredBlockData>; 4] = Default::default();
            for (hash, mask) in checkpoints {
                for (blocks, tier) in tier_blocks.iter_mut().zip(TIERS) {
                    if mask & tier_bit(tier) != 0 {
                        blocks.push(KvCacheStoredBlockData {
                            block_hash: ExternalSequenceBlockHash(hash),
                            tokens_hash: LocalBlockHash(0),
                            mm_extra_info: None,
                        });
                    }
                }
            }
            let home_tier = match owner {
                ResidencyOwner::Worker(_) => StorageTier::Device,
                ResidencyOwner::CacheOwner(_) => StorageTier::HostPinned,
            };
            for (blocks, tier) in tier_blocks.into_iter().zip(TIERS) {
                if matches!(owner, ResidencyOwner::CacheOwner(_)) && tier == StorageTier::Device {
                    continue;
                }
                if blocks.is_empty() && tier != home_tier {
                    continue;
                }
                let event = KvCacheEvent {
                    event_id: 0,
                    dp_rank: match owner {
                        ResidencyOwner::Worker(w) => w.dp_rank,
                        _ => 0,
                    },
                    data: KvCacheEventData::Stored(KvCacheStoreData {
                        parent_hash: None,
                        start_position: None,
                        blocks,
                    }),
                };
                let event = match owner {
                    ResidencyOwner::Worker(w) => {
                        RouterEvent::with_storage_tier(w.worker_id, event, tier)
                    }
                    ResidencyOwner::CacheOwner(source) => {
                        RouterEvent::with_cache_owner(0, event, tier, source)
                    }
                };
                out.push(event.with_kv_cache_group(KvCacheGroupTag {
                    kind: KvCacheGroupKind::RecurrentCheckpoint,
                }));
            }
        }
        out
    }

    pub fn is_hybrid(&self, worker: WorkerWithDpRank) -> bool {
        self.owners.contains_key(&ResidencyOwner::worker(worker))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::KvCacheRemoveData;

    fn checkpoint(worker: WorkerWithDpRank, tier: StorageTier, hash: u64) -> RouterEvent {
        RouterEvent::with_storage_tier(
            worker.worker_id,
            KvCacheEvent {
                event_id: 1,
                dp_rank: worker.dp_rank,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: None,
                    start_position: None,
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(hash),
                        tokens_hash: LocalBlockHash(0),
                        mm_extra_info: None,
                    }],
                }),
            },
            tier,
        )
        .with_kv_cache_group(KvCacheGroupTag {
            kind: KvCacheGroupKind::RecurrentCheckpoint,
        })
    }

    fn has_checkpoint(
        table: &KvCacheGroupResidency,
        owner: ResidencyOwner,
        hash: u64,
        tier: StorageTier,
    ) -> bool {
        table.holds(owner, ExternalSequenceBlockHash(hash), tier)
    }

    /// Removing a worker the table never registered takes no registry lock,
    /// held here as a registration holds it, and leaves the registered ones.
    #[test]
    fn removing_an_unregistered_worker_leaves_the_registry_as_it_is() {
        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(1, 0);
        table.declare_layout(ResidencyOwner::worker(worker));
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let _held = table.registry_writer.lock();
            scope.spawn(|| {
                table.remove_worker(2);
                table.remove_worker_rank(WorkerWithDpRank::new(1, 1));
                sender.send(()).unwrap()
            });
            receiver
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("the removal waited for the registry lock")
        });
        assert!(table.is_hybrid(worker) && table.is_active());

        table.remove_worker_rank(worker);
        assert!(!table.is_hybrid(worker) && !table.is_active());
        // An empty table has no owner to look for.
        assert!(table.retire_registered(|_| true).is_empty());
    }

    /// A removal clears its worker's checkpoints without the registry lock,
    /// held here as a registration holds it. The worker stays listed, as a
    /// retired owner, until it is unlisted.
    #[test]
    fn a_removal_clears_its_checkpoints_without_the_registry_lock() {
        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(7, 0);
        let owner = ResidencyOwner::worker(worker);
        table.apply(&checkpoint(worker, StorageTier::Device, 11));
        let (sender, receiver) = std::sync::mpsc::channel();
        let retired = std::thread::scope(|scope| {
            let _held = table.registry_writer.lock();
            scope.spawn(|| {
                sender
                    .send(table.retire_registered(|known| known == worker))
                    .unwrap()
            });
            receiver
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("the removal waited for the registry lock")
        });
        assert_eq!(retired.len(), 1);
        let holds_nothing = || {
            let state = table.owner(owner).unwrap();
            let state = state.read();
            state.is_retired && state.complete_checkpoints.is_empty()
        };
        // Still listed and retired: an event for it is dropped.
        assert!(table.is_hybrid(worker));
        assert!(holds_nothing());
        table.apply(&checkpoint(worker, StorageTier::Device, 22));
        assert!(holds_nothing());

        table.unlist(&retired);
        assert!(!table.is_hybrid(worker) && !table.is_active());
        table.apply(&checkpoint(worker, StorageTier::Device, 22));
        assert!(has_checkpoint(&table, owner, 22, StorageTier::Device));
    }

    /// Two removals of one worker overlap, and the worker registers again
    /// before the second one unlists. That registration stays.
    #[test]
    fn a_removal_unlists_only_the_registration_it_retired() {
        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(7, 0);
        let owner = ResidencyOwner::worker(worker);
        table.apply(&checkpoint(worker, StorageTier::Device, 11));
        let first = table.retire_registered(|known| known == worker);
        let second = table.retire_registered(|known| known == worker);
        assert_eq!((first.len(), second.len()), (1, 1));
        table.unlist(&first);
        assert!(!table.is_hybrid(worker));

        table.apply(&checkpoint(worker, StorageTier::Device, 22));
        let registered = table.owner(owner).unwrap();
        table.unlist(&second);
        assert!(Arc::ptr_eq(&registered, &table.owner(owner).unwrap()));
        assert!(table.is_hybrid(worker) && table.is_active());
        assert!(has_checkpoint(&table, owner, 22, StorageTier::Device));

        // The count of listed owners follows only what was unlisted.
        table.remove_worker_rank(worker);
        assert!(!table.is_hybrid(worker) && !table.is_active());
    }

    /// A dump taken between the two steps of a removal, while the worker is
    /// retired and still listed, does not name it. Its home-tier store would
    /// otherwise make the worker hybrid again where the dump is replayed.
    #[test]
    fn a_dump_leaves_out_a_worker_that_is_retired_and_still_listed() {
        let table = KvCacheGroupResidency::new();
        let leaving = WorkerWithDpRank::new(7, 0);
        let staying = WorkerWithDpRank::new(8, 0);
        table.apply(&checkpoint(leaving, StorageTier::Device, 11));
        table.apply(&checkpoint(staying, StorageTier::Device, 22));

        let retired = table.retire_registered(|known| known == leaving);
        assert!(table.is_hybrid(leaving), "the worker is still listed");
        let restored = KvCacheGroupResidency::new();
        for event in table.dump_events() {
            assert_ne!(event.worker_id, leaving.worker_id);
            restored.apply(&event);
        }
        assert!(!restored.is_hybrid(leaving));
        assert!(has_checkpoint(
            &restored,
            ResidencyOwner::worker(staying),
            22,
            StorageTier::Device
        ));
        table.unlist(&retired);
    }

    /// One owner through its life: announced without a checkpoint, dumped and
    /// restored, cleared, and retired.
    #[test]
    fn an_owner_stays_hybrid_through_dump_and_clear_until_it_retires() {
        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(7, 2);
        let owner = ResidencyOwner::worker(worker);
        let restore = |table: &KvCacheGroupResidency| {
            let restored = KvCacheGroupResidency::new();
            for event in table.dump_events() {
                restored.apply(&event);
            }
            restored
        };
        // What a publisher sends at startup: a tagged store that names no checkpoint.
        let mut announce = checkpoint(worker, StorageTier::Device, 11);
        announce.event.data = KvCacheEventData::Stored(KvCacheStoreData {
            parent_hash: None,
            start_position: None,
            blocks: Vec::new(),
        });
        assert!(table.apply(&announce));
        assert!(table.is_hybrid(worker));

        // A dump carries an owner that holds no checkpoint...
        let restored = restore(&table);
        assert!(restored.is_hybrid(worker));
        assert!(!has_checkpoint(&restored, owner, 11, StorageTier::Device));

        // ...and each checkpoint in its own tier.
        table.apply(&checkpoint(worker, StorageTier::Device, 11));
        table.apply(&checkpoint(worker, StorageTier::HostPinned, 22));
        let restored = restore(&table);
        for (hash, tier, other) in [
            (11, StorageTier::Device, StorageTier::HostPinned),
            (22, StorageTier::HostPinned, StorageTier::Device),
        ] {
            assert!(has_checkpoint(&restored, owner, hash, tier));
            assert!(!has_checkpoint(&restored, owner, hash, other));
        }

        // A cache clear, as an event or from the host, drops the checkpoints
        // and keeps the owner hybrid.
        table.clear_event(&RouterEvent::new(
            worker.worker_id,
            KvCacheEvent {
                event_id: 2,
                dp_rank: worker.dp_rank,
                data: KvCacheEventData::Cleared,
            },
        ));
        restored.clear_worker(worker);
        for cleared in [&table, &restored] {
            assert!(cleared.is_hybrid(worker));
            assert!(!has_checkpoint(cleared, owner, 11, StorageTier::Device));
            assert!(!has_checkpoint(cleared, owner, 22, StorageTier::HostPinned));
        }

        // Retirement removes the owner, by rank or by worker.
        restored.remove_worker_rank(worker);
        assert!(!restored.is_hybrid(worker));
        table.remove_worker(7);
        assert!(!table.is_active() && !restored.is_active());
    }

    /// One hash on Device and HostPinned, for two ranks of a worker: each tier
    /// and rank is tracked on its own, and a repeated event changes nothing.
    #[test]
    fn tiers_and_dp_ranks_are_tracked_separately_and_repeats_change_nothing() {
        let table = KvCacheGroupResidency::new();
        let first = WorkerWithDpRank::new(7, 0);
        let second = WorkerWithDpRank::new(7, 1);
        let owners = [first, second].map(ResidencyOwner::worker);
        let hash = ExternalSequenceBlockHash(11);
        // The owners that hold the hash on a tier.
        let held = |tier| {
            owners
                .iter()
                .copied()
                .filter(|owner| table.holds(*owner, hash, tier))
                .collect::<Vec<_>>()
        };
        table.declare_layout(owners[0]);
        assert!(table.is_hybrid(first));
        assert!(held(StorageTier::Device).is_empty());

        // Device on both ranks, host memory on the first; each store twice.
        for _ in 0..2 {
            for worker in [first, second] {
                table.apply(&checkpoint(worker, StorageTier::Device, 11));
            }
            table.apply(&checkpoint(first, StorageTier::HostPinned, 11));
        }
        assert_eq!(held(StorageTier::Device), owners);
        assert_eq!(held(StorageTier::HostPinned), [owners[0]]);

        // A removal names its tier. Repeating it, or its hash, changes
        // nothing more.
        let mut removal = checkpoint(first, StorageTier::Device, 11);
        removal.event.data = KvCacheEventData::Removed(KvCacheRemoveData {
            block_hashes: vec![hash, hash],
        });
        table.apply(&removal);
        table.apply(&removal);
        assert_eq!(held(StorageTier::Device), [owners[1]]);
        assert_eq!(held(StorageTier::HostPinned), [owners[0]]);

        // Retiring one rank leaves the other's checkpoints.
        table.remove_worker_rank(first);
        assert_eq!(held(StorageTier::Device), [owners[1]]);
        assert!(held(StorageTier::HostPinned).is_empty());
        table.remove_worker(7);
        assert!(held(StorageTier::Device).is_empty());
        assert!(!table.is_active());
    }

    #[test]
    fn unknown_group_kind_is_consumed_without_mutation() {
        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(7, 0);
        let mut event = checkpoint(worker, StorageTier::Device, 11);
        event.kv_cache_group.as_mut().unwrap().kind = KvCacheGroupKind::Unknown;
        assert!(table.apply(&event));
        assert!(!table.is_active());
    }

    #[test]
    fn a_declared_owner_keeps_its_checkpoints_until_it_is_removed() {
        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(7, 0);
        let owner = ResidencyOwner::worker(worker);
        // An owner known only from its events keeps them when it is declared.
        table.apply(&checkpoint(worker, StorageTier::Device, 11));
        table.declare_layout(owner);
        table.declare_layout(owner);
        assert!(table.is_hybrid(worker));
        assert!(has_checkpoint(&table, owner, 11, StorageTier::Device));

        // It stops being hybrid when it is removed.
        table.remove_worker_rank(worker);
        assert!(!table.is_hybrid(worker));
        assert!(!table.is_active());
        assert!(!has_checkpoint(&table, owner, 11, StorageTier::Device));
    }

    /// A worker and a cache owner hold the same checkpoint, through a dump
    /// and its replay. Clearing the cache owner leaves the worker's.
    #[test]
    fn a_cache_owner_s_clear_leaves_the_worker_s_checkpoint() {
        use dynamo_router_protocol::identity::{
            CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
            RoutingScopeId, StableDpSlotId,
        };

        let source = CacheOwnerId::new(
            PoolId::new(
                IndexerDomainId::new(
                    CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                    RoutingScopeId::new([2; 16], IdentitySource::Explicit),
                ),
                ClusterId::new(3),
            ),
            StableDpSlotId::new([4; 16], IdentitySource::Explicit),
        );
        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(7, 0);
        let worker_owner = ResidencyOwner::worker(worker);
        let cache_owner = ResidencyOwner::cache_owner(source);
        let event = checkpoint(worker, StorageTier::HostPinned, 11);
        table.apply(&event);
        let tag = event.kv_cache_group;
        let mut event =
            RouterEvent::with_cache_owner(7, event.event, StorageTier::HostPinned, source);
        event.kv_cache_group = tag;
        table.apply(&event);
        for owner in [worker_owner, cache_owner] {
            assert!(has_checkpoint(&table, owner, 11, StorageTier::HostPinned));
        }

        let restored = KvCacheGroupResidency::new();
        for event in table.dump_events() {
            restored.apply(&event);
        }
        restored.clear_event(&RouterEvent::with_cache_owner(
            0,
            KvCacheEvent {
                event_id: 2,
                dp_rank: 0,
                data: KvCacheEventData::Cleared,
            },
            StorageTier::HostPinned,
            source,
        ));
        // The cache owner stays registered and holds nothing.
        assert!(restored.owner(cache_owner).is_some());
        assert!(!has_checkpoint(
            &restored,
            cache_owner,
            11,
            StorageTier::HostPinned
        ));
        assert!(has_checkpoint(
            &restored,
            worker_owner,
            11,
            StorageTier::HostPinned
        ));
    }

    /// A store after a removal registers the worker anew. The registration
    /// that was retired stays retired, and its checkpoints are gone.
    #[test]
    fn a_store_after_a_removal_registers_the_worker_anew() {
        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(7, 0);
        let owner = ResidencyOwner::worker(worker);
        table.apply(&checkpoint(worker, StorageTier::Device, 11));
        let old = table.owner(owner).unwrap();
        table.remove_worker_rank(worker);
        table.apply(&checkpoint(worker, StorageTier::Device, 22));
        assert!(old.read().is_retired);
        assert!(!Arc::ptr_eq(&old, &table.owner(owner).unwrap()));
        assert!(old.read().complete_checkpoints.is_empty());
        assert!(!has_checkpoint(&table, owner, 11, StorageTier::Device));
        assert!(has_checkpoint(&table, owner, 22, StorageTier::Device));
    }

    /// Two workers store and retire while a reader asks about one of them.
    /// Each ends with its removal, so no owner is left listed.
    #[test]
    fn concurrent_owner_updates_and_retirement_leave_no_owner_listed() {
        use std::sync::Barrier;
        use std::thread;

        let table = Arc::new(KvCacheGroupResidency::new());
        let barrier = Arc::new(Barrier::new(3));
        let mut writers = Vec::new();
        for id in [7, 8] {
            let table = table.clone();
            let barrier = barrier.clone();
            writers.push(thread::spawn(move || {
                let worker = WorkerWithDpRank::new(id, 0);
                barrier.wait();
                for hash in 0..128 {
                    table.apply(&checkpoint(worker, StorageTier::Device, hash));
                    if hash % 7 == 0 {
                        table.remove_worker_rank(worker);
                    }
                }
                table.remove_worker_rank(worker);
            }));
        }
        barrier.wait();
        let read = ResidencyOwner::worker(WorkerWithDpRank::new(7, 0));
        for _ in 0..256 {
            let _ = table.holds(read, ExternalSequenceBlockHash(11), StorageTier::Device);
        }
        for writer in writers {
            writer.join().unwrap();
        }
        assert!(!table.is_active());
        assert!(table.owners.is_empty());
    }

    #[test]
    fn concurrent_same_owner_store_and_retirement_leave_no_checkpoints() {
        use std::sync::Barrier;
        use std::thread;

        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(7, 0);
        let barrier = Barrier::new(3);
        thread::scope(|scope| {
            scope.spawn(|| {
                barrier.wait();
                for hash in 0..256 {
                    table.apply(&checkpoint(worker, StorageTier::Device, hash));
                }
            });
            scope.spawn(|| {
                barrier.wait();
                for _ in 0..128 {
                    table.remove_worker_rank(worker);
                }
            });
            barrier.wait();
            let owner = ResidencyOwner::worker(worker);
            for hash in 0..256 {
                let _ = table.holds(owner, ExternalSequenceBlockHash(hash), StorageTier::Device);
            }
        });
        table.remove_worker_rank(worker);
        assert!(!table.is_active());
        assert!(table.owners.is_empty());
    }

    /// The engine's per-group events through the worker's normalizer into this
    /// table: one checkpoint once the last group arrives, gone when one leaves.
    #[test]
    fn vllm_group_events_reach_presence_as_one_checkpoint() {
        use dynamo_kv_events::zmq_wire::{RawKvEvent, ZmqEventNormalizer, decode_event_batch};
        use rmp_serde::from_slice;

        let store = |group: u32| -> RawKvEvent {
            let payload = serde_json::json!([0.0, [{
                "type": "BlockStored", "block_hashes": [333], "parent_block_hash": 222,
                "token_ids": [], "block_size": 576, "medium": "CPU", "group_idx": group,
                "kv_cache_spec_kind": "mamba"
            }], 0]);
            let wire = rmp_serde::to_vec_named(&payload).unwrap();
            decode_event_batch(&wire).unwrap().events.remove(0)
        };
        let remove = |group: u32| -> RawKvEvent {
            from_slice(
                &rmp_serde::to_vec_named(&serde_json::json!({
                    "type": "BlockRemoved", "block_hashes": [333], "medium": "CPU",
                    "group_idx": group
                }))
                .unwrap(),
            )
            .unwrap()
        };
        let worker = WorkerWithDpRank::new(7, 0);
        assert!(
            ZmqEventNormalizer::new(576)
                .preprocess(store(0), worker)
                .is_none(),
            "default publisher must not emit tagged events"
        );
        let mut normalizer = ZmqEventNormalizer::new(576).with_recurrent_groups(Some(vec![0, 1]));
        assert!(
            normalizer.normalize(store(0), 1, worker).is_none(),
            "one of two groups is not a checkpoint"
        );
        let stored = normalizer
            .normalize(store(1), 1, worker)
            .unwrap()
            .into_router_event()
            .unwrap();
        let KvCacheEventData::Stored(data) = &stored.event.data else {
            panic!("store");
        };
        assert_eq!(data.blocks.len(), 1);
        assert_eq!(data.blocks[0].block_hash, ExternalSequenceBlockHash(333));
        assert!(!stored.targets_primary().unwrap());
        let presence = KvCacheGroupResidency::new();
        presence.apply(&stored);
        let has_checkpoint = || {
            presence.holds(
                stored.residency_owner().unwrap(),
                ExternalSequenceBlockHash(333),
                StorageTier::HostPinned,
            )
        };
        assert!(has_checkpoint());
        let removed = normalizer
            .normalize(remove(0), 2, worker)
            .unwrap()
            .into_router_event()
            .unwrap();
        presence.apply(&removed);
        assert!(!has_checkpoint());
        assert!(
            normalizer.normalize(remove(1), 3, worker).is_none(),
            "the checkpoint was already gone"
        );
    }

    /// The worker joins its recurrent groups and this table records one event
    /// per checkpoint. Drive the join and a per-group reference, which calls a
    /// checkpoint complete where every group is resident in one tier, with
    /// the same random stream of engine events, and require the same complete
    /// checkpoints after every event.
    #[test]
    fn joined_group_events_match_a_per_group_reference() {
        use dynamo_kv_events::zmq_wire::{
            BlockHashValue, KvCacheSpecKind, RawKvEvent, ZmqEventNormalizer,
        };

        const GROUPS: u32 = 3;
        const HASHES: u64 = 12;
        let tiers = [
            (None, StorageTier::Device),
            (Some("CPU"), StorageTier::HostPinned),
        ];
        let worker = WorkerWithDpRank::new(7, 0);
        let owner = ResidencyOwner::worker(worker);
        let mut normalizer =
            ZmqEventNormalizer::new(4).with_recurrent_groups(Some((0..GROUPS).collect()));
        let table = KvCacheGroupResidency::new();
        // The per-group reference: (hash, tier) to the copies each group
        // holds there. The engine reports a removal per stored copy.
        let mut reference: FxHashMap<(u64, StorageTier), [u32; GROUPS as usize]> =
            FxHashMap::default();
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        let (mut published, mut complete_seen) = (0u32, 0u32);
        for step in 0..4_000u64 {
            let (medium, tier) = tiers[next(2) as usize];
            let group = next(u64::from(GROUPS)) as u32;
            let first = 1 + next(HASHES - 2);
            let hashes: Vec<u64> = (first..=first + next(3)).collect();
            let block_hashes = hashes
                .iter()
                .map(|&hash| BlockHashValue::Unsigned(hash))
                .collect();
            let raw = match next(400) {
                0 => {
                    reference.clear();
                    RawKvEvent::AllBlocksCleared { ownership: None }
                }
                1..=185 => {
                    for &hash in &hashes {
                        reference.entry((hash, tier)).or_default()[group as usize] += 1;
                    }
                    RawKvEvent::BlockStored {
                        block_hashes,
                        parent_block_hash: None,
                        token_ids: Vec::new(),
                        block_size: 4,
                        medium: medium.map(str::to_string),
                        lora_name: None,
                        cache_namespace: None,
                        block_mm_infos: None,
                        is_eagle: None,
                        group_idx: Some(group),
                        kv_cache_spec_kind: Some(KvCacheSpecKind::Mamba),
                        kv_cache_spec_sliding_window: None,
                        locality: None,
                        ownership: None,
                        session_id: None,
                    }
                }
                _ => {
                    for &hash in &hashes {
                        if let Some(copies) = reference.get_mut(&(hash, tier)) {
                            copies[group as usize] = copies[group as usize].saturating_sub(1);
                        }
                    }
                    RawKvEvent::BlockRemoved {
                        block_hashes,
                        medium: medium.map(str::to_string),
                        group_idx: Some(group),
                        kv_cache_spec_kind: None,
                        kv_cache_spec_sliding_window: None,
                        locality: None,
                        ownership: None,
                    }
                }
            };
            if let Some(event) = normalizer.normalize(raw, step, worker) {
                published += 1;
                let event = event.into_router_event().unwrap();
                // As the indexer does: tagged events go to this table, and an
                // untagged clear drops the worker's checkpoints.
                if !table.apply(&event) {
                    table.clear_event(&event);
                }
            }
            for hash in 1..=HASHES {
                for (_, tier) in tiers {
                    let expected = reference
                        .get(&(hash, tier))
                        .is_some_and(|copies| copies.iter().all(|&count| count > 0));
                    complete_seen += u32::from(expected);
                    assert_eq!(
                        has_checkpoint(&table, owner, hash, tier),
                        expected,
                        "step {step}, hash {hash}, {tier:?}"
                    );
                }
            }
        }
        // The stream must have exercised both sides, and the join must have
        // published far fewer events than the engine reported.
        assert!(complete_seen > 10_000, "{complete_seen}");
        assert!(published > 400 && published < 1_500, "{published}");
    }

    /// SGLang publishes `format=dynamo` map events: untagged attention pages with
    /// token ids, and (sgl-project/sglang#51647) one `kind=mamba` store per cached
    /// state at the node's last page hash, plus a removal on tombstone. SGLang has
    /// a single recurrent group, so the worker-side join publishes each of them
    /// as one `recurrent_checkpoint` event without waiting for other groups.
    fn sglang_stream() -> Vec<dynamo_kv_events::zmq_wire::RawKvEvent> {
        use dynamo_kv_events::zmq_wire::decode_event_batch;

        let payload = serde_json::json!([0.0, [
            {
                "type": "BlockStored", "block_hashes": [11, 12, 13, 14],
                "parent_block_hash": null, "token_ids": (0..64).collect::<Vec<u32>>(),
                "block_size": 16, "lora_id": null, "medium": "GPU",
                "cache_salt": null, "session_id": null, "lora_name": null
            },
            {
                "type": "BlockStored", "block_hashes": [14], "parent_block_hash": 13,
                "token_ids": [], "block_size": 16, "lora_id": null, "medium": "GPU",
                "group_idx": 1, "kv_cache_spec_kind": "mamba"
            },
            {
                "type": "BlockRemoved", "block_hashes": [14], "medium": "GPU",
                "group_idx": 1, "kv_cache_spec_kind": "mamba"
            }
        ], 0]);
        let wire = rmp_serde::to_vec_named(&payload).unwrap();
        decode_event_batch(&wire).unwrap().events
    }

    #[test]
    fn sglang_last_page_checkpoint_tracks_store_and_tombstone() {
        use dynamo_kv_events::zmq_wire::ZmqEventNormalizer;

        let worker = WorkerWithDpRank::new(9, 0);
        let owner = ResidencyOwner::worker(worker);
        let mut events = sglang_stream().into_iter();
        let (attention, store, tombstone) = (
            events.next().unwrap(),
            events.next().unwrap(),
            events.next().unwrap(),
        );

        // Without the opt-in the tagged events are dropped and the attention
        // pages are the only thing the router sees, as before.
        let mut dense = ZmqEventNormalizer::new(16);
        assert!(dense.normalize(attention.clone(), 1, worker).is_some());
        assert!(dense.preprocess(store.clone(), worker).is_none());

        let mut normalizer = ZmqEventNormalizer::new(16)
            .with_recurrent_groups(Some(vec![1]))
            .with_recurrent_alignment_blocks(1);
        let attention = normalizer
            .normalize(attention, 1, worker)
            .unwrap()
            .into_router_event()
            .unwrap();
        assert!(attention.targets_primary().unwrap());
        let KvCacheEventData::Stored(pages) = &attention.event.data else {
            panic!("attention store");
        };
        assert_eq!(pages.blocks.len(), 4);
        assert_eq!(pages.blocks[3].block_hash, ExternalSequenceBlockHash(14));

        let presence = KvCacheGroupResidency::new();
        presence.declare_layout(owner, true, 1);
        let store = normalizer
            .normalize(store, 2, worker)
            .unwrap()
            .into_router_event()
            .unwrap();
        assert!(!store.targets_primary().unwrap());
        assert_eq!(store.residency_owner().unwrap(), owner);
        let tag = store.kv_cache_group.expect("joined checkpoint is tagged");
        assert_eq!(tag.kind, KvCacheGroupKind::RecurrentCheckpoint);
        assert_eq!(tag.alignment_blocks, Some(1));
        let KvCacheEventData::Stored(checkpoint) = &store.event.data else {
            panic!("checkpoint store");
        };
        assert_eq!(checkpoint.blocks.len(), 1);
        assert_eq!(
            checkpoint.blocks[0].block_hash,
            ExternalSequenceBlockHash(14)
        );
        presence.apply(&store);
        let checkpoint_at = |hash: u64| {
            let mut view = presence.read_view();
            view.track_owner(owner);
            view.owners_at(ExternalSequenceBlockHash(hash), StorageTier::Device)
                .any(|known| known == owner)
        };
        assert!(presence.is_hybrid(worker));
        assert!(checkpoint_at(14), "the state sits at the node's last page");
        assert!(
            !checkpoint_at(13),
            "earlier pages of the node hold no state"
        );

        let tombstone = normalizer
            .normalize(tombstone, 3, worker)
            .unwrap()
            .into_router_event()
            .unwrap();
        presence.apply(&tombstone);
        assert!(presence.is_hybrid(worker));
        assert!(!checkpoint_at(14), "a tombstone withdraws the checkpoint");
    }

    #[test]
    fn sglang_page_smaller_than_the_mamba_chunk_gets_no_credit() {
        use dynamo_kv_events::zmq_wire::ZmqEventNormalizer;

        // page_size 16 under a 64-token Mamba chunk would need alignment 4. The
        // table supports alignment 1 only, so the worker stays hybrid with no
        // usable checkpoint; the publisher refuses this geometry at startup.
        let worker = WorkerWithDpRank::new(9, 0);
        let owner = ResidencyOwner::worker(worker);
        let mut events = sglang_stream().into_iter();
        let _attention = events.next().unwrap();
        let store = events.next().unwrap();
        let mut normalizer = ZmqEventNormalizer::new(16)
            .with_recurrent_groups(Some(vec![1]))
            .with_recurrent_alignment_blocks(4);
        let presence = KvCacheGroupResidency::new();
        presence.declare_layout(owner, true, 4);
        let store = normalizer
            .normalize(store, 1, worker)
            .unwrap()
            .into_router_event()
            .unwrap();
        presence.apply(&store);
        let mut view = presence.read_view();
        view.track_owner(owner);
        assert!(presence.is_hybrid(worker));
        assert!(
            !view
                .owners_at(ExternalSequenceBlockHash(14), StorageTier::Device)
                .any(|known| known == owner),
            "unsupported alignment keeps the owner known but uncredited"
        );
    }
}
