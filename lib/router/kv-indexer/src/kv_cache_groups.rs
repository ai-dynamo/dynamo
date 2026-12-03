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

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use dashmap::{DashMap, mapref::entry::Entry};
use parking_lot::{Mutex, RwLock};
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};

use crate::prelude::{
    ExternalSequenceBlockHash, KvCacheEvent, KvCacheEventData, KvCacheGroupKind, KvCacheGroupTag,
    KvCacheStoreData, KvCacheStoredBlockData, LocalBlockHash, ResetScope, ResidencyDomain,
    ResidencyOwner, ResidencyOwnerKey, ResidencyOwnerKeyExt, RouterEvent, StorageTier, WorkerId,
    WorkerWithDpRank,
};

type TierOwners = FxHashSet<ResidencyOwner>;

/// One current checkpoint record. Group completeness is resolved by the
/// publishing worker; readers need neither owner-layout joins nor publication
/// certificates.
#[derive(Debug, Default)]
struct CheckpointPresence {
    owners: [TierOwners; 4],
}

impl CheckpointPresence {
    fn update(&mut self, owner: ResidencyOwner, mask: u8) {
        for (index, owners) in self.owners.iter_mut().enumerate() {
            if mask & (1 << index) != 0 {
                owners.insert(owner);
            } else {
                owners.remove(&owner);
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.owners.iter().all(FxHashSet::is_empty)
    }
}

#[derive(Debug, Default)]
struct CheckpointDirectory {
    entries: DashMap<u64, Arc<RwLock<CheckpointPresence>>, FxBuildHasher>,
}

impl CheckpointDirectory {
    fn record(&self, hash: ExternalSequenceBlockHash) -> Option<Arc<RwLock<CheckpointPresence>>> {
        // Drop the directory's shard guard before waiting for the record lock.
        self.entries
            .get(&hash.0)
            .map(|record| record.value().clone())
    }

    fn publish(&self, owner: ResidencyOwner, updates: Vec<(u64, u8)>) {
        for (hash, mask) in updates {
            // Writers keep one directory entry guard through a single record
            // update. This serializes removal with other writers and prevents
            // writes into a detached record. No reader holds a directory guard
            // while taking a record lock, and no record reader acquires an owner
            // lock. Empty records are reclaimed immediately.
            match self.entries.entry(hash) {
                Entry::Occupied(entry) => {
                    let empty = {
                        let mut record = entry.get().write();
                        record.update(owner, mask);
                        record.is_empty()
                    };
                    if empty {
                        entry.remove();
                    }
                }
                Entry::Vacant(entry) if mask != 0 => {
                    let mut record = CheckpointPresence::default();
                    record.update(owner, mask);
                    entry.insert(Arc::new(RwLock::new(record)));
                }
                Entry::Vacant(_) => {}
            }
        }
    }

    fn with_owners(
        &self,
        hash: ExternalSequenceBlockHash,
        tier: StorageTier,
        visit: impl FnOnce(&TierOwners),
    ) -> bool {
        let Some(record) = self.record(hash) else {
            return false;
        };
        let record = record.read();
        let owners = &record.owners[tier_index(tier)];
        if owners.is_empty() {
            return false;
        }
        visit(owners);
        true
    }
}

fn compare_owners(left: &ResidencyOwner, right: &ResidencyOwner) -> std::cmp::Ordering {
    match (left, right) {
        (ResidencyOwner::Worker(left), ResidencyOwner::Worker(right)) => left.cmp(right),
        (ResidencyOwner::CacheOwner(left), ResidencyOwner::CacheOwner(right)) => left.cmp(right),
        (ResidencyOwner::Worker(_), ResidencyOwner::CacheOwner(_)) => std::cmp::Ordering::Less,
        (ResidencyOwner::CacheOwner(_), ResidencyOwner::Worker(_)) => std::cmp::Ordering::Greater,
    }
}

fn tier_index(tier: StorageTier) -> usize {
    match tier {
        StorageTier::Device => 0,
        StorageTier::HostPinned => 1,
        StorageTier::Disk => 2,
        StorageTier::External => 3,
    }
}

fn tier_bit(tier: StorageTier) -> u8 {
    1 << tier_index(tier)
}

#[derive(Debug, Default)]
struct OwnerPresence {
    /// The owner's complete checkpoints: hash to one bit per storage tier.
    complete_checkpoints: FxHashMap<u64, u8>,
    is_retired: bool,
    /// Mirror of `layout().is_complete` that queries load without this lock.
    published_layout: Arc<AtomicBool>,
}

impl OwnerPresence {
    /// Call after retirement.
    fn publish_layout(&self) {
        self.published_layout
            .store(self.layout().is_complete, Ordering::Relaxed);
    }

    fn layout(&self) -> CheckpointLayout {
        CheckpointLayout {
            is_complete: !self.is_retired,
        }
    }

    /// Returns the checkpoint's new tier mask if the store changed it.
    fn store(&mut self, hash: u64, tier: StorageTier) -> Option<u8> {
        let bit = tier_bit(tier);
        let mask = self.complete_checkpoints.entry(hash).or_default();
        if *mask & bit != 0 {
            return None;
        }
        *mask |= bit;
        Some(*mask)
    }

    /// Returns the checkpoint's new tier mask if the removal changed it.
    fn remove(&mut self, hash: u64, tier: StorageTier) -> Option<u8> {
        let bit = tier_bit(tier);
        let mask = self.complete_checkpoints.get_mut(&hash)?;
        if *mask & bit == 0 {
            return None;
        }
        *mask &= !bit;
        let mask = *mask;
        if mask == 0 {
            self.complete_checkpoints.remove(&hash);
        }
        Some(mask)
    }
}

/// What a query needs to know about a hybrid owner besides its checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointLayout {
    /// The owner's checkpoint events are recorded, so a missing checkpoint
    /// means the engine cannot resume there. False for a retired owner: a
    /// query that still sees it gives it no checkpoint credit.
    pub is_complete: bool,
}

/// Which owners are hybrid. The maps are updated in place: a registration or
/// a removal writes its own entries and copies nothing, and a reader holds an
/// entry's shard for one lookup only, never while it takes another lock.
/// Checkpoint data lives in independent mutable records and has the same
/// best-effort freshness as KV facts.
#[derive(Debug, Default)]
struct OwnerRegistry {
    owners: DashMap<ResidencyOwner, OwnerEntry, FxBuildHasher>,
    cache_owners: DashMap<ResidencyOwnerKey, ResidencyOwner, FxBuildHasher>,
}

#[derive(Debug)]
struct OwnerEntry {
    state: Arc<RwLock<OwnerPresence>>,
    is_complete: Arc<AtomicBool>,
}

/// An owner a removal retired, with the registration it retired.
type RetiredOwner = (ResidencyOwner, Arc<RwLock<OwnerPresence>>);

/// An owner's classification is read when the query first tracks the owner
/// and kept for the rest of the query; checkpoint lookups read current
/// records. An owner that was unknown when it was tracked remains unknown
/// for this query.
#[derive(Debug)]
pub struct CheckpointReadView {
    registry: Arc<OwnerRegistry>,
    layouts: FxHashMap<ResidencyOwner, Option<CheckpointLayout>>,
    checkpoints: Arc<CheckpointDirectory>,
}

impl CheckpointReadView {
    pub fn capture_layout(&self, owner: ResidencyOwner) -> Option<CheckpointLayout> {
        if let Some(&layout) = self.layouts.get(&owner) {
            return layout;
        }
        let entry = self.registry.owners.get(&owner)?;
        // A retired owner stays listed until its checkpoints are cleared. Its
        // layout is incomplete by then, so absent checkpoints receive zero
        // credit rather than dense KV credit.
        // The owner lock is not taken: writers hold it across republication.
        Some(CheckpointLayout {
            is_complete: entry.is_complete.load(Ordering::Relaxed),
        })
    }

    pub fn remember_layout(&mut self, owner: ResidencyOwner, captured: Option<CheckpointLayout>) {
        self.layouts.entry(owner).or_insert(captured);
    }

    pub fn track_owner(&mut self, owner: ResidencyOwner) -> Option<CheckpointLayout> {
        let captured = self.capture_layout(owner);
        *self.layouts.entry(owner).or_insert(captured)
    }

    pub fn layout(&self, owner: ResidencyOwner) -> Option<CheckpointLayout> {
        self.layouts.get(&owner).copied().flatten()
    }

    pub fn owner_for_key(&self, key: ResidencyOwnerKey) -> Option<ResidencyOwner> {
        self.registry.cache_owners.get(&key).map(|owner| *owner)
    }

    pub fn track_cache_owner(&mut self, key: ResidencyOwnerKey) -> Option<ResidencyOwner> {
        let owner = self.owner_for_key(key)?;
        self.track_owner(owner);
        Some(owner)
    }

    /// The callback receives the current complete owners from one record read.
    /// It must not acquire owner locks or recursively enter the directory while
    /// holding this record read.
    pub fn with_owners(
        &self,
        hash: ExternalSequenceBlockHash,
        tier: StorageTier,
        visit: impl FnOnce(&FxHashSet<ResidencyOwner>),
    ) -> bool {
        self.checkpoints.with_owners(hash, tier, visit)
    }

    /// The tracked owners that hold a complete checkpoint at `hash` on `tier`
    /// now. Nothing is retained: a later call may see a newer state.
    pub fn owners_at(
        &self,
        hash: ExternalSequenceBlockHash,
        tier: StorageTier,
    ) -> impl Iterator<Item = ResidencyOwner> {
        let mut owners = Vec::new();
        self.with_owners(hash, tier, |current| {
            owners.extend(
                current
                    .iter()
                    .copied()
                    .filter(|owner| self.layouts.get(owner).is_some_and(Option::is_some)),
            );
        });
        owners.sort_by(compare_owners);
        owners.into_iter()
    }
}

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
    registry: Arc<OwnerRegistry>,
    /// Serializes registrations and unlistings, and counts the listed
    /// owners: the length of a `DashMap` locks every shard.
    registry_writer: Mutex<usize>,
    active: AtomicBool,
    checkpoints: Arc<CheckpointDirectory>,
    /// Keep no directory. The table then only declares owners and answers
    /// [`Self::dump_events`], which reads each owner's own checkpoints.
    is_dump_only: bool,
}

impl KvCacheGroupResidency {
    pub fn new() -> Self {
        Self::default()
    }

    /// A table for a worker's own index. No lookup reads it: it holds the
    /// worker's checkpoints for a dump, so it keeps no directory of who
    /// holds which checkpoint, and its read view finds none.
    pub fn for_dumps() -> Self {
        Self {
            is_dump_only: true,
            ..Self::default()
        }
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    pub fn read_view(&self) -> CheckpointReadView {
        CheckpointReadView {
            registry: self.registry.clone(),
            layouts: FxHashMap::default(),
            checkpoints: self.checkpoints.clone(),
        }
    }

    /// The owner's handle, copied out of the registry: the caller locks the
    /// owner, or writes the registry, with no registry shard held.
    fn owner(&self, owner: ResidencyOwner) -> Option<Arc<RwLock<OwnerPresence>>> {
        self.registry
            .owners
            .get(&owner)
            .map(|entry| entry.state.clone())
    }

    fn publish(&self, owner: ResidencyOwner, updates: Vec<(u64, u8)>) {
        if !self.is_dump_only {
            self.checkpoints.publish(owner, updates);
        }
    }

    fn publish_reset(
        &self,
        owner: ResidencyOwner,
        previous: FxHashMap<u64, u8>,
        state: &OwnerPresence,
    ) {
        if self.is_dump_only {
            return;
        }
        let mut updates = state
            .complete_checkpoints
            .iter()
            .map(|(&hash, &mask)| (hash, mask))
            .collect::<Vec<_>>();
        updates.extend(
            previous
                .into_keys()
                .filter(|hash| !state.complete_checkpoints.contains_key(hash))
                .map(|hash| (hash, 0)),
        );
        self.publish(owner, updates);
    }

    fn clear_owner(&self, owner: ResidencyOwner, state: &mut OwnerPresence) {
        let previous = std::mem::take(&mut state.complete_checkpoints);
        self.publish_reset(owner, previous, state);
    }

    fn get_or_create(&self, owner: ResidencyOwner) -> Arc<RwLock<OwnerPresence>> {
        if let Some(state) = self.owner(owner) {
            return state;
        }
        // A removal unlists its owner under this lock, after it retired the
        // owner and cleared its checkpoints. An owner that is still listed
        // is returned as it is, so a replacement is created only once the
        // old registration can publish nothing more.
        let mut listed = self.registry_writer.lock();
        if let Some(state) = self.owner(owner) {
            return state;
        }
        let presence = OwnerPresence::default();
        // A new owner's checkpoint events are recorded from its first one.
        presence.publish_layout();
        let is_complete = presence.published_layout.clone();
        let state = Arc::new(RwLock::new(presence));
        self.registry.owners.insert(
            owner,
            OwnerEntry {
                state: state.clone(),
                is_complete,
            },
        );
        if matches!(owner, ResidencyOwner::CacheOwner(_)) {
            self.registry
                .cache_owners
                .insert(owner.compact_key(), owner);
        }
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
        if !self.registry.owners.contains_key(&owner) {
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
                let updates = data
                    .blocks
                    .iter()
                    .filter_map(|block| {
                        let hash = block.block_hash.0;
                        state
                            .store(hash, event.storage_tier)
                            .map(|mask| (hash, mask))
                    })
                    .collect();
                self.publish(owner, updates);
            }
            KvCacheEventData::Removed(data) => {
                if let Some(state) = self.owner(owner) {
                    let mut state = state.write();
                    if state.is_retired {
                        return true;
                    }
                    let updates = data
                        .block_hashes
                        .iter()
                        .filter_map(|hash| {
                            state
                                .remove(hash.0, event.storage_tier)
                                .map(|mask| (hash.0, mask))
                        })
                        .collect();
                    self.publish(owner, updates);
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
            self.clear_owner(owner, &mut state.write());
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
        // fleet registers none. Nothing to lock or publish then.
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
    /// be registered again, so nothing is published under its name while
    /// its checkpoints are cleared; an event for it finds it retired and is
    /// dropped, and a query gives it no checkpoint credit.
    fn retire_registered(&self, matches: impl Fn(WorkerWithDpRank) -> bool) -> Vec<RetiredOwner> {
        // A table with no owner has none to retire, and a walk over the
        // registry locks each of its shards in turn, also when it is empty.
        if !self.is_active() {
            return Vec::new();
        }
        // The handles are copied out: no registry shard is held while an
        // owner is cleared.
        let retired: Vec<RetiredOwner> = self
            .registry
            .owners
            .iter()
            .filter(
                |entry| matches!(entry.key(), ResidencyOwner::Worker(worker) if matches(*worker)),
            )
            .map(|entry| (*entry.key(), entry.state.clone()))
            .collect();
        self.retire(&retired);
        retired
    }

    /// Retire each owner and clear its checkpoints, under the owner's lock.
    fn retire(&self, owners: &[RetiredOwner]) {
        for (owner, state) in owners {
            let mut state = state.write();
            // Another removal of the same worker may have got here first.
            if !state.is_retired {
                state.is_retired = true;
                state.publish_layout();
                self.clear_owner(*owner, &mut state);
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
                .registry
                .owners
                .remove_if(owner, |_, entry| Arc::ptr_eq(&entry.state, state));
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
            .registry
            .owners
            .iter()
            .map(|entry| (*entry.key(), entry.state.clone()))
            .collect();
        let mut out = Vec::new();
        for (owner, state) in owners {
            // One pass over the owner's checkpoints under its lock, which the
            // owner's events wait for. The events are built once it is
            // released.
            let mut tier_blocks: [Vec<KvCacheStoredBlockData>; 4] = Default::default();
            {
                let state = state.read();
                if state.is_retired {
                    continue;
                }
                for (&hash, &mask) in &state.complete_checkpoints {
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
        self.registry
            .owners
            .contains_key(&ResidencyOwner::worker(worker))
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
        let mut view = table.read_view();
        view.track_owner(owner);
        view.owners_at(ExternalSequenceBlockHash(hash), tier)
            .any(|candidate| candidate == owner)
    }

    /// A worker's own table dumps what a queried table dumps and keeps no
    /// directory, through stores, a removal, a clear and a retirement.
    #[test]
    fn a_dump_only_table_dumps_its_checkpoints_and_keeps_no_directory() {
        let worker = WorkerWithDpRank::new(7, 0);
        let other = WorkerWithDpRank::new(8, 0);
        let fill = |table: &KvCacheGroupResidency| {
            table.declare_layout(ResidencyOwner::worker(other));
            for (tier, hash) in [
                (StorageTier::Device, 11),
                (StorageTier::Device, 12),
                (StorageTier::HostPinned, 11),
            ] {
                assert!(table.apply(&checkpoint(worker, tier, hash)));
            }
            let mut removal = checkpoint(worker, StorageTier::Device, 12);
            removal.event.data = KvCacheEventData::Removed(KvCacheRemoveData {
                block_hashes: vec![ExternalSequenceBlockHash(12)],
            });
            assert!(table.apply(&removal));
        };
        let queried = KvCacheGroupResidency::new();
        let dump_only = KvCacheGroupResidency::for_dumps();
        fill(&queried);
        fill(&dump_only);
        assert_eq!(
            format!("{:?}", dump_only.dump_events()),
            format!("{:?}", queried.dump_events())
        );
        assert!(!queried.checkpoints.entries.is_empty());
        assert!(dump_only.checkpoints.entries.is_empty());
        assert!(dump_only.is_hybrid(worker) && dump_only.is_hybrid(other));

        dump_only.clear_worker(worker);
        dump_only.remove_worker(other.worker_id);
        assert!(dump_only.checkpoints.entries.is_empty());
        assert!(dump_only.is_hybrid(worker) && !dump_only.is_hybrid(other));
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
        assert!(table.checkpoints.entries.is_empty());
        // Still listed and retired: an event for it is dropped.
        assert!(table.is_hybrid(worker));
        assert_eq!(
            table.read_view().capture_layout(owner),
            Some(CheckpointLayout { is_complete: false })
        );
        table.apply(&checkpoint(worker, StorageTier::Device, 22));
        assert!(table.checkpoints.entries.is_empty());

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
        let is_complete = |table: &KvCacheGroupResidency| {
            table.read_view().track_owner(owner).unwrap().is_complete
        };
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
        assert!(table.is_hybrid(worker) && is_complete(&table));

        // A dump carries an owner that holds no checkpoint...
        let restored = restore(&table);
        assert!(restored.is_hybrid(worker) && is_complete(&restored));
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
            assert!(cleared.is_hybrid(worker) && is_complete(cleared));
            assert!(!has_checkpoint(cleared, owner, 11, StorageTier::Device));
            assert!(!has_checkpoint(cleared, owner, 22, StorageTier::HostPinned));
        }

        // Retirement removes the owner, by rank or by worker.
        restored.remove_worker_rank(worker);
        assert!(restored.read_view().track_owner(owner).is_none());
        table.remove_worker(7);
        assert!(!table.is_active() && !restored.is_active());
    }

    /// One hash on Device and HostPinned, for two ranks of a worker: each tier
    /// and rank is tracked on its own, a repeated event changes nothing, and
    /// a view taken earlier reads the current state.
    #[test]
    fn tiers_and_dp_ranks_are_tracked_separately_and_repeats_change_nothing() {
        let table = KvCacheGroupResidency::new();
        let first = WorkerWithDpRank::new(7, 0);
        let second = WorkerWithDpRank::new(7, 1);
        let owners = [first, second].map(ResidencyOwner::worker);
        let hash = ExternalSequenceBlockHash(11);
        table.declare_layout(owners[0]);
        let mut declared = table.read_view();
        assert!(declared.track_owner(owners[0]).unwrap().is_complete);
        assert!(
            declared
                .owners_at(hash, StorageTier::Device)
                .next()
                .is_none()
        );

        // Device on both ranks, host memory on the first; each store twice.
        for _ in 0..2 {
            for worker in [first, second] {
                table.apply(&checkpoint(worker, StorageTier::Device, 11));
            }
            table.apply(&checkpoint(first, StorageTier::HostPinned, 11));
        }
        let mut view = table.read_view();
        for owner in owners {
            // Tracking an owner twice lists it once.
            view.track_owner(owner);
            view.track_owner(owner);
        }
        assert_eq!(
            view.owners_at(hash, StorageTier::Device)
                .collect::<Vec<_>>(),
            owners
        );
        assert_eq!(
            view.owners_at(hash, StorageTier::HostPinned)
                .collect::<Vec<_>>(),
            [owners[0]]
        );

        // A removal names its tier. Repeating it, or its hash, changes
        // nothing more, and the view taken before it reads the current state.
        let mut removal = checkpoint(first, StorageTier::Device, 11);
        removal.event.data = KvCacheEventData::Removed(KvCacheRemoveData {
            block_hashes: vec![hash, hash],
        });
        table.apply(&removal);
        table.apply(&removal);
        assert_eq!(
            view.owners_at(hash, StorageTier::Device)
                .collect::<Vec<_>>(),
            [owners[1]]
        );
        assert_eq!(
            view.owners_at(hash, StorageTier::HostPinned)
                .collect::<Vec<_>>(),
            [owners[0]]
        );

        // Retiring one rank leaves the other's checkpoints.
        table.remove_worker_rank(first);
        assert_eq!(
            view.owners_at(hash, StorageTier::Device)
                .collect::<Vec<_>>(),
            [owners[1]]
        );
        assert!(
            view.owners_at(hash, StorageTier::HostPinned)
                .next()
                .is_none()
        );
        table.remove_worker(7);
        assert!(table.checkpoints.entries.is_empty());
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
        let hash = ExternalSequenceBlockHash(11);
        // An owner known only from its events keeps them when it is declared.
        table.apply(&checkpoint(worker, StorageTier::Device, 11));
        table.declare_layout(owner);
        table.declare_layout(owner);
        assert!(has_checkpoint(&table, owner, 11, StorageTier::Device));

        let mut view = table.read_view();
        assert!(view.track_owner(owner).unwrap().is_complete);
        assert_eq!(view.owners_at(hash, StorageTier::Device).count(), 1);

        // It stops being hybrid when it is removed.
        table.remove_worker_rank(worker);
        assert!(!table.is_hybrid(worker));
        assert!(!table.is_active());
        assert!(table.checkpoints.entries.is_empty());
    }

    /// A view credits only the owners the query tracked, and keeps what it
    /// read for each: an owner that registers after the view tracked it
    /// stays unknown to that view.
    #[test]
    fn read_view_tracks_only_requested_owners_and_keeps_what_it_read() {
        let table = KvCacheGroupResidency::new();
        let a = WorkerWithDpRank::new(7, 0);
        let b = WorkerWithDpRank::new(8, 0);
        let later = WorkerWithDpRank::new(9, 0);
        let untracked = WorkerWithDpRank::new(10, 0);
        for worker in [a, b] {
            table.apply(&checkpoint(worker, StorageTier::Device, 11));
        }
        let mut view = table.read_view();
        assert!(view.layout(ResidencyOwner::worker(a)).is_none());
        view.track_owner(ResidencyOwner::worker(a));
        assert_eq!(
            view.owners_at(ExternalSequenceBlockHash(11), StorageTier::Device)
                .collect::<Vec<_>>()
                .as_slice(),
            &[ResidencyOwner::worker(a)]
        );
        assert!(view.layout(ResidencyOwner::worker(b)).is_none());
        view.track_owner(ResidencyOwner::worker(b));
        assert_eq!(
            view.owners_at(ExternalSequenceBlockHash(11), StorageTier::Device)
                .collect::<Vec<_>>()
                .as_slice(),
            &[ResidencyOwner::worker(a), ResidencyOwner::worker(b)]
        );
        assert!(view.track_owner(ResidencyOwner::worker(later)).is_none());
        for worker in [later, untracked] {
            table.apply(&checkpoint(worker, StorageTier::Device, 11));
        }
        assert!(view.track_owner(ResidencyOwner::worker(later)).is_none());
        assert_eq!(
            view.owners_at(ExternalSequenceBlockHash(11), StorageTier::Device)
                .collect::<Vec<_>>()
                .as_slice(),
            &[ResidencyOwner::worker(a), ResidencyOwner::worker(b)]
        );
        // The registry is read as it is when an owner is first tracked.
        let layout = view.track_owner(ResidencyOwner::worker(untracked));
        assert_eq!(layout, Some(CheckpointLayout { is_complete: true }));
    }

    #[test]
    fn compact_cache_owner_lookup_and_clear_do_not_change_worker_membership() {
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
        let mut view = table.read_view();
        assert_eq!(
            view.owner_for_key(cache_owner.compact_key()),
            Some(cache_owner)
        );
        assert_eq!(
            view.track_cache_owner(cache_owner.compact_key()),
            Some(cache_owner)
        );
        assert_eq!(
            view.track_cache_owner(cache_owner.compact_key()),
            Some(cache_owner)
        );
        view.track_owner(worker_owner);
        let owners = view
            .owners_at(ExternalSequenceBlockHash(11), StorageTier::HostPinned)
            .collect::<Vec<_>>();
        assert_eq!(owners.len(), 2);
        assert!(owners.contains(&cache_owner));
        assert!(owners.contains(&worker_owner));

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
        let mut cleared = restored.read_view();
        cleared.track_cache_owner(cache_owner.compact_key());
        cleared.track_owner(worker_owner);
        assert!(cleared.layout(cache_owner).unwrap().is_complete);
        assert_eq!(
            cleared
                .owners_at(ExternalSequenceBlockHash(11), StorageTier::HostPinned)
                .collect::<Vec<_>>()
                .as_slice(),
            &[worker_owner]
        );
    }

    #[test]
    fn current_records_observe_remove_readd_and_reclaim_empty_entries() {
        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(7, 0);
        let owner = ResidencyOwner::worker(worker);
        let hash = ExternalSequenceBlockHash(11);
        table.apply(&checkpoint(worker, StorageTier::Device, 11));
        let mut view = table.read_view();
        view.track_owner(owner);
        table.clear_worker(worker);
        assert!(view.owners_at(hash, StorageTier::Device).next().is_none());
        assert!(table.checkpoints.entries.is_empty());
        table.apply(&checkpoint(worker, StorageTier::Device, 11));
        assert_eq!(
            view.owners_at(hash, StorageTier::Device)
                .collect::<Vec<_>>(),
            vec![owner]
        );
    }

    /// A view keeps an owner it tracked through the owner's removal: the
    /// owner stays hybrid for the query and holds no checkpoint. A view
    /// that first tracks the owner after the removal does not know it.
    #[test]
    fn retirement_after_layout_capture_keeps_owner_known() {
        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(7, 0);
        let owner = ResidencyOwner::worker(worker);
        table.apply(&checkpoint(worker, StorageTier::Device, 11));
        let mut view = table.read_view();
        let mut late = table.read_view();
        assert!(view.track_owner(owner).unwrap().is_complete);
        table.remove_worker_rank(worker);
        assert!(view.layout(owner).is_some());
        assert!(
            view.owners_at(ExternalSequenceBlockHash(11), StorageTier::Device)
                .next()
                .is_none()
        );
        assert!(late.track_owner(owner).is_none());
        assert!(table.read_view().capture_layout(owner).is_none());
    }

    #[test]
    fn layout_capture_does_not_wait_for_the_owner_lock() {
        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(7, 0);
        let owner = ResidencyOwner::worker(worker);
        table.apply(&checkpoint(worker, StorageTier::Device, 11));
        let state = table.owner(owner).unwrap();
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let _held = state.write();
            scope.spawn(|| sender.send(table.read_view().track_owner(owner)).unwrap());
            let layout = receiver
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("layout capture waited for the owner lock");
            assert!(layout.unwrap().is_complete);
        });
    }

    #[test]
    fn retired_owner_handle_cannot_publish_after_readd() {
        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(7, 0);
        let owner = ResidencyOwner::worker(worker);
        table.apply(&checkpoint(worker, StorageTier::Device, 11));
        let old = table.owner(owner).unwrap();
        table.remove_worker_rank(worker);
        table.apply(&checkpoint(worker, StorageTier::Device, 22));
        assert!(old.read().is_retired);
        assert!(!Arc::ptr_eq(&old, &table.owner(owner).unwrap()));
        assert!(!has_checkpoint(&table, owner, 11, StorageTier::Device));
        assert!(has_checkpoint(&table, owner, 22, StorageTier::Device));
        table.clear_owner(owner, &mut old.write());
        assert!(has_checkpoint(&table, owner, 22, StorageTier::Device));
    }

    #[test]
    fn concurrent_owner_updates_and_retirement_leave_no_detached_writes() {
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
        for _ in 0..256 {
            table.read_view().with_owners(
                ExternalSequenceBlockHash(11),
                StorageTier::Device,
                |_| {},
            );
        }
        for writer in writers {
            writer.join().unwrap();
        }
        assert!(!table.is_active());
        assert!(table.checkpoints.entries.is_empty());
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
            for hash in 0..256 {
                table.read_view().with_owners(
                    ExternalSequenceBlockHash(hash),
                    StorageTier::Device,
                    |_| {},
                );
            }
        });
        table.remove_worker_rank(worker);
        assert!(!table.is_active());
        assert!(table.checkpoints.entries.is_empty());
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
            let mut view = presence.read_view();
            let owner = stored.residency_owner().unwrap();
            view.track_owner(owner);
            view.owners_at(ExternalSequenceBlockHash(333), StorageTier::HostPinned)
                .any(|known| known == owner)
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
}
