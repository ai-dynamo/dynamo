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

use std::collections::VecDeque;
use std::ops::Deref;
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};

use arc_swap::{ArcSwap, Guard};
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

/// An independently owned set with the same equal-set shortcut as CRTC's
/// `WorkerSet`: compare length and a 64-bit XOR fingerprint. Unequal sets can
/// collide (about 2^-64 per comparison). This deliberately adopts CRTC's
/// probabilistic equality contract; the members themselves are never shared
/// between hashes.
///
/// The evaluators compare signatures in two places:
///
/// - To skip a record whose set they have already checked. A collision there
///   can lower a worker's resume point and never raise it.
/// - To settle a walk's surviving workers against the record at their shared
///   bound: the fingerprint is the one CRTC keeps for its `WorkerSet`, so a
///   record with the survivors' signature holds exactly them. A collision
///   there credits a survivor at a checkpoint it does not hold, as a
///   collision in the tree's equal-set skip credits a worker with blocks it
///   does not hold.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct CheckpointWorkerSet {
    workers: FxHashSet<WorkerWithDpRank>,
    fingerprint: u64,
}

impl CheckpointWorkerSet {
    fn insert(&mut self, worker: WorkerWithDpRank) -> bool {
        let inserted = self.workers.insert(worker);
        if inserted {
            self.fingerprint ^= checkpoint_worker_fingerprint(worker);
        }
        inserted
    }

    fn remove(&mut self, worker: &WorkerWithDpRank) -> bool {
        let removed = self.workers.remove(worker);
        if removed {
            self.fingerprint ^= checkpoint_worker_fingerprint(*worker);
        }
        removed
    }

    /// Size and fingerprint. Equal signatures mean equal members, subject to
    /// the documented collision risk.
    pub(crate) fn signature(&self) -> (usize, u64) {
        (self.workers.len(), self.fingerprint)
    }
}

impl Deref for CheckpointWorkerSet {
    type Target = FxHashSet<WorkerWithDpRank>;

    fn deref(&self) -> &Self::Target {
        &self.workers
    }
}

// The tree's own mixing, not a copy of it: a record's signature is compared
// with the signature of a walk's surviving set.
#[inline]
fn checkpoint_worker_fingerprint(worker: WorkerWithDpRank) -> u64 {
    crate::concurrent_radix_tree_compressed::mix_worker(worker)
}

/// One current checkpoint record. Group completeness is resolved on the write
/// side; readers need neither owner-layout joins nor publication certificates.
///
/// A holder is stored once. Device holders are workers, in `device_workers`;
/// a cache owner holds no Device KV, so its Device bit is not recorded here.
#[derive(Debug, Default)]
struct CheckpointPresence {
    // Each hash owns its workers, even when another hash has identical members.
    device_workers: CheckpointWorkerSet,
    /// The owners that hold the checkpoint on HostPinned, Disk and External,
    /// in that order. Most checkpoints live on Device only, so the sets exist
    /// only while one of them has an owner.
    lower_owners: Option<Box<[TierOwners; 3]>>,
}

// One record per checkpoint hash: a Device-only checkpoint costs this and its
// worker table.
const _: () = assert!(std::mem::size_of::<CheckpointPresence>() == 48);

/// Owners held on each lower tier, summed over all records. Zero is exact,
/// so a query skips a lower tier that has no checkpoint; a nonzero value may
/// be briefly stale-high. Device is not counted: every Device checkpoint
/// would write here, and each worker already has its own Device count.
///
/// The counters sit on their own cache lines, away from the directory fields
/// that every lookup reads.
#[derive(Debug, Default)]
#[repr(align(128))]
struct LowerTierMembers([AtomicUsize; 3]);

impl LowerTierMembers {
    fn joined(&self, tier_index: usize) {
        if let Some(count) = tier_index.checked_sub(1) {
            self.0[count].fetch_add(1, Ordering::Relaxed);
        }
    }

    fn left(&self, tier_index: usize) {
        if let Some(count) = tier_index.checked_sub(1) {
            self.0[count].fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// Whether any owner holds a checkpoint on this tier. Device is unknown
    /// here and reported as held.
    fn any(&self, tier_index: usize) -> bool {
        tier_index
            .checked_sub(1)
            .is_none_or(|count| self.0[count].load(Ordering::Relaxed) > 0)
    }
}

/// How one record update changed the owner's Device worker-set membership.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeviceMembership {
    Unchanged,
    Joined,
    Left,
}

impl CheckpointPresence {
    /// `members` counts, per lower tier, the owners held across all records.
    /// It is raised before a record that gained an owner becomes visible and
    /// lowered after one lost it, under the record's shard guard.
    fn update_counted(
        &mut self,
        owner: ResidencyOwner,
        mask: TierMask,
        members: &LowerTierMembers,
    ) -> DeviceMembership {
        let lower_mask = mask >> 1;
        if lower_mask != 0 || self.lower_owners.is_some() {
            let lower = self.lower_owners.get_or_insert_with(Default::default);
            for (index, owners) in lower.iter_mut().enumerate() {
                // `members` counts by tier index, where Device is zero.
                if lower_mask & (1 << index) != 0 {
                    if owners.insert(owner) {
                        members.joined(index + 1);
                    }
                } else if owners.remove(&owner) {
                    members.left(index + 1);
                }
            }
            if lower.iter().all(FxHashSet::is_empty) {
                self.lower_owners = None;
            }
        }
        let Some(worker) = owner.as_worker() else {
            return DeviceMembership::Unchanged;
        };
        if mask & 1 != 0 {
            if self.device_workers.insert(worker) {
                return DeviceMembership::Joined;
            }
        } else if self.device_workers.remove(&worker) {
            return DeviceMembership::Left;
        }
        DeviceMembership::Unchanged
    }

    /// The lower-tier sets are dropped with their last owner.
    fn is_empty(&self) -> bool {
        self.device_workers.is_empty() && self.lower_owners.is_none()
    }
}

/// How long a rebuild waits for the lookups that still read the table it
/// replaced, so that it frees that table itself.
const RETIRED_FILTER_WAIT: Duration = Duration::from_secs(1);
/// Slots in a new Device filter: a power of two, sixteen bytes each.
const DEVICE_FILTER_MIN_SLOTS: usize = 1 << 18;
/// The largest table a rebuild allocates (1 GiB). Past it the table stays,
/// and rules out less as it fills.
const DEVICE_FILTER_MAX_SLOTS: usize = 1 << 26;
/// A table is crowded, and rebuilt larger, when more than one slot in this
/// many holds the Device sets of two or more hashes: about 0.6 sets per slot.
const DEVICE_FILTER_CROWDED_DIVISOR: usize = 8;
/// Shards of the set of hashes that a rebuild's new table counts: a power of
/// two. The walk and a publisher lock one shard for one set operation.
const DEVICE_FILTER_COUNTED_SHARDS: usize = 256;

/// The tag of a slot that names no single hash: empty, or shared by the
/// Device sets of several hashes. A query then reads the record.
const DEVICE_FILTER_ANY: u32 = 0;

/// One Device filter slot. Queries load `workers` and `tag` and nothing else.
#[derive(Default)]
struct DeviceFilterSlot {
    /// Union of the filter bits of the workers in every Device set that maps
    /// here. Bits are cleared only when the last such set empties.
    workers: AtomicU64,
    /// Fingerprint of the hash whose Device set is the only one that maps
    /// here, so a query for another hash skips the record read. It is
    /// [`DEVICE_FILTER_ANY`] from the second set on until the slot empties:
    /// the slot does not know which hash is left when one of several leaves.
    tag: AtomicU32,
    /// Number of nonempty Device sets that map here. Written under
    /// `writer`. A rebuild reads it without, to size its table.
    records: AtomicU16,
    /// Serializes this slot's writers, which hold it for a few instructions.
    writer: Mutex<()>,
}

// Queries load one slot per block, so a slot stays at two words.
const _: () = assert!(std::mem::size_of::<DeviceFilterSlot>() == 16);

impl DeviceFilterSlot {
    /// A worker joined the Device set of the hash with `fingerprint`, which
    /// maps here; `first` when the set was empty before.
    ///
    /// `crowded` counts the slots that hold two or more sets. It changes
    /// under this slot's lock, so a slot is counted before it is uncounted.
    /// Returns the count if this join added the slot to it.
    fn joined(
        &self,
        bit: u64,
        first: bool,
        fingerprint: u32,
        crowded: &CrowdedSlots,
    ) -> Option<usize> {
        // A set that was already nonempty keeps this slot from being cleared
        // while its shard guard is held, so a bit seen here stays. Another
        // hash, under another shard guard, may have set it: `Acquire` pairs
        // with that `Release`, so that whoever is ordered after this publish
        // is ordered after the bit as well.
        if !first && self.workers.load(Ordering::Acquire) & bit != 0 {
            return None;
        }
        let _writer = self.writer.lock();
        self.workers.fetch_or(bit, Ordering::Release);
        if !first {
            return None;
        }
        // A full counter stays full, and its slot is never cleared.
        let records = self.records.load(Ordering::Relaxed).saturating_add(1);
        self.records.store(records, Ordering::Relaxed);
        let tag = if records == 1 {
            fingerprint
        } else {
            DEVICE_FILTER_ANY
        };
        self.tag.store(tag, Ordering::Release);
        (records == 2).then(|| crowded.0.fetch_add(1, Ordering::Relaxed) + 1)
    }

    /// A Device set that maps here lost its last worker. See
    /// [`Self::joined`] for `crowded`.
    fn emptied(&self, crowded: &CrowdedSlots) {
        let _writer = self.writer.lock();
        let records = self.records.load(Ordering::Relaxed);
        if records == u16::MAX {
            return;
        }
        let records = records.saturating_sub(1);
        self.records.store(records, Ordering::Relaxed);
        if records == 0 {
            self.workers.store(0, Ordering::Release);
            self.tag.store(DEVICE_FILTER_ANY, Ordering::Release);
        }
        if records == 1 {
            crowded.0.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// Slots that hold the Device sets of two or more hashes. Written only when
/// a slot crosses that line, under the slot's lock, on its own cache lines,
/// away from the table header that every lookup reads.
#[derive(Debug, Default)]
#[repr(align(128))]
struct CrowdedSlots(AtomicUsize);

/// A table that tells a query, without touching the directory, that no
/// record at a hash can hold the workers it is looking for.
///
/// Every registered worker has one of 64 filter bits. A slot's bits are a
/// superset of the workers held by the Device sets that map to it, so a clear
/// answer is exact and a set bit only means "read the record". A slot that
/// holds the Device set of one hash also carries that hash's fingerprint, so
/// a query for another hash that maps there is answered without a read.
/// Writers update a slot under the record's shard guard, before the change is
/// visible.
///
/// A slot shared by several hashes rules out less, so a table that gets
/// crowded is replaced by a larger one: see
/// [`CheckpointDirectory::grow_filter`].
struct DeviceFilter {
    slots: Box<[DeviceFilterSlot]>,
    /// A slot's index is the top `64 - shift` bits of the hash's product.
    shift: u32,
    crowded: CrowdedSlots,
}

impl std::fmt::Debug for DeviceFilter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DeviceFilter")
            .field("slots", &self.slots.len())
            .finish()
    }
}

impl DeviceFilter {
    /// `slots` is a power of two, at least two.
    fn with_slots(slots: usize) -> Self {
        assert!(slots.is_power_of_two() && slots > 1);
        Self {
            slots: (0..slots).map(|_| DeviceFilterSlot::default()).collect(),
            shift: u64::BITS - slots.trailing_zeros(),
            crowded: CrowdedSlots::default(),
        }
    }

    /// One multiply keeps the slot independent of the directory's buckets.
    fn index(&self, hash: u64) -> usize {
        (hash.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> self.shift) as usize
    }

    fn slot(&self, hash: u64) -> &DeviceFilterSlot {
        &self.slots[self.index(hash)]
    }

    /// See [`DeviceFilterSlot::joined`]. Returns whether this join crowded
    /// the table.
    fn joined(&self, hash: u64, bit: u64, first: bool) -> bool {
        self.slot(hash)
            .joined(bit, first, Self::fingerprint(hash), &self.crowded)
            .is_some_and(|crowded| crowded > self.crowded_limit())
    }

    /// See [`DeviceFilterSlot::emptied`].
    fn emptied(&self, hash: u64) {
        self.slot(hash).emptied(&self.crowded);
    }

    fn crowded_limit(&self) -> usize {
        self.slots.len() / DEVICE_FILTER_CROWDED_DIVISOR
    }

    /// Whether a rebuild would help: crowded, and not yet at the largest size.
    fn should_grow(&self) -> bool {
        self.slots.len() < DEVICE_FILTER_MAX_SLOTS
            && self.crowded.0.load(Ordering::Relaxed) > self.crowded_limit()
    }

    /// The nonempty Device sets the table counts, from one pass over its
    /// slots. A slot whose counter is full adds only that much.
    ///
    /// The pass takes no slot's lock, so it writes to no cache line that a
    /// lookup reads. Publishers keep changing the counters under it: the
    /// sum sizes the next table and need not be exact.
    fn device_sets(&self) -> usize {
        self.slots
            .iter()
            .map(|slot| usize::from(slot.records.load(Ordering::Relaxed)))
            .sum()
    }

    /// A nonzero tag from product bits that the slot index does not use.
    fn fingerprint(hash: u64) -> u32 {
        (hash.wrapping_mul(0x9e37_79b9_7f4a_7c15) as u32) | 1
    }

    /// Whether a Device set at `hash` may hold a worker with one of `bits`.
    fn may_hold(&self, hash: u64, bits: u64) -> bool {
        let slot = self.slot(hash);
        if slot.workers.load(Ordering::Acquire) & bits == 0 {
            return false;
        }
        // A tag that names another hash means this hash has no Device set
        // here, or one that is not visible yet.
        let tag = slot.tag.load(Ordering::Acquire);
        tag == DEVICE_FILTER_ANY || tag == Self::fingerprint(hash)
    }
}

/// The directory's shard guard protects record reads, publication, and removal.
/// A box keeps each hash-table value small without a per-record lock or shared
/// reference count. Queries release the guard before matching or callbacks.
#[derive(Debug, Default)]
struct CheckpointDirectory {
    entries: DashMap<u64, Box<CheckpointPresence>, FxBuildHasher>,
    /// Built on the first Device join; a deployment without one never pays
    /// for it. A rebuild swaps in a larger table.
    filter: OnceLock<ArcSwap<DeviceFilter>>,
    filter_gate: FilterGate,
    lower_tier_members: LowerTierMembers,
    /// Checkpoints that routing decisions predict, by worker, oldest first.
    predicted: DashMap<WorkerWithDpRank, VecDeque<PredictedCheckpoint>, FxBuildHasher>,
    /// Set by the first prediction, so a router that never predicts does
    /// not probe the map on a lookup.
    predicts: AtomicBool,
}

/// Keeps a filter rebuild and the publishers that update the filter apart.
/// On its own cache lines: a worker's publish that may change a Device set
/// writes the lock word, and lookups read the directory fields beside it.
#[derive(Debug, Default)]
#[repr(align(128))]
struct FilterGate {
    /// The rebuild whose walk is running, if any. Publishers hold the lock
    /// for reading across their filter updates, so that no table is swapped
    /// under one, and while a rebuild is set they update its table as well.
    /// A rebuild holds the lock for writing twice, for a few instructions
    /// each: to set itself here, and to swap the tables. Lookups never take
    /// it.
    rebuild: RwLock<Option<Arc<FilterRebuild>>>,
    /// A rebuild is requested or running.
    growing: AtomicBool,
    /// Held by a rebuild from its start to its last swap, so two never run
    /// at once.
    turn: Mutex<()>,
}

/// A rebuild of the Device filter whose table is not the live one yet.
///
/// The walk counts each nonempty Device set in `next` as it reads the
/// record. A publisher that changes a Device set meanwhile changes the live
/// table and, when `next` counts the set or the change fills an empty one,
/// `next` as well. A nonempty set that `next` does not count is one the walk
/// has still to read, and it reads the record as the publisher left it. Both
/// run under the record's shard guard, so `next` counts every set once.
struct FilterRebuild {
    /// The larger table. Lookups read it only after the swap.
    next: Arc<DeviceFilter>,
    /// The hashes whose Device set `next` counts, in shards that each cover
    /// a run of its slots. About sixteen bytes a set, freed after the swap.
    counted: Box<[CountedHashes]>,
}

/// One shard of [`FilterRebuild::counted`], on its own cache line.
#[repr(align(64))]
struct CountedHashes(Mutex<FxHashSet<u64>>);

impl std::fmt::Debug for FilterRebuild {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("FilterRebuild")
            .field("next", &self.next)
            .finish()
    }
}

impl FilterRebuild {
    /// A table of `slots` for the `device_sets` that are live now.
    fn new(slots: usize, device_sets: usize) -> Self {
        // Room for an uneven split, so the walk seldom grows a shard.
        let capacity = device_sets / DEVICE_FILTER_COUNTED_SHARDS * 5 / 4;
        Self {
            next: Arc::new(DeviceFilter::with_slots(slots)),
            counted: (0..DEVICE_FILTER_COUNTED_SHARDS)
                .map(|_| {
                    let hashes = FxHashSet::with_capacity_and_hasher(capacity, FxBuildHasher);
                    CountedHashes(Mutex::new(hashes))
                })
                .collect(),
        }
    }

    fn counted(&self, hash: u64) -> &Mutex<FxHashSet<u64>> {
        let shard = (self.next.index(hash) * DEVICE_FILTER_COUNTED_SHARDS)
            >> self.next.slots.len().trailing_zeros();
        &self.counted[shard].0
    }

    /// The walk read the nonempty Device set of `hash` and holds its shard
    /// guard: count the set, unless the publisher that filled it already
    /// did. `bits` is a superset of the filter bits of its workers.
    fn count(&self, hash: u64, bits: u64) {
        let uncounted = self.counted(hash).lock().insert(hash);
        if uncounted {
            self.next.joined(hash, bits, true);
        }
    }

    /// A publisher added the worker with `bit` to the Device set of `hash`
    /// and holds its shard guard; `first` when the set was empty before.
    fn joined(&self, hash: u64, bit: u64, first: bool) {
        let counted = self.counted(hash);
        if first {
            counted.lock().insert(hash);
        } else if !counted.lock().contains(&hash) {
            // The walk has not read this set. It finds the worker's bit in
            // the live slot when it does.
            return;
        }
        self.next.joined(hash, bit, first);
    }

    /// A publisher took the last worker from the Device set of `hash` and
    /// holds its shard guard.
    fn emptied(&self, hash: u64) {
        let counted = self.counted(hash).lock().remove(&hash);
        if counted {
            self.next.emptied(hash);
        }
    }
}

/// A rebuild from the moment publishers start to update its table until the
/// swap, or until the rebuild unwinds.
struct PublishedRebuild<'a>(&'a FilterGate);

impl<'a> PublishedRebuild<'a> {
    /// Every publisher that takes the gate after this updates `rebuild` too.
    fn publish(gate: &'a FilterGate, rebuild: Arc<FilterRebuild>) -> Self {
        *gate.rebuild.write() = Some(rebuild);
        Self(gate)
    }

    /// Make `next`, the rebuild's table, the live one. Returns how long the
    /// gate was held.
    fn swap(self, filter: &ArcSwap<DeviceFilter>, next: Arc<DeviceFilter>) -> Duration {
        let mut published = self.0.rebuild.write();
        let since = Instant::now();
        filter.store(next);
        // The rebuild thread holds its own reference, so this frees nothing
        // under the gate.
        *published = None;
        let held = since.elapsed();
        drop(published);
        // The gate is clear: nothing is left for the drop below to do.
        std::mem::forget(self);
        held
    }
}

impl Drop for PublishedRebuild<'_> {
    /// The rebuild unwound before its swap: publishers stop updating its
    /// table.
    fn drop(&mut self) {
        *self.0.rebuild.write() = None;
    }
}

/// A checkpoint the router expects a worker to hold soon: the last full block
/// of a prompt it was just routed. It stands in for the worker's checkpoint
/// event until that arrives or the prediction expires.
#[derive(Clone, Copy, Debug)]
struct PredictedCheckpoint {
    position: usize,
    hash: ExternalSequenceBlockHash,
    expires: Instant,
}

/// Predictions kept per worker, beyond which the oldest is dropped. A
/// prediction matters from the routing decision until the worker's
/// checkpoint event arrives, so the bound covers the prompts a worker has in
/// flight (32 per worker in the runs this was sized for); expired
/// predictions are dropped first. Not tuned by measurement.
const PREDICTED_PER_WORKER: usize = 64;

impl CheckpointDirectory {
    /// `workers` is the worker summaries of a registry snapshot. A worker's
    /// [`SharedPresence::predicted_from`] is written only under the worker's
    /// `predicted` shard guard, here and in [`Self::forget_predictions`].
    ///
    /// The snapshot is a plain map that nothing writes, so the worker's
    /// summary is found once, with no lock and no reference count, and a
    /// worker that is not hybrid costs that probe alone. The snapshot may
    /// be older than the registry: a registration it names may have been
    /// retired since, which the flag read under the shard guard shows, and
    /// one made after it takes no prediction from this decision.
    fn predict(
        &self,
        workers: &FxHashMap<WorkerWithDpRank, WorkerSummary>,
        worker: WorkerWithDpRank,
        position: usize,
        hash: ExternalSequenceBlockHash,
        ttl: Duration,
    ) {
        if ttl.is_zero() || position == 0 {
            return;
        }
        let Some(summary) = workers.get(&worker) else {
            return;
        };
        // Read before the shard guard is taken: lookups read the same shard.
        let now = Instant::now();
        let points = self.predicted.entry(worker);
        // Under the shard guard: a registration that was retired set its
        // flag first and drops its predictions under this guard afterwards,
        // so none lands behind that.
        if summary.shared.is_retired.load(Ordering::Relaxed) {
            return;
        }
        let shallowest = summary.shared.predicted_from.load(Ordering::Relaxed);
        // Lookups read this flag's cache line; write it once.
        if !self.predicts.load(Ordering::Relaxed) {
            self.predicts.store(true, Ordering::Relaxed);
        }
        let mut points = points.or_default();
        // The shallowest position kept, with the oldest point apart: a full
        // list drops that one. `retain` visits the points oldest first.
        let mut oldest = None;
        let mut from = position;
        points.retain(|point| {
            let keep = point.expires > now && !(point.position == position && point.hash == hash);
            if keep {
                match oldest {
                    None => oldest = Some(point.position),
                    Some(_) => from = from.min(point.position),
                }
            }
            keep
        });
        if points.len() >= PREDICTED_PER_WORKER {
            points.pop_front();
        } else if let Some(oldest) = oldest {
            from = from.min(oldest);
        }
        points.push_back(PredictedCheckpoint {
            position,
            hash,
            expires: now + ttl,
        });
        // Lookups read the summary's cache line: it is written only when
        // the shallowest position changes.
        if shallowest != from {
            summary.shared.predicted_from.store(from, Ordering::Relaxed);
        }
    }

    /// Drop the worker's predictions with its checkpoints.
    fn forget_predictions(&self, worker: WorkerWithDpRank, shallowest: &AtomicUsize) {
        if let Entry::Occupied(points) = self.predicted.entry(worker) {
            shallowest.store(0, Ordering::Relaxed);
            points.remove();
        }
    }

    /// Copy into `out` the predictions of `worker` in `(above, end]` that are
    /// live at `now`, as `(position, hash)`. The caller compares them with
    /// its request afterwards, so nothing is hashed under the shard guard.
    fn live_predictions(
        &self,
        worker: WorkerWithDpRank,
        above: usize,
        end: usize,
        now: Instant,
        out: &mut Vec<(usize, ExternalSequenceBlockHash)>,
    ) {
        let Some(points) = self.predicted.get(&worker) else {
            return;
        };
        out.extend(
            points
                .iter()
                .filter(|point| {
                    point.position > above && point.position <= end && point.expires > now
                })
                .map(|point| (point.position, point.hash)),
        );
    }

    /// `device_checkpoints` counts the records whose Device worker set holds
    /// this owner. It is raised before any record can gain the owner and
    /// lowered only after records lose it, so a reader that sees zero knows
    /// no record credits the owner; a nonzero value may be briefly stale-high.
    /// `filter_bit` is the owner's bit in the Device filter.
    ///
    /// `touches_device` is whether the updates may change a Device set: an
    /// event of the Device tier, or a reset of an owner that held a Device
    /// checkpoint. Updates that cannot, such as a worker's lower-tier event
    /// for a hash it also holds on Device, leave the Device count and the
    /// filter gate alone.
    ///
    /// Returns `true` when these updates crowded the filter and the caller
    /// is the one to rebuild it, with [`Self::grow_filter`] off this thread.
    fn publish_counted(
        &self,
        owner: ResidencyOwner,
        updates: &[(u64, TierMask)],
        device_checkpoints: &AtomicUsize,
        filter_bit: u64,
        touches_device: bool,
    ) -> bool {
        // A repeat store, or the event that only announces a worker.
        if updates.is_empty() {
            return false;
        }
        // Only a worker's Device sets are counted and in the filter.
        let in_filter = touches_device && owner.as_worker().is_some();
        let may_join = if in_filter {
            updates.iter().filter(|(_, mask)| mask & 1 != 0).count()
        } else {
            0
        };
        if may_join > 0 {
            device_checkpoints.fetch_add(may_join, Ordering::Relaxed);
        }
        let mut joined = 0;
        let mut left = 0;
        // Only a publish that may change a worker's Device set takes the
        // gate. A cache owner's changes and a worker's lower-tier changes do
        // not read the table and do not wait for its rebuild. Taken before
        // any shard guard, as the rebuild takes them.
        let gate = in_filter.then(|| self.filter_gate.rebuild.read());
        // The table cannot change while the gate is held: load it once.
        let mut table = None;
        // Nor can a rebuild start its walk or swap its table in. While one
        // walks the records, the changes made here go to its table as well.
        let rebuild = gate.as_ref().and_then(|gate| (**gate).as_deref());
        let mut crowded = false;
        for &(hash, mask) in updates {
            // Update and remove under one entry guard so concurrent writers
            // cannot publish into a detached record. No owner lock is acquired
            // while holding this guard, and each iteration releases it.
            let change = match self.entries.entry(hash) {
                Entry::Occupied(mut entry) => {
                    let (change, empty) = {
                        let record = entry.get_mut();
                        let change = record.update_counted(owner, mask, &self.lower_tier_members);
                        let holders = record.device_workers.len();
                        crowded |= self
                            .track_filter(&mut table, rebuild, hash, filter_bit, change, holders);
                        (change, record.is_empty())
                    };
                    if empty {
                        entry.remove();
                    }
                    change
                }
                Entry::Vacant(entry) if mask != 0 => {
                    let mut record = CheckpointPresence::default();
                    let change = record.update_counted(owner, mask, &self.lower_tier_members);
                    let holders = record.device_workers.len();
                    crowded |=
                        self.track_filter(&mut table, rebuild, hash, filter_bit, change, holders);
                    if !record.is_empty() {
                        entry.insert(Box::new(record));
                    }
                    change
                }
                Entry::Vacant(_) => DeviceMembership::Unchanged,
            };
            // The filter was updated without the gate otherwise.
            debug_assert!(in_filter || change == DeviceMembership::Unchanged);
            match change {
                DeviceMembership::Joined => joined += 1,
                DeviceMembership::Left => left += 1,
                DeviceMembership::Unchanged => {}
            }
        }
        drop(table);
        drop(gate);
        // Every join was pre-counted, so `may_join >= joined`.
        let surplus = may_join - joined + left;
        if surplus > 0 {
            device_checkpoints.fetch_sub(surplus, Ordering::Relaxed);
        }
        crowded && self.claim_filter_growth()
    }

    /// Mirror one record's Device membership change into the filter. Runs
    /// under the record's shard guard and the filter gate, with `holders` the
    /// set's new size, `table` the caller's load of the filter, and `rebuild`
    /// the rebuild whose walk is running. A set that gained a worker or lost
    /// its last one changes the live table, and the rebuild's table if that
    /// table counts the set. Returns whether the change crowded the live
    /// table.
    fn track_filter(
        &self,
        table: &mut Option<Guard<Arc<DeviceFilter>>>,
        rebuild: Option<&FilterRebuild>,
        hash: u64,
        bit: u64,
        change: DeviceMembership,
        holders: usize,
    ) -> bool {
        match change {
            DeviceMembership::Joined => {
                let first = holders == 1;
                let crowded = table
                    .get_or_insert_with(|| {
                        self.filter
                            .get_or_init(|| {
                                ArcSwap::from_pointee(DeviceFilter::with_slots(
                                    DEVICE_FILTER_MIN_SLOTS,
                                ))
                            })
                            .load()
                    })
                    .joined(hash, bit, first);
                if let Some(rebuild) = rebuild {
                    rebuild.joined(hash, bit, first);
                }
                crowded
            }
            DeviceMembership::Left if holders == 0 => {
                if table.is_none() {
                    *table = self.filter.get().map(ArcSwap::load);
                }
                if let Some(table) = table {
                    table.emptied(hash);
                }
                if let Some(rebuild) = rebuild {
                    rebuild.emptied(hash);
                }
                false
            }
            DeviceMembership::Left | DeviceMembership::Unchanged => false,
        }
    }

    /// Whether the caller is the one to rebuild a crowded filter: at most one
    /// rebuild is requested at a time.
    fn claim_filter_growth(&self) -> bool {
        self.filter
            .get()
            .is_some_and(|filter| filter.load().should_grow())
            && self
                .filter_gate
                .growing
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
    }

    /// Replace a crowded filter with one of twice the live Device sets,
    /// rounded up to a power of two and at least double the old table.
    ///
    /// This walks every record, so it runs on its own thread, never on the
    /// one that applies events. Lookups keep reading the old table and never
    /// wait. Publishers keep updating the old table, and do not wait for the
    /// walk either:
    ///
    /// 1. With the filter gate held for a few instructions, the rebuild
    ///    hands its new table to the publishers.
    /// 2. Without the gate, it walks the records, one directory shard at a
    ///    time, and counts every nonempty Device set in the new table. A
    ///    publisher that changes a Device set meanwhile updates the old
    ///    table and, once the new table counts the set, the new one too: see
    ///    [`FilterRebuild`].
    /// 3. With the gate held for a few instructions, it swaps the tables.
    ///
    /// The walk and the publishers count a set in the new table under its
    /// record's shard guard, so that table counts every set once and clears
    /// a slot exactly as the old one did. A slot the walk fills takes the
    /// worker bits of the old slot its set came from, which keeps them a
    /// superset without a look at the workers: a publisher sets a worker's
    /// bit in the old slot before the join is visible, and that slot is not
    /// cleared while the set holds the worker.
    ///
    /// Device sets that arrive during a walk can leave the new table crowded
    /// when it is swapped in. The rebuild then runs again from that table.
    /// Every run at least doubles the table, so this ends at the largest
    /// size if not before.
    ///
    /// Each old table is freed here. A lookup that loaded it before the swap
    /// still holds it, so this thread waits for those lookups: the table can
    /// be hundreds of megabytes, and a request thread should not free it.
    fn grow_filter(&self) {
        self.grow_filter_with(|| {});
    }

    /// [`Self::grow_filter`]. `paused` runs twice in each run of the
    /// rebuild, where it holds no gate and no shard guard: before the walk
    /// and after it. A test publishes there.
    fn grow_filter_with(&self, mut paused: impl FnMut()) {
        // Given back also when a run unwinds. A claim that stayed taken
        // would refuse every later publish, and the table would keep its
        // size for the life of the process.
        struct Growing<'a>(&'a AtomicBool);
        impl Drop for Growing<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _growing = Growing(&self.filter_gate.growing);
        if let Some(filter) = self.filter.get() {
            let _turn = self.filter_gate.turn.lock();
            while self.rebuild_filter(filter, &mut paused) {}
        }
    }

    /// One run of [`Self::grow_filter`]. Returns whether it replaced the
    /// table: not when the table is not crowded.
    fn rebuild_filter(&self, filter: &ArcSwap<DeviceFilter>, paused: &mut impl FnMut()) -> bool {
        let current = filter.load_full();
        if !current.should_grow() {
            return false;
        }
        let started = Instant::now();
        let device_sets = current.device_sets();
        let slots = (device_sets * 2)
            .next_power_of_two()
            .clamp(current.slots.len() * 2, DEVICE_FILTER_MAX_SLOTS);
        // Allocated before the gate is taken.
        let rebuild = Arc::new(FilterRebuild::new(slots, device_sets));
        let published = PublishedRebuild::publish(&self.filter_gate, rebuild.clone());
        paused();
        // The walk holds one shard guard at a time, so a publisher waits for
        // one shard's part of it at most.
        for record in self.entries.iter() {
            if !record.device_workers.is_empty() {
                let hash = *record.key();
                rebuild.count(hash, current.slot(hash).workers.load(Ordering::Acquire));
            }
        }
        paused();
        let gate_held = published.swap(filter, rebuild.next.clone());
        tracing::info!(
            device_sets,
            from_slots = current.slots.len(),
            slots,
            gate_held_us = gate_held.as_micros() as u64,
            elapsed_ms = started.elapsed().as_millis() as u64,
            "rebuilt the Device checkpoint filter"
        );
        // The counted hashes, before the next run allocates its own.
        drop(rebuild);
        // A lookup holds the old table for one resolution. The bound only
        // keeps this thread from waiting on a holder that never lets go.
        let deadline = Instant::now() + RETIRED_FILTER_WAIT;
        while Arc::strong_count(&current) > 1 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_micros(100));
        }
        true
    }

    /// Run `visit` on this hash's nonempty owner set of a lower `tier` under
    /// the shard read guard. Nothing is copied out of the record; the visitor
    /// must be short and touch only query-local state. Device holders are
    /// read through [`DeviceRecords::visit`] and never visited here.
    fn visit_owners(
        &self,
        hash: ExternalSequenceBlockHash,
        tier: StorageTier,
        visit: impl FnOnce(&TierOwners),
    ) {
        let Some(lower) = tier_index(tier).checked_sub(1) else {
            return;
        };
        if let Some(record) = self.entries.get(&hash.0)
            && let Some(owners) = &record.lower_owners
            && !owners[lower].is_empty()
        {
            visit(&owners[lower]);
        }
    }

    fn tier_has_checkpoints(&self, tier: StorageTier) -> bool {
        self.lower_tier_members.any(tier_index(tier))
    }
}

/// The Device checkpoint records, for one lookup that settles workers
/// against them. It holds the filter table it started with: a rebuild that
/// lands during the lookup shows from the next one.
pub(crate) struct DeviceRecords<'a> {
    directory: &'a CheckpointDirectory,
    filter: Option<Guard<Arc<DeviceFilter>>>,
}

impl<'a> DeviceRecords<'a> {
    fn new(directory: &'a CheckpointDirectory) -> Self {
        Self {
            directory,
            filter: directory.filter.get().map(ArcSwap::load),
        }
    }

    /// Run `visit` on this hash's nonempty Device worker set under the shard
    /// read guard. `bits` are the filter bits of the workers the caller is
    /// looking for; the directory is not touched when the filter rules all of
    /// them out. The visitor must be short and touch only query-local state.
    pub(crate) fn visit(
        &self,
        hash: ExternalSequenceBlockHash,
        bits: u64,
        visit: impl FnOnce(&CheckpointWorkerSet),
    ) {
        if !self
            .filter
            .as_ref()
            .is_some_and(|filter| filter.may_hold(hash.0, bits))
        {
            return;
        }
        if let Some(record) = self.directory.entries.get(&hash.0)
            && !record.device_workers.is_empty()
        {
            visit(&record.device_workers);
        }
    }
}

pub(crate) fn tier_index(tier: StorageTier) -> usize {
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
    /// What queries and predictions read without this lock. A worker's
    /// summary in every registry snapshot points at the same allocation.
    shared: Arc<SharedPresence>,
    /// This owner's bit in the Device filter; zero for a cache owner, which
    /// never joins a Device set.
    filter_bit: u64,
}

/// What an owner's registration shares with the registry snapshots, in one
/// allocation: a snapshot copy writes one reference count per worker, and a
/// lookup reads one cache line of it per candidate.
#[derive(Debug, Default)]
struct SharedPresence {
    /// See [`CheckpointDirectory::publish_counted`].
    device_checkpoints: AtomicUsize,
    /// The shallowest position the worker has a predicted checkpoint at, or
    /// zero for none. A lookup that ends below it skips the prediction map.
    /// Expiry leaves it low until the worker's next prediction, which costs
    /// a map read and nothing else.
    predicted_from: AtomicUsize,
    /// Set by the owner's removal, under the owner's lock. An event that
    /// still reaches the registration is dropped, a dump leaves the owner
    /// out, and the registration takes no prediction.
    is_retired: AtomicBool,
}

// A bucket of `complete_checkpoints` is what an owner's own map stores per
// checkpoint, on routers and on workers: nine bytes of data, sixteen with
// padding. A router's table also lists the holders of each checkpoint, in
// its checkpoint directory; a worker's table keeps no directory.
const _: () = assert!(std::mem::size_of::<(u64, TierMask)>() == 16);

impl OwnerPresence {
    /// Returns the checkpoint's new tier mask if the store changed it.
    fn store(&mut self, hash: u64, tier: StorageTier) -> Option<TierMask> {
        let bit = tier_bit(tier);
        let mask = self.complete_checkpoints.entry(hash).or_default();
        if *mask & bit != 0 {
            return None;
        }
        *mask |= bit;
        Some(*mask)
    }

    /// Returns the checkpoint's new tier mask if the removal changed it.
    fn remove(&mut self, hash: u64, tier: StorageTier) -> Option<TierMask> {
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

/// The checkpoints one event changed, each with its new tier mask. Most
/// events name one checkpoint, and that change stays on the stack.
#[derive(Debug, PartialEq)]
enum EventUpdates {
    One(Option<(u64, TierMask)>),
    Many(Vec<(u64, TierMask)>),
}

impl EventUpdates {
    /// `update` returns a hash's new tier mask if the event changed it.
    fn collect(
        mut hashes: impl ExactSizeIterator<Item = u64>,
        mut update: impl FnMut(u64) -> Option<TierMask>,
    ) -> Self {
        let change = |hash: u64| update(hash).map(|mask| (hash, mask));
        if hashes.len() == 1 {
            Self::One(hashes.next().and_then(change))
        } else {
            Self::Many(hashes.filter_map(change).collect())
        }
    }

    fn as_slice(&self) -> &[(u64, TierMask)] {
        match self {
            Self::One(update) => update.as_slice(),
            Self::Many(updates) => updates,
        }
    }
}

/// The owner maps that are updated in place: a registration or a removal
/// writes its own entry and copies nothing, and a reader holds an entry's
/// shard for one lookup only, never while it takes another lock.
type OwnerMap = DashMap<ResidencyOwner, Arc<RwLock<OwnerPresence>>, FxBuildHasher>;
type CacheOwnerMap = DashMap<ResidencyOwnerKey, ResidencyOwner, FxBuildHasher>;

/// Which owners are hybrid, as one snapshot. Checkpoint data lives in
/// independent mutable records and has the same best-effort freshness as KV
/// facts.
///
/// The worker summaries are copy-on-write: a registration or an unlisting
/// of workers publishes a new snapshot with a new map, and every snapshot
/// shares the other three parts. A lookup probes the summaries once per
/// candidate, from every lookup thread at once, so that probe takes no lock.
/// The copy is paid once per call that registers or unlists workers,
/// however many it names.
#[derive(Debug)]
struct OwnerRegistry {
    /// Updated in place, for the event path, which reads it once per event.
    owners: Arc<OwnerMap>,
    /// Updated in place.
    cache_owners: Arc<CacheOwnerMap>,
    /// What queries read about each registered worker, keyed like `owners`.
    /// A worker that `owners` lists is in the current snapshot: a
    /// registration publishes its summary first and an unlisting drops it
    /// last.
    workers: FxHashMap<WorkerWithDpRank, WorkerSummary>,
    /// The table's checkpoint directory, so a query that holds the registry
    /// reaches the records without a reference count of its own.
    checkpoints: Arc<CheckpointDirectory>,
}

impl OwnerRegistry {
    /// This snapshot with `workers` for its worker summaries.
    fn with_workers(&self, workers: FxHashMap<WorkerWithDpRank, WorkerSummary>) -> Self {
        Self {
            owners: self.owners.clone(),
            cache_owners: self.cache_owners.clone(),
            workers,
            checkpoints: self.checkpoints.clone(),
        }
    }
}

/// What the registry lock guards, besides the order of registrations and
/// unlistings.
#[derive(Debug, Default)]
struct RegistryWriter {
    /// The listed owners: the length of a `DashMap` locks every shard.
    listed: usize,
    /// Workers registered so far; the next one takes filter bit `n % 64`.
    filter_bits_assigned: u32,
    /// The snapshots that publishes replaced and that are still alive: the
    /// one the last publish replaced, and each earlier one that a lookup
    /// still holds. A lookup is never the last holder of a snapshot, so
    /// one is freed here, by the first registration or unlisting that
    /// finds no lookup holding it, and not on a request thread.
    replaced: Vec<Arc<OwnerRegistry>>,
}

/// An owner a removal retired, with the registration it retired.
type RetiredOwner = (ResidencyOwner, Arc<RwLock<OwnerPresence>>);

/// What a query reads about one registered worker without taking its lock.
#[derive(Debug, Clone)]
struct WorkerSummary {
    /// The registration's [`OwnerPresence::shared`].
    shared: Arc<SharedPresence>,
    /// The worker's bit in the Device filter.
    filter_bit: u64,
}

/// The worker summaries as the registry held them when this was taken. Its
/// probes read a map that nothing writes: no lock, and no write to a line
/// that other lookups share.
#[derive(Debug)]
pub(crate) struct KnownWorkerRead {
    registry: Guard<Arc<OwnerRegistry>>,
}

impl KnownWorkerRead {
    /// How many checkpoint records currently credit this worker on Device,
    /// and the worker's Device filter bit; `None` for a worker that was not
    /// registered when this read was taken. A zero count is exact for the
    /// registration this read names; a nonzero one may be briefly
    /// stale-high.
    pub(crate) fn device_summary(&self, worker: WorkerWithDpRank) -> Option<(usize, u64)> {
        self.registry.workers.get(&worker).map(|summary| {
            (
                summary.shared.device_checkpoints.load(Ordering::Relaxed),
                summary.filter_bit,
            )
        })
    }

    /// The worker's Device filter bit; `None` for a worker that was not
    /// registered when this read was taken. It reads the summary and
    /// nothing else:
    /// [`Self::device_summary`] also loads the worker's checkpoint count,
    /// from a cache line that each of the worker's Device checkpoint events
    /// writes.
    pub(crate) fn filter_bit(&self, worker: WorkerWithDpRank) -> Option<u64> {
        self.registry
            .workers
            .get(&worker)
            .map(|summary| summary.filter_bit)
    }
}

/// What a lookup reads about one registered worker, from one probe of the
/// view's snapshot. A worker that has one is hybrid.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WorkerRead {
    /// See [`KnownWorkerRead::device_summary`].
    pub(crate) device_checkpoints: usize,
    /// The worker's bit in the Device filter.
    pub(crate) filter_bit: u64,
    /// The shallowest position the worker has a predicted checkpoint at, or
    /// zero for none.
    pub(crate) predicted_from: usize,
}

/// A query's hold on the registry.
#[derive(Debug)]
enum RegistryRead {
    /// Writes no shared reference count. It occupies one of its thread's
    /// eight fast arc-swap slots until it is dropped.
    Guard(Guard<Arc<OwnerRegistry>>),
    /// A counted reference, for a view that waits on another thread.
    Counted(Arc<OwnerRegistry>),
}

impl Deref for RegistryRead {
    type Target = OwnerRegistry;

    fn deref(&self) -> &OwnerRegistry {
        match self {
            Self::Guard(guard) => guard,
            Self::Counted(counted) => counted,
        }
    }
}

/// What a query reads of the table. Whether an owner is hybrid is read when
/// the query first tracks the owner and kept for the rest of the query;
/// checkpoint lookups read current records. An owner that was unknown when
/// it was tracked remains unknown for this query.
///
/// The view holds one snapshot of the registry for the whole query. The
/// workers it knows, and each one's summary, are those of that snapshot: a
/// worker that registers during the query stays unknown to it, and one that
/// is removed stays hybrid and holds nothing. Cache owners are read from
/// the map that is updated in place.
///
/// The view reaches the checkpoint directory through the registry. It
/// starts with a guard on the registry, so creating and dropping one writes
/// no reference count that other lookups share. A view that waits on
/// another thread calls [`Self::release_guard`] first.
#[derive(Debug)]
pub(crate) struct CheckpointReadView {
    registry: RegistryRead,
    /// Each tracked owner, and whether it was hybrid when it was tracked.
    tracked: FxHashMap<ResidencyOwner, bool>,
    /// The tracked cache owners that are hybrid, by the key a transfer
    /// hint names its source with. Empty while no cache owner publishes
    /// checkpoints.
    hybrid_cache_owners: FxHashMap<ResidencyOwnerKey, ResidencyOwner>,
}

impl CheckpointReadView {
    /// Trade the guard for a counted reference. A lookup calls this before
    /// it waits on another thread. A waiting guard keeps one of its
    /// thread's fast arc-swap slots, and once they are all taken every other
    /// load on that thread counts its reference.
    pub(crate) fn release_guard(&mut self) {
        let counted = match &self.registry {
            RegistryRead::Guard(guard) => Arc::clone(guard),
            RegistryRead::Counted(_) => return,
        };
        self.registry = RegistryRead::Counted(counted);
    }

    /// Whether the owner is hybrid: as the query saw it when it tracked the
    /// owner; for an owner it has not tracked, a worker as this view's
    /// snapshot lists it and a cache owner as the registry lists it now.
    pub(crate) fn capture_hybrid(&self, owner: ResidencyOwner) -> bool {
        if let Some(&is_hybrid) = self.tracked.get(&owner) {
            return is_hybrid;
        }
        // A retired owner stays listed, and hybrid, until its checkpoints
        // are cleared: it finds none of them and gets no credit, rather than
        // dense KV credit. No owner lock is taken, and for a worker, which
        // a lookup asks about once per candidate, no shard lock either.
        match owner {
            ResidencyOwner::Worker(worker) => self.registry.workers.contains_key(&worker),
            ResidencyOwner::CacheOwner(_) => self.registry.owners.contains_key(&owner),
        }
    }

    #[cfg(test)]
    pub(crate) fn track_owner(&mut self, owner: ResidencyOwner) -> bool {
        let is_hybrid = self.capture_hybrid(owner);
        self.keep(owner, is_hybrid, None)
    }

    /// Keep `is_hybrid` for the owner unless the view already tracks the
    /// owner, and return what the view holds. `key` is the cache owner's
    /// key when the caller has it.
    fn keep(
        &mut self,
        owner: ResidencyOwner,
        is_hybrid: bool,
        key: Option<ResidencyOwnerKey>,
    ) -> bool {
        match self.tracked.entry(owner) {
            std::collections::hash_map::Entry::Occupied(kept) => *kept.get(),
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(is_hybrid);
                if is_hybrid && matches!(owner, ResidencyOwner::CacheOwner(_)) {
                    let key = key.unwrap_or_else(|| owner.compact_key());
                    self.hybrid_cache_owners.insert(key, owner);
                }
                is_hybrid
            }
        }
    }

    /// Whether the query tracked the owner as hybrid.
    pub(crate) fn is_hybrid(&self, owner: ResidencyOwner) -> bool {
        self.tracked.get(&owner).copied().unwrap_or(false)
    }

    fn owner_for_key(&self, key: ResidencyOwnerKey) -> Option<ResidencyOwner> {
        self.registry.cache_owners.get(&key).map(|owner| *owner)
    }

    pub(crate) fn track_cache_owner(&mut self, key: ResidencyOwnerKey) -> Option<ResidencyOwner> {
        let owner = self.owner_for_key(key)?;
        let is_hybrid = self.capture_hybrid(owner);
        self.keep(owner, is_hybrid, Some(key));
        Some(owner)
    }

    /// The hybrid cache owner this view tracks under `key`: the only cache
    /// owner [`Self::is_hybrid`] answers `true` for. It reads the view
    /// alone, so naming a transfer hint's source costs no registry probe,
    /// and nothing at all while no tracked cache owner is hybrid.
    pub(crate) fn hybrid_cache_owner(&self, key: ResidencyOwnerKey) -> Option<ResidencyOwner> {
        if self.hybrid_cache_owners.is_empty() {
            return None;
        }
        self.hybrid_cache_owners.get(&key).copied()
    }

    /// Visit the owners that hold a complete checkpoint at `hash` on a lower
    /// `tier` now, in place: the visitor runs under the directory shard read
    /// guard, so it must be short and touch only query-local state. Separate
    /// calls may see newer versions. Device is read through
    /// [`Self::device_records`]; this visits nothing for it.
    pub(crate) fn visit_owners(
        &self,
        hash: ExternalSequenceBlockHash,
        tier: StorageTier,
        visit: impl FnOnce(&FxHashSet<ResidencyOwner>),
    ) {
        self.registry.checkpoints.visit_owners(hash, tier, visit);
    }

    /// Whether any owner holds a checkpoint on a lower `tier`. `false` is
    /// exact; Device always reports `true`.
    pub(crate) fn tier_has_checkpoints(&self, tier: StorageTier) -> bool {
        self.registry.checkpoints.tier_has_checkpoints(tier)
    }

    /// See [`KvCacheGroupResidency::has_held_device_checkpoints`].
    pub(crate) fn has_held_device_checkpoints(&self) -> bool {
        self.registry.checkpoints.filter.get().is_some()
    }

    /// Everything a lookup reads about a candidate worker, from one probe
    /// of this view's snapshot; `None` for a worker the snapshot does not
    /// list. A worker that has a summary is hybrid, and the view tracks a
    /// worker from the same snapshot, so no second probe is needed.
    pub(crate) fn worker_read(&self, worker: WorkerWithDpRank) -> Option<WorkerRead> {
        let summary = self.registry.workers.get(&worker)?;
        // The count and the position are in one allocation.
        let shared = &*summary.shared;
        Some(WorkerRead {
            device_checkpoints: shared.device_checkpoints.load(Ordering::Relaxed),
            filter_bit: summary.filter_bit,
            predicted_from: shared.predicted_from.load(Ordering::Relaxed),
        })
    }

    pub(crate) fn device_records(&self) -> DeviceRecords<'_> {
        DeviceRecords::new(&self.registry.checkpoints)
    }

    /// Whether any routing decision has predicted a checkpoint. A lookup
    /// asks once, before it reads the clock for [`Self::live_predictions`].
    pub(crate) fn predicts(&self) -> bool {
        self.registry.checkpoints.predicts.load(Ordering::Relaxed)
    }

    /// Whether `worker` may hold a predicted checkpoint at or below `end`.
    /// `false` is exact for the predictions this view can see.
    pub(crate) fn may_predict_within(&self, worker: WorkerWithDpRank, end: usize) -> bool {
        self.registry.workers.get(&worker).is_some_and(|summary| {
            let from = summary.shared.predicted_from.load(Ordering::Relaxed);
            from != 0 && from <= end
        })
    }

    /// Append to `out` the predicted checkpoints of `worker` in
    /// `(above, end]` that are live at `now`, as `(position, hash)`, in no
    /// order. The caller keeps the ones on its request's chain.
    pub(crate) fn live_predictions(
        &self,
        worker: WorkerWithDpRank,
        above: usize,
        end: usize,
        now: Instant,
        out: &mut Vec<(usize, ExternalSequenceBlockHash)>,
    ) {
        self.registry
            .checkpoints
            .live_predictions(worker, above, end, now, out);
    }
}

/// The owner whose checkpoint presence a tagged event changes; `None` for
/// an event the table keeps nothing for: an untagged one, another group
/// kind, or an owner that does not resolve.
pub(crate) fn presence_owner(event: &RouterEvent) -> Option<ResidencyOwner> {
    let tag = event.kv_cache_group?;
    if tag.kind != KvCacheGroupKind::RecurrentCheckpoint {
        return None;
    }
    event.residency_owner().ok()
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

#[derive(Debug)]
pub struct KvCacheGroupResidency {
    /// The current snapshot. A worker's registration or unlisting replaces
    /// it, under `registry_writer`; nothing on a per-event path does. A view
    /// holds it by a guard, which writes no reference count that other
    /// lookups share.
    registry: ArcSwap<OwnerRegistry>,
    /// Serializes registrations and unlistings.
    registry_writer: Mutex<RegistryWriter>,
    active: AtomicBool,
    /// The registry's owner map, for the paths that apply a change: they
    /// reach it without loading the snapshot.
    owners: Arc<OwnerMap>,
    cache_owners: Arc<CacheOwnerMap>,
    checkpoints: Arc<CheckpointDirectory>,
    /// Keep no directory. The table then only declares owners and answers
    /// [`Self::dump_events`], which reads each owner's own checkpoints.
    is_dump_only: bool,
}

impl Default for KvCacheGroupResidency {
    fn default() -> Self {
        // Every snapshot names the table's one directory and owner maps.
        let checkpoints = Arc::new(CheckpointDirectory::default());
        let owners = Arc::new(OwnerMap::default());
        let cache_owners = Arc::new(CacheOwnerMap::default());
        Self {
            registry: ArcSwap::from_pointee(OwnerRegistry {
                owners: owners.clone(),
                cache_owners: cache_owners.clone(),
                workers: FxHashMap::default(),
                checkpoints: checkpoints.clone(),
            }),
            registry_writer: Mutex::default(),
            active: AtomicBool::new(false),
            owners,
            cache_owners,
            checkpoints,
            is_dump_only: false,
        }
    }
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

    pub(crate) fn known_worker_read(&self) -> KnownWorkerRead {
        KnownWorkerRead {
            registry: self.registry.load(),
        }
    }

    /// Slots in the Device filter now; zero before the first Device
    /// checkpoint. The table grows as checkpoints crowd it.
    pub fn device_filter_slots(&self) -> usize {
        self.checkpoints
            .filter
            .get()
            .map_or(0, |filter| filter.load().slots.len())
    }

    /// Publish an owner's checkpoint changes; `touches_device` is whether
    /// they may change a Device set. If they crowded the Device filter,
    /// start its rebuild on a thread of its own. A dump-only table keeps no
    /// directory, so it publishes nothing.
    fn publish(
        &self,
        owner: ResidencyOwner,
        updates: &[(u64, TierMask)],
        state: &OwnerPresence,
        touches_device: bool,
    ) {
        if self.is_dump_only {
            return;
        }
        let grow = self.checkpoints.publish_counted(
            owner,
            updates,
            &state.shared.device_checkpoints,
            state.filter_bit,
            touches_device,
        );
        if !grow {
            return;
        }
        let checkpoints = self.checkpoints.clone();
        let spawned = std::thread::Builder::new()
            .name("kv-ckpt-filter".to_string())
            .spawn(move || checkpoints.grow_filter());
        if let Err(error) = spawned {
            // The table stays as it is; the next publish that crowds it asks again.
            self.checkpoints
                .filter_gate
                .growing
                .store(false, Ordering::Release);
            tracing::warn!(%error, "could not start the Device checkpoint filter rebuild");
        }
    }

    pub(crate) fn device_records(&self) -> DeviceRecords<'_> {
        DeviceRecords::new(&self.checkpoints)
    }

    /// Whether any worker has ever held a Device checkpoint here. False is
    /// exact: the Device filter is built by the first one. One load, so a
    /// lookup asks it under a tree guard.
    pub(crate) fn has_held_device_checkpoints(&self) -> bool {
        self.checkpoints.filter.get().is_some()
    }

    pub(crate) fn read_view(&self) -> CheckpointReadView {
        CheckpointReadView {
            registry: RegistryRead::Guard(self.registry.load()),
            tracked: FxHashMap::default(),
            hybrid_cache_owners: FxHashMap::default(),
        }
    }

    /// The owner's handle, copied out of the registry: the caller locks the
    /// owner, or writes the registry, with no registry shard held.
    fn owner(&self, owner: ResidencyOwner) -> Option<Arc<RwLock<OwnerPresence>>> {
        self.owners.get(&owner).map(|state| state.value().clone())
    }

    fn publish_reset(
        &self,
        owner: ResidencyOwner,
        previous: FxHashMap<u64, TierMask>,
        state: &OwnerPresence,
    ) {
        if self.is_dump_only {
            return;
        }
        // Whether the owner held or holds a Device checkpoint.
        let mut touches_device = false;
        let mut updates = state
            .complete_checkpoints
            .iter()
            .map(|(&hash, &mask)| {
                touches_device |= mask & 1 != 0;
                (hash, mask)
            })
            .collect::<Vec<_>>();
        updates.extend(previous.into_iter().filter_map(|(hash, mask)| {
            touches_device |= mask & 1 != 0;
            (!state.complete_checkpoints.contains_key(&hash)).then_some((hash, 0))
        }));
        self.publish(owner, &updates, state, touches_device);
    }

    fn clear_owner(&self, owner: ResidencyOwner, state: &mut OwnerPresence) {
        if let Some(worker) = owner.as_worker() {
            self.checkpoints
                .forget_predictions(worker, &state.shared.predicted_from);
        }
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
        let mut writer = self.registry_writer.lock();
        if let Some(state) = self.owner(owner) {
            return state;
        }
        let (state, summary) = Self::new_registration(&mut writer, owner);
        if let Some((worker, summary)) = summary {
            // Before `owners`: once an event finds the owner, a new query
            // finds its summary.
            let mut workers = self.registry.load().workers.clone();
            workers.insert(worker, summary);
            self.publish_summaries(&mut writer, workers);
        }
        self.list(&mut writer, owner, state.clone());
        state
    }

    /// A registration for an owner the registry does not list and, for a
    /// worker, the summary its snapshots carry. Under the registry lock.
    fn new_registration(
        writer: &mut RegistryWriter,
        owner: ResidencyOwner,
    ) -> (
        Arc<RwLock<OwnerPresence>>,
        Option<(WorkerWithDpRank, WorkerSummary)>,
    ) {
        let mut presence = OwnerPresence::default();
        let summary = owner.as_worker().map(|worker| {
            presence.filter_bit = 1u64 << (writer.filter_bits_assigned % u64::BITS);
            writer.filter_bits_assigned = writer.filter_bits_assigned.wrapping_add(1);
            let summary = WorkerSummary {
                shared: presence.shared.clone(),
                filter_bit: presence.filter_bit,
            };
            (worker, summary)
        });
        (Arc::new(RwLock::new(presence)), summary)
    }

    /// List a registration, after the snapshot with its summary is
    /// published. Under the registry lock.
    fn list(
        &self,
        writer: &mut RegistryWriter,
        owner: ResidencyOwner,
        state: Arc<RwLock<OwnerPresence>>,
    ) {
        self.owners.insert(owner, state);
        if matches!(owner, ResidencyOwner::CacheOwner(_)) {
            self.cache_owners.insert(owner.compact_key(), owner);
        }
        writer.listed += 1;
        self.active.store(true, Ordering::Relaxed);
    }

    /// Publish a snapshot with `workers` for its summaries. Under the
    /// registry lock. The snapshot it replaces is kept, and the earlier
    /// ones that no lookup holds any more are dropped here.
    fn publish_summaries(
        &self,
        writer: &mut RegistryWriter,
        workers: FxHashMap<WorkerWithDpRank, WorkerSummary>,
    ) {
        let next = Arc::new(self.registry.load().with_workers(workers));
        let previous = self.registry.swap(next);
        // A lookup that loaded a snapshot has a reference count of its own
        // once the `swap` that replaced the snapshot returns, and none
        // loads it afterwards: a count of one is this list's alone.
        writer
            .replaced
            .retain(|snapshot| Arc::strong_count(snapshot) > 1);
        writer.replaced.push(previous);
    }

    /// Declare the owners as [`Self::declare_layout`] does, with one
    /// snapshot for all of them: a pass over a fleet's workers copies the
    /// summaries once, not once per rank.
    pub(crate) fn declare_layouts(&self, owners: &[ResidencyOwner]) {
        // The listed owners in front of the first unlisted one take one
        // lookup each: no registry lock, and no reference count on a handle.
        // Owners that are all declared end here.
        let Some(first_unlisted) = owners
            .iter()
            .position(|owner| !self.owners.contains_key(owner))
        else {
            return;
        };
        let owners = &owners[first_unlisted..];
        // See `get_or_create` for what this lock orders.
        let mut writer = self.registry_writer.lock();
        let mut workers = None;
        let mut registered = Vec::with_capacity(owners.len());
        let mut named = FxHashSet::default();
        for &owner in owners {
            // Listed, or named twice.
            if self.owners.contains_key(&owner) || !named.insert(owner) {
                continue;
            }
            let (state, summary) = Self::new_registration(&mut writer, owner);
            if let Some((worker, summary)) = summary {
                workers
                    .get_or_insert_with(|| self.registry.load().workers.clone())
                    .insert(worker, summary);
            }
            registered.push((owner, state));
        }
        // Before `owners`: once an event finds an owner, a new query finds
        // its summary.
        if let Some(workers) = workers {
            self.publish_summaries(&mut writer, workers);
        }
        for (owner, state) in registered {
            self.list(&mut writer, owner, state);
        }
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
        self.apply_registering(event, |_| {})
    }

    /// [`Self::apply`] for a caller that holds events it has not applied
    /// yet. If `event` registers its owner, `queued` adds the owners that
    /// those events register, and one snapshot lists them all. `queued` may
    /// add an owner more than once, and owners that are listed.
    pub(crate) fn apply_registering(
        &self,
        event: &RouterEvent,
        queued: impl FnOnce(&mut Vec<ResidencyOwner>),
    ) -> bool {
        if event.kv_cache_group.is_none() {
            return false;
        }
        // A tagged event that the table keeps nothing for is still consumed.
        let Some(owner) = presence_owner(event) else {
            return true;
        };
        match &event.event.data {
            KvCacheEventData::Stored(data) => {
                // Registers the owner as hybrid even when the event carries no
                // checkpoint, which is how a publisher announces itself.
                let state = self.owner(owner).unwrap_or_else(|| {
                    // The event's owner goes last. A backlog's events come
                    // mostly from listed owners, and `declare_layouts`
                    // passes the listed owners in front of the first
                    // unlisted one without the registry lock.
                    let mut owners = Vec::new();
                    queued(&mut owners);
                    if !owners.is_empty() {
                        owners.push(owner);
                        self.declare_layouts(&owners);
                    }
                    self.get_or_create(owner)
                });
                let mut state = state.write();
                if state.shared.is_retired.load(Ordering::Relaxed) {
                    return true;
                }
                let updates = EventUpdates::collect(
                    data.blocks.iter().map(|block| block.block_hash.0),
                    |hash| state.store(hash, event.storage_tier),
                );
                self.publish(
                    owner,
                    updates.as_slice(),
                    &state,
                    event.storage_tier == StorageTier::Device,
                );
            }
            KvCacheEventData::Removed(data) => {
                if let Some(state) = self.owner(owner) {
                    let mut state = state.write();
                    if state.shared.is_retired.load(Ordering::Relaxed) {
                        return true;
                    }
                    let updates = EventUpdates::collect(
                        data.block_hashes.iter().map(|hash| hash.0),
                        |hash| state.remove(hash, event.storage_tier),
                    );
                    self.publish(
                        owner,
                        updates.as_slice(),
                        &state,
                        event.storage_tier == StorageTier::Device,
                    );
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

    /// How many workers the snapshot before the current one lists; `None`
    /// before the first publish.
    #[cfg(test)]
    pub(crate) fn replaced_snapshot_workers(&self) -> Option<usize> {
        let writer = self.registry_writer.lock();
        writer
            .replaced
            .last()
            .map(|snapshot| snapshot.workers.len())
    }

    /// Retire one rank of a worker. The rank is its registry key, so it is
    /// looked up. Only the removal of a whole worker walks the registry, to
    /// find the worker's ranks.
    pub(crate) fn remove_worker_rank(&self, worker: WorkerWithDpRank) {
        self.remove_worker_ranks(&[worker]);
    }

    /// Retire the ranks as [`Self::remove_worker_rank`] does, with one
    /// snapshot for all of them.
    pub(crate) fn remove_worker_ranks(&self, workers: &[WorkerWithDpRank]) {
        let retired: Vec<RetiredOwner> = workers
            .iter()
            .filter_map(|&worker| {
                let owner = ResidencyOwner::worker(worker);
                self.owner(owner).map(|state| (owner, state))
            })
            .collect();
        if !retired.is_empty() {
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
    /// dropped, a query gives it no checkpoint credit, and it takes no
    /// prediction.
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
        for (owner, state) in owners {
            let mut state = state.write();
            // Another removal of the same worker may have got here first.
            if !state.shared.is_retired.load(Ordering::Relaxed) {
                // Before its predictions are dropped: see
                // `CheckpointDirectory::predict`.
                state.shared.is_retired.store(true, Ordering::Relaxed);
                self.clear_owner(*owner, &mut state);
            }
        }
    }

    /// Drop retired owners from the registry. Each is dropped only while
    /// the registry still lists the registration that was retired: when two
    /// removals of one worker overlap, the worker may have registered again
    /// by the time the second gets here.
    fn unlist(&self, retired: &[RetiredOwner]) {
        let mut writer = self.registry_writer.lock();
        let mut unlisted_workers = Vec::new();
        for (owner, state) in retired {
            let unlisted = self
                .owners
                .remove_if(owner, |_, registered| Arc::ptr_eq(registered, state));
            if unlisted.is_none() {
                continue;
            }
            writer.listed -= 1;
            if let Some(worker) = owner.as_worker() {
                unlisted_workers.push(worker);
            }
        }
        // A worker's summary goes with its registration: one copy of the
        // summaries for the removal, however many ranks it unlisted.
        if !unlisted_workers.is_empty() {
            let mut workers = self.registry.load().workers.clone();
            for worker in &unlisted_workers {
                workers.remove(worker);
            }
            self.publish_summaries(&mut writer, workers);
        }
        self.active.store(writer.listed != 0, Ordering::Relaxed);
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
                if state.shared.is_retired.load(Ordering::Relaxed) {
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
        self.lists(ResidencyOwner::worker(worker))
    }

    /// Whether the registry lists the owner. A declaration or a recurrent
    /// checkpoint `Stored` lists it, and a removal unlists it.
    pub(crate) fn lists(&self, owner: ResidencyOwner) -> bool {
        self.owners.contains_key(&owner)
    }

    /// Whether a lookup that starts now reads the owner as hybrid
    /// ([`CheckpointReadView::capture_hybrid`]). A worker is read from the
    /// registry snapshot: no lock, and no write to a line that the lanes
    /// share. A worker that the registry lists is in the snapshot.
    pub(crate) fn reads_as_hybrid(&self, owner: ResidencyOwner) -> bool {
        match owner {
            ResidencyOwner::Worker(worker) => self.registry.load().workers.contains_key(&worker),
            ResidencyOwner::CacheOwner(_) => self.lists(owner),
        }
    }

    /// A hybrid worker that was just routed a prompt of `position` full blocks
    /// ending at `hash` is expected to keep a checkpoint there. The
    /// prediction lives for `ttl`, the lifetime of the predict-on-route
    /// overlay that holds the predicted blocks beside it.
    pub fn predict_checkpoint(
        &self,
        worker: WorkerWithDpRank,
        position: usize,
        hash: ExternalSequenceBlockHash,
        ttl: Duration,
    ) {
        // One load answers for a router that has no hybrid worker.
        if !self.is_active() {
            return;
        }
        self.checkpoints
            .predict(&self.registry.load().workers, worker, position, hash, ttl);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::KvCacheRemoveData;

    // Shortcuts for tests that build a record or the directory by hand.
    impl FromIterator<WorkerWithDpRank> for CheckpointWorkerSet {
        fn from_iter<T: IntoIterator<Item = WorkerWithDpRank>>(workers: T) -> Self {
            let mut set = Self::default();
            for worker in workers {
                set.insert(worker);
            }
            set
        }
    }

    impl CheckpointPresence {
        fn update(&mut self, owner: ResidencyOwner, mask: TierMask) -> DeviceMembership {
            self.update_counted(owner, mask, &Default::default())
        }
    }

    impl CheckpointDirectory {
        fn is_empty(&self) -> bool {
            self.entries.is_empty()
        }

        /// Directory-only publication for tests that do not read the owner count.
        fn publish(&self, owner: ResidencyOwner, updates: Vec<(u64, TierMask)>) {
            let _ = self.publish_device(owner, updates, &AtomicUsize::new(0), 1);
        }

        /// [`Self::publish_counted`] for updates that may change a Device set.
        fn publish_device(
            &self,
            owner: ResidencyOwner,
            updates: Vec<(u64, TierMask)>,
            device_checkpoints: &AtomicUsize,
            filter_bit: u64,
        ) -> bool {
            self.publish_counted(owner, &updates, device_checkpoints, filter_bit, true)
        }
    }

    /// A hash's slot in a new filter table.
    fn first_slot(hash: u64) -> usize {
        let shift = u64::BITS - DEVICE_FILTER_MIN_SLOTS.trailing_zeros();
        (hash.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> shift) as usize
    }

    impl KnownWorkerRead {
        fn is_known_worker(&self, worker: WorkerWithDpRank) -> bool {
            self.registry.workers.contains_key(&worker)
        }
    }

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

    fn compare_owners(left: &ResidencyOwner, right: &ResidencyOwner) -> std::cmp::Ordering {
        match (left, right) {
            (ResidencyOwner::Worker(left), ResidencyOwner::Worker(right)) => left.cmp(right),
            (ResidencyOwner::CacheOwner(left), ResidencyOwner::CacheOwner(right)) => {
                left.cmp(right)
            }
            (ResidencyOwner::Worker(_), ResidencyOwner::CacheOwner(_)) => std::cmp::Ordering::Less,
            (ResidencyOwner::CacheOwner(_), ResidencyOwner::Worker(_)) => {
                std::cmp::Ordering::Greater
            }
        }
    }

    /// The owners the view tracks that hold a checkpoint at `hash` on `tier`,
    /// in a fixed order, read through the production reader.
    fn owners_at(
        view: &CheckpointReadView,
        hash: ExternalSequenceBlockHash,
        tier: StorageTier,
    ) -> std::vec::IntoIter<ResidencyOwner> {
        let mut owners = Vec::new();
        if tier == StorageTier::Device {
            view.device_records().visit(hash, u64::MAX, |workers| {
                owners.extend(workers.iter().copied().map(ResidencyOwner::worker));
            });
        } else {
            view.visit_owners(hash, tier, |current| owners.extend(current.iter().copied()));
        }
        owners.retain(|owner| view.is_hybrid(*owner));
        owners.sort_by(compare_owners);
        owners.into_iter()
    }

    /// The Device workers of `hash`, read through the production reader with
    /// every filter bit set.
    fn device_workers(
        table: &KvCacheGroupResidency,
        hash: ExternalSequenceBlockHash,
    ) -> Option<FxHashSet<WorkerWithDpRank>> {
        let mut workers = None;
        table.device_records().visit(hash, u64::MAX, |current| {
            workers = Some(current.workers.clone());
        });
        workers
    }

    fn has_checkpoint(
        table: &KvCacheGroupResidency,
        owner: ResidencyOwner,
        hash: u64,
        tier: StorageTier,
    ) -> bool {
        let mut view = table.read_view();
        view.track_owner(owner);
        owners_at(&view, ExternalSequenceBlockHash(hash), tier).any(|candidate| candidate == owner)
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

    /// An event that names one checkpoint keeps its change inline. One that
    /// names several publishes each checkpoint it changed and no other.
    #[test]
    fn an_event_publishes_the_checkpoints_it_changed() {
        let mut state = OwnerPresence::default();
        let mut store = |hashes: &[u64]| {
            EventUpdates::collect(hashes.iter().copied(), |hash| {
                state.store(hash, StorageTier::Device)
            })
        };
        assert_eq!(store(&[12]), EventUpdates::One(Some((12, 1))));
        // A repeat changes nothing.
        assert_eq!(store(&[12]), EventUpdates::One(None));
        assert!(store(&[12]).as_slice().is_empty());
        assert_eq!(
            store(&[11, 12, 13]),
            EventUpdates::Many(vec![(11, 1), (13, 1)])
        );
        assert_eq!(store(&[]), EventUpdates::Many(Vec::new()));

        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(7, 0);
        let owner = ResidencyOwner::worker(worker);
        assert!(table.apply(&checkpoint(worker, StorageTier::Device, 12)));
        let mut stored = checkpoint(worker, StorageTier::Device, 11);
        if let KvCacheEventData::Stored(data) = &mut stored.event.data {
            data.blocks
                .extend([12, 13].map(|hash| KvCacheStoredBlockData {
                    block_hash: ExternalSequenceBlockHash(hash),
                    tokens_hash: LocalBlockHash(0),
                    mm_extra_info: None,
                }));
        }
        assert!(table.apply(&stored));
        for hash in [11, 12, 13] {
            assert!(has_checkpoint(&table, owner, hash, StorageTier::Device));
        }
        let device_checkpoints = || {
            let registered = table.owner(owner).unwrap();
            let state = registered.read();
            state.shared.device_checkpoints.load(Ordering::Relaxed)
        };
        assert_eq!(device_checkpoints(), 3);

        let mut removal = checkpoint(worker, StorageTier::Device, 11);
        removal.event.data = KvCacheEventData::Removed(KvCacheRemoveData {
            block_hashes: [11, 13, 14].map(ExternalSequenceBlockHash).to_vec(),
        });
        assert!(table.apply(&removal));
        assert!(has_checkpoint(&table, owner, 12, StorageTier::Device));
        for hash in [11, 13, 14] {
            assert!(!has_checkpoint(&table, owner, hash, StorageTier::Device));
        }
        assert_eq!(device_checkpoints(), 1);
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
        let registered = table.owner(owner).unwrap();
        assert!(registered.read().shared.is_retired.load(Ordering::Relaxed));
        table.apply(&checkpoint(worker, StorageTier::Device, 22));
        assert!(table.checkpoints.entries.is_empty());

        table.unlist(&retired);
        assert!(!table.is_hybrid(worker) && !table.is_active());
        // The worker's summary went with its registration.
        assert!(table.read_view().worker_read(worker).is_none());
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
        assert!(table.read_view().worker_read(worker).is_some());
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
        assert!(!restored.read_view().track_owner(owner));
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
        assert!(declared.track_owner(owners[0]));
        assert!(
            owners_at(&declared, hash, StorageTier::Device)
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
            owners_at(&view, hash, StorageTier::Device).collect::<Vec<_>>(),
            owners
        );
        assert_eq!(
            owners_at(&view, hash, StorageTier::HostPinned).collect::<Vec<_>>(),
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
            owners_at(&view, hash, StorageTier::Device).collect::<Vec<_>>(),
            [owners[1]]
        );
        assert_eq!(
            owners_at(&view, hash, StorageTier::HostPinned).collect::<Vec<_>>(),
            [owners[0]]
        );

        // Retiring one rank leaves the other's checkpoints.
        table.remove_worker_rank(first);
        assert_eq!(
            owners_at(&view, hash, StorageTier::Device).collect::<Vec<_>>(),
            [owners[1]]
        );
        assert!(
            owners_at(&view, hash, StorageTier::HostPinned)
                .next()
                .is_none()
        );
        table.remove_worker(7);
        assert!(table.checkpoints.is_empty());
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
        assert!(view.track_owner(owner));
        assert_eq!(owners_at(&view, hash, StorageTier::Device).count(), 1);

        // It stops being hybrid when it is removed.
        table.remove_worker_rank(worker);
        assert!(!table.is_hybrid(worker));
        assert!(!table.is_active());
        assert!(table.checkpoints.is_empty());
    }

    /// A view credits only the owners the query tracked. The workers it
    /// knows are those of its snapshot: one that registers after the view
    /// was taken stays unknown to it, whether the view tracked it before or
    /// not.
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
        assert!(!view.is_hybrid(ResidencyOwner::worker(a)));
        view.track_owner(ResidencyOwner::worker(a));
        assert_eq!(
            owners_at(&view, ExternalSequenceBlockHash(11), StorageTier::Device)
                .collect::<Vec<_>>()
                .as_slice(),
            &[ResidencyOwner::worker(a)]
        );
        assert!(!view.is_hybrid(ResidencyOwner::worker(b)));
        view.track_owner(ResidencyOwner::worker(b));
        assert_eq!(
            owners_at(&view, ExternalSequenceBlockHash(11), StorageTier::Device)
                .collect::<Vec<_>>()
                .as_slice(),
            &[ResidencyOwner::worker(a), ResidencyOwner::worker(b)]
        );
        assert!(!view.track_owner(ResidencyOwner::worker(later)));
        for worker in [later, untracked] {
            table.apply(&checkpoint(worker, StorageTier::Device, 11));
        }
        assert!(!view.track_owner(ResidencyOwner::worker(later)));
        assert_eq!(
            owners_at(&view, ExternalSequenceBlockHash(11), StorageTier::Device)
                .collect::<Vec<_>>()
                .as_slice(),
            &[ResidencyOwner::worker(a), ResidencyOwner::worker(b)]
        );
        // The view's snapshot is older than this worker's registration.
        assert!(!view.track_owner(ResidencyOwner::worker(untracked)));
        assert!(
            table
                .read_view()
                .track_owner(ResidencyOwner::worker(untracked))
        );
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
        // A hint names a cache owner by its key. The view answers for the
        // hybrid cache owners it tracks, and never for a worker.
        assert_eq!(view.hybrid_cache_owner(cache_owner.compact_key()), None);
        assert_eq!(
            view.track_cache_owner(cache_owner.compact_key()),
            Some(cache_owner)
        );
        assert_eq!(
            view.track_cache_owner(cache_owner.compact_key()),
            Some(cache_owner)
        );
        assert_eq!(
            view.hybrid_cache_owner(cache_owner.compact_key()),
            Some(cache_owner)
        );
        view.track_owner(worker_owner);
        assert_eq!(view.track_cache_owner(worker_owner.compact_key()), None);
        assert_eq!(view.hybrid_cache_owner(worker_owner.compact_key()), None);
        // Tracked by owner, the cache owner is found under the same key.
        let mut by_owner = table.read_view();
        by_owner.track_owner(cache_owner);
        assert_eq!(
            by_owner.hybrid_cache_owner(cache_owner.compact_key()),
            Some(cache_owner)
        );
        let owners = owners_at(
            &view,
            ExternalSequenceBlockHash(11),
            StorageTier::HostPinned,
        )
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
        assert!(cleared.is_hybrid(cache_owner));
        assert_eq!(
            owners_at(
                &cleared,
                ExternalSequenceBlockHash(11),
                StorageTier::HostPinned
            )
            .collect::<Vec<_>>()
            .as_slice(),
            &[worker_owner]
        );
    }

    #[test]
    fn checkpoint_fingerprint_tracks_insert_remove_and_duplicate_updates() {
        let mut workers = CheckpointWorkerSet::default();
        let mut rng = fastrand::Rng::with_seed(7);
        for _ in 0..10_000 {
            let worker = WorkerWithDpRank::new(rng.u64(..32), rng.u32(..4));
            if rng.bool() {
                workers.insert(worker);
                let fingerprint = workers.fingerprint;
                assert!(!workers.insert(worker));
                assert_eq!(workers.fingerprint, fingerprint);
            } else {
                workers.remove(&worker);
                let fingerprint = workers.fingerprint;
                assert!(!workers.remove(&worker));
                assert_eq!(workers.fingerprint, fingerprint);
            }
            let rebuilt = workers
                .iter()
                .copied()
                .map(checkpoint_worker_fingerprint)
                .fold(0, |fingerprint, member| fingerprint ^ member);
            assert_eq!(workers.fingerprint, rebuilt);
        }
        let members = workers.iter().copied().collect::<Vec<_>>();
        for worker in members {
            assert!(workers.remove(&worker));
        }
        assert!(workers.is_empty());
        assert_eq!(workers.fingerprint, 0);
    }

    #[test]
    fn checkpoint_fingerprint_follows_tiers_and_owner_removal() {
        let first = WorkerWithDpRank::new(7, 0);
        let other_rank = WorkerWithDpRank::new(7, 1);
        let first_owner = ResidencyOwner::worker(first);
        let other_owner = ResidencyOwner::worker(other_rank);
        let mut record = CheckpointPresence::default();
        record.update(first_owner, 1);
        record.update(other_owner, 1);
        let both = CheckpointWorkerSet::from_iter([other_rank, first]);
        assert_eq!(record.device_workers, both);

        // An idempotent publish and a non-device tier change must preserve the
        // device fingerprint.
        record.update(first_owner, 1);
        record.update(first_owner, 3);
        assert_eq!(record.device_workers, both);
        record.update(first_owner, 1);
        assert_eq!(record.device_workers, both);
        record.update(other_owner, 2);
        assert_eq!(
            record.device_workers,
            CheckpointWorkerSet::from_iter([first])
        );
        record.update(first_owner, 0);
        record.update(other_owner, 0);
        assert!(record.is_empty());
        assert_eq!(record.device_workers, CheckpointWorkerSet::default());
    }

    #[test]
    fn device_filter_is_a_superset_and_clears_when_the_slot_empties() {
        let directory = CheckpointDirectory::default();
        let first = ResidencyOwner::worker(WorkerWithDpRank::new(7, 0));
        let second = ResidencyOwner::worker(WorkerWithDpRank::new(8, 0));
        let count = AtomicUsize::new(0);
        let may_hold = |hash, bits| {
            directory
                .filter
                .get()
                .is_some_and(|filter| filter.load().may_hold(hash, bits))
        };
        // No Device set anywhere: nothing can hold anyone.
        assert!(!may_hold(11, u64::MAX));
        directory.publish_device(first, vec![(11, 1)], &count, 0b01);
        assert!(may_hold(11, 0b01));
        assert!(!may_hold(11, 0b10));
        directory.publish_device(second, vec![(11, 1)], &count, 0b10);
        assert!(may_hold(11, 0b10));
        // A departed worker's bit may linger, but a holder's bit never drops.
        directory.publish_device(first, vec![(11, 0)], &count, 0b01);
        assert!(may_hold(11, 0b10));
        // Other tiers never enter the filter.
        assert_ne!(first_slot(11), first_slot(12));
        directory.publish_device(first, vec![(12, 2)], &count, 0b01);
        assert!(!may_hold(12, u64::MAX));
        // The last Device set leaving the slot clears every bit.
        directory.publish_device(second, vec![(11, 0)], &count, 0b10);
        assert!(!may_hold(11, u64::MAX));
        assert_eq!(count.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn device_filter_rules_out_another_hash_in_a_slot_that_names_one() {
        let directory = CheckpointDirectory::default();
        let worker = ResidencyOwner::worker(WorkerWithDpRank::new(7, 0));
        let count = AtomicUsize::new(0);
        // Two hashes that share a filter slot but not a fingerprint.
        let first_hash = 1u64;
        let second_hash = (2u64..)
            .find(|&hash| {
                first_slot(hash) == first_slot(first_hash)
                    && DeviceFilter::fingerprint(hash) != DeviceFilter::fingerprint(first_hash)
            })
            .unwrap();
        let may_hold = |hash| {
            directory
                .filter
                .get()
                .unwrap()
                .load()
                .may_hold(hash, u64::MAX)
        };
        directory.publish_device(worker, vec![(first_hash, 1)], &count, 0b01);
        // The slot names the first hash, so the second is ruled out unread.
        assert!(may_hold(first_hash));
        assert!(!may_hold(second_hash));
        // With both sets in the slot it names neither.
        directory.publish_device(worker, vec![(second_hash, 1)], &count, 0b01);
        assert!(may_hold(first_hash));
        assert!(may_hold(second_hash));
        // The slot cannot tell which hash is left, so it keeps answering "read".
        directory.publish_device(worker, vec![(first_hash, 0)], &count, 0b01);
        assert!(may_hold(second_hash));
        assert!(may_hold(first_hash));
        // Once the slot empties, it names the next hash again.
        directory.publish_device(worker, vec![(second_hash, 0)], &count, 0b01);
        assert!(!may_hold(second_hash));
        directory.publish_device(worker, vec![(second_hash, 1)], &count, 0b01);
        assert!(may_hold(second_hash));
        assert!(!may_hold(first_hash));
        directory.publish_device(worker, vec![(second_hash, 0)], &count, 0b01);
        assert!(directory.is_empty());
        assert_eq!(count.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn device_filter_keeps_a_held_bit_through_concurrent_slot_clears() {
        let directory = CheckpointDirectory::default();
        // Two hashes that share a filter slot but not a record.
        let first_hash = 1u64;
        let second_hash = (2u64..)
            .find(|&hash| first_slot(hash) == first_slot(first_hash))
            .unwrap();
        let first = ResidencyOwner::worker(WorkerWithDpRank::new(7, 0));
        let second = ResidencyOwner::worker(WorkerWithDpRank::new(8, 0));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let count = AtomicUsize::new(0);
                for _ in 0..50_000 {
                    directory.publish_device(first, vec![(first_hash, 1)], &count, 0b01);
                    directory.publish_device(first, vec![(first_hash, 0)], &count, 0b01);
                }
            });
            scope.spawn(|| {
                let count = AtomicUsize::new(0);
                for _ in 0..50_000 {
                    directory.publish_device(second, vec![(second_hash, 1)], &count, 0b10);
                    // The record holds the worker, so its bit must be visible.
                    assert!(
                        directory
                            .filter
                            .get()
                            .unwrap()
                            .load()
                            .may_hold(second_hash, 0b10)
                    );
                    directory.publish_device(second, vec![(second_hash, 0)], &count, 0b10);
                }
            });
        });
        assert!(directory.is_empty());
        let filter = directory.filter.get().unwrap().load();
        assert!(!filter.may_hold(first_hash, u64::MAX));
        assert_eq!(filter.slot(first_hash).records.load(Ordering::Relaxed), 0);
    }

    /// A directory whose first filter table has `slots` slots, so a test
    /// crowds it with a handful of records.
    fn directory_with_filter(slots: usize) -> CheckpointDirectory {
        let directory = CheckpointDirectory::default();
        assert!(
            directory
                .filter
                .set(ArcSwap::from_pointee(DeviceFilter::with_slots(slots)))
                .is_ok()
        );
        directory
    }

    fn filter_slots(directory: &CheckpointDirectory) -> usize {
        directory.filter.get().unwrap().load().slots.len()
    }

    /// The workers of `hash` on Device, read as a lookup reads them.
    fn held_by(directory: &CheckpointDirectory, hash: u64, bits: u64) -> Vec<WorkerWithDpRank> {
        let mut workers = Vec::new();
        DeviceRecords::new(directory).visit(ExternalSequenceBlockHash(hash), bits, |current| {
            workers.extend(current.iter().copied());
        });
        workers.sort_unstable();
        workers
    }

    /// A crowded table is rebuilt larger, and the new table answers exactly
    /// as the records do: every holder is found, and a slot clears when its
    /// last Device set empties.
    #[test]
    fn a_crowded_device_filter_is_rebuilt_larger_and_stays_exact() {
        let directory = directory_with_filter(64);
        let count = AtomicUsize::new(0);
        let worker = |id: u64| WorkerWithDpRank::new(id, 0);
        let bit = |id: u64| 1u64 << (id % 64);
        // 256 Device sets, each held by two of eight workers, and one set that
        // lives below Device and must not be counted.
        let holders = |hash: u64| [hash % 8, (hash + 3) % 8];
        let mut asked = false;
        for hash in 0..256u64 {
            for id in holders(hash) {
                asked |= directory.publish_device(
                    ResidencyOwner::worker(worker(id)),
                    vec![(hash, 1)],
                    &count,
                    bit(id),
                );
            }
        }
        let _ = directory.publish_device(
            ResidencyOwner::worker(worker(0)),
            vec![(1_000, 0b0010)],
            &count,
            bit(0),
        );
        // One publish was told to rebuild the table, and only one.
        assert!(asked);
        assert!(directory.filter_gate.growing.load(Ordering::Relaxed));
        assert_eq!(filter_slots(&directory), 64);
        assert!(!directory.claim_filter_growth());

        directory.grow_filter();
        assert!(!directory.filter_gate.growing.load(Ordering::Relaxed));
        // Twice the 256 Device sets.
        assert_eq!(filter_slots(&directory), 512);
        let table = directory.filter.get().unwrap().load_full();
        assert!(!table.should_grow());
        let counted: usize = table
            .slots
            .iter()
            .map(|slot| usize::from(slot.records.load(Ordering::Relaxed)))
            .sum();
        assert_eq!(counted, 256);
        for hash in 0..256u64 {
            let mut expected: Vec<_> = holders(hash).into_iter().map(worker).collect();
            expected.sort_unstable();
            for id in holders(hash) {
                assert_eq!(held_by(&directory, hash, bit(id)), expected, "hash {hash}");
            }
        }
        // A rebuild with nothing crowded leaves the table alone.
        directory.grow_filter();
        assert_eq!(filter_slots(&directory), 512);

        // Changes after the swap land in the new table: every slot clears.
        for hash in 0..256u64 {
            for id in holders(hash) {
                let _ = directory.publish_device(
                    ResidencyOwner::worker(worker(id)),
                    vec![(hash, 0)],
                    &count,
                    bit(id),
                );
            }
        }
        let table = directory.filter.get().unwrap().load_full();
        assert!(table.slots.iter().all(|slot| {
            slot.records.load(Ordering::Relaxed) == 0
                && slot.workers.load(Ordering::Relaxed) == 0
                && slot.tag.load(Ordering::Relaxed) == DEVICE_FILTER_ANY
        }));
        assert_eq!(table.crowded.0.load(Ordering::Relaxed), 0);
        assert_eq!(count.load(Ordering::Relaxed), 0);
    }

    /// A rebuild walks the records without the filter gate, so publishers
    /// change them meanwhile. A change to a set the walk has not read is
    /// left to the walk; one that fills a set, or changes a set the new
    /// table counts, goes to that table too. The table that is swapped in
    /// answers exactly as the records do.
    #[test]
    fn a_device_filter_rebuild_keeps_the_changes_made_around_its_walk() {
        let directory = directory_with_filter(64);
        let count = AtomicUsize::new(0);
        let worker = |id: u64| WorkerWithDpRank::new(id, 0);
        let publish = |id: u64, hash: u64, mask: TierMask| {
            let _ = directory.publish_device(
                ResidencyOwner::worker(worker(id)),
                vec![(hash, mask)],
                &count,
                1 << id,
            );
        };
        // The Device sets that the rebuild's table counts.
        let counted = || {
            let rebuild = directory.filter_gate.rebuild.read();
            rebuild.as_ref().unwrap().next.device_sets()
        };
        // Worker 0's 256 Device sets crowd the 64 slots.
        for hash in 0..256 {
            publish(0, hash, 1);
        }
        assert!(directory.filter.get().unwrap().load().should_grow());

        let mut pauses = 0;
        directory.grow_filter_with(|| {
            // Nothing holds the gate where the rebuild pauses: a publisher
            // does not wait for the rebuild here.
            assert!(directory.filter_gate.rebuild.try_write().is_some());
            pauses += 1;
            match pauses {
                // The walk has read nothing.
                1 => {
                    assert_eq!(counted(), 0);
                    // A second worker joins a set: the walk finds its bit.
                    publish(1, 0, 1);
                    // A set loses its last worker: the walk does not see it.
                    publish(0, 1, 0);
                    // A set empties and another worker fills it: counted
                    // here, and passed over by the walk.
                    publish(0, 2, 0);
                    publish(2, 2, 1);
                    // A worker joins that counted set.
                    publish(4, 2, 1);
                    // A new set.
                    publish(3, 1_000, 1);
                    // One that comes and goes.
                    publish(3, 1_001, 1);
                    publish(3, 1_001, 0);
                    assert_eq!(counted(), 2);
                }
                // The walk has read every record: hashes 0 and 3 to 255.
                2 => {
                    assert_eq!(counted(), 256);
                    // A worker joins a set the walk counted.
                    publish(5, 3, 1);
                    // A set the walk counted loses its last worker.
                    publish(0, 4, 0);
                    // One empties and another worker fills it.
                    publish(0, 5, 0);
                    publish(6, 5, 1);
                    // A new set, and one that comes and goes.
                    publish(7, 2_000, 1);
                    publish(7, 2_001, 1);
                    publish(7, 2_001, 0);
                    // The set a publisher counted before the walk empties.
                    publish(2, 2, 0);
                    publish(4, 2, 0);
                    // The set that emptied before the walk fills again.
                    publish(8, 1, 1);
                    assert_eq!(counted(), 256);
                }
                _ => unreachable!("the rebuild ran a second time"),
            }
        });
        assert_eq!(pauses, 2);
        assert!(directory.filter_gate.rebuild.read().is_none());
        // Twice the 256 sets that were live when the rebuild started.
        assert_eq!(filter_slots(&directory), 512);

        // Hashes 0, 1, 3, 5, 6 to 255, 1_000 and 2_000.
        let live = 4 + 250 + 2;
        assert_eq!(directory.entries.len(), live);
        let table = directory.filter.get().unwrap().load_full();
        assert_eq!(table.device_sets(), live);
        let sets = |slot: &DeviceFilterSlot| usize::from(slot.records.load(Ordering::Relaxed));
        let crowded = table.slots.iter().filter(|&slot| sets(slot) > 1).count();
        assert_eq!(table.crowded.0.load(Ordering::Relaxed), crowded);
        // A lookup finds every holder through that holder's own filter bit.
        assert_eq!(held_by(&directory, 0, 1), [worker(0), worker(1)]);
        assert_eq!(held_by(&directory, 0, 1 << 1), [worker(0), worker(1)]);
        assert_eq!(held_by(&directory, 1, 1 << 8), [worker(8)]);
        assert!(held_by(&directory, 2, u64::MAX).is_empty());
        assert_eq!(held_by(&directory, 3, 1 << 5), [worker(0), worker(5)]);
        assert!(held_by(&directory, 4, u64::MAX).is_empty());
        assert_eq!(held_by(&directory, 5, 1 << 6), [worker(6)]);
        for hash in 6..256 {
            assert_eq!(held_by(&directory, hash, 1), [worker(0)], "hash {hash}");
        }
        assert_eq!(held_by(&directory, 1_000, 1 << 3), [worker(3)]);
        assert_eq!(held_by(&directory, 2_000, 1 << 7), [worker(7)]);

        // The new table holds no count that the records do not: once every
        // set empties, every slot clears.
        publish(0, 0, 0);
        publish(1, 0, 0);
        publish(8, 1, 0);
        publish(0, 3, 0);
        publish(5, 3, 0);
        publish(6, 5, 0);
        for hash in 6..256 {
            publish(0, hash, 0);
        }
        publish(3, 1_000, 0);
        publish(7, 2_000, 0);
        assert!(directory.is_empty());
        assert_eq!(filter_slots(&directory), 512);
        assert!(table.slots.iter().all(|slot| {
            slot.records.load(Ordering::Relaxed) == 0
                && slot.workers.load(Ordering::Relaxed) == 0
                && slot.tag.load(Ordering::Relaxed) == DEVICE_FILTER_ANY
        }));
        assert_eq!(table.crowded.0.load(Ordering::Relaxed), 0);
        assert_eq!(count.load(Ordering::Relaxed), 0);
    }

    /// Device sets that arrive during a walk can crowd the table it swaps
    /// in. The rebuild then runs again, sized from the sets live by then.
    #[test]
    fn a_device_filter_rebuild_runs_again_while_its_table_is_crowded() {
        let directory = directory_with_filter(64);
        let count = AtomicUsize::new(0);
        let worker = |id: u64| WorkerWithDpRank::new(id, 0);
        let publish = |id: u64, hash: u64| {
            let _ = directory.publish_device(
                ResidencyOwner::worker(worker(id)),
                vec![(hash, 1)],
                &count,
                1 << id,
            );
        };
        for hash in 0..256 {
            publish(0, hash);
        }

        let mut pauses = 0;
        directory.grow_filter_with(|| {
            pauses += 1;
            match pauses {
                // The first run sized its table for the 256 sets. A
                // thousand more arrive before its walk.
                1 => {
                    for hash in 1_000..2_000 {
                        publish(1, hash);
                    }
                }
                2 => {}
                // The second run starts from the table the first swapped in.
                3 => assert_eq!(filter_slots(&directory), 512),
                4 => {}
                _ => unreachable!("the rebuild ran a third time"),
            }
        });
        assert_eq!(pauses, 4);
        // Twice the 1,256 sets, rounded up to a power of two.
        assert_eq!(filter_slots(&directory), 4_096);
        let table = directory.filter.get().unwrap().load_full();
        assert!(!table.should_grow());
        assert_eq!(table.device_sets(), 1_256);
        for hash in 0..256 {
            assert_eq!(held_by(&directory, hash, 1), [worker(0)], "hash {hash}");
        }
        for hash in 1_000..2_000 {
            assert_eq!(
                held_by(&directory, hash, 1 << 1),
                [worker(1)],
                "hash {hash}"
            );
        }
    }

    /// A rebuild that unwinds takes its table back from the publishers and
    /// gives up its claim, so a publisher can ask for the next rebuild.
    #[test]
    fn a_device_filter_rebuild_that_unwinds_leaves_the_live_table_in_place() {
        let directory = directory_with_filter(64);
        let count = AtomicUsize::new(0);
        let owner = ResidencyOwner::worker(WorkerWithDpRank::new(0, 0));
        // The publish that crowds the table claims the rebuild, as the one
        // that starts the rebuild thread does.
        let claimed = (0..256)
            .filter(|&hash| directory.publish_device(owner, vec![(hash, 1)], &count, 1))
            .count();
        assert_eq!(claimed, 1);
        assert!(!directory.claim_filter_growth(), "the claim is taken");

        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            directory.grow_filter_with(|| panic!("the walk failed"));
        }));
        assert!(unwound.is_err());
        assert!(directory.filter_gate.rebuild.read().is_none());
        assert_eq!(filter_slots(&directory), 64);
        // The table is still crowded, and the next publisher to ask gets
        // the claim.
        assert!(directory.claim_filter_growth());

        // A publisher goes on with the live table alone.
        let _ = directory.publish_device(owner, vec![(0, 0)], &count, 1);
        directory.grow_filter();
        assert_eq!(filter_slots(&directory), 512);
        let table = directory.filter.get().unwrap().load_full();
        assert_eq!(table.device_sets(), 255);
    }

    /// Publishers keep storing and removing checkpoints while the table is
    /// rebuilt under them. No update is lost between two tables.
    #[test]
    fn device_filter_rebuilds_lose_no_concurrent_update() {
        // One publisher fewer, also when its assertion fails: the rebuild
        // thread then ends and the scope reports the failure.
        struct Publishing<'a>(&'a AtomicUsize);
        impl Drop for Publishing<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Relaxed);
            }
        }
        let directory = directory_with_filter(64);
        let publishing = AtomicUsize::new(4);
        let rebuilds = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for id in 0..4u64 {
                let (directory, publishing) = (&directory, &publishing);
                scope.spawn(move || {
                    let _publishing = Publishing(publishing);
                    let worker = WorkerWithDpRank::new(id, 0);
                    let owner = ResidencyOwner::worker(worker);
                    let count = AtomicUsize::new(0);
                    let hashes: Vec<u64> = (0..512).map(|offset| id * 10_000 + offset).collect();
                    for round in 0..40 {
                        for &hash in &hashes {
                            let _ =
                                directory.publish_device(owner, vec![(hash, 1)], &count, 1 << id);
                            // The record holds the worker, so the filter must say so,
                            // in whichever table the read finds.
                            assert_eq!(
                                held_by(directory, hash, 1 << id),
                                [worker],
                                "round {round}, hash {hash}"
                            );
                        }
                        // The last round leaves the even hashes in place.
                        for &hash in hashes.iter().filter(|&&hash| round < 39 || hash % 2 == 1) {
                            let _ =
                                directory.publish_device(owner, vec![(hash, 0)], &count, 1 << id);
                        }
                    }
                });
            }
            scope.spawn(|| {
                // The count is read before each rebuild, so one rebuild
                // follows the last publisher however the threads are
                // scheduled. The table is crowded by then if none ran
                // earlier, so that rebuild replaces it.
                let mut publishers_done = false;
                while !publishers_done {
                    publishers_done = publishing.load(Ordering::Relaxed) == 0;
                    let before = filter_slots(&directory);
                    directory.grow_filter();
                    if filter_slots(&directory) != before {
                        rebuilds.fetch_add(1, Ordering::Relaxed);
                    }
                    std::thread::yield_now();
                }
            });
        });
        assert!(rebuilds.load(Ordering::Relaxed) > 0);
        // Four workers, 256 even hashes each.
        assert_eq!(directory.entries.len(), 4 * 256);
        let table = directory.filter.get().unwrap().load_full();
        let counted: usize = table
            .slots
            .iter()
            .map(|slot| usize::from(slot.records.load(Ordering::Relaxed)))
            .sum();
        assert_eq!(counted, 4 * 256);
        for id in 0..4u64 {
            for offset in (0..512).step_by(2) {
                assert_eq!(
                    held_by(&directory, id * 10_000 + offset, 1 << id),
                    [WorkerWithDpRank::new(id, 0)]
                );
            }
        }
    }

    /// Through the table: a checkpoint event that crowds the filter starts
    /// its rebuild on a thread of its own. The first table is small here, so
    /// one event crowds it; the rebuild itself is tested on the directory.
    #[test]
    fn checkpoint_events_grow_the_device_filter_in_the_background() {
        const SLOTS: usize = 64;
        let table = KvCacheGroupResidency::new();
        assert_eq!(table.device_filter_slots(), 0);
        assert!(
            table
                .checkpoints
                .filter
                .set(ArcSwap::from_pointee(DeviceFilter::with_slots(SLOTS)))
                .is_ok()
        );
        let worker = WorkerWithDpRank::new(7, 0);
        // Two Device sets per slot at scattered hashes, in one event: more
        // than half of the slots then hold two or more.
        let sets = 2 * SLOTS as u64;
        let hash_of = |index: u64| checkpoint_worker_fingerprint(WorkerWithDpRank::new(index, 0));
        let mut event = checkpoint(worker, StorageTier::Device, 0);
        let KvCacheEventData::Stored(store) = &mut event.event.data else {
            unreachable!()
        };
        store.blocks = (0..sets)
            .map(|index| KvCacheStoredBlockData {
                block_hash: ExternalSequenceBlockHash(hash_of(index)),
                tokens_hash: LocalBlockHash(0),
                mm_extra_info: None,
            })
            .collect();
        assert!(table.apply(&event));
        let deadline = Instant::now() + Duration::from_secs(10);
        while table.device_filter_slots() == SLOTS {
            assert!(Instant::now() < deadline, "the filter was not rebuilt");
            std::thread::sleep(Duration::from_millis(1));
        }
        // Twice the Device sets that were live when the rebuild ran.
        assert_eq!(table.device_filter_slots(), 2 * sets as usize);
        for index in [0, 1, sets / 2, sets - 1] {
            assert_eq!(
                device_workers(&table, ExternalSequenceBlockHash(hash_of(index))),
                Some(FxHashSet::from_iter([worker]))
            );
        }
        assert_eq!(
            device_workers(&table, ExternalSequenceBlockHash(hash_of(sets + 5))),
            None
        );
    }

    /// A holder is stored once, and the lower-tier sets exist only while an
    /// owner holds the checkpoint below Device.
    #[test]
    fn a_record_allocates_lower_tier_sets_only_while_they_have_an_owner() {
        let worker = WorkerWithDpRank::new(7, 0);
        let owner = ResidencyOwner::worker(worker);
        let mut record = CheckpointPresence::default();

        assert_eq!(record.update(owner, 0b0001), DeviceMembership::Joined);
        assert!(record.lower_owners.is_none());

        // Device and Disk: the Device set is untouched, the Disk set gains it.
        assert_eq!(record.update(owner, 0b0101), DeviceMembership::Unchanged);
        let lower = record.lower_owners.as_ref().unwrap();
        assert!(lower[0].is_empty() && lower[2].is_empty());
        assert_eq!(lower[1], FxHashSet::from_iter([owner]));
        assert_eq!(
            record.device_workers.workers,
            FxHashSet::from_iter([worker])
        );

        // Back to Device only: the lower-tier sets are freed.
        assert_eq!(record.update(owner, 0b0001), DeviceMembership::Unchanged);
        assert!(record.lower_owners.is_none());
        assert!(!record.is_empty());

        // Disk only, then nothing.
        assert_eq!(record.update(owner, 0b0100), DeviceMembership::Left);
        assert!(record.device_workers.is_empty() && !record.is_empty());
        assert_eq!(record.update(owner, 0), DeviceMembership::Unchanged);
        assert!(record.is_empty());
    }

    /// The lower-tier counters follow a record's lower-tier sets.
    #[test]
    fn lower_tier_members_follow_the_boxed_sets() {
        let directory = CheckpointDirectory::default();
        let owner = ResidencyOwner::worker(WorkerWithDpRank::new(7, 0));
        assert!(!directory.tier_has_checkpoints(StorageTier::HostPinned));
        directory.publish(owner, vec![(11, 0b0011), (12, 0b1000)]);
        assert!(directory.tier_has_checkpoints(StorageTier::HostPinned));
        assert!(!directory.tier_has_checkpoints(StorageTier::Disk));
        assert!(directory.tier_has_checkpoints(StorageTier::External));
        let mut seen = Vec::new();
        directory.visit_owners(
            ExternalSequenceBlockHash(11),
            StorageTier::HostPinned,
            |owners| {
                seen.extend(owners.iter().copied());
            },
        );
        assert_eq!(seen, [owner]);
        // Device is not visited here, and a tier without the owner is not either.
        let mut visited = false;
        for tier in [StorageTier::Device, StorageTier::Disk] {
            directory.visit_owners(ExternalSequenceBlockHash(11), tier, |_| visited = true);
        }
        assert!(!visited);
        directory.publish(owner, vec![(11, 0b0001), (12, 0)]);
        assert!(!directory.tier_has_checkpoints(StorageTier::HostPinned));
        assert!(!directory.tier_has_checkpoints(StorageTier::External));
        assert_eq!(directory.entries.len(), 1);
    }

    #[test]
    fn checkpoint_removal_preserves_other_owners_and_reclaims_empty_records() {
        let directory = CheckpointDirectory::default();
        let first = ResidencyOwner::worker(WorkerWithDpRank::new(7, 0));
        let second = ResidencyOwner::worker(WorkerWithDpRank::new(8, 0));
        directory.publish(first, vec![(11, 0)]);
        assert!(directory.is_empty());
        directory.publish(first, vec![(11, 1)]);
        directory.publish(second, vec![(11, 2)]);
        directory.publish(first, vec![(11, 0)]);
        {
            let entry = directory.entries.get(&11).unwrap();
            let record = entry.value();
            assert!(record.device_workers.is_empty());
            let lower = record.lower_owners.as_ref().unwrap();
            assert_eq!(lower[0], FxHashSet::from_iter([second]));
        }
        directory.publish(second, vec![(11, 0)]);
        assert!(directory.is_empty());
        directory.publish(first, vec![(11, 1)]);
        assert_eq!(
            directory.entries.get(&11).unwrap().device_workers.workers,
            FxHashSet::from_iter([WorkerWithDpRank::new(7, 0)])
        );
    }

    #[test]
    fn concurrent_delete_readd_preserves_shared_and_independent_memberships() {
        use std::sync::Barrier;
        let directory = Arc::new(CheckpointDirectory::default());
        let barrier = Arc::new(Barrier::new(8));
        std::thread::scope(|scope| {
            for id in 0..8 {
                let directory = directory.clone();
                let barrier = barrier.clone();
                scope.spawn(move || {
                    let owner = ResidencyOwner::worker(WorkerWithDpRank::new(id, 0));
                    let updates = (0..256)
                        .map(|offset| (id * 256 + offset, 1))
                        .chain([(u64::MAX, 1)])
                        .collect::<Vec<_>>();
                    barrier.wait();
                    for _ in 0..3 {
                        directory.publish(owner, updates.clone());
                        directory
                            .publish(owner, updates.iter().map(|&(hash, _)| (hash, 0)).collect());
                    }
                    directory.publish(owner, updates);
                });
            }
        });
        assert_eq!(directory.entries.len(), 2049);
        for hash in 0..2048 {
            let entry = directory.entries.get(&hash).unwrap();
            let record = entry.value();
            let worker = WorkerWithDpRank::new(hash / 256, 0);
            assert!(record.lower_owners.is_none());
            assert_eq!(
                record.device_workers.workers,
                FxHashSet::from_iter([worker])
            );
        }
        let entry = directory.entries.get(&u64::MAX).unwrap();
        let shared = entry.value();
        assert_eq!(
            shared.device_workers.workers,
            (0..8).map(|id| WorkerWithDpRank::new(id, 0)).collect()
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
        let retained_workers = device_workers(&table, hash);
        table.clear_worker(worker);
        assert!(owners_at(&view, hash, StorageTier::Device).next().is_none());
        assert!(table.checkpoints.is_empty());
        assert!(retained_workers.unwrap().contains(&worker));
        table.apply(&checkpoint(worker, StorageTier::Device, 11));
        assert_eq!(
            owners_at(&view, hash, StorageTier::Device).collect::<Vec<_>>(),
            vec![owner]
        );
    }

    /// A known-worker read keeps the worker summaries it was taken with. A
    /// registration or a removal after that is in the next read; the
    /// counts a summary points at stay current.
    #[test]
    fn a_known_worker_read_keeps_the_summaries_it_was_taken_with() {
        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(7, 0);
        let before = table.known_worker_read();
        table.apply(&checkpoint(worker, StorageTier::Device, 11));
        assert!(!before.is_known_worker(worker));
        assert!(before.device_summary(worker).is_none());

        let registered = table.known_worker_read();
        assert!(registered.is_known_worker(worker));
        assert_eq!(
            registered.device_summary(worker).map(|(count, _)| count),
            Some(1)
        );
        table.apply(&checkpoint(worker, StorageTier::Device, 12));
        assert_eq!(
            registered.device_summary(worker).map(|(count, _)| count),
            Some(2)
        );

        // The read still names the registration, which holds nothing now.
        table.remove_worker_rank(worker);
        assert_eq!(
            registered.device_summary(worker).map(|(count, _)| count),
            Some(0)
        );
        let after = table.known_worker_read();
        assert!(!after.is_known_worker(worker));
        assert!(after.device_summary(worker).is_none());
    }

    /// A worker's registration or unlisting publishes a new snapshot; a
    /// cache owner's registration and a checkpoint event do not.
    #[test]
    fn only_a_worker_s_registration_or_unlisting_replaces_the_snapshot() {
        use dynamo_router_protocol::identity::{
            CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
            RoutingScopeId, StableDpSlotId,
        };

        let table = KvCacheGroupResidency::new();
        let snapshot = || table.registry.load_full();
        let empty = snapshot();

        let cache_owner = ResidencyOwner::cache_owner(CacheOwnerId::new(
            PoolId::new(
                IndexerDomainId::new(
                    CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                    RoutingScopeId::new([2; 16], IdentitySource::Explicit),
                ),
                ClusterId::new(3),
            ),
            StableDpSlotId::new([4; 16], IdentitySource::Explicit),
        ));
        table.declare_layout(cache_owner);
        assert!(Arc::ptr_eq(&empty, &snapshot()));
        assert!(table.read_view().capture_hybrid(cache_owner));

        let first = WorkerWithDpRank::new(7, 0);
        let second = WorkerWithDpRank::new(7, 1);
        table.declare_layout(ResidencyOwner::worker(first));
        let one = snapshot();
        assert!(!Arc::ptr_eq(&empty, &one));
        assert!(empty.workers.is_empty());
        assert_eq!(one.workers.len(), 1);

        // Declared again, and its checkpoint events: the same snapshot.
        table.declare_layout(ResidencyOwner::worker(first));
        table.apply(&checkpoint(first, StorageTier::Device, 11));
        table.clear_worker(first);
        assert!(Arc::ptr_eq(&one, &snapshot()));

        table.declare_layout(ResidencyOwner::worker(second));
        let two = snapshot();
        assert_eq!(two.workers.len(), 2);
        // The summary of a worker is the same one in every snapshot.
        assert!(Arc::ptr_eq(
            &one.workers[&first].shared,
            &two.workers[&first].shared
        ));
        // It is the registration's own, in one allocation: the owner and
        // the two snapshots that list the worker.
        let registration = table.owner(ResidencyOwner::worker(first)).unwrap();
        assert!(Arc::ptr_eq(
            &registration.read().shared,
            &two.workers[&first].shared
        ));
        assert_eq!(Arc::strong_count(&two.workers[&first].shared), 3);

        // A removal of the whole worker unlists both ranks in one snapshot.
        table.remove_worker(7);
        let none = snapshot();
        assert!(none.workers.is_empty());
        assert_eq!(two.workers.len(), 2);
        assert!(Arc::ptr_eq(&none.owners, &empty.owners));
        assert!(table.read_view().capture_hybrid(cache_owner));

        // A removal that unlists nothing publishes nothing.
        table.remove_worker(7);
        table.remove_worker_rank(first);
        assert!(Arc::ptr_eq(&none, &snapshot()));
    }

    /// A call that declares or removes many ranks publishes one snapshot,
    /// so a pass over a fleet copies the summaries once. The snapshot before
    /// the current one is the one the call found.
    #[test]
    fn a_call_that_names_many_ranks_publishes_one_snapshot() {
        let table = KvCacheGroupResidency::new();
        let snapshot = || table.registry.load_full();
        let replaced = || {
            table
                .registry_writer
                .lock()
                .replaced
                .last()
                .cloned()
                .unwrap()
        };
        let ranks: Vec<WorkerWithDpRank> =
            (0..4).map(|rank| WorkerWithDpRank::new(7, rank)).collect();
        let owners: Vec<ResidencyOwner> =
            ranks.iter().copied().map(ResidencyOwner::worker).collect();

        // A rank named twice is registered once.
        let empty = snapshot();
        let mut named = owners[..3].to_vec();
        named.push(owners[0]);
        table.declare_layouts(&named);
        let three = snapshot();
        assert_eq!(three.workers.len(), 3);
        assert!(Arc::ptr_eq(&replaced(), &empty));
        assert_eq!(table.registry_writer.lock().listed, 3);
        let bits: FxHashSet<u64> = three
            .workers
            .values()
            .map(|summary| summary.filter_bit)
            .collect();
        assert_eq!(bits.len(), 3);

        // Only the rank that is not listed is registered, and its summary
        // joins the ones that are there. It is named first, so the listed
        // ranks are found under the registry lock.
        table.declare_layouts(&[owners[3], owners[0], owners[1], owners[2]]);
        let four = snapshot();
        assert_eq!(four.workers.len(), 4);
        assert!(Arc::ptr_eq(&replaced(), &three));
        assert!(Arc::ptr_eq(
            &three.workers[&ranks[0]].shared,
            &four.workers[&ranks[0]].shared
        ));

        // Ranks that are all listed: no snapshot.
        table.declare_layouts(&owners);
        assert!(Arc::ptr_eq(&four, &snapshot()));

        // A removal of three ranks, one of them named twice.
        table.remove_worker_ranks(&[ranks[0], ranks[1], ranks[2], ranks[0]]);
        let one = snapshot();
        assert_eq!(one.workers.len(), 1);
        assert!(one.workers.contains_key(&ranks[3]));
        assert!(Arc::ptr_eq(&replaced(), &four));
        assert!(table.is_active());

        // Ranks that are gone are skipped, and the last one leaves.
        table.remove_worker_ranks(&ranks);
        assert!(snapshot().workers.is_empty());
        assert!(Arc::ptr_eq(&replaced(), &one));
        assert!(!table.is_active());
    }

    /// The snapshot a publish replaces is kept until a later publish finds
    /// no lookup holding it. A lookup is not its last holder, so it is
    /// freed by a registration or an unlisting, not on a request thread.
    #[test]
    fn a_replaced_snapshot_is_freed_by_the_next_publish() {
        let table = KvCacheGroupResidency::new();
        let declare =
            |id| table.declare_layout(ResidencyOwner::worker(WorkerWithDpRank::new(id, 0)));
        declare(1);
        let first = Arc::downgrade(&table.registry.load_full());

        // A lookup takes the snapshot and finishes after it was replaced.
        let view = table.read_view();
        declare(2);
        drop(view);
        assert!(first.upgrade().is_some());

        declare(3);
        assert!(first.upgrade().is_none());

        // A lookup that spans two publishes: its snapshot outlives it, and
        // the next publish frees it.
        let spanned = Arc::downgrade(&table.registry.load_full());
        let view = table.read_view();
        declare(4);
        declare(5);
        drop(view);
        assert!(spanned.upgrade().is_some());
        // The list holds it and the snapshot the last publish replaced.
        assert_eq!(table.registry_writer.lock().replaced.len(), 2);

        declare(6);
        assert!(spanned.upgrade().is_none());
        assert_eq!(table.registry_writer.lock().replaced.len(), 1);
    }

    /// A view taken before a worker's removal keeps the worker through it,
    /// whether it tracked the worker before the removal or after: the
    /// worker stays hybrid for the query and holds no checkpoint. A view
    /// taken after the removal does not know the worker.
    #[test]
    fn a_view_taken_before_a_removal_keeps_the_worker_known() {
        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(7, 0);
        let owner = ResidencyOwner::worker(worker);
        table.apply(&checkpoint(worker, StorageTier::Device, 11));
        let mut view = table.read_view();
        let mut late = table.read_view();
        assert!(view.track_owner(owner));
        table.remove_worker_rank(worker);
        assert!(view.is_hybrid(owner));
        assert!(late.track_owner(owner));
        for view in [&view, &late] {
            assert!(
                owners_at(view, ExternalSequenceBlockHash(11), StorageTier::Device)
                    .next()
                    .is_none()
            );
            assert_eq!(
                view.worker_read(worker).map(|read| read.device_checkpoints),
                Some(0)
            );
        }
        let after = table.read_view();
        assert!(!after.capture_hybrid(owner));
        assert!(after.worker_read(worker).is_none());
    }

    #[test]
    fn tracking_an_owner_does_not_wait_for_the_owner_lock() {
        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(7, 0);
        let owner = ResidencyOwner::worker(worker);
        table.apply(&checkpoint(worker, StorageTier::Device, 11));
        let state = table.owner(owner).unwrap();
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let _held = state.write();
            scope.spawn(|| sender.send(table.read_view().track_owner(owner)).unwrap());
            let is_hybrid = receiver
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("tracking the owner waited for the owner lock");
            assert!(is_hybrid);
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
        assert!(old.read().shared.is_retired.load(Ordering::Relaxed));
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
            table
                .device_records()
                .visit(ExternalSequenceBlockHash(11), u64::MAX, |_| {});
        }
        for writer in writers {
            writer.join().unwrap();
        }
        assert!(!table.is_active());
        assert!(table.checkpoints.is_empty());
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
                table
                    .device_records()
                    .visit(ExternalSequenceBlockHash(hash), u64::MAX, |_| {});
            }
        });
        table.remove_worker_rank(worker);
        assert!(!table.is_active());
        assert!(table.checkpoints.is_empty());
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
            owners_at(
                &view,
                ExternalSequenceBlockHash(333),
                StorageTier::HostPinned,
            )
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

    /// What a worker's normalizer reads from an SGLang scheduler that runs with
    /// `publish_recurrent_checkpoints` (sgl-project/sglang#51647) and
    /// `format=dynamo`: attention pages carry token ids and no group; a cached
    /// recurrent state is one `kind=mamba` `group_idx=1` store at the last page
    /// hash of its node, without token ids, and its eviction is a removal of
    /// that hash. SGLang reports both for each tier that holds the page or state.
    fn sglang_event(event: serde_json::Value) -> dynamo_kv_events::zmq_wire::RawKvEvent {
        use dynamo_kv_events::zmq_wire::decode_event_batch;

        let wire = rmp_serde::to_vec_named(&serde_json::json!([0.0, [event], 0])).unwrap();
        decode_event_batch(&wire).unwrap().events.remove(0)
    }

    fn sglang_attention_store(medium: &str) -> dynamo_kv_events::zmq_wire::RawKvEvent {
        sglang_event(serde_json::json!({
            "type": "BlockStored", "block_hashes": [11, 12, 13, 14],
            "parent_block_hash": null, "token_ids": (0..64).collect::<Vec<u32>>(),
            "block_size": 16, "lora_id": null, "medium": medium,
            "cache_salt": null, "session_id": null, "lora_name": null
        }))
    }

    fn sglang_state_store(medium: &str, block_size: u32) -> dynamo_kv_events::zmq_wire::RawKvEvent {
        sglang_event(serde_json::json!({
            "type": "BlockStored", "block_hashes": [14], "parent_block_hash": 13,
            "token_ids": [], "block_size": block_size, "lora_id": null,
            "medium": medium, "group_idx": 1, "kv_cache_spec_kind": "mamba"
        }))
    }

    fn sglang_state_removal(medium: &str) -> dynamo_kv_events::zmq_wire::RawKvEvent {
        sglang_event(serde_json::json!({
            "type": "BlockRemoved", "block_hashes": [14], "medium": medium,
            "group_idx": 1, "kv_cache_spec_kind": "mamba"
        }))
    }

    #[test]
    fn sglang_state_events_reach_presence_as_one_checkpoint_at_the_last_page() {
        use dynamo_kv_events::zmq_wire::ZmqEventNormalizer;

        let worker = WorkerWithDpRank::new(9, 0);
        let owner = ResidencyOwner::worker(worker);

        // Without the declared group the tagged events are dropped, and the
        // attention pages are all the router sees, as before.
        let mut dense = ZmqEventNormalizer::new(16);
        assert!(
            dense
                .normalize(sglang_attention_store("GPU"), 1, worker)
                .is_some()
        );
        assert!(
            dense
                .preprocess(sglang_state_store("GPU", 16), worker)
                .is_none()
        );

        let mut normalizer = ZmqEventNormalizer::new(16).with_recurrent_groups(Some(vec![1]));
        let presence = KvCacheGroupResidency::new();
        presence.declare_layout(owner);
        let attention = normalizer
            .normalize(sglang_attention_store("GPU"), 1, worker)
            .unwrap()
            .into_router_event()
            .unwrap();
        assert!(attention.targets_primary().unwrap());
        assert!(attention.kv_cache_group.is_none());
        assert!(!presence.apply(&attention), "attention is not presence");

        // One group, so the one state event is already the checkpoint.
        let store = normalizer
            .normalize(sglang_state_store("GPU", 16), 2, worker)
            .unwrap()
            .into_router_event()
            .unwrap();
        assert!(!store.targets_primary().unwrap());
        assert_eq!(store.residency_owner().unwrap(), owner);
        assert_eq!(
            store.kv_cache_group.unwrap().kind,
            KvCacheGroupKind::RecurrentCheckpoint
        );
        let KvCacheEventData::Stored(data) = &store.event.data else {
            panic!("checkpoint store");
        };
        assert_eq!(data.blocks.len(), 1);
        assert_eq!(data.blocks[0].block_hash, ExternalSequenceBlockHash(14));
        assert!(presence.apply(&store));
        let checkpoint_at = |hash: u64, tier: StorageTier| {
            let mut view = presence.read_view();
            view.track_owner(owner);
            owners_at(&view, ExternalSequenceBlockHash(hash), tier).any(|known| known == owner)
        };
        assert!(presence.is_hybrid(worker));
        assert!(checkpoint_at(14, StorageTier::Device), "at the last page");
        assert!(!checkpoint_at(13, StorageTier::Device), "no state earlier");

        // A tombstone withdraws it; the engine's repeat names nothing more.
        let removal = normalizer
            .normalize(sglang_state_removal("GPU"), 3, worker)
            .unwrap()
            .into_router_event()
            .unwrap();
        presence.apply(&removal);
        assert!(presence.is_hybrid(worker));
        assert!(!checkpoint_at(14, StorageTier::Device));
        assert!(
            normalizer
                .normalize(sglang_state_removal("GPU"), 4, worker)
                .is_none(),
            "the checkpoint was already gone"
        );

        // The router block is the engine's page: a state stored at another
        // size is not a checkpoint of this worker's blocks.
        assert!(
            normalizer
                .normalize(sglang_state_store("GPU", 8), 5, worker)
                .is_none()
        );
    }

    /// SGLang reports a state for each tier that holds it, and its attention
    /// pages for the same tiers. The table keeps one set of tiers per hash, so
    /// the GPU and host checkpoints come and go independently, with no
    /// router change for the host tier.
    #[test]
    fn sglang_checkpoints_are_kept_per_storage_tier() {
        use dynamo_kv_events::zmq_wire::ZmqEventNormalizer;

        let worker = WorkerWithDpRank::new(9, 0);
        let owner = ResidencyOwner::worker(worker);
        let mut normalizer = ZmqEventNormalizer::new(16).with_recurrent_groups(Some(vec![1]));
        let presence = KvCacheGroupResidency::new();
        presence.declare_layout(owner);
        let mut next_id = 0;
        let mut apply = |raw| {
            next_id += 1;
            normalizer
                .normalize(raw, next_id, worker)
                .map(|event| event.into_router_event().unwrap())
                .map(|event| presence.apply(&event))
        };
        let held = |tier: StorageTier| {
            let mut view = presence.read_view();
            view.track_owner(owner);
            owners_at(&view, ExternalSequenceBlockHash(14), tier).any(|known| known == owner)
        };

        // Host-tier attention pages are attention events: no presence.
        assert_eq!(apply(sglang_attention_store("CPU_PINNED")), Some(false));
        assert!(!held(StorageTier::HostPinned));

        // A host copy of the state is a host-tier checkpoint, not a GPU one.
        assert_eq!(apply(sglang_state_store("CPU_PINNED", 16)), Some(true));
        assert!(held(StorageTier::HostPinned));
        assert!(!held(StorageTier::Device));

        // Then the GPU copy as well.
        assert_eq!(apply(sglang_state_store("GPU", 16)), Some(true));
        assert!(held(StorageTier::HostPinned) && held(StorageTier::Device));

        // A GPU tombstone leaves the host checkpoint, and the reverse.
        assert_eq!(apply(sglang_state_removal("GPU")), Some(true));
        assert!(held(StorageTier::HostPinned));
        assert!(!held(StorageTier::Device));
        assert_eq!(apply(sglang_state_store("GPU", 16)), Some(true));
        assert_eq!(apply(sglang_state_removal("CPU_PINNED")), Some(true));
        assert!(held(StorageTier::Device));
        assert!(!held(StorageTier::HostPinned));

        // A removal for a tier that never held the state names nothing.
        assert_eq!(apply(sglang_state_removal("CPU_PINNED")), None);
        assert!(presence.is_hybrid(worker));
    }

    /// Routers used to keep one residency per recurrent group and call a
    /// checkpoint complete where every group was resident in one tier. Now the
    /// worker joins the groups and this table only records its events. Drive
    /// both with the same random stream of per-group engine events and require
    /// the same complete checkpoints after every event.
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
                        request_cache_salt: None,
                        block_mm_infos: None,
                        lookahead_tokens: None,
                        group_idx: Some(group),
                        kv_cache_spec_kind: Some(KvCacheSpecKind::Mamba),
                        kv_cache_spec_sliding_window: None,
                        locality: None,
                        ownership: None,
                        session_id: None,
                        extra_key_folds: None,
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

    /// The live predictions of `worker` in `(above, end]` at `now`, sorted.
    fn predictions_at(
        table: &KvCacheGroupResidency,
        worker: WorkerWithDpRank,
        above: usize,
        end: usize,
        now: Instant,
    ) -> Vec<(usize, u64)> {
        let mut points = Vec::new();
        table
            .read_view()
            .live_predictions(worker, above, end, now, &mut points);
        let mut points: Vec<_> = points
            .into_iter()
            .map(|(position, hash)| (position, hash.0))
            .collect();
        points.sort_unstable();
        points
    }

    fn hybrid_worker(table: &KvCacheGroupResidency, worker_id: u64) -> WorkerWithDpRank {
        let worker = WorkerWithDpRank::new(worker_id, 0);
        table.declare_layout(ResidencyOwner::worker(worker));
        worker
    }

    /// A prediction is read from the routing decision until its lifetime
    /// ends, and only inside the range a lookup asks for.
    #[test]
    fn a_prediction_is_read_within_its_lifetime_and_range() {
        let table = KvCacheGroupResidency::new();
        let worker = hybrid_worker(&table, 1);
        let ttl = Duration::from_secs(60);
        let before = Instant::now();
        table.predict_checkpoint(worker, 4, ExternalSequenceBlockHash(40), ttl);
        table.predict_checkpoint(worker, 9, ExternalSequenceBlockHash(90), ttl);
        let after = Instant::now();

        assert_eq!(
            predictions_at(&table, worker, 0, 9, after),
            [(4, 40), (9, 90)]
        );
        // The range excludes `above` and includes `end`.
        assert_eq!(predictions_at(&table, worker, 4, 9, after), [(9, 90)]);
        assert_eq!(predictions_at(&table, worker, 0, 8, after), [(4, 40)]);
        assert!(predictions_at(&table, worker, 9, 20, after).is_empty());

        // Each prediction expires `ttl` after it was made, between `before`
        // and `after`.
        let last_live = before + ttl - Duration::from_nanos(1);
        assert_eq!(predictions_at(&table, worker, 0, 9, last_live).len(), 2);
        assert!(predictions_at(&table, worker, 0, 9, after + ttl).is_empty());

        // Neither a zero lifetime nor position zero predicts anything.
        let other = hybrid_worker(&table, 2);
        table.predict_checkpoint(other, 4, ExternalSequenceBlockHash(40), Duration::ZERO);
        table.predict_checkpoint(other, 0, ExternalSequenceBlockHash(40), ttl);
        assert!(predictions_at(&table, other, 0, 9, Instant::now()).is_empty());
        // A worker that is not hybrid gets none either.
        let dense = WorkerWithDpRank::new(3, 0);
        table.predict_checkpoint(dense, 4, ExternalSequenceBlockHash(40), ttl);
        assert!(predictions_at(&table, dense, 0, 9, Instant::now()).is_empty());
    }

    /// A view that gave up its guard reads the same snapshot as before, which
    /// names the table's own directory, also once the table has published a
    /// newer one.
    #[test]
    fn a_view_reads_the_same_snapshot_after_it_releases_its_guard() {
        let table = KvCacheGroupResidency::new();
        let known = hybrid_worker(&table, 1);
        let taken_with = table.registry.load_full();
        let mut view = table.read_view();
        assert!(matches!(view.registry, RegistryRead::Guard(_)));
        assert!(std::ptr::eq(&*view.registry, &*taken_with));
        view.release_guard();
        assert!(matches!(view.registry, RegistryRead::Counted(_)));
        assert!(std::ptr::eq(&*view.registry, &*taken_with));

        // A worker registered later is in the table's next snapshot only.
        let later = hybrid_worker(&table, 2);
        assert!(!Arc::ptr_eq(&taken_with, &table.registry.load_full()));
        assert!(std::ptr::eq(&*view.registry, &*taken_with));
        assert!(view.capture_hybrid(ResidencyOwner::worker(known)));
        assert!(!view.capture_hybrid(ResidencyOwner::worker(later)));
        assert!(
            table
                .read_view()
                .capture_hybrid(ResidencyOwner::worker(later))
        );
        assert!(Arc::ptr_eq(&view.registry.checkpoints, &table.checkpoints));
    }

    /// A registration that was retired takes no prediction: neither while
    /// its removal still lists it, nor once it is unlisted.
    #[test]
    fn a_retired_registration_takes_no_prediction() {
        let table = KvCacheGroupResidency::new();
        let worker = hybrid_worker(&table, 1);
        let owner = ResidencyOwner::worker(worker);
        let ttl = Duration::from_secs(60);
        let shared = table
            .registry
            .load()
            .workers
            .get(&worker)
            .map(|summary| summary.shared.clone())
            .unwrap();
        let predicted_from = &shared.predicted_from;
        // A live registration takes one, and its summary says from where.
        table.predict_checkpoint(worker, 4, ExternalSequenceBlockHash(40), ttl);
        assert_eq!(predicted_from.load(Ordering::Relaxed), 4);

        // A removal between its two steps: the worker is retired and its
        // registry entry is still there to read.
        let retired = [(owner, table.owner(owner).unwrap())];
        table.retire(&retired);
        assert!(table.checkpoints.predicted.is_empty());
        table.predict_checkpoint(worker, 4, ExternalSequenceBlockHash(40), ttl);
        assert!(table.checkpoints.predicted.is_empty());
        assert_eq!(predicted_from.load(Ordering::Relaxed), 0);

        table.unlist(&retired);
        table.checkpoints.predict(
            &table.registry.load().workers,
            worker,
            4,
            ExternalSequenceBlockHash(40),
            ttl,
        );
        assert!(table.checkpoints.predicted.is_empty());
    }

    /// A publish that cannot change a Device set does not wait for a filter
    /// rebuild: a cache owner's, a worker's lower-tier event, and one with
    /// nothing to update. The gate is held here as a rebuild holds it to
    /// swap the tables.
    #[test]
    fn only_a_worker_s_device_changes_wait_for_a_filter_rebuild() {
        use dynamo_router_protocol::identity::{
            CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
            RoutingScopeId, StableDpSlotId,
        };

        let cache_owner = ResidencyOwner::cache_owner(CacheOwnerId::new(
            PoolId::new(
                IndexerDomainId::new(
                    CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                    RoutingScopeId::new([2; 16], IdentitySource::Explicit),
                ),
                ClusterId::new(3),
            ),
            StableDpSlotId::new([4; 16], IdentitySource::Explicit),
        ));
        let directory = Arc::new(directory_with_filter(64));
        // The worker holds hash 9 on Device before the rebuild.
        let worker = ResidencyOwner::worker(WorkerWithDpRank::new(1, 0));
        let device_checkpoints = Arc::new(AtomicUsize::new(0));
        let _ = directory.publish_device(worker, vec![(9, 0b0001)], &device_checkpoints, 1);
        let rebuild = directory.filter_gate.rebuild.write();
        let (done, finished) = std::sync::mpsc::channel();
        let publisher = directory.clone();
        let counted = device_checkpoints.clone();
        let thread = std::thread::spawn(move || {
            let count = AtomicUsize::new(0);
            // Host tier only: bit one of the mask.
            assert!(!publisher.publish_counted(cache_owner, &[(7, 0b0010)], &count, 0, true));
            // The host tier, for the hash the worker holds on Device.
            assert!(!publisher.publish_counted(worker, &[(9, 0b0011)], &counted, 1, false));
            assert!(!publisher.publish_counted(worker, &[], &count, 1, true));
            done.send(()).unwrap();
        });
        finished
            .recv_timeout(Duration::from_secs(10))
            .expect("a publish that changes no Device set waited for the filter gate");
        drop(rebuild);
        thread.join().unwrap();

        let mut held = Vec::new();
        directory.visit_owners(
            ExternalSequenceBlockHash(7),
            StorageTier::HostPinned,
            |owners| held.extend(owners.iter().copied()),
        );
        assert_eq!(held, [cache_owner]);
        // The worker's host checkpoint is recorded, and its Device count is
        // what it was.
        let mut held = Vec::new();
        directory.visit_owners(
            ExternalSequenceBlockHash(9),
            StorageTier::HostPinned,
            |owners| held.extend(owners.iter().copied()),
        );
        assert_eq!(held, [worker]);
        assert_eq!(device_checkpoints.load(Ordering::Relaxed), 1);
    }

    /// One read gives a lookup what it needs about a candidate, from the
    /// snapshot its view was taken with.
    #[test]
    fn a_worker_read_carries_the_summary_of_the_view_s_snapshot() {
        let table = KvCacheGroupResidency::new();
        let worker = hybrid_worker(&table, 1);
        assert!(table.apply(&checkpoint(worker, StorageTier::Device, 10)));
        table.predict_checkpoint(
            worker,
            9,
            ExternalSequenceBlockHash(90),
            Duration::from_secs(60),
        );
        let view = table.read_view();
        let read = view.worker_read(worker).unwrap();
        assert_eq!(read.device_checkpoints, 1);
        assert_eq!(read.predicted_from, 9);
        assert!(view.worker_read(WorkerWithDpRank::new(2, 0)).is_none());

        // A worker that registers later is not in the view's snapshot,
        // whether the view tracked it or not. A view taken afterwards reads
        // it.
        let later = WorkerWithDpRank::new(3, 0);
        let mut early = table.read_view();
        assert!(!early.track_owner(ResidencyOwner::worker(later)));
        table.declare_layout(ResidencyOwner::worker(later));
        assert!(early.worker_read(later).is_none());
        assert!(view.worker_read(later).is_none());
        assert!(table.read_view().worker_read(later).is_some());

        // A retired worker stays listed until it is unlisted. Its
        // checkpoints are cleared, so every view reads it as hybrid with
        // nothing held: it gets no credit rather than dense KV credit.
        let retired = table.retire_registered(|known| known == worker);
        for view in [&view, &table.read_view()] {
            assert_eq!(view.worker_read(worker).unwrap().device_checkpoints, 0);
        }

        // Unlisted, only a view taken before still lists it.
        table.unlist(&retired);
        assert_eq!(view.worker_read(worker).unwrap().device_checkpoints, 0);
        assert!(table.read_view().worker_read(worker).is_none());
    }

    /// A lookup that ends below a worker's shallowest prediction is told so
    /// without a read of the prediction map.
    #[test]
    fn a_lookup_below_the_shallowest_prediction_skips_the_worker() {
        let table = KvCacheGroupResidency::new();
        let worker = hybrid_worker(&table, 1);
        let ttl = Duration::from_secs(60);
        assert!(!table.read_view().predicts());
        assert!(!table.read_view().may_predict_within(worker, usize::MAX));

        table.predict_checkpoint(worker, 9, ExternalSequenceBlockHash(90), ttl);
        assert!(table.read_view().predicts());
        assert!(!table.read_view().may_predict_within(worker, 8));
        assert!(table.read_view().may_predict_within(worker, 9));

        // A shallower prediction lowers the bound.
        table.predict_checkpoint(worker, 4, ExternalSequenceBlockHash(40), ttl);
        assert!(!table.read_view().may_predict_within(worker, 3));
        assert!(table.read_view().may_predict_within(worker, 4));

        // A worker the view does not know has none.
        let unknown = WorkerWithDpRank::new(2, 0);
        assert!(!table.read_view().may_predict_within(unknown, usize::MAX));
    }

    /// A worker keeps its newest predictions up to the bound, one per point,
    /// and loses them with its checkpoints.
    #[test]
    fn predictions_are_bounded_deduplicated_and_dropped_with_the_worker() {
        let table = KvCacheGroupResidency::new();
        let worker = hybrid_worker(&table, 1);
        let ttl = Duration::from_secs(60);
        let hash = |position: usize| ExternalSequenceBlockHash(position as u64 * 10);

        // The same point again refreshes it.
        table.predict_checkpoint(worker, 1, hash(1), ttl);
        table.predict_checkpoint(worker, 1, hash(1), ttl);
        let now = Instant::now();
        assert_eq!(
            predictions_at(&table, worker, 0, usize::MAX, now),
            [(1, 10)]
        );

        // One more than the bound drops the oldest, which is position 1.
        for position in 2..=PREDICTED_PER_WORKER + 1 {
            table.predict_checkpoint(worker, position, hash(position), ttl);
        }
        let now = Instant::now();
        let kept = predictions_at(&table, worker, 0, usize::MAX, now);
        assert_eq!(kept.len(), PREDICTED_PER_WORKER);
        assert_eq!(kept.first(), Some(&(2, 20)));
        assert_eq!(
            kept.last(),
            Some(&(
                PREDICTED_PER_WORKER + 1,
                (PREDICTED_PER_WORKER as u64 + 1) * 10
            ))
        );
        // The bound follows the dropped point.
        assert!(!table.read_view().may_predict_within(worker, 1));
        assert!(table.read_view().may_predict_within(worker, 2));

        // A cache clear drops the predictions and resets the bound.
        table.clear_worker(worker);
        assert!(predictions_at(&table, worker, 0, usize::MAX, Instant::now()).is_empty());
        assert!(!table.read_view().may_predict_within(worker, usize::MAX));
        table.predict_checkpoint(worker, 5, hash(5), ttl);
        assert_eq!(
            predictions_at(&table, worker, 0, usize::MAX, Instant::now()),
            [(5, 50)]
        );

        // So does retiring the worker.
        table.remove_worker_rank(worker);
        assert!(predictions_at(&table, worker, 0, usize::MAX, Instant::now()).is_empty());
    }
}
