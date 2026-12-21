// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact lower-tier KV continuation index.
//!
//! This structure stores worker ownership over shared continuation edges in the
//! event hash space: `(parent_sequence_hash, local_hash) -> child_sequence_hash`.
//!
//! Unlike the primary KV indexers, this index does not attempt prefix-overlap
//! scoring. Queries continue from a caller-provided per-worker continuation
//! point and count how many consecutive lower-tier blocks are present.
//!
//! The index treats lower-tier state as a set of unique continuation edges. If a
//! duplicate or conflicting store arrives, the existing mapping wins and the new
//! event is ignored.

use crate::prelude::ResidencyOwnerKeyExt;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use arc_swap::ArcSwap;

#[cfg(not(feature = "rattle-lower-tier"))]
use dashmap::DashMap;
#[cfg(not(feature = "rattle-lower-tier"))]
use rustc_hash::FxBuildHasher;
use rustc_hash::{FxHashMap, FxHashSet};

#[cfg(feature = "bench")]
use super::WorkerObservationState;
#[cfg(not(feature = "rattle-lower-tier"))]
use super::concurrent_radix_tree_compressed::mix_worker;
use super::{
    EventKind, KvIndexerMetrics, KvRouterError, MatchObserver, SyncIndexer,
    WireLowerTierMatchDetails, WorkerLookupStats, WorkerTask,
};
use crate::kv_hints::{KvTransferCandidateSource, KvTransferCandidates, KvTransferSourceInterval};
use crate::prelude::{
    ExternalSequenceBlockHash, KvCacheEvent, KvCacheEventData, KvCacheEventError, KvCacheStoreData,
    KvCacheStoredBlockData, LocalBlockHash, OverlapScores, ResetScope, ResidencyDomain,
    ResidencyOwner, ResidencyOwnerKey, ResidencyProjection, ResidencyRoutingSnapshot, RouterEvent,
    WorkerId, WorkerWithDpRank,
};

#[cfg(feature = "rattle-lower-tier")]
#[path = "lower_tier_rattle.rs"]
mod rattle;

/// What a walk reads of one edge.
#[cfg(not(feature = "rattle-lower-tier"))]
type EdgeView<'a> = EdgeOwnersEntry;
#[cfg(feature = "rattle-lower-tier")]
type EdgeView<'a> = rattle::RattleEdge<'a>;

#[cfg(not(feature = "rattle-lower-tier"))]
type Edges = DashMap<TransitionKey, EdgeOwnersEntry, FxBuildHasher>;
#[cfg(feature = "rattle-lower-tier")]
type Edges = rattle::RattleEdges;

#[cfg(not(feature = "rattle-lower-tier"))]
type OwnerBlocks = OwnerBlockIndex;
#[cfg(feature = "rattle-lower-tier")]
type OwnerBlocks = rattle::RattleOwned;

/// Rust edges hold workers and cache owners directly, so a walk carries no owner ids.
#[cfg(not(feature = "rattle-lower-tier"))]
struct ActiveIds<K = WorkerWithDpRank>(std::marker::PhantomData<K>);

#[cfg(not(feature = "rattle-lower-tier"))]
impl<K> Default for ActiveIds<K> {
    fn default() -> Self {
        Self(std::marker::PhantomData)
    }
}

#[cfg(feature = "rattle-lower-tier")]
type ActiveIds<K = WorkerWithDpRank> = rattle::ActiveIds<K>;

/// What a fetch source's edge membership checks need besides the source.
#[cfg(not(feature = "rattle-lower-tier"))]
type SourceId = ();

#[cfg(feature = "rattle-lower-tier")]
type SourceId = rattle::SourceId;

/// Each fetch source's start position and its [`SourceId`].
type ActiveSources = FxHashMap<KvTransferCandidateSource, (usize, SourceId)>;

type WorkerSet = FxHashSet<WorkerWithDpRank>;
type HintSourceSet = FxHashSet<ResidencyOwnerKey>;

#[derive(Default)]
struct RoutingFrontier {
    workers: WorkerSet,
    hint_sources: HintSourceSet,
    fetch_sources: FetchSources,
}

type FrontierBuckets = FxHashMap<Option<ExternalSequenceBlockHash>, RoutingFrontier>;
type FinalStates = FxHashMap<WorkerWithDpRank, (usize, Option<ExternalSequenceBlockHash>)>;
#[derive(Debug, Clone, Default)]
pub struct KvTransferExtensions {
    pub block_hashes: Vec<(usize, ExternalSequenceBlockHash)>,
    pub owner_prefix_blocks: FxHashMap<KvTransferCandidateSource, usize>,
    pub source_intervals: Vec<KvTransferSourceInterval>,
}

impl KvTransferExtensions {
    /// Record the matched child hash at `pos` in the root-aligned chain.
    /// Returns false when another group already recorded a different hash
    /// there; the caller must not credit its owners past `pos`.
    fn record_block(&mut self, pos: usize, child_hash: ExternalSequenceBlockHash) -> bool {
        if self
            .block_hashes
            .last()
            .is_none_or(|(last_pos, _)| *last_pos < pos)
        {
            self.block_hashes.push((pos, child_hash));
            return true;
        }
        match self
            .block_hashes
            .binary_search_by_key(&pos, |(existing_pos, _)| *existing_pos)
        {
            Ok(idx) => self.block_hashes[idx].1 == child_hash,
            Err(idx) => {
                self.block_hashes.insert(idx, (pos, child_hash));
                true
            }
        }
    }

    /// Credit `source` with a root-aligned prefix of `blocks`. Owners are
    /// credited once, when they leave the walk, instead of at every matched
    /// block; an earlier entry is a cap from a chain conflict and never rises.
    fn record_prefix(&mut self, source: KvTransferCandidateSource, blocks: usize) {
        self.owner_prefix_blocks
            .entry(source)
            .and_modify(|existing| *existing = (*existing).min(blocks))
            .or_insert(blocks);
    }

    fn record_hint_source_prefixes(
        &mut self,
        sources: impl IntoIterator<Item = ResidencyOwnerKey>,
        blocks: usize,
    ) {
        for source in sources {
            self.record_prefix(KvTransferCandidateSource::CacheOwner(source), blocks);
        }
    }
}
/// Sources seeded only where an original local walk stops. A surviving source
/// keeps its earliest start; a dropped source can rejoin only at another local
/// frontier. Fetch progress never seeds another source or resumes a local walk.
#[derive(Default)]
struct FetchSources {
    active: ActiveSources,
    previous_owners: Option<OwnerSetFingerprint>,
}

impl FetchSources {
    #[allow(clippy::too_many_arguments)]
    fn advance(
        &mut self,
        edge: &EdgeView<'_>,
        pos: usize,
        local_frontier: bool,
        covered_by_root: impl Fn(KvTransferCandidateSource) -> bool,
        extensions: &mut KvTransferExtensions,
        observer: &mut Option<&mut dyn MatchObserver>,
        view: OwnerView<'_>,
        snapshot: &ResidencyRoutingSnapshot,
    ) {
        if self.active.is_empty() && !local_frontier {
            return;
        }
        let owner_set = edge.owner_set();
        if self.previous_owners != Some(owner_set) {
            edge.retain_sources(&mut self.active, view, |source, start| {
                extensions.source_intervals.push(KvTransferSourceInterval {
                    source,
                    start,
                    end: pos,
                });
            });
            self.previous_owners = Some(owner_set);
        }
        if local_frontier && pos > 0 {
            edge.visit_transfer_sources(snapshot, view, |source, id| {
                // The original root walk already credits these sources and
                // carries the hash chain as far as they can serve.
                if !covered_by_root(source) {
                    self.active.entry(source).or_insert_with(|| {
                        if let Some(observer) = observer.as_mut() {
                            match source {
                                KvTransferCandidateSource::Worker(worker) => {
                                    observer.observe_worker(worker)
                                }
                                KvTransferCandidateSource::CacheOwner(key) => {
                                    observer.observe_cache_owner(key)
                                }
                            }
                        }
                        (pos, id)
                    });
                }
            });
        }
    }

    fn finish(&mut self, end: usize, extensions: &mut KvTransferExtensions) {
        extensions.source_intervals.extend(
            self.active
                .drain()
                .map(|(source, (start, _))| KvTransferSourceInterval { source, start, end }),
        );
    }

    fn merge(&mut self, other: Self) {
        if self.active.is_empty() {
            *self = other;
            return;
        }
        if other.active.is_empty() {
            return;
        }
        for (source, start) in other.active {
            self.active
                .entry(source)
                .and_modify(|existing| existing.0 = existing.0.min(start.0))
                .or_insert(start);
        }
        self.previous_owners = None;
    }
}

#[cfg(not(feature = "rattle-lower-tier"))]
type OwnerBlockIndex = FxHashMap<ExternalSequenceBlockHash, TransitionKey>;

/// Exact owner identity. Edges store its [`OwnerId`]; full owners are kept once
/// in the reverse index for reset filtering and recovery dumps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum IndexedResidencyOwner {
    Worker(WorkerWithDpRank),
    Exact(ResidencyOwnerKey),
}

impl IndexedResidencyOwner {
    fn from_exact(owner: ResidencyOwner) -> Self {
        match owner {
            ResidencyOwner::Worker(worker) => Self::Worker(worker),
            ResidencyOwner::CacheOwner(_) => Self::Exact(owner.compact_key()),
        }
    }

    #[inline]
    fn project(self, projection: &ResidencyProjection) -> Option<WorkerWithDpRank> {
        match self {
            Self::Worker(worker) => Some(worker),
            Self::Exact(key) => projection.project_key(key),
        }
    }

    /// Identity XORed into a multi-owner edge's fingerprint, as in the CRTC's
    /// `WorkerSet`. Exact owners are already BLAKE3 digests.
    #[cfg(not(feature = "rattle-lower-tier"))]
    #[inline]
    fn fingerprint(self) -> u64 {
        match self {
            Self::Worker(worker) => mix_worker(worker),
            Self::Exact(key) => u128::from_le_bytes(key.digest()) as u64,
        }
    }
}

/// Index of an owner in [`OwnerTable`]. Edges store it instead of the 24-byte
/// [`IndexedResidencyOwner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct OwnerId(u32);

/// Append-only owner interning table. Lookups in both directions read one
/// `ArcSwap` snapshot and take no lock. Only a never-seen owner takes `append`
/// and copies the snapshot, so the table costs about 70 bytes per owner
/// identity ever seen. Ids are never reused: a reader holding an older snapshot
/// can miss a new owner but never misname one.
#[derive(Default)]
struct OwnerTable {
    snapshot: ArcSwap<OwnerSnapshot>,
    append: Mutex<()>,
}

#[derive(Clone, Default)]
struct OwnerSnapshot {
    owners: Vec<IndexedResidencyOwner>,
    ids: FxHashMap<IndexedResidencyOwner, OwnerId>,
    /// Blocks each owner holds in this tier, index-aligned with `owners`. Only the
    /// indexer thread that holds the owner's [`OwnerBlockState`] writes a count, so
    /// snapshot clones share the counters and readers never lock.
    block_counts: Vec<Arc<AtomicU64>>,
}

impl OwnerTable {
    fn intern(&self, owner: IndexedResidencyOwner) -> OwnerId {
        if let Some(&id) = self.snapshot.load().ids.get(&owner) {
            return id;
        }
        let _append = self.append.lock().expect("owner table lock poisoned");
        let current = self.snapshot.load();
        if let Some(&id) = current.ids.get(&owner) {
            return id;
        }
        let mut next = OwnerSnapshot::clone(&current);
        let id = OwnerId(u32::try_from(next.owners.len()).expect("fewer than 2^32 owners"));
        next.owners.push(owner);
        next.ids.insert(owner, id);
        next.block_counts.push(Arc::new(AtomicU64::new(0)));
        self.snapshot.store(Arc::new(next));
        id
    }

    /// Writer-side block counter for an interned owner.
    fn block_count(&self, id: OwnerId) -> Arc<AtomicU64> {
        self.snapshot.load().block_counts[id.0 as usize].clone()
    }

    /// Writer-side lookups; every id and owner passed here was interned.
    #[cfg(not(feature = "rattle-lower-tier"))]
    fn owner(&self, id: OwnerId) -> IndexedResidencyOwner {
        self.snapshot.load().owners[id.0 as usize]
    }

    #[cfg(not(feature = "rattle-lower-tier"))]
    fn id(&self, owner: IndexedResidencyOwner) -> OwnerId {
        self.snapshot.load().ids[&owner]
    }
}

#[derive(Clone, Copy)]
struct OwnerView<'a> {
    owners: &'a [IndexedResidencyOwner],
    ids: &'a FxHashMap<IndexedResidencyOwner, OwnerId>,
    projection: &'a ResidencyProjection,
}

impl<'a> OwnerView<'a> {
    fn new(snapshot: &'a OwnerSnapshot, projection: &'a ResidencyProjection) -> Self {
        Self {
            owners: &snapshot.owners,
            ids: &snapshot.ids,
            projection,
        }
    }

    /// `None` for an owner interned after the query began.
    #[inline]
    fn exact_id(&self, key: ResidencyOwnerKey) -> Option<OwnerId> {
        self.ids.get(&IndexedResidencyOwner::Exact(key)).copied()
    }

    #[cfg(feature = "rattle-lower-tier")]
    #[inline]
    fn worker_id(&self, worker: WorkerWithDpRank) -> Option<OwnerId> {
        self.ids
            .get(&IndexedResidencyOwner::Worker(worker))
            .copied()
    }

    /// `None` for an id newer than the snapshot: that owner was interned after
    /// the query began.
    #[inline]
    fn owner(&self, id: OwnerId) -> Option<IndexedResidencyOwner> {
        self.owners.get(id.0 as usize).copied()
    }

    #[inline]
    fn project(&self, id: OwnerId) -> Option<WorkerWithDpRank> {
        self.owner(id)?.project(self.projection)
    }

    #[inline]
    fn exact(&self, id: OwnerId) -> Option<ResidencyOwnerKey> {
        match self.owner(id)? {
            IndexedResidencyOwner::Exact(key) => Some(key),
            IndexedResidencyOwner::Worker(_) => None,
        }
    }
}

struct OwnerBlockState {
    owner: ResidencyOwner,
    id: OwnerId,
    /// This owner's counter in [`OwnerTable`], kept equal to `blocks.len()`.
    block_count: Arc<AtomicU64>,
    blocks: OwnerBlocks,
}

impl OwnerBlockState {
    fn publish_block_count(&self) {
        self.block_count
            .store(self.blocks.len() as u64, Ordering::Relaxed);
    }
}

/// Reads how many blocks this tier indexes for each worker's attached cache owner.
///
/// Pins the owner-to-worker projection and the set of interned owners when taken;
/// the counts themselves are read live, so two reads can differ.
#[derive(Clone)]
pub struct CacheOwnerBlockCounts {
    owners: Arc<OwnerSnapshot>,
    routing: Arc<ResidencyRoutingSnapshot>,
}

impl CacheOwnerBlockCounts {
    /// Blocks indexed for the cache owner projected to `worker`, or None when no cache
    /// owner is projected to it. An owner with no events yet reads 0.
    pub fn get(&self, worker: WorkerWithDpRank) -> Option<u64> {
        let owner = self.routing.projection().cache_owner_of(worker)?;
        Some(
            self.owners
                .ids
                .get(&IndexedResidencyOwner::Exact(owner))
                .map_or(0, |id| {
                    self.owners.block_counts[id.0 as usize].load(Ordering::Relaxed)
                }),
        )
    }
}

type WorkerBlockIndex = FxHashMap<IndexedResidencyOwner, OwnerBlockState>;

/// Parent stand-in for root edges, so keys carry no `Option` (16 bytes, not
/// 24). A real block hashing to this value would alias its children onto root
/// edges; at 2^-64 per block that is not worth a check.
const ROOT_PARENT: ExternalSequenceBlockHash = ExternalSequenceBlockHash(u64::MAX);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TransitionKey {
    parent_hash: ExternalSequenceBlockHash,
    local_hash: LocalBlockHash,
}

impl TransitionKey {
    #[inline]
    fn new(parent_hash: Option<ExternalSequenceBlockHash>, local_hash: LocalBlockHash) -> Self {
        Self {
            parent_hash: parent_hash.unwrap_or(ROOT_PARENT),
            local_hash,
        }
    }

    fn parent(self) -> Option<ExternalSequenceBlockHash> {
        (self.parent_hash != ROOT_PARENT).then_some(self.parent_hash)
    }
}

#[cfg(not(feature = "rattle-lower-tier"))]
/// Owners of one edge. Only `Single` is inline, so the value stays 16 bytes.
#[derive(Debug, Clone)]
enum EdgeOwnersEntry {
    Single {
        child_hash: ExternalSequenceBlockHash,
        owner: OwnerId,
    },
    Pair(Box<PairOwners>),
    Multi(Box<MultiOwners>),
}

#[cfg(not(feature = "rattle-lower-tier"))]
#[derive(Debug, Clone)]
struct PairOwners {
    child_hash: ExternalSequenceBlockHash,
    owners: [OwnerId; 2],
}

#[cfg(not(feature = "rattle-lower-tier"))]
#[derive(Debug, Clone)]
struct MultiOwners {
    child_hash: ExternalSequenceBlockHash,
    workers: WorkerSet,
    exact_owners: FxHashSet<ResidencyOwnerKey>,
    /// XOR of every owner's fingerprint; see [`EdgeOwnersEntry::owner_set`].
    owners_fp: u64,
}

#[cfg(not(feature = "rattle-lower-tier"))]
impl MultiOwners {
    fn add(&mut self, owner: IndexedResidencyOwner) {
        let inserted = match owner {
            IndexedResidencyOwner::Worker(worker) => self.workers.insert(worker),
            IndexedResidencyOwner::Exact(key) => self.exact_owners.insert(key),
        };
        if inserted {
            self.owners_fp ^= owner.fingerprint();
        }
    }

    fn remove(&mut self, owner: IndexedResidencyOwner) -> bool {
        let removed = match owner {
            IndexedResidencyOwner::Worker(worker) => self.workers.remove(&worker),
            IndexedResidencyOwner::Exact(key) => self.exact_owners.remove(&key),
        };
        if removed {
            self.owners_fp ^= owner.fingerprint();
        }
        removed
    }

    fn len(&self) -> usize {
        self.workers.len() + self.exact_owners.len()
    }

    fn owners(&self) -> impl Iterator<Item = IndexedResidencyOwner> + '_ {
        self.workers
            .iter()
            .copied()
            .map(IndexedResidencyOwner::Worker)
            .chain(
                self.exact_owners
                    .iter()
                    .copied()
                    .map(IndexedResidencyOwner::Exact),
            )
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OwnerSetFingerprint {
    Single(OwnerId),
    Pair([OwnerId; 2]),
    Multi(usize, usize, u64),
}

#[cfg(not(feature = "rattle-lower-tier"))]
impl EdgeOwnersEntry {
    #[inline]
    fn single_owner(&self) -> Option<OwnerId> {
        match self {
            Self::Single { owner, .. } => Some(*owner),
            Self::Pair(_) | Self::Multi(_) => None,
        }
    }

    /// Whether `worker` itself, not a cache owner projected to it, holds the edge.
    #[inline]
    fn contains_worker_owner(&self, worker: WorkerWithDpRank, view: OwnerView<'_>) -> bool {
        match self {
            Self::Single { owner, .. } => {
                view.owner(*owner) == Some(IndexedResidencyOwner::Worker(worker))
            }
            Self::Pair(pair) => pair
                .owners
                .iter()
                .any(|&owner| view.owner(owner) == Some(IndexedResidencyOwner::Worker(worker))),
            Self::Multi(multi) => multi.workers.contains(&worker),
        }
    }

    #[inline]
    fn child_hash(&self) -> ExternalSequenceBlockHash {
        match self {
            Self::Single { child_hash, .. } => *child_hash,
            Self::Pair(pair) => pair.child_hash,
            Self::Multi(multi) => multi.child_hash,
        }
    }

    /// Equal values mean equal owner sets, up to a 2^-64 XOR coincidence
    /// for multi-owner edges. Pair order is irrelevant to membership.
    #[inline]
    fn owner_set(&self) -> OwnerSetFingerprint {
        match self {
            Self::Single { owner, .. } => OwnerSetFingerprint::Single(*owner),
            Self::Pair(pair) => {
                let [a, b] = pair.owners;
                OwnerSetFingerprint::Pair(if a.0 < b.0 { [a, b] } else { [b, a] })
            }
            Self::Multi(multi) => OwnerSetFingerprint::Multi(
                multi.workers.len(),
                multi.exact_owners.len(),
                multi.owners_fp,
            ),
        }
    }

    fn insert(
        &mut self,
        child_hash: ExternalSequenceBlockHash,
        id: OwnerId,
        owner: IndexedResidencyOwner,
        table: &OwnerTable,
    ) -> bool {
        if self.child_hash() != child_hash {
            return false;
        }
        match self {
            Self::Single {
                owner: existing, ..
            } => {
                if *existing != id {
                    let owners = [*existing, id];
                    *self = Self::Pair(Box::new(PairOwners { child_hash, owners }));
                }
            }
            Self::Pair(pair) => {
                if !pair.owners.contains(&id) {
                    let mut multi = MultiOwners {
                        child_hash,
                        workers: WorkerSet::default(),
                        exact_owners: FxHashSet::default(),
                        owners_fp: 0,
                    };
                    for existing in pair.owners {
                        multi.add(table.owner(existing));
                    }
                    multi.add(owner);
                    *self = Self::Multi(Box::new(multi));
                }
            }
            Self::Multi(multi) => multi.add(owner),
        }
        true
    }

    /// Returns true when the edge has no owners left.
    fn remove(&mut self, id: OwnerId, owner: IndexedResidencyOwner, table: &OwnerTable) -> bool {
        match self {
            Self::Single {
                owner: existing, ..
            } => *existing == id,
            Self::Pair(pair) => {
                let Some(removed) = pair.owners.iter().position(|candidate| *candidate == id)
                else {
                    return false;
                };
                let child_hash = pair.child_hash;
                let owner = pair.owners[1 - removed];
                *self = Self::Single { child_hash, owner };
                false
            }
            Self::Multi(multi) => {
                if !multi.remove(owner) {
                    return false;
                }
                let remaining = multi.len();
                if remaining == 0 {
                    return true;
                }
                if remaining <= 2 {
                    let child_hash = multi.child_hash;
                    let mut owners = [OwnerId(0); 2];
                    for (slot, owner) in owners.iter_mut().zip(multi.owners()) {
                        *slot = table.id(owner);
                    }
                    *self = if remaining == 1 {
                        Self::Single {
                            child_hash,
                            owner: owners[0],
                        }
                    } else {
                        Self::Pair(Box::new(PairOwners { child_hash, owners }))
                    };
                }
                false
            }
        }
    }

    /// `_id` is `worker`'s id in the query's owner snapshot, which only the Rattle edges use.
    #[inline]
    fn contains_worker(
        &self,
        worker: &WorkerWithDpRank,
        _id: Option<OwnerId>,
        view: OwnerView<'_>,
    ) -> bool {
        match self {
            Self::Single { owner, .. } => view.project(*owner).as_ref() == Some(worker),
            Self::Pair(pair) => pair
                .owners
                .iter()
                .any(|owner| view.project(*owner).as_ref() == Some(worker)),
            Self::Multi(multi) => {
                multi.workers.contains(worker)
                    || multi
                        .exact_owners
                        .iter()
                        .any(|owner| view.projection.project_key(*owner).as_ref() == Some(worker))
            }
        }
    }

    /// `id` is `owner`'s id in the query's owner snapshot, if it has one.
    #[inline]
    fn contains_exact_owner(&self, owner: ResidencyOwnerKey, id: Option<OwnerId>) -> bool {
        match self {
            Self::Single {
                owner: existing, ..
            } => Some(*existing) == id,
            Self::Pair(pair) => id.is_some_and(|id| pair.owners.contains(&id)),
            Self::Multi(multi) => multi.exact_owners.contains(&owner),
        }
    }

    fn collect_workers(&self, view: OwnerView<'_>) -> Vec<WorkerWithDpRank> {
        match self {
            Self::Single { owner, .. } => view.project(*owner).into_iter().collect(),
            Self::Pair(pair) => {
                let first = view.project(pair.owners[0]);
                let second = view.project(pair.owners[1]);
                match (first, second) {
                    (Some(first), Some(second)) if first != second => vec![first, second],
                    (Some(worker), _) | (_, Some(worker)) => vec![worker],
                    (None, None) => Vec::new(),
                }
            }
            Self::Multi(multi) => {
                let mut projected = multi.workers.clone();
                projected.extend(
                    multi
                        .exact_owners
                        .iter()
                        .filter_map(|owner| view.projection.project_key(*owner)),
                );
                projected.into_iter().collect()
            }
        }
    }

    fn collect_matching_workers(
        &self,
        view: OwnerView<'_>,
        active: &WorkerSet,
        matched: &mut WorkerSet,
        _ids: &mut ActiveIds,
    ) {
        match self {
            Self::Single { owner, .. } => {
                matched.extend(
                    view.project(*owner)
                        .filter(|worker| active.contains(worker)),
                );
            }
            Self::Pair(pair) => {
                matched.extend(
                    pair.owners
                        .iter()
                        .filter_map(|owner| view.project(*owner))
                        .filter(|worker| active.contains(worker)),
                );
            }
            Self::Multi(multi) => {
                let MultiOwners {
                    workers,
                    exact_owners,
                    ..
                } = &**multi;
                if workers.len() <= active.len() {
                    matched.extend(
                        workers
                            .iter()
                            .copied()
                            .filter(|worker| active.contains(worker)),
                    );
                } else {
                    matched.extend(
                        active
                            .iter()
                            .copied()
                            .filter(|worker| workers.contains(worker)),
                    );
                }
                if view.projection.is_empty() {
                    return;
                }
                matched.extend(
                    exact_owners
                        .iter()
                        .filter_map(|owner| view.projection.project_key(*owner))
                        .filter(|worker| active.contains(worker)),
                );
            }
        }
    }

    fn collect_router_hint_sources(
        &self,
        snapshot: &ResidencyRoutingSnapshot,
        view: OwnerView<'_>,
        sources: &mut HintSourceSet,
    ) {
        let mut insert = |owner: ResidencyOwnerKey| {
            if snapshot.has_router_hint_source(owner) {
                sources.insert(owner);
            }
        };
        match self {
            Self::Single { owner, .. } => {
                if let Some(owner) = view.exact(*owner) {
                    insert(owner);
                }
            }
            Self::Pair(pair) => {
                for owner in pair.owners {
                    if let Some(owner) = view.exact(owner) {
                        insert(owner);
                    }
                }
            }
            Self::Multi(multi) => {
                for owner in &multi.exact_owners {
                    insert(*owner);
                }
            }
        }
    }

    fn visit_transfer_sources(
        &self,
        snapshot: &ResidencyRoutingSnapshot,
        view: OwnerView<'_>,
        mut visit: impl FnMut(KvTransferCandidateSource, SourceId),
    ) {
        let mut insert = |owner| match owner {
            IndexedResidencyOwner::Worker(worker) => {
                visit(KvTransferCandidateSource::Worker(worker), ());
            }
            IndexedResidencyOwner::Exact(owner) if snapshot.has_router_hint_source(owner) => {
                visit(KvTransferCandidateSource::CacheOwner(owner), ());
            }
            IndexedResidencyOwner::Exact(_) => {}
        };
        match self {
            Self::Single { owner, .. } => {
                if let Some(owner) = view.owner(*owner) {
                    insert(owner);
                }
            }
            Self::Pair(pair) => {
                for owner in pair.owners.iter().filter_map(|&owner| view.owner(owner)) {
                    insert(owner);
                }
            }
            Self::Multi(multi) => {
                for owner in multi.owners() {
                    insert(owner);
                }
            }
        }
    }

    /// Drops the sources not on this edge, passing each with its start to `dropped`.
    fn retain_sources(
        &self,
        active: &mut ActiveSources,
        view: OwnerView<'_>,
        mut dropped: impl FnMut(KvTransferCandidateSource, usize),
    ) {
        active.retain(|&source, &mut (start, ())| {
            let present = match source {
                KvTransferCandidateSource::Worker(worker) => {
                    self.contains_worker_owner(worker, view)
                }
                KvTransferCandidateSource::CacheOwner(owner) => {
                    self.contains_exact_owner(owner, view.exact_id(owner))
                }
            };
            if !present {
                dropped(source, start);
            }
            present
        });
    }

    fn collect_matching_router_hint_sources(
        &self,
        view: OwnerView<'_>,
        active: &HintSourceSet,
        matched: &mut HintSourceSet,
        _ids: &mut ActiveIds<ResidencyOwnerKey>,
    ) {
        let mut retain = |owner: ResidencyOwnerKey| {
            if active.contains(&owner) {
                matched.insert(owner);
            }
        };
        match self {
            Self::Single { owner, .. } => {
                if let Some(owner) = view.exact(*owner) {
                    retain(owner);
                }
            }
            Self::Pair(pair) => {
                for owner in pair.owners {
                    if let Some(owner) = view.exact(owner) {
                        retain(owner);
                    }
                }
            }
            Self::Multi(multi) => {
                let exact_owners = &multi.exact_owners;
                if exact_owners.len() <= active.len() {
                    matched.extend(
                        exact_owners
                            .iter()
                            .copied()
                            .filter(|owner| active.contains(owner)),
                    );
                } else {
                    matched.extend(
                        active
                            .iter()
                            .copied()
                            .filter(|owner| exact_owners.contains(owner)),
                    );
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LowerTierContinuation {
    pub start_pos: usize,
    pub last_matched_hash: Option<ExternalSequenceBlockHash>,
}

impl LowerTierContinuation {
    pub fn new(start_pos: usize, last_matched_hash: ExternalSequenceBlockHash) -> Self {
        Self {
            start_pos,
            last_matched_hash: Some(last_matched_hash),
        }
    }

    pub fn from_root(start_pos: usize) -> Self {
        Self {
            start_pos,
            last_matched_hash: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct LowerTierMatchDetails {
    pub hits: FxHashMap<WorkerWithDpRank, usize>,
    pub next_continuations: FxHashMap<WorkerWithDpRank, LowerTierContinuation>,
    pub kv_transfer_candidates: Option<KvTransferCandidates>,
    pub kv_transfer_extensions: Option<KvTransferExtensions>,
}

impl From<&LowerTierMatchDetails> for WireLowerTierMatchDetails {
    fn from(d: &LowerTierMatchDetails) -> Self {
        Self {
            hits: d.hits.iter().map(|(w, h)| (*w, *h)).collect(),
        }
    }
}

impl From<WireLowerTierMatchDetails> for LowerTierMatchDetails {
    fn from(w: WireLowerTierMatchDetails) -> Self {
        // `next_continuations` is server-side intermediate state; consumers of
        // the tiered result never read it, so we reconstruct an empty map on
        // the wire-inbound path.
        Self {
            hits: w.hits.into_iter().collect(),
            next_continuations: Default::default(),
            kv_transfer_candidates: None,
            kv_transfer_extensions: None,
        }
    }
}

/// Standalone lower-tier continuation index.
pub struct LowerTierIndexer {
    pub(crate) native_block_ids: crate::native_block_ids::NativeBlockIds,
    edges: Edges,
    owners: OwnerTable,
}

impl LowerTierIndexer {
    pub fn new() -> Self {
        Self {
            #[cfg(not(feature = "rattle-lower-tier"))]
            edges: DashMap::with_hasher(FxBuildHasher),
            #[cfg(feature = "rattle-lower-tier")]
            edges: rattle::RattleEdges::new(),
            native_block_ids: crate::native_block_ids::NativeBlockIds::default(),
            owners: OwnerTable::default(),
        }
    }

    fn apply_event(
        &self,
        worker_blocks: &mut WorkerBlockIndex,
        event: RouterEvent,
    ) -> Result<(), KvCacheEventError> {
        self.native_block_ids.observe(&event);
        let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);

        if matches!(&event.event.data, KvCacheEventData::Cleared) {
            let scope = event
                .reset_scope()
                .map_err(|_| KvCacheEventError::UnsupportedResidencyDomain)?
                .expect("Cleared events always resolve a reset scope");
            match scope {
                ResetScope::All => {
                    self.remove_owner_impl(worker_blocks, ResidencyOwner::worker(worker));
                    if let Some(state_source) = event.state_source {
                        self.remove_owner_impl(
                            worker_blocks,
                            ResidencyOwner::cache_owner(state_source),
                        );
                    }
                }
                ResetScope::Domain(ResidencyDomain::Worker) => {
                    self.remove_owner_impl(worker_blocks, ResidencyOwner::worker(worker));
                }
                ResetScope::Domain(ResidencyDomain::CacheOwner) => {
                    let cache_owner = event
                        .state_source
                        .ok_or(KvCacheEventError::UnsupportedResidencyDomain)?;
                    self.remove_owner_impl(worker_blocks, ResidencyOwner::cache_owner(cache_owner));
                }
            }
            return Ok(());
        }

        let owner = event
            .residency_owner()
            .map_err(|_| KvCacheEventError::UnsupportedResidencyDomain)?;
        match event.event.data {
            KvCacheEventData::Stored(store_data) => {
                self.store_blocks_impl(worker_blocks, owner, store_data)
            }
            KvCacheEventData::Removed(remove_data) => {
                self.remove_blocks_impl(worker_blocks, owner, &remove_data.block_hashes)
            }
            KvCacheEventData::Cleared => unreachable!("Cleared returned above"),
        }
    }

    fn store_blocks_impl(
        &self,
        worker_blocks: &mut WorkerBlockIndex,
        owner: ResidencyOwner,
        store_data: KvCacheStoreData,
    ) -> Result<(), KvCacheEventError> {
        let indexed_owner = IndexedResidencyOwner::from_exact(owner);
        let owner_state = worker_blocks.entry(indexed_owner).or_insert_with(|| {
            let id = self.owners.intern(indexed_owner);
            OwnerBlockState {
                owner,
                id,
                block_count: self.owners.block_count(id),
                blocks: OwnerBlocks::default(),
            }
        });
        if owner_state.owner != owner {
            return Err(KvCacheEventError::UnsupportedResidencyDomain);
        }
        #[cfg(feature = "rattle-lower-tier")]
        {
            self.edges.store(
                &mut owner_state.blocks,
                rattle::tagged(owner_state.id, indexed_owner),
                store_data.parent_hash.unwrap_or(ROOT_PARENT),
                store_data
                    .blocks
                    .iter()
                    .map(|block| (block.block_hash, block.tokens_hash)),
            );
            owner_state.publish_block_count();
            Ok(())
        }
        #[cfg(not(feature = "rattle-lower-tier"))]
        {
            let mut parent_hash = store_data.parent_hash;
            let owner_id = owner_state.id;
            let worker_map = &mut owner_state.blocks;

            for block in store_data.blocks {
                let key = TransitionKey::new(parent_hash, block.tokens_hash);

                // If this worker already has a different parent/local for the same
                // block_hash, or if the shared edge is owned by a conflicting
                // child_hash, stop the walk: any further blocks in this chain would
                // hang off an edge this index never accepted for the worker.
                if worker_map
                    .get(&block.block_hash)
                    .is_some_and(|existing_key| *existing_key != key)
                {
                    break;
                }

                let inserted = match self.edges.entry(key) {
                    dashmap::mapref::entry::Entry::Occupied(mut edge) => edge.get_mut().insert(
                        block.block_hash,
                        owner_id,
                        indexed_owner,
                        &self.owners,
                    ),
                    dashmap::mapref::entry::Entry::Vacant(edge) => {
                        edge.insert(EdgeOwnersEntry::Single {
                            child_hash: block.block_hash,
                            owner: owner_id,
                        });
                        true
                    }
                };

                if !inserted {
                    break;
                }

                worker_map.insert(block.block_hash, key);
                parent_hash = Some(block.block_hash);
            }
            owner_state.publish_block_count();
            Ok(())
        }
    }

    fn remove_blocks_impl(
        &self,
        worker_blocks: &mut WorkerBlockIndex,
        owner: ResidencyOwner,
        block_hashes: &[ExternalSequenceBlockHash],
    ) -> Result<(), KvCacheEventError> {
        let indexed_owner = IndexedResidencyOwner::from_exact(owner);
        let remove_worker_entry = {
            let Some(owner_state) = worker_blocks.get_mut(&indexed_owner) else {
                return Ok(());
            };
            if owner_state.owner != owner {
                return Err(KvCacheEventError::UnsupportedResidencyDomain);
            }
            #[cfg(feature = "rattle-lower-tier")]
            self.edges.remove(
                &mut owner_state.blocks,
                rattle::tagged(owner_state.id, indexed_owner),
                block_hashes,
            );
            #[cfg(not(feature = "rattle-lower-tier"))]
            let owner_id = owner_state.id;
            #[cfg(not(feature = "rattle-lower-tier"))]
            let worker_map = &mut owner_state.blocks;

            #[cfg(not(feature = "rattle-lower-tier"))]
            for block_hash in block_hashes {
                let Some(key) = worker_map.remove(block_hash) else {
                    continue;
                };

                self.remove_owner_from_edge(key, owner_id, indexed_owner);
            }

            owner_state.publish_block_count();
            owner_state.blocks.is_empty()
        };

        if remove_worker_entry {
            worker_blocks.remove(&indexed_owner);
        }

        Ok(())
    }

    fn clear_worker_impl(&self, worker_blocks: &mut WorkerBlockIndex, worker_id: u64) {
        let owners: Vec<_> = worker_blocks
            .iter()
            .filter_map(|(indexed, state)| {
                matches!(state.owner, ResidencyOwner::Worker(worker) if worker.worker_id == worker_id)
                    .then_some((*indexed, state.owner))
            })
            .collect();

        for (_, owner) in owners {
            self.remove_owner_impl(worker_blocks, owner);
        }
    }

    fn remove_worker_dp_rank_impl(
        &self,
        worker_blocks: &mut WorkerBlockIndex,
        worker: WorkerWithDpRank,
    ) {
        let owners: Vec<_> = worker_blocks
            .values()
            .filter_map(|state| {
                matches!(state.owner, ResidencyOwner::Worker(candidate) if candidate == worker)
                    .then_some(state.owner)
            })
            .collect();

        for owner in owners {
            self.remove_owner_impl(worker_blocks, owner);
        }
    }

    fn remove_owner_impl(&self, worker_blocks: &mut WorkerBlockIndex, owner: ResidencyOwner) {
        let indexed_owner = IndexedResidencyOwner::from_exact(owner);
        let Some(owner_state) = worker_blocks.remove(&indexed_owner) else {
            return;
        };
        if owner_state.owner != owner {
            worker_blocks.insert(indexed_owner, owner_state);
            return;
        }

        owner_state.block_count.store(0, Ordering::Relaxed);
        #[cfg(feature = "rattle-lower-tier")]
        {
            let mut owner_state = owner_state;
            self.edges.clear(
                &mut owner_state.blocks,
                rattle::tagged(owner_state.id, indexed_owner),
            );
        }
        #[cfg(not(feature = "rattle-lower-tier"))]
        for (_, key) in owner_state.blocks {
            self.remove_owner_from_edge(key, owner_state.id, indexed_owner);
        }
    }

    #[cfg(not(feature = "rattle-lower-tier"))]
    fn remove_owner_from_edge(
        &self,
        key: TransitionKey,
        id: OwnerId,
        owner: IndexedResidencyOwner,
    ) {
        if let dashmap::mapref::entry::Entry::Occupied(mut edge) = self.edges.entry(key)
            && edge.get_mut().remove(id, owner, &self.owners)
        {
            edge.remove();
        }
    }

    fn remove_worker(&self, worker_blocks: &mut WorkerBlockIndex, worker_id: u64) {
        self.native_block_ids.remove_worker(worker_id);
        self.clear_worker_impl(worker_blocks, worker_id);
    }

    fn remove_worker_dp_rank(
        &self,
        worker_blocks: &mut WorkerBlockIndex,
        worker_id: u64,
        dp_rank: u32,
    ) {
        self.native_block_ids
            .remove_rank(WorkerWithDpRank::new(worker_id, dp_rank));
        self.remove_worker_dp_rank_impl(worker_blocks, WorkerWithDpRank::new(worker_id, dp_rank));
    }

    /// Per-worker cache-owner block counts for this tier under `routing`.
    pub fn cache_owner_block_counts(
        &self,
        routing: Arc<ResidencyRoutingSnapshot>,
    ) -> CacheOwnerBlockCounts {
        CacheOwnerBlockCounts {
            owners: self.owners.snapshot.load_full(),
            routing,
        }
    }

    pub fn root_workers(
        &self,
        local_hash: LocalBlockHash,
        projection: &ResidencyProjection,
    ) -> Vec<WorkerWithDpRank> {
        let owners = self.owners.snapshot.load();
        let view = OwnerView::new(&owners, projection);
        self.edges
            .get(&TransitionKey::new(None, local_hash))
            .map(|edge| edge.collect_workers(view))
            .unwrap_or_default()
    }

    fn root_router_hint_sources(
        &self,
        local_hash: LocalBlockHash,
        snapshot: &ResidencyRoutingSnapshot,
    ) -> HintSourceSet {
        let mut sources = HintSourceSet::default();
        let owners = self.owners.snapshot.load();
        let view = OwnerView::new(&owners, snapshot.projection());
        if let Some(edge) = self.edges.get(&TransitionKey::new(None, local_hash)) {
            edge.collect_router_hint_sources(snapshot, view, &mut sources);
        }
        sources
    }

    /// Reconstruct store events from the per-worker block index. Each block
    /// becomes a single-block `Stored` event with the correct parent hash,
    /// suitable for replaying into a fresh indexer to recreate the same state.
    fn dump_events(worker_blocks: &WorkerBlockIndex) -> Vec<RouterEvent> {
        let mut events = Vec::new();
        let mut event_id = 0u64;

        for owner_state in worker_blocks.values() {
            let owner = owner_state.owner;
            #[cfg(not(feature = "rattle-lower-tier"))]
            let held = owner_state.blocks.iter().map(|(hash, key)| (*hash, *key));
            #[cfg(feature = "rattle-lower-tier")]
            let held = owner_state.blocks.entries().into_iter();
            for (block_hash, key) in held {
                // NOTE: LowerTierIndexer intentionally has no physical-tier identity. Device is
                // a placeholder here; every recovery/export boundary must retag these events with
                // the registry tier before validating or replaying them.
                let (worker_id, dp_rank, source) = match owner {
                    ResidencyOwner::Worker(worker) => (worker.worker_id, worker.dp_rank, None),
                    ResidencyOwner::CacheOwner(cache_owner) => (0, 0, Some(cache_owner)),
                };
                let mut event = RouterEvent::with_residency_domain(
                    worker_id,
                    KvCacheEvent {
                        event_id,
                        data: KvCacheEventData::Stored(KvCacheStoreData {
                            parent_hash: key.parent(),
                            start_position: None,
                            blocks: vec![KvCacheStoredBlockData {
                                block_hash,
                                tokens_hash: key.local_hash,
                                mm_extra_info: None,
                            }],
                        }),
                        dp_rank,
                    },
                    crate::prelude::StorageTier::Device,
                    owner.domain(),
                );
                event.state_source = source;
                events.push(event);
                event_id += 1;
            }
        }

        events
    }

    fn worker_block_counts(worker_blocks: &WorkerBlockIndex) -> FxHashMap<WorkerWithDpRank, usize> {
        worker_blocks
            .values()
            .filter_map(|state| match state.owner {
                ResidencyOwner::Worker(worker) => Some((worker, state.blocks.len())),
                ResidencyOwner::CacheOwner(_) => None,
            })
            .fold(FxHashMap::default(), |mut counts, (worker, count)| {
                *counts.entry(worker).or_insert(0) += count;
                counts
            })
    }

    pub fn query_contiguous_hits<S>(
        &self,
        local_hashes: &[LocalBlockHash],
        continuations: &std::collections::HashMap<WorkerWithDpRank, LowerTierContinuation, S>,
    ) -> FxHashMap<WorkerWithDpRank, usize>
    where
        S: BuildHasher,
    {
        self.query_match_details(local_hashes, continuations).hits
    }

    /// For each worker, counts how many contiguous lower-tier blocks match
    /// starting from the worker's continuation point, and returns the updated
    /// continuation state.
    ///
    /// Workers may start at different positions in `local_hashes` (each has its
    /// own `LowerTierContinuation`). The algorithm groups workers that share a
    /// start position into "breakpoints", sorts them, and advances each group
    /// forward through the hash sequence one position at a time. When a group
    /// reaches the next breakpoint it pauses so the two groups can be merged
    /// (workers that converge onto the same edge path are walked together).
    pub fn query_match_details<S>(
        &self,
        local_hashes: &[LocalBlockHash],
        continuations: &std::collections::HashMap<WorkerWithDpRank, LowerTierContinuation, S>,
    ) -> LowerTierMatchDetails
    where
        S: BuildHasher,
    {
        self.query_match_details_with_options_and_projection(
            local_hashes,
            continuations,
            false,
            &ResidencyProjection::default(),
        )
    }

    pub fn query_match_details_with_options<S>(
        &self,
        local_hashes: &[LocalBlockHash],
        continuations: &std::collections::HashMap<WorkerWithDpRank, LowerTierContinuation, S>,
        retain_kv_transfer_extensions: bool,
    ) -> LowerTierMatchDetails
    where
        S: BuildHasher,
    {
        self.query_match_details_with_options_and_projection(
            local_hashes,
            continuations,
            retain_kv_transfer_extensions,
            &ResidencyProjection::default(),
        )
    }

    pub fn query_match_details_with_options_and_projection<S>(
        &self,
        local_hashes: &[LocalBlockHash],
        continuations: &std::collections::HashMap<WorkerWithDpRank, LowerTierContinuation, S>,
        retain_kv_transfer_extensions: bool,
        projection: &ResidencyProjection,
    ) -> LowerTierMatchDetails
    where
        S: BuildHasher,
    {
        let snapshot = ResidencyRoutingSnapshot::from_projection(projection.clone());
        self.query_match_details_with_options_and_snapshot(
            local_hashes,
            continuations,
            retain_kv_transfer_extensions,
            &snapshot,
        )
    }

    pub fn query_match_details_with_options_and_snapshot<S>(
        &self,
        local_hashes: &[LocalBlockHash],
        continuations: &std::collections::HashMap<WorkerWithDpRank, LowerTierContinuation, S>,
        retain_kv_transfer_extensions: bool,
        snapshot: &ResidencyRoutingSnapshot,
    ) -> LowerTierMatchDetails
    where
        S: BuildHasher,
    {
        self.query_match_details_observed(
            local_hashes,
            continuations,
            retain_kv_transfer_extensions,
            snapshot,
            None,
        )
    }

    pub(crate) fn query_match_details_observed<S>(
        &self,
        local_hashes: &[LocalBlockHash],
        continuations: &std::collections::HashMap<WorkerWithDpRank, LowerTierContinuation, S>,
        retain_kv_transfer_extensions: bool,
        snapshot: &ResidencyRoutingSnapshot,
        mut observer: Option<&mut dyn MatchObserver>,
    ) -> LowerTierMatchDetails
    where
        S: BuildHasher,
    {
        if let Some(observer) = observer.as_mut() {
            for worker in continuations.keys() {
                observer.observe_worker(*worker);
            }
        }
        let owners = self.owners.snapshot.load();
        let view = OwnerView::new(&owners, snapshot.projection());
        let mut kv_transfer_extensions =
            retain_kv_transfer_extensions.then(KvTransferExtensions::default);

        // Build the sorted breakpoint list. Each entry is a position in the
        // hash sequence and a set of (parent_hash -> workers) groups that start
        // walking from that position. The set of positions is fixed — the walk
        // never creates new breakpoints, it only merges overflow workers into
        // the next existing one.
        let mut breakpoints: Vec<(usize, FrontierBuckets)> = Vec::new();
        {
            let mut pos_index: FxHashMap<usize, usize> = FxHashMap::default();
            for (worker, continuation) in continuations {
                let idx = match pos_index.get(&continuation.start_pos) {
                    Some(&idx) => idx,
                    None => {
                        let idx = breakpoints.len();
                        pos_index.insert(continuation.start_pos, idx);
                        breakpoints.push((continuation.start_pos, FrontierBuckets::default()));
                        idx
                    }
                };
                breakpoints[idx]
                    .1
                    .entry(continuation.last_matched_hash)
                    .or_default()
                    .workers
                    .insert(*worker);
            }

            if retain_kv_transfer_extensions && let Some(&first_hash) = local_hashes.first() {
                let sources = self.root_router_hint_sources(first_hash, snapshot);
                if let Some(observer) = observer.as_mut() {
                    for source in &sources {
                        observer.observe_cache_owner(*source);
                    }
                }
                if !sources.is_empty() {
                    let idx = match pos_index.get(&0) {
                        Some(&idx) => idx,
                        None => {
                            let idx = breakpoints.len();
                            pos_index.insert(0, idx);
                            breakpoints.push((0, FrontierBuckets::default()));
                            idx
                        }
                    };
                    breakpoints[idx]
                        .1
                        .entry(None)
                        .or_default()
                        .hint_sources
                        .extend(sources);
                }
            }
            breakpoints.sort_unstable_by_key(|(pos, _)| *pos);
        }

        let mut final_states = FinalStates::default();

        // Process breakpoints front-to-back. Each group walks forward until it
        // hits the next breakpoint or runs out of matching edges. Workers that
        // survive to the next breakpoint are collected as "overflow" and merged
        // into that breakpoint's buckets before it gets processed.
        for idx in 0..breakpoints.len() {
            let pos = breakpoints[idx].0;
            let states = std::mem::take(&mut breakpoints[idx].1);
            let next_breakpoint = breakpoints
                .get(idx + 1)
                .map(|(p, _)| *p)
                .unwrap_or(local_hashes.len())
                .min(local_hashes.len());

            let mut overflow = FrontierBuckets::default();

            for (parent_hash, frontier) in states {
                advance_state_to_breakpoint(
                    self,
                    local_hashes,
                    pos,
                    parent_hash,
                    frontier,
                    next_breakpoint,
                    &mut overflow,
                    &mut final_states,
                    kv_transfer_extensions.as_mut(),
                    &mut observer,
                    view,
                    snapshot,
                );
            }

            if !overflow.is_empty()
                && let Some((_, next_buckets)) = breakpoints.get_mut(idx + 1)
            {
                for (hash, frontier) in overflow {
                    let next = next_buckets.entry(hash).or_default();
                    next.workers.extend(frontier.workers);
                    next.hint_sources.extend(frontier.hint_sources);
                    next.fetch_sources.merge(frontier.fetch_sources);
                }
            }
        }

        // Convert final_states into the result. Workers that never appeared in
        // final_states (e.g. empty sequence) keep their original continuation.
        let mut results = LowerTierMatchDetails {
            kv_transfer_extensions,
            ..Default::default()
        };
        for (worker, continuation) in continuations {
            let (final_pos, final_hash) = final_states
                .get(worker)
                .copied()
                .unwrap_or((continuation.start_pos, continuation.last_matched_hash));

            let hits = final_pos.saturating_sub(continuation.start_pos);
            results.hits.insert(*worker, hits);
            if hits > 0
                && let Some(extensions) = results.kv_transfer_extensions.as_mut()
            {
                extensions.record_prefix(KvTransferCandidateSource::Worker(*worker), final_pos);
            }

            let next_continuation = if hits == 0 {
                *continuation
            } else {
                LowerTierContinuation {
                    start_pos: final_pos,
                    last_matched_hash: final_hash.or(continuation.last_matched_hash),
                }
            };
            results
                .next_continuations
                .insert(*worker, next_continuation);
        }

        results
    }
}

impl Default for LowerTierIndexer {
    fn default() -> Self {
        Self::new()
    }
}

/// A [`LowerTierIndexer`] whose events are applied on the caller's thread.
///
/// [`ThreadPoolIndexer`](super::ThreadPoolIndexer) keeps a lower tier's per-owner block index on
/// its worker thread, so a caller queues each event and waits for the acknowledgement. This
/// holds that index itself, for a single-threaded caller such as an offline replay: an event or
/// a worker removal is applied by the time the call returns.
#[derive(Default)]
pub(crate) struct InlineLowerTierIndexer {
    index: LowerTierIndexer,
    worker_blocks: WorkerBlockIndex,
}

impl InlineLowerTierIndexer {
    pub fn backend(&self) -> &LowerTierIndexer {
        &self.index
    }

    pub fn apply_event(&mut self, event: RouterEvent) -> Result<(), KvCacheEventError> {
        self.index.apply_event(&mut self.worker_blocks, event)
    }

    /// Drops the residency `worker_id` owns. A cache owner's residency goes with a `Cleared`
    /// event for that owner, as on the threaded index.
    pub fn remove_worker(&mut self, worker_id: WorkerId) {
        self.index.remove_worker(&mut self.worker_blocks, worker_id);
    }
}

impl SyncIndexer for LowerTierIndexer {
    fn worker(
        &self,
        event_receiver: flume::Receiver<WorkerTask>,
        metrics: Option<Arc<KvIndexerMetrics>>,
    ) -> anyhow::Result<()> {
        let mut worker_blocks = WorkerBlockIndex::default();
        let counters = metrics.as_ref().map(|m| m.prebind());
        #[cfg(feature = "bench")]
        let mut observation = WorkerObservationState::default();

        while let Ok(task) = event_receiver.recv() {
            match task {
                WorkerTask::Event(event) => {
                    let kind = EventKind::of(&event.event.data);
                    let result = self.apply_event(&mut worker_blocks, event);
                    if let Err(ref error) = result {
                        tracing::warn!(%error, "Failed to apply lower-tier event");
                    }
                    if let Some(ref c) = counters {
                        c.inc(kind, result);
                    }
                }
                WorkerTask::EventWithAck { event, resp } => {
                    let kind = EventKind::of(&event.event.data);
                    let result = self.apply_event(&mut worker_blocks, event);
                    let applied = result.is_ok();
                    if let Err(ref error) = result {
                        tracing::warn!(%error, "Failed to apply lower-tier event");
                    }
                    if let Some(ref c) = counters {
                        c.inc(kind, result);
                    }
                    let _ = resp.send(applied);
                }
                WorkerTask::ApproximateLru(task) => task.complete(Err(KvRouterError::Unsupported(
                    "approximate LRU is not supported for lower-tier indexers".to_string(),
                ))),
                #[cfg(feature = "bench")]
                WorkerTask::InstallObservation { writer, resp } => {
                    observation.install(writer, resp);
                }
                #[cfg(feature = "bench")]
                WorkerTask::ObservedEvent {
                    event,
                    correlation_id,
                } => {
                    let kind = EventKind::of(&event.event.data);
                    let result = self.apply_event(&mut worker_blocks, event);
                    observation.record(correlation_id, result.is_ok());
                    if let Err(ref error) = result {
                        tracing::warn!(%error, "Failed to apply lower-tier event");
                    }
                    if let Some(ref c) = counters {
                        c.inc(kind, result);
                    }
                }
                #[cfg(feature = "bench")]
                WorkerTask::SealObservation(resp) => observation.seal(resp),
                #[cfg(feature = "bench")]
                WorkerTask::HarvestObservation(resp) => observation.harvest(resp),
                WorkerTask::Anchor { worker, anchor } => {
                    if let Err(error) = self.apply_anchor(worker, anchor) {
                        tracing::warn!(?error, "Failed to apply anchor");
                    }
                }
                WorkerTask::RemoveWorker {
                    worker_id, resp, ..
                } => {
                    self.remove_worker(&mut worker_blocks, worker_id);
                    let _ = resp.send(());
                }
                WorkerTask::RemoveWorkerDpRank {
                    worker_id, dp_rank, ..
                } => {
                    self.remove_worker_dp_rank(&mut worker_blocks, worker_id, dp_rank);
                }
                WorkerTask::DumpEvents(sender) => {
                    let mut events = Self::dump_events(&worker_blocks);
                    self.native_block_ids.attach_to_dump(&mut events);
                    let _ = sender.send(Ok(events));
                }
                WorkerTask::Stats(sender) => {
                    let stats = WorkerLookupStats::from_worker_block_counts(
                        Self::worker_block_counts(&worker_blocks),
                    );
                    let _ = sender.send(stats);
                }
                WorkerTask::ContainsWorkerBlock { resp, .. } => {
                    let _ = resp.send(false);
                }
                WorkerTask::Flush(sender) => {
                    let _ = sender.send(());
                }
                // Only the device-tier primary tracks resident blocks.
                WorkerTask::TrackResidentBlocks(_) => {}
                WorkerTask::Terminate => {
                    break;
                }
            }
        }

        tracing::debug!("LowerTierIndexer worker thread shutting down");
        Ok(())
    }

    fn find_matches(&self, sequence: &[LocalBlockHash], _early_exit: bool) -> OverlapScores {
        let Some(&first_hash) = sequence.first() else {
            return OverlapScores::default();
        };

        let mut continuations = FxHashMap::default();
        let projection = ResidencyProjection::default();
        for worker in self.root_workers(first_hash, &projection) {
            continuations.insert(worker, LowerTierContinuation::from_root(0));
        }

        let hits = self.query_contiguous_hits(sequence, &continuations);
        let mut scores = OverlapScores::default();
        for (worker, hits) in hits {
            if hits > 0 {
                scores
                    .scores
                    .insert(worker, hits.min(u32::MAX as usize) as u32);
            }
        }

        scores
    }
}

/// Walks a group of workers sharing the same `(start_pos, parent_hash)` forward
/// through `local_hashes`, one position at a time, until `next_breakpoint`.
///
/// At each position the function looks up the edge `(cur_hash, local_hash) ->
/// child_hash` and partitions workers into those that own the edge (they
/// continue) and those that don't (they are finalized at this position).
///
/// Workers that survive all the way to `next_breakpoint` are placed into
/// `overflow` so the caller can merge them into the next breakpoint's groups.
/// Workers that reach the end of `local_hashes` are finalized instead.
#[allow(clippy::too_many_arguments)]
fn advance_state_to_breakpoint(
    index: &LowerTierIndexer,
    local_hashes: &[LocalBlockHash],
    start_pos: usize,
    start_hash: Option<ExternalSequenceBlockHash>,
    frontier: RoutingFrontier,
    next_breakpoint: usize,
    overflow: &mut FrontierBuckets,
    final_states: &mut FinalStates,
    mut kv_transfer_extensions: Option<&mut KvTransferExtensions>,
    observer: &mut Option<&mut dyn MatchObserver>,
    view: OwnerView<'_>,
    snapshot: &ResidencyRoutingSnapshot,
) {
    let mut cur_pos = start_pos;
    let mut cur_hash = start_hash;
    let mut active_workers = frontier.workers;
    let mut active_hint_sources = frontier.hint_sources;
    let mut fetch_sources = frontier.fetch_sources;

    // Reusable scratch buffer for partitioning workers each iteration, avoids
    // allocating new HashSets on every step.
    let mut worker_scratch = WorkerSet::default();
    let mut hint_source_scratch = HintSourceSet::default();
    // Owner set of the last edge the active sets were intersected with.
    let mut prev_owner_set: Option<OwnerSetFingerprint> = None;
    let mut active_ids = ActiveIds::default();
    let mut hint_ids = ActiveIds::<ResidencyOwnerKey>::default();

    while cur_pos < next_breakpoint
        && (!active_workers.is_empty()
            || !active_hint_sources.is_empty()
            || !fetch_sources.active.is_empty())
    {
        // At most one worker and one hint source left (e.g. a cache owner
        // projected to its own worker): finish without set overhead.
        if active_workers.len() <= 1 && active_hint_sources.len() <= 1 {
            advance_scalar(
                index,
                local_hashes,
                active_workers.into_iter().next(),
                active_hint_sources.into_iter().next(),
                fetch_sources,
                cur_pos,
                cur_hash,
                next_breakpoint,
                overflow,
                final_states,
                kv_transfer_extensions,
                observer,
                view,
                snapshot,
            );
            return;
        }

        // Look up the edge for the current (parent_hash, local_hash) pair.
        // If no edge exists, no worker can continue — finalize everyone.
        let Some(edge) = index
            .edges
            .get(&TransitionKey::new(cur_hash, local_hashes[cur_pos]))
        else {
            finalize_workers(final_states, active_workers.drain(), cur_pos, cur_hash);
            if let Some(extensions) = kv_transfer_extensions.as_deref_mut() {
                extensions.record_hint_source_prefixes(active_hint_sources.drain(), cur_pos);
                fetch_sources.finish(cur_pos, extensions);
            }
            active_hint_sources.clear();
            break;
        };

        // The active sets are already subsets of the previous edge's owners, so
        // an edge with the same owner set (common along a shared prefix) cannot
        // drop anyone and both intersections are skipped.
        let owner_set = edge.owner_set();
        let owners_unchanged = Some(owner_set) == prev_owner_set;
        prev_owner_set = Some(owner_set);
        let previous_worker_count = active_workers.len();

        // Partition active workers into matched (own the edge) and unmatched.
        // For single-owner edges we can check membership in O(1) instead of
        // iterating all active workers. For multi-owner edges we iterate
        // whichever side is smaller.
        if !active_workers.is_empty() && !owners_unchanged {
            match edge.single_owner() {
                Some(owner) => {
                    if let Some(worker) = view.project(owner)
                        && active_workers.remove(&worker)
                    {
                        finalize_workers(final_states, active_workers.drain(), cur_pos, cur_hash);
                        active_workers.insert(worker);
                    } else {
                        finalize_workers(final_states, active_workers.drain(), cur_pos, cur_hash);
                    }
                }
                None => {
                    // Exact ownership may contain both Worker and CacheOwner entries
                    // that project to the same routing worker. Project the edge once,
                    // then intersect the two sets in linear expected time.
                    worker_scratch.clear();
                    edge.collect_matching_workers(
                        view,
                        &active_workers,
                        &mut worker_scratch,
                        &mut active_ids,
                    );
                    for worker in &worker_scratch {
                        active_workers.remove(worker);
                    }
                    finalize_workers(final_states, active_workers.drain(), cur_pos, cur_hash);
                    std::mem::swap(&mut active_workers, &mut worker_scratch);
                }
            }
        }

        if !active_hint_sources.is_empty() && !owners_unchanged {
            hint_source_scratch.clear();
            edge.collect_matching_router_hint_sources(
                view,
                &active_hint_sources,
                &mut hint_source_scratch,
                &mut hint_ids,
            );
            // Sources missing from this edge matched every block before it.
            if hint_source_scratch.len() < active_hint_sources.len()
                && let Some(extensions) = kv_transfer_extensions.as_deref_mut()
            {
                extensions.record_hint_source_prefixes(
                    active_hint_sources
                        .iter()
                        .copied()
                        .filter(|source| !hint_source_scratch.contains(source)),
                    cur_pos,
                );
            }
            std::mem::swap(&mut active_hint_sources, &mut hint_source_scratch);
        }

        if let Some(extensions) = kv_transfer_extensions.as_deref_mut() {
            fetch_sources.advance(
                &edge,
                cur_pos,
                active_workers.len() < previous_worker_count,
                |source| match source {
                    KvTransferCandidateSource::Worker(worker) => active_workers.contains(&worker),
                    KvTransferCandidateSource::CacheOwner(owner) => {
                        active_hint_sources.contains(&owner)
                    }
                },
                extensions,
                observer,
                view,
                snapshot,
            );
        }
        if active_workers.is_empty()
            && active_hint_sources.is_empty()
            && fetch_sources.active.is_empty()
        {
            break;
        }

        let child_hash = edge.child_hash();
        if let Some(observer) = observer.as_mut() {
            observer.observe_block(cur_pos + 1, child_hash);
        }
        if let Some(extensions) = kv_transfer_extensions.as_deref_mut()
            && !extensions.record_block(cur_pos, child_hash)
        {
            for worker in &active_workers {
                extensions.record_prefix(KvTransferCandidateSource::Worker(*worker), cur_pos);
            }
            extensions.record_hint_source_prefixes(active_hint_sources.iter().copied(), cur_pos);
        }
        cur_hash = Some(child_hash);
        cur_pos += 1;
    }

    if active_workers.is_empty()
        && active_hint_sources.is_empty()
        && fetch_sources.active.is_empty()
    {
        return;
    }

    // Workers that reached the breakpoint without dropping off. If we're past
    // the end of the sequence they're finalized; otherwise they overflow into
    // the next breakpoint for continued walking.
    if cur_pos >= local_hashes.len() {
        finalize_workers(final_states, active_workers, cur_pos, cur_hash);
        if let Some(extensions) = kv_transfer_extensions {
            extensions.record_hint_source_prefixes(active_hint_sources, cur_pos);
            fetch_sources.finish(cur_pos, extensions);
        }
    } else {
        let next = overflow.entry(cur_hash).or_default();
        next.workers.extend(active_workers);
        next.hint_sources.extend(active_hint_sources);
        next.fetch_sources.merge(fetch_sources);
    }
}

/// Scalar form of the walk loop for at most one worker and at most one hint source.
#[allow(clippy::too_many_arguments)]
fn advance_scalar(
    index: &LowerTierIndexer,
    local_hashes: &[LocalBlockHash],
    mut worker: Option<WorkerWithDpRank>,
    mut hint_source: Option<ResidencyOwnerKey>,
    mut fetch_sources: FetchSources,
    mut cur_pos: usize,
    mut cur_hash: Option<ExternalSequenceBlockHash>,
    next_breakpoint: usize,
    overflow: &mut FrontierBuckets,
    final_states: &mut FinalStates,
    mut kv_transfer_extensions: Option<&mut KvTransferExtensions>,
    observer: &mut Option<&mut dyn MatchObserver>,
    view: OwnerView<'_>,
    snapshot: &ResidencyRoutingSnapshot,
) {
    let hint_source_id = hint_source.and_then(|source| view.exact_id(source));
    #[cfg(feature = "rattle-lower-tier")]
    let worker_id = worker.and_then(|worker| view.worker_id(worker));
    #[cfg(not(feature = "rattle-lower-tier"))]
    let worker_id = None;
    while cur_pos < next_breakpoint {
        let edge = index
            .edges
            .get(&TransitionKey::new(cur_hash, local_hashes[cur_pos]));
        #[cfg(not(feature = "rattle-lower-tier"))]
        let owners = edge.as_deref();
        #[cfg(feature = "rattle-lower-tier")]
        let owners = edge.as_ref();
        let previous_worker = worker;

        if let Some(active) = worker
            && !owners.is_some_and(|owners| owners.contains_worker(&active, worker_id, view))
        {
            final_states.insert(active, (cur_pos, cur_hash));
            worker = None;
        }
        // A source missing from this edge matched every block before it.
        if let Some(source) = hint_source
            && !owners.is_some_and(|owners| owners.contains_exact_owner(source, hint_source_id))
        {
            if let Some(extensions) = kv_transfer_extensions.as_deref_mut() {
                extensions.record_prefix(KvTransferCandidateSource::CacheOwner(source), cur_pos);
            }
            hint_source = None;
        }
        let Some(owners) = owners else {
            if let Some(extensions) = kv_transfer_extensions {
                fetch_sources.finish(cur_pos, extensions);
            }
            return;
        };
        if let Some(extensions) = kv_transfer_extensions.as_deref_mut() {
            fetch_sources.advance(
                owners,
                cur_pos,
                previous_worker.is_some() && worker.is_none(),
                |source| match source {
                    KvTransferCandidateSource::Worker(active) => worker == Some(active),
                    KvTransferCandidateSource::CacheOwner(owner) => hint_source == Some(owner),
                },
                extensions,
                observer,
                view,
                snapshot,
            );
        }
        if worker.is_none() && hint_source.is_none() && fetch_sources.active.is_empty() {
            return;
        }

        let child_hash = owners.child_hash();
        if let Some(observer) = observer.as_mut() {
            observer.observe_block(cur_pos + 1, child_hash);
        }
        if let Some(extensions) = kv_transfer_extensions.as_deref_mut()
            && !extensions.record_block(cur_pos, child_hash)
        {
            if let Some(worker) = worker {
                extensions.record_prefix(KvTransferCandidateSource::Worker(worker), cur_pos);
            }
            extensions.record_hint_source_prefixes(hint_source, cur_pos);
        }
        cur_hash = Some(child_hash);
        cur_pos += 1;
    }

    if cur_pos >= local_hashes.len() {
        finalize_workers(final_states, worker, cur_pos, cur_hash);
        if let Some(extensions) = kv_transfer_extensions {
            extensions.record_hint_source_prefixes(hint_source, cur_pos);
            fetch_sources.finish(cur_pos, extensions);
        }
    } else {
        let next = overflow.entry(cur_hash).or_default();
        next.workers.extend(worker);
        next.hint_sources.extend(hint_source);
        next.fetch_sources.merge(fetch_sources);
    }
}

fn finalize_workers(
    final_states: &mut FinalStates,
    workers: impl IntoIterator<Item = WorkerWithDpRank>,
    pos: usize,
    parent_hash: Option<ExternalSequenceBlockHash>,
) {
    for worker in workers {
        final_states.insert(worker, (pos, parent_hash));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{InlineLowerTierIndexer, LowerTierContinuation, LowerTierIndexer};
    use crate::prelude::ResidencyOwnerKeyExt;
    use rustc_hash::FxHashMap;

    use crate::kv_hints::KvTransferCandidateSource;
    use crate::prelude::{
        ExternalSequenceBlockHash, KvCacheEventData, KvCacheStoreData, LocalBlockHash,
        ResidencyDomain, ResidencyOwner, ResidencyProjection, ResidencyRoutingSnapshot,
        RouterEvent, StorageTier, WireResidencyDomain, WorkerWithDpRank,
    };
    use crate::residency::RouterHintSourceMetadata;
    use crate::testing::{remove_event, router_event, stored_blocks_with_sequence_hashes};
    use crate::{KvIndexerInterface, ThreadPoolIndexer};
    use dynamo_router_protocol::identity::{
        CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
        RoutingScopeId, StableDpSlotId,
    };

    fn local_hashes(values: &[u64]) -> Vec<LocalBlockHash> {
        values.iter().copied().map(LocalBlockHash).collect()
    }

    fn cache_owner_id() -> CacheOwnerId {
        CacheOwnerId::new(
            PoolId::new(
                IndexerDomainId::new(
                    CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                    RoutingScopeId::new([2; 16], IdentitySource::Explicit),
                ),
                ClusterId::new(3),
            ),
            StableDpSlotId::new([4; 16], IdentitySource::Explicit),
        )
    }

    fn projection(worker: WorkerWithDpRank) -> ResidencyProjection {
        ResidencyProjection::new([(cache_owner_id(), worker)]).unwrap()
    }

    fn store_event(
        worker_id: u64,
        dp_rank: u32,
        event_id: u64,
        parent_hash: Option<u64>,
        local_values: &[u64],
        external_hashes: &[u64],
    ) -> crate::prelude::RouterEvent {
        router_event(
            worker_id,
            event_id,
            dp_rank,
            KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: parent_hash.map(ExternalSequenceBlockHash),
                start_position: None,
                blocks: stored_blocks_with_sequence_hashes(
                    &local_hashes(local_values),
                    external_hashes,
                ),
            }),
        )
    }

    fn store_event_in_domain(
        worker_id: u64,
        event_id: u64,
        parent_hash: Option<u64>,
        local_values: &[u64],
        external_hashes: &[u64],
        domain: ResidencyDomain,
    ) -> RouterEvent {
        let event = crate::prelude::KvCacheEvent {
            event_id,
            dp_rank: 0,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: parent_hash.map(ExternalSequenceBlockHash),
                start_position: None,
                blocks: stored_blocks_with_sequence_hashes(
                    &local_hashes(local_values),
                    external_hashes,
                ),
            }),
        };
        match domain {
            ResidencyDomain::Worker => RouterEvent::with_residency_domain(
                worker_id,
                event,
                StorageTier::HostPinned,
                ResidencyDomain::Worker,
            ),
            ResidencyDomain::CacheOwner => RouterEvent::with_cache_owner(
                worker_id,
                event,
                StorageTier::HostPinned,
                cache_owner_id(),
            ),
        }
    }

    /// The inline index, queried through one fixed cache-owner projection.
    struct TestLowerTierIndex {
        inline: InlineLowerTierIndexer,
    }

    impl TestLowerTierIndex {
        fn new() -> Self {
            Self {
                inline: InlineLowerTierIndexer::default(),
            }
        }

        fn index(&self) -> &LowerTierIndexer {
            self.inline.backend()
        }

        fn apply_event(
            &mut self,
            event: crate::prelude::RouterEvent,
        ) -> Result<(), crate::prelude::KvCacheEventError> {
            self.inline.apply_event(event)
        }

        fn remove_worker(&mut self, worker_id: u64) {
            self.inline.remove_worker(worker_id);
        }

        fn root_workers(&self, local_hash: LocalBlockHash) -> Vec<WorkerWithDpRank> {
            self.index()
                .root_workers(local_hash, &projection(WorkerWithDpRank::new(7, 0)))
        }

        fn query_contiguous_hits<S>(
            &self,
            local_hashes: &[LocalBlockHash],
            continuations: &std::collections::HashMap<WorkerWithDpRank, LowerTierContinuation, S>,
        ) -> FxHashMap<WorkerWithDpRank, usize>
        where
            S: std::hash::BuildHasher,
        {
            self.index()
                .query_match_details_with_options_and_projection(
                    local_hashes,
                    continuations,
                    false,
                    &projection(WorkerWithDpRank::new(7, 0)),
                )
                .hits
        }

        fn query_match_details<S>(
            &self,
            local_hashes: &[LocalBlockHash],
            continuations: &std::collections::HashMap<WorkerWithDpRank, LowerTierContinuation, S>,
        ) -> super::LowerTierMatchDetails
        where
            S: std::hash::BuildHasher,
        {
            self.index()
                .query_match_details_with_options_and_projection(
                    local_hashes,
                    continuations,
                    false,
                    &projection(WorkerWithDpRank::new(7, 0)),
                )
        }

        fn dump_events(&self) -> Vec<crate::prelude::RouterEvent> {
            LowerTierIndexer::dump_events(&self.inline.worker_blocks)
        }
    }

    #[test]
    fn root_workers_only_include_matching_root_edges() {
        let mut index = TestLowerTierIndex::new();
        index
            .apply_event(store_event(7, 0, 0, None, &[11, 12], &[101, 102]))
            .unwrap();
        index
            .apply_event(store_event(8, 0, 1, Some(500), &[11], &[201]))
            .unwrap();

        let workers = index.root_workers(LocalBlockHash(11));
        assert_eq!(workers.len(), 1);
        assert!(workers.contains(&WorkerWithDpRank::new(7, 0)));
    }

    #[test]
    fn logical_domains_share_one_tree_without_sharing_ownership() {
        let mut index = TestLowerTierIndex::new();
        let worker = WorkerWithDpRank::new(7, 0);

        for domain in [ResidencyDomain::Worker, ResidencyDomain::CacheOwner] {
            index
                .apply_event(store_event_in_domain(
                    7,
                    1,
                    None,
                    &[11, 12],
                    &[101, 102],
                    domain,
                ))
                .unwrap();
        }
        index
            .apply_event(store_event_in_domain(
                7,
                2,
                None,
                &[21],
                &[201],
                ResidencyDomain::Worker,
            ))
            .unwrap();
        index
            .apply_event(store_event_in_domain(
                7,
                3,
                Some(201),
                &[22],
                &[202],
                ResidencyDomain::CacheOwner,
            ))
            .unwrap();

        let continuations = FxHashMap::from_iter([(worker, LowerTierContinuation::from_root(0))]);
        assert_eq!(
            index
                .query_contiguous_hits(&local_hashes(&[11, 12]), &continuations)
                .get(&worker),
            Some(&2)
        );
        assert_eq!(
            index
                .query_contiguous_hits(&local_hashes(&[21, 22]), &continuations)
                .get(&worker),
            Some(&2),
            "one physical walk may cross ownership domains for the same routing worker"
        );
        index
            .apply_event(RouterEvent::with_residency_domain(
                7,
                crate::prelude::KvCacheEvent {
                    event_id: 4,
                    data: KvCacheEventData::Cleared,
                    dp_rank: 0,
                },
                StorageTier::Device,
                ResidencyDomain::Worker,
            ))
            .unwrap();
        assert_eq!(
            index
                .query_contiguous_hits(&local_hashes(&[11, 12]), &continuations)
                .get(&worker),
            Some(&2),
            "Worker reset must retain duplicate CacheOwner ownership"
        );

        index
            .apply_event(store_event_in_domain(
                7,
                5,
                None,
                &[11, 12],
                &[101, 102],
                ResidencyDomain::Worker,
            ))
            .unwrap();

        index
            .apply_event(RouterEvent::with_cache_owner(
                7,
                crate::prelude::KvCacheEvent {
                    event_id: 6,
                    data: KvCacheEventData::Cleared,
                    dp_rank: 0,
                },
                StorageTier::Device,
                cache_owner_id(),
            ))
            .unwrap();
        assert_eq!(
            index
                .query_contiguous_hits(&local_hashes(&[11, 12]), &continuations)
                .get(&worker),
            Some(&2),
            "CacheOwner reset must retain duplicate Worker ownership"
        );

        index
            .apply_event(RouterEvent {
                worker_id: 7,
                state_source: None,
                session_id: None,
                block_id_mapping: None,
                kv_cache_group: None,
                storage_tier: StorageTier::Device,
                residency_domain: WireResidencyDomain::default(),
                event: crate::prelude::KvCacheEvent {
                    event_id: 7,
                    data: KvCacheEventData::Cleared,
                    dp_rank: 0,
                },
            })
            .unwrap();
        assert_eq!(
            index
                .query_contiguous_hits(&local_hashes(&[11, 12]), &continuations)
                .get(&worker),
            Some(&0)
        );
    }

    #[test]
    fn cache_owner_block_counts_follow_owner_events() {
        let attached = WorkerWithDpRank::new(7, 0);
        let routing = || {
            std::sync::Arc::new(ResidencyRoutingSnapshot::from_projection(projection(
                attached,
            )))
        };
        let owned = |event: RouterEvent| {
            RouterEvent::with_cache_owner(7, event.event, StorageTier::HostPinned, cache_owner_id())
        };
        let mut index = TestLowerTierIndex::new();
        let counts = index.index().cache_owner_block_counts(routing());
        assert_eq!(counts.get(attached), Some(0));
        assert_eq!(counts.get(WorkerWithDpRank::new(8, 0)), None);

        // A repeated store and the worker's own host blocks do not count.
        for (event_id, domain) in [
            (1, ResidencyDomain::CacheOwner),
            (2, ResidencyDomain::CacheOwner),
            (3, ResidencyDomain::Worker),
        ] {
            let stored =
                store_event_in_domain(7, event_id, None, &[11, 12, 13], &[101, 102, 103], domain);
            index.apply_event(stored).unwrap();
        }
        // The owner was interned after `counts` was taken; a later view finds it.
        let counts = index.index().cache_owner_block_counts(routing());
        assert_eq!(counts.get(attached), Some(3));

        let removed = remove_event(7, 4, 0, vec![ExternalSequenceBlockHash(103)]);
        index.apply_event(owned(removed)).unwrap();
        assert_eq!(counts.get(attached), Some(2), "counts are read live");

        let cleared = router_event(7, 5, 0, KvCacheEventData::Cleared);
        index.apply_event(owned(cleared)).unwrap();
        assert_eq!(counts.get(attached), Some(0));
    }

    #[tokio::test]
    async fn thread_pool_backend_remove_worker_dp_rank_keeps_other_rank() {
        let index = ThreadPoolIndexer::new(LowerTierIndexer::new(), 2, 1);
        let worker_dp0 = WorkerWithDpRank::new(43, 0);
        let worker_dp1 = WorkerWithDpRank::new(43, 1);

        index
            .apply_event(store_event(43, 0, 0, None, &[11], &[101]))
            .await;
        index
            .apply_event(store_event(43, 1, 1, None, &[11], &[101]))
            .await;
        let _ = index.dump_events().await.unwrap();

        index.remove_worker_dp_rank(43, 0).await;
        let _ = index.dump_events().await.unwrap();

        let mut continuations = FxHashMap::default();
        continuations.insert(worker_dp0, LowerTierContinuation::from_root(0));
        continuations.insert(worker_dp1, LowerTierContinuation::from_root(0));

        let hits = index
            .backend()
            .query_contiguous_hits(&local_hashes(&[11]), &continuations);
        assert_eq!(hits.get(&worker_dp0), Some(&0));
        assert_eq!(hits.get(&worker_dp1), Some(&1));
    }

    #[tokio::test]
    async fn thread_pool_backend_cleared_event_preserves_other_workers() {
        let index = ThreadPoolIndexer::new(LowerTierIndexer::new(), 2, 1);
        let worker_a = WorkerWithDpRank::new(29, 0);
        let worker_b = WorkerWithDpRank::new(30, 0);

        index
            .apply_event(store_event(29, 0, 0, None, &[101, 102], &[1001, 1002]))
            .await;
        index
            .apply_event(store_event(30, 0, 1, None, &[101, 102], &[1001, 1002]))
            .await;
        index
            .apply_event(router_event(29, 2, 0, KvCacheEventData::Cleared))
            .await;
        let _ = index.dump_events().await.unwrap();

        let mut continuations = FxHashMap::default();
        continuations.insert(worker_a, LowerTierContinuation::from_root(0));
        continuations.insert(worker_b, LowerTierContinuation::from_root(0));

        let hits = index
            .backend()
            .query_contiguous_hits(&local_hashes(&[101, 102]), &continuations);
        assert_eq!(hits.get(&worker_a), Some(&0));
        assert_eq!(hits.get(&worker_b), Some(&2));
    }

    #[test]
    fn missing_parent_tail_queries_exactly_from_last_matched_hash() {
        let mut index = TestLowerTierIndex::new();
        index
            .apply_event(store_event(
                3,
                0,
                0,
                Some(999),
                &[21, 22, 23],
                &[201, 202, 203],
            ))
            .unwrap();

        let query = local_hashes(&[1, 2, 21, 22, 23]);
        let mut continuations = FxHashMap::default();
        continuations.insert(
            WorkerWithDpRank::new(3, 0),
            LowerTierContinuation::new(2, ExternalSequenceBlockHash(999)),
        );

        let hits = index.query_contiguous_hits(&query, &continuations);
        assert_eq!(hits.get(&WorkerWithDpRank::new(3, 0)), Some(&3));
    }

    #[test]
    fn branch_matching_is_exact_by_parent_hash() {
        let mut index = TestLowerTierIndex::new();
        index
            .apply_event(store_event(9, 0, 0, Some(500), &[91, 92], &[901, 902]))
            .unwrap();
        index
            .apply_event(store_event(9, 0, 1, Some(700), &[91, 93], &[903, 904]))
            .unwrap();

        let query = local_hashes(&[91, 92]);
        let mut continuations = FxHashMap::default();
        continuations.insert(
            WorkerWithDpRank::new(9, 0),
            LowerTierContinuation::new(0, ExternalSequenceBlockHash(500)),
        );

        let hits = index.query_contiguous_hits(&query, &continuations);
        assert_eq!(hits.get(&WorkerWithDpRank::new(9, 0)), Some(&2));

        continuations.insert(
            WorkerWithDpRank::new(9, 0),
            LowerTierContinuation::new(0, ExternalSequenceBlockHash(700)),
        );
        let branch_b_hits = index.query_contiguous_hits(&query, &continuations);
        assert_eq!(branch_b_hits.get(&WorkerWithDpRank::new(9, 0)), Some(&1));
    }

    #[test]
    fn shared_worker_traversal_fuses_across_multiple_breakpoints() {
        let mut index = TestLowerTierIndex::new();
        let worker_a = WorkerWithDpRank::new(1, 0);
        let worker_b = WorkerWithDpRank::new(2, 0);
        let worker_c = WorkerWithDpRank::new(3, 0);

        index
            .apply_event(store_event(
                1,
                0,
                0,
                None,
                &[11, 12, 13, 14],
                &[101, 102, 103, 104],
            ))
            .unwrap();
        index
            .apply_event(store_event(
                2,
                0,
                1,
                Some(101),
                &[12, 13, 14],
                &[102, 103, 104],
            ))
            .unwrap();
        index
            .apply_event(store_event(3, 0, 2, Some(103), &[14], &[104]))
            .unwrap();

        let mut continuations = FxHashMap::default();
        continuations.insert(worker_a, LowerTierContinuation::from_root(0));
        continuations.insert(
            worker_b,
            LowerTierContinuation::new(1, ExternalSequenceBlockHash(101)),
        );
        continuations.insert(
            worker_c,
            LowerTierContinuation::new(3, ExternalSequenceBlockHash(103)),
        );

        let details = index.query_match_details(&local_hashes(&[11, 12, 13, 14]), &continuations);
        assert_eq!(details.hits.get(&worker_a), Some(&4));
        assert_eq!(details.hits.get(&worker_b), Some(&3));
        assert_eq!(details.hits.get(&worker_c), Some(&1));
        assert_eq!(
            details.next_continuations.get(&worker_a),
            Some(&LowerTierContinuation::new(
                4,
                ExternalSequenceBlockHash(104)
            ))
        );
        assert_eq!(
            details.next_continuations.get(&worker_b),
            Some(&LowerTierContinuation::new(
                4,
                ExternalSequenceBlockHash(104)
            ))
        );
        assert_eq!(
            details.next_continuations.get(&worker_c),
            Some(&LowerTierContinuation::new(
                4,
                ExternalSequenceBlockHash(104)
            ))
        );
    }

    #[test]
    fn router_hint_source_rejoins_only_at_independent_frontier() {
        let mut index = TestLowerTierIndex::new();
        index
            .apply_event(store_event_in_domain(
                7,
                0,
                None,
                &[11],
                &[101],
                ResidencyDomain::CacheOwner,
            ))
            .unwrap();
        index
            .apply_event(store_event_in_domain(
                7,
                1,
                Some(102),
                &[13],
                &[103],
                ResidencyDomain::CacheOwner,
            ))
            .unwrap();

        let mut continuations = FxHashMap::default();
        continuations.insert(
            WorkerWithDpRank::new(8, 0),
            LowerTierContinuation::new(2, ExternalSequenceBlockHash(102)),
        );
        let owner = cache_owner_id();
        let owner_key = ResidencyOwner::cache_owner(owner).compact_key();
        let snapshot = ResidencyRoutingSnapshot::new(
            ResidencyProjection::default(),
            [(
                owner,
                RouterHintSourceMetadata {
                    source_control_endpoint: "tcp://persistent-owner:23280".to_string(),
                    worker_type: "prefill".to_string(),
                    topology_domains: Default::default(),
                },
                None,
            )],
        );

        let details = index.index().query_match_details_with_options_and_snapshot(
            &local_hashes(&[11, 12, 13]),
            &continuations,
            true,
            &snapshot,
        );
        let extensions = details.kv_transfer_extensions.unwrap();

        assert_eq!(
            extensions
                .owner_prefix_blocks
                .get(&KvTransferCandidateSource::CacheOwner(owner_key)),
            Some(&1)
        );
        assert_eq!(
            extensions.block_hashes,
            vec![
                (0, ExternalSequenceBlockHash(101)),
                (2, ExternalSequenceBlockHash(103))
            ]
        );
        // The gap still caps the root prefix at one. Only the independent
        // destination already at depth two can use the detached source again.
        assert_eq!(
            extensions.source_intervals,
            vec![crate::kv_hints::KvTransferSourceInterval {
                source: KvTransferCandidateSource::CacheOwner(owner_key),
                start: 2,
                end: 3,
            }]
        );
    }

    #[test]
    fn hint_sources_are_credited_where_they_leave_the_walk() {
        let owner_a = cache_owner_id();
        let owner_b = CacheOwnerId::new(
            owner_a.pool(),
            StableDpSlotId::new([5; 16], IdentitySource::Explicit),
        );
        let mut index = TestLowerTierIndex::new();
        let store = |event_id, local: &[u64], external: &[u64]| {
            store_event_in_domain(
                7,
                event_id,
                None,
                local,
                external,
                ResidencyDomain::CacheOwner,
            )
        };
        index
            .apply_event(store(0, &[11, 12, 13], &[101, 102, 103]))
            .unwrap();
        index
            .apply_event(store(1, &[11], &[101]).with_state_source(owner_b))
            .unwrap();
        let metadata = RouterHintSourceMetadata {
            source_control_endpoint: "tcp://owner:23280".to_string(),
            worker_type: "prefill".to_string(),
            topology_domains: Default::default(),
        };
        let snapshot = ResidencyRoutingSnapshot::new(
            ResidencyProjection::default(),
            [owner_a, owner_b].map(|owner| (owner, metadata.clone(), None)),
        );

        // Source b drops at the second edge; source a reaches the end.
        let details = index.index().query_match_details_with_options_and_snapshot(
            &local_hashes(&[11, 12, 13]),
            &FxHashMap::<WorkerWithDpRank, LowerTierContinuation>::default(),
            true,
            &snapshot,
        );
        let key = |owner| {
            KvTransferCandidateSource::CacheOwner(ResidencyOwner::cache_owner(owner).compact_key())
        };
        assert_eq!(
            details.kv_transfer_extensions.unwrap().owner_prefix_blocks,
            FxHashMap::from_iter([(key(owner_a), 3), (key(owner_b), 1)])
        );
    }

    #[test]
    fn projected_worker_and_own_hint_source_leave_independently() {
        let worker = WorkerWithDpRank::new(7, 0);
        let owner = cache_owner_id();
        let owner_key = ResidencyOwner::cache_owner(owner).compact_key();
        let mut index = TestLowerTierIndex::new();
        let store = |event_id, local: &[u64], external: &[u64], domain| {
            store_event_in_domain(7, event_id, None, local, external, domain)
        };
        index
            .apply_event(store(
                0,
                &[11, 12],
                &[101, 102],
                ResidencyDomain::CacheOwner,
            ))
            .unwrap();
        index
            .apply_event(store(
                1,
                &[11, 12, 13],
                &[101, 102, 103],
                ResidencyDomain::Worker,
            ))
            .unwrap();
        let snapshot = ResidencyRoutingSnapshot::new(
            projection(worker),
            [(
                owner,
                RouterHintSourceMetadata {
                    source_control_endpoint: "tcp://owner:23280".to_string(),
                    worker_type: "prefill".to_string(),
                    topology_domains: Default::default(),
                },
                None,
            )],
        );
        let continuations = FxHashMap::from_iter([(worker, LowerTierContinuation::from_root(0))]);

        // The source leaves at the worker-only third edge; the worker continues.
        let details = index.index().query_match_details_with_options_and_snapshot(
            &local_hashes(&[11, 12, 13, 14]),
            &continuations,
            true,
            &snapshot,
        );

        assert_eq!(details.hits, FxHashMap::from_iter([(worker, 3)]));
        let extensions = details.kv_transfer_extensions.unwrap();
        assert_eq!(
            extensions.block_hashes,
            vec![
                (0, ExternalSequenceBlockHash(101)),
                (1, ExternalSequenceBlockHash(102)),
                (2, ExternalSequenceBlockHash(103)),
            ]
        );
        assert_eq!(
            extensions.owner_prefix_blocks,
            FxHashMap::from_iter([
                (KvTransferCandidateSource::CacheOwner(owner_key), 2),
                (KvTransferCandidateSource::Worker(worker), 3),
            ])
        );
    }

    #[test]
    fn equal_size_owner_set_change_stops_dropped_worker() {
        let mut index = TestLowerTierIndex::new();
        for worker_id in [1, 2, 3] {
            index
                .apply_event(store_event(worker_id, 0, 0, None, &[11, 12], &[101, 102]))
                .unwrap();
        }
        // The third edge keeps the owner count but swaps worker 3 for worker 4.
        for worker_id in [1, 2, 4] {
            index
                .apply_event(store_event(worker_id, 0, 1, Some(102), &[13], &[103]))
                .unwrap();
        }
        let continuations: FxHashMap<_, _> = [1, 2, 3]
            .map(|id| {
                (
                    WorkerWithDpRank::new(id, 0),
                    LowerTierContinuation::from_root(0),
                )
            })
            .into_iter()
            .collect();

        let hits = index.query_contiguous_hits(&local_hashes(&[11, 12, 13]), &continuations);
        assert_eq!(hits[&WorkerWithDpRank::new(1, 0)], 3);
        assert_eq!(hits[&WorkerWithDpRank::new(3, 0)], 2);
    }

    #[test]
    fn duplicate_store_is_idempotent_for_remove() {
        let mut index = TestLowerTierIndex::new();
        let event = store_event(13, 0, 0, Some(800), &[61], &[601]);
        index.apply_event(event.clone()).unwrap();
        index.apply_event(event).unwrap();

        let mut continuations = FxHashMap::default();
        continuations.insert(
            WorkerWithDpRank::new(13, 0),
            LowerTierContinuation::new(0, ExternalSequenceBlockHash(800)),
        );
        let query = local_hashes(&[61]);
        let initial = index.query_contiguous_hits(&query, &continuations);
        assert_eq!(initial.get(&WorkerWithDpRank::new(13, 0)), Some(&1));

        index
            .apply_event(remove_event(13, 1, 0, vec![ExternalSequenceBlockHash(601)]))
            .unwrap();
        let after_one_remove = index.query_contiguous_hits(&query, &continuations);
        assert_eq!(
            after_one_remove.get(&WorkerWithDpRank::new(13, 0)),
            Some(&0)
        );
    }

    #[test]
    fn removal_batches_are_idempotent_and_preserve_other_owners() {
        let mut index = TestLowerTierIndex::new();
        let removed = WorkerWithDpRank::new(1, 0);
        let other_rank = WorkerWithDpRank::new(1, 1);
        let other_worker = WorkerWithDpRank::new(2, 0);
        for worker in [removed, other_rank, other_worker] {
            index
                .apply_event(store_event(
                    worker.worker_id,
                    worker.dp_rank,
                    0,
                    None,
                    &[11, 12],
                    &[101, 102],
                ))
                .unwrap();
        }

        let batch = remove_event(
            1,
            1,
            0,
            vec![
                ExternalSequenceBlockHash(999),
                ExternalSequenceBlockHash(101),
                ExternalSequenceBlockHash(101),
                ExternalSequenceBlockHash(102),
            ],
        );
        index.apply_event(batch.clone()).unwrap();
        index.apply_event(batch).unwrap();
        index
            .apply_event(remove_event(99, 2, 0, vec![ExternalSequenceBlockHash(101)]))
            .unwrap();

        let continuations = [removed, other_rank, other_worker]
            .into_iter()
            .map(|worker| (worker, LowerTierContinuation::from_root(0)))
            .collect::<FxHashMap<_, _>>();
        let hits = index.query_contiguous_hits(&local_hashes(&[11, 12]), &continuations);
        assert_eq!(hits.get(&removed), Some(&0));
        assert_eq!(hits.get(&other_rank), Some(&2));
        assert_eq!(hits.get(&other_worker), Some(&2));
        assert!(index.dump_events().iter().all(|event| {
            event.worker_id != removed.worker_id || event.event.dp_rank != removed.dp_rank
        }));
    }

    #[test]
    fn remove_stops_contiguous_walk_at_missing_edge() {
        let mut index = TestLowerTierIndex::new();
        index
            .apply_event(store_event(
                17,
                0,
                0,
                Some(900),
                &[71, 72, 73],
                &[701, 702, 703],
            ))
            .unwrap();

        index
            .apply_event(remove_event(17, 1, 0, vec![ExternalSequenceBlockHash(702)]))
            .unwrap();

        let query = local_hashes(&[71, 72, 73]);
        let mut continuations = FxHashMap::default();
        continuations.insert(
            WorkerWithDpRank::new(17, 0),
            LowerTierContinuation::new(0, ExternalSequenceBlockHash(900)),
        );

        let hits = index.query_contiguous_hits(&query, &continuations);
        assert_eq!(hits.get(&WorkerWithDpRank::new(17, 0)), Some(&1));
    }

    #[test]
    fn exhausted_sequence_returns_zero() {
        let mut index = TestLowerTierIndex::new();
        index
            .apply_event(store_event(23, 0, 0, Some(1100), &[91], &[901]))
            .unwrap();

        let worker = WorkerWithDpRank::new(23, 0);
        for query in [local_hashes(&[91]), Vec::new()] {
            let continuation =
                LowerTierContinuation::new(query.len(), ExternalSequenceBlockHash(1100));
            let continuations = FxHashMap::from_iter([(worker, continuation)]);
            let details = index.query_match_details(&query, &continuations);
            assert_eq!(details.hits.get(&worker), Some(&0));
            assert_eq!(details.next_continuations.get(&worker), Some(&continuation));
        }
    }

    #[test]
    fn cleared_event_only_removes_target_dp_rank() {
        let mut index = TestLowerTierIndex::new();
        index
            .apply_event(store_event(29, 0, 0, Some(1200), &[101], &[1001]))
            .unwrap();
        index
            .apply_event(store_event(29, 1, 1, Some(2200), &[201], &[2001]))
            .unwrap();
        index
            .apply_event(router_event(29, 2, 0, KvCacheEventData::Cleared))
            .unwrap();

        let mut continuations = FxHashMap::default();
        continuations.insert(
            WorkerWithDpRank::new(29, 0),
            LowerTierContinuation::new(0, ExternalSequenceBlockHash(1200)),
        );
        continuations.insert(
            WorkerWithDpRank::new(29, 1),
            LowerTierContinuation::new(0, ExternalSequenceBlockHash(2200)),
        );

        let cleared_hits = index.query_contiguous_hits(&local_hashes(&[101]), &continuations);
        assert_eq!(cleared_hits.get(&WorkerWithDpRank::new(29, 0)), Some(&0));
        let sibling_hits = index.query_contiguous_hits(&local_hashes(&[201]), &continuations);
        assert_eq!(sibling_hits.get(&WorkerWithDpRank::new(29, 1)), Some(&1));
    }

    #[test]
    fn remove_worker_drops_all_ranks() {
        let mut index = TestLowerTierIndex::new();
        index
            .apply_event(store_event(41, 0, 0, Some(3000), &[1], &[301]))
            .unwrap();
        index
            .apply_event(store_event(41, 1, 1, Some(4000), &[1], &[401]))
            .unwrap();

        let mut continuations = FxHashMap::default();
        continuations.insert(
            WorkerWithDpRank::new(41, 0),
            LowerTierContinuation::new(0, ExternalSequenceBlockHash(3000)),
        );
        continuations.insert(
            WorkerWithDpRank::new(41, 1),
            LowerTierContinuation::new(0, ExternalSequenceBlockHash(4000)),
        );

        let before = index.query_contiguous_hits(&local_hashes(&[1]), &continuations);
        assert_eq!(before.get(&WorkerWithDpRank::new(41, 0)), Some(&1));
        assert_eq!(before.get(&WorkerWithDpRank::new(41, 1)), Some(&1));
        index.remove_worker(41);

        let hits = index.query_contiguous_hits(&local_hashes(&[1]), &continuations);
        assert_eq!(hits.get(&WorkerWithDpRank::new(41, 0)), Some(&0));
        assert_eq!(hits.get(&WorkerWithDpRank::new(41, 1)), Some(&0));
    }

    #[test]
    fn removing_parent_block_keeps_child_continuation_edge() {
        let mut index = TestLowerTierIndex::new();
        index
            .apply_event(store_event(
                31,
                0,
                0,
                Some(1300),
                &[111, 112],
                &[1101, 1102],
            ))
            .unwrap();

        index
            .apply_event(remove_event(
                31,
                1,
                0,
                vec![ExternalSequenceBlockHash(1101)],
            ))
            .unwrap();

        let root_query = local_hashes(&[111, 112]);
        let mut root_continuations = FxHashMap::default();
        root_continuations.insert(
            WorkerWithDpRank::new(31, 0),
            LowerTierContinuation::new(0, ExternalSequenceBlockHash(1300)),
        );
        let root_hits = index.query_contiguous_hits(&root_query, &root_continuations);
        assert_eq!(root_hits.get(&WorkerWithDpRank::new(31, 0)), Some(&0));

        let child_query = local_hashes(&[111, 112]);
        let mut child_continuations = FxHashMap::default();
        child_continuations.insert(
            WorkerWithDpRank::new(31, 0),
            LowerTierContinuation::new(1, ExternalSequenceBlockHash(1101)),
        );
        let child_hits = index.query_contiguous_hits(&child_query, &child_continuations);
        assert_eq!(child_hits.get(&WorkerWithDpRank::new(31, 0)), Some(&1));
    }

    #[test]
    fn conflicting_transition_insert_is_ignored() {
        let mut index = TestLowerTierIndex::new();
        index
            .apply_event(store_event(37, 0, 0, Some(1400), &[121], &[1201]))
            .unwrap();
        index
            .apply_event(store_event(37, 0, 1, Some(1400), &[121], &[1202]))
            .unwrap();

        let query = local_hashes(&[121]);
        let mut continuations = FxHashMap::default();
        continuations.insert(
            WorkerWithDpRank::new(37, 0),
            LowerTierContinuation::new(0, ExternalSequenceBlockHash(1400)),
        );

        let hits = index.query_contiguous_hits(&query, &continuations);
        assert_eq!(hits.get(&WorkerWithDpRank::new(37, 0)), Some(&1));
    }

    #[test]
    fn conflicting_child_hash_mapping_is_ignored() {
        let mut index = TestLowerTierIndex::new();
        index
            .apply_event(store_event(47, 0, 0, Some(1500), &[131], &[1301]))
            .unwrap();
        index
            .apply_event(store_event(47, 0, 1, Some(2500), &[231], &[1301]))
            .unwrap();

        let mut original_continuations = FxHashMap::default();
        original_continuations.insert(
            WorkerWithDpRank::new(47, 0),
            LowerTierContinuation::new(0, ExternalSequenceBlockHash(1500)),
        );
        let original_hits =
            index.query_contiguous_hits(&local_hashes(&[131]), &original_continuations);
        assert_eq!(original_hits.get(&WorkerWithDpRank::new(47, 0)), Some(&1));

        let mut conflicting_continuations = FxHashMap::default();
        conflicting_continuations.insert(
            WorkerWithDpRank::new(47, 0),
            LowerTierContinuation::new(0, ExternalSequenceBlockHash(2500)),
        );
        let conflicting_hits =
            index.query_contiguous_hits(&local_hashes(&[231]), &conflicting_continuations);
        assert_eq!(
            conflicting_hits.get(&WorkerWithDpRank::new(47, 0)),
            Some(&0)
        );
    }

    // --- Tests targeting optimization edge cases ---

    /// Single-worker fast path where the worker doesn't own the edge.
    #[test]
    fn single_worker_fast_path_no_match() {
        let mut index = TestLowerTierIndex::new();
        // Worker 50 owns the chain, but we query with worker 51.
        index
            .apply_event(store_event(50, 0, 0, None, &[1, 2], &[101, 102]))
            .unwrap();

        let mut continuations = FxHashMap::default();
        continuations.insert(
            WorkerWithDpRank::new(51, 0),
            LowerTierContinuation::from_root(0),
        );

        let hits = index.query_contiguous_hits(&local_hashes(&[1, 2]), &continuations);
        assert_eq!(hits.get(&WorkerWithDpRank::new(51, 0)), Some(&0));
    }

    /// Single-worker partial match: worker owns the first two edges but the
    /// third edge doesn't exist, testing early termination in the scalar loop.
    #[test]
    fn single_worker_fast_path_partial_match() {
        let mut index = TestLowerTierIndex::new();
        index
            .apply_event(store_event(52, 0, 0, None, &[1, 2], &[101, 102]))
            .unwrap();

        let mut continuations = FxHashMap::default();
        continuations.insert(
            WorkerWithDpRank::new(52, 0),
            LowerTierContinuation::from_root(0),
        );

        let details = index.query_match_details(&local_hashes(&[1, 2, 3]), &continuations);
        assert_eq!(details.hits.get(&WorkerWithDpRank::new(52, 0)), Some(&2));
        assert_eq!(
            details
                .next_continuations
                .get(&WorkerWithDpRank::new(52, 0)),
            Some(&LowerTierContinuation::new(
                2,
                ExternalSequenceBlockHash(102),
            )),
        );
    }

    /// Multiple workers share an edge (Multi variant), but only a subset are
    /// active. Tests the min-side iteration path.
    #[test]
    fn multi_edge_subset_of_owners_active() {
        let mut index = TestLowerTierIndex::new();
        // Workers 70, 71, 72 all own the same chain.
        index
            .apply_event(store_event(70, 0, 0, None, &[1, 2], &[101, 102]))
            .unwrap();
        index
            .apply_event(store_event(71, 0, 1, None, &[1, 2], &[101, 102]))
            .unwrap();
        index
            .apply_event(store_event(72, 0, 2, None, &[1, 2], &[101, 102]))
            .unwrap();

        // Query with only workers 70 and 71 (active < owners wouldn't apply
        // here since counts are close, but the Multi branch is exercised).
        let mut continuations = FxHashMap::default();
        continuations.insert(
            WorkerWithDpRank::new(70, 0),
            LowerTierContinuation::from_root(0),
        );
        continuations.insert(
            WorkerWithDpRank::new(71, 0),
            LowerTierContinuation::from_root(0),
        );

        let details = index.query_match_details(&local_hashes(&[1, 2]), &continuations);
        assert_eq!(details.hits.get(&WorkerWithDpRank::new(70, 0)), Some(&2));
        assert_eq!(details.hits.get(&WorkerWithDpRank::new(71, 0)), Some(&2));
    }

    /// Multi-worker walk where one worker drops off mid-sequence, causing the
    /// set to shrink to 1 and triggering the mid-loop scalar fast path.
    #[test]
    fn multi_to_single_worker_transition_mid_walk() {
        let mut index = TestLowerTierIndex::new();
        // Worker 80 owns [1,2,3,4], worker 81 owns only [1,2].
        index
            .apply_event(store_event(
                80,
                0,
                0,
                None,
                &[1, 2, 3, 4],
                &[101, 102, 103, 104],
            ))
            .unwrap();
        index
            .apply_event(store_event(81, 0, 1, None, &[1, 2], &[101, 102]))
            .unwrap();

        let mut continuations = FxHashMap::default();
        continuations.insert(
            WorkerWithDpRank::new(80, 0),
            LowerTierContinuation::from_root(0),
        );
        continuations.insert(
            WorkerWithDpRank::new(81, 0),
            LowerTierContinuation::from_root(0),
        );

        let details = index.query_match_details(&local_hashes(&[1, 2, 3, 4]), &continuations);
        assert_eq!(details.hits.get(&WorkerWithDpRank::new(80, 0)), Some(&4));
        assert_eq!(details.hits.get(&WorkerWithDpRank::new(81, 0)), Some(&2));
        assert_eq!(
            details
                .next_continuations
                .get(&WorkerWithDpRank::new(80, 0)),
            Some(&LowerTierContinuation::new(
                4,
                ExternalSequenceBlockHash(104),
            )),
        );
        assert_eq!(
            details
                .next_continuations
                .get(&WorkerWithDpRank::new(81, 0)),
            Some(&LowerTierContinuation::new(
                2,
                ExternalSequenceBlockHash(102),
            )),
        );
    }

    /// All active workers drop off at the same position because none of them
    /// own the edge (Single variant, owner not in active set).
    #[test]
    fn single_edge_no_active_worker_owns_it() {
        let mut index = TestLowerTierIndex::new();
        index
            .apply_event(store_event(90, 0, 0, None, &[1, 2], &[101, 102]))
            .unwrap();

        let mut continuations = FxHashMap::default();
        continuations.insert(
            WorkerWithDpRank::new(91, 0),
            LowerTierContinuation::from_root(0),
        );
        continuations.insert(
            WorkerWithDpRank::new(92, 0),
            LowerTierContinuation::from_root(0),
        );

        let details = index.query_match_details(&local_hashes(&[1, 2]), &continuations);
        assert_eq!(details.hits.get(&WorkerWithDpRank::new(91, 0)), Some(&0));
        assert_eq!(details.hits.get(&WorkerWithDpRank::new(92, 0)), Some(&0));
    }

    // --- dump_events tests ---

    /// Helper: replay dumped events into a fresh indexer and return it.
    fn replay_dump(events: Vec<crate::prelude::RouterEvent>) -> TestLowerTierIndex {
        let mut fresh = TestLowerTierIndex::new();
        for event in events {
            fresh.apply_event(event).unwrap();
        }
        fresh
    }

    #[test]
    fn dump_round_trip_multiple_workers() {
        let mut index = TestLowerTierIndex::new();
        index
            .apply_event(store_event(1, 0, 0, None, &[11, 12], &[101, 102]))
            .unwrap();
        index
            .apply_event(store_event(2, 0, 1, Some(500), &[21, 22], &[201, 202]))
            .unwrap();

        let events = index.dump_events();
        assert_eq!(events.len(), 4);

        let restored = replay_dump(events);

        // Worker 1: root chain
        let mut c1 = FxHashMap::default();
        c1.insert(
            WorkerWithDpRank::new(1, 0),
            LowerTierContinuation::from_root(0),
        );
        assert_eq!(
            index.query_contiguous_hits(&local_hashes(&[11, 12]), &c1),
            restored.query_contiguous_hits(&local_hashes(&[11, 12]), &c1),
        );

        // Worker 2: non-root chain
        let mut c2 = FxHashMap::default();
        c2.insert(
            WorkerWithDpRank::new(2, 0),
            LowerTierContinuation::new(0, ExternalSequenceBlockHash(500)),
        );
        assert_eq!(
            index.query_contiguous_hits(&local_hashes(&[21, 22]), &c2),
            restored.query_contiguous_hits(&local_hashes(&[21, 22]), &c2),
        );
    }

    #[test]
    fn dump_after_removal_excludes_removed_blocks() {
        let mut index = TestLowerTierIndex::new();
        index
            .apply_event(store_event(
                5,
                0,
                0,
                Some(800),
                &[31, 32, 33],
                &[301, 302, 303],
            ))
            .unwrap();

        // Remove the middle block.
        index
            .apply_event(remove_event(5, 1, 0, vec![ExternalSequenceBlockHash(302)]))
            .unwrap();

        let events = index.dump_events();
        // Only 2 blocks remain (301 and 303).
        assert_eq!(events.len(), 2);

        let restored = replay_dump(events);

        let mut continuations = FxHashMap::default();
        continuations.insert(
            WorkerWithDpRank::new(5, 0),
            LowerTierContinuation::new(0, ExternalSequenceBlockHash(800)),
        );

        // Original and restored should give the same result: only 1 hit
        // (block 301 matches, 302 is gone so the chain breaks).
        assert_eq!(
            index.query_contiguous_hits(&local_hashes(&[31, 32, 33]), &continuations),
            restored.query_contiguous_hits(&local_hashes(&[31, 32, 33]), &continuations),
        );
    }

    #[test]
    fn dump_round_trip_multiple_dp_ranks() {
        let mut index = TestLowerTierIndex::new();
        index
            .apply_event(store_event(10, 0, 0, None, &[1, 2], &[101, 102]))
            .unwrap();
        index
            .apply_event(store_event(10, 1, 1, None, &[3, 4], &[301, 302]))
            .unwrap();

        let events = index.dump_events();
        assert_eq!(events.len(), 4);

        let restored = replay_dump(events);

        // Verify dp_rank=0 chain
        let mut c0 = FxHashMap::default();
        c0.insert(
            WorkerWithDpRank::new(10, 0),
            LowerTierContinuation::from_root(0),
        );
        assert_eq!(
            index.query_contiguous_hits(&local_hashes(&[1, 2]), &c0),
            restored.query_contiguous_hits(&local_hashes(&[1, 2]), &c0),
        );

        // Verify dp_rank=1 chain
        let mut c1 = FxHashMap::default();
        c1.insert(
            WorkerWithDpRank::new(10, 1),
            LowerTierContinuation::from_root(0),
        );
        assert_eq!(
            index.query_contiguous_hits(&local_hashes(&[3, 4]), &c1),
            restored.query_contiguous_hits(&local_hashes(&[3, 4]), &c1),
        );
    }

    #[tokio::test]
    async fn thread_pool_dump_events_round_trip() {
        let index = ThreadPoolIndexer::new(LowerTierIndexer::new(), 2, 1);
        let worker = WorkerWithDpRank::new(7, 0);

        index
            .apply_event(store_event(7, 0, 0, None, &[11, 12, 13], &[101, 102, 103]))
            .await;

        let events = index.dump_events().await.unwrap();
        assert_eq!(events.len(), 3);

        // Replay into a fresh ThreadPoolIndexer.
        let restored = ThreadPoolIndexer::new(LowerTierIndexer::new(), 2, 1);
        for event in events {
            restored.apply_event(event).await;
        }
        let _ = restored.dump_events().await.unwrap();

        let mut continuations = FxHashMap::default();
        continuations.insert(worker, LowerTierContinuation::from_root(0));

        let original = index
            .backend()
            .query_contiguous_hits(&local_hashes(&[11, 12, 13]), &continuations);
        let replayed = restored
            .backend()
            .query_contiguous_hits(&local_hashes(&[11, 12, 13]), &continuations);
        assert_eq!(original, replayed);
        assert_eq!(replayed.get(&worker), Some(&3));
    }

    /// A seeded run of stores, removals, resets and queries over a few shared edges, with many
    /// owners per edge and both domains, as one canonical string per step. `workers` workers
    /// with `ranks` ranks each store blocks, beside three cache owners.
    fn random_lower_tier_run(seed: u64, workers: u64, ranks: u64) -> Vec<String> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        let owner = |n: u8| {
            CacheOwnerId::new(
                cache_owner_id().pool(),
                StableDpSlotId::new([n; 16], IdentitySource::Explicit),
            )
        };
        let owners = [owner(1), owner(2), owner(3)];
        // The third cache owner projects to a worker that stores no blocks of its own.
        let projected = [
            WorkerWithDpRank::new(1, 0),
            WorkerWithDpRank::new(2, 0),
            WorkerWithDpRank::new(workers + 1, 0),
        ];
        let snapshot = Arc::new(ResidencyRoutingSnapshot::new(
            ResidencyProjection::new([
                (owners[0], projected[0]),
                (owners[1], projected[1]),
                (owners[2], projected[2]),
            ])
            .unwrap(),
            owners[..2].iter().map(|&owner| {
                (
                    owner,
                    RouterHintSourceMetadata {
                        source_control_endpoint: "tcp://owner:1".to_string(),
                        worker_type: "prefill".to_string(),
                        topology_domains: Default::default(),
                    },
                    None,
                )
            }),
        ));
        // A block's sequence hash follows from its parent and local hash, except for the
        // conflicting stores that `next(16) == 0` makes.
        let child = |parent: u64, local: u64| {
            (parent ^ local.wrapping_mul(0xC2B2_AE3D_27D4_EB4F)).wrapping_mul(0x9E37_79B9) | 1
        };
        let mut index = TestLowerTierIndex::new();
        let mut held: Vec<u64> = Vec::new();
        let mut out = Vec::new();
        for step in 0..300u64 {
            let event = match next(10) {
                0..=4 => {
                    let mut parent = if held.is_empty() || next(3) == 0 {
                        None
                    } else {
                        Some(held[next(held.len() as u64) as usize])
                    };
                    let mut locals = Vec::new();
                    let mut externals = Vec::new();
                    let start = parent;
                    for _ in 0..1 + next(5) {
                        let local = 1 + next(4);
                        let external = if next(16) == 0 {
                            next(1 << 40) | 1
                        } else {
                            child(parent.unwrap_or(0), local)
                        };
                        locals.push(local);
                        externals.push(external);
                        held.push(external);
                        parent = Some(external);
                    }
                    let data = KvCacheEventData::Stored(KvCacheStoreData {
                        parent_hash: start.map(ExternalSequenceBlockHash),
                        start_position: None,
                        blocks: stored_blocks_with_sequence_hashes(
                            &local_hashes(&locals),
                            &externals,
                        ),
                    });
                    Some((data, next(workers + 3)))
                }
                5 | 6 if !held.is_empty() => {
                    let hashes = (0..1 + next(3))
                        .map(|_| ExternalSequenceBlockHash(held[next(held.len() as u64) as usize]))
                        .collect();
                    Some((
                        KvCacheEventData::Removed(crate::prelude::KvCacheRemoveData {
                            block_hashes: hashes,
                        }),
                        next(workers + 3),
                    ))
                }
                7 if next(4) == 0 => Some((KvCacheEventData::Cleared, next(workers + 3))),
                8 if next(8) == 0 => {
                    let worker = 1 + next(workers);
                    if ranks > 1 && next(2) == 0 {
                        let rank = next(ranks) as u32;
                        index.inline.index.remove_worker_dp_rank(
                            &mut index.inline.worker_blocks,
                            worker,
                            rank,
                        );
                        out.push(format!("{step} remove {worker} rank {rank}"));
                    } else {
                        index.remove_worker(worker);
                        out.push(format!("{step} remove {worker}"));
                    }
                    None
                }
                _ => None,
            };
            if let Some((data, who)) = event {
                let event = crate::prelude::KvCacheEvent {
                    event_id: step,
                    dp_rank: if who < workers { next(ranks) as u32 } else { 0 },
                    data,
                };
                // `who` below `workers` names worker `1 + who`; the rest name the cache owners,
                // which worker 1 sends.
                let event = if who < workers {
                    RouterEvent::with_residency_domain(
                        1 + who,
                        event,
                        StorageTier::HostPinned,
                        ResidencyDomain::Worker,
                    )
                } else {
                    RouterEvent::with_cache_owner(
                        1,
                        event,
                        StorageTier::HostPinned,
                        owners[(who - workers) as usize],
                    )
                };
                out.push(format!("{step} apply {:?}", index.apply_event(event)));
            }

            let query: Vec<u64> = (0..1 + next(8)).map(|_| 1 + next(4)).collect();
            let mut continuations = FxHashMap::default();
            for worker in 1..=workers + 1 {
                for rank in 0..ranks {
                    if next(3) != 0 {
                        continuations.insert(
                            WorkerWithDpRank::new(worker, rank as u32),
                            LowerTierContinuation::from_root(0),
                        );
                    }
                }
            }
            let details = index.index().query_match_details_with_options_and_snapshot(
                &local_hashes(&query),
                &continuations,
                next(2) == 0,
                &snapshot,
            );
            let mut hits: Vec<_> = details.hits.iter().collect();
            hits.sort();
            let mut nexts: Vec<_> = details
                .next_continuations
                .iter()
                .map(|(worker, c)| (*worker, c.start_pos, c.last_matched_hash))
                .collect();
            nexts.sort();
            out.push(format!(
                "{step} query {query:?} hits {hits:?} next {nexts:?}"
            ));
            if let Some(extensions) = details.kv_transfer_extensions {
                let mut prefixes: Vec<_> = extensions
                    .owner_prefix_blocks
                    .iter()
                    .map(|(source, blocks)| format!("{source:?}={blocks}"))
                    .collect();
                prefixes.sort();
                let mut intervals: Vec<_> = extensions
                    .source_intervals
                    .iter()
                    .map(|interval| format!("{interval:?}"))
                    .collect();
                intervals.sort();
                out.push(format!(
                    "{step} extensions {:?} {prefixes:?} {intervals:?}",
                    extensions.block_hashes
                ));
            }
            let mut roots = index
                .index()
                .root_workers(LocalBlockHash(query[0]), snapshot.projection());
            roots.sort();
            out.push(format!("{step} roots {roots:?}"));

            let mut blocks: Vec<_> =
                LowerTierIndexer::worker_block_counts(&index.inline.worker_blocks)
                    .into_iter()
                    .collect();
            blocks.sort();
            let owner_blocks = index
                .index()
                .cache_owner_block_counts(Arc::clone(&snapshot));
            let owner_blocks: Vec<_> = projected
                .iter()
                .map(|&worker| owner_blocks.get(worker))
                .collect();
            out.push(format!("{step} blocks {blocks:?} owners {owner_blocks:?}"));
        }
        let mut dump: Vec<String> = index
            .dump_events()
            .iter()
            .map(|event| {
                format!(
                    "{} {} {:?} {:?}",
                    event.worker_id, event.event.dp_rank, event.state_source, event.event.data
                )
            })
            .collect();
        dump.sort();
        out.extend(dump);
        out
    }

    /// The Rust and Rattle (`rattle-lower-tier`) builds of this index must give these runs the
    /// same results, so both check them against one digest. A change to the index's behavior
    /// changes the digest: check that the change is intended, then update it.
    #[test]
    fn random_lower_tier_runs_match_digest() {
        let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
        let runs = (1..=32)
            .map(|seed| (seed, 8, 1))
            .chain((33..=40).map(|seed| (seed, 48, 2)));
        for (seed, workers, ranks) in runs {
            for line in random_lower_tier_run(seed, workers, ranks) {
                for byte in line.bytes().chain([b'\n']) {
                    digest = (digest ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
        assert_eq!(digest, 0x3badb43e19c6ca87, "digest {digest:#x}");
    }

    /// Times event application and queries on a fleet-sized lower tier: 1,000 workers whose
    /// chains branch off a few shared prefixes, as on Mooncake. Run it in release, once per
    /// backend: `cargo test --release -p dynamo-kv-indexer [--features rattle-lower-tier] --lib
    /// lower_tier_timing -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing, not a check"]
    fn lower_tier_timing() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        let child = |parent: u64, local: u64| {
            (parent ^ local.wrapping_mul(0xC2B2_AE3D_27D4_EB4F)).wrapping_mul(0x9E37_79B9) | 1
        };
        // A prompt is one of 32 shared prefixes of 24 blocks, then its own 8 to 64 blocks.
        let prompts: Vec<Vec<u64>> = (0..4096)
            .map(|_| {
                let prefix = next(32);
                let mut locals: Vec<u64> = (0..24).map(|i| prefix * 1000 + i + 1).collect();
                locals.extend((0..8 + next(56)).map(|_| 1_000_000 + next(1 << 30)));
                locals
            })
            .collect();
        let chain = |locals: &[u64]| {
            let mut parent = 0;
            locals
                .iter()
                .map(|&local| {
                    parent = child(parent, local);
                    parent
                })
                .collect::<Vec<u64>>()
        };
        let mut events = Vec::new();
        let mut held: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 1000];
        for step in 0..60_000u64 {
            let worker = next(1000) as usize;
            if held[worker].len() > 12 {
                let (prompt, from) = held[worker].remove(0);
                let hashes = chain(&prompts[prompt])[from..]
                    .iter()
                    .map(|&hash| ExternalSequenceBlockHash(hash))
                    .collect();
                events.push(remove_event(worker as u64, step, 0, hashes));
                continue;
            }
            let prompt = next(prompts.len() as u64) as usize;
            let locals = &prompts[prompt];
            let externals = chain(locals);
            events.push(store_event(
                worker as u64,
                0,
                step,
                None,
                locals,
                &externals,
            ));
            held[worker].push((prompt, 0));
        }

        let mut index = TestLowerTierIndex::new();
        let blocks: usize = events
            .iter()
            .map(|event| match &event.event.data {
                KvCacheEventData::Stored(data) => data.blocks.len(),
                KvCacheEventData::Removed(data) => data.block_hashes.len(),
                KvCacheEventData::Cleared => 0,
            })
            .sum();
        let start = std::time::Instant::now();
        for event in events {
            index.apply_event(event).unwrap();
        }
        let apply = start.elapsed();

        let snapshot = ResidencyRoutingSnapshot::default();
        let queries: Vec<Vec<LocalBlockHash>> = (0..4000)
            .map(|_| local_hashes(&prompts[next(prompts.len() as u64) as usize]))
            .collect();
        let continuations: FxHashMap<WorkerWithDpRank, LowerTierContinuation> =
            FxHashMap::default();
        let mut hits = 0usize;
        let start = std::time::Instant::now();
        for query in &queries {
            let mut continuations = continuations.clone();
            for worker in index.index().root_workers(query[0], snapshot.projection()) {
                continuations.insert(worker, LowerTierContinuation::from_root(0));
            }
            let details = index.index().query_match_details_with_options_and_snapshot(
                query,
                &continuations,
                false,
                &snapshot,
            );
            hits += details.hits.values().sum::<usize>();
        }
        let query = start.elapsed();
        println!(
            "apply {:.1} ns/block over {blocks} blocks; query {:.1} us each over {} queries, {hits} hits",
            apply.as_nanos() as f64 / blocks as f64,
            query.as_nanos() as f64 / 1e3 / queries.len() as f64,
            queries.len(),
        );
    }
}
