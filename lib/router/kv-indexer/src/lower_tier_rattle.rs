// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The lower tier's edges and owner block indexes, kept by the Rattle crate `lower_tier`
//! (`lib/router/rattle/lower_tier`) in `librattle_kv_indexer.so`.
//!
//! [`RattleEdges`] stands in for the `DashMap` of edges and [`RattleOwned`] for an owner's
//! block index. A read copies an edge's head out under its shard's read lock, so
//! [`RattleEdge`] answers what `EdgeOwnersEntry` does. For an edge with more than two owners
//! it asks Rattle again, by owner id, at the cost the `MultiOwners` sets have in Rust: a
//! lookup per worker it is asked about, and a walk over the exact owners.

use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr::NonNull;

use super::{
    ActiveSources, ExternalSequenceBlockHash, HintSourceSet, IndexedResidencyOwner,
    KvTransferCandidateSource, LocalBlockHash, OwnerId, OwnerSetFingerprint, OwnerView,
    ResidencyOwnerKey, ResidencyRoutingSnapshot, TransitionKey, WorkerSet, WorkerWithDpRank,
};

/// Set in the id of an exact owner, as `lower_tier::EXACT`.
const EXACT: u32 = 0x8000_0000;
/// As many shards as `DashMap` has by default on a large router host.
const SHARDS: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Head {
    child: u64,
    fp: u64,
    count: u32,
    exact: u32,
    a: u32,
    b: u32,
}

mod ffi {
    use super::Head;
    use std::ffi::c_void;

    // A Rattle slice is two C parameters: its address and its length.
    #[link(name = "rattle_kv_indexer")]
    unsafe extern "C" {
        pub fn rattle_lt_edges_new(shards: usize) -> *mut c_void;
        pub fn rattle_lt_edges_free(edges: *mut c_void);
        pub fn rattle_lt_owned_new() -> *mut c_void;
        pub fn rattle_lt_owned_free(owned: *mut c_void);
        #[allow(clippy::too_many_arguments)]
        pub fn rattle_lt_store(
            edges: *const c_void,
            owned: *mut c_void,
            owner: u32,
            parent: u64,
            externals: *const u64,
            externals_len: usize,
            locals: *const u64,
            locals_len: usize,
        ) -> usize;
        pub fn rattle_lt_remove(
            edges: *const c_void,
            owned: *mut c_void,
            owner: u32,
            externals: *const u64,
            externals_len: usize,
        );
        pub fn rattle_lt_clear(edges: *const c_void, owned: *mut c_void, owner: u32);
        pub fn rattle_lt_owned_len(owned: *const c_void) -> usize;
        #[allow(clippy::too_many_arguments)]
        pub fn rattle_lt_owned_read(
            owned: *const c_void,
            externals: *mut u64,
            externals_len: usize,
            parents: *mut u64,
            parents_len: usize,
            locals: *mut u64,
            locals_len: usize,
        ) -> usize;
        pub fn rattle_lt_head(
            edges: *const c_void,
            parent: u64,
            local: u64,
            head: *mut Head,
        ) -> bool;
        #[allow(clippy::too_many_arguments)]
        pub fn rattle_lt_has(
            edges: *const c_void,
            parent: u64,
            local: u64,
            ids: *const u32,
            ids_len: usize,
            found: *mut bool,
            found_len: usize,
        ) -> bool;
        pub fn rattle_lt_owners(
            edges: *const c_void,
            parent: u64,
            local: u64,
            exact_only: bool,
            out: *mut u32,
            out_len: usize,
        ) -> usize;
    }
}

/// The id Rattle stores for `owner`.
#[inline]
pub(super) fn tagged(id: OwnerId, owner: IndexedResidencyOwner) -> u32 {
    // `0xFFFF_FFFF` marks an empty slot in Rattle.
    debug_assert!(id.0 < EXACT - 1, "fewer than 2^31 - 1 owners");
    match owner {
        IndexedResidencyOwner::Worker(_) => id.0,
        IndexedResidencyOwner::Exact(_) => id.0 | EXACT,
    }
}

#[inline]
fn untagged(id: u32) -> OwnerId {
    OwnerId(id & !EXACT)
}

/// Tagged owner ids of a grouped walk's active workers or hint sources, carried
/// from the edge that matched them so the next multi-owner edge needs no id lookups.
pub(super) struct ActiveIds<K = WorkerWithDpRank> {
    pairs: Vec<(K, u32)>,
    /// `pairs` holds exactly the active set.
    valid: bool,
}

impl<K> Default for ActiveIds<K> {
    fn default() -> Self {
        Self {
            pairs: Vec::new(),
            valid: false,
        }
    }
}

/// A fetch source's tagged owner id, as the edges store it.
pub(super) type SourceId = u32;

#[derive(Default)]
struct Scratch {
    gone: Vec<KvTransferCandidateSource>,
    externals: Vec<u64>,
    locals: Vec<u64>,
    ids: Vec<u32>,
    found: Vec<bool>,
    owners: Vec<u32>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// Every edge of one lower tier, which all lanes write and all queries read.
pub(super) struct RattleEdges(NonNull<c_void>);

// SAFETY: Rattle's `Edges` puts each shard behind its own lock.
unsafe impl Send for RattleEdges {}
unsafe impl Sync for RattleEdges {}

impl Drop for RattleEdges {
    fn drop(&mut self) {
        unsafe { ffi::rattle_lt_edges_free(self.0.as_ptr()) }
    }
}

impl RattleEdges {
    pub(super) fn new() -> Self {
        let edges = unsafe { ffi::rattle_lt_edges_new(SHARDS) };
        Self(NonNull::new(edges).expect("rattle_lt_edges_new returned null"))
    }

    fn ptr(&self) -> *const c_void {
        self.0.as_ptr()
    }

    #[inline]
    pub(super) fn get(&self, key: &TransitionKey) -> Option<RattleEdge<'_>> {
        let mut head = Head::default();
        let found = unsafe {
            ffi::rattle_lt_head(self.ptr(), key.parent_hash.0, key.local_hash.0, &mut head)
        };
        found.then_some(RattleEdge {
            edges: self,
            parent: key.parent_hash.0,
            local: key.local_hash.0,
            head,
        })
    }

    /// Stores `blocks` for `owner` under `parent`; see `lower_tier::store`.
    pub(super) fn store(
        &self,
        owned: &mut RattleOwned,
        owner: u32,
        parent: ExternalSequenceBlockHash,
        blocks: impl Iterator<Item = (ExternalSequenceBlockHash, LocalBlockHash)>,
    ) {
        SCRATCH.with_borrow_mut(|scratch| {
            scratch.externals.clear();
            scratch.locals.clear();
            for (external, local) in blocks {
                scratch.externals.push(external.0);
                scratch.locals.push(local.0);
            }
            unsafe {
                ffi::rattle_lt_store(
                    self.ptr(),
                    owned.0.as_ptr(),
                    owner,
                    parent.0,
                    scratch.externals.as_ptr(),
                    scratch.externals.len(),
                    scratch.locals.as_ptr(),
                    scratch.locals.len(),
                );
            }
        });
    }

    pub(super) fn remove(
        &self,
        owned: &mut RattleOwned,
        owner: u32,
        block_hashes: &[ExternalSequenceBlockHash],
    ) {
        // `ExternalSequenceBlockHash` is a transparent `u64`.
        unsafe {
            ffi::rattle_lt_remove(
                self.ptr(),
                owned.0.as_ptr(),
                owner,
                block_hashes.as_ptr().cast(),
                block_hashes.len(),
            );
        }
    }

    pub(super) fn clear(&self, owned: &mut RattleOwned, owner: u32) {
        unsafe { ffi::rattle_lt_clear(self.ptr(), owned.0.as_ptr(), owner) }
    }
}

/// One owner's blocks in this tier, each with the edge it hangs on.
pub(super) struct RattleOwned(NonNull<c_void>);

// SAFETY: only the lane that holds an owner's state writes it, through `&mut`.
unsafe impl Send for RattleOwned {}
unsafe impl Sync for RattleOwned {}

impl Default for RattleOwned {
    fn default() -> Self {
        let owned = unsafe { ffi::rattle_lt_owned_new() };
        Self(NonNull::new(owned).expect("rattle_lt_owned_new returned null"))
    }
}

impl Drop for RattleOwned {
    fn drop(&mut self) {
        unsafe { ffi::rattle_lt_owned_free(self.0.as_ptr()) }
    }
}

impl RattleOwned {
    pub(super) fn len(&self) -> usize {
        unsafe { ffi::rattle_lt_owned_len(self.0.as_ptr()) }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Each block with the edge it hangs on.
    pub(super) fn entries(&self) -> Vec<(ExternalSequenceBlockHash, TransitionKey)> {
        let mut externals = vec![0u64; self.len()];
        let mut parents = vec![0u64; externals.len()];
        let mut locals = vec![0u64; externals.len()];
        let n = unsafe {
            ffi::rattle_lt_owned_read(
                self.0.as_ptr(),
                externals.as_mut_ptr(),
                externals.len(),
                parents.as_mut_ptr(),
                parents.len(),
                locals.as_mut_ptr(),
                locals.len(),
            )
        };
        debug_assert_eq!(n, externals.len());
        externals
            .into_iter()
            .zip(parents)
            .zip(locals)
            .map(|((external, parent), local)| {
                (
                    ExternalSequenceBlockHash(external),
                    TransitionKey {
                        parent_hash: ExternalSequenceBlockHash(parent),
                        local_hash: LocalBlockHash(local),
                    },
                )
            })
            .collect()
    }
}

/// One edge as a query read it: its head, and where to ask for the rest.
pub(super) struct RattleEdge<'a> {
    edges: &'a RattleEdges,
    parent: u64,
    local: u64,
    head: Head,
}

impl RattleEdge<'_> {
    #[inline]
    fn small(&self) -> Option<[u32; 2]> {
        (self.head.count <= 2).then_some([self.head.a, self.head.b])
    }

    #[inline]
    fn small_len(&self) -> usize {
        self.head.count as usize
    }

    #[inline]
    pub(super) fn child_hash(&self) -> ExternalSequenceBlockHash {
        ExternalSequenceBlockHash(self.head.child)
    }

    #[inline]
    pub(super) fn owner_set(&self) -> OwnerSetFingerprint {
        match self.head.count {
            1 => OwnerSetFingerprint::Single(untagged(self.head.a)),
            2 => {
                let (a, b) = (untagged(self.head.a), untagged(self.head.b));
                OwnerSetFingerprint::Pair(if a.0 < b.0 { [a, b] } else { [b, a] })
            }
            count => OwnerSetFingerprint::Multi(
                (count - self.head.exact) as usize,
                self.head.exact as usize,
                self.head.fp,
            ),
        }
    }

    #[inline]
    pub(super) fn single_owner(&self) -> Option<OwnerId> {
        (self.head.count == 1).then(|| untagged(self.head.a))
    }

    /// Whether each of `ids` holds the edge, into `found`.
    fn has(&self, ids: &[u32], found: &mut Vec<bool>) {
        found.clear();
        found.resize(ids.len(), false);
        unsafe {
            ffi::rattle_lt_has(
                self.edges.ptr(),
                self.parent,
                self.local,
                ids.as_ptr(),
                ids.len(),
                found.as_mut_ptr(),
                found.len(),
            );
        }
    }

    fn has_one(&self, id: u32) -> bool {
        let mut found = false;
        unsafe {
            ffi::rattle_lt_has(
                self.edges.ptr(),
                self.parent,
                self.local,
                &id,
                1,
                &mut found,
                1,
            );
        }
        found
    }

    /// The owners, or just the exact ones, into `out`.
    fn owners(&self, exact_only: bool, out: &mut Vec<u32>) {
        out.clear();
        let mut wanted = if exact_only {
            self.head.exact as usize
        } else {
            self.head.count as usize
        };
        loop {
            out.resize(wanted, 0);
            let n = unsafe {
                ffi::rattle_lt_owners(
                    self.edges.ptr(),
                    self.parent,
                    self.local,
                    exact_only,
                    out.as_mut_ptr(),
                    out.len(),
                )
            };
            // A lane may have added owners since the head was read.
            if n <= out.len() {
                out.truncate(n);
                return;
            }
            wanted = n;
        }
    }

    /// `id` is `worker`'s id in the query's owner snapshot, if it has one.
    pub(super) fn contains_worker(
        &self,
        worker: &WorkerWithDpRank,
        id: Option<OwnerId>,
        view: OwnerView<'_>,
    ) -> bool {
        if let Some(small) = self.small() {
            return small[..self.small_len()]
                .iter()
                .any(|&id| view.project(untagged(id)).as_ref() == Some(worker));
        }
        if let Some(id) = id
            && self.has_one(id.0)
        {
            return true;
        }
        if self.head.exact == 0 {
            return false;
        }
        SCRATCH.with_borrow_mut(|scratch| {
            self.owners(true, &mut scratch.owners);
            scratch.owners.iter().any(|&id| {
                view.exact(untagged(id))
                    .and_then(|key| view.projection.project_key(key))
                    .as_ref()
                    == Some(worker)
            })
        })
    }

    /// Whether `worker` itself, not a cache owner projected to it, holds the edge.
    /// `id` is `owner`'s id in the query's owner snapshot, if it has one.
    pub(super) fn contains_exact_owner(
        &self,
        _owner: ResidencyOwnerKey,
        id: Option<OwnerId>,
    ) -> bool {
        let Some(id) = id else {
            return false;
        };
        if let Some(small) = self.small() {
            return small[..self.small_len()]
                .iter()
                .any(|&owner| untagged(owner) == id);
        }
        self.has_one(id.0 | EXACT)
    }

    pub(super) fn collect_workers(&self, view: OwnerView<'_>) -> Vec<WorkerWithDpRank> {
        if let Some(small) = self.small() {
            let first = view.project(untagged(small[0]));
            if self.small_len() == 1 {
                return first.into_iter().collect();
            }
            let second = view.project(untagged(small[1]));
            return match (first, second) {
                (Some(first), Some(second)) if first != second => vec![first, second],
                (Some(worker), _) | (_, Some(worker)) => vec![worker],
                (None, None) => Vec::new(),
            };
        }
        SCRATCH.with_borrow_mut(|scratch| {
            self.owners(false, &mut scratch.owners);
            // Each worker is one owner, so only cache owners' projections can repeat a worker.
            let mut workers: Vec<WorkerWithDpRank> = scratch
                .owners
                .iter()
                .filter(|&&id| id & EXACT == 0)
                .filter_map(|&id| match view.owner(untagged(id)) {
                    Some(IndexedResidencyOwner::Worker(worker)) => Some(worker),
                    _ => None,
                })
                .collect();
            if view.projection.is_empty() || !scratch.owners.iter().any(|&id| id & EXACT != 0) {
                return workers;
            }
            let mut seen: WorkerSet = workers.iter().copied().collect();
            for &id in scratch.owners.iter().filter(|&&id| id & EXACT != 0) {
                if let Some(worker) = view
                    .exact(untagged(id))
                    .and_then(|key| view.projection.project_key(key))
                    && seen.insert(worker)
                {
                    workers.push(worker);
                }
            }
            workers
        })
    }

    pub(super) fn collect_matching_workers(
        &self,
        view: OwnerView<'_>,
        active: &WorkerSet,
        matched: &mut WorkerSet,
        ids: &mut ActiveIds,
    ) {
        let known = ids.valid && ids.pairs.len() == active.len();
        ids.valid = false;
        if let Some(small) = self.small() {
            ids.pairs.clear();
            for &id in &small[..self.small_len()] {
                if let Some(worker) = view.project(untagged(id))
                    && active.contains(&worker)
                    && matched.insert(worker)
                    && id & EXACT == 0
                {
                    ids.pairs.push((worker, id));
                }
            }
            ids.valid = ids.pairs.len() == matched.len();
            return;
        }
        SCRATCH.with_borrow_mut(|scratch| {
            let workers = (self.head.count - self.head.exact) as usize;
            if workers <= active.len() {
                self.owners(false, &mut scratch.owners);
                ids.pairs.clear();
                for &id in &scratch.owners {
                    if id & EXACT == 0
                        && let Some(IndexedResidencyOwner::Worker(worker)) =
                            view.owner(untagged(id))
                        && active.contains(&worker)
                    {
                        matched.insert(worker);
                        ids.pairs.push((worker, id));
                    }
                }
            } else {
                if !known {
                    ids.pairs.clear();
                    ids.pairs.extend(active.iter().filter_map(|&worker| {
                        view.ids
                            .get(&IndexedResidencyOwner::Worker(worker))
                            .map(|id| (worker, id.0))
                    }));
                }
                scratch.ids.clear();
                scratch.ids.extend(ids.pairs.iter().map(|&(_, id)| id));
                self.has(&scratch.ids, &mut scratch.found);
                let mut found = scratch.found.iter();
                ids.pairs.retain(|_| found.next().copied().unwrap_or(false));
                matched.extend(ids.pairs.iter().map(|&(worker, _)| worker));
            }
            if !view.projection.is_empty() && self.head.exact != 0 {
                self.owners(true, &mut scratch.owners);
                matched.extend(
                    scratch
                        .owners
                        .iter()
                        .filter_map(|&id| view.exact(untagged(id)))
                        .filter_map(|key| view.projection.project_key(key))
                        .filter(|worker| active.contains(worker)),
                );
            }
            ids.valid = ids.pairs.len() == matched.len();
        });
    }

    /// Drops the sources not on this edge, passing each with its start to `dropped`.
    pub(super) fn retain_sources(
        &self,
        active: &mut ActiveSources,
        _view: OwnerView<'_>,
        mut dropped: impl FnMut(KvTransferCandidateSource, usize),
    ) {
        if let Some(small) = self.small() {
            let small = &small[..self.small_len()];
            active.retain(|&source, &mut (start, id)| {
                let present = small.contains(&id);
                if !present {
                    dropped(source, start);
                }
                present
            });
            return;
        }
        SCRATCH.with_borrow_mut(|scratch| {
            scratch.ids.clear();
            scratch.ids.extend(active.values().map(|&(_, id)| id));
            self.has(&scratch.ids, &mut scratch.found);
            scratch.gone.clear();
            for ((&source, &(start, _)), &found) in active.iter().zip(&scratch.found) {
                if !found {
                    dropped(source, start);
                    scratch.gone.push(source);
                }
            }
            for source in &scratch.gone {
                active.remove(source);
            }
        });
    }

    pub(super) fn collect_router_hint_sources(
        &self,
        snapshot: &ResidencyRoutingSnapshot,
        view: OwnerView<'_>,
        sources: &mut HintSourceSet,
    ) {
        let mut insert = |id: u32| {
            if let Some(owner) = view.exact(untagged(id))
                && snapshot.has_router_hint_source(owner)
            {
                sources.insert(owner);
            }
        };
        if let Some(small) = self.small() {
            small[..self.small_len()].iter().for_each(|&id| insert(id));
            return;
        }
        SCRATCH.with_borrow_mut(|scratch| {
            self.owners(true, &mut scratch.owners);
            scratch.owners.iter().for_each(|&id| insert(id));
        });
    }

    pub(super) fn visit_transfer_sources(
        &self,
        snapshot: &ResidencyRoutingSnapshot,
        view: OwnerView<'_>,
        mut visit: impl FnMut(KvTransferCandidateSource, SourceId),
    ) {
        let mut insert = |id: u32| match view.owner(untagged(id)) {
            Some(IndexedResidencyOwner::Worker(worker)) => {
                visit(KvTransferCandidateSource::Worker(worker), id);
            }
            Some(IndexedResidencyOwner::Exact(owner)) if snapshot.has_router_hint_source(owner) => {
                visit(KvTransferCandidateSource::CacheOwner(owner), id);
            }
            _ => {}
        };
        if let Some(small) = self.small() {
            small[..self.small_len()].iter().for_each(|&id| insert(id));
            return;
        }
        // `visit` may read another edge, which uses the scratch, so take the owners out of it.
        let owners = SCRATCH.with_borrow_mut(|scratch| {
            self.owners(false, &mut scratch.owners);
            std::mem::take(&mut scratch.owners)
        });
        owners.iter().for_each(|&id| insert(id));
        SCRATCH.with_borrow_mut(|scratch| scratch.owners = owners);
    }

    pub(super) fn collect_matching_router_hint_sources(
        &self,
        view: OwnerView<'_>,
        active: &HintSourceSet,
        matched: &mut HintSourceSet,
        ids: &mut ActiveIds<ResidencyOwnerKey>,
    ) {
        let known = ids.valid && ids.pairs.len() == active.len();
        ids.valid = false;
        if !known {
            ids.pairs.clear();
        }
        if let Some(small) = self.small() {
            ids.pairs.clear();
            for &id in &small[..self.small_len()] {
                if let Some(owner) = view.exact(untagged(id))
                    && active.contains(&owner)
                    && matched.insert(owner)
                {
                    ids.pairs.push((owner, id));
                }
            }
            ids.valid = true;
            return;
        }
        SCRATCH.with_borrow_mut(|scratch| {
            if self.head.exact as usize <= active.len() {
                self.owners(true, &mut scratch.owners);
                ids.pairs.clear();
                for &id in &scratch.owners {
                    if let Some(owner) = view.exact(untagged(id))
                        && active.contains(&owner)
                        && matched.insert(owner)
                    {
                        ids.pairs.push((owner, id));
                    }
                }
            } else {
                if !known {
                    ids.pairs.extend(
                        active.iter().filter_map(|&owner| {
                            view.exact_id(owner).map(|id| (owner, id.0 | EXACT))
                        }),
                    );
                }
                scratch.ids.clear();
                scratch.ids.extend(ids.pairs.iter().map(|&(_, id)| id));
                self.has(&scratch.ids, &mut scratch.found);
                let mut found = scratch.found.iter();
                ids.pairs.retain(|_| found.next().copied().unwrap_or(false));
                matched.extend(ids.pairs.iter().map(|&(owner, _)| owner));
            }
            ids.valid = true;
        });
    }
}
