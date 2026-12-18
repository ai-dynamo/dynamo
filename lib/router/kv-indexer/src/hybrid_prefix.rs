// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use rustc_hash::FxHashMap;
use std::cell::OnceCell;
use std::collections::HashMap;
use std::time::Instant;

use super::forward_prefix::{ForwardDeviceEvaluator, MatchedChain, Pending};
use super::kv_cache_groups::{CheckpointReadView, tier_index};
use super::{
    KvCacheGroupResidency, LowerTierContinuation, LowerTierMatchDetails, MatchDetails, MatchEdge,
    MatchObserver,
};
use crate::kv_hints::{KvTransferCandidateSource, KvTransferCandidates};
use crate::prelude::{
    ExternalSequenceBlockHash, LocalBlockHash, ResidencyOwner, ResidencyOwnerKey,
    ResidencyRoutingSnapshot, StorageTier, WorkerWithDpRank, compute_seq_hash_for_block,
};
use dynamo_tokens::SequenceHash;

#[derive(Clone, Copy, Debug)]
struct Checkpoint {
    position: usize,
    hash: ExternalSequenceBlockHash,
}

impl Checkpoint {
    const ZERO: Self = Self {
        position: 0,
        hash: ExternalSequenceBlockHash(0),
    };
}

struct DeviceWorkerState {
    /// Whether the worker was hybrid when the query first read it. It stays
    /// that for the rest of the query.
    is_hybrid: bool,
    checkpoint: Checkpoint,
    resume_cap: Option<usize>,
    /// The worker's shallowest predicted position, as `prepare_device` read
    /// it with the rest of the worker's summary. `None` for a worker first
    /// seen later: the view is asked then.
    predicted_from: Option<usize>,
    /// The Device score a predicted checkpoint lifted the worker to, past
    /// its confirmed checkpoint; zero without one. Device credits the blocks
    /// up to it, so a lower tier's hits count from it. It is a block count,
    /// as the score is, and `u32` holds it in the padding after `is_hybrid`.
    predicted_to: u32,
}

// A lookup keeps one per candidate.
const _: () = assert!(std::mem::size_of::<DeviceWorkerState>() == 56);

impl DeviceWorkerState {
    fn new(is_hybrid: bool) -> Self {
        Self {
            is_hybrid,
            checkpoint: Checkpoint::ZERO,
            resume_cap: None,
            predicted_from: None,
            predicted_to: 0,
        }
    }

    fn checkpoint(&self, end: usize, floor: usize) -> Option<Checkpoint> {
        if !self.is_hybrid {
            return None;
        }
        Some(
            if self.checkpoint.position <= end && self.checkpoint.position > floor {
                self.checkpoint
            } else {
                Checkpoint::ZERO
            },
        )
    }
}

/// The Device walk's blocks, read where the walk left them: entry `i` is
/// position `i + 1`. Every entry is present; `prepare_device` checks.
struct WalkedChain<'a>(&'a [Option<ExternalSequenceBlockHash>]);

impl MatchedChain for WalkedChain<'_> {
    fn entries(&self) -> usize {
        self.0.len()
    }

    fn upper_bound(&self, within: usize, position: usize) -> usize {
        position.min(within)
    }

    fn at(&self, index: usize) -> (usize, ExternalSequenceBlockHash) {
        match self.0[index] {
            Some(hash) => (index + 1, hash),
            None => unreachable!("the walked chain has no gap"),
        }
    }
}

/// The blocks one tier's walks visited, by one-based position.
#[derive(Default)]
struct TierBlocks {
    /// The hash seen first at each position.
    first: Vec<Option<ExternalSequenceBlockHash>>,
    /// Other hashes seen at a position, in visit order. Empty unless two
    /// walks of the tier disagree about a position.
    other: Vec<(usize, ExternalSequenceBlockHash)>,
}

impl TierBlocks {
    fn record(&mut self, position: usize, hash: ExternalSequenceBlockHash) {
        if position >= self.first.len() {
            self.first.resize(position + 1, None);
        }
        match self.first[position] {
            None => self.first[position] = Some(hash),
            Some(first) if first == hash => {}
            Some(_) => self.other.push((position, hash)),
        }
    }

    /// The hashes seen at `position`, in visit order.
    fn at(&self, position: usize) -> impl Iterator<Item = ExternalSequenceBlockHash> + '_ {
        let first = self.first.get(position).copied().flatten();
        let other = self
            .other
            .iter()
            .filter(move |&&(other, _)| other == position)
            .map(|&(_, hash)| hash);
        first.into_iter().chain(other)
    }
}

/// Who asks a lower tier about its checkpoints. A cache owner's id is several
/// times a worker's, and the settle copies and hashes the asker of every
/// query, so a hybrid cache owner is named by its place in the evaluator's
/// `cache_askers`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Asker {
    Worker(WorkerWithDpRank),
    CacheOwner(u32),
}

/// No query: the end of a chain of query slots.
const NO_QUERY: u32 = u32::MAX;

/// One owner's question on a lower tier: its deepest checkpoint among the
/// tier's visited blocks in `(floor, end]`. A hybrid worker asks it for its
/// hits, and a transfer hint for each of its sources.
struct LowerQuery {
    asker: Asker,
    end: usize,
    floor: usize,
    /// Host objects must end on this absolute boundary. Other tiers use 1.
    stride: usize,
    /// The checkpoint, once settled; `ZERO` if the owner holds none.
    point: Checkpoint,
    settled: bool,
    /// The next query that opens at the same block.
    opens_with: u32,
    /// The asker's previous query, set when the settle indexes the queries
    /// by asker.
    same_asker: u32,
}

impl LowerQuery {
    fn can_restore_at(&self, position: usize) -> bool {
        self.stride == 1 || position.is_multiple_of(self.stride)
    }

    fn new(asker: Asker, end: usize, floor: usize) -> Self {
        Self {
            asker,
            end,
            floor,
            stride: 1,
            point: Checkpoint::ZERO,
            settled: false,
            opens_with: NO_QUERY,
            same_asker: NO_QUERY,
        }
    }
}

/// What a transfer hint asks about one of its sources on a lower tier, as
/// `(asker, end, floor)`: see [`LowerQuery`].
type HintQuery = (Asker, usize, usize);

/// Caps hybrid workers at their checkpoints across the Device and lower tiers.
///
/// The tier walks only note which blocks they visited, and only on a tier
/// that holds a checkpoint. Checkpoint records are read afterwards, outside
/// the tree guards. Workers are settled together
/// from the deepest block downward: one record read serves every worker
/// waiting at that block, and reading stops when no worker is waiting. Workers
/// that hold a checkpoint where their match ends therefore cost one read,
/// however many of the visited blocks have one.
pub(crate) struct HybridPrefixEvaluator {
    view: CheckpointReadView,
    tier: StorageTier,
    max_blocks: usize,
    /// The query's length in blocks, to size a tier's block index before its
    /// walk takes any tree guard.
    blocks: usize,
    workers: FxHashMap<WorkerWithDpRank, DeviceWorkerState>,
    device_prepared: bool,
    /// Blocks each tier's walks visited, indexed like `StorageTier`.
    visited: [TierBlocks; 4],
    /// Whether each tier's walks note their blocks, decided once for the
    /// query: see [`Self::notes_tier`].
    notes_blocks: [Option<bool>; 4],
    /// Each lower tier's settled queries: its hybrid workers' hits, then what
    /// its transfer hints ask about their sources. One pass down the tier's
    /// blocks settles them together, before the hints are trimmed.
    lower_queries: [Vec<LowerQuery>; 4],
    /// Where `lower_queries` holds what a transfer hint asks about a source.
    hint_slots: [FxHashMap<HintQuery, u32>; 4],
    /// The hybrid cache owners that are a hint's source, as
    /// [`Asker::CacheOwner`] numbers them, and each one's number.
    cache_askers: Vec<ResidencyOwner>,
    cache_asker_ids: FxHashMap<ResidencyOwner, u32>,
}

impl HybridPrefixEvaluator {
    pub(crate) fn new(residency: &KvCacheGroupResidency, max_blocks: Option<usize>) -> Self {
        Self {
            view: residency.read_view(),
            tier: StorageTier::Device,
            max_blocks: max_blocks.unwrap_or(usize::MAX),
            blocks: 0,
            workers: FxHashMap::default(),
            device_prepared: false,
            visited: Default::default(),
            notes_blocks: [None; 4],
            lower_queries: Default::default(),
            hint_slots: Default::default(),
            cache_askers: Vec::new(),
            cache_asker_ids: FxHashMap::default(),
        }
    }

    /// Size the block index for a query of `blocks` blocks before the walk
    /// takes any tree guard.
    pub(crate) fn reserve_blocks(&mut self, blocks: usize) {
        self.blocks = blocks.min(self.max_blocks);
        self.notes_tier(StorageTier::Device);
    }

    /// See [`CheckpointReadView::release_guard`].
    pub(crate) fn release_guard(&mut self) {
        self.view.release_guard();
    }

    /// Whether the walks of `tier` note their blocks: only if the tier holds
    /// a checkpoint, the one thing its blocks are read for. A lower tier
    /// answers for itself, and Device for whether the table has ever held a
    /// Device checkpoint. A tier without one costs the query a load and no
    /// block index.
    ///
    /// The query decides when it first asks, and then reserves the tier's
    /// block index for the whole query without filling it. A walk extends
    /// it to the depth it reaches, with no allocation under a tree guard.
    /// A checkpoint that reaches a tier after the query decided against it
    /// is not found, as by a query that ended before it.
    fn notes_tier(&mut self, tier: StorageTier) -> bool {
        let index = tier_index(tier);
        if let Some(notes) = self.notes_blocks[index] {
            return notes;
        }
        let notes = if tier == StorageTier::Device {
            self.view.has_held_device_checkpoints()
        } else {
            self.view.tier_has_checkpoints(tier)
        };
        self.notes_blocks[index] = Some(notes);
        if notes && self.blocks > 0 {
            let first = &mut self.visited[index].first;
            first.reserve((self.blocks + 1).saturating_sub(first.len()));
        }
        notes
    }

    fn worker_state(&mut self, worker: WorkerWithDpRank) -> &mut DeviceWorkerState {
        self.workers.entry(worker).or_insert_with(|| {
            // Read, not tracked in the view: this map answers for the worker.
            DeviceWorkerState::new(self.view.capture_hybrid(ResidencyOwner::worker(worker)))
        })
    }

    pub(crate) fn on_tier(&mut self, tier: StorageTier) {
        self.tier = tier;
        self.notes_tier(tier);
    }

    /// Whether the query knows `owner` as hybrid: a worker as the query
    /// first read it, and any other owner as the view tracked it.
    fn is_hybrid(&self, owner: ResidencyOwner) -> bool {
        if let Some(worker) = owner.as_worker()
            && let Some(state) = self.workers.get(&worker)
        {
            return state.is_hybrid;
        }
        self.view.is_hybrid(owner)
    }

    fn checkpoint(
        &self,
        owner: ResidencyOwner,
        tier: StorageTier,
        end: usize,
        floor: usize,
        stride: usize,
    ) -> Option<Checkpoint> {
        let end = end.min(self.max_blocks);
        if tier == StorageTier::Device {
            if let Some(worker) = owner.as_worker()
                && let Some(state) = self.workers.get(&worker)
            {
                return state.checkpoint(end, floor);
            }
            return self.is_hybrid(owner).then_some(Checkpoint::ZERO);
        }
        // On a lower tier: the deepest visited block in `(floor, end]` where
        // the owner holds a complete checkpoint. A source that was settled
        // with its tier's queries is a known hybrid owner.
        let index = tier_index(tier);
        if let Some(asker) = self.asker(&owner)
            && let Some(&slot) = self.hint_slots[index].get(&(asker, end, floor))
        {
            return Some(self.lower_queries[index][slot as usize].point);
        }
        self.is_hybrid(owner)
            .then(|| self.settle_alone(owner, tier, end, floor, stride))
    }

    /// The asker that stands for `owner` in a query: any worker, and a cache
    /// owner that is some hint's hybrid source.
    fn asker(&self, owner: &ResidencyOwner) -> Option<Asker> {
        match owner.as_worker() {
            Some(worker) => Some(Asker::Worker(worker)),
            None if self.cache_askers.is_empty() => None,
            None => self
                .cache_asker_ids
                .get(owner)
                .copied()
                .map(Asker::CacheOwner),
        }
    }

    fn asker_owner(&self, asker: Asker) -> ResidencyOwner {
        match asker {
            Asker::Worker(worker) => ResidencyOwner::worker(worker),
            Asker::CacheOwner(id) => self.cache_askers[id as usize],
        }
    }

    /// The asker for a hybrid cache owner, numbered at its first query.
    fn cache_asker(&mut self, owner: ResidencyOwner) -> Asker {
        let next = self.cache_askers.len() as u32;
        let id = *self.cache_asker_ids.entry(owner).or_insert(next);
        if id == next {
            self.cache_askers.push(owner);
        }
        Asker::CacheOwner(id)
    }

    /// Add what each transfer hint of `details` asks about its sources on
    /// `tier` to the tier's `queries`, so that the pass that settles the
    /// workers' hits settles them too. The trims then ask
    /// [`Self::checkpoint`] one source at a time and find the answer.
    ///
    /// The sources share the record reads with the workers: a record is read
    /// at most once, only while a query is waiting at its block, and reading
    /// stops when none is. A read costs about the smaller of the record's
    /// owners and the queries still waiting, so a source that holds no
    /// checkpoint in its range keeps the pass going down to its floor.
    ///
    /// A source that is not hybrid is skipped with no read outside the
    /// lookup: a worker is looked up among the workers the walks observed,
    /// and a cache owner among the hybrid cache owners the view tracks.
    fn add_hint_queries(
        &mut self,
        tier: StorageTier,
        details: &LowerTierMatchDetails,
        queries: &mut Vec<LowerQuery>,
    ) {
        let index = tier_index(tier);
        let mut slots = std::mem::take(&mut self.hint_slots[index]);
        slots.clear();
        // With no checkpoint on the tier, every answer is "none" and
        // `checkpoint` gives it without a read.
        if !self.view.tier_has_checkpoints(tier) {
            self.hint_slots[index] = slots;
            return;
        }
        let candidates = details.kv_transfer_candidates.as_ref();
        let extensions = details.kv_transfer_extensions.as_ref();
        // Each source with the range it is asked about, as the trims ask.
        let prefixes = candidates
            .into_iter()
            .flat_map(|data| data.owner_prefix_blocks.iter())
            .map(|&(source, blocks)| (source, blocks, 0));
        let extended = extensions
            .into_iter()
            .flat_map(|extensions| extensions.owner_prefix_blocks.iter())
            .map(|(&source, &blocks)| (source, blocks, 0));
        let intervals = candidates
            .into_iter()
            .flat_map(|data| data.source_intervals.iter())
            .chain(
                extensions
                    .into_iter()
                    .flat_map(|extensions| extensions.source_intervals.iter()),
            )
            .map(|interval| (interval.source, interval.end, interval.start));
        // An upper bound on the queries: every hint entry.
        let entries = candidates.map_or(0, |data| {
            data.owner_prefix_blocks.len() + data.source_intervals.len()
        }) + extensions.map_or(0, |extensions| {
            extensions.owner_prefix_blocks.len() + extensions.source_intervals.len()
        });
        for (source, end, floor) in prefixes.chain(extended).chain(intervals) {
            // Only a known hybrid owner is capped at a checkpoint.
            let asker = match source {
                KvTransferCandidateSource::Worker(worker) => self
                    .is_hybrid(ResidencyOwner::worker(worker))
                    .then_some(Asker::Worker(worker)),
                KvTransferCandidateSource::CacheOwner(key) => self
                    .view
                    .hybrid_cache_owner(key)
                    .map(|owner| self.cache_asker(owner)),
            };
            let Some(asker) = asker else {
                continue;
            };
            if slots.is_empty() {
                // Room for every entry, taken once and only if one is hybrid.
                slots.reserve(entries);
                queries.reserve(entries);
            }
            let end = end.min(self.max_blocks);
            // Hints of one tier often name a source and range twice.
            if let std::collections::hash_map::Entry::Vacant(slot) =
                slots.entry((asker, end, floor))
            {
                slot.insert(queries.len() as u32);
                queries.push(LowerQuery::new(asker, end, floor));
            }
        }
        self.hint_slots[index] = slots;
    }

    /// `owner`'s deepest checkpoint among a lower `tier`'s visited blocks in
    /// `(floor, end]`, read block by block: for a source that was not
    /// settled with its tier's queries. At one position the hash seen first
    /// is tried first.
    fn settle_alone(
        &self,
        owner: ResidencyOwner,
        tier: StorageTier,
        end: usize,
        floor: usize,
        stride: usize,
    ) -> Checkpoint {
        if !self.view.tier_has_checkpoints(tier) {
            return Checkpoint::ZERO;
        }
        let visited = &self.visited[tier_index(tier)];
        let mut position = end.min(visited.first.len().saturating_sub(1));
        position -= position % stride;
        while position > floor {
            for hash in visited.at(position) {
                let mut held = false;
                self.view
                    .visit_owners(hash, tier, |owners| held = owners.contains(&owner));
                if held {
                    return Checkpoint { position, hash };
                }
            }
            position -= stride;
        }
        Checkpoint::ZERO
    }

    /// Settle each query's deepest checkpoint on a lower `tier`, from the
    /// deepest block downward. A record is read once for every query open at
    /// its block, and reading stops when no query is open. At one position
    /// the hash seen first is tried first. Several queries may name one
    /// asker.
    fn settle_lower(&self, tier: StorageTier, queries: &mut [LowerQuery]) {
        if queries.is_empty() || !self.view.tier_has_checkpoints(tier) {
            return;
        }
        let visited = &self.visited[tier_index(tier)];
        let last = visited.first.len().saturating_sub(1);
        // A query opens at its end and closes at its floor. Per block: the
        // first query that opens there, and how many unsettled queries close
        // there. Filling it costs the blocks plus the queries, with no sort.
        let mut blocks = vec![(NO_QUERY, 0u32); last + 1];
        let (mut top, mut asked) = (0, 0usize);
        for (slot, query) in queries.iter_mut().enumerate() {
            query.end = query.end.min(last);
            if query.end <= query.floor {
                continue;
            }
            query.opens_with = std::mem::replace(&mut blocks[query.end].0, slot as u32);
            blocks[query.floor].1 += 1;
            top = top.max(query.end);
            asked += 1;
        }
        let mut open: Vec<u32> = Vec::with_capacity(asked);
        let (mut opened, mut waiting) = (0usize, 0usize);
        // An asker's last query, with `same_asker` linking its others. A
        // record with few owners is compared with every open query until
        // those comparisons outnumber twice the queries. Building the index
        // costs about as much, and from then on such a record costs its
        // owners. It is built outside the record's shard guard.
        let mut by_asker: Option<FxHashMap<Asker, u32>> = None;
        let mut compared = 0usize;
        let mut position = top;
        while position > 0 {
            let (mut slot, closing) = blocks[position];
            // A query whose floor is this block is past it.
            waiting -= closing as usize;
            while slot != NO_QUERY {
                open.push(slot);
                slot = queries[slot as usize].opens_with;
                opened += 1;
                waiting += 1;
            }
            if waiting == 0 {
                if opened == asked {
                    break;
                }
                // Nobody can use the blocks above the next query's end.
                open.clear();
                position -= 1;
                continue;
            }
            for hash in visited.at(position) {
                self.view.visit_owners(hash, tier, |owners| {
                    let few_owners = owners.len() * 2 < waiting;
                    if few_owners && let Some(by_asker) = &by_asker {
                        for owner in owners {
                            let Some(asker) = self.asker(owner) else {
                                continue;
                            };
                            let mut next = by_asker.get(&asker).copied().unwrap_or(NO_QUERY);
                            while next != NO_QUERY {
                                let query = &mut queries[next as usize];
                                next = query.same_asker;
                                // Open: not settled, opened, and above its floor.
                                if !query.settled
                                    && query.end >= position
                                    && query.floor < position
                                    && query.can_restore_at(position)
                                {
                                    query.point = Checkpoint { position, hash };
                                    query.settled = true;
                                    blocks[query.floor].1 -= 1;
                                    waiting -= 1;
                                }
                            }
                        }
                    } else {
                        if few_owners {
                            compared += open.len();
                        }
                        open.retain(|&slot| {
                            let query = &mut queries[slot as usize];
                            if query.settled || query.floor >= position {
                                return false;
                            }
                            if query.can_restore_at(position)
                                && owners.contains(&self.asker_owner(query.asker))
                            {
                                query.point = Checkpoint { position, hash };
                                query.settled = true;
                                blocks[query.floor].1 -= 1;
                                waiting -= 1;
                                return false;
                            }
                            true
                        });
                    }
                });
                if by_asker.is_none() && compared > 2 * asked {
                    let mut index = FxHashMap::default();
                    index.reserve(asked);
                    for (slot, query) in queries.iter_mut().enumerate() {
                        if query.end > query.floor {
                            query.same_asker =
                                index.insert(query.asker, slot as u32).unwrap_or(NO_QUERY);
                        }
                    }
                    by_asker = Some(index);
                }
                if waiting == 0 {
                    break;
                }
            }
            position -= 1;
        }
    }

    /// Settle every scored hybrid worker's Device resume point: its deepest
    /// matched block within its score where it holds a checkpoint. The workers
    /// are settled together from the deepest score downward, so one record
    /// read serves every worker waiting at that block.
    pub(crate) fn prepare_device(&mut self, raw: &MatchDetails) {
        if self.device_prepared {
            return;
        }
        self.device_prepared = true;
        // The Device walk registers no worker: its candidates are the scored
        // workers, and this runs after the walk has released every tree guard.
        self.workers.reserve(raw.overlap_scores.scores.len());
        let mut pending = Vec::with_capacity(raw.overlap_scores.scores.len());
        let view = &self.view;
        for (&worker, &blocks) in &raw.overlap_scores.scores {
            let bound = (blocks as usize).min(self.max_blocks);
            // One probe of the view's snapshot per candidate. A worker the
            // snapshot lists is hybrid; any other is dense for this query.
            let read = view.worker_read(worker);
            let state = self.workers.entry(worker).or_insert_with(|| match read {
                Some(read) => DeviceWorkerState {
                    predicted_from: Some(read.predicted_from),
                    ..DeviceWorkerState::new(true)
                },
                None => DeviceWorkerState::new(false),
            });
            // A state the query made earlier came from the same snapshot, so
            // it agrees with this read.
            let Some(read) = read else {
                continue;
            };
            state.checkpoint = Checkpoint::ZERO;
            state.resume_cap = Some(0);
            // A zero count is exact: no record credits the worker on Device.
            if read.device_checkpoints > 0 && bound > 0 {
                pending.push(Pending {
                    worker,
                    bit: read.filter_bit,
                    bound: u32::try_from(bound).unwrap_or(u32::MAX),
                    resolved: None,
                    scored: None,
                });
            }
        }
        if pending.is_empty() {
            return;
        }
        let first = &self.visited[tier_index(StorageTier::Device)].first;
        let walked = first.get(1..).unwrap_or(&[]);
        if walked.iter().all(Option::is_some) {
            // The walk records positions 1, 2, ... in order, so a block's
            // index is its position and the chain is read where it lies.
            Self::settle_device(view, &mut self.workers, &WalkedChain(walked), pending);
        } else {
            // No walk leaves a gap. Blocks recorded out of order are copied
            // out as pairs.
            let chain: Vec<_> = first
                .iter()
                .enumerate()
                .filter_map(|(position, hash)| hash.map(|hash| (position, hash)))
                .collect();
            Self::settle_device(view, &mut self.workers, chain.as_slice(), pending);
        }
    }

    fn settle_device<C: MatchedChain + ?Sized>(
        view: &CheckpointReadView,
        workers: &mut FxHashMap<WorkerWithDpRank, DeviceWorkerState>,
        chain: &C,
        mut pending: Vec<Pending>,
    ) {
        ForwardDeviceEvaluator::resolve(&view.device_records(), chain, &mut pending);
        for entry in pending {
            let Some(index) = entry.resolved else {
                continue;
            };
            let (position, hash) = chain.at(index as usize);
            if let Some(state) = workers.get_mut(&entry.worker) {
                state.checkpoint = Checkpoint { position, hash };
                state.resume_cap = Some(position);
            }
        }
    }

    /// Where each worker's lower-tier walk starts: at its Device resume
    /// point if it is hybrid, at the end of its Device match otherwise. The
    /// raw match is not changed.
    pub(crate) fn device_continuations(
        &mut self,
        raw: &MatchDetails,
    ) -> FxHashMap<WorkerWithDpRank, LowerTierContinuation> {
        self.prepare_device(raw);
        let mut continuations = FxHashMap::default();
        continuations.reserve(raw.overlap_scores.scores.len());
        for (&worker, &blocks) in &raw.overlap_scores.scores {
            let state = self.workers.get(&worker);
            let blocks = state
                .filter(|state| state.is_hybrid)
                .map(|state| state.checkpoint.position)
                .unwrap_or(blocks as usize);
            if blocks == 0 {
                continue;
            }
            let hash = match state.filter(|state| state.checkpoint.position > 0) {
                Some(state) => state.checkpoint.hash,
                None => {
                    let Some(&hash) = raw.last_matched_hashes.get(&worker) else {
                        debug_assert!(
                            false,
                            "device match result missing last matched hash for worker {worker:?}"
                        );
                        continue;
                    };
                    hash
                }
            };
            continuations.insert(worker, LowerTierContinuation::new(blocks, hash));
        }
        continuations
    }

    /// [`Self::finish_with_request`] without predicted checkpoints.
    #[cfg(test)]
    pub(crate) fn finish(
        &mut self,
        device: &mut MatchDetails,
        tiers: &mut HashMap<StorageTier, LowerTierMatchDetails>,
        snapshot: &ResidencyRoutingSnapshot,
    ) {
        self.finish_with_request(device, tiers, snapshot, None);
    }

    /// The sole credit decision, after tier walks and prediction merges. One
    /// endpoint P partitions the continuous GPU -> host -> disk -> external path.
    /// `request` is the query's block hashes when the device match includes
    /// predict-on-route scores. A hybrid worker whose score reaches past its
    /// confirmed checkpoint is then also credited up to its deepest predicted
    /// checkpoint on the request's own chain. Its lower-tier hits count from
    /// that checkpoint, so no block is credited on two tiers.
    pub(crate) fn finish_with_request(
        &mut self,
        device: &mut MatchDetails,
        tiers: &mut HashMap<StorageTier, LowerTierMatchDetails>,
        snapshot: &ResidencyRoutingSnapshot,
        request: Option<&[LocalBlockHash]>,
    ) {
        // Nothing below is paid by a router that has never predicted.
        let request = request.filter(|_| self.view.predicts());
        // The clock and the request's sequence hashes, each read or computed
        // once, and only if some worker has a live prediction in range.
        let now: OnceCell<Instant> = OnceCell::new();
        let request_chain: OnceCell<Vec<SequenceHash>> = OnceCell::new();
        let mut predictions = Vec::new();
        // How many of each tier's settled queries are its hybrid workers'
        // hits. They come first, and each holds the worker's deepest
        // checkpoint within its hits on the tier.
        let mut worker_queries = [0usize; 4];
        for (tier, details) in tiers.iter() {
            let mut queries = Vec::new();
            for (worker, hits) in &details.hits {
                let Some(next) = details.next_continuations.get(worker) else {
                    continue;
                };
                // Only a known hybrid worker is capped.
                if !self.is_hybrid(ResidencyOwner::worker(*worker)) {
                    continue;
                }
                if queries.capacity() == 0 {
                    // Room for every worker, taken once and only if one is
                    // hybrid.
                    queries.reserve(details.hits.len());
                }
                queries.push(LowerQuery::new(
                    Asker::Worker(*worker),
                    next.start_pos.min(self.max_blocks),
                    next.start_pos.saturating_sub(*hits),
                ));
            }
            // One pass down the tier's blocks settles the workers' hits and
            // what the tier's hints ask about their sources. The hints keep
            // their ranges until the tier is trimmed below.
            let workers = queries.len();
            self.add_hint_queries(*tier, details, &mut queries);
            // A checkpoint inside a host object cannot end a restore. Resolve
            // the projected rank once per query, outside the shard read guard.
            if *tier == StorageTier::HostPinned && !snapshot.host_restore_blocks.is_empty() {
                for query in &mut queries {
                    let owner = self.asker_owner(query.asker);
                    if let Some(worker) = snapshot.projection().project(owner)
                        && let Some(blocks) = snapshot.host_restore_blocks.get(&worker)
                    {
                        query.stride = blocks.get();
                    }
                }
            }
            self.settle_lower(*tier, &mut queries);
            for query in &queries[..workers] {
                // Each of these queries was made for a worker.
                let Asker::Worker(worker) = query.asker else {
                    continue;
                };
                let state = self.worker_state(worker);
                let cap = state.resume_cap.unwrap_or(0);
                state.resume_cap = Some(if query.point.position > query.floor {
                    cap.max(query.point.position)
                } else {
                    cap
                });
            }
            worker_queries[tier_index(*tier)] = workers;
            self.lower_queries[tier_index(*tier)] = queries;
        }
        device.overlap_scores.scores.retain(|worker, blocks| {
            let state = self.worker_state(*worker);
            if !state.is_hybrid {
                return true;
            }
            state.resume_cap.get_or_insert(0);
            let mut point = state.checkpoint;
            let predicted_from = state.predicted_from;
            let mut predicted_point = false;
            let reach = (*blocks as usize).min(self.max_blocks);
            if reach > point.position
                && let Some(request) = request
                && predicted_from.map_or_else(
                    || self.view.may_predict_within(*worker, reach),
                    |from| from != 0 && from <= reach,
                )
            {
                predictions.clear();
                self.view.live_predictions(
                    *worker,
                    point.position,
                    reach,
                    *now.get_or_init(Instant::now),
                    &mut predictions,
                );
                // The map's guard is released. The request is hashed once a
                // live prediction is compared with it.
                let predicted = predictions
                    .iter()
                    .filter(|&&(position, hash)| {
                        request_chain
                            .get_or_init(|| compute_seq_hash_for_block(request))
                            .get(position - 1)
                            .is_some_and(|block| ExternalSequenceBlockHash(*block) == hash)
                    })
                    .max_by_key(|&&(position, _)| position);
                if let Some(&(position, hash)) = predicted {
                    point = Checkpoint { position, hash };
                    predicted_point = true;
                }
            }
            let cap = point.position;
            if predicted_point {
                self.worker_state(*worker).predicted_to = cap as u32;
            }
            *blocks = (*blocks).min(cap as u32);
            // A predicted checkpoint is named by the router's own sequence
            // hash. The map holds the engine's hashes, so it gets no entry.
            if cap == 0 || predicted_point {
                device.last_matched_hashes.remove(worker);
            } else {
                device.last_matched_hashes.insert(*worker, point.hash);
            }
            *blocks > 0
        });
        trim_candidates(
            &mut device.kv_transfer_candidates,
            self,
            StorageTier::Device,
        );
        for (tier, details) in tiers.iter_mut() {
            for (worker, hits) in &mut details.hits {
                let Some(state) = self.workers.get(worker) else {
                    continue;
                };
                let Some(cap) = state.resume_cap else {
                    continue;
                };
                let Some(next) = details.next_continuations.get_mut(worker) else {
                    continue;
                };
                // The blocks a predicted checkpoint credits on Device are
                // not credited again as this tier's hits.
                let walked_from = next.start_pos.saturating_sub(*hits);
                let start = walked_from.max(state.predicted_to as usize);
                let end = next.start_pos.min(cap);
                *hits = end.saturating_sub(start);
                if end != next.start_pos || end == 0 {
                    // The walk's last hash names the block the walk ended
                    // at, not the one the cut moves the continuation to. A
                    // cut to the confirmed Device checkpoint continues from
                    // that checkpoint; one to this tier's checkpoint gets
                    // its hash below.
                    let at_device_checkpoint = end > 0 && end == state.checkpoint.position;
                    next.last_matched_hash = at_device_checkpoint.then_some(state.checkpoint.hash);
                    next.start_pos = end;
                }
            }
            // A worker whose hits now end at its deepest checkpoint on the
            // tier continues from that checkpoint's hash. The cap is at or
            // past the checkpoint, so it is also the deepest one within the
            // capped hits; no second read. Continuations are no longer
            // consumed after finalization.
            let index = tier_index(*tier);
            for query in &self.lower_queries[index][..worker_queries[index]] {
                // Each of these queries was made for a worker.
                let Asker::Worker(worker) = query.asker else {
                    continue;
                };
                if query.point.position > 0
                    && let Some(next) = details.next_continuations.get_mut(&worker)
                    && next.start_pos == query.point.position
                {
                    next.last_matched_hash = Some(query.point.hash);
                }
            }
            trim_candidates(&mut details.kv_transfer_candidates, self, *tier);
            if let Some(extensions) = &mut details.kv_transfer_extensions {
                extensions.owner_prefix_blocks.retain(|source, blocks| {
                    if let Some(cap) = self.source_cap(*source, Some(snapshot), *blocks, *tier, 0) {
                        *blocks = (*blocks).min(cap);
                    }
                    *blocks > 0
                });
                extensions.source_intervals.retain_mut(|interval| {
                    if let Some(cap) = self.source_cap(
                        interval.source,
                        Some(snapshot),
                        interval.end,
                        *tier,
                        interval.start,
                    ) {
                        interval.end = interval.end.min(cap);
                    }
                    interval.start < interval.end
                });
            }
        }
    }

    fn source_cap(
        &self,
        source: KvTransferCandidateSource,
        snapshot: Option<&ResidencyRoutingSnapshot>,
        end: usize,
        tier: StorageTier,
        floor: usize,
    ) -> Option<usize> {
        let (owner, worker) = match source {
            KvTransferCandidateSource::Worker(worker) => {
                (Some(ResidencyOwner::worker(worker)), Some(worker))
            }
            KvTransferCandidateSource::CacheOwner(key) => (
                self.view.hybrid_cache_owner(key),
                snapshot.and_then(|snapshot| snapshot.projection().project_key(key)),
            ),
        };
        let state = worker.and_then(|worker| self.workers.get(&worker));
        let route_cap = state.and_then(|state| state.resume_cap);
        // Only the worker itself can serve its Device prefix.
        let device_prefix = match source {
            KvTransferCandidateSource::Worker(_) => state.map_or(0, |s| s.checkpoint.position),
            KvTransferCandidateSource::CacheOwner(_) => 0,
        };
        let stride = snapshot
            .filter(|_| tier == StorageTier::HostPinned)
            .and_then(|s| s.host_restore_blocks.get(&worker?))
            .map_or(1, |blocks| blocks.get());
        // A projected worker's route can stop inside an object, e.g. at a
        // Device checkpoint. Find a real checkpoint within that bound.
        let end = if stride > 1 && matches!(source, KvTransferCandidateSource::CacheOwner(_)) {
            end.min(route_cap.unwrap_or(end))
        } else {
            end
        };
        let checkpoint = owner.and_then(|owner| self.checkpoint(owner, tier, end, floor, stride));
        match (checkpoint, route_cap) {
            (Some(point), route_cap) => Some(
                point
                    .position
                    .max(device_prefix)
                    .min(route_cap.unwrap_or(usize::MAX)),
            ),
            (None, Some(route_cap)) => Some(device_prefix.min(route_cap)),
            (None, None) => None,
        }
    }
}
impl MatchObserver for HybridPrefixEvaluator {
    /// The concurrent tree's Device walk, the only walk that reports edges:
    /// note the edge's blocks in one pass. `prepare_device` registers its
    /// candidates after the walk.
    fn observe_edge(&mut self, edge: MatchEdge<'_>) {
        if !self.notes_tier(self.tier) {
            return;
        }
        let visited = &mut self.visited[tier_index(self.tier)];
        for (offset, &(_, hash)) in edge.blocks.iter().enumerate() {
            let position = edge.first_position + offset;
            if position > self.max_blocks {
                break;
            }
            visited.record(position, hash);
        }
    }

    /// A lower tier announces the owners of its hits. The Device walk's
    /// candidates are the scored workers, which `prepare_device` registers
    /// after the walk, outside any tree guard.
    fn observe_worker(&mut self, worker: WorkerWithDpRank) {
        if self.tier != StorageTier::Device {
            self.worker_state(worker);
        }
    }

    fn observe_cache_owner(&mut self, key: ResidencyOwnerKey) {
        self.view.track_cache_owner(key);
    }

    fn observe_block(&mut self, position: usize, hash: ExternalSequenceBlockHash) {
        if position > self.max_blocks || !self.notes_tier(self.tier) {
            return;
        }
        self.visited[tier_index(self.tier)].record(position, hash);
    }
}

fn trim_candidates(
    candidates: &mut Option<KvTransferCandidates>,
    evaluator: &HybridPrefixEvaluator,
    tier: StorageTier,
) {
    let Some(data) = candidates.as_mut() else {
        return;
    };
    let snapshot = data.routing_snapshot.as_deref();
    data.owner_prefix_blocks.retain_mut(|(source, blocks)| {
        if let Some(cap) = evaluator.source_cap(*source, snapshot, *blocks, tier, 0) {
            *blocks = (*blocks).min(cap);
        }
        *blocks > 0
    });
    data.source_intervals.retain_mut(|interval| {
        if let Some(cap) = evaluator.source_cap(
            interval.source,
            snapshot,
            interval.end,
            tier,
            interval.start,
        ) {
            interval.end = interval.end.min(cap);
        }
        interval.start < interval.end
    });
    let end = data
        .owner_prefix_blocks
        .iter()
        .map(|(_, blocks)| *blocks)
        .chain(data.source_intervals.iter().map(|interval| interval.end))
        .max()
        .unwrap_or(0);
    data.block_hashes.truncate(end);
    if end == 0 {
        *candidates = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::KvTransferExtensions;
    use crate::kv_hints::KvTransferSourceInterval;

    fn store_device_checkpoint(
        residency: &KvCacheGroupResidency,
        worker: WorkerWithDpRank,
        position: u64,
    ) {
        residency.apply(&crate::testing::recurrent_store(
            worker,
            StorageTier::Device,
            position,
        ));
    }

    #[test]
    fn device_candidates_preserve_raw_bounds_and_dp() {
        for case in ["bound", "bound_missing", "dp", "clear_readd"] {
            let target = WorkerWithDpRank::new(64, u32::from(case == "dp"));
            let others: Vec<_> = (1..=63).map(|id| WorkerWithDpRank::new(id, 0)).collect();
            let residency = KvCacheGroupResidency::new();
            for &worker in &others {
                residency.declare_layout(ResidencyOwner::worker(worker));
                for position in 1..=8 {
                    store_device_checkpoint(&residency, worker, position);
                }
            }
            residency.declare_layout(ResidencyOwner::worker(target));
            let positions: &[u64] = match case {
                "bound" => &[8, 3],
                "bound_missing" => &[8, 7],
                _ => &[999],
            };
            for &position in positions {
                store_device_checkpoint(&residency, target, position);
            }
            let wrong_dp = WorkerWithDpRank::new(64, 0);
            if case == "dp" {
                residency.declare_layout(ResidencyOwner::worker(wrong_dp));
                for position in 1..=8 {
                    store_device_checkpoint(&residency, wrong_dp, position);
                }
            }
            let mut evaluator = HybridPrefixEvaluator::new(&residency, None);
            let mut raw = MatchDetails::default();
            for &worker in &others {
                evaluator.observe_worker(worker);
                raw.overlap_scores.scores.insert(worker, 8);
            }
            evaluator.observe_worker(target);
            raw.overlap_scores
                .scores
                .insert(target, if case.starts_with("bound") { 3 } else { 8 });
            raw.last_matched_hashes
                .insert(target, ExternalSequenceBlockHash(8));
            if case == "dp" {
                evaluator.observe_worker(wrong_dp);
            }
            if case == "clear_readd" {
                residency.clear_worker(target);
                for position in 1..=8 {
                    store_device_checkpoint(&residency, target, position);
                }
            }
            for position in 1..=8 {
                evaluator.observe_block(position, ExternalSequenceBlockHash(position as u64));
            }
            raw.kv_transfer_candidates = Some(KvTransferCandidates {
                block_hashes: (1..=8).map(ExternalSequenceBlockHash).collect(),
                owner_prefix_blocks: vec![(target.into(), 8)],
                source_intervals: Vec::new(),
                routing_snapshot: None,
            });
            evaluator.prepare_device(&raw);
            evaluator.finish(&mut raw, &mut HashMap::new(), &Default::default());
            let expected = match case {
                "bound" => 3,
                "clear_readd" => 8,
                _ => 0,
            };
            assert_eq!(
                raw.overlap_scores.scores.get(&target).copied().unwrap_or(0),
                expected,
                "{case}"
            );
            if expected == 0 {
                assert!(!raw.last_matched_hashes.contains_key(&target), "{case}");
                assert!(raw.kv_transfer_candidates.is_none(), "{case}");
            } else {
                assert_eq!(
                    raw.last_matched_hashes[&target],
                    ExternalSequenceBlockHash(expected as u64),
                    "{case}"
                );
                assert_eq!(
                    raw.kv_transfer_candidates.unwrap().block_hashes.len(),
                    expected as usize,
                    "{case}"
                );
            }
        }
    }

    /// The Device walk registers no worker while a tree guard is held:
    /// `prepare_device` registers the scored ones after it. A lower tier
    /// still announces the owners of its hits.
    #[test]
    fn device_candidates_are_registered_after_the_walk() {
        let residency = KvCacheGroupResidency::new();
        // The table holds a Device checkpoint, so the walk notes its blocks.
        let holder = WorkerWithDpRank::new(100, 0);
        residency.declare_layout(ResidencyOwner::worker(holder));
        store_device_checkpoint(&residency, holder, 1);
        let workers: Vec<_> = (0..64).map(|id| WorkerWithDpRank::new(id, 0)).collect();
        let full = rustc_hash::FxHashSet::from_iter(workers.iter().copied());
        let mut evaluator = HybridPrefixEvaluator::new(&residency, None);
        evaluator.observe_edge(MatchEdge {
            full_workers: &full,
            worker_cutoffs: &FxHashMap::default(),
            first_node: true,
            first_position: 1,
            blocks: &[(LocalBlockHash(1), ExternalSequenceBlockHash(1))],
        });
        for worker in &workers {
            evaluator.observe_worker(*worker);
        }
        assert!(evaluator.workers.is_empty());
        // The edge's block was noted.
        assert_eq!(
            evaluator.visited[tier_index(StorageTier::Device)]
                .at(1)
                .collect::<Vec<_>>(),
            [ExternalSequenceBlockHash(1)]
        );

        let mut raw = MatchDetails::default();
        for worker in &workers {
            raw.overlap_scores.scores.insert(*worker, 1);
        }
        evaluator.prepare_device(&raw);
        assert_eq!(evaluator.workers.len(), workers.len());

        let mut evaluator = HybridPrefixEvaluator::new(&residency, None);
        evaluator.on_tier(StorageTier::HostPinned);
        evaluator.observe_worker(workers[0]);
        assert_eq!(evaluator.workers.len(), 1);
        assert!(
            evaluator
                .visited
                .iter()
                .all(|tier| tier.first.capacity() == 0)
        );
    }

    /// A tier that holds no checkpoint is not noted: nothing reads its
    /// blocks, so its walk reserves no block index and fills none. Device
    /// is noted from the table's first Device checkpoint on, and a lower
    /// tier while it holds a checkpoint of its own.
    #[test]
    fn a_tier_without_a_checkpoint_notes_no_block() {
        let residency = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(7, 0);
        residency.declare_layout(ResidencyOwner::worker(worker));
        // For Device and the host tier: the blocks noted, and whether the
        // index was reserved for the whole query.
        let walk = || {
            let mut evaluator = HybridPrefixEvaluator::new(&residency, None);
            evaluator.reserve_blocks(1_000);
            evaluator.observe_block(1, ExternalSequenceBlockHash(1));
            evaluator.on_tier(StorageTier::HostPinned);
            evaluator.observe_block(2, ExternalSequenceBlockHash(2));
            [StorageTier::Device, StorageTier::HostPinned].map(|tier| {
                let first = &evaluator.visited[tier_index(tier)].first;
                (first.len(), first.capacity() > 1_000)
            })
        };
        assert_eq!(walk(), [(0, false), (0, false)]);

        store_device_checkpoint(&residency, worker, 1);
        assert_eq!(walk(), [(2, true), (0, false)]);

        residency.apply(&crate::testing::recurrent_store(
            worker,
            StorageTier::HostPinned,
            2,
        ));
        assert_eq!(walk(), [(2, true), (3, true)]);
    }

    #[test]
    fn a_tier_s_block_index_is_filled_only_to_the_depth_its_walk_reaches() {
        let residency = KvCacheGroupResidency::new();
        // Both tiers hold a checkpoint, so both are noted.
        let holder = WorkerWithDpRank::new(7, 0);
        residency.declare_layout(ResidencyOwner::worker(holder));
        for tier in [StorageTier::Device, StorageTier::HostPinned] {
            residency.apply(&crate::testing::recurrent_store(holder, tier, 1));
        }
        let mut evaluator = HybridPrefixEvaluator::new(&residency, None);
        evaluator.reserve_blocks(1_000);
        for position in 1..=3 {
            evaluator.observe_block(position, ExternalSequenceBlockHash(position as u64));
        }
        let device = &evaluator.visited[tier_index(StorageTier::Device)].first;
        assert_eq!(device.len(), 4);
        assert!(device.capacity() > 1_000);

        evaluator.on_tier(StorageTier::HostPinned);
        let host = &evaluator.visited[tier_index(StorageTier::HostPinned)].first;
        assert!(host.is_empty());
        assert!(host.capacity() > 1_000);
    }

    /// The chain read where the walk left it answers as the copied pairs do.
    #[test]
    fn a_walked_chain_reads_like_its_position_and_hash_pairs() {
        let first: Vec<_> = (1..=5u64)
            .map(|position| Some(ExternalSequenceBlockHash(position * 10)))
            .collect();
        let pairs: Vec<_> = (1..=5usize)
            .map(|position| (position, ExternalSequenceBlockHash(position as u64 * 10)))
            .collect();
        let pairs = pairs.as_slice();
        let walked = WalkedChain(&first);
        assert_eq!(walked.entries(), pairs.entries());
        for index in 0..5 {
            assert_eq!(walked.at(index), pairs.at(index));
        }
        for within in 0..=5 {
            for position in 0..=7 {
                assert_eq!(
                    walked.upper_bound(within, position),
                    pairs.upper_bound(within, position),
                    "within {within}, position {position}"
                );
            }
        }
    }

    #[test]
    fn device_only_side_predictions_score_nothing_and_trim_hints() {
        let hybrid = WorkerWithDpRank::new(7, 0);
        let dense = WorkerWithDpRank::new(8, 0);
        let residency = KvCacheGroupResidency::new();
        residency.declare_layout(ResidencyOwner::worker(hybrid));
        let mut evaluator = HybridPrefixEvaluator::new(&residency, None);
        evaluator.prepare_device(&MatchDetails::default());

        let mut merged = MatchDetails::default();
        merged.overlap_scores.scores.insert(hybrid, 3);
        merged.overlap_scores.scores.insert(dense, 3);
        merged.kv_transfer_candidates = Some(KvTransferCandidates {
            block_hashes: (1..=3).map(ExternalSequenceBlockHash).collect(),
            owner_prefix_blocks: vec![(hybrid.into(), 3), (dense.into(), 3)],
            source_intervals: Vec::new(),
            routing_snapshot: None,
        });
        evaluator.finish(&mut merged, &mut HashMap::new(), &Default::default());

        assert!(!merged.overlap_scores.scores.contains_key(&hybrid));
        assert_eq!(merged.overlap_scores.scores.get(&dense), Some(&3));
        let hints = merged.kv_transfer_candidates.unwrap();
        assert_eq!(hints.owner_prefix_blocks, vec![(dense.into(), 3)]);
        assert_eq!(hints.block_hashes.len(), 3);
    }

    #[test]
    fn current_checkpoints_after_clear_and_readd_are_used_across_tiers() {
        use crate::LowerTierContinuation;
        let worker = WorkerWithDpRank::new(7, 0);
        let owner = ResidencyOwner::worker(worker);
        for legacy_first in [false, true] {
            let residency = KvCacheGroupResidency::new();
            residency.declare_layout(owner);
            let gpu = crate::testing::recurrent_store(worker, StorageTier::Device, 2);
            let host = crate::testing::recurrent_store(worker, StorageTier::HostPinned, 2);
            residency.apply(&gpu);
            residency.apply(&host);
            let mut evaluator = HybridPrefixEvaluator::new(&residency, None);
            if legacy_first {
                evaluator.view.track_owner(owner);
            } else {
                evaluator.observe_worker(worker);
            }
            residency.clear_worker(worker);
            residency.apply(&gpu);
            residency.apply(&host);
            evaluator.observe_worker(worker);
            evaluator.observe_block(2, ExternalSequenceBlockHash(2));
            let mut raw = MatchDetails::default();
            raw.overlap_scores.scores.insert(worker, 3);
            evaluator.prepare_device(&raw);
            evaluator.on_tier(StorageTier::HostPinned);
            evaluator.observe_worker(worker);
            evaluator.observe_block(2, ExternalSequenceBlockHash(2));
            let mut lower = HashMap::from([(
                StorageTier::HostPinned,
                LowerTierMatchDetails {
                    hits: FxHashMap::from_iter([(worker, 3)]),
                    next_continuations: FxHashMap::from_iter([(
                        worker,
                        LowerTierContinuation::new(3, ExternalSequenceBlockHash(3)),
                    )]),
                    ..Default::default()
                },
            )]);
            evaluator.finish(&mut raw, &mut lower, &Default::default());
            assert_eq!(
                raw.overlap_scores.scores.get(&worker),
                Some(&2),
                "legacy_first={legacy_first}"
            );
            assert_eq!(lower[&StorageTier::HostPinned].hits[&worker], 2);
        }
    }

    #[test]
    fn lower_tier_credit_ends_at_the_deepest_checkpoint_within_the_hits() {
        use crate::LowerTierContinuation;
        let worker = WorkerWithDpRank::new(7, 0);
        let hash = ExternalSequenceBlockHash;
        // The device checkpoint is at 2. The host walk has already been
        // capped at its last complete object, but a checkpoint inside that
        // object must not displace an earlier eligible checkpoint.
        for (host_checkpoints, end, size, expected_hits) in [
            (&[3, 4][..], 4, 1usize, 2),
            (&[3][..], 4, 1, 1),
            (&[2][..], 4, 1, 0),
            (&[][..], 4, 1, 0),
            (&[3][..], 4, 4, 0),
            (&[4][..], 4, 4, 2),
            (&[4, 6][..], 8, 4, 2),
        ] {
            let snapshot = ResidencyRoutingSnapshot::default()
                .with_host_restore_blocks(worker, size.try_into().unwrap());
            let residency = KvCacheGroupResidency::new();
            residency.declare_layout(ResidencyOwner::worker(worker));
            store_device_checkpoint(&residency, worker, 2);
            for &position in host_checkpoints {
                residency.apply(&crate::testing::recurrent_store(
                    worker,
                    StorageTier::HostPinned,
                    position,
                ));
            }
            let mut evaluator = HybridPrefixEvaluator::new(&residency, None);
            evaluator.observe_worker(worker);
            for position in 1..=2 {
                evaluator.observe_block(position, hash(position as u64));
            }
            let mut raw = MatchDetails::default();
            raw.overlap_scores.scores.insert(worker, 2);
            raw.last_matched_hashes.insert(worker, hash(2));
            evaluator.prepare_device(&raw);
            evaluator.on_tier(StorageTier::HostPinned);
            evaluator.observe_worker(worker);
            for position in 3..=end {
                evaluator.observe_block(position, hash(position as u64));
            }
            let mut lower = HashMap::from([(
                StorageTier::HostPinned,
                LowerTierMatchDetails {
                    hits: FxHashMap::from_iter([(worker, end - 2)]),
                    next_continuations: FxHashMap::from_iter([(
                        worker,
                        LowerTierContinuation::new(end, hash(end as u64)),
                    )]),
                    kv_transfer_candidates: Some(KvTransferCandidates {
                        block_hashes: (1..=end as u64).map(hash).collect(),
                        owner_prefix_blocks: vec![(worker.into(), end)],
                        routing_snapshot: Some(std::sync::Arc::new(snapshot.clone())),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            )]);
            evaluator.finish(&mut raw, &mut lower, &snapshot);

            let context = format!("host checkpoints {host_checkpoints:?}");
            let host = &lower[&StorageTier::HostPinned];
            assert_eq!(host.hits[&worker], expected_hits, "{context}");
            assert_eq!(
                host.next_continuations[&worker].start_pos,
                2 + expected_hits,
                "{context}"
            );
            assert_eq!(
                host.next_continuations[&worker].last_matched_hash,
                Some(hash(2 + expected_hits as u64)),
                "{context}"
            );
            assert_eq!(raw.overlap_scores.scores[&worker], 2, "{context}");
            let hints = host.kv_transfer_candidates.as_ref().unwrap();
            assert_eq!(
                hints.owner_prefix_blocks,
                vec![(worker.into(), 2 + expected_hits)]
            );
            assert_eq!(hints.block_hashes.len(), 2 + expected_hits);
        }
    }

    #[test]
    fn a_predicted_device_checkpoint_is_not_credited_again_on_a_lower_tier() {
        use crate::LowerTierContinuation;
        use std::time::Duration;
        let worker = WorkerWithDpRank::new(7, 0);
        let request: Vec<_> = (11..=16).map(LocalBlockHash).collect();
        let chain: Vec<_> = compute_seq_hash_for_block(&request)
            .into_iter()
            .map(ExternalSequenceBlockHash)
            .collect();
        // The confirmed Device checkpoint is at block 2. The host walk goes
        // on over blocks 3 to 6, to a host checkpoint at block 6. A routing
        // decision predicts a Device checkpoint at `predicted`: Device then
        // credits the blocks up to it, and the host tier the ones after it.
        for (predicted, on_device, on_host) in [(None, 2, 4), (Some(4), 4, 2), (Some(6), 6, 0)] {
            let residency = KvCacheGroupResidency::new();
            residency.declare_layout(ResidencyOwner::worker(worker));
            for (tier, position) in [(StorageTier::Device, 2), (StorageTier::HostPinned, 6)] {
                residency.apply(&crate::testing::recurrent_store(
                    worker,
                    tier,
                    chain[position - 1].0,
                ));
            }
            if let Some(position) = predicted {
                residency.predict_checkpoint(
                    worker,
                    position,
                    chain[position - 1],
                    Duration::from_secs(60),
                );
            }
            let mut evaluator = HybridPrefixEvaluator::new(&residency, None);
            evaluator.observe_worker(worker);
            for position in 1..=2 {
                evaluator.observe_block(position, chain[position - 1]);
            }
            let mut raw = MatchDetails::default();
            raw.overlap_scores.scores.insert(worker, 2);
            raw.last_matched_hashes.insert(worker, chain[1]);
            evaluator.prepare_device(&raw);
            evaluator.on_tier(StorageTier::HostPinned);
            evaluator.observe_worker(worker);
            for position in 3..=6 {
                evaluator.observe_block(position, chain[position - 1]);
            }
            let mut lower = HashMap::from([(
                StorageTier::HostPinned,
                LowerTierMatchDetails {
                    hits: FxHashMap::from_iter([(worker, 4)]),
                    next_continuations: FxHashMap::from_iter([(
                        worker,
                        LowerTierContinuation::new(6, chain[5]),
                    )]),
                    ..Default::default()
                },
            )]);
            // The predict-on-route overlay holds all six blocks, and its
            // score is merged after the host walk.
            raw.overlap_scores.scores.insert(worker, 6);
            evaluator.finish_with_request(
                &mut raw,
                &mut lower,
                &Default::default(),
                Some(request.as_slice()),
            );

            let context = format!("predicted at {predicted:?}");
            let host = &lower[&StorageTier::HostPinned];
            let credit = (raw.overlap_scores.scores[&worker], host.hits[&worker]);
            assert_eq!(credit, (on_device, on_host), "{context}");
            // The cap is the host checkpoint, so the continuation stays.
            let next = &host.next_continuations[&worker];
            assert_eq!(next.start_pos, 6, "{context}");
            assert_eq!(next.last_matched_hash, Some(chain[5]), "{context}");
        }
    }

    #[test]
    fn lower_tier_walks_that_disagree_about_a_position_keep_both_hashes() {
        use crate::LowerTierContinuation;
        let first = WorkerWithDpRank::new(7, 0);
        let second = WorkerWithDpRank::new(8, 0);
        let hash = ExternalSequenceBlockHash;
        // Each worker reaches block 2 through its own hash and holds its host
        // checkpoint there.
        let walks = [(first, 21), (second, 22)];
        let residency = KvCacheGroupResidency::new();
        for (worker, at_two) in walks {
            residency.declare_layout(ResidencyOwner::worker(worker));
            residency.apply(&crate::testing::recurrent_store(
                worker,
                StorageTier::HostPinned,
                at_two,
            ));
        }
        let mut evaluator = HybridPrefixEvaluator::new(&residency, None);
        evaluator.prepare_device(&MatchDetails::default());
        evaluator.on_tier(StorageTier::HostPinned);
        for (worker, at_two) in walks {
            evaluator.observe_worker(worker);
            evaluator.observe_block(1, hash(at_two - 10));
            evaluator.observe_block(2, hash(at_two));
            evaluator.observe_block(3, hash(at_two + 10));
        }
        let mut raw = MatchDetails::default();
        let mut lower = HashMap::from([(
            StorageTier::HostPinned,
            LowerTierMatchDetails {
                hits: FxHashMap::from_iter(walks.map(|(worker, _)| (worker, 3))),
                next_continuations: FxHashMap::from_iter(walks.map(|(worker, at_two)| {
                    (worker, LowerTierContinuation::new(3, hash(at_two + 10)))
                })),
                ..Default::default()
            },
        )]);
        evaluator.finish(&mut raw, &mut lower, &Default::default());

        let host = &lower[&StorageTier::HostPinned];
        for (worker, at_two) in walks {
            assert_eq!(host.hits[&worker], 2, "{worker:?}");
            assert_eq!(
                host.next_continuations[&worker].last_matched_hash,
                Some(hash(at_two)),
                "{worker:?}"
            );
        }
    }

    #[test]
    fn a_worker_first_read_as_dense_stays_dense_when_entering_lower_tiers() {
        use crate::LowerTierContinuation;
        let worker = WorkerWithDpRank::new(7, 0);
        let residency = KvCacheGroupResidency::new();
        let mut evaluator = HybridPrefixEvaluator::new(&residency, None);
        evaluator.observe_worker(worker);
        let mut raw = MatchDetails::default();
        raw.overlap_scores.scores.insert(worker, 3);
        // The query reads the worker here, before it registers.
        evaluator.prepare_device(&raw);
        residency.declare_layout(ResidencyOwner::worker(worker));
        residency.apply(&crate::testing::recurrent_store(
            worker,
            StorageTier::HostPinned,
            2,
        ));
        evaluator.on_tier(StorageTier::HostPinned);
        evaluator.observe_worker(worker);
        evaluator.observe_block(2, ExternalSequenceBlockHash(2));
        let mut lower = HashMap::from([(
            StorageTier::HostPinned,
            LowerTierMatchDetails {
                hits: FxHashMap::from_iter([(worker, 3)]),
                next_continuations: FxHashMap::from_iter([(
                    worker,
                    LowerTierContinuation::new(3, ExternalSequenceBlockHash(3)),
                )]),
                ..Default::default()
            },
        )]);
        evaluator.finish(&mut raw, &mut lower, &Default::default());
        assert_eq!(raw.overlap_scores.scores.get(&worker), Some(&3));
        assert_eq!(lower[&StorageTier::HostPinned].hits[&worker], 3);
        assert!(!evaluator.workers[&worker].is_hybrid);
    }

    #[test]
    fn device_checkpoint_presence_requires_the_exact_owner_and_uses_current_state() {
        let worker = WorkerWithDpRank::new(7, 0);
        let other = WorkerWithDpRank::new(8, 0);
        for stale in [false, true] {
            let residency = KvCacheGroupResidency::new();
            residency.declare_layout(ResidencyOwner::worker(worker));
            let source = if stale { worker } else { other };
            let event = crate::testing::recurrent_store(source, StorageTier::Device, 2);
            residency.apply(&event);
            let mut evaluator = HybridPrefixEvaluator::new(&residency, None);
            evaluator.observe_worker(worker);
            if stale {
                residency.clear_worker(worker);
                residency.apply(&event);
            }
            evaluator.observe_block(2, ExternalSequenceBlockHash(2));

            let mut raw = MatchDetails::default();
            raw.overlap_scores.scores.insert(worker, 3);
            raw.last_matched_hashes
                .insert(worker, ExternalSequenceBlockHash(3));
            evaluator.prepare_device(&raw);
            evaluator.finish(&mut raw, &mut HashMap::new(), &Default::default());
            let expected = if stale { 2 } else { 0 };
            assert_eq!(
                raw.overlap_scores.scores.get(&worker).copied().unwrap_or(0),
                expected
            );
        }
    }

    #[tokio::test]
    async fn device_membership_changes_before_observation_use_the_current_complete_owners() {
        use crate::ConcurrentRadixTreeCompressed;
        use crate::prelude::{
            KvCacheEventData, KvCacheRemoveData, LocalBlockHash, RouterEvent,
            compute_seq_hash_for_block,
        };
        use crate::{RadixTree, ThreadPoolIndexer};

        struct InterleavingObserver<'a> {
            evaluator: HybridPrefixEvaluator,
            residency: &'a KvCacheGroupResidency,
            updates: Vec<RouterEvent>,
        }

        impl MatchObserver for InterleavingObserver<'_> {
            fn observe_worker(&mut self, worker: WorkerWithDpRank) {
                self.evaluator.observe_worker(worker);
            }

            fn observe_cache_owner(&mut self, owner: ResidencyOwnerKey) {
                self.evaluator.observe_cache_owner(owner);
            }

            fn observe_block(&mut self, position: usize, hash: ExternalSequenceBlockHash) {
                if position == 2 {
                    for event in self.updates.drain(..) {
                        self.residency.apply(&event);
                    }
                }
                self.evaluator.observe_block(position, hash);
            }
        }

        let first = WorkerWithDpRank::new(7, 0);
        let second = WorkerWithDpRank::new(8, 0);
        let sequence: Vec<_> = (11..=13).map(LocalBlockHash).collect();
        let hashes: Vec<_> = compute_seq_hash_for_block(&sequence)
            .into_iter()
            .map(ExternalSequenceBlockHash)
            .collect();
        for concurrent in [false, true] {
            for mutation in ["unchanged", "add_owner", "remove", "remove_readd"] {
                let residency = KvCacheGroupResidency::new();
                for worker in [first, second] {
                    residency.declare_layout(ResidencyOwner::worker(worker));
                }
                let checkpoint = |worker, position: usize| {
                    crate::testing::recurrent_store(
                        worker,
                        StorageTier::Device,
                        hashes[position - 1].0,
                    )
                };
                residency.apply(&checkpoint(first, 1));
                residency.apply(&checkpoint(first, 2));
                let updates = match mutation {
                    "add_owner" => vec![checkpoint(second, 2)],
                    "remove" | "remove_readd" => {
                        let stored = checkpoint(first, 2);
                        let mut removed = stored.clone();
                        removed.event.data = KvCacheEventData::Removed(KvCacheRemoveData {
                            block_hashes: vec![hashes[1]],
                        });
                        if mutation == "remove" {
                            vec![removed]
                        } else {
                            vec![removed, stored]
                        }
                    }
                    _ => Vec::new(),
                };
                let mut observer = InterleavingObserver {
                    evaluator: HybridPrefixEvaluator::new(&residency, None),
                    residency: &residency,
                    updates,
                };
                let events = [first, second].map(|worker| {
                    crate::testing::make_store_event(worker.worker_id, &[11, 12, 13])
                });
                let mut raw = if concurrent {
                    let indexer =
                        ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 2, 4);
                    for event in events {
                        indexer.apply_event_and_wait(event).await.unwrap();
                    }
                    indexer.backend().find_match_details_impl_with_observer(
                        &sequence,
                        false,
                        true,
                        &mut observer,
                    )
                } else {
                    let mut tree = RadixTree::new();
                    for event in events {
                        tree.apply_event(event).unwrap();
                    }
                    tree.find_match_details_with_observer(
                        sequence.clone(),
                        false,
                        true,
                        &mut observer,
                    )
                };
                let context = format!("concurrent={concurrent} mutation={mutation}");
                assert_eq!(raw.overlap_scores.scores[&first], 3, "{context}");
                assert_eq!(raw.overlap_scores.scores[&second], 3, "{context}");
                observer.evaluator.prepare_device(&raw);
                observer
                    .evaluator
                    .finish(&mut raw, &mut HashMap::new(), &Default::default());

                let expected = if mutation == "remove" { 1 } else { 2 };
                let second_expected = if mutation == "add_owner" { 2 } else { 0 };
                assert_eq!(
                    raw.overlap_scores.scores.get(&first),
                    Some(&expected),
                    "{context}"
                );
                assert_eq!(
                    raw.overlap_scores.scores.get(&second).copied().unwrap_or(0),
                    second_expected,
                    "{context}"
                );
                assert_eq!(
                    raw.last_matched_hashes[&first],
                    hashes[expected as usize - 1],
                    "{context}"
                );
                let hints = raw.kv_transfer_candidates.unwrap();
                assert_eq!(hints.block_hashes, hashes[..expected as usize], "{context}");
                assert!(
                    hints
                        .owner_prefix_blocks
                        .contains(&(first.into(), expected as usize)),
                    "{context}"
                );
                assert_eq!(
                    hints.owner_prefix_blocks.len(),
                    if second_expected > 0 { 2 } else { 1 },
                    "{context}"
                );
                if second_expected > 0 {
                    assert!(
                        hints
                            .owner_prefix_blocks
                            .contains(&(second.into(), second_expected as usize)),
                        "{context}"
                    );
                }
            }
        }
    }

    #[test]
    fn cache_owner_hint_cannot_borrow_its_attachment_workers_gpu_checkpoint() {
        use crate::prelude::{ResidencyOwnerKeyExt, ResidencyProjection};
        use dynamo_router_protocol::identity::{
            CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
            RoutingScopeId, StableDpSlotId,
        };
        let owner = CacheOwnerId::new(
            PoolId::new(
                IndexerDomainId::new(
                    CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                    RoutingScopeId::new([2; 16], IdentitySource::Explicit),
                ),
                ClusterId::new(3),
            ),
            StableDpSlotId::new([4; 16], IdentitySource::Explicit),
        );
        let worker = WorkerWithDpRank::new(7, 0);
        let snapshot = ResidencyRoutingSnapshot::from_projection(
            ResidencyProjection::new([(owner, worker)]).unwrap(),
        );
        let table = KvCacheGroupResidency::new();
        let mut evaluator = HybridPrefixEvaluator::new(&table, None);
        let state = evaluator.worker_state(worker);
        state.checkpoint = Checkpoint {
            position: 2,
            hash: ExternalSequenceBlockHash(2),
        };
        state.resume_cap = Some(4);
        assert_eq!(
            evaluator.source_cap(
                KvTransferCandidateSource::CacheOwner(
                    ResidencyOwner::cache_owner(owner).compact_key()
                ),
                Some(&snapshot),
                4,
                StorageTier::HostPinned,
                0
            ),
            Some(0)
        );
    }

    #[test]
    fn projected_host_hint_needs_a_checkpoint_inside_the_route_cap() {
        use crate::prelude::{ResidencyOwnerKeyExt, ResidencyProjection, RouterEvent};
        let worker = WorkerWithDpRank::new(7, 0);
        let owner = crate::testing::cache_owner();
        let key = ResidencyOwner::cache_owner(owner).compact_key();
        let snapshot = ResidencyRoutingSnapshot::from_projection(
            ResidencyProjection::new([(owner, worker)]).unwrap(),
        )
        .with_host_restore_blocks(worker, 4usize.try_into().unwrap());
        let table = KvCacheGroupResidency::new();
        let tier = StorageTier::HostPinned;
        for pos in [4, 6] {
            let stored = crate::testing::recurrent_store(worker, tier, pos);
            let mut event = RouterEvent::with_cache_owner(7, stored.event, tier, owner);
            event.kv_cache_group = stored.kv_cache_group;
            table.apply(&event);
        }
        let mut evaluator = HybridPrefixEvaluator::new(&table, None);
        evaluator.on_tier(tier);
        evaluator.observe_cache_owner(key);
        for pos in 1..=8 {
            evaluator.observe_block(pos, ExternalSequenceBlockHash(pos as u64));
        }
        let source = KvTransferCandidateSource::CacheOwner(key);
        for (cap, expected) in [(8, 4), (6, 4), (2, 0)] {
            evaluator.worker_state(worker).resume_cap = Some(cap);
            assert_eq!(
                evaluator.source_cap(source, Some(&snapshot), 8, tier, 0),
                Some(expected)
            );
        }
    }

    #[test]
    fn suffix_only_hybrid_hint_source_requires_its_own_checkpoint() {
        let residency = KvCacheGroupResidency::new();
        let hybrid = WorkerWithDpRank::new(7, 0);
        let dense = WorkerWithDpRank::new(8, 0);
        residency.declare_layout(ResidencyOwner::worker(hybrid));
        let mut evaluator = HybridPrefixEvaluator::new(&residency, None);
        // As the lower-tier walk announces the owner of a hit.
        evaluator.on_tier(StorageTier::HostPinned);
        evaluator.observe_worker(hybrid);
        let details = LowerTierMatchDetails {
            kv_transfer_extensions: Some(KvTransferExtensions {
                source_intervals: vec![
                    KvTransferSourceInterval {
                        source: hybrid.into(),
                        start: 1,
                        end: 3,
                    },
                    KvTransferSourceInterval {
                        source: dense.into(),
                        start: 1,
                        end: 3,
                    },
                ],
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut tiers = HashMap::from([(StorageTier::HostPinned, details)]);
        evaluator.finish(
            &mut MatchDetails::default(),
            &mut tiers,
            &ResidencyRoutingSnapshot::default(),
        );
        let intervals = &tiers[&StorageTier::HostPinned]
            .kv_transfer_extensions
            .as_ref()
            .unwrap()
            .source_intervals;
        assert_eq!(intervals.len(), 1);
        assert_eq!(intervals[0].source, dense.into());
    }

    /// The hint sources of one tier are settled together, and each is capped
    /// at its own deepest checkpoint in the range its hint asks about: one
    /// owner asked about several ranges, a source and range named twice, and
    /// owners with no checkpoint in range. The owners without a checkpoint
    /// keep sources waiting, and a worker that no hint names holds a
    /// checkpoint on blocks 3 to 6: after the records at 6, 5 and 4 the
    /// settle indexes the queries by asker, and settles block 2 through
    /// that index.
    #[test]
    fn lower_tier_hint_sources_are_capped_at_their_own_checkpoints_together() {
        let hash = ExternalSequenceBlockHash;
        let deep = WorkerWithDpRank::new(7, 0);
        let shallow = WorkerWithDpRank::new(8, 0);
        let dense = WorkerWithDpRank::new(9, 0);
        let unasked = WorkerWithDpRank::new(10, 0);
        let bare: Vec<_> = (20..24).map(|id| WorkerWithDpRank::new(id, 0)).collect();
        let residency = KvCacheGroupResidency::new();
        for (worker, checkpoints) in [
            (deep, &[2, 5][..]),
            (shallow, &[2][..]),
            (unasked, &[3, 4, 5, 6][..]),
        ] {
            for &position in checkpoints {
                residency.apply(&crate::testing::recurrent_store(
                    worker,
                    StorageTier::HostPinned,
                    position,
                ));
            }
        }
        for &worker in &bare {
            residency.declare_layout(ResidencyOwner::worker(worker));
        }
        let mut evaluator = HybridPrefixEvaluator::new(&residency, None);
        // As the lower-tier walk announces the owners of its hits and the
        // blocks it visits.
        evaluator.on_tier(StorageTier::HostPinned);
        for &worker in [deep, shallow].iter().chain(&bare) {
            evaluator.observe_worker(worker);
        }
        for position in 1..=6 {
            evaluator.observe_block(position, hash(position as u64));
        }
        let interval = |source: WorkerWithDpRank, start, end| KvTransferSourceInterval {
            source: source.into(),
            start,
            end,
        };
        let details = LowerTierMatchDetails {
            kv_transfer_candidates: Some(KvTransferCandidates {
                block_hashes: (1..=6).map(hash).collect(),
                owner_prefix_blocks: vec![(deep.into(), 6), (shallow.into(), 3)],
                ..Default::default()
            }),
            kv_transfer_extensions: Some(KvTransferExtensions {
                owner_prefix_blocks: [deep, shallow, dense]
                    .iter()
                    .chain(&bare)
                    .map(|&worker| (worker.into(), 6))
                    .collect(),
                source_intervals: vec![
                    interval(deep, 2, 6),
                    interval(deep, 0, 4),
                    // No checkpoint in (5, 6].
                    interval(deep, 5, 6),
                    interval(shallow, 0, 6),
                    interval(shallow, 0, 6),
                    interval(bare[0], 0, 6),
                    interval(dense, 0, 6),
                ],
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut tiers = HashMap::from([(StorageTier::HostPinned, details)]);
        evaluator.finish(
            &mut MatchDetails::default(),
            &mut tiers,
            &ResidencyRoutingSnapshot::default(),
        );
        let host = &tiers[&StorageTier::HostPinned];
        let hints = host.kv_transfer_candidates.as_ref().unwrap();
        assert_eq!(
            hints.owner_prefix_blocks,
            vec![(deep.into(), 5), (shallow.into(), 2)]
        );
        assert_eq!(hints.block_hashes.len(), 5);
        let extensions = host.kv_transfer_extensions.as_ref().unwrap();
        // A worker that is not hybrid keeps its hint as it is.
        assert_eq!(
            extensions.owner_prefix_blocks,
            FxHashMap::from_iter([(deep.into(), 5), (shallow.into(), 2), (dense.into(), 6)])
        );
        assert_eq!(
            extensions.source_intervals,
            vec![
                interval(deep, 2, 5),
                interval(deep, 0, 2),
                interval(shallow, 0, 2),
                interval(shallow, 0, 2),
                interval(dense, 0, 6),
            ]
        );
        let settled = &evaluator.lower_queries[tier_index(StorageTier::HostPinned)];
        // The settle did index the queries by asker: an asker with several
        // queries has them linked.
        assert!(settled.iter().any(|query| query.same_asker != NO_QUERY));
        // The index names every query of an asker. The one that had passed
        // its floor at block 5 was not credited at block 2.
        let past_floor = settled
            .iter()
            .find(|query| query.asker == Asker::Worker(deep) && query.floor == 5)
            .unwrap();
        assert_eq!(past_floor.point.position, 0);
    }

    /// A query is not credited at or below its floor, and a query that
    /// passes its floor does not end the pass for the ones still waiting.
    /// One source is asked about block 6 alone and holds its checkpoint at
    /// block 5. The other source's checkpoint is at block 2.
    #[test]
    fn lower_tier_query_past_its_floor_gets_no_credit_and_does_not_end_the_pass() {
        let hash = ExternalSequenceBlockHash;
        let below = WorkerWithDpRank::new(7, 0);
        let shallow = WorkerWithDpRank::new(8, 0);
        let residency = KvCacheGroupResidency::new();
        for (worker, position) in [(below, 5), (shallow, 2)] {
            residency.apply(&crate::testing::recurrent_store(
                worker,
                StorageTier::HostPinned,
                position,
            ));
        }
        let mut evaluator = HybridPrefixEvaluator::new(&residency, None);
        evaluator.on_tier(StorageTier::HostPinned);
        for worker in [below, shallow] {
            evaluator.observe_worker(worker);
        }
        for position in 1..=6 {
            evaluator.observe_block(position, hash(position as u64));
        }
        let interval = |source: WorkerWithDpRank, start, end| KvTransferSourceInterval {
            source: source.into(),
            start,
            end,
        };
        let details = LowerTierMatchDetails {
            kv_transfer_extensions: Some(KvTransferExtensions {
                source_intervals: vec![interval(below, 5, 6), interval(shallow, 0, 6)],
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut tiers = HashMap::from([(StorageTier::HostPinned, details)]);
        evaluator.finish(
            &mut MatchDetails::default(),
            &mut tiers,
            &ResidencyRoutingSnapshot::default(),
        );
        let intervals = &tiers[&StorageTier::HostPinned]
            .kv_transfer_extensions
            .as_ref()
            .unwrap()
            .source_intervals;
        assert_eq!(*intervals, vec![interval(shallow, 0, 2)]);
        let settled = &evaluator.lower_queries[tier_index(StorageTier::HostPinned)];
        let points: Vec<_> = settled.iter().map(|query| query.point.position).collect();
        assert_eq!(points, [0, 2]);
    }

    /// One pass settles a tier's worker hits and what its hints ask: a worker
    /// that has hits and is also a hint's source gets each answer for its own
    /// range, beside a source that only the hint names.
    #[test]
    fn lower_tier_hits_and_hint_sources_are_settled_by_one_pass() {
        use crate::LowerTierContinuation;
        let hash = ExternalSequenceBlockHash;
        let walker = WorkerWithDpRank::new(7, 0);
        let source = WorkerWithDpRank::new(8, 0);
        let residency = KvCacheGroupResidency::new();
        for (worker, checkpoints) in [(walker, &[2, 5][..]), (source, &[3][..])] {
            for &position in checkpoints {
                residency.apply(&crate::testing::recurrent_store(
                    worker,
                    StorageTier::HostPinned,
                    position,
                ));
            }
        }
        let mut evaluator = HybridPrefixEvaluator::new(&residency, None);
        evaluator.on_tier(StorageTier::HostPinned);
        for worker in [walker, source] {
            evaluator.observe_worker(worker);
        }
        for position in 1..=6 {
            evaluator.observe_block(position, hash(position as u64));
        }
        let details = LowerTierMatchDetails {
            // The walker's host hits are blocks 3 to 6.
            hits: FxHashMap::from_iter([(walker, 4)]),
            next_continuations: FxHashMap::from_iter([(
                walker,
                LowerTierContinuation::new(6, hash(6)),
            )]),
            kv_transfer_candidates: Some(KvTransferCandidates {
                block_hashes: (1..=6).map(hash).collect(),
                owner_prefix_blocks: vec![(walker.into(), 4), (source.into(), 6)],
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut tiers = HashMap::from([(StorageTier::HostPinned, details)]);
        evaluator.finish(
            &mut MatchDetails::default(),
            &mut tiers,
            &ResidencyRoutingSnapshot::default(),
        );
        // The walker's hits end at its checkpoint at block 5. Its hint asks
        // about blocks 1 to 4, where its checkpoint is at block 2.
        let host = &tiers[&StorageTier::HostPinned];
        assert_eq!(host.hits[&walker], 3);
        assert_eq!(host.next_continuations[&walker].start_pos, 5);
        let hints = host.kv_transfer_candidates.as_ref().unwrap();
        assert_eq!(
            hints.owner_prefix_blocks,
            vec![(walker.into(), 2), (source.into(), 3)]
        );
        assert_eq!(hints.block_hashes.len(), 3);
        // The walker's hits, then the two sources, from one pass.
        let settled = &evaluator.lower_queries[tier_index(StorageTier::HostPinned)];
        let points: Vec<_> = settled.iter().map(|query| query.point.position).collect();
        assert_eq!(points, [5, 2, 3]);
    }

    /// A transfer hint names a cache owner by its key. A hybrid cache owner
    /// that the lookup tracked is capped at its own checkpoint, settled with
    /// its tier's queries. A cache owner the table does not know keeps its
    /// hint.
    #[test]
    fn lower_tier_hint_caps_a_tracked_hybrid_cache_owner_at_its_checkpoint() {
        use crate::prelude::{ResidencyOwnerKeyExt, RouterEvent};
        use dynamo_router_protocol::identity::{
            CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
            RoutingScopeId, StableDpSlotId,
        };
        let cache_owner = |slot: u8| {
            CacheOwnerId::new(
                PoolId::new(
                    IndexerDomainId::new(
                        CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                        RoutingScopeId::new([2; 16], IdentitySource::Explicit),
                    ),
                    ClusterId::new(3),
                ),
                StableDpSlotId::new([slot; 16], IdentitySource::Explicit),
            )
        };
        let hybrid = cache_owner(4);
        let hybrid_key = ResidencyOwner::cache_owner(hybrid).compact_key();
        let unknown_key = ResidencyOwner::cache_owner(cache_owner(5)).compact_key();
        let residency = KvCacheGroupResidency::new();
        let stored = crate::testing::recurrent_store(
            WorkerWithDpRank::new(7, 0),
            StorageTier::HostPinned,
            2,
        );
        let mut event =
            RouterEvent::with_cache_owner(7, stored.event, StorageTier::HostPinned, hybrid);
        event.kv_cache_group = stored.kv_cache_group;
        residency.apply(&event);
        let mut evaluator = HybridPrefixEvaluator::new(&residency, None);
        // As the lower-tier walk announces its hint sources and the blocks
        // it visits.
        evaluator.on_tier(StorageTier::HostPinned);
        evaluator.observe_cache_owner(hybrid_key);
        evaluator.observe_cache_owner(unknown_key);
        for position in 1..=4 {
            evaluator.observe_block(position, ExternalSequenceBlockHash(position as u64));
        }
        let hybrid_source = KvTransferCandidateSource::CacheOwner(hybrid_key);
        let unknown_source = KvTransferCandidateSource::CacheOwner(unknown_key);
        let details = LowerTierMatchDetails {
            kv_transfer_candidates: Some(KvTransferCandidates {
                block_hashes: (1..=4).map(ExternalSequenceBlockHash).collect(),
                owner_prefix_blocks: vec![(hybrid_source, 4), (unknown_source, 3)],
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut tiers = HashMap::from([(StorageTier::HostPinned, details)]);
        evaluator.finish(
            &mut MatchDetails::default(),
            &mut tiers,
            &ResidencyRoutingSnapshot::default(),
        );
        let hints = tiers[&StorageTier::HostPinned]
            .kv_transfer_candidates
            .as_ref()
            .unwrap();
        assert_eq!(
            hints.owner_prefix_blocks,
            vec![(hybrid_source, 2), (unknown_source, 3)]
        );
        assert_eq!(hints.block_hashes.len(), 3);
        // Only the hybrid source asked, and it was settled with the tier's
        // queries: the trim found its answer there.
        let settled = &evaluator.lower_queries[tier_index(StorageTier::HostPinned)];
        assert_eq!(settled.len(), 1);
        assert_eq!(settled[0].asker, Asker::CacheOwner(0));
        assert_eq!(settled[0].point.position, 2);
    }

    #[tokio::test]
    async fn single_and_concurrent_use_only_complete_visited_checkpoint_boundaries() {
        use crate::backend::Indexer;
        use crate::prelude::*;
        use crate::{ConcurrentRadixTreeCompressed, ThreadPoolIndexer};
        use crate::{KvIndexer, KvIndexerMetrics, LowerTierIndexers};
        use std::sync::Arc;
        use tokio_util::sync::CancellationToken;
        for concurrent in [false, true] {
            let lower_tier = LowerTierIndexers::new(1, 4);
            let indexer = if concurrent {
                Indexer::Concurrent {
                    primary: Arc::new(ThreadPoolIndexer::new(
                        ConcurrentRadixTreeCompressed::new(),
                        1,
                        4,
                    )),
                    lower_tier,
                    approx: None,
                    primary_records_routing_decisions: false,
                    session_updates: None,
                }
            } else {
                Indexer::Single {
                    primary: KvIndexer::new(
                        CancellationToken::new(),
                        4,
                        Arc::new(KvIndexerMetrics::new_unregistered()),
                    ),
                    lower_tier,
                    approx: None,
                    primary_records_routing_decisions: false,
                    session_updates: None,
                }
            };
            let worker = WorkerWithDpRank::new(27, 0);
            let locals: Vec<_> = (11..=18).map(LocalBlockHash).collect();
            let hashes: Vec<_> = compute_seq_hash_for_block(&locals)
                .into_iter()
                .map(ExternalSequenceBlockHash)
                .collect();
            indexer.declare_recurrent_layout(worker);
            let stored = RouterEvent::new(
                27,
                KvCacheEvent {
                    event_id: 1,
                    dp_rank: 0,
                    data: KvCacheEventData::Stored(KvCacheStoreData {
                        parent_hash: None,
                        start_position: None,
                        blocks: locals
                            .iter()
                            .zip(&hashes)
                            .map(|(&tokens_hash, &block_hash)| KvCacheStoredBlockData {
                                block_hash,
                                tokens_hash,
                                mm_extra_info: None,
                            })
                            .collect(),
                    }),
                },
            );
            indexer.try_apply_event(stored).await.unwrap();
            indexer.dump_events().await.unwrap();
            assert!(
                indexer
                    .find_primary_match_details(locals.clone())
                    .await
                    .unwrap()
                    .overlap_scores
                    .scores
                    .is_empty()
            );
            let checkpoint = |hash, tier| {
                RouterEvent::with_storage_tier(
                    27,
                    KvCacheEvent {
                        event_id: 2,
                        dp_rank: 0,
                        data: KvCacheEventData::Stored(KvCacheStoreData {
                            parent_hash: None,
                            start_position: None,
                            blocks: vec![KvCacheStoredBlockData {
                                block_hash: hash,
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
            };
            // A state outside the matched attention path never proves reuse.
            indexer
                .try_apply_event(checkpoint(
                    ExternalSequenceBlockHash(999),
                    StorageTier::Device,
                ))
                .await
                .unwrap();
            // A checkpoint in host memory is not one on the device. Groups that
            // are split across tiers never get this far: the worker publishes a
            // checkpoint only once every group is resident in one tier.
            indexer
                .try_apply_event(checkpoint(hashes[1], StorageTier::HostPinned))
                .await
                .unwrap();
            // The dump waits for the checkpoint lanes.
            indexer.dump_events().await.unwrap();
            assert!(
                indexer
                    .find_primary_match_details(locals.clone())
                    .await
                    .unwrap()
                    .overlap_scores
                    .scores
                    .is_empty(),
                "vLLM cannot resume on the GPU from a state held in host memory"
            );
            indexer
                .try_apply_event(checkpoint(hashes[1], StorageTier::Device))
                .await
                .unwrap();
            indexer
                .try_apply_event(checkpoint(hashes[5], StorageTier::Device))
                .await
                .unwrap();
            indexer.dump_events().await.unwrap();
            for (limit, expected) in [(None, 6), (Some(5), 2), (Some(0), 0)] {
                let result = indexer
                    .find_primary_match_details_with_limit(locals.clone(), limit)
                    .await
                    .unwrap();
                assert_eq!(
                    result
                        .overlap_scores
                        .scores
                        .get(&worker)
                        .copied()
                        .unwrap_or(0),
                    expected,
                    "concurrent={concurrent} limit={limit:?}"
                );
            }
            let partial = indexer
                .find_primary_match_details(locals[..4].to_vec())
                .await
                .unwrap();
            assert_eq!(partial.overlap_scores.scores[&worker], 2);
        }
    }
}
