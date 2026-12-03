// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use rustc_hash::FxHashMap;
use std::cell::OnceCell;
use std::collections::HashMap;
use std::time::Instant;

use super::forward_prefix::{ForwardDeviceEvaluator, MatchedChain, Pending};
use super::kv_cache_groups::tier_index;
use super::{
    CheckpointLayout, CheckpointReadView, KvCacheGroupResidency, LowerTierContinuation,
    LowerTierMatchDetails, MatchDetails, MatchEdge, MatchObserver,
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
    captured: Option<CheckpointLayout>,
    checkpoint: Checkpoint,
    resume_cap: Option<usize>,
    /// The worker's shallowest predicted position, as `prepare_device` read
    /// it with the rest of the worker's summary. `None` for a worker first
    /// seen later: the view is asked then.
    predicted_from: Option<usize>,
}

impl DeviceWorkerState {
    fn new(captured: Option<CheckpointLayout>) -> Self {
        Self {
            captured,
            checkpoint: Checkpoint::ZERO,
            resume_cap: None,
            predicted_from: None,
        }
    }

    fn checkpoint(&self, end: usize, floor: usize) -> Option<Checkpoint> {
        self.captured?;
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

/// One owner's question on a lower tier: its deepest checkpoint among the
/// tier's visited blocks in `(floor, end]`. A hybrid worker asks it for its
/// hits, and a transfer hint for each of its sources.
struct LowerQuery {
    owner: ResidencyOwner,
    end: usize,
    floor: usize,
    /// The checkpoint, once settled; `ZERO` if the owner holds none.
    point: Checkpoint,
    /// Settled, or past its floor.
    done: bool,
    /// The previous query of the same owner, set when the settle indexes the
    /// queries by owner.
    same_owner: Option<u32>,
}

impl LowerQuery {
    fn new(owner: ResidencyOwner, end: usize, floor: usize) -> Self {
        Self {
            owner,
            end,
            floor,
            point: Checkpoint::ZERO,
            done: false,
            same_owner: None,
        }
    }
}

/// What a transfer hint asks about one of its sources on a lower tier, as
/// `(owner, end, floor)`: see [`LowerQuery`].
type HintQuery = (ResidencyOwner, usize, usize);

/// Caps hybrid workers at their checkpoints across the Device and lower tiers.
///
/// The tier walks only note which blocks they visited. Checkpoint records are
/// read afterwards, outside the tree guards. Workers are settled together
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
    /// The checkpoint each transfer hint source is capped at on a lower
    /// tier, by what the hint asks. A tier's sources are settled together,
    /// by [`Self::settle_hint_sources`], before its hints are trimmed.
    hint_points: [FxHashMap<HintQuery, Checkpoint>; 4],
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
            hint_points: Default::default(),
        }
    }

    /// Size the block index for a query of `blocks` blocks before the walk
    /// takes any tree guard.
    pub(crate) fn reserve_blocks(&mut self, blocks: usize) {
        self.blocks = blocks.min(self.max_blocks);
        self.size_tier(StorageTier::Device);
    }

    /// See [`CheckpointReadView::release_guard`].
    pub(crate) fn release_guard(&mut self) {
        self.view.release_guard();
    }

    /// Reserve the tier's block index for the whole query without filling
    /// it. A walk extends it to the depth it reaches, with no allocation
    /// under a tree guard.
    fn size_tier(&mut self, tier: StorageTier) {
        let first = &mut self.visited[tier_index(tier)].first;
        if self.blocks > 0 {
            first.reserve((self.blocks + 1).saturating_sub(first.len()));
        }
    }

    fn worker_state(&mut self, worker: WorkerWithDpRank) -> &mut DeviceWorkerState {
        self.workers.entry(worker).or_insert_with(|| {
            // Read, not tracked in the view: this map answers for the worker.
            DeviceWorkerState::new(self.view.capture_layout(ResidencyOwner::worker(worker)))
        })
    }

    pub(crate) fn on_tier(&mut self, tier: StorageTier) {
        self.tier = tier;
        self.size_tier(tier);
    }

    fn layout(&self, owner: ResidencyOwner) -> Option<CheckpointLayout> {
        if let Some(worker) = owner.as_worker()
            && let Some(state) = self.workers.get(&worker)
        {
            return state.captured;
        }
        self.view.layout(owner)
    }

    fn checkpoint(
        &self,
        owner: ResidencyOwner,
        tier: StorageTier,
        end: usize,
        floor: usize,
    ) -> Option<Checkpoint> {
        let end = end.min(self.max_blocks);
        if tier == StorageTier::Device
            && let Some(worker) = owner.as_worker()
            && let Some(state) = self.workers.get(&worker)
        {
            return state.checkpoint(end, floor);
        }
        self.layout(owner)?;
        if tier == StorageTier::Device {
            return Some(Checkpoint::ZERO);
        }
        Some(self.latest_checkpoint(owner, tier, end, floor))
    }

    /// The deepest visited block of a lower `tier` in `(floor, end]` where
    /// `owner` holds a complete checkpoint, for any owner and range.
    fn latest_checkpoint(
        &self,
        owner: ResidencyOwner,
        tier: StorageTier,
        end: usize,
        floor: usize,
    ) -> Checkpoint {
        if let Some(&point) = self.hint_points[tier_index(tier)].get(&(owner, end, floor)) {
            return point;
        }
        // Not one of the sources that were settled together: settle it alone.
        let mut query = [LowerQuery::new(owner, end, floor)];
        self.settle_lower(tier, &mut query);
        query[0].point
    }

    /// Settle, in one pass down the blocks `tier`'s walks visited, the
    /// checkpoint that each transfer hint source of `details` is capped at.
    ///
    /// The trims ask [`Self::latest_checkpoint`] one source at a time.
    /// Settled here first, the sources share the record reads: a record is
    /// read at most once, only while a source is waiting at its block, and
    /// reading stops when none is. A read costs about the smaller of the
    /// record's owners and the sources still waiting, so a source that holds
    /// no checkpoint in its range keeps the pass going down to its floor.
    fn settle_hint_sources(&mut self, tier: StorageTier, details: &LowerTierMatchDetails) {
        // With no checkpoint on the tier, every answer is "none" and
        // `latest_checkpoint` gives it without a read.
        if !self.view.tier_has_checkpoints(tier) {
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
        let mut points = std::mem::take(&mut self.hint_points[tier_index(tier)]);
        let mut asked: Vec<HintQuery> = Vec::new();
        let mut queries = Vec::new();
        for (source, end, floor) in prefixes.chain(extended).chain(intervals) {
            let owner = match source {
                KvTransferCandidateSource::Worker(worker) => Some(ResidencyOwner::worker(worker)),
                KvTransferCandidateSource::CacheOwner(key) => self.view.owner_for_key(key),
            };
            // Only a known hybrid owner is capped at a checkpoint.
            let Some(owner) = owner.filter(|&owner| self.layout(owner).is_some()) else {
                continue;
            };
            let query = (owner, end.min(self.max_blocks), floor);
            // Hints of one tier often name a source and range twice.
            if let std::collections::hash_map::Entry::Vacant(point) = points.entry(query) {
                point.insert(Checkpoint::ZERO);
                asked.push(query);
                queries.push(LowerQuery::new(owner, query.1, floor));
            }
        }
        self.settle_lower(tier, &mut queries);
        for (query, settled) in asked.into_iter().zip(queries) {
            points.insert(query, settled.point);
        }
        self.hint_points[tier_index(tier)] = points;
    }

    /// Settle each query's deepest checkpoint on a lower `tier`, from the
    /// deepest block downward. A record is read once for every query open at
    /// its block, and reading stops when no query is open. At one position
    /// the hash seen first is tried first. Several queries may name one
    /// owner.
    fn settle_lower(&self, tier: StorageTier, queries: &mut [LowerQuery]) {
        if !self.view.tier_has_checkpoints(tier) {
            return;
        }
        let visited = &self.visited[tier_index(tier)];
        let last = visited.first.len().saturating_sub(1);
        // A query opens at its end and closes at its floor.
        let mut by_end: Vec<u32> = Vec::with_capacity(queries.len());
        for (slot, query) in queries.iter_mut().enumerate() {
            query.end = query.end.min(last);
            if query.end > query.floor {
                by_end.push(slot as u32);
            }
        }
        if by_end.is_empty() {
            return;
        }
        by_end.sort_unstable_by_key(|&slot| std::cmp::Reverse(queries[slot as usize].end));
        let mut by_floor = by_end.clone();
        by_floor.sort_unstable_by_key(|&slot| std::cmp::Reverse(queries[slot as usize].floor));
        let (mut opened, mut closed) = (0, 0);
        let mut open: Vec<u32> = Vec::with_capacity(by_end.len());
        let mut waiting = 0usize;
        // Built after the first record with few owners meets many open
        // queries, outside its shard guard, and used from the next record on.
        // It names an owner's last query, and `same_owner` links the others.
        let mut slots: Option<FxHashMap<ResidencyOwner, u32>> = None;
        let mut sparse = false;
        let mut position = queries[by_end[0] as usize].end;
        while position > 0 {
            while let Some(&slot) = by_end.get(opened)
                && queries[slot as usize].end >= position
            {
                open.push(slot);
                waiting += 1;
                opened += 1;
            }
            while let Some(&slot) = by_floor.get(closed)
                && queries[slot as usize].floor >= position
            {
                let query = &mut queries[slot as usize];
                if !query.done {
                    query.done = true;
                    waiting -= 1;
                }
                closed += 1;
            }
            if waiting == 0 {
                // Nobody can use the blocks above the next query's end.
                let Some(&slot) = by_end.get(opened) else {
                    break;
                };
                position = queries[slot as usize].end;
                open.clear();
                continue;
            }
            for hash in visited.at(position) {
                self.view.visit_owners(hash, tier, |owners| {
                    let few_owners = owners.len() * 2 < waiting;
                    if few_owners && let Some(slots) = &slots {
                        for owner in owners {
                            let mut next = slots.get(owner).copied();
                            while let Some(slot) = next {
                                let query = &mut queries[slot as usize];
                                next = query.same_owner;
                                if !query.done && query.end >= position {
                                    query.point = Checkpoint { position, hash };
                                    query.done = true;
                                    waiting -= 1;
                                }
                            }
                        }
                    } else {
                        sparse |= few_owners;
                        open.retain(|&slot| {
                            let query = &mut queries[slot as usize];
                            if query.done {
                                return false;
                            }
                            if owners.contains(&query.owner) {
                                query.point = Checkpoint { position, hash };
                                query.done = true;
                                waiting -= 1;
                                return false;
                            }
                            true
                        });
                    }
                });
                if sparse && slots.is_none() {
                    let mut by_owner = FxHashMap::default();
                    by_owner.reserve(by_end.len());
                    for &slot in &by_end {
                        let query = &mut queries[slot as usize];
                        query.same_owner = by_owner.insert(query.owner, slot);
                    }
                    slots = Some(by_owner);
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
            // One probe of the registry per candidate. A worker it does not
            // summarize is not one of its owners either: it is hybrid only if
            // the view tracked it as one, and is then searched in full.
            let read = view.worker_read(worker);
            let (count, bit) = read.map_or((usize::MAX, u64::MAX), |read| {
                (read.device_checkpoints, read.filter_bit)
            });
            let state = self.workers.entry(worker).or_insert_with(|| match read {
                Some(read) => DeviceWorkerState {
                    predicted_from: Some(read.predicted_from),
                    ..DeviceWorkerState::new(read.layout)
                },
                None => DeviceWorkerState::new(view.layout(ResidencyOwner::worker(worker))),
            });
            if state.captured.is_none() {
                continue;
            }
            state.checkpoint = Checkpoint::ZERO;
            state.resume_cap = Some(0);
            // A zero count is exact: no record credits the worker on Device.
            if count > 0 && bound > 0 {
                pending.push(Pending {
                    worker,
                    bit,
                    bound: u32::try_from(bound).unwrap_or(u32::MAX),
                    resolved: None,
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
                .filter(|state| state.captured.is_some())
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
    /// checkpoint on the request's own chain.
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
        // Each hybrid worker's deepest checkpoint within its hits on a tier.
        let mut lower_points = FxHashMap::default();
        for (tier, details) in tiers.iter() {
            let mut queries = Vec::new();
            for (worker, hits) in &details.hits {
                let Some(next) = details.next_continuations.get(worker) else {
                    continue;
                };
                // Only a known hybrid worker is capped.
                if self.layout(ResidencyOwner::worker(*worker)).is_none() {
                    continue;
                }
                queries.push(LowerQuery::new(
                    ResidencyOwner::worker(*worker),
                    next.start_pos.min(self.max_blocks),
                    next.start_pos.saturating_sub(*hits),
                ));
            }
            self.settle_lower(*tier, &mut queries);
            for query in queries {
                // Each of these queries was made for a worker.
                let Some(worker) = query.owner.as_worker() else {
                    continue;
                };
                lower_points.insert((*tier, worker), query.point);
                let state = self.worker_state(worker);
                let cap = state.resume_cap.unwrap_or(0);
                state.resume_cap = Some(if query.point.position > query.floor {
                    cap.max(query.point.position)
                } else {
                    cap
                });
            }
        }
        device.overlap_scores.scores.retain(|worker, blocks| {
            let state = self.worker_state(*worker);
            if state.captured.is_none() {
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
                let Some(cap) = self.workers.get(worker).and_then(|state| state.resume_cap) else {
                    continue;
                };
                let Some(next) = details.next_continuations.get_mut(worker) else {
                    continue;
                };
                let start = next.start_pos.saturating_sub(*hits);
                let end = next.start_pos.min(cap);
                *hits = end.saturating_sub(start);
                next.start_pos = end;
                if end == 0 {
                    next.last_matched_hash = None;
                } else if let Some(point) = lower_points.get(&(*tier, *worker)) {
                    // The cap is at or past this checkpoint, so it is also the
                    // deepest one within the capped hits; no second read.
                    // Continuations are no longer consumed after finalization.
                    if point.position == end {
                        next.last_matched_hash = Some(point.hash);
                    }
                }
            }
            // Before the trims: they change the ranges the hints ask about.
            self.settle_hint_sources(*tier, details);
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
        let (checkpoint, route_cap, device_prefix) = match source {
            KvTransferCandidateSource::Worker(worker) => {
                let state = self.workers.get(&worker);
                let checkpoint = if tier == StorageTier::Device {
                    match state {
                        Some(state) => state.checkpoint(end.min(self.max_blocks), floor),
                        None => self.checkpoint(ResidencyOwner::worker(worker), tier, end, floor),
                    }
                } else {
                    self.checkpoint(ResidencyOwner::worker(worker), tier, end, floor)
                };
                (
                    checkpoint,
                    state.and_then(|state| state.resume_cap),
                    state.map(|state| state.checkpoint.position).unwrap_or(0),
                )
            }
            KvTransferCandidateSource::CacheOwner(key) => (
                self.view
                    .owner_for_key(key)
                    .and_then(|owner| self.checkpoint(owner, tier, end, floor)),
                snapshot
                    .and_then(|snapshot| snapshot.projection().project_key(key))
                    .and_then(|worker| self.workers.get(&worker))
                    .and_then(|state| state.resume_cap),
                0,
            ),
        };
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
        if position > self.max_blocks {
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

    #[test]
    fn a_tier_s_block_index_is_filled_only_to_the_depth_its_walk_reaches() {
        let residency = KvCacheGroupResidency::new();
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
        // The Device checkpoint is at block 2, and the host walk continues over
        // blocks 3 and 4. Host credit ends at the deepest host checkpoint among
        // those two; one at block 2 or above is outside the walk.
        for (host_checkpoints, expected_hits) in
            [(&[3, 4][..], 2), (&[3][..], 1), (&[2][..], 0), (&[][..], 0)]
        {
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
            for position in 3..=4 {
                evaluator.observe_block(position, hash(position as u64));
            }
            let mut lower = HashMap::from([(
                StorageTier::HostPinned,
                LowerTierMatchDetails {
                    hits: FxHashMap::from_iter([(worker, 2)]),
                    next_continuations: FxHashMap::from_iter([(
                        worker,
                        LowerTierContinuation::new(4, hash(4)),
                    )]),
                    ..Default::default()
                },
            )]);
            evaluator.finish(&mut raw, &mut lower, &Default::default());

            let context = format!("host checkpoints {host_checkpoints:?}");
            let host = &lower[&StorageTier::HostPinned];
            assert_eq!(host.hits[&worker], expected_hits, "{context}");
            assert_eq!(
                host.next_continuations[&worker].start_pos,
                2 + expected_hits,
                "{context}"
            );
            assert_eq!(raw.overlap_scores.scores[&worker], 2, "{context}");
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
    fn captured_absent_layout_is_not_relearned_when_entering_lower_tiers() {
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
        assert!(evaluator.workers[&worker].captured.is_none());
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
    /// keep enough sources waiting that the settle indexes them by owner.
    #[test]
    fn lower_tier_hint_sources_are_capped_at_their_own_checkpoints_together() {
        let hash = ExternalSequenceBlockHash;
        let deep = WorkerWithDpRank::new(7, 0);
        let shallow = WorkerWithDpRank::new(8, 0);
        let dense = WorkerWithDpRank::new(9, 0);
        let bare: Vec<_> = (20..24).map(|id| WorkerWithDpRank::new(id, 0)).collect();
        let residency = KvCacheGroupResidency::new();
        for (worker, checkpoints) in [(deep, &[2, 5][..]), (shallow, &[2][..])] {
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
