// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use rustc_hash::{FxHashMap, FxHashSet};

use super::kv_cache_groups::DeviceRecords;
use super::{KvCacheGroupResidency, MatchDetails, MatchEdge, MatchObserver};
use crate::prelude::{ExternalSequenceBlockHash, WorkerWithDpRank};

/// One known hybrid candidate waiting for its resume point.
pub(crate) struct Pending {
    pub(crate) worker: WorkerWithDpRank,
    /// The worker's Device filter bit.
    pub(crate) bit: u64,
    /// Attention coverage end, capped by the query limit.
    pub(crate) bound: u32,
    /// Index into the recorded chain of the settled checkpoint.
    pub(crate) resolved: Option<u32>,
    /// The score the walk gave a worker it dropped, with the worker's last
    /// matched hash at that position. `None` for a worker the walk has not
    /// scored.
    pub(crate) scored: Option<u32>,
}

/// A matched chain in ascending one-based positions, as
/// [`ForwardDeviceEvaluator::resolve`] searches it.
pub(crate) trait MatchedChain {
    fn entries(&self) -> usize;
    /// How many of the first `within` entries lie at or below `position`.
    fn upper_bound(&self, within: usize, position: usize) -> usize;
    /// The position and hash of entry `index`.
    fn at(&self, index: usize) -> (usize, ExternalSequenceBlockHash);
}

impl MatchedChain for [(usize, ExternalSequenceBlockHash)] {
    fn entries(&self) -> usize {
        self.len()
    }

    fn upper_bound(&self, within: usize, position: usize) -> usize {
        self[..within].partition_point(|&(at, _)| at <= position)
    }

    fn at(&self, index: usize) -> (usize, ExternalSequenceBlockHash) {
        self[index]
    }
}

/// Words of a [`SlotBitmap`] that stay on the stack: 2,048 slots.
const SLOT_BITMAP_INLINE_WORDS: usize = 32;

/// One bit per candidate slot. Up to 2,048 slots stay on the stack, and a
/// larger set is sized up front, so marking a slot never allocates.
struct SlotBitmap {
    inline: [u64; SLOT_BITMAP_INLINE_WORDS],
    spilled: Vec<u64>,
    marked: usize,
}

impl SlotBitmap {
    fn new(slots: usize) -> Self {
        let words = slots.div_ceil(64);
        Self {
            inline: [0; SLOT_BITMAP_INLINE_WORDS],
            spilled: if words > SLOT_BITMAP_INLINE_WORDS {
                vec![0; words]
            } else {
                Vec::new()
            },
            marked: 0,
        }
    }

    /// Mark a slot that is not marked yet.
    fn mark(&mut self, slot: usize) {
        let words: &mut [u64] = if self.spilled.is_empty() {
            &mut self.inline
        } else {
            &mut self.spilled
        };
        words[slot / 64] |= 1 << (slot % 64);
        self.marked += 1;
    }

    fn is_marked(&self, slot: usize) -> bool {
        let words: &[u64] = if self.spilled.is_empty() {
            &self.inline
        } else {
            &self.spilled
        };
        (words[slot / 64] >> (slot % 64)) & 1 == 1
    }

    fn marked(&self) -> usize {
        self.marked
    }
}

/// Resolve hybrid resume points once the attention walk has finished.
///
/// The walk only records the matched external hashes. When every candidate's
/// attention bound is known, checkpoint records are read from the deepest
/// bound downward: one read settles every unsettled worker present at that
/// hash, and reading stops as soon as no candidate is left. A query whose
/// candidates all hold a checkpoint at their attention end therefore reads
/// one record per distinct end rather than one per matched block.
///
/// A read first asks the Device filter whether the record can hold any worker
/// that is still unsettled, so positions without one cost a single atomic
/// load and never touch the directory.
///
/// Reads take a directory shard guard and see current state. Like attention
/// coverage, results are best-effort during concurrent updates. Nothing
/// allocates while a guard is held: readers of one record otherwise collapse
/// under concurrency.
pub(crate) struct ForwardDeviceEvaluator<'a> {
    residency: &'a KvCacheGroupResidency,
    max_blocks: usize,
    /// Matched `(position, hash)` pairs in ascending one-based positions.
    chain: Vec<(usize, ExternalSequenceBlockHash)>,
    needs_checkpoints: bool,
    /// Whether the table had held a Device checkpoint when the query first
    /// asked: see [`Self::held_checkpoints`].
    held_checkpoints: Option<bool>,
    emitted: bool,
}

impl<'a> ForwardDeviceEvaluator<'a> {
    pub(crate) fn new(residency: &'a KvCacheGroupResidency, max_blocks: Option<usize>) -> Self {
        Self {
            residency,
            max_blocks: max_blocks.unwrap_or(usize::MAX),
            chain: Vec::new(),
            needs_checkpoints: true,
            held_checkpoints: None,
            emitted: false,
        }
    }

    /// Size the chain for a query of `blocks` blocks before the walk takes
    /// any tree guard. The walk records no block on a table that has never
    /// held a Device checkpoint, so nothing is reserved there.
    pub(crate) fn reserve_blocks(&mut self, blocks: usize) {
        if self.held_checkpoints() {
            self.chain.reserve(blocks.min(self.max_blocks));
        }
    }

    /// Whether the table has ever held a Device checkpoint, as the query
    /// first read it: when it reserved the chain, or at the walk's first
    /// node if it reserved nothing. The walk records its blocks only then,
    /// so it never grows a chain that was not reserved while it holds a
    /// tree guard. The first checkpoint of a table that arrives after the
    /// query decided is not found, as by a query that ended before it.
    fn held_checkpoints(&mut self) -> bool {
        match self.held_checkpoints {
            Some(held) => held,
            None => {
                let held = self.residency.has_held_device_checkpoints();
                self.held_checkpoints = Some(held);
                held
            }
        }
    }

    fn record_block(&mut self, position: usize, hash: ExternalSequenceBlockHash) {
        if !self.needs_checkpoints || position > self.max_blocks {
            return;
        }
        // Positions arrive in ascending order; keep that true if a tree ever
        // revisits one, because resolution searches the chain by position.
        while self.chain.last().is_some_and(|&(last, _)| last >= position) {
            self.chain.pop();
        }
        self.chain.push((position, hash));
    }

    /// Settle candidates against current checkpoint records, deepest bound
    /// first. A worker's resume point is its deepest position in `chain`
    /// within its bound whose record holds the worker; unsettled workers get
    /// none. `chain` holds the matched blocks by ascending position.
    pub(crate) fn resolve<C: MatchedChain + ?Sized>(
        records: &DeviceRecords<'_>,
        chain: &C,
        pending: &mut [Pending],
    ) {
        let Some(first) = pending.first() else {
            return;
        };
        // Candidates that survive the whole walk share one bound, so the
        // input is usually uniform already.
        let first_bound = first.bound;
        if pending.iter().any(|entry| entry.bound != first_bound) {
            pending.sort_unstable_by_key(|entry| std::cmp::Reverse(entry.bound));
        }
        let deepest = pending[0].bound as usize;
        // Slots that have reached their bound. A read that settles some
        // drops the settled ones.
        let mut open: Vec<u32> = Vec::with_capacity(pending.len());
        let mut unsettled = 0usize;
        // Filter bits of the open slots: a superset once some have settled,
        // rebuilt after each read that settles one.
        let mut open_bits = 0u64;
        let mut next = 0usize;
        // Built after the first record with few holders meets many open
        // slots, outside its shard guard, and used from the next record on.
        let mut slots: Option<FxHashMap<WorkerWithDpRank, u32>> = None;
        let mut sparse = false;
        // Members of the last populated record that every open slot was
        // checked against. An equal set cannot hold any of them.
        let mut checked = None;
        let mut index = chain.upper_bound(chain.entries(), deepest);
        while index > 0 {
            let (position, hash) = chain.at(index - 1);
            while let Some(entry) = pending.get(next)
                && entry.bound as usize >= position
            {
                open.push(next as u32);
                open_bits |= entry.bit;
                next += 1;
                unsettled += 1;
                checked = None;
            }
            if unsettled == 0 {
                let Some(entry) = pending.get(next) else {
                    break;
                };
                // Nobody can use the positions above the next candidate's bound.
                let bound = entry.bound as usize;
                index = chain.upper_bound(index - 1, bound);
                open.clear();
                open_bits = 0;
                continue;
            }
            let at = (index - 1) as u32;
            let before = unsettled;
            records.visit(hash, open_bits, |workers| {
                let signature = workers.signature();
                if checked == Some(signature) {
                    return;
                }
                checked = Some(signature);
                let few_holders = workers.len() * 2 < unsettled;
                if few_holders && let Some(slots) = &slots {
                    for worker in workers.iter() {
                        if let Some(&slot) = slots.get(worker)
                            && (slot as usize) < next
                            && pending[slot as usize].resolved.is_none()
                        {
                            pending[slot as usize].resolved = Some(at);
                            unsettled -= 1;
                        }
                    }
                } else {
                    sparse |= few_holders;
                    open.retain(|&slot| {
                        let entry = &mut pending[slot as usize];
                        if entry.resolved.is_some() {
                            return false;
                        }
                        if workers.contains(&entry.worker) {
                            entry.resolved = Some(at);
                            unsettled -= 1;
                            return false;
                        }
                        true
                    });
                }
            });
            if sparse && slots.is_none() {
                slots = Some(
                    pending
                        .iter()
                        .enumerate()
                        .map(|(slot, entry)| (entry.worker, slot as u32))
                        .collect(),
                );
            }
            if unsettled != before {
                // The settled slots leave in this pass, so that no later
                // block visits them again.
                open_bits = 0;
                open.retain(|&slot| {
                    let entry = &pending[slot as usize];
                    let is_open = entry.resolved.is_none();
                    if is_open {
                        open_bits |= entry.bit;
                    }
                    is_open
                });
            }
            index -= 1;
        }
    }

    /// Emit the credit of the walk's surviving workers, `active`, and cap
    /// the credit already in `details` for the workers it dropped.
    /// `active_fingerprint` is the fingerprint the tree keeps for `active`.
    ///
    /// The work per candidate is kept to what its outcome needs:
    ///
    /// - A dropped worker costs one registry lookup, for whether it is
    ///   hybrid and for its filter bit.
    /// - A survivor that holds a checkpoint at the survivors' shared bound
    ///   costs no registry lookup. The record there is read once, before
    ///   any survivor is looked up, and a worker it holds is hybrid. When
    ///   the record holds exactly the survivors, one comparison of the two
    ///   sets' signatures settles all of them.
    /// - Only a survivor that record does not hold is looked up, with its
    ///   checkpoint count.
    fn emit_supported(
        &mut self,
        active: FxHashSet<WorkerWithDpRank>,
        active_fingerprint: u64,
        raw_end: u32,
        raw_hash: Option<ExternalSequenceBlockHash>,
        details: &mut MatchDetails,
    ) {
        self.emitted = true;
        // The worker summaries are read here, like the checkpoints: a worker
        // that registered during the walk is settled as hybrid.
        let known = self.residency.known_worker_read();
        let limit = u32::try_from(self.max_blocks).unwrap_or(u32::MAX);
        // Candidates that need the general downward search.
        let mut pending: Vec<Pending> = Vec::new();
        // Known workers that were scored and cannot have a resume point: no
        // attention coverage within the limit, or no checkpoint within it.
        let mut uncredited = Vec::new();
        // With nothing recorded there is nothing to search.
        let recorded = !self.chain.is_empty();
        // Workers whose coverage ended before the final depth are already
        // scored; the known ones are resolved within their own bound. Their
        // checkpoint counts are not loaded: a count sits on a cache line
        // that its worker's checkpoint events write, and the search leaves
        // a worker without a checkpoint unresolved just the same.
        for (&worker, &blocks) in &details.overlap_scores.scores {
            if let Some(bit) = known.filter_bit(worker) {
                let bound = blocks.min(limit);
                if bound == 0 || !recorded {
                    uncredited.push(worker);
                } else {
                    // With a shared prefix nearly every scored worker is a
                    // dropped hybrid one: sized once, when the first is found.
                    if pending.is_empty() {
                        pending.reserve(details.overlap_scores.scores.len());
                    }
                    pending.push(Pending {
                        worker,
                        bit,
                        bound,
                        resolved: None,
                        scored: Some(blocks),
                    });
                }
            }
        }
        let last_hashes = &mut details.last_matched_hashes;
        let scores = &mut details.overlap_scores.scores;
        // Workers that survived the whole walk share one bound. The deepest
        // recorded position within it is where a hybrid one resumes if it
        // holds a checkpoint there.
        let bound = raw_end.min(limit);
        let top = self
            .chain
            .partition_point(|&(position, _)| position <= bound as usize)
            .checked_sub(1)
            .filter(|_| !active.is_empty())
            .map(|index| self.chain[index]);
        // Survivor slots, in the set's iteration order, that the top record
        // does not hold. Sized before the read so the visitor never
        // allocates under the shard guard.
        let mut missed = SlotBitmap::new(active.len());
        let mut top_read = false;
        let mut all_held = false;
        // One load of the filter table serves every record read below.
        let records = self.residency.device_records();
        if let Some((_, hash)) = top {
            let survivors = (active.len(), active_fingerprint);
            // The survivors' filter bits are not known before they are
            // looked up, so every bit is asked for: the read is skipped only
            // when no Device set can be at this hash.
            records.visit(hash, u64::MAX, |workers| {
                top_read = true;
                if workers.signature() == survivors {
                    all_held = true;
                    return;
                }
                for (slot, worker) in active.iter().enumerate() {
                    if !workers.contains(worker) {
                        missed.mark(slot);
                    }
                }
            });
        }
        // Everything at or above the top position is ruled out for a
        // survivor the top record did not settle.
        let below = top
            .map(|(position, _)| (position - 1) as u32)
            .filter(|&below| below > 0);
        if !all_held && below.is_some() {
            pending.reserve(if top_read {
                missed.marked()
            } else {
                active.len()
            });
        }
        // `active` is not changed after the read, so its slots are the ones
        // the visitor marked.
        for (slot, &worker) in active.iter().enumerate() {
            if let Some((position, hash)) = top
                && (all_held || (top_read && !missed.is_marked(slot)))
            {
                scores.insert(worker, position as u32);
                last_hashes.insert(worker, hash);
                continue;
            }
            match known.device_summary(worker) {
                // Not hybrid: the worker keeps what the tree gave it.
                None => {
                    scores.insert(worker, raw_end);
                    if let Some(hash) = raw_hash {
                        last_hashes.insert(worker, hash);
                    }
                }
                Some((count, bit)) => {
                    if count > 0
                        && let Some(below) = below
                    {
                        pending.push(Pending {
                            worker,
                            bit,
                            bound: below,
                            resolved: None,
                            scored: None,
                        });
                    }
                    // Otherwise the worker has no checkpoint, or none below
                    // the top position. A survivor was never scored, so
                    // there is no credit to take back.
                }
            }
        }

        Self::resolve(&records, self.chain.as_slice(), &mut pending);

        for entry in &pending {
            match entry.resolved {
                Some(index) => {
                    let (position, hash) = self.chain[index as usize];
                    // A dropped worker that holds a checkpoint where its
                    // coverage ended keeps the score and the hash the walk
                    // gave it: nothing to write.
                    if entry.scored == Some(position as u32) {
                        debug_assert_eq!(last_hashes.get(&entry.worker), Some(&hash));
                        continue;
                    }
                    scores.insert(entry.worker, position as u32);
                    last_hashes.insert(entry.worker, hash);
                }
                None => uncredited.push(entry.worker),
            }
        }
        for worker in uncredited {
            scores.remove(&worker);
            last_hashes.remove(&worker);
        }
    }

    pub(crate) fn finish(&mut self, details: &mut MatchDetails) {
        if !self.emitted {
            self.emit_supported(FxHashSet::default(), 0, 0, None, details);
        }
    }
}

impl MatchObserver for ForwardDeviceEvaluator<'_> {
    fn observe_edge(&mut self, edge: MatchEdge<'_>) {
        if edge.first_node {
            self.chain.clear();
            // Nothing to record on a table that never held a Device
            // checkpoint. One load answers that for the whole query, so the
            // candidates are not looked up one by one under the node's read
            // guard.
            self.needs_checkpoints = self.max_blocks > 0 && self.held_checkpoints();
        }
        if !self.needs_checkpoints {
            return;
        }
        for (offset, &(_, hash)) in edge.blocks.iter().enumerate() {
            self.record_block(edge.first_position + offset, hash);
        }
    }

    fn observe_worker(&mut self, _worker: WorkerWithDpRank) {}

    fn observe_block(&mut self, position: usize, hash: ExternalSequenceBlockHash) {
        self.record_block(position, hash);
    }

    fn emit_match_details(
        &mut self,
        active: FxHashSet<WorkerWithDpRank>,
        active_fingerprint: u64,
        raw_end: u32,
        raw_hash: Option<ExternalSequenceBlockHash>,
        details: &mut MatchDetails,
    ) -> Option<FxHashSet<WorkerWithDpRank>> {
        self.emit_supported(active, active_fingerprint, raw_end, raw_hash, details);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::{ResidencyOwner, StorageTier};

    #[test]
    fn checkpoints_are_read_at_emission_with_current_state_semantics() {
        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(1, 0);
        table.declare_layout(ResidencyOwner::worker(worker));
        store_device_checkpoint(&table, worker, 1);
        let raw = raw_device([(worker, 1)].into_iter());
        let mut observer = ForwardDeviceEvaluator::new(&table, None);
        begin_forward(&mut observer, &raw, 1);
        observer.observe_block(1, ExternalSequenceBlockHash(1));

        // The walk only records the path. A record cleared before emission
        // gives no credit: a matched hash is not a lease on the checkpoint,
        // just like attention coverage.
        table.clear_worker(worker);
        let mut cleared = raw.clone();
        observer.finish(&mut cleared);
        assert!(!cleared.overlap_scores.scores.contains_key(&worker));

        store_device_checkpoint(&table, worker, 1);
        let restored = forward_details(&table, &raw, None, 1);
        assert_eq!(restored.overlap_scores.scores.get(&worker), Some(&1));
    }

    /// The query decides once whether its walk records blocks. A table's
    /// first Device checkpoint that arrives after the query reserved is left
    /// to the next lookup: the walk grows no chain under a tree guard.
    #[test]
    fn a_first_checkpoint_after_the_reservation_is_left_to_the_next_lookup() {
        let table = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(1, 0);
        table.declare_layout(ResidencyOwner::worker(worker));
        let raw = raw_device([(worker, 1)].into_iter());
        let mut observer = ForwardDeviceEvaluator::new(&table, None);
        observer.reserve_blocks(1);
        store_device_checkpoint(&table, worker, 1);
        begin_forward(&mut observer, &raw, 1);
        observer.observe_block(1, ExternalSequenceBlockHash(1));
        assert_eq!(observer.chain.capacity(), 0);
        let mut late = raw.clone();
        observer.finish(&mut late);
        assert!(!late.overlap_scores.scores.contains_key(&worker));

        let next = forward_details(&table, &raw, None, 1);
        assert_eq!(next.overlap_scores.scores.get(&worker), Some(&1));
    }

    /// The registry is read at emission, like the checkpoints. A worker
    /// that registers during the walk is settled as hybrid: with no
    /// checkpoint it earns nothing, where the dense worker it was when the
    /// walk began would have kept its block.
    #[test]
    fn a_worker_registered_during_the_walk_is_settled_as_hybrid() {
        let table = KvCacheGroupResidency::new();
        let known = WorkerWithDpRank::new(1, 0);
        let late = WorkerWithDpRank::new(2, 0);
        table.declare_layout(ResidencyOwner::worker(known));
        store_device_checkpoint(&table, known, 1);
        let mut raw = raw_device([(known, 1), (late, 1)].into_iter());
        let mut observer = ForwardDeviceEvaluator::new(&table, None);
        begin_forward(&mut observer, &raw, 1);
        observer.observe_block(1, ExternalSequenceBlockHash(1));
        table.declare_layout(ResidencyOwner::worker(late));
        observer.finish(&mut raw);
        assert_eq!(raw.overlap_scores.scores.get(&known), Some(&1));
        assert!(!raw.overlap_scores.scores.contains_key(&late));

        // With a checkpoint at the block it is credited like any hybrid worker.
        store_device_checkpoint(&table, late, 1);
        let raw = raw_device([(known, 1), (late, 1)].into_iter());
        let settled = forward_details(&table, &raw, None, 1);
        assert_eq!(settled.overlap_scores.scores.get(&late), Some(&1));
    }

    #[test]
    fn owned_checkpoint_sets_preserve_equal_sized_changes_and_missing_boundaries() {
        let table = KvCacheGroupResidency::new();
        let first = WorkerWithDpRank::new(1, 0);
        let second = WorkerWithDpRank::new(1, 1);
        for worker in [first, second] {
            table.declare_layout(ResidencyOwner::worker(worker));
        }
        store_device_checkpoint(&table, first, 1);
        store_device_checkpoint(&table, first, 2);
        // B3 is absent; B4 has the same count but a different DP rank.
        store_device_checkpoint(&table, second, 4);
        store_device_checkpoint(&table, second, 5);
        let raw = raw_device([(first, 6), (second, 6)].into_iter());
        let actual = forward_details(&table, &raw, None, 6);
        for (worker, position) in [(first, 2), (second, 5)] {
            assert_eq!(actual.overlap_scores.scores.get(&worker), Some(&position));
            assert_eq!(
                actual.last_matched_hashes.get(&worker),
                Some(&ExternalSequenceBlockHash(u64::from(position)))
            );
        }
    }

    /// The forward evaluator through the tree, against an oracle that knows
    /// nothing of it. Every worker stored a prefix of one query, some with a
    /// branch off it, and a hybrid worker holds checkpoints at random
    /// positions of the query and one off it. A hybrid worker is credited up
    /// to its deepest checkpoint within what it holds of the query and the
    /// limit; a dense worker keeps its attention match. With 640 workers, half
    /// of them holding the whole query, the walk shares filter bits between
    /// workers, carries several hundred survivors to the end and reads the
    /// bound they share.
    ///
    /// A position below the end of the match is pinned (`PINNED`): every
    /// hybrid worker that holds the whole query has a checkpoint there and no
    /// other worker does. Under a limit at that position the record there
    /// holds exactly the hybrid survivors. One run has only hybrid workers, so
    /// that record settles every survivor at once; the others have dense
    /// survivors beside them, which keep the whole match.
    #[tokio::test]
    async fn forward_device_through_the_tree_matches_an_independent_oracle() {
        use crate::prelude::{LocalBlockHash, compute_seq_hash_for_block};
        use crate::{ConcurrentRadixTreeCompressed, ThreadPoolIndexer};

        const WORKERS: u64 = 640;
        const DEPTH: usize = 24;
        const PINNED: usize = 7;
        for (seed, all_hybrid) in [(0u64, false), (1, false), (2, false), (0, true)] {
            let mut state = 0x9e37_79b9_7f4a_7c15 ^ (seed + 1);
            let mut next = |bound: u64| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state % bound
            };
            let query: Vec<u64> = (1..=DEPTH as u64)
                .map(|block| seed * 1000 + block)
                .collect();
            let query_hashes: Vec<LocalBlockHash> =
                query.iter().copied().map(LocalBlockHash).collect();
            let chain = compute_seq_hash_for_block(&query_hashes);
            let residency = KvCacheGroupResidency::new();
            let primary = ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 2, 4);
            // Per worker: the blocks of the query it holds, whether it is
            // hybrid, and its checkpoint positions on the query.
            let mut workers = Vec::new();
            for id in 1..=WORKERS {
                let worker = WorkerWithDpRank::new(id, (id % 3) as u32);
                let held = if next(2) == 0 {
                    DEPTH
                } else {
                    1 + next(DEPTH as u64) as usize
                };
                let mut stored = query[..held].to_vec();
                if held < DEPTH && next(2) == 0 {
                    stored.push(900_000 + id);
                }
                primary
                    .apply_event_and_wait(crate::testing::make_store_event_with_dp_rank(
                        id,
                        &stored,
                        worker.dp_rank,
                    ))
                    .await
                    .unwrap();
                let hybrid = next(8) != 0 || all_hybrid;
                let mut points = Vec::new();
                if hybrid {
                    residency.declare_layout(ResidencyOwner::worker(worker));
                    for position in 1..=DEPTH {
                        let random = next(5) == 0;
                        let stored = if position == PINNED {
                            held == DEPTH
                        } else {
                            random
                        };
                        if stored {
                            store_device_checkpoint(&residency, worker, chain[position - 1]);
                            points.push(position);
                        }
                    }
                    store_device_checkpoint(&residency, worker, 7_000_000 + id);
                }
                workers.push((worker, held, hybrid, points));
            }
            // The surviving set is the one the run is for.
            let survivors = |hybrid: bool| {
                workers
                    .iter()
                    .filter(|(_, held, is_hybrid, _)| *held == DEPTH && *is_hybrid == hybrid)
                    .count()
            };
            assert!(survivors(true) > 0);
            assert_eq!(survivors(false) == 0, all_hybrid);

            for limit in [None, Some(0), Some(PINNED), Some(DEPTH)] {
                let mut forward = ForwardDeviceEvaluator::new(&residency, limit);
                let mut actual = primary.backend().find_match_details_impl_with_observer(
                    &query_hashes,
                    false,
                    false,
                    &mut forward,
                );
                forward.finish(&mut actual);
                for (worker, held, hybrid, points) in &workers {
                    let credit = if *hybrid {
                        let bound = limit.map_or(*held, |limit| limit.min(*held));
                        points
                            .iter()
                            .copied()
                            .filter(|&position| position <= bound)
                            .max()
                            .unwrap_or(0)
                    } else {
                        *held
                    };
                    let context = format!(
                        "seed={seed} all_hybrid={all_hybrid} limit={limit:?} worker={worker:?} \
                         held={held} hybrid={hybrid} points={points:?}"
                    );
                    assert_eq!(
                        actual
                            .overlap_scores
                            .scores
                            .get(worker)
                            .copied()
                            .unwrap_or(0) as usize,
                        credit,
                        "{context}"
                    );
                    assert_eq!(
                        actual.last_matched_hashes.get(worker).copied(),
                        (credit > 0).then(|| ExternalSequenceBlockHash(chain[credit - 1])),
                        "{context}"
                    );
                }
            }
        }
    }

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

    /// What the forward evaluator makes of a hand-built raw match whose
    /// block at position `p` has hash `p`.
    fn forward_details(
        residency: &KvCacheGroupResidency,
        raw: &MatchDetails,
        max_blocks: Option<usize>,
        visited: usize,
    ) -> MatchDetails {
        let mut forward = ForwardDeviceEvaluator::new(residency, max_blocks);
        begin_forward(&mut forward, raw, visited);
        for &worker in raw.overlap_scores.scores.keys() {
            forward.observe_worker(worker);
        }
        for position in 1..=visited {
            forward.observe_block(position, ExternalSequenceBlockHash(position as u64));
        }
        let mut actual = raw.clone();
        forward.finish(&mut actual);
        actual
    }

    fn begin_forward(
        evaluator: &mut ForwardDeviceEvaluator<'_>,
        raw: &MatchDetails,
        visited: usize,
    ) {
        let mut full_workers = FxHashSet::default();
        let mut worker_cutoffs = FxHashMap::default();
        for (&worker, &blocks) in &raw.overlap_scores.scores {
            if blocks as usize >= visited {
                full_workers.insert(worker);
            } else {
                worker_cutoffs.insert(worker, blocks as usize);
            }
        }
        evaluator.observe_edge(MatchEdge {
            full_workers: &full_workers,
            worker_cutoffs: &worker_cutoffs,
            first_node: true,
            first_position: 1,
            blocks: &[],
        });
    }

    /// The fingerprint the tree keeps for a surviving set.
    fn survivor_fingerprint(workers: &FxHashSet<WorkerWithDpRank>) -> u64 {
        workers.iter().fold(0, |fingerprint, &worker| {
            fingerprint ^ crate::concurrent_radix_tree_compressed::mix_worker(worker)
        })
    }

    fn raw_device(workers: impl Iterator<Item = (WorkerWithDpRank, u32)>) -> MatchDetails {
        let mut raw = MatchDetails::default();
        for (worker, blocks) in workers {
            raw.overlap_scores.scores.insert(worker, blocks);
            if blocks > 0 {
                raw.last_matched_hashes
                    .insert(worker, ExternalSequenceBlockHash(blocks as u64));
            }
        }
        raw
    }

    #[test]
    fn forward_device_dropped_before_first_checkpoint_keeps_zero_credit() {
        let residency = KvCacheGroupResidency::new();
        let dropped = WorkerWithDpRank::new(1, 0);
        let surviving = WorkerWithDpRank::new(2, 0);
        let first_workers = FxHashSet::from_iter([dropped, surviving]);
        let last_workers = FxHashSet::from_iter([surviving]);
        let cutoffs = FxHashMap::default();
        for worker in [dropped, surviving] {
            residency.declare_layout(ResidencyOwner::worker(worker));
            store_device_checkpoint(&residency, worker, 8);
        }
        let mut evaluator = ForwardDeviceEvaluator::new(&residency, None);
        let first = MatchEdge {
            full_workers: &first_workers,
            worker_cutoffs: &cutoffs,
            first_node: true,
            first_position: 1,
            blocks: &[],
        };
        evaluator.observe_edge(first);
        for position in 1..=4 {
            evaluator.observe_block(position, ExternalSequenceBlockHash(position as u64));
        }
        let last = MatchEdge {
            full_workers: &last_workers,
            worker_cutoffs: &cutoffs,
            first_node: false,
            first_position: 1,
            blocks: &[],
        };
        evaluator.observe_edge(last);
        for position in 5..=8 {
            evaluator.observe_block(position, ExternalSequenceBlockHash(position as u64));
        }
        let mut raw = raw_device([(dropped, 4), (surviving, 8)].into_iter());
        evaluator.finish(&mut raw);
        assert_eq!(raw.overlap_scores.scores.get(&surviving), Some(&8));
        assert!(!raw.overlap_scores.scores.contains_key(&dropped));
    }

    #[test]
    fn forward_device_freezes_dropped_workers_before_observing_the_next_edge() {
        let residency = KvCacheGroupResidency::new();
        let dropped = WorkerWithDpRank::new(1, 0);
        let surviving = WorkerWithDpRank::new(2, 0);
        for worker in [dropped, surviving] {
            residency.declare_layout(ResidencyOwner::worker(worker));
            for position in [4, 8] {
                store_device_checkpoint(&residency, worker, position);
            }
        }
        let mut evaluator = ForwardDeviceEvaluator::new(&residency, None);
        let full = FxHashSet::from_iter([dropped, surviving]);
        let partial = FxHashMap::default();
        evaluator.observe_edge(MatchEdge {
            full_workers: &full,
            worker_cutoffs: &partial,
            first_node: true,
            first_position: 1,
            blocks: &[],
        });
        for position in 1..=4 {
            evaluator.observe_block(position, ExternalSequenceBlockHash(position as u64));
        }
        evaluator.observe_edge(MatchEdge {
            full_workers: &FxHashSet::from_iter([surviving]),
            worker_cutoffs: &partial,
            first_node: false,
            first_position: 1,
            blocks: &[],
        });
        for position in 5..=6 {
            evaluator.observe_block(position, ExternalSequenceBlockHash(position as u64));
        }
        evaluator.observe_edge(MatchEdge {
            full_workers: &FxHashSet::from_iter([surviving]),
            worker_cutoffs: &partial,
            first_node: false,
            first_position: 1,
            blocks: &[],
        });
        for position in 7..=8 {
            evaluator.observe_block(position, ExternalSequenceBlockHash(position as u64));
        }
        let mut actual = raw_device([(dropped, 4), (surviving, 8)].into_iter());
        evaluator.finish(&mut actual);
        assert_eq!(actual.overlap_scores.scores.get(&dropped), Some(&4));
        assert_eq!(actual.overlap_scores.scores.get(&surviving), Some(&8));
        assert_eq!(
            actual.last_matched_hashes[&dropped],
            ExternalSequenceBlockHash(4)
        );
    }

    #[test]
    fn forward_device_requires_exact_workers_and_reachable_bound() {
        let residency = KvCacheGroupResidency::new();
        let first = WorkerWithDpRank::new(1, 0);
        let second = WorkerWithDpRank::new(2, 0);
        let wrong = WorkerWithDpRank::new(3, 0);
        for worker in [first, second, wrong] {
            residency.declare_layout(ResidencyOwner::worker(worker));
        }
        for worker in [first, wrong] {
            store_device_checkpoint(&residency, worker, 3);
        }
        store_device_checkpoint(&residency, second, 999);
        let workers = FxHashSet::from_iter([first, second]);
        let mut evaluator = ForwardDeviceEvaluator::new(&residency, Some(3));
        evaluator.observe_edge(MatchEdge {
            full_workers: &workers,
            worker_cutoffs: &FxHashMap::default(),
            first_node: true,
            first_position: 1,
            blocks: &[],
        });
        for position in 1..=8 {
            evaluator.observe_block(position, ExternalSequenceBlockHash(position as u64));
        }
        let mut details = MatchDetails::default();
        let fingerprint = survivor_fingerprint(&workers);
        assert!(
            evaluator
                .emit_match_details(
                    workers,
                    fingerprint,
                    8,
                    Some(ExternalSequenceBlockHash(8)),
                    &mut details,
                )
                .is_none()
        );
        evaluator.finish(&mut details);
        assert_eq!(details.overlap_scores.scores.get(&first), Some(&3));
        assert!(!details.overlap_scores.scores.contains_key(&second));

        store_device_checkpoint(&residency, second, 3);
        for cutoff in [2, 3] {
            let mut evaluator = ForwardDeviceEvaluator::new(&residency, Some(3));
            let full = FxHashSet::from_iter([first]);
            let partial = FxHashMap::from_iter([(second, cutoff)]);
            evaluator.observe_edge(MatchEdge {
                full_workers: &full,
                worker_cutoffs: &partial,
                first_node: true,
                first_position: 1,
                blocks: &[],
            });
            for position in 1..=8 {
                evaluator.observe_block(position, ExternalSequenceBlockHash(position as u64));
            }
            let mut raw = raw_device([(first, 8), (second, cutoff as u32)].into_iter());
            evaluator.finish(&mut raw);
            assert_eq!(raw.overlap_scores.scores.get(&first), Some(&3));
            assert_eq!(
                raw.overlap_scores.scores.get(&second).copied(),
                (cutoff >= 3).then_some(3)
            );
        }
    }

    #[test]
    fn forward_device_emission_caps_hybrid_workers_and_leaves_unknown_ones() {
        let residency = KvCacheGroupResidency::new();
        let partial = WorkerWithDpRank::new(1, 0);
        let full = WorkerWithDpRank::new(2, 0);
        let unknown_full = WorkerWithDpRank::new(3, 0);
        let unknown_partial = WorkerWithDpRank::new(4, 0);
        for worker in [partial, full] {
            residency.declare_layout(ResidencyOwner::worker(worker));
            for position in [4, 8] {
                store_device_checkpoint(&residency, worker, position);
            }
        }
        for limit in [None, Some(0), Some(7), Some(8)] {
            let raw = raw_device(
                [
                    (partial, 3),
                    (full, 8),
                    (unknown_full, 8),
                    (unknown_partial, 5),
                ]
                .into_iter(),
            );
            let mut evaluator = ForwardDeviceEvaluator::new(&residency, limit);
            begin_forward(&mut evaluator, &raw, 8);
            for position in 1..=8 {
                evaluator.observe_block(position, ExternalSequenceBlockHash(position as u64));
            }
            let mut details = raw.clone();
            for worker in [full, unknown_full] {
                details.overlap_scores.scores.remove(&worker);
                details.last_matched_hashes.remove(&worker);
            }
            let survivors = FxHashSet::from_iter([full, unknown_full]);
            let fingerprint = survivor_fingerprint(&survivors);
            assert!(
                evaluator
                    .emit_match_details(
                        survivors,
                        fingerprint,
                        8,
                        Some(ExternalSequenceBlockHash(8)),
                        &mut details,
                    )
                    .is_none()
            );
            evaluator.finish(&mut details);
            let scores = &details.overlap_scores.scores;
            // Three blocks end before the hybrid worker's first checkpoint.
            assert!(!scores.contains_key(&partial), "{limit:?}");
            // The other hybrid worker resumes at its deepest checkpoint within the limit.
            let expected = match limit {
                None | Some(8) => Some(8),
                Some(7) => Some(4),
                _ => None,
            };
            assert_eq!(scores.get(&full).copied(), expected, "{limit:?}");
            // Workers that are not hybrid keep what the tree gave them.
            assert_eq!(scores.get(&unknown_partial), Some(&5), "{limit:?}");
            assert_eq!(scores.get(&unknown_full), Some(&8), "{limit:?}");
        }
    }

    /// A top record with the survivors' signature settles them by that
    /// comparison alone. The second set handed in differs from the record's
    /// members and carries their fingerprint, as a collision would: the
    /// worker the record does not hold is credited with the others.
    #[test]
    fn forward_device_equal_signature_settles_survivors_without_reading_members() {
        let residency = KvCacheGroupResidency::new();
        let first = WorkerWithDpRank::new(1, 0);
        let second = WorkerWithDpRank::new(2, 0);
        let other = WorkerWithDpRank::new(3, 0);
        for worker in [first, second] {
            store_device_checkpoint(&residency, worker, 8);
        }
        store_device_checkpoint(&residency, other, 999);
        let held = FxHashSet::from_iter([first, second]);
        let survivors = FxHashSet::from_iter([first, other]);
        for (fingerprint, credit) in [
            // The survivors' own fingerprint: the members are read, and
            // `other` holds no checkpoint on the chain.
            (survivor_fingerprint(&survivors), None),
            (survivor_fingerprint(&held), Some(8)),
        ] {
            let mut evaluator = ForwardDeviceEvaluator::new(&residency, None);
            evaluator.observe_edge(MatchEdge {
                full_workers: &survivors,
                worker_cutoffs: &FxHashMap::default(),
                first_node: true,
                first_position: 1,
                blocks: &[],
            });
            for position in 1..=8 {
                evaluator.observe_block(position, ExternalSequenceBlockHash(position as u64));
            }
            let mut details = MatchDetails::default();
            assert!(
                evaluator
                    .emit_match_details(
                        survivors.clone(),
                        fingerprint,
                        8,
                        Some(ExternalSequenceBlockHash(8)),
                        &mut details,
                    )
                    .is_none()
            );
            assert_eq!(details.overlap_scores.scores.get(&first), Some(&8));
            assert_eq!(details.overlap_scores.scores.get(&other).copied(), credit);
        }
    }

    /// Survivors resume at the checkpoint they hold at the end of the match,
    /// through the tree and its own fingerprint: when the record there holds
    /// exactly the survivors, when it also holds a worker the walk never
    /// saw, and when one survivor no longer holds it.
    #[tokio::test]
    async fn forward_device_top_record_settles_the_survivors_it_holds() {
        use crate::prelude::{LocalBlockHash, compute_seq_hash_for_block};
        use crate::{ConcurrentRadixTreeCompressed, ThreadPoolIndexer};

        // More survivors than the Device filter has bits.
        const SURVIVORS: u64 = 300;
        let query: Vec<u64> = (1..=6).collect();
        let hashes: Vec<LocalBlockHash> = query.iter().copied().map(LocalBlockHash).collect();
        let chain = compute_seq_hash_for_block(&hashes);
        let residency = KvCacheGroupResidency::new();
        let primary = ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 2, 4);
        let survivors: Vec<WorkerWithDpRank> = (1..=SURVIVORS)
            .map(|id| WorkerWithDpRank::new(id, (id % 2) as u32))
            .collect();
        for &worker in &survivors {
            primary
                .apply_event_and_wait(crate::testing::make_store_event_with_dp_rank(
                    worker.worker_id,
                    &query,
                    worker.dp_rank,
                ))
                .await
                .unwrap();
            for position in [4, 6] {
                store_device_checkpoint(&residency, worker, chain[position - 1]);
            }
        }
        let lookup = || {
            let mut forward = ForwardDeviceEvaluator::new(&residency, None);
            let mut details = primary.backend().find_match_details_impl_with_observer(
                &hashes,
                false,
                false,
                &mut forward,
            );
            forward.finish(&mut details);
            details
        };
        let assert_credit = |details: &MatchDetails, worker: WorkerWithDpRank, position: usize| {
            assert_eq!(
                details.overlap_scores.scores.get(&worker),
                Some(&(position as u32)),
                "{worker:?}"
            );
            assert_eq!(
                details.last_matched_hashes.get(&worker),
                Some(&ExternalSequenceBlockHash(chain[position - 1])),
                "{worker:?}"
            );
        };

        // The record at the end holds exactly the survivors.
        let details = lookup();
        assert_eq!(details.overlap_scores.scores.len(), survivors.len());
        for &worker in &survivors {
            assert_credit(&details, worker, 6);
        }

        // It also holds a worker that is not a candidate, which gets nothing.
        let outsider = WorkerWithDpRank::new(SURVIVORS + 1, 0);
        store_device_checkpoint(&residency, outsider, chain[5]);
        let details = lookup();
        assert_eq!(details.overlap_scores.scores.len(), survivors.len());
        for &worker in &survivors {
            assert_credit(&details, worker, 6);
        }

        // One survivor keeps only its earlier checkpoint. With the outsider
        // the record is as large as the surviving set and holds other
        // members.
        let lapsed = survivors[0];
        residency.clear_worker(lapsed);
        store_device_checkpoint(&residency, lapsed, chain[3]);
        let details = lookup();
        assert_eq!(details.overlap_scores.scores.len(), survivors.len());
        assert_credit(&details, lapsed, 4);
        for &worker in &survivors[1..] {
            assert_credit(&details, worker, 6);
        }
    }

    /// A bitmap marks and reads its slots the same way on the stack and
    /// spilled to the heap.
    #[test]
    fn slot_bitmap_marks_slots_on_the_stack_and_spilled() {
        let inline = SLOT_BITMAP_INLINE_WORDS * 64;
        for slots in [1, inline, inline + 1, 3 * inline] {
            let mut bitmap = SlotBitmap::new(slots);
            assert_eq!(bitmap.spilled.is_empty(), slots <= inline);
            for slot in (0..slots).step_by(7) {
                bitmap.mark(slot);
            }
            for slot in 0..slots {
                assert_eq!(bitmap.is_marked(slot), slot % 7 == 0, "{slots} {slot}");
            }
            assert_eq!(bitmap.marked(), slots.div_ceil(7));
        }
    }

    /// The matched blocks are recorded only on a table that has held a
    /// Device checkpoint. Either way a hybrid worker with none has no credit.
    #[test]
    fn forward_device_records_the_chain_only_once_a_device_checkpoint_exists() {
        let residency = KvCacheGroupResidency::new();
        let worker = WorkerWithDpRank::new(1, 0);
        residency.declare_layout(ResidencyOwner::worker(worker));
        let raw = raw_device([(worker, 2)].into_iter());
        for recorded in [0, 2] {
            let mut evaluator = ForwardDeviceEvaluator::new(&residency, None);
            begin_forward(&mut evaluator, &raw, 2);
            for position in 1..=2 {
                evaluator.observe_block(position, ExternalSequenceBlockHash(position as u64));
            }
            assert_eq!(evaluator.chain.len(), recorded);
            let mut details = raw.clone();
            evaluator.finish(&mut details);
            assert!(details.overlap_scores.scores.is_empty());
            assert!(details.last_matched_hashes.is_empty());
            // Another worker's checkpoint, off this request.
            store_device_checkpoint(&residency, WorkerWithDpRank::new(2, 0), 999);
        }
    }

    #[tokio::test]
    async fn forward_device_empty_and_root_miss_keep_uninitialized_scope() {
        use crate::ConcurrentRadixTreeCompressed;
        use crate::ThreadPoolIndexer;
        use crate::prelude::LocalBlockHash;

        let worker = WorkerWithDpRank::new(7, 0);
        let residency = KvCacheGroupResidency::new();
        residency.declare_layout(ResidencyOwner::worker(worker));
        store_device_checkpoint(&residency, worker, 3);
        let primary = ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 1, 4);
        primary
            .apply_event_and_wait(crate::testing::make_store_event(7, &[11, 12, 13]))
            .await
            .unwrap();
        for query in [Vec::new(), vec![LocalBlockHash(999)]] {
            for limit in [None, Some(0)] {
                for retain in [false, true] {
                    let mut forward = ForwardDeviceEvaluator::new(&residency, limit);
                    let mut actual = primary.backend().find_match_details_impl_with_observer(
                        &query,
                        false,
                        retain,
                        &mut forward,
                    );
                    forward.finish(&mut actual);
                    assert!(actual.overlap_scores.scores.is_empty());
                    assert!(actual.last_matched_hashes.is_empty());
                    assert!(actual.kv_transfer_candidates.is_none());
                    assert!(forward.chain.is_empty());
                }
            }
        }
    }
}
