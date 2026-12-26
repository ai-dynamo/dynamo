// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The KV indexer written in Rattle (`lib/router/rattle`), behind [`SyncIndexer`].
//!
//! [`RattleTree`] owns one tree in `librattle_kv_indexer.so` and has `RadixTree`'s methods.
//! [`RattleIndexer`] gives each lane of a [`crate::ThreadPoolIndexer`] its own tree, which only
//! that lane writes; a match reads every lane's tree and keeps each rank's deepest score.

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use std::collections::hash_map::Entry as MapEntry;

use crate::approximate_lru::ApproximateLruLane;
use crate::prelude::*;
use crate::{
    AnchorCapableSyncIndexer, AnchorRef, ApproximateLruTask, KvIndexerMetrics, KvRouterError,
    MatchDetails, MatchObserver, ResidentBlockTracker, SyncIndexer, WorkerLookupStats, WorkerTask,
};

/// Whether this build links the Rattle KV indexer.
pub const LINKED: bool = true;

mod ffi {
    use std::ffi::c_void;

    // A Rattle slice is two C parameters: its address and its length.
    #[link(name = "rattle_kv_indexer")]
    unsafe extern "C" {
        pub fn rattle_kv_new() -> *mut c_void;
        pub fn rattle_kv_free(index: *mut c_void);
        #[allow(clippy::too_many_arguments)]
        pub fn rattle_kv_store(
            index: *mut c_void,
            worker_id: u64,
            dp_rank: u32,
            has_parent: bool,
            parent: u64,
            externals: *const u64,
            externals_len: usize,
            locals: *const u64,
            locals_len: usize,
        ) -> u32;
        pub fn rattle_kv_remove(
            index: *mut c_void,
            worker_id: u64,
            dp_rank: u32,
            externals: *const u64,
            externals_len: usize,
        ) -> u32;
        pub fn rattle_kv_start(index: *const c_void, out: *mut u32, out_len: usize) -> bool;
        pub fn rattle_kv_trail(index: *const c_void, out: *mut u32, out_len: usize) -> usize;
        #[allow(clippy::too_many_arguments)]
        pub fn rattle_kv_replay_store(
            index: *mut c_void,
            worker_id: u64,
            dp_rank: u32,
            started: bool,
            node: u32,
            pos: u32,
            externals: *const u64,
            externals_len: usize,
            locals: *const u64,
            locals_len: usize,
        ) -> u32;
        pub fn rattle_kv_replay_remove(
            index: *mut c_void,
            worker_id: u64,
            dp_rank: u32,
            trail: *const u32,
            trail_len: usize,
        );
        pub fn rattle_kv_clear(index: *mut c_void, worker_id: u64, dp_rank: u32);
        pub fn rattle_kv_remove_worker(index: *mut c_void, worker_id: u64);
        pub fn rattle_kv_remove_worker_dp_rank(index: *mut c_void, worker_id: u64, dp_rank: u32);
        pub fn rattle_kv_clear_all_blocks(index: *mut c_void, worker_id: u64);
        pub fn rattle_kv_anchor(
            index: *mut c_void,
            worker_id: u64,
            dp_rank: u32,
            id: u64,
            local: u64,
            mapped: bool,
        );
        pub fn rattle_kv_matcher_find_anchored(
            index: *const c_void,
            matcher: *mut c_void,
            id: u64,
            sequence: *const u64,
            sequence_len: usize,
            early_exit: bool,
        );
        pub fn rattle_kv_matcher_new() -> *mut c_void;
        pub fn rattle_kv_matcher_free(matcher: *mut c_void);
        pub fn rattle_kv_matcher_clear(matcher: *mut c_void);
        pub fn rattle_kv_matcher_find(
            index: *const c_void,
            matcher: *mut c_void,
            sequence: *const u64,
            sequence_len: usize,
            early_exit: bool,
        );
        pub fn rattle_kv_tree(index: *const c_void) -> *const c_void;
        pub fn rattle_kv_matcher_find_many(
            trees: *const *const c_void,
            trees_len: usize,
            matcher: *mut c_void,
            sequence: *const u64,
            sequence_len: usize,
            early_exit: bool,
        );
        pub fn rattle_kv_matcher_read(
            matcher: *const c_void,
            worker_ids: *mut u64,
            worker_ids_len: usize,
            dp_ranks: *mut u32,
            dp_ranks_len: usize,
            depths: *mut u32,
            depths_len: usize,
            lasts: *mut u64,
            lasts_len: usize,
        ) -> usize;
        pub fn rattle_kv_match_path(
            index: *const c_void,
            sequence: *const u64,
            sequence_len: usize,
            externals: *mut u64,
            externals_len: usize,
        ) -> usize;
        pub fn rattle_kv_rank_len(index: *const c_void, worker_id: u64, dp_rank: u32) -> u64;
        pub fn rattle_kv_rank_count(index: *const c_void) -> usize;
        pub fn rattle_kv_current_size(index: *const c_void) -> usize;
        pub fn rattle_kv_contains(
            index: *const c_void,
            worker_id: u64,
            dp_rank: u32,
            external: u64,
        ) -> bool;
        pub fn rattle_kv_rank_blocks(
            index: *const c_void,
            worker_ids: *mut u64,
            worker_ids_len: usize,
            dp_ranks: *mut u32,
            dp_ranks_len: usize,
            counts: *mut u64,
            counts_len: usize,
        ) -> usize;
        pub fn rattle_kv_dump_take(index: *mut c_void) -> usize;
        pub fn rattle_kv_dump_block_count(index: *const c_void) -> usize;
        #[allow(clippy::too_many_arguments)]
        pub fn rattle_kv_dump_read(
            index: *mut c_void,
            worker_ids: *mut u64,
            worker_ids_len: usize,
            dp_ranks: *mut u32,
            dp_ranks_len: usize,
            has_parents: *mut u8,
            has_parents_len: usize,
            parents: *mut u64,
            parents_len: usize,
            starts: *mut u64,
            starts_len: usize,
            ends: *mut u64,
            ends_len: usize,
            externals: *mut u64,
            externals_len: usize,
            locals: *mut u64,
            locals_len: usize,
        );
    }
}

/// The status of a store that changed nothing.
const DUPLICATE_STORE: u32 = 4;

fn event_error(status: u32) -> Result<(), KvCacheEventError> {
    match status {
        0 | DUPLICATE_STORE => Ok(()),
        1 => Err(KvCacheEventError::ParentBlockNotFound),
        2 => Err(KvCacheEventError::BlockNotFound),
        _ => Err(KvCacheEventError::InvalidBlockSequence),
    }
}

/// Output buffers for [`RattleTree::merge_matches`], reused across queries on a thread.
#[derive(Default)]
struct MatchScratch {
    worker_ids: Vec<u64>,
    dp_ranks: Vec<u32>,
    depths: Vec<u32>,
    lasts: Vec<u64>,
}

impl MatchScratch {
    fn resize(&mut self, len: usize) {
        if self.worker_ids.len() < len {
            self.worker_ids.resize(len, 0);
            self.dp_ranks.resize(len, 0);
            self.depths.resize(len, 0);
            self.lasts.resize(len, 0);
        }
    }
}

/// A Rattle matcher: a query's scratch and the scores it gathers.
struct Matcher(NonNull<c_void>);

impl Drop for Matcher {
    fn drop(&mut self) {
        // SAFETY: The matcher came from `rattle_kv_matcher_new` and is freed once.
        unsafe { ffi::rattle_kv_matcher_free(self.0.as_ptr()) }
    }
}

thread_local! {
    /// Each thread's matcher, so that a query allocates nothing once its buffers have grown.
    static MATCHER: Matcher = {
        // SAFETY: `rattle_kv_matcher_new` has no preconditions and returns a fresh box.
        let matcher = unsafe { ffi::rattle_kv_matcher_new() };
        Matcher(NonNull::new(matcher).expect("rattle_kv_matcher_new returned null"))
    };
    static SCRATCH: std::cell::RefCell<MatchScratch> =
        std::cell::RefCell::new(MatchScratch::default());
}

/// Searches with `search`, which adds one or more trees' scores to the cleared matcher it
/// is given, and then hands `fill` the scores and how many there are.
fn gather<R>(search: impl FnOnce(*mut c_void), fill: impl FnOnce(&MatchScratch, usize) -> R) -> R {
    MATCHER.with(|matcher| {
        let matcher = matcher.0.as_ptr();
        // SAFETY: The matcher is this thread's, and no other call on this thread uses it
        // until this one returns.
        unsafe { ffi::rattle_kv_matcher_clear(matcher) };
        search(matcher);
        SCRATCH.with_borrow_mut(|scratch| {
            loop {
                let capacity = scratch.worker_ids.len();
                // SAFETY: Every buffer is live and at least `capacity` long.
                let count = unsafe {
                    ffi::rattle_kv_matcher_read(
                        matcher,
                        scratch.worker_ids.as_mut_ptr(),
                        capacity,
                        scratch.dp_ranks.as_mut_ptr(),
                        capacity,
                        scratch.depths.as_mut_ptr(),
                        capacity,
                        scratch.lasts.as_mut_ptr(),
                        capacity,
                    )
                };
                if count <= capacity {
                    return fill(scratch, count);
                }
                scratch.resize(count);
            }
        })
    })
}

/// `sequence` as the words the Rattle tree takes.
fn words(sequence: &[LocalBlockHash]) -> &[u64] {
    // SAFETY: `LocalBlockHash` is a `repr(transparent)` `u64`.
    unsafe { std::slice::from_raw_parts(sequence.as_ptr().cast::<u64>(), sequence.len()) }
}

/// Adds the first `count` scores to `scores`, sized once. A rank scored twice keeps the
/// deeper match. With `lasts`, also records each kept rank's last matched block.
fn fill_scores(
    scratch: &MatchScratch,
    count: usize,
    scores: &mut FxHashMap<WorkerWithDpRank, u32>,
    mut lasts: Option<&mut FxHashMap<WorkerWithDpRank, ExternalSequenceBlockHash>>,
) {
    scores.reserve(count);
    if let Some(lasts) = lasts.as_deref_mut() {
        lasts.reserve(count);
    }
    for i in 0..count {
        let worker = WorkerWithDpRank::new(scratch.worker_ids[i], scratch.dp_ranks[i]);
        let depth = scratch.depths[i];
        match scores.entry(worker) {
            MapEntry::Occupied(mut known) if *known.get() < depth => {
                known.insert(depth);
            }
            MapEntry::Occupied(_) => continue,
            MapEntry::Vacant(slot) => {
                slot.insert(depth);
            }
        }
        if let Some(lasts) = lasts.as_deref_mut() {
            lasts.insert(worker, ExternalSequenceBlockHash(scratch.lasts[i]));
        }
    }
}

fn fill_details(scratch: &MatchScratch, count: usize, details: &mut MatchDetails) {
    fill_scores(
        scratch,
        count,
        &mut details.overlap_scores.scores,
        Some(&mut details.last_matched_hashes),
    );
}

/// One Rattle radix tree. `&self` methods only read it, so they may run concurrently.
pub struct RattleTree {
    index: NonNull<c_void>,
    /// The index's tree, which stays put until the index is freed.
    tree: *const c_void,
}

// SAFETY: The Rattle tree has no thread affinity: it holds plain owned collections and is
// allocated from the shared object's heap, which is thread-safe. Mutation needs `&mut self`.
unsafe impl Send for RattleTree {}
// SAFETY: Methods that take `&self` only read the tree.
unsafe impl Sync for RattleTree {}

/// An event, as the tree applies it.
enum Op {
    Store {
        worker_id: WorkerId,
        dp_rank: u32,
        parent: Option<u64>,
        externals: Vec<u64>,
        locals: Vec<u64>,
    },
    Remove {
        worker_id: WorkerId,
        dp_rank: u32,
        externals: Vec<u64>,
    },
    Clear {
        worker_id: WorkerId,
        dp_rank: u32,
    },
}

impl Op {
    fn of(event: &RouterEvent) -> Self {
        let worker_id = event.worker_id;
        let dp_rank = event.event.dp_rank;
        match &event.event.data {
            KvCacheEventData::Stored(store) => Op::Store {
                worker_id,
                dp_rank,
                parent: store.parent_hash.map(|hash| hash.0),
                externals: store.blocks.iter().map(|b| b.block_hash.0).collect(),
                locals: store.blocks.iter().map(|b| b.tokens_hash.0).collect(),
            },
            KvCacheEventData::Removed(remove) => Op::Remove {
                worker_id,
                dp_rank,
                externals: remove.block_hashes.iter().map(|h| h.0).collect(),
            },
            KvCacheEventData::Cleared => Op::Clear { worker_id, dp_rank },
        }
    }
}

/// A change to a lane's primary tree, logged so that its mirror can replay it. Ranges
/// index the `Log`'s buffers.
enum Entry {
    /// `words[words..words + len]` are the external hashes and the next `len` the local
    /// ones. `node` and `pos` name the block the store extended, if it `started`.
    Store {
        worker_id: WorkerId,
        dp_rank: u32,
        started: bool,
        node: u32,
        pos: u32,
        words: usize,
        len: usize,
    },
    /// `spots[spots..spots + len]` are the node and position pairs the remove released.
    Remove {
        worker_id: WorkerId,
        dp_rank: u32,
        spots: usize,
        len: usize,
    },
    Clear {
        worker_id: WorkerId,
        dp_rank: u32,
    },
    RemoveWorker(WorkerId),
    RemoveRank(WorkerId, u32),
    /// A structural anchor `id`, with local hash `local`, given to the rank.
    Anchor {
        worker_id: WorkerId,
        dp_rank: u32,
        id: u64,
        local: u64,
    },
}

/// The changes a write made to a primary tree, which its mirror has yet to replay.
#[derive(Default)]
struct Log {
    entries: Vec<Entry>,
    words: Vec<u64>,
    spots: Vec<u32>,
}

impl Log {
    fn clear(&mut self) {
        self.entries.clear();
        self.words.clear();
        self.spots.clear();
    }
}

/// An atomic on its own cache line.
#[repr(align(128))]
#[derive(Default)]
struct Padded(AtomicUsize);

/// Reader counts per side. Each thread counts itself on one stripe, so lookups on
/// different threads don't contend for one cache line.
const STRIPES: usize = 16;

fn stripe() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static STRIPE: usize = NEXT.fetch_add(1, Ordering::Relaxed) % STRIPES;
    }
    STRIPE.with(|stripe| *stripe)
}

/// Leaves a side's reader count when dropped.
struct Reading<'a>(&'a AtomicUsize);

impl Drop for Reading<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

/// Shards whose trees one lookup walks together. Walking a few at once overlaps their cache
/// misses; walking every one at once holds each reader count longer and slows writers.
const READ_GROUP: usize = 16;

/// Counts a reader on every one of several shards until dropped.
struct ReadingAll<'a> {
    shards: &'a [Shard],
    stripe: usize,
    sides: [usize; SHARDS],
}

impl<'a> ReadingAll<'a> {
    fn enter(shards: &'a [Shard]) -> Self {
        let stripe = stripe();
        let mut sides = [0; SHARDS];
        for (side, shard) in sides.iter_mut().zip(shards) {
            *side = shard.enter(stripe);
        }
        Self {
            shards,
            stripe,
            sides,
        }
    }
}

impl Drop for ReadingAll<'_> {
    fn drop(&mut self) {
        for (shard, &side) in self.shards.iter().zip(&self.sides) {
            shard.readers[side][self.stripe]
                .0
                .fetch_sub(1, Ordering::Release);
        }
    }
}

const PRIMARY: usize = 0;
const MIRROR: usize = 1;

/// A lane's tree, kept twice so that lookups never wait for the lane. The primary copy
/// keeps the block lookups and takes each write. The mirror replays the logged outcome of
/// the write, which needs no lookups. Lookups read the mirror while the primary changes,
/// and the primary while the mirror catches up.
struct Shard {
    sides: [UnsafeCell<RattleTree>; 2],
    active: Padded,
    readers: [[Padded; STRIPES]; 2],
    /// The current write's changes. Its lock orders writers.
    log: Mutex<Log>,
}

// SAFETY: A reader only reads `sides[side]` while counted in `readers[side]` after seeing
// `side` active. A writer holds `log`, and only changes a side once it is inactive and its
// counts are zero; see `read` and `write`. `RattleTree` is `Send` and `Sync`.
unsafe impl Sync for Shard {}

impl Shard {
    fn new() -> Self {
        Self {
            sides: [
                UnsafeCell::new(RattleTree::new()),
                UnsafeCell::new(RattleTree::new()),
            ],
            active: Padded(AtomicUsize::new(PRIMARY)),
            readers: Default::default(),
            log: Mutex::new(Log::default()),
        }
    }

    /// Counts a reader on the active side on `stripe`, and returns that side. The caller
    /// may read it until it lowers `readers[side][stripe]`.
    fn enter(&self, stripe: usize) -> usize {
        loop {
            let side = self.active.0.load(Ordering::SeqCst);
            let count = &self.readers[side][stripe].0;
            count.fetch_add(1, Ordering::SeqCst);
            if self.active.0.load(Ordering::SeqCst) == side {
                return side;
            }
            count.fetch_sub(1, Ordering::Release);
        }
    }

    fn read<R>(&self, f: impl FnOnce(&RattleTree) -> R) -> R {
        let stripe = stripe();
        loop {
            let side = self.active.0.load(Ordering::SeqCst);
            let count = &self.readers[side][stripe].0;
            count.fetch_add(1, Ordering::SeqCst);
            let _reading = Reading(count);
            // A writer that switched `active` before the count rose may be changing `side`.
            if self.active.0.load(Ordering::SeqCst) == side {
                // SAFETY: No writer changes `side` while this reader is counted on it and
                // it is, or was after the count rose, active; see `write`.
                return f(unsafe { &*self.sides[side].get() });
            }
        }
    }

    /// Makes `side` inactive and waits until no reader is on it.
    fn vacate(&self, side: usize) {
        self.active.0.store(1 - side, Ordering::SeqCst);
        let mut spins = 0u32;
        while self.readers[side]
            .iter()
            .any(|count| count.0.load(Ordering::SeqCst) != 0)
        {
            if spins < 64 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    /// Runs `f` on the primary copy, which logs its changes, and then replays them on the
    /// mirror.
    fn write<R>(&self, f: impl FnOnce(&mut RattleTree, &mut Log) -> R) -> R {
        let mut log = self.log.lock();
        // The mirror has replayed every earlier write, so readers may move to it.
        self.vacate(PRIMARY);
        // SAFETY: The primary is inactive and has no readers; a reader that counts itself
        // on it from now on sees the mirror active and leaves without reading. `log`
        // excludes other writers.
        let result = f(unsafe { &mut *self.sides[PRIMARY].get() }, &mut log);
        self.vacate(MIRROR);
        // SAFETY: As above, for the mirror.
        let mirror = unsafe { &mut *self.sides[MIRROR].get() };
        for entry in &log.entries {
            mirror.replay_entry(&log, entry);
        }
        log.clear();
        result
    }

    /// Runs `f` on the primary copy, which has the block lookups the mirror lacks.
    fn read_primary<R>(&self, f: impl FnOnce(&RattleTree) -> R) -> R {
        let _log = self.log.lock();
        // SAFETY: Only a writer, which `log` excludes, changes the primary.
        f(unsafe { &*self.sides[PRIMARY].get() })
    }

    fn mutate(&self, entry: Entry) {
        self.write(|tree, log| {
            tree.replay_entry(log, &entry);
            log.entries.push(entry);
        });
    }
}

impl Default for RattleTree {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for RattleTree {
    fn drop(&mut self) {
        // SAFETY: `index` came from `rattle_kv_new` and is freed once.
        unsafe { ffi::rattle_kv_free(self.index.as_ptr()) }
    }
}

impl RattleTree {
    pub fn new() -> Self {
        // SAFETY: `rattle_kv_new` has no preconditions and returns a fresh box.
        let index = unsafe { ffi::rattle_kv_new() };
        let index = NonNull::new(index).expect("rattle_kv_new returned null");
        // SAFETY: `index` is a live index.
        let tree = unsafe { ffi::rattle_kv_tree(index.as_ptr()) };
        Self { index, tree }
    }

    fn read(&self) -> *const c_void {
        self.index.as_ptr()
    }

    fn write(&mut self) -> *mut c_void {
        self.index.as_ptr()
    }

    pub fn apply_event(&mut self, event: RouterEvent) -> Result<(), KvCacheEventError> {
        self.apply_event_reporting(event).map(|_| ())
    }

    /// Applies `event`, and returns whether it was a store that changed nothing.
    pub fn apply_event_reporting(&mut self, event: RouterEvent) -> Result<bool, KvCacheEventError> {
        self.apply_op(&Op::of(&event))
    }

    /// Applies `event` and logs it for this tree's mirror; returns whether it was
    /// a store that changed nothing.
    fn apply_logged(
        &mut self,
        event: &RouterEvent,
        log: &mut Log,
    ) -> Result<bool, KvCacheEventError> {
        let worker_id = event.worker_id;
        let dp_rank = event.event.dp_rank;
        match &event.event.data {
            KvCacheEventData::Stored(store) => {
                let words = log.words.len();
                let len = store.blocks.len();
                log.words
                    .extend(store.blocks.iter().map(|b| b.block_hash.0));
                log.words
                    .extend(store.blocks.iter().map(|b| b.tokens_hash.0));
                let (externals, locals) = log.words[words..].split_at(len);
                let parent = store.parent_hash.map(|hash| hash.0);
                // SAFETY: The slices are live for the call, and the tree is borrowed mutably.
                let status = unsafe {
                    ffi::rattle_kv_store(
                        self.write(),
                        worker_id,
                        dp_rank,
                        parent.is_some(),
                        parent.unwrap_or(0),
                        externals.as_ptr(),
                        len,
                        locals.as_ptr(),
                        len,
                    )
                };
                // A duplicate store changed nothing, so the mirror has nothing to replay.
                if status == DUPLICATE_STORE {
                    log.words.truncate(words);
                    return Ok(true);
                }
                let mut start = [0u32; 2];
                // SAFETY: `start` is live for the call.
                let started =
                    unsafe { ffi::rattle_kv_start(self.read(), start.as_mut_ptr(), start.len()) };
                log.entries.push(Entry::Store {
                    worker_id,
                    dp_rank,
                    started,
                    node: start[0],
                    pos: start[1],
                    words,
                    len,
                });
                event_error(status).map(|()| status == DUPLICATE_STORE)
            }
            KvCacheEventData::Removed(remove) => {
                let words = log.words.len();
                log.words
                    .extend(remove.block_hashes.iter().map(|hash| hash.0));
                let hashes = &log.words[words..];
                // SAFETY: As above.
                let status = unsafe {
                    ffi::rattle_kv_remove(
                        self.write(),
                        worker_id,
                        dp_rank,
                        hashes.as_ptr(),
                        hashes.len(),
                    )
                };
                log.words.truncate(words);
                let spots = log.spots.len();
                let room = 2 * remove.block_hashes.len();
                log.spots.resize(spots + room, 0);
                let out = &mut log.spots[spots..];
                // SAFETY: `out` is live for the call.
                let len = unsafe { ffi::rattle_kv_trail(self.read(), out.as_mut_ptr(), out.len()) }
                    .min(room);
                log.spots.truncate(spots + len);
                log.entries.push(Entry::Remove {
                    worker_id,
                    dp_rank,
                    spots,
                    len,
                });
                event_error(status).map(|()| false)
            }
            KvCacheEventData::Cleared => {
                let entry = Entry::Clear { worker_id, dp_rank };
                self.replay_entry(log, &entry);
                log.entries.push(entry);
                Ok(false)
            }
        }
    }

    /// Applies `entry`, logged in `log` by a primary that this tree mirrors.
    fn replay_entry(&mut self, log: &Log, entry: &Entry) {
        match *entry {
            Entry::Store {
                worker_id,
                dp_rank,
                started,
                node,
                pos,
                words,
                len,
            } => {
                let (externals, locals) = log.words[words..words + 2 * len].split_at(len);
                // SAFETY: The slices are live for the call, and the tree is borrowed mutably.
                unsafe {
                    ffi::rattle_kv_replay_store(
                        self.write(),
                        worker_id,
                        dp_rank,
                        started,
                        node,
                        pos,
                        externals.as_ptr(),
                        len,
                        locals.as_ptr(),
                        len,
                    )
                };
            }
            Entry::Remove {
                worker_id,
                dp_rank,
                spots,
                len,
            } => {
                let trail = &log.spots[spots..spots + len];
                // SAFETY: As above.
                unsafe {
                    ffi::rattle_kv_replay_remove(
                        self.write(),
                        worker_id,
                        dp_rank,
                        trail.as_ptr(),
                        trail.len(),
                    )
                };
            }
            Entry::Clear { worker_id, dp_rank } => {
                // SAFETY: The tree is borrowed mutably.
                unsafe { ffi::rattle_kv_clear(self.write(), worker_id, dp_rank) };
            }
            Entry::RemoveWorker(worker_id) => self.remove_worker(worker_id),
            Entry::RemoveRank(worker_id, dp_rank) => self.remove_worker_dp_rank(worker_id, dp_rank),
            Entry::Anchor {
                worker_id,
                dp_rank,
                id,
                local,
            } => self.anchor(worker_id, dp_rank, id, local, false),
        }
    }

    fn apply_op(&mut self, op: &Op) -> Result<bool, KvCacheEventError> {
        match op {
            Op::Store {
                worker_id,
                dp_rank,
                parent,
                externals,
                locals,
            } => {
                // SAFETY: The slices are live for the call, and the tree is borrowed mutably.
                let status = unsafe {
                    ffi::rattle_kv_store(
                        self.write(),
                        *worker_id,
                        *dp_rank,
                        parent.is_some(),
                        parent.unwrap_or(0),
                        externals.as_ptr(),
                        externals.len(),
                        locals.as_ptr(),
                        locals.len(),
                    )
                };
                event_error(status).map(|()| status == DUPLICATE_STORE)
            }
            Op::Remove {
                worker_id,
                dp_rank,
                externals,
            } => {
                // SAFETY: As above.
                let status = unsafe {
                    ffi::rattle_kv_remove(
                        self.write(),
                        *worker_id,
                        *dp_rank,
                        externals.as_ptr(),
                        externals.len(),
                    )
                };
                event_error(status).map(|()| false)
            }
            Op::Clear { worker_id, dp_rank } => {
                // SAFETY: The tree is borrowed mutably.
                unsafe { ffi::rattle_kv_clear(self.write(), *worker_id, *dp_rank) };
                Ok(false)
            }
        }
    }

    pub fn find_matches(&self, sequence: &[LocalBlockHash], early_exit: bool) -> OverlapScores {
        self.find_match_details(sequence, early_exit).overlap_scores
    }

    /// The external hashes of the blocks a full-length match walks, in order.
    pub fn match_path(&self, sequence: &[LocalBlockHash]) -> Vec<ExternalSequenceBlockHash> {
        // `LocalBlockHash` is a transparent `u64`.
        let query: Vec<u64> = sequence.iter().map(|h| h.0).collect();
        let mut externals = vec![0u64; query.len()];
        // SAFETY: Read-only call with buffers as long as the lengths passed.
        let count = unsafe {
            ffi::rattle_kv_match_path(
                self.read(),
                query.as_ptr(),
                query.len(),
                externals.as_mut_ptr(),
                externals.len(),
            )
        };
        externals.truncate(count.min(query.len()));
        externals
            .into_iter()
            .map(ExternalSequenceBlockHash)
            .collect()
    }

    /// How many blocks `worker` holds, or `None` for a rank the tree doesn't know.
    pub fn rank_len(&self, worker: WorkerWithDpRank) -> Option<usize> {
        // SAFETY: Read-only call.
        let len = unsafe { ffi::rattle_kv_rank_len(self.read(), worker.worker_id, worker.dp_rank) };
        (len != u64::MAX).then_some(len as usize)
    }

    /// [`Self::find_match_details`], and with `retain_kv_transfer_chain` the
    /// matched path as the transfer chain, as `RadixTree` retains it.
    pub fn find_match_details_with_options(
        &self,
        sequence: &[LocalBlockHash],
        early_exit: bool,
        retain_kv_transfer_chain: bool,
    ) -> MatchDetails {
        let mut details = self.find_match_details(sequence, early_exit);
        if retain_kv_transfer_chain {
            details.retain_kv_transfer_candidates(self.match_path(sequence));
        }
        details
    }

    /// [`Self::find_match_details`] without an early exit, reporting to
    /// `observer` as `RadixTree` does: the first block's ranks, then each
    /// matched block with its one-based position.
    pub fn find_match_details_with_observer(
        &self,
        sequence: &[LocalBlockHash],
        retain_kv_transfer_chain: bool,
        observer: &mut dyn MatchObserver,
    ) -> MatchDetails {
        let mut details = self.find_match_details(sequence, false);
        let path = self.match_path(sequence);
        if retain_kv_transfer_chain {
            details.retain_kv_transfer_candidates(path.clone());
        }
        if !path.is_empty() {
            observer.reserve_workers(details.overlap_scores.scores.len());
            for &worker in details.overlap_scores.scores.keys() {
                observer.observe_worker(worker);
            }
        }
        for (offset, hash) in path.into_iter().enumerate() {
            observer.observe_block(offset + 1, hash);
        }
        details
    }

    /// Scores, and the last block that each scored rank matched.
    pub fn find_match_details(
        &self,
        sequence: &[LocalBlockHash],
        early_exit: bool,
    ) -> MatchDetails {
        let mut details = MatchDetails::new();
        if !sequence.is_empty() {
            gather(
                |matcher| self.search(matcher, words(sequence), early_exit),
                |scratch, count| fill_details(scratch, count, &mut details),
            );
        }
        details
    }

    /// Adds this tree's scores for `query` to `matcher`'s.
    fn search(&self, matcher: *mut c_void, query: &[u64], early_exit: bool) {
        // SAFETY: Read-only on the tree; `matcher` is the caller's, and `query` is live.
        unsafe {
            ffi::rattle_kv_matcher_find(
                self.read(),
                matcher,
                query.as_ptr(),
                query.len(),
                early_exit,
            )
        }
    }

    /// Installs the structural anchor `id` for the rank. `mapped` keeps the tree's block
    /// lookups, which only a primary copy has.
    fn anchor(&mut self, worker_id: WorkerId, dp_rank: u32, id: u64, local: u64, mapped: bool) {
        // SAFETY: The tree is borrowed mutably.
        unsafe { ffi::rattle_kv_anchor(self.write(), worker_id, dp_rank, id, local, mapped) }
    }

    /// Adds this tree's scores for `query`, whose first block is the anchor `id`, to
    /// `matcher`'s.
    fn search_anchored(&self, matcher: *mut c_void, id: u64, query: &[u64]) {
        // SAFETY: Read-only on the tree; `matcher` is the caller's, and `query` is live.
        unsafe {
            ffi::rattle_kv_matcher_find_anchored(
                self.read(),
                matcher,
                id,
                query.as_ptr(),
                query.len(),
                false,
            )
        }
    }

    pub fn remove_worker(&mut self, worker_id: WorkerId) {
        // SAFETY: The tree is borrowed mutably.
        unsafe { ffi::rattle_kv_remove_worker(self.write(), worker_id) }
    }

    pub fn remove_worker_dp_rank(&mut self, worker_id: WorkerId, dp_rank: DpRank) {
        // SAFETY: The tree is borrowed mutably.
        unsafe { ffi::rattle_kv_remove_worker_dp_rank(self.write(), worker_id, dp_rank) }
    }

    pub fn clear_all_blocks(&mut self, worker_id: WorkerId) {
        // SAFETY: The tree is borrowed mutably.
        unsafe { ffi::rattle_kv_clear_all_blocks(self.write(), worker_id) }
    }

    pub fn current_size(&self) -> usize {
        // SAFETY: Read-only call.
        unsafe { ffi::rattle_kv_current_size(self.read()) }
    }

    pub fn contains_worker_block(
        &self,
        worker: WorkerWithDpRank,
        block_hash: ExternalSequenceBlockHash,
    ) -> bool {
        // SAFETY: Read-only call.
        unsafe {
            ffi::rattle_kv_contains(self.read(), worker.worker_id, worker.dp_rank, block_hash.0)
        }
    }

    /// Every registered rank and its block count, ordered by rank.
    pub fn rank_blocks(&self) -> Vec<(WorkerWithDpRank, usize)> {
        // SAFETY: Read-only calls with buffers as long as the lengths passed.
        let mut capacity = unsafe { ffi::rattle_kv_rank_count(self.read()) };
        loop {
            let mut worker_ids = vec![0u64; capacity];
            let mut dp_ranks = vec![0u32; capacity];
            let mut counts = vec![0u64; capacity];
            let count = unsafe {
                ffi::rattle_kv_rank_blocks(
                    self.read(),
                    worker_ids.as_mut_ptr(),
                    capacity,
                    dp_ranks.as_mut_ptr(),
                    capacity,
                    counts.as_mut_ptr(),
                    capacity,
                )
            };
            if count > capacity {
                capacity = count;
                continue;
            }
            return (0..count)
                .map(|i| {
                    (
                        WorkerWithDpRank::new(worker_ids[i], dp_ranks[i]),
                        counts[i] as usize,
                    )
                })
                .collect();
        }
    }

    pub fn get_workers(&self) -> Vec<WorkerId> {
        let mut workers: Vec<WorkerId> = self
            .rank_blocks()
            .into_iter()
            .map(|(worker, _)| worker.worker_id)
            .collect();
        workers.dedup();
        workers
    }

    /// The tree as stored events, parents before children. Takes `&mut self` because the
    /// dump is staged inside the Rattle index.
    pub fn dump_tree_as_events(&mut self) -> Vec<RouterEvent> {
        // SAFETY: The tree is borrowed mutably, and every buffer is as long as its length.
        let event_count = unsafe { ffi::rattle_kv_dump_take(self.write()) };
        let block_count = unsafe { ffi::rattle_kv_dump_block_count(self.read()) };
        let mut worker_ids = vec![0u64; event_count];
        let mut dp_ranks = vec![0u32; event_count];
        let mut has_parents = vec![0u8; event_count];
        let mut parents = vec![0u64; event_count];
        let mut starts = vec![0u64; event_count];
        let mut ends = vec![0u64; event_count];
        let mut externals = vec![0u64; block_count];
        let mut locals = vec![0u64; block_count];
        unsafe {
            ffi::rattle_kv_dump_read(
                self.write(),
                worker_ids.as_mut_ptr(),
                event_count,
                dp_ranks.as_mut_ptr(),
                event_count,
                has_parents.as_mut_ptr(),
                event_count,
                parents.as_mut_ptr(),
                event_count,
                starts.as_mut_ptr(),
                event_count,
                ends.as_mut_ptr(),
                event_count,
                externals.as_mut_ptr(),
                block_count,
                locals.as_mut_ptr(),
                block_count,
            )
        };
        (0..event_count)
            .map(|i| {
                let blocks = (starts[i] as usize..ends[i] as usize)
                    .map(|b| KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(externals[b]),
                        tokens_hash: LocalBlockHash(locals[b]),
                        mm_extra_info: None,
                    })
                    .collect();
                RouterEvent::new(
                    worker_ids[i],
                    KvCacheEvent {
                        event_id: i as u64,
                        data: KvCacheEventData::Stored(KvCacheStoreData {
                            parent_hash: (has_parents[i] != 0)
                                .then_some(ExternalSequenceBlockHash(parents[i])),
                            start_position: None,
                            blocks,
                        }),
                        dp_rank: dp_ranks[i],
                    },
                )
            })
            .collect()
    }
}

/// How many trees a [`RattleIndexer`] keeps. Lanes past this many share trees.
const SHARDS: usize = 64;
/// The most queued events that a lane applies under one write lock.
const EVENT_BATCH: usize = 1024;

/// A [`RattleTree`] for each lane of a [`crate::ThreadPoolIndexer`]. A rank's events all reach
/// one lane, so its blocks are all in that lane's tree, which only that lane writes.
pub struct RattleIndexer {
    shards: Box<[Shard]>,
    lanes: AtomicUsize,
    /// Whether `resident_blocks` holds a tracker, so lanes skip its lock when it doesn't.
    tracking: AtomicBool,
    resident_blocks: Mutex<Option<ResidentBlockTracker>>,
    pub(crate) native_block_ids: crate::native_block_ids::NativeBlockIds,
}

impl Default for RattleIndexer {
    fn default() -> Self {
        Self {
            shards: (0..SHARDS).map(|_| Shard::new()).collect(),
            lanes: AtomicUsize::new(0),
            tracking: AtomicBool::new(false),
            resident_blocks: Mutex::new(None),
            native_block_ids: Default::default(),
        }
    }
}

impl RattleIndexer {
    pub fn new() -> Self {
        Self::default()
    }

    /// The trees that lanes have started on.
    fn live_shards(&self) -> &[Shard] {
        let lanes = self.lanes.load(Ordering::Acquire).clamp(1, SHARDS);
        &self.shards[..lanes]
    }

    /// Scores, and the last block that each scored rank matched.
    pub fn find_match_details(
        &self,
        sequence: &[LocalBlockHash],
        early_exit: bool,
    ) -> MatchDetails {
        let mut details = MatchDetails::new();
        if !sequence.is_empty() {
            gather(
                |matcher| self.search(matcher, words(sequence), early_exit),
                |scratch, count| fill_details(scratch, count, &mut details),
            );
        }
        details
    }

    /// Scores only, without the last matched blocks.
    fn overlap_scores(&self, sequence: &[LocalBlockHash], early_exit: bool) -> OverlapScores {
        let mut scores = OverlapScores::new();
        if !sequence.is_empty() {
            gather(
                |matcher| self.search(matcher, words(sequence), early_exit),
                |scratch, count| fill_scores(scratch, count, &mut scores.scores, None),
            );
        }
        scores
    }

    /// Adds every tree's scores for `query` to `matcher`'s.
    fn search(&self, matcher: *mut c_void, query: &[u64], early_exit: bool) {
        for group in self.live_shards().chunks(READ_GROUP) {
            Self::search_group(group, matcher, query, early_exit);
        }
    }

    /// Searches a few shards' trees together, holding each one's reader count throughout.
    fn search_group(shards: &[Shard], matcher: *mut c_void, query: &[u64], early_exit: bool) {
        let reading = ReadingAll::enter(shards);
        let mut trees = [std::ptr::null::<c_void>(); SHARDS];
        for (tree, (shard, &side)) in trees.iter_mut().zip(shards.iter().zip(&reading.sides)) {
            // SAFETY: This reader is counted on `side`, which no writer changes meanwhile.
            *tree = unsafe { &*shard.sides[side].get() }.tree;
        }
        // SAFETY: Every tree is read-only while `reading` lives; the rest are live too.
        unsafe {
            ffi::rattle_kv_matcher_find_many(
                trees.as_ptr(),
                shards.len(),
                matcher,
                query.as_ptr(),
                query.len(),
                early_exit,
            )
        }
    }

    /// The longest matched path in any tree.
    fn match_path(&self, sequence: &[LocalBlockHash]) -> Vec<ExternalSequenceBlockHash> {
        let mut longest = Vec::new();
        for shard in self.live_shards() {
            let path = shard.read(|tree| tree.match_path(sequence));
            if path.len() > longest.len() {
                longest = path;
            }
        }
        longest
    }

    /// See [`RattleTree::find_match_details_with_options`].
    pub fn find_match_details_with_options(
        &self,
        sequence: &[LocalBlockHash],
        early_exit: bool,
        retain_kv_transfer_chain: bool,
    ) -> MatchDetails {
        let mut details = self.find_match_details(sequence, early_exit);
        if retain_kv_transfer_chain {
            details.retain_kv_transfer_candidates(self.match_path(sequence));
        }
        details
    }

    /// See [`RattleTree::find_match_details_with_observer`].
    pub fn find_match_details_with_observer(
        &self,
        sequence: &[LocalBlockHash],
        retain_kv_transfer_chain: bool,
        observer: &mut dyn MatchObserver,
    ) -> MatchDetails {
        let mut details = self.find_match_details(sequence, false);
        let path = self.match_path(sequence);
        if retain_kv_transfer_chain {
            details.retain_kv_transfer_candidates(path.clone());
        }
        if !path.is_empty() {
            observer.reserve_workers(details.overlap_scores.scores.len());
            for &worker in details.overlap_scores.scores.keys() {
                observer.observe_worker(worker);
            }
        }
        for (offset, hash) in path.into_iter().enumerate() {
            observer.observe_block(offset + 1, hash);
        }
        details
    }

    /// How many blocks `worker` holds across the trees, or `None` if no tree knows it.
    fn rank_len(&self, worker: WorkerWithDpRank) -> Option<usize> {
        let mut total = None;
        for shard in self.live_shards() {
            if let Some(len) = shard.read(|tree| tree.rank_len(worker)) {
                total = Some(total.unwrap_or(0) + len);
            }
        }
        total
    }

    /// Every registered rank and its block count across the trees, ordered by rank.
    fn rank_blocks(&self) -> Vec<(WorkerWithDpRank, usize)> {
        let mut counts: Vec<(WorkerWithDpRank, usize)> = Vec::new();
        for shard in self.live_shards() {
            counts.extend(shard.read(|tree| tree.rank_blocks()));
        }
        counts.sort_unstable_by_key(|&(worker, _)| (worker.worker_id, worker.dp_rank));
        counts.dedup_by(|later, earlier| {
            let same = later.0 == earlier.0;
            if same {
                earlier.1 += later.1;
            }
            same
        });
        counts
    }

    /// Applies `event` to `shard` and counts it, and then sets its rank's resident count.
    fn apply(
        &self,
        shard: &Shard,
        event: RouterEvent,
        counters: Option<&crate::PreBoundEventCounters>,
    ) -> bool {
        let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
        let applied = shard.write(|tree, behind| self.apply_to(tree, behind, event, counters));
        if self.tracking.load(Ordering::Acquire) {
            let len = self.rank_len(worker);
            if let Some(tracker) = self.resident_blocks.lock().as_mut() {
                tracker.update(worker, len);
            }
        }
        applied
    }

    /// Applies `first` and the events queued behind it in one write, so the copies trade
    /// places once per batch instead of once per event. Observed events are noted in
    /// `observed` to be recorded once the write is visible. Returns the task that ended
    /// the batch, if it is not an event.
    #[cfg_attr(not(feature = "bench"), allow(unused_variables, clippy::ptr_arg))]
    fn write_batch(
        &self,
        shard: &Shard,
        receiver: &flume::Receiver<WorkerTask>,
        first: WorkerTask,
        counters: Option<&crate::PreBoundEventCounters>,
        observed: &mut Vec<(u32, bool)>,
    ) -> Option<WorkerTask> {
        shard.write(|tree, behind| {
            let mut task = first;
            let mut applied = 0;
            loop {
                match task {
                    WorkerTask::Event(event) => {
                        self.apply_to(tree, behind, event, counters);
                    }
                    #[cfg(feature = "bench")]
                    WorkerTask::ObservedEvent {
                        event,
                        correlation_id,
                    } => {
                        let ok = self.apply_to(tree, behind, event, counters);
                        observed.push((correlation_id, ok));
                    }
                    other => return Some(other),
                }
                applied += 1;
                if applied == EVENT_BATCH {
                    return None;
                }
                match receiver.try_recv() {
                    Ok(queued) => task = queued,
                    Err(_) => return None,
                }
            }
        })
    }

    /// Applies `event` to `tree` and counts it.
    fn apply_to(
        &self,
        tree: &mut RattleTree,
        behind: &mut Log,
        event: RouterEvent,
        counters: Option<&crate::PreBoundEventCounters>,
    ) -> bool {
        self.native_block_ids.observe(&event);
        let kind = crate::EventKind::of(&event.event.data);
        let result = tree.apply_logged(&event, behind);
        if let Err(error) = &result {
            tracing::warn!(?error, "Failed to apply event");
        }
        let applied = result.is_ok();
        if let Some(counters) = counters {
            if result == Ok(true) {
                counters.inc_warning(crate::EventWarningKind::DuplicateStore);
            }
            counters.inc(kind, result.map(|_| ()));
        }
        applied
    }
}

impl SyncIndexer for RattleIndexer {
    fn worker(
        &self,
        event_receiver: flume::Receiver<WorkerTask>,
        metrics: Option<Arc<KvIndexerMetrics>>,
    ) -> anyhow::Result<()> {
        let lane = self.lanes.fetch_add(1, Ordering::AcqRel);
        self.run_lane(lane, event_receiver, metrics)
    }

    fn lane_worker(
        &self,
        lane: usize,
        event_receiver: flume::Receiver<WorkerTask>,
        metrics: Option<Arc<KvIndexerMetrics>>,
    ) -> anyhow::Result<()> {
        self.lanes.fetch_max(lane + 1, Ordering::AcqRel);
        self.run_lane(lane, event_receiver, metrics)
    }

    fn stats_span_every_lane(&self) -> bool {
        true
    }

    fn find_matches(&self, sequence: &[LocalBlockHash], early_exit: bool) -> OverlapScores {
        self.overlap_scores(sequence, early_exit)
    }

    fn find_matches_from_anchor(
        &self,
        anchor: AnchorRef,
        suffix: &[LocalBlockHash],
    ) -> Result<OverlapScores, KvRouterError> {
        let mut query = Vec::with_capacity(suffix.len() + 1);
        query.push(anchor.anchor_local_hash.0);
        query.extend_from_slice(words(suffix));
        let mut scores = OverlapScores::new();
        gather(
            |matcher| {
                for shard in self.live_shards() {
                    shard.read(|tree| tree.search_anchored(matcher, anchor.anchor_id.0, &query));
                }
            },
            |scratch, count| fill_scores(scratch, count, &mut scores.scores, None),
        );
        // The anchor stands for the prefix above it, which this index doesn't hold.
        let above = anchor.anchor_depth.saturating_sub(1) as u32;
        if above > 0 {
            for score in scores.scores.values_mut() {
                *score += above;
            }
        }
        Ok(scores)
    }

    fn dump_events(&self) -> Option<Vec<RouterEvent>> {
        let mut events = Vec::new();
        for shard in self.live_shards() {
            events.extend(shard.write(|tree, _| tree.dump_tree_as_events()));
        }
        self.native_block_ids.attach_to_dump(&mut events);
        Some(events)
    }
}

impl AnchorCapableSyncIndexer for RattleIndexer {}

impl RattleIndexer {
    /// Applies lane `lane`'s tasks to its tree until the lane closes.
    fn run_lane(
        &self,
        lane: usize,
        event_receiver: flume::Receiver<WorkerTask>,
        metrics: Option<Arc<KvIndexerMetrics>>,
    ) -> anyhow::Result<()> {
        let shard = &self.shards[lane % SHARDS];
        let counters = metrics.as_ref().map(|m| m.prebind());
        let mut approximate_lru = ApproximateLruLane::default();
        #[cfg(feature = "bench")]
        let mut observation = crate::WorkerObservationState::default();
        let mut observed = Vec::new();
        let mut next = None;
        loop {
            let task = match next.take() {
                Some(task) => task,
                None => match event_receiver.recv() {
                    Ok(task) => task,
                    Err(_) => break,
                },
            };
            match task {
                task @ WorkerTask::Event(_) if !self.tracking.load(Ordering::Acquire) => {
                    next = self.write_batch(
                        shard,
                        &event_receiver,
                        task,
                        counters.as_ref(),
                        &mut observed,
                    );
                    #[cfg(feature = "bench")]
                    for (correlation_id, applied) in observed.drain(..) {
                        observation.record(correlation_id, applied);
                    }
                }
                #[cfg(feature = "bench")]
                task @ WorkerTask::ObservedEvent { .. }
                    if !self.tracking.load(Ordering::Acquire) =>
                {
                    next = self.write_batch(
                        shard,
                        &event_receiver,
                        task,
                        counters.as_ref(),
                        &mut observed,
                    );
                    for (correlation_id, applied) in observed.drain(..) {
                        observation.record(correlation_id, applied);
                    }
                }
                WorkerTask::Event(event) => {
                    self.apply(shard, event, counters.as_ref());
                }
                WorkerTask::EventWithAck { event, resp } => {
                    let applied = self.apply(shard, event, counters.as_ref());
                    let _ = resp.send(applied);
                }
                WorkerTask::ApproximateLru(task) => {
                    approximate_lru.observe_task(&task);
                    let ApproximateLruTask {
                        command,
                        response,
                        fallback_prune_manager,
                        ..
                    } = task;
                    let result = approximate_lru.apply(command).and_then(|output| {
                        for event in output.events {
                            if !self.apply(shard, event, counters.as_ref()) {
                                return Err(KvRouterError::IndexerDroppedRequest);
                            }
                        }
                        if let Some(update) = output.ttl_update {
                            let manager = fallback_prune_manager.as_ref().ok_or_else(|| {
                                KvRouterError::Unsupported(
                                    "approximate LRU TTL fallback requires a prune manager"
                                        .to_string(),
                                )
                            })?;
                            update.apply(manager);
                        }
                        Ok(output.reply)
                    });
                    if let Some(response) = response {
                        let _ = response.send(result);
                    }
                }
                #[cfg(feature = "bench")]
                WorkerTask::InstallObservation { writer, resp } => {
                    observation.install(writer, resp);
                }
                #[cfg(feature = "bench")]
                WorkerTask::ObservedEvent {
                    event,
                    correlation_id,
                } => {
                    let applied = self.apply(shard, event, counters.as_ref());
                    observation.record(correlation_id, applied);
                }
                #[cfg(feature = "bench")]
                WorkerTask::SealObservation(resp) => observation.seal(resp),
                #[cfg(feature = "bench")]
                WorkerTask::HarvestObservation(resp) => observation.harvest(resp),
                WorkerTask::Anchor { worker, anchor } => {
                    let entry = Entry::Anchor {
                        worker_id: worker.worker_id,
                        dp_rank: worker.dp_rank,
                        id: anchor.anchor_id.0,
                        local: anchor.anchor_local_hash.0,
                    };
                    shard.write(|tree, log| {
                        tree.anchor(
                            worker.worker_id,
                            worker.dp_rank,
                            anchor.anchor_id.0,
                            anchor.anchor_local_hash.0,
                            true,
                        );
                        log.entries.push(entry);
                    });
                }
                WorkerTask::RemoveWorker {
                    worker_id,
                    sweep_tree,
                    resp,
                } => {
                    approximate_lru.forget_worker(worker_id);
                    self.native_block_ids.remove_worker(worker_id);
                    // Every lane gets this barrier and drops the worker from its own tree.
                    // The sweep that follows it covers trees that no lane runs on.
                    shard.mutate(Entry::RemoveWorker(worker_id));
                    if sweep_tree {
                        for other in self.live_shards() {
                            other.mutate(Entry::RemoveWorker(worker_id));
                        }
                    }
                    if let Some(tracker) = self.resident_blocks.lock().as_mut() {
                        tracker.remove(|worker| worker.worker_id == worker_id);
                    }
                    let _ = resp.send(());
                }
                WorkerTask::RemoveWorkerDpRank {
                    worker_id,
                    dp_rank,
                    sweep_tree,
                } => {
                    let rank = WorkerWithDpRank::new(worker_id, dp_rank);
                    approximate_lru.forget_rank(rank);
                    self.native_block_ids.remove_rank(rank);
                    shard.mutate(Entry::RemoveRank(worker_id, dp_rank));
                    if sweep_tree {
                        for other in self.live_shards() {
                            other.mutate(Entry::RemoveRank(worker_id, dp_rank));
                        }
                    }
                    if let Some(tracker) = self.resident_blocks.lock().as_mut() {
                        tracker.remove(|worker| worker == rank);
                    }
                }
                WorkerTask::DumpEvents(sender) => {
                    let _ = sender.send(Ok(Vec::new()));
                }
                WorkerTask::Stats(sender) => {
                    // Lane 0 answers for every tree, since the lanes' answers are summed; the
                    // pool flushes every lane first (`stats_span_every_lane`).
                    let counts = if lane == 0 {
                        self.rank_blocks()
                    } else {
                        Vec::new()
                    };
                    let _ = sender.send(WorkerLookupStats::from_worker_block_counts(counts));
                }
                WorkerTask::ContainsWorkerBlock {
                    worker,
                    block_hash,
                    resp,
                } => {
                    let resident = self.live_shards().iter().any(|shard| {
                        shard.read_primary(|tree| tree.contains_worker_block(worker, block_hash))
                    });
                    let _ = resp.send(resident);
                }
                WorkerTask::Flush(sender) => {
                    let _ = sender.send(());
                }
                WorkerTask::TrackResidentBlocks(counts) => {
                    // Every lane gets the same handle; the first one starts the shared tracker
                    // with every rank the trees hold. Another lane may have applied events
                    // untracked until this task reached it, so each later lane recounts.
                    let mut resident_blocks = self.resident_blocks.lock();
                    match resident_blocks.as_mut() {
                        Some(tracker) => tracker.resync(&self.rank_blocks()),
                        None => {
                            *resident_blocks =
                                Some(ResidentBlockTracker::new(counts, self.rank_blocks()));
                            self.tracking.store(true, Ordering::Release);
                        }
                    }
                }
                WorkerTask::Terminate => {
                    // Readers get `None` instead of counts that nothing updates anymore.
                    self.tracking.store(false, Ordering::Release);
                    self.resident_blocks.lock().take();
                    break;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use rustc_hash::{FxHashMap, FxHashSet};

    use super::*;
    use crate::testing::{
        make_clear_event_with_dp_rank, make_store_event_with_parent, remove_event,
    };

    fn on(worker: WorkerWithDpRank, mut event: RouterEvent) -> RouterEvent {
        event.worker_id = worker.worker_id;
        event.event.dp_rank = worker.dp_rank;
        event
    }

    fn local(doc: &[u64]) -> Vec<LocalBlockHash> {
        doc.iter().copied().map(LocalBlockHash).collect()
    }

    /// Which sequence hashes each rank holds, where a removal also drops every held block
    /// that extends the removed one: a rank's score is how many leading blocks it holds.
    /// `RadixTree` keeps such descendants when they sit below another node (the
    /// `TODO(CORRECTNESS)` in its `apply_removed`), so it isn't the reference here.
    #[derive(Default)]
    struct Model {
        held: FxHashMap<WorkerWithDpRank, FxHashSet<ExternalSequenceBlockHash>>,
    }

    impl Model {
        fn holds(&self, worker: WorkerWithDpRank, hash: ExternalSequenceBlockHash) -> bool {
            self.held
                .get(&worker)
                .is_some_and(|set| set.contains(&hash))
        }

        fn apply(&mut self, event: &RouterEvent, docs: &[Vec<ExternalSequenceBlockHash>]) {
            let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
            match &event.event.data {
                KvCacheEventData::Stored(store) => {
                    let set = self.held.entry(worker).or_default();
                    if store.parent_hash.is_none_or(|parent| set.contains(&parent)) {
                        set.extend(store.blocks.iter().map(|block| block.block_hash));
                    }
                }
                KvCacheEventData::Removed(remove) => {
                    let set = self.held.entry(worker).or_default();
                    for hash in &remove.block_hashes {
                        set.remove(hash);
                        for doc in docs {
                            if let Some(pos) = doc.iter().position(|h| h == hash) {
                                for later in &doc[pos + 1..] {
                                    set.remove(later);
                                }
                            }
                        }
                    }
                }
                KvCacheEventData::Cleared => {
                    self.held.remove(&worker);
                }
            }
        }

        fn scores(&self, doc: &[ExternalSequenceBlockHash]) -> FxHashMap<WorkerWithDpRank, u32> {
            self.held
                .keys()
                .map(|&worker| {
                    let leading = doc.iter().take_while(|&&h| self.holds(worker, h)).count();
                    (worker, leading as u32)
                })
                .filter(|&(_, leading)| leading > 0)
                .collect()
        }
    }

    /// Runs `RadixTree`'s random workload, and checks after every step that the Rattle tree,
    /// and a tree replayed from its dump, score each document as the model does.
    #[test]
    fn matches_the_model_on_random_events() {
        let workers = [
            WorkerWithDpRank::new(1, 0),
            WorkerWithDpRank::new(1, 1),
            WorkerWithDpRank::new(2, 0),
            WorkerWithDpRank::new(3, 0),
        ];
        for seed in 0..16 {
            let mut rng = fastrand::Rng::with_seed(seed);
            let mut docs = vec![(1..=24).collect::<Vec<u64>>()];
            for doc_id in 1..10 {
                let parent = &docs[rng.usize(..docs.len())];
                let mut doc = parent[..rng.usize(1..parent.len())].to_vec();
                doc.extend((0..rng.u64(1..=12)).map(|i| 1000 * doc_id + i));
                docs.push(doc);
            }
            let doc_hashes: Vec<Vec<ExternalSequenceBlockHash>> = docs
                .iter()
                .map(|doc| {
                    compute_seq_hash_for_block(&local(doc))
                        .into_iter()
                        .map(ExternalSequenceBlockHash)
                        .collect()
                })
                .collect();

            let mut model = Model::default();
            let mut tree = RattleTree::new();
            for step in 0..1500 {
                let worker = workers[rng.usize(..workers.len())];
                let doc_id = rng.usize(..docs.len());
                let (doc, hashes) = (&docs[doc_id], &doc_hashes[doc_id]);
                let held: Vec<usize> = (0..doc.len())
                    .filter(|&pos| model.holds(worker, hashes[pos]))
                    .collect();
                let event = match rng.u32(..100) {
                    0..45 => {
                        let starts: Vec<usize> = (0..doc.len())
                            .filter(|&pos| pos == 0 || model.holds(worker, hashes[pos - 1]))
                            .collect();
                        let start = starts[rng.usize(..starts.len())];
                        let end = rng.usize(start + 1..=doc.len());
                        let store =
                            make_store_event_with_parent(0, &doc[..start], &doc[start..end]);
                        on(worker, store)
                    }
                    45..75 if !held.is_empty() => {
                        let pos = held[rng.usize(..held.len())];
                        on(worker, remove_event(0, 0, 0, vec![hashes[pos]]))
                    }
                    75..95 if !held.is_empty() => {
                        let from = held[rng.usize(..held.len())];
                        let run = held.iter().rev().take_while(|&&pos| pos >= from);
                        on(
                            worker,
                            remove_event(0, 0, 0, run.map(|&pos| hashes[pos]).collect()),
                        )
                    }
                    95..98 => make_clear_event_with_dp_rank(worker.worker_id, worker.dp_rank),
                    98 => {
                        tree.remove_worker(worker.worker_id);
                        model.held.retain(|w, _| w.worker_id != worker.worker_id);
                        continue;
                    }
                    99 => {
                        tree.clear_all_blocks(worker.worker_id);
                        model.held.retain(|w, _| w.worker_id != worker.worker_id);
                        continue;
                    }
                    _ => continue,
                };
                model.apply(&event, &doc_hashes);
                let debug_event = format!("{:?}", event.event.data);
                tree.apply_event(event).unwrap_or_else(|error| {
                    panic!("seed {seed} step {step} {debug_event}: {error:?}")
                });

                let mut replayed = RattleTree::new();
                for event in tree.dump_tree_as_events() {
                    replayed.apply_event(event).unwrap();
                }
                let size: usize = model.held.values().map(FxHashSet::len).sum();
                assert_eq!(tree.current_size(), size, "seed {seed} step {step}");
                for (doc, hashes) in docs.iter().zip(&doc_hashes) {
                    let query = local(doc);
                    let details = tree.find_match_details(&query, false);
                    let ours = details.overlap_scores.scores;
                    assert_eq!(
                        model.scores(hashes),
                        ours,
                        "seed {seed} step {step} {doc:?}"
                    );
                    for (worker, &score) in &ours {
                        assert_eq!(
                            details.last_matched_hashes[worker],
                            hashes[score as usize - 1]
                        );
                    }
                    assert_eq!(replayed.find_matches(&query, false).scores, ours);
                }
            }
        }
    }

    #[test]
    fn early_exit_stops_at_a_single_rank() {
        let mut tree = RattleTree::new();
        tree.apply_event(crate::testing::make_store_event(1, &[1, 2, 3]))
            .unwrap();
        let scores = tree.find_matches(&local(&[1, 2, 3]), true).scores;
        assert_eq!(scores.get(&WorkerWithDpRank::new(1, 0)), Some(&1));
        let scores = tree.find_matches(&local(&[1, 2, 3]), false).scores;
        assert_eq!(scores.get(&WorkerWithDpRank::new(1, 0)), Some(&3));
    }

    /// Branch-sharded routing over Rattle shards scores as it does over CRTC shards, which
    /// exercises anchor installs, anchored stores, and anchored matches.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn branch_sharded_rattle_scores_as_branch_sharded_crtc() {
        for case in 0..8u64 {
            check_branch_sharded_case(case).await;
        }
    }

    #[tokio::test]
    async fn worker_stats_include_events_queued_on_every_lane() {
        use crate::{KvIndexerInterface, ThreadPoolIndexer};

        let indexer = ThreadPoolIndexer::new(RattleIndexer::new(), 4, 32);
        for worker_id in 0..16 {
            indexer
                .apply_event(crate::testing::make_store_event(worker_id, &[1, 2, 3]))
                .await;
        }
        let mut workers = indexer.get_workers().await;
        workers.sort_unstable();
        assert_eq!(workers, (0..16).collect::<Vec<_>>());
    }

    async fn check_branch_sharded_case(case: u64) {
        use crate::concurrent_radix_tree_compressed::ConcurrentRadixTreeCompressed;
        use crate::testing::{router_event, stored_blocks_with_sequence_hashes};
        use crate::{BranchShardedIndexer, KvIndexerInterface, ThreadPoolIndexer};

        let rattle = BranchShardedIndexer::new(
            (0..3)
                .map(|_| ThreadPoolIndexer::new(RattleIndexer::new(), 2, 32))
                .collect(),
            3,
            32,
        );
        let crtc = BranchShardedIndexer::new(
            (0..3)
                .map(|_| ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 2, 32))
                .collect(),
            3,
            32,
        );
        let plain = ThreadPoolIndexer::new(RattleIndexer::new(), 2, 32);
        // Documents over a small alphabet, so they share prefixes and diverge at many depths.
        let mut seed = 0x2545_F491_4F6C_DD1Du64 ^ case.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut next = move |bound: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % bound
        };
        let docs: Vec<Vec<u64>> = (0..24)
            .map(|_| {
                let len = 2 + next(9) as usize;
                (0..len).map(|_| 1 + next(3)).collect()
            })
            .collect();
        let hashes: Vec<Vec<u64>> = docs
            .iter()
            .map(|doc| compute_seq_hash_for_block(&local(doc)))
            .collect();
        // Each worker holds a set of blocks, stores only past a prefix it holds, and evicts
        // only blocks it holds nothing below, as engines do.
        let mut held: FxHashMap<u64, FxHashSet<u64>> = FxHashMap::default();
        for step in 0..1500u64 {
            let worker_id = next(6);
            let d = next(docs.len() as u64) as usize;
            let set = held.entry(worker_id).or_default();
            let have = hashes[d].iter().take_while(|h| set.contains(h)).count();
            let data = if next(3) == 0 {
                if have == 0 {
                    continue;
                }
                let hash = hashes[d][have - 1];
                let leaf = hashes.iter().all(|doc| {
                    doc.windows(2)
                        .all(|pair| pair[0] != hash || !set.contains(&pair[1]))
                });
                if !leaf {
                    continue;
                }
                set.remove(&hash);
                KvCacheEventData::Removed(KvCacheRemoveData {
                    block_hashes: vec![ExternalSequenceBlockHash(hash)],
                })
            } else {
                let doc = &docs[d];
                let start = if have == doc.len() { 0 } else { have };
                let end = start + 1 + next((doc.len() - start) as u64) as usize;
                set.extend(&hashes[d][start..end]);
                KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: (start > 0)
                        .then(|| ExternalSequenceBlockHash(hashes[d][start - 1])),
                    start_position: None,
                    blocks: stored_blocks_with_sequence_hashes(
                        &local(&doc[start..end]),
                        &hashes[d][start..end],
                    ),
                })
            };
            let event = router_event(worker_id, step, 0, data);
            rattle.apply_event(event.clone()).await;
            plain.apply_event(event.clone()).await;
            crtc.apply_event(event).await;
            if step % 100 == 99 {
                rattle.flush().await;
                crtc.flush().await;
                plain.flush().await;
                for doc in &docs {
                    let want = crtc.find_matches(local(doc)).await.unwrap().scores;
                    let got = rattle.find_matches(local(doc)).await.unwrap().scores;
                    let flat = plain.find_matches(local(doc)).await.unwrap().scores;
                    assert_eq!(
                        flat, want,
                        "unsharded, case {case}, step {step}, query {doc:?}"
                    );
                    assert_eq!(got, want, "case {case}, step {step}, query {doc:?}");
                }
            }
        }
    }
}
