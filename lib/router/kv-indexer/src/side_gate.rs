// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Event-gated predictions: route on predicted residency, let KV events correct it.
//!
//! With `router_predicted_ttl_secs`, every routing decision is recorded in a predict-on-route side
//! index, and a lookup takes, per worker, the larger of the event-driven (primary) match and the
//! predicted one. Predictions see a routed prefix at once, but they never learn of an eviction, so a
//! long TTL pins a session to a worker that has lost its prefix, and a short TTL forgets a session
//! whose prefix the worker still holds but whose events show less than the policy's threshold.
//!
//! With `router_predicted_gate` the event view (device match plus lower-tier continuation) checks
//! each predicted match that is longer than the worker's event match. [`PredictedGateMode`] picks
//! the rule:
//!
//! - `contested`: the prediction stands unless the event view shows another worker holding
//!   strictly more of this prefix than the predicted worker. Predictions decide where the events
//!   are silent, as when a long-idle session's prefix no longer shows anywhere; the events overrule
//!   a prediction when they place more of the prefix elsewhere.
//! - `strict`: the prediction stands only while the event view shows the predicted worker holding
//!   strictly more of this prefix than any other worker, i.e. the part of the prefix particular to
//!   the routed requests is still resident there, on GPU or in host memory.
//!
//! In both modes a prediction the rule would drop is still kept while either of these holds:
//!
//! - unhealthy: none of the worker's KV events has arrived for [`DEFAULT_HEALTH`], as when its
//!   events are not delivered; its predictions then stand alone, as in approximate mode. An idle
//!   worker publishes nothing either, and keeps its predictions too, which is right: a worker that
//!   allocates no blocks evicts none. A router with a remote primary receives no KV events, so
//!   there every worker counts as healthy.
//! - recent: the worker was routed, less than [`DEFAULT_LAG`] ago, a prompt that shares the
//!   predicted prefix up to its last multiple of [`STRIDE`] blocks (all of a prefix shorter than
//!   [`STRIDE`] blocks), so the worker's events for it may not have arrived yet. A request that
//!   shares only the head of a prompt routed a moment earlier, as in a burst of a session's
//!   requests, is recent too. Up to `STRIDE - 1` blocks of a recent prediction may come from an
//!   older route.
//!
//! Otherwise the events refute the prediction and the lookup keeps the event view for that worker.
//! A prediction that stands raises the worker's device match; the worker's lower-tier hits that
//! the raised match covers are dropped, gated or not, as the raised match already counts them.
//!
//! The gate checks the tiered lookups that route requests: a local primary's without hybrid
//! (recurrent-checkpoint) workers, and a remote primary's. A local lookup with a hybrid worker
//! merges predictions unchecked, and the gate logs a warning the first time. The device-only
//! lookups (`Indexer::find_matches`, `Indexer::find_match_details`), which routing does not use,
//! merge them unchecked too.

use std::cell::Cell;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use arc_swap::{ArcSwap, Guard};
use parking_lot::Mutex;
use rustc_hash::{FxBuildHasher, FxHashMap};

use crate::LowerTierMatchDetails;
use crate::config::PredictedGateMode;
use crate::lower_tier_query_order;
use crate::prelude::{LocalBlockHash, OverlapScores, StorageTier, WorkerId, WorkerWithDpRank};

/// How long a prediction stands after its prefix was routed, whatever the events show. A worker
/// publishes a prompt's blocks once it has prefilled them, so its events trail the routing
/// decision by the request's queueing and prefill time; two minutes covers a long prompt behind a
/// full prefill queue, and is the default TTL of the approximate (eventless) router for the same
/// reason.
pub(crate) const DEFAULT_LAG: Duration = Duration::from_secs(120);
/// How long a worker's KV events may stay silent before its predictions stand alone. A busy worker
/// publishes events every few seconds, so a silence this long means its events are not delivered,
/// or that it is idle and evicts nothing. Longer than [`DEFAULT_LAG`], so a worker the router has
/// just started routing to is covered by recency first; five minutes bounds how long a worker whose
/// events stop is judged by a stale event view.
pub(crate) const DEFAULT_HEALTH: Duration = Duration::from_secs(300);
/// Routes are noted, and recency is checked, at prefixes of a multiple of this many blocks (and at
/// every prefix shorter than it), so a prompt shares its recency with requests that share its head.
pub(crate) const STRIDE: usize = 16;
/// A worker's event arrival time is renewed at most this often, so events read the shared time
/// far more often than they write it; it moves the health check by at most this much.
const ARRIVAL_TICK_NANOS: u64 = 1_000_000_000;
/// Gated lookups between two verdict reports in the debug log.
const REPORT_EVERY: u64 = 1 << 16;
/// Lookups a thread counts between two checks of whether a report is due.
const REPORT_CHECK_EVERY: u64 = 1 << 8;
/// The recent-route table has `1 << ROUTE_SHARD_BITS` shards, by noted prefix: a route locks the
/// shard of each prefix it notes, and a lookup the shard of each depth it checks for recency, once
/// for all the workers it checks at that depth.
const ROUTE_SHARD_BITS: u32 = 6;
/// Shards of the counters. Each thread counts in one shard, so lookups on different threads
/// rarely write the same cache line.
const COUNTER_SHARDS: usize = 64;
const VERDICTS: usize = 5;

/// Why a lookup kept or dropped a worker's predicted match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    /// The events show the worker holding more of the prefix than any other worker.
    Corroborated,
    /// No other worker shows more of the prefix (contested mode only).
    Uncontested,
    Recent,
    Unhealthy,
    Refuted,
}

/// Whether the process that looks up applies the workers' KV events itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EventSource {
    /// A local primary: the gate sees each worker's events arrive.
    Local,
    /// A remote primary: the events go to another process, and every worker counts as healthy.
    Remote,
}

/// The request's block hashes that a recency check reads: the last block of each prefix shorter
/// than [`STRIDE`] blocks and of each prefix a multiple of [`STRIDE`] blocks long.
pub(crate) enum RequestBlocks<'a> {
    /// The whole request.
    All(&'a [LocalBlockHash]),
    /// Only those blocks, for a request whose hashes moved into the side index's query.
    Sampled(Vec<LocalBlockHash>),
}

impl RequestBlocks<'_> {
    pub(crate) fn sample(sequence: &[LocalBlockHash]) -> RequestBlocks<'static> {
        let head = sequence.len().min(STRIDE - 1);
        let mut sampled = Vec::with_capacity(head + sequence.len() / STRIDE);
        sampled.extend_from_slice(&sequence[..head]);
        sampled.extend(sequence.iter().skip(STRIDE - 1).step_by(STRIDE).copied());
        RequestBlocks::Sampled(sampled)
    }

    /// The last block of the request's first `depth` blocks, for a depth [`recency_depth`] gives.
    fn ending_at(&self, depth: usize) -> Option<LocalBlockHash> {
        let index = depth.checked_sub(1)?;
        match self {
            Self::All(sequence) => sequence.get(index).copied(),
            Self::Sampled(sampled) if depth < STRIDE => sampled.get(index).copied(),
            Self::Sampled(sampled) if depth.is_multiple_of(STRIDE) => {
                sampled.get(STRIDE - 2 + depth / STRIDE).copied()
            }
            Self::Sampled(_) => None,
        }
    }
}

/// The prefix length at which a prediction of `predicted` blocks is checked for recency.
fn recency_depth(predicted: usize) -> usize {
    if predicted < STRIDE {
        predicted
    } else {
        predicted - predicted % STRIDE
    }
}

/// The prefix lengths at which a route of `blocks` blocks is noted.
fn noted_depths(blocks: usize) -> impl Iterator<Item = usize> {
    (1..=blocks.min(STRIDE - 1)).chain((STRIDE..=blocks).step_by(STRIDE))
}

/// A noted prefix: the last block of the prefix and its length. A prompt with the same block at
/// the same depth counts as sharing the prefix. The side index has matched the request's blocks
/// up to that depth to a prompt routed to the worker, so a false match needs another prompt,
/// routed to the same worker within the lag, with that block's content at that position.
fn route_key(last: LocalBlockHash, depth: usize) -> u64 {
    let mut hasher = FxBuildHasher.build_hasher();
    last.0.hash(&mut hasher);
    depth.hash(&mut hasher);
    hasher.finish()
}

/// The shard of the recent-route table that holds the prefix `key` names. The key's high bits pick
/// it, after a multiply that spreads every bit of the key into them.
fn route_shard_index(key: u64) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (u64::BITS - ROUTE_SHARD_BITS)) as usize
}

/// The workers routed one noted prefix, each with the time of its latest route, in nanoseconds
/// since the gate's epoch. Most prefixes are routed to one worker; a shared head, such as a system
/// prompt, to many.
enum Holders {
    One(WorkerWithDpRank, u64),
    Many(FxHashMap<WorkerWithDpRank, u64>),
}

impl Holders {
    fn note(&mut self, worker: WorkerWithDpRank, now: u64) {
        match self {
            Self::One(held, at) if *held == worker => *at = now,
            Self::One(held, at) => {
                let many = FxHashMap::from_iter([(*held, *at), (worker, now)]);
                *self = Self::Many(many);
            }
            Self::Many(many) => {
                many.insert(worker, now);
            }
        }
    }

    fn at(&self, worker: &WorkerWithDpRank) -> Option<u64> {
        match self {
            Self::One(held, at) => (held == worker).then_some(*at),
            Self::Many(many) => many.get(worker).copied(),
        }
    }

    /// Drop the workers `leaving` selects. False once no worker is left.
    fn retain(&mut self, leaving: &impl Fn(&WorkerWithDpRank) -> bool) -> bool {
        match self {
            Self::One(held, _) => !leaving(held),
            Self::Many(many) => {
                many.retain(|worker, _| !leaving(worker));
                !many.is_empty()
            }
        }
    }
}

/// The prefixes one shard of the recent-route table holds, noted within the last one or two lag
/// windows, each with the workers routed it.
#[derive(Default)]
struct ShardRoutes {
    current: FxHashMap<u64, Holders>,
    /// The generation before `current`. A rotation drops it whole, so the table never walks its
    /// entries to prune them, and every shard turns over as routes and lookups touch it.
    previous: FxHashMap<u64, Holders>,
    rotated_at: u64,
}

impl ShardRoutes {
    /// Start a new generation once the current one is a lag old. An entry lives for at least a
    /// lag and at most two.
    fn rotate(&mut self, now: u64, lag: u64) {
        let age = now.saturating_sub(self.rotated_at);
        if age < lag {
            return;
        }
        self.previous = if age < lag.saturating_mul(2) {
            std::mem::take(&mut self.current)
        } else {
            // Both generations are older than a lag.
            self.current = FxHashMap::default();
            FxHashMap::default()
        };
        self.rotated_at = now;
    }

    /// Whether `worker` was routed the prefix `key` names less than `lag` before `now`.
    fn routed_within(&self, key: u64, worker: &WorkerWithDpRank, now: u64, lag: u64) -> bool {
        self.current
            .get(&key)
            .and_then(|holders| holders.at(worker))
            .or_else(|| {
                self.previous
                    .get(&key)
                    .and_then(|holders| holders.at(worker))
            })
            .is_some_and(|at| now.saturating_sub(at) < lag)
    }
}

/// One shard of the recent-route table, on cache lines of its own.
#[derive(Default)]
#[repr(align(128))]
struct RouteShard(Mutex<ShardRoutes>);

/// Per worker, when its KV events last arrived, in nanoseconds since the gate's epoch.
type ArrivalTable = FxHashMap<WorkerWithDpRank, Arc<AtomicU64>>;

/// A lookup's lower-tier hits, per tier in the order the lower-tier walk visits them.
type TierHits<'a> = [Option<&'a FxHashMap<WorkerWithDpRank, usize>>; 3];

/// One thread's share of the counters, on a cache line of its own.
#[derive(Default)]
#[repr(align(128))]
struct CounterShard {
    lookups: AtomicU64,
    verdicts: [AtomicU64; VERDICTS],
}

/// The counter shard of the calling thread, the same for every gate.
fn counter_shard_index() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static SHARD: Cell<Option<usize>> = const { Cell::new(None) };
    }
    SHARD.with(|shard| {
        shard.get().unwrap_or_else(|| {
            let index = NEXT.fetch_add(1, Ordering::Relaxed) % COUNTER_SHARDS;
            shard.set(Some(index));
            index
        })
    })
}

/// The event check on one predict-on-route side index; see the module docs.
pub(crate) struct SideGate {
    mode: PredictedGateMode,
    lag: Duration,
    health: Duration,
    epoch: Instant,
    /// Read by events and by lookups without a lock. A worker's first event replaces the table,
    /// one writer at a time (`arrivals_writer`), and drops the workers silent for longer than
    /// the health window; renewing a time does not replace it.
    arrivals: ArcSwap<ArrivalTable>,
    arrivals_writer: Mutex<()>,
    routes: Box<[RouteShard]>,
    warned_hybrid: AtomicBool,
    counters: Box<[CounterShard]>,
    /// Lookups counted at the last report.
    reported: AtomicU64,
}

impl SideGate {
    pub(crate) fn new(mode: PredictedGateMode) -> Self {
        Self::with_timing(mode, DEFAULT_LAG, DEFAULT_HEALTH)
    }

    pub(crate) fn with_timing(mode: PredictedGateMode, lag: Duration, health: Duration) -> Self {
        Self {
            mode,
            lag,
            health,
            epoch: Instant::now(),
            arrivals: ArcSwap::from_pointee(ArrivalTable::default()),
            arrivals_writer: Mutex::new(()),
            routes: (0..1 << ROUTE_SHARD_BITS)
                .map(|_| RouteShard::default())
                .collect(),
            warned_hybrid: AtomicBool::new(false),
            counters: (0..COUNTER_SHARDS)
                .map(|_| CounterShard::default())
                .collect(),
            reported: AtomicU64::new(0),
        }
    }

    fn nanos(&self, at: Instant) -> u64 {
        u64::try_from(at.saturating_duration_since(self.epoch).as_nanos()).unwrap_or(u64::MAX)
    }

    fn lag_nanos(&self) -> u64 {
        u64::try_from(self.lag.as_nanos()).unwrap_or(u64::MAX)
    }

    fn health_nanos(&self) -> u64 {
        u64::try_from(self.health.as_nanos()).unwrap_or(u64::MAX)
    }

    fn route_shard(&self, key: u64) -> &Mutex<ShardRoutes> {
        &self.routes[route_shard_index(key)].0
    }

    /// Note that a KV event of `worker` arrived.
    pub(crate) fn note_events(&self, worker: WorkerWithDpRank) {
        self.note_events_at(worker, Instant::now());
    }

    pub(crate) fn note_events_at(&self, worker: WorkerWithDpRank, at: Instant) {
        let now = self.nanos(at);
        if let Some(arrived) = self.arrivals.load().get(&worker) {
            if now.saturating_sub(arrived.load(Ordering::Relaxed)) >= ARRIVAL_TICK_NANOS {
                arrived.fetch_max(now, Ordering::Relaxed);
            }
            return;
        }
        let _writer = self.arrivals_writer.lock();
        let current = self.arrivals.load_full();
        if let Some(arrived) = current.get(&worker) {
            // Added since this event read the table.
            arrived.fetch_max(now, Ordering::Relaxed);
            return;
        }
        let health = self.health_nanos();
        let mut next: ArrivalTable = current
            .iter()
            .filter(|(_, arrived)| now.saturating_sub(arrived.load(Ordering::Relaxed)) < health)
            .map(|(worker, arrived)| (*worker, Arc::clone(arrived)))
            .collect();
        next.insert(worker, Arc::new(AtomicU64::new(now)));
        self.arrivals.store(Arc::new(next));
    }

    /// Note that `worker` was routed the prompt `local_hashes`.
    pub(crate) fn note_route(&self, worker: WorkerWithDpRank, local_hashes: &[LocalBlockHash]) {
        self.note_route_at(worker, local_hashes, Instant::now());
    }

    pub(crate) fn note_route_at(
        &self,
        worker: WorkerWithDpRank,
        local_hashes: &[LocalBlockHash],
        at: Instant,
    ) {
        if local_hashes.is_empty() {
            return;
        }
        let (now, lag) = (self.nanos(at), self.lag_nanos());
        for depth in noted_depths(local_hashes.len()) {
            let key = route_key(local_hashes[depth - 1], depth);
            let mut shard = self.route_shard(key).lock();
            shard.rotate(now, lag);
            match shard.current.entry(key) {
                Entry::Occupied(mut holders) => holders.get_mut().note(worker, now),
                Entry::Vacant(slot) => {
                    slot.insert(Holders::One(worker, now));
                }
            }
        }
    }

    /// Drop what the gate keeps for the workers `leaving` selects.
    fn forget(&self, leaving: impl Fn(&WorkerWithDpRank) -> bool) {
        {
            let _writer = self.arrivals_writer.lock();
            let current = self.arrivals.load();
            if current.keys().any(&leaving) {
                let next: ArrivalTable = current
                    .iter()
                    .filter(|(worker, _)| !leaving(worker))
                    .map(|(worker, arrived)| (*worker, Arc::clone(arrived)))
                    .collect();
                self.arrivals.store(Arc::new(next));
            }
        }
        for shard in self.routes.iter() {
            let mut shard = shard.0.lock();
            shard.current.retain(|_, holders| holders.retain(&leaving));
            shard.previous.retain(|_, holders| holders.retain(&leaving));
        }
    }

    /// Drop what the gate keeps for every rank of `worker_id`, once the indexes have removed it.
    /// A late event or route can add the worker back: its arrival is dropped with the next table
    /// copy once it is a health window old, and its routes expire after a lag and leave the
    /// table with their generation.
    pub(crate) fn forget_worker(&self, worker_id: WorkerId) {
        self.forget(|worker| worker.worker_id == worker_id);
    }

    /// [`Self::forget_worker`] for one rank.
    pub(crate) fn forget_rank(&self, rank: WorkerWithDpRank) {
        self.forget(|worker| *worker == rank);
    }

    /// Log once that a lookup with hybrid workers merged its predictions unchecked.
    pub(crate) fn warn_unchecked_hybrid_lookup(&self) {
        if !self.warned_hybrid.load(Ordering::Relaxed)
            && !self.warned_hybrid.swap(true, Ordering::Relaxed)
        {
            tracing::warn!(
                mode = %self.mode,
                "router_predicted_gate does not check lookups whose fleet has hybrid \
                 (recurrent-checkpoint) workers; their predicted matches merge unchecked"
            );
        }
    }

    /// Lookups and verdicts counted so far, over all threads.
    fn totals(&self) -> (u64, [u64; VERDICTS]) {
        let mut verdicts = [0; VERDICTS];
        let mut lookups = 0;
        for shard in self.counters.iter() {
            lookups += shard.lookups.load(Ordering::Relaxed);
            for (total, count) in verdicts.iter_mut().zip(&shard.verdicts) {
                *total += count.load(Ordering::Relaxed);
            }
        }
        (lookups, verdicts)
    }

    /// Count one lookup and its verdicts, and log the totals every [`REPORT_EVERY`] lookups.
    fn count(&self, tally: [u64; VERDICTS]) {
        let shard = &self.counters[counter_shard_index()];
        for (count, n) in shard.verdicts.iter().zip(tally) {
            if n > 0 {
                count.fetch_add(n, Ordering::Relaxed);
            }
        }
        let local = shard.lookups.fetch_add(1, Ordering::Relaxed) + 1;
        if !local.is_multiple_of(REPORT_CHECK_EVERY) {
            return;
        }
        let (lookups, verdicts) = self.totals();
        let last = self.reported.load(Ordering::Relaxed);
        if lookups < last + REPORT_EVERY
            || self
                .reported
                .compare_exchange(last, lookups, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        let c = |v: Verdict| verdicts[v as usize];
        tracing::debug!(
            mode = %self.mode,
            lookups,
            corroborated = c(Verdict::Corroborated),
            uncontested = c(Verdict::Uncontested),
            recent = c(Verdict::Recent),
            unhealthy = c(Verdict::Unhealthy),
            refuted = c(Verdict::Refuted),
            "predict-on-route gate: verdicts on predicted matches so far"
        );
    }
}

/// A lookup's lower-tier hits, in the order the lower-tier walk visits the tiers.
fn tiers_in_query_order(lower: &HashMap<StorageTier, LowerTierMatchDetails>) -> TierHits<'_> {
    lower_tier_query_order().map(|tier| lower.get(&tier).map(|details| &details.hits))
}

/// Blocks the lower tiers place on `worker`, past its device match.
fn lower_hits(tiers: &TierHits<'_>, worker: &WorkerWithDpRank) -> usize {
    tiers
        .iter()
        .flatten()
        .map(|hits| hits.get(worker).copied().unwrap_or(0))
        .sum()
}

/// The worker with the longest event match over all tiers, its length, and the second longest.
fn event_leaders(
    device: &OverlapScores,
    tiers: &TierHits<'_>,
) -> (Option<WorkerWithDpRank>, usize, usize) {
    let (mut leader, mut most, mut second) = (None, 0, 0);
    let mut visit = |worker: &WorkerWithDpRank, blocks: usize| {
        if blocks > most {
            second = most;
            (leader, most) = (Some(*worker), blocks);
        } else if blocks > second {
            second = blocks;
        }
    };
    for (worker, blocks) in &device.scores {
        visit(worker, *blocks as usize + lower_hits(tiers, worker));
    }
    for (tier, hits) in tiers.iter().enumerate() {
        for worker in hits.iter().flat_map(|hits| hits.keys()) {
            // Each worker once: its device match or an earlier tier already gave its total.
            if device.scores.contains_key(worker)
                || tiers[..tier]
                    .iter()
                    .flatten()
                    .any(|earlier| earlier.contains_key(worker))
            {
                continue;
            }
            visit(worker, lower_hits(tiers, worker));
        }
    }
    (leader, most, second)
}

/// Raise `worker`'s device match to `predicted`, and drop the lower-tier hits the raised match
/// covers. A lower tier's hits continue the worker's event match: the first tier's start where
/// the device match ends, the next tier's where the first one's end.
fn raise_to_prediction(
    device: &mut OverlapScores,
    lower: &mut HashMap<StorageTier, LowerTierMatchDetails>,
    worker: WorkerWithDpRank,
    predicted: u32,
) {
    let mut start = device.scores.insert(worker, predicted).unwrap_or(0) as usize;
    if lower.is_empty() {
        return;
    }
    for tier in lower_tier_query_order() {
        let Some(details) = lower.get_mut(&tier) else {
            continue;
        };
        let Entry::Occupied(mut hits) = details.hits.entry(worker) else {
            continue;
        };
        let end = start + *hits.get();
        let beyond = end.saturating_sub(start.max(predicted as usize));
        start = end;
        if beyond == 0 {
            hits.remove();
        } else {
            *hits.get_mut() = beyond;
        }
    }
}

/// How one lookup's gate reads the request: see [`merge_predictions`].
pub(crate) struct GateInput<'a> {
    pub(crate) gate: &'a SideGate,
    pub(crate) blocks: RequestBlocks<'a>,
    pub(crate) events: EventSource,
    pub(crate) now: Instant,
}

/// Merge the side index's predicted matches into a tiered match: per worker, the longer of the
/// event match and the prediction. A worker `keeps_confirmed` names takes nothing from the side
/// index. A prediction that raises a worker's device match drops the worker's lower-tier hits
/// below the raised match. With `gate`, only the predictions the event view does not refute are
/// merged; the view is read before any prediction changes it.
///
/// The result may hold a device score with no matching `last_matched_hashes` entry, as the
/// untiered merge in `lookup.rs` describes: it is for scoring, not for seeding a lower-tier walk.
pub(crate) fn merge_predictions(
    device: &mut OverlapScores,
    lower: &mut HashMap<StorageTier, LowerTierMatchDetails>,
    side: OverlapScores,
    keeps_confirmed: impl Fn(WorkerWithDpRank) -> bool,
    gate: Option<GateInput<'_>>,
) {
    let raises = |device: &OverlapScores, worker: &WorkerWithDpRank, predicted: u32| {
        predicted > device.scores.get(worker).copied().unwrap_or(0) && !keeps_confirmed(*worker)
    };
    let Some(input) = gate else {
        for (worker, predicted) in side.scores {
            if raises(device, &worker, predicted) {
                raise_to_prediction(device, lower, worker, predicted);
            }
        }
        return;
    };
    // A prediction raises only its own worker's match, so each is checked against the event view
    // as it was before the merge.
    let mut raised: Vec<_> = side
        .scores
        .into_iter()
        .filter(|(worker, predicted)| raises(device, worker, *predicted))
        .map(|(worker, predicted)| (worker, predicted, Verdict::Refuted))
        .collect();
    if raised.is_empty() {
        input.gate.count([0; VERDICTS]);
        return;
    }
    check_predictions(input, device, lower, &mut raised);
    for (worker, predicted, verdict) in raised {
        if verdict != Verdict::Refuted {
            raise_to_prediction(device, lower, worker, predicted);
        }
    }
}

/// Give each of a lookup's predictions that would raise its worker's match, as (worker, predicted
/// blocks, verdict), its verdict, and count them.
fn check_predictions(
    input: GateInput<'_>,
    device: &OverlapScores,
    lower: &HashMap<StorageTier, LowerTierMatchDetails>,
    raised: &mut [(WorkerWithDpRank, u32, Verdict)],
) {
    let gate = input.gate;
    let (now, lag, health) = (gate.nanos(input.now), gate.lag_nanos(), gate.health_nanos());
    let tiers = tiers_in_query_order(lower);
    let (leader, most, second) = event_leaders(device, &tiers);
    let mut arrivals: Option<Guard<Arc<ArrivalTable>>> = None;
    // The predictions that stand only if recent: the depth each is checked at, and its index.
    let mut pending = Vec::new();
    for (index, (worker, predicted, verdict)) in raised.iter_mut().enumerate() {
        let shown =
            device.scores.get(worker).copied().unwrap_or(0) as usize + lower_hits(&tiers, worker);
        let best_other = if leader == Some(*worker) {
            second
        } else {
            most
        };
        *verdict = if shown > 0 && shown > best_other {
            Verdict::Corroborated
        } else if gate.mode == PredictedGateMode::Contested && shown >= best_other {
            Verdict::Uncontested
        } else if input.events == EventSource::Local
            && arrivals
                .get_or_insert_with(|| gate.arrivals.load())
                .get(worker)
                .is_none_or(|arrived| now.saturating_sub(arrived.load(Ordering::Relaxed)) >= health)
        {
            Verdict::Unhealthy
        } else {
            pending.push((recency_depth(*predicted as usize), index));
            Verdict::Refuted
        };
    }
    // The predictions checked at one depth share one probe of the route table.
    pending.sort_unstable();
    for group in pending.chunk_by(|a, b| a.0 == b.0) {
        let depth = group[0].0;
        let Some(last) = input.blocks.ending_at(depth) else {
            continue;
        };
        let key = route_key(last, depth);
        let mut shard = gate.route_shard(key).lock();
        shard.rotate(now, lag);
        for &(_, index) in group {
            let (worker, _, verdict) = &mut raised[index];
            if shard.routed_within(key, worker, now, lag) {
                *verdict = Verdict::Recent;
            }
        }
    }
    let mut tally = [0; VERDICTS];
    for (_, _, verdict) in raised.iter() {
        tally[*verdict as usize] += 1;
    }
    gate.count(tally);
}

#[cfg(test)]
impl SideGate {
    pub(crate) fn has_arrival(&self, worker: WorkerWithDpRank) -> bool {
        self.arrivals.load().contains_key(&worker)
    }

    pub(crate) fn has_routes(&self, worker: WorkerWithDpRank) -> bool {
        self.routes.iter().any(|shard| {
            let shard = shard.0.lock();
            [&shard.current, &shard.previous]
                .into_iter()
                .any(|routes| routes.values().any(|holders| holders.at(&worker).is_some()))
        })
    }

    /// Whether `worker` was routed, within the lag, a prompt whose first `depth` blocks end in
    /// `last`.
    fn routed_recently(
        &self,
        worker: WorkerWithDpRank,
        depth: usize,
        last: LocalBlockHash,
        now: u64,
    ) -> bool {
        let (key, lag) = (route_key(last, depth), self.lag_nanos());
        let mut shard = self.route_shard(key).lock();
        shard.rotate(now, lag);
        shard.routed_within(key, &worker, now, lag)
    }

    pub(crate) fn warned_hybrid(&self) -> bool {
        self.warned_hybrid.load(Ordering::Relaxed)
    }

    /// Predictions kept so far because their worker was routed their prefix within the lag.
    pub(crate) fn recent_verdicts(&self) -> u64 {
        self.totals().1[Verdict::Recent as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(id: u64) -> WorkerWithDpRank {
        WorkerWithDpRank::new(id, 0)
    }

    fn scores(entries: &[(u64, u32)]) -> OverlapScores {
        let mut s = OverlapScores::new();
        for (id, blocks) in entries {
            s.scores.insert(w(*id), *blocks);
        }
        s
    }

    fn seq(n: u64) -> Vec<LocalBlockHash> {
        (1..=n).map(LocalBlockHash).collect()
    }

    type Lower = HashMap<StorageTier, LowerTierMatchDetails>;

    fn tiers(entries: &[(StorageTier, &[(u64, usize)])]) -> Lower {
        entries
            .iter()
            .map(|(tier, hits)| {
                let details = LowerTierMatchDetails {
                    hits: hits.iter().map(|(id, b)| (w(*id), *b)).collect(),
                    ..Default::default()
                };
                (*tier, details)
            })
            .collect()
    }

    fn gate(mode: PredictedGateMode) -> SideGate {
        SideGate::with_timing(mode, Duration::from_secs(120), Duration::from_secs(300))
    }

    fn secs(g: &SideGate, secs: u64) -> Instant {
        g.epoch + Duration::from_secs(secs)
    }

    /// One lookup's merge through `g` at `at`: the merged device scores and lower tiers.
    fn merged(
        g: &SideGate,
        request: &[LocalBlockHash],
        device: &[(u64, u32)],
        mut lower: Lower,
        side: &[(u64, u32)],
        at: Instant,
    ) -> (FxHashMap<WorkerWithDpRank, u32>, Lower) {
        let mut device = scores(device);
        merge_predictions(
            &mut device,
            &mut lower,
            scores(side),
            |_| false,
            Some(GateInput {
                gate: g,
                blocks: RequestBlocks::All(request),
                events: EventSource::Local,
                now: at,
            }),
        );
        (device.scores, lower)
    }

    fn device_of(
        g: &SideGate,
        device: &[(u64, u32)],
        side: &[(u64, u32)],
        at: Instant,
    ) -> FxHashMap<WorkerWithDpRank, u32> {
        merged(g, &seq(120), device, Lower::new(), side, at).0
    }

    #[test]
    fn keeps_prediction_where_events_show_most_of_the_prefix_and_drops_the_hits_it_covers() {
        for mode in [PredictedGateMode::Contested, PredictedGateMode::Strict] {
            let g = gate(mode);
            // Worker 1 still holds 30 blocks (10 on GPU, 20 in host), others a 4-block shared head.
            let (device, lower) = merged(
                &g,
                &seq(120),
                &[(1, 10), (2, 4), (3, 4)],
                tiers(&[(StorageTier::HostPinned, &[(1, 20)])]),
                &[(1, 100)],
                secs(&g, 600),
            );
            assert_eq!(device[&w(1)], 100, "{mode:?}");
            // The host blocks 10..30 lie below the predicted 100: counted once, on the device.
            assert!(!lower[&StorageTier::HostPinned].hits.contains_key(&w(1)));
        }
    }

    #[test]
    fn a_raised_match_keeps_the_lower_tier_hits_beyond_it() {
        // Ungated as gated: 10 on GPU, host 10..30, disk 30..130; predicted 100.
        let mut device = scores(&[(1, 10)]);
        let mut lower = tiers(&[
            (StorageTier::HostPinned, &[(1, 20)]),
            (StorageTier::Disk, &[(1, 100)]),
        ]);
        merge_predictions(
            &mut device,
            &mut lower,
            scores(&[(1, 100)]),
            |_| false,
            None,
        );
        assert_eq!(device.scores[&w(1)], 100);
        assert!(!lower[&StorageTier::HostPinned].hits.contains_key(&w(1)));
        assert_eq!(lower[&StorageTier::Disk].hits[&w(1)], 30);
        // A prediction below the event match changes nothing.
        let mut device = scores(&[(1, 10)]);
        let mut lower = tiers(&[(StorageTier::HostPinned, &[(1, 20)])]);
        merge_predictions(&mut device, &mut lower, scores(&[(1, 8)]), |_| false, None);
        assert_eq!(device.scores[&w(1)], 10);
        assert_eq!(lower[&StorageTier::HostPinned].hits[&w(1)], 20);
    }

    #[test]
    fn strict_refutes_prediction_once_only_the_shared_head_remains() {
        let g = gate(PredictedGateMode::Strict);
        g.note_route_at(w(1), &seq(100), secs(&g, 0));
        g.note_events_at(w(1), secs(&g, 0));
        let device = [(1, 4), (2, 4), (3, 4)];
        // Within the lag window the prediction stands.
        assert_eq!(
            device_of(&g, &device, &[(1, 100)], secs(&g, 30))[&w(1)],
            100
        );
        // Later the events, which keep arriving from worker 1, refute it.
        g.note_events_at(w(1), secs(&g, 190));
        assert_eq!(device_of(&g, &device, &[(1, 100)], secs(&g, 200))[&w(1)], 4);
    }

    #[test]
    fn contested_keeps_prediction_while_no_worker_shows_more_of_the_prefix() {
        let g = gate(PredictedGateMode::Contested);
        g.note_route_at(w(1), &seq(100), secs(&g, 0));
        g.note_events_at(w(1), secs(&g, 890));
        // Long after the route only the shared head shows anywhere: the prediction stands.
        let head = [(1, 4), (2, 4), (3, 4)];
        assert_eq!(device_of(&g, &head, &[(1, 100)], secs(&g, 900))[&w(1)], 100);
        // Nothing of the prefix shows anywhere: it stands as well.
        assert_eq!(device_of(&g, &[], &[(1, 100)], secs(&g, 900))[&w(1)], 100);
    }

    #[test]
    fn contested_refutes_prediction_when_events_place_more_of_the_prefix_elsewhere() {
        let g = gate(PredictedGateMode::Contested);
        g.note_route_at(w(1), &seq(100), secs(&g, 0));
        g.note_events_at(w(1), secs(&g, 0));
        // Worker 2 holds 40 blocks of the prefix (10 on GPU, 30 in host), worker 1 only 4.
        let lookup = |at| {
            merged(
                &g,
                &seq(120),
                &[(1, 4), (2, 10)],
                tiers(&[(StorageTier::HostPinned, &[(2, 30)])]),
                &[(1, 100)],
                at,
            )
            .0
        };
        // Within the lag window the prediction stands.
        assert_eq!(lookup(secs(&g, 30))[&w(1)], 100);
        assert_eq!(lookup(secs(&g, 200))[&w(1)], 4);
    }

    #[test]
    fn predictions_stand_on_a_worker_whose_events_never_arrived() {
        for mode in [PredictedGateMode::Contested, PredictedGateMode::Strict] {
            let g = gate(mode);
            // The events place 40 blocks on worker 2 and nothing of worker 1 has ever arrived,
            // as when worker 1's events are not delivered: its prediction stands.
            let device = device_of(&g, &[(2, 40)], &[(1, 100)], secs(&g, 900));
            assert_eq!(device[&w(1)], 100, "{mode:?}");
        }
    }

    #[test]
    fn predictions_stand_on_a_worker_whose_events_went_quiet() {
        for mode in [PredictedGateMode::Contested, PredictedGateMode::Strict] {
            let g = gate(mode);
            g.note_events_at(w(1), secs(&g, 0));
            g.note_events_at(w(2), secs(&g, 0));
            let device = [(1, 4), (2, 40)];
            // Worker 1's events arrived 100 s ago: it is healthy, and the events refute it.
            assert_eq!(
                device_of(&g, &device, &[(1, 100)], secs(&g, 100))[&w(1)],
                4,
                "{mode:?}"
            );
            // Nothing has arrived from it for longer than the health window: it stands alone.
            assert_eq!(
                device_of(&g, &device, &[(1, 100)], secs(&g, 301))[&w(1)],
                100,
                "{mode:?}"
            );
            // Its events resume: the events check it again.
            g.note_events_at(w(1), secs(&g, 302));
            assert_eq!(
                device_of(&g, &device, &[(1, 100)], secs(&g, 303))[&w(1)],
                4,
                "{mode:?}"
            );
        }
    }

    #[test]
    fn a_remote_primary_s_workers_count_as_healthy() {
        let g = gate(PredictedGateMode::Strict);
        let mut device = scores(&[(2, 40)]);
        merge_predictions(
            &mut device,
            &mut Lower::new(),
            scores(&[(1, 100)]),
            |_| false,
            Some(GateInput {
                gate: &g,
                blocks: RequestBlocks::All(&seq(120)),
                events: EventSource::Remote,
                now: secs(&g, 900),
            }),
        );
        assert!(!device.scores.contains_key(&w(1)));
    }

    #[test]
    fn a_request_sharing_the_head_of_a_recent_route_is_recent() {
        for mode in [PredictedGateMode::Contested, PredictedGateMode::Strict] {
            let g = gate(mode);
            g.note_events_at(w(1), secs(&g, 0));
            g.note_events_at(w(2), secs(&g, 0));
            // Worker 1 was routed a 40-block prompt a second ago and has published nothing of it
            // yet; worker 2 shows an 8-block head.
            let prompt = seq(40);
            g.note_route_at(w(1), &prompt, secs(&g, 10));
            for shared in [35, 32, 20, 10] {
                let request: Vec<_> = prompt[..shared]
                    .iter()
                    .copied()
                    .chain((900..910).map(LocalBlockHash))
                    .collect();
                let lookup = |at| {
                    merged(
                        &g,
                        &request,
                        &[(2, 8)],
                        Lower::new(),
                        &[(1, shared as u32)],
                        at,
                    )
                    .0
                };
                assert_eq!(
                    lookup(secs(&g, 11)).get(&w(1)),
                    Some(&(shared as u32)),
                    "{mode:?} {shared}"
                );
                // Once the lag has passed, the events refute it.
                g.note_events_at(w(1), secs(&g, 200));
                assert_eq!(lookup(secs(&g, 200)).get(&w(1)), None, "{mode:?} {shared}");
            }
        }
    }

    #[test]
    fn recency_is_per_worker_and_routed_prefix() {
        let g = gate(PredictedGateMode::Contested);
        for id in 1..=4 {
            g.note_events_at(w(id), secs(&g, 290));
        }
        // Workers 1 and 2 are predicted the whole 100-block prefix, worker 4 its first 50 blocks.
        // Within the lag: worker 1's route of the 100 blocks, worker 4's of the 50, and worker
        // 2's of the 50, which does not reach the 96 blocks its prediction is checked at.
        g.note_route_at(w(1), &seq(100), secs(&g, 100));
        g.note_route_at(w(2), &seq(100), secs(&g, 100));
        g.note_route_at(w(1), &seq(100), secs(&g, 290));
        g.note_route_at(w(2), &seq(50), secs(&g, 290));
        g.note_route_at(w(4), &seq(50), secs(&g, 290));
        // Worker 3 shows 60 blocks of the prefix, the others a 4-block head.
        let device = device_of(
            &g,
            &[(1, 4), (2, 4), (3, 60), (4, 4)],
            &[(1, 100), (2, 100), (4, 50)],
            secs(&g, 300),
        );
        assert_eq!(device[&w(1)], 100);
        assert_eq!(device[&w(2)], 4);
        assert_eq!(device[&w(4)], 50);
    }

    #[test]
    fn a_worker_in_several_lower_tiers_counts_once() {
        let g = gate(PredictedGateMode::Strict);
        g.note_events_at(w(2), secs(&g, 590));
        g.note_events_at(w(3), secs(&g, 590));
        // Worker 2 holds 15 blocks past an empty device match (10 in host memory, 5 on disk);
        // worker 3 holds 7 on disk, worker 1 a 4-block head on GPU.
        let (device, _) = merged(
            &g,
            &seq(120),
            &[(1, 4)],
            tiers(&[
                (StorageTier::HostPinned, &[(2, 10)]),
                (StorageTier::Disk, &[(2, 5), (3, 7)]),
            ]),
            &[(2, 100), (3, 100)],
            secs(&g, 600),
        );
        // Worker 2 holds the most and keeps its prediction; worker 3 shows fewer than worker 2.
        assert_eq!(device.get(&w(2)), Some(&100));
        assert_eq!(device.get(&w(3)), None);
    }

    #[test]
    fn sampled_request_blocks_read_as_the_whole_request() {
        for len in [0, 1, 5, 14, 15, 16, 17, 31, 32, 47, 48, 100] {
            let request = seq(len);
            let sampled = RequestBlocks::sample(&request);
            for depth in 0..=len as usize + 1 {
                if depth >= STRIDE && !depth.is_multiple_of(STRIDE) {
                    continue;
                }
                assert_eq!(
                    sampled.ending_at(depth),
                    RequestBlocks::All(&request).ending_at(depth),
                    "len {len} depth {depth}"
                );
            }
        }
    }

    #[test]
    fn arrivals_renew_at_most_once_per_tick() {
        let g = gate(PredictedGateMode::Contested);
        let arrived = |g: &SideGate| {
            g.arrivals
                .load()
                .get(&w(1))
                .map(|at| at.load(Ordering::Relaxed))
        };
        g.note_events_at(w(1), secs(&g, 10));
        assert_eq!(arrived(&g), Some(g.nanos(secs(&g, 10))));
        g.note_events_at(w(1), secs(&g, 10) + Duration::from_millis(500));
        assert_eq!(arrived(&g), Some(g.nanos(secs(&g, 10))));
        g.note_events_at(w(1), secs(&g, 12));
        assert_eq!(arrived(&g), Some(g.nanos(secs(&g, 12))));
    }

    #[test]
    fn routes_expire_by_generation_and_leave_the_table_with_it() {
        let g = gate(PredictedGateMode::Contested);
        g.note_route_at(w(1), &seq(32), secs(&g, 0));
        let recent = |at| g.routed_recently(w(1), 32, LocalBlockHash(32), g.nanos(at));
        assert!(recent(secs(&g, 119)));
        // A route a lag later starts a new generation; the old one is kept, but has expired.
        g.note_route_at(w(1), &seq(16), secs(&g, 150));
        assert!(!recent(secs(&g, 150)));
        assert!(g.routed_recently(w(1), 16, LocalBlockHash(16), g.nanos(secs(&g, 200))));
        // Worker 1 is routed nothing more. Another worker's routes of the same prompt turn its
        // shards over: a lag later worker 1's routes are in the older generation, and a lag
        // after that they leave the table.
        g.note_route_at(w(2), &seq(32), secs(&g, 300));
        assert!(g.has_routes(w(1)));
        g.note_route_at(w(2), &seq(32), secs(&g, 420));
        assert!(!g.has_routes(w(1)));
        assert!(g.has_routes(w(2)));
    }

    #[test]
    fn a_forgotten_worker_added_back_late_is_pruned() {
        let g = gate(PredictedGateMode::Strict);
        g.note_events_at(w(1), secs(&g, 0));
        g.note_route_at(w(1), &seq(20), secs(&g, 0));
        g.note_events_at(WorkerWithDpRank::new(1, 1), secs(&g, 0));
        g.forget_worker(1);
        assert!(!g.has_arrival(w(1)) && !g.has_routes(w(1)));
        assert!(!g.has_arrival(WorkerWithDpRank::new(1, 1)));
        // An event and a route of the removed worker arrive late and add it back.
        g.note_events_at(w(1), secs(&g, 1));
        g.note_route_at(w(1), &seq(20), secs(&g, 1));
        assert!(g.has_arrival(w(1)) && g.has_routes(w(1)));
        // A new worker's first event copies the table and drops the arrivals older than the
        // health window; a route more than two lags after the shards last turned over drops
        // both generations.
        g.note_events_at(w(2), secs(&g, 302));
        g.note_route_at(w(2), &seq(20), secs(&g, 302));
        assert!(!g.has_arrival(w(1)) && !g.has_routes(w(1)));
        assert!(g.has_arrival(w(2)) && g.has_routes(w(2)));

        g.forget_rank(w(2));
        assert!(!g.has_arrival(w(2)) && !g.has_routes(w(2)));
    }

    #[test]
    fn counts_lookups_and_verdicts_from_every_thread() {
        let g = gate(PredictedGateMode::Contested);
        g.note_events_at(w(1), secs(&g, 590));
        let (threads, per_thread) = (4, 1000);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    for _ in 0..per_thread {
                        device_of(&g, &[(1, 4), (2, 40)], &[(1, 100), (3, 100)], secs(&g, 600));
                    }
                });
            }
        });
        let (lookups, verdicts) = g.totals();
        let total = (threads * per_thread) as u64;
        assert_eq!(lookups, total);
        // Worker 1 is shown 4 blocks against worker 2's 40; worker 3's events never arrived.
        assert_eq!(verdicts[Verdict::Refuted as usize], total);
        assert_eq!(verdicts[Verdict::Unhealthy as usize], total);
        assert_eq!(verdicts.iter().sum::<u64>(), 2 * total);
    }
}
