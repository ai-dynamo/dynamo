// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The C ABI of the Rattle KV indexer, for `dynamo_kv_indexer::rattle`.
//!
//! A handle is a `Box<Index>` that C owns. Results that vary in size go through caller-owned
//! slices: each call returns how many items there are, and fills as many as fit.

use kv_indexer::{Block, Dump, EventError, Matcher, Rank, Tree};
use lower_tier::{Edges, Head, Owned};
use queue_admission::{Limits as QueueLimits, Usage};
use session_binding::{Entry, Target, Version};
use slot_limits::{Limits, Load, Prefill};
use worker_cost::{Request, Weights, Worker};
use std::alloc::Heap;

#[global_allocator]
static HEAP: Heap = Heap;

pub struct Index {
    tree: Tree,
    dump: Dump,
    /// A store's blocks, reused across calls.
    blocks: Vec<Block>,
}

const OK: u32 = 0;
/// A store that changed nothing: every block was already held where it names.
const DUPLICATE: u32 = 4;

fn status(result: Result<(), EventError>) -> u32 {
    match result {
        Ok(()) => OK,
        Err(EventError::ParentBlockNotFound) => 1,
        Err(EventError::BlockNotFound) => 2,
        Err(EventError::InvalidBlockSequence) => 3,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_new() -> *mut Index {
    Box::into_raw(Box::new(Index {
        tree: Tree::new(),
        dump: Dump::new(),
        blocks: Vec::new(),
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rattle_kv_free(index: *mut Index) {
    drop(unsafe { Box::from_raw(index) });
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_store(
    index: &mut Index,
    worker_id: u64,
    dp_rank: u32,
    has_parent: bool,
    parent: u64,
    externals: &[u64],
    locals: &[u64],
) -> u32 {
    if externals.len() != locals.len() {
        return 3;
    }
    let mut blocks = std::mem::take(&mut index.blocks);
    blocks.clear();
    for position in 0..externals.len() {
        blocks.push(Block { external: externals[position], local: locals[position] });
    }
    let parent = if has_parent { Some(parent) } else { None };
    let result = match index.tree.store(Rank { worker_id, dp_rank }, parent, &blocks) {
        Ok(changed) => {
            if changed || blocks.is_empty() {
                OK
            } else {
                DUPLICATE
            }
        }
        Err(error) => status(Err(error)),
    };
    index.blocks = blocks;
    result
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_remove(index: &mut Index, worker_id: u64, dp_rank: u32, externals: &[u64]) -> u32 {
    status(index.tree.remove(Rank { worker_id, dp_rank }, externals))
}

/// Whether the last store got past its checks; fills `out` with the node and position of
/// the block it extended.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_start(index: &Index, out: &mut [u32]) -> bool {
    if let Some(slot) = out.get_mut(0) {
        *slot = index.tree.start_node();
    }
    if let Some(slot) = out.get_mut(1) {
        *slot = index.tree.start_pos();
    }
    index.tree.started()
}

/// The node and position pairs of the blocks the last remove released, as a count of
/// `u32`s; fills as many as fit in `out`.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_trail(index: &Index, out: &mut [u32]) -> usize {
    let trail = index.tree.trail();
    let mut at: usize = 0;
    while at < trail.len() && at < out.len() {
        if let (Some(slot), Some(value)) = (out.get_mut(at), trail.get(at)) {
            *slot = *value;
        }
        at += 1;
    }
    trail.len()
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_replay_store(
    index: &mut Index,
    worker_id: u64,
    dp_rank: u32,
    started: bool,
    node: u32,
    pos: u32,
    externals: &[u64],
    locals: &[u64],
) -> u32 {
    if externals.len() != locals.len() {
        return 3;
    }
    let mut blocks = std::mem::take(&mut index.blocks);
    blocks.clear();
    for position in 0..externals.len() {
        blocks.push(Block { external: externals[position], local: locals[position] });
    }
    let result = match index.tree.replay_store(Rank { worker_id, dp_rank }, started, node, pos, &blocks) {
        Ok(_) => OK,
        Err(error) => status(Err(error)),
    };
    index.blocks = blocks;
    result
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_replay_remove(index: &mut Index, worker_id: u64, dp_rank: u32, trail: &[u32]) {
    index.tree.replay_remove(Rank { worker_id, dp_rank }, trail);
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_clear(index: &mut Index, worker_id: u64, dp_rank: u32) {
    index.tree.clear(Rank { worker_id, dp_rank });
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_remove_worker(index: &mut Index, worker_id: u64) {
    index.tree.remove_worker(worker_id);
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_remove_worker_dp_rank(index: &mut Index, worker_id: u64, dp_rank: u32) {
    index.tree.remove_worker_dp_rank(worker_id, dp_rank);
}

/// Installs the structural anchor `id` for the rank; see `Tree::anchor`.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_anchor(
    index: &mut Index,
    worker_id: u64,
    dp_rank: u32,
    id: u64,
    local: u64,
    mapped: bool,
) {
    index.tree.anchor(Rank { worker_id, dp_rank }, id, local, mapped);
}

/// Adds the scores for `sequence`, whose first block is the anchor `id`, to `matcher`'s.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_matcher_find_anchored(
    index: &Index,
    matcher: &mut Matcher,
    id: u64,
    sequence: &[u64],
    early_exit: bool,
) {
    index.tree.find_anchored_into(id, sequence, early_exit, matcher);
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_clear_all_blocks(index: &mut Index, worker_id: u64) {
    index.tree.clear_all_blocks(worker_id);
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_find_matches(
    index: &Index,
    sequence: &[u64],
    early_exit: bool,
    worker_ids: &mut [u64],
    dp_ranks: &mut [u32],
    depths: &mut [u32],
    lasts: &mut [u64],
) -> usize {
    let scores = index.tree.find_matches(sequence, early_exit);
    for (position, score) in scores.iter().enumerate() {
        if position < worker_ids.len()
            && position < dp_ranks.len()
            && position < depths.len()
            && position < lasts.len()
        {
            worker_ids[position] = score.rank.worker_id;
            dp_ranks[position] = score.rank.dp_rank;
            depths[position] = score.depth as u32;
            lasts[position] = score.last;
        }
    }
    scores.len()
}

/// A query's scratch, which the caller owns and frees with `rattle_kv_matcher_free`.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_matcher_new() -> *mut Matcher {
    Box::into_raw(Box::new(Matcher::new()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rattle_kv_matcher_free(matcher: *mut Matcher) {
    drop(unsafe { Box::from_raw(matcher) });
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_matcher_clear(matcher: &mut Matcher) {
    matcher.clear();
}

/// Adds the index's scores for `sequence` to `matcher`'s.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_matcher_find(
    index: &Index,
    matcher: &mut Matcher,
    sequence: &[u64],
    early_exit: bool,
) {
    index.tree.find_matches_into(sequence, early_exit, matcher);
}

/// The tree of `index`, for [`rattle_kv_matcher_find_many`]. It stays where it is until
/// the index is freed.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_tree(index: &Index) -> &Tree {
    &index.tree
}

/// Adds every tree's scores for `sequence` to `matcher`'s, walking the trees together.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_matcher_find_many(
    trees: &[&Tree],
    matcher: &mut Matcher,
    sequence: &[u64],
    early_exit: bool,
) {
    Tree::find_matches_many(trees, sequence, early_exit, matcher);
}

/// Fills the scores gathered since the last clear, and returns how many there are.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_matcher_read(
    matcher: &Matcher,
    worker_ids: &mut [u64],
    dp_ranks: &mut [u32],
    depths: &mut [u32],
    lasts: &mut [u64],
) -> usize {
    let scores = matcher.scores();
    for (position, score) in scores.iter().enumerate() {
        if position < worker_ids.len()
            && position < dp_ranks.len()
            && position < depths.len()
            && position < lasts.len()
        {
            worker_ids[position] = score.rank.worker_id;
            dp_ranks[position] = score.rank.dp_rank;
            depths[position] = score.depth as u32;
            lasts[position] = score.last;
        }
    }
    scores.len()
}

/// Fills the external hashes of the matched path, and returns how long it is.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_match_path(index: &Index, sequence: &[u64], externals: &mut [u64]) -> usize {
    let path = index.tree.match_path(sequence);
    for (position, external) in path.iter().enumerate() {
        if position < externals.len() {
            externals[position] = *external;
        }
    }
    path.len()
}

/// How many blocks a rank holds, or `u64::MAX` for a rank the index doesn't know.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_rank_len(index: &Index, worker_id: u64, dp_rank: u32) -> u64 {
    match index.tree.rank_len(Rank { worker_id, dp_rank }) {
        Some(len) => len as u64,
        None => u64::MAX,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_rank_count(index: &Index) -> usize {
    index.tree.rank_count()
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_current_size(index: &Index) -> usize {
    index.tree.current_size()
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_contains(index: &Index, worker_id: u64, dp_rank: u32, external: u64) -> bool {
    index.tree.contains(Rank { worker_id, dp_rank }, external)
}

/// Fills each registered rank and its block count, and returns how many ranks there are.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_rank_blocks(
    index: &Index,
    worker_ids: &mut [u64],
    dp_ranks: &mut [u32],
    counts: &mut [u64],
) -> usize {
    let all = index.tree.rank_blocks();
    for (position, (rank, count)) in all.iter().enumerate() {
        if position < worker_ids.len() && position < dp_ranks.len() && position < counts.len() {
            worker_ids[position] = rank.worker_id;
            dp_ranks[position] = rank.dp_rank;
            counts[position] = *count as u64;
        }
    }
    all.len()
}

/// Takes a dump that `rattle_kv_dump_read` then reads. Returns how many events it has.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_dump_take(index: &mut Index) -> usize {
    index.dump = index.tree.dump();
    index.dump.events.len()
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_dump_block_count(index: &Index) -> usize {
    index.dump.blocks.len()
}

/// Copies the taken dump out, then releases it. Event `i` has blocks `starts[i]..ends[i]`.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_kv_dump_read(
    index: &mut Index,
    worker_ids: &mut [u64],
    dp_ranks: &mut [u32],
    has_parents: &mut [u8],
    parents: &mut [u64],
    starts: &mut [u64],
    ends: &mut [u64],
    externals: &mut [u64],
    locals: &mut [u64],
) {
    for (position, event) in index.dump.events.iter().enumerate() {
        if position < worker_ids.len()
            && position < dp_ranks.len()
            && position < has_parents.len()
            && position < parents.len()
            && position < starts.len()
            && position < ends.len()
        {
            worker_ids[position] = event.rank.worker_id;
            dp_ranks[position] = event.rank.dp_rank;
            match event.parent {
                Some(parent) => {
                    has_parents[position] = 1;
                    parents[position] = parent;
                }
                None => {
                    has_parents[position] = 0;
                    parents[position] = 0;
                }
            }
            starts[position] = event.start as u64;
            ends[position] = event.end as u64;
        }
    }
    for (position, block) in index.dump.blocks.iter().enumerate() {
        if position < externals.len() && position < locals.len() {
            externals[position] = block.external;
            locals[position] = block.local;
        }
    }
    index.dump = Dump::new();
}

/// The default worker-selection policy's cost for one candidate. It may be NaN, with any bits.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_worker_cost(weights: &Weights, request: &Request, worker: &Worker) -> f64 {
    f64::from_bits(worker_cost::cost(weights, request, worker).to_bits())
}

/// One lower tier's weighted hits added to a worker's effective overlap. It may be NaN, with
/// any bits.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_add_hits(effective: f64, hits: u64, weight: f64) -> f64 {
    cache_hits::add_hits(effective, hits, weight)
}

/// The tokens a worker's effective overlap covers.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_cached_tokens(effective: f64, block_size: u32) -> u64 {
    cache_hits::cached_tokens(effective, block_size)
}

/// Whether a rank's load is under every limit that is set.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_has_room(limits: &Limits, load: &Load) -> bool {
    slot_limits::has_room(limits, load)
}

/// `rattle_has_room` for each of `loads`, written to the same place in `room`. False, with
/// nothing written, if the two lengths differ.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_has_room_each(limits: &Limits, loads: &[Load], room: &mut [bool]) -> bool {
    if loads.len() != room.len() {
        return false;
    }
    let mut i = 0;
    while i < loads.len() {
        room[i] = slot_limits::has_room(limits, &loads[i]);
        i += 1;
    }
    true
}

/// A rank's prefill tokens still to compute.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_active_prefill_tokens(prefill: &Prefill) -> u64 {
    slot_limits::active_prefill_tokens(prefill)
}

/// The first queue limit a class's usage has reached, or 0; `limit` gets its scaled value.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_queue_rejection(limits: &QueueLimits, usage: &Usage, workers: u64, limit: &mut u64) -> u8 {
    queue_admission::rejection(limits, usage, workers, limit)
}

/// An enqueue's two decisions in one call: the first queue limit reached, or 0 with the
/// request's policy score written to `score`.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_queue_enqueue(
    limits: &QueueLimits,
    usage: &Usage,
    workers: u64,
    limit: &mut u64,
    policy: u8,
    cost: u64,
    arrival_offset_secs: f64,
    priority_jump: f64,
    score: &mut f64,
) -> u8 {
    let kind = queue_admission::rejection(limits, usage, workers, limit);
    if kind == queue_admission::ADMITTED {
        *score = queue_admission::score(policy, cost, arrival_offset_secs, priority_jump);
    }
    kind
}

/// A queued request's policy score. It may be NaN, with any bits.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_queue_score(policy: u8, cost: u64, arrival_offset_secs: f64, priority_jump: f64) -> f64 {
    queue_admission::score(policy, cost, arrival_offset_secs, priority_jump)
}

/// One ordinary DRR visit to a class; whether it dispatches its head.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_drr_visit(deficit: &mut u64, quantum: u64, cost: u64) -> bool {
    queue_admission::visit(deficit, quantum, cost)
}

/// The whole DRR rounds a class needs to afford its head. `quantum` must not be 0.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_drr_rounds(cost: u64, deficit: u64, quantum: u64) -> u64 {
    if quantum == 0 {
        return u64::MAX;
    }
    queue_admission::rounds(cost, deficit, quantum)
}

/// A class's credit after `rounds` whole DRR rounds.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_drr_grant(deficit: u64, quantum: u64, rounds: u64) -> u64 {
    queue_admission::grant(deficit, quantum, rounds)
}

/// A class's credit once a dispatched head is settled.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_drr_settle(deficit: u64, cost: u64, admitted: bool, empty: bool) -> u64 {
    queue_admission::settle(deficit, cost, admitted, empty)
}

/// What a replica's binding update does to the local session entry.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_replica_outcome(entry: &Entry, target: &Target, version: &Version) -> u8 {
    session_binding::replica_outcome(entry, target, version)
}

/// Soft mode: where a bound session points once dispatched.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_rebound_target(bound: &Target, dispatched: &Target, out: &mut Target) {
    *out = session_binding::rebound(bound, dispatched)
}

/// Hard mode: whether a bound session was dispatched where it is bound.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_dispatch_check(bound: &Target, dispatched: &Target) -> u8 {
    session_binding::dispatch_check(bound, dispatched)
}

/// One row of `costs` drawn by the default picker's softmax. `weighed` says whether the draw
/// wrote softmax weights into `weights`.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_softmax_index(
    costs: &[f64],
    temperature: f64,
    draw: f64,
    weights: &mut [f64],
    weighed: &mut bool,
) -> usize {
    let picked = worker_pick::sample_index(costs, temperature, draw, weights);
    *weighed = picked.weighed;
    picked.row
}

/// XXH3-64 of `data` with `seed`: the KV block hash.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_xxh3_64(data: &[u8], seed: u64) -> u64 {
    block_hash::xxh3_64(data, seed)
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_lt_edges_new(shards: usize) -> *mut Edges {
    Box::into_raw(Box::new(Edges::new(shards)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rattle_lt_edges_free(edges: *mut Edges) {
    drop(unsafe { Box::from_raw(edges) });
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_lt_owned_new() -> *mut Owned {
    Box::into_raw(Box::new(Owned::new()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rattle_lt_owned_free(owned: *mut Owned) {
    drop(unsafe { Box::from_raw(owned) });
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_lt_store(
    edges: &Edges,
    owned: &mut Owned,
    owner: u32,
    parent: u64,
    externals: &[u64],
    locals: &[u64],
) -> usize {
    lower_tier::store(edges, owned, owner, parent, externals, locals)
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_lt_remove(edges: &Edges, owned: &mut Owned, owner: u32, externals: &[u64]) {
    lower_tier::remove(edges, owned, owner, externals);
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_lt_clear(edges: &Edges, owned: &mut Owned, owner: u32) {
    lower_tier::clear(edges, owned, owner);
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_lt_owned_len(owned: &Owned) -> usize {
    owned.len()
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_lt_owned_read(
    owned: &Owned,
    externals: &mut [u64],
    parents: &mut [u64],
    locals: &mut [u64],
) -> usize {
    owned.read(externals, parents, locals)
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_lt_head(edges: &Edges, parent: u64, local: u64, head: &mut Head) -> bool {
    edges.head(parent, local, head)
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_lt_has(edges: &Edges, parent: u64, local: u64, ids: &[u32], found: &mut [bool]) -> bool {
    edges.has(parent, local, ids, found)
}

#[unsafe(no_mangle)]
pub extern "C" fn rattle_lt_owners(edges: &Edges, parent: u64, local: u64, exact_only: bool, out: &mut [u32]) -> usize {
    edges.owners(parent, local, exact_only, out)
}

/// The row a routing mode picks, or `usize::MAX` for none.
fn picked(row: Option<usize>) -> usize {
    match row {
        Some(row) => row,
        None => usize::MAX,
    }
}

/// Round-robin's row from its cursor, or random's from a uniform draw: `value mod rows`.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_mode_row(value: u64, rows: usize) -> usize {
    picked(router_modes::row_of(value, rows))
}

/// Least-loaded's row, with ties drawn by `draw`.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_least_loaded(loads: &[u64], draw: u64) -> usize {
    picked(router_modes::least_loaded(loads, draw))
}

/// Device-aware weighted's row. `classes` holds 1 for a CPU row and 0 for any other.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_device_aware_weighted(
    loads: &[u64],
    classes: &[u8],
    non_cpu_to_cpu_ratio: u64,
    cpu_draw: u64,
    accelerator_draw: u64,
) -> usize {
    picked(router_modes::device_aware_weighted(loads, classes, non_cpu_to_cpu_ratio, cpu_draw, accelerator_draw))
}

/// Prompt tokens the decode worker's cache doesn't cover.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_net_new_tokens(prompt: u64, cached: u64) -> u64 {
    conditional_disagg::net_new_tokens(prompt, cached)
}

/// Whether `used` is past `threshold` of `capacity`.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_load_exceeds(used: u64, threshold: f64, capacity: u64) -> bool {
    conditional_disagg::exceeds(used, threshold, capacity)
}

/// `IslBoundingPolicy`'s bypass decision.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_isl_allows_bypass(prompt: u64, cached: u64, eff_threshold: u64, ratio_threshold: f64) -> bool {
    conditional_disagg::isl_allows_bypass(prompt, cached, eff_threshold, ratio_threshold)
}

/// The conditional-disagg decode gate.
#[unsafe(no_mangle)]
pub extern "C" fn rattle_gate_allows_bypass(policy_bypass: bool, gate_configured: bool, decode_busy: u8) -> bool {
    conditional_disagg::gate_allows_bypass(policy_bypass, gate_configured, decode_busy)
}
