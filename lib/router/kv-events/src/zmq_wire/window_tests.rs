// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The join of sliding-window groups into checkpoints. Blocks are two tokens,
//! so a window of `W` tokens needs `ceil(W / 2)` blocks.

use rustc_hash::{FxHashMap, FxHashSet};

use super::filter::KvCacheSpecKind;
use super::*;
use crate::event::KvCacheEventData;
use crate::residency::{KvCacheGroupKind, KvCacheGroupTag, StorageTier};

const BLOCK: usize = 2;
const WINDOW_GROUP: u32 = 1;
const RECURRENT_GROUP: u32 = 0;

fn hash_values(hashes: &[u64]) -> Vec<BlockHashValue> {
    hashes
        .iter()
        .map(|&hash| BlockHashValue::Unsigned(hash))
        .collect()
}

fn group_store(
    group_idx: u32,
    kind: KvCacheSpecKind,
    window: Option<u32>,
    parent: Option<u64>,
    hashes: &[u64],
) -> RawKvEvent {
    RawKvEvent::BlockStored {
        block_hashes: hash_values(hashes),
        parent_block_hash: parent.map(BlockHashValue::Unsigned),
        token_ids: vec![7; hashes.len() * BLOCK],
        block_size: BLOCK,
        medium: None,
        lora_name: None,
        cache_namespace: None,
        request_cache_salt: None,
        block_mm_infos: None,
        lookahead_tokens: None,
        group_idx: Some(group_idx),
        kv_cache_spec_kind: Some(kind),
        kv_cache_spec_sliding_window: window,
        locality: None,
        ownership: None,
        session_id: None,
        extra_key_folds: None,
    }
}

fn group_removal(group_idx: u32, kind: KvCacheSpecKind, hashes: &[u64]) -> RawKvEvent {
    RawKvEvent::BlockRemoved {
        block_hashes: hash_values(hashes),
        medium: None,
        group_idx: Some(group_idx),
        kv_cache_spec_kind: Some(kind),
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
    }
}

/// A window group's store of consecutive blocks, the first after `parent`
/// (or first of its sequence), with one block of tokens per hash.
fn window_store(window: u32, parent: Option<u64>, hashes: &[u64]) -> RawKvEvent {
    group_store(
        WINDOW_GROUP,
        KvCacheSpecKind::SlidingWindow,
        Some(window),
        parent,
        hashes,
    )
}

fn window_removal(hashes: &[u64]) -> RawKvEvent {
    group_removal(WINDOW_GROUP, KvCacheSpecKind::SlidingWindow, hashes)
}

fn recurrent_store(hashes: &[u64]) -> RawKvEvent {
    group_store(RECURRENT_GROUP, KvCacheSpecKind::Mamba, None, None, hashes)
}

fn recurrent_removal(hashes: &[u64]) -> RawKvEvent {
    group_removal(RECURRENT_GROUP, KvCacheSpecKind::Mamba, hashes)
}

/// The store as vLLM sends it after leaving out `blocks` blocks before the
/// window: their tokens are still in the event.
fn skipping(mut event: RawKvEvent, blocks: usize) -> RawKvEvent {
    if let RawKvEvent::BlockStored { token_ids, .. } = &mut event {
        token_ids.extend(std::iter::repeat_n(7, blocks * BLOCK));
    }
    event
}

fn in_medium(mut event: RawKvEvent, value: &str) -> RawKvEvent {
    match &mut event {
        RawKvEvent::BlockStored { medium, .. } | RawKvEvent::BlockRemoved { medium, .. } => {
            *medium = Some(value.to_string());
        }
        _ => unreachable!(),
    }
    event
}

/// Whether the event became a checkpoint store, its hashes in order, and its
/// tier; or why it was filtered.
fn checkpoint_change(
    normalizer: &mut ZmqEventNormalizer,
    raw: RawKvEvent,
    worker: WorkerWithDpRank,
) -> Result<(bool, Vec<u64>, StorageTier), ZmqEventFilterReason> {
    let raw = normalizer.preprocess_with_reason(raw, worker)?;
    let event = normalizer
        .normalize_preprocessed(raw, 1, worker)
        .expect("converts");
    assert_eq!(
        event.placement.kv_cache_group,
        Some(KvCacheGroupTag {
            kind: KvCacheGroupKind::RecurrentCheckpoint,
        })
    );
    let tier = event.placement.tier;
    Ok(match event.event.data {
        KvCacheEventData::Stored(data) => (
            true,
            data.blocks.iter().map(|block| block.block_hash.0).collect(),
            tier,
        ),
        KvCacheEventData::Removed(data) => (
            false,
            data.block_hashes.iter().map(|hash| hash.0).collect(),
            tier,
        ),
        KvCacheEventData::Cleared => panic!("a group event is never a clear"),
    })
}

fn window_worker() -> (ZmqEventNormalizer, WorkerWithDpRank) {
    (
        ZmqEventNormalizer::new(BLOCK as u32).with_recurrent_groups(Some(vec![WINDOW_GROUP])),
        WorkerWithDpRank::new(3, 0),
    )
}

/// A declared group's sized store that does not name its kind could be a
/// window group's, so it is not taken as recurrent until a store names the
/// group's kind.
#[test]
fn sized_store_of_an_unlearned_declared_group_needs_its_kind() {
    let (mut normalizer, worker) = window_worker();
    let kindless = |hashes: &[u64]| {
        let mut store = window_store(4, None, hashes);
        if let RawKvEvent::BlockStored {
            kv_cache_spec_kind, ..
        } = &mut store
        {
            *kv_cache_spec_kind = None;
        }
        store
    };
    assert_eq!(
        checkpoint_change(&mut normalizer, kindless(&[1, 2, 3, 4]), worker),
        Err(ZmqEventFilterReason::UnlearnedGroupIdx)
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, window_store(4, None, &[1, 2]), worker),
        Ok((true, vec![1, 2], StorageTier::Device))
    );
    // Once the kind is learned, a store that leaves it out is the group's.
    assert_eq!(
        checkpoint_change(&mut normalizer, kindless(&[3]), worker),
        Ok((true, vec![3], StorageTier::Device))
    );
}

/// Without the window size no block can be shown to be a resume point.
#[test]
fn window_store_without_a_window_size_is_filtered() {
    let (mut normalizer, worker) = window_worker();
    for window in [None, Some(0)] {
        let store = group_store(
            WINDOW_GROUP,
            KvCacheSpecKind::SlidingWindow,
            window,
            None,
            &[1],
        );
        assert_eq!(
            checkpoint_change(&mut normalizer, store, worker),
            Err(ZmqEventFilterReason::SlidingWindowUnknown)
        );
    }
    assert_eq!(
        ZmqEventFilterReason::SlidingWindowUnknown.as_label(),
        "sliding_window_unknown"
    );
}

/// Every block of a sequence cached from its start is a resume point, even
/// before a whole window of blocks is cached.
#[test]
fn blocks_cached_from_the_start_of_the_sequence_are_checkpoints() {
    let (mut normalizer, worker) = window_worker();
    assert_eq!(
        checkpoint_change(
            &mut normalizer,
            window_store(6, None, &[1, 2, 3, 4, 5]),
            worker
        ),
        Ok((true, vec![1, 2, 3, 4, 5], StorageTier::Device))
    );
}

/// A removed block ends its own checkpoint and that of each later block whose
/// window it was in. Stored again, it restores them.
#[test]
fn removed_block_ends_checkpoints_up_to_one_window_after_it() {
    let (mut normalizer, worker) = window_worker();
    checkpoint_change(
        &mut normalizer,
        window_store(6, None, &[1, 2, 3, 4, 5]),
        worker,
    )
    .unwrap();

    // Three blocks per window: 5 still holds 3, 4 and 5.
    assert_eq!(
        checkpoint_change(&mut normalizer, window_removal(&[2]), worker),
        Ok((false, vec![2, 3, 4], StorageTier::Device))
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, window_store(6, Some(1), &[2]), worker),
        Ok((true, vec![2, 3, 4], StorageTier::Device))
    );
}

/// vLLM leaves out the blocks before the window and still names the parent of
/// the first block of the range. The first block it does name then has no
/// known parent, so only a block with a whole window after it counts.
#[test]
fn store_that_left_out_blocks_does_not_name_the_parent_of_its_first() {
    let (mut normalizer, worker) = window_worker();
    assert_eq!(
        checkpoint_change(
            &mut normalizer,
            skipping(window_store(6, None, &[7, 8, 9, 10]), 2),
            worker
        ),
        Ok((true, vec![9, 10], StorageTier::Device))
    );
    assert_eq!(normalizer.hash_chain.parent(worker, 7), None);
    assert_eq!(
        normalizer.hash_chain.parent(worker, 8),
        Some(window::Parent::Block(7))
    );
}

/// A store hashed with a lookahead lists those tokens after its blocks. They
/// are not blocks it left out, however many there are.
#[test]
fn store_with_lookahead_tokens_names_the_parent_of_its_first() {
    for lookahead in [1, 3] {
        let (mut normalizer, worker) = window_worker();
        let mut store = window_store(6, None, &[1, 2]);
        let RawKvEvent::BlockStored {
            token_ids,
            lookahead_tokens,
            ..
        } = &mut store
        else {
            unreachable!()
        };
        token_ids.extend(vec![7; lookahead as usize]);
        *lookahead_tokens = Some(lookahead);
        // Fewer blocks than a window: checkpoints only if the root is known.
        assert_eq!(
            checkpoint_change(&mut normalizer, store, worker),
            Ok((true, vec![1, 2], StorageTier::Device))
        );
    }
}

/// A block stored before its parent is a checkpoint once the parent arrives.
#[test]
fn block_becomes_a_checkpoint_when_its_parent_arrives() {
    let (mut normalizer, worker) = window_worker();
    assert_eq!(
        checkpoint_change(&mut normalizer, window_store(4, Some(11), &[12]), worker),
        Err(ZmqEventFilterReason::CheckpointUnchanged)
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, window_store(4, None, &[11]), worker),
        Ok((true, vec![11, 12], StorageTier::Device))
    );
}

/// Branches share their parent's blocks: removing a shared block ends the
/// checkpoints of both branches within one window of it.
#[test]
fn shared_block_removal_reaches_every_branch() {
    let (mut normalizer, worker) = window_worker();
    checkpoint_change(&mut normalizer, window_store(4, None, &[1, 2, 3]), worker).unwrap();
    assert_eq!(
        checkpoint_change(&mut normalizer, window_store(4, Some(2), &[13, 14]), worker),
        Ok((true, vec![13, 14], StorageTier::Device))
    );
    let (is_store, mut hashes, _) =
        checkpoint_change(&mut normalizer, window_removal(&[2]), worker).unwrap();
    hashes.sort_unstable();
    assert!(!is_store);
    assert_eq!(hashes, vec![2, 3, 13]);
}

/// An engine with recurrent state and windowed attention resumes only where
/// the state is cached and the window too.
#[test]
fn recurrent_and_window_groups_both_gate_a_checkpoint() {
    let worker = WorkerWithDpRank::new(3, 0);
    let mut normalizer = ZmqEventNormalizer::new(BLOCK as u32)
        .with_recurrent_groups(Some(vec![RECURRENT_GROUP, WINDOW_GROUP]));
    assert_eq!(
        checkpoint_change(&mut normalizer, window_store(4, None, &[1, 2, 3]), worker),
        Err(ZmqEventFilterReason::CheckpointUnchanged)
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_store(&[3]), worker),
        Ok((true, vec![3], StorageTier::Device))
    );
    // 3 now holds the window block 3 only.
    assert_eq!(
        checkpoint_change(&mut normalizer, window_removal(&[2]), worker),
        Ok((false, vec![3], StorageTier::Device))
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_removal(&[3]), worker),
        Err(ZmqEventFilterReason::CheckpointUnchanged)
    );
}

/// Window checkpoints are joined in the device tier only: a parent learned
/// from a device store could make a lower tier's block a checkpoint, and an
/// event publishes its own tier's checkpoints. A window worker's lower-tier
/// group events, recurrent ones included, are filtered with their own reason.
#[test]
fn window_worker_lower_tier_group_events_are_filtered() {
    let worker = WorkerWithDpRank::new(3, 0);
    let mut normalizer = ZmqEventNormalizer::new(BLOCK as u32)
        .with_recurrent_groups(Some(vec![RECURRENT_GROUP, WINDOW_GROUP]));
    // Before the window group is seen, the worker is joined per hash.
    assert_eq!(
        checkpoint_change(
            &mut normalizer,
            in_medium(recurrent_store(&[1]), "CPU"),
            worker
        ),
        Err(ZmqEventFilterReason::CheckpointUnchanged)
    );
    checkpoint_change(&mut normalizer, window_store(4, None, &[1, 2]), worker).unwrap_err();
    for event in [
        in_medium(window_store(4, None, &[1, 2]), "CPU"),
        in_medium(window_removal(&[1]), "DISK"),
        in_medium(recurrent_store(&[2]), "CPU"),
    ] {
        assert_eq!(
            checkpoint_change(&mut normalizer, event, worker),
            Err(ZmqEventFilterReason::SlidingWindowLowerTier)
        );
    }
    assert_eq!(
        ZmqEventFilterReason::SlidingWindowLowerTier.as_label(),
        "sliding_window_lower_tier"
    );
    // The device tier is unaffected.
    assert_eq!(
        checkpoint_change(&mut normalizer, recurrent_store(&[2]), worker),
        Ok((true, vec![2], StorageTier::Device))
    );
}

/// vLLM can cache a hash in several blocks and removes each: the window
/// stays until its last copy goes.
#[test]
fn window_stays_until_its_last_copy_is_removed() {
    let (mut normalizer, worker) = window_worker();
    checkpoint_change(&mut normalizer, window_store(4, None, &[1, 2]), worker).unwrap();
    assert_eq!(
        checkpoint_change(&mut normalizer, window_store(4, None, &[1]), worker),
        Err(ZmqEventFilterReason::CheckpointUnchanged)
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, window_removal(&[1]), worker),
        Err(ZmqEventFilterReason::CheckpointUnchanged)
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, window_removal(&[1]), worker),
        Ok((false, vec![1, 2], StorageTier::Device))
    );
}

/// A clear drops what the join knows of the worker, and only that worker.
#[test]
fn clear_forgets_the_worker() {
    let (mut normalizer, worker) = window_worker();
    let other = WorkerWithDpRank::new(4, 0);
    checkpoint_change(&mut normalizer, window_store(4, None, &[1, 2]), worker).unwrap();
    checkpoint_change(&mut normalizer, window_store(4, None, &[1, 2]), other).unwrap();
    normalizer
        .preprocess_with_reason(RawKvEvent::AllBlocksCleared { ownership: None }, worker)
        .unwrap();
    assert_eq!(normalizer.hash_chain.len(), 2);
    assert_eq!(normalizer.window_checkpoints.len(), 2);
    assert_eq!(
        checkpoint_change(&mut normalizer, window_removal(&[2]), worker),
        Err(ZmqEventFilterReason::CheckpointUnchanged)
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, window_removal(&[2]), other),
        Ok((false, vec![2], StorageTier::Device))
    );
}

/// The join's state goes with the blocks: once every block is removed,
/// nothing is left.
#[test]
fn removing_every_block_leaves_no_state() {
    let (mut normalizer, worker) = window_worker();
    checkpoint_change(&mut normalizer, window_store(4, None, &[1, 2, 3]), worker).unwrap();
    checkpoint_change(&mut normalizer, window_store(4, Some(2), &[13]), worker).unwrap();
    checkpoint_change(&mut normalizer, window_removal(&[2, 13, 1, 3]), worker).unwrap();
    assert!(normalizer.recurrent_presence.is_empty());
    assert_eq!(normalizer.hash_chain.len(), 0);
    assert!(normalizer.window_checkpoints.is_empty());
}

/// Small deterministic generator; the crate has no `rand`.
struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }
}

/// Random stores and removals of a window group (and a recurrent group) over
/// a random forest of sequences, in the device and a lower tier. After every
/// event:
/// - the published checkpoints are exactly what a recomputation from the
///   join's state gives, so no change was missed or published twice;
/// - every published checkpoint is one by the true parents, so a worker is
///   never credited a block its engine cannot resume from;
/// - every parent the join learned is the true one.
#[test]
fn window_join_matches_a_recomputation_and_never_over_credits() {
    const BLOCKS: usize = 40;
    const MEDIA: [Option<&str>; 2] = [None, Some("CPU")];
    for seed in 1..=40u64 {
        let mut rng = XorShift(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let parents: Vec<Option<usize>> = (0..BLOCKS)
            .map(|block| (block > 0 && !rng.chance(15)).then(|| rng.below(block)))
            .collect();
        let hash = |block: usize| 1000 + block as u64;
        let window = [2u32, 4, 6, 8][rng.below(4)];
        let blocks = window.div_ceil(BLOCK as u32);
        let with_recurrent = rng.chance(50);
        let groups = if with_recurrent {
            vec![RECURRENT_GROUP, WINDOW_GROUP]
        } else {
            vec![WINDOW_GROUP]
        };
        let worker = WorkerWithDpRank::new(3, 0);
        let mut normalizer =
            ZmqEventNormalizer::new(BLOCK as u32).with_recurrent_groups(Some(groups.clone()));
        let mut published: FxHashSet<(u64, StorageTier)> = FxHashSet::default();

        for step in 0..400 {
            let medium = MEDIA[rng.below(2)];
            let roll = rng.below(100);
            let event = if roll < 45 {
                // A run of a sequence, as an engine stores it.
                let last = rng.below(BLOCKS);
                let mut run = vec![last];
                while run.len() < 5
                    && let Some(parent) = parents[*run.last().unwrap()]
                    && rng.chance(70)
                {
                    run.push(parent);
                }
                run.reverse();
                let hashes: Vec<u64> = run.iter().map(|&block| hash(block)).collect();
                if rng.chance(20) {
                    // As vLLM sends it: blocks before the run were left out,
                    // and the parent named is that of the first left out.
                    let mut first = run[0];
                    let mut skipped = 0;
                    while skipped < 1 + rng.below(3)
                        && let Some(parent) = parents[first]
                    {
                        first = parent;
                        skipped += 1;
                    }
                    let store = window_store(window, parents[first].map(hash), &hashes);
                    skipping(store, skipped)
                } else {
                    window_store(window, parents[run[0]].map(hash), &hashes)
                }
            } else if roll < 80 {
                let hashes: Vec<u64> = (0..1 + rng.below(3))
                    .map(|_| hash(rng.below(BLOCKS)))
                    .collect();
                window_removal(&hashes)
            } else if with_recurrent && roll < 90 {
                recurrent_store(&[hash(rng.below(BLOCKS))])
            } else if with_recurrent {
                recurrent_removal(&[hash(rng.below(BLOCKS))])
            } else {
                window_removal(&[hash(rng.below(BLOCKS))])
            };
            let event = match medium {
                Some(medium) => in_medium(event, medium),
                None => event,
            };
            match checkpoint_change(&mut normalizer, event, worker) {
                Ok((is_store, hashes, tier)) => {
                    for hash in hashes {
                        if is_store {
                            assert!(published.insert((hash, tier)), "seed {seed} step {step}");
                        } else {
                            assert!(published.remove(&(hash, tier)), "seed {seed} step {step}");
                        }
                    }
                }
                Err(ZmqEventFilterReason::CheckpointUnchanged) => {}
                // Lower tiers are not joined once the window group is known.
                Err(ZmqEventFilterReason::SlidingWindowLowerTier) if medium.is_some() => {}
                Err(reason) => panic!("seed {seed} step {step}: {reason:?}"),
            }

            let complete = u32::MAX >> (u32::BITS as usize - groups.len());
            let window_bit = 1u32 << groups.iter().position(|&g| g == WINDOW_GROUP).unwrap();
            let presence = &normalizer.recurrent_presence;
            let chain = &normalizer.hash_chain;
            let mut recomputed: FxHashSet<(u64, StorageTier)> = FxHashSet::default();
            for tier in [StorageTier::Device] {
                let slot = tier_slot(tier);
                let present = |block: u64| {
                    presence
                        .get(&(worker, block))
                        .is_some_and(|tiers| tiers[slot] & window_bit != 0)
                };
                for (&(_, block), tiers) in presence {
                    let mut memo = FxHashMap::default();
                    let reach = window::window_reach(
                        blocks,
                        block,
                        present,
                        |block| chain.parent(worker, block),
                        &mut memo,
                    );
                    if tiers[slot] == complete && reach >= blocks {
                        recomputed.insert((block, tier));
                        // True parents: the window is cached, or the
                        // sequence starts within it.
                        let mut current = (block - 1000) as usize;
                        for _ in 0..blocks {
                            assert!(present(hash(current)), "seed {seed} step {step}");
                            match parents[current] {
                                Some(parent) => current = parent,
                                None => break,
                            }
                        }
                    }
                }
            }
            assert_eq!(recomputed, published, "seed {seed} step {step}");
            for (block, true_parent) in parents.iter().enumerate() {
                let truth = true_parent.map_or(window::Parent::Root, |parent| {
                    window::Parent::Block(hash(parent))
                });
                if let Some(learned) = chain.parent(worker, hash(block)) {
                    assert_eq!(learned, truth, "seed {seed} step {step}");
                }
            }
        }
    }
}

/// The reach of a window over a chain, against a direct count.
#[test]
fn window_reach_counts_cached_blocks_up_to_the_window() {
    // 1 <- 2 <- 3 <- 4 <- 5, with 3 missing; 1 starts the sequence.
    let parent = |block: u64| match block {
        1 => Some(window::Parent::Root),
        2..=5 => Some(window::Parent::Block(block - 1)),
        _ => None,
    };
    let present = |block: u64| block != 3;
    for (block, k, expected) in [
        (1, 4, 4),
        (2, 4, 4),
        (3, 4, 0),
        (4, 4, 1),
        (5, 4, 2),
        (5, 2, 2),
        (5, 1, 1),
        // An unknown parent ends the chain.
        (9, 4, 1),
    ] {
        let mut memo = FxHashMap::default();
        assert_eq!(
            window::window_reach(k, block, present, parent, &mut memo),
            expected,
            "block {block} k {k}"
        );
    }
    // A shared memo gives the same answers in any order.
    let mut memo = FxHashMap::default();
    for block in [5, 1, 4, 2] {
        let mut fresh = FxHashMap::default();
        assert_eq!(
            window::window_reach(4, block, present, parent, &mut memo),
            window::window_reach(4, block, present, parent, &mut fresh),
        );
    }
}

/// A restored listener keeps the window state, so it ends the same
/// checkpoints as the listener it replaces.
#[test]
fn window_state_survives_a_snapshot() {
    let (mut normalizer, worker) = window_worker();
    checkpoint_change(
        &mut normalizer,
        window_store(6, None, &[1, 2, 3, 4, 5]),
        worker,
    )
    .unwrap();
    let snapshot = normalizer.snapshot().unwrap();
    let mut restored =
        ZmqEventNormalizer::restore_snapshot(&snapshot, BLOCK as u32, false, false).unwrap();
    for normalizer in [&mut normalizer, &mut restored] {
        assert_eq!(
            checkpoint_change(normalizer, window_removal(&[2]), worker),
            Ok((false, vec![2, 3, 4], StorageTier::Device))
        );
    }
}

/// With window groups of different widths, the wider group's window reaches
/// past blocks the narrower group does not hold, and so does a change to it.
#[test]
fn a_wider_window_change_reaches_past_blocks_of_a_narrower_group() {
    const NARROW: u32 = 0;
    const WIDE: u32 = 1;
    let worker = WorkerWithDpRank::new(3, 0);
    let mut normalizer =
        ZmqEventNormalizer::new(BLOCK as u32).with_recurrent_groups(Some(vec![NARROW, WIDE]));
    // One block for the narrow group's window, three for the wide group's.
    let narrow = |parent, hashes: &[u64]| {
        group_store(
            NARROW,
            KvCacheSpecKind::SlidingWindow,
            Some(2),
            parent,
            hashes,
        )
    };
    let wide = |parent, hashes: &[u64]| {
        group_store(
            WIDE,
            KvCacheSpecKind::SlidingWindow,
            Some(6),
            parent,
            hashes,
        )
    };
    let wide_removal = |hashes: &[u64]| group_removal(WIDE, KvCacheSpecKind::SlidingWindow, hashes);

    // The narrow group holds only block 3 of the chain 1 -> 2 -> 3.
    assert_eq!(
        checkpoint_change(&mut normalizer, narrow(Some(2), &[3]), worker),
        Err(ZmqEventFilterReason::CheckpointUnchanged)
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, wide(None, &[1, 2, 3]), worker),
        Ok((true, vec![3], StorageTier::Device))
    );
    // Block 2 lacks the narrow group, yet block 3's wide window needs block 1.
    assert_eq!(
        checkpoint_change(&mut normalizer, wide_removal(&[1]), worker),
        Ok((false, vec![3], StorageTier::Device))
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, wide(None, &[1]), worker),
        Ok((true, vec![3], StorageTier::Device))
    );
}

/// A store that names a window group's kind but not its window keeps the
/// window learned from an earlier store.
#[test]
fn typed_store_without_a_window_keeps_the_learned_window() {
    let (mut normalizer, worker) = window_worker();
    assert_eq!(
        checkpoint_change(&mut normalizer, window_store(4, None, &[1]), worker),
        Ok((true, vec![1], StorageTier::Device))
    );
    assert_eq!(
        checkpoint_change(&mut normalizer, window_store(4, Some(1), &[2]), worker),
        Ok((true, vec![2], StorageTier::Device))
    );
    let mut no_window = window_store(4, Some(2), &[3]);
    if let RawKvEvent::BlockStored {
        kv_cache_spec_sliding_window,
        ..
    } = &mut no_window
    {
        *kv_cache_spec_sliding_window = None;
    }
    assert_eq!(
        checkpoint_change(&mut normalizer, no_window, worker),
        Ok((true, vec![3], StorageTier::Device))
    );
}

/// The widest window a wire value can name does not overflow the count of a
/// chain that starts within it.
#[test]
fn widest_window_reaches_the_start_without_overflow() {
    let parent = |hash: u64| {
        Some(match hash {
            1 => window::Parent::Root,
            _ => window::Parent::Block(hash - 1),
        })
    };
    let mut memo = FxHashMap::default();
    assert_eq!(
        window::window_reach(u32::MAX, 3, |_| true, parent, &mut memo),
        u32::MAX
    );
}
