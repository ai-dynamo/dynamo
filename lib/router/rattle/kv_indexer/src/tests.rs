// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn rank(worker_id: u64) -> Rank {
    Rank { worker_id, dp_rank: 0 }
}

/// Blocks whose sequence hash is 100 more than their local hash.
fn blocks(locals: &[u64]) -> Vec<Block> {
    locals.iter().map(|local| Block { external: local + 100, local: *local }).collect()
}

fn score(tree: &Tree, query: &[u64], worker_id: u64) -> Option<usize> {
    for found in tree.find_matches(query, false) {
        if found.rank == rank(worker_id) {
            return Some(found.depth);
        }
    }
    None
}

#[test]
fn stores_and_matches_a_prefix() {
    let mut tree = Tree::new();
    assert!(tree.store(rank(1), None, &blocks(&[1, 2, 3])).is_ok());
    assert!(tree.store(rank(2), None, &blocks(&[1, 2])).is_ok());
    assert!(score(&tree, &[1, 2, 3, 4], 1) == Some(3));
    assert!(score(&tree, &[1, 2, 3, 4], 2) == Some(2));
    assert!(score(&tree, &[9], 1).is_none());
    assert!(tree.current_size() == 5);
}

#[test]
fn a_store_extends_its_parent() {
    let mut tree = Tree::new();
    assert!(tree.store(rank(1), None, &blocks(&[1])).is_ok());
    assert!(tree.store(rank(1), Some(101), &blocks(&[2, 3])).is_ok());
    assert!(score(&tree, &[1, 2, 3], 1) == Some(3));
    assert!(tree.store(rank(1), Some(999), &blocks(&[4])) == Err(EventError::ParentBlockNotFound));
    assert!(tree.store(rank(1), Some(101), &blocks(&[1])) == Err(EventError::InvalidBlockSequence));
}

#[test]
fn a_removal_cuts_the_prefix() {
    let mut tree = Tree::new();
    assert!(tree.store(rank(1), None, &blocks(&[1, 2, 3])).is_ok());
    assert!(tree.remove(rank(1), &[102]).is_ok());
    assert!(score(&tree, &[1, 2, 3], 1) == Some(1));
    assert!(tree.remove(rank(1), &[102]) == Err(EventError::BlockNotFound));
    assert!(tree.remove(rank(1), &[103, 101]) == Err(EventError::BlockNotFound));
    assert!(tree.current_size() == 0);
    assert!(score(&tree, &[1], 1).is_none());
}

#[test]
fn clearing_and_removing_workers() {
    let mut tree = Tree::new();
    assert!(tree.store(rank(1), None, &blocks(&[1, 2])).is_ok());
    assert!(tree.store(Rank { worker_id: 1, dp_rank: 1 }, None, &blocks(&[1])).is_ok());
    assert!(tree.store(rank(2), None, &blocks(&[1, 2])).is_ok());
    tree.clear_all_blocks(1);
    assert!(tree.workers() == vec![1, 2]);
    assert!(score(&tree, &[1, 2], 1).is_none());
    assert!(score(&tree, &[1, 2], 2) == Some(2));
    tree.remove_worker(1);
    assert!(tree.workers() == vec![2]);
    tree.clear(rank(2));
    assert!(tree.workers().is_empty());
    assert!(tree.current_size() == 0);
}

#[test]
fn early_exit_stops_at_one_rank() {
    let mut tree = Tree::new();
    assert!(tree.store(rank(1), None, &blocks(&[1, 2, 3])).is_ok());
    let found = tree.find_matches(&[1, 2, 3], true);
    assert!(found.len() == 1 && found[0].depth == 1);
}

#[test]
fn a_dump_rebuilds_the_tree() {
    let mut tree = Tree::new();
    assert!(tree.store(rank(1), None, &blocks(&[1, 2, 3])).is_ok());
    assert!(tree.store(rank(2), None, &blocks(&[1, 2, 4])).is_ok());
    let dump = tree.dump();
    let mut copy = Tree::new();
    for event in dump.events.iter() {
        assert!(copy.store(event.rank, event.parent, &dump.blocks[event.start..event.end]).is_ok());
    }
    assert!(score(&copy, &[1, 2, 3], 1) == Some(3));
    assert!(score(&copy, &[1, 2, 4], 2) == Some(3));
    assert!(copy.current_size() == tree.current_size());
}

#[test]
fn a_repeated_store_changes_nothing() {
    let mut tree = Tree::new();
    assert!(tree.store(rank(1), None, &blocks(&[1, 2])) == Ok(true));
    assert!(tree.store(rank(1), None, &blocks(&[1, 2])) == Ok(false));
    assert!(tree.store(rank(2), None, &blocks(&[1, 2])) == Ok(true));
    assert!(tree.store(rank(1), Some(102), &blocks(&[3])) == Ok(true));
}

#[test]
fn rank_len_counts_held_blocks() {
    let mut tree = Tree::new();
    assert!(tree.rank_len(rank(1)).is_none());
    assert!(tree.store(rank(1), None, &blocks(&[1, 2, 3])).is_ok());
    assert!(tree.rank_len(rank(1)) == Some(3));
    tree.clear(rank(1));
    assert!(tree.rank_len(rank(1)).is_none());
}

#[test]
fn match_path_follows_the_deepest_surviving_rank() {
    let mut tree = Tree::new();
    assert!(tree.store(rank(1), None, &blocks(&[1, 2, 3])).is_ok());
    assert!(tree.store(rank(2), None, &blocks(&[1, 2])).is_ok());
    assert!(tree.match_path(&[1, 2, 3, 4]) == vec![101, 102, 103]);
    assert!(tree.match_path(&[9]).is_empty());
}

#[test]
fn an_anchor_heads_a_subtree_that_root_matches_skip() {
    let mut tree = Tree::new();
    tree.anchor(rank(1), 500, 50, true);
    assert!(tree.store(rank(1), Some(500), &blocks(&[1, 2])).is_ok());
    tree.anchor(rank(2), 500, 50, true);
    assert!(tree.store(rank(2), Some(500), &blocks(&[1])).is_ok());
    // A match from the root never reaches the anchor's subtree.
    assert!(score(&tree, &[50, 1, 2], 1).is_none());
    let mut matcher = Matcher::new();
    tree.find_anchored_into(500, &[50, 1, 2, 3], false, &mut matcher);
    let mut depths: Vec<(u64, usize)> = Vec::new();
    for found in matcher.scores() {
        depths.push((found.rank.worker_id, found.depth));
    }
    depths.sort_unstable();
    assert!(depths == vec![(1, 3), (2, 2)]);
    // The dump names the anchor as the parent of its subtree.
    let dump = tree.dump();
    assert!(dump.events.len() == 3);
    for event in dump.events.iter() {
        assert!(event.parent == Some(500) || event.parent == Some(101));
    }
    tree.remove_worker(1);
    tree.remove_worker(2);
    let mut after = Matcher::new();
    tree.find_anchored_into(500, &[50, 1], false, &mut after);
    assert!(after.scores().is_empty());
}

#[test]
fn an_anchor_never_grows_as_a_leaf() {
    let mut tree = Tree::new();
    tree.anchor(rank(1), 500, 50, true);
    assert!(tree.store(rank(1), Some(500), &blocks(&[1])).is_ok());
    tree.anchor(rank(2), 500, 50, true);
    let mut matcher = Matcher::new();
    tree.find_anchored_into(500, &[50, 1], false, &mut matcher);
    let mut depths: Vec<(u64, usize)> = Vec::new();
    for found in matcher.scores() {
        depths.push((found.rank.worker_id, found.depth));
    }
    depths.sort_unstable();
    assert!(depths == vec![(1, 2), (2, 1)]);
}

#[test]
fn a_forward_removal_of_a_run_succeeds() {
    let mut tree = Tree::new();
    assert!(tree.store(rank(1), None, &blocks(&[1, 2, 3])).is_ok());
    assert!(tree.remove(rank(1), &[101, 102]).is_ok());
    assert!(score(&tree, &[1, 2, 3], 1).is_none());
}

#[test]
fn a_reverse_removal_of_a_run_succeeds() {
    let mut tree = Tree::new();
    assert!(tree.store(rank(1), None, &blocks(&[1, 2, 3])).is_ok());
    assert!(tree.remove(rank(1), &[102, 101]).is_ok());
    assert!(score(&tree, &[1, 2, 3], 1).is_none());
}

#[test]
fn a_removal_still_reports_an_absent_block() {
    let mut tree = Tree::new();
    assert!(tree.store(rank(1), None, &blocks(&[1, 2, 3])).is_ok());
    assert!(tree.remove(rank(1), &[103, 999]).is_err());
    assert!(score(&tree, &[1, 2, 3], 1) == Some(2));
}
