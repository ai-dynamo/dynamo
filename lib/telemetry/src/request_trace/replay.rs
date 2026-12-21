// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Replay-oriented request hash capture for live traces.

use bytemuck::cast_slice;
use dynamo_kv_hashing::LocalBlockHash;
use dynamo_kv_hashing::routing::{
    BlockHashOptions, XXH3_SEED, compute_block_hash_for_seq, compute_seq_hash_for_block,
};
use dynamo_tokens::compute_hash_v2;

use dynamo_frontend_protocols::TokenIdType;

use super::RequestReplayMetrics;

pub(crate) fn replay_metrics(
    token_ids: &[TokenIdType],
    trace_block_size: usize,
    hash_lookahead_tokens: u32,
) -> Option<RequestReplayMetrics> {
    if trace_block_size == 0 {
        return None;
    }

    Some(RequestReplayMetrics {
        trace_block_size,
        input_length: token_ids.len(),
        input_sequence_hashes: input_sequence_hashes(
            token_ids,
            trace_block_size,
            hash_lookahead_tokens,
        ),
    })
}

pub(crate) fn input_sequence_hashes(
    token_ids: &[TokenIdType],
    trace_block_size: usize,
    hash_lookahead_tokens: u32,
) -> Vec<u64> {
    assert!(
        trace_block_size > 0,
        "request trace replay block size must be positive"
    );

    // Keep this identical to the router/mocker sequence-aware hashing path so
    // replay preserves shared-prefix identity.
    let block_size = trace_block_size as u32;
    let mut block_hashes = compute_block_hash_for_seq(
        token_ids,
        block_size,
        BlockHashOptions {
            lookahead_tokens: Some(hash_lookahead_tokens),
            ..Default::default()
        },
    );

    let full_token_count = block_hashes.len() * trace_block_size;
    // Replay needs one hash per block, including windows too short for live cache reuse.
    for start in (full_token_count..token_ids.len()).step_by(trace_block_size) {
        let end = start
            .saturating_add(trace_block_size)
            .saturating_add(hash_lookahead_tokens as usize)
            .min(token_ids.len());
        block_hashes.push(partial_local_block_hash(&token_ids[start..end]));
    }

    compute_seq_hash_for_block(&block_hashes)
}

fn partial_local_block_hash(tokens: &[TokenIdType]) -> LocalBlockHash {
    LocalBlockHash(compute_hash_v2(cast_slice(tokens), XXH3_SEED))
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::input_sequence_hashes;

    #[test]
    fn shared_prefix_has_same_leading_sequence_hashes() {
        let prefix = vec![1_u32, 2, 3, 4];
        let extended = vec![1_u32, 2, 3, 4, 5, 6];

        let prefix_hashes = input_sequence_hashes(&prefix, 2, 0);
        let extended_hashes = input_sequence_hashes(&extended, 2, 0);

        assert_eq!(prefix_hashes.len(), 2);
        assert_eq!(extended_hashes.len(), 3);
        assert_eq!(extended_hashes[..2], prefix_hashes[..]);
    }

    #[test]
    fn same_tokens_at_different_positions_have_different_sequence_hashes() {
        let hashes = input_sequence_hashes(&[1_u32, 2, 1, 2], 2, 0);

        assert_eq!(hashes.len(), 2);
        assert_ne!(hashes[0], hashes[1]);
    }

    #[test]
    fn lookahead_changes_prefix_identity_and_preserves_replay_block_count() {
        for lookahead in [1, 3, 8] {
            let first = [1, 2, 3, 4, 5, 6];
            let different = [1, 2, 9, 4, 5, 6];
            let hashes = input_sequence_hashes(&first, 2, lookahead);
            let changed = input_sequence_hashes(&different, 2, lookahead);
            assert_eq!(hashes.len(), first.len().div_ceil(2));
            assert_ne!(hashes[0], changed[0]);
            let live = dynamo_kv_hashing::routing::compute_seq_hash_for_block(
                &dynamo_kv_hashing::routing::compute_block_hash_for_seq(
                    &first,
                    2,
                    dynamo_kv_hashing::routing::BlockHashOptions {
                        lookahead_tokens: Some(lookahead),
                        ..Default::default()
                    },
                ),
            );
            assert_eq!(hashes[..live.len()], live);
            for length in 0..=first.len() {
                assert_eq!(
                    input_sequence_hashes(&first[..length], 2, lookahead).len(),
                    length.div_ceil(2)
                );
            }
        }
    }

    #[test]
    fn empty_input_has_empty_sequence_hashes() {
        assert!(input_sequence_hashes(&[], 64, 0).is_empty());
    }

    #[test]
    fn long_input_hashes_cover_every_token() {
        let tokens = (0..131_072_u32).collect::<Vec<_>>();
        let started = Instant::now();
        let hashes = input_sequence_hashes(&tokens, 64, 0);
        eprintln!(
            "hashed {} input tokens into {} sequence hashes in {:?}",
            tokens.len(),
            hashes.len(),
            started.elapsed()
        );

        assert_eq!(hashes.len(), tokens.len() / 64);
    }
}
