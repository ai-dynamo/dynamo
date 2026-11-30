// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! KV Cache Sequence Management for LLM Inference
//!
//! This module provides efficient management of token sequences and their associated KV cache blocks
//! for distributed LLM inference. It implements a shared block system where multiple requests can
//! reuse the same KV cache blocks for common token prefixes, significantly reducing memory usage.
//!
//! # Key Components
//!
//! - [`ActiveSequences`]: Per-worker sequence manager that tracks active requests and their
//!   token sequences, managing shared KV cache blocks efficiently.
//!
//! # Architecture
//!
//! The system uses a block-based approach where token sequences are divided into fixed-size blocks.
//! Each block is identified by a hash of its contents, allowing for deduplication when multiple
//! requests share common prefixes (e.g., system prompts, few-shot examples).

use dynamo_tokens::SequenceHash;
use std::collections::{HashMap, HashSet};
use std::time::Duration;
use tokio::time::Instant;

#[cfg(test)]
use rustc_hash::FxHashSet;

use super::block_tracker::{BlockTracker, RequestBlockChain};
use super::prefill_tracker::{PrefillLoadState, PrefillLoadTracker};
use super::prompt_registry::WorkerLoadSnapshot;
use crate::decode_progress::{DecodeProgressAggregate, DecodeProgressUpdate, Observation};
use crate::wire::PrefillLoadHint;

/// Shared active-request liveness duration (5 minutes).
///
/// Legacy selection services and standalone slot trackers use it as an absolute-age
/// threshold. The embedded `KvRouter` uses it as the request-lease CLOCK scan interval;
/// its second chance expires idle leases after approximately one to two scans.
pub(crate) const DEFAULT_ACTIVE_REQUEST_EXPIRY_DURATION: Duration = Duration::from_secs(300);

/// How often we *check* for stale requests (30 seconds). This is not
/// the expiration time, that is DEFAULT_ACTIVE_REQUEST_EXPIRY_DURATION.
const CHECK_EXPIRY_FREQUENCY: Duration = Duration::from_secs(30);

// TODO: use the common request_id if it exists in the repo
pub type RequestId = String;

#[derive(Debug)]
pub(super) struct RequestState {
    blocks: RequestBlockChain,
    started_at: Instant,
    expected_output_tokens: Option<u32>,
    prefill_completed: bool,
    decode_progress: Option<Box<Observation>>,
}

/// What marking a request's prefill complete changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillCompletion {
    /// The request is unknown or its prefill was already complete.
    Unchanged,
    /// The request left the prefill phase without holding prompt load.
    PhaseChanged,
    /// The request left the prefill phase and released its prompt load.
    LoadReleased,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct PromptMembershipStore {
    pub path: Vec<SequenceHash>,
    pub new_suffix_start: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct PromptMembershipRemove {
    pub path: Vec<SequenceHash>,
    pub remove_from: usize,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct PromptMembershipDelta {
    pub stores: Vec<PromptMembershipStore>,
    pub removes: Vec<PromptMembershipRemove>,
}

impl PromptMembershipDelta {
    fn extend(&mut self, other: Self) {
        self.stores.extend(other.stores);
        self.removes.extend(other.removes);
    }

    fn push_store(&mut self, path: Vec<SequenceHash>, new_suffix_start: usize) {
        assert!(
            new_suffix_start < path.len(),
            "prompt store suffix must start inside a non-empty path"
        );
        self.stores.push(PromptMembershipStore {
            path,
            new_suffix_start,
        });
    }

    fn push_remove(&mut self, released: Option<super::block_tracker::ReleasedPromptPath>) {
        if let Some(released) = released {
            assert!(
                released.remove_from < released.path.len(),
                "prompt removal must remove a non-empty suffix"
            );
            self.removes.push(PromptMembershipRemove {
                path: released.path,
                remove_from: released.remove_from,
            });
        }
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct SequenceMutationOutcome {
    pub membership_delta: PromptMembershipDelta,
    pub expired_request_ids: HashSet<RequestId>,
}

/// A multi-request sequence manager that handles multiple active sequences with shared KV cache
#[derive(Debug)]
pub(crate) struct ActiveSequences {
    requests: HashMap<RequestId, RequestState>,
    prefill: PrefillLoadTracker,
    /// Requests not yet marked prefill-complete, whether or not they hold prompt load.
    prefill_requests: usize,
    blocks: BlockTracker,
    last_expiry_check_time: Instant,
    expiry_duration: Option<Duration>,
    decode_progress: DecodeProgressAggregate,
}

impl ActiveSequences {
    /// Create a new SharedSequenceManager instance
    #[cfg(test)]
    pub(super) fn new(block_size: usize) -> Self {
        Self::new_with_expiry(block_size, Some(DEFAULT_ACTIVE_REQUEST_EXPIRY_DURATION))
    }

    /// Builds a tracker from an optional stale-request expiry policy.
    pub(super) fn new_with_expiry(block_size: usize, expiry_duration: Option<Duration>) -> Self {
        assert!(block_size > 0, "block_size must be greater than 0");
        assert!(
            expiry_duration.is_none_or(|duration| !duration.is_zero()),
            "expiry_duration must be greater than zero"
        );

        Self {
            requests: HashMap::new(),
            prefill: PrefillLoadTracker::default(),
            prefill_requests: 0,
            blocks: BlockTracker::default(),
            last_expiry_check_time: Instant::now(),
            expiry_duration,
            decode_progress: DecodeProgressAggregate::default(),
        }
    }

    #[cfg(any(test, debug_assertions))]
    fn assert_consistent(&self) {
        self.prefill.assert_consistent();
        let active_prefills: HashSet<RequestId> = self.prefill.prefills.keys().cloned().collect();
        let prefill_phase: HashSet<RequestId> = self
            .requests
            .iter()
            .filter(|(_, state)| !state.prefill_completed)
            .map(|(request_id, _)| request_id.clone())
            .collect();
        assert!(
            active_prefills.is_subset(&prefill_phase),
            "prefill tracker can only reference requests still in prefill",
        );
        assert_eq!(
            self.prefill_requests,
            prefill_phase.len(),
            "prefill request count must match per-request prefill state",
        );
        self.blocks
            .assert_consistent(self.requests.values().map(|state| &state.blocks));
    }

    #[inline]
    fn validate_state(&self) {
        #[cfg(any(test, debug_assertions))]
        self.assert_consistent();
    }

    pub(super) fn active_blocks(&self) -> usize {
        self.blocks.active_blocks()
    }

    #[cfg(test)]
    pub(super) fn active_tokens(&self, decay_now: Instant) -> usize {
        self.prefill.snapshot().active_tokens_at(decay_now)
    }

    /// Add a new request with optional prompt-token load accounting.
    /// Returns block membership transitions plus any expired request IDs removed during cleanup.
    pub(super) fn add_request_with_prefill_tracking(
        &mut self,
        request_id: RequestId,
        token_sequence: Option<Vec<SequenceHash>>,
        expected_output_tokens: Option<u32>,
        track_prefill_tokens: bool,
        prefill_load_hint: Option<PrefillLoadHint>,
        decay_now: Instant,
    ) -> SequenceMutationOutcome {
        if self.requests.contains_key(&request_id) {
            tracing::error!("Request {request_id} is already active. Ignoring duplicate add.");
            return SequenceMutationOutcome::default();
        }

        let mut outcome = self.force_expiry();
        let started_at = Instant::now();

        let prompt_hashes = token_sequence.unwrap_or_default();
        let (blocks, first_new_prompt_idx) = self.blocks.acquire_prompt(&prompt_hashes);

        if let Some(first_new_prompt_idx) = first_new_prompt_idx {
            #[cfg(any(test, debug_assertions))]
            debug_assert!(
                prompt_hashes[first_new_prompt_idx..]
                    .iter()
                    .all(|hash| self.blocks.contains_block(hash))
            );
            outcome
                .membership_delta
                .push_store(prompt_hashes, first_new_prompt_idx);
        }

        let prefill = if track_prefill_tokens {
            prefill_load_hint.and_then(|hint| {
                (hint.initial_effective_prefill_tokens > 0).then_some(PrefillLoadState {
                    initial_effective_prefill_tokens: hint.initial_effective_prefill_tokens,
                    expected_prefill_duration: hint.expected_prefill_duration,
                })
            })
        } else {
            None
        };

        if let Some(prefill) = prefill {
            self.prefill.insert(&request_id, prefill, decay_now);
        }

        self.requests.insert(
            request_id,
            RequestState {
                blocks,
                started_at,
                expected_output_tokens,
                prefill_completed: false,
                decode_progress: None,
            },
        );
        self.prefill_requests += 1;

        self.validate_state();
        outcome
    }

    /// Mark prefill as completed for a request, removing it from prompt-load tracking.
    pub(super) fn mark_prefill_completed(
        &mut self,
        request_id: &RequestId,
        decay_now: Instant,
    ) -> PrefillCompletion {
        let Some(request_state) = self.requests.get_mut(request_id) else {
            return PrefillCompletion::Unchanged;
        };
        if std::mem::replace(&mut request_state.prefill_completed, true) {
            return PrefillCompletion::Unchanged;
        }
        self.prefill_requests -= 1;
        let completion = if self.prefill.remove(request_id, decay_now).is_some() {
            PrefillCompletion::LoadReleased
        } else {
            PrefillCompletion::PhaseChanged
        };
        self.validate_state();
        completion
    }

    /// Whether `request_id` is tracked here and past its prefill phase.
    pub(super) fn is_prefill_completed(&self, request_id: &RequestId) -> bool {
        self.requests
            .get(request_id)
            .is_some_and(|state| state.prefill_completed)
    }

    /// Free all blocks associated with a request.
    ///
    /// This implicitly calls [`Self::mark_prefill_completed`] first, so callers do not need
    /// to invoke both when the request is finishing.
    pub(super) fn free(
        &mut self,
        request_id: &RequestId,
        decay_now: Instant,
    ) -> Option<PromptMembershipDelta> {
        let _ = self.prefill.remove(request_id, decay_now);

        let request_state = self.requests.remove(request_id)?;
        self.decode_progress.retire(request_state.decode_progress);
        if !request_state.prefill_completed {
            self.prefill_requests -= 1;
        }

        let blocks = request_state.blocks;
        let _ = request_state.expected_output_tokens;
        let mut membership_delta = PromptMembershipDelta::default();
        membership_delta.push_remove(self.blocks.release(blocks));

        self.validate_state();
        Some(membership_delta)
    }

    /// Append output blocks and apply the optional decay weight once.
    ///
    /// Return whether blocks were appended. A zero count or missing request returns
    /// `false` without changing block state or applying decay.
    pub(super) fn add_output_blocks(
        &mut self,
        request_id: &RequestId,
        num_blocks: usize,
        decay_fraction: Option<f64>,
    ) -> bool {
        if num_blocks == 0 {
            return false;
        }
        let Some(request_state) = self.requests.get_mut(request_id) else {
            tracing::warn!("Request {request_id} not found for add_output_blocks");
            return false;
        };

        // TODO: Output blocks still use random hashes, so indexing them mainly simplifies
        // generic block bookkeeping and usually adds little real reuse signal.
        for _ in 0..num_blocks {
            let hash = fastrand::u64(..);
            self.blocks.append_output(&mut request_state.blocks, hash);
        }

        if let Some(frac) = decay_fraction {
            self.blocks
                .set_unique_suffix_fractional(&request_state.blocks, frac);
        }

        self.validate_state();
        true
    }

    pub(super) fn observe_decode_progress(
        &mut self,
        request_id: &RequestId,
        update: DecodeProgressUpdate,
    ) -> bool {
        let Some(request) = self.requests.get_mut(request_id) else {
            return false;
        };
        self.decode_progress
            .update(&mut request.decode_progress, update)
    }

    /// Force expiry of stale requests if the timer has elapsed.
    /// Returns block membership transitions plus the set of expired request IDs that were removed.
    pub(super) fn force_expiry(&mut self) -> SequenceMutationOutcome {
        let Some(expiry_duration) = self.expiry_duration else {
            return SequenceMutationOutcome::default();
        };
        let now = Instant::now();

        if now < self.last_expiry_check_time + CHECK_EXPIRY_FREQUENCY {
            return SequenceMutationOutcome::default();
        }

        self.last_expiry_check_time = now;
        let Some(expired_requests_time) = now.checked_sub(expiry_duration) else {
            return SequenceMutationOutcome::default();
        };
        let expired_request_ids: HashSet<RequestId> = self
            .requests
            .iter()
            .filter(|(_, state)| state.started_at < expired_requests_time)
            .map(|(request_id, _)| request_id.clone())
            .collect();

        let mut outcome = SequenceMutationOutcome {
            expired_request_ids,
            ..Default::default()
        };

        for request_id in &outcome.expired_request_ids {
            tracing::warn!("Expiring stale request: {}", request_id);
            if let Some(delta) = self.free(request_id, now) {
                outcome.membership_delta.extend(delta);
            }
        }

        self.validate_state();
        outcome
    }

    pub(super) fn decode_progress_summary(&self) -> Option<crate::decode_progress::DecodeProgress> {
        if self.prefill_requests != 0 {
            return None;
        }
        self.decode_progress.summary(self.requests.len())
    }

    /// When the oldest request still counted on this worker was admitted.
    pub(super) fn oldest_request_started_at(&self) -> Option<Instant> {
        self.requests.values().map(|state| state.started_at).min()
    }

    pub(super) fn worker_load_snapshot(&self) -> WorkerLoadSnapshot {
        WorkerLoadSnapshot {
            active_blocks: self.active_blocks(),
            active_requests: self.requests.len(),
            prefill_requests: self.prefill_requests,
            prefill: self.prefill.snapshot(),
        }
    }

    #[cfg(test)]
    pub(super) fn active_block_hashes(&self) -> FxHashSet<SequenceHash> {
        self.blocks.active_hashes().collect()
    }

    #[cfg(test)]
    pub(super) fn active_prompt_hashes(&self) -> FxHashSet<SequenceHash> {
        self.requests
            .values()
            .flat_map(|state| self.blocks.prompt_hashes(&state.blocks))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    fn prefill_hint(tokens: usize, duration_secs: u64) -> PrefillLoadHint {
        PrefillLoadHint {
            initial_effective_prefill_tokens: tokens,
            expected_prefill_duration: Some(Duration::from_secs(duration_secs)),
        }
    }

    fn tracking_hint(tokens: usize) -> Option<PrefillLoadHint> {
        (tokens > 0).then_some(PrefillLoadHint {
            initial_effective_prefill_tokens: tokens,
            expected_prefill_duration: None,
        })
    }

    #[test]
    fn active_sequences_remains_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ActiveSequences>();
    }

    #[test]
    fn active_worker_teardown_with_a_live_long_chain_is_iterative() {
        const DEPTH: usize = 65_536;
        let mut sequences = ActiveSequences::new_with_expiry(1, None);
        sequences.add_request_with_prefill_tracking(
            "long-lived".to_string(),
            Some((1..=DEPTH as u64).collect()),
            None,
            false,
            None,
            Instant::now(),
        );

        drop(sequences);
    }

    #[test]
    fn test_prompt_membership_delta_only_reports_first_add_and_last_remove() {
        let mut seq_manager = ActiveSequences::new(4);
        let decay_now = Instant::now();

        let first = seq_manager.add_request_with_prefill_tracking(
            "r1".to_string(),
            Some(vec![1, 2]),
            None,
            true,
            tracking_hint(8),
            decay_now,
        );
        assert_eq!(
            first.membership_delta,
            PromptMembershipDelta {
                stores: vec![PromptMembershipStore {
                    path: vec![1, 2],
                    new_suffix_start: 0,
                }],
                removes: Vec::new(),
            }
        );
        assert!(first.expired_request_ids.is_empty());

        let second = seq_manager.add_request_with_prefill_tracking(
            "r2".to_string(),
            Some(vec![1, 2, 3]),
            None,
            true,
            tracking_hint(12),
            decay_now,
        );
        assert_eq!(
            second.membership_delta,
            PromptMembershipDelta {
                stores: vec![PromptMembershipStore {
                    path: vec![1, 2, 3],
                    new_suffix_start: 2,
                }],
                removes: Vec::new(),
            }
        );

        let first_free = seq_manager
            .free(&"r1".to_string(), decay_now)
            .expect("request exists");
        assert!(first_free.removes.is_empty());
        assert!(first_free.stores.is_empty());

        let second_free = seq_manager
            .free(&"r2".to_string(), decay_now)
            .expect("request exists");
        assert!(second_free.stores.is_empty());
        assert_eq!(
            second_free.removes,
            vec![PromptMembershipRemove {
                path: vec![1, 2, 3],
                remove_from: 0,
            }]
        );
    }

    #[test]
    fn test_generic_block_membership_includes_output_blocks() {
        let mut seq_manager = ActiveSequences::new(4);
        let decay_now = Instant::now();

        let outcome = seq_manager.add_request_with_prefill_tracking(
            "r1".to_string(),
            Some(vec![1, 2, 3]),
            None,
            true,
            tracking_hint(12),
            decay_now,
        );
        assert_eq!(
            outcome.membership_delta.stores,
            vec![PromptMembershipStore {
                path: vec![1, 2, 3],
                new_suffix_start: 0,
            }]
        );
        let prompt_hashes = seq_manager.active_block_hashes();
        assert_eq!(prompt_hashes, [1, 2, 3].into_iter().collect());

        assert!(seq_manager.add_output_blocks(&"r1".to_string(), 1, Some(0.5)));
        let active_hashes = seq_manager.active_block_hashes();
        assert!(active_hashes.is_superset(&prompt_hashes));
        assert_eq!(active_hashes.len(), prompt_hashes.len() + 1);

        seq_manager.mark_prefill_completed(&"r1".to_string(), decay_now);
        assert_eq!(seq_manager.active_tokens(decay_now), 0);
        assert_eq!(seq_manager.active_block_hashes(), active_hashes);

        let free_delta = seq_manager
            .free(&"r1".to_string(), decay_now)
            .expect("request exists");
        assert_eq!(
            free_delta.removes,
            vec![PromptMembershipRemove {
                path: vec![1, 2, 3],
                remove_from: 0,
            }]
        );
    }

    #[test]
    fn test_active_sequences_shared_blocks() {
        let block_size = 4;
        let mut seq_manager = ActiveSequences::new(block_size);
        let decay_now = Instant::now();

        seq_manager.add_request_with_prefill_tracking(
            "request_1".to_string(),
            Some(vec![1, 2, 3]),
            None,
            true,
            tracking_hint(12),
            decay_now,
        );
        assert_eq!(seq_manager.active_blocks(), 3);
        assert_eq!(seq_manager.active_tokens(decay_now), 12);

        seq_manager.add_request_with_prefill_tracking(
            "request_2".to_string(),
            Some(vec![5]),
            None,
            true,
            tracking_hint(4),
            decay_now,
        );
        assert_eq!(seq_manager.active_blocks(), 4);
        assert_eq!(seq_manager.active_tokens(decay_now), 16);

        seq_manager.add_request_with_prefill_tracking(
            "request_3".to_string(),
            Some(vec![1, 2, 3, 4]),
            None,
            true,
            tracking_hint(0),
            decay_now,
        );
        assert_eq!(seq_manager.active_blocks(), 5);
        assert_eq!(seq_manager.active_tokens(decay_now), 16);

        seq_manager.free(&"request_2".to_string(), decay_now);
        assert_eq!(seq_manager.active_blocks(), 4);
        assert_eq!(seq_manager.active_tokens(decay_now), 12);

        seq_manager.free(&"request_3".to_string(), decay_now);
        assert_eq!(seq_manager.active_blocks(), 3);
        assert_eq!(seq_manager.active_tokens(decay_now), 12);

        seq_manager.free(&"request_1".to_string(), decay_now);
        assert_eq!(seq_manager.active_blocks(), 0);
        assert_eq!(seq_manager.active_tokens(decay_now), 0);
    }

    #[test]
    fn test_output_blocks_with_fractional_decay() {
        let block_size = 4;
        let mut seq_manager = ActiveSequences::new(block_size);
        let decay_now = Instant::now();

        seq_manager.add_request_with_prefill_tracking(
            "r1".to_string(),
            Some(vec![1, 2, 3]),
            None,
            true,
            tracking_hint(12),
            decay_now,
        );
        assert_eq!(seq_manager.active_blocks(), 3);

        assert!(!seq_manager.add_output_blocks(&"r1".to_string(), 0, Some(0.0)));
        assert_eq!(seq_manager.active_blocks(), 3);
        assert!(seq_manager.add_output_blocks(&"r1".to_string(), 3, Some(0.5)));
        assert_eq!(seq_manager.active_blocks(), 3);

        seq_manager.add_request_with_prefill_tracking(
            "r2".to_string(),
            Some(vec![1, 2]),
            None,
            true,
            tracking_hint(8),
            decay_now,
        );
        assert_eq!(seq_manager.active_blocks(), 3);

        assert!(seq_manager.add_output_blocks(&"r1".to_string(), 2, Some(0.0)));
        assert_eq!(seq_manager.active_blocks(), 1);

        seq_manager.free(&"r2".to_string(), decay_now);
        seq_manager.free(&"r1".to_string(), decay_now);
        assert!(!seq_manager.add_output_blocks(&"r1".to_string(), 1, None));
        assert_eq!(seq_manager.active_blocks(), 0);
        assert_eq!(seq_manager.active_tokens(decay_now), 0);
    }

    #[test]
    fn test_mark_prefill_completed() {
        let block_size = 4;
        let mut seq_manager = ActiveSequences::new(block_size);
        let decay_now = Instant::now();

        seq_manager.add_request_with_prefill_tracking(
            "r1".to_string(),
            Some(vec![1, 2, 3]),
            None,
            true,
            tracking_hint(12),
            decay_now,
        );
        assert_eq!(seq_manager.active_tokens(decay_now), 12);

        seq_manager.mark_prefill_completed(&"r1".to_string(), decay_now);
        assert_eq!(seq_manager.active_tokens(decay_now), 0);

        seq_manager.mark_prefill_completed(&"r1".to_string(), decay_now);
        assert_eq!(seq_manager.active_tokens(decay_now), 0);

        seq_manager.add_request_with_prefill_tracking(
            "r2".to_string(),
            Some(vec![4, 5]),
            None,
            true,
            tracking_hint(8),
            decay_now,
        );
        assert_eq!(seq_manager.active_tokens(decay_now), 8);

        seq_manager.free(&"r2".to_string(), decay_now);
        assert_eq!(seq_manager.active_tokens(decay_now), 0);
    }

    #[test]
    fn prefill_phase_counts_requests_until_marked_even_without_prompt_load() {
        let mut seq_manager = ActiveSequences::new(4);
        let decay_now = Instant::now();

        seq_manager.add_request_with_prefill_tracking(
            "loaded".to_string(),
            Some(vec![1, 2]),
            None,
            true,
            tracking_hint(8),
            decay_now,
        );
        seq_manager.add_request_with_prefill_tracking(
            "cached".to_string(),
            Some(vec![1]),
            None,
            true,
            tracking_hint(0),
            decay_now,
        );
        let load = seq_manager.worker_load_snapshot();
        assert_eq!((load.active_requests, load.prefill_requests), (2, 2));

        assert_eq!(
            seq_manager.mark_prefill_completed(&"cached".to_string(), decay_now),
            PrefillCompletion::PhaseChanged
        );
        assert_eq!(
            seq_manager.mark_prefill_completed(&"cached".to_string(), decay_now),
            PrefillCompletion::Unchanged
        );
        assert_eq!(seq_manager.worker_load_snapshot().prefill_requests, 1);

        assert_eq!(
            seq_manager.mark_prefill_completed(&"loaded".to_string(), decay_now),
            PrefillCompletion::LoadReleased
        );
        assert_eq!(seq_manager.worker_load_snapshot().prefill_requests, 0);
        assert_eq!(
            seq_manager.mark_prefill_completed(&"missing".to_string(), decay_now),
            PrefillCompletion::Unchanged
        );
    }

    #[tokio::test(start_paused = true)]
    async fn free_and_expiry_remove_prefill_phase_requests_from_the_count() {
        let mut seq_manager = ActiveSequences::new_with_expiry(4, Some(Duration::from_secs(60)));

        for request_id in ["freed", "expired", "decoding"] {
            seq_manager.add_request_with_prefill_tracking(
                request_id.to_string(),
                Some(vec![1]),
                None,
                false,
                None,
                Instant::now(),
            );
        }
        seq_manager.mark_prefill_completed(&"decoding".to_string(), Instant::now());
        seq_manager.free(&"freed".to_string(), Instant::now());
        let load = seq_manager.worker_load_snapshot();
        assert_eq!((load.active_requests, load.prefill_requests), (2, 1));

        tokio::time::advance(Duration::from_secs(61)).await;
        let expired = seq_manager.force_expiry();
        assert_eq!(
            expired.expired_request_ids,
            HashSet::from(["expired".to_string(), "decoding".to_string()])
        );
        let load = seq_manager.worker_load_snapshot();
        assert_eq!((load.active_requests, load.prefill_requests), (0, 0));
    }

    #[test]
    fn test_add_request_without_prefill_tracking_keeps_active_tokens_zero() {
        let mut seq_manager = ActiveSequences::new(4);
        let decay_now = Instant::now();

        seq_manager.add_request_with_prefill_tracking(
            "r1".to_string(),
            Some(vec![1, 2, 3]),
            None,
            false,
            None,
            decay_now,
        );

        assert_eq!(seq_manager.active_tokens(decay_now), 0);
        assert!(seq_manager.prefill.prefill_order.is_empty());
        assert_eq!(seq_manager.prefill.prefill_full_tokens_sum, 0);

        seq_manager.mark_prefill_completed(&"r1".to_string(), decay_now);
        assert_eq!(seq_manager.active_tokens(decay_now), 0);
        seq_manager.free(&"r1".to_string(), decay_now);
        assert_eq!(seq_manager.active_blocks(), 0);
    }

    #[test]
    fn test_prefill_queue_and_sum_invariants_survive_idempotent_cleanup() {
        let mut seq_manager = ActiveSequences::new(4);
        let decay_now = Instant::now();

        seq_manager.add_request_with_prefill_tracking(
            "r1".to_string(),
            Some(vec![1]),
            None,
            true,
            Some(prefill_hint(50, 10)),
            decay_now,
        );
        seq_manager.add_request_with_prefill_tracking(
            "r2".to_string(),
            Some(vec![2]),
            None,
            true,
            Some(prefill_hint(30, 10)),
            decay_now,
        );

        assert_eq!(seq_manager.prefill.prefill_full_tokens_sum, 80);
        assert_eq!(
            seq_manager
                .prefill
                .prefill_order
                .values()
                .cloned()
                .collect::<VecDeque<_>>(),
            VecDeque::from(vec!["r1".to_string(), "r2".to_string()])
        );

        seq_manager.mark_prefill_completed(&"r1".to_string(), decay_now);
        seq_manager.mark_prefill_completed(&"r1".to_string(), decay_now);
        assert_eq!(seq_manager.prefill.prefill_full_tokens_sum, 30);
        assert_eq!(
            seq_manager
                .prefill
                .prefill_order
                .values()
                .cloned()
                .collect::<VecDeque<_>>(),
            VecDeque::from(vec!["r2".to_string()])
        );

        seq_manager.free(&"r1".to_string(), decay_now);
        seq_manager.free(&"r1".to_string(), decay_now);
        assert_eq!(seq_manager.prefill.prefill_full_tokens_sum, 30);
        assert_eq!(
            seq_manager
                .prefill
                .prefill_order
                .values()
                .cloned()
                .collect::<VecDeque<_>>(),
            VecDeque::from(vec!["r2".to_string()])
        );

        seq_manager.free(&"r2".to_string(), decay_now);
        assert_eq!(seq_manager.prefill.prefill_full_tokens_sum, 0);
        assert!(seq_manager.prefill.prefill_order.is_empty());
        assert!(seq_manager.requests.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn test_force_expiry() {
        let block_size = 4;
        let mut seq_manager = ActiveSequences::new(block_size);

        seq_manager.add_request_with_prefill_tracking(
            "r1".to_string(),
            Some(vec![1, 2]),
            None,
            true,
            tracking_hint(8),
            Instant::now(),
        );
        seq_manager.add_request_with_prefill_tracking(
            "r2".to_string(),
            Some(vec![3, 4]),
            None,
            true,
            tracking_hint(8),
            Instant::now(),
        );
        assert_eq!(seq_manager.active_blocks(), 4);

        tokio::time::advance(Duration::from_secs(20)).await;
        let expired = seq_manager.force_expiry();
        assert!(
            expired.expired_request_ids.is_empty(),
            "no check before CHECK_EXPIRY_FREQUENCY"
        );
        assert_eq!(seq_manager.active_blocks(), 4);

        tokio::time::advance(Duration::from_secs(11)).await;
        let expired = seq_manager.force_expiry();
        assert!(
            expired.expired_request_ids.is_empty(),
            "requests not old enough to expire"
        );
        assert_eq!(seq_manager.active_blocks(), 4);
        seq_manager.assert_consistent();

        tokio::time::advance(Duration::from_secs(90)).await;
        let expired = seq_manager.force_expiry();
        assert!(
            expired.expired_request_ids.is_empty(),
            "request remains live before the shared 300-second default"
        );
        assert_eq!(seq_manager.active_blocks(), 4);

        tokio::time::advance(Duration::from_secs(180)).await;
        let expired = seq_manager.force_expiry();
        assert_eq!(
            expired.expired_request_ids,
            HashSet::from(["r1".to_string(), "r2".to_string()])
        );
        assert_eq!(seq_manager.active_blocks(), 0);
        assert_eq!(seq_manager.active_tokens(Instant::now()), 0);
        seq_manager.assert_consistent();

        tokio::time::advance(Duration::from_secs(31)).await;
        let expired = seq_manager.add_request_with_prefill_tracking(
            "r3".to_string(),
            Some(vec![5]),
            None,
            true,
            tracking_hint(4),
            Instant::now(),
        );
        assert!(expired.expired_request_ids.is_empty());
        assert_eq!(seq_manager.active_blocks(), 1);
        assert_eq!(seq_manager.active_tokens(Instant::now()), 4);
        seq_manager.assert_consistent();
    }

    /// Verifies that force-expiry honors a custom cleanup duration.
    #[tokio::test(start_paused = true)]
    async fn test_force_expiry_uses_custom_duration() {
        let block_size = 4;
        let mut seq_manager =
            ActiveSequences::new_with_expiry(block_size, Some(Duration::from_secs(60)));

        seq_manager.add_request_with_prefill_tracking(
            "r1".to_string(),
            Some(vec![1, 2]),
            None,
            true,
            tracking_hint(8),
            Instant::now(),
        );
        assert_eq!(seq_manager.active_blocks(), 2);

        tokio::time::advance(Duration::from_secs(61)).await;
        let expired = seq_manager.force_expiry();
        assert_eq!(
            expired.expired_request_ids,
            HashSet::from(["r1".to_string()])
        );
        assert_eq!(seq_manager.active_blocks(), 0);
        seq_manager.assert_consistent();
    }

    /// Verifies that a zero cleanup duration is rejected.
    #[test]
    #[should_panic(expected = "expiry_duration must be greater than zero")]
    fn test_custom_expiry_rejects_zero_duration() {
        let _ = ActiveSequences::new_with_expiry(4, Some(Duration::ZERO));
    }

    #[tokio::test(start_paused = true)]
    async fn test_force_expiry_reanchors_new_oldest_request() {
        let mut seq_manager = ActiveSequences::new_with_expiry(4, Some(Duration::from_secs(120)));
        let first_decay_now = Instant::now();

        seq_manager.add_request_with_prefill_tracking(
            "r1".to_string(),
            Some(vec![1]),
            None,
            true,
            Some(prefill_hint(40, 100)),
            first_decay_now,
        );
        tokio::time::advance(Duration::from_secs(90)).await;
        seq_manager.add_request_with_prefill_tracking(
            "r2".to_string(),
            Some(vec![2]),
            None,
            true,
            Some(prefill_hint(30, 100)),
            Instant::now(),
        );

        tokio::time::advance(Duration::from_secs(40)).await;
        let expired = seq_manager.force_expiry();
        assert_eq!(
            expired.expired_request_ids,
            HashSet::from(["r1".to_string()])
        );
        assert_eq!(seq_manager.active_tokens(Instant::now()), 30);
        assert!(
            seq_manager
                .prefill
                .anchored_prefill
                .as_ref()
                .is_some_and(|(request_id, _)| request_id == "r2")
        );

        tokio::time::advance(Duration::from_secs(20)).await;
        assert_eq!(seq_manager.active_tokens(Instant::now()), 24);
    }
}
