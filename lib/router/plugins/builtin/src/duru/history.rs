// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Duru estimates standalone prefix reuse from a session's own prompt and output tokens.
//! Each complete block includes its predecessor's hash, so a shared suffix after a
//! divergence cannot earn credit. These hashes are local to the classifier.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::time::Duration;

use dynamo_kv_router::plugins::request_classifier::SessionContext;
use tokio::time::Instant;

pub(super) const IDLE_SESSION_TTL: Duration = Duration::from_secs(30 * 60);

#[derive(Default)]
struct SessionEntry {
    root_id: Option<String>,
    closing: bool,
    blocks: HashSet<u64>,
    /// Changes whenever `blocks` changes; see [`SessionBlockHistory::blocks_version`].
    blocks_version: u64,
    active: usize,
    last_end: Option<Instant>,
}

/// Plugin-local record of KV block hashes materialized by each session's own prior turns.
pub struct SessionBlockHistory {
    max_tokens_per_session: usize,
    /// The KV block size every recorded hash was chunked at.
    block_size: usize,
    max_blocks_per_session: usize,
    sessions: HashMap<String, SessionEntry>,
    idle: BTreeSet<(Instant, String)>,
    last_blocks_version: u64,
}

impl SessionBlockHistory {
    pub fn new(max_tokens_per_session: usize, block_size: usize) -> Self {
        Self {
            max_tokens_per_session,
            block_size,
            max_blocks_per_session: max_tokens_per_session.checked_div(block_size).unwrap_or(0),
            sessions: HashMap::new(),
            idle: BTreeSet::new(),
            last_blocks_version: 0,
        }
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Start recording at `block_size`. Blocks recorded at another size describe caches of a
    /// worker pool that is gone and can never match a prompt chunked at the new size, so
    /// every session forgets them, and its version changes so cached credit is recomputed.
    /// Sessions, their roots and their active turns are kept.
    pub fn reset_block_size(&mut self, block_size: usize) {
        if block_size == self.block_size {
            return;
        }
        self.block_size = block_size;
        self.max_blocks_per_session = self
            .max_tokens_per_session
            .checked_div(block_size)
            .unwrap_or(0);
        for entry in self.sessions.values_mut() {
            if !entry.blocks.is_empty() {
                entry.blocks = HashSet::new();
                self.last_blocks_version += 1;
                entry.blocks_version = self.last_blocks_version;
            }
        }
    }

    /// Identifies the session's recorded blocks, so a prefix credit computed from them can be
    /// reused until they change. Zero means the session has no blocks; versions are never
    /// reused, so a session that is dropped and recorded again reads as changed.
    pub fn blocks_version(&self, session_id: &str) -> u64 {
        self.sessions
            .get(session_id)
            .map_or(0, |entry| entry.blocks_version)
    }

    /// Mark a request active for `session_id` and return how many prompt tokens this session
    /// could reuse from KV cache if running alone (`solo_context`), immune to cross-agent
    /// eviction on shared GPUs.
    pub fn begin_turn(
        &mut self,
        session_id: &str,
        prompt_hashes: &[u64],
        prompt_tokens: usize,
        block_size: usize,
        now: Instant,
    ) -> usize {
        self.prune_idle(now);
        let entry = self.sessions.entry(session_id.to_owned()).or_default();
        entry.active += 1;
        if let Some(ended) = entry.last_end.take() {
            self.idle.remove(&(ended, session_id.to_owned()));
            // A new use of a final session ID starts a new session. Until then its
            // root remains available to late-arriving descendants.
            if entry.closing {
                entry.closing = false;
                entry.root_id = None;
            }
        }
        self.cached_tokens(session_id, prompt_hashes, prompt_tokens, block_size)
    }

    pub fn cached_tokens(
        &self,
        session_id: &str,
        prompt_hashes: &[u64],
        prompt_tokens: usize,
        block_size: usize,
    ) -> usize {
        let Some(entry) = self.sessions.get(session_id) else {
            return 0;
        };

        if prompt_tokens <= 1 || block_size == 0 || prompt_hashes.is_empty() {
            return 0;
        }
        let matched_blocks = prompt_hashes
            .iter()
            .take_while(|hash| entry.blocks.contains(hash))
            .count();
        // Even a fully matching prompt needs the last token's logits.
        matched_blocks
            .saturating_mul(block_size)
            .min(prompt_tokens.saturating_sub(1))
    }

    pub fn resolve_root_id(
        &mut self,
        session: &SessionContext,
        explicit_root: Option<&str>,
    ) -> String {
        let session_id = session.session_id();
        let parent = session
            .parent_session_id()
            .map(str::trim)
            .filter(|id| !id.is_empty());
        let stored_root = |id: &str| self.sessions.get(id)?.root_id.as_deref();
        let root_id = explicit_root
            .or_else(|| stored_root(session_id))
            .or_else(|| parent.and_then(stored_root))
            .or(parent)
            .unwrap_or(session_id)
            .to_owned();
        let entry = self
            .sessions
            .get_mut(session_id)
            .expect("begin_turn registered this session");
        if entry.root_id.as_ref() != Some(&root_id) {
            entry.root_id = Some(root_id.clone());
        }
        root_id
    }

    /// Record the block hashes materialized during a turn (prompt + streamed output)
    /// and release the turn's active reference.
    pub fn finish_turn(
        &mut self,
        session_id: &str,
        prompt_hashes: &[u64],
        output_hashes: &[u64],
        record_hashes: bool,
        session_final: bool,
        now: Instant,
    ) {
        if let Some(entry) = self.sessions.get_mut(session_id) {
            let blocks_before = entry.blocks.len();
            let mut replaced = false;
            if record_hashes {
                let turn = prompt_hashes
                    .iter()
                    .chain(output_hashes)
                    .copied()
                    .take(self.max_blocks_per_session);
                for hash in turn.clone() {
                    if entry.blocks.len() < self.max_blocks_per_session {
                        entry.blocks.insert(hash);
                    } else if !entry.blocks.contains(&hash) {
                        // Keep a contiguous prefix of this turn. Forgotten branches lose
                        // standalone reuse credit until a later turn records them again.
                        entry.blocks = turn.collect();
                        replaced = true;
                        break;
                    }
                }
            }
            entry.active = entry.active.saturating_sub(1);
            entry.closing |= session_final;
            if entry.active == 0 {
                entry.last_end = Some(now);
                self.idle.insert((now, session_id.to_owned()));
                if entry.closing && !entry.blocks.is_empty() {
                    entry.blocks = HashSet::new();
                    replaced = true;
                }
            }
            // Blocks are only added, or the set is replaced, so its size reveals any addition.
            if replaced || entry.blocks.len() != blocks_before {
                self.last_blocks_version += 1;
                entry.blocks_version = self.last_blocks_version;
            }
        }
        self.prune_idle(now);
    }

    fn prune_idle(&mut self, now: Instant) {
        while self
            .idle
            .first()
            .is_some_and(|(end, _)| now.saturating_duration_since(*end) >= IDLE_SESSION_TTL)
        {
            let (_, id) = self.idle.pop_first().expect("checked first");
            self.sessions.remove(&id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_turn_reuses_prompt_and_output_blocks_and_caps_at_prompt_minus_one() {
        let mut history = SessionBlockHistory::new(1024, 16);
        let t0 = Instant::now();

        // Turn 1: cold session -> 0 standalone cached tokens.
        assert_eq!(history.begin_turn("s1", &[10, 20], 32, 16, t0), 0);
        history.finish_turn("s1", &[10, 20], &[30], true, false, t0);

        // Turn 2: prompt extends turn 1's output (blocks 10, 20, 30) plus a new block 40.
        assert_eq!(history.begin_turn("s1", &[10, 20, 30, 40], 64, 16, t0), 48);
        history.finish_turn("s1", &[10, 20, 30, 40], &[], true, false, t0);

        // Exact full-prompt match still leaves 1 token for final logits.
        assert_eq!(history.begin_turn("s1", &[10, 20, 30, 40], 64, 16, t0), 63);
        history.finish_turn("s1", &[10, 20, 30, 40], &[], true, true, t0);

        // After session_final, history is reclaimed.
        assert_eq!(history.begin_turn("s1", &[10, 20], 32, 16, t0), 0);
    }

    #[test]
    fn overflow_keeps_the_latest_turn_without_evicting_on_a_hit() {
        let mut history = SessionBlockHistory::new(63, 16); // Three complete blocks.
        let now = Instant::now();
        history.begin_turn("s", &[1, 2], 32, 16, now);
        history.finish_turn("s", &[1, 2], &[3], true, false, now);
        history.begin_turn("s", &[1, 2], 32, 16, now);
        history.finish_turn("s", &[1, 2], &[], true, false, now);
        assert_eq!(history.cached_tokens("s", &[1, 2, 3], 49, 16), 48);

        history.begin_turn("s", &[1, 4], 32, 16, now);
        history.finish_turn("s", &[1, 4], &[5], true, false, now);
        assert_eq!(history.sessions["s"].blocks.len(), 3);
        assert_eq!(history.cached_tokens("s", &[1, 4, 5], 49, 16), 48);
        assert_eq!(history.cached_tokens("s", &[1, 2, 3], 49, 16), 16);
    }

    #[test]
    fn oversized_turn_keeps_only_the_prefix_that_fits() {
        let now = Instant::now();
        for (limit, credit) in [(0, 0), (15, 0), (32, 32)] {
            let mut history = SessionBlockHistory::new(limit, 16);
            let prompt = [1, 2, 3];
            history.begin_turn("s", &prompt, 48, 16, now);
            history.finish_turn("s", &prompt, &[4], true, false, now);
            assert_eq!(history.sessions["s"].blocks.len(), credit / 16);
            assert_eq!(history.cached_tokens("s", &prompt, 48, 16), credit);
        }
    }

    #[test]
    fn blocks_version_changes_exactly_when_the_blocks_do() {
        let mut history = SessionBlockHistory::new(48, 16); // Three complete blocks.
        let now = Instant::now();
        assert_eq!(history.blocks_version("s"), 0);
        history.begin_turn("s", &[1, 2], 32, 16, now);
        assert_eq!(
            history.blocks_version("s"),
            0,
            "an empty entry has no blocks"
        );

        // Recording new blocks changes the version. Recording the same blocks does not.
        history.finish_turn("s", &[1, 2], &[], true, false, now);
        let recorded = history.blocks_version("s");
        assert_ne!(recorded, 0);
        history.begin_turn("s", &[1, 2], 32, 16, now);
        history.finish_turn("s", &[1, 2], &[], true, false, now);
        assert_eq!(history.blocks_version("s"), recorded);

        // Overflow replaces the set with the latest turn.
        history.begin_turn("s", &[1, 2], 32, 16, now);
        history.finish_turn("s", &[1, 2], &[3], true, false, now);
        let grown = history.blocks_version("s");
        assert_ne!(grown, recorded);
        history.begin_turn("s", &[4, 5], 32, 16, now);
        history.finish_turn("s", &[4, 5], &[6], true, false, now);
        let replaced = history.blocks_version("s");
        assert_ne!(replaced, grown);

        // A final turn clears the blocks.
        history.begin_turn("s", &[4, 5], 32, 16, now);
        history.finish_turn("s", &[4, 5], &[], true, true, now);
        assert_ne!(history.blocks_version("s"), replaced);

        // Idle pruning drops the session. Recording it again never reuses an old version.
        history.begin_turn("t", &[7], 16, 16, now);
        history.finish_turn("t", &[7], &[], true, false, now);
        let before_prune = history.blocks_version("t");
        let later = now + IDLE_SESSION_TTL;
        history.begin_turn("u", &[], 0, 16, later);
        assert_eq!(history.blocks_version("t"), 0);
        history.begin_turn("t", &[7], 16, 16, later);
        history.finish_turn("t", &[7], &[], true, false, later);
        let recorded_again = history.blocks_version("t");
        assert!(recorded_again > before_prune);

        // A new block size forgets the blocks, which changes the version, and budgets the
        // history in blocks of the new size. The same size changes nothing.
        history.reset_block_size(16);
        assert_eq!(history.blocks_version("t"), recorded_again);
        history.reset_block_size(32);
        assert_ne!(history.blocks_version("t"), recorded_again);
        assert!(history.sessions["t"].blocks.is_empty());
        assert_eq!(history.cached_tokens("t", &[7], 32, 32), 0);
        history.begin_turn("t", &[8, 9], 64, 32, later);
        history.finish_turn("t", &[8, 9], &[], true, false, later);
        assert_eq!(history.cached_tokens("t", &[8, 9], 65, 32), 32);
    }

    #[test]
    fn divergence_stops_at_first_unseen_block() {
        let mut history = SessionBlockHistory::new(1024, 16);
        let t0 = Instant::now();

        assert_eq!(history.begin_turn("s1", &[1, 2, 3], 48, 16, t0), 0);
        history.finish_turn("s1", &[1, 2, 3], &[4], true, false, t0);

        // Prompt diverges at block index 1 (hash 99 != 2).
        assert_eq!(history.begin_turn("s1", &[1, 99, 3], 48, 16, t0), 16);
    }
}
