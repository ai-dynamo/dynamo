// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-session canonical block-hash history for eviction-immune standalone (`T_alone`) accounting.
//!
//! Each canonical `SequenceHash` chains every preceding block's hash along with LoRA,
//! `cache_namespace`, and multimodal metadata, so a prefix match against a session's own prior
//! `(prompt + output)` block hashes is simply the leading run of prompt hashes present in the
//! session's set. This preserves exact branching and multi-turn reuse semantics at KV-block
//! granularity while keeping memory 8-32x smaller than storing raw token IDs.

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
    active: usize,
    last_end: Option<Instant>,
}

/// Plugin-local record of KV block hashes materialized by each session's own prior turns.
#[derive(Default)]
pub struct SessionBlockHistory {
    sessions: HashMap<String, SessionEntry>,
    idle: BTreeSet<(Instant, String)>,
}

impl SessionBlockHistory {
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

    /// Record the canonical block hashes materialized during a turn (prompt + streamed output)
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
            if record_hashes {
                entry.blocks.extend(prompt_hashes.iter().copied());
                entry.blocks.extend(output_hashes.iter().copied());
            }
            entry.active = entry.active.saturating_sub(1);
            entry.closing |= session_final;
            if entry.active == 0 {
                entry.last_end = Some(now);
                self.idle.insert((now, session_id.to_owned()));
                if entry.closing {
                    entry.blocks = HashSet::new();
                }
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
        let mut history = SessionBlockHistory::default();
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
    fn divergence_stops_at_first_unseen_block() {
        let mut history = SessionBlockHistory::default();
        let t0 = Instant::now();

        assert_eq!(history.begin_turn("s1", &[1, 2, 3], 48, 16, t0), 0);
        history.finish_turn("s1", &[1, 2, 3], &[4], true, false, t0);

        // Prompt diverges at block index 1 (hash 99 != 2).
        assert_eq!(history.begin_turn("s1", &[1, 99, 3], 48, 16, t0), 16);
    }
}
