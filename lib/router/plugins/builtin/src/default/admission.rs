// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prefill cost for an engine that admits prefills shortest first.
//!
//! The default prefill cost assumes the engine admits prefills in arrival order: every prefill
//! already booked on a worker runs before the new one. An engine that admits by shortest prefill
//! first with a small-request class (SGLang `--schedule-policy shortest-prefill-first` with
//! `--shortest-prefill-small-bypass-tokens`) admits a request whose uncached part fits the class
//! ahead of larger booked prefills, and makes a larger request wait behind the small requests
//! that keep arriving. Arrival-order pricing then moves a mostly cached request off the worker
//! that holds its prefix whenever a long prefill is booked there, although the engine would have
//! admitted it at once; on the new worker the request is large, waits, and recomputes the prefix.
//!
//! With `prefill_small_request_tokens` set, the prefill cost keeps the default form,
//! `max(0, ahead + prompt - credit)` in blocks, but `ahead` is the work the engine admits before
//! the request instead of everything booked. The class follows the request's uncached blocks on
//! the worker, counting every cached tier as cached, as SGLang does:
//!
//! - small on this worker: `ahead = min(booked, active requests x own uncached blocks)`, since
//!   only requests no larger than it run first;
//! - large on this worker while small on another: `ahead = booked + prefill_demotion_blocks`,
//!   the wait behind the small class that it joins by moving;
//! - large on every worker: `ahead = booked`, the default cost.
//!
//! A cache credit above one block per cached block clamps the cost of every worker that holds
//! enough of the prompt at zero, and the minimum picker would then choose among them at random,
//! moving a request off the worker with the longest prefix as often as not. Under this pricing
//! equal costs go to the worker that holds more of the prompt over every tier
//! ([`TIE_BREAK_PER_CACHED_BLOCK`]).

/// Cost per cached block that orders candidates whose costs are otherwise equal by the prompt
/// prefix they hold. Far below one block of prefill work for any prompt length, so it only
/// decides between costs within a small fraction of a block of each other.
pub(super) const TIE_BREAK_PER_CACHED_BLOCK: f64 = 1e-6;

/// Shortest-prefill-first admission, as configured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ShortestPrefillFirst {
    small_request_tokens: f64,
    demotion_blocks: f64,
}

impl ShortestPrefillFirst {
    /// `None` when `small_request_tokens` is zero: the default, arrival-order pricing.
    pub(super) fn new(small_request_tokens: f64, demotion_blocks: f64) -> Option<Self> {
        (small_request_tokens > 0.0).then_some(Self {
            small_request_tokens,
            demotion_blocks,
        })
    }

    /// Per-request values. `min_uncached_blocks` is the request's smallest uncached size over
    /// the candidate workers.
    pub(super) fn prepare(
        &self,
        block_size: f64,
        request_blocks: f64,
        min_uncached_blocks: f64,
    ) -> PreparedAdmission {
        let small_blocks = self.small_request_tokens / block_size;
        PreparedAdmission {
            small_blocks,
            demotion_blocks: self.demotion_blocks,
            request_blocks,
            small_somewhere: min_uncached_blocks <= small_blocks,
        }
    }
}

/// The request's uncached blocks on a worker with `cached_blocks` of its prompt.
#[inline]
pub(super) fn uncached_blocks(request_blocks: f64, cached_blocks: f64) -> f64 {
    (request_blocks - cached_blocks).max(0.0)
}

/// Admission values shared by every candidate in one selection, in blocks.
#[derive(Clone, Copy, Debug)]
pub(super) struct PreparedAdmission {
    small_blocks: f64,
    demotion_blocks: f64,
    request_blocks: f64,
    small_somewhere: bool,
}

impl PreparedAdmission {
    /// Prefill cost on one worker, in blocks, before `prefill_load_scale`.
    ///
    /// `cached_blocks` counts the prompt's cached prefix over every tier, `credit_blocks` is the
    /// default cost's cache credit (tier weights applied), and `booked_blocks` the uncached
    /// prefill work already booked on the worker.
    #[inline]
    pub(super) fn prefill_blocks(
        &self,
        cached_blocks: f64,
        credit_blocks: f64,
        booked_blocks: f64,
        active_requests: f64,
    ) -> f64 {
        let own = uncached_blocks(self.request_blocks, cached_blocks);
        let ahead = if own <= self.small_blocks {
            // Each request admitted first runs at most as long as this one; a fully cached
            // request still waits one block's worth per request ahead of it.
            booked_blocks.min(active_requests * own.max(1.0))
        } else if self.small_somewhere {
            booked_blocks + self.demotion_blocks
        } else {
            booked_blocks
        };
        (ahead + self.request_blocks - credit_blocks).max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK_SIZE: f64 = 128.0;
    const PROMPT_BLOCKS: f64 = 320.0;

    fn admission(min_uncached_blocks: f64) -> PreparedAdmission {
        ShortestPrefillFirst::new(16384.0, 1024.0).unwrap().prepare(
            BLOCK_SIZE,
            PROMPT_BLOCKS,
            min_uncached_blocks,
        )
    }

    #[test]
    fn zero_small_request_tokens_keeps_arrival_order_pricing() {
        assert_eq!(ShortestPrefillFirst::new(0.0, 1024.0), None);
    }

    #[test]
    fn a_cached_request_stays_ahead_of_a_long_booked_prefill() {
        // 310 of 320 prompt blocks cached on worker A behind a 1,980-block booked prefill;
        // worker B holds none of the prompt and has 358 blocks booked. The credit is four
        // blocks per cached block.
        let admission = admission(10.0);
        let stay = admission.prefill_blocks(310.0, 4.0 * 310.0, 1980.0, 3.0);
        let moved = admission.prefill_blocks(0.0, 0.0, 358.0, 2.0);
        assert_eq!(stay, 0.0);
        assert_eq!(moved, 358.0 + 1024.0 + 320.0);
        // Arrival-order pricing would move it: 1980 + 320 - 1240 = 1060 on A against
        // 358 + 320 = 678 on B.
    }

    #[test]
    fn small_requests_wait_for_at_most_their_own_size_per_request_ahead() {
        let admission = admission(10.0);
        assert_eq!(
            admission.prefill_blocks(310.0, 310.0, 1980.0, 3.0),
            3.0 * 10.0 + 10.0
        );
        assert_eq!(
            admission.prefill_blocks(310.0, 310.0, 12.0, 3.0),
            12.0 + 10.0
        );
        // Fully cached: one block per request ahead.
        assert_eq!(admission.prefill_blocks(320.0, 320.0, 900.0, 5.0), 5.0);
    }

    #[test]
    fn cold_prefills_keep_the_default_cost() {
        // Large on every candidate: booked + prompt - credit, as arrival-order pricing.
        let admission = admission(300.0);
        assert_eq!(
            admission.prefill_blocks(20.0, 80.0, 500.0, 4.0),
            500.0 + 320.0 - 80.0
        );
        assert_eq!(
            admission.prefill_blocks(0.0, 0.0, 100.0, 9.0),
            100.0 + 320.0
        );
    }

    #[test]
    fn the_small_class_is_measured_in_this_request_block_size() {
        // 16,384 tokens are 1,024 blocks of 16: a 320-block prompt is small even cold.
        let admission = ShortestPrefillFirst::new(16384.0, 1024.0).unwrap().prepare(
            16.0,
            PROMPT_BLOCKS,
            PROMPT_BLOCKS,
        );
        assert_eq!(
            admission.prefill_blocks(0.0, 0.0, 900.0, 2.0),
            2.0 * 320.0 + 320.0
        );
    }
}
