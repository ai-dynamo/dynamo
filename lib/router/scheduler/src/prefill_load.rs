// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::time::Duration;

use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_slot_tracker::{PrefillLoadHint, PrefillTokenDeltas};
use rustc_hash::FxHashMap;

pub trait PrefillLoadEstimator: Send + Sync {
    fn predict_prefill_duration(
        &self,
        batch_size: usize,
        effective_isl: usize,
        prefix: usize,
    ) -> anyhow::Result<Duration>;
}

pub fn effective_prefill_tokens(isl_tokens: usize, weighted_cached_tokens: usize) -> usize {
    isl_tokens.saturating_sub(weighted_cached_tokens.min(isl_tokens))
}

/// A request's prompt as booking counts it on each rank: the prompt tokens not cached there,
/// or none when its prefill is not tracked.
#[derive(Clone, Copy)]
pub struct PromptPrefill<'a> {
    isl_tokens: usize,
    tracked: bool,
    cached_tokens: &'a FxHashMap<WorkerWithDpRank, usize>,
}

impl<'a> PromptPrefill<'a> {
    /// A prompt of `isl_tokens` with `cached_tokens` of it cached on each rank that holds some;
    /// `tracked` is whether booking counts its prefill.
    pub fn new(
        isl_tokens: usize,
        tracked: bool,
        cached_tokens: &'a FxHashMap<WorkerWithDpRank, usize>,
    ) -> Self {
        Self {
            isl_tokens,
            tracked,
            cached_tokens,
        }
    }

    /// The tokens booking adds to `worker`.
    pub fn tokens_for(self, worker: WorkerWithDpRank) -> usize {
        if !self.tracked {
            return 0;
        }
        let cached = self.cached_tokens.get(&worker).copied().unwrap_or(0);
        effective_prefill_tokens(self.isl_tokens, cached)
    }

    /// The fewest tokens booking adds to any rank.
    pub fn fewest_tokens(self) -> usize {
        if !self.tracked {
            return 0;
        }
        let most_cached = self.cached_tokens.values().copied().max().unwrap_or(0);
        effective_prefill_tokens(self.isl_tokens, most_cached)
    }

    /// [`Self::tokens_for`] for every rank, as one value a pass over the ranks keeps.
    pub fn deltas(self) -> PrefillTokenDeltas {
        if !self.tracked {
            return PrefillTokenDeltas::none();
        }
        let by_worker = self
            .cached_tokens
            .iter()
            .map(|(&worker, &cached)| (worker, effective_prefill_tokens(self.isl_tokens, cached)))
            .collect();
        PrefillTokenDeltas::new(self.isl_tokens, by_worker)
    }
}

pub fn prefill_load_hint_from_effective_tokens(
    isl_tokens: usize,
    effective_prefill_tokens: usize,
) -> Result<PrefillLoadHint, InvalidEffectivePrefillTokens> {
    if effective_prefill_tokens > isl_tokens {
        return Err(InvalidEffectivePrefillTokens {
            effective_prefill_tokens,
            isl_tokens,
        });
    }

    Ok(PrefillLoadHint {
        initial_effective_prefill_tokens: effective_prefill_tokens,
        expected_prefill_duration: None,
    })
}

#[derive(Debug, thiserror::Error)]
#[error(
    "effective_prefill_tokens ({effective_prefill_tokens}) must not exceed isl_tokens ({isl_tokens})"
)]
pub struct InvalidEffectivePrefillTokens {
    pub effective_prefill_tokens: usize,
    pub isl_tokens: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_prefill_clamps_weighted_cache_credit() {
        assert_eq!(effective_prefill_tokens(100, 40), 60);
        assert_eq!(effective_prefill_tokens(100, 120), 0);
    }

    #[test]
    fn direct_hint_validates_against_isl() {
        let hint = prefill_load_hint_from_effective_tokens(100, 60).unwrap();
        assert_eq!(hint.initial_effective_prefill_tokens, 60);
        assert!(prefill_load_hint_from_effective_tokens(100, 101).is_err());
    }
}
