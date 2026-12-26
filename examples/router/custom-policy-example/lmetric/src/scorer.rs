// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The LMetric product score.
//!
//! Dynamo adds the costs of stacked scorers, so a product cannot be built from two scorers.
//! This one scorer computes the whole product.

use dynamo_kv_router::plugins::worker_selection::*;

/// `(outstanding prefill tokens + this request's uncached tokens) * (outstanding requests + 1)`.
///
/// Only raw device-resident blocks count as cached. The cached part is clamped to the prompt
/// length, so a partial trailing block cannot make the new work negative. Neither factor is
/// floored at one: a fully cached prompt on an idle prefill queue scores zero, as in the paper.
pub(crate) fn product_cost(
    prompt_tokens: usize,
    block_size: u32,
    device_overlap_blocks: f64,
    active_prefill_tokens: usize,
    active_requests: usize,
) -> f64 {
    let cached_tokens = device_overlap_blocks * f64::from(block_size);
    let new_prefill_tokens = (prompt_tokens as f64 - cached_tokens).max(0.0);
    // Convert before adding and multiplying so large counters cannot overflow an integer.
    (active_prefill_tokens as f64 + new_prefill_tokens) * (active_requests as f64 + 1.0)
}

pub(crate) struct LMetricScorer;

impl WorkerScorer for LMetricScorer {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::CACHE | WorkerInputs::LOAD
    }

    fn score(
        &self,
        request: &WorkerSelectionRequest<'_>,
        candidates: WorkerCandidates<'_>,
        costs: &mut [f64],
    ) -> Result<(), WorkerSelectionPolicyError> {
        let prompt_tokens = request.info().isl_tokens();
        let block_size = request.block_size();
        // Like the default policy, ignore queued prefill tokens when the request does not
        // track them; the score then reduces to new prefill work times requests. A worker with
        // no load observation reads as idle.
        let tracks_prefill_tokens = request.tracks_prefill_tokens();
        for (candidate, cost) in candidates.iter().zip(costs) {
            let cache = candidate
                .cache()
                .ok_or_else(|| WorkerSelectionPolicyError::failed("cache input unavailable"))?;
            let load = candidate
                .load()
                .ok_or_else(|| WorkerSelectionPolicyError::failed("load input unavailable"))?;
            *cost = product_cost(
                prompt_tokens,
                block_size,
                cache.device_overlap_blocks(),
                if tracks_prefill_tokens {
                    load.active_prefill_tokens()
                } else {
                    0
                },
                load.active_requests(),
            );
        }
        Ok(())
    }
}
