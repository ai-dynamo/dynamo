// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cache and load cost calculation. The host owns snapshots and validates finite scores.

use super::parameters::PolicyParameters;
use dynamo_kv_router::plugins::worker_selection::*;

/// Resolve optional terms once so disabled weights add neither branches nor conversions to
/// each worker score. The shared-cache specialization also omits range traversal code.
pub(super) fn build(
    config: &PolicyParameters,
    worker_label: &'static str,
) -> Box<dyn WorkerScorer> {
    match (
        config.decode_active_request_weight != 0.0,
        config.shared_cache_multiplier != 0.0,
    ) {
        (false, false) => Box::new(DefaultScorer::<false, false>::new(config, worker_label)),
        (false, true) => Box::new(DefaultScorer::<false, true>::new(config, worker_label)),
        (true, false) => Box::new(DefaultScorer::<true, false>::new(config, worker_label)),
        (true, true) => Box::new(DefaultScorer::<true, true>::new(config, worker_label)),
    }
}

pub(super) struct DefaultScorer<const REQUEST_COST: bool, const SHARED_CREDIT: bool> {
    overlap_score_credit: f64,
    overlap_score_credit_decay: f64,
    host_cache_hit_weight: f64,
    disk_cache_hit_weight: f64,
    shared_cache_multiplier: f64,
    decode_active_request_weight: f64,
    prefill_load_scale: f64,
    worker_label: &'static str,
    is_decode: bool,
}

const SCORE_TARGET: &str = "dynamo_router_policies::score_breakdown";
const MAX_TRACED_CANDIDATES: usize = 64;

#[derive(Clone, Copy, Default)]
struct ScoreBreakdown {
    cache_decay: f64,
    device_credit: f64,
    host_credit: f64,
    disk_credit: f64,
    shared_credit: f64,
    cache_credit: f64,
    prefill_cost: f64,
    decode_cost: f64,
    request_cost: f64,
    taint_multiplier: f64,
    cost: f64,
}

/// Values shared by every worker score in one selection. Preparation keeps their conversions
/// and role checks outside the per-worker calculation without changing floating-point arithmetic.
pub(super) struct PreparedRequest {
    min_prefill: usize,
    block_size: IntegerDivisor,
    request_blocks: IntegerDivisor,
    overlap_credit: f64,
    needs_decay: bool,
    needs_decode_subtraction: bool,
}

/// Division by a power-of-two integer has an exact reciprocal. Both inputs to this helper
/// originate as unsigned token/block counts, so neither result can underflow or overflow.
/// Other divisors retain ordinary division to preserve the score's rounding exactly.
#[derive(Clone, Copy)]
struct IntegerDivisor {
    value: f64,
    reciprocal: Option<f64>,
}

impl IntegerDivisor {
    fn new(value: u64) -> Self {
        Self {
            value: value as f64,
            reciprocal: value.is_power_of_two().then(|| 1.0 / value as f64),
        }
    }

    #[inline]
    fn divide(self, numerator: f64) -> f64 {
        match self.reciprocal {
            Some(reciprocal) => numerator * reciprocal,
            None => numerator / self.value,
        }
    }
}

impl<const REQUEST_COST: bool, const SHARED_CREDIT: bool>
    DefaultScorer<REQUEST_COST, SHARED_CREDIT>
{
    pub(super) fn new(config: &PolicyParameters, worker_label: &'static str) -> Self {
        Self {
            overlap_score_credit: config.overlap_score_credit,
            overlap_score_credit_decay: config.overlap_score_credit_decay,
            host_cache_hit_weight: config.host_cache_hit_weight,
            disk_cache_hit_weight: config.disk_cache_hit_weight,
            shared_cache_multiplier: config.shared_cache_multiplier,
            decode_active_request_weight: config.decode_active_request_weight,
            prefill_load_scale: config.prefill_load_scale,
            worker_label,
            is_decode: worker_label == "decode",
        }
    }
}

impl<const REQUEST_COST: bool, const SHARED_CREDIT: bool>
    DefaultScorer<REQUEST_COST, SHARED_CREDIT>
{
    fn prepare(
        &self,
        request: &WorkerSelectionRequest<'_>,
        candidates: WorkerCandidates<'_>,
    ) -> Result<PreparedRequest, WorkerSelectionPolicyError> {
        let mut prepared = PreparedRequest {
            min_prefill: 0,
            block_size: IntegerDivisor::new(u64::from(request.block_size())),
            // An empty prompt (e.g. embeddings-only input) has no overlap to decay;
            // clamp so a worker at the load floor does not compute 0/0.
            request_blocks: IntegerDivisor::new(request.request_blocks().max(1)),
            overlap_credit: self.overlap_score_credit,
            needs_decay: request.tracks_prefill_tokens() && self.overlap_score_credit_decay > 0.0,
            needs_decode_subtraction: self.is_decode && !request.tracks_prefill_tokens(),
        };
        if prepared.needs_decay {
            let mut minimum = usize::MAX;
            for candidate in candidates.iter() {
                let load = candidate
                    .load()
                    .ok_or_else(|| WorkerSelectionPolicyError::failed("load input unavailable"))?;
                minimum = minimum.min(load.active_prefill_tokens());
            }
            prepared.min_prefill = minimum;
        }
        Ok(prepared)
    }

    /// `copyable` counts toward the shared-cache credit; the default passes zero.
    // The untraced loop needs only cost. Inline so it never materializes the full breakdown.
    #[inline(always)]
    fn score_worker(
        &self,
        prepared: &PreparedRequest,
        request: &WorkerSelectionRequest<'_>,
        candidate: WorkerCandidate<'_>,
        copyable: f64,
    ) -> Result<ScoreBreakdown, WorkerSelectionPolicyError> {
        let load = candidate
            .load()
            .ok_or_else(|| WorkerSelectionPolicyError::failed("load input unavailable"))?;
        let mut score = ScoreBreakdown {
            cache_decay: 1.0,
            ..Default::default()
        };
        let cached_tokens = if let Some(cache) = candidate.cache() {
            let (estimated_overlap, cached_tokens) = cache.accounting_cache_estimate();
            let device = if cache.has_tier_matches() {
                cache.device_overlap_blocks()
            } else {
                estimated_overlap
            };
            score.shared_credit = if SHARED_CREDIT {
                // Host and disk blocks already earn their own tier credit; the
                // shared cache extends the prefix from where the worker's ends.
                let shared = cache.shared_hits().map_or(0, |hits| {
                    let local = device + cache.host_overlap_blocks() + cache.disk_overlap_blocks();
                    hits.loadable_beyond(local.round().max(0.0) as u32)
                });
                self.shared_cache_multiplier * (shared as f64 + copyable)
            } else {
                // Preserve signed zero when the configured weight is -0.0.
                self.shared_cache_multiplier
            };
            score.cache_decay = if prepared.needs_decay {
                let excess = prepared.block_size.divide(
                    load.active_prefill_tokens()
                        .saturating_sub(prepared.min_prefill) as f64,
                );
                1.0 / (1.0
                    + self.overlap_score_credit_decay * prepared.request_blocks.divide(excess))
            } else {
                1.0
            };
            score.device_credit = prepared.overlap_credit * score.cache_decay * device;
            score.host_credit = self.host_cache_hit_weight * cache.host_overlap_blocks();
            score.disk_credit = self.disk_cache_hit_weight * cache.disk_overlap_blocks();
            score.cache_credit =
                score.device_credit + score.host_credit + score.disk_credit + score.shared_credit;
            cached_tokens
        } else {
            0
        };
        score.request_cost = if REQUEST_COST {
            self.decode_active_request_weight * load.active_requests() as f64
        } else {
            self.decode_active_request_weight
        };
        let logit = if prepared.needs_decode_subtraction {
            score.decode_cost = (load.decode_cost_blocks() - score.cache_credit).max(0.0);
            score.decode_cost + score.request_cost
        } else {
            let raw_tokens = if !request.tracks_prefill_tokens() {
                0
            } else if load.is_available() {
                let uncached = request.info().isl_tokens().saturating_sub(cached_tokens);
                (load.active_prefill_tokens() + uncached).saturating_add(cached_tokens)
            } else {
                request.info().isl_tokens()
            };
            let prefill =
                (prepared.block_size.divide(raw_tokens as f64) - score.cache_credit).max(0.0);
            score.prefill_cost = self.prefill_load_scale * prefill;
            score.decode_cost = load.decode_cost_blocks();
            score.prefill_cost + score.decode_cost + score.request_cost
        };
        score.taint_multiplier = candidate.preferred_taint_multiplier().unwrap_or(1.0);
        score.cost = logit * score.taint_multiplier;
        Ok(score)
    }

    pub(super) fn score_candidates(
        &self,
        request: &WorkerSelectionRequest<'_>,
        candidates: WorkerCandidates<'_>,
        costs: &mut [f64],
        copyable: impl Fn(WorkerCandidate<'_>) -> f64,
    ) -> Result<(), WorkerSelectionPolicyError> {
        let prepared = self.prepare(request, candidates)?;
        if tracing::enabled!(target: SCORE_TARGET, tracing::Level::TRACE) {
            return self.score_traced(&prepared, request, candidates, costs, copyable);
        }
        for (candidate, cost) in candidates.iter().zip(costs) {
            *cost = self
                .score_worker(&prepared, request, candidate, copyable(candidate))?
                .cost;
        }
        Ok(())
    }

    // Keep the bounded scratch buffer and subscriber calls off the normal scoring path.
    #[cold]
    #[inline(never)]
    fn score_traced(
        &self,
        prepared: &PreparedRequest,
        request: &WorkerSelectionRequest<'_>,
        candidates: WorkerCandidates<'_>,
        costs: &mut [f64],
        copyable: impl Fn(WorkerCandidate<'_>) -> f64,
    ) -> Result<(), WorkerSelectionPolicyError> {
        let traced = costs.len().min(MAX_TRACED_CANDIDATES);
        let mut details = [ScoreBreakdown::default(); MAX_TRACED_CANDIDATES];
        for (i, (candidate, cost)) in candidates.iter().zip(costs).enumerate() {
            let score = self.score_worker(prepared, request, candidate, copyable(candidate))?;
            *cost = score.cost;
            if let Some(slot) = details.get_mut(i) {
                *slot = score;
            }
        }
        for (candidate, score) in candidates.iter().zip(&details[..traced]) {
            let worker = candidate.worker();
            let load = candidate
                .load()
                .filter(|load| request.tracks_prefill_tokens() && load.is_available());
            tracing::trace!(
                target: SCORE_TARGET,
                request_id = request.info().request_id().unwrap_or("-"),
                worker_type = self.worker_label,
                worker_id = worker.worker_id,
                dp_rank = worker.dp_rank,
                candidate_count = candidates.len(),
                truncated = candidates.len() > traced,
                active_prefill_tokens = load.map(|load| load.active_prefill_tokens()),
                prefill_load_scale = self.prefill_load_scale,
                decode_subtraction = prepared.needs_decode_subtraction,
                overlap_score_credit = prepared.overlap_credit,
                overlap_score_credit_decay = self.overlap_score_credit_decay,
                cache_decay = score.cache_decay,
                device_credit = score.device_credit,
                host_credit = score.host_credit,
                disk_credit = score.disk_credit,
                shared_credit = score.shared_credit,
                cache_credit = score.cache_credit,
                prefill_cost = score.prefill_cost,
                decode_cost = score.decode_cost,
                request_cost = score.request_cost,
                taint_multiplier = score.taint_multiplier,
                cost = score.cost,
                "Worker score breakdown"
            );
        }
        Ok(())
    }
}

impl<const REQUEST_COST: bool, const SHARED_CREDIT: bool> WorkerScorer
    for DefaultScorer<REQUEST_COST, SHARED_CREDIT>
{
    fn required_worker_inputs(&self) -> WorkerInputs {
        let inputs = WorkerInputs::LOAD | WorkerInputs::PREFERRED_TAINT;
        if SHARED_CREDIT
            || self.overlap_score_credit != 0.0
            || self.host_cache_hit_weight != 0.0
            || self.disk_cache_hit_weight != 0.0
        {
            inputs | WorkerInputs::CACHE
        } else {
            inputs
        }
    }

    fn score(
        &self,
        request: &WorkerSelectionRequest<'_>,
        candidates: WorkerCandidates<'_>,
        costs: &mut [f64],
    ) -> Result<(), WorkerSelectionPolicyError> {
        self.score_candidates(request, candidates, costs, |_| 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::IntegerDivisor;

    #[test]
    fn prepared_division_preserves_score_rounding() {
        let counts = [0, 1, 7, 127, 2048, (1 << 53) - 1, 1 << 53, u64::MAX];
        for block_size in (0..32)
            .map(|shift| 1u64 << shift)
            .chain([3, 17, 63, u32::MAX as u64])
        {
            for request_blocks in (0..64).map(|shift| 1u64 << shift).chain([3, 127, u64::MAX]) {
                for count in counts {
                    let blocks = IntegerDivisor::new(block_size).divide(count as f64);
                    let expected = count as f64 / block_size as f64;
                    assert_eq!(blocks.to_bits(), expected.to_bits());
                    assert_eq!(
                        IntegerDivisor::new(request_blocks).divide(blocks).to_bits(),
                        (expected / request_blocks as f64).to_bits(),
                    );
                }
            }
        }
    }
}
