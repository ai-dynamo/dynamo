// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Load scorers for prefill and decode routing partitions.

use dynamo_kv_router::plugins::worker_selection::*;

/// Scores prefill workers by active work and uncached request blocks.
pub(crate) struct PrefillLoadScorer;

impl WorkerScorer for PrefillLoadScorer {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::CACHE | WorkerInputs::LOAD
    }

    fn score(
        &self,
        request: &WorkerSelectionRequest<'_>,
        candidates: WorkerCandidates<'_>,
        costs: &mut [f64],
    ) -> Result<(), WorkerSelectionPolicyError> {
        for (candidate, cost) in candidates.iter().zip(costs) {
            let load = candidate
                .load()
                .ok_or_else(|| WorkerSelectionPolicyError::failed("load input unavailable"))?;
            let cache = candidate
                .cache()
                .ok_or_else(|| WorkerSelectionPolicyError::failed("cache input unavailable"))?;
            let active_prefill_blocks =
                load.active_prefill_tokens() as f64 / request.block_size() as f64;
            let uncached_request_blocks =
                (request.request_blocks() as f64 - cache.device_overlap_blocks()).max(0.0);
            *cost = active_prefill_blocks + uncached_request_blocks;
        }
        Ok(())
    }
}

/// Scores decode workers by their projected post-admission decode footprint in blocks.
pub(crate) struct DecodeLoadScorer;

impl WorkerScorer for DecodeLoadScorer {
    /// Requests load inputs for projected post-admission decode footprint.
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::LOAD
    }

    /// Returns the projected post-admission decode footprint as a lower-is-better cost.
    fn score(
        &self,
        request: &WorkerSelectionRequest<'_>,
        candidates: WorkerCandidates<'_>,
        costs: &mut [f64],
    ) -> Result<(), WorkerSelectionPolicyError> {
        for (candidate, cost) in candidates.iter().zip(costs) {
            let load = candidate
                .load()
                .ok_or_else(|| WorkerSelectionPolicyError::failed("load input unavailable"))?;
            *cost = request.potential_decode_blocks(load) as f64;
        }
        Ok(())
    }
}
