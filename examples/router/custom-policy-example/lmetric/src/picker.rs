// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Minimum-product picker for the `lmetric` policy, with an optional hotspot detector.

use std::cmp::Ordering;

use dynamo_kv_router::plugins::worker_selection::*;
use parking_lot::Mutex;

use crate::detector::{Detector, DetectorParameters};

/// Order two rows by product, then by active requests, then by worker identity. The order is
/// total and does not depend on candidate-table order. The load tie-break matters when fully
/// cached prompts make several products zero.
pub(crate) fn order_rows(
    candidates: &[ScoredWorkerCandidate],
    loads: &[WorkerLoadInput],
    left: usize,
    right: usize,
) -> Ordering {
    candidates[left]
        .cost()
        .total_cmp(&candidates[right].cost())
        .then_with(|| {
            loads[left]
                .active_requests()
                .cmp(&loads[right].active_requests())
        })
        .then_with(|| candidates[left].worker().cmp(&candidates[right].worker()))
}

pub(crate) struct LMetricPicker {
    detector: Option<Mutex<Detector>>,
}

impl LMetricPicker {
    pub(crate) fn new(detector: Option<DetectorParameters>) -> Self {
        Self {
            detector: detector.map(|parameters| Mutex::new(Detector::new(parameters))),
        }
    }
}

impl WorkerPicker for LMetricPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        if self.detector.is_some() {
            WorkerInputs::LOAD | WorkerInputs::CACHE
        } else {
            WorkerInputs::LOAD
        }
    }

    fn pick(
        &self,
        request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        let candidates = input.candidates();
        let loads = input
            .load()
            .ok_or_else(|| WorkerSelectionPolicyError::failed("load input unavailable"))?;
        if loads.len() != candidates.len() {
            return Err(WorkerSelectionPolicyError::failed(
                "load rows are not aligned with candidates",
            ));
        }
        let baseline = (0..candidates.len())
            .min_by(|&left, &right| order_rows(candidates, loads, left, right))
            .ok_or_else(|| WorkerSelectionPolicyError::failed("no eligible worker"))?;

        let Some(detector) = &self.detector else {
            return Ok(baseline);
        };
        // A preview or a selection that tracks no request must not advance the detector.
        if request.is_preview() || request.info().request_id().is_none() {
            return Ok(baseline);
        }
        detector.lock().decide(request, input, baseline)
    }
}
