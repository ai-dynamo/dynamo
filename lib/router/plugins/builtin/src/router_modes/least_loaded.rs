// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `least-loaded`: the worker with the fewest active requests.

#[cfg(not(feature = "rattle"))]
use super::ThreadRandom;
use super::{Samples, active_requests, no_candidates};
use dynamo_kv_router::plugins::worker_selection::*;

/// The worker with the fewest active requests, ties broken at random.
pub const LEAST_LOADED: &str = "least-loaded";

pub(super) struct LeastLoadedPicker;

impl WorkerPicker for LeastLoadedPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::ACTIVE_REQUESTS
    }

    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        #[cfg(feature = "rattle")]
        let row = super::rattle::least_loaded(input.len(), active_requests(input));
        #[cfg(not(feature = "rattle"))]
        let row = least_loaded(input.len(), active_requests(input), &mut ThreadRandom);
        row.ok_or_else(no_candidates)
    }
}

/// The lowest load, with ties broken uniformly by reservoir sampling. Reads every load once.
#[cfg_attr(feature = "rattle", allow(dead_code))]
#[inline]
pub(super) fn least_loaded(
    len: usize,
    load: impl Fn(usize) -> u64,
    samples: &mut impl Samples,
) -> Option<usize> {
    let mut best = None;
    let mut best_load = u64::MAX;
    let mut ties = 0usize;
    for index in 0..len {
        let candidate_load = load(index);
        if candidate_load < best_load {
            best = Some(index);
            best_load = candidate_load;
            ties = 1;
        } else if candidate_load == best_load {
            ties += 1;
            if samples.index(ties) == 0 {
                best = Some(index);
            }
        }
    }
    best
}
