// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `random`: a uniform random worker.

#[cfg(not(feature = "rattle"))]
use super::ThreadRandom;
use super::{Samples, no_candidates};
use dynamo_kv_router::plugins::worker_selection::*;

/// A uniform random worker.
pub const RANDOM: &str = "random";

pub(super) struct RandomPicker;

impl WorkerPicker for RandomPicker {
    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        #[cfg(feature = "rattle")]
        let row = super::rattle::row_of(fastrand::u64(..), input.len());
        #[cfg(not(feature = "rattle"))]
        let row = random(input.len(), &mut ThreadRandom);
        row.ok_or_else(no_candidates)
    }
}

/// One uniform draw.
#[cfg_attr(feature = "rattle", allow(dead_code))]
#[inline]
pub(super) fn random(len: usize, samples: &mut impl Samples) -> Option<usize> {
    (len > 0).then(|| samples.index(len))
}
