// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashSet, num::NonZeroU64};

use dynamo_router_protocol::worker::WorkerWithDpRank;
use rustc_hash::FxHashMap;

use crate::WorkerInputView;

/// Read-only facts about a compatible rank at selection time, including ranks
/// the picker cannot select due to transient overload.
pub struct PrefillRank<'a> {
    pub(crate) taints: &'a HashSet<String>,
    pub(crate) load: Option<(usize, NonZeroU64)>,
    pub(crate) gpu_cached_tokens: Option<usize>,
}

impl PrefillRank<'_> {
    /// Raw worker registration taints.
    pub fn taints(&self) -> &HashSet<String> {
        self.taints
    }

    /// Active Prefill tokens estimated for this selection and the engine's advertised
    /// maximum tokens per step. Returns `None` if the picker did not declare
    /// `LOAD` or if either value is unavailable.
    pub fn load(&self) -> Option<(usize, NonZeroU64)> {
        self.load
    }

    /// Estimated GPU prefix-hit tokens from full cache blocks for this request.
    /// Returns `None` without `CACHE`. `Some(0)` means the router has no GPU
    /// prefix match for this request, including when cache matching is skipped.
    pub fn gpu_cached_tokens(&self) -> Option<usize> {
        self.gpu_cached_tokens
    }
}

pub type PrefillRanks<'a> = FxHashMap<WorkerWithDpRank, PrefillRank<'a>>;

/// Snapshot of compatible ranks for the current KV selection call. Available to
/// a picker declaring `WorkerInputs::PREFILL_RANKS`. The kernel calls the picker
/// only when the post-filter candidate table has a row to select.
pub fn prefill_ranks<'a>(input: WorkerInputView<'a>) -> Option<&'a PrefillRanks<'a>> {
    input.prefill_ranks
}
