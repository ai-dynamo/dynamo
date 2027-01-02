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

    /// The scheduler's projected active Prefill tokens for this selection and
    /// the engine's advertised maximum tokens per step. The projection can lag
    /// actual engine load. Returns `None` if the picker did not declare `LOAD`
    /// or if either value is unavailable.
    pub fn load(&self) -> Option<(usize, NonZeroU64)> {
        self.load
    }

    /// Estimated GPU prefix-hit tokens from the request's overlap lookup. The
    /// lookup can lag changes in the GPU cache, especially while a request waits
    /// in the queue. The lookup applies any prompt-length limit. The conversion
    /// multiplies full device blocks by the block size and saturates at `usize::MAX`.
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
