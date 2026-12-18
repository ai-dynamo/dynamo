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
    pub(crate) gpu_cached_tokens: usize,
}

impl PrefillRank<'_> {
    /// Raw worker registration taints.
    pub fn taints(&self) -> &HashSet<String> {
        self.taints
    }

    /// Active Prefill tokens estimated for this selection and the engine's advertised
    /// maximum tokens per step. Returns `None` if either value is unavailable.
    pub fn load(&self) -> Option<(usize, NonZeroU64)> {
        self.load
    }

    /// GPU prefix hit tokens estimated by the index for this request.
    pub fn gpu_cached_tokens(&self) -> usize {
        self.gpu_cached_tokens
    }
}

pub type PrefillRanks<'a> = FxHashMap<WorkerWithDpRank, PrefillRank<'a>>;

/// Available on the KV path for a picker declaring `WorkerInputs::PREFILL_RANKS`.
pub fn prefill_ranks<'a>(input: WorkerInputView<'a>) -> Option<&'a PrefillRanks<'a>> {
    input.prefill_ranks
}
