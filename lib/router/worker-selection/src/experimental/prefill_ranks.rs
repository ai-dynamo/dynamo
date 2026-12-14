// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};

use dynamo_router_protocol::worker::WorkerWithDpRank;

use crate::WorkerInputView;

/// Read-only facts about a compatible rank at selection time, including ranks
/// the picker cannot select due to transient overload.
pub struct PrefillRank<'a> {
    pub(crate) taints: &'a HashSet<String>,
    pub(crate) token_budget: Option<u64>,
    pub(crate) active_prefill_tokens: Option<usize>,
    pub(crate) gpu_cached_tokens: usize,
}

impl PrefillRank<'_> {
    /// Raw worker registration taints.
    pub fn taints(&self) -> &HashSet<String> {
        self.taints
    }

    /// Maximum tokens per engine step, when the engine reports it.
    pub fn token_budget(&self) -> Option<u64> {
        self.token_budget
    }

    /// Router-estimated active Prefill tokens, or None when load is unavailable.
    pub fn active_prefill_tokens(&self) -> Option<usize> {
        self.active_prefill_tokens
    }

    /// GPU prefix hit tokens estimated by the index for this request.
    pub fn gpu_cached_tokens(&self) -> usize {
        self.gpu_cached_tokens
    }
}

pub type PrefillRanks<'a> = HashMap<WorkerWithDpRank, PrefillRank<'a>>;

/// Available on the KV path for a picker declaring `WorkerInputs::PREFILL_RANKS`.
pub fn prefill_ranks<'a>(input: WorkerInputView<'a>) -> Option<&'a PrefillRanks<'a>> {
    input.prefill_ranks
}
