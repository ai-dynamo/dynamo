// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker and rank identities, and the capacity a worker advertises about itself.

use std::num::NonZeroU64;

use serde::{Deserialize, Serialize};

/// A worker identifier.
pub type WorkerId = u64;

/// A data parallel rank identifier.
pub type DpRank = u32;

/// A worker identifier combined with its data parallel rank.
/// Used for routing decisions in data parallel setups.
/// dp_rank = 0 indicates either DP not enabled or the first rank.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct WorkerWithDpRank {
    pub worker_id: WorkerId,
    pub dp_rank: DpRank,
}

impl WorkerWithDpRank {
    pub fn new(worker_id: WorkerId, dp_rank: DpRank) -> Self {
        Self { worker_id, dp_rank }
    }

    pub fn from_worker_id(worker_id: WorkerId) -> Self {
        Self {
            worker_id,
            dp_rank: 0,
        }
    }
}

/// Prefill budget assumed for a rank that does not report `max_num_batched_tokens`. Large
/// enough that a fractional prefill threshold never fires on an unreported budget.
pub const DEFAULT_MAX_BATCHED_TOKENS: u64 = 10_000_000;

/// Advertised capacity of one worker rank, from its runtime config. It changes only when
/// the worker registers again, so hosts serve it from cached discovery state, not per request.
/// The values cross the process boundary in the worker's runtime config, and the slot
/// tracker, worker selection, and admission all name the type, so it lives in the wire crate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WorkerCapacity {
    // Every field is a `NonZeroU64` (zero means unreported), so the four optional capacities
    // fit in 32 bytes instead of 64: classifier rows copy one `WorkerCapacity` per rank.
    max_num_batched_tokens: Option<NonZeroU64>,
    total_kv_blocks: Option<NonZeroU64>,
    max_num_seqs: Option<NonZeroU64>,
    cache_owner_capacity_blocks: Option<NonZeroU64>,
}

const _: () = assert!(std::mem::size_of::<WorkerCapacity>() == 32);

impl WorkerCapacity {
    /// A reported zero means unreported. vLLM registers `total_kv_blocks = 0` as a placeholder
    /// under the Ray data-parallel backend, and a zero budget would mark every rank full.
    pub fn new(max_num_batched_tokens: Option<u64>, total_kv_blocks: Option<u64>) -> Self {
        Self {
            max_num_batched_tokens: max_num_batched_tokens.and_then(NonZeroU64::new),
            total_kv_blocks: total_kv_blocks.and_then(NonZeroU64::new),
            max_num_seqs: None,
            cache_owner_capacity_blocks: None,
        }
    }

    /// Set the maximum concurrent sequences (requests) advertised for this rank; a reported zero
    /// means unreported.
    pub fn with_max_num_seqs(mut self, max_num_seqs: Option<u64>) -> Self {
        self.max_num_seqs = max_num_seqs.and_then(NonZeroU64::new);
        self
    }

    /// Set the host-pinned capacity of the cache owner (KVCR instance) attached to the rank;
    /// a reported zero means unreported.
    pub fn with_cache_owner_capacity_blocks(mut self, blocks: Option<u64>) -> Self {
        self.cache_owner_capacity_blocks = blocks.and_then(NonZeroU64::new);
        self
    }

    /// Prefill tokens the rank batches per engine step, when reported.
    pub fn max_num_batched_tokens(self) -> Option<u64> {
        self.max_num_batched_tokens.map(NonZeroU64::get)
    }

    /// Total KV blocks the worker advertises for this rank, when reported: capacity, not free
    /// blocks. Some adapters derive it from aggregate data (vLLM data parallelism publishes
    /// the process total divided by the rank count), so treat it as approximate.
    pub fn total_kv_blocks(self) -> Option<u64> {
        self.total_kv_blocks.map(NonZeroU64::get)
    }

    /// Maximum concurrent sequences (requests) the worker advertises for this rank, when
    /// reported: capacity, not free slots.
    pub fn max_num_seqs(self) -> Option<u64> {
        self.max_num_seqs.map(NonZeroU64::get)
    }

    /// Host-pinned capacity, in KV blocks, of the cache owner (KVCR instance) attached to
    /// this rank, when the worker advertises it. Experimental: plugins read it through the
    /// worker-selection stage's `experimental::resident_blocks` module, so it is left out of
    /// this type's documented surface.
    #[doc(hidden)]
    pub fn cache_owner_capacity_blocks(self) -> Option<u64> {
        self.cache_owner_capacity_blocks.map(NonZeroU64::get)
    }

    /// The budget fractional prefill thresholds are taken of: `max_num_batched_tokens`, or
    /// [`DEFAULT_MAX_BATCHED_TOKENS`] when the rank does not report it.
    pub fn prefill_budget(self) -> u64 {
        self.max_num_batched_tokens()
            .unwrap_or(DEFAULT_MAX_BATCHED_TOKENS)
    }
}
