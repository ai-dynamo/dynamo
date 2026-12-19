// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The column vocabulary stages share: which optional worker-signal groups a component
//! declares, and the static facts about a rank every column carries. Worker selection
//! builds its candidate rows from these; admission's classifier reads workers through them.

use std::ops::BitOr;

use crate::worker::{WorkerCapacity, WorkerWithDpRank};

/// Optional worker-signal groups a stage component declares: a classifier, filter, scorer,
/// or picker asks for the columns it reads, and the kernel builds rows with exactly those.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkerInputs(u16);

impl WorkerInputs {
    /// Request no optional worker inputs.
    pub const NONE: Self = Self(0);
    /// Request worker KV-cache overlaps and shared-cache lookup results.
    pub const CACHE: Self = Self(1 << 0);
    /// Request active-load inputs.
    pub const LOAD: Self = Self(1 << 1);
    /// Request preferred-taint routing metadata.
    pub const PREFERRED_TAINT: Self = Self(1 << 2);
    /// Request per-rank counts of the blocks the router's indexer holds, and the block count of
    /// each rank's attached cache owner (KVCR instance). Experimental: plugins read them through
    /// the worker-selection stage's `experimental::resident_blocks` module, and the host rejects
    /// a policy that declares it without [`Self::CACHE`], because the counts come from the
    /// indexer that `CACHE` starts.
    pub const RESIDENT_BLOCKS: Self = Self(1 << 3);
    /// Request live frontend-local decode progress in a picker. Experimental: plugins read
    /// it through `experimental::decode_progress`; the host collects it when declared.
    pub const DECODE_PROGRESS: Self = Self(1 << 4);
    /// Request each row's active request count, read through the worker-selection stage's
    /// `WorkerInputView::active_requests`. Picker only: filters and scorers that declare it
    /// receive nothing.
    pub const ACTIVE_REQUESTS: Self = Self(1 << 5);
    /// Request each worker's KV copy offer: the prefix it could copy from another worker or
    /// cache owner.
    ///
    /// Which plugin kinds receive each group:
    ///
    /// | Group | Filters | Scorers | Pickers | Hint policies |
    /// | --- | --- | --- | --- | --- |
    /// | `CACHE`, `LOAD`, `PREFERRED_TAINT` | Yes | Yes | Yes | Rejected |
    /// | `ACTIVE_REQUESTS` | No | No | Yes | Rejected |
    /// | `WORKER_METRICS` | Yes | Yes | Yes | Rejected |
    /// | `KV_COPY` | No | Yes | No | The booked worker's copy source |
    ///
    /// A scorer that reads it commits the selected worker to its offer: the copy becomes the
    /// booking's committed copy, which the role's `Commitments::KV_COPY` hint policy sends.
    pub const KV_COPY: Self = Self(1 << 6);
    /// A picker that reads `WorkerInputView::device` declares this, so that a host that supplies
    /// no devices rejects the policy at startup. Only `PushRouter`'s hosted path supplies them;
    /// the KV path rejects any policy that declares it.
    #[doc(hidden)]
    pub const DEVICE: Self = Self(1 << 7);
    /// Request each worker's custom metric samples, read from the pool snapshot the host lends
    /// to a selection. Experimental: plugins read them through the worker-selection stage's
    /// `experimental::pool_state` module. Rows carry custom metrics only: sampled loads and
    /// engine-reported used KV blocks are not row inputs, and a policy reads those from the
    /// pool-state handle its factory takes.
    pub const WORKER_METRICS: Self = Self(1 << 8);

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Whether a policy reads the KV index: its overlaps (`CACHE`) or the
    /// prefixes workers could copy (`KV_COPY`). Each component still reads
    /// only the inputs it declares.
    #[inline]
    pub const fn reads_kv_index(self) -> bool {
        self.contains(Self::CACHE) || self.contains(Self::KV_COPY)
    }

    /// The groups in `self` that are not in `other`.
    #[inline]
    pub fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

impl BitOr for WorkerInputs {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

/// Static facts about one worker rank: its identity and the capacity its runtime config
/// advertises. Every component can read it without declaring an input group. It changes
/// only when the worker registers again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerInfo {
    worker: WorkerWithDpRank,
    capacity: WorkerCapacity,
}

impl WorkerInfo {
    #[inline]
    pub fn new(worker: WorkerWithDpRank, capacity: WorkerCapacity) -> Self {
        Self { worker, capacity }
    }

    /// Worker ID and data-parallel rank.
    #[inline]
    pub fn worker(&self) -> WorkerWithDpRank {
        self.worker
    }

    /// Prefill tokens the rank batches per engine step, when reported.
    #[inline]
    pub fn max_num_batched_tokens(&self) -> Option<u64> {
        self.capacity.max_num_batched_tokens()
    }

    /// Total KV blocks the worker advertises for this rank, when reported: capacity, not free
    /// blocks. Some adapters derive it from aggregate data (vLLM data parallelism publishes
    /// the process total divided by the rank count), so treat it as approximate.
    #[inline]
    pub fn total_kv_blocks(&self) -> Option<u64> {
        self.capacity.total_kv_blocks()
    }

    /// Maximum concurrent sequences the worker advertises for this rank, when
    /// reported: capacity, not free slots.
    #[inline]
    pub fn max_num_seqs(&self) -> Option<u64> {
        self.capacity.max_num_seqs()
    }

    /// Advertised capacity values, as a fullness check takes them.
    #[inline]
    pub fn capacity(&self) -> WorkerCapacity {
        self.capacity
    }
}
