// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Keyed engine-reported scalar metrics (for example, `"estimated_finish_ms"`), read on demand by
//! a hosted worker picker.
//!
//! Declare [`WORKER_METRICS`] and import [`WorkerMetricsByRow`] to read a candidate's metric by
//! name. Reads are lock-free and return `None` when the picker did not declare [`WORKER_METRICS`],
//! when the host has no metric under `key` for that worker, or for an out-of-range row.

use crate::{WorkerInputView, WorkerInputs};

/// Request keyed engine-reported worker metrics during the picker callback.
pub const WORKER_METRICS: WorkerInputs = WorkerInputs::WORKER_METRICS;

mod sealed {
    pub trait Sealed {}
}

/// Reads a candidate's named scalar metric without allocating or blocking.
pub trait WorkerMetricsByRow: sealed::Sealed {
    /// Read the engine-reported metric named `key` for candidate `row`, or `None` when absent.
    fn worker_metric(self, row: usize, key: &str) -> Option<u64>;
}

impl sealed::Sealed for WorkerInputView<'_> {}

impl WorkerMetricsByRow for WorkerInputView<'_> {
    fn worker_metric(self, row: usize, key: &str) -> Option<u64> {
        self.worker_metric_for_row(row, key)
    }
}
