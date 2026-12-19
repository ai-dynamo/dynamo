// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental pool-state and custom worker-metric access backed by `dynamo-router-data-layer`.
//!
//! - Request-path filters, scorers, and pickers declare [`WORKER_METRICS`] and read per-worker
//!   custom metrics from the host's lent [`PoolSnapshot`] without expanding `CandidateData`.
//! - Background control loops call [`PoolStateContext::pool_state`] on
//!   [`WorkerSelectionPolicyContext`] at factory creation to obtain a
//!   [`PoolStateHandle`] streaming whole-pool snapshots (`latest()` / `changed().await`).

pub use dynamo_router_data_layer::{
    MAX_CUSTOM_METRICS, MetricColumn, MetricId, MetricRegistryFull, MetricSample, PoolSnapshot,
    PoolStateClosed, PoolStateHandle, WorkerLoadTotals, WorkerStateView,
};

use crate::{WorkerCandidate, WorkerInputView, WorkerInputs, WorkerSelectionPolicyContext};

/// Request worker-level custom and engine metrics from the host's lent [`PoolSnapshot`].
pub const WORKER_METRICS: WorkerInputs = WorkerInputs::WORKER_METRICS;

mod sealed {
    pub trait Sealed {}
}

/// Reads a candidate's custom metrics in a filter or scorer.
pub trait WorkerMetrics: sealed::Sealed {
    fn worker_metric(self, id: MetricId) -> Option<MetricSample>;
    fn worker_metric_by_name(self, name: &str) -> Option<MetricSample>;
}

impl sealed::Sealed for WorkerCandidate<'_> {}

impl WorkerMetrics for WorkerCandidate<'_> {
    #[inline]
    fn worker_metric(self, id: MetricId) -> Option<MetricSample> {
        self.worker_metric_sample(id)
    }

    #[inline]
    fn worker_metric_by_name(self, name: &str) -> Option<MetricSample> {
        self.worker_metric_sample_by_name(name)
    }
}

/// Reads custom metrics by candidate row in a picker.
pub trait WorkerMetricsByRow: sealed::Sealed {
    fn worker_metric(self, row: usize, id: MetricId) -> Option<MetricSample>;
    fn worker_metric_by_name(self, row: usize, name: &str) -> Option<MetricSample>;
}

impl sealed::Sealed for WorkerInputView<'_> {}

impl WorkerMetricsByRow for WorkerInputView<'_> {
    #[inline]
    fn worker_metric(self, row: usize, id: MetricId) -> Option<MetricSample> {
        self.worker_metric_sample(row, id)
    }

    #[inline]
    fn worker_metric_by_name(self, row: usize, name: &str) -> Option<MetricSample> {
        self.worker_metric_sample_by_name(row, name)
    }
}

/// Takes the partition's [`PoolStateHandle`] from [`WorkerSelectionPolicyContext`].
pub trait PoolStateContext: sealed::Sealed {
    /// A handle to the partition's pool state, or `None` when the host lends none (a context a
    /// test built with `WorkerSelectionPolicyContext::new`, for example). Call it in the policy
    /// factory: taking a handle is what makes the host sample worker loads into the snapshots.
    fn pool_state(&self) -> Option<PoolStateHandle>;
}

impl sealed::Sealed for WorkerSelectionPolicyContext<'_> {}

impl PoolStateContext for WorkerSelectionPolicyContext<'_> {
    #[inline]
    fn pool_state(&self) -> Option<PoolStateHandle> {
        self.pool_state.map(crate::host::PoolStateLink::take_handle)
    }
}
