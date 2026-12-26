// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental pool-state and custom worker-metric access backed by `dynamo-router-data-layer`.
//!
//! - Request-path filters, scorers, and pickers declare [`WORKER_METRICS`] and read per-worker
//!   custom metrics from the host's lent [`PoolSnapshot`] without expanding `CandidateData`.
//!   The policy factory resolves each metric's id with [`PoolStateContext::worker_metric_id`].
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
    /// The sample this worker last reported for metric `id`, from the snapshot the host lent
    /// to this selection. `None` when this component did not declare [`WORKER_METRICS`], the
    /// host feeds no metrics, or the worker has reported none; a sample has no expiry, so check
    /// [`MetricSample::is_fresh`] where age matters.
    ///
    /// Resolve `id` once, in the policy factory, with [`PoolStateContext::worker_metric_id`].
    /// A scorer's read is an index into the column; a filter's searches the snapshot for its
    /// one worker.
    fn worker_metric(self, id: MetricId) -> Option<MetricSample>;
}

impl sealed::Sealed for WorkerCandidate<'_> {}

impl WorkerMetrics for WorkerCandidate<'_> {
    #[inline]
    fn worker_metric(self, id: MetricId) -> Option<MetricSample> {
        self.worker_metric_sample(id)
    }
}

/// Reads custom metrics by candidate row in a picker.
pub trait WorkerMetricsByRow: sealed::Sealed {
    /// [`WorkerMetrics::worker_metric`] for the candidate at `row`; `None` also for a row out
    /// of range.
    fn worker_metric(self, row: usize, id: MetricId) -> Option<MetricSample>;
}

impl sealed::Sealed for WorkerInputView<'_> {}

impl WorkerMetricsByRow for WorkerInputView<'_> {
    #[inline]
    fn worker_metric(self, row: usize, id: MetricId) -> Option<MetricSample> {
        self.worker_metric_sample(row, id)
    }
}

/// Takes the partition's [`PoolStateHandle`] from [`WorkerSelectionPolicyContext`].
pub trait PoolStateContext: sealed::Sealed {
    /// A handle to the partition's pool state, or `None` when the host lends none (a context a
    /// test built with `WorkerSelectionPolicyContext::new`, for example). Call it in the policy
    /// factory: taking a handle is what makes the host sample worker loads into the snapshots.
    fn pool_state(&self) -> Option<PoolStateHandle>;

    /// The id of the custom metric `name` in this partition's pool, for reading it from
    /// candidate rows. The name is registered on first use, so a policy can be built before any
    /// worker has reported the metric. `None` when the host lends no pool state; `Err` when the
    /// pool already holds [`MAX_CUSTOM_METRICS`] names.
    ///
    /// Unlike [`Self::pool_state`] this takes no handle, so a policy that only reads metrics
    /// from rows does not make the host sample worker loads.
    fn worker_metric_id(&self, name: &str) -> Option<Result<MetricId, MetricRegistryFull>>;
}

impl sealed::Sealed for WorkerSelectionPolicyContext<'_> {}

impl PoolStateContext for WorkerSelectionPolicyContext<'_> {
    #[inline]
    fn pool_state(&self) -> Option<PoolStateHandle> {
        self.pool_state.map(crate::host::PoolStateLink::take_handle)
    }

    #[inline]
    fn worker_metric_id(&self, name: &str) -> Option<Result<MetricId, MetricRegistryFull>> {
        self.pool_state.map(|link| link.metric_id(name))
    }
}
