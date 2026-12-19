// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::Instant;

use dynamo_router_protocol::worker::{WorkerCapacity, WorkerWithDpRank};

/// Pre-registered custom metric identifier avoiding string hashing on the hot path.
/// The id is an index into one pool's columns: it means nothing in another pool or process
/// and is never sent on a wire.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MetricId(pub(crate) u16);

impl MetricId {
    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Scalar custom engine metric sample with epoch-ms freshness timestamp.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetricSample {
    pub value: f64,
    /// When a router received the sample, in milliseconds since the Unix epoch on that router's
    /// clock: this router's for a worker stream, a peer router's for a replicated sample. Never
    /// later than this router's clock at the time the sample was stored.
    pub observed_at_ms: u64,
}

impl MetricSample {
    /// Whether the sample is at most `max_age_ms` old at `now_ms` on this router's clock.
    #[inline]
    pub const fn is_fresh(self, now_ms: u64, max_age_ms: u64) -> bool {
        self.observed_at_ms > 0 && now_ms.saturating_sub(self.observed_at_ms) <= max_age_ms
    }
}

/// Compact per-rank active load totals (24 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkerLoadTotals {
    pub active_requests: u64,
    pub active_prefill_tokens: u64,
    pub active_decode_blocks: u64,
}

/// Dense, cache-friendly column for one registered custom engine metric.
#[derive(Clone, Debug, PartialEq)]
pub struct MetricColumn {
    pub id: MetricId,
    pub name: Arc<str>,
    pub values: Vec<f64>,
    /// Epoch ms when each rank's sample was observed (`0` means absent).
    pub observed_at_ms: Vec<u64>,
}

impl MetricColumn {
    #[inline]
    pub fn get(&self, index: usize) -> Option<MetricSample> {
        let ts = *self.observed_at_ms.get(index)?;
        if ts == 0 {
            return None;
        }
        Some(MetricSample {
            value: self.values[index],
            observed_at_ms: ts,
        })
    }
}

/// Columnar (SoA) immutable snapshot of a worker pool.
///
/// Unchanged columns share their `Arc` across publishes (zero copy); unused
/// feeds stay `None` or empty (zero allocation).
#[derive(Clone, Debug)]
pub struct PoolSnapshot {
    pub sequence: u64,
    pub captured_at: Instant,
    pub captured_at_ms: u64,
    /// Sorted ascending by `(worker_id, dp_rank)` for O(log N) lookup.
    pub workers: Arc<[WorkerWithDpRank]>,
    pub capacities: Arc<[WorkerCapacity]>,
    pub loads: Option<Arc<[WorkerLoadTotals]>>,
    pub kv_used_blocks: Option<Arc<[Option<u64>]>>,
    /// Indexed by `MetricId::as_usize()`.
    pub custom_metrics: Arc<[Arc<MetricColumn>]>,
}

impl PoolSnapshot {
    pub fn empty(captured_at_ms: u64) -> Self {
        Self {
            sequence: 0,
            captured_at: Instant::now(),
            captured_at_ms,
            workers: Arc::from([]),
            capacities: Arc::from([]),
            loads: None,
            kv_used_blocks: None,
            custom_metrics: Arc::from([]),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.workers.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.workers.is_empty()
    }

    #[inline]
    pub fn worker_index(&self, worker: WorkerWithDpRank) -> Option<usize> {
        self.workers.binary_search(&worker).ok()
    }

    #[inline]
    pub fn get(&self, worker: WorkerWithDpRank) -> Option<WorkerStateView<'_>> {
        let index = self.worker_index(worker)?;
        Some(WorkerStateView {
            snapshot: self,
            index,
        })
    }

    #[inline]
    pub fn get_at(&self, index: usize) -> Option<WorkerStateView<'_>> {
        (index < self.workers.len()).then_some(WorkerStateView {
            snapshot: self,
            index,
        })
    }

    #[inline]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = WorkerStateView<'_>> + '_ {
        (0..self.workers.len()).map(|index| WorkerStateView {
            snapshot: self,
            index,
        })
    }

    #[inline]
    pub fn metric_column(&self, id: MetricId) -> Option<&MetricColumn> {
        self.custom_metrics.get(id.as_usize()).map(Arc::as_ref)
    }

    #[inline]
    pub fn metric_column_by_name(&self, name: &str) -> Option<&MetricColumn> {
        self.custom_metrics
            .iter()
            .find(|col| col.name.as_ref() == name)
            .map(Arc::as_ref)
    }

    #[inline]
    pub fn metric_value(&self, worker: WorkerWithDpRank, id: MetricId) -> Option<MetricSample> {
        let col = self.metric_column(id)?;
        let index = self.worker_index(worker)?;
        col.get(index)
    }

    #[inline]
    pub fn metric_value_by_name(
        &self,
        worker: WorkerWithDpRank,
        name: &str,
    ) -> Option<MetricSample> {
        let col = self.metric_column_by_name(name)?;
        let index = self.worker_index(worker)?;
        col.get(index)
    }
}

/// Lightweight 16-byte borrowed view of one worker rank inside a [`PoolSnapshot`].
#[derive(Clone, Copy, Debug)]
pub struct WorkerStateView<'a> {
    snapshot: &'a PoolSnapshot,
    index: usize,
}

impl<'a> WorkerStateView<'a> {
    #[inline]
    pub fn worker(self) -> WorkerWithDpRank {
        self.snapshot.workers[self.index]
    }

    #[inline]
    pub fn capacity(self) -> WorkerCapacity {
        self.snapshot.capacities[self.index]
    }

    #[inline]
    pub fn load(self) -> Option<WorkerLoadTotals> {
        self.snapshot
            .loads
            .as_deref()
            .and_then(|col| col.get(self.index).copied())
    }

    #[inline]
    pub fn kv_used_blocks(self) -> Option<u64> {
        self.snapshot
            .kv_used_blocks
            .as_deref()
            .and_then(|col| col.get(self.index).copied().flatten())
    }

    #[inline]
    pub fn metric(self, id: MetricId) -> Option<MetricSample> {
        self.snapshot.metric_column(id)?.get(self.index)
    }

    #[inline]
    pub fn metric_by_name(self, name: &str) -> Option<MetricSample> {
        self.snapshot.metric_column_by_name(name)?.get(self.index)
    }
}
