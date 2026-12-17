// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::Instant;

use dynamo_router_protocol::worker::{WorkerCapacity, WorkerWithDpRank};
use serde::{Deserialize, Serialize};

/// Pre-registered custom metric identifier avoiding string hashing on the hot path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MetricId(pub(crate) u16);

impl MetricId {
    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Scalar custom engine metric sample with epoch-ms freshness timestamp.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MetricSample {
    pub value: f64,
    pub observed_at_ms: u64,
}

impl MetricSample {
    #[inline]
    pub const fn is_fresh(self, now_ms: u64, max_age_ms: u64) -> bool {
        self.observed_at_ms > 0 && now_ms.saturating_sub(self.observed_at_ms) <= max_age_ms
    }
}

/// Compact per-rank active load totals (24 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerLoadTotals {
    pub active_requests: u64,
    pub active_prefill_tokens: u64,
    pub active_decode_blocks: u64,
}

/// Frontend-level request queue gauges.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelLoadRow {
    pub waiting_for_first_token: u64,
    pub generating: u64,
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
    pub resident_blocks: Option<Arc<[Option<u64>]>>,
    pub cache_owner_blocks: Option<Arc<[Option<u64>]>>,
    pub kv_used_blocks: Option<Arc<[Option<u64>]>>,
    /// Indexed by `MetricId::as_usize()`.
    pub custom_metrics: Arc<[Arc<MetricColumn>]>,
    pub model_load: Option<ModelLoadRow>,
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
            resident_blocks: None,
            cache_owner_blocks: None,
            kv_used_blocks: None,
            custom_metrics: Arc::from([]),
            model_load: None,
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

    /// Convert to a serializable wire snapshot (e.g. for Redis mirroring or external controllers).
    pub fn to_wire(&self) -> PoolSnapshotWire {
        PoolSnapshotWire {
            sequence: self.sequence,
            captured_at_ms: self.captured_at_ms,
            workers: self.workers.to_vec(),
            capacities: self
                .capacities
                .iter()
                .map(|c| WorkerCapacityWire {
                    max_num_batched_tokens: c.max_num_batched_tokens(),
                    total_kv_blocks: c.total_kv_blocks(),
                    max_num_seqs: c.max_num_seqs(),
                })
                .collect(),
            loads: self.loads.as_deref().map(<[WorkerLoadTotals]>::to_vec),
            resident_blocks: self.resident_blocks.as_deref().map(<[Option<u64>]>::to_vec),
            cache_owner_blocks: self
                .cache_owner_blocks
                .as_deref()
                .map(<[Option<u64>]>::to_vec),
            kv_used_blocks: self.kv_used_blocks.as_deref().map(<[Option<u64>]>::to_vec),
            custom_metrics: self
                .custom_metrics
                .iter()
                .map(|c| MetricColumnWire {
                    name: c.name.to_string(),
                    values: c.values.clone(),
                    observed_at_ms: c.observed_at_ms.clone(),
                })
                .collect(),
            model_load: self.model_load,
        }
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
    pub fn resident_blocks(self) -> Option<u64> {
        self.snapshot
            .resident_blocks
            .as_deref()
            .and_then(|col| col.get(self.index).copied().flatten())
    }

    #[inline]
    pub fn cache_owner_blocks(self) -> Option<u64> {
        self.snapshot
            .cache_owner_blocks
            .as_deref()
            .and_then(|col| col.get(self.index).copied().flatten())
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MetricColumnWire {
    pub name: String,
    pub values: Vec<f64>,
    pub observed_at_ms: Vec<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerCapacityWire {
    pub max_num_batched_tokens: Option<u64>,
    pub total_kv_blocks: Option<u64>,
    pub max_num_seqs: Option<u64>,
}

/// Process-portable serializable projection of [`PoolSnapshot`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PoolSnapshotWire {
    pub sequence: u64,
    pub captured_at_ms: u64,
    pub workers: Vec<WorkerWithDpRank>,
    pub capacities: Vec<WorkerCapacityWire>,
    pub loads: Option<Vec<WorkerLoadTotals>>,
    pub resident_blocks: Option<Vec<Option<u64>>>,
    pub cache_owner_blocks: Option<Vec<Option<u64>>>,
    pub kv_used_blocks: Option<Vec<Option<u64>>>,
    pub custom_metrics: Vec<MetricColumnWire>,
    pub model_load: Option<ModelLoadRow>,
}
