// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::Instant;

use dynamo_router_protocol::worker::{WorkerCapacity, WorkerWithDpRank};
use rustc_hash::FxHashMap;

/// Each rank's row in a snapshot. Built when the worker set changes and shared by every
/// snapshot of that worker set.
pub(crate) type WorkerRows = FxHashMap<WorkerWithDpRank, u32>;

/// Pre-registered custom metric identifier avoiding string hashing on the hot path.
///
/// The id is an index into one pool's columns: it means nothing in another pool or process
/// and is never sent on a wire.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MetricId(pub(crate) u16);

impl MetricId {
    #[inline]
    pub(crate) const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// One custom metric sample for one worker rank: the last value a worker reported for the
/// metric, with the time a router received it.
///
/// A sample has no expiry. It stays until the worker reports the metric again or the rank
/// leaves the pool, so a reader that needs a recent value checks [`Self::is_fresh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetricSample {
    pub(crate) value: f64,
    pub(crate) observed_at_ms: u64,
}

impl MetricSample {
    /// The reported value, in the unit the worker defines for the metric. Always finite.
    #[inline]
    pub const fn value(self) -> f64 {
        self.value
    }

    /// When a router received the sample, in milliseconds since the Unix epoch on that router's
    /// clock: this router's for a worker stream, a peer router's for a replicated sample. Never
    /// later than this router's clock at the time the sample was stored.
    #[inline]
    pub const fn observed_at_ms(self) -> u64 {
        self.observed_at_ms
    }

    /// Whether the sample is at most `max_age_ms` old at `now_ms` on this router's clock.
    #[inline]
    pub const fn is_fresh(self, now_ms: u64, max_age_ms: u64) -> bool {
        self.observed_at_ms > 0 && now_ms.saturating_sub(self.observed_at_ms) <= max_age_ms
    }
}

/// One rank's active load as this frontend projects it from the requests it booked itself: the
/// work of other frontends is not in it. The host samples it on a timer (every 100 ms in the
/// scheduler), so a value is up to one sampling interval old, and it is a pool-level reading,
/// not the per-request projection the `LOAD` input group gives a scorer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkerLoadTotals {
    pub(crate) active_requests: u64,
    pub(crate) active_prefill_tokens: u64,
    pub(crate) active_decode_blocks: u64,
}

impl WorkerLoadTotals {
    /// Built by the host that samples the load.
    pub const fn new(
        active_requests: u64,
        active_prefill_tokens: u64,
        active_decode_blocks: u64,
    ) -> Self {
        Self {
            active_requests,
            active_prefill_tokens,
            active_decode_blocks,
        }
    }

    /// Requests this frontend booked on the rank and has not released.
    #[inline]
    pub const fn active_requests(self) -> u64 {
        self.active_requests
    }

    /// Prompt tokens of the booked requests that are still in prefill. The frontend decays a
    /// request's remaining prefill with elapsed time, so the value is an estimate as of the
    /// sample, and it changes between samples while a prefill runs.
    #[inline]
    pub const fn active_prefill_tokens(self) -> u64 {
        self.active_prefill_tokens
    }

    /// KV blocks the booked requests hold while they decode, as the frontend counts them.
    #[inline]
    pub const fn active_decode_blocks(self) -> u64 {
        self.active_decode_blocks
    }
}

/// Ranks per chunk of a metric column. A publish copies only the chunks a sample touched and
/// shares the rest with the previous snapshot, so one sample costs one chunk (2 KiB) and the
/// column's chunk list, not 16 bytes for every rank in the pool.
/// Smaller chunks copy less but lengthen the list each publish clones; 128 measured fastest
/// for pools of 2,048 and 4,096 ranks.
pub(crate) const CHUNK_RANKS: usize = 128;

/// The cells of up to [`CHUNK_RANKS`] consecutive ranks of one metric.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MetricChunk {
    pub(crate) values: [f64; CHUNK_RANKS],
    /// Epoch ms when each rank's sample was observed (`0` means absent).
    pub(crate) observed_at_ms: [u64; CHUNK_RANKS],
}

impl MetricChunk {
    /// Copy chunk number `chunk` out of a column's flat cells.
    pub(crate) fn copy_of(values: &[f64], observed_at_ms: &[u64], chunk: usize) -> Self {
        let start = chunk * CHUNK_RANKS;
        let end = values.len().min(start + CHUNK_RANKS);
        let mut copy = Self {
            values: [0.0; CHUNK_RANKS],
            observed_at_ms: [0; CHUNK_RANKS],
        };
        copy.values[..end - start].copy_from_slice(&values[start..end]);
        copy.observed_at_ms[..end - start].copy_from_slice(&observed_at_ms[start..end]);
        copy
    }
}

/// One registered custom metric: a cell per worker rank, in the snapshot's rank order.
#[derive(Clone, Debug, PartialEq)]
pub struct MetricColumn {
    pub(crate) id: MetricId,
    pub(crate) name: Arc<str>,
    /// Number of ranks.
    pub(crate) len: usize,
    /// The cells, [`CHUNK_RANKS`] ranks to a chunk.
    pub(crate) chunks: Vec<Arc<MetricChunk>>,
}

impl MetricColumn {
    /// The id the metric has in this pool.
    #[inline]
    pub fn id(&self) -> MetricId {
        self.id
    }

    /// The name the metric was registered with.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The sample of the rank at `index` in the snapshot's rank order. `None` when the rank has
    /// reported no sample for this metric or `index` is out of range.
    #[inline]
    pub fn get(&self, index: usize) -> Option<MetricSample> {
        if index >= self.len {
            return None;
        }
        let chunk = self.chunks.get(index / CHUNK_RANKS)?;
        let slot = index % CHUNK_RANKS;
        let observed_at_ms = chunk.observed_at_ms[slot];
        if observed_at_ms == 0 {
            return None;
        }
        Some(MetricSample {
            value: chunk.values[slot],
            observed_at_ms,
        })
    }
}

/// Columnar (SoA) immutable snapshot of one worker pool: every registered rank of one routing
/// partition, with its advertised capacity and, when a host feeds them, its sampled load, its
/// engine-reported used KV blocks and its custom metrics.
///
/// A snapshot never changes. A newer one replaces it when the worker set, a load sample or a
/// metric changes; hold a snapshot for one read pass and take the latest for the next.
/// Unchanged columns share their `Arc` across publishes (zero copy); unused feeds stay `None`
/// or empty (zero allocation).
#[derive(Clone, Debug)]
pub struct PoolSnapshot {
    pub(crate) sequence: u64,
    pub(crate) captured_at: Instant,
    pub(crate) captured_at_ms: u64,
    /// Sorted ascending by `(worker_id, dp_rank)`.
    pub(crate) workers: Arc<[WorkerWithDpRank]>,
    /// The row of each rank in `workers`, so finding a rank is one probe: a selection finds
    /// every candidate's row, in whatever order the candidates come.
    pub(crate) rows: Arc<WorkerRows>,
    pub(crate) capacities: Arc<[WorkerCapacity]>,
    pub(crate) loads: Option<Arc<[WorkerLoadTotals]>>,
    pub(crate) kv_used_blocks: Option<Arc<[Option<u64>]>>,
    /// Indexed by `MetricId::as_usize()`.
    pub(crate) custom_metrics: Arc<[Arc<MetricColumn>]>,
}

impl PoolSnapshot {
    pub(crate) fn empty(captured_at_ms: u64) -> Self {
        Self {
            sequence: 0,
            captured_at: Instant::now(),
            captured_at_ms,
            workers: Arc::from([]),
            rows: Arc::default(),
            capacities: Arc::from([]),
            loads: None,
            kv_used_blocks: None,
            custom_metrics: Arc::from([]),
        }
    }

    /// The pool's publish counter: `0` for the empty snapshot a pool starts with, then one
    /// more for each published snapshot. It never goes backwards for one pool.
    #[inline]
    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    /// When the snapshot was built, on this process's monotonic clock.
    #[inline]
    pub fn captured_at(&self) -> Instant {
        self.captured_at
    }

    /// When the snapshot was built, in milliseconds since the Unix epoch on this router's
    /// clock. Compare it with [`MetricSample::observed_at_ms`] to age a sample.
    #[inline]
    pub fn captured_at_ms(&self) -> u64 {
        self.captured_at_ms
    }

    /// The registered ranks, sorted ascending by `(worker_id, dp_rank)`. A draining or
    /// overloaded rank is still listed: eligibility is the host's, not the snapshot's.
    #[inline]
    pub fn workers(&self) -> &[WorkerWithDpRank] {
        &self.workers
    }

    /// Number of registered ranks.
    #[inline]
    pub fn len(&self) -> usize {
        self.workers.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.workers.is_empty()
    }

    /// The position of `worker` in [`Self::workers`], or `None` when the rank is not registered.
    #[inline]
    pub fn worker_index(&self, worker: WorkerWithDpRank) -> Option<usize> {
        self.rows.get(&worker).map(|&row| row as usize)
    }

    /// One rank's row, or `None` when the rank is not registered.
    #[inline]
    pub fn get(&self, worker: WorkerWithDpRank) -> Option<WorkerStateView<'_>> {
        let index = self.worker_index(worker)?;
        Some(WorkerStateView {
            snapshot: self,
            index,
        })
    }

    /// The row at `index` in [`Self::workers`], or `None` when `index` is out of range.
    #[inline]
    pub fn get_at(&self, index: usize) -> Option<WorkerStateView<'_>> {
        (index < self.workers.len()).then_some(WorkerStateView {
            snapshot: self,
            index,
        })
    }

    /// Every rank's row, in the order of [`Self::workers`].
    #[inline]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = WorkerStateView<'_>> + '_ {
        (0..self.workers.len()).map(|index| WorkerStateView {
            snapshot: self,
            index,
        })
    }

    /// The registered custom metrics, in id order.
    #[inline]
    pub fn metric_columns(&self) -> impl ExactSizeIterator<Item = &MetricColumn> + '_ {
        self.custom_metrics.iter().map(Arc::as_ref)
    }

    /// The column of metric `id`, or `None` when the metric was registered after this snapshot.
    #[inline]
    pub fn metric_column(&self, id: MetricId) -> Option<&MetricColumn> {
        self.custom_metrics.get(id.as_usize()).map(Arc::as_ref)
    }

    /// The column registered as `name`. This compares names column by column: resolve the
    /// [`MetricId`] once and use [`Self::metric_column`] on a path that runs per request.
    #[inline]
    pub fn metric_column_by_name(&self, name: &str) -> Option<&MetricColumn> {
        self.custom_metrics
            .iter()
            .find(|col| col.name.as_ref() == name)
            .map(Arc::as_ref)
    }

    /// The sample `worker` last reported for metric `id`. `None` when the rank or the metric is
    /// not registered, or the rank has reported no sample.
    #[inline]
    pub fn metric_value(&self, worker: WorkerWithDpRank, id: MetricId) -> Option<MetricSample> {
        let col = self.metric_column(id)?;
        let index = self.worker_index(worker)?;
        col.get(index)
    }

    /// [`Self::metric_value`] by metric name, with the cost of [`Self::metric_column_by_name`].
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

    /// The capacity the worker advertises in its runtime config.
    #[inline]
    pub fn capacity(self) -> WorkerCapacity {
        self.snapshot.capacities[self.index]
    }

    /// The rank's sampled load. `None` until the host has sampled once; a host samples only
    /// for a policy that took the pool-state handle when it was built.
    #[inline]
    pub fn load(self) -> Option<WorkerLoadTotals> {
        self.snapshot
            .loads
            .as_deref()
            .and_then(|col| col.get(self.index).copied())
    }

    /// KV blocks the engine last reported in use on the rank. `None` when no host feeds the
    /// gauge or the rank has not reported it. Like a custom metric it has no expiry.
    #[inline]
    pub fn kv_used_blocks(self) -> Option<u64> {
        self.snapshot
            .kv_used_blocks
            .as_deref()
            .and_then(|col| col.get(self.index).copied().flatten())
    }

    /// The rank's sample for metric `id`; `None` when it has reported none.
    #[inline]
    pub fn metric(self, id: MetricId) -> Option<MetricSample> {
        self.snapshot.metric_column(id)?.get(self.index)
    }

    /// [`Self::metric`] by metric name, with the cost of
    /// [`PoolSnapshot::metric_column_by_name`].
    #[inline]
    pub fn metric_by_name(self, name: &str) -> Option<MetricSample> {
        self.snapshot.metric_column_by_name(name)?.get(self.index)
    }
}
