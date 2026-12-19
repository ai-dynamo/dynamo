// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwap;
use dynamo_router_protocol::worker::{WorkerCapacity, WorkerWithDpRank};
use dynamo_state_sync_core::{ReplicaBus, ReplicaBusError, StateSyncEvent, StateSyncHandle};
use parking_lot::{Mutex, RwLock};
use rustc_hash::FxHashMap;
use tokio::sync::watch;

use crate::snapshot::{
    CHUNK_RANKS, MetricChunk, MetricColumn, MetricId, PoolSnapshot, WorkerLoadTotals, WorkerRows,
};
use crate::sync::{DataLayerDelta, DataLayerDeltaRef};

/// Current wall-clock timestamp in milliseconds since the Unix epoch.
#[inline]
pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(1)
        .max(1)
}

/// The timestamp a sample is stored with: the caller's, but never later than this router's
/// clock. A sample stamped in the future would otherwise win every last-writer comparison and
/// read as fresh until the clock caught up. `0` means "no sample", so it becomes `1`.
#[inline]
fn stamp(observed_at_ms: u64) -> u64 {
    observed_at_ms.clamp(1, now_epoch_ms())
}

/// Returned by [`PoolStateHandle::changed`] once the owning [`DataLayerWriter`] shuts down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolStateClosed;

impl std::fmt::Display for PoolStateClosed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("pool state channel closed")
    }
}

impl std::error::Error for PoolStateClosed {}

/// The most custom metrics one pool registers. Metric names arrive from workers, replica peers
/// and plugins, and each one costs a column of 16 bytes per rank that every publish walks, so the
/// count is bounded. A name offered past the bound is refused.
pub const MAX_CUSTOM_METRICS: usize = 256;
const _: () = assert!(MAX_CUSTOM_METRICS <= u16::MAX as usize + 1);

/// How often a pool warns that it refused metric names past [`MAX_CUSTOM_METRICS`].
const REGISTRY_FULL_WARN_INTERVAL_MS: u64 = 60_000;

/// Returned when a new metric name is offered to a pool that already holds
/// [`MAX_CUSTOM_METRICS`] custom metrics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetricRegistryFull;

impl std::fmt::Display for MetricRegistryFull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the pool already holds {MAX_CUSTOM_METRICS} custom metrics"
        )
    }
}

impl std::error::Error for MetricRegistryFull {}

/// What a write did to one cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Applied {
    /// Older than the stored sample, or the same sample again: nothing changed.
    Rejected,
    /// Same value with a newer timestamp, and the column holds no unpublished value change.
    /// The next periodic flush carries the timestamp.
    Refreshed,
    /// The column holds a value change that is not published yet.
    Changed,
}

struct PendingMetricColumn {
    name: Arc<str>,
    values: Vec<f64>,
    observed_at_ms: Vec<u64>,
    dirty: bool,
    /// A value, not only a timestamp, changed since the last publish.
    values_dirty: bool,
    /// The chunks written since the last publish; the next publish copies only these.
    dirty_chunks: Vec<bool>,
    published: Option<Arc<MetricColumn>>,
}

impl PendingMetricColumn {
    fn new(name: Arc<str>, len: usize) -> Self {
        Self {
            name,
            values: vec![0.0; len],
            observed_at_ms: vec![0; len],
            dirty: true,
            values_dirty: false,
            dirty_chunks: vec![true; len.div_ceil(CHUNK_RANKS)],
            published: None,
        }
    }

    /// Build the column to publish: a copy of each chunk written since the last publish, and
    /// the last publish's chunk for the rest.
    fn publish(&mut self, id: MetricId) -> Arc<MetricColumn> {
        let previous = self.published.as_deref();
        let chunks = self
            .dirty_chunks
            .iter()
            .enumerate()
            .map(|(chunk, &dirty)| match previous {
                Some(previous) if !dirty => Arc::clone(&previous.chunks[chunk]),
                _ => Arc::new(MetricChunk::copy_of(
                    &self.values,
                    &self.observed_at_ms,
                    chunk,
                )),
            })
            .collect();
        let built = Arc::new(MetricColumn {
            id,
            name: Arc::clone(&self.name),
            len: self.values.len(),
            chunks,
        });
        self.dirty_chunks.fill(false);
        self.dirty = false;
        self.values_dirty = false;
        self.published = Some(Arc::clone(&built));
        built
    }

    /// Move the cells to the new rank order: `sources[row]` is the old row of the rank now at
    /// `row`, or `None` for a rank that was not registered, whose cell starts empty.
    fn rebuild_for_workers(&mut self, sources: &[Option<usize>]) {
        self.values = sources
            .iter()
            .map(|source| source.map_or(0.0, |row| self.values[row]))
            .collect();
        self.observed_at_ms = sources
            .iter()
            .map(|source| source.map_or(0, |row| self.observed_at_ms[row]))
            .collect();
        // Rows moved, so no chunk of the last publish can be reused.
        self.dirty_chunks = vec![true; sources.len().div_ceil(CHUNK_RANKS)];
        self.dirty = true;
    }
}

/// For each rank of `new`, its row in `old`, or `None` for a rank `old` does not hold. Both are
/// sorted, so one merge pass finds every row without a search per rank.
fn rows_in(old: &[WorkerWithDpRank], new: &[WorkerWithDpRank]) -> Vec<Option<usize>> {
    let mut old_row = 0;
    new.iter()
        .map(|worker| {
            while old
                .get(old_row)
                .is_some_and(|registered| registered < worker)
            {
                old_row += 1;
            }
            (old.get(old_row) == Some(worker)).then_some(old_row)
        })
        .collect()
}

struct MutableState {
    sequence: u64,
    dirty: bool,
    workers_dirty: bool,
    capacities_dirty: bool,
    loads_dirty: bool,
    kv_used_dirty: bool,
    custom_list_dirty: bool,

    workers: Vec<WorkerWithDpRank>,
    capacities: Vec<WorkerCapacity>,
    loads: Option<Vec<WorkerLoadTotals>>,
    kv_used_blocks: Option<Vec<Option<u64>>>,
    kv_used_ts: Vec<u64>,
    /// When each rank was registered, as a count of worker-set changes. A rank that leaves and
    /// returns gets a new value, which tells a metric source that the rank's cells were cleared.
    row_epochs: Vec<u64>,
    /// How many times the worker set changed.
    membership_epoch: u64,
    /// Indexed by `MetricId`: a metric's id is its column's position.
    custom_columns: Vec<PendingMetricColumn>,
    metric_ids: FxHashMap<Arc<str>, MetricId>,
    /// When this pool last warned about a refused metric name; `0` before the first warning.
    registry_full_warned_at_ms: u64,

    // Cached published Arcs so unchanged columns are zero-copy reused.
    pub_workers: Arc<[WorkerWithDpRank]>,
    pub_rows: Arc<WorkerRows>,
    pub_capacities: Arc<[WorkerCapacity]>,
    pub_loads: Option<Arc<[WorkerLoadTotals]>>,
    pub_kv_used_blocks: Option<Arc<[Option<u64>]>>,
    pub_custom_metrics: Arc<[Arc<MetricColumn>]>,
}

impl MutableState {
    fn new() -> Self {
        Self {
            sequence: 0,
            dirty: false,
            workers_dirty: false,
            capacities_dirty: false,
            loads_dirty: false,
            kv_used_dirty: false,
            custom_list_dirty: false,
            workers: Vec::new(),
            capacities: Vec::new(),
            loads: None,
            kv_used_blocks: None,
            kv_used_ts: Vec::new(),
            row_epochs: Vec::new(),
            membership_epoch: 0,
            custom_columns: Vec::new(),
            metric_ids: FxHashMap::default(),
            registry_full_warned_at_ms: 0,
            pub_workers: Arc::from([]),
            pub_rows: Arc::default(),
            pub_capacities: Arc::from([]),
            pub_loads: None,
            pub_kv_used_blocks: None,
            pub_custom_metrics: Arc::from([]),
        }
    }

    /// The id of `name`, registering the metric and its column on first use. A new name is
    /// refused once the pool holds [`MAX_CUSTOM_METRICS`].
    fn metric_id_or_register(&mut self, name: &str) -> Result<MetricId, MetricRegistryFull> {
        if let Some(&id) = self.metric_ids.get(name) {
            return Ok(id);
        }
        if self.custom_columns.len() >= MAX_CUSTOM_METRICS {
            return Err(MetricRegistryFull);
        }
        let id = MetricId(self.custom_columns.len() as u16);
        let name: Arc<str> = Arc::from(name);
        self.custom_columns.push(PendingMetricColumn::new(
            Arc::clone(&name),
            self.workers.len(),
        ));
        self.custom_list_dirty = true;
        self.metric_ids.insert(name, id);
        Ok(id)
    }

    /// The id of a metric name that arrived from a worker or a replica peer. A name the full
    /// registry refuses is dropped, with a warning at most once a minute.
    fn metric_id_for_sample(&mut self, name: &str, worker: WorkerWithDpRank) -> Option<MetricId> {
        match self.metric_id_or_register(name) {
            Ok(id) => Some(id),
            Err(MetricRegistryFull) => {
                let now_ms = now_epoch_ms();
                if now_ms.saturating_sub(self.registry_full_warned_at_ms)
                    >= REGISTRY_FULL_WARN_INTERVAL_MS
                {
                    self.registry_full_warned_at_ms = now_ms;
                    tracing::warn!(
                        metric = name,
                        worker_id = worker.worker_id,
                        dp_rank = worker.dp_rank,
                        limit = MAX_CUSTOM_METRICS,
                        "custom metric registry is full; dropping samples for new metric names"
                    );
                }
                None
            }
        }
    }

    /// Write one sample to the cell at `row` of metric `id`, last writer by timestamp winning.
    fn apply_custom_metric(
        &mut self,
        row: usize,
        id: MetricId,
        value: f64,
        observed_at_ms: u64,
    ) -> Applied {
        let Some(col) = self.custom_columns.get_mut(id.as_usize()) else {
            return Applied::Rejected;
        };
        let stored_at_ms = col.observed_at_ms[row];
        let same_value = stored_at_ms != 0 && col.values[row].to_bits() == value.to_bits();
        if observed_at_ms < stored_at_ms || (observed_at_ms == stored_at_ms && same_value) {
            return Applied::Rejected;
        }
        col.values[row] = value;
        col.observed_at_ms[row] = observed_at_ms;
        col.dirty_chunks[row / CHUNK_RANKS] = true;
        col.dirty = true;
        col.values_dirty |= !same_value;
        self.dirty = true;
        if col.values_dirty {
            Applied::Changed
        } else {
            Applied::Refreshed
        }
    }

    /// Write the engine-reported used blocks of the rank at `row`. Returns whether the value
    /// changed.
    fn apply_kv_used_blocks(&mut self, row: usize, blocks: u64, observed_at_ms: u64) -> bool {
        if observed_at_ms < self.kv_used_ts[row] {
            return false;
        }
        self.kv_used_ts[row] = observed_at_ms;
        let len = self.workers.len();
        let col = self.kv_used_blocks.get_or_insert_with(|| vec![None; len]);
        if col[row] == Some(blocks) {
            return false;
        }
        col[row] = Some(blocks);
        self.kv_used_dirty = true;
        self.dirty = true;
        true
    }

    fn set_workers(&mut self, mut entries: Vec<(WorkerWithDpRank, WorkerCapacity)>) {
        // Ranks are unique keys, so an unstable sort orders them the same without scratch space.
        entries.sort_unstable_by_key(|(w, _)| *w);
        entries.dedup_by_key(|(w, _)| *w);

        let new_workers: Vec<WorkerWithDpRank> = entries.iter().map(|(w, _)| *w).collect();
        let new_caps: Vec<WorkerCapacity> = entries.into_iter().map(|(_, c)| c).collect();

        if new_workers == self.workers {
            if new_caps != self.capacities {
                self.capacities = new_caps;
                self.capacities_dirty = true;
                self.dirty = true;
            }
            return;
        }

        let sources = rows_in(&self.workers, &new_workers);
        self.workers = new_workers;
        self.capacities = new_caps;
        self.workers_dirty = true;
        self.capacities_dirty = true;

        if let Some(old_loads) = self.loads.take() {
            self.loads = Some(
                sources
                    .iter()
                    .map(|source| {
                        source.map_or_else(WorkerLoadTotals::default, |row| old_loads[row])
                    })
                    .collect(),
            );
            self.loads_dirty = true;
        }
        self.kv_used_ts = sources
            .iter()
            .map(|source| source.map_or(0, |row| self.kv_used_ts[row]))
            .collect();
        self.membership_epoch += 1;
        self.row_epochs = sources
            .iter()
            .map(|source| source.map_or(self.membership_epoch, |row| self.row_epochs[row]))
            .collect();
        if let Some(old_kv) = self.kv_used_blocks.take() {
            self.kv_used_blocks = Some(
                sources
                    .iter()
                    .map(|source| source.and_then(|row| old_kv[row]))
                    .collect(),
            );
            self.kv_used_dirty = true;
        }

        for col in &mut self.custom_columns {
            col.rebuild_for_workers(&sources);
        }
        if !self.custom_columns.is_empty() {
            self.custom_list_dirty = true;
        }
        self.dirty = true;
    }

    fn build_snapshot(&mut self) -> Option<Arc<PoolSnapshot>> {
        if !self.dirty {
            return None;
        }
        self.sequence = self.sequence.saturating_add(1);
        self.dirty = false;

        if self.workers_dirty {
            self.pub_workers = Arc::from(self.workers.as_slice());
            self.pub_rows = Arc::new(
                self.workers
                    .iter()
                    .enumerate()
                    .map(|(row, &worker)| (worker, row as u32))
                    .collect(),
            );
            self.workers_dirty = false;
        }
        if self.capacities_dirty {
            self.pub_capacities = Arc::from(self.capacities.as_slice());
            self.capacities_dirty = false;
        }
        if self.loads_dirty {
            self.pub_loads = self.loads.as_deref().map(Arc::from);
            self.loads_dirty = false;
        }
        if self.kv_used_dirty {
            self.pub_kv_used_blocks = self.kv_used_blocks.as_deref().map(Arc::from);
            self.kv_used_dirty = false;
        }

        let any_col_dirty = self.custom_list_dirty || self.custom_columns.iter().any(|c| c.dirty);
        if any_col_dirty {
            let mut next_cols = Vec::with_capacity(self.custom_columns.len());
            for (idx, col) in self.custom_columns.iter_mut().enumerate() {
                if col.dirty || col.published.is_none() {
                    next_cols.push(col.publish(MetricId(idx as u16)));
                } else if let Some(existing) = &col.published {
                    next_cols.push(Arc::clone(existing));
                }
            }
            self.pub_custom_metrics = Arc::from(next_cols);
            self.custom_list_dirty = false;
        }

        Some(Arc::new(PoolSnapshot {
            sequence: self.sequence,
            captured_at: Instant::now(),
            captured_at_ms: now_epoch_ms(),
            workers: Arc::clone(&self.pub_workers),
            rows: Arc::clone(&self.pub_rows),
            capacities: Arc::clone(&self.pub_capacities),
            loads: self.pub_loads.clone(),
            kv_used_blocks: self.pub_kv_used_blocks.clone(),
            custom_metrics: Arc::clone(&self.pub_custom_metrics),
        }))
    }
}

/// The pool's current attachment to a replica bus.
struct ReplicaAttachment {
    /// Tells this attachment from a later one, so a stale guard does not detach its successor.
    id: u64,
    handle: StateSyncHandle<DataLayerDelta>,
}

struct SharedCore {
    latest: ArcSwap<PoolSnapshot>,
    state: Mutex<MutableState>,
    replica: RwLock<Option<ReplicaAttachment>>,
    next_attachment: AtomicU64,
}

/// Create one worker pool's DataLayer: the host-side [`DataLayerWriter`] and a read-only
/// [`PoolStateHandle`] on the same state.
pub fn channel() -> (DataLayerWriter, PoolStateHandle) {
    let initial = Arc::new(PoolSnapshot::empty(now_epoch_ms()));
    let (watch_tx, watch_rx) = watch::channel(Arc::clone(&initial));
    let core = Arc::new(SharedCore {
        latest: ArcSwap::from(initial),
        state: Mutex::new(MutableState::new()),
        replica: RwLock::new(None),
        next_attachment: AtomicU64::new(0),
    });
    let writer = DataLayerWriter {
        core: Arc::clone(&core),
        watch_tx: Arc::new(watch_tx),
    };
    let handle = PoolStateHandle { core, watch_rx };
    (writer, handle)
}

/// Host-side writer for one worker pool's DataLayer. Never exposed to plugins.
#[derive(Clone)]
pub struct DataLayerWriter {
    core: Arc<SharedCore>,
    watch_tx: Arc<watch::Sender<Arc<PoolSnapshot>>>,
}

impl DataLayerWriter {
    /// Register (or look up) a custom metric name and return its dense [`MetricId`]. A new
    /// name is refused once the pool holds [`MAX_CUSTOM_METRICS`].
    pub fn register_metric(&self, name: &str) -> Result<MetricId, MetricRegistryFull> {
        self.core.state.lock().metric_id_or_register(name)
    }

    pub fn metric_id(&self, name: &str) -> Option<MetricId> {
        self.core.state.lock().metric_ids.get(name).copied()
    }

    /// Create a fresh read-only [`PoolStateHandle`] attached to this writer.
    pub fn subscribe(&self) -> PoolStateHandle {
        PoolStateHandle {
            core: Arc::clone(&self.core),
            watch_rx: self.watch_tx.subscribe(),
        }
    }

    /// Replace the full registered worker set and capacities, preserving metric/load columns for surviving ranks.
    pub fn set_workers(&self, entries: Vec<(WorkerWithDpRank, WorkerCapacity)>) {
        self.core.state.lock().set_workers(entries);
    }

    /// Upsert one worker rank and capacity (immediately flushed so membership changes are visible).
    pub fn upsert_worker(&self, worker: WorkerWithDpRank, capacity: WorkerCapacity) {
        {
            let mut st = self.core.state.lock();
            let mut entries: Vec<(WorkerWithDpRank, WorkerCapacity)> = st
                .workers
                .iter()
                .copied()
                .zip(st.capacities.iter().copied())
                .filter(|(w, _)| *w != worker)
                .collect();
            entries.push((worker, capacity));
            st.set_workers(entries);
        }
        self.flush();
    }

    /// Remove one worker rank (immediately flushed).
    pub fn remove_worker(&self, worker: WorkerWithDpRank) {
        {
            let mut st = self.core.state.lock();
            let entries: Vec<(WorkerWithDpRank, WorkerCapacity)> = st
                .workers
                .iter()
                .copied()
                .zip(st.capacities.iter().copied())
                .filter(|(w, _)| *w != worker)
                .collect();
            st.set_workers(entries);
        }
        self.flush();
    }

    /// Replace the whole load column with `loads`. A rank that `loads` leaves out reads as all
    /// zero, so pass every rank; ranks the pool does not hold are ignored. Nothing is marked
    /// dirty when no cell changed.
    ///
    /// Pass the ranks in the order of [`PoolSnapshot::workers`], as a caller that walks the
    /// latest snapshot does: the cells are then compared and written in place, with no
    /// allocation and no lookup.
    pub fn replace_loads(&self, loads: &[(WorkerWithDpRank, WorkerLoadTotals)]) {
        let mut guard = self.core.state.lock();
        let st = &mut *guard;
        let len = st.workers.len();
        if len == 0 {
            return;
        }
        let mut changed = st.loads.is_none();
        let column = st
            .loads
            .get_or_insert_with(|| vec![WorkerLoadTotals::default(); len]);
        let aligned = loads.len() == len
            && loads
                .iter()
                .zip(&st.workers)
                .all(|((worker, _), registered)| worker == registered);
        if aligned {
            for (cell, &(_, load)) in column.iter_mut().zip(loads) {
                if *cell != load {
                    *cell = load;
                    changed = true;
                }
            }
        } else {
            // The worker set changed since the caller read it, or the caller skipped ranks.
            let mut next = vec![WorkerLoadTotals::default(); len];
            for &(worker, load) in loads {
                if let Ok(row) = st.workers.binary_search(&worker) {
                    next[row] = load;
                }
            }
            if *column != next {
                *column = next;
                changed = true;
            }
        }
        if changed {
            st.loads_dirty = true;
            st.dirty = true;
        }
    }

    /// Record engine-reported `kv_used_blocks` for one worker rank (last-writer-wins by timestamp).
    pub fn set_kv_used_blocks(&self, worker: WorkerWithDpRank, blocks: u64, observed_at_ms: u64) {
        let ts = stamp(observed_at_ms);
        let replica = self.core.replica.read();
        let mut st = self.core.state.lock();
        let Ok(row) = st.workers.binary_search(&worker) else {
            return;
        };
        if st.apply_kv_used_blocks(row, blocks, ts) {
            emit(
                &replica,
                &DataLayerDeltaRef::KvUsedBlocks {
                    worker,
                    blocks,
                    observed_at_ms: ts,
                },
            );
        }
    }

    /// Record a custom engine metric for one worker rank by pre-registered [`MetricId`].
    /// A value that is not finite is dropped, as [`Self::ingest_batch`] drops it.
    ///
    /// When `urgent` is `true` and the value changed, publishes a snapshot before returning, so
    /// the next request-path pick reads the update. A sample that repeats the stored value only
    /// refreshes its timestamp, which the next periodic flush publishes.
    pub fn set_custom_metric(
        &self,
        worker: WorkerWithDpRank,
        id: MetricId,
        value: f64,
        observed_at_ms: u64,
        urgent: bool,
    ) {
        if !value.is_finite() {
            return;
        }
        let ts = stamp(observed_at_ms);
        let applied = {
            let replica = self.core.replica.read();
            let mut st = self.core.state.lock();
            let Ok(row) = st.workers.binary_search(&worker) else {
                return;
            };
            let applied = st.apply_custom_metric(row, id, value, ts);
            if applied != Applied::Rejected {
                emit(
                    &replica,
                    &DataLayerDeltaRef::CustomMetric {
                        worker,
                        name: &st.custom_columns[id.as_usize()].name,
                        value,
                        observed_at_ms: ts,
                    },
                );
            }
            applied
        };
        if urgent && applied == Applied::Changed {
            self.flush();
        }
    }

    /// Apply a normalized [`crate::ingest::WorkerMetricBatch`] from any
    /// [`crate::ingest::WorkerMetricSource`]. A batch for a rank that is not registered is
    /// dropped whole, before any of its metric names is registered.
    ///
    /// An `urgent` batch publishes once, and only when one of its values changed; samples that
    /// repeat the stored value refresh their timestamps for the next periodic flush.
    ///
    /// Returns the rank's registration epoch (see [`Self::worker_epoch`]), or `None` when the
    /// batch was dropped because the rank is not registered. A source that resumes its stream
    /// from a cursor must not advance the cursor past a dropped batch.
    pub fn ingest_batch(&self, batch: &crate::ingest::WorkerMetricBatch) -> Option<u64> {
        let ts = stamp(batch.observed_at_ms);
        let mut changed = false;
        let epoch = {
            let replica = self.core.replica.read();
            let mut st = self.core.state.lock();
            let row = st.workers.binary_search(&batch.worker).ok()?;
            if let Some(used) = batch.kv_used_blocks
                && st.apply_kv_used_blocks(row, used, ts)
            {
                changed = true;
                emit(
                    &replica,
                    &DataLayerDeltaRef::KvUsedBlocks {
                        worker: batch.worker,
                        blocks: used,
                        observed_at_ms: ts,
                    },
                );
            }
            for (name, value) in &batch.metrics {
                if !value.is_finite() {
                    continue;
                }
                let Some(id) = st.metric_id_for_sample(name, batch.worker) else {
                    continue;
                };
                let applied = st.apply_custom_metric(row, id, *value, ts);
                if applied == Applied::Rejected {
                    continue;
                }
                changed |= applied == Applied::Changed;
                emit(
                    &replica,
                    &DataLayerDeltaRef::CustomMetric {
                        worker: batch.worker,
                        name,
                        value: *value,
                        observed_at_ms: ts,
                    },
                );
            }
            st.row_epochs[row]
        };
        if changed && batch.urgent {
            self.flush();
        }
        Some(epoch)
    }

    /// When `worker` was registered, as a count of the pool's worker-set changes, or `None`
    /// when the rank is not registered. The value changes each time the rank is registered
    /// again, and registering a rank starts it with no samples: a source that sees a different
    /// epoch than the one its stream started with must ask its worker for a full snapshot.
    pub fn worker_epoch(&self, worker: WorkerWithDpRank) -> Option<u64> {
        let st = self.core.state.lock();
        let row = st.workers.binary_search(&worker).ok()?;
        Some(st.row_epochs[row])
    }

    /// Materialize dirty columns into a fresh `Arc<PoolSnapshot>` and publish to both `ArcSwap` and `watch`.
    /// Returns `true` if a new snapshot was published.
    pub fn flush(&self) -> bool {
        let mut st = self.core.state.lock();
        let Some(snapshot) = st.build_snapshot() else {
            return false;
        };
        // Publish before releasing the state lock: a concurrent flush builds the next sequence
        // only after this one is stored, so `latest` and `changed` never go backwards. Neither
        // call blocks.
        self.core.latest.store(Arc::clone(&snapshot));
        let _ = self.watch_tx.send(snapshot);
        true
    }

    /// Attach this `DataLayer` to a [`ReplicaBus`] topic to sync custom metrics and gauges
    /// across router replicas. The attachment lasts until the returned guard is dropped or
    /// closed. Attaching again closes the earlier attachment.
    ///
    /// A delta from a peer marks the pool dirty and is published by the next [`Self::flush`],
    /// which the host calls on a timer; it does not publish by itself.
    pub fn attach_replica_bus(
        &self,
        bus: &dyn ReplicaBus,
        topic: &str,
    ) -> Result<DataLayerReplicaHandle, ReplicaBusError> {
        // The pool holds the handle and the handle holds this closure, so the closure must not
        // hold the pool: a weak reference lets the pool close when the last writer goes.
        let core = Arc::downgrade(&self.core);
        let handle =
            StateSyncHandle::<DataLayerDelta>::open(bus, topic, move |event| match event {
                StateSyncEvent::Delta { item, .. } => {
                    if let Some(core) = core.upgrade() {
                        apply_remote_delta(&core, item);
                    }
                }
                StateSyncEvent::SequenceGap { source_id, missing } => {
                    tracing::debug!(
                        source_id,
                        missing,
                        "data-layer replica sequence gap observed"
                    );
                }
            })?;
        let id = self.core.next_attachment.fetch_add(1, Ordering::Relaxed);
        let previous = self.core.replica.write().replace(ReplicaAttachment {
            id,
            handle: handle.clone(),
        });
        if let Some(previous) = previous {
            previous.handle.shutdown_now();
        }
        Ok(DataLayerReplicaHandle {
            handle,
            id,
            core: Arc::downgrade(&self.core),
        })
    }
}

/// Apply a delta a replica peer sent. It only marks the pool dirty: the host's periodic flush
/// publishes it, so a burst of peer samples costs one publish, not one each.
fn apply_remote_delta(core: &SharedCore, delta: DataLayerDelta) {
    let mut st = core.state.lock();
    match delta {
        DataLayerDelta::CustomMetric {
            worker,
            name,
            value,
            observed_at_ms,
        } => {
            if !value.is_finite() {
                return;
            }
            let Ok(row) = st.workers.binary_search(&worker) else {
                return;
            };
            let Some(id) = st.metric_id_for_sample(&name, worker) else {
                return;
            };
            st.apply_custom_metric(row, id, value, stamp(observed_at_ms));
        }
        DataLayerDelta::KvUsedBlocks {
            worker,
            blocks,
            observed_at_ms,
        } => {
            let Ok(row) = st.workers.binary_search(&worker) else {
                return;
            };
            st.apply_kv_used_blocks(row, blocks, stamp(observed_at_ms));
        }
    }
}

/// Send `delta` to the replica peers when a bus is attached. The delta borrows its name, so a
/// pool with no bus builds and allocates nothing.
fn emit(replica: &Option<ReplicaAttachment>, delta: &DataLayerDeltaRef<'_>) {
    if let Some(attachment) = replica {
        let _ = attachment.handle.try_emit_ref(delta);
    }
}

/// Guard for one attachment to a replica bus, from [`DataLayerWriter::attach_replica_bus`].
/// Dropping it closes the bus registration and stops the pool from sending and applying deltas.
pub struct DataLayerReplicaHandle {
    handle: StateSyncHandle<DataLayerDelta>,
    id: u64,
    core: Weak<SharedCore>,
}

impl DataLayerReplicaHandle {
    pub fn replica_id(&self) -> u64 {
        self.handle.replica_id()
    }

    /// Close the attachment now. Dropping the guard does the same.
    pub fn close(&self) {
        self.handle.shutdown_now();
        let Some(core) = self.core.upgrade() else {
            return;
        };
        let mut replica = core.replica.write();
        if replica
            .as_ref()
            .is_some_and(|attachment| attachment.id == self.id)
        {
            *replica = None;
        }
    }
}

impl Drop for DataLayerReplicaHandle {
    fn drop(&mut self) {
        self.close();
    }
}

/// Pool-state handle exposed to policies, detectors, and controllers. It reads snapshots; the
/// one write it allows is [`Self::resolve_or_register_metric`], which registers a metric name.
#[derive(Clone)]
pub struct PoolStateHandle {
    core: Arc<SharedCore>,
    watch_rx: watch::Receiver<Arc<PoolSnapshot>>,
}

impl std::fmt::Debug for PoolStateHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolStateHandle")
            .field("sequence", &self.latest().sequence)
            .finish()
    }
}

impl PoolStateHandle {
    /// The current [`PoolSnapshot`], as an owned `Arc` a background task can keep across an
    /// await. It clones the `Arc`: a reader that finishes within one synchronous pass uses
    /// [`Self::load`].
    #[inline]
    pub fn latest(&self) -> Arc<PoolSnapshot> {
        self.core.latest.load_full()
    }

    /// Borrow the current [`PoolSnapshot`] without touching its reference count. Hold the guard
    /// only for one synchronous read pass, such as one selection, and never across an await.
    #[inline]
    pub fn load(&self) -> arc_swap::Guard<Arc<PoolSnapshot>> {
        self.core.latest.load()
    }

    /// Wait for the next published [`PoolSnapshot`]. Returns `Err(PoolStateClosed)` on router shutdown.
    pub async fn changed(&mut self) -> Result<Arc<PoolSnapshot>, PoolStateClosed> {
        self.watch_rx.changed().await.map_err(|_| PoolStateClosed)?;
        Ok(Arc::clone(&self.watch_rx.borrow_and_update()))
    }

    /// Resolve a custom metric name to its dense [`MetricId`], if already registered.
    pub fn metric_id(&self, name: &str) -> Option<MetricId> {
        self.core.state.lock().metric_ids.get(name).copied()
    }

    /// Resolve a custom metric name or pre-register it so startup ordering between
    /// policy creation and engine metric ingestion never races. Registering takes the pool's
    /// state lock and adds a column, so call it when the policy is built, not per request. A
    /// new name is refused once the pool holds [`MAX_CUSTOM_METRICS`].
    pub fn resolve_or_register_metric(&self, name: &str) -> Result<MetricId, MetricRegistryFull> {
        self.core.state.lock().metric_id_or_register(name)
    }
}
