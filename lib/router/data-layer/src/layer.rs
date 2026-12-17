// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwap;
use dynamo_router_protocol::worker::{WorkerCapacity, WorkerWithDpRank};
use dynamo_state_sync_core::{ReplicaBus, ReplicaBusError, StateSyncEvent, StateSyncHandle};
use parking_lot::{Mutex, RwLock};
use rustc_hash::FxHashMap;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use crate::snapshot::{MetricColumn, MetricId, ModelLoadRow, PoolSnapshot, WorkerLoadTotals};
use crate::sync::{DataLayerDelta, DataLayerReplicaHandle};

/// Current wall-clock timestamp in milliseconds since the Unix epoch.
#[inline]
pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(1)
        .max(1)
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

#[derive(Default)]
struct MetricRegistry {
    by_name: FxHashMap<Arc<str>, MetricId>,
    names: Vec<Arc<str>>,
}

impl MetricRegistry {
    fn get(&self, name: &str) -> Option<MetricId> {
        self.by_name.get(name).copied()
    }

    fn get_or_register(&mut self, name: &str) -> MetricId {
        if let Some(&id) = self.by_name.get(name) {
            return id;
        }
        let id = MetricId(
            u16::try_from(self.names.len()).expect("registered custom metrics must fit in u16"),
        );
        let key: Arc<str> = Arc::from(name);
        self.names.push(Arc::clone(&key));
        self.by_name.insert(key, id);
        id
    }

    fn name(&self, id: MetricId) -> Option<Arc<str>> {
        self.names.get(id.as_usize()).cloned()
    }
}

struct PendingMetricColumn {
    values: Vec<f64>,
    observed_at_ms: Vec<u64>,
    dirty: bool,
    published: Option<Arc<MetricColumn>>,
}

impl PendingMetricColumn {
    fn new(len: usize) -> Self {
        Self {
            values: vec![0.0; len],
            observed_at_ms: vec![0; len],
            dirty: true,
            published: None,
        }
    }

    fn rebuild_for_workers(
        &mut self,
        old_workers: &[WorkerWithDpRank],
        new_workers: &[WorkerWithDpRank],
    ) {
        let mut new_values = vec![0.0; new_workers.len()];
        let mut new_ts = vec![0; new_workers.len()];
        for (new_idx, worker) in new_workers.iter().enumerate() {
            if let Ok(old_idx) = old_workers.binary_search(worker) {
                new_values[new_idx] = self.values[old_idx];
                new_ts[new_idx] = self.observed_at_ms[old_idx];
            }
        }
        self.values = new_values;
        self.observed_at_ms = new_ts;
        self.dirty = true;
    }
}

struct MutableState {
    sequence: u64,
    dirty: bool,
    workers_dirty: bool,
    capacities_dirty: bool,
    loads_dirty: bool,
    resident_dirty: bool,
    kv_used_dirty: bool,
    custom_list_dirty: bool,

    workers: Vec<WorkerWithDpRank>,
    capacities: Vec<WorkerCapacity>,
    loads: Option<Vec<WorkerLoadTotals>>,
    resident_blocks: Option<Vec<Option<u64>>>,
    cache_owner_blocks: Option<Vec<Option<u64>>>,
    kv_used_blocks: Option<Vec<Option<u64>>>,
    kv_used_ts: Vec<u64>,
    custom_columns: Vec<PendingMetricColumn>,
    model_load: Option<ModelLoadRow>,
    model_load_ts: u64,

    // Cached published Arcs so unchanged columns are zero-copy reused.
    pub_workers: Arc<[WorkerWithDpRank]>,
    pub_capacities: Arc<[WorkerCapacity]>,
    pub_loads: Option<Arc<[WorkerLoadTotals]>>,
    pub_resident_blocks: Option<Arc<[Option<u64>]>>,
    pub_cache_owner_blocks: Option<Arc<[Option<u64>]>>,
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
            resident_dirty: false,
            kv_used_dirty: false,
            custom_list_dirty: false,
            workers: Vec::new(),
            capacities: Vec::new(),
            loads: None,
            resident_blocks: None,
            cache_owner_blocks: None,
            kv_used_blocks: None,
            kv_used_ts: Vec::new(),
            custom_columns: Vec::new(),
            model_load: None,
            model_load_ts: 0,
            pub_workers: Arc::from([]),
            pub_capacities: Arc::from([]),
            pub_loads: None,
            pub_resident_blocks: None,
            pub_cache_owner_blocks: None,
            pub_kv_used_blocks: None,
            pub_custom_metrics: Arc::from([]),
        }
    }

    fn ensure_custom_column(&mut self, id: MetricId) -> &mut PendingMetricColumn {
        let idx = id.as_usize();
        if self.custom_columns.len() <= idx {
            let n = self.workers.len();
            while self.custom_columns.len() <= idx {
                self.custom_columns.push(PendingMetricColumn::new(n));
            }
            self.custom_list_dirty = true;
        }
        &mut self.custom_columns[idx]
    }

    fn set_workers(&mut self, mut entries: Vec<(WorkerWithDpRank, WorkerCapacity)>) {
        entries.sort_by_key(|(w, _)| *w);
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

        let old_workers = std::mem::replace(&mut self.workers, new_workers);
        self.capacities = new_caps;
        self.workers_dirty = true;
        self.capacities_dirty = true;

        if let Some(old_loads) = self.loads.take() {
            let mut next = vec![WorkerLoadTotals::default(); self.workers.len()];
            for (new_idx, w) in self.workers.iter().enumerate() {
                if let Ok(old_idx) = old_workers.binary_search(w) {
                    next[new_idx] = old_loads[old_idx];
                }
            }
            self.loads = Some(next);
            self.loads_dirty = true;
        }
        if let Some(old_res) = self.resident_blocks.take() {
            let mut next = vec![None; self.workers.len()];
            for (new_idx, w) in self.workers.iter().enumerate() {
                if let Ok(old_idx) = old_workers.binary_search(w) {
                    next[new_idx] = old_res[old_idx];
                }
            }
            self.resident_blocks = Some(next);
            self.resident_dirty = true;
        }
        if let Some(old_co) = self.cache_owner_blocks.take() {
            let mut next = vec![None; self.workers.len()];
            for (new_idx, w) in self.workers.iter().enumerate() {
                if let Ok(old_idx) = old_workers.binary_search(w) {
                    next[new_idx] = old_co[old_idx];
                }
            }
            self.cache_owner_blocks = Some(next);
            self.resident_dirty = true;
        }
        if let Some(old_kv) = self.kv_used_blocks.take() {
            let old_ts = std::mem::replace(&mut self.kv_used_ts, vec![0; self.workers.len()]);
            let mut next = vec![None; self.workers.len()];
            for (new_idx, w) in self.workers.iter().enumerate() {
                if let Ok(old_idx) = old_workers.binary_search(w) {
                    next[new_idx] = old_kv[old_idx];
                    self.kv_used_ts[new_idx] = old_ts[old_idx];
                }
            }
            self.kv_used_blocks = Some(next);
            self.kv_used_dirty = true;
        } else {
            self.kv_used_ts = vec![0; self.workers.len()];
        }

        for col in &mut self.custom_columns {
            col.rebuild_for_workers(&old_workers, &self.workers);
        }
        if !self.custom_columns.is_empty() {
            self.custom_list_dirty = true;
        }
        self.dirty = true;
    }

    fn build_snapshot(&mut self, registry: &MetricRegistry) -> Option<Arc<PoolSnapshot>> {
        if !self.dirty {
            return None;
        }
        self.sequence = self.sequence.saturating_add(1);
        self.dirty = false;

        if self.workers_dirty {
            self.pub_workers = Arc::from(self.workers.as_slice());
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
        if self.resident_dirty {
            self.pub_resident_blocks = self.resident_blocks.as_deref().map(Arc::from);
            self.pub_cache_owner_blocks = self.cache_owner_blocks.as_deref().map(Arc::from);
            self.resident_dirty = false;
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
                    let id = MetricId(idx as u16);
                    let name = registry
                        .name(id)
                        .unwrap_or_else(|| Arc::from(format!("metric_{idx}")));
                    let built = Arc::new(MetricColumn {
                        id,
                        name,
                        values: col.values.clone(),
                        observed_at_ms: col.observed_at_ms.clone(),
                    });
                    col.published = Some(Arc::clone(&built));
                    col.dirty = false;
                    next_cols.push(built);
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
            capacities: Arc::clone(&self.pub_capacities),
            loads: self.pub_loads.clone(),
            resident_blocks: self.pub_resident_blocks.clone(),
            cache_owner_blocks: self.pub_cache_owner_blocks.clone(),
            kv_used_blocks: self.pub_kv_used_blocks.clone(),
            custom_metrics: Arc::clone(&self.pub_custom_metrics),
            model_load: self.model_load,
        }))
    }
}

struct SharedCore {
    latest: ArcSwap<PoolSnapshot>,
    registry: RwLock<MetricRegistry>,
    state: Mutex<MutableState>,
    replica: RwLock<Option<StateSyncHandle<DataLayerDelta>>>,
}

/// Entry point for constructing a paired [`DataLayerWriter`] and [`PoolStateHandle`].
pub struct DataLayer;

impl DataLayer {
    pub fn channel() -> (DataLayerWriter, PoolStateHandle) {
        let initial = Arc::new(PoolSnapshot::empty(now_epoch_ms()));
        let (watch_tx, watch_rx) = watch::channel(Arc::clone(&initial));
        let core = Arc::new(SharedCore {
            latest: ArcSwap::from(initial),
            registry: RwLock::new(MetricRegistry::default()),
            state: Mutex::new(MutableState::new()),
            replica: RwLock::new(None),
        });
        let writer = DataLayerWriter {
            core: Arc::clone(&core),
            watch_tx: Arc::new(watch_tx),
        };
        let handle = PoolStateHandle { core, watch_rx };
        (writer, handle)
    }
}

/// Host-side writer for one worker pool's [`DataLayer`]. Never exposed to plugins.
#[derive(Clone)]
pub struct DataLayerWriter {
    core: Arc<SharedCore>,
    watch_tx: Arc<watch::Sender<Arc<PoolSnapshot>>>,
}

impl DataLayerWriter {
    /// Register (or look up) a custom metric name and return its dense [`MetricId`].
    pub fn register_metric(&self, name: &str) -> MetricId {
        let id = self.core.registry.write().get_or_register(name);
        self.core.state.lock().ensure_custom_column(id);
        id
    }

    pub fn metric_id(&self, name: &str) -> Option<MetricId> {
        self.core.registry.read().get(name)
    }

    /// Create a fresh read-only [`PoolStateHandle`] attached to this writer.
    pub fn subscribe(&self) -> PoolStateHandle {
        PoolStateHandle {
            core: Arc::clone(&self.core),
            watch_rx: self.watch_tx.subscribe(),
        }
    }

    /// Number of active [`PoolStateHandle`] watch subscribers.
    pub fn subscriber_count(&self) -> usize {
        self.watch_tx.receiver_count()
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

    /// Update per-rank load totals (only rebuilds the `loads` column on publish).
    pub fn update_loads(&self, updates: &[(WorkerWithDpRank, WorkerLoadTotals)]) {
        let mut st = self.core.state.lock();
        let len = st.workers.len();
        if len == 0 {
            return;
        }
        let mut next = vec![WorkerLoadTotals::default(); len];
        for &(worker, load) in updates {
            if let Ok(idx) = st.workers.binary_search(&worker) {
                next[idx] = load;
            }
        }
        if st.loads.as_ref() != Some(&next) {
            st.loads = Some(next);
            st.loads_dirty = true;
            st.dirty = true;
        }
    }

    /// Update per-rank resident block counts from `kv-indexer`.
    pub fn update_resident_blocks(&self, updates: &[(WorkerWithDpRank, Option<u64>, Option<u64>)]) {
        let mut st = self.core.state.lock();
        let len = st.workers.len();
        if len == 0 {
            return;
        }
        let mut next_res = vec![None; len];
        let mut next_co = vec![None; len];
        let mut has_co = false;
        for &(worker, res, co) in updates {
            if let Ok(idx) = st.workers.binary_search(&worker) {
                next_res[idx] = res;
                next_co[idx] = co;
                if co.is_some() {
                    has_co = true;
                }
            }
        }
        let next_co_opt = has_co.then_some(next_co);
        if st.resident_blocks.as_ref() != Some(&next_res) || st.cache_owner_blocks != next_co_opt {
            st.resident_blocks = Some(next_res);
            st.cache_owner_blocks = next_co_opt;
            st.resident_dirty = true;
            st.dirty = true;
        }
    }

    /// Record engine-reported `kv_used_blocks` for one worker rank (last-writer-wins by timestamp).
    pub fn set_kv_used_blocks(&self, worker: WorkerWithDpRank, blocks: u64, observed_at_ms: u64) {
        let ts = observed_at_ms.max(1);
        let applied = self.apply_kv_used_blocks_local(worker, blocks, ts);
        if applied {
            self.broadcast_delta(&DataLayerDelta::KvUsedBlocks {
                worker,
                blocks,
                observed_at_ms: ts,
            });
        }
    }

    /// Record a custom engine metric for one worker rank by pre-registered [`MetricId`].
    ///
    /// When `urgent` is `true`, swaps the `ArcSwap` snapshot immediately so the next
    /// request-path pick observes the update within microseconds.
    pub fn set_custom_metric(
        &self,
        worker: WorkerWithDpRank,
        id: MetricId,
        value: f64,
        observed_at_ms: u64,
        urgent: bool,
    ) {
        let ts = observed_at_ms.max(1);
        let applied = self.apply_custom_metric_local(worker, id, value, ts);
        if applied {
            if urgent {
                self.flush();
            }
            if let Some(name) = self.core.registry.read().name(id) {
                self.broadcast_delta(&DataLayerDelta::CustomMetric {
                    worker,
                    name: name.to_string(),
                    value,
                    observed_at_ms: ts,
                });
            }
        }
    }

    /// Convenience helper registering the metric name if needed and setting its sample.
    pub fn set_custom_metric_by_name(
        &self,
        worker: WorkerWithDpRank,
        name: &str,
        value: f64,
        observed_at_ms: u64,
        urgent: bool,
    ) -> MetricId {
        let id = self.register_metric(name);
        self.set_custom_metric(worker, id, value, observed_at_ms, urgent);
        id
    }

    /// Apply a normalized [`crate::ingest::WorkerMetricBatch`] from any transport
    /// (Prometheus, HTTP JSON, gRPC streaming, or push channel), flushing once when `urgent`.
    pub fn ingest_batch(&self, batch: &crate::ingest::WorkerMetricBatch) {
        let ts = batch.observed_at_ms.max(1);
        let mut any_applied = false;
        if let Some(used) = batch.kv_used_blocks
            && self.apply_kv_used_blocks_local(batch.worker, used, ts)
        {
            any_applied = true;
            self.broadcast_delta(&DataLayerDelta::KvUsedBlocks {
                worker: batch.worker,
                blocks: used,
                observed_at_ms: ts,
            });
        }
        for (name, value) in &batch.metrics {
            if !value.is_finite() {
                continue;
            }
            let id = self.register_metric(name);
            if self.apply_custom_metric_local(batch.worker, id, *value, ts) {
                any_applied = true;
                self.broadcast_delta(&DataLayerDelta::CustomMetric {
                    worker: batch.worker,
                    name: name.clone(),
                    value: *value,
                    observed_at_ms: ts,
                });
            }
        }
        if any_applied && batch.urgent {
            self.flush();
        }
    }

    /// Update frontend-level model queue gauges.
    pub fn set_model_load(&self, load: ModelLoadRow, observed_at_ms: u64) {
        let ts = observed_at_ms.max(1);
        let applied = self.apply_model_load_local(load, ts);
        if applied {
            self.broadcast_delta(&DataLayerDelta::ModelLoad {
                load,
                observed_at_ms: ts,
            });
        }
    }

    /// Materialize dirty columns into a fresh `Arc<PoolSnapshot>` and publish to both `ArcSwap` and `watch`.
    /// Returns `true` if a new snapshot was published.
    pub fn flush(&self) -> bool {
        let snapshot = {
            let registry = self.core.registry.read();
            let mut st = self.core.state.lock();
            st.build_snapshot(&registry)
        };
        let Some(snapshot) = snapshot else {
            return false;
        };
        self.core.latest.store(Arc::clone(&snapshot));
        let _ = self.watch_tx.send(snapshot);
        true
    }

    /// Spawn a background coalescing task flushing dirty state every `interval` until cancelled.
    pub fn spawn_coalescer(
        &self,
        interval: Duration,
        cancel: CancellationToken,
    ) -> tokio::task::JoinHandle<()> {
        let writer = self.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    _ = cancel.cancelled() => return,
                    _ = ticker.tick() => {
                        writer.flush();
                    }
                }
            }
        })
    }

    /// Attach this `DataLayer` to a [`ReplicaBus`] topic to sync custom metrics and gauges across router replicas.
    pub fn attach_replica_bus(
        &self,
        bus: &dyn ReplicaBus,
        topic: &str,
    ) -> Result<DataLayerReplicaHandle, ReplicaBusError> {
        let inbound_writer = self.clone();
        let handle =
            StateSyncHandle::<DataLayerDelta>::open(bus, topic, move |event| match event {
                StateSyncEvent::Delta { item, .. } => {
                    inbound_writer.apply_remote_delta(item);
                }
                StateSyncEvent::SequenceGap { source_id, missing } => {
                    tracing::debug!(
                        source_id,
                        missing,
                        "data-layer replica sequence gap observed"
                    );
                }
            })?;
        *self.core.replica.write() = Some(handle.clone());
        Ok(DataLayerReplicaHandle::new(handle))
    }

    fn broadcast_delta(&self, delta: &DataLayerDelta) {
        if let Some(handle) = self.core.replica.read().as_ref() {
            let _ = handle.try_emit(delta);
        }
    }

    fn apply_remote_delta(&self, delta: DataLayerDelta) {
        let changed = match delta {
            DataLayerDelta::CustomMetric {
                worker,
                name,
                value,
                observed_at_ms,
            } => {
                let id = self.register_metric(&name);
                self.apply_custom_metric_local(worker, id, value, observed_at_ms.max(1))
            }
            DataLayerDelta::KvUsedBlocks {
                worker,
                blocks,
                observed_at_ms,
            } => self.apply_kv_used_blocks_local(worker, blocks, observed_at_ms.max(1)),
            DataLayerDelta::ModelLoad {
                load,
                observed_at_ms,
            } => self.apply_model_load_local(load, observed_at_ms.max(1)),
        };
        if changed {
            self.flush();
        }
    }

    fn apply_kv_used_blocks_local(
        &self,
        worker: WorkerWithDpRank,
        blocks: u64,
        observed_at_ms: u64,
    ) -> bool {
        let mut st = self.core.state.lock();
        let Ok(idx) = st.workers.binary_search(&worker) else {
            return false;
        };
        if st.kv_used_ts.len() != st.workers.len() {
            st.kv_used_ts = vec![0; st.workers.len()];
        }
        if observed_at_ms < st.kv_used_ts[idx] {
            return false;
        }
        st.kv_used_ts[idx] = observed_at_ms;
        let len = st.workers.len();
        let col = st.kv_used_blocks.get_or_insert_with(|| vec![None; len]);
        if col[idx] == Some(blocks) {
            return false;
        }
        col[idx] = Some(blocks);
        st.kv_used_dirty = true;
        st.dirty = true;
        true
    }

    fn apply_custom_metric_local(
        &self,
        worker: WorkerWithDpRank,
        id: MetricId,
        value: f64,
        observed_at_ms: u64,
    ) -> bool {
        let mut st = self.core.state.lock();
        let Ok(idx) = st.workers.binary_search(&worker) else {
            return false;
        };
        let col = st.ensure_custom_column(id);
        if observed_at_ms < col.observed_at_ms[idx] {
            return false;
        }
        col.values[idx] = value;
        col.observed_at_ms[idx] = observed_at_ms;
        col.dirty = true;
        st.dirty = true;
        true
    }

    fn apply_model_load_local(&self, load: ModelLoadRow, observed_at_ms: u64) -> bool {
        let mut st = self.core.state.lock();
        if observed_at_ms < st.model_load_ts {
            return false;
        }
        st.model_load_ts = observed_at_ms;
        if st.model_load == Some(load) {
            return false;
        }
        st.model_load = Some(load);
        st.dirty = true;
        true
    }
}

/// Read-only pool-state handle exposed to policies, detectors, and controllers.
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
    /// Lock-free read of the current [`PoolSnapshot`] (1 atomic load via `ArcSwap`).
    #[inline]
    pub fn latest(&self) -> Arc<PoolSnapshot> {
        self.core.latest.load_full()
    }

    /// Wait for the next published [`PoolSnapshot`]. Returns `Err(PoolStateClosed)` on router shutdown.
    pub async fn changed(&mut self) -> Result<Arc<PoolSnapshot>, PoolStateClosed> {
        self.watch_rx.changed().await.map_err(|_| PoolStateClosed)?;
        Ok(Arc::clone(&self.watch_rx.borrow_and_update()))
    }

    /// Resolve a custom metric name to its dense [`MetricId`], if already registered.
    pub fn metric_id(&self, name: &str) -> Option<MetricId> {
        self.core.registry.read().get(name)
    }

    /// Resolve a custom metric name or pre-register it so startup ordering between
    /// policy creation and engine metric ingestion never races.
    pub fn resolve_or_register_metric(&self, name: &str) -> MetricId {
        let id = self.core.registry.write().get_or_register(name);
        self.core.state.lock().ensure_custom_column(id);
        id
    }
}
