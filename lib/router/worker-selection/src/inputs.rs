// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker input groups, stored snapshots, and component-scoped borrowed views.

use std::cell::OnceCell;

use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};

use super::shared_cache::SharedCacheHits;

/// Host-owned row materialized once for the union of component input requirements.
/// One eligible rank's input columns: the row a [`CandidateRank`](super::CandidateRank)
/// yields and a policy's views read. The kernel fills it; a column outside the row's
/// `inputs` holds its default and no view exposes it.
pub struct CandidateData {
    pub worker: WorkerWithDpRank,
    /// The columns this row holds.
    pub inputs: WorkerInputs,
    /// Device, host, and disk overlap in tokens, for the best eligible cache reuse a
    /// tracked request reports; zero for untracked requests. A `u32` packs beside
    /// `inputs`, keeping the row at 128 bytes.
    pub raw_cached_tokens: u32,
    pub cache: WorkerCacheData,
    pub load: WorkerLoadInput,
    /// `Some` once the fetch column is filled, which needs the request's transfer candidates.
    pub transfer: Option<WorkerCopyInput>,
    /// The request's preference for this rank's taints, when asked for and not pinned.
    pub preferred_taint_multiplier: Option<f64>,
    /// The worker's data-parallel size, set only on prepared rows so the scheduler actor can
    /// tell a fully full worker without a config lookup. Host-only. A `u16` fits the three
    /// bytes left in the 128-byte row; no worker has more ranks than that.
    pub dp_size: u16,
}

/// Static worker info by view row. Hosts look it up only when a component asks, so rows
/// never carry it.
pub(crate) type WorkerInfoLookup<'a> = &'a dyn Fn(usize) -> WorkerInfo;

/// A borrowed view of one worker, restricted to this component's declared inputs.
#[derive(Clone, Copy)]
pub struct WorkerCandidate<'a> {
    data: &'a CandidateData,
    inputs: WorkerInputs,
    // Row passed to `info`. A u32 packs beside `inputs`, keeping the view at five words.
    row: u32,
    cache_snapshot: &'a CacheSnapshot<'a>,
    info: WorkerInfoLookup<'a>,
}

impl<'a> WorkerCandidate<'a> {
    /// A single-worker view; `info` is called with row 0.
    #[inline]
    pub(crate) fn new(
        data: &'a CandidateData,
        inputs: WorkerInputs,
        cache_snapshot: &'a CacheSnapshot<'a>,
        info: WorkerInfoLookup<'a>,
    ) -> Self {
        Self {
            data,
            inputs,
            row: 0,
            cache_snapshot,
            info,
        }
    }

    /// Worker identity is always available.
    #[inline]
    pub fn worker(self) -> WorkerWithDpRank {
        self.data.worker
    }

    /// This worker's identity and advertised capacity. Always available, with no input group
    /// to declare; the host looks it up on each call.
    #[inline]
    pub fn info(self) -> WorkerInfo {
        (self.info)(self.row as usize)
    }

    /// Read this worker's cache snapshot only when this component declared CACHE.
    #[inline]
    pub fn cache(self) -> Option<WorkerCacheInput<'a>> {
        self.inputs
            .contains(WorkerInputs::CACHE)
            .then_some(WorkerCacheInput {
                data: &self.data.cache,
                snapshot: self.cache_snapshot,
            })
    }

    /// Read this worker's load snapshot only when this component declared LOAD.
    #[inline]
    pub fn load(self) -> Option<&'a WorkerLoadInput> {
        self.inputs
            .contains(WorkerInputs::LOAD)
            .then_some(&self.data.load)
    }

    /// This worker's KV copy offer, only for a scorer that declared
    /// KV_COPY; filters and pickers do not receive it. None also means the
    /// host has no copy data for this request: no worker in the partition
    /// advertises `router_hint`, or the indexer cannot retain the matched block chain.
    #[inline]
    pub fn kv_copy(self) -> Option<WorkerCopyInput> {
        if self.inputs.contains(WorkerInputs::KV_COPY) {
            self.data.transfer
        } else {
            None
        }
    }

    /// Preferred-taint cost multiplier, only when this component declared PREFERRED_TAINT.
    /// None means no preference was supplied, access was not requested, or the host pinned the worker.
    #[inline]
    pub fn preferred_taint_multiplier(self) -> Option<f64> {
        if self.inputs.contains(WorkerInputs::PREFERRED_TAINT) {
            self.data.preferred_taint_multiplier
        } else {
            None
        }
    }

    /// Backs `experimental::resident_blocks::ResidentBlocks`, which documents the contract: the
    /// count only when this component declared RESIDENT_BLOCKS and the host has one for the rank.
    pub(crate) fn resident_block_count(self) -> Option<u64> {
        if !self.inputs.contains(WorkerInputs::RESIDENT_BLOCKS) {
            return None;
        }
        self.cache_snapshot
            .resident_blocks
            .and_then(|counts| counts.resident_blocks(self.data.worker))
    }

    /// Backs `experimental::resident_blocks::ResidentBlocks::cache_owner_blocks`: the attached
    /// cache owner's count, under the same gate as [`Self::resident_block_count`].
    pub(crate) fn cache_owner_block_count(self) -> Option<u64> {
        if !self.inputs.contains(WorkerInputs::RESIDENT_BLOCKS) {
            return None;
        }
        self.cache_snapshot
            .resident_blocks?
            .cache_owner_blocks(self.data.worker)
    }

    /// Backs `experimental::pool_state::WorkerMetrics`: the sample only when this component
    /// declared WORKER_METRICS and the host lent a snapshot that holds one for the rank.
    pub(crate) fn worker_metric_sample(
        self,
        id: dynamo_router_data_layer::MetricId,
    ) -> Option<dynamo_router_data_layer::MetricSample> {
        if !self.inputs.contains(WorkerInputs::WORKER_METRICS) {
            return None;
        }
        let pool = self.cache_snapshot.pool_snapshot?;
        let column = pool.metric_column(id)?;
        let index = match self.cache_snapshot.metric_rows {
            // A batch resolved every row once; a rank the snapshot lacks is out of range.
            Some(rows) => *rows.get(self.row as usize)? as usize,
            // A filter sees one rank at a time, before the batch exists.
            None => pool.worker_index(self.data.worker)?,
        };
        column.get(index)
    }
}

/// Borrowed candidate batch restricted to one scorer's declared inputs.
/// All scorers see the same surviving workers in the same order. Creating or iterating this
/// view does not copy rows, allocate, or change another component's access.
#[derive(Clone, Copy)]
pub struct WorkerCandidates<'a> {
    rows: &'a [CandidateData],
    inputs: WorkerInputs,
    cache_snapshot: &'a CacheSnapshot<'a>,
    // Indexed by row in `rows`.
    info: WorkerInfoLookup<'a>,
}

impl<'a> WorkerCandidates<'a> {
    #[inline]
    pub(crate) fn new(
        rows: &'a [CandidateData],
        inputs: WorkerInputs,
        cache_snapshot: &'a CacheSnapshot<'a>,
        info: WorkerInfoLookup<'a>,
    ) -> Self {
        debug_assert!(u32::try_from(rows.len()).is_ok());
        Self {
            rows,
            inputs,
            cache_snapshot,
            info,
        }
    }

    #[inline]
    fn candidate(self, row: usize, data: &'a CandidateData) -> WorkerCandidate<'a> {
        WorkerCandidate {
            data,
            inputs: self.inputs,
            row: row as u32,
            cache_snapshot: self.cache_snapshot,
            info: self.info,
        }
    }

    /// Number of surviving workers, equal to the scorer's cost-buffer length.
    #[inline]
    pub fn len(self) -> usize {
        self.rows.len()
    }

    /// Whether the batch contains no workers.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.rows.is_empty()
    }

    /// Borrow one row with this scorer's input permissions, or None for an out-of-range index.
    #[inline]
    pub fn get(self, row: usize) -> Option<WorkerCandidate<'a>> {
        self.rows.get(row).map(|data| self.candidate(row, data))
    }

    /// Iterate over the surviving workers without copying their data.
    #[inline]
    pub fn iter(
        self,
    ) -> impl ExactSizeIterator<Item = WorkerCandidate<'a>> + DoubleEndedIterator + Clone {
        self.rows
            .iter()
            .enumerate()
            .map(move |(row, data)| self.candidate(row, data))
    }
}

/// One eligible worker and its total cost after all scorers run.
#[derive(Clone, Copy)]
pub struct ScoredWorkerCandidate {
    pub(crate) worker: WorkerWithDpRank,
    pub(crate) cost: f64,
    pub(crate) preferred_taint_multiplier: Option<f64>,
}

/// Per-rank resident block counts a host lends to one selection: the blocks its indexer holds
/// for each rank. The kernel implements it over its indexer; plugins read the counts through
/// `experimental::resident_blocks`.
pub trait ResidentBlockSource {
    /// Blocks held for `worker` as of the host's last event for it, or `None` when the host has
    /// no count for the rank.
    fn resident_blocks(&self, worker: WorkerWithDpRank) -> Option<u64>;

    /// Host-pinned blocks the host's index holds for the cache owner (KVCR instance) attached
    /// to `worker`, or `None` when no owner is attached or the host has no count for it.
    fn cache_owner_blocks(&self, worker: WorkerWithDpRank) -> Option<u64>;
}

/// Request-wide facts borrowed once for all cache views in a selection.
pub struct CacheSnapshot<'a> {
    pub shared_hits: Option<&'a SharedCacheHits>,
    pub has_tier_matches: bool,
    /// Lent only when a component declared RESIDENT_BLOCKS and the host has counts.
    pub resident_blocks: Option<&'a dyn ResidentBlockSource>,
    /// Lent only when a component declared WORKER_METRICS and the host has a DataLayer snapshot.
    pub pool_snapshot: Option<&'a dynamo_router_data_layer::PoolSnapshot>,
    /// Each candidate row's position in `pool_snapshot`, resolved once for a batch so that a
    /// metric read in the row loop is an index, not a search. A row whose rank the snapshot
    /// lacks holds [`NO_SNAPSHOT_ROW`]. `None` for a view of one rank, which searches.
    pub metric_rows: Option<&'a [u32]>,
}

/// In `CacheSnapshot::metric_rows`, a candidate whose rank the pool snapshot does not hold.
/// It is out of range for every column, so a read through it is `None`.
pub(crate) const NO_SNAPSHOT_ROW: u32 = u32::MAX;

/// Fill `rows` with the position of each of `workers` in `pool`.
pub(crate) fn resolve_metric_rows(
    rows: &mut Vec<u32>,
    workers: impl Iterator<Item = WorkerWithDpRank>,
    pool: &dynamo_router_data_layer::PoolSnapshot,
) {
    rows.clear();
    rows.extend(workers.map(|worker| {
        pool.worker_index(worker)
            .map_or(NO_SNAPSHOT_ROW, |index| index as u32)
    }));
}

/// Rows and request-wide cache facts owned by a reader outside worker selection.
pub struct WorkerInputRows {
    inputs: WorkerInputs,
    rows: Vec<CandidateData>,
    // Index-aligned with `rows`. The rows outlive the worker map, so they carry each rank's
    // capacity; the rank itself is already in the row.
    capacities: Vec<WorkerCapacity>,
    shared_hits: Option<SharedCacheHits>,
    has_tier_matches: bool,
}

impl WorkerInputRows {
    #[inline]
    pub fn new(
        inputs: WorkerInputs,
        rows: Vec<CandidateData>,
        capacities: Vec<WorkerCapacity>,
        cache_snapshot: CacheSnapshot<'_>,
    ) -> Self {
        debug_assert_eq!(rows.len(), capacities.len());
        Self {
            inputs,
            rows,
            capacities,
            shared_hits: if inputs.contains(WorkerInputs::CACHE) {
                cache_snapshot.shared_hits.cloned()
            } else {
                None
            },
            has_tier_matches: cache_snapshot.has_tier_matches,
        }
    }

    /// Rows for a reader that declared no inputs.
    #[inline]
    pub fn empty() -> Self {
        Self {
            inputs: WorkerInputs::NONE,
            rows: Vec::new(),
            capacities: Vec::new(),
            shared_hits: None,
            has_tier_matches: false,
        }
    }

    /// Lend the rows as a view restricted to the declared inputs.
    pub fn read<R>(&self, read: impl FnOnce(WorkerCandidates<'_>) -> R) -> R {
        let cache_snapshot = CacheSnapshot {
            shared_hits: self.shared_hits.as_ref(),
            has_tier_matches: self.has_tier_matches,
            resident_blocks: None,
            pool_snapshot: None,
            metric_rows: None,
        };
        let info = |row: usize| WorkerInfo::new(self.rows[row].worker, self.capacities[row]);
        read(WorkerCandidates::new(
            &self.rows,
            self.inputs,
            &cache_snapshot,
            &info,
        ))
    }
}

// A classification future borrows the rows across the await on the classifier lock, so the
// rows must stay `Send + Sync` for that future to be spawned.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<WorkerInputRows>();
};

impl std::fmt::Debug for WorkerInputRows {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("WorkerInputRows")
            .field("inputs", &self.inputs)
            .field("rows", &self.rows.len())
            .finish_non_exhaustive()
    }
}

/// Numeric cache row retained in host buffers between selections.
#[derive(Clone, Copy, Default)]
pub struct WorkerCacheData {
    pub effective_overlap_blocks: f64,
    pub estimated_cached_tokens: usize,
    pub device_overlap_blocks: f64,
    pub host_overlap_blocks: f64,
    pub disk_overlap_blocks: f64,
}

/// Borrowed worker overlaps and shared-cache facts from one lookup snapshot.
/// Available only to components that declare [`WorkerInputs::CACHE`].
#[derive(Clone, Copy)]
pub struct WorkerCacheInput<'a> {
    data: &'a WorkerCacheData,
    snapshot: &'a CacheSnapshot<'a>,
}

/// Borrowed cache rows in the same order as a picker's candidates.
#[derive(Clone, Copy)]
pub struct WorkerCacheInputs<'a> {
    pub(crate) rows: &'a [WorkerCacheData],
    pub(crate) snapshot: &'a CacheSnapshot<'a>,
}

impl<'a> WorkerCacheInputs<'a> {
    /// Number of cache rows, equal to the picker candidate count.
    #[inline]
    pub fn len(self) -> usize {
        self.rows.len()
    }

    /// Whether there are no cache rows.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.rows.is_empty()
    }

    /// Borrow one cache row, or None for an out-of-range index.
    #[inline]
    pub fn get(self, row: usize) -> Option<WorkerCacheInput<'a>> {
        self.rows.get(row).map(|data| WorkerCacheInput {
            data,
            snapshot: self.snapshot,
        })
    }

    /// Iterate over cache rows without copying their data.
    #[inline]
    pub fn iter(
        self,
    ) -> impl ExactSizeIterator<Item = WorkerCacheInput<'a>> + DoubleEndedIterator + Clone {
        self.rows.iter().map(move |data| WorkerCacheInput {
            data,
            snapshot: self.snapshot,
        })
    }
}

/// Active-load values for one worker.
#[derive(Clone, Copy, Default)]
pub struct WorkerLoadInput {
    /// Whether the host observed a projection for this rank; false flags a default row.
    pub(crate) available: bool,
    pub(crate) active_prefill_tokens: usize,
    pub(crate) active_decode_blocks: usize,
    pub(crate) decode_cost_blocks: f64,
    pub(crate) active_requests: usize,
}

// Every policy copies these rows per candidate per selection. `active_decode_blocks` took the
// row from 32 to 40 bytes; the selection benches put that within noise at 10k workers, while
// narrowing the counters to `u32` cost 2-5% in per-row saturating conversions. Keep the sizes
// from drifting further without a measurement.
#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<WorkerLoadInput>() == 40);

pub use dynamo_router_protocol::columns::{WorkerInfo, WorkerInputs};
pub use dynamo_router_protocol::worker::WorkerCapacity;

/// The kind of device a worker runs on, as its registration reports it. Read through
/// [`WorkerInputView::device`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WorkerDevice {
    /// The worker runs on the host CPU.
    Cpu,
    /// The worker runs on an accelerator, such as a GPU.
    Accelerator,
}

/// A host's per-worker device lookup for the hosted path.
pub(crate) type WorkerDeviceLookup<'a> = &'a dyn Fn(WorkerId) -> Option<WorkerDevice>;

/// A worker's KV copy offer, read through [`WorkerCandidate::kv_copy`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkerCopyInput {
    /// Blocks of the prompt a copy source holds beyond this rank's local prefix, when one
    /// was chosen for the rank.
    pub(crate) source_prefix_blocks: Option<u32>,
}

/// Borrowed, index-aligned view of one custom picker's requested worker inputs.
///
/// Rows are the candidates that survived filters and scorers, in unspecified order. When the
/// router routes without KV state, rows are its selectable workers in ascending worker-ID
/// order, one per worker at data-parallel rank 0, built only if the picker calls
/// [`Self::candidates`].
#[derive(Clone, Copy)]
pub struct WorkerInputView<'a> {
    rows: PickerRows<'a>,
    cache: Option<WorkerCacheInputs<'a>>,
    load: Option<&'a [WorkerLoadInput]>,
    // Set only on the KV path, for a picker that declared RESIDENT_BLOCKS.
    resident_blocks: Option<&'a dyn ResidentBlockSource>,
    decode_progress: Option<&'a dyn crate::host::DecodeProgressSource>,
    pool_snapshot: Option<&'a dynamo_router_data_layer::PoolSnapshot>,
    // Each row's position in `pool_snapshot`; see `CacheSnapshot::metric_rows`.
    metric_rows: Option<&'a [u32]>,
}

/// Where a picker's rows come from.
#[derive(Clone, Copy)]
enum PickerRows<'a> {
    /// KV path: rows the host built for this selection.
    Materialized {
        candidates: &'a [ScoredWorkerCandidate],
        // Indexed by row in `candidates`.
        info: WorkerInfoLookup<'a>,
        // Indexed by row in `candidates`; set only for a picker that declared ACTIVE_REQUESTS.
        active_requests: Option<&'a dyn Fn(usize) -> u64>,
    },
    /// Hosted path: ascending, deduplicated worker IDs. Rows are built on the first
    /// `candidates()` call.
    Hosted {
        worker_ids: &'a [WorkerId],
        rows: &'a OnceCell<Vec<ScoredWorkerCandidate>>,
        // Keyed by worker ID; set only for a picker that declared ACTIVE_REQUESTS.
        active_requests: Option<&'a dyn Fn(WorkerId) -> u64>,
        // Keyed by worker ID; set when the host knows its workers' devices.
        devices: Option<WorkerDeviceLookup<'a>>,
    },
}

impl CandidateData {
    #[inline]
    pub(crate) fn with_inputs_from(&self, additional: &Self, inputs: WorkerInputs) -> Self {
        debug_assert_eq!(self.worker, additional.worker);
        Self {
            worker: self.worker,
            inputs,
            cache: if inputs.contains(WorkerInputs::CACHE) {
                if self.inputs.contains(WorkerInputs::CACHE) {
                    self.cache
                } else {
                    additional.cache
                }
            } else {
                WorkerCacheData::default()
            },
            load: if inputs.contains(WorkerInputs::LOAD) {
                if self.inputs.contains(WorkerInputs::LOAD) {
                    self.load
                } else {
                    additional.load
                }
            } else {
                WorkerLoadInput::default()
            },
            transfer: if inputs.contains(WorkerInputs::KV_COPY) {
                if self.inputs.contains(WorkerInputs::KV_COPY) {
                    self.transfer
                } else {
                    additional.transfer
                }
            } else {
                None
            },
            raw_cached_tokens: self.raw_cached_tokens,
            preferred_taint_multiplier: self
                .preferred_taint_multiplier
                .or(additional.preferred_taint_multiplier),
            dp_size: self.dp_size,
        }
    }
}

impl ScoredWorkerCandidate {
    /// Return this candidate's worker ID and data-parallel rank.
    #[inline]
    pub fn worker(&self) -> WorkerWithDpRank {
        self.worker
    }

    /// Return the sum of all scorer contributions for this candidate.
    #[inline]
    pub fn cost(&self) -> f64 {
        self.cost
    }

    /// Return the optional cost multiplier from preferred routing constraints when the picker
    /// requested [`WorkerInputs::PREFERRED_TAINT`].
    #[inline]
    pub fn preferred_taint_multiplier(&self) -> Option<f64> {
        self.preferred_taint_multiplier
    }
}

impl<'a> WorkerCacheInput<'a> {
    /// Unweighted shared-cache ranges in KV block positions, or None if no result was supplied.
    /// The host owns this snapshot. It does not change during the callback, and may lag engine state.
    /// Use `loadable_beyond(prefix)` for the blocks the engine can load after a worker's local
    /// prefix; `hits_beyond(prefix)` also counts hits after a gap, which the engine cannot load.
    #[inline]
    pub fn shared_hits(self) -> Option<&'a SharedCacheHits> {
        self.snapshot.shared_hits
    }

    /// Whether the request snapshot contains any tier-specific matches before worker filtering.
    /// False means only accounting estimates (or no cache data) were supplied. This describes
    /// observed matches, not worker cache capacity or whether a particular worker has a match.
    #[inline]
    pub fn has_tier_matches(self) -> bool {
        self.snapshot.has_tier_matches
    }

    /// Host accounting estimate for this worker, in weighted KV blocks and rounded tokens.
    /// Lower-tier matches use the host's cache weights. Missing estimates are zero;
    /// neither value is clamped to prompt length. This is the current lookup snapshot,
    /// not a count of physically resident GPU tokens. Policy scores do not alter it.
    #[inline]
    pub fn accounting_cache_estimate(&self) -> (f64, usize) {
        (
            self.data.effective_overlap_blocks,
            self.data.estimated_cached_tokens,
        )
    }

    /// Return device-resident prefix overlap in KV blocks.
    #[inline]
    pub fn device_overlap_blocks(&self) -> f64 {
        self.data.device_overlap_blocks
    }

    /// Return host-pinned prefix overlap in KV blocks.
    #[inline]
    pub fn host_overlap_blocks(&self) -> f64 {
        self.data.host_overlap_blocks
    }

    /// Return disk prefix overlap in KV blocks.
    #[inline]
    pub fn disk_overlap_blocks(&self) -> f64 {
        self.data.disk_overlap_blocks
    }
}

impl dynamo_slot_tracker::RankLoad for WorkerLoadInput {
    #[inline]
    fn active_prefill_tokens(&self) -> usize {
        self.active_prefill_tokens
    }

    #[inline]
    fn active_decode_blocks(&self) -> usize {
        self.active_decode_blocks
    }
}

impl WorkerLoadInput {
    /// Whether the host supplied a load projection for this worker in this selection.
    /// False distinguishes a missing observation from an observed idle worker.
    #[inline]
    pub fn is_available(&self) -> bool {
        self.available
    }

    /// Return the tokens active in this worker's prefill stage.
    #[inline]
    pub fn active_prefill_tokens(&self) -> usize {
        self.active_prefill_tokens
    }

    /// Return the KV blocks this worker's active requests hold. Unlike
    /// [`decode_cost_blocks`](Self::decode_cost_blocks), this excludes the incoming request.
    /// Counts each request's prompt blocks, plus the blocks generation adds only when the
    /// router runs with `--router-track-output-blocks` (off by default). Zero when the router
    /// runs with `--no-router-track-active-blocks`, as the prefill KV router always does.
    #[inline]
    pub fn active_decode_blocks(&self) -> usize {
        self.active_decode_blocks
    }

    /// Return the projected active decode footprint in KV blocks, including the incoming
    /// request's blocks not already active on this worker.
    #[inline]
    pub fn decode_cost_blocks(&self) -> f64 {
        self.decode_cost_blocks
    }

    /// Return this worker's active request count.
    #[inline]
    pub fn active_requests(&self) -> usize {
        self.active_requests
    }
}

impl WorkerCopyInput {
    /// Root-aligned prefix, in blocks, held by the source this worker would
    /// fetch from, and so the prefix it holds after the fetch. None when no
    /// eligible source holds more than this worker's device and host-pinned
    /// prefix, the `CACHE` inputs' `device_overlap_blocks() + host_overlap_blocks()`.
    ///
    /// The host chooses the source by its copy rules: the same hint worker
    /// type, neither this worker nor a cache owner attached to it, and, when
    /// this worker sets a KV transfer domain, its topology island (`preferred`
    /// enforcement falls back to another island). This is the copy offer for
    /// this worker; hint policies decide whether a booking sends it. A copy is
    /// best effort: the source may no longer hold the blocks when it runs.
    #[inline]
    pub fn source_prefix_blocks(&self) -> Option<u32> {
        self.source_prefix_blocks
    }
}

impl<'a> WorkerInputView<'a> {
    /// A view over rows the KV path built for this selection.
    pub(crate) fn materialized(
        candidates: &'a [ScoredWorkerCandidate],
        cache: Option<WorkerCacheInputs<'a>>,
        load: Option<&'a [WorkerLoadInput]>,
        active_requests: Option<&'a dyn Fn(usize) -> u64>,
        info: WorkerInfoLookup<'a>,
        resident_blocks: Option<&'a dyn ResidentBlockSource>,
    ) -> Self {
        Self {
            rows: PickerRows::Materialized {
                candidates,
                info,
                active_requests,
            },
            cache,
            load,
            resident_blocks,
            decode_progress: None,
            pool_snapshot: None,
            metric_rows: None,
        }
    }

    /// A hosted view over ascending, deduplicated `worker_ids`, building rows into `rows`
    /// only when the picker asks for them. Hosted selection has no cache or load inputs.
    pub(crate) fn hosted(
        worker_ids: &'a [WorkerId],
        rows: &'a OnceCell<Vec<ScoredWorkerCandidate>>,
        active_requests: Option<&'a dyn Fn(WorkerId) -> u64>,
        devices: Option<WorkerDeviceLookup<'a>>,
    ) -> Self {
        Self {
            rows: PickerRows::Hosted {
                worker_ids,
                rows,
                active_requests,
                devices,
            },
            cache: None,
            load: None,
            resident_blocks: None,
            decode_progress: None,
            pool_snapshot: None,
            metric_rows: None,
        }
    }

    pub(crate) fn with_decode_progress(
        mut self,
        progress: Option<&'a dyn crate::host::DecodeProgressSource>,
    ) -> Self {
        self.decode_progress = progress;
        self
    }

    pub(crate) fn with_pool_snapshot(
        mut self,
        snapshot: Option<&'a dynamo_router_data_layer::PoolSnapshot>,
        metric_rows: Option<&'a [u32]>,
    ) -> Self {
        self.pool_snapshot = snapshot;
        self.metric_rows = metric_rows;
        self
    }

    pub(crate) fn decode_progress_for_row(
        self,
        row: usize,
    ) -> Option<dynamo_slot_tracker::host::DecodeProgress> {
        self.decode_progress?
            .complete(self.progress_worker_for_row(row)?)
    }

    pub(crate) fn partial_decode_progress_for_row(
        self,
        row: usize,
    ) -> Option<dynamo_slot_tracker::host::PartialDecodeProgress> {
        self.decode_progress?
            .partial(self.progress_worker_for_row(row)?)
    }

    fn progress_worker_for_row(self, row: usize) -> Option<WorkerWithDpRank> {
        let PickerRows::Materialized { candidates, .. } = self.rows else {
            return None;
        };
        Some(candidates.get(row)?.worker)
    }

    /// Number of rows, equal to the length of [`Self::candidates`].
    #[inline]
    pub fn len(self) -> usize {
        match self.rows {
            PickerRows::Materialized { candidates, .. } => candidates.len(),
            PickerRows::Hosted { worker_ids, .. } => worker_ids.len(),
        }
    }

    /// Whether there are no rows.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Return the eligible candidates and their total costs. When the router routes without
    /// KV state, it builds these rows on the first call, each with cost 0 and no preferred-taint
    /// multiplier; a picker that needs only [`Self::len`] and row indexes need not call it.
    #[inline]
    pub fn candidates(self) -> &'a [ScoredWorkerCandidate] {
        match self.rows {
            PickerRows::Materialized { candidates, .. } => candidates,
            PickerRows::Hosted {
                worker_ids, rows, ..
            } => rows.get_or_init(|| {
                worker_ids
                    .iter()
                    .map(|&worker_id| ScoredWorkerCandidate {
                        worker: WorkerWithDpRank::from_worker_id(worker_id),
                        cost: 0.0,
                        preferred_taint_multiplier: None,
                    })
                    .collect()
            }),
        }
    }

    /// Return index-aligned KV-cache inputs when the picker requested them. Always None when
    /// the router routes without KV state.
    #[inline]
    pub fn cache(self) -> Option<WorkerCacheInputs<'a>> {
        self.cache
    }

    /// Return index-aligned active-load inputs when the picker requested them. Always None
    /// when the router routes without KV state.
    #[inline]
    pub fn load(self) -> Option<&'a [WorkerLoadInput]> {
        self.load
    }

    /// Return static info for the candidate at `row`, or None for an out-of-range row.
    /// Always available, with no input group to declare; the host looks it up on each call.
    /// When the router routes without KV state, the capacity is always unreported.
    #[inline]
    pub fn info(self, row: usize) -> Option<WorkerInfo> {
        match self.rows {
            PickerRows::Materialized {
                candidates, info, ..
            } => (row < candidates.len()).then(|| info(row)),
            PickerRows::Hosted { worker_ids, .. } => worker_ids.get(row).map(|&worker_id| {
                WorkerInfo::new(
                    WorkerWithDpRank::from_worker_id(worker_id),
                    WorkerCapacity::default(),
                )
            }),
        }
    }

    /// Return the number of requests active on the worker at `row`, when the picker declared
    /// [`WorkerInputs::ACTIVE_REQUESTS`]. The host looks the count up on each call, so a
    /// picker pays only for the rows it reads. A worker with nothing in flight reads `Some(0)`;
    /// None means the picker did not declare the group or `row` is out of range.
    pub fn active_requests(self, row: usize) -> Option<u64> {
        match self.rows {
            PickerRows::Materialized {
                candidates,
                active_requests,
                ..
            } => {
                let active_requests = active_requests?;
                (row < candidates.len()).then(|| active_requests(row))
            }
            PickerRows::Hosted {
                worker_ids,
                active_requests,
                ..
            } => {
                let active_requests = active_requests?;
                worker_ids
                    .get(row)
                    .map(|&worker_id| active_requests(worker_id))
            }
        }
    }

    /// Return the device the worker at `row` runs on, as its registration reports it. Always
    /// available, with no input group to declare; the host looks it up on each call. None when
    /// `row` is out of range, the worker reports no device, or the host supplies no devices,
    /// as the KV path never does.
    pub fn device(self, row: usize) -> Option<WorkerDevice> {
        match self.rows {
            PickerRows::Materialized { .. } => None,
            PickerRows::Hosted {
                worker_ids,
                devices,
                ..
            } => {
                let devices = devices?;
                devices(*worker_ids.get(row)?)
            }
        }
    }

    /// Backs `experimental::resident_blocks::ResidentBlocksByRow`: the count for candidate `row`
    /// when the picker declared RESIDENT_BLOCKS, or None for an out-of-range row.
    pub(crate) fn resident_block_count(self, row: usize) -> Option<u64> {
        let counts = self.resident_blocks?;
        self.candidates()
            .get(row)
            .and_then(|candidate| counts.resident_blocks(candidate.worker))
    }

    /// Backs `experimental::resident_blocks::ResidentBlocksByRow::cache_owner_blocks`: the
    /// attached cache owner's count for candidate `row`, under the same gate as
    /// [`Self::resident_block_count`].
    pub(crate) fn cache_owner_block_count(self, row: usize) -> Option<u64> {
        let counts = self.resident_blocks?;
        counts.cache_owner_blocks(self.candidates().get(row)?.worker)
    }

    /// Backs `experimental::pool_state::WorkerMetricsByRow`; the snapshot is lent only to a
    /// picker that declared WORKER_METRICS.
    pub(crate) fn worker_metric_sample(
        self,
        row: usize,
        id: dynamo_router_data_layer::MetricId,
    ) -> Option<dynamo_router_data_layer::MetricSample> {
        let pool = self.pool_snapshot?;
        let column = pool.metric_column(id)?;
        let index = match self.metric_rows {
            Some(rows) => *rows.get(row)? as usize,
            None => pool.worker_index(self.candidates().get(row)?.worker)?,
        };
        column.get(index)
    }
}
