// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Instant;

use dynamo_kv_events::event::{KvCacheEventData, RouterEvent};
use dynamo_kv_events::residency::StorageTier;
use dynamo_kv_hashing::LocalBlockHash;
use dynamo_kv_hashing::routing::compute_seq_hash_for_block;
use dynamo_kv_indexer::host::{
    Indexer, KvIndexerInterface, KvRouterError, LowerTierIndexers, LowerTierMatchDetails,
    LowerTierQueryOptions, ObservationError, SyncIndexer, ThreadPoolIndexer,
    ThreadPoolObservationPlan, TieredMatchDetails, max_reusable_blocks,
    query_lower_tiers_with_options,
};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use serde::Serialize;
use tokio::sync::oneshot;

use dynamo_bench::kv_router_common::clock::{BenchmarkClock, elapsed_ns};
use dynamo_bench::kv_router_common::fixed_lane::{EMPTY_OPERATION_ID, FixedLane, LaneOverflow};
pub use dynamo_bench::kv_router_common::issuer::parse_cpu_list;
use dynamo_bench::kv_router_common::issuer::{contiguous_worker_issuer, pin_current_thread};

use super::mooncake_lower_tier::{
    Allocator, Footprint, LowerTierRun, cache_owner, footprint, routing_snapshot,
};
use super::mooncake_recurrent::checkpoint_tag;
use super::mooncake_shared::{
    HostTierTotals, MooncakeTraceTotals, PreparedMooncakeBenchmark, WorkerTraceEntry,
};

const RESULT_SCHEMA_VERSION: u32 = 4;

#[derive(Clone, Debug)]
pub struct OpenLoopConfig {
    pub query_lanes: usize,
    pub issuer_threads: usize,
    pub spin_us: u64,
    pub issue_lag_diagnostic_threshold_us: u64,
    pub pre_run_quiescence_ms: u64,
    pub issuer_cpus: Vec<usize>,
    pub query_issuer_cpu: Option<usize>,
    pub backend_cpus: Vec<usize>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum OperationKind {
    #[default]
    Query,
    Event,
    /// A host-tier event, enqueued as the router enqueues it, or a checkpoint event, applied
    /// as the router applies it. Neither has a per-event completion.
    LowerTierEvent,
}

#[derive(Clone, Copy, Debug, Default)]
struct QuerySpec {
    start: u32,
    len: u32,
    /// The most blocks the engine can reuse for the prompt, as the scheduler derives it from
    /// the prompt's token count. It caps hybrid workers in the router's lookup.
    reusable: u32,
    /// The worker the trace sent the request to.
    worker: u32,
    valid: bool,
}

#[derive(Debug)]
struct QueryCorpus {
    hashes: Box<[LocalBlockHash]>,
    specs: Box<[QuerySpec]>,
}

// Match the inline dispatch representation so preparation only moves events.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub(crate) enum MooncakeOperationPayload {
    Query,
    Event(RouterEvent),
}

#[derive(Debug)]
pub(crate) struct MooncakeLogicalOperation {
    pub(crate) id: u32,
    pub(crate) deadline_ns: u64,
    pub(crate) worker_id: u64,
    pub(crate) source_ordinal: usize,
    pub(crate) payload: MooncakeOperationPayload,
}

impl MooncakeLogicalOperation {
    fn priority(&self) -> u8 {
        match self.payload {
            MooncakeOperationPayload::Query => 0,
            MooncakeOperationPayload::Event(_) => 1,
        }
    }
}

#[derive(Debug)]
pub(crate) struct PreparedMooncakeCorpus {
    pub(crate) operations: Vec<MooncakeLogicalOperation>,
    query_corpus: QueryCorpus,
    expected_events_by_worker: Vec<(u64, usize)>,
    totals: MooncakeTraceTotals,
    benchmark_duration_ns: u64,
    block_size: u32,
}

#[cfg(test)]
#[allow(dead_code)]
impl PreparedMooncakeCorpus {
    pub(crate) fn query_hashes(&self, operation_id: u32) -> anyhow::Result<&[LocalBlockHash]> {
        let spec = self
            .query_corpus
            .specs
            .get(operation_id as usize)
            .filter(|spec| spec.valid)
            .ok_or_else(|| anyhow::anyhow!("operation {operation_id} is not a prepared query"))?;
        let start = spec.start as usize;
        let end = start
            .checked_add(spec.len as usize)
            .ok_or_else(|| anyhow::anyhow!("query {operation_id} hash range overflow"))?;
        self.query_corpus.hashes.get(start..end).ok_or_else(|| {
            anyhow::anyhow!(
                "query {operation_id} hash range {start}..{end} exceeds the flattened slab"
            )
        })
    }

    pub(crate) fn test_block_totals(&self) -> (usize, usize) {
        (self.totals.request_blocks, self.totals.event_blocks())
    }
}

// Keep per-event box deallocation out of the timed issuer.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
enum DispatchPayload {
    Query { lane: usize },
    Event(RouterEvent),
}

#[derive(Debug)]
struct DispatchEntry {
    id: u32,
    deadline_ns: u64,
    deadline_group: u32,
    worker_id: u64,
    payload: DispatchPayload,
}

#[derive(Debug)]
pub struct PreparedOpenLoopTrial {
    dispatch: Vec<DispatchEntry>,
    query_corpus: Arc<QueryCorpus>,
    operation_workers: Box<[u64]>,
    lane_capacities: Vec<usize>,
    expected_events_by_worker: Vec<(u64, usize)>,
    deadline_query_counts: Vec<u32>,
    totals: MooncakeTraceTotals,
    benchmark_duration_ns: u64,
    block_size: u32,
}

impl PreparedOpenLoopTrial {
    /// Declare the trial's workers as hybrid on `router`, and wait until the router lists
    /// them. Nothing for a router that is not hybrid.
    ///
    /// The first declaration starts the threads of the router's checkpoint lanes, and a thread
    /// inherits the CPU mask of the thread that starts it. A caller that pins itself to the
    /// query-issuer CPU for the run calls this first, so the lanes get the backend's CPUs.
    /// [`run_open_loop`] declares the fleet again, which changes nothing for a listed worker.
    pub async fn declare_hybrid_fleet(&self, router: &RouterRun) -> anyhow::Result<()> {
        if !router.hybrid {
            return Ok(());
        }
        // In one call, as the frontend's reconciler declares a fleet.
        let fleet: Vec<_> = self
            .expected_events_by_worker
            .iter()
            .map(|&(worker, _)| WorkerWithDpRank::new(worker, 0))
            .collect();
        router.indexer.declare_recurrent_layouts(&fleet);
        // Every worker is hybrid before the first lookup.
        if let Some(table) = router.checkpoint_table() {
            table.flush_checkpoints().await?;
        }
        Ok(())
    }

    fn page_touch_untimed(&self) {
        let mut checksum = self.benchmark_duration_ns;
        checksum ^= u64::from(self.block_size);
        for hash in &self.query_corpus.hashes {
            checksum ^= hash.0;
        }
        for spec in &self.query_corpus.specs {
            checksum ^= u64::from(spec.start)
                ^ u64::from(spec.len)
                ^ u64::from(spec.reusable)
                ^ u64::from(u8::from(spec.valid));
        }
        for entry in &self.dispatch {
            checksum ^= entry.deadline_ns
                ^ entry.worker_id
                ^ u64::from(entry.id)
                ^ u64::from(entry.deadline_group);
            match &entry.payload {
                DispatchPayload::Query { lane } => checksum ^= *lane as u64,
                DispatchPayload::Event(event) => {
                    checksum ^= event.worker_id ^ event.event.event_id;
                    match &event.event.data {
                        KvCacheEventData::Stored(store) => {
                            for block in &store.blocks {
                                checksum ^= block.block_hash.0 ^ block.tokens_hash.0;
                            }
                        }
                        KvCacheEventData::Removed(remove) => {
                            for hash in &remove.block_hashes {
                                checksum ^= hash.0;
                            }
                        }
                        KvCacheEventData::Cleared => {}
                    }
                }
            }
        }
        for &worker_id in &self.operation_workers {
            checksum ^= worker_id;
        }
        for &capacity in &self.lane_capacities {
            checksum ^= capacity as u64;
        }
        for &(worker_id, event_count) in &self.expected_events_by_worker {
            checksum ^= worker_id ^ event_count as u64;
        }
        for &query_count in &self.deadline_query_counts {
            checksum ^= u64::from(query_count);
        }
        checksum ^= self.totals.requests as u64
            ^ self.totals.stored_events as u64
            ^ self.totals.removed_events as u64
            ^ self.totals.cleared_events as u64
            ^ self.totals.request_blocks as u64
            ^ self.totals.stored_blocks as u64
            ^ self.totals.removed_blocks as u64;
        black_box(checksum);
    }
}

pub(crate) fn prepare_mooncake_corpus(
    prepared: PreparedMooncakeBenchmark,
    inference_worker_duplication_factor: usize,
) -> anyhow::Result<PreparedMooncakeCorpus> {
    let num_trace_workers = prepared.worker_traces.len();
    let estimated_ops = prepared
        .worker_traces
        .iter()
        .map(Vec::len)
        .sum::<usize>()
        .checked_mul(inference_worker_duplication_factor)
        .ok_or_else(|| anyhow::anyhow!("open-loop operation count overflow"))?;
    if estimated_ops >= EMPTY_OPERATION_ID as usize {
        anyhow::bail!("open-loop corpus exceeds the u32 operation-ID space");
    }

    let mut operations = Vec::with_capacity(estimated_ops);
    let mut hash_slab = Vec::with_capacity(
        prepared
            .totals
            .request_blocks
            .saturating_mul(inference_worker_duplication_factor),
    );
    let mut events_by_worker = BTreeMap::<u64, usize>::new();

    for replica in 0..inference_worker_duplication_factor {
        for (base_worker, trace) in prepared.worker_traces.iter().enumerate() {
            let worker_id = (base_worker + replica * num_trace_workers) as u64;
            events_by_worker.entry(worker_id).or_default();
            for (source_ordinal, entry) in trace.iter().enumerate() {
                let deadline_ns = entry.timestamp_us.saturating_mul(1_000);
                let (payload, query_spec) = match &entry.entry {
                    WorkerTraceEntry::Request {
                        hashes,
                        input_length,
                    } => {
                        let start = u32::try_from(hash_slab.len())?;
                        let len = u32::try_from(hashes.len())?;
                        let reusable = max_reusable_blocks(*input_length, prepared.block_size);
                        hash_slab.extend_from_slice(hashes);
                        (
                            MooncakeOperationPayload::Query,
                            QuerySpec {
                                start,
                                len,
                                reusable: u32::try_from(reusable)?,
                                worker: u32::try_from(worker_id)?,
                                valid: true,
                            },
                        )
                    }
                    WorkerTraceEntry::Event {
                        event,
                        storage_tier,
                        cache_owner: owned,
                    } => {
                        // Only device events are observed; host events have no completions.
                        if storage_tier.is_gpu() {
                            *events_by_worker.entry(worker_id).or_default() += 1;
                        }
                        let event = if *owned {
                            RouterEvent::with_cache_owner(
                                worker_id,
                                event.clone(),
                                *storage_tier,
                                cache_owner(worker_id),
                            )
                        } else {
                            RouterEvent::with_storage_tier(worker_id, event.clone(), *storage_tier)
                        };
                        (MooncakeOperationPayload::Event(event), QuerySpec::default())
                    }
                    // The router applies checkpoint events itself, so they are not observed.
                    WorkerTraceEntry::Checkpoint {
                        event,
                        storage_tier,
                    } => (
                        MooncakeOperationPayload::Event(
                            RouterEvent::with_storage_tier(worker_id, event.clone(), *storage_tier)
                                .with_kv_cache_group(checkpoint_tag()),
                        ),
                        QuerySpec::default(),
                    ),
                };
                operations.push((
                    MooncakeLogicalOperation {
                        id: 0,
                        deadline_ns,
                        worker_id,
                        source_ordinal,
                        payload,
                    },
                    query_spec,
                ));
            }
        }
    }

    operations.sort_by_key(|(entry, _)| {
        (
            entry.deadline_ns,
            entry.priority(),
            entry.worker_id,
            entry.source_ordinal,
        )
    });

    let mut specs = vec![QuerySpec::default(); operations.len()].into_boxed_slice();
    for (id, (entry, query_spec)) in operations.iter_mut().enumerate() {
        entry.id = id as u32;
        if query_spec.valid {
            specs[id] = *query_spec;
        }
    }
    let operations = operations
        .into_iter()
        .map(|(entry, _)| entry)
        .collect::<Vec<_>>();

    Ok(PreparedMooncakeCorpus {
        operations,
        query_corpus: QueryCorpus {
            hashes: hash_slab.into_boxed_slice(),
            specs,
        },
        expected_events_by_worker: events_by_worker.into_iter().collect(),
        totals: prepared
            .totals
            .expanded(inference_worker_duplication_factor),
        benchmark_duration_ns: prepared.benchmark_duration_ms.saturating_mul(1_000_000),
        block_size: prepared.block_size,
    })
}

pub(crate) fn prepare_open_loop_trial(
    corpus: PreparedMooncakeCorpus,
    query_lanes: usize,
) -> anyhow::Result<PreparedOpenLoopTrial> {
    if query_lanes == 0 {
        anyhow::bail!("open-loop query lane count must be positive");
    }
    if query_lanes > u16::MAX as usize {
        anyhow::bail!("open-loop query lane count exceeds the u16 queue-ID space");
    }

    let PreparedMooncakeCorpus {
        operations,
        query_corpus,
        expected_events_by_worker,
        totals,
        benchmark_duration_ns,
        block_size,
    } = corpus;
    let mut dispatch = Vec::with_capacity(operations.len());
    let mut operation_workers = Vec::with_capacity(operations.len());
    let mut lane_capacities = vec![0usize; query_lanes];
    let mut deadline_query_counts = Vec::<u32>::new();
    let mut previous_deadline = None;

    for operation in operations {
        operation_workers.push(operation.worker_id);
        if previous_deadline != Some(operation.deadline_ns) {
            previous_deadline = Some(operation.deadline_ns);
            deadline_query_counts.push(0);
        }
        let deadline_group = deadline_query_counts.len() - 1;
        let payload = match operation.payload {
            MooncakeOperationPayload::Query => {
                let lane = operation.worker_id as usize % query_lanes;
                lane_capacities[lane] += 1;
                deadline_query_counts[deadline_group] =
                    deadline_query_counts[deadline_group].saturating_add(1);
                DispatchPayload::Query { lane }
            }
            MooncakeOperationPayload::Event(event) => DispatchPayload::Event(event),
        };
        dispatch.push(DispatchEntry {
            id: operation.id,
            deadline_ns: operation.deadline_ns,
            deadline_group: deadline_group as u32,
            worker_id: operation.worker_id,
            payload,
        });
    }

    Ok(PreparedOpenLoopTrial {
        dispatch,
        query_corpus: Arc::new(query_corpus),
        operation_workers: operation_workers.into_boxed_slice(),
        lane_capacities,
        expected_events_by_worker,
        deadline_query_counts,
        totals,
        benchmark_duration_ns,
        block_size,
    })
}

/// The router's own lookup over the benchmarked CRTC (`--router-lookup`): an
/// `Indexer::Concurrent`, queried as the scheduler queries it.
pub struct RouterRun {
    pub indexer: Indexer,
    /// Keep the KV transfer chain, as the router does for workers that advertise router hints.
    pub retain_kv_transfer_chain: bool,
    /// Every worker is a hybrid worker: it declares its recurrent layout before the run and
    /// publishes checkpoint events during it (`--recurrent-checkpoints`).
    pub hybrid: bool,
    /// The indexer has a predict-on-route side indexer, and every request is recorded on it
    /// as a routing decision (`--router-predicted-ttl-secs`).
    pub records_decisions: bool,
}

impl RouterRun {
    /// The lower tier of a hybrid run, which holds the router's checkpoint table.
    fn checkpoint_table(&self) -> Option<&LowerTierIndexers> {
        match &self.indexer {
            Indexer::Single { lower_tier, .. } | Indexer::Concurrent { lower_tier, .. }
                if self.hybrid =>
            {
                Some(lower_tier)
            }
            _ => None,
        }
    }

    /// One lookup, as the scheduler makes it. `reusable_blocks` is the most blocks the engine
    /// can reuse for the prompt.
    async fn lookup(
        &self,
        hashes: &[LocalBlockHash],
        reusable_blocks: u32,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        self.indexer
            .find_tiered_matches_ref_with_limit(
                hashes,
                LowerTierQueryOptions {
                    retain_kv_transfer_chain: self.retain_kv_transfer_chain,
                },
                Some(reusable_blocks as usize),
            )
            .await
    }

    /// Record the request as a routing decision to the worker the trace sent it to, as the
    /// router does once it has picked a worker.
    async fn record_decision(&self, worker: u32, hashes: &[LocalBlockHash]) {
        self.indexer
            .record_hashed_routing_decision(
                WorkerWithDpRank::new(u64::from(worker), 0),
                hashes.to_vec(),
                compute_seq_hash_for_block(hashes),
            )
            .await
            .expect("the side indexer accepts routing decisions for the whole run");
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct QueryCompletion {
    id: u32,
    started_ns: u64,
    finished_ns: u64,
    success: bool,
    /// The lower-tier part of the lookup, and whether it found blocks past the device prefix.
    lower_tier_ns: u64,
    lower_tier_hit: bool,
    /// Device blocks the router's lookup credited, summed over workers.
    device_blocks: u64,
}

impl QueryCompletion {
    /// A `--router-lookup` completion, without its finish time. The lookup is one call, so its
    /// lower-tier part is not timed apart.
    fn routed(
        id: u32,
        started_ns: u64,
        tiered: &Result<TieredMatchDetails, KvRouterError>,
    ) -> Self {
        let Ok(tiered) = tiered else {
            return Self {
                id,
                started_ns,
                ..Self::default()
            };
        };
        Self {
            id,
            started_ns,
            finished_ns: 0,
            success: true,
            lower_tier_ns: 0,
            lower_tier_hit: tiered
                .lower_tier
                .values()
                .any(|details| details.hits.values().any(|&hits| hits > 0)),
            device_blocks: tiered
                .device
                .overlap_scores
                .scores
                .values()
                .map(|&blocks| u64::from(blocks))
                .sum(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum QueryLaneFailure {
    #[default]
    None,
    InvalidOperationId,
    InvalidHashRange,
    MissingPublishedId,
    CompletionOverflow,
}

struct QueryLaneResult {
    completions: Box<[QueryCompletion]>,
    written: usize,
    failure: QueryLaneFailure,
    /// When the lane's last routing decision was recorded, if it recorded any. A lookup's
    /// completion is taken before its decision is recorded, so the run ends here at the
    /// earliest.
    last_recorded_ns: Option<u64>,
}

/// One routing lookup, as the router makes it: CRTC alone, or the device match seeding the
/// lower-tier walk (`LookupPipeline::find_matches_by_tier`). With a lower tier, returns when its
/// walk started and what it found.
fn lookup<T: SyncIndexer>(
    indexer: &ThreadPoolIndexer<T>,
    lower_tier: Option<&LowerTierRun<T>>,
    hashes: &[LocalBlockHash],
    epoch: Instant,
) -> Option<(
    u64,
    std::collections::HashMap<StorageTier, LowerTierMatchDetails>,
)> {
    let Some(lower) = lower_tier else {
        black_box(indexer.backend().find_matches(hashes, false));
        return None;
    };
    let device = (lower.device_details)(
        indexer.backend(),
        hashes,
        lower.options.retain_kv_transfer_chain,
    );
    let started_ns = elapsed_ns(epoch);
    let tiers = query_lower_tiers_with_options(&lower.indexers, hashes, &device, lower.options);
    Some((started_ns, black_box(tiers)))
}

async fn query_lane_worker<T: SyncIndexer>(
    indexer: Arc<ThreadPoolIndexer<T>>,
    lower_tier: Option<Arc<LowerTierRun<T>>>,
    router: Option<Arc<RouterRun>>,
    lane: Arc<FixedLane>,
    corpus: Arc<QueryCorpus>,
    epoch: Instant,
    ready: oneshot::Sender<()>,
) -> QueryLaneResult {
    let mut completions = vec![QueryCompletion::default(); lane.capacity()].into_boxed_slice();
    let mut consumed = 0usize;
    let mut failure = QueryLaneFailure::None;
    let mut last_recorded_ns = None;
    let _ = ready.send(());
    loop {
        let published = lane.published();
        while consumed < published {
            let id = lane.id(consumed);
            if id == EMPTY_OPERATION_ID {
                failure = QueryLaneFailure::MissingPublishedId;
                break;
            }
            let Some(spec) = corpus.specs.get(id as usize).copied() else {
                failure = QueryLaneFailure::InvalidOperationId;
                break;
            };
            let start = spec.start as usize;
            let end = start.saturating_add(spec.len as usize);
            let Some(hashes) = corpus.hashes.get(start..end).filter(|_| spec.valid) else {
                failure = QueryLaneFailure::InvalidHashRange;
                break;
            };
            let Some(slot) = completions.get_mut(consumed) else {
                failure = QueryLaneFailure::CompletionOverflow;
                break;
            };
            let started_ns = elapsed_ns(epoch);
            if let Some(router) = &router {
                let tiered = black_box(router.lookup(hashes, spec.reusable).await);
                let looked_up_ns = elapsed_ns(epoch);
                let mut completion = QueryCompletion::routed(id, started_ns, &tiered);
                // The scheduler drops the result once it has read it, so the lookup's time
                // includes the drop. Reading it here is the benchmark's own work.
                let read_ns = elapsed_ns(epoch);
                drop(tiered);
                completion.finished_ns =
                    looked_up_ns.saturating_add(elapsed_ns(epoch).saturating_sub(read_ns));
                *slot = completion;
                consumed += 1;
                // After the lookup's time: the router records a decision once it has one.
                if router.records_decisions {
                    router.record_decision(spec.worker, hashes).await;
                    last_recorded_ns = Some(elapsed_ns(epoch));
                }
                continue;
            }
            let lower = lookup(&indexer, lower_tier.as_deref(), hashes, epoch);
            let finished_ns = elapsed_ns(epoch);
            let (lower_tier_ns, lower_tier_hit) =
                lower.map_or((0, false), |(lower_started, tiers)| {
                    let hit = tiers
                        .values()
                        .any(|details| details.hits.values().any(|&hits| hits > 0));
                    (finished_ns.saturating_sub(lower_started), hit)
                });
            *slot = QueryCompletion {
                id,
                started_ns,
                finished_ns,
                success: true,
                lower_tier_ns,
                lower_tier_hit,
                device_blocks: 0,
            };
            consumed += 1;
        }

        if failure != QueryLaneFailure::None {
            break;
        }
        if !lane.wait_for_more(consumed).await {
            break;
        }
    }

    QueryLaneResult {
        completions,
        written: consumed,
        failure,
        last_recorded_ns,
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct IssueRecord {
    scheduled_ns: u64,
    accepted_ns: u64,
    queue_id: u16,
    kind: OperationKind,
    accepted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IssuerFailure {
    QueryLaneOverflow,
    Observation,
    Affinity,
    DispatchMismatch,
    PeerFailed,
}

impl From<LaneOverflow> for IssuerFailure {
    fn from(_: LaneOverflow) -> Self {
        IssuerFailure::QueryLaneOverflow
    }
}

#[derive(Clone, Copy, Debug)]
struct LocalIssueRecord {
    id: u32,
    record: IssueRecord,
}

impl Default for LocalIssueRecord {
    fn default() -> Self {
        Self {
            id: EMPTY_OPERATION_ID,
            record: IssueRecord::default(),
        }
    }
}

struct IssuerOutput {
    records: Box<[LocalIssueRecord]>,
    written: usize,
    issuer_cpu_ns: u64,
    failure: Option<IssuerFailure>,
}

struct IssuerStorage {
    records: Box<[LocalIssueRecord]>,
    written: usize,
    lane_cursors: Box<[usize]>,
    touched_flags: Box<[bool]>,
    touched_lanes: Vec<usize>,
}

impl IssuerStorage {
    fn new(operation_count: usize, lane_count: usize) -> Self {
        Self {
            records: vec![LocalIssueRecord::default(); operation_count].into_boxed_slice(),
            written: 0,
            lane_cursors: vec![0; lane_count].into_boxed_slice(),
            touched_flags: vec![false; lane_count].into_boxed_slice(),
            touched_lanes: Vec::with_capacity(lane_count),
        }
    }

    fn record(&mut self, id: u32, record: IssueRecord) -> Result<(), IssuerFailure> {
        let Some(slot) = self.records.get_mut(self.written) else {
            return Err(IssuerFailure::DispatchMismatch);
        };
        *slot = LocalIssueRecord { id, record };
        self.written += 1;
        Ok(())
    }
}

struct IssuerAnalysisInput {
    records: Box<[IssueRecord]>,
    producer_stop_ns: u64,
    issuer_cpu_ns: u64,
    failure: Option<IssuerFailure>,
}

struct QueryIssuerContext<'a> {
    lanes: &'a [Arc<FixedLane>],
    deadline_ready: &'a [AtomicBool],
    peer_failed: &'a AtomicBool,
    clock: &'a BenchmarkClock,
    start_ns: u64,
}

struct EventIssuerContext<'a, T: SyncIndexer> {
    indexer: &'a ThreadPoolIndexer<T>,
    lower_tier: Option<&'a LowerTierIndexers>,
    /// A hybrid run's router, which takes the run's checkpoint events.
    router: Option<&'a Indexer>,
    /// The router of a run with a predict-on-route side indexer, whose gate notes the arrival
    /// of every event, as the router's event methods do.
    predicting_router: Option<&'a Indexer>,
    deadline_ready: &'a [AtomicBool],
    peer_failed: &'a AtomicBool,
    clock: &'a BenchmarkClock,
    start_ns: u64,
}

fn issue_queries(
    context: QueryIssuerContext<'_>,
    dispatch: Vec<DispatchEntry>,
    mut storage: IssuerStorage,
    initial_failure: Option<IssuerFailure>,
) -> IssuerOutput {
    let cpu_started = thread_cpu_time_ns();
    let mut failure = initial_failure;
    let mut entries = dispatch.into_iter().peekable();

    while failure.is_none() {
        let Some(first) = entries.peek() else {
            break;
        };
        let deadline_ns = first.deadline_ns;
        let deadline_group = first.deadline_group as usize;
        context
            .clock
            .wait_until(context.start_ns.saturating_add(deadline_ns));
        storage.touched_lanes.clear();

        while entries
            .peek()
            .is_some_and(|entry| entry.deadline_ns == deadline_ns)
        {
            let Some(entry) = entries.next() else {
                failure = Some(IssuerFailure::DispatchMismatch);
                break;
            };
            let scheduled_ns = context.start_ns.saturating_add(deadline_ns);
            match entry.payload {
                DispatchPayload::Query { lane, .. } => {
                    if let Err(error) =
                        context.lanes[lane].write(storage.lane_cursors[lane], entry.id)
                    {
                        failure = Some(error.into());
                        break;
                    }
                    storage.lane_cursors[lane] += 1;
                    if !storage.touched_flags[lane] {
                        storage.touched_flags[lane] = true;
                        storage.touched_lanes.push(lane);
                    }
                    let record = IssueRecord {
                        scheduled_ns,
                        accepted_ns: context.clock.now_ns(),
                        queue_id: lane as u16,
                        kind: OperationKind::Query,
                        accepted: true,
                    };
                    if let Err(error) = storage.record(entry.id, record) {
                        failure = Some(error);
                        break;
                    }
                }
                DispatchPayload::Event(_) => failure = Some(IssuerFailure::DispatchMismatch),
            }
        }
        publish_touched(
            context.lanes,
            &storage.lane_cursors,
            &mut storage.touched_flags,
            &storage.touched_lanes,
        );
        if failure.is_some() {
            context.peer_failed.store(true, Ordering::Release);
            break;
        }
        let Some(ready) = context.deadline_ready.get(deadline_group) else {
            failure = Some(IssuerFailure::DispatchMismatch);
            break;
        };
        ready.store(true, Ordering::Release);
    }

    if failure.is_some() {
        context.peer_failed.store(true, Ordering::Release);
    }
    IssuerOutput {
        records: storage.records,
        written: storage.written,
        issuer_cpu_ns: thread_cpu_time_ns().saturating_sub(cpu_started),
        failure,
    }
}

fn issue_events<T: SyncIndexer>(
    context: EventIssuerContext<'_, T>,
    dispatch: Vec<DispatchEntry>,
    mut storage: IssuerStorage,
    initial_failure: Option<IssuerFailure>,
) -> IssuerOutput {
    let cpu_started = thread_cpu_time_ns();
    let mut failure = initial_failure;
    let mut entries = dispatch.into_iter().peekable();

    while failure.is_none() {
        let Some(first) = entries.peek() else {
            break;
        };
        let deadline_ns = first.deadline_ns;
        let deadline_group = first.deadline_group as usize;
        context
            .clock
            .wait_until(context.start_ns.saturating_add(deadline_ns));
        if !wait_for_deadline_queries(
            context.deadline_ready.get(deadline_group),
            context.peer_failed,
        ) {
            failure = Some(IssuerFailure::PeerFailed);
            break;
        }

        while entries
            .peek()
            .is_some_and(|entry| entry.deadline_ns == deadline_ns)
        {
            let Some(entry) = entries.next() else {
                failure = Some(IssuerFailure::DispatchMismatch);
                break;
            };
            let scheduled_ns = context.start_ns.saturating_add(deadline_ns);
            match entry.payload {
                DispatchPayload::Query { .. } => {
                    failure = Some(IssuerFailure::DispatchMismatch);
                    break;
                }
                DispatchPayload::Event(event) => {
                    let enqueue_result = enqueue_event(&context, event, entry.id);
                    match enqueue_result {
                        Ok((event_worker, accepted_ns, kind)) => {
                            let record = IssueRecord {
                                scheduled_ns,
                                accepted_ns,
                                queue_id: event_worker as u16,
                                kind,
                                accepted: true,
                            };
                            if let Err(error) = storage.record(entry.id, record) {
                                failure = Some(error);
                                break;
                            }
                        }
                        Err(_) => {
                            failure = Some(IssuerFailure::Observation);
                            break;
                        }
                    }
                }
            }
        }
    }

    if failure.is_some() {
        context.peer_failed.store(true, Ordering::Release);
    }
    IssuerOutput {
        records: storage.records,
        written: storage.written,
        issuer_cpu_ns: thread_cpu_time_ns().saturating_sub(cpu_started),
        failure,
    }
}

/// Device events take the observed path; host events go to the lower tier as the router sends
/// them (`Indexer::try_apply_event`), which routes a cache owner's events by its digest. A
/// hybrid run's checkpoint event goes through the router's `Indexer::try_apply_event`, the call
/// its event subscriber makes.
fn enqueue_event<T: SyncIndexer>(
    context: &EventIssuerContext<'_, T>,
    event: RouterEvent,
    id: u32,
) -> Result<(usize, u64, OperationKind), ()> {
    if let Some(router) = context.predicting_router
        && event.kv_cache_group.is_none()
    {
        // A checkpoint event goes through the router's ingest call, which notes it.
        router.note_kv_event_arrival(&event);
    }
    if event.kv_cache_group.is_some() {
        admit_checkpoint_event(context.router.ok_or(())?, event)?;
        return Ok((0, context.clock.now_ns(), OperationKind::LowerTierEvent));
    }
    if !event.storage_tier.is_gpu() {
        let lower_tier = context.lower_tier.ok_or(())?;
        lower_tier
            .get_or_create(event.storage_tier)
            .enqueue_event(event)
            .map_err(|_| ())?;
        return Ok((0, context.clock.now_ns(), OperationKind::LowerTierEvent));
    }
    context
        .indexer
        .enqueue_active_observation_owned(event, id, context.clock.epoch())
        .map(|receipt| {
            (
                receipt.event_worker,
                receipt.accepted_ns,
                OperationKind::Event,
            )
        })
        .map_err(|_| ())
}

/// Send one checkpoint event through the router's ingest call. The call queues a tagged store
/// or removal for the checkpoint table. It waits for nothing when the table lists the event's
/// owner, which [`PreparedOpenLoopTrial::declare_hybrid_fleet`] has seen to, so it completes
/// on its first poll and the issuer thread needs no executor.
fn admit_checkpoint_event(router: &Indexer, event: RouterEvent) -> Result<(), ()> {
    let mut admitted = std::pin::pin!(router.try_apply_event(event));
    let mut polled = std::task::Context::from_waker(std::task::Waker::noop());
    match admitted.as_mut().poll(&mut polled) {
        std::task::Poll::Ready(admitted) => admitted.map_err(|_| ()),
        // A clear waits, and so does the store of an owner the table does not list. The
        // corpus has no tagged clear, and the fleet is declared before the run.
        std::task::Poll::Pending => Err(()),
    }
}

fn wait_for_deadline_queries(
    deadline_ready: Option<&AtomicBool>,
    peer_failed: &AtomicBool,
) -> bool {
    let Some(ready) = deadline_ready else {
        return false;
    };
    while !ready.load(Ordering::Acquire) {
        if peer_failed.load(Ordering::Acquire) {
            return false;
        }
        std::hint::spin_loop();
    }
    true
}

fn publish_touched(
    lanes: &[Arc<FixedLane>],
    lane_cursors: &[usize],
    touched_flags: &mut [bool],
    touched_lanes: &[usize],
) {
    for &lane in touched_lanes {
        lanes[lane].publish(lane_cursors[lane]);
        touched_flags[lane] = false;
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Distribution {
    pub p50_ns: u64,
    pub p99_ns: u64,
    pub p999_ns: u64,
    pub max_ns: u64,
}

/// Inputs that determine the prepared corpus and issue schedule, recorded so a
/// result file can be traced back to its exact command and trace.
#[derive(Clone, Debug, Default, Serialize)]
pub struct RunProvenance {
    pub argv: Vec<String>,
    pub binary: Option<String>,
    pub binary_sha256: Option<String>,
    pub trace_path: Option<String>,
    pub trace_sha256: Option<String>,
    pub trace_block_size: u32,
    pub num_gpu_blocks: usize,
    pub num_unique_inference_workers: usize,
    pub inference_worker_duplication_factor: usize,
    pub trace_length_factor: usize,
    pub trace_duplication_factor: usize,
    pub trace_simulation_duration_ms: Option<u64>,
    pub seed: u64,
    pub jump_size: Option<usize>,
    pub issuer_spin_us: u64,
    pub issue_lag_diagnostic_threshold_us: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_host_blocks: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kvcr_blocks: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_cache_bytes_per_token: Option<usize>,
}

/// The lower tier in a run with host tiers. Its events have no per-event completions: the run's
/// end waits for the lower tier to drain, and its memberships must match the host-tier streams.
#[derive(Debug, Serialize)]
pub struct LowerTierResult {
    pub cpu_tier: HostTierTotals,
    pub kvcr: HostTierTotals,
    pub cpu_tier_indexed_memberships: usize,
    pub kvcr_indexed_memberships: usize,
    /// The lower-tier part of each lookup.
    pub query_service: Distribution,
    /// Lookups whose lower-tier walk found blocks past the device prefix.
    pub hit_queries: usize,
    /// From producer stop until the lower tier drained.
    pub drain_ns: u64,
    pub allocator: Option<Allocator>,
    pub heap_bytes: Option<u64>,
    pub bytes_per_membership: Option<f64>,
}

/// What the lookups returned in a `--router-lookup` run. Runs are comparable only if they
/// credit the same work.
#[derive(Debug, Serialize)]
pub struct RouterLookupResult {
    /// Lookups that credited at least one worker with device blocks.
    pub device_hit_queries: usize,
    /// Device blocks credited, summed over workers and lookups.
    pub device_blocks: u64,
    /// A hybrid run's checkpoint stream: its events and blocks, one event per checkpoint
    /// change, and the checkpoints live on device at its end.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoints: Option<HostTierTotals>,
    /// Every request was recorded as a routing decision on a predict-on-route side indexer.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub records_decisions: bool,
    /// Slots in the checkpoint table's Device filter at the end of a hybrid run. The table
    /// starts at 262,144 slots and is rebuilt larger as Device checkpoints crowd it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_filter_slots: Option<usize>,
}

/// What a routed run was, read from its router before the router is dropped.
struct RoutedRun {
    hybrid: bool,
    records_decisions: bool,
    device_filter_slots: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct OpenLoopResult {
    pub schema_version: u32,
    pub backend: String,
    pub timer: &'static str,
    pub benchmark_duration_ms: u64,
    pub block_size: u32,
    pub pre_run_quiescence_ms: u64,
    pub query_lanes: usize,
    pub issuer_threads: usize,
    pub event_workers: usize,
    pub issuer_cpus: Vec<usize>,
    pub query_issuer_cpu: Option<usize>,
    pub backend_cpus: Vec<usize>,
    pub total_requests: usize,
    pub total_events: usize,
    pub total_stored_events: usize,
    pub total_removed_events: usize,
    pub total_cleared_events: usize,
    pub total_request_blocks: usize,
    pub total_stored_blocks: usize,
    pub total_removed_blocks: usize,
    pub total_logical_ops: usize,
    pub total_block_ops: usize,
    pub offered_logical_ops_per_sec: f64,
    pub actual_issue_logical_ops_per_sec: f64,
    pub achieved_logical_ops_per_sec: f64,
    pub offered_block_ops_per_sec: f64,
    pub actual_issue_block_ops_per_sec: f64,
    pub achieved_block_ops_per_sec: f64,
    pub read_issue_lag: Distribution,
    pub update_issue_lag: Distribution,
    pub generator_gate: &'static str,
    pub query_queue_wait: Distribution,
    pub query_service: Distribution,
    pub query_scheduled_to_finished: Distribution,
    pub update_accepted_to_finished: Distribution,
    pub update_scheduled_to_finished: Distribution,
    pub delayed_reads: usize,
    pub delayed_updates: usize,
    pub queue_depth_at_stop: Vec<usize>,
    pub queued_queries_at_stop: usize,
    pub maximum_query_queue_depth: usize,
    pub outstanding_updates_at_stop: usize,
    pub maximum_outstanding_updates: usize,
    pub post_acceptance_completion_races: usize,
    pub issuer_cpu_ns: u64,
    pub issue_span_ns: u64,
    pub drain_ns: u64,
    pub generator_valid: bool,
    pub kept_up: bool,
    pub failure_reasons: Vec<String>,
    pub backend_timing_report: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lower_tier: Option<LowerTierResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub router_lookup: Option<RouterLookupResult>,
    pub provenance: Option<RunProvenance>,
}

fn partition_dispatch(
    dispatch: Vec<DispatchEntry>,
    event_issuer_count: usize,
) -> anyhow::Result<(Vec<DispatchEntry>, Vec<Vec<DispatchEntry>>)> {
    if event_issuer_count == 0 {
        anyhow::bail!("event-issuer count must be positive");
    }
    let logical_workers = dispatch
        .iter()
        .map(|entry| entry.worker_id as usize)
        .max()
        .map_or(0, |worker| worker + 1);
    let event_shard_for = |worker_id: u64| {
        contiguous_worker_issuer(worker_id as usize, logical_workers, event_issuer_count)
    };
    let mut query_count = 0usize;
    let mut event_counts = vec![0usize; event_issuer_count];
    for entry in &dispatch {
        match entry.payload {
            DispatchPayload::Query { .. } => query_count += 1,
            DispatchPayload::Event(_) => event_counts[event_shard_for(entry.worker_id)] += 1,
        }
    }
    let mut queries = Vec::with_capacity(query_count);
    let mut event_shards = event_counts
        .into_iter()
        .map(Vec::with_capacity)
        .collect::<Vec<_>>();
    for entry in dispatch {
        match entry.payload {
            DispatchPayload::Query { .. } => queries.push(entry),
            DispatchPayload::Event(_) => {
                event_shards[event_shard_for(entry.worker_id)].push(entry);
            }
        }
    }
    Ok((queries, event_shards))
}

fn aggregate_issuer_outputs(
    outputs: Vec<IssuerOutput>,
    operation_count: usize,
    producer_stop_ns: u64,
) -> IssuerAnalysisInput {
    let mut records = vec![IssueRecord::default(); operation_count].into_boxed_slice();
    let mut issuer_cpu_ns = 0u64;
    let mut failure = None;
    for output in outputs {
        issuer_cpu_ns = issuer_cpu_ns.saturating_add(output.issuer_cpu_ns);
        failure = failure.or(output.failure);
        for local in output.records[..output.written].iter().copied() {
            let Some(slot) = records.get_mut(local.id as usize) else {
                failure = failure.or(Some(IssuerFailure::DispatchMismatch));
                continue;
            };
            if slot.accepted {
                failure = failure.or(Some(IssuerFailure::DispatchMismatch));
                continue;
            }
            *slot = local.record;
        }
    }
    IssuerAnalysisInput {
        records,
        producer_stop_ns,
        issuer_cpu_ns,
        failure,
    }
}

fn deadline_readiness(query_counts: Vec<u32>) -> Box<[AtomicBool]> {
    query_counts
        .into_iter()
        .map(|count| AtomicBool::new(count == 0))
        .collect::<Vec<_>>()
        .into_boxed_slice()
}

/// Every lookup goes through `router` when there is one. It must wrap `indexer`, and
/// `lower_tier`'s indexers if the run has a lower tier.
pub async fn run_open_loop<T: SyncIndexer>(
    backend_name: &str,
    indexer: Arc<ThreadPoolIndexer<T>>,
    lower_tier: Option<LowerTierRun<T>>,
    router: Option<RouterRun>,
    trial: PreparedOpenLoopTrial,
    config: OpenLoopConfig,
) -> anyhow::Result<OpenLoopResult> {
    if trial.totals.host_events() > 0 && lower_tier.is_none() {
        anyhow::bail!("the corpus has host-tier events but the run has no lower tier");
    }
    let router = router.map(Arc::new);
    let hybrid = router.as_deref().filter(|router| router.hybrid);
    if trial.totals.checkpoints.stored_events > 0 && hybrid.is_none() {
        anyhow::bail!("the corpus has checkpoint events but the run has no hybrid router");
    }
    if let Some(router) = hybrid {
        // The router waits for a clear's checkpoint part before it clears its attention index.
        // The attention events here take the observed path, which has no such step.
        if trial.totals.cleared_events > 0 {
            anyhow::bail!("a hybrid run does not model a clear, and the corpus has one");
        }
        trial.declare_hybrid_fleet(router).await?;
    }
    if let Some(lower) = &lower_tier
        && trial.totals.kvcr.stored_events > 0
    {
        let workers = trial
            .expected_events_by_worker
            .iter()
            .map(|&(worker, _)| worker);
        lower
            .indexers
            .set_residency_routing_snapshot(routing_snapshot(workers)?);
    }
    let lower_tier = lower_tier.map(Arc::new);
    trial.page_touch_untimed();
    let clock = BenchmarkClock::new(config.spin_us.saturating_mul(1_000))?;
    let epoch = clock.epoch();

    for spec in trial
        .query_corpus
        .specs
        .iter()
        .filter(|spec| spec.valid)
        .take(128)
    {
        let start = spec.start as usize;
        let end = start + spec.len as usize;
        let hashes = &trial.query_corpus.hashes[start..end];
        match &router {
            Some(router) => drop(black_box(router.lookup(hashes, spec.reusable).await)),
            None => drop(black_box(lookup(
                &indexer,
                lower_tier.as_deref(),
                hashes,
                epoch,
            ))),
        }
    }

    let lanes = trial
        .lane_capacities
        .iter()
        .map(|&capacity| Arc::new(FixedLane::new(capacity)))
        .collect::<Vec<_>>();
    let mut ready_receivers = Vec::with_capacity(lanes.len());
    let mut query_tasks = Vec::with_capacity(lanes.len());
    for lane in &lanes {
        let (ready_tx, ready_rx) = oneshot::channel();
        ready_receivers.push(ready_rx);
        query_tasks.push(tokio::spawn(query_lane_worker(
            Arc::clone(&indexer),
            lower_tier.clone(),
            router.clone(),
            Arc::clone(lane),
            Arc::clone(&trial.query_corpus),
            epoch,
            ready_tx,
        )));
    }
    for receiver in ready_receivers {
        receiver.await?;
    }

    let issuer_count = config.issuer_threads;
    let operation_count = trial.dispatch.len();
    let (query_dispatch, event_dispatch_shards) = partition_dispatch(trial.dispatch, issuer_count)?;
    let query_storage = IssuerStorage::new(query_dispatch.len(), lanes.len());
    let issuer_storages = event_dispatch_shards
        .iter()
        .map(|shard| IssuerStorage::new(shard.len(), lanes.len()))
        .collect::<Vec<_>>();
    let deadline_ready = deadline_readiness(trial.deadline_query_counts);
    let observation = indexer
        .begin_observation(ThreadPoolObservationPlan {
            epoch,
            expected_events_by_worker: trial.expected_events_by_worker,
        })
        .await?;
    let peer_failed = AtomicBool::new(false);
    let lower_indexers = lower_tier.as_deref().map(|lower| &lower.indexers);
    let hybrid_router = router
        .as_deref()
        .filter(|router| router.hybrid)
        .map(|router| &router.indexer);
    let predicting_router = router
        .as_deref()
        .filter(|router| router.records_decisions)
        .map(|router| &router.indexer);
    let start_signal = AtomicU64::new(0);
    let ready_barrier = Barrier::new(issuer_count + 2);
    let start_barrier = Barrier::new(issuer_count + 2);
    let (start_ns, issuer_outputs) = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(issuer_count + 1);
        let query_clock = &clock;
        let query_lanes = &lanes;
        let query_deadline_ready = deadline_ready.as_ref();
        let query_peer_failed = &peer_failed;
        let query_ready_barrier = &ready_barrier;
        let query_start_barrier = &start_barrier;
        let query_start_signal = &start_signal;
        let query_cpu = config.query_issuer_cpu;
        handles.push(scope.spawn(move || {
            let mut initial_failure = pin_current_thread(query_cpu)
                .err()
                .map(|_| IssuerFailure::Affinity);
            if initial_failure.is_some() {
                query_peer_failed.store(true, Ordering::Release);
            }
            query_ready_barrier.wait();
            query_start_barrier.wait();
            if initial_failure.is_none() && query_peer_failed.load(Ordering::Acquire) {
                initial_failure = Some(IssuerFailure::PeerFailed);
            }
            issue_queries(
                QueryIssuerContext {
                    lanes: query_lanes,
                    deadline_ready: query_deadline_ready,
                    peer_failed: query_peer_failed,
                    clock: query_clock,
                    start_ns: query_start_signal.load(Ordering::Acquire),
                },
                query_dispatch,
                query_storage,
                initial_failure,
            )
        }));
        for (issuer_idx, (dispatch, storage)) in event_dispatch_shards
            .into_iter()
            .zip(issuer_storages)
            .enumerate()
        {
            let issuer_cpu = config.issuer_cpus.get(issuer_idx).copied();
            let issuer_clock = &clock;
            let issuer_indexer = indexer.as_ref();
            let issuer_deadline_ready = deadline_ready.as_ref();
            let issuer_peer_failed = &peer_failed;
            let issuer_ready_barrier = &ready_barrier;
            let issuer_start_barrier = &start_barrier;
            let issuer_start_signal = &start_signal;
            handles.push(scope.spawn(move || {
                let mut initial_failure = pin_current_thread(issuer_cpu)
                    .err()
                    .map(|_| IssuerFailure::Affinity);
                if initial_failure.is_some() {
                    issuer_peer_failed.store(true, Ordering::Release);
                }
                issuer_ready_barrier.wait();
                issuer_start_barrier.wait();
                if initial_failure.is_none() && issuer_peer_failed.load(Ordering::Acquire) {
                    initial_failure = Some(IssuerFailure::PeerFailed);
                }
                issue_events(
                    EventIssuerContext {
                        indexer: issuer_indexer,
                        lower_tier: lower_indexers,
                        router: hybrid_router,
                        predicting_router,
                        deadline_ready: issuer_deadline_ready,
                        peer_failed: issuer_peer_failed,
                        clock: issuer_clock,
                        start_ns: issuer_start_signal.load(Ordering::Acquire),
                    },
                    dispatch,
                    storage,
                    initial_failure,
                )
            }));
        }

        ready_barrier.wait();
        let start_ns = clock.now_ns().saturating_add(20_000_000);
        start_signal.store(start_ns, Ordering::Release);
        start_barrier.wait();
        let mut outputs = Vec::with_capacity(issuer_count + 1);
        for handle in handles {
            outputs.push(
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("open-loop issuer panicked"))?,
            );
        }
        Ok::<_, anyhow::Error>((start_ns, outputs))
    })?;

    let producer_stop_ns = clock.now_ns();
    let drain = observation.close_observed_producers();
    for lane in &lanes {
        lane.close();
    }
    let seal_future = drain.seal();
    let query_future = async {
        let mut results = Vec::with_capacity(query_tasks.len());
        for task in query_tasks {
            results.push(task.await?);
        }
        Ok::<_, tokio::task::JoinError>(results)
    };
    // Host events have no completions; the lower tier has drained once a flush returns.
    let lower_flush = async {
        let Some(lower) = &lower_tier else {
            return Ok(None);
        };
        let tier = lower.indexers.get_or_create(StorageTier::HostPinned);
        tier.flush_and_wait().await?;
        Ok::<_, anyhow::Error>(Some(clock.now_ns()))
    };
    // Nor have checkpoint events: their lanes have drained once a flush returns.
    let checkpoint_flush = async {
        let Some(table) = router.as_deref().and_then(RouterRun::checkpoint_table) else {
            return Ok(None);
        };
        table.flush_checkpoints().await?;
        Ok::<_, anyhow::Error>(Some(clock.now_ns()))
    };
    let (sealed, query_results, lower_done_ns, checkpoints_done_ns) =
        tokio::join!(seal_future, query_future, lower_flush, checkpoint_flush);
    let sealed = sealed?;
    let query_results = query_results?;
    let lower_done_ns = lower_done_ns?;
    let checkpoints_done_ns = checkpoints_done_ns?;
    let snapshot = sealed.harvest().await?;
    KvIndexerInterface::flush(indexer.as_ref()).await;
    // Timing ends at the last completed operation, or when the lower tier or the checkpoint
    // lanes drained. Closing lanes, sealing and harvesting completion buffers, and aggregating
    // issue records are bookkeeping. A run with no completions (a failed issuer) ends at
    // producer stop.
    let end_ns = last_completion_ns(&query_results, &snapshot)
        .max(lower_done_ns)
        .max(checkpoints_done_ns)
        .unwrap_or(producer_stop_ns);
    let issuer_analysis =
        aggregate_issuer_outputs(issuer_outputs, operation_count, producer_stop_ns);
    let backend_timing_report = KvIndexerInterface::timing_report(indexer.as_ref());
    // The lower tier's footprint, measured with CRTC already dropped. The router shares both.
    let routed = router.as_deref().map(|router| RoutedRun {
        hybrid: router.hybrid,
        records_decisions: router.records_decisions,
        device_filter_slots: router
            .checkpoint_table()
            .map(|table| table.group_residency().device_filter_slots()),
    });
    drop(router);
    drop(indexer);
    let lower_tier = match lower_tier.map(Arc::into_inner) {
        Some(Some(lower)) => {
            let drain_ns = lower_done_ns
                .unwrap_or(producer_stop_ns)
                .saturating_sub(producer_stop_ns);
            Some((footprint(lower).await?, drain_ns))
        }
        Some(None) => anyhow::bail!("the lower tier is still shared after the run"),
        None => None,
    };

    Ok(analyze_result(
        backend_name,
        &clock,
        start_ns,
        end_ns,
        trial.totals,
        trial.benchmark_duration_ns,
        trial.block_size,
        &trial.operation_workers,
        config,
        issuer_analysis,
        query_results,
        snapshot,
        backend_timing_report,
        lower_tier,
        routed,
    ))
}

fn last_completion_ns(
    query_results: &[QueryLaneResult],
    snapshot: &dynamo_kv_indexer::host::ThreadPoolObservationSnapshot,
) -> Option<u64> {
    // A lane's last decision is recorded after its last lookup completed.
    let last_query = query_results
        .iter()
        .flat_map(|lane| {
            let lookups = lane.completions[..lane.written]
                .iter()
                .map(|completion| completion.finished_ns);
            lookups.chain(lane.last_recorded_ns)
        })
        .max();
    let last_event = snapshot
        .buffers
        .iter()
        .flat_map(|buffer| buffer.records())
        .map(|completion| completion.finished_ns)
        .max();
    last_query.max(last_event)
}

#[allow(clippy::too_many_arguments)]
fn analyze_result(
    backend_name: &str,
    clock: &BenchmarkClock,
    start_ns: u64,
    end_ns: u64,
    totals: MooncakeTraceTotals,
    benchmark_duration_ns: u64,
    block_size: u32,
    operation_workers: &[u64],
    config: OpenLoopConfig,
    issuer: IssuerAnalysisInput,
    query_results: Vec<QueryLaneResult>,
    snapshot: dynamo_kv_indexer::host::ThreadPoolObservationSnapshot,
    backend_timing_report: String,
    lower_tier: Option<(Footprint, u64)>,
    routed: Option<RoutedRun>,
) -> OpenLoopResult {
    let IssuerAnalysisInput {
        records,
        producer_stop_ns,
        issuer_cpu_ns,
        failure: issuer_failure,
    } = issuer;
    let mut failure_reasons = Vec::new();
    if let Some(failure) = issuer_failure {
        failure_reasons.push(format!("issuer_{failure:?}"));
    }

    let mut expected_queries_by_lane = vec![Vec::new(); config.query_lanes];
    let mut expected_events_by_worker = BTreeMap::<u64, Vec<u32>>::new();
    for (id, record) in records
        .iter()
        .enumerate()
        .filter(|(_, record)| record.accepted)
    {
        match record.kind {
            OperationKind::Query => {
                if let Some(expected) = expected_queries_by_lane.get_mut(record.queue_id as usize) {
                    expected.push(id as u32);
                }
            }
            OperationKind::Event => {
                let worker_id = operation_workers[id];
                expected_events_by_worker
                    .entry(worker_id)
                    .or_default()
                    .push(id as u32);
            }
            OperationKind::LowerTierEvent => {}
        }
    }

    let mut query_completions = vec![None; records.len()];
    for (lane_idx, result) in query_results.into_iter().enumerate() {
        if result.failure != QueryLaneFailure::None {
            failure_reasons.push(format!("query_lane_{:?}", result.failure));
        }
        let actual_ids = result.completions[..result.written]
            .iter()
            .map(|completion| completion.id)
            .collect::<Vec<_>>();
        if expected_queries_by_lane.get(lane_idx) != Some(&actual_ids) {
            failure_reasons.push(format!("query_lane_order_{lane_idx}"));
        }
        for completion in result.completions[..result.written].iter().copied() {
            let slot = &mut query_completions[completion.id as usize];
            if slot.replace(completion).is_some() {
                failure_reasons.push("duplicate_query_completion".to_string());
            }
        }
    }

    let mut event_completions = vec![None; records.len()];
    let mut actual_events_by_worker = BTreeMap::<u64, Vec<u32>>::new();
    for (worker_idx, buffer) in snapshot.buffers.iter().enumerate() {
        if buffer.overflowed() {
            failure_reasons.push("event_completion_overflow".to_string());
        }
        if snapshot.seals[worker_idx].written != buffer.records().len() {
            failure_reasons.push(format!("event_worker_seal_count_{worker_idx}"));
        }
        for completion in buffer.records().iter().copied() {
            let id = completion.correlation_id as usize;
            let Some(record) = records.get(id) else {
                failure_reasons.push("event_completion_id_out_of_range".to_string());
                continue;
            };
            if record.kind != OperationKind::Event {
                failure_reasons.push(format!("non_event_completion_{id}"));
                continue;
            }
            if record.queue_id as usize != worker_idx {
                failure_reasons.push(format!("event_completion_queue_{id}"));
            }
            actual_events_by_worker
                .entry(operation_workers[id])
                .or_default()
                .push(completion.correlation_id);
            let slot = &mut event_completions[id];
            if slot.replace(completion).is_some() {
                failure_reasons.push("duplicate_event_completion".to_string());
            }
        }
    }
    for (worker_id, expected) in &expected_events_by_worker {
        if actual_events_by_worker.get(worker_id) != Some(expected) {
            failure_reasons.push(format!("event_worker_fifo_{worker_id}"));
        }
    }

    let mut read_issue_lag = Vec::with_capacity(totals.requests);
    let mut update_issue_lag = Vec::with_capacity(totals.events());
    let mut query_queue_wait = Vec::with_capacity(totals.requests);
    let mut query_service = Vec::with_capacity(totals.requests);
    let mut query_end_to_end = Vec::with_capacity(totals.requests);
    let mut update_accepted_to_finished = Vec::with_capacity(totals.events());
    let mut update_end_to_end = Vec::with_capacity(totals.events());
    let mut delayed_reads = 0usize;
    let mut delayed_updates = 0usize;
    let mut post_acceptance_completion_races = 0usize;
    let tolerance_ns = config
        .issue_lag_diagnostic_threshold_us
        .saturating_mul(1_000);
    let mut accepted_query_edges = Vec::with_capacity(totals.requests * 2);
    let mut accepted_update_edges = Vec::with_capacity(totals.events() * 2);

    for (id, record) in records.iter().enumerate() {
        if !record.accepted {
            failure_reasons.push(format!("unissued_operation_{id}"));
            continue;
        }
        let issue_lag = record.accepted_ns.saturating_sub(record.scheduled_ns);
        match record.kind {
            OperationKind::Query => {
                read_issue_lag.push(issue_lag);
                delayed_reads += usize::from(issue_lag > tolerance_ns);
                let Some(completion) = query_completions[id] else {
                    failure_reasons.push(format!("missing_query_completion_{id}"));
                    continue;
                };
                if !completion.success {
                    failure_reasons.push(format!("failed_query_{id}"));
                }
                query_queue_wait.push(completion.started_ns.saturating_sub(record.accepted_ns));
                query_service.push(completion.finished_ns.saturating_sub(completion.started_ns));
                query_end_to_end.push(completion.finished_ns.saturating_sub(record.scheduled_ns));
                accepted_query_edges.push((record.accepted_ns, 1i8));
                accepted_query_edges.push((completion.started_ns.max(record.accepted_ns), -1i8));
            }
            OperationKind::Event => {
                if record.queue_id == u16::MAX {
                    failure_reasons.push(format!("missing_event_worker_{id}"));
                }
                update_issue_lag.push(issue_lag);
                delayed_updates += usize::from(issue_lag > tolerance_ns);
                let Some(completion) = event_completions[id] else {
                    failure_reasons.push(format!("missing_event_completion_{id}"));
                    continue;
                };
                if !completion.success {
                    failure_reasons.push(format!("failed_event_{id}"));
                }
                if completion.finished_ns < record.accepted_ns {
                    post_acceptance_completion_races += 1;
                }
                update_accepted_to_finished
                    .push(completion.finished_ns.saturating_sub(record.accepted_ns));
                update_end_to_end.push(completion.finished_ns.saturating_sub(record.scheduled_ns));
                accepted_update_edges.push((record.accepted_ns, 1i8));
                accepted_update_edges.push((completion.finished_ns.max(record.accepted_ns), -1i8));
            }
            OperationKind::LowerTierEvent => {
                update_issue_lag.push(issue_lag);
                delayed_updates += usize::from(issue_lag > tolerance_ns);
            }
        }
    }

    let lower_tier = lower_tier.map(|(footprint, drain_ns)| {
        for (tier, expected, indexed) in [
            (
                "cpu_tier",
                totals.cpu_tier.live_memberships,
                footprint.cpu_tier_memberships,
            ),
            (
                "kvcr",
                totals.kvcr.live_memberships,
                footprint.kvcr_memberships,
            ),
        ] {
            if indexed != expected {
                failure_reasons.push(format!(
                    "lower_tier_{tier}_memberships_{indexed}_of_{expected}"
                ));
            }
        }
        let completions = query_completions.iter().flatten();
        let memberships = footprint.cpu_tier_memberships + footprint.kvcr_memberships;
        LowerTierResult {
            cpu_tier: totals.cpu_tier,
            kvcr: totals.kvcr,
            cpu_tier_indexed_memberships: footprint.cpu_tier_memberships,
            kvcr_indexed_memberships: footprint.kvcr_memberships,
            query_service: distribution(completions.clone().map(|c| c.lower_tier_ns).collect()),
            hit_queries: completions.filter(|c| c.lower_tier_hit).count(),
            drain_ns,
            allocator: footprint.heap.map(|(allocator, _)| allocator),
            heap_bytes: footprint.heap.map(|(_, bytes)| bytes),
            bytes_per_membership: footprint
                .heap
                .map(|(_, bytes)| bytes as f64 / memberships.max(1) as f64),
        }
    });

    let router_lookup = routed.map(|run| {
        let completions = query_completions.iter().flatten();
        RouterLookupResult {
            device_hit_queries: completions.clone().filter(|c| c.device_blocks > 0).count(),
            device_blocks: completions.map(|c| c.device_blocks).sum(),
            checkpoints: run.hybrid.then_some(totals.checkpoints),
            records_decisions: run.records_decisions,
            device_filter_slots: run.device_filter_slots,
        }
    });

    let maximum_query_queue_depth = maximum_depth(&mut accepted_query_edges);
    let maximum_outstanding = maximum_depth(&mut accepted_update_edges);
    let queued_queries_at_stop = records
        .iter()
        .enumerate()
        .filter(|(_, record)| record.kind == OperationKind::Query && record.accepted)
        .filter(|(id, record)| {
            query_completions[*id].is_some_and(|completion| {
                record.accepted_ns <= producer_stop_ns && completion.started_ns > producer_stop_ns
            })
        })
        .count();
    let outstanding_at_stop = event_completions
        .iter()
        .flatten()
        .filter(|completion| completion.finished_ns > producer_stop_ns)
        .count();

    let issue_span_ns = records
        .iter()
        .filter(|record| record.accepted)
        .map(|record| record.accepted_ns)
        .max()
        .unwrap_or(start_ns)
        .saturating_sub(start_ns);
    let drain_ns = end_ns.saturating_sub(producer_stop_ns);
    let elapsed_ns = end_ns.saturating_sub(start_ns).max(1);
    let total_logical_ops = totals.requests + totals.events();
    let total_block_ops = totals.total_block_ops();
    let offered_seconds = benchmark_duration_ns.max(1) as f64 / 1e9;
    let achieved_seconds = elapsed_ns as f64 / 1e9;
    let issue_seconds = issue_span_ns.max(1) as f64 / 1e9;

    let issue_span_valid = issue_span_ns <= benchmark_duration_ns.saturating_mul(101) / 100;
    let generator_valid = failure_reasons.is_empty() && issue_span_valid;
    let kept_up = generator_valid && elapsed_ns <= benchmark_duration_ns.saturating_mul(110) / 100;

    OpenLoopResult {
        schema_version: RESULT_SCHEMA_VERSION,
        backend: backend_name.to_string(),
        timer: clock.timer_name(),
        benchmark_duration_ms: benchmark_duration_ns / 1_000_000,
        block_size,
        pre_run_quiescence_ms: config.pre_run_quiescence_ms,
        query_lanes: config.query_lanes,
        issuer_threads: config.issuer_threads,
        event_workers: snapshot.buffers.len(),
        issuer_cpus: config.issuer_cpus,
        query_issuer_cpu: config.query_issuer_cpu,
        backend_cpus: config.backend_cpus,
        total_requests: totals.requests,
        total_events: totals.events(),
        total_stored_events: totals.stored_events,
        total_removed_events: totals.removed_events,
        total_cleared_events: totals.cleared_events,
        total_request_blocks: totals.request_blocks,
        total_stored_blocks: totals.stored_blocks,
        total_removed_blocks: totals.removed_blocks,
        total_logical_ops,
        total_block_ops,
        offered_logical_ops_per_sec: total_logical_ops as f64 / offered_seconds,
        actual_issue_logical_ops_per_sec: total_logical_ops as f64 / issue_seconds,
        achieved_logical_ops_per_sec: total_logical_ops as f64 / achieved_seconds,
        offered_block_ops_per_sec: total_block_ops as f64 / offered_seconds,
        actual_issue_block_ops_per_sec: total_block_ops as f64 / issue_seconds,
        achieved_block_ops_per_sec: total_block_ops as f64 / achieved_seconds,
        read_issue_lag: distribution(read_issue_lag),
        update_issue_lag: distribution(update_issue_lag),
        generator_gate: "issue_span_exact_completion",
        query_queue_wait: distribution(query_queue_wait),
        query_service: distribution(query_service),
        query_scheduled_to_finished: distribution(query_end_to_end),
        update_accepted_to_finished: distribution(update_accepted_to_finished),
        update_scheduled_to_finished: distribution(update_end_to_end),
        delayed_reads,
        delayed_updates,
        queue_depth_at_stop: snapshot.queue_depth_at_stop,
        queued_queries_at_stop,
        maximum_query_queue_depth,
        outstanding_updates_at_stop: outstanding_at_stop,
        maximum_outstanding_updates: maximum_outstanding,
        post_acceptance_completion_races,
        issuer_cpu_ns,
        issue_span_ns,
        drain_ns,
        generator_valid,
        kept_up,
        failure_reasons,
        backend_timing_report,
        lower_tier,
        router_lookup,
        provenance: None,
    }
}

fn maximum_depth(edges: &mut [(u64, i8)]) -> usize {
    edges.sort_unstable_by(|left, right| left.0.cmp(&right.0).then_with(|| right.1.cmp(&left.1)));
    let mut depth = 0isize;
    let mut maximum = 0isize;
    for &(_, delta) in edges.iter() {
        depth += delta as isize;
        maximum = maximum.max(depth);
    }
    maximum.max(0) as usize
}

fn distribution(mut values: Vec<u64>) -> Distribution {
    if values.is_empty() {
        return Distribution::default();
    }
    values.sort_unstable();
    Distribution {
        p50_ns: nearest_rank(&values, 50, 100),
        p99_ns: nearest_rank(&values, 99, 100),
        p999_ns: nearest_rank(&values, 999, 1_000),
        max_ns: values.last().copied().unwrap_or_default(),
    }
}

fn nearest_rank(values: &[u64], numerator: usize, denominator: usize) -> u64 {
    let rank = values
        .len()
        .saturating_mul(numerator)
        .div_ceil(denominator)
        .max(1);
    values[rank.saturating_sub(1).min(values.len() - 1)]
}

fn thread_cpu_time_ns() -> u64 {
    #[cfg(target_os = "linux")]
    {
        let mut timestamp = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut timestamp) };
        if rc == 0 {
            return (timestamp.tv_sec as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(timestamp.tv_nsec as u64);
        }
    }
    0
}

impl From<ObservationError> for IssuerFailure {
    fn from(_: ObservationError) -> Self {
        Self::Observation
    }
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use super::*;

    #[test]
    fn partition_assigns_contiguous_worker_groups_to_write_issuers() -> anyhow::Result<()> {
        let mut dispatch = (0..128u32)
            .map(|id| DispatchEntry {
                id,
                deadline_ns: u64::from(id),
                deadline_group: id,
                worker_id: u64::from(id),
                payload: DispatchPayload::Query { lane: id as usize },
            })
            .collect::<Vec<_>>();
        dispatch.extend((0..128u32).map(|id| DispatchEntry {
            id: id + 128,
            deadline_ns: u64::from(id),
            deadline_group: id,
            worker_id: u64::from(id),
            payload: DispatchPayload::Event(RouterEvent::new(
                u64::from(id),
                dynamo_kv_events::event::KvCacheEvent {
                    event_id: u64::from(id),
                    data: KvCacheEventData::Cleared,
                    dp_rank: 0,
                },
            )),
        }));

        let (queries, event_shards) = partition_dispatch(dispatch, 8)?;

        assert_eq!(queries.len(), 128);
        assert_eq!(event_shards.len(), 8);
        assert!(event_shards.iter().all(|shard| !shard.is_empty()));
        assert_eq!(event_shards.iter().map(Vec::len).sum::<usize>(), 128);
        for (issuer, shard) in event_shards.iter().enumerate() {
            let expected = issuer * 16..(issuer + 1) * 16;
            assert!(
                shard
                    .iter()
                    .all(|entry| expected.contains(&(entry.worker_id as usize)))
            );
        }
        Ok(())
    }
}
