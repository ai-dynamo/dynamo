// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashMap, sync::Arc};

use prometheus::IntCounter;

use crate::{
    AdmittedBooking, KvRouter,
    lora_demand::LoraDemandLease,
    metrics::RouterRequestMetrics,
    prefill_router::BYPASS_REMOTE_PREFILL_ANNOTATION,
    request_lease::{RequestAttemptLease, RequestAttemptRelease},
};
use dynamo_admission::host::AbortCause;
use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
use dynamo_frontend_protocols::{
    request_state::{
        migration::MigrationState,
        tracker::{RequestPhase, RequestTracker},
    },
    worker::llm_backend::LLMEngineOutput,
};
use dynamo_kv_hashing::multimodal::BlockExtraInfo;
use dynamo_kv_hashing::routing::{
    BlockHashOptions, complete_block_count, compute_block_hash_for_seq, compute_next_seq_hash,
};
use dynamo_kv_indexer::host::{
    ApproximateAcquireMode, ApproximateLruBlock, ApproximateRequestLease, RoutingDecisionHashes,
};
use dynamo_kv_router::plugins::experimental::decode_progress::DECODE_PROGRESS;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_runtime::{
    error::{DynamoError, RetryHint},
    metrics::frontend_perf::{STAGE_DISPATCH, StageGuard},
    pipeline::OccupancyReservation,
    protocols::annotated::Annotated,
};
use dynamo_scheduler::host::{KeyedTrackingHash, RequestLifecycle};
use dynamo_session_affinity::host::AffinityLease;
use dynamo_slot_tracker::host::DecodeProgressUpdate;

fn decode_progress_output_limit(request: &PreprocessedRequest, phase: RequestPhase) -> Option<u32> {
    let limit = request
        .stop_conditions
        .max_tokens
        .filter(|limit| *limit > 0)?;
    (phase == RequestPhase::Aggregated
        && request.sampling_options.n.unwrap_or(1) == 1
        && request.sampling_options.best_of.unwrap_or(1) == 1)
        .then_some(limit)
}

#[derive(Clone)]
struct OutputHashBranch {
    tail: Vec<u32>,
    parent_hash: Option<u64>,
    next_position: usize,
    first_mm_info: Option<BlockExtraInfo>,
    has_uncomputed_output: bool,
}

struct MaterializedOutputBlocks {
    parent_hash: Option<u64>,
    blocks: Vec<ApproximateLruBlock>,
    start_position: usize,
    private_blocks: usize,
}

/// Router-side cached-prefix estimate captured for one tracked routing attempt: the prompt
/// length, the best cached prefix among eligible workers, and the cached prefix on the
/// selected worker (all raw tokens).
#[derive(Clone, Copy, Debug)]
pub(super) struct RouteObservation {
    pub(super) prompt_tokens: u64,
    pub(super) best_router_tokens: u64,
    pub(super) selected_router_tokens: u64,
}

struct KvHitTracking {
    prompt_tokens: u64,
    /// Taken by the first valid worker report, so an attempt counts at most once.
    reused_tokens: Option<IntCounter>,
}

/// Cache-hit report the worker attaches to its final chunk (`engine_data.kv_cache_hit`).
#[derive(serde::Deserialize)]
struct WorkerCacheHitReport {
    prompt_tokens: u64,
    reused_tokens: u64,
}

fn worker_cache_hit_tokens(prompt_tokens: u64, value: &serde_json::Value) -> Option<u64> {
    let report = <WorkerCacheHitReport as serde::Deserialize>::deserialize(value).ok()?;
    if report.prompt_tokens != prompt_tokens {
        return None;
    }
    Some(report.reused_tokens)
}

pub(crate) fn prompt_private_blocks(
    token_count: usize,
    complete_blocks: usize,
    block_size: usize,
) -> usize {
    let tail_tokens = token_count.saturating_sub(complete_blocks.saturating_mul(block_size));
    private_tail_blocks(tail_tokens, block_size)
}

/// Blocks that hold the computed tokens after the last complete block. vLLM allocates a slot
/// for every computed token but hashes a block only after its lookahead tokens exist, so
/// those lookahead tokens fill unhashed blocks, and a wide lookahead can span two.
fn private_tail_blocks(tail_tokens: usize, block_size: usize) -> usize {
    match block_size {
        0 => usize::from(tail_tokens > 0),
        block_size => tail_tokens.div_ceil(block_size),
    }
}

pub(super) fn output_hash_options<'a>(
    request: &'a PreprocessedRequest,
    block_mm_infos: Option<&'a [Option<BlockExtraInfo>]>,
    lookahead_tokens: u32,
) -> BlockHashOptions<'a> {
    let routing = request.routing.as_ref();
    BlockHashOptions {
        block_mm_infos,
        lora_name: routing.and_then(|r| r.lora_name.as_deref()),
        cache_namespace: routing.and_then(|r| r.cache_namespace.as_deref()),
        lookahead_tokens: Some(lookahead_tokens),
    }
}

/// Incrementally extends complete prompt blocks in the chosen hash domain.
struct CanonicalOutputTracker {
    keyed_hash: Option<KeyedTrackingHash>,
    template: OutputHashBranch,
    branches: HashMap<u32, OutputHashBranch>,
    block_size: u32,
    lora_name: Option<String>,
    cache_namespace: Option<String>,
    lookahead_tokens: u32,
    reported_private_blocks: usize,
}

impl CanonicalOutputTracker {
    fn new(request: &PreprocessedRequest, block_size: u32, lookahead_tokens: u32) -> Self {
        let (tokens, mm_infos) = request.block_mm_routing_info();
        Self::from_parts(
            tokens,
            mm_infos,
            block_size,
            lookahead_tokens,
            request
                .routing
                .as_ref()
                .and_then(|routing| routing.lora_name.clone()),
            request
                .routing
                .as_ref()
                .and_then(|routing| routing.cache_namespace.clone()),
        )
    }

    fn from_parts(
        tokens: &[u32],
        mm_infos: Option<&[Option<BlockExtraInfo>]>,
        block_size: u32,
        lookahead_tokens: u32,
        lora_name: Option<String>,
        cache_namespace: Option<String>,
    ) -> Self {
        let stride = block_size as usize;
        let complete_blocks =
            complete_block_count(tokens.len(), block_size, lookahead_tokens as usize);
        let tail_start = complete_blocks.saturating_mul(stride).min(tokens.len());
        let template = OutputHashBranch {
            tail: tokens[tail_start..].to_vec(),
            parent_hash: None,
            next_position: complete_blocks,
            first_mm_info: mm_infos
                .and_then(|infos| infos.get(complete_blocks))
                .cloned()
                .flatten(),
            has_uncomputed_output: false,
        };
        let reported_private_blocks = prompt_private_blocks(tokens.len(), complete_blocks, stride);
        Self {
            keyed_hash: None,
            template,
            branches: HashMap::new(),
            block_size,
            lora_name,
            cache_namespace,
            lookahead_tokens,
            reported_private_blocks,
        }
    }

    fn initial_private_blocks(&self) -> usize {
        self.branch_private_blocks(&self.template)
    }

    fn branch_private_blocks(&self, branch: &OutputHashBranch) -> usize {
        let computed_tokens = branch
            .tail
            .len()
            .saturating_sub(usize::from(branch.has_uncomputed_output));
        private_tail_blocks(computed_tokens, self.block_size as usize)
    }

    fn set_prompt_parent(&mut self, parent_hash: Option<u64>) {
        self.template.parent_hash = parent_hash;
    }

    fn observe(&mut self, index: u32, token_ids: &[u32]) -> Option<MaterializedOutputBlocks> {
        if token_ids.is_empty() || self.block_size == 0 {
            return None;
        }

        let stride = self.block_size as usize;
        let window_size = stride + self.lookahead_tokens as usize;
        let materialization_size = window_size + usize::from(self.lookahead_tokens == 0);
        let branch = self
            .branches
            .entry(index)
            .or_insert_with(|| self.template.clone());
        branch.tail.extend_from_slice(token_ids);
        // The newest sampled token is visible to the client before the engine
        // feeds it back, so it does not have a KV entry yet.
        branch.has_uncomputed_output = true;

        let parent_hash = branch.parent_hash;
        let start_position = branch.next_position;
        let mut blocks = Vec::new();
        let mut consumed = 0;
        // Plain blocks need one token beyond the hash window because the newest
        // sampled token has not entered KV yet. With lookahead, that token is
        // already part of the hash window as one of its lookahead tokens.
        while branch.tail.len().saturating_sub(consumed) >= materialization_size {
            let mm_info = branch.first_mm_info.clone().map(Some);
            let mm_infos = mm_info.as_ref().map(std::slice::from_ref);
            let window = &branch.tail[consumed..consumed + window_size];
            let options = BlockHashOptions {
                block_mm_infos: mm_infos,
                lora_name: self.lora_name.as_deref(),
                cache_namespace: self.cache_namespace.as_deref(),
                lookahead_tokens: Some(self.lookahead_tokens),
            };
            let (local_hash, sequence_hash) = if let Some(keyed) = &self.keyed_hash {
                keyed
                    .extend(window, self.block_size, options, branch.parent_hash)
                    .expect("a complete canonical block must produce one hash")
            } else {
                let local_hash = compute_block_hash_for_seq(window, self.block_size, options)
                    .into_iter()
                    .next()
                    .expect("a complete canonical block must produce one hash");
                let sequence_hash = branch.parent_hash.map_or(local_hash.0, |parent| {
                    compute_next_seq_hash(parent, local_hash)
                });
                (local_hash, sequence_hash)
            };
            blocks.push(ApproximateLruBlock {
                local_hash,
                sequence_hash,
            });
            branch.parent_hash = Some(sequence_hash);
            branch.next_position += 1;
            consumed += stride;
            branch.first_mm_info = None;
        }
        if consumed > 0 {
            branch.tail.drain(..consumed);
        }

        let private_blocks = self
            .branches
            .values()
            .map(|branch| self.branch_private_blocks(branch))
            .sum();
        if blocks.is_empty() && private_blocks == self.reported_private_blocks {
            return None;
        }
        self.reported_private_blocks = private_blocks;
        Some(MaterializedOutputBlocks {
            parent_hash,
            blocks,
            start_position,
            private_blocks,
        })
    }
}

/// Owns request-scoped timing and metrics state.
struct RequestObservability {
    tracker: Option<Arc<RequestTracker>>,
    request_metrics: Arc<RouterRequestMetrics>,
    cumulative_osl: usize,
    metrics_recorded: bool,
    first_token_recorded: bool,
    dispatch_guard: Option<StageGuard>,
    dispatched: bool,
}

impl RequestObservability {
    fn new(
        tracker: Option<Arc<RequestTracker>>,
        request_metrics: Arc<RouterRequestMetrics>,
    ) -> Self {
        Self {
            tracker,
            request_metrics,
            cumulative_osl: 0,
            metrics_recorded: false,
            first_token_recorded: false,
            dispatch_guard: None,
            dispatched: false,
        }
    }

    fn request_metrics(&self) -> &RouterRequestMetrics {
        &self.request_metrics
    }

    fn start_dispatch(&mut self, phase_label: &str) {
        self.dispatch_guard = Some(StageGuard::new(STAGE_DISPATCH, phase_label));
    }

    /// Record prefill start for dispatches that actually run prefill.
    ///
    /// Decode normally skips this timestamp. Conditional disaggregation is the
    /// exception: it labels the request Decode while the selected decode worker
    /// runs local prefill and decode from the full prompt.
    fn record_prefill_start(&self, request: &PreprocessedRequest) {
        let Some(tracker) = &self.tracker else {
            return;
        };
        let includes_prefill = tracker.phase() != RequestPhase::Decode
            || request
                .annotations
                .iter()
                .any(|annotation| annotation == BYPASS_REMOTE_PREFILL_ANNOTATION);
        if !includes_prefill {
            return;
        }
        tracker.record_prefill_start();
    }

    fn mark_dispatched(&mut self) {
        self.dispatched = true;
    }

    fn observe_response(&mut self) {
        // Taking the guard ends dispatch latency exactly once; later responses see None.
        self.dispatch_guard.take();
    }

    fn observe_tokens(&mut self, new_tokens: usize) {
        if !self.first_token_recorded && new_tokens > 0 {
            if let Some(tracker) = &self.tracker {
                tracker.record_first_token();
                if tracker.phase() == RequestPhase::Decode {
                    tracker.record_decode_first_token();
                }
                if let Some(ttft) = tracker.ttft_ms() {
                    self.request_metrics
                        .time_to_first_token_seconds
                        .observe(ttft / 1000.0);
                }
            }
            self.first_token_recorded = true;
        }

        self.cumulative_osl += new_tokens;
    }

    fn cumulative_osl(&self) -> usize {
        self.cumulative_osl
    }

    fn observe_output_block_boundary(&self) {
        let Some(tracker) = &self.tracker else {
            return;
        };

        // Refresh finish time at block boundaries so the streaming ITL sample stays current.
        tracker.record_osl(self.cumulative_osl);
        tracker.record_finish();
        if let Some(avg_itl) = tracker.avg_itl_ms() {
            self.request_metrics
                .inter_token_latency_seconds
                .observe(avg_itl / 1000.0);
        }
    }

    fn record_metrics(&mut self, record_itl_at_completion: bool) {
        // A failed dispatch never reached the backend and must not count as a request.
        if self.metrics_recorded || !self.dispatched {
            return;
        }
        self.metrics_recorded = true;

        if let Some(tracker) = &self.tracker {
            tracker.record_finish();
            tracker.record_osl(self.cumulative_osl);
            if record_itl_at_completion && let Some(avg_itl) = tracker.avg_itl_ms() {
                self.request_metrics
                    .inter_token_latency_seconds
                    .observe(avg_itl / 1000.0);
            }
            if let Some(latency) = tracker.kv_transfer_estimated_latency_secs() {
                self.request_metrics
                    .kv_transfer_estimated_latency_seconds
                    .observe(latency);
            }
        }
        if self.cumulative_osl > 0 {
            self.request_metrics
                .output_sequence_tokens
                .observe(self.cumulative_osl as f64);
        }
        self.request_metrics.requests_total.inc();
    }
}

struct OutputBlockUpdate {
    num_blocks: usize,
    decay_fraction: Option<f64>,
    progress: Option<DecodeProgressUpdate>,
}

/// Tracks when streamed output grows into a new scheduler accounting block.
struct OutputBlockTracker {
    track_output_blocks: bool,
    current_total_blocks: usize,
    isl_tokens: usize,
    block_size: usize,
    expected_output_tokens: Option<u32>,
    progress_limit: Option<u32>,
    progress_last: usize,
    progress_invalid: bool,
}

/// Owns the shared attempt-scoped scheduler and approximate-LRU lifecycle after
/// a KV worker is selected.
pub(super) struct KvRequestCleanup {
    chooser: Arc<KvRouter>,
    context_id: String,
    worker: WorkerWithDpRank,
    approximate_lru: Option<ApproximateRequestLease>,
    lifecycle: Option<RequestAttemptLease>,
    /// Classifier lifecycle for this attempt. Living here keeps it structurally
    /// tied to KV routing: builtin and occupancy cleanups cannot hold one.
    request_lifecycle: Option<Box<RequestLifecycle>>,
}

impl KvRequestCleanup {
    pub(super) fn new(
        chooser: Arc<KvRouter>,
        context_id: String,
        worker: WorkerWithDpRank,
        booking: Option<AdmittedBooking>,
    ) -> Self {
        let booking = booking.map(AdmittedBooking::commit);
        let approximate_lru = booking.as_ref().and_then(|(booking, _)| {
            let registration = chooser.approximate_lru_rank_registration(worker)?;
            chooser.indexer().begin_approximate_lru_request(
                worker,
                registration.incarnation,
                booking.attempt_id,
            )
        });
        let lifecycle = booking.map(|(booking, demand)| {
            chooser.request_lease_manager().register_local_with_demand(
                booking,
                approximate_lru.clone(),
                demand,
            )
        });
        Self {
            chooser,
            context_id,
            worker,
            approximate_lru,
            lifecycle,
            request_lifecycle: None,
        }
    }

    fn lifecycle(&self) -> Option<&RequestAttemptLease> {
        self.lifecycle.as_ref()
    }

    /// A handle that releases this attempt's scheduler booking ahead of the
    /// lease, for a migration retry that re-books the same request ID.
    pub(super) fn attempt_release(&self) -> Option<RequestAttemptRelease> {
        self.lifecycle().map(RequestAttemptLease::release_handle)
    }

    pub(super) async fn finish(&self) {
        if let Some(lifecycle) = &self.lifecycle {
            lifecycle.finish().await;
        }
    }
}

/// Policy-specific state released by the host's common request lifecycle.
enum RequestCleanup {
    Kv(KvRequestCleanup),
    Stateless {
        worker_id: u64,
    },
    Occupancy {
        worker_id: u64,
        reservation: Option<OccupancyReservation>,
    },
}

impl RequestCleanup {
    fn worker_id(&self) -> u64 {
        match self {
            Self::Kv(cleanup) => cleanup.worker.worker_id,
            Self::Stateless { worker_id } => *worker_id,
            Self::Occupancy { worker_id, .. } => *worker_id,
        }
    }

    fn retarget_worker(&mut self, worker_id: u64) -> Option<u64> {
        match self {
            Self::Kv(_) => {
                debug_assert!(false, "KV cleanup target cannot be retargeted");
                None
            }
            Self::Stateless { worker_id: current } => {
                *current = worker_id;
                None
            }
            Self::Occupancy {
                worker_id: current,
                reservation,
            } => {
                let occupancy = reservation
                    .as_mut()
                    .map(|reservation| reservation.retarget(worker_id));
                *current = worker_id;
                occupancy
            }
        }
    }

    fn context_id(&self) -> Option<&str> {
        match self {
            Self::Kv(cleanup) => Some(&cleanup.context_id),
            Self::Stateless { .. } | Self::Occupancy { .. } => None,
        }
    }

    fn lifecycle(&self) -> Option<&RequestAttemptLease> {
        match self {
            Self::Kv(cleanup) => cleanup.lifecycle(),
            Self::Stateless { .. } | Self::Occupancy { .. } => None,
        }
    }

    fn request_lifecycle_mut(&mut self) -> Option<&mut RequestLifecycle> {
        match self {
            Self::Kv(cleanup) => cleanup.request_lifecycle.as_deref_mut(),
            Self::Stateless { .. } | Self::Occupancy { .. } => None,
        }
    }

    fn take_request_lifecycle(&mut self) -> Option<Box<RequestLifecycle>> {
        match self {
            Self::Kv(cleanup) => cleanup.request_lifecycle.take(),
            Self::Stateless { .. } | Self::Occupancy { .. } => None,
        }
    }

    async fn finish(&mut self) {
        match self {
            Self::Kv(cleanup) => cleanup.finish().await,
            Self::Occupancy { reservation, .. } => drop(reservation.take()),
            Self::Stateless { .. } => {}
        }
    }
}

impl OutputBlockTracker {
    fn new(
        track_output_blocks: bool,
        isl_tokens: usize,
        block_size: usize,
        expected_output_tokens: Option<u32>,
    ) -> Self {
        Self {
            track_output_blocks,
            current_total_blocks: isl_tokens.div_ceil(block_size),
            isl_tokens,
            block_size,
            expected_output_tokens,
            progress_limit: None,
            progress_last: 0,
            progress_invalid: false,
        }
    }

    fn enable_decode_progress(&mut self, output_limit: u32) {
        self.progress_limit = Some(output_limit);
    }

    fn invalidate_decode_progress(&mut self) {
        if self.progress_limit.take().is_some() {
            self.progress_invalid = true;
        }
    }

    fn observe(&mut self, cumulative_osl: usize) -> Option<OutputBlockUpdate> {
        if !self.track_output_blocks && self.progress_limit.is_none() && !self.progress_invalid {
            return None;
        }
        let progress = if std::mem::take(&mut self.progress_invalid) {
            Some(DecodeProgressUpdate::unavailable())
        } else if let Some(limit) = self.progress_limit {
            if cumulative_osl < self.progress_last {
                self.progress_limit = None;
                Some(DecodeProgressUpdate::unavailable())
            } else if cumulative_osl > self.progress_last {
                self.progress_last = cumulative_osl;
                Some(DecodeProgressUpdate::observed(limit, cumulative_osl))
            } else {
                None
            }
        } else {
            None
        };
        let num_blocks = if self.track_output_blocks {
            let new_total_blocks = (self.isl_tokens + cumulative_osl).div_ceil(self.block_size);
            let num_blocks = new_total_blocks.saturating_sub(self.current_total_blocks);
            self.current_total_blocks = self.current_total_blocks.max(new_total_blocks);
            num_blocks
        } else {
            0
        };
        if num_blocks == 0 && progress.is_none() {
            return None;
        }
        // Raw progress supplements the existing path without changing block/OSL-hint semantics.
        let decay_fraction = (num_blocks > 0)
            .then(|| {
                self.expected_output_tokens
                    .map(|expected| (1.0 - cumulative_osl as f64 / expected.max(1) as f64).max(0.0))
            })
            .flatten();
        Some(OutputBlockUpdate {
            num_blocks,
            decay_fraction,
            progress,
        })
    }
}

/// One request attempt from booking to the end of its response stream: the
/// scheduler and approximate-LRU cleanup, observability, streamed output-block
/// tracking, and, once the worker accepted the send, the session-affinity lease.
pub(super) struct RequestGuard {
    cleanup: RequestCleanup,
    observability: RequestObservability,
    output_blocks: OutputBlockTracker,
    approximate_lru: Option<ApproximateRequestLease>,
    materialize_to_approximate_lru: bool,
    wants_classifier_output_hashes: bool,
    separate_classifier_hashes: Option<Box<CanonicalOutputTracker>>,
    output_hashes: Option<CanonicalOutputTracker>,
    record_itl_at_completion: bool,
    prefill_marked: bool,
    migration_state: Option<MigrationState>,
    /// The prefill worker that staged this decode leg's KV cache, if any.
    handoff_prefill_worker_id: Option<u64>,
    kv_hit: Option<KvHitTracking>,
    affinity_lease: Option<AffinityLease>,
    _attempt_lease: Option<LoraDemandLease>,
}

impl RequestGuard {
    pub(super) fn new_kv_with_cleanup(
        request_metrics: Arc<RouterRequestMetrics>,
        mut cleanup: KvRequestCleanup,
        request: &PreprocessedRequest,
        phase: RequestPhase,
        kv_route: Option<RouteObservation>,
        mut request_lifecycle: Option<Box<RequestLifecycle>>,
    ) -> Self {
        if let Some(lifecycle) = request_lifecycle.as_mut() {
            lifecycle.observe_context_tokens(request.expanded_prompt_token_count());
        }
        cleanup.request_lifecycle = request_lifecycle;
        let chooser = &cleanup.chooser;
        let block_size = chooser.block_size() as usize;
        let isl_tokens = request.token_ids.len();
        let expected_output_tokens = request
            .routing
            .as_ref()
            .and_then(|routing| routing.expected_output_tokens);
        let attempt_id = cleanup
            .lifecycle()
            .map(|lifecycle| lifecycle.booking().attempt_id);
        let track_output_blocks =
            attempt_id.is_some() && chooser.kv_router_config().router_track_output_blocks;
        if attempt_id.is_some() {
            request_metrics.requests_started_total.inc();
        }
        let kv_hit = kv_route.map(|route| KvHitTracking {
            prompt_tokens: route.prompt_tokens,
            reused_tokens: Some(request_metrics.observe_kv_route_estimate(
                phase,
                &request.model,
                route.best_router_tokens,
                route.selected_router_tokens,
            )),
        });
        let approximate_lru = cleanup.approximate_lru.clone();
        let materialize_to_approximate_lru = approximate_lru.is_some();
        let classifier = cleanup.request_lifecycle.as_ref().filter(|lifecycle| {
            lifecycle
                .required_request_inputs()
                .contains(dynamo_admission::RequestInputs::OUTPUT_HASHES)
        });
        let new_tracker = || {
            CanonicalOutputTracker::new(request, chooser.block_size(), chooser.lookahead_tokens())
        };
        let prompt_parent = classifier.and_then(|lifecycle| lifecycle.prompt_hash_parent());
        let separate_classifier_hashes = classifier.and_then(|_| {
            let keyed = chooser.tracking_hash.keyed_tracking_hash(
                chooser.tracking_hash_scope(),
                output_hash_options(request, None, chooser.lookahead_tokens()),
            );
            let (tokens, mm_infos) = request.block_mm_routing_info();
            let logical_len = request.logical_routing_len();
            if keyed.is_none() && logical_len == tokens.len() {
                return None;
            }
            let options = output_hash_options(request, mm_infos, chooser.lookahead_tokens());
            let mut tracker = CanonicalOutputTracker::from_parts(
                &tokens[..logical_len],
                mm_infos,
                chooser.block_size(),
                chooser.lookahead_tokens(),
                options.lora_name.map(str::to_owned),
                options.cache_namespace.map(str::to_owned),
            );
            tracker.keyed_hash = keyed;
            tracker.set_prompt_parent(prompt_parent);
            Some(Box::new(tracker))
        });
        let wants_classifier_output_hashes = classifier.is_some();
        let wants_public_classifier_hashes =
            wants_classifier_output_hashes && separate_classifier_hashes.is_none();
        let output_hashes = (materialize_to_approximate_lru || wants_public_classifier_hashes)
            .then(|| {
                let mut tracker = new_tracker();
                if wants_public_classifier_hashes {
                    tracker.set_prompt_parent(prompt_parent);
                }
                tracker
            });
        let mut output_blocks = OutputBlockTracker::new(
            track_output_blocks,
            isl_tokens,
            block_size,
            expected_output_tokens,
        );
        if attempt_id.is_some()
            && chooser.required_worker_inputs().contains(DECODE_PROGRESS)
            && let Some(limit) = decode_progress_output_limit(request, phase)
        {
            output_blocks.enable_decode_progress(limit);
        }
        Self {
            cleanup: RequestCleanup::Kv(cleanup),
            observability: RequestObservability::new(request.tracker.clone(), request_metrics),
            output_blocks,
            approximate_lru,
            materialize_to_approximate_lru,
            wants_classifier_output_hashes,
            separate_classifier_hashes,
            output_hashes,
            record_itl_at_completion: false,
            prefill_marked: false,
            migration_state: request
                .migration_state
                .clone()
                .filter(|_| crate::lora_routing::allows_replay(request)),
            handoff_prefill_worker_id: request
                .routing
                .as_ref()
                .and_then(|routing| routing.prefill_worker_id),
            kv_hit,
            affinity_lease: None,
            _attempt_lease: None,
        }
    }

    pub(super) fn new_builtin(
        request_metrics: Arc<RouterRequestMetrics>,
        worker_id: u64,
        occupancy_reservation: Option<OccupancyReservation>,
        attempt_lease: Option<LoraDemandLease>,
        request: &PreprocessedRequest,
    ) -> Self {
        request_metrics.requests_started_total.inc();
        Self {
            cleanup: match occupancy_reservation {
                Some(reservation) => RequestCleanup::Occupancy {
                    worker_id,
                    reservation: Some(reservation),
                },
                None => RequestCleanup::Stateless { worker_id },
            },
            observability: RequestObservability::new(request.tracker.clone(), request_metrics),
            // Builtin policies do not track scheduler blocks. Emit one final ITL sample
            // when the request completes rather than observing every streamed token.
            output_blocks: OutputBlockTracker::new(false, request.token_ids.len(), 1, None),
            approximate_lru: None,
            materialize_to_approximate_lru: false,
            wants_classifier_output_hashes: false,
            separate_classifier_hashes: None,
            output_hashes: None,
            record_itl_at_completion: true,
            prefill_marked: false,
            migration_state: request
                .migration_state
                .clone()
                .filter(|_| crate::lora_routing::allows_replay(request)),
            handoff_prefill_worker_id: request
                .routing
                .as_ref()
                .and_then(|routing| routing.prefill_worker_id),
            kv_hit: None,
            affinity_lease: None,
            _attempt_lease: attempt_lease,
        }
    }

    pub(super) fn retarget_worker(&mut self, worker_id: u64) -> Option<u64> {
        self.cleanup.retarget_worker(worker_id)
    }

    pub(super) fn record_migration_failure(&self, error: Option<DynamoError>) {
        let Some(state) = self.migration_state.as_ref() else {
            return;
        };
        // A failed KV load is the prefill worker's fault: exclude it so the retry
        // is prefilled elsewhere, and keep this healthy decode worker eligible.
        let worker_id = match self.handoff_prefill_worker_id {
            Some(prefill_worker_id)
                if error.as_ref().is_some_and(|error| {
                    error.retry_hint() == Some(RetryHint::KvTransferFailed)
                }) =>
            {
                prefill_worker_id
            }
            _ => self.cleanup.worker_id(),
        };
        state.record_failure(worker_id, error);
    }

    pub(super) fn request_metrics(&self) -> &RouterRequestMetrics {
        self.observability.request_metrics()
    }

    /// The send is about to start: open the dispatch stage and note when the
    /// request's prefill began.
    pub(super) fn begin_dispatch(&mut self, phase_label: &str, request: &PreprocessedRequest) {
        self.observability.start_dispatch(phase_label);
        self.observability.record_prefill_start(request);
    }

    /// The worker accepted the request: close the dispatch stage and tell the
    /// classifier the request was sent.
    pub(super) fn on_dispatched(&mut self) {
        self.observability.mark_dispatched();
        if let RequestCleanup::Kv(cleanup) = &mut self.cleanup {
            let worker = cleanup.worker;
            if let Some(lifecycle) = cleanup.request_lifecycle.as_mut() {
                lifecycle.sent(worker);
                // The frontend records how the reply ended through the tracker.
                if let Some(tracker) = self.observability.tracker.as_deref() {
                    tracker.set_classifier_progress(lifecycle.progress_updater());
                }
            }
        }
    }

    /// Keep the request's committed session-affinity lease alive for as long as
    /// this guard lives.
    pub(super) fn hold_affinity_lease(&mut self, lease: AffinityLease) {
        self.affinity_lease = Some(lease);
    }

    pub(super) fn has_approximate_lru(&self) -> bool {
        self.approximate_lru.is_some()
    }

    pub(super) async fn acquire_approximate_lru(
        &mut self,
        hashes: RoutingDecisionHashes,
    ) -> Result<(), dynamo_kv_indexer::host::KvRouterError> {
        let parent_hash = hashes.sequence_hashes.last().copied();
        if let Some(output_hashes) = self.output_hashes.as_mut() {
            output_hashes.set_prompt_parent(parent_hash);
        }
        let private_blocks = self
            .output_hashes
            .as_ref()
            .map_or(0, CanonicalOutputTracker::initial_private_blocks);
        let Some(lease) = self.approximate_lru.as_mut() else {
            return Ok(());
        };
        let mode = lease.acquire(hashes, private_blocks).await?;
        if mode != ApproximateAcquireMode::Lru {
            self.materialize_to_approximate_lru = false;
            if !self.wants_classifier_output_hashes || self.separate_classifier_hashes.is_some() {
                self.output_hashes = None;
                return Ok(());
            }
        }
        Ok(())
    }

    /// One response item arrived. Each concern is one step, in the order the
    /// accounting depends on: liveness, the classifier, the prefill boundary,
    /// output-block hashes, observability, then output-block load.
    pub(super) async fn on_item(&mut self, item: &Annotated<LLMEngineOutput>) {
        self.observability.observe_response();
        let new_tokens = item.data.as_ref().map_or(0, |data| data.token_ids.len());
        self.touch_request_lease(new_tokens);
        self.observe_classifier(item, new_tokens);
        self.mark_prefill_on_first_tokens(item).await;
        self.materialize_output_hashes(item);
        self.observability.observe_tokens(new_tokens);
        self.capture_kv_worker_hit(item);
        if item.data.as_ref().is_some_and(|data| {
            data.index.is_some_and(|index| index != 0) || data.finish_reason.is_some()
        }) {
            self.output_blocks.invalidate_decode_progress();
        }
        self.observe_output_blocks().await;
    }

    /// Output tokens prove the request is alive; the request-lease reaper reads this.
    fn touch_request_lease(&self, new_tokens: usize) {
        if new_tokens > 0
            && let Some(lifecycle) = self.cleanup.lifecycle()
        {
            lifecycle.touch();
        }
    }

    fn observe_classifier(&mut self, item: &Annotated<LLMEngineOutput>, new_tokens: usize) {
        let Some(lifecycle) = self.cleanup.request_lifecycle_mut() else {
            return;
        };
        lifecycle.responding();
        lifecycle.observe_output_tokens(new_tokens);
        if let Some(total_tokens) = item
            .data
            .as_ref()
            .and_then(|data| data.completion_usage.as_ref())
            .map(|usage| usage.total_tokens as usize)
        {
            lifecycle.observe_context_tokens(total_tokens);
        }
    }

    /// The first output tokens mean prefill is over: release the prompt's
    /// prefill load on the booking, once.
    async fn mark_prefill_on_first_tokens(&mut self, item: &Annotated<LLMEngineOutput>) {
        if self.prefill_marked {
            return;
        }
        let has_tokens = item
            .data
            .as_ref()
            .is_some_and(|data| !data.token_ids.is_empty());
        if !has_tokens {
            return;
        }
        if let RequestCleanup::Kv(cleanup) = &self.cleanup
            && let Some(lifecycle) = cleanup.lifecycle()
            && lifecycle.is_active()
            && let Err(error) = cleanup
                .chooser
                .mark_prefill_completed_if_booking(lifecycle.booking())
                .await
        {
            tracing::warn!(
                request_id = %cleanup.context_id,
                %error,
                "Failed to mark prefill completed"
            );
        }
        self.prefill_marked = true;
    }

    fn materialize_output_hashes(&mut self, item: &Annotated<LLMEngineOutput>) {
        let should_materialize_lru = self.materialize_to_approximate_lru
            && self
                .cleanup
                .lifecycle()
                .is_some_and(RequestAttemptLease::is_active);
        if !self.wants_classifier_output_hashes && !should_materialize_lru {
            return;
        }
        let Some(data) = item.data.as_ref() else {
            return;
        };
        let branch_index = data.index.unwrap_or(0);
        if branch_index == 0
            && let Some(tracker) = self.separate_classifier_hashes.as_mut()
            && let Some(materialized) = tracker.observe(branch_index, &data.token_ids)
            && let Some(lifecycle) = self.cleanup.request_lifecycle_mut()
        {
            lifecycle.observe_output_sequence_hashes(
                materialized.blocks.iter().map(|block| block.sequence_hash),
            );
        }
        if !should_materialize_lru
            && (self.separate_classifier_hashes.is_some() || branch_index != 0)
        {
            return;
        }
        let Some(output_hashes) = self.output_hashes.as_mut() else {
            return;
        };
        let Some(materialized) = output_hashes.observe(branch_index, &data.token_ids) else {
            return;
        };
        if self.wants_classifier_output_hashes
            && self.separate_classifier_hashes.is_none()
            && branch_index == 0
            && let Some(lifecycle) = self.cleanup.request_lifecycle_mut()
        {
            lifecycle.observe_output_sequence_hashes(
                materialized.blocks.iter().map(|block| block.sequence_hash),
            );
        }
        if should_materialize_lru
            && let Some(lease) = self.approximate_lru.as_ref()
            && let Err(error) = lease.materialize(
                materialized.parent_hash,
                materialized.blocks,
                materialized.start_position,
                materialized.private_blocks,
            )
        {
            tracing::warn!(
                request_id = self.cleanup.context_id().unwrap_or("stateless"),
                %error,
                "Failed to materialize approximate LRU output blocks"
            );
        }
    }

    async fn observe_output_blocks(&mut self) {
        let cumulative_osl = self.observability.cumulative_osl();
        let Some(update) = self.output_blocks.observe(cumulative_osl) else {
            return;
        };
        if let RequestCleanup::Kv(cleanup) = &self.cleanup
            && let Some(lifecycle) = cleanup.lifecycle()
            && lifecycle.is_active()
            && let Err(error) = cleanup
                .chooser
                .update_output_if_booking(
                    lifecycle.booking(),
                    update.num_blocks,
                    update.decay_fraction,
                    update.progress,
                )
                .await
        {
            tracing::warn!(
                request_id = %cleanup.context_id,
                %error,
                "Failed to update tracked output"
            );
        }

        if update.num_blocks > 0 {
            self.observability.observe_output_block_boundary();
        }
    }

    /// The worker finished the response: complete the classifier lifecycle,
    /// record the request's metrics, and release the booking.
    pub(super) async fn complete(&mut self) {
        if let Some(lifecycle) = self.cleanup.request_lifecycle_mut() {
            lifecycle.complete();
        }
        // Metrics must observe the completed request before cleanup releases its state.
        self.observability
            .record_metrics(self.record_itl_at_completion);
        self.cleanup.finish().await;
    }

    /// The attempt did not finish: the client left, the worker failed, or the
    /// host gave up. Abort the classifier lifecycle with `cause`, if any, and
    /// release the booking.
    pub(super) async fn abort(&mut self, cause: Option<&AbortCause>) {
        if let Some(lifecycle) = self.cleanup.request_lifecycle_mut() {
            lifecycle.abort(
                cause.map(dynamo_frontend_protocols::request_state::migration::owned_abort_error),
            );
        }
        self.cleanup.finish().await;
    }

    pub(super) async fn release_for_retry(&mut self) -> bool {
        let Some(migration_state) = self.migration_state.as_ref() else {
            return false;
        };
        let Some(mut lifecycle) = self.cleanup.take_request_lifecycle() else {
            return false;
        };
        lifecycle.prepare_retry();
        migration_state.store_request_lifecycle(lifecycle);
        self.cleanup.finish().await;
        true
    }

    /// The stream was stopped. If the prefill hop marked the stop as one
    /// Migration will retry, park the classifier lifecycle for that retry, as
    /// for a migratable worker failure, and return `true`. Only a stream that
    /// owns the lifecycle takes the mark; any other stop is a cancel.
    pub(super) async fn release_for_retry_after_stop(&mut self) -> bool {
        if self.cleanup.request_lifecycle_mut().is_none()
            || !self
                .migration_state
                .as_ref()
                .is_some_and(|state| state.take_stop_for_retry())
        {
            return false;
        }
        self.release_for_retry().await
    }

    /// Count a worker report once, even if the stream subsequently fails or is cancelled.
    fn capture_kv_worker_hit(&mut self, item: &Annotated<LLMEngineOutput>) {
        let Some(kv) = self.kv_hit.as_mut() else {
            return;
        };
        if kv.reused_tokens.is_none() {
            return;
        }
        let Some(reused) = item
            .data
            .as_ref()
            .and_then(|data| data.engine_data.as_ref())
            .and_then(|data| data.get("kv_cache_hit"))
            .and_then(|value| worker_cache_hit_tokens(kv.prompt_tokens, value))
        else {
            return;
        };
        if let Some(counter) = kv.reused_tokens.take() {
            counter.inc_by(reused);
        }
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        self.observability
            .record_metrics(self.record_itl_at_completion);
        // The affinity lease and RequestCleanup drop with the fields and release their state.
    }
}

#[cfg(test)]
mod kv_cache_hit_tests {
    use super::*;

    fn report(reused: u64) -> serde_json::Value {
        serde_json::json!({
            "prompt_tokens": 100,
            "reused_tokens": reused,
        })
    }

    #[test]
    fn worker_values_may_exceed_router_estimate_and_prompt_length() {
        assert_eq!(worker_cache_hit_tokens(100, &report(135)), Some(135));
    }

    #[test]
    fn missing_invalid_or_mismatched_reports_are_rejected() {
        for value in [
            serde_json::json!({}),
            serde_json::json!({"prompt_tokens": 100}),
            serde_json::json!({"prompt_tokens": 99, "reused_tokens": 70}),
            serde_json::json!({"prompt_tokens": 100, "reused_tokens": -1}),
            serde_json::json!({"prompt_tokens": 100, "reused_tokens": null}),
        ] {
            assert_eq!(worker_cache_hit_tokens(100, &value), None);
        }
    }

    #[test]
    fn zero_reports_and_additive_extensions_are_accepted() {
        let mut value = report(0);
        value["tiers"] = serde_json::json!({"device": 0});
        value["lookup_tokens"] = 0.into();
        assert_eq!(worker_cache_hit_tokens(100, &value), Some(0));
        assert_eq!(
            worker_cache_hit_tokens(100, &report(u64::MAX)),
            Some(u64::MAX)
        );
    }
}

#[cfg(test)]
mod output_block_tests {
    use super::OutputBlockTracker;

    #[test]
    fn counts_every_crossed_boundary_once() {
        let mut tracker = OutputBlockTracker::new(true, 16, 16, None);
        assert!(tracker.observe(0).is_none());
        let first = tracker.observe(1).unwrap();
        assert_eq!(first.num_blocks, 1);
        assert_eq!(first.decay_fraction, None);
        assert!(first.progress.is_none());
        assert!(tracker.observe(16).is_none());
        assert_eq!(tracker.observe(33).unwrap().num_blocks, 2);
        assert!(tracker.observe(33).is_none());
        assert!(tracker.observe(48).is_none());
        assert_eq!(tracker.observe(49).unwrap().num_blocks, 1);
    }

    #[test]
    fn accounts_for_a_partial_prompt_block() {
        let mut tracker = OutputBlockTracker::new(true, 15, 16, None);
        assert!(tracker.observe(1).is_none());
        assert_eq!(tracker.observe(34).unwrap().num_blocks, 3);
        assert!(tracker.observe(49).is_none());
    }

    #[test]
    fn preserves_decay_at_the_observed_output_length() {
        let mut tracker = OutputBlockTracker::new(true, 16, 16, Some(64));
        let update = tracker.observe(32).unwrap();
        assert_eq!(update.num_blocks, 2);
        assert_eq!(update.decay_fraction, Some(0.5));
        let update = tracker.observe(64).unwrap();
        assert_eq!(update.num_blocks, 2);
        assert_eq!(update.decay_fraction, Some(0.0));
        let update = tracker.observe(96).unwrap();
        assert_eq!(update.num_blocks, 2);
        assert_eq!(update.decay_fraction, Some(0.0));

        let mut zero_expected = OutputBlockTracker::new(true, 16, 16, Some(0));
        assert_eq!(zero_expected.observe(32).unwrap().decay_fraction, Some(0.0));
    }

    #[test]
    fn disabled_tracking_emits_no_updates() {
        let mut tracker = OutputBlockTracker::new(false, 16, 16, None);
        assert!(tracker.observe(48).is_none());
        assert_eq!(tracker.current_total_blocks, 1);
    }
}

#[cfg(test)]
mod output_hash_tests {
    use super::*;
    use dynamo_kv_hashing::multimodal::BlockMmObjectInfo;
    use dynamo_kv_hashing::routing::compute_seq_hash_for_block;

    fn direct_blocks(
        tokens: &[u32],
        block_size: u32,
        mm_infos: Option<&[Option<BlockExtraInfo>]>,
        lora_name: Option<&str>,
        cache_namespace: Option<&str>,
        lookahead_tokens: u32,
    ) -> Vec<ApproximateLruBlock> {
        let local_hashes = compute_block_hash_for_seq(
            tokens,
            block_size,
            BlockHashOptions {
                block_mm_infos: mm_infos,
                lora_name,
                cache_namespace,
                lookahead_tokens: Some(lookahead_tokens),
            },
        );
        let sequence_hashes = compute_seq_hash_for_block(&local_hashes);
        local_hashes
            .into_iter()
            .zip(sequence_hashes)
            .map(|(local_hash, sequence_hash)| ApproximateLruBlock {
                local_hash,
                sequence_hash,
            })
            .collect()
    }

    #[test]
    fn streamed_chunks_complete_prompt_tail_and_extend_canonical_chain() {
        let prompt = vec![1, 2, 3];
        let mut tracker = CanonicalOutputTracker::from_parts(&prompt, None, 4, 0, None, None);
        tracker.set_prompt_parent(None);

        let first = tracker.observe(0, &[4, 5]).unwrap();
        assert_eq!(first.start_position, 0);
        assert_eq!(first.private_blocks, 0);
        let second = tracker.observe(0, &[6, 7, 8, 9]).unwrap();
        assert_eq!(second.start_position, 1);
        assert_eq!(second.private_blocks, 0);

        let expected = direct_blocks(&[1, 2, 3, 4, 5, 6, 7, 8], 4, None, None, None, 0);
        assert_eq!(
            first
                .blocks
                .into_iter()
                .chain(second.blocks)
                .collect::<Vec<_>>(),
            expected
        );
    }

    #[test]
    fn keyed_reply_blocks_match_the_next_turn_prompt() {
        use dynamo_router_protocol::identity::RoutingPartitionRef;
        use dynamo_scheduler::host::{
            TrackingHashAlgorithm, TrackingHashConfig, TrackingHashContext, TrackingHashScope,
        };
        let context = TrackingHashContext::new(TrackingHashConfig {
            algorithm: TrackingHashAlgorithm::KeyedXxh3V1,
            key_id: Some("test".into()),
            provider_key: Some([19; 32].into()),
        });
        let scope = TrackingHashScope {
            partition: RoutingPartitionRef::new("model", "group"),
            block_size: 4,
        };
        let options = BlockHashOptions {
            lora_name: Some("adapter"),
            cache_namespace: Some("tenant"),
            ..Default::default()
        };
        let prompt = [1, 2, 3, 4, 5, 6];
        let mut tracker = CanonicalOutputTracker::from_parts(
            &prompt,
            None,
            4,
            0,
            Some("adapter".into()),
            Some("tenant".into()),
        );
        let mut hashes = context.compute_sequence_hashes(scope, &prompt, options, None);
        tracker.set_prompt_parent(hashes.last().copied());
        tracker.keyed_hash = context.keyed_tracking_hash(scope, options);
        for chunk in [&[7, 8, 9][..], &[10, 11, 12, 13]] {
            hashes.extend(
                tracker
                    .observe(0, chunk)
                    .unwrap()
                    .blocks
                    .iter()
                    .map(|block| block.sequence_hash),
            );
        }
        let next_prompt = (1..=13).collect::<Vec<_>>();
        assert_eq!(
            hashes,
            context.compute_sequence_hashes_for_tracking(scope, &next_prompt, options, true, None)
        );
        assert_ne!(
            hashes,
            compute_seq_hash_for_block(&compute_block_hash_for_seq(&next_prompt, 4, options))
        );
    }

    #[test]
    fn incomplete_output_tail_is_not_materialized() {
        let mut tracker = CanonicalOutputTracker::from_parts(&[1], None, 4, 0, None, None);
        assert!(tracker.observe(0, &[2, 3]).is_none());
        assert_eq!(tracker.initial_private_blocks(), 1);
    }

    #[test]
    fn aligned_prompt_reports_partial_output_as_private_occupancy() {
        let prompt = [1, 2, 3, 4];
        let prompt_block = direct_blocks(&prompt, 4, None, None, None, 0);
        let mut tracker = CanonicalOutputTracker::from_parts(&prompt, None, 4, 0, None, None);
        tracker.set_prompt_parent(Some(prompt_block[0].sequence_hash));

        assert!(tracker.observe(0, &[5]).is_none());
        let partial = tracker.observe(0, &[6]).unwrap();
        assert!(partial.blocks.is_empty());
        assert_eq!(partial.private_blocks, 1);

        let completed = tracker.observe(0, &[7, 8, 9]).unwrap();
        assert_eq!(completed.blocks.len(), 1);
        assert_eq!(completed.private_blocks, 0);
    }

    #[test]
    fn prompt_private_blocks_cover_every_allocated_unhashed_block() {
        fn private_blocks(token_count: u32, block_size: u32, lookahead: u32) -> usize {
            let prompt: Vec<u32> = (0..token_count).collect();
            let complete_blocks =
                direct_blocks(&prompt, block_size, None, None, None, lookahead).len();
            let private = prompt_private_blocks(prompt.len(), complete_blocks, block_size as usize);
            // vLLM allocates `cdiv(num_tokens, block_size)` blocks but hashes only the
            // complete ones, so the router must count the rest as private.
            assert_eq!(
                complete_blocks + private,
                prompt.len().div_ceil(block_size as usize),
                "tokens={token_count} block_size={block_size} lookahead={lookahead}"
            );
            let tracker = CanonicalOutputTracker::from_parts(
                &prompt, None, block_size, lookahead, None, None,
            );
            assert_eq!(
                tracker.initial_private_blocks(),
                private,
                "tokens={token_count} block_size={block_size} lookahead={lookahead}"
            );
            private
        }

        for block_size in [2, 16] {
            for lookahead in [0, 1, 3] {
                for token_count in 1..=3 * block_size + lookahead {
                    private_blocks(token_count, block_size, lookahead);
                }
            }
        }
        // A wide lookahead tail spans two blocks, before or after a complete block.
        assert_eq!(private_blocks(4, 2, 3), 2);
        assert_eq!(private_blocks(17, 16, 3), 2);
        assert_eq!(private_blocks(50, 16, 3), 2);
        // An Eagle lookahead token fills a block of its own.
        assert_eq!(private_blocks(33, 16, 1), 1);
    }

    #[test]
    fn wide_lookahead_output_tail_counts_every_spanned_block() {
        let mut tracker = CanonicalOutputTracker::from_parts(&[1, 2], None, 2, 3, None, None);
        assert_eq!(tracker.initial_private_blocks(), 1);

        // The newest token has no KV entry yet, so the computed tail is still one block.
        assert!(tracker.observe(0, &[3]).is_none());
        let spanning = tracker.observe(0, &[4]).unwrap();
        assert!(spanning.blocks.is_empty());
        assert_eq!(spanning.private_blocks, 2);

        // Token 5 completes the first hash window. Tokens 3 and 4 have KV entries but no
        // hash yet, so they still fill one private block.
        let completed = tracker.observe(0, &[5]).unwrap();
        assert_eq!(
            completed.blocks,
            direct_blocks(&[1, 2, 3, 4, 5], 2, None, None, None, 3)
        );
        assert_eq!(completed.private_blocks, 1);
    }

    #[test]
    fn multiple_choice_streams_keep_independent_hash_tails() {
        let prompt = [1, 2, 3, 4];
        let prompt_block = direct_blocks(&prompt, 4, None, None, None, 0);
        let mut tracker = CanonicalOutputTracker::from_parts(&prompt, None, 4, 0, None, None);
        tracker.set_prompt_parent(Some(prompt_block[0].sequence_hash));

        let choice_zero = tracker.observe(0, &[5, 6, 7, 8, 13]).unwrap();
        let choice_one = tracker.observe(1, &[9, 10, 11, 12, 14]).unwrap();
        assert_eq!(choice_zero.start_position, 1);
        assert_eq!(choice_one.start_position, 1);
        assert_eq!(
            choice_zero.blocks[0],
            direct_blocks(&[1, 2, 3, 4, 5, 6, 7, 8], 4, None, None, None, 0)[1]
        );
        assert_eq!(
            choice_one.blocks[0],
            direct_blocks(&[1, 2, 3, 4, 9, 10, 11, 12], 4, None, None, None, 0)[1]
        );
    }

    #[test]
    fn eagle_lora_namespace_and_multimodal_hashing_matches_canonical_path() {
        let prompt = vec![10, 11, 12];
        let mm_infos = vec![Some(BlockExtraInfo {
            mm_objects: vec![BlockMmObjectInfo {
                mm_hash: 42,
                offsets: vec![(0, 2)],
            }],
        })];
        let mut tracker = CanonicalOutputTracker::from_parts(
            &prompt,
            Some(&mm_infos),
            4,
            1,
            Some("adapter-a".to_string()),
            Some("tenant-a".to_string()),
        );

        let first = tracker.observe(0, &[13, 14]).unwrap();
        let second = tracker.observe(0, &[15, 16, 17, 18]).unwrap();
        let expected = direct_blocks(
            &[10, 11, 12, 13, 14, 15, 16, 17, 18],
            4,
            Some(&[mm_infos[0].clone(), None]),
            Some("adapter-a"),
            Some("tenant-a"),
            1,
        );
        assert_eq!(
            first
                .blocks
                .into_iter()
                .chain(second.blocks)
                .collect::<Vec<_>>(),
            expected
        );
    }
}

#[cfg(test)]
mod prefill_start_tests {
    use super::*;

    fn test_request(tracker: Arc<RequestTracker>, annotations: Vec<String>) -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("test".to_string())
            .token_ids(vec![1])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .annotations(annotations)
            .tracker(Some(tracker))
            .build()
            .unwrap()
    }

    fn test_metrics() -> Arc<RouterRequestMetrics> {
        RouterRequestMetrics::for_test(&dynamo_runtime::MetricsRegistry::new())
    }

    async fn dispatch_once(phase: RequestPhase, annotations: Vec<String>) -> Arc<RequestTracker> {
        let tracker = Arc::new(RequestTracker::new());
        let _permit = tracker.set_phase(phase).await;
        let request = test_request(tracker.clone(), annotations);
        RequestObservability::new(request.tracker.clone(), test_metrics())
            .record_prefill_start(&request);
        tracker
    }

    #[tokio::test]
    async fn prefill_dispatch_records_prefill_start() {
        let tracker = dispatch_once(RequestPhase::Prefill, Vec::new()).await;
        assert!(tracker.prefill_wait_time_ms().is_some());
    }

    #[tokio::test]
    async fn aggregated_dispatch_records_prefill_start() {
        let tracker = dispatch_once(RequestPhase::Aggregated, Vec::new()).await;
        assert!(tracker.prefill_wait_time_ms().is_some());
    }

    #[tokio::test]
    async fn decode_only_dispatch_does_not_record_prefill_start() {
        let tracker = dispatch_once(RequestPhase::Decode, Vec::new()).await;
        assert!(tracker.prefill_wait_time_ms().is_none());
    }

    #[tokio::test]
    async fn conditional_disagg_decode_records_local_prefill_start() {
        let tracker = dispatch_once(
            RequestPhase::Decode,
            vec![BYPASS_REMOTE_PREFILL_ANNOTATION.to_string()],
        )
        .await;
        assert!(tracker.prefill_wait_time_ms().is_some());
    }

    /// Pins `RequestTracker`'s first-write-wins contract, which this fix relies on:
    /// the decode leg still reaches dispatch and must neither clear nor overwrite the
    /// timestamp prefill already recorded. Unlike the decode-only case, this passes
    /// against the previous implementation too — it guards the `OnceLock` semantics
    /// rather than the phase check.
    #[tokio::test]
    async fn decode_after_prefill_retains_the_prefill_timestamp() {
        let tracker = Arc::new(RequestTracker::new());
        let metrics = test_metrics();
        let request = test_request(tracker.clone(), Vec::new());

        let prefill_permit = tracker.set_phase(RequestPhase::Prefill).await;
        RequestObservability::new(Some(tracker.clone()), metrics.clone())
            .record_prefill_start(&request);
        let recorded_by_prefill = tracker.prefill_wait_time_ms();
        assert!(recorded_by_prefill.is_some());
        drop(prefill_permit);

        let _decode_permit = tracker.set_phase(RequestPhase::Decode).await;
        RequestObservability::new(Some(tracker.clone()), metrics).record_prefill_start(&request);
        assert_eq!(tracker.prefill_wait_time_ms(), recorded_by_prefill);
    }
}

#[cfg(test)]
mod decode_progress_tests {
    use super::*;

    #[test]
    fn decode_progress_metadata_does_not_allocate_a_scheduler_block() {
        let mut tracker = OutputBlockTracker::new(true, 15, 16, None);
        tracker.enable_decode_progress(128);
        let update = tracker.observe(1).unwrap();
        assert_eq!(update.num_blocks, 0);
        assert_eq!(update.decay_fraction, None);
        assert!(update.progress.is_some());
        assert!(tracker.observe(1).is_none());
        assert_eq!(tracker.observe(2).unwrap().num_blocks, 1);
    }

    #[test]
    fn decode_progress_invalidates_without_fabricating_output() {
        let mut tracker = OutputBlockTracker::new(true, 15, 16, None);
        tracker.enable_decode_progress(128);
        tracker.observe(1).unwrap();
        tracker.invalidate_decode_progress();
        let update = tracker.observe(1).unwrap();
        assert_eq!(update.num_blocks, 0);
        assert!(update.progress.is_some());
        assert!(tracker.observe(1).is_none());
    }

    #[test]
    fn decode_progress_is_independent_of_output_block_tracking() {
        let mut tracker = OutputBlockTracker::new(false, 15, 16, Some(64));
        tracker.enable_decode_progress(128);
        for cumulative_osl in [8, 32] {
            let update = tracker.observe(cumulative_osl).unwrap();
            assert_eq!(update.num_blocks, 0);
            assert_eq!(update.decay_fraction, None);
            assert!(update.progress.is_some());
            assert_eq!(tracker.current_total_blocks, 1);
        }
        assert!(tracker.observe(32).is_none());
    }

    #[test]
    fn decode_progress_supports_limited_requests() {
        let mut request = PreprocessedRequest::builder()
            .model("test".to_string())
            .token_ids(vec![1])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap();
        request.stop_conditions.max_tokens = Some(128);
        request.stop_conditions.ignore_eos = Some(true);
        let phase = RequestPhase::Aggregated;
        assert_eq!(decode_progress_output_limit(&request, phase), Some(128));
        for unsupported_phase in [RequestPhase::Prefill, RequestPhase::Decode] {
            assert_eq!(
                decode_progress_output_limit(&request, unsupported_phase),
                None
            );
        }
        request.stop_conditions.max_tokens = None;
        assert_eq!(decode_progress_output_limit(&request, phase), None);
        request.stop_conditions.max_tokens = Some(0);
        assert_eq!(decode_progress_output_limit(&request, phase), None);
        request.stop_conditions.max_tokens = Some(128);
        request.stop_conditions.ignore_eos = Some(false);
        assert_eq!(decode_progress_output_limit(&request, phase), Some(128));
        request.stop_conditions.ignore_eos = Some(true);
        request.sampling_options.n = Some(2);
        assert_eq!(decode_progress_output_limit(&request, phase), None);
        request.sampling_options.n = Some(1);
        request.stop_conditions.stop = Some(vec!["stop".to_string()]);
        request.stop_conditions.stop_token_ids = Some(vec![1]);
        request.stop_conditions.stop_token_ids_visible = Some(vec![2]);
        request.stop_conditions.stop_token_ids_hidden = Some(vec![3]);
        assert_eq!(decode_progress_output_limit(&request, phase), Some(128));
        request.sampling_options.best_of = Some(2);
        assert_eq!(decode_progress_output_limit(&request, phase), None);
    }

    #[test]
    fn canonical_output_tracker_extends_prompt_sequence_hashes() {
        let block_size = 4u32;
        let prompt: Vec<u32> = vec![10, 11, 12, 13, 14, 15];
        let output: Vec<u32> = vec![16, 17, 18, 19, 20, 21, 22];

        let mut prompt_hashes =
            dynamo_kv_hashing::routing::TokensWithHashes::new(prompt.clone(), block_size);
        let prompt_seq = prompt_hashes.get_or_compute_seq_hashes().to_vec();
        assert_eq!(prompt_seq.len(), 1);

        let mut combined = prompt.clone();
        combined.extend_from_slice(&output);
        let mut full_hashes =
            dynamo_kv_hashing::routing::TokensWithHashes::new(combined, block_size);
        let full_seq = full_hashes.get_or_compute_seq_hashes().to_vec();
        assert_eq!(full_seq.len(), 3);
        assert_eq!(full_seq[0], prompt_seq[0]);

        let request = PreprocessedRequest::builder()
            .model("test".to_string())
            .token_ids(prompt)
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap();
        let mut tracker = CanonicalOutputTracker::new(&request, block_size, 0);
        tracker.set_prompt_parent(prompt_seq.last().copied());

        let mut emitted = Vec::new();
        for &tok in &output {
            if let Some(materialized) = tracker.observe(0, &[tok]) {
                emitted.extend(materialized.blocks.iter().map(|b| b.sequence_hash));
            }
        }
        assert_eq!(emitted, vec![full_seq[1], full_seq[2]]);
    }
}
