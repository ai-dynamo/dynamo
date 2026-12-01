// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-request tracker for capturing request lifecycle metrics.
//!
//! This module provides [`RequestTracker`] for tracking timing and routing information
//! that can be returned to clients via the `nvext` response field.

use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use dynamo_admission::host::RequestProgressUpdater;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use utoipa::ToSchema;

use crate::protocols::common::extensions::WorkerIdInfo;

pub(crate) const CLIENT_STREAMING_CONTEXT_KEY: &str = "client_streaming";

/// Worker type constants for Prometheus metric labels.
/// These are stored in RequestTracker at routing time to avoid costly MDC lookups
/// when updating per-worker metrics (TTFT, ITL).
pub const WORKER_TYPE_PREFILL: &str = "prefill";
pub const WORKER_TYPE_DECODE: &str = "decode";

/// Phase of the request in disaggregated serving.
///
/// Used to determine which worker ID field to record when routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RequestPhase {
    /// Prefill-only phase (disaggregated serving)
    Prefill,
    /// Decode phase (disaggregated serving)
    Decode,
    /// Aggregated mode - same worker handles both prefill and decode
    #[default]
    Aggregated,
}

impl RequestPhase {
    /// Stable label value, shared by every metric labelled `phase`.
    pub const fn as_str(self) -> &'static str {
        match self {
            RequestPhase::Prefill => "prefill",
            RequestPhase::Decode => "decode",
            RequestPhase::Aggregated => "aggregated",
        }
    }
}

impl std::fmt::Display for RequestPhase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The worker selected for one phase of an attempt.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RoutedWorker {
    pub(crate) id: Option<u64>,
    pub(crate) dp_rank: Option<u32>,
    /// Stored at routing time so metrics need no MDC lookup.
    pub(crate) worker_type: Option<&'static str>,
}

/// The workers of the latest routed attempt. Each field is first-write-wins within an attempt.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RoutedWorkers {
    pub(crate) prefill: RoutedWorker,
    pub(crate) decode: RoutedWorker,
    /// A retry began, so its first write replaces these workers. Until then they still name
    /// the failed attempt, for a request that ends before it is routed again.
    superseded: bool,
}

impl RoutedWorkers {
    fn current_attempt(&mut self) -> &mut Self {
        if self.superseded {
            *self = Self::default();
        }
        self
    }
}

/// Per-request tracker for timing and routing metrics.
///
/// Captures information throughout the request lifecycle:
/// - `request_received`: When the request was received
/// - `prefill_start_time`: When prefill started (for disaggregated serving)
/// - `first_token_time`: When the first token was generated
/// - `request_finish_time`: When the last token was generated (updated incrementally)
/// - KV cache hit rate information
/// - Worker IDs and types for per-worker Prometheus metrics
///
/// ## Concurrency primitives
///
/// **`OnceLock` (first-write-wins):** Used for values that must capture the earliest
/// observation and ignore later writes. In disaggregated serving, both prefill and decode
/// phases may call `record_first_token`; `OnceLock` ensures the prefill phase's TTFT is
/// preserved. Also used for one-shot metadata: `prefill_start_time`, KV hit info,
/// ISL/cached tokens, and tokenizer latency.
///
/// **`Mutex` (last-write-wins):** Used for values where later phases should overwrite
/// earlier ones. `request_finish_time` is updated incrementally at each output block
/// boundary so that `avg_itl_ms()` stays current during streaming, and the decode
/// phase's final finish naturally overwrites the prefill phase's earlier finish.
/// `phase` also uses a Mutex since it transitions across phases, and so does `workers`,
/// which a migration replaces as a whole.
///
/// **`AtomicU64`:** Used for frequently updated counters (`osl_tokens`) and
/// accumulated detokenize timing, where lock-free updates are beneficial.
#[derive(Debug)]
pub struct RequestTracker {
    /// When the request was received (monotonic clock for duration calculations)
    request_received: Instant,

    /// When the request was received (wall clock time as epoch milliseconds)
    request_received_epoch_ms: u64,

    /// How long the request had been in the system before this process received it, as stamped
    /// by an upstream router or gateway. Unset for a request received from a client.
    upstream_elapsed: OnceLock<Duration>,

    /// When prefill started (for disaggregated serving) - set once via OnceLock
    prefill_start_time: OnceLock<Instant>,

    /// When the first token was generated (set once via OnceLock).
    /// In disaggregated serving, the prefill phase records this first and the
    /// decode phase's attempt is silently ignored, preserving the real TTFT.
    first_token_time: OnceLock<Instant>,

    first_content_token_time: OnceLock<Instant>,

    /// When the decode worker produced its first token (set once via OnceLock).
    /// Separate from `first_token_time` because in disaggregated serving, the prefill
    /// phase locks `first_token_time` first. This field captures the decode phase's
    /// first token for KV transfer latency estimation (`decode_first_token - prefill_complete`).
    decode_first_token_time: OnceLock<Instant>,

    /// When the request finished. Mutex allows the last router phase to
    /// record the final finish time.
    request_finish_time: Mutex<Option<Instant>>,

    /// Effective KV cache overlap blocks (weighted prefix cache hits) - set once via OnceLock
    kv_overlap_blocks: OnceLock<f64>,

    /// Input sequence length in blocks (for hit rate calculation) - set once via OnceLock
    isl_blocks: OnceLock<usize>,

    /// Input sequence length in tokens - set once via OnceLock
    isl_tokens: OnceLock<usize>,

    /// Number of cached tokens derived from the effective cache hit - set once via OnceLock
    cached_tokens: OnceLock<usize>,

    /// Output sequence length in tokens - updated atomically as tokens stream back
    osl_tokens: AtomicU64,

    /// Prefill and decode workers. In aggregated mode both name the same worker.
    workers: Mutex<RoutedWorkers>,

    /// Request phase (Prefill/Decode/Aggregated)
    phase: Mutex<RequestPhase>,

    /// Semaphore for coordinating phase transitions.
    /// Acquiring a permit blocks subsequent set_phase calls until the permit is dropped.
    /// This prevents race conditions in the bootstrap optimization path where prefill
    /// runs in background and needs to complete worker recording before phase changes.
    phase_semaphore: Arc<Semaphore>,

    /// How long it took to tokenize the input
    tokenize_latency: OnceLock<Duration>,

    /// Accumulated time spent detokenizing output tokens for this request (nanoseconds)
    detokenize_total_ns: AtomicU64,

    /// Number of detokenize samples accumulated for this request
    detokenize_count: AtomicU64,

    /// Router scheduler queue depth at routing time (how many requests were pending)
    router_queue_depth: OnceLock<usize>,

    /// When the prefill result arrived at the router (disaggregated, original path only).
    /// Set after the first output is received from the prefill worker.
    prefill_complete_time: OnceLock<Instant>,

    /// Timing computed in another process — a standalone router built on the
    /// KV-router bindings (`PushRouter`) — and injected here so `get_timing_info()`
    /// reports it even though the local `record_*` timestamps were never set in this
    /// process. First-write-wins.
    external_timing: OnceLock<TimingInfo>,

    /// Tokenized prompt forwarded from a standalone router's query-only response
    /// (GAIE Stage 1), so the frontend can surface it in `nvext.token_ids` without
    /// re-tokenizing. Lives here rather than on `routing_data` because the preprocessor
    /// drains `routing_data` before the delta generator runs. First-write-wins.
    external_query_token_ids: OnceLock<Vec<u32>>,

    /// Frontend-rendered prompt tokens retained only for an explicit
    /// `nvext.extra_fields=["prompt_token_ids"]` response request.
    /// First-write-wins because one response generator owns one prompt.
    prompt_token_ids: OnceLock<Vec<u32>>,

    /// The request classifier's write handle for this request, left here by the router at
    /// each dispatch so the frontend can record how the reply ended: tool-call parsing
    /// decides that, sometimes after the router's response stream is finished. The latest
    /// dispatch wins because a retry can begin a new classifier lifecycle.
    classifier_progress: Mutex<Option<RequestProgressUpdater>>,
}

/// Data a standalone router (running the `PushRouter` bindings in its own process)
/// hands back to the frontend on the engine output's `routing_data` field,
/// so router-side measurements join the frontend's per-request trace/metrics. Plain
/// data, so it survives the Rust->Python->Rust router round-trip (annotations don't).
#[derive(ToSchema, Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
pub struct RoutingData {
    /// Per-request timing measured by the router (prefill/ttft/kv_hit/queue/total).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timing: Option<TimingInfo>,

    /// Worker attribution measured by the router (prefill/decode worker IDs + DP ranks),
    /// read back by the prefill router for disaggregated routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_id: Option<WorkerIdInfo>,

    /// Tokenized prompt returned by a query-only (GAIE Stage 1) response so it can be
    /// reused without re-tokenizing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_ids: Option<Vec<u32>>,
}

impl RequestTracker {
    /// Apply metadata forwarded by a standalone router to this request's tracker.
    pub(crate) fn ingest_routing_data(&self, data: RoutingData) {
        if let Some(timing) = data.timing {
            self.set_external_timing(timing);
        }
        if let Some(worker_id) = data.worker_id {
            self.set_external_worker_info(worker_id);
        }
        if let Some(token_ids) = data.token_ids {
            self.set_external_query_token_ids(token_ids);
        }
    }

    /// Create a new request tracker, capturing the current time as request received.
    pub fn new() -> Self {
        let now = Instant::now();
        let epoch_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        RequestTracker {
            request_received: now,
            request_received_epoch_ms: epoch_ms,
            upstream_elapsed: OnceLock::new(),
            prefill_start_time: OnceLock::new(),
            first_token_time: OnceLock::new(),
            first_content_token_time: OnceLock::new(),
            decode_first_token_time: OnceLock::new(),
            request_finish_time: Mutex::new(None),
            kv_overlap_blocks: OnceLock::new(),
            isl_blocks: OnceLock::new(),
            isl_tokens: OnceLock::new(),
            cached_tokens: OnceLock::new(),
            osl_tokens: AtomicU64::new(0),
            workers: Mutex::new(RoutedWorkers::default()),
            phase: Mutex::new(RequestPhase::Aggregated),
            phase_semaphore: Arc::new(Semaphore::new(1)),
            tokenize_latency: OnceLock::new(),
            detokenize_total_ns: AtomicU64::new(0),
            detokenize_count: AtomicU64::new(0),
            router_queue_depth: OnceLock::new(),
            prefill_complete_time: OnceLock::new(),
            external_timing: OnceLock::new(),
            external_query_token_ids: OnceLock::new(),
            prompt_token_ids: OnceLock::new(),
            classifier_progress: Mutex::new(None),
        }
    }

    /// Create a tracker for a request an upstream router dispatched `upstream_elapsed` after the
    /// frontend received it. Only [`Self::elapsed_since_arrival`] counts that time; every other
    /// timing starts when this process received the request.
    pub fn with_upstream_elapsed(upstream_elapsed: Duration) -> Self {
        let tracker = Self::new();
        tracker.set_upstream_elapsed(upstream_elapsed);
        tracker
    }

    /// Record how long the request had been in the system before this process received it.
    /// For a tracker that exists before that age is known, such as the one the response
    /// generator creates. The first value stands.
    pub fn set_upstream_elapsed(&self, upstream_elapsed: Duration) {
        let _ = self.upstream_elapsed.set(upstream_elapsed);
    }

    /// Record when prefill started. Returns true if this was the first call.
    pub fn record_prefill_start(&self) -> bool {
        self.prefill_start_time.set(Instant::now()).is_ok()
    }

    pub fn record_first_token(&self) {
        let _ = self.first_token_time.set(Instant::now());
    }

    /// Record when the decode worker produced its first token.
    /// Used for KV transfer latency estimation in disaggregated serving.
    pub fn record_decode_first_token(&self) {
        let _ = self.decode_first_token_time.set(Instant::now());
    }

    pub fn record_finish(&self) {
        *self.request_finish_time.lock() = Some(Instant::now());
    }

    pub(crate) fn record_finish_if_missing(&self) {
        self.request_finish_time
            .lock()
            .get_or_insert_with(Instant::now);
    }

    /// Record KV cache hit information. Returns true if this was the first call.
    pub fn record_kv_hit(&self, overlap_blocks: f64, isl_blocks: usize) -> bool {
        let overlap_set = self.kv_overlap_blocks.set(overlap_blocks).is_ok();
        let isl_set = self.isl_blocks.set(isl_blocks).is_ok();
        overlap_set && isl_set
    }

    /// Record input sequence length in tokens and cached token count when known.
    pub fn record_isl(&self, isl_tokens: usize, cached_tokens: Option<usize>) {
        let _ = self.isl_tokens.set(isl_tokens);
        if let Some(cached_tokens) = cached_tokens {
            let _ = self.cached_tokens.set(cached_tokens);
        }
    }

    pub fn isl_tokens(&self) -> Option<usize> {
        self.isl_tokens.get().copied()
    }

    pub fn cached_tokens(&self) -> Option<usize> {
        self.cached_tokens.get().copied()
    }

    /// Record current output sequence length in tokens. Updated at each output block boundary.
    pub fn record_osl(&self, osl: usize) {
        self.osl_tokens.store(osl as u64, Ordering::Relaxed);
    }

    pub fn osl_tokens(&self) -> u64 {
        self.osl_tokens.load(Ordering::Relaxed)
    }

    /// Time from request received to prefill start (queue/wait time) in milliseconds.
    pub fn prefill_wait_time_ms(&self) -> Option<f64> {
        self.prefill_start_time
            .get()
            .map(|t| t.duration_since(self.request_received).as_secs_f64() * 1000.0)
    }

    /// Time from prefill start to first token (prefill execution time) in milliseconds.
    pub fn prefill_time_ms(&self) -> Option<f64> {
        let prefill_start = self.prefill_start_time.get()?;
        let first_token = self.first_token_time.get()?;
        Some(first_token.duration_since(*prefill_start).as_secs_f64() * 1000.0)
    }

    pub fn ttft_ms(&self) -> Option<f64> {
        let first_token = self.first_token_time.get()?;
        Some(
            first_token
                .duration_since(self.request_received)
                .as_secs_f64()
                * 1000.0,
        )
    }

    pub(crate) fn record_first_content_token(&self) {
        let _ = self.first_content_token_time.set(Instant::now());
    }

    pub(crate) fn time_to_first_content_token_ms(&self) -> Option<f64> {
        self.first_content_token_time
            .get()
            .map(|time| time.duration_since(self.request_received).as_secs_f64() * 1000.0)
    }

    pub fn total_time_ms(&self) -> Option<f64> {
        let finish = (*self.request_finish_time.lock())?;
        Some(finish.duration_since(self.request_received).as_secs_f64() * 1000.0)
    }

    /// Average inter-token latency in milliseconds.
    /// Computed as (finish_time - first_token_time) / (osl - 1).
    /// Returns None if fewer than 2 output tokens or times not recorded.
    pub fn avg_itl_ms(&self) -> Option<f64> {
        let first_token = *self.first_token_time.get()?;
        let finish = (*self.request_finish_time.lock())?;
        let osl = self.osl_tokens.load(Ordering::Relaxed);
        if osl < 2 {
            return None;
        }
        let decode_duration = finish.duration_since(first_token).as_secs_f64() * 1000.0;
        Some(decode_duration / (osl - 1) as f64)
    }

    pub fn request_received_epoch_ms(&self) -> u64 {
        self.request_received_epoch_ms
    }

    /// Time since the frontend received the request, on the monotonic clock: the time since
    /// this process received it plus the time upstream routers held it before that.
    pub fn elapsed_since_arrival(&self) -> Duration {
        self.upstream_elapsed
            .get()
            .copied()
            .unwrap_or_default()
            .saturating_add(self.request_received.elapsed())
    }

    /// KV cache hit rate as a ratio (0.0 to 1.0).
    pub fn kv_hit_rate(&self) -> Option<f64> {
        let overlap = *self.kv_overlap_blocks.get()?;
        let isl = *self.isl_blocks.get()?;
        if isl == 0 {
            return None;
        }
        Some(overlap / isl as f64)
    }

    /// Set the request phase and return a permit that blocks subsequent phase changes.
    ///
    /// The returned permit must be dropped to allow the next `set_phase` call to proceed.
    /// In the bootstrap optimization path, the permit is held and passed to the spawned
    /// prefill task, ensuring routing completes before the phase changes.
    pub async fn set_phase(&self, phase: RequestPhase) -> OwnedSemaphorePermit {
        let permit = self
            .phase_semaphore
            .clone()
            .acquire_owned()
            .await
            .expect("phase semaphore should never be closed");
        *self.phase.lock() = phase;
        permit
    }

    /// Get the current request phase.
    pub fn phase(&self) -> RequestPhase {
        *self.phase.lock()
    }

    fn record_once<T: Copy + PartialEq + std::fmt::Debug>(
        slot: &mut Option<T>,
        value: T,
        field_name: &'static str,
    ) {
        let existing = *slot.get_or_insert(value);
        if existing != value {
            tracing::error!(
                field = field_name,
                ?existing,
                new = ?value,
                "Conflicting request tracker write"
            );
        }
    }

    fn record_prefill_worker(
        worker: &mut RoutedWorker,
        instance_id: u64,
        dp_rank: Option<u32>,
        worker_type: &'static str,
    ) {
        Self::record_once(&mut worker.id, instance_id, "prefill_worker_id");
        if let Some(rank) = dp_rank {
            Self::record_once(&mut worker.dp_rank, rank, "prefill_dp_rank");
        }
        Self::record_once(&mut worker.worker_type, worker_type, "prefill_worker_type");
    }

    fn record_decode_worker(
        worker: &mut RoutedWorker,
        instance_id: u64,
        dp_rank: Option<u32>,
        worker_type: &'static str,
    ) {
        Self::record_once(&mut worker.id, instance_id, "decode_worker_id");
        if let Some(rank) = dp_rank {
            Self::record_once(&mut worker.dp_rank, rank, "decode_dp_rank");
        }
        Self::record_once(&mut worker.worker_type, worker_type, "decode_worker_type");
    }

    /// Start a migration retry: the next worker recorded replaces those of the failed attempt.
    pub(crate) fn begin_retry(&self) {
        self.workers.lock().superseded = true;
    }

    /// Record worker ID, optional DP rank, and worker type based on the current phase.
    ///
    /// Worker ID and type are recorded as soon as they are known. DP rank is recorded only
    /// when it is concrete, allowing the unresolved rank to remain unset until later.
    pub fn record_worker(&self, instance_id: u64, dp_rank: Option<u32>, worker_type: &'static str) {
        let phase = self.phase();
        let mut guard = self.workers.lock();
        let RoutedWorkers {
            prefill, decode, ..
        } = guard.current_attempt();
        match phase {
            RequestPhase::Prefill => {
                Self::record_prefill_worker(prefill, instance_id, dp_rank, worker_type)
            }
            RequestPhase::Decode => {
                Self::record_decode_worker(decode, instance_id, dp_rank, worker_type)
            }
            RequestPhase::Aggregated => {
                Self::record_prefill_worker(prefill, instance_id, dp_rank, worker_type);
                Self::record_decode_worker(decode, instance_id, dp_rank, worker_type);
            }
        }
    }

    pub fn record_tokenize_latency(&self, l: Duration) {
        let _ = self.tokenize_latency.set(l);
    }

    pub fn tokenize_latency(&self) -> Option<Duration> {
        self.tokenize_latency.get().copied()
    }

    pub fn record_detokenize_latency(&self, l: Duration) {
        // u128 -> u64 is safe because max u64 in nanos is over 500 years
        let delta_ns = u64::try_from(l.as_nanos()).unwrap_or(u64::MAX);
        // On an x86 system these atomics are very cheap
        let _ = self.detokenize_total_ns.fetch_update(
            Ordering::Relaxed,
            Ordering::Relaxed,
            // Saturating add to avoid wrapping to a nonsensical average on overflow.
            |current| Some(current.saturating_add(delta_ns)),
        );
        self.detokenize_count.fetch_add(1, Ordering::Relaxed);
    }

    pub fn detokenize_total_latency(&self) -> Option<Duration> {
        let total_ns = self.detokenize_total_ns.load(Ordering::Relaxed);
        let count = self.detokenize_count.load(Ordering::Relaxed);
        if count == 0 {
            // We recorded no observations
            None
        } else {
            Some(Duration::from_nanos(total_ns))
        }
    }

    pub fn detokenize_count(&self) -> u64 {
        self.detokenize_count.load(Ordering::Relaxed)
    }

    /// Record router scheduler queue depth at routing time.
    pub fn record_router_queue_depth(&self, depth: usize) {
        let _ = self.router_queue_depth.set(depth);
    }

    /// Get the router scheduler queue depth recorded at routing time.
    pub fn router_queue_depth(&self) -> Option<usize> {
        self.router_queue_depth.get().copied()
    }

    /// Leave the request classifier's write handle, replacing an earlier dispatch's.
    pub(crate) fn set_classifier_progress(&self, progress: RequestProgressUpdater) {
        *self.classifier_progress.lock() = Some(progress);
    }

    /// The request classifier's write handle from the latest dispatch, if any.
    pub(crate) fn classifier_progress(&self) -> Option<RequestProgressUpdater> {
        self.classifier_progress.lock().clone()
    }

    /// Record when the prefill result was received by the router.
    /// Returns true if this was the first call (OnceLock first-write-wins).
    pub fn record_prefill_complete(&self) -> bool {
        self.prefill_complete_time.set(Instant::now()).is_ok()
    }

    /// Upper-bound estimation of KV cache transfer latency in seconds.
    /// Computed as `decode_first_token_time - prefill_complete_time`, which captures:
    /// router dispatch overhead + network + KV transfer (NIXL) + one decode forward pass.
    /// Works for all disaggregated paths (original and bootstrap).
    /// Returns None if either timestamp was not recorded.
    pub fn kv_transfer_estimated_latency_secs(&self) -> Option<f64> {
        let complete = *self.prefill_complete_time.get()?;
        let first_tok = *self.decode_first_token_time.get()?;
        Some(first_tok.saturating_duration_since(complete).as_secs_f64())
    }

    /// Get worker ID information if any worker IDs have been recorded.
    pub fn get_worker_info(&self) -> Option<WorkerIdInfo> {
        let RoutedWorkers {
            prefill, decode, ..
        } = self.workers();

        if prefill.id.is_none() && decode.id.is_none() {
            return None;
        }

        Some(WorkerIdInfo {
            prefill_worker_id: prefill.id,
            prefill_dp_rank: prefill.dp_rank,
            decode_worker_id: decode.id,
            decode_dp_rank: decode.dp_rank,
        })
    }

    /// All worker fields under one lock, so they describe the same attempt.
    pub(crate) fn workers(&self) -> RoutedWorkers {
        *self.workers.lock()
    }

    /// Get the decode worker ID if recorded.
    pub fn decode_worker_id(&self) -> Option<u64> {
        self.workers.lock().decode.id
    }

    /// Get the decode DP rank if recorded.
    pub fn decode_dp_rank(&self) -> Option<u32> {
        self.workers.lock().decode.dp_rank
    }

    /// Get the prefill worker ID if recorded.
    pub fn prefill_worker_id(&self) -> Option<u64> {
        self.workers.lock().prefill.id
    }

    /// Get the prefill DP rank if recorded.
    pub fn prefill_dp_rank(&self) -> Option<u32> {
        self.workers.lock().prefill.dp_rank
    }

    /// Get the prefill worker type if recorded.
    pub fn prefill_worker_type(&self) -> Option<&'static str> {
        self.workers.lock().prefill.worker_type
    }

    /// Get the decode worker type if recorded.
    pub fn decode_worker_type(&self) -> Option<&'static str> {
        self.workers.lock().decode.worker_type
    }

    /// Inject timing measured in another process (a standalone router); `get_timing_info`
    /// merges its fields in (see there). First-write-wins: with `n > 1` the first terminal
    /// choice to arrive fixes the request-level snapshot (per-choice timing is out of scope).
    pub fn set_external_timing(&self, timing: TimingInfo) {
        let _ = self.external_timing.set(timing);
    }

    /// Stash the tokenized prompt forwarded by a standalone router's query-only response
    /// (GAIE Stage 1) so `build_response_nvext` can surface it in `nvext.token_ids`.
    /// First-write-wins.
    pub fn set_external_query_token_ids(&self, token_ids: Vec<u32>) {
        let _ = self.external_query_token_ids.set(token_ids);
    }

    /// Retain the frontend's authoritative rendered prompt token sequence for
    /// opt-in response emission. First-write-wins.
    pub fn set_prompt_token_ids(&self, token_ids: Vec<u32>) {
        let _ = self.prompt_token_ids.set(token_ids);
    }

    /// Overlay worker attribution forwarded by a standalone router (on the first chunk's
    /// `routing_data.worker_id`) onto this tracker so `get_worker_info`, the metrics
    /// annotation, and `build_response_nvext` surface it on the split-router path.
    /// First-write-wins per field within an attempt: this process's own recordings take
    /// precedence.
    pub fn set_external_worker_info(&self, info: WorkerIdInfo) {
        let mut guard = self.workers.lock();
        let RoutedWorkers {
            prefill, decode, ..
        } = guard.current_attempt();
        if let Some(id) = info.prefill_worker_id {
            Self::record_once(&mut prefill.id, id, "prefill_worker_id");
        }
        if let Some(rank) = info.prefill_dp_rank {
            Self::record_once(&mut prefill.dp_rank, rank, "prefill_dp_rank");
        }
        if let Some(id) = info.decode_worker_id {
            Self::record_once(&mut decode.id, id, "decode_worker_id");
        }
        if let Some(rank) = info.decode_dp_rank {
            Self::record_once(&mut decode.dp_rank, rank, "decode_dp_rank");
        }
    }

    /// The query-only tokenized prompt forwarded from a standalone router, if any.
    pub fn query_token_ids(&self) -> Option<&[u32]> {
        self.external_query_token_ids.get().map(Vec::as_slice)
    }

    /// The frontend-rendered prompt token sequence, when explicitly retained.
    pub fn prompt_token_ids(&self) -> Option<&[u32]> {
        self.prompt_token_ids.get().map(Vec::as_slice)
    }

    /// Per-request timing. Starts from this process's own measurements; in the split-router
    /// topology, router-injected fields (`prefill_*`/`ttft_ms`/`kv_hit_rate`/`router_queue_depth`/
    /// `kv_transfer_estimated_latency_ms`) fill the gaps the frontend can't measure. This
    /// process keeps its own `request_received_ms` and `total_time_ms` (true end-to-end) wherever
    /// it has them — each field uses the local value if set, else the router's.
    pub fn get_timing_info(&self) -> TimingInfo {
        let mut info = TimingInfo {
            request_received_ms: self.request_received_epoch_ms,
            prefill_wait_time_ms: self.prefill_wait_time_ms(),
            prefill_time_ms: self.prefill_time_ms(),
            ttft_ms: self.ttft_ms(),
            time_to_first_content_token_ms: self.time_to_first_content_token_ms(),
            total_time_ms: self.total_time_ms(),
            kv_hit_rate: self.kv_hit_rate(),
            router_queue_depth: self.router_queue_depth(),
            kv_transfer_estimated_latency_ms: self
                .kv_transfer_estimated_latency_secs()
                .map(|s| s * 1000.0),
        };
        if let Some(ext) = self.external_timing.get() {
            // Local value wins where measured; the router fills the rest.
            info.prefill_wait_time_ms = info.prefill_wait_time_ms.or(ext.prefill_wait_time_ms);
            info.prefill_time_ms = info.prefill_time_ms.or(ext.prefill_time_ms);
            info.ttft_ms = info.ttft_ms.or(ext.ttft_ms);
            info.total_time_ms = info.total_time_ms.or(ext.total_time_ms);
            info.kv_hit_rate = info.kv_hit_rate.or(ext.kv_hit_rate);
            info.router_queue_depth = info.router_queue_depth.or(ext.router_queue_depth);
            info.kv_transfer_estimated_latency_ms = info
                .kv_transfer_estimated_latency_ms
                .or(ext.kv_transfer_estimated_latency_ms);
        }
        info
    }
}

impl Default for RequestTracker {
    fn default() -> Self {
        Self::new()
    }
}

/// Timing information for response injection.
///
/// This struct is serialized and included in the response's `nvext` field
/// when the client requests timing information via `extra_fields: ["timing"]`.
#[derive(ToSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct TimingInfo {
    /// When the request was received (epoch milliseconds)
    pub request_received_ms: u64,

    /// Time from request received to prefill start (queue/wait time) in milliseconds
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_wait_time_ms: Option<f64>,

    /// Time from prefill start to first token (prefill execution time) in milliseconds
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_time_ms: Option<f64>,

    /// Time to first token in milliseconds
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<f64>,

    /// Streaming text-content latency from this tracker's request arrival, after parsing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_to_first_content_token_ms: Option<f64>,

    /// Total request time in milliseconds
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_time_ms: Option<f64>,

    /// KV cache hit rate (0.0 to 1.0) - ratio of cached blocks to total input blocks
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_hit_rate: Option<f64>,

    /// Number of requests pending in the router scheduler queue at routing time
    #[serde(skip_serializing_if = "Option::is_none")]
    pub router_queue_depth: Option<usize>,

    /// Upper-bound estimation of KV cache transfer latency in milliseconds (disaggregated only).
    /// Measured as decode_first_token_time - prefill_complete_time.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_transfer_estimated_latency_ms: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn first_content_timing_is_optional_and_keeps_the_first_observation() {
        let tracker = RequestTracker::new();
        assert!(
            serde_json::to_value(tracker.get_timing_info())
                .unwrap()
                .get("time_to_first_content_token_ms")
                .is_none()
        );
        tracker.record_first_content_token();
        let first = tracker.time_to_first_content_token_ms().unwrap();
        tracker.record_first_content_token();
        assert_eq!(
            tracker.get_timing_info().time_to_first_content_token_ms,
            Some(first)
        );
        let mut legacy = serde_json::to_value(tracker.get_timing_info()).unwrap();
        legacy
            .as_object_mut()
            .unwrap()
            .remove("time_to_first_content_token_ms");
        assert!(
            serde_json::from_value::<TimingInfo>(legacy)
                .unwrap()
                .time_to_first_content_token_ms
                .is_none()
        );
    }

    #[test]
    fn upstream_elapsed_is_added_once_to_the_arrival_age() {
        let tracker = RequestTracker::new();
        assert!(tracker.elapsed_since_arrival() < Duration::from_secs(1));

        tracker.set_upstream_elapsed(Duration::from_secs(40));
        let age = tracker.elapsed_since_arrival();
        assert!(age >= Duration::from_secs(40) && age < Duration::from_secs(41));

        // The first value stands, so a later hop cannot move the arrival.
        tracker.set_upstream_elapsed(Duration::from_secs(900));
        assert!(tracker.elapsed_since_arrival() < Duration::from_secs(41));

        let seeded = RequestTracker::with_upstream_elapsed(Duration::from_secs(5));
        assert!(seeded.elapsed_since_arrival() >= Duration::from_secs(5));
    }

    #[test]
    fn test_record_isl_osl() {
        let tracker = RequestTracker::new();

        tracker.record_isl(512, Some(256));
        assert_eq!(tracker.isl_tokens(), Some(512));
        assert_eq!(tracker.cached_tokens(), Some(256));

        tracker.record_osl(100);
        assert_eq!(tracker.osl_tokens(), 100);
    }

    #[test]
    fn test_ttft_ms() {
        let tracker = RequestTracker::new();
        thread::sleep(Duration::from_millis(10));
        tracker.record_first_token();

        let ttft = tracker.ttft_ms().unwrap();
        assert!(ttft >= 5.0, "TTFT should be at least 5ms, got {ttft}");
    }

    #[test]
    fn test_ttft_ms_none_before_first_token() {
        let tracker = RequestTracker::new();
        assert!(tracker.ttft_ms().is_none());
    }

    #[test]
    fn test_avg_itl_ms() {
        let tracker = RequestTracker::new();
        tracker.record_first_token();
        thread::sleep(Duration::from_millis(20));
        tracker.record_osl(11); // 11 tokens => 10 inter-token gaps
        tracker.record_finish();

        let itl = tracker.avg_itl_ms().unwrap();
        assert!(itl > 0.0, "avg ITL should be positive, got {itl}");
    }

    #[test]
    fn test_avg_itl_ms_none_with_single_token() {
        let tracker = RequestTracker::new();
        tracker.record_first_token();
        tracker.record_osl(1);
        tracker.record_finish();

        assert!(
            tracker.avg_itl_ms().is_none(),
            "avg ITL should be None with < 2 output tokens"
        );
    }

    #[test]
    fn test_kv_hit_rate() {
        let tracker = RequestTracker::new();
        tracker.record_kv_hit(3.0, 10);

        let rate = tracker.kv_hit_rate().unwrap();
        assert!(
            (rate - 0.3).abs() < f64::EPSILON,
            "KV hit rate should be 0.3, got {rate}"
        );
    }

    #[test]
    fn test_kv_hit_rate_zero_isl() {
        let tracker = RequestTracker::new();
        tracker.record_kv_hit(0.0, 0);
        assert!(
            tracker.kv_hit_rate().is_none(),
            "KV hit rate should be None when isl_blocks is 0"
        );
    }

    #[test]
    fn test_total_time_ms() {
        let tracker = RequestTracker::new();
        thread::sleep(Duration::from_millis(10));
        tracker.record_finish();

        let total = tracker.total_time_ms().unwrap();
        assert!(
            total >= 5.0,
            "total time should be at least 5ms, got {total}"
        );
    }

    #[test]
    fn test_router_queue_depth() {
        let tracker = RequestTracker::new();
        assert!(tracker.router_queue_depth().is_none());

        tracker.record_router_queue_depth(42);
        assert_eq!(tracker.router_queue_depth(), Some(42));

        // OnceLock: second write is ignored
        tracker.record_router_queue_depth(99);
        assert_eq!(tracker.router_queue_depth(), Some(42));

        let timing = tracker.get_timing_info();
        assert_eq!(timing.router_queue_depth, Some(42));
    }

    #[test]
    fn test_get_timing_info_merges_external() {
        let tracker = RequestTracker::new();
        // Frontend-local measurement in split mode: only total_time_ms is known.
        thread::sleep(Duration::from_millis(5));
        tracker.record_finish();
        let local_total = tracker.total_time_ms().expect("local total set");

        // Router snapshot: prefill/ttft/kv it measured, plus its own (shorter) total.
        tracker.set_external_timing(TimingInfo {
            request_received_ms: 0,
            prefill_wait_time_ms: Some(1.0),
            prefill_time_ms: Some(2.0),
            ttft_ms: Some(3.0),
            time_to_first_content_token_ms: None,
            total_time_ms: Some(999.0),
            kv_hit_rate: Some(0.5),
            router_queue_depth: Some(7),
            kv_transfer_estimated_latency_ms: Some(4.0),
        });

        let info = tracker.get_timing_info();
        // Router fills the gaps the frontend can't measure.
        assert_eq!(info.prefill_time_ms, Some(2.0));
        assert_eq!(info.ttft_ms, Some(3.0));
        assert_eq!(info.kv_hit_rate, Some(0.5));
        assert_eq!(info.router_queue_depth, Some(7));
        assert_eq!(info.kv_transfer_estimated_latency_ms, Some(4.0));
        // Frontend keeps its own end-to-end total, not the router's shorter one.
        assert_eq!(info.total_time_ms, Some(local_total));
        assert_ne!(info.total_time_ms, Some(999.0));
    }

    #[test]
    fn test_external_query_token_ids_round_trip() {
        let tracker = RequestTracker::new();
        assert!(tracker.query_token_ids().is_none());

        // Forwarded from a standalone router's query-only response (GAIE Stage 1).
        tracker.set_external_query_token_ids(vec![11, 22, 33]);
        assert_eq!(tracker.query_token_ids(), Some(&[11u32, 22, 33][..]));

        // First-write-wins: a later forward does not clobber.
        tracker.set_external_query_token_ids(vec![44, 55]);
        assert_eq!(tracker.query_token_ids(), Some(&[11u32, 22, 33][..]));
    }

    #[test]
    fn test_prompt_token_ids_round_trip() {
        let tracker = RequestTracker::new();
        assert!(tracker.prompt_token_ids().is_none());

        tracker.set_prompt_token_ids(vec![101, 102, 103]);
        assert_eq!(tracker.prompt_token_ids(), Some(&[101u32, 102, 103][..]));

        // One request has one authoritative rendered prompt.
        tracker.set_prompt_token_ids(vec![999]);
        assert_eq!(tracker.prompt_token_ids(), Some(&[101u32, 102, 103][..]));
    }

    #[test]
    fn test_set_external_worker_info_round_trip() {
        let tracker = RequestTracker::new();
        assert!(tracker.get_worker_info().is_none());

        // Forwarded from a standalone router on routing_data.worker_id (split-router path).
        tracker.set_external_worker_info(WorkerIdInfo {
            prefill_worker_id: Some(7),
            prefill_dp_rank: Some(1),
            decode_worker_id: Some(9),
            decode_dp_rank: Some(2),
        });
        assert_eq!(
            tracker.get_worker_info(),
            Some(WorkerIdInfo {
                prefill_worker_id: Some(7),
                prefill_dp_rank: Some(1),
                decode_worker_id: Some(9),
                decode_dp_rank: Some(2),
            })
        );
    }

    #[test]
    fn test_local_worker_recording_wins_over_forwarded() {
        let tracker = RequestTracker::new();
        // Default phase is Aggregated, so this records both prefill and decode locally.
        tracker.record_worker(42, Some(0), WORKER_TYPE_PREFILL);

        // A later forward from a standalone router must not clobber local attribution
        // (first-write-wins within an attempt).
        tracker.set_external_worker_info(WorkerIdInfo {
            prefill_worker_id: Some(7),
            prefill_dp_rank: Some(1),
            decode_worker_id: Some(9),
            decode_dp_rank: Some(2),
        });

        assert_eq!(tracker.prefill_worker_id(), Some(42));
        assert_eq!(tracker.prefill_dp_rank(), Some(0));
        assert_eq!(tracker.decode_worker_id(), Some(42));
        assert_eq!(tracker.decode_dp_rank(), Some(0));
    }

    #[tokio::test]
    async fn retry_replaces_both_phases_once_routed() {
        let tracker = RequestTracker::new();
        drop(tracker.set_phase(RequestPhase::Prefill).await);
        tracker.record_worker(1, Some(1), WORKER_TYPE_PREFILL);
        drop(tracker.set_phase(RequestPhase::Decode).await);
        tracker.record_worker(2, Some(2), WORKER_TYPE_DECODE);
        let failed = tracker.get_worker_info();

        tracker.begin_retry();
        assert_eq!(tracker.get_worker_info(), failed, "nothing is routed yet");

        // This retry bypasses remote prefill, so it has no prefill worker.
        tracker.record_worker(3, None, WORKER_TYPE_DECODE);
        let bypassed = WorkerIdInfo {
            prefill_worker_id: None,
            prefill_dp_rank: None,
            decode_worker_id: Some(3),
            decode_dp_rank: None,
        };
        assert_eq!(tracker.get_worker_info(), Some(bypassed));
        assert_eq!(tracker.prefill_worker_type(), None);

        // A standalone router's forward can be the first write of an attempt.
        tracker.begin_retry();
        let forwarded = WorkerIdInfo {
            prefill_worker_id: Some(4),
            prefill_dp_rank: Some(4),
            decode_worker_id: Some(5),
            decode_dp_rank: Some(5),
        };
        tracker.set_external_worker_info(forwarded.clone());
        assert_eq!(tracker.get_worker_info(), Some(forwarded));
    }

    #[test]
    fn test_kv_transfer_estimated_latency() {
        let tracker = RequestTracker::new();
        // Before any timestamps: returns None
        assert!(tracker.kv_transfer_estimated_latency_secs().is_none());

        tracker.record_prefill_complete();
        thread::sleep(Duration::from_millis(10));
        tracker.record_decode_first_token();

        let latency = tracker.kv_transfer_estimated_latency_secs().unwrap();
        assert!(
            latency >= 0.005,
            "latency should be at least 5ms, got {latency}"
        );
    }

    #[test]
    fn test_kv_transfer_estimated_latency_none_without_first_token() {
        let tracker = RequestTracker::new();
        tracker.record_prefill_complete();
        assert!(
            tracker.kv_transfer_estimated_latency_secs().is_none(),
            "Should return None when decode_first_token_time is not set"
        );
    }

    #[test]
    fn test_kv_transfer_estimated_latency_none_without_prefill_complete() {
        let tracker = RequestTracker::new();
        tracker.record_decode_first_token();
        assert!(
            tracker.kv_transfer_estimated_latency_secs().is_none(),
            "Should return None when prefill_complete_time is not set"
        );
    }

    #[test]
    fn test_kv_transfer_estimated_latency_oncelock_first_write_wins() {
        let tracker = RequestTracker::new();
        assert!(tracker.record_prefill_complete()); // first call returns true
        assert!(!tracker.record_prefill_complete()); // second call returns false (OnceLock)
    }

    #[test]
    fn test_timing_info_includes_kv_transfer_estimated_latency() {
        let tracker = RequestTracker::new();
        tracker.record_prefill_complete();
        thread::sleep(Duration::from_millis(10));
        tracker.record_decode_first_token();

        let info = tracker.get_timing_info();
        let latency_ms = info
            .kv_transfer_estimated_latency_ms
            .expect("should be Some");
        assert!(
            latency_ms >= 5.0,
            "latency should be at least 5ms, got {latency_ms}"
        );
    }

    #[test]
    fn test_timing_info_kv_transfer_estimated_latency_none_in_aggregated() {
        let tracker = RequestTracker::new();
        // No record_prefill_complete / record_first_token called
        let info = tracker.get_timing_info();
        assert!(
            info.kv_transfer_estimated_latency_ms.is_none(),
            "Should be None in aggregated mode (no timestamps recorded)"
        );
    }

    /// Reproduces the original bug where kv_transfer_estimated_latency was always 0.
    ///
    /// The bug: in disaggregated serving, both `record_first_token()` and
    /// `record_prefill_complete()` were called during the prefill phase with
    /// ~nanoseconds between them, and the latency was computed as
    /// `first_token_time - prefill_complete_time`. Since `first_token_time`
    /// was set *before* `prefill_complete_time`, `saturating_duration_since`
    /// clamped the negative duration to zero.
    ///
    /// The fix: use a separate `decode_first_token_time` field that is only
    /// recorded during the Decode phase, giving a meaningful time gap.
    #[test]
    fn test_kv_transfer_latency_bug_prefill_timestamps_are_zero() {
        let tracker = RequestTracker::new();

        // Simulate the buggy prefill-phase sequence:
        // 1. RequestGuard::on_item() calls record_first_token() during prefill
        tracker.record_first_token();
        // 2. Prefill stream consumption calls record_prefill_complete() immediately after
        tracker.record_prefill_complete();

        // The OLD computation (first_token_time - prefill_complete_time) would be 0
        // because first_token_time < prefill_complete_time chronologically,
        // and saturating_duration_since clamps to zero.
        let first_tok = *tracker.first_token_time.get().unwrap();
        let complete = *tracker.prefill_complete_time.get().unwrap();
        let old_latency = first_tok.saturating_duration_since(complete).as_secs_f64();
        assert_eq!(
            old_latency, 0.0,
            "Old computation should produce exactly 0.0 (the bug), got {old_latency}"
        );

        // The FIXED computation uses decode_first_token_time which hasn't been set
        // yet, so it correctly returns None (no decode phase has run).
        assert!(
            tracker.kv_transfer_estimated_latency_secs().is_none(),
            "Fixed metric should be None when decode hasn't started"
        );

        // Now simulate the decode phase producing its first token after a delay.
        thread::sleep(Duration::from_millis(10));
        tracker.record_decode_first_token();

        // The FIXED computation (decode_first_token_time - prefill_complete_time)
        // captures the actual KV transfer + decode startup latency.
        let fixed_latency = tracker.kv_transfer_estimated_latency_secs().unwrap();
        assert!(
            fixed_latency >= 0.005,
            "Fixed latency should be >= 5ms (actual KV transfer time), got {fixed_latency}"
        );
    }

    /// Verifies that the decode phase's record_first_token() is rejected by OnceLock
    /// (since prefill already set it), but record_decode_first_token() succeeds.
    #[test]
    fn test_decode_first_token_not_blocked_by_prefill_oncelock() {
        let tracker = RequestTracker::new();

        // Prefill phase sets first_token_time
        tracker.record_first_token();
        let prefill_first_tok = *tracker.first_token_time.get().unwrap();

        thread::sleep(Duration::from_millis(5));

        // Decode phase: record_first_token() is rejected (OnceLock already set)
        tracker.record_first_token();
        let still_prefill_tok = *tracker.first_token_time.get().unwrap();
        assert_eq!(
            prefill_first_tok, still_prefill_tok,
            "first_token_time should be unchanged (OnceLock rejected decode's write)"
        );

        // But record_decode_first_token() succeeds on its own OnceLock
        tracker.record_decode_first_token();
        let decode_tok = *tracker.decode_first_token_time.get().unwrap();
        assert!(
            decode_tok > prefill_first_tok,
            "decode_first_token_time should be later than first_token_time"
        );
    }

    #[test]
    fn test_timing_info_kv_transfer_estimated_latency_serialization() {
        let tracker = RequestTracker::new();
        // When not set, the field should be omitted from JSON (skip_serializing_if)
        let info = tracker.get_timing_info();
        let json = serde_json::to_string(&info).unwrap();
        assert!(
            !json.contains("kv_transfer_estimated_latency_ms"),
            "None field should be omitted from JSON, got: {json}"
        );

        // When set, it should appear
        let tracker2 = RequestTracker::new();
        tracker2.record_prefill_complete();
        tracker2.record_decode_first_token();
        let info2 = tracker2.get_timing_info();
        let json2 = serde_json::to_string(&info2).unwrap();
        assert!(
            json2.contains("kv_transfer_estimated_latency_ms"),
            "Set field should appear in JSON, got: {json2}"
        );
    }
}
