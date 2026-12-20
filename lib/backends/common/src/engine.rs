// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `LLMEngine` trait plus registration-metadata and output-construction helpers.
//!
//! The trait takes the same `PreprocessedRequest` / `LLMEngineOutput` types used
//! across preprocessing, routing, and the frontend — no separate data-shape
//! translation layer for Rust engines.
//!
//! Object-safety: every instance method takes `&self`. `Arc<dyn LLMEngine>` is
//! the handle `Worker` drives the lifecycle through.

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::ops::Deref;
use std::sync::Arc;

use async_trait::async_trait;
use futures::stream::BoxStream;
use tokio::sync::watch;

use crate::error::DynamoError;

pub use crate::first_token::FirstTokenNotifier;
pub use crate::kv_publisher::KvEventPublisher;
pub use dynamo_frontend_protocols::worker::llm_backend::{
    LLMEngineOutput, LogProbs, TopLogprob, TopLogprobs,
};
pub use dynamo_frontend_protocols::worker::preprocessor::{
    BootstrapInfo, KV_HINT_TRANSFER_CAPABILITY_KEY, KvHint, KvHintAction, KvSourceLocationsPayload,
    MultimodalData, MultimodalDataMap, MultimodalItemRef, PrefillResult, PreprocessedRequest,
    RoutingHints,
};
pub use dynamo_frontend_protocols::worker::{
    FinishReason, GuidedDecodingOptions, OutputOptions, SamplingOptions, StopConditions,
};
pub use dynamo_protocols::types::{CompletionUsage, PromptTokensDetails, StopReason};
pub use dynamo_runtime::engine::AsyncEngineContext;

/// Per-request handle wrapping the runtime context. `Deref`s to
/// `dyn AsyncEngineContext` so engine code uses it transparently.
pub struct GenerateContext {
    inner: Arc<dyn AsyncEngineContext>,
    first_token: Option<FirstTokenNotifier>,
    metadata: BTreeMap<String, String>,
}

impl GenerateContext {
    pub fn new(
        inner: Arc<dyn AsyncEngineContext>,
        first_token: Option<watch::Sender<bool>>,
    ) -> Self {
        Self {
            inner,
            first_token: FirstTokenNotifier::for_request(first_token, None, "", None),
            metadata: BTreeMap::new(),
        }
    }

    pub fn with_metadata(
        inner: Arc<dyn AsyncEngineContext>,
        first_token: Option<watch::Sender<bool>>,
        metadata: BTreeMap<String, String>,
    ) -> Self {
        Self {
            inner,
            first_token: FirstTokenNotifier::for_request(first_token, None, "", None),
            metadata,
        }
    }

    #[doc(hidden)]
    pub fn with_first_token_notifier(
        inner: Arc<dyn AsyncEngineContext>,
        first_token: Option<FirstTokenNotifier>,
        metadata: BTreeMap<String, String>,
    ) -> Self {
        Self {
            inner,
            first_token,
            metadata,
        }
    }

    /// Clone the underlying runtime context Arc — for spawned tasks
    /// outliving `generate`'s scope.
    pub fn inner_arc(&self) -> Arc<dyn AsyncEngineContext> {
        self.inner.clone()
    }

    /// Fire the shared first-token notifier. This idempotently releases a decode worker's
    /// deferred abort and publishes worker-side prefill completion when configured. Engines
    /// normally don't need this because the framework auto-fires on the first non-empty chunk.
    pub fn notify_first_token(&self) {
        if let Some(notifier) = &self.first_token {
            notifier.notify();
        }
    }

    /// Framework-internal compatibility accessor for the decode abort sender. Lifecycle-aware
    /// bridges must clone [`Self::first_token_notifier`] so all actions share the same gate.
    pub fn first_token_sender(&self) -> Option<&watch::Sender<bool>> {
        self.first_token
            .as_ref()
            .and_then(FirstTokenNotifier::abort_sender)
    }

    #[doc(hidden)]
    pub fn first_token_notifier(&self) -> Option<&FirstTokenNotifier> {
        self.first_token.as_ref()
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }
}

impl Deref for GenerateContext {
    type Target = dyn AsyncEngineContext;
    fn deref(&self) -> &Self::Target {
        &*self.inner
    }
}

/// Token-pipeline registration metadata (KV cache, data-parallel layout,
/// disaggregation bootstrap). Set by [`LLMEngine`]s; [`RawEngine`]s leave
/// [`EngineConfig::llm`] `None`. A `None` field isn't advertised — the router
/// falls back to round-robin / its configured defaults.
#[derive(Clone, Debug, Default)]
pub struct LlmRegistration {
    /// Maximum context length the engine supports, in tokens.
    pub context_length: Option<u32>,
    /// KV cache block size, in tokens. Used by KV-aware routing. `None`
    /// means the engine has no block-structured KV cache; KV-aware routing
    /// falls back to round-robin for this backend.
    pub kv_cache_block_size: Option<u32>,
    /// Total number of KV cache blocks available to the engine. `None`
    /// means "not advertised"; the planner treats the backend as having
    /// no KV-capacity hint.
    pub total_kv_blocks: Option<u64>,
    /// Maximum number of concurrent in-flight sequences.
    pub max_num_seqs: Option<u64>,
    /// Maximum tokens the engine will process in a single batched step.
    pub max_num_batched_tokens: Option<u64>,
    /// Maximum number of LoRA adapters the engine can keep resident on GPU.
    pub max_gpu_lora_count: Option<u32>,
    /// DP ranks this worker hosts (default 1); the router enumerates per-rank
    /// load from it.
    pub data_parallel_size: Option<u32>,
    /// First DP rank this worker hosts (default 0). Non-zero only when a worker
    /// owns a sub-range; the router enumerates
    /// `[start, start + data_parallel_size)`.
    pub data_parallel_start_rank: Option<u32>,
    /// Engine emits bigram-keyed KV events (Eagle speculative decoding).
    /// Published as `ModelRuntimeConfig::enable_eagle` so the router hashes
    /// prompts the same way.
    pub enable_eagle: bool,
    /// Bootstrap host advertised to decode peers. Backends with an internal
    /// KV-transport handshake leave it `None`. When host+port are set, `Worker`
    /// publishes them for the frontend's `PrefillRouter` bootstrap path.
    pub bootstrap_host: Option<String>,
    /// Bootstrap port for disaggregated KV transfer. See `bootstrap_host`.
    pub bootstrap_port: Option<u16>,
    /// The engine admits each request before its prefill can run: its first
    /// output carries the prefill's `disaggregated_params`. Published as
    /// `ModelRuntimeConfig::decode_first`; for decode workers.
    ///
    /// `abort()` may arrive before the pushed KV: the engine must fence or
    /// drain in-flight inbound writes before reusing the request's blocks.
    pub decode_first: bool,
    /// Speculative-decoding role published on the card: `"target"` on a
    /// target model's decoders, `"draft"` on draft-model workers. See
    /// `dynamo_model_card::spec_decode`.
    pub model_role: Option<String>,
    /// The draft model's name, published on a target model's decoders.
    pub draft_model: Option<String>,
    /// The versioned `disagg_spec_decode` block published on the card. A
    /// block whose `order` disagrees with `decode_first` fails registration.
    pub disagg_spec_decode: Option<serde_json::Value>,
    /// Topology B: the draft decoder this worker is paired with, published as
    /// the `dynamo.spec_decode/draft_decoder=<id>` taint. Fixed at
    /// registration: runtime taint updates keep it and cannot change it.
    pub draft_decoder: Option<String>,
}

/// Registration metadata returned by an engine's `start()`.
///
/// `Worker` consumes this to build a `ModelDeploymentCard` and register the
/// model with discovery. The neutral fields (`model`, `served_model_name`,
/// `model_aliases`, `runtime_data`) apply to every modality; the token-pipeline
/// metadata lives in the optional [`llm`](Self::llm) sub-record, which raw
/// media engines leave `None`.
#[derive(Clone, Debug, Default)]
pub struct EngineConfig {
    /// Canonical model identifier (e.g. HF repo name).
    pub model: String,
    /// Public-facing model name advertised to clients. Defaults to `model`.
    pub served_model_name: Option<String>,
    /// Additional public-facing model names accepted by the engine.
    pub model_aliases: Vec<String>,
    /// Engine-specific metadata copied into `ModelRuntimeConfig.runtime_data`.
    pub runtime_data: HashMap<String, serde_json::Value>,
    /// Token-pipeline registration metadata (KV cache, DP, bootstrap).
    /// `Some` for [`LLMEngine`]s; `None` for [`RawEngine`]s.
    pub llm: Option<LlmRegistration>,
}

/// Inference engine trait.
///
/// Lifecycle:
///   1. Construct the engine (typically via a backend-specific `from_args`).
///   2. `start()` — start the engine, return `EngineConfig` metadata.
///   3. `generate()` — called for each request (concurrent calls expected).
///   4. `abort()` — called when a request is cancelled (optional, default no-op).
///   5. `cleanup()` — called once on shutdown, release all resources.
#[async_trait]
pub trait LLMEngine: Send + Sync + 'static {
    /// Start the engine and return registration metadata.
    ///
    /// After this returns, the engine MUST be ready to accept `generate()`
    /// calls. `Worker` will register the model and begin serving immediately.
    /// Use interior mutability for any state allocated here.
    ///
    /// `worker_id` is an opaque, runtime-allocated unique identifier for
    /// this worker. It is stable from `start()` onward for the worker's
    /// lifetime and unique across replicas in the cluster. Engines that
    /// need a per-worker key for cluster-wide bookkeeping should derive it
    /// from this value rather than hashing host/pid or asking operators for a
    /// CLI override. The internal mechanism (discovery instance ID) is not
    /// part of the contract — engines should treat it as opaque.
    ///
    /// `start()` is async and may take minutes for real backends (e.g.
    /// compiling a model graph on an accelerator). Emit
    /// `tracing::info!` checkpoints so operators see progress — this
    /// call is otherwise a silent window between process launch and
    /// endpoint serving.
    async fn start(&self, worker_id: u64) -> Result<EngineConfig, DynamoError>;

    /// Yield streaming response chunks for a single request.
    ///
    /// Called concurrently for multiple in-flight requests. The returned
    /// stream MUST poll `ctx.is_stopped()` between yields; on cancellation,
    /// emit a terminal `Ok(chunk)` with `FinishReason::Cancelled`.
    ///
    /// Stream item: `Result<LLMEngineOutput, DynamoError>`.
    ///   * `Ok(chunk)` carries normal output. Exactly one terminal `Ok`
    ///     chunk (one with `finish_reason` set) must be the last item
    ///     yielded, and no items may follow it.
    ///   * `Err(dynamo_err)` carries a typed mid-stream failure (e.g.
    ///     `BackendError::InvalidArgument`). It is itself terminal — the
    ///     framework forwards it as `Annotated::error` and stops polling
    ///     the stream. Use this instead of yielding an `Ok` chunk with
    ///     `FinishReason::Error` when you want the typed `BackendError`
    ///     variant preserved end-to-end.
    ///
    /// `completion_usage` on the terminal is optional but recommended —
    /// the frontend aggregates it when present. In debug builds, the
    /// framework wraps the stream in a validator that panics on contract
    /// violations.
    ///
    /// The returned stream is `'static`: clone or move any state from
    /// `&self` or `request` into the stream body before constructing it.
    /// Use [`chunk::token`] for non-terminal chunks and
    /// [`LLMEngineOutput::cancelled`] / `::stop` / `::length` / `::error`
    /// for terminal chunks (combine with [`LLMEngineOutputExt`] for
    /// fluent field setting).
    async fn generate(
        &self,
        request: PreprocessedRequest,
        ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError>;

    /// Recognize resource-only cleanup that must run even when inference admission is full.
    fn is_cleanup_request(&self, _request: &PreprocessedRequest) -> bool {
        false
    }

    /// Abort an in-flight request (optional, default no-op).
    ///
    /// Called by the framework only when `ctx.stopped()` or `ctx.killed()`
    /// fires — i.e. when the client or operator explicitly cancels. It is
    /// NOT called when the response stream is simply dropped (e.g. TCP
    /// reset, consumer-side timeout without cancellation).
    ///
    /// For cleanup that must happen on ANY drop path (releasing an
    /// accelerator slot, freeing a request handle), put the release logic
    /// inside the `generate` stream body using RAII — a guard whose
    /// `Drop` runs when the stream is dropped, however that happens. Use
    /// `abort` only for out-of-band notifications (e.g. telling a remote
    /// scheduler to cancel compute early).
    async fn abort(&self, _ctx: Arc<dyn AsyncEngineContext>) {}

    /// Whether in-flight KV transfers are done, so `cleanup` may release GPU
    /// memory. The `Worker` polls this on prefill workers between the grace
    /// period and [`cleanup`](LLMEngine::cleanup):
    ///
    /// - `Ok(Some(true))`  — quiescent; exit the drain loop now.
    /// - `Ok(Some(false))` — busy; poll again next tick.
    /// - `Ok(None)`        — no introspection (default); poll until the drain
    ///   budget expires, then cleanup. Never frees KV early.
    /// - `Err(_)`          — logged and treated as `Ok(None)`.
    ///
    /// Aggregated/decode workers are never polled. Override only if the engine
    /// can observe transfer completion (e.g. a connector or scheduler).
    async fn is_quiescent(&self) -> Result<Option<bool>, DynamoError> {
        Ok(None)
    }

    /// Resolves once the engine can no longer serve, with the error the
    /// `Worker` returns. The `Worker` then shuts down as on SIGTERM, withdrawing
    /// from discovery, draining and running `cleanup`, so the process exits
    /// and its supervisor can restart it. Default: never resolves.
    ///
    /// The `Worker` may poll this before `start` completes, and drops the
    /// future once it finishes or starts shutting down another way.
    /// Implementations must allow polling during startup and must not use this
    /// future to clean up.
    async fn engine_lost(&self) -> DynamoError {
        std::future::pending().await
    }

    /// Whether the engine takes new requests, for an engine that stays alive
    /// while it does not: `true` while it takes them, `false` while it refuses
    /// them (for example while paused or asleep) or cannot tell. Publish
    /// `false` whenever the engine cannot tell: the guarantee below rests on
    /// it. Default: `None`, the engine reports no such state.
    ///
    /// The `Worker` asks once, when it opens its engine routes after its
    /// serving endpoint is registered, and keeps the receiver.
    ///
    /// Guarantee: apart from the registration at start, the `Worker` starts
    /// registering the endpoint only right after it reads, under the lock that
    /// orders discovery changes, that the latest value is `true`, that no
    /// pause or sleep control holds the endpoint out (only its resume or wake
    /// lifts that), and that shutdown has not begun.
    ///
    /// Discovery follows the value eventually, not at once. While the value is
    /// `false`, the `Worker` withdraws the endpoint, stays up and finishes the
    /// requests it already accepted; until the frontend sees the withdrawal, a
    /// new request can still reach it. When the value is `true` again, the
    /// `Worker` registers the endpoint again. Each change waits for the lock
    /// and makes one discovery call, and a value that changes during a call is
    /// applied by the next pass. A call that fails, or whose outcome is
    /// unknown, is made again: at once after a control, and every second while
    /// it fails. The endpoint is registered at start before the first read, so
    /// a value that is `false` then withdraws it right after.
    ///
    /// A resume or wake control first waits for the lock, which a pause,
    /// sleep, resume or wake control holds through its engine call, and each
    /// discovery change holds through its call. It answers after its engine
    /// call and at most one discovery call. If the latest value received when
    /// the engine call returns is `true`, the endpoint is registered before
    /// the answer; otherwise it returns when the value turns `true`, which can
    /// be after the answer. Either way the frontend sees the change a moment
    /// later. If that registration fails, the control answers with an error;
    /// the `Worker` retries it at once while it follows the value, and
    /// retrying the control also works. A resume or wake whose engine call
    /// fails, or leaves the engine asleep, keeps the hold: the endpoint stays
    /// out until a later resume or wake succeeds. If removing the endpoint before a
    /// pause or sleep fails, that control answers with an error and does not
    /// run.
    ///
    /// An engine that can no longer serve resolves
    /// [`engine_lost`](LLMEngine::engine_lost) instead. Dropping the sender
    /// keeps the last value in force; the `Worker` retries a failed call, then
    /// stops following.
    fn readiness(&self) -> Option<watch::Receiver<bool>> {
        None
    }

    /// Release all engine resources. Called exactly once.
    ///
    /// `Worker` guarantees:
    ///
    /// * `cleanup` runs after [`start`](LLMEngine::start) succeeded
    ///   *and* on shutdown — the common case.
    /// * `cleanup` also runs after `start` raised, on the partial
    ///   state the engine may have allocated before failing (inner
    ///   LLM handle, sockets, background tasks). Implementations
    ///   **must** be null-safe: guard each resource with an `is
    ///   None` / `Option::is_some` check so a partially constructed
    ///   engine can be released without panic.
    /// * `cleanup` is **not** called when `start` was never invoked
    ///   (pre-start shutdown via SIGTERM during distributed runtime
    ///   construction). Engines whose constructors allocate
    ///   resources must release them via `Drop` rather than rely on
    ///   `cleanup`.
    ///
    /// `cleanup` must also be idempotent: a second call after a
    /// successful first call must return `Ok(())` without re-entering
    /// teardown (NCCL groups and similar fail noisily on double-free).
    async fn cleanup(&self) -> Result<(), DynamoError>;

    /// KV event sources advertised by this engine, one per dp_rank.
    /// Empty by default (engine opts out of KV-aware routing).
    async fn kv_event_sources(&self) -> Result<Vec<KvEventSource>, DynamoError> {
        Ok(Vec::new())
    }

    /// Wire up Prometheus surfaces. Called once by `Worker` after
    /// [`start`](LLMEngine::start) succeeds. Default returns an empty
    /// [`MetricsBindings`] (no per-rank gauges, no foreign callbacks).
    ///
    /// Two things an engine can produce here:
    /// 1. Bridge a vendor-prefixed registry (`vllm:*`, `sglang:*`,
    ///    `trtllm_*`, `lmcache:*`) into the runtime's `/metrics` output
    ///    via [`EngineMetrics::add_expfmt_callback`](crate::metrics::EngineMetrics::add_expfmt_callback)
    ///    on `ctx.metrics`. Side-effect only.
    /// 2. Declare `dp_ranks` in [`MetricsBindings`] to opt into the
    ///    per-rank `dynamo_component_*` gauges + KV router signal. The
    ///    framework constructs a
    ///    [`SnapshotPublisher`](crate::snapshot_publisher::SnapshotPublisher)
    ///    sized to those ranks and hands it back via
    ///    [`MetricsBindings::on_publisher_ready`]. Stash the `Arc` and
    ///    call `publisher.publish(rank, snap)` from your stat-logger
    ///    thread thereafter — event-driven, no polling.
    ///
    /// Framework-owned lifecycle gauges (cleanup_time, drain_time,
    /// model_load_time) are emitted by `Worker` independent of this
    /// method — they do NOT require the engine to opt in.
    ///
    /// Errors abort startup; `cleanup` runs on the partial state. Do not
    /// retain `ctx.metrics` past return.
    async fn setup_metrics(&self, _ctx: MetricsCtx<'_>) -> Result<MetricsBindings, DynamoError> {
        Ok(MetricsBindings::default())
    }

    /// Canary payload registered with the runtime's `HealthCheckManager`.
    /// `Worker` calls this once after [`start`](LLMEngine::start). Returning
    /// `Ok(None)` (default) disables active probing — the endpoint then
    /// relies on the activity-driven notifier. Operator overrides
    /// (`DYN_HEALTH_CHECK_PAYLOAD` env / `WorkerConfig`) take precedence
    /// and fully replace this value when set.
    async fn health_check_payload(&self) -> Result<Option<serde_json::Value>, DynamoError> {
        Ok(None)
    }

    /// Semantic engine controls this engine supports. Empty by default.
    ///
    /// Engines advertise control keys and implement them via
    /// [`LLMEngine::engine_control`]. Mapping those keys onto runtime routes is
    /// owned by the Backend SDK layer.
    async fn supported_controls(&self) -> Result<Vec<String>, DynamoError> {
        Ok(Vec::new())
    }

    /// Validate an engine-control request before the Backend SDK applies any
    /// discovery lifecycle policy. Implementations must not mutate engine
    /// state. Override this for controls whose request fields can be rejected
    /// before an `UnregisterBefore` transition.
    fn validate_engine_control(
        &self,
        _control: &str,
        _body: &serde_json::Value,
    ) -> Result<(), DynamoError> {
        Ok(())
    }

    /// Handle one semantic engine-control request.
    ///
    /// Wake/resume controls whose Backend SDK policy re-registers the serving
    /// endpoint must return `is_sleeping: true` whenever the engine is not yet
    /// serving-ready (for example, after a partial wake). A non-error response
    /// without that field is treated as ready and allows endpoint registration.
    async fn engine_control(
        &self,
        control: String,
        _body: serde_json::Value,
    ) -> Result<serde_json::Value, DynamoError> {
        Ok(serde_json::json!({
            "status": "error",
            "message": format!("unsupported engine control: {control}"),
        }))
    }

    /// Semantic engine updates this engine supports. Empty by default.
    ///
    /// Updates are a sibling surface to [`supported_controls`](LLMEngine::supported_controls)
    /// for operations that mutate engine-managed assets rather than the
    /// engine's serving lifecycle.
    /// Keeping them separate avoids inflating the control surface. Engines
    /// advertise update keys and implement them via [`LLMEngine::engine_update`];
    /// the Backend SDK maps each key onto an `/engine/update/{key}` route.
    async fn supported_updates(&self) -> Result<Vec<String>, DynamoError> {
        Ok(Vec::new())
    }

    /// Handle one semantic engine-update request.
    async fn engine_update(
        &self,
        update: String,
        _body: serde_json::Value,
    ) -> Result<serde_json::Value, DynamoError> {
        Ok(serde_json::json!({
            "status": "error",
            "message": format!("unsupported engine update: {update}"),
        }))
    }

    /// Hand the engine its runtime serving [`Endpoint`](dynamo_runtime::component::Endpoint),
    /// exactly once, after it exists and before serving begins. Default no-op.
    ///
    /// Engines that publish their own discovery records stash it here for
    /// later use from [`engine_update`](LLMEngine::engine_update). Mirrors the
    /// [`on_publisher_ready`](MetricsBindings::on_publisher_ready) handoff idiom.
    /// Errors abort startup; `cleanup` runs on the partial state.
    async fn on_endpoint_ready(
        &self,
        _endpoint: dynamo_runtime::component::Endpoint,
    ) -> Result<(), DynamoError> {
        Ok(())
    }
}

/// Raw non-token engine trait — the sibling of [`LLMEngine`] used for tensor
/// and media requests.
///
/// Where [`LLMEngine`] sits behind the tokenizer/detokenizer pipeline
/// (`PreprocessedRequest` → `LLMEngineOutput`), `RawEngine` serves requests the
/// frontend forwards as plain [`serde_json::Value`]s. The contract is
/// modality-neutral, so tensor, image, video, and audio engines share it.
///
/// Lifecycle is identical to [`LLMEngine`] (same `Worker` orchestrator); the
/// only differences are `generate`'s request/response shape and the absence of
/// `kv_event_sources` (no KV cache to route on).
#[async_trait]
pub trait RawEngine: Send + Sync + 'static {
    /// Start the engine and return registration metadata. See
    /// [`LLMEngine::start`] — same contract. Media engines typically leave
    /// the KV-related `EngineConfig` fields unset.
    async fn start(&self, worker_id: u64) -> Result<EngineConfig, DynamoError>;

    /// Yield response object(s) for a single raw request.
    ///
    /// Yield the response body as JSON: exactly one object for non-streaming
    /// modalities, or intermediate progress objects ending with a terminal
    /// one for streaming modalities (e.g. video progress).
    ///
    /// As with [`LLMEngine::generate`], poll `ctx.is_stopped()` between
    /// yields and stop promptly on cancellation. A mid-stream `Err` is
    /// terminal and forwarded as `Annotated::error`.
    async fn generate(
        &self,
        request: serde_json::Value,
        ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<serde_json::Value, DynamoError>>, DynamoError>;

    /// Abort an in-flight request (optional, default no-op). See
    /// [`LLMEngine::abort`].
    async fn abort(&self, _ctx: Arc<dyn AsyncEngineContext>) {}

    /// See [`LLMEngine::is_quiescent`]. Raw engines are aggregated, so the
    /// `Worker` never polls this; the default suffices.
    async fn is_quiescent(&self) -> Result<Option<bool>, DynamoError> {
        Ok(None)
    }

    /// Resolve once the engine can no longer serve (optional, default never).
    /// See [`LLMEngine::engine_lost`].
    async fn engine_lost(&self) -> DynamoError {
        std::future::pending().await
    }

    /// Release all engine resources. Called exactly once; must be null-safe
    /// against partial state and idempotent. See [`LLMEngine::cleanup`].
    async fn cleanup(&self) -> Result<(), DynamoError>;

    /// Wire up Prometheus surfaces (optional, default empty). See
    /// [`LLMEngine::setup_metrics`]. Media engines that expose per-rank
    /// gauges use the same `MetricsBindings` handoff.
    async fn setup_metrics(&self, _ctx: MetricsCtx<'_>) -> Result<MetricsBindings, DynamoError> {
        Ok(MetricsBindings::default())
    }

    /// Canary payload for the runtime's `HealthCheckManager` (optional,
    /// default `None`). See [`LLMEngine::health_check_payload`].
    async fn health_check_payload(&self) -> Result<Option<serde_json::Value>, DynamoError> {
        Ok(None)
    }

    /// Tensor-serving metadata to publish on the model deployment card.
    ///
    /// Raw media engines leave this unset. Generic tensor engines may expose
    /// their KServe schema or a serialized Triton `ModelConfig`.
    fn tensor_model_config(&self) -> Option<dynamo_model_card::tensor_model::TensorModelConfig> {
        None
    }
}

/// Marker key stamped on canary payloads. Handlers may inspect it to branch
/// probe-specific behavior (e.g. skip a synthetic first-yield that would
/// mask a hung engine rank). Re-exported to Python via
/// `lib/bindings/python/src/dynamo/health_check.py`.
pub const HEALTH_CHECK_KEY: &str = "_HEALTH_CHECK";

/// Invoked once with a freshly-built publisher; engine drives `publish`
/// from its own thread thereafter.
pub type OnPublisherReady =
    Box<dyn FnOnce(Arc<KvEventPublisher>) -> Result<(), DynamoError> + Send + 'static>;

/// KV event source descriptor. Two flavors: subscribe to an engine-provided
/// ZMQ PUB, or hand a publisher to the engine and let it drive `publish`
/// from its own thread (for engines whose event API blocks the caller).
pub enum KvEventSource {
    Zmq {
        endpoint: String,
        topic: String,
        dp_rank: u32,
        /// Model image-placeholder token used to normalize multimodal events.
        image_token_id: Option<u32>,
        /// Opt-in idle heartbeat deadline; absent preserves legacy publishers.
        heartbeat_timeout: Option<std::time::Duration>,
        /// Skip store refcounting; see [`crate::kv_publisher::KvEventSourceConfig::Zmq`].
        idempotent_stores: bool,
    },
    Push {
        on_ready: OnPublisherReady,
        dp_rank: u32,
    },
}

impl KvEventSource {
    /// Data-parallel rank this source publishes for.
    pub fn dp_rank(&self) -> u32 {
        match self {
            KvEventSource::Zmq { dp_rank, .. } | KvEventSource::Push { dp_rank, .. } => *dp_rank,
        }
    }
}

/// Worker-level metrics snapshot consumed by the KV router.
///
/// `kv_used_blocks` is the primary load signal the router scores against.
/// `Option` because the engine may not have a snapshot yet on the first few
/// ticks after `start()`; `Worker` skips the publish call in that case.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Metrics {
    /// Number of KV blocks currently occupied across all in-flight requests.
    pub kv_used_blocks: Option<u64>,
}

/// Rich per-rank snapshot driving both the router-input signal and the
/// per-rank `dynamo_component_*` gauges.
///
/// Engines call
/// [`SnapshotPublisher::publish`](crate::snapshot_publisher::SnapshotPublisher::publish)
/// with a fresh `ComponentSnapshot` from their stat-logger thread —
/// event-driven, no polling. The publisher atomically updates both
/// consumers inline (Rust gauges + NATS router signal).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ComponentSnapshot {
    pub kv_used_blocks: u64,
    pub kv_total_blocks: u64,
    /// Fractional cache usage, 0.0..1.0.
    pub gpu_cache_usage: f32,
    /// Fractional prefix cache hit rate, 0.0..1.0.
    ///
    /// Tri-state:
    /// - `Some(x)`: engine measured a hit rate this interval (publish as gauge).
    /// - `None`: no data yet OR engine has no prefix cache. The
    ///   gauge is NOT updated — distinguishes "0% hits" (which is a
    ///   legitimate measurement) from "we never measured."
    ///
    /// Each backend computes the value from its native counters.
    pub kv_cache_hit_rate: Option<f32>,
    pub dp_rank: u32,
}

/// Context handed to [`LLMEngine::setup_metrics`].
pub struct MetricsCtx<'a> {
    pub model: &'a str,
    pub component: &'a str,
    pub model_load_time_seconds: f64,
    /// Use this to bridge a vendor-prefixed Prometheus registry into the
    /// runtime's `/metrics` output via `add_expfmt_callback`. Do NOT
    /// retain past the call's return.
    pub metrics: &'a crate::metrics::EngineMetrics,
}

/// Invoked once with a freshly-built [`SnapshotPublisher`](crate::SnapshotPublisher); engine drives
/// `publish(rank, snapshot)` from its own stat-logger threads thereafter.
///
/// Mirror of [`OnPublisherReady`] for the KV-event Push flavor — same
/// "framework constructs, engine writes" handoff pattern.
pub type OnSnapshotPublisherReady = Box<
    dyn FnOnce(Arc<crate::snapshot_publisher::SnapshotPublisher>) -> Result<(), DynamoError>
        + Send
        + 'static,
>;

/// What an engine returns from [`LLMEngine::setup_metrics`].
///
/// - `dp_ranks`: the data-parallel ranks this engine will publish
///   snapshots for. Stable for the engine's lifetime. Empty = opt out.
/// - `on_publisher_ready`: invoked exactly once with the constructed
///   `SnapshotPublisher`. Engine stashes it and calls
///   `publisher.publish(rank, snap)` from its stat-logger thereafter.
///
/// Foreign-registry expfmt callbacks (vLLM/SGLang/TRT-LLM vendor metrics)
/// are wired as a side effect on `ctx.metrics` in `setup_metrics` — they
/// don't flow through this struct.
#[derive(Default)]
pub struct MetricsBindings {
    pub dp_ranks: Vec<u32>,
    pub on_publisher_ready: Option<OnSnapshotPublisherReady>,
}

/// Non-terminal chunk constructor. Terminal chunks come from upstream
/// [`LLMEngineOutput::cancelled`] / `::stop` / `::length` / `::error`.
pub mod chunk {
    use super::LLMEngineOutput;

    /// Non-terminal chunk carrying a single token.
    pub fn token(id: u32) -> LLMEngineOutput {
        LLMEngineOutput {
            token_ids: vec![id],
            ..Default::default()
        }
    }
}

/// Fluent setters for [`LLMEngineOutput`] — combine with upstream
/// constructors (`LLMEngineOutput::length()`, `::cancelled()`, etc.) to
/// avoid the `let mut output = ...; output.field = ...;` pattern.
///
/// ```ignore
/// use dynamo_backend_common::{LLMEngineOutput, LLMEngineOutputExt, usage};
///
/// yield LLMEngineOutput::length()
///     .with_tokens(vec![final_id])
///     .with_usage(usage(prompt_len, n));
/// ```
pub trait LLMEngineOutputExt: Sized {
    /// Replace `token_ids`.
    fn with_tokens(self, tokens: Vec<u32>) -> Self;
    /// Attach usage stats.
    fn with_usage(self, usage: CompletionUsage) -> Self;
    /// Attach an `encoder_result` handoff payload.
    ///
    /// Signature takes `serde_json::Map<String, serde_json::Value>` (not
    /// bare `Value`) so the object-only Wire Shape invariant is
    /// type-enforced and the setter stays infallible -- there is no way
    /// to pass an array or scalar through this API. The setter wraps the
    /// `Map` in `Value::Object(...)` internally.
    fn with_encoder_result(
        self,
        encoder_result: serde_json::Map<String, serde_json::Value>,
    ) -> Self;
}

impl LLMEngineOutputExt for LLMEngineOutput {
    fn with_tokens(mut self, tokens: Vec<u32>) -> Self {
        self.token_ids = tokens;
        self
    }
    fn with_usage(mut self, usage: CompletionUsage) -> Self {
        self.completion_usage = Some(usage);
        self
    }
    fn with_encoder_result(
        mut self,
        encoder_result: serde_json::Map<String, serde_json::Value>,
    ) -> Self {
        self.encoder_result = Some(Box::new(serde_json::Value::Object(encoder_result)));
        self
    }
}

/// Build a [`CompletionUsage`] from prompt and completion counts.
/// `total_tokens` saturates on overflow (realistic LLM contexts are far
/// from `u32::MAX`).
pub fn usage(prompt_tokens: u32, completion_tokens: u32) -> CompletionUsage {
    CompletionUsage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens.saturating_add(completion_tokens),
        prompt_tokens_details: None,
        completion_tokens_details: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_token_notifier_is_one_shot() {
        let (tx, mut rx) = watch::channel(false);
        let notifier =
            FirstTokenNotifier::for_request(Some(tx), None, "", None).expect("abort action exists");

        notifier.notify();
        assert!(rx.has_changed().unwrap());
        assert!(*rx.borrow_and_update());

        notifier.notify();
        assert!(!rx.has_changed().unwrap());
    }

    #[test]
    fn chunk_token_sets_only_token_ids() {
        let c = chunk::token(42);
        assert_eq!(c.token_ids, vec![42]);
        assert!(c.finish_reason.is_none());
        assert!(c.completion_usage.is_none());
    }

    #[test]
    fn ext_with_tokens_and_with_usage() {
        let terminal = LLMEngineOutput::length()
            .with_tokens(vec![1, 2, 3])
            .with_usage(usage(10, 3));
        assert_eq!(terminal.token_ids, vec![1, 2, 3]);
        assert!(matches!(terminal.finish_reason, Some(FinishReason::Length)));
        assert_eq!(terminal.completion_usage.unwrap().total_tokens, 13);
    }

    #[test]
    fn usage_sums_totals() {
        let u = usage(7, 11);
        assert_eq!(u.total_tokens, 18);
    }

    #[test]
    fn usage_saturates_on_overflow() {
        let u = usage(u32::MAX, 10);
        assert_eq!(u.total_tokens, u32::MAX);
    }

    /// `with_encoder_result` takes `Map<String, Value>` (object-only by
    /// type) and stores it as `Value::Object(_)` so the Wire Shape
    /// invariant holds end-to-end. Round-trip: input Map -> stored
    /// Value::Object -> as_object() returns the same Map.
    #[test]
    fn ext_with_encoder_result_round_trips_map() {
        let mut input = serde_json::Map::new();
        input.insert(
            "embedding_handle".into(),
            serde_json::json!({"uri": "nixl://encoder/0", "shape": [1, 1024]}),
        );
        input.insert("aux".into(), serde_json::Value::String("extra".into()));

        let chunk = LLMEngineOutput::stop().with_encoder_result(input.clone());
        let stored = chunk
            .encoder_result
            .as_ref()
            .expect("encoder_result must be set after with_encoder_result");
        assert!(stored.is_object(), "encoder_result must be Value::Object");
        assert_eq!(stored.as_object().unwrap(), &input);
    }
}
